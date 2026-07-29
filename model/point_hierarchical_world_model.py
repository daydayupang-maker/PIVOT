from __future__ import annotations

"""
Point-input two-layer graph world model.

This module implements the current agreed modeling path:
1. Input follows a material-free AdaptiGraph-style point graph:
   point history, point type, point edges, edge type, and robot/pusher action.
2. Lower layer is an intra-object point GNN. It uses only point-level edges.
3. Deep Sets-style mean pooling maps lower point features to object nodes.
4. Upper layer is an Interaction Network over object-object directed edges.
5. Upper object context modulates lower object features, then the decoder
   predicts the next point positions.

The file is intentionally independent from the old rigid-state model so the
paper-code baseline remains untouched.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PointHGNNConfig:
    num_objects: int = 3
    point_coord_dim: int = 2
    history_steps: int = 4
    use_explicit_point_velocity: bool = False
    num_point_types: int = 3
    num_lower_edge_types: int = 4
    action_dim: int = 4
    hidden_dim: int = 128
    lower_steps: int = 3
    upper_steps: int = 2
    upper_edge_dim: int = 5  # distance, near, contact, dx, dy
    near_threshold: float = 0.18
    contact_threshold: float = 0.05
    model_type: str = "full"  # full, lower_only, no_action, no_upper_edges, flat_cross_object
    pooling: str = "mean"  # mean, max, sum, mean_var
    object_input: str = "hidden"  # hidden, prediction
    upper_aggregation: str = "sum"  # sum, mean, sqrt_degree
    fusion_mode: str = "film"  # film, residual_film
    upper_edge_weighting: str = "none"  # none, hard, soft
    upper_edge_temperature: float = 0.03
    upper_message_scale: float = 1.0
    rigid_output_projection: bool = False


def project_points_to_rigid_motion(reference_points, predicted_points, object_id, num_objects):
    """Project each object's predicted point set onto one best-fit SE(2) motion."""
    projected = predicted_points.clone()
    for obj in range(num_objects):
        mask = object_id == obj
        count = mask.sum(dim=1).clamp_min(1).to(reference_points.dtype).unsqueeze(-1)
        ref_center = (reference_points * mask.unsqueeze(-1)).sum(dim=1) / count
        pred_center = (predicted_points * mask.unsqueeze(-1)).sum(dim=1) / count
        ref = (reference_points - ref_center.unsqueeze(1)) * mask.unsqueeze(-1)
        pred = (predicted_points - pred_center.unsqueeze(1)) * mask.unsqueeze(-1)
        dot = (ref[..., 0] * pred[..., 0] + ref[..., 1] * pred[..., 1]).sum(dim=1)
        cross = (ref[..., 0] * pred[..., 1] - ref[..., 1] * pred[..., 0]).sum(dim=1)
        theta = torch.atan2(cross, dot)
        cos_t, sin_t = torch.cos(theta).unsqueeze(-1), torch.sin(theta).unsqueeze(-1)
        rigid = torch.stack(
            [cos_t * ref[..., 0] - sin_t * ref[..., 1],
             sin_t * ref[..., 0] + cos_t * ref[..., 1]], dim=-1
        ) + pred_center.unsqueeze(1)
        projected = torch.where(mask.unsqueeze(-1), rigid, projected)
    return projected


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(max(0, num_layers - 1)):
            layers.extend([nn.Linear(d, hidden_dim), nn.ReLU()])
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaterialFreeAdaptiGraphLower(nn.Module):
    """
    Lower point GNN.

    It encodes point history and point type, then propagates messages along
    provided point-level edges. It does not build object-object relations.
    """

    def __init__(self, cfg: PointHGNNConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        point_in = cfg.history_steps * cfg.point_coord_dim + cfg.num_point_types
        if cfg.use_explicit_point_velocity:
            point_in += cfg.point_coord_dim
        self.point_encoder = MLP(point_in, h, h)
        self.edge_type_emb = nn.Embedding(cfg.num_lower_edge_types, h)
        self.edge_encoder = MLP(h * 2 + h, h, h)
        self.edge_prop = MLP(h * 3, h, h)
        self.vertex_prop = MLP(h * 2, h, h)

    def forward(
        self,
        point_history: torch.Tensor,
        point_type: torch.Tensor,
        lower_edge_index: torch.Tensor,
        lower_edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """
        point_history: [B, P, T, D]
        point_type: [B, P]
        lower_edge_index: [B, E, 2], each pair is [sender, receiver]
        lower_edge_type: [B, E]
        returns point_h: [B, P, H]
        """
        bsz, num_points, hist, dim = point_history.shape
        if hist != self.cfg.history_steps or dim != self.cfg.point_coord_dim:
            raise ValueError("point_history shape does not match PointHGNNConfig")

        point_type_oh = F.one_hot(point_type.long(), num_classes=self.cfg.num_point_types).float()
        pieces = [point_history.reshape(bsz, num_points, hist * dim), point_type_oh]
        if self.cfg.use_explicit_point_velocity:
            if hist < 2:
                raise ValueError("explicit point velocity requires history_steps >= 2")
            pieces.append(point_history[:, :, -1, :] - point_history[:, :, -2, :])
        point_in = torch.cat(pieces, dim=-1)
        point_h = self.point_encoder(point_in)

        senders = lower_edge_index[..., 0].long()
        receivers = lower_edge_index[..., 1].long()
        batch_ids = torch.arange(bsz, device=point_history.device).unsqueeze(1)

        sender_h = point_h[batch_ids, senders]
        receiver_h = point_h[batch_ids, receivers]
        edge_type_h = self.edge_type_emb(lower_edge_type.long())
        edge_h = self.edge_encoder(torch.cat([sender_h, receiver_h, edge_type_h], dim=-1))

        for _ in range(self.cfg.lower_steps):
            sender_h = point_h[batch_ids, senders]
            receiver_h = point_h[batch_ids, receivers]
            edge_msg = self.edge_prop(torch.cat([sender_h, receiver_h, edge_h], dim=-1))
            agg = torch.zeros_like(point_h)
            agg.scatter_add_(1, receivers.unsqueeze(-1).expand_as(edge_msg), edge_msg)
            point_h = self.vertex_prop(torch.cat([point_h, agg], dim=-1))
            edge_h = edge_msg
        return point_h


class DeepSetsObjectInterface(nn.Module):
    """
    Interface from lower point features to upper object nodes.

    This uses Deep Sets-style normalized sum, i.e. mean pooling. No additional
    point encoder is introduced here; lower point features are pooled directly.
    """

    def __init__(self, cfg: PointHGNNConfig, input_dim: Optional[int] = None):
        super().__init__()
        self.cfg = cfg
        pooled_dim = input_dim or cfg.hidden_dim
        if cfg.pooling == "mean_var":
            pooled_dim *= 2
        self.proj = nn.Linear(pooled_dim, cfg.hidden_dim)

    def forward(self, point_h: torch.Tensor, object_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        point_h: [B, P, H]
        object_id: [B, P], values in [0, N-1] for object points.
        returns:
            object_h: [B, N, H]
            object_mask: [B, N]
        """
        bsz, _, hidden = point_h.shape
        nobj = self.cfg.num_objects
        valid = (object_id >= 0) & (object_id < nobj)
        safe_id = object_id.clamp(min=0, max=nobj - 1).long()
        counts = torch.zeros(bsz, nobj, 1, device=point_h.device, dtype=point_h.dtype)
        counts.scatter_add_(1, safe_id.unsqueeze(-1), valid.unsqueeze(-1).to(point_h.dtype))
        if self.cfg.pooling == "max":
            object_h = torch.full(
                (bsz, nobj, hidden),
                -torch.inf,
                device=point_h.device,
                dtype=point_h.dtype,
            )
            object_h.scatter_reduce_(
                1,
                safe_id.unsqueeze(-1).expand(-1, -1, hidden),
                point_h.masked_fill(~valid.unsqueeze(-1), -torch.inf),
                reduce="amax",
                include_self=True,
            )
            object_h = torch.where(torch.isfinite(object_h), object_h, torch.zeros_like(object_h))
        elif self.cfg.pooling in {"mean", "sum", "mean_var"}:
            object_h = torch.zeros(bsz, nobj, hidden, device=point_h.device, dtype=point_h.dtype)
            object_h.scatter_add_(1, safe_id.unsqueeze(-1).expand(-1, -1, hidden), point_h * valid.unsqueeze(-1))
            if self.cfg.pooling != "sum":
                object_h = object_h / counts.clamp_min(1.0)
            if self.cfg.pooling == "mean_var":
                second_moment = torch.zeros_like(object_h)
                second_moment.scatter_add_(
                    1,
                    safe_id.unsqueeze(-1).expand(-1, -1, hidden),
                    (
                        point_h.square()
                        * valid.unsqueeze(-1).to(dtype=point_h.dtype)
                    ).to(dtype=second_moment.dtype),
                )
                second_moment = second_moment / counts.clamp_min(1.0)
                variance = (second_moment - object_h.square()).clamp_min(0.0)
                object_h = torch.cat([object_h, variance], dim=-1)
        else:
            raise ValueError(f"Unknown pooling: {self.cfg.pooling}")
        object_mask = counts.squeeze(-1) > 0
        return self.proj(object_h), object_mask


class InteractionNetworkUpper(nn.Module):
    """
    Upper object-relation graph using Interaction Network-style computation.
    """

    def __init__(self, cfg: PointHGNNConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        self.action_encoder = MLP(cfg.action_dim, h, h)
        self.relation_model = MLP(h * 2 + cfg.upper_edge_dim, h, h)
        self.object_model = MLP(h * 3, h, h)

    def _object_centers(self, point_history: torch.Tensor, object_id: torch.Tensor) -> torch.Tensor:
        current = point_history[:, :, -1, :]
        bsz, _, dim = current.shape
        nobj = self.cfg.num_objects
        centers = torch.zeros(bsz, nobj, dim, device=current.device, dtype=current.dtype)
        counts = torch.zeros(bsz, nobj, 1, device=current.device, dtype=current.dtype)
        valid = (object_id >= 0) & (object_id < nobj)
        safe_id = object_id.clamp(min=0, max=nobj - 1).long()
        centers.scatter_add_(1, safe_id.unsqueeze(-1).expand(-1, -1, dim), current * valid.unsqueeze(-1))
        counts.scatter_add_(1, safe_id.unsqueeze(-1), valid.unsqueeze(-1).to(current.dtype))
        return centers / counts.clamp_min(1.0)

    def _upper_edges(self, point_history: torch.Tensor, object_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        centers = self._object_centers(point_history, object_id)
        bsz, nobj, _ = centers.shape
        senders = []
        receivers = []
        attrs = []
        for sender in range(nobj):
            for receiver in range(nobj):
                if sender == receiver:
                    continue
                senders.append(sender)
                receivers.append(receiver)
                rel = centers[:, receiver] - centers[:, sender]
                dist = torch.norm(rel, dim=-1, keepdim=True)
                near = (dist < self.cfg.near_threshold).to(rel.dtype)
                contact = (dist < self.cfg.contact_threshold).to(rel.dtype)
                attrs.append(torch.cat([dist, near, contact, rel], dim=-1))
        edge_index = torch.tensor([senders, receivers], device=point_history.device, dtype=torch.long)
        edge_attr = torch.stack(attrs, dim=1).reshape(bsz, len(senders), self.cfg.upper_edge_dim)
        return edge_index, edge_attr

    def _external_effects(
        self,
        action: torch.Tensor,
        target_object: Optional[torch.Tensor],
        object_h: torch.Tensor,
    ) -> torch.Tensor:
        bsz, nobj, hidden = object_h.shape
        if self.cfg.model_type == "no_action":
            return torch.zeros(bsz, nobj, hidden, device=object_h.device, dtype=object_h.dtype)
        action_h = self.action_encoder(action).unsqueeze(1).expand(-1, nobj, -1)
        if target_object is None:
            return action_h
        target = F.one_hot(target_object.long(), num_classes=nobj).float().unsqueeze(-1)
        return action_h * target

    def forward(
        self,
        object_h: torch.Tensor,
        point_history: torch.Tensor,
        object_id: torch.Tensor,
        action: torch.Tensor,
        target_object: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
        upper_edge_keep_mask: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
        upper_intervention: str = "normal",
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, nobj, hidden = object_h.shape
        edge_index, edge_attr = self._upper_edges(point_history, object_id)
        senders = edge_index[0]
        receivers = edge_index[1]
        x = self._external_effects(action, target_object, object_h)
        if object_mask is None:
            object_mask = torch.ones(bsz, nobj, device=object_h.device, dtype=torch.bool)
        node_valid = object_mask.unsqueeze(-1).to(object_h.dtype)
        edge_valid = (object_mask[:, senders] & object_mask[:, receivers]).unsqueeze(-1).to(object_h.dtype)
        if self.cfg.upper_edge_weighting == "hard":
            edge_valid = edge_valid * (
                edge_attr[..., :1] < self.cfg.near_threshold
            ).to(object_h.dtype)
        elif self.cfg.upper_edge_weighting == "soft":
            temperature = max(float(self.cfg.upper_edge_temperature), 1e-6)
            edge_valid = edge_valid * torch.sigmoid(
                (self.cfg.near_threshold - edge_attr[..., :1]) / temperature
            ).to(object_h.dtype)
        elif self.cfg.upper_edge_weighting != "none":
            raise ValueError(
                f"Unknown upper_edge_weighting: {self.cfg.upper_edge_weighting}"
            )
        if upper_edge_keep_mask is not None:
            if upper_edge_keep_mask.shape != edge_valid.shape[:2]:
                raise ValueError(
                    f"upper_edge_keep_mask has shape {upper_edge_keep_mask.shape}, "
                    f"expected {edge_valid.shape[:2]}"
                )
            edge_valid = edge_valid * upper_edge_keep_mask.unsqueeze(-1).to(object_h.dtype)
        x = x * node_valid
        h = object_h * node_valid
        h_zero = h
        last_msg = torch.zeros(bsz, len(senders), hidden, device=h.device, dtype=h.dtype)
        last_agg = torch.zeros(bsz, nobj, hidden, device=h.device, dtype=h.dtype)

        for _ in range(self.cfg.upper_steps):
            agg = torch.zeros(bsz, nobj, hidden, device=h.device, dtype=h.dtype)
            if self.cfg.model_type != "no_upper_edges" and upper_intervention != "delete_edges":
                msg_in = torch.cat([h[:, senders], h[:, receivers], edge_attr], dim=-1)
                msg = (
                    self.relation_model(msg_in)
                    * edge_valid
                    * float(self.cfg.upper_message_scale)
                )
                if upper_intervention == "reverse_receivers":
                    aggregation_receivers = senders
                else:
                    aggregation_receivers = receivers
                agg.scatter_add_(
                    1,
                    aggregation_receivers.view(1, -1, 1).expand(bsz, -1, hidden),
                    msg,
                )
                if self.cfg.upper_aggregation != "sum":
                    degree = torch.zeros(
                        bsz, nobj, 1, device=h.device, dtype=h.dtype
                    )
                    degree.scatter_add_(
                        1,
                        aggregation_receivers.view(1, -1, 1).expand(bsz, -1, 1),
                        edge_valid,
                    )
                    if self.cfg.upper_aggregation == "mean":
                        divisor = degree.clamp_min(1.0)
                    elif self.cfg.upper_aggregation == "sqrt_degree":
                        divisor = degree.clamp_min(1.0).sqrt()
                    else:
                        raise ValueError(
                            f"Unknown upper_aggregation: {self.cfg.upper_aggregation}"
                        )
                    agg = agg / divisor
                if upper_intervention == "shuffle_objects":
                    perm = torch.randperm(nobj, device=h.device)
                    agg = agg[:, perm]
                last_msg = msg
                last_agg = agg
            h = self.object_model(torch.cat([h, agg, x], dim=-1)) * node_valid
            h_zero = self.object_model(torch.cat([h_zero, torch.zeros_like(agg), x], dim=-1)) * node_valid
        if return_intermediates:
            return h, {
                "upper_edge_index": edge_index,
                "upper_edge_attr": edge_attr,
                "upper_edge_message": last_msg,
                "upper_aggregated_message": last_agg,
                "upper_zero_message_h": h_zero,
                "upper_full_h": h,
            }
        return h


class FiLMObjectFusion(nn.Module):
    def __init__(self, cfg: PointHGNNConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        self.gamma = MLP(h, h, h)
        self.beta = MLP(h, h, h)
        self.out = MLP(h, h, h)

    def forward(self, lower_object_h: torch.Tensor, upper_object_h: torch.Tensor) -> torch.Tensor:
        correction = self.out(
            self.gamma(upper_object_h) * lower_object_h + self.beta(upper_object_h)
        )
        if self.cfg.fusion_mode == "film":
            return correction
        if self.cfg.fusion_mode == "residual_film":
            return lower_object_h + correction
        raise ValueError(f"Unknown fusion_mode: {self.cfg.fusion_mode}")


class PointDeltaDecoder(nn.Module):
    def __init__(self, cfg: PointHGNNConfig):
        super().__init__()
        h = cfg.hidden_dim
        self.net = MLP(h * 2, h, cfg.point_coord_dim)

    def forward(self, point_h: torch.Tensor, fused_object_h: torch.Tensor, object_id: torch.Tensor) -> torch.Tensor:
        nobj = fused_object_h.shape[1]
        safe_id = object_id.clamp(min=0, max=nobj - 1).long()
        batch_ids = torch.arange(point_h.shape[0], device=point_h.device).unsqueeze(1)
        obj_per_point = fused_object_h[batch_ids, safe_id]
        return self.net(torch.cat([point_h, obj_per_point], dim=-1))


class FlatCrossObjectPointGNN(nn.Module):
    """
    Strong flat point-graph baseline.

    All points from all objects are placed in one directed point graph. This
    lets cross-object information flow directly at point level, without an
    explicit object layer or point-to-object-to-point hierarchy.
    """

    def __init__(self, cfg: PointHGNNConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        point_in = cfg.history_steps * cfg.point_coord_dim + cfg.num_point_types
        if cfg.use_explicit_point_velocity:
            point_in += cfg.point_coord_dim
        self.point_encoder = MLP(point_in, h, h)
        self.action_encoder = MLP(cfg.action_dim, h, h)
        self.edge_model = MLP(h * 2 + cfg.upper_edge_dim, h, h)
        self.node_model = MLP(h * 3, h, h)
        self.decoder = MLP(h, h, cfg.point_coord_dim)

    def _dense_edges(self, num_points: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = torch.arange(num_points, device=device)
        senders = ids.repeat_interleave(num_points)
        receivers = ids.repeat(num_points)
        keep = senders != receivers
        return senders[keep], receivers[keep]

    def _edge_attr(self, current: torch.Tensor, senders: torch.Tensor, receivers: torch.Tensor) -> torch.Tensor:
        rel = current[:, receivers] - current[:, senders]
        dist = torch.norm(rel, dim=-1, keepdim=True)
        near = (dist < self.cfg.near_threshold).to(rel.dtype)
        contact = (dist < self.cfg.contact_threshold).to(rel.dtype)
        return torch.cat([dist, near, contact, rel], dim=-1)

    def _external_effects(
        self,
        action: torch.Tensor,
        target_object: Optional[torch.Tensor],
        object_id: torch.Tensor,
        point_h: torch.Tensor,
    ) -> torch.Tensor:
        bsz, num_points, hidden = point_h.shape
        action_h = self.action_encoder(action).unsqueeze(1).expand(-1, num_points, -1)
        if target_object is None:
            return action_h
        target_mask = object_id == target_object.view(-1, 1)
        return action_h * target_mask.unsqueeze(-1).to(point_h.dtype)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        point_history = batch["point_history"]
        point_type = batch["point_type"]
        object_id = batch["object_id"]
        bsz, num_points, hist, dim = point_history.shape
        point_type_oh = F.one_hot(point_type.long(), num_classes=self.cfg.num_point_types).float()
        pieces = [point_history.reshape(bsz, num_points, hist * dim), point_type_oh]
        if self.cfg.use_explicit_point_velocity:
            pieces.append(point_history[:, :, -1, :] - point_history[:, :, -2, :])
        point_h = self.point_encoder(torch.cat(pieces, dim=-1))

        senders, receivers = self._dense_edges(num_points, point_history.device)
        current = point_history[:, :, -1, :]
        edge_attr = self._edge_attr(current, senders, receivers)
        external = self._external_effects(batch["action"], batch.get("target_object"), object_id, point_h)

        steps = self.cfg.lower_steps + self.cfg.upper_steps
        for _ in range(steps):
            msg = self.edge_model(torch.cat([point_h[:, senders], point_h[:, receivers], edge_attr], dim=-1))
            agg = torch.zeros_like(point_h)
            agg.scatter_add_(1, receivers.view(1, -1, 1).expand(bsz, -1, self.cfg.hidden_dim), msg)
            point_h = self.node_model(torch.cat([point_h, agg, external], dim=-1))

        point_delta = self.decoder(point_h)
        next_point = current + point_delta
        zeros = torch.zeros(bsz, self.cfg.num_objects, self.cfg.hidden_dim, device=point_h.device, dtype=point_h.dtype)
        return {
            "point_delta": point_delta,
            "next_point": next_point,
            "point_h": point_h,
            "lower_object_h": zeros,
            "upper_object_h": zeros,
            "fused_object_h": zeros,
            "object_mask": torch.ones(bsz, self.cfg.num_objects, device=point_h.device, dtype=torch.bool),
        }


class PointHierarchicalWorldModel(nn.Module):
    """
    Full point-input model.

    Expected batch keys:
        point_history: [B, P, T, D]
        point_type: [B, P]
        object_id: [B, P], object points use 0..N-1; non-object points can use -1
        lower_edge_index: [B, E, 2]
        lower_edge_type: [B, E]
        action: [B, A]
        target_object: optional [B]
    """

    def __init__(self, cfg: PointHGNNConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.model_type == "flat_cross_object":
            self.flat = FlatCrossObjectPointGNN(cfg)
            return
        self.lower = MaterialFreeAdaptiGraphLower(cfg)
        if cfg.object_input == "prediction":
            self.preliminary_decoder = MLP(cfg.hidden_dim, cfg.hidden_dim, cfg.point_coord_dim)
            self.object_interface = DeepSetsObjectInterface(cfg, input_dim=cfg.point_coord_dim)
        elif cfg.object_input == "hidden":
            self.object_interface = DeepSetsObjectInterface(cfg)
        else:
            raise ValueError(f"Unknown object_input: {cfg.object_input}")
        self.upper = InteractionNetworkUpper(cfg)
        self.fusion = FiLMObjectFusion(cfg)
        self.decoder = PointDeltaDecoder(cfg)

    def forward(self, batch: Dict[str, torch.Tensor], return_intermediates: bool = False) -> Dict[str, torch.Tensor]:
        if self.cfg.model_type == "flat_cross_object":
            return self.flat(batch)
        point_history = batch["point_history"]
        point_h = self.lower(
            point_history=point_history,
            point_type=batch["point_type"],
            lower_edge_index=batch["lower_edge_index"],
            lower_edge_type=batch["lower_edge_type"],
        )
        interface_input = (
            self.preliminary_decoder(point_h)
            if self.cfg.object_input == "prediction"
            else point_h
        )
        lower_object_h, object_mask = self.object_interface(interface_input, batch["object_id"])
        if self.cfg.model_type == "lower_only":
            fused_object_h = lower_object_h
            point_delta = self.decoder(point_h, fused_object_h, batch["object_id"])
            current_point = point_history[:, :, -1, :]
            next_point = current_point + point_delta
            if self.cfg.rigid_output_projection:
                next_point = project_points_to_rigid_motion(
                    current_point, next_point, batch["object_id"], self.cfg.num_objects
                )
                point_delta = next_point - current_point
            return {
                "point_delta": point_delta,
                "next_point": next_point,
                "point_h": point_h,
                "lower_object_h": lower_object_h,
                "upper_object_h": torch.zeros_like(lower_object_h),
                "fused_object_h": fused_object_h,
                "object_mask": object_mask,
            }
        upper_result = self.upper(
            object_h=lower_object_h,
            point_history=point_history,
            object_id=batch["object_id"],
            action=batch["action"],
            target_object=batch.get("target_object"),
            object_mask=object_mask,
            upper_edge_keep_mask=batch.get("upper_edge_keep_mask"),
            return_intermediates=return_intermediates,
            upper_intervention=batch.get("upper_intervention", "normal"),
        )
        if return_intermediates:
            upper_object_h, upper_intermediates = upper_result
        else:
            upper_object_h = upper_result
            upper_intermediates = {}
        fused_object_h = self.fusion(lower_object_h, upper_object_h)
        point_delta = self.decoder(point_h, fused_object_h, batch["object_id"])
        current_point = point_history[:, :, -1, :]
        next_point = current_point + point_delta
        if self.cfg.rigid_output_projection:
            next_point = project_points_to_rigid_motion(
                current_point, next_point, batch["object_id"], self.cfg.num_objects
            )
            point_delta = next_point - current_point
        result = {
            "point_delta": point_delta,
            "next_point": next_point,
            "point_h": point_h,
            "lower_object_h": lower_object_h,
            "upper_object_h": upper_object_h,
            "fused_object_h": fused_object_h,
            "object_mask": object_mask,
        }
        if return_intermediates:
            result.update(upper_intermediates)
        return result


def _demo_batch(cfg: PointHGNNConfig, batch_size: int = 2, points_per_object: int = 8) -> Dict[str, torch.Tensor]:
    nobj = cfg.num_objects
    total_points = nobj * points_per_object
    point_history = torch.randn(batch_size, total_points, cfg.history_steps, cfg.point_coord_dim) * 0.1
    object_ids = torch.arange(nobj).repeat_interleave(points_per_object)
    object_id = object_ids.unsqueeze(0).expand(batch_size, -1).clone()
    point_type = torch.zeros(batch_size, total_points, dtype=torch.long)

    edges = []
    edge_types = []
    for obj in range(nobj):
        start = obj * points_per_object
        ids = list(range(start, start + points_per_object))
        for sender in ids:
            for receiver in ids:
                if sender != receiver:
                    edges.append([sender, receiver])
                    edge_types.append(0)
    lower_edge_index = torch.tensor(edges, dtype=torch.long).unsqueeze(0).expand(batch_size, -1, -1).clone()
    lower_edge_type = torch.tensor(edge_types, dtype=torch.long).unsqueeze(0).expand(batch_size, -1).clone()

    return {
        "point_history": point_history,
        "point_type": point_type,
        "object_id": object_id,
        "lower_edge_index": lower_edge_index,
        "lower_edge_type": lower_edge_type,
        "action": torch.randn(batch_size, cfg.action_dim),
        "target_object": torch.randint(0, nobj, (batch_size,)),
    }


if __name__ == "__main__":
    cfg = PointHGNNConfig()
    model = PointHierarchicalWorldModel(cfg)
    out = model(_demo_batch(cfg))
    for key, value in out.items():
        print(key, tuple(value.shape))
