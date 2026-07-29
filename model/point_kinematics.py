from __future__ import annotations

import torch


def wrap_angle_torch(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def object_kinematics(points: torch.Tensor, object_id: torch.Tensor, num_objects: int):
    """
    Recover center and a yaw proxy from point clouds.

    points: [B, P, 2]
    object_id: [B, P]
    returns:
        centers: [B, N, 2]
        yaw_proxy: [B, N]
    """
    bsz = points.shape[0]
    centers = []
    yaws = []
    for obj in range(num_objects):
        mask = object_id == obj
        count = mask.sum(dim=1).clamp_min(1).to(points.dtype).view(bsz, 1)
        center = (points * mask.unsqueeze(-1)).sum(dim=1) / count
        centered = (points - center.unsqueeze(1)) * mask.unsqueeze(-1)
        cov = torch.matmul(centered.transpose(1, 2), centered) / count.view(bsz, 1, 1)
        _, eigvecs = torch.linalg.eigh(cov)
        axis = eigvecs[:, :, -1]
        yaw = torch.atan2(axis[:, 1], axis[:, 0])
        centers.append(center)
        yaws.append(yaw)
    return torch.stack(centers, dim=1), torch.stack(yaws, dim=1)


def object_rotation_delta(
    reference_points: torch.Tensor,
    next_points: torch.Tensor,
    object_id: torch.Tensor,
    num_objects: int,
) -> torch.Tensor:
    """
    Estimate each object's planar rotation from matched point sets.

    This avoids PCA axis flips by measuring the least-squares 2D rotation that
    aligns the current point cloud to the next point cloud for each object.

    reference_points: [B, P, 2]
    next_points: [B, P, 2]
    object_id: [B, P]
    returns: [B, N] rotation delta in radians
    """
    deltas = []
    for obj in range(num_objects):
        mask = object_id == obj
        count = mask.sum(dim=1).clamp_min(1).to(reference_points.dtype).view(-1, 1)

        ref_center = (reference_points * mask.unsqueeze(-1)).sum(dim=1) / count
        nxt_center = (next_points * mask.unsqueeze(-1)).sum(dim=1) / count

        ref = (reference_points - ref_center.unsqueeze(1)) * mask.unsqueeze(-1)
        nxt = (next_points - nxt_center.unsqueeze(1)) * mask.unsqueeze(-1)

        dot = (ref[..., 0] * nxt[..., 0] + ref[..., 1] * nxt[..., 1]).sum(dim=1)
        cross = (ref[..., 0] * nxt[..., 1] - ref[..., 1] * nxt[..., 0]).sum(dim=1)
        deltas.append(torch.atan2(cross, dot))
    return torch.stack(deltas, dim=1)


def object_pairwise_distance_error(
    reference_points: torch.Tensor,
    predicted_points: torch.Tensor,
    object_id: torch.Tensor,
    num_objects: int,
) -> torch.Tensor:
    """
    Measure whether predicted points preserve within-object pairwise distances.

    Returns [B, N]. Lower is more rigid. This does not use the ground-truth next
    state; it checks whether the model's point output is internally rigid.
    """
    errors = []
    for obj in range(num_objects):
        # The current dataset has consistent object membership within a batch.
        mask = object_id[0] == obj
        ref = reference_points[:, mask]
        pred = predicted_points[:, mask]
        ref_dist = torch.cdist(ref, ref)
        pred_dist = torch.cdist(pred, pred)
        errors.append(torch.mean(torch.abs(pred_dist - ref_dist), dim=(1, 2)))
    return torch.stack(errors, dim=1)


def object_procrustes_residual(
    reference_points: torch.Tensor,
    predicted_points: torch.Tensor,
    object_id: torch.Tensor,
    num_objects: int,
) -> torch.Tensor:
    """
    Residual after fitting the best 2D rigid transform from reference to predicted.

    Returns [B, N] mean squared residual. Lower means the predicted point motion
    is closer to one shared SE(2) transform per object.
    """
    residuals = []
    for obj in range(num_objects):
        mask = object_id[0] == obj
        ref_points = reference_points[:, mask]
        pred_points = predicted_points[:, mask]
        ref_center = ref_points.mean(dim=1, keepdim=True)
        pred_center = pred_points.mean(dim=1, keepdim=True)
        ref = ref_points - ref_center
        pred = pred_points - pred_center

        dot = (ref[..., 0] * pred[..., 0] + ref[..., 1] * pred[..., 1]).sum(dim=1)
        cross = (ref[..., 0] * pred[..., 1] - ref[..., 1] * pred[..., 0]).sum(dim=1)
        theta = torch.atan2(cross, dot)
        cos_t = torch.cos(theta).view(-1, 1)
        sin_t = torch.sin(theta).view(-1, 1)
        aligned = torch.stack(
            [
                cos_t * ref[..., 0] - sin_t * ref[..., 1],
                sin_t * ref[..., 0] + cos_t * ref[..., 1],
            ],
            dim=-1,
        ) + pred_center
        residuals.append(torch.mean(torch.sum((pred_points - aligned) ** 2, dim=-1), dim=1))
    return torch.stack(residuals, dim=1)
def object_pair_separation_margin(
    points: torch.Tensor,
    num_objects: int,
    points_per_object: int,
) -> torch.Tensor:
    """Minimum SAT overlap for every unordered pair of predicted 2-D boxes.

    Positive values indicate penetration on every separating axis. Negative
    values indicate separation and their magnitude is a conservative gap.
    """
    if points_per_object < 8:
        raise ValueError("penetration evaluation requires at least 8 points per object")
    batch = points.shape[0]
    shaped = points.reshape(batch, num_objects, points_per_object, 2)
    corners = shaped[:, :, [0, 2, 7, 5], :]
    axis_x = torch.nn.functional.normalize(corners[:, :, 3] - corners[:, :, 0], dim=-1)
    axis_y = torch.nn.functional.normalize(corners[:, :, 1] - corners[:, :, 0], dim=-1)
    pair_margins = []
    for first in range(num_objects):
        for second in range(first + 1, num_objects):
            axes = torch.stack(
                [axis_x[:, first], axis_y[:, first], axis_x[:, second], axis_y[:, second]],
                dim=1,
            )
            proj_first = torch.einsum("bcd,bad->bac", corners[:, first], axes)
            proj_second = torch.einsum("bcd,bad->bac", corners[:, second], axes)
            overlap = torch.minimum(proj_first.max(dim=-1).values, proj_second.max(dim=-1).values)
            overlap -= torch.maximum(proj_first.min(dim=-1).values, proj_second.min(dim=-1).values)
            pair_margins.append(overlap.min(dim=-1).values)
    if not pair_margins:
        return torch.zeros(batch, 0, device=points.device, dtype=points.dtype)
    return torch.stack(pair_margins, dim=1)


def object_penetration_depth(
    points: torch.Tensor,
    num_objects: int,
    points_per_object: int,
) -> torch.Tensor:
    margin = object_pair_separation_margin(points, num_objects, points_per_object)
    return margin.clamp_min(0.0)
