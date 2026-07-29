from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.point_graph_dataset import _box_particles, _intra_object_edges
from model.point_hierarchical_world_model import PointHGNNConfig, PointHierarchicalWorldModel
from model.point_kinematics import (
    object_kinematics,
    object_pairwise_distance_error,
    object_penetration_depth,
    object_procrustes_residual,
    object_rotation_delta,
    wrap_angle_torch,
)


def episode_arrays(path: Path, points_per_object: int) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        states = data["states"].astype(np.float32)
        return {
            "points": np.stack([_box_particles(state, points_per_object) for state in states], axis=0),
            "target": np.array(data["target_id"], dtype=np.int64),
            "action": np.array(
                [
                    float(data["push_direction"][0]),
                    float(data["push_direction"][1]),
                    float(data["push_force"]),
                    0.0,
                ],
                dtype=np.float32,
            ),
            "layout": str(data["layout"].item()) if "layout" in data else "unknown",
        }


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop point-world-model rollout evaluation.")
    parser.add_argument("--data", type=Path, default=Path("balanced_pilot_300_unbiased"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 20, 40])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--points-per-object", type=int, default=12)
    parser.add_argument("--failure-rmse", type=float, default=0.05)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-objects-override", type=int, default=None)
    parser.add_argument(
        "--rigid-output-projection",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Project each predicted object's points onto its best rigid-body motion.",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = PointHGNNConfig(**checkpoint["config"])
    if args.num_objects_override is not None:
        cfg.num_objects = args.num_objects_override
    cfg.rigid_output_projection = args.rigid_output_projection
    model = PointHierarchicalWorldModel(cfg)
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device)
    model = model.to(device).eval()

    files = sorted((args.data / args.split).rglob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No episodes under {args.data / args.split}")
    requested_max = max(args.horizons)
    start = cfg.history_steps - 1
    all_rows: dict[int, dict[str, list[float]]] = {}
    grouped_rows: dict[str, dict[int, dict[str, list[float]]]] = {}
    failure_times: list[int] = []
    first_penetration_times: list[int] = []
    clipped_episodes = 0

    edges, edge_types = _intra_object_edges(cfg.num_objects, args.points_per_object)
    total_points = cfg.num_objects * args.points_per_object
    object_id_np = np.repeat(np.arange(cfg.num_objects, dtype=np.int64), args.points_per_object)
    point_type_np = np.zeros(total_points, dtype=np.int64)

    for offset in range(0, len(files), args.batch_size):
        batch_files = files[offset : offset + args.batch_size]
        episodes = [episode_arrays(path, args.points_per_object) for path in batch_files]
        available = min(item["points"].shape[0] - start - 1 for item in episodes)
        rollout_steps = min(requested_max, available)
        clipped_episodes += sum(item["points"].shape[0] - start - 1 < requested_max for item in episodes)
        if rollout_steps < 1:
            continue

        gt = torch.as_tensor(np.stack([item["points"] for item in episodes]), device=device)
        point_history = gt[:, start - cfg.history_steps + 1 : start + 1].permute(0, 2, 1, 3).contiguous()
        reference = point_history[:, :, -1].clone()
        batch_size = len(episodes)
        object_id = torch.as_tensor(
            np.broadcast_to(object_id_np, (batch_size, total_points)).copy(),
            device=device,
        )
        point_type = torch.as_tensor(
            np.broadcast_to(point_type_np, (batch_size, total_points)).copy(),
            device=device,
        )
        lower_edge_index = torch.as_tensor(
            np.broadcast_to(edges, (batch_size, *edges.shape)).copy(),
            device=device,
        )
        lower_edge_type = torch.as_tensor(
            np.broadcast_to(edge_types, (batch_size, edge_types.shape[0])).copy(),
            device=device,
        )
        action = torch.as_tensor(np.stack([item["action"] for item in episodes]), device=device)
        target = torch.as_tensor(np.stack([item["target"] for item in episodes]), device=device)
        batch_failure = torch.full((batch_size,), rollout_steps + 1, dtype=torch.long, device=device)
        batch_first_penetration = torch.full(
            (batch_size,), rollout_steps + 1, dtype=torch.long, device=device
        )

        for step in range(1, rollout_steps + 1):
            model_batch = {
                "point_history": point_history,
                "point_type": point_type,
                "object_id": object_id,
                "lower_edge_index": lower_edge_index,
                "lower_edge_type": lower_edge_type,
                "action": action,
                "target_object": target,
                "current_point": point_history[:, :, -1],
                "prev_point": point_history[:, :, -2],
            }
            with torch.no_grad(), torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(args.amp and device.type == "cuda"),
            ):
                prediction = model(model_batch)["next_point"]
            truth = gt[:, start + step]
            squared = (prediction - truth).pow(2)
            per_sample_mse = squared.mean(dim=(1, 2))
            per_object_point_mse = squared.reshape(
                batch_size, cfg.num_objects, args.points_per_object, 2
            ).mean(dim=(2, 3))
            failed_now = (batch_failure == rollout_steps + 1) & (per_sample_mse.sqrt() > args.failure_rmse)
            batch_failure[failed_now] = step

            pred_center, _ = object_kinematics(prediction, object_id, cfg.num_objects)
            truth_center, _ = object_kinematics(truth, object_id, cfg.num_objects)
            com_error = torch.norm(pred_center - truth_center, dim=-1).mean(dim=1)
            pred_rotation = object_rotation_delta(reference, prediction, object_id, cfg.num_objects)
            truth_rotation = object_rotation_delta(reference, truth, object_id, cfg.num_objects)
            rotation_error = torch.abs(wrap_angle_torch(pred_rotation - truth_rotation)).mean(dim=1)
            per_object_com_error = torch.norm(pred_center - truth_center, dim=-1)
            per_object_rotation_error = torch.abs(
                wrap_angle_torch(pred_rotation - truth_rotation)
            )
            object_indices = torch.arange(cfg.num_objects, device=device).view(1, -1)
            target_mask = object_indices == target.view(-1, 1)
            non_target_mask = ~target_mask
            target_point_mse = (per_object_point_mse * target_mask).sum(dim=1)
            non_target_point_mse = (
                per_object_point_mse * non_target_mask
            ).sum(dim=1) / non_target_mask.sum(dim=1).clamp_min(1)
            target_com_error = (per_object_com_error * target_mask).sum(dim=1)
            non_target_com_error = (
                per_object_com_error * non_target_mask
            ).sum(dim=1) / non_target_mask.sum(dim=1).clamp_min(1)
            target_rotation_error = (per_object_rotation_error * target_mask).sum(dim=1)
            non_target_rotation_error = (
                per_object_rotation_error * non_target_mask
            ).sum(dim=1) / non_target_mask.sum(dim=1).clamp_min(1)
            rigidity_error = object_pairwise_distance_error(reference, prediction, object_id, cfg.num_objects).mean(dim=1)
            procrustes = object_procrustes_residual(reference, prediction, object_id, cfg.num_objects).mean(dim=1)
            penetration_depth = object_penetration_depth(
                prediction, cfg.num_objects, args.points_per_object
            )
            penetrating = penetration_depth > 0
            any_penetration = penetrating.any(dim=1)
            first_now = (batch_first_penetration == rollout_steps + 1) & any_penetration
            batch_first_penetration[first_now] = step

            row = all_rows.setdefault(
                step,
                {
                    "point_mse": [],
                    "point_rmse": [],
                    "com_error": [],
                    "rotation_error": [],
                    "rigidity_error": [],
                    "procrustes_residual": [],
                    "penetrating_pair_rate": [],
                    "any_penetration": [],
                    "max_penetration_depth": [],
                    "target_point_mse": [],
                    "non_target_point_mse": [],
                    "target_com_error": [],
                    "non_target_com_error": [],
                    "target_rotation_error": [],
                    "non_target_rotation_error": [],
                },
            )
            tensors = {
                "point_mse": per_sample_mse,
                "point_rmse": per_sample_mse.sqrt(),
                "com_error": com_error,
                "rotation_error": rotation_error,
                "rigidity_error": rigidity_error,
                "procrustes_residual": procrustes,
                "penetrating_pair_rate": penetrating.float().mean(dim=1),
                "any_penetration": any_penetration.float(),
                "max_penetration_depth": penetration_depth.max(dim=1).values,
                "target_point_mse": target_point_mse,
                "non_target_point_mse": non_target_point_mse,
                "target_com_error": target_com_error,
                "non_target_com_error": non_target_com_error,
                "target_rotation_error": target_rotation_error,
                "non_target_rotation_error": non_target_rotation_error,
            }
            for key, tensor in tensors.items():
                row[key].extend(tensor.detach().cpu().tolist())
            for local_index, episode in enumerate(episodes):
                layout = episode["layout"]
                density_group = "sparse" if layout == "separated" else "dense"
                for group in [f"layout:{layout}", f"density:{density_group}"]:
                    group_row = grouped_rows.setdefault(group, {}).setdefault(
                        step, {key: [] for key in tensors}
                    )
                    for key, tensor in tensors.items():
                        group_row[key].append(float(tensor[local_index].detach().cpu()))
            point_history = torch.cat([point_history[:, :, 1:], prediction.unsqueeze(2)], dim=2)
        failure_times.extend(batch_failure.detach().cpu().tolist())
        first_penetration_times.extend(batch_first_penetration.detach().cpu().tolist())

    curve = []
    for step in sorted(all_rows):
        curve.append({"horizon": step, **{key: mean(values) for key, values in all_rows[step].items()}})
    requested = {}
    for horizon in args.horizons:
        available_horizon = min(horizon, max(all_rows))
        requested[str(horizon)] = {
            **next(row for row in curve if row["horizon"] == available_horizon),
            "requested_horizon": horizon,
            "clipped": available_horizon != horizon,
        }
    grouped_requested = {}
    for group, steps in grouped_rows.items():
        grouped_requested[group] = {}
        max_group_horizon = max(steps)
        for horizon in args.horizons:
            available_horizon = min(horizon, max_group_horizon)
            grouped_requested[group][str(horizon)] = {
                "horizon": available_horizon,
                "requested_horizon": horizon,
                "clipped": available_horizon != horizon,
                **{
                    key: mean(values)
                    for key, values in steps[available_horizon].items()
                },
            }
    result = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "split": args.split,
        "episodes": len(files),
        "requested_horizons": args.horizons,
        "max_available_horizon": max(all_rows),
        "episodes_clipped_at_requested_max": clipped_episodes,
        "failure_rmse_threshold": args.failure_rmse,
        "mean_failure_time": mean(failure_times),
        "failure_rate_within_available_horizon": mean(
            [float(value <= max(all_rows)) for value in failure_times]
        ),
        "mean_first_penetration_time": mean(first_penetration_times),
        "penetration_rate_within_available_horizon": mean(
            [float(value <= max(all_rows)) for value in first_penetration_times]
        ),
        "horizons": requested,
        "group_horizons": grouped_requested,
        "curve": curve,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    with args.out_json.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    print(json.dumps({key: value for key, value in result.items() if key != "curve"}, indent=2))


if __name__ == "__main__":
    main()
