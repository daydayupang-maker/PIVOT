from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.generate_planar_push_dataset import add_box, add_pusher, box_state, create_space
from data.point_graph_dataset import _box_particles, _intra_object_edges
from model.point_hierarchical_world_model import PointHGNNConfig, PointHierarchicalWorldModel
from model.point_kinematics import object_penetration_depth, object_rotation_delta, wrap_angle_torch


def parse_checkpoints(items: list[str]) -> dict[str, Path]:
    result = {}
    for item in items:
        name, path = item.split("=", maxsplit=1)
        result[name] = Path(path)
    return result


def parse_named_ints(items: list[str]) -> dict[str, int]:
    result = {}
    for item in items:
        name, value = item.split("=", maxsplit=1)
        result[name] = int(value)
    return result


def select_scene_files(data: Path, split: str, num_scenes: int, balanced: bool) -> list[Path]:
    files = sorted((data / split).rglob("*.npz"))
    if not balanced:
        return files[:num_scenes]
    by_bucket: dict[str, list[Path]] = {}
    for path in files:
        by_bucket.setdefault(path.parent.name, []).append(path)
    if len(by_bucket) < 2:
        return files[:num_scenes]
    selected: list[Path] = []
    buckets = sorted(by_bucket)
    index = 0
    while len(selected) < num_scenes:
        added = False
        for bucket in buckets:
            if index < len(by_bucket[bucket]) and len(selected) < num_scenes:
                selected.append(by_bucket[bucket][index])
                added = True
        if not added:
            break
        index += 1
    return selected


def simulate_action(
    initial_state: np.ndarray,
    target: int,
    action: np.ndarray,
    horizon: int,
    dt: float,
    pusher_distance: float,
) -> np.ndarray:
    direction = action[:2] / max(float(np.linalg.norm(action[:2])), 1e-8)
    force = float(action[2])
    space = create_space()
    bodies = []
    sizes = []
    for row in initial_state:
        size = (float(row[6]), float(row[7]), float(row[8]))
        body, _ = add_box(space, row[:2], size, friction=0.7)
        body.angle = float(row[2])
        body.velocity = (0.0, 0.0)
        body.angular_velocity = 0.0
        bodies.append(body)
        sizes.append(size)
    start = initial_state[target, :2] - direction * pusher_distance
    pusher, _ = add_pusher(space, start)
    pusher.velocity = tuple((direction * force).tolist())
    states = [np.stack([box_state(body, sizes[index]) for index, body in enumerate(bodies)])]
    for _ in range(horizon):
        space.step(dt)
        states.append(
            np.stack([box_state(body, sizes[index]) for index, body in enumerate(bodies)])
        )
    return np.stack(states).astype(np.float32)


def sample_actions(rng: np.random.Generator, candidates: int) -> np.ndarray:
    angle = rng.uniform(-math.pi, math.pi, size=candidates)
    force = rng.uniform(0.25, 2.0, size=candidates)
    return np.stack([np.cos(angle), np.sin(angle), force, np.zeros(candidates)], axis=-1).astype(
        np.float32
    )


def cem_actions(
    rng: np.random.Generator,
    model: PointHierarchicalWorldModel,
    state_history: np.ndarray,
    target: int,
    goal: np.ndarray,
    candidates: int,
    iterations: int,
    elite_fraction: float,
    smoothing: float,
    horizon: int,
    points_per_object: int,
    batch_size: int,
    device: torch.device,
    amp: bool,
    rotation_weight: float,
    collateral_weight: float,
    penetration_weight: float,
) -> tuple[np.ndarray, float]:
    """Optimize one push in angle-force space with the cross-entropy method."""
    mean_angle = 0.0
    mean_force = (0.25 + 2.0) / 2.0
    std_angle = math.pi
    std_force = (2.0 - 0.25) / math.sqrt(12.0)
    elite_count = max(2, int(math.ceil(candidates * elite_fraction)))
    best_action: np.ndarray | None = None
    best_cost = float("inf")
    for iteration in range(iterations):
        if iteration == 0:
            angles = rng.uniform(-math.pi, math.pi, size=candidates)
            forces = rng.uniform(0.25, 2.0, size=candidates)
        else:
            angles = rng.normal(mean_angle, max(std_angle, 0.05), size=candidates)
            forces = np.clip(rng.normal(mean_force, max(std_force, 0.03), size=candidates), 0.25, 2.0)
        actions = np.stack(
            [np.cos(angles), np.sin(angles), forces, np.zeros(candidates)], axis=-1
        ).astype(np.float32)
        costs = model_costs(
            model, state_history, target, goal, actions, horizon, points_per_object,
            batch_size, device, amp, rotation_weight, collateral_weight, penetration_weight,
        )
        order = np.argsort(costs)
        if float(costs[order[0]]) < best_cost:
            best_cost = float(costs[order[0]])
            best_action = actions[order[0]].copy()
        elite_angles = angles[order[:elite_count]]
        elite_forces = forces[order[:elite_count]]
        elite_angle_mean = math.atan2(float(np.sin(elite_angles).mean()), float(np.cos(elite_angles).mean()))
        angle_residual = np.arctan2(
            np.sin(elite_angles - elite_angle_mean), np.cos(elite_angles - elite_angle_mean)
        )
        new_angle_std = max(float(np.sqrt(np.mean(angle_residual**2))), 0.05)
        new_force_std = max(float(np.std(elite_forces)), 0.03)
        angle_step = math.atan2(
            math.sin(elite_angle_mean - mean_angle), math.cos(elite_angle_mean - mean_angle)
        )
        mean_angle = mean_angle + smoothing * angle_step
        mean_force = (1.0 - smoothing) * mean_force + smoothing * float(elite_forces.mean())
        std_angle = (1.0 - smoothing) * std_angle + smoothing * new_angle_std
        std_force = (1.0 - smoothing) * std_force + smoothing * new_force_std
    if best_action is None:
        raise RuntimeError("CEM produced no action")
    return best_action, best_cost


def model_costs(
    model: PointHierarchicalWorldModel,
    state_history: np.ndarray,
    target: int,
    goal: np.ndarray,
    actions: np.ndarray,
    horizon: int,
    points_per_object: int,
    batch_size: int,
    device: torch.device,
    amp: bool,
    rotation_weight: float,
    collateral_weight: float,
    penetration_weight: float,
) -> np.ndarray:
    count = state_history.shape[1]
    history_points = np.stack(
        [
            np.stack([_box_particles(state, points_per_object) for state in state_history], axis=0)
            for _ in range(1)
        ],
        axis=0,
    )[0]
    history_points = history_points.transpose(1, 0, 2)
    edges, edge_types = _intra_object_edges(count, points_per_object)
    object_id_np = np.repeat(np.arange(count, dtype=np.int64), points_per_object)
    point_type_np = np.zeros(count * points_per_object, dtype=np.int64)
    costs = []
    for offset in range(0, len(actions), batch_size):
        action_chunk = actions[offset : offset + batch_size]
        batch = len(action_chunk)
        point_history = torch.as_tensor(
            np.broadcast_to(history_points, (batch, *history_points.shape)).copy(),
            device=device,
        )
        initial_points = point_history[:, :, -1].clone()
        object_id = torch.as_tensor(
            np.broadcast_to(object_id_np, (batch, len(object_id_np))).copy(), device=device
        )
        point_type = torch.as_tensor(
            np.broadcast_to(point_type_np, (batch, len(point_type_np))).copy(), device=device
        )
        lower_edge_index = torch.as_tensor(
            np.broadcast_to(edges, (batch, *edges.shape)).copy(), device=device
        )
        lower_edge_type = torch.as_tensor(
            np.broadcast_to(edge_types, (batch, len(edge_types))).copy(), device=device
        )
        action = torch.as_tensor(action_chunk, device=device)
        target_tensor = torch.full((batch,), target, dtype=torch.long, device=device)
        for _ in range(horizon):
            model_batch = {
                "point_history": point_history,
                "point_type": point_type,
                "object_id": object_id,
                "lower_edge_index": lower_edge_index,
                "lower_edge_type": lower_edge_type,
                "action": action,
                "target_object": target_tensor,
            }
            with torch.no_grad(), torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(amp and device.type == "cuda"),
            ):
                prediction = model(model_batch)["next_point"]
            point_history = torch.cat([point_history[:, :, 1:], prediction.unsqueeze(2)], dim=2)

        shaped = prediction.reshape(batch, count, points_per_object, 2)
        centers = shaped.mean(dim=2)
        position_cost = (centers[:, target] - torch.as_tensor(goal[:2], device=device)).square().sum(
            dim=-1
        )
        predicted_rotation = object_rotation_delta(
            initial_points, prediction, object_id, count
        )[:, target]
        goal_delta = float(
            math.atan2(
                math.sin(float(goal[2] - state_history[-1, target, 2])),
                math.cos(float(goal[2] - state_history[-1, target, 2])),
            )
        )
        rotation_cost = torch.abs(
            wrap_angle_torch(predicted_rotation - goal_delta)
        )
        initial_centers = initial_points.reshape(batch, count, points_per_object, 2).mean(dim=2)
        non_target = torch.arange(count, device=device) != target
        collateral = torch.norm(
            centers[:, non_target] - initial_centers[:, non_target], dim=-1
        ).sum(dim=-1)
        penetration = object_penetration_depth(
            prediction, count, points_per_object
        ).max(dim=1).values
        total = (
            position_cost
            + rotation_weight * rotation_cost
            + collateral_weight * collateral
            + penetration_weight * penetration
        )
        costs.extend(total.detach().cpu().tolist())
    return np.asarray(costs)


def oracle_cost(
    trajectory: np.ndarray,
    target: int,
    goal: np.ndarray,
    rotation_weight: float,
    collateral_weight: float,
) -> float:
    final = trajectory[-1]
    position = float(np.sum((final[target, :2] - goal[:2]) ** 2))
    rotation = abs(
        math.atan2(
            math.sin(float(final[target, 2] - goal[2])),
            math.cos(float(final[target, 2] - goal[2])),
        )
    )
    non_target = np.arange(len(final)) != target
    collateral = float(
        np.linalg.norm(final[non_target, :2] - trajectory[0, non_target, :2], axis=-1).sum()
    )
    return position + rotation_weight * rotation + collateral_weight * collateral


def executed_metrics(
    trajectory: np.ndarray,
    target: int,
    goal: np.ndarray,
    success_position: float,
    success_rotation: float,
) -> dict[str, float]:
    final = trajectory[-1]
    position_error = float(np.linalg.norm(final[target, :2] - goal[:2]))
    rotation_error = abs(
        math.atan2(
            math.sin(float(final[target, 2] - goal[2])),
            math.cos(float(final[target, 2] - goal[2])),
        )
    )
    non_target = np.arange(len(final)) != target
    collateral = float(
        np.linalg.norm(final[non_target, :2] - trajectory[0, non_target, :2], axis=-1).sum()
    )
    return {
        "success": float(
            position_error <= success_position and rotation_error <= success_rotation
        ),
        "target_position_error": position_error,
        "target_rotation_error": rotation_error,
        "non_target_collateral_displacement": collateral,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sampling-based multi-box push planning.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="name=checkpoint.pt")
    parser.add_argument(
        "--rigid-projection-models",
        nargs="*",
        default=[],
        help="Checkpoint names whose predictions use rigid output projection.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-scenes", type=int, default=20)
    parser.add_argument(
        "--balanced-scene-selection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Round-robin scenes across propagation buckets instead of taking one sorted prefix.",
    )
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--planner", choices=["random_shooting", "cem"], default="random_shooting")
    parser.add_argument("--cem-iterations", type=int, default=4)
    parser.add_argument("--cem-elite-fraction", type=float, default=0.125)
    parser.add_argument("--cem-smoothing", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--model-batch-sizes", nargs="*", default=[],
        help="Optional per-checkpoint overrides such as repair=96 lower=96 flat=12.",
    )
    parser.add_argument("--points-per-object", type=int, default=12)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--pusher-distance", type=float, default=0.12)
    parser.add_argument("--rotation-weight", type=float, default=0.05)
    parser.add_argument("--collateral-weight", type=float, default=0.25)
    parser.add_argument("--penetration-weight", type=float, default=2.0)
    parser.add_argument("--success-position", type=float, default=0.05)
    parser.add_argument("--success-rotation", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    checkpoints = parse_checkpoints(args.checkpoints)
    model_batch_sizes = parse_named_ints(args.model_batch_sizes)
    files = select_scene_files(args.data, args.split, args.num_scenes, args.balanced_scene_selection)
    if not files:
        raise FileNotFoundError(args.data / args.split)
    models = {}
    for name, path in checkpoints.items():
        checkpoint = torch.load(path, map_location="cpu")
        cfg = PointHGNNConfig(**checkpoint["config"])
        with np.load(files[0]) as episode:
            cfg.num_objects = int(episode["states"].shape[1])
        cfg.rigid_output_projection = name in set(args.rigid_projection_models)
        model = PointHierarchicalWorldModel(cfg).to(device).eval()
        model.load_state_dict(checkpoint["model"])
        models[name] = model

    rows = []
    for scene_index, path in enumerate(files):
        with np.load(path) as episode:
            states = episode["states"].astype(np.float32)
            target = int(episode["target_id"])
        if len(states) <= max(4, args.horizon + 3):
            continue
        state_history = states[:4]
        initial = state_history[-1].copy()
        goal = states[3 + args.horizon, target, :3].copy()
        oracle_budget = args.candidates * (args.cem_iterations if args.planner == "cem" else 1)
        actions = sample_actions(rng, oracle_budget)

        trajectories = []
        oracle_started = time.perf_counter()
        oracle_costs = []
        for action in actions:
            trajectory = simulate_action(
                initial, target, action, args.horizon, args.dt, args.pusher_distance
            )
            trajectories.append(trajectory)
            oracle_costs.append(
                oracle_cost(
                    trajectory,
                    target,
                    goal,
                    args.rotation_weight,
                    args.collateral_weight,
                )
            )
        oracle_time = time.perf_counter() - oracle_started
        best_oracle = int(np.argmin(oracle_costs))
        for planner, selected, planning_time in [
            ("oracle", best_oracle, oracle_time),
            ("random", 0, 0.0),
        ]:
            rows.append(
                {
                    "scene": scene_index,
                    "file": str(path),
                    "num_objects": len(initial),
                    "planner": planner,
                    "planning_time_seconds": planning_time,
                    **executed_metrics(
                        trajectories[selected],
                        target,
                        goal,
                        args.success_position,
                        args.success_rotation,
                    ),
                }
            )

        for name, model in models.items():
            started = time.perf_counter()
            if args.planner == "cem":
                selected_action, _ = cem_actions(
                    rng, model, state_history, target, goal, args.candidates,
                    args.cem_iterations, args.cem_elite_fraction, args.cem_smoothing,
                    args.horizon, args.points_per_object, model_batch_sizes.get(name, args.batch_size), device, args.amp,
                    args.rotation_weight, args.collateral_weight, args.penetration_weight,
                )
            else:
                predicted_costs = model_costs(
                    model, state_history, target, goal, actions, args.horizon,
                    args.points_per_object, model_batch_sizes.get(name, args.batch_size), device, args.amp,
                    args.rotation_weight, args.collateral_weight, args.penetration_weight,
                )
                selected_action = actions[int(np.argmin(predicted_costs))]
            planning_time = time.perf_counter() - started
            selected_trajectory = simulate_action(
                initial, target, selected_action, args.horizon, args.dt, args.pusher_distance
            )
            rows.append(
                {
                    "scene": scene_index,
                    "file": str(path),
                    "num_objects": len(initial),
                    "planner": name,
                    "planning_time_seconds": planning_time,
                    **executed_metrics(
                        selected_trajectory,
                        target,
                        goal,
                        args.success_position,
                        args.success_rotation,
                    ),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for planner in sorted({row["planner"] for row in rows}):
        selected = [row for row in rows if row["planner"] == planner]
        summary[planner] = {
            key: {
                "mean": float(np.mean([row[key] for row in selected])),
                "std": float(np.std([row[key] for row in selected], ddof=1))
                if len(selected) > 1
                else 0.0,
            }
            for key in [
                "success",
                "target_position_error",
                "target_rotation_error",
                "non_target_collateral_displacement",
                "planning_time_seconds",
            ]
        }
    with args.out.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with args.out.with_suffix(".config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args) | {"data": str(args.data), "out": str(args.out)}, handle, indent=2, default=str)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
