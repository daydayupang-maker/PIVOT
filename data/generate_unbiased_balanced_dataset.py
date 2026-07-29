from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, Iterable

import numpy as np

from generate_planar_push_dataset import generate_episode, unit


LAYOUTS = (
    "separated",
    "near",
    "chain",
    "tight_chain",
    "cluster",
    "branching_chain",
    "ring",
    "staggered",
    "bottleneck",
    "l_shape",
)
CARDINAL_DIRECTIONS = {
    "right": np.array([1.0, 0.0], dtype=np.float32),
    "left": np.array([-1.0, 0.0], dtype=np.float32),
    "up": np.array([0.0, 1.0], dtype=np.float32),
    "down": np.array([0.0, -1.0], dtype=np.float32),
}


def propagation_strength(states: np.ndarray, target_id: int, horizon: int) -> float:
    non_target = [idx for idx in range(states.shape[1]) if idx != target_id]
    final = min(horizon, states.shape[0] - 1)
    disp = np.linalg.norm(states[final, non_target, 0:2] - states[0, non_target, 0:2], axis=-1)
    return float(np.sum(disp))


def bucket_name(strength: float, tau1: float, tau2: float) -> str:
    if strength < tau1:
        return "A"
    if strength < tau2:
        return "B"
    return "C"


def parse_direction_ranges(raw: str) -> tuple[tuple[float, float], ...]:
    if not raw:
        return ()
    ranges = []
    for item in raw.split(","):
        lower, upper = item.split(":", maxsplit=1)
        ranges.append((float(lower), float(upper)))
    return tuple(ranges)


def sample_direction(
    rng: np.random.Generator,
    heldout_direction: str | None,
    use_heldout: bool,
    direction_ranges: tuple[tuple[float, float], ...] = (),
) -> np.ndarray:
    if direction_ranges:
        lower, upper = direction_ranges[int(rng.integers(0, len(direction_ranges)))]
        angle = np.deg2rad(rng.uniform(lower, upper))
        return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
    if heldout_direction and use_heldout:
        return CARDINAL_DIRECTIONS[heldout_direction].copy()
    for _ in range(128):
        direction = unit(rng.normal(size=2).astype(np.float32))
        if not heldout_direction:
            return direction
        heldout = CARDINAL_DIRECTIONS[heldout_direction]
        if float(np.dot(direction, heldout)) < 0.85:
            return direction
    return unit(rng.normal(size=2).astype(np.float32))


def sample_target(
    rng: np.random.Generator,
    layout: str,
    num_objects: int,
    target_mode: str,
) -> int:
    if target_mode == "all":
        return int(rng.integers(0, num_objects))
    if layout in {"chain", "tight_chain", "staggered"}:
        edge = [0, num_objects - 1]
        interior = list(range(1, num_objects - 1))
    elif layout == "branching_chain":
        edge = list(range(1, num_objects))
        interior = [0]
    else:
        columns = int(np.ceil(np.sqrt(num_objects)))
        rows = int(np.ceil(num_objects / columns))
        edge, interior = [], []
        for index in range(num_objects):
            row, column = divmod(index, columns)
            is_edge = row in {0, rows - 1} or column in {0, columns - 1}
            (edge if is_edge else interior).append(index)
    candidates = edge if target_mode == "edge" else interior
    if not candidates:
        candidates = list(range(num_objects))
    return int(rng.choice(candidates))


def sample_layouts(raw: str | None) -> tuple[str, ...]:
    if raw is None or raw == "":
        return LAYOUTS
    layouts = tuple(item.strip() for item in raw.split(",") if item.strip())
    unknown = sorted(set(layouts) - set(LAYOUTS))
    if unknown:
        raise ValueError(f"Unknown layouts: {unknown}. Valid layouts: {LAYOUTS}")
    return layouts


def weighted_choice(rng: np.random.Generator, values: Iterable[str], weights: Dict[str, float]) -> str:
    items = list(values)
    probs = np.array([weights.get(item, 1.0) for item in items], dtype=np.float64)
    probs = probs / probs.sum()
    return str(rng.choice(items, p=probs))


def candidate_kwargs(
    bucket_hint: str,
    rng: np.random.Generator,
    layouts: tuple[str, ...],
    heldout_direction: str | None,
    use_heldout_direction: bool,
    num_objects: int,
    direction_ranges: tuple[tuple[float, float], ...],
    target_mode: str,
) -> Dict:
    if bucket_hint == "A":
        layout_weights = {"separated": 6.0, "near": 2.0, "chain": 1.0, "tight_chain": 0.5, "cluster": 0.5}
        forces = [0.25, 0.35, 0.45, 0.55]
        distances = [0.14, 0.16, 0.18, 0.20]
    elif bucket_hint == "B":
        layout_weights = {"separated": 1.0, "near": 3.0, "chain": 3.0, "tight_chain": 2.0, "cluster": 2.0}
        forces = [0.55, 0.75, 0.95, 1.15]
        distances = [0.09, 0.11, 0.13, 0.15]
    else:
        layout_weights = {"separated": 0.5, "near": 2.0, "chain": 3.0, "tight_chain": 4.0, "cluster": 4.0}
        forces = [0.95, 1.15, 1.35, 1.65, 2.00]
        distances = [0.05, 0.07, 0.09, 0.11]

    layout = weighted_choice(rng, layouts, layout_weights)
    return {
        "layout": layout,
        "target_id": sample_target(rng, layout, num_objects, target_mode),
        "direction": sample_direction(
            rng, heldout_direction, use_heldout_direction, direction_ranges
        ),
        "force": float(rng.choice(forces)),
        "pusher_distance": float(rng.choice(distances)),
    }


def split_name(idx: int, train: int, val: int) -> str:
    if idx < train:
        return "train"
    if idx < train + val:
        return "val"
    return "test"


def save_episode(out_dir: Path, split: str, idx: int, bucket: str, strength: float, episode: Dict) -> None:
    path = out_dir / split / bucket / f"{idx:06d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    episode = dict(episode)
    episode["bucket"] = np.array(bucket)
    episode["propagation_strength"] = np.array(strength, dtype=np.float32)
    np.savez_compressed(path, **episode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate shortcut-reduced balanced datasets for generalization tests.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-bucket-train", type=int, default=300)
    parser.add_argument("--per-bucket-val", type=int, default=60)
    parser.add_argument("--per-bucket-test", type=int, default=60)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--tau1", type=float, default=0.01)
    parser.add_argument("--tau2", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--max-attempts", type=int, default=300000)
    parser.add_argument("--allowed-layouts", type=str, default="")
    parser.add_argument("--heldout-direction", choices=sorted(CARDINAL_DIRECTIONS), default=None)
    parser.add_argument("--use-heldout-direction", action="store_true")
    parser.add_argument(
        "--direction-ranges",
        default="",
        help="Comma-separated angle ranges in degrees, for example -30:30,60:120.",
    )
    parser.add_argument("--target-mode", choices=["all", "edge", "interior"], default="all")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-objects", type=int, default=3)
    parser.add_argument(
        "--arena-protocol",
        choices=["legacy", "fixed_arena", "fixed_density"],
        default="legacy",
    )
    args = parser.parse_args()

    layouts = sample_layouts(args.allowed_layouts)
    direction_ranges = parse_direction_ranges(args.direction_ranges)

    if args.out.exists() and args.overwrite:
        shutil.rmtree(args.out)
    for split in ("train", "val", "test"):
        for bucket in ("A", "B", "C"):
            (args.out / split / bucket).mkdir(parents=True, exist_ok=True)

    targets = {
        "train": args.per_bucket_train,
        "val": args.per_bucket_val,
        "test": args.per_bucket_test,
    }
    counts = {split: {"A": 0, "B": 0, "C": 0} for split in targets}
    rng = np.random.default_rng(args.seed)
    attempts = 0
    saved = 0
    total_target = sum(targets.values()) * 3

    while saved < total_target and attempts < args.max_attempts:
        attempts += 1
        split_idx = saved // 3
        split = split_name(split_idx, args.per_bucket_train, args.per_bucket_val)

        needed = [bucket for bucket in ("A", "B", "C") if counts[split][bucket] < targets[split]]
        if not needed:
            saved += 3
            continue

        hint = str(rng.choice(needed))
        episode = generate_episode(
            seed=args.seed + attempts,
            num_steps=args.steps,
            dt=args.dt,
            num_objects=args.num_objects,
            arena_protocol=args.arena_protocol,
            **candidate_kwargs(
                hint,
                rng,
                layouts,
                args.heldout_direction,
                args.use_heldout_direction,
                args.num_objects,
                direction_ranges,
                args.target_mode,
            ),
        )
        target_id = int(episode["target_id"])
        strength = propagation_strength(episode["states"], target_id, args.horizon)
        bucket = bucket_name(strength, args.tau1, args.tau2)
        if bucket not in needed:
            continue

        idx = counts[split][bucket]
        save_episode(args.out, split, idx, bucket, strength, episode)
        counts[split][bucket] += 1
        saved += 1
        if saved % 100 == 0 or saved == total_target:
            print(f"saved={saved}/{total_target} attempts={attempts} counts={counts}")

    if saved < total_target:
        raise RuntimeError(f"Only saved {saved}/{total_target} after {attempts} attempts. counts={counts}")
    print(f"done attempts={attempts} counts={counts}")


if __name__ == "__main__":
    main()
