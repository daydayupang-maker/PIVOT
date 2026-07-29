from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


def unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.array([1.0, 0.0], dtype=np.float32)
    return (vec / norm).astype(np.float32)


def box_state(body, size: Tuple[float, float, float]) -> np.ndarray:
    return np.array(
        [
            body.position.x,
            body.position.y,
            body.angle,
            body.velocity.x,
            body.velocity.y,
            body.angular_velocity,
            size[0],
            size[1],
            size[2],
        ],
        dtype=np.float32,
    )


def _grid_positions(num_objects: int, spacing: float) -> np.ndarray:
    columns = int(math.ceil(math.sqrt(num_objects)))
    rows = int(math.ceil(num_objects / columns))
    positions = []
    for index in range(num_objects):
        row, column = divmod(index, columns)
        positions.append(
            [
                (column - (columns - 1) / 2.0) * spacing,
                (row - (rows - 1) / 2.0) * spacing,
            ]
        )
    return np.asarray(positions, dtype=np.float32)


def _chain_positions(num_objects: int, spacing: float, branching: bool = False) -> np.ndarray:
    if not branching:
        x = np.arange(num_objects, dtype=np.float32) * spacing
        return np.stack([x - x.mean(), np.zeros_like(x)], axis=-1)
    positions = [[0.0, 0.0]]
    level = 1
    while len(positions) < num_objects:
        positions.extend(
            [
                [level * spacing, level * spacing * 0.55],
                [level * spacing, -level * spacing * 0.55],
            ]
        )
        level += 1
    return np.asarray(positions[:num_objects], dtype=np.float32)


def _ring_positions(num_objects: int, spacing: float) -> np.ndarray:
    radius = max(spacing, spacing * num_objects / (2.0 * math.pi))
    angles = np.linspace(0.0, 2.0 * math.pi, num_objects, endpoint=False, dtype=np.float32)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=-1)


def _staggered_positions(num_objects: int, spacing: float) -> np.ndarray:
    x = np.arange(num_objects, dtype=np.float32) * spacing
    x -= x.mean()
    y = np.where(np.arange(num_objects) % 2 == 0, -0.35 * spacing, 0.35 * spacing)
    return np.stack([x, y.astype(np.float32)], axis=-1)


def _bottleneck_positions(num_objects: int, spacing: float) -> np.ndarray:
    positions = []
    for index in range(num_objects):
        side = -1.0 if index < num_objects // 2 else 1.0
        rank = index if side < 0 else index - num_objects // 2
        positions.append([side * spacing * (1.0 + 0.6 * rank), (rank % 2 - 0.5) * spacing])
    positions[0] = [-0.55 * spacing, 0.0]
    if num_objects > 1:
        positions[num_objects // 2] = [0.55 * spacing, 0.0]
    return np.asarray(positions, dtype=np.float32)


def _l_shape_positions(num_objects: int, spacing: float) -> np.ndarray:
    horizontal = int(math.ceil(num_objects / 2))
    positions = [[index * spacing, 0.0] for index in range(horizontal)]
    positions.extend([[0.0, index * spacing] for index in range(1, num_objects - horizontal + 1)])
    array = np.asarray(positions[:num_objects], dtype=np.float32)
    return array - array.mean(axis=0, keepdims=True)


def sample_layout(
    rng: np.random.Generator,
    layout: str,
    num_objects: int = 3,
    arena_protocol: str = "legacy",
) -> np.ndarray:
    center = np.array([0.0, 0.0], dtype=np.float32)
    if num_objects == 3 and arena_protocol == "legacy" and layout == "separated":
        offsets = np.array([[0.0, 0.0], [0.42, 0.10], [-0.40, -0.12]], dtype=np.float32)
    elif num_objects == 3 and arena_protocol == "legacy" and layout == "tight_chain":
        offsets = np.array([[0.0, 0.0], [0.105, 0.0], [0.210, 0.0]], dtype=np.float32)
    elif num_objects == 3 and arena_protocol == "legacy" and layout == "cluster":
        offsets = np.array([[0.0, 0.0], [0.105, 0.035], [-0.105, -0.035]], dtype=np.float32)
    elif num_objects == 3 and arena_protocol == "legacy" and layout == "chain":
        offsets = np.array([[0.0, 0.0], [0.16, 0.00], [0.32, 0.02]], dtype=np.float32)
    elif num_objects == 3 and arena_protocol == "legacy":  # near
        offsets = np.array([[0.0, 0.0], [0.15, 0.07], [-0.12, -0.08]], dtype=np.float32)
    else:
        density_scale = math.sqrt(3.0 / max(num_objects, 1)) if arena_protocol == "fixed_arena" else 1.0
        if layout == "tight_chain":
            offsets = _chain_positions(num_objects, 0.105)
        elif layout == "chain":
            offsets = _chain_positions(num_objects, 0.14)
        elif layout == "branching_chain":
            offsets = _chain_positions(num_objects, 0.12, branching=True)
        elif layout == "ring":
            offsets = _ring_positions(num_objects, max(0.11, 0.17 * density_scale))
        elif layout == "staggered":
            offsets = _staggered_positions(num_objects, max(0.11, 0.15 * density_scale))
        elif layout == "bottleneck":
            offsets = _bottleneck_positions(num_objects, max(0.11, 0.15 * density_scale))
        elif layout == "l_shape":
            offsets = _l_shape_positions(num_objects, max(0.11, 0.14 * density_scale))
        elif layout == "separated":
            offsets = _grid_positions(num_objects, max(0.14, 0.25 * density_scale))
        elif layout == "cluster":
            offsets = _grid_positions(num_objects, max(0.115, 0.18 * density_scale))
        else:  # near
            offsets = _grid_positions(num_objects, max(0.12, 0.21 * density_scale))
    jitter_scale = 0.018 if num_objects == 3 and arena_protocol == "legacy" else 0.004
    jitter = rng.normal(0.0, jitter_scale, size=offsets.shape).astype(np.float32)
    return center + offsets + jitter


def sample_box_sizes(num_objects: int) -> List[Tuple[float, float, float]]:
    base = [(0.10, 0.07, 0.05), (0.09, 0.09, 0.05), (0.12, 0.06, 0.05)]
    return [base[index % len(base)] for index in range(num_objects)]


def create_space():
    import pymunk

    space = pymunk.Space()
    space.gravity = (0.0, 0.0)
    space.damping = 0.92
    return space


def add_box(space, pos: Iterable[float], size: Tuple[float, float, float], friction: float):
    import pymunk

    mass = 1.0
    moment = pymunk.moment_for_box(mass, (size[0], size[1]))
    body = pymunk.Body(mass, moment)
    body.position = tuple(float(x) for x in pos)
    shape = pymunk.Poly.create_box(body, (size[0], size[1]))
    shape.friction = friction
    shape.elasticity = 0.05
    space.add(body, shape)
    return body, shape


def add_pusher(space, start: np.ndarray, radius: float = 0.025):
    import pymunk

    body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    body.position = tuple(start.tolist())
    shape = pymunk.Circle(body, radius)
    shape.friction = 0.7
    shape.elasticity = 0.02
    space.add(body, shape)
    return body, shape


def generate_episode(
    seed: int,
    num_steps: int,
    dt: float,
    layout: str,
    num_objects: int = 3,
    force: float | None = None,
    target_id: int | None = None,
    direction: np.ndarray | None = None,
    pusher_distance: float = 0.18,
    arena_protocol: str = "legacy",
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    space = create_space()
    friction = 0.7
    sizes = sample_box_sizes(num_objects)
    positions = sample_layout(rng, layout, num_objects=num_objects, arena_protocol=arena_protocol)

    bodies = []
    box_shapes = []
    for obj_idx in range(num_objects):
        body, shape = add_box(space, positions[obj_idx], sizes[obj_idx], friction)
        body.angle = float(rng.uniform(-0.25, 0.25))
        bodies.append(body)
        box_shapes.append(shape)

    target_id = int(rng.integers(0, num_objects)) if target_id is None else int(target_id)
    if direction is None:
        if layout in {"chain", "tight_chain"} and target_id == 0:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        else:
            direction = unit(rng.normal(size=2).astype(np.float32))
    else:
        direction = unit(np.asarray(direction, dtype=np.float32))
    force = float(rng.choice([0.35, 0.55, 0.80])) if force is None else float(force)

    target_pos = np.array(bodies[target_id].position, dtype=np.float32)
    start = target_pos - direction * float(pusher_distance)
    pusher, pusher_shape = add_pusher(space, start)
    pusher.velocity = tuple((direction * force).tolist())

    states: List[np.ndarray] = []
    contact_matrix = np.zeros((num_steps, num_objects, num_objects), dtype=np.bool_)
    contact_impulse = np.zeros((num_steps, num_objects, num_objects, 2), dtype=np.float32)
    pusher_contact = np.zeros((num_steps, num_objects), dtype=np.bool_)
    pusher_impulse = np.zeros((num_steps, num_objects, 2), dtype=np.float32)
    shape_to_object = {id(shape): index for index, shape in enumerate(box_shapes)}
    current_step = [0]

    def record_contact(arbiter, _space, _data):
        shape_a, shape_b = arbiter.shapes
        object_a = shape_to_object.get(id(shape_a))
        object_b = shape_to_object.get(id(shape_b))
        impulse = np.array([arbiter.total_impulse.x, arbiter.total_impulse.y], dtype=np.float32)
        step = current_step[0]
        if object_a is not None and object_b is not None:
            contact_matrix[step, object_a, object_b] = True
            contact_matrix[step, object_b, object_a] = True
            contact_impulse[step, object_a, object_b] += impulse
            contact_impulse[step, object_b, object_a] -= impulse
        elif id(shape_a) == id(pusher_shape) and object_b is not None:
            pusher_contact[step, object_b] = True
            pusher_impulse[step, object_b] += impulse
        elif id(shape_b) == id(pusher_shape) and object_a is not None:
            pusher_contact[step, object_a] = True
            pusher_impulse[step, object_a] -= impulse

    space.on_collision(None, None, post_solve=record_contact)
    for step in range(num_steps):
        current_step[0] = step
        space.step(dt)
        states.append(np.stack([box_state(body, sizes[i]) for i, body in enumerate(bodies)]))

    return {
        "states": np.stack(states).astype(np.float32),
        "target_id": np.array(target_id, dtype=np.int64),
        "push_direction": direction.astype(np.float32),
        "push_force": np.array(force, dtype=np.float32),
        "layout": np.array(layout),
        "seed": np.array(seed, dtype=np.int64),
        "num_objects": np.array(num_objects, dtype=np.int64),
        "arena_protocol": np.array(arena_protocol),
        "arena_area_scale": np.array(
            num_objects / 3.0 if arena_protocol == "fixed_density" else 1.0,
            dtype=np.float32,
        ),
        "contact_matrix": contact_matrix,
        "contact_impulse": contact_impulse,
        "pusher_contact": pusher_contact,
        "pusher_impulse": pusher_impulse,
    }


def split_name(idx: int, train: int, val: int) -> str:
    if idx < train:
        return "train"
    if idx < train + val:
        return "val"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the first-stage 3-box planar push dataset.")
    parser.add_argument("--out", type=Path, default=Path("../sim_data/multi_rigid_push"))
    parser.add_argument("--train", type=int, default=5000)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--test", type=int, default=500)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-objects", type=int, default=3)
    parser.add_argument(
        "--arena-protocol",
        choices=["legacy", "fixed_arena", "fixed_density"],
        default="legacy",
    )
    args = parser.parse_args()

    total = args.train + args.val + args.test
    layouts = ("separated", "near", "chain")
    for split in ("train", "val", "test"):
        (args.out / split).mkdir(parents=True, exist_ok=True)

    for idx in range(total):
        split = split_name(idx, args.train, args.val)
        layout = layouts[idx % len(layouts)]
        episode = generate_episode(
            args.seed + idx,
            args.steps,
            args.dt,
            layout,
            num_objects=args.num_objects,
            arena_protocol=args.arena_protocol,
        )
        out_path = args.out / split / f"{idx:06d}.npz"
        np.savez_compressed(out_path, **episode)
        if (idx + 1) % 100 == 0 or idx == total - 1:
            print(f"generated {idx + 1}/{total}: {out_path}")


if __name__ == "__main__":
    main()
