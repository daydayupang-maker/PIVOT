from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _rotation(yaw: np.ndarray) -> np.ndarray:
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.stack(
        [
            np.stack([c, -s], axis=-1),
            np.stack([s, c], axis=-1),
        ],
        axis=-2,
    )


def _box_particles(state: np.ndarray, points_per_object: int) -> np.ndarray:
    """Deterministic surface-like particles from a planar box state."""
    nobj = state.shape[0]
    if points_per_object < 8:
        raise ValueError("points_per_object must be at least 8")

    base = np.array(
        [
            [-0.5, -0.5],
            [-0.5, 0.0],
            [-0.5, 0.5],
            [0.0, -0.5],
            [0.0, 0.5],
            [0.5, -0.5],
            [0.5, 0.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    if points_per_object > 8:
        extra_count = points_per_object - 8
        theta = np.linspace(0, 2 * np.pi, extra_count, endpoint=False, dtype=np.float32)
        extra = np.stack([0.5 * np.cos(theta), 0.5 * np.sin(theta)], axis=-1).astype(np.float32)
        local_unit = np.concatenate([base, extra], axis=0)
    else:
        local_unit = base

    all_points = []
    for i in range(nobj):
        x, y, yaw = state[i, 0], state[i, 1], state[i, 2]
        l, w = state[i, 6], state[i, 7]
        local = local_unit * np.array([l, w], dtype=np.float32)
        rot = _rotation(np.array(yaw, dtype=np.float32))
        world = local @ rot.T + np.array([x, y], dtype=np.float32)
        all_points.append(world)
    return np.concatenate(all_points, axis=0).astype(np.float32)


def _intra_object_edges(num_objects: int, points_per_object: int, k: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    edges: List[Tuple[int, int]] = []
    edge_types: List[int] = []
    local_ids = np.arange(points_per_object)
    local_xy = np.array(
        [
            [-0.5, -0.5],
            [-0.5, 0.0],
            [-0.5, 0.5],
            [0.0, -0.5],
            [0.0, 0.5],
            [0.5, -0.5],
            [0.5, 0.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    if points_per_object > 8:
        extra_count = points_per_object - 8
        theta = np.linspace(0, 2 * np.pi, extra_count, endpoint=False, dtype=np.float32)
        extra = np.stack([0.5 * np.cos(theta), 0.5 * np.sin(theta)], axis=-1).astype(np.float32)
        local_xy = np.concatenate([local_xy, extra], axis=0)
    dist = np.linalg.norm(local_xy[:, None, :] - local_xy[None, :, :], axis=-1)
    for obj in range(num_objects):
        offset = obj * points_per_object
        for a in local_ids:
            nearest = np.argsort(dist[a])[1 : k + 1]
            for b in nearest:
                edges.append((offset + int(a), offset + int(b)))
                edge_types.append(0)
    return np.asarray(edges, dtype=np.int64), np.asarray(edge_types, dtype=np.int64)


class PointGraphPushDataset:
    """
    Point-graph view of the existing planar pushing NPZ data.

    The original files contain rigid object states. This dataset converts each
    box state into deterministic particles so the new point-input model can be
    trained before a real RGB-D/FPS data pipeline exists.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        history_steps: int = 4,
        target_step: int = 1,
        points_per_object: int = 12,
        cache_episodes: bool = False,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.history_steps = history_steps
        self.target_step = target_step
        self.points_per_object = points_per_object
        self.cache_episodes = cache_episodes
        self.files = sorted((self.root / split).rglob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files under {self.root / split}")
        self.index: List[Tuple[int, int]] = []
        self.episodes: List[Optional[Dict[str, np.ndarray]]] = []
        first_num_objects: Optional[int] = None
        for epi_idx, path in enumerate(self.files):
            with np.load(path) as data:
                states = data["states"].astype(np.float32)
                steps = int(states.shape[0])
                if first_num_objects is None:
                    first_num_objects = int(states.shape[1])
                if cache_episodes:
                    episode = {
                        "point_trajectory": np.stack(
                            [_box_particles(state, points_per_object) for state in states],
                            axis=0,
                        ),
                        "target_id": np.array(data["target_id"], dtype=np.int64),
                        "push_direction": data["push_direction"].astype(np.float32),
                        "push_force": np.array(data["push_force"], dtype=np.float32),
                    }
                else:
                    episode = None
            self.episodes.append(episode)
            start = max(history_steps - 1, 1)
            stop = steps - target_step
            for t in range(start, stop):
                self.index.append((epi_idx, t))
        if first_num_objects is None:
            raise RuntimeError(f"Could not infer object count from {self.root / split}")
        nobj = first_num_objects
        self.num_objects = nobj
        self.lower_edges, self.lower_edge_types = _intra_object_edges(nobj, points_per_object)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        epi_idx, t = self.index[idx]
        episode = self.episodes[epi_idx]
        if episode is None:
            with np.load(self.files[epi_idx]) as data:
                states = data["states"].astype(np.float32)
                point_trajectory = np.stack(
                    [_box_particles(state, self.points_per_object) for state in states],
                    axis=0,
                )
                target_id = np.array(data["target_id"], dtype=np.int64)
                direction = data["push_direction"].astype(np.float32)
                force = np.array(data["push_force"], dtype=np.float32)
        else:
            point_trajectory = episode["point_trajectory"]
            target_id = episode["target_id"]
            direction = episode["push_direction"]
            force = episode["push_force"]

        hist_points = (
            point_trajectory[t - self.history_steps + 1 : t + 1]
            if self.history_steps > 1
            else point_trajectory[t : t + 1]
        )
        point_history = hist_points.transpose(1, 0, 2)
        next_point = point_trajectory[t + self.target_step]
        current_point = point_trajectory[t]
        prev_point = point_trajectory[t - 1]
        total_points = point_history.shape[0]
        object_id = np.repeat(np.arange(self.num_objects, dtype=np.int64), self.points_per_object)
        point_type = np.zeros(total_points, dtype=np.int64)
        action = np.array([direction[0], direction[1], force, 0.0], dtype=np.float32)
        return {
            "point_history": point_history.astype(np.float32),
            "point_type": point_type,
            "object_id": object_id,
            "lower_edge_index": self.lower_edges,
            "lower_edge_type": self.lower_edge_types,
            "action": action,
            "target_object": target_id,
            "target_next_point": next_point.astype(np.float32),
            "current_point": current_point.astype(np.float32),
            "prev_point": prev_point.astype(np.float32),
        }
