from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch.utils.data import Dataset, Sampler

from data.point_graph_dataset import PointGraphPushDataset


class MultiCountPointGraphDataset(Dataset):
    """Concatenate fixed-count datasets while retaining count-homogeneous groups."""

    def __init__(
        self,
        roots: Sequence[str | Path],
        split: str,
        history_steps: int,
        target_step: int,
        points_per_object: int,
        cache_episodes: bool,
    ) -> None:
        self.datasets = [
            PointGraphPushDataset(
                root,
                split,
                history_steps=history_steps,
                target_step=target_step,
                points_per_object=points_per_object,
                cache_episodes=cache_episodes,
            )
            for root in roots
        ]
        counts = [dataset.num_objects for dataset in self.datasets]
        if len(set(counts)) != len(counts):
            raise ValueError(f"Each data root must have a distinct object count, got {counts}")
        self.num_objects = max(counts)
        self.offsets = [0]
        for dataset in self.datasets:
            self.offsets.append(self.offsets[-1] + len(dataset))
        self.groups = [
            list(range(self.offsets[index], self.offsets[index + 1]))
            for index in range(len(self.datasets))
        ]

    def __len__(self) -> int:
        return self.offsets[-1]

    def __getitem__(self, index: int):
        dataset_index = bisect.bisect_right(self.offsets, index) - 1
        if dataset_index < 0 or dataset_index >= len(self.datasets):
            raise IndexError(index)
        return self.datasets[dataset_index][index - self.offsets[dataset_index]]


class CountGroupedBatchSampler(Sampler[list[int]]):
    """Shuffle batches across counts while keeping every individual batch shape-homogeneous."""

    def __init__(
        self,
        dataset: MultiCountPointGraphDataset,
        batch_size: int,
        shuffle: bool,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[list[int]]:
        batches: list[list[int]] = []
        for group in self.dataset.groups:
            if self.shuffle:
                order = torch.randperm(len(group)).tolist()
                indices = [group[index] for index in order]
            else:
                indices = list(group)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        if self.shuffle:
            order = torch.randperm(len(batches)).tolist()
            batches = [batches[index] for index in order]
        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return sum(len(group) // self.batch_size for group in self.dataset.groups)
        return sum(math.ceil(len(group) / self.batch_size) for group in self.dataset.groups)
