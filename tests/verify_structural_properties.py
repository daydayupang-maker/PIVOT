from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.point_graph_dataset import PointGraphPushDataset
from model.point_hierarchical_world_model import PointHGNNConfig, PointHierarchicalWorldModel
from training.train import collate, move


POINT_KEYS = ["point_history", "point_type", "object_id"]


def permute_points(batch: dict[str, torch.Tensor], permutation: torch.Tensor):
    result = {key: value.clone() for key, value in batch.items()}
    for key in POINT_KEYS:
        result[key] = batch[key][:, permutation]
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(len(permutation), device=permutation.device)
    result["lower_edge_index"] = inverse[batch["lower_edge_index"]]
    return result, inverse


def main() -> None:
    parser = argparse.ArgumentParser(description="Numerically verify permutation properties.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--points-per-object", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = PointHGNNConfig(**checkpoint["config"])
    device = torch.device(args.device)
    model = PointHierarchicalWorldModel(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    dataset = PointGraphPushDataset(
        args.data,
        args.split,
        history_steps=cfg.history_steps,
        points_per_object=args.points_per_object,
        cache_episodes=True,
    )
    batch = move(collate([dataset[index] for index in range(args.batch_size)]), device)
    with torch.no_grad():
        reference = model(batch)["next_point"]

    generator = torch.Generator(device=device).manual_seed(0)
    local_orders = []
    for obj in range(cfg.num_objects):
        start = obj * args.points_per_object
        local_orders.append(
            start
            + torch.randperm(
                args.points_per_object, generator=generator, device=device
            )
        )
    point_permutation = torch.cat(local_orders)
    point_batch, point_inverse = permute_points(batch, point_permutation)
    with torch.no_grad():
        point_prediction = model(point_batch)["next_point"][:, point_inverse]
    point_error = float((point_prediction - reference).abs().max().cpu())

    object_permutation = torch.randperm(
        cfg.num_objects, generator=generator, device=device
    )
    block_permutation = torch.cat(
        [
            torch.arange(
                int(old) * args.points_per_object,
                (int(old) + 1) * args.points_per_object,
                device=device,
            )
            for old in object_permutation
        ]
    )
    object_batch, block_inverse = permute_points(batch, block_permutation)
    object_inverse = torch.empty_like(object_permutation)
    object_inverse[object_permutation] = torch.arange(cfg.num_objects, device=device)
    object_batch["object_id"] = object_inverse[object_batch["object_id"]]
    object_batch["target_object"] = object_inverse[batch["target_object"]]
    with torch.no_grad():
        object_prediction = model(object_batch)["next_point"][:, block_inverse]
    object_error = float((object_prediction - reference).abs().max().cpu())

    parameter_counts = {}
    for count in [3, 4, 5, 6, 8, 10, 12]:
        count_cfg = PointHGNNConfig(**cfg.__dict__)
        count_cfg.num_objects = count
        parameter_counts[str(count)] = sum(
            parameter.numel() for parameter in PointHierarchicalWorldModel(count_cfg).parameters()
        )
    result = {
        "point_order_max_abs_equivariance_error": point_error,
        "object_order_max_abs_equivariance_error": object_error,
        "tolerance": args.tolerance,
        "point_order_pass": point_error <= args.tolerance,
        "object_order_pass": object_error <= args.tolerance,
        "parameter_counts_by_num_objects": parameter_counts,
        "parameter_count_independent_of_num_objects": len(set(parameter_counts.values())) == 1,
        "upper_edges_formula": "N*(N-1)",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
