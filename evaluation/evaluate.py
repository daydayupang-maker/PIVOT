from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.point_graph_dataset import PointGraphPushDataset
from model.point_hierarchical_world_model import PointHGNNConfig, PointHierarchicalWorldModel
from model.point_kinematics import (
    object_kinematics,
    object_pairwise_distance_error,
    object_procrustes_residual,
    object_rotation_delta,
    wrap_angle_torch,
)
from training.train import collate


def move(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=device.type == "cuda") for k, v in batch.items()}


def update(stats, key, value, count):
    if key not in stats:
        stats[key] = {"sum": 0.0, "count": 0}
    stats[key]["sum"] += float(value) * int(count)
    stats[key]["count"] += int(count)


def finalize(stats):
    return {k: v["sum"] / max(v["count"], 1) for k, v in stats.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("balanced_pilot_300_unbiased"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cache-data", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-objects-override", type=int, default=None)
    parser.add_argument("--rigid-output-projection", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = PointHGNNConfig(**ckpt["config"])
    if args.num_objects_override is not None:
        cfg.num_objects = args.num_objects_override
    if args.rigid_output_projection:
        cfg.rigid_output_projection = True
    device = torch.device(args.device)
    ds = PointGraphPushDataset(
        args.data,
        args.split,
        history_steps=cfg.history_steps,
        points_per_object=12,
        cache_episodes=args.cache_data,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    model = PointHierarchicalWorldModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    stats = {}
    cursor = 0
    with torch.no_grad():
        for batch in loader:
            batch_size = batch["point_history"].shape[0]
            files = [ds.files[ds.index[cursor + i][0]] for i in range(batch_size)]
            cursor += batch_size
            batch = move(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(args.amp and device.type == "cuda"),
            ):
                out = model(batch)
            err = (out["next_point"] - batch["target_next_point"]) ** 2
            point_obj = batch["object_id"]
            target = batch["target_object"].view(-1, 1)
            target_mask = point_obj == target
            non_target_mask = ~target_mask
            per_sample = err.mean(dim=(1, 2)).detach().cpu().numpy()
            target_err = (err.sum(dim=-1) * target_mask).sum(dim=1) / target_mask.sum(dim=1).clamp_min(1)
            non_target_err = (err.sum(dim=-1) * non_target_mask).sum(dim=1) / non_target_mask.sum(dim=1).clamp_min(1)
            target_err = target_err.detach().cpu().numpy()
            non_target_err = non_target_err.detach().cpu().numpy()

            pred_center, pred_yaw = object_kinematics(out["next_point"], point_obj, model.cfg.num_objects)
            gt_next_center, gt_next_yaw = object_kinematics(batch["target_next_point"], point_obj, model.cfg.num_objects)
            cur_center, cur_yaw = object_kinematics(batch["current_point"], point_obj, model.cfg.num_objects)
            prev_center, prev_yaw = object_kinematics(batch["prev_point"], point_obj, model.cfg.num_objects)
            pred_vel = pred_center - cur_center
            gt_vel = gt_next_center - cur_center
            prev_vel = cur_center - prev_center
            pred_acc = pred_vel - prev_vel
            gt_acc = gt_vel - prev_vel
            pred_dyaw = wrap_angle_torch(pred_yaw - cur_yaw)
            gt_dyaw = wrap_angle_torch(gt_next_yaw - cur_yaw)
            prev_dyaw = wrap_angle_torch(cur_yaw - prev_yaw)
            pred_ang_acc = wrap_angle_torch(pred_dyaw - prev_dyaw)
            gt_ang_acc = wrap_angle_torch(gt_dyaw - prev_dyaw)

            pred_rigid_rot = object_rotation_delta(batch["current_point"], out["next_point"], point_obj, model.cfg.num_objects)
            gt_rigid_rot = object_rotation_delta(batch["current_point"], batch["target_next_point"], point_obj, model.cfg.num_objects)
            prev_rigid_rot = object_rotation_delta(batch["prev_point"], batch["current_point"], point_obj, model.cfg.num_objects)
            pred_rigid_ang_acc = wrap_angle_torch(pred_rigid_rot - prev_rigid_rot)
            gt_rigid_ang_acc = wrap_angle_torch(gt_rigid_rot - prev_rigid_rot)
            pred_dist_preserve = object_pairwise_distance_error(
                batch["current_point"], out["next_point"], point_obj, model.cfg.num_objects
            )
            pred_procrustes = object_procrustes_residual(
                batch["current_point"], out["next_point"], point_obj, model.cfg.num_objects
            )

            vel_mae = torch.norm(pred_vel - gt_vel, dim=-1).mean(dim=1).detach().cpu().numpy()
            acc_mae = torch.norm(pred_acc - gt_acc, dim=-1).mean(dim=1).detach().cpu().numpy()
            yaw_mae = torch.abs(wrap_angle_torch(pred_dyaw - gt_dyaw)).mean(dim=1).detach().cpu().numpy()
            ang_acc_mae = torch.abs(wrap_angle_torch(pred_ang_acc - gt_ang_acc)).mean(dim=1).detach().cpu().numpy()
            rigid_rot_mae = torch.abs(wrap_angle_torch(pred_rigid_rot - gt_rigid_rot)).mean(dim=1).detach().cpu().numpy()
            rigid_ang_acc_mae = torch.abs(wrap_angle_torch(pred_rigid_ang_acc - gt_rigid_ang_acc)).mean(dim=1).detach().cpu().numpy()
            dist_preserve_err = pred_dist_preserve.mean(dim=1).detach().cpu().numpy()
            procrustes_residual = pred_procrustes.mean(dim=1).detach().cpu().numpy()

            non_target_obj_mask = torch.arange(model.cfg.num_objects, device=device).view(1, -1) != target
            nt_vel = (torch.norm(pred_vel - gt_vel, dim=-1) * non_target_obj_mask).sum(dim=1) / non_target_obj_mask.sum(dim=1).clamp_min(1)
            nt_yaw = (torch.abs(wrap_angle_torch(pred_dyaw - gt_dyaw)) * non_target_obj_mask).sum(dim=1) / non_target_obj_mask.sum(dim=1).clamp_min(1)
            nt_rigid_rot = (torch.abs(wrap_angle_torch(pred_rigid_rot - gt_rigid_rot)) * non_target_obj_mask).sum(dim=1) / non_target_obj_mask.sum(dim=1).clamp_min(1)
            nt_dist_preserve = (pred_dist_preserve * non_target_obj_mask).sum(dim=1) / non_target_obj_mask.sum(dim=1).clamp_min(1)
            nt_procrustes = (pred_procrustes * non_target_obj_mask).sum(dim=1) / non_target_obj_mask.sum(dim=1).clamp_min(1)
            nt_vel = nt_vel.detach().cpu().numpy()
            nt_yaw = nt_yaw.detach().cpu().numpy()
            nt_rigid_rot = nt_rigid_rot.detach().cpu().numpy()
            nt_dist_preserve = nt_dist_preserve.detach().cpu().numpy()
            nt_procrustes = nt_procrustes.detach().cpu().numpy()
            for i, path in enumerate(files):
                bucket = path.parent.name if path.parent.name in {"A", "B", "C"} else "overall"
                for group in ["overall", bucket]:
                    update(stats, f"{group}/point_mse", per_sample[i], 1)
                    update(stats, f"{group}/target_point_mse", target_err[i], 1)
                    update(stats, f"{group}/non_target_point_mse", non_target_err[i], 1)
                    update(stats, f"{group}/velocity_mae", vel_mae[i], 1)
                    update(stats, f"{group}/acceleration_mae", acc_mae[i], 1)
                    update(stats, f"{group}/yaw_delta_mae", yaw_mae[i], 1)
                    update(stats, f"{group}/angular_acceleration_mae", ang_acc_mae[i], 1)
                    update(stats, f"{group}/rigid_rotation_delta_mae", rigid_rot_mae[i], 1)
                    update(stats, f"{group}/rigid_angular_acceleration_mae", rigid_ang_acc_mae[i], 1)
                    update(stats, f"{group}/rigid_pairwise_distance_error", dist_preserve_err[i], 1)
                    update(stats, f"{group}/rigid_procrustes_residual", procrustes_residual[i], 1)
                    update(stats, f"{group}/non_target_velocity_mae", nt_vel[i], 1)
                    update(stats, f"{group}/non_target_yaw_delta_mae", nt_yaw[i], 1)
                    update(stats, f"{group}/non_target_rigid_rotation_delta_mae", nt_rigid_rot[i], 1)
                    update(stats, f"{group}/non_target_rigid_pairwise_distance_error", nt_dist_preserve[i], 1)
                    update(stats, f"{group}/non_target_rigid_procrustes_residual", nt_procrustes[i], 1)

    metrics = finalize(stats)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with args.out_json.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key in sorted(metrics):
            writer.writerow([key, metrics[key]])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
