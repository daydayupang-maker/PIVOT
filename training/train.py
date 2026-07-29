from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.multi_count_dataset import CountGroupedBatchSampler, MultiCountPointGraphDataset
from data.point_graph_dataset import PointGraphPushDataset
from model.point_hierarchical_world_model import PointHGNNConfig, PointHierarchicalWorldModel
from model.point_kinematics import (
    object_kinematics,
    object_procrustes_residual,
    object_rotation_delta,
    wrap_angle_torch,
)


def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key in batch[0].keys():
        values = np.stack([item[key] for item in batch], axis=0)
        if key in {"point_type", "object_id", "lower_edge_index", "lower_edge_type", "target_object"}:
            out[key] = torch.as_tensor(values, dtype=torch.long)
        else:
            out[key] = torch.as_tensor(values, dtype=torch.float32)
    return out


def move(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=device.type == "cuda") for k, v in batch.items()}


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    velocity_weight: float = 0.0,
    yaw_weight: float = 0.0,
    rotation_weight: float = 0.0,
    rigidity_weight: float = 0.0,
    scaler=None,
    amp: bool = False,
    gradient_accumulation_steps: int = 1,
):
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_points = 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        batch = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(batch)
            point_loss = torch.mean((out["next_point"] - batch["target_next_point"]) ** 2)
            loss = point_loss
            if velocity_weight > 0 or yaw_weight > 0:
                pred_center, pred_yaw = object_kinematics(out["next_point"], batch["object_id"], model.cfg.num_objects)
                gt_center, gt_yaw = object_kinematics(batch["target_next_point"], batch["object_id"], model.cfg.num_objects)
                cur_center, cur_yaw = object_kinematics(batch["current_point"], batch["object_id"], model.cfg.num_objects)
                if velocity_weight > 0:
                    vel_loss = torch.mean((pred_center - cur_center - (gt_center - cur_center)) ** 2)
                    loss = loss + velocity_weight * vel_loss
                if yaw_weight > 0:
                    yaw_loss = torch.mean(wrap_angle_torch((pred_yaw - cur_yaw) - (gt_yaw - cur_yaw)) ** 2)
                    loss = loss + yaw_weight * yaw_loss
            if rotation_weight > 0:
                pred_rotation = object_rotation_delta(
                    batch["current_point"],
                    out["next_point"],
                    batch["object_id"],
                    model.cfg.num_objects,
                )
                gt_rotation = object_rotation_delta(
                    batch["current_point"],
                    batch["target_next_point"],
                    batch["object_id"],
                    model.cfg.num_objects,
                )
                rotation_loss = torch.mean(
                    wrap_angle_torch(pred_rotation - gt_rotation) ** 2
                )
                loss = loss + rotation_weight * rotation_loss
            if rigidity_weight > 0:
                rigidity_loss = torch.mean(
                    object_procrustes_residual(
                        batch["current_point"],
                        out["next_point"],
                        batch["object_id"],
                        model.cfg.num_objects,
                    )
                )
                loss = loss + rigidity_weight * rigidity_loss
        if train:
            backward_loss = loss / gradient_accumulation_steps
            should_step = (
                (batch_index + 1) % gradient_accumulation_steps == 0
                or batch_index + 1 == len(loader)
            )
            if scaler is not None and scaler.is_enabled():
                scaler.scale(backward_loss).backward()
                if should_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                backward_loss.backward()
                if should_step:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu()) * batch["target_next_point"].numel()
        total_points += batch["target_next_point"].numel()
    return total_loss / max(total_points, 1)


def save_history(history: List[Dict[str, float]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("balanced_pilot_300_unbiased"))
    parser.add_argument("--data-roots", type=Path, nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=Path("runs/point_hgnn_first_train"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--history-steps", type=int, default=4)
    parser.add_argument("--target-step", type=int, default=1)
    parser.add_argument("--points-per-object", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lower-steps", type=int, default=3)
    parser.add_argument("--upper-steps", type=int, default=2)
    parser.add_argument(
        "--model-type",
        choices=["full", "lower_only", "no_action", "no_upper_edges", "flat_cross_object"],
        default="full",
    )
    parser.add_argument("--pooling", choices=["mean", "max", "sum", "mean_var"], default="mean")
    parser.add_argument("--object-input", choices=["hidden", "prediction"], default="hidden")
    parser.add_argument(
        "--upper-aggregation",
        choices=["sum", "mean", "sqrt_degree"],
        default="sum",
    )
    parser.add_argument("--fusion-mode", choices=["film", "residual_film"], default="film")
    parser.add_argument("--explicit-point-velocity", action="store_true")
    parser.add_argument("--velocity-loss-weight", type=float, default=0.0)
    parser.add_argument("--yaw-loss-weight", type=float, default=0.0)
    parser.add_argument("--rotation-loss-weight", type=float, default=0.0)
    parser.add_argument("--rigidity-loss-weight", type=float, default=0.0)
    parser.add_argument("--near-threshold", type=float, default=0.18)
    parser.add_argument("--contact-threshold", type=float, default=0.05)
    parser.add_argument(
        "--upper-edge-weighting", choices=["none", "hard", "soft"], default="none"
    )
    parser.add_argument("--upper-edge-temperature", type=float, default=0.03)
    parser.add_argument("--upper-message-scale", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cache-data", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Initialize model weights from a checkpoint while starting a fresh optimizer/history.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    if args.data_roots:
        dataset_kwargs = {
            "history_steps": args.history_steps,
            "target_step": args.target_step,
            "points_per_object": args.points_per_object,
            "cache_episodes": args.cache_data,
        }
        train_set = MultiCountPointGraphDataset(args.data_roots, "train", **dataset_kwargs)
        val_set = MultiCountPointGraphDataset(args.data_roots, "val", **dataset_kwargs)
        common_loader_kwargs = {
            "collate_fn": collate,
            "num_workers": args.num_workers,
            "pin_memory": device.type == "cuda",
            "persistent_workers": args.num_workers > 0,
        }
        train_loader = DataLoader(
            train_set,
            batch_sampler=CountGroupedBatchSampler(train_set, args.batch_size, shuffle=True),
            **common_loader_kwargs,
        )
        val_loader = DataLoader(
            val_set,
            batch_sampler=CountGroupedBatchSampler(val_set, args.batch_size, shuffle=False),
            **common_loader_kwargs,
        )
    else:
        train_set = PointGraphPushDataset(
            args.data,
            "train",
            history_steps=args.history_steps,
            target_step=args.target_step,
            points_per_object=args.points_per_object,
            cache_episodes=args.cache_data,
        )
        val_set = PointGraphPushDataset(
            args.data,
            "val",
            history_steps=args.history_steps,
            target_step=args.target_step,
            points_per_object=args.points_per_object,
            cache_episodes=args.cache_data,
        )
        loader_kwargs = {
            "batch_size": args.batch_size,
            "collate_fn": collate,
            "num_workers": args.num_workers,
            "pin_memory": device.type == "cuda",
            "persistent_workers": args.num_workers > 0,
        }
        train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    cfg = PointHGNNConfig(
        num_objects=train_set.num_objects,
        history_steps=args.history_steps,
        hidden_dim=args.hidden_dim,
        lower_steps=args.lower_steps,
        upper_steps=args.upper_steps,
        model_type=args.model_type,
        pooling=args.pooling,
        object_input=args.object_input,
        upper_aggregation=args.upper_aggregation,
        fusion_mode=args.fusion_mode,
        use_explicit_point_velocity=args.explicit_point_velocity,
        near_threshold=args.near_threshold,
        contact_threshold=args.contact_threshold,
        upper_edge_weighting=args.upper_edge_weighting,
        upper_edge_temperature=args.upper_edge_temperature,
        upper_message_scale=args.upper_message_scale,
    )
    model = PointHierarchicalWorldModel(cfg).to(device)
    if args.init_checkpoint is not None and not args.resume:
        initial = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(initial["model"])
        print(f"initialized_from={args.init_checkpoint}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    args.out.mkdir(parents=True, exist_ok=True)
    config_record = {
        **vars(args),
        "data": str(args.data),
        "data_roots": [str(path) for path in args.data_roots] if args.data_roots else None,
        "out": str(args.out),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "device": str(device),
    }
    with (args.out / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2)

    history = []
    best = float("inf")
    start_epoch = 1
    last_path = args.out / "last.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        history = state.get("history", [])
        best = float(state.get("best", best))
        start_epoch = int(state["epoch"]) + 1
        rng_state = state.get("rng_state")
        if rng_state is not None:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"].cpu())
            if torch.cuda.is_available() and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(
                    [cuda_state.cpu() for cuda_state in rng_state["cuda"]]
                )
        print(f"resuming_from={last_path} start_epoch={start_epoch}")
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.velocity_loss_weight,
            args.yaw_loss_weight,
            args.rotation_loss_weight,
            args.rigidity_loss_weight,
            scaler,
            use_amp,
            args.gradient_accumulation_steps,
        )
        val_loss = run_epoch(
            model,
            val_loader,
            None,
            device,
            args.velocity_loss_weight,
            args.yaw_loss_weight,
            args.rotation_loss_weight,
            args.rigidity_loss_weight,
            None,
            use_amp,
        )
        epoch_seconds = time.perf_counter() - epoch_start
        peak_gpu_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch_seconds": epoch_seconds,
            "train_samples_per_second": len(train_set) / max(epoch_seconds, 1e-9),
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
        }
        history.append(record)
        save_history(history, args.out)
        print(
            f"epoch {epoch:03d} train_mse={train_loss:.8f} val_mse={val_loss:.8f} "
            f"seconds={epoch_seconds:.2f} samples_per_second={record['train_samples_per_second']:.1f} "
            f"peak_gpu_mb={peak_gpu_memory_mb:.1f}",
            flush=True,
        )
        if val_loss < best:
            best = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.__dict__,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "history": history,
                },
                args.out / "best.pt",
            )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg.__dict__,
                "epoch": epoch,
                "best": best,
                "history": history,
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None,
                },
            },
            last_path,
        )
    print(f"best_val_mse={best:.8f} checkpoint={args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
