#!/usr/bin/env python
"""Generate untouched frozen-confirmation datasets with disjoint simulator seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


LAYOUTS = {
    "ring": "ring",
    "staggered": "staggered",
    "bottleneck": "bottleneck",
    "branching": "branching_chain",
    "mixed": "chain,cluster,l_shape,ring,staggered,bottleneck,branching_chain",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/frozen_confirmation"))
    parser.add_argument("--counts", nargs="+", type=int, default=[6, 8, 10])
    parser.add_argument("--per-bucket-test", type=int, default=30)
    parser.add_argument("--seed-base", type=int, default=70000)
    parser.add_argument("--variant", default="soft14_s05_r01_q1")
    parser.add_argument("--rotation-loss-weight", type=float, default=0.01)
    parser.add_argument(
        "--checkpoint-pattern",
        default="checkpoints/pivot_seed{seed}.pt",
    )
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    checkpoints = {str(seed): Path(args.checkpoint_pattern.format(seed=seed)) for seed in range(5)}
    manifest = {
        "status": "generating",
        "created_at_unix": time.time(),
        "locked_configuration": {
            "variant": args.variant,
            "upper_edge_weighting": "soft",
            "near_threshold": 0.14,
            "upper_edge_temperature": 0.03,
            "upper_message_scale": 0.5,
            "rotation_loss_weight": args.rotation_loss_weight,
            "rigidity_loss_weight": 0.1,
            "rigid_output_projection": True,
        },
        "checkpoint_sha256": {seed: sha256(path) for seed, path in checkpoints.items()},
        "seed_policy": "seed_base + num_objects*100 + layout_index; disjoint from all tuning sets",
        "datasets": {},
    }
    manifest_path = args.root / "FROZEN_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (args.root / "generation.log").open("a", encoding="utf-8", buffering=1) as log:
        for count in args.counts:
            for layout_index, (name, generator_name) in enumerate(LAYOUTS.items()):
                out = args.root / "data" / f"n{count}_{name}"
                seed = args.seed_base + count * 100 + layout_index
                expected = args.per_bucket_test * 3
                present = len(list((out / "test").rglob("*.npz"))) if out.exists() else 0
                if present != expected:
                    command = [
                        sys.executable, "data/generate_unbiased_balanced_dataset.py",
                        "--out", str(out), "--per-bucket-train", "0", "--per-bucket-val", "0",
                        "--per-bucket-test", str(args.per_bucket_test), "--steps", "50",
                        "--num-objects", str(count), "--arena-protocol", "fixed_density",
                        "--seed", str(seed), "--allowed-layouts", generator_name,
                    ]
                    log.write("\n$ " + subprocess.list2cmdline(command) + "\n")
                    log.flush()
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode != 0:
                        raise subprocess.CalledProcessError(result.returncode, command)
                present = len(list((out / "test").rglob("*.npz")))
                if present != expected:
                    raise RuntimeError(f"{out}: expected {expected}, found {present}")
                manifest["datasets"][f"n{count}_{name}"] = {
                    "path": str(out), "seed": seed, "episodes": present, "used_for_tuning": False
                }
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["status"] = "complete"
    manifest["completed_at_unix"] = time.time()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
