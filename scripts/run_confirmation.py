#!/usr/bin/env python
"""Evaluate locked repair and baselines on untouched confirmation datasets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


POINT_BATCH = {6: 128, 8: 96, 10: 64}
FLAT_BATCH = {6: 48, 8: 24, 10: 12}
DATASETS = ("mixed", "ring", "staggered", "bottleneck", "branching")


def run(command: list[str], log, retries: int = 3) -> None:
    log.write("\n$ " + subprocess.list2cmdline(command) + "\n")
    log.flush()
    for attempt in range(retries):
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            return
        log.write(f"retry={attempt + 1}/{retries} returncode={result.returncode}\n")
        log.flush()
    raise subprocess.CalledProcessError(result.returncode, command)


def checkpoint(model: str, seed: int, patterns: dict[str, str]) -> Path:
    if model == "repair":
        return Path(patterns["repair"].format(seed=seed))
    return Path(patterns[model].format(seed=seed))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/frozen_confirmation"))
    parser.add_argument("--counts", nargs="+", type=int, default=[6, 8, 10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--models", nargs="+", choices=["repair", "lower", "flat"], default=["repair", "lower", "flat"])
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--tasks", nargs="+", choices=["single", "rollout"], default=["single", "rollout"])
    parser.add_argument(
        "--repair-checkpoint-pattern",
        default="checkpoints/pivot_seed{seed}.pt",
    )
    parser.add_argument("--lower-checkpoint-pattern", default="checkpoints/lower_seed{seed}.pt")
    parser.add_argument("--flat-checkpoint-pattern", default="checkpoints/flat_seed{seed}.pt")
    args = parser.parse_args()
    manifest = json.loads((args.root / "FROZEN_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Frozen confirmation data generation is not complete")
    with (args.root / "evaluation.log").open("a", encoding="utf-8", buffering=1) as log:
        for count in args.counts:
            for dataset in args.datasets:
                data = args.root / "data" / f"n{count}_{dataset}"
                if not data.exists():
                    raise FileNotFoundError(data)
                for model in args.models:
                    for seed in args.seeds:
                        patterns = {"repair": args.repair_checkpoint_pattern, "lower": args.lower_checkpoint_pattern, "flat": args.flat_checkpoint_pattern}
                        ckpt = checkpoint(model, seed, patterns)
                        batch = (FLAT_BATCH if model == "flat" else POINT_BATCH).get(count, 8)
                        common = ["--data", str(data), "--checkpoint", str(ckpt), "--split", "test", "--batch-size", str(batch), "--device", "cuda", "--amp", "--num-objects-override", str(count)]
                        projection = ["--rigid-output-projection"] if model == "repair" else []
                        stem = f"n{count}_{dataset}_{model}_seed{seed}"
                        if "single" in args.tasks:
                            out = args.root / "evaluation" / "single" / f"{stem}.json"
                            if not out.exists():
                                out.parent.mkdir(parents=True, exist_ok=True)
                                run([sys.executable, "evaluation/evaluate.py", *common, "--cache-data", *projection, "--out-json", str(out)], log)
                        if "rollout" in args.tasks:
                            out = args.root / "evaluation" / "rollout" / f"{stem}.json"
                            if not out.exists():
                                out.parent.mkdir(parents=True, exist_ok=True)
                                run([sys.executable, "evaluation/rollout.py", *common, "--out-json", str(out), "--horizons", "1", "5", "10", "20", "40", *projection], log)


if __name__ == "__main__":
    main()
