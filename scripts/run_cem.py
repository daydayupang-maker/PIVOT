#!/usr/bin/env python
"""Resume-safe CEM planning matrix on frozen mixed confirmation data."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


POINT_BATCH = {6: 128, 8: 96, 10: 64}
FLAT_BATCH = {6: 48, 8: 24, 10: 12}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/frozen_confirmation"))
    parser.add_argument("--counts", nargs="+", type=int, default=[6, 8, 10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--num-scenes", type=int, default=18)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--repair-checkpoint-pattern", default="checkpoints/pivot_seed{seed}.pt")
    parser.add_argument("--lower-checkpoint-pattern", default="checkpoints/lower_seed{seed}.pt")
    parser.add_argument("--flat-checkpoint-pattern", default="checkpoints/flat_seed{seed}.pt")
    args = parser.parse_args()
    out_root = args.root / "cem_planning"
    out_root.mkdir(parents=True, exist_ok=True)
    with (args.root / "cem_planning.log").open("a", encoding="utf-8", buffering=1) as log:
        for count in args.counts:
            data = args.root / "data" / f"n{count}_mixed"
            for seed in args.seeds:
                out = out_root / f"cem_n{count}_seed{seed}.csv"
                if out.exists() and out.with_suffix(".json").exists() and out.with_suffix(".config.json").exists():
                    continue
                repair = Path(args.repair_checkpoint_pattern.format(seed=seed))
                lower = Path(args.lower_checkpoint_pattern.format(seed=seed))
                flat = Path(args.flat_checkpoint_pattern.format(seed=seed))
                command = [
                    sys.executable, "planning/cem_planning.py", "--data", str(data),
                    "--checkpoints", f"repair={repair}", f"lower={lower}", f"flat={flat}",
                    "--rigid-projection-models", "repair", "--split", "test",
                    "--num-scenes", str(args.num_scenes), "--horizon", "20",
                    "--candidates", str(args.candidates), "--batch-size", str(FLAT_BATCH.get(count, 8)),
                    "--model-batch-sizes", f"repair={POINT_BATCH.get(count, 8)}", f"lower={POINT_BATCH.get(count, 8)}", f"flat={FLAT_BATCH.get(count, 8)}",
                    "--planner", "cem", "--cem-iterations", str(args.iterations),
                    "--cem-elite-fraction", "0.125", "--cem-smoothing", "0.7",
                    "--seed", str(seed), "--device", "cuda", "--amp", "--out", str(out),
                ]
                log.write("\n$ " + subprocess.list2cmdline(command) + "\n")
                log.flush()
                for attempt in range(3):
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode == 0:
                        break
                    log.write(f"retry={attempt + 1}/3 returncode={result.returncode}\n")
                    log.flush()
                else:
                    raise subprocess.CalledProcessError(result.returncode, command)


if __name__ == "__main__":
    main()
