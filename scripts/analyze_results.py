#!/usr/bin/env python
"""Summarize frozen confirmation/CEM results, compute paired statistics, and draw PNG figures."""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("artifacts/frozen_confirmation")
COUNTS = (6, 8, 10)
DATASETS = ("mixed", "ring", "staggered", "bottleneck", "branching")
OOD = ("ring", "staggered", "bottleneck", "branching")
MODELS = ("repair", "lower", "flat")
HORIZONS = (1, 5, 10, 20, 40)
METRICS = ("point_mse", "non_target_point_mse", "com_error", "rotation_error", "non_target_rotation_error", "procrustes_residual", "penetrating_pair_rate")
COLORS = {"repair": (37, 99, 235), "lower": (220, 38, 38), "flat": (22, 163, 74)}


def font(size: int, bold: bool = False):
    candidates = ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def bootstrap_ci(values: list[float], seed: int = 20260728) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    samples = rng.choice(array, size=(20000, len(array)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def sign_flip_p(differences: list[float]) -> float:
    observed = abs(mean(differences))
    permuted = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permuted.append(abs(mean([s * d for s, d in zip(signs, differences)])))
    return sum(value >= observed - 1e-15 for value in permuted) / len(permuted)


def load_rollout(count: int, dataset: str, model: str, seed: int) -> dict:
    path = ROOT / "evaluation" / "rollout" / f"n{count}_{dataset}_{model}_seed{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def line_plot(path: Path, title: str, xlabels: list[str], series: dict[str, list[float]], y_label: str, log_y: bool = False) -> None:
    width, height = 1100, 700
    image = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(image)
    draw.text((50, 28), title, fill=(17, 24, 39), font=font(28, True))
    left, top, right, bottom = 120, 105, 1040, 585
    # Keep non-finite rollout results out of Pillow coordinates.  Passing NaN
    # to ImageDraw can turn a failed baseline into a full-frame colour block.
    transformed = {
        name: [
            math.log10(max(v, 1e-20)) if log_y and math.isfinite(v)
            else v if math.isfinite(v)
            else math.nan
            for v in values
        ]
        for name, values in series.items()
    }
    all_values = [v for values in transformed.values() for v in values if math.isfinite(v)]
    if not all_values:
        raise ValueError(f"No finite values available for {title!r}")
    lo, hi = min(all_values), max(all_values); pad = max((hi - lo) * 0.12, 1e-9); lo -= pad; hi += pad
    draw.line((left, bottom, right, bottom), fill=(107, 114, 128), width=2); draw.line((left, top, left, bottom), fill=(107, 114, 128), width=2)
    for i in range(6):
        y = bottom - i * (bottom - top) / 5; value = lo + i * (hi - lo) / 5
        draw.line((left, y, right, y), fill=(229, 231, 235), width=1)
        label = f"1e{value:.1f}" if log_y else f"{value:.3g}"
        draw.text((left - 12, y), label, fill=(75, 85, 99), font=font(13), anchor="rm")
    xs = [left + i * (right - left) / max(len(xlabels) - 1, 1) for i in range(len(xlabels))]
    for x, label in zip(xs, xlabels): draw.text((x, bottom + 18), label, fill=(55, 65, 81), font=font(14), anchor="ma")
    for name, values in transformed.items():
        points = [
            (x, bottom - (v - lo) / max(hi - lo, 1e-12) * (bottom - top))
            if math.isfinite(v) else None
            for x, v in zip(xs, values)
        ]
        segment = []
        for x, point in zip(xs, points):
            if point is not None:
                segment.append(point)
                draw.ellipse((point[0]-5, point[1]-5, point[0]+5, point[1]+5), fill=COLORS[name])
                continue
            if len(segment) >= 2:
                draw.line(segment, fill=COLORS[name], width=4)
            segment = []
            draw.line((x-7, top+7, x+7, top+21), fill=COLORS[name], width=3)
            draw.line((x-7, top+21, x+7, top+7), fill=COLORS[name], width=3)
        if len(segment) >= 2:
            draw.line(segment, fill=COLORS[name], width=4)
    legend_x = 170
    for name in series:
        draw.line((legend_x, 640, legend_x+34, 640), fill=COLORS[name], width=4); draw.text((legend_x+44, 640), name, fill=(17,24,39), font=font(15), anchor="lm"); legend_x += 220
    draw.text((30, (top+bottom)/2), y_label, fill=(55,65,81), font=font(15), anchor="mm")
    path.parent.mkdir(parents=True, exist_ok=True); image.save(path)


def main() -> None:
    rows = []
    for count in COUNTS:
        for dataset in DATASETS:
            for horizon in HORIZONS:
                for model in MODELS:
                    items = [load_rollout(count, dataset, model, seed)["horizons"][str(horizon)] for seed in range(5)]
                    for metric in METRICS:
                        values = [float(item[metric]) for item in items]
                        rows.append({"count": count, "dataset": dataset, "horizon": horizon, "model": model, "metric": metric, "mean": mean(values), "std_across_seeds": stdev(values)})
    write_csv(ROOT / "confirmation_rollout_summary.csv", rows)

    comparisons = []
    scopes = {"mixed_counts": [(c, "mixed") for c in COUNTS], "ood_all": [(c, d) for c in COUNTS for d in OOD]}
    for scope, conditions in scopes.items():
        for horizon in (20, 40):
            for metric in METRICS:
                for baseline in ("lower", "flat"):
                    per_seed_pct = []
                    per_seed_diff = []
                    for seed in range(5):
                        repair = [float(load_rollout(c,d,"repair",seed)["horizons"][str(horizon)][metric]) for c,d in conditions]
                        base = [float(load_rollout(c,d,baseline,seed)["horizons"][str(horizon)][metric]) for c,d in conditions]
                        valid = [(r,b) for r,b in zip(repair,base) if math.isfinite(r) and math.isfinite(b) and b != 0]
                        per_seed_pct.append(mean((b-r)/b*100 for r,b in valid))
                        per_seed_diff.append(mean(b-r for r,b in valid))
                    low, high = bootstrap_ci(per_seed_pct)
                    comparisons.append({"scope": scope, "horizon": horizon, "metric": metric, "baseline": baseline, "repair_improvement_pct": mean(per_seed_pct), "std_across_seeds": stdev(per_seed_pct), "bootstrap95_low": low, "bootstrap95_high": high, "exact_sign_flip_p": sign_flip_p(per_seed_diff), "seed_wins": sum(v > 0 for v in per_seed_pct), "seeds": 5})
    write_csv(ROOT / "confirmation_paired_statistics.csv", comparisons)

    planning_rows = []
    for count in COUNTS:
        data = [json.loads((ROOT / "cem_planning" / f"cem_n{count}_seed{s}.json").read_text(encoding="utf-8")) for s in range(5)]
        for model in ("repair", "lower", "flat", "oracle", "random"):
            for metric in ("success", "target_position_error", "target_rotation_error", "non_target_collateral_displacement", "planning_time_seconds"):
                values = [float(item[model][metric]["mean"]) for item in data]
                planning_rows.append({"count": count, "model": model, "metric": metric, "mean": mean(values), "std_across_seeds": stdev(values)})
    write_csv(ROOT / "cem_planning_summary.csv", planning_rows)

    def rollout_mean(model: str, metric: str, horizon: int, dataset_filter: tuple[str,...]) -> list[float]:
        return [mean(float(load_rollout(c,d,model,s)["horizons"][str(horizon)][metric]) for c in COUNTS for d in dataset_filter for s in range(5)) for horizon in HORIZONS]
    line_plot(ROOT/"figures"/"ood_point_vs_horizon.png", "Frozen OOD rollout: point error", [str(h) for h in HORIZONS], {m: rollout_mean(m,"point_mse",0,OOD) for m in MODELS}, "point MSE (log scale)", True)
    line_plot(ROOT/"figures"/"ood_rotation_vs_horizon.png", "Frozen OOD rollout: rotation error", [str(h) for h in HORIZONS], {m: rollout_mean(m,"rotation_error",0,OOD) for m in MODELS}, "rotation error (rad)", False)
    count_series = {m: [mean(float(load_rollout(c,"mixed",m,s)["horizons"]["40"]["point_mse"]) for s in range(5)) for c in COUNTS] for m in MODELS}
    line_plot(ROOT/"figures"/"count_scaling_h40.png", "Frozen mixed-layout H40 count scaling", [str(c) for c in COUNTS], count_series, "point MSE (log scale)", True)
    planning_series = {m: [next(r["mean"] for r in planning_rows if r["count"]==c and r["model"]==m and r["metric"]=="success") for c in COUNTS] for m in MODELS}
    line_plot(ROOT/"figures"/"cem_success_by_count.png", "CEM planning success by object count", [str(c) for c in COUNTS], planning_series, "success rate", False)

    headline = {"confirmation_conditions": 15, "episodes_per_condition": 90, "seeds": 5, "paired_statistics": comparisons, "planning": planning_rows}
    (ROOT / "FINAL_RESULTS.json").write_text(json.dumps(headline, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
