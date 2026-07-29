#!/usr/bin/env python
"""Render README figures from the compact public result CSV files."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
COUNTS = (6, 8, 10)
HORIZONS = (1, 5, 10, 20, 40)
OOD_LAYOUTS = ("ring", "staggered", "bottleneck", "branching")
MODELS = ("repair", "lower", "flat")
LABELS = {"repair": "PIVOT", "lower": "Lower-only", "flat": "Flat graph"}
COLORS = {"repair": "#2563EB", "lower": "#D97706", "flat": "#6B7280"}
MARKERS = {"repair": "o", "lower": "s", "flat": "^"}


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.titlesize": 18, "axes.titleweight": "bold",
        "axes.labelsize": 13, "axes.edgecolor": "#94A3B8",
        "xtick.color": "#334155", "ytick.color": "#334155",
        "text.color": "#0F172A", "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def setup_axis(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", pad=24)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, color="#64748B", fontsize=10.5)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def aggregate_ood(rows: list[dict[str, str]], metric: str, model: str, horizon: int) -> tuple[float, float, int]:
    selected = [row for row in rows if row["metric"] == metric and row["model"] == model
                and int(row["horizon"]) == horizon and row["dataset"] in OOD_LAYOUTS]
    means = np.asarray([number(row["mean"]) for row in selected], dtype=float)
    stds = np.asarray([number(row["std_across_seeds"]) for row in selected], dtype=float)
    diverged = int((~np.isfinite(means)).sum())
    if diverged:
        return math.nan, math.nan, diverged
    return float(means.mean()), float(np.sqrt(np.mean(stds ** 2))), 0


def rollout_plot(rows: list[dict[str, str]], metric: str, title: str, ylabel: str,
                 filename: str, log_y: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    setup_axis(ax, title, "Mean across 3 object counts, 4 unseen layouts, and 5 paired seeds")
    finite_values: list[float] = []
    divergence: dict[str, list[int]] = {model: [] for model in MODELS}
    for model in MODELS:
        values, errors = [], []
        for horizon in HORIZONS:
            value, error, failed = aggregate_ood(rows, metric, model, horizon)
            values.append(value); errors.append(error)
            if failed:
                divergence[model].append(horizon)
            elif math.isfinite(value):
                finite_values.append(value)
        ax.errorbar(HORIZONS, values, yerr=errors, color=COLORS[model],
                    marker=MARKERS[model], markersize=6, linewidth=2.2,
                    capsize=3, label=LABELS[model])

    if log_y:
        ax.set_yscale("log")
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Rollout horizon (steps)")
    ax.set_ylabel(ylabel)
    if finite_values:
        marker_y = max(finite_values) * (1.55 if log_y else 1.08)
        if not log_y:
            lo, hi = ax.get_ylim(); marker_y = lo + 0.92 * (hi - lo)
        for model, horizons in divergence.items():
            if not horizons:
                continue
            ax.scatter(horizons, [marker_y] * len(horizons), marker="X", s=70,
                       color=COLORS[model], zorder=5)
    ax.text(0.02, 0.055, "×  Flat graph produced a non-finite rollout",
            transform=ax.transAxes, fontsize=9.5, color=COLORS["flat"],
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                  "edgecolor": "#CBD5E1", "alpha": 0.95})
    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    save(fig, FIGURES / filename)


def count_scaling_plot(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    setup_axis(ax, "H40 error scaling with object count",
               "Mixed-layout test set; mean and standard deviation across 5 seeds")
    finite_values, diverged_counts = [], []
    for model in MODELS:
        values, errors = [], []
        for count in COUNTS:
            row = next(item for item in rows if item["dataset"] == "mixed"
                       and item["metric"] == "point_mse" and item["model"] == model
                       and int(item["horizon"]) == 40 and int(item["count"]) == count)
            value, error = number(row["mean"]), number(row["std_across_seeds"])
            if math.isfinite(value): finite_values.append(value)
            elif model == "flat": diverged_counts.append(count)
            values.append(value); errors.append(error)
        displayed_errors = None if model == "flat" else errors
        ax.errorbar(COUNTS, values, yerr=displayed_errors, color=COLORS[model],
                    marker=MARKERS[model], markersize=7, linewidth=2.2,
                    capsize=3, label=LABELS[model])
    ax.set_yscale("log")
    ax.set_xticks(COUNTS)
    ax.set_xlabel("Number of rigid objects")
    ax.set_ylabel("Point MSE (log scale)")
    if diverged_counts:
        marker_y = max(finite_values) * 1.65
        ax.scatter(diverged_counts, [marker_y] * len(diverged_counts), marker="X",
                   s=80, color=COLORS["flat"], zorder=5)
        for count in diverged_counts:
            ax.annotate("DIVERGED", (count, marker_y), xytext=(0, -18),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=COLORS["flat"])
    ax.text(0.02, 0.58, "Flat graph instability\nN=6: 4.68 ± 10.40\nN=8/10: NaN",
            transform=ax.transAxes, fontsize=10, color=COLORS["flat"],
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC",
                  "edgecolor": "#CBD5E1"})
    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    save(fig, FIGURES / "count_scaling_h40.png")


def cem_plot(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    setup_axis(ax, "CEM planning success by object count",
               "Strict goal success; mean and standard deviation across 5 paired seeds")
    for model in MODELS:
        selected = [next(row for row in rows if int(row["count"]) == count
                         and row["model"] == model and row["metric"] == "success")
                    for count in COUNTS]
        values = [number(row["mean"]) for row in selected]
        errors = [number(row["std_across_seeds"]) for row in selected]
        ax.errorbar(COUNTS, values, yerr=errors, color=COLORS[model],
                    marker=MARKERS[model], markersize=7, linewidth=2.2,
                    capsize=4, label=LABELS[model])
    ax.set_xticks(COUNTS)
    ax.set_xlabel("Number of rigid objects")
    ax.set_ylabel("Strict goal success")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.text(0.02, 0.90, "+10.4 percentage points\nvs lower-only (overall)",
            transform=ax.transAxes, color=COLORS["repair"], fontsize=11,
            fontweight="bold", va="top",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#EFF6FF",
                  "edgecolor": "#BFDBFE"})
    save(fig, FIGURES / "cem_success_by_count.png")


def main() -> None:
    apply_style()
    rollout_rows = read_csv("confirmation_rollout_summary.csv")
    planning_rows = read_csv("cem_planning_summary.csv")
    rollout_plot(rollout_rows, "point_mse", "OOD rollout trajectory error",
                 "Point MSE (log scale)", "ood_point_vs_horizon.png", True)
    rollout_plot(rollout_rows, "rotation_error", "OOD rollout rotation error",
                 "Rotation error (rad)", "ood_rotation_vs_horizon.png", False)
    count_scaling_plot(rollout_rows)
    cem_plot(planning_rows)


if __name__ == "__main__":
    main()
