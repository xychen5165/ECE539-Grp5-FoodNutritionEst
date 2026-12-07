"""Plot measured system outcomes and selected cases; no new model inference."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.results / "metrics.json").read_text())
    lookup = {(r["model"], r["policy"]): r for r in metrics["aggregate"]}
    models = ["true-intake", "B11", "B18-auto-adds"]
    labels = ["True-intake reference", "B11", "B18 + simulated adds"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    for ax, key, scale, ylabel in [
        (axes[0], "true_joint_score_mean", 1, "Mean final target deviation (lower is better)"),
        (axes[1], "true_ceiling_violation_mean", 100, "True energy ceiling violation rate (%)"),
    ]:
        x = np.arange(len(models))
        for j, (policy, color) in enumerate([("joint", "#2864a0"), ("protein_only", "#dc913d")]):
            values = [lookup[(m, policy)][key] * scale for m in models]
            error = [lookup[(m, policy)][key + "_seed_sd"] * scale for m in models]
            bars = ax.bar(x + (j - .5) * .36, values, .36, color=color,
                          label=policy.replace("_", " "), yerr=error, capsize=3)
            ax.bar_label(bars, fmt="%.5f" if scale == 1 else "%.2f", padding=4, fontsize=8)
        ax.set_xticks(x, labels, rotation=12)
        ax.set_ylabel(ylabel)
        tallest = max((lookup[(m, p)][key] + lookup[(m, p)][key + "_seed_sd"]) * scale
                      for m in models for p in ("joint", "protein_only"))
        ax.set_ylim(0, tallest * 1.25 if tallest else 1)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Nutrition5k dev intake replay with one fixed Gordon menu\n538 dishes; prediction methods: mean ± SD of three seed scores")
    fig.savefig(args.results / "system_comparison.png", dpi=170)
    plt.close(fig)

    cases = json.loads((args.results / "cases.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for row, role in enumerate(["primary_failure", "success_contrast"]):
        case = cases[role]
        for ax, key, unit in zip(axes[row], ["mass_g", "energy_kcal", "fat_g"], ["g", "kcal", "g"]):
            values = [case["true_labels"][key]] + [case["estimates"][m]["mean_prediction_for_display_only"][key]
                                                   for m in ["B11", "B18-auto-adds"]]
            bars = ax.bar(["True", "B11", "B18 + adds"], values,
                          color=["#777777", "#2864a0", "#38845b"])
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
            metric = {"mass_g": "Mass", "energy_kcal": "Energy", "fat_g": "Fat"}[key]
            ax.set_title(case["dish_id"] + "\n" + metric + f" ({unit})", fontsize=10)
            ax.margins(y=.2)
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Post-hoc extreme cases, selected by a fixed rule\nPrediction means shown for display only; no deployed ensemble or new image inference")
    fig.savefig(args.results / "case_comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
