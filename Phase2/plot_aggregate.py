#!/usr/bin/env python3
"""Regenerate the two public charts using only curated aggregate CSV files."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(ROOT / "aggregate/paper_comparison.csv")
    if len(rows) != 7:
        raise ValueError("Expected seven aggregate primary metric rows")
    u = pd.read_csv(ROOT / "aggregate/uncertainty_comparison.csv").iloc[0]
    n = int(rows["n"].iloc[0])
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#23364a", "axes.titleweight": "bold",
        "figure.facecolor": "white",
    })
    colors = ["#8895a7", "#127b82", "#d58d35"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        means = [row.persistence_mean, row.pilot_mean, row.paper_table2_mean]
        sd = [row.persistence_sample_sd, row.pilot_sample_sd, row.paper_table2_sd]
        ax.bar(range(3), means, yerr=sd, capsize=4, color=colors, width=.65,
               error_kw={"lw": 1.3, "ecolor": "#263748"})
        ax.set_xticks(range(3), ["Persist.", "Pilot", "Paper"])
        ax.set_title(row.label + (" ↑" if row.direction == "higher" else " ↓"), fontsize=10)
        ax.set_ylim(bottom=min(0, min(np.array(means) - sd) * 1.12))
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        ax.set_ylabel("pp" if "MAE" in row.label else "Score", fontsize=8)
        ax.tick_params(axis="both", labelsize=9)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        .02, .84,
        f"READING THE CHART\n\nPilot and persistence: n={n}\n"
        "Paper: Table 2, all subjects,\nsingle-image internal test\n\n"
        "Bars = mean ± SD\nDifferent test cohorts/protocols.\nNot a significance test.",
        va="top", fontsize=10, linespacing=1.5, color="#34465a")
    fig.suptitle("BrLP pilot | Seven primary metrics", fontsize=19, x=.05,
                 ha="left", fontweight="bold", color="#17354b")
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(args.output / "primary_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    ax.errorbar([u.pilot_mean, u.paper_mean], [1, 0],
                xerr=[u.pilot_sample_sd, u.paper_sd], fmt="o", ms=10, capsize=6,
                color="#127b82", ecolor="#34465a")
    ax.axvline(0, color="#9aa8b6", lw=1)
    ax.set_yticks([1, 0], [f"BrLP pilot (n={n})", "Paper Sec. 5.6.3"])
    ax.set_xlim(-.25, 1)
    ax.set_xlabel("Spearman rank correlation (mean ± SD)")
    ax.set_title("Voxel uncertainty vs. squared prediction error")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output / "uncertainty_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
