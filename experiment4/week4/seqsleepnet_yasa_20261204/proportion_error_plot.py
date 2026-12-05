"""Per-stage proportion MAE figure for the supplementary analysis.

Two panels per cohort group: per-stage proportion absolute error for the K1 arms
(A-D, solid) and zero-shot YASA on each arm's mask (hollow), and the paired D-A
difference with 95% intervals (negative = proportion error fell).

Usage (after `python proportion_error.py COHORT report`):

    python proportion_error_plot.py hmc dod
    python proportion_error_plot.py hmc --delta 0
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from proportion_error import OUT, STAGES, ARMS

# Categorical order fixed by arm; validated on the white surface (skill validator).
ARM_COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}
DOWN = "#257de0"      # D-A negative: proportion error fell
UP = "#ec4647"        # D-A positive: proportion error rose
MID = "#efefef"       # D-A near zero
INK = "#191919"
SUB = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def errors(entry):
    estimate = np.asarray(entry["estimate"], dtype=float)
    lo, hi = (np.asarray(entry["ci95"][0], dtype=float), np.asarray(entry["ci95"][1], dtype=float))
    return estimate, estimate - lo, hi - estimate


def style(axes, x, panel):
    axes.set_xticks(x)
    axes.set_xticklabels(STAGES, fontsize=10, color=SUB)
    axes.tick_params(axis="both", colors=SUB, length=0)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axes.spines[spine].set_color(AXIS)
    axes.yaxis.grid(True, color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    if panel == "top":
        axes.set_ylabel("Proportion absolute error (pp)", fontsize=10, color=INK)
        axes.set_xlabel("")
    else:
        axes.set_ylabel("K1 D−A proportion MAE (pp)", fontsize=10, color=INK)
        axes.set_xlabel("Sleep stage", fontsize=10, color=SUB)
        axes.axhline(0, color=AXIS, lw=1)


def plot_cohort(cohort, group, delta):
    summary = json.loads((OUT / f"{cohort}_summary.json").read_text())
    entry = summary["groups"][group][delta]
    x = np.arange(len(STAGES))
    width = 0.8 / (2 * len(ARMS))
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.8), sharex=True,
                             gridspec_kw={"height_ratios": [1.7, 1]})
    # --- top: K1 arms (solid) and YASA per arm mask (hollow) ---
    handles = []
    for k, arm in enumerate(ARMS):
        offset = (2 * k - (2 * len(ARMS) - 1) / 2) * width
        est, ylo, yhi = errors(entry["K1"]["arms"][arm]["mae"])
        handles.append(axes[0].bar(x + offset, est, width * 0.92, color=ARM_COLORS[arm],
                                   yerr=[ylo, yhi], error_kw=dict(ecolor=SUB, elinewidth=1,
                                                                  capsize=2),
                                   label=f"K1 {arm}"))
        est, ylo, yhi = errors(entry["YASA"]["arms"][arm]["mae"])
        handles.append(axes[0].bar(x + offset + width, est, width * 0.92, color="none",
                                   edgecolor=ARM_COLORS[arm], linewidth=1.4,
                                   yerr=[ylo, yhi], error_kw=dict(ecolor=SUB, elinewidth=1,
                                                                  capsize=2),
                                   label=f"YASA {arm}"))
    axes[0].legend(handles=handles, loc="upper right", ncol=2, fontsize=8.5,
                   frameon=False, labelcolor=SUB)
    # --- bottom: D-A paired difference for the four-arm contrast (K1), signed ---
    k1_est, k1_lo, k1_hi = errors(entry["K1"]["d_minus_a"]["mae"])
    k1_colors = [UP if v > 1e-9 else DOWN if v < -1e-9 else MID for v in k1_est]
    axes[1].bar(x, k1_est, 0.5, color=k1_colors, yerr=[k1_lo, k1_hi],
                error_kw=dict(ecolor=SUB, elinewidth=1, capsize=2))
    for k, (value, hi) in enumerate(zip(k1_est, k1_hi)):
        axes[1].text(x[k], value + hi + 0.05, f"{value:.1f}",
                     ha="center", va="bottom", fontsize=7.5, color=SUB)
    style(axes[0], x, "top")
    style(axes[1], x, "bottom")
    retained = entry["retained"] * 100
    fig.suptitle(f"{cohort.upper()} {group} - proportion error on the shared four-arm masks "
                 f"(Δ={delta} min, retention {retained:.1f}%; bottom: K1 D−A)",
                 fontsize=12, color=INK)
    path = OUT / f"{cohort}_{group}_delta{delta}_proportion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohorts", nargs="+", choices=("hmc", "dod"))
    parser.add_argument("--delta", default="15", choices=("0", "15"))
    args = parser.parse_args()
    for cohort in args.cohorts:
        summary = json.loads((OUT / f"{cohort}_summary.json").read_text())
        for group in summary["groups"]:
            plot_cohort(cohort, group, args.delta)
