"""D（12-05）：阅片片段数–分数权衡图。只读本目录树里已提交的 summary.json，不重新计算。

左图：各方案在自身口径 d1 下的绝对 Macro-F1（描述用；各点掩码不同，点与点之间不直接相减）。
右图：配对估计 R_k − R_1（d1，人 × seed 双维 bootstrap 95% 区间）。
输出：../results/tradeoff_fragments_vs_f1.png 和 .pdf
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DISP = HERE.parent / "results" / "summary.json"
BSN = HERE.parent.parent / "results" / "summary.json"
OUT = HERE.parent / "results" / "tradeoff_fragments_vs_f1"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KS = [1, 2, 3, 4, 6, 10, 12, 20, 30, 60]


def main():
    for p in (DISP, BSN):
        if not p.exists():
            print(f"ERROR: missing {p}", flush=True)
            sys.exit(1)
    d = json.loads(DISP.read_text())
    b = json.loads(BSN.read_text())
    frag, absd = d["fragments"], d["absolute_own_mask_d1"]
    bfrag, babs = b["fragments"], b["absolute_own_mask_d1"]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)

    # 左：绝对分
    x = [frag[f"R{k}"] for k in KS]
    y = [absd[f"R{k}"] for k in KS]
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=5, zorder=3, label="Random blocks, k equal segments (R_k)")
    for k in (1, 3, 10, 30, 60):
        ax.annotate(f"{k}×{30 / k:g} min" if k < 60 else "60×30 s", (frag[f"R{k}"], absd[f"R{k}"]),
                    textcoords="offset points", xytext=(-6, 8) if k == 30 else (6, -12), color=INK2, fontsize=8,
                    ha="right" if k == 30 else "left")
    pts = [("D3", "Three-block coverage (D3, ours)", ORANGE, (8, -4)),
           ("S_U", "BayesSleepNet-style scatter (S_U)", AQUA, (-10, -14)),
           ("S_top", "Top-uncertainty scatter (S_top)", YELLOW, (8, -4))]
    for key, lab, col, off in pts:
        ax.scatter(bfrag[key], babs[key], s=70, color=col, edgecolor="white", linewidth=2, zorder=4, label=lab)
        ax.annotate(key, (bfrag[key], babs[key]), textcoords="offset points", xytext=off, color=INK, fontsize=8,
                    ha="right" if off[0] < 0 else "left")
    ax.axhline(absd["zero_shot_full_window"], color=INK2, lw=1, ls="--", zorder=1)
    ax.text(1.05, absd["zero_shot_full_window"] + 0.3, "zero-shot (no labels, full window)", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 6, 10, 20, 30, 60])
    ax.set_xticklabels(["1", "2", "3", "6", "10", "20", "30", "60"])
    ax.set_xlabel("Annotated fragments per night (reading switches, proxy for cost)")
    ax.set_ylabel("Macro-F1 (%), own mask d1")
    ax.set_title("A. Same 60 labelled epochs (30 min), different layouts", loc="left", color=INK, fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    # 右：配对增益
    gk = [0.0] + [d["pairs"][f"R{k}-R1"]["d1"]["mean"] for k in KS[1:]]
    lo = [0.0] + [d["pairs"][f"R{k}-R1"]["d1"]["ci95"][0] for k in KS[1:]]
    hi = [0.0] + [d["pairs"][f"R{k}-R1"]["d1"]["ci95"][1] for k in KS[1:]]
    xs = [frag[f"R{k}"] for k in KS]
    bx.fill_between(xs, lo, hi, color=BLUE, alpha=0.15, lw=0)
    bx.plot(xs, gk, color=BLUE, lw=2, marker="o", ms=5)
    bx.axhline(0, color=INK2, lw=1)
    bx.set_xscale("log")
    bx.set_xticks([1, 2, 3, 6, 10, 20, 30, 60])
    bx.set_xticklabels(["1", "2", "3", "6", "10", "20", "30", "60"])
    bx.set_xlabel("Annotated fragments per night")
    bx.set_ylabel("Paired gain over one 30-min block (pp)")
    bx.set_title("B. Paired gain R_k − R_1, 95% CI", loc="left", color=INK, fontsize=10)
    bx.grid(axis="y", color=GRID, lw=0.8)
    for k in (3, 30):
        i = KS.index(k)
        bx.annotate(f"+{gk[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]", (xs[i], gk[i]), textcoords="offset points",
                    xytext=(6, -12), color=INK2, fontsize=8)

    fig.text(0.01, 0.005, "HMC-50 dev (exploratory), K1 seeds 0-4 × 8 replay rosters, v02 last-layer calibration. "
             "Panel A points use each arm's own mask (descriptive); panel B is paired on common masks.",
             color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT.with_suffix(".png"))
    fig.savefig(OUT.with_suffix(".pdf"))
    print(f"wrote {OUT.name}.png/.pdf", flush=True)


if __name__ == "__main__":
    main()
