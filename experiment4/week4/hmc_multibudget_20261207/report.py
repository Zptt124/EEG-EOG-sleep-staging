"""Render the HMC pilot report and three-budget confidence interval plot."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def format_effect(effect):
    low, high = effect["ci95_pp"]
    return f'{effect["estimate_pp"]:+.2f} [{low:+.2f}, {high:+.2f}]'


def render(output):
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    margin = str(summary["primary_margin_minutes"])
    main = summary[margin]
    scopes = [(margin, f"Primary shared scoring mask, Δ={margin}"),
              ("0", "Shared scoring mask, Δ=0")]
    lines = [
        "# HMC-50 annotation budget and block layout",
        "",
        "Exploratory paired analysis of random sampling on HMC-50 with the full-source K1 model.",
        "Each result averages 50 participants, five starting-model seeds and eight fixed replay rosters.",
        "Intervals are paired 95% bootstrap intervals. Differences are Macro-F1 percentage points.",
        "",
        "| Shared mask | Median retention across nights | Empty draws |",
        "|---|---:|---:|",
    ]
    for key in ("15", "0", "independent10_common0"):
        mask = audit["masks"][key]
        median = mask["night_median_retention_percentiles_0_10_50_90_100"][2]
        label = {"15": "Δ=15", "0": "Δ=0",
                 "independent10_common0": "10-minute sampling check, Δ=0"}[key]
        lines.append(f'| {label} | {median:.1%} | {mask["empty_draws"]}/{mask["draws"]} |')
    rendered = set()
    for key, title in scopes:
        if key in rendered:
            continue
        rendered.add(key)
        section = summary[key]
        lines += ["", f"## {title}", "",
                  "| Budget | Random single block | Random block per third | Layout gain [95% CI] |",
                  "|---|---:|---:|---:|"]
        for i, budget in enumerate((10, 30, 60)):
            single, three = section["absolute_scores"][2*i:2*i+2]
            lines.append(f"| {budget} min | {single:.2f} | {three:.2f} | {format_effect(section['layouts'][i])} |")
        lines += ["", f"60-minute layout gain minus 10-minute layout gain is "
                  f"**{format_effect(section['interaction'])} pp**."]
    low, high = main["interaction"]["ci95_pp"]
    if -1 <= low <= high <= 1:
        reading = "The endpoint interaction interval is within the prespecified ±1 pp practical bounds."
    elif low > 0 or high < 0:
        reading = "The endpoint interaction interval excludes zero. Interpret its width alongside the ±1 pp practical bounds."
    else:
        reading = "The endpoint interaction is unresolved against zero and the ±1 pp practical bounds."
    check = summary["independent10"]
    lines += ["", reading, "", "## Ten-minute sampling check", "",
              f"With a four-condition shared zero-margin mask, the nested layout effect is "
              f"{format_effect(check['layouts'][0])} pp. The independently sampled layout effect is "
              f"{format_effect(check['layouts'][1])} pp. Independent minus nested is "
              f"**{format_effect(check['interaction'])} pp**.",
              "", f"The maximum archived 30-minute replay error across the runtime checks was "
              f"{summary['max_archived_error_pp']:.6f} pp."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    estimates = np.array([x["estimate_pp"] for x in main["layouts"]])
    limits = np.array([x["ci95_pp"] for x in main["layouts"]]).T
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.errorbar([10, 30, 60], estimates, yerr=np.abs(limits - estimates),
                marker="o", linewidth=1.8, capsize=4, color="#18685c")
    ax.axhline(0, color="#687078", linewidth=.8)
    ax.set(xticks=[10, 30, 60], xlabel="Annotation budget per night (min)",
           ylabel="Three blocks minus one block\nMacro-F1 (percentage points)",
           title=f"HMC-50 layout gain, shared Δ={margin} min")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "layout_gain.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
