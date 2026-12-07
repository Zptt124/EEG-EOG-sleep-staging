"""Write a GitHub-ready aggregate report from the locked DOD follow-up."""
import json
from pathlib import Path
import sys


def effect(row):
    low, high = row["ci95"]
    return f"{row['pp']:+.3f} [{low:+.3f}, {high:+.3f}]"


def main(work):
    results = json.loads((work / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((work / "audit.json").read_text(encoding="utf-8"))
    lines = [
        "# DOD external follow-up for coverage annotation budgets",
        "",
        "K1 replay on 55 DOD-O and 25 DOD-H recordings. Cohorts are weighted 55:25. "
        "A paired percentile bootstrap resamples people within cohort and five seeds jointly.",
        "",
        "The primary estimand is 30 minutes with three blocks minus 20 minutes with six blocks "
        "on a common unannotated scoring set. Positive differences favor the 30-minute reference. "
        "The 20-minute alternative meets the prespecified noninferiority rule if the upper "
        "endpoint of its paired 95% interval is below +1 pp.",
        "",
        "| Comparison | DOD-O | DOD-H | Combined |",
        "|---|---:|---:|---:|",
    ]
    for scope, key, label in (
        ("common0", "30m_3_minus_20m_6", "Reference minus 20m/6, common Δ=0 (primary)"),
        ("pair15", "30m_3_minus_20m_6", "Reference minus 20m/6, pair Δ=15"),
        ("common15", "30m_3_minus_20m_6", "Reference minus 20m/6, three-arm Δ=15"),
        ("common0", "30m_3_minus_20m_3", "Reference minus 20m/3, common Δ=0"),
        ("common0", "20m_6_minus_20m_3", "20m/6 minus 20m/3, common Δ=0"),
    ):
        row = results[scope][key]
        lines.append(f"| {label} | " + " | ".join(effect(row[c]) for c in ("dodo","dodh","combined")) + " |")
    lines += ["", "All differences are Macro-F1 percentage points with 95% intervals.",
              "", "## Primary-mask Macro-F1 and anchor", "",
              "| Arm | DOD-O | DOD-H | Combined |", "|---|---:|---:|---:|"]
    for key in ("zero", "20m_3", "20m_6", "30m_3"):
        lines.append(f"| {key} | " + " | ".join(f"{results['common0'][key][c]['pp']:.2f}"
                                                for c in ("dodo","dodh","combined")) + " |")
    lines += ["", "## Scoring retention", "",
              "| Scope | DOD-O median | DOD-H median | Empty masks |",
              "|---|---:|---:|---:|"]
    for key in ("common0", "common15", "pair15"):
        o,h = audit[key]["dodo"],audit[key]["dodh"]
        lines.append(f"| {key} | {o['median_retention']:.1%} | {h['median_retention']:.1%} | {o['empty']+h['empty']} |")
    lines += ["", "The local DOD archives provide consensus labels. An on-mask "
              "leave-one-rater-out expert comparison requires individual hypnograms.",
              "", f"Maximum score difference on archived 30-minute and zero-minute replay checks "
              f"was {results['max_archive_error_pp']:.6f} pp.", "",
              "Run `run_followup.py audit` and then `run_followup.py run` from the project root "
              "using the existing CUDA Python environment and UTF-8 mode. Run `render.py OUTPUT_DIRECTORY` "
              "to regenerate this report. See [the protocol](protocol.md) for the locked design."]
    (work/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
