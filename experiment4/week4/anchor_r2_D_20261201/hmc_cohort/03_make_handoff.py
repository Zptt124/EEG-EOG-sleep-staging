"""D → C：HMC 独立队列交付文件（合格名单、导联映射、评分掩码）。不含分期真值，真值由 D 保管，冻结后评分时使用。"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.audit)
    if (d.status != "eligible").any():
        fail("non-eligible records present; handle before handoff")
    if (d.unscored_in_window != 0).any():
        fail("unscored epochs inside lights window; mask must list epochs explicitly")

    def flags(r):
        f = []
        if r.eeg_p95_uv - r.eeg_p05_uv > 300:
            f.append("extreme_eeg_amplitude")
        if max(r.eeg_sat_frac, r.e1_sat_frac, r.e2_sat_frac) > 0.01:
            f.append("saturation_gt_1pct")
        if r.flat_epochs_eeg >= 10 or r.flat_epochs_eog >= 10:
            f.append("flat_epochs_ge_10")
        if r.win_N3 == 0:
            f.append("no_N3_in_window")
        return ";".join(f)

    d["quality_flags"] = d.apply(flags, axis=1)
    off = d.lights_window.str.strip("[)").str.split(",", expand=True).astype(int)
    roster = pd.DataFrame(dict(record_id=d.record, subject_id=d.record, cohort="HMC_v1.1_independent",
                               status="eligible", start_epoch=off[0], stop_epoch=off[1],
                               n_scoring_epochs=d.scored_window, lights_off_s=d.lights_off_s, lights_on_s=d.lights_on_s,
                               quality_flags=d.quality_flags))
    roster.to_csv(out / "hmc_independent_cohort_v01.csv", index=False)
    mapping = dict(
        cohort="HMC Sleep Staging v1.1 (PhysioNet, CC BY 4.0), records outside C's original 50 (seed 2026113011)",
        eeg="EEG F4-M1", eog="EOG E1-M2 minus EOG E2-M2 (horizontal EOG)",
        sampling="256 Hz in file; same downstream path as C's 2026-11-30 HMC confirmation (confirm.py hmc_night: resample_poly(25,64) to 100 Hz, then the shared extractor with checkpoint 21c8514e…)",
        units="microvolts in file (EDF physical dimension uV), physical range -800..800 uV for all three channels in all 101 records",
        epoch_grid="epoch k = [30k, 30k+30) s from EDF start; stage annotations all on the 30 s grid",
        scoring_mask="half-open [start_epoch, stop_epoch): first full epoch at/after Lights off to last full epoch before Lights on; every epoch in the window is scored (0 unscored); 313 scored epochs outside windows are not scored",
        difference_from_sleep_edf="Sleep-EDF uses Fpz-Cz EEG; HMC has no Fpz-Cz, so F4-M1 is used as in C's earlier HMC confirmation",
        truth="stage labels are NOT included in this handoff; D keeps truth for post-freeze scoring")
    (out / "hmc_lead_mapping_v01.json").write_text(json.dumps(mapping, indent=2) + "\n")
    rec = dict(records=len(roster), scoring_epochs=int(roster.n_scoring_epochs.sum()),
               flagged={k: roster.loc[roster.quality_flags.str.contains(k), "record_id"].tolist()
                        for k in ("extreme_eeg_amplitude", "saturation_gt_1pct", "flat_epochs_ge_10", "no_N3_in_window")},
               files={p.name: sha(p) for p in sorted(out.glob("hmc_*_v01.*"))},
               raw_sha256_list=sha(a.sha), audit_sha256=sha(a.audit))
    (out / "handoff_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
