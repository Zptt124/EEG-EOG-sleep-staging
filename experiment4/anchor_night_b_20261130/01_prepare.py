"""Provisional A-side tables (until A delivers) plus whole-night labels.

PROVISIONAL: implements the text of A's page in the week plan so B can build and
tune the calibration pipeline. Replace with A's locked roster / candidate / mask
tables before locking any configuration.

Outputs (outputs/prep/):
  records.csv        per PSG with features: lights off, window, zones, isolation flags
  candidates.csv     per (record, block): start/stop, legal flag and reason, label stats
  debug_pool.csv     per (roster, record) for records usable as isolated debug nights
  labels.npz         whole-record scorer labels (record -> int8 array), from hypnograms
  label_check.json   agreement with the archived processed NPZ labels
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import (ANCHORS, BLOCK, OUT, PHYS, RAW, ROOT, STEP, WINDOW_EPOCHS,  # noqa: E402
                    epoch_labels, k1_inputs, lights_off_epoch, load_features, read_hypnogram, zones_for)


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def main():
    out = OUT / "prep"
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PHYS)
    _, feat, _ = load_features()
    psg_len = dict(zip(d["psg_record"].tolist(), d["psg_length"].tolist()))
    dev = set(d["subjects"].tolist())
    anchors = pd.read_csv(ANCHORS)
    roster_subj = anchors.groupby("roster").subject_id.apply(lambda s: sorted(set(s))).to_dict()
    anchor_union = set(anchors.subject_id)

    subj = pd.read_excel(RAW / "SC-subjects.xls", engine="xlrd")
    hyp = {p.name[:6]: p for p in RAW.glob("SC4*-Hypnogram.edf")}

    labels, rows, cands, checks = {}, [], [], []
    for rec in sorted(psg_len):
        n = psg_len[rec]
        sid = int(rec[3:5]); night = int(rec[5])
        lo_row = subj[(subj.subject == sid) & (subj.night == night)]
        start_dt, events = read_hypnogram(hyp[rec])
        lab = epoch_labels(events, n)
        labels[rec] = lab
        # cross-check with the archived processed labels (trimmed window, M/? dropped there)
        p = np.load(ROOT / "data" / "processed" / f"{rec}.npz")
        e = p["epoch_index"]
        ok = e < n
        checks.append({"record_id": rec, "n_processed": int(len(e)),
                       "agree": int((lab[e[ok]] == p["labels"][ok]).sum()), "out_of_range": int((~ok).sum())})

        row = {"record_id": rec, "subject_id": rec[:5], "psg_epochs": n, "edf_start": start_dt.strftime("%H:%M:%S"),
               "is_dev_evaluator": rec[:5] in dev, "in_any_anchor": rec[:5] in anchor_union}
        if lo_row.empty or pd.isna(lo_row.LightsOff.iloc[0]):
            row.update(status="excluded", reason="LightsOff missing")
            rows.append(row)
            continue
        first, offset = lights_off_epoch(start_dt, lo_row.LightsOff.iloc[0])
        stop = min(first + WINDOW_EPOCHS, n)
        row.update(lights_off=str(lo_row.LightsOff.iloc[0]), lights_off_offset_s=offset,
                   window_start=first, window_stop=stop, window_epochs=stop - first)
        if stop - first < 3 * 40 + 2 * BLOCK:
            row.update(status="excluded", reason="window too short")
            rows.append(row)
            continue
        zones = zones_for(first, stop)
        for k, (z0, z1) in enumerate(zones):
            row[f"zone{k}_start"], row[f"zone{k}_stop"] = z0, z1
        zone_in = [k1_inputs(z0, z1, n) for z0, z1 in zones]
        zone_feat = all((rec, e) in feat for a, b in zone_in for e in range(a, b))
        row["zone_features_complete"] = zone_feat
        n_legal = 0
        for b, s in enumerate(range(first, stop - BLOCK + 1, STEP)):
            blk_in = k1_inputs(s, s + BLOCK, n)
            reason = ""
            if any(overlaps(blk_in, zi) for zi in zone_in):
                reason = "K1 inputs overlap a scoring zone"
            elif not all((rec, e) in feat for e in range(*blk_in)):
                reason = "missing features"
            lb = lab[s:s + BLOCK]
            n_sc = int((lb >= 0).sum())
            if not reason and n_sc == 0:
                reason = "no scorable labels"
            legal = reason == ""
            n_legal += legal
            cands.append({"record_id": rec, "block_id": b, "start_epoch": s, "stop_epoch": s + BLOCK,
                          "legal": legal, "reason": reason, "n_scorable": n_sc,
                          **{f"n_{st}": int((lb == i).sum()) for i, st in enumerate(("W", "N1", "N2", "N3", "REM"))}})
        row["n_candidates_legal"] = n_legal
        zl = np.concatenate([lab[a:b] for a, b in zones])
        row["zone_scorable"] = int((zl >= 0).sum())
        status, reason = "ok", ""
        if not zone_feat:
            status, reason = "excluded", "scoring-zone features incomplete"
        elif n_legal < 2:
            status, reason = "excluded", "fewer than 2 legal candidates"
        row.update(status=status, reason=reason)
        rows.append(row)

    rec_df = pd.DataFrame(rows)
    rec_df.to_csv(out / "records.csv", index=False)
    pd.DataFrame(cands).to_csv(out / "candidates.csv", index=False)
    np.savez_compressed(out / "labels.npz", **labels)

    ok = rec_df[(rec_df.status == "ok") & ~rec_df.is_dev_evaluator]
    pool = []
    for r, subs in roster_subj.items():
        for x in ok.itertuples():
            if x.subject_id not in subs:
                pool.append({"roster": r, "record_id": x.record_id, "subject_id": x.subject_id,
                             "outside_all_anchors": not x.in_any_anchor})
    pool = pd.DataFrame(pool)
    pool.to_csv(out / "debug_pool.csv", index=False)

    chk = pd.DataFrame(checks)
    summary = {
        "provisional": True,
        "records_with_features": len(rec_df),
        "status_counts": rec_df.status.value_counts().to_dict(),
        "exclusion_reasons": rec_df[rec_df.status != "ok"].reason.value_counts().to_dict(),
        "dev_evaluator_subjects": len(dev),
        "anchor_union_subjects": len(anchor_union),
        "debug_subjects_outside_all_anchors": sorted(ok[~ok.in_any_anchor].subject_id.unique().tolist()),
        "debug_nights_per_roster": pool.groupby("roster").size().describe().round(1).to_dict(),
        "label_check_processed": {"epochs": int(chk.n_processed.sum()), "agree": int(chk.agree.sum()),
                                  "records_all_agree": int((chk.agree == chk.n_processed - chk.out_of_range).sum())},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    chk.to_csv(out / "label_check.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
