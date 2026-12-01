"""Round two, B step 1: new-subject nights, QC masks, candidate pool and dev rosters.

Common physical basis for candidates and QC (week plan p.4):
  * nominal window  = first full epoch at/after lights off, at most 9 h, cut at record end
  * available centre = window centre whose physical K1 inputs (c-1, c, c+1, clamped to the
    recording) all have a frozen W4 feature row (union of C physical_context and D w6 cache;
    on common keys they are bitwise identical)
  * QC zones        = three 40-epoch zones at the midpoints of the nominal-window thirds
    (same geometry as A v03); QC scoring centres = zone centres that are available AND have a
    scorable truth label (truth only enters the intersection, never legality)
  * candidate       = 60-epoch block on the 10-epoch grid inside the nominal window; legal iff
    all 60 centres are available (signal), it lies in the window (time) and its K1 inputs do
    not meet the K1 inputs of any nominal QC-zone centre (index). No label is read.

Population: subjects with feature rows, minus the 16 Sleep-EDF dev evaluators (A v03) and the
16 sealed test subjects (no features exist for them). A night is eligible if all 120 nominal
QC centres are available and it has >= 2 legal candidates (signal / time / index only).
One night per subject is drawn uniformly from its eligible nights (fixed across rosters).

Rosters: the 26 round-one rosters (same ids and base models). Each takes 8 new subjects
disjoint from its 5 base subjects; draws are balanced so subjects are used about equally
often: rosters are visited in id order, and each picks the 8 least-used allowed subjects,
ties broken by a seeded random key.

Also recomputes the round-one evaluator windows (A v03, 32 nights) under the same rule and
discloses nominal vs actual coverage per zone.

Writes outputs/prep/ and results/ (new_subject_nights.csv, rosters.csv, candidates.csv,
qc_masks.csv, qc_zone_coverage.csv, evaluator_window_recheck.csv, prep_summary.json).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import (BLOCK, DEV16, INPUTS, OUT, RAW, RESULTS, ROOT, SEED, STEP, WINDOW_EPOCHS, N_NEW,  # noqa: E402
                       epoch_labels, file_sha256, gap_to_zones, k1_physical, k1_set, lights_off_epoch,
                       load_features, psg_length, read_hypnogram, rng_for, zones_for)

PHYS = ROOT / "cache" / "cd_context_preflight" / "physical_context.npz"


def runs(idx):
    if len(idx) == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1) + 1
    return [(int(r[0]), int(r[-1]) + 1) for r in np.split(idx, cut)]


def night_geometry(rec, n, lab, avail_fn, lights_off_hms, edf_start):
    lo, _ = lights_off_epoch(edf_start, lights_off_hms)
    ws, we = lo, min(lo + WINDOW_EPOCHS, n)
    zones = zones_for(ws, we)
    avail = np.array([avail_fn(c) for c in range(ws, we)], bool)
    zone_c = [c for z0, z1 in zones for c in range(z0, z1)]
    zk1 = k1_set(zone_c, n)
    cands = []
    for s in range(ws, we - BLOCK + 1, STEP):
        sig = bool(avail[s - ws: s - ws + BLOCK].all())
        idx_ok = not (k1_set(range(s, s + BLOCK), n) & zk1)
        reason = "" if (sig and idx_ok) else ";".join(
            r for r, bad in (("excluded_feature_gap", not sig), ("excluded_k1_qc", not idx_ok)) if bad)
        cands.append({"record_id": rec, "block_id": (s - ws) // STEP + 1, "start_epoch": s,
                      "stop_epoch": s + BLOCK, "legal": sig and idx_ok, "reason": reason,
                      "gap_to_qc_epochs": gap_to_zones(s, s + BLOCK, zones),
                      "n_available_centres": int(avail[s - ws: s - ws + BLOCK].sum())})
    zrows = []
    for k, (z0, z1) in enumerate(zones):
        cs = np.arange(z0, z1)
        a = avail[cs - ws]
        sc = lab[cs] >= 0
        zrows.append({"record_id": rec, "zone": ("early", "middle", "late")[k], "zone_start": z0, "zone_stop": z1,
                      "nominal": len(cs), "available": int(a.sum()), "scorable_truth": int(sc.sum()),
                      "actual": int((a & sc).sum()), "feature_missing": int((~a).sum()),
                      "unscorable_truth": int((a & ~sc).sum())})
    ar = runs(np.flatnonzero(avail) + ws)
    return {"window_start": ws, "window_stop": we, "window_epochs": we - ws, "zones": zones,
            "available_centres": int(avail.sum()), "available_first": ar[0][0] if ar else -1,
            "available_stop": ar[-1][1] if ar else -1, "available_runs": len(ar),
            "unscorable_in_window": int((lab[ws:we] < 0).sum())}, cands, zrows


def zone_reason(z):
    if z["actual"] == z["nominal"]:
        return ""
    if z["actual"] == 0:
        return "whole zone missing: " + ("no feature rows" if z["available"] == 0 else "no scorable truth")
    parts = []
    if z["feature_missing"]:
        parts.append(f"{z['feature_missing']} without feature rows")
    if z["unscorable_truth"]:
        parts.append(f"{z['unscorable_truth']} unscorable truth")
    return "; ".join(parts)


def main():
    out = OUT / "prep"
    out.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    x_all, pos, _ = load_features()
    del x_all
    feat_keys = set(pos)
    d = np.load(PHYS)
    phys_len = dict(zip(d["psg_record"].tolist(), d["psg_length"].tolist()))
    split = pd.read_csv(ROOT / "manifests" / "split_subjects.csv")
    sealed = set(split.subject_id[split.split == "test"])
    subj_xls = pd.read_excel(RAW / "SC-subjects.xls", engine="xlrd")
    hyp = {p.name[:6]: p for p in RAW.glob("SC4*-Hypnogram.edf")}
    anchors = pd.read_csv(INPUTS / "anchor_blocks.csv")
    base_people = anchors.groupby("roster").subject_id.apply(lambda s: sorted(set(s))).to_dict()

    feat_recs = sorted({r for r, _ in feat_keys})
    labels, nights, cand_rows, zone_rows = {}, [], [], []
    for rec in feat_recs:
        sid = rec[:5]
        if sid in DEV16 or sid in sealed:
            continue
        n = psg_length(rec, phys_len)
        start_dt, events = read_hypnogram(hyp[rec])
        lab = epoch_labels(events, n)
        labels[rec] = lab
        row = subj_xls[(subj_xls.subject == int(rec[3:5])) & (subj_xls.night == int(rec[5]))]
        if row.empty or pd.isna(row.LightsOff.iloc[0]):
            nights.append({"record_id": rec, "subject_id": sid, "eligible": False, "reason": "no_lights_off"})
            continue
        avail_fn = lambda c, rec=rec, n=n: all((rec, e) in feat_keys for e in k1_physical(c, n))  # noqa: E731
        g, cands, zr = night_geometry(rec, n, lab, avail_fn, row.LightsOff.iloc[0], start_dt)
        n_legal = sum(c["legal"] for c in cands)
        qc_complete = all(z["available"] == z["nominal"] for z in zr)
        reason = ";".join(r for r, bad in (("qc_zone_feature_gap", not qc_complete),
                                           ("fewer_than_2_legal_candidates", n_legal < 2)) if bad)
        nights.append({"record_id": rec, "subject_id": sid, "psg_epochs": n,
                       "lights_off": str(row.LightsOff.iloc[0]), "edf_start": start_dt.strftime("%H:%M:%S"),
                       **{k: v for k, v in g.items() if k != "zones"},
                       **{f"zone{k}": f"{a}-{b}" for k, (a, b) in enumerate(g["zones"])},
                       "n_candidates": len(cands), "n_legal": n_legal,
                       "n_legal_gap_ge_30min": sum(c["legal"] and c["gap_to_qc_epochs"] >= 60 for c in cands),
                       "qc_actual": sum(z["actual"] for z in zr),
                       "eligible": not reason, "reason": reason})
        cand_rows += cands
        zone_rows += [{**z, "missing_reason": zone_reason(z)} for z in zr]
    nights = pd.DataFrame(nights)
    cand = pd.DataFrame(cand_rows)
    zones = pd.DataFrame(zone_rows)

    # --- one night per subject (uniform among eligible nights, signal/time/index only)
    chosen = []
    for sid, g in nights[nights.eligible].groupby("subject_id"):
        recs = sorted(g.record_id)
        pick = recs[int(rng_for(1, int(sid[2:])).integers(len(recs)))]
        chosen.append({"subject_id": sid, "record_id": pick, "n_eligible_nights": len(recs)})
    chosen = pd.DataFrame(chosen)
    no_night = sorted(set(nights.subject_id) - set(chosen.subject_id))

    # --- balanced roster draw
    pool = chosen.subject_id.tolist()
    use = {s: 0 for s in pool}
    roster_rows = []
    for roster in sorted(base_people):
        allowed = [s for s in pool if s not in base_people[roster]]
        key = rng_for(2, roster).random(len(allowed))
        order = sorted(range(len(allowed)), key=lambda i: (use[allowed[i]], key[i]))
        picked = sorted(allowed[i] for i in order[:N_NEW])
        for s in picked:
            use[s] += 1
            roster_rows.append({"roster": roster, "subject_id": s,
                                "record_id": chosen.set_index("subject_id").record_id[s]})
    rosters = pd.DataFrame(roster_rows)
    assert all(not set(g.subject_id) & set(base_people[r]) for r, g in rosters.groupby("roster"))
    assert rosters.groupby("roster").size().eq(N_NEW).all()

    sel_recs = set(rosters.record_id)
    qc = zones[zones.record_id.isin(sel_recs)]
    cand_sel = cand[cand.record_id.isin(sel_recs)].copy()

    # --- evaluator windows from round one, recomputed under the same rule (A v03 geometry)
    nm = pd.read_csv(INPUTS / "A_v03_night_masks.csv")
    ev = nm[nm.night_source == "evaluator"]
    w6_keys = set(zip(*[pd.read_csv(ROOT / "cache/w6_d_shared/W6_D_main30k_l10_12_v01/index.csv",
                                    usecols=["record_id", "epoch_index"])[c] for c in ("record_id", "epoch_index")]))
    ev_rows = []
    for r in ev.itertuples():
        rec = r.record_id
        n = psg_length(rec, phys_len)
        start_dt, events = read_hypnogram(hyp[rec])
        lab = epoch_labels(events, n)
        zs = [tuple(int(v) for v in z.split("-")) for z in r.reserve_zones.split(";")]
        mine = zones_for(int(r.window_first), int(r.window_end))
        for k, (z0, z1) in enumerate(zs):
            cs = range(z0, z1)
            w6c = sum(1 for c in cs if (rec, c) in w6_keys and lab[c] >= 0)
            un = sum(1 for c in cs if all((rec, e) in feat_keys for e in k1_physical(c, n)) and lab[c] >= 0)
            ev_rows.append({"record_id": rec, "subject_id": r.subject_id, "zone": ("early", "middle", "late")[k],
                            "zone_start": z0, "zone_stop": z1, "geometry_matches_b": mine[k] == (z0, z1),
                            "nominal": z1 - z0, "w6_centre_rule_scorable": w6c,
                            "union_physical_k1_scorable": un, "scorable_truth": sum(lab[c] >= 0 for c in cs)})
    evd = pd.DataFrame(ev_rows)

    # --- write
    np.savez_compressed(out / "labels.npz", **{r: labels[r] for r in sorted(labels)})
    nights.to_csv(out / "all_nights.csv", index=False)
    cand.to_csv(out / "all_candidates.csv", index=False)
    zones.to_csv(out / "all_qc_zones.csv", index=False)
    chosen.merge(nights, on=["subject_id", "record_id"]).to_csv(RESULTS / "new_subject_nights.csv", index=False)
    rosters.to_csv(RESULTS / "rosters.csv", index=False)
    cand_sel.to_csv(RESULTS / "candidates.csv", index=False)
    qc.to_csv(RESULTS / "qc_zone_coverage.csv", index=False)
    evd.to_csv(RESULTS / "evaluator_window_recheck.csv", index=False)
    # per-epoch QC masks for the selected nights: one row per QC scoring centre
    mask_rows = []
    for z in qc.itertuples():
        lab = labels[z.record_id]
        n = len(lab)
        for c in range(z.zone_start, z.zone_stop):
            ok = all((z.record_id, e) in feat_keys for e in k1_physical(c, n))
            mask_rows.append({"record_id": z.record_id, "zone": z.zone, "epoch_index": c,
                              "available": ok, "truth_scorable": bool(lab[c] >= 0),
                              "qc_scoring": bool(ok and lab[c] >= 0)})
    pd.DataFrame(mask_rows).to_csv(RESULTS / "qc_masks.csv", index=False)

    usage = rosters.subject_id.value_counts()
    ev_late_missing = evd[(evd.zone == "late") & (evd.w6_centre_rule_scorable == 0)]
    summary = {
        "seed": SEED, "population": {
            "subjects_with_features": len({r[:5] for r in feat_recs}),
            "excluded_dev16": sorted(DEV16), "excluded_sealed_test": sorted(sealed),
            "candidate_subjects": int(nights.subject_id.nunique()),
            "candidate_nights": len(nights), "eligible_nights": int(nights.eligible.sum()),
            "ineligible_nights": nights.loc[~nights.eligible, ["record_id", "reason"]].to_dict("records"),
            "subjects_without_eligible_night": no_night,
            "subjects_in_pool": len(pool)},
        "rosters": {"n": int(rosters.roster.nunique()), "per_roster": N_NEW,
                    "subject_usage_min_max": [int(usage.min()), int(usage.max())],
                    "subjects_used": int(usage.size), "usage_counts": usage.value_counts().sort_index().to_dict()},
        "selected_nights": {
            "n": len(sel_recs), "legal_candidates_per_night": cand_sel[cand_sel.legal].groupby("record_id").size()
            .describe().round(1).to_dict(),
            "legal_candidates": int(cand_sel.legal.sum()), "candidates": len(cand_sel),
            "legal_gap_ge_30min": int((cand_sel.legal & (cand_sel.gap_to_qc_epochs >= 60)).sum()),
            "qc_nominal": int(qc.nominal.sum()), "qc_actual": int(qc.actual.sum()),
            "qc_unscorable_truth": int(qc.unscorable_truth.sum()),
            "zones_with_missing_centres": int((qc.actual < qc.nominal).sum()),
            "whole_zone_missing": int((qc.actual == 0).sum())},
        "evaluator_recheck": {
            "nights": int(evd.record_id.nunique()), "geometry_matches_b": bool(evd.geometry_matches_b.all()),
            "nominal": int(evd.nominal.sum()), "w6_centre_rule_scorable": int(evd.w6_centre_rule_scorable.sum()),
            "union_physical_k1_scorable": int(evd.union_physical_k1_scorable.sum()),
            "nights_missing_whole_late_zone_w6_rule": sorted(ev_late_missing.record_id),
            "nights_missing_whole_late_zone_union_rule": sorted(
                evd[(evd.zone == "late") & (evd.union_physical_k1_scorable == 0)].record_id)},
        "inputs": {"A_v03_night_masks_sha256": file_sha256(INPUTS / "A_v03_night_masks.csv"),
                   "anchor_blocks_sha256": file_sha256(INPUTS / "anchor_blocks.csv")},
    }
    (RESULTS / "prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=int))
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=int))


if __name__ == "__main__":
    main()
