"""Build B's calibration inputs from A's locked delivery (feat/a-w4-anchor, 1107d6b).

Uses A's files as the source of truth:
  roster_isolation.csv  -> debug people available per roster (per-roster isolation)
  night_masks.csv       -> debug-night windows and the three reserve zones
  people.csv            -> debug role check
A's candidate table covers roster candidate nights only, so blocks on the debug
nights are generated with A's own geometry functions imported from
scripts/52_a_w4_anchor_plan.py (60 epochs, step 10, block_id = (start-first)//10+1,
K1 inputs within feature-contiguous runs of D's w6 cache index and inside the
window, excluded if they intersect the reserve centres' K1 inputs). The statuses
are cross-checked against A's candidate rows where a debug record also appears
as another roster's candidate night.

Full-label reference set: window centres whose A-rule K1 inputs avoid the
reserve K1 inputs (same rule as blocks).

Writes outputs/prep_A/{records.csv, candidates.csv, debug_pool.csv, full_centres.csv,
crosscheck.json} in the format 04_calibrate.py reads; labels come from outputs/prep/labels.npz.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import OUT, RAW, ROOT, W6, epoch_labels, file_sha256, read_hypnogram  # noqa: E402


def load_a_module(path):
    spec = importlib.util.spec_from_file_location("a_plan", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def k1_physical(centres, n_epochs):
    """Input epochs C's K1 model reads for these centres: c-1, c, c+1 clamped to [0, n_epochs)."""
    return {min(max(e, 0), n_epochs - 1) for c in centres for e in (c - 1, c, c + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", type=Path, required=True, help="A's experimentA/w4_anchor_20261130 files")
    ap.add_argument("--a-script", type=Path, required=True, help="A's scripts/52_a_w4_anchor_plan.py")
    ap.add_argument("--k1", choices=["a_runs", "physical"], default="physical",
                    help="legality rule: physical = what C's model reads (centre +-1 physical epoch, clamped to "
                         "the recording only; gaps and window edges do not break the window); a_runs = A's "
                         "feature-contiguous-run rule in 1107d6b")
    args = ap.parse_args()
    a = load_a_module(args.a_script)
    out = OUT / ("prep_A" if args.k1 == "a_runs" else "prep_A_phys")
    out.mkdir(parents=True, exist_ok=True)

    nm = pd.read_csv(args.a_dir / "night_masks.csv")
    iso = pd.read_csv(args.a_dir / "roster_isolation.csv")
    cb = pd.read_csv(args.a_dir / "candidate_blocks.csv")
    idx = pd.read_csv(W6 / "index.csv", usecols=["record_id", "epoch_index"])
    cache = idx.groupby("record_id").epoch_index.apply(list).to_dict()

    dbg = nm[nm.night_source == "debug"]
    # labels: provisional set + any debug record outside physical_context (e.g. SC4411),
    # whose length comes from its PSG EDF header (fetched with an HTTP Range request).
    all_labels = dict(np.load(OUT / "prep" / "labels.npz"))
    added = {}
    for rec in sorted(set(dbg.record_id) - set(all_labels)):
        hdr = next(RAW.glob(f"{rec}*-PSG_header.bin")).read_bytes()
        n = int(int(hdr[236:244]) * float(hdr[244:252]) // 30)
        _, events = read_hypnogram(next(RAW.glob(f"{rec}*-Hypnogram.edf")))
        all_labels[rec] = epoch_labels(events, n)
        p = np.load(ROOT / "data" / "processed" / f"{rec}.npz")
        added[rec] = {"psg_epochs": n, "processed_agree": int((all_labels[rec][p["epoch_index"]] == p["labels"]).sum()),
                      "processed_epochs": int(len(p["epoch_index"]))}
    rec_rows, cand_rows, full_rows, xc = [], [], [], {"compared": 0, "status_mismatch": 0, "zone_mismatch": 0}
    for r in dbg.itertuples():
        first, end = int(r.window_first), int(r.window_end)
        zones = [tuple(int(v) for v in z.split("-")) for z in r.reserve_zones.split(";")]
        _, z_a = a.thirds_and_zones(first, end)
        xc["zone_mismatch"] += int([tuple(z) for z in z_a] != zones)
        runs = a.contiguous_runs(cache.get(r.record_id, []))
        reserve = [e for z0, z1 in zones for e in range(z0, z1)]
        n_rec = len(all_labels[r.record_id])
        if args.k1 == "a_runs":
            k1 = lambda cs: a.k1_input(cs, runs, (first, end))          # noqa: E731
        else:
            k1 = lambda cs: k1_physical(cs, n_rec)                     # noqa: E731
        reserve_k1 = k1(reserve)
        row = {"record_id": r.record_id, "subject_id": r.subject_id, "window_start": first, "window_stop": end,
               "status": "ok", "a_flags": r.flags}
        for k, (z0, z1) in enumerate(zones):
            row[f"zone{k}_start"], row[f"zone{k}_stop"] = z0, z1
        rec_rows.append(row)
        for start in range(first, end - a.BLOCK + 1, a.STEP):
            centres = range(start, start + a.BLOCK)
            legal = not (k1(centres) & reserve_k1)
            cand_rows.append({"record_id": r.record_id, "block_id": (start - first) // a.STEP + 1,
                              "start_epoch": start, "stop_epoch": start + a.BLOCK, "legal": legal,
                              "reason": "" if legal else "excluded_k1_reserve"})
        zone_set = set(reserve)
        for c in range(first, end):
            if c not in zone_set and not (k1([c]) & reserve_k1):
                full_rows.append({"record_id": r.record_id, "epoch_index": c})

    cand = pd.DataFrame(cand_rows)
    # cross-check against A's candidate rows for the same records (anchor-overlap rows are roster-specific)
    a_rows = cb[cb.record_id.isin(cand.record_id) & (cb.status != "excluded_anchor_overlap")]
    m = a_rows.merge(cand, on=["record_id", "block_id"], how="left")
    xc["compared"] = len(m)
    xc["status_mismatch"] = int(((m.status == "valid") != m.legal).sum())
    xc["start_mismatch"] = int((m.first_epoch != m.start_epoch).sum())
    xc["k1_rule"] = args.k1
    # Across A's whole candidate table: A-valid blocks whose physical K1 inputs meet the reserve
    # K1 inputs (zones are interior, so record-end clamping never matters here).
    zmap = {(x.roster_id if pd.notna(x.roster_id) else None, x.record_id): x.reserve_zones for x in nm.itertuples()}
    zrec = {rec: z for (_, rec), z in zmap.items()}
    newly = []
    for x in cb[cb.status == "valid"].itertuples():
        zs = [tuple(int(v) for v in z.split("-")) for z in zrec[x.record_id].split(";")]
        rk = {e for z0, z1 in zs for c in range(z0, z1) for e in (c - 1, c, c + 1)}
        bk = {e for c in range(x.first_epoch, x.last_epoch + 1) for e in (c - 1, c, c + 1)}
        if bk & rk:
            newly.append({"roster_id": x.roster_id, "record_id": x.record_id, "block_id": x.block_id})
    pd.DataFrame(newly).to_csv(out / "a_valid_excluded_by_physical_k1.csv", index=False)
    xc["a_valid_blocks_excluded_by_physical_k1"] = len(newly)

    pool = []
    for x in iso.itertuples():
        people = json.loads(x.debug_available.replace("'", '"'))
        for rec in dbg[dbg.subject_id.isin(people)].record_id:
            pool.append({"roster": int(x.roster), "record_id": rec, "subject_id": rec[:5]})
    pd.DataFrame(rec_rows).to_csv(out / "records.csv", index=False)
    cand.to_csv(out / "candidates.csv", index=False)
    pd.DataFrame(pool).to_csv(out / "debug_pool.csv", index=False)
    pd.DataFrame(full_rows).to_csv(out / "full_centres.csv", index=False)
    np.savez_compressed(out / "labels.npz", **all_labels)
    xc["labels_added"] = added
    xc.update(a_inputs={f: file_sha256(args.a_dir / f) for f in
                        ("night_masks.csv", "roster_isolation.csv", "candidate_blocks.csv", "people.csv")},
              a_script_sha256=file_sha256(args.a_script),
              debug_nights=len(rec_rows), blocks=len(cand), legal_blocks=int(cand.legal.sum()),
              debug_nights_per_roster=pd.DataFrame(pool).groupby("roster").size().describe().to_dict())
    (out / "crosscheck.json").write_text(json.dumps(xc, indent=2))
    print(json.dumps(xc, indent=2))


if __name__ == "__main__":
    main()
