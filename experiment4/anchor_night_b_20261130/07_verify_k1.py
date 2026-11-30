"""Per-centre K1 check on a debug night with feature gaps (physical-neighbour rule).

For the debug night with the most cache gaps inside its window, list for every
retained (legal) candidate each centre's actual K1 input indices (c-1, c, c+1
clamped to the recording, as C's model reads them) and assert that none of them
is a K1 input of a reserve-zone centre. Also list blocks that the physical rule
excludes but A's feature-run rule (1107d6b) kept, with the intersecting epochs.

Writes results/logs/k1_check_<record>.csv and results/logs/k1_check_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import HERE, OUT, W6  # noqa: E402


def inputs(c, n):
    return [min(max(e, 0), n - 1) for e in (c - 1, c, c + 1)]


def main():
    phys, arun = OUT / "prep_A_phys", OUT / "prep_A"
    rec = pd.read_csv(phys / "records.csv")
    cp = pd.read_csv(phys / "candidates.csv")
    ca = pd.read_csv(arun / "candidates.csv")
    lab = np.load(phys / "labels.npz")
    idx = pd.read_csv(W6 / "index.csv", usecols=["record_id", "epoch_index"])
    gaps = {}
    for r in rec.itertuples():
        have = set(idx.epoch_index[idx.record_id == r.record_id])
        gaps[r.record_id] = sum(1 for e in range(r.window_start, r.window_stop) if e not in have)
    night = max(gaps, key=gaps.get)
    r = rec.set_index("record_id").loc[night]
    n = len(lab[night])
    zones = [(int(r[f"zone{k}_start"]), int(r[f"zone{k}_stop"])) for k in range(3)]
    zone_in = {e for z0, z1 in zones for c in range(z0, z1) for e in inputs(c, n)}
    rows, violations = [], 0
    for b in cp[(cp.record_id == night) & cp.legal].itertuples():
        for c in range(b.start_epoch, b.stop_epoch):
            inp = inputs(c, n)
            hit = sorted(set(inp) & zone_in)
            violations += bool(hit)
            rows.append({"record_id": night, "block_id": b.block_id, "centre": c,
                         "k1_inputs": ";".join(map(str, inp)), "intersects_reserve_k1": ";".join(map(str, hit))})
    out = HERE / "results" / "logs"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"k1_check_{night}.csv", index=False)

    m = ca.merge(cp, on=["record_id", "block_id"], suffixes=("_a", "_phys"))
    diff = m[m.legal_a & ~m.legal_phys]
    newly = []
    for d in diff.itertuples():
        rr = rec.set_index("record_id").loc[d.record_id]
        nn = len(lab[d.record_id])
        zs = [(int(rr[f"zone{k}_start"]), int(rr[f"zone{k}_stop"])) for k in range(3)]
        zi = {e for z0, z1 in zs for c in range(z0, z1) for e in inputs(c, nn)}
        bi = {e for c in range(d.start_epoch_phys, d.stop_epoch_phys) for e in inputs(c, nn)}
        newly.append({"record_id": d.record_id, "block_id": int(d.block_id), "start": int(d.start_epoch_phys),
                      "stop": int(d.stop_epoch_phys), "shared_inputs": sorted(bi & zi)})
    summary = {"night": night, "cache_gap_epochs_in_window": gaps[night], "gaps_per_debug_night": gaps,
               "legal_blocks_checked": int(cp[(cp.record_id == night) & cp.legal].shape[0]),
               "centres_checked": len(rows), "violations": violations,
               "debug_blocks_legal_a_runs": int(ca.legal.sum()), "debug_blocks_legal_physical": int(cp.legal.sum()),
               "newly_excluded_on_debug_nights": newly}
    (out / "k1_check_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "newly_excluded_on_debug_nights"}, indent=2))
    for x in newly[:6]:
        print(x)


if __name__ == "__main__":
    main()
