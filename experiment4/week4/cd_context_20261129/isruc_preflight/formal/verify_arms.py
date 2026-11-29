"""Reproduce the first locked ISRUC selection unit from the candidate grid and features."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ("coverage", "kcenter", "random")
THIRDS = ("early", "middle", "late")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(expression, message):
    if not expression:
        raise ValueError(message)


def grid_for(metadata):
    blocks = {}
    for r in metadata:
        start, stop = int(r["lights_off_epoch"]), int(r["lights_on_epoch"])
        end = min(stop, int(r["epochs"]), start + 1080)
        for epoch in range(start, end - 59, 60):
            blocks[f"{r['record_id']}_{epoch:04d}"] = (r["record_id"], epoch, (epoch - start) // 360)
    return blocks


def recompute(features, grid, blocks, anchor, quotas):
    pool = np.concatenate([features[record][start:start + 60] for record, start, _ in (grid[key] for key in blocks)])
    mean, std = pool.mean(axis=0), np.maximum(pool.std(axis=0), 1e-6)

    def normalize(signal):
        z = (signal - mean) / std
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    z = normalize(pool)
    # Sorted block keys give the sorted (record, epoch) pool because blocks are disjoint.
    target_rows = np.sort(np.random.default_rng([2026112921, 1]).choice(len(z), min(len(z), 10000), replace=False))
    targets = z[target_rows]
    anchors = np.concatenate([features[rec][start:start + 60] for rec, start, _ in (grid[key] for key in anchor)])
    base = np.max(targets @ normalize(anchors).T, axis=1)
    # Batch products by 12 blocks to keep the temporary matrix bounded.
    similarity = np.empty((len(blocks), len(targets)), dtype=np.float32)
    for offset in range(0, len(blocks), 12):
        stop = min(len(blocks), offset + 12)
        matrix = targets @ z[offset * 60:stop * 60].T
        similarity[offset:stop] = matrix.reshape(len(targets), stop - offset, 60).max(axis=2).T
    part = np.asarray([grid[key][2] for key in blocks])
    random = np.random.default_rng([2026112904, 1, 1])
    output = {"random": [blocks[i] for t in range(3)
                         for i in random.choice(np.flatnonzero(part == t), quotas[t], replace=False)]}
    for method, seed in (("coverage", 2026112922), ("kcenter", 2026112931)):
        generator = np.random.default_rng([seed, 1, 1])
        fallback = np.random.default_rng([2026112905, 1, 1])
        left, selected = np.asarray(quotas).copy(), []
        best = base.copy() if method == "coverage" else 1 - base
        for _ in range(10):
            allowed = np.flatnonzero(left[part] > 0)
            allowed = np.setdiff1d(allowed, selected, assume_unique=True)
            if method == "coverage":
                gains = np.maximum(similarity[allowed], best).mean(axis=1) - best.mean()
                ranks = np.argsort(-gains, kind="stable")[:3]
                pick = int(allowed[ranks[generator.integers(len(ranks))]])
                best = np.maximum(best, similarity[pick])
            else:
                distances = 1 - similarity[allowed]
                farthest = np.argsort(-best, kind="stable")
                eligible = np.any(distances < best, axis=0)
                improve = farthest[eligible[farthest]]
                if improve.size:
                    target = improve[0]
                    possible = np.flatnonzero(distances[:, target] < best[target])
                    top = possible[np.argsort(distances[possible, target], kind="stable")[:3]]
                    pick = int(allowed[top[generator.integers(len(top))]])
                else:
                    pick = int(allowed[fallback.integers(len(allowed))])
                best = np.minimum(best, 1 - similarity[pick])
            left[part[pick]] -= 1
            selected.append(pick)
        output[method] = [blocks[i] for i in selected]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("d-lock", "features", "release", "c-signoff", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    d, f = args.d_lock, args.features
    lock = json.loads((d / "lock.json").read_bytes())
    signed = json.loads(args.c_signoff.read_bytes())
    require(lock["formal_fits"] == lock["scores_computed"] == 0 and lock["labels_read"] is False,
            "D lock records evidence from after fitting or scoring")
    require(sha(d / "round4_inclusion_protocol_D_signoff.json") == signed["d_signoff_sha256"]
            == lock["protocol"]["d_signoff_sha256"], "Inclusion protocol does not match")
    receipts = json.loads((d / "D_replay_9_receipt.json").read_bytes())
    require(receipts["passed"], "Cross-machine extraction did not pass")
    require(lock["seeds"] == dict(anchors=2026112903, v_targets=2026112921, v_top3=2026112922,
                                  kcenter_top3=2026112931, kcenter_fallback=2026112905, random=2026112904),
            "Unexpected random seed assignments")
    inputs = {name: d / name for name in ("rosters.csv", "anchor_blocks.csv")}
    inputs.update({name: f / name for name in ("feature_manifest.csv", "feature_index.csv")})
    inputs["isruc_I_metadata.csv"] = args.release / "isruc_I_metadata.csv"
    for name, expected in (lock["outputs"] | lock["code_sha256"]).items():
        require(sha(d / name) == expected, f"D lock digest mismatch: {name}")
    for name, expected in lock["inputs"].items():
        require(sha(inputs[name]) == expected, f"Input digest mismatch: {name}")
    require(lock["inputs"]["rosters.csv"] == signed["main_analysis"]["rosters"]["rosters_sha256"] and
            lock["inputs"]["anchor_blocks.csv"] == signed["main_analysis"]["rosters"]["anchor_blocks_sha256"],
            "Roster or anchor lock differs from the C inclusion signoff")
    metadata = [r for r in rows(f / "feature_manifest.csv") if r["role"] == "candidate"]
    require(sorted(int(r["subject_id"]) for r in metadata) == signed["main_analysis"]["candidate_pool_ids"],
            "Candidate role differs from signed participants")
    grid = grid_for(metadata)
    anchors = defaultdict(list)
    for r in rows(d / "anchor_blocks.csv"):
        anchors[int(r["roster_no"])].append(f"{r['record_id']}_{int(r['start_epoch']):04d}")
    quota = {int(r["roster_no"]): [int(r[f"q_{s}"]) for s in THIRDS] for r in rows(d / "rosters.csv")}
    selected = defaultdict(list)
    for r in rows(d / "arm_blocks.csv"):
        key = r["block_id"]
        record, start, third = grid[key]
        require((r["record_id"], int(r["first_epoch"]), int(r["night_third"]) - 1) == (record, start, third)
                and int(r["last_epoch"]) == start + 59
                and record == f"ISRUC_I_{int(r['subject_id']):03d}", f"Arm block off grid: {key}")
        selected[int(r["roster"]), int(r["draw"]), r["strategy"]].append(key)
    require(set(selected) == {(r, i, s) for r in range(1, 27) for i in range(1, 11) for s in ARMS},
            "Missing or unexpected lock unit")
    for (roster, _, _), chosen in selected.items():
        counts = Counter(grid[key][2] for key in chosen)
        require(len(chosen) == len(set(chosen)) == 10 and not set(chosen).intersection(anchors[roster])
                and [counts[t] for t in range(3)] == quota[roster], "Invalid unit in D lock")
    features = {}
    for r in metadata:
        record = r["record_id"]
        path = f / "night_features" / f"{record}.npy"
        require(sha(path) == r["features_sha256"], f"Feature digest mismatch: {record}")
        features[record] = np.load(path, allow_pickle=False)
    pool = sorted(grid.keys() - set(anchors[1]))
    independently = recompute(features, grid, pool, anchors[1], quota[1])
    expected = {r["strategy"]: r["blocks"].split() for r in rows(d / "first_units.csv")}
    for arm in ARMS:
        require(sorted(independently[arm]) == expected[arm] == sorted(selected[1, 1, arm]),
                f"Selection differs for {arm}: {independently[arm]} vs {expected[arm]}")
        if arm != "random":
            trace = rows(d / ("v_trace.csv" if arm == "coverage" else "kcenter_trace.csv"))
            ordered = [r["block_id"] for r in trace if int(r["roster"]) == int(r["draw"]) == 1]
            require(independently[arm] == ordered, f"Step-by-step selection differs for {arm}")
    report = dict(passed=True, roster=1, draw=1, blocks_checked=30, lock_units_validated=len(selected),
                  candidate_blocks=len(pool), target_epochs=10000, kcenter_fallbacks=lock["kcenter_fallback_steps"],
                  d_lock_commit="197e83910dad3b21b6f4566a69fcb2ca8ae22797", d_lock_sha256=sha(d / "lock.json"),
                  arm_blocks_sha256=sha(d / "arm_blocks.csv"), c_inclusion_sha256=sha(args.c_signoff),
                  numpy=np.__version__, ordered_blocks=independently, labels_loaded=False, scores_computed=0)
    args.out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report))


if __name__ == "__main__":
    main()
