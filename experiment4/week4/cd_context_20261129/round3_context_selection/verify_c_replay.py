"""Independently replay both round-3 selectors for roster 1, draw 1."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import platform

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def block_keys(record, first):
    return [(record, epoch) for epoch in range(first, first + 60)]


def feature_rows(workspace, needed):
    shared = workspace / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
    output = workspace / "output"
    context = output / "context_readout_20261129"
    round2 = output / "sleep_edf_selection_supplement_20261129"
    shared_info = json.loads((shared / "features_info.json").read_text())
    paths = [shared / x for x in ("index.csv", "eeg_std.npy", "eog_std.npy")]
    checks = [shared_info["index_sha256"],
              *(shared_info["files"][x]["sha256"] for x in ("eeg_std", "eog_std"))]
    hashes = {}
    for path, expected in zip(paths, checks, strict=True):
        hashes[path.name] = sha(path)
        if hashes[path.name] != expected:
            raise ValueError(f"Shared cache hash mismatch: {path.name}")
    arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths[1:]]
    features = {}
    for i, row in enumerate(rows(paths[0])):
        key = row["record_id"], int(row["epoch_index"])
        if key in needed:
            features[key] = np.concatenate([array[i] for array in arrays])
    # Historical selection cache has priority among supplemental sources.
    sources = [
        (round2 / "cd_context_D_supplement_v01.npz", "feature_epoch"),
        (context / "github_watch/cd_context_D_k1_input.npz", "feature_epoch"),
        (context / "physical_context.npz", "feature_epoch"),
    ]
    sources.extend((p, "epoch") for p in sorted((context / "supplements").glob("SC*.npz")))
    sources.extend((p, "missing_epoch") for p in sorted(
        (output / "budget_screening_cd_20261128/new_supplement").glob("SC*.npz")))
    sources.extend((p, "feature_epoch") for p in sorted(
        (output / "cd_round3_context_selection/supplements").glob("*.npz")))
    for path, epoch_field in sources:
        if needed <= features.keys():
            break
        if epoch_field != "feature_epoch" and not any(key[0] == path.stem[:6]
                                                     for key in needed - features.keys()):
            continue
        with np.load(path, allow_pickle=False) as data:
            epochs = data[epoch_field]
            records = data["feature_record"] if epoch_field == "feature_epoch" else [path.stem[:6]] * len(epochs)
            take = [(i, (record, int(epoch))) for i, (record, epoch) in
                    enumerate(zip(records, epochs, strict=True))
                    if (record, int(epoch)) in needed and (record, int(epoch)) not in features]
            if take:
                hashes[path.relative_to(workspace).as_posix()] = sha(path)
                matrix = data["x"]
                features.update((key, matrix[i]) for i, key in take)
    return features, hashes


def nearest(targets, representatives):
    # Each matrix represents a separate position in the physical triplet.
    similarities = 0.25 * (targets[0] @ representatives[0].T)
    similarities += 0.5 * (targets[1] @ representatives[1].T)
    similarities += 0.25 * (targets[2] @ representatives[2].T)
    return similarities.max(axis=1)


def replay(strategy, base, scores, targets, blocks, quota, seed):
    rng = np.random.default_rng([seed, 1, 1])
    current = base.copy() if strategy == "coverage" else 1.0 - base
    values = scores if strategy == "coverage" else 1.0 - scores
    remaining = quota.copy()
    selected = set()
    trace = []
    for _ in range(10):
        legal = [i for i, (name, third, _) in enumerate(blocks)
                 if name not in selected and remaining[third] > 0]
        target = None
        skipped = 0
        if strategy == "coverage":
            gain = np.maximum(values[legal], current).mean(axis=1) - current.mean()
            ranked = sorted(zip(legal, gain, strict=True),
                            key=lambda pair: (-pair[1], blocks[pair[0]][0]))
            top = [i for i, _ in ranked[:3]]
        else:
            order = np.lexsort((np.arange(len(targets)), -current))
            improves = (values[legal] < current).any(axis=0)
            hits = np.flatnonzero(improves[order])
            skipped = int(hits[0]) if hits.size else len(order)
            top = legal
            if hits.size:
                target = order[skipped]
                top = sorted((i for i in legal if values[i, target] < current[target]),
                             key=lambda i: (values[i, target], blocks[i][0]))[:3]
        choice = top[int(rng.integers(len(top)))]
        name, third, _ = blocks[choice]
        selected.add(name)
        remaining[third] -= 1
        current = (np.maximum if strategy == "coverage" else np.minimum)(current, values[choice])
        trace.append(dict(block_id=name, night_third=third, top_blocks=[blocks[i][0] for i in top],
                          target=None if target is None else list(targets[target]),
                          skipped_targets=skipped, mean_after=float(current.mean())))
    if len(selected) != 10 or any(remaining.values()):
        raise ValueError(f"{strategy}: budget or quota mismatch")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    context = workspace / "experiment3/context_readout_20261129"
    candidates = Path(__file__).resolve().parents[1] / "round2_baselines/frozen_candidates.csv"
    anchors = context / "anchor_blocks.csv"
    quotas = context / "mixed_quotas.csv"
    metadata = context / "recording_metadata.csv"
    lengths = {r["record_id"]: int(float(r["duration_sec"]) // 30) for r in rows(metadata)}
    quota = {int(r["night_third"]): int(r["quota"]) for r in rows(quotas) if r["roster"] == "1"}
    anchor_keys = [key for row in rows(anchors) if row["roster"] == "1"
                   for key in block_keys(row["record_id"], int(row["first_epoch"]))]
    blocks = sorted((r["block_id"], int(r["night_third"]),
                     block_keys(r["record_id"], int(r["first_epoch"])))
                    for r in rows(candidates) if r["roster"] == "1")
    pool = sorted({key for _, _, keys in blocks for key in keys})
    if len(set(anchor_keys)) != 1200 or set(pool).intersection(anchor_keys):
        raise ValueError("Round-2 anchor count or overlap mismatch")
    if sum(quota.values()) != 10 or Counter(third for _, third, _ in blocks) < Counter(quota):
        raise ValueError("Round-2 quota mismatch")
    if any(not 0 <= epoch < lengths[record] for record, epoch in pool + anchor_keys):
        raise ValueError("A center falls outside its physical recording")
    windows = {key: tuple((key[0], min(max(key[1] + offset, 0), lengths[key[0]] - 1))
                          for offset in (-1, 0, 1)) for key in pool + anchor_keys}
    needed = {key for window in windows.values() for key in window}
    features, feature_hashes = feature_rows(workspace, needed)
    take = np.arange(len(pool))
    if len(take) > 10000:
        take = np.sort(np.random.default_rng([2026112921, 1]).choice(len(pool), 10000, replace=False))
    targets = [pool[i] for i in take]
    receipt = dict(roster=1, draw=1, candidate_blocks=len(blocks), candidate_centers=len(pool),
                   anchor_centers=len(anchor_keys), target_centers=len(targets),
                   required_feature_keys=len(needed), missing_feature_keys=len(needed - features.keys()),
                   quotas=quota, numpy=np.__version__, python=platform.python_version(),
                   score_accessed=False, labels_used=False,
                   sha256={p.name: sha(p) for p in (candidates, anchors, quotas, metadata, Path(__file__))},
                   feature_sha256=feature_hashes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    missing = needed - features.keys()
    if missing:
        missing_path = args.output.with_name("roster1_missing_features.csv")
        with missing_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "epoch_index"])
            writer.writerows(sorted(missing))
        receipt.update(status="awaiting_physical_features", missing_records=dict(
            sorted(Counter(record for record, _ in missing).items())))
        write_json(args.output, receipt)
        raise SystemExit(f"{len(missing)} physical feature rows missing: {missing_path}")

    pool_x = np.stack([features[key] for key in pool])
    mu, sd = pool_x.mean(axis=0), np.maximum(pool_x.std(axis=0), 1e-6)
    keys = sorted(needed)
    z = (np.stack([features[key] for key in keys]) - mu) / sd
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    if not np.isfinite(z).all() or np.any(norm == 0):
        raise ValueError("Invalid feature norm")
    z /= norm
    positions = {key: i for i, key in enumerate(keys)}

    def triplets(centers):
        return z[[[positions[key] for key in windows[center]] for center in centers]].transpose(1, 0, 2)

    target_matrix = triplets(targets)
    anchor_matrix = triplets(anchor_keys)
    base = np.concatenate([nearest(target_matrix[:, i:i + 512], anchor_matrix)
                           for i in range(0, len(targets), 512)])
    scores = np.stack([nearest(target_matrix, triplets(block)) for _, _, block in blocks])
    receipt.update(status="independently_replayed_awaiting_D_lock",
                   seeds=dict(targets=2026112921, coverage=2026112941, kcenter=2026112942),
                   coverage_trace=replay("coverage", base, scores, targets, blocks, quota, 2026112941),
                   kcenter_trace=replay("kcenter", base, scores, targets, blocks, quota, 2026112942))
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
