"""Compare historical V and person-equal V on frozen Sleep-EDF training blocks."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
historical = importlib.import_module("02_lock_selections")


def rows(path):
    return historical.rd(path)


def digest(path):
    return historical.sha(path)


def write_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def keys(row):
    return historical.epochs_of(row["record_id"], int(row["first_epoch"]))


def feature_reader(cache, supplements, allowed, needed):
    info = json.loads((cache / "features_info.json").read_text())
    assert digest(cache / "index.csv") == info["index_sha256"]
    files = [cache / f"{name}_std.npy" for name in ("eeg", "eog")]
    for path in files:
        assert digest(path) == info["files"][path.stem]["sha256"]
    arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in files]
    assert all(a.dtype == np.float32 and a.shape == (info["n_samples"], 192) for a in arrays)
    position = {}
    for i, row in enumerate(rows(cache / "index.csv")):
        key = row["record_id"], int(row["epoch_index"])
        if key in needed:
            assert row["split"] == "train" and row["subject_id"] == allowed[key[0]]
            assert key not in position
            position[key] = i
    extra = {}
    for path in supplements:
        # Only load keyed training vectors. No label or evaluation array is used.
        with np.load(path, allow_pickle=False) as data:
            features = data["x"]
            assert features.dtype == np.float32 and features.shape[1:] == (384,)
            for record, epoch, vector in zip(data["feature_record"], data["feature_epoch"], features, strict=True):
                key = str(record), int(epoch)
                if key in needed and key not in position:
                    extra.setdefault(key, vector)
    missing = needed - position.keys() - extra.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} training features: {sorted(missing)[:10]}")

    def read(requested):
        result = np.empty((len(requested), 384), np.float32)
        for j, key in enumerate(requested):
            if key in position:
                i = position[key]
                result[j, :192], result[j, 192:] = arrays[0][i], arrays[1][i]
            else:
                result[j] = extra[key]
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite training features")
        return result

    return read, len(extra)


def coverage_inputs(anchors, blocks, read, roster, device):
    pool = sorted({key for block in blocks for key in keys(block)})
    anchor = [key for block in anchors for key in keys(block)]
    assert len(set(anchor)) == 1200 and not (set(anchor) & set(pool))
    lookup = {key: i for i, key in enumerate(pool)}
    features = read(pool)
    mean = features.mean(0)
    std = np.maximum(features.std(0), 1e-6)

    def normalize(x):
        z = (x - mean) / std
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    z = normalize(features)
    target_idx = np.arange(len(pool))
    if len(pool) > historical.N_TARGET:
        rng = np.random.default_rng([historical.SEED_T, roster])
        target_idx = np.sort(rng.choice(len(pool), historical.N_TARGET, replace=False))
    targets = torch.from_numpy(z[target_idx]).to(device)
    anchor_z = torch.from_numpy(normalize(read(anchor))).to(device)
    start = (targets @ anchor_z.T).max(1).values.cpu().numpy()
    group = [blocks[i:i + 16] for i in range(0, len(blocks), 16)]
    similarities = []
    for batch in group:
        indices = [lookup[key] for block in batch for key in keys(block)]
        vectors = torch.from_numpy(z[indices]).to(device)
        matrix = targets @ vectors.T
        similarities.append(matrix.reshape(len(target_idx), len(batch), 60).amax(2).T.cpu().numpy())
    return [pool[i] for i in target_idx], start, np.concatenate(similarities)


def run_path(blocks, quota, start, matrix, weights, roster, draw, equal, historical_path):
    current, left, selected = start.copy(), quota.copy(), []
    trace = []
    rng = np.random.default_rng([historical.SEED_V, roster, draw])
    for step in range(10):
        legal = [i for i, row in enumerate(blocks)
                 if i not in selected and left.get(int(row["night_third"]), 0) > 0]
        updated = np.maximum(matrix[legal], current)
        gains = updated.mean(1) - current.mean()
        weighted = (updated - current) @ weights

        def top(values):
            order = sorted(range(len(legal)), key=lambda i: (-values[i], blocks[legal[i]]["block_id"]))
            return [legal[i] for i in order[:historical.TOP]]

        original_top, equal_top = top(gains), top(weighted)
        rank = int(rng.integers(len(original_top)))
        pick = (equal_top if equal else original_top)[rank]
        identifiers = lambda order: [blocks[i]["block_id"] for i in order]
        trace.append(dict(roster=roster, draw=draw, step=step + 1, random_rank=rank + 1,
                          original_top3="|".join(identifiers(original_top)),
                          equal_top3="|".join(identifiers(equal_top)),
                          top3_overlap=len(set(original_top) & set(equal_top)),
                          selected_block=blocks[pick]["block_id"],
                          locked_block=historical_path[step]))
        current = np.maximum(current, matrix[pick])
        left[int(blocks[pick]["night_third"])] -= 1
        selected.append(pick)
    assert all(value == 0 for value in left.values())
    return [blocks[i] for i in selected], trace


def grouped(data):
    result = defaultdict(list)
    for row in data:
        result[int(row["roster"])].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "anchors", "quotas", "split", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, action="append", default=[])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = Path(historical.__file__).parent / "selection_lock" / "v_trace.csv"
    expected = defaultdict(list)
    for row in rows(lock):
        if row["strategy"] == "coverage":
            expected[int(row["roster"]), int(row["draw"])].append(row["block_id"])

    approved_training = {r["subject_id"] for r in rows(args.split) if r["split"] == "train"}
    candidates, anchors, quotas = map(lambda p: grouped(rows(p)), (args.candidates, args.anchors, args.quotas))
    assert len(candidates) == 26 and candidates.keys() == anchors.keys() == quotas.keys()
    allowed = {}
    needed = set()
    for roster in candidates:
        for row in candidates[roster] + anchors[roster]:
            person, record = row["subject_id"], row["record_id"]
            assert person in approved_training and record.startswith(person)
            assert allowed.setdefault(record, person) == person
            needed.update(keys(row))
    read, n_extra = feature_reader(args.cache, args.supplement, allowed, needed)

    weight_rows, trace_rows, selection_rows, pairs = [], [], [], []
    for roster in sorted(candidates):
        blocks = sorted(candidates[roster], key=lambda row: row["block_id"])
        assert len({row["block_id"] for row in blocks}) == len(blocks)
        quota = {int(r["night_third"]): int(r["quota"]) for r in quotas[roster]}
        targets, start, matrix = coverage_inputs(anchors[roster], blocks, read, roster, args.device)
        counts = Counter(allowed[record] for record, _ in targets)
        weights = np.array([1 / (len(counts) * counts[allowed[record]]) for record, _ in targets])
        assert np.isclose(weights.sum(), 1) and np.isfinite(matrix).all() and np.isfinite(start).all()
        for person in sorted({r["subject_id"] for r in blocks}):
            n = counts[person]
            weight_rows.append(dict(roster=roster, subject_id=person, target_epochs=n,
                                    original_person_weight=n / len(targets),
                                    equal_person_weight=1 / len(counts) if n else 0,
                                    equal_epoch_weight=1 / (len(counts) * n) if n else 0))
        for draw in historical.DRAWS:
            locked = expected[roster, draw]
            original, trace = run_path(blocks, quota, start, matrix, weights, roster, draw, False, locked)
            equal, _ = run_path(blocks, quota, start, matrix, weights, roster, draw, True, locked)
            trace_rows.extend(trace)
            shared = len({r["block_id"] for r in original} & {r["block_id"] for r in equal})
            pair = dict(roster=roster, draw=draw, shared_blocks=shared, replaced_blocks=10 - shared,
                        historical_path_match=[r["block_id"] for r in original] == locked)
            for name, selection in (("original", original), ("equal", equal)):
                pair[f"{name}_people"] = len({r["subject_id"] for r in selection})
                pair[f"{name}_nights"] = len({r["record_id"] for r in selection})
                thirds = Counter(int(r["night_third"]) for r in selection)
                pair.update({f"{name}_third_{i}_blocks": thirds[i] for i in (1, 2, 3)})
                for step, row in enumerate(selection, 1):
                    selection_rows.append(dict(roster=roster, draw=draw, method=name, step=step,
                                               **{key: row[key] for key in ("block_id", "record_id",
                                                  "subject_id", "first_epoch", "night_third")}))
            pairs.append(pair)
        print(f"roster {roster:02}: {len(blocks)} blocks, {len(targets)} targets, "
              f"{sum(r['historical_path_match'] for r in pairs[-10:])}/10 exact paths", flush=True)

    replacements = {str(roster): float(np.mean([r["replaced_blocks"] for r in pairs if r["roster"] == roster]))
                    for roster in sorted(candidates)}
    median = float(np.median(list(replacements.values())))
    matched = sum(bool(r["historical_path_match"]) for r in pairs)
    inputs = {name: digest(getattr(args, name)) for name in ("candidates", "anchors", "quotas", "split")}
    inputs.update(frozen_cache_info=digest(args.cache / "features_info.json"), historical_trace=digest(lock),
                  historical_selector=digest(Path(historical.__file__)), precheck_code=digest(Path(__file__)),
                  supplements={path.name: digest(path) for path in args.supplement})
    summary = dict(rosters=len(candidates), paired_draws=len(pairs), training_feature_keys=len(needed),
                   supplemented_feature_keys=n_extra, exact_historical_paths=matched,
                   target_seed=historical.SEED_T, top3_seed=historical.SEED_V,
                   top3_overlap_histogram=dict(sorted(Counter(r["top3_overlap"] for r in trace_rows).items())),
                   median_replaced_blocks=median, threshold=2,
                   decision=("prepare_hmc" if median >= 2 else "archive") if matched == len(pairs) else "review_replay",
                   roster_mean_replaced_blocks=replacements,
                   mean_replaced_blocks=float(np.mean([r["replaced_blocks"] for r in pairs])),
                   mean_composition={k: float(np.mean([r[k] for r in pairs])) for k in pairs[0]
                                     if k.startswith(("original_", "equal_"))},
                   original_person_weight_range=[min(r["original_person_weight"] for r in weight_rows),
                                                 max(r["original_person_weight"] for r in weight_rows)],
                   equal_person_weight_range=[min(r["equal_person_weight"] for r in weight_rows),
                                              max(r["equal_person_weight"] for r in weight_rows)],
                   equal_epoch_weight_range=[min(r["equal_epoch_weight"] for r in weight_rows if r["target_epochs"]),
                                             max(r["equal_epoch_weight"] for r in weight_rows)],
                   absent_person_roster_pairs=sum(r["target_epochs"] == 0 for r in weight_rows),
                   torch=torch.__version__, numpy=np.__version__, device=args.device, input_sha256=inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("target_weights", weight_rows), ("original_path_top3", trace_rows),
                       ("selections", selection_rows), ("paired_draws", pairs)):
        write_csv(args.out / f"{name}.csv", data)
    summary["output_sha256"] = {path.name: digest(path) for path in sorted(args.out.glob("*.csv"))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if matched != len(pairs):
        raise SystemExit("Historical V paths differ from the locked trace")


if __name__ == "__main__":
    main()
