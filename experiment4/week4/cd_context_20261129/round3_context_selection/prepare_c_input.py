"""Verify D's pre-score lock and construct the signed C K1 training input."""
import argparse
from collections import Counter, defaultdict
import csv
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from verify_c_replay import block_keys, feature_rows, rows, sha, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def locked_labels(workspace, bundle, keys):
    import mne

    shared = {(r["record_id"], int(r["epoch_index"])): int(r["y_true"])
              for r in rows(bundle / "index.csv") if (r["record_id"], int(r["epoch_index"])) in keys}
    raw = workspace / "output/budget_unlabeled_window_c_20261128/source"
    hashes = {name: digest for digest, name in map(str.split, (raw / "SHA256SUMS.txt").read_text().splitlines())}
    manifest = {r["record_id"]: r["hyp_file"] for r in rows(
        workspace / "tmp/c_w4_xmodal_review_20261119/manifests/dataset_manifest.csv")}
    sys.path.insert(0, str(workspace / "tmp/github-budget-followups-20261128/scripts"))
    pre = importlib.import_module("04_preprocess")
    by_record = defaultdict(list)
    for record, epoch in sorted(keys):
        by_record[record].append(epoch)
    labels = dict(shared)
    used = {}
    for record, epochs in by_record.items():
        if all((record, epoch) in shared for epoch in epochs):
            continue
        name = manifest[record]
        path = raw / "raw" / name
        used[name] = sha(path)
        require(used[name] == hashes["sleep-cassette/" + name], f"Hypnogram hash mismatch: {name}")
        grid = pre.build_epoch_grid(mne.read_annotations(path))
        for epoch in epochs:
            key = record, epoch
            value = pre.LABEL_MAP.get(grid[epoch], -1) if epoch < len(grid) else -1
            require(key not in shared or shared[key] == value, f"Hypnogram overlap differs: {key}")
            labels[key] = value
    return labels, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("workspace", "d-lock-dir", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--d-commit", required=True)
    a = parser.parse_args()
    root, out, ddir = a.workspace.resolve(), a.output, a.d_lock_dir
    context = root / "experiment3/context_readout_20261129"
    bundle = root / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
    historical = root / "output/context_readout_20261129"
    c_base = historical / "physical_context.npz"
    d_base = historical / "github_watch/cd_context_D_k1_input.npz"
    d_input = out / "D_ctxcoverage_input.npz"
    eval_index = root / "output/budget_replication_20261128/evaluation_index.npz"
    historical_selections = root / "output/sleep_edf_selection_supplement_20261129/v2_D_blocks.csv"
    candidate_path = root / "output/budget_screening_cd_20261128/candidate_blocks.csv"
    trainer = context / "train_bigru.py"
    head = root / "tmp/github-week4-main/scripts/13_context_head.py"
    analysis = context / "analysis.py"
    sys.path.insert(0, str(context))
    from make_d_input import build
    from train_bigru import validate

    sign_path = ddir / "round3_signoff_D.json"
    sign = read_json(sign_path)
    lock = read_json(ddir / "context_lock.json")
    require(sign["member"] == "D" and sign["approved"] and sign["accessed_new_scores"] is False, "Missing D approval")
    require(lock["seeds"] == sign["selections"]["seeds"] == dict(
        v_targets=2026112921, ctxcoverage=2026112941, ctxkcenter=2026112942), "Seed mismatch")
    require(lock["top_k"] == 3 and lock["n_target_max"] == 10_000, "Target/top-three mismatch")
    require(sign["spot_check_units"] == {s: ["01_01", "30_10"] for s in ("ctxcoverage", "ctxkcenter")},
            "Spot check units mismatch")
    selections = ddir / "context_blocks.csv"
    reuse = sign["reuse_evidence"]
    files = {
        selections: sign["selections"]["sha256"],
        candidate_path: sign["selections"]["inputs"]["candidate_blocks.csv"],
        ddir / "16_lock_context.py": sign["selections"]["code_sha256"]["16_lock_context.py"],
        historical_selections: reuse["original_V_and_R_selections"]["sha256"],
        d_base: reuse["effective_supervision_centers"]["sha256"],
        eval_index: reuse["evaluation_index"]["sha256"],
        trainer: reuse["k1_config"]["train_bigru_py"],
        head: reuse["k1_config"]["context_head_py"],
        context / "protocol.json": reuse["k1_config"]["protocol_json"],
        c_base: lock["c_cache_sha256"],
        d_input: sign["d_inputs"]["ctxcoverage_input_sha256"],
    }
    files.update({ddir / name: digest for name, digest in lock["outputs"].items()})
    for path, expected in files.items():
        require(sha(path) == expected, f"Hash mismatch: {path}")
    require(reuse["k1_config"]["epochs"] == 30 and reuse["k1_config"]["head_seed"] == 0,
            "Unexpected readout settings")
    round2 = read_json(root / "output/sleep_edf_selection_supplement_20261129/round2_signoff_CD.json")
    require(sha(analysis) == round2["sha256"]["analysis.py"], "Historical analysis hash mismatch")

    replay_file = out / "roster1_c_replay.json"
    replay = read_json(replay_file)
    trace_checks = {}
    for arm, name, col in (("coverage", "ctx_v_trace.csv", "coverage_after"),
                           ("kcenter", "ctx_kcenter_trace.csv", "mean_distance_after")):
        reference = [r for r in rows(ddir / name) if (r["roster"], r["draw"]) == ("1", "1")]
        independent = replay[arm + "_trace"]
        require(len(reference) == len(independent) == 10, f"Trace length mismatch: {arm}")
        require([r["block_id"] for r in reference] == [r["block_id"] for r in independent],
                f"Ordered blocks differ: {arm}")
        if arm == "kcenter":
            require(all(r["target"] == ":".join(map(str, c["target"])) and
                        int(r["skipped_targets"]) == c["skipped_targets"] for r, c in zip(reference, independent)),
                    "k-center targets or skip counts differ")
        trace_checks[arm] = dict(ordered_blocks=10, max_step_mean_abs_delta=max(
            abs(float(d[col]) - c["mean_after"]) for d, c in zip(reference, independent)))

    anchors = defaultdict(set)
    anchor_path = context / "anchor_blocks.csv"
    for row in rows(anchor_path):
        anchors[int(row["roster"])].update(block_keys(row["record_id"], int(row["first_epoch"])))
    roster_ids = sorted(anchors)
    require(roster_ids == lock["rosters"] and all(len(v) == 1200 for v in anchors.values()),
            "Anchor roster or size mismatch")
    quota_path = context / "mixed_quotas.csv"
    quota = defaultdict(dict)
    for r in rows(quota_path):
        quota[int(r["roster"])][int(r["night_third"])] = int(r["quota"])
    eligible = {(int(r["roster"]), r["block_id"], r["record_id"], int(r["first_epoch"]),
                 int(r["night_third"])) for r in rows(candidate_path) if r["in_A"] == "1"}
    selected = list(rows(selections))
    units = defaultdict(list)
    for r in selected:
        roster, draw, arm = int(r["roster"]), int(r["draw"]), r["strategy"]
        first, third, record = int(r["first_epoch"]), int(r["night_third"]), r["record_id"]
        require((roster, r["block_id"], record, first, third) in eligible and
                int(r["last_epoch"]) == first + 59 and not anchors[roster].intersection(block_keys(record, first)),
                f"Illegal selected block: {r}")
        units[roster, draw, arm].append(r)
    arms = ("ctxcoverage", "ctxkcenter")
    keys = {(r, d, s) for r in roster_ids for d in range(1, 11) for s in arms}
    require(len(selected) == 5200 and units.keys() == keys, "Unexpected locked unit grid")
    for key, unit in units.items():
        require(len(unit) == len({r["block_id"] for r in unit}) == 10 and
                Counter(int(r["night_third"]) for r in unit) == Counter(quota[key[0]]),
                f"Quota or distinct block mismatch: {key}")

    candidate = out / "C_ctxkcenter_blocks.csv"
    with candidate.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(r for r in selected if r["strategy"] == "ctxkcenter")
    centers = set().union(*anchors.values(), *(set(block_keys(r["record_id"], int(r["first_epoch"])))
                          for r in rows(candidate)))
    labels, hyp_hashes = locked_labels(root, bundle, centers)
    label_path = out / "C_ctxkcenter_labels.csv"
    with label_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("record_id", "epoch_index", "y_true"))
        writer.writerows((*key, labels[key]) for key in sorted(labels))

    metadata = context / "recording_metadata.csv"
    lengths = {r["record_id"]: int(float(r["duration_sec"]) // 30) for r in rows(metadata)}
    needed = {(record, min(max(epoch + offset, 0), lengths[record] - 1))
              for (record, epoch), label in labels.items() if label >= 0 for offset in (-1, 0, 1)}
    with np.load(c_base, allow_pickle=False) as data:
        common_keys = set(zip(data["feature_record"], data["feature_epoch"], strict=True))
    shared_keys = {(r["record_id"], int(r["epoch_index"])) for r in rows(bundle / "index.csv")}
    missing = needed - common_keys - shared_keys
    supplements, feature_hashes = feature_rows(root, missing)
    if missing - supplements.keys():
        with np.load(d_input, allow_pickle=False) as data:
            for i, key in enumerate(zip(data["feature_record"], data["feature_epoch"], strict=True)):
                if key in missing and key not in supplements:
                    supplements[key] = data["x"][i]
    require(missing == supplements.keys(), f"Missing physical feature keys: {sorted(missing - supplements.keys())}")
    supplement_path = out / "C_ctxkcenter_supplement.npz"
    missing = sorted(missing)
    np.savez_compressed(supplement_path, feature_record=[r for r, _ in missing],
                        feature_epoch=[e for _, e in missing],
                        x=np.stack([supplements[key] for key in missing]) if missing else np.empty((0, 384), np.float32))

    c_input = out / "C_ctxkcenter_input.npz"
    build(SimpleNamespace(blocks=candidate, selection_sha256=sha(candidate), anchor=anchor_path, labels=label_path,
                          bundle=bundle, c_cache=c_base, metadata=metadata, supplement=[supplement_path],
                          output=c_input, missing_output=out / "C_missing_features.csv"))
    with (np.load(c_input, allow_pickle=False) as c, np.load(d_input, allow_pickle=False) as d,
          np.load(eval_index, allow_pickle=False) as evaluation):
        for data, arm in ((c, "ctxkcenter"), (d, "ctxcoverage")):
            require(validate(data) == 1 and set(zip(data["roster"], data["draw"], data["strategy"])) ==
                    {key for key in keys if key[2] == arm}, f"{arm} K1 unit grid mismatch")
            for field in ("sample_id", "truth", "subject_index", "subjects"):
                require(np.array_equal(data[field], evaluation[field]), f"Evaluation mismatch: {arm}/{field}")
        for field in ("feature_record", "feature_epoch", "x"):
            require(np.array_equal(c[field][c["eval_windows"]], d[field][d["eval_windows"]]),
                    f"Evaluation context mismatch: {field}")
        effective = c["effective_additions"]

    frozen = {"analysis.py": sha(analysis), "train_bigru.py": sha(trainer), "13_context_head.py": sha(head),
              "evaluation_index": sha(eval_index), "physical_neighbor_rule": sha(context / "make_d_input.py"),
              "cache_D": sha(d_input), "cache_C": sha(c_input), "selections_C": sha(candidate),
              "selections_D": sha(selections), "rosters": sha(anchor_path), "seeds": sha(ddir / "context_lock.json"),
              "protocol": a.plan_sha256, "D_signoff": sha(sign_path), "C_independent_replay": sha(replay_file),
              "C_builder": sha(Path(__file__)), "C_labels": sha(label_path), "C_supplement": sha(supplement_path),
              "C_quotas": sha(quota_path), "C_recording_metadata": sha(metadata),
              "historical_V_R_selections": sha(historical_selections), "historical_V_R_input": sha(d_base),
              "historical_protocol": sha(context / "protocol.json")}
    write_json(out / "round3_C_preflight.json", dict(
        D_commit=a.d_commit, verified_units=len(units), verified_rows=len(selected), trace_checks=trace_checks,
        evaluation_centers=41498, evaluation_subjects=16, kcenter_units=260,
        effective_additions=dict(min=int(effective.min()), max=int(effective.max()), mean=float(effective.mean())),
        physical_feature_rows_missing=0, additional_feature_rows=len(missing), source_feature_sha256=feature_hashes,
        hypnogram_sha256=hyp_hashes, accessed_new_scores=False, sha256=frozen))


if __name__ == "__main__":
    main()
