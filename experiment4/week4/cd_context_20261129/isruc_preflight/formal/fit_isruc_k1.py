"""Build the signed ISRUC K1 fit input, then run the assigned arms after joint approval."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import importlib.util
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from verify_arms import ARMS, require, rows, sha


TRAINER_SHA = "1109e3af3d7db4bd110a1e8b5f12ba58e9627fdc326715b98893aadfdd2f0cb7"
HEAD_SHA = "afd946879386d64686c51832b57ee985aa8f062bafd7c8eeb1eebe23698d78cf"


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(value, indent=2) + "\n").encode())
    tmp.replace(path)


def write_npz(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **data)
    tmp.replace(path)


def trainer_files(trainer):
    head = trainer.resolve().parents[2] / "scripts/13_context_head.py"
    require(sha(trainer) == TRAINER_SHA and sha(head) == HEAD_SHA,
            "K1 trainer and context head must match 4074173")
    return {trainer.name: TRAINER_SHA, head.name: HEAD_SHA}


def center_windows(center, start, size):
    return start + np.clip(center[:, None] + np.arange(-1, 2), 0, size - 1)


def read_labels(archive, member, meta):
    import hashlib

    payload = archive.read(member)
    require(hashlib.sha256(payload).hexdigest() == meta["source_npz_sha256"], f"NPZ digest differs: {member}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as night:
        epochs = int(meta["epochs"])
        label = night["labels"]
        require(label.shape == (epochs,) and np.array_equal(night["epoch_index"], np.arange(epochs))
                and int(night["lights_off_epoch"]) == int(meta["lights_off_epoch"])
                and int(night["lights_on_epoch"]) == int(meta["lights_on_epoch"])
                and np.isin(label, [-1, 0, 1, 2, 3, 4]).all(), f"Label/index rule differs: {member}")
    return label.astype(np.int8)


def prepare(args):
    d, f = args.d_lock, args.features
    inclusion = json.loads(args.inclusion.read_bytes())
    c_lock = json.loads(args.c_arm_signoff.read_bytes())
    d_lock = json.loads((d / "lock.json").read_bytes())
    require(c_lock["approved"] and c_lock["c_inclusion_sha256"] == sha(args.inclusion)
            and c_lock["d_lock_sha256"] == sha(d / "lock.json")
            and c_lock["arm_blocks_sha256"] == sha(d / "arm_blocks.csv"),
            "Arm table is not the selection table approved by C")
    for name in ("rosters.csv", "anchor_blocks.csv"):
        require(sha(d / name) == d_lock["inputs"][name], f"Roster input differs: {name}")
    for name in ("feature_manifest.csv", "feature_index.csv"):
        require(sha(f / name) == d_lock["inputs"][name], f"Feature input differs: {name}")
    require(sha(args.release / "SHA256SUMS.txt") == inclusion["data_release"]["package_index_sha256"],
            "B data does not match the signed release")
    trainer_hashes = trainer_files(args.trainer)
    s = inclusion["main_analysis"]
    expected = {f"ISRUC_I_{i:03d}": role for role, ids in (
        ("candidate", s["candidate_pool_ids"]), ("main_evaluation", s["evaluation_pool_ids"]),
        ("small_range_evaluation", inclusion["sensitivity_analysis"]["small_range_nights"])) for i in ids}
    manifest = sorted(rows(f / "feature_manifest.csv"), key=lambda row: row["record_id"])
    require(len(manifest) == 99 and {r["record_id"]: r["role"] for r in manifest} == expected,
            "Participant roles differ from inclusion lock")
    x, offsets, labels = [], {}, {}
    eval_windows, eval_rows, eval_truth, eval_subject = [], [], [], []
    subjects, eval_role = [], []
    offset = 0
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(args.release / name))
                    for name in sorted({r["source_archive"] for r in manifest})}
        for r in manifest:
            record, role = r["record_id"], r["role"]
            path = f / "night_features" / f"{record}.npy"
            require(sha(path) == r["features_sha256"], f"Feature digest differs: {record}")
            feature = np.load(path, allow_pickle=False)
            n = int(r["epochs"])
            require(feature.shape == (n, 384) and feature.dtype == np.float32 and np.isfinite(feature).all(),
                    f"Invalid feature matrix: {record}")
            x.append(feature)
            offsets[record] = offset, n
            archive = archives[r["source_archive"]]
            matches = [name for name in archive.namelist() if name.removeprefix("./") == f"npz/{record}.npz"]
            require(len(matches) == 1, f"Missing or duplicate B source for {record}")
            label = read_labels(archive, matches[0], r)
            if role == "candidate":
                labels[record] = label
            else:
                lo, hi = int(r["lights_off_epoch"]), int(r["lights_on_epoch"])
                require(0 <= lo < hi <= n, f"Invalid evaluation window: {record}")
                center = np.flatnonzero(label[lo:hi] >= 0) + lo
                require(len(center) > 0, f"No scorable evaluation centers: {record}")
                eval_windows.append(center_windows(center, offset, n))
                eval_truth.append(label[center])
                eval_subject.append(np.full(len(center), len(subjects), dtype=np.int16))
                subjects.append(int(r["subject_id"]))
                eval_role.append(role)
                eval_rows.extend((f"{record}_{e:04d}", int(r["subject_id"]), record, e, role) for e in center)
            offset += n

    def blocks_to_centers(blocks):
        keys = [(record, e) for record, start in blocks for e in range(start, start + 60)]
        require(len(keys) == len(set(keys)), "Overlapping supervised blocks")
        return sorted((record, e) for record, e in keys if labels[record][e] >= 0)

    anchor, add = defaultdict(list), defaultdict(list)
    for row in rows(d / "anchor_blocks.csv"):
        anchor[int(row["roster_no"])].append((row["record_id"], int(row["start_epoch"])))
    for row in rows(d / "arm_blocks.csv"):
        key = int(row["roster"]), int(row["draw"]), row["strategy"]
        add[key].append((row["record_id"], int(row["first_epoch"])))
    units = [(roster, draw, arm) for roster in range(1, 27) for draw in range(1, 11) for arm in ARMS]
    require(set(units) == set(add), "Unexpected locked fit units")
    train_y = np.full((len(units), 1800), -1, dtype=np.int8)
    train_windows = np.full((len(units), 1800, 3), -1, dtype=np.int32)
    for i, (roster, draw, arm) in enumerate(units):
        require(len(blocks_to_centers(anchor[roster])) == 1200, f"Start blocks have unscorable centers: {roster}")
        center = blocks_to_centers(anchor[roster] + add[roster, draw, arm])
        require(1200 <= len(center) <= 1800, f"Wrong supervised budget: {roster}/{draw}/{arm}")
        for j, (record, epoch) in enumerate(center):
            off, n = offsets[record]
            train_windows[i, j] = off + np.clip([epoch - 1, epoch, epoch + 1], 0, n - 1)
            train_y[i, j] = labels[record][epoch]
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "evaluation_index.csv"
    with index.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("sample_id", "subject_id", "record_id", "epoch_index", "role"))
        writer.writerows(eval_rows)
    payload = args.out / "fit_input.npz"
    write_npz(payload, x=np.concatenate(x), train_y=train_y, train_windows=train_windows,
              eval_windows=np.concatenate(eval_windows), eval_truth=np.concatenate(eval_truth),
              eval_subject=np.concatenate(eval_subject), subjects=np.array(subjects), eval_role=np.array(eval_role),
              roster=np.array([r for r, _, _ in units]), draw=np.array([i for _, i, _ in units]),
              arms=np.array([a for _, _, a in units]))
    eval_counts = {r: eval_role.count(r) for r in sorted(set(eval_role))}
    require(eval_counts == {"main_evaluation": 41, "small_range_evaluation": 17}, "Unexpected evaluation groups")
    report = dict(arm_blocks_sha256=sha(d / "arm_blocks.csv"), c_arm_signoff_sha256=sha(args.c_arm_signoff),
                  inclusion_sha256=sha(args.inclusion), feature_manifest_sha256=sha(f / "feature_manifest.csv"),
                  trainer=trainer_hashes, adapter_sha256=sha(Path(__file__)),
                  evaluation_index_sha256=sha(index), fit_input_sha256=sha(payload), units=len(units),
                  eval_centers=len(eval_rows), eval_groups=eval_counts,
                  eval_centers_by_group={role: sum(row[-1] == role for row in eval_rows) for role in eval_counts},
                  scorability=dict(min_training_centers=int((train_y >= 0).sum(1).min()),
                                   max_training_centers=int((train_y >= 0).sum(1).max())),
                  readout=dict(radius=1, seed=0, epochs=30, balanced=False),
                  order="physical record ID then zero-based epoch; neighbors clamped at both record ends",
                  fits_run=0, scores_computed=0)
    write_json(args.out / "fit_input_receipt.json", report)
    print(json.dumps(report), flush=True)


def run(args):
    contract = json.loads(args.joint_lock.read_bytes())
    evidence = json.loads(args.receipt.read_bytes())
    require(all(contract["approved_by"][p]["approved"] is True for p in ("C", "D"))
            and contract["scores_seen"] is False,
            "Both signatures before fitting are required")
    for name in ("arm_blocks_sha256", "evaluation_index_sha256", "fit_input_sha256", "adapter_sha256"):
        require(contract[name] == evidence[name], f"Joint signature does not bind {name}")
    require(sha(args.input) == evidence["fit_input_sha256"] and sha(Path(__file__)) == evidence["adapter_sha256"]
            and trainer_files(args.trainer) == evidence["trainer"], "Input or trainer differs from signature")
    allowed = {"C": {"coverage", "kcenter"}, "D": {"random"}}[args.role]
    require(set(args.arm or allowed) <= allowed, "Attempted to fit an arm assigned to the other investigator")
    spec = importlib.util.spec_from_file_location("isruc_shared_k1", args.trainer)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    device = trainer.configure(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.input, allow_pickle=False) as cache:
        data = {key: cache[key] for key in cache.files}
    selected = np.flatnonzero(np.isin(data["arms"], args.arm or sorted(allowed)))
    previous = time.monotonic()
    for number, i in enumerate(selected, 1):
        name = f"{data['roster'][i]:02d}_{data['draw'][i]:02d}_{data['arms'][i]}"
        path = args.out / f"{name}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as completed:
                require(str(completed["fit_input_sha256"]) == evidence["fit_input_sha256"]
                        and str(completed["unit"]) == name
                        and completed["predictions"].shape == data["eval_truth"].shape
                        and completed["counts"].shape == (len(data["subjects"]), 5, 5),
                        f"Existing output is inconsistent: {name}")
            continue
        label = data["train_y"][i]
        valid = label >= 0
        x = data["x"][data["train_windows"][i, valid]]
        model, mean, std = trainer.fit(x, label[valid], 0, False, device)
        predicted, _ = trainer.infer(model, mean, std, data["x"], data["eval_windows"], device)
        linear = data["eval_subject"].astype(np.int32) * 25 + data["eval_truth"] * 5 + predicted
        counts = np.bincount(linear, minlength=len(data["subjects"]) * 25).reshape(-1, 5, 5).astype(np.int32)
        write_npz(path, predictions=predicted, counts=counts, subjects=data["subjects"], unit=name,
                  evaluation_index_sha256=evidence["evaluation_index_sha256"],
                  fit_input_sha256=evidence["fit_input_sha256"])
        print(f"{number}/{len(selected)} {name} ({time.monotonic() - previous:.1f}s)", flush=True)
        previous = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    for name in ("d-lock", "features", "release", "inclusion", "c-arm-signoff", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    fit = modes.add_parser("run")
    for name in ("input", "receipt", "joint-lock", "out"):
        fit.add_argument(f"--{name}", type=Path, required=True)
    fit.add_argument("--role", choices=("C", "D"), required=True)
    fit.add_argument("--arm", choices=ARMS, action="append")
    fit.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(args)


if __name__ == "__main__":
    main()
