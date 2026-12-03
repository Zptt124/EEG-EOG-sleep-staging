"""ISRUC 09 adapter: original preprocessed signals in, frozen 384-D features out."""

import argparse
from contextlib import ExitStack
import csv
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import scipy
import torch


BATCH = 32
CHECKPOINT_SHA = "21c8514ea7761ef383d70b3e26ac19ea33ad0e7ccacfe690812ad359b0118e5b"
ARCHIVE_COMMIT = "76779eac317b7d219da9c62841e184ecb08bc869"
SOURCE_HASHES = {
    "09_extract_shared_cache.py": "05302313663a685b4e0234a6144b4ac298857a16b6856b4fe1e3455f35eb841d",
    "04_extract_features.py": "94d2b18ebf09179cf1055b26021f337657996d40512564921c6d195269040e3a",
    "w4d_common.py": "b059b56047919b0dee7b270583cb54b469462bc5064c9def979717bd161bd041",
    "w4d_model.py": "2fe7384c0391865c6a84d46da34bfd603c00b73fe06089feda4546d851661d9b",
    "w4d_train.py": "5be55e2a9e9147570459e7b8a0ec280fcfe4cc5cb58371819fd2f37ecc1852d1",
}
VENDOR_HASHES = {
    "model/diffusion_model.py": "9648da538b08bd370eab52d90e3e297646d57c43295cfab7caec569965301abd",
    "model/s4standalone.py": "55f72457e54f58bc009f9ea32d3a231e79f0643632329ba18e245f8d21f9cab9",
    "model/util.py": "594b06a8130274ed58c046963c153d86930679bf24d63291e7e37a0dcba567f8",
    "src/util.py": "42e4c748daa8cbef4e74cb66a71fd00a7018c0ae7cad28d0dad2374b6a3fc7b6",
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual} vs {expected}")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(value, indent=2) + "\n").encode())
    tmp.replace(path)


def load_extractor(args):
    source = args.archive / "experiment4/week4/src"
    for name, sha in SOURCE_HASHES.items():
        check(source / name, sha)
    for name, sha in VENDOR_HASHES.items():
        check(args.vendor / name, sha)
    check(args.checkpoint, CHECKPOINT_SHA)
    os.environ["EEGDM_VENDOR"] = str(args.vendor.resolve())
    sys.path.insert(0, str(source.resolve()))
    original = importlib.import_module("09_extract_shared_cache")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, checkpoint, opts = original.X.load_model(args.checkpoint, "ema_model")
    if checkpoint["step"] != 30000 or model.window_sec != 5 or len(model.layers) != 12 or model.d_model != 64:
        raise ValueError("Unexpected archived checkpoint configuration")
    if opts != dict(self_cond_layer=0, self_cond_pool="mean", cross_modal="none"):
        raise ValueError("Unexpected conditioning options")
    return original, model.cuda()


def extract(original, model, signals):
    if signals.dtype != np.float32 or signals.shape[1:] != (2, 3000) or not np.isfinite(signals).all():
        raise ValueError(f"Invalid 100 Hz microvolt signal: {signals.shape}, {signals.dtype}")
    features = []
    for mod in ("eeg", "eog"):
        mi = original.C.MODALITIES[mod]
        x_all = original.C.transform_uv(signals[:, mi, :])
        parts = []
        for start in range(0, len(x_all), BATCH):
            x = torch.from_numpy(x_all[start:start + BATCH, None, :]).cuda()
            activation, _ = original.X.gate_activations(model, x, mi, original.X.DIFFUSION_T)
            std, _ = original.X.pooled(activation, original.POOL_SEC)
            parts.append(std[:, 576:768].cpu().numpy())
        features.append(np.concatenate(parts))
    result = np.concatenate(features, axis=1)
    if result.shape != (len(signals), 384) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Unexpected feature shape, dtype or nonfinite values")
    return result


def hashes(path):
    return {name.removeprefix("./"): sha for sha, name in
            (line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines())}


def metadata(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {int(row["subject_id"]): row for row in csv.DictReader(handle) if row["included"] == "1"}


def source_night(archive, member, sha, count):
    data = archive.read(member)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Source NPZ SHA-256 mismatch: {member}")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        signal = z["signal"]
        epoch = z["epoch_index"]
    if signal.shape != (count, 2, 3000) or not np.array_equal(epoch, np.arange(count)):
        raise ValueError(f"Wrong shape or 0-based physical epoch keys: {member}")
    return signal


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract_release(args, original, model):
    release = args.release
    signed = json.loads(args.signoff.read_bytes())
    if signed["status"] != "joint_inclusion_and_evaluation_protocol_approved":
        raise ValueError("The inclusion and evaluation protocol requires both signatures")
    check(release / "SHA256SUMS.txt", signed["data_release"]["package_index_sha256"])
    contents = hashes(release / "SHA256SUMS.txt")
    meta_path = release / "isruc_I_metadata.csv"
    check(meta_path, contents[meta_path.name])
    nights = metadata(meta_path)
    main_plan = signed["main_analysis"]
    candidate = main_plan["candidate_pool_ids"]
    evaluation = main_plan["evaluation_pool_ids"]
    small = signed["sensitivity_analysis"]["small_range_nights"]
    role = {person: group for group, ids in (("candidate", candidate), ("main_evaluation", evaluation),
                                             ("small_range_evaluation", small)) for person in ids}
    if (len(candidate), len(evaluation), len(small), len(role)) != (41, 41, 17, 99) or set(role) != set(nights):
        raise ValueError("Release and approved participant groups differ")
    batches = {name: sha for name, sha in hashes(release / "release_assets_SHA256SUMS.txt").items()
               if name.startswith("ISRUC_I_npz_") and name.endswith(".zip")}
    if len(batches) != 4:
        raise ValueError("Expected four release archives")
    run_parameters = dict(signoff_sha256=digest(args.signoff), source_tag=signed["data_release"]["tag"],
                          source_index_sha256=signed["data_release"]["package_index_sha256"],
                          archive_commit=ARCHIVE_COMMIT, source_sha256=SOURCE_HASHES, vendor_sha256=VENDOR_HASHES,
                          checkpoint_sha256=CHECKPOINT_SHA, script_sha256=digest(Path(__file__)),
                          torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__,
                          gpu=torch.cuda.get_device_name(), batch_epochs=BATCH,
                          feature_dtype="float32", feature_order=["EEG:192", "EOG:192"],
                          readout="30k EMA; t=1; no noise; gate; pooled 1s std; layers 10-12")
    args.out.mkdir(parents=True, exist_ok=True)
    params_path = args.out / "run_parameters.json"
    if params_path.exists() and json.loads(params_path.read_bytes()) != run_parameters:
        raise ValueError("Existing output uses a different input or runtime configuration")
    write_json(params_path, run_parameters)
    cache = args.out / "night_features"
    cache.mkdir(exist_ok=True)

    all_main = sorted(candidate + evaluation)
    replay_people = [all_main[i] for i in (0, (len(all_main) - 1) // 2, len(all_main) - 1)]
    elapsed = time.monotonic()
    inventory, probes = [], []
    all_inputs, all_ref = {}, []
    total = sum(int(row["n_epochs"]) for row in nights.values())
    seen_epochs = 0
    with ExitStack() as stack:
        source = {}
        for name, sha in sorted(batches.items()):
            check(release / name, sha)
            side = stack.enter_context(ZipFile(release / name))
            for member in side.namelist():
                clean = member.removeprefix("./")
                if clean.startswith("npz/") and clean.endswith(".npz"):
                    if clean in source:
                        raise ValueError(f"Duplicate member: {clean}")
                    source[clean] = (side, member, name, sha)
        expected_members = {f"npz/ISRUC_I_{person:03d}.npz" for person in role}
        if set(source) != expected_members:
            raise ValueError("Archives do not contain the signed set of recording IDs")
        for ordinal, person in enumerate(sorted(role), start=1):
            record = f"ISRUC_I_{person:03d}"
            key = f"npz/{record}.npz"
            side, member, name, zip_sha = source[key]
            meta, sha = nights[person], contents[key]
            if sha != meta["npz_sha256"]:
                raise ValueError(f"Metadata and manifest hashes differ: {record}")
            count = int(meta["n_epochs"])
            file = cache / f"{record}.npy"
            receipt = file.with_suffix(".json")
            if receipt.exists():
                old = json.loads(receipt.read_bytes())
                check(file, old["features_sha256"])
                features = np.load(file, allow_pickle=False)
                if features.shape != (count, 384) or features.dtype != np.float32 or not np.isfinite(features).all():
                    raise ValueError(f"Invalid resumed feature array: {record}")
            else:
                signals = source_night(side, member, sha, count)
                features = extract(original, model, signals)
                tmp = file.with_suffix(".tmp")
                with tmp.open("wb") as handle:
                    np.save(handle, features, allow_pickle=False)
                tmp.replace(file)
                write_json(receipt, dict(features_sha256=digest(file), input_sha256=sha))
            seen_epochs += count
            correct = json.loads(receipt.read_bytes())
            if correct["input_sha256"] != sha:
                raise ValueError(f"Recorded input differs: {record}")
            print(f"{ordinal:02d}/99 {record} {role[person]} {seen_epochs}/{total} epochs "
                  f"elapsed={time.monotonic() - elapsed:.0f}s", flush=True)
            inventory.append(dict(subject_id=person, record_id=record, role=role[person], epochs=count,
                                  lights_off_epoch=int(meta["lights_off_epoch"]),
                                  lights_on_epoch=int(meta["lights_on_epoch"]), source_archive=name,
                                  source_npz_sha256=sha, features_sha256=correct["features_sha256"]))
            if person in replay_people:
                signals = source_night(side, member, sha, count)
                for epoch in (0, (count - 1) // 2, count - 1):
                    first = epoch // BATCH * BATCH
                    batch = signals[first:first + BATCH]
                    label = f"{record}_batch_{first:04d}"
                    all_inputs[label] = batch.copy()
                    all_ref.append(features[epoch])
                    probes.append(dict(record_id=record, subject_id=person, epoch_index=epoch,
                                       role=role[person], input_key=label, batch_start_epoch=first,
                                       batch_epochs=len(batch), offset=epoch - first,
                                       source_archive=name, source_archive_sha256=zip_sha,
                                       source_npz=key, source_npz_sha256=sha,
                                       input_batch_sha256=hashlib.sha256(batch.tobytes()).hexdigest(),
                                       reference_sha256=hashlib.sha256(features[epoch].tobytes()).hexdigest()))

    write_csv(args.out / "feature_manifest.csv", inventory[0].keys(), inventory)
    def epoch_index():
        for row in inventory:
            for epoch in range(row["epochs"]):
                yield {**{k: row[k] for k in ("subject_id", "record_id", "role")}, "epoch_index": epoch}

    write_csv(args.out / "feature_index.csv", ("subject_id", "record_id", "role", "epoch_index"), epoch_index())
    write_csv(args.out / "replay_9_manifest.csv", probes[0].keys(), probes)
    ref = np.stack(all_ref)
    if len(probes) != 9 or ref.shape != (9, 384):
        raise ValueError("Expected nine reproducible reference epochs")
    with (args.out / "replay_9_batches.npz").open("wb") as handle:
        np.savez_compressed(handle, **all_inputs)
    np.save(args.out / "replay_9_reference.npy", ref, allow_pickle=False)
    archive_path = args.out / "isruc_09_features.zip"
    with ZipFile(archive_path, "w", compression=ZIP_STORED) as bundle:
        for name in ("feature_index.csv", "feature_manifest.csv", "run_parameters.json"):
            bundle.write(args.out / name, name)
        for row in inventory:
            path = cache / f"{row['record_id']}.npy"
            bundle.write(path, f"night_features/{path.name}")
    deliverables = ["feature_index.csv", "feature_manifest.csv", "replay_9_manifest.csv",
                    "replay_9_batches.npz", "replay_9_reference.npy", "isruc_09_features.zip", "run_parameters.json"]
    write_json(args.out / "extraction_receipt.json", dict(
        **run_parameters, roles={name: sum(value == name for value in role.values()) for name in sorted(set(role.values()))},
        nights=len(nights), epochs=total, seconds=round(time.monotonic() - elapsed, 3),
        probe_rule="First, lower middle, last QC-eligible primary IDs; first, lower middle, last complete segments",
        probe_ids=replay_people, probe_count=9, deliverable_sha256={name: digest(args.out / name) for name in deliverables},
        formal_fits=0, scores_computed=0))
    print(f"Complete: {len(nights)} nights, {total} epochs, nine references", flush=True)


def replay(args, original, model):
    directory = args.package
    receipt = json.loads((directory / "extraction_receipt.json").read_bytes())
    for name in ("replay_9_manifest.csv", "replay_9_batches.npz", "replay_9_reference.npy"):
        check(directory / name, receipt["deliverable_sha256"][name])
    with (directory / "replay_9_manifest.csv").open(newline="", encoding="utf-8") as handle:
        probes = list(csv.DictReader(handle))
    reference = np.load(directory / "replay_9_reference.npy", allow_pickle=False)
    if len(probes) != 9 or reference.shape != (9, 384) or reference.dtype != np.float32 or not np.isfinite(reference).all():
        raise ValueError("Invalid replay reference array")
    report = []
    with np.load(directory / "replay_9_batches.npz", allow_pickle=False) as batches:
        for row, expected in zip(probes, reference, strict=True):
            batch = batches[row["input_key"]]
            if hashlib.sha256(batch.tobytes()).hexdigest() != row["input_batch_sha256"]:
                raise ValueError(f"Batch digest differs: {row['input_key']}")
            if hashlib.sha256(expected.tobytes()).hexdigest() != row["reference_sha256"]:
                raise ValueError(f"Reference digest differs: {row['input_key']}")
            offset = int(row["offset"])
            if len(batch) != int(row["batch_epochs"]) or int(row["batch_start_epoch"]) + offset != int(row["epoch_index"]):
                raise ValueError(f"Physical epoch differs: {row['input_key']}")
            actual = extract(original, model, batch)[offset]
            error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
            report.append(dict(record_id=row["record_id"], epoch_index=int(row["epoch_index"]),
                               bitwise_equal=actual.tobytes() == expected.tobytes(),
                               max_abs_error=float(error.max()),
                               dimensions_over_tolerance=int(np.sum(error > 1e-5 + 1e-4 * np.abs(expected.astype(np.float64))))))
    passed = all(row["dimensions_over_tolerance"] == 0 for row in report)
    write_json(args.receipt, dict(passed=passed, expected_shape=[9, 384], dtype="float32", atol=1e-5, rtol=1e-4,
                                  source_receipt_sha256=digest(directory / "extraction_receipt.json"),
                                  checkpoint_sha256=CHECKPOINT_SHA, torch=torch.__version__, scipy=scipy.__version__,
                                  gpu=torch.cuda.get_device_name(), samples=report))
    if not passed:
        raise SystemExit("One or more segments exceed the proposed tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("extract")
    run.add_argument("--release", type=Path, required=True)
    run.add_argument("--signoff", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    check_run = modes.add_parser("replay")
    check_run.add_argument("--package", type=Path, required=True)
    check_run.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Archived extractor requires CUDA")
    original, model = load_extractor(args)
    if args.mode == "extract":
        extract_release(args, original, model)
    else:
        replay(args, original, model)


if __name__ == "__main__":
    main()
