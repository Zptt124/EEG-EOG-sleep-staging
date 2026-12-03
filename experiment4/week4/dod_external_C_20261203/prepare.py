"""Inspect official DOD attributes and extract frozen EEG/EOG features without labels."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.signal import resample_poly

COHORTS = {"dodo": 55, "dodh": 25}
NO_CONSENSUS = "5d8e93a5-d26a-436d-bc2c-e9527dc92cbf"
EOG = ("signals/eog/EOG1", "signals/eog/EOG2")
DERIVATIONS = {"dodo": ("F4_O2", "O2_M1"), "dodh": ("F4_M1",)}


def records(archive, cohort):
    names = sorted(n for n in archive.namelist()
                   if PurePosixPath(n).parent == PurePosixPath(cohort)
                   and n.endswith(".h5")
                   and PurePosixPath(n).stem != NO_CONSENSUS)
    if len(names) != COHORTS[cohort] or len({Path(n).stem for n in names}) != len(names):
        raise ValueError(f"Unexpected official {cohort} record count")
    return names


def materialize(archive, name, path):
    path.parent.mkdir(exist_ok=True)
    size = archive.getinfo(name).file_size
    if path.is_file() and path.stat().st_size == size:
        return
    pending = path.with_suffix(".partial")
    with pending.open("wb") as target, archive.open(name) as source:
        shutil.copyfileobj(source, target, length=16 * 1024**2)
    if pending.stat().st_size != size:
        raise ValueError(f"Incomplete extraction for {path.name}")
    pending.replace(path)


def inspect(record, cohort):
    paths = tuple("signals/eeg/" + key for key in DERIVATIONS[cohort]) + EOG
    descriptors = {row["path"]: row for row in json.loads(record.attrs["description"])}
    for path in paths:
        descriptor = descriptors[path]
        if descriptor["fs"] != 250 or descriptor["unit"].lower() not in {"mv", "uv", "µv", "μv"}:
            raise ValueError(f"Unsupported acquisition description for {path}: {descriptor}")
        channel = path.rsplit("/", 1)[-1]
        electrode = {"EOG1":"e1", "EOG2":"e2"}.get(channel, channel.lower().replace("_", ""))
        if descriptor["source_path"].rsplit("/", 1)[-1].lower() != electrode:
            raise ValueError(f"Unexpected polarity or source for {path}: {descriptor}")
    lengths = [record[p].shape for p in paths]
    if any(len(shape) != 1 for shape in lengths) or len(set(lengths)) != 1:
        raise ValueError(f"Required signals have unequal shape: {lengths}")
    return paths, lengths[0][0]


def signals(record, cohort):
    paths, samples = inspect(record, cohort)
    epochs = samples // 7500
    eeg = sum(record[p][:epochs * 7500].astype(np.float64) for p in paths[:-2])
    left, right = (record[p][:epochs * 7500].astype(np.float64) for p in paths[-2:])
    raw = np.stack((eeg, left - right))
    raw = raw.reshape(2, epochs, 7500)
    valid = np.isfinite(raw).all(axis=(0, 2)) & (np.ptp(raw, axis=2) > 0).all(axis=0)
    raw[:, ~valid] = 0
    processed = resample_poly(raw.reshape(2, -1), 2, 5, axis=-1)
    return processed.reshape(2, epochs, 3000).transpose(1, 0, 2).astype(np.float32), valid


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("archived_adapter", path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--cohort", choices=COHORTS)
    for name in ("archive", "adapter", "vendor", "checkpoint"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if not args.audit:
        adapter = load_adapter(args.adapter)
        original, model = adapter.load_extractor(args)
    metadata = []
    for cohort in (args.cohort,) if args.cohort else COHORTS:
        with ZipFile(args.input / f"{cohort}.zip") as archive:
            for name in records(archive, cohort):
                record_id = Path(name).stem
                target = args.work / f"{cohort}_{record_id}.npz"
                if not args.audit and target.exists():
                    continue
                raw_path = args.work / "local_h5" / f"{cohort}_{record_id}.h5"
                materialize(archive, name, raw_path)
                with h5py.File(raw_path, "r") as record:
                    paths, samples = inspect(record, cohort)
                    ep = samples // 7500
                    annotation = record["hypnogram"]
                    if annotation.ndim != 1 or ep < annotation.shape[0] or (ep - annotation.shape[0]) % 2:
                        raise ValueError(f"Unsupported consensus timing for {cohort} {record_id}")
                    duration = record.attrs.get("duration")
                    if duration is not None and abs(float(duration) - samples/250) > 2:
                        raise ValueError(f"Signal length disagrees with 250 Hz duration for {record_id}")
                    metadata.append({
                        "cohort": cohort, "record": record_id, "samples": samples,
                        "root_attributes": sorted(record.attrs.keys()),
                        "hypnogram_nodes": {key: str(record[key].shape)
                                            for key in record if "hypno" in key.lower()
                                            and isinstance(record[key], h5py.Dataset)},
                        "signals": {row["path"]: row for row in json.loads(record.attrs["description"])
                                    if row["path"] in paths},
                    })
                    if not args.audit:
                        raw, valid = signals(record, cohort)
                        x = adapter.extract(original, model, raw)
                        pending = target.with_suffix(".tmp.npz")
                        np.savez(pending, x=x, valid=valid)
                        pending.replace(target)
                print(cohort, len(metadata), "records inspected", flush=True)
    if args.audit:
        target = args.work / ("blind_metadata_" + (args.cohort or "all") + ".json")
        target.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
