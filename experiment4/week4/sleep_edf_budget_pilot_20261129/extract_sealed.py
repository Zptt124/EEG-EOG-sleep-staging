"""Fetch and extract the pre-registered 16-person Sleep-EDF test split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen

import mne
import numpy as np
import torch

from inputs import locked, read, sha
from run import HERE, git, json_out, npz_out

DATA_SOURCE = "https://physionet.org/content/sleep-edfx/1.0.0/"
MIRRORS = ("https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/",
           "https://physionet.org/files/sleep-edfx/1.0.0/")
CHANNELS = ("EEG Fpz-Cz", "EOG horizontal")


def fetch(name, raw, checksum):
    path = raw / name
    if path.exists() and sha(path) == checksum:
        return
    error = None
    partial = path.with_suffix(".partial")
    for mirror in MIRRORS * 2:
        try:
            with urlopen(mirror + "sleep-cassette/" + name, timeout=90) as source, partial.open("wb") as dest:
                shutil.copyfileobj(source, dest, 1 << 20)
            locked(partial, checksum)
            partial.replace(path)
            return
        except (OSError, AssertionError) as exc:
            error = exc
    raise RuntimeError(f"Could not download or verify {name}") from error


def read_record(pre, psg, hyp):
    with psg.open("rb") as f, hyp.open("rb") as g:
        assert f.read(184)[168:184] == g.read(184)[168:184], psg.name
    grid = pre.build_epoch_grid(mne.read_annotations(hyp))
    sleep = np.flatnonzero(np.isin(grid, list(pre.SLEEP_STAGES)))
    assert len(sleep), psg.name
    lower = max(int(sleep[0]) - pre.MARGIN_EPOCHS, 0)
    upper = min(int(sleep[-1]) + pre.MARGIN_EPOCHS + 1, len(grid))
    raw = mne.io.read_raw_edf(psg, include=list(CHANNELS), preload=False, verbose="ERROR")
    try:
        assert raw.info["sfreq"] == 100 and set(raw.ch_names) == set(CHANNELS)
        length = raw.n_times // 3000
        center = np.array([e for e in range(lower, min(upper, length)) if grid[e] in pre.LABEL_MAP])
        assert len(center) > 0
        truth = np.array([pre.LABEL_MAP[grid[e]] for e in center], np.int64)
        contexts = np.clip(center[:, None] + np.arange(-1, 2), 0, length - 1)
        selected = np.unique(contexts)
        start, end = int(selected[0]), int(selected[-1]) + 1
        sig = raw.get_data(picks=list(CHANNELS), start=start * 3000, stop=end * 3000)
        sig = (sig * 1e6).astype(np.float32).reshape(2, -1, 3000).transpose(1, 0, 2)
        return center, truth, np.searchsorted(selected, contexts), sig[selected - start], selected, length
    finally:
        raw.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fetch-only", action="store_true")
    a = p.parse_args()
    commit = git("log", "-1", "--format=%H", "--", "sealed_sleep_edf_protocol.json")
    assert commit and not git("diff", commit, "--", "sealed_sleep_edf_protocol.json")
    import json
    protocol_path = HERE / "sealed_sleep_edf_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifests = HERE.parents[2] / "manifests"
    split = read(locked(manifests / "split_subjects.csv", protocol["split_sha256"]))
    subjects = sorted(r["subject_id"] for r in split if r["split"] == "test")
    assert len(subjects) == 16
    records = sorted((r for r in read(locked(manifests / "dataset_manifest.csv", protocol["manifest_sha256"]))
                      if r["subject_id"] in subjects), key=lambda r: r["record_id"])
    assert len(records) == 31 and sorted({r["subject_id"] for r in records}) == subjects
    raw = a.output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    sums = locked(a.root / "output/budget_unlabeled_window_c_20261128/source/SHA256SUMS.txt", protocol["raw_checksums_sha256"])
    checks = {name.removeprefix("sleep-cassette/"): digest for digest, name in
              map(str.split, sums.read_text(encoding="utf-8").splitlines()) if name.startswith("sleep-cassette/")}
    files = [r[k] for r in records for k in ("psg_file", "hyp_file")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda name: fetch(name, raw, checks[name]), files))
    print(f"Verified {len(files)} Sleep-EDF files ({len(records)} nights)", flush=True)
    json_out(a.output / "source_receipt.json", dict(source=DATA_SOURCE, preregistration_commit=commit,
             file_sha256={f: checks[f] for f in files}, subjects=len(subjects), nights=len(records)), lock=True)
    if a.fetch_only:
        return

    locked(a.root / "output/sleep_edf_budget_pilot_20261129/blocks.csv", protocol["training_blocks_sha256"])
    prep = a.root / "tmp/github-budget-followups-20261128/scripts"
    extraction = a.root / "tmp/github-c-isruc-20261129/experiment4/week4/cd_context_20261129/isruc_preflight"
    locked(prep / "04_preprocess.py", protocol["preprocess_sha256"])
    locked(extraction / "extract_09.py", protocol["extractor_adapter_sha256"])
    sys.path[:0] = [str(prep), str(extraction)]
    pre, adapter = import_module("04_preprocess"), import_module("extract_09")
    a.archive = a.root / "tmp/github-archived-extractor-76779eac"
    a.vendor = a.root / "experiment3/vendor/EEGDM"
    a.checkpoint = a.root / "output/budget_external_ying/ckpt_step30000.pt"
    torch.set_num_threads(2)
    original, model = adapter.load_extractor(a)
    encoded = a.output / "encoded"
    encoded.mkdir(exist_ok=True)
    provenance = sha(protocol_path)
    for i, r in enumerate(records, 1):
        rec = r["record_id"]
        dest = encoded / f"{rec}.npz"
        identity = dict(protocol_sha256=provenance, psg_sha256=checks[r["psg_file"]],
                        hyp_sha256=checks[r["hyp_file"]])
        if not dest.exists():
            center, truth, windows, signals, epochs, length = read_record(pre, raw / r["psg_file"], raw / r["hyp_file"])
            x = adapter.extract(original, model, signals)
            npz_out(dest, x=x, center=center, truth=truth, windows=windows, epochs=epochs, length=length, **identity)
        with np.load(dest, allow_pickle=False) as z:
            assert all(z[k].item() == v for k, v in identity.items())
            assert np.array_equal(z["epochs"][z["windows"]], np.clip(z["center"][:, None] + np.arange(-1, 2), 0, z["length"] - 1))
            assert np.isfinite(z["x"]).all() and z["x"].shape == (len(z["epochs"]), 384)
        print(f"Encoded {i}/{len(records)} {rec}", flush=True)
    json_out(a.output / "feature_receipt.json", dict(protocol_sha256=provenance, checkpoint_sha256=adapter.CHECKPOINT_SHA,
             record_sha256={r["record_id"]: sha(encoded / f"{r['record_id']}.npz") for r in records}), lock=True)


if __name__ == "__main__":
    main()
