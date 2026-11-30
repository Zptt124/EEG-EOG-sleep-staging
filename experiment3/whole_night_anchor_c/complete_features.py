"""Fill the A v02 evaluation windows with the existing frozen EEG/EOG extractor."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
import sys

from verify_handoff import A, PHYS, ROOT, RUN, W6, read, sha

sys.path.insert(0, str(ROOT / "experiment3/window_budget_c_20261128"))
from download import MANIFEST, OUT, get_file
from extract import CHANNELS, extract_epochs, w4

import mne
import numpy as np
import torch


def main():
    target = RUN / "window_features"
    target.mkdir(exist_ok=True)
    checkpoint = ROOT / "output/budget_external_ying/ckpt_step30000.pt"
    info = json.loads((W6 / "features_info.json").read_text())
    assert sha(checkpoint) == info["checkpoint_sha256"]
    index = {(row["record_id"], int(row["epoch_index"])): i
             for i, row in enumerate(read(W6 / "index.csv"))}
    with np.load(PHYS, allow_pickle=False) as cache:
        lengths = dict(zip(cache["psg_record"], cache["psg_length"]))
        keys = set(zip(cache["feature_record"], cache["feature_epoch"])) | index.keys()
    missing = {}
    for row in read(A / "night_masks.csv"):
        if row["night_source"] != "evaluator":
            continue
        rec = row["record_id"]
        missing[rec] = [e for e in range(max(0, int(row["window_first"]) - 1),
                                        min(lengths[rec], int(row["window_end"]) + 1))
                        if (rec, e) not in keys]
    missing = {rec: epochs for rec, epochs in missing.items() if epochs}
    print(f"{sum(map(len, missing.values()))} missing feature rows in {len(missing)} nights", flush=True)
    manifest = {row["record_id"]: row["psg_file"] for row in read(MANIFEST)}
    checksums = dict((name, digest) for digest, name in
                     (line.split() for line in (OUT / "source/SHA256SUMS.txt").read_text().splitlines()))

    def fetch(rec):
        name = manifest[rec]
        path = OUT / "source/raw" / name
        relative = "sleep-cassette/" + name
        get_file(relative, path, checksums[relative])
        return path

    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    arrays = [np.load(W6 / f"{name}.npy", mmap_mode="r") for name in ("eeg_std", "eog_std")]
    model, _, _ = w4.load_model(checkpoint, "ema_model")
    model = model.cuda()
    for layer in model.layers:
        layer.layer.kernel.forward = lru_cache(maxsize=2)(layer.layer.kernel.forward)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {rec: pool.submit(fetch, rec) for rec in missing}
        for rec, epochs in missing.items():
            raw = mne.io.read_raw_edf(jobs[rec].result(), include=list(CHANNELS), preload=False, verbose="ERROR")
            with raw:
                assert raw.info["sfreq"] == 100 and raw.n_times // 3000 == lengths[rec]
                shared = sorted(e for r, e in index if r == rec)
                check = [shared[i] for i in (0, len(shared) // 2, len(shared) - 1)]
                order = sorted(set(epochs + check))
                with torch.inference_mode():
                    values = dict(zip(order, extract_epochs(model, raw, order)))
            reference = np.stack([np.concatenate([a[index[rec, e]] for a in arrays]) for e in check])
            actual = np.stack([values[e] for e in check])
            np.testing.assert_allclose(actual, reference, atol=2e-4, rtol=5e-3)
            file = target / f"{rec}.npz"
            temp = file.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, epoch=epochs, x=np.stack([values[e] for e in epochs]),
                                    overlap=len(check), max_abs=np.max(np.abs(reference - actual)))
            os.replace(temp, file)
            print(f"{rec} {len(epochs)} rows {sha(file)}", flush=True)


if __name__ == "__main__":
    main()
