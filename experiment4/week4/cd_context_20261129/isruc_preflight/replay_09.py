"""Replay three frozen Sleep-EDF training cache rows with archived extractor 09."""

import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "vendor", "cache", "processed", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--git", default="git", help="Use git.exe inside WSL for a Windows worktree")
    args = parser.parse_args()
    git_path = str(args.archive)
    if args.git == "git.exe":
        git_path = subprocess.check_output(["wslpath", "-w", str(args.archive.resolve())], text=True).strip()
    git = [args.git, "-C", git_path]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if not commit.startswith("76779eac"):
        raise ValueError(f"Wrong extractor archive: {commit}")
    src = args.archive / "experiment4/week4/src"
    names = ("09_extract_shared_cache.py", "04_extract_features.py", "w4d_common.py", "w4d_model.py")
    for name in names:
        if (src / name).read_bytes().replace(b"\r\n", b"\n") != subprocess.check_output(
                [*git, "show", f"{commit}:experiment4/week4/src/{name}"]):
            raise ValueError(f"Extractor differs from archive: {name}")
    os.environ["EEGDM_VENDOR"] = str(args.vendor.resolve())
    sys.path.insert(0, str(src.resolve()))
    archive = importlib.import_module("09_extract_shared_cache")
    cfg = json.loads((args.cache / "features_info.json").read_text())
    ckpt_sha = sha(args.checkpoint)
    if ckpt_sha != archive.DEFAULT_CKPT_SHA or ckpt_sha != cfg["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from the archived 30k EMA checkpoint")
    index = args.cache / "index.csv"
    if sha(index) != cfg["index_sha256"]:
        raise ValueError("Historical index SHA-256 differs")
    with index.open(newline="", encoding="utf-8-sig") as handle:
        train = sorted((row["record_id"], int(row["epoch_index"]), i)
                       for i, row in enumerate(csv.DictReader(handle)) if row["split"] == "train")
    chosen = [train[pos] for pos in (0, (len(train) - 1) // 2, len(train) - 1)]
    arrays = []
    for name in ("eeg_std", "eog_std"):
        path = args.cache / f"{name}.npy"
        if sha(path) != cfg["files"][name]["sha256"]:
            raise ValueError(f"Historical array SHA-256 differs: {name}")
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, checkpoint, opts = archive.X.load_model(args.checkpoint, "ema_model")
    if checkpoint["step"] != 30000 or model.window_sec != 5 or len(model.layers) != 12 or model.d_model != 64:
        raise ValueError("Unexpected archived checkpoint configuration")
    if opts != dict(self_cond_layer=0, self_cond_pool="mean", cross_modal="none"):
        raise ValueError("Unexpected conditioning options")
    model = model.cuda()
    samples = []
    for record, epoch, index_row in chosen:
        path = args.processed / f"{record}.npz"
        with np.load(path, allow_pickle=False) as data:
            indices = data["epoch_index"]
            match = np.flatnonzero(indices == epoch)
            if len(match) != 1:
                raise ValueError(f"Missing or ambiguous epoch: {record}:{epoch}")
            # Use 09's default 32-epoch batches, including record-tail behavior.
            row = int(match[0])
            first = row // 32 * 32
            batch = data["signal"][first:first + 32]
        if batch.dtype != np.float32 or batch.shape[1:] != (2, 3000) or not np.isfinite(batch).all():
            raise ValueError(f"Invalid input signals: {record}:{epoch}")
        vectors = []
        for mod in ("eeg", "eog"):
            i = archive.C.MODALITIES[mod]
            x = archive.C.transform_uv(batch[:, i])
            a, _ = archive.X.gate_activations(model, torch.from_numpy(x[:, None, :]).cuda(), i,
                                                archive.X.DIFFUSION_T)
            sd, _ = archive.X.pooled(a, archive.POOL_SEC)
            vectors.append(sd[row - first, 576:768].cpu().numpy())
        got = np.concatenate(vectors)
        ref = np.concatenate([array[index_row] for array in arrays])
        if got.dtype != np.float32 or ref.dtype != np.float32 or got.shape != ref.shape or got.shape != (384,):
            raise ValueError(f"Unexpected feature dtype or shape: {record}:{epoch}")
        if not np.isfinite(got).all() or not np.isfinite(ref).all():
            raise ValueError(f"Nonfinite feature: {record}:{epoch}")
        error = np.abs(got.astype(np.float64) - ref)
        over = int(np.count_nonzero(error > 1e-5 + 1e-4 * np.abs(ref.astype(np.float64))))
        sample = dict(record_id=record, epoch_index=epoch, cache_row=index_row, input_sha256=sha(path),
                      feature_sha256=hashlib.sha256(got.tobytes()).hexdigest(),
                      reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                      bitwise_equal=got.tobytes() == ref.tobytes(), max_abs_error=float(error.max()),
                      dimensions_over_tolerance=over)
        samples.append(sample)
        print(sample, flush=True)
    passed = all(not sample["dimensions_over_tolerance"] for sample in samples)
    receipt = dict(passed=passed, scope="Sleep-EDF training cache only", archive_commit=commit,
                   source_sha256={name: sha(src / name) for name in names}, checkpoint_sha256=ckpt_sha,
                   historical_index_sha256=cfg["index_sha256"], cache_info_sha256=sha(args.cache / "features_info.json"),
                   shape=[3, 384], dtype="float32", atol=1e-5, rtol=1e-4, torch=torch.__version__,
                   numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                   script_sha256=sha(Path(__file__)), samples=samples)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise SystemExit("Historical replay exceeds the proposed tolerance")


if __name__ == "__main__":
    main()
