"""Train one K1 BiGRU per roster on its 20 anchor blocks (the calibration base model).

Training mirrors C's experiment3/context_readout_20261129/train_bigru.py `fit`
(unbalanced sampler): standardise on supervised centres, ContextHead
(proj128+ReLU+Dropout0.2 -> BiGRU h64 -> centre -> Linear(128,5)), AdamW lr 1e-3,
wd 1e-4, batch 128, 30 epochs, seed 0, deterministic CPU kernels.

Outputs outputs/base/roster_RR.pt with state_dict, mean, std, anchor centre keys
and labels (the source pool for replay).
"""
import json
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import ANCHORS, BLOCK, OUT, ROOT, load_features  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
ContextHead = import_module("13_context_head").ContextHead
SEED, EPOCHS, BATCH = 0, 30, 128


def k1_rows(keys, pos, n_epochs):
    rows = []
    for rec, c in keys:
        n = n_epochs[rec]
        rows.append([pos[(rec, min(max(e, 0), n - 1))] for e in (c - 1, c, c + 1)])
    return np.asarray(rows)


def fit(x, y, seed=SEED):
    centers = x[:, 1]
    mean = centers.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(centers.std(axis=0, dtype=np.float64).astype(np.float32), 1e-6)
    xt = torch.from_numpy((x - mean) / std)
    yt = torch.tensor(y, dtype=torch.long)
    torch.manual_seed(seed)
    model = ContextHead(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(yt), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xt[ids]), yt[ids]).backward()
            opt.step()
    return model.eval(), mean, std


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = OUT / "base"
    out.mkdir(parents=True, exist_ok=True)
    x_all, pos, _ = load_features()
    labels = np.load(OUT / "prep" / "labels.npz")
    n_epochs = {r: len(labels[r]) for r in labels.files}
    anchors = pd.read_csv(ANCHORS)
    log = []
    for roster, blk in anchors.groupby("roster"):
        keys = [(b.record_id, e) for b in blk.itertuples() for e in range(b.first_epoch, b.first_epoch + BLOCK)
                if labels[b.record_id][e] >= 0]
        y = np.array([labels[r][e] for r, e in keys], dtype=np.int64)
        x = x_all[k1_rows(keys, pos, n_epochs)]
        model, mean, std = fit(x, y)
        counts = np.bincount(y, minlength=5)
        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                    "anchor_keys": keys, "anchor_y": y, "roster": int(roster),
                    "config": {"seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": 1e-3, "wd": 1e-4}},
                   out / f"roster_{int(roster):02d}.pt")
        log.append({"roster": int(roster), "n_centres": len(y), **{f"n_{s}": int(c) for s, c in
                    zip(("W", "N1", "N2", "N3", "REM"), counts)}, "missing_stages": ",".join(
                    s for s, c in zip(("W", "N1", "N2", "N3", "REM"), counts) if c == 0)})
        print(log[-1], flush=True)
    pd.DataFrame(log).to_csv(out / "base_models.csv", index=False)
    (out / "versions.json").write_text(json.dumps({"torch": torch.__version__, "numpy": np.__version__}))


if __name__ == "__main__":
    main()
