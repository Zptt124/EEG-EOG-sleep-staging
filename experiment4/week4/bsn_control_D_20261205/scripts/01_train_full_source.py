"""D 本机重训 C 的全标签 K1 起点（seed 0–4），并与 C 归档的 checkpoint SHA-256 比对。

训练逻辑逐行沿用 C 的 experiment4/week4/full_source_C_20261202/train.py（main 820312277e），只改了输入路径：
  共享特征缓存 W6_D_main30k_l10_12_v01（index/eeg/eog 的 SHA 与 C 的 inputs.json 相同）、
  split_subjects.csv（main manifests，SHA 1420db02…）、people.csv（A 分支 feat/a-w4-anchor c77728f）。
不论 SHA 是否一致都保留模型；是否可用由 03 号脚本的逐晚复现门槛决定。
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bsn_common import V, W6, OUT_BIG  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
C_SHA = {0: "c3aa1b417d7e8354d0c055a2d7a1c125d065ef7ec262093451044ba7eb628a45",
         1: "d4a2af0ea2af41f771db82efc0479692a7536efeb485054b2be83a9db3de0ead",
         2: "e617a90b5ce0df8e5cd8ac2577b609860bafa1e2bd1b2885be331b9ffdaa05e5",
         3: "f723636fcbe9657457eca2bf7283e51550662aaf8406627d16bb9215580a289f",
         4: "b90e40c16a5436b7b7ea480e2aea77f5fa4e701be9470887334dad2ace20dc1a"}


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_BIG / "full_source_heads"))
    a = ap.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        fail("set CUBLAS_WORKSPACE_CONFIG=:4096:8 (as in C's run) before training")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(W6 / "index.csv")
    features = np.concatenate([np.load(W6 / f"{m}_std.npy", mmap_mode="r") for m in ("eeg", "eog")], axis=1)
    split = pd.read_csv(HERE / "inputs/split_subjects.csv")
    people = pd.read_csv(HERE / "inputs/people.csv")
    development = set(people.loc[people.role.isin(["pretrain_eval8", "dev8"]), "subject_id"])
    allowed = set(split.loc[split.split == "train", "subject_id"]) - development
    test = set(split.loc[split.split == "test", "subject_id"])
    if len(development) != 16 or len(allowed) != 46 or len(test) != 16 or allowed & test:
        fail(f"unexpected split counts: {len(development)}, {len(allowed)}, {len(test)}")
    rows, labels = [], []
    for record, group in index[index.subject_id.isin(allowed)].groupby("record_id", sort=True):
        group = group.sort_values("epoch_index")
        positions = dict(zip(group.epoch_index, group.index))
        for epoch, y in zip(group.epoch_index, group.y_true):
            if y < 0:
                continue
            row = positions[epoch]
            rows.append([positions.get(epoch - 1, row), row, positions.get(epoch + 1, row)])
            labels.append(y)
    print(f"{len(allowed)} people, {len(labels)} scored centres (C: 46 people, 112,626)", flush=True)
    if len(labels) != 112626:
        fail("scored-centre count differs from C's 112,626")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    x = features[np.asarray(rows)]
    mean = x[:, 1].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x[:, 1].std(axis=0, dtype=np.float64).astype(np.float32), 1e-6)
    x = torch.from_numpy((x - mean) / std).to(device)
    y = torch.tensor(labels, device=device)
    receipt = {}
    for seed in SEEDS:
        path = out / f"seed_{seed}.pt"
        if not path.exists():
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            model = V.ContextHead(384).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
            for epoch in range(30):
                total = torch.zeros((), device=device)
                for batch in torch.randperm(len(y), generator=rng).split(128):
                    ids = batch.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model.out(model.gru(model.proj(x[ids]))[0][:, 1]), y[ids])
                    loss.backward()
                    opt.step()
                    total += loss.detach() * len(batch)
                if epoch == 0 or (epoch + 1) % 5 == 0:
                    print(f"seed {seed} epoch {epoch + 1}/30 loss {total.item() / len(y):.6f}", flush=True)
            tmp = path.with_suffix(".tmp")
            torch.save(dict(state_dict=model.cpu().state_dict(), mean=mean, std=std), tmp)
            tmp.replace(path)
        s = sha(path)
        receipt[seed] = dict(sha256=s, c_sha256=C_SHA[seed], identical=s == C_SHA[seed])
        print(f"seed {seed}: sha {s[:12]}… identical_to_C={s == C_SHA[seed]}", flush=True)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
