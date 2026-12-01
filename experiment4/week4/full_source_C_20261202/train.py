"""Fit the locked full-source K1 classifier heads."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from common import OUT, ROOT, V, load_source, save_json

SEEDS = (0, 1, 2, 3, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    index, features, _ = load_source()
    split = pd.read_csv(ROOT / "tmp/github-d-selection-supplement-20261129/manifests/split_subjects.csv")
    people = pd.read_csv(ROOT / "output/whole_night_anchor_c_20261201/a_v03/experimentA/w4_anchor_20261130/people.csv")
    development = set(people.loc[people.role.isin(["pretrain_eval8", "dev8"]), "subject_id"])
    allowed = set(split.loc[split.split == "train", "subject_id"]) - development
    test = set(split.loc[split.split == "test", "subject_id"])
    if len(development) != 16 or len(allowed) != 46 or len(test) != 16 or allowed & test:
        raise ValueError(f"Unexpected split counts: {len(development)}, {len(allowed)}, {len(test)}")
    rows, labels, nights = [], [], []
    for record, group in index[index.subject_id.isin(allowed)].groupby("record_id", sort=True):
        group = group.sort_values("epoch_index")
        positions = dict(zip(group.epoch_index, group.index))
        for epoch, y in zip(group.epoch_index, group.y_true):
            if y < 0:
                continue
            row = positions[epoch]
            rows.append([positions.get(epoch - 1, row), row, positions.get(epoch + 1, row)])
            labels.append(y)
        nights.append({"record": record, "subject": group.subject_id.iloc[0], "labels": int((group.y_true >= 0).sum())})
    if set(x["subject"] for x in nights) != allowed or any(y not in range(5) for y in labels):
        raise ValueError("Incomplete or invalid training input")
    audit = dict(subjects=sorted(allowed), development=sorted(development), test=sorted(test),
                 nights=nights, n_labels=len(labels), class_counts=np.bincount(labels, minlength=5).tolist(),
                 seeds=list(SEEDS), epochs=30, batch_size=128, optimizer="AdamW", lr=.001, weight_decay=.0001)
    save_json(OUT / "source_pool.json", audit)
    print(f"{len(allowed)} people, {len(nights)} nights, {len(labels)} scored centres", flush=True)
    if args.audit_only:
        return
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    x = features[np.asarray(rows)]
    mean = x[:, 1].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x[:, 1].std(axis=0, dtype=np.float64).astype(np.float32), 1e-6)
    x = torch.from_numpy((x - mean) / std).to(device)
    y = torch.tensor(labels, device=device)
    for seed in args.seeds:
        if seed not in SEEDS:
            raise ValueError("Unregistered seed")
        path = OUT / f"seed_{seed}.pt"
        if path.exists():
            continue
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
                print(f"seed {seed} epoch {epoch + 1}/30 loss {total.item()/len(y):.6f}", flush=True)
        temp = path.with_suffix(".tmp")
        torch.save(dict(state_dict=model.cpu().state_dict(), mean=mean, std=std), temp)
        temp.replace(path)


if __name__ == "__main__":
    main()
