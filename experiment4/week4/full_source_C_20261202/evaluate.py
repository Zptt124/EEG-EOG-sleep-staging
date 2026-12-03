"""Replay the frozen D2/D3 schemes with each full-source head and the low-label reference."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import ASSETS, D, FEATURES, OUT, ROSTERS, V, load_source

spec = importlib.util.spec_from_file_location("d_replay", D / "11_kmeans3_perclass.py")
DR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DR)
CLASSES = ["W", "N1", "N2", "N3", "REM"]


def starts_table(records, nights, bases):
    selection, counts = [], []
    for roster in ROSTERS:
        base = bases[roster]
        mean, std = [np.asarray(base[k], np.float32) for k in ("mean", "std")]
        for night_index, record in enumerate(records):
            x, y, lo = nights[record]
            size = len(y)
            cuts = [0, size // 3, 2 * size // 3, size]
            thirds = [[np.arange(s, s + 20) for s in range(cuts[t], cuts[t + 1] - 19, 5)] for t in range(3)]
            z = V.l2((x[lo:lo + size] - mean) / std)
            d3, starts = DR.greedy(thirds, lambda ids: DR.union_cov(z, ids, size))
            rng = np.random.default_rng(np.random.SeedSequence([20261201, 7, roster, night_index]))
            for arm, sample, ids, first in [("D3", 0, d3, starts)] + [
                ("D2", sample, np.concatenate(blocks), [b[0] for b in blocks])
                for sample, blocks in (
                    (i, [third[rng.integers(len(third))] for third in thirds]) for i in range(40)
                )
            ]:
                selection.append(dict(roster=roster, record=record, arm=arm, sample=sample,
                                      starts=";".join(str(s + lo) for s in first), length=20))
                counts.append([roster, record, arm, *np.bincount(y[ids], minlength=5)])
    archive = pd.read_csv(D.parent / "d_extract/experiment4/week4/selfcal_pilot_D_20261201/results/budget_shape/label_counts.csv")
    archive = archive[archive.arm.isin(["D2", "D3"])].reset_index(drop=True)
    actual = pd.DataFrame(counts, columns=["roster", "record", "arm"] + CLASSES)
    if not archive.equals(actual):
        raise ValueError("D2/D3 stage counts disagree with the archived schemes")
    print(f"Reproduced archived stage counts for all {len(actual)} schemes", flush=True)
    return pd.DataFrame(selection)


def verify_starts(local, reference):
    order = ["roster", "record", "arm", "sample"]
    remote = pd.read_csv(reference)
    remote = remote[remote.arm.isin(["D2", "D3"])][local.columns]
    if not local.sort_values(order).reset_index(drop=True).equals(remote.sort_values(order).reset_index(drop=True)):
        raise ValueError("Frozen D and C block positions differ")
    print(f"Verified all {len(local)} D2/D3 block positions against D", flush=True)


def write_results(model, normalizer, nights, records, schemes, replay, fit, model_id, roster):
    mean, std = normalizer
    w0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], dim=1)
    add_bias = lambda h: torch.cat([h, torch.ones(len(h), 1)], dim=1)
    replay_x, replay_y = replay
    replay_h = add_bias(V.hidden(model, mean, std, replay_x)).view(200, -1, 129).cuda()
    initial = w0.cuda()
    rows = []
    prepared = []
    for record in records:
        x, y, lo = nights[record]
        centers = np.arange(lo, lo + len(y))
        h = add_bias(V.hidden(model, mean, std, x[V.k1(len(x))[centers]]))
        inds = np.array([np.concatenate([np.arange(s - lo, s - lo + 20)
                                         for s in st]) for st in schemes[roster, record]])
        prepared.append((record, y, h, inds))
    fitted = []
    for start in range(0, len(prepared), 10):
        group = prepared[start:start + 10]
        hh = torch.cat([h[inds] for _, _, h, inds in group]).cuda()
        yy = torch.from_numpy(np.concatenate([y[inds] for _, y, _, inds in group])).cuda()
        fitted.extend(fit(initial, hh, yy, replay_h, replay_y).cpu().split(41))
    for (record, y, h, inds), weights in zip(prepared, fitted, strict=True):
        with torch.no_grad():
            pred = torch.einsum("nd,bkd->bnk", h, weights.cpu()).argmax(-1).numpy()
            zero = (h @ w0.T).argmax(1).numpy()[None]
        own = np.ones(pred.shape, bool)
        np.put_along_axis(own, inds, False, axis=1)
        far = np.ones_like(own)
        for i, block in enumerate(inds):
            for lo_hi in block.reshape(3, 20):
                far[i, max(0, lo_hi[0] - 30):lo_hi[-1] + 31] = False
        common = far[0] & far[1:]
        if not common.any(axis=1).all():
            raise ValueError("Empty primary mask")
        onehot = np.eye(5, dtype=np.float32)[y]
        f_abs = DR.cm_f1(pred, onehot, own)[1]
        f_zero = DR.cm_f1(zero, onehot, np.ones((1, len(y)), bool))[1][0]
        f_cover = DR.cm_f1(np.broadcast_to(pred[0], pred[1:].shape), onehot, common)[1]
        f_random = DR.cm_f1(pred[1:], onehot, common)[1]
        delta = (f_cover - f_random).mean(0)
        row = dict(model=model_id, roster=roster, record=record, delta15=float(delta.mean()),
                   common_epochs=float(np.median(common.sum(1))))
        for arm, f1 in dict(zero=f_zero, D2=f_abs[1:].mean(0), D3=f_abs[0], delta=delta).items():
            row[arm] = float(f1.mean())
            row.update({f"{arm}_{c}": f for c, f in zip(CLASSES, f1)})
        rows.append(row)
    dest = OUT / f"eval_{model_id}_r{roster:02}.csv"
    temp = dest.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    os.replace(temp, dest)
    print(f"{model_id} roster {roster:02}: {len(records)} nights", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--roster", type=int, choices=ROSTERS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    engine = OUT / "d_lock/04_calibrate.py"
    assert hashlib.file_digest(engine.open("rb"), "sha256").hexdigest() == "918f205bc7492dc2c59b31e0e1e959e7bfa550e6e" "dd969c72c4c32fdf21d0a4b"
    cal, _ = V.load_engine(str(engine))

    def fit(initial, h, y, rh, ry):
        return cal(initial, h, y, torch.ones_like(y, dtype=torch.bool), rh, ry,
                   .003, 1., .1, .1, [200])[200]

    records = sorted((D / "dev50_records.txt").read_text().split())
    nights = {}
    for record in records:
        with np.load(FEATURES / f"{record}.npz", allow_pickle=False) as f:
            lo, hi = f["window"]
            nights[record] = (f["raw"], f["labels"][lo:hi].astype(np.int64), int(lo))
    assert len(records) == 50 and sum(len(data[1]) for data in nights.values()) == 45723
    bases = {r: torch.load(ASSETS / f"base_models/base/roster_{r:02}.pt", weights_only=False) for r in ROSTERS}
    selection_file = OUT / "selections.csv"
    if selection_file.exists():
        selection = pd.read_csv(selection_file)
    else:
        selection = starts_table(records, nights, bases)
        selection.to_csv(selection_file, index=False)
    if args.reference:
        verify_starts(selection, args.reference)
    if args.model == "audit":
        return
    schemes = {(r, n): [[int(x) for x in st.split(";")] for st in g.sort_values(["arm", "sample"], ascending=[False, True]).starts]
               for (r, n), g in selection.groupby(["roster", "record"])}
    _, x_source, pos = load_source()
    replay_table = pd.read_csv(ASSETS / "replay_index.csv.gz")
    for r in ([args.roster] if args.roster else ROSTERS):
        src = replay_table[(replay_table.roster == r) & (replay_table.step < 200)].sort_values(["step", "slot"])
        indices = np.asarray([[pos.get((rec, e), pos[(rec, center)]) for e in (center - 1, center, center + 1)]
                              for rec, center in zip(src.record_id, src.epoch_index)])
        replay = x_source[indices], torch.tensor(src.stage.to_numpy(), device="cuda").view(200, -1)
        ids = ["low", "0", "1", "2", "3", "4"] if args.model == "all" else [args.model]
        for model_id in ids:
            if (OUT / f"eval_{model_id}_r{r:02}.csv").exists():
                continue
            base = bases[r] if model_id == "low" else torch.load(OUT / f"seed_{model_id}.pt", weights_only=False)
            model = V.ContextHead(384).eval()
            model.load_state_dict(base["state_dict"])
            write_results(model, [np.asarray(base[k], np.float32) for k in ("mean", "std")],
                          nights, records, schemes, replay, fit, model_id, r)


if __name__ == "__main__":
    main()
