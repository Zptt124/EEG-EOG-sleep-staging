"""Run and score the frozen four-strategy replay after blind input validation."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from prepare import COHORTS, records
import h5py
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "strong_kmeans_C_20261202"))
sys.path.insert(0, str(HERE.parent / "strong_layout_C_20261203"))
from inputs import ASSETS, D, DR, OUT, ROSTERS, V, digest, load_source
from score import PAIRS, matrices, scores


def select(x, valid, roster, cohort, index, base):
    n = len(valid)
    single = [s for s in range(0, n - 59, 10) if valid[s:s+60].all()]
    cuts = [0, n // 3, 2 * n // 3, n]
    thirds = [[np.arange(s, s+20) for s in range(lo, hi-19, 5) if valid[s:s+20].all()]
              for lo, hi in zip(cuts, cuts[1:])]
    if not single or not all(thirds):
        return None
    z = V.l2((x - np.asarray(base["mean"], np.float32)) / np.asarray(base["std"], np.float32))
    similarity = z @ z.T

    def coverage(indices):
        keep = valid.copy()
        keep[indices] = False
        return similarity[np.ix_(keep, indices)].max(1).mean() if keep.any() else 0.

    b = max(range(len(single)), key=lambda i: coverage(np.arange(single[i], single[i]+60)))
    _, greedy = DR.greedy(thirds, coverage)
    rng = np.random.default_rng(np.random.SeedSequence([20261203, cohort, index, roster]))
    intervals = [[(s, s+60)] for s in single]
    intervals += [[(int(s[0]), int(s[-1])+1) for s in (t[rng.integers(len(t))] for t in thirds)]
                  for _ in range(40)]
    intervals += [[(s, s+20) for s in greedy]]
    return intervals, b, len(single)


def score(y, pred, intervals, b, n):
    # The zero-shot prediction is the last row and uses the same scored epochs.
    prefix = np.zeros((len(pred), len(y)+1, 25), np.int32)
    np.cumsum(y[None, :, None]*5 + pred[:, :, None] == np.arange(25), axis=1,
              dtype=prefix.dtype, out=prefix[:, 1:])
    blocks = np.asarray([spans+[spans[-1]]*(3-len(spans)) for spans in intervals] + [[(0,0)]*3])
    aa = np.repeat(np.arange(n), 40)
    cc = np.tile(np.arange(n, n+40), n)
    indices = [aa, np.full_like(aa, b), cc, np.full_like(aa, n+40)]
    out = {}
    for margin in (0, 30):
        cm = matrices(prefix, blocks, indices, range(4), margin)
        # Repeat the zero-shot prefix across existing placement IDs to reuse interval algebra.
        zero_cm = matrices(np.broadcast_to(prefix[-1:], prefix.shape), blocks, indices, range(4), margin)
        cm = np.concatenate((cm, zero_cm[:, :1]), axis=1)
        out[str(margin)] = scores(cm)[0]
    for name, (first, second) in PAIRS.items():
        ii = np.unique(np.stack((indices[first], indices[second]), axis=1), axis=0).T
        out[name] = scores(matrices(prefix, blocks, ii, (0,1), 30))[0]
    out["own"] = [scores(matrices(prefix, blocks, [ids], (0,), 0))[0]["macro"][0]
                  for ids in (np.arange(n), np.array([b]), np.arange(n,n+40), np.array([n+40]))]
    y_selected = [np.concatenate([y[lo:hi] for lo,hi in spans]) for spans in intervals]
    stage = np.asarray([np.bincount(labels[labels>=0], minlength=5) for labels in y_selected])
    out["label_counts"] = [stage[ix].tolist()
                           for ix in (np.arange(n), [b], np.arange(n,n+40), [n+40])]
    out["stage_exists"] = np.bincount(y[y >= 0], minlength=5).astype(bool).tolist()
    return out


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    assert lock["score_authorized"] is True
    assert all(digest(Path(path)) == expected for path, expected in lock["files"].items())
    torch.set_num_threads(4)
    data = {}
    for ci, cohort in enumerate(COHORTS):
        with ZipFile(args.input/f"{cohort}.zip") as archive:
            for index, h5 in enumerate(records(archive, cohort)):
                rec = f"{cohort}_{Path(h5).stem}"
                with np.load(args.work/f"{rec}.npz") as f:
                    data[rec] = (ci, index, h5, f["x"], f["valid"])
    schemes = {}
    for roster in ROSTERS:
        base = torch.load(ASSETS/f"base_models/base/roster_{roster:02}.pt", weights_only=False)
        schemes[roster] = {rec: select(x, valid, roster, ci, index, base)
                           for rec, (ci,index,_,x,valid) in data.items()}
    write(args.work/"selected_before_labels.json", schemes)
    reference = {}
    for rec, (_,_,_,_,valid) in data.items():
        if schemes[ROSTERS[0]][rec] is None:
            continue
        with h5py.File(args.work/"local_h5"/f"{rec}.h5","r") as record:
            labels = record[lock["hypnogram_path"]][:]
        if labels.ndim != 1 or not np.isin(labels, np.arange(-1,5)).all():
            raise ValueError(f"Unexpected consensus coding or length for {rec}")
        difference = len(valid) - len(labels)
        if difference < 0 or difference % 2:
            raise ValueError(f"Cannot align consensus with the official symmetric padding rule: {rec}")
        labels = np.pad(labels, difference // 2, constant_values=-1)
        reference[rec] = np.where(valid, labels, -1).astype(np.int64)
    idx, source, pos = load_source()
    replay = pd.read_csv(ASSETS/"replay_index.csv.gz")
    engine,_ = V.load_engine(str(D/"04_calibrate.py"))
    for roster in ROSTERS:
        src = replay[(replay.roster==roster)&(replay.step<200)].sort_values(["step","slot"])
        ids = np.array([[pos.get((rec,e),pos[(rec,c)]) for e in (c-1,c,c+1)]
                        for rec,c in zip(src.record_id,src.epoch_index)])
        assert np.array_equal(idx.iloc[ids[:,1]].y_true.to_numpy(),src.stage.to_numpy())
        replay_y = torch.tensor(src.stage.to_numpy(),device="cuda").reshape(200,-1)
        for seed in range(5):
            path = args.work/f"shard_{roster:02}_{seed}.json"
            if path.exists():
                assert json.loads(path.read_text())["lock"] == digest(args.lock)
                continue
            base = torch.load(OUT/f"seed_{seed}.pt",weights_only=False)
            model = V.ContextHead(384).eval()
            model.load_state_dict(base["state_dict"])
            mu, std = (np.asarray(base[k],np.float32) for k in ("mean","std"))

            def hidden(x):
                h = V.hidden(model,mu,std,x)
                return torch.cat([h,torch.ones(len(h),1)],dim=1)

            rh = hidden(source[ids]).reshape(200,-1,129).cuda()
            initial = torch.cat([model.out.weight.detach(),model.out.bias.detach()[:,None]],dim=1).cuda()
            rows, predictions = {}, {}
            ordered_records = list(reference)
            for start in range(0,len(ordered_records),5):
                batch = ordered_records[start:start+5]
                selected_features, selected_labels, hidden_by_record = [], [], []
                for rec in batch:
                    y = reference[rec]
                    intervals, _, _ = schemes[roster][rec]
                    _, _, _, x, valid = data[rec]
                    context = V.k1(len(x))
                    context = np.where(valid[context], context, np.arange(len(x))[:,None])
                    h = hidden(x[context])
                    ix = np.asarray([np.concatenate([np.arange(s,e) for s,e in spans]) for spans in intervals])
                    selected_features.append(h[ix])
                    selected_labels.append(torch.from_numpy(y[ix]))
                    hidden_by_record.append(h)
                hh = torch.cat(selected_features).cuda()
                yy = torch.cat(selected_labels).cuda()
                weights = engine(initial,hh,yy,yy>=0,rh,replay_y,.003,1.,.1,.1,[200])[200].cpu()
                weights[(yy < 0).all(1).cpu()] = initial.cpu()
                lengths = [len(label) for label in selected_labels]
                for rec,h,w in zip(batch,hidden_by_record,weights.split(lengths),strict=True):
                    w = torch.cat([w,initial.cpu()[None]])
                    predictions[rec] = torch.einsum("nd,bkd->bnk",h,w).argmax(-1).numpy().astype(np.int8)
            pending = path.with_suffix(".tmp.npz")
            np.savez_compressed(pending, **predictions)
            pending.replace(path.with_suffix(".npz"))
            for rec,pred in predictions.items():
                intervals,b,n = schemes[roster][rec]
                rows[rec] = score(reference[rec],pred,intervals,b,n)
            write(path, {"lock": digest(args.lock), "rows": rows})
            print(f"completed roster {roster}, seed {seed}, {len(rows)} records", flush=True)


if __name__ == "__main__":
    main()
