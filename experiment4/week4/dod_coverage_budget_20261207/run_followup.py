"""Run the frozen DOD budget follow-up and write aggregate summaries."""
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
OLD = ROOT / "output/c_dod_external_20261203"
WORK = ROOT / "output/dod_coverage_budget_20261207"
os.environ["EEG_PROJECT"] = str(ROOT)
os.environ["EEG_RUN"] = str(ROOT / "output/c_full_source_20261202")
sys.path.insert(0, str(HERE.parent / "strong_kmeans_C_20261202"))
from inputs import ASSETS, D, DR, OUT, ROSTERS, V, digest, load_source

ARMS = (((13,), (14,), (13,)), ((7, 6), (7, 7), (7, 6)), ((20,), (20,), (20,)))
COHORTS = {"dodo": 55, "dodh": 25}
SCOPES = {"common0": (0, (0, 1, 2)), "common15": (30, (0, 1, 2)), "pair15": (30, (1, 2))}


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def spans(size):
    edges = (0, size//3, 2*size//3, size)
    return tuple(zip(edges[:-1], edges[1:]))


def select(valid, similarities, coverage, arm):
    size = len(valid)
    gpu = similarities.device
    eligible = torch.from_numpy(valid).to(gpu)
    pos = torch.arange(size, device=gpu)
    slots = []
    for third, ((lo, hi), widths) in enumerate(zip(spans(size), arm)):
        for rank, width in enumerate(widths):
            starts = np.array([s for s in range(lo, hi-width+1, 5) if valid[s:s+width].all()], dtype=int)
            assert len(starts)
            slots.append((third, rank, width, starts))
    chosen = {}
    marked = ~eligible
    nearest = torch.full((size,), -torch.inf, device=gpu)
    for count in range(len(slots)):
        best = None
        for j, (third, rank, width, starts) in enumerate(slots):
            if j in chosen:
                continue
            for q, (other_third, other_rank, other_width, other_starts) in enumerate(slots):
                if q == j or other_third != third:
                    continue
                low, high = (chosen[q][0], chosen[q][0]) if q in chosen else (other_starts[0], other_starts[-1])
                starts = starts[starts+width <= high] if rank < other_rank else starts[starts >= low+other_width]
            if not len(starts):
                continue
            s = torch.as_tensor(starts, device=gpu)
            new = torch.maximum(coverage[width][s], nearest)
            exclude = marked[None] | ((pos[None] >= s[:, None]) & (pos[None] < s[:, None]+width))
            score = new.masked_fill(exclude, 0).sum(1, dtype=torch.float64) / (size-int(marked.sum())-width)
            i = int(score.argmax())
            value, start = float(score[i]), int(starts[i])
            if best is None or value > best[0] + 1e-12:
                best = (value, j, start, width)
        assert best is not None, (size, arm, count)
        _, j, start, width = best
        chosen[j] = (start, start+width)
        marked[start:start+width] = True
        nearest = torch.maximum(nearest, coverage[width][start])
    return sorted(chosen.values())


def scoring(valid, brackets, margin, arms):
    keep = valid.copy()
    for arm in arms:
        for lo, hi in brackets[arm]:
            keep[max(0, lo-margin):hi+margin] = False
    return keep


def load_data():
    lock = json.loads((OLD / "input_lock.json").read_text())
    assert lock["hypnogram_path"] == "hypnogram"
    checksums = {Path(name).name: sha for name, sha in lock["files"].items()}
    paths = sorted(path for path in OLD.glob("dod?_*.npz"))
    assert {c: sum(p.stem.startswith(c+"_") for p in paths) for c in COHORTS} == COHORTS
    labels = [OLD / "local_h5" / (p.stem+".h5") for p in paths]
    placements = WORK / "placements.json"
    if sys.argv[1] == "audit" or not placements.exists():
        label_checks = labels
    else:
        # The audit verified these large archives before publishing placements.
        frozen_at = placements.stat().st_mtime_ns
        label_checks = [p for p in labels if p.stat().st_mtime_ns >= frozen_at]
    for path in [*paths, *label_checks,
                 *(OUT / f"seed_{i}.pt" for i in range(5)),
                 *(ASSETS / f"base_models/base/roster_{r:02}.pt" for r in ROSTERS),
                 ASSETS / "replay_index.csv.gz", D / "04_calibrate.py", D / "05_validity.py"]:
        assert digest(path) == checksums[path.name], path
    data = {}
    for path in paths:
        with np.load(path) as f:
            data[path.stem] = (f["x"], f["valid"].astype(bool))
    return data


def audit(data):
    archive = json.loads((OLD / "selected_before_labels.json").read_text())
    frozen = {}
    for roster in ROSTERS:
        state = torch.load(ASSETS / f"base_models/base/roster_{roster:02}.pt",
                           weights_only=False, map_location="cpu")
        mu, std = [np.asarray(state[k], np.float32) for k in ("mean", "std")]
        plans = {}
        for name, (features, valid) in data.items():
            rep = V.l2((features-mu)/std)
            similarities = torch.from_numpy(rep @ rep.T).cuda()
            coverage = {w: similarities.unfold(1, w, 1).amax(-1).T.contiguous()
                        for w in (6, 7, 13, 14, 20)}
            brackets = [select(valid, similarities, coverage, arm) for arm in ARMS]
            intervals, _, n = archive[str(roster)][name]
            expected = [tuple(i) for i in intervals[n+40]]
            if brackets[2] != expected:
                known = [[np.arange(s, s+20) for s in range(a, b-19, 5) if valid[s:s+20].all()]
                         for a, b in spans(len(valid))]
                sim = (rep @ rep.T)

                def objective(ix):
                    keep = valid.copy()
                    keep[ix] = False
                    return sim[np.ix_(keep, ix)].max(1).mean()

                _, verified = DR.greedy(known, objective)
                assert [(i, i+20) for i in verified] == expected
                brackets[2] = expected
            assert [sum(b-a for a,b in arm) for arm in brackets] == [40, 40, 60]
            assert all(valid[a:b].all() for arm in brackets for a,b in arm)
            plans[name] = brackets
        frozen[str(roster)] = plans
        print(f"Mask design {len(frozen)}/8", flush=True)
    write(WORK/"placements.json", frozen)


def read_labels(data):
    y = {}
    label_sources = set()
    for name, (_, valid) in data.items():
        with h5py.File(OLD/"local_h5"/f"{name}.h5", "r") as record:
            labels = record["hypnogram"][:]
            label_sources.add(tuple(record.keys()))
        pad = len(valid)-len(labels)
        assert pad >= 0 and pad % 2 == 0 and labels.ndim == 1 and np.isin(labels, np.arange(-1,5)).all()
        y[name] = np.where(valid, np.pad(labels, pad//2, constant_values=-1), -1).astype(np.int64)
    return y, label_sources


def audit_labels(data, frozen, y, sources):
    result = {"scorer_anchor": "Individual hypnograms are absent from the available DOD release files.",
              "release_hdf5_groups": [list(x) for x in sorted(sources)]}
    for scope, (margin, arms) in SCOPES.items():
        result[scope] = {}
        for cohort in COHORTS:
            counts, rates, periods, all_counts = [], [], [], []
            for roster in ROSTERS:
                for name, (_, valid) in data.items():
                    if not name.startswith(cohort+"_"):
                        continue
                    scored = y[name] >= 0
                    keep = scoring(valid, frozen[str(roster)][name], margin, arms) & scored
                    rates.append(keep.sum()/scored.sum())
                    counts.append(np.bincount(y[name][keep], minlength=5))
                    all_counts.append(np.bincount(y[name][scored], minlength=5))
                    periods.append([float(keep[a:b].sum()/scored[a:b].sum())
                                    if scored[a:b].any() else None for a,b in spans(len(valid))])
            counts, rates = np.asarray(counts), np.asarray(rates)
            result[scope][cohort] = dict(median_retention=float(np.median(rates)), min_retention=float(rates.min()),
                                          empty=int((rates == 0).sum()), instances=len(rates),
                                          class_counts=counts.sum(0).tolist(),
                                          whole_record_class_counts=np.sum(all_counts, axis=0).tolist(),
                                          class_under_5_fraction=(counts < 5).mean(0).tolist(),
                                          thirds_mean_retention=np.nanmean(np.array(periods, dtype=float), axis=0).tolist())
    write(WORK/"audit.json", result)
    print("Scoring mask audit:", json.dumps({k: result[k] for k in SCOPES}), flush=True)
    assert all(v["empty"] == 0 for k in ("common0", "pair15") for v in result[k].values())


def f1(y, pred, mask):
    if not mask.any():
        return None
    cm = np.bincount(5*y[mask]+pred[mask], minlength=25).reshape(5,5)
    return float(np.mean(200*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1), 1)))


def fit(data, y, frozen):
    idx, source, pos = load_source()
    replay = pd.read_csv(ASSETS/"replay_index.csv.gz")
    engine, _ = V.load_engine(str(D/"04_calibrate.py"))
    fingerprint = digest(WORK/"placements.json")
    print("Starting CUDA calibration: 40 roster/seed combinations", flush=True)
    for i, roster in enumerate(ROSTERS):
        selected = replay[(replay.roster==roster) & (replay.step<200)].sort_values(["step","slot"])
        ix = np.array([[pos.get((r,e),pos[(r,c)]) for e in (c-1,c,c+1)]
                       for r,c in zip(selected.record_id,selected.epoch_index)])
        np.testing.assert_array_equal(idx.iloc[ix[:,1]].y_true, selected.stage)
        replay_y = torch.tensor(selected.stage.to_numpy(), device="cuda").reshape(200,-1)
        for seed in range(5):
            t = time.monotonic()
            output = WORK / f"score_{roster:02}_{seed}.json"
            if output.exists():
                assert json.loads(output.read_text())["fingerprint"] == fingerprint
                continue
            ck = torch.load(OUT/f"seed_{seed}.pt", weights_only=False, map_location="cpu")
            model = V.ContextHead(384).eval()
            model.load_state_dict(ck["state_dict"])
            mu,std = [np.asarray(ck[k],np.float32) for k in ("mean","std")]

            def hidden(x):
                h = V.hidden(model,mu,std,x)
                return torch.cat((h, torch.ones(len(h),1)), dim=1)

            initial = torch.cat((model.out.weight, model.out.bias[:,None]), 1).detach().cuda()
            replay_h = hidden(source[ix]).reshape(200,-1,129).cuda()
            full = {}
            for name,(x,valid) in data.items():
                context = V.k1(len(x))
                context = np.where(valid[context], context, np.arange(len(x))[:,None])
                blocks = frozen[str(roster)][name]
                ids = [np.concatenate([np.arange(a,b) for a,b in arm]) for arm in blocks]
                full[name] = (hidden(x[context]), ids, blocks)

            def weights_for(arms):
                h = torch.stack([h[ids[a]] for h,ids,_ in full.values() for a in arms]).cuda()
                yy = torch.tensor(np.stack([y[n][ids[a]] for n,(_,ids,_) in full.items() for a in arms]),
                                  device="cuda")
                p = engine(initial,h,yy,yy>=0,replay_h,replay_y,.003,1.,.1,.1,[200])[200]
                p[(yy < 0).all(1)] = initial
                return p.cpu().reshape(len(data),len(arms),5,129)

            heads = torch.cat([weights_for((0,1)), weights_for((2,)),
                               initial.cpu()[None,None].expand(len(data),1,5,129)], dim=1)
            rows, prior_error = {}, 0.
            reference = OLD/f"shard_{roster:02}_{seed}"
            metadata = json.loads((OLD/"selected_before_labels.json").read_text())[str(roster)]
            with np.load(reference.with_suffix(".npz")) as archived:
                for j, (name,(h,ids,blocks)) in enumerate(full.items()):
                    labels,(_,valid) = y[name], data[name]
                    predictions = torch.einsum("nd,bkd->bnk",h,heads[j]).argmax(-1).numpy()
                    scopes = {}
                    for scope,(margin,arms) in SCOPES.items():
                        mask = scoring(valid,blocks,margin,arms) & (labels >= 0)
                        scopes[scope] = [f1(labels,predictions[a],mask) for a in (*arms,3)]
                        if scope != "common15" and j in (0,25,79):
                            old = archived[name]
                            for candidate, expected in ((2,old[metadata[name][2]+40]),(3,old[-1])):
                                error = abs(f1(labels,predictions[candidate],mask)-f1(labels,expected,mask))
                                prior_error = max(prior_error,error)
                                assert error <= .02, (roster,seed,j,error)
                    rows[name] = dict(scores=scopes, usable_labels=[int((labels[s]>=0).sum()) for s in ids])
            write(output,dict(rows=rows,fingerprint=fingerprint,max_archive_error_pp=prior_error))
            print(f"Calibration {i*5+seed+1}/40 in {time.monotonic()-t:.1f}s",flush=True)


def summarize(data):
    files = [[json.loads((WORK/f"score_{r:02}_{s}.json").read_text()) for s in range(5)] for r in ROSTERS]
    assert len({q["fingerprint"] for rr in files for q in rr}) == 1
    rng = np.random.default_rng(20261207)
    seeds = rng.integers(5,size=(10000,1,5))
    ids = {c:[n for n in data if n.startswith(c+"_")] for c in COHORTS}
    people = {c:rng.integers(len(nn),size=(10000,len(nn),1)) for c,nn in ids.items()}

    def estimate(grids):
        stat, draws = {}, {}
        for c,a in grids.items():
            draws[c] = np.nanmean(a[people[c],seeds],axis=(1,2))
            stat[c] = dict(pp=float(np.nanmean(a)),ci95=np.nanpercentile(draws[c],[2.5,97.5]).tolist(),
                           records=int(np.isfinite(a).any(axis=1).sum()))
        stat["combined"] = dict(pp=sum(stat[c]["pp"]*COHORTS[c]/80 for c in COHORTS),
                               ci95=np.nanpercentile(sum(draws[c]*COHORTS[c]/80 for c in COHORTS),[2.5,97.5]).tolist())
        return stat

    result = dict(records=COHORTS,primary="common0",margin_pp=1.,
                  max_archive_error_pp=max(q["max_archive_error_pp"] for rr in files for q in rr))
    for name, (_,arms) in SCOPES.items():
        keys = [["20m_3","20m_6","30m_3"][a] for a in arms]+["zero"]
        grids = {}
        for c,nn in ids.items():
            raw = np.array([[[q["rows"][n]["scores"][name] for q in rr] for n in nn] for rr in files],dtype=float)
            grids[c] = {key: np.nanmean(raw[...,i],axis=0) for i,key in enumerate(keys)}
        contrasts = {key:{c:grids[c][key] for c in COHORTS} for key in keys}
        for a,b in (("30m_3","20m_6"),("30m_3","20m_3"),("20m_6","20m_3"),("20m_6","zero"),("30m_3","zero")):
            if a in keys and b in keys:
                contrasts[a+"_minus_"+b] = {c:grids[c][a]-grids[c][b] for c in COHORTS}
        result[name] = {key:estimate(arr) for key,arr in contrasts.items()}
    result["mean_usable_labels"] = {
        c:np.mean([q["rows"][n]["usable_labels"] for rr in files for q in rr for n in nn],axis=0).tolist()
        for c, nn in ids.items()}
    write(WORK/"summary.json",result)
    print("Primary result:", json.dumps(result["common0"]["30m_3_minus_20m_6"]),flush=True)
    print("Pair 15 result:", json.dumps(result["pair15"]["30m_3_minus_20m_6"]),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    WORK.mkdir(exist_ok=True)
    data = load_data()
    if sys.argv[1] == "audit":
        audit(data)
    else:
        frozen = json.loads((WORK/"placements.json").read_text())
        y, sources = read_labels(data)
        audit_labels(data,frozen,y,sources)
        fit(data,y,frozen)
        summarize(data)
