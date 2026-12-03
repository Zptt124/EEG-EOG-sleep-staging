"""Replay frozen calibration heads and write resumable per-roster results."""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"strong_kmeans_C_20261202"))
from inputs import ASSETS, D, DR, OUT, ROOT, ROSTERS, V, digest, load_source, nights, selections
import json
import numpy as np
import pandas as pd
import torch
from score import evaluate

LOCAL = ROOT/"output/c_strong_layout_20261203"
LOCAL.mkdir(exist_ok=True)


def make_schemes(data, archived, roster):
    old = torch.load(ASSETS/f"base_models/base/roster_{roster:02}.pt",weights_only=False)
    mean,std = [np.asarray(old[k],np.float32) for k in ("mean","std")]
    result = {}
    for record,(x,y,lo) in data.items():
        n = len(y)
        single = list(range(0,n-59,10))
        def spans(arm,sample,length):
            return [(int(s)-lo,int(s)-lo+length) for s in
                    archived.at[(roster,record,arm,sample),"starts"].split(";")]
        b = single.index(spans("D1",0,60)[0][0])
        intervals = [[(s,s+60)] for s in single]
        intervals += [spans("D2",i,20) for i in range(40)] + [spans("D3",0,20)]
        z = V.l2((x[lo:lo+n]-mean)/std)
        similarities = z@z.T
        def best(grid):
            return max(grid,key=lambda s:np.concatenate(
                (similarities[:s,s:s+60],similarities[s+60:,s:s+60])).max(1).mean())
        fs = best(range(0,n-59,5))
        assert best(single) == single[b], (record,roster)
        fine = single.index(fs) if fs in single else len(intervals)
        if fine == len(intervals):
            intervals.append([(fs,fs+60)])
        assert all(0<=s<e<=n for spans_ in intervals for s,e in spans_)
        result[record] = intervals,b,fine,len(single)
    return result


def fingerprint():
    receipt_path = HERE.parent/"strong_kmeans_C_20261202/inputs.json"
    receipt = json.loads(receipt_path.read_text())
    for rel,h in receipt.items():
        if isinstance(h,str) and (ROOT/rel).is_file():
            assert digest(ROOT/rel)==h,rel
    for i,h in receipt["checkpoints"].items():
        assert digest(OUT/f"seed_{i}.pt")==h
    return {p.name:digest(p) for p in (receipt_path,HERE/"run.py",HERE/"score.py",HERE/"lock.md")}


def write_json(dest,value):
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False)+"\n",encoding="utf-8")
    temp.replace(dest)


def run(pilot):
    torch.set_num_threads(4)
    started = time.monotonic()
    version = fingerprint()
    data = nights()
    if pilot:
        data = {r:data[r] for r in ("SN086","SN140")}
    from inputs import dblob
    from io import BytesIO
    archived = pd.read_csv(BytesIO(dblob("results/kmeans3_perclass/selections.csv"))).set_index(
        ["roster","record","arm","sample"])
    idx, source, pos = load_source()
    replay = pd.read_csv(ASSETS/"replay_index.csv.gz")
    engine,_ = V.load_engine(str(D/"04_calibrate.py"))
    for roster in ROSTERS[:1] if pilot else ROSTERS:
        prepared_time = time.monotonic()
        schemes = make_schemes(data,archived,roster)
        prep_seconds = time.monotonic()-prepared_time
        src = replay[(replay.roster==roster)&(replay.step<200)].sort_values(["step","slot"])
        ids = np.array([[pos.get((rec,e),pos[(rec,c)]) for e in (c-1,c,c+1)]
                        for rec,c in zip(src.record_id,src.epoch_index)])
        assert np.array_equal(idx.iloc[ids[:,1]].y_true.to_numpy(),src.stage.to_numpy())
        replay_y = torch.tensor(src.stage.to_numpy(),device="cuda").reshape(200,-1)
        for seed in range(1 if pilot else 5):
            dest = LOCAL/("pilot.json" if pilot else f"shard_{roster:02}_{seed}.json")
            if not pilot and dest.is_file():
                previous = json.loads(dest.read_text())
                if previous["version"] != version or list(previous["rows"]) != list(data):
                    raise ValueError(f"Stale shard {dest}")
                print("verified existing",roster,seed,flush=True)
                continue
            base = torch.load(OUT/f"seed_{seed}.pt",weights_only=False)
            model = V.ContextHead(384).eval()
            model.load_state_dict(base["state_dict"])
            mean,std = [np.asarray(base[k],np.float32) for k in ("mean","std")]
            def hidden(x):
                h = V.hidden(model,mean,std,x)
                return torch.cat([h,torch.ones(len(h),1)],dim=1)
            rh = hidden(source[ids]).reshape(200,-1,129).cuda()
            initial = torch.cat([model.out.weight.detach(),model.out.bias.detach()[:,None]],dim=1).cuda()
            rows,predictions = {},{}
            timing = {"selection":prep_seconds,"fit":0.,"score":0.,"write":0.}
            errors = []
            ref = pd.read_csv(OUT/f"eval_{seed}_r{roster:02}.csv").set_index("record")
            records = list(data)
            for start in range(0,len(records),5):
                batch = records[start:start+5]
                features,labels,all_h,lengths = [],[],[],[]
                t = time.monotonic()
                for record in batch:
                    x,y,lo = data[record]
                    h = hidden(x[V.k1(len(x))[lo:lo+len(y)]])
                    intervals,b,fine,n = schemes[record]
                    ix = np.asarray([np.concatenate([np.arange(s,e) for s,e in spans]) for spans in intervals])
                    features.append(h[ix])
                    labels.append(torch.tensor(y[ix]))
                    all_h.append(h)
                    lengths.append(len(ix))
                hh,yy = torch.cat(features).cuda(),torch.cat(labels).cuda()
                weights = engine(initial,hh,yy,torch.ones_like(yy,dtype=torch.bool),rh,replay_y,
                                 .003,1.,.1,.1,[200])[200].cpu()
                timing["fit"] += time.monotonic()-t
                t = time.monotonic()
                for record,h,w in zip(batch,all_h,weights.split(lengths),strict=True):
                    intervals,b,fine,n = schemes[record]
                    y = data[record][1]
                    pred = torch.einsum("nd,bkd->bnk",h,w).argmax(-1).numpy().astype(np.int8)
                    row,stage = evaluate(y,pred,intervals,b,fine,n,pilot)
                    error = abs(np.subtract(*row["D-C"]["macro"])-ref.at[record,"delta15"])
                    if error>.02:
                        raise ValueError((record,roster,seed,error))
                    errors.append(error)
                    row.update(stage=stage.tolist(),intervals=intervals,b=b,fine_index=fine,n=n,epochs=len(y))
                    rows[record] = row
                    predictions[record] = pred
                timing["score"] += time.monotonic()-t
            t = time.monotonic()
            if not pilot:
                path = dest.with_suffix(".npz")
                temp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(temp,**predictions)
                temp.replace(path)
            timing["write"] = time.monotonic()-t
            report = dict(version=version,roster=roster,seed=seed,rows=rows,seconds=timing,
                          elapsed=time.monotonic()-started,max_error=max(errors))
            write_json(dest,report)
            print(roster,seed,timing,"elapsed",round(report["elapsed"],1),"error",max(errors),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    run(p.parse_args().pilot)
