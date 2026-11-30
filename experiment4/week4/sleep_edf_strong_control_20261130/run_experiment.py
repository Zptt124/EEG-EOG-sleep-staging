"""Development comparison of four 8-block selectors."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from datetime import datetime
import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "output/isruc_sleep_edf_external_20261129"))
from train_external import Inputs, HISTORY, CODE, trainer, load, sha
from run import csv_out, json_out, npz_out
from selection import Roster, epochs, quota8

SEED = 20261130
ARMS = ("coverage", "upass_block", "kcenter", "random")
SNAPSHOTS = (10, 15, 20, 25, 30)


def log(event, **fields):
    line = json.dumps(dict(time=datetime.now().astimezone().isoformat(), event=event, **fields))
    print(line, flush=True)
    with (OUT / "run.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def rebuild(inp, people, have):
    held = set(people)
    def complete(block):
        return all(n in have for r,e in epochs(block) for n in neighbors(inp,r,e))
    pool = {(b["record_id"],int(b["first_epoch"])): b for blocks in inp.anchors.values() for b in blocks
            if b["subject_id"] not in held and complete(b)}
    pool = [pool[k] for k in sorted(pool)]
    plans = {}
    for ro, old in sorted(inp.anchors.items()):
        keep = [b for b in old if b["subject_id"] not in held and complete(b)]
        retained = len(keep)
        used = {k for b in keep for k in epochs(b)}
        order = np.random.default_rng([SEED, ro]).permutation(len(pool))
        for removed in (b for b in old if b not in keep[:retained]):
            for index in order:
                b = pool[index]
                keys = set(epochs(b))
                if b["night_third"] == removed["night_third"] and keys.isdisjoint(used):
                    keep.append(b)
                    used.update(keys)
                    break
            else:
                raise ValueError(f"Cannot replace an anchor in roster {ro}")
        candidates = {i: b for i,b in inp.candidates[ro].items() if int(b["in_A"])
                      and b["subject_id"] not in held and used.isdisjoint(epochs(b)) and complete(b)}
        quota = quota8(inp.quotas[ro])
        available = Counter(int(b["night_third"]) for b in candidates.values())
        assert all(available[t] >= q for t,q in quota.items()), (ro, available, quota)
        assert len(keep)==20 and len(used)==1200
        assert (inp.labels(sorted(used)) >= 0).all()
        plans[ro] = (keep, candidates, quota)
    return plans


def neighbors(inp, r, e):
    return [(r,min(max(0,e+d),inp.lengths[r]-1)) for d in (-1,0,1)]


def windows(inp, keys):
    keys3 = [k for r,e in keys for k in neighbors(inp,r,e)]
    return inp.canonical(keys3, True).reshape(len(keys),3,384)


def disagreement(p):
    def entropy(a):
        return -(a * np.log(np.clip(a, 1e-30, 1))).sum(-1)
    return entropy(p.mean(0)) - entropy(p).mean(0)


def query_scores(x, y, raw_query, device):
    centers = x[:, 1]
    mu = centers.mean(0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(centers.std(0, dtype=np.float64).astype(np.float32), 1e-6)
    xx = torch.from_numpy((x-mu)/sd).to(device)
    yy = torch.as_tensor(y, dtype=torch.long, device=device)
    query = (raw_query - torch.from_numpy(mu).to(device)) / torch.from_numpy(sd).to(device)
    torch.manual_seed(0)
    model = trainer.ContextHead(384).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    generator = torch.Generator().manual_seed(0)
    snapshots = []
    for ep in range(1,31):
        model.train()
        for ids in trainer.batches(len(y), generator):
            ids = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(xx[ids]), yy[ids]).backward()
            optimizer.step()
        if ep in SNAPSHOTS:
            model.eval()
            with torch.inference_mode():
                snapshots.append(torch.cat([model(q).softmax(-1) for q in query.split(512)]).cpu().numpy())
    p = np.stack(snapshots).astype(np.float64)
    values = disagreement(p)
    assert np.isfinite(values).all() and values.min() > -1e-6
    return np.maximum(values,0), p


def train_arrays(inp, anchor, selected):
    keys = sorted(k for b in anchor + selected for k in epochs(b))
    assert len(set(keys)) == len(keys)
    y = inp.labels(keys)
    good = y >= 0
    return windows(inp, [k for k,v in zip(keys,good,strict=True) if v]), y[good]


def upass(inp, roster, anchor, quota, device, audit):
    raw = torch.from_numpy(windows(inp, roster.keys)).to(device)
    selected = []
    left = dict(quota)
    available = set(range(len(roster.blocks)))
    for step in range(8):
        x,y = train_arrays(inp,anchor,selected)
        values,p = query_scores(x,y,raw,device)
        if audit and step == 0:
            test = p[:,:32]
            entropy_mean = -(test.mean(0) * np.log(np.clip(test.mean(0),1e-30,1))).sum(-1)
            individual = -(test * np.log(np.clip(test,1e-30,1))).sum(-1)
            np.testing.assert_allclose(values[:32], np.maximum(0,entropy_mean-individual.mean(0)), atol=1e-10)
            npz_out(OUT/"query_formula_probe.npz", probabilities=test, scores=values[:32])
        block_scores = values[roster.indices].mean(1)
        eligible = [i for i in sorted(available) if left[int(roster.thirds[i])]]
        chosen = max(eligible,key=lambda i:block_scores[i])
        available.remove(chosen)
        left[int(roster.thirds[chosen])] -= 1
        selected.append(roster.blocks[chosen])
        log("query",roster=roster.roster,step=step+1,block=roster.block_ids[chosen],score=float(block_scores[chosen]))
    return selected

def stages(m):
    denom=m.sum(-1)+m.sum(-2)
    return np.divide(200*np.diagonal(m,axis1=-2,axis2=-1),denom,out=np.zeros_like(denom,dtype=float),where=denom>0)


def report(matrix, subjects, roster_ids, config_sha):
    rng=np.random.default_rng(SEED)
    point={a:stages(m.sum(2)).mean((0,1)) for a,m in matrix.items()}
    n,r=len(subjects),len(roster_ids)
    flat={a:np.moveaxis(m,2,0).reshape(n,-1).astype(float) for a,m in matrix.items()}
    boot=np.empty(10000)
    for start in range(0,10000,64):
        count=min(64,10000-start)
        weights=rng.multinomial(n,np.full(n,1/n),size=count)
        rosters=rng.integers(r,size=(count,r,1))
        ids=np.arange(count)[:,None,None]
        scores={}
        for a in ("coverage","upass_block"):
            d=matrix[a].shape[1]
            draw=rng.integers(d,size=(count,r,d))
            f1=stages((weights@flat[a]).reshape(count,r,d,5,5)).mean(-1)
            scores[a]=f1[ids,rosters,draw].mean((1,2))
        boot[start:start+count]=scores["coverage"]-scores["upass_block"]
    delta=float((point["coverage"]-point["upass_block"]).mean())
    low,high=np.percentile(boot,[2.5,97.5]).tolist()
    arms=[dict(arm=a,units=int(matrix[a].shape[0]*matrix[a].shape[1]),macro_f1_pct=float(point[a].mean()),
               **dict(zip(trainer.STAGES,point[a].tolist()))) for a in ARMS]
    csv_out(OUT/"arms.csv",arms)
    npz_out(OUT/"participant_counts.npz",subjects=subjects,rosters=roster_ids,**matrix)
    json_out(OUT/"summary.json",dict(config_sha256=config_sha,arms=arms,
        primary=dict(contrast="coverage minus U-PASS block adaptation",delta_pp=delta,ci95_pp=[low,high]),
        participants=list(subjects),rosters=r,bootstrap_replicates=10000))


def main():
    elapsed=perf_counter()
    log("preparing")
    device=trainer.configure("cuda")
    inp=Inputs(ROOT,HISTORY/"experiment4/week4/cd_context_20261129",trainer)
    source=sorted({b["subject_id"] for blocks in inp.candidates.values() for b in blocks.values() if int(b["in_A"])})
    assert len(source)==38
    people=sorted(np.random.default_rng(SEED).choice(source,8,replace=False).tolist())
    inp.physical_cache(inp.cache(inp.vr_path,trainer))
    inp.enable_expansion_features(sorted(inp.anchors))
    have=set(inp.spos)|set(inp.selection_extra)|set(inp.physical)
    plans=rebuild(inp,people,have)
    assert len(plans)==26
    rows=[r for r in inp.index if r["subject_id"] in people and int(r["y_true"]) in range(5)]
    accepted=[r for r in rows if all(k in have for k in neighbors(inp,r["record_id"],int(r["epoch_index"])))]
    by_person=Counter(r["subject_id"] for r in accepted)
    assert set(by_person)==set(people)
    keys=[(r["record_id"],int(r["epoch_index"])) for r in accepted]
    ev=windows(inp,keys)
    axes=np.arange(len(keys)*3).reshape(-1,3)
    truth=np.array([int(r["y_true"]) for r in accepted])
    groups=np.array([people.index(r["subject_id"]) for r in accepted])
    expected=np.bincount(groups*5+truth,minlength=40).reshape(8,5)
    assert (expected.sum(0)>0).all()
    for anchor,candidates,_ in plans.values():
        blocks=anchor+list(candidates.values())
        assert all(b["subject_id"] not in people for b in blocks)
        assert all(n in have for b in blocks for r,e in epochs(b) for n in neighbors(inp,r,e))
    config=OUT/"config.json"
    csv_out(OUT/"evaluation_index.csv",accepted)
    json_out(config,dict(scope="Sleep-EDF internal development with frozen representations previously exposed to unlabeled evaluation subjects",
        seed=SEED,subjects=people,evaluation_centers=dict(by_person),cached_scored_centers_before_filter=len(rows),
        evaluation_rule="archived scored centers with all three K1 vectors available; no outcome-dependent filtering",
        excluded_missing_neighbors=len(rows)-len(accepted),evaluation_sha256=sha(OUT/"evaluation_index.csv"),
        candidate_rule="Common archived condition-A blocks with complete physical K1 caches, excluding evaluation participants and anchor overlap",
        budgets=dict(anchor=20,added=8,epochs_per_block=60),arms=ARMS,draws={"upass_block":1,"others":3},
        snapshots=SNAPSHOTS,query_rule="entropy(mean predictions) minus mean entropy; average 60 scores; top legal block; fit from seed 0 every round",
        citations=["https://doi.org/10.1016/j.compbiomed.2024.108205","https://github.com/elisabethRMH/U-PASS"],
        trainer_seed=0,trainer_epochs=30,bootstrap_replicates=10000,selection_inputs=inp.files,
        implementation_sha256=sha(Path(__file__)),base_selector_sha256=sha(CODE/"selection.py"),
        plans={r:dict(anchor=[(b["record_id"],b["first_epoch"]) for b in a], candidates=sorted(c),quota=q)
               for r,(a,c,q) in plans.items()}),lock=True)
    lock=sha(config)
    test=np.array([[[1.,0.,0.],[0.5,0.5,0.]],[[0.,1.,0.],[0.5,0.5,0.]]])
    np.testing.assert_allclose(disagreement(test),[np.log(2),0])
    log("locked",evaluation_centers=len(keys),excluded_missing_neighbors=len(rows)-len(keys),
        setup_seconds=round(perf_counter()-elapsed,2),rosters=len(plans),subjects=people)
    execute(inp, plans, device, ev, axes, groups, truth, expected, people, lock)
    log("completed",rosters=len(plans),final_fits=260,seconds=round(perf_counter()-elapsed,2))

def execute(inp, plans, device, ev, axes, groups, truth, expected, people, lock):
    out=OUT/"units"
    out.mkdir(exist_ok=True)
    all_m={a:[] for a in ARMS}
    unit_rows=[]
    block_rows=[]
    for i,(ro,(anchor,candidates,quota)) in enumerate(plans.items()):
        tick=perf_counter()
        roster=Roster(ro,candidates,anchor,inp.canonical)
        roster.prepare_distances()
        for arm in ARMS:
            entries=[]
            for draw in range(1,2 if arm=="upass_block" else 4):
                path=out/f"{ro:02d}_{arm}_{draw}.npz"
                if path.exists():
                    unit=load(path)
                    assert unit["config_sha256"].item()==lock
                    ids=list(unit["block_ids"])
                    counts=unit["counts"]
                    effective=int(unit["effective_additions"].item())
                else:
                    if arm=="upass_block":
                        chosen=upass(inp,roster,anchor,quota,device,i==0)
                    elif arm=="random":
                        chosen=roster.random(draw,quota)
                    else:
                        chosen=roster.greedy(draw,quota,arm)
                    ids=[b["block_id"] for b in chosen]
                    assert len(ids)==len(set(ids))==8
                    assert Counter(int(candidates[k]["night_third"]) for k in ids)==Counter({t:q for t,q in quota.items() if q})
                    x,y=train_arrays(inp,anchor,chosen)
                    effective=len(y)-1200
                    model,mu,std=trainer.fit(x,y,0,False,device)
                    pred,_=trainer.infer(model,mu,std,ev.reshape(-1,384),axes,device)
                    counts=np.bincount(25*groups+5*truth+pred,minlength=200).reshape(8,5,5)
                    np.testing.assert_array_equal(counts.sum(-1),expected)
                    npz_out(path,counts=counts,block_ids=ids,effective_additions=effective,config_sha256=lock)
                np.testing.assert_array_equal(counts.sum(-1),expected)
                chosen=[candidates[k] for k in ids]
                unit_rows.append(dict(roster=ro,arm=arm,draw=draw,effective_additions=effective,
                    participants=len({b["subject_id"] for b in chosen}),macro_f1_pct=float(stages(counts.sum(0)).mean())))
                chosen_keys=[k for b in chosen for k in epochs(b)]
                added=np.bincount(inp.labels(chosen_keys)+1,minlength=6)
                unit_rows[-1].update(zip(("unscorable",*trainer.STAGES),added.tolist()))
                block_rows.extend(dict(roster=ro,arm=arm,draw=draw,step=s,block_id=k,subject_id=candidates[k]["subject_id"])
                                  for s,k in enumerate(ids,1))
                entries.append(counts)
                log("fit_complete",roster=ro,arm=arm,draw=draw)
            all_m[arm].append(entries)
        log("roster_complete",roster=ro,completed=i+1,total=len(plans),seconds=round(perf_counter()-tick,2))
    assert len(unit_rows)==260
    csv_out(OUT/"units.csv",unit_rows)
    csv_out(OUT/"selected_blocks.csv",block_rows)
    report({a:np.asarray(m) for a,m in all_m.items()},people,list(plans),lock)


if __name__=="__main__":
    main()
