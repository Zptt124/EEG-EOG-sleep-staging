"""Aggregate equal-weight subject and seed estimates and publish aggregate results."""
import csv
import json
from collections import Counter
from run import HERE, LOCAL, ROSTERS, fingerprint
import numpy as np
from score import PAIRS

NAMES = ["A","B","C","D"]
CLASSES = ["W","N1","N2","N3","REM"]


def mean(x,axis):
    x = np.asarray(x)
    count = np.isfinite(x).sum(axis)
    return np.divide(np.nansum(x,axis),count,where=count>0,out=np.full(count.shape,np.nan))


def contrasts(x):
    a,b,c,d = np.moveaxis(x,-1,0)
    return {"C-A":c-a,"D-B":d-b,"B-A":b-a,"D-C":d-c,"layout":((c-a)+(d-b))/2,
            "content":((b-a)+(d-c))/2,"interaction":(d-c)-(b-a),
            "layout_minus_content":c-b,"D-A":d-a}


def main():
    version = fingerprint()
    shards = [[json.loads((LOCAL/f"shard_{r:02}_{s}.json").read_text()) for s in range(5)] for r in ROSTERS]
    records = list(shards[0][0]["rows"])
    assert len(records)==50 and all(q["version"]==version and list(q["rows"])==records
                                    for rr in shards for q in rr)
    def collect(f):
        return np.asarray([[[f(q["rows"][n]) for s,q in enumerate(rr)] for n in records] for rr in shards])

    rng = np.random.default_rng(20261202)
    people=rng.integers(50,size=(10000,50,1))
    seeds=rng.integers(5,size=(10000,1,5))
    def infer(grid):
        samples=mean(grid[people,seeds],(1,2))
        by_person=mean(grid,1)
        return dict(estimate=float(mean(grid,None)),ci95=np.nanpercentile(samples,[2.5,97.5]).tolist(),
                    by_seed=mean(grid,0).tolist(),positive_subjects=int((by_person>0).sum()),
                    negative_subjects=int((by_person<0).sum()),subjects=int(np.isfinite(by_person).sum()))
    def diagnostic(key):
        masks=[q[0]["rows"][n][key]["mask"] for q in shards for n in records]
        hist=Counter()
        for m in masks:
            hist.update({i:v for i,v in enumerate(m["retained_hist"]) if v})
        size=sum(hist.values())
        cumulative=np.cumsum([hist[i] for i in range(max(hist)+1)])
        median=np.searchsorted(cumulative,[(size+1)//2,(size+2)//2]).mean()
        empty=hist[0]
        return dict(instances=size,minimum=min(hist),median=float(median),empty=empty,
                    missing_class_fraction=sum(m["missing"] for m in masks)/(size-empty),
                    valid_class_instances=dict(zip(CLASSES,np.sum([m["valid_class"] for m in masks],0).tolist())),
                    retained_fraction_weighted=sum(i*v for i,v in hist.items())/sum(
                        q[0]["rows"][n]["epochs"]*q[0]["rows"][n][key]["mask"]["total"]
                        for q in shards for n in records))
    result=dict(nights=50,fixed_rosters=list(ROSTERS),seeds=list(range(5)),provenance=version)
    rows=[]
    for name,key,field in (("joint_delta15","joint_30","macro"),("joint_delta0","joint_0","macro"),
                           ("joint_delta15_present","joint_30","present")):
        values=mean(collect(lambda row:row[key][field]),0)
        d=contrasts(values)
        np.testing.assert_allclose(d["layout"]+d["content"],d["D-A"],atol=1e-10)
        np.testing.assert_allclose(d["interaction"],d["D-B"]-d["C-A"],atol=1e-10)
        result[name]=dict(absolute={a:infer(values[...,i]) for i,a in enumerate(NAMES)},
                          effects={k:infer(v) for k,v in d.items()},mask=diagnostic(key))
        rows.extend(dict(analysis=name,record=n,seed=s,**{k:v[i,s] for k,v in d.items()})
                    for i,n in enumerate(records) for s in range(5))
    result["pairwise"]={}
    for key in PAIRS:
        v=mean(collect(lambda row:row[key]["macro"]),0)
        result["pairwise"][key]=dict(effect=infer(v[...,0]-v[...,1]),mask=diagnostic(key))
    result["own_absolute"]={a:infer(g) for a,g in zip(NAMES,mean(collect(lambda r:r["own"]),0).transpose(2,0,1))}
    fine=mean(collect(lambda r:r["fine"]["macro"]),0)
    original=contrasts(fine[...,:4])
    revised=contrasts(fine[...,[0,4,2,3]])
    fs=[]
    for rr in shards:
        for r in rr[0]["rows"].values():
            start=r["intervals"][r["b"]][0][0]
            fine_start=r["intervals"][r["fine_index"]][0][0]
            fs.append(abs(start-fine_start))
    result["fine"]=dict(same_start_fraction=float(np.mean(np.array(fs)==0)),
                        median_move_minutes=float(np.median(fs)/2),
                        mean_overlap=float(np.maximum(0,1-np.array(fs)/60).mean()),
                        score_change=infer(fine[...,4]-fine[...,1]),
                        effect_changes={k:infer(revised[k]-original[k]) for k in original},mask=diagnostic("fine"))
    class_values=mean(collect(lambda r:r["joint_30"]["class_f1"]),0)
    result["per_class"]={c:dict(arms={a:infer(class_values[...,i,j]) for i,a in enumerate(NAMES)},
                                effects={k:infer(v) for k,v in contrasts(class_values[...,j]).items()})
                         for j,c in enumerate(CLASSES)}

    def groups(r):
        n=r["n"]
        return [list(range(n)),[r["b"]],list(range(n,n+40)),[n+40]]

    stage_rows = [r for rr in shards for r in rr[0]["rows"].values()]
    result["selection"]={}
    for i,arm in enumerate(NAMES):
        stage = [np.asarray(r["stage"])[groups(r)[i]] for r in stage_rows]
        result["selection"][arm]=dict(mean_counts=dict(zip(CLASSES,np.mean([x.mean(0) for x in stage],0))),
            omission_fraction=dict(zip(CLASSES,np.mean([(x==0).mean(0) for x in stage],0))))
    mechanism=[]
    for i,arm in enumerate(NAMES):
        for j,cl in enumerate(CLASSES):
            group_deltas=[]
            for rr in shards:
                for q in rr:
                    for r in q["rows"].values():
                        ix=groups(r)[i]
                        f=np.asarray(r["absolute_by_scheme"])[ix,j]
                        present=np.asarray(r["stage"])[ix,j]>0
                        if present.any() and not present.all():
                            group_deltas.append(f[present].mean()-f[~present].mean())
            mechanism.append(dict(arm=arm,stage=cl,mixed_groups=len(group_deltas),
                                  mean_present_minus_absent=float(np.mean(group_deltas)) if group_deltas else None))
    result["within_night_own_class_association"]=mechanism
    result["maximum_historical_reproduction_error_pp"]=max(q["max_error"] for rr in shards for q in rr)
    assert abs(result["pairwise"]["D-C"]["effect"]["estimate"]-1.54)<.02
    (HERE/"results/summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (LOCAL/"per_subject_seed.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result["joint_delta15"]["effects"],ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
