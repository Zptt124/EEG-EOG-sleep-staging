"""Summarize fixed-cohort external estimates without publishing record identifiers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import warnings

import numpy as np

ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
COHORTS = ("dodo", "dodh")
WEIGHTS = (55/80, 25/80)
CLASSES = ("W", "N1", "N2", "N3", "REM")


def mean(arr, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(arr, axis=axis)


def contrasts(values):
    a,b,c,d,z = np.moveaxis(values,-1,0)
    return {
        "layout": ((c-a)+(d-b))/2, "content": ((b-a)+(d-c))/2, "D-A": d-a,
        "interaction": (d-c)-(b-a), "layout_minus_content": c-b,
        "C-A": c-a, "D-B": d-b, "B-A": b-a, "D-C": d-c,
        **{f"{k}-zero": v-z for k,v in zip("ABCD",(a,b,c,d))},
        **dict(zip(("A","B","C","D","zero"),(a,b,c,d,z))),
    }


def masks(rows, key):
    hist = Counter()
    missing = 0
    for row in rows:
        mask = row[key]["mask"]
        hist.update({i:v for i,v in enumerate(mask["retained_hist"]) if v})
        missing += mask["missing"]
    total = sum(hist.values())
    cumulative = np.cumsum([hist[i] for i in range(max(hist)+1)])
    median = np.searchsorted(cumulative, [(total+1)//2,(total+2)//2]).mean()
    return {"instances":total, "empty":hist[0], "missing_class":missing,
            "median_remaining_minutes":float(median/2), "remaining_epochs_hist":dict(sorted(hist.items()))}


def label_diagnostics(shards, records):
    by_record = []
    for record in records:
        summaries = []
        for roster in shards:
            row = roster[0]["rows"][record]
            per_arm = []
            for arm in row["label_counts"]:
                counts = np.asarray(arm)
                available = counts.sum(1)
                absent = np.where(row["stage_exists"], (counts==0).mean(0), np.nan)
                per_arm.append(np.r_[available.mean(), (available==0).mean(), absent])
            summaries.append(per_arm)
        by_record.append(mean(summaries,0))
    return dict(zip("ABCD", (dict(zip(("mean_usable_labels","zero_label_rate",*CLASSES),v.tolist()))
                            for v in mean(by_record,0))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    shards = [[json.loads((args.work/f"shard_{r:02}_{s}.json").read_text())
               for s in range(5)] for r in ROSTERS]
    records = list(shards[0][0]["rows"])
    locks = {q["lock"] for rr in shards for q in rr}
    assert len(locks)==1 and all(list(q["rows"])==records for rr in shards for q in rr)
    cohort_records = [[rec for rec in records if rec.startswith(cohort+"_")] for cohort in COHORTS]
    if not all(cohort_records):
        raise ValueError("Fixed-weight target requires both cohorts")

    def values(f, recs):
        return mean([[[f(q["rows"][n]) for q in rr] for n in recs] for rr in shards], 0)

    rng = np.random.default_rng(20261202)
    seeds = rng.integers(5, size=(10000,1,5))
    people = [rng.integers(len(recs), size=(10000,len(recs),1)) for recs in cohort_records]

    def infer(grids):
        points = [float(mean(g,None)) for g in grids]
        draws = [mean(g[p,seeds],(1,2)) for g,p in zip(grids,people)]
        if any(not np.isfinite(p) for p in points):
            return {"estimate":None,"ci95":[None,None]}
        result = {}
        for key,value,draw,grid in zip(COHORTS, points, draws, grids):
            result[key] = {"estimate":value, "ci95":np.nanpercentile(draw,[2.5,97.5]).tolist(),
                           "effective_records":int(np.isfinite(grid).any(axis=1).sum())}
        result["combined"] = {"estimate":float(np.dot(WEIGHTS,points)),
                              "ci95":np.nanpercentile(WEIGHTS[0]*draws[0]+WEIGHTS[1]*draws[1],
                                                      [2.5,97.5]).tolist()}
        return result

    result = {"lock_sha256":next(iter(locks)), "weights":dict(zip(COHORTS,WEIGHTS)),
              "planned_records":{"dodo":55,"dodh":25},
              "scored_records":dict(zip(COHORTS,map(len,cohort_records)))}
    for name,key,kind in (("joint_delta15","30","macro"),("joint_delta0","0","macro"),
                          ("joint_delta15_present","30","present")):
        datasets = [contrasts(values(lambda row: row[key][kind], cr)) for cr in cohort_records]
        result[name] = {k:infer([d[k] for d in datasets]) for k in datasets[0]}
        class_values = [values(lambda row: row[key]["class_f1"], cr) for cr in cohort_records]
        result[name]["class_f1"] = {stage: {arm:infer([grid[...,i,j] for grid in class_values])
                                          for i,arm in enumerate(("A","B","C","D","zero"))}
                                    for j,stage in enumerate(CLASSES)}
        result[name]["masks"] = {c:masks([rr[0]["rows"][r] for rr in shards for r in cr],key)
                                 for c,cr in zip(COHORTS,cohort_records)}
    result["label_diagnostics"] = {c:label_diagnostics(shards,cr) for c,cr in zip(COHORTS,cohort_records)}
    result["pairwise"] = {k:infer([values(lambda row: row[k]["macro"][0]-row[k]["macro"][1],cr)
                                    for cr in cohort_records]) for k in ("C-A","D-B","B-A","D-C")}
    result["own_absolute"] = {k:infer([values(lambda row: row["own"][i],cr) for cr in cohort_records])
                              for i,k in enumerate("ABCD")}
    def strict(value):
        if isinstance(value,float) and not np.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k:strict(v) for k,v in value.items()}
        if isinstance(value, list):
            return [strict(v) for v in value]
        return value
    args.output.write_text(json.dumps(strict(result), indent=2, allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
