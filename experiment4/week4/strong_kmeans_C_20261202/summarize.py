"""Aggregate the locked paired scores and crossed bootstrap."""
import warnings
from inputs import *
from replay import PAIRS, CLASSES


def mean(array, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(array, axis=axis)


def interval(grid, draws):
    subjects, seeds = draws
    samples = mean(grid[subjects,seeds],axis=(1,2))
    by_seed = mean(grid,axis=0)
    return dict(estimate=float(mean(grid)),ci95=np.quantile(samples[np.isfinite(samples)],[.025,.975]).tolist(),
                by_seed=by_seed.tolist(),seed_range=[float(np.nanmin(by_seed)),float(np.nanmax(by_seed))])


def run():
    files = {(r,s):np.load(WORK/f"cm_{r:02}_{s}.npz") for r in ROSTERS for s in range(5)}
    records = files[ROSTERS[0],0]["records"]
    assert len(records)==50 and all(np.array_equal(f["records"],records) for f in files.values())
    rng = np.random.default_rng(20261202)
    draws = (rng.integers(50,size=(10000,50,1)),rng.integers(5,size=(10000,1,5)))
    results, rows, pooled = {}, [], []
    for pair in PAIRS:
        # roster, seed, subject, delta, random sample, arm, truth, prediction
        cm = np.stack([np.stack([files[r,s][pair] for s in range(5)]) for r in ROSTERS])
        assert (cm >= 0).all()
        assert np.array_equal(cm[...,0,:,:].sum(-1),cm[...,1,:,:].sum(-1))
        support = cm[...,0,:,:].sum(-1)
        epochs = support.sum(-1)
        class_valid = support > 0
        f1 = DR.f1_from_cm(cm.astype(np.float64))
        diff = f1[...,0,:]-f1[...,1,:]
        delta = np.where(epochs>0,diff.mean(-1),np.nan)
        def grid(values):
            return mean(mean(values,axis=4),axis=0).transpose(1,0,2)
        overall = grid(delta)
        present = grid(mean(np.where(class_valid,diff,np.nan),axis=-1))
        results[pair] = dict(delta15=interval(overall[:,:,1],draws),delta0=interval(overall[:,:,0],draws),
            delta15_present_classes=interval(present[:,:,1],draws),diagnostics={},classes={})
        for d,margin in enumerate([0,15]):
            e = epochs[:,0,:,d]
            results[pair]["diagnostics"][str(margin)] = dict(
                pairing_instances=int(e.size),empty=int((e==0).sum()),
                median_retained_epochs=float(np.median(e)),missing_class_fraction=float((~class_valid[:,0,:,d][e>0]).any(-1).mean()),
                scorable_subjects=int(np.isfinite(overall[:,:,d]).any(1).sum()))
        for i,name in enumerate(CLASSES):
            valid = class_valid[...,i]
            a,b = [grid(np.where(valid,f1[...,arm,i],np.nan))[:,:,1] for arm in (0,1)]
            results[pair]["classes"][name] = dict(first_f1=float(mean(a)),second_f1=float(mean(b)),
                difference=interval(a-b,draws),scorable_subjects=int(np.isfinite(a).any(1).sum()))
        for n,rec in enumerate(records):
            for s in range(5):
                rows.append(dict(pair=pair,record=rec,seed=s,delta15=overall[n,s,1],
                                 delta0=overall[n,s,0],delta15_present=present[n,s,1]))
        matrices = cm[:,:,:,1].mean(axis=3).sum(axis=2).mean(axis=(0,1))
        for arm,matrix in zip(pair.split("-"),matrices,strict=True):
            for i,truth in enumerate(CLASSES):
                for j,pred in enumerate(CLASSES):
                    pooled.append(dict(pair=pair,arm=arm,truth=truth,prediction=pred,mean_nights_sum=matrix[i,j]))
    data, schemes = nights(), selections()
    overlaps, stage = [], {"D3":[], "D4":[]}
    for r in ROSTERS:
        for rec,(_,y,lo) in data.items():
            blocks = []
            for arm in stage:
                starts = [int(s)-lo for s in schemes.at[(r,rec,arm,0),"starts"].split(";")]
                selected = np.concatenate([np.arange(s,s+20) for s in starts])
                blocks.append(selected)
                stage[arm].append(np.bincount(y[selected],minlength=5))
            overlaps.append(len(np.intersect1d(*blocks))/60)
    a,b = results["D3-D4"]["delta15"]["ci95"]
    decision = ("equivalent_within_1_pp" if a>=-1 and b<=1 else "coverage_leads" if a>0
                else "kmeans_leads" if b<0 else "unresolved")
    previous = json.loads((OUT/"summary.json").read_text())["primary_cover_minus_random_delta15"]
    reproduced = results["D3-D2"]["delta15"]
    assert np.max(np.abs(np.array([previous["estimate"],*previous["ci95"]])-
                         np.array([reproduced["estimate"],*reproduced["ci95"]]))) < .02
    result = dict(nights=50,model_seeds=list(range(5)),fixed_rosters=list(ROSTERS),random_samples=40,
        decision=decision,excludes_coverage_lead_at_least_1_pp=b<1,comparisons=results,
        selections=dict(mean_overlap=float(np.mean(overlaps)),median_overlap=float(np.median(overlaps)),
                        mean_class_counts={arm:dict(zip(CLASSES,np.mean(v,axis=0))) for arm,v in stage.items()}))
    (HERE/"results/summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(pooled).to_csv(HERE/"results/confusion_delta15.csv",index=False)
    pd.DataFrame(rows).to_csv(WORK/"per_subject_seed.csv",index=False)
    print({p:x["delta15"] for p,x in results.items()},decision,flush=True)


if __name__ == "__main__":
    run()
