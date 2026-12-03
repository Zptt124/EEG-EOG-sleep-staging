"""Recreate each independent calibration, retaining only local common-mask counts."""
import argparse
import time
from inputs import *
from evaluate import CLASSES

PAIRS = {"D3-D4": (0, [1]), "D4-D2": (1, range(2,42)), "D3-D2": (0, range(2,42))}


def counts(y, pred, starts, pilot=False):
    masks = np.ones((2,42,len(y)),bool)
    for i, triple in enumerate(starts):
        for s in triple:
            for d, margin in enumerate((0,30)):
                masks[d,i,max(0,s-margin):s+20+margin] = False
    result = {}
    for pair,(a,other) in PAIRS.items():
        b = list(other)
        cm = np.empty((2,len(b),2,5,5),np.int32)
        for d in range(2):
            common = masks[d,a] & masks[d,b]
            if pilot:
                epoch = np.arange(len(y))[:,None]
                margin = (0,30)[d]
                for sample,j in enumerate(b):
                    bounds = np.concatenate([starts[a],starts[j]])
                    keep = ~((epoch >= bounds-margin) & (epoch < bounds+20+margin)).any(1)
                    assert np.array_equal(keep,common[sample])
            for arm, p in enumerate([np.broadcast_to(pred[a],(len(b),len(y))),pred[b]]):
                cm[d,:,arm] = DR.cm_f1(p,np.eye(5,dtype=np.float32)[y],common)[0]
            assert np.array_equal(cm[d,:,0].sum(-1),cm[d,:,1].sum(-1))
            assert np.array_equal(cm[d,:,0].sum((1,2)), common.sum(1))
        result[pair] = cm
    return result


def run(pilot):
    if not pilot and not (HERE / "inputs.json").is_file():
        raise RuntimeError("Run the input audit before formal calibration")
    torch.set_num_threads(4)
    data = nights()
    records = list(data)
    if pilot:
        by_length = sorted(records,key=lambda r:(len(data[r][1]),r))
        records = [by_length[0],by_length[-1]]
    schemes = selections()
    idx, source, pos = load_source()
    replay = pd.read_csv(ASSETS / "replay_index.csv.gz")
    engine,_ = V.load_engine(str(D / "04_calibrate.py"))
    start_time = time.monotonic()
    for r in ROSTERS[:1] if pilot else ROSTERS:
        src = replay[(replay.roster==r)&(replay.step<200)].sort_values(["step","slot"])
        assert not src.duplicated(["step","slot"]).any() and src.groupby("step").size().nunique()==1
        ids = np.array([[pos.get((rec,e),pos[(rec,c)]) for e in (c-1,c,c+1)]
                        for rec,c in zip(src.record_id,src.epoch_index)])
        assert np.array_equal(idx.iloc[ids[:,1]].y_true.to_numpy(),src.stage.to_numpy())
        ry = torch.tensor(src.stage.to_numpy(),device="cuda").reshape(200,-1)
        starts = {}
        for rec in records:
            starts[rec] = np.asarray([[int(s)-data[rec][2] for s in schemes.at[(r,rec,a,i),"starts"].split(";")]
                for a,i in [("D3",0),("D4",0)]+[("D2",i) for i in range(40)]])
        for seed in range(1 if pilot else 5):
            base = torch.load(OUT / f"seed_{seed}.pt",weights_only=False)
            model = V.ContextHead(384).eval()
            model.load_state_dict(base["state_dict"])
            def hidden(x):
                h = V.hidden(model,np.asarray(base["mean"],np.float32),np.asarray(base["std"],np.float32),x)
                return torch.cat([h,torch.ones(len(h),1)],dim=1)
            rh = hidden(source[ids]).reshape(200,-1,129).cuda()
            init = torch.cat([model.out.weight.detach(),model.out.bias.detach()[:,None]],dim=1).cuda()
            rows = {k:[] for k in PAIRS}
            seconds = {}
            for start in range(0,len(records),10):
                batch = records[start:start+10]
                features, labels, all_h = [],[],[]
                for rec in batch:
                    x,y,lo = data[rec]
                    h = hidden(x[V.k1(len(x))[lo:lo+len(y)]])
                    ix = (starts[rec][:,:,None]+np.arange(20)).reshape(42,60)
                    features.append(h[ix])
                    labels.append(torch.tensor(y[ix]))
                    all_h.append(h)
                hh, yy = torch.stack(features).cuda(),torch.stack(labels).cuda()
                weights = []
                groups = [("D3",slice(0,1)),("D4",slice(1,2)),("D2",slice(2,42))] if pilot else [("joint",slice(None))]
                for name,sl in groups:
                    torch.cuda.synchronize()
                    t = time.monotonic()
                    h = hh[:,sl].reshape(-1,60,129)
                    y = yy[:,sl].reshape(-1,60)
                    w = engine(init,h,y,torch.ones_like(y,dtype=torch.bool),rh,ry,.003,1.,.1,.1,[200])[200]
                    weights.append(w.cpu().reshape(len(batch),-1,5,129))
                    seconds[name] = time.monotonic()-t
                weights = torch.cat(weights,dim=1)
                if pilot:
                    t = time.monotonic()
                    h, y = hh.reshape(-1,60,129), yy.reshape(-1,60)
                    joint = engine(init,h,y,torch.ones_like(y,dtype=torch.bool),rh,ry,.003,1.,.1,.1,[200])[200]
                    joint = joint.cpu().reshape(len(batch),42,5,129)
                    seconds["joint"] = time.monotonic()-t
                    torch.testing.assert_close(weights,joint,atol=1e-5,rtol=1e-4)
                for rec,h,w in zip(batch,all_h,weights):
                    pred = torch.einsum("nd,bkd->bnk",h,w).argmax(-1).numpy()
                    cm = counts(data[rec][1],pred,starts[rec],pilot)
                    for k in rows:
                        rows[k].append(cm[k])
            ref = pd.read_csv(OUT / f"eval_{seed}_r{r:02}.csv").set_index("record").loc[records,"delta15"]
            f = DR.f1_from_cm(np.array(rows["D3-D2"])[:,1])
            delta = (f[:,:,0]-f[:,:,1]).mean((1,2))
            error = float(np.max(np.abs(ref.to_numpy()-delta)))
            if error > .02:
                raise ValueError(f"Prior per-night replay differs by {error} pp")
            if pilot:
                report = dict(records=records,epochs=[len(data[k][1]) for k in records],fit_seconds=seconds,
                    elapsed_after_input_seconds=time.monotonic()-start_time,peak_cuda_MB=torch.cuda.max_memory_allocated()/1e6,
                    max_d3_d2_reproduction_error_pp=error)
                (HERE/"pilot.json").write_text(json.dumps(report,indent=2)+"\n")
                print(report,flush=True)
            else:
                destination = WORK / f"cm_{r:02}_{seed}.npz"
                temporary = destination.with_suffix(".tmp.npz")
                np.savez_compressed(temporary,records=records,**rows)
                temporary.replace(destination)
                print(r,seed,round(time.monotonic()-start_time,1),error,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    run(parser.parse_args().pilot)
