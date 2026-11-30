"""Replay frozen Sleep-EDF selections and evaluate them on newly sampled HMC data."""
from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PREVIOUS = OUT.parent/"sleep_edf_allocation_control_20261130"
sys.path.insert(0,str(OUT.parent/"sleep_edf_strong_control_20261130"))
import run_experiment as base
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("allocation_control",PREVIOUS/"run_experiment.py")
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)
control.OUT = OUT
base.OUT = OUT
ARCHIVE = ROOT/"tmp/github-archived-extractor-76779eac"
EXTRACTOR = base.HISTORY/"experiment4/week4/cd_context_20261129/isruc_preflight"
CHECKPOINT = OUT.parent/"budget_external_ying/ckpt_step30000.pt"


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def freeze(device):
    cfg = json.loads((PREVIOUS/"config.json").read_bytes())
    prior_path = OUT.parent/"sleep_edf_strong_control_20261130/config.json"
    assert base.sha(prior_path)==cfg["source_config_sha256"]
    prior = json.loads(prior_path.read_bytes())
    inp = base.Inputs(ROOT,base.HISTORY/"experiment4/week4/cd_context_20261129",base.trainer)
    assert inp.files==prior["selection_inputs"]
    inp.physical_cache(inp.cache(inp.vr_path,base.trainer))
    inp.enable_expansion_features(sorted(inp.anchors))
    have = set(inp.spos)|set(inp.selection_extra)|set(inp.physical)
    plans = base.rebuild(inp,prior["subjects"],have)
    weights = OUT/"weights"
    weights.mkdir(exist_ok=True)
    inventory = []
    for experiment in control.ARMS:
        for ro, assignment in cfg["assignments"][experiment].items():
            anchor,candidates,quota = plans[int(ro)]
            for arm, draws in control.ARMS[experiment].items():
                for draw in range(1,draws+1):
                    unit = PREVIOUS/"units"/f"{int(ro):02d}_{arm}_{draw}.npz"
                    data = base.load(unit)
                    assert data["config_sha256"].item()==base.sha(PREVIOUS/"config.json")
                    chosen = [candidates[k] for k in data["block_ids"]]
                    from collections import Counter
                    assert len(chosen)==8 and Counter(b["subject_id"] for b in chosen)==assignment[arm]
                    assert Counter(int(b["night_third"]) for b in chosen)==quota
                    file = weights/(unit.stem+".pt")
                    if not file.exists():
                        x,y = base.train_arrays(inp,anchor,chosen)
                        assert len(y)==1200+int(data["effective_additions"].item())
                        model,mu,sd = base.trainer.fit(x,y,0,False,device)
                        temp = file.with_suffix(".tmp")
                        torch.save(dict(model=model.state_dict(),mean=torch.from_numpy(mu),std=torch.from_numpy(sd)),temp)
                        temp.replace(file)
                    inventory.append(dict(experiment=experiment,roster=int(ro),arm=arm,draw=draw,
                                          weight=file.name,weight_sha256=base.sha(file),selection_sha256=base.sha(unit)))
            base.log("source_roster_frozen",experiment=experiment,roster=int(ro),fits=len(inventory))
    assert len(inventory)==326
    base.json_out(OUT/"frozen_heads.json",inventory)


def hmc_night(path, annotation):
    import mne
    from scipy.signal import resample_poly
    stages = {"Sleep stage W":0,"Sleep stage N1":1,"Sleep stage N2":2,
              "Sleep stage N3":3,"Sleep stage R":4}
    raw = mne.io.read_raw_edf(path,verbose="ERROR")
    names = {name.upper().replace(" ","").replace("/","-"):name for name in raw.ch_names}
    picks = [next((names[k] for k in opts if k in names),None) for opts in
             (("EEGF4-M1","F4-M1"),("EOGE1-M2","E1-M2"),("EOGE2-M2","E2-M2"))]
    units = [raw._orig_units.get(k) for k in picks]
    if None in picks or raw.info["sfreq"]!=256 or any(u not in ("µV","uV","μV") for u in units):
        raise ValueError(f"Unexpected channels, units or sampling rate: {raw.ch_names}; {units}")
    ann = mne.read_annotations(annotation)
    if raw.info["meas_date"] and ann.orig_time and raw.info["meas_date"] != ann.orig_time:
        raise ValueError("Signal and annotation start times differ")
    n = raw.n_times//(256*30)
    y = np.full(n,-1,dtype=np.int8)
    for start,duration,description in zip(ann.onset,ann.duration,ann.description):
        if description not in stages:
            continue
        first = int(round(start/30))
        count = int(round(duration/30))
        if abs(start-30*first)>0.02 or abs(duration-30*count)>0.02 or count<1:
            raise ValueError(f"Stage annotation off the 30 s grid: {start}, {duration}, {description}")
        if first<0 or first+count>n or np.any(y[first:first+count]>=0):
            raise ValueError("Stage annotations overlap or extend beyond the signal")
        y[first:first+count] = stages[description]
    if (y>=0).sum()<120:
        raise ValueError("Fewer than 120 aligned scored epochs")
    s = raw.get_data(picks=picks,stop=n*256*30)*1e6
    pair = np.stack((s[0],s[1]-s[2]))
    spread = np.percentile(pair,[5,95],axis=1)
    if not np.isfinite(pair).all() or (np.diff(spread,axis=0)<1).any():
        raise ValueError("Nonfinite or effectively flat signal")
    z = resample_poly(pair,25,64,axis=-1).reshape(2,n,3000).transpose(1,0,2)
    return np.ascontiguousarray(z,dtype=np.float32),y,spread.tolist()


def features(records):
    sys.path.insert(0,str(EXTRACTOR))
    from extract_09 import extract, load_extractor
    original,model = load_extractor(SimpleNamespace(archive=ARCHIVE,
                       vendor=ROOT/"experiment3/vendor/EEGDM",checkpoint=CHECKPOINT))
    output = OUT/"features"
    output.mkdir(exist_ok=True)
    qc = []
    for rec in records:
        name = Path(rec).stem
        psg = OUT/"raw"/(name+".edf")
        ann = OUT/"raw"/(name+"_sleepscoring.edf")
        cache = output/(name+".npz")
        receipt = output/(name+".json")
        if not psg.is_file() or not ann.is_file():
            raise FileNotFoundError(f"Incomplete download for {name}")
        provenance = dict(psg=base.sha(psg),annotations=base.sha(ann),checkpoint=base.sha(CHECKPOINT),
                          implementation=base.sha(Path(__file__)))
        if receipt.exists():
            row = json.loads(receipt.read_bytes())
            assert row["provenance"]==provenance
            assert base.sha(cache)==row["features_sha256"]
        else:
            try:
                z,y,spread = hmc_night(psg,ann)
            except ValueError as e:
                qc.append(dict(subject=name,status="excluded",reason=str(e)))
                base.log("hmc_qc_excluded",subject=name,reason=str(e))
                continue
            x = extract(original,model,z)
            base.npz_out(cache,x=x,y=y)
            row = dict(subject=name,status="included",epochs=len(y),scored=int((y>=0).sum()),
                       p05_p95_uv=spread,provenance=provenance,features_sha256=base.sha(cache))
            base.json_out(receipt,row)
        qc.append(row)
        base.log("hmc_features_ready",subject=name,scored=row["scored"],checked=len(qc),total=len(records))
    base.json_out(OUT/"hmc_qc.json",qc)
    accepted = [row["subject"] for row in qc if row["status"]=="included"]
    if len(accepted)<30:
        raise RuntimeError(f"Only {len(accepted)} HMC recordings passed prespecified QC")
    return accepted


def score(device,people):
    windows,signals,labels,groups = [],[],[],[]
    offset = 0
    for i,p in enumerate(people):
        a = base.load(OUT/"features"/(p+".npz"))
        x,y = a["x"],a["y"]
        idx = np.flatnonzero(y>=0)
        windows.append(np.clip(idx[:,None]+np.arange(-1,2),0,len(x)-1)+offset)
        labels.append(y[idx].astype(np.int64))
        signals.append(x)
        groups.append(np.full(len(idx),i,dtype=np.int32))
        offset += len(x)
    x,w,y,g = map(np.concatenate,(signals,windows,labels,groups))
    model = base.trainer.ContextHead(384).to(device).eval()
    assembled = defaultdict(lambda:defaultdict(list))
    frozen = json.loads((OUT/"frozen_heads.json").read_bytes())
    scores = OUT/"scores"
    scores.mkdir(exist_ok=True)
    expected = np.bincount(5*g+y,minlength=5*len(people)).reshape(-1,5)
    for j,item in enumerate(frozen,1):
        path = OUT/"weights"/item["weight"]
        assert base.sha(path)==item["weight_sha256"]
        cache = scores/(path.stem+".npz")
        if cache.exists():
            unit = base.load(cache)
            assert unit["weight_sha256"].item()==item["weight_sha256"]
            np.testing.assert_array_equal(unit["people"],people)
            cm = unit["counts"]
        else:
            state = torch.load(path,map_location="cpu",weights_only=True)
            model.load_state_dict(state["model"])
            pred,_ = base.trainer.infer(model,state["mean"].numpy(),state["std"].numpy(),x,w,device)
            cm = np.bincount(25*g+5*y+pred,minlength=25*len(people)).reshape(-1,5,5)
            base.npz_out(cache,counts=cm,people=people,weight_sha256=item["weight_sha256"])
        np.testing.assert_array_equal(cm.sum(-1),expected)
        assembled[item["experiment"]][item["arm"]].append(cm)
        if j%16==0 or j==len(frozen):
            base.log("scoring_progress",completed=j,total=len(frozen))
    for exp,arm in assembled.items():
        rosters = sorted({row["roster"] for row in frozen if row["experiment"]==exp})
        matrices = {a:np.asarray(v).reshape(len(rosters),control.ARMS[exp][a],len(people),5,5) for a,v in arm.items()}
        control.summarize(exp,matrices,people,rosters)


def main():
    base.log("start",phase=sys.argv[1])
    device = base.trainer.configure("cuda")
    if sys.argv[1]=="freeze":
        freeze(device)
        base.log("frozen",fits=326)
        return
    spec = json.loads((OUT/"hmc_sample.json").read_bytes())
    qc_plan = dict(spec,source_design_sha256=base.sha(PREVIOUS/"config.json"),
                   primary="coverage_minus_random",secondary=["spread_minus_concentrated","coverage_minus_upass"],
                   qc="aligned valid 30 s labels (>=120), F4-M1 / E1-E2 at 256 Hz, calibrated microvolts, finite nonflat channels",
                   use="frozen inference only",extractor_checkpoint_sha256=base.sha(CHECKPOINT))
    base.json_out(OUT/"protocol.json",qc_plan)
    people = features(spec["records"])
    base.trainer.configure("cuda")
    score(device,people)
    base.log("completed",participants=len(people),fits=326)


if __name__=="__main__":
    main()
