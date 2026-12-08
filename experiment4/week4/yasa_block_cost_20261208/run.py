import json
from pathlib import Path
import sys
from time import monotonic
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "yasa_selection_20261208"
sys.path.insert(0, str(SRC))
from replay import best_blocks, bootstrap, scores, write

CONFIG = [(f"30m/{k}", k, 60//k, 0) for k in (1,2,3,6,60)]
CONFIG += [(f"45m/w{w}/{k}", k, (90-2*w*k)//k, 1) for w in (0,2,5) for k in (3,6)]


def outcomes(calls, valid):
    asleep = np.flatnonzero(valid & (calls != 0))
    if not len(asleep):
        return np.zeros(3)
    wake = (valid & (calls == 0))[asleep[0]:asleep[-1]+1].sum()
    return np.array([len(asleep)/2, wake/2, 100*(calls[asleep]==4).mean()])


def analyze(row, path):
    with np.load(path) as x:
        p, y, v = x["p"], x["y"], x["valid"]
    full = v & (y >= 0)
    base = p.argmax(1)
    actual = outcomes(y, full)
    baseline_error = abs(actual - outcomes(base, full))
    baseline = scores(y, base, full)[0]
    entropy = -(p*np.log(p.clip(1e-12))).sum(1)
    prefix = np.r_[0,entropy.cumsum()]
    rng=np.random.default_rng(int.from_bytes(path.stem.encode(),"little")+20261208)
    m={}
    picks={}
    for name,k,length,gap in CONFIG:
        starts=np.flatnonzero(np.convolve(v.astype(int),np.ones(length,dtype=int),"valid")==length)
        value=prefix[starts+length]-prefix[starts]
        selected=best_blocks(starts,value,length+gap,k)
        picks[name]=selected.tolist()
        if name=="30m/3":
            assert picks[name]==row["offset_starts"]["global_entropy"]
        def calculate(s):
            assert len(s)==k and (np.diff(s)>=length+gap).all()
            ix=(s[:,None]+np.arange(length)).ravel()
            assert v[ix].all()
            calls=base.copy()
            accepted=ix[full[ix]]
            calls[accepted]=y[accepted]
            return np.r_[scores(y,calls,full)[0]-baseline,
                         (base[accepted]!=y[accepted]).sum(),entropy[ix].sum(),
                         baseline_error-abs(actual-outcomes(calls,full))]
        high=calculate(selected)
        if name=="30m/3":
            np.testing.assert_allclose(high[0]+baseline,row["metrics"]["global_entropy/deferral"],atol=1e-10)
        random=[]
        while len(random)<40:
            s=np.sort(rng.choice(starts,k,replace=False))
            if (np.diff(s)>=length+gap).all():
                random.append(calculate(s))
        random=np.mean(random,axis=0)
        for method,values in (("entropy",high),("random",random),("selection",high-random)):
            for metric,value_ in zip(("f1","errors","entropy","tst","waso","rem"),values,strict=True):
                m[f"{name}/{method}/{metric}"]=float(value_)
    for budget in ("30m",*(f"45m/w{w}" for w in (0,2,5))):
        for method in ("entropy","random","selection"):
            for metric in ("f1","errors","entropy","tst","waso","rem"):
                m[f"{budget}/6-3/{method}/{metric}"]=m[f"{budget}/6/{method}/{metric}"]-m[f"{budget}/3/{method}/{metric}"]
    for k in (1,2,3,6):
        m[f"30m/{k}/entropy_share"]=100*m[f"30m/{k}/entropy/entropy"]/m["30m/60/entropy/entropy"]
    return {"record":row["record"],"cohort":row["cohort"],"metrics":m,"starts":picks}


def main():
    rows=[]
    start=monotonic()
    print("Started 171 nights",flush=True)
    for cohort,n in (("hmc",50),("dod",80),("isruc",41)):
        archived=json.loads((SRC/f"{cohort}_participant.json").read_text())
        assert len(archived)==n
        for row in archived:
            rows.append(analyze(row,SRC/"inputs"/cohort/(row["record"]+".npz")))
            i=len(rows)
            if i in (3,10,171) or i%20==0:
                spent=monotonic()-start
                print(f"{i}/171 | ETA {spent*(171-i)/i:.0f}s plus reporting",flush=True)
    write(OUT/"participants.json",rows)
    groups={"HMC-50":("hmc",),"DOD-80":("dodo","dodh"),"DOD-O":("dodo",),"DOD-H":("dodh",),"ISRUC-41":("isruc",)}
    result={}
    for label,group in groups.items():
        use=[r for r in rows if r["cohort"] in group]
        result[label]={key:bootstrap(use,key) for key in use[0]["metrics"]}
    write(OUT/"summary.json",result)
    print(f"Complete in {monotonic()-start:.1f}s",flush=True)

if __name__=="__main__":
    main()
