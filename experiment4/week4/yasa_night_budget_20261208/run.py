import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
SRC=OUT.parent/"yasa_selection_20261208"
BLOCK=OUT.parent/"yasa_block_cost_20261208"
POLICIES=("random","risk","block","ridge","ridge3","oracle")

def train(x,y,z):
    mean=x.mean(0)
    sd=x.std(0)
    sd[sd==0]=1
    x=(x-mean)/sd
    return y.mean()+((z-mean)/sd)@np.linalg.solve(x.T@x+10*np.eye(x.shape[1]),x.T@(y-y.mean()))

def collect():
    b={r["record"]:r for r in json.loads((BLOCK/"participants.json").read_text())}
    out={}
    for group,n in (("hmc",50),("dod",80),("isruc",41)):
        rows=[]
        for r in json.loads((SRC/f"{group}_participant.json").read_text()):
            name=r["record"]
            with np.load(SRC/"inputs"/group/f"{name}.npz") as f:
                p,v=f["p"],f["valid"]
            h=-(p*np.log(p.clip(1e-12))).sum(1)
            ix=(np.array(r["offset_starts"]["global_entropy"])[:,None]+np.arange(20)).ravel()
            assert len(np.unique(ix))==60 and v[ix].all()
            vi=np.flatnonzero(v)
            top=vi[np.argsort(-h[vi],kind="stable")[:int(np.ceil(len(vi)/4))]]
            feature=[h[v].mean(),h[ix].mean(),np.isin(top,ix).mean(),60/v.sum()]
            gains=[b[name]["metrics"][f"30m/3/entropy/{m}"] for m in ("f1","tst","waso","rem")]
            assert abs(gains[0]-(r["metrics"]["global_entropy/deferral"]-r["metrics"]["zero_full"]))<1e-10
            rows.append((name,r["cohort"],feature,gains))
        out[group]=sorted(rows)
        assert len(rows)==n
    return out

def evaluate(rows,pred):
    n=len(rows)
    x=np.array([r[2] for r in rows])
    y=np.array([r[3] for r in rows])
    s=np.c_[x[:,0],x[:,1],pred,y[:,0]]
    groups=np.array([r[1] for r in rows])
    rng=np.random.default_rng(20261208)
    boot=np.concatenate([rng.choice(ix,size=(10000,len(ix)))
                         for g in sorted(set(groups)) if len(ix:=np.flatnonzero(groups==g))],axis=1)
    indices=np.vstack([np.arange(n),np.sort(boot,axis=1)])
    result={}
    for percent in (25,50,75):
        k=n*percent//100
        values={"random":y[indices].mean(1)*k/n}
        chosen={}
        for col,key in enumerate(POLICIES[1:]):
            choice=indices[np.arange(len(indices))[:,None],
                           np.argsort(-s[indices,col],axis=1,kind="stable")[:,:k]]
            assert choice.shape==(10001,k)
            values[key]=y[choice].sum(1)/n
            chosen[key]=[rows[i][0] for i in choice[0]]
        def summary(a):
            return [{"mean":float(a[0,i]),"ci95":np.quantile(a[1:,i],[.025,.975]).tolist()} for i in range(4)]
        result[percent]={"n_reviewed":k,"gains":{key:summary(v) for key,v in values.items()},
                         "contrasts":{f"ridge-{key}":summary(values["ridge"]-values[key]) for key in POLICIES if key!="ridge"},
                         "selected":chosen}
    return result

def main():
    rows=collect()
    x=np.array([r[2] for r in rows["hmc"]])
    y=np.array([r[3][0] for r in rows["hmc"]])
    fold=np.random.default_rng(20261208).permutation(len(x))%5
    result={}
    for group,items in rows.items():
        z=np.array([r[2] for r in items])
        pred=np.zeros((len(z),2))
        for c,d in enumerate((4,3)):
            if group=="hmc":
                for i in range(5):
                    train_index=fold!=i
                    pred[~train_index,c]=train(x[train_index,:d],y[train_index],x[~train_index,:d])
            else:
                pred[:,c]=train(x[:,:d],y,z[:,:d])
        result[group]=evaluate(items,pred)
        print(group,len(items),"complete",flush=True)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    def show(v):
        a,b=v["ci95"]
        return f"{v['mean']:+.2f} [{a:+.2f}, {b:+.2f}]"
    lines=["# 两级预算分配结果","","全队列逐人等权 Macro-F1 增益，百分点。括号为固定排序模型的配对 95% 区间。"]
    for percent in (25,50,75):
        lines += ["",f"## 复核 {percent}%（向下取整）","","| 队列 | 晚数 | 随机 | 整夜熵 | 块熵 | 四特征岭 | 三特征岭 | 事后最优 | 四特征减整夜熵 | 四特征减块熵 | 四特征减随机 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for group,table in result.items():
            q=table[percent]
            vals=[show(q["gains"][k][0]) for k in POLICIES]
            vals.extend(show(q["contrasts"][f"ridge-{k}"][0]) for k in ("risk","block","random"))
            lines.append("| "+" | ".join([group.upper(),str(q["n_reviewed"]),*vals])+" |")
    lines += ["","各队列 TST、WASO、REM 占比的 MAE 改善及所选晚名单见 summary.json。"]
    (OUT/"results.md").write_text("\n".join(lines)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
