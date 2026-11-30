"""Fixed-budget Sleep-EDF participant and block comparisons."""
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter
import csv
import json
import sys

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / "sleep_edf_strong_control_20261130"
sys.path.insert(0,str(OLD))
import run_experiment as base
import numpy as np
import torch

base.OUT = OUT
SEED = 2026113007
ARMS = {"allocation": {"spread":3,"concentrated_a":3,"concentrated_b":3},
        "selection": {"coverage":3,"random":3,"upass_block":1}}
CONTRASTS = {"allocation": {"spread_minus_concentrated":{"spread":1,"concentrated_a":-.5,"concentrated_b":-.5}},
             "selection": {"coverage_minus_random":{"coverage":1,"random":-1},
                           "coverage_minus_upass":{"coverage":1,"upass_block":-1}}}


class Quotas:
    def __init__(self, blocks, people, thirds):
        names = sorted(people)
        self.people = tuple(people[p] for p in names)
        self.thirds = tuple(thirds[t] for t in (1,2,3))
        self.cells = [3*names.index(b["subject_id"])+int(b["night_third"])-1
                      if b["subject_id"] in people else -1 for b in blocks]
        counts = Counter(self.cells)
        self.capacity = tuple(counts[j] for j in range(3*len(names)))
        self.feasible = lru_cache(maxsize=None)(self._feasible)

    def _feasible(self, people, thirds, capacity):
        if any(sum(capacity[t::3]) < q for t,q in enumerate(thirds)):
            return False
        for i,n in enumerate(people):
            if n:
                break
        else:
            return not any(thirds)
        remaining = people[:i]+(0,)+people[i+1:]
        for slots in combinations_with_replacement(range(3),n):
            counts = tuple(slots.count(t) for t in range(3))
            rest = tuple(q-k for q,k in zip(thirds,counts))
            if min(rest) >= 0 and all(k<=capacity[3*i+t] for t,k in enumerate(counts)):
                if self.feasible(remaining,rest,capacity[:3*i]+(0,0,0)+capacity[3*i+3:]):
                    return True
        return False

    def possible(self):
        return self.feasible(self.people,self.thirds,self.capacity)

    def pick(self, choose):
        people,thirds,capacity = self.people,self.thirds,self.capacity
        used = set()
        for step in range(8):
            states = {}
            for cell in sorted(set(self.cells)-{-1}):
                i,t = divmod(cell,3)
                if people[i] and thirds[t] and capacity[cell]:
                    p = people[:i]+(people[i]-1,)+people[i+1:]
                    q = thirds[:t]+(thirds[t]-1,)+thirds[t+1:]
                    c = capacity[:cell]+(capacity[cell]-1,)+capacity[cell+1:]
                    if not p[i]:
                        c = c[:3*i]+(0,0,0)+c[3*i+3:]
                    if self.feasible(p,q,c):
                        states[cell] = p,q,c
            legal = np.array([j for j,c in enumerate(self.cells) if c in states and j not in used])
            assert legal.size
            j = int(choose(legal))
            used.add(j)
            people,thirds,capacity = states[self.cells[j]]
            yield j
        assert not any(people) and not any(thirds)


def allocate(ro, blocks, quota, experiment):
    rng = np.random.default_rng([SEED,ro,1 if experiment=="allocation" else 2])
    pool = sorted({b["subject_id"] for b in blocks})
    need = 8 if experiment=="allocation" else 5
    if len(pool)<need:
        return None,0
    tried = set()
    for attempt in range(1,20001):
        p = rng.choice(pool,need,replace=False).tolist()
        if need==8:
            key = tuple(sorted((tuple(sorted(p[:4])),tuple(sorted(p[4:])))))
            design = {"spread":dict.fromkeys(p,1),"concentrated_a":dict.fromkeys(p[:4],2),
                      "concentrated_b":dict.fromkeys(p[4:],2)}
        else:
            key = tuple(sorted(p[:3])),tuple(sorted(p[3:]))
            design = dict.fromkeys(ARMS[experiment],dict(zip(p,(2,2,2,1,1))))
        if key in tried:
            continue
        tried.add(key)
        checks = {tuple(sorted(a.items())):a for a in design.values()}
        if all(Quotas(blocks,a,quota).possible() for a in checks.values()):
            return design,attempt
    return None,20000


def select(inp,roster,anchor,quota,people,arm,draw,device):
    seed = 2026112922 if arm=="coverage" else SEED
    rng = np.random.default_rng([seed,roster.roster,draw])
    selected = []
    if arm=="coverage":
        coverage = roster.coverage0.copy()
    if arm=="upass_block":
        raw = torch.from_numpy(base.windows(inp,roster.keys)).to(device)

    def choose(legal):
        if arm=="coverage":
            gain = np.maximum(roster.sim[legal],coverage).mean(1)-coverage.mean()
            top = legal[np.argsort(-gain,kind="stable")[:3]]
            return top[rng.integers(len(top))]
        if arm=="upass_block":
            x,y = base.train_arrays(inp,anchor,selected)
            scores,_ = base.query_scores(x,y,raw,device)
            return legal[np.argmax(scores[roster.indices[legal]].mean(1))]
        return legal[rng.integers(len(legal))]

    state = Quotas(roster.blocks,people,quota)
    for j in state.pick(choose):
        selected.append(roster.blocks[j])
        if arm=="coverage":
            coverage = np.maximum(coverage,roster.sim[j])
    return selected


def summarize(exp, matrices, people, rosters):
    n,r = len(people),len(rosters)
    average = {a:base.stages(m.sum(2)).mean() for a,m in matrices.items()}
    individuals = {a:base.stages(m).mean((0,1,3)) for a,m in matrices.items()}
    flat = {a:np.moveaxis(m,2,0).reshape(n,-1).astype(float) for a,m in matrices.items()}
    terms = CONTRASTS[exp]
    boot = {k:[] for k in terms}
    fixed = {k:[] for k in terms}
    rng = np.random.default_rng(SEED)
    for start in range(0,10000,64):
        size = min(64,10000-start)
        weights = rng.multinomial(n,np.full(n,1/n),size=size)
        sampled = rng.integers(r,size=(size,r,1))
        ids = np.arange(size)[:,None,None]
        common = rng.integers(3,size=(size,r,3))
        scores,conditioned = {},{}
        for a,m in matrices.items():
            d = m.shape[1]
            f = base.stages((weights@flat[a]).reshape(size,r,d,5,5)).mean(-1)
            draws = common if exp=="allocation" else rng.integers(d,size=(size,r,d))
            scores[a] = f[ids,sampled,draws].mean((1,2))
            conditioned[a] = f.mean((1,2))
        for name,weights in terms.items():
            boot[name].extend(sum(w*scores[a] for a,w in weights.items()))
            fixed[name].extend(sum(w*conditioned[a] for a,w in weights.items()))
    results,rows = {},[]
    for name,weights in terms.items():
        results[name] = dict(delta_pp=float(sum(w*average[a] for a,w in weights.items())),
                             ci95_pp=np.percentile(boot[name],[2.5,97.5]).tolist(),
                             fixed_rosters_ci95_pp=np.percentile(fixed[name],[2.5,97.5]).tolist())
        rows.extend(dict(contrast=name,participant=p,delta_pp=float(v))
                    for p,v in zip(people,sum(w*individuals[a] for a,w in weights.items())))
    base.csv_out(OUT/f"{exp}_participants.csv",rows)
    base.npz_out(OUT/f"{exp}_counts.npz",participants=people,rosters=rosters,**matrices)
    base.json_out(OUT/f"{exp}_summary.json",dict(rosters=rosters,participants=people,contrasts=results,
                  arms={a:dict(macro_f1_pct=float(v),fits=int(np.prod(matrices[a].shape[:2]))) for a,v in average.items()}))


def execute(exp,assignments,plans,inp,device,evaluation,people,lock):
    started = perf_counter()
    ev,axes,groups,truth,expected = evaluation
    units = OUT/"units"
    units.mkdir(exist_ok=True)
    matrices = {a:[] for a in ARMS[exp]}
    rows,blocks = [],[]
    for index,(ro,design) in enumerate(assignments.items(),1):
        anchor,candidates,quota = plans[ro]
        roster = base.Roster(ro,candidates,anchor,inp.canonical)
        if exp=="selection":
            roster.prepare_distances()
        anchor_people = {b["subject_id"] for b in anchor}
        for arm,draws in ARMS[exp].items():
            arm_counts = []
            for draw in range(1,draws+1):
                path = units/f"{ro:02d}_{arm}_{draw}.npz"
                if path.exists():
                    unit = base.load(path)
                    assert unit["config_sha256"].item()==lock
                    chosen = [candidates[k] for k in unit["block_ids"]]
                    counts,effective = unit["counts"],int(unit["effective_additions"].item())
                else:
                    chosen = select(inp,roster,anchor,quota,design[arm],arm,draw,device)
                    x,y = base.train_arrays(inp,anchor,chosen)
                    effective = len(y)-1200
                    model,mu,sd = base.trainer.fit(x,y,0,False,device)
                    pred,_ = base.trainer.infer(model,mu,sd,ev.reshape(-1,384),axes,device)
                    counts = np.bincount(25*groups+5*truth+pred,minlength=expected.size*5).reshape(-1,5,5)
                    base.npz_out(path,counts=counts,block_ids=[b["block_id"] for b in chosen],
                                 effective_additions=effective,config_sha256=lock)
                np.testing.assert_array_equal(counts.sum(-1),expected)
                assert len({b["block_id"] for b in chosen})==8
                assert Counter(b["subject_id"] for b in chosen)==design[arm]
                assert Counter(int(b["night_third"]) for b in chosen)==quota
                new = set(design[arm])-anchor_people
                rows.append(dict(roster=ro,arm=arm,draw=draw,new_participants=len(new),
                                 effective_additions=effective,macro_f1_pct=float(base.stages(counts.sum(0)).mean())))
                blocks.extend(dict(roster=ro,arm=arm,draw=draw,step=i,block_id=b["block_id"],
                                   subject_id=b["subject_id"],night_third=b["night_third"])
                              for i,b in enumerate(chosen,1))
                arm_counts.append(counts)
            matrices[arm].append(arm_counts)
        base.log("roster_complete",experiment=exp,completed=index,total=len(assignments),fits=len(rows),
                 seconds=round(perf_counter()-started,2))
    base.csv_out(OUT/f"{exp}_units.csv",rows)
    base.csv_out(OUT/f"{exp}_blocks.csv",blocks)
    summarize(exp,{a:np.asarray(m) for a,m in matrices.items()},people,list(assignments))
    base.log("experiment_complete",experiment=exp,fits=len(rows),seconds=round(perf_counter()-started,2))


def main():
    start = perf_counter()
    base.log("preparing")
    prior = json.loads((OLD/"config.json").read_bytes())
    device = base.trainer.configure("cuda")
    inp = base.Inputs(base.ROOT,base.HISTORY/"experiment4/week4/cd_context_20261129",base.trainer)
    assert inp.files==prior["selection_inputs"]
    inp.physical_cache(inp.cache(inp.vr_path,base.trainer))
    inp.enable_expansion_features(sorted(inp.anchors))
    have = set(inp.spos)|set(inp.selection_extra)|set(inp.physical)
    people = prior["subjects"]
    plans = base.rebuild(inp,people,have)
    old_plans = {r:dict(anchor=[[b["record_id"],b["first_epoch"]] for b in a],candidates=sorted(c),quota=q)
                 for r,(a,c,q) in plans.items()}
    assert json.loads(json.dumps(old_plans))==prior["plans"]
    assignments = {exp:{} for exp in ARMS}
    audit = []
    for exp in ARMS:
        for ro,(_,candidates,quota) in plans.items():
            design,attempts = allocate(ro,list(candidates.values()),quota,exp)
            audit.append(dict(experiment=exp,roster=ro,feasible=design is not None,attempts=attempts))
            if design is not None:
                assignments[exp][ro] = design
    base.csv_out(OUT/"feasibility.csv",audit)
    config = OUT/"config.json"
    obj = dict(seed=SEED,source_config_sha256=base.sha(OLD/"config.json"),
               implementation_sha256=base.sha(Path(__file__)),assignments=assignments,draws=ARMS,
               primary=["spread_minus_concentrated","coverage_minus_random"],
               random_rule="Uniform among blocks permitting completion of all quotas",
               evaluation="Same development set with unlabeled exposure during feature pretraining")
    if config.exists():
        assert json.loads(config.read_bytes())==json.loads(json.dumps(obj))
    else:
        base.json_out(config,obj)
    lock = base.sha(config)
    base.log("locked",rosters={a:len(d) for a,d in assignments.items()},
             fits={a:len(d)*sum(ARMS[a].values()) for a,d in assignments.items()},config_sha256=lock)
    idx = OLD/"evaluation_index.csv"
    assert base.sha(idx)==prior["evaluation_sha256"]
    with idx.open(newline="",encoding="utf-8-sig") as stream:
        accepted = list(csv.DictReader(stream))
    keys = [(row["record_id"],int(row["epoch_index"])) for row in accepted]
    ev = base.windows(inp,keys)
    axes = np.arange(len(keys)*3).reshape(-1,3)
    truth = np.array([int(row["y_true"]) for row in accepted])
    groups = np.array([people.index(row["subject_id"]) for row in accepted])
    expected = np.bincount(groups*5+truth,minlength=len(people)*5).reshape(-1,5)
    for exp,design in assignments.items():
        if design:
            execute(exp,design,plans,inp,device,(ev,axes,groups,truth,expected),people,lock)
    base.log("completed",seconds=round(perf_counter()-start,2))


if __name__=="__main__":
    main()

