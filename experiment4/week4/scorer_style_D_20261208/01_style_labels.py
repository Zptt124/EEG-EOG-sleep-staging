"""D（12-08）：评分者风格是否存在——只用标签（DOD 五位专家、ISRUC-I 两位专家），不跑模型。

规则见 prelock_scorer_style.md 第 A 节。
"""
import argparse
import glob
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

STAGES = ["W", "N1", "N2", "N3", "REM"]
NB, NSPLIT = 10000, 1000
LOW_AMP = {1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 15, 16, 18, 22, 24, 26, 40}


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def build_consensus(ranked):
    # 照搬 dreem-learning-evaluation/evaluation.py::build_consensus_hypnogram（平票取排名第一者）
    arr = np.array(ranked) + 1
    n = arr.shape[1]
    prob = np.zeros((6, n))
    for h in arr:
        prob[h, range(n)] += 1
    cons = np.argmax(prob, 0)
    ties = (prob == prob[cons, range(n)]).sum(0) > 1
    cons[ties] = arr[0][ties]
    return cons - 1


def soft_agreement(h, others):
    # 照搬 compute_soft_agreement
    prob = np.zeros((6, len(h)))
    for o in others:
        prob[np.array(o) + 1, range(len(h))] += 1
    prob = prob / prob.max(0)
    return prob[np.array(h) + 1, range(len(h))].mean()


def load_dod(root, cohort):
    d = Path(root) / cohort
    names = sorted(p.name for p in (d / "scorer_1").glob("*.json"))
    nights = {}
    for nm in names:
        hs = []
        for s in range(1, 6):
            h = np.array(json.loads((d / f"scorer_{s}" / nm).read_text()), dtype=int)
            hs.append(h)
        if len({len(h) for h in hs}) != 1:
            fail(f"{cohort}/{nm}: scorer lengths differ {[len(h) for h in hs]}")
        if not all(np.isin(h, range(-1, 5)).all() for h in hs):
            fail(f"{cohort}/{nm}: unexpected label codes")
        nights[nm] = np.stack(hs)
    return nights


def dev_vec(h, ref):
    m = (h >= 0) & (ref >= 0)
    if m.sum() == 0:
        return None
    return 100 * (np.bincount(h[m], minlength=5) - np.bincount(ref[m], minlength=5)) / m.sum()


def boot_mean(D, rng):
    n = len(D)
    idx = rng.integers(0, n, (NB, n))
    bm = D[idx].mean(1)
    return D.mean(0), np.percentile(bm, 2.5, 0), np.percentile(bm, 97.5, 0)


def analyse(name, devs, scorers, rng, min_cells, need_split):
    """devs: {scorer: [N_nights,5]}（各 scorer 夜序一致）。"""
    cells, sig = [], 0
    for s in scorers:
        D = devs[s]
        mu, lo, hi = boot_mean(D, rng)
        for k in range(5):
            same = float(np.mean(np.sign(D[:, k]) == np.sign(mu[k]))) if mu[k] != 0 else float("nan")
            ok = abs(mu[k]) >= 2 and (lo[k] > 0 or hi[k] < 0)
            sig += ok
            cells.append(dict(scorer=s, stage=STAGES[k], mean=round(float(mu[k]), 3), lo=round(float(lo[k]), 3),
                              hi=round(float(hi[k]), 3), same_sign_frac=round(same, 3), meets=bool(ok)))
    res = dict(dataset=name, nights=int(len(devs[scorers[0]])), cells=cells, n_cells_meeting=int(sig))
    if need_split:
        N = len(devs[scorers[0]])
        rs = []
        for _ in range(NSPLIT):
            perm = rng.permutation(N)
            a, b = perm[: N // 2], perm[N // 2:]
            va = np.concatenate([devs[s][a].mean(0) for s in scorers])
            vb = np.concatenate([devs[s][b].mean(0) for s in scorers])
            rs.append(np.corrcoef(va, vb)[0, 1])
        rs = np.array(rs)
        res["split_half_r"] = dict(median=round(float(np.median(rs)), 3), p2_5=round(float(np.percentile(rs, 2.5)), 3),
                                   p97_5=round(float(np.percentile(rs, 97.5)), 3))
        present = sig >= min_cells and np.median(rs) >= 0.6
    else:
        present = sig >= min_cells
    res["verdict"] = "style_present" if present else "style_absent"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dod-root", required=True)
    ap.add_argument("--isruc-release", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(20261208))
    results = {}

    for cohort, expect in (("dodh", 25), ("dodo", 55)):
        nights = load_dod(a.dod_root, cohort)
        if len(nights) != expect:
            fail(f"{cohort}: {len(nights)} nights, expected {expect}")
        # 排名：每位专家对其余 4 人的平均 soft agreement（本组所有晚）
        sa = {s: np.mean([soft_agreement(H[s], [H[t] for t in range(5) if t != s]) for H in nights.values()])
              for s in range(5)}
        devs = {s + 1: [] for s in range(5)}
        agree = {s + 1: [] for s in range(5)}
        for nm, H in nights.items():
            for s in range(5):
                others = sorted([t for t in range(5) if t != s], key=lambda t: -sa[t])
                ref = build_consensus([H[t] for t in others])
                v = dev_vec(H[s], ref)
                if v is None:
                    fail(f"{cohort}/{nm}: empty mask for scorer {s + 1}")
                devs[s + 1].append(v)
                m = (H[s] >= 0) & (ref >= 0)
                agree[s + 1].append(float((H[s][m] == ref[m]).mean()))
        devs = {s: np.array(v) for s, v in devs.items()}
        res = analyse(cohort, devs, [1, 2, 3, 4, 5], rng, 3, True)
        res["soft_agreement_rank"] = {str(s + 1): round(float(v), 4) for s, v in sa.items()}
        res["accuracy_vs_others_consensus"] = {str(s): round(float(np.mean(v)), 4) for s, v in agree.items()}
        results[cohort] = res
        print(f"{cohort}: {len(nights)} nights, cells meeting {res['n_cells_meeting']}, "
              f"split-half r {res['split_half_r']}, verdict {res['verdict']}", flush=True)

    # ISRUC-I：82 晚主分析，窗口 [lights_off, lights_on)
    devs = {1: [], 2: []}
    agree = []
    recs = []
    for zp in sorted(glob.glob(str(Path(a.isruc_release) / "ISRUC_I_npz_*.zip"))):
        with zipfile.ZipFile(zp) as z:
            for nm in sorted(n for n in z.namelist() if n.endswith(".npz")):
                sid = int(Path(nm).stem.split("_")[-1])
                if sid == 8 or sid in LOW_AMP:
                    continue
                d = np.load(io.BytesIO(z.read(nm)))
                lo, hi = int(d["lights_off_epoch"]), int(d["lights_on_epoch"])
                y1 = d["labels"][lo:hi].astype(int)
                y2 = d["labels_scorer2"][lo:hi].astype(int)
                devs[1].append(dev_vec(y1, y2))
                devs[2].append(dev_vec(y2, y1))
                m = (y1 >= 0) & (y2 >= 0)
                agree.append(float((y1[m] == y2[m]).mean()))
                recs.append(sid)
    if len(recs) != 82:
        fail(f"ISRUC: {len(recs)} nights, expected 82")
    devs = {s: np.array(v) for s, v in devs.items()}
    res = analyse("isruc_I", {1: devs[1]}, [1], rng, 1, False)
    res["note"] = "scorer 1 minus scorer 2; scorer 2 deviations are the exact negatives"
    res["pairwise_accuracy_mean"] = round(float(np.mean(agree)), 4)
    results["isruc_I"] = res
    print(f"isruc_I: 82 nights, stages meeting {res['n_cells_meeting']}, verdict {res['verdict']}", flush=True)

    (out / "style_summary.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'style_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
