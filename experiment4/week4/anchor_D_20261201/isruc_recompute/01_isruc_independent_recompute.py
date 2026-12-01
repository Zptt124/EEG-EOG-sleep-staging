"""D: ISRUC 主表独立复算（V − R、V − k-center）。

不读 C 的三臂计数包做计算：从三臂原始逐段预测 + B Release 的专家 1 真值重建逐人混淆计数，
再用 D 自己写的配对 bootstrap（评估者、名单两臂共同重抽；名单内重复两臂独立重抽）。
C 的计数包与 C 的 analysis_isruc.compare 只用于事后核对（逐元素比对 + 同一 RNG 序列复现公布区间）。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["coverage", "kcenter", "random"]


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def macro_f1_pp(cm):
    # cm [..., 5, 5]，行真值列预测；F1 分母为 0 记 0
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    den = cm.sum(-1) + cm.sum(-2)
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return 100 * f1.mean(-1)


def boot(cnt, seed, reps):
    """cnt: [2 arms, R, D, S, 5, 5]（只含主评估者）。D 自己的实现，循环逐次抽样。"""
    _, R, Dn, S = cnt.shape[:4]
    rng = np.random.default_rng(seed)
    flat = np.moveaxis(cnt, 3, 0).reshape(S, -1).astype(float)
    out = np.empty(reps)
    for b in range(reps):
        w = np.bincount(rng.integers(S, size=S), minlength=S)
        f1 = macro_f1_pp((w @ flat).reshape(2, R, Dn, 5, 5))
        rs = rng.integers(R, size=R)
        d0 = rng.integers(Dn, size=(R, Dn))
        d1 = rng.integers(Dn, size=(R, Dn))
        out[b] = (f1[0][rs[:, None], d0] - f1[1][rs[:, None], d1]).mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-fits", required=True)
    ap.add_argument("--d-fits", required=True)
    ap.add_argument("--eval-index", required=True)
    ap.add_argument("--b-npz", required=True)
    ap.add_argument("--fit-input", required=True)
    ap.add_argument("--rosters", required=True)
    ap.add_argument("--c-counts", required=True)
    ap.add_argument("--c-results", required=True)
    ap.add_argument("--c-analysis", required=True)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ev = pd.read_csv(a.eval_index)
    ev_sha = sha(a.eval_index)
    # 真值：直接从 B 的逐晚 NPZ 按 (record, epoch_index) 取专家 1 标签
    truth = np.empty(len(ev), dtype=np.int64)
    for rec, g in ev.groupby("record_id", sort=False):
        z = np.load(Path(a.b_npz) / f"{rec}.npz", allow_pickle=False)
        pos = pd.Series(np.arange(len(z["epoch_index"])), index=z["epoch_index"])
        if not g["epoch_index"].isin(pos.index).all():
            fail(f"{rec}: evaluation epochs missing in B npz")
        truth[g.index.values] = z["labels"][pos.loc[g["epoch_index"]].values]
    if truth.min() < 0 or truth.max() > 4:
        fail("truth outside 0..4 on evaluation centers")
    fi = np.load(a.fit_input, allow_pickle=False)
    truth_match = bool(np.array_equal(truth, fi["eval_truth"].astype(np.int64)))
    print(f"truth from B npz == fit_input eval_truth: {truth_match}", flush=True)
    if not truth_match:
        fail("truth mismatch between B npz and fit input")

    subjects = np.array(sorted(ev["subject_id"].unique()))
    s_pos = np.searchsorted(subjects, ev["subject_id"].values)
    role = ev.groupby("subject_id")["role"].first().reindex(subjects).values
    main_mask = role == "main_evaluation"
    print(f"subjects {len(subjects)}, main {main_mask.sum()}, small {(~main_mask).sum()}, centers {len(ev)}", flush=True)

    cnt = np.zeros((3, 26, 10, len(subjects), 5, 5), dtype=np.int64)
    fit_rows = []
    for ai, arm in enumerate(ARMS):
        d = Path(a.d_fits if arm == "random" else a.c_fits)
        for r in range(1, 27):
            for k in range(1, 11):
                f = d / f"{r:02d}_{k:02d}_{arm}.npz"
                if not f.exists():
                    fail(f"missing fit {f}")
                z = np.load(f, allow_pickle=False)
                if str(z["evaluation_index_sha256"]) != ev_sha:
                    fail(f"{f.name}: evaluation index sha mismatch")
                p = z["predictions"].astype(np.int64)
                if p.shape != (len(ev),) or p.max() > 4:
                    fail(f"{f.name}: bad predictions")
                np.add.at(cnt[ai, r - 1, k - 1], (s_pos, truth, p), 1)
                emb = z["counts"]
                fit_rows.append(dict(arm=arm, roster=r, draw=k, file_sha256=sha(f),
                                     counts_match_embedded=bool(np.array_equal(emb, cnt[ai, r - 1, k - 1]))))
    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(out / "fit_check.csv", index=False)
    print(f"fits read {len(fit_df)}; embedded counts match {fit_df.counts_match_embedded.sum()}/{len(fit_df)}", flush=True)

    cc = np.load(a.c_counts, allow_pickle=False)
    if list(cc["arms"]) != ARMS or not np.array_equal(cc["subjects"], subjects):
        fail("C counts axis order differs")
    c_counts_equal = bool(np.array_equal(cc["counts"].astype(np.int64), cnt))
    print(f"D rebuilt counts == C three-arm counts: {c_counts_equal}", flush=True)

    groups = {"41": main_mask, "17": ~main_mask, "58": np.ones_like(main_mask)}
    res = dict(script_sha256=sha(__file__), evaluation_index_sha256=ev_sha,
               c_counts_sha256=sha(a.c_counts), fit_input_sha256=sha(a.fit_input),
               truth_matches_fit_input=truth_match, fits=len(fit_df),
               embedded_counts_match=int(fit_df.counts_match_embedded.sum()),
               rebuilt_counts_equal_C_counts=c_counts_equal,
               bootstrap=dict(seed=a.seed, reps=a.reps,
                              scheme="evaluators and rosters shared across arms; draws resampled independently per arm"),
               groups={})
    for g, m in groups.items():
        f1 = macro_f1_pp(cnt[:, :, :, m].sum(3))  # [3,26,10]
        arm = f1.mean((1, 2))
        res["groups"][g] = dict(nights=int(m.sum()), centers=int(np.isin(s_pos, np.where(m)[0]).sum()),
                                macro_f1_pp=dict(zip(ARMS, arm.tolist())),
                                V_minus_R=float(arm[0] - arm[2]), V_minus_kcenter=float(arm[0] - arm[1]))

    pub = json.loads(Path(a.c_results).read_text())
    members = pd.read_csv(a.rosters).sort_values("roster_no")["persons"].str.split().apply(lambda x: list(map(int, x))).tolist()
    sys.path.insert(0, str(Path(a.c_analysis).parent))
    import analysis_isruc as C  # 只用于复现公布区间
    m41 = cnt[:, :, :, main_mask]
    contrasts = {}
    for name, other in [("V_minus_R", 2), ("V_minus_kcenter", 1)]:
        pair = m41[[0, other]]
        f1 = macro_f1_pp(pair.sum(3))
        mean = float((f1[0] - f1[1]).mean())
        s = boot(pair, a.seed, a.reps)
        ci = np.percentile(s, [2.5, 97.5]).tolist()
        per_roster = (f1[0] - f1[1]).mean(1)
        people = sorted(set().union(*map(set, members)))
        loo = {p: float(per_roster[[p not in row for row in members]].mean()) for p in people}
        cref = C.compare(pair.astype(np.int64), members=members, seed=a.seed, repeats=a.reps)
        contrasts[name] = dict(mean_pp=mean, D_ci95_pp=ci, D_ci_lower_gt0=ci[0] > 0,
                               C_code_on_D_counts_ci95_pp=cref["ci95_pp"],
                               C_code_multi_membership_ci95_pp=cref["multi_membership_ci95_pp"],
                               leave_one_start_person_range_pp=[min(loo.values()), max(loo.values())],
                               per_roster_pp=per_roster.tolist())
        print(f"{name}: mean {mean:+.3f} pp, D CI [{ci[0]:+.3f}, {ci[1]:+.3f}], C-code CI on D counts "
              f"[{cref['ci95_pp'][0]:+.3f}, {cref['ci95_pp'][1]:+.3f}]", flush=True)
    res["contrasts_41"] = contrasts
    gate = C.gate(contrasts["V_minus_R"]["D_ci95_pp"], contrasts["V_minus_kcenter"]["D_ci95_pp"])
    res["gate_D"] = gate
    res["published_C"] = pub
    (out / "D_isruc_recompute.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print("gate (D CI):", gate, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
