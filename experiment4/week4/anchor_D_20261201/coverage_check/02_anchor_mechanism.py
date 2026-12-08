"""D：整夜锚点周 · 覆盖分检验与独立复算（Sleep-EDF 开发队列，C 的逐候选结果）。

1. 抽查：从逐候选预测 NPZ 重建计数，核对 CSV 计数；核对预留区掩码 = A v03 night_masks；
   核对合法候选 = A v03 候选补表；熵列由校准前概率独立重算。
2. 随机期望：复现 C 的 10,000 次抽样（同 seed、同顺序）+ D 的精确枚举期望；复算逐人与总体区间。
3. 夜内 Spearman：覆盖分 / 预测熵 与夜级实际增益；散点图。
4. 熵选块臂：同一合法候选池，块内平均熵最高（并列取更早的块）vs 随机期望、vs 覆盖。
5. 距离：所选块到最近预留区边界的时间距离；去掉距离 < 30 分钟的候选后重算覆盖 − 随机。
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCOPES = ("reserved", "all_outside")
DRAWS = 10_000
EPOCH_MIN = 0.5


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def macro(c):
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
    den = c.sum(-1) + c.sum(-2)
    return (np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0)).mean(-1)


def cm(t, p, mask):
    return np.bincount(t[mask] * 5 + p[mask], minlength=25).reshape(5, 5)


def boot_ci(values, seed):
    idx = np.random.default_rng(seed).integers(len(values), size=(DRAWS, len(values)))
    return np.percentile(np.asarray(values)[idx].mean(1), [2.5, 97.5]).tolist()


def load(cdir):
    rows = []
    for f in sorted(Path(cdir).glob("roster_*.csv")):
        df = pd.read_csv(f)
        for col in [f"{s}_{w}" for s in SCOPES for w in ("before", "after")]:
            df[col] = df[col].map(lambda x: np.array(json.loads(x), dtype=np.int64))
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def arrays(df):
    """roster×record -> 按 start 排序的候选数组。"""
    out = {}
    for (r, s, rec), g in df.groupby(["roster_id", "subject_id", "record_id"], sort=True):
        g = g.sort_values(["start_epoch", "block_id"])
        out[r, s, rec] = dict(
            block=g.block_id.values, start=g.start_epoch.values, stop=g.stop_epoch.values,
            coverage=g.coverage.values, entropy=g.entropy.values,
            **{f"{sc}": np.stack([np.stack([b, a]) for b, a in zip(g[f"{sc}_before"], g[f"{sc}_after"])])
               for sc in SCOPES})
    return out


def person_gain(nights, pick, scope):
    """pick: record -> 候选位置。合并各夜计数后求增益。"""
    tot = sum(nights[rec][scope][i] for rec, i in pick.items())
    return float(macro(tot[1]) - macro(tot[0]))


def exact_random(nights, scope, keep=None):
    """各夜均匀独立选块的精确期望（枚举所有组合）。"""
    recs = sorted(nights)
    arrs = []
    for rec in recs:
        a = nights[rec][scope]
        if keep is not None:
            a = a[keep[rec]]
        arrs.append(a)
    tot = arrs[0]
    for a in arrs[1:]:
        tot = (tot[:, None] + a[None]).reshape(-1, 2, 5, 5)
    return float((macro(tot[:, 1]) - macro(tot[:, 0])).mean())


def summarize(per_rs, subjects, seed):
    """per_rs: (roster, subject) -> paired diff。被试内名单等权，只按被试重抽。"""
    by_s = defaultdict(list)
    for (r, s), v in per_rs.items():
        by_s[s].append(v)
    vals = [float(np.mean(by_s[s])) for s in subjects if s in by_s]
    return dict(mean_pp=float(np.mean(vals)), ci95_pp=boot_ci(vals, seed), n_subjects=len(vals),
                per_subject={s: float(np.mean(by_s[s])) for s in subjects if s in by_s})


def zones_from_mask(epochs, reserved):
    z, cur = [], None
    for e, m in zip(epochs, reserved):
        if m and cur is not None and e == cur[1]:
            cur[1] = e + 1
        elif m:
            cur = [e, e + 1]
            z.append(cur)
    return [tuple(x) for x in z]


def dist_epochs(s, e, zones):
    d = []
    for a, b in zones:
        d.append(0 if (s < b and a < e) else (a - e if e <= a else s - b))
    return min(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-dir", required=True)
    ap.add_argument("--a-masks", required=True)
    ap.add_argument("--a-candidates", required=True)
    ap.add_argument("--spot-rosters", default="1,30")
    ap.add_argument("--selection-seed", type=int, default=20261201)
    ap.add_argument("--bootstrap-seed", type=int, default=20261202)
    ap.add_argument("--min-dist-min", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cdir = Path(a.c_dir)
    res = dict(inputs=dict(c_summary_sha256=sha(cdir / "summary.json"),
                           a_night_masks_sha256=sha(a.a_masks), a_candidates_sha256=sha(a.a_candidates),
                           script_sha256=sha(__file__)))

    df = load(cdir)
    print(f"candidate rows {len(df)}, rosters {df.roster_id.nunique()}, nights {df.record_id.nunique()}, "
          f"subjects {df.subject_id.nunique()}", flush=True)
    if df.duplicated(["roster_id", "record_id", "block_id"]).any():
        fail("duplicate candidates")
    nights = arrays(df)
    rosters = sorted(df.roster_id.unique())
    subjects = sorted(df.subject_id.unique())

    # ---------- 1a 合法候选 = A v03 ----------
    ac = pd.read_csv(a.a_candidates)
    legal = ac[ac.status == "valid"].drop_duplicates(["record_id", "block_id"])
    legal_set = set(zip(legal.record_id, legal.block_id, legal.first_epoch, legal.last_epoch + 1))
    c_set = set(zip(df.record_id, df.block_id, df.start_epoch, df.stop_epoch))
    per_roster_pool = df.groupby("roster_id").apply(lambda g: set(zip(g.record_id, g.block_id))).tolist()
    res["candidate_pool"] = dict(A_v03_legal=len(legal_set), C_unique=len(c_set),
                                 identical=legal_set == c_set,
                                 same_pool_every_roster=all(p == per_roster_pool[0] for p in per_roster_pool))
    print("candidate pool:", res["candidate_pool"], flush=True)

    # ---------- 1b 掩码与计数抽查（NPZ 重建） ----------
    am = pd.read_csv(a.a_masks)
    am = am[am.night_source == "evaluator"].drop_duplicates("record_id").set_index("record_id")
    spot = []
    first_mismatch = None
    ent_check = []
    ent_skip = 0
    zones = {}
    for r in rosters:
        z = np.load(cdir / f"roster_{r:02d}.npz", allow_pickle=False)
        full = r in [int(x) for x in a.spot_rosters.split(",")]
        for rec in sorted(df.record_id.unique()):
            ep, t = z[f"{rec}_epoch"], z[f"{rec}_truth"].astype(np.int64)
            resv, before = z[f"{rec}_reserved"], z[f"{rec}_before"].astype(np.int64)
            after, bid, prob = z[f"{rec}_after"].astype(np.int64), z[f"{rec}_block_id"], z[f"{rec}_before_prob"]
            zr = zones_from_mask(ep, resv)
            zones.setdefault(rec, zr)
            # 熵：校准前五类概率逐段计算，块内取均值
            g = df[(df.roster_id == r) & (df.record_id == rec)].set_index("block_id")
            ent = -(prob * np.log(np.clip(prob, 1e-12, None))).sum(1)
            pos = pd.Series(np.arange(len(ep)), index=ep)
            for b in bid:
                s0, s1 = g.loc[b, "start_epoch"], g.loc[b, "stop_epoch"]
                # NPZ 只存评分中心的概率；块整段都在评分中心内时才能独立核对
                if np.isin(np.arange(s0, s1), ep).all():
                    ent_check.append(abs(ent[pos.loc[np.arange(s0, s1)].values].mean() - g.loc[b, "entropy"]))
                else:
                    ent_skip += 1
            if not full:
                continue
            row = am.loc[rec]
            a_z = [tuple(int(v) for v in x.split("-")) for x in row.reserve_zones.split(";")]
            # 主评分掩码 = A 的三个预留区 ∩ 实际评分中心（A w6 评分窗口内）
            in_zone = np.zeros(len(ep), bool)
            for z0, z1 in a_z:
                in_zone |= (ep >= z0) & (ep < z1)
            ok_mask = bool(np.array_equal(in_zone, resv))
            nominal = sum(z1 - z0 for z0, z1 in a_z)
            n_bad = 0
            for k, b in enumerate(bid):
                s0, s1 = g.loc[b, "start_epoch"], g.loc[b, "stop_epoch"]
                outside = (ep < s0) | (ep >= s1)
                mine = dict(reserved_before=cm(t, before, resv), reserved_after=cm(t, after[k], resv),
                            all_outside_before=cm(t, before, outside), all_outside_after=cm(t, after[k], outside))
                bad = [n for n, m in mine.items() if not np.array_equal(m, g.loc[b, n])]
                if bad:
                    n_bad += 1
                    if first_mismatch is None:
                        first_mismatch = dict(roster=r, record=rec, block=int(b), fields=bad)
            spot.append(dict(roster=r, record=rec, candidates=len(bid), mask_matches_A=ok_mask,
                             nominal_reserve=nominal, scored_reserve=int(resv.sum()),
                             zones=";".join(f"{x}-{y}" for x, y in zr), count_mismatches=n_bad))
    spot = pd.DataFrame(spot)
    spot.to_csv(out / "spotcheck_counts_masks.csv", index=False)
    res["spotcheck"] = dict(rosters=a.spot_rosters, nights=len(spot), candidates=int(spot.candidates.sum()),
                            masks_match_A=int(spot.mask_matches_A.sum()),
                            reserve_nominal_per_roster=int(spot[spot.roster == spot.roster.iloc[0]].nominal_reserve.sum()),
                            reserve_scored_per_roster=int(spot[spot.roster == spot.roster.iloc[0]].scored_reserve.sum()),
                            nights_with_fewer_scored_reserve=int((spot[spot.roster == spot.roster.iloc[0]].scored_reserve < spot[spot.roster == spot.roster.iloc[0]].nominal_reserve).sum()),
                            candidates_with_count_mismatch=int(spot.count_mismatches.sum()),
                            first_mismatch=first_mismatch,
                            entropy_max_abs_diff_checked=float(max(ent_check)),
                            entropy_blocks_checked=len(ent_check), entropy_blocks_not_checkable=ent_skip)
    print("spotcheck:", res["spotcheck"], flush=True)

    # ---------- 2 随机期望：复现 C 的抽样 + 精确期望 ----------
    by_person = defaultdict(dict)
    for (r, s, rec), v in nights.items():
        by_person[r, s][rec] = v
    rng = np.random.default_rng(a.selection_seed)
    rows = []
    # C 按字符串键排序（CSV 读入为字符串），抽样顺序须一致才能逐行复现
    for (r, s), nn in sorted(by_person.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        pick, rnd = {}, {sc: np.zeros((DRAWS, 2, 5, 5), np.int64) for sc in SCOPES}
        for rec in sorted(nn):
            v = nn[rec]
            pick[rec] = int(np.argmax(v["coverage"]))  # 并列取第一个 = 起点更早
            dr = rng.integers(len(v["start"]), size=DRAWS)
            for sc in SCOPES:
                rnd[sc] += v[sc][dr]
        for sc in SCOPES:
            cg = person_gain(nn, pick, sc)
            mc = float((macro(rnd[sc][:, 1]) - macro(rnd[sc][:, 0])).mean())
            ex = exact_random(nn, sc)
            rows.append(dict(roster_id=r, subject_id=s, scope=sc, coverage_gain_pp=cg, random_mc_pp=mc,
                             random_exact_pp=ex, selected=json.dumps({k: int(nn[k]["block"][i]) for k, i in pick.items()})))
    rr = pd.DataFrame(rows)
    cp = pd.read_csv(cdir / "per_roster_subject.csv")
    mg = rr.merge(cp, on=["roster_id", "subject_id", "scope"], how="outer", indicator=True)
    if (mg._merge != "both").any():
        fail("roster-subject keys differ from C")
    sel_same = all(json.loads(x) == {k: int(v) for k, v in json.loads(y).items()}
                   for x, y in zip(mg.selected, mg.selected_blocks))
    rr.to_csv(out / "random_expectation_check.csv", index=False)
    c_sum = json.loads((cdir / "summary.json").read_text())
    rexp = dict(roster_subject_rows=len(mg), selected_blocks_identical=sel_same,
                coverage_gain_max_abs_diff=float((mg.coverage_gain_pp_x - mg.coverage_gain_pp_y).abs().max()),
                random_mc_replay_max_abs_diff=float((mg.random_mc_pp - mg.random_gain_pp).abs().max()),
                exact_minus_mc_max_abs=float((mg.random_exact_pp - mg.random_mc_pp).abs().max()),
                bootstrap_resamples_subjects_only=True, overall={})
    for sc in SCOPES:
        m = rr[rr.scope == sc]
        rep = summarize({(x.roster_id, x.subject_id): x.coverage_gain_pp - x.random_mc_pp for x in m.itertuples()},
                        subjects, a.bootstrap_seed)
        exa = summarize({(x.roster_id, x.subject_id): x.coverage_gain_pp - x.random_exact_pp for x in m.itertuples()},
                        subjects, a.bootstrap_seed)
        rexp["overall"][sc] = dict(C_published=c_sum["overall"][sc], D_replay_mc=dict(mean_pp=rep["mean_pp"], ci95_pp=rep["ci95_pp"]),
                                   D_exact_expectation=dict(mean_pp=exa["mean_pp"], ci95_pp=exa["ci95_pp"]))
    res["random_expectation"] = rexp
    print("random expectation:", json.dumps(rexp), flush=True)

    # ---------- 3 夜内 Spearman ----------
    sp = []
    for (r, s, rec), v in nights.items():
        for sc in SCOPES:
            g = macro(v[sc][:, 1]) - macro(v[sc][:, 0])
            for name in ("coverage", "entropy"):
                x = v[name]
                est = len(x) >= 3 and np.ptp(x) > 0 and np.ptp(g) > 0
                rho = float(spearmanr(x, g).statistic) if est else np.nan
                sp.append(dict(roster_id=r, subject_id=s, record_id=rec, scope=sc, score=name,
                               n_candidates=len(x), rho=rho, estimable=est))
    sp = pd.DataFrame(sp)
    sp.to_csv(out / "within_night_spearman.csv", index=False)
    sps = {}
    for (sc, name), g in sp.groupby(["scope", "score"]):
        e = g[g.estimable]
        night = e.groupby("record_id").rho.mean()
        subj = e.groupby("subject_id").rho.mean()
        sps[f"{sc}/{name}"] = dict(roster_nights=len(g), estimable=int(len(e)), not_estimable=int((~g.estimable).sum()),
                                   median_rho=float(e.rho.median()), mean_rho=float(e.rho.mean()),
                                   frac_rho_gt0=float((e.rho > 0).mean()),
                                   nights_mean_rho_gt0=f"{int((night > 0).sum())}/{len(night)}",
                                   subject_mean_rho=float(subj.mean()), subject_mean_rho_ci95=boot_ci(subj.values, a.bootstrap_seed))
    res["within_night_spearman"] = sps
    print("spearman:", json.dumps(sps), flush=True)

    # ---------- 4 熵选块臂 ----------
    ent = {}
    for sc in SCOPES:
        d_er, d_ec, gains = {}, {}, []
        for (r, s), nn in sorted(by_person.items()):
            pe = {rec: int(np.argmax(nn[rec]["entropy"])) for rec in nn}
            pc = {rec: int(np.argmax(nn[rec]["coverage"])) for rec in nn}
            ge, gc, gr = person_gain(nn, pe, sc), person_gain(nn, pc, sc), exact_random(nn, sc)
            d_er[r, s], d_ec[r, s] = ge - gr, ge - gc
            gains.append((ge, gc, gr))
        g = np.array(gains)
        ent[sc] = dict(entropy_gain_pp=float(g[:, 0].mean()), coverage_gain_pp=float(g[:, 1].mean()),
                       random_exact_gain_pp=float(g[:, 2].mean()),
                       entropy_minus_random=summarize(d_er, subjects, a.bootstrap_seed),
                       entropy_minus_coverage=summarize(d_ec, subjects, a.bootstrap_seed))
        for k in ("entropy_minus_random", "entropy_minus_coverage"):
            ent[sc][k].pop("per_subject")
    res["entropy_arm"] = ent
    print("entropy arm:", json.dumps(ent), flush=True)

    # ---------- 5 距离检查与过滤重算 ----------
    thr = a.min_dist_min / EPOCH_MIN
    dist_rows = []
    keep = {}
    for (r, s, rec), v in nights.items():
        dd = np.array([dist_epochs(s0, s1, zones[rec]) for s0, s1 in zip(v["start"], v["stop"])])
        if (dd == 0).any():
            fail(f"candidate overlaps reserve zone in {rec}")
        keep[r, s, rec] = dd >= thr
        for arm, i in (("coverage", int(np.argmax(v["coverage"]))), ("entropy", int(np.argmax(v["entropy"])))):
            dist_rows.append(dict(roster_id=r, record_id=rec, arm=arm, dist_min=dd[i] * EPOCH_MIN))
        dist_rows.append(dict(roster_id=r, record_id=rec, arm="random_expected_mean", dist_min=dd.mean() * EPOCH_MIN))
        dist_rows.append(dict(roster_id=r, record_id=rec, arm="random_frac_lt30", dist_min=float((dd < thr).mean())))
    dist = pd.DataFrame(dist_rows)
    dist.to_csv(out / "selected_block_distance.csv", index=False)
    dsum = {}
    for arm, g in dist.groupby("arm"):
        if arm in ("random_frac_lt30", "random_expected_mean"):
            dsum[arm] = float(g.dist_min.mean())
        else:
            dsum[arm] = dict(mean_min=float(g.dist_min.mean()), median_min=float(g.dist_min.median()),
                             frac_lt30=float((g.dist_min < a.min_dist_min).mean()))
    filt = {}
    for sc in SCOPES:
        diffs = {}
        for (r, s), nn in sorted(by_person.items()):
            kp = {rec: keep[r, s, rec] for rec in nn}
            live = {rec: nn[rec] for rec in nn if kp[rec].any()}
            if not live:
                continue
            pick = {}
            sub = {}
            for rec, v in live.items():
                idx = np.where(kp[rec])[0]
                sub[rec] = {k: (v[k][idx] if isinstance(v[k], np.ndarray) else v[k]) for k in v}
                pick[rec] = int(np.argmax(sub[rec]["coverage"]))
            diffs[r, s] = person_gain(sub, pick, sc) - exact_random(sub, sc)
        filt[sc] = summarize(diffs, subjects, a.bootstrap_seed)
        filt[sc].pop("per_subject")
    k0 = {rec: keep[k] for k in keep for rec in [k[2]] if k[0] == rosters[0]}
    nights_kept = [rec for rec, m in k0.items() if m.any()]
    subj_of = df.drop_duplicates("record_id").set_index("record_id").subject_id
    filt["retained"] = dict(threshold_min=a.min_dist_min, candidates_kept=int(sum(m.sum() for m in k0.values())),
                            candidates_total=int(sum(len(m) for m in k0.values())),
                            nights_kept=len(nights_kept), nights_total=len(k0),
                            people_kept=int(subj_of.loc[nights_kept].nunique()), people_total=len(subjects),
                            candidates_per_night_min=int(min(m.sum() for m in k0.values())))
    res["distance"] = dict(selected=dsum, filtered_recompute=filt)
    print("distance:", json.dumps(res["distance"]), flush=True)

    # ---------- 散点图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for sc in SCOPES:
        recs = sorted(df.record_id.unique())
        fig, axes = plt.subplots(4, 8, figsize=(24, 12), sharey=False)
        for ax, rec in zip(axes.flat, recs):
            for (r, s, rc), v in nights.items():
                if rc != rec:
                    continue
                g = macro(v[sc][:, 1]) - macro(v[sc][:, 0])
                ax.scatter(v["coverage"], g, s=3, alpha=0.25)
            m = sp[(sp.record_id == rec) & (sp.scope == sc) & (sp.score == "coverage")].rho
            ax.set_title(f"{rec} median rho={m.median():+.2f}", fontsize=8)
            ax.tick_params(labelsize=6)
        fig.supxlabel("coverage score (per roster, same night)")
        fig.supylabel(f"night-level Macro-F1 gain (pp), {sc}")
        fig.suptitle(f"Coverage vs actual gain, 26 rosters per panel ({sc})")
        fig.tight_layout()
        fig.savefig(out / f"scatter_coverage_gain_{sc}.png", dpi=110)
        plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for k, name in enumerate(("coverage", "entropy")):
            e = sp[(sp.scope == sc) & (sp.score == name) & sp.estimable].rho
            ax[k].hist(e, bins=40)
            ax[k].axvline(0, color="k", lw=0.8)
            ax[k].set_title(f"within-night Spearman: {name} vs gain ({sc}), median {e.median():+.2f}")
        fig.tight_layout()
        fig.savefig(out / f"spearman_hist_{sc}.png", dpi=110)
        plt.close(fig)

    (out / "D_anchor_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
