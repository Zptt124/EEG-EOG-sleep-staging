"""D 小试验第二步（探索性，HMC 原 50 人，raw 特征，8 份名单）：本人校准下“覆盖选块”的有效性检验。

判读规则（运行前写定，见 VALIDITY_RULES）：
  主口径 Δ=30 分钟共同远距掩码。覆盖 − 随机：下限 > 0 且点估计 ≥ +1.5 pp，且相对 Δ=0 的衰减不过半；
  覆盖 − 中段(50%) 与 覆盖 − 位置置换：下限 > 0 或点估计 ≥ +1.0 pp。两条都满足 → 覆盖利用了本人特征。
选块规则（同一合法候选池、同一特征、同分取较早块）：
  random      所有候选块的精确期望（与目标规则逐块配对，在共同掩码上算差）
  cover       起点标准化 + 整体 L2，块外各段到块内最大余弦的平均（与之前相同）
  cover_nc    选块端夜内中心化（EEG/EOG 各减本晚逐维中位数）+ 分模态 L2 后拼接，再算覆盖（分类器输入不变）
  entropy     校准前块内平均熵最高
  kcenter     最小化“块外到块内最近距离”的最大值（d = 1 − cos）；kcenter95 用 95% 分位
  kmeans5     本晚特征 K-means(K=5, k-means++, n_init=10, seed 0)，最大化 5 个中心到块内最大余弦的平均
  withinvar   只看块内：块内特征总方差最大（不看块外）
  upass       块内平均 BALD 分歧（MC dropout 20 次；C 的 U-PASS 块版用快照集成，此处为替代实现）
  mid25/40/50/60  块中心最接近窗口相对位置 p 的块；mid50 为预先指定的中段基线
  perm        位置置换：把其他 49 晚覆盖块的相对位置套到本晚，取期望
  oracle      Δ=0 自身块外掩码上校准后分数最高的块（看过真值，仅作上限）
评分：校准后预测在掩码上的逐人五类 Macro-F1（分母为 0 计 0）；另报“只对掩码内真实存在的类求平均”的版本。
共同远距掩码：两个块各自前后 Δ 以内的段都去掉，两条规则在完全相同的段上比较。
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from torch.nn import functional as F

CALIB = dict(lr=3e-3, steps=200, eps=0.1, alpha=1.0, lam=0.1)
BLOCK, STEP = 60, 10
DELTAS_MIN = [0, 5, 15, 30, 60, 90]
RULES = ["cover", "cover_nc", "entropy", "kcenter", "kcenter95", "kmeans5", "withinvar", "upass",
         "mid25", "mid40", "mid50", "mid60", "oracle"]
VALIDITY_RULES = dict(primary_delta_min=30, cover_minus_random=dict(lower_gt=0, point_ge=1.5, max_decay_vs_delta0=0.5),
                      cover_minus_mid50_and_perm=dict(lower_gt=0, or_point_ge=1.0))


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


class ContextHead(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = torch.nn.Sequential(torch.nn.Linear(dim, 128), torch.nn.ReLU(), torch.nn.Dropout(0.2))
        self.gru = torch.nn.GRU(128, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.out = torch.nn.Linear(128, 5)


def load_engine(path):
    nodes = [n for n in ast.parse(Path(path).read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in ("calibrate", "pad")]
    ns = {"torch": torch, "F": F, "np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
    return ns["calibrate"], ns["pad"]


def hidden(model, mean, std, X, train=False):
    model.train(train)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy((X[i:i + 4096] - mean) / std).float()
            h, _ = model.gru(model.proj(xb))
            out.append(h[:, 1])
    model.eval()
    return torch.cat(out)


def k1(n):
    c = np.arange(n)
    return np.stack([np.clip(c - 1, 0, n - 1), c, np.clip(c + 1, 0, n - 1)], 1)


def f1_batch(P, Y1, M):
    """P [K,N] int 预测, Y1 [N,5] 真值 one-hot, M [K,N] bool。返回 (全类 F1, 仅存在类 F1, 缺类数)。"""
    oh = np.eye(5, dtype=np.float32)[P]                         # [K,N,5]
    cm = np.einsum("kn,nc,knd->kcd", M.astype(np.float32), Y1, oh)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    den = cm.sum(2) + cm.sum(1)
    f = np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0)
    sup = cm.sum(2) > 0
    full = f.mean(1)
    present = np.where(sup.any(1), (f * sup).sum(1) / np.maximum(sup.sum(1), 1), np.nan)
    return full, present, 5 - sup.sum(1)


def l2(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def coverage(z, blocks, mask_out):
    return np.array([(z[mask_out[j]] @ z[bi].T).max(1).mean() for j, (_, bi) in enumerate(blocks)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--w6", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--rosters", default="1,5,9,13,17,21,26,30")
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.manual_seed(0)
    calibrate, pad = load_engine(a.engine)
    idx = pd.read_csv(Path(a.w6) / "index.csv", usecols=["record_id", "epoch_index"])
    pos = {(r, e): i for i, (r, e) in enumerate(zip(idx.record_id, idx.epoch_index))}
    w6 = np.concatenate([np.load(Path(a.w6) / "eeg_std.npy", mmap_mode="r"),
                         np.load(Path(a.w6) / "eog_std.npy", mmap_mode="r")], 1).astype(np.float32)
    rep_all = pd.read_csv(a.replay)
    Z = np.load(Path(a.feats) / "raw.npz", allow_pickle=False)
    recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    rosters = [int(x) for x in a.rosters.split(",")]
    rows, comp_rows, stage_rows, class_rows = [], [], [], []

    for roster in rosters:
        base = torch.load(Path(a.base) / f"roster_{roster:02d}.pt", weights_only=False)
        model = ContextHead(384)
        model.load_state_dict(base["state_dict"])
        model.eval()
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)    # noqa: E731
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        R = [[pos.get((r, ee), pos[(r, e)]) for ee in (e - 1, e, e + 1)] for r, e in zip(rp.record_id, rp.epoch_index)]
        rep_h = aug(hidden(model, mean, std, w6[np.array(R)])).view(CALIB["steps"], -1, 129)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1)

        nights, tasks = {}, []
        for rec in recs:
            x, y, (w0, w1) = Z[f"{rec}_x"], Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
            n = len(y)
            cent = np.arange(w0, w1)
            cent = cent[y[cent] >= 0]
            X3 = x[k1(n)[cent]]
            H = aug(hidden(model, mean, std, X3))
            with torch.no_grad():
                p0 = (H @ W0.T).softmax(1).numpy()
                mc = torch.stack([(aug(hidden(model, mean, std, X3, train=True)) @ W0.T).softmax(1) for _ in range(a.mc)]).numpy()
            ent = lambda p: -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)   # noqa: E731
            bald = ent(mc.mean(0)) - ent(mc).mean(0)
            yc = y[cent]
            ci = {int(c): i for i, c in enumerate(cent)}
            blocks = []
            for s in range(w0, w1 - BLOCK + 1, STEP):
                bi = [ci[c] for c in range(s, s + BLOCK) if c in ci]
                if len(bi) == BLOCK:
                    blocks.append((s, np.array(bi)))
            if len(blocks) < 2:
                continue
            for s, bi in blocks:
                tasks.append((H[bi], torch.tensor(yc[bi])))
            zs = l2((x[cent] - mean) / std)
            xe, xo = x[cent, :192], x[cent, 192:]
            znc = np.concatenate([l2(xe - np.median(xe, 0)), l2(xo - np.median(xo, 0))], 1) / np.sqrt(2)
            nights[rec] = dict(H=H, y=yc, cent=cent, zs=zs, znc=znc, ent=ent(p0), bald=bald,
                               pred0=p0.argmax(1), blocks=blocks, win=(int(w0), int(w1)))
        BH, BY, BM = pad(tasks)
        P = calibrate(W0, BH, BY, BM, rep_h, rep_y, CALIB["lr"], CALIB["alpha"], CALIB["lam"], CALIB["eps"],
                      [CALIB["steps"]])[CALIB["steps"]]

        k = 0
        cov_pos = {}
        for rec, nt in nights.items():
            B = len(nt["blocks"])
            with torch.no_grad():
                nt["pred"] = torch.einsum("nd,bkd->bnk", nt["H"], P[k:k + B]).argmax(-1).numpy()
            k += B
            N = len(nt["y"])
            own = np.ones((B, N), bool)
            for j, (s, bi) in enumerate(nt["blocks"]):
                own[j, bi] = False
            nt["own"] = own
            starts = np.array([s for s, _ in nt["blocks"]])
            w0, w1 = nt["win"]
            rel = (starts + BLOCK / 2 - w0) / (w1 - w0)
            nt["rel"] = rel
            sel = {}
            sel["cover"] = int(np.argmax(coverage(nt["zs"], nt["blocks"], own)))
            sel["cover_nc"] = int(np.argmax(coverage(nt["znc"], nt["blocks"], own)))
            sel["entropy"] = int(np.argmax([nt["ent"][bi].mean() for _, bi in nt["blocks"]]))
            dmin = [1 - (nt["zs"][own[j]] @ nt["zs"][bi].T).max(1) for j, (_, bi) in enumerate(nt["blocks"])]
            sel["kcenter"] = int(np.argmin([d.max() for d in dmin]))
            sel["kcenter95"] = int(np.argmin([np.percentile(d, 95) for d in dmin]))
            km = KMeans(5, init="k-means++", n_init=10, random_state=0).fit(nt["zs"])
            c = l2(km.cluster_centers_)
            sel["kmeans5"] = int(np.argmax([(c @ nt["zs"][bi].T).max(1).mean() for _, bi in nt["blocks"]]))
            sel["withinvar"] = int(np.argmax([nt["zs"][bi].var(0).sum() for _, bi in nt["blocks"]]))
            sel["upass"] = int(np.argmax([nt["bald"][bi].mean() for _, bi in nt["blocks"]]))
            for p in (25, 40, 50, 60):
                sel[f"mid{p}"] = int(np.argmin(np.abs(rel - p / 100)))
            Y1 = np.eye(5, dtype=np.float32)[nt["y"]]
            nt["Y1"] = Y1
            f_own, _, _ = f1_batch(nt["pred"], Y1, own)
            sel["oracle"] = int(np.argmax(f_own))
            nt["sel"] = sel
            cov_pos[rec] = rel[sel["cover"]]

        for rec, nt in nights.items():
            B, N = nt["pred"].shape
            Y1, pred, own, cent = nt["Y1"], nt["pred"], nt["own"], nt["cent"]
            starts = np.array([s for s, _ in nt["blocks"]])
            # 位置置换：其他晚覆盖块的相对位置 → 本晚最近的块
            perm = [int(np.argmin(np.abs(nt["rel"] - r))) for o, r in cov_pos.items() if o != rec]
            sel = dict(nt["sel"])
            # 净增益（Δ=0，各自块外掩码）
            f_after_own, _, _ = f1_batch(pred, Y1, own)
            f_before_own, _, _ = f1_batch(np.broadcast_to(nt["pred0"], (B, N)), Y1, own)
            gain = f_after_own - f_before_own
            base_row = dict(roster=roster, record=rec, n_blocks=B, n_centres=N,
                            gain_random=float(gain.mean()), gain_perm=float(gain[perm].mean()))
            for r, j in sel.items():
                base_row[f"gain_{r}"] = float(gain[j])
            rows.append(base_row)
            for dmin in DELTAS_MIN:
                d = dmin * 2
                far = (cent[None, :] < starts[:, None] - d) | (cent[None, :] >= starts[:, None] + BLOCK + d)   # [B,N]
                fk_cache = {}
                for r, jl in [(r, [j]) for r, j in sel.items()] + [("perm", perm)]:
                    acc, accp, med, miss = [], [], [], []
                    for j in sorted(set(jl)):
                        w = jl.count(j)
                        M = far[j][None, :] & far                                 # 与每个随机块 k 的共同掩码
                        fj, fjp, mj = f1_batch(np.broadcast_to(pred[j], (B, N)), Y1, M)
                        fk, fkp, _ = f1_batch(pred, Y1, M)
                        acc += [(fj - fk).mean()] * w
                        accp += [np.nanmean(fjp - fkp)] * w
                        med += [np.median(M.sum(1))] * w
                        miss += [(mj > 0).mean()] * w
                    comp_rows.append(dict(roster=roster, record=rec, delta_min=dmin, rule=r, ref="random",
                                          diff=float(np.mean(acc)), diff_present=float(np.nanmean(accp)),
                                          mask_median=float(np.median(med)), frac_missing_class=float(np.mean(miss))))
                # 覆盖 vs 其他规则（单一共同掩码）；以及覆盖 vs 位置置换（期望）
                jc = sel["cover"]
                for r, j in list(sel.items()) + [("perm", perm)]:
                    if r == "cover":
                        continue
                    jl = j if isinstance(j, list) else [j]
                    M = far[jc][None, :] & far[jl]
                    fc, fcp, mm = f1_batch(np.broadcast_to(pred[jc], (len(jl), N)), Y1, M)
                    fo, fop, _ = f1_batch(pred[jl], Y1, M)
                    comp_rows.append(dict(roster=roster, record=rec, delta_min=dmin, rule="cover", ref=r,
                                          diff=float((fc - fo).mean()), diff_present=float(np.nanmean(fcp - fop)),
                                          mask_median=float(np.median(M.sum(1))), frac_missing_class=float((mm > 0).mean())))
            # 块内真实阶段数
            nst = np.array([len(np.unique(nt["y"][bi])) for _, bi in nt["blocks"]])
            st = dict(roster=roster, record=rec, random=float(nst.mean()), perm=float(nst[perm].mean()))
            st.update({r: int(nst[j]) for r, j in sel.items()})
            stage_rows.append(st)
            # 逐类 F1（Δ=0 自身块外）
            for r, jl in [("random", list(range(B))), ("cover", [sel["cover"]]), ("oracle", [sel["oracle"]]),
                          ("cover_nc", [sel["cover_nc"]])]:
                oh = np.eye(5, dtype=np.float32)[pred[jl]]
                cm = np.einsum("kn,nc,knd->kcd", own[jl].astype(np.float32), Y1, oh)
                tp = np.diagonal(cm, axis1=1, axis2=2)
                den = cm.sum(2) + cm.sum(1)
                f = np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0).mean(0)
                class_rows.append(dict(roster=roster, record=rec, rule=r, **{s: float(v) for s, v in zip("W N1 N2 N3 REM".split(), f)}))
        print(f"roster {roster} done ({len(nights)} nights)", flush=True)

    pd.DataFrame(rows).to_csv(out / "gains.csv", index=False)
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "comparisons.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(out / "block_stage_counts.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out / "per_class_f1.csv", index=False)
    rng = np.random.default_rng(2026120141)

    def ci(v):
        v = np.asarray(v)
        b = rng.integers(len(v), size=(10000, len(v)))
        return dict(mean=round(float(v.mean()), 2), ci95=[round(float(x), 2) for x in np.percentile(v[b].mean(1), [2.5, 97.5])],
                    positive=f"{int((v > 0).sum())}/{len(v)}")
    summ = dict(stage="exploratory validity check, HMC original-50, raw features, 8 rosters", rules_locked=VALIDITY_RULES,
                comparisons={}, net_gain_delta0={}, block_stage_counts={}, per_class_f1={})
    for (rule, ref, dmin), g in comp.groupby(["rule", "ref", "delta_min"]):
        s = g.groupby("record")[["diff", "diff_present", "mask_median", "frac_missing_class"]].mean()
        key = f"{rule} - {ref}"
        summ["comparisons"].setdefault(key, {})[f"delta_{dmin}min"] = dict(
            full=ci(s["diff"]), present_classes=ci(s.diff_present.dropna()),
            mask_median_epochs=float(s.mask_median.median()), frac_comparisons_missing_class=round(float(s.frac_missing_class.mean()), 3))
    gdf = pd.DataFrame(rows).groupby("record").mean(numeric_only=True)
    for c in [c for c in gdf.columns if c.startswith("gain_") and c != "gain_random"]:
        summ["net_gain_delta0"][c.replace("gain_", "") + " - random"] = ci(gdf[c] - gdf.gain_random)
    summ["net_gain_delta0"]["random_abs"] = round(float(gdf.gain_random.mean()), 2)
    sdf = pd.DataFrame(stage_rows).groupby("record").mean(numeric_only=True)
    summ["block_stage_counts"] = {c: round(float(sdf[c].mean()), 2) for c in sdf.columns if c != "roster"}
    cdf = pd.DataFrame(class_rows).groupby(["rule", "record"]).mean(numeric_only=True).groupby("rule").mean()
    summ["per_class_f1"] = {r: {s: round(float(cdf.loc[r, s]), 1) for s in "W N1 N2 N3 REM".split()} for r in cdf.index}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ["net_gain_delta0"], ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
