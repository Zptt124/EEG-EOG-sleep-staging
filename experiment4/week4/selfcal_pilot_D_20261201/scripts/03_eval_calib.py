"""D 小试验（探索性，HMC 原 50 人开发数据）：频谱对齐与目标被试本人 30 分钟锚点校准。

对每份名单的起点 K1 BiGRU（B Release v02 base models，26 份）与每位 HMC 被试（1 晚）：
  base         ：不校准，关灯–开灯窗口内全部中心的五类 Macro-F1
  calib_random ：每个合法 60 段块（完全落在窗口内，步长 10）各做一次单块校准，块外中心评分，取所有块的平均（随机选块的精确期望）
  calib_cover  ：覆盖分最高的块（起点标准化 + L2，块外中心到块内中心最大余弦的平均；并列取较早）
  calib_entropy：校准前块内平均熵最高的块
  calib_oracle ：事后最好的块（看过真值，仅作上限）
  before_same  ：与各块相同评分掩码下的校准前分数（随机块平均），用于算增益
校准完全沿用 B v02：只更新 Linear(128,5)，Adam 3e-3，200 步，标签平滑 0.1，回放（B 首轮 replay_index，步 0–199）权重 1，λ=0.1。
回放样本从 W6 共享缓存取特征；前后邻段不在缓存时用中心段代替（偏差，计入报告）。
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

CALIB = dict(lr=3e-3, steps=200, eps=0.1, alpha=1.0, lam=0.1)
BLOCK, STEP = 60, 10


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


class ContextHead(torch.nn.Module):
    """与 scripts/13_context_head.py 相同：Linear(384,128)+ReLU+Dropout(0.2) → BiGRU(64) → Linear(128,5)。"""
    def __init__(self, dim):
        super().__init__()
        self.proj = torch.nn.Sequential(torch.nn.Linear(dim, 128), torch.nn.ReLU(), torch.nn.Dropout(0.2))
        self.gru = torch.nn.GRU(128, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.out = torch.nn.Linear(128, 5)


def load_engine(path):
    src = Path(path).read_text()
    want = {"calibrate", "pad"}
    nodes = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want]
    ns = {"torch": torch, "F": F, "np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
    return ns["calibrate"], ns["pad"]


def hidden(model, mean, std, X):
    """X [N,3,384] → 中心隐状态 [N,128]（eval）。"""
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy((X[i:i + 4096] - mean) / std).float()
            h, _ = model.gru(model.proj(xb))
            out.append(h[:, 1])
    return torch.cat(out)


def macro(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    den = cm.sum(-1) + cm.sum(-2)
    return (np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0)).mean(-1)


def counts(pred, y, mask):
    """pred [B,N], y [N], mask [B,N] -> [B,5,5]"""
    idx = y[None, :] * 5 + pred
    out = np.zeros((pred.shape[0], 25))
    for b in range(pred.shape[0]):
        out[b] = np.bincount(idx[b][mask[b]], minlength=25)
    return out.reshape(-1, 5, 5)


def k1(n):
    c = np.arange(n)
    return np.stack([np.clip(c - 1, 0, n - 1), c, np.clip(c + 1, 0, n - 1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True, help="dir with raw.npz / tma.npz")
    ap.add_argument("--base", required=True, help="dir with roster_XX.pt")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--w6", required=True)
    ap.add_argument("--engine", required=True, help="B round-one 04_calibrate.py")
    ap.add_argument("--rosters", default="")
    ap.add_argument("--variants", default="raw,tma")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    calibrate, pad = load_engine(a.engine)

    idx = pd.read_csv(Path(a.w6) / "index.csv", usecols=["record_id", "epoch_index"])
    pos = {(r, e): i for i, (r, e) in enumerate(zip(idx.record_id, idx.epoch_index))}
    w6 = np.concatenate([np.load(Path(a.w6) / "eeg_std.npy", mmap_mode="r"),
                         np.load(Path(a.w6) / "eog_std.npy", mmap_mode="r")], 1).astype(np.float32)
    rep_all = pd.read_csv(a.replay)
    rosters = sorted(rep_all.roster.unique()) if not a.rosters else [int(x) for x in a.rosters.split(",")]

    variants = {}
    for v in a.variants.split(","):
        merged = {}
        for d in a.feats.split(","):
            z = np.load(Path(d) / f"{v}.npz", allow_pickle=False)
            merged.update({k: z[k] for k in z.files})
        variants[v] = merged
    recs = sorted({k[:-2] for k in next(iter(variants.values())) if k.endswith("_x")})
    rows, miss_total, rep_total = [], 0, 0
    for roster in rosters:
        base = torch.load(Path(a.base) / f"roster_{roster:02d}.pt", weights_only=False)
        model = ContextHead(384)
        model.load_state_dict(base["state_dict"])
        model.eval()
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)    # noqa: E731
        # 回放
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        R = []
        for r, e in zip(rp.record_id, rp.epoch_index):
            c = pos.get((r, e))
            if c is None:
                fail(f"replay centre {r}/{e} not in W6 cache")
            nb = []
            for ee in (e - 1, e, e + 1):
                j = pos.get((r, ee))
                miss_total += j is None
                nb.append(c if j is None else j)
            R.append(nb)
        rep_total += 2 * len(R)
        rep_h = aug(hidden(model, mean, std, w6[np.array(R)])).view(CALIB["steps"], -1, 129)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1)

        for v, Z in variants.items():
            tasks, meta = [], []
            nights = {}
            for rec in recs:
                x, y, (w0, w1) = Z[f"{rec}_x"], Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
                n = len(y)
                cent = np.arange(w0, w1)
                cent = cent[y[cent] >= 0]
                H = aug(hidden(model, mean, std, x[k1(n)[cent]]))
                yc = y[cent]
                z = (x[cent] - mean) / std
                z = z / np.linalg.norm(z, axis=1, keepdims=True)
                with torch.inference_mode():
                    p0 = (H @ W0.T).softmax(1).numpy()
                ent = -(p0 * np.log(np.clip(p0, 1e-12, None))).sum(1)
                starts = [s for s in range(w0, w1 - BLOCK + 1, STEP)]
                ci = {int(c): i for i, c in enumerate(cent)}
                blocks = []
                for s in starts:
                    bi = [ci[c] for c in range(s, s + BLOCK) if c in ci]
                    if len(bi) < BLOCK:
                        continue                          # 块内有未评分段则不作为候选
                    blocks.append((s, np.array(bi)))
                if len(blocks) < 2:
                    continue
                for s, bi in blocks:
                    tasks.append((H[bi], torch.tensor(yc[bi])))
                    meta.append((rec, s))
                nights[rec] = dict(H=H, y=yc, z=z, ent=ent, blocks=blocks, p0=p0)
            BH, BY, BM = pad(tasks)
            P = calibrate(W0, BH, BY, BM, rep_h, rep_y, CALIB["lr"], CALIB["alpha"], CALIB["lam"], CALIB["eps"],
                          [CALIB["steps"]])[CALIB["steps"]]
            k = 0
            for rec, nt in nights.items():
                B = len(nt["blocks"])
                Pn = P[k:k + B]
                k += B
                with torch.inference_mode():
                    pred = torch.einsum("nd,bkd->bnk", nt["H"], Pn).argmax(-1).numpy()
                pred0 = nt["p0"].argmax(1)
                N = len(nt["y"])
                mask = np.ones((B, N), bool)
                for j, (s, bi) in enumerate(nt["blocks"]):
                    mask[j, bi] = False
                f_after = macro(counts(pred, nt["y"], mask))
                f_before = macro(counts(np.broadcast_to(pred0, (B, N)), nt["y"], mask))
                z = nt["z"]
                cov = []
                for j, (s, bi) in enumerate(nt["blocks"]):
                    sim = z[mask[j]] @ z[bi].T
                    cov.append(sim.max(1).mean())
                cov = np.array(cov)
                entb = np.array([nt["ent"][bi].mean() for _, bi in nt["blocks"]])
                jc, je = int(np.argmax(cov)), int(np.argmax(entb))
                base_f1 = float(macro(counts(pred0[None], nt["y"], np.ones((1, N), bool)))[0])
                rows.append(dict(roster=roster, variant=v, record=rec, n_centres=N, n_blocks=B,
                                 base=base_f1, before_same=float(f_before.mean()),
                                 calib_random=float(f_after.mean()), calib_cover=float(f_after[jc]),
                                 calib_entropy=float(f_after[je]), calib_oracle=float(f_after.max()),
                                 before_cover=float(f_before[jc])))
            print(f"roster {roster} {v}: base {np.mean([r['base'] for r in rows if r['roster'] == roster and r['variant'] == v]):.2f} "
                  f"calib_random {np.mean([r['calib_random'] for r in rows if r['roster'] == roster and r['variant'] == v]):.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_roster_subject.csv", index=False)
    if set(df.variant) != {"raw", "tma"}:
        print("DONE (single variant; run 04_summarize.py after both)", flush=True)
        return
    cols = ["base", "before_same", "calib_random", "calib_cover", "calib_entropy", "calib_oracle"]
    subj = df.groupby(["variant", "record"])[cols].mean()
    summ = {v: {c: float(subj.loc[v][c].mean()) for c in cols} for v in ("raw", "tma")}
    rng = np.random.default_rng(2026120131)

    def ci(diff):
        diff = np.asarray(diff)
        b = rng.integers(len(diff), size=(10000, len(diff)))
        return [float(diff.mean()), *np.percentile(diff[b].mean(1), [2.5, 97.5]).tolist()]
    r_, t_ = subj.loc["raw"], subj.loc["tma"]
    contrasts = {
        "tma_minus_raw_base": ci(t_.base - r_.base),
        "raw_calib_random_minus_base": ci(r_.calib_random - r_.before_same),
        "tma_calib_random_minus_raw_base_same_mask": ci(t_.calib_random - r_.before_same),
        "tma_calib_random_minus_raw_calib_random": ci(t_.calib_random - r_.calib_random),
        "raw_cover_minus_random": ci(r_.calib_cover - r_.calib_random),
        "tma_cover_minus_random": ci(t_.calib_cover - t_.calib_random),
        "raw_entropy_minus_random": ci(r_.calib_entropy - r_.calib_random),
        "tma_entropy_minus_random": ci(t_.calib_entropy - t_.calib_random),
    }
    res = dict(stage="exploratory pilot on HMC original-50 (already used by C on 11-30; not a confirmatory cohort)",
               rosters=[int(r) for r in rosters], subjects=int(subj.loc["raw"].shape[0]), calibration=CALIB,
               replay_neighbour_fallback_fraction=miss_total / max(rep_total, 1),
               means_macro_f1_pct=summ, subject_bootstrap_pp=contrasts,
               note="subject-level bootstrap over 50 HMC subjects, rosters averaged (fixed); exploratory only")
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
