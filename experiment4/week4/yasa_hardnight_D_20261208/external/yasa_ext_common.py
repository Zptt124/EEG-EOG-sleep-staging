"""YASA 逐晚校准外部确认：公共函数（D，2026-12-08）。

与 HMC 开发集各轮（labelfree / hardnight / selection）使用的实现逐行相同：
  calibrate      —— v02 校准引擎（原文件 tta_pilot/vendor/04_calibrate.py 的 calibrate()，逐字复制）
  bias_only      —— 只调偏置（原 hardnight/01_hardnight.py）
  f1_batch       —— 逐人五类等权 Macro-F1（原 tta_pilot/05_validity.py，逐字复制）
  其余：far_mask、kappa_batch、n1_batch、clinical、em_prior、fit_bcts、src_bias、blocks、allocate、stratified。
"""
import sys

import numpy as np
import torch
from torch.nn import functional as F

CALIB = dict(lr=3e-3, steps=200, eps=0.1, alpha=1.0, lam=0.1)
BUDGET = 60
STAGES = ["W", "N1", "N2", "N3", "REM"]


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def calibrate(P0, H, Y, M, rep_h, rep_y, lr, alpha, lam, eps, checkpoints):
    """P0 [5,129] base (weight|bias). H [T,N,129] (last col = 1), Y/M [T,N].
    rep_h [S,R,129], rep_y [S,R]. Returns {step: P [T,5,129]}."""
    T = H.shape[0]
    P = P0.expand(T, -1, -1).clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    n_eff = M.sum(1).clamp(min=1)
    out = {}
    if 0 in checkpoints:
        out[0] = P.detach().clone()
    for t in range(max(checkpoints)):
        opt.zero_grad(set_to_none=True)
        logits = torch.einsum("tnd,tkd->tnk", H, P)
        ce = F.cross_entropy(logits.reshape(-1, 5), Y.clamp(min=0).reshape(-1),
                             label_smoothing=eps, reduction="none").view(T, -1)
        loss_t = (ce * M).sum(1) / n_eff
        if alpha:
            rl = torch.einsum("rd,tkd->trk", rep_h[t], P)
            loss_t = loss_t + alpha * F.cross_entropy(rl.reshape(-1, 5), rep_y[t].repeat(T),
                                                      reduction="none").view(T, -1).mean(1)
        if lam:
            loss_t = loss_t + lam * ((P - P0) ** 2).sum((1, 2))
        loss_t.sum().backward()
        opt.step()
        if t + 1 in checkpoints:
            out[t + 1] = P.detach().clone()
    return out


def bias_only(P0, H, Y, Mk, rep_h, rep_y, lr, alpha, lam, eps, checkpoints):
    """P = [I | b]，只学 b（5 个参数）；其余与 calibrate 相同。"""
    T = H.shape[0]
    base = P0.expand(T, -1, -1).clone()
    b = torch.zeros(T, 5, 1, device=P0.device, requires_grad=True)
    opt = torch.optim.Adam([b], lr=lr)
    n_eff = Mk.sum(1).clamp(min=1)
    out = {}
    for t in range(max(checkpoints)):
        opt.zero_grad(set_to_none=True)
        P = torch.cat([base[:, :, :-1], base[:, :, -1:] + b], 2)
        logits = torch.einsum("tnd,tkd->tnk", H, P)
        ce = F.cross_entropy(logits.reshape(-1, 5), Y.clamp(min=0).reshape(-1),
                             label_smoothing=eps, reduction="none").view(T, -1)
        loss_t = (ce * Mk).sum(1) / n_eff
        if alpha:
            rl = torch.einsum("rd,tkd->trk", rep_h[t], P)
            loss_t = loss_t + alpha * F.cross_entropy(rl.reshape(-1, 5), rep_y[t].repeat(T),
                                                      reduction="none").view(T, -1).mean(1)
        if lam:
            loss_t = loss_t + lam * (b ** 2).sum((1, 2))
        loss_t.sum().backward()
        opt.step()
        if t + 1 in checkpoints:
            out[t + 1] = torch.cat([base[:, :, :-1], base[:, :, -1:] + b.detach()], 2)
    return out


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


def far_mask(lab, N, d=1):
    m = np.ones(N, bool)
    for off in range(-d, d + 1):
        j = lab + off
        m[j[(j >= 0) & (j < N)]] = False
    return m


def kappa_batch(P, Y, M):
    oh_p = np.eye(5)[P]
    oh_y = np.eye(5)[Y]
    cm = np.einsum("kn,nc,knd->kcd", M.astype(float), oh_y, oh_p)
    n = cm.sum((1, 2))
    po = np.trace(cm, axis1=1, axis2=2) / np.maximum(n, 1)
    pe = (cm.sum(2) * cm.sum(1)).sum(1) / np.maximum(n, 1) ** 2
    return np.where(1 - pe > 0, (po - pe) / np.maximum(1 - pe, 1e-12), np.nan)


def n1_batch(P, Y, M):
    """N1 F1 [K]；掩码内没有 N1 真值时为 NaN。"""
    yt = (Y == 1)[None] & M
    pp = (P == 1) & M
    sup = yt.sum(1)
    f = 200.0 * (yt & pp).sum(1) / np.maximum(sup + pp.sum(1), 1)
    return np.where(sup > 0, f, np.nan)


def clinical(P):
    """P [K,N] → dict 指标 [K]（分钟，每 epoch 0.5 分钟）。"""
    P = np.atleast_2d(P)
    K, N = P.shape
    sleep = P != 0
    has = sleep.any(1)
    first = sleep.argmax(1)
    last = N - 1 - sleep[:, ::-1].argmax(1)
    cw = np.cumsum(P == 0, 1)
    rows = np.arange(K)
    waso = np.where(has, cw[rows, last] - cw[rows, first], 0) * 0.5
    rem = P == 4
    has_rem = rem.any(1) & has
    lat = np.where(has_rem, (rem.argmax(1) - first) * 0.5, np.nan)
    out = dict(TST=sleep.sum(1) * 0.5, WASO=waso, REMlat=lat)
    for c, s in enumerate(STAGES):
        out[f"{s}_min"] = (P == c).sum(1) * 0.5
    return out


def clin_err(P, truth):
    c = clinical(P)
    e = {k: np.abs(c[k] - truth[k][0]) for k in c}
    e["stageL1"] = sum(e[f"{s}_min"] for s in STAGES)
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in e.items()}


def em_prior(q, pi_s, tol=1e-8, it=1000):
    pi_t = pi_s.copy()
    for _ in range(it):
        r = q * (pi_t / pi_s)
        r /= r.sum(1, keepdims=True)
        new = r.mean(0)
        done = np.abs(new - pi_t).max() < tol
        pi_t = new
        if done:
            break
    r = q * (pi_t / pi_s)
    return r / r.sum(1, keepdims=True)


def em_prior_map(q, pi_s, A, tol=1e-8, it=1000):
    """阻尼（MAP）EM：先验更新为 (Σr + A·pi_s) / (N + A)，A 为伪计数（12-08 审计修订）。"""
    pi_t = pi_s.copy()
    N = len(q)
    for _ in range(it):
        r = q * (pi_t / pi_s)
        r /= r.sum(1, keepdims=True)
        new = (r.sum(0) + A * pi_s) / (N + A)
        done = np.abs(new - pi_t).max() < tol
        pi_t = new
        if done:
            break
    r = q * (pi_t / pi_s)
    return r / r.sum(1, keepdims=True)


def src_bias(rep_lp, rep_y):
    """L_SRC：只用回放段学全局偏置（目标标签项为 0）。"""
    b = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([b], lr=CALIB["lr"])
    for t in range(CALIB["steps"]):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(rep_lp[t] + b, rep_y[t]) + CALIB["lam"] * (b ** 2).sum()
        loss.backward()
        opt.step()
    return b.detach().numpy().astype(np.float64)


def fit_bcts(lp, y):
    """BCTS：logits = lp / T + b，在回放段上用 L-BFGS 最小化 NLL。"""
    x, t = torch.tensor(lp, dtype=torch.float64), torch.tensor(y, dtype=torch.long)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT, b], lr=0.5, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x / logT.exp() + b, t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp()), b.detach().numpy()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def blocks(rng, N, K, L):
    """在所有不重叠摆法中均匀抽 K 个长 L 的块。"""
    c = np.sort(rng.choice(N - K * L + K, K, replace=False))
    starts = c + np.arange(K) * (L - 1)
    return np.sort((starts[:, None] + np.arange(L)[None]).ravel())


def allocate(target_w, cap):
    """按权重分 BUDGET 个名额（最大余数法），超过容量的层取满，余量按权重再分给有余量的层。"""
    n = np.zeros(5, int)
    w = np.where(cap > 0, target_w, 0.0).astype(float)
    left = BUDGET
    while left > 0:
        open_ = (cap - n) > 0
        ww = np.where(open_, w, 0.0)
        if ww.sum() <= 0:
            ww = open_.astype(float)
        raw = left * ww / ww.sum()
        add = np.floor(raw).astype(int)
        rem = left - add.sum()
        order = np.argsort(-(raw - add), kind="stable")
        for i in order[:rem]:
            add[i] += 1
        add = np.minimum(add, cap - n)
        if add.sum() == 0:
            add[np.argmax(np.where(open_, cap - n, -1))] = 1
        n += add
        left = BUDGET - n.sum()
    return n


def stratified(rng, pred, n_alloc):
    idx = []
    for c in range(5):
        pool = np.flatnonzero(pred == c)
        if n_alloc[c]:
            idx.append(rng.choice(pool, n_alloc[c], replace=False))
    return np.sort(np.concatenate(idx))
