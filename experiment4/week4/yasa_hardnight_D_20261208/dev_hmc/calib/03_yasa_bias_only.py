"""D（12-05）：YASA 校准的"只调偏置"敏感性（prelock.md 第 4 节预先写明；锁定后补实现，规则不变）。

做法：原样运行 02_yasa_calib.py 的全部流程，只把 YASA 一侧的校准器换成只学偏置的版本：
  P = [I | b]，只有 b（5 个参数）可学，初值 0。损失与 v02 引擎逐项相同：
  带 label smoothing 0.1 的交叉熵（标注段）+ 回放交叉熵 × α=1 + λ=0.1 × ||P − P0||²（此处等于 ||b||²），
  Adam lr 3e-3，200 步。K1 一侧仍用原 v02 引擎（结果与 02 相同，复现门槛照常核对）。
相当于逐晚的类先验校正：只移动 5 个 log 概率的偏置，不改变 YASA 各类分数之间的相对权重。
"""
import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("yasa_calib", HERE / "02_yasa_calib.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

_orig_load = M.V.load_engine


def bias_only(P0, H, Y, Mk, rep_h, rep_y, lr, alpha, lam, eps, checkpoints):
    T = H.shape[0]
    base = P0.expand(T, -1, -1).clone()
    b = torch.zeros(T, 5, 1, device=P0.device, requires_grad=True)
    opt = torch.optim.Adam([b], lr=lr)
    n_eff = Mk.sum(1).clamp(min=1)
    out = {}
    if 0 in checkpoints:
        out[0] = base.clone()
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


def load_engine(path):
    engine, extra = _orig_load(path)

    def dispatch(P0, *args):
        # YASA 的参数是 [5,6]；K1 的是 [5,129]，仍走原引擎
        return bias_only(P0, *args) if P0.shape[1] == 6 else engine(P0, *args)
    return dispatch, extra


M.V.load_engine = load_engine

if __name__ == "__main__":
    if "--out" not in sys.argv:
        print("ERROR: --out is required", flush=True)
        sys.exit(1)
    M.main()
