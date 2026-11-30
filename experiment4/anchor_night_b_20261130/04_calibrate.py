"""Single-block calibration of the K1 BiGRU final layer on isolated debug nights.

Only the final Linear(128,5) layer (645 parameters) is updated; projection and
GRU are frozen, so every centre is represented by its frozen 128-d hidden state
(model in eval mode) and calibration is a softmax regression started at w0.

  loss = CE_ls(block labels; smoothing eps)            [mean over the block's scorable centres]
       + alpha * CE(replay batch of step t)             [mean over the replay batch]
       + lambda * ||w - w0||^2                          [sum of squares over all 645 parameters]

Each trial (block or full-label set) starts from the roster's base w0 with a new
Adam state; the replay index of step t is shared by all trials (03_replay_index).
Trials are optimised in parallel; Adam is element-wise and the summed loss has a
block-diagonal gradient, so this is identical to running them one by one.

Three configurations per debug night, all scored on the same reserved zones:
  uncal  : base model
  best   : post-hoc best single legal block (oracle on the debug zones; reference only)
  full   : all scorable window centres whose K1 inputs avoid the zones' K1 inputs
plus the expectation over legal blocks ("mean single block", what a uniform
random block would give on average).

Modes:
  --grid   coarse sweep, writes per-(roster, night, config) aggregates
  --final  one locked config, writes per-block zone confusion counts too
"""
import argparse
import itertools
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import OUT, ROOT, STAGES, k1_inputs, load_features  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
ContextHead = import_module("13_context_head").ContextHead


# ---------------------------------------------------------------- hidden states
def hidden_states(model, mean, std, x_all, rows):
    """Centre hidden state (128-d, eval mode) for K1 windows given as feature rows [N,3]."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(rows), 4096):
            xb = torch.from_numpy((x_all[rows[i:i + 4096]] - mean) / std)
            h, _ = model.gru(model.proj(xb))
            out.append(h[:, 1])
    return torch.cat(out) if out else torch.empty(0, 128)


def k1_row_or_none(rec, c, n, pos):
    try:
        return [pos[(rec, min(max(e, 0), n - 1))] for e in (c - 1, c, c + 1)]
    except KeyError:
        return None


# ---------------------------------------------------------------- metrics
def confusion(pred, y, mask):
    """pred,y,mask: [T,N] -> counts [T,5,5] (rows truth, cols prediction)."""
    idx = (y.clamp(min=0) * 5 + pred) + 25 * torch.arange(pred.shape[0])[:, None]
    w = mask.to(torch.float64)
    return torch.bincount(idx.flatten(), weights=w.flatten(), minlength=25 * pred.shape[0]).view(-1, 5, 5)


def macro_f1(cm):
    """cm [...,5,5] -> macro F1 with zero-denominator classes counted as 0."""
    tp = torch.diagonal(cm, dim1=-2, dim2=-1)
    denom = cm.sum(-1) + cm.sum(-2)
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1e-12), torch.zeros_like(tp))
    return f1.mean(-1)


def recall(cm):
    tp = torch.diagonal(cm, dim1=-2, dim2=-1)
    sup = cm.sum(-1)
    return torch.where(sup > 0, tp / sup.clamp(min=1e-12), torch.full_like(tp, float("nan")))


# ---------------------------------------------------------------- calibration engine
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


def pad(seqs, dim=129):
    n = max(len(y) for _, y in seqs)
    H = torch.zeros(len(seqs), n, dim)
    Y = torch.full((len(seqs), n), -1, dtype=torch.long)
    for i, (h, y) in enumerate(seqs):
        H[i, :len(y)] = h
        Y[i, :len(y)] = y
    return H, Y, Y >= 0


# ---------------------------------------------------------------- per-roster data
def roster_data(base_path, x_all, pos, labels, rec_df, cand_df, pool_df, rep_df, max_steps, full_df=None):
    base = torch.load(base_path, weights_only=False)
    roster = int(base["roster"])
    model = ContextHead(384)
    model.load_state_dict(base["state_dict"])
    model.eval()
    mean, std = base["mean"], base["std"]
    W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)   # [5,129]
    aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)                           # noqa: E731

    # replay hidden states for steps < max_steps
    rp = rep_df[(rep_df.roster == roster) & (rep_df.step < max_steps)].sort_values(["step", "slot"])
    n_ep = {r: len(labels[r]) for r in labels.files}
    rows = np.array([k1_row_or_none(r, e, n_ep[r], pos) for r, e in zip(rp.record_id, rp.epoch_index)])
    rep_h = aug(hidden_states(model, mean, std, x_all, rows)).view(max_steps, -1, 129)
    rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(max_steps, -1)

    nights = []
    for rec in pool_df[pool_df.roster == roster].record_id:
        info = rec_df.set_index("record_id").loc[rec]
        n, lab = n_ep[rec], labels[rec]
        zones = [(int(info[f"zone{k}_start"]), int(info[f"zone{k}_stop"])) for k in range(3)]
        z_in = [k1_inputs(a, b, n) for a, b in zones]
        ws, we = int(info.window_start), int(info.window_stop)
        cent = [c for c in range(ws, we) if lab[c] >= 0 and k1_row_or_none(rec, c, n, pos) is not None]
        crow = np.array([k1_row_or_none(rec, c, n, pos) for c in cent])
        h = aug(hidden_states(model, mean, std, x_all, crow))
        cidx = {c: i for i, c in enumerate(cent)}
        zc = [c for a, b in zones for c in range(a, b) if c in cidx]
        if full_df is not None:      # A-rule legal full-label centres (01b_prepare_from_A.py)
            allowed = set(full_df.loc[full_df.record_id == rec, "epoch_index"])
            full = [c for c in cent if c in allowed]
        else:
            full = [c for c in cent if all(not (max(c - 1, 0) < zb and za < min(c + 2, n)) for za, zb in z_in)]
        blocks = []
        for b in cand_df[(cand_df.record_id == rec) & cand_df.legal].itertuples():
            bc = [c for c in range(b.start_epoch, b.stop_epoch) if c in cidx]
            if bc:
                blocks.append((int(b.block_id), bc))
        nights.append({"record_id": rec, "subject_id": rec[:5], "h": h, "cidx": cidx,
                       "zone": (h[[cidx[c] for c in zc]], torch.tensor(lab[zc], dtype=torch.long)),
                       "full": (h[[cidx[c] for c in full]], torch.tensor(lab[full], dtype=torch.long)),
                       "blocks": [(bid, h[[cidx[c] for c in bc]], torch.tensor(lab[bc], dtype=torch.long))
                                  for bid, bc in blocks]})
    return roster, W0, rep_h, rep_y, nights


def zone_eval(P, nights, task_night):
    """P [T,5,129]; task_night [T] -> confusion [T,5,5] on each task's own night zones."""
    ZH, ZY, ZM = pad([n["zone"] for n in nights])
    logits = torch.einsum("tnd,tkd->tnk", ZH[task_night], P)
    return confusion(logits.argmax(-1), ZY[task_night], ZM[task_night])


# ---------------------------------------------------------------- main
def run_roster(data, configs, checkpoints, eps, final=False):
    roster, W0, rep_h, rep_y, nights = data
    blk_tasks, blk_night, blk_ids, blk_present = [], [], [], []
    for i, n in enumerate(nights):
        for bid, h, y in n["blocks"]:
            blk_tasks.append((h, y))
            blk_night.append(i)
            blk_ids.append(bid)
            blk_present.append(torch.bincount(y, minlength=5) > 0)
    BH, BY, BM = pad(blk_tasks)
    FH, FY, FM = pad([n["full"] for n in nights])
    blk_night = torch.tensor(blk_night)
    blk_present = torch.stack(blk_present)
    all_night = torch.arange(len(nights))
    cm0 = zone_eval(W0.expand(len(nights), -1, -1), nights, all_night)        # [nights,5,5]
    w0n = float(W0.norm())

    night_rows, block_rows = [], []
    for lr, alpha, lam in configs:
        bP = calibrate(W0, BH, BY, BM, rep_h, rep_y, lr, alpha, lam, eps, checkpoints)
        fP = calibrate(W0, FH, FY, FM, rep_h, rep_y, lr, alpha, lam, eps, checkpoints)
        for step in checkpoints:
            cmb = zone_eval(bP[step], nights, blk_night)                          # [T,5,5]
            cmf = zone_eval(fP[step], nights, all_night)
            dW_b = (bP[step] - W0).norm(dim=(1, 2))
            dW_f = (fP[step] - W0).norm(dim=(1, 2))
            f0 = macro_f1(cm0)
            fb = macro_f1(cmb)
            gain_b = fb - f0[blk_night]
            rec0, recb = recall(cm0), recall(cmb)
            drec = recb - rec0[blk_night]                                         # [T,5]
            absent = ~blk_present
            for i, n in enumerate(nights):
                m = blk_night == i
                g = gain_b[m]
                best = int(torch.argmax(g))
                da = drec[m][absent[m]]
                dp = drec[m][~absent[m]]
                night_rows.append({
                    "roster": roster, "record_id": n["record_id"], "subject_id": n["subject_id"],
                    "lr": lr, "alpha": alpha, "lam": lam, "eps": eps, "steps": step,
                    "n_blocks": int(m.sum()), "zone_n": int(cm0[i].sum()),
                    "f1_uncal": float(f0[i]), "gain_mean_block": float(g.mean()),
                    "gain_best_block": float(g[best]), "best_block_id": blk_ids[int(torch.nonzero(m)[best])],
                    "gain_full": float(macro_f1(cmf[i]) - f0[i]), "n_full_labels": int(FM[i].sum()),
                    "dW_block_mean": float(dW_b[m].mean()), "dW_full": float(dW_f[i]), "W0_norm": w0n,
                    "recall_change_absent_mean": float(torch.nanmean(da)) if da.numel() else float("nan"),
                    "recall_change_present_mean": float(torch.nanmean(dp)) if dp.numel() else float("nan"),
                    # confusion counts for pooled per-person metrics
                    "cm_uncal": cm0[i].flatten().tolist(),
                    "cm_mean_block": cmb[m].mean(0).flatten().tolist(),
                    "cm_best_block": cmb[m][best].flatten().tolist(),
                    "cm_full": cmf[i].flatten().tolist(),
                })
            if final:
                for t in range(len(blk_ids)):
                    i = int(blk_night[t])
                    block_rows.append({"roster": roster, "record_id": nights[i]["record_id"],
                                       "block_id": blk_ids[t], "steps": step,
                                       "n_block_labels": int(BM[t].sum()),
                                       "present_stages": "".join(str(s) for s in range(5) if blk_present[t, s]),
                                       "gain": float(gain_b[t]), "dW": float(dW_b[t]),
                                       "cm_after": cmb[t].flatten().tolist()})
    return night_rows, block_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rosters", type=int, nargs="*", help="subset of roster ids (default all)")
    ap.add_argument("--lr", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2, 3e-2])
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--lam", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0])
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[10, 25, 50, 100, 200, 300])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prep", default="prep", help="outputs/<prep> input set: prep (provisional) or prep_A")
    args = ap.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    out = OUT / "calib" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    x_all, pos, _ = load_features()
    prep = OUT / args.prep
    labels = np.load(prep / "labels.npz")
    rec_df = pd.read_csv(prep / "records.csv")
    cand_df = pd.read_csv(prep / "candidates.csv")
    pool_df = pd.read_csv(prep / "debug_pool.csv")
    full_df = pd.read_csv(prep / "full_centres.csv") if (prep / "full_centres.csv").exists() else None
    rep_df = pd.read_csv(OUT / "replay" / "replay_index.csv.gz")
    configs = list(itertools.product(args.lr, args.alpha, args.lam))
    max_steps = max(args.checkpoints)
    (out / "config.json").write_text(json.dumps({**vars(args), "n_configs": len(configs),
        "optimizer": "Adam (torch defaults betas=(0.9,0.999), eps=1e-8), new state per trial",
        "block_ce": "mean over the trial's scorable centres, label smoothing eps",
        "replay_ce": "mean over the step's replay batch (16 per present stage), no smoothing",
        "penalty": "lambda * sum of squares of (W|b) - (W0|b0) over 645 parameters",
        "model_mode": "eval (dropout off); proj and GRU frozen via cached hidden states",
        "provisional_inputs": args.prep != "prep_A", "prep": args.prep}, indent=2))
    paths = sorted((OUT / "base").glob("roster_*.pt"))
    if args.rosters:
        paths = [p for p in paths if int(p.stem.split("_")[1]) in args.rosters]
    all_nights, all_blocks = [], []
    for p in paths:
        t0 = time.time()
        data = roster_data(p, x_all, pos, labels, rec_df, cand_df, pool_df, rep_df, max_steps, full_df)
        nr, br = run_roster(data, configs, args.checkpoints, args.eps, args.final)
        all_nights += nr
        all_blocks += br
        print(f"roster {data[0]}: {len(data[4])} nights, {sum(len(n['blocks']) for n in data[4])} blocks, "
              f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(all_nights).to_pickle(out / "nights.pkl")
    if all_blocks:
        pd.DataFrame(all_blocks).to_pickle(out / "blocks.pkl")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
