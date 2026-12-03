"""Round two, B step 3: individual (single-block) calibration of every legal candidate.

Runs only after 02_select.py has locked the selection keys (checked by hash). Uses the
round-one base K1 BiGRU per roster and the B v02 locked configuration unchanged: final
Linear(128,5) only, Adam lr 3e-3, 200 steps, block CE with label smoothing 0.1, replay
CE weight 1 (round-one replay index, steps 0-199), lambda 0.1 * ||w - w0||^2, new optimiser
state per block. The calibration engine is imported from round one (04_calibrate.calibrate).

For each roster and new-subject night it stores, for every available window centre:
  before_prob [N,5]      base-model probabilities
  after_prob  [B,N,5]    probabilities after calibrating on each legal block (float16)
so any selection rule (random repeat, coverage, entropy, reduced pool) can be scored and
any pseudo-label rule applied without refitting.

Writes outputs/calib/roster_RR.npz and outputs/calib/blocks.csv (per block: labels used,
stages present, ||dW||).
"""
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import (CALIB, OUT, R1, R1_BASE, R1_REPLAY, RESULTS, ROOT, file_sha256, k1_physical,  # noqa: E402
                       load_features)

sys.path.insert(0, str(R1))
sys.path.insert(0, str(ROOT / "scripts"))
r1 = import_module("04_calibrate")
ContextHead = import_module("13_context_head").ContextHead


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    lock = json.loads((RESULTS / "selection_lock.json").read_text())
    for f, h in lock["files"].items():
        assert file_sha256(RESULTS / f) == h, f"{f} changed after the selection lock"
    out = OUT / "calib"
    out.mkdir(parents=True, exist_ok=True)
    x_all, pos, _ = load_features()
    labels = np.load(OUT / "prep" / "labels.npz")          # read only now, after the lock
    n_ep = {r: len(labels[r]) for r in labels.files}
    nights = pd.read_csv(RESULTS / "new_subject_nights.csv").set_index("record_id")
    rosters = pd.read_csv(RESULTS / "rosters.csv")
    cand = pd.read_csv(RESULTS / "candidates.csv")
    legal = cand[cand.legal]
    rep = pd.read_csv(R1_REPLAY)
    steps = CALIB["steps"]
    aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)     # noqa: E731
    block_rows = []
    for roster, rg in rosters.groupby("roster"):
        t0 = time.time()
        base = torch.load(R1_BASE / f"roster_{roster:02d}.pt", weights_only=False)
        model = ContextHead(384)
        model.load_state_dict(base["state_dict"])
        model.eval()
        mean, std = base["mean"], base["std"]
        W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        rp = rep[(rep.roster == roster) & (rep.step < steps)].sort_values(["step", "slot"])
        rrows = np.array([[pos[(r, e)] for e in k1_physical(c, n_ep[r])] for r, c in zip(rp.record_id, rp.epoch_index)])
        rep_h = aug(r1.hidden_states(model, mean, std, x_all, rrows)).view(steps, -1, 129)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(steps, -1)

        payload, tasks, owner = {}, [], []
        per_night = []
        for r in sorted(rg.itertuples(), key=lambda t: t.subject_id):
            rec = r.record_id
            nt = nights.loc[rec]
            n, lab = n_ep[rec], labels[rec]
            cent = np.array([c for c in range(int(nt.window_start), int(nt.window_stop))
                             if all((rec, e) in pos for e in k1_physical(c, n))])
            rows = np.array([[pos[(rec, e)] for e in k1_physical(c, n)] for c in cent])
            h = aug(r1.hidden_states(model, mean, std, x_all, rows))
            ci = {int(c): i for i, c in enumerate(cent)}
            lg = legal[legal.record_id == rec].sort_values("block_id")
            for b in lg.itertuples():
                bi = [ci[c] for c in range(b.start_epoch, b.stop_epoch)]
                y = torch.tensor(lab[cent[bi]], dtype=torch.long)
                tasks.append((h[bi][y >= 0], y[y >= 0]))
                owner.append((rec, int(b.block_id)))
                ys = y[y >= 0].numpy()
                block_rows.append({"roster": int(roster), "record_id": rec, "block_id": int(b.block_id),
                                   "n_block_labels": int(len(ys)),
                                   "present_stages": "".join(str(s) for s in range(5) if (ys == s).any())})
            per_night.append((rec, cent, h, lab[cent], lg.block_id.to_numpy()))
        BH, BY, BM = r1.pad(tasks)
        P = r1.calibrate(W0, BH, BY, BM, rep_h, rep_y, CALIB["lr"], CALIB["alpha"], CALIB["lam"], CALIB["eps"],
                         [steps])[steps]
        dW = (P - W0).norm(dim=(1, 2)).numpy()
        k = 0
        for rec, cent, h, truth, bids in per_night:
            with torch.inference_mode():
                before = (h @ W0.T).softmax(1).numpy().astype(np.float32)
                after = torch.einsum("nd,bkd->bnk", h, P[k:k + len(bids)]).softmax(-1).numpy().astype(np.float16)
            assert [o for o in owner[k:k + len(bids)]] == [(rec, int(b)) for b in bids]
            payload.update({f"{rec}_epoch": cent.astype(np.int32), f"{rec}_truth": truth.astype(np.int8),
                            f"{rec}_before_prob": before, f"{rec}_after_prob": after,
                            f"{rec}_block_id": bids.astype(np.int32), f"{rec}_dW": dW[k:k + len(bids)]})
            k += len(bids)
        np.savez_compressed(out / f"roster_{roster:02d}.npz", **payload)
        print(f"roster {roster}: {len(tasks)} blocks, {time.time() - t0:.0f}s", flush=True)
    br = pd.DataFrame(block_rows)
    br.to_csv(out / "blocks.csv", index=False)
    (out / "run_config.json").write_text(json.dumps({**CALIB, "base_models": "round-one outputs/base (B Release v02)",
        "replay": "round-one replay_index.csv.gz, steps 0-199", "torch": torch.__version__,
        "threads": 8, "deterministic": True, "blocks": len(br)}, indent=2))


if __name__ == "__main__":
    main()
