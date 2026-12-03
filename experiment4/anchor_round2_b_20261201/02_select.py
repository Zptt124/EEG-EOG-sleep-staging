"""Round two, B step 2: label-free selection keys (written before any new-block truth is read).

For every roster and new-subject night, over that night's legal candidates:
  coverage  : C round-one definition. 384-d centre features standardised by the roster base
              model's anchor mean/std, rowwise L2; for each candidate, mean over available
              window centres outside the candidate of the max cosine to the candidate's centres.
  entropy   : base model (before calibration) 5-class predictive entropy per centre, averaged
              over the candidate's 60 centres.
  random    : R_MAX independent uniform draws per (roster, subject) from the legal pool,
              PCG64(SeedSequence([20261201, 3, roster, repeat])); C takes the first R repeats.
Ties on coverage / entropy go to the earliest block. Selections are repeated on the
distance-reduced pool (legal and >= 30 min from the nearest QC zone).

This script never opens labels.npz.
Writes results/selection_scores.csv, results/selection_keys.csv, results/random_draws.csv.gz,
results/selection_lock.json (hashes + seeds).
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import (DIST_MIN, OUT, R1_BASE, RESULTS, ROOT, SEED, file_sha256, k1_physical,  # noqa: E402
                       load_features, rng_for)

sys.path.insert(0, str(ROOT / "scripts"))
ContextHead = import_module("13_context_head").ContextHead
R_MAX = 200


def night_inputs(rec, ws, we, n, pos):
    cent = [c for c in range(ws, we) if all((rec, e) in pos for e in k1_physical(c, n))]
    rows = np.array([[pos[(rec, e)] for e in k1_physical(c, n)] for c in cent])
    return np.array(cent), rows


def load_base(roster):
    base = torch.load(R1_BASE / f"roster_{roster:02d}.pt", weights_only=False)
    m = ContextHead(384)
    m.load_state_dict(base["state_dict"])
    return m.eval(), torch.as_tensor(base["mean"]), torch.as_tensor(base["std"]), base


def base_logits(model, mean, std, x):
    with torch.inference_mode():
        return model(torch.as_tensor((x - mean.numpy()) / std.numpy()))


def top(df, col):
    """Highest score, earliest block on ties."""
    best = df[col].max()
    return int(df.loc[df[col] == best, "block_id"].min())


def main():
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    x_all, pos, _ = load_features()
    nights = pd.read_csv(RESULTS / "new_subject_nights.csv").set_index("record_id")
    rosters = pd.read_csv(RESULTS / "rosters.csv")
    cand = pd.read_csv(RESULTS / "candidates.csv")
    legal = cand[cand.legal]
    score_rows, key_rows = [], []
    for roster, rg in rosters.groupby("roster"):
        model, mean, std, base = load_base(int(roster))
        assert not {r[:5] for r, _ in base["anchor_keys"]} & set(rg.subject_id)
        for r in rg.itertuples():
            nt = nights.loc[r.record_id]
            cent, rows = night_inputs(r.record_id, int(nt.window_start), int(nt.window_stop), int(nt.psg_epochs), pos)
            x = x_all[rows]
            z = torch.nn.functional.normalize((torch.as_tensor(x[:, 1]) - mean) / std, dim=1)
            cos = z @ z.T
            logp = base_logits(model, mean, std, x).log_softmax(1)
            ent = -(logp.exp() * logp).sum(1).numpy()
            ci = {int(c): i for i, c in enumerate(cent)}
            lg = legal[legal.record_id == r.record_id].sort_values("block_id")
            for b in lg.itertuples():
                bi = [ci[c] for c in range(b.start_epoch, b.stop_epoch)]
                out = np.ones(len(cent), bool)
                out[bi] = False
                cov = float(cos[:, bi].amax(1)[torch.from_numpy(out)].mean())
                score_rows.append({"roster": int(roster), "subject_id": r.subject_id, "record_id": r.record_id,
                                   "block_id": int(b.block_id), "start_epoch": int(b.start_epoch),
                                   "stop_epoch": int(b.stop_epoch), "gap_to_qc_epochs": int(b.gap_to_qc_epochs),
                                   "coverage": cov, "entropy": float(ent[bi].mean())})
            sc = pd.DataFrame(score_rows[-len(lg):])
            far = sc[sc.gap_to_qc_epochs >= DIST_MIN]
            key_rows.append({"roster": int(roster), "subject_id": r.subject_id, "record_id": r.record_id,
                             "n_legal": len(sc), "coverage_block": top(sc, "coverage"),
                             "entropy_block": top(sc, "entropy"), "n_legal_far": len(far),
                             "coverage_block_far": top(far, "coverage") if len(far) else -1,
                             "entropy_block_far": top(far, "entropy") if len(far) else -1})
        print("roster", roster, flush=True)
    # random draws: one generator per (roster, repeat), subjects in sorted order
    draws = []
    sc_all = pd.DataFrame(score_rows)
    for roster, rg in rosters.groupby("roster"):
        subs = sorted(rg.subject_id)
        pools = {s: sc_all[(sc_all.roster == roster) & (sc_all.subject_id == s)] for s in subs}
        for rep in range(R_MAX):
            g = rng_for(3, int(roster), rep)
            for s in subs:
                p = pools[s]
                far = p[p.gap_to_qc_epochs >= DIST_MIN]
                draws.append({"roster": int(roster), "repeat": rep, "subject_id": s, "record_id": p.record_id.iloc[0],
                              "block_id": int(p.block_id.iloc[g.integers(len(p))]),
                              "block_id_far": int(far.block_id.iloc[g.integers(len(far))]) if len(far) else -1})
    sc_all.to_csv(RESULTS / "selection_scores.csv", index=False)
    pd.DataFrame(key_rows).to_csv(RESULTS / "selection_keys.csv", index=False)
    pd.DataFrame(draws).to_csv(RESULTS / "random_draws.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    lock = {"seed": SEED, "random_rule": "PCG64(SeedSequence([20261201, 3, roster, repeat])); per repeat, subjects in "
                                         "sorted order, each draws integers(n_legal) then integers(n_legal_far)",
            "r_max": R_MAX, "dist_min_epochs": DIST_MIN, "labels_read": False,
            "files": {f: file_sha256(RESULTS / f) for f in
                      ("selection_scores.csv", "selection_keys.csv", "random_draws.csv.gz", "candidates.csv",
                       "rosters.csv", "new_subject_nights.csv")}}
    (RESULTS / "selection_lock.json").write_text(json.dumps(lock, indent=2))
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
