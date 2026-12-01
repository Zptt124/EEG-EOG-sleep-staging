"""Fit the locked second-round C experiment. This entry point never opens HMC labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from run_development import (ASSETS, B_COMMIT, DEV16, HANDOFF, OUT, PHYS, STAGES,
                             W6, b_common, engine, json_save, sha)

D_LOCK = "d52c656f25839774d791d1edddf889abd0e9bbd5"
FORMAL = OUT / "formal"
SEEDS = tuple(range(10))
STEPS, BATCH = 300, 128


def verify_handoff():
    home = HANDOFF / "results"
    lock = json.loads((home / "selection_lock.json").read_bytes())
    assert not lock["labels_read"]
    rule = json.loads((home / "pseudo_label_rule.json").read_bytes())
    for name, digest in (lock["files"] | rule["hashes"]).items():
        assert sha(home / name) == digest, name
    for line in (ASSETS / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split()
        assert sha(ASSETS / name) == digest, name
    cohort_home = OUT / "d/experiment4/week4/anchor_r2_D_20261201/hmc_cohort/handoff_to_C"
    receipt = json.loads((cohort_home / "handoff_receipt.json").read_bytes())
    for name, digest in receipt["files"].items():
        assert sha(cohort_home / name) == digest, name
    cohort = pd.read_csv(cohort_home / "hmc_independent_cohort_v01.csv")
    assert len(cohort) == cohort.subject_id.nunique() == 101
    assert cohort.n_scoring_epochs.sum() == 91053
    return home, lock, rule, receipt


def plan(home):
    counts = pd.read_csv(home / "pseudo_block_counts.csv.gz").set_index(
        ["roster", "record_id", "block_id"]).n_accepted
    keys = pd.read_csv(home / "selection_keys.csv")
    draws = pd.read_csv(home / "random_draws.csv.gz")
    all_plans, pairs = {}, []
    for roster, rows in keys.groupby("roster"):
        rows = rows.sort_values("record_id")
        recs = tuple(rows.record_id)
        assert len(recs) == len(set(recs)) == 8 and not {r[:5] for r in recs} & set(DEV16)
        cov, ent = tuple(rows.coverage_block), tuple(rows.entropy_block)
        cov_n = tuple(int(counts[roster, rec, block]) for rec, block in zip(recs, cov))
        ent_n = tuple(int(counts[roster, rec, block]) for rec, block in zip(recs, ent))
        tasks = dict(C=(cov, None), D=(cov, cov_n), E=(ent, ent_n))
        reuse_d = {}
        for rep in range(10):
            r = draws[(draws.roster == roster) & (draws.repeat == rep)].sort_values("record_id")
            assert tuple(r.record_id) == recs
            random = tuple(r.block_id)
            random_n = tuple(int(counts[roster, rec, block]) for rec, block in zip(recs, random))
            tasks[f"A{rep}"] = (random, None)
            tasks[f"B{rep}"] = (random, random_n)
            matched = tuple(min(n_b, n_d) for n_b, n_d in zip(random_n, cov_n))
            b_model, d_model = f"B{rep}", "D"
            if matched != random_n:
                b_model = f"MB{rep}"
                tasks[b_model] = (random, matched)
            if matched != cov_n:
                d_model = reuse_d.setdefault(matched, f"MD{rep}")
                tasks[d_model] = (cov, matched)
            pairs.append(dict(roster=roster, repeat=rep, matched_B=b_model, matched_D=d_model,
                              n_pseudo=int(sum(matched))))
        all_plans[roster] = (recs, tasks)
    assert len(all_plans) == 26 and len(pairs) == 260
    assert sum(len(tasks) for _, tasks in all_plans.values()) * len(SEEDS) == 11090
    return all_plans, pairs


def train_rows(roster, recs, blocks, quotas, base, cache, candidates, rule, bookkeeping):
    keys = [tuple(key) for key in base["anchor_keys"]]
    labels = base["anchor_y"].tolist()
    weights = [1.] * len(keys)
    assert not {r[:5] for r, _ in keys} & ({r[:5] for r in recs} | set(DEV16))
    for i, (rec, block) in enumerate(zip(recs, blocks)):
        candidate = candidates.loc[rec, block]
        assert candidate.legal
        epoch = cache[f"{rec}_epoch"]
        inside = (epoch >= candidate.start_epoch) & (epoch < candidate.stop_epoch)
        assert inside.sum() == 60
        truth = cache[f"{rec}_truth"][inside]
        scorable = truth >= 0
        keys.extend((rec, int(e)) for e in epoch[inside][scorable])
        labels.extend(truth[scorable].tolist())
        weights.extend([1.] * int(scorable.sum()))
        n_selected = np.zeros(len(STAGES), dtype=int)
        if quotas is not None:
            row, = np.flatnonzero(cache[f"{rec}_block_id"] == block)
            prob = cache[f"{rec}_after_prob"][row].astype(np.float32)
            pred = prob.argmax(1)
            conf = prob[np.arange(len(epoch)), pred]
            accepted = np.flatnonzero(~inside & (conf >= rule["tau"])
                                      & np.isin(pred, rule["accepted_class_index"]))
            assert len(accepted) == bookkeeping[roster, rec, block]
            if quotas[i] != len(accepted):
                rank = np.lexsort((epoch[accepted], -conf[accepted]))
                accepted = np.sort(accepted[rank[:quotas[i]]])
            assert len(accepted) == quotas[i]
            keys.extend((rec, int(e)) for e in epoch[accepted])
            labels.extend(pred[accepted].tolist())
            weights.extend(np.take(rule["weight_by_class_index"], pred[accepted]).tolist())
            n_selected = np.bincount(pred[accepted], minlength=len(STAGES))
        yield dict(record_id=rec, block_id=block, start_epoch=int(candidate.start_epoch),
                   stop_epoch=int(candidate.stop_epoch), truth_centres=int(scorable.sum()),
                   **{f"pseudo_{stage}": int(n) for stage, n in zip(STAGES, n_selected)})
    assert len(set(keys)) == len(keys)
    yield keys, labels, weights


def fit(model, base, x, y, w, seed):
    torch.manual_seed(seed)
    model.load_state_dict(base["state_dict"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    for ids in (torch.rand((STEPS, BATCH), device=x.device, generator=gen) * len(y)).long():
        opt.zero_grad(set_to_none=True)
        weight = w[ids]
        loss = F.cross_entropy(model(x[ids]), y[ids], reduction="none")
        ((weight * loss).sum() / weight.sum()).backward()
        opt.step()


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--preflight", action="store_true")
    arg.add_argument("--rosters", nargs="+", type=int)
    args = arg.parse_args()
    FORMAL.mkdir(exist_ok=True)
    home, selection, rule, cohort = verify_handoff()
    plans, pairs = plan(home)
    w6_info = json.loads((W6 / "features_info.json").read_bytes())
    for name in ("eeg_std", "eog_std"):
        assert sha(W6 / f"{name}.npy") == w6_info["files"][name]["sha256"], name
    config = dict(
        B=B_COMMIT, D=D_LOCK, selection_lock=selection,
        pseudo_rule_sha256=sha(home / "pseudo_label_rule.json"),
        full_cohort_receipt=cohort, real_stage_truth_stage="after final freeze",
        rosters=list(plans), seeds=list(SEEDS), random_repeats=list(range(10)),
        primary_fits=5980, matched_extra_fits=5110, steps=STEPS, batch=BATCH,
        optimizer="AdamW lr=0.001 wd=0.0001, update all K1 BiGRU parameters",
        normalization="fixed roster B v02 mean and std",
        sampling="uniform with replacement; paired training seed numbers",
        match="unconditional, per roster/repeat/seed/subject; confidence desc and physical epoch asc; reuse identical training pools",
        statistics=dict(main="D-B in percentage points, equal-subject five-class Macro-F1",
                        bootstrap=10000, seed=2026120103, overlap_sensitivity_halfwidth_factor=1.75,
                        overlap_high_variance_reference_factor=2.0, practical_margin_pp=1.0),
        first_round_asset_manifest=sha(ASSETS / "SHA256SUMS.txt"), w6=w6_info,
        w6_index=sha(W6 / "index.csv"), physical=b_common.PHYS_SHA256,
        b_calibration_shards={str(r): sha(HANDOFF / f"outputs/calib/roster_{r:02d}.npz") for r in plans},
        script_sha256=sha(Path(__file__)),
    )
    lock_file = FORMAL / "formal_protocol.json"
    if lock_file.exists():
        assert json.loads(lock_file.read_bytes()) == json.loads(json.dumps(config)), "Locked configuration changed"
    else:
        json_save(lock_file, config)
        pd.DataFrame(pairs).to_csv(FORMAL / "matched_pairs.csv", index=False)
    print("Verified and locked: 5,980 primary + 5,110 matched = 11,090 fits", flush=True)
    if args.preflight:
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    b_common.PHYS, b_common.W6 = PHYS, W6
    features, p, _ = b_common.load_features()
    with np.load(PHYS) as f:
        lengths = dict(zip(f["psg_record"], f["psg_length"]))
    with np.load(ASSETS / "prep_A_phys/prep_A_phys/labels.npz") as f:
        lengths.update({rec: len(f[rec]) for rec in f.files if rec not in lengths})
    nights = pd.read_csv(home / "new_subject_nights.csv")
    lengths.update(dict(zip(nights.record_id, nights.psg_epochs)))
    candidates = pd.read_csv(home / "candidates.csv").set_index(["record_id", "block_id"])
    bookkeeping = pd.read_csv(home / "pseudo_block_counts.csv.gz").set_index(
        ["roster", "record_id", "block_id"]).n_accepted.to_dict()
    model = engine.ContextHead(384).to(device)
    weights = FORMAL / "weights"
    weights.mkdir(exist_ok=True)
    completed = sum(1 for _ in weights.glob("*/r*.pt"))
    launch = perf_counter()
    fresh = 0
    for roster in args.rosters or plans:
        recs, tasks = plans[roster]
        folder = weights / f"{roster:02d}"
        folder.mkdir(exist_ok=True)
        base = torch.load(ASSETS / f"base_models/base/roster_{roster:02d}.pt",
                          map_location="cpu", weights_only=False)
        assert base["roster"] == roster
        mean = torch.as_tensor(base["mean"], device=device)
        std = torch.as_tensor(base["std"], device=device)
        with np.load(HANDOFF / f"outputs/calib/roster_{roster:02d}.npz") as data:
            cache = {name: data[name] for name in data.files if "_before_prob" not in name and "_dW" not in name}
        ledger = []
        for name, (blocks, quotas) in tasks.items():
            *info, (keys, labels, w) = train_rows(roster, recs, blocks, quotas, base, cache, candidates,
                                                 rule, bookkeeping)
            ledger.extend(dict(roster=roster, task=name, **entry) for entry in info)
            paths = [folder / f"r{roster:02d}_{name}_{seed}.pt" for seed in SEEDS]
            todo = [(seed, path) for seed, path in zip(SEEDS, paths) if not path.exists()]
            if not todo:
                continue
            indices = [[p[rec, min(max(e, 0), lengths[rec] - 1)]
                        for e in (epoch - 1, epoch, epoch + 1)] for rec, epoch in keys]
            x = (torch.as_tensor(features[indices], device=device) - mean) / std
            y = torch.as_tensor(labels, device=device)
            w = torch.as_tensor(w, dtype=torch.float32, device=device)
            for seed, path in todo:
                start = perf_counter()
                fit(model, base, x, y, w, seed)
                temp = path.with_suffix(".tmp")
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temp)
                temp.replace(path)
                fresh += 1
                completed += 1
                elapsed = perf_counter() - launch
                print(f"{completed}/11090 {path.stem} {perf_counter()-start:.2f}s "
                      f"fit_eta_hours={elapsed/fresh*(11090-completed)/3600:.2f}", flush=True)
        pd.DataFrame(ledger).to_csv(folder / "training_ledger.csv", index=False)
        print(f"Roster {roster:02d} complete", flush=True)


if __name__ == "__main__":
    main()

