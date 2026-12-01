"""Run a paired development pilot for the second-round whole-night anchor experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "experiment3/whole_night_anchor_c"))
from verify_handoff import ASSETS, PHYS, W6, b_common, engine, sha

OUT = ROOT / "output/whole_night_anchor_round2_c_20261201"
HANDOFF = OUT / "b/experiment4/anchor_round2_b_20261201"
DEV16 = (
    "SC402", "SC406", "SC409", "SC417", "SC418", "SC427", "SC429", "SC430",
    "SC442", "SC448", "SC456", "SC462", "SC465", "SC471", "SC475", "SC480",
)
STAGES = ("W", "N1", "N2", "N3", "REM")
B_COMMIT = "dd51194d78dec79f455e14fd26f9cd84228d5117"
D_COMMIT = "b5d15e5f179a408c5e4b1050b63f269a5defceca"


def json_save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def fit(base, x, y, weight, eval_x, seed, steps, batch_size):
    torch.manual_seed(seed)
    model = engine.ContextHead(x.shape[-1]).to(x.device)
    model.load_state_dict(base["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    # Keep update counts and uniform sampling fixed even when pseudo-label pools differ.
    positions = torch.rand((steps, batch_size), device=x.device, generator=gen)
    batches = (positions * len(y)).long()
    for ids in batches:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[ids]), y[ids], reduction="none")
        weights = weight[ids]
        ((weights * loss).sum() / weights.sum()).backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        pred = torch.cat([model(x).argmax(1) for x in eval_x.split(2048)]).cpu().numpy()
    return model, pred


def training_pool(base, selected, cache, rule, lookup, features, device, pseudo):
    anchors = [tuple(key) for key in base["anchor_keys"]]
    keys = anchors.copy()
    labels = base["anchor_y"].tolist()
    weights = [1.0] * len(keys)
    ledger = []
    for rec, block, start, stop in selected:
        epoch = cache[f"{rec}_epoch"]
        inside = (epoch >= start) & (epoch < stop)
        assert inside.sum() == 60
        truth = cache[f"{rec}_truth"][inside]
        scorable = truth >= 0
        keys.extend((rec, int(e)) for e in epoch[inside][scorable])
        labels.extend(truth[scorable].tolist())
        weights.extend([1.0] * int(scorable.sum()))
        accepted = np.zeros(5, dtype=int)
        if pseudo:
            i, = np.flatnonzero(cache[f"{rec}_block_id"] == block)
            prob = cache[f"{rec}_after_prob"][i].astype(np.float32)
            predicted = prob.argmax(1)
            confidence = prob[np.arange(len(epoch)), predicted]
            mask = (~inside & (confidence >= rule["tau"])
                    & np.isin(predicted, rule["accepted_class_index"]))
            labels.extend(predicted[mask].tolist())
            weights.extend(np.take(rule["weight_by_class_index"], predicted[mask]).tolist())
            keys.extend((rec, int(e)) for e in epoch[mask])
            accepted = np.bincount(predicted[mask], minlength=5)
        ledger.append(dict(record_id=rec, subject_id=rec[:5], block_id=block,
                           start_epoch=start, stop_epoch=stop, n_truth=int(scorable.sum()),
                           **{f"n_pseudo_{stage}": int(n) for stage, n in zip(STAGES, accepted)}))
    assert len(keys) == len(set(keys)) and not {rec[:5] for rec, _ in keys} & set(DEV16)
    x = torch.as_tensor(features[lookup(keys)], device=device)
    mean = torch.as_tensor(base["mean"], device=device)
    std = torch.as_tensor(base["std"], device=device)
    return ((x - mean) / std, torch.tensor(labels, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device), ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rosters", nargs="+", type=int, default=[1, 8, 16, 24])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    assert len(set(args.rosters)) == len(args.rosters) and len(set(args.seeds)) == len(args.seeds)
    out = OUT / "development"
    out.mkdir(exist_ok=True)
    home = HANDOFF / "results"
    selection = json.loads((home / "selection_lock.json").read_bytes())
    assert selection["labels_read"] is False and 1 <= args.repeats <= selection["r_max"]
    for name, digest in selection["files"].items():
        assert sha(home / name) == digest, name
    rule_path = home / "pseudo_label_rule.json"
    rule = json.loads(rule_path.read_bytes())
    for name, digest in rule["hashes"].items():
        assert sha(home / name) == digest, name
    for line in (ASSETS / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split()
        assert sha(ASSETS / name) == digest, name
    w6_info = json.loads((W6 / "features_info.json").read_bytes())
    for name in ["eeg_std", "eog_std"]:
        assert sha(W6 / f"{name}.npy") == w6_info["files"][name]["sha256"], name
    b_common.PHYS, b_common.W6 = PHYS, W6
    features, positions, _ = b_common.load_features()
    with np.load(PHYS) as physical:
        lengths = dict(zip(physical["psg_record"], physical["psg_length"]))
    first_labels = ASSETS / "prep_A_phys/prep_A_phys/labels.npz"
    with np.load(first_labels) as labels:
        lengths.update({rec: len(labels[rec]) for rec in labels.files if rec not in lengths})
    nights = pd.read_csv(home / "new_subject_nights.csv")
    lengths.update(dict(zip(nights.record_id, nights.psg_epochs)))

    def lookup(keys):
        return np.array([[positions[rec, min(max(e, 0), lengths[rec] - 1)]
                          for e in (epoch - 1, epoch, epoch + 1)] for rec, epoch in keys])

    index = pd.read_csv(W6 / "index.csv")
    dev = index[index.subject_id.isin(DEV16) & index.y_true.between(0, 4)]
    dev = dev.sort_values(["subject_id", "record_id", "epoch_index"])
    assert dev.subject_id.nunique() == 16 and dev.record_id.nunique() == 32
    eval_x = torch.as_tensor(features[lookup(list(zip(dev.record_id, dev.epoch_index)))], device=device)
    eval_y = dev.y_true.to_numpy()
    groups = np.searchsorted(DEV16, dev.subject_id.to_numpy())
    keys = pd.read_csv(home / "selection_keys.csv")
    draws = pd.read_csv(home / "random_draws.csv.gz")
    candidates = pd.read_csv(home / "candidates.csv").set_index(["record_id", "block_id"])
    expected = pd.read_csv(home / "pseudo_block_counts.csv.gz").set_index(["roster", "record_id", "block_id"])
    rosters = pd.read_csv(home / "rosters.csv")
    config = dict(phase="development only", B=B_COMMIT, D=D_COMMIT, selection=selection,
                  pseudo_rule_sha256=sha(rule_path), base_asset_manifest_sha256=sha(ASSETS / "SHA256SUMS.txt"),
                  w6_index_sha256=sha(W6 / "index.csv"), w6_features=w6_info["files"],
                  physical_features_sha256=b_common.PHYS_SHA256,
                  calibration_shards={str(r): sha(HANDOFF / f"outputs/calib/roster_{r:02d}.npz")
                                      for r in args.rosters},
                  subjects=DEV16, scoring_centres=len(dev), scoring_nights=32,
                  rosters=args.rosters, seeds=args.seeds, repeats=args.repeats, batch=128, steps=300,
                  optimizer="AdamW, lr=0.001, weight_decay=0.0001", train="all K1 BiGRU parameters warm-started",
                  normalization="frozen roster base mean/std",
                  sampling="uniform with replacement from each arm's pool",
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), numpy=np.__version__,
                  script_sha256=sha(Path(__file__)))
    path = out / "pilot_protocol.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == json.loads(json.dumps(config)), "Development run configuration changed"
    else:
        json_save(path, config)
    total = len(args.rosters) * len(args.seeds) * (2 * args.repeats + 3)
    print(f"Verified B inputs. Development score: {len(dev)} epochs, 16 subjects, 32 nights. Fits: {total}", flush=True)
    fit_log, ledger_rows, count_rows = [], [], []
    predictions = dict(record=dev.record_id.to_numpy(dtype=str), epoch=dev.epoch_index.to_numpy())
    for roster in args.rosters:
        base = torch.load(ASSETS / f"base_models/base/roster_{roster:02d}.pt", weights_only=False,
                          map_location="cpu")
        rk = keys[keys.roster == roster]
        rr = rosters[rosters.roster == roster]
        assert base["roster"] == roster and len(rr) == len(rk) == 8
        assert set(rr.record_id) == set(rk.record_id)
        assert not set(rr.subject_id) & {rec[:5] for rec, _ in base["anchor_keys"]}
        labs = np.asarray(base["anchor_y"])
        assert len(labs) == 1200 and np.all((labs >= 0) & (labs < 5))
        ev = (eval_x - torch.as_tensor(base["mean"], device=device)) / torch.as_tensor(base["std"], device=device)
        calibration = HANDOFF / f"outputs/calib/roster_{roster:02d}.npz"
        with np.load(calibration, allow_pickle=False) as data:
            # Decompress each array once per roster, reusing the released calibration.
            cache = {name: data[name] for name in data.files if "_before_prob" not in name and "_dW" not in name}
        for arm in "ABCDE":
            reps = range(args.repeats) if arm in "AB" else [-1]
            for rep in reps:
                if arm in "AB":
                    selection_rows = draws[(draws.roster == roster) & (draws.repeat == rep)]
                    blocks = list(zip(selection_rows.record_id, selection_rows.block_id))
                else:
                    col = "entropy_block" if arm == "E" else "coverage_block"
                    blocks = list(zip(rk.record_id, rk[col]))
                assert {rec for rec, _ in blocks} == set(rr.record_id) and len(blocks) == 8
                selected = []
                for rec, bid in sorted(blocks):
                    row = candidates.loc[(rec, bid)]
                    assert row.legal
                    selected.append((rec, int(bid), int(row.start_epoch), int(row.stop_epoch)))
                pseudo = arm in "BDE"
                x, y, weight, ledger = training_pool(base, selected, cache, rule, lookup, features, device, pseudo)
                for row in ledger:
                    accepted = sum(row[f"n_pseudo_{stage}"] for stage in STAGES)
                    if pseudo:
                        b_report = expected.loc[(roster, row["record_id"], row["block_id"])]
                        assert accepted == b_report.n_accepted
                    ledger_rows.append(dict(roster=roster, arm=arm, repeat=rep, **row,
                                            pseudo_hours=accepted / 120))
                for seed in args.seeds:
                    name = f"r{roster:02d}_{arm}_{rep}_{seed}"
                    started = perf_counter()
                    model, pred = fit(base, x, y, weight, ev, seed, config["steps"], config["batch"])
                    seconds = perf_counter() - started
                    weights_path = out / f"{name}.pt"
                    torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                                    base_roster=roster, train_seed=seed, arm=arm, repeat=rep,
                                    mean=base["mean"], std=base["std"]), weights_path)
                    predictions[name] = pred.astype(np.uint8)
                    matrices = np.bincount(groups * 25 + eval_y * 5 + pred, minlength=16 * 25).reshape(16, 5, 5)
                    f1 = 2 * matrices.diagonal(axis1=1, axis2=2)
                    denom = matrices.sum(1) + matrices.sum(2)
                    scores = np.divide(f1, denom, out=np.zeros_like(f1, dtype=float), where=denom > 0).mean(1)
                    fit_log.append(dict(roster=roster, arm=arm, repeat=rep, seed=seed, seconds=seconds,
                                        macro_f1=float(scores.mean()), n_train=len(y), model=weights_path.name,
                                        model_sha256=sha(weights_path)))
                    for subject, score, mat in zip(DEV16, scores, matrices):
                        count_rows.append(dict(roster=roster, arm=arm, repeat=rep, seed=seed, subject=subject,
                                               macro_f1=score, counts=json.dumps(mat.tolist())))
                    print(f"{len(fit_log)}/{total} {name} {seconds:.2f}s", flush=True)
    pd.DataFrame(fit_log).to_csv(out / "fits.csv", index=False)
    pd.DataFrame(ledger_rows).to_csv(out / "selection_and_acceptance.csv", index=False)
    pd.DataFrame(count_rows).to_csv(out / "subject_counts.csv", index=False)
    np.savez_compressed(out / "development_predictions.npz", **predictions)


if __name__ == "__main__":
    main()
