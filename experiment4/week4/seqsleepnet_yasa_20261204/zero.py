"""Run blinded HMC inference and apply the predeclared HMC gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import sys

import numpy as np
import torch

from external import hmc_signal, yasa_predict
from inputs import (CFG, HERE, HMC_FEATURE, HMC_OLD, K1, WORK, digest, spectrogram,
                    window_positions, write)
from source import make_model

sys.path.insert(0, str(HERE.parent / "strong_layout_C_20261203"))
from score import matrices, scores


def save_arrays(target, **data):
    pending = target.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **data)
    pending.replace(target)


def k1_helper():
    path = K1 / "d_lock/05_validity.py"
    spec = importlib.util.spec_from_file_location("old_validity", path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


def k1_models(engine):
    receipt = json.loads((HERE / "acceptance.json").read_text())["k1_checkpoints"]
    models = []
    for seed in CFG["seeds"]:
        path = K1 / f"seed_{seed}.pt"
        assert receipt[str(seed)] == digest(path)
        base = torch.load(path, map_location="cpu", weights_only=False)
        model = engine.ContextHead(384).eval()
        model.load_state_dict(base["state_dict"])
        models.append((model, base["mean"], base["std"]))
    return models


def k1_predictions(engine, models, x, valid):
    ids = engine.k1(len(x))
    ids = np.where(valid[ids], ids, np.arange(len(x))[:, None])
    with torch.inference_mode():
        return np.stack([head.out(engine.hidden(head, mu, sd, x[ids])).argmax(1).numpy()
                         for head, mu, sd in models])


def load_seq(seed):
    path = WORK / "trained" / f"seed_{seed}_best.pt"
    value = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model().eval().requires_grad_(False)
    model.load_state_dict(value["model"])
    return model


@torch.inference_mode()
def seq_forward(model, spectra, valid, check=False, updated_head=None):
    ix, owner = window_positions(valid)
    hidden = np.zeros((len(valid), model.clf.in_features), dtype=np.float32)
    logits = np.zeros((len(valid), model.clf.out_features), dtype=np.float32)
    tolerance = dict(atol=CFG["calibration"]["logit_atol"], rtol=CFG["calibration"]["logit_rtol"])
    for start in range(0, len(ix), CFG["microbatch"]):
        section = slice(start, start + CFG["microbatch"])
        xx = torch.as_tensor(spectra[ix[section]], device="cuda", dtype=torch.float32)
        own = owner[section]
        keep = own >= 0
        h = model.encode(xx)
        logits_part = model.clf(h)
        if check:
            torch.testing.assert_close(logits_part, model(xx), **tolerance)
        if updated_head is not None:
            logits_part = updated_head(xx)
        hidden[own[keep]] = h.cpu().numpy()[keep]
        logits[own[keep]] = logits_part.cpu().numpy()[keep]
    assert np.isfinite(hidden).all() and np.isfinite(logits).all()
    return hidden, logits


def prepare_hmc_one(record):
    target = WORK / "hmc_inputs" / f"{record}.npz"
    if target.exists():
        return
    with np.load(HMC_FEATURE / f"{record}.npz") as old:
        volts, fs, valid, _ = hmc_signal(record, old)
    x = spectrogram(volts, fs, valid)
    yp = yasa_predict(volts, fs, valid)
    save_arrays(target, x=x, valid=valid, yasa=yp)
    print("HMC prepared", record, flush=True)


def hmc_prepare():
    (WORK / "hmc_inputs").mkdir(exist_ok=True)
    records = (K1 / "d_lock/dev50_records.txt").read_text().split()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(prepare_hmc_one, records))


def full_metric(truth, predictions):
    keep = truth >= 0
    return scores(prefix(truth[keep], predictions[:, keep])[:, -1][None].reshape(
        1, len(predictions), 5, 5))[0]


def prefix(truth, predictions):
    out = np.zeros((len(predictions), len(truth) + 1, 25), dtype=np.int32)
    codes = truth[None, :, None].astype(np.int32) * 5 + predictions[:, :, None]
    np.cumsum(codes == np.arange(25), axis=1, dtype=out.dtype, out=out[:, 1:])
    return out


def blocks_and_pairs(intervals, b, n):
    blocks = np.array([spans + [spans[-1]] * (3 - len(spans)) for spans in intervals])
    aa = np.repeat(np.arange(n), 40)
    cc = np.tile(np.arange(n, n + 40), n)
    return blocks, [aa, np.full_like(aa, b), cc, np.full_like(aa, n + 40)]


def joint_zero(truth, predictions, intervals, b, n, margin, old_mask=None):
    blocks, indices = blocks_and_pairs(intervals, b, n)
    cm = [matrices(np.broadcast_to(p[None], (len(intervals), *p.shape)),
                   blocks, indices, range(4), margin)[:, 0] for p in prefix(truth, predictions)]
    stats = scores(np.stack(cm, axis=1))[0]
    if old_mask is not None:
        for key in ("total", "empty", "retained_hist", "truth_support"):
            assert stats["mask"][key] == old_mask[key], key
    return stats["macro"]


def bootstrap(grids, strata=None):
    """Common participant draws, independent training-run draws by architecture."""
    draws = CFG["bootstrap"]["draws"]
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    strata = strata or [np.arange(len(next(iter(grids.values()))))]
    people = [group[rng.integers(len(group), size=(draws, len(group), 1))] for group in strata]
    point, samples = {}, {}
    for model, grid in grids.items():
        n_seed = grid.shape[1]
        seeds = rng.integers(n_seed, size=(draws, 1, n_seed))
        parts = [grid[p, seeds].mean((1, 2)) for p in people]
        fractions = np.asarray([len(g) for g in strata]) / sum(map(len, strata))
        point[model] = np.average([grid[g].mean((0, 1)) for g in strata], axis=0, weights=fractions)
        samples[model] = np.average(parts, axis=0, weights=fractions)
    return point, samples


def estimate(point, draws):
    return dict(estimate=np.asarray(point).tolist(), ci95=np.percentile(draws, [2.5, 97.5], axis=0).tolist())


def summarize_zero(array, models, spans):
    values = array
    grids = {"K1": values[:, :5], "SeqSleepNet": values[:, 5:10], "YASA": values[:, 10:]}
    point, draws = bootstrap(grids, spans)
    report = {name: {**estimate(point[name], draws[name]), "by_seed": grids[name].mean(0).tolist()}
              for name in models}
    report["SeqSleepNet-K1"] = estimate(point["SeqSleepNet"] - point["K1"],
                                        draws["SeqSleepNet"] - draws["K1"])
    return report


def hmc_gate():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = k1_helper()
    legacy = k1_models(engine)
    seq = [load_seq(s) for s in CFG["seeds"]]
    archive = [json.loads((HMC_OLD / f"shard_{r:02}_0.json").read_text())["rows"] for r in CFG["rosters"]]
    records = list(archive[0])
    assert len(records) == 50 and all(list(rows) == records for rows in archive)
    cache = WORK / "hmc_features"
    cache.mkdir(exist_ok=True)
    joint, full = [], []
    for record in records:
        with np.load(HMC_FEATURE / f"{record}.npz") as old, np.load(WORK / "hmc_inputs" / f"{record}.npz") as raw:
            x, valid, yp = raw["x"], raw["valid"], raw["yasa"]
            lo, hi = old["window"]
            y = old["labels"][lo:hi]
            # HMC used its archived contiguous K1 input even outside the lights window.
            k1 = k1_predictions(engine, legacy, old["raw"], np.ones_like(valid))
        h, predictions = [], []
        target = cache / f"{record}.npz"
        if target.exists():
            with np.load(target) as existing:
                pred = existing["predictions"]
        else:
            for model in seq:
                embeddings, logits = seq_forward(model, x, valid, check=False)
                h.append(embeddings)
                predictions.append(logits.argmax(1))
            pred = np.concatenate([k1, predictions, yp[None]])
            save_arrays(target, features=np.stack(h), predictions=pred)
        assert np.array_equal(k1, pred[:5]) and np.array_equal(yp, pred[-1])
        predictions = pred[:, lo:hi]
        joint.append(np.mean([joint_zero(y, predictions, row["intervals"], row["b"], row["n"], 30,
                                         row["joint_30"]["mask"])
                              for row in (d[record] for d in archive)], axis=0))
        full.append(full_metric(y, predictions)["macro"])
        print("HMC scored", record, flush=True)
    names = ("K1", "SeqSleepNet", "YASA")
    report = dict(participants=50, common_delta15=summarize_zero(np.array(joint), names, None),
                  full_valid_window=summarize_zero(np.array(full), names, None))
    lower = report["common_delta15"]["SeqSleepNet-K1"]["ci95"][0]
    report["start_four_arm"] = bool(lower > CFG["bootstrap"]["gate_lower_pp"])
    report["seqsleepnet_checkpoints"] = [
        dict(seed=s, sha256=digest(WORK / "trained" / f"seed_{s}_best.pt"),
             epoch=int(torch.load(WORK / "trained" / f"seed_{s}_best.pt", map_location="cpu", weights_only=True)["epoch"]))
        for s in CFG["seeds"]]
    save_arrays(WORK / "hmc_zero_participants.npz", joint=joint, full=full, records=records)
    write(WORK / "hmc_zero.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "gate"])
    if cli.parse_args().action == "prepare":
        hmc_prepare()
    else:
        hmc_gate()
