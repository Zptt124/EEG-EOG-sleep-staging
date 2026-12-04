"""Reuse the historical placements and replay to calibrate only the SeqSleepNet head."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from copy import deepcopy
import json
import shutil
import subprocess
import time

import h5py
import numpy as np
import pandas as pd
import torch

from external import dod_signal, yasa_predict
from inputs import (CFG, DOD, HERE, HMC_FEATURE, HMC_OLD, K1, REPLAY, WORK, digest,
                    spectrogram, write)
from zero import (blocks_and_pairs, bootstrap, estimate, full_metric, joint_zero, k1_helper,
                  k1_models, k1_predictions, load_seq, matrices, prefix, save_arrays,
                  scores, seq_forward, summarize_zero)

CAL = CFG["calibration"]
ROSTERS = CFG["rosters"]
SHORT_LONG = ("SN086", "SN140")


def historical(cohort, roster, seed=0):
    loc = HMC_OLD if cohort == "hmc" else DOD
    return json.loads((loc / f"shard_{roster:02}_{seed}.json").read_text())["rows"]


def placements(cohort):
    if cohort == "hmc":
        return {r: {rec: [row["intervals"][:row["n"] + 41], row["b"], row["n"]]
                    for rec, row in historical(cohort, r).items()} for r in ROSTERS}
    locked = json.loads((DOD / "selected_before_labels.json").read_text())
    return {r: {rec: placed for rec, placed in locked[str(r)].items() if placed is not None}
            for r in ROSTERS}


def dod_frozen():
    """Require a calibration lock present on the branch's verified remote head."""
    path = HERE / "calibration_freeze.json"
    lock = json.loads(path.read_text())
    assert lock["configuration"] == CAL
    assert lock["script_sha256"] == digest(HERE / "calibrate.py")
    assert lock["selected_sha256"] == digest(DOD / "selected_before_labels.json")
    assert lock["hmc_summary_sha256"] == digest(WORK / "hmc_calibration.json")
    ref = "exp/seqsleepnet-yasa-20261204"
    git = "git.exe" if shutil.which("git.exe") else "git"
    local = subprocess.check_output([git, "log", "-1", "--format=%H", "--", path.name],
                                    cwd=HERE, text=True).strip()
    remote = subprocess.check_output([git, "ls-remote", "origin", f"refs/heads/{ref}"],
                                     cwd=HERE, text=True).split()[0]
    subprocess.run([git, "merge-base", "--is-ancestor", local, remote], cwd=HERE, check=True)
    return digest(path)


def source_features(seed, replay, model):
    target = WORK / f"replay_seed_{seed}.npz"
    picked = replay[replay.roster.isin(ROSTERS) & (replay.step < CAL["steps"])]
    metadata = load_seq_receipts(seed)
    if target.exists():
        with np.load(target) as saved:
            assert saved["checkpoint"].item() == metadata
            return {r: saved[str(r)] for r in ROSTERS}
    matrix = np.zeros((len(picked), 129), dtype=np.float32)
    picked = picked.reset_index(drop=True)
    for rec, rows in picked.groupby("record_id", sort=False):
        with np.load(WORK / "source" / f"{rec}.npz") as cached:
            epoch = rows.epoch_index.to_numpy() - cached["lo"]
            assert (epoch >= 0).all() and (epoch < len(cached["y"])).all()
            np.testing.assert_array_equal(rows.stage.to_numpy(), cached["y"][epoch])
            h, _ = seq_forward(model, cached["x"], cached["valid"])
        matrix[rows.index, :-1] = h[epoch]
        matrix[rows.index, -1] = 1
    output = {}
    for r in ROSTERS:
        rows = picked[picked.roster == r].sort_values(["step", "slot"])
        assert len(rows) == CAL["steps"] * 80
        output[r] = matrix[rows.index].reshape(CAL["steps"], -1, 129)
    save_arrays(target, checkpoint=metadata, **{str(k): v for k, v in output.items()})
    return output


def load_seq_receipts(seed):
    hmc = json.loads((WORK / "hmc_zero.json").read_text())
    assert hmc["start_four_arm"] is True
    value = hmc["seqsleepnet_checkpoints"][seed]["sha256"]
    assert value == digest(WORK / "trained" / f"seed_{seed}_best.pt")
    return value


def hmc_row(rec, seed):
    with np.load(HMC_FEATURE / f"{rec}.npz") as record:
        lo, hi = record["window"]
        y = record["labels"][lo:hi].astype(np.int64)
    with np.load(WORK / "hmc_features" / f"{rec}.npz") as cached:
        hidden = cached["features"][seed, lo:hi]
    return y, hidden, int(lo)


def dod_prepare_one(path):
    rec = path.stem
    target = WORK / "dod_inputs" / f"{rec}.npz"
    if target.exists():
        return
    volts, sampling, valid, _ = dod_signal(path)
    with np.load(DOD / f"{rec}.npz") as old:
        np.testing.assert_array_equal(old["valid"], valid)
    with h5py.File(path) as h5:
        truth = h5["hypnogram"][:]
    diff = len(valid) - len(truth)
    assert diff >= 0 and diff % 2 == 0 and np.isin(truth, np.arange(-1, 5)).all()
    y = np.where(valid, np.pad(truth, diff // 2, constant_values=-1), -1).astype(np.int64)
    x = spectrogram(volts, sampling, valid)
    predictions = yasa_predict(volts, sampling, valid)
    save_arrays(target, x=x, y=y, valid=valid, yasa=predictions)
    print("DOD prepared", rec, flush=True)


def dod_prepare(records):
    (WORK / "dod_inputs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(dod_prepare_one, (DOD / "local_h5" / f"{r}.h5" for r in records)))


def dod_row(rec, seed, model, engine, legacy):
    target = WORK / f"dod_cache_{seed}" / f"{rec}.npz"
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        with np.load(target) as cached:
            return cached["y"], cached["h"], cached["zero"]
    with np.load(WORK / "dod_inputs" / f"{rec}.npz") as cached, np.load(DOD / f"{rec}.npz") as old:
        h, logits = seq_forward(model, cached["x"], cached["valid"])
        k1 = k1_predictions(engine, [legacy[seed]], old["x"], cached["valid"])[0]
        y = cached["y"]
        zero = np.stack((k1, logits.argmax(1), cached["yasa"]))
    save_arrays(target, y=y, h=h, zero=zero)
    return y, h, zero


def evaluate(y, predicted, scheme, old, check=False):
    intervals, b, n = scheme
    blocks, pairs = blocks_and_pairs(intervals, b, n)
    prep = prefix(y, predicted)
    result = {}
    for margin, historical_key in ((0, "joint_0"), (30, "joint_30")):
        cm = matrices(prep, blocks, pairs, range(4), margin)
        stats = scores(cm)[0]
        for field in ("total", "empty", "retained_hist", "truth_support"):
            assert stats["mask"][field] == old[historical_key][field]
        # JSON null preserves an absent class without inventing an F1 value.
        class_f1 = np.asarray(stats["class_f1"], dtype=float)
        stats["class_f1"] = np.where(np.isfinite(class_f1), class_f1, None).tolist()
        result[historical_key] = stats
        if check:
            for pos in (0, len(pairs[0]) // 2):
                ids = [int(arm[pos]) for arm in pairs]
                keep = y >= 0
                for idx in ids:
                    for lo, end in intervals[idx]:
                        keep[max(0, lo - margin):end + margin] = False
                direct = np.stack([np.bincount(y[keep] * 5 + predicted[idx, keep],
                                              minlength=25).reshape(5, 5) for idx in ids])
                np.testing.assert_array_equal(cm[pos], direct)
    return result


def score_keys(old, cohort):
    return {key: old[key if cohort == "hmc" else key.split("_")[-1]]["mask"]
            for key in ("joint_0", "joint_30")}


def apply_head(initial, fit, data, replay_h, replay_y):
    features, labels, lengths = [], [], []
    for y, h, scheme in data:
        ix = np.asarray([np.concatenate([np.arange(lo, hi) for lo, hi in spans]) for spans in scheme[0]])
        assert ix.shape[1] == 60
        features.append(h[ix])
        labels.append(y[ix])
        lengths.append(len(ix))
    yy = torch.as_tensor(np.concatenate(labels), device="cuda")
    hh = torch.as_tensor(np.concatenate(features), device="cuda")
    w = fit(initial, hh, yy, yy >= 0, replay_h, replay_y, CAL["lr"], CAL["replay_weight"],
            CAL["l2sp"], CAL["label_smoothing"], [CAL["steps"]])[CAL["steps"]]
    none = (yy < 0).all(1)
    w[none] = initial
    diff = torch.linalg.vector_norm((w - initial).flatten(1), dim=1)
    assert torch.isfinite(w).all()
    return w.split(lengths), diff[~none].cpu().numpy()


@torch.inference_mode()
def verify_direct(rec, y, h, lo, model, weights, predicts, scheme):
    tolerance = dict(atol=CAL["logit_atol"], rtol=CAL["logit_rtol"])
    with np.load(WORK / "hmc_inputs" / f"{rec}.npz") as raw:
        spectra, valid = raw["x"], raw["valid"]
    direct_h, _ = seq_forward(model, spectra, valid, check=True)
    np.testing.assert_array_equal(direct_h[lo:lo + len(y)], h[:, :-1])
    updated_model = deepcopy(model)
    for idx in [scheme[1], scheme[2] + 40]:
        updated_model.clf.weight.copy_(weights[idx, :, :-1])
        updated_model.clf.bias.copy_(weights[idx, :, -1])
        _, updated = seq_forward(model, spectra, valid, updated_head=updated_model)
        expected = torch.as_tensor(h, device="cuda") @ weights[idx].T
        actual = torch.as_tensor(updated[lo:lo + len(y)], device="cuda")
        torch.testing.assert_close(actual, expected, **tolerance)
        np.testing.assert_array_equal(actual.argmax(1).cpu().numpy(), predicts[idx])


def run(cohort, pilot):
    assert json.loads((WORK / "hmc_zero.json").read_text())["start_four_arm"]
    receipt = dod_frozen() if cohort == "dod" else digest(HERE / "config.json")
    assert not pilot or cohort == "hmc"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = k1_helper()
    fit, _ = engine.load_engine(str(K1 / "d_lock/04_calibrate.py"))
    replay = pd.read_csv(REPLAY)
    assert digest(REPLAY) == json.loads((HERE / "acceptance.json").read_text())["replay_sha256"]
    schemes = placements(cohort)
    records = list(schemes[ROSTERS[0]]) if not pilot else list(SHORT_LONG)
    assert all(set(schemes[r]) == set(schemes[ROSTERS[0]]) for r in ROSTERS)
    legacy = k1_models(engine) if cohort == "dod" else None
    if cohort == "dod":
        assert Counter(r.split("_")[0] for r in records) == {"dodo": 55, "dodh": 25}
        dod_prepare(records)
    target = WORK / f"{cohort}_four_arm"
    target.mkdir(exist_ok=True)
    for seed in CFG["seeds"][:1] if pilot else CFG["seeds"]:
        model = load_seq(seed)
        initial = torch.cat((model.clf.weight.detach(), model.clf.bias.detach()[:, None]), dim=1)
        assert initial.numel() == 645
        t = time.monotonic()
        replay_h = source_features(seed, replay, model)
        replay_seconds = time.monotonic() - t
        data = {}
        zero = {}
        for rec in records:
            if cohort == "hmc":
                y, h, lo = hmc_row(rec, seed)
            else:
                y, h, zero[rec] = dod_row(rec, seed, model, engine, legacy)
                lo = 0
            data[rec] = y, np.column_stack((h, np.ones(len(h), dtype=np.float32))), lo
        for roster in ROSTERS[:1] if pilot else ROSTERS:
            path = target / ("pilot.json" if pilot else f"shard_{roster:02}_{seed}.json")
            if path.exists() and not pilot:
                old = json.loads(path.read_text())
                assert old["freeze"] == receipt and list(old["rows"]) == records
                continue
            archived = historical(cohort, roster, seed)
            rp = replay[(replay.roster == roster) & (replay.step < CAL["steps"])].sort_values(["step", "slot"])
            rh = torch.as_tensor(replay_h[roster], device="cuda")
            ry = torch.as_tensor(rp.stage.to_numpy(), device="cuda").reshape(CAL["steps"], -1)
            rows, predictions, changes = {}, {}, []
            timings = dict(replay=replay_seconds, fit=0., score=0., write=0.)
            for i in range(0, len(records), 5):
                batch = records[i:i + 5]
                t = time.monotonic()
                weights, diffs = apply_head(initial, fit, [(data[r][0], data[r][1], schemes[roster][r])
                                                          for r in batch], rh, ry)
                torch.cuda.synchronize()
                timings["fit"] += time.monotonic() - t
                changes.extend(diffs.tolist())
                t = time.monotonic()
                for rec, w in zip(batch, weights, strict=True):
                    y, h, lo = data[rec]
                    scheme = schemes[roster][rec]
                    logits = torch.einsum("nd,bkd->bnk", torch.as_tensor(h, device="cuda"), w)
                    pred = logits.argmax(-1).cpu().numpy().astype(np.int8)
                    predictions[rec] = pred
                    result = evaluate(y, pred, scheme, score_keys(archived[rec], cohort), check=pilot)
                    result["eligible"] = int((y >= 0).sum())
                    if pilot:
                        verify_direct(rec, y, h, lo, model, w, pred, scheme)
                    if cohort == "dod":
                        for z, key in ((0, "joint_0"), (30, "joint_30")):
                            result[key]["zero"] = joint_zero(y, zero[rec], *scheme, z,
                                                             score_keys(archived[rec], cohort)[key])
                            np.testing.assert_allclose(result[key]["zero"][0],
                                                       archived[rec][str(z)]["macro"][-1], atol=1e-7)
                        result["whole_zero"] = full_metric(y, zero[rec])["macro"]
                    rows[rec] = result
                timings["score"] += time.monotonic() - t
            t = time.monotonic()
            if changes:
                assert np.median(changes) >= 1e-4, "Head barely updates. HMC parameter selection is required."
            save_arrays(path.with_suffix(".npz"), **predictions)
            timings["write"] = time.monotonic() - t
            write(path, dict(freeze=receipt, rows=rows, timing=timings, head_parameters=645,
                             median_weight_change=float(np.median(changes))))
            print(cohort, roster, seed, timings, flush=True)


def contrasts(x):
    a, b, c, d = np.moveaxis(x, -1, 0)
    return np.stack((a, b, c, d, ((c-a)+(d-b))/2, ((b-a)+(d-c))/2, d-b, d-c, d-a,
                     (d-c)-(b-a)), axis=-1)


EFFECTS = ("A", "B", "C", "D", "layout", "selection", "D-B", "D-C", "D-A", "interaction")


def aggregate(cohort):
    target = WORK / f"{cohort}_four_arm"
    paired = WORK / f"{cohort}_calibration_participants.npz"
    locked = [[json.loads((target / f"shard_{r:02}_{s}.json").read_text())["rows"] for s in CFG["seeds"]]
              for r in ROSTERS]
    archived = [[historical(cohort, r, s) for s in CFG["seeds"]] for r in ROSTERS]
    records = list(locked[0][0])
    axes = dict(all=np.arange(len(records)))
    if cohort == "dod":
        axes.update(dodo=np.flatnonzero([r.startswith("dodo_") for r in records]),
                    dodh=np.flatnonzero([r.startswith("dodh_") for r in records]))
    out = {"effects_order": EFFECTS, "classes": CFG["class_order"], "groups": {}}
    pairs = {}
    for scope, ids in axes.items():
        summary = {"participants": len(ids)}
        for analysis, key, metric in (("delta15", "joint_30", "macro"),
                                      ("delta0", "joint_0", "macro"),
                                      ("delta15_present", "joint_30", "present")):
            old_key = key if cohort == "hmc" else key.split("_")[-1]
            old = np.mean([[[q[n][old_key][metric][:4] for q in rr] for n in records] for rr in archived], axis=0)[ids]
            new = np.mean([[[q[n][key][metric] for q in rr] for n in records] for rr in locked], axis=0)[ids]
            grids = {"K1": contrasts(old), "SeqSleepNet": contrasts(new)}
            point, samples = bootstrap(grids, [axes["dodo"], axes["dodh"]] if cohort == "dod" and scope == "all" else None)
            effects = {m: estimate(point[m], samples[m]) for m in point}
            effects["SeqSleepNet-K1"] = estimate(point["SeqSleepNet"] - point["K1"],
                                                 samples["SeqSleepNet"] - samples["K1"])
            pairs[f"{scope}_{analysis}_pp"] = grids["SeqSleepNet"].mean(1) - grids["K1"].mean(1)
            mask_rows = [rr[0][records[j]] for j in ids for rr in locked]
            numerator = sum(sum(i * v for i, v in enumerate(row[key]["mask"]["retained_hist"]))
                            for row in mask_rows)
            denominator = sum(row["eligible"] * row[key]["mask"]["total"] for row in mask_rows)
            summary[analysis] = dict(effects=effects, retained=numerator/denominator,
                                     below_zero_paired=(pairs[f"{scope}_{analysis}_pp"] < 0).sum(0).tolist())
        if cohort == "dod":
            def zeros(field):
                q = np.mean([[[field(shard[n]) for shard in rr] for n in records] for rr in locked], axis=0)[ids]
                return np.concatenate([q[..., 0], q[..., 1], q[:, :1, 2]], axis=1)
            names = ("K1", "SeqSleepNet", "YASA")
            strata = [axes["dodo"], axes["dodh"]] if scope == "all" else None
            summary["zero_delta15"] = summarize_zero(zeros(lambda r: r["joint_30"]["zero"]), names, strata)
            summary["zero_full"] = summarize_zero(zeros(lambda r: r["whole_zero"]), names, strata)
        for model, shards, key in (("K1", archived, "joint_30" if cohort == "hmc" else "30"),
                                    ("SeqSleepNet", locked, "joint_30")):
            a = np.asarray([[[q[records[j]][key]["class_f1"][:4] for q in rr]
                             for j in ids] for rr in shards], dtype=float)
            class_scores = np.nanmean(np.nanmean(a, axis=0), axis=(0, 1))
            summary[f"{model}_class_f1"] = np.where(np.isfinite(class_scores), class_scores, None).tolist()
        out["groups"][scope] = summary
    save_arrays(paired, records=records, **pairs)
    write(WORK / f"{cohort}_calibration.json", out)


def freeze_hmc():
    pilot = json.loads((WORK / "hmc_four_arm/pilot.json").read_text())
    assert set(pilot["rows"]) == set(SHORT_LONG) and pilot["head_parameters"] == 645
    hmc = WORK / "hmc_calibration.json"
    results = json.loads(hmc.read_text())
    assert results["groups"]["all"]["participants"] == 50
    shards = [WORK / "hmc_four_arm" / f"shard_{r:02}_{s}.json" for r in ROSTERS for s in CFG["seeds"]]
    movements = [json.loads(p.read_text())["median_weight_change"] for p in shards]
    assert min(movements) >= 1e-4
    write(WORK / "calibration_freeze.json", dict(configuration=CAL,
          decision="Original K1 calibration parameters retained after the HMC-only checks",
          hmc_participants=50, hmc_shards=len(shards), head_parameters=645,
          minimum_shard_median_weight_change=min(movements), pilot_timing=pilot["timing"],
          hmc_summary_sha256=digest(hmc), script_sha256=digest(HERE / "calibrate.py"),
          selected_sha256=digest(DOD / "selected_before_labels.json"),
          config_sha256=digest(HERE / "config.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=["hmc", "dod"])
    cli.add_argument("action", choices=["pilot", "run", "aggregate", "freeze"])
    opts = cli.parse_args()
    if opts.action == "freeze":
        assert opts.cohort == "hmc"
        freeze_hmc()
    elif opts.action == "aggregate":
        aggregate(opts.cohort)
    else:
        run(opts.cohort, opts.action == "pilot")
