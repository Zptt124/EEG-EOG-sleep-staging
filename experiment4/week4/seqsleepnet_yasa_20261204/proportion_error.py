"""Per-stage proportion errors on the shared four-arm common masks (supplementary analysis).

Builds on mask_kappa.py: same frozen placements, pairs, isolation margins and prediction
caches.  For every pair, stage and model it computes, inside the common mask,

    proportion absolute error  100 * |P_s - T_s| / N
    signed proportion error    100 * (P_s - T_s) / N
    per-stage F1               200 * correct_s / max(T_s + P_s, 1)

with N the retained valid-truth epochs and T_s / P_s the retained true / predicted counts
of stage s.  The main contrast is covered triples minus random single block (arm D minus
arm A), computed per pair first and aggregated afterwards.  A negative MAE difference
means the proportion error fell; a positive F1 difference means the per-stage F1 rose.

Stage rules follow the original scorer: a stage absent from the truth still enters the
MAE (predicting it is an error); the per-stage F1 table uses the truth-support rule of
the four-arm table; empty masks are missing and counted.  YASA is a fixed model: scored
on the same masks and subject hierarchy, never treated as independent per training seed.

Usage (after aligning EEG_PROJECT / EEG_SEQ_RUN and the caches with C):

    python proportion_error.py hmc pilot
    python proportion_error.py hmc run [--worker i --workers k]
    python proportion_error.py hmc report
    python proportion_error.py dod run [--worker i --workers k]
    python proportion_error.py dod report
"""
import argparse
import json
import time

import numpy as np

from calibrate import CFG, DOD, HMC_FEATURE, HMC_OLD, ROSTERS, SHORT_LONG, WORK, placements
from inputs import write
from zero import blocks_and_pairs, bootstrap, estimate, prefix
from mask_kappa import count_prefix, evaluate, excluded, masked_cm

OUT = WORK / "proportion_error_20261206"
STAGES = CFG["class_order"]
ARMS = ["A", "B", "C", "D"]
MODELS = ("K1", "SeqSleepNet", "YASA")


def to_list(values):
    """Convert an array to a list with NaN mapped to None (JSON safe)."""
    return [None if np.isnan(v) else float(v) for v in np.asarray(values, dtype=float)]


def stage_metrics(p, rows, lo, hi):
    """Retained confusion matrices for pair `rows` and their per-stage marginals.

    `p` is a code prefix of shape (M, N+1, 25) with code = true*5 + predicted;
    only valid-truth epochs produce codes in [0, 25)."""
    ix = rows[:, None]
    kept = p[rows, -1] - (p[ix, hi] - p[ix, lo]).sum(1)
    cm = kept.reshape(-1, 5, 5)
    truth = cm.sum(-1)
    predicted = cm.sum(-2)
    correct = np.diagonal(cm, axis1=-2, axis2=-1)
    return cm, truth, predicted, correct


def proportion(truth, predicted, correct):
    """Per-pair per-stage proportion errors and F1; empty masks are NaN (missing)."""
    n = truth.sum(1, keepdims=True)
    keep = n[:, 0] > 0
    mae = np.full(truth.shape, np.nan)
    signed = np.full(truth.shape, np.nan)
    f1 = np.full(truth.shape, np.nan)
    mae[keep] = 100 * np.abs(predicted[keep] - truth[keep]) / n[keep]
    signed[keep] = 100 * (predicted[keep] - truth[keep]) / n[keep]
    f1[keep] = 200 * correct[keep] / np.maximum(truth[keep] + predicted[keep], 1)
    return mae, signed, f1


def arm_blocks(prefix25, arm_rows, lo, hi, truth, direct=None):
    """Per-arm per-pair stage metrics from the prediction code prefix."""
    cm, t, p, c = stage_metrics(prefix25, arm_rows, lo, hi)
    np.testing.assert_array_equal(t, truth)
    mae, signed, f1 = proportion(truth, p, c)
    finite = np.isfinite(mae)
    assert finite.sum() == 0 or (np.nanmin(mae) >= -1e-9 and np.nanmax(mae) <= 100 + 1e-9)
    assert np.array_equal(t.sum(1), truth.sum(1))
    present = truth > 0
    support = present.sum(0)
    f1_support = np.where(support > 0, np.nansum(np.where(present, f1, 0), 0) / support, np.nan)
    if direct is not None:
        cm_ref, t_ref, p_ref, c_ref = direct
        np.testing.assert_array_equal(cm, cm_ref)
        np.testing.assert_array_equal(t_ref, truth)
    return mae, signed, f1, f1_support, support


def night(y, zero, old_pred, new_pred, scheme, audit, pilot):
    """Per-night rows: pair-averaged proportion metrics per arm and D minus A.

    `zero` is (3, N): rows are K1, SeqSleepNet and YASA zero-shot predictions.
    `old_pred` / `new_pred` are (len(intervals), N) four-arm predictions."""
    intervals, b, n = scheme
    blocks, indices = blocks_and_pairs(intervals, b, n)
    valid = y >= 0
    assert valid.sum() > 0, "night has no valid epochs"
    p_truth = count_prefix((y[:, None] == np.arange(5)) & valid[:, None])
    zero_prefix = prefix(y, zero)
    old_prefix, seq_prefix = prefix(y, old_pred), prefix(y, new_pred)
    result = {"full_composition": (p_truth[-1] / valid.sum()).tolist(),
              "full_truth_epochs": int(valid.sum())}
    for delta in (0, 15):
        lo, hi = excluded(blocks, indices, len(y), delta * 2)
        assert (lo >= 0).all() and (lo <= len(y)).all() and (hi >= lo).all() \
            and (hi <= len(y)).all(), "excluded spans out of bounds - check the placements"
        truth = p_truth[-1] - (p_truth[hi] - p_truth[lo]).sum(1)
        retained = truth.sum(1)
        expected = audit[f"joint_{delta * 2}"]["mask"]
        np.testing.assert_array_equal(truth.sum(0), expected["truth_support"])
        np.testing.assert_array_equal(np.bincount(retained), expected["retained_hist"])
        # Original scorer cross-check on the same masks.  The {cohort}_four_arm
        # audit "macro" is the calibrated SeqSleepNet macro (as in mask_kappa.py),
        # so compare the SeqSleepNet cms.  equal_nan only tolerates the
        # pathological all-pairs-empty night, which the real scorer would also
        # record as undefined.
        seq_cms = np.stack([masked_cm(seq_prefix, arm, lo, hi) for arm in indices], axis=1)
        np.testing.assert_allclose(evaluate(seq_cms)[0][1],
                                   audit[f"joint_{delta * 2}"]["macro"],
                                   atol=1e-8, equal_nan=True)
        if pilot:
            for i in (0, len(lo) // 2, len(lo) - 1):
                keep = valid.copy()
                for arm in indices:
                    for left, right in intervals[arm[i]]:
                        keep[max(0, left - delta * 2):right + delta * 2] = False
                assert retained[i] == keep.sum()
                np.testing.assert_array_equal(truth[i], np.bincount(y[keep], minlength=5))
                for preds, rows, base in ((old_pred, [arm[i] for arm in indices], old_prefix),
                                          (new_pred, [arm[i] for arm in indices], seq_prefix),
                                          (zero, range(3), zero_prefix)):
                    single = lo[i:i + 1], hi[i:i + 1]
                    for j, row in enumerate(rows):
                        direct = np.bincount(y[keep] * 5 + preds[row, keep],
                                             minlength=25).reshape(5, 5)
                        np.testing.assert_array_equal(masked_cm(base, np.array([row]), *single)[0],
                                                      direct)
        entry = {"retained": float(retained.mean() / valid.sum()),
                 "empty": int((retained == 0).sum())}
        pair_arrays = {}
        for model, p in (("K1", old_prefix), ("SeqSleepNet", seq_prefix)):
            arms = {}
            pair_arrays[model] = {}
            for arm_name, arm_rows in zip(ARMS, indices):
                mae, signed, f1, f1_support, support = arm_blocks(p, arm_rows, lo, hi, truth)
                arms[arm_name] = dict(mae=to_list(np.nanmean(mae, 0)),
                                      signed=to_list(np.nanmean(signed, 0)),
                                      f1=to_list(f1_support),
                                      present_pairs=support.tolist())
                pair_arrays[model][arm_name] = (mae, signed, f1)
            entry[model] = dict(arms=arms, d_minus_a=dict(
                mae=to_list(np.nanmean(pair_arrays[model]["D"][0] - pair_arrays[model]["A"][0], 0)),
                signed=to_list(np.nanmean(pair_arrays[model]["D"][1] - pair_arrays[model]["A"][1], 0)),
                f1=to_list(np.nanmean(pair_arrays[model]["D"][2] - pair_arrays[model]["A"][2], 0))))
        # YASA is a fixed model: one prediction row, scored on every arm mask.
        # Its D-A is exactly zero by construction (same predictions on the same
        # per-pair common mask), so only the per-arm absolute values are kept.
        yasa_rows = np.full(len(lo), 2)
        arms = {}
        for arm_name, arm_rows in zip(ARMS, indices):
            mae, signed, f1, f1_support, support = arm_blocks(zero_prefix, yasa_rows, lo, hi, truth)
            arms[arm_name] = dict(mae=to_list(np.nanmean(mae, 0)),
                                  signed=to_list(np.nanmean(signed, 0)),
                                  f1=to_list(f1_support),
                                  present_pairs=support.tolist())
        entry["YASA"] = dict(arms=arms)
        result[str(delta)] = entry
    return result


def run(cohort, pilot, worker, workers):
    assert not pilot or cohort == "hmc", "pilot is HMC-only (SN086, SN140)"
    scheme = placements(cohort)
    old = HMC_OLD if cohort == "hmc" else DOD
    cached = WORK / f"{cohort}_four_arm"
    names = list(scheme[ROSTERS[0]])
    if cohort == "dod":
        from collections import Counter
        assert Counter(r.split("_")[0] for r in names) == {"dodo": 55, "dodh": 25}, \
            "DOD records must be 55 dodo + 25 dodh"
    baseline = {}
    for name in names:
        if cohort == "hmc":
            with np.load(HMC_FEATURE / f"{name}.npz") as record, \
                    np.load(WORK / "hmc_features" / f"{name}.npz") as cache:
                lo, hi = record["window"]
                y = record["labels"][lo:hi].astype(int)
                pred = cache["predictions"][:, lo:hi]
                baseline[name] = y, np.stack((pred[:5], pred[5:10],
                                              np.repeat(pred[10:], 5, axis=0)), axis=1)
        else:
            items, ys = [], []
            for seed in CFG["seeds"]:
                with np.load(WORK / f"dod_cache_{seed}" / f"{name}.npz") as cache:
                    ys.append(cache["y"].astype(int))
                    items.append(cache["zero"])
            for k in range(1, len(items)):
                assert np.array_equal(items[k][2], items[0][2]), \
                    f"YASA differs across K1 seed caches: {name} seed {k}"
            baseline[name] = ys[0], np.stack(items)
    for roster_index, roster in enumerate(ROSTERS[:1] if pilot else ROSTERS):
        for seed in (CFG["seeds"][:1] if pilot else CFG["seeds"]):
            if (roster_index * len(CFG["seeds"]) + seed) % workers != worker:
                continue
            stem = f"shard_{roster:02}_{seed}"
            path = OUT / (f"{cohort}_pilot.json" if pilot else f"{cohort}_{stem}.json")
            if path.exists():
                continue
            tick = time.monotonic()
            audit = json.loads((cached / (stem + ".json")).read_text())["rows"]
            selected = list(SHORT_LONG) if pilot else names
            assert set(selected) <= set(names)
            rows = {}
            with np.load(old / (stem + ".npz")) as kp, np.load(cached / (stem + ".npz")) as sp:
                assert set(selected) <= set(kp.files) & set(sp.files) & set(audit)
                for name in selected:
                    y, zero = baseline[name]
                    shape = scheme[roster][name]
                    rows[name] = night(y, zero[seed], kp[name][:len(shape[0])], sp[name],
                                       shape, audit[name], pilot)
            write(path, rows)
            print(f"{path.name}: {len(rows)} nights, {time.monotonic() - tick:.1f}s", flush=True)


def report(cohort):
    shards = [[json.loads((OUT / f"{cohort}_shard_{r:02}_{s}.json").read_text())
               for s in CFG["seeds"]] for r in ROSTERS]
    records = list(shards[0][0])
    assert len(records) == (50 if cohort == "hmc" else 80)
    assert all(list(x) == records for rr in shards for x in rr)
    groups = {"all": np.arange(len(records))}
    if cohort == "dod":
        for k in ("dodo", "dodh"):
            groups[k] = np.flatnonzero([r.startswith(k + "_") for r in records])
    output = {"stages": STAGES, "arms": ARMS, "models": list(MODELS),
              "rosters_used": len(ROSTERS), "seeds_used": len(CFG["seeds"]),
              "shards_read": len(ROSTERS) * len(CFG["seeds"]),
              "groups": {}}
    for group, ids in groups.items():
        n = len(ids)
        base_strata = [groups["dodo"], groups["dodh"]] \
            if cohort == "dod" and group == "all" else None

        def rows_of(get):
            return np.array([[[get(s[records[i]]) for s in rr] for i in ids] for rr in shards],
                            dtype=float)

        def grid(get):
            return np.nanmean(rows_of(get), axis=0)   # (subject, seed, stage)

        def totals(get):
            # full-hierarchy total, keeping the stage axis
            return rows_of(get).sum(axis=(0, 1, 2))

        section = dict(participants=n)
        for delta in ("0", "15"):
            retained = grid(lambda r: r[delta]["retained"])
            dropped = {}
            retained, _ = _drop_missing(retained, ids, dropped, "retained")
            entry = dict(retained=float(retained.mean()),
                         empty_pairs=int(totals(lambda r: r[delta]["empty"])))
            for model in MODELS:
                single = model == "YASA"  # fixed model: resample subjects only
                arm_estimates, f1_points, support_totals = {}, {}, {}
                for arm in ARMS:
                    mae = grid(lambda r, m=model, a=arm: r[delta][m]["arms"][a]["mae"])
                    signed = grid(lambda r, m=model, a=arm: r[delta][m]["arms"][a]["signed"])
                    f1 = grid(lambda r, m=model, a=arm: r[delta][m]["arms"][a]["f1"])
                    mae, ids_mae = _drop_missing(mae, ids, dropped, f"{model} {arm} mae")
                    signed, ids_signed = _drop_missing(signed, ids, dropped,
                                                       f"{model} {arm} signed")
                    if single:
                        mae, signed = mae[:, :1], signed[:, :1]
                    arm_estimates[arm] = dict(
                        mae=estimate(*_point_draws(mae, _strata(base_strata, ids_mae))),
                        signed=estimate(*_point_draws(signed, _strata(base_strata, ids_signed))))
                    f1_points[arm] = _f1_point(f1)
                    support_totals[arm] = [int(v) for v in totals(
                        lambda r, m=model, a=arm: r[delta][m]["arms"][a]["present_pairs"])]
                entry[model] = dict(arms={arm: arm_estimates[arm] for arm in ARMS},
                                    f1_support={arm: f1_points[arm] for arm in ARMS},
                                    present_pairs={arm: support_totals[arm] for arm in ARMS})
                if model != "YASA":
                    da = {metric: grid(lambda r, m=model, k=metric:
                                       r[delta][m]["d_minus_a"][k])
                          for metric in ("mae", "signed", "f1")}
                    da_ids = ids
                    for metric in ("mae", "signed", "f1"):
                        da[metric], kept = _drop_missing(da[metric], ids, dropped,
                                                         f"{model} d_minus_a {metric}")
                        if metric == "mae":
                            da_ids = kept
                        else:
                            # missingness is seed/roster-invariant: same subjects
                            assert np.array_equal(kept, da_ids)
                        ok = (np.abs(da[metric]) <= 100 + 1e-6) | np.isnan(da[metric])
                        assert ok.all(), f"d_minus_a out of bounds for {cohort} {group} {model}"
                    entry[model]["d_minus_a"] = {
                        metric: estimate(*_point_draws(da[metric], _strata(base_strata, da_ids)))
                        for metric in ("mae", "signed", "f1")}
            entry["dropped_subjects"] = dropped
            section[delta] = entry
        output["groups"][group] = section
    write(OUT / f"{cohort}_summary.json", output)


def _drop_missing(values, ids, dropped, name):
    """Drop subjects whose values are NaN for every seed; record the count.

    A night whose common mask is empty for every pair is recorded as missing and
    counted, never hard-failing the cohort."""
    bad = np.isnan(values).any(axis=tuple(range(1, values.ndim)))
    if bad.any():
        assert not bad.all(), f"all subjects missing for {name}"
        dropped[name] = int(bad.sum())
        return values[~bad], ids[~bad]
    return values, ids


def _strata(strata, kept_ids):
    """Re-index bootstrap strata into the possibly reduced subject space."""
    if strata is None:
        return None
    return [np.flatnonzero(np.isin(kept_ids, group)) for group in strata]


def _point_draws(grid, strata):
    """Bootstrap point and draws for a single unnamed grid (subjects x seeds x stages)."""
    point, draws = bootstrap({"value": grid}, strata)
    return point["value"], draws["value"]


def _f1_point(values):
    """Truth-support F1 point (appendix table).

    `values` is the roster-averaged grid (subjects, seeds, stages) of night-level
    truth-support F1 means; collapse subjects first, then seeds."""
    values = np.asarray(values, dtype=float)
    by_subject = np.nanmean(values, axis=0)
    by_seed = np.nanmean(by_subject, axis=0)
    return to_list(by_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("hmc", "dod"))
    parser.add_argument("stage", choices=("pilot", "run", "report"))
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers or (args.stage != "run" and args.workers != 1):
        parser.error("worker index must be in range; sharding is only supported for run")
    OUT.mkdir(exist_ok=True)
    if args.stage == "report":
        report(args.cohort)
    else:
        run(args.cohort, args.stage == "pilot", args.worker, args.workers)
