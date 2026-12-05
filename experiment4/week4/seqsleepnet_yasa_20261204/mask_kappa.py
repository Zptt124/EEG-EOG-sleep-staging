"""Re-score archived HMC and DOD predictions and describe the common masks."""
import argparse
import json
import time

import numpy as np

from calibrate import CFG, DOD, HERE, HMC_FEATURE, HMC_OLD, ROSTERS, WORK, placements
from inputs import write
from zero import blocks_and_pairs, bootstrap, estimate, prefix

OUT = WORK / "mask_kappa_20261205"
FIELDS = ["W", "N1", "N2", "N3", "REM", "early", "middle", "late"]


def excluded(blocks, indices, n, margin):
    spans = np.concatenate([blocks[a] for a in indices], axis=1)
    order = spans[..., 0].argsort(axis=1)
    lo = np.maximum(0, np.take_along_axis(spans[..., 0], order, axis=1) - margin)
    hi = np.minimum(n, np.take_along_axis(spans[..., 1], order, axis=1) + margin)
    end = np.maximum.accumulate(hi, axis=1)
    lo[:, 1:] = np.maximum(lo[:, 1:], end[:, :-1])
    return lo, np.maximum(lo, hi)


def count_prefix(values):
    return np.vstack((np.zeros((1, values.shape[1]), int), np.cumsum(values, axis=0)))


def evaluate(cm):
    actual, predicted = cm.sum(-1).astype(float), cm.sum(-2).astype(float)
    diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
    total = actual.sum(-1)
    agree = diagonal.sum(-1) * total
    chance = (actual * predicted).sum(-1)
    denominator = total**2 - chance
    kappa = np.divide(agree - chance, denominator, out=np.full_like(total, np.nan), where=denominator != 0)
    macro = (200 * diagonal / np.maximum(actual + predicted, 1)).mean(-1)
    macro[total == 0] = np.nan
    return [np.nanmean(kappa, axis=0).tolist(), np.nanmean(macro, axis=0).tolist()], int(((total > 0) & (denominator == 0)).sum())


def masked_cm(p, rows, lo, hi):
    ix = rows[:, None]
    return (p[rows, -1] - (p[ix, hi] - p[ix, lo]).sum(1)).reshape(-1, 5, 5)


def night(y, zero, old_pred, new_pred, scheme, audit, pilot):
    intervals, b, n = scheme
    blocks, indices = blocks_and_pairs(intervals, b, n)
    valid = y >= 0
    phases = np.digitize(np.arange(len(y)), [len(y)//3, 2*len(y)//3])
    target = np.column_stack((y[:, None] == np.arange(5), (phases[:, None] == np.arange(3)) & valid[:, None]))
    p_truth = count_prefix(target)
    zero_prefix = prefix(y, zero)
    old_prefix, seq_prefix = prefix(y, old_pred), prefix(y, new_pred)
    result = {"full_composition": (p_truth[-1] / valid.sum()).tolist(),
              "full_zero": evaluate(zero_prefix[:, -1].reshape(1, 3, 5, 5))[0]}
    for delta in (0, 15):
        lo, hi = excluded(blocks, indices, len(y), delta * 2)
        counts = p_truth[-1] - (p_truth[hi] - p_truth[lo]).sum(1)
        retained = counts[:, :5].sum(1)
        expected = audit[f"joint_{delta * 2}"]["mask"]
        np.testing.assert_array_equal(counts[:, :5].sum(0), expected["truth_support"])
        np.testing.assert_array_equal(np.bincount(retained), expected["retained_hist"])
        use = retained > 0
        all_cms = []
        for p in (old_prefix, seq_prefix):
            all_cms.append(np.stack([masked_cm(p, arm, lo, hi) for arm in indices], axis=1))
        zero_cms = np.stack([masked_cm(zero_prefix, np.full(len(lo), i), lo, hi)
                             for i in range(3)], axis=1)
        if pilot:
            for i in (0, len(lo)//2, len(lo)-1):
                keep = valid.copy()
                for a in indices:
                    for l, h in intervals[a[i]]:
                        keep[max(0, l-delta*2):h+delta*2] = False
                for cm, preds, rows in zip([*all_cms, zero_cms],
                                           (old_pred, new_pred, zero),
                                           ([a[i] for a in indices], [a[i] for a in indices], range(3))):
                    direct = [np.bincount(y[keep]*5+preds[j, keep], minlength=25).reshape(5, 5) for j in rows]
                    np.testing.assert_array_equal(cm[i], direct)
        evaluations = [evaluate(cm) for cm in [*all_cms, zero_cms]]
        np.testing.assert_allclose(evaluations[1][0][1], audit[f"joint_{delta*2}"]["macro"], atol=1e-8)
        result[str(delta)] = dict(composition=(counts[use] / retained[use, None]).mean(0).tolist(),
                                  retained=float(retained.mean() / valid.sum()),
                                  values=[v for v, _ in evaluations], degenerate=[d for _, d in evaluations])
    return result


def run(cohort, pilot, worker, workers):
    scheme = placements(cohort)
    old = HMC_OLD if cohort == "hmc" else DOD
    cached = WORK / f"{cohort}_four_arm"
    names = list(scheme[ROSTERS[0]])
    baseline = {}
    for name in names:
        if cohort == "hmc":
            with np.load(HMC_FEATURE / f"{name}.npz") as record, np.load(WORK / "hmc_features" / f"{name}.npz") as cache:
                lo, hi = record["window"]
                y = record["labels"][lo:hi].astype(int)
                pred = cache["predictions"][:, lo:hi]
                baseline[name] = y, np.stack((pred[:5], pred[5:10], np.repeat(pred[10:], 5, axis=0)), axis=1)
        else:
            items = []
            for seed in CFG["seeds"]:
                with np.load(WORK / f"dod_cache_{seed}" / f"{name}.npz") as cache:
                    y = cache["y"].astype(int)
                    items.append(cache["zero"])
            baseline[name] = y, np.stack(items)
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
            selected = names[:2] if pilot else names
            rows = {}
            with np.load(old / (stem + ".npz")) as kp, np.load(cached / (stem + ".npz")) as sp:
                assert set(selected) <= set(kp.files) & set(sp.files) & set(audit)
                for name in selected:
                    y, zero = baseline[name]
                    shape = scheme[roster][name]
                    rows[name] = night(y, zero[seed], kp[name][:len(shape[0])], sp[name], shape, audit[name], pilot)
            write(path, rows)
            print(f"{path.name}: {len(rows)} nights, {time.monotonic()-tick:.1f}s", flush=True)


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
    output = {}
    for group, ids in groups.items():
        n = len(ids)
        strata = [groups["dodo"], groups["dodh"]] if cohort == "dod" and group == "all" else None

        def grid(get, average=True):
            rows = np.array([[[get(s[records[i]]) for s in rr] for i in ids] for rr in shards])
            return np.nanmean(rows, axis=0) if average else rows

        def estimates(grids):
            point, draws = bootstrap(grids, strata)
            return {k: estimate(point[k], draws[k]) for k in grids}

        def split_zero(values):
            return {"K1": values[..., 0], "SeqSleepNet": values[..., 1], "YASA": values[:, :1, 2]}

        section = dict(participants=n, full_composition=grid(lambda r: r["full_composition"]).mean((0, 1)).tolist(),
                       full_zero_kappa=estimates(split_zero(grid(lambda r: r["full_zero"][0]))),
                       full_zero_macro=estimates(split_zero(grid(lambda r: r["full_zero"][1]))))
        for delta in ("0", "15"):
            masks = lambda r: r[delta]
            entry = dict(composition=grid(lambda r: masks(r)["composition"]).mean((0, 1)).tolist(),
                         retained=float(grid(lambda r: masks(r)["retained"]).mean()),
                         degenerate_counts=grid(lambda r: masks(r)["degenerate"], False).sum((0, 1, 2)).tolist())
            for idx, name in enumerate(("kappa", "macro")):
                k = grid(lambda r: masks(r)["values"][0][idx])
                s = grid(lambda r: masks(r)["values"][1][idx])
                entry[name + "_calibrated"] = estimates({"K1": k, "SeqSleepNet": s})
                z = grid(lambda r: masks(r)["values"][2][idx])
                entry[name + "_zero"] = estimates(split_zero(z))
                paired = {}
                for label, arr, j in (("K1", k, 0), ("SeqSleepNet", s, 1)):
                    a, b, c, d = np.moveaxis(arr, -1, 0)
                    paired[label] = np.stack((((c-a)+(d-b))/2, ((b-a)+(d-c))/2, d-a, d-z[..., j]), -1)
                entry[name + "_effects"] = estimates(paired)
            section[delta] = entry
        output[group] = section
    write(OUT / f"{cohort}_summary.json", dict(composition_fields=FIELDS, arms=["A", "B", "C", "D"],
          effect_order=["layout", "selection", "D-A", "D-zero"], groups=output))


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
