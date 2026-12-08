"""Paired block-selection and same-night calibration replay."""
import argparse
import itertools
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

OUT = Path(__file__).resolve().parent
ARMS = ("random_spread", "global_entropy", "spread_entropy")
LENGTH = 20
DRAWS = 40


def best_blocks(starts, values, length, count):
    next_index = np.searchsorted(starts, starts + length)
    n = len(starts)
    best = np.full((count + 1, n + 1), -np.inf)
    best[0] = 0
    choose = np.zeros((count + 1, n), dtype=bool)
    for k in range(1, count + 1):
        for i in range(n - 1, -1, -1):
            yes = values[i] + best[k - 1, next_index[i]]
            choose[k, i] = np.isfinite(yes) and yes >= best[k, i + 1] - 1e-12
            best[k, i] = yes if choose[k, i] else best[k, i + 1]
    assert np.isfinite(best[count, 0])
    out, i, k = [], 0, count
    while k:
        if choose[k, i]:
            out.append(starts[i])
            i = next_index[i]
            k -= 1
        else:
            i += 1
    return np.array(out)


def fit(logp, y, selected, teacher, soft=False):
    labeled = selected & (y >= 0)
    if not labeled.any():
        return logp.argmax(1)
    x = logp[labeled]
    labels = np.eye(5)[y[labeled]]
    keep = (teacher.max(1) >= .85) & ~selected
    u, q = logp[keep], teacher[keep]

    def loss(bias, scores, target):
        logits = scores + bias
        return (np.mean(logsumexp(logits, axis=1) - (target * logits).sum(1)),
                np.mean(softmax(logits, axis=1) - target, axis=0))

    def objective(bias):
        value, grad = loss(bias, x, labels)
        if soft and len(u):
            penalty, direction = loss(bias, u, q)
            value += .5 * penalty
            grad += .5 * direction
        return value + .125 * bias.dot(bias), grad + .25 * bias

    result = minimize(objective, np.zeros(5), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-12, "gtol": 1e-8})
    assert result.success and np.isfinite(result.x).all(), result.message
    return (logp + result.x).argmax(1)


def scores(y, prediction, keep):
    counts = np.bincount(5 * y[keep] + prediction[keep], minlength=25).reshape(5, 5)
    actual, called = counts.sum(1), counts.sum(0)
    denominator = actual + called
    f1 = np.divide(2. * counts.diagonal(), denominator, where=denominator > 0,
                   out=np.zeros(5))
    return 100 * f1.mean(), 100 * f1, 100 * np.abs(actual - called) / keep.sum()


def block_mask(n, starts, margin=0):
    keep = np.zeros(n, dtype=bool)
    for start in starts:
        keep[max(0, start - margin):min(n, start + LENGTH + margin)] = True
    return keep


def summarize_draw(p, logp, y, valid, starts, fits):
    base = p.argmax(1)
    full = valid & (y >= 0)
    transition = np.zeros(len(y), dtype=bool)
    change = full[1:] & full[:-1] & (y[1:] != y[:-1])
    transition[1:] = change
    transition[:-1] |= change
    union = np.unique(np.concatenate(starts))
    block = {margin: full & ~block_mask(len(y), union, margin) for margin in (0, 30)}
    data = {"zero_full": scores(y, base, full)[0]}
    for margin, mask in block.items():
        data[f"retained_{margin}"] = mask.sum() / full.sum()
        if mask.any():
            data[f"zero_block_{margin}"] = scores(y, base, mask)[0]

    for name, placement, (calibrated, soft) in zip(ARMS, starts, fits, strict=True):
        chosen = block_mask(len(y), placement)
        manual = full & chosen
        counts = np.bincount(y[manual], minlength=5)
        data[f"{name}/start_span_minutes"] = float((placement.max() - placement.min()) / 2)
        data[f"{name}/missing_any"] = float((counts == 0).any())
        data[f"{name}/transitions"] = transition[manual].mean() if manual.any() else np.nan
        for stage in range(5):
            data[f"{name}/coverage_{stage}"] = float(counts[stage])
        for label, prediction in (("deferral", base), ("hybrid", calibrated), ("hybrid_soft", soft)):
            delivery = np.where(manual, y, prediction)
            metric, per_stage, share_error = scores(y, delivery, full)
            data[f"{name}/{label}"] = metric
            for stage in range(5):
                data[f"{name}/{label}/f1_{stage}"] = per_stage[stage]
                data[f"{name}/{label}/share_mae_{stage}"] = share_error[stage]
        for margin, mask in block.items():
            if not mask.any():
                continue
            regular, stage_regular, _ = scores(y, calibrated, mask)
            protected, stage_soft, _ = scores(y, soft, mask)
            zero = data[f"zero_block_{margin}"]
            k = f"{name}/block_{margin}"
            data[k], data[k + "_soft"] = regular, protected
            data[k + "_harm"] = float(regular < zero - 1)
            data[k + "_soft_harm"] = float(protected < zero - 1)
            data[k + "_soft_delta"] = protected - regular
            data[k + "_harm_delta"] = data[k + "_soft_harm"] - data[k + "_harm"]
            for stage in range(5):
                data[f"{k}/f1_{stage}"] = stage_regular[stage]
                data[f"{k}_soft/f1_{stage}"] = stage_soft[stage]
            if (counts == 0).any():
                data[k + "_missing_delta"] = protected - regular
                for stage in np.flatnonzero(counts == 0):
                    if (y[mask] == stage).any():
                        data[f"{k}/missing_f1_delta_{stage}"] = stage_soft[stage] - stage_regular[stage]
    for metric in ("deferral", "hybrid", "block_0", "block_30"):
        a, b, c = (data.get(f"{name}/{metric}", np.nan) for name in ARMS)
        data[f"contrast/{metric}/B-A"] = b - a
        data[f"contrast/{metric}/C-A"] = c - a
        data[f"contrast/{metric}/C-B"] = c - b
    data["contrast/workflow/random_hybrid-global_deferral"] = (
        data[f"{ARMS[0]}/hybrid"] - data[f"{ARMS[1]}/deferral"])
    return data


def replay(path, cohort, draws):
    with np.load(path) as record:
        p, y, valid = record["p"], record["y"], record["valid"]
    assert p.shape == (len(y), 5) and y.shape == valid.shape
    assert np.isin(y, np.arange(-1, 5)).all()
    assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1)
    logp = np.log(np.clip(p, 1e-12, 1))
    entropy = -(p * logp).sum(1)
    prefix = np.r_[0, np.cumsum(entropy)]
    start = np.flatnonzero(np.convolve(valid.astype(int), np.ones(LENGTH, dtype=int), "valid") == LENGTH)
    value = (prefix[start + LENGTH] - prefix[start]) / LENGTH
    parts = np.array([0, len(y) // 3, 2 * len(y) // 3, len(y)])
    strata = [(start >= lo) & (start + LENGTH <= hi) for lo, hi in zip(parts[:-1], parts[1:])]
    assert all(s.any() for s in strata), f"{path.stem}: missing candidate block in a time third"
    fixed = [best_blocks(start, value, LENGTH, 3),
             np.array([start[s][np.argmax(value[s])] for s in strata])]
    rng = np.random.default_rng(int.from_bytes(path.stem.encode(), "little") + 20261208)
    fit_cache = {}
    teacher = np.where(valid[:, None], p, .2)

    def adapt(placement):
        key = tuple(placement.tolist())
        if key not in fit_cache:
            selected = block_mask(len(y), placement)
            assert selected.sum() == 60 and valid[selected].all()
            fit_cache[key] = tuple(fit(logp, y, selected, teacher, mode) for mode in (False, True))
        return fit_cache[key]

    records = []
    random_starts = []
    for _ in range(draws):
        selected = np.array([rng.choice(start[s]) for s in strata])
        random_starts.append(selected.tolist())
        arms = [selected, *fixed]
        records.append(summarize_draw(p, logp, y, valid, arms, [adapt(s) for s in arms]))
    values = {}
    totals = {}
    for key in set().union(*(d.keys() for d in records)):
        good = [d[key] for d in records if np.isfinite(d.get(key, np.nan))]
        if good:
            values[key] = float(np.mean(good))
            totals[key] = len(good)
    return {"record": path.stem, "cohort": path.stem.split("_")[0] if cohort == "dod" else cohort,
            "metrics": values, "eligible_draws": totals, "offset_starts": {
                ARMS[0]: random_starts, ARMS[1]: fixed[0].tolist(), ARMS[2]: fixed[1].tolist()}}


def bootstrap(rows, key):
    groups = {}
    for row in rows:
        if key in row["metrics"]:
            groups.setdefault(row["cohort"], []).append(row["metrics"][key])
    if not groups:
        return None
    rng = np.random.default_rng(20261208)
    sim = np.zeros(10000)
    total = point = 0
    for values in groups.values():
        values = np.asarray(values)
        n = len(values)
        sim += values[rng.integers(n, size=(len(sim), n))].sum(1)
        point += values.sum()
        total += n
    return {"estimate": point / total, "ci95": np.quantile(sim / total, [.025, .975]).tolist(),
            "participants": total}


def write(path, content):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    pending.replace(path)


def selftest():
    starts = np.arange(13)
    values = np.random.default_rng(2).uniform(size=len(starts))
    selected = best_blocks(starts, values, 3, 3)
    possible = [values[list(c)].sum() for c in itertools.combinations(starts, 3)
                if min(np.diff(c)) >= 3]
    assert np.isclose(values[selected].sum(), max(possible))
    rng = np.random.default_rng(11)
    y = rng.integers(0, 5, 240)
    p = rng.dirichlet(np.ones(5), size=len(y))
    logp = np.log(p)
    starts = [np.array([0, 80, 160])] * 3
    chosen = block_mask(len(y), starts[0])
    fit_pair = tuple(fit(logp, y, chosen, p, mode) for mode in (False, True))
    metrics = summarize_draw(p, logp, y, y >= 0, starts, [fit_pair] * 3)
    assert metrics["contrast/hybrid/B-A"] == 0
    assert metrics["retained_0"] == .75
    observed = np.where(chosen, y, p.argmax(1))
    assert np.array_equal(observed[chosen], y[chosen])
    print("selftest passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["selftest", "hmc", "dod", "isruc"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "selftest":
        selftest()
        return
    cohort = args.mode
    paths = sorted((OUT / "inputs" / cohort).glob("*.npz"))
    expected = {"hmc": 50, "dod": 80, "isruc": 41}[cohort]
    assert len(paths) == expected or args.smoke and len(paths) >= 2, (cohort, len(paths), expected)
    if args.smoke:
        paths = [paths[0], paths[-1]]
    rows = []
    started = monotonic()
    for i, path in enumerate(paths, 1):
        rows.append(replay(path, cohort, 3 if args.smoke else DRAWS))
        seconds = (monotonic() - started) / i
        print(f"{cohort} replay {i}/{len(paths)} {path.stem}, ETA {seconds * (len(paths)-i):.0f}s", flush=True)
    suffix = "smoke" if args.smoke else cohort
    write(OUT / f"{suffix}_participant.json", rows)
    pools = {"all": rows}
    if cohort == "dod":
        pools.update({name: [row for row in rows if row["cohort"] == name] for name in ("dodo", "dodh")})
    result = {}
    for name, subset in pools.items():
        keys = set().union(*(row["metrics"] for row in subset))
        ranked = sorted(subset, key=lambda row: (-row["metrics"]["zero_full"], row["record"]))
        upper = ranked[:int(np.ceil(len(ranked) / 4))]
        result[name] = {key: bootstrap(subset, key) for key in keys}
        result[name]["high_baseline"] = {key: bootstrap(upper, key) for key in keys
                                         if key.endswith(("_harm", "_soft_delta"))}
    write(OUT / f"{suffix}_summary.json", result)


if __name__ == "__main__":
    main()
