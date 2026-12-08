"""Replay predeclared cross-fitted YASA probability recalibration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "yasa_selection_20261208"
sys.path.insert(0, str(PREVIOUS))
from replay import bootstrap, fit as previous_fit, scores, write

REGULARIZATION = (0.125, 0.01)
COHORTS = (("hmc", 50), ("dod", 80), ("isruc", 41))
EVALUATIONS = ("interleaved", "interleaved_gap15", "first_to_second", "second_to_first")


def fit(logp, y, select, regularization, scaling):
    x = logp[select]
    n = len(x)
    if n == 0:
        return np.zeros(5), np.ones(5)
    target = np.eye(5)[y[select]]

    def objective(params):
        bias = params[:5]
        scale = 1 + params[5:] if scaling else 1
        logits = x * scale + bias
        residual = softmax(logits, axis=1) - target
        grad = residual.mean(0)
        if scaling:
            grad = np.r_[grad, (residual * x).mean(0)]
        nll = np.mean(logsumexp(logits, axis=1) - (target * logits).sum(1))
        return nll + regularization * params.dot(params), grad + 2 * regularization * params

    dimensions = 10 if scaling else 5
    bounds = [(None, None)] * 5 + [(-.5, 1.)] * 5 if scaling else None
    result = minimize(objective, np.zeros(dimensions), method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"ftol": 1e-12, "gtol": 1e-8})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x[:5], 1 + result.x[5:] if scaling else np.ones(5)


def evaluate(path, cohort):
    with np.load(path) as entry:
        p, y, valid = entry["p"], entry["y"], entry["valid"]
    assert p.shape == (len(y), 5) and y.shape == valid.shape
    assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-10)
    assert np.isin(y, np.arange(-1, 5)).all()
    logp = np.log(np.clip(p, 1e-12, 1))
    usable = valid & (y >= 0)
    assert usable.any()
    epoch = np.arange(len(y))
    interleave = (epoch // 120) % 2 == 0
    half = epoch < len(y) // 2
    values = {}
    diagnostics = {}
    baselines = p.argmax(1)
    for split, first in (("interleaved", interleave), ("temporal", half)):
        folds = (first, ~first)
        held_out = (usable & ~first, usable & first)
        train = tuple(mask & usable for mask in folds)
        for j, selected in enumerate(train):
            assert not (selected & held_out[j]).any()
            assert np.array_equal(selected | held_out[j], usable)
        diagnostics[split] = [
            {"train_epochs": int(t.sum()), "score_epochs": int(h.sum()),
             "train_class_counts": np.bincount(y[t], minlength=5).tolist()}
            for t, h in zip(train, held_out, strict=True)]
        if split == "interleaved":
            gap = tuple(h & ~maximum_filter1d(f, size=61, mode="constant", cval=False)
                        for f, h in zip(folds, held_out, strict=True))
            evaluations = {"interleaved": usable, "interleaved_gap15": gap[0] | gap[1]}
        else:
            evaluations = {"first_to_second": held_out[0], "second_to_first": held_out[1]}

        for name, mask in evaluations.items():
            values[f"{name}/retained"] = float(mask.sum() / usable.sum())
            diagnostics[name + "_scored"] = int(mask.sum())
            if mask.any():
                values[f"{name}/zero"] = scores(y, baselines, mask)[0]
        for penalty in REGULARIZATION:
            predictions = {}
            for model, scaling in (("C0", False), ("C1", True)):
                result = [fit(logp, y, select, penalty, scaling) for select in train]
                bias, scale = zip(*result, strict=True)
                prediction = np.where(first, (logp * scale[1] + bias[1]).argmax(1),
                                      (logp * scale[0] + bias[0]).argmax(1))
                predictions[model] = prediction
                diagnostics[f"{split}/{penalty}/{model}"] = [
                    {"bias_l2": float(np.linalg.norm(b)), "scale_change_l2": float(np.linalg.norm(s - 1)),
                     "scale_at_bound": int(np.isclose(s, .5).sum() + np.isclose(s, 2.).sum())}
                    for b, s in result
                ]
            for name, mask in evaluations.items():
                if not mask.any():
                    continue
                zero, reference, _ = scores(y, baselines, mask)
                prefix = f"{name}/{penalty}"
                for model, prediction in predictions.items():
                    score, stage, _ = scores(y, prediction, mask)
                    values[f"{prefix}/{model}"] = score
                    values[f"{prefix}/{model}-zero"] = score - zero
                    values[f"{prefix}/{model}/harm"] = float(score < zero - 1)
                    for k, change in enumerate(stage - reference):
                        values[f"{prefix}/{model}/stage_{k}"] = change
                values[f"{prefix}/C1-C0"] = values[f"{prefix}/C1"] - values[f"{prefix}/C0"]

    group = path.stem.split("_")[0] if cohort == "dod" else cohort
    return {"record": path.stem, "cohort": group, "metrics": values, "diagnostics": diagnostics,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def selftest():
    rng = np.random.default_rng(20261208)
    logp = np.log(rng.dirichlet(np.ones(5), size=500))
    y = rng.integers(0, 5, len(logp))
    train = np.arange(len(y)) % 2 == 0
    b, s = fit(logp, y, train, .125, False)
    np.testing.assert_array_equal((logp * s + b).argmax(1),
                                  previous_fit(logp, y, train, np.exp(logp)))
    b, s = fit(logp, y, train, .01, True)
    assert np.isfinite(b).all() and np.all((s >= .5) & (s <= 2))
    fold = np.zeros(240, dtype=bool)
    fold[120:] = True
    separated = fold & ~maximum_filter1d(~fold, size=61, mode="constant", cval=False)
    np.testing.assert_array_equal(np.flatnonzero(separated), np.arange(150, 240))
    print("Self-check passed including C0 parity and exact gap", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    selftest()
    if args.selftest:
        return
    rows = []
    started = monotonic()
    done = 0
    total = sum(n for _, n in COHORTS)
    print(f"Started {total} nights", flush=True)
    for cohort, expected in COHORTS:
        paths = sorted((PREVIOUS / "inputs" / cohort).glob("*.npz"))
        assert len(paths) == expected
        for path in paths:
            rows.append(evaluate(path, cohort))
            done += 1
            if done in (3, 10) or done % 20 == 0 or done == total:
                elapsed = monotonic() - started
                print(f"{done}/{total} nights | {elapsed:.1f}s elapsed | ETA {elapsed * (total - done) / done:.0f}s + reporting", flush=True)

    pools = {
        "HMC-50": [r for r in rows if r["cohort"] == "hmc"],
        "DOD-80": [r for r in rows if r["cohort"] in ("dodh", "dodo")],
        "DOD-O": [r for r in rows if r["cohort"] == "dodo"],
        "DOD-H": [r for r in rows if r["cohort"] == "dodh"],
        "ISRUC-41": [r for r in rows if r["cohort"] == "isruc"]
    }
    write(OUT / "participants.json", rows)
    result = {}
    for pool, subset in pools.items():
        keys = set().union(*(row["metrics"] for row in subset))
        result[pool] = {key: bootstrap(subset, key) for key in keys}
    write(OUT / "summary.json", result)
    print(f"Completed {total} nights including paired bootstrap in {monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
