"""Offline HMC paired replay with fixed entropy and coverage objectives."""
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / "yasa_selection_20261208"
sys.path.insert(0, str(OLD))
import replay as base

ARMS = (*base.ARMS, "v1", "v2")
LENGTH = 20
COUNT = 3
CAP = 12


def select(starts, entropy, mass):
    chosen = []
    cumulative = np.zeros(5)
    for step in range(COUNT):
        available = np.ones(len(starts), dtype=bool)
        for prior in chosen:
            available &= abs(starts - prior) >= LENGTH
        gain = entropy + np.minimum(CAP, cumulative + mass).sum(1) - np.minimum(CAP, cumulative).sum()
        for i in np.argsort(-gain, kind="stable"):
            if not available[i]:
                continue
            end = -1
            remaining = 0
            for start in starts[available & (abs(starts - starts[i]) >= LENGTH)]:
                if start >= end:
                    remaining += 1
                    end = start + LENGTH
            if remaining >= COUNT - step - 1:
                chosen.append(starts[i])
                cumulative += mass[i]
                break
        else:
            raise RuntimeError("No feasible block")
    return np.sort(chosen), cumulative


def historical_arms(row):
    return [np.asarray(row["offset_starts"][arm]) for arm in base.ARMS]


def run(path, old):
    with np.load(path) as data:
        p, y, valid = data["p"], data["y"], data["valid"]
    logp = np.log(p.clip(1e-12, 1))
    frozen = p.argmax(1)
    entropy = -(p * logp).sum(1) / np.log(5)
    starts = np.flatnonzero(np.convolve(valid.astype(int), np.ones(LENGTH, dtype=int), "valid") == LENGTH)

    def window_sum(x):
        prefix = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, axis=0)])
        return prefix[starts + LENGTH] - prefix[starts]

    risk = window_sum(entropy)
    v1, v1_mass = select(starts, risk, window_sum(p))
    v2, v2_mass = select(starts, risk, window_sum(p**2))
    random, b, c = historical_arms(old)
    full = valid & (y >= 0)
    present = np.bincount(y[full], minlength=5) > 0
    masks = {}
    predictions = {}
    metrics = {}

    def record(key, val):
        metrics.setdefault(key, []).append(float(val))

    def mask(s, margin=0):
        return base.block_mask(len(y), s, margin)

    for random_draw in random:
        placements = dict(zip(ARMS, (random_draw, b, c, v1, v2), strict=True))
        for arm, s in placements.items():
            key = tuple(s)
            if key not in predictions:
                m = mask(s)
                assert m.sum() == 60 and valid[m].all()
                masks[key] = m
                predictions[key] = base.fit(logp, y, m, p)
            m = masks[key]
            reviewed = m & full
            fitted = predictions[key]
            record(arm + "/direct", base.scores(y, np.where(reviewed, y, frozen), full)[0])
            record(arm + "/delivery", base.scores(y, np.where(reviewed, y, fitted), full)[0])
            record(arm + "/errors_corrected", np.sum(reviewed & (y != frozen)))
            counts = np.bincount(y[reviewed], minlength=5)
            for stage in np.flatnonzero(present):
                record(arm + f"/missed_stage_{stage}", counts[stage] == 0)
            record(arm + "/missing_present", np.any(present & (counts == 0)))
        for key, arms in (("all", ARMS), ("v2_a", ("v2", ARMS[0])), ("v2_b", ("v2", ARMS[1])),
                          ("historical", base.ARMS)):
            for margin in (0, 30):
                keep = full & ~np.logical_or.reduce([mask(placements[a], margin) for a in arms])
                record(f"{key}/{margin}/retention", keep.sum() / full.sum())
                if not keep.any():
                    continue
                frozen_score = base.scores(y, frozen, keep)[0]
                for arm in arms:
                    score = base.scores(y, predictions[tuple(placements[arm])], keep)[0]
                    record(f"{key}/{margin}/{arm}", score)
                    record(f"{key}/{margin}/{arm}/harm", score < frozen_score - 1)
    means = {key: float(np.mean(val)) for key, val in metrics.items()}
    for arm in base.ARMS:
        for current, historical in (("direct", "deferral"), ("delivery", "hybrid")):
            np.testing.assert_allclose(means[f"{arm}/{current}"], old["metrics"][f"{arm}/{historical}"], atol=1e-9)
        for margin in (0, 30):
            np.testing.assert_allclose(means[f"historical/{margin}/{arm}"],
                                       old["metrics"][f"{arm}/block_{margin}"], atol=1e-9)
    means.update({"v1/b_overlap": float(np.mean(mask(b)[mask(v1)])),
                  "v2/b_overlap": float(np.mean(mask(b)[mask(v2)])),
                  "v2/capped_classes": int(np.sum(v2_mass >= CAP - 1e-10))})
    return {"record": path.stem, "cohort": "hmc", "metrics": means, "draw_counts": {k: len(v) for k, v in metrics.items()},
            "placements": {a: s.tolist() for a, s in zip(ARMS, (random, b, c, v1, v2), strict=True)},
            "v1_mass": v1_mass.tolist(), "v2_mass": v2_mass.tolist()}


def summarize(rows):
    keys = {}
    for arm in (*base.ARMS, "v1"):
        for metric in ("direct", "delivery", "errors_corrected", "missing_present"):
            keys[f"v2_minus_{arm}/{metric}"] = (f"v2/{metric}", f"{arm}/{metric}")
        for margin in (0, 30):
            for suffix in ("", "/harm"):
                keys[f"v2_minus_{arm}/all/{margin}{suffix}"] = (f"all/{margin}/v2{suffix}", f"all/{margin}/{arm}{suffix}")
    for row in rows:
        for key, (first, second) in keys.items():
            m = row["metrics"]
            if first in m and second in m:
                m[key] = m[first] - m[second]
    summary = {key: base.bootstrap(rows, key) for key in sorted(set().union(*(r["metrics"] for r in rows)))}
    caps = [r["metrics"]["v2/capped_classes"] for r in rows]
    summary["cap_histogram"] = np.bincount(caps, minlength=6).tolist()
    return summary


if __name__ == "__main__":
    np.testing.assert_allclose(np.minimum(1, np.full(5, .2) * 60 / CAP).mean(), 1)
    np.testing.assert_allclose(np.minimum(1, np.full(5, .2)**2 * 60 / CAP).mean(), .2)
    archived = json.loads((OLD / "hmc_participant.json").read_text(encoding="utf8"))
    if isinstance(archived, dict):
        archived = archived["participants"]
    lookup = {r["record"]: r for r in archived}
    paths = sorted((OLD / "inputs/hmc").glob("*.npz"))
    assert len(paths) == 50 and len(lookup) == 50
    smoke = [p for p in paths if p.stem in ("SN086", "SN140")]
    assert len(smoke) == 2
    rows = []
    start = monotonic()
    for i, path in enumerate(smoke + [p for p in paths if p not in smoke], 1):
        rows.append(run(path, lookup[path.stem]))
        elapsed = monotonic() - start
        base.write(OUT / "participants.json", rows)
        print(f"{i}/50 {path.stem} elapsed={elapsed:.1f}s eta={elapsed / i * (50-i):.1f}s", flush=True)
        if i == 2:
            print("Smoke passed; full replay starting", flush=True)
    base.write(OUT / "summary.json", summarize(rows))
