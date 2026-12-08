"""Paired regularization replay using the exact archived 30-minute blocks."""
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "yasa_selection_20261208"
HALF = OUT.parent / "yasa_half_night_20261208"
sys.path[:0] = [str(HALF), str(PREVIOUS)]
from replay import ARMS, block_mask, bootstrap, scores, write
from run import fit

PENALTIES = (.125, .01)
COHORTS = (("hmc", 50), ("dod", 80), ("isruc", 41))


def evaluate(row, path):
    with np.load(path) as data:
        p, y, valid = data["p"], data["y"], data["valid"]
    p_log = np.log(np.clip(p, 1e-12, 1))
    full = valid & (y >= 0)
    base = p.argmax(1)
    indices = row["offset_starts"]
    fixed = [np.asarray(indices[a]) for a in ARMS[1:]]
    random = indices[ARMS[0]]
    assert len(random) == 40
    cache = {}

    def get(placement):
        key = tuple(placement.tolist())
        if key not in cache:
            selected = block_mask(len(y), placement)
            assert selected.sum() == 60 and valid[selected].all()
            manual = selected & full
            annotated = np.where(manual, y, base)
            comparison = scores(y, annotated, full)[0]
            predictions = []
            for penalty in PENALTIES:
                bias, _ = fit(p_log, y, manual, penalty, False)
                pred = (p_log + bias).argmax(1)
                predictions.append(pred)
            cache[key] = (manual, comparison, predictions)
        return cache[key]

    draws = []
    for placement in random:
        starts = [np.asarray(placement), *fixed]
        union = np.unique(np.concatenate(starts))
        common = {gap: full & ~block_mask(len(y), union, gap) for gap in (0, 30)}
        zero = {gap: scores(y, base, mask)[0] for gap, mask in common.items() if mask.any()}
        vals = {}
        for arm, start in zip(ARMS, starts, strict=True):
            manual, direct, pred = get(start)
            vals[f"{arm}/missing"] = float(np.unique(y[manual]).size < 5)
            vals[f"{arm}/deferral"] = direct
            for penalty, calls in zip(PENALTIES, pred, strict=True):
                hybrid = scores(y, np.where(manual, y, calls), full)[0]
                vals[f"{arm}/{penalty}/hybrid"] = hybrid
                vals[f"{arm}/{penalty}/hybrid-deferral"] = hybrid - direct
                for gap, reference in zero.items():
                    k = f"{arm}/{penalty}/block_{gap}"
                    score, stage, _ = scores(y, calls, common[gap])
                    vals[k] = score
                    vals[k+"/gain"] = score - reference
                    vals[k+"/harm"] = float(score < reference - 1)
                    for j, value in enumerate(stage):
                        vals[f"{k}/stage_{j}"] = value
            suffixes = ("hybrid", "block_0", "block_30", "block_0/harm", "block_30/harm")
            for suffix in suffixes:
                k1, k2 = (f"{arm}/{v}/{suffix}" for v in PENALTIES)
                if k1 in vals:
                    vals[f"{arm}/light-heavy/{suffix}"] = vals[k2] - vals[k1]
        draws.append(vals)
    out = {}
    for k in set().union(*(draw.keys() for draw in draws)):
        out[k] = float(np.mean([draw[k] for draw in draws if k in draw]))
    for arm in ARMS:
        for k in ("hybrid", "block_0", "block_30"):
            old = row["metrics"].get(f"{arm}/{k}")
            if old is not None:
                np.testing.assert_allclose(out[f"{arm}/0.125/{k}"], old, atol=1e-10, rtol=0)
        np.testing.assert_allclose(out[f"{arm}/deferral"], row["metrics"][f"{arm}/deferral"], atol=1e-10, rtol=0)
    return {"record": row["record"], "cohort": row["cohort"], "metrics": out}


def cell(v, scale=1):
    a, b = (q * scale for q in v["ci95"])
    return f"{v['estimate']*scale:+.2f} [{a:+.2f}, {b:+.2f}]"


def report(results):
    text = ["# 30 分钟标签下的正则强度配对对照", "",
            "C0 截距校准。两档使用完全相同的人工标签。差值为 Macro-F1 百分点，括号为配对 95% 区间。",
            "掉分率变化以概率百分点表示，负数代表轻正则的掉分率更低。", ""]
    names = ("分散随机", "全夜高熵", "分时段高熵")
    for arm, label in zip(ARMS, names, strict=True):
        text += [f"## {label}", "",
                 "| 队列 | 共同块外相对零样本 λ=.125 | 共同块外相对零样本 λ=.01 | 轻减重（块外） | 15 分钟隔离带轻减重 | λ=.125 整晚校准减直接复核 | λ=.01 整晚校准减直接复核 | 轻减重（整晚交付） | 块外掉分率变化 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for cohort, m in results.items():
            keys = ("0.125/block_0/gain", "0.01/block_0/gain", "light-heavy/block_0",
                    "light-heavy/block_30", "0.125/hybrid-deferral", "0.01/hybrid-deferral",
                    "light-heavy/hybrid", "light-heavy/block_0/harm")
            text.append("| " + " | ".join([cohort, *(cell(m[f"{arm}/{k}"], 100 if k.endswith("/harm") else 1)
                                                          for k in keys)]) + " |")
        text.append("")
    (OUT / "results.md").write_text("\n".join(text) + "\n", encoding="utf8")


def main():
    rows = []
    started = monotonic()
    total = sum(n for _, n in COHORTS)
    print(f"Started {total} nights", flush=True)
    for cohort, n in COHORTS:
        archived = json.loads((PREVIOUS / f"{cohort}_participant.json").read_text())
        assert len(archived) == n and len({r["record"] for r in archived}) == n
        for row in archived:
            path = PREVIOUS / "inputs" / cohort / f"{row['record']}.npz"
            rows.append(evaluate(row, path))
            done = len(rows)
            if done in (3, 10) or done % 20 == 0 or done == total:
                elapsed = monotonic() - started
                print(f"{done}/{total} nights | elapsed {elapsed:.1f}s | ETA {elapsed*(total-done)/done:.0f}s + reporting", flush=True)
    write(OUT / "participants.json", rows)
    pools = {"HMC-50": ("hmc",), "DOD-80": ("dodo", "dodh"), "DOD-O": ("dodo",),
             "DOD-H": ("dodh",), "ISRUC-41": ("isruc",)}
    result = {}
    for name, groups in pools.items():
        subset = [r for r in rows if r["cohort"] in groups]
        keys = set().union(*(r["metrics"] for r in subset))
        result[name] = {k: bootstrap(subset, k) for k in keys}
    write(OUT / "summary.json", result)
    report(result)
    print(f"Completed {total} nights plus paired bootstrap in {monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
