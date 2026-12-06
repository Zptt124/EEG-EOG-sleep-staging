"""Generate paired HMC-50 annotation windows and audit shared scoring masks."""
import argparse
import json
from pathlib import Path

import numpy as np

ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
BUDGETS = (20, 60, 120)
DRAWS = 40


def thirds(size):
    cuts = (0, size // 3, 2 * size // 3, size)
    return list(zip(cuts[:-1], cuts[1:]))


def lengths(budget, layout, rotation):
    if layout == 0:
        return (budget,)
    return tuple(budget // 3 + int(budget % 3 and i != rotation) for i in range(3))


def draw_blocks(rng, bounds, widths, step=1):
    starts = [int(lo + step * rng.integers((hi - lo - width) // step + 1))
              for (lo, hi), width in zip(bounds, widths, strict=True)]
    return [(start, start + width) for start, width in zip(starts, widths, strict=True)]


def placements(size, roster, night, draw):
    rng = np.random.default_rng(np.random.SeedSequence([20261207, roster, night, draw]))
    rotation = (night + draw + ROSTERS.index(roster)) % 3
    nested, independent = {}, {}
    for layout in (0, 1):
        bounds = [(0, size)] if layout == 0 else thirds(size)
        parent = bounds
        for budget in reversed(BUDGETS):
            width = lengths(budget, layout, rotation)
            parent = draw_blocks(rng, parent, width, (10 if layout == 0 else 5) if budget == 120 else 1)
            nested[budget, layout] = parent
        independent[20, layout] = draw_blocks(rng, bounds, lengths(20, layout, rotation))
    return nested, independent


def scoring_mask(size, blocks, margin):
    keep = np.ones(size, dtype=bool)
    for group in blocks:
        for start, stop in group:
            keep[max(0, start - margin):min(size, stop + margin)] = False
    return keep


def records(root):
    names = sorted((root / "output/c_full_source_20261202/d_lock/dev50_records.txt").read_text().split())
    assert len(names) == len(set(names)) == 50
    for name in names:
        with np.load(root / "output/c_strong_start_20261201/features" / f"{name}.npz") as source:
            start, stop = map(int, source["window"])
            labels = source["labels"][start:stop].astype(np.int64)
        assert np.all((labels >= 0) & (labels < 5))
        yield name, labels


def interval(values):
    return np.percentile(values, [0, 10, 50, 90, 100]).tolist()


def audit(root, output):
    data = list(records(root))
    assert sum(len(labels) for _, labels in data) == 45723
    full_counts = np.zeros(5, dtype=np.int64)
    results = {}
    starts = {name: np.zeros((2, 4, 10), dtype=int) for name, _ in data}
    for margin in (30, 0, -1):
        rates, night_rates, class_counts, scarce, empty = [], [], [], [], []
        empty_count = 0
        for night, (name, labels) in enumerate(data):
            size = len(labels)
            per_night = []
            if margin == 30:
                full_counts += np.bincount(labels, minlength=5)
            for roster in ROSTERS:
                for draw in range(DRAWS):
                    nested, independent = placements(size, roster, night, draw)
                    if margin == -1:
                        block_groups = [nested[20, k] for k in (0, 1)] + list(independent.values())
                        for strategy, designs in enumerate((nested, independent)):
                            for layout in (0, 1):
                                bounds = [(0, size)] if layout == 0 else thirds(size)
                                for j, ((lo, hi), (start, stop)) in enumerate(zip(bounds, designs[20, layout])):
                                    max_shift = hi - lo - (stop - start)
                                    bucket = min(9, 10 * (start - lo) // max(1, max_shift))
                                    starts[name][strategy, 0 if layout == 0 else j + 1, bucket] += 1
                    else:
                        block_groups = [nested[120, k] for k in (0, 1)]
                    keep = scoring_mask(size, block_groups, max(margin, 0))
                    retained = np.bincount(labels[keep], minlength=5)
                    class_counts.append(retained)
                    scarce.append(retained < 5)
                    rate = [float(keep.mean()), *[float(keep[a:b].mean()) for a, b in thirds(size)]]
                    rates.append(rate)
                    per_night.append(rate[0])
                    if not keep.any():
                        empty_count += 1
                        empty.append(name)
            night_rates.append(float(np.median(per_night)))
        count = np.sum(class_counts, axis=0)
        results["independent10_common0" if margin < 0 else str(margin // 2)] = {
            "night_median_retention_percentiles_0_10_50_90_100": interval(night_rates),
            "draw_retention_percentiles_0_10_50_90_100": interval(np.array(rates)[:, 0]),
            "thirds_mean_retention": np.array(rates)[:, 1:].mean(axis=0).tolist(),
            "empty_draws": empty_count, "empty_nights": len(set(empty)), "draws": len(rates),
            "stage_epochs_per_draw": (count / len(rates)).tolist(),
            "stage_proportions": (count / count.sum()).tolist(),
            "stage_under_5_fraction": np.mean(scarce, axis=0).tolist(),
        }
    result = {"classes": ["W", "N1", "N2", "N3", "REM"], "full_night_stage_epochs": full_counts.tolist(),
              "full_night_stage_proportions": (full_counts / full_counts.sum()).tolist(),
              "start_histogram_nested_then_independent_single_early_middle_late": np.sum(list(starts.values()), axis=0).tolist(),
              "masks": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.root, args.output)
