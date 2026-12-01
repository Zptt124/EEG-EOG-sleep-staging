"""Summarize equal-weight scheme results and crossed subject × training-seed intervals."""
import numpy as np
import pandas as pd

from common import OUT, ROSTERS, save_json
from evaluate import CLASSES


def main():
    frames = []
    for ident in ("low", "0", "1", "2", "3", "4"):
        for r in ROSTERS:
            data = pd.read_csv(OUT / f"eval_{ident}_r{r:02}.csv", dtype={"model": str})
            if len(data) != 50 or not data.roster.eq(r).all() or not data.model.eq(ident).all():
                raise ValueError("Incomplete or mismatched factorial output")
            frames.append(data)
    data = pd.concat(frames, ignore_index=True)
    if data.duplicated(["model", "record", "roster"]).any():
        raise ValueError("Duplicate evaluations")
    rng = np.random.default_rng(20261202)
    nights = rng.integers(50, size=(10000, 50, 1))
    seeds = rng.integers(5, size=(10000, 1, 5))

    def summary(x):
        samples = x[nights, seeds].mean(axis=(1, 2))
        return {"estimate": float(x.mean()), "ci95": np.quantile(samples, [.025, .975]).tolist(),
                "by_seed": x.mean(axis=0).tolist()}

    result = {"nights": 50, "seeds": 5, "fixed_schemes": 8, "random_triples_per_scheme": 40,
              "absolute": {}, "cover_minus_random_delta15_classes": {}}
    for col in ["zero", "D2", "D3", "delta15"] + [f"{arm}_{c}" for arm in ("zero", "D2", "D3", "delta") for c in CLASSES]:
        grid = data.groupby(["record", "model"])[col].mean().unstack()
        new = grid[[str(i) for i in range(5)]].to_numpy()
        old = grid.low.to_numpy()[:, None]
        if not np.isfinite(new).all() or not np.isfinite(old).all():
            raise ValueError("Invalid summary inputs")
        if col == "delta15":
            if abs(old.mean() - 3.14) > .02:
                raise ValueError("Low-label common-mask reproduction failed")
            result["primary_cover_minus_random_delta15"] = summary(new)
            result["low_cover_minus_random_delta15"] = float(old.mean())
            result["change_in_coverage_advantage"] = summary(new - old)
        elif col.startswith("delta_"):
            result["cover_minus_random_delta15_classes"][col] = summary(new)
        else:
            result["absolute"][col] = dict(low=float(old.mean()), full=summary(new),
                                           full_minus_low=summary(new - old))
    zero = result["absolute"]["zero"]["full_minus_low"]
    primary = result["primary_cover_minus_random_delta15"]
    result["stronger_start_gate_pass"] = zero["estimate"] >= 1 and zero["ci95"][0] > 0
    result["coverage_positive"] = primary["ci95"][0] > 0
    result["coverage_above_1_5"] = primary["ci95"][0] > 1.5
    data.to_csv(OUT / "per_night_scheme_seed.csv", index=False)
    save_json(OUT / "summary.json", result)
    for name in ["stronger_start_gate_pass", "primary_cover_minus_random_delta15",
                 "change_in_coverage_advantage"]:
        print(name, result[name], flush=True)
    for name in ("zero", "D2", "D3"):
        print(name, result["absolute"][name], flush=True)


if __name__ == "__main__":
    main()
