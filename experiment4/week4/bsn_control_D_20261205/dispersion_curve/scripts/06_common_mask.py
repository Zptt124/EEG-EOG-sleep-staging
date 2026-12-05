"""Replay five archived HMC dispersion policies on one common d1 mask."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

KS = (1, 3, 6, 30, 60)
SEEDS = range(5)
ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
STAGES = ("W", "N1", "N2", "N3", "REM")
DRAWS = 20
CURVE = Path(__file__).resolve().parents[1]
BASE = CURVE.parent
VERIFICATION_PAIRS = [(k, 1) for k in KS[1:]] + [(60, k) for k in KS[1:-1]]


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Frozen input differs: {path.name} ({actual})")


def placements(size, k, roster, night_index):
    rng = np.random.default_rng(np.random.SeedSequence([20261205, 13, k, roster, night_index]))
    length = 60 // k
    cuts = np.arange(k + 1) * size // k
    draws = []
    for _ in range(DRAWS):
        starts = [rng.integers(lo, hi - length + 1) for lo, hi in zip(cuts[:-1], cuts[1:])]
        draws.append((np.asarray(starts)[:, None] + np.arange(length)).ravel())
    return np.stack(draws)


def mask(labels, size):
    keep = np.ones((DRAWS, size), dtype=bool)
    for shift in (-1, 0, 1):
        keep[np.arange(DRAWS)[:, None], (labels + shift).clip(0, size - 1)] = False
    return keep


def distances(labels, common):
    epochs = np.arange(common.shape[1])
    result = []
    for selected, keep in zip(labels, common):
        scored = epochs[keep]
        right = np.searchsorted(selected, scored)
        left_gap = scored - selected[(right - 1).clip(0, 59)]
        right_gap = selected[right.clip(0, 59)] - scored
        result.extend(np.minimum(np.where(right > 0, left_gap, np.inf),
                                 np.where(right < 60, right_gap, np.inf)).astype(int))
    return np.bincount(result, minlength=common.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "heads", "validity", "engine", "replay", "w6", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(4)
    hashes = {
        a.raw: "b7ab2ac5bdb1e5717c7ae4e5fc83bd97245b91a3688515e42eb46cf9f46038dc",
        a.validity: "b196a9c26c89c9655b8a56cdfc3a065ffbecf46784238f19592fcf2ff5ede41e",
        a.engine: "918f205bc7492dc2c59b31e0e1e959e7bfa550e6edd969c72c4c32fdf21d0a4b",
        a.replay: "1932233dd16fcf3068f88885587c3f911d240828410f9eab539f9fa9d1e081ba",
        a.w6 / "index.csv": "1ac6de0ae3dd13ab8ce2344f45aceac7049a9571ebfd27db3776b52ce7fac19b",
        a.w6 / "eeg_std.npy": "b7953b8f44c434e69111dfda043a1ca24d4a32acb61fa540dfd38dc8c799c928",
        a.w6 / "eog_std.npy": "6869cb5c0beecc44c26246d85902dd338b8bba39afbe6c8a5f705130a03a13dc",
    }
    receipts = json.loads((BASE / "results/full_source_heads_receipt.json").read_text())
    hashes.update({a.heads / f"seed_{i}.pt": receipts[str(i)]["sha256"] for i in SEEDS})
    for path, expected in hashes.items():
        verify(path, expected)
    spec = importlib.util.spec_from_file_location("validity", a.validity)
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    fit, _ = v.load_engine(str(a.engine))
    cfg = v.CALIB
    original = (pd.read_csv(CURVE / "results/pairs.csv").query("mask == 'd1'").drop_duplicates()
                .set_index(["seed", "roster", "record", "pair"], verify_integrity=True).sort_index())
    archive = (pd.read_csv(CURVE / "results/label_counts.csv")
               .set_index(["roster", "record", "arm", "sample"]).sort_index())
    replay = pd.read_csv(a.replay)
    index = pd.read_csv(a.w6 / "index.csv", usecols=["record_id", "epoch_index"])
    pos = {(r, e): i for i, (r, e) in enumerate(zip(index.record_id, index.epoch_index))}
    source = np.concatenate([np.load(a.w6 / f"{mod}_std.npy", mmap_mode="r") for mod in ("eeg", "eog")], axis=1)
    nights = {}
    with np.load(a.raw, allow_pickle=False) as raw:
        records = sorted(key[:-2] for key in raw.files if key.endswith("_x"))
        if len(records) != 50:
            raise ValueError("Expected 50 nights")
        for i, rec in enumerate(records):
            if a.pilot and rec not in ("SN086", "SN140"):
                continue
            lo, hi = raw[f"{rec}_win"]
            y = raw[f"{rec}_y"].astype(np.int64)
            x = raw[f"{rec}_x"][v.k1(len(y))[lo:hi]]
            nights[rec] = (i, x, y[lo:hi])

    seeds = list(SEEDS) if not a.pilot else [0]
    rosters = ROSTERS if not a.pilot else ROSTERS[:1]
    plans, mask_rows, histograms = {}, [], {}
    for roster in rosters:
        for rec, (i, _, y) in nights.items():
            labs = {k: placements(len(y), k, roster, i) for k in KS}
            if any(np.any(np.diff(li, axis=1) <= 0) for li in labs.values()):
                raise ValueError("Expected 60 distinct sorted labels per draw")
            for k, li in labs.items():
                rows = archive.loc[(roster, rec, f"R{k}")].sort_index()
                counts = np.stack([(y[li] == stage).sum(1) for stage in range(5)], axis=1)
                np.testing.assert_array_equal(counts, rows[list(STAGES)].to_numpy())
                np.testing.assert_array_equal(1 + (np.diff(li, axis=1) > 1).sum(1), rows.runs)
            masks = {k: mask(li, len(y)) for k, li in labs.items()}
            common = np.logical_and.reduce(list(masks.values()))
            if not common.any(axis=1).all():
                raise ValueError("Empty common mask")
            plans[roster, rec] = (labs, masks, common)
            before = np.bincount(y, minlength=5)
            after = np.bincount(np.broadcast_to(y, common.shape)[common], minlength=5)
            mask_rows.append(dict(record=rec, roster=roster, retained=common.mean(), kept=int(common.sum()),
                                  eligible=common.size, min_draw_retained=common.mean(1).min(),
                                  **{f"{s}_full": x / len(y) for s, x in zip(STAGES, before)},
                                  **{f"{s}_common": x / common.sum() for s, x in zip(STAGES, after)}))
            for k, li in labs.items():
                h = distances(li, common)
                if h.sum() != common.sum() or h[:2].any():
                    raise ValueError("Invalid d1 distance histogram")
                key = (rec, k)
                histograms[key] = histograms.get(key, np.zeros(len(y), dtype=np.int64)) + h
    print(f"Frozen inputs validated, matched archival placement counts for {len(plans)} roster-nights", flush=True)

    started = time.monotonic()
    score_rows, verification = [], []
    for seed in seeds:
        base = torch.load(a.heads / f"seed_{seed}.pt", weights_only=False)
        model = v.ContextHead(384)
        model.load_state_dict(base["state_dict"])
        mu, sd = [np.asarray(base[k], dtype=np.float32) for k in ("mean", "std")]

        def hidden(x):
            h = v.hidden(model, mu, sd, x)
            return torch.cat((h, torch.ones(len(h), 1)), 1)

        weight = torch.cat((model.out.weight.detach(), model.out.bias.detach()[:, None]), 1).cuda()
        night_hidden = {rec: hidden(x) for rec, (_, x, _) in nights.items()}
        for roster in rosters:
            rp = replay[(replay.roster == roster) & (replay.step < cfg["steps"])].sort_values(["step", "slot"])
            indices = [[pos.get((r, e + shift), pos[r, e]) for shift in (-1, 0, 1)]
                       for r, e in zip(rp.record_id, rp.epoch_index)]
            rh = hidden(source[np.array(indices)]).reshape(cfg["steps"], -1, 129).cuda()
            ry = torch.as_tensor(rp.stage.to_numpy(), device="cuda", dtype=torch.long).reshape(cfg["steps"], -1)
            records = list(nights)
            for start in range(0, len(records), 10):
                batch = records[start:start + 10]
                placements_batch = [np.concatenate(list(plans[roster, rec][0].values())) for rec in batch]
                h = torch.cat([night_hidden[rec][li] for rec, li in zip(batch, placements_batch)]).cuda()
                y = torch.as_tensor(np.concatenate([nights[rec][2][li] for rec, li in zip(batch, placements_batch)]),
                                    device="cuda", dtype=torch.long)
                heads = fit(weight, h, y, torch.ones_like(y, dtype=torch.bool), rh, ry, cfg["lr"],
                            cfg["alpha"], cfg["lam"], cfg["eps"], [cfg["steps"]])[cfg["steps"]].cpu()
                for rec, head in zip(batch, heads.split(DRAWS * len(KS))):
                    _, masks, common = plans[roster, rec]
                    y1 = np.eye(5, dtype=np.float32)[nights[rec][2]]
                    pred = {k: torch.einsum("nd,bkd->bnk", night_hidden[rec], weights).argmax(-1).numpy()
                            for k, weights in zip(KS, head.split(DRAWS))}
                    row = dict(seed=seed, roster=roster, record=rec)
                    for k in KS:
                        row[f"R{k}"] = float(v.f1_batch(pred[k], y1, common)[0].mean())
                    score_rows.append(row)
                    for hi, lo in VERIFICATION_PAIRS:
                        joint = masks[hi] & masks[lo]
                        diff = (v.f1_batch(pred[hi], y1, joint)[0] - v.f1_batch(pred[lo], y1, joint)[0]).mean()
                        ref = original.loc[seed, roster, rec, f"R{hi}-R{lo}"]
                        if joint.sum(1).mean() != ref.kept:
                            raise ValueError(f"Archived pair-mask mismatch: {seed}, {roster}, {rec}, {hi}, {lo}")
                        verification.append(abs(float(diff) - ref["diff"]))
            print(f"seed={seed} roster={roster:02d} max archive error={max(verification):.6f} pp "
                  f"elapsed={time.monotonic() - started:.0f}s", flush=True)
    if max(verification) > 0.02:
        raise ValueError("Archived subject-roster-seed scores failed 0.02 pp reproduction gate")
    if a.pilot:
        return

    scores = pd.DataFrame(score_rows)
    masks = pd.DataFrame(mask_rows)
    rng = np.random.default_rng(20261206)
    seed_idx = rng.integers(len(seeds), size=(10000, len(seeds)))
    night_idx = rng.integers(len(nights), size=(10000, len(nights)))

    def summarize(values):
        matrix = (scores.assign(value=values).groupby(["seed", "record"]).value.mean()
                  .unstack().reindex(index=seeds, columns=list(nights)).to_numpy())
        boot = matrix[seed_idx[:, :, None], night_idx[:, None, :]].mean((1, 2))
        return dict(mean=float(matrix.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist())

    def median_minutes(hist):
        cumulative = hist.cumsum()
        n = cumulative[-1]
        ranks = [(n + 1) // 2, (n + 2) // 2]
        return float(np.searchsorted(cumulative, ranks).mean() * 0.5)

    distance_rows = [dict(record=rec, k=k, median_minutes=median_minutes(hist))
                     for (rec, k), hist in histograms.items()]
    by_night_distance = pd.DataFrame(distance_rows)
    summary = dict(
        nights=len(nights), seeds=len(seeds), rosters=len(rosters), draws=DRAWS,
        calibrations=len(scores) * DRAWS * len(KS),
        gate=dict(archived_comparisons=len(verification), max_f1_difference_pp=max(verification),
                  kept_counts_exact=True, stage_and_fragment_counts_exact=True),
        mask=dict(night_equal_retention=float(masks.retained.mean()),
                  epoch_weighted_retention=float(masks.kept.sum() / masks.eligible.sum()),
                  min_draw_retention=float(masks.min_draw_retained.min()),
                  full_stage_share={s: float(masks[f"{s}_full"].mean()) for s in STAGES},
                  common_stage_share={s: float(masks[f"{s}_common"].mean()) for s in STAGES}),
        f1={f"R{k}": summarize(scores[f"R{k}"]) for k in KS},
        differences={f"R{hi}-R{lo}": summarize(scores[f"R{hi}"] - scores[f"R{lo}"])
                     for hi, lo in dict.fromkeys(list(zip(KS[1:], KS[:-1])) +
                                    [(60, k) for k in KS[:-1]] + [(k, 1) for k in KS[1:]])},
        nearest_label_minutes={str(k): float(m) for k, m in by_night_distance.groupby("k").median_minutes.mean().items()},
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scores.to_csv(a.out / "scores.csv", index=False)
    masks.to_csv(a.out / "mask.csv", index=False)
    by_night_distance.to_csv(a.out / "distances.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
