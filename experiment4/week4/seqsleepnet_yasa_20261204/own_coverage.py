"""HMC-50 fixed-layout coverage selection with SeqSleepNet features."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibrate import (
    CAL, CFG, HERE, K1, REPLAY, ROSTERS, SHORT_LONG, WORK, apply_head, hmc_row,
    k1_helper, load_seq, matrices, placements, prefix, scores, source_features,
    verify_direct,
)
from inputs import HMC_FEATURE, ROOT, digest, write

OUTPUT = WORK / "hmc_own_coverage"


def select(h):
    assert np.isfinite(h).all()
    norms = np.linalg.norm(h, axis=1)
    z = h / np.maximum(norms[:, None], 1e-12)
    sim = z @ z.T
    n = len(h)
    cuts = (0, n // 3, 2 * n // 3, n)
    thirds = [list(range(lo, hi - 19, 5)) for lo, hi in zip(cuts[:-1], cuts[1:])]
    chosen, diagnostics = [], []
    for _ in range(3):
        values = []
        best = None
        for third, starts in enumerate(thirds):
            for start in starts:
                idx = np.concatenate([np.arange(a, a + 20) for a in [*chosen, start]])
                keep = np.ones(n, bool)
                keep[idx] = False
                value = float(sim[np.ix_(keep, idx)].max(1).mean())
                values.append(value)
                if best is None or value > best[0] + 1e-12:
                    best = (value, third, start)
        ordered = sorted(values)
        diagnostics.append(dict(candidates=len(ordered), minimum=ordered[0], maximum=ordered[-1],
                                gap=ordered[-1] - ordered[-2],
                                tied=sum(ordered[-1] - value <= 1e-12 for value in ordered)))
        _, third, start = best
        chosen.append(start)
        thirds[third] = []
    pairs = sim[np.triu_indices(n, 1)]
    return sorted(chosen), dict(mean=float(pairs.mean()), std=float(pairs.std()),
                                percentiles=np.percentile(pairs, [10, 50, 90]).tolist(),
                                zero_norms=int((norms == 0).sum()), steps=diagnostics)


def stage_selection(schemes, pilot):
    names = SHORT_LONG if pilot else list(schemes[ROSTERS[0]])
    seeds = CFG["seeds"][:1] if pilot else CFG["seeds"]
    result = {}
    for seed in seeds:
        result[str(seed)] = {}
        for name in names:
            with np.load(WORK / "hmc_features" / f"{name}.npz") as data:
                # The frozen K1 block scheme gives the length. Read the original window
                # offset as metadata only, before accessing any stage annotations.
                with np.load(HMC_FEATURE / f"{name}.npz") as reference:
                    lo, hi = map(int, reference["window"])
                h = data["features"][seed, lo:hi].astype(np.float32)
            starts, diagnostics = select(h)
            result[str(seed)][name] = starts
            if pilot:
                repeat, _ = select(h)
                precise, _ = select(h.astype(np.float64))
                stats = torch.load(ROOT / "output/whole_night_anchor_c_20261201/assets/base_models/base/roster_01.pt",
                                   weights_only=False)
                with np.load(HMC_FEATURE / f"{name}.npz") as reference:
                    k1 = (reference["raw"][lo:hi] - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32)
                _, legacy = select(k1)
                assert repeat == starts
                write(OUTPUT / f"{name}_geometry.json", dict(seq=diagnostics, k1=legacy, starts=starts,
                                                           float64_starts=precise))
    return result


def score(y, predictions, intervals, pilot):
    prep = prefix(y, predictions)
    blocks = np.asarray(intervals)
    c = np.arange(2, 42)
    pair = [np.array([0]), np.array([1])]
    triple = [np.zeros(40, dtype=int), np.ones(40, dtype=int), c]
    result = {}
    for margin in (30, 0):
        summary = {}
        for name, indices in (("pair", pair), ("random", triple)):
            cm = matrices(prep, blocks, indices, range(len(indices)), margin)
            if pilot:
                for index, group in enumerate(zip(*indices)):
                    keep = y >= 0
                    for scheme in group:
                        for lo, hi in intervals[scheme]:
                            keep[max(0, lo - margin):hi + margin] = False
                    direct = [np.bincount(y[keep] * 5 + predictions[i, keep], minlength=25).reshape(5, 5)
                              for i in group]
                    np.testing.assert_array_equal(cm[index], direct)
            if cm.sum() == 0:
                summary[name] = {"macro": [None] * len(indices), "retention": 0., "empty": len(cm)}
            else:
                stats = scores(cm)[0]
                summary[name] = dict(macro=stats["macro"],
                                     retention=float(cm[:, 0].sum() / (len(cm) * (y >= 0).sum())),
                                     empty=stats["mask"]["empty"])
        result[str(margin // 2)] = summary
    return result


def run(pilot):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    schemes = placements("hmc")
    OUTPUT.mkdir(exist_ok=True)
    archive = WORK / "hmc_four_arm"
    for seed in CFG["seeds"]:
        for roster in ROSTERS:
            path = archive / f"shard_{roster:02}_{seed}.npz"
            assert path.is_file() and path.with_suffix(".json").is_file(), path
    lock_path = OUTPUT / ("pilot_starts.json" if pilot else "starts.json")
    if lock_path.exists():
        frozen = json.loads(lock_path.read_text())
        assert frozen["script"] == digest(Path(__file__))
    else:
        frozen = dict(script=digest(Path(__file__)), random="reuse all cached C",
                      starts=stage_selection(schemes, pilot))
        write(lock_path, frozen)
    engine = k1_helper()
    fit, _ = engine.load_engine(str(K1 / "d_lock/04_calibrate.py"))
    replay = pd.read_csv(REPLAY)
    assert digest(REPLAY) == json.loads((HERE / "acceptance.json").read_text())["replay_sha256"]
    for seed_text, nights in frozen["starts"].items():
        seed = int(seed_text)
        model = load_seq(seed)
        replay_features = source_features(seed, replay, model)
        initial = torch.cat((model.clf.weight.detach(), model.clf.bias.detach()[:, None]), 1)
        for roster in ROSTERS[:1] if pilot else ROSTERS:
            path = OUTPUT / ("pilot.json" if pilot else f"shard_{roster:02}_{seed}.json")
            if path.exists():
                assert json.loads(path.read_text())["lock"] == digest(lock_path)
                continue
            source = replay[(replay.roster == roster) & (replay.step < CAL["steps"])].sort_values(["step", "slot"])
            rh = torch.as_tensor(replay_features[roster], device="cuda")
            ry = torch.as_tensor(source.stage.to_numpy(copy=True), device="cuda").reshape(CAL["steps"], -1)
            rows = {}
            archive_path = archive / f"shard_{roster:02}_{seed}.npz"
            metadata = json.loads(archive_path.with_suffix(".json").read_text())
            assert metadata["freeze"] == digest(HERE / "config.json")
            with np.load(archive_path) as cached:
                batch_size = 25
                names = list(nights)
                for offset in range(0, len(names), batch_size):
                    batch = []
                    for name in names[offset:offset + batch_size]:
                        intervals, _, n = schemes[roster][name]
                        own = [[a, a + 20] for a in nights[name]]
                        legacy = intervals[n + 40]
                        random = intervals[n:n + 40]
                        y, h, lo = hmc_row(name, seed)
                        h = np.column_stack((h, np.ones(len(h), np.float32)))
                        stored = cached[name]
                        assert len(y) == len(h) and stored.shape == (n + 41, len(y))
                        train = [own, legacy, legacy] if pilot else [own]
                        batch.append((name, y, h, lo, own, legacy, random, stored[n:n + 41], train))
                    weights, _ = apply_head(initial, fit, [(y, h, [train])
                                            for _, y, h, _, _, _, _, _, train in batch], rh, ry)
                    for entry, weight in zip(batch, weights, strict=True):
                        name, y, h, lo, own, legacy, random, stored, train = entry
                        pred = (torch.as_tensor(h, device="cuda") @ weight.transpose(1, 2)).argmax(-1).cpu().numpy()
                        if pilot:
                            np.testing.assert_array_equal(pred[1], pred[2])
                            np.testing.assert_array_equal(pred[1], stored[-1])
                            # The historical helper addresses indices b and n+40.
                            verify_direct(name, y, h, lo, model, weight, pred, [train, 0, -39])
                        predictions = np.vstack([pred[0], stored[-1], stored[:-1]])
                        own_ids = {i for a, b in own for i in range(a, b)}
                        legacy_ids = {i for a, b in legacy for i in range(a, b)}
                        overlap = len(own_ids & legacy_ids)
                        rows[name] = dict(stats=score(y, predictions, [own, legacy, *random], pilot),
                                          overlap=overlap, identical=overlap == 60)
            write(path, dict(lock=digest(lock_path), rows=rows))
            print(path.name, len(rows), flush=True)


def aggregate():
    lock = digest(OUTPUT / "starts.json")
    records = [[json.loads((OUTPUT / f"shard_{r:02}_{s}.json").read_text())
                for s in CFG["seeds"]] for r in ROSTERS]
    assert all(shard["lock"] == lock and len(shard["rows"]) == 50 for roster in records for shard in roster)
    people = list(records[0][0]["rows"])
    rng = np.random.default_rng(20261204)
    ip = rng.integers(50, size=(10000, 50, 1))
    js = rng.integers(5, size=(10000, 1, 5))
    result = {"overlap_epochs_mean": float(np.mean([row["overlap"] for r in records for s in r for row in s["rows"].values()])),
              "identical_fraction": float(np.mean([row["identical"] for r in records for s in r for row in s["rows"].values()]))}
    for margin in ("15", "0"):
        result[margin] = {}
        for kind in ("pair", "random"):
            stats = [[[shard["rows"][p]["stats"][margin][kind] for shard in roster] for p in people]
                     for roster in records]
            flat = [entry for roster in stats for night in roster for entry in night]
            grid = np.nanmean(np.asarray([[[e["macro"] for e in night] for night in r] for r in stats], float), axis=0)
            comparisons = [(0, 1)] if kind == "pair" else [(0, 2), (1, 2)]
            contrasts = []
            for a, b in comparisons:
                diff = grid[..., a] - grid[..., b]
                sampled = np.nanmean(diff[ip, js], axis=(1, 2))
                contrasts.append(dict(difference=float(np.nanmean(diff)), ci95=np.percentile(sampled, [2.5, 97.5]).tolist()))
            result[margin][kind] = dict(macro=np.nanmean(grid, axis=(0, 1)).tolist(), contrasts=contrasts,
                                        retention=float(np.mean([e["retention"] for e in flat])),
                                        empty_pairs=sum(e["empty"] for e in flat))
    write(OUTPUT / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("pilot", "run", "aggregate"))
    task = parser.parse_args().task
    if task == "aggregate":
        aggregate()
    else:
        run(task == "pilot")
