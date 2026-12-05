"""HMC-50 exploratory comparison of three-block sampling with and without quotas."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ["EEG_PROJECT"]).resolve()
HERE = ROOT / "output/hmc_quota_reproduction_20261205"
HERE.mkdir(parents=True, exist_ok=True)
os.environ["EEG_PROJECT"] = str(ROOT)
os.environ["EEG_RUN"] = str(ROOT / "output/c_full_source_20261202")
LEGACY = CODE.parent / "strong_layout_C_20261203"
sys.path.insert(0, str(LEGACY))

from run import ASSETS, D, LOCAL, OUT, ROSTERS, V, fingerprint, load_source, nights
from score import matrices

import numpy as np
import pandas as pd
import torch

PILOT = ("SN086", "SN140")
DRAWS = 40


def mean(values, axis):
    count = np.isfinite(values).sum(axis)
    return np.divide(np.nansum(values, axis), count, where=count > 0,
                     out=np.full(count.shape, np.nan))


def save_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def placements(data, archive):
    result = {}
    for roster in ROSTERS:
        result[roster] = {}
        for index, (name, (_, labels, _)) in enumerate(data.items()):
            n = len(labels)
            cuts = [0, n // 3, 2 * n // 3, n]
            thirds = [np.arange(lo, hi - 19, 5) for lo, hi in zip(cuts[:-1], cuts[1:])]
            candidates = np.concatenate(thirds)
            metadata = archive[roster, 0]["rows"][name]
            first = metadata["n"]
            c = np.array(metadata["intervals"][first:first + DRAWS])
            for i, third in enumerate(thirds):
                assert np.isin(c[:, i, 0], third).all()
            u = []
            for draw in range(DRAWS):
                rng = np.random.default_rng(np.random.SeedSequence([20261205, roster, index, draw]))
                while True:
                    starts = np.sort(rng.choice(candidates, 3, replace=False))
                    if np.all(np.diff(starts) >= 20):
                        break
                u.append(np.column_stack((starts, starts + 20)))
            blocks = np.concatenate([c, u])
            assert np.all(blocks[:, :, 1] - blocks[:, :, 0] == 20)
            assert np.all(blocks[:, 1:, 0] >= blocks[:, :-1, 1])
            result[roster][name] = blocks
    return result


def score(y, pred, blocks, pilot):
    codes = y[None] * 5 + pred
    prefix = np.zeros((len(pred), len(y) + 1, 25), dtype=np.int16)
    np.cumsum(codes[..., None] == np.arange(25), axis=1, dtype=np.int16, out=prefix[:, 1:])
    indices = [np.repeat(np.arange(DRAWS), DRAWS), np.tile(np.arange(DRAWS, DRAWS * 2), DRAWS)]
    result = {}
    for margin in (30, 0):
        cm = matrices(prefix, blocks, indices, (0, 1), margin)
        counts = cm[:, 0].sum((1, 2))
        assert (cm >= 0).all() and np.array_equal(cm[:, 0].sum(2), cm[:, 1].sum(2))
        if pilot:
            for i, pair in enumerate(zip(*indices)):
                keep = np.ones(len(y), dtype=bool)
                for start, end in blocks[list(pair)].reshape(-1, 2):
                    keep[max(0, start - margin):end + margin] = False
                direct = [np.bincount(codes[j, keep], minlength=25).reshape(5, 5) for j in pair]
                np.testing.assert_array_equal(cm[i], direct)
        f1 = 200 * np.diagonal(cm, axis1=2, axis2=3) / np.maximum(cm.sum(2) + cm.sum(3), 1)
        valid = counts > 0
        averages = f1.mean(2)[valid].mean(0).tolist() if valid.any() else [None, None]
        result[str(margin // 2)] = dict(scores=averages, valid=int(valid.sum()),
                                        retained=float(counts.mean() / len(y)))
    return result


def run(pilot):
    torch.set_num_threads(4)
    prior_version = fingerprint()
    data = nights()
    archive = {}
    for roster in ROSTERS:
        for seed in range(5):
            path = LOCAL / f"shard_{roster:02}_{seed}.json"
            meta = json.loads(path.read_text())
            assert meta["version"] == prior_version and list(meta["rows"]) == list(data)
            archive[roster, seed] = meta
    frozen = placements(data, archive)
    lock = dict(original=prior_version, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                starts={r: {name: b.tolist() for name, b in rows.items()} for r, rows in frozen.items()})
    lock_path = HERE / "frozen.json"
    if lock_path.exists():
        assert json.loads(lock_path.read_text()) == json.loads(json.dumps(lock))
    else:
        save_json(lock_path, lock)
    identity = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    idx, source, pos = load_source()
    replay = pd.read_csv(ASSETS / "replay_index.csv.gz")
    fit, _ = V.load_engine(str(D / "04_calibrate.py"))
    names = PILOT if pilot else tuple(data)
    for roster in (ROSTERS[:1] if pilot else ROSTERS):
        selected = replay[(replay.roster == roster) & (replay.step < 200)].sort_values(["step", "slot"])
        source_ids = np.array([[pos.get((r, e), pos[(r, c)]) for e in (c-1, c, c+1)]
                               for r, c in zip(selected.record_id, selected.epoch_index)])
        np.testing.assert_array_equal(idx.iloc[source_ids[:, 1]].y_true, selected.stage)
        replay_y = torch.tensor(selected.stage.to_numpy(), device="cuda").reshape(200, -1)
        for seed in range(1 if pilot else 5):
            clock = time.monotonic()
            path = HERE / ("pilot.json" if pilot else f"quota_{roster:02}_{seed}.json")
            if path.exists():
                existing = json.loads(path.read_text())
                assert existing["identity"] == identity and list(existing["rows"]) == list(names)
                continue
            checkpoint = torch.load(OUT / f"seed_{seed}.pt", weights_only=False)
            model = V.ContextHead(384).eval()
            model.load_state_dict(checkpoint["state_dict"])
            mu, sigma = [np.asarray(checkpoint[k], np.float32) for k in ("mean", "std")]

            def hidden(x):
                h = V.hidden(model, mu, sigma, x)
                return torch.cat((h, torch.ones(len(h), 1)), dim=1)

            replay_h = hidden(source[source_ids]).reshape(200, -1, 129).cuda()
            initial = torch.cat((model.out.weight.detach(), model.out.bias.detach()[:, None]), dim=1).cuda()
            rows = {}
            seconds = dict(fit=0., score=0., cache=0.)
            old = archive[roster, seed]["rows"]
            pred_path = path.with_suffix(".npz")
            with np.load(LOCAL / f"shard_{roster:02}_{seed}.npz") as cached:
                predictions = {}
                for offset in range(0, len(names), 5):
                    batch = names[offset:offset + 5]
                    begin = time.monotonic()
                    features, targets, hidden_nights = [], [], []
                    for name in batch:
                        x, y, lo = data[name]
                        h = hidden(x[V.k1(len(x))[lo:lo + len(y)]])
                        windows = frozen[roster][name]
                        train = windows[DRAWS:]
                        if pilot:
                            train = np.concatenate((train, windows[:1], windows[:1]))
                        ids = np.array([np.concatenate([np.arange(a, b) for a, b in triplet]) for triplet in train])
                        assert ids.shape[1] == 60
                        features.append(h[ids])
                        targets.append(torch.tensor(y[ids]))
                        hidden_nights.append(h)
                    hh, yy = torch.cat(features).cuda(), torch.cat(targets).cuda()
                    weights = fit(initial, hh, yy, torch.ones_like(yy, dtype=torch.bool),
                                  replay_h, replay_y, .003, 1., .1, .1, [200])[200].cpu()
                    seconds["fit"] += time.monotonic() - begin
                    for name, h, weight in zip(batch, hidden_nights, weights.split(len(features[0])), strict=True):
                        y = data[name][1]
                        begin = time.monotonic()
                        start = old[name]["n"]
                        previous = cached[name][start:start + DRAWS]
                        blocks = frozen[roster][name]
                        np.testing.assert_array_equal(old[name]["intervals"][start:start + DRAWS], blocks[:DRAWS])
                        assert previous.shape == (DRAWS, len(y)) and np.all((previous >= 0) & (previous < 5))
                        seconds["cache"] += time.monotonic() - begin
                        u = torch.einsum("nd,bkd->bnk", h, weight).argmax(-1).numpy().astype(np.int8)
                        if pilot:
                            np.testing.assert_array_equal(u[-1], u[-2])
                            np.testing.assert_array_equal(u[-1], previous[0])
                        predictions[name] = u[:DRAWS]
                        begin = time.monotonic()
                        rows[name] = score(y, np.concatenate([previous, u[:DRAWS]]), blocks, pilot)
                        seconds["score"] += time.monotonic() - begin
            np.savez_compressed(pred_path, **predictions)
            save_json(path, dict(identity=identity, rows=rows, seconds=seconds))
            print(f"{path.stem}: {time.monotonic()-clock:.1f}s {seconds}", flush=True)


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = [[json.loads((HERE / f"quota_{r:02}_{s}.json").read_text()) for s in range(5)] for r in ROSTERS]
    records = list(files[0][0]["rows"])
    identity = hashlib.sha256((HERE / "frozen.json").read_bytes()).hexdigest()
    assert len(records) == 50 and all(q["identity"] == identity and list(q["rows"]) == records
                                    for rr in files for q in rr)
    rng = np.random.default_rng(20261202)
    people = rng.integers(50, size=(10000, 50, 1))
    seeds = rng.integers(5, size=(10000, 1, 5))
    result, csv_rows = {}, []
    frozen = json.loads((HERE / "frozen.json").read_text())["starts"]
    coverage = np.zeros(4, dtype=int)
    gaps = []
    for roster, nights_ in frozen.items():
        for record, blocks in nights_.items():
            with np.load(LOCAL / f"shard_{int(roster):02}_0.npz") as cache:
                n = cache[record].shape[1]
            starts = np.array(blocks[DRAWS:])[:, :, 0]
            spans = np.digitize(starts, [n // 3, 2 * n // 3])
            coverage += np.bincount(1 + np.count_nonzero(np.diff(spans), axis=1), minlength=4)
            gaps.extend(((np.diff(starts) - 20) / 2).tolist())
    result["U_coverage_counts"] = {str(i): int(coverage[i]) for i in range(1, 4)}
    result["U_block_gap_minutes_median"] = float(np.median(gaps))
    for margin in ("15", "0"):
        rows = [[[q["rows"][n][margin] for q in rr] for n in records] for rr in files]
        values = np.array([[[x["scores"] for x in night] for night in r] for r in rows], dtype=float)
        grid = mean(values, 0)
        effect = grid[:, :, 0] - grid[:, :, 1]
        samples = mean(effect[people, seeds], (1, 2))
        averaged = mean(effect, 1)
        retained = [r[0]["retained"] for rr in rows for r in rr]
        valid = sum(r[0]["valid"] for rr in rows for r in rr)
        result[margin] = dict(C=float(mean(grid[:, :, 0], None)), U=float(mean(grid[:, :, 1], None)),
                              difference=float(mean(effect, None)), ci95=np.nanpercentile(samples, [2.5, 97.5]).tolist(),
                              subjects=int(np.isfinite(averaged).sum()), retained=float(np.mean(retained)),
                              empty_fraction=1-valid/(len(retained)*DRAWS**2),
                              missing_night_roster_seed=int((~np.isfinite(values[..., 0])).sum()))
        csv_rows.extend((margin, name, float(v)) for name, v in zip(records, averaged))
        if margin == "15":
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.scatter(np.arange(1, len(averaged) + 1), np.sort(averaged), s=15)
            ax.axhline(0, color="grey", linewidth=0.8)
            ax.set(xlabel="HMC-50 participants, sorted by difference", ylabel="C − U Macro-F1 (pp)")
            fig.tight_layout()
            fig.savefig(HERE / "subject_differences.png", dpi=180)
            plt.close(fig)
    with (HERE / "per_subject.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["margin_minutes", "record", "C_minus_U_pp"])
        writer.writerows(csv_rows)
    save_json(HERE / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "full", "summary"))
    stage = parser.parse_args().stage
    if stage == "summary":
        summarize()
    else:
        run(stage == "pilot")
