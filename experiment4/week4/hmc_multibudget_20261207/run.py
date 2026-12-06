"""Run the fixed-head HMC budget/layout pilot and summarize paired differences."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from audit import BUDGETS, DRAWS, ROSTERS, placements, scoring_mask

CODE = Path(__file__).resolve().parent
CONDITIONS = [(budget, layout) for budget in BUDGETS for layout in (0, 1)]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def scores(labels, predictions, keep):
    keys = labels[None] * 5 + predictions + 25 * np.arange(len(predictions))[:, None]
    cm = np.bincount(keys[keep], minlength=25 * len(predictions)).reshape(-1, 5, 5)
    f1 = 200 * np.diagonal(cm, axis1=1, axis2=2) / np.maximum(cm.sum(1) + cm.sum(2), 1)
    assert np.all(keep.any(axis=1))
    return f1.mean(axis=1)


def indices(blocks):
    return np.concatenate([np.arange(a, b) for a, b in blocks])


def prepare(size, roster, night):
    plans = [placements(size, roster, night, draw) for draw in range(DRAWS)]
    designs = [np.stack([indices(nested[arm]) for nested, _ in plans]) for arm in CONDITIONS]
    designs += [np.stack([indices(independent[20, layout]) for _, independent in plans])
                for layout in (0, 1)]
    common = [np.stack([scoring_mask(size, [nested[120, 0], nested[120, 1]], margin)
                        for nested, _ in plans]) for margin in (30, 0)]
    common.append(np.stack([scoring_mask(size, [nested[20, 0], nested[20, 1],
                                                independent[20, 0], independent[20, 1]], 0)
                            for nested, independent in plans]))
    return designs, common


def run(root, output, pilot):
    os.environ["EEG_PROJECT"] = str(root)
    os.environ["EEG_RUN"] = str(root / "output/c_full_source_20261202")
    sys.path.insert(0, str(CODE.parent / "strong_kmeans_C_20261202"))
    from inputs import ASSETS, D, OUT, V, digest, load_source, nights
    import pandas as pd
    import torch

    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine_path = D / "04_calibrate.py"
    archived = json.loads((CODE.parent / "full_source_C_20261202/results/receipts.json").read_text())
    assert digest(engine_path) == "918f205bc7492dc2c59b31e0e1e959e7bfa550e6edd969c72c4c32fdf21d0a4b"
    for seed, expected in archived["checkpoint_sha256"].items():
        assert digest(OUT / f"seed_{seed}.pt") == expected
    idx, source, positions = load_source()
    data = list(nights().items())
    replay_path = ASSETS / "replay_index.csv.gz"
    replay = pd.read_csv(replay_path)
    receipt = json.loads((output / "audit.json").read_text())
    primary = "15" if (receipt["masks"]["15"]["night_median_retention_percentiles_0_10_50_90_100"][2] >= .5
                       and receipt["masks"]["15"]["empty_draws"] == 0) else "0"
    identity = hashlib.sha256("".join(digest(p) for p in
                             (Path(__file__), CODE / "audit.py", output / "audit.json",
                              engine_path, replay_path)).encode()).hexdigest()
    engine, _ = V.load_engine(str(engine_path))
    print(f"Starting {'pilot' if pilot else 'full'} calibration on {device}; primary margin {primary}", flush=True)
    for roster in ROSTERS[:1] if pilot else ROSTERS:
        selected = replay[(replay.roster == roster) & (replay.step < 200)].sort_values(["step", "slot"])
        source_ids = np.array([[positions.get((r, e), positions[(r, c)]) for e in (c-1, c, c+1)]
                               for r, c in zip(selected.record_id, selected.epoch_index)])
        np.testing.assert_array_equal(idx.iloc[source_ids[:, 1]].y_true, selected.stage)
        replay_labels = torch.as_tensor(selected.stage.to_numpy(), device=device).reshape(200, -1)
        for seed in range(1 if pilot else 5):
            clock = time.monotonic()
            destination = output / ("pilot.json" if pilot else f"shard_{roster:02}_{seed}.json")
            if destination.exists():
                saved = json.loads(destination.read_text())
                assert saved["identity"] == identity and saved["device"] == device
                continue
            checkpoint = torch.load(OUT / f"seed_{seed}.pt", weights_only=False, map_location="cpu")
            model = V.ContextHead(384).eval()
            model.load_state_dict(checkpoint["state_dict"])
            mean, std = [np.asarray(checkpoint[key], np.float32) for key in ("mean", "std")]

            def hidden(x):
                h = V.hidden(model, mean, std, x)
                return torch.cat((h, torch.ones(len(h), 1)), dim=1).to(device)

            replay_hidden = hidden(source[source_ids]).reshape(200, -1, 129)
            initial = torch.cat((model.out.weight, model.out.bias[:, None]), dim=1).detach().to(device)
            rows, reproduction = [], []
            reference = root / "output/c_strong_layout_20261203" / f"shard_{roster:02}_{seed}"
            limit = 2 if pilot else len(data)
            batch_size = 5
            with np.load(reference.with_suffix(".npz")) as predictions_ref:
                reference_rows = json.loads(reference.with_suffix(".json").read_text())["rows"]
                for night, (name, (x, y, lo)) in enumerate(data[:limit]):
                    if night % batch_size == 0:
                        batch = [
                            (hidden(raw[V.k1(len(raw))[offset:offset + len(labels)]]),
                             torch.as_tensor(labels, device=device),
                             *prepare(len(labels), roster, index))
                            for index, (_, (raw, labels, offset)) in
                            enumerate(data[night: min(night + batch_size, limit)], start=night)
                        ]
                        batch_weights = {}
                        for group in ((0, 1, 6, 7), (2, 3), (4, 5)):
                            selected_windows = [np.concatenate([d[i] for i in group])
                                                for _, _, d, _ in batch]
                            features = torch.cat([h[w] for (h, _, _, _), w in zip(batch, selected_windows)])
                            targets = torch.cat([labels[w] for (_, labels, _, _), w in zip(batch, selected_windows)])
                            fitted = engine(initial, features, targets, torch.ones_like(targets, dtype=torch.bool),
                                            replay_hidden, replay_labels, .003, 1., .1, .1, [200])[200]
                            batch_weights[group] = fitted.split(len(group) * DRAWS)
                    h, y_device, designs, masks = batch[night % batch_size]

                    def predict(window_indices):
                        targets = y_device[window_indices]
                        weights = engine(initial, h[window_indices], targets, torch.ones_like(targets, dtype=torch.bool),
                                         replay_hidden, replay_labels, .003, 1., .1, .1, [200])[200]
                        return torch.einsum("nd,bkd->bnk", h, weights).argmax(-1).cpu().numpy()

                    if night < 2:
                        record = reference_rows[name]
                        reference_indices = np.array([0, record["n"], record["b"], record["n"] + DRAWS])
                        windows = [record["intervals"][i] for i in reference_indices]
                        verified = predict(np.stack([indices(x) for x in windows]))
                        expected = predictions_ref[name][reference_indices]
                        keep = np.broadcast_to(scoring_mask(len(y), windows, 30), verified.shape)
                        error = float(np.max(np.abs(scores(y, verified, keep) - scores(y, expected, keep))))
                        reproduction.append(error)
                        if error > .02:
                            raise ValueError(f"Archived 30-minute check failed, roster {roster}, seed {seed}, night {night}: {error}")
                    predicted = [None] * len(designs)
                    for group, weights in batch_weights.items():
                        joined = torch.einsum("nd,bkd->bnk", h, weights[night % batch_size]).argmax(-1).cpu().numpy()
                        for i, block in zip(group, np.split(joined, len(group)), strict=True):
                            predicted[i] = block
                    if pilot:
                        for arm, pred in enumerate(predicted):
                            np.testing.assert_array_equal(pred[:1], predict(designs[arm][:1]))
                    average = {str(margin): [float(scores(y, p, keep).mean()) for p in predicted[:6]]
                               for margin, keep in zip((15, 0), masks[:2], strict=True)
                               if keep.any(axis=1).all()}
                    average["independent10"] = [float(scores(y, predicted[i], masks[2]).mean())
                                                for i in (0, 1, 6, 7)]
                    rows.append(average)
                    if night and (night + 1) % 5 == 0:
                        print(f"roster {roster:02} seed {seed} night {night+1}/{limit} {time.monotonic()-clock:.1f}s",
                              flush=True)
            elapsed = time.monotonic() - clock
            write_json(destination, dict(identity=identity, device=device, primary=primary, rows=rows,
                                         seconds=elapsed, max_archived_error_pp=max(reproduction)))
            print(f"{destination.stem} completed in {elapsed:.1f}s", flush=True)


def summarize(output):
    shards = [[json.loads((output / f"shard_{r:02}_{s}.json").read_text())
               for s in range(5)] for r in ROSTERS]
    first = shards[0][0]
    assert all(len(shard["rows"]) == 50 and shard["identity"] == first["identity"]
               and shard["device"] == first["device"] for row in shards for shard in row)
    rng = np.random.default_rng(20261207)
    people = rng.integers(50, size=(10000, 50, 1))
    seeds = rng.integers(5, size=(10000, 1, 5))

    def estimate(values):
        draws = values[people, seeds].mean(axis=(1, 2))
        return dict(estimate_pp=float(values.mean()), ci95_pp=np.percentile(draws, [2.5, 97.5]).tolist())

    result = {"primary_margin_minutes": int(first["primary"]), "device": first["device"],
              "subject_count": 50, "draws_per_night_roster": DRAWS,
              "max_archived_error_pp": max(shard["max_archived_error_pp"] for row in shards for shard in row)}
    for key in ("15", "0", "independent10"):
        if not all(key in night for row in shards for shard in row for night in shard["rows"]):
            continue
        values = np.array([[[night[key] for night in block["rows"]] for block in row] for row in shards])
        values = values.mean(axis=0).transpose(1, 0, 2)
        differences = values[:, :, 1::2] - values[:, :, ::2]
        result[key] = dict(absolute_scores=values.mean(axis=(0, 1)).tolist(),
                           layouts=[estimate(x) for x in differences.transpose(2, 0, 1)],
                           interaction=estimate(differences[:, :, -1] - differences[:, :, 0]))
    write_json(output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "full", "summary"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "summary":
        summarize(args.output)
    else:
        run(args.root.resolve(), args.output, args.stage == "pilot")
