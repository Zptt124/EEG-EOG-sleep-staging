"""Rebuild C confusion counts from keyed predictions and summarize verified shards."""
import csv
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

import score


def hash_file(path):
    import hashlib
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rebuild(predicted, truth, mask):
    encoded = 5 * truth[None, :] + predicted + 25 * np.arange(len(predicted))[:, None]
    return np.bincount(encoded[mask], minlength=25 * len(predicted)).reshape(-1, 5, 5)


def main(folder):
    config = json.loads((folder / "protocol_lock.json").read_text())
    roster_results = []
    risk = {scope: [] for scope in score.SCOPES}
    assets = []
    for roster in config["rosters"]:
        file = folder / f"roster_{roster:02d}"
        receipt = json.loads(file.with_suffix(".json").read_text())
        assert receipt["roster"] == roster and receipt["candidates"] == 2240
        for name, digest in receipt["sha256"].items():
            assert hash_file(folder / name) == digest, name
        roster_results.append(receipt)
        data_file = file.with_suffix(".csv")
        rows = read_csv(data_file)
        assert len(rows) == 2240
        nights = {}
        for row in rows:
            assert int(row["roster_id"]) == roster
            nights.setdefault(row["record_id"], []).append(row)
        assert len(nights) == 32
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as predictions:
            for rec, night in nights.items():
                def get(key):
                    return predictions[f"{rec}_{key}"]
                epoch, truth, base, after = [get(k) for k in ("epoch", "truth", "before", "after")]
                assert len(epoch) == len(truth) == len(base) and np.all(np.diff(epoch) > 0)
                assert after.shape == (70, len(epoch))
                assert all(np.isin(v, np.arange(5)).all() for v in (truth, base, after))
                np.testing.assert_array_equal(get("block_id"), [int(r["block_id"]) for r in night])
                starts = np.array([int(r["start_epoch"]) for r in night])
                stops = np.array([int(r["stop_epoch"]) for r in night])
                assert np.all(stops - starts == 60)
                reserve = np.broadcast_to(get("reserved"), after.shape)
                outside = (epoch < starts[:, None]) | (epoch >= stops[:, None])
                assert not np.any(reserve & ~outside)
                best = int(np.argmax([float(row["coverage"]) for row in night]))
                for scope, mask in zip(score.SCOPES, (reserve, outside)):
                    pair = []
                    for when, pred in (("before", np.broadcast_to(base, after.shape)), ("after", after)):
                        key = f"{scope}_{when}"
                        cm = rebuild(pred, truth, mask)
                        np.testing.assert_array_equal(cm, get(key))
                        np.testing.assert_array_equal(cm, [json.loads(r[key]) for r in night])
                        pair.append(cm)
                    night_gains = score.gains(np.stack(pair, axis=1)).mean(axis=-1)
                    risk[scope].append((float(night_gains[best] < 0), float((night_gains < 0).mean())))
        assets.extend([data_file, file.with_suffix(".npz"), file.with_suffix(".json")])
        print(f"Rebuilt all matrices for roster {roster:02d}", flush=True)

    all_counts = folder / "candidate_counts.csv"
    with all_counts.open("w", encoding="utf-8", newline="") as stream:
        for i, roster in enumerate(config["rosters"]):
            with (folder / f"roster_{roster:02d}.csv").open(encoding="utf-8", newline="") as part:
                if i:
                    next(part)
                for line in part:
                    stream.write(line)
    result = score.summary(score.read_candidates(all_counts), config["selection_seed"],
                           config["bootstrap_seed"])
    result["night_level_negative_gain"] = {
        scope: dict(zip(("coverage", "uniform"), np.mean(values, axis=0).tolist()))
        for scope, values in risk.items()
    }
    result_file = folder / "results.json"
    result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    brief = {
        "overall": result["overall"], "night_level_negative_gain": result["night_level_negative_gain"],
        "rosters": len(config["rosters"]), "subjects": 16, "nights": 32,
        "candidate_calibrations": sum(row["candidates"] for row in roster_results),
        "verified_matrices": sum(row["candidates"] for row in roster_results) * 4,
        "mean_gains_pp": {
            scope: {f"{kind}_gain_pp": float(np.mean([row[f"{kind}_gain_pp"] for row in result["roster_subject_results"]
                                                      if row["scope"] == scope]))
                    for kind in ("coverage", "random")}
            for scope in score.SCOPES
        },
    }
    brief_file = folder / "summary.json"
    brief_file.write_text(json.dumps(brief, indent=2) + "\n", encoding="utf-8")
    for source, name in ((result["roster_subject_results"], "per_roster_subject.csv"),
                         (result["subject_results"], "per_subject.csv")):
        with (folder / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(source[0]))
            writer.writeheader()
            writer.writerows({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()} for row in source)
    results = [result_file, brief_file, folder / "per_roster_subject.csv", folder / "per_subject.csv",
               folder / "protocol_lock.json"]
    receipt_file = folder / "verification.json"
    receipt_file.write_text(json.dumps({"checks": "Rebuilt both before/after mask counts from keyed predictions",
                                        "rosters": roster_results, "result_sha256": {p.name: hash_file(p) for p in results}},
                                       indent=2) + "\n", encoding="utf-8")
    package = folder / "whole_night_anchor_C_v01.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in [*assets, *results, receipt_file]:
            archive.write(path, path.name)
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
    (folder / "SHA256SUMS.txt").write_text(f"{hash_file(package)}  {package.name}\n", encoding="ascii")
    print(json.dumps(brief, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
