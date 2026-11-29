"""Verify and package C fits and align the published D counts and predictions."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from prepare_c_input import require
from verify_c_replay import sha


def confusion(person, truth, pred):
    return np.bincount(person * 25 + truth * 5 + pred, minlength=400).reshape(16, 5, 5)


def check_predictions(pred, expected, person, truth):
    require(pred.shape == truth.shape and np.isin(pred, np.arange(5)).all(), "Invalid per-center predictions")
    actual = confusion(person, truth, pred)
    require(np.array_equal(actual, expected), "Per-evaluator counts differ from per-center predictions")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root, out = args.workspace.resolve(), args.output
    handoff = out / "publication"
    handoff.mkdir(exist_ok=True)

    signoff = out / "round3_C_D_signed.json"
    signed = json.loads(signoff.read_text())
    c_path, d_path = (out / f"{who}_ctx{arm}_input.npz" for who, arm in (("C", "kcenter"), ("D", "coverage")))
    for who, path in (("C", c_path), ("D", d_path)):
        require(sha(path) == signed["sha256"]["cache_" + who], f"Input hash mismatch: {who}")
    with np.load(c_path, allow_pickle=False) as c:
        ids, people, person, truth = (c[k] for k in ("sample_id", "subjects", "subject_index", "truth"))
        unit_keys = sorted(zip(c["roster"].tolist(), c["draw"].tolist(), strict=True))
        effective = c["effective_additions"]
    rosters = sorted({r for r, _ in unit_keys})
    require(unit_keys == [(r, d) for r in rosters for d in range(1, 11)] and len(unit_keys) == 260,
            "Training and publication unit grids differ")
    fit_dir = out / "C_fits"
    manifest, pred, counts = [], [], []
    fit_paths = []
    for (r, d), n in zip(unit_keys, effective, strict=True):
        path = fit_dir / f"{r:02d}_{d:02d}_ctxkcenter_k1_seed0.npz"
        model = path.with_suffix(".pt")
        with np.load(path, allow_pickle=False) as z:
            require((z["roster"].item(), z["draw"].item(), z["strategy"].item()) == (r, d, "ctxkcenter")
                    and z["k"].item() == 1 and z["seed"].item() == 0 and not z["balanced"].item()
                    and z["joint_sha256"].item() == sha(signoff)
                    and z["input_sha256"].item() == signed["sha256"]["cache_C"], f"Unverified fit: {path.name}")
            require(z["model_sha256"].item() == sha(model), f"Model hash mismatch: {model.name}")
            prediction, probs = z["pred"], z["probabilities"]
            require(probs.shape == (len(ids), 5) and np.isfinite(probs).all() and (probs >= 0).all()
                    and np.allclose(probs.sum(axis=1), 1) and np.array_equal(prediction, probs.argmax(axis=1)),
                    f"Invalid probabilities: {path.name}")
            counts.append(check_predictions(prediction, z["counts"], person, truth))
            pred.append(prediction)
        manifest.append((r, d, int(n), path.name, sha(path), model.name, sha(model)))
        fit_paths.extend((path, model))
    known_files = {path.name for path in fit_paths}
    require({p.name for p in fit_dir.iterdir() if p.suffix in (".npz", ".pt")} == known_files,
            "Unexpected file in C fit directory")
    print("Verified 260 C fits, 4160 confusion matrices, and all C predictions", flush=True)
    c_counts = handoff / "C_round3_ctxkcenter_counts_seed0.npz"
    c_preds = handoff / "C_round3_ctxkcenter_predictions_seed0.npz"
    np.savez_compressed(c_counts, counts=np.stack(counts).reshape(26, 10, 16, 5, 5),
                        rosters=rosters, draws=np.arange(1, 11), subjects=people,
                        axes="roster,draw,evaluator,truth,predicted",
                        input_sha256=signed["sha256"]["cache_C"])
    np.savez_compressed(c_preds, pred=np.stack(pred).reshape(26, 10, len(ids)),
                        rosters=rosters, draws=np.arange(1, 11), sample_id=ids, truth=truth,
                        subjects=people, subject_index=person, axes="roster,draw,evaluation_center", input_sha256=signed["sha256"]["cache_C"])
    with (handoff / "C_fit_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("roster", "draw", "effective_additions", "fit", "fit_sha256", "model", "model_sha256"))
        writer.writerows(manifest)
    with ZipFile(handoff / "C_round3_ctxkcenter_fits_seed0.zip", "w", ZIP_STORED) as archive:
        for path in fit_paths:
            archive.write(path, path.name)

    d_counts = out / "D_round3_ctxcoverage_counts_seed0.npz"
    d_preds = out / "D_round3_ctxcoverage_predictions_seed0.npz"
    require(sha(d_counts) == "e93c74bd7b1f87c68d8879a70fb139c45f9c01ea326d969cf7726a7865d2248d"
            and sha(d_preds) == "65f413dfd93c25fe5d5170a8707aacb0ba7019bd778e77f7f0c0ecfcc75fa6e2",
            "D release predictions/counts differ from published fingerprints")
    with np.load(d_preds, allow_pickle=False) as dp, np.load(d_counts, allow_pickle=False) as dc:
        require(np.array_equal(dp["sample_id"], ids), "D prediction evaluation IDs differ")
        require(np.array_equal(dp["truth"], truth) and np.array_equal(dp["subject_index"], person), "D evaluation metadata differs")
        require(np.array_equal(dp["rosters"], rosters) and np.array_equal(dc["rosters"], rosters), "D roster order differs")
        d_conf = dc["counts"]
        predictions = dp["pred"]
    require(d_conf.shape == (26, 10, 16, 5, 5) and predictions.shape == (26, 10, len(ids)),
            "D release file axes mismatch")
    for i, j in np.ndindex(26, 10):
        check_predictions(predictions[i, j], d_conf[i, j], person, truth)


if __name__ == "__main__":
    main()
