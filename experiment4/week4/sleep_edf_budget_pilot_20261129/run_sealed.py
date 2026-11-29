"""Score the pre-registered comparison on the original locked Sleep-EDF test split."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from inputs import Inputs, load, locked, read, sha
from run import DRAWS, HERE, Run, csv_out, git, json_out, key_name, npz_out, stages
from selection import epochs

ARMS = (("kcenter", 10), ("coverage", 8))


def compare(matrices, macro):
    base = macro(matrices.sum(axis=-3))
    roster_delta = (base[..., 1] - base[..., 0]).mean(axis=1)
    rng = np.random.default_rng(20261129)
    flat = np.moveaxis(matrices, 3, 0).reshape(16, -1).astype(np.float64)
    boot = []
    for start in range(0, 10000, 64):
        batch = min(64, 10000 - start)
        subject_weight = rng.multinomial(16, np.full(16, 1/16), size=batch)
        score = macro((subject_weight @ flat).reshape(batch, 26, 3, 2, 5, 5))
        roster = rng.integers(26, size=(batch, 26, 1))
        draws = rng.integers(3, size=(batch, 26, 3, 2))
        ids = np.arange(batch)[:, None, None]
        effects = score[ids, roster, draws[..., 1], 1] - score[ids, roster, draws[..., 0], 0]
        boot.extend(effects.mean(axis=(1, 2)))
    low, high = np.percentile(boot, (2.5, 97.5)).tolist()
    return dict(delta_pp=float(roster_delta.mean()), interval_95_pp=[low, high],
                arm_means_pct=base.mean((0, 1)).tolist(), roster_means_pp=roster_delta.tolist(),
                near_performance_at_minus_one_pp=low > -1.0, replicates=len(boot), seed=20261129)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    a.device = "cuda"
    code_commit = git("log", "-1", "--format=%H", "--", Path(__file__).name)
    assert code_commit and not git("diff", code_commit, "--", Path(__file__).name)
    sys.path.insert(0, str(a.root / "experiment3/context_readout_20261129"))
    import train_bigru as trainer
    from analysis import macro

    protocol_path = HERE / "sealed_sleep_edf_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    receipt = json.loads((a.output / "feature_receipt.json").read_text())
    assert receipt["protocol_sha256"] == sha(protocol_path)
    manifests = HERE.parents[2] / "manifests"
    split = read(locked(manifests / "split_subjects.csv", protocol["split_sha256"]))
    subjects = sorted(r["subject_id"] for r in split if r["split"] == "test")
    manifest = {r["record_id"]: r["subject_id"] for r in read(
        locked(manifests / "dataset_manifest.csv", protocol["manifest_sha256"])) if r["subject_id"] in subjects}
    assert sorted(manifest) == sorted(receipt["record_sha256"]) and len(subjects) == 16 and len(manifest) == 31
    historical = a.root / "tmp/github-c-isruc-20261129/experiment4/week4/cd_context_20261129"
    inp = Inputs(a.root, historical, trainer)
    previous = a.root / "output/sleep_edf_budget_pilot_20261129"
    assert inp.files == json.loads((previous / "config.json").read_text())["inputs"]
    assert not set(subjects) & set(inp.eval["subjects"])
    rosters = sorted(inp.anchors)
    assert len(rosters) == 26
    run = Run(a, inp, trainer)
    plan = {(ro, d, arm, b): [] for ro in rosters for d in DRAWS for arm, b in ARMS}
    for row in read(locked(previous / "blocks.csv", protocol["training_blocks_sha256"])):
        key = int(row["roster"]), int(row["draw"]), row["strategy"], int(row["budget"])
        if key in plan:
            assert len(plan[key])+1 == int(row["step"])
            plan[key].append(row)
    for key, blocks in plan.items():
        ro, d, arm, budget = key
        assert len(blocks) == budget, key
        all_blocks = inp.anchors[ro] + blocks
        assert not {row["subject_id"] for row in all_blocks} & set(subjects)
        if arm == "kcenter":
            assert {b["block_id"] for b in blocks} == {b["block_id"] for b in inp.history[key]}
    vr = inp.cache(inp.vr_path, trainer)
    inp.physical_cache(vr)
    del vr
    inp.enable_expansion_features(rosters)
    kc = inp.cache(inp.kc_path, trainer)
    kc_index = {(int(ro), int(d)): i for i, (ro, d, arm) in enumerate(zip(kc["roster"], kc["draw"], kc["strategy"]))
                if arm == "kcenter"}

    x, windows, truth, groups = [], [], [], []
    offset = 0
    for rec, subj in sorted(manifest.items()):
        z = load(locked(a.output / "encoded" / f"{rec}.npz", receipt["record_sha256"][rec]))
        assert z["protocol_sha256"].item() == receipt["protocol_sha256"]
        assert np.isin(z["truth"], np.arange(5)).all()
        x.append(z["x"])
        windows.append(z["windows"] + offset)
        truth.append(z["truth"])
        groups.extend([subjects.index(subj)] * len(z["truth"]))
        offset += len(z["x"])
    x, windows, truth, groups = np.concatenate(x), np.concatenate(windows), np.concatenate(truth), np.asarray(groups)
    assert np.unique(groups).size == 16 and len(truth) == len(windows)
    expected = np.bincount(groups*5+truth, minlength=80).reshape(16, 5)
    json_out(a.output / "config.json", dict(protocol_sha256=sha(protocol_path), scoring_commit=code_commit,
        extractor_sha256=sha(HERE / "extract_sealed.py"), scoring_sha256=sha(Path(__file__)),
        feature_receipt_sha256=sha(a.output / "feature_receipt.json"),
        source_receipt_sha256=sha(a.output / "source_receipt.json"), units=len(plan),
        eval_subjects=len(subjects), eval_records=len(manifest), eval_epochs=len(truth),
        arms=ARMS, training_inputs=inp.files), lock=True)
    lock_sha = sha(a.output / "config.json")
    scores, matrices = [], {}
    checked_development = {}
    with np.load(previous / "counts.npz", allow_pickle=False) as development:
        for key, blocks in plan.items():
            ro, d, arm, budget = key
            tag = key_name(key)
            if arm == "kcenter":
                mask = kc["unit_mask"][kc_index[ro, d]]
                ids = mask[mask >= 0]
                train_x = kc["x"][kc["train_windows"][ids]]
                train_y = kc["train_y"][ids]
                center_positions = kc["train_windows"][ids, 1]
                observed = set(zip(kc["feature_record"][center_positions], kc["feature_epoch"][center_positions]))
                # Verify full supervised-center identity using the frozen plan and scoreable labels.
                keys = sorted(k for b in inp.anchors[ro] + blocks for k in epochs(b))
                assert observed == {k for k, y in zip(keys, inp.labels(keys), strict=True) if y >= 0}
            else:
                train_x, train_y, _ = inp.arrays_for_unit(ro, blocks)
            from hashlib import sha256
            digest = sha256(train_x.tobytes())
            digest.update(train_y.tobytes())
            digest.update(lock_sha.encode())
            identity = dict(config_sha256=lock_sha, input_sha256=digest.hexdigest(), unit=tag,
                            effective_labels=len(train_y) - 1200)
            path = a.output / "fits" / (tag + ".npz")
            first = ro == rosters[0] and d == DRAWS[0]
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    assert all(saved[k].item() == v for k, v in identity.items()), tag
                    count = saved["counts"]
                    if first:
                        checked_development[arm] = bool(saved["dev_replay_exact"].item())
            else:
                model, mean, std = trainer.fit(train_x, train_y, 0, False, run.device)
                if first:
                    ev = inp.eval_features
                    win = np.arange(len(ev)*3).reshape(-1,3)
                    pred, _ = trainer.infer(model, mean, std, ev.reshape(-1,384), win, run.device)
                    dev_count = inp.count(pred)
                    checked_development[arm] = bool(np.array_equal(dev_count, development[tag]))
                    assert checked_development[arm], f"Development replay differs for {tag}"
                pred, _ = trainer.infer(model, mean, std, x, windows, run.device)
                count = np.bincount(groups*25 + truth*5 + pred, minlength=400).reshape(16, 5, 5)
                assert np.array_equal(count.sum(-1), expected)
                npz_out(path, counts=count, dev_replay_exact=checked_development.get(arm, False) if first else False,
                        **identity)
                run.log(event="fitted", unit=tag)
            assert count.shape == (16,5,5) and (count >= 0).all() and np.array_equal(count.sum(-1), expected)
            matrices[tag] = count
            f1 = stages(count)
            scores.append(dict(roster=ro, draw=d, strategy=arm, budget=budget, macro_f1_pp=float(f1.mean()),
                               **dict(zip(("W","N1","N2","N3","REM"), f1)), **identity))
    assert len(scores) == 156 and checked_development == dict.fromkeys(("coverage", "kcenter"), True)
    cube = np.stack([matrices[key_name(k)] for k in plan]).reshape(26, 3, 2, 16, 5, 5)
    report = compare(cube, macro)
    report.update(scope="independent participants in the original sealed Sleep-EDF split", rosters=rosters,
                  arms=ARMS, test_subjects=16, test_nights=31, test_epochs=len(truth), completed=len(scores),
                  developmental_replays_exact=checked_development)
    csv_out(a.output / "units.csv", scores)
    npz_out(a.output / "counts.npz", subjects=subjects, **matrices)
    json_out(a.output / "summary.json", report)
    run.log(event="completed", units=len(scores), test_epochs=len(truth))


if __name__ == "__main__":
    main()
