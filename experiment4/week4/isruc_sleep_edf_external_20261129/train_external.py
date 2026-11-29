"""Freeze the four archived Sleep-EDF K1 training arms for ISRUC evaluation."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PILOT = ROOT / "tmp/github-c-sleep-edf-budget-pilot-20261129"
HISTORY = ROOT / "tmp/github-c-isruc-20261129"
CODE = PILOT / "experiment4/week4/sleep_edf_budget_pilot_20261129"
sys.path[:0] = [str(CODE), str(ROOT / "experiment3/context_readout_20261129")]
from inputs import Inputs, load, read, sha
from run import git, json_out, key_name, npz_out
import train_bigru as trainer

BASE = ROOT / "output/sleep_edf_budget_pilot_20261129"
LOW = ROOT / "output/sleep_edf_low_budget_20261129"
ISRUC = ROOT / "output/isruc_c_20261129"
INDEX = ISRUC / "formal/prepared/evaluation_index.csv"
FEATURES = ISRUC / "features"
ARMS = (("coverage", 8), ("kcenter", 8), ("kcenter", 10), ("coverage", 5))
STAGES = ("W", "N1", "N2", "N3", "REM")
ROLES = ("main_evaluation", "small_range_evaluation")


def log(event, **fields):
    from datetime import datetime
    line = json.dumps(dict(time=datetime.now().astimezone().isoformat(), event=event, **fields))
    with (OUT / "run.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def read_json(path):
    return json.loads(path.read_bytes())


def stage_training():
    log("preparing")
    device = trainer.configure("cuda")
    assert torch.cuda.is_available()
    inp = Inputs(ROOT, HISTORY / "experiment4/week4/cd_context_20261129", trainer)
    assert inp.files == read_json(BASE / "config.json")["inputs"] == read_json(LOW / "config.json")["inputs"]
    assert read_json(BASE / "config.json")["torch"] == str(torch.__version__)
    rosters = sorted(inp.anchors)
    assert len(rosters) == 26
    plan = {(r, d, a, b): [] for r in rosters for d in (1, 2, 3) for a, b in ARMS}
    tags = {key_name(k): k for k in plan}
    first = [(rosters[0], 1, a, b) for a, b in ARMS]
    lock8 = (read_json(BASE / "budget_selection_lock.json")
             | read_json(BASE / "expanded_budget_selection_lock.json"))
    lock5 = read_json(LOW / "low_budget_selection_lock.json")
    fits_source = {}
    for p in (BASE, LOW):
        counts = load(p / "counts.npz")
        for row in read(p / "blocks.csv"):
            key = int(row["roster"]), int(row["draw"]), row["strategy"], int(row["budget"])
            if key in plan:
                blocks = plan[key]
                assert len(blocks) + 1 == int(row["step"])
                blocks.append(row)
        for row in read(p / "units.csv"):
            key = int(row["roster"]), int(row["draw"]), row["strategy"], int(row["budget"])
            if key in plan:
                tag = key_name(key)
                assert key not in fits_source and tag in counts and row.get("status", "complete") == "complete"
                fits_source[key] = counts[tag], int(row["effective_labels"])
    assert set(fits_source) == set(plan)
    for key, blocks in plan.items():
        r, _, _, b = key
        assert len(blocks) == b
        wanted = ([row["block_id"] for row in inp.history[key]] if b == 10
                  else (lock8 if b == 8 else lock5)[key_name(key)])
        assert [row["block_id"] for row in blocks] == wanted
        for row in blocks:
            candidate = inp.candidates[r][row["block_id"]]
            assert all(row[f] == str(candidate[f]) for f in (
                "block_id", "record_id", "subject_id", "first_epoch", "last_epoch", "night_third"))

    eval_receipt = read_json(INDEX.with_name("fit_input_receipt.json"))
    extract = read_json(FEATURES / "extraction_receipt.json")
    replay = FEATURES / "local_replay_9_receipt.json"
    replay_receipt = read_json(replay)
    assert replay_receipt["passed"] and len(replay_receipt["samples"]) == 9
    assert extract["checkpoint_sha256"] == replay_receipt["checkpoint_sha256"]
    assert sha(FEATURES / "extraction_receipt.json") == replay_receipt["source_receipt_sha256"]
    assert sha(FEATURES / "run_parameters.json") == extract["deliverable_sha256"]["run_parameters.json"]
    assert extract["feature_order"] == ["EEG:192", "EOG:192"] and extract["feature_dtype"] == "float32"
    assert sha(INDEX) == eval_receipt["evaluation_index_sha256"]
    manifest = FEATURES / "feature_manifest.csv"
    assert sha(manifest) == extract["deliverable_sha256"][manifest.name] == eval_receipt["feature_manifest_sha256"]
    assert sha(ISRUC / "b_release/SHA256SUMS.txt") == extract["source_index_sha256"]
    ref_path = FEATURES / "replay_9_reference.npy"
    ref_manifest = FEATURES / "replay_9_manifest.csv"
    for p in (ref_path, ref_manifest):
        assert sha(p) == extract["deliverable_sha256"][p.name]
    reference = np.load(ref_path, allow_pickle=False)
    meta = {r["record_id"]: r for r in read(manifest)}
    for r, vector, result in zip(read(ref_manifest), reference, replay_receipt["samples"], strict=True):
        night, epoch = r["record_id"], int(r["epoch_index"])
        assert (night, epoch) == (result["record_id"], result["epoch_index"])
        f = FEATURES / "night_features" / (night + ".npy")
        assert sha(f) == meta[night]["features_sha256"]
        assert sha256(vector.tobytes()).hexdigest() == r["reference_sha256"]
        np.testing.assert_array_equal(np.load(f, allow_pickle=False, mmap_mode="r")[epoch], vector)
    index = read(INDEX)
    n = {role: len({r["record_id"] for r in index if r["role"] == role}) for role in ROLES}
    sizes = {role: sum(r["role"] == role for r in index) for role in ROLES}
    assert list(n.values()) == [41, 17] and list(sizes.values()) == [36197, 15381] and len(index) == sum(sizes.values())
    assert len({r["sample_id"] for r in index}) == len(index)
    historical_scores = ISRUC / "formal/publication/main_table.md"
    from subprocess import check_output
    source_paths = [BASE / f for f in ("config.json", "expansion_config.json", "blocks.csv",
                    "units.csv", "counts.npz", "budget_selection_lock.json", "expanded_budget_selection_lock.json")]
    source_paths += [LOW / f for f in ("config.json", "blocks.csv", "units.csv",
                     "counts.npz", "low_budget_selection_lock.json")]
    source_paths += [Path(__file__), CODE / "inputs.py", CODE / "run.py", CODE / "selection.py",
                     INDEX, INDEX.with_name("fit_input_receipt.json"), manifest, replay, ref_path, ref_manifest,
                     FEATURES / "extraction_receipt.json", FEATURES / "run_parameters.json", historical_scores]
    config = dict(arms=ARMS, rosters=rosters, draws=[1, 2, 3], units=sorted(tags), stage_order=STAGES,
                  training_dataset="Sleep-EDF", evaluation_dataset="ISRUC-I", prior_ISRUC_summary_seen=True,
                  head_seed=0, context_radius=1, epochs=30, balanced=False, device="cuda",
                  torch=str(torch.__version__), numpy=np.__version__, evaluation_nights=n, evaluation_centers=sizes,
                  weights_frozen_before_ISRUC_scoring=True, feature_checkpoint=extract["checkpoint_sha256"],
                  source_revisions=read_json(OUT / "source_revisions.json"),
                  source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_paths},
                  sleep_edf_inputs=inp.files, selected_blocks={key_name(k): [b["block_id"] for b in v]
                                                               for k, v in plan.items()},
                  statistics=dict(seed=20261129, bit_generator="PCG64", replicates=10000, margin_pp=-1,
                                  contrasts=["8V-10k", "8V-8k", "5V-10k"]),
                  cohort_note="Reused external evaluation cohort with previously observed aggregate scores.")
    json_out(OUT / "config.json", config, lock=True)
    config_sha = sha(OUT / "config.json")
    log("configuration_locked", units=len(plan), replay_centers=9, evaluation_centers=sizes)
    reference = inp.cache(inp.vr_path, trainer)
    inp.physical_cache(reference)
    del reference
    inp.enable_expansion_features(rosters)
    kc = inp.cache(inp.kc_path, trainer)
    kc_rows = {(int(r), int(d)): i for i, (r, d, a) in enumerate(zip(
        kc["roster"], kc["draw"], kc["strategy"], strict=True)) if a == "kcenter"}
    weights = OUT / "weights"
    weights.mkdir(exist_ok=True)
    receipts = weights / "receipts"
    receipts.mkdir(exist_ok=True)
    all_units = first + [k for k in plan if k not in first]
    completed = {}
    for key in all_units:
        tick = perf_counter()
        ro, d, a, b = key
        tag = key_name(key)
        x, y, centers = inp.arrays_for_unit(ro, plan[key])
        if b == 10:
            ids = kc["unit_mask"][kc_rows[ro, d]]
            ids = ids[ids >= 0]
            windows = kc["train_windows"][ids]
            pos = windows[:, 1]
            assert centers == list(zip(kc["feature_record"][pos], kc["feature_epoch"][pos], strict=True))
            assert np.array_equal(y, kc["train_y"][ids])
            x = kc["x"][windows]
        expected, effective = fits_source[key]
        assert len(y) == effective + 1200, (tag, len(y), effective)
        h = sha256(x.tobytes())
        h.update(y.tobytes())
        receipt = dict(unit=tag, config_sha256=config_sha, training_sha256=h.hexdigest(),
                       effective_additions=effective, training_centers=len(y))
        path = weights / (tag + ".pt")
        receipt_path = receipts / (tag + ".json")
        if receipt_path.exists():
            provenance = read_json(receipt_path)
            assert all(provenance[k] == v for k, v in receipt.items()) and provenance["sha256"] == sha(path)
            assert key not in first or provenance["development_replay_exact"]
            completed[tag] = provenance
            continue
        model, mean, std = trainer.fit(x, y, 0, False, device)
        torch.cuda.synchronize()
        fit_seconds = perf_counter() - tick
        exact = None
        if key in first:
            ev = inp.eval_features
            win = np.arange(len(ev) * 3).reshape(-1, 3)
            pred, _ = trainer.infer(model, mean, std, ev.reshape(-1, 384), win, device)
            observed = inp.count(pred)
            exact = bool(np.array_equal(observed, expected))
            log("development_replay", unit=tag, exact=exact, fit_seconds=round(fit_seconds, 3),
                max_delta=int(np.abs(observed - expected).max()))
            assert exact, f"Development replay differs for {tag}"
        temp = path.with_suffix(".partial")
        torch.save(dict(model=model.state_dict(), mean=torch.from_numpy(mean), std=torch.from_numpy(std)), temp)
        temp.replace(path)
        receipt.update(sha256=sha(path), development_replay_exact=exact, fit_seconds=round(fit_seconds, 3))
        json_out(receipt_path, receipt, lock=True)
        completed[tag] = receipt
        log("weight_frozen", unit=tag, completed=len(completed), total=len(plan),
            seconds=round(perf_counter() - tick, 3))
    assert len(completed) == 312
    json_out(OUT / "frozen_weights.json", dict(config_sha256=config_sha, weights=completed), lock=True)
    log("all_weights_frozen", completed=len(completed))


if __name__ == "__main__":
    stage_training()
