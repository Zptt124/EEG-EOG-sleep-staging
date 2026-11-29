"""Run the two optional gradient arms against the published Sleep-EDF pilot."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from inputs import Inputs, sha
from run import DRAWS, HERE, Run, candidates_for, contrast, csv_out, git, json_out, key_name, npz_out, stages
from selection import composition

BASELINE_COMMIT = "e39848df10aa83b8da5c2ba51ffa2de173c7ffd7"
BASELINES = ("coverage", "kcenter")
ADDITIONS = ("gradient", "coverage_gradient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.device = "cuda"
    code_commit = git("log", "-1", "--format=%H", "--", Path(__file__).name)
    assert code_commit and not git("diff", code_commit, "--", Path(__file__).name), "Commit the locked launcher first"
    assert torch.cuda.is_available()

    sys.path.insert(0, str(args.root / "experiment3/context_readout_20261129"))
    import train_bigru as trainer

    inp = Inputs(args.root, args.root / "tmp/github-c-isruc-20261129/experiment4/week4/cd_context_20261129", trainer)
    previous = args.root / "output/sleep_edf_budget_pilot_20261129"
    pilot_config = json.loads((previous / "config.json").read_text(encoding="utf-8"))
    pilot_summary = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
    assert pilot_summary["matched"]["success"] == 18
    assert inp.files == pilot_config["inputs"], "Pilot inputs changed"
    pilot = pilot_config["rosters"]
    assert pilot == [10, 13, 15, 17, 19, 27] and pilot_config["draws"] == list(DRAWS)
    run = Run(args, inp, trainer)
    json_out(args.output / "config.json", dict(
        scope="single-operator development gradient ablation",
        commit=code_commit, baseline_commit=BASELINE_COMMIT,
        code_sha256={name: sha(HERE / name) for name in ("run_gradient.py", "run.py", "inputs.py", "selection.py")},
        baseline_config_sha256=sha(previous / "config.json"),
        baseline_counts_sha256=sha(previous / "counts.npz"), inputs=inp.files,
        rosters=pilot, draws=list(DRAWS), stage_order=["W", "N1", "N2", "N3", "REM"], budget=10,
        k=1, epochs=30, head_seed=0, projection=dict(seed=20261201, dimension=32, distribution="Gaussian"),
        top3_seed=2026120101, v_shortlist=10, baseline_arms=list(BASELINES), new_arms=list(ADDITIONS),
        advance_rule=dict(mean_improvement_over=list((*BASELINES, "gradient")),
                          required_positive_rosters_vs_v=4)), lock=True)

    archived_keys = [(ro, d, arm, 10) for ro in pilot for d in DRAWS for arm in BASELINES]
    run.results.update(inp.historical_counts(trainer, archived_keys))
    with np.load(previous / "counts.npz", allow_pickle=False) as source:
        assert np.array_equal(source["subjects"], inp.eval["subjects"])
        for key in archived_keys:
            assert np.array_equal(source[key_name(key)], run.results[key][0]), key
    run.log(event="baselines_verified", units=len(archived_keys))
    sys.path.insert(0, str(inp.linear))
    from train import fit as linear_fit

    new = {}
    for ro in pilot:
        candidate = candidates_for(inp, ro)
        candidate.prepare_distances()
        moments = candidate.gradient_moments(linear_fit, inp.labels(candidate.anchor_keys))
        for d in DRAWS:
            for arm in ADDITIONS:
                new[ro, d, arm, 10] = candidate.greedy(d, inp.quotas[ro], arm, moments)
        run.log(event="selections_prepared", roster=ro)
    run.selections("gradient", new)
    run.execute("gradient", new)

    plan = {**{key: inp.history[key] for key in archived_keys}, **new}
    assert len(plan) == len(run.results) == 72
    units, selections, counts, scores = [], [], {}, {}
    for key, blocks in sorted(plan.items()):
        roster, draw, strategy, budget = key
        matrix, effective, digest = run.results[key]
        counts[key_name(key)] = matrix
        f1 = stages(matrix)
        scores[key] = float(f1.mean())
        unit = dict(roster=roster, draw=draw, strategy=strategy, budget=budget)
        units.append(dict(**unit, source="new" if key in new else "archived",
                          attempted_labels=600, effective_labels=effective,
                          **composition(blocks, inp.anchors[roster]), input_sha256=digest,
                          macro_f1_pp=scores[key], **dict(zip(("W", "N1", "N2", "N3", "REM"), f1))))
        for step, block in enumerate(blocks, 1):
            selections.append(dict(**unit, step=step, **{k: block[k] for k in
                ("record_id", "subject_id", "first_epoch", "last_epoch", "block_id", "night_third")}))
    comparisons = {arm: contrast(scores, pilot, ("coverage_gradient", 10), (arm, 10))
                   for arm in (*BASELINES, "gradient")}
    positive_v = sum(s["mean_delta_pp"] > 0 for s in comparisons["coverage"]["rosters"].values())
    report = dict(planned_new=36, completed_new=len(new), historical_comparators=len(archived_keys),
                  contrasts=comparisons, positive_rosters_vs_v=positive_v, advance=(
                      positive_v >= 4 and all(c["paired_units"] == 18 and c["mean_delta_pp"] > 0
                                              for c in comparisons.values())))
    means = []
    for arm in (*BASELINES, *ADDITIONS):
        observed = [r for r in units if r["strategy"] == arm]
        means.append(dict(strategy=arm, units=len(observed), **{
            field: float(np.mean([r[field] for r in observed]))
            for field in ("macro_f1_pp", "W", "N1", "N2", "N3", "REM")}))
    csv_out(args.output / "gradient.csv", means)
    csv_out(args.output / "units.csv", units)
    csv_out(args.output / "blocks.csv", selections)
    npz_out(args.output / "counts.npz", subjects=inp.eval["subjects"], **counts)
    json_out(args.output / "summary.json", report)
    run.log(event="completed", new=len(new), archived=len(archived_keys), advance=report["advance"])


if __name__ == "__main__":
    main()
