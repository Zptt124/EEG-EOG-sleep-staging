"""Extend the locked Sleep-EDF development curve to 2 and 5 new blocks."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from inputs import Inputs, sha
from run import ARMS, DRAWS, HERE, Run, block_ids, candidates_for, contrast, csv_out, git, json_out, key_name, npz_out, stages, valid
from selection import composition

BUDGETS = (2, 5)


def scaled_quota(quota, budget):
    counts = {t: q * budget // 10 for t, q in quota.items()}
    ranked = sorted(counts, key=lambda t: (-(quota[t] * budget % 10), t))
    for t in ranked[:budget - sum(counts.values())]:
        counts[t] += 1
    return counts


class BudgetRun(Run):
    def selections(self, name, plan):
        selected = {}
        for key, blocks in sorted(plan.items()):
            valid(self.inp, key, blocks, scaled_quota(self.inp.quotas[key[0]], key[3]))
            selected[key_name(key)] = block_ids(blocks)
        path = self.out / f"{name}_selection_lock.json"
        json_out(path, selected, lock=True)
        return sha(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    a = parser.parse_args()
    a.device = "cuda"
    commit = git("log", "-1", "--format=%H", "--", Path(__file__).name)
    assert commit and not git("diff", commit, "--", Path(__file__).name)
    sys.path.insert(0, str(a.root / "experiment3/context_readout_20261129"))
    import train_bigru as trainer

    inp = Inputs(a.root, a.root / "tmp/github-c-isruc-20261129/experiment4/week4/cd_context_20261129", trainer)
    previous = a.root / "output/sleep_edf_budget_pilot_20261129"
    prior = json.loads((previous / "config.json").read_text())
    assert inp.files == prior["inputs"]
    rosters = sorted(inp.anchors)
    assert len(rosters) == 26 and prior["draws"] == list(DRAWS)
    run = BudgetRun(a, inp, trainer)
    recovered = inp.enable_expansion_features(rosters)
    reference = inp.cache(inp.vr_path, trainer)
    inp.physical_cache(reference)
    del reference
    inp.truth_counts = np.bincount(inp.eval["subject_index"] * 5 + inp.eval["truth"], minlength=80).reshape(16, 5)
    json_out(a.output / "config.json", dict(
        scope="Sleep-EDF development budget extension", code_commit=commit,
        code_sha256={n: sha(HERE / n) for n in ("run_low_budget.py", "run.py", "selection.py", "inputs.py")},
        prior_config=sha(previous / "config.json"), prior_counts=sha(previous / "counts.npz"),
        stage_order=["W", "N1", "N2", "N3", "REM"], budgets=BUDGETS, rosters=rosters, draws=list(DRAWS),
        selection_seeds=prior["selection_seeds"], quota_rounding="largest remainder, early/mid/late ties",
        quotas={r: {b: scaled_quota(inp.quotas[r], b) for b in BUDGETS} for r in rosters},
        k=1, epochs=30, head_seed=0, frozen_recovered_keys=recovered, inputs=inp.files), lock=True)
    plan = {}
    for roster in rosters:
        candidate = candidates_for(inp, roster)
        candidate.prepare_distances()
        for budget in BUDGETS:
            quota = scaled_quota(inp.quotas[roster], budget)
            for draw in DRAWS:
                for arm in ARMS:
                    plan[roster, draw, arm, budget] = (candidate.random(draw, quota) if arm == "random"
                                                        else candidate.greedy(draw, quota, arm))
        run.log(event="selections_prepared", roster=roster)
    assert len(plan) == 468
    run.selections("low_budget", plan)
    if a.prepare_only:
        return
    run.execute("low_budget", plan)

    units, blocks, counts, scores = [], [], {}, {}
    for key, selected in sorted(plan.items()):
        ro, draw, strategy, budget = key
        matrix, effective, digest = run.results[key]
        identity = dict(roster=ro, draw=draw, strategy=strategy, budget=budget)
        f1 = stages(matrix)
        scores[key] = float(f1.mean())
        counts[key_name(key)] = matrix
        units.append(dict(**identity, macro_f1_pp=scores[key], attempted_labels=60*budget,
                          effective_labels=effective, **composition(selected, inp.anchors[ro]),
                          **dict(zip(("W", "N1", "N2", "N3", "REM"), f1)), input_sha256=digest))
        for step, block in enumerate(selected, 1):
            blocks.append(dict(**identity, step=step, **{k: block[k] for k in
                ("record_id", "subject_id", "first_epoch", "last_epoch", "block_id", "night_third")}))
    prior_scores = {}
    with (previous / "units.csv").open(newline="", encoding="utf-8") as stream:
        import csv
        for r in csv.DictReader(stream):
            prior_scores[int(r["roster"]), int(r["draw"]), r["strategy"], int(r["budget"])] = float(r["macro_f1_pp"])
    scores.update(prior_scores)
    comparisons = {b: {
        "V_minus_kcenter_same_budget": contrast(scores, rosters, ("coverage", b), ("kcenter", b)),
        "V_minus_random_same_budget": contrast(scores, rosters, ("coverage", b), ("random", b)),
        "V_minus_kcenter_10": contrast(scores, rosters, ("coverage", b), ("kcenter", 10)),
    } for b in BUDGETS}
    budget_rows = []
    for b in BUDGETS:
        for arm in ARMS:
            group = [r for r in units if r["strategy"] == arm and r["budget"] == b]
            assert len(group) == 78
            budget_rows.append(dict(budget=b, strategy=arm, units=len(group), **{
                field: float(np.mean([r[field] for r in group])) for field in (
                    "macro_f1_pp", "effective_labels", "subjects", "W", "N1", "N2", "N3", "REM")}))
    csv_out(a.output / "budget.csv", budget_rows)
    csv_out(a.output / "units.csv", units)
    csv_out(a.output / "blocks.csv", blocks)
    npz_out(a.output / "counts.npz", subjects=inp.eval["subjects"], **counts)
    json_out(a.output / "summary.json", dict(planned=468, completed=len(run.results), comparisons=comparisons))
    run.log(event="completed", planned=468, completed=len(run.results))


if __name__ == "__main__":
    main()
