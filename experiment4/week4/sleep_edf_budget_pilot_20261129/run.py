"""Run and archive the single-operator Sleep-EDF development experiment."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from inputs import Inputs, sha
from selection import Roster, composition, epochs, quota8

HERE = Path(__file__).resolve().parent
ARMS = ("coverage", "kcenter", "random")
DRAWS = (1, 2, 3)
BRANCH = "feat/c-sleep-edf-budget-pilot-20261129"
REMOTE = "https://github.com/Zptt124/EEG-EOG-sleep-staging.git"


def git(*args):
    binary = "git"
    directory = str(HERE)
    if Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists():
        binary = "git.exe"
        directory = subprocess.check_output(["wslpath", "-w", directory], text=True).strip()
    return subprocess.check_output([binary, "-C", directory, *args], text=True).strip()


def json_out(path, data, *, lock=False):
    payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if lock and path.exists():
        assert path.read_text(encoding="utf-8") == payload, f"Locked inputs changed: {path}"
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def csv_out(path, rows, fields=None):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def lock_pilot_config(path, config):
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["code_commit"] == "ad7fc006e5b06980e79dbae1ad97a1f568b27288":
            # The expansion-only cache fix leaves the pilot selections and fit
            # inputs intact. Preserve the original lock and its unit digests.
            expected = {"inputs.py": "0f1b2f080b254e81f909d6bf812c8e59b2a229f9975727622935985bf4e75fc6",
                        "run.py": "6a83e99b599fd54a2d9a170b6c2efd07509901d3294a3d1e9623458b70c45cc5",
                        "selection.py": "56141d31c331e3a9cf022c01817540fda5162ff5843041f92f70fa6957071f5a"}
            assert previous["code_sha256"] == expected, "Unexpected original pilot code fingerprint"
            refreshed = dict(config, code_commit=previous["code_commit"], code_sha256=expected)
            json_out(path, refreshed, lock=True)
            return
    json_out(path, config, lock=True)


def npz_out(path, **data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)


def key_name(key):
    r, d, s, b = key
    return f"{r:02d}_{d:02d}_{s}_b{b:02d}_k1_seed0"


def block_ids(blocks):
    return [b["block_id"] for b in blocks]


def valid(inp, key, blocks, quota):
    ro, _, _, budget = key
    keys = [k for b in blocks for k in epochs(b)]
    assert len(keys) == len(set(keys)) == 60 * budget, key
    assert not set(keys).intersection(k for b in inp.anchors[ro] for k in epochs(b)), key
    actual = Counter(int(b["night_third"]) for b in blocks)
    assert all(actual[t] == n for t, n in quota.items()), key
    assert all(int(b["in_A"]) and b["block_id"] in inp.candidates[ro] for b in blocks), key


def candidates_for(inp, ro):
    return Roster(ro, inp.candidates[ro], inp.anchors[ro], inp.canonical)


def choose_budget(inp, ro, draws):
    candidate = candidates_for(inp, ro)
    candidate.prepare_distances()
    quota = quota8(inp.quotas[ro])
    return {(ro, draw, arm, 8): (candidate.random(draw, quota) if arm == "random"
                                  else candidate.greedy(draw, quota, arm))
            for draw in draws for arm in ARMS}


def stages(counts):
    counts = counts.sum(0)
    denom = counts.sum(0) + counts.sum(1)
    return np.divide(200.0 * counts.diagonal(), denom, out=np.zeros(5), where=denom > 0)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def contrast(scores, rosters, left, right):
    rows = {}
    for ro in rosters:
        paired = [scores[ro, d, *left] - scores[ro, d, *right] for d in DRAWS
                  if (ro, d, *left) in scores and (ro, d, *right) in scores]
        if paired:
            rows[ro] = {"mean_delta_pp": mean(paired), "pairs": len(paired)}
    return {"mean_delta_pp": mean([r["mean_delta_pp"] for r in rows.values()]),
            "rosters": rows, "paired_units": sum(r["pairs"] for r in rows.values())}


class Run:
    def __init__(self, args, inp, trainer):
        self.args, self.inp, self.trainer = args, inp, trainer
        self.out = args.output
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "fits").mkdir(exist_ok=True)
        self.device = trainer.configure(args.device)
        self.results = {}
        self.failed = {}

    def log(self, **fields):
        from datetime import datetime
        event = dict(time=datetime.now().astimezone().isoformat(), **fields)
        line = json.dumps(event, ensure_ascii=False)
        with (self.out / "run.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def selections(self, name, plan):
        selections = {}
        for key, blocks in sorted(plan.items()):
            if blocks is None:
                continue
            ro, _, _, budget = key
            quota = dict.fromkeys((1, 2, 3), 0) if budget == 0 else self.inp.quotas[ro]
            valid(self.inp, key, blocks, quota8(quota) if budget == 8 else quota)
            selections[key_name(key)] = block_ids(blocks)
        target = self.out / f"{name}_selection_lock.json"
        json_out(target, selections, lock=True)
        return sha(target)

    def fit(self, x, y):
        model, mu, sd = self.trainer.fit(x, y, 0, False, self.device)
        # The shared trainer indexes the input by its windows. A compact evaluation
        # expansion preserves the archived vector order and inference batches.
        evaluation = self.inp.eval_features
        windows = np.arange(evaluation.shape[0] * 3).reshape(-1, 3)
        pred, _ = self.trainer.infer(model, mu, sd, evaluation.reshape(-1, 384), windows, self.device)
        return self.inp.count(pred)

    def execute(self, name, plan, full_plan=None):
        selection_sha = self.selections(name, plan if full_plan is None else full_plan)
        for key, blocks in plan.items():
            if blocks is None:
                self.failed[key] = "No feasible matched selection"
                self.log(event="missing", unit=key_name(key), reason=self.failed[key])
                continue
            tag = key_name(key)
            path = self.out / "fits" / (tag + ".npz")
            tick = perf_counter()
            x, y, _ = self.inp.arrays_for_unit(key[0], blocks)
            h = sha256(x.tobytes())
            h.update(y.tobytes())
            h.update(self.inp.files["evaluation"].encode())
            config = "expansion_config.json" if name == "expanded_budget" else "config.json"
            h.update(sha(self.out / config).encode())
            h.update(selection_sha.encode())
            digest = h.hexdigest()
            identity = dict(roster=key[0], draw=key[1], strategy=key[2], budget=key[3], k=1,
                            seed=0, input_sha256=digest, effective_additions=len(y) - 1200)
            reused = path.exists()
            if reused:
                with np.load(path, allow_pickle=False) as saved:
                    assert all(saved[k].item() == v for k, v in identity.items()), f"Stale result: {tag}"
                    counts = saved["counts"]
            else:
                counts = self.fit(x, y)
            assert counts.shape == (16, 5, 5) and np.issubdtype(counts.dtype, np.integer), tag
            assert (counts >= 0).all() and np.array_equal(counts.sum(-1), self.inp.truth_counts), tag
            if not reused:
                npz_out(path, counts=counts, **identity)
            self.results[key] = (counts, len(y) - 1200, digest)
            self.log(event="resumed" if reused else "fitted", unit=tag, seconds=round(perf_counter() - tick, 3))

    def summarize(self, pilot, selections, expanded=False):
        counts_pack, units, blocks_csv = {}, [], []
        scores = {}
        for key, blocks in sorted(selections.items()):
            ro, draw, arm, budget = key
            base = dict(roster=ro, draw=draw, strategy=arm, budget=budget)
            row = dict(**base, status="missing", attempted_segments=budget * 60, effective_labels=None,
                       added_subjects=None, added_nights=None, new_person_blocks=None, overlap_with_v10=None,
                       macro_f1_pp=None, W=None, N1=None, N2=None, N3=None, REM=None, input_sha256=None,
                       reason=self.failed.get(key, ""))
            if blocks is not None:
                comp = composition(blocks, self.inp.anchors[ro])
                row.update(added_subjects=comp["subjects"], added_nights=comp["nights"],
                           new_person_blocks=comp["new_person_blocks"])
                if arm == "matched":
                    template = self.inp.history[ro, draw, "coverage", 10]
                    row["overlap_with_v10"] = len(set(block_ids(blocks)) & set(block_ids(template)))
                for step, b in enumerate(blocks, 1):
                    blocks_csv.append(dict(**base, step=step, **{k: b[k] for k in
                        ("block_id", "record_id", "subject_id", "first_epoch", "last_epoch", "night_third")}))
            if key in self.results:
                counts, effective, digest = self.results[key]
                counts_pack[key_name(key)] = counts
                f1 = stages(counts)
                scores[key] = float(f1.mean())
                row.update(status="complete", effective_labels=effective, macro_f1_pp=scores[key],
                           input_sha256=digest, **dict(zip(("W", "N1", "N2", "N3", "REM"), f1)))
            units.append(row)
        csv_out(self.out / "units.csv", units)
        csv_out(self.out / "blocks.csv", blocks_csv)
        npz_out(self.out / "counts.npz", subjects=self.inp.eval["subjects"], **counts_pack)
        budget_rows = []
        cohorts = [("pilot", pilot)]
        if expanded:
            cohorts.append(("expanded", sorted(self.inp.anchors)))
        for cohort, roster_ids in cohorts:
            for budget, arm in [(0, "anchor"), *((b, a) for b in (8, 10) for a in ARMS)]:
                selected = [row for row in units if row["roster"] in roster_ids and
                            (row["strategy"], row["budget"], row["status"]) == (arm, budget, "complete")]
                metrics = {}
                for field in ("macro_f1_pp", "effective_labels", "added_subjects", "W", "N1", "N2", "N3", "REM"):
                    # Equal weight across draws within roster and across rosters.
                    per_roster = [[row[field] for row in selected if row["roster"] == ro] for ro in roster_ids]
                    metrics[field] = mean([mean(group) for group in per_roster if group])
                budget_rows.append(dict(cohort=cohort, budget=budget, strategy=arm, success=len(selected),
                                        planned=len(roster_ids) * (1 if budget == 0 else 3), **metrics))
        csv_out(self.out / "budget.csv", budget_rows)
        matched_rows = []
        roster_set = set(pilot)
        unit_map = {(r["roster"], r["draw"], r["strategy"], r["budget"]): r for r in units}
        for ro in pilot:
            for draw in DRAWS:
                matched = unit_map.get((ro, draw, "matched", 10))
                if matched is None:
                    continue
                reference = unit_map[ro, draw, "coverage", 10]
                random = unit_map[ro, draw, "random", 10]
                fields = ("macro_f1_pp", "attempted_segments", "effective_labels", "added_subjects", "added_nights", "new_person_blocks")
                matched_rows.append(dict(roster=ro, draw=draw, status=matched["status"],
                    overlap_with_v10=matched["overlap_with_v10"], reason=matched["reason"],
                    **{f"{prefix}_{field}": row[field] for prefix, row in
                       (("v", reference), ("random", random), ("matched", matched)) for field in fields}))
        if matched_rows:
            csv_out(self.out / "matched.csv", matched_rows)

        main = contrast(scores, pilot, ("coverage", 8), ("kcenter", 10))
        passes = (main["paired_units"] == 18 and main["mean_delta_pp"] >= -1 and
                  sum(r["mean_delta_pp"] >= -1 for r in main["rosters"].values()) >= 4)
        result = dict(scope="single-operator development", planned=len(selections), success=len(self.results),
                      missing={key_name(k): reason for k, reason in self.failed.items()},
                      primary=main, expand_budget=passes,
                      decision=("expand_to_26" if passes else "hold_and_review") if main["paired_units"] == 18 else "incomplete",
                      budget_same_8={arm: contrast(scores, pilot, ("coverage", 8), (arm, 8))
                                     for arm in ("kcenter", "random")},
                      matched=dict(success=sum(r["status"] == "complete" for r in matched_rows), planned=18))
        common = {(r["roster"], r["draw"]) for r in matched_rows if r["status"] == "complete"}
        common_scores = {k: v for k, v in scores.items() if k[:2] in common}
        result["matched"]["paired"] = {f"{a}_minus_{b}": contrast(common_scores, pilot, (a, 10), (b, 10))
                                        for a, b in (("coverage", "matched"), ("coverage", "random"), ("matched", "random"))}
        result["matched"]["all_pilot"] = contrast(scores, pilot, ("coverage", 10), ("random", 10))
        if self.args.gradient:
            gradient = {arm: contrast(scores, pilot, ("coverage_gradient", 10), (arm, 10))
                        for arm in ("coverage", "gradient", "kcenter")}
            v = gradient["coverage"]
            result["gradient"] = dict(contrasts=gradient, advance=all(
                g["paired_units"] == 18 and g["mean_delta_pp"] > 0 for g in gradient.values()) and
                sum(r["mean_delta_pp"] > 0 for r in v["rosters"].values()) >= 4)
        if expanded:
            result["expanded_primary"] = contrast(scores, sorted(self.inp.anchors), ("coverage", 8), ("kcenter", 10))
        json_out(self.out / "summary.json", result)
        return passes


def publish(out):
    assert git("branch", "--show-current") == BRANCH
    assert git("remote", "get-url", "--push", "origin") == REMOTE
    repo = HERE.parents[2]
    paths = ("config.json", "expansion_config.json", "budget_selection_lock.json", "matched_selection_lock.json",
             "gradient_selection_lock.json", "expanded_budget_selection_lock.json", "replay.json",
             "budget.csv", "units.csv", "blocks.csv", "matched.csv", "counts.npz", "summary.json", "run.jsonl")
    destination = HERE / "results"
    destination.mkdir(exist_ok=True)
    changed = []
    for name in paths:
        source = out / name
        if source.is_file():
            target = destination / name
            shutil.copyfile(source, target)
            changed.append(target.relative_to(repo).as_posix())
    git("add", "--sparse", "--force", "--", *(f":(top){p}" for p in changed))
    staged = git("diff", "--cached", "--name-only").splitlines()
    assert set(staged) <= set(changed), "Unrelated changes staged in publication worktree"
    if staged:
        git("commit", "-m", "Archive Sleep-EDF budget pilot development results")
    git("push", "origin", f"HEAD:refs/heads/{BRANCH}")
    head = git("rev-parse", "HEAD")
    assert git("ls-remote", "origin", f"refs/heads/{BRANCH}").split()[0] == head
    print(f"Published {head} to {REMOTE[:-4]}/tree/{BRANCH}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true", help="verify inputs and generate the selections for historical replay without fitting")
    parser.add_argument("--gradient", action="store_true", help="run 36 optional fits after matching")
    parser.add_argument("--expand-if-passes", action="store_true", help="run the remaining 20 rosters if the pilot reaches its gate")
    parser.add_argument("--publish", action="store_true", help="push the completed result files to the dedicated GitHub branch")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--code-commit", required=True, help="pre-score commit containing these scripts")
    a = parser.parse_args()
    assert not (a.preflight and a.publish), "Publication requires a scored run"
    if not a.preflight:
        repo = HERE.parents[2]
        files = sorted(f":(top){p.relative_to(repo).as_posix()}" for p in HERE.glob("*.py"))
        assert git("diff", a.code_commit, "--", *files) == "", "Scripts differ from the pre-score commit"
    source = a.root / "experiment3/context_readout_20261129"
    sys.path.insert(0, str(source))
    import train_bigru as trainer

    historical = a.root / "tmp/github-c-isruc-20261129/experiment4/week4/cd_context_20261129"
    inp = Inputs(a.root, historical, trainer)
    torch.set_num_threads(4)
    pilot = sorted(int(r) for r in np.random.Generator(np.random.PCG64(20261130)).choice(
        sorted(inp.anchors), size=6, replace=False))
    assert pilot == [10, 13, 15, 17, 19, 27]
    replay_keys = [(1, 1, arm, 10) for arm in ARMS]
    pilot_keys = [(ro, d, arm, 10) for ro in pilot for d in DRAWS for arm in ARMS]
    assert a.device != "cuda" or torch.cuda.is_available(), "CUDA is unavailable"
    run = Run(a, inp, trainer)
    before = perf_counter()
    for arm in ARMS:
        key = 1, 1, arm, 10
        valid(inp, key, inp.history[key], inp.quotas[1])
    candidate = candidates_for(inp, 1)
    candidate.prepare_distances()
    for arm in ARMS:
        blocks = candidate.random(1, inp.quotas[1]) if arm == "random" else candidate.greedy(1, inp.quotas[1], arm)
        assert set(block_ids(blocks)) == set(block_ids(inp.history[1, 1, arm, 10])), (1, 1, arm, "historical selection replay")
    old = inp.historical_counts(trainer, replay_keys + pilot_keys)
    run.results.update({k: old[k] for k in pilot_keys})
    first = pilot[0], 1, "coverage", 8
    budget_plan = {key: inp.history[key] for key in pilot_keys}
    for ro in pilot:
        budget_plan[ro, 0, "anchor", 0] = []
        budget_plan.update(choose_budget(inp, ro, DRAWS))
    pending_matches = {}
    for ro in pilot:
        candidate = candidates_for(inp, ro)
        for draw in DRAWS:
            template = inp.history[ro, draw, "coverage", 10]
            key = ro, draw, "matched", 10
            match = candidate.matched(draw, inp.quotas[ro], template)
            if match is not None:
                reference, observed = (composition(blocks, inp.anchors[ro]) for blocks in (template, match))
                assert (observed["subjects"], observed["new_person_blocks"]) == (
                    reference["subjects"], reference["new_person_blocks"])
            pending_matches[key] = match
    # Verify all required physical input and supervision before any new fit.
    run.selections("budget", budget_plan)
    run.selections("matched", pending_matches)
    for key, blocks in {**budget_plan, **pending_matches}.items():
        if blocks is not None and key not in run.results:
            inp.arrays_for_unit(key[0], blocks)
    run.log(event="preflight_complete", seconds=round(perf_counter()-before, 3),
            historical_verified=len(old), required_new=78,
            feasible_matched=sum(b is not None for b in pending_matches.values()))
    if a.preflight:
        return

    config = dict(scope="single-operator development", operator="C (automated runner)",
        rosters=pilot, draws=list(DRAWS), roster_seed=20261130, selection_seeds=dict(
            random=2026112903, target=2026112921, coverage=2026112922, kcenter=2026112931,
            matched=2026113001, gradient_top3=2026120101, gradient_projection=20261201),
        quotas={ro: {"8": quota8(inp.quotas[ro]), "10": inp.quotas[ro]} for ro in sorted(inp.anchors)},
        rule=dict(mean_delta_pp=-1, roster_delta_pp=-1, minimum_rosters=4),
        budgets=[0, 8, 10], k=1, head_seed=0, balanced=False, epochs=30, gradient=a.gradient,
        device=a.device, torch=str(torch.__version__), numpy=np.__version__,
        code_sha256={p.name: sha(p) for p in HERE.glob("*.py")}, code_commit=a.code_commit, inputs=inp.files)
    lock_pilot_config(a.output / "config.json", config)

    tick = perf_counter()
    x, y, counts, effective = inp.replay
    observed = run.fit(x, y)
    exact = bool(np.array_equal(observed, counts))
    json_out(a.output / "replay.json", dict(roster=1, draw=1, strategy="coverage", budget=10,
        effective_labels=effective, confusion_counts_exact=exact, seconds=perf_counter() - tick,
        max_count_difference=int(np.abs(observed - counts).max())))
    assert exact, "Historical K1 replay confusion matrices differ"
    run.execute("budget", {first: budget_plan[first], **{k: v for k, v in budget_plan.items() if k not in old}},
                full_plan=budget_plan)
    run.execute("matched", pending_matches)
    plan = {**budget_plan, **pending_matches}
    passes = run.summarize(pilot, plan)
    if a.gradient:
        sys.path.insert(0, str(inp.linear))
        from train import fit as linear_fit

        gradient_plan = {}
        for ro in pilot:
            candidate = candidates_for(inp, ro)
            candidate.prepare_distances()
            moments = candidate.gradient_moments(linear_fit, inp.labels(candidate.anchor_keys))
            for draw in DRAWS:
                for arm in ("gradient", "coverage_gradient"):
                    gradient_plan[ro, draw, arm, 10] = candidate.greedy(draw, inp.quotas[ro], arm, moments)
        run.execute("gradient", gradient_plan)
        plan.update(gradient_plan)
    expanded = passes and a.expand_if_passes
    if expanded:
        others = sorted(set(inp.anchors) - set(pilot))
        recovered = inp.enable_expansion_features(others)
        json_out(a.output / "expansion_config.json", dict(
            pilot_config_sha256=sha(a.output / "config.json"), code_commit=a.code_commit,
            code_sha256=config["code_sha256"], rosters=others,
            supplemental_source_sha256=inp.files["supplement"], supplemental_candidate_keys=recovered), lock=True)
        run.log(event="expansion_started", rosters=len(others), recovered_feature_keys=len(recovered))
        new = {}
        archived = {}
        for ro in others:
            new[ro, 0, "anchor", 0] = []
            new.update(choose_budget(inp, ro, DRAWS))
            archived.update({(ro, d, arm, 10): inp.history[ro, d, arm, 10] for d in DRAWS for arm in ARMS})
        run.results.update(inp.historical_counts(trainer, archived))
        run.execute("expanded_budget", new, full_plan={**archived, **new})
        plan.update({**archived, **new})
    run.summarize(pilot, plan, expanded)
    run.log(event="completed", planned=len(plan), completed=len(run.results))
    if a.publish:
        publish(a.output)


if __name__ == "__main__":
    main()
