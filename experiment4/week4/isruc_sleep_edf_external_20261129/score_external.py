"""Score frozen Sleep-EDF heads and bootstrap the three registered ISRUC contrasts."""
from collections import defaultdict
from contextlib import ExitStack
import csv
from importlib import import_module
import os
from time import perf_counter
from zipfile import ZipFile

# Keep bootstrap BLAS from taking all host cores.
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np
import torch

from train_external import (ARMS, FEATURES, HISTORY, INDEX, ISRUC, OUT, ROOT,
                            ROLES, STAGES, key_name, log, read_json, sha, trainer)
from inputs import load, read
from run import csv_out, json_out, npz_out

FORMAL = HISTORY / "experiment4/week4/cd_context_20261129/isruc_preflight/formal"
RELEASE = ISRUC / "b_release"
SIGNOFF = FORMAL.parent / "round4_inclusion_protocol_C_signoff.json"
D_SIGNOFF = ISRUC / "formal/round4_inclusion_protocol_D_signoff.json"
COHORTS = ("main", "small_range", "combined")
LABELS = ("8V", "8k", "10k", "5V")
CONTRASTS = ((0, 2, "8V-10k"), (0, 1, "8V-8k"), (3, 2, "5V-10k"))


def archive_inputs():
    import sys
    sys.path.insert(0, str(FORMAL))
    adapter = import_module("fit_isruc_k1")
    by_night = defaultdict(list)
    for row in read(INDEX):
        by_night[row["record_id"]].append(row)
    signoff = read_json(SIGNOFF)
    assert sha(D_SIGNOFF) == signoff["d_signoff_sha256"]
    assert sha(RELEASE / "SHA256SUMS.txt") == signoff["data_release"]["package_index_sha256"]
    pools = signoff["main_analysis"]
    roles = {str(i): role for role, people in zip(ROLES, (
        pools["evaluation_pool_ids"], signoff["sensitivity_analysis"]["small_range_nights"]),
        strict=True) for i in people}
    src_meta = {r["subject_id"]: r for r in read(RELEASE / "isruc_I_metadata.csv")}
    manifest = {r["record_id"]: r for r in read(FEATURES / "feature_manifest.csv")}
    assert len(src_meta) == 100 and len(by_night) == len(roles) == 58
    assert list(by_night) == sorted(by_night)
    raw_digests = {name: digest for digest, name in map(str.split,
                  (RELEASE / "release_assets_SHA256SUMS.txt").read_text().splitlines())}
    file_digests = {name: digest for digest, name in map(str.split, (RELEASE / "SHA256SUMS.txt").read_text().splitlines())}
    assert sha(RELEASE / "isruc_I_metadata.csv") == file_digests["./isruc_I_metadata.csv"]
    features, windows, truths, groups, subjects, night_roles = [], [], [], [], [], []
    clipping = dict(left=0, right=0)
    offset = 0
    verified_archives = {}
    with ExitStack() as stack:
        archives = {}
        for record, rows in by_night.items():
            row = manifest[record]
            person, role = row["subject_id"], row["role"]
            assert roles[person] == role
            metadata = src_meta[person]
            assert row["source_npz_sha256"] == metadata["npz_sha256"] == file_digests[f"./npz/{record}.npz"]
            eeg_channel = metadata["eeg_channel"].replace(" ", "").split("(=")[0]
            eog_channel = metadata["eog_channels"].replace(" ", "").split("(=")[0].replace("(", "").replace(")", "")
            assert eeg_channel in ("F4-A1", "F4-M1")
            assert eog_channel in ("LOC-A2-ROC-A1", "E1-M2-E2-M1")
            name = row["source_archive"]
            if name not in archives:
                path = RELEASE / name
                verified_archives[name] = sha(path)
                assert verified_archives[name] == raw_digests[name]
                archives[name] = stack.enter_context(ZipFile(path))
            archive = archives[name]
            member, = [n for n in archive.namelist() if n.removeprefix("./") == f"npz/{record}.npz"]
            y = adapter.read_labels(archive, member, row)
            path = FEATURES / "night_features" / f"{record}.npy"
            assert sha(path) == row["features_sha256"]
            feature = np.load(path, allow_pickle=False)
            n = int(row["epochs"])
            assert feature.shape == (n, 384) and feature.dtype == np.float32 and np.isfinite(feature).all()
            start, stop = int(row["lights_off_epoch"]), int(row["lights_on_epoch"])
            assert 0 <= start < stop <= n
            center = np.flatnonzero(y[start:stop] >= 0) + start
            assert len(center) > 0
            assert [(r["sample_id"], r["subject_id"], r["role"], int(r["epoch_index"])) for r in rows] == [
                (f"{record}_{e:04d}", person, role, int(e)) for e in center]
            clipping["left"] += int((center == 0).sum())
            clipping["right"] += int((center == n - 1).sum())
            features.append(feature)
            windows.append(adapter.center_windows(center, offset, n))
            truths.append(y[center])
            groups.append(np.full(len(center), len(subjects), dtype=np.int32))
            subjects.append(person)
            night_roles.append(role)
            offset += n
    assert len(set(subjects)) == 58 and set(subjects) == roles.keys()
    excluded = []
    for person, meta in sorted(src_meta.items(), key=lambda item: int(item[0])):
        if person not in roles:
            excluded.append(dict(subject_id=person, excluded_from="all", reason=meta["exclusion_reason"] or
                                 "reserved ISRUC candidate pool in archived participant split"))
        elif roles[person] == ROLES[1]:
            excluded.append(dict(subject_id=person, excluded_from="main", reason="small header range"))
    csv_out(OUT / "cohort_exclusions.csv", excluded)
    truth, person = np.concatenate(truths).astype(np.int32), np.concatenate(groups)
    role_mask = np.asarray(night_roles) == ROLES[0]
    assert role_mask.sum() == 41 and role_mask[person].sum() == 36197 and len(truth) == 51578
    json_out(OUT / "evaluation_receipt.json", dict(
        evaluation_index_sha256=sha(INDEX), evaluation_signoff_sha256=sha(SIGNOFF),
        feature_manifest_sha256=sha(FEATURES / "feature_manifest.csv"),
        source_archives_sha256=verified_archives, provenance_adapter_sha256=sha(FORMAL / "fit_isruc_k1.py"),
        physical_neighbors="same night, +/-1 physical epoch, clipped only at physical record edges",
        clipping=clipping, lights_window="lights-off inclusive, lights-on exclusive, scorer 1 stages 0 to 4",
        feature_input="100 Hz, float32, native microvolts, F4-A1 and LOC-A2 minus ROC-A1; equivalent M1/M2 names",
        feature_order=["EEG:192", "EOG:192"], participants=subjects, roles=night_roles), lock=True)
    return np.concatenate(features), np.concatenate(windows), truth, person, np.asarray(subjects), role_mask


def f1(counts):
    denom = counts.sum(axis=-1) + counts.sum(axis=-2)
    return np.divide(200.0 * np.diagonal(counts, axis1=-2, axis2=-1), denom,
                     out=np.zeros_like(denom, dtype=np.float64), where=denom != 0)


def estimates(cube):
    nr, nd, na, ns, _, _ = cube.shape
    abs_stages = f1(cube.sum(axis=3)).mean(axis=(0, 1))
    rng = np.random.Generator(np.random.PCG64(20261129))
    flat = np.moveaxis(cube, 3, 0).reshape(ns, -1).astype(np.float64)
    boot = np.empty((10000, len(CONTRASTS), 6))
    for start in range(0, len(boot), 64):
        batch = min(64, len(boot) - start)
        subject_ids = rng.integers(ns, size=(batch, ns))
        weights = np.zeros((batch, ns))
        np.add.at(weights, (np.arange(batch)[:, None], subject_ids), 1)
        stages = f1((weights @ flat).reshape(batch, nr, nd, na, 5, 5))
        rosters = rng.integers(nr, size=(batch, nr, 1))
        draws = rng.integers(nd, size=(batch, nr, nd, na))
        ids = np.arange(batch)[:, None, None]
        values = [stages[ids, rosters, draws[..., arm], arm] for arm in range(na)]
        for j, (left, right, _) in enumerate(CONTRASTS):
            diff = (values[left] - values[right]).mean(axis=(1, 2))
            boot[start:start + batch, j, :5] = diff
            boot[start:start + batch, j, 5] = diff.mean(axis=-1)
    return abs_stages, np.percentile(boot, (2.5, 97.5), axis=0)


def report(cube, masks, truth_counts, configuration):
    arms, contrasts, stage_rows = [], [], []
    summaries = {}
    for cohort, mask in zip(COHORTS, masks, strict=True):
        scores, ci = estimates(cube[:, :, :, mask])
        macro = scores.mean(axis=1)
        totals = truth_counts[mask].sum(axis=0)
        participants = (truth_counts[mask] > 0).sum(axis=0)
        info = dict(nights=int(mask.sum()), participants=int(mask.sum()), centers=int(totals.sum()))
        summaries[cohort] = info
        for a, label in enumerate(LABELS):
            arms.append(dict(cohort=cohort, arm=label, units=78, **info,
                             macro_f1_pct=float(macro[a]), **dict(zip(STAGES, scores[a], strict=True))))
        main_pass = ci[0, 0, -1] > -1.0
        for j, (left, right, name) in enumerate(CONTRASTS):
            low, high = ci[:, j, -1]
            if cohort != "main" or (j == 2 and not main_pass):
                decision = "描述性结果"
            elif j == 1:
                decision = ("支持 V 同预算有优势" if low > 0 else
                            "区间全低于 0" if high < 0 else "同预算差异仍有不确定性")
            else:
                decision = "支持近似表现" if low > -1 else "证据不足以确认"
            contrasts.append(dict(cohort=cohort, comparison=name, left_pct=float(macro[left]),
                                  right_pct=float(macro[right]), delta_pp=float(macro[left] - macro[right]),
                                  lower_95_pp=float(low), upper_95_pp=float(high), decision=decision))
            for s in (1, 3, 4):
                stage_rows.append(dict(cohort=cohort, comparison=name, stage=STAGES[s],
                                       left_f1_pct=float(scores[left, s]), right_f1_pct=float(scores[right, s]),
                                       delta_pp=float(scores[left, s] - scores[right, s]),
                                       lower_95_pp=float(ci[0, j, s]), upper_95_pp=float(ci[1, j, s]),
                                       truth_centers=int(totals[s]), participants_with_stage=int(participants[s])))
        log("bootstrap_complete", cohort=cohort, replicates=10000)
    for name, rows in (("arms", arms), ("contrasts", contrasts), ("stages", stage_rows)):
        csv_out(OUT / (name + ".csv"), rows)
    json_out(OUT / "summary.json", dict(cohorts=summaries, arms=arms, contrasts=contrasts,
                                      stages=stage_rows, configuration_sha256=configuration))
    lines = ["# ISRUC 外部预算复验", "",
             "主评估池包含 41 位受试者、41 晚和 36,197 个可评分中心。四臂各 78 个 Sleep-EDF 模型。",
             "这是在既往已查看汇总分数的外部评估队列上进行的新预算比较。", "",
             "| 评估组 | 训练条件 | 五类 Macro-F1 | W | N1 | N2 | N3 | REM |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    cohort_names = dict(main="主评估", small_range="小量程", combined="合并")
    for a in arms:
        scores = " | ".join(f"{a[k]:.3f}%" for k in ("macro_f1_pct", *STAGES))
        lines.append(f"| {cohort_names[a['cohort']]} | {a['arm']} | {scores} |")
    lines.extend(["", "| 评估组 | 比较 | V | 对照 | 差值（百分点） | 双侧 95% 区间 | 判定 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | --- |"])
    for r in contrasts:
        lines.append(f"| {cohort_names[r['cohort']]} | {r['comparison']} | {r['left_pct']:.3f}% | "
                     f"{r['right_pct']:.3f}% | {r['delta_pp']:+.3f} | "
                     f"[{r['lower_95_pp']:+.3f}, {r['upper_95_pp']:+.3f}] | {r['decision']} |")
    lines += ["", "按受试者合并每个模型的混淆计数后计算 F1。名单内三次重复等权，26 份名单等权。",
              "每组 10,000 次 PCG64 bootstrap，种子 20261129。两臂共用受试者和名单抽样，重复在各臂内独立重抽。",
              "逐阶段 F1、差值、真值段数和覆盖人数见 stages.csv。逐人混淆计数见 participant_counts.npz。"]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    log("scoring_preflight")
    config_path = OUT / "config.json"
    config = read_json(config_path)
    assert sha(INDEX) == config["source_sha256"][str(INDEX.relative_to(ROOT))]
    assert sha(SIGNOFF) == read_json(FEATURES / "extraction_receipt.json")["signoff_sha256"]
    frozen_path = OUT / "frozen_weights.json"
    frozen = read_json(frozen_path)
    assert frozen["config_sha256"] == sha(config_path)
    units = [(r, d, arm, b) for r in config["rosters"] for d in config["draws"] for arm, b in ARMS]
    assert sorted(key_name(k) for k in units) == config["units"] == sorted(frozen["weights"])
    for unit, receipt in frozen["weights"].items():
        assert sha(OUT / "weights" / f"{unit}.pt") == receipt["sha256"]
    scoring_config = OUT / "scoring_config.json"
    json_out(scoring_config, dict(config_sha256=sha(config_path), frozen_weights_sha256=sha(frozen_path),
             scorer_sha256=sha(OUT / "score_external.py"), protocol=config["statistics"],
             weights_verified=312, phase_order=["freeze weights", "read ISRUC scoring labels", "infer", "bootstrap"]),
             lock=True)
    x, windows, truth, person, subjects, primary = archive_inputs()
    expected = np.bincount(person * 5 + truth, minlength=len(subjects) * 5).reshape(-1, 5)
    device = trainer.configure("cuda")
    results = OUT / "scored"
    results.mkdir(exist_ok=True)
    matrices, unit_rows = [], []
    for i, key in enumerate(units, 1):
        tick = perf_counter()
        unit = key_name(key)
        weight = OUT / "weights" / f"{unit}.pt"
        receipt = frozen["weights"][unit]
        assert sha(weight) == receipt["sha256"]
        path = results / f"{unit}.npz"
        identity = dict(unit=unit, scoring_sha256=sha(scoring_config), weight_sha256=receipt["sha256"],
                        evaluation_sha256=sha(OUT / "evaluation_receipt.json"))
        if path.exists():
            saved = load(path)
            assert all(saved[k].item() == v for k, v in identity.items())
            count = saved["counts"]
        else:
            state = torch.load(weight, map_location=device, weights_only=True)
            model = trainer.ContextHead(384).to(device)
            model.load_state_dict(state["model"])
            pred, _ = trainer.infer(model.eval(), state["mean"].cpu().numpy(),
                                    state["std"].cpu().numpy(), x, windows, device)
            count = np.bincount(person * 25 + truth * 5 + pred, minlength=len(subjects) * 25).reshape(-1, 5, 5)
            npz_out(path, counts=count, prediction=pred, **identity)
        assert count.shape == (len(subjects), 5, 5) and (count >= 0).all()
        np.testing.assert_array_equal(count.sum(-1), expected)
        r, d, arm, b = key
        unit_rows.append(dict(roster=r, draw=d, strategy=arm, budget=b, attempted_additions=b*60,
                              effective_additions=receipt["effective_additions"],
                              effective_total=receipt["training_centers"], **identity))
        matrices.append(count)
        log("unit_scored", unit=unit, completed=i, total=len(units), seconds=round(perf_counter()-tick, 3))
    cube = np.stack(matrices).reshape(26, 3, 4, len(subjects), 5, 5)
    masks = (primary, ~primary, np.ones(len(primary), dtype=bool))
    csv_out(OUT / "units.csv", unit_rows)
    npz_out(OUT / "participant_counts.npz", counts=cube, subjects=subjects, stage_order=STAGES, arms=LABELS,
            rosters=config["rosters"], draws=config["draws"], truth_counts=expected, primary=primary)
    report(cube, masks, expected, sha(scoring_config))
    log("completed", trained=len(units), scored=len(units), main_centers=int(expected[primary].sum()))


if __name__ == "__main__":
    main()
