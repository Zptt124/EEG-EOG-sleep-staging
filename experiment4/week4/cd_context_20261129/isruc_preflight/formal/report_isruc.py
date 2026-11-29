"""Verify the completed fits and prepare the signed ISRUC main and sensitivity tables."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from analysis_isruc import compare, gate, macro
from verify_arms import ARMS, require, rows, sha


D_R_SHA = "d1f0bf0eed0bf0d1a3121f394fd8034838a85f16428c54f47c68fe567339da18"
D_R_RELEASE = "https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-isruc-R-fits-v01-20261129"
D_R_COMMIT = "f595d90f345a4a3cdddd466ed02afa7279cdd068"
MAIN_ROLE = "main_evaluation"
SMALL_ROLE = "small_range_evaluation"
COMP = [("V_minus_R", "random"), ("V_minus_kcenter", "kcenter")]


def check_sources(args):
    lock = json.loads(args.joint_lock.read_bytes())
    c = json.loads(args.c_signoff.read_bytes())
    d = json.loads(args.d_signoff.read_bytes())
    for side, path, signed in (("C", args.c_signoff, c), ("D", args.d_signoff, d)):
        signature = lock["approved_by"][side]
        require(signature["approved"] is True and sha(path) == signature["signoff_sha256"]
                and signed["scores_seen"] is False, f"{side} approval does not match the pre-score signature")
    for path, key in ((args.fit_input, "fit_input_sha256"), (args.eval_index, "evaluation_index_sha256")):
        require(sha(path) == lock[key] == c[key], f"Locked input differs: {path.name}")
    require(sha(Path(__file__).with_name("analysis_isruc.py")) == c["analysis_sha256"],
            "The frozen analysis module differs from the signature")
    require(sha(args.rosters) == "bc846fcc19181e6ba126b069018bde22d8cc0d3072b54d31d4cff1808f516986",
            "Signed roster file differs")
    require(sha(args.d_fits) == D_R_SHA, "D R archive SHA-256 differs")
    return lock


def fit_name(roster, draw, arm):
    return f"{roster:02d}_{draw:02d}_{arm}.npz"


def assemble(args, lock, subjects, truth, subject_index):
    require(truth.shape == subject_index.shape == (51578,) and len(subjects) == 58,
            "Unexpected evaluation axes")
    c_expected = {fit_name(r, d, a) for r in range(1, 27) for d in range(1, 11) for a in ("coverage", "kcenter")}
    require({path.name for path in args.c_fits.glob("*.npz")} == c_expected, "C needs exactly 520 signed fits")
    r_expected = {fit_name(r, d, "random") for r in range(1, 27) for d in range(1, 11)}
    d_hashes = {r["file"]: r["sha256"] for r in rows(args.d_manifest)}
    require(set(d_hashes) == r_expected, "D manifest needs exactly 260 R fits")
    true_subject_stage = subject_index.astype(np.int32) * 25 + truth.astype(np.int32) * 5
    result = np.empty((3, 26, 10, len(subjects), 5, 5), dtype=np.int32)
    manifest = []
    with ZipFile(args.d_fits) as d_archive:
        paths = {Path(name).name: name for name in d_archive.namelist()}
        require(set(paths) == r_expected and len(paths) == len(d_archive.namelist()), "Unexpected D R archive members")
        for a, arm in enumerate(ARMS):
            for r in range(1, 27):
                for d in range(1, 11):
                    name = fit_name(r, d, arm)
                    if arm == "random":
                        payload = d_archive.read(paths[name])
                        side = "D"
                    else:
                        payload = (args.c_fits / name).read_bytes()
                        side = "C"
                    digest = hashlib.sha256(payload).hexdigest()
                    require(side == "C" or digest == d_hashes[name], f"D file digest differs: {name}")
                    with np.load(io.BytesIO(payload), allow_pickle=False) as fit:
                        require(str(fit["unit"].item()) == name.removesuffix(".npz"), f"Wrong unit: {name}")
                        for field in ("fit_input_sha256", "evaluation_index_sha256"):
                            require(fit[field].item() == lock[field], f"Wrong {field}: {name}")
                        y = fit["predictions"]
                        counts = fit["counts"]
                        require(y.shape == truth.shape and y.dtype == np.uint8 and (y < 5).all()
                                and np.array_equal(fit["subjects"], subjects)
                                and counts.dtype == np.int32 and counts.shape == (58, 5, 5), f"Wrong prediction or count axes: {name}")
                        actual = np.bincount(true_subject_stage + y, minlength=len(subjects) * 25).reshape(-1, 5, 5)
                        require(np.array_equal(actual, counts), f"Predictions and counts differ: {name}")
                        result[a, r - 1, d - 1] = counts
                    manifest.append(dict(arm=arm, roster=r, draw=d, operator=side, file=name, sha256=digest))
    return result, manifest


def sensitivity(counts, role, subject_index):
    definitions = ((41, role == MAIN_ROLE), (17, role == SMALL_ROLE), (58, np.ones(len(role), dtype=bool)))
    result = {}
    for nights, keep in definitions:
        require(int(keep.sum()) == nights, "Unexpected group size")
        # Pool subject counts for each fit before Macro-F1. Each roster and draw then has equal weight.
        mean = macro(counts[:, :, :, keep].sum(axis=3)).mean(axis=(1, 2))
        result[str(nights)] = dict(nights=nights, evaluated_centers=int(keep[subject_index].sum()),
                                   macro_f1_pp={a: float(mean[i]) for i, a in enumerate(ARMS)},
                                   contrasts_pp={label: float(mean[0] - mean[ARMS.index(arm)]) for label, arm in COMP})
    return result


def table(data):
    main = data["sensitivity_groups"]["41"]
    status = {"pass": "通过", "does_not_pass": "未通过", "descriptive_only": "描述性"}
    group_names = {"41": "主评估", "17": "小量程组", "58": "合并组"}
    lines = [
        "# ISRUC 第 I 组独立验证主表", "",
        "26 份名单 × 每臂 10 次重复。三臂共 780 次拟合，统一用 K1 BiGRU、30 轮、head seed 0。"
        "每次拟合先合并指定评估组的逐人混淆计数，再算五类 Macro-F1。各名单、各次重复等权。", "",
        f"主评估池 41 晚，{main['evaluated_centers']:,} 个评估中心。原 V、单段 k-center、混合随机 R 的 "
        f"Macro-F1 分别为 {main['macro_f1_pp']['coverage']:.3f}%、{main['macro_f1_pp']['kcenter']:.3f}%、"
        f"{main['macro_f1_pp']['random']:.3f}%。", "",
        "ISRUC 使用关灯到开灯之间的全部可评分段，Sleep-EDF 开发集使用历史分期裁剪窗口。"
        "两队列的绝对 Macro-F1 受评估窗口与队列差异影响，分别报告。方法收益以各队列内部的配对差值解释。", "",
        "## 固定顺序检验", "",
        "| 顺序 | 比较 | 差值（百分点） | 配对 95% CI | 多重归属敏感性 95% CI | 判定 |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    labels = {"V_minus_R": "原 V − 混合随机 R", "V_minus_kcenter": "原 V − 单段 k-center"}
    for order, (key, _) in enumerate(COMP, 1):
        result = data["main_contrasts"][key]
        lo, hi = result["ci95_pp"]
        alo, ahi = result["multi_membership_ci95_pp"]
        lines.append(f"| {order} | {labels[key]} | {result['mean_pp']:+.3f} | "
                     f"[{lo:+.3f}, {hi:+.3f}] | [{alo:+.3f}, {ahi:+.3f}] | {status[data['gate'][key]]} |")
    lines.extend(["", "按签出使用 10,000 次配对 bootstrap，统计 seed 0。两臂共同重抽名单和评估者，"
                  "名单内分别重抽各臂的重复。区间以百分点报告。确认性判定要求下限严格高于 0。",
                  "实践带为 −1 到 +1 个百分点。", ""])
    for key, _ in COMP:
        item = data["main_contrasts"][key]
        lo, hi = item["ci95_pp"]
        band = "主区间完全落在实践带内" if item["ci_inside_practical_band"] else (
            "主区间完全高于实践带" if lo > 1 else "主区间完全低于实践带" if hi < -1 else "主区间跨越实践带边界")
        leave = list(item["leave_one_start_person_pp"].values())
        lines.append(f"- {labels[key]}的{band}。逐一排除起点人员后的差值范围为 "
                     f"[{min(leave):+.3f}, {max(leave):+.3f}] 个百分点。")
    lines.extend(["", "## 同一批拟合的评估人群敏感性分析", "",
                  "| 评估组 | 晚数 | 评估中心 | 原 V | k-center | R | V − R（百分点） | V − k-center（百分点） |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for key, group in data["sensitivity_groups"].items():
        means, effects = group["macro_f1_pp"], group["contrasts_pp"]
        lines.append(f"| {group_names[key]} | {key} | {group['evaluated_centers']:,} | {means['coverage']:.3f}% | "
                     f"{means['kcenter']:.3f}% | {means['random']:.3f}% | {effects['V_minus_R']:+.3f} | "
                     f"{effects['V_minus_kcenter']:+.3f} |")
    lines.extend(["", "17 晚小量程组使用原始 µV，仅进入额外评估。58 晚合并组在计算每次拟合的 Macro-F1 前汇总两组的混淆计数。"
                  "上表为描述性点估计。", "",
                  "逐拟合预测可以通过共同评估索引恢复到记录号和物理段号。"
                  "上述为 C 汇总结果，待 D 独立复算两项差值和区间。", "",
                  f"[D 的 R 臂归档]({D_R_RELEASE})", ""])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("joint-lock", "c-signoff", "d-signoff", "fit-input", "eval-index", "rosters",
                "c-fits", "d-fits", "d-manifest", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    args = p.parse_args()
    lock = check_sources(args)
    with np.load(args.fit_input, allow_pickle=False) as source:
        subjects, role = source["subjects"], source["eval_role"]
        truth, subject_index = source["eval_truth"], source["eval_subject"]
    idx = rows(args.eval_index)
    require(len(idx) == len(truth) and np.array_equal([int(r["subject_id"]) for r in idx], subjects[subject_index])
            and np.array_equal([r["role"] for r in idx], role[subject_index])
            and len({r["sample_id"] for r in idx}) == len(idx), "Evaluation row identity mismatch")
    roster_rows = rows(args.rosters)
    require([int(r["roster_no"]) for r in roster_rows] == list(range(1, 27)), "Unexpected signed roster order")
    members = np.array([[int(s) for s in r["persons"].split()] for r in roster_rows])
    counts, manifest = assemble(args, lock, subjects, truth, subject_index)
    main_counts = counts[:, :, :, role == MAIN_ROLE]
    contrasts = {label: compare(main_counts[[0, ARMS.index(arm)]], members, seed=0, repeats=10000)
                 for label, arm in COMP}
    decision = gate(*(contrasts[label]["ci95_pp"] for label, _ in COMP))
    groups = sensitivity(counts, role, subject_index)
    for label, _ in COMP:
        require(np.isclose(groups["41"]["contrasts_pp"][label], contrasts[label]["mean_pp"], atol=1e-12, rtol=0),
                "Independent main-track means differ")
    args.out.mkdir(parents=True, exist_ok=True)
    counts_path = args.out / "isruc_three_arm_counts_v01.npz"
    np.savez_compressed(counts_path, counts=counts, arms=np.array(ARMS), roster=np.arange(1, 27), draw=np.arange(1, 11),
                        subjects=subjects, evaluation_roles=role, stages=["W", "N1", "N2", "N3", "REM"],
                        anchor_members=members, evaluation_index_sha256=lock["evaluation_index_sha256"],
                        fit_input_sha256=lock["fit_input_sha256"])
    archive = args.out / "isruc_V_kcenter_fits_C_v01.zip"
    with ZipFile(archive, "w", compression=ZIP_STORED) as out:
        out.write(args.eval_index, "evaluation_index.csv")
        for row in manifest:
            if row["operator"] == "C":
                p = args.c_fits / row["file"]
                require(sha(p) == row["sha256"], f"C fit changed before archiving: {p.name}")
                out.write(p, f"C_fits/{p.name}")
    manifest_path = args.out / "fit_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    result = dict(status="C_results_pending_D_independent_recompute", completed_fits={"C": 520, "D": 260},
                  d_r_release=D_R_RELEASE, d_r_commit=D_R_COMMIT, d_r_archive_sha256=D_R_SHA,
                  joint_lock_sha256=sha(args.joint_lock), fit_input_sha256=lock["fit_input_sha256"],
                  evaluation_index_sha256=lock["evaluation_index_sha256"],
                  analysis_sha256=sha(Path(__file__).with_name("analysis_isruc.py")), report_sha256=sha(Path(__file__)),
                  main_contrasts=contrasts, gate=decision, sensitivity_groups=groups,
                  output_sha256={path.name: sha(path) for path in (counts_path, archive, manifest_path)})
    (args.out / "main_results.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    (args.out / "main_table.md").write_bytes(table(result).encode())
    print(json.dumps({k: result[k] for k in ("completed_fits", "gate", "sensitivity_groups")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
