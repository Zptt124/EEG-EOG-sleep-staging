"""Build the locked third-round main table and selection diagnostics from verified counts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from prepare_c_input import locked_labels, require
from verify_c_replay import block_keys, rows, sha, write_json

ARMS = dict(ctxcoverage="新 V", ctxkcenter="三段 k-center", coverage="原 V", random="混合随机 R")
STAGES = ("W", "N1", "N2", "N3", "REM")
SOURCES = ("deepen", "other_night", "add_people")
PAIRS = (("ctxcoverage", "ctxkcenter"), ("ctxcoverage", "coverage"),
         ("ctxcoverage", "random"), ("ctxkcenter", "random"), ("coverage", "random"))


def ratio(n, d):
    return np.divide(n, d, out=np.zeros_like(n, dtype=float), where=d > 0)


def decision(point, ci):
    low, high = ci
    if low >= 1:
        return "开发集上平均提升至少 1 pp"
    if point >= 1 and low > 0:
        return "达到独立验证跟进门槛"
    if low >= -1 and high <= 1:
        return "差异在 ±1 pp 实践带内"
    if high <= -1:
        return "对照臂在开发集上平均领先至少 1 pp"
    if point <= -1 and high < 0:
        return "对照臂达到独立验证跟进门槛"
    if low <= 0 <= high and (low < -1 or high > 1):
        return "幅度未定" + ("，可排除至少 1 pp 的正收益" if high < 1 else "")
    if high < 1:
        return "可排除至少 1 pp 的正收益"
    return "幅度未定"


def diagnostics(root, design, roster_ids, source_paths, declared):
    anchors = defaultdict(set)
    for row in rows(root / "experiment3/context_readout_20261129/anchor_blocks.csv"):
        anchors[int(row["roster"])].update(block_keys(row["record_id"], int(row["first_epoch"])))
    centers = {key for blocks in design.values() for r in blocks
               for key in block_keys(r["record_id"], int(r["first_epoch"]))}
    lengths = {r["record_id"]: int(float(r["duration_sec"]) // 30)
               for r in rows(root / "experiment3/context_readout_20261129/recording_metadata.csv")}
    def neighbors(key):
        record, epoch = key
        return [(record, e) if 0 <= e < lengths[record] else None for e in (epoch - 1, epoch + 1)]

    needed = centers | {n for key in centers for n in neighbors(key) if n is not None}
    bundle = root / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
    labels, hyp_hashes = locked_labels(root, bundle, needed)
    data = {}
    for path, arms in source_paths:
        with np.load(path, allow_pickle=False) as z:
            center = z["train_windows"][:, 1]
            keys = list(zip(z["feature_record"][center], z["feature_epoch"][center], strict=True))
            known = dict(zip(keys, z["train_y"], strict=True))
            for roster, draw, arm, mask, n in zip(z["roster"], z["draw"], z["strategy"],
                                                   z["unit_mask"], z["effective_additions"], strict=True):
                if arm not in arms:
                    continue
                blocks = design[int(roster), int(draw), str(arm)]
                additions = {key for b in blocks for key in block_keys(b["record_id"], int(b["first_epoch"]))}
                supervised = {keys[i] for i in mask if i >= 0}
                scored = {key for key in additions if labels[key] >= 0}
                require(len(additions) == 600 and supervised == anchors[roster] | scored and len(scored) == n
                        and all(labels[k] == known[k] for k in scored), f"Training centers differ for {roster}/{draw}/{arm}")
                stage = Counter(labels[k] for k in scored)
                source = Counter((next(s for s in SOURCES if s in b["sources"].split("+")),
                                  int(b["night_third"])) for b in blocks)
                transition = Counter()
                for key in scored:
                    adjacent = [labels.get(n, -1) for n in neighbors(key)]
                    if any(y >= 0 and y != labels[key] for y in adjacent):
                        transition["changed"] += 1
                    elif all(y >= 0 for y in adjacent):
                        transition["unchanged"] += 1
                    else:
                        transition["unknown"] += 1
                data[int(roster), int(draw), str(arm)] = (
                    stage, source, transition, len({b["subject_id"] for b in blocks}),
                    len({b["record_id"] for b in blocks}), int(n))
    require(data.keys() == design.keys(), "Unexpected diagnostic unit grid")
    summary = {}
    for arm in ARMS:
        values = [data[r, d, arm] for r in roster_ids for d in range(1, 11)]
        stage, source, transition, people, nights, effective = zip(*values, strict=True)
        changed = sum(row["changed"] for row in transition)
        unchanged = sum(row["unchanged"] for row in transition)
        summary[arm] = dict(units=len(values), effective_mean=float(np.mean(effective)),
            effective_range=[min(effective), max(effective)],
            mean_labels_by_stage={s: sum(row[i] for row in stage) / 260 for i, s in enumerate(STAGES)},
            mean_blocks_by_source_and_third={s: [sum(v[s, t] for v in source) / 260 for t in (1, 2, 3)]
                                              for s in SOURCES},
            mean_people=float(np.mean(people)), mean_nights=float(np.mean(nights)),
            transition=dict(changed=changed, unchanged=unchanged, unknown=sum(row["unknown"] for row in transition),
                            unscorable=len(values) * 600 - sum(effective),
                            fraction=changed / (changed + unchanged)))
    overlaps = {}
    for left, right in PAIRS[:2]:
        values = []
        for r in roster_ids:
            a = [{b["block_id"] for b in design[r, d, left]} for d in range(1, 11)]
            b = [{b["block_id"] for b in design[r, d, right]} for d in range(1, 11)]
            values.append(float(np.mean([len(x & y) for x in a for y in b])))
        overlaps[left + " - " + right] = dict(mean_shared_blocks=float(np.mean(values)), per_roster=values)
    return dict(arm=summary, overlaps=overlaps, hypnogram_sha256=hyp_hashes, locked_source_sha256=declared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("workspace", "d-lock-dir", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    root, out = args.workspace.resolve(), args.output
    pub = out / "publication"
    context = root / "experiment3/context_readout_20261129"
    sys.path.insert(0, str(context))
    from analysis import evaluate, macro

    lock = out / "round3_C_D_signed.json"
    signed = json.loads(lock.read_text())
    c_path = pub / "C_round3_ctxkcenter_counts_seed0.npz"
    d_path = out / "D_round3_ctxcoverage_counts_seed0.npz"
    old = root / "output/context_readout_20261129/github_watch"
    old_counts = old / "d_exp2/D_exp2_counts.npz"
    historical_sha = "9595be7d25017f00c14cfbcf9f3863fbd57e7e6006e46df70610720594f5daae"
    require(sha(old_counts) == historical_sha and sha(context / "analysis.py") == signed["sha256"]["analysis.py"],
            "Archived counts or analysis code differ")
    with (np.load(c_path, allow_pickle=False) as c, np.load(d_path, allow_pickle=False) as d,
          np.load(old_counts, allow_pickle=False) as ref):
        roster_ids = ref["rosters"].tolist()
        members = ref["anchor_members"].tolist()
        require(c["rosters"].tolist() == d["rosters"].tolist() == roster_ids, "Roster order differs")
        arms = dict(ctxcoverage=d["counts"], ctxkcenter=c["counts"],
                    coverage=ref["bigru__coverage"], random=ref["bigru__random"])
    locked_index = root / "output/budget_replication_20261128/evaluation_index.npz"
    require(sha(locked_index) == signed["sha256"]["evaluation_index"], "Evaluation index differs")
    with np.load(locked_index, allow_pickle=False) as z:
        expected = np.bincount(z["subject_index"] * 5 + z["truth"], minlength=80).reshape(16, 5)
    require(all(x.shape == (26, 10, 16, 5, 5) and np.all(x >= 0) and np.all(x.sum(-1) == expected)
                for x in arms.values()), "Counts differ from locked evaluator truth marginals")
    scores, contrasts = {}, {}
    for arm, conf in arms.items():
        merged = conf.sum(axis=-3)
        tp = np.diagonal(merged, axis1=-2, axis2=-1)
        actual, predicted = merged.sum(-1), merged.sum(-2)
        scores[arm] = dict(macro_f1_pp=float(macro(merged).mean()),
            stage_f1_pp=dict(zip(STAGES, (ratio(200 * tp, actual + predicted).mean((0, 1))).tolist(), strict=True)),
            N1_precision_pp=float(ratio(100 * tp[..., 1], predicted[..., 1]).mean()),
            N1_recall_pp=float(ratio(100 * tp[..., 1], actual[..., 1]).mean()))
    for left, right in PAIRS:
        row = evaluate(np.stack((arms[right], arms[left]), axis=2)[:, None], members, paired=False)
        row["plan_decision"] = decision(row["mean_pp"], row["ci95_pp"])
        row["positive_rosters"] = sum(v > 0 for v in row["roster_effects_pp"])
        contrasts[left + " - " + right] = row
        print(left, right, row["mean_pp"], row["ci95_pp"], flush=True)
    historical_selection = root / "output/sleep_edf_selection_supplement_20261129/v2_D_blocks.csv"
    current_selection = args.d_lock_dir / "context_blocks.csv"
    d_in, c_in = out / "D_ctxcoverage_input.npz", out / "C_ctxkcenter_input.npz"
    old_in = old / "cd_context_D_k1_input.npz"
    source_hashes = {key: sha(path) for key, path in zip(
        ("selections_D", "historical_V_R_selections", "cache_D", "cache_C", "historical_V_R_input"),
        (current_selection, historical_selection, d_in, c_in, old_in), strict=True)}
    require(all(signed["sha256"][k] == v for k, v in source_hashes.items()), "Diagnostic inputs differ from lock")
    design = defaultdict(list)
    for r in (*rows(current_selection), *rows(historical_selection)):
        if r["strategy"] in arms:
            design[int(r["roster"]), int(r["draw"]), r["strategy"]].append(r)
    require(design.keys() == {(r, d, a) for r in roster_ids for d in range(1, 11) for a in ARMS}
            and all(len(v) == 10 for v in design.values()), "Diagnostic selections differ from roster grid")
    report = diagnostics(root, design, roster_ids,
                         ((d_in, ("ctxcoverage",)), (c_in, ("ctxkcenter",)), (old_in, ("coverage", "random"))),
                         source_hashes)
    write_json(pub / "round3_C_selection_diagnostics.json", report)
    outcomes = dict(scope="exploratory development", rosters=roster_ids, arms=scores, contrasts=contrasts,
                    sha256={p.name: sha(p) for p in (lock, c_path, d_path, old_counts, context / "analysis.py")})
    write_json(pub / "round3_C_main_results.json", outcomes)

    def interval(values):
        return f"[{values[0]:+.2f}, {values[1]:+.2f}]"

    text = ["# 第三轮 C 端主表", "",
            "Sleep-EDF 开发集探索性分析。26 份起点名单，10 次选块重复，两个各含 8 人的开发子队列，41,498 个固定评估中心。"
            "训练使用 K1 BiGRU、30 轮和 head seed 0。封存队列未用于本轮分析。", "",
            "每次拟合合并评估者混淆计数后计算五类 Macro-F1。名单等权，双队列分层配对重抽 10,000 次，seed 0。"
            "同一重抽中共享名单和评估者，两臂各自重抽选块重复。", "",
            "| 比较 | Δ Macro-F1（pp） | 95% 区间（pp） | 判读 |",
            "|---|---:|---:|---|"]
    for (left, right), row in zip(PAIRS, contrasts.values(), strict=True):
        text.append(f"| {ARMS[left]} − {ARMS[right]} | {row['mean_pp']:+.2f} | {interval(row['ci95_pp'])} | {row['plan_decision']} |")
    text += ["", "## 稳健性", "", "前八位和后八位分别为锁定的 dev8 和 pretrain_eval8。",
             "", "| 比较 | dev8（pp） | pretrain_eval8（pp） | 多重归属 95% 区间（pp） | 逐一排除起点受试者（pp） | 正向名单 |",
             "|---|---:|---:|---:|---:|---:|"]
    for (left, right), row in zip(PAIRS, contrasts.values(), strict=True):
        x, y = row["subcohort_effects_pp"]
        text.append(f"| {ARMS[left]} − {ARMS[right]} | {x:+.2f} | {y:+.2f} | "
                    f"{interval(row['sensitivity_multi_membership_ci95_pp'])} | {interval(row['leave_one_range_pp'])} | {row['positive_rosters']}/26 |")
    text += ["", "## 分期表现", "", "各指标为逐拟合计算后等权平均，单位为 %。", "",
             "| 臂 | Macro-F1 | W F1 | N1 F1 | N2 F1 | N3 F1 | REM F1 | N1 精确率 | N1 召回率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, row in scores.items():
        values = [row["macro_f1_pp"], *row["stage_f1_pp"].values(), row["N1_precision_pp"], row["N1_recall_pp"]]
        text.append("| " + ARMS[arm] + " | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    text += ["", "## 选块诊断", ""]
    for key, row in report["overlaps"].items():
        left, right = key.split(" - ")
        text.append(f"- {ARMS[left]}与{ARMS[right]}平均共享 {row['mean_shared_blocks']:.2f}/10 块。每份名单内交叉配对全部 10 × 10 次选块。")
    text += ["", "| 臂 | 平均有效新增中心 | W / N1 / N2 / N3 / REM | 平均人数 / 夜数 | 转换比例 | 未知中心数 |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, row in report["arm"].items():
        stage = " / ".join(f"{v:.1f}" for v in row["mean_labels_by_stage"].values())
        t = row["transition"]
        text.append(f"| {ARMS[arm]} | {row['effective_mean']:.1f} | {stage} | {row['mean_people']:.2f} / "
                    f"{row['mean_nights']:.2f} | {t['fraction']:.2%} | {t['unknown']:,} |")
    text += ["", "转换比例以可判定的可评分新增中心为分母。来源 × 时段构成、转换分母和逐名单重合度见诊断 JSON。"
             "本表待 D 独立复算与双方结果签出。"]
    (pub / "round3_C_main_table.md").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
