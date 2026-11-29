"""D：按 C 修订版 v2（2026-11-29 00:13）第 3 页重做来源匹配随机对照。

规则（v2 原文）：所有名单与重复都运行。按同次 V 入选表固定「来源 × 时段」的各格块数。用登记种子生成满足配额且
不重复的整套随机块，优先保留总人数、总夜数都等于 V 的可行抽样；每单元最多生成 1,000 套并取首个完全匹配方案。
未找到时，以人数和夜数的绝对差之和最小为准，同分取最早生成者。记录匹配成功率、V 与对照的块重合率，并列报告
两臂覆盖人数和夜数。

来源类别与 composition.csv 相同（原人原夜 > 原人另一夜 > 新人）。每套方案：各格在合法候选块（条件 A、与起点
无交集）中不放回等概率抽取。种子 SEED_M2 = 2026112926，第 k 套用 default_rng([SEED_M2, 名单, 重复, k])。
披露：v2 要求在主比较前锁定脚本和种子；本脚本在实验二主结果之后写成（D 昨晚执行时依据的是 v1 文本，未看到 v2）。
规则逐条按 v2，种子只写死一个、只跑一次，抽样不读取任何得分或候选块标签。
输出：matched_v2_blocks.csv（strategy = matchedv2）、matched_v2_audit.csv、matched_v2_lock.json。
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED_M2 = 2026112926
MAX_SETS = 1000
BLOCK = 60


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def rd(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wr(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def category(sources):
    return "deepen" if "deepen" in sources else "other_night" if "other_night" in sources else "add_people"


def main():
    ap = argparse.ArgumentParser()
    for n in ("candidates", "anchor", "d-blocks", "lock", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    a = ap.parse_args()
    if sha(a.d_blocks) != json.loads(a.lock.read_text())["outputs"]["D_blocks.csv"]:
        fail("D_blocks.csv differs from the selection lock")
    a.out.mkdir(parents=True, exist_ok=True)
    anchors = defaultdict(set)
    for r in rd(a.anchor):
        f0 = int(r["first_epoch"])
        anchors[int(r["roster"])].update((r["record_id"], e) for e in range(f0, f0 + BLOCK))
    info = {}
    for r in rd(a.candidates):
        ro = int(r["roster"])
        if ro not in anchors or not int(r["in_A"]):
            continue
        cur = info.setdefault((ro, r["block_id"]), dict(record_id=r["record_id"], subject_id=r["subject_id"],
                                                        first=int(r["first_epoch"]), third=int(r["night_third"]),
                                                        sources=set()))
        cur["sources"].add(r["arm"])
    cells = defaultdict(list)
    for (ro, b), I in info.items():
        if {(I["record_id"], e) for e in range(I["first"], I["first"] + BLOCK)} & anchors[ro]:
            continue
        cells[(ro, category(I["sources"]), I["third"])].append(b)
    for k in cells:
        cells[k].sort()
    v = defaultdict(list)
    for r in rd(a.d_blocks):
        if r["strategy"] == "coverage":
            v[(int(r["roster"]), int(r["draw"]))].append(r["block_id"])
    rows, audit = [], []
    for (ro, d) in sorted(v):
        chosen = v[(ro, d)]
        need = defaultdict(int)
        for b in chosen:
            I = info[(ro, b)]
            need[(category(I["sources"]), I["third"])] += 1
        tp = len({info[(ro, b)]["subject_id"] for b in chosen})
        tn = len({info[(ro, b)]["record_id"] for b in chosen})
        best, best_score, best_k, exact = None, None, None, False
        for k in range(MAX_SETS):
            rng = np.random.default_rng([SEED_M2, ro, d, k])
            pick = []
            for (cat, th) in sorted(need):
                pool = cells[(ro, cat, th)]
                n = need[(cat, th)]
                if len(pool) < n:
                    fail(f"roster {ro} draw {d}: cell {cat}/{th} has {len(pool)} < {n}")
                pick += [pool[i] for i in sorted(rng.choice(len(pool), n, replace=False))]
            p = len({info[(ro, b)]["subject_id"] for b in pick})
            nn = len({info[(ro, b)]["record_id"] for b in pick})
            score = abs(p - tp) + abs(nn - tn)
            if best_score is None or score < best_score:
                best, best_score, best_k = pick, score, k
            if score == 0:
                exact = True
                break
        for b in best:
            I = info[(ro, b)]
            rows.append(dict(roster=ro, draw=d, strategy="matchedv2", record_id=I["record_id"], first_epoch=I["first"],
                             last_epoch=I["first"] + BLOCK - 1, block_id=b, subject_id=I["subject_id"],
                             night_third=I["third"], sources="+".join(sorted(I["sources"]))))
        audit.append(dict(roster=ro, draw=d, exact_match=int(exact), set_index=best_k, abs_diff_sum=best_score,
                          subjects_V=tp, subjects_matched=len({info[(ro, b)]["subject_id"] for b in best}),
                          nights_V=tn, nights_matched=len({info[(ro, b)]["record_id"] for b in best}),
                          overlap_with_V=len(set(best) & set(chosen))))
    wr(a.out / "matched_v2_blocks.csv", rows)
    wr(a.out / "matched_v2_audit.csv", audit)
    m = lambda k: float(np.mean([r[k] for r in audit]))
    out = dict(seed=SEED_M2, max_sets=MAX_SETS, spec="C revised plan v2 (2026-11-29 00:13), page 3",
               disclosure="script and seed written after the primary V-R result (D had executed the v1 text); single run",
               d_blocks_sha256=sha(a.d_blocks), matched_v2_blocks_sha256=sha(a.out / "matched_v2_blocks.csv"),
               code_sha256=sha(Path(__file__)), units=len(audit), exact_match_rate=m("exact_match"),
               mean_abs_diff_sum=m("abs_diff_sum"), mean_overlap_with_V=m("overlap_with_V"),
               mean_subjects_V=m("subjects_V"), mean_subjects_matched=m("subjects_matched"),
               mean_nights_V=m("nights_V"), mean_nights_matched=m("nights_matched"))
    (a.out / "matched_v2_lock.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
