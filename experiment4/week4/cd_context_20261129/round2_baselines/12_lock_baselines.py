"""D：选块补强方案（C/D 修订版，2026-11-29 12:14）的三种新选块对照：k-center（主对照）、K-means、平均预测熵。
（方案“开跑前”一栏：三种选块规则由 D 实现并锁定；熵臂的拟合由 C 负责。）

与 V 完全相同的输入：条件 A 候选池、起点 20 块、早中晚配额、冻结 384 维特征（本名单候选池均值/标准差标准化，
逐段 L2 归一化）、V 的目标段子样本（>10,000 时 default_rng([2026112921, 名单]) 抽 10,000）。不读取任何候选块标签。

k-center（种子 2026112931，default_rng([种子, 名单, 重复])）：最远优先贪心。代表集 = 起点 1,200 段 + 已选块全部段；
距离 = 1 − 余弦相似度。每步把目标段按当前最近代表距离由远到近排序（并列按记录 ID、段索引），取第一个能被任一合法块
严格缩短距离的目标；对它，把能缩短距离的合法块按块内 60 段的最近距离升序排列（并列按块 ID），从最多 3 个最近块中
等概率取 1；若所有目标都无法改善，从合法块中等概率取 1。逐步记录跳过目标数、并列与回退。
K-means（种子 2026112932）：块特征 = 60 个（标准化 + L2 归一化）向量的均值。每个时段只聚类该时段候选块（按 ID 排序），
簇数 = 该时段配额，k-means++、n_init=10、max_iter=300，random_state = default_rng([种子, 名单, 重复, 时段, 0])
在 [0, 2^32) 抽的整数；先按簇编号处理非空簇，在本簇距质心最近的前 3 个未选块中用 default_rng([种子, 名单, 重复, 时段, 1])
等概率取 1；再处理空簇，用该时段距质心最近的未选块补位并记录。距离并列按块 ID。
平均预测熵（种子 2026112933，default_rng([种子, 名单, 重复])）：每份名单用起点 20 块的全部可评分标签训练一个线性头
（C 的 historical_head/train.py 的 fit，30 轮，head seed 0，CPU 4 线程），对每个候选段算五类预测概率的 Shannon 熵，块分数
= 60 段均值；按时段编号升序，各时段按分数降序（并列按块 ID），每步从前 3 个未选块中等概率取 1，直到配额满。
每份名单的分数供 10 次选块复用。
输出（--out）：baseline_blocks.csv（strategy = kcenter / kmeans / entropy）、frozen_candidates.csv、entropy_scores.csv、kcenter_trace.csv、kmeans_audit.csv、
composition_baselines.csv、baseline_lock.json。
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED_T = 2026112921
SEED_KC = 2026112931
SEED_KM = 2026112932
SEED_EN = 2026112933
N_TARGET = 10000
TOP = 3
BLOCK = 60
DRAWS = range(1, 11)


def load_02():
    spec = importlib.util.spec_from_file_location("lock02", Path(__file__).with_name("02_lock_selections.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    L = load_02()
    ap = argparse.ArgumentParser()
    for n in ("candidates", "anchor", "quotas", "cache", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--supplement", type=Path, action="append", default=[])
    ap.add_argument("--linear-src", type=Path, required=True)
    ap.add_argument("--rosters", type=int, nargs="*", help="trial run only")
    ap.add_argument("--draws", type=int, nargs="*", help="trial run only")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from sklearn.cluster import KMeans
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, str(a.linear_src))
    from train import fit as linear_fit
    anchors = defaultdict(list)
    for r in L.rd(a.anchor):
        anchors[int(r["roster"])].append((r["record_id"], int(r["first_epoch"])))
    quota = defaultdict(dict)
    for r in L.rd(a.quotas):
        quota[int(r["roster"])][int(r["night_third"])] = int(r["quota"])
    info = {}
    for r in L.rd(a.candidates):
        ro = int(r["roster"])
        if ro not in anchors:
            continue
        cur = info.setdefault((ro, r["block_id"]), dict(record_id=r["record_id"], subject_id=r["subject_id"],
                                                        first=int(r["first_epoch"]), third=int(r["night_third"]),
                                                        in_A=int(r["in_A"]), sources=set()))
        cur["sources"].add(r["arm"])
    feats = L.Features(a.cache, a.supplement)
    rosters = a.rosters or sorted(anchors)
    draws = a.draws or list(DRAWS)
    rows, trace, kmaudit, comp, frozen, escore = [], [], [], [], [], []

    def emit(ro, d, strat, chosen):
        thirds = defaultdict(int)
        anc = {(rec, e) for rec, f in anchors[ro] for e in range(f, f + BLOCK)}
        for b in chosen:
            I = info[(ro, b)]
            thirds[I["third"]] += 1
            if not I["in_A"] or {(I["record_id"], e) for e in range(I["first"], I["first"] + BLOCK)} & anc:
                L.fail(f"roster {ro} {strat}: illegal block {b}")
        if len(chosen) != 10 or len(set(chosen)) != 10 or dict(thirds) != quota[ro]:
            L.fail(f"roster {ro} draw {d} {strat}: count or quota violated")
        for b in chosen:
            I = info[(ro, b)]
            rows.append(dict(roster=ro, draw=d, strategy=strat, record_id=I["record_id"], first_epoch=I["first"],
                             last_epoch=I["first"] + BLOCK - 1, block_id=b, subject_id=I["subject_id"],
                             night_third=I["third"], sources="+".join(sorted(I["sources"]))))
        src = defaultdict(int)
        for b in chosen:
            s = info[(ro, b)]["sources"]
            src["deepen" if "deepen" in s else "other_night" if "other_night" in s else "add_people"] += 1
        comp.append(dict(roster=ro, draw=d, strategy=strat, same_night_blocks=src["deepen"],
                         other_night_blocks=src["other_night"], new_person_blocks=src["add_people"],
                         subjects=len({info[(ro, b)]["subject_id"] for b in chosen}),
                         nights=len({info[(ro, b)]["record_id"] for b in chosen})))

    for ro in rosters:
        A = sorted(b for (r, b), I in info.items() if r == ro and I["in_A"])
        ep = lambda b: [(info[(ro, b)]["record_id"], e) for e in range(info[(ro, b)]["first"], info[(ro, b)]["first"] + BLOCK)]
        pool_keys = sorted({k for b in A for k in ep(b)})
        pidx = {k: i for i, k in enumerate(pool_keys)}
        Xp = feats.get(pool_keys)
        mu, sd = Xp.mean(0), np.maximum(Xp.std(0), 1e-6)

        def unit(x):
            z = (x - mu) / sd
            return z / np.linalg.norm(z, axis=1, keepdims=True)

        Zp = unit(Xp)
        tsel = np.arange(len(pool_keys))
        if len(tsel) > N_TARGET:
            tsel = np.sort(np.random.default_rng([SEED_T, ro]).choice(len(tsel), N_TARGET, replace=False))
        T = Zp[tsel]
        tkeys = [pool_keys[i] for i in tsel]
        anc_keys = [(rec, e) for rec, f in anchors[ro] for e in range(f, f + BLOCK)]
        d0 = 1.0 - (T @ unit(feats.get(anc_keys)).T).max(1)
        Dm = np.empty((len(A), len(tsel)), np.float32)   # block-to-target nearest distance
        for j, b in enumerate(A):
            Dm[j] = 1.0 - (T @ Zp[[pidx[k] for k in ep(b)]].T).max(1)
        # target order tie-break by (record id, epoch index)
        tie_key = np.array([f"{r}:{e:06d}" for r, e in tkeys])
        third_of = np.array([info[(ro, b)]["third"] for b in A])

        # ---- k-center ----
        for d in draws:
            rng = np.random.default_rng([SEED_KC, ro, d])
            cur, left, ch = d0.copy(), dict(quota[ro]), []
            for step in range(10):
                legal = np.array([j for j in range(len(A)) if A[j] not in ch and left.get(third_of[j], 0) > 0])
                improvable = (Dm[legal] < cur[None, :]).any(0)
                order = np.lexsort((tie_key, -cur))      # far to near, ties by record/epoch
                hits = order[improvable[order]]
                skipped = int(np.argmax(improvable[order])) if hits.size else len(order)
                tgt_tie = False
                if hits.size:
                    t = hits[0]
                    tgt_tie = bool(np.sum(cur == cur[t]) > 1)
                    cand = legal[Dm[legal, t] < cur[t]]
                    cand = sorted(cand.tolist(), key=lambda j: (float(Dm[j, t]), A[j]))
                    top = cand[:TOP]
                    cand_tie = len(cand) > 1 and float(Dm[cand[0], t]) == float(Dm[cand[1], t])
                    j = top[int(rng.integers(len(top)))]
                    fallback = 0
                else:
                    j = int(legal[int(rng.integers(len(legal)))])
                    cand_tie, fallback, t = False, 1, -1
                ch.append(A[j])
                left[third_of[j]] -= 1
                cur = np.minimum(cur, Dm[j])
                trace.append(dict(roster=ro, draw=d, step=step + 1, block_id=A[j], skipped_targets=skipped,
                                  target_distance_tie=int(tgt_tie), candidate_tie=int(cand_tie), fallback=fallback,
                                  target=tkeys[t][0] + ":" + str(tkeys[t][1]) if t >= 0 else "",
                                  max_distance_after=repr(float(cur.max())), mean_distance_after=repr(float(cur.mean()))))
            emit(ro, d, "kcenter", ch)

        # ---- K-means ----
        bfeat = {}
        for b in A:
            bfeat[b] = Zp[[pidx[k] for k in ep(b)]].mean(0)
        for d in draws:
            ch = []
            for th, q in sorted(quota[ro].items()):
                if q == 0:
                    continue
                blocks = sorted(b for b in A if info[(ro, b)]["third"] == th)
                X = np.stack([bfeat[b] for b in blocks]).astype(np.float64)
                rs = int(np.random.default_rng([SEED_KM, ro, d, th, 0]).integers(2 ** 32))
                km = KMeans(n_clusters=q, init="k-means++", n_init=10, max_iter=300, random_state=rs).fit(X)
                rng1 = np.random.default_rng([SEED_KM, ro, d, th, 1])
                dist = np.linalg.norm(X[:, None, :] - km.cluster_centers_[None], axis=2)
                taken, empty = set(), []
                for c in range(q):
                    members = [i for i in range(len(blocks)) if km.labels_[i] == c and blocks[i] not in taken]
                    if not members:
                        empty.append(c)
                        continue
                    members.sort(key=lambda i: (dist[i, c], blocks[i]))
                    top = members[:TOP]
                    i = top[int(rng1.integers(len(top)))]
                    taken.add(blocks[i])
                for c in empty:
                    rest = sorted((i for i in range(len(blocks)) if blocks[i] not in taken), key=lambda i: (dist[i, c], blocks[i]))
                    taken.add(blocks[rest[0]])
                kmaudit.append(dict(roster=ro, draw=d, night_third=th, clusters=q, empty_clusters=len(empty),
                                    random_state=rs, inertia=repr(float(km.inertia_))))
                ch += sorted(taken)
            emit(ro, d, "kmeans", ch)
        # ---- 冻结候选清单 ----
        for b in A:
            I = info[(ro, b)]
            frozen.append(dict(roster=ro, block_id=b, record_id=I["record_id"], subject_id=I["subject_id"],
                               first_epoch=I["first"], last_epoch=I["first"] + BLOCK - 1, night_third=I["third"],
                               sources="+".join(sorted(I["sources"]))))
        # ---- 平均预测熵 ----
        ay = np.array([feats.y[k] for k in anc_keys])
        if not np.isin(ay, range(5)).all():
            L.fail(f"roster {ro}: anchor contains unscorable epochs")
        model, m_, s_, _ = linear_fit(feats.get(anc_keys), ay, 0, 30)
        with torch.inference_mode():
            P = torch.softmax(model(torch.from_numpy((Xp - m_) / s_)), 1).numpy()
        H = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
        score = {b: float(H[[pidx[k] for k in ep(b)]].mean()) for b in A}
        for b in A:
            escore.append(dict(roster=ro, block_id=b, night_third=info[(ro, b)]["third"], score=repr(score[b])))
        for d in draws:
            rng = np.random.default_rng([SEED_EN, ro, d])
            ch = []
            for th, q in sorted(quota[ro].items()):
                rem = sorted((b for b in A if info[(ro, b)]["third"] == th), key=lambda b: (-score[b], b))
                for _ in range(q):
                    ch.append(rem.pop(int(rng.integers(min(TOP, len(rem))))))
            emit(ro, d, "entropy", ch)
        print(f"roster {ro:02d}: pool {len(A)} blocks, targets {len(tsel)} | kcenter fallbacks "
              f"{sum(t['fallback'] for t in trace if t['roster'] == ro)}, kmeans empty clusters "
              f"{sum(k['empty_clusters'] for k in kmaudit if k['roster'] == ro)}", flush=True)

    rows.sort(key=lambda r: (r["roster"], r["strategy"], r["draw"], r["first_epoch"], r["record_id"]))
    for name, data in (("baseline_blocks.csv", rows), ("kcenter_trace.csv", trace), ("kmeans_audit.csv", kmaudit),
                       ("composition_baselines.csv", comp), ("frozen_candidates.csv", frozen),
                       ("entropy_scores.csv", escore)):
        L.wr(a.out / name, data)
    import platform
    lock = dict(purpose="C/D selection-strengthening plan (2026-11-29 12:14): kcenter (primary contrast), kmeans, entropy",
                seeds=dict(v_targets=SEED_T, kcenter=SEED_KC, kmeans=SEED_KM, entropy=SEED_EN), top_k=TOP, n_target_max=N_TARGET,
                rng_streams={"v_targets": "default_rng([2026112921, roster]).choice(n, 10000, replace=False) if n > 10000",
                             "kcenter": "default_rng([2026112931, roster, draw]); integers(len(top3)) per step, integers(len(legal)) on fallback",
                             "kmeans": "random_state = default_rng([2026112932, roster, draw, third, 0]).integers(2**32); "
                                       "within-cluster pick default_rng([2026112932, roster, draw, third, 1]).integers(len(top3))",
                             "entropy": "default_rng([2026112933, roster, draw]); thirds ascending, integers(min(3, remaining)) per pick",
                             "entropy_head": "historical_head/train.py fit(x, y, seed=0, epochs=30), torch threads 4"},
                versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                              sklearn=__import__("sklearn").__version__, platform=platform.platform()),
                rosters=rosters, draws=draws, n_rows=len(rows),
                inputs={p.name: L.sha(p) for p in (a.candidates, a.anchor, a.quotas)},
                feature_info_sha256=L.sha(a.cache / "features_info.json"),
                code_sha256={"12_lock_baselines.py": L.sha(Path(__file__)),
                             "02_lock_selections.py": L.sha(Path(__file__).with_name("02_lock_selections.py")),
                             "train.py (linear head)": L.sha(a.linear_src / "train.py")},
                outputs={n: L.sha(a.out / n) for n in ("baseline_blocks.csv", "kcenter_trace.csv", "kmeans_audit.csv",
                                                     "composition_baselines.csv", "frozen_candidates.csv",
                                                     "entropy_scores.csv")},
                summary=dict(kcenter_fallback_steps=sum(t["fallback"] for t in trace),
                             kcenter_target_tie_steps=sum(t["target_distance_tie"] for t in trace),
                             kcenter_candidate_tie_steps=sum(t["candidate_tie"] for t in trace),
                             kcenter_mean_skipped_targets=float(np.mean([t["skipped_targets"] for t in trace])),
                             kmeans_empty_clusters=sum(k["empty_clusters"] for k in kmaudit)),
                checks=["7,800 rows = 3 arms x 26 rosters x 10 draws x 10 blocks", "10 blocks per unit", "night-third quotas", "condition A only", "no anchor overlap",
                        "candidate labels never read (entropy head uses anchor labels only)"])
    (a.out / "baseline_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(f"LOCKED | baseline_blocks.csv sha256 {lock['outputs']['baseline_blocks.csv']} | {json.dumps(lock['summary'])}",
          flush=True)


if __name__ == "__main__":
    main()
