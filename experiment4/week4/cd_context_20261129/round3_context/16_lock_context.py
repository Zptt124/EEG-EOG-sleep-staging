"""D：第三轮（三段上下文覆盖选块，修订版实验安排 2026-11-29）的两个新臂：新 V（ctxcoverage）与三段 k-center（ctxkcenter）。

三段相似度 s(i,j) = 0.25·cos(z_{i-1}, z_{j-1}) + 0.5·cos(z_i, z_j) + 0.25·cos(z_{i+1}, z_{j+1})。
z = 用本名单候选池中心段的均值、标准差标准化后逐段 L2 归一化的冻结 384 维特征（与第二轮相同）。
等价实现：u_i = [0.5·z_{i-1}, sqrt(0.5)·z_i, 0.5·z_{i+1}]，s(i,j) = u_i · u_j。
邻段 = 同一物理记录的前后一段，只在记录两端夹到首/末完整段（PSG 长度 = floor(时长 / 30 s)，同 K1）；缺特征按 K1 规则补提。
目标段、起点 1,200 段、候选块各段一律同规则。目标段子样本同 V（default_rng([2026112921, 名单])，> 10,000 时抽 10,000）。
新 V：平均最大三段相似度贪心，每步时段配额内按增量排序，前 3 名中 default_rng([2026112941, 名单, 重复]) 等概率取 1。
三段 k-center：第二轮最远优先规则，距离 = 1 − s，default_rng([2026112942, 名单, 重复])。全程不读候选块标签。
输出（--out）：context_blocks.csv（strategy = ctxcoverage / ctxkcenter，5,200 行）、ctx_v_trace.csv、ctx_kcenter_trace.csv、
composition_context.csv、unit_keys.csv、context_lock.json、SHA256SUMS.txt。
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED_T, SEED_V, SEED_KC = 2026112921, 2026112941, 2026112942
N_TARGET, TOP, BLOCK = 10000, 3, 60
W = np.array([0.5, np.sqrt(0.5), 0.5])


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
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Feats:
    def __init__(self, cache, supplement, c_cache):
        info = json.loads((cache / "features_info.json").read_text())
        if sha(cache / "index.csv") != info["index_sha256"]:
            fail("shared index hash mismatch")
        self.arr = [np.load(cache / f"{m}_std.npy", mmap_mode="r") for m in ("eeg", "eog")]
        self.pos = {(r["record_id"], int(r["epoch_index"])): i for i, r in enumerate(rd(cache / "index.csv"))}
        s = np.load(supplement)
        self.sup = {(str(r), int(e)): i for i, (r, e) in enumerate(zip(s["feature_record"], s["feature_epoch"]))}
        self.sx = s["x"]
        c = np.load(c_cache)
        self.cpos = {(str(r), int(e)): i for i, (r, e) in enumerate(zip(c["feature_record"], c["feature_epoch"]))}
        self.cx = c["x"]
        self.lengths = {str(r): int(n) for r, n in zip(c["psg_record"], c["psg_length"])}

    def get(self, keys):
        out = np.empty((len(keys), 384), np.float32)
        for j, k in enumerate(keys):
            if k in self.pos:
                i = self.pos[k]
                out[j] = np.concatenate([self.arr[0][i], self.arr[1][i]])
            elif k in self.sup:
                out[j] = self.sx[self.sup[k]]
            elif k in self.cpos:
                out[j] = self.cx[self.cpos[k]]
            else:
                fail(f"missing frozen feature {k}")
        if not np.isfinite(out).all():
            fail("non-finite features")
        return out


def main():
    ap = argparse.ArgumentParser()
    for n in ("candidates", "anchor", "quotas", "metadata", "cache", "supplement", "c-cache", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--rosters", type=int, nargs="*")
    ap.add_argument("--draws", type=int, nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    F = Feats(a.cache, a.supplement, a.c_cache)
    L = dict(F.lengths)
    for r in rd(a.metadata):
        n = int(float(r["duration_sec"]) // 30)
        if r["record_id"] in L and L[r["record_id"]] != n:
            fail(f"PSG length disagreement {r['record_id']}")
        L[r["record_id"]] = n
    anchors = defaultdict(list)
    for r in rd(a.anchor):
        anchors[int(r["roster"])].append((r["record_id"], int(r["first_epoch"])))
    quota = defaultdict(dict)
    for r in rd(a.quotas):
        quota[int(r["roster"])][int(r["night_third"])] = int(r["quota"])
    info = {}
    for r in rd(a.candidates):
        ro = int(r["roster"])
        if ro not in anchors:
            continue
        cur = info.setdefault((ro, r["block_id"]), dict(record_id=r["record_id"], subject_id=r["subject_id"],
                                                        first=int(r["first_epoch"]), third=int(r["night_third"]),
                                                        in_A=int(r["in_A"]), sources=set()))
        cur["sources"].add(r["arm"])
    rosters = a.rosters or sorted(anchors)
    draws = a.draws or list(range(1, 11))
    rows, vtrace, ktrace, comp = [], [], [], []

    def emit(ro, d, strat, ch):
        anc = {(rec, e) for rec, f in anchors[ro] for e in range(f, f + BLOCK)}
        th = defaultdict(int)
        for b in ch:
            I = info[(ro, b)]
            th[I["third"]] += 1
            if not I["in_A"] or {(I["record_id"], e) for e in range(I["first"], I["first"] + BLOCK)} & anc:
                fail(f"illegal block {b}")
        if len(ch) != 10 or len(set(ch)) != 10 or dict(th) != quota[ro]:
            fail(f"roster {ro} draw {d} {strat}: count or quota violated")
        for b in ch:
            I = info[(ro, b)]
            rows.append(dict(roster=ro, draw=d, strategy=strat, record_id=I["record_id"], first_epoch=I["first"],
                             last_epoch=I["first"] + BLOCK - 1, block_id=b, subject_id=I["subject_id"],
                             night_third=I["third"], sources="+".join(sorted(I["sources"]))))
        src = defaultdict(int)
        for b in ch:
            s = info[(ro, b)]["sources"]
            src["deepen" if "deepen" in s else "other_night" if "other_night" in s else "add_people"] += 1
        comp.append(dict(roster=ro, draw=d, strategy=strat, same_night_blocks=src["deepen"],
                         other_night_blocks=src["other_night"], new_person_blocks=src["add_people"],
                         subjects=len({info[(ro, b)]["subject_id"] for b in ch}),
                         nights=len({info[(ro, b)]["record_id"] for b in ch})))

    for ro in rosters:
        A = sorted(b for (r, b), I in info.items() if r == ro and I["in_A"])
        ep = lambda b: [(info[(ro, b)]["record_id"], e) for e in range(info[(ro, b)]["first"], info[(ro, b)]["first"] + BLOCK)]
        pool = sorted({k for b in A for k in ep(b)})
        pidx = {k: i for i, k in enumerate(pool)}
        Xp = F.get(pool)
        mu, sd = Xp.mean(0), np.maximum(Xp.std(0), 1e-6)

        def zf(keys):
            z = (F.get(keys) - mu) / sd
            return z / np.linalg.norm(z, axis=1, keepdims=True)

        def ctx(keys):
            prev = [(r, max(e - 1, 0)) for r, e in keys]
            nxt = [(r, min(e + 1, L[r] - 1)) for r, e in keys]
            return np.concatenate([W[0] * zf(prev), W[1] * zf(keys), W[2] * zf(nxt)], axis=1)

        Up = ctx(pool)
        tsel = np.arange(len(pool))
        if len(tsel) > N_TARGET:
            tsel = np.sort(np.random.default_rng([SEED_T, ro]).choice(len(tsel), N_TARGET, replace=False))
        T = Up[tsel]
        tkeys = [pool[i] for i in tsel]
        anc_keys = [(rec, e) for rec, f in anchors[ro] for e in range(f, f + BLOCK)]
        base = (T @ ctx(anc_keys).T).max(1)
        M = np.empty((len(A), len(tsel)), np.float32)
        for j, b in enumerate(A):
            M[j] = (T @ Up[[pidx[k] for k in ep(b)]].T).max(1)
        third_of = np.array([info[(ro, b)]["third"] for b in A])
        tie_key = np.array([f"{r}:{e:06d}" for r, e in tkeys])
        # ---- 新 V ----
        for d in draws:
            rng = np.random.default_rng([SEED_V, ro, d])
            cur, left, ch = base.copy(), dict(quota[ro]), []
            for step in range(10):
                legal = [j for j in range(len(A)) if A[j] not in ch and left.get(third_of[j], 0) > 0]
                gains = np.maximum(M[legal], cur).mean(1) - cur.mean()
                order = sorted(range(len(legal)), key=lambda i: (-gains[i], A[legal[i]]))
                pick = order[:TOP][int(rng.integers(min(TOP, len(order))))]
                j = legal[pick]
                ch.append(A[j]); left[third_of[j]] -= 1
                vtrace.append(dict(roster=ro, draw=d, step=step + 1, block_id=A[j], gain=repr(float(gains[pick])),
                                   top_gain=repr(float(gains[order[0]])), coverage_after=repr(float(np.maximum(M[j], cur).mean()))))
                cur = np.maximum(cur, M[j])
            emit(ro, d, "ctxcoverage", ch)
        # ---- 三段 k-center ----
        Dm = 1.0 - M
        d0 = 1.0 - base
        for d in draws:
            rng = np.random.default_rng([SEED_KC, ro, d])
            cur, left, ch = d0.copy(), dict(quota[ro]), []
            for step in range(10):
                legal = np.array([j for j in range(len(A)) if A[j] not in ch and left.get(third_of[j], 0) > 0])
                improvable = (Dm[legal] < cur[None, :]).any(0)
                order = np.lexsort((tie_key, -cur))
                hits = order[improvable[order]]
                skipped = int(np.argmax(improvable[order])) if hits.size else len(order)
                if hits.size:
                    t = hits[0]
                    cand = sorted(legal[Dm[legal, t] < cur[t]].tolist(), key=lambda j: (float(Dm[j, t]), A[j]))
                    j = cand[:TOP][int(rng.integers(min(TOP, len(cand))))]
                    fb, ttie = 0, int(np.sum(cur == cur[t]) > 1)
                    ctie = int(len(cand) > 1 and float(Dm[cand[0], t]) == float(Dm[cand[1], t]))
                else:
                    j = int(legal[int(rng.integers(len(legal)))]); fb, ttie, ctie, t = 1, 0, 0, -1
                ch.append(A[j]); left[third_of[j]] -= 1
                cur = np.minimum(cur, Dm[j])
                ktrace.append(dict(roster=ro, draw=d, step=step + 1, block_id=A[j], skipped_targets=skipped,
                                   target_distance_tie=ttie, candidate_tie=ctie, fallback=fb,
                                   target=f"{tkeys[t][0]}:{tkeys[t][1]}" if t >= 0 else "",
                                   max_distance_after=repr(float(cur.max())), mean_distance_after=repr(float(cur.mean()))))
            emit(ro, d, "ctxkcenter", ch)
        print(f"roster {ro:02d}: pool {len(A)} blocks, targets {len(tsel)}, anchor ctx-coverage {base.mean():.4f}", flush=True)

    rows.sort(key=lambda r: (r["roster"], r["strategy"], r["draw"], r["first_epoch"], r["record_id"]))
    keys = sorted({(r["roster"], r["draw"], r["strategy"]) for r in rows})
    files = {"context_blocks.csv": rows, "ctx_v_trace.csv": vtrace, "ctx_kcenter_trace.csv": ktrace,
             "composition_context.csv": comp,
             "unit_keys.csv": [dict(roster=k[0], draw=k[1], strategy=k[2]) for k in keys]}
    for n, data in files.items():
        wr(a.out / n, data)
    import torch
    lock = dict(purpose="C/D round 3 (three-epoch context coverage, revised plan 2026-11-29): ctxcoverage (new V) and ctxkcenter",
                similarity="s(i,j) = 0.25 cos(z[i-1],z[j-1]) + 0.5 cos(z[i],z[j]) + 0.25 cos(z[i+1],z[j+1]); physical neighbors, record-end clamp",
                seeds=dict(v_targets=SEED_T, ctxcoverage=SEED_V, ctxkcenter=SEED_KC), top_k=TOP, n_target_max=N_TARGET,
                rng_streams={"v_targets": "default_rng([2026112921, roster]).choice(n, 10000, replace=False) if n > 10000",
                             "ctxcoverage": "default_rng([2026112941, roster, draw]); integers(min(3, legal)) per step",
                             "ctxkcenter": "default_rng([2026112942, roster, draw]); integers(min(3, candidates)) per step; integers(len(legal)) on fallback"},
                versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, platform=platform.platform()),
                rosters=rosters, draws=draws, n_rows=len(rows), units=len(keys),
                inputs={p.name: sha(p) for p in (a.candidates, a.anchor, a.quotas, a.metadata, a.supplement)},
                feature_info_sha256=sha(a.cache / "features_info.json"), c_cache_sha256=sha(a.c_cache),
                code_sha256={"16_lock_context.py": sha(Path(__file__))},
                outputs={n: sha(a.out / n) for n in files},
                summary=dict(ctxkcenter_fallback_steps=sum(t["fallback"] for t in ktrace),
                             ctxkcenter_target_tie_steps=sum(t["target_distance_tie"] for t in ktrace),
                             ctxkcenter_candidate_tie_steps=sum(t["candidate_tie"] for t in ktrace),
                             ctxkcenter_mean_skipped_targets=float(np.mean([t["skipped_targets"] for t in ktrace]))),
                checks=["10 blocks per unit", "night-third quotas", "condition A only", "no anchor overlap",
                        "candidate labels never read"])
    (a.out / "context_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    (a.out / "SHA256SUMS.txt").write_text("".join(f"{sha(a.out / n)}  {n}\n" for n in list(files) + ["context_lock.json"]))
    print(f"LOCKED | context_blocks.csv sha256 {lock['outputs']['context_blocks.csv']} | {json.dumps(lock['summary'])}", flush=True)


if __name__ == "__main__":
    main()
