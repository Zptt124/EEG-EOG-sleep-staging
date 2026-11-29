"""ISRUC 第 I 组三臂选块锁表（D）：原 V、单段 k-center、混合随机 R。

依据：CD 工作安排修订版第 2–5 页，纳排与评估口径双签（D 4be53e6 / C 7f9abcc），以及 C 对种子的确认：
  起点      2026112903（已在 19_isruc_rosters.py 中生成，本脚本只读 anchor_blocks.csv）
  原 V      目标子样本 default_rng([2026112921, 名单]).choice(n, 10000, replace=False)（n > 10,000 时，排序后使用）；
            前 3 名 default_rng([2026112922, 名单, 重复]).integers(len(top3))
  k-center  共用同一目标子样本；前 3 名 default_rng([2026112931, 名单, 重复]).integers(len(top3))；
            仅当所有合法块都不能严格改善任何目标时回退，用独立随机流 default_rng([2026112905, 名单, 重复]).integers(len(legal))
  R         default_rng([2026112904, 名单, 重复])；时段 1→3 依次，在该时段候选块（按块 ID 排序）中 choice(len, q, replace=False)

候选块全集（每份名单）：候选池 41 人在第 2 页网格上的全部完整块（起点五人同夜的剩余块 + 其余候选人的块），
  按（记录 ID, 起始段）去重，排除 20 个起点块；只按物理网格，不按可评分率筛选。块 ID = <记录>_<起始段 4 位>，候选块按块 ID 排序。
特征：C 发布的冻结 384 维（c-isruc-09-features-v01-20261129，EEG 192 + EOG 192），由 D 跨机复提逐位核验。
  每份名单用候选块全部段的均值 / 标准差（下限 1e-6）标准化，再逐段 L2 归一化；起点段用同一变换。
原 V：覆盖 = 目标段到“起点段 ∪ 已选块段”的最大余弦相似度的平均；每步在剩余配额的时段内按增益降序（并列按块 ID）取前 3 名。
k-center（第二轮规则）：距离 = 1 − 余弦；每步把目标按当前最近距离由远到近排序（并列按记录 ID、段号），
  取第一个能被任一合法块严格缩短距离的目标，对它把能缩短的合法块按块内最近距离升序（并列按块 ID）取前 3 名。
不读取任何标签（候选块与起点块都不读），不拟合模型。
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BLOCK, WIN, N_TARGET, TOP = 60, 1080, 10000, 3
SEED_T, SEED_V, SEED_KC, SEED_R, SEED_FB = 2026112921, 2026112922, 2026112931, 2026112904, 2026112905
DRAWS = range(1, 11)
THIRD_NO = {'early': 1, 'middle': 2, 'late': 3}


def fail(msg):
    print(f'ERROR: {msg}', flush=True)
    sys.exit(1)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rd(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def wr(p, rows):
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b-release', type=Path, required=True)
    ap.add_argument('--c-features', type=Path, required=True)
    ap.add_argument('--rosters-dir', type=Path, required=True, help='rosters_provisional/B_excl_small17')
    ap.add_argument('--d-signoff', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    sg = json.loads(a.d_signoff.read_text())['main_analysis']
    cand_ids = sorted(sg['candidate_pool_ids'])
    if len(cand_ids) != 41 or sha(a.rosters_dir / 'rosters.csv') != sg['rosters']['rosters_sha256'] \
            or sha(a.rosters_dir / 'anchor_blocks.csv') != sg['rosters']['anchor_blocks_sha256']:
        fail('candidate pool / roster files do not match the signed protocol')
    meta = {int(r['subject_id']): r for r in rd(a.b_release / 'isruc_I_metadata.csv')}
    cman = {r['record_id']: r for r in rd(a.c_features / 'feature_manifest.csv')}

    # ---- 网格（只用段数和关灯 / 开灯段号，不读标签）----
    grid = {}                                                   # block_id -> dict
    for s in cand_ids:
        rec = f'ISRUC_I_{s:03d}'
        if cman[rec]['role'] != 'candidate':
            fail(f'{rec} is not a candidate in the C feature package')
        n, loff, lon = int(meta[s]['n_epochs']), int(meta[s]['lights_off_epoch']), int(meta[s]['lights_on_epoch'])
        end = min(lon, n, loff + WIN)
        for b in range(loff, end - BLOCK + 1, BLOCK):
            grid[f'{rec}_{b:04d}'] = dict(record_id=rec, subject_id=s, first=b, third=(b - loff) // 360 + 1)

    feats = {}

    def F(rec):
        if rec not in feats:
            p = a.c_features / 'night_features' / f'{rec}.npy'
            if sha(p) != cman[rec]['features_sha256']:
                fail(f'{rec}: feature file sha mismatch')
            x = np.load(p)
            if x.shape != (int(cman[rec]['epochs']), 384) or x.dtype != np.float32 or not np.isfinite(x).all():
                fail(f'{rec}: bad features {x.shape} {x.dtype}')
            feats[rec] = x
        return feats[rec]

    rosters = {int(r['roster_no']): r for r in rd(a.rosters_dir / 'rosters.csv')}
    anchors = defaultdict(list)
    for r in rd(a.rosters_dir / 'anchor_blocks.csv'):
        anchors[int(r['roster_no'])].append(f"{r['record_id']}_{int(r['start_epoch']):04d}")
    if sorted(rosters) != list(range(1, 27)) or any(len(anchors[k]) != 20 for k in rosters):
        fail('expect 26 rosters x 20 anchor blocks')

    rows, cand_rows, vtrace, ktrace, comp = [], [], [], [], []
    first_unit = {}
    for ro in sorted(rosters):
        R = rosters[ro]
        persons = [int(x) for x in R['persons'].split()]
        q = {1: int(R['q_early']), 2: int(R['q_middle']), 3: int(R['q_late'])}
        anc = anchors[ro]
        if any(b not in grid for b in anc):
            fail(f'roster {ro}: anchor block off grid')
        A = sorted(b for b in grid if b not in set(anc))
        n_by = {t: sum(grid[b]['third'] == t for b in A) for t in (1, 2, 3)}
        if [n_by[1], n_by[2], n_by[3]] != [int(R['n_early']), int(R['n_middle']), int(R['n_late'])]:
            fail(f'roster {ro}: capacity differs from the signed roster table')
        for b in A:
            cand_rows.append(dict(roster=ro, block_id=b, record_id=grid[b]['record_id'], subject_id=grid[b]['subject_id'],
                                  first_epoch=grid[b]['first'], night_third=grid[b]['third'],
                                  anchor_person=int(grid[b]['subject_id'] in persons)))
        ep = lambda b: (grid[b]['record_id'], grid[b]['first'])
        Xb = np.stack([F(grid[b]['record_id'])[grid[b]['first']:grid[b]['first'] + BLOCK] for b in A])   # [nA,60,384]
        Xp = Xb.reshape(-1, 384)
        mu, sd = Xp.mean(0), np.maximum(Xp.std(0), 1e-6)

        def unit(x):
            z = (x - mu) / sd
            return (z / np.linalg.norm(z, axis=-1, keepdims=True)).astype(np.float32)

        Zp = unit(Xp)
        pool_keys = [(grid[b]['record_id'], grid[b]['first'] + i) for b in A for i in range(BLOCK)]
        order_keys = sorted(range(len(pool_keys)), key=lambda i: pool_keys[i])     # 候选段按（记录, 段号）排序
        Zs = Zp[order_keys]
        skeys = [pool_keys[i] for i in order_keys]
        tsel = np.arange(len(skeys))
        if len(tsel) > N_TARGET:
            tsel = np.sort(np.random.default_rng([SEED_T, ro]).choice(len(tsel), N_TARGET, replace=False))
        T = Zs[tsel]
        tkeys = [skeys[i] for i in tsel]
        Za = unit(np.concatenate([F(grid[b]['record_id'])[grid[b]['first']:grid[b]['first'] + BLOCK] for b in anc]))
        sim0 = (T @ Za.T).max(1)
        Zb = Zp.reshape(len(A), BLOCK, 384)
        S = np.stack([(T @ Zb[j].T).max(1) for j in range(len(A))])                 # [nA, nT] 块到目标的最大相似度
        third_of = np.array([grid[b]['third'] for b in A])

        def emit(d, strat, chosen):
            th = defaultdict(int)
            for b in chosen:
                th[grid[b]['third']] += 1
            if len(set(chosen)) != 10 or dict(th) != {k: v for k, v in q.items() if v} or set(chosen) & set(anc):
                fail(f'roster {ro} draw {d} {strat}: quota / count / anchor overlap violated')
            for b in chosen:
                rows.append(dict(roster=ro, draw=d, strategy=strat, block_id=b, record_id=grid[b]['record_id'],
                                 subject_id=grid[b]['subject_id'], first_epoch=grid[b]['first'],
                                 last_epoch=grid[b]['first'] + BLOCK - 1, night_third=grid[b]['third'],
                                 anchor_person=int(grid[b]['subject_id'] in persons)))
            comp.append(dict(roster=ro, draw=d, strategy=strat,
                             anchor_person_blocks=sum(grid[b]['subject_id'] in persons for b in chosen),
                             new_person_blocks=sum(grid[b]['subject_id'] not in persons for b in chosen),
                             subjects=len({grid[b]['subject_id'] for b in chosen}),
                             nights=len({grid[b]['record_id'] for b in chosen})))
            if d == 1:
                first_unit.setdefault(strat, {})[ro] = sorted(chosen)

        for d in DRAWS:
            # ---- R ----
            rng = np.random.default_rng([SEED_R, ro, d])
            ch = []
            for t in (1, 2, 3):
                pool = [b for b in A if grid[b]['third'] == t]
                ch += [pool[i] for i in rng.choice(len(pool), q[t], replace=False)]
            emit(d, 'random', ch)

            # ---- 原 V ----
            rng = np.random.default_rng([SEED_V, ro, d])
            cur, left, ch = sim0.copy(), dict(q), []
            for step in range(10):
                legal = [j for j in range(len(A)) if A[j] not in ch and left[third_of[j]] > 0]
                g = np.maximum(S[legal], cur).mean(1) - cur.mean()
                order = sorted(range(len(legal)), key=lambda i: (-g[i], A[legal[i]]))
                top = order[:TOP]
                k = top[int(rng.integers(len(top)))]
                j = legal[k]
                ch.append(A[j])
                left[third_of[j]] -= 1
                cur = np.maximum(cur, S[j])
                vtrace.append(dict(roster=ro, draw=d, step=step + 1, block_id=A[j], rank_picked=top.index(k) + 1,
                                   top3=' '.join(A[legal[i]] for i in top), gain=repr(float(g[k])),
                                   coverage_after=repr(float(cur.mean()))))
            emit(d, 'coverage', ch)

            # ---- 单段 k-center ----
            rng = np.random.default_rng([SEED_KC, ro, d])
            rfb = np.random.default_rng([SEED_FB, ro, d])
            cur, left, ch = 1.0 - sim0, dict(q), []
            tie_key = np.array([f'{r}:{e:06d}' for r, e in tkeys])
            for step in range(10):
                legal = np.array([j for j in range(len(A)) if A[j] not in ch and left[third_of[j]] > 0])
                Dl = 1.0 - S[legal]
                improvable = (Dl < cur[None, :]).any(0)
                order = np.lexsort((tie_key, -cur))
                hits = order[improvable[order]]
                if hits.size:
                    t = int(hits[0])
                    skipped = int(np.argmax(improvable[order]))
                    cand = legal[(1.0 - S[legal, t]) < cur[t]]
                    cand = sorted(cand.tolist(), key=lambda j: (float(1.0 - S[j, t]), A[j]))
                    top = cand[:TOP]
                    k = int(rng.integers(len(top)))
                    j, fb = top[k], 0
                    cand_tie = len(cand) > 1 and float(1.0 - S[cand[0], t]) == float(1.0 - S[cand[1], t])
                else:
                    t, skipped, k, cand_tie = -1, len(order), -1, False
                    j, fb = int(legal[int(rfb.integers(len(legal)))]), 1
                ch.append(A[j])
                left[third_of[j]] -= 1
                cur = np.minimum(cur, 1.0 - S[j])
                ktrace.append(dict(roster=ro, draw=d, step=step + 1, block_id=A[j], fallback=fb,
                                   target=f'{tkeys[t][0]}:{tkeys[t][1]}' if t >= 0 else '', skipped_targets=skipped,
                                   rank_picked=k + 1 if k >= 0 else '', candidate_tie=int(cand_tie),
                                   max_distance_after=repr(float(cur.max())), mean_distance_after=repr(float(cur.mean()))))
            emit(d, 'kcenter', ch)
        fbs = sum(t['fallback'] for t in ktrace if t['roster'] == ro)
        print(f'roster {ro:02d}: persons {persons} quota {q} candidate blocks {len(A)} ({n_by}) epochs {len(skeys)} '
              f'targets {len(tsel)} | kcenter fallbacks {fbs}', flush=True)

    rows.sort(key=lambda r: (r['roster'], r['strategy'], r['draw'], r['block_id']))
    outs = dict(arm_blocks=rows, candidate_blocks=cand_rows, v_trace=vtrace, kcenter_trace=ktrace, composition=comp)
    for n, data in outs.items():
        wr(a.out / f'{n}.csv', data)
    first = [dict(strategy=s, roster=1, draw=1, blocks=' '.join(first_unit[s][1])) for s in ('coverage', 'kcenter', 'random')]
    wr(a.out / 'first_units.csv', first)
    mean = lambda strat, key: float(np.mean([c[key] for c in comp if c['strategy'] == strat]))
    lock = dict(
        purpose='ISRUC-I round 4: three-arm block tables (original V, single-epoch k-center, mixed random R); label-blind',
        protocol=dict(d_signoff_sha256=sha(a.d_signoff), c_signoff_commit='7f9abcc', d_signoff_commit='4be53e6'),
        seeds=dict(anchors=2026112903, v_targets=SEED_T, v_top3=SEED_V, kcenter_top3=SEED_KC,
                   kcenter_fallback=SEED_FB, random=SEED_R),
        rng_streams={
            'v_targets': 'np.random.default_rng([2026112921, roster]).choice(n_pool_epochs, 10000, replace=False), sorted; '
                         'pool epochs ordered by (record_id, epoch_index); shared by V and k-center',
            'v_top3': 'np.random.default_rng([2026112922, roster, draw]).integers(len(top3)) once per step',
            'kcenter_top3': 'np.random.default_rng([2026112931, roster, draw]).integers(len(top3)) on non-fallback steps only',
            'kcenter_fallback': 'np.random.default_rng([2026112905, roster, draw]).integers(len(legal)) only when no legal block '
                                'strictly improves any target',
            'random': 'np.random.default_rng([2026112904, roster, draw]); thirds 1,2,3 in order; '
                      'choice(len(third_pool), quota, replace=False) over the third pool sorted by block_id'},
        candidate_ordering='block_id = <record_id>_<first_epoch:04d>; candidate blocks sorted by block_id; '
                           'V ties broken by block_id; k-center targets far-to-near with ties by (record_id, epoch_index), '
                           'candidate blocks near-to-far with ties by block_id',
        candidate_set='all complete grid blocks of the 41 candidate-pool persons (lights-off aligned 60-epoch blocks, '
                      'window end = min(lights_on, n_epochs, lights_off + 1080), exclusive), deduplicated, minus the 20 anchors; '
                      'physical grid only, no scorability filter',
        standardization='per roster: mean / std (floor 1e-6) over all candidate-block epochs, then per-epoch L2 norm; anchors use the same transform',
        draws=list(DRAWS), top_k=TOP, n_target_max=N_TARGET, n_rows=len(rows),
        kcenter_fallback_steps=sum(t['fallback'] for t in ktrace),
        kcenter_candidate_tie_steps=sum(t['candidate_tie'] for t in ktrace),
        mean_composition={s: dict(subjects=mean(s, 'subjects'), nights=mean(s, 'nights'),
                                  new_person_blocks=mean(s, 'new_person_blocks'))
                          for s in ('coverage', 'kcenter', 'random')},
        inputs={'rosters.csv': sha(a.rosters_dir / 'rosters.csv'), 'anchor_blocks.csv': sha(a.rosters_dir / 'anchor_blocks.csv'),
                'isruc_I_metadata.csv': sha(a.b_release / 'isruc_I_metadata.csv'),
                'feature_manifest.csv': sha(a.c_features / 'feature_manifest.csv'),
                'feature_index.csv': sha(a.c_features / 'feature_index.csv')},
        code_sha256={'22_isruc_lock_arms.py': sha(Path(__file__))},
        outputs={f'{n}.csv': sha(a.out / f'{n}.csv') for n in list(outs) + ['first_units']},
        checks=['26 rosters x 10 draws x 3 arms x 10 blocks', 'quotas per third equal the signed roster table',
                'no overlap with anchors', 'capacities equal the signed roster table', 'feature files match C manifest',
                'labels never read'],
        labels_read=False, formal_fits=0, scores_computed=0)
    (a.out / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(f"LOCKED rows {len(rows)} | kcenter fallback steps {lock['kcenter_fallback_steps']} | "
          f"arm_blocks.csv {lock['outputs']['arm_blocks.csv'][:12]}", flush=True)
    print(f"mean composition {lock['mean_composition']}", flush=True)


if __name__ == '__main__':
    main()
