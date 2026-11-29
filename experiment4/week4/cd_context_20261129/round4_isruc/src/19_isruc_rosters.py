"""ISRUC 第 I 组：人员划分复现、名单生成与纯计数可行性检查（D）。

依据《CD 工作安排：ISRUC 独立验证与等权 V 预检查（修订版，2026-11-29）》第 2–4 页：
  分组   纳入人员按数值 ID 升序，Generator(PCG64(2026112901)).permutation；前 floor(n/2) 人 = 候选池，其余 = 评估池。
         （分组由 C 负责，这里只复现，以便 D 生成名单；最终以双方核对一致的名单为准。）
  网格   从专家 1 关灯段起，每 60 个完整段一块；候选窗终点 = min(开灯段, 记录末端, 关灯 + 1080 段)，不含终点；
         只收完整块。早 / 中 / 晚 = 块起点相对关灯 [0,360) / [360,720) / [720,1080) 段。
  起点   每人 4 块，只用“60/60 段专家 1 可评分”的块；Generator(PCG64(SeedSequence([2026112903, t, ID])))，
         按物理起始段升序列块，依次早、中、晚（空则跳过、不耗随机数）、补足；每次 integers(len) 取下标并移除。
         缺早、缺中或合格块不足 4 → 该组合不可行。
  名单   候选池 ID 升序，Generator(PCG64(2026112902)) 连续提案，每案 choice(ids, 5, replace=False) 后排序；
         相同组合只处理首次；按提案顺序取前 26 份可行名单，最多 10,000 个提案；不足则报告短缺，不换种子。
  追加   起点五人剩余块 + 候选池其他人的块，按（记录, 起始段）去重，排除起点块；只按物理网格计数。
         可行：N >= 10 且三段 n >= 1。配额：最大余数法 + 每段保底 1（第 3 页公式）。
只用 ID、网格和起点资格掩码，不读特征、不跑模型、不看任何分数。
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED_SPLIT, SEED_ROSTER, SEED_ANCHOR = 2026112901, 2026112902, 2026112903
BLOCK, WIN = 60, 1080
N_ROSTER, ROSTER_SIZE, N_ANCHOR, N_ADD, MAX_PROPOSALS = 26, 5, 4, 10, 10000
THIRDS = ('early', 'middle', 'late')


def fail(msg):
    print(f'ERROR: {msg}', flush=True)
    sys.exit(1)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def quotas(n, total=N_ADD):
    """第 3 页：最大余数 + 每段保底 1。返回 (q, 失败原因或 None)。"""
    N = sum(n)
    if N < total or min(n) < 1:
        return None, f'capacity N={N} n={tuple(n)}'
    a = [total * x / N for x in n]
    q = [total * x // N for x in n]
    rem = total - sum(q)
    order = sorted(range(3), key=lambda s: (-((total * n[s]) % N), s))
    for s in order[:rem]:
        q[s] += 1
    for s in range(3):
        if q[s] == 0:
            q[s] = 1
            donors = [j for j in range(3) if q[j] > 1]
            if not donors:
                return None, 'cannot satisfy floor-1'
            j = sorted(donors, key=lambda j: (-(q[j] - a[j]), j))[0]
            q[j] -= 1
    if sum(q) != total or any(not (1 <= q[s] <= n[s]) for s in range(3)):
        return None, f'quota out of range q={q} n={n}'
    return q, None


def self_test():
    assert quotas([36, 24, 20])[0] == [5, 3, 2]
    assert quotas([60, 39, 1])[0] == [6, 3, 1]
    assert quotas([60, 39, 0])[0] is None
    print('quota self-test passed: (36,24,20)->(5,3,2); (60,39,1)->(6,3,1); (60,39,0) fails', flush=True)


def build_grid(npz_dir, ids):
    """每人：块列表 [(start, third, scorable60)]。"""
    grid = {}
    for s in ids:
        z = np.load(npz_dir / f'ISRUC_I_{s:03d}.npz', allow_pickle=False)
        lab, n = z['labels'], z['signal'].shape[0]
        loff, lon = int(z['lights_off_epoch']), int(z['lights_on_epoch'])
        end = min(lon, n, loff + WIN)
        blocks = []
        for b in range(loff, end - BLOCK + 1, BLOCK):
            off = b - loff
            blocks.append((b, THIRDS[off // 360], bool(np.all((lab[b:b + BLOCK] >= 0) & (lab[b:b + BLOCK] <= 4)))))
        grid[s] = blocks
    return grid


def anchors_for(t, sid, blocks):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED_ANCHOR, t, sid])))
    elig = sorted(b for b, _, ok in blocks if ok)
    third = {b: th for b, th, _ in blocks}
    chosen = []
    for th in THIRDS:
        lst = [b for b in elig if third[b] == th and b not in chosen]
        if not lst:
            if th == 'late':
                continue
            return None, f'person {sid}: no eligible {th} block'
        chosen.append(lst.pop(int(rng.integers(len(lst)))))
    rest = [b for b in elig if b not in chosen]
    if len(chosen) + len(rest) < N_ANCHOR:
        return None, f'person {sid}: fewer than {N_ANCHOR} eligible blocks'
    while len(chosen) < N_ANCHOR:
        chosen.append(rest.pop(int(rng.integers(len(rest)))))
    return chosen, None


def run(npz_dir, meta_ids, label, out):
    ids = sorted(meta_ids)
    perm = np.random.Generator(np.random.PCG64(SEED_SPLIT)).permutation(np.array(ids))
    k = len(ids) // 2
    cand, evalp = sorted(int(x) for x in perm[:k]), sorted(int(x) for x in perm[k:])
    grid = build_grid(npz_dir, cand)
    cap_person = {s: {th: sum(1 for _, t3, _ in grid[s] if t3 == th) for th in THIRDS} for s in cand}
    all_blocks = {(s, b): th for s in cand for b, th, _ in grid[s]}

    rng = np.random.Generator(np.random.PCG64(SEED_ROSTER))
    arr = np.array(cand)
    seen, log, picked = set(), [], []
    t = 0
    while len(picked) < N_ROSTER and t < MAX_PROPOSALS:
        t += 1
        combo = tuple(sorted(int(x) for x in rng.choice(arr, ROSTER_SIZE, replace=False)))
        if combo in seen:
            log.append(dict(t=t, roster='-'.join(map(str, combo)), status='duplicate', reason=''))
            continue
        seen.add(combo)
        anch, why = {}, None
        for sid in combo:
            a, why = anchors_for(t, sid, grid[sid])
            if a is None:
                break
            anch[sid] = a
        if why:
            log.append(dict(t=t, roster='-'.join(map(str, combo)), status='reject_anchor', reason=why))
            continue
        used = {(sid, b) for sid in combo for b in anch[sid]}
        pool = {key: th for key, th in all_blocks.items() if key not in used}
        n = [sum(1 for th in pool.values() if th == T) for T in THIRDS]
        m = [sum(1 for (sid, _), th in pool.items() if th == T and sid not in combo) for T in THIRDS]
        q, why = quotas(n)
        row = dict(t=t, roster='-'.join(map(str, combo)), status='reject_append' if why else 'accepted', reason=why or '')
        log.append(row)
        if why:
            continue
        picked.append(dict(roster_no=len(picked) + 1, t=t, persons=combo,
                           anchors={sid: anch[sid] for sid in combo},
                           n=n, m=m, q=q,
                           orig_remaining=[n[i] - m[i] for i in range(3)],
                           new_shortfall=[max(0, q[i] - m[i]) for i in range(3)],
                           anchor_thirds=[sum(1 for sid in combo for b in anch[sid] if all_blocks[(sid, b)] == T) for T in THIRDS]))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'proposal_log.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['t', 'roster', 'status', 'reason'])
        w.writeheader()
        w.writerows(log)
    roster_rows, anchor_rows = [], []
    for r in picked:
        roster_rows.append(dict(roster_no=r['roster_no'], proposal_t=r['t'], persons=' '.join(map(str, r['persons'])),
                                **{f'n_{T}': r['n'][i] for i, T in enumerate(THIRDS)},
                                **{f'orig_remaining_{T}': r['orig_remaining'][i] for i, T in enumerate(THIRDS)},
                                **{f'new_{T}': r['m'][i] for i, T in enumerate(THIRDS)},
                                **{f'q_{T}': r['q'][i] for i, T in enumerate(THIRDS)},
                                **{f'new_shortfall_{T}': r['new_shortfall'][i] for i, T in enumerate(THIRDS)},
                                **{f'anchor_{T}': r['anchor_thirds'][i] for i, T in enumerate(THIRDS)}))
        for sid in r['persons']:
            for b in sorted(r['anchors'][sid]):
                anchor_rows.append(dict(roster_no=r['roster_no'], subject_id=sid, record_id=f'ISRUC_I_{sid:03d}',
                                        start_epoch=b, third=all_blocks[(sid, b)]))
    for name, rows in (('rosters.csv', roster_rows), ('anchor_blocks.csv', anchor_rows)):
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(out / 'candidate_capacity.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['subject_id', 'blocks_early', 'blocks_middle', 'blocks_late', 'eligible_blocks'])
        for s in cand:
            w.writerow([s] + [cap_person[s][T] for T in THIRDS] + [sum(ok for _, _, ok in grid[s])])

    counts = {}
    for r in picked:
        for sid in r['persons']:
            counts[sid] = counts.get(sid, 0) + 1
    overlaps = [len(set(a['persons']) & set(b['persons'])) for i, a in enumerate(picked) for b in picked[i + 1:]]
    status = {}
    for x in log:
        status[x['status']] = status.get(x['status'], 0) + 1
    summary = dict(
        scenario=label, n_included=len(ids), n_candidate=len(cand), n_evaluation=len(evalp),
        candidate_ids=cand, evaluation_ids=evalp,
        candidate_ids_sha256=sha256_bytes(','.join(map(str, cand)).encode()),
        evaluation_ids_sha256=sha256_bytes(','.join(map(str, evalp)).encode()),
        n_proposals=t, n_rosters=len(picked), shortfall=N_ROSTER - len(picked), proposal_status=status,
        persons_with_late_zero=[s for s in cand if cap_person[s]['late'] == 0],
        candidate_blocks_by_third={T: sum(cap_person[s][T] for s in cand) for T in THIRDS},
        times_selected=dict(sorted(counts.items())), n_distinct_persons=len(counts),
        pairwise_overlap_hist={str(v): overlaps.count(v) for v in range(ROSTER_SIZE + 1)},
        any_new_shortfall=any(sum(r['new_shortfall']) for r in picked),
        quota_patterns={str(k): v for k, v in
                        {tuple(r['q']): sum(1 for x in picked if x['q'] == r['q']) for r in picked}.items()},
        rosters_sha256=sha256_bytes(open(out / 'rosters.csv', 'rb').read()),
        anchor_blocks_sha256=sha256_bytes(open(out / 'anchor_blocks.csv', 'rb').read()),
    )
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1)
    print(f'[{label}] included {len(ids)} -> candidate {len(cand)} / evaluation {len(evalp)}; proposals {t}; '
          f'rosters {len(picked)}; status {status}; late-zero persons {summary["persons_with_late_zero"]}; '
          f'quota patterns {summary["quota_patterns"]}; new-person shortfall {summary["any_new_shortfall"]}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--release', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    self_test()
    rel = Path(a.release)
    meta = list(csv.DictReader(open(rel / 'isruc_I_metadata.csv')))
    qc = {r['subject_id']: r for r in csv.DictReader(open(rel / 'isruc_I_qc_extra.csv'))}
    inc = [int(r['subject_id']) for r in meta if r['included'] == '1']
    if len(inc) != 99:
        fail(f'Expected 99 included nights, got {len(inc)}')
    small = [s for s in inc if qc[str(s)]['small_header_range'] == 'True']
    if len(small) != 17:
        fail(f'Expected 17 small-range nights, got {len(small)}')
    out = Path(a.out)
    res = {}
    res['A_all99'] = run(rel / 'npz', inc, 'A_all99', out / 'A_all99')
    res['B_excl_small17'] = run(rel / 'npz', [s for s in inc if s not in small], 'B_excl_small17', out / 'B_excl_small17')
    res['A2_all_excl40'] = run(rel / 'npz', [s for s in inc if s != 40], 'A2_all_excl40', out / 'A2_all_excl40')
    json.dump({k: {kk: v[kk] for kk in ('n_included', 'n_candidate', 'n_evaluation', 'n_rosters', 'n_proposals',
                                        'proposal_status', 'n_distinct_persons', 'any_new_shortfall')}
               for k, v in res.items()}, open(out / 'scenarios_overview.json', 'w'), indent=1)
    print('ROSTER FEASIBILITY DONE', flush=True)


if __name__ == '__main__':
    main()
