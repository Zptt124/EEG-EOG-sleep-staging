"""等权 V 无标签预检查的 D 独立复核（不读 C 的 run.py，按 CD 工作安排修订版第 6 页文字实现）。

沿用 02_lock_selections.py 的原 V：候选池单段特征按池标准化、L2 归一化；目标子样本 <= 10,000（default_rng([2026112921, 名单])）；
起点覆盖为初值；每步在时段配额内选平均覆盖增益前 3 名，用 default_rng([2026112922, 名单, 重复]) 等概率取 1。
等权 V：覆盖 = 先在每个人的目标段内取平均，再对人平均；其他全部相同（同目标、同起点、同块全集、同配额、同随机流）。
  1. 沿原 V 路径逐步，用两种目标对同一合法集合排序，记录前 3 名交集大小。
  2. 两条路径各自走完（同名单、同重复、同种子），记录 10 个最终块中的共享数、覆盖人数、夜数、时段。
  3. 门槛：名单内 10 次重复的平均替换数（10 − 共享），26 份名单取中位数；>= 2 → 准备 HMC。
只挑块，不拟合模型，不读任何标签。
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

BLOCK, N_TARGET, TOP = 60, 10000, 3
SEED_T, SEED_V = 2026112921, 2026112922
DRAWS = range(1, 11)


def fail(msg):
    print(f'ERROR: {msg}', flush=True)
    sys.exit(1)


def rd(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def wr(p, rows):
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Features:
    def __init__(self, cache, supplements):
        info = json.loads((cache / 'features_info.json').read_text())
        if sha(cache / 'index.csv') != info['index_sha256']:
            fail('shared index hash mismatch')
        self.arrays = [np.load(cache / f'{m}_std.npy', mmap_mode='r') for m in ('eeg', 'eog')]
        self.pos = {(r['record_id'], int(r['epoch_index'])): i for i, r in enumerate(rd(cache / 'index.csv'))}
        self.extra = {}
        for d in supplements:
            for f in sorted(glob.glob(str(d / '*.npz'))):
                z = np.load(f)
                rec = os.path.basename(f)[:6]
                for e, x in zip(z['missing_epoch'], z['x']):
                    k = (rec, int(e))
                    if k not in self.pos:
                        self.extra[k] = np.asarray(x, np.float32)

    def get(self, keys):
        out = np.empty((len(keys), 384), np.float32)
        for j, k in enumerate(keys):
            if k in self.pos:
                i = self.pos[k]
                out[j] = np.concatenate([self.arrays[0][i], self.arrays[1][i]])
            elif k in self.extra:
                out[j] = self.extra[k]
            else:
                fail(f'missing frozen feature {k}')
        return out


def epochs_of(rec, first):
    return [(rec, e) for e in range(first, first + BLOCK)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--anchor', type=Path, required=True)
    ap.add_argument('--quotas', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--supplement', type=Path, action='append', default=[])
    ap.add_argument('--historical-blocks', type=Path, required=True, help='selection_lock/D_blocks.csv')
    ap.add_argument('--c-summary', type=Path, default=None)
    ap.add_argument('--c-paired', type=Path, default=None)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    anchors = defaultdict(list)
    for r in rd(a.anchor):
        anchors[int(r['roster'])].append((r['record_id'], int(r['first_epoch'])))
    rosters = sorted(anchors)
    quota = defaultdict(dict)
    for r in rd(a.quotas):
        quota[int(r['roster'])][int(r['night_third'])] = int(r['quota'])
    info, blocks = {}, defaultdict(set)
    for r in rd(a.candidates):
        ro = int(r['roster'])
        if ro not in anchors:
            continue
        info.setdefault((ro, r['block_id']), dict(record_id=r['record_id'], subject_id=r['subject_id'],
                                                  first=int(r['first_epoch']), third=int(r['night_third']),
                                                  in_A=int(r['in_A'])))
        blocks[ro].add(r['block_id'])
    hist = defaultdict(list)
    for r in rd(a.historical_blocks):
        if r['strategy'] == 'coverage':
            hist[(int(r['roster']), int(r['draw']))].append(r['block_id'])
    feats = Features(a.cache, a.supplement)
    rec_subj = {v['record_id']: v['subject_id'] for v in info.values()}
    for ro in rosters:
        for rec, _ in anchors[ro]:
            if rec not in rec_subj:
                fail(f'anchor record {rec} has no subject mapping')

    paired, top3_rows, weights, path_ok = [], [], [], 0
    for ro in rosters:
        A = sorted(b for b in blocks[ro] if info[(ro, b)]['in_A'])
        pool_keys = sorted({k for b in A for k in epochs_of(info[(ro, b)]['record_id'], info[(ro, b)]['first'])})
        anc_keys = [k for rec, f in anchors[ro] for k in epochs_of(rec, f)]
        Xp = feats.get(pool_keys)
        mu, sd = Xp.mean(0), np.maximum(Xp.std(0), 1e-6)
        pidx = {k: i for i, k in enumerate(pool_keys)}

        def unit(x):
            z = (x - mu) / sd
            return z / np.linalg.norm(z, axis=1, keepdims=True)

        Zp = unit(Xp)
        tsel = np.arange(len(pool_keys))
        if len(tsel) > N_TARGET:
            tsel = np.sort(np.random.default_rng([SEED_T, ro]).choice(len(tsel), N_TARGET, replace=False))
        T = torch.from_numpy(Zp[tsel])
        base = (T @ torch.from_numpy(unit(feats.get(anc_keys))).T).max(1).values.numpy()
        M = np.empty((len(A), len(tsel)), np.float32)
        for j, b in enumerate(A):
            ids = [pidx[k] for k in epochs_of(info[(ro, b)]['record_id'], info[(ro, b)]['first'])]
            M[j] = (T @ torch.from_numpy(Zp[ids]).T).max(1).values.numpy()

        # 目标段所属的人 -> 等权矩阵 W：coverage_eq = (cov @ W)，W[t] = 1 / (n_persons * n_t(person))
        tsubj = np.array([rec_subj[pool_keys[i][0]] for i in tsel])
        persons, cnt = np.unique(tsubj, return_counts=True)
        nmap = dict(zip(persons, cnt))
        W = np.array([1.0 / (len(persons) * nmap[s]) for s in tsubj])
        all_persons = sorted({info[(ro, b)]['subject_id'] for b in A})
        for s, c in zip(persons, cnt):
            weights.append(dict(roster=ro, subject_id=s, n_targets=int(c), original_weight=c / len(tsel),
                                equal_weight=1 / len(persons)))
        absent = sorted(set(all_persons) - set(persons))

        def score(cur, legal, eq):
            cov = np.maximum(M[legal], cur)
            if eq:
                return cov @ W - float(cur @ W)
            return cov.mean(1) - cur.mean()

        def greedy(d, eq, trace=None):
            rng = np.random.default_rng([SEED_V, ro, d])
            cur, left, ch = base.copy(), dict(quota[ro]), []
            for step in range(10):
                legal = [j for j, b in enumerate(A) if A[j] not in ch and left.get(info[(ro, b)]['third'], 0) > 0]
                g = score(cur, legal, eq)
                order = sorted(range(len(legal)), key=lambda i: (-g[i], A[legal[i]]))
                if trace is not None:
                    g2 = score(cur, legal, True)
                    o2 = sorted(range(len(legal)), key=lambda i: (-g2[i], A[legal[i]]))
                    trace.append(dict(roster=ro, draw=d, step=step + 1,
                                      top3_overlap=len({legal[i] for i in order[:TOP]} & {legal[i] for i in o2[:TOP]})))
                top = order[:TOP]
                j = legal[top[int(rng.integers(len(top)))]]
                ch.append(A[j])
                left[info[(ro, A[j])]['third']] -= 1
                cur = np.maximum(cur, M[j])
            return ch

        for d in DRAWS:
            orig = greedy(d, False, top3_rows)
            if sorted(orig) == sorted(hist[(ro, d)]):
                path_ok += 1
            eq = greedy(d, True)
            comp = lambda ch: dict(people=len({info[(ro, b)]['subject_id'] for b in ch}),
                                   nights=len({info[(ro, b)]['record_id'] for b in ch}),
                                   **{f'third{t}': sum(info[(ro, b)]['third'] == t for b in ch) for t in (1, 2, 3)})
            co, ce = comp(orig), comp(eq)
            shared = len(set(orig) & set(eq))
            paired.append(dict(roster=ro, draw=d, shared=shared, replaced=10 - shared,
                               **{f'orig_{k}': v for k, v in co.items()}, **{f'equal_{k}': v for k, v in ce.items()},
                               orig_blocks=' '.join(orig), equal_blocks=' '.join(eq)))
        rm = np.mean([p['replaced'] for p in paired if p['roster'] == ro])
        print(f'roster {ro:02d}: targets {len(tsel)} persons {len(persons)} absent {absent} mean replaced {rm:.1f}', flush=True)

    per_roster = {ro: float(np.mean([p['replaced'] for p in paired if p['roster'] == ro])) for ro in rosters}
    med = float(np.median(list(per_roster.values())))
    hist3 = {str(k): sum(1 for r in top3_rows if r['top3_overlap'] == k) for k in range(4)}
    wr(a.out / 'D_paired_draws.csv', paired)
    wr(a.out / 'D_original_path_top3.csv', top3_rows)
    wr(a.out / 'D_target_weights.csv', weights)
    res = dict(
        rosters=len(rosters), paired_draws=len(paired), historical_paths_reproduced=path_ok,
        median_replaced_blocks=med, mean_replaced_blocks=float(np.mean([p['replaced'] for p in paired])),
        roster_mean_replaced_blocks={str(k): v for k, v in per_roster.items()},
        decision='prepare_hmc' if med >= 2 else 'archive_and_stop', threshold=2,
        top3_overlap_histogram=hist3,
        mean_people=dict(original=float(np.mean([p['orig_people'] for p in paired])),
                         equal=float(np.mean([p['equal_people'] for p in paired]))),
        mean_nights=dict(original=float(np.mean([p['orig_nights'] for p in paired])),
                         equal=float(np.mean([p['equal_nights'] for p in paired]))),
        original_weight_range=[min(w['original_weight'] for w in weights), max(w['original_weight'] for w in weights)],
        code_sha256=sha(Path(__file__)),
        inputs={p.name: sha(p) for p in (a.candidates, a.anchor, a.quotas, a.historical_blocks)},
    )
    if a.c_summary:
        c = json.loads(a.c_summary.read_text())
        res['vs_C'] = dict(C_median=c['median_replaced_blocks'], C_mean=c['mean_replaced_blocks'],
                           C_top3=c['top3_overlap_histogram'],
                           median_equal=abs(c['median_replaced_blocks'] - med) < 1e-9,
                           top3_equal=c['top3_overlap_histogram'] == hist3,
                           roster_means_equal=all(abs(c['roster_mean_replaced_blocks'][k] - v) < 1e-9
                                                  for k, v in res['roster_mean_replaced_blocks'].items()))
    if a.c_paired:
        cp = rd(a.c_paired)
        print(f'C paired_draws columns: {list(cp[0])}', flush=True)
    (a.out / 'D_equal_v_check.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('historical_paths_reproduced', 'median_replaced_blocks', 'mean_replaced_blocks',
                                          'top3_overlap_histogram', 'mean_people', 'mean_nights', 'decision')}), flush=True)
    if 'vs_C' in res:
        print(f"vs C: {res['vs_C']}", flush=True)
    print('EQUAL V CHECK DONE', flush=True)


if __name__ == '__main__':
    main()
