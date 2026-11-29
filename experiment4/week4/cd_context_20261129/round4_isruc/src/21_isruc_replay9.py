"""ISRUC 09 特征的 D 异机复提验收（独立实现：只用 D 自己的 09 / 04 / w4d_common，不用 C 的 extract_09.py）。

  1. 由双方签出的 82 晚主分析 ID 独立推出探针：按数值 ID 取首、下中位、末三晚，各取首、下中位、末完整段；
     与 C 的 replay_9_manifest.csv 核对段键。
  2. 直接读 B 发布的原始 NPZ（核对散列），对这三晚整夜按 09 的方式（从第 0 段起每 32 段一批，
     transform_uv -> gate_activations -> pooled -> 第 10–12 层列）提取 EEG、EOG 各 192 维。
  3. 与 C 的 9 × 384 参考值、以及 C 全量包中这三晚的全部段比较：先查逐位，再按方案容差
     |差| <= 1e-5 + 1e-4 × |参考值|，记录最大绝对差与超限维数。
  4. 核对 C 全量包：99 晚、每晚行数 = B NPZ 段数、角色与签出一致、文件散列与 manifest 一致、索引无标签列。
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

LAYERS, POOL_SEC, BATCH = (10, 11, 12), 1, 32
CKPT_SHA = '21c8514ea7761ef383d70b3e26ac19ea33ad0e7ccacfe690812ad359b0118e5b'
ATOL, RTOL = 1e-5, 1e-4


def fail(msg):
    print(f'ERROR: {msg}', flush=True)
    sys.exit(1)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def compare(mine, ref):
    d = np.abs(mine.astype(np.float64) - ref.astype(np.float64))
    over = d > ATOL + RTOL * np.abs(ref.astype(np.float64))
    return dict(bitwise_equal=bool(np.array_equal(mine, ref)), max_abs_diff=float(d.max()),
                dims_over_tolerance=int(over.sum()), n_values=int(d.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, required=True, help='D exp_d_pretrain/src (09, 04, w4d_common)')
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--b-release', type=Path, required=True)
    ap.add_argument('--c-features', type=Path, required=True, help='unpacked isruc_09_features')
    ap.add_argument('--c-replay', type=Path, required=True, help='unpacked replay_9_handoff')
    ap.add_argument('--d-signoff', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(a.src))
    import w4d_common as C
    spec = importlib.util.spec_from_file_location('w4_extract', a.src / '04_extract_features.py')
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    src_sha = {f: sha(a.src / f) for f in ('09_extract_shared_cache.py', '04_extract_features.py', 'w4d_common.py', 'w4d_model.py')}

    sg = json.loads(a.d_signoff.read_text())['main_analysis']
    small = json.loads(a.d_signoff.read_text())['sensitivity_analysis']['small_range_nights']
    main_ids = sorted(sg['candidate_pool_ids'] + sg['evaluation_pool_ids'])
    if len(main_ids) != 82:
        fail('expected 82 main-analysis IDs')
    probe_ids = [main_ids[0], main_ids[(len(main_ids) - 1) // 2], main_ids[-1]]

    meta = {int(r['subject_id']): r for r in csv.DictReader(open(a.b_release / 'isruc_I_metadata.csv'))}
    probes = []
    for s in probe_ids:
        n = int(meta[s]['n_epochs'])
        for e in (0, (n - 1) // 2, n - 1):
            probes.append((f'ISRUC_I_{s:03d}', e))
    cman = list(csv.DictReader(open(a.c_replay / 'replay_9_manifest.csv')))
    c_keys = [(r['record_id'], int(r['epoch_index'])) for r in cman]
    if c_keys != probes:
        fail(f'probe keys differ: D {probes} vs C {c_keys}')
    print(f'probe IDs {probe_ids}; 9 probe keys equal to C manifest', flush=True)

    if sha(a.checkpoint) != CKPT_SHA:
        fail('checkpoint sha mismatch')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, ck, opts = X.load_model(a.checkpoint, 'ema_model')
    model = model.cuda()
    d = model.d_model
    cols = slice((LAYERS[0] - 1) * d, LAYERS[-1] * d)

    def extract(sig_mod, mi):
        x_all = C.transform_uv(sig_mod)
        S = []
        for b in range(0, len(x_all), BATCH):
            x = torch.from_numpy(x_all[b:b + BATCH, None, :]).cuda()
            act, _ = X.gate_activations(model, x, mi, X.DIFFUSION_T)
            s, _ = X.pooled(act, POOL_SEC)
            S.append(s[:, cols].cpu().numpy())
        return np.concatenate(S).astype(np.float32)

    ref9 = np.load(a.c_replay / 'replay_9_reference.npy')
    if ref9.shape != (9, 384) or ref9.dtype != np.float32:
        fail(f'bad reference {ref9.shape} {ref9.dtype}')
    mine9, nights = [], {}
    for s in probe_ids:
        rec = f'ISRUC_I_{s:03d}'
        f = a.b_release / 'npz' / f'{rec}.npz'
        if sha(f) != meta[s]['npz_sha256']:
            fail(f'{rec}: B npz sha mismatch')
        sig = np.load(f)['signal']
        feat = np.concatenate([extract(sig[:, 0, :], C.MODALITIES['eeg']), extract(sig[:, 1, :], C.MODALITIES['eog'])], 1)
        if not np.isfinite(feat).all():
            fail(f'{rec}: non-finite features')
        cfull = np.load(a.c_features / 'night_features' / f'{rec}.npy')
        nights[rec] = dict(n_epochs=int(len(feat)), c_shape=list(cfull.shape), c_dtype=str(cfull.dtype),
                           **compare(feat, cfull) if cfull.shape == feat.shape else dict(shape_mismatch=True))
        for r, e in probes:
            if r == rec:
                mine9.append(feat[e])
        print(f'{rec}: {nights[rec]}', flush=True)
    mine9 = np.stack(mine9)
    per_seg = [dict(record_id=r, epoch_index=e, **compare(mine9[i], ref9[i])) for i, (r, e) in enumerate(probes)]
    overall9 = compare(mine9, ref9)
    np.save(a.out / 'D_replay_9.npy', mine9)

    # ---- C 全量包核对 ----
    man = list(csv.DictReader(open(a.c_features / 'feature_manifest.csv')))
    idx_cols = list(csv.DictReader(open(a.c_features / 'feature_index.csv')).fieldnames)
    roles = {}
    for r in csv.DictReader(open(a.c_features / 'feature_index.csv')):
        roles.setdefault(r.get('record_id'), r.get('role'))
    exp_role = {**{f'ISRUC_I_{s:03d}': 'candidate' for s in sg['candidate_pool_ids']},
                **{f'ISRUC_I_{s:03d}': 'main_evaluation' for s in sg['evaluation_pool_ids']},
                **{f'ISRUC_I_{s:03d}': 'small_range_evaluation' for s in small}}
    pack = dict(n_manifest_rows=len(man), index_columns=idx_cols,
                label_column_present=any(c.lower() in ('y_true', 'label', 'labels', 'stage') for c in idx_cols),
                roles_match_signoff=(roles == exp_role), file_sha_ok=0, rows_eq_b_epochs=0)
    mcols = list(man[0])
    for r in man:
        rec = r.get('record_id')
        p = a.c_features / 'night_features' / f'{rec}.npy'
        shakey = 'features_sha256' if 'features_sha256' in mcols else None
        if shakey and sha(p) == r[shakey]:
            pack['file_sha_ok'] += 1
        s = int(rec.split('_')[-1])
        if np.load(p, mmap_mode='r').shape == (int(meta[s]['n_epochs']), 384):
            pack['rows_eq_b_epochs'] += 1
    pack['manifest_columns'] = mcols
    passed = (overall9['dims_over_tolerance'] == 0 and all(v.get('dims_over_tolerance', 1) == 0 for v in nights.values())
              and pack['roles_match_signoff'] and pack['file_sha_ok'] == 99 and pack['rows_eq_b_epochs'] == 99
              and not pack['label_column_present'])
    rec_out = dict(passed=passed, scope='ISRUC 9-segment cross-machine re-extraction by the script provider (D)',
                   implementation='D own 09/04/w4d_common at commit 76779ea; C extract_09.py not used',
                   source_sha256=src_sha, checkpoint_sha256=CKPT_SHA, batch_epochs=BATCH,
                   tolerance=f'|diff| <= {ATOL} + {RTOL} * |ref|', probe_ids=probe_ids,
                   nine_segments=overall9, per_segment=per_seg, full_nights_vs_C=nights, c_package=pack,
                   inputs=dict(c_reference_sha256=sha(a.c_replay / 'replay_9_reference.npy'),
                               c_manifest_sha256=sha(a.c_replay / 'replay_9_manifest.csv'),
                               d_signoff_sha256=sha(a.d_signoff)),
                   output_D_replay_9_sha256=sha(a.out / 'D_replay_9.npy'),
                   torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(0),
                   formal_fits=0, scores_computed=0)
    (a.out / 'D_replay_9_receipt.json').write_text(json.dumps(rec_out, indent=1) + '\n')
    print(f'9 segments: {overall9}', flush=True)
    print(f'C package: {pack}', flush=True)
    print(f'PASSED={passed}', flush=True)


if __name__ == '__main__':
    main()
