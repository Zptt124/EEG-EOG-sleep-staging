"""ISRUC 第 I 组预处理验收（D，独立实现，不 import B 的任何代码）。

验收内容（CD 工作安排修订版第 2 页“D 抽查”）：
  1. 全部 99 个 NPZ：键名、形状 (n,2,3000)、float32、epoch_index = 0..n-1、标签码、关灯/开灯段号范围、
     与元数据表的段数、关灯/开灯、NPZ 散列一致。
  2. 关灯/开灯段号：用 D 先前独立下载的 87 份专家 1 xlsx，自写 xlsx(XML) 解析，扫描全部单元格找 L Out / L On，
     与 NPZ 逐晚对比。
  3. 12 号整夜（属于“小量程”组）：用 MNE 独立读原始 .rec，F4-A1、(LOC-A2)-(ROC-A1)，200->100 Hz
     resample_poly(1,2)，与 NPZ 信号逐段比；同时核对 EDF 头的物理量程。
  4. 每晚幅度：EEG / EOG 每段 std 的中位数，列出与 B 标注的 17 晚“小量程”组是否一致。
只读信号与标注做格式核对，不跑模型、不算任何分期分数。
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
RX_OFF = re.compile(r'l\s*out', re.I)
RX_ON = re.compile(r'l\s*on\b', re.I)


def fail(msg):
    print(f'ERROR: {msg}', flush=True)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def xlsx_rows(path):
    """最小 xlsx 解析：返回第一个工作表的行（字符串列表）。"""
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', NS):
                shared.append(''.join(t.text or '' for t in si.iter('{%s}t' % NS['m'])))
        sheets = sorted(n for n in z.namelist() if re.match(r'xl/worksheets/sheet\d+\.xml$', n))
        root = ET.fromstring(z.read(sheets[0]))
    rows = []
    for r in root.iter('{%s}row' % NS['m']):
        vals = []
        for c in r.findall('m:c', NS):
            v = c.find('m:v', NS)
            t = c.get('t')
            if t == 's' and v is not None:
                vals.append(shared[int(v.text)])
            elif t == 'inlineStr':
                vals.append(''.join(x.text or '' for x in c.iter('{%s}t' % NS['m'])))
            else:
                vals.append(v.text if v is not None else '')
        rows.append(vals)
    return rows


def is_num(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def lights_from_xlsx(path):
    rows = [r for r in xlsx_rows(path) if any(x.strip() for x in r)]
    if rows and not is_num(rows[0][0] if rows[0] else ''):
        rows = rows[1:]                                       # 表头（含损坏表头）
    off = [i for i, r in enumerate(rows) if any(RX_OFF.search(x or '') for x in r)]
    on = [i for i, r in enumerate(rows) if any(RX_ON.search(x or '') for x in r)]
    return off, on, len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--release', required=True)
    p.add_argument('--xlsx-dir', required=True)
    p.add_argument('--raw12', required=True, help='folder with 12.rec')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    rel, out = Path(a.release), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = {int(r['subject_id']): r for r in csv.DictReader(open(rel / 'isruc_I_metadata.csv'))}
    qc = {int(r['subject_id']): r for r in csv.DictReader(open(rel / 'isruc_I_qc_extra.csv'))}
    inc = sorted(s for s, r in meta.items() if r['included'] == '1')
    if len(meta) != 100 or len(inc) != 99 or 8 in inc:
        fail(f'Expected 100 metadata rows, 99 included, 8 excluded; got {len(meta)}, {len(inc)}')

    # ---- 1. NPZ 格式与元数据 ----
    rows, problems = [], []
    for s in inc:
        f = rel / 'npz' / f'ISRUC_I_{s:03d}.npz'
        if sha256(f) != meta[s]['npz_sha256']:
            problems.append(f'{s}: npz sha differs from metadata')
        z = np.load(f, allow_pickle=False)
        sig, lab, ep = z['signal'], z['labels'], z['epoch_index']
        loff, lon = int(z['lights_off_epoch']), int(z['lights_on_epoch'])
        n = sig.shape[0]
        if sig.shape != (n, 2, 3000) or sig.dtype != np.float32 or not np.isfinite(sig).all():
            problems.append(f'{s}: bad signal {sig.shape} {sig.dtype}')
        if not np.array_equal(ep, np.arange(n)):
            problems.append(f'{s}: epoch_index not 0..n-1')
        if len(lab) != n or not set(np.unique(lab)) <= {0, 1, 2, 3, 4}:
            problems.append(f'{s}: labels {np.unique(lab)}')
        if (n, loff, lon) != (int(meta[s]['n_epochs']), int(meta[s]['lights_off_epoch']), int(meta[s]['lights_on_epoch'])):
            problems.append(f'{s}: n/lights differ from metadata')
        if not (0 <= loff < lon <= n - 1):
            problems.append(f'{s}: lights out of range {loff} {lon} n={n}')
        sd = sig.std(axis=2, ddof=0)
        rows.append(dict(subject_id=s, n_epochs=n, lights_off=loff, lights_on=lon,
                         off_to_on_min=(lon - loff) * 0.5,
                         eeg_std_median_uv=round(float(np.median(sd[:, 0])), 3),
                         eog_std_median_uv=round(float(np.median(sd[:, 1])), 3),
                         b_small_header_range=qc[s].get('small_header_range', '')))
    print(f'[1] NPZ checks: {len(inc)} nights, problems={len(problems)}', flush=True)

    # ---- 2. 关灯/开灯 vs D 自己下载的专家 1 xlsx ----
    xl = {int(p.name.split('_')[0]): p for p in Path(a.xlsx_dir).glob('*_1.xlsx')}
    lights_cmp = []
    for s in sorted(xl):
        if s not in meta:
            continue
        off, on, nrow = lights_from_xlsx(xl[s])
        r = next((x for x in rows if x['subject_id'] == s), None)
        rec = dict(subject_id=s, d_off=off, d_on=on, d_rows=nrow,
                   b_off=r['lights_off'] if r else '', b_on=r['lights_on'] if r else '', b_n=r['n_epochs'] if r else '')
        rec['match'] = bool(r) and off == [r['lights_off']] and on == [r['lights_on']]
        lights_cmp.append(rec)
    n_match = sum(x['match'] for x in lights_cmp if x['b_n'] != '')
    n_cmp = sum(1 for x in lights_cmp if x['b_n'] != '')
    print(f'[2] lights vs D xlsx: {n_match}/{n_cmp} match (subject 8 excluded from comparison)', flush=True)
    for x in lights_cmp:
        if x['b_n'] != '' and not x['match']:
            problems.append(f"{x['subject_id']}: lights D xlsx off={x['d_off']} on={x['d_on']} vs B {x['b_off']} {x['b_on']}")

    # ---- 3. 12 号原始信号独立重算 ----
    import mne
    from scipy.signal import resample_poly
    src = Path(a.raw12) / '12.rec'
    tmp = out / '_tmp12.edf'
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(src.resolve())
    raw = mne.io.read_raw_edf(tmp, preload=True, verbose=False)
    names = raw.ch_names
    pick = lambda *c: next((n for n in names if n.replace(' ', '').upper() in c), None)
    f4, loc, roc = pick('F4-A1', 'F4-M1'), pick('LOC-A2', 'E1-M2'), pick('ROC-A1', 'E2-M1')
    if not (f4 and loc and roc) or raw.info['sfreq'] != 200:
        fail(f'Subject 12 channels/sfreq unexpected: {names} {raw.info["sfreq"]}')
    g = lambda c: raw.get_data(picks=[c])[0] * 1e6                 # V -> uV
    eeg, eog = g(f4), g(loc) - g(roc)
    z = np.load(rel / 'npz' / 'ISRUC_I_012.npz')
    n = z['signal'].shape[0]
    mine = np.stack([resample_poly(eeg, 1, 2)[:n * 3000].reshape(n, 3000),
                     resample_poly(eog, 1, 2)[:n * 3000].reshape(n, 3000)], axis=1).astype(np.float32)
    d12 = np.abs(mine - z['signal'])
    with open(src, 'rb') as fh:                                 # EDF 头：直接按字节读物理量程与单位
        h0 = fh.read(256)
        ns = int(h0[252:256])
        hs = fh.read(ns * 256)
    fld = lambda off, w, i: hs[ns * off + i * w: ns * off + (i + 1) * w].decode('latin-1').strip()
    lab_hdr = [fld(0, 16, i) for i in range(ns)]
    edf_ranges = {}
    for c in (f4, loc, roc):
        i = next(k for k, l in enumerate(lab_hdr) if l.replace(' ', '').upper() == c.replace(' ', '').upper())
        edf_ranges[c] = (fld(96, 8, i), fld(104, 8, i), fld(112, 8, i))   # unit, physical min, physical max
    tmp.unlink()
    labels_txt = [int(x) for x in open(Path(a.raw12) / '12_1.txt').read().split()]
    lab_map = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}
    lab_ok = [lab_map[c] for c in labels_txt[:n]] == list(z['labels'])
    chk12 = dict(channels=[f4, loc, roc], n_epochs=n, max_abs_diff_uv=float(d12.max()),
                 within_1em3_uv=bool(d12.max() < 1e-3), labels_match=lab_ok,
                 n_txt_rows=len(labels_txt), edf_physical_range=edf_ranges)
    print(f'[3] subject 12 raw recompute: {chk12}', flush=True)
    if not chk12['within_1em3_uv'] or not lab_ok:
        problems.append(f'12: raw recompute mismatch {chk12}')

    # ---- 4. 幅度分组 ----
    small_b = sorted(r['subject_id'] for r in rows if str(r['b_small_header_range']).lower() in ('1', 'true'))
    low_amp = sorted(r['subject_id'] for r in rows if r['eeg_std_median_uv'] < 5)
    print(f'[4] B small-range nights ({len(small_b)}): {small_b}', flush=True)
    print(f'    D: nights with EEG median epoch std < 5 uV ({len(low_amp)}): {low_amp}', flush=True)
    eeg_small = [r['eeg_std_median_uv'] for r in rows if r['subject_id'] in small_b]
    eeg_rest = [r['eeg_std_median_uv'] for r in rows if r['subject_id'] not in small_b]
    print(f'    EEG median std: small group median {np.median(eeg_small):.2f} uV, others {np.median(eeg_rest):.2f} uV', flush=True)

    with open(out / 'night_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / 'lights_vs_d_xlsx.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(lights_cmp[0]))
        w.writeheader()
        w.writerows(lights_cmp)
    summary = dict(n_included=len(inc), npz_problems=problems, lights_match=f'{n_match}/{n_cmp}',
                   subject12=chk12, b_small_range=small_b, d_low_amplitude=low_amp,
                   same_grouping=small_b == low_amp,
                   off_to_on_minutes=dict(min=min(r['off_to_on_min'] for r in rows),
                                          median=float(np.median([r['off_to_on_min'] for r in rows])),
                                          max=max(r['off_to_on_min'] for r in rows)),
                   release_index_sha256=sha256(rel / 'SHA256SUMS.txt'))
    json.dump(summary, open(out / 'acceptance_summary.json', 'w'), indent=1, default=str)
    print(f'problems: {len(problems)}', flush=True)
    for x in problems:
        print('  ' + x, flush=True)
    print('ACCEPTANCE DONE', flush=True)


if __name__ == '__main__':
    main()
