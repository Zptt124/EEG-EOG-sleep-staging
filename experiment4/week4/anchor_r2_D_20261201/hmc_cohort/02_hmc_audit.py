"""D：HMC v1.1 独立队列资格核查（C 原 50 条以外的记录）。

逐条记录：文件 SHA256、导联/单位/采样率、分期注释与信号起点对齐、30 秒网格、关灯/开灯标记、
可评分窗口与分期计数、信号质量（C 原质检规则复现 + 幅度/饱和/平坦段描述）。
只读信号与分期，不训练、不推断。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
NAMES = ["W", "N1", "N2", "N3", "REM"]
NEED = {"eeg": ("EEGF4-M1", "F4-M1"), "e1": ("EOGE1-M2", "E1-M2"), "e2": ("EOGE2-M2", "E2-M2")}
EP = 30
FS = 256


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def edf_header(path):
    """直接解析 EDF 头：标签 -> 物理单位、物理/数字最小最大值。"""
    with open(path, "rb") as f:
        h = f.read(256)
        ns = int(h[252:256])
        b = f.read(256 * ns)
    def field(off, width):
        return [b[off + i * width: off + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
    o = 0
    lab = field(o, 16); o += 16 * ns
    o += 80 * ns
    dim = field(o, 8); o += 8 * ns
    pmin = field(o, 8); o += 8 * ns
    pmax = field(o, 8); o += 8 * ns
    dmin = field(o, 8); o += 8 * ns
    dmax = field(o, 8)
    return {lab[i]: dict(dim=dim[i], pmin=float(pmin[i]), pmax=float(pmax[i]), dmin=float(dmin[i]), dmax=float(dmax[i]))
            for i in range(ns)}


def audit(rec, raw_dir, official):
    import mne
    row = dict(record=rec)
    files = {k: raw_dir / f"{rec}{s}" for k, s in
             (("psg", ".edf"), ("ann_edf", "_sleepscoring.edf"), ("ann_txt", "_sleepscoring.txt"))}
    for k, p in files.items():
        if not p.exists():
            row.update(status="excluded", reason=f"missing {p.name}")
            return row
        row[f"sha_ok_{k}"] = sha(p) == official.get(p.name)
    if not all(row[f"sha_ok_{k}"] for k in files):
        row.update(status="excluded", reason="sha256 mismatch")
        return row

    raw = mne.io.read_raw_edf(files["psg"], verbose="ERROR", preload=False)
    row["channels"] = ";".join(raw.ch_names)
    row["sfreq"] = raw.info["sfreq"]
    row["duration_h"] = raw.n_times / raw.info["sfreq"] / 3600
    names = {n.upper().replace(" ", "").replace("/", "-"): n for n in raw.ch_names}
    picks = {k: next((names[o] for o in opts if o in names), None) for k, opts in NEED.items()}
    row["has_F4M1_E1M2_E2M2"] = None not in picks.values()
    row["has_C4M1"] = any(k in names for k in ("EEGC4-M1", "C4-M1"))
    units = [raw._orig_units.get(picks[k]) if picks[k] else None for k in NEED]
    row["units"] = ";".join(str(u) for u in units)
    reasons = []
    if not row["has_F4M1_E1M2_E2M2"]:
        reasons.append("missing F4-M1/E1-M2/E2-M2")
    if raw.info["sfreq"] != FS:
        reasons.append(f"sfreq {raw.info['sfreq']}")
    if any(u not in ("µV", "uV", "μV") for u in units):
        reasons.append(f"units {units}")

    # 分期注释（与 C 的规则相同）
    ann = mne.read_annotations(files["ann_edf"])
    meas = raw.info["meas_date"]
    row["ann_start_matches_signal"] = not (meas and ann.orig_time and meas != ann.orig_time)
    if not row["ann_start_matches_signal"]:
        reasons.append("annotation start differs from signal")
    n = raw.n_times // (FS * EP)
    row["n_epochs"] = int(n)
    y = np.full(n, -1, np.int8)
    off_grid = overlap = 0
    for start, dur, desc in zip(ann.onset, ann.duration, ann.description):
        if desc not in STAGES:
            continue
        first, cnt = int(round(start / EP)), int(round(dur / EP))
        if abs(start - EP * first) > 0.02 or abs(dur - EP * cnt) > 0.02 or cnt < 1:
            off_grid += 1
            continue
        if first < 0 or first + cnt > n or np.any(y[first:first + cnt] >= 0):
            overlap += 1
            continue
        y[first:first + cnt] = STAGES[desc]
    row["stage_off_grid"] = off_grid
    row["stage_overlap_or_beyond"] = overlap
    if off_grid or overlap:
        reasons.append(f"stage annotations off grid {off_grid} / overlap {overlap}")
    other = sorted({d for d in ann.description if d not in STAGES})
    row["other_annotations"] = ";".join(other)
    row["scored_all"] = int((y >= 0).sum())
    for i, s in enumerate(NAMES):
        row[f"all_{s}"] = int((y == i).sum())

    # 关灯/开灯（EDF+ 注释；与 txt 交叉核对）
    lo = [o for o, d in zip(ann.onset, ann.description) if d.split("@@")[0].strip().lower() == "lights off"]
    ln = [o for o, d in zip(ann.onset, ann.description) if d.split("@@")[0].strip().lower() == "lights on"]
    txt = pd.read_csv(files["ann_txt"], skipinitialspace=True)
    txt.columns = [c.strip() for c in txt.columns]
    t_lo = txt.loc[txt.Annotation.str.strip().str.lower() == "lights off", "Recording onset"].astype(float).tolist()
    t_ln = txt.loc[txt.Annotation.str.strip().str.lower() == "lights on", "Recording onset"].astype(float).tolist()
    row["n_lights_off"], row["n_lights_on"] = len(lo), len(ln)
    row["lights_txt_matches_edf"] = (np.allclose(sorted(lo), sorted(t_lo), atol=0.05) if len(lo) == len(t_lo) else False) and \
                                    (np.allclose(sorted(ln), sorted(t_ln), atol=0.05) if len(ln) == len(t_ln) else False)
    txt_st = txt[txt.Annotation.str.strip().isin(STAGES)]
    row["txt_stage_rows_match_edf"] = int(len(txt_st)) == int(sum(d in STAGES for d in ann.description))
    if len(lo) == 1 and len(ln) == 1 and ln[0] > lo[0]:
        a, b = int(np.ceil(lo[0] / EP - 1e-9)), int(np.floor(ln[0] / EP + 1e-9))
        b = min(b, n)
        row["lights_off_s"], row["lights_on_s"] = float(lo[0]), float(ln[0])
        row["lights_window"] = f"[{a},{b})"
        w = y[a:b]
        row["window_epochs"] = int(b - a)
        row["scored_window"] = int((w >= 0).sum())
        row["unscored_in_window"] = int((w < 0).sum())
        row["scored_outside_window"] = int(row["scored_all"] - row["scored_window"])
        for i, s in enumerate(NAMES):
            row[f"win_{s}"] = int((w == i).sum())
    else:
        reasons.append(f"lights markers off={len(lo)} on={len(ln)}")
        a, b = 0, n
        row["lights_window"] = ""
    if row["scored_all"] < 120:
        reasons.append("fewer than 120 scored epochs")

    # 信号质量
    if row["has_F4M1_E1M2_E2M2"]:
        s = raw.get_data(picks=[picks["eeg"], picks["e1"], picks["e2"]], stop=n * FS * EP) * 1e6
        pair = np.stack((s[0], s[1] - s[2]))
        row["finite"] = bool(np.isfinite(pair).all())
        sp = np.percentile(pair, [5, 95], axis=1)
        row["eeg_p05_uv"], row["eeg_p95_uv"] = float(sp[0, 0]), float(sp[1, 0])
        row["eog_p05_uv"], row["eog_p95_uv"] = float(sp[0, 1]), float(sp[1, 1])
        row["c_qc_flat"] = bool((np.diff(sp, axis=0) < 1).any())
        if not row["finite"] or row["c_qc_flat"]:
            reasons.append("nonfinite or flat (C rule)")
        # 饱和：距 EDF 头里的物理最小/最大值不足 1 个量化步长的样本比例
        hdr = edf_header(files["psg"])
        for j, (k, nm) in enumerate((("eeg", picks["eeg"]), ("e1", picks["e1"]), ("e2", picks["e2"]))):
            h = hdr[nm]
            scale = 1.0 if h["dim"].lower() in ("uv", "µv", "μv") else (1000.0 if h["dim"].lower() == "mv" else 1e6)
            pmin, pmax = h["pmin"] * scale, h["pmax"] * scale
            lsb = (pmax - pmin) / max(h["dmax"] - h["dmin"], 1)
            x = s[j]
            row[f"{k}_phys_range_uv"] = f"{pmin:.0f}..{pmax:.0f}"
            row[f"{k}_sat_frac"] = float(np.mean((x <= pmin + lsb) | (x >= pmax - lsb)))
        # 平坦 epoch：窗口内 30 秒段的标准差 < 1 µV
        e = pair[:, a * FS * EP:b * FS * EP].reshape(2, -1, FS * EP).std(-1)
        row["flat_epochs_eeg"] = int((e[0] < 1).sum())
        row["flat_epochs_eog"] = int((e[1] < 1).sum())
        row["max_abs_uv_eeg"] = float(np.abs(pair[0]).max())
        row["max_abs_uv_eog"] = float(np.abs(pair[1]).max())
    row["meas_date"] = str(meas)
    row["status"] = "excluded" if reasons else "eligible"
    row["reason"] = "; ".join(reasons)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--original50", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw_dir, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    official = {}
    for line in open(a.sha):
        h, f = line.split()
        official[f.split("/")[-1]] = h
    recs = [r.strip() for r in open(a.records) if r.strip()]
    orig = {Path(r).stem for r in json.load(open(a.original50))["records"]}
    if set(recs) & orig:
        fail("remaining list overlaps C original 50")
    print(f"records to audit {len(recs)}; original50 excluded {len(orig)}", flush=True)
    rows = []
    for k, r in enumerate(recs, 1):
        row = audit(r, raw_dir, official)
        rows.append(row)
        print(f"{k:3d}/{len(recs)} {r} {row['status']} {row.get('reason', '')}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "hmc_remaining_audit.csv", index=False)
    el = df[df.status == "eligible"]
    summ = dict(audited=len(df), eligible=int(len(el)), excluded=int((df.status != "eligible").sum()),
                exclusion_reasons=df.loc[df.status != "eligible", "reason"].value_counts().to_dict(),
                eligible_scored_all=int(el.scored_all.sum()),
                eligible_scored_window=int(el.scored_window.sum()) if "scored_window" in el else None,
                eligible_stage_counts_window={s: int(el[f"win_{s}"].sum()) for s in NAMES if f"win_{s}" in el},
                eligible_duration_h_median=float(el.duration_h.median()) if len(el) else None,
                eligible_with_C4M1=int(el.has_C4M1.sum()) if len(el) else 0,
                eligible_any_saturation_gt_0_1pct=int(((el[[c for c in el.columns if c.endswith("_sat_frac")]] > 0.001).any(axis=1)).sum()) if len(el) else 0,
                script_sha256=sha(__file__))
    (out / "hmc_remaining_audit_summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print(json.dumps(summ, indent=1, default=float), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
