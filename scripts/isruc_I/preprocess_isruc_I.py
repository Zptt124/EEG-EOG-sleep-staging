"""ISRUC-Sleep subgroup I preprocessing (task sheet 2026-11-29).

Per subject N (raw folder N/ with N.rec, N_1.txt, N_2.txt, N_1.xlsx, N_2.xlsx):
  1. read N.rec as EDF (via a symlink named .edf; raw files are never modified),
     convert to uV from the header's physical units, 200 Hz
  2. EEG = F4-A1
  3. EOG = LOC-A2 - ROC-A1
  4. 200 -> 100 Hz with scipy.signal.resample_poly(x, up=1, down=2), no other filtering
  5. 30-s epochs from t=0 (3000 pts), trailing partial epoch dropped
  6. scorer-1 labels from N_1.txt: 0->0 W, 1->1 N1, 2->2 N2, 3->3 N3, 5->4 REM, else -1
  7. scorer-2 labels from N_2.txt, same mapping
  8. lights off / on epoch from the Events column of N_1.xlsx (scorer 2 recorded too)
  9. whole night kept, nothing trimmed or dropped

Outputs into --out:
  npz/ISRUC_I_NNN.npz, isruc_I_metadata.csv, isruc_I_qc_extra.csv,
  label_code_counts.csv, download_manifest.csv (with --manifest), preprocess.log

Usage:
  python preprocess_isruc_I.py --raw data/raw/ISRUC-Sleep-I --out data/isruc_I \
      [--census-only] [--manifest] [--subjects 1 2 3]
"""
import argparse
import hashlib
import logging
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

FS_IN, FS_OUT, EPOCH_S = 200, 100, 30
EPOCH_PTS = FS_OUT * EPOCH_S
EEG_CH = "F4-A1"
EOG_CHS = ("LOC-A2", "ROC-A1")
LABEL_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}
PRE_EXCLUDED = {8: "pre-specified: subject 8 known to lack required channels"}
FLAT_STD_UV = 0.01        # epoch std below this (uV) counts as flat
SAT_FRAC = 0.01           # >=1% of an epoch's raw samples at the digital limits counts as saturated
LOFF = re.compile(r"L\s*Out", re.I)
LON = re.compile(r"L\s*On\b", re.I)

META_COLS = ["subject_id", "record_file", "start_datetime", "n_epochs", "n_label_rows",
             "eeg_channel", "eog_channels", "lights_off_epoch", "lights_on_epoch",
             "lights_off_scorer2", "n_unscorable_scorer1", "n_flat_eeg", "n_flat_eog",
             "scorer_agreement", "included", "exclusion_reason", "npz_sha256"]

log = logging.getLogger("isruc")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_codes(path):
    return [int(t) for t in Path(path).read_text().split()]


def map_labels(codes):
    return np.array([LABEL_MAP.get(c, -1) for c in codes], dtype=np.int8)


def cell_strings(col):
    return ["" if pd.isna(v) else str(v) for v in col]


def read_events(xlsx):
    """Return (lights_off, lights_on, info) as 0-based epoch indices (-1 if missing)."""
    df = pd.read_excel(xlsx, header=None, dtype=object)
    # Header row = first cell is not an epoch number. (Not an exact "Epoch" match:
    # e.g. 29_1.xlsx has a corrupted header cell "hich".)
    has_header = pd.isna(pd.to_numeric(pd.Series([df.iat[0, 0]]), errors="coerce").iat[0])
    info = {"has_header": has_header, "header_cell0": str(df.iat[0, 0]) if has_header else ""}
    if has_header:
        names = [str(v).strip() for v in df.iloc[0]]
        data = df.iloc[1:].reset_index(drop=True)
        ev_col = names.index("Events") if "Events" in names else None
        ep_col = names.index("Epoch") if "Epoch" in names else 0
    else:
        data = df
        ev_col, ep_col = 4, 0          # same layout as the headed files
    # data rows = rows with an integer epoch number in the Epoch column
    ep = pd.to_numeric(data.iloc[:, ep_col], errors="coerce")
    valid = ep.notna().to_numpy()
    last = int(np.nonzero(valid)[0].max()) + 1 if valid.any() else 0
    data, ep = data.iloc[:last], ep.iloc[:last]
    info["n_rows"] = last
    info["epoch_col_matches_row"] = bool((ep.to_numpy() == np.arange(1, last + 1)).all())

    def find(rx):
        cols = [ev_col] if ev_col is not None else list(range(data.shape[1]))
        hits = []
        for c in cols:
            hits += [i for i, v in enumerate(cell_strings(data.iloc[:, c])) if rx.search(v)]
        if not hits and ev_col is not None:   # fall back to any column, flag it
            for c in range(data.shape[1]):
                h = [i for i, v in enumerate(cell_strings(data.iloc[:, c])) if rx.search(v)]
                if h:
                    info[f"{rx.pattern}_found_in_col"] = c
                    hits += h
        return sorted(set(hits))

    off, on = find(LOFF), find(LON)
    info["n_loff_marks"], info["n_lon_marks"] = len(off), len(on)
    # 0-based epoch = 1-based data-row ordinal - 1
    return (off[0] if off else -1), (on[-1] if on else -1), info


def census(raw_dir, subjects):
    c1, c2 = Counter(), Counter()
    for s in subjects:
        for k, c in ((1, c1), (2, c2)):
            p = raw_dir / str(s) / f"{s}_{k}.txt"
            if p.exists():
                c.update(read_codes(p))
    rows = [{"code": k, "scorer1": c1.get(k, 0), "scorer2": c2.get(k, 0),
             "mapped_to": LABEL_MAP.get(k, -1)} for k in sorted(set(c1) | set(c2))]
    return pd.DataFrame(rows)


# Equivalent ways the required derivations appear in ISRUC-I headers.
# M1/M2 (AASM naming) are the mastoids, i.e. the same reference sites as A1/A2.
# Each entry: (layout name, (EEG source, LOC source, ROC source)); a 2-tuple
# source means "first minus second" computed from single-electrode channels.
LAYOUTS = [
    ("A", (("F4-A1",), ("LOC-A2",), ("ROC-A1",))),
    ("M", (("F4-M1",), ("E1-M2",), ("E2-M1",))),
    ("derived", (("F4", "A1"), ("LOC", "A2"), ("ROC", "A1"))),
]


def resolve_layout(ch_names):
    have = set(ch_names)
    for name, srcs in LAYOUTS:
        if all(c in have for s in srcs for c in s):
            return name, srcs
    return None


def epoch_flags(x200, dig_lo, dig_hi, n_ep):
    """Per-epoch saturation flags on raw 200-Hz data (uV) at the physical limits."""
    seg = x200[: n_ep * EPOCH_S * FS_IN].reshape(n_ep, -1)
    tol = (dig_hi - dig_lo) * 1e-6
    at = (seg >= dig_hi - tol) | (seg <= dig_lo + tol)
    return at.mean(1) >= SAT_FRAC


def process(sid, raw_dir, out_dir, tmp_dir):
    row = {c: "" for c in META_COLS}
    extra = {"subject_id": sid}
    row.update(subject_id=sid, record_file=f"{sid}/{sid}.rec", eeg_channel=EEG_CH,
               eog_channels=f"{EOG_CHS[0]} - {EOG_CHS[1]}", included=0)
    folder = raw_dir / str(sid)
    if sid in PRE_EXCLUDED:
        row["exclusion_reason"] = PRE_EXCLUDED[sid]
        return row, extra
    rec = folder / f"{sid}.rec"
    try:
        link = tmp_dir / f"{sid}.edf"
        if not link.exists():
            link.symlink_to(rec.resolve())
        raw = mne.io.read_raw_edf(link, preload=False, verbose="error")
    except Exception as e:
        row["exclusion_reason"] = f"signal file unreadable: {type(e).__name__}: {e}"
        return row, extra
    md = raw.info["meas_date"]
    row["start_datetime"] = md.strftime("%Y-%m-%d %H:%M:%S") if md else ""
    layout = resolve_layout(raw.ch_names)
    if layout is None:
        miss = [c for c in (EEG_CH, *EOG_CHS) if c not in raw.ch_names]
        row["exclusion_reason"] = f"missing required channel(s): {', '.join(miss)}"
        return row, extra
    if raw.info["sfreq"] != FS_IN:
        row["exclusion_reason"] = f"unexpected sampling rate {raw.info['sfreq']}"
        return row, extra
    lname, (eeg_src, loc_src, roc_src) = layout
    row["eeg_channel"] = " - ".join(eeg_src) + ("" if lname == "A" else " (= F4-A1)")
    row["eog_channels"] = (f"({' - '.join(loc_src)}) - ({' - '.join(roc_src)})"
                           + ("" if lname == "A" else " (= LOC-A2 - ROC-A1)"))
    extra["channel_layout"] = lname

    picks = sorted(set(eeg_src + loc_src + roc_src), key=raw.ch_names.index)
    ex = raw._raw_extras[0]
    units = {c: raw._orig_units.get(c, "") for c in picks}
    # MNE returns SI volts from the header's physical units; ask for uV directly.
    xa = raw.get_data(picks=picks, units="uV")
    xs = {c: xa[k] for k, c in enumerate(picks)}
    scale = {"µV": 1.0, "uV": 1.0, "mV": 1e3, "V": 1e6}
    lim = {c: (ex["physical_min"][raw.ch_names.index(c)] * scale.get(units[c], np.nan),
               ex["physical_max"][raw.ch_names.index(c)] * scale.get(units[c], np.nan))
           for c in picks}
    extra.update(source_channels="|".join(picks),
                 orig_units="|".join(units[c] for c in picks),
                 phys_min_uV="|".join(f"{lim[c][0]:g}" for c in picks),
                 phys_max_uV="|".join(f"{lim[c][1]:g}" for c in picks),
                 n_samples_200hz=xa.shape[1], duration_s=xa.shape[1] / FS_IN)
    # Flag only (no rescaling): some 2009 headers declare a +-25 uV range and the
    # resulting EEG is ~10x smaller than in the rest of the cohort.
    extra["small_header_range"] = bool(max(abs(lim[c][1]) for c in eeg_src) < 100)

    def derive(src):
        return xs[src[0]] - xs[src[1]] if len(src) == 2 else xs[src[0]]
    eeg200 = derive(eeg_src)
    eog200 = derive(loc_src) - derive(roc_src)
    del xa
    eeg = resample_poly(eeg200, up=1, down=2)
    eog = resample_poly(eog200, up=1, down=2)
    n_ep = len(eeg) // EPOCH_PTS
    sig = np.stack([eeg[: n_ep * EPOCH_PTS].reshape(n_ep, EPOCH_PTS),
                    eog[: n_ep * EPOCH_PTS].reshape(n_ep, EPOCH_PTS)], axis=1).astype(np.float32)
    row["n_epochs"] = n_ep

    codes1 = read_codes(folder / f"{sid}_1.txt")
    codes2 = read_codes(folder / f"{sid}_2.txt")
    row["n_label_rows"] = len(codes1)
    extra["n_label_rows_scorer2"] = len(codes2)
    if abs(len(codes1) - n_ep) > 1:
        row["exclusion_reason"] = (f"signal epochs ({n_ep}) vs scorer-1 rows ({len(codes1)}) "
                                   f"differ by more than 1")
        return row, extra

    def fit(lab):  # align to signal epochs: truncate surplus rows / pad missing with -1
        out = np.full(n_ep, -1, np.int8)
        m = min(n_ep, len(lab))
        out[:m] = lab[:m]
        return out
    lab1, lab2 = fit(map_labels(codes1)), fit(map_labels(codes2))

    loff, lon, i1 = read_events(folder / f"{sid}_1.xlsx")
    loff2, lon2, i2 = read_events(folder / f"{sid}_2.xlsx")
    extra.update(xlsx1_header=i1["has_header"], xlsx2_header=i2["has_header"],
                 xlsx1_rows=i1["n_rows"], xlsx2_rows=i2["n_rows"],
                 xlsx1_header_cell0=i1["header_cell0"], xlsx2_header_cell0=i2["header_cell0"],
                 xlsx1_rows_eq_txt=(i1["n_rows"] == len(codes1)),
                 xlsx2_rows_eq_txt=(i2["n_rows"] == len(codes2)),
                 xlsx1_epoch_col_ok=i1["epoch_col_matches_row"],
                 xlsx2_epoch_col_ok=i2["epoch_col_matches_row"],
                 xlsx1_n_loff=i1["n_loff_marks"], xlsx1_n_lon=i1["n_lon_marks"],
                 lights_on_scorer2=lon2, lights_off_differs=(loff != loff2),
                 xlsx_notes=";".join(f"{k}={v}" for k, v in {**i1}.items() if "found_in_col" in k))
    row.update(lights_off_epoch=loff, lights_on_epoch=lon, lights_off_scorer2=loff2)
    if loff < 0:
        row["exclusion_reason"] = "lights-off mark not found in scorer-1 xlsx"
        return row, extra
    extra["lights_off_to_on_min"] = (lon - loff) * 0.5 if lon >= 0 else ""

    std = sig.std(axis=2)
    row["n_flat_eeg"] = int((std[:, 0] < FLAT_STD_UV).sum())
    row["n_flat_eog"] = int((std[:, 1] < FLAT_STD_UV).sum())
    def sat(chs):
        f = np.zeros(n_ep, bool)
        for c in chs:
            f |= epoch_flags(xs[c], lim[c][0], lim[c][1], n_ep)
        return f
    sat_eeg = sat(eeg_src)
    sat_eog = sat(loc_src + roc_src)
    extra.update(n_sat_eeg=int(sat_eeg.sum()), n_sat_eog=int(sat_eog.sum()),
                 eeg_epoch_std_median_uV=round(float(np.median(std[:, 0])), 3),
                 eog_epoch_std_median_uV=round(float(np.median(std[:, 1])), 3))
    row["n_unscorable_scorer1"] = int((lab1 == -1).sum())
    both = (lab1 >= 0) & (lab2 >= 0)
    row["scorer_agreement"] = round(float((lab1[both] == lab2[both]).mean()), 4) if both.any() else ""

    out = out_dir / "npz" / f"ISRUC_I_{sid:03d}.npz"
    np.savez(out, signal=sig, labels=lab1, labels_scorer2=lab2,
             epoch_index=np.arange(n_ep, dtype=np.int32),
             lights_off_epoch=np.int32(loff), lights_on_epoch=np.int32(lon))
    row.update(included=1, npz_sha256=sha256(out))
    log.info("subject %d: %d epochs, rows %d, loff %d lon %d, flat %d/%d, agree %s",
             sid, n_ep, len(codes1), loff, lon, row["n_flat_eeg"], row["n_flat_eog"],
             row["scorer_agreement"])
    return row, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subjects", type=int, nargs="*")
    ap.add_argument("--census-only", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    args = ap.parse_args()

    (args.out / "npz").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(args.out / "preprocess.log")])
    subjects = args.subjects or list(range(1, 101))

    cen = census(args.raw, subjects)
    cen.to_csv(args.out / "label_code_counts.csv", index=False)
    log.info("label codes:\n%s", cen.to_string(index=False))
    unknown = cen[~cen.code.isin(list(LABEL_MAP))]
    if len(unknown):
        log.warning("codes outside the map (-> -1): %s", unknown.code.tolist())
    if args.census_only:
        return

    if args.manifest:
        rows = []
        for s in range(1, 101):
            for name in (f"{s}.rec", f"{s}_1.txt", f"{s}_1.xlsx", f"{s}_2.txt", f"{s}_2.xlsx"):
                p = args.raw / str(s) / name
                rows.append({"file": f"{s}/{name}", "present": p.exists(),
                             "size_bytes": p.stat().st_size if p.exists() else "",
                             "sha256": sha256(p) if p.exists() else ""})
        man = pd.DataFrame(rows)
        man.to_csv(args.out / "download_manifest.csv", index=False)
        log.info("manifest: %d/%d files present", man.present.sum(), len(man))

    meta, extras = [], []
    with tempfile.TemporaryDirectory() as td:
        for s in subjects:
            try:
                r, e = process(s, args.raw, args.out, Path(td))
            except Exception as ex:
                log.exception("subject %d failed", s)
                r = {c: "" for c in META_COLS}
                r.update(subject_id=s, included=0, exclusion_reason=f"processing error: {ex}")
                e = {"subject_id": s}
            if not r["included"]:
                log.info("subject %d EXCLUDED: %s", s, r["exclusion_reason"])
            meta.append(r)
            extras.append(e)
    pd.DataFrame(meta, columns=META_COLS).to_csv(args.out / "isruc_I_metadata.csv", index=False)
    pd.DataFrame(extras).to_csv(args.out / "isruc_I_qc_extra.csv", index=False)
    log.info("included %d / %d", sum(r["included"] for r in meta), len(meta))


if __name__ == "__main__":
    main()
