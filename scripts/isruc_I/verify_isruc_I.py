"""Independent spot check of ISRUC-I NPZ outputs against the raw files.

Reads N.rec with a minimal NumPy EDF parser (no MNE), rebuilds EEG/EOG,
labels and lights marks by a separate code path, and compares to the NPZ.
Also checks NPZ hashes against isruc_I_metadata.csv.

Usage:
  python verify_isruc_I.py --raw data/raw/ISRUC-Sleep-I --out data/isruc_I --n 5 --seed 2026
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.signal import resample_poly


def read_edf(path, want):
    with open(path, "rb") as f:
        h = f.read(256)
        ns = int(h[252:256])
        nrec = int(h[236:244])
        hh = f.read(ns * 256)
        def field(off, w):
            base = off * ns
            return [hh[base + i * w: base + (i + 1) * w].decode("latin-1").strip() for i in range(ns)]
        labels = field(0, 16)
        units = field(96, 8)                             # after label(16)+transducer(80)
        pmin = np.array(field(104, 8), float); pmax = np.array(field(112, 8), float)
        dmin = np.array(field(120, 8), float); dmax = np.array(field(128, 8), float)
        nsamp = np.array(field(216, 8), int)
        data = np.frombuffer(f.read(), dtype="<i2")
    rec = nsamp.sum()
    data = data[: nrec * rec].reshape(nrec, rec)
    offs = np.concatenate([[0], np.cumsum(nsamp)])
    out = {}
    for name in want:
        i = labels.index(name)
        d = data[:, offs[i]:offs[i + 1]].reshape(-1).astype(np.float64)
        g = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        x = (d - dmin[i]) * g + pmin[i]
        u = units[i]
        out[name] = x * {"uV": 1, "µV": 1, "\xb5V": 1, "mV": 1e3, "V": 1e6}[u]
    return out


def marks(xlsx):
    ws = load_workbook(xlsx, read_only=True).active
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    if str(rows[0][0]).strip().lower() == "epoch":
        rows = rows[1:]
    rows = [r for r in rows if isinstance(r[0], (int, float)) and r[0] is not None]
    off = [k for k, r in enumerate(rows) if any(isinstance(v, str) and "L Out" in v for v in r)]
    on = [k for k, r in enumerate(rows) if any(isinstance(v, str) and "L On" in v for v in r)]
    return (off[0] if off else -1), (on[-1] if on else -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--always", type=int, nargs="*", default=[], help="subjects always checked")
    args = ap.parse_args()

    meta = pd.read_csv(args.out / "isruc_I_metadata.csv")
    inc = meta[meta.included == 1]
    bad_hash = [int(r.subject_id) for r in inc.itertuples()
                if hashlib.sha256((args.out / "npz" / f"ISRUC_I_{int(r.subject_id):03d}.npz")
                                  .read_bytes()).hexdigest() != r.npz_sha256]
    pool = list(inc.subject_id.astype(int))
    picks = sorted(set(random.Random(args.seed).sample(pool, args.n)) | set(args.always))
    lut = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}
    report = {"hash_mismatches": bad_hash, "subjects": {}}
    for s in picks:
        d = np.load(args.out / "npz" / f"ISRUC_I_{s:03d}.npz")
        rec = args.raw / str(s) / f"{s}.rec"
        for names in (["F4-A1", "LOC-A2", "ROC-A1"], ["F4-M1", "E1-M2", "E2-M1"]):
            try:
                x = read_edf(rec, names)
                e0, l0, r0 = (x[n] for n in names)
                break
            except ValueError:
                continue
        else:
            x = read_edf(rec, ["F4", "A1", "LOC", "A2", "ROC"])
            e0, l0, r0 = x["F4"] - x["A1"], x["LOC"] - x["A2"], x["ROC"] - x["A1"]
        eeg = resample_poly(e0, 1, 2)
        eog = resample_poly(l0 - r0, 1, 2)
        n = len(eeg) // 3000
        sig = np.stack([eeg[: n * 3000].reshape(n, 3000), eog[: n * 3000].reshape(n, 3000)], 1)
        lab = [lut.get(int(t), -1) for t in (args.raw / str(s) / f"{s}_1.txt").read_text().split()]
        lab = np.array((lab + [-1] * n)[:n], np.int8)
        off, on = marks(args.raw / str(s) / f"{s}_1.xlsx")
        r = {
            "n_epochs_match": int(d["signal"].shape[0]) == n,
            "signal_max_abs_diff_uV": float(np.abs(d["signal"] - sig.astype(np.float32)).max()),
            "labels_equal": bool((d["labels"] == lab).all()),
            "lights_off": [int(d["lights_off_epoch"]), off],
            "lights_on": [int(d["lights_on_epoch"]), on],
        }
        r["pass"] = (r["n_epochs_match"] and r["signal_max_abs_diff_uV"] < 1e-3 and r["labels_equal"]
                     and r["lights_off"][0] == off and r["lights_on"][0] == on)
        report["subjects"][s] = r
        print(s, r, flush=True)
    report["all_pass"] = not bad_hash and all(v["pass"] for v in report["subjects"].values())
    (args.out / "spotcheck.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("ALL PASS" if report["all_pass"] else "SOME CHECKS FAILED", "| hash mismatches:", bad_hash)


if __name__ == "__main__":
    main()
