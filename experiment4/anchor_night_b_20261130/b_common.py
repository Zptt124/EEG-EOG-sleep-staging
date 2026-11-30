"""Shared paths, constants and helpers for B's single-block calibration work.

Indexing follows the week plan: epoch 0 is the first full 30-s epoch of the EDF,
all ranges are half-open [start, stop), a candidate spans 60 epochs and adjacent
candidate starts are 10 epochs apart. Stages are W, N1, N2, N3, REM = 0..4 and
-1 marks an unscorable epoch (Movement / unknown / no hypnogram coverage).
"""
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "sleep-cassette"
PHYS = ROOT / "cache" / "cd_context_preflight" / "physical_context.npz"
PHYS_SHA256 = "4993959e040b95a4bbd38f95bbf6f1b27ecd90bbfd88fa4e4ae75b2e6a170f37"
W6 = ROOT / "cache" / "w6_d_shared" / "W6_D_main30k_l10_12_v01"
ANCHORS = HERE / "inputs" / "anchor_blocks.csv"        # copy of the C/D locked condition-A anchors
OUT = HERE / "outputs"

EPOCH_S = 30
WINDOW_EPOCHS = 9 * 120          # at most 9 h after lights off
BLOCK = 60                       # 30-min candidate
STEP = 10                        # 5-min candidate step
ZONE = 40                        # 20-min reserved scoring zone
STAGES = ("W", "N1", "N2", "N3", "REM")
STAGE_MAP = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
             "Sleep stage 4": 3, "Sleep stage R": 4}


def file_sha256(path):
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_hypnogram(path):
    """Parse an EDF+ hypnogram: returns (start datetime, [(onset_s, duration_s, text)])."""
    raw = Path(path).read_bytes()
    hdr = raw[:256]
    ns = int(hdr[252:256])
    start = datetime.strptime(hdr[168:176].decode() + " " + hdr[176:184].decode(), "%d.%m.%y %H.%M.%S")
    hh = raw[256:256 + ns * 256]
    nsamp = [int(hh[216 * ns + i * 8: 216 * ns + (i + 1) * 8]) for i in range(ns)]
    body = raw[256 + ns * 256:]
    events = []
    # Each TAL: +onset[\x15duration]\x14text\x14...\x00 ; records are concatenated.
    for tal in body.replace(b"\x00\x00", b"\x00").split(b"\x00"):
        if not tal.startswith((b"+", b"-")):
            continue
        parts = tal.split(b"\x14")
        timing = parts[0].split(b"\x15")
        onset = float(timing[0])
        dur = float(timing[1]) if len(timing) > 1 and timing[1] else 0.0
        for text in parts[1:]:
            if text:
                events.append((onset, dur, text.decode("latin-1")))
    del nsamp
    return start, events


def epoch_labels(events, n_epochs):
    """Label each 30-s epoch [30k, 30k+30) by the stage run covering its start; -1 otherwise."""
    lab = np.full(n_epochs, -1, np.int8)
    for onset, dur, text in events:
        if dur <= 0:
            continue
        code = STAGE_MAP.get(text, -1)
        k0 = int(np.ceil(onset / EPOCH_S - 1e-9))
        k1 = int(np.floor((onset + dur) / EPOCH_S + 1e-9))   # epochs starting inside the run
        k0, k1 = max(k0, 0), min(k1, n_epochs)
        if k1 > k0:
            lab[k0:k1] = code
    return lab


def lights_off_epoch(edf_start, lights_off_hms):
    """First full epoch starting at/after lights off (crosses midnight on the PSG time axis)."""
    h, m, s = (int(v) for v in str(lights_off_hms).split(":"))
    lo = edf_start.replace(hour=h, minute=m, second=s)
    if lo < edf_start:
        lo += timedelta(days=1)
    offset = (lo - edf_start).total_seconds()
    return int(np.ceil(offset / EPOCH_S - 1e-9)), offset


def zones_for(start, stop):
    """Three reserved 20-min zones centred on the midpoints of the window thirds."""
    n = stop - start
    out = []
    for k in range(3):
        mid = start + (2 * k + 1) * n / 6
        z0 = int(round(mid)) - ZONE // 2
        out.append((max(z0, start), min(z0 + ZONE, stop)))
    return out


def k1_inputs(lo, hi, n_epochs):
    """Epoch set feeding K1 windows of centres [lo, hi): physical +-1, clamped to the record."""
    return max(lo - 1, 0), min(hi + 1, n_epochs)      # half-open


def load_features():
    """Union of C's physical_context features and D's w6 shared cache.

    Both come from the same frozen W4 step-30000 EMA extractor; on their 110,460
    common (record, epoch) keys they are bitwise identical (checked here again).
    Returns (x float32 [N,384], key->row dict, source array).
    """
    import pandas as pd
    assert file_sha256(PHYS) == PHYS_SHA256, "physical_context.npz hash mismatch"
    d = np.load(PHYS)
    keys = list(zip(d["feature_record"].tolist(), d["feature_epoch"].tolist()))
    x = [d["x"]]
    src = ["physical_context"] * len(keys)
    pos = {k: i for i, k in enumerate(keys)}
    idx = pd.read_csv(W6 / "index.csv")
    eeg = np.load(W6 / "eeg_std.npy")
    eog = np.load(W6 / "eog_std.npy")
    w6 = np.concatenate([eeg, eog], axis=1)
    common, extra = [], []
    for j, k in enumerate(zip(idx.record_id.tolist(), idx.epoch_index.tolist())):
        (common if k in pos else extra).append(j)
    c_rows = [pos[(idx.record_id[j], idx.epoch_index[j])] for j in common]
    diff = float(np.abs(d["x"][c_rows] - w6[common]).max()) if common else 0.0
    assert diff == 0.0, f"feature caches disagree (max abs diff {diff})"
    for j in extra:
        k = (idx.record_id[j], int(idx.epoch_index[j]))
        pos[k] = len(src)
        src.append("w6_shared")
    x.append(w6[extra])
    return np.concatenate(x).astype(np.float32), pos, np.array(src)
