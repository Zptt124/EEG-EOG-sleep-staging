"""Shared constants and helpers for B's round-two work (whole-night anchor, global retraining).

Builds on round one (../anchor_night_b_20261130): same epoch indexing (epoch 0 = first
full 30-s epoch of the PSG), half-open ranges, 60-epoch blocks on a 10-epoch grid,
three 40-epoch zones at the midpoints of the window thirds, physical K1 input
(c-1, c, c+1 clamped to the recording only), and the B v02 calibration config.
"""
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parent / "anchor_night_b_20261130"
sys.path.insert(0, str(R1))
from b_common import (BLOCK, EPOCH_S, RAW, ROOT, STAGES, STEP, WINDOW_EPOCHS, ZONE,  # noqa: E402,F401
                      epoch_labels, file_sha256, lights_off_epoch, load_features, read_hypnogram)

INPUTS = HERE / "inputs"
OUT = HERE / "outputs"
RESULTS = HERE / "results"
R1_BASE = R1 / "outputs" / "base"            # round-one base K1 BiGRU per roster (B Release v02)
R1_REPLAY = R1 / "outputs" / "replay" / "replay_index.csv.gz"

SEED = 20261201
N_NEW = 8                                     # new subjects per roster
DIST_MIN = 60                                 # 30 min: distance-sensitivity cut to the nearest QC zone
DEV8 = ("SC406", "SC409", "SC442", "SC448", "SC462", "SC471", "SC475", "SC480")
PRETRAIN_EVAL8 = ("SC402", "SC417", "SC418", "SC427", "SC429", "SC430", "SC456", "SC465")
DEV16 = DEV8 + PRETRAIN_EVAL8

# B v02 locked single-block calibration (round one, results/calibration_config.json)
CALIB = dict(lr=3e-3, steps=200, eps=0.1, alpha=1.0, lam=0.1)


def zones_for(first, end):
    """QC zones, A v03 integer geometry (scripts/52_a_w4_anchor_plan.py thirds_and_zones):
    window thirds by floor division, 40 epochs centred on each third's floor midpoint."""
    total = end - first
    bounds = [first + (total * k) // 3 for k in range(4)]
    out = []
    for k in range(3):
        mid = bounds[k] + (bounds[k + 1] - bounds[k]) // 2
        out.append((max(mid - ZONE // 2, first), min(mid + ZONE // 2, end)))
    return out


def k1_physical(c, n):
    """Input epochs the K1 model reads for centre c: c-1, c, c+1 clamped to [0, n)."""
    return [min(max(e, 0), n - 1) for e in (c - 1, c, c + 1)]


def k1_set(centres, n):
    return {e for c in centres for e in k1_physical(c, n)}


def sha_text(s):
    return sha256(s.encode()).hexdigest()


def gap_to_zones(start, stop, zones):
    """Epochs between block [start, stop) and the nearest zone [z0, z1); 0 if they touch/overlap."""
    g = []
    for z0, z1 in zones:
        if stop <= z0:
            g.append(z0 - stop)
        elif z1 <= start:
            g.append(start - z1)
        else:
            g.append(0)
    return min(g)


def psg_length(rec, phys_len):
    """Number of full 30-s epochs: from physical_context when present, else from the PSG header."""
    if rec in phys_len:
        return int(phys_len[rec])
    hdr = next(RAW.glob(f"{rec}*-PSG_header.bin")).read_bytes()
    return int(int(hdr[236:244]) * float(hdr[244:252]) // EPOCH_S)


def rng_for(*keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, *keys])))
