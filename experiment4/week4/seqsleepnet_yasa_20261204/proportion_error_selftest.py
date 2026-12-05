"""Synthetic end-to-end check of proportion_error.py (no real data required).

Verifies, against an independent boolean-mask bincount implementation:
- prefix-based pair masks match direct epoch counting for every pair and margin,
- per-stage truth/predicted counts, MAE, signed error and F1 formulas,
- empty-mask handling (missing + counted) and the absent-stage rule,
- audit alignment (truth_support, retained_hist, original-scorer macro),
- aggregation order (pairs -> rosters -> subjects -> seeds) and D minus A signs,
- bootstrap axis conventions, YASA subjects-only resampling, DOD strata weights.

Run from experiment4/week4/seqsleepnet_yasa_20261204 with the project venv:

    python proportion_error_selftest.py
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("EEG_PROJECT", tempfile.mkdtemp(prefix="ee_project_"))
os.environ.setdefault("EEG_SEQ_RUN", tempfile.mkdtemp(prefix="ee_work_"))

import proportion_error as pe
from calibrate import CFG, ROSTERS
from inputs import write
from mask_kappa import count_prefix, excluded, masked_cm
from zero import blocks_and_pairs, prefix


def direct_pair(y, preds, rows, intervals, indices, i, margin):
    """Independent reference for pair i: boolean masks and bincount only.

    `preds` is the prediction array, `rows` the model row indices to compare."""
    n = len(y)
    keep = np.ones(n, bool)
    for arm in indices:
        for lo, hi in intervals[arm[i]]:
            keep[max(0, lo - margin):hi + margin] = False
    keep &= y >= 0
    truth = np.bincount(y[keep], minlength=5)
    cms = np.stack([np.bincount(y[keep] * 5 + preds[row, keep], minlength=25).reshape(5, 5)
                    for row in rows])
    return truth, cms, int(keep.sum())


def make_scheme(n_epochs, b_index, seed, single_len=60, triple_len=20):
    """Original four-arm geometry: one 30-minute single block (60 epochs) at every
    epoch start, 40 random 3x10-minute triples (20 epochs each), one covered triple.
    All spans stay inside [0, n_epochs] like the real grid."""
    rng = np.random.default_rng(seed)
    intervals = [[(i, i + single_len)] for i in range(n_epochs)]
    for _ in range(40):
        start = int(rng.integers(0, max(1, n_epochs - 3 * triple_len + 1)))
        room = n_epochs - 3 * triple_len - start
        jitter = int(rng.integers(0, room + 1))
        intervals.append([(start, start + triple_len),
                          (start + triple_len + jitter, start + 2 * triple_len + jitter),
                          (start + 2 * triple_len + jitter, start + 3 * triple_len + jitter)])
    intervals.append([(n_epochs // 3 - triple_len // 2, n_epochs // 3 + triple_len // 2),
                      (2 * n_epochs // 3 - triple_len // 2, 2 * n_epochs // 3 + triple_len // 2),
                      (n_epochs - triple_len, n_epochs)])
    for spans in intervals:
        for lo, hi in spans:
            # lo must stay inside the night (excluded() clips hi); singles may
            # overrun the end like the real single-block grid.
            assert 0 <= lo <= n_epochs and lo < hi, (lo, hi)
    assert len(intervals) == n_epochs + 41
    return intervals, b_index, n_epochs


def make_night(n_epochs=200, b_index=7, seed=0, p_invalid=0.03):
    rng = np.random.default_rng(seed)
    y = rng.choice(5, n_epochs).astype(np.int16)
    y[rng.random(n_epochs) < p_invalid] = -1
    intervals, _, _ = make_scheme(n_epochs, b_index, seed)
    preds, zeros = [], []
    for row in range(len(intervals)):
        p = y.copy()
        flip = rng.random(n_epochs) < 0.45
        p[flip] = rng.integers(0, 5, int(flip.sum()))
        p[y < 0] = 0
        preds.append(p.astype(np.int8))
    for quality in (0.35, 0.55):
        z = y.copy()
        flip = rng.random(n_epochs) < quality
        z[flip] = rng.integers(0, 5, int(flip.sum()))
        z[y < 0] = 0
        zeros.append(z.astype(np.int8))
    zero = np.stack((zeros[0], zeros[1], zeros[0]))  # (3, N): K1, Seq, YASA rows
    return y, np.stack(preds), zero


def reference_audit(y, preds, intervals, b, n, margin):
    blocks, indices = blocks_and_pairs(intervals, b, n)
    total = len(indices[0])
    truth_rows, kept_rows, cms = [], [], {arm: [] for arm in range(4)}
    for i in range(total):
        rows = [arm[i] for arm in indices]
        truth, pair_cms, kept = direct_pair(y, preds, rows, intervals, indices, i, margin)
        truth_rows.append(truth)
        kept_rows.append(kept)
        for arm, cm in enumerate(pair_cms):
            cms[arm].append(cm)
    support = np.stack(truth_rows).sum(0)
    hist = np.bincount(kept_rows)
    macro = []
    for arm in range(4):
        arr = np.stack(cms[arm])
        t = arr.sum(-1)
        p = arr.sum(-2)
        d = np.diagonal(arr, axis1=-2, axis2=-1)
        f = 200 * d / np.maximum(t + p, 1)
        valid = arr.sum((-1, -2)) > 0
        macro.append(float(f.mean(-1)[valid].mean()))
    return {"mask": {"truth_support": support.tolist(), "retained_hist": hist.tolist()},
            "macro": macro}


def check_all_pairs(y, preds, intervals, b, n, margin, model_rows=None):
    """Compare prefix-based masks and metrics with direct counting for every pair."""
    blocks, indices = blocks_and_pairs(intervals, b, n)
    lo, hi = excluded(blocks, indices, n, margin)
    p25 = prefix(y, preds)
    p_truth = count_prefix((y[:, None] == np.arange(5)) & (y >= 0)[:, None])
    truth = p_truth[-1] - (p_truth[hi] - p_truth[lo]).sum(1)
    for i in range(len(lo)):
        rows = model_rows if model_rows is not None else [arm[i] for arm in indices]
        t_ref, cms_ref, n_ref = direct_pair(y, preds, rows, intervals, indices, i, margin)
        np.testing.assert_array_equal(truth[i], t_ref)
        assert int(truth[i].sum()) == n_ref
        for k, row in enumerate(rows):
            cm = masked_cm(p25, np.array([row]), lo[i:i + 1], hi[i:i + 1])[0]
            np.testing.assert_array_equal(cm, cms_ref[k])
            t = cm.sum(-1)
            p = cm.sum(-2)
            d = np.diagonal(cm)
            mae, signed, f1 = pe.proportion(truth[i:i + 1], p[None], d[None])
            if n_ref > 0:
                np.testing.assert_allclose(mae[0], 100 * np.abs(p - t) / n_ref, rtol=1e-12)
                np.testing.assert_allclose(signed[0], 100 * (p - t) / n_ref, rtol=1e-12)
                np.testing.assert_allclose(f1[0], 200 * d / np.maximum(t + p, 1), rtol=1e-12)
            else:
                assert np.isnan(mae[0]).all() and np.isnan(signed[0]).all() \
                    and np.isnan(f1[0]).all()


def test_night_path():
    y, preds, zero = make_night(seed=1)
    new_pred = np.roll(preds, 3, axis=0).copy()
    intervals, b, n = make_scheme(len(y), 7, seed=1)
    scheme = (intervals, b, n)
    # The real {cohort}_four_arm audit stores the SeqSleepNet macro, so the
    # reference audit is built from the SeqSleepNet-side predictions.
    audit = {f"joint_{m}": reference_audit(y, new_pred, intervals, b, n, m) for m in (0, 30)}
    with np.errstate(invalid="ignore"):
        rows = pe.night(y, zero, preds, new_pred, scheme, audit, pilot=True)
    for delta in (0, 15):
        margin = delta * 2
        check_all_pairs(y, preds, intervals, b, n, margin)
        check_all_pairs(y, new_pred, intervals, b, n, margin)
        check_all_pairs(y, zero, intervals, b, n, margin, model_rows=[2])
        check_all_pairs(y, zero, intervals, b, n, margin, model_rows=[0])
        entry = rows[str(delta)]
        assert 0 <= entry["retained"] <= 1
        for model in pe.MODELS:
            for arm in pe.ARMS:
                for key in ("mae", "signed"):
                    values = [v for v in entry[model]["arms"][arm][key] if v is not None]
                    if values:
                        lower = -1e-9 if key == "mae" else -100 - 1e-9
                        assert min(values) >= lower, (delta, model, arm, key)
                        assert max(values) <= 100 + 1e-9
                for key in ("mae", "signed", "f1"):
                    values = [v for v in entry[model]["arms"][arm][key] if v is not None]
                    assert all(-100 - 1e-9 <= v <= 100 + 1e-9 for v in values)
            if model != "YASA":
                for key in ("mae", "signed", "f1"):
                    values = [v for v in entry[model]["d_minus_a"][key] if v is not None]
                    assert all(-100 - 1e-9 <= v <= 100 + 1e-9 for v in values)
        # retained fraction equals the direct per-pair average.
        blocks, indices = blocks_and_pairs(intervals, b, n)
        kept_frac = []
        for i in range(len(indices[0])):
            _, _, kept = direct_pair(y, preds, [arm[i] for arm in indices], intervals,
                                     indices, i, margin)
            kept_frac.append(kept)
        assert abs(entry["retained"] - np.mean(kept_frac) / (y >= 0).sum()) < 1e-12
    # A wrong audit must trip the alignment assertions.
    bad = {f"joint_{m}": reference_audit(y, new_pred, intervals, b, n, m) for m in (0, 30)}
    bad["joint_0"]["mask"]["truth_support"][0] += 1
    try:
        pe.night(y, zero, preds, new_pred, scheme, bad, pilot=False)
        raise AssertionError("audit mismatch was not caught")
    except AssertionError:
        pass
    # A K1-side audit (wrong model) must also trip the macro alignment.
    wrong_model = {f"joint_{m}": reference_audit(y, preds, intervals, b, n, m) for m in (0, 30)}
    try:
        pe.night(y, zero, preds, new_pred, scheme, wrong_model, pilot=False)
        raise AssertionError("wrong-model audit macro was not caught")
    except AssertionError:
        pass


def test_absent_stage():
    n = 300
    y = np.zeros(n, dtype=np.int16)          # only stage W
    intervals, b, _ = make_scheme(n, 5, seed=3)
    scheme = (intervals, b, n)
    preds = np.zeros((len(intervals), n), dtype=np.int8)   # never predicts N3 etc.
    zero = np.zeros((3, n), dtype=np.int8)
    audit = {f"joint_{m}": reference_audit(y, preds, intervals, b, n, m) for m in (0, 30)}
    with np.errstate(invalid="ignore"):
        rows = pe.night(y, zero, preds, preds, scheme, audit, pilot=True)
    entry = rows["0"]["K1"]["arms"]["A"]
    assert entry["mae"][0] == 0 and entry["signed"][0] == 0     # W exact
    assert all(v == 0 for v in entry["mae"][1:])                # absent stages: error = predicted share
    blocks, indices = blocks_and_pairs(intervals, b, n)
    present0 = sum(1 for i in range(len(indices[0]))
                   if direct_pair(y, preds, [arm[i] for arm in indices], intervals,
                                  indices, i, 0)[0][0] > 0)
    assert entry["present_pairs"][0] == present0
    assert entry["present_pairs"][1:] == [0, 0, 0, 0]
    if present0 > 0:
        assert entry["f1"][0] == 100                              # truth-support rule
    else:
        assert entry["f1"][0] is None
    assert all(v is None for v in entry["f1"][1:])


def test_empty_masks():
    n, b_index = 60, 30
    y = np.full(n, 2, dtype=np.int16)
    intervals, b, _ = make_scheme(n, b_index, seed=5)
    scheme = (intervals, b, n)
    preds = np.zeros((len(intervals), n), dtype=np.int8)
    zero = np.zeros((3, n), dtype=np.int8)
    audit = {f"joint_{m}": reference_audit(y, preds, intervals, b, n, m) for m in (0, 30)}
    with np.errstate(invalid="ignore"):
        rows = pe.night(y, zero, preds, preds, scheme, audit, pilot=True)
    blocks, indices = blocks_and_pairs(intervals, b, n)
    for delta in (0, 15):
        entry = rows[str(delta)]
        expected_empty = 0
        for i in range(len(indices[0])):
            keep = np.ones(n, bool)
            for arm in indices:
                for lo, hi in intervals[arm[i]]:
                    keep[max(0, lo - delta * 2):hi + delta * 2] = False
            expected_empty += int((keep & (y >= 0)).sum() == 0)
        assert entry["empty"] == expected_empty, (delta, entry["empty"], expected_empty)
        assert 0 <= entry["retained"] <= 1


def test_signs_d_minus_a():
    n, b = 100, 2
    y = np.zeros(n, dtype=np.int16)
    # Hand-built geometry: exclusions stay inside [40, 100] so early epochs survive.
    intervals = [[(i, i + 60)] for i in range(n)]
    for _ in range(40):
        intervals.append([(60, 80), (61, 81), (62, 82)])
    intervals.append([(40, 60), (60, 80), (80, 100)])
    assert len(intervals) == n + 41
    scheme = (intervals, b, n)
    preds = np.zeros((len(intervals), n), dtype=np.int8)
    preds[:n] = 1                  # A arm rows: always wrong
    preds[n + 40] = 0              # D arm row: always right
    zero = np.zeros((3, n), dtype=np.int8)
    audit = {f"joint_{m}": reference_audit(y, preds, intervals, b, n, m) for m in (0, 30)}
    with np.errstate(invalid="ignore"):
        rows = pe.night(y, zero, preds, preds, scheme, audit, pilot=True)
    entry = rows["0"]["K1"]
    assert entry["arms"]["A"]["mae"][0] == 100 and entry["arms"]["D"]["mae"][0] == 0
    assert entry["d_minus_a"]["mae"][0] == -100          # negative = error fell
    assert entry["arms"]["A"]["f1"][0] == 0 and entry["arms"]["D"]["f1"][0] == 100
    assert entry["d_minus_a"]["f1"][0] == 100            # positive = F1 rose
    assert entry["d_minus_a"]["signed"][0] == 100        # signed A = -100, D = 0


def fake_rows(rng, records, roster, seed):
    rows = {}
    for rec in records:
        entry = {}
        for delta in ("0", "15"):
            d = {"retained": float(rng.uniform(0.3, 0.7)), "empty": int(rng.integers(0, 3))}
            for model in pe.MODELS:
                arms = {}
                for arm in pe.ARMS:
                    if model == "YASA":
                        mae = rng.uniform(0.5, 6, 5) + roster           # seed-invariant
                        signed = rng.uniform(-6, 6, 5) + roster
                    else:
                        mae = rng.uniform(0.5, 6, 5) + roster + seed
                        signed = rng.uniform(-6, 6, 5) + roster + seed
                    arms[arm] = {"mae": [float(v) for v in mae],
                                 "signed": [float(v) for v in signed],
                                 "f1": [float(v) for v in rng.uniform(20, 90, 5)],
                                 "present_pairs": [int(v) for v in rng.integers(100, 1000, 5)]}
                d[model] = {"arms": arms}
                if model != "YASA":  # YASA has no D-A: zero by construction
                    d[model]["d_minus_a"] = {
                        k: [arms["D"][k][s] - arms["A"][k][s] for s in range(5)]
                        for k in ("mae", "signed", "f1")}
            entry[delta] = d
        entry["full_composition"] = [0.2] * 5
        entry["full_truth_epochs"] = 1000
        rows[rec] = entry
    return rows


def hierarchical_mean(shards, records, get, ids):
    """Reference aggregation in spec order: rosters -> subjects -> seeds."""
    by_subject = []
    for i in ids:
        per = np.stack([np.asarray(get(shards[ROSTERS[r]][s][records[i]]), dtype=float)
                        for r in range(len(ROSTERS)) for s in CFG["seeds"]])
        per = per.reshape(len(ROSTERS), len(CFG["seeds"]), -1)
        by_subject.append(np.nanmean(per, axis=0))
    return np.nanmean(np.nanmean(np.stack(by_subject), axis=0), axis=0)


def yasa_mean(shards, records, get, ids):
    """YASA reference: rosters -> subjects, seed 0 column only."""
    by_subject = []
    for i in ids:
        per = np.stack([np.asarray(get(shards[ROSTERS[r]][0][records[i]]), dtype=float)
                        for r in range(len(ROSTERS))])
        by_subject.append(np.nanmean(per, axis=0))
    return np.nanmean(np.stack(by_subject), axis=0)


def write_shards(tmp, cohort, records, rng):
    shards = {}
    for roster in ROSTERS:
        shards[roster] = {}
        for seed in CFG["seeds"]:
            rows = fake_rows(rng, records, roster, seed)
            shards[roster][seed] = rows
            write(tmp / f"{cohort}_shard_{roster:02}_{seed}.json", rows)
    return shards


def test_report_hmc():
    tmp = Path(tempfile.mkdtemp(prefix="pe_report_"))
    pe.OUT = tmp
    records = [f"SN{i:03d}" for i in range(50)]
    shards = write_shards(tmp, "hmc", records, np.random.default_rng(11))
    pe.report("hmc")
    summary = json.loads((tmp / "hmc_summary.json").read_text())
    assert list(summary["groups"]) == ["all"]
    assert summary["rosters_used"] == len(ROSTERS) == 8
    assert summary["seeds_used"] == len(CFG["seeds"]) == 5
    assert summary["shards_read"] == 40
    for delta in ("0", "15"):
        entry = summary["groups"]["all"][delta]
        # empty_pairs is the full-hierarchy total, not the roster average.
        expected_empty = sum(shards[ROSTERS[r]][s][rec][delta]["empty"]
                             for r in range(len(ROSTERS)) for s in CFG["seeds"]
                             for rec in records)
        assert entry["empty_pairs"] == expected_empty
        for model in ("K1", "SeqSleepNet"):
            for arm in pe.ARMS:
                for metric in ("mae", "signed"):
                    expect = hierarchical_mean(
                        shards, records,
                        lambda v, m=model, a=arm, k=metric: v[delta][m]["arms"][a][k],
                        range(50))
                    got = np.asarray(entry[model]["arms"][arm][metric]["estimate"])
                    np.testing.assert_allclose(got, expect, atol=1e-9)
                    lo, hi = np.asarray(entry[model]["arms"][arm][metric]["ci95"][0]), \
                        np.asarray(entry[model]["arms"][arm][metric]["ci95"][1])
                    assert (lo <= got).all() and (got <= hi).all()
                # valid sample range is aggregated and reported
                expected_support = sum(
                    shards[ROSTERS[r]][s][rec][delta][model]["arms"][arm]["present_pairs"][stage]
                    for r in range(len(ROSTERS)) for s in CFG["seeds"]
                    for rec in records for stage in range(5))
                assert sum(entry[model]["present_pairs"][arm]) == expected_support
            for metric in ("mae", "signed"):
                expect = hierarchical_mean(
                    shards, records,
                    lambda v, m=model, k=metric: v[delta][m]["d_minus_a"][k], range(50))
                np.testing.assert_allclose(
                    np.asarray(entry[model]["d_minus_a"][metric]["estimate"]), expect, atol=1e-9)
        # YASA: fixed model, seed-0 column only (subjects resampled, no seed variance).
        for metric in ("mae", "signed"):
            expect = yasa_mean(
                shards, records, lambda v, a="A", k=metric: v["0"]["YASA"]["arms"][a][k], range(50))
            got = np.asarray(summary["groups"]["all"]["0"]["YASA"]["arms"]["A"][metric]["estimate"])
            np.testing.assert_allclose(got, expect, atol=1e-9)
        assert "d_minus_a" not in summary["groups"]["all"][delta]["YASA"]
        assert summary["groups"]["all"][delta]["dropped_subjects"] == {}


def test_report_missing_subject():
    tmp = Path(tempfile.mkdtemp(prefix="pe_report_miss_"))
    pe.OUT = tmp
    records = [f"SN{i:03d}" for i in range(50)]
    shards = write_shards(tmp, "hmc", records, np.random.default_rng(17))
    # Subject SN000: every pair mask empty at delta 15 in every roster and seed.
    for roster in ROSTERS:
        for seed in CFG["seeds"]:
            entry = shards[roster][seed][records[0]]["15"]
            for model in pe.MODELS:
                for arm in pe.ARMS:
                    entry[model]["arms"][arm] = {"mae": [None] * 5, "signed": [None] * 5,
                                                 "f1": [None] * 5, "present_pairs": [0] * 5}
                if model != "YASA":
                    entry[model]["d_minus_a"] = {k: [None] * 5 for k in ("mae", "signed", "f1")}
            entry["retained"] = None
            write(tmp / f"hmc_shard_{roster:02}_{seed}.json", shards[roster][seed])
    pe.report("hmc")  # must not crash: the subject is recorded missing and excluded
    summary = json.loads((tmp / "hmc_summary.json").read_text())
    dropped = summary["groups"]["all"]["15"]["dropped_subjects"]
    assert dropped.get("retained") == 1
    assert dropped.get("K1 A mae") == 1 and dropped.get("YASA D signed") == 1
    for model in ("K1", "SeqSleepNet"):
        for arm in pe.ARMS:
            expect = hierarchical_mean(
                shards, records,
                lambda v, m=model, a=arm, k="mae": v["15"][m]["arms"][a][k], range(1, 50))
            got = np.asarray(summary["groups"]["all"]["15"][model]["arms"][arm]["mae"]["estimate"])
            np.testing.assert_allclose(got, expect, atol=1e-9)
        expect = hierarchical_mean(
            shards, records, lambda v, m=model, k="mae": v["15"][m]["d_minus_a"][k], range(1, 50))
        got = np.asarray(summary["groups"]["all"]["15"][model]["d_minus_a"]["mae"]["estimate"])
        np.testing.assert_allclose(got, expect, atol=1e-9)


def test_report_dod_strata():
    tmp = Path(tempfile.mkdtemp(prefix="pe_report_dod_"))
    pe.OUT = tmp
    records = [f"dodo_{i:03d}" for i in range(55)] + [f"dodh_{i:03d}" for i in range(25)]
    shards = write_shards(tmp, "dod", records, np.random.default_rng(13))
    pe.report("dod")
    summary = json.loads((tmp / "dod_summary.json").read_text())
    assert list(summary["groups"]) == ["all", "dodo", "dodh"]
    dodo_ids, dodh_ids = range(55), range(55, 80)
    for metric in ("mae", "signed"):
        dodo = hierarchical_mean(
            shards, records, lambda v, k=metric: v["0"]["K1"]["arms"]["A"][k], dodo_ids)
        dodh = hierarchical_mean(
            shards, records, lambda v, k=metric: v["0"]["K1"]["arms"]["A"][k], dodh_ids)
        combined = 55 / 80 * dodo + 25 / 80 * dodh
        got = np.asarray(summary["groups"]["all"]["0"]["K1"]["arms"]["A"][metric]["estimate"])
        np.testing.assert_allclose(got, combined, atol=1e-9)
        got_dodo = np.asarray(
            summary["groups"]["dodo"]["0"]["K1"]["arms"]["A"][metric]["estimate"])
        np.testing.assert_allclose(got_dodo, dodo, atol=1e-9)
        got_dodh = np.asarray(
            summary["groups"]["dodh"]["0"]["K1"]["arms"]["A"][metric]["estimate"])
        np.testing.assert_allclose(got_dodh, dodh, atol=1e-9)


if __name__ == "__main__":
    test_night_path()
    print("night path + all-pair direct cross-check OK")
    test_absent_stage()
    print("absent-stage rule OK")
    test_empty_masks()
    print("empty-mask handling OK")
    test_signs_d_minus_a()
    print("D minus A sign conventions OK")
    test_report_hmc()
    print("HMC aggregation + bootstrap axes + YASA single-seed OK")
    test_report_missing_subject()
    print("missing-subject exclusion + recording OK")
    test_report_dod_strata()
    print("DOD strata weighting OK")
    print("SELFTEST OK")
