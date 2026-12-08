"""HMC pilot: cleaner multilead supervision and matched simulated dropout."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
from time import monotonic

import mne
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "experiment4/week4/seqsleepnet_yasa_20261204"))
from inputs import HMC_RAW, HMC_MAP, annotations
from external import dod_signal

SEED, EPOCHS = 20261208, 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE = ROOT / "output/yasa_selection_20261208/inputs"
RAW_DOD = ROOT / "output/c_dod_external_20261203/local_h5"
BANDS = np.array([.5, 1, 2, 4, 7, 9, 12, 15, 20, 25, 32, 40])
ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def features(raw, fs):
    # Six nonoverlapping 5 s spectra per 30 s epoch. No filtering across boundaries.
    frames = raw.reshape(len(raw), -1, 6, fs * 5) * 1e6
    freq = np.fft.rfftfreq(fs * 5, 1 / fs)
    power = abs(np.fft.rfft(frames * np.hanning(fs * 5), axis=-1))**2 / (fs * 5)**2
    bands = [np.log(power[..., (freq >= lo) & (freq < hi)].mean(axis=-1) + 1e-8)
             for lo, hi in zip(BANDS[:-1], BANDS[1:])]
    return np.stack(bands, axis=-1).transpose(1, 0, 2, 3).reshape(frames.shape[1], len(raw), -1).astype("float32")


def read(path):
    with np.load(path) as a:
        y, valid, offset = a["y"], a["valid"].astype(bool), int(a["offset"])
    if path.parent.name == "hmc":
        with mne.io.read_raw_edf(HMC_RAW / f"{path.stem}.edf", preload=False, verbose="ERROR") as raw:
            fs = int(raw.info["sfreq"])
            clock = raw.info["meas_date"]
            names = ["EEG F4-M1", "EOG E1-M2", "EOG E2-M2", "EEG C4-M1",
                     "EEG O2-M1", "EEG C3-M2", "EMG chin", "ECG"]
            assert all(raw._orig_units[ch] in {"µV", "uV", "μV"} for ch in names)
            x = raw.get_data(picks=names, start=offset * fs * 30, stop=(offset + len(y)) * fs * 30)
            truth = annotations(HMC_RAW / f"{path.stem}_sleepscoring.edf", raw.n_times // (fs * 30), clock, HMC_MAP)
        np.testing.assert_array_equal(truth[offset:offset + len(y)][valid], y[valid])
        x = np.concatenate((x[:1], x[1:2] - x[2:3], x[3:]))
    else:
        raw, fs, native_valid, _ = dod_signal(RAW_DOD / f"{path.stem}.h5")
        np.testing.assert_array_equal(native_valid[offset:offset + len(y)], valid)
        x = raw[:, offset * fs * 30:(offset + len(y)) * fs * 30]
    assert x.shape[1] == len(y) * fs * 30
    assert np.isfinite(x).all() and (valid & (y >= 0)).any()
    return x, fs, y, valid


def drop_positions(valid, seed):
    nblocks = max(1, round(valid.sum() * .10 / 10))
    starts = np.flatnonzero(np.convolve(valid.astype(int), np.ones(10, dtype=int), "valid") == 10)
    chosen = []
    for start in np.random.default_rng(seed).permutation(starts):
        if all(abs(start - other) > 10 for other in chosen):
            chosen.append(start)
        if len(chosen) == nblocks:
            break
    assert len(chosen) == nblocks
    return np.isin(np.arange(len(valid)), np.concatenate([np.arange(s, s + 10) for s in chosen]))


def transform(feat, valid, channel=None, dropped=None):
    known = np.broadcast_to(valid[:, None], feat.shape[:2]).copy()
    if channel is not None:
        known[dropped, channel] = False
    normal = np.zeros_like(feat)
    for ch in range(feat.shape[1]):
        keep = known[:, ch]
        reference = feat[keep, ch]
        normal[keep, ch] = (reference - reference.mean(0)) / reference.std(0).clip(.01)
    return np.concatenate((normal, known[..., None]), axis=-1)


def smoke(path):
    raw, fs, y, valid = read(path)
    feat = features(raw, fs)[:, :2]
    lost = drop_positions(valid, SEED)
    result = {"night": path.stem, "valid_epochs": int(valid.sum()), "dropped_epochs": int(lost.sum())}
    for ch in range(2):
        damaged = raw[:2].copy()
        damaged[ch].reshape(-1, fs * 30)[lost] = 0
        masked = transform(features(damaged, fs), valid, ch, lost)
        reference = transform(feat, valid, ch, lost)
        np.testing.assert_array_equal(masked, reference)
        clean = transform(feat, valid)
        np.testing.assert_array_equal(masked[:, 1-ch], clean[:, 1-ch])
        assert not np.any(masked[lost, ch])
        delta = masked[valid & ~lost, ch, :-1] - clean[valid & ~lost, ch, :-1]
        result[f"channel_{ch}_normal_rms_change"] = float(np.sqrt(np.mean(delta**2)))
    return result


class Model(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.input = nn.Linear(channels * 67, 64)
        self.context = nn.Conv1d(64, 64, 5, padding=2)
        self.output = nn.Linear(64, 5)

    def forward(self, x):
        x = F.gelu(self.input(x.flatten(1)))
        context = self.context(x.T.unsqueeze(0)).squeeze(0).T
        return self.output(x + F.gelu(context))


def tensor(a):
    return torch.as_tensor(a, device=DEVICE)


def stats(y, pred):
    keep = y >= 0
    c = np.bincount(5 * y[keep] + pred[keep], minlength=25).reshape(5, 5)
    den = c.sum(0) + c.sum(1)
    f1 = np.divide(2 * c.diagonal(), den, out=np.zeros(5), where=den > 0) * 100
    return [float(f1.mean()), *f1.tolist()]


@torch.no_grad()
def predict(model, values):
    return model(tensor(values)).cpu().numpy()


def fit(data, train, dev, tag, channels, augment=False, teacher=None):
    torch.manual_seed(SEED)
    model = Model(channels).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best, state = -np.inf, None
    rng = np.random.default_rng(SEED)
    tick = monotonic()
    for epoch in range(EPOCHS):
        model.train()
        for name in rng.permutation(train):
            f, y, valid, clean = data[name]
            x = clean[:, :channels]
            if augment:
                channel, seed = int(rng.integers(2)), int(rng.integers(2**31))
                x = transform(f[:, :2], valid, channel, drop_positions(valid, seed))
            labels = tensor(y.astype(np.int64))
            scores = model(tensor(x))
            keep = labels >= 0
            loss = F.cross_entropy(scores[keep], labels[keep])
            if teacher is not None:
                target = tensor(teacher[name])[keep]
                kd = F.kl_div(F.log_softmax(scores[keep] / 2, 1), F.softmax(target / 2, 1), reduction="batchmean")
                loss = .5 * loss + 2 * kd
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        vals = [stats(data[n][1], predict(model, data[n][3][:, :channels]).argmax(1)) for n in dev]
        mean = np.mean(vals, 0)
        if mean[0] > best:
            best, state, best_row = mean[0], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, mean.tolist()
        print(f"{tag} epoch {epoch+1}/{EPOCHS} dev={mean[0]:.2f} elapsed={monotonic()-tick:.1f}s", flush=True)
    model.load_state_dict(state)
    torch.save(state, OUT / f"{tag}.pt")
    return model, best_row


def main():
    torch.set_num_threads(2)
    if DEVICE.type == "cuda":
        torch.backends.cudnn.deterministic = True
    started = monotonic()
    paths = sorted((CACHE / "hmc").glob("*.npz"))
    print(f"START smoke; device={DEVICE}", flush=True)
    save("smoke.json", [smoke(CACHE / "hmc" / f"{k}.npz") for k in ("SN086", "SN140")])
    print(f"Smoke passed in {monotonic()-started:.1f}s; starting HMC feature extraction", flush=True)
    data = {}
    for i, path in enumerate(paths, 1):
        raw, fs, y, valid = read(path)
        y[~valid] = -1
        f = features(raw, fs)
        data[path.stem] = (f, y, valid, transform(f, valid))
        if i % 5 == 0:
            print(f"HMC extracted {i}/50 elapsed={monotonic()-started:.1f}s", flush=True)
    names = np.random.default_rng(SEED).permutation(sorted(data)).tolist()
    train, dev = names[:40], names[40:]
    save("split.json", {"train": train, "development": dev, "seed": SEED, "epochs": EPOCHS})
    teacher, t = fit(data, train, dev, "teacher", 7)
    a, baseline = fit(data, train, dev, "A", 2)
    save("gate.json", {"teacher": t, "baseline": baseline, "stages": ["macro", "W", "N1", "N2", "N3", "REM"]})
    if not any(t[i] > baseline[i] for i in (0, 2, 5)):
        print("Teacher gate did not pass on macro, N1 or REM", flush=True)
        return
    targets = {n: predict(teacher, data[n][3]) for n in train}
    models = {"A": a}
    scores = {"A": baseline, "teacher": t}
    for tag in ("B", "C", "D"):
        aug, kd = ARMS[tag]
        models[tag], scores[tag] = fit(data, train, dev, tag, 2, aug, targets if kd else None)
    save("development.json", scores)
    rows = []
    for i, path in enumerate(sorted((CACHE / "dod").glob("*.npz")), 1):
        raw, fs, y, valid = read(path)
        y[~valid] = -1
        f = features(raw, fs)
        seed = SEED + int(path.stem.encode().hex()[-8:], 16)
        lost = drop_positions(valid, seed)
        scenarios = {"clean": transform(f, valid),
                     "eeg_off": transform(f, valid, 0, lost), "eog_off": transform(f, valid, 1, lost)}
        row = {"night": path.stem, "cohort": path.stem.split("_")[0], "drop_epochs": np.flatnonzero(lost).tolist()}
        outputs = {}
        for scenario, x in scenarios.items():
            outputs[scenario] = {}
            for tag, model in models.items():
                pred = predict(model, x).argmax(1)
                outputs[scenario][tag] = {"f1": stats(y, pred), "drop_error": float(np.mean(pred[lost & (y >= 0)] != y[lost & (y >= 0)]))}
        row["scores"] = outputs
        rows.append(row)
        if i % 5 == 0:
            print(f"DOD evaluated {i}/80 elapsed={monotonic()-started:.1f}s", flush=True)
    assert Counter(r["cohort"] for r in rows) == {"dodo": 55, "dodh": 25}
    save("participants.json", rows)
    rng = np.random.default_rng(SEED)
    summaries = {}
    for subset in ("all", "dodo", "dodh"):
        group = [r for r in rows if subset == "all" or r["cohort"] == subset]
        for condition in ("clean", "eeg_off", "eog_off", "drop_mean"):
            conditions = ("eeg_off", "eog_off") if condition == "drop_mean" else (condition,)
            delta = np.array([np.mean([r["scores"][c]["D"]["f1"][0] - r["scores"][c]["B"]["f1"][0]
                                       for c in conditions]) for r in group])
            boots = np.zeros(10000)
            for cohort in sorted({r["cohort"] for r in group}):
                values = delta[[r["cohort"] == cohort for r in group]]
                boots += values[rng.integers(0, len(values), (len(boots), len(values)))].sum(1)
            summaries[f"{subset}/{condition}"] = {"delta_pp": float(delta.mean()),
                "ci95": np.quantile(boots / len(group), [.025, .975]).tolist(),
                "degraded_fraction": float(np.mean(delta < -1))}
    save("summary.json", summaries)
    print(f"Finished in {monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
