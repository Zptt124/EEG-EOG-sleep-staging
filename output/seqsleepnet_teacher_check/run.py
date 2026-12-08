"""Paired HMC SeqSleepNet teacher check using the existing PhysioEx implementation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
import time

import mne
import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PREVIOUS = ROOT / "output/hmc_multilead_distillation"
WORK = Path(os.environ["EEG_SEQ_RUN"])
CACHE = Path(os.environ["EEG_TEACHER_CACHE"])
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiment4/week4/seqsleepnet_yasa_20261204"))
from inputs import CFG, HMC_RAW, HMC_MAP, annotations, runs, window_positions, write
from physioex.data.presets import seqsleepnet_pipeline
from physioex.models.seqsleepnet import SeqSleepNet

EXTRA = ["EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EMG chin", "ECG"]
SPLIT = json.loads((PREVIOUS / "split.json").read_text())
SEED = SPLIT["seed"]
MICRO = CFG["microbatch"]
EPOCHS = CFG["epochs"]


def prepare(name):
    dest = CACHE / f"{name}.npz"
    if dest.exists():
        return
    with np.load(WORK / "hmc_inputs" / f"{name}.npz") as old:
        existing, valid = old["x"], old["valid"]
    with np.load(ROOT / "output/yasa_selection_20261208/inputs/hmc" / f"{name}.npz") as ref:
        offset, ref_y, ref_valid = int(ref["offset"]), ref["y"], ref["valid"]
    with mne.io.read_raw_edf(HMC_RAW / f"{name}.edf", preload=False, verbose="ERROR") as raw:
        fs = int(raw.info["sfreq"])
        per = fs * 30
        assert fs == 256 and len(valid) == raw.n_times // per
        assert all(raw._orig_units[ch] in {"µV", "uV", "μV"} for ch in EXTRA)
        x = raw.get_data(picks=EXTRA, stop=len(valid) * per)
        y = annotations(HMC_RAW / f"{name}_sleepscoring.edf", len(valid), raw.info["meas_date"], HMC_MAP)
    limit = offset + len(ref_y)
    np.testing.assert_array_equal(valid[offset:limit], ref_valid)
    np.testing.assert_array_equal(y[offset:limit][ref_valid], ref_y[ref_valid])
    common = valid & np.isfinite(x.reshape(len(EXTRA), -1, per)).all(axis=(0, 2))
    y[:offset] = -1
    y[limit:] = -1
    y[~common] = -1
    filt, resample, stft = seqsleepnet_pipeline().compile(fs).steps
    spectra = np.zeros((len(y), 7, 29, 129), dtype=np.float16)
    spectra[:, :2] = existing
    # Filter the auxiliary channels on the same finite sequence runs as the evaluation.
    for lo, hi in runs(common):
        for ch, wave in enumerate(x, 2):
            epoch_wave = resample.apply(filt.apply(wave[lo * per:hi * per] * 1e6)).reshape(hi - lo, 3000)
            spectra[lo:hi, ch] = stft.apply(epoch_wave)
    assert np.isfinite(spectra).all()
    ix, owner = window_positions(common)
    labels = np.where(owner >= 0, y[np.maximum(owner, 0)], -1)
    keep = (labels >= 0).any(axis=1)
    assert (labels >= 0).sum() == (y >= 0).sum() > 0
    pending = dest.with_suffix(".pending.npz")
    np.savez(pending, x=spectra[ix[keep]], y=labels[keep], extra_nonfinite_epochs=int((valid & ~common).sum()))
    pending.replace(dest)


def load(names):
    batches = []
    for name in names:
        with np.load(CACHE / f"{name}.npz") as item:
            batches.append((item["x"], item["y"]))
    return tuple(np.concatenate(v) for v in zip(*batches, strict=True)) + (
        np.repeat(np.arange(len(names)), [len(y) for _, y in batches]),)


def metrics(counts):
    denom = counts.sum(1) + counts.sum(2)
    f1 = 200 * counts.diagonal(axis1=1, axis2=2) / np.maximum(denom, 1)
    return np.column_stack([f1.mean(1), f1])


@torch.inference_mode()
def score(model, dev, channels):
    model.eval()
    x, y, subj = dev
    counts = np.zeros((len(SPLIT["development"]), 5, 5), dtype=np.int64)
    for start in range(0, len(x), MICRO):
        s = slice(start, start + MICRO)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(torch.as_tensor(np.ascontiguousarray(x[s, :, :channels]), device="cuda")).argmax(-1).cpu().numpy()
        keep = y[s] >= 0
        ids = np.broadcast_to(subj[s, None], keep.shape)[keep]
        codes = ids * 25 + y[s][keep] * 5 + pred[keep]
        counts += np.bincount(codes, minlength=counts.size).reshape(counts.shape)
    return counts


def checkpoint(path, value):
    temp = path.with_suffix(".tmp.pt")
    torch.save(value, temp)
    temp.replace(path)


def fit(train, dev, channels, tag, teacher=None):
    x, y, _ = train
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = SeqSleepNet(**{**CFG["model"], "in_chan": channels}).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    latest = OUT / f"{tag}_latest.pt"
    best_path = OUT / f"{tag}_best.pt"
    history, best = [], -1.
    if latest.exists():
        last = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(last["model"])
        optim.load_state_dict(last["optimizer"])
        scaler.load_state_dict(last["scaler"])
        rng.set_state(last["rng"])
        torch.cuda.set_rng_state(last["cuda_rng"])
        history, best = last["history"], last["best"]
    for epoch in range(len(history), EPOCHS):
        tick = time.monotonic()
        model.train()
        ids = torch.randperm(len(y), generator=rng).numpy()
        for pack in np.array_split(ids, np.arange(CFG["batch_size"], len(ids), CFG["batch_size"])):
            optim.zero_grad(set_to_none=True)
            n = int((y[pack] >= 0).sum())
            for start in range(0, len(pack), MICRO):
                ix = pack[start:start + MICRO]
                xx = torch.as_tensor(x[ix, :, :channels], device="cuda")
                yy = torch.as_tensor(y[ix], dtype=torch.long, device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    pred = model(xx)
                    loss = F.cross_entropy(pred.flatten(0, 1), yy.flatten(), ignore_index=-1, reduction="sum") / n
                    if teacher is not None:
                        keep = yy >= 0
                        target = torch.as_tensor(teacher[ix], dtype=torch.float32, device="cuda")
                        kd = F.kl_div(F.log_softmax(pred[keep].float() / 2, dim=-1),
                                      F.softmax(target[keep] / 2, dim=-1), reduction="sum") / n
                        loss = .5 * loss + 2 * kd
                scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        counts = score(model, dev, channels)
        m = metrics(counts).mean(0)
        if m[0] > best:
            best = float(m[0])
            checkpoint(best_path, {"model": model.state_dict(), "epoch": epoch + 1, "counts": counts.tolist()})
        history.append(m.tolist())
        checkpoint(latest, {"model": model.state_dict(), "optimizer": optim.state_dict(), "scaler": scaler.state_dict(),
                            "history": history, "rng": rng.get_state(), "cuda_rng": torch.cuda.get_rng_state(), "best": best})
        print(f"{tag} {epoch+1}/{EPOCHS} macro={m[0]:.3f} N1={m[2]:.3f} REM={m[5]:.3f} seconds={time.monotonic()-tick:.1f}", flush=True)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    return best["epoch"], np.asarray(best["counts"]), history


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    names = SPLIT["train"] + SPLIT["development"]
    assert len(set(names)) == len(names) == 50
    write(OUT / "protocol.json", {"train": SPLIT["train"], "development": SPLIT["development"], "seed": SEED,
        "config": CFG, "channels": {"dual": ["EEG F4-M1", "EOG E1-M2 minus E2-M2"],
                                    "additional": EXTRA}, "primary": "multilead minus dual development macro-F1"})
    tick = time.monotonic()
    print("Starting SN086/SN140 engineering checks", flush=True)
    for name in ("SN086", "SN140"):
        prepare(name)
        with np.load(CACHE / f"{name}.npz") as f:
            x = f["x"][:1]
            for c in (2, 7):
                model = SeqSleepNet(**{**CFG["model"], "in_chan": c}).cuda().eval()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    logits = model(torch.as_tensor(np.ascontiguousarray(x[:, :, :c]), device="cuda"))
                assert logits.shape == (1, 20, 5) and torch.isfinite(logits).all()
        print(f"Smoke {name} passed; elapsed={time.monotonic()-tick:.1f}s", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, _ in enumerate(pool.map(prepare, names), 1):
            if i % 5 == 0:
                print(f"Prepared {i}/50; elapsed={time.monotonic()-tick:.1f}s", flush=True)
    train, dev = load(SPLIT["train"]), load(SPLIT["development"])
    assert not np.any(dev[1].reshape(-1) < -1)
    dual_epoch, dual, dual_history = fit(train, dev, 2, "dual")
    multi_epoch, multi, multi_history = fit(train, dev, 7, "multi")
    assert np.array_equal(dual.sum(2), multi.sum(2))
    a, b = metrics(dual), metrics(multi)
    d = b - a
    idx = np.random.default_rng(SEED).integers(0, len(d), (10000, len(d)))
    interval = np.quantile(d[idx].mean(1), [.025, .975], axis=0).T
    write(OUT / "results.json", {"classes": ["Macro", "W", "N1", "N2", "N3", "REM"], "dual_epoch": dual_epoch,
        "multi_epoch": multi_epoch, "dual": a.mean(0).tolist(), "multi": b.mean(0).tolist(),
        "delta": d.mean(0).tolist(), "ci95": interval.tolist(), "positive": (d > 0).sum(0).tolist(),
        "participants": [{"id": n, "dual": a[i].tolist(), "multi": b[i].tolist(), "delta": d[i].tolist(),
                          "support": dual[i].sum(1).tolist()} for i, n in enumerate(SPLIT["development"])],
        "dual_history": dual_history, "multi_history": multi_history, "train_labels": int((train[1] >= 0).sum()),
        "dev_labels": int((dev[1] >= 0).sum()), "seconds": time.monotonic() - tick})
    print("Finished paired teacher check", flush=True)


if __name__ == "__main__":
    main()
