"""Build the verified source-only sequence cache and train frozen seed models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from inputs import (CFG, EDF_MAP, HERE, SOURCE, WORK, annotations, derived_edf, digest,
                    signal_mask, source_tables, spectrogram, window_positions, write)


def prepare_night(job):
    record, group, files, hashes, cache = job
    target = cache / f"{record}.npz"
    if target.exists():
        return
    psg, hyp = [SOURCE / "raw" / files[key] for key in ("psg_file", "hyp_file")]
    for path in (psg, hyp):
        assert hashes[f"sleep-cassette/{path.name}"] == digest(path), path.name
    epoch = group.epoch_index.to_numpy()
    lo, hi = int(epoch.min()), int(epoch.max()) + 1
    volts, fs, clock, units = derived_edf(psg, "source", lo, hi)
    valid = signal_mask(volts, fs)
    labels = annotations(hyp, hi, clock, EDF_MAP)
    np.testing.assert_array_equal(labels[epoch], group.y_true.to_numpy(), err_msg=record)
    y = np.full(hi - lo, -1, dtype=np.int8)
    y[epoch - lo] = group.y_true.to_numpy()
    assert valid[y >= 0].all(), (record, np.flatnonzero(~valid & (y >= 0)))
    x = spectrogram(volts, fs, valid)
    pending = target.with_suffix(".tmp.npz")
    np.savez(pending, x=x, y=y, valid=valid, lo=lo, units=units)
    pending.replace(target)
    print("source cache", record, len(y), int((y >= 0).sum()), flush=True)


def prepare(limit):
    data, files, pool, sha = source_tables()
    hashes = {name: value for value, name in map(
        str.split, (SOURCE / "SHA256SUMS.txt").read_text().splitlines())}
    cache = WORK / "source"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(r, g, files.loc[r], hashes, cache) for r, g in data.groupby("record_id")]
    if limit:
        # Both pools participate in the engineering verify, without selecting a checkpoint.
        jobs = [next(j for j in jobs if j[1].subject_id.iloc[0] in pool[key])
                for key in ("subjects", "development")]
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(prepare_night, jobs))
    if not limit:
        assert len(jobs) == 122
        write(WORK / "source_receipt.json", dict(manifest_sha256=sha, train_people=46,
              train_nights=90, train_labels=112626, development_people=16,
              development_nights=32, test_people=16))


def load_batches(development, smoke=False):
    data, _, pool, _ = source_tables()
    people = pool["development" if development else "subjects"]
    groups = list(data[data.subject_id.isin(people)].groupby("record_id"))
    if smoke:
        groups = groups[:1]
    xs, ys, known, ids = [], [], [], []
    for r, group in groups:
        with np.load(WORK / "source" / f"{r}.npz") as f:
            x, y, valid = f["x"], f["y"], f["valid"]
        ix, owner = window_positions(valid)
        targets = np.where(owner >= 0, y[np.maximum(owner, 0)], -1)
        keep = (targets >= 0).any(axis=1)
        xs.append(x[ix[keep]])
        ys.append(targets[keep])
        known.append(int((y >= 0).sum()))
        ids.append(np.full(int(keep.sum()), people.index(group.subject_id.iloc[0]), dtype=np.int8))
        assert (targets >= 0).sum() == known[-1]
    if not smoke:
        assert sum(known) == (41498 if development else 112626)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def make_model():
    from physioex.models.seqsleepnet import SeqSleepNet
    return SeqSleepNet(**CFG["model"]).cuda()


@torch.inference_mode()
def validate(model, data, micro):
    model.eval()
    x, y, subjects = data
    counts = np.zeros((16, 5, 5), dtype=np.int64)
    for start in range(0, len(x), micro):
        s = slice(start, start + micro)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(torch.as_tensor(x[s], device="cuda")).argmax(-1).cpu().numpy()
        ok = y[s] >= 0
        index = np.broadcast_to(subjects[s, None], ok.shape)[ok].astype(np.int64)
        codes = index * 25 + y[s][ok].astype(np.int64) * 5 + pred[ok]
        counts += np.bincount(codes, minlength=16 * 25).reshape(16, 5, 5)
    denom = counts.sum(1) + counts.sum(2)
    scores = (2 * counts.diagonal(axis1=1, axis2=2) / np.maximum(denom, 1)).mean(1)
    return float(scores[counts.sum((1, 2)) > 0].mean())


def checkpoint(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def train(smoke, seeds):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    x, y, _ = load_batches(False, smoke)
    development = load_batches(True, smoke)
    micro = CFG["microbatch"]
    if not smoke:
        assert (HERE / "acceptance.json").is_file(), "Publish preflight acceptance before formal training"
    for seed in seeds:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        model = make_model()
        optim = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
        scaler = torch.amp.GradScaler("cuda")
        directory = WORK / ("engineering" if smoke else "trained")
        directory.mkdir(exist_ok=True)
        latest = directory / f"seed_{seed}_latest.pt"
        best = directory / f"seed_{seed}_best.pt"
        history, best_score = [], -1.
        if latest.exists() and not smoke:
            previous = torch.load(latest, map_location="cpu", weights_only=True)
            assert previous["config"] == digest(HERE / "config.json")
            model.load_state_dict(previous["model"])
            optim.load_state_dict(previous["optimizer"])
            scaler.load_state_dict(previous["scaler"])
            rng.set_state(previous["rng"])
            torch.cuda.set_rng_state(previous["cuda_rng"])
            history, best_score = previous["history"], previous["best_score"]
        for epoch in range(len(history), 1 if smoke else CFG["epochs"]):
            model.train()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            batches = torch.randperm(len(x), generator=rng).numpy()
            if smoke:
                batches = batches[:64]
            total = torch.zeros((), device="cuda")
            seen = 0
            for start in range(0, len(batches), CFG["batch_size"]):
                indices = batches[start:start + CFG["batch_size"]]
                n = int((y[indices] >= 0).sum())
                optim.zero_grad(set_to_none=True)
                for sub in range(0, len(indices), micro):
                    ids = indices[sub:sub + micro]
                    xx = torch.as_tensor(x[ids], device="cuda")
                    yy = torch.as_tensor(y[ids], device="cuda", dtype=torch.long)
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(xx)
                        loss = F.cross_entropy(logits.flatten(0, 1), yy.flatten(), ignore_index=-1,
                                               reduction="sum") / n
                    scaler.scale(loss).backward()
                    total += loss.detach() * n
                scaler.step(optim)
                scaler.update()
                seen += n
            loss = float(total / seen)
            train_seconds = time.monotonic() - started
            started = time.monotonic()
            score = validate(model, development, micro)
            assert np.isfinite(loss) and np.isfinite(score)
            row = dict(epoch=epoch + 1, train_loss=loss, train_seconds=train_seconds,
                       validation_macro_f1=score, validation_seconds=time.monotonic() - started,
                       labels=seen, sequences=len(batches),
                       peak_gpu_mib=round(torch.cuda.max_memory_reserved() / 1024**2, 1))
            history.append(row)
            if score > best_score:
                best_score = score
                checkpoint(best, dict(model=model.state_dict(), epoch=epoch + 1, score=score))
            checkpoint(latest, dict(model=model.state_dict(), optimizer=optim.state_dict(),
                       scaler=scaler.state_dict(), rng=rng.get_state(), cuda_rng=torch.cuda.get_rng_state(),
                       history=history, best_score=best_score, config=digest(HERE / "config.json")))
            write(directory / f"seed_{seed}.json", history)
            print("seed", seed, json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=CFG["seeds"])
    args = parser.parse_args()
    assert set(args.seeds) <= set(CFG["seeds"])
    if args.action == "prepare":
        prepare(args.smoke)
    else:
        train(args.smoke, args.seeds)
