"""Evaluate each roster/night pair in the locked four-cell experiment."""
import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numba import njit

PILOT = Path(__file__).resolve().parent.parent / "selfcal_pilot_D_20261201" / "scripts"
spec = importlib.util.spec_from_file_location("pilot_validity", PILOT / "05_validity.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")


def transition(anchors, base):
    label = {tuple(key): value for key, value in zip(base["anchor_keys"], base["anchor_y"])}
    count = np.ones((5, 5), dtype=np.int64)
    actual = set()
    for block in anchors.itertuples():
        keys = [(block.record_id, i) for i in range(block.first_epoch, block.first_epoch + 60)]
        actual.update(keys)
        for first, second in zip(keys[:-1], keys[1:]):
            if first in label and second in label:
                count[label[first], label[second]] += 1
    if len(anchors) != 20 or not label.keys() <= actual:
        raise ValueError("Source anchors disagree with start model")
    return np.log(count / count.sum(axis=1, keepdims=True)), count


@njit
def viterbi(emissions, log_transition):
    fits, length, stages = emissions.shape
    decoded = np.empty((fits, length), np.int8)
    back = np.empty((length, stages), np.int8)
    old = np.empty(stages)
    new = np.empty(stages)
    for fit in range(fits):
        for stage in range(stages):
            old[stage] = emissions[fit, 0, stage]
        for time in range(1, length):
            for stage in range(stages):
                best = -np.inf
                prev = 0
                for state in range(stages):
                    candidate = old[state] + log_transition[state, stage]
                    if candidate > best:
                        best = candidate
                        prev = state
                back[time, stage] = prev
                new[stage] = best + emissions[fit, time, stage]
            old, new = new, old
        state = np.argmax(old)
        for time in range(length - 1, -1, -1):
            decoded[fit, time] = state
            if time > 0:
                state = back[time, state]
    return decoded


@njit
def class_f1(pred, truth, masks):
    output = np.zeros((len(masks), 5))
    for j in range(len(masks)):
        total = np.zeros(5, np.int64)
        correct = np.zeros(5, np.int64)
        for t in range(len(truth)):
            if masks[j, t] and truth[t] >= 0:
                label = truth[t]
                p = pred[j, t]
                total[label] += 1
                total[p] += 1
                if label == p:
                    correct[p] += 1
        for s in range(5):
            if total[s]:
                output[j, s] = 200 * correct[s] / total[s]
    return output


def augment(state):
    return torch.cat([state, torch.ones(len(state), 1)], dim=1)


def decode(hidden, weights, log_transition):
    logits = torch.einsum("nd,bkd->bnk", hidden, weights)
    posterior = torch.log_softmax(logits, dim=-1).clamp_min(np.log(1e-12)).numpy()
    return logits.argmax(dim=-1).numpy().astype(np.int8), viterbi(posterior, log_transition)


def evaluate_record(record, data, model, mean, std, w0, log_transition, fit, raw_cover=None):
    labels = data["labels"]
    lo, hi = data["window"]
    centers = np.arange(lo, hi)
    truth = labels[centers].astype(np.int64)
    if (truth < 0).any():
        raise ValueError(f"{record}: cohort audit expected a fully scored lights window")
    starts = np.arange(lo, hi - pilot.BLOCK + 1, pilot.STEP)
    own = (centers < starts[:, None]) | (centers >= starts[:, None] + pilot.BLOCK)
    far = (centers < starts[:, None] - 60) | (centers >= starts[:, None] + pilot.BLOCK + 60)
    indices = starts[:, None] - lo + np.arange(pilot.BLOCK)
    results = []
    for offset, variant in ((0, "raw"), (2, "scaled")):
        features = data[variant]
        hidden = augment(pilot.hidden(model, mean, std, features[pilot.k1(len(labels))[centers]]))
        z = pilot.l2((features[centers] - mean) / std)
        similarity = z @ z.T
        score = [(similarity[:, block].max(axis=1)[mask]).mean() for block, mask in zip(indices, own)]
        cover = int(np.argmax(score))
        if offset == 0:
            raw_cover = cover
        weights = fit(hidden[indices], torch.from_numpy(truth[indices]))
        predictions = decode(hidden, torch.cat([w0[None], weights]), log_transition)
        for hmm, pred in enumerate(predictions):
            base, pred = pred[:1], pred[1:]
            f_zero = class_f1(base, truth, np.ones((1, len(truth)), bool))[0]
            f_own = class_f1(pred, truth, own)
            joint = far & far[cover]
            valid = joint.any(axis=1)
            if not valid.all():
                raise ValueError(f"{record}: unexpected empty joined scoring mask")
            paired = class_f1(np.broadcast_to(pred[cover], pred.shape), truth, joint) - class_f1(pred, truth, joint)
            row = dict(record=record, cell=f"C{offset + hmm}", n_blocks=len(starts),
                       n_epochs=len(centers), cover_start=int(starts[cover]),
                       fixed_cover_start=int(starts[raw_cover]), delta30=float(paired.mean()),
                       mask_median=float(np.median(joint.sum(axis=1))))
            scores = {"zero": f_zero, "random": f_own.mean(axis=0),
                      "cover": f_own[cover], "fixed_cover": f_own[raw_cover]}
            for arm, f1 in scores.items():
                row[arm] = f1.mean()
                row.update({f"{arm}_{stage}": value for stage, value in zip(CLASS_NAMES, f1)})
            results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    for key in ("feats", "base", "engine", "anchors", "replay", "w6", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--records")
    parser.add_argument("--rosters")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    calibrate, _ = pilot.load_engine(str(args.engine))
    index = pd.read_csv(args.w6 / "index.csv", usecols=["record_id", "epoch_index"])
    pos = {(r, e): i for i, (r, e) in enumerate(zip(index.record_id, index.epoch_index))}
    source = [np.load(args.w6 / f"{mod}_std.npy", mmap_mode="r") for mod in ("eeg", "eog")]
    replay = pd.read_csv(args.replay)
    anchors = pd.read_csv(args.anchors)
    records = args.records.split(",") if args.records else sorted((PILOT / "dev50_records.txt").read_text().split())
    rosters = [int(x) for x in args.rosters.split(",")] if args.rosters else ROSTERS
    for roster in rosters:
        base = torch.load(args.base / f"roster_{roster:02}.pt", weights_only=False, map_location="cpu")
        model = pilot.ContextHead(384)
        model.load_state_dict(base["state_dict"])
        model.eval()
        log_transition, counts = transition(anchors[anchors.roster == roster], base)
        pd.DataFrame(counts, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(args.out / f"transition_{roster:02}.csv")
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        w0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], dim=1)
        rp = replay[(replay.roster == roster) & (replay.step < 200)].sort_values(["step", "slot"])
        rows = np.array([[pos.get((r, k), pos[(r, e)]) for k in (e - 1, e, e + 1)]
                         for r, e in zip(rp.record_id, rp.epoch_index)])
        rep_x = np.concatenate([array[rows] for array in source], axis=-1).astype(np.float32)
        rep_h = augment(pilot.hidden(model, mean, std, rep_x)).view(200, -1, 129).to(args.device)
        rep_y = torch.as_tensor(rp.stage.to_numpy(), dtype=torch.long).view(200, -1).to(args.device)
        initial = w0.to(args.device)

        def fit(h, y):
            h, y = h.to(args.device), y.to(args.device)
            return calibrate(initial, h, y, torch.ones_like(y, dtype=torch.bool), rep_h, rep_y,
                             3e-3, 1.0, 0.1, 0.1, [200])[200].cpu()

        for record in records:
            dest = args.out / f"r{roster:02}_{record}.csv"
            if dest.exists():
                continue
            with np.load(args.feats / f"{record}.npz", allow_pickle=False) as data:
                result = evaluate_record(record, data, model, mean, std, w0, log_transition, fit)
            temp = dest.with_suffix(".partial")
            pd.DataFrame(result).assign(roster=roster).to_csv(temp, index=False)
            os.replace(temp, dest)
            print(f"roster {roster:02} {record} evaluated", flush=True)


if __name__ == "__main__":
    main()
