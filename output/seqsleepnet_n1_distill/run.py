"""Locked HMC-trained N1 distillation pilot with clean DOD evaluation."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score
from scipy.special import softmax
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "seqsleepnet_teacher_check"))
import run as base


@torch.inference_mode()
def predict(model, x):
    result = []
    for i in range(0, len(x), base.MICRO):
        with torch.autocast("cuda", dtype=torch.float16):
            result.append(model(torch.as_tensor(np.ascontiguousarray(x[i:i + base.MICRO]), device="cuda")).float().cpu().numpy())
    return np.concatenate(result)


def model_at(channels, path):
    model = base.SeqSleepNet(**{**base.CFG["model"], "in_chan": channels}).cuda()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model.eval()


def score(y, logits):
    pred = logits.argmax(1)
    c = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5)
    f = base.metrics(c[None])[0]
    return {"f1": f.tolist(), "n1_support": int(c[1].sum()),
            "n1_precision": float(100 * c[1, 1] / max(1, c[:, 1].sum())),
            "n1_recall": float(100 * c[1, 1] / max(1, c[1].sum())),
            "n1_ap": float(100 * average_precision_score(y == 1, softmax(logits, axis=-1)[:, 1])) if c[1].sum() else None,
            "n1_called_fraction": float(c[:, 1].sum() / len(y)), "confusion": c.tolist()}


def summary(rows, idx):
    subset = [r for r in rows if idx == 0 or r["A"]["n1_support"]]
    v = np.array([[r[a]["f1"][idx] for a in ("A", "B")] for r in subset])
    d = v[:, 1] - v[:, 0]
    rng = np.random.default_rng(base.SEED)
    draws = np.zeros(10000)
    for group in sorted({r["cohort"] for r in subset}):
        x = d[[r["cohort"] == group for r in subset]]
        draws += x[rng.integers(len(x), size=(len(draws), len(x)))].sum(1)
    return {"A": float(v[:, 0].mean()), "B": float(v[:, 1].mean()), "delta": float(d.mean()),
            "ci95": np.quantile(draws / len(d), [.025, .975]).tolist(), "n": len(d)}


def main():
    t = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    teacher_path = base.OUT / "multi_best.pt"
    teacher_receipt = torch.load(teacher_path, map_location="cpu", weights_only=True)
    assert teacher_receipt["epoch"] == 29
    del teacher_receipt
    base.OUT = OUT
    base.write(OUT / "protocol.json", {"split": base.SPLIT, "teacher": str(teacher_path), "teacher_epoch": 29,
        "epochs": base.EPOCHS, "temperature": 2, "hard_weight": .5, "augmentation": False,
        "primary": "DOD clean N1 F1; exclude reference nights without N1", "macro_margin_pp": -1,
        "n1_target_pp": 2, "DOD_O_n1_must_be_nonnegative": True})
    print("START HMC cache load and frozen teacher logits", flush=True)
    train, dev = base.load(base.SPLIT["train"]), base.load(base.SPLIT["development"])
    teacher = model_at(7, teacher_path)
    targets = predict(teacher, train[0])
    assert targets.shape == (*train[1].shape, 5) and np.isfinite(targets).all()
    del teacher
    print(f"Teacher logits cached in RAM; elapsed={time.monotonic()-t:.1f}s", flush=True)
    for tag in ("A", "B"):
        base.fit(train, dev, 2, tag, teacher=targets if tag == "B" else None)
    models = {a: model_at(2, OUT / f"{a}_best.pt") for a in ("A", "B")}
    paths = sorted((base.ROOT / "output/yasa_selection_20261208/inputs/dod").glob("*.npz"))
    assert len(paths) == 80
    rows = []
    for i, path in enumerate(paths, 1):
        with np.load(path) as ref:
            y, valid, offset = ref["y"], ref["valid"], int(ref["offset"])
        with np.load(base.WORK / "dod_inputs" / path.name) as cached:
            x, mask = cached["x"], cached["valid"]
        if len(mask) == len(y):
            np.testing.assert_array_equal(mask, valid)
            truth = y
        else:
            np.testing.assert_array_equal(mask[offset:offset+len(y)], valid)
            truth = np.full(len(mask), -1)
            truth[offset:offset+len(y)] = y
        ix, own = base.window_positions(mask)
        keep = (own >= 0) & (truth[own.clip(0)] >= 0)
        labels = truth[own[keep]]
        row = {"record": path.stem, "cohort": path.stem.split("_")[0]}
        for tag, model in models.items():
            row[tag] = score(labels, predict(model, x[ix])[keep])
        rows.append(row)
        if i % 10 == 0:
            print(f"DOD {i}/80 elapsed={time.monotonic()-t:.1f}s", flush=True)
    base.write(OUT / "participants.json", rows)
    result = {}
    for cohort in ("all", "dodo", "dodh"):
        group = [r for r in rows if cohort == "all" or r["cohort"] == cohort]
        result[cohort] = {label: summary(group, j) for j, label in enumerate(("macro","W","N1","N2","N3","REM"))}
        eligible = [r for r in group if r["A"]["n1_support"]]
        result[cohort]["n1_diagnostics"] = {k: {a: float(np.mean([r[a][k] for r in eligible])) for a in ("A","B")}
                                            for k in ("n1_precision","n1_recall","n1_ap")}
        absent = [r for r in group if not r["A"]["n1_support"]]
        result[cohort]["n1_absent"] = {"n": len(absent), **{a: float(np.mean([r[a]["n1_called_fraction"] for r in absent])) if absent else None for a in ("A","B")}}
    result["seconds"] = time.monotonic() - t
    base.write(OUT / "results.json", result)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
