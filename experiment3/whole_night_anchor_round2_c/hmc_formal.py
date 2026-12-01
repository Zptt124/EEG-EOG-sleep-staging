"""Extract and score the D-qualified independent HMC recordings."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import mne
import numpy as np
from scipy.signal import resample_poly
import torch

from fetch_hmc import FEATURE, SIGNAL, cohort, download, hashes
from run_development import ROOT
from run_formal import ASSETS, FORMAL, SEEDS, engine, json_save, plan, sha, verify_handoff

CHECKPOINT = ROOT / "output/budget_external_ying/ckpt_step30000.pt"
ARCHIVE = ROOT / "tmp/github-archived-extractor-76779eac"
EXTRACTOR = ROOT / "tmp/github-c-sleep-edf-hmc-controls-20261130/experiment4/week4/cd_context_20261129/isruc_preflight"
STAGES = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2,
          "Sleep stage N3": 3, "Sleep stage R": 4}


def signal(path):
    raw = mne.io.read_raw_edf(path, verbose="ERROR")
    names = {name.upper().replace(" ", "").replace("/", "-"): name for name in raw.ch_names}
    choices = [("EEGF4-M1", "F4-M1"), ("EOGE1-M2", "E1-M2"), ("EOGE2-M2", "E2-M2")]
    picks = [next(names[name] for name in opts if name in names) for opts in choices]
    assert raw.info["sfreq"] == 256 and all(raw._orig_units[k] in ("µV", "uV", "μV") for k in picks)
    n = raw.n_times // (256 * 30)
    v = raw.get_data(picks=picks, stop=n * 256 * 30) * 1e6
    pair = np.stack((v[0], v[1] - v[2]))
    converted = resample_poly(pair, 25, 64, axis=-1).reshape(2, n, 3000)
    return np.ascontiguousarray(converted.transpose(1, 0, 2), dtype=np.float32), raw.info["meas_date"]


def features():
    sys.path.insert(0, str(EXTRACTOR))
    from extract_09 import extract, load_extractor
    orig, model = load_extractor(SimpleNamespace(archive=ARCHIVE, vendor=ROOT / "experiment3/vendor/EEGDM",
                                                 checkpoint=CHECKPOINT))
    FEATURE.mkdir(exist_ok=True)
    checksums = hashes()
    for i, row in enumerate(cohort(), 1):
        record = row["record_id"]
        psg = SIGNAL / f"{record}.edf"
        fingerprint = dict(psg=checksums[psg.name], checkpoint=sha(CHECKPOINT),
                           extractor=sha(EXTRACTOR / "extract_09.py"), wrapper=sha(Path(__file__)))
        out = FEATURE / f"{record}.npy"
        receipt = out.with_suffix(".json")
        if receipt.exists():
            seen = json.loads(receipt.read_bytes())
            assert seen["input"] == fingerprint and seen["feature"] == sha(out)
        else:
            assert sha(psg) == fingerprint["psg"]
            arr, start = signal(psg)
            assert 0 <= int(row["start_epoch"]) < int(row["stop_epoch"]) <= len(arr)
            with torch.inference_mode():
                x = extract(orig, model, arr)
            temp = out.with_name(f"{record}.tmp.npy")
            np.save(temp, x, allow_pickle=False)
            temp.replace(out)
            json_save(receipt, dict(input=fingerprint, feature=sha(out), epochs=len(x),
                                    psg_start=start.isoformat() if start else None))
        print(f"{i}/101 {record} features verified", flush=True)


def freeze():
    home, _, _, _ = verify_handoff()
    plans, _ = plan(home)
    manifest = []
    for roster, (_, tasks) in plans.items():
        folder = FORMAL / "weights" / f"{roster:02d}"
        assert (folder / "training_ledger.csv").is_file()
        expected = {f"r{roster:02d}_{task}_{seed}.pt" for task in tasks for seed in SEEDS}
        assert {p.name for p in folder.glob("*.pt")} == expected
        for name in sorted(expected):
            manifest.append(dict(roster=roster, model=f"{roster:02d}/{name}", sha256=sha(folder / name)))
    assert len(manifest) == 11090
    out = FORMAL / "model_freeze.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == manifest
    else:
        json_save(out, manifest)
    return manifest


def predictions(manifest):
    result = FORMAL / "predictions"
    result.mkdir(exist_ok=True)
    records, windows = [], []
    for row in cohort():
        r = row["record_id"]
        p = FEATURE / f"{r}.npy"
        got = json.loads(p.with_suffix(".json").read_bytes())
        assert sha(p) == got["feature"]
        x = np.load(p, allow_pickle=False)
        epoch = np.arange(int(row["start_epoch"]), int(row["stop_epoch"]))
        records.extend((r, int(e)) for e in epoch)
        windows.append(x[np.clip(epoch[:, None] + [-1, 0, 1], 0, len(x) - 1)])
    device = torch.device("cuda")
    windows = torch.as_tensor(np.concatenate(windows), device=device)
    assert len(windows) == 91053
    model = engine.ContextHead(384).to(device).eval()
    if not (result / "centers.csv").exists():
        (result / "centers.csv").write_text("record_id,epoch\n" + "".join(f"{r},{e}\n" for r, e in records))
    for roster in sorted({row["roster"] for row in manifest}):
        out = result / f"roster_{roster:02d}.npz"
        if out.exists():
            continue
        base = torch.load(ASSETS / f"base_models/base/roster_{roster:02d}.pt",
                          map_location="cpu", weights_only=False)
        x = (windows - torch.as_tensor(base["mean"], device=device)) / torch.as_tensor(base["std"], device=device)
        arm_predictions = {}
        for item in (row for row in manifest if row["roster"] == roster):
            p = FORMAL / "weights" / item["model"]
            assert sha(p) == item["sha256"], p
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            with torch.inference_mode():
                arm_predictions[p.stem] = torch.cat(
                    [model(batch).argmax(1).to(torch.uint8).cpu() for batch in x.split(2048)]
                ).numpy()
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arm_predictions)
        tmp.replace(out)
        print(f"Roster {roster:02d}: {len(arm_predictions)} frozen-model predictions verified", flush=True)


def stage_truth():
    assert (FORMAL / "model_freeze.json").is_file()
    truth_dir = FORMAL / "hmc_truth"
    truth_dir.mkdir(exist_ok=True)
    expected = hashes()
    labels = []
    for row in cohort():
        record = row["record_id"]
        name = f"{record}_sleepscoring.edf"
        ann = mne.read_annotations(download(name, truth_dir, expected[name]))
        got = json.loads((FEATURE / f"{record}.json").read_bytes())
        start_edf = got["psg_start"]
        if start_edf and ann.orig_time:
            assert start_edf == ann.orig_time.isoformat()
        y = np.full(got["epochs"], -1, dtype=np.int8)
        for onset, duration, stage in zip(ann.onset, ann.duration, ann.description):
            if stage not in STAGES:
                continue
            first, count = round(onset / 30), round(duration / 30)
            assert abs(onset - first * 30) < .02 and abs(duration - count * 30) < .02
            assert 0 <= first < first + count <= len(y) and (y[first:first + count] == -1).all()
            y[first:first + count] = STAGES[stage]
        lo, hi = int(row["start_epoch"]), int(row["stop_epoch"])
        assert (y[lo:hi] >= 0).all()
        labels.append(y[lo:hi])
    return np.concatenate(labels)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("phase", choices=["features", "freeze", "predict"])
    args = arg.parse_args()
    torch.set_num_threads(4)
    if args.phase == "features":
        features()
    elif args.phase == "freeze":
        freeze()
    else:
        predictions(freeze())


if __name__ == "__main__":
    main()

