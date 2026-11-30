"""Lock and evaluate ISRUC III with the archived 8V and 10k models."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import mne
import numpy as np
from scipy.signal import resample_poly

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = OUT.parent / "isruc_sleep_edf_external_20261129"
RAW = OUT / "raw"
STAGES = ("W", "N1", "N2", "N3", "REM")
SOURCE = ROOT / "tmp/github-c-isruc-20261129/experiment4/week4/cd_context_20261129/isruc_preflight"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
LABELS = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4, "U": -1, "?": -1}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def scorer_rows(path):
    with ZipFile(path) as archive:
        strings = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        values = ["".join(node.itertext()) for node in strings.findall("s:si", NS)]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall("s:sheetData/s:row", NS):
        cells = {}
        for cell in row.findall("s:c", NS):
            column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
            value = cell.findtext("s:v", namespaces=NS)
            if value is not None and column in ("A", "B", "D", "I"):
                cells[column] = values[int(value)] if cell.get("t") == "s" else value
        if cells.get("A", "").isdigit():
            rows.append(cells)
    return rows


def edf_layout(path):
    raw = mne.io.read_raw_edf(path, verbose=False)
    for alternative in (("F4-A1", "LOC-A2", "ROC-A1"), ("F4-M1", "E1-M2", "E2-M1")):
        if set(alternative).issubset(raw.ch_names):
            channels = alternative
            break
    else:
        raise ValueError(f"Missing compatible montage in {raw.ch_names}")
    edf = raw._raw_extras[0]
    indices = [raw.ch_names.index(channel) for channel in channels]
    if raw.info["sfreq"] != 200 or not np.all(edf["n_samps"][indices] == 200 * edf["record_length"][0]):
        raise ValueError("Selected channels are not native 200 Hz")
    if any(raw._orig_units[channel] != "µV" for channel in channels):
        raise ValueError("Selected channels do not declare microvolts")
    return raw, channels, indices


def signals(path):
    raw, channels, _ = edf_layout(path)
    data = raw.get_data(picks=list(channels)) * 1e6
    data = resample_poly(np.stack((data[0], data[1] - data[2])), 1, 2, axis=-1)
    count = raw.n_times // 6000
    return data[:, :count * 3000].reshape(2, count, 3000).transpose(1, 0, 2).astype(np.float32)


def register():
    eligibility_audit = json.loads((OUT / "cohort_eligibility.json").read_bytes())
    manifest = {row["path"]: row for row in json.loads((RAW / "nemar_manifest.json").read_bytes())}
    records = []
    for person in range(1, 11):
        sid = f"III{person:03d}"
        edf = RAW / f"{sid}.edf"
        txt = RAW / f"{sid}.txt"
        xlsx = RAW / f"{sid}.xlsx"
        assert all(path.is_file() and path.stat().st_size for path in (edf, txt, xlsx)), sid
        hashes = {path.suffix[1:]: digest(path) for path in (edf, txt, xlsx)}
        source = manifest[f"sub-{sid}/eeg/sub-{sid}_task-sleep_eeg.edf"]
        assert source["size"] == edf.stat().st_size and hashes["edf"] == source["checksum"], sid
        record = dict(subject=sid, hashes=hashes)
        try:
            raw, channels, indices = edf_layout(edf)
            n = int(raw.n_times // 6000)
            sheet = scorer_rows(xlsx)
            stages = np.loadtxt(txt, dtype=int, ndmin=1)
            lights = {key: [int(row["A"]) - 1 for row in sheet if re.search(pattern, row.get("D", ""), re.I)]
                      for key, pattern in (("off", r"\bL(?:IGHTS)?\s*(?:OUT|OFF)\b"),
                                           ("on", r"\bL(?:IGHTS)?\s*ON\b"))}
            if any(len(items) != 1 for items in lights.values()):
                lights = {key: [int(row["A"]) - 1 for row in sheet
                                if re.search(pattern, " ".join((row.get("D", ""), row.get("I", ""))), re.I)]
                          for key, pattern in (("off", r"\bL(?:IGHTS)?\s*(?:OUT|OFF)\b"),
                                               ("on", r"\bL(?:IGHTS)?\s*ON\b"))}
            record.update(epochs=n, label_epochs=len(stages), channels=channels, lights_markers=lights,
                          header_physical_max_uv=raw._raw_extras[0]["physical_max"][indices].tolist())
            if len(stages) != n or [int(row["A"]) for row in sheet] != list(range(1, n + 1)):
                raise ValueError("EDF, scorer 1 TXT and XLSX epoch counts or indices disagree")
            mapped = np.array([{0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: -1}[stage] for stage in stages])
            if not np.array_equal(mapped, [LABELS.get(row.get("B", "").strip().upper(), -2) for row in sheet]):
                raise ValueError("Scorer 1 TXT and XLSX stage labels disagree")
            if any(len(items) != 1 for items in lights.values()):
                raise ValueError("Missing or ambiguous scorer 1 lights markers")
            start, stop = lights["off"][0], lights["on"][0]
            if not 0 <= start < stop <= n or not (mapped[start:stop] >= 0).any():
                raise ValueError("Unusable scorer 1 lights window")
            record.update(included=True, start=start, stop=stop, reason="")
        except (KeyError, ValueError) as exc:
            record.update(included=False, reason=str(exc))
        records.append(record)
        print({key: val for key, val in record.items() if key != "hashes"}, flush=True)
    frozen = json.loads((OLD / "frozen_weights.json").read_bytes())
    units = {tag: item["sha256"] for tag, item in frozen["weights"].items()
             if "_coverage_b08_" in tag or "_kcenter_b10_" in tag}
    assert len(units) == 156
    for name, sha in units.items():
        assert digest(OLD / "weights" / f"{name}.pt") == sha
    plan = dict(eligibility=eligibility_audit, records=records, weights=units,
                source_weights_receipt=digest(OLD / "frozen_weights.json"),
                archive_config=digest(OLD / "config.json"), source_digests={
                    name: digest(path) for name, path in
                    {"this_script": Path(__file__), "bootstrap": OLD / "score_external.py",
                     "extractor": SOURCE / "extract_09.py"}.items()},
                scoring_window="scorer 1 lights-off inclusive, lights-on exclusive, valid stage centers",
                class_order=STAGES, labels="official expert 1 TXT cross-checked against original XLSX",
                preprocessing="native µV; 200→100 Hz resample_poly across continuous recording; EEG then EOG difference",
                context="same-night physical ±1, clip only at physical night boundaries",
                score="pool participant counts per model, 3 equal repeats, 26 equal rosters",
                bootstrap=dict(seed=20261129, generator="PCG64", draws=10000,
                               shared=["participants", "rosters"], independent="within-arm repeats",
                               interval=[2.5, 97.5], threshold_pp=-1.0))
    path = OUT / "cohort_lock.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(path, plan)


def evaluate(archive_dir, vendor, checkpoint):
    import os
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    import torch
    sys.path.insert(0, str(OLD))
    import score_external
    from train_external import key_name, trainer
    from run import npz_out
    sys.path.insert(0, str(SOURCE))
    from extract_09 import extract, load_extractor
    sys.path.insert(0, str(SOURCE / "formal"))
    from fit_isruc_k1 import center_windows

    lock = OUT / "cohort_lock.json"
    config = json.loads(lock.read_bytes())
    assert config["source_digests"]["this_script"] == digest(Path(__file__))
    records = [row for row in config["records"] if row["included"]]
    if not records:
        raise ValueError("No subjects meet the prespecified input requirements")
    original, model = load_extractor(SimpleNamespace(archive=archive_dir, vendor=vendor, checkpoint=checkpoint))
    xs, ws, ys, people, details = [], [], [], [], []
    offset = 0
    for i, record in enumerate(records):
        started = perf_counter()
        sid = record["subject"]
        for ext, expected in record["hashes"].items():
            assert digest(RAW / f"{sid}.{ext}") == expected
        data = signals(RAW / f"{sid}.edf")
        assert data.shape == (record["epochs"], 2, 3000)
        with torch.inference_mode():
            x = extract(original, model, data)
        label = np.loadtxt(RAW / f"{sid}.txt", dtype=np.int32)
        label[label == 6] = -1
        label[label == 5] = 4
        start, stop = record["start"], record["stop"]
        center = np.flatnonzero(label[start:stop] >= 0) + start
        windows = center_windows(center, offset, len(data))
        np.testing.assert_array_equal(windows, np.clip(center[:, None] + [-1, 0, 1], 0, len(data)-1) + offset)
        xs.append(x)
        ws.append(windows)
        ys.append(label[center])
        people.append(np.full(len(center), i, dtype=np.int32))
        details.append(dict(subject=sid, feature_shape=x.shape, scored=len(center),
                            first_center=int(center[0]), last_center=int(center[-1]),
                            first_window=windows[0].tolist(), last_window=windows[-1].tolist(),
                            seconds=perf_counter()-started))
        write_json(OUT / "feature_preflight.json", details)
        print(f"{sid}: features {x.shape}, scoring centers {len(center)}, {details[-1]['seconds']:.1f} s",
              flush=True)
        offset += len(data)
    del model
    x, window, truth, person = map(np.concatenate, (xs, ws, ys, people))
    expected = np.bincount(person*5+truth, minlength=len(records)*5).reshape(-1, 5)
    device = trainer.configure("cuda")
    previous = json.loads((OLD / "config.json").read_bytes())
    units = [key_name((roster, draw, arm, budget))
             for roster in previous["rosters"] for draw in previous["draws"]
             for arm, budget in (("coverage", 8), ("kcenter", 10))]
    assert set(units) == config["weights"].keys()
    matrices = []
    for i, unit in enumerate(units, 1):
        weight = OLD / "weights" / f"{unit}.pt"
        assert digest(weight) == config["weights"][unit]
        state = torch.load(weight, map_location=device, weights_only=True)
        head = trainer.ContextHead(384).to(device)
        head.load_state_dict(state["model"])
        pred, _ = trainer.infer(head.eval(), state["mean"].cpu().numpy(),
                                state["std"].cpu().numpy(), x, window, device)
        matrix = np.bincount(person*25+truth*5+pred, minlength=len(records)*25).reshape(-1, 5, 5)
        np.testing.assert_array_equal(matrix.sum(axis=-1), expected)
        matrices.append(matrix)
        if i == 1 or i % 26 == 0:
            print(f"Scored {i}/{len(units)} frozen models", flush=True)
    cube = np.stack(matrices).reshape(26, 3, 2, len(records), 5, 5)
    subject_ids = [record["subject"] for record in records]
    npz_out(OUT / "cohort_iii_counts.npz", counts=cube, subjects=subject_ids,
            truth_counts=expected, arms=["8V", "10k"], stage_order=STAGES,
            rosters=previous["rosters"], draws=previous["draws"])
    with (OUT / "cohort_iii_truth.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("subject", *STAGES))
        writer.writerows((sid, *values) for sid, values in zip(subject_ids, expected))
    score_external.CONTRASTS = ((0, 1, "8V-10k"),)
    stages, ci = score_external.estimates(cube)
    left, right = stages.mean(axis=1)
    low, high = ci[:, 0, -1]
    summary = dict(analysis=config["eligibility"]["analysis"], participants=len(records),
                   centers=int(expected.sum()), units_per_arm=78, V8_macro_f1_pct=float(left),
                   kcenter10_macro_f1_pct=float(right), delta_pp=float(left-right),
                   ci_low_pp=float(low), ci_high_pp=float(high), width_pp=float(high-low),
                   threshold_met=bool(low > -1.0), scoring_lock_sha256=digest(lock))
    write_json(OUT / "cohort_iii_results.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "evaluate"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.mode == "register":
        register()
    else:
        evaluate(args.archive, args.vendor, args.checkpoint)
