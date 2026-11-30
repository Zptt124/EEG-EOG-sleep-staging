"""Trace a fixed physical epoch from original ISRUC I to archived model input."""

import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from zipfile import ZipFile

import mne
import numpy as np
from scipy.signal import resample_poly

from archive_audit import ISRUC, OLD, OUT, RELEASE, rows, write
from cohort import RAW, SOURCE, digest


def main():
    receipt = json.loads((OLD / "evaluation_receipt.json").read_bytes())
    source_manifest = {entry["path"]: entry for entry in json.loads((RAW / "nemar_manifest.json").read_bytes())}
    qc = {row["subject"]: row for row in rows(OUT / "archived_input_audit.csv")}
    features = {row["subject_id"]: row for row in rows(ISRUC / "features/feature_manifest.csv")}
    import torch
    sys.path.insert(0, str(SOURCE))
    from extract_09 import extract, load_extractor
    root = OUT.parents[1]
    original, model = load_extractor(SimpleNamespace(archive=root / "tmp/github-archived-extractor-76779eac",
                                     vendor=root / "experiment3/vendor/EEGDM",
                                     checkpoint=OUT.parent / "budget_external_ying/ckpt_step30000.pt"))
    result = []
    for role in ("small_range_evaluation", "main_evaluation"):
        subjects = sorted(int(p) for p, group in zip(receipt["participants"], receipt["roles"]) if group == role)
        for subject in (subjects[0], subjects[len(subjects)//2], subjects[-1]):
            person = str(subject)
            source = features[person]
            native = RAW / f"I{subject:03d}.edf"
            expected = source_manifest[f"sub-I{subject:03d}/eeg/sub-I{subject:03d}_task-sleep_eeg.edf"]
            assert digest(native) == expected["checksum"]
            original_native = native.with_suffix(".official.edf")
            if subject == 1:
                native = original_native
            native_hash = digest(native)
            raw = mne.io.read_raw_edf(native, verbose=False)
            actual = {name.replace(" ", ""): name for name in raw.ch_names}
            if "F4-A1" in actual:
                channels = tuple(actual[name] for name in ("F4-A1", "LOC-A2", "ROC-A1"))
            elif "F4-M1" in actual:
                channels = tuple(actual[name] for name in ("F4-M1", "E1-M2", "E2-M1"))
            else:
                channels = tuple(actual[name] for name in ("F4", "A1", "LOC", "A2", "ROC"))
            assert raw.info["sfreq"] == 200 and all(raw._orig_units[name] == "µV" for name in channels)
            indices = [raw.ch_names.index(name) for name in channels]
            with native.open("rb") as handle:
                fixed = handle.read(256)
                n_signals = int(fixed[252:256])
                header = handle.read(256 * n_signals)
            offsets = np.cumsum([16, 80, 8, 8, 8, 8])
            pmin, pmax, dmin, dmax = (
                np.array([float(header[start*n_signals+8*j:start*n_signals+8*(j+1)])
                          for j in indices])
                for start in (offsets[2], offsets[3], offsets[4], offsets[5])
            )
            gain = (pmax - pmin) / (dmax - dmin)
            offset = pmin - gain * dmin
            with ZipFile(RELEASE / source["source_archive"]) as archive:
                member, = [entry for entry in archive.namelist()
                           if entry.removeprefix("./") == f"npz/{source['record_id']}.npz"]
                with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as item:
                    archived, label = item["signal"], item["labels"]
            n = raw.n_times // 6000
            assert n == len(archived)
            epoch = (int(source["lights_off_epoch"]) + int(source["lights_on_epoch"]) - 1) // 2
            sample = raw.get_data(picks=list(channels)) * 1e6
            if len(channels) == 3:
                pair = np.stack((sample[0], sample[1] - sample[2]))
            else:
                f4, a1, loc, a2, roc = sample
                pair = np.stack((f4-a1, (loc-a2)-(roc-a1)))
            planar = resample_poly(pair, 1, 2, axis=-1)
            reproduced = planar[:, epoch*3000:(epoch+1)*3000].astype(np.float32)
            ref = archived[epoch]
            differences = reproduced - ref
            relative_rmse = np.sqrt((differences**2).mean(axis=1)) / ref.std(axis=1)
            correlation = [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(reproduced, ref)]
            batch_start = epoch//32*32
            with torch.inference_mode():
                predicted_features = extract(original, model, archived[batch_start:batch_start+32])[epoch-batch_start]
            ref_features = np.load(ISRUC / "features/night_features" / f"{source['record_id']}.npy")[epoch]
            feature_diff = np.abs(predicted_features-ref_features)
            np.testing.assert_allclose(predicted_features, ref_features, atol=1e-5, rtol=1e-4)
            labels = np.loadtxt(RAW / f"I{subject:03d}.txt", dtype=int)
            mapped = np.array([{0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: -1}[item] for item in labels])
            named_stage = ("W", "N1", "N2", "N3", "R")[int(label[epoch])] if label[epoch] >= 0 else "U"
            scorer_stage_match = mapped[epoch] == label[epoch]
            result.append(dict(subject=person, cohort=role, epoch_zero_based=epoch, start_second=epoch*30,
                               channels="|".join(channels), unit="uV", native_hz=200, input_hz=100,
                               header_phys_min_uv="|".join(map(str, pmin)), header_phys_max_uv="|".join(map(str, pmax)),
                               gain_uv_per_code="|".join(map(str, gain)), offset_uv="|".join(map(str, offset)),
                               label_archive=named_stage, raw_event_match=scorer_stage_match,
                               raw_label_epoch_count=len(labels), all_epochs_label_match=np.array_equal(mapped, label),
                               source_file=native.name, source_sha256=native_hash,
                               eeg_raw_std_uv=float(reproduced[0].std()), eeg_input_std_uv=float(ref[0].std()),
                               eog_raw_std_uv=float(reproduced[1].std()), eog_input_std_uv=float(ref[1].std()),
                               eeg_correlation=correlation[0], eog_correlation=correlation[1],
                               eeg_relative_rmse=float(relative_rmse[0]), eog_relative_rmse=float(relative_rmse[1]),
                               feature_max_abs_error=float(feature_diff.max())))
            assert qc[person]["n_epochs"] == str(n)
            print(result[-1], flush=True)
    write("raw_replay.csv", result)


if __name__ == "__main__":
    main()
