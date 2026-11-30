"""Recompute old-cohort errors from frozen model counts and audit archived inputs."""

from contextlib import ExitStack
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / "isruc_sleep_edf_external_20261129"
ISRUC = OUT.parent / "isruc_c_20261129"
RELEASE = ISRUC / "b_release"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, records):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def confusion(cube, truth, subjects, arms, stage, cohort, arm_names):
    table = []
    names = ("W", "N1", "N2", "N3", "REM")
    for arm in arm_names:
        matrix = cube[:, :, arms.index(arm), :, stage, :]
        for subject, model_counts, true_count in zip(subjects, np.moveaxis(matrix, 2, 0), truth):
            mean_counts = model_counts.mean(axis=(0, 1))
            table.append(dict(cohort=cohort, subject=subject, arm=arm, true_epochs=int(true_count),
                              **{label: 100 * count / true_count if true_count else ""
                                 for label, count in zip(names, mean_counts)}))
        total = truth.sum()
        mean_counts = matrix.sum(axis=2).mean(axis=(0, 1))
        table.append(dict(cohort=cohort, subject="ALL", arm=arm, true_epochs=int(total),
                          **{label: 100 * count / total for label, count in zip(names, mean_counts)}))
    return table


def main():
    with np.load(OLD / "participant_counts.npz", allow_pickle=False) as counts:
        cube, people, primary, true, arms = (counts[key] for key in
                                              ("counts", "subjects", "primary", "truth_counts", "arms"))
    assert cube.shape == (26, 3, 4, 58, 5, 5)
    assert primary.sum() == 41 and true[~primary, 3].sum() == 2919
    assert np.all(cube.sum(axis=-1) == true)
    table = []
    for mask, cohort in ((~primary, "small_range"), (primary, "main")):
        table.extend(confusion(cube[:, :, :, mask], true[mask, 3], people[mask],
                               list(arms), 3, cohort, ("8V", "10k")))
    write("n3_confusion.csv", table)
    rem = confusion(cube[:, :, :, primary], true[primary, 4], people[primary],
                    list(arms), 4, "main", ("5V", "10k"))
    write("rem_confusion_exploratory.csv", rem)
    detail = {row["subject_id"]: row for row in rows(RELEASE / "isruc_I_qc_extra.csv")}
    meta = {row["subject_id"]: row for row in rows(RELEASE / "isruc_I_metadata.csv")}
    features = {row["subject_id"]: row for row in rows(ISRUC / "features/feature_manifest.csv")}
    table = []
    with ExitStack() as stack:
        archives = {}
        for subject, main_pool in zip(people, primary):
            row, qc, manifest = meta[subject], detail[subject], features[subject]
            record, archive_path = manifest["record_id"], manifest["source_archive"]
            if archive_path not in archives:
                archives[archive_path] = stack.enter_context(ZipFile(RELEASE / archive_path))
            archive = archives[archive_path]
            member, = [name for name in archive.namelist()
                       if name.removeprefix("./") == f"npz/{record}.npz"]
            with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as data:
                signal, epoch = data["signal"], data["epoch_index"]
                n = int(row["n_epochs"])
                assert signal.shape == (n, 2, 3000) and np.array_equal(epoch, np.arange(n))
                assert signal.dtype == np.float32 and np.isfinite(signal).all()
            feature_path = ISRUC / "features/night_features" / f"{record}.npy"
            feature = np.load(feature_path, allow_pickle=False)
            assert feature.shape == (n, 384) and np.isfinite(feature).all()
            std_eeg, std_eog = np.median(signal.std(axis=-1), axis=0)
            table.append(dict(subject=subject, cohort="main" if main_pool else "small_range",
                              **{key: row[key] for key in ("eeg_channel", "eog_channels", "n_flat_eeg",
                                  "n_flat_eog", "n_epochs", "n_label_rows", "lights_off_epoch", "lights_on_epoch")},
                              **{key: qc[key] for key in ("orig_units", "phys_min_uV", "phys_max_uV",
                                  "n_sat_eeg", "n_sat_eog", "eeg_epoch_std_median_uV", "eog_epoch_std_median_uV",
                                  "xlsx1_rows_eq_txt", "xlsx1_epoch_col_ok")},
                              archived_eeg_std_median_uV=float(std_eeg),
                              archived_eog_std_median_uV=float(std_eog)))
    write("archived_input_audit.csv", table)
    print("Old-cohort confusion tables and archived input audit complete", flush=True)


if __name__ == "__main__":
    main()
