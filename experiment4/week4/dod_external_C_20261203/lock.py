"""Freeze inputs after channel checks and before the first external label read."""
import hashlib
import json
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ["EEG_PROJECT"])
STRONG = Path(os.environ["EEG_RUN"])
WORK = Path(sys.argv[1])


def digest(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    expected = {"dodo": 55, "dodh": 25}
    assets = PROJECT / "output/whole_night_anchor_c_20261201/assets"
    dlock = STRONG / "d_lock"
    features = PROJECT / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
    files = [HERE/name for name in ("prepare.py","run.py","report.py","lock.py","README.md")]
    files += [HERE.parent/"strong_layout_C_20261203/score.py",
              HERE.parent/"strong_kmeans_C_20261202/inputs.json",
              HERE.parent/"full_source_C_20261202/common.py"]
    files += [Path(x) for x in sys.argv[2:]]
    receipt = json.loads((HERE.parent/"strong_kmeans_C_20261202/inputs.json").read_text())
    files += [STRONG/f"seed_{n}.pt" for n in range(5)]
    files += [assets/f"base_models/base/roster_{n:02}.pt" for n in (1,5,9,13,17,21,26,30)]
    files += [assets/"replay_index.csv.gz", dlock/"04_calibrate.py", dlock/"05_validity.py",
              dlock/"11_kmeans3_perclass.py", features/"index.csv",
              features/"eeg_std.npy", features/"eog_std.npy"]
    for cohort, n in expected.items():
        metadata = WORK/f"blind_metadata_{cohort}.json"
        rows = json.loads(metadata.read_text())
        assert len(rows)==n and all(row["cohort"]==cohort for row in rows)
        assert len(list(WORK.glob(f"{cohort}_*.npz")))==n
        files += [metadata, WORK/"input"/f"{cohort}.verified"]
        files += [WORK/f"{cohort}_{row['record']}.npz" for row in rows]
        files += [WORK/"local_h5"/f"{cohort}_{row['record']}.h5" for row in rows]
    hashes = {str(path.resolve()):digest(path) for path in files}
    for seed,expected_sha in receipt["checkpoints"].items():
        assert hashes[str((STRONG/f"seed_{seed}.pt").resolve())] == expected_sha
    for path in files:
        if path.is_relative_to(PROJECT) and str(path.relative_to(PROJECT)) in receipt:
            assert hashes[str(path.resolve())] == receipt[str(path.relative_to(PROJECT))]
    lock = {"score_authorized": True, "hypnogram_path":"hypnogram", "files":hashes}
    target = WORK/"input_lock.json"
    if target.exists():
        assert json.loads(target.read_text()) == lock, "The locked inputs changed"
        return
    with target.open("x") as handle:
        json.dump(lock, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
