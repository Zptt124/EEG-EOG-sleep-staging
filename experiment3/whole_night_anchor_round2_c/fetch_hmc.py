"""Verify and download the independent HMC signal files, without annotations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import subprocess

from run_formal import FORMAL, OUT, sha

SOURCE = "https://physionet.org/files/hmc-sleep-staging/1.1/recordings/"
HANDOFF_HOME = OUT / "d/experiment4/week4/anchor_r2_D_20261201/hmc_cohort"
SIGNAL = FORMAL / "hmc_signal"
FEATURE = FORMAL / "hmc_features"


def cohort():
    manifest = HANDOFF_HOME / "handoff_to_C/hmc_independent_cohort_v01.csv"
    with manifest.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def hashes():
    return dict((name, digest) for digest, name in
                (line.split() for line in (HANDOFF_HOME / "results/remaining_SHA256SUMS_full.txt").read_text().splitlines()))


def download(name, dest, digest):
    path = dest / name
    if path.exists():
        if sha(path) == digest:
            return path
        raise ValueError(f"Checksum failed for existing {path}")
    temp = path.with_suffix(".part")
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "5",
                    "--retry-all-errors", "--retry-delay", "2", "--connect-timeout", "20",
                    "--output", str(temp), SOURCE + name], check=True)
    if sha(temp) != digest:
        raise ValueError(f"Checksum failed for {temp}")
    temp.replace(path)
    return path


def main():
    SIGNAL.mkdir(exist_ok=True)
    files = hashes()
    records = [row["record_id"] + ".edf" for row in cohort()]
    assert len(records) == len(set(records)) == 101
    import concurrent.futures
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(download, name, SIGNAL, files[name]): name for name in records}
        for i, future in enumerate(concurrent.futures.as_completed(jobs), 1):
            path = future.result()
            print(f"{i}/101 {path.name} {path.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()

