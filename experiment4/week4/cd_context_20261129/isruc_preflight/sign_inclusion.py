"""Check D's signed protocol and independently regenerate the C/D subject split."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np


D_COMMIT = "4be53e676a126b6e0d0f05a6bcf1a15684a7617a"
D_ROOT = "experiment4/week4/cd_context_20261129/round4_isruc"
HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-pdf", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def blob(name):
        return subprocess.check_output(["git", "-C", str(HERE), "show", f"{D_COMMIT}:{D_ROOT}/{name}"])

    d_bytes = blob("round4_inclusion_protocol_D_signoff.json")
    d = json.loads(d_bytes)
    main_plan = d["main_analysis"]
    sensitivity = d["sensitivity_analysis"]
    index = (args.release / "SHA256SUMS.txt").read_bytes()
    assert digest(index) == d["data_release"]["package_index_sha256"]
    release_hashes = {name.removeprefix("./"): sha for sha, name in
                      (line.split(maxsplit=1) for line in index.decode().splitlines())}
    metadata = (args.release / "isruc_I_metadata.csv").read_bytes()
    assert digest(metadata) == release_hashes["isruc_I_metadata.csv"]
    qc = (args.release / "isruc_I_qc_extra.csv").read_bytes()
    assert digest(qc) == release_hashes["isruc_I_qc_extra.csv"]
    small = sorted(int(row["subject_id"]) for row in csv.DictReader(io.StringIO(qc.decode("utf-8-sig")))
                   if row["small_header_range"].strip().lower() in {"true", "1"})
    assert small == sensitivity["small_range_nights"]
    participants = {int(row["subject_id"]) for row in csv.DictReader(io.StringIO(metadata.decode("utf-8-sig")))
                    if row["included"] == "1"}
    assert participants == set(range(1, 101)) - {8} and len(small) == 17
    eligible = sorted(participants - set(small))
    perm = np.random.Generator(np.random.PCG64(2026112901)).permutation(eligible).tolist()
    assert len(perm) == 82
    for name, ids in (("candidate", sorted(perm[:41])), ("evaluation", sorted(perm[41:]))):
        assert ids == main_plan[f"{name}_pool_ids"]
        assert digest(",".join(map(str, ids)).encode()) == main_plan[f"{name}_ids_sha256"]
    assert digest(args.protocol_pdf.read_bytes()) == d["protocol_document"]["sha256"]

    rosters = main_plan["rosters"]
    table = blob(rosters["file"])
    anchor = blob("rosters_provisional/B_excl_small17/anchor_blocks.csv")
    assert digest(table) == rosters["rosters_sha256"]
    assert digest(anchor) == rosters["anchor_blocks_sha256"]
    rows = list(csv.DictReader(io.StringIO(table.decode())))
    assert len(rows) == 26
    assert all(tuple(int(row[f"q_{s}"]) for s in ("early", "middle", "late")) == (4, 4, 2)
               for row in rows)
    assert all(set(map(int, row["persons"].split())) <= set(perm[:41]) for row in rows)
    assert len(list(csv.DictReader(io.StringIO(anchor.decode())))) == 520
    replay = (HERE / "sleep_edf_replay.json").read_bytes()
    replay_results = json.loads(replay)
    assert replay_results["passed"] and len(replay_results["samples"]) == 3
    assert all(sample["bitwise_equal"] for sample in replay_results["samples"])

    out = dict(signoff="C", status="joint_inclusion_and_evaluation_protocol_approved",
               stage=d["stage"], c_signed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
               d_signed_at=d["d_signed_at"], d_commit=D_COMMIT, d_signoff_sha256=digest(d_bytes),
               protocol_document=d["protocol_document"], data_release=d["data_release"],
               main_analysis=main_plan, sensitivity_analysis=sensitivity,
               verification=dict(split_independently_reproduced=True, numpy=np.__version__,
                                 signed_roster_and_anchor_files_verified=True,
                                 sleep_edf_replay_sha256=digest(replay)),
               results_viewed="none; no ISRUC features or scores computed by C",
               later_signoffs=d["later_signoffs"])
    args.out.write_bytes((json.dumps(out, indent=2) + "\n").encode())
    print(f"C signed at {out['c_signed_at']}, SHA-256 {digest(args.out.read_bytes())}")


if __name__ == "__main__":
    main()
