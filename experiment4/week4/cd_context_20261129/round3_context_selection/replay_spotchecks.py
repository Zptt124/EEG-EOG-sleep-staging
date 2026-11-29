"""Rerun the two predeclared K1 units against the other machine's aligned predictions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from prepare_c_input import require
from verify_c_replay import sha, write_json


def rerun(arm, input_path, reference_path, lock_path, c_src, output, device_name="cuda"):
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    who = {"ctxcoverage": "D", "ctxkcenter": "C"}[arm]
    require(sha(input_path) == lock["sha256"]["cache_" + who], "K1 input differs from signed cache")
    require(sha(c_src / "train_bigru.py") == lock["sha256"]["train_bigru.py"], "Trainer differs from signed code")
    sys.path.insert(0, str(c_src))
    from train_bigru import HEAD_SOURCE, configure, fit, infer, validate

    require(sha(HEAD_SOURCE / "13_context_head.py") == lock["sha256"]["13_context_head.py"],
            "Context head differs from signed code")
    require(lock["spot_check_units"][arm] == ["01_01", "30_10"], "Unexpected spot-check keys")
    with np.load(input_path, allow_pickle=False) as z:
        data = {name: z[name] for name in z.files}
    require(validate(data) == 1, "Input is not a K1 cache")
    with np.load(reference_path, allow_pickle=False) as z:
        for field in ("sample_id", "truth", "subject_index"):
            require(np.array_equal(z[field], data[field]), f"Reference differs on {field}")
        pred, rosters = z["pred"], z["rosters"].tolist()
    require(pred.shape == (26, 10, 41498) and np.isin(pred, range(5)).all(), "Invalid reference predictions")

    def f1(labels):
        conf = np.bincount(data["truth"] * 5 + labels, minlength=25).reshape(5, 5)
        denom = conf.sum(0) + conf.sum(1)
        return np.divide(200.0 * np.diag(conf), denom, where=denom > 0, out=np.zeros(5)).mean()

    device = configure(device_name)
    checks, replay = {}, []
    for roster, draw in ((1, 1), (30, 10)):
        [i] = np.flatnonzero((data["roster"] == roster) & (data["draw"] == draw) & (data["strategy"] == arm))
        mask = data["unit_mask"][i]
        supervised = mask[mask >= 0]
        model, mean, std = fit(data["x"][data["train_windows"][supervised]], data["train_y"][supervised], 0, False, device)
        observed, _ = infer(model, mean, std, data["x"], data["eval_windows"], device)
        reference = pred[rosters.index(roster), draw - 1]
        mismatches = int(np.count_nonzero(observed != reference))
        agreement = 1 - mismatches / len(reference)
        checks[f"{roster:02d}_{draw:02d}"] = dict(agreement=agreement, mismatches=mismatches,
            centers=len(reference), macro_f1_delta_pp=float(f1(observed) - f1(reference)), passes=agreement >= 0.999)
        replay.append(observed)

    np.savez_compressed(output.with_name(output.stem + "_predictions.npz"), sample_id=data["sample_id"],
                        roster=[1, 30], draw=[1, 10], pred=replay)
    receipt = dict(arm=arm, units=checks, input_sha256=sha(input_path), reference_sha256=sha(reference_path),
                   lock_sha256=sha(lock_path), all_pass=all(row["passes"] for row in checks.values()))
    write_json(output, receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("ctxcoverage", "ctxkcenter"), required=True)
    for name in ("input", "reference", "lock", "c-src", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = parser.parse_args()
    rerun(a.arm, a.input, a.reference, a.lock, a.c_src, a.output, a.device)


if __name__ == "__main__":
    main()
