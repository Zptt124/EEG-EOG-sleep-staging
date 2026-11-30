"""Check A/B handoff coverage and exercise B's locked calibration on one evaluator night."""
import csv
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
RUN = ROOT / "output/whole_night_anchor_c_20261201"
A = RUN / "a/experimentA/w4_anchor_20261130"
B = RUN / "b/experiment4/anchor_night_b_20261130"
ASSETS = RUN / "assets"
W6 = ROOT / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
PHYS = ROOT / "output/context_readout_20261129/physical_context.npz"
RAW = ROOT / "output/budget_unlabeled_window_c_20261128/source/raw"
sys.path[:0] = [str(B), str(ROOT / "tmp/github-week4-main/scripts")]
import b_common

engine = import_module("04_calibrate")


def read(path):
    return list(csv.DictReader(path.open(encoding="utf-8", newline="")))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, payload):
    (RUN / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    receipt = json.loads((B / "results/logs/a_v02_lock_check.json").read_text())
    a_lock = json.loads((A / "audit.json").read_text(encoding="utf-8"))
    for name, digest in a_lock["locks"].items():
        assert sha(A / name) == digest, name
    for name in ("candidate_blocks", "night_masks"):
        assert sha(A / f"{name}.csv") == receipt[f"a_{name}_sha256"]
    for line in (ASSETS / "SHA256SUMS.txt").read_text().splitlines():
        digest, file = line.split()
        assert sha(ASSETS / file) == digest, file
    info = json.loads((W6 / "features_info.json").read_text())
    assert sha(W6 / "index.csv") == a_lock["inputs"]["index_sha256"]
    for name in ("eeg_std", "eog_std"):
        assert sha(W6 / f"{name}.npy") == info["files"][name]["sha256"], name

    b_common.PHYS, b_common.W6 = PHYS, W6
    features, pos, _ = b_common.load_features()
    with np.load(PHYS, allow_pickle=False) as phys:
        lengths = dict(zip(phys["psg_record"], phys["psg_length"]))
    with np.load(ASSETS / "prep_A_phys/prep_A_phys/labels.npz", allow_pickle=False) as labels:
        lengths.update({rec: len(labels[rec]) for rec in labels.files if rec not in lengths})
    by_night = {row["record_id"]: row for row in read(A / "night_masks.csv")
                if row["night_source"] == "evaluator"}
    table = read(A / "candidate_blocks.csv")
    assert len(by_night) == 32
    evaluator_table = [row for row in table if row["record_id"] in by_night]
    assert not evaluator_table
    people = {row["subject_id"] for row in by_night.values()}
    assert people == set(a_lock["dev8"] + a_lock["pretrain_eval8"]) and len(people) == 16

    def k1(rec, center):
        return [(rec, e) for e in np.clip(np.arange(center - 1, center + 2), 0, lengths[rec] - 1)]

    def load_labels(rec):
        path, = RAW.glob(rec + "*-Hypnogram.edf")
        return b_common.epoch_labels(b_common.read_hypnogram(path)[1], lengths[rec])

    w6 = pd.read_csv(W6 / "index.csv")
    locked_centers = w6[w6.record_id.isin(by_night)]
    audit, candidates, nights = [], [], {}
    for rec, row in by_night.items():
        lo, hi = int(row["window_first"]), int(row["window_end"])
        length = lengths[rec]
        zones = [tuple(map(int, zone.split("-"))) for zone in row["reserve_zones"].split(";")]
        reserved = set(e for start, stop in zones for e in range(start, stop))
        reserved_inputs = {key for e in reserved for key in k1(rec, e)}
        centers = locked_centers[locked_centers.record_id == rec].sort_values("epoch_index")
        score_centers = centers.epoch_index.to_numpy()
        reserved_count = int(np.isin(score_centers, list(reserved)).sum())
        assert reserved_count == int(row["scoring_center_count"])
        assert len(score_centers) - reserved_count == int(row["out_of_zone_count"])
        available = {e for e in range(lo, hi) if all(key in pos for key in k1(rec, e))}
        assert all(key in pos for e in score_centers for key in k1(rec, e))
        safe = []
        for bid, start in enumerate(range(lo, hi - 59, 10), 1):
            stop = start + 60
            block = set(range(start, stop))
            collision = any(key in reserved_inputs for e in block for key in k1(rec, e))
            assert collision or not (block & reserved)
            n_k1 = len(block & available)
            candidates.append(dict(subject_id=row["subject_id"], record_id=rec, block_id=bid,
                                   start_epoch=start, stop_epoch=stop,
                                   status="excluded_k1_reserve" if collision else "valid",
                                   available_k1_centers=n_k1))
            if not collision:
                safe.append((bid, start, stop, n_k1))
        assert 0 <= lo < hi <= length and len(safe) >= 2
        audit.append(dict(record_id=rec, valid=len(safe), full_k1=sum(s[3] == 60 for s in safe),
                          zero_k1=sum(s[3] == 0 for s in safe), scoring_centers=len(score_centers),
                          reserved_scoring_centers=reserved_count, window_k1_missing=hi - lo - len(available)))
        nights[rec] = (safe, reserved, score_centers, centers.y_true.to_numpy(), available)

    with (RUN / "evaluator_candidates_derived.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    save("handoff_audit.json", dict(a="1049c9d", b="0cddb63", a_rows=len(table),
         a_candidate_evaluator_rows=len(evaluator_table), evaluator_subjects=len(people),
         evaluator_nights=len(by_night), derived_legal=sum(x["valid"] for x in audit),
         derived_pool_status="geometry reconstructed locally from A v02; absent from A candidate lock",
         fixed_scoring=sum(x["reserved_scoring_centers"] for x in audit), nights=audit))

    # Choose the best available feature coverage using signal availability alone.
    night = min(audit, key=lambda x: (x["window_k1_missing"], x["record_id"]))["record_id"]
    safe, reserved, score_centers, score_labels, available = nights[night]
    roster = a_lock["paired_rosters"][0]
    base = torch.load(ASSETS / f"base_models/base/roster_{roster:02d}.pt",
                      weights_only=False, map_location="cpu")
    assert all(rec[:5] not in people for rec, _ in base["anchor_keys"])
    model = engine.ContextHead(384)
    model.load_state_dict(base["state_dict"])
    model.eval()

    def hidden(keys):
        rows = np.array([[pos[k] for k in k1(r, e)] for r, e in keys])
        h = engine.hidden_states(model, base["mean"], base["std"], features, rows)
        return torch.cat((h, torch.ones(len(h), 1)), dim=1)

    config = json.loads((B / "results/calibration_config.json").read_text())
    steps = config["steps"]
    replay = pd.read_csv(ASSETS / "replay_index.csv.gz")
    replay = replay[(replay.roster == roster) & (replay.step < steps)].sort_values(["step", "slot"])
    key = list(zip(replay.record_id, replay.epoch_index))
    assert key == [tuple(base["anchor_keys"][i]) for i in replay.anchor_pos]
    np.testing.assert_array_equal(replay.stage, base["anchor_y"][replay.anchor_pos])
    unique = list(dict.fromkeys(key))
    lookup = {k: i for i, k in enumerate(unique)}
    rep_h = hidden(unique)[[lookup[k] for k in key]].view(steps, -1, 129)
    rep_y = torch.tensor(replay.stage.to_numpy()).view(steps, -1)

    label = load_labels(night)
    np.testing.assert_array_equal(label[score_centers], score_labels)
    block_rows, blocks = [], []
    unique_blocks = sorted({e for _, lo, hi, _ in safe for e in range(lo, hi)
                            if e in available and label[e] >= 0})
    block_h = hidden([(night, e) for e in unique_blocks])
    lookup = {e: i for i, e in enumerate(unique_blocks)}
    for bid, lo, hi, _ in safe:
        epochs = [e for e in range(lo, hi) if e in lookup]
        if not epochs:
            continue
        block_rows.append((bid, lo, hi))
        blocks.append((block_h[[lookup[e] for e in epochs]], torch.tensor(label[epochs], dtype=torch.long)))
    H, Y, M = engine.pad(blocks)
    w0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], dim=1)
    heads = engine.calibrate(w0, H, Y, M, rep_h, rep_y, config["learning_rate"],
                             config["replay_weight_alpha"], config["penalty_lambda"],
                             config["label_smoothing"], [steps])[steps]
    h = hidden([(night, e) for e in score_centers])
    pred0 = (h @ w0.T).argmax(dim=1)
    pred = torch.einsum("nd,bkd->bnk", h, heads).argmax(dim=-1)
    masks = {
        "reserved": np.broadcast_to(np.isin(score_centers, list(reserved)), pred.shape).copy(),
        "all_outside": np.stack([(score_centers < lo) | (score_centers >= hi)
                                 for _, lo, hi in block_rows]),
    }
    truth = torch.tensor(score_labels)[None, :].expand_as(pred)
    counts = {}
    for scope, mask in masks.items():
        mask = torch.from_numpy(mask)
        before = engine.confusion(pred0.expand_as(pred), truth, mask)
        after = engine.confusion(pred, truth, mask)
        assert torch.equal(before.sum(-1), after.sum(-1))
        assert torch.equal(before.sum((-1, -2)).long(), mask.sum(-1))
        counts[scope] = [before.numpy(), after.numpy()]
    np.savez_compressed(RUN / "smoke_predictions.npz", roster=roster, record_id=night,
                        block_id=[b[0] for b in block_rows], epoch=score_centers,
                        truth=score_labels, before=pred0.numpy(), after=pred.numpy(),
                        reserved_before=counts["reserved"][0], reserved_after=counts["reserved"][1],
                        outside_before=counts["all_outside"][0], outside_after=counts["all_outside"][1])
    smoke = dict(status="PASS, evaluator pool derived locally", roster=roster, record=night,
                 legal_derived=len(safe), calibrated=len(block_rows), steps=steps,
                 reserve_centers=int(masks["reserved"][0].sum()), all_scoring_centers=len(score_centers),
                 leakage_candidates=0, replay_labels_checked=len(replay))
    save("smoke_receipt.json", smoke)
    print(json.dumps(smoke), flush=True)


if __name__ == "__main__":
    main()
