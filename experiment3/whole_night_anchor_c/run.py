"""Run the locked whole-night C candidate experiment and save one shard per roster."""
import argparse
import csv
from itertools import chain
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from verify_handoff import A, ASSETS, B, PHYS, RAW, RUN, W6, b_common, engine, read, save, sha
import json

A3 = RUN / "a_v03/experimentA/w4_anchor_20261130"
OUT = RUN / "formal"
SOURCE = RAW.parent
SELECTION_SEED = 20261201
BOOTSTRAP_SEED = 20261202
SCOPES = ("reserved", "all_outside")


def get_inputs():
    lock = json.loads((A3 / "audit.json").read_text(encoding="utf-8"))
    for name, digest in lock["locks"].items():
        assert sha(A3 / name) == digest, name
    for name in ("candidate_blocks.csv", "night_masks.csv", "people.csv"):
        assert sha(A3 / name) == sha(A / name), name
    for line in (ASSETS / "SHA256SUMS.txt").read_text().splitlines():
        digest, file = line.split()
        assert sha(ASSETS / file) == digest, file
    config_file = B / "results/calibration_config.json"
    config = json.loads(config_file.read_text())
    assert config["status"].startswith("LOCKED")
    a_rows = read(A3 / "candidate_blocks_evaluator.csv")

    def candidate_key(row, start, stop):
        return (row["subject_id"], row["record_id"], int(row["block_id"]), start, stop, row["status"])

    actual = {candidate_key(row, int(row["first_epoch"]), int(row["last_epoch"]) + 1) for row in a_rows}
    reference = {candidate_key(row, int(row["start_epoch"]), int(row["stop_epoch"]))
                 for row in read(RUN / "evaluator_candidates_derived.csv")}
    assert len(a_rows) == len(actual) == 3296 and actual == reference
    assert sum(row[-1] == "valid" for row in actual) == 2240
    assert all(row["night_source"] == "evaluator" and row["roster_id"] == "" for row in a_rows)
    print("A v03: 3296 candidate rows match independent geometry; 2240 legal", flush=True)

    w6_info = json.loads((W6 / "features_info.json").read_text())
    assert sha(W6 / "index.csv") == lock["inputs"]["index_sha256"]
    for name in ("eeg_std", "eog_std"):
        assert sha(W6 / f"{name}.npy") == w6_info["files"][name]["sha256"]
    b_common.PHYS, b_common.W6 = PHYS, W6
    features, positions, _ = b_common.load_features()
    with np.load(PHYS, allow_pickle=False) as phys:
        lengths = dict(zip(phys["psg_record"], phys["psg_length"]))
    with np.load(ASSETS / "prep_A_phys/prep_A_phys/labels.npz", allow_pickle=False) as labels:
        lengths.update({r: len(labels[r]) for r in labels.files if r not in lengths})
    extra = []
    fingerprints = {}
    for path in sorted((RUN / "window_features").glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            for epoch, feature in zip(data["epoch"], data["x"]):
                key = (path.stem, int(epoch))
                assert key not in positions and feature.shape == (384,) and np.isfinite(feature).all()
                positions[key] = len(features) + len(extra)
                extra.append(feature)
        fingerprints[path.name] = sha(path)
    assert len(extra) == 2554 and len(fingerprints) == 18
    features = np.concatenate((features, np.stack(extra)))

    def k1(rec, epochs):
        return np.clip(np.asarray(epochs)[:, None] + [-1, 0, 1], 0, lengths[rec] - 1)

    def lookup(rec, epochs):
        return np.array([[positions[rec, e] for e in window] for window in k1(rec, epochs)])

    checksum_path = SOURCE / "SHA256SUMS.txt"
    hashes = {name: digest for digest, name in (line.split() for line in checksum_path.read_text().splitlines())}
    nights = []
    index = pd.read_csv(W6 / "index.csv")
    for row in read(A3 / "night_masks.csv"):
        if row["night_source"] != "evaluator":
            continue
        rec = row["record_id"]
        subject = row["subject_id"]
        lo, hi = int(row["window_first"]), int(row["window_end"])
        window = np.arange(lo, hi)
        window_k1 = lookup(rec, window)
        zones = [range(*map(int, zone.split("-"))) for zone in row["reserve_zones"].split(";")]
        reserve = np.array(list(chain.from_iterable(zones)))
        reserve_input = np.unique(k1(rec, reserve))
        candidates = sorted((row for row in actual if row[1] == rec and row[-1] == "valid"),
                            key=lambda row: row[3])
        assert len(candidates) == 70 and all(row[0] == subject for row in candidates)
        block_id = np.array([row[2] for row in candidates])
        block_epochs = np.array([np.arange(start, stop) for _, _, _, start, stop, _ in candidates])
        assert not np.isin(k1(rec, block_epochs.ravel()), reserve_input).any()
        score_rows = index[index.record_id == rec].sort_values("epoch_index")
        score_epochs = score_rows.epoch_index.to_numpy()
        reserved = np.isin(score_epochs, reserve)
        assert reserved.sum() == int(row["scoring_center_count"])
        assert (~reserved).sum() == int(row["out_of_zone_count"])
        path, = RAW.glob(rec + "*-Hypnogram.edf")
        assert sha(path) == hashes["sleep-cassette/" + path.name], rec
        label = b_common.epoch_labels(b_common.read_hypnogram(path)[1], lengths[rec])
        np.testing.assert_array_equal(label[score_epochs], score_rows.y_true)
        nights.append(dict(rec=rec, subject=subject, lo=lo, window=window, window_k1=window_k1,
                           block_id=block_id, block_epochs=block_epochs, score_epochs=score_epochs,
                           score_k1=lookup(rec, score_epochs), reserved=reserved,
                           block_labels=label[block_epochs], score_truth=label[score_epochs]))
    assert len(nights) == 32 and len({night["subject"] for night in nights}) == 16
    assert sum(n["reserved"].sum() for n in nights) == 3572
    assert sum(len(n["score_epochs"]) for n in nights) == 41498
    zero = [(n["rec"], int(b)) for n in nights for b, labels in zip(n["block_id"], n["block_labels"])
            if not (labels >= 0).any()]
    assert not zero, f"Legal candidates without any scorable calibration labels: {zero}"

    protocol = {
        "A": "c77728f", "A_locks": lock["locks"], "B": "0cddb63",
        "calibration_config_sha256": sha(config_file),
        "B_assets": dict((name, digest) for digest, name in
                         (line.split() for line in (ASSETS / "SHA256SUMS.txt").read_text().splitlines())),
        "physical_features_sha256": b_common.PHYS_SHA256, "shared_feature_sources": w6_info,
        "supplemental_feature_sha256": fingerprints, "score_centers": 41498,
        "fixed_reserve_centers": 3572, "night_count": 32, "rosters": lock["paired_rosters"],
        "coverage": "Float32, 384-D frozen center features standardized by B roster anchor mean/std, "
                    "then rowwise L2; average max cosine against candidate centers over window "
                    "positions outside candidate. Use complete physical K1 signal support "
                    "from the verified union plus extracted supplement; no label filtering.",
        "scoring": "Fixed A w6-derived reserve centers; all A w6 scoring centers outside each block "
                   "for parallel results. Before and after use identical masks.",
        "selection_seed": SELECTION_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
        "draws": 10000, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "status": "inputs locked",
    }
    sha_file = OUT / "protocol_lock.json"
    if sha_file.exists():
        assert json.loads(sha_file.read_text()) == protocol, "Formal inputs changed"
    else:
        sha_file.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return lock, config, nights, features, lookup


def evaluate_roster(roster, config, nights, features, lookup, replay, device):
    base_file = ASSETS / f"base_models/base/roster_{roster:02d}.pt"
    base = torch.load(base_file, weights_only=False, map_location="cpu")
    keys = [tuple(key) for key in base["anchor_keys"]]
    assert len(keys) == len(set(keys)) == 1200 and base["roster"] == roster
    assert not {rec[:5] for rec, _ in keys} & {n["subject"] for n in nights}
    model = engine.ContextHead(384).to(device)
    model.load_state_dict(base["state_dict"])
    model.eval()
    w0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], dim=1)
    mean, std = [torch.as_tensor(base[name], device=device) for name in ("mean", "std")]

    def hidden(rows):
        out = []
        with torch.inference_mode():
            for batch in np.array_split(rows, max(1, (len(rows) + 2047) // 2048)):
                x = torch.as_tensor(features[batch], device=device)
                h, _ = model.gru(model.proj((x - mean) / std))
                out.append(h[:, 1])
            h = torch.cat(out)
            return torch.cat((h, torch.ones(len(h), 1, device=device)), dim=1).clone()

    steps = config["steps"]
    rp = replay[(replay.roster == roster) & (replay.step < steps)].sort_values(["step", "slot"])
    assert list(zip(rp.record_id, rp.epoch_index)) == [keys[i] for i in rp.anchor_pos]
    np.testing.assert_array_equal(rp.stage, base["anchor_y"][rp.anchor_pos])
    assert np.array_equal(rp.step.unique(), np.arange(steps))
    replay_rows = np.vstack([lookup(rec, [epoch]) for rec, epoch in keys])
    rep_h = hidden(replay_rows)[rp.anchor_pos.to_numpy()].view(steps, -1, 129)
    rep_y = torch.as_tensor(rp.stage.to_numpy(), device=device).view(steps, -1)

    # Complete label-free coverage for the roster before fitting any candidate.
    planned = []
    for night in nights:
        blocks = night["block_epochs"] - night["lo"]
        centers = torch.as_tensor(features[night["window_k1"][:, 1]], device=device)
        xx = torch.nn.functional.normalize((centers - mean) / std, dim=1)
        cosine = xx @ xx.T
        outside = np.ones((len(blocks), len(xx)), dtype=bool)
        np.put_along_axis(outside, blocks, False, axis=1)
        sim = cosine[:, blocks].amax(dim=2).T
        outside_gpu = torch.as_tensor(outside, device=device)
        coverage = ((sim * outside_gpu).sum(1) / outside_gpu.sum(1)).cpu().numpy()
        assert np.isfinite(coverage).all()
        h = hidden(night["window_k1"])
        planned.append((night, coverage, h[blocks]))
    H = torch.cat([h for _, _, h in planned])
    Y = torch.as_tensor(np.concatenate([n["block_labels"] for n in nights]), dtype=torch.long, device=device)
    with torch.enable_grad():
        heads = engine.calibrate(w0, H, Y, Y >= 0, rep_h, rep_y, config["learning_rate"],
                                 config["replay_weight_alpha"], config["penalty_lambda"],
                                 config["label_smoothing"], [steps])[steps]

    rows, payload = [], {}
    offset = 0
    for night, coverage, _ in planned:
        count = len(coverage)
        h = hidden(night["score_k1"])
        baseline = (h @ w0.T).argmax(dim=1).cpu()
        base_prob = (h @ w0.T).softmax(dim=1).cpu().numpy()
        pred = torch.einsum("nd,bkd->bnk", h, heads[offset:offset + count]).argmax(dim=-1).cpu()
        offset += count
        score = night["score_epochs"]
        block_epoch = night["block_epochs"]
        outside = (score < block_epoch[:, :1]) | (score > block_epoch[:, -1:])
        reserve = np.broadcast_to(night["reserved"], pred.shape).copy()
        truth = torch.as_tensor(night["score_truth"])[None, :].expand_as(pred)
        matrices = {}
        for scope, mask in zip(SCOPES, (reserve, outside)):
            mask = torch.from_numpy(mask)
            cm0 = engine.confusion(baseline.expand_as(pred), truth, mask).numpy().astype(int)
            cm1 = engine.confusion(pred, truth, mask).numpy().astype(int)
            np.testing.assert_array_equal(cm0.sum(-1), cm1.sum(-1))
            for when, cm in (("before", cm0), ("after", cm1)):
                matrices[f"{scope}_{when}"] = cm
        rec = night["rec"]
        window_h = hidden(night["window_k1"])
        ll = (window_h @ w0.T).log_softmax(dim=1)
        entropy = -(ll.exp() * ll).sum(dim=1).cpu().numpy()
        block_entropy = entropy[block_epoch - night["lo"]].mean(axis=1)
        for i, bid in enumerate(night["block_id"]):
            labels = night["block_labels"][i]
            rows.append(dict(roster_id=roster, subject_id=night["subject"], record_id=rec,
                             block_id=int(bid), start_epoch=int(block_epoch[i, 0]),
                             stop_epoch=int(block_epoch[i, -1]) + 1, coverage=float(coverage[i]),
                             entropy=float(block_entropy[i]), n_block_labels=int((labels >= 0).sum()),
                             n_block_stages=len(set(labels[labels >= 0])), mask_version="A-v03",
                             n_reserved=int(reserve[i].sum()), n_all_outside=int(outside[i].sum()),
                             **{key: json.dumps(cm[i].tolist(), separators=(",", ":"))
                                for key, cm in matrices.items()}))
        for field, values in dict(epoch=score, truth=night["score_truth"], before=baseline.numpy(),
                                  after=pred.numpy(), block_id=night["block_id"], reserved=night["reserved"],
                                  before_prob=base_prob, **matrices).items():
            payload[f"{rec}_{field}"] = values
    assert len(rows) == 2240
    return rows, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", nargs="+", type=int)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(exist_ok=True)
    lock, config, nights, features, lookup = get_inputs()
    replay = pd.read_csv(ASSETS / "replay_index.csv.gz")
    chosen = args.roster or lock["paired_rosters"]
    assert set(chosen) <= set(lock["paired_rosters"])
    for roster in chosen:
        filename = OUT / f"roster_{roster:02d}"
        if filename.with_suffix(".json").exists():
            receipt = json.loads(filename.with_suffix(".json").read_text())
            assert all(sha(OUT / name) == digest for name, digest in receipt["sha256"].items())
            print(f"Roster {roster:02d} verified and resumed", flush=True)
            continue
        start = perf_counter()
        rows, predictions = evaluate_roster(roster, config, nights, features, lookup, replay, device)
        with filename.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(filename.with_suffix(".npz"), **predictions)
        receipt = dict(roster=roster, candidates=len(rows), seconds=perf_counter() - start,
                       sha256={p.name: sha(p) for p in
                               (filename.with_suffix(".csv"), filename.with_suffix(".npz"))})
        filename.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Roster {roster:02d}: {len(rows)} candidates in {receipt['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
