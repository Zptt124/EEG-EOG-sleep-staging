"""Resolve and validate the frozen feature, label and historical score inputs."""

from collections import defaultdict
import csv
from hashlib import file_digest, sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from selection import epochs


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def locked(path, expected):
    assert sha(path) == expected, f"Input hash mismatch: {path.name}"
    return path


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


class Inputs:
    def __init__(self, root, historical, trainer):
        self.root = root
        source = root / "experiment3/context_readout_20261129"
        context = root / "output/context_readout_20261129"
        watch = context / "github_watch"
        supp = root / "output/sleep_edf_selection_supplement_20261129"
        release = supp / "D_release"
        screen = root / "output/budget_screening_cd_20261128"
        self.raw = root / "output/budget_unlabeled_window_c_20261128/source"
        self.linear = screen / "C_to_D_verification/historical_head"
        self.manifest_path = root / "tmp/c_w4_xmodal_review_20261119/manifests/dataset_manifest.csv"
        self.hyp = {r["record_id"]: r["hyp_file"] for r in read(self.manifest_path)}
        self.raw_sums = {name: digest for digest, name in map(str.split, (self.raw / "SHA256SUMS.txt").read_text().splitlines())}
        vlock = json.loads((historical / "selection_lock/lock.json").read_text())
        sign = json.loads((supp / "round2_signoff_CD.json").read_text())
        joint = json.loads((watch / "C_D_signed.json").read_text())["sha256"]
        sums = {name: digest for digest, name in map(str.split, (release / "SHA256SUMS.txt").read_text().splitlines())}
        vr_audit = json.loads((watch / "d_exp2/C_independent_D_results_audit.json").read_text())
        self.files = {}

        def track(key, path, digest=None, csv_lf=False):
            self.files[key] = sha(path)
            actual = self.files[key]
            if csv_lf:
                actual = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                self.files[key + " (LF normalized)"] = actual
            assert digest is None or actual == digest, f"Input hash mismatch: {key}"
            return path

        self.anchors = defaultdict(list)
        anchor = track("anchor", source / "anchor_blocks.csv", vlock["inputs"]["anchor_blocks.csv"], csv_lf=True)
        for b in read(anchor):
            self.anchors[int(b["roster"])].append(b)
        assert len(self.anchors) == 26 and all(len(blocks) == 20 for blocks in self.anchors.values())
        self.quotas = defaultdict(dict)
        quotas = track("quota", source / "mixed_quotas.csv", vlock["inputs"]["mixed_quotas.csv"], csv_lf=True)
        for row in read(quotas):
            self.quotas[int(row["roster"])][int(row["night_third"])] = int(row["quota"])
        assert set(self.quotas) == set(self.anchors)
        assert all(sorted(q) == [1, 2, 3] and sum(q.values()) == 10 for q in self.quotas.values())
        self.candidates = defaultdict(dict)
        path = track("candidates", screen / "candidate_blocks.csv", vlock["inputs"]["candidate_blocks.csv"])
        for b in read(path):
            key = int(b["roster"])
            prev = self.candidates[key].setdefault(b["block_id"], b)
            assert all(b[k] == prev[k] for k in ("record_id", "first_epoch", "night_third", "in_A", "subject_id"))
        self.history = defaultdict(list)
        for name, path, digest, arms in (
            ("V/R", historical / "selection_lock/D_blocks.csv", joint["selections_D"], {"coverage", "random"}),
            ("k-center", historical / "round2_baselines/baseline_blocks.csv", sign["sha256"]["baseline_blocks"], {"kcenter"}),
        ):
            for row in read(track(name + " selections", path, digest)):
                arm = row["strategy"]
                if arm in arms:
                    ro = int(row["roster"])
                    b = self.candidates[ro][row["block_id"]]
                    assert all(str(b[k]) == row[k] for k in ("record_id", "first_epoch", "last_epoch", "night_third", "subject_id"))
                    self.history[ro, int(row["draw"]), arm, 10].append(b)

        track("historical fit engine", source / "train_bigru.py", joint["train_bigru.py"])
        track("historical head", trainer.HEAD_SOURCE / "13_context_head.py", joint["13_context_head.py"])
        track("historical linear head", self.linear / "train.py", vlock["code_sha256"]["train.py"])
        track("historical analysis", source / "analysis.py", joint["analysis.py"])
        track("V selector", historical / "02_lock_selections.py", vlock["code_sha256"]["02_lock_selections.py"])
        track("k-center selector", historical / "round2_baselines/12_lock_baselines.py",
              sign["approved_by"]["D"]["d_selections"]["code_sha256"]["12_lock_baselines.py"])
        self.eval = load(track("evaluation", root / "output/budget_replication_20261128/evaluation_index.npz",
                               joint["evaluation_index"]))
        self.c_path = track("C physical cache", context / "physical_context.npz", joint["cache_C"])
        self.vr_path = track("V/R cache", watch / "cd_context_D_k1_input.npz", joint["cache_D"])
        name = "cd_context_D_baselines_input.npz"
        self.kc_path = track("k-center cache", release / name, sums[name])
        assert self.files["k-center cache"] == sign["approved_by"]["D"]["d_inputs"]["baselines_input_sha256"]
        self.vr_counts_path = track("V/R confusion counts", watch / "d_exp2/D_exp2_counts.npz", vr_audit["d_counts_sha256"])
        name = "D_round2_counts_seed0.npz"
        self.kc_counts_path = track("k-center confusion counts", release / name, sums[name])
        name = "D_round2_kcenter_kmeans_fits_seed0.zip"
        self.kc_fits = track("k-center archived predictions", release / name, sums[name])
        self.entropy = track("supplement", supp / "entropy_supplement.npz",
                             json.loads((supp / "entropy_input_receipt.json").read_text())["sha256"]["supplement"])

        bundle = root / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
        info = json.loads(track("feature receipt", bundle / "features_info.json", vlock["feature_info_sha256"]).read_text())
        self.index = read(track("feature index", bundle / "index.csv", info["index_sha256"]))
        self.spos = {(row["record_id"], int(row["epoch_index"])): i for i, row in enumerate(self.index)}
        assert len(self.index) == len(self.spos)
        self.arrays = [np.load(track(stem, bundle / (stem + ".npy"), info["files"][stem]["sha256"]),
                               mmap_mode="r", allow_pickle=False) for stem in ("eeg_std", "eog_std")]
        self.selection_extra = {}
        for folder in (self.raw.parent / "supplement", screen / "new_supplement"):
            for f in sorted(folder.glob("SC*.npz")):
                track(str(f.relative_to(root)), f)
                with np.load(f, allow_pickle=False) as data:
                    for e, x in zip(data["missing_epoch"], data["x"], strict=True):
                        key = f.stem, int(e)
                        prev = self.selection_extra.setdefault(key, x)
                        assert np.allclose(prev, x, atol=2e-4, rtol=5e-3), key
        self.lengths = {b["record_id"]: int(float(b["duration_sec"]) // 30)
                        for b in read(track("recording lengths", source / "recording_metadata.csv"))}
        track("label source checksums", self.raw / "SHA256SUMS.txt")
        track("recording manifest", self.manifest_path)
        scripts = root / "tmp/github-budget-followups-20261128/scripts"
        track("label epoch-grid code", scripts / "04_preprocess.py")
        sys.path.insert(0, str(scripts))
        self.preprocess = import_module("04_preprocess")
        self.labels_seen = {}
        self.physical = None

    def canonical(self, keys, use_physical=False):
        out = np.empty((len(keys), 384), np.float32)
        shared = []
        missing = []
        for i, key in enumerate(keys):
            if use_physical and key in self.physical:
                out[i] = self.physical[key]
            elif key in self.spos:
                shared.append((i, self.spos[key]))
            elif key in self.selection_extra:
                out[i] = self.selection_extra[key]
            else:
                missing.append(key)
        assert not missing, f"Missing {len(missing)} frozen features: {missing[:10]}"
        if shared:
            dest, src = np.array(shared).T
            out[dest, :192] = self.arrays[0][src]
            out[dest, 192:] = self.arrays[1][src]
        assert np.isfinite(out).all()
        return out

    def enable_expansion_features(self, rosters):
        missing = {key for roster in rosters for block in self.candidates[roster].values()
                   if int(block["in_A"]) for key in epochs(block)
                   if key not in self.spos and key not in self.selection_extra}
        archived = load(self.entropy)
        for record, epoch, x in zip(archived["feature_record"], archived["feature_epoch"], archived["x"], strict=True):
            key = str(record), int(epoch)
            if key in missing:
                self.selection_extra[key] = x
        assert missing <= self.selection_extra.keys(), f"Missing expansion features: {sorted(missing - self.selection_extra.keys())}"
        return sorted(missing)

    def labels(self, keys):
        import mne

        unknown = defaultdict(list)
        for key in keys:
            if key in self.spos:
                self.labels_seen[key] = int(self.index[self.spos[key]]["y_true"])
            elif key not in self.labels_seen:
                unknown[key[0]].append(key[1])
        for record, selected in unknown.items():
            name = self.hyp[record]
            path = locked(self.raw / "raw" / name, self.raw_sums["sleep-cassette/" + name])
            grid = self.preprocess.build_epoch_grid(mne.read_annotations(path))
            for e in selected:
                self.labels_seen[record, e] = self.preprocess.LABEL_MAP.get(grid[e], -1) if e < len(grid) else -1
        labels = np.array([self.labels_seen[k] for k in keys], dtype=np.int64)
        assert np.isin(labels, [-1, 0, 1, 2, 3, 4]).all()
        return labels

    def cache(self, path, trainer):
        data = load(path)
        for k in self.eval:
            assert np.array_equal(self.eval[k], data[k]), f"Evaluation differs: {path.name} {k}"
        assert trainer.validate(data) == 1
        return data

    def physical_cache(self, eval_reference):
        self.physical = {}
        c = load(self.c_path)
        for r, n in zip(c["psg_record"], c["psg_length"], strict=True):
            assert r not in self.lengths or self.lengths[r] == n, r
            self.lengths[r] = int(n)
        order = (c, load(self.entropy))
        for data in order:
            for r, e, x in zip(data["feature_record"], data["feature_epoch"], data["x"], strict=True):
                key = r, int(e)
                if data is c or key not in self.spos:
                    self.physical.setdefault(key, x)
        self.eval_features = eval_reference["x"][eval_reference["eval_windows"]]
        eval_keys = list(zip(eval_reference["feature_record"][eval_reference["eval_windows"]].ravel(),
                             eval_reference["feature_epoch"][eval_reference["eval_windows"]].ravel()))
        assert np.array_equal(self.canonical(eval_keys, True).reshape(self.eval_features.shape), self.eval_features)

    def arrays_for_unit(self, roster, blocks):
        anchor = sorted(k for b in self.anchors[roster] for k in epochs(b))
        added = sorted(k for b in blocks for k in epochs(b))
        assert len(anchor) == len(set(anchor)) == 1200
        assert len(added) == len(set(added)) == 60 * len(blocks) and not set(anchor).intersection(added)
        assert not {r[:-1] for r, _ in anchor + added}.intersection(self.eval["subjects"])
        labs = self.labels(anchor)
        assert (labs >= 0).all()
        keys = sorted(anchor + added)
        y = self.labels(keys)
        physical = [(r, min(max(0, e + d), self.lengths[r] - 1))
                    for (r, e), label in zip(keys, y, strict=True) if label >= 0 for d in (-1, 0, 1)]
        x = self.canonical(physical, True).reshape(-1, 3, 384)
        return x, y[y >= 0], [k for k, l in zip(keys, y, strict=True) if l >= 0]

    def historical_counts(self, trainer, keys):
        data = {"coverage": self.cache(self.vr_path, trainer), "kcenter": self.cache(self.kc_path, trainer)}
        data["random"] = data["coverage"]
        archives = {"coverage": load(self.vr_counts_path), "kcenter": load(self.kc_counts_path)}
        archives["random"] = archives["coverage"]
        self.physical_cache(data["coverage"])
        self.truth_counts = np.bincount(self.eval["subject_index"] * 5 + self.eval["truth"], minlength=80).reshape(16, 5)
        assert list(archives["coverage"]["rosters"]) == list(archives["kcenter"]["rosters"]) == sorted(self.anchors)
        indexes = {s: {(int(r), int(d), str(a)): i for i, (r, d, a) in
                       enumerate(zip(z["roster"], z["draw"], z["strategy"], strict=True))}
                   for s, z in data.items()}
        out = {}
        with ZipFile(self.kc_fits) as archive:
            fit_names = {Path(name).name: name for name in archive.namelist()}
            for ro, draw, arm, budget in keys:
                z = data[arm]
                i = indexes[arm][ro, draw, arm]
                ids = z["unit_mask"][i]
                ids = ids[ids >= 0]
                x, y, train_keys = self.arrays_for_unit(ro, self.history[ro, draw, arm, budget])
                windows = z["train_windows"][ids]
                pos = windows[:, 1]
                assert train_keys == list(zip(z["feature_record"][pos], z["feature_epoch"][pos], strict=True))
                assert np.array_equal(y, z["train_y"][ids])
                train_x = z["x"][windows]
                assert np.allclose(x, train_x, atol=2e-4, rtol=5e-3), (ro, draw, arm, "frozen features")
                assert np.array_equal(self.eval_features, z["x"][z["eval_windows"]])
                archive_data = archives[arm]
                field = arm if arm == "kcenter" else "bigru__" + arm
                counts = archive_data[field][sorted(self.anchors).index(ro), draw - 1]
                assert np.array_equal(counts.sum(-1), self.truth_counts)
                if arm == "kcenter":
                    name = fit_names[f"{ro:02d}_{draw:02d}_kcenter_k1_seed0.npz"]
                    with np.load(BytesIO(archive.read(name)), allow_pickle=False) as fit:
                        assert (fit["roster"].item(), fit["draw"].item(), fit["strategy"].item()) == (ro, draw, arm)
                        assert fit["input_sha256"].item() == self.files["k-center cache"]
                        assert fit["train_bigru_sha256"].item() == self.files["historical fit engine"]
                        assert fit["k"].item() == 1 and fit["seed"].item() == 0 and not fit["balanced"].item()
                        assert np.array_equal(self.count(fit["pred"]), counts)
                unit_sha = self.files["k-center cache" if arm == "kcenter" else "V/R cache"]
                out[ro, draw, arm, budget] = (counts, len(y) - 1200, unit_sha)
                if (ro, draw, arm) == (1, 1, "coverage"):
                    self.replay = (train_x, y, counts, len(y) - 1200)
        return out

    def count(self, pred):
        assert pred.shape == (41498,) and np.isin(pred, range(5)).all()
        return np.bincount(self.eval["subject_index"] * 25 + self.eval["truth"] * 5 + pred,
                           minlength=400).reshape(16, 5, 5)
