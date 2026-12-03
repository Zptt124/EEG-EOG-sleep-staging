import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "full_source_C_20261202"))
from evaluate import ASSETS, D, DR, FEATURES, OUT, ROSTERS, V, np, pd, torch
from common import DATA, ROOT, load_source

WORK = ROOT / "output/c_strong_kmeans_20261202"
WORK.mkdir(exist_ok=True)
DPATH = "experiment4/week4/selfcal_pilot_D_20261201"
REV = "557275882fc127ef03c969ab9ab43cac63a86577"


def dblob(path):
    return subprocess.check_output(["git", "show", f"{REV}:{DPATH}/{path}"], cwd=HERE)


def selections():
    data = pd.read_csv(io.BytesIO(dblob("results/kmeans3_perclass/selections.csv")))
    return data[data.arm.isin(["D2", "D3", "D4"])].set_index(["roster", "record", "arm", "sample"]).sort_index()


def nights():
    result = {}
    for rec in sorted((D / "dev50_records.txt").read_text().split()):
        with np.load(FEATURES / f"{rec}.npz") as f:
            lo, hi = map(int, f["window"])
            result[rec] = f["raw"], f["labels"][lo:hi].astype(np.int64), lo
    assert len(result) == 50 and sum(len(y) for _, y, _ in result.values()) == 45723
    return result


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit():
    data, schemes = nights(), selections()
    prior = pd.read_csv(OUT / "selections.csv").set_index(schemes.index.names).sort_index()
    pd.testing.assert_frame_equal(prior, schemes[schemes.index.get_level_values("arm") != "D4"])
    assert len(schemes) == 16800 and schemes.index.is_unique and schemes.length.eq(20).all()
    refs = json.loads((HERE.parent / "full_source_C_20261202/results/receipts.json").read_text())
    assert all(digest(OUT / f"seed_{i}.pt") == h for i, h in refs["checkpoint_sha256"].items())
    assert digest(D / "04_calibrate.py") == "918f205bc7492dc2c59b31e0e1e959e7bfa550e6edd969c72c4c32fdf21d0a4b"
    for name in ["05_validity.py", "11_kmeans3_perclass.py"]:
        assert (D / name).read_text() == dblob("scripts/" + name).decode().replace("\r\n", "\n")
    paths = [ASSETS / "replay_index.csv.gz", DATA / "index.csv", DATA / "eeg_std.npy", DATA / "eog_std.npy",
             D / "04_calibrate.py", D / "dev50_records.txt", OUT / "selections.csv"]
    paths += [ASSETS / f"base_models/base/roster_{r:02}.pt" for r in ROSTERS]
    paths += [FEATURES / f"{rec}.npz" for rec in data]
    receipt = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    receipt.update(checkpoints=refs["checkpoint_sha256"], d_selection_sha256=hashlib.sha256(
        dblob("results/kmeans3_perclass/selections.csv")).hexdigest())
    label_archive = pd.read_csv(io.BytesIO(dblob("results/kmeans3_perclass/label_counts.csv")))
    label_archive = label_archive[label_archive.arm.isin(["D2", "D3", "D4"])].reset_index(drop=True)
    label_rows = []
    discrepancies = []
    assert digest(OUT / "raw_rebuilt.npz") == refs["raw_sha256"]
    for r in ROSTERS:
        base = torch.load(ASSETS / f"base_models/base/roster_{r:02}.pt", weights_only=False)
        for j, (rec, (x, y, lo)) in enumerate(data.items()):
            n = len(y)
            assert y.min() >= 0 and y.max() < 5
            cuts = [0, n // 3, 2*n // 3, n]
            thirds = [[np.arange(s,s+20) for s in range(a,b-19,5)] for a,b in zip(cuts,cuts[1:])]
            z = V.l2((x[np.arange(lo,lo+n)] - np.asarray(base["mean"],np.float32)) / np.asarray(base["std"],np.float32))
            c = V.l2(DR.KMeans(5,init="k-means++",n_init=10,random_state=0).fit(z).cluster_centers_)
            centers = DR.greedy(thirds, lambda ids: DR.union_km(c,z,ids))[1]
            cover = DR.greedy(thirds, lambda ids: DR.union_cov(z,ids,n))[1]
            rng = np.random.default_rng(np.random.SeedSequence([20261201,7,r,j]))
            check = [("D3",0,cover),("D4",0,centers)] + [
                ("D2",i,[t[rng.integers(len(t))][0] for t in thirds]) for i in range(40)]
            archive_order = [check[0], check[1], *check[2:]]
            for arm,i,starts in archive_order:
                frozen = schemes.at[(r,rec,arm,i),"starts"]
                if frozen != ";".join(str(s+lo) for s in starts):
                    assert arm == "D4", (r,rec,arm,i)
                    discrepancies.append([r,rec,frozen,";".join(str(s+lo) for s in starts)])
                blocks = [np.arange(int(s)-lo,int(s)-lo+20) for s in frozen.split(";")]
                assert all(any(np.array_equal(block,candidate) for candidate in third)
                           for block,third in zip(blocks,thirds,strict=True))
                label_rows.append([r,rec,arm,*np.bincount(y[np.concatenate(blocks)],minlength=5)])
        print("audited roster",r,flush=True)
    pd.testing.assert_frame_equal(label_archive, pd.DataFrame(label_rows,columns=label_archive.columns))
    receipt["d4_regeneration_discrepancies"] = discrepancies
    print("D4 local regeneration mismatches",len(discrepancies),flush=True)
    (HERE / "inputs.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    audit()
