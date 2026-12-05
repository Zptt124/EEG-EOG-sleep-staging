"""BayesSleepNet 散点对照轮的公共路径与工具（D，2026-12-05）。"""
import importlib.util
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent
PILOT = HOME / "sleep_project/week6/tta_pilot"
BIG = HOME / "sleep_project/week4/big"
W6 = BIG / "shared_cache/W6_D_main30k_l10_12_v01"
FEATS = BIG / "tta_pilot_feats/all/raw.npz"
REPLAY = BIG / "b_anchor_v02/replay_index.csv.gz"
ENGINE = PILOT / "vendor/04_calibrate.py"
SELECTIONS = PILOT / "out_km3/selections.csv"
OUT_BIG = BIG / "bsn_control"
ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
SEEDS = (0, 1, 2, 3, 4)

_spec = importlib.util.spec_from_file_location("v05", PILOT / "05_validity.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

# 冻结输入的 SHA-256（运行前逐一核对）
FROZEN = {
    str(W6 / "index.csv"): "1ac6de0ae3dd13ab8ce2344f45aceac7049a9571ebfd27db3776b52ce7fac19b",
    str(W6 / "eeg_std.npy"): "b7953b8f44c434e69111dfda043a1ca24d4a32acb61fa540dfd38dc8c799c928",
    str(W6 / "eog_std.npy"): "6869cb5c0beecc44c26246d85902dd338b8bba39afbe6c8a5f705130a03a13dc",
    str(FEATS): "b7ab2ac5bdb1e5717c7ae4e5fc83bd97245b91a3688515e42eb46cf9f46038dc",
    str(REPLAY): "1932233dd16fcf3068f88885587c3f911d240828410f9eab539f9fa9d1e081ba",
    str(ENGINE): "918f205bc7492dc2c59b31e0e1e959e7bfa550e6edd969c72c4c32fdf21d0a4b",
    str(SELECTIONS): "b086d1113d51e4af092e10c0948ace0ad29da34dab1c9751dca218e2adf9015e",
    str(PILOT / "05_validity.py"): "b196a9c26c89c9655b8a56cdfc3a065ffbecf46784238f19592fcf2ff5ede41e",
    str(HERE / "inputs/split_subjects.csv"): "1420db02a89907c0bf4ca66316718b711b0fcb682d61d96965ffb9a96423c10f",
    str(HERE / "inputs/people.csv"): "7a20cb8f8d4213d7206514357216fe4a835a8be988879e02ce7eb187bc301a21",
    str(HERE / "inputs/c_full_source_per_night.csv"): "bd2c870650305be6681b4942264730f8fca9d5fa183d22fcdb66787df7a82a7d",
}
