"""D：选块补强轮的 BiGRU K1 拟合（C 版 train_bigru.py 的 validate / fit / infer，配置与正式运行相同）。

--seed 指定 head seed（正式 0；V/R 敏感性 1、2），--strategies 只拟合指定策略的单元。每个结果记录输入 SHA-256、
种子和代码散列；输出格式与正式结果相同，文件名 <名单>_<重复>_<策略>_k1_seed<种子>.npz，已存在则跳过（可续跑）。
本轮签出前只拟合、不计算任何比较。
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for n in ("c-src", "input", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--strategies", nargs="+", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.c_src))
    import train_bigru as tb
    dev = tb.configure("cuda")
    data_sha, code_sha = sha(a.input), sha(a.c_src / "train_bigru.py")
    z = np.load(a.input, allow_pickle=False)
    data = {k: z[k] for k in z.files if k != "old_eval_windows"}
    radius = tb.validate(data)
    span = slice(radius - 1, radius + 2)
    a.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in range(len(data["unit_mask"])):
        ro, dr, st = int(data["roster"][i]), int(data["draw"][i]), str(data["strategy"][i])
        if st not in a.strategies:
            continue
        path = a.out / f"{ro:02d}_{dr:02d}_{st}_k1_seed{a.seed}.npz"
        n += 1
        if path.exists():
            continue
        sup = data["unit_mask"][i][data["unit_mask"][i] >= 0]
        model, mean, std = tb.fit(data["x"][data["train_windows"][sup, span]], data["train_y"][sup], a.seed, False, dev)
        pred, pr = tb.infer(model, mean, std, data["x"], data["eval_windows"][:, span], dev)
        counts = np.bincount(data["subject_index"] * 25 + data["truth"] * 5 + pred, minlength=400).reshape(16, 5, 5)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pred=pred, probabilities=pr, counts=counts, roster=ro, draw=dr, strategy=st, k=1,
                            seed=a.seed, balanced=False, input_sha256=data_sha, train_bigru_sha256=code_sha)
        tmp.replace(path)
        print(f"{path.stem} done", flush=True)
    print(f"FITS DONE | seed {a.seed} | {n} units | strategies {a.strategies}", flush=True)


if __name__ == "__main__":
    main()
