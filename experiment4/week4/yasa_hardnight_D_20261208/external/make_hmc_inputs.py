"""D（12-08）：把 HMC-50 开发集整理成 run_external.py 的输入格式，用来验证外部包能复现开发集正式结果。

每晚输出 <record>.npz：评分窗口内的 proba（W,N1,N2,N3,REM）、pred、y。窗口与开发集各轮相同。
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-npz", required=True, help="HMC 开发集特征文件（含 <rec>_y、<rec>_win）")
    ap.add_argument("--proba-dir", required=True, help="YASA 概率目录（hmc/<rec>.npz）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = np.load(a.raw_npz, allow_pickle=False)
    recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    for rec in recs:
        y, (w0, w1) = Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
        with np.load(Path(a.proba_dir) / "hmc" / f"{rec}.npz") as q:
            np.savez(out / f"{rec}.npz", proba=q["proba"][w0:w1], pred=q["pred"][w0:w1], y=y[w0:w1])
    print(f"wrote {len(recs)} nights", flush=True)


if __name__ == "__main__":
    main()
