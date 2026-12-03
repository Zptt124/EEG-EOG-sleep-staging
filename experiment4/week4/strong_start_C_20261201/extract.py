"""Extract the two locked inputs using D's HMC reader and W4 backbone."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

PILOT = Path(__file__).resolve().parent.parent / "selfcal_pilot_D_20261201" / "scripts"
SPLIT_SHA = "1420db02a89907c0bf4ca66316718b711b0fcb682d61d96965ffb9a96423c10f"
CKPT_SHA = "21c8514ea7761ef383d70b3e26ac19ea33ad0e7ccacfe690812ad359b0118e5b"


def read_pilot(src):
    sys.path.insert(0, str(src))
    # The pilot uses an absolute W4 source path. Adapt that path only.
    path = PILOT / "02_extract_hmc_tma.py"
    code = path.read_text(encoding="utf-8").replace(
        'SRC = Path.home() / "sleep_project/week4/exp_d_pretrain/src"', "SRC = W4_SOURCE"
    )
    scope = {"__name__": "pilot_extract", "W4_SOURCE": src}
    exec(compile(code, str(path), "exec"), scope)
    return scope


def channel_span(epochs):
    p05, p95 = np.percentile(epochs, [5, 95], axis=-1)
    span = np.median(p95 - p05, axis=0)
    if not np.isfinite(span).all() or (span <= 0).any():
        raise ValueError(f"Invalid channel span: {span}")
    return span


def cached_raw(cache, hmc, record, length, sha):
    path = cache / f"{record}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    expected = receipt["provenance"]
    if (expected["checkpoint"] != CKPT_SHA
            or expected["psg"] != sha(hmc / f"{record}.edf")
            or expected["annotations"] != sha(hmc / f"{record}_sleepscoring.edf")
            or receipt["features_sha256"] != sha(path)):
        raise ValueError(f"{record}: raw feature provenance mismatch")
    with np.load(path, allow_pickle=False) as data:
        x = data["x"]
    if x.shape != (length, 384) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"{record}: invalid cached raw features")
    return x


def main():
    parser = argparse.ArgumentParser()
    for key in ("src", "split", "sleep-edf", "checkpoint", "hmc", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument('--raw-cache', type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--records", help="Comma-separated subset for a smoke run")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pilot = read_pilot(args.src)
    common, extractor = pilot["C"], pilot["X"]
    if common.sha256_file(args.split) != SPLIT_SHA:
        raise ValueError("Unexpected source split manifest")
    if common.sha256_file(args.checkpoint) != CKPT_SHA:
        raise ValueError("Unexpected extraction checkpoint")
    source = sorted(
        record for row in common.read_csv(args.split) if row["split"] == "train"
        for record in row["record_ids"].split(";") if record
    )
    if len(source) != 106 or len(set(source)) != 106:
        raise ValueError(f"Expected 106 distinct train records, found {len(source)}")
    metadata = args.out / "source_reference.json"
    if metadata.exists():
        reference = np.asarray(json.loads(metadata.read_text())["reference_uv"])
    else:
        spans = []
        for record in source:
            with np.load(args.sleep_edf / f"{record}.npz", allow_pickle=False) as data:
                spans.append(channel_span(data["signal"]))
        reference = np.median(spans, axis=0)
        metadata.write_text(json.dumps({"split_sha256": SPLIT_SHA, "records": source,
                                        "reference_uv": reference.tolist()}, indent=2))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, _, _ = extractor.load_model(args.checkpoint, "ema_model")
    model = model.cuda()
    columns = slice(9 * model.d_model, 12 * model.d_model)

    def features(epochs):
        output = []
        for channel in range(2):
            transformed = common.transform_uv(epochs[:, channel])
            chunks = []
            for start in range(0, len(transformed), args.batch):
                x = torch.from_numpy(transformed[start:start + args.batch, None]).cuda()
                act, _ = extractor.gate_activations(model, x, channel, extractor.DIFFUSION_T)
                pooled, _ = extractor.pooled(act, 1)
                chunks.append(pooled[:, columns].cpu().numpy())
            output.append(np.concatenate(chunks))
        return np.concatenate(output, axis=1).astype(np.float32)

    roster = (PILOT / "dev50_records.txt").read_text().split()
    records = args.records.split(",") if args.records else roster
    if not set(records) <= set(roster):
        raise ValueError("Record list outside HMC dev50")
    for record in records:
        dest = args.out / f"{record}.npz"
        if dest.exists():
            continue
        waveform, labels, window = pilot["load_hmc"](args.hmc, record)
        epochs = waveform.reshape(2, len(labels), 3000).transpose(1, 0, 2)
        target = channel_span(epochs[slice(*window)])
        factor = reference / target
        raw = (cached_raw(args.raw_cache, args.hmc, record, len(labels), common.sha256_file)
               if args.raw_cache else features(epochs.astype(np.float32)))
        scaled = features((epochs * factor[None, :, None]).astype(np.float32))
        temp = dest.with_suffix(".partial.npz")
        np.savez(temp, raw=raw, scaled=scaled, labels=labels, window=window,
                 target_uv=target, factor=factor)
        temp.replace(dest)
        print(f"{record} window={window} EEG/EOG factors={factor.tolist()}", flush=True)


if __name__ == "__main__":
    main()
