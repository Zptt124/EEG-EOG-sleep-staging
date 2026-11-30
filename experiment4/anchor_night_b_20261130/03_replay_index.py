"""Fixed source-domain replay index per roster and update step.

For every roster and every update step t < MAX_STEPS, draw PER_STAGE centres
with replacement from each stage present among that roster's scorable anchor
centres (equal amount per present stage). Missing stages are registered and
never drawn. The same index is used for every block and every configuration,
so trial blocks differ only in their target labels.

Output: outputs/replay/replay_index.csv.gz
  roster, step, slot, stage, record_id, epoch_index, anchor_pos, seed
plus replay_meta.json (seed rule, per-stage counts, missing stages).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import OUT, STAGES  # noqa: E402

MAX_STEPS, PER_STAGE, BASE_SEED = 300, 16, 20261130


def build(base):
    y = np.asarray(base["anchor_y"])
    keys = base["anchor_keys"]
    seed = BASE_SEED + int(base["roster"])
    rng = np.random.Generator(np.random.PCG64(seed))
    present = [s for s in range(5) if (y == s).any()]
    pools = {s: np.flatnonzero(y == s) for s in present}
    rows = []
    for t in range(MAX_STEPS):
        slot = 0
        for s in present:
            for p in rng.choice(pools[s], size=PER_STAGE, replace=True):
                rows.append((int(base["roster"]), t, slot, s, keys[p][0], int(keys[p][1]), int(p), seed))
                slot += 1
    missing = [STAGES[s] for s in range(5) if s not in present]
    return rows, seed, missing


def main():
    out = OUT / "replay"
    out.mkdir(parents=True, exist_ok=True)
    rows, meta = [], {"max_steps": MAX_STEPS, "per_stage_per_step": PER_STAGE,
                      "sampling": "equal count per present stage, uniform with replacement within stage",
                      "seed_rule": f"PCG64({BASE_SEED} + roster)", "rosters": {}}
    for f in sorted((OUT / "base").glob("roster_*.pt")):
        base = torch.load(f, weights_only=False)
        r, seed, missing = build(base)
        rows += r
        meta["rosters"][int(base["roster"])] = {"seed": seed, "missing_stages": missing,
                                                "batch_per_step": PER_STAGE * (5 - len(missing))}
    df = pd.DataFrame(rows, columns=["roster", "step", "slot", "stage", "record_id", "epoch_index",
                                     "anchor_pos", "seed"])
    df.to_csv(out / "replay_index.csv.gz", index=False)
    (out / "replay_meta.json").write_text(json.dumps(meta, indent=2))
    print(len(df), "rows;", sum(bool(v["missing_stages"]) for v in meta["rosters"].values()),
          "rosters with missing stages")


if __name__ == "__main__":
    main()
