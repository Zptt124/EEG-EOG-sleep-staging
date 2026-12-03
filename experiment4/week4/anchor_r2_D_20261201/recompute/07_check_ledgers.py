"""D：核对 C 正式训练记录（每份名单 8 人、共享块键、各臂伪标签来源与数量、量匹配口径）。
对照 B 锁定的 rosters.csv、random_draws.csv.gz（repeat 0–9）、selection_keys.csv、candidates.csv、pseudo_block_counts.csv.gz。"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PS = ["pseudo_W", "pseudo_N1", "pseudo_N2", "pseudo_N3", "pseudo_REM"]


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledgers", required=True)
    ap.add_argument("--b-results", required=True)
    ap.add_argument("--matched-pairs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B = Path(a.b_results)
    rosters = pd.read_csv(B / "rosters.csv")
    draws = pd.read_csv(B / "random_draws.csv.gz")
    keys = pd.read_csv(B / "selection_keys.csv")
    cand = pd.read_csv(B / "candidates.csv").set_index(["record_id", "block_id"])
    pbc = pd.read_csv(B / "pseudo_block_counts.csv.gz").set_index(["roster", "record_id", "block_id"])
    mp = pd.read_csv(a.matched_pairs)
    L = pd.concat([pd.read_csv(f) for f in sorted(Path(a.ledgers).glob("*.csv"))], ignore_index=True)
    L["n_pseudo"] = L[PS].sum(1)
    issues = []

    def bad(msg):
        issues.append(msg)

    for r, g in L.groupby("roster"):
        recs = set(rosters.loc[rosters.roster == r, "record_id"])
        for task, t in g.groupby("task"):
            if set(t.record_id) != recs or len(t) != 8:
                bad(f"r{r} {task}: records differ from B roster")
        tk = keys[keys.roster == r].set_index("record_id")
        for task, t in g.groupby("task"):
            t = t.set_index("record_id")
            if task in ("C", "D"):
                exp = tk.coverage_block
            elif task == "E":
                exp = tk.entropy_block
            elif task[0] in "AB" or task[:2] in ("MB", "MD"):
                if task[:2] == "MD":
                    exp = tk.coverage_block
                else:
                    k = int(task.lstrip("ABM"))
                    exp = draws[(draws.roster == r) & (draws.repeat == k)].set_index("record_id").block_id
            else:
                bad(f"r{r}: unknown task {task}")
                continue
            if not (t.block_id == exp.reindex(t.index)).all():
                bad(f"r{r} {task}: block keys differ from B lock")
            for rec, row in t.iterrows():
                c = cand.loc[(rec, row.block_id)]
                if (row.start_epoch, row.stop_epoch) != (c.start_epoch, c.stop_epoch) or not c.legal:
                    bad(f"r{r} {task} {rec}: block bounds or legality differ")
                if row.truth_centres > 60:
                    bad(f"r{r} {task} {rec}: >60 truth centres")
            if (t.pseudo_N1 != 0).any():
                bad(f"r{r} {task}: N1 pseudo labels present")
            if task in ("C",) or task.startswith("A"):
                if (t.n_pseudo != 0).any():
                    bad(f"r{r} {task}: truth-only arm has pseudo labels")
            if task in ("D", "E") or (task.startswith("B")):
                for rec, row in t.iterrows():
                    p = pbc.loc[(r, rec, row.block_id)]
                    if [row[c] for c in PS] != [p.n_W, p.n_N1, p.n_N2, p.n_N3, p.n_REM]:
                        bad(f"r{r} {task} {rec}: pseudo counts differ from B pseudo_block_counts")
        # 量匹配：每位新增被试，MB_k 与 MD_k 的接纳量 = min(B_k, D)
        d = g[g.task == "D"].set_index("record_id").n_pseudo
        for m in mp[mp.roster == r].itertuples():
            b = g[g.task == f"B{m.repeat}"].set_index("record_id").n_pseudo
            target = pd.concat([b, d], axis=1).min(1)
            mb = g[g.task == m.matched_B].set_index("record_id").n_pseudo
            md = g[g.task == m.matched_D].set_index("record_id").n_pseudo
            if not (mb.reindex(target.index) == target).all() or not (md.reindex(target.index) == target).all():
                bad(f"r{r} repeat {m.repeat}: matched counts differ from per-subject min(B, D)")
            if m.matched_D == "D" and not (d <= b.reindex(d.index)).all():
                bad(f"r{r} repeat {m.repeat}: D reused but D > B for some subject")
            if m.n_pseudo != int(target.sum()):
                bad(f"r{r} repeat {m.repeat}: matched_pairs n_pseudo {m.n_pseudo} != {int(target.sum())}")

    rel = (L[L.task == "D"].n_pseudo.sum() / (L[L.task.str.match(r"^B\d$")].n_pseudo.sum() / 10)) - 1
    summ = dict(rosters=int(L.roster.nunique()), ledger_rows=len(L), tasks_per_roster=int(L.groupby("roster").task.nunique().min()),
                issues=len(issues), first_issues=issues[:10], D_vs_B_relative_accepted=float(rel))
    Path(a.out).write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
