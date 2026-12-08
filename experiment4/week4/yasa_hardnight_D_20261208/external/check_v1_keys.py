"""D（12-08）：审计修订后的 summary.json 必须在 v1 的每个叶子键上与 hmc_check/summary.json 完全相同。"""
import json
import sys


def leaves(d, p=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, p + (k,))
    else:
        yield p, d


old, new = (json.load(open(f)) for f in sys.argv[1:3])
bad, n = [], 0
for p, v in leaves(old):
    n += 1
    cur = new
    for k in p:
        cur = cur.get(k) if isinstance(cur, dict) else None
    if cur != v:
        bad.append((".".join(map(str, p)), v, cur))
print(json.dumps(dict(v1_leaves=n, mismatches=len(bad), first=bad[:10]), ensure_ascii=False))
if bad:
    print("ERROR: v1 keys changed", flush=True)
    sys.exit(1)
