"""Independently reproduce the signed ISRUC start blocks and roster capacities."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


THIRDS = ("early", "middle", "late")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return sha(stream.getvalue().encode())


def quotas(capacity):
    total = sum(capacity)
    if total < 10 or min(capacity) < 1:
        return None
    shares = [divmod(10 * n, total) for n in capacity]
    q = [integer for integer, _ in shares]
    for i in sorted(range(3), key=lambda i: (-shares[i][1], i))[:10 - sum(q)]:
        q[i] += 1
    for i in range(3):
        if q[i] == 0:
            j = max((j for j in range(3) if q[j] > 1), key=lambda j: (q[j] * total - 10 * capacity[j], -j))
            q[i], q[j] = 1, q[j] - 1
    assert sum(q) == 10 and all(1 <= x <= n for x, n in zip(q, capacity))
    return q


def blocks_by_person(release, candidates, contents):
    with ExitStack() as stack:
        members = {}
        for path in sorted(release.glob("ISRUC_I_npz_*.zip")):
            archive = stack.enter_context(ZipFile(path))
            for member in archive.namelist():
                members[member.removeprefix("./")] = archive, member
        grids, eligible = {}, {}
        for person in candidates:
            key = f"npz/ISRUC_I_{person:03d}.npz"
            archive, member = members[key]
            payload = archive.read(member)
            assert sha(payload) == contents[key]
            with np.load(io.BytesIO(payload), allow_pickle=False) as night:
                label = night["labels"]
                start, stop = int(night["lights_off_epoch"]), int(night["lights_on_epoch"])
                end = min(stop, len(night["epoch_index"]), start + 1080)
            starts = range(start, end - 59, 60)
            grids[person] = {s: (s - start) // 360 for s in starts}
            eligible[person] = [s for s in starts if np.isin(label[s:s + 60], range(5)).all()]
    return grids, eligible


def choose_anchors(person, proposal, all_blocks, allowed_starts):
    by_third = [[s for s in allowed_starts if all_blocks[s] == i] for i in range(3)]
    if not all(by_third[:2]) or len(allowed_starts) < 4:
        return None
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026112903, proposal, person])))
    chosen = [options[int(generator.integers(len(options)))] for options in by_third if options]
    remaining = [s for s in allowed_starts if s not in chosen]
    while len(chosen) < 4:
        chosen.append(remaining.pop(int(generator.integers(len(remaining)))))
    return sorted(chosen)


def reproduce(candidates, grid, eligible):
    generator = np.random.Generator(np.random.PCG64(2026112902))
    rosters, anchors, seen = [], [], set()
    all_blocks = {(person, start): third for person in candidates for start, third in grid[person].items()}
    for proposal in range(1, 10001):
        people = tuple(sorted(int(person) for person in generator.choice(candidates, 5, replace=False)))
        if people in seen:
            continue
        seen.add(people)
        selected = [choose_anchors(person, proposal, grid[person], eligible[person]) for person in people]
        if any(starts is None for starts in selected):
            continue
        used = {(person, start) for person, starts in zip(people, selected) for start in starts}
        spare = Counter(third for key, third in all_blocks.items() if key not in used)
        new = Counter(third for (person, _), third in all_blocks.items() if person not in people)
        capacity = [spare[i] for i in range(3)]
        q = quotas(capacity)
        if q is None:
            continue
        picked = Counter(all_blocks[key] for key in used)
        no = len(rosters) + 1
        fields = {
            "n": capacity,
            "orig_remaining": [spare[i] - new[i] for i in range(3)],
            "new": [new[i] for i in range(3)],
            "q": q,
            "new_shortfall": [max(0, q[i] - new[i]) for i in range(3)],
            "anchor": [picked[i] for i in range(3)],
        }
        rosters.append(dict(roster_no=no, proposal_t=proposal, persons=" ".join(map(str, people)),
                            **{f"{name}_{third}": v for name, values in fields.items()
                               for third, v in zip(THIRDS, values)}))
        anchors.extend(dict(roster_no=no, subject_id=person, record_id=f"ISRUC_I_{person:03d}",
                            start_epoch=start, third=THIRDS[all_blocks[(person, start)]])
                       for person, start in sorted(used))
        if no == 26:
            return rosters, anchors, proposal
    raise ValueError("Fewer than 26 feasible rosters with the locked seeds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "signoff", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    assert quotas([36, 24, 20]) == [5, 3, 2] and quotas([60, 39, 1]) == [6, 3, 1]
    assert quotas([60, 39, 0]) is None
    signoff_bytes = args.signoff.read_bytes()
    signed = json.loads(signoff_bytes)
    main_plan = signed["main_analysis"]
    sums = (args.release / "SHA256SUMS.txt").read_bytes()
    assert sha(sums) == signed["data_release"]["package_index_sha256"]
    contents = {name.removeprefix("./"): value for value, name in
                (line.split(maxsplit=1) for line in sums.decode().splitlines())}
    candidates = main_plan["candidate_pool_ids"]
    grid, eligible = blocks_by_person(args.release, candidates, contents)
    rosters, anchors, proposals = reproduce(candidates, grid, eligible)
    evidence = dict(rosters_sha256=digest_csv(rosters), anchor_blocks_sha256=digest_csv(anchors))
    assert all(value == main_plan["rosters"][key] for key, value in evidence.items()), evidence
    report = dict(match=True, rosters=len(rosters), anchor_blocks=len(anchors), proposals=proposals,
                  signoff_sha256=sha(signoff_bytes), **evidence)
    args.out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report))


if __name__ == "__main__":
    main()
