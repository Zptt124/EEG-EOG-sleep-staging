"""实验A 整夜锚点周：独立交叉核对（不导入构建脚本的几何函数）。

1) 与 C 锁定的 recording_metadata.csv（74 条记录）逐条核对窗口。
2) 独立重推导全部候选块状态与掩码几何，与交付表逐行对照。
3) 连接键唯一性、窗口包含、调试人员规则、隔离性等不变量。

用法：
python scripts/53_a_w4_anchor_crosscheck.py \
  --xls D:/anchor_inputs/source/SC-subjects.xls \
  --index cache/w1_temporal/w6_d_main30k_l10_12_v01/W6_D_main30k_l10_12_v01/index.csv \
  --plan experimentA/w4_anchor_20261130
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from math import ceil, floor
from pathlib import Path

import xlrd

K_RADIUS = 1
BLOCK = 60
STEP = 10
WINDOW_HOURS = 9
RESERVE_EPOCHS = 40
THIRDS = 3
XLS_SHA = "93d65494096d375ee302f1ce3a0506575b17a918b93d7cdaa5a2b32727366080"
DEV8 = ("SC406", "SC409", "SC442", "SC448", "SC462", "SC471", "SC475", "SC480")
PRETRAIN_EVAL8 = ("SC402", "SC417", "SC418", "SC427", "SC429", "SC430", "SC456", "SC465")


def sha256(path):
    import hashlib
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parse_lights(xls_path):
    sheet = xlrd.open_workbook(xls_path).sheet_by_index(0)
    assert sheet.row_values(0)[4] == "LightsOff"
    lights = {}
    for s, n, _, _, t in map(sheet.row_values, range(1, sheet.nrows)):
        if isinstance(t, float) and 0 <= t < 1:
            lights[int(s), int(n)] = round(t * 86400)
    return lights


def header_info(psg_file, cache_dir):
    data = (cache_dir / psg_file).read_bytes()
    h, m, s = map(int, data[176:184].decode("ascii").split("."))
    start = 3600 * h + 60 * m + s
    duration = int(data[236:244]) * float(data[244:252])
    return start, int(duration)


def window_of(record, subject, night, psg_file, lights, header_cache):
    marker = lights.get((int(record[3:5]), night))
    if marker is None:
        return None, "no_lights_off"
    try:
        start, duration = header_info(psg_file, header_cache)
    except (OSError, RuntimeError):
        return None, "header_unreadable"
    if duration <= 0:
        return None, "invalid_duration"
    offset = (marker - start) % 86400
    first = ceil(offset / 30)
    end = min(floor((offset + WINDOW_HOURS * 3600) / 30), floor(duration / 30))
    if end <= first:
        return None, "empty_window"
    return dict(first=first, end=end, record_end=floor(duration / 30)), None


def thirds_zones(first, end):
    total = end - first
    bounds = [first + (total * k) // THIRDS for k in range(THIRDS + 1)]
    zones = []
    for k in range(THIRDS):
        a, b = bounds[k], bounds[k + 1]
        mid = a + (b - a) // 2
        zones.append((max(mid - RESERVE_EPOCHS // 2, first), min(mid + RESERVE_EPOCHS // 2, end)))
    return bounds, zones


def k1_physical(centers, record_end):
    """物理邻段 K1（v02）：{t-1, t, t+1}，只在记录两端 [0, record_end) 夹取。"""
    out = set()
    for t in centers:
        if t < 0 or t >= record_end:
            continue
        out.update(range(max(t - K_RADIUS, 0), min(t + K_RADIUS + 1, record_end)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xls", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    a = ap.parse_args()
    assert sha256(a.xls) == XLS_SHA
    problems = []

    lights = parse_lights(a.xls)
    manifest = {r["record_id"]: r for r in read_rows(Path("manifests/dataset_manifest.csv"))}
    header_cache = Path("cache/w4_anchor/edf_headers")

    # 1) C 元数据逐条核对
    c_rows = read_rows(Path("experiment3/window_budget_c_20261128/results/recording_metadata.csv"))
    mismatches = []
    for row in c_rows:
        rec = row["record_id"]
        m = manifest[rec]
        window, reason = window_of(rec, m["subject_id"], int(m["night"]), m["psg_file"], lights, header_cache)
        if window is None:
            mismatches.append((rec, f"mine_no_window:{reason}"))
            continue
        for field, key in (("lights_off_offset_sec", None), ("first_epoch", "first"), ("duration_sec", None)):
            if key is None:
                continue
        offset = None
        # 独立重算 offset/duration 的核对字段
        start, duration = header_info(m["psg_file"], header_cache)
        offset = (lights[int(rec[3:5]), int(m["night"])] - start) % 86400
        if offset != int(float(row["lights_off_offset_sec"])):
            mismatches.append((rec, f"offset:{offset}!={row['lights_off_offset_sec']}"))
        if window["first"] != int(float(row["first_epoch"])):
            mismatches.append((rec, f"first:{window['first']}!={row['first_epoch']}"))
        if duration != int(float(row["duration_sec"])):
            mismatches.append((rec, f"duration:{duration}!={row['duration_sec']}"))
    print(f"C metadata: {len(c_rows)} records, mismatches={len(mismatches)}")
    for item in mismatches:
        print("  ", item)
        problems.append(("c_metadata", *item))

    # 2) 独立重推导交付表
    cache = defaultdict(list)
    for row in read_rows(a.index):
        cache[row["record_id"]].append(int(row["epoch_index"]))
    cache = {rec: sorted(eps) for rec, eps in cache.items()}
    anchor_rows = read_rows(Path("experiment3/window_budget_c_20261128/results/anchor_blocks.csv"))
    anchors = defaultdict(set)
    for row in anchor_rows:
        anchors[int(row["roster"]), row["record_id"]].update(
            range(int(row["first_epoch"]), int(row["first_epoch"]) + BLOCK))
    paired = {r["roster"] for r in read_rows(Path("experiment3/window_budget_c_20261128/results/paired_rosters.csv"))
              if r["paired"] == "1"}

    blocks = read_rows(a.plan / "candidate_blocks.csv")
    masks = read_rows(a.plan / "night_masks.csv")
    people = read_rows(a.plan / "people.csv")
    isolation = read_rows(a.plan / "roster_isolation.csv")
    audit = json.loads((a.plan / "audit.json").read_text(encoding="utf-8"))

    # 键唯一性
    if len(blocks) != len({(r["roster_id"], r["record_id"], r["block_id"]) for r in blocks}):
        problems.append(("keys", "candidate join key not unique"))
    if len(people) != len({r["subject_id"] for r in people}):
        problems.append(("keys", "people subject_id not unique"))
    if len(masks) != len({(r["roster_id"], r["record_id"], r["night_source"]) for r in masks}):
        problems.append(("keys", "night_masks key not unique"))

    # 逐行独立重推导候选状态
    mask_by_key = {(r["roster_id"], r["record_id"]): r for r in masks if r["roster_id"]}
    for r in blocks:
        roster, rec = r["roster_id"], r["record_id"]
        mask = mask_by_key.get((roster, rec))
        if mask is None or not mask["window_first"]:
            problems.append(("status", roster, rec, "mask missing"))
            continue
        first, end = int(mask["window_first"]), int(mask["window_end"])
        s = int(r["first_epoch"])
        e = int(r["last_epoch"])
        if not (first <= s and e < end) or e - s + 1 != BLOCK or (s - first) % STEP != 0:
            problems.append(("status", roster, rec, r["block_id"], "geometry out of window/step"))
            continue
        m = manifest[rec]
        w, _ = window_of(rec, m["subject_id"], int(m["night"]), m["psg_file"], lights, header_cache)
        record_end = w["record_end"] if w else 0
        zones = [tuple(map(int, z.split("-"))) for z in mask["reserve_zones"].split(";")]
        reserve_centers = [x for z in zones for x in range(z[0], z[1])]
        reserve_k1 = k1_physical(reserve_centers, record_end)
        expected = "valid"
        if anchors.get((int(roster), rec), set()) & set(range(s, s + BLOCK)):
            expected = "excluded_anchor_overlap"
        elif k1_physical(range(s, s + BLOCK), record_end) & reserve_k1:
            expected = "excluded_k1_reserve"
        if r["status"] != expected:
            problems.append(("status", roster, rec, r["block_id"],
                             f"status {r['status']} != re-derived {expected}"))
        if int(r["n_epochs_in_cache"]) != len(set(range(s, s + BLOCK)) & set(cache.get(rec, []))):
            problems.append(("status", roster, rec, r["block_id"], "n_epochs_in_cache wrong"))

    # 掩码几何独立重推导
    for r in masks:
        if not r["window_first"]:
            continue
        first, end = int(r["window_first"]), int(r["window_end"])
        m = manifest[r["record_id"]]
        w, _ = window_of(r["record_id"], m["subject_id"], int(m["night"]), m["psg_file"], lights, header_cache)
        if w is None or (w["first"], w["end"]) != (first, end):
            problems.append(("mask", r["record_id"], "window differs from independent derivation"))
            continue
        bounds, zones = thirds_zones(first, end)
        if r["third_bounds"] != ";".join(str(b) for b in bounds[1:-1]):
            problems.append(("mask", r["record_id"], "third bounds differ"))
        if r["reserve_zones"] != ";".join(f"{z[0]}-{z[1]}" for z in zones):
            problems.append(("mask", r["record_id"], "reserve zones differ"))
        if int(r["n_reserve_centers"]) != sum(z[1] - z[0] for z in zones):
            problems.append(("mask", r["record_id"], "n_reserve_centers differs"))
        if int(r["cache_epochs_in_window"]) != len([x for x in cache.get(r["record_id"], [])
                                                    if first <= x < end]):
            problems.append(("mask", r["record_id"], "cache_epochs_in_window differs"))

    # 调试人员规则独立复算
    pool_subjects = {r["subject_id"] for r in read_rows(a.index) if r["role"] == "pretrain_train"}
    dev16 = set(DEV8) | set(PRETRAIN_EVAL8)
    cells = defaultdict(set)
    for r in read_rows(Path("experiment3/window_budget_c_20261128/results/candidate_blocks.csv")):
        if r["paired_roster"] == "1":
            cells[r["subject_id"]].add(r["roster"])
    candidates = []
    for s in sorted(pool_subjects - dev16):
        recs = [rec for rec, m in manifest.items() if m["subject_id"] == s]
        ok = sum(1 for rec in recs
                 if window_of(rec, s, int(manifest[rec]["night"]), manifest[rec]["psg_file"],
                              lights, header_cache)[0] is not None)
        if ok >= 2:
            candidates.append((len(cells.get(s, set())), s))
    candidates.sort()
    expected_debug = [s for _, s in candidates[:4]]
    if audit["debug_subjects"] != expected_debug:
        problems.append(("debug", f"audit {audit['debug_subjects']} != re-derived {expected_debug}"))

    # 隔离性
    for r in isolation:
        if r["base_in_dev16"] != "[]" or r["new_in_dev16"] != "[]" or r["base_in_heldout"] != "[]":
            problems.append(("isolation", r["roster"], "roster people overlap evaluators/heldout"))

    # 评估者夜候选补表（v03）
    supp = read_rows(a.plan / "candidate_blocks_evaluator.csv")
    if len(supp) != len({(r["record_id"], r["block_id"]) for r in supp}):
        problems.append(("supp", "evaluator supplement key not unique"))
    supp_valid = 0
    for r in supp:
        mask = next((x for x in masks if x["record_id"] == r["record_id"]
                     and x["night_source"] == "evaluator"), None)
        if mask is None or not mask["window_first"]:
            problems.append(("supp", r["record_id"], "evaluator mask missing"))
            continue
        first, end = int(mask["window_first"]), int(mask["window_end"])
        s, e = int(r["first_epoch"]), int(r["last_epoch"])
        if not (first <= s and e < end) or e - s + 1 != BLOCK or (s - first) % STEP != 0:
            problems.append(("supp", r["record_id"], r["block_id"], "geometry out of window/step"))
            continue
        m = manifest[r["record_id"]]
        w, _ = window_of(r["record_id"], m["subject_id"], int(m["night"]), m["psg_file"], lights, header_cache)
        record_end = w["record_end"] if w else 0
        zones = [tuple(map(int, z.split("-"))) for z in mask["reserve_zones"].split(";")]
        reserve_centers = [x for z in zones for x in range(z[0], z[1])]
        expected = ("excluded_k1_reserve"
                    if k1_physical(range(s, s + BLOCK), record_end)
                    & k1_physical(reserve_centers, record_end)
                    else "valid")
        if r["status"] != expected:
            problems.append(("supp", r["record_id"], r["block_id"],
                             f"status {r['status']} != re-derived {expected}"))
        supp_valid += r["status"] == "valid"
    if supp_valid != 2240:
        problems.append(("supp", f"valid count {supp_valid} != 2240"))

    print(f"Independent re-derivation: {len(problems) - len(mismatches)} problems beyond C cross-check")
    (a.plan / "crosscheck.json").write_text(
        json.dumps(dict(c_metadata_mismatches=mismatches,
                        invariant_problems=[list(p) for p in problems if p[0] != "c_metadata"],
                        status="pass" if not problems else "fail"),
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("STATUS:", "PASS" if not problems else "FAIL")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
