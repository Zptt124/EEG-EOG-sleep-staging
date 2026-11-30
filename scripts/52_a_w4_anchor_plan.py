"""实验A 整夜锚点周：名单、候选块与评分掩码构建与锁定。

任务书《整夜锚点实验_四人工作安排》A 线：
- 核对 16 名开发评估者、各名单起点人员并集及候选调试人员；
- 按 SC-subjects.xls LightsOff 对齐夜间窗口（关灯后首个完整 epoch 起，最多 9 小时，
  截于记录末尾），生成步长 5 分钟的连续 30 分钟候选块；
- 评分区 = 夜间三等分后各取中点附近连续 20 分钟；候选中心与预留中心的 K1 输入集合无交集；
- 跨午夜沿 PSG 时间轴换算；记录 LightsOff 缺失、索引无法对齐、候选不足两个的夜及原因；
- 登记 HMC / SHHS 审计范围与待查事项。

用法：
python scripts/52_a_w4_anchor_plan.py \
  --xls D:/anchor_inputs/source/SC-subjects.xls \
  --index cache/w1_temporal/w6_d_main30k_l10_12_v01/W6_D_main30k_l10_12_v01/index.csv \
  --out experimentA/w4_anchor_20261130
"""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter, defaultdict
from math import ceil, floor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

K_RADIUS = 1            # K1 = 中心及前后各 1 段（3 段输入）；依据 C/D 联合实验 k1_neighbors.csv（prev/next=±1）
K1_POLICY = "physical"  # v02（B 复核后定）：物理邻段，中心读 c-1/c/c+1，只在记录两端夹取；
                        # 不按特征缓存段断开（评估区在缓存范围外时旧规则 K1 为空，漏检直接重叠）
BLOCK = 60              # 候选块 30 分钟 = 60 段
STEP = 10               # 候选起点步长 5 分钟 = 10 段
WINDOW_HOURS = 9
RESERVE_EPOCHS = 40     # 评分区 20 分钟
THIRDS = 3
XLS_SHA = "93d65494096d375ee302f1ce3a0506575b17a918b93d7cdaa5a2b32727366080"
BASES = ("https://physionet.org/files/sleep-edfx/1.0.0/",
         "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/")
HEADER_CACHE = Path("cache/w4_anchor/edf_headers")
DEV8 = ("SC406", "SC409", "SC442", "SC448", "SC462", "SC471", "SC475", "SC480")
PRETRAIN_EVAL8 = ("SC402", "SC417", "SC418", "SC427", "SC429", "SC430", "SC456", "SC465")
N_DEBUG = 4


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def parse_lights(xls_path):
    import xlrd
    sheet = xlrd.open_workbook(xls_path).sheet_by_index(0)
    if sheet.row_values(0)[4] != "LightsOff":
        raise ValueError("Unexpected spreadsheet columns")
    lights = {}
    for s, n, _, _, t in map(sheet.row_values, range(1, sheet.nrows)):
        if isinstance(t, float) and 0 <= t < 1:
            lights[int(s), int(n)] = round(t * 86400)
    return lights


def read_header(psg_file):
    """EDF 起始时刻（秒）与时长（秒），来自 EDF 头；本地缓存避免重复下载。"""
    cache = HEADER_CACHE / psg_file
    if cache.exists():
        data = cache.read_bytes()
    else:
        HEADER_CACHE.mkdir(parents=True, exist_ok=True)
        data = None
        for base in BASES * 2:
            try:
                request = Request(base + "sleep-cassette/" + psg_file, headers={"Range": "bytes=0-1023"})
                with urlopen(request, timeout=30) as response:
                    data = response.read(1024)
                if len(data) < 256:
                    raise ValueError("Short EDF header")
                break
            except (OSError, ValueError):
                continue
        if data is None:
            raise RuntimeError(f"Cannot read header of {psg_file}")
        cache.write_bytes(data)
    h, m, s = map(int, data[176:184].decode("ascii").split("."))
    start = 3600 * h + 60 * m + s
    duration = int(data[236:244]) * float(data[244:252])
    return start, int(duration)


def record_window(subject, night, record, psg_file, lights):
    """夜间窗口 [first, end)：关灯后首个完整 epoch 起，最多 9 小时，截于记录末尾。"""
    marker = lights.get((int(record[3:5]), night))
    if marker is None:
        return None, "no_lights_off"
    try:
        start, duration = read_header(psg_file)
    except RuntimeError:
        return None, "header_unreadable"
    if duration <= 0:
        return None, "invalid_duration"
    offset = (marker - start) % 86400
    first = ceil(offset / 30)
    end = min(floor((offset + WINDOW_HOURS * 3600) / 30), floor(duration / 30))
    if end <= first:
        return None, "empty_window"
    return dict(subject_id=subject, record_id=record, night=night, psg_file=psg_file,
                edf_start_sec=start, duration_sec=duration, lights_off_sec=marker,
                lights_off_offset_sec=offset, first_epoch=first, end_epoch=end,
                record_end_epoch=floor(duration / 30)), None


def thirds_and_zones(first, end):
    """夜间三等分；评分区 = 每个三分段中点附近的连续 20 分钟（40 段），左闭右开。"""
    total = end - first
    bounds = [first + (total * k) // THIRDS for k in range(THIRDS + 1)]
    zones = []
    for k in range(THIRDS):
        a, b = bounds[k], bounds[k + 1]
        mid = a + (b - a) // 2
        zones.append((max(mid - RESERVE_EPOCHS // 2, first), min(mid + RESERVE_EPOCHS // 2, end)))
    return bounds, zones


def contiguous_runs(epochs):
    """物理连续段（按缺口断开）。v02 的 K1 已不用此口径，保留供参考。"""
    runs = []
    for e in sorted(epochs):
        if runs and e == runs[-1][1]:
            runs[-1][1] = e + 1
        else:
            runs.append([e, e + 1])
    return [(a, b) for a, b in runs]


def k1_input_physical(centers, record_end):
    """K1 输入集合（物理邻段口径，v02）：每个中心取 {t-1, t, t+1}，只在记录两端
    [0, record_end) 夹取。不按特征缓存段断开——评估区落在缓存范围外时也能算出 K1。"""
    result = set()
    for t in centers:
        if t < 0 or t >= record_end:
            continue
        result.update(range(max(t - K_RADIUS, 0), min(t + K_RADIUS + 1, record_end)))
    return result


def k1_input_v01(centers, runs, window):
    """v01 特征连续段口径的 K1（保留用于计算"新排除"清单与旧新差异）。"""
    result = set()
    for t in centers:
        if t < window[0] or t >= window[1]:
            continue
        for run_start, run_end in runs:
            if run_start <= t < run_end:
                lo = max(t - K_RADIUS, run_start, window[0])
                hi = min(t + K_RADIUS + 1, run_end, window[1])
                result.update(range(lo, hi))
                break
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xls", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if sha256(a.xls) != XLS_SHA:
        raise ValueError("SC-subjects.xls checksum mismatch")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    lights = parse_lights(a.xls)
    manifest = {r["record_id"]: r for r in read_rows(Path("manifests/dataset_manifest.csv"))}

    # 特征缓存：每记录可用物理 epoch 列表
    cache = defaultdict(list)
    for row in read_rows(a.index):
        cache[row["record_id"]].append(int(row["epoch_index"]))
    cache = {rec: sorted(eps) for rec, eps in cache.items()}

    # 名单：26 份关灯窗口可配对名单 + 起点块 + 候选夜单元
    roster_status = {r["roster"]: r for r in read_rows(
        Path("experiment3/window_budget_c_20261128/results/paired_rosters.csv"))}
    paired_rosters = sorted(int(r) for r, s in roster_status.items() if s["paired"] == "1")
    anchors = defaultdict(set)
    for row in read_rows(Path("experiment3/window_budget_c_20261128/results/anchor_blocks.csv")):
        anchors[int(row["roster"]), row["record_id"]].update(
            range(int(row["first_epoch"]), int(row["first_epoch"]) + BLOCK))
    cells = defaultdict(set)
    for row in read_rows(Path("experiment3/window_budget_c_20261128/results/candidate_blocks.csv")):
        if row["paired_roster"] == "1":
            cells[int(row["roster"])].add((row["arm"], row["subject_id"], row["record_id"]))

    roster_people = {}
    for roster in paired_rosters:
        base = {s for arm, s, _ in cells[roster] if arm in ("deepen", "other_night")}
        new = {s for arm, s, _ in cells[roster] if arm == "add_people"}
        roster_people[roster] = {"base": base, "new": new}
    base_union = set().union(*(v["base"] for v in roster_people.values()))
    new_union = set().union(*(v["new"] for v in roster_people.values()))
    heldout = {"SC414", "SC416", "SC431", "SC450", "SC457", "SC463", "SC467", "SC477"}
    dev16 = set(DEV8) | set(PRETRAIN_EVAL8)

    # 候选调试人员：训练池内、排除 16 评估者、至少 2 个有窗夜，
    # 按（名单出现次数最少, 编号）取前 4，最大化逐名单可用性；
    # 与名单人员的隔离按逐名单口径给出（严格全隔离若可行则登记其人数）
    pool_subjects = sorted({r["subject_id"] for r in read_rows(a.index) if r["role"] == "pretrain_train"})
    roster_appearances = defaultdict(set)
    for roster in paired_rosters:
        for arm, subject, _ in cells[roster]:
            roster_appearances[subject].add(roster)
    debug_pool = []
    for s in pool_subjects:
        if s in dev16:
            continue
        recs = [rec for rec, m in manifest.items() if m["subject_id"] == s]
        ok = 0
        for rec in recs:
            mm = manifest[rec]
            window, _ = record_window(s, int(mm["night"]), rec, mm["psg_file"], lights)
            ok += window is not None
        if ok >= 2:
            debug_pool.append(s)
    debug_pool.sort(key=lambda s: (len(roster_appearances.get(s, set())), s))
    debug_subjects = debug_pool[:N_DEBUG]
    strict_pool = [s for s in debug_pool if s not in base_union and s not in new_union and s not in heldout]
    strict_debug = strict_pool[:N_DEBUG]

    # 全部涉夜记录：候选夜（15 单元/名单）+ 评估者夜 + 调试夜 + heldout 夜（仅计合格夜数用）
    evaluator_records = [rec for s in sorted(dev16) for rec, m in manifest.items() if m["subject_id"] == s]
    debug_records = [rec for s in debug_subjects for rec, m in manifest.items() if m["subject_id"] == s]
    heldout_records = [rec for s in sorted(heldout) for rec, m in manifest.items() if m["subject_id"] == s]
    all_records = {rec for roster in paired_rosters for _, _, rec in cells[roster]}
    all_records |= set(evaluator_records) | set(debug_records) | set(heldout_records)

    windows, window_reasons = {}, {}
    for rec in sorted(all_records):
        m = manifest[rec]
        window, reason = record_window(m["subject_id"], int(m["night"]), rec, m["psg_file"], lights)
        if window:
            windows[rec] = window
        else:
            window_reasons[rec] = reason

    candidate_rows, mask_rows, roster_isolation = [], [], []
    newly_excluded = []  # v01 合法、v02 按物理 K1 排除的块（与 B 的 a_valid_excluded_by_physical_k1.csv 对照）
    direct_overlap_count = 0  # 其中直接压在评估区上的块数
    for roster in paired_rosters:
        roster_cells = sorted(cells[roster])
        base, new = roster_people[roster]["base"], roster_people[roster]["new"]
        roster_isolation.append(dict(
            roster=roster, n_base=len(base), n_new=len(new),
            base_in_dev16=sorted(base & dev16), new_in_dev16=sorted(new & dev16),
            base_in_heldout=sorted(base & heldout), new_in_heldout=sorted(new & heldout),
            isolated=not (base & dev16) and not (new & dev16),
            n_debug_available=len([s for s in debug_subjects if s not in base and s not in new]),
            debug_available=[s for s in debug_subjects if s not in base and s not in new],
            n_candidate_nights=len(roster_cells)))
        roster_anchors = {rec: anchors[roster, rec] for rec in {rec for _, _, rec in roster_cells}}
        for arm, subject, record in roster_cells:
            window = windows.get(record)
            if window is None:
                mask_rows.append(dict(
                    roster_id=roster, subject_id=subject, record_id=record, night_source=arm,
                    window_first="", window_end="", third_bounds="", reserve_zones="",
                    n_reserve_centers="", cache_min="", cache_max="", cache_epochs_in_window="",
                    n_candidates="", n_valid_candidates="", scoring_center_count="",
                    out_of_zone_count="", flags=window_reasons.get(record, "no_window")))
                continue
            first, end = window["first_epoch"], window["end_epoch"]
            record_end = window["record_end_epoch"]
            bounds, zones = thirds_and_zones(first, end)
            reserve_centers = [e for z in zones for e in range(z[0], z[1])]
            reserve_k1 = k1_input_physical(reserve_centers, record_end)
            runs = contiguous_runs(cache.get(record, []))
            reserve_k1_v01 = k1_input_v01(reserve_centers, runs, (first, end))
            cache_eps = cache.get(record, [])
            cache_set = set(cache_eps)
            cache_in_window = [e for e in cache_eps if first <= e < end]
            zone_set = {e for z in zones for e in range(z[0], z[1])}
            scoring_centers = len(cache_set & zone_set)
            valid = 0
            for start in range(first, end - BLOCK + 1, STEP):
                block_centers = range(start, start + BLOCK)
                n_in_cache = len(cache_set.intersection(block_centers))
                if roster_anchors.get(record, set()) & set(block_centers):
                    status = "excluded_anchor_overlap"
                elif k1_input_physical(block_centers, record_end) & reserve_k1:
                    status = "excluded_k1_reserve"
                    if not (k1_input_v01(block_centers, runs, (first, end)) & reserve_k1_v01):
                        direct = bool(set(block_centers) & zone_set)
                        newly_excluded.append(dict(
                            roster_id=roster, subject_id=subject, record_id=record,
                            block_id=(start - first) // STEP + 1, first_epoch=start,
                            last_epoch=start + BLOCK - 1, direct_overlap="yes" if direct else "no"))
                        direct_overlap_count += direct
                else:
                    status = "valid"
                    valid += 1
                candidate_rows.append(dict(
                    roster_id=roster, subject_id=subject, record_id=record,
                    block_id=(start - first) // STEP + 1, first_epoch=start,
                    last_epoch=start + BLOCK - 1, night_source=arm, status=status,
                    n_epochs_in_cache=n_in_cache, reason=""))
            flags = []
            if not cache_eps:
                flags.append("index_empty")
            elif len(cache_in_window) < end - first:
                flags.append("index_partial")
            if valid < 2:
                flags.append("fewer_than_two_candidates")
            mask_rows.append(dict(
                roster_id=roster, subject_id=subject, record_id=record, night_source=arm,
                window_first=first, window_end=end,
                third_bounds=";".join(str(b) for b in bounds[1:-1]),
                reserve_zones=";".join(f"{z[0]}-{z[1]}" for z in zones),
                n_reserve_centers=len(reserve_centers),
                cache_min=cache_eps[0] if cache_eps else "",
                cache_max=cache_eps[-1] if cache_eps else "",
                cache_epochs_in_window=len(cache_in_window),
                n_candidates=max(0, (end - first - BLOCK) // STEP + 1),
                n_valid_candidates=valid,
                scoring_center_count=scoring_centers, out_of_zone_count="",
                flags=";".join(flags) if flags else ""))

    # 评估者与调试夜的评分掩码（主比较用预留区，块外时段并列报告）
    evaluator_candidate_rows = []
    for rec in sorted(set(evaluator_records) | set(debug_records)):
        subject = manifest[rec]["subject_id"]
        night_role = "evaluator" if subject in dev16 else "debug"
        window = windows.get(rec)
        if window is None:
            mask_rows.append(dict(
                roster_id="", subject_id=subject, record_id=rec, night_source=night_role,
                window_first="", window_end="", third_bounds="", reserve_zones="",
                n_reserve_centers="", cache_min="", cache_max="", cache_epochs_in_window="",
                n_candidates="", n_valid_candidates="", scoring_center_count="",
                out_of_zone_count="", flags=window_reasons.get(rec, "no_window")))
            continue
        first, end = window["first_epoch"], window["end_epoch"]
        record_end = window["record_end_epoch"]
        bounds, zones = thirds_and_zones(first, end)
        cache_eps = cache.get(rec, [])
        cache_set = set(cache_eps)
        zone_set = {e for z in zones for e in range(z[0], z[1])}
        scoring = [e for e in cache_eps if e in zone_set]
        out_of_zone = [e for e in cache_eps if e not in zone_set]
        in_window = [e for e in cache_eps if first <= e < end]
        flags = []
        if not cache_eps:
            flags.append("index_empty")
        elif len(in_window) < end - first:
            flags.append("index_partial")
        mask_rows.append(dict(
            roster_id="", subject_id=subject, record_id=rec, night_source=night_role,
            window_first=first, window_end=end,
            third_bounds=";".join(str(b) for b in bounds[1:-1]),
            reserve_zones=";".join(f"{z[0]}-{z[1]}" for z in zones),
            n_reserve_centers=len(zone_set),
            cache_min=cache_eps[0] if cache_eps else "",
            cache_max=cache_eps[-1] if cache_eps else "",
            cache_epochs_in_window=len(in_window),
            n_candidates="", n_valid_candidates="",
            scoring_center_count=len(scoring), out_of_zone_count=len(out_of_zone),
            flags=";".join(flags) if flags else ""))
        # 评估者夜候选补表（v03，B/C 需求）：与候选夜同一套 v02 规则（窗口/60 段/10 段步长/
        # 物理 K1），无起点块可重叠；评估者夜不参与任何训练，仅供 C 的块外评分与覆盖分查询
        if night_role == "evaluator":
            reserve_centers = [e for z in zones for e in range(z[0], z[1])]
            reserve_k1 = k1_input_physical(reserve_centers, record_end)
            for start in range(first, end - BLOCK + 1, STEP):
                block_centers = range(start, start + BLOCK)
                if k1_input_physical(block_centers, record_end) & reserve_k1:
                    status = "excluded_k1_reserve"
                else:
                    status = "valid"
                evaluator_candidate_rows.append(dict(
                    roster_id="", subject_id=subject, record_id=rec,
                    block_id=(start - first) // STEP + 1, first_epoch=start,
                    last_epoch=start + BLOCK - 1, night_source=night_role, status=status,
                    n_epochs_in_cache=len(cache_set.intersection(block_centers)), reason=""))

    # 人员表（一人一行：角色可叠加，逐人记录数/合格夜数/名单出现次数）
    base_counts = Counter(s for v in roster_people.values() for s in v["base"])
    new_counts = Counter(s for v in roster_people.values() for s in v["new"])
    people_rows = []
    def add_person(subject, role, rosters_base=0, rosters_new=0):
        existing = next((r for r in people_rows if r["subject_id"] == subject), None)
        if existing is not None:
            existing["role"] = ";".join(sorted({existing["role"], role}))
            existing["rosters_as_base"] = rosters_base or existing["rosters_as_base"]
            existing["rosters_as_new"] = rosters_new or existing["rosters_as_new"]
            return
        recs = [rec for rec, m in manifest.items() if m["subject_id"] == subject]
        eligible = sum(1 for rec in recs if rec in windows and windows[rec] is not None)
        people_rows.append(dict(subject_id=subject, role=role, n_records=len(recs),
                                n_eligible_nights=eligible, rosters_as_base=rosters_base,
                                rosters_as_new=rosters_new))
    for s in sorted(dev16):
        add_person(s, "dev8" if s in DEV8 else "pretrain_eval8")
    for s in sorted(base_union):
        add_person(s, "base", rosters_base=base_counts[s], rosters_new=new_counts.get(s, 0))
    for s in sorted(new_union - base_union):
        add_person(s, "newcomer", rosters_new=new_counts[s])
    for s in debug_subjects:
        add_person(s, "debug")
    for s in sorted(heldout):
        add_person(s, "heldout")

    write_rows(out / "people.csv", people_rows)
    write_rows(out / "roster_isolation.csv", roster_isolation)
    write_rows(out / "candidate_blocks.csv", candidate_rows)
    write_rows(out / "night_masks.csv", mask_rows)
    write_rows(out / "k1_physical_fix.csv", newly_excluded)
    write_rows(out / "candidate_blocks_evaluator.csv", evaluator_candidate_rows)

    audit = dict(
        task="整夜锚点实验 A 线：名单、候选与评分掩码",
        k_radius=K_RADIUS, block_epochs=BLOCK, step_epochs=STEP, window_hours=WINDOW_HOURS,
        reserve_epochs=RESERVE_EPOCHS, thirds=THIRDS,
        paired_rosters=paired_rosters, n_paired_rosters=len(paired_rosters),
        excluded_rosters={int(r): s["unavailable"] for r, s in roster_status.items() if s["paired"] != "1"},
        dev8=list(DEV8), pretrain_eval8=list(PRETRAIN_EVAL8),
        base_union=sorted(base_union), newcomer_union=sorted(new_union),
        debug_subjects=debug_subjects,
        debug_rule=("训练池内、排除 16 评估者、至少 2 个有窗夜，按（名单出现次数最少, 编号）取前 "
                    f"{N_DEBUG}，最大化逐名单可用性；与名单人员的隔离按逐名单口径给出"),
        strict_debug_rule=("严格全隔离（额外排除 held-out 与全部名单人员）可用 "
                           f"{len(strict_pool)} 人，取前 {N_DEBUG} 为 {strict_debug}；"
                           "若少于所需人数，使用逐名单隔离口径"),
        n_candidate_rows=len(candidate_rows),
        valid_candidates=sum(1 for r in candidate_rows if r["status"] == "valid"),
        excluded_anchor=sum(1 for r in candidate_rows if r["status"] == "excluded_anchor_overlap"),
        excluded_k1=sum(1 for r in candidate_rows if r["status"] == "excluded_k1_reserve"),
        k1_policy=dict(
            rule="k1_physical（v02，B 复核后定）：中心读 c-1/c/c+1，只在记录两端夹取；"
                 "不按特征缓存段断开",
            rationale="评估区落在 w6 缓存范围外时，特征连续段口径算不出 K1 输入，漏检直接重叠；"
                      "C 的特征包补齐这些段后，若用旧表校准会读到评估区标签（泄漏）",
            newly_excluded=len(newly_excluded),
            newly_excluded_direct_overlap=direct_overlap_count,
            previous_policy=dict(
                rule="特征连续段口径（v01）：M/? 缺口断开 K1 窗口、缺口处输入置零加掩码",
                valid_under_v01=24750,
                excluded_k1_under_v01=10922,
            ),
        ),
        k1_evidence=("C/D 联合实验发布 cd-context-readout-preflight-20261129 的 k1_audit.zip "
                     "中 k1_neighbors.csv 逐中心给出 prev/next = 中心±1（物理邻段，3 段 BiGRU），"
                     "K1/K5/K10 单元命名与之对应；K1 = 中心及前后各 1 段"),
        thirds_note=("评分区按实际夜间窗口等分三段；截于记录末尾的夜（共 "
                     f"{sum(1 for w in windows.values() if w['end_epoch'] - w['first_epoch'] < WINDOW_HOURS * 120)}"
                     " 条记录）按实际窗口长度等分，与上一轮 C 的固定 3 小时候选层是不同口径"),
        night_issues={rec: reason for rec, reason in sorted(window_reasons.items())},
        hmc_shhs=dict(
            hmc_audit_scope="核对 HMC 原 50 人名单与已有访问、训练及评分记录",
            hmc_searches=["git grep -i hmc/shsh 全库（仅 README『本轮不启动HMC/ISRUC』与 "
                          "protocol_v2 同义句、reports/week3 文献提及，无名单文件）",
                          "桌面『睡眠』目录与仓库 manifests/ 检索无 HMC 名单"],
            hmc_status="待查：需向课题存档索取 HMC 原 50 人名单后补核；已有访问/训练/评分记录为无",
            shhs_audit_scope="备选 SHHS 资格核查",
            shhs_status="待查：SHHS 访问/资格未登记",
            pending=["获取 HMC 原 50 人名单来源", "登记 HMC 已有访问与评分记录", "SHHS 资格核查"]),
        assumptions=[
            "K1 = 中心及前后各 1 段（3 段输入），物理邻段、只在记录两端夹取（k1_physical，"
            "依据 B 复核意见与 C/D 联合实验 k1_neighbors.csv）",
            "候选夜 = 上一轮关灯窗口 26 份可配对名单的 15 个（人员, 记录）单元/名单",
            "评分区按 9 小时夜间窗口三等分、每分段中点前后各 10 分钟；截断夜按实际窗口等分",
            "候选调试人员为隔离主体，评估者与 held-out 均不参与调试；调试人员与名单人员的"
            "隔离按逐名单口径（严格全隔离不可行，见 strict_debug_rule）"],
        version=3,
        changelog=[
            "v01：K1 按特征连续段口径（M/? 缺口断开）",
            "v02：K1 改为物理邻段（c-1/c/c+1，只在记录两端夹取）；修复评估区在缓存范围外时"
            " K1 输入为空导致的漏检（B 复核：531 块应多排除，其中 394 块直接压在评估区上）",
            "v03：新增评估者夜候选补表 candidate_blocks_evaluator.csv（B/C 需求，32 夜 "
            "3,296 块、合法 2,240，规则同 v02）"],
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        evaluator_supplement=dict(
            purpose="C 的块外评分与覆盖分查询需要评估者夜的候选网格（B 复核提出）",
            nights=len(set(r["record_id"] for r in evaluator_candidate_rows)),
            candidates=len(evaluator_candidate_rows),
            valid=sum(1 for r in evaluator_candidate_rows if r["status"] == "valid"),
            note="评估者夜不参与任何训练；规则与候选夜相同（v02 窗口/60 段/10 段步长/物理 K1）"),
        locks={name: sha256(out / name) for name in
               ("people.csv", "roster_isolation.csv", "candidate_blocks.csv", "night_masks.csv",
                "k1_physical_fix.csv", "candidate_blocks_evaluator.csv")},
        inputs=dict(
            xls_sha256=sha256(a.xls), index_sha256=sha256(a.index),
            anchor_blocks_sha256=sha256(Path("experiment3/window_budget_c_20261128/results/anchor_blocks.csv")),
            paired_rosters_sha256=sha256(Path("experiment3/window_budget_c_20261128/results/paired_rosters.csv")),
            candidate_cells_sha256=sha256(Path("experiment3/window_budget_c_20261128/results/candidate_blocks.csv"))),
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(
        rosters=len(paired_rosters), candidates=len(candidate_rows),
        valid=audit["valid_candidates"], excluded_anchor=audit["excluded_anchor"],
        excluded_k1=audit["excluded_k1"], debug=debug_subjects,
        night_issue_records=window_reasons), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
