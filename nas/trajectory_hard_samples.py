"""从已完成的小时索引筛选离散点，按事件将原图放入帧补充队列。默认只统计。"""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta
from hashlib import sha256
import json
from math import hypot
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from cat_observer.recordings import TZ, sealed_clips
from cat_observer.camera_health import load_config



PROJECT = Path(__file__).resolve().parents[1]
FPS = 30
JUMP = 80


def linked(left, right):
    """与默认轨迹绘制一致，使用 576×320 推理坐标。"""
    return (right["previous_slot"] == left["slot"]
            and hypot(float(right["center_x"]) - float(left["center_x"]),
                      float(right["center_y"]) - float(left["center_y"])) <= JUMP)


def overlaps(a, b):
    x1, y1, x2, y2 = (int(a[k]) for k in ("x1", "y1", "x2", "y2"))
    u1, v1, u2, v2 = (int(b[k]) for k in ("x1", "y1", "x2", "y2"))
    area = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    return area > 0 and area * 2 >= (x2 - x1) * (y2 - y1)


def candidates(folder, camera, receipt, counts):
    # 家具 CSV 每次实际推理都有一行，包括没有检出猫的画面。
    with (folder / receipt["furniture_csv"]).open(encoding="utf-8", newline="") as file:
        ticks = [int(row["slot"]) for row in csv.DictReader(file)]
    if len(ticks) != receipt["analyzed_frames"]:
        raise ValueError(f"{folder.name} {camera} 推理时间轴不完整")
    by_cat, by_tick = defaultdict(list), defaultdict(list)
    with (folder / f"{camera}.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            by_cat[row["label"]].append(row)
            by_tick[int(row["slot"])].append(row)
    for cat, rows in by_cat.items():
        visible = [row for row in rows if row["render_eligible"] == "1"]
        for n, row in enumerate(visible):
            if (n and linked(visible[n - 1], row)) or (n + 1 < len(visible) and linked(row, visible[n + 1])):
                continue
            counts["isolated"] += 1
            tick = int(row["slot"])
            i = bisect_left(ticks, tick)
            if not i or i + 1 >= len(ticks) or ticks[i] != tick or max(tick - ticks[i - 1], ticks[i + 1] - tick) > FPS:
                counts["boundary_or_gap"] += 1
                continue
            before, after = ticks[i - 1], ticks[i + 1]
            nearby = [other for t in (before, after) for other in by_tick[t] if other["label"] == cat]
            if nearby:
                counts["hidden_neighbor" if any(r["render_eligible"] == "0" for r in nearby) else "broken_link"] += 1
                continue
            if min(float(row["center_x"]), 576 - float(row["center_x"]),
                   float(row["center_y"]), 320 - float(row["center_y"])) < 16:
                counts["edge"] += 1
                continue
            neighbors = [{other["label"] for other in by_tick[t] if overlaps(row, other)} for t in (before, after)]
            kind = "identity_switch" if neighbors[0] & neighbors[1] else "isolated_detection"
            counts[kind] += 1
            yield {"camera": camera, "cat": cat, "kind": kind, "ticks": (before, tick, after),
                   "score": min(float(row["identity_conf"]), float(row["det_conf"])),
                   "rotation": receipt["rotation"], "clips": receipt["clips"]}


def select(events, limit):
    """按身份轮流选择，优先双侧重叠和低置信度，避免重复查看同一段。"""
    chosen, used = [], Counter()
    while events and len(chosen) < limit:
        event = min(events, key=lambda e: (used[e["cat"]], e["kind"] != "identity_switch", e["score"], e["ticks"][1]))
        chosen.append(event)
        used[event["cat"]] += 1
        events = [e for e in events if e["camera"] != event["camera"]
                  or abs(e["ticks"][1] - event["ticks"][1]) >= 10 * FPS]
    return chosen


def save(day, events, destination, *, root, ffmpeg="ffmpeg", aliases=None):
    videos = {(camera, path.name): (start, end, path) for start, end, camera, path in sealed_clips(root, day, aliases)}
    midnight = datetime.combine(day, datetime.min.time(), TZ)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "batch"
        stage.mkdir()
        for event in events:
            camera = event["camera"]
            for number, (role, tick) in enumerate(zip(("before", "point", "after"), event["ticks"]), 1):
                captured = midnight + timedelta(seconds=tick / FPS)
                for name, size, mtime in event["clips"]:
                    start, end, path = videos[camera, name]
                    offset = captured.timestamp() - start
                    if start <= captured.timestamp() < end:
                        break
                else:
                    raise ValueError(f"缺少原录像 {camera} {captured}")
                stat = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                    raise ValueError(f"录像已变化 {name}")
                image = stage / f"hard-{day:%Y%m%d}-{camera}-{event['ticks'][1]:07d}-{number}-{role}.jpg"
                command = [ffmpeg, "-v", "error", "-nostdin",
                           "-ss", f"{offset:.3f}", "-i", str(path), "-map", "0:v:0", "-frames:v", "1"]
                if event["rotation"] == 180:
                    command.extend(["-vf", "hflip,vflip"])
                subprocess.run([*command, "-q:v", "2", str(image)], check=True, timeout=30)
                data = {"image": image.name, "sha256": sha256(image.read_bytes()).hexdigest(),
                        "camera": camera, "video_id": f"{camera}-{captured:%Y%m%d-%H}",
                        "captured_at": captured.isoformat(), "source_video": path.relative_to(root).as_posix(),
                        "clip_offset_seconds": offset, "source": "trajectory_hard", "role": role,
                        "event_slot": event["ticks"][1], "suspected_label": event["cat"], "reason": event["kind"]}
                image.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        # 主机手动抽样用 ACL，容器内用已有的 Hermes 读者组。
        stage.rename(destination)


def scan(index, limit):
    counts, events = Counter(), []
    for ready in sorted(index.glob("*/ready.json")):
        hour = json.loads(ready.read_text(encoding="utf-8"))
        if hour["timeline_fps"] != FPS:
            raise ValueError("需要每秒 30 刻度的小时索引")
        for camera, receipt in hour["cameras"].items():
            if "furniture_csv" in receipt:
                events.extend(candidates(ready.parent, camera, receipt, counts))
    chosen = select(events, limit)
    return chosen, {"counts": counts, "selected": Counter(e["cat"] for e in chosen),
                    "types": Counter(e["kind"] for e in chosen)}


def daily(index, review, recordings, *, today=None, ffmpeg="ffmpeg", aliases=None):
    """首次从昨天开始，按录像日推进。未就绪或失败时保留进度供下次重试。"""
    now = datetime.now(TZ)
    today = today or now.date()
    cursor = review / ".hard-next-date"
    log = review / "hard-daily.jsonl"
    day = date.fromisoformat(cursor.read_text().strip()) if cursor.exists() else today - timedelta(days=1)
    result = {"at": now.isoformat(timespec="seconds"), "date": day.isoformat()}
    try:
        if day >= today:
            return {**result, "status": "up_to_date"}
        if not cursor.exists():
            cursor.write_text(day.isoformat(), encoding="ascii")
        folder = index / day.isoformat()
        missing = [hour for hour in range(24) if not (folder / f"{hour:02d}/ready.json").is_file()]
        if missing:
            result.update(status="waiting", missing_hours=missing)
            return result
        destination = review / "images" / f"hard-{day:%Y%m%d}"
        if destination.is_dir():
            images = sorted(destination.glob("*.jpg"))
            if not images or len(images) % 3 or any(not p.with_suffix(".json").is_file() for p in images):
                raise ValueError("已有困难样本批次不完整，请检查原图和清单")
            result.update(status="existing", images=len(images))
        else:
            chosen, summary = scan(folder, 12)
            if chosen:
                save(day, chosen, destination, root=recordings, ffmpeg=ffmpeg, aliases=aliases)
            result.update(status="saved" if chosen else "empty", images=len(chosen) * 3, **summary)
        pending = cursor.with_suffix(".tmp")
        pending.write_text((day + timedelta(days=1)).isoformat(), encoding="ascii")
        pending.replace(cursor)
        return result
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        result.update(status="failed", error=str(error))
        return result
    finally:
        if "status" in result:
            with log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(result, ensure_ascii=False) + "\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, help="已完成索引的录像日期 YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=12, choices=range(1, 31), help="最多选取的事件数，默认 12")
    parser.add_argument("--save", action="store_true", help="每个事件保存前、中、后三张无框原图")
    parser.add_argument("--daily", action="store_true", help="处理下一完整录像日，每日最多 12 组")
    parser.add_argument("--index", type=Path, default=PROJECT / "runs/trajectory/index")
    parser.add_argument("--review", type=Path, default=PROJECT / "private/frame-review")
    parser.add_argument("--recordings", type=Path, default=PROJECT / "private/recordings")
    parser.add_argument("--config", type=Path, default=PROJECT / "config/realtime.json")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if bool(args.date) == args.daily or (args.daily and args.save):
        parser.error("指定 --date 或 --daily，后者自动保存")
    config = load_config(args.config) or {}
    aliases = config.get("recording_aliases")
    if args.daily:
        import fcntl
        (args.review / "images").mkdir(parents=True, exist_ok=True)
        with (args.review / ".hard-daily.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = daily(args.index, args.review, args.recordings, ffmpeg=args.ffmpeg, aliases=aliases)
        print(json.dumps(result, ensure_ascii=False))
        return int(result["status"] == "failed")
    index = args.index / args.date.isoformat()
    destination = args.review / "images" / f"hard-{args.date:%Y%m%d}"
    chosen, summary = scan(index, args.limit)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.save and chosen:
        if destination.exists():
            raise FileExistsError(f"当天已生成困难样本批次：{destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        save(args.date, chosen, destination, root=args.recordings, ffmpeg=args.ffmpeg, aliases=aliases)
        print(destination, len(chosen) * 3)


if __name__ == "__main__":
    raise SystemExit(main())
