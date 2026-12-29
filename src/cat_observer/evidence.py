"""Read-only evidence for the daily cat report. No inference, rendering or file writes."""
import json
from pathlib import Path
import re

from .knowledge import parse_day


def read_json(path: Path):
    if path.is_symlink():
        raise ValueError("不允许通过符号链接读取报告")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def litter_visits(jobs: Path, day: str, cat_id: str, cameras: tuple[str, ...]) -> dict:
    """Use the worker's already merged events and independently check camera-hour coverage."""
    parse_day(day)
    root = jobs / "index" / day
    report = read_json(root / "litter-visits.json")
    if not report or cat_id not in report.get("cats", {}):
        return {"status": "no_data", "date": day}
    if (report["date"] != day or report["schema_version"] != 2
            or report["duration_basis"] != "recording_timeline" or report["timeline_fps"] != 30):
        raise ValueError("进盆报告版本或时间轴不符")

    if not cameras or any(not re.fullmatch(r"cam_[a-zA-Z0-9_-]+", c) for c in cameras):
        raise ValueError("缺少有效机位配置")
    hours = {camera: 0 for camera in cameras}
    covered = 0
    for hour in range(24):
        folder = root / f"{hour:02d}"
        receipt = read_json(folder / "ready.json")
        if not receipt or not receipt.get("litter_observations"):
            continue
        seen = False
        for camera in cameras:
            stats = receipt["cameras"].get(camera, {})
            path = folder / f"{camera}.csv"
            if (stats.get("analyzed_frames") and not stats.get("decode_failed_clips")
                    and path.is_file() and not path.is_symlink() and path.stat().st_size):
                hours[camera] += 1
                seen = True
        covered += int(seen)
    if not covered:
        return {"status": "no_data", "date": day}
    events = []
    for item in report["cats"][cat_id]["visits"]:
        first, last = item["first_slot"], item["last_slot"]
        if not 0 <= first <= last < 86400 * 30:
            raise ValueError("进盆事件时间超出录像日期")
        if last - first > 5 * 30:
            events.append({"start_seconds": round(first / 30, 3), "end_seconds": round(last / 30, 3),
                           "duration_seconds": round((last - first) / 30, 3)})
    if len(events) != report["cats"][cat_id]["over_5_seconds"]:
        raise ValueError("进盆报告的事件和计数不一致")
    complete = not report["incomplete"] and report["covered_hours"] == 24 and all(n == 24 for n in hours.values())
    return {"status": "ok" if complete else "partial", "date": day, "covered_hours": covered,
            "camera_hours": hours, "over_5_seconds": len(events), "visits": events}


def ready_videos(jobs: Path, day: str, cameras: tuple[str, ...]) -> dict:
    """Look up the daily chat copies only. The host resolves files outside the model."""
    parse_day(day)
    folder = jobs / "videos" / day / "daily"
    state = read_json(folder / "state.json")
    if not state:
        return {"status": "no_data", "date": day}
    if state["status"] not in {"complete", "partial"}:
        return {"status": state["status"], "date": day}
    files = []
    for camera in cameras:
        name = state["completed"].get(camera, {}).get("mobile_file")
        if name != f"{camera}__mobile.mp4" or not re.fullmatch(r"cam_[a-zA-Z0-9_-]+__mobile\.mp4", name):
            continue
        path = folder / name
        if path.is_file() and not path.is_symlink() and path.stat().st_size:
            files.append(name)
    status = "ok" if state["status"] == "complete" and len(files) == len(cameras) else "partial"
    return {"status": status if files else "no_data", "date": day, "files": files}
