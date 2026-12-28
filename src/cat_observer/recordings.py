"""Read sealed video intervals without loading frames or model weights."""
from datetime import datetime, timedelta, timezone
import os
import re
from zoneinfo import ZoneInfo


CLIP = re.compile(r"(\d{14})-(\d+)\.mp4")
ZONE_NAME = os.getenv("CAT_OBSERVER_TIMEZONE", "UTC")
TZ = timezone.utc if ZONE_NAME == "UTC" else ZoneInfo(ZONE_NAME)


def recording_paths(root, day, aliases=None):
    """优先匹配设备与摄像头的组合，保留历史摄像头 ID。"""
    aliases = aliases or {}
    for path in sorted(root.glob(f"*/cam_*/{day}/*.mp4")):
        camera = path.parent.parent
        key = f"{camera.parent.name}/{camera.name}"
        yield aliases.get(key, aliases.get(camera.name, camera.name)), path
    for name in sorted(aliases):
        if re.fullmatch(r"dev_[a-zA-Z0-9_-]+", name):
            for path in sorted((root / name / day).glob("*.mp4")):
                yield aliases[name], path


def sealed_clips(recordings, day, aliases=None):
    """读取当天与前一天已结束的片段，保留跨午夜的录像。"""
    now = datetime.now(TZ).timestamp()
    days = [(day - timedelta(days=ago)).strftime("%Y%m%d") for ago in (0, 1)]
    for day in days:
        for camera, path in recording_paths(recordings, day, aliases):
            match = CLIP.fullmatch(path.name)
            if not match or not path.is_file() or not path.resolve().is_relative_to(recordings):
                continue
            start = datetime.strptime(match[1], "%Y%m%d%H%M%S").replace(tzinfo=TZ).timestamp()
            duration = int(match[2])
            if duration > 0 and start + duration <= now and path.stat().st_size:
                yield start, start + duration, camera, path


def discover(recordings, aliases=None):
    clips = sealed_clips(recordings, datetime.now(TZ).date(), aliases)
    return sorted((start, end - 1, camera, path) for start, end, camera, path in clips if end - start > 1)


def recording_summary(recordings, day, aliases=None):
    start = datetime.combine(day, datetime.min.time(), TZ).timestamp()
    end = datetime.combine(day + timedelta(days=1), datetime.min.time(), TZ).timestamp()
    intervals = {}
    for left, right, cam, _ in sealed_clips(recordings, day, aliases):
        if left < end and right > start:
            intervals.setdefault(cam, []).append((max(start, left), min(end, right)))
    result = {}
    for cam, clips in intervals.items():
        clips.sort()
        duration, last = 0, start
        for left, right in clips:
            duration += max(0, right - max(left, last))
            last = max(last, right)
        result[cam] = {"clips": len(clips), "duration_seconds": int(duration),
                       "first": datetime.fromtimestamp(clips[0][0], TZ).isoformat(),
                       "last": datetime.fromtimestamp(last, TZ).isoformat()}
    return {"cameras": result}


