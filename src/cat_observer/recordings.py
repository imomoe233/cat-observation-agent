"""Read sealed video intervals without loading frames or model weights."""
from datetime import datetime, timedelta, timezone
import os
import re
from zoneinfo import ZoneInfo


CLIP = re.compile(r"(\d{14})-(\d+)\.mp4")
ZONE_NAME = os.getenv("CAT_OBSERVER_TIMEZONE", "UTC")
TZ = timezone.utc if ZONE_NAME == "UTC" else ZoneInfo(ZONE_NAME)


def sealed_clips(recordings, day):
    """读取当天与前一天已结束的片段，保留跨午夜的录像。"""
    now = datetime.now(TZ).timestamp()
    days = [(day - timedelta(days=ago)).strftime("%Y%m%d") for ago in (0, 1)]
    for device in recordings.iterdir():
        if not device.is_dir():
            continue
        for camera in device.glob("cam_*"):
            for day in days:
                for path in (camera / day).glob("*.mp4"):
                    match = CLIP.fullmatch(path.name)
                    if not match or not path.is_file() or not path.resolve().is_relative_to(recordings):
                        continue
                    start = datetime.strptime(match[1], "%Y%m%d%H%M%S").replace(tzinfo=TZ).timestamp()
                    duration = int(match[2])
                    if duration > 0 and start + duration <= now and path.stat().st_size:
                        yield start, start + duration, camera.name, path


def discover(recordings):
    clips = sealed_clips(recordings, datetime.now(TZ).date())
    return sorted((start, end - 1, camera, path) for start, end, camera, path in clips if end - start > 1)


def recording_summary(recordings, day):
    start = datetime.combine(day, datetime.min.time(), TZ).timestamp()
    end = datetime.combine(day + timedelta(days=1), datetime.min.time(), TZ).timestamp()
    intervals = {}
    for left, right, cam, _ in sealed_clips(recordings, day):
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


