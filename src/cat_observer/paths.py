"""解析绿联监控录像的目录和文件名。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone as fixed_timezone
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


FILE_PATTERN = re.compile(
    r"^(?P<stamp>\d{14})(?:-(?P<duration>\d+(?:\.\d+)?))?$"
)
DATE_PATTERN = re.compile(r"^\d{8}$")


@dataclass(frozen=True)
class RecordingIdentity:
    relative_path: str
    device_id: str | None
    camera_id: str
    recording_date: str | None
    started_at: str | None
    nominal_duration_seconds: float | None


def _timezone(value: str):
    """优先使用 IANA 时区；精简 Windows 环境缺少 tzdata 时安全回退。"""
    try:
        return ZoneInfo(value)
    except ZoneInfoNotFoundError:
        if value in {"Asia/Hong_Kong", "Asia/Shanghai", "UTC+08:00"}:
            return fixed_timezone(timedelta(hours=8), name="UTC+08:00")
        raise


def parse_recording_path(
    source_path: Path,
    surveillance_root: Path,
    timezone: str,
) -> RecordingIdentity:
    relative = source_path.resolve(strict=False).relative_to(
        surveillance_root.resolve(strict=False)
    )
    parts = relative.parts
    device_id = next((part for part in parts if part.startswith("dev_")), None)
    camera_id = next((part for part in parts if part.startswith("cam_")), None)
    if camera_id is None:
        camera_id = parts[-3] if len(parts) >= 3 else "unknown-camera"
    date_part = next((part for part in reversed(parts[:-1]) if DATE_PATTERN.fullmatch(part)), None)

    match = FILE_PATTERN.fullmatch(source_path.stem)
    started_at = None
    nominal_duration = None
    if match:
        local = datetime.strptime(match.group("stamp"), "%Y%m%d%H%M%S").replace(
            tzinfo=_timezone(timezone)
        )
        started_at = local.isoformat()
        if match.group("duration"):
            nominal_duration = float(match.group("duration"))
    recording_date = (
        f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:]}" if date_part else None
    )
    return RecordingIdentity(
        relative_path=relative.as_posix(),
        device_id=device_id,
        camera_id=camera_id,
        recording_date=recording_date,
        started_at=started_at,
        nominal_duration_seconds=nominal_duration,
    )

