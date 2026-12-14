"""只读扫描监控录像并建立幂等索引。"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import time
from typing import Any, Callable

from .config import AppConfig
from .database import IndexDatabase
from .media import ProbeError, probe_media
from .paths import parse_recording_path


Probe = Callable[..., dict[str, Any]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _segment_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:24]


class VideoIndexer:
    def __init__(
        self,
        config: AppConfig,
        database: IndexDatabase,
        *,
        probe: Probe = probe_media,
        clock: Callable[[], float] = time.time,
    ):
        self.config = config
        self.database = database
        self.probe = probe
        self.clock = clock

    def discover(self) -> list[Path]:
        root = self.config.surveillance_root
        if not root.is_dir():
            raise FileNotFoundError(f"录像目录不存在或不可读：{root}")
        return sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in self.config.extensions
        )

    def run(self, *, limit: int | None = None, probe_enabled: bool = True) -> dict[str, Any]:
        self.database.initialize()
        started_at = _utc_now()
        run_id = self.database.start_run(started_at)
        counts = {
            "discovered": 0,
            "indexed": 0,
            "unchanged": 0,
            "skipped_recent": 0,
            "failed": 0,
        }
        errors: list[dict[str, str]] = []
        files = self.discover()
        if limit is not None:
            files = files[: max(0, limit)]
        counts["discovered"] = len(files)

        for path in files:
            try:
                stat = path.stat()
                age = self.clock() - stat.st_mtime
                if age < self.config.minimum_file_age_seconds:
                    counts["skipped_recent"] += 1
                    continue
                source = str(path.resolve(strict=False))
                signature = (stat.st_size, stat.st_mtime_ns)
                if self.database.segment_signature(source) == signature:
                    counts["unchanged"] += 1
                    continue

                identity = parse_recording_path(
                    path, self.config.surveillance_root, self.config.timezone
                )
                media: dict[str, Any] = {}
                probe_status = "skipped"
                probe_error = None
                if probe_enabled:
                    try:
                        media = self.probe(
                            path, timeout_seconds=self.config.probe_timeout_seconds
                        )
                        probe_status = "ok"
                    except ProbeError as error:
                        probe_status = "failed"
                        probe_error = str(error)
                        counts["failed"] += 1
                        errors.append({"path": identity.relative_path, "error": str(error)})

                indexed_at = _utc_now()
                record = {
                    "segment_id": _segment_id(identity.relative_path),
                    "source_path": source,
                    "relative_path": identity.relative_path,
                    "device_id": identity.device_id,
                    "camera_id": identity.camera_id,
                    "recording_date": identity.recording_date,
                    "started_at": identity.started_at,
                    "nominal_duration_seconds": identity.nominal_duration_seconds,
                    "file_size_bytes": stat.st_size,
                    "modified_time_ns": stat.st_mtime_ns,
                    "format_name": media.get("format_name"),
                    "duration_seconds": media.get("duration_seconds"),
                    "container_bit_rate": media.get("container_bit_rate"),
                    "video_codec": media.get("video_codec"),
                    "width": media.get("width"),
                    "height": media.get("height"),
                    "pixel_format": media.get("pixel_format"),
                    "fps": media.get("fps"),
                    "video_bit_rate": media.get("video_bit_rate"),
                    "audio_codec": media.get("audio_codec"),
                    "audio_sample_rate": media.get("audio_sample_rate"),
                    "audio_channels": media.get("audio_channels"),
                    "probe_status": probe_status,
                    "probe_error": probe_error,
                    "indexed_at": indexed_at,
                }
                self.database.upsert_segment(record)
                counts["indexed"] += 1
            except (OSError, ValueError) as error:
                counts["failed"] += 1
                errors.append({"path": str(path), "error": str(error)})

        completed_at = _utc_now()
        self.database.finish_run(run_id, completed_at, counts)
        return {
            "run_id": run_id,
            "started_at": started_at,
            "completed_at": completed_at,
            "source_root": str(self.config.surveillance_root),
            "counts": counts,
            "errors": errors[:100],
        }

