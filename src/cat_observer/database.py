"""小猫 Agent 自有 SQLite 录像索引。"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Iterator


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS scan_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    discovered_count INTEGER NOT NULL DEFAULT 0,
    indexed_count INTEGER NOT NULL DEFAULT 0,
    unchanged_count INTEGER NOT NULL DEFAULT 0,
    skipped_recent_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    device_id TEXT,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS video_segments (
    segment_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL UNIQUE,
    relative_path TEXT NOT NULL UNIQUE,
    device_id TEXT,
    camera_id TEXT NOT NULL REFERENCES cameras(camera_id),
    recording_date TEXT,
    started_at TEXT,
    nominal_duration_seconds REAL,
    file_size_bytes INTEGER NOT NULL,
    modified_time_ns INTEGER NOT NULL,
    format_name TEXT,
    duration_seconds REAL,
    container_bit_rate INTEGER,
    video_codec TEXT,
    width INTEGER,
    height INTEGER,
    pixel_format TEXT,
    fps REAL,
    video_bit_rate INTEGER,
    audio_codec TEXT,
    audio_sample_rate INTEGER,
    audio_channels INTEGER,
    probe_status TEXT NOT NULL,
    probe_error TEXT,
    indexed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_segments_camera_started
ON video_segments(camera_id, started_at);

CREATE INDEX IF NOT EXISTS idx_segments_date
ON video_segments(recording_date);
"""


class IndexDatabase:
    def __init__(self, path: Path):
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def segment_signature(self, source_path: str) -> tuple[int, int] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT file_size_bytes, modified_time_ns FROM video_segments WHERE source_path = ?",
                (source_path,),
            ).fetchone()
        return None if row is None else (row[0], row[1])

    def start_run(self, started_at: str) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO scan_runs(started_at) VALUES (?)", (started_at,)
            )
            return int(cursor.lastrowid)

    def finish_run(self, run_id: int, completed_at: str, counts: dict[str, int]) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE scan_runs SET completed_at = ?, discovered_count = ?, indexed_count = ?,
                unchanged_count = ?, skipped_recent_count = ?, failed_count = ? WHERE id = ?
                """,
                (
                    completed_at,
                    counts["discovered"],
                    counts["indexed"],
                    counts["unchanged"],
                    counts["skipped_recent"],
                    counts["failed"],
                    run_id,
                ),
            )

    def upsert_segment(self, record: dict[str, Any]) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO cameras(camera_id, device_id, first_seen_at, last_seen_at)
                VALUES (:camera_id, :device_id, :indexed_at, :indexed_at)
                ON CONFLICT(camera_id) DO UPDATE SET
                    device_id = COALESCE(excluded.device_id, cameras.device_id),
                    last_seen_at = excluded.last_seen_at
                """,
                record,
            )
            columns = tuple(record)
            placeholders = ", ".join(f":{name}" for name in columns)
            updates = ", ".join(
                f"{name} = excluded.{name}"
                for name in columns
                if name not in {"segment_id", "source_path"}
            )
            connection.execute(
                f"""
                INSERT INTO video_segments({', '.join(columns)}) VALUES ({placeholders})
                ON CONFLICT(source_path) DO UPDATE SET {updates}
                """,
                record,
            )

    def status(self) -> dict[str, Any]:
        with self.connect() as connection:
            totals = connection.execute(
                """
                SELECT COUNT(*) AS segment_count,
                       COALESCE(SUM(file_size_bytes), 0) AS total_bytes,
                       COALESCE(SUM(duration_seconds), 0) AS total_duration_seconds,
                       SUM(CASE WHEN probe_status = 'ok' THEN 1 ELSE 0 END) AS probe_ok,
                       SUM(CASE WHEN probe_status = 'failed' THEN 1 ELSE 0 END) AS probe_failed
                FROM video_segments
                """
            ).fetchone()
            cameras = connection.execute(
                """
                SELECT camera_id, device_id, COUNT(*) AS segment_count,
                       COALESCE(SUM(file_size_bytes), 0) AS total_bytes,
                       MIN(started_at) AS first_segment,
                       MAX(started_at) AS last_segment,
                       MAX(width) AS max_width,
                       MAX(height) AS max_height,
                       GROUP_CONCAT(DISTINCT video_codec) AS video_codecs
                FROM video_segments GROUP BY camera_id ORDER BY camera_id
                """
            ).fetchall()
            latest_run = connection.execute(
                "SELECT * FROM scan_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return {
            "database": str(self.path),
            "totals": dict(totals),
            "cameras": [dict(row) for row in cameras],
            "latest_run": dict(latest_run) if latest_run else None,
        }

    def verify(self) -> dict[str, Any]:
        with self.connect() as connection:
            integrity_rows = connection.execute("PRAGMA integrity_check").fetchall()
            integrity = [str(row[0]) for row in integrity_rows]
            segment_count = int(
                connection.execute("SELECT COUNT(*) FROM video_segments").fetchone()[0]
            )
            duplicate_paths = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT source_path FROM video_segments
                        GROUP BY source_path HAVING COUNT(*) > 1
                    )
                    """
                ).fetchone()[0]
            )
        return {
            "database": str(self.path),
            "integrity": integrity,
            "ok": integrity == ["ok"] and duplicate_paths == 0,
            "segment_count": segment_count,
            "duplicate_source_paths": duplicate_paths,
        }

