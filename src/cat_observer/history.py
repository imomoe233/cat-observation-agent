"""Daily CSV files for recorded cat observations and their derived history."""

from collections import defaultdict
from contextlib import contextmanager
import csv
from datetime import date
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


PROJECT_DIR = Path(__file__).resolve().parents[2]
NAS_PROJECT_DIR = PROJECT_DIR.parent.parent / PROJECT_DIR.name
DEFAULT_HISTORY_DIR = (NAS_PROJECT_DIR if PROJECT_DIR.parent.name == "workspace"
                       and (NAS_PROJECT_DIR / "runtime-v3").is_dir() else PROJECT_DIR) / "history"
FIELDS = {
    "run": "run_id created_at completed_at source_root detections_file detection_model detection_confidence status quality",
    "track": "track_id run_id camera_id video_id cat_id identity_status started_at ended_at observation_count",
    "observation": "observation_id run_id track_id camera_id video_id frame_sequence observed_at image_path confidence x1 y1 x2 y2 center_x_normalized center_y_normalized zone_id zone_name",
    "event": "event_id run_id track_id camera_id event_type zone_id zone_name started_at ended_at observation_count details_json",
    "report": "report_date run_id created_at json_path video_path summary_json",
}
FIELDS = {kind: names.split() for kind, names in FIELDS.items()}
HEADER = ["record_type", *dict.fromkeys(name for fields in FIELDS.values() for name in fields)]
INTS = {"frame_sequence", "observation_count"}
FLOATS = {"confidence", "detection_confidence", "x1", "y1", "x2", "y2",
          "center_x_normalized", "center_y_normalized"}


class ObservationHistory:
    def __init__(self, directory: Path):
        self.directory = directory

    def _path(self, day):
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError("历史日期必须是 YYYY-MM-DD")
        return self.directory / f"{day}.csv"

    def days(self):
        return sorted(path.stem for path in self.directory.glob("*.csv")
                      if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem))

    def read_day(self, day):
        path = self._path(day)
        rows = defaultdict(list)
        try:
            handle = path.open(encoding="utf-8-sig", newline="")
        except FileNotFoundError:
            return rows
        with handle:
            for source in csv.DictReader(handle):
                kind = source["record_type"]
                row = {}
                for key in FIELDS[kind]:
                    value = source[key]
                    row[key] = (None if value == "" else int(value) if key in INTS
                                else float(value) if key in FLOATS else value)
                rows[kind].append(row)
        return rows

    @contextmanager
    def _writer(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / ".writer.lock").open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield

    def _write_day(self, day, rows):
        path = self._path(day)
        with NamedTemporaryFile(dir=self.directory, suffix=".tmp", mode="w",
                                encoding="utf-8-sig", newline="", delete=False) as handle:
            staged = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=HEADER)
            try:
                writer.writeheader()
                for kind, entries in rows.items():
                    writer.writerows({"record_type": kind, **row} for row in entries)
            except BaseException:
                handle.close()
                staged.unlink(missing_ok=True)
                raise
        try:
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)

    def replace_run(self, *, run, tracks, observations, events, dates=(), reports=()):
        """Store each run in its observation dates and repeat referenced track metadata."""
        by_day = {day: defaultdict(list) for day in dates}
        for kind, field, records in (("track", "started_at", tracks),
                                     ("observation", "observed_at", observations),
                                     ("event", "started_at", events), ("report", "report_date", reports)):
            for row in records:
                by_day.setdefault(row[field][:10], defaultdict(list))[kind].append(row)
        track_by_id = {track["track_id"]: track for track in tracks}
        with self._writer():
            for day in sorted(set(self.days()) | set(by_day)):
                existing = self.read_day(day)
                if day not in by_day and not any(row["run_id"] == run["run_id"] for row in existing["run"]):
                    continue
                for kind in FIELDS:
                    existing[kind] = [row for row in existing[kind] if row["run_id"] != run["run_id"]]
                if day in by_day:
                    rows = by_day[day]
                    rows["run"] = [run]
                    listed = {row["track_id"] for row in rows["track"]}
                    for row in (*rows["observation"], *rows["event"]):
                        track_id = row["track_id"]
                        if track_id not in listed:
                            rows["track"].append(track_by_id[track_id])
                            listed.add(track_id)
                    for kind, records in rows.items():
                        existing[kind].extend(records)
                self._write_day(day, existing)

    def save_report(self, report):
        day = report["report_date"]
        with self._writer():
            rows = self.read_day(day)
            rows["report"] = [row for row in rows["report"] if row["run_id"] != report["run_id"]]
            rows["report"].append(report)
            self._write_day(day, rows)
