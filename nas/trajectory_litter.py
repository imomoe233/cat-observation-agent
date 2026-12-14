"""Count observed litter-box visits from hourly recognition CSVs."""

from collections import Counter, defaultdict
import csv
import json


TIMELINE_FPS = 30  # Common time grid for current and legacy trajectory indexes.
MAX_MISSING_TICKS = TIMELINE_FPS
LONG_STAY_SECONDS = 5
REPORT_VERSION = 2
REPORT_NAME = "litter-visits.json"
RECHECK_DIR = "litter-recheck"
REVIEW_NAME = "confirmed-litter-visits.json"
TIME_BASIS = "recording_timeline"


def daily_visits(index, day, labels):
    day_folder = index / day.isoformat()
    review_path = day_folder / REVIEW_NAME
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {}
    reviewed_legacy = review.get("cats", {})
    if reviewed_legacy and review.get("timeline_fps") != TIMELINE_FPS:
        raise ValueError(f"{REVIEW_NAME} must use {TIMELINE_FPS} recording ticks per second")
    active = {}
    events = defaultdict(list)
    in_litter_frames = Counter()
    covered_hours = []
    incomplete = False

    def close(label, camera):
        event = active.pop((label, camera), None)
        if event is not None:
            events[label].append((*event, camera))

    for hour in range(24):
        folder = day_folder / f"{hour:02}"
        ready = folder / "ready.json"
        hourly = json.loads(ready.read_text(encoding="utf-8")) if ready.is_file() else {}
        regular = bool(hourly.get("litter_observations"))
        if regular:
            sources = [(folder / f"{camera}.csv", camera, receipt)
                       for camera, receipt in hourly["cameras"].items()]
            fps = hourly["timeline_fps"]
        else:
            sources = [(path, path.stem, {"analyzed_frames": True})
                       for path in (day_folder / RECHECK_DIR / f"{hour:02}").glob("cam_*.csv")]
            fps = TIMELINE_FPS
        if not sources:
            continue
        covered = False
        for path, camera, receipt in sources:
            if not path.is_file() or not receipt.get("analyzed_frames"):
                incomplete = True
                continue
            covered = True
            if receipt.get("decode_failed_clips"):
                incomplete = True
            with path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    label, occupancy = row["label"], row.get("in_litter_box")
                    if label not in labels or occupancy not in {"0", "1"}:
                        continue
                    if occupancy == "1":
                        in_litter_frames[label] += 1
                    if not regular and label in reviewed_legacy:
                        continue
                    key = label, camera
                    if occupancy == "0":
                        close(*key)
                        continue
                    # Slots are measured from midnight on the recording grid, even
                    # when stationary intervals are sampled sparsely or frames are discarded.
                    tick = round(int(row["slot"]) * TIMELINE_FPS / fps)
                    if key in active and tick - active[key][1] > MAX_MISSING_TICKS:
                        close(*key)
                    active[key] = (active.get(key, (tick, tick))[0], tick)
        if regular and covered:
            covered_hours.append(hour)

    for key in list(active):
        close(*key)

    summary = {}
    for label in labels:
        for visit in reviewed_legacy.get(label, []):
            start, end = visit["first_slot"], visit["last_slot"]
            if not 0 <= start <= end < 86400 * TIMELINE_FPS:
                raise ValueError(f"Invalid confirmed litter visit for {label}")
            events[label].append((start, end, visit["camera"]))
        visits = []
        for start, end, camera in sorted(events[label]):
            if visits and start <= visits[-1]["last_slot"]:
                visit = visits[-1]
                visit["last_slot"] = max(visit["last_slot"], end)
                if camera not in visit["cameras"]:
                    visit["cameras"].append(camera)
            else:
                visits.append({"first_slot": start, "last_slot": end, "cameras": [camera]})
        for visit in visits:
            visit["duration_seconds"] = round((visit["last_slot"] - visit["first_slot"]) / TIMELINE_FPS, 3)
        summary[label] = {
            "in_litter_frames": in_litter_frames[label],
            "entries": len(visits),
            "over_5_seconds": sum(v["last_slot"] - v["first_slot"] > LONG_STAY_SECONDS * TIMELINE_FPS
                                  for v in visits),
            "visits": visits,
        }
    uncovered = sorted(set(range(24)) - set(covered_hours))
    result = {"date": day.isoformat(), "schema_version": REPORT_VERSION, "timeline_fps": TIMELINE_FPS,
              "duration_basis": TIME_BASIS,
              "covered_hours": len(covered_hours), "uncovered_hours": uncovered,
              "incomplete": incomplete or bool(uncovered), "cats": summary}
    if reviewed_legacy:
        result["confirmed_legacy_visits"] = reviewed_legacy
    return result


def write_daily_visits(index, day, labels, *, refresh=False):
    folder = index / day.isoformat()
    report = folder / REPORT_NAME
    existing = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
    review = folder / REVIEW_NAME
    review_updated = review.is_file() and report.is_file() and review.stat().st_mtime_ns > report.stat().st_mtime_ns
    if (refresh or review_updated or existing.get("duration_basis") != TIME_BASIS
            or existing.get("schema_version") != REPORT_VERSION):
        staged = report.with_suffix(".tmp")
        staged.write_text(json.dumps(daily_visits(index, day, labels), ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        staged.replace(report)
    return report
