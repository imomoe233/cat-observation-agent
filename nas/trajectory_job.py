"""Queue or retrieve dated replays from Hermes. A NAS worker executes the queue."""

import argparse
from collections import Counter
from datetime import date, datetime, timedelta
from hashlib import sha256
from math import isfinite
from pathlib import Path
import json
import os
import re
from tempfile import TemporaryDirectory
import time
from zoneinfo import ZoneInfo

from cat_observer.camera_health import diagnose, load_config, room_names
from trajectory_outbox import DAILY_READY, append_events, read_events

PROJECT = Path(__file__).resolve().parents[1]
JOB_ROOT = PROJECT / "runs/trajectory"
CONFIG = PROJECT / "config/realtime.json"
ZONE = ZoneInfo(os.getenv("CAT_OBSERVER_TIMEZONE", "UTC"))
GRACE = timedelta(minutes=12)
ARCHIVE_PAGE_SIZE = 9
WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
DEFAULT_TRAIL = {"transparency": 50.0, "fade_after": 5.0, "jump_distance": 80.0}


def trail_value(maximum=None, *, positive=False):
    def parse(text):
        value = float(text)
        if not isfinite(value) or value < 0 or (positive and value == 0) or (
            maximum is not None and value > maximum
        ):
            limit = f"0–{maximum}" if maximum is not None else ("大于 0" if positive else "大于或等于 0")
            raise argparse.ArgumentTypeError(f"轨迹参数必须是有效数字，范围为 {limit}")
        return value or 0.0
    return parse


def parse_time(text):
    fields = text.split(":")
    if len(fields) not in (2, 3) or any(not field.isdecimal() or len(field) != 2 for field in fields):
        raise argparse.ArgumentTypeError("时间格式为 HH:MM 或 HH:MM:SS")
    hour, minute, *seconds = map(int, fields)
    second = seconds[0] if seconds else 0
    if hour > 24 or minute > 59 or second > 59 or (hour == 24 and (minute or second)):
        raise argparse.ArgumentTypeError("时间不在 00:00–24:00 范围内")
    return hour * 3600 + minute * 60 + second


def default_request(day):
    return {"date": day.isoformat(), "start": 0, "end": 86400, "labels": [],
            "trail": DEFAULT_TRAIL.copy()}


def legacy_request_path(jobs, req):
    suffix = "" if (req["start"], req["end"], req["labels"]) == (0, 86400, []) else (
        f"__{req['start']:05d}-{req['end']:05d}__" + ("-".join(req["labels"]) or "all"))
    trail = req.get("trail", DEFAULT_TRAIL)
    style = "__trail-v4"
    if trail != DEFAULT_TRAIL:
        style += "-" + sha256(json.dumps(trail, sort_keys=True).encode()).hexdigest()[:16]
    return jobs / (req["date"] + suffix + style)


def clock_name(seconds):
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}{minutes:02}{seconds:02}"


def video_job_path(jobs, req):
    trail = req.get("trail", DEFAULT_TRAIL)
    if (req["start"], req["end"], req["labels"], trail) == (0, 86400, [], DEFAULT_TRAIL):
        scope = "daily"
    else:
        cats = "cats-" + "-".join(sorted(set(req["labels"]))) if req["labels"] else "all-cats"
        scope = f"{clock_name(req['start'])}-{clock_name(req['end'])}__{cats}"
        if trail != DEFAULT_TRAIL:
            scope += "__style-" + sha256(json.dumps(trail, sort_keys=True).encode()).hexdigest()[:16]
    return jobs / "videos" / req["date"] / scope


def request_path(jobs, req):
    current = video_job_path(jobs, req)
    if current.is_dir():
        return current
    previous = legacy_request_path(jobs, req)
    return previous if previous.is_dir() else current


def publish_directory(target, request=None):
    if target.is_dir():
        return
    # Publish with final group permissions in one rename so both containers can write.
    with TemporaryDirectory(prefix=".request-", dir=target.parent) as temporary:
        staged = Path(temporary)
        staged.chmod(0o2770)
        if request is not None:
            request_file = staged / "request.json"
            request_file.write_text(json.dumps(request), encoding="utf-8")
            if os.name == "posix":
                request_file.chmod(0o660)
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir():
                raise


def publish(jobs, req):
    jobs.mkdir(parents=True, exist_ok=True)
    job = request_path(jobs, req)
    if not job.is_dir():
        publish_directory(job.parent.parent)
        publish_directory(job.parent)
        publish_directory(job, req)
    return job


def job_date(job):
    name = job.parent.name if job.parent.parent.name == "videos" else job.name.split("__", 1)[0]
    return date.fromisoformat(name)


def video_jobs(jobs):
    yield from (job for job in (jobs / "videos").glob("????-??-??/*")
                if job.is_dir() and not job.name.startswith("."))
    yield from (job for job in jobs.glob("????-??-??*") if job.is_dir())


def ready_trajectory_jobs(jobs, day=None):
    for job in video_jobs(jobs):
        try:
            recorded = job_date(job)
            if day is not None and day != recorded:
                continue
            state = status(job)
        except (FileNotFoundError, ValueError):
            continue
        if not state or state.get("status") not in {"complete", "partial"}:
            continue
        files = []
        for result in state.get("completed", {}).values():
            name = result.get("file")
            if not name or not re.fullmatch(r"cam_[A-Za-z0-9_-]+\.mp4", name):
                continue
            output_path = job / name
            try:
                if not output_path.is_symlink() and output_path.is_file() and output_path.stat().st_size:
                    files.append(output_path)
            except FileNotFoundError:
                continue
        if files:
            yield recorded, job, state, sorted(set(files))


def ready_date_page(jobs, today, before=None):
    dates = sorted({day for day, *_ in ready_trajectory_jobs(jobs) if before is None or day < before}, reverse=True)
    items = []
    for number, day in enumerate(dates[:ARCHIVE_PAGE_SIZE], 1):
        relative = {0: "今天/", 1: "昨天/"}.get((today - day).days, "")
        text = f"{day.isoformat()}（{relative}{WEEKDAYS[day.weekday()]}）"
        items.append({"number": number, "date": day.isoformat(), "text": text})
    next_before = items[-1]["date"] if len(dates) > ARCHIVE_PAGE_SIZE else None
    lines = [f"{item['number']}. {item['text']}" for item in items]
    if next_before:
        lines.append("10. 下一页（也可手动输入日期）")
    elif items:
        lines.append("可回复序号，或手动输入日期 YYYY-MM-DD。")
    else:
        lines.append("这一页没有已生成的轨迹。")
    return {"items": items, "next_before": next_before, "menu": "\n".join(lines)}


def attachment(job, result, mobile_only):
    name = result.get("mobile_file") if mobile_only else (result.get("mobile_file") or result.get("file"))
    if not name or not re.fullmatch(r"cam_[A-Za-z0-9_-]+\.mp4", name):
        return None
    if mobile_only and name != f"{Path(result.get('file') or '').stem}__mobile.mp4":
        return None
    video = job / name
    if video.is_file() and not video.is_symlink() and video.stat().st_size:
        return video.absolute()
    return None


def fetch_ready_trajectory(jobs, day, *, mobile_only=False, config=None, review=None):
    ready = sorted(ready_trajectory_jobs(jobs, day), key=lambda item: item[1])
    daily = [item for item in ready
             if item[1].name == "daily" or re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:__trail-v\d+)?", item[1].name)]
    if daily:
        # Prefer a complete daily result, then the current daily layout.
        ready = [max(daily, key=lambda item: (item[2]["status"] == "complete",
                                             item[1].name == "daily", item[2].get("updated_at", "")))]
    products = [{"directory": job.relative_to(jobs).as_posix(), "status": state["status"],
                 "files": [path.name for path in files], "cameras": state.get("completed", {})}
                for _, job, state, files in ready]
    names = room_names(config)
    for product in products:
        product["rooms"] = {k: names.get(k, k) for k in product["cameras"]}
        diagnostics = video_diagnostics(config, day.isoformat(), product["cameras"], review)
        if diagnostics:
            product.update(status="partial", diagnostics=diagnostics)
    print(json.dumps({"date": day.isoformat(), "products": products}, ensure_ascii=False), flush=True)
    for _, job, state, files in ready:
        for result in state["completed"].values():
            if job / (result.get("file") or "") in files:
                video = attachment(job, result, mobile_only)
                if video:
                    print(f"MEDIA:{video}", flush=True)


def status(job):
    state = job / "state.json"
    day = job_date(job).isoformat()
    if state.is_file():
        payload = json.loads(state.read_text(encoding="utf-8"))
        if payload["status"] == "running" and "source" not in payload:
            return {"status": "queued", "date": day, "phase": "awaiting_hourly_index"}
        return payload
    return {"status": "queued" if job.is_dir() else "not_requested", "date": day}


def write_state(job, **data):
    state = job / f".state-{os.getpid()}"
    payload = {"date": job_date(job).isoformat(), "updated_at": datetime.now(ZONE).isoformat(), **data}
    state.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if os.name == "posix":
        state.chmod(0o660)
    state.replace(job / "state.json")


def video_diagnostics(config, day, completed, review):
    captured = {cam for cam, item in completed.items() if item.get("indexed_frames", item.get("file"))}
    return diagnose(config, captured, day, recording_ids=True, review=review)


def output(job, state, *, mobile_only=False, config=None, review=None):
    names = room_names(config)
    if state.get("camera") in names:
        state = dict(state, room=names[state["camera"]])
    if state.get("completed"):
        state = dict(state, rooms={k: names.get(k, k) for k in state["completed"]})
    if state["status"] in {"complete", "partial", "no_video", "no_recordings"}:
        diagnostics = video_diagnostics(config, state["date"], state.get("completed", {}), review)
        if diagnostics:
            state = dict(state, diagnostics=diagnostics)
            if state["status"] == "complete":
                state["status"] = "partial"
    print(json.dumps(state, ensure_ascii=False), flush=True)
    if state["status"] in ("complete", "partial"):
        for result in state["completed"].values():
            video = attachment(job, result, mobile_only)
            if video:
                print(f"MEDIA:{video}", flush=True)


def require_recordings(recordings):
    if not recordings.is_dir() or not os.access(recordings, os.R_OK | os.X_OK):
        raise RuntimeError(f"录像目录不存在或不可读取：{recordings}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def reconcile_notifications(jobs):
    """Rebuild missed daily notifications after a restart, including older completed jobs."""
    from trajectory_litter import REPORT_NAME

    cursor = jobs / "index/.next-date"
    if not cursor.is_file():
        return []
    scheduled_before = date.fromisoformat(cursor.read_text().strip())
    known = {entry["id"] for entry in read_events(jobs)}
    candidates = [*jobs.glob("20??-??-??__trail-v4/state.json"),
                  *jobs.glob("videos/20??-??-??/daily/state.json")]
    notices = []
    for path in sorted(candidates, key=lambda p: job_date(p.parent)):
        job = path.parent
        day = job_date(job)
        identifier = f"daily-trajectory/{day.isoformat()}"
        request = default_request(day)
        if identifier in known or day >= scheduled_before or job != request_path(jobs, request):
            continue
        state = read_json(path)
        if (state.get("source") != "recordings-hourly" or state.get("phase") != "finished"
                or state.get("status") not in {"complete", "partial"} or state.get("request") != request):
            continue
        files = sorted(item["file"] for item in state["completed"].values() if item.get("file"))
        if not files or not all(re.fullmatch(r"cam_[A-Za-z0-9_-]+\.mp4", name)
                                and (job / name).is_file() and (job / name).stat().st_size for name in files):
            continue
        report = read_json(jobs / "index" / day.isoformat() / REPORT_NAME)
        visits = None
        if report:
            visits = {key: report[key] for key in ("schema_version", "covered_hours", "incomplete")}
            visits["cats"] = {label: {field: summary[field] for field in ("in_litter_frames", "over_5_seconds")}
                              for label, summary in report["cats"].items()}
        notices.append({"id": identifier, "kind": DAILY_READY, "recording_date": day.isoformat(),
                        "completed_at": state["updated_at"], "status": state["status"],
                        "directory": job.relative_to(jobs).as_posix(), "files": files, "litter": visits})
    return append_events(jobs, notices)


def overview(jobs, config=None, *, now=None, hermes_home=None):
    """Separate the hourly backlog from the state of yesterday's video."""
    now = now or datetime.now(ZONE)
    index = jobs / "index"
    cursor = index / ".next-hour"
    next_hour = datetime.fromisoformat(cursor.read_text().strip()) if cursor.is_file() else None
    sealed = (now - GRACE).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    pending_hours = max(0, int((sealed - next_hour).total_seconds() // 3600) + 1) if next_hour else None
    worker = read_json(jobs / "logs/worker-current.json")
    yesterday = now.date() - timedelta(days=1)
    job = request_path(jobs, default_request(yesterday))
    state = status(job)
    confirmed = state.get("completed", {})
    outputs = [item["file"] for item in confirmed.values()
               if re.fullmatch(r"cam_[A-Za-z0-9_-]+\.mp4", item.get("file") or "")
               and (job / item["file"]).is_file() and (job / item["file"]).stat().st_size]
    rooms = room_names(config)
    counts = Counter()
    for path in video_jobs(jobs):
        try:
            counts[status(path)["status"]] += 1
        except ValueError:
            continue
    alerts = []
    if not worker:
        alerts.append("worker_heartbeat_missing")
    else:
        phase = worker["phase"]
        if phase in {"unavailable", "index_retry"}:
            alerts.append(f"worker_{phase}")
        deadline = timedelta(minutes=3 if phase == "idle" else 30)
        if now - datetime.fromisoformat(worker["at"]) > deadline:
            alerts.append("worker_heartbeat_stale")
        if worker.get("camera") in rooms:
            worker["room"] = rooms[worker["camera"]]
    if pending_hours is None or pending_hours > 1:
        alerts.append("hourly_index_behind")
    if state["status"] == "failed":
        alerts.append("daily_render_failed")
    if state["status"] == "not_requested" and now.hour * 60 + now.minute >= 30:
        alerts.append("daily_job_missing")
    if state["status"] in {"partial", "no_video", "no_recordings"}:
        alerts.append(f"daily_{state['status']}")
    if state["status"] == "complete" and len(outputs) != len(confirmed):
        alerts.append("daily_outputs_missing")
    schedule = None
    if hermes_home:
        try:
            document = read_json(hermes_home / "cron/jobs.json")
            if document:
                keys = ("name", "enabled", "no_agent", "last_status", "last_run_at", "next_run_at")
                schedule = [{k: item.get(k) for k in keys} for item in document.get("jobs", ())
                            if item.get("name", "").startswith(("cat-trajectory-", "小猫在哪"))]
        except PermissionError:
            alerts.append("cron_status_unavailable")
    return {"at": now.isoformat(timespec="seconds"), "alerts": alerts, "worker": worker,
            "camera_check": read_json(jobs / "logs/last-camera-check.json"),
            "next_hour": next_hour.isoformat() if next_hour else None,
            "latest_sealed_hour": sealed.isoformat(), "pending_hours": pending_hours,
            "indexed_today": sum(1 for _ in (index / now.date().isoformat()).glob("*/ready.json")),
            "jobs": dict(counts), "cron": schedule,
            "yesterday": {"date": yesterday.isoformat(), "status": state["status"], "phase": state.get("phase"),
                          "updated_at": state.get("updated_at"), "path": job.relative_to(jobs).as_posix(),
                          "videos": sorted(outputs), "rooms": {name: rooms.get(Path(name).stem, Path(name).stem)
                                                              for name in outputs}}}


def event(jobs, component, action, **fields):
    now = datetime.now(ZONE)
    folder = jobs / "logs"
    folder.mkdir(mode=0o2770, parents=True, exist_ok=True)
    row = {"at": now.isoformat(timespec="seconds"), "component": component, "event": action, **fields}
    with (folder / f"{now:%Y-%m-%d}.{component}.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
    if component == "worker":
        tmp = folder / ".worker-current.tmp"
        tmp.write_text(json.dumps({**row, "phase": action}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(folder / "worker-current.json")


def worker(jobs, recordings, config_path, ffmpeg):
    from realtime_locator import FrameModels, configured_model, split_enabled
    from trajectory_index import HOUR, hour_folder, hours, render_cached, write_hour
    from trajectory_litter import write_daily_visits
    from trajectory_render import load_models, model_loader
    config_path = config_path.resolve(strict=True)
    config = load_config(config_path) or json.loads(config_path.read_text(encoding="utf-8"))
    expected = set(config.get("recording_ids", {}).values())
    identity_names = tuple(config["classifier_names"])
    detector_names = tuple(config["detector_names"])
    split = split_enabled(config)
    if not split and (not detector_names or detector_names[0] != "cat"):
        raise ValueError("标号 0 必须是 cat，并且类别顺序须与检测模型的 metadata.yaml 一致")
    require_recordings(recordings)
    jobs.mkdir(parents=True, exist_ok=True)
    index = jobs / "index"
    index.mkdir(exist_ok=True)
    cursor = index / ".next-hour"
    daily = index / ".next-date"
    if not cursor.exists():
        anchor = datetime.now(ZONE) - GRACE
        anchor = anchor.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
        cursor.write_text(anchor.isoformat(), encoding="utf-8")
    if not daily.exists():
        daily.write_text(datetime.fromisoformat(cursor.read_text()).date().isoformat(), encoding="utf-8")
    models = None
    previous_versions = None
    delays = {}

    def versions():
        keys = ("cat_detector", "furniture_segmenter", "classifier") if split else ("detector", "classifier")
        return [str(configured_model(config_path, config, key)) for key in keys]

    def run_hour(day, hour, progress):
        key = day, hour
        if time.monotonic() < delays.get(key, 0):
            return False
        require_recordings(recordings)
        current_versions = versions()

        def current_models():
            nonlocal models, previous_versions
            if current_versions != previous_versions:
                models = (FrameModels(config_path, config, load=model_loader()) if split else
                          load_models(*(Path(path) for path in current_versions), identity_names))
                previous_versions = current_versions
            return models

        interval = f"{day}T{hour:02}:00"
        event(jobs, "worker", "indexing", interval=interval)
        def record_progress(**info):
            event(jobs, "worker", "indexing", interval=interval, **info)
            progress(**info)
        try:
            write_hour(index, day, hour, recordings, ffmpeg, current_models,
                       lambda: current_versions, record_progress, detector_names, config=config)
            if expected:
                receipt = json.loads((hour_folder(index, day, hour) / "ready.json").read_text(encoding="utf-8"))
                observed = {cam for cam, row in receipt["cameras"].items() if row.get("sampled_frames")}
                if expected - observed:
                    print(f"{day} {hour:02}:00 录像缺路 {sorted(expected - observed)}", flush=True)
            event(jobs, "worker", "index_completed", interval=interval)
            delays.pop(key, None)
            return True
        except Exception as error:
            event(jobs, "worker", "index_retry", interval=interval, error=str(error))
            delays[key] = time.monotonic() + 180
            progress(index_error=str(error))
            print(f"{day} {hour:02}:00: {error}", flush=True)
            return False

    def sealed(day, hour):
        return datetime.combine(day, datetime.min.time(), ZONE) + timedelta(hours=hour+1) + GRACE <= datetime.now(ZONE)

    def schedule():
        next_hour = datetime.fromisoformat(cursor.read_text())
        if not sealed(next_hour.date(), next_hour.hour):
            return False
        if not run_hour(next_hour.date(), next_hour.hour, lambda **info: print(info, flush=True)):
            return False
        staged = cursor.with_suffix(".tmp-hour")
        staged.write_text((next_hour + timedelta(hours=1)).isoformat(), encoding="utf-8")
        staged.replace(cursor)
        return True

    def sync_outbox():
        try:
            for notice in reconcile_notifications(jobs):
                event(jobs, "notifications", "daily_queued", date=notice["recording_date"])
        except (OSError, ValueError, KeyError) as error:
            event(jobs, "notifications", "outbox_failed", error=str(error))

    last_idle = 0
    last_sync = None
    while True:
        if last_sync is None or time.monotonic() - last_sync >= 300:
            sync_outbox()
            last_sync = time.monotonic()
        did_work = schedule()
        next_day = date.fromisoformat(daily.read_text())
        if sealed(next_day, 23):
            publish(jobs, default_request(next_day))
            staged = daily.with_suffix(".tmp-date")
            staged.write_text((next_day + timedelta(days=1)).isoformat(), encoding="utf-8")
            staged.replace(daily)
        pending = []
        for job in video_jobs(jobs):
            try:
                day = job_date(job)
            except ValueError:
                continue
            state = status(job)
            if state["status"] in ("queued", "running"):
                path = job / "request.json"
                req = json.loads(path.read_text()) if path.exists() else default_request(day)
                pending.append((req["end"] - req["start"], job, day, req, state))
        for _, job, day, req, previous_state in sorted(pending):
            require_recordings(recordings)
            req.setdefault("trail", DEFAULT_TRAIL.copy())
            current = (previous_state.get("source") == "recordings-hourly"
                       and previous_state.get("request", {}).get("trail") == req["trail"])
            progress = dict(date=req["date"], request=req, source="recordings-hourly",
                            completed=previous_state.get("completed", {}) if current else {})
            def report(**fields):
                event(jobs, "worker", "rendering", job=job.name, **fields)
                progress.update(fields)
                write_state(job, status="running", **progress)
            required = list(hours(req["start"], req["end"]))
            missing = [h for h in required if not (hour_folder(index, day, h) / "ready.json").is_file()]
            if missing:
                candidates = [h for h in missing if sealed(day, h)]
                if candidates:
                    report(phase="indexing", indexed_hours=len(required)-len(missing), total_hours=len(required))
                    did_work = run_hour(day, candidates[0], report) or did_work
                    if did_work:
                        break
                else:
                    write_state(job, status="queued", phase="waiting_for_hour_close",
                                indexed_hours=len(required)-len(missing), total_hours=len(required), **progress)
                continue
            report(phase="rendering", indexed_hours=len(required), total_hours=len(required))
            try:
                if req == default_request(day):
                    write_daily_visits(index, day, identity_names)
                complete = render_cached(index, day, recordings, job, ffmpeg, req,
                                         progress["completed"], report, lambda: None,
                                         camera_rotations=config.get("camera_rotations"), config=config)
                files = sum(bool(item["file"]) for item in complete.values())
                incomplete = bool(expected - complete.keys()) or any(item["missing_selected_frames"] or item["index_decode_failed_clips"]
                                 for item in complete.values())
                state = ("complete" if files and files == len(complete) and not incomplete
                         else "partial" if files else "no_video" if complete else "no_recordings")
                progress["completed"] = complete
                progress["phase"] = "finished"
                write_state(job, status=state, sample_fps=3, video_fps=60, **progress)
                event(jobs, "worker", "render_finished", job=job.name, status=state)
                if req == default_request(day) and state in {"complete", "partial"}:
                    sync_outbox()
            except Exception as error:
                write_state(job, status="failed", error=str(error), **progress)
                event(jobs, "worker", "render_failed", job=job.name, error=str(error))
                print(f"{job.relative_to(jobs)}: {type(error).__name__}: {error}", flush=True)
            did_work = True
            break
        if not did_work:
            if time.monotonic() - last_idle >= 30 and not any(until > time.monotonic() for until in delays.values()):
                event(jobs, "worker", "idle", next_hour=cursor.read_text().strip())
                last_idle = time.monotonic()
            time.sleep(3)


def main(workflow=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, default=JOB_ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--review-dir", type=Path, default=PROJECT / "private/frame-review")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("submit", "status", "wait", "retry"):
        child = commands.add_parser(command)
        child.add_argument("date", type=date.fromisoformat)
        child.add_argument("--start", type=parse_time, default=0)
        child.add_argument("--end", type=parse_time, default=86400)
        child.add_argument("--mobile-only", action="store_true", help="只返回聊天版附件")
        child.add_argument("--label", action="append", default=[], help="可重复指定配置中的身份 ID")
        child.add_argument("--trail-transparency", type=trail_value(100), default=DEFAULT_TRAIL["transparency"],
                           help="淡化后的透明度百分比（0–100）")
        child.add_argument("--trail-fade-after", type=trail_value(), default=DEFAULT_TRAIL["fade_after"],
                           help="画上轨迹后等待淡化的成片播放秒数，随后渐变 1 秒")
        child.add_argument("--trail-jump-distance", type=trail_value(positive=True),
                           default=DEFAULT_TRAIL["jump_distance"], help="断开过远连线的像素距离（576×320）")
    for command in ("overview", "monitor"):
        commands.add_parser(command).add_argument("--hermes-home", type=Path)
    catalog = commands.add_parser("list-ready")
    catalog.add_argument("--before", type=date.fromisoformat)
    fetch = commands.add_parser("fetch-ready")
    fetch.add_argument("date", type=date.fromisoformat)
    fetch.add_argument("--mobile-only", action="store_true")
    service = commands.add_parser("worker")
    service.add_argument("--recordings", type=Path, required=True)
    service.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.jobs.resolve(), args.recordings.resolve(), args.config, args.ffmpeg)
        return
    if args.command in {"overview", "monitor"}:
        result = overview(args.jobs, load_config(args.config), hermes_home=args.hermes_home)
        print(json.dumps(result, ensure_ascii=False))
        if args.command == "monitor":
            event(args.jobs, "hermes", "monitor", snapshot=result)
            if result["alerts"]:
                raise SystemExit(1)
        return
    if args.command == "list-ready":
        print(json.dumps(ready_date_page(args.jobs, datetime.now(ZONE).date(), args.before), ensure_ascii=False))
        return
    config = load_config(args.config)
    if args.command == "fetch-ready":
        fetch_ready_trajectory(args.jobs, args.date, mobile_only=args.mobile_only, config=config, review=args.review_dir)
        return
    if args.date > datetime.now(ZONE).date():
        parser.error("日期不能晚于今天")
    if args.start >= args.end:
        parser.error("开始时间须早于结束时间")
    if args.label:
        config = config or json.loads(args.config.read_text(encoding="utf-8"))
        if not set(args.label) <= set(config["classifier_names"]) or any(
            not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", label) for label in args.label
        ):
            parser.error("--label 须使用配置中的小写英文身份 ID")
    req = {"date": args.date.isoformat(), "start": args.start, "end": args.end,
           "labels": sorted(set(args.label)),
           "trail": {"transparency": args.trail_transparency, "fade_after": args.trail_fade_after,
                     "jump_distance": args.trail_jump_distance}}
    if workflow and args.command in {"submit", "wait", "status"}:
        return workflow(args.jobs, req, args.command, args.mobile_only, config, args.review_dir)
    job = publish(args.jobs, req) if args.command == "submit" else request_path(args.jobs, req)
    if args.command == "retry":
        previous = status(job)
        if previous["status"] == "failed":
            write_state(job, status="queued", source=previous.get("source"),
                        request=req,
                        completed=previous.get("completed", {}))
    state = status(job)
    if args.command == "wait":
        while state["status"] in ("queued", "running"):
            time.sleep(15)
            state = status(job)
    output(job, state, mobile_only=args.mobile_only, config=config, review=args.review_dir)


if __name__ == "__main__":
    main()
