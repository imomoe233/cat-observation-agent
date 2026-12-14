"""从检测框到轨迹、区域事件、查询数据库和演示视频的确定性流水线。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from .history import DEFAULT_HISTORY_DIR, ObservationHistory
from .training import TrainingDataError


@dataclass(frozen=True)
class Zone:
    zone_id: str
    name: str
    polygon: tuple[tuple[float, float], ...]


@dataclass
class FrameRecord:
    video_id: str
    camera_id: str
    image: str
    image_path: Path
    sequence: int
    observed_at: datetime
    width: int
    height: int
    detections: list[dict[str, Any]]


@dataclass
class TrackState:
    number: int
    last_sequence: int
    center: tuple[float, float]
    points: list[dict[str, Any]] = field(default_factory=list)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _stable_id(prefix: str, *parts: object) -> str:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:20]
    return f"{prefix}-{digest}"


def _sequence(image: str) -> int:
    match = re.search(r"frame_(\d+)", image)
    if not match:
        raise TrainingDataError(f"无法从文件名提取帧序号：{image}")
    return int(match.group(1))


def _video_start(video_id: str, timezone_name: str) -> datetime:
    match = re.match(r"(\d{14})", video_id)
    if not match:
        raise TrainingDataError(f"无法从video_id提取录像时间：{video_id}")
    return datetime.strptime(match.group(1), "%Y%m%d%H%M%S").replace(
        tzinfo=ZoneInfo(timezone_name)
    )


def _camera_id(video_id: str, mapping: dict[str, str]) -> str:
    # 录像工作副本已丢失NAS父目录中的摄像头名，因此默认把每个video_id
    # 当作独立演示视角。正式NAS运行时通过camera_map显式提供真实摄像头ID。
    return mapping.get(video_id, video_id)


def load_camera_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    mapping = payload.get("videos", payload)
    if not isinstance(mapping, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in mapping.items()
    ):
        raise TrainingDataError("camera_map必须是video_id到camera_id的字符串映射")
    return mapping


def load_zones(path: Path | None) -> dict[str, list[Zone]]:
    if path is None:
        raw: dict[str, Any] = {
            "*": [
                {"id": "left", "name": "左侧区域", "polygon": [[0, 0], [0.34, 0], [0.34, 1], [0, 1]]},
                {"id": "center", "name": "中央区域", "polygon": [[0.34, 0], [0.67, 0], [0.67, 1], [0.34, 1]]},
                {"id": "right", "name": "右侧区域", "polygon": [[0.67, 0], [1, 0], [1, 1], [0.67, 1]]},
            ]
        }
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload.get("cameras", payload)
    result: dict[str, list[Zone]] = {}
    for camera, rows in raw.items():
        zones: list[Zone] = []
        for row in rows:
            polygon = tuple((float(x), float(y)) for x, y in row["polygon"])
            if len(polygon) < 3 or any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in polygon):
                raise TrainingDataError(f"区域坐标必须是0到1的归一化多边形：{camera}")
            zones.append(Zone(str(row["id"]), str(row["name"]), polygon))
        result[str(camera)] = zones
    return result


def _inside_polygon(point: tuple[float, float], polygon: tuple[tuple[float, float], ...]) -> bool:
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        if (y1 > y) != (y2 > y):
            crossing = (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1
            if x < crossing:
                inside = not inside
        previous = current
    return inside


def locate_zone(
    camera_id: str,
    point: tuple[float, float],
    zones: dict[str, list[Zone]],
) -> Zone | None:
    for zone in zones.get(camera_id, zones.get("*", [])):
        if _inside_polygon(point, zone.polygon):
            return zone
    return None


def load_frames(
    *,
    image_root: Path,
    detections_file: Path,
    camera_map: dict[str, str],
    timezone_name: str,
) -> tuple[list[FrameRecord], dict[str, Any]]:
    if not image_root.is_dir() or not detections_file.is_file():
        raise TrainingDataError("抽帧目录或检测结果不存在")
    metadata: dict[str, Any] = {}
    records: list[FrameRecord] = []
    for line in detections_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        relative = Path(row["image"])
        if len(relative.parts) < 2:
            raise TrainingDataError(f"检测图片路径缺少video_id：{row['image']}")
        video_id = relative.parts[0]
        if video_id not in metadata:
            manifest_path = image_root / video_id / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            offsets = {
                int(item["sequence"]): float(item["approx_offset_seconds"])
                for item in manifest["frames"]
            }
            metadata[video_id] = {
                "manifest": manifest,
                "offsets": offsets,
                "start": _video_start(video_id, timezone_name),
            }
        sequence = _sequence(row["image"])
        info = metadata[video_id]
        offset = info["offsets"].get(sequence)
        if offset is None:
            raise TrainingDataError(f"manifest缺少帧序号：{row['image']}")
        path = (image_root / relative).resolve()
        if not path.is_file():
            raise TrainingDataError(f"抽帧不存在：{path}")
        records.append(
            FrameRecord(
                video_id=video_id,
                camera_id=_camera_id(video_id, camera_map),
                image=relative.as_posix(),
                image_path=path,
                sequence=sequence,
                observed_at=info["start"] + timedelta(seconds=offset),
                width=int(row["width"]),
                height=int(row["height"]),
                detections=list(row.get("detections") or []),
            )
        )
    return sorted(records, key=lambda row: (row.video_id, row.sequence)), metadata


def assign_tracks(
    frames: Iterable[FrameRecord],
    *,
    zones: dict[str, list[Zone]],
    max_gap_frames: int = 2,
    max_distance: float = 0.22,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_video: dict[str, list[FrameRecord]] = defaultdict(list)
    for frame in frames:
        by_video[frame.video_id].append(frame)
    observations: list[dict[str, Any]] = []
    track_rows: list[dict[str, Any]] = []
    for video_id, video_frames in sorted(by_video.items()):
        active: dict[int, TrackState] = {}
        finished: list[TrackState] = []
        next_number = 1
        for frame in sorted(video_frames, key=lambda row: row.sequence):
            active = {
                number: track
                for number, track in active.items()
                if frame.sequence - track.last_sequence <= max_gap_frames + 1
            }
            detections: list[tuple[dict[str, Any], tuple[float, float]]] = []
            for detection in frame.detections:
                x1, y1, x2, y2 = map(float, detection["xyxy"])
                center = (
                    min(0.999999, max(0.0, ((x1 + x2) / 2) / frame.width)),
                    min(0.999999, max(0.0, y2 / frame.height)),
                )
                detections.append((detection, center))
            candidates: list[tuple[float, int, int]] = []
            for detection_index, (_, center) in enumerate(detections):
                for number, track in active.items():
                    distance = math.dist(center, track.center)
                    if distance <= max_distance:
                        candidates.append((distance, number, detection_index))
            assigned_tracks: set[int] = set()
            assigned_detections: set[int] = set()
            assignments: dict[int, int] = {}
            for _, number, detection_index in sorted(candidates):
                if number in assigned_tracks or detection_index in assigned_detections:
                    continue
                assignments[detection_index] = number
                assigned_tracks.add(number)
                assigned_detections.add(detection_index)
            for detection_index, (detection, center) in enumerate(detections):
                number = assignments.get(detection_index)
                if number is None:
                    number = next_number
                    next_number += 1
                    active[number] = TrackState(number, frame.sequence, center)
                track = active[number]
                track.last_sequence = frame.sequence
                track.center = center
                x1, y1, x2, y2 = map(float, detection["xyxy"])
                zone = locate_zone(frame.camera_id, center, zones)
                point = {
                    "track_id": f"{video_id}:T{number:04d}",
                    "camera_id": frame.camera_id,
                    "video_id": video_id,
                    "frame_sequence": frame.sequence,
                    "observed_at": _iso(frame.observed_at),
                    "image_path": str(frame.image_path),
                    "confidence": float(detection["confidence"]),
                    "xyxy": [x1, y1, x2, y2],
                    "center": list(center),
                    "zone_id": zone.zone_id if zone else None,
                    "zone_name": zone.name if zone else None,
                }
                track.points.append(point)
                observations.append(point)
            # Keep completed states so their summary is not lost after expiry.
            living_numbers = set(active)
            known = {track.number for track in finished}
            for track in list(active.values()):
                if track.number not in living_numbers and track.number not in known:
                    finished.append(track)
        all_tracks = {track.number: track for track in finished}
        all_tracks.update({track.number: track for track in active.values()})
        # Observations are authoritative; rebuild track summaries to cover tracks
        # that expired and were removed from ``active``.
        grouped = defaultdict(list)
        for point in observations:
            if point["video_id"] == video_id:
                grouped[point["track_id"]].append(point)
        for track_id, points in sorted(grouped.items()):
            ordered = sorted(points, key=lambda row: row["observed_at"])
            track_rows.append(
                {
                    "track_id": track_id,
                    "camera_id": ordered[0]["camera_id"],
                    "video_id": video_id,
                    "cat_id": None,
                    "identity_status": "unidentified",
                    "started_at": ordered[0]["observed_at"],
                    "ended_at": ordered[-1]["observed_at"],
                    "observation_count": len(ordered),
                }
            )
    return observations, track_rows


def build_zone_events(
    observations: Iterable[dict[str, Any]], *, max_gap_seconds: float = 12.0
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        grouped[row["track_id"]].append(row)
    events: list[dict[str, Any]] = []
    for track_id, points in grouped.items():
        ordered = sorted(points, key=lambda row: row["observed_at"])
        current: list[dict[str, Any]] = []
        for point in ordered:
            if current:
                previous_time = datetime.fromisoformat(current[-1]["observed_at"])
                current_time = datetime.fromisoformat(point["observed_at"])
                same_zone = point["zone_id"] == current[-1]["zone_id"]
                if not same_zone or (current_time - previous_time).total_seconds() > max_gap_seconds:
                    events.append(_event_from_points(current))
                    current = []
            current.append(point)
        if current:
            events.append(_event_from_points(current))
    return events


def _event_from_points(points: list[dict[str, Any]]) -> dict[str, Any]:
    first, last = points[0], points[-1]
    return {
        "event_id": _stable_id(
            "event", first["track_id"], first["zone_id"], first["observed_at"], last["observed_at"]
        ),
        "track_id": first["track_id"],
        "camera_id": first["camera_id"],
        "event_type": "zone_presence",
        "zone_id": first["zone_id"],
        "zone_name": first["zone_name"],
        "started_at": first["observed_at"],
        "ended_at": last["observed_at"],
        "observation_count": len(points),
        "details": {"identity_status": "unidentified"},
    }


def build_summary(history: ObservationHistory, report_date: str) -> dict[str, Any]:
    day = history.read_day(report_date)
    run = max(day["run"], key=lambda row: row["completed_at"], default=None)
    observations = [row for row in day["observation"] if run and row["run_id"] == run["run_id"]]

    def group_by(field):
        groups = defaultdict(list)
        for row in observations:
            groups[row[field] or "未标定区域"].append(row)
        return [
            {field: key, "observation_count": len(group),
             "track_count": len({row["track_id"] for row in group}),
             "first_seen": min(row["observed_at"] for row in group),
             "last_seen": max(row["observed_at"] for row in group)}
            for key, group in groups.items()
        ]

    latest = sorted(observations, key=lambda row: (row["observed_at"], row["confidence"]), reverse=True)[:20]
    columns = ("track_id", "camera_id", "observed_at", "zone_id", "zone_name", "image_path", "confidence")
    return {
        "schema_version": 1,
        "report_date": report_date,
        "run_id": run["run_id"] if run else None,
        "quality": run["quality"] if run else "no_data",
        "identity_status": "unidentified",
        "warning": ("当前检测和身份均为实验链路结果，不应用于健康或安全结论。" if run
                    else "当天没有已入库的历史观测。"),
        "totals": {"observation_count": len(observations),
                   "track_count": len({row["track_id"] for row in observations}),
                   "camera_count": len({row["camera_id"] for row in observations})},
        "zones": sorted(group_by("zone_name"), key=lambda row: (row["observation_count"], row["zone_name"]), reverse=True),
        "cameras": sorted(group_by("camera_id"), key=lambda row: row["camera_id"]),
        "latest_observations": [{key: row[key] for key in columns} for row in latest],
    }


def render_daily_video(
    *,
    frames: list[FrameRecord],
    observations: list[dict[str, Any]],
    output_path: Path,
    work_root: Path,
    fps: int = 6,
) -> dict[str, Any]:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise TrainingDataError("生成轨迹视频需要Pillow") from error
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise TrainingDataError("找不到ffmpeg，无法生成轨迹视频")
    if fps <= 0:
        raise TrainingDataError("fps必须大于0")
    font_candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
    ]
    font_path = next((path for path in font_candidates if path.is_file()), None)
    display_font = ImageFont.truetype(str(font_path), 13) if font_path else ImageFont.load_default()
    header_font = ImageFont.truetype(str(font_path), 14) if font_path else ImageFont.load_default()
    by_camera: dict[str, list[FrameRecord]] = defaultdict(list)
    for frame in frames:
        by_camera[frame.camera_id].append(frame)
    cameras = sorted(by_camera)
    if not cameras:
        raise TrainingDataError("没有可生成视频的抽帧")
    obs_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        obs_by_image[row["image_path"]].append(row)
    starts = [frame.observed_at for frame in frames]
    start, end = min(starts), max(starts)
    interval = 5
    timeline: list[datetime] = []
    cursor = start
    while cursor <= end:
        timeline.append(cursor)
        cursor += timedelta(seconds=interval)
    columns = min(2, len(cameras))
    rows = math.ceil(len(cameras) / columns)
    cell_w, cell_h, header = 480, 270, 26
    render_dir = work_root / f"video-frames-{_stable_id('render', output_path) }"
    if render_dir.exists():
        shutil.rmtree(render_dir)
    render_dir.mkdir(parents=True)
    histories: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    indices = {camera: 0 for camera in cameras}
    ordered = {camera: sorted(rows_, key=lambda item: item.observed_at) for camera, rows_ in by_camera.items()}
    try:
        for output_index, moment in enumerate(timeline, 1):
            canvas = Image.new("RGB", (columns * cell_w, rows * (cell_h + header)), (16, 16, 16))
            draw = ImageDraw.Draw(canvas)
            for camera_index, camera in enumerate(cameras):
                camera_frames = ordered[camera]
                while indices[camera] + 1 < len(camera_frames) and camera_frames[indices[camera] + 1].observed_at <= moment:
                    indices[camera] += 1
                frame = camera_frames[indices[camera]]
                fresh = 0 <= (moment - frame.observed_at).total_seconds() <= 8
                x0 = (camera_index % columns) * cell_w
                y0 = (camera_index // columns) * (cell_h + header)
                draw.text(
                    (x0 + 6, y0 + 5),
                    f"{camera}  {moment.isoformat(timespec='seconds')}",
                    fill=(240, 240, 240),
                    font=header_font,
                )
                if not fresh:
                    draw.text((x0 + 150, y0 + 120), "NO FRAME", fill=(180, 180, 180))
                    continue
                with Image.open(frame.image_path) as source:
                    view = source.convert("RGB").resize((cell_w, cell_h))
                canvas.paste(view, (x0, y0 + header))
                cell_draw = ImageDraw.Draw(canvas)
                for observation in obs_by_image.get(str(frame.image_path), []):
                    sx, sy = cell_w / frame.width, cell_h / frame.height
                    x1, y1, x2, y2 = observation["xyxy"]
                    box = (x0 + x1 * sx, y0 + header + y1 * sy, x0 + x2 * sx, y0 + header + y2 * sy)
                    cell_draw.rectangle(box, outline=(255, 210, 0), width=3)
                    zone_label = (
                        observation["zone_name"]
                        if font_path
                        else observation["zone_id"] or "unmapped"
                    )
                    label = f"{observation['track_id'].split(':')[-1]} {zone_label}"
                    cell_draw.text(
                        (box[0], max(y0 + header, box[1] - 16)),
                        label,
                        fill=(255, 230, 0),
                        font=display_font,
                    )
                    history = histories[observation["track_id"]]
                    history.append((str(frame.image_path), observation["center"][0], observation["center"][1]))
                    del history[:-12]
                    points = [(x0 + px * cell_w, y0 + header + py * cell_h) for _, px, py in history]
                    if len(points) > 1:
                        cell_draw.line(points, fill=(0, 230, 255), width=3)
            canvas.save(render_dir / f"frame_{output_index:06d}.jpg", quality=88)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(fps),
            "-i", str(render_dir / "frame_%06d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        if result.returncode != 0 or not output_path.is_file():
            raise TrainingDataError(f"ffmpeg生成视频失败：{result.stderr[-1000:]}")
    finally:
        if render_dir.exists():
            shutil.rmtree(render_dir)
    return {
        "video": str(output_path.resolve()),
        "frame_count": len(timeline),
        "camera_count": len(cameras),
        "fps": fps,
        "speedup": interval * fps,
    }


def run_pipeline(
    *,
    image_root: Path,
    detections_file: Path,
    output_root: Path,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    zones_file: Path | None = None,
    camera_map_file: Path | None = None,
    timezone_name: str = "Asia/Hong_Kong",
    render_video: bool = True,
) -> dict[str, Any]:
    camera_map = load_camera_map(camera_map_file)
    zones = load_zones(zones_file)
    frames, _ = load_frames(
        image_root=image_root,
        detections_file=detections_file,
        camera_map=camera_map,
        timezone_name=timezone_name,
    )
    observations, tracks = assign_tracks(frames, zones=zones)
    events = build_zone_events(observations)
    fingerprint = hashlib.sha256(
        detections_file.read_bytes()
        + json.dumps(camera_map, sort_keys=True).encode()
        + json.dumps(
            {key: [(zone.zone_id, zone.name, zone.polygon) for zone in value] for key, value in zones.items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    run_id = f"pipeline-{fingerprint}"
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    first_detection = next((item for frame in frames for item in frame.detections), {})
    run = {
        "run_id": run_id,
        "created_at": now,
        "completed_at": now,
        "source_root": str(image_root.resolve()),
        "detections_file": str(detections_file.resolve()),
        "detection_model": first_detection.get("model"),
        "detection_confidence": None,
        "quality": "experimental_unverified",
    }
    history = ObservationHistory(history_dir)
    dates = sorted({_iso(frame.observed_at)[:10] for frame in frames})
    run["status"] = "complete"
    observation_rows = [
        {**{key: value for key, value in row.items() if key not in ("xyxy", "center")},
         "run_id": run_id,
         "observation_id": _stable_id("obs", row["track_id"], row["observed_at"], row["xyxy"]),
         **dict(zip(("x1", "y1", "x2", "y2"), row["xyxy"])),
         **dict(zip(("center_x_normalized", "center_y_normalized"), row["center"]))}
        for row in observations
    ]
    event_rows = [
        {**{key: value for key, value in row.items() if key != "details"},
         "run_id": run_id, "details_json": json.dumps(row["details"], ensure_ascii=False)}
        for row in events
    ]
    history.replace_run(run=run, tracks=[{**row, "run_id": run_id} for row in tracks],
                        observations=observation_rows, events=event_rows, dates=dates)
    output_root.mkdir(parents=True, exist_ok=True)
    reports = []
    for report_date in dates:
        summary = build_summary(history, report_date)
        report_dir = output_root / report_date
        report_dir.mkdir(parents=True, exist_ok=True)
        json_path = report_dir / "daily-summary.json"
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        video_path = report_dir / "daily-trajectories.mp4" if render_video else None
        video_result = None
        if video_path is not None:
            day_frames = [frame for frame in frames if _iso(frame.observed_at).startswith(report_date)]
            day_observations = [row for row in observations if row["observed_at"].startswith(report_date)]
            video_result = render_daily_video(
                frames=day_frames,
                observations=day_observations,
                output_path=video_path,
                work_root=output_root,
            )
        history.save_report({
            "report_date": report_date, "run_id": run_id,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "json_path": str(json_path.resolve()),
            "video_path": str(video_path.resolve()) if video_path else None,
            "summary_json": json.dumps(summary, ensure_ascii=False),
        })
        reports.append({"date": report_date, "summary": str(json_path.resolve()), "video": video_result})
    return {
        "status": "complete",
        "quality": "experimental_unverified",
        "run_id": run_id,
        "frame_count": len(frames),
        "detection_count": len(observations),
        "track_count": len(tracks),
        "event_count": len(events),
        "history_dir": str(history_dir.resolve()),
        "reports": reports,
    }
