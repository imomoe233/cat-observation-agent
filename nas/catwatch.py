"""Render numbered WeChat previews with the currently deployed NAS models."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from urllib.parse import quote
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from cat_colors import CALICO_ID, cat_color, text_on_color
from identity_feedback import FeedbackStore, CONFIRM_WINDOW, configured_names
import realtime_locator as locator
from room_labels import draw_room
from cat_observer.camera_health import capture, diagnose, load_config

FRAME_SUPPLEMENT_THRESHOLD = 0.70
ZONE = ZoneInfo(os.getenv("CAT_OBSERVER_TIMEZONE", "UTC"))


def grab(url):
    try:
        task = capture(url, 18)
        if task.returncode == 0 and task.stdout:
            return datetime.now(ZONE), task.stdout
        return None, b""
    except (subprocess.SubprocessError, OSError):
        return None, b""


def draw(frame, box, label, color, *, outline=False):
    x1, y1, x2, y2 = box
    if outline:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (245, 245, 245), 5)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(label, font, .6, 2)
    x = max(0, min(x1, frame.shape[1] - width - 4))
    y = max(height + 3, y1 - 6)
    cv2.rectangle(frame, (x, y - height - 3), (x + width + 4, y + baseline), color, -1)
    cv2.putText(frame, label, (x + 2, y), font, .6, text_on_color(color), 2, cv2.LINE_AA)


def compose_preview(previews, font_path=None):
    """Place every camera in one image so delivery needs only one attachment."""
    width = min(1280, max(frame.shape[1] for _, frame in previews))
    panels = []
    for camera, frame in previews:
        height = max(1, round(frame.shape[0] * width / frame.shape[1]))
        image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
        draw_room(panel, camera, 32, font_path)
        panels.append(panel)
    return cv2.vconcat(panels)


def run(config_path, private, *, dry_run=False, show_empty_frames=None):
    config = locator.load_config(config_path)
    models = locator.FrameModels(config_path, config)
    rtsp = (config.get("rtsp_base_url") or "rtsp://127.0.0.1:8554").rstrip("/")
    streams = {name: f"{rtsp}/{quote(config.get('source_streams', {}).get(name, name), safe='')}" for name in config["streams"]}
    preview_dir = (private / "previews").resolve()
    if show_empty_frames is None:
        show_empty_frames = config.get("show_empty_frames", False)

    identity_min = float(config.get("identity_confidence", .55))
    detection_min = float(config.get("detection_confidence", .20))
    store = FeedbackStore(private / "identity-feedback", configured_names(config))
    if not dry_run:
        store.prune()
        preview_dir.mkdir(parents=True, exist_ok=True)
        for path in preview_dir.glob("wechat-boxed-*.jpg"):
            if path.stat().st_mtime + CONFIRM_WINDOW < time.time():
                path.unlink(missing_ok=True)
    report = []
    previews = []
    failed = []
    captured = set()
    detected = 0
    empty_frames = 0
    supplement_candidates = 0
    manual_numbers_shown = False
    preview_time = time.time()
    with ThreadPoolExecutor(max_workers=max(1, len(streams))) as pool:
        for camera, (at, jpeg) in zip(streams, pool.map(grab, streams.values())):
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR) if jpeg else None
            label = config["streams"].get(camera, camera)
            if frame is None:
                failed.append(label)
                continue
            if config.get("camera_rotations", {}).get(camera) == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
                encoded, jpeg_data = cv2.imencode(".jpg", frame)
                if not encoded:
                    failed.append(label)
                    continue
                jpeg = jpeg_data.tobytes()
            captured.add(camera)
            detections = models.objects(frame, detection_min)
            furniture = [item for item in detections if item["class_name"] != "cat"]
            candidates = []
            for item in detections:
                if item["class_name"] != "cat":
                    continue
                identity, score = models.classify(frame, item["xyxy"])
                candidates.append({
                    "identity": identity if score >= identity_min else None,
                    "id_conf": score, "det_conf": item["confidence"], "xyxy": item["xyxy"],
                    "relation": locator._relation(item, furniture, frame.shape),
                })
            detected += len(candidates)
            empty_frames += not candidates
            needs_review = any(min(item["det_conf"], item["id_conf"]) < FRAME_SUPPLEMENT_THRESHOLD
                               for item in candidates)
            supplement_candidates += needs_review
            if dry_run or (not candidates and not show_empty_frames):
                continue
            photo, numbers = store.add_frame(
                camera=camera, captured_at=at.isoformat(), video_id=f"wechat-{camera}-{at:%Y%m%d-%H}",
                jpeg=jpeg, detections=candidates, include_frame_number=True,
            )
            saved = False
            if needs_review:
                try:
                    saved = store.save_review_frame(photo, private / "frame-review") in {"saved", "duplicate"}
                except (OSError, sqlite3.Error) as error:
                    print(f"{camera}: 帧补充自动保存失败：{error}", file=sys.stderr)
            manual_numbers_shown |= not saved
            lines = []
            for number, candidate in zip(numbers, candidates):
                name = candidate["identity"]
                det, score = candidate["det_conf"], candidate["id_conf"]
                relation = candidate["relation"]
                weak = "（疑似）" if det < .4 else ""
                slug = name
                color = cat_color(slug, preview_time) if slug else ((90, 90, 90) if weak else (170, 90, 25))
                prefix = f"#{number} "
                draw(frame, candidate["xyxy"], f"{prefix}{slug or 'unknown'} ID {score:.2f} DET {det:.2f}",
                     color, outline=slug is not None and slug == CALICO_ID)
                location = relation["phrase"] if relation else ""
                lines.append(f"{prefix}{name or '身份未确定'} ID {score:.2f} DET {det:.2f} {location}{weak}".rstrip())
            footer = "FRAME SUPPLEMENT SAVED" if saved else f"FRAME F{photo}"
            if not candidates:
                footer = f"NO CAT DETECTED | {footer}"
            for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                cv2.putText(frame, footer, (8, frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, color, thickness, cv2.LINE_AA)
            status = "已自动添加到帧补充" if saved else f"整图 F{photo}"
            if not candidates:
                status = f"未检出猫 · {status}"
            if needs_review and not saved:
                status += " · 自动保存失败，可回复整图编号补存"
            report.extend([f"📷 {label} · {status}", *lines])
            previews.append((label, frame))
    diagnostics = diagnose(load_config(config_path), captured, datetime.now(ZONE).date().isoformat(),
                           review=private / "frame-review")
    if dry_run:
        return {"cameras": len(streams), "capture_failed": len(failed), "detections": detected,
                "empty_frames": empty_frames, "frame_supplement_candidates": supplement_candidates, "diagnostics": diagnostics}
    if report or failed or diagnostics:
        now = datetime.now(ZONE)
        header = [f"🐱 小猫巡检 · {now:%H:%M}"]
        if detected:
            header.append("回复编号确认身份，或在编号后加猫名纠正。多个编号用空格分隔，24 小时有效。")
        if manual_numbers_shown:
            header.append("回复 F 开头的整图编号留作 CVAT 补框。")
        if failed:
            report.append("取帧失败：" + "、".join(failed))
        report.extend(diagnostics)
        if previews:
            target = preview_dir / f"wechat-boxed-batch-{now:%Y%m%d%H%M%S%f}.jpg"
            if not cv2.imwrite(str(target), compose_preview(previews, config.get("font_path"))):
                raise OSError("无法保存巡检合图")
            report.append(f"MEDIA:{target}")
        print("\n".join(header + report))
    return None



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", type=Path, default=project / "config/realtime.json")
    parser.add_argument("--private", type=Path, default=project / "private")
    parser.add_argument("--dry-run", action="store_true", help="检查取帧和识别，不保存图片")
    parser.add_argument("--show-empty-frames", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    result = run(args.config, args.private, dry_run=args.dry_run, show_empty_frames=args.show_empty_frames)
    if result is not None:
        print(result)


if __name__ == "__main__":
    main()
