"""Render one dated NAS recording timeline per camera using OpenVINO and FFmpeg."""

from collections import Counter, defaultdict
from bisect import bisect_left
from datetime import datetime
from math import ceil, hypot
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
from openvino import Core
from cat_colors import CALICO_ID, cat_color
from realtime_locator import _classify
from trajectory_job import DEFAULT_TRAIL
from room_labels import draw_room
from cat_observer.recordings import recording_paths

WIDTH, HEIGHT = 576, 320
SAMPLE_FPS, VIDEO_FPS = 3, 60
RENDER_SCALE = 2
RENDER_WIDTH, RENDER_HEIGHT = WIDTH * RENDER_SCALE, HEIGHT * RENDER_SCALE
TITLE_HEIGHT = 30 * RENDER_SCALE
TRAIL_LINE_WIDTH = 2 * RENDER_SCALE
ARCHIVE_SIZE_RATIO, MOBILE_SIZE_RATIO = .60, .18


class TrailOverlay:
    """Retain trail pixels and their output frame for one camera."""

    def __init__(self, style):
        self.color = np.zeros((RENDER_HEIGHT, RENDER_WIDTH, 3), dtype=np.uint8)
        self.drawn_frame = np.zeros((RENDER_HEIGHT, RENDER_WIDTH), dtype=np.int32)
        self.coverage = np.zeros((RENDER_HEIGHT, RENDER_WIDTH), dtype=np.uint8)
        self.calico = np.zeros((RENDER_HEIGHT, RENDER_WIDTH), dtype=bool)
        self.previous = {}
        self.transparency = style["transparency"] / 100
        self.fade_frames = ceil(min(style["fade_after"], 86401) * VIDEO_FPS)
        self.jump_distance = style["jump_distance"]

    def add(self, label, center, slot, previous_slot, frame):
        last = self.previous.get(label)
        start = center
        if last is not None and last[0] == previous_slot and hypot(
            center[0] - last[1][0], center[1] - last[1][1]
        ) <= self.jump_distance:
            start = last[1]
        self.previous[label] = slot, center

        ax, ay = (value * RENDER_SCALE for value in start)
        bx, by = (value * RENDER_SCALE for value in center)
        radius = TRAIL_LINE_WIDTH / 2
        margin = ceil(radius + .5)
        left, right = max(0, min(ax, bx) - margin), min(RENDER_WIDTH, max(ax, bx) + margin + 1)
        top, bottom = max(0, min(ay, by) - margin), min(RENDER_HEIGHT, max(ay, by) + margin + 1)
        if left >= right or top >= bottom:
            return
        yy, xx = np.ogrid[top:bottom, left:right]
        dx, dy = bx - ax, by - ay
        if dx or dy:
            fraction = np.clip(((xx - ax) * dx + (yy - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        else:
            fraction = 0.0
        distance = np.hypot(xx - ax - fraction * dx, yy - ay - fraction * dy)
        coverage = np.rint(255 * np.clip(radius + .5 - distance, 0, 1)).astype(np.uint8)
        mask = coverage != 0
        region = np.s_[top:bottom, left:right]
        self.color[region][mask] = cat_color(label, 0)
        self.drawn_frame[region][mask] = frame
        np.maximum(self.coverage[region], coverage, out=self.coverage[region])
        self.calico[region][mask] = label == CALICO_ID

    def draw(self, panel, frame):
        pixels = cv2.findNonZero(self.coverage)
        if pixels is None:
            return
        x, y = pixels[:, 0].T
        color = self.color[y, x]
        color[self.calico[y, x]] = cat_color(CALICO_ID, frame / VIDEO_FPS)
        fade = np.clip((frame - self.drawn_frame[y, x] - self.fade_frames) / VIDEO_FPS, 0, 1)
        opacity = (self.coverage[y, x] * (1 - self.transparency * fade) / 255)[:, None]
        panel[y, x] = np.rint(panel[y, x] * (1 - opacity) + color * opacity)


def recordings(root, day, aliases=None):
    sources = defaultdict(list)
    midnight = datetime.combine(day, datetime.min.time())
    for camera, path in recording_paths(root, f"{day:%Y%m%d}", aliases):
        match = re.fullmatch(r"(\d{14})-(\d+)\.mp4", path.name)
        if match:
            start = int((datetime.strptime(match[1], "%Y%m%d%H%M%S") - midnight).total_seconds())
            sources[camera].append((start, start + int(match[2]), path))
    return {name: sorted(items) for name, items in sorted(sources.items())}


def clock(slot, fps=SAMPLE_FPS):
    seconds, ms = divmod(round(slot * 1000 / fps), 1000)
    return f"{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}.{ms:03}"


def sample_frames(ffmpeg, clips, left, right, counts, slots=None, fps=SAMPLE_FPS, *, rotation=0,
                  size=(WIDTH, HEIGHT)):
    width, height = size
    frame_bytes = width * height * 3
    until = left
    for start, end, path in clips:
        first, last = max(start, until), min(end, right)
        if first >= last:
            continue
        until = last
        if slots is not None:
            index = bisect_left(slots, first * fps)
            if index == len(slots) or slots[index] >= last * fps:
                continue
        count = (last - first) * fps
        device = os.environ.get("CAT_TRAJECTORY_VAAPI")
        modes = (True, False) if device else (False,)
        for hardware in modes:
            options = (["-hwaccel", "vaapi", "-hwaccel_output_format", "vaapi",
                        "-hwaccel_device", device] if hardware else ["-threads", "2"])
            flags = "fast_bilinear" if size == (WIDTH, HEIGHT) else "bicubic"
            resize = (f"scale_vaapi=w={width}:h={height},hwdownload,format=nv12" if hardware
                      else f"scale={width}:{height}:flags={flags}")
            if rotation == 180:
                resize += ",hflip,vflip"
            command = [
                ffmpeg, "-v", "error", "-nostdin", *options, "-ss", str(first - start),
                "-i", str(path), "-map", "0:v:0", "-an", "-filter_threads", "1",
                "-vf", f"fps={fps}:start_time=0,{resize},format=bgr24",
                "-frames:v", str(count), "-f", "rawvideo", "pipe:1",
            ]
            emitted = 0
            with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
                try:
                    for index in range(count):
                        data = decoder.stdout.read(frame_bytes)
                        if len(data) != frame_bytes:
                            break
                        emitted += 1
                        yield first * fps + index, np.frombuffer(data, np.uint8).reshape((height, width, 3))
                finally:
                    decoder.stdout.close()
                    status = decoder.wait()
            if emitted or not hardware:
                if status:
                    counts["decode_failed_clips"] += 1
                break


def start_encoder(ffmpeg, target):
    return subprocess.Popen(
        [ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{RENDER_WIDTH}x{RENDER_HEIGHT + TITLE_HEIGHT}", "-r", str(VIDEO_FPS), "-i", "pipe:0", "-an",
         "-c:v", "libx264", "-threads", "2", "-preset", "superfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
        stdin=subprocess.PIPE,
    )


def compress_video(ffmpeg, source, target, bitrate, *, mobile=False):
    options = [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(source), "-an",
               "-c:v", "libx264", "-preset", "superfast", "-threads", "2", "-pix_fmt", "yuv420p",
               "-b:v", str(bitrate)]
    if mobile:
        options += ["-vf", "fps=30,scale=576:350:flags=bicubic"]
    passlog = ["-passlogfile", str(target.with_suffix(".x264-pass"))]
    subprocess.run([*options, *passlog, "-pass", "1", "-f", "null", os.devnull], check=True)
    subprocess.run([*options, *passlog, "-pass", "2", "-movflags", "+faststart", str(target)], check=True)


def publish_video(ffmpeg, reference, target, kept_frames, *, mobile):
    reference_bytes = reference.stat().st_size
    bits_per_second = reference_bytes * 8 * VIDEO_FPS / kept_frames
    mobile_target = target.with_name(f"{target.stem}__mobile.mp4")
    result = {"file": target.name, "reference_bytes": reference_bytes}
    with TemporaryDirectory(prefix=".compress-", dir=target.parent) as temporary:
        archive = Path(temporary) / target.name
        compress_video(ffmpeg, reference, archive, round(bits_per_second * ARCHIVE_SIZE_RATIO))
        result["archive_bytes"] = archive.stat().st_size
        if mobile:
            portable = Path(temporary) / mobile_target.name
            compress_video(ffmpeg, reference, portable, round(bits_per_second * MOBILE_SIZE_RATIO), mobile=True)
            result.update(mobile_file=mobile_target.name, mobile_bytes=portable.stat().st_size)
            if os.name == "posix":
                portable.chmod(0o660)
            portable.replace(mobile_target)
        if os.name == "posix":
            archive.chmod(0o660)
        archive.replace(target)
    return result


def classified_cats(image, classifier, cats, *, classify=None):
    hits = {}
    uncertain = False
    for item in cats:
        x1, y1, x2, y2 = item["xyxy"]
        if min(x2 - x1, y2 - y1) < 8:
            continue
        if classify is None:
            dx, dy = round(.12 * (x2 - x1)), round(.12 * (y2 - y1))
            crop = image[max(0, y1 - dy):min(HEIGHT, y2 + dy), max(0, x1 - dx):min(WIDTH, x2 + dx)]
            slug, score = classifier(crop)
        else:
            slug, score = classify(image, item["xyxy"])
        if score < .70:
            uncertain = True
            continue
        weight = score * item["confidence"]
        if slug not in hits or weight > hits[slug][0]:
            hits[slug] = weight, (x1, y1, x2, y2), item["confidence"], score
    return hits, uncertain


def render_camera(day, camera, observations, job, ffmpeg, report, left, right, trail=None, timeline_fps=SAMPLE_FPS,
                  *, mobile=True, room=None, font_path=None):
    counts, sightings = Counter(), Counter()
    target = job / f"{camera}.mp4"
    partial = target.with_suffix(".part.mp4")
    overlay = TrailOverlay(DEFAULT_TRAIL if trail is None else trail)
    encoder, last_report = None, 0
    try:
        for slot, image, hits in observations:
            counts["sampled_frames"] += 1
            if monotonic() - last_report >= 30:
                report(camera=camera, through=clock(slot, timeline_fps), camera_samples=counts["sampled_frames"],
                       encoding=None)
                last_report = monotonic()
            if not hits:
                counts["uncertain_frames" if hits is None else "no_cat_frames"] += 1
                continue
            canvas = np.full((RENDER_HEIGHT + TITLE_HEIGHT, RENDER_WIDTH, 3), 20, np.uint8)
            frame = counts["kept_frames"]
            display_seconds = frame / VIDEO_FPS
            panel = canvas[TITLE_HEIGHT:]
            panel[:] = image
            for slug, (_, (x1, y1, x2, y2), *details) in hits.items():
                sightings[slug] += 1
                previous_slot = details[0] if len(details) == 1 else slot - 1
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                overlay.add(slug, center, slot, previous_slot, frame)
            overlay.draw(panel, frame)
            for slug, (_, (x1, y1, x2, y2), *_) in hits.items():
                x1, y1, x2, y2 = (value * RENDER_SCALE for value in (x1, y1, x2, y2))
                color = cat_color(slug, display_seconds)
                text_at = (x1, max(33, y1 - 8))
                outline = (245, 245, 245) if max(color) < 85 else (20, 20, 20)
                cv2.rectangle(panel, (x1, y1), (x2, y2), outline, 6, cv2.LINE_AA)
                cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                cv2.putText(panel, slug, text_at, 0, .9, outline, 5, cv2.LINE_AA)
                cv2.putText(panel, slug, text_at, 0, .9, color, 2, cv2.LINE_AA)
            left_x = draw_room(canvas, room or camera, TITLE_HEIGHT, font_path, camera)
            cv2.putText(canvas, f"{day}  {clock(slot, timeline_fps)}", (left_x, 40), 0, .95,
                        (245, 245, 245), 2, cv2.LINE_AA)
            if encoder is None:
                encoder = start_encoder(ffmpeg, partial)
            encoder.stdin.write(canvas.tobytes())
            counts["kept_frames"] += 1
    finally:
        observations.close()
        if encoder is not None:
            try:
                encoder.stdin.close()
            finally:
                status = encoder.wait()
    products = {"file": None}
    if encoder is not None:
        if status or not partial.stat().st_size:
            raise RuntimeError(f"{camera} FFmpeg 编码失败")
        report(camera=camera, encoding="compressing")
        products = publish_video(ffmpeg, partial, target, counts["kept_frames"], mobile=mobile)
        partial.unlink()
    return {
        "kept_frames": counts["kept_frames"],
        "duration_seconds": counts["kept_frames"] / VIDEO_FPS,
        "identities": dict(sightings), **products,
    }


def model_loader():
    cv2.setNumThreads(1)
    core = Core()
    def compile_model(path):
        path = path if path.is_file() else next(path.glob("*.xml"), None)
        if path is None:
            raise ValueError("未找到 OpenVINO XML 模型")
        if os.environ.get("CAT_TRAJECTORY_GPU") == "1":
            try:
                model = core.compile_model(str(path), "GPU", {"PERFORMANCE_HINT": "LATENCY"})
                print(f"{path.name}: OpenVINO GPU", flush=True)
                return model
            except RuntimeError as error:
                print(f"{path.name}: GPU unavailable, using CPU: {error}", flush=True)
        return core.compile_model(str(path), "CPU", {"INFERENCE_NUM_THREADS": 3, "PERFORMANCE_HINT": "LATENCY"})
    return compile_model


def load_models(detector_path, classifier_path, identity_names):
    compile_model = model_loader()
    detector, classifier = compile_model(detector_path), compile_model(classifier_path)
    if classifier.output().shape[-1] != len(identity_names) or not identity_names:
        raise ValueError("classifier_names 须与身份模型输出一致")
    return detector, lambda crop: _classify(classifier, crop, identity_names)
