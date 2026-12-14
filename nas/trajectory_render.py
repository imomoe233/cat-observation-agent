"""Render one dated NAS recording timeline per camera using OpenVINO and FFmpeg."""

from collections import Counter, defaultdict
from bisect import bisect_left
from datetime import datetime
from math import ceil, hypot
import os
import re
import subprocess
from time import monotonic

import cv2
import numpy as np
from openvino import Core
from cat_colors import CALICO_ID, cat_color
from realtime_locator import _classify
from trajectory_job import DEFAULT_TRAIL

WIDTH, HEIGHT = 576, 320
SAMPLE_FPS, VIDEO_FPS = 3, 60
FRAME_BYTES = WIDTH * HEIGHT * 3


class TrailOverlay:
    """Retain trail pixels and their output frame for one camera."""

    def __init__(self, style):
        self.color = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.drawn_frame = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
        self.calico = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        self.previous = {}
        self.transparency = style["transparency"] / 100
        self.fade_frames = ceil(min(style["fade_after"], 86401) * VIDEO_FPS)
        self.jump_distance = style["jump_distance"]

    def add(self, label, center, slot, previous_slot, frame):
        color = cat_color(label, 0)
        calico = 255 if label == CALICO_ID else 0
        last = self.previous.get(label)
        if last is not None and last[0] == previous_slot and hypot(
            center[0] - last[1][0], center[1] - last[1][1]
        ) <= self.jump_distance:
            cv2.line(self.color, last[1], center, color, 1)
            cv2.line(self.drawn_frame, last[1], center, frame, 1)
            cv2.line(self.calico, last[1], center, calico, 1)
        cv2.circle(self.color, center, 2, color, -1)
        cv2.circle(self.drawn_frame, center, 2, frame, -1)
        cv2.circle(self.calico, center, 2, calico, -1)
        self.previous[label] = slot, center

    def draw(self, panel, frame):
        if cv2.countNonZero(self.calico):
            self.color[self.calico != 0] = cat_color(CALICO_ID, frame / VIDEO_FPS)
        fade_start = frame - self.fade_frames if self.transparency else 0
        cv2.copyTo(self.color, cv2.compare(self.drawn_frame, max(0, fade_start), cv2.CMP_GE), panel)
        if fade_start <= 0:
            return

        # Finish the linear fade one playback second after the delay.
        fade_end = fade_start - VIDEO_FPS
        if fade_end >= 0 and self.transparency < 1:
            stale = cv2.inRange(self.drawn_frame, 0, fade_end)
            if cv2.countNonZero(stale):
                blended = cv2.addWeighted(panel, self.transparency, self.color, 1 - self.transparency, 0)
                cv2.copyTo(blended, stale, panel)
        fading = cv2.findNonZero(cv2.inRange(self.drawn_frame, max(0, fade_end + 1), fade_start - 1))
        if fading is not None:
            x, y = fading[:, 0].T
            transparency = (self.transparency * (fade_start - self.drawn_frame[y, x]) / VIDEO_FPS)[:, None]
            panel[y, x] = np.rint(panel[y, x] * transparency + self.color[y, x] * (1 - transparency))


def recordings(root, day):
    sources = defaultdict(list)
    midnight = datetime.combine(day, datetime.min.time())
    for path in root.glob(f"*/cam_*/{day:%Y%m%d}/*.mp4"):
        match = re.fullmatch(r"(\d{14})-(\d+)\.mp4", path.name)
        if match:
            start = int((datetime.strptime(match[1], "%Y%m%d%H%M%S") - midnight).total_seconds())
            sources[path.parent.parent.name].append((start, start + int(match[2]), path))
    return {name: sorted(items) for name, items in sorted(sources.items())}


def clock(slot, fps=SAMPLE_FPS):
    seconds, ms = divmod(round(slot * 1000 / fps), 1000)
    return f"{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}.{ms:03}"


def sample_frames(ffmpeg, clips, left, right, counts, slots=None, fps=SAMPLE_FPS, *, rotation=0):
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
            resize = (f"scale_vaapi=w={WIDTH}:h={HEIGHT},hwdownload,format=nv12" if hardware
                      else f"scale={WIDTH}:{HEIGHT}:flags=fast_bilinear")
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
                        data = decoder.stdout.read(FRAME_BYTES)
                        if len(data) != FRAME_BYTES:
                            break
                        emitted += 1
                        yield first * fps + index, np.frombuffer(data, np.uint8).reshape((HEIGHT, WIDTH, 3))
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
         "-s", f"{WIDTH}x{HEIGHT+30}", "-r", str(VIDEO_FPS), "-i", "pipe:0", "-an",
         "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast", "-crf", "25",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
        stdin=subprocess.PIPE,
    )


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


def render_camera(day, camera, observations, job, ffmpeg, report, left, right, trail=None, timeline_fps=SAMPLE_FPS):
    counts, sightings = Counter(), Counter()
    target = job / f"{camera}.mp4"
    partial = target.with_suffix(".part.mp4")
    overlay = TrailOverlay(DEFAULT_TRAIL if trail is None else trail)
    encoder, last_report = None, 0
    try:
        for slot, image, hits in observations:
            counts["sampled_frames"] += 1
            if monotonic() - last_report >= 30:
                report(camera=camera, through=clock(slot, timeline_fps), camera_samples=counts["sampled_frames"])
                last_report = monotonic()
            if not hits:
                counts["uncertain_frames" if hits is None else "no_cat_frames"] += 1
                continue
            canvas = np.full((HEIGHT + 30, WIDTH, 3), 20, np.uint8)
            frame = counts["kept_frames"]
            display_seconds = frame / VIDEO_FPS
            panel = canvas[30:]
            panel[:] = image
            for slug, (_, (x1, y1, x2, y2), *details) in hits.items():
                sightings[slug] += 1
                previous_slot = details[0] if len(details) == 1 else slot - 1
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                overlay.add(slug, center, slot, previous_slot, frame)
            overlay.draw(panel, frame)
            for slug, (_, (x1, y1, x2, y2), *_) in hits.items():
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                color = cat_color(slug, display_seconds)
                text_at = (x1, max(19, y1 - 5))
                if slug == CALICO_ID:
                    cv2.rectangle(panel, (x1, y1), (x2, y2), (245, 245, 245), 4)
                    cv2.putText(panel, slug, text_at, 0, .54, (245, 245, 245), 4, cv2.LINE_AA)
                cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
                cv2.circle(panel, center, 4, color, -1, cv2.LINE_AA)
                cv2.putText(panel, slug, text_at, 0, .54, color, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{camera}  {day}  {clock(slot, timeline_fps)}", (8, 20), 0, .51, (245, 245, 245), 1)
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
    if encoder is not None:
        if status or not partial.stat().st_size:
            raise RuntimeError(f"{camera} FFmpeg 编码失败")
        partial.replace(target)
    return {
        **{k: counts[k] for k in ("sampled_frames", "kept_frames", "no_cat_frames",
                                 "uncertain_frames", "decode_failed_clips")},
        "unavailable_frames": (right - left) * SAMPLE_FPS - counts["sampled_frames"],
        "duration_seconds": counts["kept_frames"] / VIDEO_FPS,
        "identities": dict(sightings), "file": target.name if encoder is not None else None,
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
