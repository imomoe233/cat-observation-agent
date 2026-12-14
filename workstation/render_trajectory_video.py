"""Stream daily recordings into separate 60 fps replays of identified cats."""

import argparse
from collections import Counter, defaultdict, deque
from datetime import date, datetime
from heapq import merge
from itertools import groupby, islice
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from ultralytics import YOLO


WIDTH, HEIGHT = 576, 320
SAMPLE_FPS, OUTPUT_FPS = 3, 60
def color_for(identity):
    from hashlib import sha256

    return tuple(65 + value % 191 for value in sha256(identity.encode()).digest()[:3])


CLIP = re.compile(r"(\d{14})-(\d+)\.mp4")


def recordings(root, day):
    cameras = defaultdict(list)
    for path in root.glob(f"*/cam_*/{day:%Y%m%d}/*.mp4"):
        match = CLIP.fullmatch(path.name)
        if not match:
            continue
        start = (datetime.strptime(match[1], "%Y%m%d%H%M%S") - day).total_seconds()
        cameras[path.parent.parent.name].append((start, start + int(match[2]), path))
    return {name: sorted(clips) for name, clips in sorted(cameras.items())}


def sample_camera(name, clips, start, stop):
    """Read a raw 3 fps pipe. The pipe bounds memory and needs no image files."""
    until = start
    for left, right, path in clips:
        first, end = max(left, start, until), min(right, stop)
        if first >= end:
            continue
        first_slot = round(first * SAMPLE_FPS)
        count = round((end - first) * SAMPLE_FPS)
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                   "-ss", str(first - left), "-i", str(path), "-map", "0:v:0", "-an",
                   "-vf", f"fps={SAMPLE_FPS}:start_time=0,scale={WIDTH}:{HEIGHT},format=bgr24",
                   "-frames:v", str(count), "-f", "rawvideo", "pipe:1"]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
            for index in range(count):
                raw = decoder.stdout.read(WIDTH * HEIGHT * 3)
                if not raw:
                    break
                if len(raw) != WIDTH * HEIGHT * 3:
                    raise RuntimeError(f"帧数据不完整：{path.name}")
                frame = np.frombuffer(raw, np.uint8).reshape((HEIGHT, WIDTH, 3))
                yield first_slot + index, name, frame
            if decoder.wait():
                raise RuntimeError(f"无法读取录像：{path.name}")
        until = end


def recognize(detector, classifier, groups, device):
    images = [item[2] for group in groups for item in group]
    class_id = next((idx for idx, name in detector.names.items() if name == "cat"), None)
    if class_id is None:
        raise ValueError("检测模型必须包含 cat 类")
    results = detector.predict(images, imgsz=640, device=device, half=device != "cpu", conf=.42,
                               classes=[class_id], max_det=12, verbose=False)
    objects = []
    crops = []
    for index, result in enumerate(results):
        for x1, y1, x2, y2, score, _ in result.boxes.data.cpu().tolist():
            x1, y1 = max(0, round(x1)), max(0, round(y1))
            x2, y2 = min(WIDTH, round(x2)), min(HEIGHT, round(y2))
            if min(x2 - x1, y2 - y1) >= 8:
                crops.append(images[index][y1:y2, x1:x2])
                objects.append((index, (x1, y1, x2, y2), score))
    identities = (classifier.predict(crops, imgsz=224, device=device, half=device != "cpu", batch=64, verbose=False)
                  if crops else [])
    seen = defaultdict(dict)
    for i, ((index, box, confidence), identity) in enumerate(zip(objects, identities, strict=True)):
        cat = identity.names[identity.probs.top1]
        score = float(identity.probs.top1conf)
        cat = cat if score >= .70 else None
        key = cat or f"unknown-{i}"
        weight = confidence * score
        if key not in seen[index] or seen[index][key][0] < weight:
            seen[index][key] = (weight, cat, box)
    return seen


def encode(output, width, height):
    return subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
         "-pixel_format", "bgr24", "-video_size", f"{width}x{height}", "-framerate", str(OUTPUT_FPS),
         "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(output)], stdin=subprocess.PIPE,
    )


def render(args):
    cv2.setNumThreads(1)
    start = datetime.fromisoformat(f"{args.date}T{args.start}")
    day = datetime.combine(args.date, datetime.min.time())
    left = (start - day).total_seconds()
    right = ((datetime.fromisoformat(f"{args.date}T{args.end}") - day).total_seconds()
             if args.end else 86400)
    if not 0 <= left < right <= 86400 or left % 1 or right % 1:
        raise ValueError("时间范围须为当日的整秒时点，且开始早于结束")
    sources = recordings(args.recordings, day)
    if not sources:
        raise ValueError("所选日期没有可用录像")
    report_path = args.output.with_suffix(".json")
    outputs = {camera: args.output.with_name(f"{args.output.stem}__{camera}.mp4") for camera in sources}
    partials = {camera: output.with_suffix(".part.mp4") for camera, output in outputs.items()}
    for path in (report_path, *outputs.values(), *partials.values()):
        if path.exists():
            raise FileExistsError(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    detector, classifier = YOLO(str(args.detector)), YOLO(str(args.classifier))
    camera_numbers = {name: i for i, name in enumerate(sources, 1)}
    streams = merge(*(sample_camera(name, clips, left, right) for name, clips in sources.items()),
                    key=lambda row: row[:2])
    groups = (list(items) for _, items in groupby(streams, key=lambda row: row[0]))
    previous, trails = {}, {}
    sampled, written, no_cat, uncertain = Counter(), Counter(), Counter(), Counter()
    sightings, linked = defaultdict(Counter), defaultdict(Counter)
    encoders = {}
    try:
        while batch := list(islice(groups, 24)):
            results = recognize(detector, classifier, batch, args.device)
            for number, (step, camera, image) in enumerate(item for group in batch for item in group):
                sampled[camera] += 1
                hits = tuple(results.get(number, {}).values())
                if not hits:
                    no_cat[camera] += 1
                    continue
                if any(cat is None for _, cat, _ in hits):
                    uncertain[camera] += 1
                    continue
                canvas = np.full((HEIGHT + 30, WIDTH, 3), 20, np.uint8)
                canvas[30:] = image
                panel = canvas[30:]
                for _, cat, (x1, y1, x2, y2) in hits:
                    color = color_for(cat)
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    sightings[camera][cat] += 1
                    key = (camera, cat)
                    if previous.get(key) != step - 1:
                        trails[key] = deque(maxlen=180)
                    trails[key].append(center)
                    previous[key] = step
                    if len(trails[key]) > 1:
                        linked[camera][cat] += 1
                        cv2.polylines(panel, [np.array(trails[key], np.int32)], False, color, 3, cv2.LINE_AA)
                    cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(panel, center, 4, color, -1, cv2.LINE_AA)
                    cv2.putText(panel, cat, (x1, max(19, y1 - 5)),
                                0, .54, color, 2, cv2.LINE_AA)
                millis = round(step * 1000 / SAMPLE_FPS)
                seconds, ms = divmod(millis, 1000)
                clock = f"{seconds//3600:02}:{seconds%3600//60:02}:{seconds%60:02}.{ms:03}"
                cv2.putText(canvas, f"CAM {camera_numbers[camera]}  {args.date}  {clock}", (9, 20),
                            0, .56, (245, 245, 245), 2, cv2.LINE_AA)
                if camera not in encoders:
                    encoders[camera] = encode(partials[camera], WIDTH, HEIGHT + 30)
                encoders[camera].stdin.write(canvas.tobytes())
                written[camera] += 1
            if sum(sampled.values()) % 5760 == 0:
                print(f"已识别 {sum(sampled.values())} 帧，成片保留 {sum(written.values())} 帧", flush=True)
    finally:
        for encoder in encoders.values():
            encoder.stdin.close()
        statuses = {camera: encoder.wait() for camera, encoder in encoders.items()}
    if any(statuses.values()):
        raise RuntimeError(f"视频编码失败：{statuses}")
    for camera in encoders:
        partials[camera].rename(outputs[camera])
    expected_samples = round((right - left) * SAMPLE_FPS)
    report = {
        "date": str(args.date), "start": args.start, "end": args.end,
        "sample_fps": SAMPLE_FPS, "video_fps": OUTPUT_FPS,
        "cameras": {
            camera: {
                "sampled_frames": sampled[camera], "kept_frames": written[camera],
                "no_cat_frames": no_cat[camera], "uncertain_frames": uncertain[camera],
                "unavailable_frames": expected_samples - sampled[camera],
                "observations": sightings[camera], "connected_segments": linked[camera],
                "duration_seconds": written[camera] / OUTPUT_FPS,
                "file": str(outputs[camera].resolve()) if written[camera] else None,
            } for camera in sources
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--start", default="00:00:00")
    parser.add_argument("--end", help="可选结束时间 HH:MM:SS，默认为当天结束")
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True, help="输出基名，每路另加摄像头后缀")
    render(parser.parse_args())
