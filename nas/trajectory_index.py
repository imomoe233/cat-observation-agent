"""Index sealed recording hours in CSV and replay their detections without model calls."""

from cat_observer.camera_health import room_names
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
from heapq import merge
import json
from pathlib import Path

import cv2
import numpy as np

from offline_inference import detect_classes
from trajectory_litter import TIMELINE_FPS
from trajectory_render import (
    HEIGHT, RENDER_HEIGHT, RENDER_WIDTH, SAMPLE_FPS, WIDTH, classified_cats, clock, recordings, render_camera, sample_frames,
)

HOUR = 3600
STILL_PIXELS = 8
LITTER_FPS = 10
BASE_POSITIONS = (0, 3, 7)  # Three samples on the 100 ms input grid per second.
FIELDS = ("slot", "time", "camera", "label", "center_x", "center_y", "x1", "y1",
          "x2", "y2", "det_conf", "identity_conf", "previous_slot", "in_litter_box", "render_eligible")
FURNITURE_FIELDS = ("slot", "time", "camera", "objects")


def scene_sample(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (144, 80), interpolation=cv2.INTER_AREA)


def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2


def in_litter_box(center, litter_boxes):
    x, y = center
    return any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in litter_boxes)


def adaptive_observations(frames, models, counts, litter_class, *, split=False, record_furniture=None):
    """Consume a single 10 Hz stream and raise inference frequency as soon as a cat enters."""
    previous = {}
    stable_since = last_slot = last_renderable = None
    last_scene = None
    dense_until = -1
    scale = TIMELINE_FPS // LITTER_FPS
    thresholds = {0: .42} if litter_class is None else {0: .42, litter_class: .30}
    for slot, image in frames:
        counts["sampled_frames"] += 1
        if last_slot is None or slot != last_slot + 1:
            previous, stable_since, dense_until = {}, None, -1
        last_slot = slot
        dense = slot <= dense_until
        position = slot % LITTER_FPS
        if not dense and position not in BASE_POSITIONS:
            continue
        scene = scene_sample(image)
        if not dense and position and stable_since is not None and last_renderable - stable_since >= LITTER_FPS:
            changed = np.count_nonzero(cv2.absdiff(last_scene, scene) >= 12) > 8
            if changed:
                stable_since = None
            else:
                counts["stationary_skipped_frames"] += 1
                continue

        counts["analyzed_frames"] += 1
        tick = slot * scale
        at = clock(tick, TIMELINE_FPS)
        loaded = models()
        if split:
            objects = loaded.objects(image, .42)
            cats = [item for item in objects if item["class_name"] == "cat"]
            furniture = [item for item in objects if item["class_name"] != "cat"]
            if record_furniture is not None:
                record_furniture(tick, at, furniture)
            litter_boxes = [item["xyxy"] for item in furniture
                            if item["class_name"] in {"litter_box", "cat_pop_box"} and item["confidence"] >= .30]
            hits, uncertain = classified_cats(image, None, cats, classify=loaded.classify)
        else:
            detector, classifier = loaded
            detections = detect_classes(detector, image, thresholds)
            cats = detections[0]
            litter_boxes = [item["xyxy"] for item in detections.get(litter_class, ())]
            hits, uncertain = classified_cats(image, classifier, cats)
        inside = any(in_litter_box(box_center(item["xyxy"]), litter_boxes) for item in cats)
        if inside:
            # Keep watching briefly through missed detections and the actual exit.
            dense_until = slot + LITTER_FPS
        counts["litter_analyzed_frames"] += dense or inside
        centers = {label: box_center(box) for label, (_, box, _, _) in hits.items()}
        eligible = bool(hits) and not uncertain
        links = {label: last_renderable * scale for label in hits if eligible and label in previous}
        if not eligible:
            counts["uncertain_frames" if uncertain else "no_cat_frames"] += 1
            previous, stable_since = {}, None
        else:
            if (stable_since is None or centers.keys() != previous.keys()
                    or any((x - previous[label][0]) ** 2 + (y - previous[label][1]) ** 2 > STILL_PIXELS ** 2
                           for label, (x, y) in centers.items())):
                stable_since = slot
            previous, last_scene, last_renderable = centers, scene, slot
            counts["kept_frames"] += 1
        for label, (_, (x1, y1, x2, y2), detection, identity) in hits.items():
            center = centers[label]
            occupancy = int(in_litter_box(center, litter_boxes)) if litter_boxes else ""
            yield (tick, at, label, *center, x1, y1, x2, y2,
                   round(detection, 5), round(identity, 5), links.get(label), occupancy, int(eligible))


def hours(left, right):
    return range(left // HOUR, (right - 1) // HOUR + 1)


def hour_folder(index, day, hour):
    return index / day.isoformat() / f"{hour:02}"


def clips_in_hour(clips, hour):
    return [(left, right, path) for left, right, path in clips
            if left < (hour + 1) * HOUR and right > hour * HOUR]


def signature(clips):
    return [[path.name, path.stat().st_size, path.stat().st_mtime_ns] for _, _, path in clips]


def replay_frames(ffmpeg, clips, left, right, counts, slots, windows, replay_fps=None, *, rotation=0):
    """Re-decode each rate from the same start times as indexing."""
    slots = sorted(slots)
    def decode(start, end, fps, ticks):
        step = TIMELINE_FPS // fps
        requested = {tick // step for tick in ticks}
        for slot, image in sample_frames(ffmpeg, clips, start, end, counts, slots=sorted(requested),
                                         fps=fps, rotation=rotation, size=(RENDER_WIDTH, RENDER_HEIGHT)):
            if slot in requested:
                yield slot * step, image

    if replay_fps is not None:
        yield from decode(left, right, replay_fps, slots)
        return

    # Legacy hours used a second decode pass with a different origin for dense windows.
    dense_slots = set()
    for start, end in windows:
        dense_slots.update(slot for slot in slots if start * TIMELINE_FPS <= slot < end * TIMELINE_FPS)

    def dense_frames():
        for start, end in windows:
            yield from decode(start, end, LITTER_FPS, (
                slot for slot in slots if slot in dense_slots and start * TIMELINE_FPS <= slot < end * TIMELINE_FPS
            ))

    coarse_frames = decode(left, right, SAMPLE_FPS, (slot for slot in slots if slot not in dense_slots))
    yield from merge(coarse_frames, dense_frames(), key=lambda row: row[0])


def write_hour(index, day, hour, root, ffmpeg, models, versions, progress, detector_names, *, config=None):
    folder = hour_folder(index, day, hour)
    folder.mkdir(parents=True, exist_ok=True)
    ready = folder / "ready.json"
    if ready.exists():
        return
    config = config or {}
    split = bool(config.get("cat_detector"))
    names = detector_names
    # Older configurations without detector metadata keep their original coarse sampling.
    litter_class = next((i for i, name in enumerate(names) if name in {"litter_box", "cat_pop_box"}), None)
    has_litter = (bool({"litter_box", "cat_pop_box"}.intersection(config.get("furniture_segmenter_names", ())))
                  if split else litter_class is not None)
    if split:
        (folder / "furniture").mkdir(exist_ok=True)
    manifest = {}
    for camera, all_clips in recordings(root, day, config.get("recording_aliases")).items():
        rotation = config.get("camera_rotations", {}).get(camera, 0)
        clips = clips_in_hour(all_clips, hour)
        if not clips:
            continue
        progress(camera=camera, indexing_hour=f"{hour:02}:00")
        counts = Counter()
        original = signature(clips)
        staged = folder / f".{camera}.csv.tmp"
        furniture_rel = Path("furniture") / f"{camera}.csv"
        furniture_stage = (folder / furniture_rel).with_suffix(".tmp")
        frames = sample_frames(ffmpeg, clips, hour * HOUR, (hour + 1) * HOUR, counts,
                               fps=LITTER_FPS, rotation=rotation)
        furniture_output = furniture_stage.open("w", newline="", encoding="utf-8") if split else nullcontext()
        with furniture_output as furniture_file, staged.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            record_furniture = None
            if furniture_file is not None:
                furniture_writer = csv.writer(furniture_file)
                furniture_writer.writerow(FURNITURE_FIELDS)

                def record_furniture(slot, at, objects):
                    furniture_writer.writerow((slot, at, camera, json.dumps(objects, separators=(",", ":"))))

            for slot, at, *values in adaptive_observations(
                frames, models, counts, litter_class, split=split, record_furniture=record_furniture,
            ):
                writer.writerow((slot, at, camera, *values))
        if signature(clips) != original:
            raise RuntimeError(f"录像在识别期间变化，将重试 {day} {hour:02}:00 {camera}")
        staged.replace(folder / f"{camera}.csv")
        manifest[camera] = {"clips": original, "rotation": rotation,
                            **dict(counts), "sampled_frames": counts["sampled_frames"]}
        if split:
            furniture_stage.replace(folder / furniture_rel)
            manifest[camera]["furniture_csv"] = furniture_rel.as_posix()
    staged = folder / ".ready.tmp"
    staged.write_text(json.dumps({"sample_fps": SAMPLE_FPS, "stationary_fps": 1, "timeline_fps": TIMELINE_FPS,
                                  "litter_sample_fps": LITTER_FPS, "replay_fps": LITTER_FPS,
                                  "litter_observations": has_litter,
                                  "stationary_center_px": STILL_PIXELS, "models": versions(),
                                  "cameras": manifest}, ensure_ascii=False), encoding="utf-8")
    staged.replace(ready)


def cached_observations(index, day, camera, clips, ffmpeg, request, counts, between_hours, *, rotation=0):
    left, right, labels = request["start"], request["end"], set(request["labels"])
    for hour in hours(left, right):
        between_hours()
        folder = hour_folder(index, day, hour)
        hourly = json.loads((folder / "ready.json").read_text(encoding="utf-8"))
        receipt = hourly["cameras"].get(camera)
        if receipt is None:
            continue
        counts["indexed_frames"] += receipt["sampled_frames"]
        counts["litter_analyzed_frames"] += receipt.get("litter_analyzed_frames", 0)
        counts["index_decode_failed_clips"] += receipt.get("decode_failed_clips", 0)
        step = TIMELINE_FPS // hourly.get("timeline_fps", SAMPLE_FPS)
        selected = defaultdict(dict)
        with (folder / f"{camera}.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row.get("render_eligible") == "0":
                    continue
                source_slot = int(row["slot"])
                slot = source_slot * step
                if left * TIMELINE_FPS <= slot < right * TIMELINE_FPS and (not labels or row["label"] in labels):
                    box = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                    if receipt.get("rotation", 0) != rotation:
                        x1, y1, x2, y2 = box
                        box = WIDTH - x2, HEIGHT - y2, WIDTH - x1, HEIGHT - y1
                    link = row.get("previous_slot")
                    previous = (source_slot - 1 if link is None else int(link) if link else None)
                    selected[slot][row["label"]] = 0, box, None if previous is None else previous * step
        counts["eligible_frames"] += len(selected)
        current = clips_in_hour(clips, hour)
        if not selected:
            continue
        if signature(current) != receipt["clips"]:
            counts["changed_source_hours"] += 1
            continue
        for tick, image in replay_frames(ffmpeg, current, hour * HOUR, (hour + 1) * HOUR,
                                         counts, selected, receipt.get("litter_windows", ()), hourly.get("replay_fps"),
                                         rotation=rotation):
            yield tick, image, selected[tick]


def render_cached(index, day, root, job, ffmpeg, request, completed, report, between_hours, *, camera_rotations=None, config=None):
    completed = dict(completed)
    rotations = camera_rotations or {}
    config = config or {}
    rooms = room_names(config)
    sources = recordings(root, day, config.get("recording_aliases"))
    cameras = set()
    for hour in hours(request["start"], request["end"]):
        ready = hour_folder(index, day, hour) / "ready.json"
        cameras.update(json.loads(ready.read_text(encoding="utf-8"))["cameras"])
    for camera in sorted(cameras):
        existing = completed.get(camera)
        if existing and (not existing["file"] or (job / existing["file"]).is_file()):
            continue
        counts = Counter()
        stream = cached_observations(index, day, camera, sources.get(camera, ()), ffmpeg, request,
                                     counts, between_hours, rotation=rotations.get(camera, 0))
        result = render_camera(day, camera, stream, job, ffmpeg, report, request["start"], request["end"],
                               request.get("trail"), timeline_fps=TIMELINE_FPS,
                               room=rooms.get(camera), font_path=config.get("font_path"))
        result.update({key: counts[key] for key in (
            "indexed_frames", "litter_analyzed_frames", "eligible_frames", "changed_source_hours", "decode_failed_clips",
            "index_decode_failed_clips")})
        result["missing_selected_frames"] = counts["eligible_frames"] - result["kept_frames"]
        completed[camera] = result
        report(completed=completed)
    return completed
