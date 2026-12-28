"""实时抓取摄像头画面，并用 OpenVINO 模型确定猫咪与家具的位置关系。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from math import hypot
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import quote
from urllib.request import urlopen
import time
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from openvino import Core


DETECTION_NAMES = ["cat", "sofa", "bed", "cat_tree", "table", "litter_box", "entrance_mat", "cat_house"]

FURNITURE_ZH = {
    "bed": "床",
    "sofa": "沙发", "cat_tree": "猫爬架", "table": "桌子",
    "litter_box": "猫砂盆", "entrance_mat": "门口垫子", "cat_house": "猫窝",
    "wood_chair": "木椅", "scratching_board": "猫抓板", "stroller": "推车",
    "garden": "花园", "elephant_stair": "大象楼梯", "nightstand": "床头柜",
    "automatic_feeder": "自动喂食器", "water_bowl": "水碗", "cat_bowl": "猫碗",
    "toilet_entrance": "厕所入口", "laundry_basket": "洗衣篮", "freeze_dry_position": "冻干投喂位置",
}
INSIDE_PHRASE = {
    "bed": "在床上",
    "sofa": "在沙发上", "cat_tree": "在猫爬架上", "table": "在桌子上",
    "litter_box": "在猫砂盆里", "entrance_mat": "在门口垫子上", "cat_house": "在猫窝里",
}


def _load_model(path: Path):
    xml = path if path.is_file() and path.suffix == ".xml" else next(path.glob("*.xml"), None)
    if xml is None:
        raise ValueError(f"No OpenVINO XML model at {path}")
    return Core().compile_model(str(xml), "CPU")


def _letterbox(image: np.ndarray, size: int = 640):
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    resized_w, resized_h = round(width * ratio), round(height * ratio)
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - resized_w) / 2, (size - resized_h) / 2
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    tensor = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return tensor, ratio, left, top


def detect_classes(model, image: np.ndarray, thresholds: dict[int, float]) -> dict[int, list[dict]]:
    """Decode selected classes from one detector call, with class-specific thresholds."""
    tensor, ratio, pad_x, pad_y = _letterbox(image)
    output = next(iter(model([tensor]).values()))
    prediction = output[0].T
    results = {label: [] for label in thresholds}
    for label, confidence in thresholds.items():
        if output.shape[2] == 6:
            # End-to-end output comes with per-class suppression already applied.
            rows = output[0][(output[0, :, 5] == label) & (output[0, :, 4] >= confidence), :5]
        else:
            scores = prediction[:, 4 + label]
            keep = scores >= confidence
            xywh, scores = prediction[keep, :4].copy(), scores[keep]
            if not len(scores):
                continue
            xywh[:, :2] -= xywh[:, 2:] / 2
            selected = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), confidence, .7)).reshape(-1)
            if not len(selected):
                continue
            boxes = xywh[selected]
            boxes[:, 2:] += boxes[:, :2]
            rows = np.column_stack((boxes, scores[selected]))
        for x, y, right, bottom, score in rows:
            x1 = int(np.clip((x - pad_x) / ratio, 0, image.shape[1] - 1))
            y1 = int(np.clip((y - pad_y) / ratio, 0, image.shape[0] - 1))
            x2 = int(np.clip((right - pad_x) / ratio, 1, image.shape[1]))
            y2 = int(np.clip((bottom - pad_y) / ratio, 1, image.shape[0]))
            if x2 > x1 and y2 > y1:
                results[label].append({"xyxy": [x1, y1, x2, y2], "confidence": float(score)})
    return results


def _classifier_input(image: np.ndarray, size: int = 224) -> np.ndarray:
    height, width = image.shape[:2]
    if height < width:
        new_h, new_w = size, round(width * size / height)
    else:
        new_w, new_h = size, round(height * size / width)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    x, y = max(0, (new_w - size) // 2), max(0, (new_h - size) // 2)
    crop = resized[y:y + size, x:x + size]
    return crop[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0


def _classify(model, crop: np.ndarray, names: tuple[str, ...]) -> tuple[str, float]:
    scores = next(iter(model([_classifier_input(crop)]).values()))[0].astype(float)
    if np.any(scores < 0) or not 0.98 <= scores.sum() <= 1.02:
        scores = np.exp(scores - scores.max())
        scores /= scores.sum()
    index = int(scores.argmax())
    return names[index], float(scores[index])


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def _largest_polygon(mask: np.ndarray) -> list[list[int]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(1.0, 0.005 * cv2.arcLength(contour, True))
    contour = cv2.approxPolyDP(contour, epsilon, True)
    return [[int(point[0][0]), int(point[0][1])] for point in contour]


def _segment(model, image: np.ndarray, confidence: float = 0.20,
             names: tuple[str, ...] = tuple(DETECTION_NAMES)) -> list[dict[str, Any]]:
    tensor, ratio, pad_x, pad_y = _letterbox(image)
    outputs = list(model([tensor]).values())
    prediction = next(value for value in outputs if value.ndim == 3 and 8400 in value.shape)
    prototypes = next(value for value in outputs if value.ndim == 4)
    rows = prediction[0].T
    if rows.shape[1] != 4 + len(names) + prototypes.shape[1]:
        raise ValueError(f"Invalid segmenter class layout: {rows.shape} for {names}")
    class_scores = rows[:, 4:4 + len(names)]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)
    keep = scores >= confidence
    rows, class_ids, scores = rows[keep], class_ids[keep], scores[keep]
    if not len(rows):
        return []

    xywh = rows[:, :4]
    boxes = np.column_stack((xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2, xywh[:, 2], xywh[:, 3]))
    selected: list[int] = []
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        chosen = cv2.dnn.NMSBoxes(boxes[indices].tolist(), scores[indices].tolist(), confidence, 0.70)
        if len(chosen):
            selected.extend(indices[np.asarray(chosen).reshape(-1)].tolist())

    proto = prototypes[0]
    proto_h, proto_w = proto.shape[1:]
    results = []
    for index in selected:
        x, y, width, height = boxes[index]
        x1_model, y1_model = x, y
        x2_model, y2_model = x + width, y + height
        x1 = int(np.clip((x1_model - pad_x) / ratio, 0, image.shape[1] - 1))
        y1 = int(np.clip((y1_model - pad_y) / ratio, 0, image.shape[0] - 1))
        x2 = int(np.clip((x2_model - pad_x) / ratio, 1, image.shape[1]))
        y2 = int(np.clip((y2_model - pad_y) / ratio, 1, image.shape[0]))
        if x2 <= x1 or y2 <= y1:
            continue
        coefficients = rows[index, 4 + len(names):]
        small_mask = _sigmoid(coefficients @ proto.reshape(proto.shape[0], -1)).reshape(proto_h, proto_w)
        full_model_mask = cv2.resize(small_mask, (640, 640), interpolation=cv2.INTER_LINEAR)
        unpadded = full_model_mask[pad_y:640 - pad_y if pad_y else 640, pad_x:640 - pad_x if pad_x else 640]
        full_mask = cv2.resize(unpadded, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        binary = (full_mask >= 0.5).astype(np.uint8)
        box_mask = np.zeros_like(binary)
        box_mask[y1:y2, x1:x2] = 1
        binary *= box_mask
        polygon = _largest_polygon(binary)
        if len(polygon) < 3:
            polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        results.append({
            "class_name": names[int(class_ids[index])],
            "confidence": round(float(scores[index]), 4),
            "xyxy": [x1, y1, x2, y2],
            "polygon": polygon,
        })
    return results


def _center(box) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def _relation(cat: dict[str, Any], furniture: list[dict[str, Any]], image_shape) -> dict[str, Any] | None:
    # 用户要求以猫中心点是否位于家具多边形内为第一判据。
    anchor = _center(cat["xyxy"])
    diagonal = hypot(image_shape[1], image_shape[0])
    ranked = []
    for item in furniture:
        contour = np.asarray(item["polygon"], dtype=np.float32).reshape((-1, 1, 2))
        signed = cv2.pointPolygonTest(contour, anchor, True)
        ranked.append((max(0.0, -signed), signed, item))
    if not ranked:
        return None
    distance, signed, item = min(ranked, key=lambda value: value[0])
    center = _center(item["xyxy"])
    dx, dy = anchor[0] - center[0], anchor[1] - center[1]
    class_name = item["class_name"]
    if signed >= 0 and class_name in INSIDE_PHRASE:
        relation = "inside_or_on"
        phrase = INSIDE_PHRASE[class_name]
    elif signed >= 0:
        relation = "near"
        phrase = f"在{FURNITURE_ZH.get(class_name, class_name)}附近"
    else:
        if abs(dx) > abs(dy):
            direction = "左侧" if dx < 0 else "右侧"
        else:
            direction = "前方" if dy > 0 else "后方"
        relation = "near" if distance <= diagonal * 0.12 else "nearest"
        prefix = "在" if relation == "near" else "离"
        phrase = f"{prefix}{FURNITURE_ZH.get(class_name, class_name)}{direction}" if relation == "near" else f"离{FURNITURE_ZH.get(class_name, class_name)}最近"
    return {
        "furniture": class_name,
        "furniture_zh": FURNITURE_ZH.get(class_name, class_name),
        "relation": relation,
        "distance_pixels": round(distance, 2),
        "phrase": phrase,
        "furniture_confidence": item["confidence"],
        "furniture_bbox_px": item["xyxy"],
        "cat_center_offset_px": [dx, dy],
        "signed_polygon_distance_px": round(signed, 2),
        "outside_distance_frame_ratio": round(distance / diagonal, 4),
    }


def split_enabled(config):
    split = bool(config.get("cat_detector"))
    if split != bool(config.get("furniture_segmenter")):
        raise ValueError("cat_detector and furniture_segmenter must be set together")
    return split


def configured_model(config_path, config, key):
    if not config.get(key):
        raise ValueError(f"Fill {key} in {config_path}")
    return (config_path.resolve().parent / config[key]).resolve()


class FrameModels:
    def __init__(self, config_path, config, *, load=_load_model):
        self.split = split_enabled(config)
        self.furniture_confidence = float(config.get("furniture_detection_confidence", .20))
        segment_key = "furniture_segmenter" if self.split else "segmenter"
        self.segmenter_names = tuple(config[f"{segment_key}_names"])
        names = set(self.segmenter_names)
        if not names or len(names) != len(self.segmenter_names) or ("cat" in names) == self.split:
            raise ValueError(f"Check the class order in {segment_key}_names")
        self.object_names = ("cat", *self.segmenter_names) if self.split else self.segmenter_names
        if self.split:
            self.detector = load(configured_model(config_path, config, "cat_detector"))
            shape = tuple(self.detector.output().shape)
            if shape != (1, 5, 8400) and not (len(shape) == 3 and shape[0] == 1 and shape[2] == 6):
                raise ValueError(f"Incompatible cat detector output: {shape}")
        self.segmenter = load(configured_model(config_path, config, segment_key))
        outputs = [tuple(output.shape) for output in self.segmenter.outputs]
        prototypes = next((shape for shape in outputs if len(shape) == 4), None)
        if prototypes is None or (1, 4 + len(names) + prototypes[1], 8400) not in outputs:
            raise ValueError(f"OpenVINO segmentation output conflicts with {segment_key}_names: {outputs}")
        self.classifier = load(configured_model(config_path, config, "classifier"))
        self.classifier_names = tuple(config["classifier_names"])
        if (not self.classifier_names or len(set(self.classifier_names)) != len(self.classifier_names)
                or self.classifier.output().shape[-1] != len(self.classifier_names)):
            raise ValueError("classifier_names must follow the exported class order")

    def objects(self, image, confidence, *, furniture_confidence=None):
        if not self.split:
            return _segment(self.segmenter, image, confidence, self.segmenter_names)
        cats = [dict(item, class_name="cat") for item in detect_classes(self.detector, image, {0: confidence})[0]]
        threshold = self.furniture_confidence if furniture_confidence is None else furniture_confidence
        return cats + _segment(self.segmenter, image, threshold, self.segmenter_names)

    def classify_crop(self, crop):
        return _classify(self.classifier, crop, self.classifier_names)

    def classify(self, image, box):
        x1, y1, x2, y2 = map(int, box)
        if self.split:
            dx, dy = (x2 - x1) * .12, (y2 - y1) * .12
            x1, y1, x2, y2 = int(x1 - dx), int(y1 - dy), int(x2 + dx), int(y2 + dy)
        height, width = image.shape[:2]
        crop = image[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
        return self.classify_crop(crop) if crop.size else (None, 0.0)


class RealtimeCatLocator:
    def __init__(self, *, models: FrameModels, snapshot_base_url: str, streams: dict[str, str],
                 detection_confidence: float = .20, identity_confidence: float = .55,
                 timeout_seconds: float = 8.0, timezone: str = "UTC", camera_rotations=None, source_streams=None):
        self.inference_lock = Lock()
        self.models = models
        self.classifier_names = models.classifier_names
        self.supported_furniture = [name for name in models.segmenter_names if name != "cat"]
        self.camera_rotations = camera_rotations or {}
        self.timezone = ZoneInfo(timezone)
        self.snapshot_base_url = snapshot_base_url.rstrip("/")
        self.streams = streams
        self.source_streams = source_streams or {}
        self.detection_confidence = detection_confidence
        self.identity_confidence = identity_confidence
        self.timeout_seconds = timeout_seconds

    def _capture(self, stream: str) -> np.ndarray:
        url = f"{self.snapshot_base_url}/api/frame.jpeg?src={quote(self.source_streams.get(stream, stream), safe='')}"
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                with urlopen(url, timeout=self.timeout_seconds) as response:
                    data = np.frombuffer(response.read(), dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError("摄像头返回的内容不是有效图片")
                return cv2.rotate(image, cv2.ROTATE_180) if self.camera_rotations.get(stream) == 180 else image
            except Exception as error:
                last_error = error
                if attempt == 0:
                    time.sleep(0.25)
        raise RuntimeError(f"两次抓帧均失败：{last_error}")

    def locate(self, cat_name: str | None = None) -> dict[str, Any]:
        if cat_name == "全部":
            cat_name = None
        if cat_name is not None and cat_name not in self.classifier_names:
            raise ValueError(f"未知猫咪：{cat_name}")
        captured_at = datetime.now(self.timezone).isoformat(timespec="seconds")
        frames, statuses = {}, []
        with ThreadPoolExecutor(max_workers=max(1, len(self.streams))) as pool:
            futures = {pool.submit(self._capture, stream): (stream, label) for stream, label in self.streams.items()}
            for future in as_completed(futures):
                stream, label = futures[future]
                try:
                    image = future.result()
                    height, width = image.shape[:2]
                    frames[stream] = (label, image)
                    statuses.append({
                        "camera": label, "stream": stream, "capture": "ok",
                        "width_px": width, "height_px": height,
                        "aspect_ratio": round(width / height, 4),
                    })
                except Exception:
                    statuses.append({"camera": label, "stream": stream, "capture": "error"})

        observations = []
        for stream, (label, image) in frames.items():
            with self.inference_lock:
                detections = self.models.objects(image, self.detection_confidence)
            furniture = [item for item in detections if item["class_name"] != "cat"]
            cats = [item for item in detections if item["class_name"] == "cat"]
            for cat in cats:
                with self.inference_lock:
                    identity, identity_confidence = self.models.classify(image, cat["xyxy"])
                identified = identity_confidence >= self.identity_confidence
                if cat_name is not None and (not identified or identity != cat_name):
                    continue
                center_x, center_y = _center(cat["xyxy"])
                height, width = image.shape[:2]
                observations.append({
                    "cat_name": identity if identified else None,
                    "identity_status": "identified" if identified else "unidentified",
                    "camera": label,
                    "stream": stream,
                    "captured_at": captured_at,
                    "cat_confidence": cat["confidence"],
                    "identity_confidence": round(identity_confidence, 4),
                    "bbox_px": cat["xyxy"],
                    "center_ratio": [round(center_x / width, 4), round(center_y / height, 4)],
                    "location": _relation(cat, furniture, image.shape) or {
                        "furniture": None,
                        "furniture_zh": None,
                        "relation": "furniture_not_detected",
                        "distance_pixels": None,
                        "phrase": f"出现在{label}画面中，但当前没有可靠识别到附近家具",
                        "furniture_confidence": None,
                    },
                })
        observations.sort(key=lambda item: item["identity_confidence"] * item["cat_confidence"], reverse=True)
        return {
            "status": "found" if observations else "not_found",
            "cat_name": cat_name,
            "captured_at": captured_at,
            "observations": observations,
            "camera_status": sorted(statuses, key=lambda item: item["stream"]),
            "quality": "experimental_unverified",
            "supported_furniture": self.supported_furniture,
            "unsupported_furniture": [name for name in FURNITURE_ZH if name not in self.supported_furniture],
            "message": (
                "已获取当前猫咪检测结果" if observations
                else "当前可用画面中未可靠识别到符合条件的猫咪" if frames
                else "当前没有可用的摄像头画面"
            ),
        }


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
