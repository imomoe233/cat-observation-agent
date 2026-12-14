"""Local, source-safe review UI and YOLO dataset export."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path, PurePosixPath
import re
import shutil
import threading
from typing import Any
from urllib.parse import unquote, urlparse
import uuid

from .training import TrainingDataError, _inside


def _relative_path(value: str) -> Path:
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise TrainingDataError(f"图片相对路径不安全：{value}")
    return Path(*pure.parts)


def sample_filename_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    return token[:80] or "ungrouped"


def load_review_document(
    *,
    image_root: Path,
    detections_file: Path,
    output_file: Path,
    min_confidence: float,
) -> dict[str, Any]:
    if not image_root.is_dir():
        raise TrainingDataError(f"抽帧目录不存在：{image_root}")
    if not detections_file.is_file():
        raise TrainingDataError(f"预标注文件不存在：{detections_file}")
    if not 0 <= min_confidence < 1:
        raise TrainingDataError("min_confidence 必须在0（含）和1之间")

    existing: dict[str, dict[str, Any]] = {}
    if output_file.is_file():
        saved = json.loads(output_file.read_text(encoding="utf-8"))
        if saved.get("schema_version") != 1:
            raise TrainingDataError("标注文件版本不受支持")
        existing = {str(item["image"]): item for item in saved.get("items", [])}

    items: list[dict[str, Any]] = []
    root = image_root.resolve()
    for line_number, line in enumerate(
        detections_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise TrainingDataError(f"预标注第{line_number}行不是有效JSON") from error
        relative_text = str(row.get("image", ""))
        relative = _relative_path(relative_text)
        source = (root / relative).resolve()
        if not _inside(source, root) or not source.is_file():
            raise TrainingDataError(f"预标注图片不存在或越界：{relative_text}")
        width, height = int(row.get("width") or 0), int(row.get("height") or 0)
        if width <= 0 or height <= 0:
            raise TrainingDataError(f"预标注图片尺寸无效：{relative_text}")
        previous = existing.get(relative.as_posix())
        if previous is not None:
            item = previous
        else:
            boxes = []
            for detection in row.get("detections") or []:
                confidence = float(detection.get("confidence") or 0)
                if confidence < min_confidence:
                    continue
                xyxy = [float(value) for value in detection.get("xyxy") or []]
                if len(xyxy) != 4:
                    raise TrainingDataError(f"预标注框格式错误：{relative_text}")
                boxes.append(
                    {
                        "class_id": 0,
                        "class_name": "cat",
                        "xyxy": xyxy,
                        "source": "prelabel",
                        "confidence": confidence,
                    }
                )
            item = {
                "image": relative.as_posix(),
                "video_id": relative.parts[0] if len(relative.parts) > 1 else "ungrouped",
                "width": width,
                "height": height,
                "status": "unreviewed",
                "boxes": boxes,
            }
        validate_review_item(item, allowed_image=relative.as_posix())
        items.append(item)

    if not items:
        raise TrainingDataError("预标注文件中没有图片")
    return {
        "schema_version": 1,
        "image_root": str(root),
        "detections_file": str(detections_file.resolve()),
        "min_confidence": min_confidence,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "items": items,
    }


def _class_definitions(document: dict[str, Any]) -> list[dict[str, Any]]:
    raw = document.get("classes")
    if not raw:
        return [{"id": 0, "name": "cat", "display_name": "猫"}]
    definitions: list[dict[str, Any]] = []
    ids: set[int] = set()
    names: set[str] = set()
    for entry in raw:
        class_id = int(entry["id"])
        name = str(entry["name"])
        if class_id < 0 or not name or class_id in ids or name in names:
            raise TrainingDataError("类别表存在负数、空名称或重复项")
        ids.add(class_id)
        names.add(name)
        definitions.append({**entry, "id": class_id, "name": name})
    return sorted(definitions, key=lambda entry: int(entry["id"]))


def validate_review_item(
    item: dict[str, Any],
    *,
    allowed_image: str | None = None,
    classes: list[dict[str, Any]] | None = None,
) -> None:
    image = str(item.get("image", ""))
    _relative_path(image)
    if allowed_image is not None and image != allowed_image:
        raise TrainingDataError("不允许修改其他图片的标注")
    width, height = int(item.get("width") or 0), int(item.get("height") or 0)
    if width <= 0 or height <= 0:
        raise TrainingDataError("标注图片尺寸无效")
    if item.get("status") not in {"unreviewed", "reviewed"}:
        raise TrainingDataError("标注状态必须为unreviewed或reviewed")
    definitions = classes or [{"id": 0, "name": "cat"}]
    by_id = {int(entry["id"]): str(entry["name"]) for entry in definitions}
    for box in item.get("boxes") or []:
        values = [float(value) for value in box.get("xyxy") or []]
        if len(values) != 4:
            raise TrainingDataError("检测框必须包含四个坐标")
        x1, y1, x2, y2 = values
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise TrainingDataError("检测框超出图片范围或面积为零")
        class_id = int(box.get("class_id", 0))
        if class_id not in by_id:
            raise TrainingDataError(f"检测框引用了未登记类别ID：{class_id}")
        if str(box.get("class_name", by_id[class_id])) != by_id[class_id]:
            raise TrainingDataError("检测框的类别ID与类别名称不一致")
        shape_type = str(box.get("shape_type") or "rectangle")
        if shape_type not in {"rectangle", "polygon"}:
            raise TrainingDataError(f"不支持的标注几何类型：{shape_type}")
        if shape_type == "polygon":
            points = box.get("points") or []
            if len(points) < 3:
                raise TrainingDataError("多边形至少需要3个点")
            normalized_points = [[float(value) for value in point] for point in points]
            if any(
                len(point) != 2 or not (0 <= point[0] <= width and 0 <= point[1] <= height)
                for point in normalized_points
            ):
                raise TrainingDataError("多边形坐标格式错误或超出图片范围")
            area = abs(sum(
                x1 * y2 - x2 * y1
                for (x1, y1), (x2, y2) in zip(
                    normalized_points, normalized_points[1:] + normalized_points[:1]
                )
            )) / 2
            if area <= 1e-6:
                raise TrainingDataError("多边形面积为零")


def save_review_document(output_file: Path, document: dict[str, Any]) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    document["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = output_file.with_suffix(output_file.suffix + f".tmp-{uuid.uuid4().hex}")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output_file)


def create_bootstrap_review_document(
    *,
    image_root: Path,
    detections_file: Path,
    output_file: Path,
    positive_videos: list[str],
    negative_videos: list[str],
    negatives_per_video: int = 8,
) -> dict[str, Any]:
    """Create an explicitly pseudo-labeled document for offline smoke training."""
    if not image_root.is_dir() or not detections_file.is_file():
        raise TrainingDataError("抽帧目录或教师集成结果不存在")
    positive = set(positive_videos)
    negative = set(negative_videos)
    if not positive or not negative or positive.intersection(negative):
        raise TrainingDataError("正负录像集合必须非空且互不重叠")
    if not 1 <= negatives_per_video <= 100:
        raise TrainingDataError("negatives_per_video 必须在1到100之间")

    rows_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    root = image_root.resolve()
    for line in detections_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        relative = _relative_path(str(row.get("image", "")))
        source = (root / relative).resolve()
        if not _inside(source, root) or not source.is_file():
            raise TrainingDataError(f"教师候选图片不存在或越界：{relative.as_posix()}")
        video_id = relative.parts[0] if len(relative.parts) > 1 else "ungrouped"
        row["video_id"] = video_id
        rows_by_video[video_id].append(row)
    missing = positive.union(negative).difference(rows_by_video)
    if missing:
        raise TrainingDataError(f"教师结果缺少录像：{sorted(missing)}")

    items: list[dict[str, Any]] = []
    for video_id in sorted(positive):
        for row in rows_by_video[video_id]:
            detections = row.get("detections") or []
            if not detections:
                continue
            boxes = [
                {
                    "class_id": 0,
                    "class_name": "cat",
                    "xyxy": [float(value) for value in detection["xyxy"]],
                    "source": "teacher_consensus",
                    "teacher_votes": int(detection.get("teacher_votes") or 0),
                    "confidence": float(detection.get("confidence") or 0),
                }
                for detection in detections
            ]
            item = {
                "image": row["image"],
                "video_id": video_id,
                "width": int(row["width"]),
                "height": int(row["height"]),
                "status": "reviewed",
                "review_kind": "automation_pseudo_label",
                "boxes": boxes,
            }
            validate_review_item(item)
            items.append(item)

    for video_id in sorted(negative):
        rows = rows_by_video[video_id]
        hard = sorted(
            (row for row in rows if row.get("detections")),
            key=lambda row: max(
                float(detection.get("confidence") or 0)
                for detection in row["detections"]
            ),
            reverse=True,
        )
        hard_count = min(len(hard), max(1, negatives_per_video // 2))
        selected = hard[:hard_count]
        selected_images = {row["image"] for row in selected}
        needed = negatives_per_video - len(selected)
        if needed > 0:
            candidates = [row for row in rows if row["image"] not in selected_images]
            if needed >= len(candidates):
                selected.extend(candidates)
            else:
                indexes = {
                    round(index * (len(candidates) - 1) / max(1, needed - 1))
                    for index in range(needed)
                }
                selected.extend(candidates[index] for index in sorted(indexes))
        for row in selected:
            item = {
                "image": row["image"],
                "video_id": video_id,
                "width": int(row["width"]),
                "height": int(row["height"]),
                "status": "reviewed",
                "review_kind": "automation_scene_negative",
                "boxes": [],
            }
            validate_review_item(item)
            items.append(item)

    positive_count = sum(bool(item["boxes"]) for item in items)
    negative_count = len(items) - positive_count
    if positive_count < 2 or negative_count < 2:
        raise TrainingDataError("自动伪标注的正负样本不足")
    document = {
        "schema_version": 1,
        "label_quality": "pseudo_not_human_verified",
        "allowed_use": "offline_bootstrap_only",
        "image_root": str(root),
        "detections_file": str(detections_file.resolve()),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "items": sorted(items, key=lambda item: item["image"]),
    }
    save_review_document(output_file, document)
    return {
        "output": str(output_file.resolve()),
        "item_count": len(items),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "video_count": len(positive.union(negative)),
        "label_quality": document["label_quality"],
    }


class _ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, *, image_root: Path, output_file: Path, document):
        super().__init__(address, handler)
        self.image_root = image_root.resolve()
        self.output_file = output_file.resolve()
        self.document = document
        self.item_by_image = {item["image"]: item for item in document["items"]}
        self.write_lock = threading.Lock()


class _ReviewHandler(BaseHTTPRequestHandler):
    server: _ReviewServer

    def log_message(self, format: str, *args: Any) -> None:
        print(f"annotation-ui {self.address_string()} {format % args}")

    def _json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html_file = Path(__file__).with_name("annotation_ui.html")
            body = html_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/items":
            items = [
                {
                    "image": item["image"],
                    "video_id": item["video_id"],
                    "status": item["status"],
                    "box_count": len(item.get("boxes") or []),
                }
                for item in self.server.document["items"]
            ]
            self._json({"items": items, "output": str(self.server.output_file)})
            return
        if parsed.path.startswith("/api/item/"):
            image = unquote(parsed.path[len("/api/item/") :])
            item = self.server.item_by_image.get(image)
            if item is None:
                self._json({"error": "图片不在复核队列中"}, 404)
            else:
                self._json(item)
            return
        if parsed.path.startswith("/images/"):
            try:
                relative = _relative_path(unquote(parsed.path[len("/images/") :]))
                source = (self.server.image_root / relative).resolve()
                if not _inside(source, self.server.image_root) or not source.is_file():
                    raise TrainingDataError("图片不存在")
                body = source.read_bytes()
            except (OSError, TrainingDataError):
                self.send_error(404)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(source.name)[0] or "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_PUT(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/annotation":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise TrainingDataError("请求大小不合法")
            update = json.loads(self.rfile.read(length).decode("utf-8"))
            image = str(update.get("image", ""))
            current = self.server.item_by_image.get(image)
            if current is None:
                raise TrainingDataError("图片不在复核队列中")
            replacement = {
                **current,
                "status": update.get("status"),
                "boxes": update.get("boxes") or [],
            }
            for box in replacement["boxes"]:
                box["class_id"] = 0
                box["class_name"] = "cat"
                box["source"] = "human"
                box.pop("confidence", None)
            validate_review_item(replacement, allowed_image=image)
            with self.server.write_lock:
                current.clear()
                current.update(replacement)
                save_review_document(self.server.output_file, self.server.document)
            self._json({"ok": True, "item": current})
        except (ValueError, json.JSONDecodeError, TrainingDataError) as error:
            self._json({"error": str(error)}, 400)


def serve_annotation_ui(
    *,
    image_root: Path,
    detections_file: Path,
    output_file: Path,
    min_confidence: float,
    host: str,
    port: int,
) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        raise TrainingDataError("标注服务默认只允许绑定本机回环地址")
    if not 1024 <= port <= 65535:
        raise TrainingDataError("标注服务端口必须在1024到65535之间")
    document = load_review_document(
        image_root=image_root,
        detections_file=detections_file,
        output_file=output_file,
        min_confidence=min_confidence,
    )
    save_review_document(output_file, document)
    server = _ReviewServer(
        (host, port),
        _ReviewHandler,
        image_root=image_root,
        output_file=output_file,
        document=document,
    )
    print(f"Cat annotation UI: http://{host}:{port}/")
    server.serve_forever()


def _stable_score(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def replace_dataset(staged: Path, destination: Path) -> None:
    """Replace a dataset after its new files have been generated successfully."""
    parent = destination.parent.resolve()
    if staged.parent.resolve() != parent or destination.resolve().parent != parent or destination.is_symlink():
        raise TrainingDataError(f"数据集替换路径无效：{destination}")
    if not destination.exists():
        staged.rename(destination)
        return
    if not destination.is_dir() or not any(
        (destination / manifest).is_file() for manifest in ("manifest.json", "identity-manifest.json")
    ):
        raise TrainingDataError(f"目标不是可替换的训练数据集：{destination}")
    backup = destination.with_name(f".{destination.name}.previous-{uuid.uuid4().hex}")
    destination.rename(backup)
    try:
        staged.rename(destination)
    except OSError:
        backup.rename(destination)
        raise
    if backup.resolve().parent != parent:
        raise TrainingDataError(f"备份数据集路径无效：{backup}")
    shutil.rmtree(backup)


def export_yolo_dataset(
    *,
    image_root: Path,
    annotations_file: Path,
    output_root: Path,
    validation_fraction: float,
    task_type: str = "detect",
    require_class_coverage: bool = False,
    replace_existing: bool = False,
) -> dict[str, Any]:
    if not image_root.is_dir() or not annotations_file.is_file():
        raise TrainingDataError("抽帧目录或标注文件不存在")
    if not 0.1 <= validation_fraction <= 0.5:
        raise TrainingDataError("validation_fraction 必须在0.1到0.5之间")
    if task_type not in {"detect", "segment"}:
        raise TrainingDataError("task_type必须为detect或segment")
    if _inside(output_root, image_root):
        raise TrainingDataError("数据集不能写入抽帧原图目录")
    if output_root.exists() and not replace_existing:
        raise TrainingDataError(f"数据集输出目录已存在，拒绝覆盖：{output_root}")

    document = json.loads(annotations_file.read_text(encoding="utf-8"))
    class_definitions = _class_definitions(document)
    reviewed = [item for item in document.get("items", []) if item.get("status") == "reviewed"]
    if not reviewed:
        raise TrainingDataError("没有已复核标注，不能导出训练集")
    for item in reviewed:
        validate_review_item(item, classes=class_definitions)

    box_counts: dict[str, int] = defaultdict(int)
    shape_counts: dict[str, int] = defaultdict(int)
    for item in reviewed:
        for box in item.get("boxes") or []:
            box_counts[str(box["class_name"])] += 1
            shape_counts[str(box.get("shape_type") or "rectangle")] += 1
    active_classes = [
        entry for entry in class_definitions if box_counts.get(str(entry["name"]), 0) > 0
    ]
    if not active_classes:
        raise TrainingDataError("没有任何人工框；仅有负样本不能训练检测模型")
    dense_id_by_name = {
        str(entry["name"]): index for index, entry in enumerate(active_classes)
    }

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in reviewed:
        groups[str(item.get("video_id") or _relative_path(item["image"]).parts[0])].append(item)
    if len(groups) < 2:
        raise TrainingDataError("至少需要两个录像组，才能按录像隔离训练集和验证集")

    ordered_groups = sorted(groups, key=_stable_score)
    validation_count = max(1, min(len(groups) - 1, math.ceil(len(groups) * validation_fraction)))
    validation_groups = set(ordered_groups[:validation_count])
    positive_groups = [
        group for group, items in groups.items() if any(item.get("boxes") for item in items)
    ]
    if len(positive_groups) >= 2:
        if not validation_groups.intersection(positive_groups):
            candidate = min(positive_groups, key=_stable_score)
            validation_groups.discard(max(validation_groups, key=_stable_score))
            validation_groups.add(candidate)
        if validation_groups.issuperset(positive_groups):
            validation_groups.remove(max(positive_groups, key=_stable_score))

    if require_class_coverage:
        from collections import Counter
        from random import Random
        by_group = {name: Counter(box["class_name"] for row in items for box in row["boxes"])
                    for name, items in groups.items()}
        names = tuple(dense_id_by_name)
        unavailable = [name for name in names if sum(name in counts for counts in by_group.values()) < 2]
        if unavailable:
            raise TrainingDataError(f"以下类别需要来自至少两个录像组：{', '.join(unavailable)}")
        rng = Random(42)
        best = None
        for _ in range(4096):
            chosen = tuple(sorted(rng.sample(ordered_groups, validation_count)))
            held = sum((by_group[name] for name in chosen), Counter())
            if any(not 0 < held[name] < box_counts[name] for name in names):
                continue
            score = sum((held[name] / box_counts[name] - validation_fraction) ** 2 for name in names)
            score += (sum(len(groups[name]) for name in chosen) / len(reviewed) - validation_fraction) ** 2
            rank = (score, chosen)
            if best is None or rank < best:
                best = rank
        if best is None:
            raise TrainingDataError("按录像分组无法让每个类别同时出现在训练集和验证集")
        validation_groups = set(best[1])

    temporary = output_root.with_name(f".{output_root.name}.tmp-{uuid.uuid4().hex}")
    root = image_root.resolve()
    counts = {"train": 0, "val": 0, "positive": 0, "negative": 0}
    split_by_video: dict[str, str] = {}
    try:
        for group, items in groups.items():
            split = "val" if group in validation_groups else "train"
            split_by_video[group] = split
            (temporary / "images" / split).mkdir(parents=True, exist_ok=True)
            (temporary / "labels" / split).mkdir(parents=True, exist_ok=True)
            for item in items:
                relative = _relative_path(item["image"])
                source = (root / relative).resolve()
                if not _inside(source, root) or not source.is_file():
                    raise TrainingDataError(f"标注图片不存在或越界：{item['image']}")
                source_stem = item.get("sample_stem")
                if not source_stem:
                    origin = sample_filename_token(str(item.get("sample_source") or annotations_file.parent.name))
                    frame = sample_filename_token(relative.stem)
                    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
                    source_stem = f"{origin}__{sample_filename_token(group)}__{frame}__{digest}"
                basename = f"{task_type}__{source_stem}"
                if basename != _relative_path(basename).name:
                    raise TrainingDataError(f"数据集文件名无效：{basename}")
                destination = temporary / "images" / split / f"{basename}{source.suffix.lower()}"
                shutil.copy2(source, destination)
                width, height = int(item["width"]), int(item["height"])
                lines = []
                for box in item.get("boxes") or []:
                    x1, y1, x2, y2 = (float(value) for value in box["xyxy"])
                    center_x = ((x1 + x2) / 2) / width
                    center_y = ((y1 + y2) / 2) / height
                    box_width = (x2 - x1) / width
                    box_height = (y2 - y1) / height
                    class_name = str(box["class_name"])
                    if task_type == "detect":
                        lines.append(
                            f"{dense_id_by_name[class_name]} {center_x:.8f} {center_y:.8f} "
                            f"{box_width:.8f} {box_height:.8f}"
                        )
                    else:
                        points = box.get("points") if box.get("shape_type") == "polygon" else [
                            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                        ]
                        flattened = " ".join(
                            f"{float(x) / width:.8f} {float(y) / height:.8f}"
                            for x, y in points
                        )
                        lines.append(f"{dense_id_by_name[class_name]} {flattened}")
                (temporary / "labels" / split / f"{basename}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                counts[split] += 1
                counts["positive" if lines else "negative"] += 1

        # Ultralytics resolves a relative ``path`` against the process working
        # directory in some releases, not against this YAML file.  Persist the
        # final dataset directory explicitly so training is independent of the
        # caller's current directory.
        dataset_path = output_root.resolve().as_posix().replace('"', '\\"')
        names_yaml = "".join(
            f"  {index}: {json.dumps(str(entry['name']), ensure_ascii=False)}\n"
            for index, entry in enumerate(active_classes)
        )
        (temporary / "data.yaml").write_text(
            f'path: "{dataset_path}"\n'
            f"train: images/train\nval: images/val\nnames:\n{names_yaml}",
            encoding="utf-8",
        )
        exported_classes = [
            {
                **entry,
                "id": dense_id_by_name[str(entry["name"])],
                "box_count": box_counts[str(entry["name"])],
            }
            for entry in active_classes
        ]
        manifest = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_annotations": str(annotations_file.resolve()),
            "label_quality": document.get("label_quality", "human_review_expected"),
            "allowed_use": document.get("allowed_use", "training_after_human_review"),
            "validation_fraction": validation_fraction,
            "counts": counts,
            "split_by_video": split_by_video,
            "classes": exported_classes,
            "task_type": task_type,
            "shape_counts": dict(shape_counts),
            "strict_class_lock": bool(document.get("strict_class_lock", False)),
            "class_policy": "only_human_annotated_classes",
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if replace_existing:
            replace_dataset(temporary, output_root)
        else:
            temporary.replace(output_root)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "output": str(output_root.resolve()),
        "data_yaml": str((output_root / "data.yaml").resolve()),
        "counts": counts,
        "video_groups": len(groups),
        "validation_groups": sorted(validation_groups),
        "classes": [str(entry["name"]) for entry in active_classes],
        "task_type": task_type,
        "shape_counts": dict(shape_counts),
    }
