"""CVAT-based, human-boxed-only dataset and training workflow."""

from __future__ import annotations

from contextlib import contextmanager

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Any
import uuid
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from .annotations import (
    _relative_path, export_yolo_dataset, sample_filename_token, save_review_document, validate_review_item,
)
from .training import TrainingDataError, export_cat_detector, train_cat_detector


_CLASS_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_ATTRIBUTE_INPUT_TYPES = {"checkbox", "radio", "number", "text", "select"}
DATASETS_ROOT = Path(__file__).resolve().parents[2] / "datasets"


@contextmanager
def dataset_workspace(root: Path):
    """Keep the shared datasets fixed for the duration of a training run."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".training-lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise TrainingDataError(f"数据集正在被其他作业使用：{lock}") from error
    try:
        yield
    finally:
        lock.rmdir()


def load_class_registry(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise TrainingDataError(f"类别注册表不存在：{path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise TrainingDataError("类别注册表版本必须为1")
    classes = payload.get("classes") or []
    if not classes:
        raise TrainingDataError("类别注册表不能为空")
    names: set[str] = set()
    cvat_names: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(classes):
        name = str(entry.get("name", ""))
        if not _CLASS_NAME.fullmatch(name):
            raise TrainingDataError(f"类别名必须是英文小写slug：{name!r}")
        if name in names:
            raise TrainingDataError(f"类别名重复：{name}")
        names.add(name)
        cvat_name = str(entry.get("cvat_name") or name)
        if not cvat_name or cvat_name in cvat_names:
            raise TrainingDataError(f"CVAT类别名为空或重复：{cvat_name!r}")
        cvat_names.add(cvat_name)
        minimum_boxes = int(entry.get("minimum_boxes", 20))
        if minimum_boxes < 1:
            raise TrainingDataError(f"minimum_boxes必须大于0：{name}")
        attributes: list[dict[str, Any]] = []
        attribute_names: set[str] = set()
        for attribute in entry.get("attributes") or []:
            attribute_name = str(attribute.get("name", ""))
            if not _CLASS_NAME.fullmatch(attribute_name):
                raise TrainingDataError(f"属性名必须是英文小写slug：{attribute_name!r}")
            if attribute_name in attribute_names:
                raise TrainingDataError(f"属性名重复：{name}/{attribute_name}")
            attribute_names.add(attribute_name)
            cvat_attribute_name = str(attribute.get("cvat_name") or attribute_name)
            input_type = str(attribute.get("input_type", ""))
            if input_type not in _ATTRIBUTE_INPUT_TYPES:
                raise TrainingDataError(f"属性输入类型不受支持：{name}/{attribute_name}/{input_type}")
            values = [str(value) for value in attribute.get("values") or []]
            cvat_values = [str(value) for value in attribute.get("cvat_values") or values]
            default_value = str(attribute.get("default_value", ""))
            cvat_default_value = str(attribute.get("cvat_default_value") or default_value)
            if input_type in {"select", "radio"}:
                if not values:
                    raise TrainingDataError(f"选择属性不能为空：{name}/{attribute_name}")
                if default_value not in values:
                    raise TrainingDataError(f"属性默认值不在选项中：{name}/{attribute_name}")
                if len(cvat_values) != len(values) or cvat_default_value not in cvat_values:
                    raise TrainingDataError(f"CVAT属性选项映射不完整：{name}/{attribute_name}")
            attributes.append(
                {
                    "name": attribute_name,
                    "cvat_name": cvat_attribute_name,
                    "mutable": bool(attribute.get("mutable", False)),
                    "input_type": input_type,
                    "default_value": default_value,
                    "cvat_default_value": cvat_default_value,
                    "values": values,
                    "cvat_values": cvat_values,
                    "value_map": dict(zip(cvat_values, values)),
                }
            )
        normalized.append(
            {
                "registry_id": index,
                "name": name,
                "cvat_name": cvat_name,
                "display_name": str(entry.get("display_name") or name),
                "color": str(entry.get("color") or "#ffcc00"),
                "minimum_boxes": minimum_boxes,
                "required_for_training": entry.get("required_for_training", True),
                "attributes": attributes,
            }
        )
    return normalized


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_polygon_points(value: str, *, width: int, height: int, context: str) -> list[list[float]]:
    points: list[list[float]] = []
    try:
        for pair in value.split(";"):
            x_text, y_text = pair.split(",", 1)
            points.append([float(x_text), float(y_text)])
    except (TypeError, ValueError) as error:
        raise TrainingDataError(f"CVAT多边形坐标格式错误：{context}") from error
    if len(points) < 3:
        raise TrainingDataError(f"CVAT多边形至少需要3个点：{context}")
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
        raise TrainingDataError(f"CVAT多边形坐标越界：{context}")
    signed_area = sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )
    if abs(signed_area) <= 1e-6:
        raise TrainingDataError(f"CVAT多边形面积为0：{context}")
    return points


def prepare_cvat_package(
    *, image_root: Path, class_registry: Path, output_root: Path
) -> dict[str, Any]:
    if not image_root.is_dir():
        raise TrainingDataError(f"抽帧目录不存在：{image_root}")
    if output_root.exists():
        raise TrainingDataError(f"标注包输出目录已存在，拒绝覆盖：{output_root}")
    classes = load_class_registry(class_registry)
    root = image_root.resolve()
    images = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not images:
        raise TrainingDataError("抽帧目录中没有支持的图片")

    temporary = output_root.with_name(f".{output_root.name}.tmp-{uuid.uuid4().hex}")
    temporary.mkdir(parents=True)
    items: list[dict[str, Any]] = []
    used_export_names: set[str] = set()
    try:
        upload_zip = temporary / "cvat-upload.zip"
        with ZipFile(upload_zip, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for source in images:
                relative = source.relative_to(root)
                video_id = relative.parts[0] if len(relative.parts) > 1 else "ungrouped"
                short_hash = hashlib.sha256(relative.as_posix().encode("utf-8")).hexdigest()[:10]
                export_name = (
                    f"{sample_filename_token(video_id)}__{sample_filename_token(relative.stem)}__{short_hash}"
                    f"{source.suffix.lower()}"
                )
                if export_name in used_export_names:
                    raise TrainingDataError(f"CVAT导出文件名冲突：{export_name}")
                used_export_names.add(export_name)
                with Image.open(source) as image:
                    width, height = image.size
                archive.write(source, arcname=export_name)
                items.append(
                    {
                        "export_name": export_name,
                        "source_image": relative.as_posix(),
                        "video_id": video_id,
                        "width": width,
                        "height": height,
                        "sha256": _sha256(source),
                    }
                )
        manifest = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "image_root": str(root),
            "class_registry": str(class_registry.resolve()),
            "image_count": len(items),
            "classes": classes,
            "items": items,
        }
        (temporary / "labeling-manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (temporary / "cvat-labels.json").write_text(
            json.dumps(
                {
                    "labels": [
                        {
                            "name": entry["cvat_name"],
                            "color": entry["color"],
                            "attributes": [
                                {
                                    "name": attribute["cvat_name"],
                                    "mutable": attribute["mutable"],
                                    "input_type": attribute["input_type"],
                                    "default_value": attribute["cvat_default_value"],
                                    "values": attribute["cvat_values"],
                                }
                                for attribute in entry["attributes"]
                            ],
                        }
                        for entry in classes
                    ]
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (temporary / "操作说明.txt").write_text(
            "1. 在本地CVAT创建Images任务，标签名必须与cvat-labels.json完全一致。\n"
            "2. 上传cvat-upload.zip；所有无目标画面也必须保留，作为困难负样本。\n"
            "3. 补框并完成Review后，导出 CVAT for images 1.1。\n"
            "4. 不要改名或重新打包图片；训练导入器会校验全部图片和类别。\n",
            encoding="utf-8",
        )
        temporary.replace(output_root)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "output": str(output_root.resolve()),
        "upload_zip": str((output_root / "cvat-upload.zip").resolve()),
        "manifest": str((output_root / "labeling-manifest.json").resolve()),
        "image_count": len(items),
        "registered_classes": [entry["name"] for entry in classes],
    }


def _read_annotations_xml(cvat_export: Path) -> bytes:
    if not cvat_export.is_file():
        raise TrainingDataError(f"CVAT导出文件不存在：{cvat_export}")
    if cvat_export.stat().st_size > 200 * 1024 * 1024:
        raise TrainingDataError("CVAT标注导出异常地超过200MB，拒绝解析")
    if cvat_export.suffix.lower() == ".xml":
        return cvat_export.read_bytes()
    if cvat_export.suffix.lower() != ".zip":
        raise TrainingDataError("CVAT导出必须是.xml或.zip")
    with ZipFile(cvat_export) as archive:
        candidates = [
            name for name in archive.namelist()
            if PurePosixPath(name).name.lower() == "annotations.xml"
        ]
        if len(candidates) != 1:
            raise TrainingDataError("CVAT导出中必须且只能有一个annotations.xml")
        info = archive.getinfo(candidates[0])
        if info.file_size > 200 * 1024 * 1024:
            raise TrainingDataError("annotations.xml异常地超过200MB")
        return archive.read(candidates[0])


def import_cvat_annotations(
    *,
    cvat_export: Path,
    labeling_manifest: Path,
    class_registry: Path,
    output_file: Path,
    allow_negative_only: bool = False,
) -> dict[str, Any]:
    if output_file.exists():
        raise TrainingDataError(f"规范标注文件已存在，拒绝覆盖：{output_file}")
    registry = load_class_registry(class_registry)
    registry_by_cvat_name = {entry["cvat_name"]: entry for entry in registry}
    manifest = json.loads(labeling_manifest.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise TrainingDataError("标注包manifest版本不受支持")
    manifest_items = manifest.get("items") or []
    by_export_name = {str(item["export_name"]): item for item in manifest_items}
    if len(by_export_name) != len(manifest_items):
        raise TrainingDataError("标注包manifest存在重复图片名")

    try:
        xml_root = ET.fromstring(_read_annotations_xml(cvat_export))
    except ET.ParseError as error:
        raise TrainingDataError("CVAT annotations.xml格式错误") from error
    xml_images = xml_root.findall(".//image")
    if not xml_images:
        raise TrainingDataError("CVAT导出中没有image节点；请导出CVAT for images 1.1")

    parsed_by_name: dict[str, dict[str, Any]] = {}
    raw_annotations: list[tuple[str, dict[str, Any]]] = []
    identity_counts: dict[str, int] = {}
    shape_counts = {"rectangle": 0, "polygon": 0}
    task_id, job_id = manifest.get("task_id"), manifest.get("job_id")
    default_source = labeling_manifest.parent.name
    if task_id is not None:
        default_source = f"cvat-t{task_id}" if job_id is None else f"cvat-t{task_id}-j{job_id}"
    for image in xml_images:
        export_name = PurePosixPath(str(image.get("name") or "")).name
        if export_name not in by_export_name:
            raise TrainingDataError(f"CVAT导出包含不属于本标注包的图片：{export_name}")
        if export_name in parsed_by_name:
            raise TrainingDataError(f"CVAT导出重复图片：{export_name}")
        source = by_export_name[export_name]
        width, height = int(image.get("width") or 0), int(image.get("height") or 0)
        if (width, height) != (int(source["width"]), int(source["height"])):
            raise TrainingDataError(f"图片尺寸与标注包不一致：{export_name}")
        boxes: list[dict[str, Any]] = []
        for annotation in [*image.findall("box"), *image.findall("polygon")]:
            cvat_label = str(annotation.get("label") or "")
            if cvat_label not in registry_by_cvat_name:
                raise TrainingDataError(f"CVAT出现未登记类别：{cvat_label}")
            registry_entry = registry_by_cvat_name[cvat_label]
            label = registry_entry["name"]
            attribute_specs = {
                attribute["cvat_name"]: attribute
                for attribute in registry_entry["attributes"]
            }
            annotation_attributes: dict[str, str] = {}
            for attribute in annotation.findall("attribute"):
                cvat_attribute_name = str(attribute.get("name") or "")
                if cvat_attribute_name not in attribute_specs:
                    raise TrainingDataError(f"CVAT出现未登记属性：{cvat_label}/{cvat_attribute_name}")
                value = str(attribute.text or "").replace("\u200c", "").strip()
                specification = attribute_specs[cvat_attribute_name]
                value_map = {
                    key.replace("\u200c", "").strip(): mapped
                    for key, mapped in specification["value_map"].items()
                }
                if specification["input_type"] in {"select", "radio"} and value not in value_map:
                    raise TrainingDataError(
                        f"CVAT属性值不合法：{cvat_label}/{cvat_attribute_name}/{value}"
                    )
                annotation_attributes[specification["name"]] = value_map.get(value, value)
            for specification in attribute_specs.values():
                annotation_attributes.setdefault(specification["name"], specification["default_value"])
            if annotation.tag == "box":
                values = [
                    float(annotation.get(name) or "nan")
                    for name in ("xtl", "ytl", "xbr", "ybr")
                ]
                x1, y1, x2, y2 = values
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise TrainingDataError(f"CVAT框越界或面积为0：{export_name}/{label}")
                shape_type = "rectangle"
                polygon_points = None
            else:
                polygon_points = _parse_polygon_points(
                    str(annotation.get("points") or ""),
                    width=width,
                    height=height,
                    context=f"{export_name}/{label}",
                )
                xs = [point[0] for point in polygon_points]
                ys = [point[1] for point in polygon_points]
                values = [min(xs), min(ys), max(xs), max(ys)]
                shape_type = "polygon"
            raw = {
                "class_name": label,
                "xyxy": values,
                "shape_type": shape_type,
                "source": "human_cvat",
                "occluded": annotation.get("occluded") == "1",
                "attributes": annotation_attributes,
            }
            if polygon_points is not None:
                raw["points"] = polygon_points
            if label == "cat" and "cat_id" in annotation_attributes:
                raw["identity"] = annotation_attributes["cat_id"]
                identity_counts[annotation_attributes["cat_id"]] = (
                    identity_counts.get(annotation_attributes["cat_id"], 0) + 1
                )
            boxes.append(raw)
            raw_annotations.append((label, raw))
            shape_counts[shape_type] += 1
        parsed_by_name[export_name] = {
            "image": str(source["source_image"]),
            "sample_source": source.get("sample_source") or default_source,
            "video_id": str(source["video_id"]),
            "width": width,
            "height": height,
            "status": "reviewed",
            "review_kind": "human_cvat",
            "boxes": boxes,
        }

    missing = sorted(set(by_export_name).difference(parsed_by_name))
    if missing:
        raise TrainingDataError(
            f"CVAT导出缺少{len(missing)}张图片，不能把未复核图片当负样本"
        )
    counts: dict[str, int] = {entry["name"]: 0 for entry in registry}
    for label, _ in raw_annotations:
        counts[label] += 1
    active = [entry for entry in registry if counts[entry["name"]] > 0]
    if not active and not allow_negative_only:
        raise TrainingDataError("CVAT导出没有任何矩形框或多边形，无法训练模型")
    dense_id = {entry["name"]: index for index, entry in enumerate(active)}
    for item in parsed_by_name.values():
        for box in item["boxes"]:
            box["class_id"] = dense_id[box["class_name"]]
    exported_classes = [
        {
            "id": dense_id[entry["name"]],
            "name": entry["name"],
            "display_name": entry["display_name"],
            "color": entry["color"],
            "box_count": counts[entry["name"]],
            "minimum_boxes": entry["minimum_boxes"],
            "minimum_met": counts[entry["name"]] >= entry["minimum_boxes"],
        }
        for entry in active
    ]
    insufficient = [entry["name"] for entry in exported_classes if not entry["minimum_met"]]
    document = {
        "schema_version": 2,
        "label_quality": "human_verified",
        "allowed_use": "training_and_deployment",
        "strict_class_lock": True,
        "class_policy": "only_human_annotated_classes",
        "identity_policy": "human_cvat_attribute_with_uncertain_default",
        "source": "cvat_for_images_1_1",
        "source_export": str(cvat_export.resolve()),
        "labeling_manifest": str(labeling_manifest.resolve()),
        "image_root": str((labeling_manifest.parent / manifest.get("image_root", ".")).resolve()),
        "classes": exported_classes,
        "training_ready": not insufficient,
        "insufficient_classes": insufficient,
        "identity_counts": identity_counts,
        "shape_counts": shape_counts,
        "items": [parsed_by_name[name] for name in sorted(parsed_by_name)],
    }
    save_review_document(output_file, document)
    return {
        "output": str(output_file.resolve()),
        "image_count": len(document["items"]),
        "annotation_count": len(raw_annotations),
        "box_count": len(raw_annotations),
        "shape_counts": shape_counts,
        "classes": exported_classes,
        "training_ready": not insufficient,
        "insufficient_classes": insufficient,
        "identity_counts": identity_counts,
    }


def combine_review_documents(
    sources: list[Path], class_registry: Path, output_file: Path
) -> dict[str, Any]:
    """Materialize one reviewed-frame catalog. Later snapshots replace identical frames."""
    registry = load_class_registry(class_registry)
    class_ids = {entry["name"]: index for index, entry in enumerate(registry)}
    classes = [{**entry, "id": class_ids[entry["name"]]} for entry in registry]
    frames = {}
    replaced = 0
    changed = 0
    for source in sources:
        document = json.loads(source.read_text(encoding="utf-8"))
        root = Path(document["image_root"]).resolve()
        for item in document["items"]:
            if item.get("status") != "reviewed":
                continue
            path = (root / _relative_path(item["image"])).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise TrainingDataError(f"样本源图不存在或越界：{path}")
            key = _sha256(path)
            if key in frames:
                replaced += 1
                previous_item = frames[key][1]
                if item["video_id"] != previous_item["video_id"]:
                    raise TrainingDataError(f"同一张原图的录像分组不一致，请先统一分组：{path}")
                old_boxes = [{k: v for k, v in box.items() if k != "class_id"}
                             for box in previous_item["boxes"]]
                new_boxes = [{k: v for k, v in box.items() if k != "class_id"}
                             for box in item["boxes"]]
                changed += old_boxes != new_boxes
            frames[key] = (path, item, source)
    if not frames:
        raise TrainingDataError("样本目录没有已复核图片")

    images = output_file.parent / "reviewed-frames"
    images.mkdir(parents=True, exist_ok=True)
    items = []
    counts = dict.fromkeys(class_ids, 0)
    shapes: dict[str, int] = {}
    for key, (path, item, source) in frames.items():
        boxes = []
        for box in item["boxes"]:
            name = box["class_name"]
            if name not in class_ids:
                raise TrainingDataError(f"未登记类别 {name}，来源图像 {path}")
            boxes.append({**box, "class_id": class_ids[name]})
            counts[name] += 1
            shape = box.get("shape_type", "rectangle")
            shapes[shape] = shapes.get(shape, 0) + 1
        source_name = sample_filename_token(str(item.get("sample_source") or source.parent.name))
        original_image = item.get("original_image", item["image"])
        stem = sample_filename_token(_relative_path(original_image).stem)
        sample_stem = f"{source_name}__{stem}__{key[:16]}"
        name = sample_stem + path.suffix.lower()
        group = str(item["video_id"])
        if not group:
            raise TrainingDataError(f"缺少录像分组：{path}")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", group):
            group = "video-" + hashlib.sha256(group.encode()).hexdigest()[:20]
        row = {
            **item, "image": name, "original_image": original_image, "sample_source": source_name,
            "sample_stem": sample_stem, "video_id": group, "boxes": boxes,
        }
        validate_review_item(row, classes=classes)
        try:
            os.link(path, images / name)
        except OSError:
            shutil.copy2(path, images / name)
        items.append(row)

    active = []
    for entry in classes:
        count = counts[entry["name"]]
        if count:
            active.append({**entry, "box_count": count, "minimum_met": count >= entry["minimum_boxes"]})
    insufficient = [entry["name"] for entry in active if not entry["minimum_met"]]
    report = {
        "sources": [str(path) for path in sources],
        "image_count": len(items), "duplicate_frames": replaced, "changed_duplicates": changed,
        "classes": active, "shape_counts": shapes,
        "training_ready": bool(active) and not insufficient, "insufficient_classes": insufficient,
    }
    save_review_document(output_file, {
        **report, "schema_version": 2, "label_quality": "human_verified",
        "allowed_use": "training_and_deployment",
        "strict_class_lock": True, "image_root": str(images.resolve()), "items": items,
    })
    return report


def run_cvat_training_workflow(
    *,
    image_root: Path | None,
    cvat_export: Path | None,
    labeling_manifest: Path | None,
    class_registry: Path,
    work_root: Path,
    model_name: str,
    segmentation_model_name: str,
    epochs: int,
    image_size: int,
    batch: int,
    device: str,
    workers: int,
    validation_fraction: float,
    min_map50: float,
    min_recall: float,
    export_format: str,
    quantize: int,
    tasks: tuple[str, ...] = ("detect", "segment"),
    prepare_only: bool = False,
    require_complete_classes: bool = False,
    annotation_sources: tuple[Path, ...] = (),
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """导入一次 CVAT 标注，再按指定任务生成数据、训练及导出。"""
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - {"detect", "segment"}:
        raise TrainingDataError("检测/分割训练任务不合法")
    if work_root.exists():
        raise TrainingDataError(f"训练作业目录已存在，拒绝覆盖：{work_root}")
    work_root.mkdir(parents=True)
    marker = work_root / ".incomplete.json"
    marker.write_text(
        json.dumps({"status": "running", "started_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf-8",
    )
    try:
        annotations_file = work_root / "annotations.json"
        sources = list(annotation_sources)
        if cvat_export is not None and labeling_manifest is not None:
            imported = work_root / "new-cvat-annotations.json" if sources else annotations_file
            annotation_result = import_cvat_annotations(
                cvat_export=cvat_export, labeling_manifest=labeling_manifest,
                class_registry=class_registry, output_file=imported,
            )
            sources.append(imported)
        if annotation_sources:
            annotation_result = combine_review_documents(sources, class_registry, annotations_file)
            image_root = work_root / "reviewed-frames"
        if not sources or image_root is None:
            raise TrainingDataError("缺少 CVAT 导出或规范化标注")
        if not annotation_result["training_ready"]:
            raise TrainingDataError(
                "以下已使用类别的人工框不足："
                + ", ".join(annotation_result["insufficient_classes"])
            )
        if require_complete_classes:
            expected = {entry["name"] for entry in load_class_registry(class_registry)
                        if entry["required_for_training"]}
            actual = {entry["name"] for entry in annotation_result["classes"]}
            if expected - actual:
                raise TrainingDataError(f"统一识别训练缺少配置中的类别：{sorted(expected - actual)}")
        has_polygons = bool(annotation_result["shape_counts"].get("polygon", 0))
        if (tasks == ("segment",) or require_complete_classes) and not has_polygons:
            raise TrainingDataError("分割训练需要至少一个多边形标注")
        result = dict.fromkeys(("dataset", "training", "export", "segmentation_dataset",
                                "segmentation_training", "segmentation_export"))
        active_tasks = [task for task in tasks if task == "detect" or has_polygons]
        for task in active_tasks:
            prefix, model, run_name = (
                ("", model_name, "detector") if task == "detect"
                else ("segmentation_", segmentation_model_name, "segmenter")
            )
            dataset = (datasets_root or work_root / "datasets") / task
            result[prefix + "dataset"] = export_yolo_dataset(
                image_root=image_root,
                annotations_file=annotations_file,
                output_root=dataset,
                validation_fraction=validation_fraction,
                task_type=task,
                require_class_coverage=require_complete_classes,
                replace_existing=True,
            )
            if prepare_only:
                continue
            training = train_cat_detector(
                dataset_yaml=dataset / "data.yaml",
                model_name=model,
                output_root=work_root / "runs",
                run_name=run_name,
                epochs=epochs,
                image_size=image_size,
                batch=batch,
                device=device,
                workers=workers,
                min_map50=min_map50,
                min_recall=min_recall,
            )
            result[prefix + "training"] = training
            if training["deployment_allowed"]:
                result[prefix + "export"] = export_cat_detector(
                    model_path=Path(training["best_model"]),
                    export_format=export_format,
                    image_size=image_size,
                    device="cpu",
                    quantize=quantize,
                    calibration_data=(dataset / "data.yaml") if quantize == 8 else None,
                )
        workflow_passed = all(result["export" if task == "detect" else "segmentation_export"] for task in active_tasks)
        result.update({
            "status": "prepared" if prepare_only else "complete" if workflow_passed else "trained_quality_gate_failed",
            "work_root": str(work_root.resolve()),
            "annotations": annotation_result,
        })
        (work_root / "workflow-result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        marker.unlink()
        return result
    except Exception as error:
        marker.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                    "error": str(error),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise
