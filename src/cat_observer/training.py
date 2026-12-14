"""4070训练主机使用的抽帧和通用猫检测工具。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Callable, Iterable
import uuid


class TrainingDataError(ValueError):
    """训练数据路径、参数或外部程序不符合要求。"""


Runner = Callable[..., subprocess.CompletedProcess[str]]


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(parent.resolve(strict=False))
    except ValueError:
        return False
    return True


def _video_id(path: Path) -> str:
    digest = hashlib.sha256(str(path.resolve(strict=False)).encode("utf-8")).hexdigest()[:10]
    return f"{path.stem}-{digest}"


@dataclass(frozen=True)
class SamplingPlan:
    input_path: Path
    output_root: Path
    interval_seconds: float = 5.0
    max_width: int = 960
    jpeg_quality: int = 4

    def validate(self) -> "SamplingPlan":
        if not self.input_path.is_file():
            raise TrainingDataError(f"输入录像不存在：{self.input_path}")
        if self.interval_seconds <= 0:
            raise TrainingDataError("抽帧间隔必须大于0")
        if self.max_width < 160 or self.max_width > 4096:
            raise TrainingDataError("max_width 必须在160到4096之间")
        if self.jpeg_quality < 2 or self.jpeg_quality > 31:
            raise TrainingDataError("jpeg_quality 必须在2到31之间")
        if _inside(self.output_root, self.input_path.parent):
            raise TrainingDataError("抽帧结果不能写入原始录像目录")
        return self


def build_sampling_command(plan: SamplingPlan, destination: Path) -> list[str]:
    fps = 1.0 / plan.interval_seconds
    video_filter = f"fps={fps:.12g},scale='min({plan.max_width},iw)':-2"
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-err_detect",
        "ignore_err",
        "-i",
        str(plan.input_path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        video_filter,
        "-q:v",
        str(plan.jpeg_quality),
        "-vsync",
        "vfr",
        str(destination / "frame_%06d.jpg"),
    ]


def sample_video(
    plan: SamplingPlan,
    *,
    runner: Runner = subprocess.run,
) -> dict[str, Any]:
    plan.validate()
    video_id = _video_id(plan.input_path)
    output_root = plan.output_root.resolve(strict=False)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / video_id
    manifest_path = destination / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sampling = {
            "interval_seconds": plan.interval_seconds,
            "max_width": plan.max_width,
            "jpeg_quality": plan.jpeg_quality,
        }
        if (
            existing.get("source_path") == str(plan.input_path.resolve())
            and existing.get("sampling") == expected_sampling
        ):
            return {
                "video_id": video_id,
                "destination": str(destination),
                "frame_count": int(existing.get("frame_count") or 0),
                "manifest": str(manifest_path),
                "reused": True,
            }
        raise TrainingDataError(f"已有抽帧结果参数不同，拒绝覆盖：{destination}")

    if destination.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        quarantine = output_root / f"{video_id}.incomplete-{timestamp}"
        if quarantine.exists():
            quarantine = output_root / f"{quarantine.name}-{uuid.uuid4().hex[:8]}"
        destination.replace(quarantine)

    temporary = output_root / f".{video_id}.tmp-{uuid.uuid4().hex}"
    temporary.mkdir(parents=False, exist_ok=False)
    command = build_sampling_command(plan, temporary)
    completed = runner(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        failed = output_root / f"{video_id}.incomplete-{uuid.uuid4().hex[:8]}"
        temporary.replace(failed)
        raise TrainingDataError(
            f"FFmpeg抽帧失败，产物保留在 {failed}："
            f"{(completed.stderr or '').strip()[-2000:]}"
        )

    frames = sorted(temporary.glob("frame_*.jpg"))
    manifest = {
        "schema_version": 1,
        "video_id": video_id,
        "source_path": str(plan.input_path.resolve()),
        "source_name": plan.input_path.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sampling": {
            "interval_seconds": plan.interval_seconds,
            "max_width": plan.max_width,
            "jpeg_quality": plan.jpeg_quality,
        },
        "frame_count": len(frames),
        "frames": [
            {
                "file": frame.name,
                "sequence": index,
                "approx_offset_seconds": round((index - 1) * plan.interval_seconds, 3),
            }
            for index, frame in enumerate(frames, start=1)
        ],
    }
    temporary_manifest = temporary / "manifest.json"
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    manifest_path = destination / "manifest.json"
    return {
        "video_id": video_id,
        "destination": str(destination),
        "frame_count": len(frames),
        "manifest": str(manifest_path),
        "reused": False,
    }


def discover_videos(root: Path, extensions: Iterable[str]) -> list[Path]:
    normalized = {
        value.lower() if value.startswith(".") else f".{value.lower()}"
        for value in extensions
    }
    if not root.is_dir():
        raise TrainingDataError(f"录像样本目录不存在：{root}")
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in normalized)


def serialize_detections(result: Any, image_root: Path) -> dict[str, Any]:
    """把Ultralytics结果转换为不依赖其对象类型的稳定JSON结构。"""
    image_path = Path(result.path).resolve(strict=False)
    try:
        relative = image_path.relative_to(image_root.resolve(strict=False)).as_posix()
    except ValueError:
        relative = image_path.name
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is not None:
        xyxy_values = boxes.xyxy.detach().cpu().tolist()
        confidence_values = boxes.conf.detach().cpu().tolist()
        class_values = boxes.cls.detach().cpu().tolist()
        for xyxy, confidence, class_id in zip(
            xyxy_values, confidence_values, class_values, strict=True
        ):
            detections.append(
                {
                    "class_id": int(class_id),
                    "class_name": str(result.names[int(class_id)]),
                    "confidence": round(float(confidence), 6),
                    "xyxy": [round(float(value), 3) for value in xyxy],
                }
            )
    return {
        "image": relative,
        "width": int(result.orig_shape[1]),
        "height": int(result.orig_shape[0]),
        "detections": detections,
    }


def detect_cats(
    *,
    image_root: Path,
    output_file: Path,
    model_name: str,
    confidence: float,
    device: str,
    batch: int,
) -> dict[str, Any]:
    if not image_root.is_dir():
        raise TrainingDataError(f"抽帧目录不存在：{image_root}")
    if not 0 < confidence < 1:
        raise TrainingDataError("confidence 必须在0和1之间")
    if batch <= 0:
        raise TrainingDataError("batch 必须为正整数")
    if _inside(output_file, image_root):
        raise TrainingDataError("检测结果不能混入抽帧图片目录")
    images = sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise TrainingDataError("抽帧目录中没有图片")

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise TrainingDataError("尚未安装GPU训练依赖，请安装项目的[gpu]依赖") from error

    model = YOLO(model_name)
    cat_ids = [index for index, name in model.names.items() if str(name).lower() == "cat"]
    if len(cat_ids) != 1:
        raise TrainingDataError(f"模型猫类别不唯一：{cat_ids}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(output_file.suffix + ".tmp")
    image_count = 0
    detection_count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        # Ultralytics treats a Python list of image paths as one in-memory batch.
        # Split explicitly so a large review set cannot silently ignore --batch
        # and exhaust GPU memory during warmup.
        for start in range(0, len(images), batch):
            image_batch = images[start : start + batch]
            results = model.predict(
                source=[str(path) for path in image_batch],
                classes=cat_ids,
                conf=confidence,
                device=device,
                batch=batch,
                stream=True,
                verbose=False,
            )
            for result in results:
                row = serialize_detections(result, image_root)
                image_count += 1
                detection_count += len(row["detections"])
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output_file)
    return {
        "model": model_name,
        "device": device,
        "confidence": confidence,
        "image_count": image_count,
        "detection_count": detection_count,
        "images_with_cats": sum(
            1
            for line in output_file.read_text(encoding="utf-8").splitlines()
            if (json.loads(line).get("detections") or [])
        ),
        "output": str(output_file.resolve()),
    }


def check_training_environment() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
    }
    try:
        import torch

        result["torch"] = torch.__version__
        result["torch_cuda_version"] = torch.version.cuda
        result["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
            result["compute_capability"] = list(torch.cuda.get_device_capability(0))
            result["gpu_memory_bytes"] = int(
                torch.cuda.get_device_properties(0).total_memory
            )
    except ImportError:
        result["torch"] = None
        result["cuda_available"] = False

    try:
        import ultralytics

        result["ultralytics"] = ultralytics.__version__
    except ImportError:
        result["ultralytics"] = None
    result["ready_for_gpu_training"] = bool(
        result.get("cuda_available") and result.get("ultralytics")
    )
    return result


def _require_training_runtime(device: str):
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise TrainingDataError("缺少PyTorch或Ultralytics，请先准备训练环境") from error
    if str(device).lower() != "cpu" and not torch.cuda.is_available():
        raise TrainingDataError("当前PyTorch不能使用CUDA，拒绝假装在GPU上训练")
    return YOLO


def train_cat_detector(
    *,
    dataset_yaml: Path,
    model_name: str,
    output_root: Path,
    run_name: str,
    epochs: int,
    image_size: int,
    batch: int,
    device: str,
    workers: int,
    allow_pseudo_labels: bool = False,
    min_map50: float = 0.5,
    min_recall: float = 0.5,
) -> dict[str, Any]:
    if not dataset_yaml.is_file():
        raise TrainingDataError(f"数据集配置不存在：{dataset_yaml}")
    if epochs <= 0 or image_size <= 0 or batch == 0 or workers < 0:
        raise TrainingDataError("训练参数不合法")
    if not 0 <= min_map50 <= 1 or not 0 <= min_recall <= 1:
        raise TrainingDataError("质量门槛必须在0到1之间")
    dataset_manifest_file = dataset_yaml.parent / "manifest.json"
    dataset_manifest: dict[str, Any] = {}
    if dataset_manifest_file.is_file():
        dataset_manifest = json.loads(dataset_manifest_file.read_text(encoding="utf-8"))
    allowed_use = dataset_manifest.get("allowed_use", "unknown")
    if allowed_use == "offline_bootstrap_only" and not allow_pseudo_labels:
        raise TrainingDataError(
            "该数据集含未经人工复核的伪标注；仅做离线实验时请显式传入 allow_pseudo_labels"
        )
    YOLO = _require_training_runtime(device)
    model = YOLO(model_name)
    # 同一张图可以有多类物体，使用温和的类别权重保留所有训练图。
    class_weight_power = 0.5
    training_result = model.train(
        data=str(dataset_yaml.resolve()),
        epochs=epochs,
        imgsz=image_size,
        batch=batch,
        device=device,
        workers=workers,
        project=str(output_root.resolve()),
        name=run_name,
        seed=42,
        deterministic=True,
        pretrained=True,
        cls_pw=class_weight_power,
        plots=True,
        verbose=True,
    )
    save_dir = Path(training_result.save_dir).resolve()
    metrics_source = getattr(training_result, "results_dict", {}) or {}

    def metric_value(*names: str) -> float | None:
        for name in names:
            if name not in metrics_source:
                continue
            try:
                return float(metrics_source[name])
            except (TypeError, ValueError):
                return None
        return None

    task_type = str(dataset_manifest.get("task_type") or "detect")
    if task_type == "segment":
        map50 = metric_value("metrics/mAP50(M)", "metrics/mAP50")
        recall = metric_value("metrics/recall(M)", "metrics/recall")
    else:
        map50 = metric_value("metrics/mAP50(B)", "metrics/mAP50")
        recall = metric_value("metrics/recall(B)", "metrics/recall")
    quality_gate_passed = bool(
        map50 is not None
        and recall is not None
        and map50 >= min_map50
        and recall >= min_recall
    )
    manifest_classes = dataset_manifest.get("classes") or []
    classes_are_annotated = bool(manifest_classes) and all(
        int(entry.get("box_count", 0)) > 0
        for entry in manifest_classes
        if isinstance(entry, dict)
    ) and all(isinstance(entry, dict) for entry in manifest_classes)
    deployment_allowed = bool(
        dataset_manifest
        and dataset_manifest.get("label_quality") == "human_verified"
        and allowed_use == "training_and_deployment"
        and dataset_manifest.get("strict_class_lock") is True
        and classes_are_annotated
        and quality_gate_passed
    )
    result = {
        "save_dir": str(save_dir),
        "best_model": str(save_dir / "weights" / "best.pt"),
        "last_model": str(save_dir / "weights" / "last.pt"),
        "dataset": str(dataset_yaml.resolve()),
        "base_model": model_name,
        "task_type": task_type,
        "epochs": epochs,
        "image_size": image_size,
        "batch": batch,
        "device": device,
        "seed": 42,
        "class_weight_power": class_weight_power,
        "dataset_label_quality": dataset_manifest.get("label_quality", "unknown"),
        "dataset_allowed_use": allowed_use,
        "classes": manifest_classes,
        "strict_class_lock": dataset_manifest.get("strict_class_lock") is True,
        "metrics": {"map50": map50, "recall": recall},
        "quality_thresholds": {"min_map50": min_map50, "min_recall": min_recall},
        "quality_gate_passed": quality_gate_passed,
        "deployment_allowed": deployment_allowed,
    }
    (save_dir / "cat-observer-run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "created_at": datetime.now(timezone.utc).isoformat(),
                **result,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


def export_cat_detector(
    *,
    model_path: Path,
    export_format: str,
    image_size: int,
    device: str,
    quantize: int,
    calibration_data: Path | None,
) -> dict[str, Any]:
    if not model_path.is_file():
        raise TrainingDataError(f"模型不存在：{model_path}")
    run_manifest_file = model_path.parent.parent / "cat-observer-run.json"
    if not run_manifest_file.is_file():
        raise TrainingDataError("模型缺少训练来源证明，拒绝导出到NAS")
    run_manifest = json.loads(run_manifest_file.read_text(encoding="utf-8"))
    if not run_manifest.get("deployment_allowed", False):
        raise TrainingDataError("模型来自伪标注或未审核数据，拒绝导出到NAS")
    if export_format not in {"onnx", "openvino"}:
        raise TrainingDataError("第一版只允许导出onnx或openvino")
    if quantize not in {8, 16, 32}:
        raise TrainingDataError("quantize只能为8、16或32")
    if quantize == 8 and (calibration_data is None or not calibration_data.is_file()):
        raise TrainingDataError("INT8导出必须提供代表性校准数据集YAML")
    YOLO = _require_training_runtime(device)
    model = YOLO(str(model_path.resolve()))
    arguments: dict[str, Any] = {
        "format": export_format,
        "imgsz": image_size,
        "device": device,
        "quantize": quantize,
    }
    if calibration_data is not None:
        arguments["data"] = str(calibration_data.resolve())
    exported = model.export(**arguments)
    return {
        "source_model": str(model_path.resolve()),
        "format": export_format,
        "quantize": quantize,
        "image_size": image_size,
        "artifact": str(Path(exported).resolve()),
    }


def create_contact_sheets(
    *,
    image_root: Path,
    output_root: Path,
    columns: int = 10,
    thumbnail_width: int = 192,
) -> dict[str, Any]:
    if not image_root.is_dir():
        raise TrainingDataError(f"抽帧目录不存在：{image_root}")
    if _inside(output_root, image_root):
        raise TrainingDataError("总览图不能写入抽帧原图目录")
    if columns < 2 or columns > 30 or thumbnail_width < 96 or thumbnail_width > 512:
        raise TrainingDataError("总览图列数或缩略图宽度不合法")
    try:
        from PIL import Image, ImageDraw
    except ImportError as error:
        raise TrainingDataError("生成总览图需要Pillow") from error

    output_root.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, Any]] = []
    for video_dir in sorted(path for path in image_root.iterdir() if path.is_dir()):
        frames = sorted(video_dir.glob("frame_*.jpg"))
        if not frames:
            continue
        with Image.open(frames[0]) as first:
            thumbnail_height = max(54, round(thumbnail_width * first.height / first.width))
        label_height = 18
        rows = (len(frames) + columns - 1) // columns
        sheet = Image.new(
            "RGB",
            (columns * thumbnail_width, rows * (thumbnail_height + label_height)),
            color=(20, 20, 20),
        )
        draw = ImageDraw.Draw(sheet)
        for index, frame in enumerate(frames):
            row, column = divmod(index, columns)
            x = column * thumbnail_width
            y = row * (thumbnail_height + label_height)
            with Image.open(frame) as source:
                image = source.convert("RGB")
                image.thumbnail((thumbnail_width, thumbnail_height))
                tile = Image.new("RGB", (thumbnail_width, thumbnail_height), color=(0, 0, 0))
                tile.paste(
                    image,
                    ((thumbnail_width - image.width) // 2, (thumbnail_height - image.height) // 2),
                )
                sheet.paste(tile, (x, y))
            draw.text((x + 3, y + thumbnail_height + 2), frame.stem, fill=(240, 240, 240))
        destination = output_root / f"{video_dir.name}.jpg"
        sheet.save(destination, quality=90, optimize=True)
        outputs.append(
            {
                "video_id": video_dir.name,
                "frame_count": len(frames),
                "file": str(destination.resolve()),
            }
        )
    return {"sheet_count": len(outputs), "sheets": outputs}


def rank_motion_frames(
    *,
    image_root: Path,
    output_file: Path,
    top_per_video: int = 30,
    pixel_threshold: int = 24,
    analysis_width: int = 320,
) -> dict[str, Any]:
    """Rank changed frames for active learning; never modifies source images."""
    if not image_root.is_dir():
        raise TrainingDataError(f"抽帧目录不存在：{image_root}")
    if _inside(output_file, image_root):
        raise TrainingDataError("运动排序结果不能混入抽帧原图目录")
    if not 1 <= top_per_video <= 500:
        raise TrainingDataError("top_per_video 必须在1到500之间")
    if not 1 <= pixel_threshold <= 254 or not 64 <= analysis_width <= 1920:
        raise TrainingDataError("运动分析阈值或宽度不合法")
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise TrainingDataError("运动候选排序需要OpenCV和NumPy") from error

    videos: list[dict[str, Any]] = []
    selected_total = 0
    for video_dir in sorted(path for path in image_root.iterdir() if path.is_dir()):
        frames = sorted(video_dir.glob("frame_*.jpg"))
        if len(frames) < 2:
            continue
        previous = None
        previous_path = None
        scores: list[dict[str, Any]] = []
        for frame in frames:
            image = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise TrainingDataError(f"无法读取抽帧图片：{frame}")
            height, width = image.shape[:2]
            target_height = max(1, round(height * analysis_width / width))
            small = cv2.resize(image, (analysis_width, target_height), interpolation=cv2.INTER_AREA)
            if previous is not None:
                difference = cv2.absdiff(previous, small)
                changed_fraction = float(np.mean(difference >= pixel_threshold))
                mean_difference = float(np.mean(difference) / 255.0)
                global_change = changed_fraction >= 0.65
                # Camera pan or lighting jumps remain reviewable, but should not
                # crowd every local-motion candidate out of the active queue.
                rank_score = changed_fraction * (0.25 if global_change else 1.0)
                scores.append(
                    {
                        "image": frame.relative_to(image_root).as_posix(),
                        "previous_image": previous_path.relative_to(image_root).as_posix(),
                        "changed_fraction": round(changed_fraction, 6),
                        "mean_difference": round(mean_difference, 6),
                        "global_change": global_change,
                        "rank_score": round(rank_score, 6),
                    }
                )
            previous = small
            previous_path = frame
        ranked = sorted(
            scores,
            key=lambda row: (row["rank_score"], row["mean_difference"], row["image"]),
            reverse=True,
        )
        selected = ranked[:top_per_video]
        selected_total += len(selected)
        videos.append(
            {
                "video_id": video_dir.name,
                "frame_count": len(frames),
                "selected_count": len(selected),
                "candidates": selected,
            }
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "image_root": str(image_root.resolve()),
        "top_per_video": top_per_video,
        "pixel_threshold": pixel_threshold,
        "analysis_width": analysis_width,
        "video_count": len(videos),
        "selected_count": selected_total,
        "videos": videos,
    }
    temporary = output_file.with_suffix(output_file.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output_file)
    return {
        "output": str(output_file.resolve()),
        "video_count": len(videos),
        "selected_count": selected_total,
    }


def _box_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def ensemble_cat_detections(
    *,
    detection_files: list[Path],
    output_file: Path,
    min_confidence: float = 0.15,
    iou_threshold: float = 0.5,
    min_votes: int = 2,
) -> dict[str, Any]:
    """Keep boxes supported by independent teacher models."""
    if len(detection_files) < 2 or any(not path.is_file() for path in detection_files):
        raise TrainingDataError("集成至少需要两个存在的预标注文件")
    if not 0 <= min_confidence < 1 or not 0 < iou_threshold <= 1:
        raise TrainingDataError("集成置信度或IoU阈值不合法")
    if not 2 <= min_votes <= len(detection_files):
        raise TrainingDataError("min_votes必须介于2和模型数量之间")

    models: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for path in detection_files:
        rows: dict[str, dict[str, Any]] = {}
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise TrainingDataError(f"{path.name}第{line_number}行不是有效JSON") from error
            image = str(row.get("image", ""))
            if not image or image in rows:
                raise TrainingDataError(f"{path.name}包含空或重复图片路径")
            rows[image] = row
        models.append((path.stem, rows))

    reference_images = set(models[0][1])
    if any(set(rows) != reference_images for _, rows in models[1:]):
        raise TrainingDataError("集成预标注文件的图片集合不一致")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(output_file.suffix + ".tmp")
    image_count = 0
    detection_count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for image in sorted(reference_images):
            reference = models[0][1][image]
            width, height = int(reference["width"]), int(reference["height"])
            candidates = []
            for model_name, rows in models:
                row = rows[image]
                if (int(row["width"]), int(row["height"])) != (width, height):
                    raise TrainingDataError(f"图片尺寸在模型间不一致：{image}")
                for detection in row.get("detections") or []:
                    confidence = float(detection.get("confidence") or 0)
                    xyxy = [float(value) for value in detection.get("xyxy") or []]
                    if confidence >= min_confidence and len(xyxy) == 4:
                        candidates.append(
                            {
                                "model": model_name,
                                "confidence": confidence,
                                "xyxy": xyxy,
                            }
                        )
            candidates.sort(key=lambda row: row["confidence"], reverse=True)
            clusters: list[list[dict[str, Any]]] = []
            for candidate in candidates:
                best_cluster = None
                best_overlap = 0.0
                for cluster in clusters:
                    if candidate["model"] in {item["model"] for item in cluster}:
                        continue
                    overlap = max(_box_iou(candidate["xyxy"], item["xyxy"]) for item in cluster)
                    if overlap >= iou_threshold and overlap > best_overlap:
                        best_cluster, best_overlap = cluster, overlap
                if best_cluster is None:
                    clusters.append([candidate])
                else:
                    best_cluster.append(candidate)

            detections = []
            for cluster in clusters:
                if len(cluster) < min_votes:
                    continue
                representative = max(cluster, key=lambda row: row["confidence"])
                detections.append(
                    {
                        "class_id": 15,
                        "class_name": "cat",
                        "confidence": round(representative["confidence"], 6),
                        "xyxy": [round(value, 3) for value in representative["xyxy"]],
                        "teacher_votes": len(cluster),
                        "teacher_models": sorted(item["model"] for item in cluster),
                        "mean_confidence": round(
                            sum(item["confidence"] for item in cluster) / len(cluster), 6
                        ),
                    }
                )
            image_count += 1
            detection_count += len(detections)
            handle.write(
                json.dumps(
                    {
                        "image": image,
                        "width": width,
                        "height": height,
                        "detections": detections,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    temporary.replace(output_file)
    images_with_cats = sum(
        1
        for line in output_file.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("detections")
    )
    return {
        "output": str(output_file.resolve()),
        "models": [name for name, _ in models],
        "image_count": image_count,
        "detection_count": detection_count,
        "images_with_cats": images_with_cats,
        "min_votes": min_votes,
        "min_confidence": min_confidence,
        "iou_threshold": iou_threshold,
    }


def render_detection_review(
    *,
    image_root: Path,
    detections_file: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Render only positive prelabels as review copies without touching source frames."""
    if not image_root.is_dir():
        raise TrainingDataError(f"抽帧目录不存在：{image_root}")
    if not detections_file.is_file():
        raise TrainingDataError(f"预标注文件不存在：{detections_file}")
    if _inside(output_root, image_root):
        raise TrainingDataError("复核图片不能写入抽帧原图目录")
    try:
        from PIL import Image, ImageDraw
    except ImportError as error:
        raise TrainingDataError("生成复核图片需要Pillow") from error

    output_root.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    detection_count = 0
    for line_number, line in enumerate(
        detections_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise TrainingDataError(f"预标注第{line_number}行不是有效JSON") from error
        detections = row.get("detections") or []
        if not detections:
            continue
        relative = Path(str(row.get("image", "")))
        source = (image_root / relative).resolve()
        if not _inside(source, image_root.resolve()) or not source.is_file():
            raise TrainingDataError(f"预标注第{line_number}行图片路径不安全或不存在")
        destination = (output_root / relative).with_suffix(".jpg")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        draw = ImageDraw.Draw(image)
        line_width = max(2, round(min(image.size) / 240))
        for detection in detections:
            xyxy = detection.get("xyxy") or []
            if len(xyxy) != 4:
                raise TrainingDataError(f"预标注第{line_number}行检测框格式错误")
            x1, y1, x2, y2 = (float(value) for value in xyxy)
            draw.rectangle((x1, y1, x2, y2), outline=(255, 215, 0), width=line_width)
            label = (
                f"{detection.get('class_name', 'cat')} "
                f"{float(detection.get('confidence', 0)):.2f}"
            )
            text_box = draw.textbbox((x1, y1), label)
            text_height = text_box[3] - text_box[1] + 4
            label_top = max(0, y1 - text_height)
            draw.rectangle(
                (x1, label_top, x1 + text_box[2] - text_box[0] + 6, y1),
                fill=(255, 215, 0),
            )
            draw.text((x1 + 3, label_top + 1), label, fill=(0, 0, 0))
        image.save(destination, quality=92, optimize=True)
        detection_count += len(detections)
        rendered.append(
            {
                "image": relative.as_posix(),
                "review_copy": str(destination.resolve()),
                "detection_count": len(detections),
            }
        )

    manifest = output_root / "review-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "source": str(detections_file.resolve()),
                "image_count": len(rendered),
                "detection_count": detection_count,
                "status": "requires_human_review",
                "images": rendered,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "image_count": len(rendered),
        "detection_count": detection_count,
        "manifest": str(manifest.resolve()),
        "output_dir": str(output_root.resolve()),
    }

