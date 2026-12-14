"""4070训练主机命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .annotations import (
    create_bootstrap_review_document,
    export_yolo_dataset,
    serve_annotation_ui,
)
from .cvat_workflow import (
    import_cvat_annotations,
    prepare_cvat_package,
    run_cvat_training_workflow,
)

from .training import (
    SamplingPlan,
    TrainingDataError,
    check_training_environment,
    create_contact_sheets,
    detect_cats,
    discover_videos,
    ensemble_cat_detections,
    export_cat_detector,
    rank_motion_frames,
    render_detection_review,
    sample_video,
    train_cat_detector,
)


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="小猫模型训练数据工具")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("check-env", help="检查PyTorch、CUDA、显卡和Ultralytics")

    sample = commands.add_parser("sample", help="从本地录像工作副本低帧率抽样")
    sample.add_argument("--input-dir", type=Path, required=True)
    sample.add_argument("--output-dir", type=Path, required=True)
    sample.add_argument("--interval", type=float, default=5.0)
    sample.add_argument("--max-width", type=int, default=960)
    sample.add_argument("--jpeg-quality", type=int, default=4)

    detect = commands.add_parser("detect", help="使用通用YOLO模型筛选含猫图片")
    detect.add_argument("--image-dir", type=Path, required=True)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--model", default="yolo26n.pt")
    detect.add_argument("--confidence", type=float, default=0.15)
    detect.add_argument("--device", default="0")
    detect.add_argument("--batch", type=int, default=32)

    train = commands.add_parser("train", help="训练人工复核后的单类猫检测模型")
    train.add_argument("--data", type=Path, required=True, help="YOLO数据集YAML")
    train.add_argument("--model", default="yolo26n.pt")
    train.add_argument("--output-dir", type=Path, default=Path("runs"))
    train.add_argument("--name", default="cat-detector-yolo26n")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=-1)
    train.add_argument("--device", default="0")
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--min-map50", type=float, default=0.5)
    train.add_argument("--min-recall", type=float, default=0.5)
    train.add_argument(
        "--allow-pseudo-labels",
        action="store_true",
        help="仅用于离线冒烟实验；不会使模型获得部署资格",
    )

    export = commands.add_parser("export", help="导出NAS部署模型")
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--format", choices=["onnx", "openvino"], default="openvino")
    export.add_argument("--imgsz", type=int, default=640)
    export.add_argument("--device", default="cpu")
    export.add_argument("--quantize", type=int, choices=[8, 16, 32], default=32)
    export.add_argument("--data", type=Path, default=None, help="INT8校准数据集YAML")

    contact = commands.add_parser("contact-sheet", help="为每段抽帧生成缩略总览图")
    contact.add_argument("--image-dir", type=Path, required=True)
    contact.add_argument("--output-dir", type=Path, required=True)
    contact.add_argument("--columns", type=int, default=10)
    contact.add_argument("--thumbnail-width", type=int, default=192)

    review = commands.add_parser("render-review", help="将预标注框绘制成只读复核副本")
    review.add_argument("--image-dir", type=Path, required=True)
    review.add_argument("--detections", type=Path, required=True)
    review.add_argument("--output-dir", type=Path, required=True)

    annotate = commands.add_parser("annotate", help="启动本机猫框复核界面")
    annotate.add_argument("--image-dir", type=Path, required=True)
    annotate.add_argument("--detections", type=Path, required=True)
    annotate.add_argument("--output", type=Path, required=True)
    annotate.add_argument("--min-confidence", type=float, default=0.5)
    annotate.add_argument("--host", default="127.0.0.1")
    annotate.add_argument("--port", type=int, default=8765)

    dataset = commands.add_parser("build-dataset", help="从已复核框导出录像隔离的YOLO数据集")
    dataset.add_argument("--image-dir", type=Path, required=True)
    dataset.add_argument("--annotations", type=Path, required=True)
    dataset.add_argument("--output-dir", type=Path, required=True)
    dataset.add_argument("--validation-fraction", type=float, default=0.25)
    dataset.add_argument("--task-type", choices=["detect", "segment"], default="detect")

    motion = commands.add_parser("motion-rank", help="按局部画面变化生成主动学习候选")
    motion.add_argument("--image-dir", type=Path, required=True)
    motion.add_argument("--output", type=Path, required=True)
    motion.add_argument("--top-per-video", type=int, default=30)
    motion.add_argument("--pixel-threshold", type=int, default=24)
    motion.add_argument("--analysis-width", type=int, default=320)

    ensemble = commands.add_parser("ensemble", help="合并多个教师模型的一致猫框")
    ensemble.add_argument("--detections", type=Path, nargs="+", required=True)
    ensemble.add_argument("--output", type=Path, required=True)
    ensemble.add_argument("--min-confidence", type=float, default=0.15)
    ensemble.add_argument("--iou-threshold", type=float, default=0.5)
    ensemble.add_argument("--min-votes", type=int, default=2)

    bootstrap = commands.add_parser("bootstrap-labels", help="创建仅供离线冒烟训练的保守伪标注")
    bootstrap.add_argument("--image-dir", type=Path, required=True)
    bootstrap.add_argument("--detections", type=Path, required=True)
    bootstrap.add_argument("--output", type=Path, required=True)
    bootstrap.add_argument("--positive-video", action="append", required=True)
    bootstrap.add_argument("--negative-video", action="append", required=True)
    bootstrap.add_argument("--negatives-per-video", type=int, default=8)

    prepare_cvat = commands.add_parser("prepare-cvat", help="生成本地CVAT补框标注包")
    prepare_cvat.add_argument("--image-dir", type=Path, required=True)
    prepare_cvat.add_argument("--classes", type=Path, required=True)
    prepare_cvat.add_argument("--output-dir", type=Path, required=True)

    import_cvat = commands.add_parser("import-cvat", help="严格导入CVAT人工框")
    import_cvat.add_argument("--cvat-export", type=Path, required=True)
    import_cvat.add_argument("--manifest", type=Path, required=True)
    import_cvat.add_argument("--classes", type=Path, required=True)
    import_cvat.add_argument("--output", type=Path, required=True)

    train_cvat = commands.add_parser(
        "train-cvat", help="从CVAT人工框自动构建数据集、训练、质检并导出"
    )
    train_cvat.add_argument("--image-dir", type=Path, required=True)
    train_cvat.add_argument("--cvat-export", type=Path, required=True)
    train_cvat.add_argument("--manifest", type=Path, required=True)
    train_cvat.add_argument("--classes", type=Path, required=True)
    train_cvat.add_argument("--work-dir", type=Path, required=True)
    train_cvat.add_argument("--model", default="yolo26n.pt")
    train_cvat.add_argument("--segmentation-model", default="yolo26n-seg.pt")
    train_cvat.add_argument("--epochs", type=int, default=100)
    train_cvat.add_argument("--imgsz", type=int, default=640)
    train_cvat.add_argument("--batch", type=int, default=-1)
    train_cvat.add_argument("--device", default="0")
    train_cvat.add_argument("--workers", type=int, default=4)
    train_cvat.add_argument("--validation-fraction", type=float, default=0.25)
    train_cvat.add_argument("--min-map50", type=float, default=0.5)
    train_cvat.add_argument("--min-recall", type=float, default=0.5)
    train_cvat.add_argument("--export-format", choices=["onnx", "openvino"], default="openvino")
    train_cvat.add_argument("--quantize", type=int, choices=[8, 16, 32], default=32)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "check-env":
            result = check_training_environment()
            _print(result)
            return 0 if result["ready_for_gpu_training"] else 3
        if arguments.command == "sample":
            videos = discover_videos(arguments.input_dir, [".mp4", ".mkv", ".mov"])
            results = [
                sample_video(
                    SamplingPlan(
                        input_path=video,
                        output_root=arguments.output_dir,
                        interval_seconds=arguments.interval,
                        max_width=arguments.max_width,
                        jpeg_quality=arguments.jpeg_quality,
                    )
                )
                for video in videos
            ]
            _print(
                {
                    "video_count": len(results),
                    "frame_count": sum(row["frame_count"] for row in results),
                    "results": results,
                }
            )
        elif arguments.command == "detect":
            _print(
                detect_cats(
                    image_root=arguments.image_dir,
                    output_file=arguments.output,
                    model_name=arguments.model,
                    confidence=arguments.confidence,
                    device=arguments.device,
                    batch=arguments.batch,
                )
            )
        elif arguments.command == "train":
            _print(
                train_cat_detector(
                    dataset_yaml=arguments.data,
                    model_name=arguments.model,
                    output_root=arguments.output_dir,
                    run_name=arguments.name,
                    epochs=arguments.epochs,
                    image_size=arguments.imgsz,
                    batch=arguments.batch,
                    device=arguments.device,
                    workers=arguments.workers,
                    allow_pseudo_labels=arguments.allow_pseudo_labels,
                    min_map50=arguments.min_map50,
                    min_recall=arguments.min_recall,
                )
            )
        elif arguments.command == "export":
            _print(
                export_cat_detector(
                    model_path=arguments.model,
                    export_format=arguments.format,
                    image_size=arguments.imgsz,
                    device=arguments.device,
                    quantize=arguments.quantize,
                    calibration_data=arguments.data,
                )
            )
        elif arguments.command == "contact-sheet":
            _print(
                create_contact_sheets(
                    image_root=arguments.image_dir,
                    output_root=arguments.output_dir,
                    columns=arguments.columns,
                    thumbnail_width=arguments.thumbnail_width,
                )
            )
        elif arguments.command == "render-review":
            _print(
                render_detection_review(
                    image_root=arguments.image_dir,
                    detections_file=arguments.detections,
                    output_root=arguments.output_dir,
                )
            )
        elif arguments.command == "annotate":
            serve_annotation_ui(
                image_root=arguments.image_dir,
                detections_file=arguments.detections,
                output_file=arguments.output,
                min_confidence=arguments.min_confidence,
                host=arguments.host,
                port=arguments.port,
            )
        elif arguments.command == "build-dataset":
            _print(
                export_yolo_dataset(
                    image_root=arguments.image_dir,
                    annotations_file=arguments.annotations,
                    output_root=arguments.output_dir,
                    validation_fraction=arguments.validation_fraction,
                    task_type=arguments.task_type,
                )
            )
        elif arguments.command == "motion-rank":
            _print(
                rank_motion_frames(
                    image_root=arguments.image_dir,
                    output_file=arguments.output,
                    top_per_video=arguments.top_per_video,
                    pixel_threshold=arguments.pixel_threshold,
                    analysis_width=arguments.analysis_width,
                )
            )
        elif arguments.command == "ensemble":
            _print(
                ensemble_cat_detections(
                    detection_files=arguments.detections,
                    output_file=arguments.output,
                    min_confidence=arguments.min_confidence,
                    iou_threshold=arguments.iou_threshold,
                    min_votes=arguments.min_votes,
                )
            )
        elif arguments.command == "bootstrap-labels":
            _print(
                create_bootstrap_review_document(
                    image_root=arguments.image_dir,
                    detections_file=arguments.detections,
                    output_file=arguments.output,
                    positive_videos=arguments.positive_video,
                    negative_videos=arguments.negative_video,
                    negatives_per_video=arguments.negatives_per_video,
                )
            )
        elif arguments.command == "prepare-cvat":
            _print(
                prepare_cvat_package(
                    image_root=arguments.image_dir,
                    class_registry=arguments.classes,
                    output_root=arguments.output_dir,
                )
            )
        elif arguments.command == "import-cvat":
            _print(
                import_cvat_annotations(
                    cvat_export=arguments.cvat_export,
                    labeling_manifest=arguments.manifest,
                    class_registry=arguments.classes,
                    output_file=arguments.output,
                )
            )
        elif arguments.command == "train-cvat":
            _print(
                run_cvat_training_workflow(
                    image_root=arguments.image_dir,
                    cvat_export=arguments.cvat_export,
                    labeling_manifest=arguments.manifest,
                    class_registry=arguments.classes,
                    work_root=arguments.work_dir,
                    model_name=arguments.model,
                    segmentation_model_name=arguments.segmentation_model,
                    epochs=arguments.epochs,
                    image_size=arguments.imgsz,
                    batch=arguments.batch,
                    device=arguments.device,
                    workers=arguments.workers,
                    validation_fraction=arguments.validation_fraction,
                    min_map50=arguments.min_map50,
                    min_recall=arguments.min_recall,
                    export_format=arguments.export_format,
                    quantize=arguments.quantize,
                )
            )
        return 0
    except (TrainingDataError, OSError) as error:
        _print({"status": "error", "error": str(error)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

