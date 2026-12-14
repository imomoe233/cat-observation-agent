"""本机统一训练入口：猫与家具检测、分割和猫咪身份分类。"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
from tempfile import TemporaryDirectory

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cat_observer.annotations import replace_dataset, sample_filename_token
from cat_observer.cvat_workflow import (
    DATASETS_ROOT, combine_review_documents, import_cvat_annotations, run_cvat_training_workflow,
    dataset_workspace,
)

IDENTITY_SLUGS = {}


def load_groups(sources):
    groups = defaultdict(list)
    for path in sources:
        data = json.loads(path.read_text(encoding="utf-8"))
        image_root = Path(data["image_root"])
        for row in data["items"]:
            if row.get("status") != "reviewed":
                continue
            group = str(row["video_id"])
            for index, box in enumerate(row["boxes"]):
                identity = box.get("identity")
                if box.get("class_name") == "cat" and identity in IDENTITY_SLUGS:
                    image = image_root / row["image"]
                    groups[group].append((image, index, identity, box["xyxy"], row["sample_source"]))
    return groups


def validation_groups(groups, fraction):
    """按录像或时间段留出验证组，并保留各身份类别在两侧的样本。"""
    overall = Counter(row[2] for rows in groups.values() for row in rows)
    by_group = {key: Counter(row[2] for row in rows) for key, rows in groups.items()}
    for identity in IDENTITY_SLUGS:
        if sum(identity in counts for counts in by_group.values()) < 2:
            raise ValueError(f"{identity} needs labels in at least two independent groups")
    rng = random.Random(42)
    best = None
    keys = sorted(groups)
    for _ in range(10000):
        candidate = set(rng.sample(keys, k=rng.randint(1, len(keys) - 1)))
        held = sum((by_group[key] for key in candidate), Counter())
        if any(not 0 < held[identity] < overall[identity] for identity in IDENTITY_SLUGS):
            continue
        score = sum((held[identity] / overall[identity] - fraction) ** 2 for identity in IDENTITY_SLUGS)
        score += (held.total() / overall.total() - fraction) ** 2
        rank = (score, tuple(sorted(candidate)))
        if best is None or rank < best:
            best = rank
    if best is None:
        raise ValueError("Could not separate all identities into train and validation")
    return set(best[1])


def add_confirmed_crops(root, references, holdout, records, counts):
    """Add pre-cropped, human-confirmed identity images to training only."""
    summary = dict.fromkeys(("added", "duplicate", "validation_group"), 0)
    existing = {
        hashlib.sha256((root / row["crop"]).read_bytes()).hexdigest(): row["identity"]
        for row in records
    } if references else {}
    for reference in references:
        for row in json.loads(reference.read_text(encoding="utf-8"))["items"]:
            identity, group = row["identity"], row["video_id"]
            source = (reference.parent / row["image"]).resolve()
            if not group or identity not in IDENTITY_SLUGS or not source.is_relative_to(reference.parent):
                raise ValueError(f"人工样本标签、录像组或图片路径无效：{row}")
            if group in holdout:
                summary["validation_group"] += 1
                continue
            with Image.open(source) as image:
                if image.format != "JPEG" or min(image.size) < 10:
                    raise ValueError(f"人工样本须是有效 JPG，图片两边至少 10 像素：{source}")
                image.verify()
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest in existing:
                if existing[digest] != identity:
                    raise ValueError(f"同一张身份小图存在不同猫名：{source}")
                summary["duplicate"] += 1
                continue
            source_name = sample_filename_token(str(row.get("sample_source") or group))
            target = root / "train" / IDENTITY_SLUGS[identity] / f"identity__manual__{source_name}__{digest[:16]}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            existing[digest] = identity
            counts["train"][identity] += 1
            summary["added"] += 1
            origin = {field: row[field] for field in ("camera", "captured_at", "number",
                                                       "id_confidence", "det_confidence") if field in row}
            records.append({**origin, "group": group, "split": "train", "identity": identity,
                            "original": str(source), "crop": target.relative_to(root).as_posix(),
                            "source": "human_confirmed_crop", "sample_source": source_name})
    return summary


def build_dataset(groups, holdout, root, confirmed_crops=()):
    counts = {"train": Counter(), "val": Counter()}
    records = []
    for group, rows in sorted(groups.items()):
        split = "val" if group in holdout else "train"
        for image, index, identity, xyxy, sample_source in rows:
            slug = IDENTITY_SLUGS[identity]
            x1, y1, x2, y2 = map(float, xyxy)
            dx, dy = (x2 - x1) * .12, (y2 - y1) * .12
            target = root / split / slug / f"identity__{image.stem}__cat-{index + 1:02}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(image) as source:
                crop = source.convert("RGB").crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                                                   min(source.width, int(x2 + dx)), min(source.height, int(y2 + dy))))
                if min(crop.size) < 10:
                    continue
                crop.save(target, quality=95)
            counts[split][identity] += 1
            records.append({"group": group, "split": split, "identity": identity,
                            "original": str(image), "crop": target.relative_to(root).as_posix(),
                            "sample_source": sample_source})
    confirmed_summary = add_confirmed_crops(root, confirmed_crops, holdout, records, counts)
    assert all(set(split) == set(IDENTITY_SLUGS) for split in counts.values())
    assert not {row["original"] for row in records if row["split"] == "train"} & {
        row["original"] for row in records if row["split"] == "val"}
    (root / "identity-manifest.json").write_text(json.dumps({
        "counts": counts, "validation_groups": sorted(holdout), "records": records,
        "confirmed_crops": confirmed_summary,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return counts


def train_identity(sources, run, dataset, args):
    """复用规范化猫框，输出裁剪数据、分类权重和验证指标。"""
    groups = load_groups(sources)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".identity-", dir=dataset.parent) as temporary:
        staged = Path(temporary)
        counts = build_dataset(
            groups, validation_groups(groups, args.validation_fraction), staged,
            [path.resolve() for path in args.identity_samples],
        )
        replace_dataset(staged, dataset)
    print(json.dumps(counts, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return
    from ultralytics import YOLO
    model = YOLO(str(args.identity_weights))
    result = model.train(data=str(dataset), project=str(run), name="classifier", epochs=args.epochs,
                         imgsz=224, batch=args.identity_batch, device=args.device, workers=args.workers, seed=42, cls_pw=args.identity_class_weight)
    weights = run / "classifier/weights/best.pt"
    classifier = YOLO(str(weights))
    summary = {"best_model": str(weights), "dataset": str(dataset), "classes": classifier.names,
               "metrics": result.results_dict, "counts": counts}
    if args.export_identity:
        summary["openvino"] = str(classifier.export(format="openvino", imgsz=224, quantize=32, device="cpu"))
    (run / "identity-result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("objects", "detect", "segment", "identity", "all"), required=True,
                        help="objects 用同一份完整数据训练检测和分割；identity 训练猫身份；all 执行两类任务")
    parser.add_argument("--bundle", type=Path, help="CVAT 训练包目录，包含 ZIP、图片和清单")
    parser.add_argument("--classes", type=Path, default=PROJECT / "config/detection-classes.example.json",
                        help="与本轮 CVAT 标签匹配的注册表")
    parser.add_argument("--annotations", type=Path, action="append", default=[],
                        help="额外规范化 annotations.json，猫与家具和身份均可使用，可重复添加")
    source_mode = parser.add_mutually_exclusive_group()
    source_mode.add_argument("--catalog", type=Path,
                             help="累计样本目录，默认 config/training-sources.json")
    source_mode.add_argument("--only-specified", action="store_true",
                             help="独立实验，只读本次指定的 --bundle 和 --annotations")
    parser.add_argument("--identity-samples", type=Path, action="append", default=[],
                        help="人工确认小图的 JSON 清单，可重复添加，仅用于身份训练")
    parser.add_argument("--output", type=Path, help="新的输出目录，默认 training-jobs 下按时间命名")
    parser.add_argument("--epochs", type=int, default=30, help="每个启用模型的训练轮数，默认 30")
    parser.add_argument("--imgsz", type=int, default=640, help="检测/分割输入尺寸，默认 640")
    parser.add_argument("--batch", type=int, default=8, help="检测/分割每批图片数，默认 8")
    parser.add_argument("--identity-class-weight", type=float, default=1.0,
                        help="身份类频率倒数的权重指数，0 关闭，1 完全平衡")
    parser.add_argument("--identity-batch", type=int, default=32, help="身份分类每批裁剪数，默认 32")
    parser.add_argument("--device", default="0", help="YOLO 训练设备，默认使用 GPU 0")
    parser.add_argument("--workers", type=int, default=4, help="数据加载进程数")
    parser.add_argument("--validation-fraction", type=float, default=.25, help="目标验证比例，按组划分")
    parser.add_argument("--min-map50", type=float, default=.5, help="检测/分割 OpenVINO 导出 mAP50 门槛")
    parser.add_argument("--min-recall", type=float, default=.5, help="检测/分割 OpenVINO 导出 Recall 门槛")
    parser.add_argument("--detect-weights", type=Path, default=Path("yolo11n.pt"), help="检测的起始权重")
    parser.add_argument("--segment-weights", type=Path, default=Path("yolo11n-seg.pt"), help="分割的起始权重")
    parser.add_argument("--identity-weights", type=Path, default=Path("yolo11n-cls.pt"), help="身份分类的起始权重")
    parser.add_argument("--prepare-only", action="store_true", help="仅生成并检查数据集，不调用 GPU")
    parser.add_argument("--export-identity", action="store_true", help="身份训练后额外导出 OpenVINO FP32")
    args = parser.parse_args()
    if args.task in ("all", "identity"):
        registry = json.loads(args.classes.read_text(encoding="utf-8"))
        cat = next(entry for entry in registry["classes"] if entry["name"] == "cat")
        values = next(attr["values"] for attr in cat["attributes"] if attr["name"] == "cat_id")
        for name in values:
            if name in ("unknown", "uncertain"):
                continue
            if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name) or name in IDENTITY_SLUGS:
                parser.error("cat_id 须使用唯一的小写英文标识")
            IDENTITY_SLUGS[name] = name
        if len(IDENTITY_SLUGS) < 2:
            parser.error("身份分类至少需要两个类别")
    catalog = args.catalog
    if args.identity_samples and args.task not in ("identity", "all"):
        parser.error("--identity-samples 仅用于 identity 或 all")
    if not 0 <= args.identity_class_weight <= 1:
        parser.error("--identity-class-weight 须在 0 到 1 之间")
    if not 0.1 <= args.validation_fraction <= .5 or args.epochs < 1:
        parser.error("验证比例需在 0.1–0.5 且轮数需为正数")
    run = (args.output or PROJECT / "training-jobs" / datetime.now().strftime(f"{args.task}-%Y%m%d-%H%M%S")).resolve()
    if run.exists():
        raise FileExistsError(run)
    print(f"输出目录：{run}", flush=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(run.parent / "ultralytics-config"))
    bundle = args.bundle.resolve() if args.bundle else None
    common = {
        "cvat_export": bundle / "cvat-export.zip" if bundle else None,
        "labeling_manifest": bundle / "labeling-manifest.json" if bundle else None,
        "class_registry": args.classes.resolve(),
    }
    docs = []
    if catalog:
        catalog = catalog.resolve()
        sources = json.loads(catalog.read_text(encoding="utf-8"))
        docs.extend((catalog.parent / path).resolve() for path in sources["annotations"])
        if args.task in ("identity", "all"):
            args.identity_samples = [
                (catalog.parent / path).resolve() for path in sources.get("identity_samples", [])
            ] + args.identity_samples
    docs.extend(path.resolve() for path in args.annotations)
    docs = list(dict.fromkeys(docs))
    if not (docs or bundle):
        parser.error("样本目录没有标注来源")
    datasets_root = run / "datasets" if args.only_specified else DATASETS_ROOT
    with dataset_workspace(DATASETS_ROOT):
        train_tasks(args, run, bundle, common, docs, datasets_root)


def train_tasks(args, run, bundle, common, docs, datasets_root):
    if args.task != "identity":
        tasks = ("detect", "segment") if args.task in ("objects", "all") else (args.task,)
        result = run_cvat_training_workflow(
            **common, image_root=bundle, work_root=run, tasks=tasks, prepare_only=args.prepare_only,
            require_complete_classes=args.task in ("objects", "all"),
            model_name=str(args.detect_weights), segmentation_model_name=str(args.segment_weights),
            epochs=args.epochs, image_size=args.imgsz, batch=args.batch, device=args.device, workers=args.workers,
            validation_fraction=args.validation_fraction, min_map50=args.min_map50, min_recall=args.min_recall,
            export_format="openvino", quantize=32, annotation_sources=tuple(docs), datasets_root=datasets_root,
        )
        print(f"检测/分割流水线：{result['status']}", flush=True)
    else:
        if bundle:
            annotation_file = run / "new-cvat-annotations.json"
            import_cvat_annotations(**common, output_file=annotation_file)
            docs.append(annotation_file)
        combine_review_documents(docs, args.classes.resolve(), run / "annotations.json")
    if args.task in ("all", "identity"):
        train_identity([run / "annotations.json"], run / "identity", datasets_root / "identity", args)


if __name__ == "__main__":
    main()
