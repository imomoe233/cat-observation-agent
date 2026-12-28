"""Prepare grouped cat and furniture datasets and compare two ways of predicting cat identity."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
from PIL import Image
import yaml

from train_models import IDENTITY_SLUGS, PROJECT, build_dataset
from cat_observer.cvat_workflow import combine_review_documents, import_cvat_annotations


DETECTOR_BASE = PROJECT / "yolo26n.pt"
SEGMENTER_BASE = PROJECT.parent / "yolo26n-seg.pt"
CLASSIFIER_BASE = PROJECT.parent / "yolo26n-cls.pt"
TASKS = {
    "cat-detect": ("detect", 640, 8, 0.0),
    "cat-name-detect": ("detect", 640, 8, 0.5),
    "cat-identity": ("classify", 224, 16, 1.0),
    "furniture-segment": ("segment", 640, 2, 0.5),
}


def identity(box):
    return IDENTITY_SLUGS.get(box.get("identity"))


def direct_frame(boxes):
    return all(identity(box) is not None for box in boxes if box["class_name"] == "cat")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def emphasize_hard_points(root, dataset):
    """按已复核的来源识别中心帧，仅在训练侧增加一次曝光，最多增加原训练量的 10%。"""
    identity_task = root.name == "cat-identity"
    if identity_task:
        manifest = root / "identity-manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        records = {root / row["crop"]: row for row in data["records"] if row["split"] == "train"}
        training = sorted(records)
    else:
        training = sorted((root / "images/train").glob("*"))
    hard = [p for p in training if re.search(r"__hard-\d{8}-cam_[A-Za-z0-9_-]+-\d+-2-point__", p.name)]
    limit = min(len(hard), len(training) // 10)
    for source in hard[:limit]:
        target = source.with_name("repeat__" + source.name)
        link_or_copy(source, target)
        if identity_task:
            row = records[source]
            data["records"].append({**row, "crop": target.relative_to(root).as_posix(), "repeat": True})
            dataset["labels"]["train"][row["identity"]] += 1
        else:
            label = root / "labels/train" / source.with_suffix(".txt").name
            link_or_copy(label, label.with_name("repeat__" + label.name))
            dataset["images"]["train"] += 1
            dataset["labels"]["train"]["cat"] += len(label.read_text(encoding="utf-8").splitlines())
    dataset["hard_points"] = {"train": len(hard), "repeated": limit}
    if identity_task and limit:
        data["counts"] = dataset["labels"]
        save_json(manifest, data)


def validation_groups(items, furniture):
    groups = defaultdict(Counter)
    names = [*IDENTITY_SLUGS.values(), *furniture, "frames"]
    for row in items:
        counts = groups[row["video_id"]]
        counts["frames"] += 1
        for box in row["boxes"]:
            if box["class_name"] != "cat":
                counts[box["class_name"]] += 1
            elif direct_frame(row["boxes"]):
                counts[identity(box)] += 1
    keys = sorted(groups)
    data = np.array([[groups[key][name] for name in names] for key in keys])
    totals = data.sum(axis=0)
    if np.any(np.count_nonzero(data[:, :len(IDENTITY_SLUGS)], axis=0) < 2):
        raise ValueError("Each known cat needs nameable frames in at least two recording groups")
    rng = np.random.default_rng(42)
    masks = rng.random((12000, len(keys))) < 0.25
    held = masks @ data
    valid = np.all(held < totals, axis=1)
    valid &= np.all(held[:, :len(IDENTITY_SLUGS)] > 0, axis=1)
    if not np.any(valid):
        raise ValueError("Could not separate recorded groups while covering all configured identities")
    score = np.sum((held / totals - 0.25) ** 2, axis=1)
    score += np.sum(held[:, len(IDENTITY_SLUGS):-1] == 0, axis=1)
    winner = np.argmin(np.where(valid, score, np.inf))
    return {key for key, member in zip(keys, masks[winner]) if member}


def yolo_line(class_id, box, width, height, polygon):
    if polygon:
        values = [value for x, y in box["points"] for value in (x / width, y / height)]
    else:
        x1, y1, x2, y2 = box["xyxy"]
        values = [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height]
    return str(class_id) + " " + " ".join(f"{value:.8f}" for value in values)


def dataset_detection(root, task, items, image_root, holdout, classes):
    by_class = {name: index for index, name in enumerate(classes)}
    totals = {name: Counter() for name in ("train", "val")}
    images = Counter()
    excluded = 0
    for split in totals:
        for part in ("images", "labels"):
            (root / part / split).mkdir(parents=True)
    for row in items:
        boxes = row["boxes"]
        if task == "cat-name-detect" and not direct_frame(boxes):
            # A name-ambiguous cat cannot become a fabricated identity or an unlabeled negative.
            excluded += 1
            continue
        split = "val" if row["video_id"] in holdout else "train"
        furniture = task == "furniture-segment"
        labels = []
        for box in boxes:
            if (box["class_name"] != "cat") != furniture:
                continue
            name = identity(box) if task == "cat-name-detect" else box["class_name"]
            labels.append(yolo_line(by_class[name], box, row["width"], row["height"], furniture))
            totals[split][name] += 1
        frame = Path(row["image"])
        source = image_root / frame
        output = root / "images" / split / frame.name
        try:
            os.link(source, output)
        except OSError:
            shutil.copy2(source, output)
        (root / "labels" / split / frame.with_suffix(".txt").name).write_text(
            "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8",
        )
        images[split] += 1
    assert images["train"] and images["val"] and set(totals["train"]) == set(classes)
    (root / "data.yaml").write_text(
        yaml.safe_dump({"path": root.as_posix(), "train": "images/train", "val": "images/val",
                        "names": dict(enumerate(classes))}, sort_keys=False), encoding="utf-8",
    )
    return {"images": dict(images), "labels": totals, "ambiguous_frames_excluded": excluded, "classes": classes}


def prepare(run, data_root, args):
    config = json.loads(args.catalog.read_text(encoding="utf-8")) if args.catalog else {}
    sources = [(args.catalog.parent / entry).resolve() for entry in config.get("annotations", [])]
    sources.extend(args.annotations)
    if args.catalog:
        sources.extend(sorted((PROJECT / "labeling-packages/nas-frame-review").rglob("annotations.json")))
    for index, bundle in enumerate(args.bundle, 1):
        extracted = run / f"imported-cvat-{index:02}.json"
        import_cvat_annotations(cvat_export=bundle / "cvat-export.zip",
                                labeling_manifest=bundle / "labeling-manifest.json",
                                class_registry=args.classes, output_file=extracted)
        sources.append(extracted)
    if not sources:
        raise ValueError("Provide a CVAT bundle, normalized annotation file, or cumulative catalog")
    combined = run / "annotations.json"
    combine_review_documents(list(dict.fromkeys(sources)), args.classes, combined)
    doc = json.loads(combined.read_text(encoding="utf-8"))
    items, image_root = doc["items"], Path(doc["image_root"])
    furniture = [entry["name"] for entry in doc["classes"] if entry["name"] != "cat"]
    if not furniture or any(not box.get("points") for row in items for box in row["boxes"] if box["class_name"] != "cat"):
        raise ValueError("Furniture segmentation requires reviewed furniture polygons")
    holdout = validation_groups(items, furniture)
    result = {"images": len(items), "recording_groups": len({v["video_id"] for v in items}),
              "validation_groups": sorted(holdout), "source": str(combined), "datasets": {}}
    for task, classes in (("cat-detect", ["cat"]), ("cat-name-detect", sorted(IDENTITY_SLUGS.values())),
                          ("furniture-segment", furniture)):
        result["datasets"][task] = dataset_detection(data_root / task, task, items, image_root, holdout, classes)
    groups = defaultdict(list)
    for row in items:
        for index, box in enumerate(row["boxes"]):
            if box["class_name"] == "cat" and identity(box):
                groups[row["video_id"]].append((image_root / row["image"], index, box["identity"], box["xyxy"],
                                                row["sample_source"]))
    confirmed = list(args.identity_samples)
    if args.catalog:
        confirmed.extend((args.catalog.parent / entry).resolve() for entry in config.get("identity_samples", []))
        cached = PROJECT / "labeling-packages/nas-identity-feedback/manifest.json"
        if cached.is_file():
            confirmed.append(cached)
    identity_root = data_root / "cat-identity"
    identity_root.mkdir()
    result["datasets"]["cat-identity"] = {
        "labels": build_dataset(groups, holdout, identity_root, list(dict.fromkeys(confirmed))),
    }
    for name in ("cat-detect", "cat-identity"):
        emphasize_hard_points(data_root / name, result["datasets"][name])
    save_json(run / "dataset-summary.json", result)
    print("DATASETS", json.dumps(result["datasets"], ensure_ascii=False), flush=True)


def train(run, data_root, args):
    from ultralytics import YOLO

    info = {}
    for name, (task, size, batch, power) in TASKS.items():
        if task == "segment" and args.segment_batch is not None:
            batch = args.segment_batch
        weights = {"detect": args.detect_weights, "segment": args.segment_weights,
                   "classify": args.identity_weights}[task]
        directory = run / name
        dataset = data_root / name
        data = dataset if task == "classify" else dataset / "data.yaml"
        best = directory / "weights/best.pt"
        last = directory / "weights/last.pt"
        if last.is_file():
            model = YOLO(str(last), task=task)
            checkpoint = model.ckpt
            start_epoch = checkpoint["epoch"] + 1
            planned = checkpoint.get("train_args", {}).get("epochs", args.epochs)
            if checkpoint.get("optimizer") is not None and 0 < start_epoch < planned:
                if planned != args.epochs:
                    raise ValueError(f"{name} was started with {planned} epochs, got {args.epochs}")
                print(f"TRAIN_RESUME {name} next_epoch={start_epoch + 1}", flush=True)
                model.train(resume=True, device=args.device, workers=0)
        elif not best.is_file():
            model = YOLO(str(weights), task=task)
            print(f"TRAIN_START {name}", flush=True)
            model.train(data=str(data), epochs=args.epochs, imgsz=size, batch=batch, device=args.device, workers=0,
                        seed=42, cls_pw=power, project=str(run), name=name, exist_ok=True, plots=False,
                        patience=10, hsv_h=0.01, mixup=0.0, cutmix=0.0)
        if not best.is_file():
            raise RuntimeError(f"{name} did not produce best.pt")
        with (directory / "results.csv").open(encoding="utf-8", newline="") as file:
            metrics = [dict((key.strip(), float(value)) for key, value in row.items()) for row in csv.DictReader(file)]
        score = {"detect": "metrics/mAP50-95(B)", "segment": "metrics/mAP50-95(M)",
                 "classify": "metrics/accuracy_top1"}[task]
        info[name] = {"weights": str(best), "epochs": len(metrics), "best_validation_epoch": max(metrics, key=lambda row: row[score])}
        save_json(run / "training-summary.json", info)
        print(f"TRAIN_DONE {name} {score} {info[name]['best_validation_epoch'][score]}", flush=True)


def crop(image, box):
    width, height = image.size
    x1, y1, x2, y2 = box
    dx, dy = (x2-x1)*0.12, (y2-y1)*0.12
    return image.crop((max(0, int(x1-dx)), max(0, int(y1-dy)), min(width, int(x2+dx)), min(height, int(y2+dy))))


def iou(a, b):
    x = max(0, min(a[2], b[2])-max(a[0], b[0]))
    y = max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - x*y
    return x*y / union if union > 0 else 0


def score_routes(predictions, labels, *, detect_min, identity_min):
    count = Counter()
    per_cat = defaultdict(Counter)
    for predicted, actual in zip(predictions, labels, strict=True):
        pending = set(range(len(actual)))
        count["cats"] += len(actual)
        count["known"] += sum(identity(box) is not None for box in actual)
        for box in actual:
            if identity(box):
                per_cat[identity(box)]["known"] += 1
        for xyxy, geometry_score, slug, name_score in sorted(predicted, key=lambda value: -value[1]):
            if geometry_score < detect_min:
                continue
            count["predicted_cats"] += 1
            named = slug is not None and name_score >= identity_min
            count["predicted_names"] += named
            if named:
                per_cat[slug]["predicted_names"] += 1
            matched = max(pending, key=lambda j: iou(xyxy, actual[j]["xyxy"]), default=None)
            if matched is None or iou(xyxy, actual[matched]["xyxy"]) < 0.5:
                continue
            pending.remove(matched)
            count["matched"] += 1
            truth = identity(actual[matched])
            if truth is None:
                count["ambiguous_matched"] += 1
                count["ambiguous_named"] += named
            elif named:
                count["correct_name"] += slug == truth
                count["wrong_name"] += slug != truth
                per_cat[truth]["correct_name"] += slug == truth
    return {
        "counts": dict(count), "cat_recall": count["matched"] / count["cats"],
        "cat_precision": count["matched"] / max(1, count["predicted_cats"]),
        "known_identity_recall": count["correct_name"] / count["known"],
        "name_precision_on_confirmed_and_false_boxes":
            count["correct_name"] / max(1, count["predicted_names"] - count["ambiguous_named"]),
        "per_cat": {name: dict(values) for name, values in per_cat.items()},
    }


def compare(run, device):
    from ultralytics import YOLO

    index = json.loads((run / "dataset-summary.json").read_text(encoding="utf-8"))
    doc = json.loads(Path(index["source"]).read_text(encoding="utf-8"))
    holdout = set(index["validation_groups"])
    rows = [row for row in doc["items"] if row["video_id"] in holdout]
    paths = [str(Path(doc["image_root"]) / row["image"]) for row in rows]
    ground_truth = [[box for box in row["boxes"] if box["class_name"] == "cat"] for row in rows]
    routes = {}
    for name in ("cat-detect", "cat-name-detect"):
        detector = YOLO(str(run / name / "weights/best.pt"))
        classifier = YOLO(str(run / "cat-identity/weights/best.pt")) if name == "cat-detect" else None
        predictions = []
        # Ultralytics treats a Python list as one batch of in-memory images.
        batches = (paths[start:start + 8] for start in range(0, len(paths), 8))
        outputs = (result for batch in batches
                   for result in detector.predict(batch, imgsz=640, conf=0.05, max_det=16,
                                                  device=device, verbose=False))
        for path, result in zip(paths, outputs, strict=True):
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            if classifier is None:
                predictions.append([(b, s, result.names[int(c)], s)
                                    for b, s, c in zip(boxes, scores, result.boxes.cls.cpu().tolist(), strict=True)])
                continue
            selected = [i for i, s in enumerate(scores) if s >= .42]
            named = {}
            if selected:
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    crops = [crop(rgb, boxes[i]) for i in selected]
                classified = classifier.predict(crops, imgsz=224, device=device, verbose=False)
                named = {i: (r.names[r.probs.top1], float(r.probs.top1conf))
                         for i, r in zip(selected, classified, strict=True)}
            predictions.append([(b, s, *named.get(i, (None, 0.0)))
                                for i, (b, s) in enumerate(zip(boxes, scores, strict=True))])
        cutoffs = (0.50, 0.70, 0.85) if classifier is not None else (0.42, 0.55, 0.70)
        routes[name] = {str(threshold): score_routes(predictions, ground_truth, detect_min=0.42, identity_min=threshold)
                        for threshold in cutoffs}
    result = {"validation_frames": len(paths), "matching_iou": 0.5, "detector_threshold": 0.42, "routes": routes}
    save_json(run / "comparison.json", result)
    print("COMPARISON", json.dumps({name: stats["0.7"] for name, stats in routes.items()}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--segment-batch", type=int, help="Furniture segmentation batch size for new runs (default: 2)")
    parser.add_argument("--classes", type=Path, default=PROJECT / "config/detection-classes.json")
    parser.add_argument("--bundle", type=Path, action="append", default=[])
    parser.add_argument("--annotations", type=Path, action="append", default=[])
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--identity-samples", type=Path, action="append", default=[])
    parser.add_argument("--datasets-root", type=Path, default=PROJECT / "datasets")
    parser.add_argument("--detect-weights", type=Path, default=DETECTOR_BASE if DETECTOR_BASE.is_file() else Path("yolo26n.pt"))
    parser.add_argument("--segment-weights", type=Path, default=SEGMENTER_BASE if SEGMENTER_BASE.is_file() else Path("yolo26n-seg.pt"))
    parser.add_argument("--identity-weights", type=Path, default=CLASSIFIER_BASE if CLASSIFIER_BASE.is_file() else Path("yolo26n-cls.pt"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.segment_batch is not None and args.segment_batch < 1:
        parser.error("--segment-batch must be positive")
    if not IDENTITY_SLUGS:
        registry = json.loads(args.classes.read_text(encoding="utf-8"))
        cat = next(entry for entry in registry["classes"] if entry["name"] == "cat")
        values = next(attr["values"] for attr in cat["attributes"] if attr["name"] == "cat_id")
        names = [value for value in values if value not in {"unknown", "uncertain"}]
        if (len(set(names)) != len(names) or len(names) < 2
                or any(not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name) for name in names)):
            parser.error("cat_id must contain at least two unique lowercase IDs")
        IDENTITY_SLUGS.update((name, name) for name in names)
    default_catalog = PROJECT / "config/training-sources.json"
    if not (args.catalog or args.bundle or args.annotations) and default_catalog.is_file():
        args.catalog = default_catalog
    run = args.output.resolve()
    data_root = args.datasets_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(run / "ultralytics-config"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    if not (run / "dataset-summary.json").is_file():
        if args.evaluate_only:
            parser.error("--evaluate-only requires a prepared run")
        for name in TASKS:
            if (data_root / name).exists():
                raise FileExistsError(f"Back up or move the existing dataset first: {name}")
        prepare(run, data_root, args)
    if not args.prepare_only:
        start = time.monotonic()
        if not args.evaluate_only:
            train(run, data_root, args)
        compare(run, args.device)
        print(f"COMPLETE elapsed_seconds={time.monotonic()-start:.1f}", flush=True)


if __name__ == "__main__":
    main()
