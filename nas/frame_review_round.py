"""Batch Frame Supplement images into CVAT and publish completed annotations."""

from argparse import ArgumentParser, Namespace
from datetime import date, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from cvat_round import CVAT, create, export


def stage_batch(review, rounds, batch, hard_date=None, *, queue="frames"):
    if not re.fullmatch(r"wechat-frames-[a-zA-Z0-9_-]+", batch):
        raise ValueError("批次名须以 wechat-frames- 开头，仅用英文、数字、短横线或下划线")
    output = rounds / batch
    manifest = output / "labeling-manifest.json"
    if manifest.is_file():
        return manifest
    if hard_date:
        queue = "hard"
    used = set()
    for older in rounds.glob("wechat-frames-*/labeling-manifest.json"):
        used.update(row["export_name"] for row in json.loads(older.read_text(encoding="utf-8"))["items"])
    rows = []
    with TemporaryDirectory(prefix=".wechat-frames-", dir=rounds) as temporary:
        stage = Path(temporary) / "batch"
        images = stage / "images"
        images.mkdir(parents=True)
        source_dir = review / "images"
        if hard_date:
            manifests = (source_dir / f"hard-{hard_date:%Y%m%d}").glob("*.json")
        elif queue == "hard":
            manifests = source_dir.glob("hard-*/*.json")
        else:
            manifests = (*source_dir.glob("wechat-frame-F*.json"), *source_dir.glob("random-*/*.json"))
        for path in sorted(manifests):
            name = path.with_suffix(".jpg").name
            if name in used:
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row.get("source") == "trajectory_hard") != (queue == "hard"):
                raise ValueError("样本类型与队列不一致")
            source = path.with_suffix(".jpg")
            if row["image"] != name or sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"原图校验失败：{name}")
            shutil.copyfile(source, images / name)
            rows.append({**row, "export_name": name, "source_image": f"images/{name}"})
        if not rows:
            raise ValueError("没有尚未分批的整图")
        (stage / manifest.name).write_text(json.dumps({
            "schema_version": 1, "image_root": str(output.resolve()),
            "image_count": len(rows), "items": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(output)
    return manifest


def predict_batch(manifest, config):
    """Reuse an already inferred batch when recovering the CVAT import."""
    result = manifest.with_name("prelabels.json")
    rows = json.loads(manifest.read_text(encoding="utf-8"))["items"]
    names = {row["export_name"] for row in rows}
    if result.is_file():
        cached = json.loads(result.read_text(encoding="utf-8"))
        if cached.get("identity_prelabels") and set(cached["frames"]) == names:
            return cached
    with TemporaryFile() as images:
        with tarfile.open(fileobj=images, mode="w") as archive:
            for row in rows:
                archive.add(manifest.parent / row["source_image"], arcname=row["export_name"])
        images.seek(0)
        command = [sys.executable, str(Path(__file__).with_name("prelabel_frames.py")), "--config", str(config)]
        run = subprocess.run(
            command,
            stdin=images, stdout=subprocess.PIPE, check=True,
        )
    predictions = json.loads(run.stdout)
    if set(predictions["frames"]) != names:
        raise ValueError("推理结果与批次原图清单不一致")
    stage = result.with_suffix(".tmp")
    stage.write_bytes(run.stdout)
    stage.replace(result)
    return predictions


def import_prelabels(api, task, classes, predictions):
    """Append CVAT shapes to an empty Task using its authoritative frame order."""
    scope = f"/api/tasks/{task}"
    meta = api.request(scope + "/data/meta")
    frames = {Path(frame["name"]).name: number for number, frame in
              enumerate(meta["frames"], meta["start_frame"])}
    if (meta.get("frame_filter") or meta["deleted_frames"]
            or len(frames) != len(meta["frames"]) or set(frames) != set(predictions)):
        raise ValueError("CVAT 帧与预标注不匹配，未写入标注")
    registry = json.loads(classes.read_text(encoding="utf-8"))["classes"]
    names = {entry["name"]: entry.get("cvat_name", entry["name"]) for entry in registry}
    labels = api.request(f"/api/labels?task_id={task}&page_size=100")
    if labels.get("next"):
        raise ValueError("CVAT 标签超过本批次支持的数量")
    cvat_labels = {label["name"]: label for label in labels["results"]}
    cat_attributes = cvat_labels[names["cat"]]["attributes"]
    cat_spec = next((attribute for attribute in cat_attributes if attribute["name"] == "cat_id"), None)
    if cat_spec is None or "uncertain" not in cat_spec["values"]:
        raise ValueError("CVAT 的 cat 标签缺少有效的 cat_id 属性")
    shapes = [
        {
            "type": "rectangle" if item["class_name"] == "cat" else "polygon",
            "frame": frames[name],
            "label_id": cvat_labels[names[item["class_name"]]]["id"],
            "points": item["xyxy"] if item["class_name"] == "cat"
            else [value for point in item["polygon"] for value in point],
            "source": "auto",
            "attributes": [{
                "spec_id": cat_spec["id"],
                "value": item["cat_id"] if item["cat_id"] in cat_spec["values"] else "uncertain",
            }] if item["class_name"] == "cat" else [],
        }
        for name, items in predictions.items() for item in items
    ]
    url = scope + "/annotations/"
    current = api.request(url)
    if any(current[key] for key in ("shapes", "tracks", "tags")):
        raise ValueError(f"Task {task} 已有标注，停止写入。请直接在 CVAT 检查标注")
    if shapes:
        response = api.request(url + "?action=create", {"shapes": shapes}, method="PATCH")
        if len(response["shapes"]) != len(shapes):
            raise RuntimeError(f"Task {task} 导入数量与推理结果不一致，请在 CVAT 核对")
    return len(shapes)


def task_name(manifest):
    batch = manifest.parent.name
    # 保留历史批次的名称，以便按原任务号发布。
    return f"{'离散点' if batch.startswith('wechat-frames-hard-') else '微信整图'} {batch}"


def create_prelabelled_task(api, manifest, classes, predictions):
    name = task_name(manifest)
    receipt = manifest.with_name("prelabels-imported.json")
    existing = api.request("/api/tasks?" + urlencode({"search": name, "page_size": 100}))
    matches = [task["id"] for task in existing["results"] if task["name"] == name]
    if len(matches) > 1:
        raise ValueError(f"同批次存在多个 Task：{matches}")
    if matches and receipt.is_file() and json.loads(receipt.read_text(encoding="utf-8"))["task_id"] == matches[0]:
        print(f"{api.base}/tasks/{matches[0]}/jobs · 预标注已导入")
        return
    task = matches[0] if matches else create(api, Namespace(manifest=manifest, classes=classes, name=name))
    count = import_prelabels(api, task, classes, predictions["frames"])
    receipt.write_text(json.dumps({"task_id": task, "shapes": count,
                                   "model_version": predictions["model_version"],
                                   "identity_version": predictions.get("identity_version")}), encoding="utf-8")
    print(f"{api.base}/tasks/{task}/jobs · {count} 个预标注（猫矩形框、家具多边形） · {predictions['model_version']}")


def publish(api, task, manifest, review):
    jobs = api.request(f"/api/jobs?task_id={task}&page_size=100")
    if jobs.get("next") or not jobs["results"] or any(job["state"] != "completed" for job in jobs["results"]):
        raise ValueError("请先将该批次的每个 CVAT Job 标为 Completed")
    info = api.request(f"/api/tasks/{task}")
    if info["name"] != task_name(manifest):
        raise ValueError("Task 名称与批次不匹配")
    output = review / "reviewed" / f"{manifest.parent.name}-t{task}"
    export(api, Namespace(
        task=task, job=None, command="export", output=output, manifest=manifest,
        keep_empty=1, group_frames=20, apply=False,
    ))


def pending_batch(review, rounds, queue, hard_date=None):
    if hard_date:
        return stage_batch(review, rounds, f"wechat-frames-hard-{hard_date:%Y%m%d}", hard_date)
    prefix = "wechat-frames-hard-chat-" if queue == "hard" else "wechat-frames-chat-"
    for manifest in sorted(rounds.glob(f"{prefix}*/labeling-manifest.json")):
        if not manifest.with_name("prelabels-imported.json").is_file():
            rows = json.loads(manifest.read_text(encoding="utf-8"))["items"]
            if any((row.get("source") == "trajectory_hard") != (queue == "hard") for row in rows):
                raise ValueError(f"历史批次包含不同类型的样本，请单独核对 {manifest.parent.name}")
            return manifest
    batch = f"{prefix}{datetime.now(ZoneInfo(os.getenv('CAT_OBSERVER_TIMEZONE', 'UTC'))):%Y%m%d-%H%M%S-%f}"
    return stage_batch(review, rounds, batch, queue=queue)


def create_pending(review, rounds, classes, args):
    import fcntl

    token = args.token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError("CVAT 自动建任务凭据尚未配置")
    api = CVAT(args.url, args.user, token=token)
    review.mkdir(parents=True, exist_ok=True)
    rounds.mkdir(parents=True, exist_ok=True)
    with (review / ".create-cvat.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queues = ("frames", "hard") if args.queue == "both" else (args.queue,)
        failed = False
        for queue in queues:
            label = "普通帧补充" if queue == "frames" else "离散点"
            try:
                manifest = pending_batch(review, rounds, queue, args.hard_date)
                count = json.loads(manifest.read_text(encoding="utf-8"))["image_count"]
                print(f"{label} · {count} 张 · {manifest.parent.name}", flush=True)
                create_prelabelled_task(api, manifest, classes, predict_batch(manifest, args.config))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError) as error:
                if str(error) == "没有尚未分批的整图":
                    print(f"{label} · 暂无待分批样本")
                else:
                    failed = True
                    print(f"{label} · 处理失败 · {error}", flush=True)
        if failed:
            raise SystemExit(1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("create", "create-pending", "publish"))
    parser.add_argument("--batch", help="手动创建或发布时的 CVAT 批次名")
    parser.add_argument("--task", type=int, help="publish 时指定 CVAT Task ID")
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--user", default="admin")
    parser.add_argument("--review", type=Path, default=project / "private/frame-review")
    parser.add_argument("--rounds", type=Path, default=project / "private/CVAT/share/rounds")
    parser.add_argument("--classes", type=Path, default=project / "config/detection-classes.json")
    parser.add_argument("--config", type=Path, default=project / "config/realtime.json")
    parser.add_argument("--token-file", type=Path, help="供 create-pending 读取的 CVAT 登录令牌文件")
    parser.add_argument("--queue", choices=("frames", "hard", "both"), help="普通帧、离散点或分别创建两类任务")
    parser.add_argument("--hard-date", type=date.fromisoformat, help="仅处理指定日期的离散点")
    args = parser.parse_args()
    if (args.queue or args.hard_date) and args.operation != "create-pending":
        parser.error("队列参数仅用于 create-pending")
    if args.hard_date and args.queue not in (None, "hard"):
        parser.error("--hard-date 仅适用于离散点")
    args.queue = args.queue or ("hard" if args.hard_date else "frames")
    review, rounds, classes = args.review, args.rounds, args.classes
    if args.operation in {"create", "create-pending"}:
        review.mkdir(parents=True, exist_ok=True)
        rounds.mkdir(parents=True, exist_ok=True)
    if args.operation == "create-pending":
        if args.batch or args.task:
            parser.error("create-pending 自动选择批次")
        if not args.token_file:
            parser.error("create-pending 需要 --token-file")
        create_pending(review, rounds, classes, args)
    elif not args.batch:
        parser.error("手动创建或发布需要 --batch")
    elif args.operation == "create":
        manifest = stage_batch(review, rounds, args.batch)
        api = CVAT(args.url, args.user)
        create_prelabelled_task(api, manifest, classes, predict_batch(manifest, args.config))
    else:
        if not args.task or not re.fullmatch(r"wechat-frames-[a-zA-Z0-9_-]+", args.batch):
            parser.error("publish 需要合法批次名与 --task")
        manifest = rounds / args.batch / "labeling-manifest.json"
        if not manifest.is_file():
            parser.error("找不到此批次的原图清单")
        publish(CVAT(args.url, args.user), args.task, manifest, review)


if __name__ == "__main__":
    main()
