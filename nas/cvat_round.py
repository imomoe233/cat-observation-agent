"""创建按摄像头分 Job 的 CVAT 任务、导出训练包，或批量筛选空白帧。"""

import argparse
from collections import defaultdict
from copy import deepcopy
from getpass import getpass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT = Path(__file__).resolve().parents[1]


class CVAT:
    """同一个会话复用登录、API 请求及后台任务轮询。"""

    def __init__(self, base, username, *, token=None):
        self.base = base
        self.headers = {"Content-Type": "application/json"}
        if token is None:
            token = self.request("/api/auth/login", {
                "username": username, "password": getpass("CVAT 密码："),
            })["key"]
        self.headers["Authorization"] = "Token " + token

    def request(self, path, payload=None, *, binary=False, method=None):
        url = urljoin(self.base, path)
        if (urlsplit(url).scheme, urlsplit(url).netloc) != (urlsplit(self.base).scheme, urlsplit(self.base).netloc):
            raise ValueError("CVAT 返回了非本实例的地址")
        data = json.dumps(payload).encode() if payload is not None else None
        with urlopen(Request(url, data=data, headers=self.headers, method=method), timeout=120) as response:
            return response.read() if binary else json.load(response)

    def wait(self, rq_id):
        deadline = monotonic() + 600
        while monotonic() < deadline:
            result = self.request(f"/api/requests/{rq_id}")
            if result["status"] == "finished":
                return result
            if result["status"] == "failed":
                raise RuntimeError(result.get("message"))
            sleep(2)
        raise TimeoutError(f"CVAT 请求超时：{rq_id}")


def basename(path):
    return PurePosixPath(path).name


def create(api, args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    registry = json.loads(args.classes.read_text(encoding="utf-8"))
    round_name = args.manifest.parent.name
    groups = defaultdict(list)
    for row in manifest["items"]:
        relative = PurePosixPath(row["source_image"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"无效的共享图片路径：{relative}")
        camera = row.get("camera") or row["export_name"].split("__", 1)[0]
        groups[camera].append(f"rounds/{round_name}/{relative.as_posix()}")
    mapping = [sorted(groups[cam]) for cam in sorted(groups)]
    files = [file for group in mapping for file in group]
    if not files or len(files) != len(set(files)):
        raise ValueError("素材为空或包含重复的文件路径")
    labels = []
    for entry in registry["classes"]:
        label_name = entry["name"]
        declared_attributes = entry.get("attributes", []) if label_name.strip().casefold() == "cat" else []
        attributes = []
        for attr in declared_attributes:
            attributes.append({"name": attr.get("cvat_name", attr["name"]),
                               "mutable": attr.get("mutable", False), "input_type": attr["input_type"],
                               "default_value": attr.get("cvat_default_value", attr.get("default_value", "")),
                               "values": attr.get("cvat_values", attr.get("values", []))})
        labels.append({"name": entry.get("cvat_name", label_name), "color": entry.get("color", "#ffcc00"),
                       "attributes": attributes})
    name = args.name or f"猫与家具 {round_name}"
    existing = api.request("/api/tasks?" + urlencode({"search": name, "page_size": 100}))
    if any(task["name"] == name for task in existing["results"]):
        raise ValueError("同名任务已存在")
    task = api.request("/api/tasks", {"name": name, "labels": labels})["id"]
    print(f"已创建 Task {task}，开始导入图片", flush=True)
    rq = api.request(f"/api/tasks/{task}/data/", {"image_quality": 95, "server_files": files,
                                                  "job_file_mapping": mapping, "use_cache": True})
    api.wait(rq["rq_id"])
    jobs = api.request(f"/api/jobs?task_id={task}&page_size=100")["results"]
    frames = api.request(f"/api/tasks/{task}/data/meta")["frames"]
    actual = [[frame["name"] for frame in frames[job["start_frame"]:job["stop_frame"] + 1]]
              for job in sorted(jobs, key=lambda item: item["start_frame"])]
    if actual != mapping:
        raise RuntimeError(f"CVAT 实际 Job 分组与上传清单不同：Task {task}")
    print(f"{api.base}/tasks/{task}/jobs · {len(jobs)} 个 Job，{len(files)} 张")
    return task


def track_frames(tracks):
    for track in tracks:
        yield from (shape["frame"] for shape in track["shapes"])
        yield from track_frames(track.get("elements", []))


def select_frames(nodes, protected_names, fraction):
    """保留所有有标注及关键帧，每台摄像头的空白帧均匀抽留指定比例。"""
    selected = set()
    empty = defaultdict(list)
    for name, node in nodes.items():
        if len(node) or name in protected_names:
            selected.add(name)
        else:
            empty[name.split("__", 1)[0]].append(name)
    for group in empty.values():
        group.sort()
        count = int(len(group) * fraction + 0.5)
        selected.update(group[(2 * i + 1) * len(group) // (2 * count)] for i in range(count))
    return selected


def exported_frame_source(task, job, frame, segments):
    if job is None:
        matches = {segment_job for start, stop, segment_job in segments if start <= frame <= stop}
        if len(matches) == 1:
            job = matches.pop()
    return f"cvat-t{task}" if job is None else f"cvat-t{task}-j{job}"


def export(api, args):
    if args.output.exists():
        raise FileExistsError(args.output)
    scope = f"/api/jobs/{args.job}" if args.job else f"/api/tasks/{args.task}"
    if args.job and api.request(scope)["task_id"] != args.task:
        raise ValueError("Job 不属于指定 Task")
    meta_path = scope + "/data/meta"
    ann_path = scope + "/annotations/"
    baseline = api.request(ann_path) if args.command == "sample-empty" else None
    meta = api.request(meta_path)
    start = meta["start_frame"]
    if meta["stop_frame"] - start + 1 != len(meta["frames"]) or meta.get("frame_filter"):
        raise ValueError("此命令需要连续编号的图片 Job 或 Task")
    deleted = set(meta["deleted_frames"])
    frame_ids = {basename(frame["name"]): number for number, frame in enumerate(meta["frames"], start)}
    active = {name for name, number in frame_ids.items() if number not in deleted}
    request = api.request(scope + "/dataset/export?" + urlencode({
        "format": "CVAT for images 1.1", "save_images": "true", "location": "local",
    }), {})
    data = api.request(api.wait(request["rq_id"])["result_url"], binary=True)
    source_manifest = {}
    if args.manifest:
        source_manifest = {row["export_name"]: row for row in json.loads(
            args.manifest.read_text(encoding="utf-8-sig"))["items"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(data)) as archive, TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "bundle"
        (stage / "images").mkdir(parents=True)
        xml = ET.fromstring(archive.read("annotations.xml"))
        segments = [
            (int(node.findtext("start")), int(node.findtext("stop")), int(node.findtext("id")))
            for node in xml.findall("./meta/task/segments/segment")
        ]
        images = xml.findall("image")
        nodes = {basename(node.attrib["name"]): node for node in images}
        if len(nodes) != len(images) or set(nodes) != active:
            raise ValueError("导出 XML 与当前可用图片不一致")
        protected_ids = ({row["frame"] for key in ("tags", "shapes") for row in baseline[key]}
                         | set(track_frames(baseline["tracks"]))) if baseline is not None else set()
        protected = {name for name, number in frame_ids.items() if number in protected_ids}
        selected = select_frames(nodes, protected, args.keep_empty)
        removed = {frame_ids[name] for name in active - selected}
        if not selected or removed & protected_ids:
            raise ValueError("筛选结果为空或触及已保存的标注")
        entries = {}
        for entry in archive.infolist():
            if entry.filename.startswith("images/") and not entry.is_dir():
                name = basename(entry.filename)
                if name in entries:
                    raise ValueError(f"导出图像重名：{name}")
                entries[name] = entry
        if set(entries) != active:
            raise ValueError("导出图片与可用帧不一致，请重新导出")
        rows = []
        for name, node in nodes.items():
            if name not in selected:
                xml.remove(node)
                continue
            image = archive.read(entries[name])
            sha = sha256(image).hexdigest()
            origin = source_manifest.get(name)
            if args.manifest and (not origin or origin["sha256"] != sha):
                raise ValueError(f"导出原图与来源清单不一致：{name}")
            relative = f"images/{name}"
            (stage / relative).write_bytes(image)
            # 无来源清单时用 3 分钟抽帧的 20 张一组，组策略在清单中可追踪。
            offset_group = frame_ids[name] // args.group_frames
            video_id = origin["video_id"] if origin else f"{name.split('__', 1)[0]}-block-{offset_group}"
            if origin and "offset_seconds" in origin and not "__" in name.split("__frame_")[0]:
                video_id = f"{name.split('__', 1)[0]}-hour-{int(origin['offset_seconds'] // 3600):02}"
            task_frame = frame_ids[name]
            sample_source = exported_frame_source(args.task, args.job, task_frame, segments)
            rows.append({"export_name": name, "source_image": relative, "video_id": video_id,
                         "sample_source": sample_source, "task_frame": task_frame,
                         "width": int(node.attrib["width"]), "height": int(node.attrib["height"]), "sha256": sha})
        size = xml.find("./meta/task/size")
        if size is not None:
            size.text = str(len(rows))
        with ZipFile(stage / "cvat-export.zip", "w", ZIP_DEFLATED) as zipped:
            zipped.writestr("annotations.xml", ET.tostring(xml, encoding="utf-8", xml_declaration=True))
        document = {"schema_version": 1, "task_id": args.task, "job_id": args.job,
                    "image_root": ".", "image_count": len(rows), "items": rows}
        (stage / "labeling-manifest.json").write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.apply:
            backup = {"scope": scope, "previous_deleted_frames": sorted(deleted),
                      "newly_deleted_frames": sorted(removed), "annotations": baseline}
            (stage / "cvat-frame-change-backup.json").write_text(json.dumps(backup, ensure_ascii=False), encoding="utf-8")
        stage.rename(args.output)
    if args.apply and removed:
        if api.request(ann_path) != baseline or set(api.request(meta_path)["deleted_frames"]) != deleted:
            raise RuntimeError("标注或删帧名单已变化，本次未修改 CVAT")
        api.request(meta_path, {"deleted_frames": sorted(deleted | removed)}, method="PATCH")
        after = api.request(ann_path)
        if set(api.request(meta_path)["deleted_frames"]) != deleted | removed or any(
            after[key] != baseline[key] for key in ("shapes", "tags", "tracks")
        ):
            raise RuntimeError(f"CVAT 写后校验失败，恢复信息在 {args.output}")
    print(f"训练包 {args.output}：保留 {len(rows)} 张，跳过 {len(removed)} 张空图")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="CVAT 实例地址")
    parser.add_argument("--user", default="admin", help="CVAT 用户名，密码运行时输入")
    sub = parser.add_subparsers(dest="command", required=True)
    create_cmd = sub.add_parser("create", help="从 NAS Server Share 的清单建任务")
    create_cmd.add_argument("--manifest", type=Path, required=True, help="NAS 标注轮次的 labeling-manifest.json")
    create_cmd.add_argument("--classes", type=Path, default=PROJECT / "config/detection-classes.example.json", help="类别与属性注册表")
    create_cmd.add_argument("--name", help="自定义任务名")
    merge_cmd = sub.add_parser("merge", help="在本机合并已复核训练包，保留原录像分组")
    merge_cmd.add_argument("--bundle", type=Path, required=True, action="append", help="训练包目录，至少提供两次")
    merge_cmd.add_argument("--output", type=Path, required=True, help="新的合并训练包目录")
    merge_cmd.add_argument("--recover-first-xml", type=Path,
                           help="历史恢复专用：用完整标注 ZIP 恢复第一个包被剔除的类别，只取原清单覆盖且仍有 XML 记录的图")
    for name, help_text in (("export", "导出全部可用帧"), ("sample-empty", "保留有标注帧，并按比例保留空图")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--task", type=int, required=True, help="CVAT Task ID")
        cmd.add_argument("--job", type=int, help="仅导出或筛选指定 Job")
        cmd.add_argument("--output", type=Path, required=True, help="新的训练包目录")
        cmd.add_argument("--manifest", type=Path, help="NAS 来源清单，可用于验证原图哈希及复用录像分组")
        cmd.add_argument("--group-frames", type=int, default=20, help="没有来源清单时，每组原始帧数")
        cmd.set_defaults(keep_empty=1, apply=False)
        if name == "sample-empty":
            cmd.add_argument("--keep-empty", type=float, default=0.25, help="每路保留空白帧比例，默认 0.25")
            cmd.add_argument("--apply", action="store_true", help="同时写入 CVAT 可恢复的删帧列表，默认仅生成训练包")
    args = parser.parse_args()
    if args.command == "merge":
        if len(args.bundle) < 2:
            parser.error("merge 至少需要两个 --bundle")
        merge_bundles(args.bundle, args.output, args.recover_first_xml)
        return
    if args.command != "create" and (not 0 <= args.keep_empty <= 1 or args.group_frames < 1):
        parser.error("空白保留比例需在 0–1，分组帧数需为正数")
    (create if args.command == "create" else export)(CVAT(args.url, args.user), args)


def merge_bundles(bundles, output, recovered_zip=None):
    """合并图片、XML 与清单。仅去重标注相同的图片，发现冲突就停止。"""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, seen_hash, seen_names, skipped = [], {}, set(), []
    merged = ET.Element("annotations")
    ET.SubElement(merged, "version").text = "1.1"
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        (stage / "images").mkdir(parents=True)
        for index, folder in enumerate(bundles):
            folder = folder.resolve()
            recovery = recovered_zip if index == 0 else None
            document = json.loads((folder / "labeling-manifest.json").read_text(encoding="utf-8-sig"))
            task_id, job_id = document.get("task_id"), document.get("job_id")
            sample_source = f"cvat-t{task_id}-j{job_id}" if task_id is not None and job_id is not None else folder.name
            with ZipFile(recovery or folder / "cvat-export.zip") as archive:
                xml = ET.fromstring(archive.read("annotations.xml"))
            images = xml.findall("image")
            nodes = {basename(node.attrib["name"]): node for node in images}
            names = {row["export_name"] for row in document["items"]}
            if len(names) != len(document["items"]) or len(nodes) != len(images) or (not recovery and names != set(nodes)):
                raise ValueError(f"XML 与图片清单不一致或有重名：{folder}")
            for row in document["items"]:
                name = row["export_name"]
                if basename(name) != name or "\\" in name:
                    raise ValueError(f"无效的图片文件名：{name}")
                if name not in nodes:
                    skipped.append(name)
                    continue
                image = (folder / row["source_image"]).resolve()
                if not image.is_relative_to(folder):
                    raise ValueError(f"图片不在训练包内：{image}")
                content = image.read_bytes()
                digest = sha256(content).hexdigest()
                node = deepcopy(nodes[name])
                if digest != row["sha256"] or any(int(node.attrib[key]) != row[key] for key in ("width", "height")):
                    raise ValueError(f"图片 SHA-256 或尺寸不匹配：{image}")
                signature = sorted(ET.tostring(child) for child in node)
                if digest in seen_hash:
                    if seen_hash[digest] != (signature, row["video_id"]):
                        raise ValueError(f"重复图片的标注或录像分组冲突：{image}")
                    continue
                seen_hash[digest] = (signature, row["video_id"])
                if name in seen_names:
                    camera, sep, suffix = name.partition("__")
                    name = f"{camera}__{digest[:12]}__{suffix}" if sep else f"{digest[:12]}__{name}"
                if name in seen_names:
                    raise ValueError(f"合并后仍有重名：{name}")
                seen_names.add(name)
                relative = f"images/{name}"
                (stage / relative).write_bytes(content)
                node.set("name", name)
                node.set("id", str(len(rows)))
                merged.append(node)
                rows.append({
                    **row, "export_name": name, "source_image": relative,
                    "sample_source": row.get("sample_source") or sample_source,
                })
        if not rows:
            raise ValueError("没有可合并的图片")
        if skipped:
            print(f"历史恢复跳过 {len(skipped)} 张在原 CVAT XML 中缺失的图片，未将其视为空白负样本")
        with ZipFile(stage / "cvat-export.zip", "w", ZIP_DEFLATED) as archive:
            archive.writestr("annotations.xml", ET.tostring(merged, encoding="utf-8", xml_declaration=True))
        (stage / "labeling-manifest.json").write_text(json.dumps({
            "schema_version": 1, "image_root": ".", "image_count": len(rows),
            "items": rows, "sources": [str(path.resolve()) for path in bundles],
            "excluded_missing_from_historical_xml": skipped,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(output)
    print(f"合并训练包：{output} · {len(rows)} 张")


if __name__ == "__main__":
    main()
