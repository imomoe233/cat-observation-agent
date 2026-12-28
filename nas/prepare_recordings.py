"""在 NAS 上按摄像头拼接录像、抽帧，生成 CVAT 可读取的轮次。"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def discover(root, date, files, include, exclude, limit, aliases=None):
    from cat_observer.recordings import recording_paths

    available = {path.resolve(): camera for camera, path in recording_paths(root, date, aliases)}
    paths = [root / name for name in files] if files else sorted(available)
    groups = defaultdict(list)
    for path in paths:
        resolved = path.resolve(strict=True)
        if not resolved.is_file() or resolved.suffix.lower() != ".mp4" or not resolved.is_relative_to(root):
            raise ValueError(f"录像必须位于指定录像根目录下：{path}")
        camera = available.get(resolved)
        if not camera or not re.fullmatch(r"cam_[A-Za-z0-9_-]+", camera):
            raise ValueError(f"录像路径需要包含可识别的摄像头和日期：{path}")
        if camera not in exclude and (not include or camera in include):
            groups[camera].append(resolved)
    if not groups:
        raise ValueError("没有符合条件的录像")
    if limit and limit < len(groups):
        raise ValueError("--max-videos 至少要等于选中的摄像头数")
    order = sorted(groups)
    result = {}
    for i, camera in enumerate(order):
        clips = sorted(set(groups[camera]), key=lambda path: (path.name, path))
        take = min(len(clips), limit // len(order) + (i < limit % len(order))) if limit else len(clips)
        if take < len(clips):
            clips = [clips[round(j * (len(clips) - 1) / (take - 1))] for j in range(take)] if take > 1 else [clips[len(clips) // 2]]
        result[camera] = clips
    return result


def merge(groups, output):
    """每路使用独立的 FFmpeg 清单，流复制输出一个 MP4。"""
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "merged"
        stage.mkdir()
        provenance = {}
        for camera, clips in groups.items():
            entries = stage / f"{camera}.ffconcat"
            # FFmpeg concat 清单中的单引号必须单独转义。
            quoted = [str(path).replace("'", "'\\''") for path in clips]
            entries.write_text("ffconcat version 1.0\n" + "".join(f"file '{path}'\n" for path in quoted), encoding="utf-8")
            run("ffmpeg", "-v", "error", "-xerror", "-nostdin", "-f", "concat", "-safe", "0",
                "-i", str(entries), "-map", "0:v:0", "-c", "copy", str(stage / f"{camera}.mp4"))
            entries.unlink()
            provenance[camera] = [str(path) for path in clips]
        (stage / "sources.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        stage.rename(output)


def sample(inputs, output, interval, width, merged):
    """抽帧写入可校验的清单。合并视频按小时划分，供训练隔离验证集。"""
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "round"
        items = []
        for camera, clips in inputs.items():
            image_dir = stage / "images" / camera
            image_dir.mkdir(parents=True)
            for path in clips:
                tag = camera if merged else f"{camera}__{path.stem}__{sha256(str(path).encode()).hexdigest()[:10]}"
                pattern = image_dir / f"{tag}__frame_%06d.jpg"
                size_filter = f"scale='min({width},iw)':-2"
                if merged:
                    duration = float(run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)))
                    for index in range(ceil(duration / interval)):
                        frame = image_dir / f"{tag}__frame_{index + 1:06}.jpg"
                        run("ffmpeg", "-v", "error", "-nostdin", "-ss", str(index * interval), "-i", str(path),
                            "-map", "0:v:0", "-frames:v", "1", "-vf", size_filter, "-q:v", "3", str(frame))
                        if not frame.is_file() or not frame.stat().st_size:
                            raise RuntimeError(f"无法抽帧：{path} @ {index * interval}s")
                else:
                    run("ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
                        "-vf", f"fps=1/{interval:g},{size_filter}", "-q:v", "3", str(pattern))
                frames = sorted(image_dir.glob(f"{tag}__frame_*.jpg"))
                if not frames:
                    raise ValueError(f"录像未生成图片：{path}")
                for index, frame in enumerate(frames):
                    offset = index * interval
                    w, h = map(int, run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=width,height", "-of", "csv=s=x:p=0", str(frame)).split("x"))
                    items.append({"export_name": frame.name, "source_image": frame.relative_to(stage).as_posix(),
                                  "source_video": str(path), "camera": camera, "offset_seconds": offset,
                                  "video_id": f"{camera}-hour-{int(offset // 3600):02}" if merged else tag,
                                  "width": w, "height": h, "sha256": sha256(frame.read_bytes()).hexdigest()})
        (stage / "labeling-manifest.json").write_text(json.dumps({
            "schema_version": 1, "image_root": str(output), "image_count": len(items),
            "sampling": {"interval_seconds": interval, "max_width": width}, "items": items,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(output)
        print(f"抽帧完成：{len(items)} 张 → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("merge", "sample", "both"), help="只拼接、只抽帧、或先拼接再抽帧")
    parser.add_argument("--round-id", required=True, help="唯一轮次名，固定输出目录")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--date", help="录像日期 YYYYMMDD")
    source.add_argument("--video", action="append", help="录像根目录下的 MP4 相对路径，可重复")
    source.add_argument("--from-merged", action="store_true", help="sample 模式读取同轮次已生成的 MP4")
    parser.add_argument("--include", action="append", default=[], help="只选指定摄像头，可重复")
    parser.add_argument("--exclude", action="append", default=[], help="排除指定摄像头，可重复")
    parser.add_argument("--interval", type=float, default=180, help="抽帧间隔秒数，默认 180")
    parser.add_argument("--max-width", type=int, default=960, help="输出 JPEG 最大宽度，默认 960")
    parser.add_argument("--max-videos", type=int, help="从全部摄像头均匀选取的片段总数上限，默认全部")
    parser.add_argument("--recordings-root", type=Path, default=Path("private/recordings"), help="只读原始录像根目录")
    parser.add_argument("--nas-root", type=Path, default=Path("private"), help="NAS 项目和 CVAT 数据所在根目录")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/realtime.json")
    args = parser.parse_args()
    from cat_observer.camera_health import load_config
    config = load_config(args.config) or {}
    aliases = config.get("recording_aliases", {})
    names = dict(aliases)
    for stream, camera in config.get("recording_ids", {}).items():
        names[config["streams"][stream]] = camera
    args.include = [names.get(item, item) for item in args.include]
    args.exclude = [names.get(item, item) for item in args.exclude]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.round_id):
        parser.error("轮次名只能使用字母、数字、点、横线和下划线")
    if args.date and not re.fullmatch(r"[0-9]{8}", args.date):
        parser.error("日期必须为 YYYYMMDD")
    if not 1 <= args.interval <= 3600 or not 320 <= args.max_width <= 1920 or (args.max_videos is not None and args.max_videos < 1):
        parser.error("间隔需在 1–3600 秒、宽度需在 320–1920 像素，视频上限需为正数")
    if args.from_merged and args.mode != "sample":
        parser.error("--from-merged 仅适用于 sample")
    base = args.nas_root.resolve()
    merged_dir = base / "cat-observation-agent" / "recording-rounds" / args.round_id
    cvat_dir = base / "CVAT/share/rounds" / args.round_id
    for path, enabled in ((merged_dir, args.mode != "sample"), (cvat_dir, args.mode != "merge")):
        if enabled:
            if path.exists():
                raise FileExistsError(f"轮次已存在，拒绝覆盖：{path}")
            path.parent.mkdir(parents=True, exist_ok=True)
    if args.from_merged:
        provenance = json.loads((merged_dir / "sources.json").read_text(encoding="utf-8"))
        sources = {cam: [merged_dir / f"{cam}.mp4"] for cam in provenance
                   if cam not in args.exclude and (not args.include or cam in args.include)}
    else:
        sources = discover(args.recordings_root.resolve(), args.date, args.video, args.include, args.exclude, args.max_videos, aliases)
    if not sources:
        raise ValueError("没有符合条件的摄像头")
    if args.mode in ("merge", "both"):
        merge(sources, merged_dir)
        print(f"拼接完成 → {merged_dir}")
    if args.mode != "merge":
        use_merged = args.from_merged or args.mode == "both"
        inputs = {cam: [merged_dir / f"{cam}.mp4"] for cam in sources} if use_merged else sources
        sample(inputs, cvat_dir, args.interval, args.max_width, use_merged)


if __name__ == "__main__":
    main()
