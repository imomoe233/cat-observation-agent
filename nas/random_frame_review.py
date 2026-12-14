"""Sample completed NAS recordings into the Frame Supplement queue."""

from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parents[1]
SOCKET = ".random-frame.sock"
CLIP = re.compile(r"(\d{14})-(\d+)\.mp4")
TZ = ZoneInfo(os.getenv("CAT_OBSERVER_TIMEZONE", "UTC"))


def discover(recordings):
    clips = []
    today = datetime.now(TZ).date()
    days = {(today - timedelta(days=ago)).strftime("%Y%m%d") for ago in (0, 1)}
    for device in recordings.iterdir():
        if not device.is_dir():
            continue
        for camera in device.glob("cam_*"):
            for day in days:
                for path in (camera / day).glob("*.mp4"):
                    match = CLIP.fullmatch(path.name)
                    if not match or not path.is_file() or not path.resolve().is_relative_to(recordings):
                        continue
                    start = datetime.strptime(match[1], "%Y%m%d%H%M%S").replace(tzinfo=TZ).timestamp()
                    duration = int(match[2])
                    if duration > 1 and start + duration <= datetime.now(TZ).timestamp():
                        clips.append((start, start + duration - 1, camera.name, path))
    return sorted(clips)


def sample_frames(recordings, review, count):
    if type(count) is not int or count < 1:
        raise ValueError("抽帧数必须是正整数")
    clips = discover(recordings.resolve(strict=True))
    if not clips:
        raise ValueError("最近两天没有找到已写完的录像")
    end = max(clip[1] for clip in clips)
    start = end - 3600
    clips = [clip for clip in clips if clip[1] > start]
    batch = f"random-{datetime.now(TZ):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    images = review / "images"
    images.mkdir(parents=True, exist_ok=True)
    frames_by_camera = {}
    with TemporaryDirectory(dir=review) as temp:
        stage = Path(temp) / batch
        stage.mkdir()
        for index in range(count):
            left, right = start + 3600 * index / count, start + 3600 * (index + 1) / count
            slots = [(max(left, a), min(right, b), a, camera, path)
                     for a, b, camera, path in clips if max(left, a) < min(right, b)]
            if not slots:
                gap = datetime.fromtimestamp(left, TZ).strftime("%H:%M:%S")
                raise ValueError(f"{gap} 所在的抽样区间没有可用录像，未写入本批")
            # Prefer cameras sampled less often, then choose a random time in the selected interval.
            least = min(frames_by_camera.get(slot[3], 0) for slot in slots)
            choices = [slot for slot in slots if frames_by_camera.get(slot[3], 0) == least]
            low, high, clip_start, camera, path = random.choices(
                choices, weights=[slot[1] - slot[0] for slot in choices], k=1,
            )[0]
            stamp = random.uniform(low, high)
            captured = datetime.fromtimestamp(stamp, TZ)
            image = stage / f"{batch}-{index + 1:04d}.jpg"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{stamp - clip_start:.3f}",
                 "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
                 "-vf", "scale='min(960,iw)':-2", "-q:v", "3", str(image)],
                check=True, timeout=30,
            )
            if not image.is_file() or not image.stat().st_size:
                raise RuntimeError(f"{camera} 在 {captured:%H:%M:%S} 未能抽出画面，未写入本批")
            image.with_suffix(".json").write_text(json.dumps({
                "image": image.name, "camera": camera, "captured_at": captured.isoformat(),
                "video_id": f"{camera}-{captured:%Y%m%d-%H}", "source": "random_recording",
                "source_video": path.relative_to(recordings.resolve()).as_posix(),
                "clip_offset_seconds": round(stamp - clip_start, 3),
                "sha256": sha256(image.read_bytes()).hexdigest(),
            }, ensure_ascii=False), encoding="utf-8")
            frames_by_camera[camera] = frames_by_camera.get(camera, 0) + 1
        stage.rename(images / batch)
    return {"batch": batch, "count": count, "cameras": frames_by_camera,
            "from": datetime.fromtimestamp(start, TZ).isoformat(timespec="seconds"),
            "to": datetime.fromtimestamp(end, TZ).isoformat(timespec="seconds")}


def serve(recordings, review, socket_group):
    from socketserver import StreamRequestHandler, UnixStreamServer

    review.mkdir(parents=True, exist_ok=True)
    path = review / SOCKET
    path.unlink(missing_ok=True)

    class Handler(StreamRequestHandler):
        def handle(self):
            self.request.settimeout(5)
            try:
                count = int(self.rfile.readline(32))
                result = sample_frames(recordings, review, count)
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                result = {"error": str(error)}
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode() + b"\n")

    with UnixStreamServer(str(path), Handler) as server:
        if socket_group is not None:
            os.chown(path, -1, socket_group)
        path.chmod(0o600 if socket_group is None else 0o660)
        server.serve_forever()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sample", "serve", "request"))
    parser.add_argument("--count", type=int, help="整个批次的总帧数")
    parser.add_argument("--recordings", type=Path, default=PROJECT / "private/recordings")
    parser.add_argument("--review", type=Path, default=PROJECT / "private/frame-review")
    parser.add_argument("--socket-group", type=int, help="有权提交抽帧请求的本地组")
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.recordings, args.review, args.socket_group)
        return
    if args.count is None or args.count < 1:
        parser.error("请提供正整数 --count")
    if args.command == "sample":
        result = sample_frames(args.recordings, args.review, args.count)
    else:
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(args.review / SOCKET))
            client.sendall(f"{args.count}\n".encode())
            with client.makefile("r", encoding="utf-8") as response:
                result = json.load(response)
    if "error" in result:
        parser.exit(1, result["error"] + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
