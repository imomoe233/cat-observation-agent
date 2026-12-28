"""Read-only live probes and saved recording coverage for configured cameras."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import json
import re
from pathlib import Path
import socket
import subprocess
from urllib.parse import quote

from .recordings import TZ, recording_summary


def load_config(path):
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    ids = config.get("recording_ids", {})
    if not ids:
        return None
    if set(ids) != set(config["streams"]) or len(set(ids.values())) != len(ids):
        raise ValueError("每个实时流必须对应一个独立的录像目录")
    if any(not re.fullmatch(r"cam_[a-zA-Z0-9_-]+", name) for name in ids.values()):
        raise ValueError("录像编号须为 cam_ 开头的目录名")
    aliases = config.get("recording_aliases", {})
    if any(not re.fullmatch(r"(?:dev_[a-zA-Z0-9_-]+/)?cam_[a-zA-Z0-9_-]+|dev_[a-zA-Z0-9_-]+", name)
           or name in ids.values() or target not in ids.values()
           for name, target in aliases.items()):
        raise ValueError("录像别名必须指向已配置的机位")
    sources = config.get("source_streams", {})
    if not set(sources) <= set(ids) or len(set(sources.get(s, s) for s in ids)) != len(ids):
        raise ValueError("流名称与机位配置不匹配")
    return config


def room_names(config):
    config = config or {}
    names = dict(config.get("streams", {}))
    for stream, camera in config.get("recording_ids", {}).items():
        names[camera] = names[stream]
    for alias, camera in config.get("recording_aliases", {}).items():
        names[alias] = names[camera]
    return names


def capture(url, timeout):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-rtsp_transport", "tcp", "-i", url,
         "-map", "0:v:0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "2", "pipe:1"],
        capture_output=True, timeout=timeout,
    )


def probe(url):
    try:
        result = capture(url, 12)
    except subprocess.TimeoutExpired:
        return "unreachable", "实时取帧超时，疑似掉线或取流异常"
    except OSError:
        return "unknown", "探测程序不可用，原因未知"
    if result.returncode == 0 and result.stdout.startswith(b"\xff\xd8") and result.stdout.endswith(b"\xff\xd9"):
        return "online", "实时取帧成功"
    if any(s in result.stderr.lower() for s in (b"timed out", b"connection refused", b"unreachable", b"404 not found")):
        return "unreachable", "实时流无法连接，疑似掉线或取流异常"
    return "unknown", "未取得有效画面，原因未知"


def camera_status(config):
    streams = config["streams"]
    base = (config.get("rtsp_base_url") or "rtsp://127.0.0.1:8554").rstrip("/")
    with ThreadPoolExecutor(max_workers=min(8, len(streams))) as pool:
        checks = list(pool.map(probe, (f"{base}/{quote(config.get('source_streams', {}).get(name, name), safe='')}" for name in streams)))
    rows = [{"stream": stream, "room": streams[stream], "recording": config["recording_ids"][stream],
             "status": status, "reason": reason} for stream, (status, reason) in zip(streams, checks)]
    return {"checked_at": datetime.now(TZ).isoformat(timespec="seconds"), "cameras": rows,
            "online": sum(row["status"] == "online" for row in rows), "expected": len(rows)}


def recording_status(config, day, *, recordings=None, review=None):
    target = date.fromisoformat(day)
    if target.isoformat() != day:
        raise ValueError("日期格式为 YYYY-MM-DD")
    if recordings is not None:
        data = recording_summary(recordings.resolve(strict=True), target, config.get("recording_aliases"))
    elif review is not None:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(15)
            client.connect(str(review / ".random-frame.sock"))
            client.sendall(f"recordings {day}\n".encode())
            with client.makefile("r", encoding="utf-8") as response:
                data = json.load(response)
    else:
        raise OSError("未配置录像目录或抽帧服务")
    if not isinstance(data, dict) or not isinstance(data.get("cameras"), dict):
        raise OSError("录像目录查询失败")
    rows = []
    for stream, camera in config["recording_ids"].items():
        record = data["cameras"].get(camera, {})
        rows.append({"stream": stream, "room": config["streams"][stream], "recording": camera,
                     "exists": bool(record), "clips": record.get("clips", 0),
                     "duration_seconds": record.get("duration_seconds", 0),
                     "first": record.get("first"), "last": record.get("last")})
    return {"date": day, "cameras": rows, "total_duration_seconds": sum(r["duration_seconds"] for r in rows)}


def diagnose(config, captured, day, *, recording_ids=False, recordings=None, review=None):
    if not config:
        return []
    missing = [s for s, cam in config["recording_ids"].items() if (cam if recording_ids else s) not in captured]
    if not missing:
        return []
    live = {r["stream"]: r for r in camera_status(config)["cameras"]}
    try:
        saved = recording_status(config, day, recordings=recordings, review=review)
        by_stream = {r["stream"]: r for r in saved["cameras"]}
    except (ValueError, OSError, KeyError):
        by_stream = {}
    total = len(live)
    result = [f"本次取得 {total - len(missing)}/{total} 路"]
    for stream in missing:
        row = live[stream]
        message = f"{row['room']} · {row['reason']}"
        if stream not in by_stream:
            message += "，录像检查失败，原因未知"
        elif not by_stream[stream]["exists"]:
            message += f"，{day}未找到已保存录像"
        else:
            message += f"，{day}已保存录像 {by_stream[stream]['duration_seconds']} 秒"
            if row["status"] == "online":
                message += "，本次缺路原因未知"
        result.append(message)
    return result
