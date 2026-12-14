"""使用 FFprobe 只读提取媒体参数。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Callable


class ProbeError(RuntimeError):
    """FFprobe 无法读取录像。"""


Runner = Callable[..., subprocess.CompletedProcess[str]]


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _fps(value: Any) -> float | None:
    text = str(value or "")
    if not text or text == "0/0":
        return None
    if "/" not in text:
        return _float(text)
    numerator, denominator = text.split("/", 1)
    denominator_value = _float(denominator)
    if not denominator_value:
        return None
    numerator_value = _float(numerator)
    return None if numerator_value is None else numerator_value / denominator_value


def probe_media(
    path: Path,
    *,
    timeout_seconds: int,
    runner: Runner = subprocess.run,
) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        (
            "format=format_name,duration,size,bit_rate:"
            "stream=index,codec_type,codec_name,width,height,pix_fmt,"
            "r_frame_rate,avg_frame_rate,bit_rate,sample_rate,channels"
        ),
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = runner(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ProbeError(f"FFprobe 超时：{path.name}") from error
    except OSError as error:
        raise ProbeError(f"无法启动 FFprobe：{error}") from error

    if completed.returncode != 0:
        message = (completed.stderr or "FFprobe 返回非零状态").strip()
        raise ProbeError(message[-1000:])
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ProbeError("FFprobe 返回了无效 JSON") from error

    streams = payload.get("streams") or []
    video = next((row for row in streams if row.get("codec_type") == "video"), {})
    audio = next((row for row in streams if row.get("codec_type") == "audio"), {})
    media_format = payload.get("format") or {}
    return {
        "format_name": media_format.get("format_name"),
        "duration_seconds": _float(media_format.get("duration")),
        "container_bit_rate": _int(media_format.get("bit_rate")),
        "video_codec": video.get("codec_name"),
        "width": _int(video.get("width")),
        "height": _int(video.get("height")),
        "pixel_format": video.get("pix_fmt"),
        "fps": _fps(video.get("avg_frame_rate") or video.get("r_frame_rate")),
        "video_bit_rate": _int(video.get("bit_rate")),
        "audio_codec": audio.get("codec_name"),
        "audio_sample_rate": _int(audio.get("sample_rate")),
        "audio_channels": _int(audio.get("channels")),
    }

