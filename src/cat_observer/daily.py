"""从只读录像到可查询日报的单次端到端作业。"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

from .history import DEFAULT_HISTORY_DIR
from .pipeline import run_pipeline
from .training import (
    SamplingPlan,
    TrainingDataError,
    detect_cats,
    discover_videos,
    sample_video,
)


def run_daily_job(
    *,
    video_root: Path,
    job_root: Path,
    model_path: Path,
    zones_file: Path | None,
    camera_map_file: Path | None,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    interval_seconds: float = 5.0,
    max_width: int = 960,
    confidence: float = 0.25,
    batch: int = 32,
    device: str = "0",
    timezone_name: str = "Asia/Hong_Kong",
    allow_experimental_model: bool = False,
) -> dict[str, Any]:
    if not allow_experimental_model:
        raise TrainingDataError(
            "当前模型未通过准确率门槛；跑通实验链路时必须显式允许experimental model"
        )
    if not video_root.is_dir() or not model_path.is_file():
        raise TrainingDataError("录像目录或实验模型不存在")
    if job_root.exists():
        raise TrainingDataError(f"作业目录已存在，拒绝覆盖：{job_root}")
    videos = discover_videos(video_root, [".mp4", ".mkv", ".mov", ".ts"])
    if not videos:
        raise TrainingDataError("录像目录中没有可处理视频")
    job_root.mkdir(parents=True)
    incomplete = job_root / ".incomplete.json"
    incomplete.write_text(
        json.dumps(
            {
                "status": "running",
                "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "video_root": str(video_root.resolve()),
                "source_policy": "read-only",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    samples = job_root / "samples"
    sampling_results = [
        sample_video(
            SamplingPlan(
                input_path=video,
                output_root=samples,
                interval_seconds=interval_seconds,
                max_width=max_width,
            )
        )
        for video in videos
    ]
    detections_file = job_root / "detections.jsonl"
    detection_result = detect_cats(
        image_root=samples,
        output_file=detections_file,
        model_name=str(model_path.resolve()),
        confidence=confidence,
        device=device,
        batch=batch,
    )
    pipeline_result = run_pipeline(
        image_root=samples,
        detections_file=detections_file,
        history_dir=history_dir,
        output_root=job_root / "reports",
        zones_file=zones_file,
        camera_map_file=camera_map_file,
        timezone_name=timezone_name,
        render_video=True,
    )
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "quality": "experimental_unverified",
        "source_policy": "read-only",
        "started_at": json.loads(incomplete.read_text(encoding="utf-8"))["started_at"],
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": str(model_path.resolve()),
        "video_count": len(videos),
        "sample_count": sum(int(row["frame_count"]) for row in sampling_results),
        "detection": detection_result,
        "pipeline": pipeline_result,
    }
    (job_root / "job-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    incomplete.unlink()
    return manifest
