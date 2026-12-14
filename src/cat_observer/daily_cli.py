"""端到端每日小猫观测作业命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .daily import run_daily_job
from .history import DEFAULT_HISTORY_DIR
from .training import TrainingDataError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="从只读录像生成小猫轨迹日报")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument("--zones", type=Path)
    parser.add_argument("--camera-map", type=Path)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--timezone", default="Asia/Hong_Kong")
    parser.add_argument(
        "--allow-experimental-model",
        action="store_true",
        help="仅为跑通链路；不会赋予模型生产部署资格",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        print(
            json.dumps(
                run_daily_job(
                    video_root=arguments.video_dir,
                    job_root=arguments.job_dir,
                    model_path=arguments.model,
                    history_dir=arguments.history_dir,
                    zones_file=arguments.zones,
                    camera_map_file=arguments.camera_map,
                    interval_seconds=arguments.interval,
                    max_width=arguments.max_width,
                    confidence=arguments.confidence,
                    batch=arguments.batch,
                    device=arguments.device,
                    timezone_name=arguments.timezone,
                    allow_experimental_model=arguments.allow_experimental_model,
                ),
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )
        return 0
    except (TrainingDataError, OSError, ValueError, json.JSONDecodeError) as error:
        print(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
