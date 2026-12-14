"""小猫检测后端到端流水线与查询命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .history import DEFAULT_HISTORY_DIR
from .pipeline import run_pipeline
from .query_tools import call_tool
from .training import TrainingDataError


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="小猫观测端到端流水线")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="从检测结果生成轨迹、事件、历史 CSV、日报和视频")
    run.add_argument("--image-dir", type=Path, required=True)
    run.add_argument("--detections", type=Path, required=True)
    run.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--zones", type=Path)
    run.add_argument("--camera-map", type=Path)
    run.add_argument("--timezone", default="Asia/Hong_Kong")
    run.add_argument("--no-video", action="store_true")

    query = commands.add_parser("query", help="调用和Hermes/MCP相同的只读查询工具")
    query.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR)
    query.add_argument("--tool", choices=["cat_latest_locations", "cat_timeline", "cat_daily_summary"], required=True)
    query.add_argument("--date")
    query.add_argument("--track-id")
    query.add_argument("--limit", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "run":
            _print(
                run_pipeline(
                    image_root=arguments.image_dir,
                    detections_file=arguments.detections,
                    history_dir=arguments.history_dir,
                    output_root=arguments.output_dir,
                    zones_file=arguments.zones,
                    camera_map_file=arguments.camera_map,
                    timezone_name=arguments.timezone,
                    render_video=not arguments.no_video,
                )
            )
        else:
            payload: dict[str, object] = {}
            if arguments.date:
                payload["date"] = arguments.date
            if arguments.track_id:
                payload["track_id"] = arguments.track_id
            if arguments.limit is not None:
                payload["limit"] = arguments.limit
            _print(call_tool(arguments.history_dir, arguments.tool, payload))
        return 0
    except (TrainingDataError, OSError, ValueError, json.JSONDecodeError) as error:
        _print({"status": "error", "error": str(error)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
