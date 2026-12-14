"""小猫录像索引命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .config import ConfigurationError, load_config
from .database import IndexDatabase
from .indexer import VideoIndexer


def _print(payload: object) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="家庭多摄像头猫咪观察 Agent")
    parser.add_argument("--config", required=True, help="TOML 配置文件")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="初始化独立 SQLite 索引")
    index = commands.add_parser("index", help="只读扫描和索引录像")
    index.add_argument("--limit", type=int, default=None, help="最多检查多少个文件")
    index.add_argument(
        "--no-probe", action="store_true", help="只索引路径和文件属性，不运行 FFprobe"
    )
    commands.add_parser("status", help="显示摄像头和录像索引状态")
    commands.add_parser("verify", help="检查SQLite完整性和重复源路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        config = load_config(Path(arguments.config))
        database = IndexDatabase(config.database_path)
        if arguments.command == "init":
            database.initialize()
            _print(
                {
                    "status": "initialized",
                    "database": str(config.database_path),
                    "source_root": str(config.surveillance_root),
                    "source_policy": "read-only",
                }
            )
        elif arguments.command == "index":
            _print(
                VideoIndexer(config, database).run(
                    limit=arguments.limit, probe_enabled=not arguments.no_probe
                )
            )
        elif arguments.command == "status":
            database.initialize()
            _print(database.status())
        elif arguments.command == "verify":
            database.initialize()
            result = database.verify()
            _print(result)
            return 0 if result["ok"] else 3
        return 0
    except (ConfigurationError, FileNotFoundError, OSError) as error:
        _print({"status": "error", "error": str(error)})
        return 2


if __name__ == "__main__":
    sys.exit(main())

