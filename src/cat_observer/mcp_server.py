"""使用官方MCP Python SDK暴露只读小猫查询工具。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

from .history import DEFAULT_HISTORY_DIR, ObservationHistory
from .query_tools import call_tool
from . import camera_health
from .knowledge import rank, retrieve


def build_server(history_dir: Path, realtime_url: str | None = None, *, demo: bool = False,
                 knowledge_dir: Path | None = None, camera_config: Path | None = None,
                 recordings_dir: Path | None = None, review_dir: Path | None = None,
                 trajectory_dir: Path | None = None, camera_ids: tuple[str, ...] = (),
                 ranker=rank):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as error:
        raise RuntimeError("请在独立Agent环境安装 mcp>=1.20,<2") from error

    server = FastMCP("family-cat-observer")
    config = camera_health.load_config(camera_config) if camera_config else None
    if camera_config and not config:
        raise ValueError("请填写 streams 和 recording_ids")

    def resolve_identity(name):
        return name if re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name) else None

    if config:
        @server.tool()
        def cat_camera_status() -> dict[str, Any]:
            """实时探测配置中的摄像头，返回各路取流状态与原因。"""
            return camera_health.camera_status(config)

        @server.tool()
        def cat_recording_status(date: str) -> dict[str, Any]:
            """按 YYYY-MM-DD 查询各路已保存录像的分段、首末时间和去重时长。"""
            try:
                return camera_health.recording_status(config, date, recordings=recordings_dir, review=review_dir)
            except json.JSONDecodeError:
                return {"status": "unknown", "message": "录像服务返回异常，原因未知"}
            except ValueError:
                return {"status": "error", "message": "日期格式为 YYYY-MM-DD"}
            except OSError:
                return {"status": "unknown", "message": "无法读取录像目录，原因未知"}

    if knowledge_dir is not None:
        @server.tool()
        def cat_retrieve_context(cat_name: str, query: str = "", category: str | None = None,
                                 start_date: str | None = None, as_of: str | None = None,
                                 limit: int = 5) -> dict[str, Any]:
            """仅限授权私聊。按身份 ID、日期和关键词检索私有档案，返回资料原文及出处。"""
            try:
                return retrieve(knowledge_dir, cat_name, query=query, category=category,
                                start_date=start_date, as_of=as_of, limit=limit, ranker=ranker)
            except ValueError as error:
                return {"status": "error", "message": str(error)}
            except OSError:
                return {"status": "error", "message": "无法读取档案"}

    @server.tool()
    def cat_current_location(cat_name: str = "全部") -> dict[str, Any]:
        """查询所有猫传“全部”，也可传部署方配置的身份名。工具返回位置和置信度，不返回图片。"""
        if demo:
            observations = ([{"cat_name": "cat_a", "camera": "camera_1", "identity_status": "identified",
                              "location": {"furniture": "sofa", "relation": "inside_or_on", "phrase": "在沙发上"}}]
                            if cat_name in {"全部", "cat_a"} else [])
            return {"status": "found" if observations else "not_found", "quality": "synthetic_demo",
                    "observations": observations}
        endpoint = (realtime_url or os.environ.get("CAT_REALTIME_URL") or "http://127.0.0.1:8787").rstrip("/")
        try:
            with urlopen(f"{endpoint}/locate?{urlencode({'cat_name': cat_name})}", timeout=45) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError):
            result = {"status": "error", "message": "实时定位服务不可用"}
        if config:
            from datetime import datetime
            captured = {row["stream"] for row in result.get("camera_status", []) if row.get("capture") == "ok"}
            day = datetime.now(camera_health.TZ).date().isoformat()
            result["diagnostics"] = camera_health.diagnose(config, captured, day,
                                                           recordings=recordings_dir, review=review_dir)
        return result

    def add_rooms(rows):
        rooms = camera_health.room_names(config)
        for row in rows:
            if row.get("camera_id") in rooms:
                row["room"] = rooms[row["camera_id"]]

    @server.tool()
    def cat_latest_locations(limit: int = 10) -> dict[str, Any]:
        """查询最近检测到的猫轨迹位置；身份不确定时只返回临时track_id。"""
        result = call_tool(history_dir, "cat_latest_locations", {"limit": limit})
        add_rooms(result["locations"])
        for location in result["locations"]:
            location.pop("image_path", None)
        return result

    @server.tool()
    def cat_timeline(date: str, track_id: str | None = None, limit: int = 200) -> dict[str, Any]:
        """查询某天某个临时轨迹在摄像头区域中的时间线。"""
        result = call_tool(
            history_dir,
            "cat_timeline",
            {"date": date, "track_id": track_id, "limit": limit},
        )

        add_rooms(result["events"])
        return result

    @server.tool()
    def cat_daily_summary(date: str) -> dict[str, Any]:
        """查询某天的小猫检测、轨迹、摄像头和区域汇总。"""
        result = call_tool(history_dir, "cat_daily_summary", {"date": date})
        add_rooms(result.get("cameras", []))
        add_rooms(result.get("latest_observations", []))
        for observation in result.get("latest_observations", []):
            observation.pop("image_path", None)
        return result

    if trajectory_dir is not None:
        from .evidence import litter_visits, ready_videos
        if not camera_ids or len(set(camera_ids)) != len(camera_ids) or any(
            not re.fullmatch(r"cam_[a-zA-Z0-9_-]+", c) for c in camera_ids
        ):
            raise ValueError("启用轨迹查询时需指定有效的录像机位")

        @server.tool()
        def cat_litter_visits(cat_name: str, date: str) -> dict[str, Any]:
            """只读查询指定猫在录像日期中停留超过5秒的进盆次数、时间与机位覆盖。"""
            try:
                cat_id = resolve_identity(cat_name)
                if not cat_id:
                    return {"status": "error", "message": "未知身份"}
                return litter_visits(trajectory_dir, date, cat_id, camera_ids)
            except (ValueError, KeyError, TypeError, OSError):
                return {"status": "error", "message": "录像日期或进盆报告不可用"}

        @server.tool()
        def cat_ready_videos(date: str) -> dict[str, Any]:
            """仅查询全天各路已有聊天版视频文件名。视频为全屋轨迹，不按猫筛选。"""
            try:
                return ready_videos(trajectory_dir, date, camera_ids)
            except (ValueError, KeyError, TypeError, OSError):
                return {"status": "error", "message": "录像日期或成片状态不可用"}

    return server


async def verify_server(history_dir: Path) -> dict[str, Any]:
    """使用官方客户端在内存中完成真实的tools/list与tools/call。"""
    from datetime import timedelta
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(
        build_server(history_dir), read_timeout_seconds=timedelta(seconds=15)
    ) as client:
        names = sorted(tool.name for tool in (await client.list_tools()).tools)
        date = next(reversed(ObservationHistory(history_dir).days()), "2000-01-01")
        result = await client.call_tool("cat_daily_summary", {"date": date})
        return {"status": "error" if result.isError else "ok", "tools": names, "called_tool": "cat_daily_summary"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="家庭小猫观察MCP Server")
    parser.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument("--realtime-url", default=None, help="实时定位服务地址")
    parser.add_argument("--demo", action="store_true", help="使用合成实时位置，不连接摄像头或 NAS")
    parser.add_argument("--trajectory-dir", type=Path, help="只读轨迹根目录，包含 index 和 videos")
    parser.add_argument("--camera-id", action="append", default=[], help="预期录像机位，可重复指定")
    parser.add_argument("--bge-dir", type=Path, help="可选的本地 BGE ONNX 模型目录")
    parser.add_argument("--knowledge-dir", type=Path, help="私有猫咪档案目录")
    parser.add_argument("--camera-config", type=Path, help="包含实时流和录像编号映射的配置文件")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--recordings-dir", type=Path, help="只读录像根目录")
    source.add_argument("--review-dir", type=Path, help="与抽帧服务共享的本地套接字目录")
    parser.add_argument("--transport", choices=["stdio"], default="stdio")
    parser.add_argument("--self-test", action="store_true", help="用官方客户端列出并调用工具后退出")
    arguments = parser.parse_args(argv)
    if arguments.demo and (arguments.knowledge_dir or arguments.camera_config or arguments.trajectory_dir):
        parser.error("演示模式仅使用合成数据")
    if arguments.camera_config and not (arguments.recordings_dir or arguments.review_dir):
        parser.error("启用机位检查时请指定 --recordings-dir 或 --review-dir")
    if arguments.bge_dir and not arguments.knowledge_dir:
        parser.error("--bge-dir 需要 --knowledge-dir")
    if arguments.trajectory_dir and not arguments.camera_id:
        parser.error("--trajectory-dir 需要至少一项 --camera-id")
    ranker = rank
    if arguments.bge_dir:
        from .bge import BgeRanker
        ranker = BgeRanker(arguments.bge_dir)
    if arguments.self_test:
        result = asyncio.run(verify_server(arguments.history_dir.resolve()))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(result["status"] != "ok")
    server = build_server(arguments.history_dir.resolve(), arguments.realtime_url, demo=arguments.demo,
                          knowledge_dir=arguments.knowledge_dir, camera_config=arguments.camera_config,
                          recordings_dir=arguments.recordings_dir, review_dir=arguments.review_dir,
                          trajectory_dir=arguments.trajectory_dir, camera_ids=tuple(arguments.camera_id), ranker=ranker)
    server.run(transport=arguments.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
