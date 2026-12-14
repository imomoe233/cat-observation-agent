"""使用官方MCP Python SDK暴露只读小猫查询工具。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

from .history import DEFAULT_HISTORY_DIR, ObservationHistory
from .query_tools import call_tool


def build_server(history_dir: Path, realtime_url: str | None = None, *, demo: bool = False):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as error:
        raise RuntimeError("请在独立Agent环境安装 mcp>=1.20,<2") from error

    server = FastMCP("family-cat-observer")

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
        with urlopen(f"{endpoint}/locate?{urlencode({'cat_name': cat_name})}", timeout=45) as response:
            return json.loads(response.read().decode("utf-8"))

    @server.tool()
    def cat_latest_locations(limit: int = 10) -> dict[str, Any]:
        """查询最近检测到的猫轨迹位置；身份不确定时只返回临时track_id。"""
        result = call_tool(history_dir, "cat_latest_locations", {"limit": limit})
        for location in result["locations"]:
            location.pop("image_path", None)
        return result

    @server.tool()
    def cat_timeline(date: str, track_id: str | None = None, limit: int = 200) -> dict[str, Any]:
        """查询某天某个临时轨迹在摄像头区域中的时间线。"""
        return call_tool(
            history_dir,
            "cat_timeline",
            {"date": date, "track_id": track_id, "limit": limit},
        )

    @server.tool()
    def cat_daily_summary(date: str) -> dict[str, Any]:
        """查询某天的小猫检测、轨迹、摄像头和区域汇总。"""
        result = call_tool(history_dir, "cat_daily_summary", {"date": date})
        for observation in result.get("latest_observations", []):
            observation.pop("image_path", None)
        return result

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
    parser.add_argument("--transport", choices=["stdio"], default="stdio")
    parser.add_argument("--self-test", action="store_true", help="用官方客户端列出并调用工具后退出")
    arguments = parser.parse_args(argv)
    if arguments.self_test:
        result = asyncio.run(verify_server(arguments.history_dir.resolve()))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(result["status"] != "ok")
    server = build_server(arguments.history_dir.resolve(), arguments.realtime_url, demo=arguments.demo)
    server.run(transport=arguments.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
