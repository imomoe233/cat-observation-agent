"""Verify the installed demo over a real MCP stdio connection."""

import asyncio
from datetime import timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    with TemporaryDirectory() as history:
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "cat_observer.mcp_server", "--demo", "--history-dir", history,
        ], env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=15)) as session:
                await session.initialize()
                assert "cat_current_location" in {tool.name for tool in (await session.list_tools()).tools}
                result = await session.call_tool("cat_current_location", {"cat_name": "cat_a"})
                assert not result.isError, result.content
                assert result.structuredContent["quality"] == "synthetic_demo"
                assert result.structuredContent["observations"][0]["location"]["furniture"] == "sofa"
                print(json.dumps(result.structuredContent, ensure_ascii=False))


async def check_private_tools():
    from cat_observer import camera_health

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = root / "config.json"
        settings = {"streams": {"camera_1": "room_a", "camera_2": "room_b", "camera_3": "room_c"},
                    "recording_ids": {"camera_1": "cam_a", "camera_2": "cam_b", "camera_3": "cam_c"}}
        config.write_text(json.dumps(settings))
        for name in ("20260101235950-20.mp4", "20260102000005-15.mp4"):
            video = root / "source/cam_a" / name[:8] / name
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"synthetic metadata")
        with patch.object(camera_health, "probe", return_value=("online", "online")) as probe:
            assert camera_health.diagnose(settings, settings["streams"], "2026-01-02") == []
            probe.assert_not_called()
            checks = camera_health.diagnose(settings, {"camera_3"}, "2026-01-02", recordings=root)
            assert "1/3" in checks[0] and "原因未知" in checks[1] and "未找到" in checks[2]
        (root / "cat_a.jsonl").write_text(
            '{"date":"2026-01-01","category":"健康","text":"打喷嚏"}\n'
            '{"date":"2026-01-03","category":"健康","text":"打喷嚏"}\n', encoding="utf-8")
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "cat_observer.mcp_server", "--history-dir", str(root / "history"),
            "--camera-config", str(config), "--recordings-dir", str(root), "--knowledge-dir", str(root),
        ], env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=15)) as session:
                await session.initialize()
                names = {tool.name for tool in (await session.list_tools()).tools}
                assert {"cat_camera_status", "cat_recording_status", "cat_retrieve_context"} <= names
                result = await session.call_tool("cat_recording_status", {"date": "2026-01-02"})
                assert result.structuredContent["total_duration_seconds"] == 20
                assert not result.structuredContent["cameras"][1]["exists"]
                result = await session.call_tool("cat_retrieve_context", {
                    "cat_name": "cat_a", "query": "喷嚏", "as_of": "2026-01-02"})
                assert [row["source"] for row in result.structuredContent["records"]] == ["cat_a.jsonl:1"]
                result = await session.call_tool("cat_retrieve_context", {"cat_name": "cat_b"})
                assert result.structuredContent["status"] == "no_data"
    print("Private tool discovery, recording coverage and date-scoped retrieval passed")


if __name__ == "__main__":
    asyncio.run(main())
    asyncio.run(check_private_tools())
