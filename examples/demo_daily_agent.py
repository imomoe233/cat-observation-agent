"""Synthetic daily question through LangChain and the local MCP server."""
import argparse
import asyncio
from datetime import date
import json
import sys
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from cat_observer.daily_agent import Scope, run_daily_agent
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def fixture(root, cat, label):
    day = "2026-01-01"
    folder = root / "index" / day / "08"
    folder.mkdir(parents=True)
    receipt = {"litter_observations": True, "timeline_fps": 30, "cameras": {"cam_a": {"analyzed_frames": 7}}}
    (folder / "ready.json").write_text(json.dumps(receipt), encoding="utf-8")
    rows = "slot,label,in_litter_box\n" + "".join(f"{t},{label},1\n" for t in range(864000, 864181, 30))
    (folder / "cam_a.csv").write_text(rows, encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nas"))
    from trajectory_litter import write_daily_visits
    write_daily_visits(root / "index", date.fromisoformat(day), [label])
    profiles = root / "profiles"
    profiles.mkdir()
    records = [{"date": day, "category": "特点", "text": "平时喜欢在窗边休息"},
               {"date": "2026-01-02", "category": "特点", "text": "未来记录"}]
    (profiles / f"{cat}.jsonl").write_text("\n".join(json.dumps(x) for x in records), encoding="utf-8")
    videos = root / "videos" / day / "daily"
    videos.mkdir(parents=True)
    # A synthetic file marker for the lookup test, never sent as an attachment.
    (videos / "cam_a__mobile.mp4").write_bytes(b"fixture")
    state = {"status": "partial", "completed": {"cam_a": {"mobile_file": "cam_a__mobile.mp4"}}}
    (videos / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return day, profiles


class ScriptedChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted_model():
    calls = [("cat_litter_visits", {}), ("cat_retrieve_context", {"query": "窗边"}), ("cat_ready_videos", {})]
    return ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}
                                          for i, (name, args) in enumerate(calls)]),
        AIMessage(content="测试故意返回错误次数 99 次"),
    ])


async def exercise(call, cat, day, model):
    scope = Scope(cat, date.fromisoformat(day), frozenset({cat}), allow_profile=True, allow_video=True)
    result = await run_daily_agent(model, call, scope, "查进盆记录，结合档案并找当天的轨迹视频")
    assert "99 次" not in result["answer"] and "未来记录" not in result["answer"]
    if isinstance(model, FakeMessagesListChatModel):
        assert {item["tool"]: item["status"] for item in result["trace"]} == {
            "cat_litter_visits": "partial", "cat_retrieve_context": "ok", "cat_ready_videos": "partial"
        }
        assert "08:00:00" in result["answer"] and "1 次" in result["answer"]
        assert "无法确认全天" in result["answer"] and "cam_a__mobile.mp4" in result["answer"]
    print(result["answer"])
    print(json.dumps(result["trace"], ensure_ascii=False))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="可选 OpenAI 兼容模型名称，仅发送此脚本的合成数据")
    parser.add_argument("--bge-dir", type=Path)
    args = parser.parse_args()
    model = scripted_model()
    if args.model:
        from langchain_openai import ChatOpenAI
        model = ChatOpenAI(model=args.model, temperature=0, timeout=30, max_retries=0)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cat, label = "cat_a", "cat_a"
        day, profiles = fixture(root, cat, label)
        command = ["-m", "cat_observer.mcp_server", "--history-dir", str(root / "history"),
                   "--knowledge-dir", str(profiles), "--trajectory-dir", str(root),
                   "--camera-id", "cam_a", "--camera-id", "cam_b"]
        if args.bge_dir:
            command.extend(["--bge-dir", str(args.bge_dir.resolve())])
        src = str(Path(__file__).resolve().parents[1] / "src")
        server = StdioServerParameters(command=sys.executable, args=command,
                                       env={"PYTHONPATH": src + os.pathsep + os.getenv("PYTHONPATH", "")})
        async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
            await client.initialize()
            names = {tool.name for tool in (await client.list_tools()).tools}
            assert {"cat_litter_visits", "cat_retrieve_context", "cat_ready_videos"} <= names

            async def call(name, arguments):
                result = await client.call_tool(name, arguments)
                return {"status": "error"} if result.isError else result.structuredContent

            await exercise(call, cat, day, model)


if __name__ == "__main__":
    asyncio.run(main())
