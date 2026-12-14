"""Verify the installed demo over a real MCP stdio connection."""

import asyncio
from datetime import timedelta
import json
import sys
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    with TemporaryDirectory() as history:
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "cat_observer.mcp_server", "--demo", "--history-dir", history,
        ])
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=15)) as session:
                await session.initialize()
                assert "cat_current_location" in {tool.name for tool in (await session.list_tools()).tools}
                result = await session.call_tool("cat_current_location", {"cat_name": "cat_a"})
                assert not result.isError, result.content
                assert result.structuredContent["quality"] == "synthetic_demo"
                assert result.structuredContent["observations"][0]["location"]["furniture"] == "sofa"
                print(json.dumps(result.structuredContent, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
