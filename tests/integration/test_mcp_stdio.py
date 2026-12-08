"""Exercise the installed MCP console script across its stdio transport."""

import json
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters


async def test_discover_and_call_cached_videos(tmp_path):
    command = Path(sys.executable).with_name(
        "claudetube-mcp.exe" if sys.platform == "win32" else "claudetube-mcp"
    )
    server = StdioServerParameters(
        command=str(command),
        env={"CLAUDETUBE_ROOT": str(tmp_path)},
    )
    async with Client(server, read_timeout_seconds=30) as client:
        tools = await client.list_tools()
        assert "list_cached_videos" in {tool.name for tool in tools.tools}
        result = await client.call_tool("list_cached_videos", {})
        assert not result.is_error
        assert json.loads(result.content[0].text) == {"count": 0, "videos": []}
