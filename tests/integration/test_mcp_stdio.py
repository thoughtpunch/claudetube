"""Exercise the installed MCP console script across its stdio transport."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters


@pytest.fixture
def server(tmp_path):
    command = Path(sys.executable).with_name(
        "claudetube-mcp.exe" if sys.platform == "win32" else "claudetube-mcp"
    )
    return StdioServerParameters(
        command=str(command),
        env={"CLAUDETUBE_ROOT": str(tmp_path)},
    )


async def call(client, name, **arguments):
    result = await client.call_tool(name, arguments)
    assert not result.is_error, result.content
    payload = json.loads(result.content[0].text)
    assert "error" not in payload, payload
    return payload


async def test_discover_and_call_cached_videos(server):
    async with Client(server, read_timeout_seconds=30) as client:
        invalid = await client.call_tool(
            "process_video_tool",
            {"url": str(Path(server.env["CLAUDETUBE_ROOT"]) / "missing.mp4")},
        )
        assert "File not found" in json.loads(invalid.content[0].text)["error"]
        tools = await client.list_tools()
        assert "list_cached_videos" in {tool.name for tool in tools.tools}
        assert await call(client, "list_cached_videos") == {"count": 0, "videos": []}


@pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="ffmpeg is required to generate fixture media"
)
async def test_local_video_transcript_and_frames_survive_restart(server, tmp_path):
    video = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=96x64:d=3",
            "-c:v",
            "mpeg4",
            str(video),
        ],
        check=True,
    )
    video.with_suffix(".srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nA blue screen.\n"
    )
    async with Client(server, read_timeout_seconds=30) as client:
        processed = await call(client, "process_video_tool", url=str(video))
        assert "A blue screen." in processed["transcript"]
        video_id = processed["video_id"]

    async with Client(server, read_timeout_seconds=30) as client:
        cached = await call(client, "list_cached_videos")
        assert video_id in {item["video_id"] for item in cached["videos"]}
        transcript = await call(client, "get_transcript", video_id=video_id)
        assert "A blue screen." in transcript["transcript"]
        for tool in ("get_frames", "get_hq_frames"):
            frames = await call(
                client,
                tool,
                video_id_or_url=str(video),
                start_time=0,
                duration=1,
                interval=1,
            )
            assert frames["frame_count"] == 1, frames
            assert Path(frames["frame_paths"][0]).stat().st_size > 0
        invalid = await client.call_tool(
            "get_frames",
            {"video_id_or_url": video_id, "start_time": 0, "quality": "invalid"},
        )
        assert "Invalid quality" in json.loads(invalid.content[0].text)["error"]
        reprocessed = await call(
            client, "process_video_tool", url=str(video), force=True
        )
        assert reprocessed["video_id"] == video_id
        assert (await call(client, "list_cached_videos"))["count"] == 1
