"""Exercise the installed MCP console script across its stdio transport."""

import base64
import json
import os
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from threading import Thread

import pytest
import yaml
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
        missing = await client.call_tool(
            "ask_video",
            {
                "url": str(Path(server.env["CLAUDETUBE_ROOT"]) / "missing.mp4"),
                "question": "What happens?",
            },
        )
        assert "File not found" in json.loads(missing.content[0].text)["error"]
        tools = await client.list_tools()
        assert "list_cached_videos" in {tool.name for tool in tools.tools}
        assert await call(client, "list_cached_videos") == {"count": 0, "videos": []}


@pytest.fixture
def sample_video(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required to generate fixture media")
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
    return video


async def test_local_video_transcript_and_frames_survive_restart(server, sample_video):
    video = sample_video
    async with Client(server, read_timeout_seconds=30) as client:
        processed = await call(client, "process_video_tool", url=str(video))
        assert "A blue screen." in processed["transcript"]
        assert "visual_analysis" in processed
        video_id = processed["video_id"]

    async with Client(server, read_timeout_seconds=30) as client:
        cached = await call(client, "list_cached_videos")
        assert video_id in {item["video_id"] for item in cached["videos"]}
        transcript = await call(client, "get_transcript", video_id=video_id)
        assert "A blue screen." in transcript["transcript"]
        guidance = await call(
            client, "describe_moment", video_id_or_url=video_id, timestamp=1
        )
        assert guidance["provider"] == "host" and guidance["requires_host_analysis"]
        image = await client.call_tool(
            "get_frame_image", {"video_id_or_url": video_id, "timestamp": 1}
        )
        assert not image.is_error and image.content[0].mime_type == "image/jpeg"
        assert base64.b64decode(image.content[0].data).startswith(
            bytes.fromhex("ffd8ff")
        )
        for name, arguments in (
            ("transcribe_video", {"video_id_or_url": video_id}),
            ("generate_visual_transcripts", {"video_id": video_id}),
            ("extract_entities_tool", {"video_id": video_id}),
            ("track_people_tool", {"video_id": video_id}),
        ):
            bad = await client.call_tool(
                name, {**arguments, "provider": "missing-test-provider"}
            )
            assert bad.is_error and "Unknown provider" in bad.content[0].text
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


def test_cli_processes_local_media(server, sample_video):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "claudetube.cli",
            str(sample_video),
            "--frames",
            "--interval",
            "1",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, **server.env},
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Video ID: " in result.stdout and "Frames: 3" in result.stdout


@pytest.mark.skipif(find_spec("litellm") is None, reason="requires the LiteLLM extra")
async def test_custom_vision_endpoint_over_stdio(
    server, sample_video, tmp_path, caplog
):
    requests = []
    reject_requests = False

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body))
            if reject_requests:
                self.send_error(401, "Invalid test key")
                return
            response = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "A blue test frame.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as endpoint:
        thread = Thread(target=endpoint.serve_forever, daemon=True)
        thread.start()
        try:
            (tmp_path / "config.yaml").write_text(
                yaml.safe_dump(
                    {
                        "providers": {
                            "litellm": {
                                "model": "openai/Private/Case-Sensitive",
                                "api_base": f"http://127.0.0.1:{endpoint.server_port}/v1",
                                "api_key": "${VIDEO_TEST_KEY}",
                            },
                            "preferences": {"vision": "litellm"},
                        }
                    }
                )
            )
            server.env.update(
                VIDEO_TEST_KEY="local-test-key", LITELLM_LOCAL_MODEL_COST_MAP="True"
            )
            async with Client(server, read_timeout_seconds=180) as client:
                video = await call(client, "process_video_tool", url=str(sample_video))
                answer = await call(
                    client,
                    "describe_moment",
                    video_id_or_url=video["video_id"],
                    timestamp=1,
                )
                reject_requests = True
                await client.call_tool(
                    "describe_moment",
                    {"video_id_or_url": video["video_id"], "timestamp": 0},
                )
                assert (await client.list_tools()).tools
            assert "Failed to parse JSONRPC" not in caplog.text
            assert answer["description"] == "A blue test frame.", answer
            path, authorization, body = requests[0]
            assert len(requests) >= 2
            assert (path, authorization, body["model"]) == (
                "/v1/chat/completions",
                "Bearer local-test-key",
                "Private/Case-Sensitive",
            )
            content = body["messages"][-1]["content"]
            assert any(
                item.get("image_url", {})
                .get("url", "")
                .startswith("data:image/jpeg;base64,")
                for item in content
            )
        finally:
            endpoint.shutdown()
            thread.join()
