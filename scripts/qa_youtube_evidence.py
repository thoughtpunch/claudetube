"""Exercise a preselected YouTube sample over the installed MCP stdio entry point."""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from PIL import Image


async def call(client, name, arguments):
    reply = await client.call_tool(name, arguments)
    if reply.is_error:
        raise RuntimeError(f"{name}: {reply.content[0].text}")
    texts = [json.loads(block.text) for block in reply.content if block.type == "text"]
    if texts and texts[0].get("error"):
        raise RuntimeError(f"{name}: {texts[0]['error']}")
    images = [
        base64.b64decode(block.data, validate=True)
        for block in reply.content
        if block.type == "image"
    ]
    for image in images:
        with Image.open(io.BytesIO(image)) as frame:
            assert frame.format == "JPEG" and min(frame.size) > 0
            frame.verify()
    return (texts[0] if texts else {}), images


async def exercise(server, video, work):
    vid = video["id"]
    url = "https://www.youtube.com/watch?v=" + vid
    tic = time.monotonic()
    async with Client(server, read_timeout_seconds=900) as client:
        tools = {t.name for t in (await client.list_tools()).tools}
        assert {"get_storyboard", "get_frame_image", "find_moments_tool"} <= tools
        processed, _ = await call(client, "process_video_tool", {"url": url})
        assert processed["video_id"] == vid
        transcript, _ = await call(client, "get_transcript", {"video_id": vid})
        assert transcript["transcript"].strip()
        scenes, _ = await call(client, "get_scenes", {"video_id": vid})
        assert scenes["scene_count"] > 0
        passages = [
            s
            for s in scenes["scenes"]
            if re.search(r"[^\W\d_]{4,}", s.get("transcript_text", ""))
        ]
        assert passages, "No searchable transcript passages"
        selector = int.from_bytes(hashlib.sha256(vid.encode()).digest()[:4], "big")
        scene = passages[selector % len(passages)]
        query = max(re.findall(r"[^\W\d_]{4,}", scene["transcript_text"]), key=len)
        hits, _ = await call(
            client, "find_moments_tool", {"video_id": vid, "query": query}
        )
        assert hits["results"], f"No search result for {query!r}"
        hit = next(
            (h for h in hits["results"] if h["scene_id"] == scene["scene_id"]),
            hits["results"][0],
        )
        arguments = hit["get_frame_image"]
        assert arguments == {
            "video_id_or_url": vid,
            "timestamp": hit["evidence_timestamp"],
        }
        assert hit["start_time"] <= arguments["timestamp"] < hit["end_time"]
        _, image = await call(client, "get_frame_image", arguments)
        assert len(image) == 1
        # Probe a second, reproducible interior interval independently from the search hit.
        start = round((video["duration"] - 8) * (0.1 + 0.8 * selector / 2**32), 3)
        board, sheets = await call(
            client,
            "get_storyboard",
            {"video_id_or_url": vid, "start": start, "end": start + 6, "max_frames": 3},
        )
        assert len(sheets) == 1 and board["sampled"] == 3 and len(board["tiles"]) == 3
        timestamps = [tile["timestamp"] for tile in board["tiles"]]
        assert timestamps == sorted(set(timestamps)) and all(
            start <= t < start + 6 for t in timestamps
        )
        args = board["tiles"][1]["frame_arguments"]
        assert args["video_id_or_url"] == vid and args["timestamp"] == timestamps[1]
        _, crop = await call(
            client, "get_frame_image", {**args, "crop": [0.25, 0.25, 0.75, 0.75]}
        )
        assert len(crop) == 1
        for label, payload in (
            ("frame", image[0]),
            ("storyboard", sheets[0]),
            ("crop", crop[0]),
        ):
            (work / f"{label}.jpg").write_bytes(payload)
    async with Client(server, read_timeout_seconds=120) as client:
        cached, _ = await call(client, "get_transcript", {"video_id": vid})
        assert cached["transcript"] == transcript["transcript"]
    return {
        "video_id": vid,
        "url": url,
        "status": "passed",
        "scene_count": scenes["scene_count"],
        "query": query,
        "hit_timestamp": arguments["timestamp"],
        "evidence_source": hit["evidence_source"],
        "tiles": timestamps,
        "bytes": {
            "frame": len(image[0]),
            "storyboard": len(sheets[0]),
            "crop": len(crop[0]),
        },
        "elapsed_seconds": round(time.monotonic() - tic, 2),
    }


async def main(args):
    sample = json.loads(args.sample.read_text())["sample"]
    assert len({v["id"] for v in sample}) == len(sample)
    gate = asyncio.Semaphore(args.jobs)

    async def run(video):
        async with gate:
            work = args.output / video["id"]
            work.mkdir(parents=True, exist_ok=True)
            receipt = work / "result.json"
            if args.resume and receipt.exists():
                prior = json.loads(receipt.read_text())
                if prior["status"] == "passed" and "evidence_source" in prior:
                    return prior
            server = StdioServerParameters(
                command=str(
                    Path(sys.executable).with_name(
                        "claudetube-mcp.exe" if os.name == "nt" else "claudetube-mcp"
                    )
                ),
                env={
                    **os.environ,
                    "CLAUDETUBE_ROOT": str(work / "server"),
                    "CLAUDETUBE_CACHE_DIR": str(work / "cache"),
                },
            )
            print("START", video["id"], flush=True)
            try:
                result = await exercise(server, video, work)
            except Exception as exc:
                result = {
                    "video_id": video["id"],
                    "status": "failed",
                    "error": repr(exc),
                }
            receipt.write_text(json.dumps(result, indent=2) + "\n")
            print(
                result["status"].upper(),
                video["id"],
                result.get("error", ""),
                flush=True,
            )
            return result

    results = await asyncio.gather(*(run(v) for v in sample))
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(r["status"] != "passed" for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse passing receipts in this output directory.",
    )
    raise SystemExit(asyncio.run(main(parser.parse_args())))
