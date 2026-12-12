"""Compare single-frame and storyboard MCP calls against fixtures with known change times."""

import base64
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="fixture encoding requires FFmpeg"
)
SIZE = (960, 540)
# The same normalized region is used for the baseline images, sheet tiles and native crop.
REGION = (0.50, 0.25, 0.90, 0.55)


def crop_region(image):
    w, h = image.size
    return image.crop(
        tuple(round(v * n) for v, n in zip(REGION, (w, h, w, h), strict=True))
    )


def reference(fixture, changed):
    image = Image.new("RGB", SIZE, "#263444")
    draw = ImageDraw.Draw(image)
    draw.rectangle((32, 36, 925, 500), fill="#e9eef2")
    draw.text(
        (65, 80),
        "Application status",
        font=ImageFont.load_default(size=42),
        fill="#283448",
    )
    draw.rectangle((475, 130, 880, 300), fill="#ffffff")
    if fixture == "silent-ui":
        draw.rounded_rectangle(
            (515, 160, 830, 264), 20, fill="#1948ab" if changed else "#bdc6d4"
        )
        text = "ON" if changed else "OFF"
    elif fixture == "one-character":
        text = "x = 7" if changed else "x = 1"
    else:
        text = "RED" if changed else "WAIT"
    draw.text((565, 170), text, font=ImageFont.load_default(size=62), fill="#101010")
    return image


def make_clip(work, fixture):
    before, after = (reference(fixture, b) for b in (False, True))
    for i in range(6):
        (after if i >= 3 else before).save(work / f"{i}.png")
    path = work / f"{fixture}.mkv"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-framerate",
        "1",
        "-i",
        str(work / "%d.png"),
    ]
    if fixture == "conflicting-slide":
        # Spoken audio and its sidecar deliberately disagree with the visible slide.
        speech = (
            Path(__file__).resolve().parents[1] / "fixtures/evidence/status-green.flac"
        )
        cmd += ["-itsoffset", "3", "-i", str(speech), "-c:a", "flac"]
        path.with_suffix(".srt").write_text(
            "1\n00:00:03,000 --> 00:00:05,500\nThe status is green.\n"
        )
    subprocess.run([*cmd, "-c:v", "ffv1", "-pix_fmt", "bgr0", str(path)], check=True)
    return path, before, after


def changed(image, before, after, cropped=False):
    roi = image if cropped else crop_region(image)

    def distance(ref):
        expected = crop_region(ref).resize(roi.size)
        return sum(ImageStat.Stat(ImageChops.difference(roi, expected)).mean)

    return distance(after) < distance(before)


async def jpeg(client, name, args):
    result = await client.call_tool(name, args)
    assert not result.is_error, result.content
    images = [b for b in result.content if b.type == "image"]
    assert len(images) == 1 and images[0].mime_type == "image/jpeg"
    data = base64.b64decode(images[0].data, validate=True)
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB"), len(data), result


@pytest.mark.parametrize("fixture", ["silent-ui", "one-character", "conflicting-slide"])
async def test_evidence_workflows(tmp_path, fixture):
    path, before, after = make_clip(tmp_path, fixture)
    command = Path(sys.executable).with_name(
        "claudetube-mcp.exe" if os.name == "nt" else "claudetube-mcp"
    )
    params = StdioServerParameters(
        command=str(command), env={"CLAUDETUBE_ROOT": str(tmp_path / "root")}
    )
    async with Client(params, read_timeout_seconds=90) as client:
        processed = json.loads(
            (await client.call_tool("process_video_tool", {"url": str(path)}))
            .content[0]
            .text
        )
        assert "video_id" in processed, processed
        vid = processed["video_id"]
        if fixture == "conflicting-slide":
            assert "green" in processed["transcript"].lower()
        args = {"video_id_or_url": vid}
        baseline_bytes = 0
        for t in range(6):
            image, n, _ = await jpeg(
                client, "get_frame_image", {**args, "timestamp": t}
            )
            baseline_bytes += n
            if changed(image, before, after):
                break
        assert t == 3
        sheet, n, reply = await jpeg(
            client, "get_storyboard", {**args, "start": 0, "end": 6, "max_frames": 6}
        )
        meta = json.loads(next(b.text for b in reply.content if b.type == "text"))
        assert meta["sampled"] == len(meta["tiles"]) == 6
        selected = None
        for tile in meta["tiles"]:
            if changed(sheet.crop(tile["image_box"]), before, after):
                selected = tile
                break
        assert (
            selected and selected["timestamp"] == t and selected["label"] == "00:03.000"
        )
        crop, crop_bytes, _ = await jpeg(
            client, "get_frame_image", {**selected["frame_arguments"], "crop": REGION}
        )
        assert crop.size == crop_region(after).size and changed(
            crop, before, after, cropped=True
        )
        metrics = {
            "fixture": fixture,
            "baseline_timestamp": t,
            "storyboard_timestamp": selected["timestamp"],
            "baseline_calls": t + 1,
            "storyboard_calls": 2,
            "baseline_image_bytes": baseline_bytes,
            "storyboard_image_bytes": n + crop_bytes,
        }
        print("EVIDENCE_METRICS " + json.dumps(metrics))
        if fixture == "silent-ui":
            scenes = await client.call_tool("get_scenes", {"video_id": vid})
            assert json.loads(scenes.content[0].text)["scene_count"] >= 1
            entities = await client.call_tool(
                "extract_entities_tool",
                {"video_id": vid, "scene_id": 0, "provider": "host"},
            )
            delegated = json.loads(entities.content[0].text)
            assert delegated["requires_vision_analysis"] and delegated["images"]
            frame, _, _ = await jpeg(
                client, "get_frame_image", delegated["get_frame_image"]
            )
            assert changed(frame, before, after)
        if fixture == "one-character":
            for timestamp, expected in ((2.9, False), (3.0, True), (5.9, True)):
                frame, _, _ = await jpeg(
                    client, "get_frame_image", {**args, "timestamp": timestamp}
                )
                assert changed(frame, before, after) is expected
            _, _, dedup = await jpeg(
                client,
                "get_storyboard",
                {**args, "end": 3, "max_frames": 3, "deduplicate": True},
            )
            assert len(json.loads(dedup.content[0].text)["tiles"]) == 1
            for name, extra in (
                ("get_storyboard", {"max_frames": 13}),
                ("get_storyboard", {"end": 0}),
                ("get_frame_image", {"timestamp": -1}),
                (
                    "get_frame_image",
                    {"timestamp": 0, "quality": "typo", "crop": REGION},
                ),
                ("get_frame_image", {"timestamp": 0, "crop": [0.8, 0, 0.1, 1]}),
            ):
                assert (await client.call_tool(name, {**args, **extra})).is_error
