"""Create timestamped visual evidence using FFmpeg and Pillow."""

from __future__ import annotations

import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from PIL import Image, ImageChops, ImageDraw, ImageOps, ImageStat

from claudetube.cache.scenes import load_scenes_data
from claudetube.operations.download import download_video_segment
from claudetube.tools.ffmpeg import FFmpegTool

if TYPE_CHECKING:
    from claudetube.cache.manager import CacheManager


Crop = tuple[float, float, float, float]


def _capture(
    cache: CacheManager, video_id: str, timestamps: list[float], native: bool
) -> list[Image.Image]:
    state = cache.get_state(video_id)
    if not state:
        raise ValueError("Process the video before requesting frames.")
    if any(
        not math.isfinite(t) or t < 0 or (state.duration and t >= state.duration)
        for t in timestamps
    ):
        raise ValueError("Frame timestamps must be within the video.")
    local = cache.get_video_path(video_id)
    frames = []
    ffmpeg = FFmpegTool()
    with TemporaryDirectory(prefix="claudetube-frames-") as work:
        folder = Path(work)
        segment_end = -1.0
        for i, timestamp in enumerate(timestamps):
            if local:
                source, offset = local, 0.0
            elif not state.url or state.source_type == "local":
                raise FileNotFoundError("The cached video source is unavailable.")
            elif timestamp >= segment_end:
                # Short ranges share a download. Widely separated samples seek independently.
                offset = max(0.0, timestamp - 2.0)
                last = max(t for t in timestamps if timestamp <= t <= timestamp + 12)
                segment_end = last + 1
                source = folder / f"segment-{i}.mp4"
                if not download_video_segment(
                    state.url,
                    source,
                    offset,
                    segment_end + 1,
                    quality_sort="res" if native else "res:360",
                ):
                    raise ValueError(f"Could not retrieve video at {timestamp:g}s.")
            jpeg = ffmpeg.extract_frame(
                source,
                folder / f"frame-{i}.jpg",
                timestamp - offset,
                width=None if native else 320,
                jpeg_quality=2,
            )
            if not jpeg or not jpeg.stat().st_size:
                raise ValueError(f"No frame available at {timestamp:g}s.")
            with Image.open(jpeg) as frame:
                frames.append(frame.convert("RGB"))
    return frames


def _jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def cropped_frame(
    cache: CacheManager, video_id: str, timestamp: float, crop: Crop
) -> bytes:
    left, top, right, bottom = crop
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError(
            "Crop requires normalized [left, top, right, bottom] with positive area inside the frame."
        )
    (frame,) = _capture(cache, video_id, [timestamp], native=True)
    w, h = frame.size
    box = (
        math.floor(left * w),
        math.floor(top * h),
        math.ceil(right * w),
        math.ceil(bottom * h),
    )
    return _jpeg(frame.crop(box))


def storyboard(
    cache: CacheManager,
    video_id: str,
    start: float,
    end: float | None,
    max_frames: int,
    deduplicate: bool,
) -> tuple[bytes, dict]:
    state = cache.get_state(video_id)
    if not state:
        raise ValueError("Process the video before requesting a storyboard.")
    end = state.duration if end is None else end
    if not 1 <= max_frames <= 12:
        raise ValueError("max_frames must be between 1 and 12.")
    if end is None or not (
        math.isfinite(start) and math.isfinite(end) and 0 <= start < end
    ):
        raise ValueError("Supply a finite time range with 0 <= start < end.")
    if state.duration and end > state.duration:
        raise ValueError("The requested range exceeds the video duration.")

    timestamps = [start + (end - start) * i / max_frames for i in range(max_frames)]
    scenes = load_scenes_data(cache.get_cache_dir(video_id))
    if scenes:
        # Choose a representative scene midpoint inside each time bucket, when available.
        centers = sorted((s.start_time + s.end_time) / 2 for s in scenes.scenes)
        for i, t in enumerate(timestamps):
            limit = start + (end - start) * (i + 1) / max_frames
            candidates = [center for center in centers if t <= center < limit]
            if candidates:
                timestamps[i] = min(
                    candidates, key=lambda center: abs(center - (t + limit) / 2)
                )

    frames = _capture(cache, video_id, timestamps, native=False)
    kept = []
    previous = None
    for t, frame in zip(timestamps, frames, strict=True):
        small = frame.resize((16, 16), Image.Resampling.BOX)
        if deduplicate and previous is not None:
            difference = ImageStat.Stat(ImageChops.difference(previous, small)).mean
            if sum(difference) / len(difference) < 3:
                continue
        previous = small
        kept.append((t, frame))

    columns = min(3, len(kept))
    tile_w, tile_h = 320, 180
    sheet = Image.new(
        "RGB",
        (columns * tile_w, math.ceil(len(kept) / columns) * (tile_h + 24)),
        "#141414",
    )
    draw = ImageDraw.Draw(sheet)
    evidence = []
    for i, (t, frame) in enumerate(kept):
        x, y = i % columns * tile_w, i // columns * (tile_h + 24)
        thumbnail = ImageOps.contain(frame, (tile_w, tile_h))
        left = x + (tile_w - thumbnail.width) // 2
        top = y + (tile_h - thumbnail.height) // 2
        sheet.paste(thumbnail, (left, top))
        millis = round(t * 1000)
        label = f"{millis // 60000:02d}:{millis // 1000 % 60:02d}.{millis % 1000:03d}"
        draw.text((x + 5, y + tile_h + 3), label, fill="white")
        evidence.append(
            {
                "tile": i + 1,
                "timestamp": t,
                "label": label,
                "image_box": [
                    left,
                    top,
                    left + thumbnail.width,
                    top + thumbnail.height,
                ],
                "frame_arguments": {"video_id_or_url": video_id, "timestamp": t},
            }
        )
    return _jpeg(sheet), {
        "video_id": video_id,
        "sampled": len(frames),
        "tiles": evidence,
    }
