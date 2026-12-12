"""Verify that the tile metadata maps back to source pixels across aspect ratios."""

import io
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from claudetube.operations.storyboard import cropped_frame, storyboard


def test_portrait_tiles_retain_replayable_timestamps_after_dedup(tmp_path):
    cache = Mock()
    cache.get_state.return_value.duration = 4
    cache.get_cache_dir.return_value = tmp_path
    colors = ["red", "red", "blue", "red"]
    frames = [Image.new("RGB", (100, 200), c) for c in colors]
    with patch("claudetube.operations.storyboard._capture", return_value=frames):
        image, data = storyboard(cache, "clip", 0, 4, 4, True)
    assert [t["timestamp"] for t in data["tiles"]] == [0, 2, 3]
    with Image.open(io.BytesIO(image)) as sheet:
        for tile in data["tiles"]:
            box = tile["image_box"]
            assert sheet.crop(box).size == (90, 180)
            assert tile["frame_arguments"] == {
                "video_id_or_url": "clip",
                "timestamp": tile["timestamp"],
            }


@pytest.mark.parametrize(
    "crop", [(0, 0, 0, 1), (0, -0.01, 1, 1), (float("nan"), 0, 1, 1)]
)
def test_invalid_source_crop_fails_before_capture(crop):
    with patch("claudetube.operations.storyboard._capture") as capture:
        with pytest.raises(ValueError, match="normalized"):
            cropped_frame(Mock(), "clip", 1, crop)
        capture.assert_not_called()
