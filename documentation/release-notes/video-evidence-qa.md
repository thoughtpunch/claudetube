# Video evidence QA

## Controlled comparison

Three six-second local videos change visually at 00:03. The baseline requests one full frame per second until it sees the change. The storyboard workflow requests one six-tile image and one native crop of the selected tile. Both start from the same processed video. The comparison counts visual MCP calls and decoded JPEG bytes. It excludes shared setup, base64 overhead and model-specific tokenization.

| Fixture | Baseline / storyboard timestamp | Visual calls | Baseline JPEG bytes | Storyboard + crop JPEG bytes |
| --- | --- | ---: | ---: | ---: |
| Silent UI toggle | 00:03 / 00:03 | 4 → 2 | 74,672 | 54,254 |
| Code changes from `x = 1` to `x = 7` | 00:03 / 00:03 | 4 → 2 | 63,374 | 46,837 |
| Slide shows RED while narration says “The status is green” | 00:03 / 00:03 | 4 → 2 | 67,300 | 48,404 |

The test generates the visuals locally and compares the returned JPEG pixels with the known before/after images. The speech fixture was generated with eSpeak NG. Re-run the comparison with FFmpeg available using `pytest -q -s tests/integration/test_evidence_benchmark.py`. Encoded byte counts can vary by FFmpeg and JPEG encoder version.

## Live YouTube sample

The live runner accepts a [fixed sample manifest](youtube-evidence-sample.json). It records the eight channels searched, all 143 eligible IDs, the seed, and the 20 videos drawn. The draw can be reproduced with Python's `random.Random(seed).sample(eligible_ids, 20)`. The pool covers public educational videos with a known duration of one to twenty minutes. Each video gets its own server and cache. The runner checks transcript retrieval, scene segmentation, a search hit and its JPEG, a three-tile storyboard, a native crop, and cached transcript retrieval after restarting the server.

```sh
python scripts/qa_youtube_evidence.py documentation/release-notes/youtube-evidence-sample.json /tmp/claudetube-video-qa --jobs 3
```

The output directory holds each video's JPEGs and JSON receipt, plus an aggregate results file. To retry failed videos in that directory, use `--resume`.
