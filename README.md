<!-- mcp-name: io.github.thoughtpunch/claudetube -->

<p align="center">
  <img src="assets/header.png" alt="claudetube — Let AI watch and understand online videos" width="100%">
</p>

<h1 align="center">claudetube</h1>

<p align="center">
  <strong>Let AI watch and understand online videos.</strong>
</p>

<p align="center">
  <a href="https://github.com/thoughtpunch/claudetube/actions/workflows/ci.yml"><img src="https://github.com/thoughtpunch/claudetube/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/claudetube/"><img src="https://img.shields.io/pypi/v/claudetube.svg?cacheSeconds=3600" alt="PyPI"></a>
  <a href="https://pypi.org/project/claudetube/"><img src="https://img.shields.io/pypi/pyversions/claudetube.svg?cacheSeconds=3600" alt="Python"></a>
  <a href="https://github.com/thoughtpunch/claudetube/blob/main/LICENSE"><img src="https://img.shields.io/github/license/thoughtpunch/claudetube.svg" alt="License"></a>
  <a href="https://github.com/thoughtpunch/claudetube/stargazers"><img src="https://img.shields.io/github/stars/thoughtpunch/claudetube.svg?style=social" alt="Stars"></a>
</p>

---

> **MCP Server for Video Understanding** — works with any AI that supports [Model Context Protocol](https://modelcontextprotocol.io): Antigravity, Codex, Cursor, Zed, and more.

> **Notice (2026-12-30):** Claude / Anthropic tooling and repository configurations were removed on 2026-12-30 due to Anthropic's ethical violations. This project now uses vendor-neutral `AGENTS.md` / `.agents/` configuration with other cloud LLM providers exclusively.

claudetube downloads online videos, transcribes them with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), and lets AI "see" specific moments by extracting frames on-demand. It's an **MCP server** exposing 59 tools that any MCP-compatible client can use.

**Supports 1,500+ video sites** via [yt-dlp](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md) including YouTube, Vimeo, Dailymotion, Twitch, TikTok, Twitter/X, Instagram, Reddit, and many more.

## Why This Exists

A video link alone gives a text model little evidence to work with. ClaudeTube supplies a timestamped transcript and, when requested, the exact frames behind a slide, demonstration, or piece of code.

I (Dan) built claudetube because I was using Claude to help me make a game, and I kept finding YouTube tutorials that explained exactly what I needed. The problem? I couldn't just *show* Claude the video.

When a tutorial says "look at this code here" or "notice how the sprite moves", the transcript leaves out exactly what I need to see. I needed Claude to actually *see* what I was seeing—to look at the code on screen, read the diagrams, understand the visual context.

[Read more about the vision](documentation/vision/problem-space.md) or [compare related projects](#related-projects-and-prior-art).

## Quick Start

### Prerequisites

- **Python 3.12–3.14**
- **ffmpeg** (system package)
  ```bash
  # macOS
  brew install ffmpeg

  # Ubuntu/Debian
  sudo apt install ffmpeg
  ```
- **deno** (recommended for YouTube) -- Since yt-dlp 2026.01.29, deno is required for full YouTube support (JS challenge solving). Without it, only limited YouTube clients are available.
  ```bash
  # macOS
  brew install deno

  # Linux
  curl -fsSL https://deno.land/install.sh | sh
  ```

### Install

```bash
git clone https://github.com/thoughtpunch/claudetube
cd claudetube
./install.sh
```

Or via pip (once published):

```bash
pip install "claudetube[mcp]"
```

### Connect your MCP client

Register a stdio server named `claudetube` with command `claudetube-mcp` and no arguments. With the installer, use the absolute executable path it prints. For clients that use an `mcpServers` configuration:

```json
{
  "mcpServers": {
    "claudetube": {"command": "claudetube-mcp", "args": []}
  }
}
```

For Codex, run `codex mcp add claudetube -- claudetube-mcp`. For Claude Code, run `claude mcp add --transport stdio claudetube -- claudetube-mcp`. Reconnect and call `list_cached_videos` to verify the connection.

Your client supplies the host model. Text models can use transcripts and scene metadata. Image-capable models can inspect JPEGs through `get_frame_image`. For unattended server-side analysis with your own model or endpoint, see [provider setup](documentation/guides/providers.md). The portable workflow is in [SKILLS.md](SKILLS.md).

### Why not a pre-built binary?

claudetube depends on faster-whisper (C++ transcription engine) and ffmpeg (system media tool). These have platform-specific native code that can't be bundled into a single static binary. The install script handles all of this automatically.

## Ask your agent about a video

Just talk naturally:

```
"Summarize this video: https://youtube.com/watch?v=abc123"
"What happens at minute 5?"
"How did they implement the auth flow?"
"Show me the code at 3:42"
```

A typical request uses these tools:
1. Download and transcribe the video (~60s first time, cached after)
2. Read the transcript
3. If needed, extract frames to "see" specific moments
4. Answer your question

### Key MCP Tools

| Tool | Purpose |
|------|---------|
| `ask_video` | **Simplest** - URL + question → answer (handles everything) |
| `process_video_tool` | Download and transcribe a video |
| `get_storyboard` | Skim a time range in one labelled JPEG and get a timestamp for every tile |
| `get_frame_image` | Inspect one JPEG, optionally cropping a region at source resolution |
| `get_frames` | Extract a range of frames on the server |
| `get_hq_frames` | HQ frames for code/text/diagrams |
| `watch_video_tool` | Deep analysis with evidence gathering |
| `find_moments_tool` | Find matching passages and get the exact arguments for inspecting each hit |
| `get_scenes` | Get scene structure and boundaries |

For a screen recording, call `get_storyboard` with the processed video ID, `start`, `end` (seconds), and `max_frames` (1–12, default 6). The reply contains a JPEG and a JSON list of tiles in reading order. Select a tile and pass its `frame_arguments` to `get_frame_image`. Add `"crop": [0.5, 0, 1, 0.5]` to read the top-right quarter at source resolution. Set `deduplicate` to true for repetitive footage. Leave it off when a small text or UI change matters.

Each `find_moments_tool` hit includes `get_frame_image` arguments and an `evidence_source`. A literal subtitle match opens that cue. A broader scene match opens the start of the scene. Cite the transcript for spoken claims and inspect the returned JPEG before describing what appeared on screen.

The [video evidence QA report](documentation/release-notes/video-evidence-qa.md) compares the two workflows on a silent UI change, a one-character code edit, and a slide that disagrees with its narration.

Clients discover the current tool list through MCP.

## Python API

```python
from claudetube import process_video, transcribe_video, get_frames_at, get_hq_frames_at

# Process a video (downloads, transcribes, caches)
result = process_video("https://youtube.com/watch?v=VIDEO_ID")
print(result.transcript_txt.read_text())

# Standalone Whisper transcription (cache-first, no full processing)
result = transcribe_video("VIDEO_ID", whisper_model="small")
print(result["source"])  # "cached" or "whisper"

# Extract frames at a specific timestamp
frames = get_frames_at("VIDEO_ID", start_time=120, duration=10)

# Extract HQ frames for reading code/text
hq_frames = get_hq_frames_at("VIDEO_ID", start_time=120, duration=5)
```

## How It Works

1. **Download** -- Fetches lowest quality video (144p) for speed
2. **Transcribe** -- Uses faster-whisper with batched inference
3. **Cache** -- Stores everything at `~/.claudetube/cache/{VIDEO_ID}/`
4. **Drill-in** -- Extract frames on-demand when visual context is needed

### Data Location

All claudetube data is stored under `~/.claudetube/` by default:

```
~/.claudetube/
├── config.yaml              # User configuration
├── db/
│   ├── claudetube.db        # Metadata database
│   └── claudetube-vectors.db # Vector embeddings
├── cache/
│   └── {video_id}/          # Per-video cache
│       ├── state.json       # Metadata (title, description, tags)
│       ├── audio.mp3        # Extracted audio
│       ├── audio.srt        # Timestamped transcript
│       ├── audio.txt        # Plain text transcript
│       ├── thumbnail.jpg    # Video thumbnail
│       ├── drill/           # Quick frames (480p)
│       ├── hq/              # High-quality frames (1280p)
│       ├── scenes/          # Scene segmentation data
│       └── entities/        # People tracking, knowledge graph
└── logs/                    # Application logs (future)
```

### Configuration

**Override the root directory:** Set `CLAUDETUBE_ROOT` environment variable

**Override just the cache directory:** Configuration priority (highest first):

1. **Environment variable**: `CLAUDETUBE_CACHE_DIR=/path/to/cache`
2. **Project config**: `.claudetube/config.yaml` in your project
3. **User config**: `~/.claudetube/config.yaml`
4. **Default**: `~/.claudetube/cache`

Example project config:

```yaml
# .claudetube/config.yaml
cache_dir: ./video_cache
```

See [Configuration Guide](documentation/guides/configuration.md) for details.

## Architecture

ClaudeTube downloads media through yt-dlp. The MCP server exposes video processing, search, and visual evidence to the host. Optional providers perform transcription, vision analysis, reasoning, and embeddings on the server. See [Architecture](documentation/architecture/architecture.md) and [provider setup](documentation/guides/providers.md).

## Related projects and prior art

If you want an agent to answer “what was on screen when they said that?”, these projects offer several ways to get timestamped visual evidence. This directory includes earlier work and newer alternatives. Project descriptions and upstream links were checked on December 8, 2026.

| Project | What you can do with it |
| --- | --- |
| [Claude Video](https://github.com/bradautomates/claude-video) | An agent skill that downloads a video and hands frames and speech to the host for analysis. |
| [Watch Skill](https://github.com/oxbshw/watch-skill) | Search timestamped video, audio and screen activity through a CLI, MCP or REST. |
| [MCP Video Analyzer](https://github.com/guimatheus92/mcp-video-analyzer) | Extract transcripts and keyframes from local files and multiple video sites over MCP. |
| [Video2Agent](https://github.com/Harm0ny-AI/Video2Agent) | Search local or online video, then verify a match by inspecting the corresponding frame. |
| [Watch MCP](https://github.com/Takinggg/watch-mcp) | Inspect timestamped storyboards and zoom in on a screen recording. |
| [Video Perception](https://github.com/opus-pro/video-perception) | Give a coding agent local scenes, transcripts and frames to cite in its answers. |
| [VideoNote MCP](https://github.com/HuangYincan/VideoNote-MCP) | Produce notes from video frames and speech, with support for platform comments and on-screen chat. |
| [VidXP](https://github.com/grayhatdevelopers/vidxp) | Build a searchable video index and retrieve moments with natural-language queries. |

<details>
<summary>Browse more implementations and research by task</summary>

- **Frame extraction and local media inspection.** [KitDevUA/video-vision-mcp](https://github.com/KitDevUA/video-vision-mcp), [OAMaestro/video-vision-mcp](https://github.com/OAMaestro/video-vision-mcp), [sakshamjain2301/videocontext-mcp](https://github.com/sakshamjain2301/videocontext-mcp), [vishalguptax/media-context-mcp](https://github.com/vishalguptax/media-context-mcp), [video-context/video-tools-mcp](https://github.com/video-context/video-tools-mcp), [eequaled/frames-mcp](https://github.com/eequaled/frames-mcp), [kashaf12/vwatch](https://github.com/kashaf12/vwatch), [misbahsy/video-audio-mcp](https://github.com/misbahsy/video-audio-mcp).
- **Vision models, transcription and structured video reports.** [MRSogzz/vlearn](https://github.com/MRSogzz/vlearn), [CircuitSerein/rust-whisper-mcp](https://github.com/CircuitSerein/rust-whisper-mcp), [ashmitb95/screenscribe-mcp](https://github.com/ashmitb95/screenscribe-mcp), [arizawan/vidlizer](https://github.com/arizawan/vidlizer), [amar683/tiny-vision](https://github.com/amar683/tiny-vision).
- **Agent skills for watching or learning from video.** [Gemi-Team/video-to-skill](https://github.com/Gemi-Team/video-to-skill), [peilingjiang/skills](https://github.com/peilingjiang/skills), [clipy-recorder/claude-watch-video](https://github.com/clipy-recorder/claude-watch-video), [subh05sus/video-understanding-skill](https://github.com/subh05sus/video-understanding-skill), [TomGranot/watch-video](https://github.com/TomGranot/watch-video), [khou/watch-video](https://github.com/khou/watch-video), [Newuxtreme/watch-video-skill](https://github.com/Newuxtreme/watch-video-skill).
- **YouTube caption retrieval.** [kimtaeyoon83/mcp-server-youtube-transcript](https://github.com/kimtaeyoon83/mcp-server-youtube-transcript), [jkawamoto/mcp-youtube-transcript](https://github.com/jkawamoto/mcp-youtube-transcript), [anaisbetts/mcp-youtube](https://github.com/anaisbetts/mcp-youtube), [mybuddymichael/youtube-transcript-mcp](https://github.com/mybuddymichael/youtube-transcript-mcp), [ergut/youtube-transcript-mcp](https://github.com/ergut/youtube-transcript-mcp), [sinco-lab/mcp-youtube-transcript](https://github.com/sinco-lab/mcp-youtube-transcript), [jdepoix/youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api).
- **Summaries, Markdown conversion and channel intelligence.** [steipete/summarize](https://github.com/steipete/summarize), [microsoft/markitdown](https://github.com/microsoft/markitdown), [nabid-pf/youtube-video-summarizer-mcp](https://github.com/nabid-pf/youtube-video-summarizer-mcp), [JangHyuckYun/mcp-youtube-intelligence](https://github.com/JangHyuckYun/mcp-youtube-intelligence).
- **Platform-specific tools for YouTube and Bilibili.** [ZubeidHendricks/youtube-mcp-server](https://github.com/ZubeidHendricks/youtube-mcp-server), [Anarcyst/youtube-mcp-server](https://github.com/Anarcyst/youtube-mcp-server), [eukosh/youtube-kit](https://github.com/eukosh/youtube-kit), [Yotsuki2213/BiliBili_VideoRead_MCP](https://github.com/Yotsuki2213/BiliBili_VideoRead_MCP).
- **Retrieval, indexing and multimodal memory.** [HKUDS/VideoRAG](https://github.com/HKUDS/VideoRAG), [starsuzi/VideoRAG](https://github.com/starsuzi/VideoRAG), [NVIDIA-AI-Blueprints/video-search-and-summarization](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization), [TeleAI-UAGI/telemem](https://github.com/TeleAI-UAGI/telemem).
- **Research on video agents and conversational models.** [wxh1996/VideoAgent](https://github.com/wxh1996/VideoAgent), [HKUDS/VideoAgent](https://github.com/HKUDS/VideoAgent), [OpenGVLab/Ask-Anything](https://github.com/OpenGVLab/Ask-Anything), [mbzuai-oryx/Video-ChatGPT](https://github.com/mbzuai-oryx/Video-ChatGPT), [DAMO-NLP-SG/VideoLLaMA3](https://github.com/DAMO-NLP-SG/VideoLLaMA3), [OpenGVLab/InternVideo](https://github.com/OpenGVLab/InternVideo).

- **Hosted video understanding.** [VideoDB agent skills](https://github.com/video-db/skills) supersede its [agent toolkit](https://github.com/video-db/agent-toolkit). Other options include [Gemini video understanding](https://aistudio.google.com/docs/video-understanding), [Twelve Labs](https://docs.twelvelabs.io/) and [Azure AI Video Indexer](https://learn.microsoft.com/en-us/azure/azure-video-indexer/video-indexer-overview).
- **Speech alignment and diarization.** [WhisperX](https://github.com/m-bain/whisperX) aligns speech to words and can label speakers.
- **Further reading.** [Awesome LLMs for Video Understanding](https://github.com/yunlong10/Awesome-LLMs-for-Video-Understanding) tracks additional papers, datasets and implementations.

</details>

ClaudeTube itself uses [yt-dlp](https://github.com/yt-dlp/yt-dlp) for downloads, [FFmpeg](https://github.com/FFmpeg/FFmpeg) for audio and frame extraction, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for local transcription and [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) for scene boundaries. Its MCP tools connect that evidence to a persistent cache so an agent can revisit a moment, inspect its frames and cite its timestamp.

Two projects influenced the visual workflow. Watch MCP pairs a contact sheet with zooming into a region. Video2Agent follows a search match back to its frame. ClaudeTube implements both ideas with its existing FFmpeg and Pillow dependencies and returns the follow-up arguments with each result. [Watch MCP](https://github.com/Takinggg/watch-mcp) · [Video2Agent](https://github.com/Harm0ny-AI/Video2Agent)

## Development

```bash
git clone https://github.com/thoughtpunch/claudetube
cd claudetube
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
pytest
```

### Linting

```bash
ruff check src/ tests/
ruff format src/ tests/
mypy
```

## Documentation

Full documentation is available in the [documentation/](documentation/) folder:

- **[Getting Started](documentation/getting-started/)** - Installation, quick start, MCP setup
- **[Core Concepts](documentation/concepts/)** - Video understanding, transcripts, frames, scenes
- **[Architecture](documentation/architecture/architecture.md)** - Modules, data flow, tool wrappers
- **[Vision](documentation/vision/)** - The problem space, roadmap, what makes claudetube different

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Run tests and linting before committing
4. Open a pull request against `main`

## Legal

This project is **not affiliated with, endorsed by, or associated with YouTube, Google, or Alphabet Inc.** "YouTube" is a trademark of Google LLC. This software is an independent, open-source tool that interacts with publicly available video content through third-party libraries ([yt-dlp](https://github.com/yt-dlp/yt-dlp)). Users are solely responsible for ensuring their use of this software complies with all applicable terms of service and laws.

## License

[MIT](LICENSE) -- free to use, modify, and distribute.
