---
name: claudetube
description: Analyze an online video or local media file with the ClaudeTube MCP server. Use for timestamped summaries, finding spoken passages, or examining a specific frame, slide, diagram, or on-screen code.
---

Call `process_video_tool` with the URL or a local path accessible to the server. Keep the returned `video_id` for subsequent calls. Cached media can be reopened by ID after the client restarts.

- **Spoken content.** Use the returned transcript or request `get_transcript` if truncated. Use `find_moments_tool` to locate relevant passages. Each hit includes arguments for `get_frame_image`. Cite a timestamp and say whether the evidence was spoken or visible.
- **Skim a video.** Request `get_storyboard` for a time range. Match a labelled tile to its JSON `frame_arguments` and inspect it. Optional deduplication can hide subtle UI edits.
- **Visual evidence.** Call `get_frame_image` with `video_id_or_url` and a timestamp in seconds. The result includes a JPEG over MCP, so the agent can inspect it even when it cannot read the server's filesystem. Use `quality: "high"` for a full frame, or pass `crop: [left, top, right, bottom]` with normalized coordinates to read a region at source resolution. A text-only model can use transcripts and cached descriptions or request `describe_moment` from a configured vision provider.
- **Delegated analysis.** If a tool returns `requires_host_analysis` or `requires_vision_analysis`, the current host model is being asked to do the analysis. When entity extraction supplies `get_frame_image` arguments, call that tool to receive a representative JPEG directly. Answer the supplied prompt and distinguish spoken content from what you observed in images.
- **Provider selection.** Use the model the user selected in their client. `list_providers_tool` reports optional server-side providers and capability preferences. Processing and inspecting a video through the host does not require a separate provider API key.
