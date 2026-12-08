"""
claudetube.providers.google.client - GoogleProvider implementation.

Uses the asynchronous Google Gen AI SDK for vision, video, and text reasoning.

Example:
    >>> provider = GoogleProvider()
    >>> result = await provider.analyze_images(
    ...     [Path("frame.jpg")],
    ...     prompt="Describe this scene",
    ... )
    >>> print(result)
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any

from claudetube.providers.base import Provider, Reasoner, VideoAnalyzer, VisionAnalyzer
from claudetube.providers.capabilities import PROVIDER_INFO, ProviderInfo

if TYPE_CHECKING:
    from pathlib import Path

# Default model for all tasks
DEFAULT_MODEL = "gemini-3.8-flash"


class GoogleProvider(Provider, VisionAnalyzer, VideoAnalyzer, Reasoner):
    """Google Gemini provider for vision, video analysis, and reasoning.

    Supports:
    - Image analysis via Gemini vision (PIL-based image loading)
    - Native video analysis via File API upload (up to 2GB)
    - Text reasoning/chat completion
    - Structured output via response_schema with Pydantic models

    Args:
        model: Model identifier. Defaults to "gemini-3.8-flash".
        api_key: Google API key. Defaults to GOOGLE_API_KEY env var.
        max_tokens: Default max output tokens for responses.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        max_tokens: int = 1024,
    ):
        self._model = model
        self._api_key = api_key
        self._max_tokens = max_tokens

    @property
    def info(self) -> ProviderInfo:
        return PROVIDER_INFO["google"]

    def _resolve_api_key(self) -> str | None:
        """Resolve API key from init arg or environment."""
        return self._api_key or os.environ.get("GOOGLE_API_KEY")

    def is_available(self) -> bool:
        """Check if the google-genai SDK is installed and API key is set."""
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return False
        return self._resolve_api_key() is not None

    def _get_client(self) -> Any:
        from google import genai

        key = self._resolve_api_key()
        if not key:
            raise ValueError("GOOGLE_API_KEY not set")
        return genai.Client(api_key=key).aio

    async def _generate(
        self,
        client: Any,
        contents: list,
        schema: type | None,
        model: str,
        max_tokens: int,
        system_instruction: str = "",
    ) -> str | dict:
        config: dict[str, Any] = {"max_output_tokens": max_tokens}
        if schema:
            config.update(response_mime_type="application/json", response_schema=schema)
        if system_instruction:
            config["system_instruction"] = system_instruction
        response = await client.models.generate_content(
            model=model, contents=contents, config=config
        )
        if response.text is None:
            raise RuntimeError("Gemini returned no text")
        return json.loads(response.text) if schema else response.text

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format seconds as MM:SS.

        Args:
            seconds: Time in seconds.

        Returns:
            Formatted time string (e.g., "02:30").
        """
        m, s = divmod(int(seconds), 60)
        return f"{m:02d}:{s:02d}"

    async def analyze_images(
        self,
        images: list[Path],
        prompt: str,
        schema: type | None = None,
        **kwargs,
    ) -> str | dict:
        """Analyze images using Gemini vision.

        Uses PIL Image.open() to load images, which Gemini accepts natively.

        Args:
            images: List of image file paths.
            prompt: Question or instruction about the images.
            schema: Optional Pydantic model for structured output via response_schema.
            **kwargs: Additional options:
                model (str): Override the default model.
                max_tokens (int): Override default max tokens.

        Returns:
            str if no schema, dict if schema provided.

        Raises:
            FileNotFoundError: If any image file doesn't exist.
        """
        from contextlib import ExitStack

        from PIL import Image

        with ExitStack() as files:
            contents: list[Any] = []
            for image in images:
                if not image.is_file():
                    raise FileNotFoundError(f"Image file not found: {image}")
                contents.append(files.enter_context(Image.open(image)))
            contents.append(prompt)
            async with self._get_client() as client:
                return await self._generate(
                    client,
                    contents,
                    schema,
                    kwargs.get("model", self._model),
                    kwargs.get("max_tokens", self._max_tokens),
                )

    async def analyze_video(
        self,
        video: Path,
        prompt: str,
        schema: type | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        **kwargs,
    ) -> str | dict:
        """Analyze video using Gemini native video understanding.

        Uploads the video to the File API, waits for processing, then
        sends the video reference with the prompt. Time ranges are
        included in the prompt text.

        Args:
            video: Path to video file (mp4, webm, etc.).
            prompt: Question or instruction about the video.
            schema: Optional Pydantic model for structured output via response_schema.
            start_time: Optional start time in seconds to analyze from.
            end_time: Optional end time in seconds to analyze until.
            **kwargs: Additional options:
                model (str): Override the default model.
                max_tokens (int): Override default max tokens.

        Returns:
            str if no schema, dict if schema provided.

        Raises:
            FileNotFoundError: If video file doesn't exist.
            RuntimeError: If video processing fails on File API.
            ValueError: If start_time > end_time.
        """
        model_name = kwargs.pop("model", self._model)
        max_tokens = kwargs.pop("max_tokens", self._max_tokens)

        if start_time is not None and end_time is not None and start_time > end_time:
            raise ValueError(
                f"start_time ({start_time}) must be <= end_time ({end_time})"
            )

        if not video.is_file():
            raise FileNotFoundError(f"Video file not found: {video}")

        # Build prompt with optional time specification
        final_prompt = prompt
        if start_time is not None or end_time is not None:
            time_spec = ""
            if start_time is not None:
                time_spec += f"Starting from {self._format_time(start_time)}. "
            if end_time is not None:
                time_spec += f"Until {self._format_time(end_time)}. "
            final_prompt = time_spec + prompt

        async with self._get_client() as client:
            uploaded = await client.files.upload(file=video)
            try:
                async with asyncio.timeout(600):
                    while uploaded.state is None or uploaded.state.name == "PROCESSING":
                        await asyncio.sleep(2)
                        uploaded = await client.files.get(name=uploaded.name)
                if uploaded.state.name != "ACTIVE":
                    raise RuntimeError(
                        f"Video processing failed with state: {uploaded.state.name}"
                    )
                return await self._generate(
                    client, [uploaded, final_prompt], schema, model_name, max_tokens
                )
            finally:
                await client.files.delete(name=uploaded.name)

    async def reason(
        self,
        messages: list[dict],
        schema: type | None = None,
        **kwargs,
    ) -> str | dict:
        """Generate text response using Gemini chat.

        Converts standard message format to Gemini's role convention
        ("user"/"model" instead of "user"/"assistant"). System messages
        are passed as a system instruction.

        Args:
            messages: List of message dicts with "role" and "content" keys.
                Roles: "system", "user", "assistant".
            schema: Optional Pydantic model for structured output via response_schema.
            **kwargs: Additional options:
                model (str): Override the default model.
                max_tokens (int): Override default max tokens.

        Returns:
            str if no schema, dict if schema provided.
        """
        model_name = kwargs.pop("model", self._model)
        max_tokens = kwargs.pop("max_tokens", self._max_tokens)

        system_parts = [
            msg["content"] for msg in messages if msg.get("role") == "system"
        ]
        contents = [
            {
                "role": "model" if msg.get("role") == "assistant" else "user",
                "parts": [{"text": msg["content"]}],
            }
            for msg in messages
            if msg.get("role") != "system"
        ]
        async with self._get_client() as client:
            return await self._generate(
                client,
                contents,
                schema,
                model_name,
                max_tokens,
                "\n".join(system_parts),
            )
