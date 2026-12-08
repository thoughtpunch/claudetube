"""Tests for streaming transcription protocol and DeepgramProvider streaming."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claudetube.providers.base import StreamingTranscriber
from claudetube.providers.deepgram.client import DeepgramProvider
from claudetube.providers.types import (
    StreamingEventType,
    StreamingTranscriptionEvent,
    TranscriptionSegment,
)


class TestStreamingTranscriptionEvent:
    """Tests for StreamingTranscriptionEvent dataclass."""

    def test_partial_event(self):
        segment = TranscriptionSegment(start=0.0, end=1.5, text="hello")
        event = StreamingTranscriptionEvent(
            event_type=StreamingEventType.PARTIAL,
            segment=segment,
            is_final=False,
        )
        assert event.event_type == StreamingEventType.PARTIAL
        assert event.segment is not None
        assert event.segment.text == "hello"
        assert event.is_final is False
        assert event.accumulated_text == ""

    def test_final_event(self):
        segment = TranscriptionSegment(start=0.0, end=1.5, text="hello world")
        event = StreamingTranscriptionEvent(
            event_type=StreamingEventType.FINAL,
            segment=segment,
            is_final=True,
            accumulated_text="hello world",
        )
        assert event.event_type == StreamingEventType.FINAL
        assert event.is_final is True
        assert event.accumulated_text == "hello world"

    def test_complete_event(self):
        event = StreamingTranscriptionEvent(
            event_type=StreamingEventType.COMPLETE,
            accumulated_text="full transcript here",
        )
        assert event.event_type == StreamingEventType.COMPLETE
        assert event.segment is None
        assert event.accumulated_text == "full transcript here"

    def test_error_event(self):
        event = StreamingTranscriptionEvent(
            event_type=StreamingEventType.ERROR,
            error="Connection lost",
        )
        assert event.event_type == StreamingEventType.ERROR
        assert event.error == "Connection lost"
        assert event.segment is None


class TestStreamingEventType:
    """Tests for StreamingEventType enum."""

    def test_all_event_types_exist(self):
        assert StreamingEventType.PARTIAL
        assert StreamingEventType.FINAL
        assert StreamingEventType.COMPLETE
        assert StreamingEventType.ERROR

    def test_event_types_are_distinct(self):
        types = [
            StreamingEventType.PARTIAL,
            StreamingEventType.FINAL,
            StreamingEventType.COMPLETE,
            StreamingEventType.ERROR,
        ]
        assert len(set(types)) == 4


class TestStreamingTranscriberProtocol:
    """Tests for the StreamingTranscriber protocol."""

    def test_deepgram_implements_protocol(self):
        """DeepgramProvider should implement StreamingTranscriber."""
        provider = DeepgramProvider(api_key="test-key")
        assert isinstance(provider, StreamingTranscriber)

    def test_has_stream_transcribe_method(self):
        provider = DeepgramProvider(api_key="test-key")
        assert hasattr(provider, "stream_transcribe")
        assert callable(provider.stream_transcribe)


class TestDeepgramStreamTranscribe:
    """Tests for DeepgramProvider.stream_transcribe."""

    @pytest.mark.asyncio
    async def test_file_not_found_raises(self):
        provider = DeepgramProvider(api_key="test-key")
        with pytest.raises(FileNotFoundError):
            async for _ in provider.stream_transcribe(Path("/nonexistent/audio.mp3")):
                pass

    @pytest.mark.asyncio
    async def test_stream_yields_complete_event(self, tmp_path):
        """Streaming should yield at minimum a COMPLETE event."""
        audio_file = tmp_path / "test.mp3"
        audio_file.write_bytes(b"\x00" * 1024)

        provider = DeepgramProvider(api_key="test-key")

        connection = AsyncMock()
        client = MagicMock()
        client.listen.v1.connect.return_value.__aenter__.return_value = connection
        with patch.object(provider, "_get_client", return_value=client):
            events = [event async for event in provider.stream_transcribe(audio_file)]

        connection.send_media.assert_awaited_once_with(audio_file.read_bytes())
        connection.send_close_stream.assert_awaited_once_with()
        assert [event.event_type for event in events] == [StreamingEventType.COMPLETE]

    @pytest.mark.asyncio
    async def test_stream_connection_failure(self, tmp_path):
        audio = tmp_path / "test.mp3"
        audio.touch()
        provider = DeepgramProvider(api_key="test-key")
        client = MagicMock()
        client.listen.v1.connect.return_value.__aenter__.side_effect = OSError(
            "offline"
        )
        with patch.object(provider, "_get_client", return_value=client):
            events = [event async for event in provider.stream_transcribe(audio)]
        assert len(events) == 1
        assert events[0].event_type == StreamingEventType.ERROR
        assert events[0].error == "offline"

    @pytest.mark.asyncio
    async def test_stream_accumulates_text(self, tmp_path):
        audio_file = tmp_path / "test.mp3"
        audio_file.write_bytes(b"audio")
        provider = DeepgramProvider(api_key="test-key")
        result = MagicMock(type="Results", is_final=True, start=0.0, duration=1.5)
        result.channel.alternatives = [
            MagicMock(transcript="hello world", confidence=0.95)
        ]
        connection = AsyncMock()
        connection.__aiter__.return_value = [result]
        client = MagicMock()
        client.listen.v1.connect.return_value.__aenter__.return_value = connection
        with patch.object(provider, "_get_client", return_value=client):
            events = [event async for event in provider.stream_transcribe(audio_file)]

        final_events = [e for e in events if e.event_type == StreamingEventType.FINAL]
        complete_events = [
            e for e in events if e.event_type == StreamingEventType.COMPLETE
        ]

        assert len(final_events) >= 1
        assert final_events[0].segment is not None
        assert final_events[0].segment.text == "hello world"
        assert final_events[0].accumulated_text == "hello world"

        assert len(complete_events) == 1
        assert complete_events[0].accumulated_text == "hello world"


class TestStreamingTranscriberExports:
    """Tests for module exports."""

    def test_protocol_exported_from_base(self):
        from claudetube.providers.base import StreamingTranscriber

        assert StreamingTranscriber is not None

    def test_event_types_exported_from_types(self):
        from claudetube.providers.types import (
            StreamingEventType,
            StreamingTranscriptionEvent,
        )

        assert StreamingEventType is not None
        assert StreamingTranscriptionEvent is not None

    def test_streaming_event_type_in_all(self):
        from claudetube.providers import types

        assert "StreamingEventType" in types.__all__
        assert "StreamingTranscriptionEvent" in types.__all__

    def test_streaming_transcriber_in_all(self):
        from claudetube.providers import base

        assert "StreamingTranscriber" in base.__all__
