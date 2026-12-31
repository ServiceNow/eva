"""Tests for assistant/pipeline/krisp_stt.py — Krisp realtime STT message and turn handling."""

import json
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame

from eva.assistant.pipeline.krisp_stt import KrispSTTService, _words_to_text


def _transcript(words: list[str], is_final: bool) -> dict:
    return {"type": "transcript", "transcript": {"isFinal": is_final, "words": [{"text": w} for w in words]}}


@pytest.fixture
def service() -> KrispSTTService:
    svc = KrispSTTService(api_key="k", sample_rate=16000)
    svc.push_frame = AsyncMock()
    svc.start_processing_metrics = AsyncMock()
    svc.stop_processing_metrics = AsyncMock()
    return svc


def _pushed(service: KrispSTTService) -> list:
    return [call.args[0] for call in service.push_frame.call_args_list]


class TestWordsToText:
    def test_joins_words_and_strips(self):
        assert _words_to_text([{"text": " hello"}, {"text": " world"}]) == "hello world"

    def test_none_and_empty(self):
        assert _words_to_text(None) == ""
        assert _words_to_text([]) == ""


class TestTranscriptHandling:
    async def test_partial_emits_interim_with_accumulated_finals(self, service):
        await service._handle_message(_transcript([" I", " need"], is_final=True))
        await service._handle_message(_transcript([" a", " flight"], is_final=False))

        frames = _pushed(service)
        assert len(frames) == 1
        assert isinstance(frames[0], InterimTranscriptionFrame)
        assert frames[0].text == "I need a flight"

    async def test_flat_message_without_transcript_key(self, service):
        await service._handle_message({"type": "transcript", "isFinal": False, "words": [{"text": " hi"}]})

        assert _pushed(service)[0].text == "hi"

    async def test_final_clears_pending_partial(self, service):
        await service._handle_message(_transcript([" hello"], is_final=False))
        await service._handle_message(_transcript([" hello"], is_final=True))

        assert service._partial_text == ""
        assert service._final_parts == ["hello"]


class TestTurnFlush:
    async def test_requested_turn_flushes_finalized_transcription(self, service):
        await service._handle_message(_transcript([" book", " it"], is_final=True))
        service._turn_finalize_pending = True

        await service._handle_message({"type": "turn", "reason": "finalize"})

        frames = _pushed(service)
        assert len(frames) == 1
        assert isinstance(frames[0], TranscriptionFrame)
        assert frames[0].text == "book it"
        assert frames[0].finalized is True
        assert service._turn_finalize_pending is False
        assert service._final_parts == []
        service.stop_processing_metrics.assert_awaited_once()

    async def test_model_ended_turn_is_not_marked_finalized(self, service):
        await service._handle_message(_transcript([" yes"], is_final=True))

        await service._handle_message({"type": "turn", "reason": "model"})

        frame = _pushed(service)[0]
        assert frame.text == "yes"
        assert frame.finalized is False
        service.stop_processing_metrics.assert_not_awaited()

    async def test_trailing_partial_is_included(self, service):
        await service._handle_message(_transcript([" one"], is_final=True))
        await service._handle_message(_transcript([" two"], is_final=False))
        service.push_frame.reset_mock()

        await service._flush_turn()

        assert _pushed(service)[0].text == "one two"

    async def test_empty_turn_pushes_nothing(self, service):
        service._turn_finalize_pending = True

        await service._flush_turn()

        service.push_frame.assert_not_awaited()
        assert service._turn_finalize_pending is False


class TestFinalizeRequest:
    async def test_sends_finalize_when_ready(self, service):
        service._websocket = AsyncMock()
        service._ready = True
        service._start_finalize_timeout = lambda: None

        await service._request_finalize()

        service._websocket.send.assert_awaited_once_with(json.dumps({"type": "finalize"}))
        assert service._turn_finalize_pending is True

    async def test_noop_when_not_ready(self, service):
        service._websocket = AsyncMock()
        service._ready = False

        await service._request_finalize()

        service._websocket.send.assert_not_awaited()
        assert service._turn_finalize_pending is False


class TestServerErrors:
    async def test_error_message_raises(self, service):
        msg = {"type": "error", "error": {"code": "unauthorized", "status_code": 401, "message": "bad token"}}

        with pytest.raises(RuntimeError, match="unauthorized"):
            await service._handle_message(msg)

    async def test_receive_loop_propagates_handler_errors(self, service):
        error = json.dumps({"type": "error", "error": {"code": "quota", "message": "limit"}})
        service._websocket = _AsyncIter([error])

        with pytest.raises(RuntimeError, match="quota"):
            await service._receive_messages()

    async def test_receive_loop_skips_non_json_and_binary(self, service):
        service._handle_message = AsyncMock()
        service._websocket = _AsyncIter(["not json", b"binary"])

        await service._receive_messages()

        service._handle_message.assert_not_awaited()


class _AsyncIter:
    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)
