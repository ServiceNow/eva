"""Krisp realtime speech-to-text (``krisp-realtime-stt-agents-v1``) service implementation.

Protocol (https://developers-docs.krisp.ai/docs/realtime-stt-agents):
  - A long-lived *API key* is exchanged over HTTPS for a short-lived *session token*
    (``POST /v2/sdk/tokens/session``). The master key is never sent on the WebSocket.
  - The WebSocket (``wss://streaming.krisp.ai/stt``) is opened with
    ``Authorization: api-key <session-token>``. The first client message is a JSON handshake
    (model, sample rate, turn settings, ...); audio must not be sent before the server's ``ready``.
  - Audio is sent as raw binary PCM16 mono 16 kHz frames (80 ms multiples recommended).
  - Server messages: ``ready``, ``transcript`` (partial / ``isFinal``), ``turn``, ``end``, ``error``.

Finalization (VAD-driven, like AssemblyAI's ``vad_force_turn_endpoint``):
  - Final words are accumulated; partial words are surfaced as interim transcriptions.
  - On ``VADUserStoppedSpeakingFrame`` we send ``{"type": "finalize"}`` to end the current turn.
    Krisp answers with remaining finals, then a ``turn`` message; the ``turn`` message flushes
    the accumulated text as a finalized ``TranscriptionFrame``.
  - If Krisp ends a turn on its own (``reason`` ``model`` / ``timeout``), that also flushes.
  - A safety timeout flushes buffered text if a requested ``turn`` never arrives.
"""

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import websockets
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    AudioRawFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import WebsocketSTTService

from eva.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_WS_URL = "wss://streaming.krisp.ai/stt"
DEFAULT_TOKEN_URL = "https://api.developers.krisp.ai/v2/sdk/tokens/session"
DEFAULT_MODEL = "krisp-realtime-stt-agents-v1"
KRISP_SAMPLE_RATE = 16000  # the only input rate Krisp accepts

# Language hint codes accepted by Krisp (region suffixes / case are ignored by the server).
SUPPORTED_LANGUAGE_HINTS = frozenset({"en", "de", "es", "fr", "nl", "pt", "it", "ru", "hy", "zh"})

# Seconds to wait for the server's ``ready`` after sending the handshake.
_READY_TIMEOUT_SECS = 10.0
# Seconds after a requested finalize to wait for the ``turn`` message before flushing anyway.
_FINALIZE_TIMEOUT_SECS = 3.0


def current_time_ms() -> str:
    return str(int(round(time.time() * 1000)))


def _words_to_text(words: list[dict[str, Any]] | None) -> str:
    """Join Krisp ``words[]`` entries (each ``text`` carries its own leading space)."""
    return "".join(w.get("text", "") for w in words or []).strip()


class KrispSTTService(WebsocketSTTService):
    """Krisp realtime streaming STT (agents model) over WebSocket."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        url: str = DEFAULT_WS_URL,
        token_url: str = DEFAULT_TOKEN_URL,
        usage_type: str = "viva",
        token_ttl_minutes: int | None = None,
        sample_rate: int | None = None,
        language_hints: list[str] | None = None,
        vocabulary: list[str] | None = None,
        turn: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Initialize the Krisp STT service.

        Args:
            api_key: Krisp API key (master token); exchanged for a short-lived session token.
            model: Krisp STT model name.
            url: WebSocket endpoint.
            token_url: HTTPS endpoint that issues session tokens.
            usage_type: ``usage_type`` sent when creating the session token.
            token_ttl_minutes: Optional ``expiration_ttl`` (5-300 minutes) for the session token.
            sample_rate: Input audio rate; defaults to the pipeline rate. Audio is resampled to the
                16 kHz Krisp requires.
            language_hints: Optional language hint codes (restricts scripts, not language).
            vocabulary: Optional custom vocabulary terms.
            turn: Optional handshake ``turn`` settings (prediction, sensitivity, max_silence,
                silence_validation).
            **kwargs: Passed through to ``WebsocketSTTService``.
        """
        super().__init__(
            sample_rate=sample_rate,
            settings=STTSettings(model=model, language=None),
            **kwargs,
        )
        self._api_key = api_key
        self._krisp_model = model
        self._url = url
        self._token_url = token_url
        self._usage_type = usage_type
        self._token_ttl_minutes = token_ttl_minutes
        self._language_hints = language_hints
        self._vocabulary = vocabulary
        self._turn = turn

        self._resampler = create_stream_resampler()
        self._websocket = None
        self._receive_task: asyncio.Task | None = None
        self._ready = False
        self._ready_event = asyncio.Event()

        self._final_parts: list[str] = []
        self._partial_text = ""
        self._turn_finalize_pending = False
        self._finalize_timeout_task: asyncio.Task | None = None

    def can_generate_metrics(self) -> bool:
        return True

    # -- Lifecycle --

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    # -- Audio --

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if not self._websocket or not self._ready:
            yield None
            return
        try:
            if self.sample_rate != KRISP_SAMPLE_RATE:
                audio = await self._resampler.resample(audio, self.sample_rate, KRISP_SAMPLE_RATE)
            if audio:
                await self._websocket.send(audio)
        except Exception as e:
            logger.error(f"{self} failed to send audio: {e}")
        yield None

    async def process_audio_frame(self, frame: AudioRawFrame, direction: FrameDirection):
        if self._muted:
            return
        await super().process_audio_frame(frame, direction)

    # -- VAD-driven finalization --

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._request_finalize()

    async def _request_finalize(self):
        if not self._websocket or not self._ready:
            return
        self._turn_finalize_pending = True
        self.request_finalize()
        await self.start_processing_metrics()
        try:
            await self._websocket.send(json.dumps({"type": "finalize"}))
        except Exception as e:
            logger.error(f"{self} failed to send finalize: {e}")
        self._start_finalize_timeout()

    def _start_finalize_timeout(self):
        if self._finalize_timeout_task:
            self._finalize_timeout_task.cancel()
        self._finalize_timeout_task = self.create_task(self._finalize_timeout_handler())

    async def _cancel_finalize_timeout(self):
        task, self._finalize_timeout_task = self._finalize_timeout_task, None
        if task and task is not asyncio.current_task():
            await self.cancel_task(task)

    async def _finalize_timeout_handler(self):
        await asyncio.sleep(_FINALIZE_TIMEOUT_SECS)
        if self._turn_finalize_pending:
            logger.warning(f"{self} no turn message within {_FINALIZE_TIMEOUT_SECS}s of finalize — flushing")
            await self._flush_turn()

    # -- Connection management --

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))
            # Audio must not flow before Krisp's ``ready``; the receive task sets ``_ready``.
            try:
                await asyncio.wait_for(self._ready_event.wait(), timeout=_READY_TIMEOUT_SECS)
            except TimeoutError as e:
                raise RuntimeError(f"{self} timed out waiting for Krisp 'ready' message") from e

    async def _disconnect(self):
        await super()._disconnect()
        await self._cancel_finalize_timeout()

        if self._websocket and self._ready:
            try:
                await self._websocket.send(json.dumps({"type": "end_of_audio"}))
            except Exception as e:
                logger.debug(f"{self} error sending end_of_audio: {e}")

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()

    async def _create_session_token(self) -> str:
        """Exchange the API key for a short-lived session token."""
        body: dict[str, Any] = {"usage_type": self._usage_type}
        if self._token_ttl_minutes is not None:
            body["expiration_ttl"] = self._token_ttl_minutes
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                self._token_url,
                json=body,
                headers={"Authorization": f"api-key {self._api_key}", "Content-Type": "application/json"},
            )
            response.raise_for_status()
            return response.json()["data"]["session_key"]

    def _build_handshake(self) -> dict[str, Any]:
        handshake: dict[str, Any] = {
            "model": self._krisp_model,
            "sample_rate": KRISP_SAMPLE_RATE,
            "channels": 1,
            "audio_format": "pcm_s16le",
        }
        if self._language_hints:
            handshake["language_hints"] = self._language_hints
        if self._vocabulary:
            handshake["vocabulary"] = self._vocabulary
        if self._turn:
            handshake["turn"] = self._turn
        return handshake

    async def _connect_websocket(self):
        try:
            session_token = await self._create_session_token()
            self._ready = False
            self._ready_event.clear()
            logger.info(f"Connecting to {self._url}")
            self._websocket = await websockets.connect(
                self._url,
                additional_headers={"Authorization": f"api-key {session_token}"},
                max_size=None,
            )
            await self._websocket.send(json.dumps(self._build_handshake()))
            await self._call_event_handler("on_connected", self)
        except Exception as e:
            logger.error(f"{self} connection failed: {e}")
            raise

    async def _disconnect_websocket(self):
        self._ready = False
        self._ready_event.clear()
        if self._websocket:
            try:
                await self._websocket.close()
            except Exception as e:
                logger.debug(f"{self} error closing websocket: {e}")
            finally:
                self._websocket = None
                await self._call_event_handler("on_disconnected", self)

    # -- Message receiving --

    async def _receive_messages(self):
        if not self._websocket:
            return
        async for message in self._websocket:
            if isinstance(message, bytes):
                continue
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self} non-JSON message received")
                continue
            try:
                await self._handle_message(data)
            except Exception as e:
                logger.error(f"{self} error processing message {data.get('type')}: {e}")

    async def _handle_message(self, data: dict[str, Any]):
        msg_type = data.get("type")
        if msg_type == "ready":
            self._ready = True
            self._ready_event.set()
            logger.info(f"{self} ready (request_id={data.get('request_id')})")
        elif msg_type == "transcript":
            await self._handle_transcript(data)
        elif msg_type == "turn":
            logger.debug(f"{self} turn: reason={data.get('reason')} confidence={data.get('confidence')}")
            await self._flush_turn()
        elif msg_type == "error":
            err = data.get("error", {})
            logger.error(f"{self} server error {err.get('code')} ({err.get('status_code')}): {err.get('message')}")
            raise RuntimeError(f"Krisp STT error {err.get('code')}: {err.get('message')}")
        elif msg_type == "end":
            logger.debug(f"{self} end of session: {data.get('language')}")

    async def _handle_transcript(self, data: dict[str, Any]):
        # Krisp nests the payload under "transcript"; accept a flat message too.
        payload = data.get("transcript") or data
        text = _words_to_text(payload.get("words"))
        if payload.get("isFinal"):
            # Finals never change or repeat; the pending partial now covers only later words.
            if text:
                self._final_parts.append(text)
            self._partial_text = ""
            return

        self._partial_text = text  # each partial replaces the previous; [] clears it
        interim = " ".join(p for p in (*self._final_parts, self._partial_text) if p)
        if interim:
            await self.push_frame(InterimTranscriptionFrame(interim, self._user_id, current_time_ms(), language=None))

    async def _flush_turn(self):
        """Emit the accumulated final (+ any trailing partial) text as a finalized transcription."""
        text = " ".join(p for p in (*self._final_parts, self._partial_text) if p).strip()
        self._final_parts = []
        self._partial_text = ""
        was_requested = self._turn_finalize_pending
        self._turn_finalize_pending = False
        await self._cancel_finalize_timeout()

        if was_requested:
            self.confirm_finalize()
        if text:
            logger.info(f"{self} final transcript: {text}")
            await self.push_frame(
                TranscriptionFrame(text, self._user_id, current_time_ms(), language=None, finalized=was_requested)
            )
        if was_requested:
            await self.stop_processing_metrics()
