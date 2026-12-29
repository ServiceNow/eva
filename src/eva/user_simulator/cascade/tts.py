"""Streaming speech synthesis for the cascade caller, over one Cartesia WebSocket per call."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

import websockets

from eva.user_simulator.cascade.usage import UsageTracker
from eva.utils.logging import get_logger

logger = get_logger(__name__)

TTS_SAMPLE_RATE = 16000
"""Matches what BotToBotAudioBridge.output() expects."""

CARTESIA_WS_URL = "wss://api.cartesia.ai/tts/websocket"
CARTESIA_VERSION = "2025-11-04"

WS_OPEN_TIMEOUT_SECONDS = 6.0
"""One handshake attempt."""
WS_CONNECT_ATTEMPTS = 3
WS_RETRY_DELAY_SECONDS = 0.5
"""Between failed handshakes, and before reopening a dropped socket (so a socket closed as soon as it opens
cannot spin)."""
WS_PING_INTERVAL_SECONDS = 15.0
"""Pings keep the idle socket open through long agent turns, and find a dead one."""
WS_CLOSE_TIMEOUT_SECONDS = 2.0
CONTEXT_ATTEMPTS = 2
"""A context whose socket drops before any audio arrived is resent once on a new socket."""

STREAM_BUFFER_DELAY_MS = 320
"""Cartesia's ``max_buffer_delay_ms`` for text streamed into a context (``send``): the longest it holds text
waiting for enough context before it starts speaking. Its default (3000ms) waits for the sentence's closing
punctuation, which for a one-sentence barge-in reply is the whole reply: first audio came ~150ms after the
last delta. At 320ms first audio came 70-240ms sooner (en, es) with total duration within 2% of the whole-text
rendering and no pauses inside words; at 200ms and below the first cut added 360-600ms pauses mid-phrase, and
at 0 every delta was rendered alone. Text ending in sentence punctuation (".", "。", "।") still starts at once.
Sent on every input of the context, as the body is. Whole-text lines (``stream``) are complete at once and
do not send it."""

CALLER_SPEED = 1
"""Cartesia generation_config.speed for barge-ins (openers and replies); regular turns use the voice's
default. People speed up when they cut in, and it shortens pre-rendered openers. Fixed for now; promote
to config if it needs tuning."""


class TTSContext:
    """One line of caller speech: a Cartesia context, its text sent whole (``finish``) or as it is written.

    Text streamed in with ``send`` goes out with ``continue: true`` and is concatenated verbatim, so Cartesia
    decides where to start speaking (its own buffering, in any language, capped by ``max_buffer_delay_ms``);
    ``finish`` closes the input.
    ``audio`` yields sample-aligned PCM16 as it is generated. A socket that drops before any audio arrived
    is retried on a new one with all the text sent so far; after audio, it fails the line.
    """

    def __init__(self, tts: CartesiaTTS, body: dict[str, Any]) -> None:
        self._tts = tts
        self._body = body
        self._text = ""
        self._finished = False
        self._lock = asyncio.Lock()
        """Held while text is sent and while the context moves to a new socket, so no text is sent twice."""
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._ws: Any = None
        self._id: str | None = None
        self._done = False

    async def send(self, text: str) -> None:
        """Add text to the line; more follows."""
        if text:
            await self._send(text, more=True)

    async def finish(self, text: str = "") -> None:
        """Add the line's last text (possibly none) and close its input."""
        await self._send(text, more=False)

    async def audio(self) -> AsyncIterator[bytes]:
        """Yield the line's audio until Cartesia reports it done. Nothing is yielded for a line with no text."""
        yielded, carry, attempt = False, b"", 1
        try:
            while True:
                if self._id is None and self._finished and not self._text:
                    return
                event = await self._queue.get()
                if event is None:
                    return  # finished with no text
                if isinstance(event, BaseException):
                    if yielded or attempt >= CONTEXT_ATTEMPTS:
                        raise RuntimeError(f"Caller TTS connection lost: {event!r}") from event
                    attempt += 1
                    logger.info(f"Caller TTS socket dropped before audio ({event!r}); retrying")
                    await self._reopen()
                    continue
                kind = event.get("type")
                if kind == "error":
                    self._done = True
                    raise RuntimeError(f"Caller TTS failed: {event.get('message') or event}")
                if kind == "chunk" and event.get("data"):
                    data = base64.b64decode(event["data"])
                    self._tts.usage.add(
                        "tts", self._tts.model, audio_seconds_received=len(data) / (TTS_SAMPLE_RATE * 2)
                    )
                    pcm, carry = _align(carry + data)
                    if pcm:
                        yielded = True
                        yield pcm
                if kind == "done" or event.get("done"):
                    self._done = True
                    return
        finally:
            self.close()

    def close(self) -> None:
        """Stop the context: unregister it, and cancel whatever Cartesia has not started generating."""
        if self._id is not None:
            self._tts._unregister(self._id)
            if not self._done and self._ws is self._tts._ws:
                self._tts._spawn(_send_quietly(self._ws, {"context_id": self._id, "cancel": True}))
        self._done = True

    async def _send(self, text: str, *, more: bool) -> None:
        async with self._lock:
            if self._finished or self._done:
                return
            self._text += text
            self._finished = not more
            if self._id is None:
                if not self._text and not more:
                    self._queue.put_nowait(None)  # nothing to say: wake ``audio`` to return
                    return
                await self._attach()
            await self._send_input(text, more=more)

    async def _attach(self) -> None:
        self._ws = await self._tts._connection()
        self._id = uuid.uuid4().hex
        self._tts._register(self._id, self._queue, self._ws)

    async def _reopen(self) -> None:
        """Move the context to a new socket, resending all the text sent so far."""
        async with self._lock:
            if self._id is not None:
                self._tts._unregister(self._id)
            await self._attach()
            await self._send_input(self._text, more=not self._finished)

    async def _send_input(self, text: str, *, more: bool) -> None:
        try:
            await self._ws.send(
                json.dumps({**self._body, "transcript": text, "context_id": self._id, "continue": more})
            )
            self._tts.usage.add("tts", self._tts.model, characters=len(text))
        except websockets.ConnectionClosed as exc:
            # The reader fails this context too; either way ``audio`` retries with the text kept here.
            self._queue.put_nowait(exc)


class CartesiaTTS:
    """Renders caller text to 16kHz PCM16 over one Cartesia WebSocket per call.

    Each line is its own context on the socket (``context`` / ``stream``), so lines can render at once. The
    socket is kept alive with pings and reopened in the background as soon as it drops, so a handshake lands
    between lines rather than on one.
    """

    def __init__(
        self, model: str, *, language: str = "en", api_key: str | None = None, usage: UsageTracker | None = None
    ) -> None:
        self.model = model
        self.usage = usage or UsageTracker()
        self.language = language.split("-")[0]
        self._api_key = api_key or os.environ.get("CARTESIA_API_KEY", "")
        self._ws: Any = None
        """The open socket; None while (re)connecting or closed."""
        self._connecting: asyncio.Task[Any] | None = None
        self._reader: asyncio.Task[None] | None = None
        self._contexts: dict[str, tuple[asyncio.Queue[Any], Any]] = {}
        """Each context in flight: its event queue and the socket it was sent on."""
        self._background: set[asyncio.Task[None]] = set()
        self._closed = False

    def context(
        self,
        *,
        voice_id: str,
        speed: float | None = None,
        max_buffer_delay_ms: int | None = STREAM_BUFFER_DELAY_MS,
    ) -> TTSContext:
        """A new line, to be given text (``send`` / ``finish``) while its ``audio`` is read.

        ``max_buffer_delay_ms`` caps how long Cartesia holds streamed text back (None: Cartesia's default).
        """
        return TTSContext(self, _request_body(self.model, self.language, voice_id, speed, max_buffer_delay_ms))

    async def stream(self, text: str, *, voice_id: str, speed: float | None = None) -> AsyncIterator[bytes]:
        """Yield sample-aligned PCM16 chunks of ``text``, whole, as they are generated."""
        context = self.context(voice_id=voice_id, speed=speed, max_buffer_delay_ms=None)
        await context.finish(text)
        async for chunk in context.audio():
            yield chunk

    async def connect(self) -> None:
        """Open the socket now, so the first line pays no handshake."""
        await self._connection()

    async def close(self) -> None:
        self._closed = True
        if self._connecting is not None:
            self._connecting.cancel()
        ws, self._ws = self._ws, None
        if ws is not None:
            with suppress(Exception):
                await asyncio.wait_for(ws.close(), timeout=WS_CLOSE_TIMEOUT_SECONDS)
        if self._reader is not None:
            self._reader.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._reader

    def _register(self, context_id: str, queue: asyncio.Queue[Any], ws: Any) -> None:
        self._contexts[context_id] = (queue, ws)

    def _unregister(self, context_id: str) -> None:
        self._contexts.pop(context_id, None)

    async def _connection(self) -> Any:
        """The open socket, waiting for a (re)connect in flight or starting one."""
        if self._closed:
            raise RuntimeError("Caller TTS is closed")
        if self._ws is not None:
            return self._ws
        return await asyncio.shield(self._start_connecting())

    def _start_connecting(self, delay: float = 0.0) -> asyncio.Task[Any]:
        if self._connecting is None or self._connecting.done():
            self._connecting = asyncio.create_task(self._connect(delay))
            self._connecting.add_done_callback(_log_connect_failure)
        return self._connecting

    async def _connect(self, delay: float) -> Any:
        if delay:
            await asyncio.sleep(delay)
        for attempt in range(1, WS_CONNECT_ATTEMPTS + 1):
            try:
                # The API reference names cartesia_version without saying where it goes: sent as both, as the
                # Cartesia SDKs send the query parameter.
                ws = await websockets.connect(
                    f"{CARTESIA_WS_URL}?cartesia_version={CARTESIA_VERSION}",
                    additional_headers={"X-API-Key": self._api_key, "Cartesia-Version": CARTESIA_VERSION},
                    open_timeout=WS_OPEN_TIMEOUT_SECONDS,
                    ping_interval=WS_PING_INTERVAL_SECONDS,
                )
                break
            except (TimeoutError, OSError, websockets.InvalidHandshake) as exc:
                if attempt == WS_CONNECT_ATTEMPTS or self._closed:
                    raise
                logger.warning(f"Caller TTS socket failed to open ({exc!r}); retrying")
                await asyncio.sleep(WS_RETRY_DELAY_SECONDS)
        if self._closed:
            with suppress(Exception):
                await ws.close()
            raise RuntimeError("Caller TTS is closed")
        self._ws = ws
        self._reader = asyncio.create_task(self._read(ws))
        return ws

    async def _read(self, ws: Any) -> None:
        """Route every message to its context; when the socket drops, fail its contexts and reopen it."""
        reason: BaseException = ConnectionError("Caller TTS socket closed")
        try:
            async for raw in ws:
                event = json.loads(raw)
                entry = self._contexts.get(event.get("context_id", ""))
                if entry is not None:
                    entry[0].put_nowait(event)
                elif event.get("type") == "error":
                    logger.warning(f"Caller TTS error outside a context: {event}")
        except Exception as exc:
            reason = exc
        finally:
            if self._ws is ws:
                self._ws = None
            for queue, context_ws in list(self._contexts.values()):
                if context_ws is ws:
                    queue.put_nowait(reason)
            if not self._closed:
                logger.info(f"Caller TTS socket dropped ({reason!r}); reopening")
                self._start_connecting(delay=WS_RETRY_DELAY_SECONDS)

    def _spawn(self, coroutine: Any) -> None:
        """Run a fire-and-forget send, holding a reference so the task is not collected mid-send."""
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)


def _request_body(
    model: str, language: str, voice_id: str, speed: float | None, max_buffer_delay_ms: int | None = None
) -> dict[str, Any]:
    """The fields every input of a context repeats unchanged (Cartesia requires them to match)."""
    body: dict[str, Any] = {
        "model_id": model,
        "voice": {"mode": "id", "id": voice_id},
        "language": language,
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": TTS_SAMPLE_RATE},
    }
    if speed is not None:
        body["generation_config"] = {"speed": speed}
    if max_buffer_delay_ms is not None:
        body["max_buffer_delay_ms"] = max_buffer_delay_ms
    return body


async def _send_quietly(ws: Any, message: dict[str, Any]) -> None:
    with suppress(Exception):
        await ws.send(json.dumps(message))


def _log_connect_failure(task: asyncio.Task[Any]) -> None:
    """A background reopen that fails is logged here; the next line tries again and raises."""
    if not task.cancelled() and task.exception() is not None:
        logger.warning(f"Caller TTS socket could not be opened: {task.exception()!r}")


def _align(data: bytes) -> tuple[bytes, bytes]:
    """Split ``data`` into whole PCM16 samples and the odd trailing byte, if any.

    Chunk boundaries need not fall on samples; an odd split would shear PCM16.
    """
    cut = len(data) // 2 * 2
    return data[:cut], data[cut:]
