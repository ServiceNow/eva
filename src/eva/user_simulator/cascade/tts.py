"""Streaming speech synthesis for the cascade caller."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any, Literal

import httpx
import websockets

from eva.utils.logging import get_logger

logger = get_logger(__name__)

TTS_SAMPLE_RATE = 16000
"""Matches what BotToBotAudioBridge.output() expects."""

CARTESIA_SSE_URL = "https://api.cartesia.ai/tts/sse"
CARTESIA_WS_URL = "wss://api.cartesia.ai/tts/websocket"
CARTESIA_VERSION = "2025-11-04"

WS_OPEN_TIMEOUT_SECONDS = 6.0
"""One handshake attempt; through a TLS-inspecting proxy a handshake alone took up to 1.6s."""
WS_CONNECT_ATTEMPTS = 3
WS_RETRY_DELAY_SECONDS = 0.5
"""Between failed handshakes, and before reopening a dropped socket (so a socket closed as soon as it opens
cannot spin)."""
WS_PING_INTERVAL_SECONDS = 15.0
"""Pings keep the idle socket open through proxies and NATs during long agent turns, and find a dead one."""
WS_CLOSE_TIMEOUT_SECONDS = 2.0

CALLER_SPEED = 1
"""Cartesia generation_config.speed for barge-ins (openers and replies); regular turns use the voice's
default. People speed up when they cut in, and it shortens pre-rendered openers. Fixed for now; promote
to config if it needs tuning."""

KEEPALIVE = httpx.Limits(max_keepalive_connections=8, keepalive_expiry=300.0)
"""httpx's 5s default would drop the warm connection during a long assistant turn, putting a
TLS handshake (~100ms) in front of the caller's next line."""


class CartesiaStreamingTTS:
    """Renders caller text to 16kHz PCM16, yielding chunks as they are generated.

    Calls Cartesia's SSE endpoint over a long-lived httpx client rather than the Cartesia SDK:
    the SDK's ``generate_sse`` (3.0.2) buffers the whole response before yielding its first
    event, so first audio waited for the entire line to render (~0.8-1.2s against ~250ms).
    """

    def __init__(self, model: str, *, language: str = "en", api_key: str | None = None) -> None:
        self.model = model
        self.language = language.split("-")[0]
        self._headers = {
            "X-API-Key": api_key or os.environ.get("CARTESIA_API_KEY", ""),
            "Cartesia-Version": CARTESIA_VERSION,
        }
        self._client = httpx.AsyncClient(headers=self._headers, timeout=30.0, limits=KEEPALIVE)

    def _body(self, text: str, voice_id: str, speed: float | None = None) -> dict:
        return _request_body(self.model, self.language, text, voice_id, speed)

    async def stream(self, text: str, *, voice_id: str, speed: float | None = None) -> AsyncIterator[bytes]:
        """Yield sample-aligned PCM16 chunks so playout can start before the whole line is rendered."""
        carry = b""
        body = self._body(text, voice_id, speed)
        async with self._client.stream("POST", CARTESIA_SSE_URL, json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                if event.get("type") == "error":
                    raise RuntimeError(f"Caller TTS failed: {event.get('error') or event}")
                if event.get("type") != "chunk" or not event.get("data"):
                    continue
                pcm, carry = _align(carry + base64.b64decode(event["data"]))
                if pcm:
                    yield pcm

    async def warm_up(self, voice_id: str, *, connections: int = 1) -> None:
        """Open ``connections`` pooled SSE connections now.

        Done before the first turn, so no handshake lands on a caller turn.
        """

        async def render() -> None:
            async for _ in self.stream("Okay.", voice_id=voice_id):
                pass

        await asyncio.gather(*(render() for _ in range(connections)))

    async def close(self) -> None:
        await self._client.aclose()


class CartesiaWebSocketTTS:
    """Same contract as ``CartesiaStreamingTTS``, over one Cartesia WebSocket per call.

    Each ``stream`` is its own context on the socket, so a barge-in's two segments (see ``segments``) render at
    once without a second connection. The socket opens before the first turn (``warm_up``), is kept alive with
    pings, and is reopened in the background as soon as it drops, so a handshake lands between lines rather than
    on one. The SSE client opened a new connection whenever its pooled one had been dropped while idle, and a
    handshake there took up to 1.6s.
    """

    def __init__(self, model: str, *, language: str = "en", api_key: str | None = None) -> None:
        self.model = model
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

    async def stream(self, text: str, *, voice_id: str, speed: float | None = None) -> AsyncIterator[bytes]:
        """Yield sample-aligned PCM16 chunks of ``text`` as they are generated.

        A socket that drops before any audio arrived is retried once on a new one; after audio, it fails the line.
        """
        body = _request_body(self.model, self.language, text, voice_id, speed)
        for attempt in range(1, 3):
            ws = await self._connection()
            context_id = uuid.uuid4().hex
            queue: asyncio.Queue[Any] = asyncio.Queue()
            self._contexts[context_id] = (queue, ws)
            yielded, finished, carry = False, False, b""
            try:
                try:
                    await ws.send(json.dumps({**body, "context_id": context_id, "continue": False}))
                except websockets.ConnectionClosed as exc:
                    queue.put_nowait(exc)
                while True:
                    event = await queue.get()
                    if isinstance(event, BaseException):
                        if yielded or attempt == 2:
                            raise RuntimeError(f"Caller TTS connection lost: {event!r}") from event
                        logger.info(f"Caller TTS socket dropped before audio ({event!r}); retrying")
                        break
                    kind = event.get("type")
                    if kind == "error":
                        finished = True
                        raise RuntimeError(f"Caller TTS failed: {event.get('message') or event}")
                    if kind == "chunk" and event.get("data"):
                        pcm, carry = _align(carry + base64.b64decode(event["data"]))
                        if pcm:
                            yielded = True
                            yield pcm
                    if kind == "done" or event.get("done"):
                        finished = True
                        return
            finally:
                self._contexts.pop(context_id, None)
                if not finished and ws is self._ws:
                    # The line was abandoned mid-render: stop whatever has not started generating.
                    self._spawn(self._cancel(ws, context_id))

    async def warm_up(self, voice_id: str, *, connections: int = 1) -> None:
        """Open the socket and render ``connections`` requests on it at once, so the first line pays no handshake."""

        async def render() -> None:
            async for _ in self.stream("Okay.", voice_id=voice_id):
                pass

        await self._connection()
        await asyncio.gather(*(render() for _ in range(connections)))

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
                # SSE client sends the header and the Cartesia SDKs send the query parameter.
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

    async def _cancel(self, ws: Any, context_id: str) -> None:
        with suppress(Exception):
            await ws.send(json.dumps({"context_id": context_id, "cancel": True}))

    def _spawn(self, coroutine: Any) -> None:
        """Run a fire-and-forget send, holding a reference so the task is not collected mid-send."""
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)


CallerTTS = CartesiaStreamingTTS | CartesiaWebSocketTTS


def create_caller_tts(transport: Literal["websocket", "sse"], model: str, *, language: str = "en") -> CallerTTS:
    if transport == "sse":
        return CartesiaStreamingTTS(model, language=language)
    return CartesiaWebSocketTTS(model, language=language)


def _request_body(model: str, language: str, text: str, voice_id: str, speed: float | None) -> dict[str, Any]:
    """A Cartesia generation request, the same for SSE and WebSocket (which adds its context fields)."""
    body: dict[str, Any] = {
        "model_id": model,
        "transcript": text,
        "voice": {"mode": "id", "id": voice_id},
        "language": language,
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": TTS_SAMPLE_RATE},
    }
    if speed is not None:
        body["generation_config"] = {"speed": speed}
    return body


def _log_connect_failure(task: asyncio.Task[Any]) -> None:
    """A background reopen that fails is logged here; the next ``stream`` tries again and raises."""
    if not task.cancelled() and task.exception() is not None:
        logger.warning(f"Caller TTS socket could not be opened: {task.exception()!r}")


def _align(data: bytes) -> tuple[bytes, bytes]:
    """Split ``data`` into whole PCM16 samples and the odd trailing byte, if any.

    Chunk boundaries need not fall on samples; an odd split would shear PCM16.
    """
    cut = len(data) // 2 * 2
    return data[:cut], data[cut:]
