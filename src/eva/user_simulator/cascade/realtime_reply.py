"""Barge-in replies for the cascade caller, written by an OpenAI Realtime model that has heard the agent's line.

The model only writes text (``output_modalities: ["text"]``); the caller's Cartesia voice speaks it, as it does
every other caller line. Server VAD is off, so the model never answers on its own: it only takes in context (the
conversation as text items, the agent's line as audio) until the caller decides to barge in and asks for a reply.

Each agent turn where a barge-in is possible gets its own connection, opened once the line is long enough that
it could be interrupted (the handshake is hidden behind the rest of ``interruption_min_seconds``, before any
decision can fire) and closed when the turn ends. Once the conversation is in, the session asks for an
out-of-band response of one token over it: Realtime caches a prefix only when a response processes it, so
without this a barge-in reply processed the instructions and the whole history from scratch. With it, the reply
finds them cached and only the line audio and its note are new. (Without it, first text was ~100ms slower at p50
and ~400ms at p90.) Closing cancels any response still being generated, so a reply nobody will speak is not
paid for. A call holds at most one connection at a time: a turn's connection is closed before the next is opened.

The connection's events are read continuously (an unread socket stops answering keepalive pings and is dropped),
and every send goes through the turn's worker task, in order, so feeding audio never blocks the caller. A
connection that fails to open or breaks never fails the call: the barge-in reopens it with the whole conversation
and everything heard of the line.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from typing import Any

from openai import AsyncOpenAI
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.realtime import RealtimeResponseCreateParamsParam

from eva.user_simulator.cascade.usage import UsageTracker
from eva.utils.logging import get_logger

logger = get_logger(__name__)

CONNECT_TIMEOUT_SECONDS = 6.0
"""One attempt to open the connection; a stuck handshake otherwise waits out the websocket's 10s timeout."""
CONNECT_ATTEMPTS = 2
CONNECT_RETRY_DELAY_SECONDS = 0.5
CLOSE_TIMEOUT_SECONDS = 2.0
"""A close on a dead socket waits for a close frame that never comes."""
REPLY_START_TIMEOUT_SECONDS = 6.0
"""How long a barge-in waits for its reply to be requested (longer only when the connection must be reopened)."""
REPLY_TIMEOUT_SECONDS = 15.0
"""A reply that has not finished by then fails the barge-in, rather than leaving the caller hanging."""
APPEND_BATCH_BYTES = 1600
"""Line audio is sent 200ms (of 8kHz mu-law) at a time, not per 20ms bridge chunk, and as plain JSON: the SDK
spent ~550us on each append, so per-chunk appends from a dozen calls took ~1/3 of the event loop, starving
handshakes and keepalives. What is still batched at a barge-in is sent just before the commit."""

COMMIT_EVERY_BYTES = 16000
"""The line is committed every 2s (of 8kHz mu-law) as it is heard, each commit its own audio item, so the
barge-in's own commit carries at most ~2s however long the line (first text did not vary with up to ~1.8s
left uncommitted)."""
MIN_COMMIT_BYTES = 800
"""Realtime rejects a commit of less than 100ms of audio (input_audio_buffer_commit_empty). Less than that left at
a barge-in is not committed: the reply misses under 100ms of the line rather than the session erroring."""

PURPOSE_KEY = "eva_purpose"
CACHE_WARM = "cache_warm"
"""Metadata marking a session's cache-warming response, whose events never reach the reply."""

REASONING_EFFORT = "minimal"
"""The lowest the Realtime reasoning models take. Against the default, first text came ~120ms sooner at p50 with a
call's context (4k-token prompt, 5s of line audio); "low" was no different within noise."""

AGENT_LINE_LABEL = "(The agent's line so far, as audio. They are still speaking.)"

TEXT_DELTAS = ("response.output_text.delta", "response.text.delta")


def session_config(instructions: str) -> Any:
    """Text replies only, from the bridge's 8kHz mu-law; no turn detection, since the caller decides when to reply."""
    return {
        "type": "realtime",
        "output_modalities": ["text"],
        "instructions": instructions,
        "reasoning": {"effort": REASONING_EFFORT},
        "audio": {"input": {"format": {"type": "audio/pcmu"}, "turn_detection": None}},
    }


def _item(role: str, text: str) -> Any:
    """A Realtime conversation message; the caller's own lines are the model's (assistant) turns."""
    kind = "output_text" if role == "assistant" else "input_text"
    return {"id": _new_id(), "type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def _new_id() -> str:
    return f"eva_{uuid.uuid4().hex[:24]}"


class TurnSession:
    """One agent turn's Realtime connection: the conversation as text, then the turn's line as audio.

    Opened at construction (in the background), it is fed the line's audio until the turn ends (``close``) or a
    barge-in asks for a reply (``reply``), after which it closes too. Each session is used for one turn only.
    """

    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        messages: Callable[[], list[dict[str, Any]]],
        audio: bytes,
        *,
        warm_cache: bool = True,
        usage: UsageTracker | None = None,
    ) -> None:
        self.model = model
        self.usage = usage or UsageTracker()
        self.warm_cache = warm_cache
        """Warm the prompt cache as the session opens (see the module docstring); off saves its tokens."""
        self.line = bytearray(audio)
        """Everything heard of the line, for a connection that has to be reopened at the barge-in."""
        self._client = client
        self._messages = messages
        self._ops: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue()
        self._connection: AsyncRealtimeConnection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._events: asyncio.Queue[Any] = asyncio.Queue()
        """Reply events (text deltas, response.done, errors during a reply); None once the connection is gone."""
        self._broken: str | None = None
        self._opened = False
        """The session is configured and holds the conversation: a reply can be requested right away."""
        self._responding = False
        """A response was requested and has not finished: closing must cancel it."""
        self._closing = False
        self._uncommitted = 0
        """Bytes appended to the current connection's input buffer since its last commit."""
        self._warm_event_id: str | None = None
        """The client event id of the cache-warming response.create, so an error it causes is told apart."""
        self._warm_ids: set[str] = set()
        """Response ids of cache-warming responses, whose text deltas are dropped."""
        self.warm_usage: dict[str, Any] | None = None
        """Tokens the cache-warming response processed (and found cached), or its error; None until it is done."""
        self._worker = asyncio.create_task(self._work(messages(), audio))

    # --- Called by the replier and the barge-in -----------------------------------------------------------

    @property
    def ready(self) -> bool:
        """Open and unbroken: a barge-in's reply would start without reconnecting."""
        return self._opened and self._broken is None and not self._closing

    def append(self, mulaw: bytes) -> None:
        if self._closing:
            return
        self.line += mulaw
        self._ops.put_nowait(("append", mulaw))

    def reply(self, note: str) -> AsyncIterator[tuple[str, Any]]:
        """Stream the reply: ("delta", text) items, then ("final", (text, stats)). ``note`` is the instruction.

        The session closes once the reply ends, however it ends.
        """
        return self._reply(note)

    def close(self) -> None:
        """End the turn: cancel any response being generated and close the connection. Safe to call twice."""
        if not self._closing:
            self._closing = True
            self._ops.put_nowait(("close",))

    async def closed(self) -> None:
        """Wait for the connection to be closed (after ``close``)."""
        with suppress(asyncio.CancelledError, Exception):
            await self._worker

    # --- Internals --------------------------------------------------------------------------------------------

    async def _reply(self, note: str) -> AsyncIterator[tuple[str, Any]]:
        loop = asyncio.get_running_loop()
        started = time.monotonic()
        requested: asyncio.Future[asyncio.Queue[Any]] = loop.create_future()
        self._ops.put_nowait(("reply", note, requested))
        try:
            events = await asyncio.wait_for(requested, timeout=REPLY_START_TIMEOUT_SECONDS)
            text, usage = "", None
            async with asyncio.timeout(REPLY_TIMEOUT_SECONDS):
                while True:
                    event = await events.get()
                    if event is None:
                        raise RuntimeError(f"Barge-in Realtime connection lost mid-reply: {self._broken}")
                    if event.type == "error":
                        raise RuntimeError(f"Barge-in Realtime error: {getattr(event.error, 'message', event.error)}")
                    if event.type == "response.done":
                        usage = getattr(event.response, "usage", None)
                        break
                    delta = getattr(event, "delta", None) or ""
                    text += delta
                    yield ("delta", delta)
        finally:
            self.close()
        stats = {
            "model": self.model,
            "latency": round(time.monotonic() - started, 3),
            "prompt_tokens": getattr(usage, "input_tokens", None),
            "cached_tokens": _cached_tokens(usage),
            "cache_warm": self.warm_usage,
            "finish_reason": "stop",
        }
        yield ("final", (text, stats))

    async def _work(self, messages: list[dict[str, Any]], audio: bytes) -> None:
        """Open the session, then send every operation in order until the turn is closed.

        A failure marks the connection broken and never stops the worker: audio is still kept (``line``), and a
        reply reopens the connection with it.
        """
        try:
            await self._open(messages, audio, warm=self.warm_cache)
        except Exception as exc:
            self._fail(f"failed to open: {exc!r}")
        try:
            while True:
                op = await self._ops.get()
                kind = op[0]
                if kind == "close":
                    return
                try:
                    if kind == "append":
                        if self._usable():
                            await self._send_audio(op[1])
                    elif kind == "reply":
                        await self._request_reply(op[1], op[2])
                except Exception as exc:
                    if kind == "reply" and not op[2].done():
                        op[2].set_exception(exc)
                    self._fail(f"{kind} failed: {exc!r}")
        finally:
            await self._shut()

    def _usable(self) -> bool:
        return self._connection is not None and self._broken is None

    async def _open(self, messages: list[dict[str, Any]], audio: bytes, *, warm: bool = False) -> None:
        """Connect, configure the session, and give it the conversation so far and the line heard so far.

        ``warm`` also has the conversation cached (see the module docstring); a connection reopened at a barge-in
        skips it, since the reply is about to process the same tokens anyway.
        """
        connection: AsyncRealtimeConnection | None = None
        for attempt in range(1, CONNECT_ATTEMPTS + 1):
            try:
                connection = await asyncio.wait_for(
                    self._client.realtime.connect(model=self.model).enter(), timeout=CONNECT_TIMEOUT_SECONDS
                )
                break
            except Exception as exc:
                if attempt == CONNECT_ATTEMPTS or self._closing:
                    raise
                logger.info(f"Barge-in Realtime connection failed to open ({exc!r}); retrying")
                await asyncio.sleep(CONNECT_RETRY_DELAY_SECONDS)
        assert connection is not None
        self._connection, self._broken = connection, None
        self._uncommitted = 0
        self._events = asyncio.Queue()
        self._reader = asyncio.create_task(self._read(connection, self._events))
        await connection.session.update(session=session_config(messages[0]["content"]))
        items = [_item(message["role"], message["content"]) for message in messages[1:]]
        items.append(_item("user", AGENT_LINE_LABEL))
        for item in items:
            await connection.conversation.item.create(item=item)
        if warm:
            await self._warm_cache(connection, [item["id"] for item in items])
        if audio:
            await self._send_audio(audio)
        self._opened = True

    async def _warm_cache(self, connection: AsyncRealtimeConnection, item_ids: list[str]) -> None:
        """Have the instructions and conversation processed now, so the barge-in reply finds them cached.

        Out-of-band (``conversation: none``), so it adds nothing to the conversation and never blocks the reply,
        over exactly the conversation's items, so it renders the same prefix the reply will. One output token.
        """
        self._warm_event_id = f"evt_{uuid.uuid4().hex[:24]}"
        # The API reference documents item_reference input; the SDK's input types do not list it yet.
        references: Any = [{"type": "item_reference", "id": item_id} for item_id in item_ids]
        response: RealtimeResponseCreateParamsParam = {
            "conversation": "none",
            "input": references,
            "max_output_tokens": 1,
            "output_modalities": ["text"],
            "metadata": {PURPOSE_KEY: CACHE_WARM},
        }
        await connection.response.create(event_id=self._warm_event_id, response=response)
        self.usage.add("barge_in_cache_warm", self.model, requests=1)

    async def _send_audio(self, mulaw: bytes) -> None:
        """Append line audio, committing it every ``COMMIT_EVERY_BYTES`` so it is ingested while the agent talks."""
        await _append(self._connection, mulaw)
        self._uncommitted += len(mulaw)
        if self._uncommitted >= COMMIT_EVERY_BYTES:
            await self._commit()

    async def _commit(self) -> None:
        assert self._connection is not None
        await self._connection.input_audio_buffer.commit()
        self._uncommitted = 0

    async def _request_reply(self, note: str, requested: asyncio.Future[asyncio.Queue[Any]]) -> None:
        if requested.done():
            return  # the barge-in stopped waiting (e.g. on a slow reopen): generating now would be wasted
        if not self._usable():
            logger.warning(f"Barge-in Realtime connection {self._broken or 'not open'}; reopening for the reply")
            await self._discard()
            # The history has not changed since the turn began: the interrupted line reaches it after the reply.
            await self._open(self._messages(), bytes(self.line), warm=False)
        connection = self._connection
        assert connection is not None
        # A commit of under 100ms is an error; with no line heard, the reply works from the history alone.
        if self._uncommitted >= MIN_COMMIT_BYTES:
            await self._commit()
        await connection.conversation.item.create(item=_item("system", note))
        self._responding = True
        await connection.response.create()
        self.usage.add("barge_in_reply", self.model, requests=1)
        if not requested.done():
            requested.set_result(self._events)

    async def _read(self, connection: AsyncRealtimeConnection, events: asyncio.Queue[Any]) -> None:
        """Consume every event, so the socket keeps answering pings; keep only what a reply needs."""
        try:
            async for event in connection:
                if event.type == "response.created":
                    if _is_warm(event.response) and event.response.id:
                        self._warm_ids.add(event.response.id)
                elif event.type in TEXT_DELTAS:
                    if getattr(event, "response_id", None) not in self._warm_ids:
                        events.put_nowait(event)
                elif event.type == "response.done":
                    if _is_warm(event.response):
                        usage = getattr(event.response, "usage", None)
                        self.usage.add("barge_in_cache_warm", self.model, usage, responses=1)
                        self.warm_usage = {
                            "input_tokens": getattr(usage, "input_tokens", None),
                            "cached_tokens": _cached_tokens(usage),
                        }
                        continue
                    self._responding = False
                    usage = getattr(event.response, "usage", None)
                    self.usage.add("barge_in_reply", self.model, usage, responses=1)
                    events.put_nowait(event)
                elif event.type == "error":
                    if (
                        self._warm_event_id is not None
                        and getattr(event.error, "event_id", None) == self._warm_event_id
                    ):
                        # Only the cache goes cold; the session still serves the reply.
                        self.warm_usage = {"error": getattr(event.error, "message", str(event.error))}
                        logger.warning(f"Barge-in Realtime cache warm-up failed: {self.warm_usage['error']}")
                    elif self._responding:
                        events.put_nowait(event)
                    else:
                        self._fail(f"error: {getattr(event.error, 'message', event.error)}")
            if not self._closing:
                self._fail("connection closed")
        except Exception as exc:
            if not self._closing:
                self._fail(f"connection lost: {exc!r}")
        finally:
            events.put_nowait(None)

    def _fail(self, reason: str) -> None:
        if self._broken is None and not self._closing:
            self._broken = reason
            logger.warning(f"Barge-in Realtime connection {reason}")

    async def _shut(self) -> None:
        """Cancel a response still being generated (it is billed as it goes), then close the connection."""
        if self._responding and self._connection is not None and self._broken is None:
            with suppress(Exception):
                await self._connection.response.cancel()
        self._responding = False
        await self._discard()

    async def _discard(self) -> None:
        connection, self._connection = self._connection, None
        if self._reader is not None:
            self._reader.cancel()
            self._reader = None
        if connection is not None:
            with suppress(Exception):
                await asyncio.wait_for(connection.close(), timeout=CLOSE_TIMEOUT_SECONDS)


class RealtimeReplier:
    """Writes the cascade caller's barge-in replies from a Realtime connection per agent turn.

    ``messages`` returns the caller prompt and history (the caller's own frame) as each turn's session opens;
    ``can_open`` holds a line back while a caller turn is being written (the history would not yet include that
    turn), where no barge-in can happen, and until the line is long enough that one could. Audio of a held line
    is kept, and sent once its session opens.
    """

    def __init__(
        self,
        model: str,
        messages: Callable[[], list[dict[str, Any]]],
        can_open: Callable[[], bool],
        *,
        api_key: str | None = None,
        warm_cache: bool = True,
        usage: UsageTracker | None = None,
    ) -> None:
        self.model = model
        self.usage = usage or UsageTracker()
        self.warm_cache = warm_cache
        """Passed to each turn's session (see ``TurnSession.warm_cache``)."""
        self._client = AsyncOpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._messages = messages
        self._can_open = can_open
        self._session: TurnSession | None = None
        """The current turn's session; None between turns."""
        self._sessions: set[TurnSession] = set()
        """Every session not yet closed, so ``close`` can wait for them."""
        self._closed = False
        self._held = bytearray()
        self._batch = bytearray()
        """Line audio not yet handed to the session (see ``APPEND_BATCH_BYTES``)."""

    async def feed(self, mulaw: bytes) -> None:
        """Add a chunk of the agent's line (8kHz mu-law). Never blocks on the network and never raises."""
        if self._session is None:
            self._held += mulaw
            if self._can_open():
                self._start_line()
            return
        self._batch += mulaw
        if len(self._batch) >= APPEND_BATCH_BYTES:
            self._flush_batch()

    def ready(self) -> bool:
        """The current turn's session is open and unbroken, so a barge-in's reply can start right away."""
        return self._session is not None and self._session.ready

    def take_line(self) -> TurnSession | None:
        """Hand the current turn's session to a barge-in; the next audio starts a new turn. None if none is open.

        The barge-in owns the session from here: its reply closes it.
        """
        if self._session is None:
            return None
        self._flush_batch()  # the reply hears the line up to the barge-in
        session, self._session = self._session, None
        return session

    def end_line(self) -> None:
        """The line was answered by a regular turn: close its session, cancelling anything it generates."""
        self._held.clear()
        self._batch.clear()
        if self._session is not None:
            self._session.close()
            self._session = None

    def close_later(self, session: TurnSession | None) -> None:
        """A barge-in is over: close its session (if its reply did not already)."""
        if session is not None:
            session.close()

    async def close(self) -> None:
        self._closed = True
        self.end_line()
        sessions = list(self._sessions)
        for session in sessions:
            session.close()
        await asyncio.gather(*(session.closed() for session in sessions))

    def _start_line(self) -> None:
        if self._closed:
            self._held.clear()
            return
        audio = bytes(self._held)
        self._held.clear()
        self._batch.clear()
        session = TurnSession(
            self._client, self.model, self._messages, audio, warm_cache=self.warm_cache, usage=self.usage
        )
        self._sessions.add(session)
        session._worker.add_done_callback(lambda _: self._sessions.discard(session))
        self._session = session

    def _flush_batch(self) -> None:
        if self._batch and self._session is not None:
            self._session.append(bytes(self._batch))
            self._batch.clear()


def _is_warm(response: Any) -> bool:
    metadata = getattr(response, "metadata", None) or {}
    return isinstance(metadata, dict) and metadata.get(PURPOSE_KEY) == CACHE_WARM


def _cached_tokens(usage: Any) -> int | None:
    """``usage.input_token_details.cached_tokens``: the part of the input found in the prompt cache."""
    return getattr(getattr(usage, "input_token_details", None), "cached_tokens", None)


async def _append(connection: AsyncRealtimeConnection | None, mulaw: bytes) -> None:
    """``input_audio_buffer.append`` as plain JSON: the SDK's per-event validation cost ~25x the encoding."""
    assert connection is not None
    await connection.send_raw(json.dumps({"type": "input_audio_buffer.append", "audio": _b64(mulaw)}))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
