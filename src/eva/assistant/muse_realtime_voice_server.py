"""Muse Realtime Voice (Meta voice API) assistant server.

Meta's speech-to-speech API (``wss://api.meta.ai/v1/voice/realtime``, model ``muse-realtime-voice-1.0``)
runs the speech model and, server-side, a Responses backend (e.g. ``muse-ember-1.0``) that the speech
model delegates to. Speech events use OpenAI Realtime names inside a ``{"type", "message"}`` envelope,
so this server reuses ``OpenAIRealtimeAssistantServer``'s audio, transcript, turn and latency handling
and adds:

- the handshake, the first frame: model, instructions, audio formats, voice and the Responses
  delegation (backend model, instructions, reasoning effort and EVA's tools);
- the backend tool loop: ``delegation.tool_call`` runs the EVA tool and returns its output with
  ``delegation.item.create``; the ``delegation.response.done`` that ends that backend step is answered
  with ``delegation.response.create``, which runs the next step. The final step's answer is spoken by
  the speech model.

``EVA_MODEL__S2S_PARAMS``:
    api_key: sent as ``authorization.access_token``. A list of keys is taken in turn, one key per session.
    model: speech model, e.g. ``muse-realtime-voice-1.0``.
    backend_model: Responses backend model (default ``muse-ember-1.0``).
    backend_reasoning_effort: backend reasoning effort, ``low`` to ``max`` (default ``max``).
    voice: output voice (default ``jade``).
    url: WebSocket URL (default: the public route, ``wss://api.meta.ai/v1/voice/realtime``).
    proxy: HTTP proxy for the WebSocket (default: the environment's).
    privacy_log_level: optional ``request_info.privacy_log_level`` for the handshake (default: not sent).
"""

import asyncio
import itertools
import json
import random
import string
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlencode

import websockets
from fastapi import WebSocket

from eva.assistant.openai_realtime_server import (
    OPENAI_SAMPLE_RATE,
    OpenAIRealtimeAssistantServer,
    _AssistantResponseState,
    _PendingToolCall,
)
from eva.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_URL = "wss://api.meta.ai/v1/voice/realtime"
DEFAULT_BACKEND_MODEL = "muse-ember-1.0"
DEFAULT_BACKEND_REASONING_EFFORT = "max"
DEFAULT_VOICE = "jade"
# Device-directed (-dd) models leave speech they judge not addressed to them unanswered unless the handshake
# turns that off; the recommended setting off wearables is device-directedness off in any-user mode. The
# server takes enum fields by name. Models without device-directedness ignore both fields.
DEVICE_DIRECTEDNESS = {"device_directedness": False, "speaker_mode": "ANY_USER"}
# Backend settings for every session: the server defaults (8192 output tokens, parallel tool calls on) can cut
# long max-effort reasoning short.
BACKEND_SETTINGS = {"max_output_tokens": 16384, "parallel_tool_calls": False}
# The server closes a connection whose handshake gets no session within 30 s.
SESSION_CREATED_TIMEOUT_S = 30.0
# A failed backend step (e.g. a backend API error) stays open; retry it this many times.
MAX_STEP_RETRIES = 2
# A rate-limited backend step ("Please retry after a brief wait") is retried after each of these delays.
RATE_LIMIT_RETRY_DELAYS_S = (2.0, 4.0, 8.0)
# The speech model's delegate call is announced with one of these (the second is its older name).
DELEGATION_CREATED_TYPES = frozenset({"conversation.delegation.created", "conversation.delegation_request.added"})
# Not written to muse_events.jsonl: audio (saved as WAV files) and per-token transcript deltas.
UNLOGGED_EVENT_TYPES = frozenset(
    {
        "input_audio_buffer.append",
        "response.output_audio.delta",
        "response.output_audio_transcript.delta",
        "conversation.item.input_audio_transcription.delta",
    }
)

# The backend's answer is spoken by the speech model; the server appends its own transcription notes.
BACKEND_PREAMBLE = (
    "You are the reasoning and tool-using backend of a voice assistant. A voice model is talking with "
    "the caller; it hands you their request and speaks your answer aloud. Answer in short, natural spoken sentences."
)

_SESSION_NUMBERS = itertools.count()


def format_muse_instructions_for_judge(instructions: str) -> str:
    """The instructions both models get, for judge metrics.

    Both models get the agent instructions and the backend gets ``BACKEND_PREAMBLE`` before them. The judge sees
    the instructions once, with the preamble named, rather than repeated for each model (ServiceNow review). As
    for GPT-Live, the date prefix is left out.
    """
    return (
        "Both the voice model (speaks with the user and decides when to delegate) and the delegation model "
        "(backend that picks and calls tools; the voice model speaks its result) receive these instructions. "
        f'The delegation model additionally gets this preamble: "{BACKEND_PREAMBLE}"\n\n{instructions.strip()}'
    )


def _session_access_token(api_key: str | list[str]) -> str:
    """The Model API key for a new session; with a list of keys, sessions take them in turn."""
    if isinstance(api_key, list):
        return api_key[next(_SESSION_NUMBERS) % len(api_key)]
    return api_key


def _namespace(value: Any) -> Any:
    """Convert decoded JSON to attribute access, as the parent's handlers read OpenAI SDK events."""
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


class _MuseConnection:
    """Client side of one Muse Realtime Voice session.

    ``input_audio_buffer.append(audio=...)`` matches the OpenAI SDK connection that
    ``OpenAIRealtimeAssistantServer._forward_user_audio`` calls. ``on_send`` sees every sent event.
    """

    def __init__(self, ws: Any, on_send: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.ws = ws
        self.input_audio_buffer = SimpleNamespace(append=self._append_audio)
        self._on_send = on_send

    async def send(self, event: dict[str, Any]) -> None:
        """Send a client event; the envelope's ``type`` mirrors the event's."""
        if self._on_send:
            self._on_send(event)
        await self.ws.send(json.dumps({"type": event["type"], "message": event}, ensure_ascii=False))

    async def _append_audio(self, audio: str) -> None:
        await self.send({"type": "input_audio_buffer.append", "audio": audio})


class MuseRealtimeVoiceAssistantServer(OpenAIRealtimeAssistantServer):
    """Assistant server backed by Meta's voice API with a server-side Responses backend."""

    _service_name: str = "Muse Realtime Voice"
    _metrics_processor_name: str = "muse_realtime_voice"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # `api_key` may list several Model API keys, spreading the backend's per-key rate limits.
        self._access_token = _session_access_token((self.pipeline_config.s2s_params or {})["api_key"])
        self._retry_tasks: set[asyncio.Task[None]] = set()
        self._session_id: str = ""
        # Delegations whose current backend step got tool outputs; its step end runs the next step.
        self._delegations_with_outputs: set[str] = set()
        self._step_retries: dict[str, int] = {}
        # The session's non-audio events, both directions, for debugging and session pages.
        self._event_log_path: Path | None = self.output_dir / "muse_events.jsonl"

    def _log_event(self, direction: str, event: dict[str, Any]) -> None:
        """Append one event (``client`` or ``server``) to the event log, without audio or transcript deltas.

        Conversation items echo each caller turn's audio as base64 (about 1 MB a turn), so their ``audio`` is dropped.
        """
        if self._event_log_path is None or event.get("type") in UNLOGGED_EVENT_TYPES:
            return
        item = event.get("item")
        if isinstance(item, dict) and item.get("content"):
            content = [{k: v for k, v in part.items() if k != "audio"} for part in item["content"]]
            event = {**event, "item": {**item, "content": content}}
        entry = {"ts_ms": int(time.time() * 1000), "dir": direction, "event": event}
        with open(self._event_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    async def _send_handshake(self, ws: Any) -> None:
        """Send the handshake; the event log gets it without the access token."""
        handshake = self._build_handshake()
        await ws.send(json.dumps(handshake, ensure_ascii=False))
        self._log_event("client", {"type": "handshake", **{k: v for k, v in handshake.items() if k != "authorization"}})

    def _build_handshake(self) -> dict[str, Any]:
        """The first frame: session settings, the Responses delegation and the access token."""
        s2s = self.pipeline_config.s2s_params or {}
        pcm = {"type": "audio/pcm", "rate": OPENAI_SAMPLE_RATE}
        handshake = {
            "model": self._model,
            "session": {
                "instructions": self._system_prompt,
                "audio": {
                    "input": {"format": pcm, "turn_detection": {}, **DEVICE_DIRECTEDNESS},
                    "output": {"format": pcm, "voice": s2s.get("voice", DEFAULT_VOICE)},
                },
                "delegation": {
                    "type": "RESPONSES",
                    "responses": {
                        "model": s2s.get("backend_model", DEFAULT_BACKEND_MODEL),
                        "instructions": f"{BACKEND_PREAMBLE}\n\n{self._system_prompt}",
                        "tools": self._realtime_tools,
                        "reasoning": {"effort": s2s.get("backend_reasoning_effort", DEFAULT_BACKEND_REASONING_EFFORT)},
                        **BACKEND_SETTINGS,
                    },
                },
            },
            "authorization": {"access_token": self._access_token},
        }
        if s2s.get("privacy_log_level"):
            handshake["request_info"] = {"privacy_log_level": s2s["privacy_log_level"]}
        return handshake

    def _session_url(self) -> str:
        url = (self.pipeline_config.s2s_params or {}).get("url") or DEFAULT_URL
        return f"{url}{'&' if '?' in url else '?'}{urlencode({'session_id': self._session_id})}"

    def _connect_options(self, url: str) -> dict[str, Any]:
        """``websockets.connect`` options."""
        s2s = self.pipeline_config.s2s_params or {}
        return {"max_size": None, "open_timeout": 30, "proxy": s2s.get("proxy", True)}

    async def _handle_session(self, websocket: WebSocket) -> None:
        """Bridge one user-simulator call to a Muse Realtime Voice session.

        1. Open the WebSocket, send the handshake and wait for ``session.created``.
        2. Ask for the greeting (a user text item and ``response.create``, as the OpenAI server does).
        3. Run the parent's audio forwarder and output pacer with this server's event loop.
        """
        logger.info(f"Client connected to {self._service_name} server")
        self._user_turn = None
        self._assistant_state = _AssistantResponseState()
        self._pending_tool_calls = []
        self._active_response_id = None
        self._user_turns_by_item_id = {}
        self._next_turn_id = 0
        self._stream_sid = self.conversation_id
        self._user_speaking = False
        self._bot_speaking = False
        self._delegations_with_outputs = set()
        self._step_retries = {}
        self._session_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=16))
        url = self._session_url()

        try:
            async with websockets.connect(url, **self._connect_options(url)) as ws:
                conn = _MuseConnection(ws, on_send=lambda event: self._log_event("client", event))
                await self._send_handshake(ws)
                await self._wait_for_session_created(ws)
                logger.info(f"{self._service_name} session {self._session_id} started")
                if self._fw_log:
                    self._fw_log.write("muse_session", {"session_id": self._session_id})
                    # Marks the run as delegation-capable for the delegation_rate metric, as GPT-Live does.
                    self._fw_log.write("delegation_session", {"frame": "delegation_session"})

                await self._send_greeting(conn)

                audio_output_queue: asyncio.Queue[bytes] = asyncio.Queue()
                tasks = [
                    asyncio.create_task(self._forward_user_audio(websocket, conn)),
                    asyncio.create_task(self._process_muse_events(ws, conn, websocket, audio_output_queue)),
                    asyncio.create_task(self._pace_audio_output(websocket, audio_output_queue)),
                ]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                for task in done:
                    if task.exception():
                        logger.error(f"Session task failed: {task.exception()}")
        except Exception as e:
            logger.error(f"{self._service_name} session {self._session_id} error: {e}", exc_info=True)
        finally:
            self._flush_user_turn_without_transcript()
            logger.info(f"Client disconnected from {self._service_name} server (session {self._session_id})")

    async def _send_greeting(self, conn: _MuseConnection) -> None:
        """Have the voice model speak EVA's greeting, sent as the developer instruction it was trained on.

        The API renders a developer item of type ``instruction`` as ``Type: Instruction\\nContent:\\n\\n<text>``.
        """
        text = f"Say this to the user, word for word:\n\n{self.initial_message}"
        await conn.send(
            {
                "type": "conversation.item.create",
                "item": {"type": "instruction", "role": "developer", "content": [{"type": "input_text", "text": text}]},
            }
        )
        await conn.send({"type": "response.create"})

    async def _wait_for_session_created(self, ws: Any) -> None:
        """Read frames until ``session.created``; an ``error`` first means the handshake was refused."""
        async with asyncio.timeout(SESSION_CREATED_TIMEOUT_S):
            async for raw in ws:
                message = self._decode(raw)
                if message is None:
                    continue
                self._log_event("server", message)
                if message["type"] == "session.created":
                    return
                if message["type"] == "error":
                    raise RuntimeError(f"{self._service_name} handshake refused: {message.get('error')}")
                logger.debug(f"Event before session.created: {message['type']}")
        raise ConnectionError(f"{self._service_name} closed the connection before session.created")

    @staticmethod
    def _decode(raw: str | bytes) -> dict[str, Any] | None:
        """The event a server frame carries, or None (logged) for a frame that is not one."""
        try:
            chunk = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(f"Undecodable frame: {str(raw)[:120]}")
            return None
        message = chunk.get("message") if isinstance(chunk, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            logger.warning(f"Frame without an event: {str(raw)[:120]}")
            return None
        return message

    async def _process_muse_events(
        self, ws: Any, conn: _MuseConnection, websocket: WebSocket, audio_output_queue: asyncio.Queue[bytes]
    ) -> None:
        """Dispatch server events until the connection closes."""
        try:
            async for raw in ws:
                message = self._decode(raw)
                if message is None:
                    continue
                self._log_event("server", message)
                try:
                    await self._handle_muse_event(message, conn, websocket, audio_output_queue)
                except Exception as e:
                    logger.error(f"Error handling event {message['type']}: {e}", exc_info=True)
            logger.info(f"{self._service_name} closed the connection: {ws.close_code} {ws.close_reason}")
        except asyncio.CancelledError:
            pass
        except websockets.ConnectionClosed as e:
            logger.warning(f"{self._service_name} connection closed: {e}")

    async def _handle_muse_event(
        self,
        message: dict[str, Any],
        conn: _MuseConnection,
        websocket: WebSocket,
        audio_output_queue: asyncio.Queue[bytes],
    ) -> None:
        event_type = message["type"]
        if event_type in DELEGATION_CREATED_TYPES or event_type.startswith("delegation."):
            await self._handle_delegation_event(message, conn)
        elif event_type == "response.function_call_arguments.done":
            # The speech model's own delegate call; the server runs it, so no EVA tool runs here.
            logger.debug(f"Delegate call from the speech model: {message.get('name')}")
        else:
            await self._handle_openai_event(_namespace(message), conn, websocket, audio_output_queue)

    async def _handle_delegation_event(self, message: dict[str, Any], conn: _MuseConnection) -> None:
        """Run the backend's EVA tool calls and step the delegation after each step that made some."""
        event_type = message["type"]
        delegation_id = message.get("delegation_id") or ""

        if event_type in DELEGATION_CREATED_TYPES:
            logger.info(f"Delegation {delegation_id} created")
            if self._fw_log:
                # The record GPT-Live writes; the delegation_rate metric counts these per user turn.
                self._fw_log.write(
                    "delegation",
                    {"frame": "delegation", "delegation_id": delegation_id, "response_id": message.get("response_id")},
                )

        elif event_type == "delegation.tool_call":
            call = _PendingToolCall(
                call_id=message.get("call_id", ""),
                name=message.get("name", ""),
                arguments=self._parse_tool_arguments(message.get("arguments", "{}")),
                response_id=delegation_id,
            )
            result = await self._execute_pending_tool(call)
            await conn.send(
                {
                    "type": "delegation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": {"type": "text", "value": json.dumps(result, ensure_ascii=False)},
                    },
                }
            )
            self._delegations_with_outputs.add(delegation_id)

        elif event_type == "delegation.response.done":
            status = message.get("status")
            error = (message.get("error") or {}).get("message")
            logger.info(f"Delegation {delegation_id} step done: status={status} error={error}")
            if self._fw_log:
                self._fw_log.write(
                    "delegation_response_done",
                    {
                        "delegation_id": delegation_id,
                        "status": status,
                        "output_text": message.get("output_text"),
                        "error": error,
                    },
                )
            if status == "failed":
                # The retry reruns this step with the tool outputs already sent, so its completion ends the
                # delegation instead of starting another step.
                self._delegations_with_outputs.discard(delegation_id)
                retries = self._step_retries.get(delegation_id, 0)
                rate_limited = (message.get("error") or {}).get("type") == "rate_limit_error"
                delays = RATE_LIMIT_RETRY_DELAYS_S if rate_limited else (0.0,) * MAX_STEP_RETRIES
                if retries < len(delays):
                    self._step_retries[delegation_id] = retries + 1
                    logger.warning(f"Retrying delegation {delegation_id} step in {delays[retries]:g} s after: {error}")
                    if delays[retries]:
                        # In a task, so the session's speech events keep flowing while it waits.
                        task = asyncio.create_task(self._retry_step(conn, delegation_id, delays[retries]))
                        self._retry_tasks.add(task)
                        task.add_done_callback(self._retry_tasks.discard)
                    else:
                        await conn.send({"type": "delegation.response.create", "delegation_id": delegation_id})
            elif status == "completed" and delegation_id in self._delegations_with_outputs:
                self._delegations_with_outputs.discard(delegation_id)
                await conn.send({"type": "delegation.response.create", "delegation_id": delegation_id})
            else:
                self._delegations_with_outputs.discard(delegation_id)
            if status == "completed":
                # The retry budget is per step: after a step succeeds, the next one gets all its retries.
                self._step_retries.pop(delegation_id, None)

        else:
            logger.debug(f"Delegation event {event_type}: {delegation_id}")

    async def _retry_step(self, conn: _MuseConnection, delegation_id: str, delay: float) -> None:
        """Run the delegation's failed step again after ``delay`` seconds, unless the session has ended."""
        await asyncio.sleep(delay)
        try:
            await conn.send({"type": "delegation.response.create", "delegation_id": delegation_id})
        except websockets.ConnectionClosed:
            logger.info(f"Delegation {delegation_id} retry dropped: the session has ended")
