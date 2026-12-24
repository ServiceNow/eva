"""Muse Realtime Voice (Meta voice API) assistant server.

Meta's speech-to-speech API (``wss://api.meta.ai/v1/voice/realtime``, model ``muse-realtime-voice-1.0``)
runs the speech model and, server-side, a Responses backend (e.g. ``muse-ember-1.0``) that the speech
model delegates to. Speech events use OpenAI Realtime names inside an ``{"event_id", "type", "message"}`` envelope,
so this server reuses ``OpenAIRealtimeAssistantServer``'s audio, transcript, turn and latency handling.
Prompts, configuration, the backend step loop, records and the event log come from ``DelegationAssistantServer``;
this server adds the protocol:

- the handshake, the first frame: model, instructions, audio formats, voice and the Responses
  delegation (backend model, instructions, reasoning effort and EVA's tools);
- the backend events: ``delegation.tool_call`` is a tool call, ``delegation.response.done`` ends a backend step;
  outputs go back with ``delegation.item.create`` and ``delegation.response.create`` runs the next step.

``EVA_MODEL__S2S_PARAMS``:
    api_key: sent as ``authorization.access_token``. A list of keys is taken in turn, one key per session.
    model: speech model, e.g. ``muse-realtime-voice-1.0``.
    delegation_model: Responses backend model (default ``muse-ember-1.0``; ``backend_model`` is also read).
    delegation_reasoning_effort: backend reasoning effort, ``low`` to ``max`` (default ``max``;
        ``backend_reasoning_effort`` is also read).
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
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlencode

import websockets
from fastapi import WebSocket

from eva.assistant.delegation_server import ASSISTANT_TURN_QUIET_MS, DelegationAssistantServer
from eva.assistant.openai_realtime_server import (
    OPENAI_SAMPLE_RATE,
    OpenAIRealtimeAssistantServer,
    _AssistantResponseState,
)
from eva.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_URL = "wss://api.meta.ai/v1/voice/realtime"
DEFAULT_BACKEND_MODEL = "muse-ember-1.0"
DEFAULT_BACKEND_REASONING_EFFORT = "max"
DEFAULT_VOICE = "jade"
# The server default (8192 output tokens) can cut long max-effort reasoning short.
BACKEND_MAX_OUTPUT_TOKENS = 16384
# The server closes a connection whose handshake gets no session within 30 s.
SESSION_CREATED_TIMEOUT_S = 30.0
# The speech model's delegate call is announced with one of these (the second is its older name).
DELEGATION_CREATED_TYPES = frozenset({"conversation.delegation.created", "conversation.delegation_request.added"})

_SESSION_NUMBERS = itertools.count()


@dataclass
class _HeldTurn:
    """A finished assistant turn not yet written: the next response may continue it."""

    text: str
    timestamp_ms: str | None
    end_ms: int | None = None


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
        """Send a client event in the API's envelope: a new ``event_id``, and a ``type`` that mirrors the event's."""
        if self._on_send:
            self._on_send(event)
        envelope = {"event_id": f"evt_{uuid.uuid4().hex}", "type": event["type"], "message": event}
        await self.ws.send(json.dumps(envelope, ensure_ascii=False))

    async def _append_audio(self, audio: str) -> None:
        await self.send({"type": "input_audio_buffer.append", "audio": audio})


class MuseRealtimeVoiceAssistantServer(DelegationAssistantServer, OpenAIRealtimeAssistantServer):
    """Assistant server backed by Meta's voice API with a server-side Responses backend."""

    _service_name: str = "Muse Realtime Voice"
    _metrics_processor_name: str = "muse_realtime_voice"
    # The speech model has a built-in delegate function (the server describes the backend's tools to it).
    _delegate_action = "call your delegate function"
    _default_delegation_model = DEFAULT_BACKEND_MODEL
    _default_delegation_reasoning_effort = DEFAULT_BACKEND_REASONING_EFFORT
    # The server default (parallel tool calls on) is replaced by sequential calls unless the run sets it.
    _default_parallel_tool_calls = False
    _unlogged_event_types = frozenset(
        {
            "input_audio_buffer.append",
            "response.output_audio.delta",
            "response.output_audio_transcript.delta",
            "conversation.item.input_audio_transcription.delta",
        }
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # `api_key` may list several Model API keys, spreading the backend's per-key rate limits.
        self._access_token = _session_access_token((self.pipeline_config.s2s_params or {})["api_key"])
        self._session_id: str = ""
        self._held_turn: _HeldTurn | None = None
        self._write_after_current_response = False

    # ── Assistant turns ───────────────────────────────────────────────
    # The speech model speaks an acknowledgement and the backend's answer as separate responses. They are one
    # assistant turn when spoken back to back, as GPT-Live's turn tracker records them: a turn is split only by a
    # tool call, the caller speaking, or ASSISTANT_TURN_QUIET_MS without assistant speech. So a finished response
    # is held, and the next one joins it unless one of those came first.

    def _write_assistant_turn(self, content: str, timestamp_ms: str | None, end_ms: int | None = None) -> None:
        if self._held_turn and self._held_turn.end_ms is not None and timestamp_ms is not None:
            if int(timestamp_ms) - self._held_turn.end_ms >= ASSISTANT_TURN_QUIET_MS:
                self._write_held_turn()
        if self._held_turn:
            self._held_turn.text = f"{self._held_turn.text} {content}"
        else:
            self._held_turn = _HeldTurn(content, timestamp_ms)
        self._held_turn.end_ms = int(time.time() * 1000)
        if self._write_after_current_response:
            # A tool call came while this response was being spoken: it ends the turn.
            self._write_held_turn()

    def _write_interrupted_assistant_turn(self, text: str, timestamp_ms: str | None) -> None:
        held, self._held_turn = self._held_turn, None
        if held:
            text, timestamp_ms = f"{held.text} {text}", held.timestamp_ms
        super()._write_interrupted_assistant_turn(text, timestamp_ms)

    def _write_held_turn(self) -> None:
        """Write the held assistant turn, if any."""
        self._write_after_current_response = False
        held, self._held_turn = self._held_turn, None
        if held:
            super()._write_assistant_turn(held.text, held.timestamp_ms, end_ms=held.end_ms)

    async def _on_speech_started(self, event: Any) -> None:
        # The caller speaking ends the held turn; an interrupted response joins it instead (see above).
        if not (self._assistant_state.responding and self._assistant_state.transcript_parts):
            self._write_held_turn()
        await super()._on_speech_started(event)

    async def _send_handshake(self, ws: Any) -> None:
        """Send the handshake; the event log gets it without the access token."""
        handshake = self._build_handshake()
        await ws.send(json.dumps(handshake, ensure_ascii=False))
        self._log_provider_event(
            "client", {"type": "handshake", **{k: v for k, v in handshake.items() if k != "authorization"}}
        )

    def _build_handshake(self) -> dict[str, Any]:
        """The first frame: session settings, the Responses delegation and the access token."""
        s2s = self.pipeline_config.s2s_params or {}
        pcm = {"type": "audio/pcm", "rate": OPENAI_SAMPLE_RATE}
        responses: dict[str, Any] = {
            "model": self._delegation_model,
            "instructions": self._backend_instructions,
            "tools": self._delegation_tools,
            "reasoning": {"effort": self._delegation_reasoning_effort},
            "max_output_tokens": BACKEND_MAX_OUTPUT_TOKENS,
        }
        if self._delegation_parallel_tool_calls is not None:
            responses["parallel_tool_calls"] = self._delegation_parallel_tool_calls
        handshake = {
            "model": self._model,
            "session": {
                "instructions": self._frontend_instructions,
                "audio": {
                    "input": {"format": pcm, "turn_detection": {}},
                    "output": {"format": pcm, "voice": s2s.get("voice", DEFAULT_VOICE)},
                },
                "delegation": {"type": "RESPONSES", "responses": responses},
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
        2. Ask for the greeting.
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
        self._held_turn = None
        self._write_after_current_response = False
        self._reset_delegation_state()
        self._session_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=16))
        url = self._session_url()

        try:
            async with websockets.connect(url, **self._connect_options(url)) as ws:
                conn = _MuseConnection(ws, on_send=lambda event: self._log_provider_event("client", event))
                await self._send_handshake(ws)
                await self._wait_for_session_created(ws)
                logger.info(f"{self._service_name} session {self._session_id} started")
                if self._fw_log:
                    self._fw_log.write("muse_session", {"session_id": self._session_id})
                self._record_delegation_session()

                await self._send_greeting(conn)

                audio_output_queue: asyncio.Queue[bytes] = asyncio.Queue()
                await self._run_session_tasks(
                    [
                        asyncio.create_task(self._forward_user_audio(websocket, conn)),
                        asyncio.create_task(self._process_muse_events(ws, conn, websocket, audio_output_queue)),
                        asyncio.create_task(self._pace_audio_output(websocket, audio_output_queue)),
                    ]
                )
        except Exception as e:
            logger.error(f"{self._service_name} session {self._session_id} error: {e}", exc_info=True)
        finally:
            self._write_held_turn()
            self._flush_user_turn_without_transcript()
            logger.info(f"Client disconnected from {self._service_name} server (session {self._session_id})")

    # ── DelegationAssistantServer primitives ──────────────────────────

    async def _send_greeting(self, conn: _MuseConnection) -> None:
        """Send the greeting as the developer instruction the voice model was trained on, then ask for a response.

        The API renders a developer item of type ``instruction`` as ``Type: Instruction\\nContent:\\n\\n<text>``.
        """
        await conn.send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "instruction",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": self._greeting_text()}],
                },
            }
        )
        await conn.send({"type": "response.create"})

    async def _send_tool_output(
        self, conn: _MuseConnection, delegation_id: str | None, call_id: str, output: str
    ) -> None:
        await conn.send(
            {
                "type": "delegation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": {"type": "text", "value": output},
                },
            }
        )

    async def _continue_delegation(self, conn: _MuseConnection, delegation_id: str | None) -> None:
        # The event carries no ID: the server steps the delegation the tool outputs belong to.
        await conn.send({"type": "delegation.response.create"})

    # ── Events ────────────────────────────────────────────────────────

    async def _wait_for_session_created(self, ws: Any) -> None:
        """Read frames until ``session.created``; an ``error`` first means the handshake was refused."""
        async with asyncio.timeout(SESSION_CREATED_TIMEOUT_S):
            async for raw in ws:
                message = self._decode(raw)
                if message is None:
                    continue
                self._log_provider_event("server", message)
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
                self._log_provider_event("server", message)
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
        """Map the backend's events onto the shared step loop."""
        event_type = message["type"]
        delegation_id = message.get("delegation_id") or ""

        if event_type in DELEGATION_CREATED_TYPES:
            self._record_delegation_created(delegation_id, message.get("response_id"))
        elif event_type == "delegation.tool_call":
            # What was said before the tool call is its own assistant turn.
            self._write_held_turn()
            self._write_after_current_response = self._assistant_state.responding
            self._on_delegated_tool_call(
                delegation_id, message.get("call_id", ""), message.get("name", ""), message.get("arguments", "{}")
            )
        elif event_type == "delegation.response.done":
            error = message.get("error") or {}
            await self._on_delegation_step_done(
                conn,
                delegation_id,
                message.get("status"),
                output_text=message.get("output_text"),
                error=error.get("message"),
                error_type=error.get("type"),
            )
        else:
            logger.debug(f"Delegation event {event_type}: {delegation_id}")
