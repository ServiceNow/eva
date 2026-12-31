"""Rime Realtime (Prism) assistant server, using the Rime SDK directly.

Prism is Rime's speech-to-speech model: it takes the caller's audio, detects turns, transcribes the caller,
and speaks its replies. Its events carry the same information as OpenAI Realtime's (speech start and stop,
transcripts, reply text and audio, tool calls, response end), so this server subclasses
``OpenAIRealtimeAssistantServer`` and translates each Rime SDK event into the OpenAI-shaped event its
handlers read. The audio bridge, audit log, transcripts, turn tracking and latency metrics are reused.

What differs from OpenAI Realtime:

- the session is opened with ``Rime.realtime.connect``, which takes the instructions, tools, voice and turn
  settings, and the greeting is a proactive reply (``request_reply``);
- tool results go back with ``submit_tool_result``, and the reply that reports them is requested with
  ``continue_reply`` on the response that made the calls.

Prism takes and returns 24 kHz PCM16, the rate the parent's audio bridge already uses.

``EVA_MODEL__S2S_PARAMS``:
    api_key: Rime API key.
    model: ``prism``.
    endpoint: Prism WebSocket URL; omitted or empty uses the Rime SDK default.
    voice: Prism voice; omitted uses the server default.
    speed: speech speed, 0.85 to 1.3.
    interrupt_on_speech: whether Prism stops its reply when the caller speaks (default True).
    turn_detection: dict of ``rimelabs_sdk.realtime.TurnDetection`` fields (e.g. ``eagerness``).
"""

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any

from fastapi import WebSocket
from rimelabs_sdk import Rime, RimeInputError
from rimelabs_sdk import realtime as rime

from eva.assistant.openai_realtime_server import (
    OPENAI_SAMPLE_RATE,
    OpenAIRealtimeAssistantServer,
    _AssistantResponseState,
    _PendingToolCall,
)
from eva.utils.logging import get_logger

logger = get_logger(__name__)

# Prism refuses a continuation it can no longer run; a reply that reports the tool result replaces it.
TOOL_CONTINUATION_UNAVAILABLE = "tool_continuation_unavailable"
TOOL_REPORT_INSTRUCTION = (
    "Continue according to the agent's instructions using this tool result. Reply or call a tool as appropriate."
)
INPUT_FORMAT = rime.PCMFormat(sample_rate=OPENAI_SAMPLE_RATE)


def _event(event_type: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, **fields)


def to_openai_event(payload: Any) -> SimpleNamespace | None:
    """The OpenAI Realtime event the parent's handlers read for a Rime SDK event payload, or None to skip it."""
    if isinstance(payload, rime.SpeechStarted):
        return _event("input_audio_buffer.speech_started", item_id=payload.item_id)
    if isinstance(payload, rime.SpeechStopped):
        return _event("input_audio_buffer.speech_stopped", item_id=payload.item_id)
    if isinstance(payload, rime.TranscriptFinal):
        return _event(
            "conversation.item.input_audio_transcription.completed", item_id=payload.item_id, transcript=payload.text
        )
    if isinstance(payload, rime.TranscriptFailed):
        return _event("conversation.item.input_audio_transcription.failed", error=str(payload.error))
    if isinstance(payload, rime.ResponseStarted):
        return _event("response.created", response=SimpleNamespace(id=payload.response.response_id))
    if isinstance(payload, rime.AudioDelta):
        audio = payload.audio
        if audio.format.sample_rate != OPENAI_SAMPLE_RATE or audio.format.channels != 1:
            logger.warning(f"Skipping Prism audio in an unexpected format: {audio.format}")
            return None
        return _event("response.output_audio.delta", delta=base64.b64encode(audio.data).decode("ascii"))
    if isinstance(payload, rime.TextDelta):
        return _event("response.output_audio_transcript.delta", delta=payload.delta)
    if isinstance(payload, rime.TextDone):
        return _event("response.output_audio_transcript.done", transcript=payload.text)
    if isinstance(payload, rime.ToolCall):
        return _event(
            "response.function_call_arguments.done",
            call_id=payload.call.call_id,
            name=payload.name,
            arguments=payload.arguments,
            response_id=payload.call.response_id,
        )
    if isinstance(payload, rime.ResponseEnded):
        usage = payload.usage
        return _event(
            "response.done",
            response=SimpleNamespace(
                id=payload.response.response_id,
                status=payload.status,
                usage=SimpleNamespace(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
                if usage
                else None,
                output=[],
            ),
        )
    if isinstance(payload, rime.FaultEvent):
        return _event("error", error=str(payload.error))
    return None


class _RimeConnection:
    """Adapts a Rime realtime session to the connection calls the parent's audio forwarder makes."""

    def __init__(self, session: rime.RealtimeSession) -> None:
        self.session = session
        self.input_audio_buffer = SimpleNamespace(append=self._append_audio)

    async def _append_audio(self, audio: str) -> None:
        await self.session.send_audio(rime.AudioChunk(data=base64.b64decode(audio), format=INPUT_FORMAT))


class RimeRealtimeAssistantServer(OpenAIRealtimeAssistantServer):
    """Assistant server backed by Rime Prism through the Rime SDK."""

    _service_name: str = "Rime Realtime"
    _metrics_processor_name: str = "rime_realtime"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Tool calls by call id, and the responses that made them, for submitting results and continuing.
        self._tool_call_refs: dict[str, rime.ToolCallRef] = {}
        self._response_refs: dict[str, rime.ResponseRef] = {}

    def _connect_options(self) -> dict[str, Any]:
        """Keyword arguments for ``Rime.realtime.connect``."""
        params = self.pipeline_config.s2s_params or {}
        turn_detection = params.get("turn_detection")
        tools = [
            rime.ToolDefinition(name=tool["name"], description=tool["description"], parameters=tool["parameters"])
            for tool in self._realtime_tools
        ]
        return {
            "endpoint": params.get("endpoint") or None,
            "voice": params.get("voice"),
            "instructions": self._system_prompt,
            "tools": tools,
            "interrupt_on_speech": params.get("interrupt_on_speech", True),
            "turn_detection": rime.TurnDetection(**turn_detection) if turn_detection else None,
            "speed": params.get("speed"),
            "request_id": f"eva-{self.conversation_id}",
        }

    async def _handle_session(self, websocket: WebSocket) -> None:
        """Bridge one user-simulator call to a Prism session.

        1. Open the session with the agent's instructions, tools and turn settings.
        2. Ask for the greeting as a proactive reply.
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
        self._tool_call_refs = {}
        self._response_refs = {}

        params = self.pipeline_config.s2s_params or {}
        client = Rime(api_key=params["api_key"])
        try:
            async with client.realtime.connect(**self._connect_options()) as session:
                logger.info(f"{self._service_name} session {session.info.session_id} started")
                if self._fw_log:
                    self._fw_log.write(
                        "rime_session",
                        {"session_id": session.info.session_id, "request_id": session.info.request_id},
                    )
                conn = _RimeConnection(session)
                await session.request_reply(instruction=f"Say: '{self.initial_message}'")

                audio_output_queue: asyncio.Queue[bytes] = asyncio.Queue()
                tasks = [
                    asyncio.create_task(self._forward_user_audio(websocket, conn)),
                    asyncio.create_task(self._process_rime_events(conn, websocket, audio_output_queue)),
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
            logger.error(f"{self._service_name} session error: {e}", exc_info=True)
        finally:
            self._flush_user_turn_without_transcript()
            try:
                await client.close()
            except Exception as e:
                logger.warning(f"Failed to close {self._service_name} client: {e}")
            logger.info(f"Client disconnected from {self._service_name} server")

    async def _process_rime_events(
        self, conn: _RimeConnection, websocket: WebSocket, audio_output_queue: asyncio.Queue[bytes]
    ) -> None:
        """Dispatch session events until the session ends."""
        try:
            async for event in conn.session.events:
                payload = event.payload
                if isinstance(payload, rime.ResponseStarted):
                    self._response_refs[payload.response.response_id] = payload.response
                elif isinstance(payload, rime.ToolCall):
                    self._tool_call_refs[payload.call.call_id] = payload.call
                openai_event = to_openai_event(payload)
                if openai_event is None:
                    logger.debug(f"Unhandled {self._service_name} event: {type(payload).__name__}")
                    continue
                try:
                    await self._handle_openai_event(openai_event, conn, websocket, audio_output_queue)
                except Exception as e:
                    logger.error(f"Error handling event {openai_event.type}: {e}", exc_info=True)
            logger.info(f"{self._service_name} session closed")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"{self._service_name} event loop error: {e}", exc_info=True)

    async def _run_tool_batch(
        self,
        response_id: str,
        tool_calls: list[_PendingToolCall],
        conn: Any,
        *,
        create_response: bool = True,
    ) -> None:
        """Run a finished response's tools in order, submit each result, then continue that response.

        When the caller is speaking, the results are still submitted and Prism's reply to the caller sees them.
        """
        session: rime.RealtimeSession = conn.session
        refs: list[rime.ToolCallRef] = []
        for call in tool_calls:
            result = await self._execute_pending_tool(call)
            ref = self._tool_call_refs.pop(call.call_id, None)
            if ref is None:
                logger.error(f"No Prism reference for tool call {call.call_id}; its result is not submitted")
                continue
            await session.submit_tool_result(ref, json.dumps(result, ensure_ascii=False))
            refs.append(ref)

        if not refs or not create_response:
            logger.debug(f"Submitted {len(refs)} tool result(s) for response {response_id}; not continuing")
            return

        parent = self._response_refs.get(refs[-1].response_id)
        if parent is None:
            logger.error(f"No Prism reference for response {response_id}; not continuing it")
            return
        try:
            await session.continue_reply(parent)
        except RimeInputError as e:
            # A newer response (the caller spoke) superseded this tool round; that reply sees the results.
            logger.info(f"Not continuing response {response_id}: {e}")
        except rime.RimeRealtimeError as e:
            if e.fault.code != TOOL_CONTINUATION_UNAVAILABLE:
                raise
            await session.request_reply(instruction=TOOL_REPORT_INSTRUCTION, tool_call=refs[-1])
        logger.debug(f"Submitted {len(refs)} tool result(s) for response {response_id} and continued it")
