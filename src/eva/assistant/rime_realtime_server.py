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
from rimelabs_sdk import Rime, RimeInputError, RimeTimeoutError
from rimelabs_sdk import realtime as rime

from eva.assistant.openai_realtime_server import (
    OPENAI_SAMPLE_RATE,
    OpenAIRealtimeAssistantServer,
    _AssistantResponseState,
    _PendingToolCall,
    _wall_ms,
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
        self._reset_output_state()

    def _reset_output_state(self) -> None:
        """Clear the per-session state that tracks Prism's spoken outputs."""
        self._session: rime.RealtimeSession | None = None
        # Final text of each message in the current response, by output item, in order.
        self._output_texts: dict[str, str] = {}
        # Milliseconds of audio received for each message of the current response. The pacer plays all of it,
        # so this is what the caller hears.
        self._output_audio_ms: dict[str, float] = {}
        self._playing_output: rime.OutputRef | None = None
        # Interrupted messages waiting for Prism's kept text: earlier messages' text, timestamp, text so far.
        self._pending_truncations: dict[str, tuple[str, str | None, str]] = {}
        # Messages already logged (or waiting) as interrupted; their late text must not be logged again.
        self._interrupted_items: set[str] = set()
        # The caller spoke over this message; whether Prism stopped for it is known only when the response ends.
        self._barge_in_output: rime.OutputRef | None = None
        # Continuations of tool rounds, run apart from the event loop so their wait doesn't hold up events.
        self._continuation_tasks: set[asyncio.Task] = set()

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
        self._reset_output_state()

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
                self._session = session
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
            for task in list(self._continuation_tasks):
                task.cancel()
            # Interruptions whose kept text never arrived are logged with the text received.
            for item_id in list(self._pending_truncations):
                self._log_truncated(item_id, None)
            self._session = None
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
        self._session = conn.session
        try:
            async for event in conn.session.events:
                payload = event.payload
                if isinstance(payload, (rime.ResponseStarted, rime.ResponseEnded)):
                    await self._settle_barge_in(payload)
                self._track_output(payload)
                if isinstance(payload, rime.ItemTruncated):
                    self._log_truncated(payload.item_id, payload.kept_text)
                    continue
                if isinstance(payload, (rime.TextDelta, rime.TextDone)) and (
                    payload.output.item_id in self._interrupted_items
                ):
                    continue
                openai_event = to_openai_event(payload)
                if isinstance(payload, rime.TextDone):
                    # The parent keeps one final transcript per response; give it every message's text.
                    openai_event.transcript = " ".join(text for text in self._output_texts.values() if text)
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

    def _track_output(self, payload: Any) -> None:
        """Record the references, messages and audio of Prism's responses."""
        if isinstance(payload, rime.ResponseStarted):
            self._response_refs[payload.response.response_id] = payload.response
            self._output_texts = {}
            self._output_audio_ms = {}
            self._playing_output = None
        elif isinstance(payload, rime.ToolCall):
            self._tool_call_refs[payload.call.call_id] = payload.call
        elif isinstance(payload, rime.MessageStarted):
            if self._assistant_state.transcript_parts:
                # Keep a later message's streamed text apart from the previous message's.
                self._assistant_state.transcript_parts.append(" ")
            self._output_texts.setdefault(payload.output.item_id, "")
        elif isinstance(payload, rime.TextDone):
            self._output_texts[payload.output.item_id] = payload.text.strip()
        elif isinstance(payload, rime.AudioDelta):
            audio = payload.audio
            ms = len(audio.data) * 1000 / (audio.format.sample_rate * audio.format.channels * 2)
            self._output_audio_ms[payload.output.item_id] = self._output_audio_ms.get(payload.output.item_id, 0) + ms
            self._playing_output = payload.output

    async def _on_speech_started(self, event: Any) -> None:
        """On a barge-in, wait for the response to end before logging the reply as interrupted.

        Prism doesn't stop for every sound (acknowledgments, too few words), so the reply is treated as interrupted
        only once its response ends cancelled or a new response replaces it (see ``_settle_barge_in``).
        """
        state = self._assistant_state
        output = self._playing_output
        interrupts = (self.pipeline_config.s2s_params or {}).get("interrupt_on_speech", True)
        if interrupts and state.responding and state.transcript_parts and output and self._session:
            self._barge_in_output = output
            # Keep the parent from logging the reply as interrupted now.
            self._assistant_state = _AssistantResponseState()
            try:
                await super()._on_speech_started(event)
            finally:
                self._assistant_state = state
            return
        await super()._on_speech_started(event)

    async def _settle_barge_in(self, payload: Any) -> None:
        """Once Prism stopped for a barge-in, report the played audio and wait for its kept text.

        Prism writes a reply's text ahead of its audio, so the message is logged with the text Prism keeps for the
        played audio when ``ItemTruncated`` arrives. A response that completed was not interrupted and is logged whole.
        """
        output = self._barge_in_output
        if output is None:
            return
        if isinstance(payload, rime.ResponseEnded):
            if payload.response.response_id != output.response.response_id:
                return
            if payload.status != "cancelled":
                self._barge_in_output = None
                return
        elif payload.response.response_id == output.response.response_id:
            return
        self._barge_in_output = None
        state = self._assistant_state
        if not state.transcript_parts or self._session is None:
            return
        earlier = " ".join(text for item_id, text in self._output_texts.items() if item_id != output.item_id and text)
        audio_end_ms = int(self._output_audio_ms.get(output.item_id, 0))
        try:
            await self._session.report_playback(rime.PlaybackInterrupted(output=output, audio_end_ms=audio_end_ms))
        except Exception as e:
            logger.warning(f"Could not report the interrupted playback to {self._service_name}: {e}")
            return
        self._interrupted_items.add(output.item_id)
        self._pending_truncations[output.item_id] = (
            earlier,
            state.first_audio_wall_ms,
            "".join(state.transcript_parts).strip(),
        )
        # The interrupted message is logged once its kept text arrives, so the parent doesn't log it.
        self._assistant_state = _AssistantResponseState()
        self._playing_output = None

    def _log_truncated(self, item_id: str, kept_text: str | None) -> None:
        """Log an interrupted message with the text Prism kept for the played audio (all received text if None)."""
        pending = self._pending_truncations.pop(item_id, None)
        if pending is None:
            return
        earlier, timestamp_ms, received = pending
        spoken = received if kept_text is None else kept_text.strip()
        text = " ".join(part for part in (earlier, spoken) if part)
        if not text:
            return
        content = f"{text} [interrupted]"
        self.audit_log.append_assistant_output(content, timestamp_ms=timestamp_ms or _wall_ms())
        if self._fw_log:
            self._fw_log.s2s_transcript(content)
            self._fw_log.turn_end(was_interrupted=True)
        logger.debug(f"Logged interrupted assistant message: {content[:60]}...")

    async def _run_tool_batch(
        self,
        response_id: str,
        tool_calls: list[_PendingToolCall],
        conn: Any,
        *,
        create_response: bool = True,
    ) -> None:
        """Run a finished response's tools in order, submit each result, then continue that response.

        The response is always continued, even while the caller speaks: Prism doesn't reply to every sound (an
        acknowledgment), and if it does reply, that newer response supersedes the continuation.
        """
        session: rime.RealtimeSession = conn.session
        refs: list[rime.ToolCallRef] = []
        refused = False
        for call in tool_calls:
            result = await self._execute_pending_tool(call)
            ref = self._tool_call_refs.pop(call.call_id, None)
            if ref is None:
                logger.error(f"No Prism reference for tool call {call.call_id}; its result is not submitted")
                refused = True
                continue
            try:
                await session.submit_tool_result(ref, json.dumps(result, ensure_ascii=False))
            except Exception as e:
                # Keep going: the other results still reach Prism, and a reply is still requested.
                logger.error(f"{self._service_name} refused the result of tool call {call.call_id}: {e}")
                refused = True
                continue
            refs.append(ref)

        if not refs:
            logger.debug(f"No tool results submitted for response {response_id}; not continuing")
            return
        task = asyncio.create_task(self._continue_after_tools(session, response_id, refs, refused))
        self._continuation_tasks.add(task)
        task.add_done_callback(self._continuation_tasks.discard)

    async def _continue_after_tools(
        self, session: rime.RealtimeSession, response_id: str, refs: list[rime.ToolCallRef], refused: bool
    ) -> None:
        """Continue the tool round, or ask for a new reply that reports the results when it can't be continued."""
        try:
            parent = self._response_refs.get(refs[-1].response_id)
            if refused or parent is None:
                # A round missing a result never becomes ready to continue.
                await session.request_reply(instruction=TOOL_REPORT_INSTRUCTION, tool_call=refs[-1])
                logger.debug(f"Submitted {len(refs)} tool result(s) for response {response_id}; requested a reply")
                return
            try:
                await session.continue_reply(parent)
            except RimeInputError as e:
                # A newer response (the caller spoke) superseded this tool round; that reply sees the results.
                logger.info(f"Not continuing response {response_id}: {e}")
                return
            except (RimeTimeoutError, rime.RimeRealtimeError) as e:
                if isinstance(e, rime.RimeRealtimeError) and e.fault.code != TOOL_CONTINUATION_UNAVAILABLE:
                    raise
                logger.info(f"Could not continue response {response_id} ({e}); requesting a reply")
                await session.request_reply(instruction=TOOL_REPORT_INSTRUCTION, tool_call=refs[-1])
                return
            logger.debug(f"Submitted {len(refs)} tool result(s) for response {response_id} and continued it")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"{self._service_name} tool continuation for response {response_id} failed: {e}")
