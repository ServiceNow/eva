"""Gemini Live Duplex assistant server implementation.

Bridges audio between a Twilio-framed WebSocket (user simulator) and Google's Live Interactions API
(``client.aio.interactions``, model ``gemini-live-duplex-1``, Gemini Developer API ``v1beta`` only).  Duplex is
full-duplex: it listens and speaks on one continuous timeline, backchannels and yields to barge-in on its own, and
emits no turn or interruption events.  A background Gemini reasoning model bundled with the session runs tool calls
while the voice model keeps talking; it is not configurable beyond ``thinking_level`` and is not visible on the wire,
so this is not a ``DelegationAssistantServer``: tools are declared to the interaction and ``function_call`` events
are answered with ``function_result``.  Turns, interruptions and response latency are derived by GPT-Live's
``TurnTracker`` from transcript fragments, played audio loudness and the simulator's speech events.

Audio flows:

    User simulator (8 kHz mulaw) -> 16 kHz PCM16 -> Duplex input (plus zero-PCM keepalive while the caller is idle)
    Duplex output (24 kHz PCM16, streamed ~2-3 s ahead of real time) -> 8 kHz mulaw, paced -> User simulator

``EVA_MODEL__S2S_PARAMS``:
    api_key: Gemini Developer API key (Vertex AI is not supported).
    model: e.g. ``gemini-live-duplex-1``.
    voice: preset voice (default ``Fola``).
    language_code: optional ``speech_config.language`` (e.g. ``en-US``); not sent when unset.
    thinking_level: optional background reasoning depth, ``low`` / ``medium`` / ``high`` (model default ``medium``).
"""

import asyncio
import base64
import json
import time
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from google import genai

from eva.assistant.base_server import AbstractAssistantServer
from eva.assistant.delegation_server import build_function_tools
from eva.assistant.openai_live_server import (
    FORWARD_SILENCE_HOLD_MS,
    LIVE_INPUT_MAX_LEAD_S,
    LOUD_RMS_THRESHOLD,
    LiveInputMeter,
    TurnEvent,
    TurnTracker,
    _rms,
)
from eva.assistant.openai_realtime_server import MULAW_CHUNK_DURATION_S, MULAW_CHUNK_SIZE, USER_ACTIVE_GUARD_S
from eva.assistant.pipeline.observers import FrameworkLogWriter, MetricsLogWriter
from eva.assistant.speech_tail import SpeechTailRecorder
from eva.utils.audio_utils import (
    create_twilio_media_message,
    mulaw_8k_to_pcm16_16k,
    mulaw_8k_to_pcm16_24k,
    parse_twilio_media_message,
    pcm16_24k_to_mulaw_8k,
    sync_buffer_to_position,
)
from eva.utils.logging import get_logger
from eva.utils.prompt_manager import PromptManager

logger = get_logger(__name__)

API_VERSION = "v1beta"
DEFAULT_VOICE = "Fola"
TICK_INTERVAL_S = 0.1

INPUT_SAMPLE_RATE = 16000  # Duplex input: 16 kHz PCM16 mono (8 kHz and mu-law are not accepted)
OUTPUT_SAMPLE_RATE = 24000  # Duplex output: 24 kHz PCM16 mono, also the EVA recording rate
_FORWARD_SILENCE_HOLD_BYTES = OUTPUT_SAMPLE_RATE * 2 * FORWARD_SILENCE_HOLD_MS // 1000
_PCM_BYTES_PER_MULAW_BYTE = OUTPUT_SAMPLE_RATE // 8000 * 2  # one 8 kHz mulaw byte spans this much 24 kHz PCM16

# Over WebSocket, Duplex needs continuous input: without it the 60 s session idle timeout starts and the model
# never greets (the simulator sends nothing until it hears the assistant). Google's example sends 100 ms of zero PCM
# every 100 ms; we do that whenever no simulator frame has arrived for SILENCE_FEED_GUARD_S.
SILENCE_FEED_GUARD_S = 0.1
SILENCE_CHUNK_S = 0.1
_SILENCE_CHUNK_BYTES = int(INPUT_SAMPLE_RATE * 2 * SILENCE_CHUNK_S)
_SILENCE_CHUNK_B64 = base64.b64encode(b"\x00" * _SILENCE_CHUNK_BYTES).decode("ascii")

# Output queue items: (mulaw chunk, whether that 20 ms chunk is loud, the 24 kHz PCM16 it was made from).
_OutputQueue = asyncio.Queue[tuple[bytes, bool, bytes]]


def build_system_instruction(system_prompt: str, initial_message: str, backchanneling: str) -> str:
    """The realtime system prompt, the greet-first instruction, then Google's backchannel block when it is 'off'.

    Steering blocks must follow the persona, separated by a blank line, verbatim.
    """
    prompts = PromptManager()
    parts = [
        system_prompt.rstrip(),
        prompts.get_prompt("gemini_live_duplex.greeting", initial_message=initial_message).strip(),
    ]
    if backchanneling == "off":
        parts.append(prompts.get_prompt("gemini_live_duplex.backchannel_policy.off").strip())
    return "\n\n".join(parts)


def build_interaction_params(
    *,
    model: str,
    system_instruction: str,
    tools: list[dict[str, Any]],
    voice: str = DEFAULT_VOICE,
    language_code: str | None = None,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    """Build the ``interactions.create`` arguments for a Duplex session."""
    speech: dict[str, Any] = {"voice": voice}
    if language_code:
        speech["language"] = language_code
    generation_config: dict[str, Any] = {"speech_config": [speech]}
    if thinking_level:
        generation_config["thinking_level"] = thinking_level
    params: dict[str, Any] = {
        "model": model,
        # Live interactions must not be stored; cross-session resumption is not supported.
        "store": False,
        "system_instruction": system_instruction,
        "generation_config": generation_config,
    }
    if tools:
        params["tools"] = tools
    return params


def _now_ms() -> int:
    return int(time.time() * 1000)


class GeminiLiveDuplexAssistantServer(AbstractAssistantServer):
    """Assistant server backed by Gemini Live Duplex over the Live Interactions WebSocket.

    Exposes a local WebSocket at ``ws://localhost:{port}/ws`` using the Twilio frame format so the user simulator
    can connect as if talking to Twilio.
    """

    _service_name: str = "Gemini Live Duplex"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        s2s = self.pipeline_config.s2s_params or {}
        for key in ("model", "api_key"):
            if not s2s.get(key):
                raise ValueError(f"s2s_params.{key} is required for {self._service_name}")
        self._model: str = s2s["model"]
        self._api_key: str = s2s["api_key"]
        self._audio_sample_rate = OUTPUT_SAMPLE_RATE

        self._interaction_params = build_interaction_params(
            model=self._model,
            system_instruction=build_system_instruction(
                self._build_system_prompt(), self.initial_message, self.pipeline_config.backchanneling
            ),
            tools=build_function_tools(self.agent),
            voice=s2s.get("voice") or DEFAULT_VOICE,
            language_code=s2s.get("language_code"),
            thinking_level=s2s.get("thinking_level"),
        )

        self._tracker = TurnTracker(language=self.language)
        self._live: Any = None  # the current InteractionWebSocketConnection; replaced on reconnection
        self._interaction_id: str | None = None
        self._started = asyncio.Event()
        self._stream_sid: str = ""
        self._user_speaking = False
        # Whether the simulator has started speaking yet; user-source transcripts opened before that are synthetic.
        self._user_has_spoken = False
        # Monotonic time of the last real user-audio frame received; drives the silence feed and guards against
        # padding the user track mid-utterance (see USER_ACTIVE_GUARD_S).
        self._last_user_audio_mono: float = 0.0
        # Output gate (see FORWARD_SILENCE_HOLD_MS): quiet PCM bytes still allowed out since the last loud chunk.
        self._quiet_bytes_left = 0
        self._speech_tail = SpeechTailRecorder(None)
        self._input_meter = LiveInputMeter(sample_rate=INPUT_SAMPLE_RATE)
        # transcript_id -> "user" / "model", from output.transcript.start (deltas carry only the id).
        self._transcript_sources: dict[str, str] = {}
        self._tool_tasks: set[asyncio.Task[None]] = set()
        self._usage: Any = None

    async def start(self) -> None:
        """Start the FastAPI WebSocket server."""
        if self._running:
            logger.warning("Server already running")
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._fw_log = FrameworkLogWriter(self.output_dir)
        self._metrics_log = MetricsLogWriter(self.output_dir)

        self._app = FastAPI()

        @self._app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            await self._handle_session(websocket)

        @self._app.websocket("/")
        async def websocket_root(websocket: WebSocket):
            await websocket.accept()
            await self._handle_session(websocket)

        config = uvicorn.Config(
            self._app,
            host="0.0.0.0",
            port=self.port,
            log_level="warning",
            lifespan="off",
        )
        self._server = uvicorn.Server(config)
        self._running = True
        self._server_task = asyncio.create_task(self._server.serve())

        while not self._server.started:
            await asyncio.sleep(0.01)

        logger.info(f"{self._service_name} server started on ws://localhost:{self.port}")

    async def _shutdown(self) -> None:
        """Stop the Gemini Live Duplex server."""
        if not self._running:
            return

        self._running = False

        if self._server:
            self._server.should_exit = True
            if self._server_task:
                try:
                    await asyncio.wait_for(self._server_task, timeout=5.0)
                except TimeoutError:
                    self._server_task.cancel()
                    try:
                        await self._server_task
                    except asyncio.CancelledError:
                        pass
                except (asyncio.CancelledError, KeyboardInterrupt):
                    pass
            self._server = None
            self._server_task = None

        logger.info(f"{self._service_name} server stopped on port {self.port}")

    # ── Session ───────────────────────────────────────────────────────

    def _create_client(self) -> genai.Client:
        # Live Interactions exists only on the Developer API, so ignore GOOGLE_GENAI_USE_VERTEXAI (set for
        # gemini_live): with it the SDK would send the API key to Vertex, which 404s on /v1beta/interactions.
        return genai.Client(api_key=self._api_key, vertexai=False, http_options={"api_version": API_VERSION})

    async def _handle_session(self, websocket: WebSocket) -> None:
        """Create the interaction, connect to it, then bridge audio and events until one side ends."""
        logger.info(f"Client connected to {self._service_name} server")

        self._started.clear()
        self._tracker = TurnTracker(language=self.language)
        self._live = None
        self._interaction_id = None
        self._last_user_audio_mono = 0.0
        self._tool_tasks = set()
        self._stream_sid = self.conversation_id
        self._user_speaking = False
        self._user_has_spoken = False
        self._quiet_bytes_left = 0
        self._speech_tail = SpeechTailRecorder(self._fw_log)
        self._input_meter = LiveInputMeter(sample_rate=INPUT_SAMPLE_RATE)
        self._transcript_sources = {}
        self._usage = None

        client = self._create_client()
        try:
            logger.info(f"Creating {self._service_name} interaction (model={self._model})")
            interaction = await client.aio.interactions.create(**self._interaction_params, api_version=API_VERSION)
            self._interaction_id = interaction.id
            self._live = await client.aio.interactions.connect(self._interaction_id, api_version=API_VERSION)
            logger.info(f"{self._service_name} connected (interaction {self._interaction_id})")
            # The model greets on its own (system instruction) once input audio flows.
            self._started.set()

            audio_output_queue: _OutputQueue = asyncio.Queue()
            tasks = [
                asyncio.create_task(self._forward_user_audio(websocket)),
                asyncio.create_task(self._process_live_events(client, audio_output_queue)),
                asyncio.create_task(self._pace_audio_output(websocket, audio_output_queue)),
                asyncio.create_task(self._tick_loop()),
                asyncio.create_task(self._feed_silence()),
            ]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.error(f"Session task failed: {e}")
            for task in done:
                if not task.cancelled() and task.exception():
                    logger.error(f"Session task failed: {task.exception()}")

        except Exception as e:
            logger.error(f"{self._service_name} session error: {e}", exc_info=True)
        finally:
            tool_tasks = list(self._tool_tasks)
            for task in tool_tasks:
                task.cancel()
            # Let cancelled tool calls write their audit responses before the final turns are flushed.
            await asyncio.gather(*tool_tasks, return_exceptions=True)
            if self._live is not None:
                # Duplex keeps a detached session alive (and billed) until its idle timeout, so end it now.
                await self._close_live(self._live, cancel=True)
                self._live = None
            self._write_usage()
            self._emit(self._tracker.finalize(_now_ms()))
            logger.info(f"Client disconnected from {self._service_name} server")

    async def _close_live(self, live: Any, *, cancel: bool) -> None:
        """End one connection leg: cancel the interaction (session end) or just detach the leg (reconnection).

        Falls back to ``detach`` if cancelling fails, so the socket is always closed.
        """
        if cancel:
            try:
                await live.cancel()
                return
            except Exception as e:
                logger.debug(f"Cancelling the interaction failed (it has likely ended): {e}")
        try:
            await live.detach()
        except Exception as e:
            logger.debug(f"Detaching the {self._service_name} connection failed: {e}")

    async def _send(self, event: dict[str, Any]) -> bool:
        """Send one client event; drop it (returning False) while the connection is down or reconnecting."""
        if self._live is None:
            return False
        try:
            await self._live.send(event)
            return True
        except Exception as e:
            logger.debug(f"Dropped {event.get('event_type')} event: {e}")
            return False

    async def _tick_loop(self) -> None:
        """Periodically flush turns that have gone quiet."""
        try:
            while True:
                await asyncio.sleep(TICK_INTERVAL_S)
                self._emit(self._tracker.tick(_now_ms()))
        except asyncio.CancelledError:
            pass

    # ── Input (Twilio WS -> Duplex) ───────────────────────────────────

    async def _feed_silence(self) -> None:
        """Send real-time zero PCM to Duplex whenever no simulator audio is arriving (see SILENCE_FEED_GUARD_S)."""
        next_send = time.monotonic()
        try:
            while True:
                next_send += SILENCE_CHUNK_S
                now = time.monotonic()
                if next_send < now - SILENCE_CHUNK_S:
                    next_send = now  # fell behind (e.g. event-loop stall): do not burst to catch up
                await asyncio.sleep(max(0.0, next_send - now))
                if not self._started.is_set():
                    continue
                if time.monotonic() - self._last_user_audio_mono <= SILENCE_FEED_GUARD_S:
                    continue
                await self._send_input(_SILENCE_CHUNK_B64, _SILENCE_CHUNK_BYTES, "silence")
        except asyncio.CancelledError:
            pass

    async def _send_input(self, audio_b64: str, nbytes: int, source: Literal["user", "silence"]) -> None:
        """Append input audio, unless it is non-speech that would push us ahead of real time.

        Google asks for real-time input. The simulator sends silence in faster-than-real-time bursts and our feed
        fills the gaps between them, so non-speech beyond LIVE_INPUT_MAX_LEAD_S is dropped; the user's speech is
        always sent.
        """
        now = time.monotonic()
        is_speech = source == "user" and self._user_speaking
        if not is_speech and self._input_meter.lead_s(now) > LIVE_INPUT_MAX_LEAD_S:
            self._input_meter.drop(source, nbytes, now)
            return
        if await self._send({"event_type": "input.audio.append", "data": audio_b64}):
            self._input_meter.add(source, nbytes, time.monotonic())

    @staticmethod
    def _event_ms(data: dict[str, Any]) -> int:
        """Wall-clock ms from a simulator event, falling back to now."""
        return int(float(data.get("timestamp_ms") or _now_ms()))

    async def _forward_user_audio(self, websocket: WebSocket) -> None:
        """Read Twilio media frames, record them at 24 kHz, and forward them to Duplex at 16 kHz."""
        try:
            while True:
                raw = await websocket.receive_text()
                data = json.loads(raw)
                event_type = data.get("event")

                if event_type == "start":
                    self._stream_sid = data.get("start", {}).get("streamSid", self.conversation_id)
                    logger.debug(f"Twilio stream started: streamSid={self._stream_sid}")
                    continue

                if event_type == "stop":
                    logger.debug("Twilio stream stopped")
                    break

                if event_type == "user_speech_start":
                    self._user_speaking = True
                    self._user_has_spoken = True
                    self._emit(self._tracker.on_user_speech_start(self._event_ms(data)))
                    continue

                if event_type == "user_speech_stop":
                    self._user_speaking = False
                    # Receive time, as in openai_live (same TurnTracker), so latencies stay comparable. The
                    # bridge's timestamp_ms is wall-clock at the last real chunk, ~0.6 s before this event.
                    self._tracker.on_user_speech_stop(_now_ms())
                    continue

                if event_type != "media":
                    continue

                mulaw_bytes = parse_twilio_media_message(raw)
                if mulaw_bytes is None:
                    continue

                pcm16_24k = mulaw_8k_to_pcm16_24k(mulaw_bytes)
                if not self._tracker.assistant_speaking(_now_ms()):
                    sync_buffer_to_position(self.assistant_audio_buffer, len(self.user_audio_buffer))
                self.user_audio_buffer.extend(pcm16_24k)
                self._last_user_audio_mono = time.monotonic()

                pcm16_16k = mulaw_8k_to_pcm16_16k(mulaw_bytes)
                await self._send_input(base64.b64encode(pcm16_16k).decode("ascii"), len(pcm16_16k), "user")

        except WebSocketDisconnect:
            logger.debug("Twilio WebSocket disconnected")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error forwarding user audio: {e}", exc_info=True)

    # ── Output (Duplex -> Twilio WS at real-time rate) ────────────────

    async def _pace_audio_output(self, websocket: WebSocket, audio_output_queue: _OutputQueue) -> None:
        """Drain audio_output_queue at real-time rate, recording and timing each chunk as it is played.

        Duplex streams ~2-3 s ahead of real time, so audio is recorded, and speech timed, at playout rather than
        on arrival; otherwise the assistant track would run ahead of the caller's.
        """
        next_send_time = time.monotonic()
        try:
            while True:
                try:
                    chunk, loud, pcm16_24k = await asyncio.wait_for(audio_output_queue.get(), timeout=1.0)
                except TimeoutError:
                    continue

                try:
                    await websocket.send_text(create_twilio_media_message(self._stream_sid, chunk))
                except Exception as e:
                    logger.error(f"Error sending audio to Twilio WS: {e}")
                    return
                now_ms = _now_ms()
                self._speech_tail.on_chunk_sent(loud, now_ms)
                latency_s = self._tracker.on_audio_chunk(loud, now_ms)
                if latency_s is not None and self._metrics_log:
                    self._metrics_log.write_latency("model_response", latency_s, self._model)

                # Skip the pad if the user track is actively receiving audio (flag may be stale under
                # jitter) — padding then would inject a mid-utterance chop.
                user_recently_active = (time.monotonic() - self._last_user_audio_mono) <= USER_ACTIVE_GUARD_S
                if not self._user_speaking and not user_recently_active:
                    sync_buffer_to_position(self.user_audio_buffer, len(self.assistant_audio_buffer))
                self.assistant_audio_buffer.extend(pcm16_24k)

                now = time.monotonic()
                if next_send_time <= now:
                    next_send_time = now
                next_send_time += MULAW_CHUNK_DURATION_S
                sleep_duration = next_send_time - time.monotonic()
                if sleep_duration > 0:
                    await asyncio.sleep(sleep_duration)
        except asyncio.CancelledError:
            pass
        finally:
            self._speech_tail.flush()

    async def _on_audio(self, data_b64: str, audio_output_queue: _OutputQueue) -> None:
        """Queue an output audio chunk: speech, plus a short quiet tail after it (see ``_gate_output``)."""
        if not data_b64:
            return
        pcm16_bytes = base64.b64decode(data_b64)
        loud = _rms(pcm16_bytes) >= LOUD_RMS_THRESHOLD
        to_send = self._gate_output(pcm16_bytes, loud)
        if not to_send:
            return
        try:
            mulaw_bytes = pcm16_24k_to_mulaw_8k(to_send)
            for offset in range(0, len(mulaw_bytes), MULAW_CHUNK_SIZE):
                pcm_slice = to_send[
                    offset * _PCM_BYTES_PER_MULAW_BYTE : (offset + MULAW_CHUNK_SIZE) * _PCM_BYTES_PER_MULAW_BYTE
                ]
                chunk_loud = loud and _rms(pcm_slice) >= LOUD_RMS_THRESHOLD
                await audio_output_queue.put((mulaw_bytes[offset : offset + MULAW_CHUNK_SIZE], chunk_loud, pcm_slice))
        except Exception as e:
            logger.error(f"Error converting audio for output queue: {e}")

    def _gate_output(self, pcm: bytes, loud: bool) -> bytes:
        """Return the part of this chunk to forward: all of a loud chunk, or quiet audio within the hold after one."""
        if loud:
            self._quiet_bytes_left = _FORWARD_SILENCE_HOLD_BYTES
            return pcm
        out = pcm[: self._quiet_bytes_left]
        self._quiet_bytes_left -= len(out)
        return out

    # ── Duplex events ─────────────────────────────────────────────────

    async def _process_live_events(self, client: genai.Client, audio_output_queue: _OutputQueue) -> None:
        """Process events until the interaction ends, reconnecting when the server drains the stream leg."""
        try:
            while True:
                reconnect = False
                async for event in self._live.receive():
                    if getattr(event, "event_type", "") == "interaction.requires_reconnection":
                        reconnect = True
                    try:
                        await self._handle_live_event(event, audio_output_queue)
                    except Exception as e:
                        logger.error(f"Error handling event {getattr(event, 'event_type', '?')}: {e}", exc_info=True)
                if not reconnect or self._interaction_id is None:
                    logger.info(f"{self._service_name} interaction ended")
                    return
                logger.info(f"{self._service_name} requested reconnection; reconnecting")
                # The SDK normally closes the drained leg itself; detach explicitly so it is never left open.
                old_live, self._live = self._live, None
                await self._close_live(old_live, cancel=False)
                self._live = await client.aio.interactions.connect(self._interaction_id, api_version=API_VERSION)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error in {self._service_name} event loop: {e}", exc_info=True)

    async def _handle_live_event(self, event: Any, audio_output_queue: _OutputQueue) -> None:
        """Dispatch a single Duplex server event."""
        event_type = getattr(event, "event_type", "")

        match event_type:
            case "output.audio.append":
                await self._on_audio(getattr(event, "data", "") or "", audio_output_queue)

            case "output.transcript.start":
                transcript_id = getattr(event, "transcript_id", None)
                if transcript_id:
                    source = getattr(event, "source", None) or ""
                    if source == "user" and not self._user_has_spoken:
                        # To greet first, Duplex opens with a synthetic user turn derived from the system
                        # instruction (e.g. the greeting text), before any caller audio. It was never said.
                        # The API offers no way to tell it apart (input audio carries no stream_id, and duplex
                        # accepts no text turns), so gate on the simulator's first user_speech_start, which the
                        # bridge sends ahead of that utterance's audio on the same ordered socket.
                        logger.info(f"{self._service_name}: dropping synthetic user transcript {transcript_id}")
                        source = "synthetic"
                    self._transcript_sources[transcript_id] = source

            case "output.transcript.delta":
                # Interim deltas are uncommitted hypotheses; only committed fragments make up the transcript.
                text = getattr(event, "text", None)
                if getattr(event, "transcription_type", None) == "interim" or not text:
                    return
                source = self._transcript_sources.get(getattr(event, "transcript_id", None) or "")
                if source == "user":
                    self._tracker.on_input_transcript(text, _now_ms())
                elif source == "model":
                    self._emit(self._tracker.on_output_transcript(text, _now_ms()))
                else:
                    logger.debug(f"Transcript delta with unknown source dropped: {text!r}")

            case "output.transcript.stop":
                self._transcript_sources.pop(getattr(event, "transcript_id", None) or "", None)

            case "function_call":
                # Whatever was said before the tool call is its own assistant turn.
                self._emit(self._tracker.on_tool_call(_now_ms()))
                task = asyncio.create_task(
                    self._run_tool_call(
                        getattr(event, "call_id", None) or "",
                        getattr(event, "name", None) or "",
                        getattr(event, "arguments", None) or {},
                    )
                )
                self._tool_tasks.add(task)
                task.add_done_callback(self._tool_tasks.discard)

            case "interaction.status_update":
                logger.debug(f"{self._service_name} status: {getattr(event, 'status', None)}")
                if getattr(event, "usage", None) is not None:
                    self._usage = event.usage  # cumulative for the session

            case "interaction.connected" | "interaction.created":
                logger.info(f"{self._service_name} {event_type}")

            case "interaction.completed" | "interaction.cancelled" | "interaction.canceled":
                logger.info(f"{self._service_name} {event_type}")

            case "error":
                logger.error(f"{self._service_name} error: {getattr(event, 'error', event)}")

            case _:
                logger.debug(f"Unhandled {self._service_name} event: {event_type}")

    async def _run_tool_call(self, call_id: str, name: str, arguments: dict[str, Any]) -> None:
        """Run one tool call and send its result; Duplex keeps talking meanwhile, so this runs in its own task."""
        logger.info(f"Tool call: {name}({json.dumps(arguments, ensure_ascii=False)})")
        is_error = False
        try:
            result = await self.execute_tool(name, arguments)
        except asyncio.CancelledError:
            # execute_tool already recorded the call, so complete the audit pair before re-raising.
            self.audit_log.append_tool_response(
                name, {"status": "error", "error_type": "cancelled", "message": "Tool execution was cancelled"}
            )
            raise
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}", exc_info=True)
            result = {"status": "error", "error_type": "execution_error", "message": f"Tool {name} failed: {e}"}
            self.audit_log.append_tool_response(name, result)
            is_error = True
        if self._fw_log:
            self._fw_log.write(
                "tool_call", {"frame": "tool_call", "tool_name": name, "arguments": arguments, "result": result}
            )
        await self._send(
            {"event_type": "function_result", "call_id": call_id, "name": name, "is_error": is_error, "result": result}
        )

    # ── Records ───────────────────────────────────────────────────────

    def _write_usage(self) -> None:
        """Write the session's cumulative token usage, once, at session end."""
        usage = self._usage
        if usage is None or not self._metrics_log:
            return
        prompt_tokens = getattr(usage, "total_input_tokens", 0) or 0
        completion_tokens = getattr(usage, "total_output_tokens", 0) or 0
        if prompt_tokens or completion_tokens:
            self._metrics_log.write_token_usage(
                processor="gemini_live_duplex",
                model=self._model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

    def _emit(self, events: list[TurnEvent]) -> None:
        """Write completed turns to the audit log and framework log."""
        for turn in events:
            if not turn.text:
                continue
            logger.info(f"Turn written ({turn.kind}{', interrupted' if turn.interrupted else ''}): {turn.text[:120]!r}")
            if turn.kind == "user":
                if self._fw_log and turn.timestamp_ms is not None:
                    self._fw_log.turn_start(timestamp_ms=int(turn.timestamp_ms))
                self.audit_log.append_user_input(turn.text, timestamp_ms=turn.timestamp_ms)
            else:
                # Every generated chunk is played (nothing is cut on barge-in), so the model transcript is what
                # the caller heard.
                self.audit_log.append_assistant_output(turn.text, timestamp_ms=turn.timestamp_ms)
                if self._fw_log:
                    self._fw_log.llm_response(turn.text)
                    if turn.interrupted:
                        self._fw_log.s2s_transcript(turn.text)
                    self._fw_log.turn_end(was_interrupted=turn.interrupted)
