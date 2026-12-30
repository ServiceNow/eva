"""Audio bridge for connecting a simulated caller to the assistant WebSocket.

This implements the ElevenLabs AudioInterface to bridge between:
- ElevenLabs (user simulator) generating audio
- Assistant server receiving and responding with audio

Uses JSON + base64 μ-law encoding (Twilio-style protocol).
"""

import asyncio
import base64
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass

import websockets
from websockets.protocol import State as WebSocketState

try:
    import audioop
except ImportError:
    import audioop_lts as audioop

from elevenlabs.conversational_ai.conversation import AudioInterface

from eva.user_simulator.perturbation import AudioPerturbator
from eva.utils.logging import get_logger

logger = get_logger(__name__)


# Audio format constants
PCM_SAMPLE_WIDTH = 2  # 16-bit PCM = 2 bytes per sample
ASSISTANT_SAMPLE_RATE = 8000  # Assistant uses 8kHz μ-law
ELEVENLABS_OUTPUT_RATE = 16000  # ElevenLabs outputs 16kHz PCM
ELEVENLABS_INPUT_FORMAT = "mulaw"  # ElevenLabs configured to accept μ-law 8kHz directly

# Chunk sizes for real-time streaming
SEND_CHUNK_DURATION_MS = 20  # Send 20ms chunks to simulate real-time
SEND_CHUNK_SIZE_PCM = int(ELEVENLABS_OUTPUT_RATE * SEND_CHUNK_DURATION_MS / 1000) * PCM_SAMPLE_WIDTH  # 640 bytes

# Timing constants for silence detection and polling
SILENCE_DETECTION_THRESHOLD_S = 0.2  # 200ms to detect assistant audio end
USER_END_DETECTION_DELAY_INTERVALS = 30  # 600ms (30 x 20ms) - longer to avoid splitting natural pauses
# A gap in user audio shorter than this is held, then caught up (TTS momentarily behind real time);
# a longer one goes out as real-time silence while the end-of-utterance delay runs.
USER_UNDERRUN_GRACE_S = 0.1
USER_CATCHUP_SILENCE_CHUNKS = 0  # Don't send catch-up silence for user - let VAD detect naturally
ASSISTANT_CATCHUP_SILENCE_CHUNKS = 10  # 200ms catch-up silence when assistant stops
FAST_POLL_TIMEOUT_S = 0.005  # 5ms - fast polling during active audio
NORMAL_POLL_TIMEOUT_S = 0.01  # 10ms - normal polling
IDLE_POLL_TIMEOUT_S = 0.1  # 100ms - can wait longer when idle

# Logging intervals (in chunks)
LOG_INTERVAL_SILENCE = 50  # Log every 50 silence chunks (~1s at 20ms)
LOG_INTERVAL_AUDIO_SEND = 200  # Log every 200 sent chunks
LOG_INTERVAL_AUDIO_RECV = 100  # Log every 100 received chunks
LOG_INTERVAL_INPUT_STREAM = 4  # Log every 4 input chunks (~1s at 250ms)


class _FramePacer:
    """Real-time schedule for a run of 20ms frames.

    Targets are absolute (start + n * interval), so time spent sending does not drift the schedule.
    """

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.started_at: float | None = None
        self.sent = 0

    def begin(self, now: float) -> float:
        """Start a new run at ``now``; returns when its first frame is due."""
        self.started_at = now
        self.sent = 0
        return now

    def reset(self) -> None:
        self.started_at = None
        self.sent = 0

    def advance(self) -> float:
        """Count a sent frame; returns when the next one is due."""
        assert self.started_at is not None
        self.sent += 1
        return self.started_at + self.sent * self.interval


@dataclass
class _IdleFrame:
    """A frame the caller's line carries while the caller is not in an utterance (see ``_next_idle_frame``)."""

    kind: str
    send: Callable[[], Awaitable[bool]]
    recorded_as: tuple[str, ...]
    """Tracks that get one frame of silence in its place, to stay aligned with the wire."""


class BotToBotAudioBridge:
    """Provider-neutral audio bridge to the assistant server WebSocket.

    Flow:
    - ElevenLabs generates audio (simulated user) → output() → send to assistant
    - Assistant responds with audio → receive via WebSocket → input_callback() → ElevenLabs hears it

    Sends audio in small 20ms chunks to ensure real-time streaming behavior
    and proper audio synchronization.
    """

    INPUT_FRAMES_PER_BUFFER = 4000  # 250ms @ 16kHz (same as DefaultAudioInterface)
    INPUT_CHUNK_DURATION = 0.25  # 250ms intervals for input callback

    def __init__(
        self,
        websocket_uri: str,
        conversation_id: str,
        record_callback: Callable[[str, bytes], None] | None = None,
        event_logger=None,
        conversation_done_callback: Callable[[str], None] | None = None,
        perturbator: AudioPerturbator | None = None,
        disconnect_reason: str = "elevenlabs_disconnect",
        input_chunk_duration: float = INPUT_CHUNK_DURATION,
        open_mic: bool = False,
    ):
        """Initialize the audio interface.

        Args:
            websocket_uri: The WebSocket URI of the assistant server
            conversation_id: Unique identifier for this conversation
            record_callback: Optional callback for recording audio (source, data)
            event_logger: Optional simulator event logger for audio timing
            conversation_done_callback: Optional callback for signaling conversation end
            perturbator: Optional perturbator to apply to user audio before sending
            disconnect_reason: Terminal reason reported when the assistant WebSocket closes unexpectedly.
            input_chunk_duration: Seconds of assistant audio per input_callback. Each tick holds the
                audio that arrived during it, so this is also how late the caller can hear it.
            open_mic: Stream silence to the assistant while it speaks too, like ambient noise does. The
                assistant records the caller's input contiguously, so a back-channel sent mid-line lands
                at the start of that line unless the stream before it is continuous.
        """
        self.websocket_uri = websocket_uri
        self.conversation_id = conversation_id
        self.record_callback = record_callback
        self.event_logger = event_logger
        self.conversation_done_callback = conversation_done_callback
        self._perturbator = perturbator
        self.disconnect_reason = disconnect_reason
        self.input_chunk_duration = input_chunk_duration
        self._open_mic = open_mic

        self.websocket = None
        self.running = False
        self.receive_task = None
        self.send_task = None
        self.input_stream_task = None

        self.input_callback = None  # Callback for assistant audio for elevenlabs to hear
        self.send_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.audio_buffer: asyncio.Queue[bytes] = asyncio.Queue()

        # Track audio timing state
        self._user_audio_active = False  # simulated_user speaking
        self._assistant_audio_active = False  # assistant speaking
        # A back-channel is playing to the assistant. It is not a user utterance: no start/end events
        # (see ``play_back_channel``).
        self._back_channel_active = False
        self._back_channel_audio = b""  # perturbed PCM still to send
        self._back_channel_done: asyncio.Future[tuple[float, float]] | None = None
        self._back_channel_started_at: float | None = None
        self._user_audio_ended_time = None  # Track when user audio ended for silence sending
        self._assistant_audio_ended_time = None  # Track when assistant audio ended for silence sending
        # Assistant utterances started so far; lets a caller tell whether the assistant spoke while it was busy.
        self.assistant_audio_starts = 0
        # User utterances started so far, and the loop time the latest one's first frame went on the wire.
        self.user_audio_starts = 0
        self.user_audio_started_at: float | None = None
        # Loop time of the last real user-audio chunk sent — used to stamp the
        # user audio_end at the actual end (detection lags it by ~600ms).
        self._last_user_audio_send_time: float | None = None
        # Set when ElevenLabs signals the user agent has finished its utterance
        # (callback_agent_response). Used as the authoritative end-of-turn cue so
        # we still mark end-of-utterance when the audio drains frame-aligned with
        # no leftover partial chunk (otherwise the partial-chunk detector below
        # never fires, no trailing silence is sent, and S2S assistant VADs stall).
        self._user_turn_complete = False

        # Shutdown state
        self._stopping = False
        self._send_errors_logged = 0

        # Latency tracking
        self._latency_measurements: list[float] = []

    async def start_async(self) -> None:
        """Async initialization - connect to assistant WebSocket."""
        self.running = True

        logger.info(f"Connecting to assistant WebSocket: {self.websocket_uri}")
        self.websocket = await websockets.connect(self.websocket_uri)

        # Send connection message (JSON protocol)
        await self.websocket.send(
            json.dumps(
                {
                    "event": "connected",
                    "protocol": "voice-bench-v1",
                    "conversation_id": self.conversation_id,
                }
            )
        )

        # Send start message
        await self.websocket.send(
            json.dumps(
                {
                    "event": "start",
                    "conversation_id": self.conversation_id,
                }
            )
        )

        logger.info("Connected to assistant, starting audio tasks")

        # Start background tasks
        self.receive_task = asyncio.create_task(self._receive_from_assistant())
        self.send_task = asyncio.create_task(self._send_to_assistant())
        self.input_stream_task = asyncio.create_task(self._continuous_input_stream())

    def start(self, input_callback: Callable[[bytes], None]) -> None:
        """Start the audio interface (called by ElevenLabs).

        Args:
            input_callback: Callback that we call with audio from assistant for ElevenLabs to hear
        """
        self.input_callback = input_callback
        logger.info("User simulator audio bridge started with callback")

    def stop(self) -> None:
        """Stop the audio interface (called by ElevenLabs).

        Only signals conversation end here. The WebSocket is kept open so the
        assistant pipeline (Pipecat STT) can finish processing the last user
        utterance. The actual WebSocket close happens later in stop_async().
        """
        logger.info("User simulator audio bridge stop() called")
        self.running = False

        # Signal conversation end but do NOT close the WebSocket yet.
        # The assistant's STT needs the connection alive to finish processing
        # the last user utterance (~4-5 seconds after audio ends).
        if self.conversation_done_callback:
            logger.info("Signaling conversation end: session_ended")
            self.conversation_done_callback("session_ended")

    async def _close_websocket_on_stop(self) -> None:
        """Helper to close WebSocket when stop() is called synchronously."""
        if self.websocket:
            try:
                if self.websocket.state == WebSocketState.OPEN:
                    await self.websocket.send(
                        json.dumps(
                            {
                                "event": "stop",
                                "conversation_id": self.conversation_id,
                            }
                        )
                    )
                    await self.websocket.close()
                    logger.info("WebSocket closed from stop()")
                else:
                    logger.info("WebSocket already closed")
            except Exception as e:
                logger.warning(f"Error closing WebSocket from stop(): {e}")

    async def stop_async(self) -> None:
        """Async cleanup - close WebSocket and cancel tasks."""
        self._stopping = True
        self.running = False

        # Cancel tasks
        for task in [self.receive_task, self.send_task, self.input_stream_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Send stop message and close WebSocket
        if self.websocket:
            try:
                await self.websocket.send(
                    json.dumps(
                        {
                            "event": "stop",
                            "conversation_id": self.conversation_id,
                        }
                    )
                )
            except Exception:
                pass
            await self.websocket.close()
            self.websocket = None

        logger.info("Audio interface stopped")

    def output(self, audio: bytes) -> None:
        """Queue PCM audio generated by the simulated caller.

        Args:
            audio: Raw caller audio bytes (16kHz 16-bit PCM mono)
        """
        if self.running:
            try:
                self.send_queue.put_nowait(self._to_wire(audio))
                if self.record_callback:
                    self.record_callback("user_clean", audio)
            except asyncio.QueueFull:
                logger.warning("Send queue full, dropping audio")

    async def play_back_channel(self, audio: bytes) -> tuple[float, float]:
        """Play a short caller sound ("mhm") to the assistant in real time, without making it an utterance.

        On the wire it sounds like the caller's speech: the perturbator mixes in the same ambient noise, and
        the send loop plays it on the schedule of the silence or ambient noise around it. Unlike ``output``,
        it never goes through ``_on_user_audio_start`` / ``_on_user_audio_end``: no ``user_speech_start`` /
        ``user_speech_stop`` event reaches the assistant, no ``audio_start`` / ``audio_end`` is logged for the
        caller (the metrics postprocessor would read it as the caller taking a turn, or interrupting the
        agent), and the end-of-utterance state is untouched. The assistant only has the audio itself to react
        to, as it would on a real call. The clean user track, which holds what the caller's turns said, gets
        silence in its place.

        Args:
            audio: Raw caller audio bytes (16kHz 16-bit PCM mono)

        Returns:
            (unix time its first frame was sent, unix time its last frame finished playing)
        """
        # Padded before the perturbator, so the tail of the last frame carries ambient noise too.
        frames = -(-len(audio) // SEND_CHUNK_SIZE_PCM)
        padded = audio.ljust(frames * SEND_CHUNK_SIZE_PCM, b"\x00")
        self._back_channel_done = asyncio.get_event_loop().create_future()
        self._back_channel_started_at = None
        self._back_channel_audio = self._to_wire(padded)
        self._back_channel_active = True
        try:
            return await self._back_channel_done
        finally:
            self._back_channel_active = False
            self._back_channel_audio = b""
            self._back_channel_done = None

    async def wait_for_back_channel(self) -> None:
        """Return once any playing back-channel has finished, so caller speech queues after it.

        Shielded: a cancelled waiter must not cancel the playback it waited on. A failed playback
        is the back-channel's own problem, not the waiter's.
        """
        done = self._back_channel_done
        if done is not None and not done.done():
            with suppress(Exception):
                await asyncio.shield(done)

    def _cut_back_channel(self) -> None:
        """Drop the rest of a playing back-channel: a real utterance took over the line."""
        done = self._back_channel_done
        self._back_channel_audio = b""
        if done is not None and not done.done():
            now = time.time()
            done.set_result((self._back_channel_started_at or now, now))

    async def _send_back_channel_frame(self, frame: bytes) -> bool:
        """Send the next back-channel frame; resolves ``play_back_channel`` after the last one."""
        done = self._back_channel_done
        if not await self._send_pcm_frame(frame):
            if done is not None and not done.done():
                done.set_exception(RuntimeError("Back-channel could not be sent: the assistant connection is closed"))
            self._back_channel_audio = b""
            return False
        now = time.time()
        if self._back_channel_started_at is None:
            self._back_channel_started_at = now
        self._back_channel_audio = self._back_channel_audio[len(frame) :]
        if not self._back_channel_audio and done is not None and not done.done():
            done.set_result((self._back_channel_started_at, now + SEND_CHUNK_DURATION_MS / 1000.0))
        return True

    def is_caller_playing(self) -> bool:
        """Return whether caller audio is active or waiting to be sent."""
        return self._user_audio_active or self._back_channel_active or not self.send_queue.empty()

    def is_assistant_playing(self) -> bool:
        """Return whether assistant audio is currently active."""
        return self._assistant_audio_active

    @property
    def assistant_audio_ended_at(self) -> float | None:
        """Return the event-loop timestamp when assistant audio last ended."""
        return self._assistant_audio_ended_time

    def interrupt(self) -> None:
        """Called when ElevenLabs wants to interrupt playback.

        Since this represents a user (not a bot), we don't interrupt.
        The user should be able to keep talking even when the assistant responds.
        """
        # Don't clear the send queue - let the user keep talking
        pass

    @staticmethod
    def _convert_pcm_to_mulaw(pcm_data: bytes) -> bytes:
        """Convert PCM audio to mulaw format for sending to assistant.

        Args:
            pcm_data: 16-bit PCM audio data at 16kHz (from ElevenLabs output)

        Returns:
            mulaw encoded audio data at 8kHz (for assistant)
        """
        try:
            # Downsample from 16kHz to 8kHz
            pcm_8khz, _ = audioop.ratecv(
                pcm_data,
                PCM_SAMPLE_WIDTH,  # 16-bit PCM
                1,  # mono
                ELEVENLABS_OUTPUT_RATE,  # from 16kHz
                ASSISTANT_SAMPLE_RATE,  # to 8kHz
                None,
            )

            # Convert 16-bit PCM to μ-law
            mulaw_data = audioop.lin2ulaw(pcm_8khz, PCM_SAMPLE_WIDTH)
            return mulaw_data
        except Exception as e:
            logger.warning(f"Error converting PCM to mulaw: {e}")
            return b""

    def _should_send_assistant_silence(self) -> bool:
        """Return True if we should send assistant silence (user stopped, waiting for assistant).

        When both timestamps are set (interruption scenario), we send based on which
        party ended more recently - that determines what we're waiting for.
        """
        if self._user_audio_active or self._back_channel_active or self._assistant_audio_active:
            return False
        if self._user_audio_ended_time is None:
            return False
        # If both ended, only send assistant silence if user ended more recently
        if self._assistant_audio_ended_time is not None:
            return self._user_audio_ended_time > self._assistant_audio_ended_time
        return True

    def _should_send_user_silence(self) -> bool:
        """Return True if we should send user silence (assistant stopped, waiting for user).

        When both timestamps are set (interruption scenario), we send based on which
        party ended more recently - that determines what we're waiting for.
        """
        if self._user_audio_active or self._assistant_audio_active:
            return False
        if self._assistant_audio_ended_time is None:
            return False
        # If both ended, only send user silence if assistant ended more recently
        if self._user_audio_ended_time is not None:
            return self._assistant_audio_ended_time > self._user_audio_ended_time
        return True

    def _should_send_ambient_noise(self) -> bool:
        """Return True when ambient noise should stream continuously (user is silent).

        Unlike _should_send_user_silence(), this is not gated on assistant state —
        ambient noise streams to the assistant at all times when the user is not
        speaking, including during assistant speech, to simulate an always-open mic.
        """
        if self._user_audio_active:
            return False
        return self._open_mic or self._has_ambient_noise()

    async def _send_audio_frame(self, mulaw_data: bytes) -> bool:
        """Send an audio frame to the websocket.

        Args:
            mulaw_data: μ-law audio at ASSISTANT_SAMPLE_RATE (8kHz)

        Returns:
            True if sent successfully
        """
        if not self.websocket or not mulaw_data:
            return False
        # Don't attempt to send if websocket is closed or we're stopping
        if self._stopping or self.websocket.state != WebSocketState.OPEN:
            return False
        try:
            audio_base64 = base64.b64encode(mulaw_data).decode("utf-8")
            message = {"event": "media", "conversation_id": self.conversation_id, "media": {"payload": audio_base64}}
            await self.websocket.send(json.dumps(message))
            return True
        except Exception as e:
            logger.warning(f"Error sending audio frame: {e}")
            return False

    # --- Wire layer: caller PCM onto the line. No turn events, no recording. ---

    def _has_ambient_noise(self) -> bool:
        return self._perturbator is not None and self._perturbator.has_ambient_noise

    def _to_wire(self, pcm: bytes) -> bytes:
        """Caller speech as the assistant hears it: with the configured noise and degradation mixed in."""
        return self._perturbator.apply(pcm) if self._perturbator is not None else pcm

    def _filler_pcm(self, chunk_size: int = SEND_CHUNK_SIZE_PCM) -> bytes:
        """What the line carries while the caller is silent: ambient noise if configured, else silence."""
        if self._perturbator is not None and self._perturbator.has_ambient_noise:
            return self._perturbator.get_ambient_chunk(chunk_size)
        return b"\x00" * chunk_size

    async def _send_pcm_frame(self, pcm: bytes) -> bool:
        """Send one frame of 16kHz caller PCM as μ-law. Returns True if it went out."""
        return await self._send_audio_frame(self._convert_pcm_to_mulaw(pcm))

    async def _send_silence_frame(self, chunk_size: int = SEND_CHUNK_SIZE_PCM) -> bool:
        """Send one frame of the caller's silence (ambient noise if configured)."""
        return await self._send_pcm_frame(self._filler_pcm(chunk_size))

    # --- Utterance layer: wire frames that open a caller turn. ---

    async def _send_utterance_frame(self, pcm: bytes) -> bool:
        """Send one frame of a caller utterance, opening the utterance (speech start events) on its first frame."""
        if not self._user_audio_active:
            await self._on_user_audio_start()
        return await self._send_pcm_frame(pcm)

    # --- Idle layer: what the line carries between utterances. ---

    def _next_idle_frame(self, has_pending_speech: bool) -> _IdleFrame | None:
        """Pick the frame the line carries now that the caller is not in an utterance, in priority order.

        None of these are utterances: they never go through ``_on_user_audio_start`` / ``_on_user_audio_end``.
        A back-channel waits for queued speech to go first; its frames already carry the ambient noise
        (see ``play_back_channel``).
        """
        if self._user_audio_active:
            return None
        if self._back_channel_audio and not has_pending_speech:
            return _IdleFrame(
                "back-channel",
                lambda: self._send_back_channel_frame(self._back_channel_audio[:SEND_CHUNK_SIZE_PCM]),
                ("user_clean",),
            )
        # Ambient noise streams at all times (open mic); plain silence only while waiting for the caller.
        if self._should_send_ambient_noise() or self._should_send_user_silence():
            return _IdleFrame("silence", self._send_silence_frame, ("user_clean",))
        return None

    async def _send_catchup_silence(self, source: str, num_chunks: int) -> None:
        """Send catch-up silence frames to cover detection delay.

        Sends chunks at real-time rate (20ms intervals) to maintain proper
        audio timing for STT/VAD systems.

        Args:
            source: "assistant" or "user" - who the silence represents
            num_chunks: Number of 20ms chunks to send
        """
        send_interval = SEND_CHUNK_DURATION_MS / 1000.0  # 20ms
        for i in range(num_chunks):
            await self._send_silence_frame(chunk_size=SEND_CHUNK_SIZE_PCM)
            # Space out chunks at real-time rate (skip delay on last chunk)
            if i < num_chunks - 1:
                await asyncio.sleep(send_interval)

    async def _on_user_audio_start(self) -> None:
        """Handle user audio starting."""
        self._user_audio_active = True
        self._cut_back_channel()
        self._user_audio_ended_time = None
        self.user_audio_starts += 1
        self.user_audio_started_at = asyncio.get_event_loop().time()
        timestamp_ms = time.time()

        if self._assistant_audio_ended_time is not None:
            silence_duration = asyncio.get_event_loop().time() - self._assistant_audio_ended_time
            logger.info(f"🎤 User audio START - stopping user silence after {silence_duration:.2f}s")
            self._assistant_audio_ended_time = None
        if self.event_logger:
            self.event_logger.log_audio_start("simulated_user", timestamp_ms)
        logger.info("🎤 User audio START")

        # Send user_speech_start event to assistant server with timestamp
        if self.websocket and self.websocket.state == WebSocketState.OPEN:
            try:
                await self.websocket.send(
                    json.dumps(
                        {
                            "event": "user_speech_start",
                            "conversation_id": self.conversation_id,
                            "timestamp_ms": str(int(round(timestamp_ms * 1000))),
                        }
                    )
                )
            except Exception as e:
                logger.warning(f"Error sending user_speech_start event: {e}")

    def notify_user_utterance_complete(self) -> None:
        """Arm end-of-turn: the ElevenLabs user agent finished its utterance.

        Called from the client's agent-response callback. The send loop fires
        ``_on_user_audio_end`` once the audio buffer drains, even when no partial
        chunk remains — so trailing silence is always sent for the assistant VAD.
        """
        self._user_turn_complete = True

    async def _on_user_audio_end(self, current_time: float) -> None:
        """Handle user audio ending."""
        self._user_audio_ended_time = current_time
        self._user_audio_active = False
        # Consume the end-of-turn cue so it doesn't carry into the next turn.
        self._user_turn_complete = False
        # Detection lags the real end by ~600ms; stamp at the last real chunk.
        real_end_unix = (
            time.time() - (current_time - self._last_user_audio_send_time)
            if self._last_user_audio_send_time is not None
            else time.time()
        )
        if self.event_logger:
            self.event_logger.log_audio_end("simulated_user", real_end_unix)
        logger.info("🎤 User audio END")

        # Send user_speech_stop event so assistant servers can compute model response latency.
        if self.websocket and self.websocket.state == WebSocketState.OPEN:
            try:
                await self.websocket.send(
                    json.dumps(
                        {
                            "event": "user_speech_stop",
                            "conversation_id": self.conversation_id,
                            # Wall-clock, like user_speech_start: current_time is the event loop's clock.
                            "timestamp_ms": str(int(round(real_end_unix * 1000))),
                        }
                    )
                )
            except Exception as e:
                logger.warning(f"Error sending user_speech_stop event: {e}")
        # Don't send catch-up silence for user audio end - let the continuous
        # silence sending in _send_to_assistant handle it naturally. This avoids
        # blocking and lets the VAD detect end-of-speech from actual silence.
        if USER_CATCHUP_SILENCE_CHUNKS > 0:
            await self._send_catchup_silence("assistant", USER_CATCHUP_SILENCE_CHUNKS)

    def _on_assistant_audio_start(self) -> None:
        """Handle assistant audio starting."""
        if self._user_audio_ended_time is not None:
            latency = asyncio.get_event_loop().time() - self._user_audio_ended_time
            self._latency_measurements.append(latency)
            logger.info(f"✅ Assistant responded after {latency:.2f}s - stopping assistant silence")
            self._user_audio_ended_time = None
        if self._assistant_audio_ended_time is not None:
            self._assistant_audio_ended_time = None
        self._assistant_audio_active = True
        self.assistant_audio_starts += 1
        if self.event_logger:
            self.event_logger.log_audio_start("assistant")
        logger.info("🔊 Assistant audio START")

    async def _on_assistant_audio_end(self) -> None:
        """Handle assistant audio ending (silence detected)."""
        self._assistant_audio_active = False
        # On entry, _assistant_audio_ended_time still holds the last received-chunk
        # loop time (the real end). Detection lags it by SILENCE_DETECTION_THRESHOLD_S,
        # so stamp the event at the real end (in unix time) rather than now.
        loop_now = asyncio.get_event_loop().time()
        real_end_unix = (
            time.time() - (loop_now - self._assistant_audio_ended_time)
            if self._assistant_audio_ended_time is not None
            else time.time()
        )
        if self.event_logger:
            self.event_logger.log_audio_end("assistant", real_end_unix)
        # Now mark detection time for the silence-sending state machine.
        self._assistant_audio_ended_time = loop_now
        logger.info("🔊 Assistant audio END (silence detected)")
        # Send catch-up silence to cover the detection delay for ElevenLabs. Not while the caller is
        # talking (the agent stopped under a barge-in): it would interleave with the caller's frames.
        if (
            ASSISTANT_CATCHUP_SILENCE_CHUNKS > 0
            and not self._should_send_ambient_noise()
            and not self.is_caller_playing()
        ):
            await self._send_catchup_silence("user", ASSISTANT_CATCHUP_SILENCE_CHUNKS)

    async def _continuous_input_stream(self) -> None:
        """Continuously call input_callback at regular intervals.

        This ensures ElevenLabs receives audio input at a steady rate, just like
        from a real microphone. When there's audio from the assistant, we send that.
        When there's no audio, we send silence.
        """
        # Calculate chunk size: μ-law 8kHz is 1 byte per sample (250ms -> 2000 bytes)
        duration = self.input_chunk_duration
        samples_per_chunk = int(ASSISTANT_SAMPLE_RATE * duration)
        # 18 x 20ms silence frames per 250ms tick, kept at that rate for any tick length
        silence_frames_per_tick = 18 * duration / self.INPUT_CHUNK_DURATION
        silence_credit = 0.0
        log_interval = max(1, round(LOG_INTERVAL_INPUT_STREAM * self.INPUT_CHUNK_DURATION / duration))

        logger.info(f"Starting continuous input stream (chunk: {samples_per_chunk} bytes, interval: {duration}s)")

        # Track silence state for faster polling when no audio is available
        consecutive_empty_chunks = 0
        next_tick = asyncio.get_event_loop().time()

        while self.running:
            start_time = asyncio.get_event_loop().time()
            # Absolute schedule, so short ticks don't drift; restart it after a stall rather than burst
            next_tick = next_tick + duration if next_tick + duration > start_time else start_time + duration

            # Collect audio from buffer
            audio_chunk = b""
            try:
                while len(audio_chunk) < samples_per_chunk:
                    remaining_time = next_tick - asyncio.get_event_loop().time()
                    # Use shorter timeout when we've been getting empty buffers (silence mode)
                    if consecutive_empty_chunks > 0:
                        timeout = FAST_POLL_TIMEOUT_S
                    else:
                        timeout = max(NORMAL_POLL_TIMEOUT_S, remaining_time)

                    try:
                        chunk = await asyncio.wait_for(self.audio_buffer.get(), timeout=timeout)
                        audio_chunk += chunk
                        consecutive_empty_chunks = 0  # Reset on successful audio
                    except TimeoutError:
                        # In silence mode with short timeout, keep trying until chunk duration elapsed
                        if consecutive_empty_chunks > 0 and remaining_time > NORMAL_POLL_TIMEOUT_S:
                            continue
                        break
            except Exception as e:
                logger.error(f"Error getting audio from buffer: {e}")

            assistant_silence = False
            # Check if assistant audio has ended (silence detected after threshold)
            if self._assistant_audio_active and self._assistant_audio_ended_time:
                current_time = asyncio.get_event_loop().time()
                if current_time - self._assistant_audio_ended_time > SILENCE_DETECTION_THRESHOLD_S:
                    await self._on_assistant_audio_end()
            else:
                # Pad with silence if needed (μ-law silence = 0xFF)
                if len(audio_chunk) < samples_per_chunk:
                    padding_needed = samples_per_chunk - len(audio_chunk)
                    consecutive_empty_chunks += 1
                    audio_chunk += b"\xff" * padding_needed
                    if padding_needed == samples_per_chunk:
                        assistant_silence = True

            if self.input_callback:
                self.input_callback(audio_chunk)

            # Send assistant silence while waiting for assistant to respond
            # Send in 20ms chunks (same as user silence) for smoother timing
            if assistant_silence and self._should_send_assistant_silence() and not self._should_send_ambient_noise():
                # 250ms / 20ms = 12.5 frames, rounded up to 18 per 250ms to avoid falling behind real-time
                silence_credit += silence_frames_per_tick
                for _ in range(int(silence_credit)):
                    await self._send_silence_frame(chunk_size=SEND_CHUNK_SIZE_PCM)
                silence_credit -= int(silence_credit)
                if consecutive_empty_chunks % log_interval == 1:
                    logger.debug("Sending silence assistant")

            # Maintain steady rate
            sleep_time = next_tick - asyncio.get_event_loop().time()
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

    async def _receive_from_assistant(self) -> None:
        """Receive audio from the assistant server and buffer it."""
        audio_chunks_received = 0

        try:
            async for message in self.websocket:
                if not self.running:
                    break

                try:
                    data = json.loads(message)
                    event = data.get("event", data.get("type", ""))

                    # Handle media (audio) messages
                    if event == "media":
                        payload = data.get("media", {}).get("payload", "")
                        if payload:
                            mulaw_audio = base64.b64decode(payload)
                            if mulaw_audio:
                                # Mark start of assistant audio on first chunk
                                if not self._assistant_audio_active:
                                    self._on_assistant_audio_start()

                                audio_chunks_received += 1
                                self._assistant_audio_ended_time = asyncio.get_event_loop().time()
                                if audio_chunks_received % LOG_INTERVAL_AUDIO_RECV == 1:
                                    logger.debug(
                                        f"← Received audio chunk {audio_chunks_received} ({len(mulaw_audio)} bytes)"
                                    )

                                # Pass μ-law audio directly to ElevenLabs (configured for mulaw input)
                                await self.audio_buffer.put(mulaw_audio)

                    elif event == "transcript":
                        # Assistant sent a transcript (for logging)
                        text = data.get("text", "")
                        logger.debug(f"Assistant transcript: {text}")

                except json.JSONDecodeError:
                    continue
        except websockets.exceptions.ConnectionClosedError as e:
            if e.code == 1012:  # Service restart (manual cancellation)
                logger.info("WebSocket closed due to service restart")
            elif self.running:
                logger.exception(f"Error receiving from assistant: {e}")
        except Exception as e:
            if self.running:
                logger.exception(f"Error receiving from assistant: {e}")
        finally:
            # Mark end of assistant audio if still active
            if self._assistant_audio_active and self.event_logger:
                self._assistant_audio_active = False
                self.event_logger.log_audio_end("assistant")
                logger.info("🔊 Assistant audio END (connection closed)")

            # Signal conversation end if disconnected while still running
            # This handles ElevenLabs disconnect due to timeout or network issues
            if self.running and self.conversation_done_callback:
                # WebSocket closed while conversation was active
                # This indicates ElevenLabs disconnect or network issue
                logger.warning("⚠️ WebSocket closed during active conversation - signaling disconnect")
                self.conversation_done_callback(self.disconnect_reason)

    async def _send_to_assistant(self) -> None:
        """Send audio from queue to assistant in small real-time chunks."""
        pcm_chunk_size = SEND_CHUNK_SIZE_PCM
        send_interval = SEND_CHUNK_DURATION_MS / 1000.0

        pending_audio = b""
        # Separate schedules for the caller's utterance and the idle frames between utterances
        speech = _FramePacer(send_interval)
        idle = _FramePacer(send_interval)
        # Gap in user audio while the utterance is still active (see the gap branch below)
        starved_since: float | None = None
        gap_chunks_sent = 0
        next_send_time = asyncio.get_event_loop().time()

        logger.info(
            f"Starting chunked audio sender (chunk={pcm_chunk_size} bytes, interval={send_interval * 1000:.0f}ms)"
        )

        while self.running:
            try:
                current_time = asyncio.get_event_loop().time()

                # Get more audio from queue
                # Calculate timeout based on time until next send to maintain accurate 20ms intervals
                time_until_next_send = max(0, next_send_time - current_time)
                if (
                    self._user_audio_active
                    or self._back_channel_active
                    or self._user_audio_ended_time is not None
                    or self._assistant_audio_ended_time is not None
                    or pending_audio
                ):
                    # Use remaining time until next send, with a small minimum to avoid busy-waiting
                    timeout = max(0.001, time_until_next_send)
                else:
                    timeout = IDLE_POLL_TIMEOUT_S
                try:
                    pcm_audio = await asyncio.wait_for(self.send_queue.get(), timeout=timeout)
                    pending_audio += pcm_audio
                    starved_since = None  # audio is flowing again: a later starve gets its own grace
                    # Initialize/reset stream start time when audio arrives after idle/silence
                    if speech.started_at is None or not self._user_audio_active:
                        next_send_time = speech.begin(asyncio.get_event_loop().time())
                        idle.reset()
                except TimeoutError:
                    pass

                # Refresh current_time after queue wait for accurate timing
                current_time = asyncio.get_event_loop().time()

                # Send chunks at regular intervals using absolute time targets
                if len(pending_audio) >= pcm_chunk_size and current_time >= next_send_time:
                    # Extract one chunk
                    chunk = pending_audio[:pcm_chunk_size]
                    pending_audio = pending_audio[pcm_chunk_size:]

                    if self.websocket and await self._send_utterance_frame(chunk):
                        self._last_user_audio_send_time = current_time
                        starved_since = None
                        next_send_time = speech.advance()
                        if speech.sent % LOG_INTERVAL_AUDIO_SEND == 0:
                            logger.debug(f"→ Sent audio chunk {speech.sent}")
                        # Real audio resumed: any gap is over
                        gap_chunks_sent = 0

                elif (
                    self._user_audio_active
                    and len(pending_audio) < pcm_chunk_size
                    and self.send_queue.empty()
                    and current_time >= next_send_time
                ):
                    # Gap in user audio while the utterance is active: the utterance ended or TTS is
                    # behind. Keep the line in real time with silence (ambient noise if configured), as
                    # a phone line would, so the assistant's VAD hears the pause the end-of-utterance
                    # delay is timing instead of nothing at all. A gap shorter than USER_UNDERRUN_GRACE_S
                    # is held so late audio catches up without padding chopping the speech; past that,
                    # the frames follow the absolute schedule, so the held ones are backfilled.
                    starved_since = current_time if starved_since is None else starved_since
                    if current_time - starved_since >= USER_UNDERRUN_GRACE_S and self.websocket:
                        if pending_audio:
                            # Leftover partial chunk goes out first, padded, so nothing is reordered behind
                            # the silence. Align to sample boundary (2 bytes per sample).
                            original_len = len(pending_audio)
                            aligned_len = (original_len // PCM_SAMPLE_WIDTH) * PCM_SAMPLE_WIDTH
                            padding = b"\x00" * (pcm_chunk_size - aligned_len)
                            sent = await self._send_pcm_frame(pending_audio[:aligned_len] + padding)
                            if sent:
                                logger.info(f"Sent padded chunk ({original_len} bytes padded to {pcm_chunk_size})")
                                # Stamp at its scheduled slot (when starvation began), not after the grace hold
                                self._last_user_audio_send_time = starved_since
                                pending_audio = b""
                        else:
                            padding = b"\x00" * pcm_chunk_size
                            sent = await self._send_silence_frame()
                        if sent:
                            gap_chunks_sent += 1
                            next_send_time = speech.advance()
                            # Speech is recorded on enqueue (output()); record the padding the wire got
                            if self.record_callback:
                                self.record_callback("user_clean", padding)
                            # End of utterance after the detection delay, once the simulator has signalled the
                            # turn complete. Before that the gap is a stall inside the utterance (e.g. a
                            # barge-in's opener played out before its reply arrives) and must not end it.
                            if gap_chunks_sent >= USER_END_DETECTION_DELAY_INTERVALS and self._user_turn_complete:
                                await self._on_user_audio_end(current_time)
                                # Reset stream timing for next audio stream
                                speech.reset()
                                next_send_time = current_time + send_interval
                                starved_since = None
                                gap_chunks_sent = 0

                # Between utterances the line keeps playing in real time: a back-channel or
                # silence / ambient noise, on one schedule so the wire stays continuous
                # as one gives way to the next (see _next_idle_frame). Recorded tracks get silence in their
                # place, so they stay aligned with the wire.
                # TODO: Rate assistant response to back channel using event timestamp in turn taking (it must talk through the event + some more)
                if (frame := self._next_idle_frame(has_pending_speech=bool(pending_audio))) is not None:
                    if idle.started_at is None:
                        next_send_time = idle.begin(current_time)
                    if current_time >= next_send_time and await frame.send():
                        next_send_time = idle.advance()
                        if self.record_callback:
                            for track in frame.recorded_as:
                                self.record_callback(track, b"\x00" * pcm_chunk_size)
                        if idle.started_at is not None and idle.sent % LOG_INTERVAL_SILENCE == 0:
                            actual_elapsed = current_time - idle.started_at
                            expected_elapsed = idle.sent * send_interval
                            logger.debug(
                                f"Sending {frame.kind}: chunks={idle.sent}, actual={actual_elapsed:.3f}s, expected={expected_elapsed:.3f}s, ratio={actual_elapsed / expected_elapsed:.2f}x"
                            )
                else:
                    idle.reset()

                # Prevent busy-waiting - sleep until next scheduled send time
                if (
                    not pending_audio
                    and not self._user_audio_active
                    and self._user_audio_ended_time is None
                    and self._assistant_audio_ended_time is None
                    and not self._should_send_ambient_noise()
                    and not self._back_channel_active
                ):
                    await asyncio.sleep(NORMAL_POLL_TIMEOUT_S)
                else:
                    sleep_time = max(0, next_send_time - asyncio.get_event_loop().time())
                    if sleep_time > 0:
                        await asyncio.sleep(sleep_time)

            except Exception as e:
                if self.running:
                    logger.error(f"Error sending to assistant: {e}")

        # Send remaining audio on shutdown
        if pending_audio and self.websocket:
            try:
                if await self._send_pcm_frame(pending_audio):
                    logger.info(f"Sent final {len(pending_audio)} bytes on shutdown")
            except Exception as e:
                logger.warning(f"Error sending final audio: {e}")

    def get_latencies(self) -> list[float]:
        """Return accumulated response latency measurements.

        Latency is measured as the time between when the user stops speaking
        and when the assistant's audio response begins.

        Returns:
            List of latency measurements in seconds.
        """
        return self._latency_measurements.copy()


class ElevenLabsAudioInterface(BotToBotAudioBridge, AudioInterface):
    """ElevenLabs SDK adapter around the provider-neutral audio bridge."""
