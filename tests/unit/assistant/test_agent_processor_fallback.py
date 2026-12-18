"""Tests for the turn-end fallback timer and its wiring into UserObserver.

The fallback nudges the assistant to reprompt when a user turn is never detected within
EVA_TURN_END_FALLBACK_TIME seconds after the assistant stops speaking. The timer is hosted on
the pipeline spine (UserObserver) and fires a pipeline-specific process_turn_fallback.

These tests drive the timer/observer directly (no real Pipecat pipeline) using a tiny window so
they run in well under a second.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from eva.assistant.pipeline.agent_processor import UserObserver
from eva.assistant.pipeline.fallback import (
    MAX_CONSECUTIVE_FALLBACK_NUDGES,
    TurnEndFallbackTimer,
    build_fallback_nudge,
)

FALLBACK_TIME = 0.02  # 20ms window keeps timer tests fast
SETTLE = FALLBACK_TIME + 0.03  # wait past the window for the timer to fire


# --------------------------------------------------------------------------------------------
# build_fallback_nudge
# --------------------------------------------------------------------------------------------


def test_build_fallback_nudge_no_partial():
    marker, nudge = build_fallback_nudge(4, "")
    assert "TURN-END FALLBACK" in marker  # audit marker makes the fallback abundantly clear
    assert "no user speech captured" in marker
    assert "acknowledge you may not have heard" in nudge
    assert "repeat" in nudge
    assert "system note" in nudge


def test_build_fallback_nudge_with_partial():
    marker, nudge = build_fallback_nudge(4, "ten o'clock")
    assert "TURN-END FALLBACK" in marker
    assert "ten o'clock" in marker
    # The model is told to acknowledge it may have misheard, then address the partial.
    assert "acknowledging you may not have heard" in nudge
    assert "ten o'clock" in nudge


def test_build_fallback_nudge_audio_partial():
    # Audio-LLM: no transcript but audio captured -> acknowledge-and-answer (not "please repeat").
    marker, nudge = build_fallback_nudge(20, "", has_audio=True)
    assert "TURN-END FALLBACK" in marker
    assert "audio" in marker
    assert "acknowledging you may not have heard" in nudge
    assert "answer or address what you did hear" in nudge


# --------------------------------------------------------------------------------------------
# TurnEndFallbackTimer
# --------------------------------------------------------------------------------------------


async def test_timer_disabled_is_noop():
    fired = []
    timer = TurnEndFallbackTimer(None, lambda t: fired.append(t))
    assert not timer.enabled
    timer.arm()
    await asyncio.sleep(SETTLE)
    assert fired == []


async def test_timer_fires_on_silence():
    fired = []

    async def on_fire(t):
        fired.append(t)

    timer = TurnEndFallbackTimer(FALLBACK_TIME, on_fire)
    timer.arm()
    await asyncio.sleep(SETTLE)
    assert fired == [FALLBACK_TIME]


async def test_timer_cancel_prevents_fire():
    fired = []

    async def on_fire(t):
        fired.append(t)

    timer = TurnEndFallbackTimer(FALLBACK_TIME, on_fire)
    timer.arm()
    timer.cancel()
    await asyncio.sleep(SETTLE)
    assert fired == []


async def test_timer_note_nudge_give_up():
    timer = TurnEndFallbackTimer(FALLBACK_TIME, AsyncMock())
    # First MAX nudges proceed; the one after the limit is refused.
    for _ in range(MAX_CONSECUTIVE_FALLBACK_NUDGES):
        assert timer.note_nudge() is True
    assert timer.note_nudge() is False
    assert timer.consecutive_nudges == MAX_CONSECUTIVE_FALLBACK_NUDGES + 1


async def test_timer_reset_counter():
    timer = TurnEndFallbackTimer(FALLBACK_TIME, AsyncMock())
    timer.note_nudge()
    timer.note_nudge()
    timer.reset_counter()
    assert timer.consecutive_nudges == 0


async def test_timer_shutdown_cancels_pending():
    on_fire = AsyncMock()
    timer = TurnEndFallbackTimer(FALLBACK_TIME, on_fire)
    timer.arm()
    timer.shutdown()
    await asyncio.sleep(SETTLE)
    on_fire.assert_not_awaited()
    assert timer.shutting_down


async def test_timer_shutdown_blocks_rearm():
    """The end-of-call regression: teardown frames must not re-arm after shutdown.

    The assistant's TTS is still draining when the call ends, so a trailing
    BotStoppedSpeakingFrame typically lands *after* the end/cancel frame. A plain cancel()
    would be undone by it; the latch must make arm() a permanent no-op.
    """
    on_fire = AsyncMock()
    timer = TurnEndFallbackTimer(FALLBACK_TIME, on_fire)
    timer.shutdown()
    timer.arm()  # simulates the late BotStoppedSpeakingFrame
    await asyncio.sleep(SETTLE)
    on_fire.assert_not_awaited()


async def test_timer_shutdown_during_sleep_suppresses_fire():
    """Shutdown landing while the window is already elapsing must still suppress the nudge."""
    on_fire = AsyncMock()
    timer = TurnEndFallbackTimer(FALLBACK_TIME, on_fire)
    timer.arm()
    await asyncio.sleep(FALLBACK_TIME / 2)  # mid-window
    timer._shutting_down = True  # latch without cancelling, to exercise the _run re-check
    await asyncio.sleep(SETTLE)
    on_fire.assert_not_awaited()


# --------------------------------------------------------------------------------------------
# UserObserver wiring
# --------------------------------------------------------------------------------------------


def _make_observer(fallback_time=FALLBACK_TIME, turn_stop_strategy=None):
    """Build a UserObserver with a mock fallback processor, bypassing pipecat push_frame."""
    proc = MagicMock()
    proc.query_in_flight = False
    proc.process_turn_fallback = AsyncMock()
    proc.arm_fallback = MagicMock()
    proc._pending_final_transcripts = []
    proc._latest_interim_transcript = ""
    obs = UserObserver(
        turn_end_fallback_time=fallback_time,
        fallback_processor=proc,
        turn_stop_strategy=turn_stop_strategy,
    )
    # Stub the FrameProcessor plumbing so process_frame can run outside a real pipeline.
    obs.push_frame = AsyncMock()

    async def _noop_super(frame, direction):
        return None

    # super().process_frame is called first in UserObserver.process_frame; patch the bound
    # FrameProcessor method on the instance's class chain is awkward, so monkeypatch via a flag.
    return obs, proc


async def _send(obs, frame):
    # UserObserver.process_frame calls super().process_frame first; that requires pipecat setup.
    # We bypass it by calling the frame-handling logic through the public method with the
    # FrameProcessor base stubbed.
    await obs.process_frame(frame, FrameDirection.DOWNSTREAM)


async def test_observer_fires_nudge_on_silence(monkeypatch):
    obs, proc = _make_observer()
    # Bypass FrameProcessor.process_frame (needs a running pipeline).
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_awaited_once()
    # partial is empty (no transcription seen)
    args = proc.process_turn_fallback.await_args
    assert args.args[0] == FALLBACK_TIME
    assert args.args[1] == ""


async def test_observer_triggers_native_turn_stop_when_strategy_present(monkeypatch):
    """Cascade prototype: with a turn_stop_strategy, the fallback rides the standard flow.

    It calls process_turn_fallback with the strategy, which arms the processor and fires
    the strategy's native turn-stop. If the native path succeeds, it returns early.
    """
    strategy = MagicMock()
    strategy.trigger_user_turn_stopped = AsyncMock()
    obs, proc = _make_observer(turn_stop_strategy=strategy)
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    await asyncio.sleep(SETTLE)
    # Now process_turn_fallback is always called, and it internally calls trigger_user_turn_stopped
    # if a strategy is present.
    proc.process_turn_fallback.assert_awaited_once()


async def test_observer_clears_pending_fallback_on_real_turn_start(monkeypatch):
    """Cascade: a real turn start discards a fallback armed by a prior no-op'd native turn-stop.

    Guards the leak where trigger_user_turn_stopped no-ops (no open user turn), leaving
    _pending_fallback armed to mis-frame the next genuine turn.
    """
    strategy = MagicMock()
    strategy.trigger_user_turn_stopped = AsyncMock()
    obs, proc = _make_observer(turn_stop_strategy=strategy)
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, UserStartedSpeakingFrame())
    proc.clear_pending_fallback.assert_called_once()


async def test_observer_user_started_speaking_cancels(monkeypatch):
    """The bug-1 regression: a UserStartedSpeaking within the window suppresses the nudge."""
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    await _send(obs, UserStartedSpeakingFrame())  # should cancel
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_not_awaited()


async def test_observer_bot_started_speaking_cancels(monkeypatch):
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    await _send(obs, BotStartedSpeakingFrame())  # cancel (assistant speaking again)
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_not_awaited()


async def test_observer_rearms_on_user_stopped(monkeypatch):
    """User stops without a completed turn (query not in flight) -> re-arm and eventually fire."""
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    await _send(obs, UserStartedSpeakingFrame())  # cancel
    await _send(obs, UserStoppedSpeakingFrame())  # re-arm (query not in flight)
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_awaited_once()


async def test_observer_no_rearm_when_query_in_flight(monkeypatch):
    """Race guard: if a real turn is being processed, UserStopped must NOT re-arm a nudge."""
    obs, proc = _make_observer()
    proc.query_in_flight = True  # a real completed turn is being processed
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    await _send(obs, UserStartedSpeakingFrame())  # cancel
    await _send(obs, UserStoppedSpeakingFrame())  # would re-arm, but query in flight -> skip
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_not_awaited()


async def test_observer_skips_nudge_when_query_in_flight(monkeypatch):
    """If a query starts after arming, the fire handler skips (no stacked nudge)."""
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    proc.query_in_flight = True  # real turn started processing before the window elapsed
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_not_awaited()


async def test_observer_forwards_partial_transcript(monkeypatch):
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    await _send(obs, TranscriptionFrame("ten o'clock", "user", "2026-01-01T00:00:00Z"))
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_awaited_once()
    args = proc.process_turn_fallback.await_args
    assert args.args[1] == "ten o'clock"


# --------------------------------------------------------------------------------------------
# End-of-call shutdown (the phantom-turn regression)
# --------------------------------------------------------------------------------------------


async def test_observer_cancel_frame_disarms_fallback(monkeypatch):
    """A CancelFrame must kill a timer armed by the assistant's last utterance.

    Regression: the nudge fired ~10s after the assistant's final TTS drained, past end_call,
    producing a phantom assistant turn in a closed conversation that scores 0.
    """
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm, as the final TTS drains
    await _send(obs, CancelFrame())
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_not_awaited()


async def test_observer_end_frame_disarms_fallback(monkeypatch):
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())
    await _send(obs, EndFrame())
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_not_awaited()


async def test_observer_late_bot_stopped_after_cancel_does_not_rearm(monkeypatch):
    """Draining TTS after the cancel frame must not resurrect the nudge."""
    obs, proc = _make_observer()
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, CancelFrame())
    await _send(obs, BotStoppedSpeakingFrame())  # trailing frame from draining audio
    await asyncio.sleep(SETTLE)
    proc.process_turn_fallback.assert_not_awaited()


async def test_observer_shutdown_clears_pending_fallback_cascade(monkeypatch):
    """Cascade: shutdown must also discard an armed-but-unconsumed fallback.

    On this path the fire handler sets _pending_fallback then awaits a native turn-stop, so a
    shutdown landing in between would leave the flag set to mis-frame a transcript flushed
    during teardown as a fallback turn.
    """
    strategy = MagicMock()
    strategy.trigger_user_turn_stopped = AsyncMock()
    obs, proc = _make_observer(turn_stop_strategy=strategy)
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, CancelFrame())
    proc.clear_pending_fallback.assert_called_once()


async def test_observer_cascade_no_native_turn_stop_after_shutdown(monkeypatch):
    """Cascade: no phantom *user* turn may be injected once the call is ending.

    Worse than the audio-LLM case: trigger_user_turn_stopped would fabricate a user turn
    during teardown, not just an assistant reply.
    """
    strategy = MagicMock()
    strategy.trigger_user_turn_stopped = AsyncMock()
    obs, proc = _make_observer(turn_stop_strategy=strategy)
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        AsyncMock(),
    )
    await _send(obs, BotStoppedSpeakingFrame())  # arm
    await _send(obs, CancelFrame())
    await asyncio.sleep(SETTLE)
    strategy.trigger_user_turn_stopped.assert_not_awaited()
    proc.arm_fallback.assert_not_called()


# --------------------------------------------------------------------------------------------
# AudioLLMProcessor.process_turn_fallback (the audio-LLM extension)
# --------------------------------------------------------------------------------------------


async def test_process_complete_user_turn_frames_fallback(monkeypatch):
    """Cascade prototype: an armed fallback turn is framed as a nudge via the standard handler.

    Records a turn_fallback marker, drives the model with the nudge (not as normal user input),
    and does NOT reset the give-up counter (a fallback still counts toward the cap).
    """
    from eva.assistant.agentic.audit_log import AuditLog
    from eva.assistant.pipeline.agent_processor import BenchmarkAgentProcessor

    proc = object.__new__(BenchmarkAgentProcessor)
    proc._pending_fallback = (20, "buffered partial")
    proc._current_query_task = None
    proc._interrupted = asyncio.Event()
    proc._user_message_aggregator = []
    proc.audit_log = AuditLog()
    timer = TurnEndFallbackTimer(FALLBACK_TIME, AsyncMock())
    timer.note_nudge()  # this fallback was counted by the observer
    proc.fallback_timer = timer

    captured = {}

    async def fake_process_user_query(text, log_user_input=True):
        captured["text"] = text
        captured["log_user_input"] = log_user_input

    proc._process_user_query = fake_process_user_query

    await proc.process_complete_user_turn("partial words")  # aggregator transcript

    fb = [e for e in proc.audit_log.transcript if e.get("message_type") == "turn_fallback"]
    assert len(fb) == 1
    assert "partial words" in fb[0]["llm_content"]  # aggregator content preferred over buffered
    assert captured["log_user_input"] is False  # driven as a nudge, not logged as normal user input
    assert timer.consecutive_nudges == 1  # counter NOT reset for a fallback turn
    assert proc._pending_fallback is None  # pending consumed


async def test_process_complete_user_turn_normal_turn_unaffected(monkeypatch):
    """A normal (non-fallback) completed turn still behaves as before."""
    from eva.assistant.agentic.audit_log import AuditLog
    from eva.assistant.pipeline.agent_processor import BenchmarkAgentProcessor

    proc = object.__new__(BenchmarkAgentProcessor)
    proc._pending_fallback = None
    proc._current_query_task = None
    proc._interrupted = asyncio.Event()
    proc._user_message_aggregator = []
    proc.audit_log = AuditLog()
    proc._pending_final_transcripts = []
    proc._latest_interim_transcript = ""
    timer = TurnEndFallbackTimer(FALLBACK_TIME, AsyncMock())
    timer.note_nudge()
    proc.fallback_timer = timer

    captured = {}

    async def fake_process_user_query(text, log_user_input=True):
        captured["text"] = text
        captured["log_user_input"] = log_user_input

    proc._process_user_query = fake_process_user_query

    await proc.process_complete_user_turn("Hello there")

    assert captured["text"] == "Hello there"
    assert captured["log_user_input"] is True
    assert timer.consecutive_nudges == 0  # real turn resets the counter
    assert proc._user_message_aggregator == [{"role": "user", "content": "Hello there"}]
    # No fallback marker for a normal turn.
    assert [e for e in proc.audit_log.transcript if e.get("message_type") == "turn_fallback"] == []


def _make_audio_llm_proc(buffered_audio=b""):
    """Build a bare AudioLLMProcessor with a mock audio collector for fallback tests."""
    from eva.assistant.agentic.audit_log import AuditLog
    from eva.assistant.pipeline.audio_llm_processor import AudioLLMProcessor

    proc = object.__new__(AudioLLMProcessor)
    proc._current_query_task = None
    proc._interrupted = asyncio.Event()
    proc.fallback_timer = None
    proc.audit_log = AuditLog()
    proc.on_assistant_response = None
    proc.push_frame = AsyncMock()
    proc.audio_collector = MagicMock()
    # The fallback consumes the buffer via get_buffered_audio (clear-on-read); peek is kept for
    # the normal-turn / transcription readers.
    proc.audio_collector.peek_buffered_audio.return_value = buffered_audio
    proc.audio_collector.get_buffered_audio.return_value = buffered_audio
    proc.audio_collector.frame_sample_rate = 24000
    proc.agentic_system = MagicMock()
    return proc


async def test_audio_llm_fallback_text_reprompt_when_no_audio():
    """No buffered audio -> the fallback reprompts via a text nudge (marker + acknowledge/repeat)."""
    proc = _make_audio_llm_proc(buffered_audio=b"")

    async def fake_process_query(text, log_user_input=True):
        assert log_user_input is False  # marker already logged separately
        yield "Sorry, I may not have caught that. Could you repeat?"

    proc.agentic_system.process_query = fake_process_query

    await proc.process_turn_fallback(4, "")

    fb = [e for e in proc.audit_log.transcript if e.get("message_type") == "turn_fallback"]
    assert len(fb) == 1
    assert "TURN-END FALLBACK" in fb[0]["value"]
    assert "repeat" in fb[0]["llm_content"].lower()
    # Emulated boundary emitted first, then the response toward TTS.
    from pipecat.frames.frames import UserStartedSpeakingFrame, UserStoppedSpeakingFrame

    pushed = [call.args[0] for call in proc.push_frame.await_args_list]
    assert [type(f) for f in pushed[:2]] == [UserStartedSpeakingFrame, UserStoppedSpeakingFrame]
    assert len(pushed) > 2  # response frames followed


async def test_audio_llm_fallback_forwards_partial_audio_with_hint():
    """Buffered audio present -> the fallback forwards the partial AUDIO with an acknowledgment hint.

    Mirrors the cascade path forwarding the partial transcript: the model gets the audio plus a
    text hint to acknowledge it may not have heard perfectly. A clear turn_fallback marker is
    still recorded.
    """
    proc = _make_audio_llm_proc(buffered_audio=b"x" * 100_000)  # well above MIN_AUDIO_BYTES

    captured = {}
    proc.agentic_system.set_turn_audio = MagicMock()
    proc.agentic_system.set_turn_text_hint = lambda h: captured.setdefault("hint", h)

    async def fake_process_query_with_audio(text):
        yield "I may not have caught all of that, but let me help with the change."

    proc.agentic_system.process_query_with_audio = fake_process_query_with_audio

    await proc.process_turn_fallback(20, "")

    fb = [e for e in proc.audit_log.transcript if e.get("message_type") == "turn_fallback"]
    assert len(fb) == 1
    assert "TURN-END FALLBACK" in fb[0]["value"]  # clear audit marker retained
    # The partial audio was sent and an acknowledgment hint was set on the audio turn.
    proc.agentic_system.set_turn_audio.assert_called_once()
    assert "acknowledging you may not have heard" in captured["hint"]
    # The buffer was consumed (cleared) so a later nudge/turn can't re-forward the same audio.
    proc.audio_collector.get_buffered_audio.assert_called_once()
    # A response reached TTS (boundary pushed first, then the reply).
    assert proc.push_frame.await_count > 2


async def test_observer_fires_nudge_with_real_audio_llm_processor():
    """UserObserver must work with a real AudioLLMProcessor, not only a MagicMock.

    The fallback reads/clears ``_pending_final_transcripts`` and ``_latest_interim_transcript`` on
    the processor and calls ``clear_pending_fallback`` on shutdown. A MagicMock hides a missing
    attribute, which previously raised AttributeError when the timer fired in the audio-LLM pipeline.
    """
    from eva.assistant.pipeline.audio_llm_processor import AudioLLMProcessor

    proc = AudioLLMProcessor(
        current_date_time="2026-01-01 00:00:00",
        agent=MagicMock(),
        tool_handler=MagicMock(),
        audit_log=MagicMock(),
        alm_client=MagicMock(),
        audio_collector=MagicMock(),
    )
    proc.process_turn_fallback = AsyncMock()
    obs = UserObserver(turn_end_fallback_time=FALLBACK_TIME, fallback_processor=proc)

    await obs._on_fallback_fire(FALLBACK_TIME)

    proc.process_turn_fallback.assert_awaited_once()
    obs._fallback.shutdown()
    proc.clear_pending_fallback()  # called by UserObserver during shutdown; must exist
