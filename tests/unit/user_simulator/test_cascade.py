from __future__ import annotations

import asyncio
import base64
import json
import struct
import wave
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from elevenlabs.realtime import RealtimeEvents
from pydantic import ValidationError

from eva.models.config import CascadeSimulatorConfig, PerturbationConfig
from eva.user_simulator.cascade import phrase_cache as phrase_cache_module
from eva.user_simulator.cascade import realtime_reply
from eva.user_simulator.cascade import simulator as cascade_simulator
from eva.user_simulator.cascade import tts as tts_module
from eva.user_simulator.cascade.barge_in import MIN_GAP_MS, BargeIn, trim_silence
from eva.user_simulator.cascade.interruptor import DecisionsInterruptor
from eva.user_simulator.cascade.line_audio import LineAudio, mulaw_wav
from eva.user_simulator.cascade.phrase_cache import OPENER_SOUND, PhraseCache
from eva.user_simulator.cascade.realtime_reply import AGENT_LINE_LABEL as REALTIME_LINE_LABEL
from eva.user_simulator.cascade.realtime_reply import RealtimeReplier
from eva.user_simulator.cascade.realtime_reply import session_config as realtime_session_config
from eva.user_simulator.cascade.simulator import CascadeUserSimulator, Sound, extract_turn
from eva.user_simulator.cascade.stt import OpenAIStreamingSTT, ScribeStreamingSTT
from eva.user_simulator.cascade.tts import TTS_SAMPLE_RATE, CartesiaTTS

GOAL = {
    "high_level_user_goal": "Reset my password.",
    "decision_tree": {
        "must_have_criteria": ["Reset the password."],
        "escalation_behavior": "Escalate if blocked.",
        "nice_to_have_criteria": [],
        "negotiation_behavior": "Accept a valid resolution.",
        "resolution_condition": "The password is reset.",
        "failure_condition": "The password cannot be reset.",
        "edge_cases": [],
    },
    "information_required": ["employee ID"],
    "starting_utterance": "I need to reset my password.",
}

SILENT_PCM = bytes(640)
"""20ms of PCM16 silence."""
LOUD_PCM = b"\x00\x40" * 320
"""20ms of PCM16 well above the silence threshold."""


@pytest.fixture(autouse=True)
def _no_router(monkeypatch):
    monkeypatch.setattr(cascade_simulator, "LiteLLMClient", MagicMock(side_effect=lambda **_: MagicMock()))
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setenv("CARTESIA_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        cascade_simulator,
        "DecisionsInterruptor",
        MagicMock(side_effect=lambda *_, **__: MagicMock(warm_up=AsyncMock(), last_input_tokens=None)),
    )


def _simulator(tmp_path: Path, *, persona_id: int = 1, **kwargs) -> CascadeUserSimulator:
    return CascadeUserSimulator(
        current_date_time="2026-06-05T12:00:00",
        persona_config={"user_persona_id": persona_id},
        goal=GOAL,
        server_url="ws://localhost:9999/ws",
        output_dir=tmp_path,
        agent_id="agent_itsm",
        simulator_config=CascadeSimulatorConfig(model="gpt-test", stt="elevenlabs"),
        **kwargs,
    )


def _tool_message(content: str, *tool_names: str) -> SimpleNamespace:
    calls = [SimpleNamespace(function=SimpleNamespace(name=name)) for name in tool_names]
    return SimpleNamespace(content=content, tool_calls=calls)


async def _chunks(*chunks: bytes):
    for chunk in chunks:
        yield chunk


def _text_stream(*chunks: bytes, received: list[str] | None = None):
    """A fake TTS ``stream``: records each request's text in ``received`` and yields ``chunks`` for each."""

    async def stream(text, voice_id, speed=None):
        if received is not None:
            received.append(text)
        for chunk in chunks:
            yield chunk

    return stream


class _FakeTTSContext:
    """A TTSContext stand-in: collects the text sent to it, and yields ``chunks`` once any has arrived."""

    def __init__(self, chunks: tuple[bytes, ...], received: list[str] | None) -> None:
        self.chunks, self.received = chunks, received
        self.sent: list[str] = []
        self._started = asyncio.Event()

    async def send(self, text: str) -> None:
        self.sent.append(text)
        self._started.set()

    async def finish(self, text: str = "") -> None:
        if text:
            self.sent.append(text)
        if self.received is not None:
            self.received.append("".join(self.sent))
        self._started.set()

    async def audio(self):
        await self._started.wait()
        if self.sent:
            for chunk in self.chunks:
                yield chunk

    def close(self) -> None:
        pass


def _tts_speaks(simulator: CascadeUserSimulator, *chunks: bytes, received: list[str] | None = None) -> list:
    """Fake the caller TTS: whole lines (``stream``) and streamed ones (``context``) both yield ``chunks``.

    ``received`` gets each line's text; the returned list gets each streamed line's context.
    """
    contexts: list[_FakeTTSContext] = []

    def context(**_) -> _FakeTTSContext:
        contexts.append(_FakeTTSContext(chunks, received))
        return contexts[-1]

    simulator._tts.stream = _text_stream(*chunks, received=received)
    simulator._tts.context = context
    return contexts


def _bridge(**attributes) -> MagicMock:
    """A fake audio bridge; its one awaited method is an AsyncMock."""
    bridge = MagicMock(**attributes)
    bridge.wait_for_back_channel = AsyncMock()
    return bridge


def test_config_rejects_non_streaming_stt():
    with pytest.raises(ValidationError, match="streaming STT"):
        CascadeSimulatorConfig(model="gpt-test", stt="elevenlabs", stt_model="scribe_v2")


def test_accent_variants_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="ElevenLabs-specific"):
        _simulator(tmp_path, perturbation_config=PerturbationConfig(accent="french"))


def test_persona_selects_voice(tmp_path):
    config = CascadeSimulatorConfig(model="gpt-test")

    assert _simulator(tmp_path / "f").caller_voice == config.female_voice
    assert _simulator(tmp_path / "m", persona_id=2).caller_voice == config.male_voice


def test_regional_language_uses_base_code(tmp_path):
    simulator = _simulator(tmp_path, language="fr-CA")

    assert simulator._stt.language == "fr"
    assert simulator._tts.language == "fr"


def test_extract_turn_handles_text_and_tool_calls():
    assert extract_turn("```\nHi there.\n```") == ("Hi there.", False)
    assert extract_turn(_tool_message("Bye.", "end_call")) == ("Bye.", True)
    assert extract_turn(_tool_message("", "other")) == ("", False)


def test_messages_flip_roles_into_caller_frame(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._history = [
        {"role": "assistant", "content": "How can I help?"},
        {"role": "user", "content": "Reset my password."},
    ]

    messages = simulator._messages()

    assert messages[0]["role"] == "system"
    assert [m["role"] for m in messages[1:]] == ["user", "assistant"]


def test_system_prompt_is_built_once(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._build_prompt = MagicMock(return_value="prompt")

    simulator._messages()
    simulator._messages()

    simulator._build_prompt.assert_called_once()


@pytest.mark.asyncio
async def test_stt_listens_only_for_final_transcripts(monkeypatch):
    connection = MagicMock(on=MagicMock())
    scribe = MagicMock()
    scribe.return_value.connect = AsyncMock(return_value=connection)
    monkeypatch.setattr("eva.user_simulator.cascade.stt.ScribeRealtime", scribe)
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")

    await stt.start()

    events = [call.args[0] for call in connection.on.call_args_list]
    assert RealtimeEvents.PARTIAL_TRANSCRIPT not in events
    assert RealtimeEvents.COMMITTED_TRANSCRIPT in events


def test_stt_take_returns_the_committed_finals_once():
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")
    stt.expect_commit()

    stt._on_committed({"text": "Hello, how can I help?"})

    assert stt.take() == "Hello, how can I help?"
    assert stt.take() == ""


@pytest.mark.asyncio
async def test_stt_send_raises_after_provider_error():
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")
    stt._on_error({"error": "auth failed"})

    with pytest.raises(RuntimeError, match="auth failed"):
        await stt.send(b"\xff")


@pytest.mark.asyncio
async def test_stt_waits_for_every_pending_commit():
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")
    stt.expect_commit()
    stt.expect_commit()

    stt._on_committed({"text": "One moment."})
    assert not stt.committed_event.is_set()
    stt._on_committed({"text": "I found it."})

    assert stt.committed_event.is_set()
    assert stt.take() == "One moment. I found it."


def test_stt_keeps_final_with_no_commit_outstanding():
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")
    stt._on_committed({"text": "Scribe committed this itself."})

    assert stt.error is None
    assert stt.take() == "Scribe committed this itself."


@pytest.mark.asyncio
async def test_stt_pads_a_commit_that_is_too_short_for_scribe():
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")
    stt._connection = AsyncMock()
    await stt.send(b"\xff" * 80)  # 10ms of audio

    await stt.commit()

    padded = sum(len(base64.b64decode(c.args[0]["audio_base_64"])) for c in stt._connection.send.await_args_list)
    assert padded > 0.3 * 16000 * 2  # exactly 0.3s was rejected as "only 0.30s"
    stt._connection.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_commit_is_queued_behind_the_next_bridge_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "STT_SEND_BYTES", 1)  # every chunk sent as it arrives
    simulator = _simulator(tmp_path)
    simulator._stt = MagicMock(send=AsyncMock(), commit=AsyncMock())
    order: list[str] = []
    simulator._stt.send.side_effect = lambda chunk: order.append(f"send:{chunk.decode()}")
    simulator._stt.commit.side_effect = lambda: order.append("commit")

    simulator._on_assistant_audio(b"speech")
    simulator._request_commit()
    simulator._on_assistant_audio(b"tail")
    simulator._on_assistant_audio(b"silence")
    forwarder = asyncio.create_task(simulator._forward_assistant_audio())
    while simulator._assistant_audio_queue.qsize():
        await asyncio.sleep(0)
    forwarder.cancel()

    assert order == ["send:speech", "send:tail", "commit", "send:silence"]


@pytest.mark.asyncio
async def test_stt_is_sent_in_batches_flushed_before_each_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "STT_SEND_BYTES", 8)
    simulator = _simulator(tmp_path)
    simulator._stt = MagicMock(send=AsyncMock(), commit=AsyncMock())
    order: list[str] = []
    simulator._stt.send.side_effect = lambda chunk: order.append(f"send:{chunk.decode()}")
    simulator._stt.commit.side_effect = lambda: order.append("commit")

    for chunk in (b"abcd", b"efgh", b"ij"):
        simulator._on_assistant_audio(chunk)
    simulator._request_commit()
    simulator._on_assistant_audio(b"kl")
    forwarder = asyncio.create_task(simulator._forward_assistant_audio())
    while simulator._assistant_audio_queue.qsize():
        await asyncio.sleep(0)
    forwarder.cancel()

    # A full batch goes out as it fills; the rest of the segment goes just before its commit.
    assert order == ["send:abcdefgh", "send:ijkl", "commit"]


@pytest.mark.asyncio
async def test_error_signals_assistant_and_ends_with_session_ended(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._stt.start = AsyncMock(side_effect=RuntimeError("boom"))
    simulator._stt.stop = AsyncMock()
    simulator._tts.close = AsyncMock()
    simulator._save_clean_user_audio = MagicMock()
    signaled: list[str | None] = []
    simulator.on_conversation_ending = signaled.append

    assert await simulator.run_conversation() == "error"

    assert signaled == ["error"]
    events = [json.loads(line) for line in (tmp_path / "user_simulator_events.jsonl").read_text().splitlines()]
    assert events[-1]["type"] == "connection_state"
    assert events[-1]["data"]["details"]["reason"] == "error"


@pytest.mark.asyncio
async def test_collect_heard_text_fails_when_the_final_never_arrives(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "TRANSCRIPT_WAIT_SECONDS", 0.01)
    simulator = _simulator(tmp_path)
    simulator._stt.expect_commit()

    with pytest.raises(RuntimeError, match="No final transcript"):
        await simulator._collect_heard_text(asyncio.get_running_loop().time())


def _llm_stream(*deltas: str, message=None):
    """A complete_stream stand-in: text deltas, then the assembled final message."""

    async def stream(**_):
        for delta in deltas:
            yield ("delta", delta)
        yield ("final", (message if message is not None else "".join(deltas), {}))

    return stream


@pytest.mark.asyncio
async def test_take_turn_speaks_whole_line_in_one_request(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._llm.complete_stream = _llm_stream("I have it here, ", "my ID is 42. ", "Thanks.")
    rendered: list[str] = []

    def stream(text, voice_id):
        rendered.append(text)
        return _chunks(b"\x01\x02", b"\x03\x04")

    simulator._tts.stream = stream
    simulator._audio_interface = _bridge()

    hung_up = await simulator._take_turn("What is your employee ID?")

    assert hung_up is False
    assert rendered == ["I have it here, my ID is 42. Thanks."]
    outputs = [call.args[0] for call in simulator._audio_interface.output.call_args_list]
    assert outputs == [b"\x01\x02", b"\x03\x04", b"\x00\x00"]
    simulator._audio_interface.notify_user_utterance_complete.assert_called_once()
    assert simulator._history == [
        {"role": "assistant", "content": "What is your employee ID?"},
        {"role": "user", "content": "I have it here, my ID is 42. Thanks."},
    ]


@pytest.mark.asyncio
async def test_take_turn_asks_to_repeat_untranscribed_speech(tmp_path):
    simulator = _simulator(tmp_path)
    sent: list[list[dict]] = []

    async def stream(messages, **_):
        sent.append(messages)
        yield ("final", ("Sorry, could you repeat that?", {}))

    simulator._llm.complete_stream = stream
    simulator._tts.stream = lambda text, voice_id: _chunks(b"\x01\x02")
    simulator._audio_interface = _bridge()
    simulator._on_assistant_speaks = MagicMock()

    assert await simulator._take_turn(None) is False

    assert sent[0][-1] == {"role": "system", "content": cascade_simulator.INAUDIBLE_NOTE}
    simulator._on_assistant_speaks.assert_not_called()  # nothing made up lands in the transcript
    assert simulator._history == [
        {"role": "assistant", "content": cascade_simulator.INAUDIBLE},
        {"role": "user", "content": "Sorry, could you repeat that?"},
    ]


@pytest.mark.asyncio
async def test_keep_listening_stays_silent_until_the_agent_finishes(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._llm.complete_stream = _llm_stream(message=_tool_message("", "keep_listening"))
    simulator._tts.stream = MagicMock()
    simulator._audio_interface = _bridge()

    assert await simulator._take_turn("Let me check that.") is False

    simulator._tts.stream.assert_not_called()
    simulator._audio_interface.output.assert_not_called()
    assert simulator._history == [{"role": "assistant", "content": "Let me check that."}]


@pytest.mark.asyncio
async def test_keep_listening_is_withheld_after_repeated_waits(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._kept_listening = cascade_simulator.MAX_KEEP_LISTENING_IN_A_ROW
    offered: list[str] = []

    async def stream(*, tools, **_):
        offered.extend(t["function"]["name"] for t in tools)
        yield ("final", ("Okay.", {}))

    simulator._llm.complete_stream = stream
    simulator._tts.stream = MagicMock(return_value=_chunks())
    simulator._audio_interface = _bridge()

    await simulator._take_turn("Anything else?")

    assert offered == ["end_call"]
    assert simulator._kept_listening == 0


@pytest.mark.asyncio
async def test_end_call_without_speech_skips_tts(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._llm.complete_stream = _llm_stream(message=_tool_message("", "end_call"))
    simulator._tts.stream = MagicMock()
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_caller_playing.return_value = False

    assert await simulator._take_turn("Goodbye.") is True
    simulator._tts.stream.assert_not_called()
    simulator._audio_interface.output.assert_not_called()


@pytest.mark.asyncio
async def test_end_call_hangs_up_after_playback(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._llm.complete_stream = _llm_stream("Thanks, bye.", message=_tool_message("Thanks, bye.", "end_call"))
    simulator._tts.stream = MagicMock(return_value=_chunks(b"\x01\x02"))
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_caller_playing.return_value = False

    hung_up = await simulator._take_turn("Your password is reset.")

    assert hung_up is True
    assert simulator._end_reason == "goodbye"


def _trigger() -> BargeIn:
    return BargeIn(decision_ms=0.0, p_interrupt=0.0)


LOUD_MULAW = b"\x10" * 160
"""20ms of 8kHz mu-law well above the silence threshold, as the bridge delivers the agent's audio."""
SILENT_MULAW = b"\xff" * 160
"""20ms of 8kHz mu-law silence."""


def _wav_samples(wav: bytes) -> bytes:
    """The data chunk of a WAV file (the stdlib wave module reads only PCM, not mu-law)."""
    start = wav.index(b"data") + 8
    return wav[start : start + struct.unpack("<I", wav[start - 4 : start])[0]]


def _finals(simulator: CascadeUserSimulator, *texts: str) -> None:
    """Answer each commit the simulator requests with the next of ``texts`` (then ""), as the STT would."""
    remaining = list(texts)
    expect_commit = simulator._stt.expect_commit

    def answered() -> None:
        expect_commit()
        text = remaining.pop(0) if remaining else ""
        asyncio.get_running_loop().call_soon(simulator._stt._on_committed, {"text": text})

    simulator._stt.expect_commit = answered


class _FakeLineSession:
    """A LineSession stand-in: records the barge-in notes it is asked to reply to, then streams ``deltas``."""

    def __init__(self, *deltas: str, before=None) -> None:
        self.deltas = deltas
        self.before = before
        self.notes: list[str] = []

    async def reply(self, note: str):
        self.notes.append(note)
        if self.before is not None:
            await self.before()
        for delta in self.deltas:
            yield ("delta", delta)
        yield ("final", ("".join(self.deltas), {"model": "gpt-realtime-test"}))


def _ready_replier(simulator: CascadeUserSimulator) -> None:
    """A replier whose turn session is open, so a decision that says interrupt can fire."""
    simulator._replier = MagicMock(ready=MagicMock(return_value=True))


def _replier(simulator: CascadeUserSimulator, *sessions: _FakeLineSession) -> MagicMock:
    """Give the simulator a replier whose successive lines are ``sessions``."""
    replier = MagicMock()
    replier.take_line.side_effect = list(sessions)
    simulator._replier = replier
    return replier


@pytest.mark.asyncio
async def test_interrupt_decision_plays_opener_then_reply_once(tmp_path):
    simulator = _simulator(tmp_path)

    async def decide(goal: str, history: list, line_wav: bytes) -> tuple[str, float]:
        await asyncio.sleep(0)  # both requests are in flight before either answers
        return "interrupt", 0.9

    simulator._interruptor.decide = decide
    simulator._opener_phrases.entries = [("Sorry\u2014", b"\x07\x07")]
    session = _FakeLineSession("It's 4471.")
    replier = _replier(simulator, session)
    _tts_speaks(simulator, SILENT_PCM, LOUD_PCM)
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_assistant_playing.return_value = True
    simulator._audio_interface.is_caller_playing.return_value = False
    simulator._line_audio.append(LOUD_MULAW)
    _finals(simulator, "Can I get your employee")

    # Two overlapping decisions both say interrupt; only the first barges in.
    await asyncio.gather(
        simulator._decide("goal", b"wav", 1.0, _trigger()), simulator._decide("goal", b"wav", 1.2, _trigger())
    )

    # The reply's leading silence is dropped, so it follows the opener with no padding.
    outputs = [call.args[0] for call in simulator._audio_interface.output.call_args_list]
    assert [outputs[0], outputs[1].lstrip(b"\x00"), outputs[2]] == [b"\x07\x07", LOUD_PCM.lstrip(b"\x00"), b"\x00\x00"]
    assert len(outputs[1]) > len(LOUD_PCM)  # held off the opener by the minimum gap
    # The line's Realtime session (which heard the line) writes the reply; its final transcript reaches history.
    replier.take_line.assert_called_once()
    [note] = session.notes
    assert '"Sorry—"' in note
    replier.close_later.assert_called_once_with(session)
    assert simulator._history[-2:] == [
        {"role": "assistant", "content": "Can I get your employee"},
        {"role": "user", "content": "Sorry— It's 4471."},  # the opener is part of what the caller said
    ]
    assert simulator._turn_active is False and simulator._hearing_line is False
    assert simulator._line_audio.seconds == 0  # what the agent says next is a new line
    [barge_in] = simulator.barge_ins
    assert (barge_in.heard, barge_in.content, barge_in.p_interrupt) == ("Can I get your employee", "It's 4471.", 0.9)
    assert barge_in.gap_ms is not None


@pytest.mark.asyncio
async def test_interrupted_line_is_logged_as_soon_as_its_final_arrives(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._opener_phrases.entries = [("Wait,", b"\x07\x07")]
    logged: list[str] = []
    simulator._on_assistant_speaks = logged.append

    async def final_lands_first() -> None:
        await asyncio.sleep(0.01)  # the final lands while the reply is still being written
        assert logged == ["Your flight is on the third"]

    _replier(simulator, _FakeLineSession("No, the fourth.", before=final_lands_first))
    _tts_speaks(simulator, LOUD_PCM)
    simulator._audio_interface = _bridge(assistant_audio_starts=0, user_audio_starts=0, user_audio_started_at=None)
    _finals(simulator, "Your flight is on the third")

    await simulator._interrupt(_trigger())

    assert logged == ["Your flight is on the third"]
    assert simulator._history[-2:] == [
        {"role": "assistant", "content": "Your flight is on the third"},
        {"role": "user", "content": "Wait, No, the fourth."},
    ]


@pytest.mark.asyncio
async def test_no_pause_commit_while_the_interrupted_line_is_being_transcribed(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._request_commit = MagicMock()
    bridge = _bridge(assistant_audio_ended_at=None, assistant_audio_starts=0)
    bridge.is_assistant_playing.return_value = False
    bridge.is_caller_playing.return_value = False
    simulator._audio_interface = bridge
    simulator._turn_active = True  # the barge-in is under way
    simulator._hearing_line = True

    runner = asyncio.create_task(simulator._run_turns())
    bridge.is_assistant_playing.return_value = True
    await asyncio.sleep(cascade_simulator.POLL_SECONDS * 2)
    bridge.is_assistant_playing.return_value = False  # the agent stops under the barge-in
    await asyncio.sleep(cascade_simulator.POLL_SECONDS * 3)
    simulator._request_commit.assert_not_called()  # it would close the tail into the interrupted line

    simulator._hearing_line = False
    await asyncio.sleep(cascade_simulator.POLL_SECONDS * 3)
    simulator._conversation_done.set()
    await runner
    simulator._request_commit.assert_called_once()


@pytest.mark.asyncio
async def test_barge_in_opener_is_timed_from_its_first_frame_on_the_wire(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._opener_phrases.entries = [("Sorry—", LOUD_PCM)]
    _replier(simulator, _FakeLineSession("It's 4471."))
    _tts_speaks(simulator, LOUD_PCM)
    bridge = _bridge(assistant_audio_starts=0, user_audio_starts=3, user_audio_started_at=None)
    bridge.is_assistant_playing.return_value = True

    def output(pcm: bytes) -> None:
        if bridge.user_audio_starts == 3:  # the opener starts an utterance, after work that held up the loop
            bridge.user_audio_starts, bridge.user_audio_started_at = 4, 100.7

    bridge.output.side_effect = output
    simulator._audio_interface = bridge
    barge_in = _trigger()
    _finals(simulator, "Can I get your ID?")

    await simulator._interrupt(barge_in)

    assert barge_in.opener_at == pytest.approx(100.7)


@pytest.mark.asyncio
async def test_barge_in_gap_over_the_limit_fails_the_call(tmp_path, monkeypatch):
    simulator = _simulator(tmp_path)
    simulator._opener_phrases.entries = [("Sorry—", LOUD_PCM)]
    _replier(simulator, _FakeLineSession("It's 4471."), _FakeLineSession("It's 4471."))
    _tts_speaks(simulator, LOUD_PCM)
    simulator._audio_interface = _bridge(assistant_audio_starts=0, user_audio_starts=0, user_audio_started_at=None)
    simulator._on_conversation_end = MagicMock()
    _finals(simulator, "Can I get your ID?")

    await simulator._interrupt(_trigger())
    simulator._on_conversation_end.assert_not_called()  # within the limit

    simulator.simulator_config.max_barge_in_gap_ms = 1.0  # every gap is at least MIN_GAP_MS
    await simulator._interrupt(_trigger())
    simulator._on_conversation_end.assert_called_once_with("error")
    assert len(simulator.barge_ins) == 2  # the slow barge-in is still recorded


class _FakeRealtime:
    """A Realtime connection stand-in: records what is sent, in order, and delivers events like a live socket.

    Acknowledgements arrive as soon as items are created (the events an unread socket would pile up);
    ``reply_events`` arrive once a response is requested; ``drop`` loses the connection.
    """

    def __init__(self, *reply_events: SimpleNamespace) -> None:
        self.sent: list[tuple[str, dict]] = []
        self.reply_events = list(reply_events)
        self.closed = False
        self._incoming: asyncio.Queue = asyncio.Queue()

        self.warm_events: list[SimpleNamespace] | None = _warm_events()
        """What a cache-warming (out-of-band) response.create is answered with; None answers nothing."""

        def record(name: str, then=None) -> AsyncMock:
            def send(**kwargs):
                self.sent.append((name, kwargs))
                if then is not None:
                    then(**kwargs)

            return AsyncMock(side_effect=send)

        def acknowledge(**_) -> None:
            self._incoming.put_nowait(SimpleNamespace(type="conversation.item.added"))

        def committed(**_) -> None:
            self._incoming.put_nowait(SimpleNamespace(type="input_audio_buffer.committed", item_id="audio-item"))

        def respond(**kwargs) -> None:
            if kwargs.get("response", {}).get("conversation") == "none":
                for event in self.warm_events or []:
                    self._incoming.put_nowait(event)
                return
            for event in self.reply_events:
                self._incoming.put_nowait(event)

        self.session = SimpleNamespace(update=record("session.update"))
        self.conversation = SimpleNamespace(
            item=SimpleNamespace(create=record("item.create", acknowledge), delete=record("item.delete"))
        )
        self.input_audio_buffer = SimpleNamespace(
            append=record("append"), commit=record("commit", committed), clear=record("clear")
        )
        self.response = SimpleNamespace(create=record("response.create", respond), cancel=record("response.cancel"))

    async def send_raw(self, data: str) -> None:
        event = json.loads(data)
        assert event["type"] == "input_audio_buffer.append"  # the only event sent raw
        self.sent.append(("append", {"audio": event["audio"]}))

    def push(self, event: SimpleNamespace) -> None:
        self._incoming.put_nowait(event)

    def drop(self) -> None:
        self._incoming.put_nowait(ConnectionError("keepalive ping timeout"))

    async def close(self) -> None:
        self.closed = True
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self._events()

    async def _events(self):
        while (event := await self._incoming.get()) is not None:
            if isinstance(event, BaseException):
                raise event
            yield event

    def items(self) -> list[dict]:
        return [kwargs["item"] for name, kwargs in self.sent if name == "item.create"]

    def warm_creates(self) -> list[dict]:
        """The out-of-band (cache-warming) response.create requests."""
        return [
            kwargs
            for name, kwargs in self.sent
            if name == "response.create" and kwargs.get("response", {}).get("conversation") == "none"
        ]

    def reply_creates(self) -> list[dict]:
        """The response.create requests that write the barge-in reply."""
        return [
            kwargs
            for name, kwargs in self.sent
            if name == "response.create" and kwargs.get("response", {}).get("conversation") != "none"
        ]

    def texts(self) -> list[tuple[str, str]]:
        return [(item["role"], item["content"][0]["text"]) for item in self.items()]

    def names(self) -> list[str]:
        return [name for name, _ in self.sent]

    def audio(self) -> bytes:
        return b"".join(base64.b64decode(kwargs["audio"]) for name, kwargs in self.sent if name == "append")


def _realtime_client(*connections: _FakeRealtime, enter=None) -> SimpleNamespace:
    """A client whose successive connects return ``connections`` (or run ``enter``)."""
    enter = enter or AsyncMock(side_effect=list(connections))
    return SimpleNamespace(realtime=SimpleNamespace(connect=lambda model: SimpleNamespace(enter=enter)))


def _warm_events(*, input_tokens: int = 4000, cached_tokens: int = 3800) -> list[SimpleNamespace]:
    """A cache-warming response as Realtime answers it: created, its one token, done, all marked by metadata."""
    response = SimpleNamespace(
        id="warm-response",
        metadata={realtime_reply.PURPOSE_KEY: realtime_reply.CACHE_WARM},
        usage=SimpleNamespace(
            input_tokens=input_tokens, input_token_details=SimpleNamespace(cached_tokens=cached_tokens)
        ),
    )
    return [
        SimpleNamespace(type="response.created", response=response),
        SimpleNamespace(type="response.output_text.delta", delta="Ok", response_id="warm-response"),
        SimpleNamespace(type="response.done", response=response),
    ]


def _reply_events(*deltas: str, input_tokens: int = 42) -> list[SimpleNamespace]:
    return [
        *(SimpleNamespace(type="response.output_text.delta", delta=delta) for delta in deltas),
        SimpleNamespace(
            type="response.done",
            response=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=input_tokens), output=[SimpleNamespace(id="reply-item")]
            ),
        ),
    ]


async def _settle() -> None:
    for _ in range(30):
        await asyncio.sleep(0)


def _line_messages() -> list[dict]:
    return [
        {"role": "system", "content": "CALLER PROMPT"},
        {"role": "user", "content": "How can I help?"},  # the agent, in the caller's frame
        {"role": "assistant", "content": "I need to change my flight."},  # the caller
    ]


@pytest.fixture(autouse=True)
def _unbatched_realtime_audio(monkeypatch):
    """Send line audio as it is fed, so tests can follow it chunk by chunk (batching has its own test)."""
    monkeypatch.setattr(realtime_reply, "APPEND_BATCH_BYTES", 1)


def _realtime_replier(
    *connections: _FakeRealtime, enter=None, messages=None, can_open=lambda: True, warm_cache: bool = True
):
    """A RealtimeReplier on fake connections; ``messages`` is the live conversation list it reads."""
    messages = messages if messages is not None else _line_messages()
    replier = RealtimeReplier("gpt-realtime-test", lambda: list(messages), can_open, api_key="x", warm_cache=warm_cache)
    replier._client = _realtime_client(*connections, enter=enter)
    return replier


async def _reply_to(reply, note: str = "NOTE") -> list:
    return [item async for item in reply.reply(note)]


@pytest.mark.asyncio
async def test_each_agent_turn_gets_its_own_connection_closed_when_the_turn_ends():
    first, second = _FakeRealtime(), _FakeRealtime()
    messages = _line_messages()
    replier = _realtime_replier(first, second, messages=messages)

    await replier.feed(b"a")
    await replier.feed(b"b")
    await _settle()
    replier.end_line()  # answered by a regular turn
    await _settle()
    assert first.closed and "response.cancel" not in first.names()  # nothing was being generated
    messages += [{"role": "user", "content": "What's your code?"}, {"role": "assistant", "content": "ZK3FFW."}]
    await replier.feed(b"c")
    await _settle()

    session = realtime_session_config("CALLER PROMPT")
    assert session["output_modalities"] == ["text"]  # Cartesia speaks; the model only writes
    assert session["audio"]["input"]["turn_detection"] is None  # it never replies on its own
    assert first.sent[0] == second.sent[0] == ("session.update", {"session": session})
    assert first.texts() == [
        ("user", "How can I help?"),
        ("assistant", "I need to change my flight."),
        ("user", REALTIME_LINE_LABEL),
    ]
    # The next turn's connection starts from the whole conversation, as text.
    assert second.texts() == [
        ("user", "How can I help?"),
        ("assistant", "I need to change my flight."),
        ("user", "What's your code?"),
        ("assistant", "ZK3FFW."),
        ("user", REALTIME_LINE_LABEL),
    ]
    assert (first.audio(), second.audio()) == (b"ab", b"c")
    assert not second.closed
    await replier.close()
    assert second.closed


@pytest.mark.asyncio
async def test_line_audio_is_sent_in_batches_and_flushed_before_the_commit(monkeypatch):
    monkeypatch.setattr(realtime_reply, "APPEND_BATCH_BYTES", 480)  # 60ms of 8kHz mu-law
    monkeypatch.setattr(realtime_reply, "MIN_COMMIT_BYTES", 1)
    connection = _FakeRealtime(*_reply_events("Wait."))
    replier = _realtime_replier(connection)
    for _ in range(4):  # 80ms in 20ms bridge chunks
        await replier.feed(LOUD_MULAW)
    await _settle()

    appends = [kwargs for name, kwargs in connection.sent if name == "append"]
    assert len(appends) == 2  # the first chunk opens the line; the next three go as one batch

    await _reply_to(replier.take_line())

    names = [name for name, _ in connection.sent]
    assert names.count("append") == 2 and connection.audio() == LOUD_MULAW * 4  # nothing left behind
    assert names.index("commit") > max(i for i, name in enumerate(names) if name == "append")
    await replier.close()


@pytest.mark.asyncio
async def test_the_connection_is_read_continuously_while_lines_stream():
    connection = _FakeRealtime()
    replier = _realtime_replier(connection)
    await replier.feed(b"a")
    await _settle()

    # Every acknowledgement was consumed: an unread socket stops answering keepalive pings and is dropped.
    assert connection._incoming.empty()
    assert replier._session._events.empty()  # none of them is a reply event
    await replier.close()


@pytest.mark.asyncio
async def test_a_barge_in_commits_the_line_streams_the_reply_then_closes_the_connection(monkeypatch):
    monkeypatch.setattr(realtime_reply, "MIN_COMMIT_BYTES", 1)
    connection = _FakeRealtime(*_reply_events("No, ", "the fourth."))
    replier = _realtime_replier(connection)
    await replier.feed(b"line audio")
    await _settle()
    connection.sent.clear()

    reply = replier.take_line()
    items = await _reply_to(reply, "BARGE-IN NOTE")
    await _settle()

    assert connection.names() == ["commit", "item.create", "response.create"]
    assert connection.texts()[0] == ("system", "BARGE-IN NOTE")
    assert items[:2] == [("delta", "No, "), ("delta", "the fourth.")]
    kind, (text, stats) = items[2]
    assert (kind, text, stats["prompt_tokens"]) == ("final", "No, the fourth.", 42)
    assert connection.closed  # the turn is over; the next line opens its own
    assert replier.take_line() is None
    await replier.close()


@pytest.mark.asyncio
async def test_a_reply_abandoned_mid_generation_is_cancelled_before_the_connection_closes():
    deltas_only = [SimpleNamespace(type="response.output_text.delta", delta="No, ")]  # no response.done yet
    connection = _FakeRealtime(*deltas_only)
    replier = _realtime_replier(connection)
    await replier.feed(b"line")

    async with aclosing(replier.take_line().reply("NOTE")) as reply:
        assert await anext(reply) == ("delta", "No, ")  # e.g. the call ends while the reply is being spoken
    await _settle()

    names = connection.names()
    assert names.index("response.cancel") > names.index("response.create")  # not paid for past this point
    assert connection.closed
    await replier.close()


@pytest.mark.asyncio
async def test_a_barge_in_that_stopped_waiting_requests_no_reply(monkeypatch):
    monkeypatch.setattr(realtime_reply, "REPLY_START_TIMEOUT_SECONDS", 0.01)
    connection = _FakeRealtime(*_reply_events("Late."))
    opened = asyncio.Event()

    async def slow_enter():
        await opened.wait()  # the handshake is still under way when the barge-in gives up
        return connection

    replier = _realtime_replier(enter=slow_enter)
    await replier.feed(b"line")

    with pytest.raises(TimeoutError):
        await _reply_to(replier.take_line())
    opened.set()
    await _settle()

    assert connection.reply_creates() == []  # only the cache warm-up was requested
    assert len(connection.warm_creates()) == 1
    await replier.close()


@pytest.mark.asyncio
async def test_a_call_holds_one_connection_at_a_time_and_close_waits_for_every_one():
    connections = [_FakeRealtime() for _ in range(3)]
    replier = _realtime_replier(*connections)
    for chunk in (b"a", b"b", b"c"):
        await replier.feed(chunk)
        await _settle()
        assert sum(bool(c.sent) and not c.closed for c in connections) == 1  # opened and still open
        replier.end_line()
    await replier.close()

    assert all(c.closed for c in connections) and not replier._sessions


@pytest.mark.asyncio
async def test_a_reply_raises_a_realtime_error_during_the_reply():
    error = SimpleNamespace(type="error", error=SimpleNamespace(message="rate limited"))
    replier = _realtime_replier(_FakeRealtime(error))
    await replier.feed(b"line")

    with pytest.raises(RuntimeError, match="rate limited"):
        await _reply_to(replier.take_line())
    await replier.close()


@pytest.mark.asyncio
async def test_a_dropped_connection_takes_no_audio_and_the_reply_reopens_it_with_the_line():
    dropped, fresh = _FakeRealtime(), _FakeRealtime(*_reply_events("Wait, that's wrong."))
    replier = _realtime_replier(dropped, fresh)
    await replier.feed(b"one ")
    await _settle()
    dropped.drop()  # e.g. a keepalive ping timeout
    await _settle()
    await replier.feed(b"two")  # dropped quietly: a broken connection never fails the call
    await _settle()

    reply = replier.take_line()
    items = await _reply_to(reply)

    assert dropped.audio() == b"one "
    assert fresh.audio() == b"one two"  # the whole line, sent at once
    assert fresh.texts()[:2] == [("user", "How can I help?"), ("assistant", "I need to change my flight.")]
    assert items[-1][1][0] == "Wait, that's wrong."
    await replier.close()


@pytest.mark.asyncio
async def test_a_turn_whose_connection_failed_to_open_does_not_stop_the_next(monkeypatch):
    monkeypatch.setattr(realtime_reply, "CONNECT_RETRY_DELAY_SECONDS", 0)
    connection = _FakeRealtime()
    replier = _realtime_replier(enter=AsyncMock(side_effect=[OSError("a"), OSError("b"), connection]))
    await replier.feed(b"a")
    await _settle()
    replier.end_line()

    await replier.feed(b"b")
    await _settle()

    assert connection.texts()[-1] == ("user", REALTIME_LINE_LABEL) and connection.audio() == b"b"
    await replier.close()


@pytest.mark.asyncio
async def test_a_failed_connect_is_retried_once(monkeypatch):
    monkeypatch.setattr(realtime_reply, "CONNECT_RETRY_DELAY_SECONDS", 0)
    connection = _FakeRealtime()
    enter = AsyncMock(side_effect=[OSError("timed out during opening handshake"), connection])
    replier = _realtime_replier(enter=enter)

    await replier.feed(b"line")
    await _settle()

    assert connection.audio() == b"line" and replier._session._broken is None
    await replier.close()


@pytest.mark.asyncio
async def test_a_reply_fails_only_when_no_connection_can_be_opened(monkeypatch):
    monkeypatch.setattr(realtime_reply, "CONNECT_RETRY_DELAY_SECONDS", 0)
    replier = _realtime_replier(enter=AsyncMock(side_effect=OSError("refused")))
    await replier.feed(b"line")
    await _settle()

    with pytest.raises(OSError, match="refused"):
        await _reply_to(replier.take_line())
    await replier.close()


@pytest.mark.asyncio
async def test_each_turn_session_warms_the_cache_over_exactly_the_conversation():
    connection = _FakeRealtime(*_reply_events("No, ", "the fourth."))
    replier = _realtime_replier(connection)
    await replier.feed(LOUD_MULAW)
    await _settle()

    (warm,) = connection.warm_creates()
    request = warm["response"]
    item_ids = [item["id"] for item in connection.items()]
    assert request["input"] == [{"type": "item_reference", "id": item_id} for item_id in item_ids]
    assert connection.items()[-1]["content"][0]["text"] == REALTIME_LINE_LABEL  # the prefix the reply will have
    assert (request["max_output_tokens"], request["output_modalities"]) == (1, ["text"])
    names = connection.names()
    assert names.index("response.create") < names.index("append")  # the line audio comes after the cached prefix
    assert connection.reply_creates() == []  # nothing is written until a barge-in asks

    items = await _reply_to(replier.take_line())

    assert items[:2] == [("delta", "No, "), ("delta", "the fourth.")]  # the warm-up's token never reaches it
    stats = items[-1][1][1]
    assert stats["cache_warm"] == {"input_tokens": 4000, "cached_tokens": 3800}
    await replier.close()


@pytest.mark.asyncio
async def test_a_failed_cache_warm_up_leaves_the_session_usable():
    connection = _FakeRealtime(*_reply_events("Wait."))
    connection.warm_events = None
    replier = _realtime_replier(connection)
    await replier.feed(LOUD_MULAW)
    await _settle()
    (warm,) = connection.warm_creates()
    error = SimpleNamespace(message="max_output_tokens too low", event_id=warm["event_id"])
    connection.push(SimpleNamespace(type="error", error=error))
    await _settle()

    assert replier.ready()  # only the cache went cold
    items = await _reply_to(replier.take_line())
    assert items[-1][1][0] == "Wait."
    assert items[-1][1][1]["cache_warm"] == {"error": "max_output_tokens too low"}
    await replier.close()


@pytest.mark.asyncio
async def test_with_interruption_caching_off_no_session_warms_the_cache():
    connection = _FakeRealtime(*_reply_events("Wait."))
    replier = _realtime_replier(connection, warm_cache=False)
    await replier.feed(LOUD_MULAW)
    await _settle()

    assert connection.warm_creates() == []
    assert replier.ready()
    items = await _reply_to(replier.take_line())
    assert items[-1][1][0] == "Wait."
    assert items[-1][1][1]["cache_warm"] is None
    await replier.close()


@pytest.mark.asyncio
async def test_a_connection_reopened_at_the_barge_in_does_not_warm_the_cache():
    broken, reopened = _FakeRealtime(), _FakeRealtime(*_reply_events("Wait."))
    replier = _realtime_replier(broken, reopened)
    await replier.feed(LOUD_MULAW)
    await _settle()
    broken.drop()
    await _settle()

    await _reply_to(replier.take_line())

    assert reopened.warm_creates() == []  # the reply processes the same tokens now
    assert len(reopened.reply_creates()) == 1
    await replier.close()


@pytest.mark.asyncio
async def test_the_line_is_committed_periodically_and_a_short_remainder_is_not_committed(monkeypatch):
    monkeypatch.setattr(realtime_reply, "APPEND_BATCH_BYTES", 160)  # every bridge chunk goes out on its own
    connection = _FakeRealtime(*_reply_events("Wait."))
    replier = _realtime_replier(connection)
    chunks = realtime_reply.COMMIT_EVERY_BYTES // len(LOUD_MULAW) * 2 + 2  # two commits' worth, plus 40ms
    for _ in range(chunks):
        await replier.feed(LOUD_MULAW)
    await _settle()

    assert connection.names().count("commit") == 2  # committed as heard, while the agent talks

    session = replier.take_line()
    await _reply_to(session)

    assert connection.names().count("commit") == 2  # 40ms is under Realtime's 100ms minimum: not committed
    await replier.close()


@pytest.mark.asyncio
async def test_a_barge_in_commits_what_is_left_of_the_line_since_the_last_periodic_commit():
    connection = _FakeRealtime(*_reply_events("Wait."))
    replier = _realtime_replier(connection)
    for _ in range(realtime_reply.MIN_COMMIT_BYTES // len(LOUD_MULAW)):  # exactly 100ms
        await replier.feed(LOUD_MULAW)
    await _settle()
    assert "commit" not in connection.names()

    session = replier.take_line()
    await _reply_to(session)

    names = connection.names()
    assert names.index("commit") < len(names) - 1 - names[::-1].index("response.create")  # before the reply's
    await replier.close()


@pytest.mark.asyncio
async def test_a_reply_on_a_line_with_no_audio_does_not_commit_an_empty_buffer():
    connection = _FakeRealtime(*_reply_events("Sorry?"))
    replier = _realtime_replier(connection, can_open=lambda: False)
    replier._start_line()  # a barge-in with nothing heard of the line

    items = await _reply_to(replier.take_line())

    assert "commit" not in [name for name, _ in connection.sent]  # Realtime rejects an empty commit
    assert items[-1][1][0] == "Sorry?"
    await replier.close()


@pytest.mark.asyncio
async def test_a_line_is_held_during_a_caller_turn_and_starts_once_it_ends():
    connection = _FakeRealtime()
    caller_turn = [True]
    replier = _realtime_replier(connection, can_open=lambda: not caller_turn[0])

    await replier.feed(b"a")  # the agent starts its next line while the caller's turn is still being written
    await _settle()
    assert connection.sent == []
    caller_turn[0] = False
    await replier.feed(b"b")  # started now, with history that includes the caller's turn
    await _settle()

    assert connection.texts()[-1] == ("user", REALTIME_LINE_LABEL)
    assert connection.audio() == b"ab"
    await replier.close()


@pytest.mark.asyncio
async def test_a_held_line_has_no_session_to_hand_a_barge_in():
    connection = _FakeRealtime()
    replier = _realtime_replier(connection, can_open=lambda: False)
    await replier.feed(b"a")

    assert not replier.ready()  # so no decision on it fires
    assert replier.take_line() is None
    assert connection.sent == []
    await replier.close()


@pytest.mark.asyncio
async def test_a_line_opens_its_session_only_once_it_could_be_interrupted(tmp_path):
    simulator = _simulator(tmp_path)  # interruption_min_seconds 2.0: the session opens 1s into the line
    simulator._caller_turns = simulator.simulator_config.interruption_first_turn
    replier = simulator._replier
    replier._start_line = MagicMock()

    for _ in range(49):  # 0.98s of speech
        simulator._line_audio.append(LOUD_MULAW)
        await replier.feed(LOUD_MULAW)
    replier._start_line.assert_not_called()  # a line this short is never interrupted

    simulator._line_audio.append(LOUD_MULAW)
    await replier.feed(LOUD_MULAW)
    replier._start_line.assert_called_once()
    await replier.close()


def test_realtime_sessions_open_only_where_a_barge_in_is_possible(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = CascadeSimulatorConfig(
        model="gpt-test", interruption_first_turn=2, interruption_max_per_call=1
    )
    assert not simulator._barge_in_possible()  # before the first interruptible agent turn
    simulator._caller_turns = 2
    assert simulator._barge_in_possible()
    simulator._barge_in_count = 1
    assert not simulator._barge_in_possible()  # the per-call cap is reached
    simulator._barge_in_count, simulator._hung_up = 0, True
    assert not simulator._barge_in_possible()


@pytest.mark.asyncio
async def test_only_the_line_reaches_the_realtime_session(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "STT_SEND_BYTES", 1)
    simulator = _simulator(tmp_path)
    simulator._stt = MagicMock(send=AsyncMock(), commit=AsyncMock())
    simulator._replier = MagicMock(feed=AsyncMock())

    simulator._on_assistant_audio(SILENT_MULAW)  # before the agent starts speaking
    simulator._on_assistant_audio(LOUD_MULAW)
    forwarder = asyncio.create_task(simulator._forward_assistant_audio())
    while simulator._assistant_audio_queue.qsize():
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    forwarder.cancel()

    simulator._replier.feed.assert_awaited_once_with(LOUD_MULAW)
    assert simulator._stt.send.await_count == 2  # the STT still hears everything


def test_ending_a_line_starts_the_next_one_afresh(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._replier = MagicMock()
    simulator._line_audio.append(LOUD_MULAW)

    simulator._end_line()

    assert simulator._line_audio.seconds == 0
    simulator._replier.end_line.assert_called_once()


@pytest.mark.asyncio
async def test_barge_in_reply_streams_its_text_into_one_context_as_it_is_written(tmp_path):
    simulator = _simulator(tmp_path)
    deltas = [" My ID is 4471, ", "and my name ", "is Sam. Thanks."]
    audio = b"\x00\x10" * 320
    sent_before_audio: list[int] = []

    class _Context(_FakeTTSContext):
        async def audio(self):
            await self._started.wait()
            sent_before_audio.append(len(self.sent))  # Cartesia starts speaking while the reply is written
            yield audio

    class _Session(_FakeLineSession):
        def __init__(self, *chunks: str) -> None:
            super().__init__(*chunks)
            self.delivered: list[str] = []

        async def reply(self, note: str):
            for delta in self.deltas:
                self.delivered.append(delta)
                yield ("delta", delta)
                await asyncio.sleep(0)
            yield ("final", ("".join(self.deltas), {"model": "gpt-realtime-test"}))

    session = _Session(*deltas)
    contexts: list[_Context] = []
    simulator._tts.context = lambda **_: contexts.append(_Context((), None)) or contexts[-1]
    simulator._audio_interface = _bridge()
    barge_in = _trigger()
    barge_in.play_opener("Sorry\u2014", b"", now=0.0)

    message, _, spoke = await simulator._speak_barge_in(session, "note", barge_in)

    # One context gets each delta verbatim (the reply's leading space dropped); Cartesia decides where to speak.
    [context] = contexts
    assert context.sent == ["My ID is 4471, ", "and my name ", "is Sam. Thanks."]
    assert sent_before_audio == [1]
    outputs = [call.args[0] for call in simulator._audio_interface.output.call_args_list]
    assert outputs == [audio]
    assert spoke and barge_in.content == "My ID is 4471, and my name is Sam. Thanks."


def test_barge_in_times_the_gap_after_the_opener():
    barge_in = _trigger()
    barge_in.decision_ms = 150.0
    barge_in.play_opener("Sorry\u2014", bytes(TTS_SAMPLE_RATE // 5 * 2), now=10.2)  # 200ms opener

    barge_in.text_at = 10.45  # the reply model's first text
    assert barge_in.audible(SILENT_PCM, now=10.55) == b""
    assert barge_in.audible(SILENT_PCM + LOUD_PCM, now=10.6) == LOUD_PCM
    latency = barge_in.record()

    assert latency.decision_ms == 150.0
    assert latency.gap_ms == pytest.approx(200.0)  # opener ended at 10.4, reply audible at 10.6
    # The split, from the opener's start: model to first text, then TTS to first audio.
    assert (latency.opener_ms, latency.first_text_ms, latency.first_audio_ms) == pytest.approx((200.0, 250.0, 400.0))


def test_barge_in_reply_ready_before_opener_ends_is_padded_to_the_min_gap():
    barge_in = _trigger()
    barge_in.play_opener("Sorry\u2014", bytes(TTS_SAMPLE_RATE * 2), now=0.1)  # 1s opener

    assert barge_in.audible(LOUD_PCM, now=0.5) == bytes(round(MIN_GAP_MS / 1000 * TTS_SAMPLE_RATE) * 2) + LOUD_PCM
    assert barge_in.record().gap_ms == pytest.approx(MIN_GAP_MS)


def test_barge_in_reply_just_after_opener_is_padded_only_the_rest_of_the_way():
    barge_in = _trigger()
    barge_in.play_opener("Sorry\u2014", bytes(TTS_SAMPLE_RATE * 2), now=0.0)  # 1s opener

    assert barge_in.audible(LOUD_PCM, now=1.05) == bytes(round(0.08 * TTS_SAMPLE_RATE) * 2) + LOUD_PCM
    assert barge_in.record().gap_ms == pytest.approx(MIN_GAP_MS)


def test_trim_silence_keeps_only_loud_windows():
    assert trim_silence(SILENT_PCM + LOUD_PCM + SILENT_PCM) == LOUD_PCM


def test_line_audio_drops_leading_silence_but_keeps_pauses():
    line = LineAudio()
    line.append(SILENT_MULAW)
    assert line.seconds == 0

    line.append(LOUD_MULAW)
    line.append(SILENT_MULAW)
    assert line.seconds == pytest.approx(0.04)

    assert _wav_samples(line.wav()) == LOUD_MULAW + SILENT_MULAW
    line.clear()
    assert line.seconds == 0


def test_line_audio_wav_keeps_only_the_most_recent_part():
    line = LineAudio()
    for _ in range(50):  # 1s
        line.append(LOUD_MULAW)

    assert len(_wav_samples(line.wav(max_seconds=0.5))) == 4000
    assert line.seconds == pytest.approx(1.0)  # not taken


def test_line_audio_is_sent_as_the_mu_law_it_arrived_in():
    wav = mulaw_wav(b"\x10\x20\x30")

    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert struct.unpack("<I", wav[4:8])[0] == len(wav) - 8
    fmt, channels, rate, byte_rate, block_align, bits = struct.unpack("<HHIIHH", wav[20:36])
    assert (fmt, channels, rate, byte_rate, block_align, bits) == (7, 1, 8000, 8000, 1, 8)
    assert _wav_samples(wav) == b"\x10\x20\x30"


@pytest.mark.asyncio
async def test_no_interrupt_while_caller_is_speaking(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._interruptor.decide = AsyncMock(return_value=("interrupt", 0.9))
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_assistant_playing.return_value = True
    simulator._audio_interface.is_caller_playing.return_value = True

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    simulator._audio_interface.output.assert_not_called()


def test_forced_interruptions_hit_every_nth_agent_turn_after_enough_speech(tmp_path):
    simulator = _simulator(tmp_path)
    assert not simulator._forces_interruption(4, 99.0)  # off by default
    simulator.simulator_config = CascadeSimulatorConfig(
        model="gpt-test", forced_interruption_every_turns=5, forced_interruption_after_seconds=5.0
    )

    forced = [turn for turn in range(15) if simulator._forces_interruption(turn, 5.0)]
    assert forced == [4, 9, 14]
    assert not simulator._forces_interruption(4, 4.0)
    assert simulator._forces_interruption(4, 6.0)  # a later poll still fires if the first could not


@pytest.mark.asyncio
async def test_forced_decision_barges_in_over_a_keep_listening_verdict(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._interruptor.decide = AsyncMock(return_value=("keep_listening", 0.1))
    simulator._opener_phrases.entries = [("Sorry—", b"\x07\x07")]
    _replier(simulator, _FakeLineSession("It's 4471."))
    _tts_speaks(simulator, LOUD_PCM)
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_assistant_playing.return_value = True
    simulator._audio_interface.is_caller_playing.return_value = False
    _finals(simulator, "Can I get your employee")
    trigger = _trigger()
    trigger.forced = True

    await simulator._decide("goal", b"wav", 1.0, trigger)

    simulator._interruptor.decide.assert_awaited_once()  # the real decision is still made
    [barge_in] = simulator.barge_ins
    assert (barge_in.forced, barge_in.p_interrupt) == (True, 0.1)
    assert simulator._caller_turns == 1


class _FakeCartesiaSocket:
    """A Cartesia TTS WebSocket: answers each context, once its input is finished, on that context.

    ``respond`` gets the finishing request with the context's whole transcript, and returns the events for it,
    or None to drop the socket instead of answering. Inputs with ``continue: true`` are only collected.
    """

    def __init__(self, respond) -> None:
        self.respond = respond
        self.requests: list[dict] = []
        self._text: dict[str, str] = {}
        self._incoming: asyncio.Queue = asyncio.Queue()

    async def send(self, data: str) -> None:
        request = json.loads(data)
        self.requests.append(request)
        if request.get("cancel"):
            return
        context = request["context_id"]
        self._text[context] = self._text.get(context, "") + request["transcript"]
        if request["continue"]:
            return
        events = self.respond({**request, "transcript": self._text[context]})
        if events is None:
            self._incoming.put_nowait(ConnectionError("dropped"))
            return
        for event in events:
            self._incoming.put_nowait(json.dumps({**event, "context_id": request["context_id"]}))

    async def close(self) -> None:
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self._events()

    async def _events(self):
        while (event := await self._incoming.get()) is not None:
            if isinstance(event, BaseException):
                raise event
            yield event


def _cartesia_sockets(monkeypatch, *sockets: _FakeCartesiaSocket) -> list[dict]:
    """Serve ``sockets`` to successive connects; returns the connect calls' kwargs."""
    connects: list[dict] = []
    queue = list(sockets)

    async def connect(url, **kwargs):
        connects.append({"url": url, **kwargs})
        return queue.pop(0)

    monkeypatch.setattr(tts_module.websockets, "connect", connect)
    monkeypatch.setattr(tts_module, "WS_RETRY_DELAY_SECONDS", 0.0)
    return connects


async def _collect(chunks) -> list[bytes]:
    return [chunk async for chunk in chunks]


def _audio_events(*pcm: bytes) -> list[dict]:
    chunks = [{"type": "chunk", "data": base64.b64encode(data).decode(), "done": False} for data in pcm]
    return [*chunks, {"type": "done", "done": True}]


@pytest.mark.asyncio
async def test_websocket_tts_multiplexes_requests_on_one_socket(monkeypatch):
    socket = _FakeCartesiaSocket(lambda request: _audio_events(request["transcript"].encode()[:3], b"\x09"))
    connects = _cartesia_sockets(monkeypatch, socket)
    tts = CartesiaTTS("sonic-3.6", api_key="key")

    async def render(text: str, **kwargs) -> list[bytes]:
        return [chunk async for chunk in tts.stream(text, voice_id="v", **kwargs)]

    first, rest = await asyncio.gather(render("abc"), render("xyz", speed=1.1))

    assert (first, rest) == ([b"ab", b"c\x09"], [b"xy", b"z\x09"])  # sample-aligned across chunks, per context
    assert len(connects) == 1 and connects[0]["additional_headers"]["X-API-Key"] == "key"
    contexts = {request["context_id"] for request in socket.requests}
    assert len(contexts) == 2 and all(request["continue"] is False for request in socket.requests)
    # Normal turns speak at the voice's natural speed; CALLER_SPEED is reserved for barge-ins.
    assert "generation_config" not in socket.requests[0]
    assert socket.requests[1]["generation_config"] == {"speed": 1.1}
    # A whole line is complete at once: no buffer cap, so normal-turn requests are unchanged.
    assert all("max_buffer_delay_ms" not in request for request in socket.requests)
    await tts.close()


@pytest.mark.asyncio
async def test_websocket_tts_streams_a_line_into_one_context_as_it_is_written(monkeypatch):
    socket = _FakeCartesiaSocket(lambda request: _audio_events(request["transcript"].encode()))
    _cartesia_sockets(monkeypatch, socket)
    tts = CartesiaTTS("sonic-3.6", language="fr-CA", api_key="key")
    context = tts.context(voice_id="v", speed=1.1)

    audio = asyncio.create_task(_collect(context.audio()))
    for text in ("No, ", "the fifth."):  # an even byte count: the fake echoes the text back as PCM16
        await context.send(text)
    await context.finish()

    assert b"".join(await audio) == b"No, the fifth."
    assert [(r["transcript"], r["continue"]) for r in socket.requests] == [
        ("No, ", True),
        ("the fifth.", True),
        ("", False),  # closes the input
    ]
    # Every input of a context repeats its fields unchanged, as Cartesia requires.
    assert (
        len({json.dumps({k: v for k, v in r.items() if k not in ("transcript", "continue")}) for r in socket.requests})
        == 1
    )
    assert socket.requests[0]["language"] == "fr" and socket.requests[0]["generation_config"] == {"speed": 1.1}
    # Streamed text is spoken once Cartesia has held it this long, not only at the sentence's end.
    assert all(r["max_buffer_delay_ms"] == tts_module.STREAM_BUFFER_DELAY_MS for r in socket.requests)
    await tts.close()


@pytest.mark.asyncio
async def test_a_streamed_line_with_no_text_says_nothing(monkeypatch):
    socket = _FakeCartesiaSocket(lambda request: _audio_events(b"\x01\x02"))
    _cartesia_sockets(monkeypatch, socket)
    tts = CartesiaTTS("sonic-3.6", api_key="key")
    context = tts.context(voice_id="v")

    audio = asyncio.create_task(_collect(context.audio()))
    await context.finish()

    assert await audio == [] and socket.requests == []
    await tts.close()


@pytest.mark.asyncio
async def test_a_streamed_line_whose_socket_dropped_before_audio_is_resent_whole(monkeypatch):
    dropping = _FakeCartesiaSocket(lambda request: None)
    healthy = _FakeCartesiaSocket(lambda request: _audio_events(request["transcript"].encode()))
    connects = _cartesia_sockets(monkeypatch, dropping, healthy)
    tts = CartesiaTTS("sonic-3.6", api_key="key")
    context = tts.context(voice_id="v")

    audio = asyncio.create_task(_collect(context.audio()))
    await context.send("Hold ")
    await context.finish("on.")  # the socket drops as the input closes, before any audio
    assert b"".join(await audio) == b"Hold on."

    assert len(connects) == 2
    assert [(r["transcript"], r["continue"]) for r in healthy.requests] == [("Hold on.", False)]
    await tts.close()


@pytest.mark.asyncio
async def test_websocket_tts_raises_on_an_error_event(monkeypatch):
    error = {"type": "error", "title": "Bad request", "message": "bad voice", "status_code": 400, "done": True}
    _cartesia_sockets(monkeypatch, _FakeCartesiaSocket(lambda request: [error]))
    tts = CartesiaTTS("sonic-3.6", api_key="key")

    with pytest.raises(RuntimeError, match="bad voice"):
        [chunk async for chunk in tts.stream("Hi", voice_id="v")]
    await tts.close()


@pytest.mark.asyncio
async def test_websocket_tts_retries_a_line_whose_socket_dropped_before_audio(monkeypatch):
    dropping = _FakeCartesiaSocket(lambda request: None)
    healthy = _FakeCartesiaSocket(lambda request: _audio_events(b"\x01\x02"))
    connects = _cartesia_sockets(monkeypatch, dropping, healthy)
    tts = CartesiaTTS("sonic-3.6", api_key="key")

    assert [chunk async for chunk in tts.stream("Hi", voice_id="v")] == [b"\x01\x02"]
    assert len(connects) == 2 and len(healthy.requests) == 1
    await tts.close()


@pytest.mark.asyncio
async def test_websocket_tts_reopens_a_dropped_socket_before_the_next_line(monkeypatch):
    first = _FakeCartesiaSocket(lambda request: _audio_events(b"\x01\x02"))
    second = _FakeCartesiaSocket(lambda request: _audio_events(b"\x03\x04"))
    connects = _cartesia_sockets(monkeypatch, first, second)
    tts = CartesiaTTS("sonic-3.6", api_key="key")
    await tts.connect()

    first._incoming.put_nowait(ConnectionError("idle timeout"))  # dropped between lines
    await _settle()

    assert len(connects) == 2 and tts._ws is second  # reopened at once, not when the next line needs it
    assert [chunk async for chunk in tts.stream("Hi", voice_id="v")] == [b"\x03\x04"]
    await tts.close()


@pytest.mark.asyncio
async def test_stt_ignores_errors_from_its_own_close():
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")
    stt._connection = MagicMock(close=AsyncMock(side_effect=lambda: stt._on_error({"error": "sent 1000 (OK)"})))
    await stt.stop()
    assert stt.error is None


@pytest.mark.asyncio
async def test_stt_sends_bridge_mulaw_as_16k_pcm16():
    stt = ScribeStreamingSTT("scribe_v2_realtime", api_key="x")
    stt._connection = MagicMock(send=AsyncMock())
    for _ in range(50):
        await stt.send(b"\xff" * 160)  # 20ms of 8kHz mu-law silence each, 1s total
    sent = sum(len(base64.b64decode(c.args[0]["audio_base_64"])) for c in stt._connection.send.call_args_list)
    # 1s of 16kHz PCM16 is 32000 bytes; the resampler carries a sample of state between chunks.
    assert abs(sent - 32000) <= 4


@pytest.mark.asyncio
async def test_assistant_line_spoken_during_caller_turn_gets_its_own_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "TURN_SETTLE_SECONDS", 0)
    monkeypatch.setattr(cascade_simulator, "POLL_SECONDS", 0)
    simulator = _simulator(tmp_path)
    # The caller's own speech clears the end time, as the real bridge does on user audio start.
    bridge = _bridge(assistant_audio_starts=0, assistant_audio_ended_at=None)
    bridge.is_assistant_playing.return_value = False
    bridge.is_caller_playing.return_value = False
    simulator._audio_interface = bridge
    simulator._request_commit = MagicMock()
    simulator._collect_heard_text = AsyncMock(side_effect=["What is your ID?", "One moment."])
    simulator.event_logger = MagicMock()
    heard: list[str] = []

    async def take_turn(text):
        heard.append(text)
        if len(heard) == 1:
            bridge.assistant_audio_starts += 1  # "One moment." starts and ends while the caller replies
            return False
        return True

    simulator._take_turn = take_turn

    async def first_pause():
        # Seed the loop as if the assistant just finished its first line.
        bridge.is_assistant_playing.return_value = True
        await asyncio.sleep(0)
        bridge.is_assistant_playing.return_value = False

    seeder = asyncio.create_task(first_pause())
    await asyncio.wait_for(simulator._run_turns(), timeout=1)
    await seeder

    assert heard == ["What is your ID?", "One moment."]
    simulator.event_logger.log_event.assert_called_with("assistant_spoke_during_caller_turn", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_stops_first", [True, False])
async def test_agent_speech_the_caller_talked_over_and_the_agent_dropped_gets_no_reply(
    tmp_path, monkeypatch, agent_stops_first
):
    monkeypatch.setattr(cascade_simulator, "TURN_SETTLE_SECONDS", 0)
    monkeypatch.setattr(cascade_simulator, "POLL_SECONDS", 0.001)
    simulator = _simulator(tmp_path)
    bridge = _bridge(assistant_audio_starts=0, assistant_audio_ended_at=None)
    bridge.is_assistant_playing.return_value = False
    bridge.is_caller_playing.return_value = False
    simulator._audio_interface = bridge
    simulator._request_commit = MagicMock()
    simulator._collect_heard_text = AsyncMock(side_effect=["What is your ID?", "Would you like the paid change?"])
    simulator.event_logger = MagicMock()
    replied_to: list[str] = []

    async def take_turn(text):
        replied_to.append(text)
        if len(replied_to) == 1:
            # The agent goes on while the caller's reply is written, and the caller's reply starts over it.
            bridge.assistant_audio_starts += 1
            bridge.is_assistant_playing.return_value = True
            bridge.is_caller_playing.return_value = True
            simulator._agent_talked_over = True  # as the forwarder marks agent audio under a caller utterance
        return False

    simulator._take_turn = take_turn

    async def call() -> None:
        bridge.is_assistant_playing.return_value = True  # the agent's first line
        await asyncio.sleep(0.02)
        bridge.is_assistant_playing.return_value = False
        while not replied_to:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.02)
        if agent_stops_first:
            bridge.is_assistant_playing.return_value = False  # the agent yields to the caller
            await asyncio.sleep(0.02)
            bridge.is_caller_playing.return_value = False
        else:
            bridge.is_caller_playing.return_value = False
            await asyncio.sleep(0.02)
            bridge.is_assistant_playing.return_value = False  # the agent talked on past the caller
        await asyncio.sleep(0.05)
        simulator._conversation_done.set()

    await asyncio.gather(simulator._run_turns(), call())

    if agent_stops_first:
        assert replied_to == ["What is your ID?"]  # the agent answers the caller next; no reply, no repeat request
        assert simulator._history[-1] == {"role": "assistant", "content": "Would you like the paid change?"}
        simulator.event_logger.log_event.assert_any_call(
            "agent_talked_over", {"text": "Would you like the paid change?", "speech_seconds": 0.0}
        )
    else:
        assert replied_to == ["What is your ID?", "Would you like the paid change?"]


@pytest.mark.asyncio
async def test_a_barge_in_records_the_agent_speech_its_decision_did_not_hear(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._interruptor.decide = AsyncMock(return_value=("interrupt", 0.95))
    simulator._can_interrupt = MagicMock(return_value=True)
    simulator._interrupt = AsyncMock()
    _ready_replier(simulator)
    for _ in range(50):  # 1s of the line heard by the time the verdict lands
        simulator._line_audio.append(LOUD_MULAW)

    barge_in = _trigger()
    await simulator._decide("goal", b"wav", 0.6, barge_in)  # the decision heard the first 0.6s

    simulator._interrupt.assert_awaited_once_with(barge_in)
    assert barge_in.missed_ms == pytest.approx(400.0)
    assert barge_in.record().missed_ms == pytest.approx(400.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("forced", [False, True])
async def test_no_barge_in_fires_without_an_open_reply_session(tmp_path, forced):
    simulator = _simulator(tmp_path)
    simulator._interruptor.decide = AsyncMock(return_value=("interrupt", 0.95))
    simulator._can_interrupt = MagicMock(return_value=True)
    simulator._interrupt = AsyncMock()
    simulator._replier = MagicMock(ready=MagicMock(return_value=False))  # e.g. its handshake timed out
    simulator.event_logger = MagicMock()

    await simulator._decide("goal", b"wav", 3.0, BargeIn(decision_ms=0.0, p_interrupt=0.0, forced=forced))

    simulator._interrupt.assert_not_awaited()  # no opener with nothing able to follow it
    [(name, decision)] = [c.args for c in simulator.event_logger.log_event.call_args_list]
    assert name == "interruption_decision" and (decision["reply_ready"], decision["fired"]) == (False, False)


@pytest.mark.asyncio
async def test_a_turn_session_is_ready_only_once_open_and_while_unbroken():
    connection = _FakeRealtime()
    opened = asyncio.Event()

    async def slow_enter():
        await opened.wait()
        return connection

    replier = _realtime_replier(enter=slow_enter)
    await replier.feed(b"a")
    await _settle()
    assert not replier.ready()  # still connecting
    opened.set()
    await _settle()
    assert replier.ready()
    connection.drop()
    await _settle()
    assert not replier.ready()
    await replier.close()


@pytest.fixture(autouse=True)
def _fresh_phrase_renders(monkeypatch):
    """Phrases rendered by one test are never served to another."""
    monkeypatch.setattr(phrase_cache_module, "_rendered", {})


class _CountingTTS:
    """Renders each phrase as LOUD_PCM, counting the requests per (voice, phrase)."""

    model, language = "sonic-test", "en"

    def __init__(self, fail_first: bool = False) -> None:
        self.requests: list[tuple[str, str]] = []
        self.fail_first = fail_first

    async def stream(self, text: str, *, voice_id: str, speed=None):
        self.requests.append((voice_id, text))
        await asyncio.sleep(0)  # calls starting together all ask before the first render finishes
        if self.fail_first and len(self.requests) == 1:
            raise RuntimeError("Cartesia 429")
        yield LOUD_PCM


@pytest.mark.asyncio
async def test_calls_starting_together_share_one_render_of_each_phrase():
    tts = _CountingTTS()
    caches = [PhraseCache(["Sorry—", "Wait—"]) for _ in range(6)]

    await asyncio.gather(*(cache.render(tts, "voice-f") for cache in caches))
    await PhraseCache(["Sorry—"]).render(tts, "voice-m")  # another voice is its own render

    assert sorted(tts.requests) == [("voice-f", "Sorry—"), ("voice-f", "Wait—"), ("voice-m", "Sorry—")]
    assert all(cache.entries == [("Sorry—", LOUD_PCM), ("Wait—", LOUD_PCM)] for cache in caches)


@pytest.mark.asyncio
async def test_a_failed_render_is_retried_by_the_next_call():
    tts = _CountingTTS(fail_first=True)
    with pytest.raises(RuntimeError, match="429"):
        await PhraseCache(["Sorry—"]).render(tts, "voice-f")

    cache = PhraseCache(["Sorry—"])
    await cache.render(tts, "voice-f")

    assert len(tts.requests) == 2 and cache.entries == [("Sorry—", LOUD_PCM)]


def test_line_audio_counts_only_speech_level_audio_as_speech():
    line = LineAudio()
    line.append(LOUD_MULAW)
    line.append(SILENT_MULAW)  # a pause within the line is part of it, but not speech
    line.append(LOUD_MULAW)

    assert (line.seconds, line.speech_seconds) == (pytest.approx(0.06), pytest.approx(0.04))
    line.clear()
    assert line.speech_seconds == 0


def test_barge_in_replies_use_the_lowest_reasoning_effort():
    assert realtime_session_config("x")["reasoning"] == {"effort": "minimal"}


@pytest.mark.asyncio
async def test_repeated_untranscribed_agent_lines_fail_the_call(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "TURN_SETTLE_SECONDS", 0)
    monkeypatch.setattr(cascade_simulator, "POLL_SECONDS", 0)
    simulator = _simulator(tmp_path)
    bridge = _bridge(assistant_audio_starts=0, assistant_audio_ended_at=None)
    bridge.is_caller_playing.return_value = False
    simulator._audio_interface = bridge
    simulator._request_commit = MagicMock()
    simulator.event_logger = MagicMock()

    async def untranscribed_speech(committed_at):
        for _ in range(10):  # 0.2s of speech-level audio heard, but no words transcribed
            simulator._line_audio.append(LOUD_MULAW)
        return ""

    simulator._collect_heard_text = untranscribed_speech
    turns: list[str | None] = []

    async def take_turn(text):
        turns.append(text)
        bridge.assistant_audio_starts += 1  # the agent repeats itself, still untranscribed
        return False

    simulator._take_turn = take_turn
    bridge.is_assistant_playing.side_effect = [True, *[False] * 1000]

    with pytest.raises(RuntimeError, match="2 agent lines in a row"):
        await asyncio.wait_for(simulator._run_turns(), timeout=1)

    assert turns == [None]  # asked to repeat once, then gave up


@pytest.mark.asyncio
async def test_agent_audio_with_nothing_audible_said_gets_no_reply_or_repeat_request(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "TURN_SETTLE_SECONDS", 0)
    monkeypatch.setattr(cascade_simulator, "POLL_SECONDS", 0)
    simulator = _simulator(tmp_path)
    bridge = _bridge(assistant_audio_starts=0, assistant_audio_ended_at=None)
    bridge.is_caller_playing.return_value = False
    simulator._audio_interface = bridge
    simulator._request_commit = MagicMock()
    simulator.event_logger = MagicMock()

    async def burst(committed_at):
        simulator._line_audio.append(LOUD_MULAW)  # 20ms above the silence level: a click, not a word
        simulator._line_audio.append(SILENT_MULAW)
        simulator._conversation_done.set()
        return ""

    simulator._collect_heard_text = burst
    simulator._take_turn = AsyncMock()
    bridge.is_assistant_playing.side_effect = [True, *[False] * 1000]

    await asyncio.wait_for(simulator._run_turns(), timeout=1)

    simulator._take_turn.assert_not_awaited()
    assert simulator._history == []
    simulator.event_logger.log_event.assert_called_once_with("agent_non_speech_audio", {"speech_seconds": 0.02})


def _decisions(requests: list[dict], noul: float = 0.2) -> httpx.AsyncClient:
    """A Decisions API stand-in answering every request's question with ``noul``."""

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append({"headers": dict(request.headers), "body": json.loads(request.content)})
        return httpx.Response(
            200, json={"answers": {"interrupt": {"type": "noul", "noul": noul, "confidence": max(noul, 1 - noul)}}}
        )

    return httpx.AsyncClient(base_url="https://api.test", transport=httpx.MockTransport(answer))


@pytest.mark.asyncio
async def test_decision_input_carries_goal_history_and_the_line_audio():
    requests: list[dict] = []
    interruptor = DecisionsInterruptor("gemini-test-decision")
    interruptor._client = _decisions(requests, noul=0.2)
    history = [{"role": "assistant", "content": "How can I help?"}, {"role": "user", "content": "Reset my password."}]

    assert await interruptor.decide("GOAL: reset", history, b"RIFFline") == ("keep_listening", 0.2)

    [request] = requests
    body = request["body"]
    assert body["model"] == "gemini-test-decision"
    text, audio = body["input"]
    assert text == {
        "type": "text",
        "text": "<user_goal>\nGOAL: reset\n</user_goal>\n\n"
        "<conversation>\nAgent: How can I help?\nCaller: Reset my password.\n</conversation>\n\n"
        "Agent (speaking now, audio):\n",
    }
    assert audio == {"type": "audio", "data": base64.b64encode(b"RIFFline").decode(), "mime_type": "audio/wav"}


@pytest.mark.asyncio
async def test_decision_history_can_be_cut_to_the_latest_turns_and_billed_tokens_are_kept():
    requests: list[dict] = []
    interruptor = DecisionsInterruptor("gemini-test-decision", history_turns=2)
    interruptor._client = _decisions(requests)
    history = [{"role": "assistant" if i % 2 else "user", "content": f"turn {i}"} for i in range(5)]

    await interruptor.decide("goal", history, b"RIFF")

    text = requests[0]["body"]["input"][0]["text"]
    assert "<conversation>\n(earlier turns omitted)\nAgent: turn 3\nCaller: turn 4\n</conversation>" in text
    assert interruptor.last_input_tokens is None  # the stand-in reports no usage


@pytest.mark.asyncio
async def test_decision_asks_one_yes_no_question_and_reads_its_probability():
    requests: list[dict] = []
    interruptor = DecisionsInterruptor("gemini-test-decision")
    interruptor._client = _decisions(requests, noul=0.9)

    assert await interruptor.decide("goal", [], b"RIFF") == ("interrupt", 0.9)

    [question] = requests[0]["body"]["questions"].values()
    assert question["type"] == "noul"
    assert set(question["criteria"]) == {"true_description", "false_description"}
    assert "transcript" not in question["instructions"].lower()  # it hears audio, so no STT errors to allow for


def test_decisions_use_the_gemini_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    assert DecisionsInterruptor("gemini-test-decision")._client.headers["x-goog-api-key"] == "google-key"

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    assert DecisionsInterruptor("gemini-test-decision")._client.headers["x-goog-api-key"] == "gemini-key"


@pytest.mark.asyncio
async def test_decision_error_is_raised_with_its_message():
    interruptor = DecisionsInterruptor("gemini-test-decision")
    interruptor._client = httpx.AsyncClient(
        base_url="https://api.test",
        transport=httpx.MockTransport(lambda _: httpx.Response(400, json={"error": {"code": "safety"}})),
    )

    with pytest.raises(RuntimeError, match="400.*safety"):
        await interruptor.decide("goal", [], b"RIFF")


def test_config_requires_a_gemini_key_only_for_interruptions(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
        CascadeSimulatorConfig(model="gpt-test")
    assert CascadeSimulatorConfig(model="gpt-test", interruptions=False)


@pytest.mark.asyncio
async def test_talked_over_tail_of_the_interrupted_line_gets_no_second_reply(tmp_path, monkeypatch):
    monkeypatch.setattr(cascade_simulator, "TURN_SETTLE_SECONDS", 0)
    monkeypatch.setattr(cascade_simulator, "POLL_SECONDS", 0)
    simulator = _simulator(tmp_path)
    bridge = _bridge(assistant_audio_starts=0, assistant_audio_ended_at=None)
    bridge.is_assistant_playing.return_value = True
    bridge.is_caller_playing.return_value = False
    simulator._audio_interface = bridge
    simulator.event_logger = MagicMock()
    simulator._take_turn = AsyncMock(return_value=False)

    async def barge_in():
        # The agent's line runs on under the barge-in, then stops before the caller finishes.
        simulator._turn_active = True
        await asyncio.sleep(0.01)
        bridge.is_assistant_playing.return_value = False
        await asyncio.sleep(0.01)
        await simulator._record_talked_over_tail(starts=0)
        simulator._turn_active = False
        await asyncio.sleep(0.01)
        simulator._conversation_done.set()

    simulator._history = [{"role": "user", "content": "Sorry— It's 4471."}]
    simulator._line_audio.append(LOUD_MULAW)
    _finals(simulator, "and what")
    await asyncio.gather(simulator._run_turns(), barge_in())

    simulator._take_turn.assert_not_called()  # before, an empty final here read as an inaudible line
    simulator.event_logger.log_event.assert_called_with("barge_in_tail", {"text": "and what"})
    assert simulator._stt.take() == ""
    assert simulator._line_audio.seconds == 0
    # Heard, so it is in history after the barge-in, but not answered.
    assert simulator._history[-1] == {"role": "assistant", "content": "and what"}


@pytest.mark.asyncio
async def test_agent_speech_after_a_barge_in_is_kept_when_it_is_a_new_line(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._audio_interface = _bridge(assistant_audio_starts=1)
    simulator._audio_interface.is_assistant_playing.return_value = False
    simulator.event_logger = MagicMock()
    simulator._stt._on_committed({"text": "Yes, your identity is confirmed."})
    simulator._line_audio.append(LOUD_MULAW)

    await simulator._record_talked_over_tail(starts=0)  # the agent answered the barge-in within it

    assert simulator._stt.take() == "Yes, your identity is confirmed."
    assert simulator._line_audio.seconds > 0  # the next decision still hears it
    assert simulator._tails_recorded == 0
    assert simulator._history == []  # left for a regular turn, which replies to it


class _Polls:
    """Drives ``_watch_for_interruptions`` one poll at a time, recording the polls that requested a decision."""

    def __init__(self, simulator: CascadeUserSimulator, on_decide=None) -> None:
        self.count = 0
        self.asked: list[int] = []
        self.rolls: list[bool] = []
        self.lines: list[bytes] = []
        self._ticks: asyncio.Queue[bool] = asyncio.Queue()
        simulator._wait_for_poll = self._ticks.get

        async def decide(goal, line_wav, line_seconds, barge_in, *, roll_sound=True):
            self.asked.append(self.count)
            self.rolls.append(roll_sound)
            self.lines.append(line_wav)
            if on_decide is not None:
                on_decide()

        simulator._decide = decide
        self._watcher = asyncio.create_task(simulator._watch_for_interruptions())

    async def run(self, polls: int = 1) -> None:
        for _ in range(polls):
            self.count += 1
            await self._wake(False)

    async def pause(self) -> None:
        """The agent pauses between polls (pause-paced decisions); recorded in ``asked`` as poll ``count + 0.5``."""
        self.count += 0.5
        await self._wake(True)
        self.count -= 0.5

    async def _wake(self, paused: bool) -> None:
        self._ticks.put_nowait(paused)
        for _ in range(3):
            await asyncio.sleep(0)

    def stop(self) -> None:
        self._watcher.cancel()


def _poll_config(**kwargs) -> CascadeSimulatorConfig:
    return CascadeSimulatorConfig(model="gpt-test", interruption_poll_seconds=1.0, **kwargs)


@pytest.mark.asyncio
async def test_no_decision_is_requested_for_the_first_seconds_of_an_agent_turn(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(interruption_first_turn=0, interruption_min_seconds=2.0)
    simulator._can_interrupt = MagicMock(return_value=True)
    polls = _Polls(simulator)

    await polls.run(3)
    simulator._caller_turns += 1  # a new agent turn starts the count over
    await polls.run(1)
    polls.stop()

    assert polls.asked == [3]


@pytest.mark.asyncio
async def test_each_decision_hears_the_line_so_far_and_quiet_polls_do_not_count(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(interruption_first_turn=0, interruption_min_seconds=1.0)
    can_interrupt = MagicMock(return_value=True)
    simulator._can_interrupt = can_interrupt
    polls = _Polls(simulator)

    can_interrupt.return_value = False  # the agent is not speaking: no speech heard, no decision
    await polls.run(3)
    can_interrupt.return_value = True
    simulator._line_audio.append(LOUD_MULAW)
    await polls.run(2)
    simulator._line_audio.append(LOUD_MULAW)
    await polls.run(1)
    polls.stop()

    assert polls.asked == [5, 6]
    assert [len(_wav_samples(line)) for line in polls.lines] == [160, 320]


@pytest.mark.asyncio
async def test_no_decision_or_barge_in_after_the_caller_hangs_up(tmp_path):
    simulator = _simulator(tmp_path)
    simulator._llm.complete_stream = _llm_stream("Thanks, bye.", message=_tool_message("Thanks, bye.", "end_call"))
    simulator._tts.stream = MagicMock(return_value=_chunks(LOUD_PCM))
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_assistant_playing.return_value = True  # the agent says goodbye back
    simulator._audio_interface.is_caller_playing.return_value = False
    simulator._wait_for_caller_playback = AsyncMock()
    simulator._on_conversation_end = MagicMock()

    assert await simulator._take_turn("Anything else?") is True
    assert simulator._can_interrupt() is False


@pytest.mark.asyncio
async def test_no_decision_is_requested_before_the_first_interruptible_agent_turn(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(interruption_first_turn=2, interruption_min_seconds=0)
    simulator._can_interrupt = MagicMock(return_value=True)
    polls = _Polls(simulator)

    for turn in range(3):
        simulator._caller_turns = turn
        await polls.run(1)
    polls.stop()

    assert polls.asked == [3]


@pytest.mark.asyncio
async def test_decisions_pause_for_the_cooldown_after_a_barge_in_and_stop_at_the_cap(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(
        interruption_first_turn=0,
        interruption_min_seconds=0,
        interruption_cooldown_seconds=2.0,
        interruption_max_per_call=2,
    )
    simulator._can_interrupt = MagicMock(return_value=True)

    def barge_in() -> None:
        simulator._barge_in_count += 1  # every decision here fires a barge-in
        simulator._line_audio.clear()  # the agent's next line, talked over, then heard afresh
        simulator._line_audio.append(LOUD_MULAW)

    polls = _Polls(simulator, on_decide=barge_in)
    await polls.run(7)
    polls.stop()

    # Poll 1 fires; two seconds of cooldown; poll 4 fires and reaches the cap.
    assert polls.asked == [1, 4]


@pytest.mark.asyncio
async def test_no_decision_is_requested_when_nothing_was_said_since_the_last(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(interruption_first_turn=0, interruption_min_seconds=0)
    simulator._can_interrupt = MagicMock(return_value=True)
    polls = _Polls(simulator)

    simulator._line_audio.append(LOUD_MULAW)
    await polls.run(1)
    simulator._line_audio.append(SILENT_MULAW)  # a pause: the line grows, but nothing new is said
    await polls.run(2)
    simulator._line_audio.append(LOUD_MULAW)
    await polls.run(1)
    simulator._caller_turns += 1  # a new agent turn is decided on afresh
    await polls.run(1)
    polls.stop()

    assert polls.asked == [1, 4, 5]


@pytest.mark.asyncio
async def test_the_decision_connection_is_warmed_as_the_first_interruptible_line_starts(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(interruption_first_turn=1, interruption_min_seconds=2.0)
    simulator._can_interrupt = MagicMock(return_value=True)
    polls = _Polls(simulator)

    await polls.run(2)  # turn 0 cannot be interrupted
    simulator._interruptor.warm_up.assert_not_awaited()
    simulator._caller_turns = 1
    await polls.run(3)
    polls.stop()

    simulator._interruptor.warm_up.assert_awaited_once()  # once, ahead of the turn's first decision
    assert polls.asked == [5]


@pytest.mark.asyncio
async def test_one_decision_is_in_flight_at_a_time_and_the_next_hears_the_line_since(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(interruption_first_turn=0, interruption_min_seconds=0)
    simulator._can_interrupt = MagicMock(return_value=True)
    answer = asyncio.Event()
    polls = _Polls(simulator)
    record = simulator._decide

    async def slow_decide(goal, line_wav, line_seconds, barge_in, **kwargs):
        await record(goal, line_wav, line_seconds, barge_in, **kwargs)
        await answer.wait()

    simulator._decide = slow_decide
    simulator._line_audio.append(LOUD_MULAW)
    await polls.run(3)  # polls 2 and 3 land while the first decision is still out
    simulator._line_audio.append(LOUD_MULAW)
    answer.set()
    await asyncio.sleep(0)
    await polls.run(1)
    polls.stop()

    assert polls.asked == [1, 4]
    assert [len(_wav_samples(line)) for line in polls.lines] == [160, 320]


@pytest.mark.asyncio
async def test_pause_paced_decisions_are_asked_at_pauses_and_polls_only_fall_back(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(
        interruption_first_turn=0,
        interruption_min_seconds=0,
        interruption_pause_seconds=0.2,
        interruption_pause_fallback_seconds=3.0,
    )
    simulator._can_interrupt = MagicMock(return_value=True)
    polls = _Polls(simulator)

    simulator._line_audio.append(LOUD_MULAW)
    await polls.run(1)  # a poll, but no pause yet: it waits for one
    await polls.pause()  # the agent pauses: decide now
    simulator._line_audio.append(LOUD_MULAW)
    await polls.run(3)  # speech with no pause: the third poll since the last decision falls back
    await polls.pause()  # nothing new said since: no decision
    polls.stop()

    assert polls.asked == [1.5, 4]
    assert polls.rolls == [False, True]  # only polls roll sounds


@pytest.mark.asyncio
async def test_pauses_do_not_count_as_heard_speech(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(
        interruption_first_turn=0, interruption_min_seconds=1.0, interruption_pause_seconds=0.2
    )
    simulator._can_interrupt = MagicMock(return_value=True)
    polls = _Polls(simulator)

    simulator._line_audio.append(LOUD_MULAW)
    await polls.pause()
    await polls.run(1)  # 1s heard: still in the line's first interruption_min_seconds
    simulator._line_audio.append(LOUD_MULAW)
    await polls.pause()
    await polls.run(1)
    simulator._line_audio.append(LOUD_MULAW)
    await polls.pause()
    polls.stop()

    assert polls.asked == [2.5]


@pytest.mark.asyncio
async def test_a_pause_wakes_the_watch_once_and_keeps_the_poll_cadence(tmp_path):
    simulator = _simulator(tmp_path)
    simulator.simulator_config = _poll_config(interruption_pause_seconds=0.1)
    simulator.simulator_config.interruption_poll_seconds = 0.3
    loop = asyncio.get_running_loop()
    simulator._line_audio.append(LOUD_MULAW)
    simulator._line_audio.append(SILENT_MULAW * 5)  # a 100ms pause

    started = loop.time()
    assert await simulator._wait_for_poll() is True
    assert loop.time() - started < 0.2
    assert await simulator._wait_for_poll() is False  # the same pause wakes it only once
    assert 0.28 < loop.time() - started < 0.45  # and the poll stays where it was


def test_line_pause_counts_silence_since_the_last_speech():
    line = LineAudio()
    line.append(SILENT_MULAW)  # leading silence is not part of the line
    assert line.pause_seconds == 0.0
    line.append(LOUD_MULAW)
    line.append(SILENT_MULAW * 2)
    assert line.pause_seconds == pytest.approx(0.04)
    line.append(LOUD_MULAW)
    assert line.pause_seconds == 0.0
    line.append(SILENT_MULAW)
    line.clear()
    assert line.pause_seconds == 0.0


def test_config_defaults_to_elevenlabs_stt():
    config = CascadeSimulatorConfig(model="gpt-test")

    assert (config.stt, config.stt_model) == ("elevenlabs", "scribe_v2_realtime")
    assert CascadeSimulatorConfig(model="gpt-test", stt="openai").stt_model == "gpt-live-transcribe"


def _delta(item: str, text: str) -> dict:
    return {"type": "conversation.item.input_audio_transcription.delta", "item_id": item, "delta": text}


def _acked(item: str) -> dict:
    return {"type": "input_audio_buffer.committed", "item_id": item}


def _completed(item: str, text: str) -> dict:
    return {"type": "conversation.item.input_audio_transcription.completed", "item_id": item, "transcript": text}


@pytest.mark.asyncio
async def test_openai_stt_ignores_deltas_and_waits_for_every_commit():
    stt = OpenAIStreamingSTT("gpt-live-transcribe", api_key="x")
    stt.expect_commit()
    stt.expect_commit()
    stt._on_event(_acked("a"))
    stt._on_event(_acked("b"))

    stt._on_event(_delta("a", " One"))
    stt._on_event(_delta("a", " moment."))
    stt._on_event(_completed("a", "One moment."))
    stt._on_event(_delta("b", " I found"))
    assert not stt.committed_event.is_set()
    assert stt._segments == {"a": "One moment.", "b": None}  # only finals, never a delta
    stt._on_event(_completed("b", "I found it."))

    assert stt.committed_event.is_set()
    assert stt.take() == "One moment. I found it."


class _FakeTranscriptionSocket:
    """An OpenAI transcription websocket that accepts the session as soon as it is configured."""

    def __init__(self) -> None:
        self._incoming: asyncio.Queue = asyncio.Queue()

    async def send(self, data: str) -> None:
        if json.loads(data)["type"] == "session.update":
            self._incoming.put_nowait(json.dumps({"type": "session.updated"}))

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        return await self._incoming.get()

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_openai_stt_retries_a_handshake_that_times_out(monkeypatch):
    monkeypatch.setattr("eva.user_simulator.cascade.stt.OPENAI_CONNECT_RETRY_DELAY_SECONDS", 0)
    socket = _FakeTranscriptionSocket()
    connect = AsyncMock(side_effect=[TimeoutError("timed out during opening handshake"), socket])
    monkeypatch.setattr("eva.user_simulator.cascade.stt.websockets.connect", connect)
    stt = OpenAIStreamingSTT("gpt-live-transcribe", api_key="x")

    await stt.start()

    assert connect.await_count == 2 and stt.error is None
    await stt.stop()


@pytest.mark.asyncio
async def test_openai_stt_gives_up_after_its_connect_attempts(monkeypatch):
    monkeypatch.setattr("eva.user_simulator.cascade.stt.OPENAI_CONNECT_RETRY_DELAY_SECONDS", 0)
    connect = AsyncMock(side_effect=TimeoutError("timed out during opening handshake"))
    monkeypatch.setattr("eva.user_simulator.cascade.stt.websockets.connect", connect)

    with pytest.raises(TimeoutError):
        await OpenAIStreamingSTT("gpt-live-transcribe", api_key="x").start()
    assert connect.await_count == 3


@pytest.mark.asyncio
async def test_openai_stt_pads_a_commit_that_is_too_short():
    stt = OpenAIStreamingSTT("gpt-live-transcribe", api_key="x")
    stt._ws = AsyncMock()
    await stt.send(b"\xff" * 80)  # 10ms of audio

    await stt.commit()

    events = [json.loads(c.args[0]) for c in stt._ws.send.await_args_list]
    appended = sum(len(base64.b64decode(e["audio"])) for e in events if e["type"] == "input_audio_buffer.append")
    assert appended >= 0.1 * 24000 * 2
    assert events[-1] == {"type": "input_audio_buffer.commit"}


@pytest.mark.asyncio
async def test_interrupt_is_rejected_when_the_decision_is_too_slow(tmp_path):
    simulator = _simulator(tmp_path)
    delay = 0.3

    async def decide(goal: str, history: list, line_wav: bytes) -> tuple[str, float]:
        await asyncio.sleep(delay)
        return "interrupt", 0.9

    simulator._interruptor.decide = decide
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_assistant_playing.return_value = True
    simulator._audio_interface.is_caller_playing.return_value = False
    simulator._interrupt = AsyncMock()
    _ready_replier(simulator)
    simulator.simulator_config = CascadeSimulatorConfig(model="gpt-test", interruption_max_decision_ms=150)

    await simulator._decide("goal", b"wav", 1.0, _trigger())  # a >=300ms decision > 150ms
    simulator._interrupt.assert_not_called()

    delay = 0.0
    await simulator._decide("goal", b"wav", 1.0, _trigger())
    simulator._interrupt.assert_awaited_once()


@pytest.mark.asyncio
async def test_openai_stt_matches_out_of_order_finals_by_item():
    stt = OpenAIStreamingSTT("gpt-live-transcribe", api_key="x")
    stt.expect_commit()
    stt._on_event(_acked("a"))
    stt.expect_commit()
    stt._on_event(_acked("b"))

    stt._on_event(_completed("b", "your name?"))  # the later segment's final arrives first
    assert not stt.committed_event.is_set()
    stt._on_event(_completed("a", "Can I get"))

    assert stt.committed_event.is_set()
    assert stt.take() == "Can I get your name?"  # in commit order, not arrival order


def test_config_rejects_an_elevenlabs_model_on_openai():
    with pytest.raises(ValidationError, match="ElevenLabs model"):
        CascadeSimulatorConfig(model="gpt-test", stt="openai", stt_model="scribe_v2_realtime")


@pytest.mark.asyncio
async def test_forced_interrupt_fires_even_when_the_decision_is_slow(tmp_path):
    simulator = _simulator(tmp_path)

    async def decide(goal: str, history: list, line_wav: bytes) -> tuple[str, float]:
        await asyncio.sleep(0.3)
        return "continue", 0.1

    simulator._interruptor.decide = decide
    simulator._audio_interface = _bridge()
    simulator._audio_interface.is_assistant_playing.return_value = True
    simulator._audio_interface.is_caller_playing.return_value = False
    simulator._interrupt = AsyncMock()
    _ready_replier(simulator)
    simulator.simulator_config = CascadeSimulatorConfig(model="gpt-test", interruption_max_decision_ms=150)
    trigger = _trigger()
    trigger.forced = True

    await simulator._decide("goal", b"wav", 1.0, trigger)
    simulator._interrupt.assert_awaited_once()


def _sound(name: str = "back_channel", *, heard: float = 30.0, phrase: str = "Mhm.") -> Sound:
    """A rendered sound; 30s heard is the top of the default 60s ramp (P = 0.5)."""
    cache = PhraseCache([])
    cache.entries = [(phrase, LOUD_PCM)]
    return Sound(name, cache, heard_seconds=heard)


def _sound_simulator(tmp_path, monkeypatch, choice: str = "keep_listening", *sounds: Sound) -> CascadeUserSimulator:
    simulator = _simulator(tmp_path)
    simulator._interruptor.decide = AsyncMock(return_value=(choice, 0.1))
    simulator._sounds = list(sounds) or [_sound()]
    monkeypatch.setattr(cascade_simulator.random, "random", lambda: 0.0)  # every roll under its chance succeeds
    bridge = _bridge()
    bridge.is_assistant_playing.return_value = True
    bridge.is_caller_playing.return_value = False
    bridge.play_back_channel = AsyncMock(return_value=(100.0, 100.4))
    simulator._audio_interface = bridge
    simulator.event_logger = MagicMock()
    _ready_replier(simulator)
    return simulator


@pytest.mark.asyncio
async def test_sound_is_played_and_tracked_where_it_landed(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch)
    simulator._caller_turns = 3
    for _ in range(100):  # 2s of the agent's line
        simulator._line_audio.append(LOUD_MULAW)

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    simulator._audio_interface.play_back_channel.assert_awaited_once_with(LOUD_PCM)
    [back_channel] = simulator.back_channels
    assert back_channel.model_dump() == {
        "sound": "back_channel",
        "phrase": "Mhm.",
        "agent_turn": 3,
        "heard_seconds": pytest.approx(2.0),
        "timestamp_ms": 100_000,
        "duration_ms": pytest.approx(400.0),
    }
    event_types = [call.args[0] for call in simulator.event_logger.log_event.call_args_list]
    assert "back_channel" in event_types
    assert simulator._sounds[0].heard_seconds == 0  # its chance starts over
    assert simulator._sound_playing is False


@pytest.mark.asyncio
async def test_sound_is_not_a_turn_or_a_barge_in(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch)
    simulator._history = [{"role": "assistant", "content": "Hi."}]

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    assert simulator._history == [{"role": "assistant", "content": "Hi."}]
    assert simulator._barge_in_count == 0
    assert simulator.barge_ins == []
    assert simulator._caller_turns == 0
    simulator._audio_interface.output.assert_not_called()  # never queued as an utterance
    simulator._audio_interface.notify_user_utterance_complete.assert_not_called()


@pytest.mark.parametrize(("heard", "plays"), [(0, False), (11.9, False), (12, True), (120, True)])
@pytest.mark.asyncio
async def test_sound_needs_its_minimum_probability(tmp_path, monkeypatch, heard, plays):
    simulator = _sound_simulator(tmp_path, monkeypatch, "keep_listening", _sound(heard=heard))

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    assert simulator._audio_interface.play_back_channel.await_count == int(plays)


@pytest.mark.parametrize(
    ("heard", "roll", "plays"), [(18, 0.29, True), (18, 0.31, False), (120, 0.49, True), (120, 0.51, False)]
)
@pytest.mark.asyncio
async def test_sound_chance_climbs_with_speech_heard_and_is_capped(tmp_path, monkeypatch, heard, roll, plays):
    simulator = _sound_simulator(tmp_path, monkeypatch, "keep_listening", _sound(heard=heard))
    monkeypatch.setattr(cascade_simulator.random, "random", lambda: roll)

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    assert simulator._audio_interface.play_back_channel.await_count == int(plays)


@pytest.mark.asyncio
async def test_sound_starts_over_once_played(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch)

    await simulator._decide("goal", b"wav", 1.0, _trigger())
    await simulator._decide("goal", b"wav", 1.0, _trigger())  # no speech heard since: no chance

    assert len(simulator.back_channels) == 1


@pytest.mark.asyncio
async def test_no_sound_while_the_caller_is_speaking(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch)
    simulator._audio_interface.is_caller_playing.return_value = True

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    simulator._audio_interface.play_back_channel.assert_not_awaited()
    assert simulator.back_channels == []


@pytest.mark.asyncio
async def test_sound_that_is_not_rendered_is_not_played(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch)
    simulator._sounds[0].cache.entries = []

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    simulator._audio_interface.play_back_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_sounds_are_exclusive_and_earlier_ones_roll_first(tmp_path, monkeypatch):
    first, second = _sound("cough", phrase="cough"), _sound("back_channel")
    simulator = _sound_simulator(tmp_path, monkeypatch, "keep_listening", first, second)

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    assert [b.sound for b in simulator.back_channels] == ["cough"]
    assert (first.heard_seconds, second.heard_seconds) == (0, 30)  # only the one that played starts over


@pytest.mark.asyncio
async def test_no_second_sound_while_one_is_playing(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch, "keep_listening", _sound("cough"), _sound("back_channel"))
    simulator._sound_playing = True

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    simulator._audio_interface.play_back_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_interrupt_verdict_wins_over_a_due_sound(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch)
    simulator._interruptor.decide = AsyncMock(return_value=("interrupt", 0.95))
    simulator._interrupt = AsyncMock()

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    simulator._interrupt.assert_awaited_once()
    simulator._audio_interface.play_back_channel.assert_not_awaited()
    assert simulator._sounds[0].heard_seconds == 30


@pytest.mark.asyncio
async def test_interrupt_verdict_below_the_minimum_probability_does_not_fire(tmp_path, monkeypatch):
    simulator = _sound_simulator(tmp_path, monkeypatch, "interrupt", _sound(heard=0))
    below = simulator.simulator_config.interruption_min_probability - 0.05
    simulator._interruptor.decide = AsyncMock(return_value=("interrupt", below))
    simulator._interrupt = AsyncMock()

    await simulator._decide("goal", b"wav", 1.0, _trigger())

    simulator._interrupt.assert_not_awaited()


def _write_wav(path: Path, *, rate: int = TTS_SAMPLE_RATE, channels: int = 1, seconds: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x40" * int(rate * seconds) * channels)


def test_sound_bank_reads_phrases_and_the_wavs_for_the_callers_gender(tmp_path):
    (tmp_path / "cough").mkdir()
    (tmp_path / "cough" / "phrases.json").write_text(json.dumps({"en": ["Ahem.", "Cough cough."], "es": ["Ejem."]}))
    _write_wav(tmp_path / "cough" / "male" / "m1.wav")
    _write_wav(tmp_path / "cough" / "female" / "f1.wav")
    _write_wav(tmp_path / "cough" / "female" / "f2.wav")

    male = PhraseCache.from_bank("cough", "en", "M", bank_dir=tmp_path)
    female = PhraseCache.from_bank("cough", "en", "F", bank_dir=tmp_path)

    assert male.phrases == female.phrases == ["Ahem.", "Cough cough."]
    assert [clip.stem for clip in male.clips] == ["m1"]
    assert [clip.stem for clip in female.clips] == ["f1", "f2"]


@pytest.mark.asyncio
async def test_sound_bank_clips_are_played_as_recorded_without_tts(tmp_path):
    _write_wav(tmp_path / "cough" / "female" / "f1.wav", rate=8000, channels=2)
    cache = PhraseCache.from_bank("cough", "en", "F", bank_dir=tmp_path)

    await cache.render(MagicMock(), "voice")

    [(name, pcm)] = cache.entries
    assert name == "f1"
    assert len(pcm) == pytest.approx(TTS_SAMPLE_RATE * 2 * 0.1, abs=2000)  # 16kHz mono PCM16, silence trimmed


def test_sound_bank_phrases_follow_the_language_and_fall_back_to_english(tmp_path):
    (tmp_path / "cough").mkdir()
    (tmp_path / "cough" / "phrases.json").write_text(json.dumps({"en": ["Ahem."], "es": ["Ejem."]}))

    assert PhraseCache.from_bank("cough", "es", "F", bank_dir=tmp_path).phrases == ["Ejem."]
    assert PhraseCache.from_bank("cough", "es-MX", "F", bank_dir=tmp_path).phrases == ["Ejem."]
    assert PhraseCache.from_bank("cough", "ja", "F", bank_dir=tmp_path).phrases == ["Ahem."]


def test_shipped_text_sounds_cover_the_same_languages():
    from eva.user_simulator.cascade.phrase_cache import SOUND_BANK_DIR

    openers, back_channels = (
        json.loads((SOUND_BANK_DIR / sound / "phrases.json").read_text(encoding="utf-8"))
        for sound in (OPENER_SOUND, "back_channel")
    )
    assert set(openers) == set(back_channels)
    assert all(phrase.endswith("—") for phrases in openers.values() for phrase in phrases)
    assert PhraseCache.from_bank("back_channel", "es", "F").phrases == back_channels["es"]


def test_unknown_sound_without_a_bank_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no phrases.json phrases or WAV clips"):
        PhraseCache.from_bank("cough", "en", "F", bank_dir=tmp_path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("back_channel, cough", ["back_channel", "cough"]), ("", []), (["cough"], ["cough"])],
)
def test_config_accepts_a_comma_separated_sound_list(value, expected):
    assert CascadeSimulatorConfig(model="gpt-test", stt="elevenlabs", back_channel=value).back_channel == expected


@pytest.mark.parametrize("value", ["back_channel, barge_in_opener", ["barge_in_opener"]])
def test_config_rejects_the_barge_in_opener_as_a_sound(value):
    with pytest.raises(ValidationError, match="barge_in_opener"):
        CascadeSimulatorConfig(model="gpt-test", stt="elevenlabs", back_channel=value)


def test_system_prompt_reuses_the_loaded_prompt_files(tmp_path, monkeypatch):
    """The prompt is rebuilt every caller turn; a fresh PromptManager would re-parse the YAML on the shared loop."""
    from eva.utils import prompt_manager

    loads = []
    original = prompt_manager.PromptManager._load_prompts

    def counting_load(self):
        loads.append(1)
        original(self)

    monkeypatch.setattr(prompt_manager.PromptManager, "_load_prompts", counting_load)
    monkeypatch.setattr(prompt_manager, "_prompt_manager", None)

    sim = _simulator(tmp_path)
    prompts = [sim._build_prompt() for _ in range(3)]

    assert len(set(prompts)) == 1
    assert len(loads) == 1
