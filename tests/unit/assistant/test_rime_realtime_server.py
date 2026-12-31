"""Tests for the Rime Realtime (Prism) server: event translation, session options and the tool round trip."""

import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from rimelabs_sdk import RimeInputError, RimeTimeoutError
from rimelabs_sdk import realtime as rime

from eva.assistant.agentic.audit_log import AuditLog
from eva.assistant.openai_realtime_server import _AssistantResponseState
from eva.assistant.rime_realtime_server import (
    TOOL_CONTINUATION_UNAVAILABLE,
    RimeRealtimeAssistantServer,
    _RimeConnection,
    to_openai_event,
)

TOOLS = [
    {
        "type": "function",
        "name": "get_reservation",
        "description": "Get reservation: look up a booking",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    }
]
RESPONSE = rime.ResponseRef(session_id="s", response_id="r1")
CALL = rime.ToolCallRef(session_id="s", response_id="r1", call_id="c1")


def _bare_server(**s2s_params) -> RimeRealtimeAssistantServer:
    """An instance without __init__, with the state the parent's event handlers use."""
    srv = object.__new__(RimeRealtimeAssistantServer)
    srv.pipeline_config = SimpleNamespace(s2s_params={"api_key": "k", "model": "prism", **s2s_params})
    srv._model = "prism"
    srv._system_prompt = "You are an airline agent."
    srv._realtime_tools = TOOLS
    srv.conversation_id = "1.1.2"
    srv.audit_log = AuditLog()
    srv._fw_log = None
    srv._metrics_log = None
    srv.user_audio_buffer = bytearray()
    srv.assistant_audio_buffer = bytearray()
    srv._last_user_audio_mono = 0.0
    srv._delta_count = 0
    srv._audio_interface_speech_start_ts = None
    srv._user_turn = None
    srv._assistant_state = _AssistantResponseState()
    srv._pending_tool_calls = []
    srv._active_response_id = None
    srv._user_turns_by_item_id = {}
    srv._next_turn_id = 0
    srv._user_speaking = False
    srv._bot_speaking = False
    srv._tool_call_refs = {}
    srv._response_refs = {}
    srv.execute_tool = AsyncMock(return_value={"status": "success", "pnr": "ABC"})
    srv._reset_output_state()
    return srv


class _Session:
    """Stands in for a Rime realtime session: yields the given payloads and records calls."""

    def __init__(self, *payloads):
        self._payloads = payloads
        self.submit_tool_result = AsyncMock()
        self.continue_reply = AsyncMock()
        self.request_reply = AsyncMock()
        self.send_audio = AsyncMock()
        self.report_playback = AsyncMock()

    @property
    async def events(self):
        for payload in self._payloads:
            yield SimpleNamespace(payload=payload)


def _output(item_id="o1"):
    return rime.OutputRef(response=RESPONSE, item_id=item_id, output_index=0, content_index=0)


def test_tool_call_and_response_end_translate_to_openai_events():
    call = to_openai_event(rime.ToolCall(call=CALL, item_id="i", name="get_reservation", arguments={"code": "A"}))
    assert (call.type, call.call_id, call.name, call.arguments, call.response_id) == (
        "response.function_call_arguments.done",
        "c1",
        "get_reservation",
        {"code": "A"},
        "r1",
    )
    usage = rime.ResponseUsage(input_tokens=10, output_tokens=3, total_tokens=13, context_window=100)
    done = to_openai_event(rime.ResponseEnded(response=RESPONSE, status="completed", reason=None, usage=usage))
    assert (done.type, done.response.id, done.response.status) == ("response.done", "r1", "completed")
    assert (done.response.usage.input_tokens, done.response.usage.output_tokens) == (10, 3)


def test_audio_passes_through_as_base64_and_other_rates_are_skipped():
    pcm = b"\x01\x02" * 240
    delta = to_openai_event(
        rime.AudioDelta(output=_output(), audio=rime.AudioChunk(data=pcm, format=rime.PCMFormat(sample_rate=24000)))
    )
    assert base64.b64decode(delta.delta) == pcm
    other_rate = rime.AudioChunk(data=pcm, format=rime.PCMFormat(sample_rate=16000))
    assert to_openai_event(rime.AudioDelta(output=_output(), audio=other_rate)) is None


def test_connect_options_carry_instructions_tools_and_settings():
    srv = _bare_server(endpoint="", voice="astra", turn_detection={"eagerness": "medium"})
    options = srv._connect_options()

    assert options["endpoint"] is None  # empty means the SDK default
    assert options["instructions"] == "You are an airline agent."
    assert [(t.name, t.parameters) for t in options["tools"]] == [("get_reservation", TOOLS[0]["parameters"])]
    assert options["turn_detection"] == rime.TurnDetection(eagerness="medium")
    assert (options["voice"], options["interrupt_on_speech"], options["request_id"]) == ("astra", True, "eva-1.1.2")


@pytest.mark.asyncio
async def test_connection_sends_forwarded_audio_as_24k_chunks():
    session = _Session()
    await _RimeConnection(session).input_audio_buffer.append(audio=base64.b64encode(b"\x00\x01").decode())

    chunk = session.send_audio.await_args.args[0]
    assert (chunk.data, chunk.format.sample_rate) == (b"\x00\x01", 24000)


async def _continuations(srv):
    await asyncio.gather(*list(srv._continuation_tasks))


@pytest.mark.asyncio
async def test_tool_round_trip_runs_the_tool_submits_its_result_and_continues_the_response():
    """A Prism turn: caller speaks, Prism calls a tool, the response ends; EVA runs the tool and continues."""
    srv = _bare_server()
    session = _Session(
        rime.SpeechStarted(item_id="u1", audio_start_ms=0),
        rime.SpeechStopped(item_id="u1", audio_end_ms=900),
        rime.TranscriptFinal(item_id="u1", text="My code is ABC"),
        rime.ResponseStarted(response=RESPONSE, cause="speech", parent=None),
        rime.ToolCall(call=CALL, item_id="i", name="get_reservation", arguments={"code": "ABC"}),
        rime.ResponseEnded(response=RESPONSE, status="completed", reason=None),
    )

    await srv._process_rime_events(_RimeConnection(session), MagicMock(), asyncio.Queue())
    await _continuations(srv)

    srv.execute_tool.assert_awaited_once_with("get_reservation", {"code": "ABC"})
    session.submit_tool_result.assert_awaited_once_with(CALL, '{"status": "success", "pnr": "ABC"}')
    session.continue_reply.assert_awaited_once_with(RESPONSE)
    assert [e["value"] for e in srv.audit_log.transcript if e["message_type"] == "user"] == ["My code is ABC"]


@pytest.mark.asyncio
async def test_superseded_tool_round_is_not_continued():
    srv = _bare_server()
    srv._tool_call_refs = {"c1": CALL}
    srv._response_refs = {"r1": RESPONSE}
    session = _Session()
    session.continue_reply.side_effect = RimeInputError("The tool round is superseded or already continued")
    calls = [SimpleNamespace(call_id="c1", name="get_reservation", arguments={}, response_id="r1")]

    await srv._run_tool_batch("r1", calls, _RimeConnection(session))
    await _continuations(srv)

    session.submit_tool_result.assert_awaited_once()
    session.request_reply.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        rime.RimeRealtimeError(rime.RealtimeFault(code=TOOL_CONTINUATION_UNAVAILABLE, message="gone", scope="event")),
        RimeTimeoutError("The tool round was not ready to continue"),
    ],
    ids=["unavailable", "timed_out"],
)
async def test_a_continuation_that_fails_falls_back_to_a_reply_that_reports_the_result(error):
    srv = _bare_server()
    srv._tool_call_refs = {"c1": CALL}
    srv._response_refs = {"r1": RESPONSE}
    session = _Session()
    session.continue_reply.side_effect = error
    calls = [SimpleNamespace(call_id="c1", name="get_reservation", arguments={}, response_id="r1")]

    await srv._run_tool_batch("r1", calls, _RimeConnection(session))
    await _continuations(srv)

    assert session.request_reply.await_args.kwargs["tool_call"] == CALL


@pytest.mark.asyncio
async def test_tool_round_is_continued_even_while_the_caller_speaks():
    """Prism doesn't reply to an acknowledgment, so skipping the continuation would leave the caller waiting."""
    srv = _bare_server()
    srv._tool_call_refs = {"c1": CALL}
    srv._response_refs = {"r1": RESPONSE}
    session = _Session()
    calls = [SimpleNamespace(call_id="c1", name="get_reservation", arguments={}, response_id="r1")]

    await srv._run_tool_batch("r1", calls, _RimeConnection(session), create_response=False)
    await _continuations(srv)

    session.submit_tool_result.assert_awaited_once()
    session.continue_reply.assert_awaited_once_with(RESPONSE)


def _assistant_entries(srv):
    return [e["value"] for e in srv.audit_log.transcript if e["message_type"] == "assistant"]


def _audio(ms):
    return rime.AudioChunk(data=b"\x00\x00" * (24 * ms), format=rime.PCMFormat(sample_rate=24000))


@pytest.mark.asyncio
async def test_a_reply_with_two_messages_logs_both():
    srv = _bare_server()
    first, second = _output("o1"), rime.OutputRef(response=RESPONSE, item_id="o2", output_index=1, content_index=0)
    session = _Session(
        rime.ResponseStarted(response=RESPONSE, cause="speech", parent=None),
        rime.MessageStarted(output=first),
        rime.TextDelta(output=first, delta="One moment."),
        rime.AudioDelta(output=first, audio=_audio(100)),
        rime.TextDone(output=first, text="One moment."),
        rime.MessageStarted(output=second),
        rime.TextDelta(output=second, delta="You are booked."),
        rime.AudioDelta(output=second, audio=_audio(100)),
        rime.TextDone(output=second, text="You are booked."),
        rime.ResponseEnded(response=RESPONSE, status="completed", reason=None),
    )

    await srv._process_rime_events(_RimeConnection(session), MagicMock(), asyncio.Queue())

    assert _assistant_entries(srv) == ["One moment. You are booked."]


@pytest.mark.asyncio
async def test_an_interrupted_reply_logs_only_the_text_prism_kept_for_the_played_audio():
    """Prism's text runs ahead of its audio; on a barge-in only the words of the played audio are logged."""
    srv = _bare_server()
    output = _output("o1")
    session = _Session(
        rime.ResponseStarted(response=RESPONSE, cause="speech", parent=None),
        rime.MessageStarted(output=output),
        rime.TextDelta(output=output, delta="Your flight leaves at nine and arrives at noon."),
        rime.AudioDelta(output=output, audio=_audio(500)),
        rime.SpeechStarted(item_id="u2", audio_start_ms=0),
        rime.TextDone(output=output, text="Your flight leaves at nine and arrives at noon."),
        rime.ResponseEnded(response=RESPONSE, status="cancelled", reason=None),
        rime.ItemTruncated(item_id="o1", content_index=0, audio_end_ms=500, kept_text="Your flight leaves"),
    )

    await srv._process_rime_events(_RimeConnection(session), MagicMock(), asyncio.Queue())

    report = session.report_playback.await_args.args[0]
    assert (report.output, report.audio_end_ms) == (output, 500)
    assert _assistant_entries(srv) == ["Your flight leaves [interrupted]"]


@pytest.mark.asyncio
async def test_speech_that_prism_does_not_stop_for_keeps_the_whole_reply():
    """An acknowledgment over a reply that Prism finishes is not an interruption."""
    srv = _bare_server()
    output = _output("o1")
    session = _Session(
        rime.ResponseStarted(response=RESPONSE, cause="speech", parent=None),
        rime.MessageStarted(output=output),
        rime.TextDelta(output=output, delta="Your flight leaves at nine."),
        rime.AudioDelta(output=output, audio=_audio(500)),
        rime.SpeechStarted(item_id="u2", audio_start_ms=0),
        rime.SpeechStopped(item_id="u2", audio_end_ms=300),
        rime.TextDone(output=output, text="Your flight leaves at nine."),
        rime.ResponseEnded(response=RESPONSE, status="completed", reason=None),
    )

    await srv._process_rime_events(_RimeConnection(session), MagicMock(), asyncio.Queue())

    session.report_playback.assert_not_awaited()
    assert _assistant_entries(srv) == ["Your flight leaves at nine."]


@pytest.mark.asyncio
async def test_a_refused_tool_result_does_not_stop_the_others_and_a_reply_is_requested():
    srv = _bare_server()
    second = rime.ToolCallRef(session_id="s", response_id="r1", call_id="c2")
    srv._tool_call_refs = {"c1": CALL, "c2": second}
    srv._response_refs = {"r1": RESPONSE}
    session = _Session()
    session.submit_tool_result.side_effect = [RimeInputError("Unknown or expired response reference"), None]
    calls = [
        SimpleNamespace(call_id=call_id, name="get_reservation", arguments={}, response_id="r1")
        for call_id in ("c1", "c2")
    ]

    await srv._run_tool_batch("r1", calls, _RimeConnection(session))
    await _continuations(srv)

    assert [c.args[0] for c in session.submit_tool_result.await_args_list] == [CALL, second]
    # A round missing a result never becomes ready to continue, so a new reply reports the results.
    session.continue_reply.assert_not_awaited()
    assert session.request_reply.await_args.kwargs["tool_call"] == second
