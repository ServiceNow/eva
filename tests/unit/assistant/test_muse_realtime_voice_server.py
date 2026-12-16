"""Tests for the Muse Realtime Voice (Meta voice API) server: handshake, envelopes and the backend tool loop."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from eva.assistant.muse_realtime_voice_server import (
    DEFAULT_URL,
    MAX_STEP_RETRIES,
    RATE_LIMIT_RETRY_DELAYS_S,
    MuseRealtimeVoiceAssistantServer,
    _MuseConnection,
    _session_access_token,
)

TOOLS = [{"type": "function", "name": "get_reservation", "description": "d", "parameters": {"type": "object"}}]


class _Recorder:
    """Records method calls, standing in for the audit log."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))


class _Conn:
    """Records the client events the server sends."""

    def __init__(self):
        self.sent = []

    async def send(self, event):
        self.sent.append(event)


class _Frames:
    """A WebSocket that yields the given server events, wrapped in envelopes."""

    def __init__(self, *events):
        self.frames = [json.dumps({"type": e["type"], "message": e}) for e in events]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.frames:
            raise StopAsyncIteration
        return self.frames.pop(0)


def _bare_server(**s2s_params) -> MuseRealtimeVoiceAssistantServer:
    srv = object.__new__(MuseRealtimeVoiceAssistantServer)
    srv._model = "muse-realtime-voice-1.0"
    srv._system_prompt = "You are an airline agent."
    srv._realtime_tools = TOOLS
    srv.pipeline_config = SimpleNamespace(s2s_params={"api_key": "secret", "model": srv._model, **s2s_params})
    srv._access_token = "secret"
    srv._retry_tasks = set()
    srv._fw_log = None
    srv.audit_log = _Recorder()
    srv._delegations_with_outputs = set()
    srv._step_retries = {}
    srv._session_id = "abc"
    srv._event_log_path = None
    return srv


def _logged(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_event_log_keeps_both_directions_and_skips_audio(tmp_path):
    srv = _bare_server()
    srv._event_log_path = tmp_path / "muse_events.jsonl"
    srv._log_event("server", {"type": "response.output_audio.delta", "delta": "AAAA"})
    srv._log_event("server", {"type": "response.output_audio_transcript.done", "transcript": "Hi."})
    srv._log_event("client", {"type": "input_audio_buffer.append", "audio": "AAAA"})
    srv._log_event("client", {"type": "response.create"})
    user_item = {
        "type": "conversation.item.added",
        "item": {"id": "m1", "role": "user", "content": [{"type": "audio", "audio": "AAAA", "transcript": "Hi."}]},
    }
    srv._log_event("server", user_item)
    entries = _logged(srv._event_log_path)
    assert [(e["dir"], e["event"]["type"]) for e in entries] == [
        ("server", "response.output_audio_transcript.done"),
        ("client", "response.create"),
        ("server", "conversation.item.added"),
    ]
    assert all(isinstance(e["ts_ms"], int) for e in entries)
    assert entries[2]["event"]["item"]["content"] == [{"type": "audio", "transcript": "Hi."}]
    assert user_item["item"]["content"][0]["audio"] == "AAAA"


async def test_handshake_is_logged_without_the_secret(tmp_path):
    srv = _bare_server()
    srv._event_log_path = tmp_path / "muse_events.jsonl"
    ws = _Conn()
    await srv._send_handshake(SimpleNamespace(send=ws.send))
    assert json.loads(ws.sent[0])["authorization"] == {"access_token": "secret"}
    (entry,) = _logged(srv._event_log_path)
    assert entry["event"]["type"] == "handshake" and "authorization" not in entry["event"]
    assert "secret" not in srv._event_log_path.read_text()
    assert entry["event"]["session"]["delegation"]["responses"]["tools"] == TOOLS


async def test_connection_reports_sent_events():
    seen, ws = [], _Conn()
    conn = _MuseConnection(SimpleNamespace(send=ws.send), on_send=seen.append)
    await conn.send({"type": "response.create"})
    assert seen == [{"type": "response.create"}] and len(ws.sent) == 1


def test_handshake_sends_privacy_log_level_only_when_set():
    assert "request_info" not in _bare_server()._build_handshake()
    handshake = _bare_server(privacy_log_level="ALL")._build_handshake()
    assert handshake["request_info"] == {"privacy_log_level": "ALL"}


def test_handshake_has_ember_max_defaults():
    handshake = _bare_server()._build_handshake()
    assert set(handshake) == {"model", "session", "authorization"}
    assert handshake["model"] == "muse-realtime-voice-1.0"
    assert handshake["authorization"] == {"access_token": "secret"}
    session = handshake["session"]
    assert session["instructions"] == "You are an airline agent."
    assert session["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert session["audio"]["output"]["voice"] == "jade"
    responses = session["delegation"]["responses"]
    assert session["delegation"]["type"] == "RESPONSES"
    assert responses["model"] == "muse-ember-1.0"
    assert responses["reasoning"] == {"effort": "max"}
    assert responses["tools"] == TOOLS
    assert responses["instructions"].endswith("\n\nYou are an airline agent.")


def test_handshake_takes_backend_and_voice_overrides():
    srv = _bare_server(backend_model="muse-wonder-1.0", backend_reasoning_effort="high", voice="zuck")
    session = srv._build_handshake()["session"]
    assert session["delegation"]["responses"]["model"] == "muse-wonder-1.0"
    assert session["delegation"]["responses"]["reasoning"] == {"effort": "high"}
    assert session["audio"]["output"]["voice"] == "zuck"


def test_handshake_turns_device_directedness_off_in_any_user_mode():
    audio_input = _bare_server()._build_handshake()["session"]["audio"]["input"]
    assert audio_input["device_directedness"] is False and audio_input["speaker_mode"] == "ANY_USER"


def test_handshake_sets_the_backend_output_budget_and_sequential_tool_calls():
    responses = _bare_server()._build_handshake()["session"]["delegation"]["responses"]
    assert responses["max_output_tokens"] == 16384 and responses["parallel_tool_calls"] is False


async def test_greeting_is_a_developer_instruction_then_a_response():
    srv = _bare_server()
    srv.initial_message = "Hello! How can I help you today?"
    conn = _Conn()
    await srv._send_greeting(conn)
    assert conn.sent == [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "instruction",
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Say this to the user, word for word:\n\nHello! How can I help you today?",
                    }
                ],
            },
        },
        {"type": "response.create"},
    ]


def test_session_url_adds_the_session_id():
    assert _bare_server()._session_url() == f"{DEFAULT_URL}?session_id=abc"
    assert _bare_server(url="wss://h/r?client_id=x")._session_url() == "wss://h/r?client_id=x&session_id=abc"


def test_connections_use_the_proxy_setting():
    assert "ssl" not in _bare_server()._connect_options(DEFAULT_URL)
    assert _bare_server()._connect_options("wss://api.meta.ai/x")["proxy"] is True
    assert _bare_server(proxy="http://proxy.example:8080")._connect_options("wss://api.meta.ai/x")["proxy"] == (
        "http://proxy.example:8080"
    )


def test_decode_unwraps_envelopes_and_rejects_other_frames():
    assert MuseRealtimeVoiceAssistantServer._decode('{"type": "a.b", "message": {"type": "a.b", "x": 1}}') == {
        "type": "a.b",
        "x": 1,
    }
    assert MuseRealtimeVoiceAssistantServer._decode("not json") is None
    assert MuseRealtimeVoiceAssistantServer._decode('{"type": "a.b"}') is None


async def test_connection_wraps_client_events_and_appends_audio():
    ws = _Conn()
    conn = _MuseConnection(SimpleNamespace(send=ws.send))
    await conn.input_audio_buffer.append(audio="AAAA")
    assert json.loads(ws.sent[0]) == {
        "type": "input_audio_buffer.append",
        "message": {"type": "input_audio_buffer.append", "audio": "AAAA"},
    }


async def test_wait_for_session_created_returns_or_raises_on_error():
    srv = _bare_server()
    await srv._wait_for_session_created(_Frames({"type": "rate_limits.updated"}, {"type": "session.created"}))
    with pytest.raises(RuntimeError, match="handshake refused"):
        await srv._wait_for_session_created(_Frames({"type": "error", "error": {"message": "bad secret"}}))
    with pytest.raises(ConnectionError):
        await srv._wait_for_session_created(_Frames())


async def test_tool_calls_run_eva_tools_then_step_the_delegation_once():
    srv = _bare_server()
    executed = []

    async def execute_tool(name, arguments):
        executed.append((name, arguments))
        return {"status": "success", "name": name}

    srv.execute_tool = execute_tool
    conn = _Conn()
    for event in [
        {"type": "conversation.delegation.created", "delegation_id": "d1"},
        {
            "type": "delegation.tool_call",
            "delegation_id": "d1",
            "call_id": "c1",
            "name": "get_reservation",
            "arguments": '{"confirmation_number": "ABC123"}',
        },
        {
            "type": "delegation.tool_call",
            "delegation_id": "d1",
            "call_id": "c2",
            "name": "get_flight",
            "arguments": "not json",
        },
        {"type": "delegation.response.done", "delegation_id": "d1", "status": "completed"},
        {"type": "delegation.item.created", "item": {"call_id": "c1"}},
        {"type": "delegation.response.done", "delegation_id": "d1", "status": "completed", "output_text": "Done."},
    ]:
        await srv._handle_delegation_event(event, conn)

    assert executed == [("get_reservation", {"confirmation_number": "ABC123"}), ("get_flight", {})]
    assert conn.sent == [
        {
            "type": "delegation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "c1",
                "output": {"type": "text", "value": json.dumps({"status": "success", "name": "get_reservation"})},
            },
        },
        {
            "type": "delegation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "c2",
                "output": {"type": "text", "value": json.dumps({"status": "success", "name": "get_flight"})},
            },
        },
        {"type": "delegation.response.create", "delegation_id": "d1"},
    ]


async def test_failed_steps_are_retried_up_to_the_limit():
    srv = _bare_server()
    conn = _Conn()
    failed = {"type": "delegation.response.done", "delegation_id": "d1", "status": "failed", "error": {"message": "x"}}
    for _ in range(MAX_STEP_RETRIES + 1):
        await srv._handle_delegation_event(failed, conn)
    assert conn.sent == [{"type": "delegation.response.create", "delegation_id": "d1"}] * MAX_STEP_RETRIES


async def test_a_retried_step_with_tool_outputs_ends_the_delegation_when_it_completes():
    srv = _bare_server()

    async def execute_tool(name, arguments):
        return {"status": "success"}

    srv.execute_tool = execute_tool
    conn = _Conn()
    for event in [
        {"type": "conversation.delegation.created", "delegation_id": "d1"},
        {"type": "delegation.tool_call", "delegation_id": "d1", "call_id": "c1", "name": "get_reservation"},
        {"type": "delegation.response.done", "delegation_id": "d1", "status": "failed", "error": {"message": "x"}},
        {"type": "delegation.response.done", "delegation_id": "d1", "status": "completed", "output_text": "Done."},
    ]:
        await srv._handle_delegation_event(event, conn)
    assert [e["type"] for e in conn.sent] == ["delegation.item.create", "delegation.response.create"]


async def test_a_completed_step_gives_the_next_step_all_its_retries():
    srv = _bare_server()
    conn = _Conn()
    failed = {"type": "delegation.response.done", "delegation_id": "d1", "status": "failed", "error": {"message": "x"}}
    completed = {"type": "delegation.response.done", "delegation_id": "d1", "status": "completed"}
    for event in [failed] * MAX_STEP_RETRIES + [completed] + [failed] * MAX_STEP_RETRIES:
        await srv._handle_delegation_event(event, conn)
    assert conn.sent == [{"type": "delegation.response.create", "delegation_id": "d1"}] * (2 * MAX_STEP_RETRIES)


async def test_delegations_are_logged_as_gpt_live_logs_them():
    srv = _bare_server()
    written = []
    srv._fw_log = SimpleNamespace(write=lambda kind, data: written.append((kind, data)))
    await srv._handle_delegation_event({"type": "conversation.delegation.created", "delegation_id": "d1"}, _Conn())
    assert written == [("delegation", {"frame": "delegation", "delegation_id": "d1", "response_id": None})]


async def test_superseded_step_with_outputs_is_not_continued():
    srv = _bare_server()
    srv._delegations_with_outputs = {"d1"}
    conn = _Conn()
    await srv._handle_delegation_event(
        {"type": "delegation.response.done", "delegation_id": "d1", "status": "superseded"}, conn
    )
    assert conn.sent == [] and srv._delegations_with_outputs == set()


async def test_speech_events_go_to_the_openai_handlers_and_delegate_calls_do_not():
    srv = _bare_server()
    routed = []

    async def handle_openai_event(event, conn, websocket, queue):
        routed.append(event)

    srv._handle_openai_event = handle_openai_event
    conn = _Conn()
    await srv._handle_muse_event(
        {"type": "response.done", "response": {"id": "r1", "status": "completed", "output": []}}, conn, None, None
    )
    await srv._handle_muse_event(
        {"type": "response.function_call_arguments.done", "name": "delegate"}, conn, None, None
    )
    assert len(routed) == 1
    assert routed[0].type == "response.done" and routed[0].response.id == "r1" and routed[0].response.output == []


def test_a_list_of_api_keys_is_taken_in_turn_per_session():
    keys = ["k0", "k1", "k2"]
    picks = [_session_access_token(keys) for _ in range(4)]
    start = keys.index(picks[0])
    assert picks == [keys[(start + i) % len(keys)] for i in range(4)]
    assert _session_access_token("secret") == "secret"


async def test_rate_limited_steps_back_off_then_give_up(monkeypatch):
    delays = []

    async def no_wait(delay):
        delays.append(delay)

    monkeypatch.setattr("eva.assistant.muse_realtime_voice_server.asyncio.sleep", no_wait)
    srv = _bare_server()
    conn = _Conn()
    limited = {
        "type": "delegation.response.done",
        "delegation_id": "d1",
        "status": "failed",
        "error": {"type": "rate_limit_error", "message": "Rate limit exceeded."},
    }
    for _ in range(len(RATE_LIMIT_RETRY_DELAYS_S) + 1):
        await srv._handle_delegation_event(limited, conn)
    await asyncio.gather(*srv._retry_tasks)
    assert delays == list(RATE_LIMIT_RETRY_DELAYS_S)
    assert conn.sent == [{"type": "delegation.response.create", "delegation_id": "d1"}] * len(RATE_LIMIT_RETRY_DELAYS_S)
