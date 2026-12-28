"""Tests for the Gemini Live Duplex assistant server."""

import asyncio
import base64
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from eva.assistant.gemini_live_duplex_server import (
    _SILENCE_CHUNK_BYTES,
    INPUT_SAMPLE_RATE,
    GeminiLiveDuplexAssistantServer,
    build_interaction_params,
)
from eva.models.agents import AgentConfig, AgentTool, AgentToolParameter
from eva.models.config import ModelConfig
from eva.orchestrator.worker import _get_server_class

S2S_PARAMS = {"model": "gemini-live-duplex-1", "api_key": "AIza-test"}
LOUD = (3000).to_bytes(2, "little", signed=True) * 2400  # 100 ms at 24 kHz
QUIET = b"\x00" * 4800


def _agent() -> AgentConfig:
    return AgentConfig(
        id="a1",
        name="Test Agent",
        description="desc",
        role="role",
        instructions="be helpful",
        tool_module_path="eva.assistant.tools.airline_tools",
        tools=[
            AgentTool(
                id="t1",
                name="Lookup Booking",
                description="Look up a booking",
                required_parameters=[AgentToolParameter(name="booking_id", type="str", description="The booking id")],
            )
        ],
    )


def _make_server(tmp_path, s2s_params=None, backchanneling="auto") -> GeminiLiveDuplexAssistantServer:
    model_config = ModelConfig(
        s2s="gemini-live-duplex-1",
        s2s_params=S2S_PARAMS if s2s_params is None else s2s_params,
        backchanneling=backchanneling,
    )
    with patch("eva.assistant.base_server.ToolExecutor"):
        return GeminiLiveDuplexAssistantServer(
            current_date_time="2026-10-28 12:00",
            pipeline_config=model_config,
            agent=_agent(),
            agent_config_path=str(tmp_path / "airline_agent.yaml"),
            scenario_db_path=str(tmp_path / "db.json"),
            output_dir=tmp_path / "out",
            port=0,
            conversation_id="conv",
        )


def _fake_live() -> MagicMock:
    live = MagicMock()
    live.send = AsyncMock()
    return live


def _sent(live: MagicMock) -> list[dict]:
    return [c.args[0] for c in live.send.await_args_list]


def test_framework_is_registered():
    assert _get_server_class("gemini_live_duplex") is GeminiLiveDuplexAssistantServer


def test_client_uses_developer_api_even_when_vertex_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "1")
    client = _make_server(tmp_path)._create_client()
    assert client._api_client.vertexai is False
    assert client._api_client._http_options.base_url.startswith("https://generativelanguage.googleapis.com")


class TestBuildInteractionParams:
    def test_minimal_params(self):
        params = build_interaction_params(model="gemini-live-duplex-1", system_instruction="SYS", tools=[])
        assert params == {
            "model": "gemini-live-duplex-1",
            "store": False,
            "system_instruction": "SYS",
            "generation_config": {"speech_config": [{"voice": "Fola"}]},
        }

    def test_optional_fields(self):
        tools = [{"type": "function", "name": "t", "description": "d", "parameters": {"type": "object"}}]
        params = build_interaction_params(
            model="m", system_instruction="SYS", tools=tools, voice="Kore", language_code="en-US", thinking_level="low"
        )
        assert params["tools"] == tools
        assert params["generation_config"] == {
            "speech_config": [{"voice": "Kore", "language": "en-US"}],
            "thinking_level": "low",
        }


class TestServerInit:
    @pytest.mark.parametrize("missing", ["model", "api_key"])
    def test_missing_required_s2s_param_raises(self, tmp_path, missing):
        with pytest.raises(ValueError, match=missing):
            _make_server(tmp_path, {k: v for k, v in S2S_PARAMS.items() if k != missing})

    def test_interaction_params_use_realtime_prompt_greeting_and_agent_tools(self, tmp_path):
        srv = _make_server(tmp_path, {**S2S_PARAMS, "voice": "Kore", "thinking_level": "high"})
        params = srv._interaction_params
        instruction = params["system_instruction"]
        assert "Today is 2026-10-28 12:00." in instruction
        assert srv.initial_message in instruction
        assert "Model backchannel frequency" not in instruction
        assert [t["name"] for t in params["tools"]] == [t.function_name for t in _agent().tools]
        assert params["generation_config"]["thinking_level"] == "high"
        assert params["generation_config"]["speech_config"] == [{"voice": "Kore"}]
        assert srv._audio_sample_rate == 24000

    def test_backchanneling_off_appends_googles_block_last(self, tmp_path):
        instruction = _make_server(tmp_path, backchanneling="off")._interaction_params["system_instruction"]
        block = instruction.rsplit("\n\n", 1)[1]
        assert block.startswith("Model backchannel frequency: LOW.\n- Do not emit mid-turn backchannels")


@pytest.mark.asyncio
class TestEvents:
    async def test_transcripts_route_by_source_and_skip_interim(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._tracker = MagicMock()
        srv._tracker.on_output_transcript.return_value = []
        srv._user_has_spoken = True
        q = asyncio.Queue()
        for event in [
            SimpleNamespace(event_type="output.transcript.start", transcript_id="tr_0", source="user"),
            SimpleNamespace(event_type="output.transcript.start", transcript_id="tr_1", source="model"),
            SimpleNamespace(
                event_type="output.transcript.delta", transcript_id="tr_0", text="hi", transcription_type="interim"
            ),
            SimpleNamespace(
                event_type="output.transcript.delta", transcript_id="tr_0", text="hello", transcription_type="final"
            ),
            SimpleNamespace(
                event_type="output.transcript.delta", transcript_id="tr_1", text="Hi there", transcription_type=None
            ),
            SimpleNamespace(event_type="output.transcript.stop", transcript_id="tr_0"),
        ]:
            await srv._handle_live_event(event, q)
        (user_call,) = srv._tracker.on_input_transcript.call_args_list
        assert user_call.args[0] == "hello"
        (model_call,) = srv._tracker.on_output_transcript.call_args_list
        assert model_call.args[0] == "Hi there"
        assert srv._transcript_sources == {"tr_1": "model"}

    async def test_user_transcript_before_caller_speaks_is_dropped(self, tmp_path):
        # Greet-first sessions open with a synthetic user turn carrying the greeting; the caller never said it.
        srv = _make_server(tmp_path)
        srv._tracker = MagicMock()
        q = asyncio.Queue()
        for event in [
            SimpleNamespace(event_type="output.transcript.start", transcript_id="tr_0", source="user"),
            SimpleNamespace(
                event_type="output.transcript.delta", transcript_id="tr_0", text=" Hello!", transcription_type="final"
            ),
        ]:
            await srv._handle_live_event(event, q)
        srv._tracker.on_input_transcript.assert_not_called()

        srv._user_has_spoken = True
        for event in [
            SimpleNamespace(event_type="output.transcript.start", transcript_id="tr_2", source="user"),
            SimpleNamespace(
                event_type="output.transcript.delta", transcript_id="tr_2", text=" Hi", transcription_type="final"
            ),
        ]:
            await srv._handle_live_event(event, q)
        (call,) = srv._tracker.on_input_transcript.call_args_list
        assert call.args[0] == " Hi"

    async def test_function_call_runs_tool_and_sends_result(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._live = _fake_live()
        srv._fw_log = MagicMock()
        srv.execute_tool = AsyncMock(return_value={"status": "success", "booking": "ABC"})
        event = SimpleNamespace(
            event_type="function_call", call_id="c1", name="lookup_booking", arguments={"booking_id": "ABC"}
        )
        await srv._handle_live_event(event, asyncio.Queue())
        await asyncio.gather(*srv._tool_tasks)
        srv.execute_tool.assert_awaited_once_with("lookup_booking", {"booking_id": "ABC"})
        assert _sent(srv._live) == [
            {
                "event_type": "function_result",
                "call_id": "c1",
                "name": "lookup_booking",
                "is_error": False,
                "result": {"status": "success", "booking": "ABC"},
            }
        ]

    async def test_failed_tool_sends_error_result_and_completes_audit_pair(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._live = _fake_live()
        srv.audit_log = MagicMock()
        srv.execute_tool = AsyncMock(side_effect=RuntimeError("boom"))
        await srv._run_tool_call("c1", "lookup_booking", {})
        (sent,) = _sent(srv._live)
        assert sent["is_error"] is True and sent["result"]["error_type"] == "execution_error"
        srv.audit_log.append_tool_response.assert_called_once()

    async def test_quiet_audio_before_speech_is_not_queued(self, tmp_path):
        srv = _make_server(tmp_path)
        q = asyncio.Queue()
        await srv._on_audio(base64.b64encode(QUIET).decode(), q)
        assert q.empty()
        await srv._on_audio(base64.b64encode(LOUD).decode(), q)
        assert q.qsize() == 5  # 100 ms as 20 ms mulaw chunks
        chunk, loud, pcm = q.get_nowait()
        assert len(chunk) == 160 and loud and len(pcm) == 960

    async def test_reconnects_with_same_interaction_after_requires_reconnection(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._interaction_id = "int_1"

        def live_with(events):
            live = _fake_live()

            async def receive():
                for e in events:
                    yield e

            live.receive = receive
            return live

        srv._live = live_with([SimpleNamespace(event_type="interaction.requires_reconnection")])
        second = live_with([SimpleNamespace(event_type="interaction.completed")])
        client = MagicMock()
        client.aio.interactions.connect = AsyncMock(return_value=second)
        await srv._process_live_events(client, asyncio.Queue())
        client.aio.interactions.connect.assert_awaited_once_with("int_1", api_version="v1beta")
        assert srv._live is second


@pytest.mark.asyncio
class TestInput:
    async def test_user_audio_is_sent_at_16k_and_recorded_at_24k(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._live = _fake_live()
        frame = base64.b64encode(b"\xff" * 160).decode("ascii")  # 20 ms of 8 kHz mu-law
        websocket = MagicMock()
        websocket.receive_text = AsyncMock(
            side_effect=[json.dumps({"event": "media", "media": {"payload": frame}}), json.dumps({"event": "stop"})]
        )
        await srv._forward_user_audio(websocket)
        (sent,) = _sent(srv._live)
        assert sent["event_type"] == "input.audio.append"
        # The resampler's first frame comes out a sample short.
        assert abs(len(base64.b64decode(sent["data"])) - INPUT_SAMPLE_RATE // 50 * 2) <= 2
        assert len(srv.user_audio_buffer) == 24000 // 50 * 2

    async def test_feeds_silence_when_no_user_audio_arrives(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._live = _fake_live()
        srv._started.set()
        task = asyncio.create_task(srv._feed_silence())
        await asyncio.sleep(0.35)
        task.cancel()
        await task
        sent = _sent(srv._live)
        assert sent
        assert all(base64.b64decode(e["data"]) == b"\x00" * _SILENCE_CHUNK_BYTES for e in sent)

    async def test_no_silence_while_user_audio_flows(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._live = _fake_live()
        srv._started.set()
        task = asyncio.create_task(srv._feed_silence())
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            srv._last_user_audio_mono = time.monotonic()
            await asyncio.sleep(0.02)
        task.cancel()
        await task
        srv._live.send.assert_not_awaited()

    async def test_send_drops_events_when_connection_is_down(self, tmp_path):
        srv = _make_server(tmp_path)
        srv._live = _fake_live()
        srv._live.send.side_effect = RuntimeError("This live interaction is already terminal.")
        assert await srv._send({"event_type": "input.audio.append", "data": ""}) is False
