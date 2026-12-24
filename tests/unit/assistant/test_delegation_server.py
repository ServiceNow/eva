"""Tests for DelegationAssistantServer: shared prompts, judge text, helpers and the provider contract."""

from pathlib import Path
from unittest.mock import patch

import pytest

from eva.assistant.delegation_server import (
    DELEGATION_FRAMEWORKS,
    NEUTRAL_DELEGATE_ACTION,
    DelegationAssistantServer,
    build_delegation_addenda,
    build_function_tools,
    drop_empty_optional_args,
    judge_instructions,
    optional_param_names,
    parse_tool_arguments,
    tool_summaries,
)
from eva.assistant.muse_realtime_voice_server import MuseRealtimeVoiceAssistantServer
from eva.assistant.openai_live_server import OpenAILiveAssistantServer
from eva.models.agents import AgentConfig, AgentTool, AgentToolParameter
from eva.models.config import ModelConfig
from eva.orchestrator.worker import _get_server_class
from eva.utils.culture import get_language_addendum

REPO_ROOT = Path(__file__).resolve().parents[3]
AIRLINE_YAML = REPO_ROOT / "configs" / "agents" / "airline_agent.yaml"
SERVERS = {
    OpenAILiveAssistantServer: {"model": "gpt-live-1", "api_key": "k", "delegation_model": "gpt-6-luna"},
    MuseRealtimeVoiceAssistantServer: {"model": "muse-realtime-voice-1.0", "api_key": "k"},
}


def _make(server_cls, tmp_path, *, backchanneling="auto", instructions_suffix=""):
    agent = AgentConfig.from_yaml(AIRLINE_YAML)
    agent.instructions += instructions_suffix
    config = ModelConfig(
        s2s=SERVERS[server_cls]["model"], s2s_params=SERVERS[server_cls], backchanneling=backchanneling
    )
    with patch("eva.assistant.base_server.ToolExecutor"):
        return server_cls(
            current_date_time="2026-10-28 12:00",
            pipeline_config=config,
            agent=agent,
            agent_config_path=str(AIRLINE_YAML),
            scenario_db_path=str(tmp_path / "db.json"),
            output_dir=tmp_path / "out",
            port=0,
            conversation_id="conv",
        )


def test_every_delegation_framework_is_served_by_a_delegation_server():
    for framework in DELEGATION_FRAMEWORKS:
        assert issubclass(_get_server_class(framework), DelegationAssistantServer)


class TestSharedPrompts:
    def test_providers_get_the_same_prompts_except_the_delegation_action(self, tmp_path):
        live, muse = _make(OpenAILiveAssistantServer, tmp_path), _make(MuseRealtimeVoiceAssistantServer, tmp_path)
        assert live._backend_instructions == muse._backend_instructions
        neutral_live = live._frontend_instructions.replace(live._delegate_action, "<ACTION>")
        neutral_muse = muse._frontend_instructions.replace(muse._delegate_action, "<ACTION>")
        assert neutral_live == neutral_muse

    def test_both_models_get_the_realtime_prompt_with_the_agent_instructions_and_date(self, tmp_path):
        srv = _make(OpenAILiveAssistantServer, tmp_path)
        system_prompt = srv._build_system_prompt().rstrip()
        assert srv._frontend_instructions.startswith(system_prompt)
        assert srv._backend_instructions.startswith(system_prompt)
        assert "Today is 2026-10-28 12:00." in system_prompt and srv.agent.instructions in system_prompt
        assert "the voice model" in srv._frontend_instructions.removeprefix(system_prompt)
        assert "the delegation model" in srv._backend_instructions.removeprefix(system_prompt)

    def test_language_addendum_comes_from_the_agent_instructions(self, tmp_path):
        # The orchestrator appends the addendum to agent.instructions once, as for every other server.
        addendum = get_language_addendum("ja")
        srv = _make(MuseRealtimeVoiceAssistantServer, tmp_path, instructions_suffix=f"\n\n{addendum}")
        assert srv._frontend_instructions.count(addendum) == srv._backend_instructions.count(addendum) == 1

    @pytest.mark.parametrize(
        ("mode", "expected"), [("off", "Don't use backchannels."), ("auto", "Use moderate backchannels")]
    )
    def test_backchannel_policy_is_configurable_for_every_provider(self, tmp_path, mode, expected):
        for server_cls in SERVERS:
            text = _make(server_cls, tmp_path, backchanneling=mode)._frontend_instructions
            assert f"Backchannel policy: {expected}" in text

    def test_tool_list_has_each_tool_and_the_first_sentence_of_its_description(self):
        agent = AgentConfig.from_yaml(AIRLINE_YAML)
        lines = tool_summaries(agent).splitlines()
        assert len(lines) == len(agent.tools)
        assert (
            lines[0]
            == "- get_reservation: Retrieve flight reservation using confirmation number and passenger last name."
        )

    def test_greeting_wording_is_shared(self, tmp_path):
        live, muse = _make(OpenAILiveAssistantServer, tmp_path), _make(MuseRealtimeVoiceAssistantServer, tmp_path)
        assert live._greeting_text() == muse._greeting_text()
        assert live._greeting_text().endswith(live.initial_message)


class TestJudgeInstructions:
    def test_judges_see_the_instructions_and_both_addenda_with_a_neutral_delegation_action(self):
        agent = AgentConfig.from_yaml(AIRLINE_YAML)
        text = judge_instructions("POLICIES", agent, "off")
        frontend, backend = build_delegation_addenda(agent, "off", NEUTRAL_DELEGATE_ACTION)
        assert text.startswith("POLICIES\n\n## How this agent runs")
        assert frontend in text and backend in text
        assert "<|SpawnThinking|>" not in text and "Don't use backchannels." in text


class TestHelpers:
    def test_tools_are_flat_function_definitions(self):
        agent = AgentConfig.from_yaml(AIRLINE_YAML)
        tools = build_function_tools(agent)
        assert len(tools) == len(agent.tools) > 0
        for tool in tools:
            assert set(tool) == {"type", "name", "description", "parameters"}
            assert tool["type"] == "function"
            assert set(tool["parameters"]) == {"type", "properties", "required"}

    def test_optional_param_names_per_tool(self):
        tool = AgentTool(
            id="t",
            name="rebook_flight",
            description="d",
            required_parameters=["confirmation_number"],
            optional_parameters=[AgentToolParameter(name="flight_number"), "new_fare_class"],
        )
        agent = AgentConfig(
            id="a", name="A", description="d", role="r", instructions="i", tool_module_path="m", tools=[tool]
        )
        assert optional_param_names(agent) == {"rebook_flight": {"flight_number", "new_fare_class"}}

    def test_empty_optional_values_are_dropped_and_empty_required_ones_kept(self):
        args = {"confirmation_number": "", "flight_number": "", "new_fare_class": None, "waive": False}
        kept, dropped = drop_empty_optional_args(args, {"flight_number", "new_fare_class", "waive"})
        assert kept == {"confirmation_number": "", "waive": False}
        assert dropped == ["flight_number", "new_fare_class"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [('{"a": 1}', {"a": 1}), ({"a": 1}, {"a": 1}), ("[1]", {}), ("{bad", {}), (None, {}), ("", {})],
    )
    def test_tool_arguments_parse_to_an_object(self, raw, expected):
        assert parse_tool_arguments(raw) == expected
