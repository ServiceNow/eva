"""Tests for orchestrator/preflight.py — preflight model probes."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, patch

import pytest
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService

from eva.models.config import ModelConfig, RunConfig
from eva.orchestrator import preflight
from eva.orchestrator.preflight import (
    PreflightError,
    _run_preflight,
    run_preflight,
)

_MODEL_LIST = [{"model_name": "test-model", "litellm_params": {"model": "test"}}]
# Preserve PATH so pydub's lazy ffmpeg lookup doesn't KeyError under clear=True.
_BASE_ENV = {
    "EVA_MODEL_LIST": json.dumps(_MODEL_LIST),
    "PATH": os.environ.get("PATH", ""),
    # The default (cascade) user simulator requires these keys.
    "ELEVENLABS_API_KEY": "test_key",
    "CARTESIA_API_KEY": "test_key",
    "OPENAI_API_KEY": "test_key",
    "GOOGLE_API_KEY": "test_key",
}


@pytest.fixture(autouse=True)
def judge_client():
    """Stub the validation-judge client so judge probes make no network calls."""
    with patch.object(preflight, "LLMClient") as client:
        client.return_value.generate_text = AsyncMock(return_value=("pong", None))
        yield client


class _GoodTTS(TTSService):
    async def run_tts(self, text, context_id=None) -> AsyncGenerator[Frame | None, None]:
        yield TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=24000, num_channels=1)


class _BadTTS(TTSService):
    async def run_tts(self, text, context_id=None) -> AsyncGenerator[Frame | None, None]:
        await self.push_error(ErrorFrame("401 Unauthorized"))
        return
        yield  # pragma: no cover — makes this an async generator


class _GoodSTT(STTService):
    """STT that connects fine and emits nothing (silence in → no transcript)."""

    async def run_stt(self, audio) -> AsyncGenerator[Frame | None, None]:
        yield None


def _cascade_config(tmp_path) -> RunConfig:
    with patch.dict(os.environ, _BASE_ENV, clear=True):
        return RunConfig(
            model=ModelConfig(
                llm="test-model",
                stt="deepgram",
                tts="cartesia",
                stt_params={"api_key": "k", "model": "nova-2", "alias": "deepgram-prod"},
                tts_params={"api_key": "k", "model": "sonic"},
            ),
            user_simulator={"provider": "elevenlabs"},  # keep the probe set to the assistant's models
            output_dir=tmp_path / "out",
            run_id="r",
        )


@pytest.mark.asyncio
async def test_cascade_all_pass(tmp_path):
    cfg = _cascade_config(tmp_path)
    with (
        patch.object(preflight, "create_stt_service", return_value=_GoodSTT()),
        patch.object(preflight, "create_tts_service", return_value=_GoodTTS()),
        patch.object(preflight, "LiteLLMClient") as llm,
    ):
        llm.return_value.complete = AsyncMock(return_value=("pong", {}))
        results = await _run_preflight(cfg)

    assert {r.model_type for r in results} == {"LLM", "STT", "TTS", "VALIDATION_JUDGE"}
    assert all(r.ok for r in results)
    # Display name uses the params alias when present.
    assert next(r for r in results if r.model_type == "STT").model_alias == "deepgram-prod"


@pytest.mark.asyncio
async def test_llm_failure_is_reported(tmp_path):
    cfg = _cascade_config(tmp_path)
    with (
        patch.object(preflight, "create_stt_service", return_value=_GoodSTT()),
        patch.object(preflight, "create_tts_service", return_value=_GoodTTS()),
        patch.object(preflight, "LiteLLMClient") as llm,
    ):
        llm.return_value.complete = AsyncMock(side_effect=Exception("401 invalid api key"))
        results = await _run_preflight(cfg)

    llm_result = next(r for r in results if r.model_type == "LLM")
    assert not llm_result.ok
    assert "401" in llm_result.detail


@pytest.mark.asyncio
async def test_tts_error_frame_fails(tmp_path):
    cfg = _cascade_config(tmp_path)
    with (
        patch.object(preflight, "create_stt_service", return_value=_GoodSTT()),
        patch.object(preflight, "create_tts_service", return_value=_BadTTS()),
        patch.object(preflight, "LiteLLMClient") as llm,
    ):
        llm.return_value.complete = AsyncMock(return_value=("pong", {}))
        results = await _run_preflight(cfg)

    tts_result = next(r for r in results if r.model_type == "TTS")
    assert not tts_result.ok
    assert "Unauthorized" in tts_result.detail


@pytest.mark.asyncio
async def test_s2s_is_skipped(tmp_path):
    with patch.dict(os.environ, _BASE_ENV, clear=True):
        cfg = RunConfig(
            model=ModelConfig(s2s="gpt-realtime", s2s_params={"api_key": "k", "model": "gpt-realtime"}),
            framework="openai_realtime",
            user_simulator={"provider": "elevenlabs"},  # keep the probe set to the assistant's models
            output_dir=tmp_path / "out",
            run_id="r",
        )
    results = await _run_preflight(cfg)
    # Only the validation judges are probed; the S2S assistant itself is skipped.
    assert {r.model_type for r in results} == {"VALIDATION_JUDGE"}
    assert all(r.ok for r in results)


@pytest.mark.asyncio
async def test_validation_judges_probed_per_metric(tmp_path, judge_client):
    cfg = _cascade_config(tmp_path)
    with (
        patch.object(preflight, "create_stt_service", return_value=_GoodSTT()),
        patch.object(preflight, "create_tts_service", return_value=_GoodTTS()),
        patch.object(preflight, "LiteLLMClient") as llm,
    ):
        llm.return_value.complete = AsyncMock(return_value=("pong", {}))
        results = await _run_preflight(cfg)

    judges = [r for r in results if r.model_type == "VALIDATION_JUDGE"]
    assert {r.model_alias for r in judges} == {"user_behavioral_fidelity", "user_speech_fidelity"}
    assert judge_client.call_args_list[0].kwargs["max_retries"] == 0


@pytest.mark.asyncio
async def test_validation_judge_failure_names_model(tmp_path, judge_client):
    cfg = _cascade_config(tmp_path)
    judge_client.return_value.generate_text = AsyncMock(side_effect=Exception("no healthy deployments"))
    with (
        patch.object(preflight, "create_stt_service", return_value=_GoodSTT()),
        patch.object(preflight, "create_tts_service", return_value=_GoodTTS()),
        patch.object(preflight, "LiteLLMClient") as llm,
    ):
        llm.return_value.complete = AsyncMock(return_value=("pong", {}))
        results = await _run_preflight(cfg)

    failed = [r for r in results if not r.ok]
    assert {r.model_type for r in failed} == {"VALIDATION_JUDGE"}
    assert all("judge model" in r.detail and "no healthy deployments" in r.detail for r in failed)


@pytest.mark.asyncio
async def test_validation_judge_uses_metric_config_override(tmp_path, judge_client):
    with patch.dict(os.environ, _BASE_ENV, clear=True):
        cfg = RunConfig(
            model=ModelConfig(s2s="gpt-realtime", s2s_params={"api_key": "k", "model": "gpt-realtime"}),
            framework="openai_realtime",
            metric_configs={"user_speech_fidelity": {"audio_judge_model": "my-audio-judge"}},
            output_dir=tmp_path / "out",
            run_id="r",
        )
    await _run_preflight(cfg)

    assert "my-audio-judge" in {c.kwargs["model"] for c in judge_client.call_args_list}


@pytest.mark.asyncio
async def test_guard_times_out():
    async def hang():
        await asyncio.sleep(10)
        return True, ""

    result = await preflight._guard("LLM", "m", hang(), timeout=0.05)
    assert not result.ok
    assert "timed out" in result.detail


@pytest.mark.asyncio
async def test_or_raise_passes_when_all_ok(tmp_path):
    cfg = _cascade_config(tmp_path)
    with (
        patch.object(preflight, "create_stt_service", return_value=_GoodSTT()) as stt,
        patch.object(preflight, "create_tts_service", return_value=_GoodTTS()) as tts,
        patch.object(preflight, "LiteLLMClient") as llm,
    ):
        llm.return_value.complete = AsyncMock(return_value=("pong", {}))
        await run_preflight(cfg)
        stt.assert_called_once()
        tts.assert_called_once()
        llm.assert_called_once()


@pytest.mark.asyncio
async def test_or_raise_raises_on_failure(tmp_path):
    cfg = _cascade_config(tmp_path)
    with (
        patch.object(preflight, "create_stt_service", return_value=_GoodSTT()),
        patch.object(preflight, "create_tts_service", return_value=_GoodTTS()),
        patch.object(preflight, "LiteLLMClient") as llm,
    ):
        llm.return_value.complete = AsyncMock(side_effect=Exception("401"))
        with pytest.raises(PreflightError, match="LLM"):
            await run_preflight(cfg)


@pytest.mark.asyncio
async def test_or_raise_noop_when_disabled(tmp_path):
    cfg = _cascade_config(tmp_path)
    cfg.preflight = False
    with patch.object(preflight, "run_preflight") as probe:
        await run_preflight(cfg)
        probe.assert_not_called()
