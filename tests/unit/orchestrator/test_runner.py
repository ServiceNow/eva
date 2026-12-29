"""Tests for BenchmarkRunner."""

import json
import os
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from eva.assistant.base_server import RECORD_INVALID_REASON
from eva.models.config import ModelConfig, RunConfig
from eva.models.results import ConversationResult
from eva.orchestrator.runner import BenchmarkRunner, is_record_invalid
from eva.orchestrator.validation_runner import ValidationResult
from tests.unit.conftest import make_evaluation_record

_MODEL_LIST = [{"model_name": "test", "litellm_params": {"model": "test"}}]
_BASE_ENV = {
    "EVA_MODEL_LIST": json.dumps(_MODEL_LIST),
    # The default (cascade) user simulator requires these keys.
    "ELEVENLABS_API_KEY": "test_key",
    "CARTESIA_API_KEY": "test_key",
    "OPENAI_API_KEY": "test_key",
    "GOOGLE_API_KEY": "test_key",
}
_SIMULATOR_KEYS_ENV = {
    "ELEVENLABS_API_KEY": "test_key",
    "CARTESIA_API_KEY": "test_key",
    "OPENAI_API_KEY": "test_key",
    "GOOGLE_API_KEY": "test_key",
}


def _make_record(record_id: str):
    return make_evaluation_record(record_id)


@patch.dict(os.environ, _BASE_ENV, clear=True)
def _make_config(tmp_path: Path, max_concurrent: int = 3) -> RunConfig:
    """Create a minimal RunConfig for testing."""
    return RunConfig(
        model=ModelConfig(
            llm="test-model",
            stt="deepgram",
            tts="cartesia",
            stt_params={"api_key": "k", "model": "nova-2"},
            tts_params={"api_key": "k", "model": "sonic"},
        ),
        max_concurrent_conversations=max_concurrent,
        output_dir=tmp_path / "output",
        run_id="test-run",
    )


def _make_runner(config: RunConfig) -> BenchmarkRunner:
    """Create a BenchmarkRunner with mocked agent loading."""
    with patch.object(BenchmarkRunner, "_load_agent_config", return_value=MagicMock()):
        return BenchmarkRunner(config)


class TestFilterRecords:
    def test_debug_mode_returns_one_record(self, tmp_path):
        """Debug mode returns only the first record."""
        config = _make_config(tmp_path)
        config = config.model_copy(update={"debug": True})
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(5)]
        filtered = runner._filter_records(records)

        assert len(filtered) == 1
        assert filtered[0].id == "rec-0"

    def test_record_ids_filter(self, tmp_path):
        """Filtering by specific record IDs."""
        config = _make_config(tmp_path)
        config = config.model_copy(update={"record_ids": ["rec-1", "rec-3"]})
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(5)]
        filtered = runner._filter_records(records)

        assert len(filtered) == 2
        assert {r.id for r in filtered} == {"rec-1", "rec-3"}

    def test_no_filter_returns_all(self, tmp_path):
        """No filters returns all records."""
        config = _make_config(tmp_path)
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(5)]
        filtered = runner._filter_records(records)

        assert len(filtered) == 5

    def test_missing_ids_still_returns_found(self, tmp_path):
        """Requesting IDs that don't exist should return only the ones found."""
        config = _make_config(tmp_path)
        config = config.model_copy(update={"record_ids": ["rec-0", "rec-99"]})
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(3)]
        filtered = runner._filter_records(records)

        assert len(filtered) == 1
        assert filtered[0].id == "rec-0"

    def test_exclude_record_ids_filter(self, tmp_path):
        """Excluding specific record IDs removes them from the full set."""
        config = _make_config(tmp_path)
        config = config.model_copy(update={"exclude_record_ids": ["rec-1", "rec-3"]})
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(5)]
        filtered = runner._filter_records(records)

        assert {r.id for r in filtered} == {"rec-0", "rec-2", "rec-4"}

    def test_exclude_applied_after_record_ids(self, tmp_path):
        """exclude_record_ids is applied on top of the record_ids include filter."""
        config = _make_config(tmp_path)
        config = config.model_copy(update={"record_ids": ["rec-1", "rec-2", "rec-3"], "exclude_record_ids": ["rec-2"]})
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(5)]
        filtered = runner._filter_records(records)

        assert {r.id for r in filtered} == {"rec-1", "rec-3"}

    def test_exclude_unknown_id_is_noop(self, tmp_path):
        """Excluding an ID not in the dataset leaves all records intact."""
        config = _make_config(tmp_path)
        config = config.model_copy(update={"exclude_record_ids": ["rec-99"]})
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(3)]
        filtered = runner._filter_records(records)

        assert len(filtered) == 3

    def test_debug_takes_precedence_over_exclude(self, tmp_path):
        """Debug mode short-circuits before exclusion is applied."""
        config = _make_config(tmp_path)
        config = config.model_copy(update={"debug": True, "exclude_record_ids": ["rec-0"]})
        runner = _make_runner(config)

        records = [_make_record(f"rec-{i}") for i in range(5)]
        filtered = runner._filter_records(records)

        assert len(filtered) == 1
        assert filtered[0].id == "rec-0"


class TestArchiveFailedAttempt:
    def test_moves_record_dir_to_archive(self, tmp_path):
        runner = _make_runner(_make_config(tmp_path))
        runner.output_dir = tmp_path

        record_dir = tmp_path / "records" / "rec-1"
        record_dir.mkdir(parents=True)
        (record_dir / "result.json").write_text('{"completed": false}')
        (record_dir / "audit_log.json").write_text("[]")

        runner._archive_failed_attempt("rec-1", 1)

        assert not record_dir.exists()
        archive = tmp_path / "records" / "rec-1_failed_attempt_1"
        assert archive.exists()
        assert (archive / "result.json").exists()
        assert (archive / "audit_log.json").exists()

    def test_noop_when_record_dir_missing(self, tmp_path):
        runner = _make_runner(_make_config(tmp_path))
        runner.output_dir = tmp_path
        (tmp_path / "records").mkdir(parents=True)
        runner._archive_failed_attempt("nonexistent", 1)

    def test_collision_increments_attempt_number(self, tmp_path):
        """If attempt_1 archive already exists, should use attempt_2."""
        runner = _make_runner(_make_config(tmp_path))
        runner.output_dir = tmp_path

        record_dir = tmp_path / "records" / "rec-1"
        record_dir.mkdir(parents=True)
        (record_dir / "marker.txt").write_text("run2")

        (tmp_path / "records" / "rec-1_failed_attempt_1").mkdir(parents=True)

        runner._archive_failed_attempt("rec-1", 1)

        assert not record_dir.exists()
        assert (tmp_path / "records" / "rec-1_failed_attempt_2" / "marker.txt").exists()


class TestSaveResultsCsv:
    def test_csv_format_and_content(self, tmp_path):
        runner = _make_runner(_make_config(tmp_path))
        runner.output_dir = tmp_path

        result = ConversationResult(
            record_id="rec-1",
            completed=True,
            started_at=datetime(2026, 1, 1, 10, 0),
            ended_at=datetime(2026, 1, 1, 10, 0, 10),
            duration_seconds=10.567,
            output_dir=str(tmp_path),
            num_turns=3,
            num_tool_calls=2,
            conversation_ended_reason="goodbye",
        )

        runner._save_results_csv(
            successful=[("rec-1", result)],
            failed_ids=["rec-2"],
        )

        csv = (tmp_path / "results.csv").read_text()
        lines = csv.strip().split("\n")

        assert lines[0] == "record_id,completed,duration_seconds,num_turns,num_tool_calls,ended_reason,error"

        fields = lines[1].split(",")
        assert fields[0] == "rec-1"
        assert fields[1] == "true"
        assert fields[2] == "10.57"
        assert fields[3] == "3"
        assert fields[4] == "2"
        assert fields[5] == "goodbye"

        assert lines[2].startswith("rec-2,false")

    def test_empty_csv_has_only_header(self, tmp_path):
        runner = _make_runner(_make_config(tmp_path))
        runner.output_dir = tmp_path

        runner._save_results_csv([], [])

        lines = (tmp_path / "results.csv").read_text().strip().split("\n")
        assert len(lines) == 1
        assert "record_id" in lines[0]


class TestMetricConfigs:
    def test_defaults_to_stt_wer_language_only(self, tmp_path):
        config = _make_config(tmp_path)
        runner = _make_runner(config)

        assert runner._metric_configs == {"stt_wer": {"language": "en"}}

    def test_merges_user_overrides_without_touching_stt_wer(self, tmp_path):
        config = _make_config(tmp_path).model_copy(
            update={
                "metric_configs": {
                    "faithfulness": {
                        "judge_model": "potato",
                        "judge_params": {"reasoning_effort": "herculean"},
                    }
                }
            }
        )
        runner = _make_runner(config)

        assert runner._metric_configs == {
            "stt_wer": {"language": "en"},
            "faithfulness": {
                "judge_model": "potato",
                "judge_params": {"reasoning_effort": "herculean"},
            },
        }

    def test_user_override_of_stt_wer_language_wins(self, tmp_path):
        config = _make_config(tmp_path).model_copy(update={"metric_configs": {"stt_wer": {"language": "fr"}}})
        runner = _make_runner(config)

        assert runner._metric_configs["stt_wer"] == {"language": "fr"}

    def test_does_not_mutate_stored_config(self, tmp_path):
        """The returned dict must not alias self.config.metric_configs's nested dicts."""
        config = _make_config(tmp_path).model_copy(update={"metric_configs": {"faithfulness": {}}})
        runner = _make_runner(config)

        runner._metric_configs["faithfulness"]["judge_model"] = "mutated"

        assert config.metric_configs["faithfulness"] == {}

    def test_reflects_config_changes_made_after_construction(self, tmp_path):
        """Mirrors run_benchmark.py applying a CLI override onto runner.config post-construction."""
        config = _make_config(tmp_path)
        runner = _make_runner(config)

        runner.config.metric_configs = {"faithfulness": {"judge_model": "potato"}}

        assert runner._metric_configs["faithfulness"] == {"judge_model": "potato"}


class TestFromExistingRun:
    @patch.dict(os.environ, _BASE_ENV, clear=True)
    def test_sets_output_dir_to_run_dir(self, tmp_path):
        config = _make_config(tmp_path)
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "config.json").write_text(config.model_dump_json(indent=2))

        with patch.object(BenchmarkRunner, "_load_agent_config", return_value=MagicMock()):
            runner = BenchmarkRunner.from_existing_run(run_dir)

        assert runner.output_dir == run_dir

    def test_ignores_env_vars_when_loading_saved_config(self, tmp_path):
        """from_existing_run loads the saved config without env var contamination.

        If the current environment has a different pipeline mode set (e.g. EVA_MODEL__LLM)
        but the saved run used S2S, the saved config should load without conflicts.
        """
        # Create a saved S2S config on disk (in a clean env to avoid conflicts)
        with patch.dict(os.environ, _SIMULATOR_KEYS_ENV, clear=True):
            s2s_config = RunConfig(
                model={"s2s": "gpt-realtime-mini", "s2s_params": {"api_key": "k", "model": "rt"}},
                model_list=_MODEL_LIST,
                run_id="s2s-run",
                output_dir=tmp_path / "output",
            )
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "config.json").write_text(s2s_config.model_dump_json(indent=2))

        # Set env vars for a *different* pipeline mode — these must be ignored
        conflicting_env = _BASE_ENV | {
            "EVA_MODEL__LLM": "gpt-5.2",
            "EVA_MODEL__STT": "deepgram",
            "EVA_MODEL__TTS": "cartesia",
            "EVA_MODEL__STT_PARAMS": json.dumps({"api_key": "k", "model": "nova-2"}),
            "EVA_MODEL__TTS_PARAMS": json.dumps({"api_key": "k", "model": "sonic"}),
        }
        with patch.dict(os.environ, conflicting_env, clear=True):
            with patch.object(BenchmarkRunner, "_load_agent_config", return_value=MagicMock()):
                runner = BenchmarkRunner.from_existing_run(run_dir)

        assert runner.config.model.s2s == "gpt-realtime-mini"
        assert runner.output_dir == run_dir

    def test_from_existing_run_then_apply_env_overrides_restores_secrets(self, tmp_path):
        """Full flow: save S2S config → from_existing_run → apply_env_overrides with a live config built from an env where cascade vars also leak in.

        The live config is the one that carries fresh secrets from the current
        environment.  If that environment has both S2S *and* cascade vars set
        (e.g. because .env contains both), max_rerun_attempts=0 must allow
        constructing the live config and apply_env_overrides must still restore
        the S2S secrets.
        """
        # Create a saved S2S config with a real secret
        with patch.dict(os.environ, _SIMULATOR_KEYS_ENV, clear=True):
            saved = RunConfig(
                model={"s2s": "gpt-realtime-mini", "s2s_params": {"api_key": "real_secret", "model": "rt"}},
                model_list=_MODEL_LIST,
                run_id="s2s-run",
                output_dir=tmp_path / "output",
            )
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "config.json").write_text(saved.model_dump_json(indent=2))

        # Load via from_existing_run (env doesn't matter — _StoredRunConfig ignores it)
        with patch.dict(os.environ, _BASE_ENV, clear=True):
            with patch.object(BenchmarkRunner, "_load_agent_config", return_value=MagicMock()):
                runner = BenchmarkRunner.from_existing_run(run_dir)

        assert runner.config.model.s2s_params["api_key"] == "***"

        # Build the live config from an env that has both S2S and cascade vars.
        # max_rerun_attempts=0 suppresses the conflict error.
        conflicting_env = _BASE_ENV | {
            "EVA_MODEL__S2S": "gpt-realtime-mini",
            "EVA_MODEL__S2S_PARAMS": json.dumps({"api_key": "fresh_secret", "model": "rt"}),
            "EVA_MODEL__LLM": "gpt-5.2",
            "EVA_MODEL__STT": "deepgram",
            "EVA_MODEL__TTS": "cartesia",
            "EVA_MODEL__STT_PARAMS": json.dumps({"api_key": "k", "model": "nova-2"}),
            "EVA_MODEL__TTS_PARAMS": json.dumps({"api_key": "k", "model": "sonic"}),
            "EVA_MODEL__AUDIO_LLM": "whatever",
        }
        with patch.dict(os.environ, conflicting_env, clear=True):
            live = RunConfig(max_rerun_attempts=0, _cli_parse_args=[])

        # apply_env_overrides restores secrets from the live config
        runner.config.apply_env_overrides(live, strict_llm=False)
        assert runner.config.model.s2s_params["api_key"] == "fresh_secret"

    def test_missing_config_json_raises_file_not_found(self, tmp_path):
        run_dir = tmp_path / "no_config"
        run_dir.mkdir()

        with pytest.raises(FileNotFoundError, match="config.json not found"):
            BenchmarkRunner.from_existing_run(run_dir)


class TestAggregateBackChannels:
    @staticmethod
    def _write_result(runner: BenchmarkRunner, record_id: str, back_channels: int) -> None:
        record_dir = runner.output_dir / "records" / record_id
        record_dir.mkdir(parents=True)
        entry = {"phrase": "Mhm.", "agent_turn": 2, "heard": "Your", "timestamp_ms": 0, "duration_ms": 400.0}
        (record_dir / "result.json").write_text(json.dumps({"back_channels": [entry] * back_channels}))

    def test_counts_back_channels_across_successful_records(self, tmp_path):
        runner = _make_runner(_make_config(tmp_path))
        self._write_result(runner, "a", 3)
        self._write_result(runner, "b", 0)
        self._write_result(runner, "c", 1)
        self._write_result(runner, "failed", 5)

        _, summary = runner._aggregate_caller_events({"a", "b", "c", "missing"})

        assert summary == {"total_back_channels": 4, "records_with_back_channels": 2}

    def test_none_without_back_channels(self, tmp_path):
        runner = _make_runner(_make_config(tmp_path))
        self._write_result(runner, "a", 0)

        assert runner._aggregate_caller_events({"a"}) == (None, None)


def _result(reason: str) -> ConversationResult:
    now = datetime(2026, 1, 1, 10, 0)
    return ConversationResult(
        record_id="rec-1",
        completed=False,
        started_at=now,
        ended_at=now,
        duration_seconds=1.0,
        output_dir="/out",
        num_turns=1,
        num_tool_calls=0,
        conversation_ended_reason=reason,
    )


@pytest.mark.parametrize(
    ("result", "invalid"),
    [
        (_result(RECORD_INVALID_REASON), True),
        (_result("error"), False),
        (_result("goodbye"), False),
        (RuntimeError(RECORD_INVALID_REASON), False),
    ],
)
def test_only_a_result_marked_unscoreable_skips_validation(result, invalid):
    assert is_record_invalid(result) is invalid


@pytest.mark.parametrize(("reason", "validated"), [(RECORD_INVALID_REASON, 0), ("goodbye", 2)])
@pytest.mark.asyncio
async def test_an_unscoreable_call_is_re_dialled_without_validation(tmp_path, reason, validated):
    config = _make_config(tmp_path)
    config.max_rerun_attempts, config.metrics = 2, []
    runner = _make_runner(config)
    record = _make_record("1.1.1")
    dial = AsyncMock(return_value=(_result(reason), None))
    failed = ValidationResult(passed=False, failed_metrics=["user_speech_fidelity"])
    validator = MagicMock(validate_one=AsyncMock(return_value=failed))
    with (
        patch("eva.orchestrator.runner.run_preflight", AsyncMock()),
        patch("eva.orchestrator.runner.ValidationRunner", return_value=validator),
        patch.object(runner.port_pool, "initialize", AsyncMock()),
        patch.object(runner, "_run_conversation", dial),
    ):
        await runner._run(
            pending_ids=["1.1.1"],
            all_output_ids=["1.1.1"],
            output_id_to_record={"1.1.1": record},
            started_at=datetime(2026, 1, 1),
        )
    assert dial.await_count == 2
    assert validator.validate_one.await_count == validated


@pytest.mark.asyncio
async def test_an_unscoreable_call_is_reported_as_not_finished(tmp_path):
    config = _make_config(tmp_path)
    config.max_rerun_attempts, config.metrics = 2, []
    runner = _make_runner(config)
    record = _make_record("1.1.1")
    (runner.output_dir / "records" / "1.1.1").mkdir(parents=True, exist_ok=True)
    dial = AsyncMock(return_value=(_result(RECORD_INVALID_REASON), None))
    validator = MagicMock(validate_one=AsyncMock())
    with (
        patch("eva.orchestrator.runner.run_preflight", AsyncMock()),
        patch("eva.orchestrator.runner.ValidationRunner", return_value=validator),
        patch("eva.orchestrator.runner.check_conversation_finished", return_value=True),
        patch.object(runner.port_pool, "initialize", AsyncMock()),
        patch.object(runner, "_run_conversation", dial),
    ):
        await runner._run(
            pending_ids=["1.1.1"],
            all_output_ids=["1.1.1"],
            output_id_to_record={"1.1.1": record},
            started_at=datetime(2026, 1, 1),
        )
    summary = json.loads((runner.output_dir / "evaluation_summary.json").read_text())
    assert summary["simulation"]["not_finished_count"] == 1
    assert summary["simulation"]["validation_failed_count"] == 0
    assert summary["final_failures"]["1.1.1"]["reason"] == RECORD_INVALID_REASON
