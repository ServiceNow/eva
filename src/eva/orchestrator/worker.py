"""Conversation worker for running individual conversations."""

import asyncio
import difflib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from num2words import num2words

from eva.assistant.base_server import RECORD_INVALID_REASON, AbstractAssistantServer, RecordInvalidError
from eva.models.agents import AgentConfig
from eva.models.config import RunConfig
from eva.models.record import EvaluationRecord
from eva.models.results import BackChannel, BargeInRecord, ConversationResult, ErrorDetails, LatencyStats
from eva.user_simulator.factory import create_user_simulator
from eva.utils.culture import resolve_scenario_db, resolve_user_config, resolve_user_goal
from eva.utils.error_handler import create_error_details
from eva.utils.hash_utils import get_dict_hash
from eva.utils.logging import add_record_log_file, current_record_id, get_logger, remove_record_log_file
from eva.utils.stt_turn_latency import INK2_TURN_END_METRIC, compute_turn_commit_latencies

logger = get_logger(__name__)

USER_SIMULATOR_SHUTDOWN_GRACE_SECONDS = 20


def _get_server_class(framework: str, s2s_provider: str | None = None) -> type[AbstractAssistantServer]:
    """Return the server class for the given framework name.

    Uses lazy imports to avoid importing heavy dependencies (pipecat, openai, etc.)
    unless the framework is actually selected. Apriel uses a dedicated adapter
    only when explicitly selected by provider; OpenAI and other providers retain
    their original implementation.
    """
    if framework == "pipecat":
        from eva.assistant.pipecat_server import PipecatAssistantServer

        return PipecatAssistantServer
    elif framework == "openai_realtime":
        if (s2s_provider or "").lower() == "apriel-realtime":
            from eva.assistant.apriel_realtime_server import AprielRealtimeAssistantServer

            return AprielRealtimeAssistantServer

        from eva.assistant.openai_realtime_server import OpenAIRealtimeAssistantServer

        return OpenAIRealtimeAssistantServer
    elif framework == "gemini_live":
        from eva.assistant.gemini_live_server import GeminiLiveAssistantServer

        return GeminiLiveAssistantServer
    elif framework == "elevenlabs":
        from eva.assistant.elevenlabs_server import ElevenLabsAssistantServer

        return ElevenLabsAssistantServer
    elif framework == "grok_voice":
        from eva.assistant.grok_voice_server import GrokVoiceAssistantServer

        return GrokVoiceAssistantServer
    elif framework == "smallest_hydra":
        from eva.assistant.smallest_hydra_server import SmallestHydraAssistantServer

        return SmallestHydraAssistantServer
    elif framework == "cartesia":
        from eva.assistant.cartesia_server import CartesiaAssistantServer

        return CartesiaAssistantServer
    elif framework == "phonic":
        from eva.assistant.phonic_server import PhonicAssistantServer

        return PhonicAssistantServer
    elif framework == "krisp":
        from eva.assistant.krisp_server import KrispAssistantServer

        return KrispAssistantServer
    elif framework == "openai_live":
        from eva.assistant.openai_live_server import OpenAILiveAssistantServer

        return OpenAILiveAssistantServer
    elif framework == "muse_realtime_voice":
        from eva.assistant.muse_realtime_voice_server import MuseRealtimeVoiceAssistantServer

        return MuseRealtimeVoiceAssistantServer
    else:
        raise ValueError(
            f"Unknown framework: {framework!r}. "
            "Supported: pipecat, openai_realtime, gemini_live, elevenlabs, grok_voice, smallest_hydra, cartesia, phonic, "
            "krisp, openai_live, muse_realtime_voice"
        )


def _percentile(sorted_data: list[float], p: float) -> float:
    """Calculate the p-th percentile using the nearest-rank method.

    The nearest-rank percentile is the smallest value in the sorted dataset
    such that at least p% of the data falls at or below it.

    Args:
        sorted_data: Pre-sorted list of values (ascending).
        p: Percentile in (0, 100].

    Returns:
        The percentile value.
    """
    n = len(sorted_data)
    rank = math.ceil(p / 100.0 * n)
    return sorted_data[rank - 1]


def latency_stats(values: list[float | None]) -> LatencyStats | None:
    """Summarize millisecond values, skipping missing ones; None when there are none."""
    latencies = sorted(v for v in values if v is not None)
    if not latencies:
        return None
    n = len(latencies)
    return LatencyStats(
        mean_ms=sum(latencies) / n,
        p50_ms=_percentile(latencies, 50),
        p95_ms=_percentile(latencies, 95),
        p99_ms=_percentile(latencies, 99),
        total_calls=n,
    )


INTERRUPTED_MARKER = "[interrupted]"
_WORD = re.compile(r"[぀-ヿ一-鿿]|[^\W_]+(?:'[^\W_]+)*")
"""A kana or CJK ideograph on its own (those scripts have no spaces), else a run of letters and digits."""
_ORDINAL = re.compile(r"(\d+)(?:st|nd|rd|th)")
_CODE_PART = re.compile(r"\d+|[^\W\d_]")


def _spell_number(value: int, language: str, **kwargs: str) -> list[str]:
    """``value`` spelled out in ``language``, as words; the digits themselves where num2words lacks it."""
    try:
        return _WORD.findall(num2words(value, lang=language, **kwargs).casefold())
    except (NotImplementedError, OverflowError):
        return [str(value)]


def _words(text: str, language: str = "en") -> list[str]:
    """Casefolded words, with digits spelled out as TTS text has them ("25th" -> twenty fifth, "SK703" -> s k ...)."""
    words = []
    for token in _WORD.findall(text.casefold()):
        if language == "en" and (ordinal := _ORDINAL.fullmatch(token)):
            words += _spell_number(int(ordinal.group(1)), language, to="ordinal")
        elif any(char.isdigit() for char in token):
            for part in _CODE_PART.findall(token):
                words += _spell_number(int(part), language) if part.isdigit() else [part]
        else:
            words.append(token)
    return words


def _add_missed_words(
    barge_ins: list[BargeInRecord], audit_log_path: Path, language: str = "en"
) -> list[BargeInRecord]:
    """Fill each barge-in's spoken/missed from the agent line the audit log marks as interrupted.

    ``heard`` is the caller's STT and the audit log the agent's TTS text, so they differ in form
    ("SK703" vs "S K seven oh three"); the two are aligned and the words after heard's last match
    are missed. A last heard word that never matches (a number written differently) overcounts.
    Diagnostic only: an unreadable audit log leaves the barge-ins as they are.
    """
    if not barge_ins or not audit_log_path.exists():
        return barge_ins
    language = language.split("-")[0].lower()
    try:
        with open(audit_log_path) as f:
            transcript = json.load(f).get("transcript", [])
        return _align_missed_words(barge_ins, transcript, language)
    except Exception as exc:
        logger.warning(f"Could not compute barge-in missed words from {audit_log_path}: {exc}")
        return barge_ins


def _align_missed_words(
    barge_ins: list[BargeInRecord], transcript: list[dict[str, Any]], language: str
) -> list[BargeInRecord]:
    lines = [
        entry["value"].removesuffix(INTERRUPTED_MARKER).strip()
        for entry in transcript
        if entry.get("message_type") == "assistant"
        and isinstance(entry.get("value"), str)
        and entry["value"].endswith(INTERRUPTED_MARKER)
    ]
    filled, start = [], 0
    for barge_in in barge_ins:
        heard = _words(barge_in.heard, language)
        # In order: the interrupted line after the previous match that shares the most with heard.
        best = None
        for index in range(start, len(lines)):
            matcher = difflib.SequenceMatcher(None, heard, _words(lines[index], language), autojunk=False)
            size = sum(block.size for block in matcher.get_matching_blocks())
            if size and (best is None or size > best[1]):
                best = (index, size, matcher)
        if best is None:
            filled.append(barge_in)
            continue
        index, _, matcher = best
        start = index + 1
        spoken = _words(lines[index], language)
        last = max(block.b + block.size for block in matcher.get_matching_blocks() if block.size)
        missed = spoken[last:]
        filled.append(
            barge_in.model_copy(
                update={"spoken": lines[index], "missed": " ".join(missed), "missed_words": len(missed)}
            )
        )
    return filled


class ConversationWorker:
    """Runs a single conversation between assistant and user simulator.

    Each worker manages:
    - Starting the assistant server on an assigned port
    - Connecting the user simulator
    - Running the conversation until completion or timeout
    - Collecting outputs (audio, transcripts, logs)
    """

    def __init__(
        self,
        config: RunConfig,
        record: EvaluationRecord,
        agent: AgentConfig,
        agent_config_path: str,
        scenario_base_path: str,
        output_dir: Path,
        port: int,
        output_id: str,
    ):
        """Initialize the conversation worker.

        Args:
            config: Run configuration
            record: Evaluation record to run
            agent: Single agent configuration to use
            agent_config_path: Path to agent YAML configuration
            scenario_base_path: Base path for scenario files (will append record ID)
            output_dir: Output directory for this record
            port: WebSocket server port to use
            output_id: Output identifier (may include trial suffix like "1.2.1/trial_0")
        """
        self.config = config
        self.record = record
        self.agent = agent
        self.agent_config_path = agent_config_path
        self.scenario_db_path = f"{scenario_base_path}/{record.id}.json"
        self.output_dir = output_dir
        self.port = port
        self.output_id = output_id

        # Will be set during run
        self._assistant_server = None
        self._user_simulator = None
        self._conversation_stats: dict[str, Any] = {}
        self._barge_ins: list[BargeInRecord] = []
        self._back_channels: list[BackChannel] = []
        self._log_file_handler = None
        self.deferred_audio_task: asyncio.Task | None = None
        self._invalid_record: RecordInvalidError | None = None

    async def run(self) -> ConversationResult:
        """Execute one complete conversation.

        Returns:
            ConversationResult with details about the conversation
        """
        started_at = datetime.now()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Tag this asyncio task so per-record FileHandlers only capture
        # logs emitted by *this* worker (not other concurrent workers).
        # Use output_id (not record.id) to differentiate trials of the same record.
        current_record_id.set(self.output_id)

        # Add file handler to capture all logs for this record/trial
        log_file_path = self.output_dir / "logs.log"
        self._log_file_handler = add_record_log_file(self.output_id, str(log_file_path))

        logger.info(f"Starting conversation for record {self.record.id} on port {self.port}")

        conversation_ended_reason: str | None = None
        error: str | None = None
        error_details: ErrorDetails | None = None

        try:
            # 1. Start assistant server
            await self._start_assistant()
            logger.debug(f"Assistant server started on port {self.port}")

            # 2. Connect user simulator
            await self._start_user_simulator()
            logger.debug("User simulator connected")

            # 3. Run conversation until completion or timeout
            try:
                conversation_ended_reason = await asyncio.wait_for(
                    self._run_conversation(),
                    timeout=self._conversation_guard_timeout_seconds(),
                )
                logger.info(f"Conversation {self.record.id} ended: {conversation_ended_reason}")
            except TimeoutError:
                conversation_ended_reason = "time_limit_exceeded"
                logger.warning(f"Conversation {self.record.id} exceeded time limit")
            except asyncio.CancelledError:
                conversation_ended_reason = "cancelled"
                logger.info(f"Conversation {self.record.id} was cancelled")
            finally:
                # Collect stats regardless of how the conversation ended
                if self._assistant_server:
                    self._conversation_stats = self._assistant_server.get_conversation_stats()

        except asyncio.CancelledError:
            conversation_ended_reason = "cancelled"
            logger.info(f"Conversation {self.record.id} was cancelled during setup")

        except Exception as e:
            error = str(e)
            conversation_ended_reason = "error"
            logger.error(f"Conversation {self.record.id} error: {e}", exc_info=True)

            # Create structured error details using centralized error handler
            error_details = create_error_details(
                error=e,
                retry_count=0,
                retry_succeeded=False,
            )
        finally:
            await self._cleanup()
        if self._invalid_record is not None:
            conversation_ended_reason = RECORD_INVALID_REASON
            if error is None:
                error = str(self._invalid_record)
                error_details = create_error_details(error=self._invalid_record, retry_count=0, retry_succeeded=False)

        try:
            # If the conversation errored, return a failed result immediately.
            # DB hashes or latency stats cannot be computed if the run did not complete.
            if error is not None:
                now = datetime.now()
                return ConversationResult(
                    record_id=self.record.id,
                    completed=False,
                    error=error,
                    error_details=error_details,
                    started_at=started_at,
                    ended_at=now,
                    duration_seconds=(now - started_at).total_seconds(),
                    output_dir=str(self.output_dir),
                    conversation_ended_reason=(
                        RECORD_INVALID_REASON if conversation_ended_reason == RECORD_INVALID_REASON else "error"
                    ),
                )

            ended_at = datetime.now()

            # Compute scenario database hashes (REQUIRED for deterministic metrics)
            initial_db_path = self.output_dir / "initial_scenario_db.json"
            final_db_path = self.output_dir / "final_scenario_db.json"

            with open(initial_db_path) as f:
                initial_db = json.load(f)
            with open(final_db_path) as f:
                final_db = json.load(f)

            initial_scenario_db_hash = get_dict_hash(initial_db)
            final_scenario_db_hash = get_dict_hash(final_db)

            logger.info(
                f"Computed scenario DB hashes - Initial: {initial_scenario_db_hash[:8]}..., "
                f"Final: {final_scenario_db_hash[:8]}..."
            )

            # Calculate latency statistics
            llm_latency = self._calculate_llm_latency()
            stt_latency = self._calculate_stt_latency()
            tts_latency = self._calculate_tts_latency()
            model_response_latency = self._calculate_model_response_latency()
            self._barge_ins = _add_missed_words(
                self._barge_ins, self.output_dir / "audit_log.json", str(self.config.language.value)
            )

            result = ConversationResult(
                record_id=self.record.id,
                completed=error is None and conversation_ended_reason != "error",
                error=error,
                error_details=error_details,
                llm_latency=llm_latency,
                stt_latency=stt_latency,
                tts_latency=tts_latency,
                model_response_latency=model_response_latency,
                barge_ins=self._barge_ins,
                barge_in_gap=latency_stats([b.gap_ms for b in self._barge_ins]),
                back_channels=self._back_channels,
                started_at=started_at,
                ended_at=ended_at,
                duration_seconds=(ended_at - started_at).total_seconds(),
                output_dir=str(self.output_dir),
                audio_assistant_path=str(self.output_dir / "audio_assistant.wav"),
                audio_user_path=str(self.output_dir / "audio_user_clean.wav"),
                audio_mixed_path=str(self.output_dir / "audio_mixed.wav"),
                transcript_path=str(self.output_dir / "transcript.jsonl"),
                audit_log_path=str(self.output_dir / "audit_log.json"),
                conversation_log_path=str(self.output_dir / "logs.log"),
                pipecat_logs_path=self._resolve_framework_logs_path(),
                user_simulator_logs_path=str(self.output_dir / "user_simulator_events.jsonl"),
                num_turns=self._conversation_stats.get("num_turns", 0),
                num_tool_calls=self._conversation_stats.get("num_tool_calls", 0),
                tools_called=self._conversation_stats.get("tools_called", []),
                conversation_ended_reason=conversation_ended_reason,
                initial_scenario_db_hash=initial_scenario_db_hash,
                final_scenario_db_hash=final_scenario_db_hash,
            )

            # Write result.json here (inside Phase 1 / semaphore) so it lands on
            # disk alongside audit_log and scenario DBs.  Previously this was done
            # in the runner's Phase 2 *after* the semaphore release, where it was
            # vulnerable to task cancellation from process signals or gather crashes.
            result_path = self.output_dir / "result.json"
            result_path.write_text(result.model_dump_json(indent=2))

            return result

        except Exception as e:
            # Post-conversation processing failed (hash computation, latency stats, etc.)
            # Return a failed result so result.json still gets written by the runner,
            # rather than raising and leaving no result.json on disk.
            logger.error(
                f"Post-conversation processing failed for {self.record.id}: {e}",
                exc_info=True,
            )
            now = datetime.now()
            return ConversationResult(
                record_id=self.record.id,
                completed=False,
                error=f"Post-conversation processing failed: {e}",
                error_details=create_error_details(error=e, retry_count=0, retry_succeeded=False),
                started_at=started_at,
                ended_at=now,
                duration_seconds=(now - started_at).total_seconds(),
                output_dir=str(self.output_dir),
                conversation_ended_reason=conversation_ended_reason,
                num_turns=self._conversation_stats.get("num_turns", 0),
                num_tool_calls=self._conversation_stats.get("num_tool_calls", 0),
                tools_called=self._conversation_stats.get("tools_called", []),
            )

        finally:
            # Remove the log file handler LAST so post-conversation errors
            # are captured in the record's logs.log (not just the console).
            if self._log_file_handler:
                remove_record_log_file(self._log_file_handler)
                self._log_file_handler = None

    async def _start_assistant(self) -> None:
        """Start the assistant server using the configured framework."""
        server_cls = _get_server_class(self.config.framework, self.config.model.s2s)
        resolved_db_path = self._materialize_resolved_scenario_db()
        # The turn-end fallback applies to the Pipecat pipelines (cascade + audio-LLM), whose
        # turn detection can drop a user turn, and to Cartesia Managed Agents, whose agents must
        # be provisioned with a matching check-in time. Other S2S servers handle turn-taking
        # natively and don't accept this kwarg.
        server_kwargs: dict[str, Any] = {}
        if self.config.framework in ("pipecat", "cartesia", "phonic"):
            server_kwargs["turn_end_fallback_time"] = self.config.turn_end_fallback_time
        self._assistant_server = server_cls(
            current_date_time=self.record.current_date_time,
            pipeline_config=self.config.model,
            agent=self.agent,
            agent_config_path=self.agent_config_path,
            scenario_db_path=str(resolved_db_path),
            output_dir=self.output_dir,
            port=self.port,
            conversation_id=self.record.id,
            language=self.config.language,
            **server_kwargs,
        )

        await self._assistant_server.start()

    def _materialize_resolved_scenario_db(self) -> Path:
        """Load the placeholdered scenario DB.

        Resolve names for the configured
        language, and write it into ``output_dir`` for the assistant runtime.
        """
        with open(self.scenario_db_path) as f:
            db = json.load(f)
        resolved = resolve_scenario_db(
            db,
            self.record.culture_overrides,
            self.config.language,
            self.record.romanized_culture_overrides,
            aliases_dir=self.config.aliases_path,
        )
        out = self.output_dir / "scenario_db.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(resolved, f, ensure_ascii=False, indent=2)
        return out

    async def _start_user_simulator(self) -> None:
        """Start the user simulator."""
        language = self.config.language
        resolved_goal = resolve_user_goal(
            self.record.user_goal,
            self.record.culture_overrides,
            language,
            self.record.romanized_culture_overrides,
            self.record.starting_utterances,
            aliases_dir=self.config.aliases_path,
        )
        resolved_persona = resolve_user_config(
            self.record.user_config,
            self.record.culture_overrides,
            language,
            self.record.romanized_culture_overrides,
        )
        self._user_simulator = create_user_simulator(
            self.config.user_simulator,
            current_date_time=self.record.current_date_time,
            persona_config=resolved_persona,
            goal=resolved_goal,
            server_url=f"ws://localhost:{self.port}/ws",
            output_dir=self.output_dir,
            agent_id=self.agent.id,
            timeout=self._conversation_guard_timeout_seconds(),
            perturbation_config=self.config.perturbation,
            language=language,
        )

        # Let the simulator tell the assistant the moment the call ends, rather than leaving it
        # to infer that from transport disconnect — which lands after the simulator's STT grace
        # period and provider API polling, late enough for silence-triggered assistant behavior
        # (the turn-end fallback nudge) to fire into an already-closed conversation.
        if self._assistant_server is not None:
            self._user_simulator.on_conversation_ending = self._assistant_server.notify_conversation_ending

    def _conversation_guard_timeout_seconds(self) -> int:
        """Keep the worker guard outside the provider's timeout and cleanup window."""
        return self.config.conversation_time_limit_seconds + USER_SIMULATOR_SHUTDOWN_GRACE_SECONDS

    async def _run_conversation(self) -> str:
        """Run the conversation until completion.

        Returns:
            Reason the conversation ended
        """
        if self._user_simulator is None:
            raise RuntimeError("User simulator not initialized")

        ended_reason = await self._user_simulator.run_conversation()

        return ended_reason

    def _resolve_framework_logs_path(self) -> str:
        """Resolve the framework/pipecat logs path, preferring framework_logs.jsonl."""
        framework_path = self.output_dir / "framework_logs.jsonl"
        pipecat_path = self.output_dir / "pipecat_logs.jsonl"
        if framework_path.exists():
            return str(framework_path)
        return str(pipecat_path)

    async def _cleanup(self) -> None:
        """Clean up resources."""
        if self._assistant_server:
            try:
                self.deferred_audio_task = await self._assistant_server.stop()
            except RecordInvalidError as e:
                logger.error(f"Record outputs invalid, it will be re-dialled: {e}")
                self._invalid_record = e
            except Exception as e:
                logger.warning(f"Error stopping assistant server: {e}")
            self._assistant_server = None

        if self._user_simulator:
            # Kept whatever way the call ended, so a timed-out or cancelled call still reports its barge-ins.
            self._barge_ins = list(self._user_simulator.barge_ins)
            self._back_channels = list(self._user_simulator.back_channels)
            self._user_simulator = None

    def _calculate_stt_latency(self) -> LatencyStats | None:
        """Calculate STT latency statistics from pipecat_metrics.jsonl.

        Uses Pipecat-native TTFBMetricsData (time-to-first-byte) entries for
        STT services, which measure how long until the first transcript is
        returned after receiving audio.  Also accepts LatencyMetric entries
        with stage="stt" (written by MetricsLogWriter for non-Pipecat cascade
        frameworks).
        """
        metrics_path = self.output_dir / "pipecat_metrics.jsonl"
        if not metrics_path.exists():
            return None

        try:
            latencies = []
            ink2_turn_end_times_s: list[float] = []
            with open(metrics_path) as f:
                for line_num, line in enumerate(f, start=1):
                    try:
                        metric = json.loads(line)
                        metric_type = metric.get("type")
                        if metric_type == INK2_TURN_END_METRIC and isinstance(metric.get("timestamp"), (int, float)):
                            ink2_turn_end_times_s.append(metric["timestamp"] / 1000)
                            continue
                        is_stt_ttfb = metric_type == "TTFBMetricsData" and "STTService" in metric.get("processor", "")
                        is_stt_latency = metric_type == "LatencyMetric" and metric.get("stage") == "stt"
                        if not (is_stt_ttfb or is_stt_latency):
                            continue
                        value_sec = metric.get("value")
                        if not isinstance(value_sec, (int, float)) or not (0 < value_sec < 30):
                            continue
                        latencies.append(value_sec * 1000)
                    except Exception as line_err:
                        logger.warning(
                            f"STT latency: skipping malformed entry at line {line_num} "
                            f"({type(line_err).__name__}: {line_err}); "
                            f"value={metric.get('value')!r} (type={type(metric.get('value')).__name__}), "
                            f"metric_type={metric.get('type')!r}, raw={line.strip()[:500]}"
                        )
                        continue

            # ink-2 has no VAD, so pipecat reports no real STT TTFB. Reconstruct it from committed-turn
            # times and the simulator's real end of speech (includes any wait the simulator adds after
            # the user stops talking, since the assistant cannot respond before the turn commits).
            events_path = self.output_dir / "user_simulator_events.jsonl"
            if not latencies and ink2_turn_end_times_s:
                if not events_path.exists():
                    logger.warning(
                        f"STT latency: {len(ink2_turn_end_times_s)} ink-2 turn end(s) recorded but "
                        f"{events_path.name} is missing; cannot compute STT latency"
                    )
                else:
                    for value_sec in compute_turn_commit_latencies(ink2_turn_end_times_s, events_path):
                        if 0 < value_sec < 30:
                            latencies.append(value_sec * 1000)
                    if not latencies:
                        logger.warning(
                            f"STT latency: {len(ink2_turn_end_times_s)} ink-2 turn end(s) recorded but none "
                            f"could be paired with a user utterance in {events_path.name}"
                        )

            if not latencies:
                return None

            latencies.sort()
            n = len(latencies)
            return LatencyStats(
                mean_ms=sum(latencies) / n,
                p50_ms=_percentile(latencies, 50),
                p95_ms=_percentile(latencies, 95),
                p99_ms=_percentile(latencies, 99),
                total_calls=n,
            )

        except Exception:
            logger.exception("Failed to calculate STT latency")
            return None

    def _calculate_tts_latency(self) -> LatencyStats | None:
        """Calculate TTS latency statistics from pipecat_metrics.jsonl.

        Accepts both Pipecat-native TTFBMetricsData entries and LatencyMetric
        entries with stage="tts".
        """
        metrics_path = self.output_dir / "pipecat_metrics.jsonl"
        if not metrics_path.exists():
            return None

        try:
            latencies = []
            with open(metrics_path) as f:
                for line_num, line in enumerate(f, start=1):
                    try:
                        metric = json.loads(line)
                        metric_type = metric.get("type")
                        is_tts_ttfb = metric_type == "TTFBMetricsData" and "TTSService" in metric.get("processor", "")
                        is_tts_latency = metric_type == "LatencyMetric" and metric.get("stage") == "tts"
                        if not (is_tts_ttfb or is_tts_latency):
                            continue
                        value_sec = metric.get("value")
                        if not isinstance(value_sec, (int, float)) or not (0 < value_sec < 10):
                            continue
                        latencies.append(value_sec * 1000)
                    except Exception as line_err:
                        logger.warning(
                            f"TTS latency: skipping malformed entry at line {line_num} "
                            f"({type(line_err).__name__}: {line_err}); "
                            f"value={metric.get('value')!r} (type={type(metric.get('value')).__name__}), "
                            f"metric_type={metric.get('type')!r}, raw={line.strip()[:500]}"
                        )
                        continue

            if not latencies:
                return None

            latencies.sort()
            n = len(latencies)
            return LatencyStats(
                mean_ms=sum(latencies) / n,
                p50_ms=_percentile(latencies, 50),
                p95_ms=_percentile(latencies, 95),
                p99_ms=_percentile(latencies, 99),
                total_calls=n,
            )

        except Exception:
            logger.exception("Failed to calculate TTS latency")
            return None

    def _calculate_model_response_latency(self) -> LatencyStats | None:
        """Calculate model response latency for s2s/realtime frameworks.

        Reads LatencyMetric entries with stage="model_response" from
        pipecat_metrics.jsonl. These measure time from user speech end to
        first audio chunk from the model — the end-to-end latency users perceive
        for s2s models where STT and TTS are not separate stages.
        """
        metrics_path = self.output_dir / "pipecat_metrics.jsonl"
        if not metrics_path.exists():
            return None

        try:
            latencies = []
            with open(metrics_path) as f:
                for line in f:
                    metric = json.loads(line)
                    if metric.get("type") == "LatencyMetric" and metric.get("stage") == "model_response":
                        value_sec = metric.get("value")
                        if value_sec and 0 < value_sec < 30:
                            latencies.append(value_sec * 1000)

            if not latencies:
                return None

            latencies.sort()
            n = len(latencies)
            return LatencyStats(
                mean_ms=sum(latencies) / n,
                p50_ms=_percentile(latencies, 50),
                p95_ms=_percentile(latencies, 95),
                p99_ms=_percentile(latencies, 99),
                total_calls=n,
            )

        except Exception as e:
            logger.warning(f"Failed to calculate model response latency: {e}")
            return None

    def _calculate_llm_latency(self) -> LatencyStats | None:
        """Calculate LLM latency statistics from audit log.

        LLM latency = time from LLM call start to response completion

        Returns:
            LatencyStats if audit log exists with latency data, None otherwise
        """
        audit_log_path = self.output_dir / "audit_log.json"
        if not audit_log_path.exists():
            return None

        try:
            # Load audit log
            with open(audit_log_path) as f:
                audit_log = json.load(f)

            # Extract latency_ms from all LLM calls
            latencies = []
            for llm_call in audit_log.get("llm_prompts", []):
                latency_ms = llm_call.get("latency_ms")
                if latency_ms is not None and latency_ms > 0:
                    # Sanity check: 0-60 seconds (60000 ms)
                    if 0 < latency_ms < 60000:
                        latencies.append(latency_ms)

            if not latencies:
                return None

            # Calculate statistics
            latencies.sort()
            n = len(latencies)

            return LatencyStats(
                mean_ms=sum(latencies) / n,
                p50_ms=_percentile(latencies, 50),
                p95_ms=_percentile(latencies, 95),
                p99_ms=_percentile(latencies, 99),
                total_calls=n,
            )

        except Exception as e:
            logger.warning(f"Failed to calculate LLM latency: {e}")
            return None
