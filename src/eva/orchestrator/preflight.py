"""Pre-flight model checks — exercise each configured provider before a run starts.

A run can otherwise burn through every record and attempt before discovering that, say,
an LLM API key is expired or an STT endpoint is unreachable. ``run_preflight`` catches
those credential/connectivity failures up front by sending the cheapest possible real
request to each model the run will use.

Design notes:
- Probes reuse the same factories/clients the real run uses (``LiteLLMClient``,
  ``create_stt_service``/``create_tts_service``, ``create_audio_llm_client``), so a pass
  means the run's own construction path works.
- Probes are conservative: a component is reported as failed only on a definitive error
  (an exception or an ``ErrorFrame``). Ambiguity — no output, an unexpected-but-benign
  frame — is treated as a pass, so preflight never blocks an otherwise-valid run.
- S2S live probing is not yet supported (each framework needs its own connect path);
  S2S relies on the config-level credential validation in ``RunConfig``.
- Validation judges (``LLM_METRICS``) are probed with a text request through ``LLMClient``, the
  client the metrics use. A judge model missing from ``EVA_MODEL_LIST`` otherwise fails every
  record's validation on every attempt.
"""

import asyncio
from collections.abc import Awaitable, Coroutine
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from eva.assistant.pipeline.services import (
    create_audio_llm_client,
    create_stt_service,
    create_tts_service,
)
from eva.assistant.services.llm import LiteLLMClient
from eva.metrics.registry import get_global_registry
from eva.models.config import CascadeSimulatorConfig, PipelineType, RunConfig, get_model_alias_from_params
from eva.orchestrator.validation_runner import LLM_METRICS
from eva.user_simulator.cascade.interruptor import WARM_UP_AUDIO, DecisionsInterruptor
from eva.user_simulator.cascade.realtime_reply import session_config as realtime_session_config
from eva.user_simulator.cascade.stt import create_caller_stt
from eva.user_simulator.cascade.tts import CartesiaTTS
from eva.utils.llm_client import LLMClient
from eva.utils.logging import get_logger

logger = get_logger(__name__)

# 0.3s of 16 kHz mono 16-bit silence — enough to make a streaming STT service open its
# connection (and reveal an auth failure) without depending on actual speech content.
REALTIME_PROBE_TIMEOUT_SECONDS = 20.0
"""Connect and configure the barge-in Realtime session; a probe that never hears back must not hang preflight."""
_SILENCE_SAMPLE_RATE = 16000
_SILENCE_PCM = b"\x00\x00" * (_SILENCE_SAMPLE_RATE // 3)


class PreflightError(RuntimeError):
    """Raised when a preflight probe fails, to abort before any simulations run."""


@dataclass
class ProbeResult:
    """Outcome of probing a single model/provider."""

    # "LLM", "STT", "TTS", "AUDIO_LLM", "USER_SIM_LLM", "USER_SIM_STT", "USER_SIM_TTS", "VALIDATION_JUDGE"
    model_type: str
    model_alias: str
    ok: bool
    detail: str = ""


class _FrameCapture(FrameProcessor):
    """Pass-through processor that records every frame it sees."""

    def __init__(self, done: asyncio.Event, done_types: tuple[type[Frame], ...] = ()) -> None:
        super().__init__()
        self.frames: list[Frame] = []
        self._done_types = (ErrorFrame, *done_types) if done_types else ()
        self.done = done

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        if self._done_types and isinstance(frame, self._done_types):
            self.done.set()
        await self.push_frame(frame, direction)


async def _drive_pipecat_service(
    service: FrameProcessor, input_frames: list[Frame], done_types: tuple[type[Frame], ...] = ()
) -> tuple[bool, str]:
    """Run a pipecat STT/TTS service through a minimal pipeline and report success.

    The service is wrapped between two capture processors: errors travel upstream and
    output (audio/transcripts) travels downstream, so both are observed. The pipeline
    auto-sends a ``StartFrame`` (which is when streaming services connect and surface
    auth failures as an ``ErrorFrame``); the trailing ``EndFrame`` shuts it down cleanly.

    When ``done_types`` is given, no ``EndFrame`` is sent: the probe waits for one of those
    frames (or an ``ErrorFrame``) and then cancels. TTS needs this because it holds frames until
    a ``BotStoppedSpeakingFrame`` from an output transport, which this pipeline lacks, so an
    ``EndFrame`` would never drain — and the worker's ``CancelFrame`` queues behind it, so the
    pipeline could not even be cancelled.

    Returns ``(ok, detail)`` — ``ok=False`` only when an ``ErrorFrame`` is seen.
    """
    done = asyncio.Event()
    head, tail = _FrameCapture(done, done_types), _FrameCapture(done, done_types)
    task = PipelineWorker(Pipeline([head, service, tail]))
    runner = WorkerRunner(handle_sigint=False, force_gc=True)

    async def feed() -> None:
        await task.queue_frames(input_frames if done_types else [*input_frames, EndFrame()])
        if done_types:
            await done.wait()
            await task.cancel()

    try:
        await runner.add_workers(task)
        await asyncio.gather(runner.run(), feed())
    finally:
        if not task.has_finished():
            try:
                await task.cancel()
            except Exception:
                pass

    errors = [f for f in head.frames + tail.frames if isinstance(f, ErrorFrame)]
    if errors:
        return False, str(errors[0].error)
    return True, ""


async def _probe_llm(config: RunConfig) -> tuple[bool, str]:
    client = LiteLLMClient(model=config.model.llm)
    await client.complete([{"role": "user", "content": "ping"}], max_retries=0)
    return True, ""


async def _probe_audio_llm(config: RunConfig) -> tuple[bool, str]:
    client = create_audio_llm_client(
        config.model.audio_llm, config.model.audio_llm_params, language=config.language.value
    )
    # Send a real (silent) audio turn so the probe exercises the actual ALM path.
    message = client.build_audio_user_message(_SILENCE_PCM, source_sample_rate=_SILENCE_SAMPLE_RATE)
    await client.complete([message])
    return True, ""


async def _probe_stt(config: RunConfig) -> tuple[bool, str]:
    service = create_stt_service(config.model.stt, config.model.stt_params, language_code=config.language.value)
    if service is None:
        return True, ""
    audio = InputAudioRawFrame(audio=_SILENCE_PCM, sample_rate=_SILENCE_SAMPLE_RATE, num_channels=1)
    return await _drive_pipecat_service(service, [audio])


async def _probe_tts(config: RunConfig) -> tuple[bool, str]:
    service = create_tts_service(config.model.tts, config.model.tts_params, language_code=config.language.value)
    if service is None:
        return True, ""
    return await _drive_pipecat_service(service, [TTSSpeakFrame("ok")], done_types=(TTSAudioRawFrame, TTSStoppedFrame))


async def _probe_user_sim_llm(sim: CascadeSimulatorConfig) -> tuple[bool, str]:
    client = LiteLLMClient(model=sim.model)
    await client.complete([{"role": "user", "content": "ping"}], max_retries=0)
    return True, ""


async def _probe_user_sim_barge_in_llm(sim: CascadeSimulatorConfig) -> tuple[bool, str]:
    """Configure a Realtime session as barge-in replies do (text out, mu-law in) and wait for it to be accepted."""
    try:
        async with asyncio.timeout(REALTIME_PROBE_TIMEOUT_SECONDS):
            connection = await AsyncOpenAI().realtime.connect(model=sim.barge_in_model).enter()
            try:
                await connection.session.update(session=realtime_session_config("ping"))
                async for event in connection:
                    if event.type == "session.updated":
                        return True, ""
                    if event.type == "error":
                        return False, event.error.message
            finally:
                await connection.close()
    except TimeoutError:
        return False, f"Realtime session not configured within {REALTIME_PROBE_TIMEOUT_SECONDS:.0f}s"
    return False, "Realtime session closed before it was configured"


async def _probe_user_sim_decisions(sim: CascadeSimulatorConfig) -> tuple[bool, str]:
    interruptor = DecisionsInterruptor(sim.interruption_model)
    try:
        await interruptor.decide("Ping.", [], WARM_UP_AUDIO)
    finally:
        await interruptor.close()
    return True, ""


async def _probe_user_sim_stt(sim: CascadeSimulatorConfig, language: str) -> tuple[bool, str]:
    stt = create_caller_stt(sim.stt, sim.stt_model, language=language)
    try:
        await stt.start()
    finally:
        await stt.stop()
    return (False, stt.error) if stt.error else (True, "")


async def _probe_user_sim_tts(sim: CascadeSimulatorConfig, language: str) -> tuple[bool, str]:
    tts = CartesiaTTS(sim.tts_model, language=language)
    try:
        async for _ in tts.stream("Okay.", voice_id=sim.female_voice):
            pass
    finally:
        await tts.close()
    return True, ""


async def _probe_validation_judge(config: RunConfig, metric_name: str) -> tuple[bool, str]:
    """Probe the judge model that a validation metric will call.

    The model comes from a metric built with ``config.metric_configs``, so overrides apply. A text
    request suffices for audio judges: it shows the model resolves in the router and its credentials work.
    """
    metric = get_global_registry().create(metric_name, config.metric_configs.get(metric_name, {}))
    judge = getattr(metric, "llm_client", None)
    if judge is None:
        return True, ""
    try:
        await LLMClient(model=judge.model, max_retries=0).generate_text([{"role": "user", "content": "ping"}])
    except Exception as e:
        raise RuntimeError(f"judge model {judge.model!r}: {e}") from e
    return True, ""


async def _guard(
    model_type: str, model_alias: str, probe: Coroutine[Any, Any, tuple[bool, str]], timeout: float
) -> ProbeResult:
    """Run one probe under a timeout, converting any failure into a ``ProbeResult``."""
    try:
        ok, detail = await asyncio.wait_for(probe, timeout)
        return ProbeResult(model_type, model_alias, ok, detail)
    except TimeoutError:
        return ProbeResult(model_type, model_alias, False, f"timed out after {timeout:.0f}s")
    except Exception as e:
        msg = str(e).strip() or type(e).__name__
        return ProbeResult(model_type, model_alias, False, msg[:200])


async def _run_preflight(config: RunConfig) -> list[ProbeResult]:
    """Probe every model the run will use; return one ``ProbeResult`` per component.

    S2S assistants are skipped (no live probe yet) — only a log line is emitted. A cascade user
    simulator's LLM, STT, and TTS, and the judge model of each validation LLM metric, are probed
    regardless of the assistant's pipeline.
    """
    timeout = config.preflight_timeout_seconds
    model = config.model
    probes: list[tuple[str, str, Awaitable[tuple[bool, str]]]] = []

    match model.pipeline_type:
        case PipelineType.CASCADE:
            probes.append(("LLM", model.llm, _probe_llm(config)))
            probes.append(("STT", get_model_alias_from_params(model.stt_params), _probe_stt(config)))
            probes.append(("TTS", get_model_alias_from_params(model.tts_params), _probe_tts(config)))
        case PipelineType.AUDIO_LLM:
            probes.append(("AUDIO_LLM", get_model_alias_from_params(model.audio_llm_params), _probe_audio_llm(config)))
            probes.append(("TTS", get_model_alias_from_params(model.tts_params), _probe_tts(config)))
        case PipelineType.S2S:
            logger.info("Pre-flight: S2S live probe not yet supported")

    if isinstance(sim := config.user_simulator, CascadeSimulatorConfig):
        language = config.language.value
        probes.append(("USER_SIM_LLM", sim.model, _probe_user_sim_llm(sim)))
        if sim.interruptions:
            probes.append(("USER_SIM_BARGE_IN_LLM", sim.barge_in_model, _probe_user_sim_barge_in_llm(sim)))
        if sim.interruptions:
            probes.append(("USER_SIM_DECISIONS", sim.interruption_model, _probe_user_sim_decisions(sim)))
        probes.append(("USER_SIM_STT", sim.stt_model, _probe_user_sim_stt(sim, language)))
        probes.append(("USER_SIM_TTS", sim.tts_model, _probe_user_sim_tts(sim, language)))

    probes.extend(("VALIDATION_JUDGE", name, _probe_validation_judge(config, name)) for name in LLM_METRICS)

    if not probes:
        return []

    logger.info(f"Pre-flight: checking {len(probes)} model(s) before the run starts...")
    return await asyncio.gather(*(_guard(model_type, alias, probe, timeout) for model_type, alias, probe in probes))


async def run_preflight(config: RunConfig) -> None:
    """Probe models and raise ``PreflightError`` if any required component fails.

    No-op when ``config.preflight`` is set or there are no probes to run
    (e.g. S2S). Call this immediately before launching simulations.
    """
    if not config.preflight:
        return
    results = await _run_preflight(config)
    failed = [r for r in results if not r.ok]
    if failed:
        detail = "\n".join(f"{r.model_type} ({r.model_alias}): {r.detail}" for r in failed)
        raise PreflightError(f"preflight check failed:\n{detail}")
