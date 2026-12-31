"""Assistant server - Pipecat-based WebSocket server for voice conversations.

This module provides the Pipecat pipeline server that the user simulator connects to.
It handles audio streaming via WebSocket with Twilio-style frame serialization.
"""

import asyncio
import json
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket
from pipecat.frames.frames import (
    CancelFrame,
    LLMRunFrame,
    TTSSpeakFrame,
)
from pipecat.observers.loggers.metrics_log_observer import MetricsLogObserver
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnMessageAddedMessage,
    UserTurnStoppedMessage,
)
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.cartesia.turns.stt import CartesiaTurnsSTTService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.runner import WorkerRunner

from eva.assistant.agentic.audit_log import convert_to_epoch_ms, current_timestamp_ms
from eva.assistant.audio_buffer import ContiguousAudioBufferProcessor
from eva.assistant.base_server import AbstractAssistantServer
from eva.assistant.pipeline.agent_processor import BenchmarkAgentProcessor, UserAudioCollector, UserObserver
from eva.assistant.pipeline.audio_llm_processor import (
    AudioLLMProcessor,
    AudioLLMUserAudioCollector,
    AudioTranscriptionProcessor,
    InputTranscriptionContextFilter,
)
from eva.assistant.pipeline.observers import BenchmarkLogObserver, MetricsFileObserver, WallClock
from eva.assistant.pipeline.realtime_llm import InstrumentedRealtimeLLMService
from eva.assistant.pipeline.services import (
    EvaRimeRealtimeLLMService,
    create_audio_llm_client,
    create_realtime_llm_service,
    create_stt_service,
    create_tts_service,
    update_stt_agent_context,
)
from eva.assistant.pipeline.turn_config import (
    create_turn_start_strategy,
    create_turn_stop_strategy,
    create_vad_analyzer,
)
from eva.assistant.services.llm import LiteLLMClient
from eva.models.agents import AgentConfig
from eva.models.config import ModelConfig, PipelineType
from eva.utils.logging import get_logger
from eva.utils.stt_turn_latency import INK2_TURN_END_METRIC

logger = get_logger(__name__)

# Audio/VAD constants
SAMPLE_RATE = 24000
VAD_STOP_SECS = 0.2  # How long silence must be detected before triggering stop (pipecat default: 0.2)
SMART_TURN_STOP_SECS = 3  # Default from SmartTurnParams
# Pre-speech audio buffer - captures audio BEFORE VAD fires to avoid cutting off speech start.
# Should be larger than pipecat's VAD start_secs (0.2s) to account for VAD latency.
# Default for audio-LLM; override with `pre_speech_buffer_secs` in EVA_MODEL__AUDIO_LLM_PARAMS.
VAD_PRE_SPEECH_BUFFER_SECS = 1.5


class PipecatAssistantServer(AbstractAssistantServer):
    """Pipecat-based WebSocket server for the assistant in voice conversations.

    This server:
    - Accepts WebSocket connections from the user simulator
    - Uses Pipecat pipeline with STT → Agent → TTS
    - Handles Twilio-style frame serialization (compatible with ElevenLabs client)
    - Records all audio and transcripts
    """

    def __init__(
        self,
        current_date_time: str,
        pipeline_config: ModelConfig,
        agent: AgentConfig,
        agent_config_path: str,
        scenario_db_path: str,
        output_dir: Path,
        port: int,
        conversation_id: str,
        language: str = "en",
        turn_end_fallback_time: int | None = None,
    ):
        """Initialize the assistant server.

        Args:
            current_date_time: Current date/time string from the evaluation record
            pipeline_config: Configuration for STT/TTS/LLM services
            agent: Single agent configuration to use
            agent_config_path: Path to agent YAML configuration
            scenario_db_path: Path to scenario database JSON
            output_dir: Directory for output files
            port: Port to listen on
            conversation_id: Unique ID for this conversation
            language: BCP 47 language tag for STT/TTS services (e.g. 'en', 'fr', 'es-MX')
            turn_end_fallback_time: Seconds of user-turn silence after the assistant stops
                speaking before nudging it to retry. ``None`` disables the fallback.
        """
        super().__init__(
            current_date_time=current_date_time,
            pipeline_config=pipeline_config,
            agent=agent,
            agent_config_path=agent_config_path,
            scenario_db_path=scenario_db_path,
            output_dir=output_dir,
            port=port,
            conversation_id=conversation_id,
            language=language,
        )

        self.agentic_system = None  # Will be set in _handle_session
        self.turn_end_fallback_time = turn_end_fallback_time

        # Set in _create_pipeline for the cascade / audio-LLM flavors; hosts the turn-end
        # fallback timer so notify_conversation_ending() can latch it off at session end.
        self._user_observer: UserObserver | None = None

        # Override audio sample rate for pipecat
        self._audio_sample_rate = SAMPLE_RATE

        # Server state
        self._app = None
        self._server = None
        self._server_task = None
        self._runner: WorkerRunner | None = None
        self._task: PipelineWorker | None = None
        self._running = False
        self.num_seconds = 0
        self._metrics_observer: MetricsFileObserver | None = None
        self.non_instrumented_realtime_llm = False

    async def start(self) -> None:
        """Start the FastAPI WebSocket server."""
        if self._running:
            logger.warning("Server already running")
            return

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create FastAPI app
        self._app = FastAPI()

        @self._app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            await self._handle_session(websocket)

        # Also support root path for compatibility
        @self._app.websocket("/")
        async def websocket_root(websocket: WebSocket):
            await websocket.accept()
            await self._handle_session(websocket)

        # Start uvicorn server
        config = uvicorn.Config(
            self._app,
            host="0.0.0.0",
            port=self.port,
            log_level="warning",
            lifespan="off",
        )
        self._server = uvicorn.Server(config)

        # Run server in background task
        self._running = True
        self._server_task = asyncio.create_task(self._server.serve())

        # Wait for server to be ready
        while not self._server.started:
            await asyncio.sleep(0.01)

        logger.info(f"Assistant server started on ws://localhost:{self.port}")

    def notify_conversation_ending(self, reason: str | None = None) -> None:
        """Latch the turn-end fallback off as soon as the simulator knows the call ended.

        See ``AbstractAssistantServer.notify_conversation_ending``. The pipeline's own
        End/Cancel handling also latches the fallback, but that only arrives on transport
        disconnect — after the simulator's STT grace period and end_call API polling, by which
        point a 10s nudge timer armed on the assistant's last utterance has already fired.
        """
        if self._user_observer is not None:
            self._user_observer.shutdown_fallback()
            logger.debug(f"Turn-end fallback disarmed: conversation ending (reason: {reason})")

    async def _shutdown(self) -> None:
        """Stop the Pipecat pipeline and uvicorn server."""
        if not self._running:
            return

        self._running = False

        # Cancel pipeline task first so no more audio arrives before base stop()
        # extracts the buffers.
        if self._task:
            await self._task.cancel()
            self._task = None

        # Stop the uvicorn server gracefully.
        if self._server:
            self._server.should_exit = True
            if self._server_task:
                try:
                    await asyncio.wait_for(self._server_task, timeout=5.0)
                except TimeoutError:
                    self._server_task.cancel()
                    try:
                        await self._server_task
                    except asyncio.CancelledError:
                        pass  # Expected
                except (asyncio.CancelledError, KeyboardInterrupt):
                    pass  # Expected during shutdown
            self._server = None
            self._server_task = None

        logger.info(f"Assistant server stopped on port {self.port}")

    async def _handle_session(self, websocket) -> None:
        """Handle a WebSocket session with the Pipecat pipeline."""
        logger.info("Client connected to assistant server")

        try:
            # Create transport with Twilio serializer
            transport = self._create_transport(websocket)
            # Create services
            realtime_llm = None
            audio_llm_processor = None
            audio_llm_audio_collector = None
            alm_client = None
            # Rime Prism detects turns server-side, so it keeps the turn strategies it recommends.
            use_service_turn_strategies = False
            if self.pipeline_config.pipeline_type == PipelineType.S2S:
                realtime_llm = create_realtime_llm_service(
                    self.pipeline_config.s2s,
                    self.pipeline_config.s2s_params,
                    self.agent,
                    audit_log=self.audit_log,
                    current_date_time=self.current_date_time,
                )
                if not isinstance(realtime_llm, InstrumentedRealtimeLLMService):
                    self.non_instrumented_realtime_llm = True
                use_service_turn_strategies = isinstance(realtime_llm, EvaRimeRealtimeLLMService)

                async def _realtime_tool_handler(params) -> None:
                    """Wraps tool execution to record calls/responses in the audit log."""
                    tool_name = params.function_name
                    raw_args = params.arguments
                    if isinstance(raw_args, str):
                        try:
                            arguments = json.loads(raw_args)
                        except (json.JSONDecodeError, ValueError):
                            arguments = {}
                    elif isinstance(raw_args, dict):
                        arguments = raw_args
                    else:
                        arguments = {}

                    result = await self.execute_tool(tool_name, arguments)
                    await params.result_callback(result)

                realtime_llm.register_function(function_name=None, handler=_realtime_tool_handler)
                stt = None
                tts = None
            elif self.pipeline_config.pipeline_type == PipelineType.AUDIO_LLM:
                # Audio-LLM mode: model handles STT+LLM, TTS still needed
                stt = None
                tts = create_tts_service(
                    self.pipeline_config.tts,
                    self.pipeline_config.tts_params,
                    language_code=self.language,
                )

                alm_client = create_audio_llm_client(
                    self.pipeline_config.audio_llm,
                    self.pipeline_config.audio_llm_params,
                    language=self.language,
                )
                # Note: audio_llm_audio_collector and audio_llm_processor are created
                # after context/user_aggregator below (they need those references)
            else:
                stt = create_stt_service(
                    self.pipeline_config.stt,
                    self.pipeline_config.stt_params,
                    language_code=self.language,
                )
                tts = create_tts_service(
                    self.pipeline_config.tts,
                    self.pipeline_config.tts_params,
                    language_code=self.language,
                )
                # Create LLM client for agentic system (separate from Pipecat LLM service)
                llm_client = LiteLLMClient(
                    model=self.pipeline_config.llm,
                    parallel_tool_calls=self.pipeline_config.parallel_tool_calls,
                )

                # Cartesia ink-2 turn events are logged as diagnostics only.
                if isinstance(stt, CartesiaTurnsSTTService):
                    self._register_ink2_diagnostics(stt)

            # Create context aggregator with user turn strategies
            messages = []
            if realtime_llm:
                messages = [{"role": "user", "content": f"Say '{self.initial_message}'"}]
            context = LLMContext(messages=messages)
            vad_stop_secs = VAD_STOP_SECS
            smart_turn_stop_secs = SMART_TURN_STOP_SECS
            if alm_client:
                vad_stop_secs = self.pipeline_config.audio_llm_params.get(
                    "vad_stop_secs", 0.4
                )  # Longer silence default because we don't have an stt transcript
                smart_turn_stop_secs = self.pipeline_config.audio_llm_params.get(
                    "smart_turn_stop_secs", 0.8
                )  # Shorter silence so we don't have to wait 3s if smart turn marks audio as incomplete

            turn_start_cfg = self.pipeline_config.turn_start_strategy
            turn_start_params = self.pipeline_config.turn_start_strategy_params
            turn_stop_cfg = self.pipeline_config.turn_stop_strategy
            turn_stop_params = self.pipeline_config.turn_stop_strategy_params
            vad_cfg = self.pipeline_config.vad
            vad_cfg_params = self.pipeline_config.vad_params

            # Create turn start strategy using factory function
            turn_start_strategy = create_turn_start_strategy(turn_start_cfg, turn_start_params)
            logger.info(f"Using turn start strategy: {turn_start_cfg}")

            # Create turn stop strategy using factory function
            # A self-endpointing STT (ink-2) can commit a phantom turn with no words; close it at once
            # instead of after pipecat's 5s user_turn_stop_timeout, so a cancelled query is re-run sooner.
            self_endpointing = (self.pipeline_config.stt or "").lower() in self.pipeline_config._SELF_ENDPOINTING_STT
            turn_stop_strategy = create_turn_stop_strategy(
                turn_stop_cfg,
                turn_stop_params,
                smart_turn_stop_secs,
                close_empty_turns=self_endpointing,
                # Audio-LLM runs have no STT transcript, so don't wait for one to end the turn.
                wait_for_transcript=not alm_client,
            )
            logger.info(f"Using turn stop strategy: {turn_stop_cfg}")

            user_turn_strategies = UserTurnStrategies(
                start=[turn_start_strategy],
                stop=[turn_stop_strategy],
            )

            # Create VAD analyzer using factory function
            # Merge user params with pipeline-specific stop_secs
            vad_params_dict = {"stop_secs": vad_stop_secs}
            if vad_cfg_params:
                vad_params_dict.update(vad_cfg_params)
            vad_analyzer = create_vad_analyzer(vad_cfg, vad_params_dict)
            logger.info(f"Using VAD analyzer: {vad_cfg}")
            user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
                context,
                user_params=LLMUserAggregatorParams(
                    vad_analyzer=vad_analyzer,
                    # None adopts the service's recommended external strategies, driven by its turn events.
                    user_turn_strategies=None if use_service_turn_strategies else user_turn_strategies,
                ),
            )

            # Create Audio-LLM components now that context/user_aggregator are available
            audio_llm_audio_collector = None
            audio_llm_processor = None
            if self.pipeline_config.pipeline_type == PipelineType.AUDIO_LLM:
                assert alm_client is not None  # Set in AUDIO_LLM branch above
                pre_speech_secs = self.pipeline_config.audio_llm_params.get(
                    "pre_speech_buffer_secs", VAD_PRE_SPEECH_BUFFER_SECS
                )
                audio_llm_audio_collector = AudioLLMUserAudioCollector(
                    context, user_aggregator, pre_speech_secs=pre_speech_secs
                )
                audio_llm_processor = AudioLLMProcessor(
                    current_date_time=self.current_date_time,
                    agent=self.agent,
                    tool_handler=self.tool_handler,
                    audit_log=self.audit_log,
                    alm_client=alm_client,
                    audio_collector=audio_llm_audio_collector,
                    output_dir=self.output_dir,
                    pre_tool_speech=self.pipeline_config.pre_tool_speech,
                    llm_streaming=self.pipeline_config.llm_streaming,
                    full_audio_context=self.pipeline_config.audio_llm_params.get("full_audio_context", False),
                    assistant_gender=self.pipeline_config.assistant_gender,
                )
                audio_llm_processor.on_assistant_response = lambda msg: self._save_transcript_message_from_turn(
                    role="assistant", content=msg, timestamp=self._current_iso_timestamp()
                )
                self.agentic_system = audio_llm_processor.agentic_system

            # Create transcription components for parallel pipeline (used in Audio-LLM mode)
            input_transcription_context_filter = None
            input_transcription_processor = None
            if audio_llm_audio_collector is not None:
                input_transcription_context_filter = InputTranscriptionContextFilter()
                input_transcription_processor = AudioTranscriptionProcessor(
                    audio_collector=audio_llm_audio_collector,
                    alm_client=alm_client,
                )

                # Set callback to save user transcription to transcript.jsonl and update audit log
                async def on_user_transcription(text: str, timestamp: str, turn_id: int | None) -> None:
                    await self._save_transcript_message_from_turn(role="user", content=text, timestamp=timestamp)
                    # Update the audit log placeholder with real transcription
                    if turn_id is not None:
                        self.audit_log.update_user_input_by_turn_id(turn_id, text)
                    else:
                        # Fallback to last-entry update if no turn_id
                        self.audit_log.update_last_user_input(text)

                input_transcription_processor.on_transcription = on_user_transcription

            # Create audio collector (used when STT is disabled)
            audio_collector = UserAudioCollector(context, user_aggregator)

            # Create processors
            # Configure audio buffer with 1-second buffer size for event triggering
            # ContiguousAudioBufferProcessor disables pipecat 1.x's wall-clock
            # silence fabrication, which under concurrency injects choppy silence
            # into the recorded user track (see eva/assistant/audio_buffer.py).
            audiobuffer = ContiguousAudioBufferProcessor(
                sample_rate=SAMPLE_RATE,
                num_channels=1,  # Mono (mixed user + bot audio)
                buffer_size=SAMPLE_RATE * 2,  # 1 second of 16-bit audio (2 bytes per sample)
            )
            # Create agent processor (pipeline mode only — realtime handles LLM internally)
            agent_processor = None
            if self.pipeline_config.pipeline_type == PipelineType.CASCADE:
                agent_processor = BenchmarkAgentProcessor(
                    current_date_time=self.current_date_time,
                    agent=self.agent,
                    tool_handler=self.tool_handler,
                    audit_log=self.audit_log,
                    llm_client=llm_client,
                    output_dir=self.output_dir,
                    pre_tool_speech=self.pipeline_config.pre_tool_speech,
                    llm_streaming=self.pipeline_config.llm_streaming,
                    assistant_gender=self.pipeline_config.assistant_gender,
                )

                async def on_assistant_response(msg: str) -> None:
                    await self._save_transcript_message_from_turn(
                        role="assistant", content=msg, timestamp=self._current_iso_timestamp()
                    )
                    # Carry the agent's reply into STT as conversation context so it improves
                    # transcription of the user's next turn (AssemblyAI Universal-3 Pro; no-op otherwise).
                    await update_stt_agent_context(stt, msg)

                agent_processor.on_assistant_response = on_assistant_response
                self.agentic_system = agent_processor.agentic_system

            # Create pipeline
            pipeline = self._create_pipeline(
                transport=transport,
                stt=stt,
                tts=tts,
                realtime_llm=realtime_llm,
                user_aggregator=user_aggregator,
                assistant_aggregator=assistant_aggregator,
                audiobuffer=audiobuffer,
                agent_processor=agent_processor,
                audio_collector=audio_collector,
                audio_llm_processor=audio_llm_processor,
                audio_llm_audio_collector=audio_llm_audio_collector,
                input_transcription_context_filter=input_transcription_context_filter,
                input_transcription_processor=input_transcription_processor,
                turn_stop_strategy=turn_stop_strategy,
            )

            metrics_log_path = self.output_dir / "pipecat_metrics.jsonl"

            # Create wall clock for consistent timestamps across log sources
            wall_clock = WallClock()

            self._metrics_observer = MetricsFileObserver(metrics_log_path, clock=wall_clock)

            observers = [
                BenchmarkLogObserver(str(self.output_dir), self.conversation_id, clock=wall_clock),
                MetricsLogObserver(),  # Log all metrics to console
                self._metrics_observer,  # Write metrics to JSONL file
            ]

            self._task = PipelineWorker(
                pipeline,
                params=PipelineParams(
                    enable_metrics=True,  # Enable TTFB and ProcessingMetricsData
                    enable_usage_metrics=True,  # Enable LLM/TTS usage metrics
                ),
                clock=wall_clock,
                enable_turn_tracking=True,
                observers=observers,
            )

            # Setup event handlers
            self._setup_event_handlers(
                transport=transport,
                audiobuffer=audiobuffer,
                task=self._task,
                user_aggregator=user_aggregator,
                assistant_aggregator=assistant_aggregator,
                agent_processor=agent_processor,
                audio_llm_processor=audio_llm_processor,
                input_transcription_processor=input_transcription_processor,
            )

            # Run the pipeline
            self._runner = WorkerRunner(handle_sigint=False, force_gc=True)
            await self._runner.add_workers(self._task)
            await self._runner.run()

        except Exception as e:
            logger.error(f"Session error: {e}", exc_info=True)
        finally:
            # Save agent performance stats before cleanup
            if self.agentic_system:
                try:
                    logger.info("Saving agent performance stats from finally block...")
                    self.agentic_system.save_agent_perf_stats()
                except Exception as e:
                    logger.error(f"Error saving agent perf stats in finally: {e}", exc_info=True)

            # Close the metrics file observer explicitly to flush and release the file handle
            if self._metrics_observer:
                self._metrics_observer.close()
                self._metrics_observer = None

            logger.info("Client disconnected from assistant server")

    def _register_ink2_diagnostics(self, stt: CartesiaTurnsSTTService) -> None:
        """Log Cartesia ink-2 eager-end / resume events and the eager->final latency delta.

        Diagnostics only: ink-2's committed turn boundaries already drive aggregation through the
        external turn strategies. The eager->final delta quantifies how much earlier the LLM could
        have started if speculative execution were enabled (a possible future enhancement).
        """
        # monotonic seconds at the last eager-end prediction (None if none pending)
        eager: dict[str, float | None] = {"ts": None}

        # ink-2 runs have no VAD, so pipecat reports no STT TTFB. Each committed turn is therefore
        # recorded in pipecat_metrics.jsonl as an Ink2TurnEnd entry (wall-clock epoch ms); the worker
        # pairs these with the simulator's audio_end to compute stt_latency
        # (eva.utils.stt_turn_latency). epoch_ms is also logged for reading logs.log directly.
        @stt.event_handler("on_turn_eager_end")
        async def _on_eager_end(_service, transcript: str) -> None:
            eager["ts"] = time.monotonic()
            logger.info(f"[ink-2] eager end-of-turn predicted (epoch_ms={current_timestamp_ms()}): {transcript!r}")

        @stt.event_handler("on_turn_resume")
        async def _on_resume(_service) -> None:
            eager["ts"] = None
            logger.info("[ink-2] turn resumed after eager end (user kept talking)")

        @stt.event_handler("on_turn_end")
        async def _on_turn_end(_service, transcript: str) -> None:
            ts = eager["ts"]
            epoch_ms = current_timestamp_ms()
            # Empty transcripts (silence-only turns) produce no user message, so they don't commit a turn.
            if transcript and self._metrics_observer:
                self._metrics_observer.write_jsonl(
                    {"timestamp": int(epoch_ms), "type": INK2_TURN_END_METRIC, "processor": type(stt).__name__}
                )
            if ts is not None:
                delta_ms = int((time.monotonic() - ts) * 1000)
                logger.info(
                    f"[ink-2] committed end-of-turn (epoch_ms={epoch_ms}, eager->final +{delta_ms}ms): {transcript!r}"
                )
            else:
                logger.info(f"[ink-2] committed end-of-turn (epoch_ms={epoch_ms}, no eager prediction): {transcript!r}")
            eager["ts"] = None

    def _create_transport(self, websocket) -> FastAPIWebsocketTransport:
        """Create the WebSocket transport with Twilio frame serialization."""
        return FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                serializer=TwilioFrameSerializer(
                    self.conversation_id,
                    params=TwilioFrameSerializer.InputParams(
                        auto_hang_up=False,
                        # The stream resampler clears its internal history after
                        # this many seconds of inactivity. The user-simulator
                        # bridge paces 20ms chunks with irregular gaps
                        # (inter-utterance pauses, end-of-utterance silence
                        # padding), so the 0.2s default fires mid-conversation
                        # and the caller's speech is transcribed as
                        # plausible-but-wrong words. pipecat recommends None for
                        # telephony sources with irregular gaps.
                        resampler_clear_after_secs=None,
                    ),
                ),
            ),
        )

    def _create_pipeline(
        self,
        transport,
        stt,
        tts,
        realtime_llm,
        user_aggregator,
        assistant_aggregator,
        audiobuffer,
        agent_processor,
        audio_collector,
        audio_llm_processor=None,
        audio_llm_audio_collector=None,
        input_transcription_context_filter=None,
        input_transcription_processor=None,
        turn_stop_strategy=None,
    ) -> Pipeline:
        """Create the Pipecat pipeline.

        Based on create_pipeline_tts() from chatbot.py.
        """
        pipeline_components = [transport.input()]

        if realtime_llm:
            stt = None
            tts = None

        # Add STT if configured, otherwise use audio collector for direct audio input
        if stt:
            pipeline_components.append(stt)
            # CRITICAL ORDER: Processors that need to SEE frames must come BEFORE user_aggregator
            # because user_aggregator CONSUMES frames (doesn't pass through)
            # UserObserver also hosts the turn-end fallback timer (arms/cancels on the bot/user
            # speaking frames it sees here on the spine) and drives agent_processor's nudge.
            self._user_observer = UserObserver(
                turn_end_fallback_time=self.turn_end_fallback_time,
                fallback_processor=agent_processor,
                # Cascade: fallback rides the standard turn flow via a native turn-stop.
                turn_stop_strategy=turn_stop_strategy,
            )
            pipeline_components.append(self._user_observer)
            pipeline_components.append(user_aggregator)  # Aggregates & fires turn events
            # Add agent processor (receives turn events via event handler)
            pipeline_components.append(agent_processor)
        elif audio_llm_processor:
            # Audio-LLM pipeline: collector buffers audio, processor handles turns
            pipeline_components.append(audio_llm_audio_collector)  # Buffers audio frames
            self._user_observer = UserObserver(
                turn_end_fallback_time=self.turn_end_fallback_time,
                fallback_processor=audio_llm_processor,
            )
            pipeline_components.append(self._user_observer)
            pipeline_components.append(user_aggregator)  # Aggregates & fires turn events
            pipeline_components.append(
                ParallelPipeline(
                    [  # transcribe - OpenAI transcription branch
                        input_transcription_context_filter,
                        input_transcription_processor,
                    ],
                    [  # conversation inference - Audio-LLM branch
                        audio_llm_processor,
                    ],
                )
            )
        else:
            pipeline_components.append(audio_collector)
            pipeline_components.append(UserObserver())  # For metrics
            pipeline_components.append(user_aggregator)  # Aggregates & fires turn events
            pipeline_components.append(realtime_llm)

        # Add TTS if configured
        if tts:
            pipeline_components.append(tts)

        # Add output components (matches original chatbot.py order)
        pipeline_components.extend(
            [
                transport.output(),
                audiobuffer,
                assistant_aggregator,
            ]
        )

        logger.debug(f"Pipeline: {pipeline_components}")
        return Pipeline(pipeline_components)

    def _setup_event_handlers(
        self,
        transport,
        audiobuffer,
        task,
        user_aggregator,
        assistant_aggregator,
        agent_processor,
        audio_llm_processor=None,
        input_transcription_processor=None,
    ) -> None:
        """Setup event handlers for the pipeline."""

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("Pipeline client connected")
            await audiobuffer.start_recording()

            # Send initial greeting
            if self.pipeline_config.pipeline_type == PipelineType.S2S:
                await task.queue_frames([LLMRunFrame()])
            else:
                # The greeting is scripted TTS, not model output, so no downstream handler
                # records it. Log it to the transcript (not the LLM context) explicitly.
                self.audit_log.append_transcript_only_assistant(self.initial_message)
                await self._save_transcript_message_from_turn(
                    role="assistant", content=self.initial_message, timestamp=self._current_iso_timestamp()
                )
                await task.queue_frames([TTSSpeakFrame(self.initial_message)])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("Pipeline client disconnected")
            await audiobuffer.stop_recording()
            # Non-instrumented realtime services log user text once it reaches the context. Keep
            # the pending text so pipecat writes it on CancelFrame instead of dropping the last turn.
            if not self.non_instrumented_realtime_llm:
                await user_aggregator.reset()
            await assistant_aggregator.reset()
            await task.queue_frames([CancelFrame()])

        @audiobuffer.event_handler("on_audio_data")
        async def on_audio_data(buffer, audio, sample_rate, num_channels):
            # Accumulate audio chunks
            self._audio_buffer.extend(audio)
            self._audio_sample_rate = sample_rate
            if len(audio) > 0:
                self.num_seconds += 1
                # helps to measure that the audio timing matches up to pipecat during the run.
                # when the logs say that silence is being sent, the audio duration should also increase by 1 second.
                logger.debug(f"Audio duration: {self.num_seconds} seconds")

        @audiobuffer.event_handler("on_track_audio_data")
        async def on_track_audio_data(buffer, user_audio, bot_audio, sample_rate, num_channels):
            # Accumulate audio chunks
            self.user_audio_buffer.extend(user_audio)
            self.assistant_audio_buffer.extend(bot_audio)

        # Turn tracking
        if task.turn_tracking_observer:
            turn_observer = task.turn_tracking_observer

            @turn_observer.event_handler("on_turn_started")
            async def on_turn_started(observer, turn_number):
                logger.debug(f"Turn {turn_number} started")

            @turn_observer.event_handler("on_turn_ended")
            async def on_turn_ended(observer, turn_number, duration, was_interrupted):
                status = "interrupted" if was_interrupted else "completed"
                logger.debug(f"Turn {turn_number} {status} in {duration:.2f}s")

        # User turn events (for processing complete user transcripts)
        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message: UserTurnStoppedMessage):
            """Process complete user turn from Pipecat's turn management.

            This fires when the user stops speaking and provides the complete
            transcript, preventing multiple LLM calls per user turn.
            """
            logger.info(f"User turn stopped - complete transcript: '{message.content}'")
            logger.debug(f"Turn timestamp: {message.timestamp}, user_id: {message.user_id}")

            if self.pipeline_config.pipeline_type == PipelineType.CASCADE:
                # STT provides real transcript text — save it now
                await self._save_transcript_message_from_turn(
                    role="user", content=message.content, timestamp=message.timestamp
                )
                await agent_processor.process_complete_user_turn(message.content)
            elif self.pipeline_config.pipeline_type == PipelineType.AUDIO_LLM and audio_llm_processor:
                # No STT → message.content is empty, and under the forced 'external'
                # turn-stop strategy this event is transcript-gated and won't fire anyway.
                # Turn finalization is driven by the AudioLLMUserAudioCollector, which
                # pushes LLMContextFrame through the ParallelPipeline on UserStoppedSpeakingFrame.
                pass
            # Non-instrumented realtime services (Ultravox, Gemini Live, Rime) run in pipecat's
            # realtime mode, where message.content is None here; on_user_turn_message_added logs them.

        # Wall-clock starts of user and assistant turns, so a user message written to the context
        # late (after the caller barged in again) keeps the start of the speech it belongs to.
        user_turn_starts_ms: list[str] = []
        assistant_turn_starts_ms: list[str] = []

        @user_aggregator.event_handler("on_user_turn_message_added")
        async def on_user_turn_message_added(aggregator, message: UserTurnMessageAddedMessage):
            """Log the user text of non-instrumented realtime services once it reaches the context."""
            if not self.non_instrumented_realtime_llm or not message.content:
                return
            # Pipecat stamps the message with the latest user-turn start, which is the wrong turn
            # when the caller started speaking again before the flush. Use the earliest start not
            # yet logged since the previous assistant response began, else pipecat's timestamp.
            cutoff = int(assistant_turn_starts_ms[-2]) if len(assistant_turn_starts_ms) >= 2 else 0
            candidates = [s for s in user_turn_starts_ms if int(s) > cutoff]
            if candidates:
                timestamp_ms = candidates[0]
            elif message.timestamp:
                timestamp_ms = convert_to_epoch_ms(message.timestamp)
            else:
                timestamp_ms = current_timestamp_ms()
            user_turn_starts_ms[:] = [s for s in user_turn_starts_ms if int(s) > int(timestamp_ms)]
            self.audit_log.append_user_input(message.content, timestamp_ms=timestamp_ms)
            await self._save_transcript_message_from_turn(role="user", content=message.content, timestamp=timestamp_ms)

        @user_aggregator.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            logger.info(f"User turn started (strategy: {strategy.__class__.__name__})")
            user_turn_starts_ms.append(current_timestamp_ms())

        @assistant_aggregator.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            assistant_turn_starts_ms.append(current_timestamp_ms())

        # Assistant turn events (for logging)
        @assistant_aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            """Log when assistant turn completes."""
            logger.info(f"Assistant turn stopped - complete response: '{message.content}'")
            logger.debug(f"Turn timestamp: {message.timestamp}")

            if self.non_instrumented_realtime_llm:
                # Non-instrumented realtime fallback (e.g. Ultravox)
                # Prefer content from the aggregator (populated when output_modalities includes
                # "text").
                content = message.content
                self.audit_log.append_assistant_output(
                    content or "[audio response - transcription unavailable]",
                    timestamp_ms=convert_to_epoch_ms(message.timestamp),
                )
                await self._save_transcript_message_from_turn(
                    role="assistant", content=content, timestamp=convert_to_epoch_ms(message.timestamp)
                )

    async def _save_transcript_message_from_turn(self, role: str, content: str, timestamp: str) -> None:
        """Save a transcript message from aggregator turn events to JSONL file."""
        transcript_path = self.output_dir / "transcript.jsonl"

        log_entry = {
            "timestamp": timestamp,
            "role": role,
            "content": content,
        }

        try:
            with open(transcript_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"Error saving transcript: {e}")

    @staticmethod
    def _current_iso_timestamp() -> str:
        """Return the current time as an ISO 8601 string with timezone."""
        return time_now_iso8601()

    def _save_transcript(self) -> None:
        """Pipecat-specific transcript handling.

        For S2S mode, always rebuild from the audit log (correct ordering).
        For pipeline mode, only write if not already written incrementally.
        """
        transcript_path = self.output_dir / "transcript.jsonl"
        if self.pipeline_config.pipeline_type == PipelineType.S2S or not transcript_path.exists():
            self.audit_log.save_transcript_jsonl(transcript_path)

    async def save_outputs(self) -> None:
        """Save all outputs, with pipecat-specific additions."""
        await super().save_outputs()

        # Save agent performance stats (pipecat-specific: AgenticSystem tracking)
        if self.agentic_system:
            try:
                logger.info("Saving agent performance stats from save_outputs()...")
                self.agentic_system.save_agent_perf_stats()
            except Exception as e:
                logger.error(f"Error saving agent perf stats: {e}", exc_info=True)
