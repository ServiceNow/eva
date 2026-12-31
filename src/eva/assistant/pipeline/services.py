"""Service factories for STT, TTS, and LLM services.

Creates Pipecat services with proper configuration.
"""

import dataclasses
import datetime
import json
import types
from collections.abc import AsyncGenerator
from typing import Any
from urllib.parse import urlsplit

from openai import AsyncAzureOpenAI, BadRequestError
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.assemblyai.stt import AssemblyAISTTService
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.cartesia.turns.stt import CartesiaTurnsSTTService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService, DeepgramFluxSTTSettings
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.elevenlabs.dialogue.tts import ElevenLabsDialogueTTSService
from pipecat.services.elevenlabs.stt import CommitStrategy, ElevenLabsRealtimeSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.realtime import events as openai_realtime_events
from pipecat.services.openai.realtime.events import (
    AudioConfiguration,
    AudioInput,
    AudioOutput,
    InputAudioTranscription,
    SemanticTurnDetection,
    SessionProperties,
)
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.services.rime.realtime.llm import RimeRealtimeLLMService
from pipecat.services.smallest.stt import SmallestSTTService
from pipecat.services.smallest.tts import SmallestTTSService
from pipecat.services.soniox.stt import SonioxSTTService
from pipecat.services.soniox.tts import SonioxTTSService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.services.xai.stt import XAISTTService
from pipecat.services.xai.tts import XAITTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.text.base_text_filter import BaseTextFilter
from rimelabs_sdk import Rime
from rimelabs_sdk.realtime import TurnDetection
from websockets.asyncio.client import connect as websocket_connect

from eva.assistant.pipeline.alm_base import BaseALMClient
from eva.assistant.pipeline.alm_gemini import ALMGeminiClient
from eva.assistant.pipeline.alm_vllm import ALMvLLMClient
from eva.assistant.pipeline.krisp_stt import DEFAULT_MODEL as KRISP_DEFAULT_MODEL
from eva.assistant.pipeline.krisp_stt import SUPPORTED_LANGUAGE_HINTS, KrispSTTService
from eva.assistant.pipeline.nvidia_baseten import BasetenSTTService, BasetenTTSService
from eva.assistant.pipeline.realtime_llm import InstrumentedRealtimeLLMService
from eva.models.agents import AgentConfig
from eva.models.config import base_language

# Conditional Gemini imports - may fail if google-genai package version is incompatible
try:
    from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService, GeminiVADParams
    from pipecat.services.google.tts import GeminiTTSService

    GEMINI_AVAILABLE = True
except ImportError:
    # Gemini services unavailable - will fail at runtime if requested
    GeminiLiveLLMService = None
    GeminiVADParams = None
    GeminiTTSService = None
    GEMINI_AVAILABLE = False
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.services.ultravox.llm import OneShotInputParams, UltravoxRealtimeLLMService

# NOTE: Speechmatics support temporarily disabled due to API incompatibility with current pipecat version
# from pipecat.services.speechmatics.stt import SpeechmaticsSTTService
from eva.assistant.agentic.audit_log import AuditLog
from eva.assistant.pipeline.nvidia_stt import NVidiaWebSocketSTTService
from eva.utils.llm_utils import _resolve_url
from eva.utils.logging import get_logger
from eva.utils.prompt_manager import PromptManager

logger = get_logger(__name__)

# Default sample rate for audio (TTS output rate).
SAMPLE_RATE = 24000


def _to_language_enum(tag: str) -> Language:
    """Convert a BCP 47 tag to a pipecat Language enum.

    Tries the full tag first, falls back to the base code (e.g. 'fr-CA' → 'fr').
    Used for pipecat-native services whose Settings accept Language enum values.
    """
    try:
        return Language(tag)
    except ValueError:
        return Language(base_language(tag))


# Round-robin counters for load-balanced URLs (one per service type)
_tts_url_counter: int = 0
_stt_url_counter: int = 0
_audio_llm_url_counter: int = 0


def create_stt_service(
    model: str | None,
    params: dict[str, Any] | None = None,
    language_code: str = "en",
) -> STTService | None:
    """Create speech-to-text service.

    Based on create_stt_service() from chatbot.py.

    Args:
        model: STT model identifier (deepgram, deepgram-flux, openai, assemblyai, cartesia, cartesia-multilingual, krisp, nvidia)
        params: Model-specific parameters (may include 'alias' key which is ignored here)
        language_code: Language code for transcription

    Returns:
        Configured STT service or None if model is None
    """
    if model is None:
        logger.info("STT disabled")
        return None

    params = dict(params or {})
    params.pop("alias", None)  # alias is a label only; strip before passing to service constructors
    model_lower = model.lower()

    api_key = params.get("api_key")

    # Resolve URL once (supports round-robin via "urls" list)
    global _stt_url_counter
    url, _stt_url_counter = _resolve_url(params, _stt_url_counter)

    if model_lower == "assemblyai":
        logger.info(f"Using AssemblyAI STT: {params['model']}")
        assemblyai_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(AssemblyAISTTService.Settings) if (k := f.name) in params
        }
        # vad_force_turn_endpoint is a constructor arg, not a Settings field, so the dataclass
        # forwarding above won't carry it — thread it explicitly. Default True = Pipecat-mode
        # (force the endpoint on Silero VAD stop); set False to let AssemblyAI's own server-side
        # turn detection (min_turn_silence/max_turn_silence) decide turn ends.
        return AssemblyAISTTService(
            api_key=api_key,
            sample_rate=SAMPLE_RATE,
            vad_force_turn_endpoint=params.get("vad_force_turn_endpoint", True),
            settings=AssemblyAISTTService.Settings(
                language=_to_language_enum(language_code),
                **assemblyai_settings_kwargs,
            ),
        )

    elif model_lower == "cartesia":
        # ink-2 provides its own turn boundaries; ModelConfig selects external endpointing.
        model_name = params["model"]
        logger.info(f"Using Cartesia STT: {model_name}")
        return CartesiaTurnsSTTService(
            api_key=api_key,
            sample_rate=params.get("sample_rate", 16000),
            should_interrupt=params.get("should_interrupt", True),
            settings=CartesiaTurnsSTTService.Settings(model=model_name),
        )

    elif model_lower == "cartesia-multilingual":
        logger.info(f"Using Cartesia multilingual STT: {params['model']}")
        return CartesiaSTTService(
            api_key=api_key,
            sample_rate=16000,
            settings=CartesiaSTTService.Settings(
                model=params["model"],
                language=_to_language_enum(language_code),
            ),
        )

    elif model_lower == "cohere":
        logger.info(f"Using Cohere STT: {params['model']}")
        return OpenAISTTService(
            api_key=api_key,
            base_url=url,
            model=params["model"],
            language=base_language(language_code),
            sample_rate=SAMPLE_RATE,
        )

    elif model_lower.startswith("deepgram"):
        # Check if using Flux model
        if "flux" in model_lower:
            logger.info(f"Using Deepgram Flux STT: {params['model']}")
            flux_settings_kwargs: dict[str, Any] = {"model": params["model"]}
            # Flux ignores `language`; only `flux-general-multi` honors `language_hints`.
            # Defaults to the record's language; an explicit `language_hints` in STT_PARAMS overrides it,
            # and setting it blank (e.g. [] or "") omits the parameter so Flux auto-detects.
            if params["model"] == "flux-general-multi":
                language_hints = params.get("language_hints", [base_language(language_code)])
                if isinstance(language_hints, str):
                    language_hints = [language_hints]
                language_hints = [h.strip() for h in language_hints or [] if h and h.strip()]
                if language_hints:
                    flux_settings_kwargs["language_hints"] = language_hints
                else:
                    logger.info("Empty language_hints provided. Auto detecting language for Deepgram Flux")
            return DeepgramFluxSTTService(
                api_key=api_key,
                sample_rate=SAMPLE_RATE,
                settings=DeepgramFluxSTTSettings(**flux_settings_kwargs),
            )
        logger.info(f"Using Deepgram STT: {params['model']}")
        deepgram_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(DeepgramSTTService.Settings) if (k := f.name) in params
        }
        deepgram_settings_kwargs.setdefault("interim_results", True)
        return DeepgramSTTService(
            api_key=api_key,
            settings=DeepgramSTTService.Settings(
                language=_to_language_enum(language_code),
                **deepgram_settings_kwargs,
            ),
            sample_rate=SAMPLE_RATE,
        )

    elif model_lower == "elevenlabs":
        logger.info(f"Using ElevenLabs STT {params['model']}")
        elevenlabs_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(ElevenLabsRealtimeSTTService.Settings) if (k := f.name) in params
        }
        return ElevenLabsRealtimeSTTService(
            api_key=api_key,
            sample_rate=SAMPLE_RATE,
            commit_strategy=CommitStrategy.VAD,
            settings=ElevenLabsRealtimeSTTService.Settings(
                language=base_language(language_code),
                **elevenlabs_settings_kwargs,
            ),
        )

    elif model_lower == "krisp":
        # Krisp realtime STT (agents model). api_key is the master key; the service exchanges it
        # for a short-lived session token. Turn ends are driven by Silero VAD via a "finalize" message.
        if not api_key:
            raise ValueError("api_key required in STT_PARAMS for Krisp STT")
        base_lang = language_code.split("-")[0].lower()
        language_hints = params.get("language_hints") or (
            [base_lang] if base_lang in SUPPORTED_LANGUAGE_HINTS else None
        )
        krisp_model = params.get("model", KRISP_DEFAULT_MODEL)
        logger.info(f"Using Krisp STT: {krisp_model}")
        krisp_kwargs = {
            k: params[k]
            for k in ("url", "token_url", "usage_type", "token_ttl_minutes", "vocabulary", "turn")
            if k in params
        }
        return KrispSTTService(
            api_key=api_key,
            model=krisp_model,
            sample_rate=params.get("sample_rate", SAMPLE_RATE),  # input rate; the service resamples to 16 kHz
            language_hints=language_hints,
            **krisp_kwargs,
        )

    elif model_lower == "nvidia":
        if not url:
            raise ValueError("url required in STT_PARAMS for NVIDIA STT (WebSocket endpoint)")

        logger.info("Using NVIDIA STT via WebSocket")
        return NVidiaWebSocketSTTService(
            url=url,
            api_key=api_key,
            sample_rate=params.get("sample_rate", SAMPLE_RATE),
            verify=False,
            model=params.get("model"),
            language=None,
        )

    elif model_lower == "nvidia-baseten":
        if not url:
            raise ValueError("url required in STT_PARAMS for NVIDIA Baseten STT")

        logger.info("Using NVIDIA Baseten STT")
        return BasetenSTTService(
            api_key=api_key,
            base_url=url,
        )

    elif model_lower == "openai":
        logger.info(f"Using OpenAI STT: {params['model']}")
        # Whisper only accepts ISO 639-1 base codes (e.g. "es", not "es-MX")
        # params["language"] takes precedence if explicitly set by the user
        whisper_lang = params.get("language") or base_language(language_code)
        stt_service = OpenAISTTService(
            api_key=api_key,
            base_url=url,
            model=params["model"],
            language=whisper_lang,
            sample_rate=SAMPLE_RATE,
        )
        if url and "azure" in url:
            stt_service._client = AsyncAzureOpenAI(
                azure_endpoint=url,
                api_key=api_key,
                api_version=params.get("api_version", "2025-03-01-preview"),
            )
        return stt_service

    elif model_lower == "smallest":
        logger.info(f"Using Smallest STT: {params['model']}")
        smallest_stt_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(SmallestSTTService.Settings) if (k := f.name) in params
        }
        return SmallestSTTService(
            api_key=api_key,
            base_url=url or "wss://api.smallest.ai",
            sample_rate=params.get("sample_rate", SAMPLE_RATE),
            settings=SmallestSTTService.Settings(
                language=_to_language_enum(language_code),
                **smallest_stt_settings_kwargs,
            ),
        )

    elif model_lower == "soniox":
        logger.info(f"Using Soniox STT: {params['model']}")
        soniox_stt_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(SonioxSTTService.Settings) if (k := f.name) in params
        }
        if "language_hints" in soniox_stt_settings_kwargs:
            soniox_stt_settings_kwargs["language_hints"] = [
                _to_language_enum(tag) for tag in soniox_stt_settings_kwargs["language_hints"]
            ]
        return SonioxSTTService(
            api_key=api_key,
            url=url or "wss://stt-rt.soniox.com/transcribe-websocket",
            sample_rate=params.get("sample_rate", SAMPLE_RATE),
            audio_format=params.get("audio_format", "pcm_s16le"),
            num_channels=params.get("num_channels", 1),
            vad_force_turn_endpoint=params.get("vad_force_turn_endpoint", True),
            settings=SonioxSTTService.Settings(
                language=_to_language_enum(language_code),
                **soniox_stt_settings_kwargs,
            ),
        )

    elif model_lower == "xai":
        logger.info("Using xAI STT")
        xai_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(XAISTTService.Settings) if (k := f.name) in params
        }
        xai_settings_kwargs.setdefault("interim_results", True)
        xai_settings_kwargs.setdefault("endpointing", 200)
        return XAISTTService(
            api_key=api_key,
            sample_rate=params.get("sample_rate", 16000),
            encoding=params.get("encoding", "pcm"),
            settings=XAISTTService.Settings(
                language=_to_language_enum(language_code),
                **xai_settings_kwargs,
            ),
        )

    else:
        raise ValueError(
            f"Unknown STT model: {model}. Available: assemblyai, cartesia, cartesia-multilingual, cohere, deepgram, deepgram-flux, elevenlabs, nvidia, nvidia-baseten, openai, smallest, soniox, xai"
        )


async def update_stt_agent_context(stt: STTService | None, text: str) -> None:
    """Feed the agent's latest spoken reply back to the STT service as conversation context.

    AssemblyAI's Universal-3 Pro streaming models (e.g. ``u3-rt-pro``, ``universal-3-5-pro``)
    support *context carryover*: seeding the agent's most recent reply improves transcription
    of the user's next turn (short answers, spelled-out entities, disambiguation). Pipecat
    exposes this via ``AssemblyAISTTService.update_agent_context()``.

    In a standard pipecat bot this fires automatically (the assistant context aggregator emits
    ``LLMContextAssistantTurnFrame`` and the upstream STT picks it up). EVA's cascade pipeline
    drives the agent turn through a custom processor that pushes ``TTSSpeakFrame`` directly and
    does not emit the standard LLM response frames, so we trigger the update explicitly from the
    assistant-response hook instead.

    No-op for STT services without the capability (Deepgram, Cartesia, …) and for non-U3-Pro
    AssemblyAI models, where pipecat treats the call as a safe no-op.
    """
    update = getattr(stt, "update_agent_context", None)
    if update is not None and text:
        await update(text)


def create_tts_service(
    model: str | None,
    params: dict[str, Any] | None = None,
    language_code: str = "en",
) -> TTSService | None:
    """Create text-to-speech service.

    Based on create_tts_service() from chatbot.py.

    Args:
        model: TTS model identifier (cartesia, deepgram, deepgram-flux, elevenlabs, openai, gemini)
        params: Model-specific parameters (may include 'alias' key which is ignored here)
        language_code: Language code for speech synthesis

    Returns:
        Configured TTS service or None if model is None
    """
    if model is None:
        logger.info("TTS disabled")
        return None

    params = dict(params or {})
    params.pop("alias", None)  # alias is a label only; strip before passing to service constructors
    model_lower = model.lower()

    api_key = params.get("api_key")

    # Resolve URL once (supports round-robin via "urls" list)
    global _tts_url_counter
    url, _tts_url_counter = _resolve_url(params, _tts_url_counter)

    if model_lower == "cartesia":
        logger.info(f"Using Cartesia TTS: {params['model']}")
        cartesia_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(CartesiaTTSService.Settings) if (k := f.name) in params
        }
        return CartesiaTTSService(
            url=url or "wss://api.cartesia.ai/tts/websocket",
            api_key=api_key,
            sample_rate=SAMPLE_RATE,
            settings=CartesiaTTSService.Settings(
                voice=params.get("voice_id", "f786b574-daa5-4673-aa0c-cbe3e8534c02"),
                language=_to_language_enum(language_code),
                **cartesia_settings_kwargs,
            ),
        )

    elif model_lower == "chatterbox":
        logger.info(f"Using Chatterbox TTS: {params['model']}")
        chatterbox_tts = OpenAITTSService(
            api_key=api_key,
            model=params["model"],
            voice=params.get("voice", "alloy"),
            base_url=url,
        )
        chatterbox_tts._eva_extra_body = {
            "streaming_quality": "fast",
            "streaming_strategy": "word",
            "streaming_chunk_size": 80,
            "streaming_buffer_size": 1,
        }
        OpenAITTSService.run_tts = override_run_tts
        chatterbox_tts._settings.language = language_code
        return chatterbox_tts

    elif model_lower.startswith("deepgram"):
        if "flux" in model_lower:
            # Flux TTS (/v2/speak) has no separate "model" field: the flux-{voice}-{lang}
            # string IS the voice, and pipecat keeps Settings.model in sync with it.
            voice = params.get("voice", "flux-alexis-en")
            logger.info(f"Using Deepgram Flux TTS: {voice}")
            return DeepgramFluxTTSService(
                api_key=api_key,
                sample_rate=SAMPLE_RATE,
                settings=DeepgramFluxTTSService.Settings(voice=voice),
            )
        logger.info(f"Using Deepgram TTS: {params['model']}")
        return DeepgramTTSService(
            api_key=api_key,
            sample_rate=SAMPLE_RATE,
            settings=DeepgramTTSService.Settings(
                model=params["model"],
                voice=params.get("voice", "aura-2-helena-en"),
                language=_to_language_enum(language_code),
            ),
        )

    elif model_lower == "elevenlabs":
        elevenlabs_model = params["model"]
        # Flash / Turbo / Multilingual v2 and v2.5 models use the standard TTS endpoint
        # (ElevenLabsTTSService); Eleven v3 / v4 models use the Text-to-Dialogue endpoint.
        if "_v2" in elevenlabs_model:
            logger.info(f"Using ElevenLabs TTS: {elevenlabs_model}")
            if (
                elevenlabs_model not in ("eleven_multilingual_v2", "eleven_flash_v2_5", "eleven_turbo_v2_5")
                and language_code != "en"
            ):
                raise ValueError(f"ElevenLabs model {elevenlabs_model} only supports English language")
            elevenlabs_settings_kwargs = {
                k: params[k] for f in dataclasses.fields(ElevenLabsTTSService.Settings) if (k := f.name) in params
            }
            return ElevenLabsTTSService(
                api_key=api_key,
                sample_rate=SAMPLE_RATE,
                settings=ElevenLabsTTSService.Settings(
                    voice=params.get("voice_id", "hpp4J3VqNfWAUOO0d1Us"),
                    language=base_language(language_code),
                    **elevenlabs_settings_kwargs,
                ),
            )

        logger.info(f"Using ElevenLabs Dialogue TTS: {elevenlabs_model}")
        dialogue_settings_kwargs = {
            k: params[k]
            for f in dataclasses.fields(ElevenLabsDialogueTTSService.Settings)
            if (k := f.name) in params and k not in ("voice", "language")
        }
        return ElevenLabsDialogueTTSService(
            api_key=api_key,
            sample_rate=SAMPLE_RATE,
            settings=ElevenLabsDialogueTTSService.Settings(
                voice=params.get("voice_id", "hpp4J3VqNfWAUOO0d1Us"),
                language=base_language(language_code),
                **dialogue_settings_kwargs,
            ),
        )

    elif model_lower == "gemini":
        if not GEMINI_AVAILABLE:
            raise ValueError(
                "Gemini TTS requested but Gemini services are unavailable. "
                "Check google-genai package installation and version compatibility."
            )

        logger.info(f"Using Gemini TTS: {params['model']}")
        # Supports gemini-2.5-flash-tts, gemini-3.1-flash-tts-preview, etc.
        return GeminiTTSService(
            api_key=api_key,
            sample_rate=SAMPLE_RATE,
            settings=GeminiTTSService.Settings(
                model=params["model"],
                voice=params.get("voice_id", params.get("voice_name", "Kore")),
                language=_to_language_enum(language_code),
            ),
        )

    elif model_lower == "kokoro":
        logger.info(f"Using Kokoro TTS: {params['model']}")
        kokoro_tts = OpenAITTSService(
            api_key=api_key,
            base_url=url,
            settings=OpenAITTSService.Settings(
                model=params["model"],
                voice=params.get("voice", "alloy"),
            ),
        )
        # Kokoro's phonemizer only accepts the single-letter LANG_CODES, not the
        # full codes accepted by kokoro's own KPipeline aliasing.
        # reference: https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py
        aliases = {
            "en-us": "a",
            "en-gb": "b",
            "es": "e",
            "fr-fr": "f",
            "hi": "h",
            "it": "i",
            "pt-br": "p",
            "ja": "j",
            "zh": "z",
        }
        two_to_four = {"en": "en-us", "fr": "fr-fr", "fr-ca": "fr-fr", "pt": "pt-br"}
        language_code = aliases.get(
            language_code, aliases.get(two_to_four.get(language_code.lower(), language_code), language_code)
        )
        if language_code not in aliases.values():
            raise ValueError(f"Language code {language_code} not supported by Kokoro")
        logger.info(f"Using language code '{language_code}' for Kokoro")
        kokoro_tts._eva_extra_body = {
            "stream": True,
            "streaming_quality": "fast",
            "streaming_strategy": "word",
            "streaming_chunk_size": 80,
            "streaming_buffer_size": 1,
            "lang_code": language_code,
        }
        OpenAITTSService.run_tts = override_run_tts
        return kokoro_tts

    elif model_lower == "nvidia-baseten":
        if not url:
            raise ValueError("url required in TTS_PARAMS for NVIDIA Baseten TTS")

        logger.info("Using NVIDIA Baseten TTS")
        return BasetenTTSService(
            api_key=api_key,
            base_url=url,
            voice_id=params.get("voice"),
            text_filters=[ASCIITextFilter()],
        )

    elif model_lower == "openai":
        logger.info(f"Using OpenAI TTS: {params['model']}")

        voice = params.get("voice", "alloy")
        openai_tts = OpenAITTSService(
            api_key=api_key,
            model=params["model"],
            voice=voice,
        )
        openai_tts._settings.language = language_code
        if url and "azure" in url:
            openai_tts._client = AsyncAzureOpenAI(
                azure_endpoint=url,
                api_key=api_key,
                api_version=params.get("api_version", "2025-03-01-preview"),
            )
            return openai_tts

        return openai_tts

    elif model_lower == "smallest":
        logger.info(f"Using Smallest TTS: {params['model']}")
        smallest_tts_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(SmallestTTSService.Settings) if (k := f.name) in params
        }
        if "voice_id" in params:
            # Omit "voice" entirely when unset so pipecat's per-model default (e.g. "sophia" for
            # lightning_v3.1, "meher" for lightning_v3.1_pro) applies instead of a hardcoded EVA default.
            smallest_tts_settings_kwargs["voice"] = params["voice_id"]
        return SmallestTTSService(
            api_key=api_key,
            base_url=url or "wss://api.smallest.ai",
            sample_rate=SAMPLE_RATE,
            settings=SmallestTTSService.Settings(
                language=_to_language_enum(language_code),
                **smallest_tts_settings_kwargs,
            ),
        )

    elif model_lower == "soniox":
        logger.info(f"Using Soniox TTS: {params['model']}")
        soniox_tts_settings_kwargs = {
            k: params[k] for f in dataclasses.fields(SonioxTTSService.Settings) if (k := f.name) in params
        }
        return SonioxTTSService(
            api_key=api_key,
            url=url or "wss://tts-rt.soniox.com/tts-websocket",
            sample_rate=SAMPLE_RATE,
            settings=SonioxTTSService.Settings(
                language=_to_language_enum(language_code),
                **soniox_tts_settings_kwargs,
            ),
        )

    elif model_lower == "voxtral":
        logger.info(f"Using Voxtral TTS: {params['model']}")
        voxtral_tts = OpenAITTSService(
            api_key=api_key,
            model=params["model"],
            voice=params.get("voice", "neutral_female"),
            base_url=url,
        )
        OpenAITTSService.run_tts = override_run_tts_voxtral
        voxtral_tts._settings.language = language_code
        return voxtral_tts

    elif model_lower == "xai":
        logger.info(f"Using xAI TTS: voice={params.get('voice', 'eve')}")
        # Lowest-latency defaults: pcm codec, optimize_streaming_latency=2,
        # text_normalization=false.  Monkey-patch _build_url to inject the
        # extra query params that pipecat's XAITTSService doesn't expose yet.
        xai_tts = XAITTSService(
            api_key=api_key,
            sample_rate=params.get("sample_rate", SAMPLE_RATE),
            codec=params.get("codec", "pcm"),
            settings=XAITTSService.Settings(
                voice=params.get("voice", "eve"),
                language=_to_language_enum(language_code),
            ),
        )
        _orig_build_url = xai_tts._build_url
        extra_strings = (
            f"&optimize_streaming_latency={params.get('optimize_streaming_latency', 2)}"
            f"&text_normalization={str(params.get('text_normalization', False)).lower()}"
        )
        speed = params.get("speed")
        if speed is not None:
            extra_strings += f"&speed={speed}"
        xai_tts._build_url = lambda: _orig_build_url() + extra_strings
        return xai_tts

    elif model_lower == "xtts":
        logger.info(f"Using XTTS TTS: {params['model']}")
        xtts_tts = OpenAITTSService(
            api_key=api_key,
            model=params["model"],
            voice=params.get("voice", "alloy"),
            base_url=url,
        )
        xtts_tts._eva_extra_body = {
            "streaming_quality": "fast",
            "streaming_strategy": "word",
            "streaming_chunk_size": 80,
            "streaming_buffer_size": 1,
        }
        OpenAITTSService.run_tts = override_run_tts
        xtts_tts._settings.language = language_code
        return xtts_tts

    else:
        raise ValueError(
            f"Unknown TTS model: {model}. Available: cartesia, chatterbox, deepgram, deepgram-flux, elevenlabs, gemini, kokoro, nvidia-baseten, openai, smallest, soniox, voxtral, xai, xtts"
        )


def create_realtime_llm_service(
    model: str | None,
    params: dict[str, Any] | None = None,
    agent: AgentConfig | None = None,
    audit_log: AuditLog | None = None,
    current_date_time: str | None = None,
) -> LLMService:
    """Create realtime LLM service.

    Args:
        model: LLM model identifier (openai, gemini, groq)
        params: Model-specific parameters
        rate_limiter: Optional rate limiter for API calls
        agent: The agent config
        audit_log: AuditLog class for writing transript and tool calls
        current_date_time: Current date/time string from the evaluation record

    Returns:
        Configured LLM service
    """
    model_lower = (model or "").lower()

    # Get realtime server prompt
    prompt_manager = PromptManager()
    system_prompt = prompt_manager.get_prompt(
        "realtime_agent.system_prompt",
        agent_personality=agent.description,
        agent_instructions=agent.instructions,
        datetime=current_date_time,
    )

    openai_tools = agent.build_tools_for_realtime() if agent else None

    # Convert OpenAI format tools to pipecat format
    pipecat_tools = None
    if openai_tools:
        function_schemas = []
        for tool in openai_tools:
            if tool.get("type") == "function":
                func = tool["function"]
                function_schemas.append(
                    FunctionSchema(
                        name=func["name"],
                        description=func["description"],
                        properties=func["properties"],
                        required=func.get("required", []),
                    )
                )
        pipecat_tools = ToolsSchema(standard_tools=function_schemas)

    if model_lower.startswith("openai"):
        session_properties = get_openai_session_properties(system_prompt, params, pipecat_tools)
        if audit_log is not None:
            logger.info(f"Using InstrumentedRealtimeLLMService for audit log interception: openai: {params['model']}")
            kwargs: dict = {
                "settings": OpenAIRealtimeLLMService.Settings(
                    model=params["model"],
                    session_properties=session_properties,
                ),
                "audit_log": audit_log,
                "api_key": params["api_key"],
            }
            if params.get("url"):
                kwargs["base_url"] = params["url"]
            return InstrumentedRealtimeLLMService(**kwargs)

        return OpenAIRealtimeLLMService(
            api_key=params["api_key"],
            settings=OpenAIRealtimeLLMService.Settings(
                model=params["model"],
                session_properties=session_properties,
            ),
        )
    elif model_lower.startswith("azure") or model_lower.startswith("gpt-realtime"):
        #
        # base_url: The full Azure WebSocket endpoint URL including api-version and deployment.
        # Example: "wss://my-project.openai.azure.com/openai/v1/realtime"
        url = params.get("url", "")
        session_properties = get_openai_session_properties(system_prompt, params, pipecat_tools)

        logger.info(f"Using Azure Realtime LLM: {model_lower}, url {url}")

        if audit_log is not None:
            logger.info("Using InstrumentedRealtimeLLMService for audit log interception")
            service = InstrumentedRealtimeLLMService(
                audit_log=audit_log,
                api_key=params["api_key"],
                base_url=url,
                session_properties=session_properties,
                settings=OpenAIRealtimeLLMService.Settings(
                    model=params["model"],
                    session_properties=session_properties,
                ),
            )
            InstrumentedRealtimeLLMService._connect = override__connect  # azure realtime connect
            return service

        return OpenAIRealtimeLLMService(
            api_key=params["api_key"],
            model=params["model"],
            base_url=url,
            session_properties=session_properties,
        )
    elif model_lower.startswith("apriel"):
        # Apriel is a self-hosted realtime model behind an OpenAI-Realtime-API-
        # compatible endpoint. It differs from the plain "openai" branch in
        # three ways (mirrors the fixes made for the eval harness in
        # openai_realtime_server.py):
        #   1. No voice selection support -> omit `voice` from the session
        #      update entirely (default_voice=None).
        #   2. Auth is via a WS subprotocol token, not an Authorization
        #      header -> connect with `websocket_connection_options.subprotocols`
        #      instead of the default Bearer-header `_connect`.
        #   3. The internal hostname contains underscores, which breaks TLS
        #      SNI/hostname verification -> override `server_hostname` to the
        #      hyphenated form while keeping the real (underscored) URI.
        session_properties = get_openai_session_properties(system_prompt, params, pipecat_tools, default_voice=None)
        ws_base_url = params.get("websocket_base_url") or params.get("base_url", "")
        # The OpenAI SDK's realtime.connect() always appends "/realtime" to
        # websocket_base_url (see openai.resources.realtime.realtime.RealtimeConnectionManager._prepare_url).
        # Pipecat's OpenAIRealtimeLLMService does NOT do this -- it uses
        # base_url verbatim -- so replicate the SDK's path here.
        ws_base_url = ws_base_url.rstrip("/") + "/realtime"
        logger.info(f"Using Apriel Realtime LLM: {params['model']}, url {ws_base_url}")

        kwargs = {
            "api_key": params.get("api_key", ""),
            "base_url": ws_base_url,
            "settings": OpenAIRealtimeLLMService.Settings(
                model=params["model"],
                session_properties=session_properties,
            ),
        }
        if audit_log is not None:
            kwargs["audit_log"] = audit_log
            service = InstrumentedRealtimeLLMService(**kwargs)
        else:
            service = OpenAIRealtimeLLMService(**kwargs)

        connect_kwargs: dict[str, Any] = dict(params.get("websocket_connection_options", {}))
        host = urlsplit(ws_base_url).hostname or ""
        if "_" in host:
            connect_kwargs["server_hostname"] = host.replace("_", "-")
        service._eva_websocket_connect_kwargs = connect_kwargs
        service._connect = types.MethodType(override__connect_with_extra_kwargs, service)
        service.send_client_event = types.MethodType(override__send_client_event_strip_response_overrides, service)
        return service
    elif model_lower == "ultravox":
        logger.info("Using Ultravox LLM")
        return UltravoxRealtimeLLMService(
            params=OneShotInputParams(
                api_key=params["api_key"],
                system_prompt=system_prompt,
                temperature=0.3,
                max_duration=datetime.timedelta(minutes=6),
                voice=params.get("voice", "03e20d03-35e4-43c4-bb18-9b18a2cd3086"),
                model=params["model"],
            ),
            one_shot_selected_tools=pipecat_tools,
        )

    elif model_lower == "gemini-live":
        if not GEMINI_AVAILABLE:
            raise ValueError(
                "Gemini Live requested but Gemini services are unavailable. "
                "Check google-genai package installation and version compatibility."
            )

        gemini_model = params.get("model")
        logger.info(f"Using Gemini Live LLM: {gemini_model}")

        return GeminiLiveLLMService(
            api_key=params["api_key"],
            tools=pipecat_tools,
            settings=GeminiLiveLLMService.Settings(
                model=gemini_model,
                system_instruction=system_prompt,
                voice=params.get("voice", "Puck"),  # Aoede, Charon, Fenrir, Kore, Puck
                vad=GeminiVADParams(disabled=params.get("vad_disabled", True)),
            ),
        )

    elif model_lower == "rime":
        return create_rime_realtime_service(system_prompt, params, pipecat_tools)

    else:
        raise ValueError(
            f"Unknown realtime model: {model}. Available: gpt-realtime, ultravox, gemini-live, apriel-voice, rime"
        )


class EvaRimeRealtimeLLMService(RimeRealtimeLLMService):
    """Rime Prism service that owns a client built from the run's API key.

    Pipecat leaves an injected client open, so this subclass closes it on cleanup.
    """

    def __init__(self, *, api_key: str, **kwargs):
        self._eva_rime_client = Rime(api_key=api_key)
        super().__init__(client=self._eva_rime_client, **kwargs)

    async def cleanup(self):
        try:
            await super().cleanup()
        finally:
            await self._eva_rime_client.close()


def create_rime_realtime_service(
    system_prompt: str, params: dict[str, Any], pipecat_tools: ToolsSchema | None
) -> EvaRimeRealtimeLLMService:
    """Create a Rime Prism realtime (speech-to-speech) service.

    Supported ``params`` keys:
        api_key: Rime API key.
        model: Must be "prism".
        endpoint: Prism WebSocket URL; omitted uses the Rime SDK default.
        voice: Prism voice; omitted uses the server default.
        speed: Speech speed, 0.85 to 1.3.
        interrupt_on_speech: Whether Prism stops its reply when the user speaks (default True).
            Server-side only: pipecat still interrupts playback on every Prism speech start.
        turn_detection: Dict of ``rimelabs_sdk.realtime.TurnDetection`` fields
            (eagerness, end_of_turn_timeout_ms, end_of_turn_min_silence_ms,
            interrupt_min_words, interrupt_phrases, acknowledgment_phrases).
    """
    endpoint = params.get("endpoint") or None
    turn_detection = TurnDetection(**params["turn_detection"]) if params.get("turn_detection") else None
    logger.info(f"Using Rime Realtime LLM: {params['model']}, endpoint {endpoint or 'SDK default'}")
    return EvaRimeRealtimeLLMService(
        api_key=params["api_key"],
        endpoint=endpoint,
        turn_detection=turn_detection,
        settings=RimeRealtimeLLMService.Settings(
            model=params["model"],
            system_instruction=system_prompt,
            tools=pipecat_tools,
            voice=params.get("voice"),
            speed=params.get("speed"),
            interrupt_on_speech=params.get("interrupt_on_speech", True),
        ),
    )


def get_openai_session_properties(
    system_prompt: str,
    params: dict,
    pipecat_tools,
    default_voice: str | None = "marin",
) -> SessionProperties:
    """Create openai compatible session properties object.

    ``params["turn_detection_disabled"]`` (bool, default False): set True
    when the realtime endpoint does NOT implement server-side VAD (e.g. our
    vLLM-omni server). With turn_detection=False, pipecat falls back to its
    own pipeline VAD (silero) and explicitly sends
    ``input_audio_buffer.commit`` + ``response.create`` on
    UserStoppedSpeakingFrame. Without this, pipecat assumes the server will
    detect turn boundaries and never commits the audio buffer.

    ``default_voice``: fallback voice when ``params["voice"]`` is not set.
    Pass ``None`` for endpoints that don't support voice selection (e.g.
    Apriel) so the field is omitted from the session update entirely.
    """
    if params.get("turn_detection_disabled"):
        # Pipecat will drive turn detection from its own VAD signals.
        turn_detection: SemanticTurnDetection | bool = False
    else:
        # Set openai TurnDetection parameters. Not setting this at all will
        # turn it on by default.
        turn_detection = SemanticTurnDetection()
    return SessionProperties(
        instructions=system_prompt,
        audio=AudioConfiguration(
            input=AudioInput(
                transcription=InputAudioTranscription(
                    model=params.get("transcription_model", "gpt-4o-mini-transcribe")
                ),
                turn_detection=turn_detection,
            ),
            output=AudioOutput(
                voice=params.get("voice", default_voice),
            ),
        ),
        tools=pipecat_tools,
        tool_choice="auto",
    )


def create_audio_llm_client(
    model: str,
    params: dict[str, Any],
    language: str | None = None,
) -> BaseALMClient:
    """Create an audio-LLM API client.

    Audio-LLM models accept audio input + text context and return text output.
    Supports self-hosted models via vLLM's OpenAI-compatible API and Gemini
    via its OpenAI-compatibility endpoint (e.g. gemini-3-flash-preview).

    Args:
        model: Audio-LLM model identifier (e.g. "vllm", "gemini").
        params: Model-specific parameters. Required for vLLM: url (or urls).
                Required for Gemini: api_key, model.
                Optional: temperature, max_tokens, sample_rate, num_channels, sample_width.
        language: BCP 47 language tag (e.g. 'en', 'fr'). Used to build the
                  client's default transcription prompt.

    Returns:
        Configured audio-LLM client.
    """
    model_lower = model.lower()

    # Resolve URL once (supports round-robin via "base_urls" list)
    global _audio_llm_url_counter
    base_url, _audio_llm_url_counter = _resolve_url(params, _audio_llm_url_counter)

    if "gemini" in model_lower:
        gemini_model = params["model"]
        project = params.get("project")
        location = params.get("location")
        api_key = params.get("api_key")
        if not (project and location) and not api_key:
            raise ValueError(
                "Gemini audio-LLM requires either api_key (Developer API) "
                "or project+location (Vertex AI via GOOGLE_APPLICATION_CREDENTIALS)."
            )
        client = ALMGeminiClient(
            api_key=api_key,
            base_url=base_url or None,
            model=gemini_model,
            temperature=params.get("temperature", 1.0),
            max_tokens=params.get("max_tokens", 1024),
            sample_rate=params.get("sample_rate", 16000),
            num_channels=params.get("num_channels", 1),
            sample_width=params.get("sample_width", 2),
            project=project,
            location=location,
            thinking_level=params.get("thinking_level", "minimal"),
            language=language,
        )
        logger.info(f"Using Gemini audio-LLM: {gemini_model} ({'vertex' if project and location else 'api_key'})")
        return client

    if "vllm" in model_lower:
        if not base_url:
            raise ValueError("url (or urls) required in audio_llm_params for vLLM")

        client = ALMvLLMClient(
            base_url=base_url,
            api_key=params.get("api_key", "EMPTY"),
            model=params["model"],
            temperature=params.get("temperature", 0.0),
            max_tokens=params.get("max_tokens", 512),
            sample_rate=params.get("sample_rate", 16000),
            num_channels=params.get("num_channels", 1),
            sample_width=params.get("sample_width", 2),
            language=language,
            enable_thinking=params.get("enable_thinking", False),
            sampling_params=params.get("sampling_params"),
        )
        logger.info(f"Using {model} vLLM audio-LLM: {base_url}")
        return client

    raise ValueError(f"Unknown audio-LLM model: {model}. Available: vllm, gemini")


async def override_run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
    """Override OpenAITTSService.run_tts to force streaming parameters.

    Note: The only change is adding "extra_body" to the create params
    Generate speech from text using OpenAI's TTS API.

    Args:
        self: The OpenAITTSService instance.
        text: The text to synthesize into speech.
        context_id: The context ID for tracking audio frames.

    Yields:
        Frame: Audio frames containing the synthesized speech data.
    """
    logger.debug(f"{self}: Generating TTS [{text}], model {self._settings.model}")
    try:
        await self.start_ttfb_metrics()

        # Per-backend streaming knobs are attached to the service instance as
        # `_eva_extra_body` by the factory in this module (e.g. kokoro sets
        # "stream": True; chatterbox/xtts omit it).
        create_params = {
            "input": text,
            "model": self._settings.model,
            "voice": self._settings.voice,
            "response_format": "pcm",
        }
        extra_body = getattr(self, "_eva_extra_body", None)
        if extra_body:
            create_params["extra_body"] = extra_body

        if self._settings.instructions:
            create_params["instructions"] = self._settings.instructions

        if self._settings.speed:
            create_params["speed"] = self._settings.speed

        async with self._client.audio.speech.with_streaming_response.create(**create_params) as r:
            if r.status_code != 200:
                error = await r.text()
                logger.error(f"{self} error getting audio (status: {r.status_code}, error: {error})")
                yield ErrorFrame(error=f"Error getting audio (status: {r.status_code}, error: {error})")
                return

            await self.start_tts_usage_metrics(text)

            CHUNK_SIZE = self.chunk_size

            yield TTSStartedFrame(context_id=context_id)
            async for chunk in r.iter_bytes(CHUNK_SIZE):
                if len(chunk) > 0:
                    await self.stop_ttfb_metrics()
                    frame = TTSAudioRawFrame(chunk, self.sample_rate, 1, context_id=context_id)
                    yield frame
            yield TTSStoppedFrame(context_id=context_id)
    except BadRequestError as e:
        yield ErrorFrame(error=f"Unknown error occurred: {e}")


async def override_run_tts_voxtral(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
    """Override OpenAITTSService.run_tts for Voxtral served via vLLM-omni.

    vLLM-omni's /v1/audio/speech ignores Chatterbox-style streaming knobs and
    instead uses a top-level ``stream: true`` flag (with response_format pcm/wav)
    to emit PCM chunks as they are decoded. ``speed`` is rejected when streaming.
    """
    logger.debug(f"{self}: Generating TTS [{text}], model {self._settings.model}")
    try:
        await self.start_ttfb_metrics()

        create_params = {
            "input": text,
            "model": self._settings.model,
            "voice": self._settings.voice,
            "response_format": "pcm",
            "extra_body": {
                "stream": True,
            },
        }

        if self._settings.instructions:
            create_params["instructions"] = self._settings.instructions

        async with self._client.audio.speech.with_streaming_response.create(**create_params) as r:
            if r.status_code != 200:
                error = await r.text()
                logger.error(f"{self} error getting audio (status: {r.status_code}, error: {error})")
                yield ErrorFrame(error=f"Error getting audio (status: {r.status_code}, error: {error})")
                return

            await self.start_tts_usage_metrics(text)

            CHUNK_SIZE = self.chunk_size

            yield TTSStartedFrame(context_id=context_id)
            async for chunk in r.iter_bytes(CHUNK_SIZE):
                if len(chunk) > 0:
                    await self.stop_ttfb_metrics()
                    frame = TTSAudioRawFrame(chunk, self.sample_rate, 1, context_id=context_id)
                    yield frame
            yield TTSStoppedFrame(context_id=context_id)
    except BadRequestError as e:
        yield ErrorFrame(error=f"Unknown error occurred: {e}")


async def override__connect(self):
    # Allow connections to azure / other providers using a base_url
    try:
        if self._websocket:
            # Here we assume that if we have a websocket, we are connected. We
            # handle disconnections in the send/recv code paths.
            return

        logger.info(f"Connecting to {self.base_url}")
        self._websocket = await websocket_connect(
            uri=self.base_url,
            additional_headers={
                "api-key": self.api_key,
            },
        )
        self._receive_task = self.create_task(self._receive_task_handler())
    except Exception as e:
        await self.push_error(error_msg=f"initialization error: {e}", exception=e)
        self._websocket = None


class _LegacyEventRemappingWebSocket:
    """Proxy around a websockets client connection to support Apriel Voice.

    Patches Apriel's event schema to match pipecat's stricter GA event schema before
    pipecat's parser sees them.

    Fixes applied:
      1. Apriel speaks the older "conversation.item.created" event name
         (fields identical to the GA "conversation.item.added"/
         "conversation.item.done" pair: `previous_item_id` + `item`), which
         pipecat's OpenAIRealtimeLLMService doesn't recognize and raises on.
         Remapped to "added" rather than "done" since that's where the
         actual state-tracking logic (function-call tracking,
         LLMFullResponseStartFrame) lives; Apriel only ever sends one event
         per item, so there's no separate "done" to also forward.
      2. Apriel omits `response.status_details` on "response.created" /
         "response.done" events. Pipecat's `Response` model types it as
         `Any` with no default, so it's required-but-nullable -- filled in
         with None when absent.
      3. Apriel's `response.usage` omits the nested `input_token_details` /
         `output_token_details` objects (only sends the top-level
         input/output/total token counts). Pipecat's `Usage` model requires
         both -- filled in with an empty dict (all of `TokenDetails`'s own
         fields default) when absent.
      4. Apriel emits event types pipecat's schema has no model for at all
         (e.g. "output_audio_buffer.cleared" -- not in
         `events._server_event_types`, not a legacy-name issue). These are
         dropped rather than forwarded.
      5. Apriel doesn't reliably emit a "conversation.item.added" (or legacy
         "conversation.item.created") event carrying `name` for function_call
         items before sending "response.function_call_arguments.done" --
         pipecat's `_handle_evt_function_call_arguments_done` looks the call
         up in `_pending_function_calls` (populated only by that item-added
         event) purely by `call_id` and silently no-ops if it's missing,
         which hangs the conversation (no tool call, no fallback response).
         Apriel does inline the function `name` directly on the .done event
         itself (an extra field pipecat's strict schema ignores). When seen,
         a synthetic "conversation.item.added" is inserted just before the
         real .done event so pipecat's own tracking populates in time.

    Any of the above previously raised inside `parse_server_event`, which
    `_receive_task_handler` doesn't catch -- the exception kills that task
    outright, silently dropping the connection for the rest of the
    conversation (no crash, just no more responses).
    """

    _TYPE_REMAP = {"conversation.item.created": "conversation.item.added"}

    def __init__(self, websocket):
        self._websocket = websocket

    async def __aiter__(self):
        # ClientConnection.__aiter__ is itself an async generator (not a
        # method returning `self`), so drive iteration through `async for`
        # rather than calling `.__anext__()` directly on the raw connection.
        async for message in self._websocket:
            for out_message in self._process(message):
                yield out_message

    async def recv(self, *args, **kwargs):
        message = await self._websocket.recv(*args, **kwargs)
        out_messages = self._process(message)
        return out_messages[0] if out_messages else None

    def _process(self, message):
        """Return the list of messages to forward for one incoming raw message."""
        if isinstance(message, (bytes, bytearray)):
            return [message]
        try:
            data = json.loads(message)
        except (TypeError, ValueError):
            return [message]

        out = []
        if data.get("type") == "response.function_call_arguments.done" and data.get("name"):
            synthetic_item = {
                "type": "function_call",
                "status": "in_progress",
                "call_id": data["call_id"],
                "name": data["name"],
            }
            out.append(
                json.dumps(
                    {
                        "type": "conversation.item.added",
                        "previous_item_id": None,
                        "item": synthetic_item,
                        "event_id": f"{data.get('event_id', data['call_id'])}-synthetic-item-added",
                    }
                )
            )

        changed = False
        new_type = self._TYPE_REMAP.get(data.get("type"))
        if new_type:
            data["type"] = new_type
            changed = True

        response = data.get("response")
        if isinstance(response, dict):
            if "status_details" not in response:
                response["status_details"] = None
                changed = True
            usage = response.get("usage")
            if isinstance(usage, dict):
                for details_key in ("input_token_details", "output_token_details"):
                    if details_key not in usage:
                        usage[details_key] = {}
                        changed = True

        if data.get("type") not in openai_realtime_events._server_event_types:
            logger.debug(f"Dropping realtime server event unsupported by pipecat: {data.get('type')}")
            return out

        out.append(json.dumps(data) if changed else message)
        return out

    def __getattr__(self, name):
        return getattr(self._websocket, name)


async def override__connect_with_extra_kwargs(self):
    """Connect using extra websocket kwargs stashed on the instance as `_eva_websocket_connect_kwargs`.

    Used for realtime endpoints that need extra websocket options on top of
    the default Bearer-token auth: a WS subprotocol token (e.g. Apriel, in
    addition to -- not instead of -- the Authorization header; matches what
    the OpenAI SDK's own `_connect_ws` sends), and/or a `server_hostname`
    override for hostnames with underscores that break TLS SNI/hostname
    verification. Also wraps the connection in `_LegacyEventRemappingWebSocket`
    to bridge the legacy/GA Realtime event-name mismatch.
    """
    try:
        if self._websocket:
            return

        logger.info(f"Connecting to {self.base_url}")
        connect_kwargs = dict(self._eva_websocket_connect_kwargs)
        connect_kwargs["additional_headers"] = {
            "Authorization": f"Bearer {self.api_key}",
            **connect_kwargs.get("additional_headers", {}),
        }
        websocket = await websocket_connect(
            uri=self.base_url,
            **connect_kwargs,
        )
        self._websocket = _LegacyEventRemappingWebSocket(websocket)
        self._receive_task = self.create_task(self._receive_task_handler())
    except Exception as e:
        await self.push_error(error_msg=f"initialization error: {e}", exception=e)
        self._websocket = None


async def override__send_client_event_strip_response_overrides(self, event):
    """Strip per-response overrides from outgoing response.create events.

    Pipecat's OpenAIRealtimeLLMService.run_llm() sends `response.create` with
    an inline `response.output_modalities` override on every turn. Apriel
    rejects any per-response override ("unsupported_response_overrides" --
    apply instructions/tools/modalities/generation params via session.update
    before response.create instead), so send a bare response.create, matching
    what the eval harness does (`conn.response.create()` with no args).
    """
    if getattr(event, "type", None) == "response.create" and getattr(event, "response", None) is not None:
        event = type(event)()
    await self._ws_send(event.model_dump(exclude_none=True))


# Unicode to ASCII replacements for TTS
_TTS_CHAR_MAP = str.maketrans(
    {
        "\u2011": "-",  # Non-breaking hyphen
        "\u2010": "-",  # Hyphen
        "\u2012": "-",  # Figure dash
        "\u2013": "-",  # En dash
        "\u2014": "-",  # Em dash
        "\u2015": "-",  # Horizontal bar
        "\u2018": "'",  # Left single quote
        "\u2019": "'",  # Right single quote
        "\u201c": '"',  # Left double quote
        "\u201d": '"',  # Right double quote
        "\u2026": "...",  # Ellipsis
        "\u00a0": " ",  # Non-breaking space
        "\u202f": " ",  # Narrow no-break space
    }
)


class ASCIITextFilter(BaseTextFilter):
    """Normalize non-ASCII characters for TTS, replacing common Unicode with ASCII equivalents."""

    async def filter(self, text: str) -> str:
        # Replace common Unicode with ASCII equivalents
        text = text.translate(_TTS_CHAR_MAP)
        # Remove any remaining non-ASCII
        return "".join(c for c in text if c.isascii())
