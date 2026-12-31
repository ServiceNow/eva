"""Tests for assistant/pipeline/services.py — service factory functions."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from eva.assistant.pipeline.services import (
    ASCIITextFilter,
    _resolve_url,
    create_stt_service,
    create_tts_service,
    update_stt_agent_context,
)


class TestResolveUrl:
    def test_single_url_returns_it_without_incrementing(self):
        url, counter = _resolve_url({"url": "https://example.com"}, 0)
        assert url == "https://example.com"
        assert counter == 0

    def test_round_robin_cycles_through_urls(self):
        params = {"urls": ["https://a.com", "https://b.com", "https://c.com"]}

        url0, c0 = _resolve_url(params, 0)
        url1, c1 = _resolve_url(params, c0)
        url2, c2 = _resolve_url(params, c1)
        url3, c3 = _resolve_url(params, c2)  # wraps

        assert [url0, url1, url2, url3] == ["https://a.com", "https://b.com", "https://c.com", "https://a.com"]
        assert c3 == 4

    def test_empty_urls_list_falls_back_to_url(self):
        url, counter = _resolve_url({"urls": [], "url": "https://fallback.com"}, 0)
        assert url == "https://fallback.com"
        assert counter == 0

    def test_no_url_or_urls_returns_none(self):
        url, counter = _resolve_url({}, 5)
        assert url is None
        assert counter == 5

    def test_non_list_urls_falls_back(self):
        """Urls must be a list to trigger round-robin."""
        url, _ = _resolve_url({"urls": "not-a-list", "url": "https://fb.com"}, 0)
        assert url == "https://fb.com"


class TestCreateSttService:
    def test_none_disables_stt(self):
        assert create_stt_service(None) is None

    def test_unknown_model_raises_with_available_list(self):
        with pytest.raises(ValueError, match="Available:.*deepgram"):
            create_stt_service("nonexistent_provider", params={"api_key": "k"})

    def test_assemblyai_service_created(self):
        svc = create_stt_service("assemblyai", params={"api_key": "k", "model": "universal-3-5-pro"})
        assert "AssemblyAI" in type(svc).__name__
        assert svc._settings.model == "universal-3-5-pro"

    def test_assemblyai_forwards_optional_settings(self):
        svc = create_stt_service(
            "assemblyai",
            params={
                "api_key": "k",
                "model": "universal-3-5-pro",
                "vad_threshold": 0.1,
                "min_turn_silence": 100,
                "max_turn_silence": 100,
            },
        )
        assert svc._settings.vad_threshold == 0.1
        assert svc._settings.min_turn_silence == 100
        assert svc._settings.max_turn_silence == 100

    def test_assemblyai_vad_force_turn_endpoint_defaults_true(self):
        """Constructor arg (not a Settings field) — defaults to pipecat-mode (True)."""
        svc = create_stt_service("assemblyai", params={"api_key": "k", "model": "universal-3-5-pro"})
        assert svc._vad_force_turn_endpoint is True

    def test_assemblyai_vad_force_turn_endpoint_overridable(self):
        svc = create_stt_service(
            "assemblyai",
            params={"api_key": "k", "model": "universal-3-5-pro", "vad_force_turn_endpoint": False},
        )
        assert svc._vad_force_turn_endpoint is False

    def test_assemblyai_forwards_context_carryover_settings(self):
        """Conversation-context carryover settings (pipecat >= 1.4.0) forward through."""
        svc = create_stt_service(
            "assemblyai",
            params={
                "api_key": "k",
                "model": "universal-3-5-pro",
                "agent_context": "Booking confirmed for flight AA123.",
                "previous_context_n_turns": 0,
            },
        )
        assert svc._settings.agent_context == "Booking confirmed for flight AA123."
        assert svc._settings.previous_context_n_turns == 0

    def test_assemblyai_ignores_unspecified_settings(self):
        """Keys absent from params must not be forwarded, so library defaults apply."""
        svc = create_stt_service("assemblyai", params={"api_key": "k", "model": "universal-3-5-pro"})
        assert svc._settings.vad_threshold is None

    def test_krisp_requires_api_key(self):
        with pytest.raises(ValueError, match="api_key"):
            create_stt_service("krisp", params={})

    def test_krisp_language_hints_default_to_language_code(self):
        svc = create_stt_service("krisp", params={"api_key": "k"}, language_code="fr-FR")
        assert svc._language_hints == ["fr"]

    def test_krisp_unsupported_language_has_no_hints(self):
        svc = create_stt_service("krisp", params={"api_key": "k"}, language_code="ja-JP")
        assert svc._language_hints is None

    def test_krisp_explicit_hints_and_passthrough(self):
        svc = create_stt_service(
            "krisp",
            params={"api_key": "k", "language_hints": ["de"], "vocabulary": ["EVA"], "usage_type": "custom"},
        )
        assert svc._language_hints == ["de"]
        assert svc._vocabulary == ["EVA"]
        assert svc._usage_type == "custom"

    def test_nvidia_requires_url(self):
        with pytest.raises(ValueError, match="url required"):
            create_stt_service("nvidia", params={"api_key": "k"})

    def test_nvidia_baseten_requires_url(self):
        with pytest.raises(ValueError, match="url required"):
            create_stt_service("nvidia-baseten", params={"api_key": "k"})

    def test_deepgram_returns_deepgram_service(self):
        svc = create_stt_service("deepgram", params={"api_key": "k", "model": "nova-2"})
        assert "Deepgram" in type(svc).__name__
        assert "Flux" not in type(svc).__name__

    def test_deepgram_defaults_interim_results_true(self):
        svc = create_stt_service("deepgram", params={"api_key": "k", "model": "nova-2"})
        assert svc._settings.interim_results is True

    def test_deepgram_forwards_optional_settings(self):
        svc = create_stt_service(
            "deepgram",
            params={"api_key": "k", "model": "nova-2", "diarize": True, "interim_results": False},
        )
        assert svc._settings.diarize is True
        assert svc._settings.interim_results is False  # Explicit override wins over the EVA default

    def test_deepgram_flux_returns_flux_variant(self):
        svc = create_stt_service("deepgram-flux", params={"api_key": "k", "model": "nova-3"})
        assert "Flux" in type(svc).__name__

    def test_elevenlabs_forwards_vad_settings(self):
        svc = create_stt_service(
            "elevenlabs",
            params={"api_key": "k", "model": "scribe_v1", "vad_threshold": 0.2},
        )
        assert svc._settings.vad_threshold == 0.2

    def test_openai_service_respects_custom_model(self):
        svc = create_stt_service("openai", params={"api_key": "k", "model": "whisper-2"})
        assert svc._settings.model == "whisper-2"

    def test_xai_stt_defaults_and_forwards(self):
        svc = create_stt_service("xai", params={"api_key": "k", "model": "grok", "diarize": True, "endpointing": 42})
        assert svc._settings.diarize is True
        assert svc._settings.endpointing == 42  # Explicit override wins over the Eva default
        assert svc._settings.interim_results is True  # EVA default preserved

    def test_smallest_returns_smallest_service(self):
        svc = create_stt_service("smallest", params={"api_key": "k", "model": "pulse"})
        assert "Smallest" in type(svc).__name__
        assert svc._settings.model == "pulse"

    def test_smallest_forwards_optional_settings(self):
        svc = create_stt_service(
            "smallest",
            params={"api_key": "k", "model": "pulse", "word_timestamps": True, "diarize": True},
        )
        assert svc._settings.word_timestamps is True
        assert svc._settings.diarize is True

    def test_soniox_returns_soniox_service(self):
        svc = create_stt_service("soniox", params={"api_key": "k", "model": "stt-rt-v5"})
        assert "Soniox" in type(svc).__name__
        assert svc._settings.model == "stt-rt-v5"

    def test_soniox_forwards_optional_settings(self):
        svc = create_stt_service(
            "soniox",
            params={
                "api_key": "k",
                "model": "stt-rt-v5",
                "language_hints": ["en", "es"],
                "enable_speaker_diarization": True,
                "enable_language_identification": True,
            },
        )
        assert svc._settings.enable_speaker_diarization is True
        assert svc._settings.enable_language_identification is True
        assert {lang.value for lang in svc._settings.language_hints} == {"en", "es"}

    def test_cartesia_is_ink2_turns_service(self):
        svc = create_stt_service("cartesia", params={"api_key": "k", "model": "ink-2"})
        assert "Turns" in type(svc).__name__

    def test_cartesia_multilingual_is_ink_whisper(self):
        svc = create_stt_service("cartesia-multilingual", params={"api_key": "k", "model": "ink-whisper"})
        assert "Cartesia" in type(svc).__name__ and "Turns" not in type(svc).__name__

    def test_unknown_stt_error_lists_cartesia_multilingual_and_xai(self):
        with pytest.raises(ValueError, match="Unknown STT model") as exc:
            create_stt_service("bogus", params={"api_key": "k"})
        msg = str(exc.value)
        assert "cartesia-multilingual" in msg
        assert "xai" in msg


_CARTESIA_STT_PROVIDERS = [
    ("cartesia", {"api_key": "k", "model": "ink-2"}),
    ("cartesia-multilingual", {"api_key": "k", "model": "ink-whisper"}),
]


class TestCartesiaSttInputSampleRate:
    @pytest.mark.parametrize("provider,params", _CARTESIA_STT_PROVIDERS)
    def test_cartesia_stt_declares_16khz_input(self, provider, params):
        svc = create_stt_service(provider, params=params)
        assert svc._init_sample_rate == 16000

    def test_cartesia_caller_can_override_sample_rate(self):
        svc = create_stt_service("cartesia", params={"api_key": "k", "model": "ink-2", "sample_rate": 8000})
        assert svc._init_sample_rate == 8000


class TestUpdateSttAgentContext:
    """Conversation-context carryover hook (AssemblyAI Universal-3 Pro)."""

    async def test_forwards_text_when_supported(self):
        stt = MagicMock()
        stt.update_agent_context = AsyncMock()
        await update_stt_agent_context(stt, "The agent's latest reply.")
        stt.update_agent_context.assert_awaited_once_with("The agent's latest reply.")

    async def test_noop_when_capability_absent(self):
        """STT services without the method (Deepgram, Cartesia, …) are skipped silently."""
        stt = MagicMock(spec=[])  # no attributes → getattr returns None
        await update_stt_agent_context(stt, "ignored")  # must not raise

    async def test_noop_for_empty_text(self):
        stt = MagicMock()
        stt.update_agent_context = AsyncMock()
        await update_stt_agent_context(stt, "")
        stt.update_agent_context.assert_not_awaited()

    async def test_noop_for_none_stt(self):
        await update_stt_agent_context(None, "anything")  # must not raise


class TestCreateTtsService:
    def test_none_disables_tts(self):
        assert create_tts_service(None) is None

    def test_unknown_model_raises_with_available_list(self):
        with pytest.raises(ValueError, match="Available:.*cartesia"):
            create_tts_service("nonexistent_provider", params={"api_key": "k"})

    def test_nvidia_baseten_requires_api_key_and_url(self):
        with pytest.raises(ValueError, match="url required"):
            create_tts_service("nvidia-baseten", params={"api_key": "k"})

    def test_gemini_unavailable_gives_clear_error(self):
        import eva.assistant.pipeline.services as svc_mod

        orig = svc_mod.GEMINI_AVAILABLE
        try:
            svc_mod.GEMINI_AVAILABLE = False
            with pytest.raises(ValueError, match="Gemini services are unavailable"):
                create_tts_service("gemini", params={"api_key": "k"})
        finally:
            svc_mod.GEMINI_AVAILABLE = orig

    def test_cartesia_returns_cartesia_service(self):
        svc = create_tts_service("cartesia", params={"api_key": "k", "model": "sonic"})
        assert "Cartesia" in type(svc).__name__

    def test_cartesia_forwards_optional_settings_and_voice_id(self):
        svc = create_tts_service(
            "cartesia",
            params={"api_key": "k", "model": "sonic", "voice_id": "my-voice", "pronunciation_dict_id": "dict-1"},
        )
        assert svc._settings.voice == "my-voice"  # Mapped from EVA's voice_id key
        assert svc._settings.pronunciation_dict_id == "dict-1"

    def test_elevenlabs_returns_elevenlabs_service(self):
        svc = create_tts_service("elevenlabs", params={"api_key": "k", "model": "eleven_turbo_v2"})
        assert "ElevenLabs" in type(svc).__name__

    def test_elevenlabs_forwards_voice_tuning(self):
        svc = create_tts_service(
            "elevenlabs",
            params={"api_key": "k", "model": "eleven_turbo_v2", "voice_id": "v1", "stability": 0.7, "speed": 1.1},
        )
        assert svc._settings.voice == "v1"  # Mapped from EVA's voice_id key
        assert svc._settings.stability == 0.7
        assert svc._settings.speed == 1.1

    def test_smallest_returns_smallest_service(self):
        svc = create_tts_service("smallest", params={"api_key": "k", "model": "lightning_v3.1"})
        assert "Smallest" in type(svc).__name__

    def test_smallest_forwards_voice_id_and_speed(self):
        svc = create_tts_service(
            "smallest",
            params={"api_key": "k", "model": "lightning_v3.1", "voice_id": "sophia", "speed": 1.2},
        )
        assert svc._settings.voice == "sophia"
        assert svc._settings.speed == 1.2

    def test_smallest_defaults_voice_per_model_when_unset(self):
        """Omitting voice_id must not override pipecat's per-model default voice."""
        svc = create_tts_service("smallest", params={"api_key": "k", "model": "lightning_v3.1_pro"})
        assert svc._settings.voice == "meher"

    def test_soniox_returns_soniox_service(self):
        svc = create_tts_service("soniox", params={"api_key": "k", "model": "tts-rt-v1"})
        assert "Soniox" in type(svc).__name__

    def test_soniox_forwards_voice(self):
        svc = create_tts_service(
            "soniox",
            params={"api_key": "k", "model": "tts-rt-v1", "voice": "Sarah"},
        )
        assert svc._settings.voice == "Sarah"

    def test_soniox_defaults_voice_when_unset(self):
        svc = create_tts_service("soniox", params={"api_key": "k", "model": "tts-rt-v1"})
        assert svc._settings.voice == "Bryce"

    def test_deepgram_returns_deepgram_service(self):
        svc = create_tts_service("deepgram", params={"api_key": "k", "model": "aura-2-helena-en"})
        assert "Deepgram" in type(svc).__name__
        assert "Flux" not in type(svc).__name__
        assert svc._settings.voice == "aura-2-helena-en"

    def test_deepgram_flux_returns_flux_variant(self):
        svc = create_tts_service("deepgram-flux", params={"api_key": "k", "voice": "flux-haley-en"})
        assert "Flux" in type(svc).__name__
        assert svc._settings.voice == "flux-haley-en"

    def test_deepgram_flux_defaults_voice_when_unset(self):
        svc = create_tts_service("deepgram-flux", params={"api_key": "k"})
        assert svc._settings.voice == "flux-alexis-en"

    def test_openai_respects_voice_param(self):
        svc = create_tts_service("openai", params={"api_key": "k", "model": "tts-1", "voice": "nova"})
        assert svc._settings.voice == "nova"

    def test_openai_azure_url_uses_azure_client(self):
        svc = create_tts_service(
            "openai",
            params={"api_key": "k", "model": "tts-1", "url": "https://my-azure.openai.com/tts"},
        )
        # Azure URL should trigger AsyncAzureOpenAI client
        assert "Azure" in type(svc._client).__name__


class TestCreateRealtimeLlmService:
    def test_unknown_model_raises(self):
        from eva.assistant.pipeline.services import create_realtime_llm_service

        agent = MagicMock()
        agent.description = "Test"
        agent.instructions = "Test"
        agent.build_tools_for_realtime.return_value = None

        with pytest.raises(ValueError, match="Unknown realtime model.*Available:"):
            create_realtime_llm_service("unknown-model", agent=agent)

    @staticmethod
    def _agent_with_tool():
        agent = MagicMock()
        agent.description = "Test"
        agent.instructions = "Test"
        agent.build_tools_for_realtime.return_value = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a booking",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            }
        ]
        return agent

    def test_rime_passes_eva_tools_to_prism(self):
        from eva.assistant.pipeline.services import EvaRimeRealtimeLLMService, create_realtime_llm_service

        svc = create_realtime_llm_service("rime", {"api_key": "k", "model": "prism"}, agent=self._agent_with_tool())

        assert isinstance(svc, EvaRimeRealtimeLLMService)
        assert [t.name for t in svc._settings.tools.standard_tools] == ["lookup"]

    @pytest.mark.asyncio
    async def test_rime_cleanup_closes_owned_client(self):
        from eva.assistant.pipeline.services import create_realtime_llm_service

        svc = create_realtime_llm_service("rime", {"api_key": "k", "model": "prism"}, agent=self._agent_with_tool())
        svc._eva_rime_client.close = AsyncMock()

        await svc.cleanup()

        svc._eva_rime_client.close.assert_awaited_once()


class TestASCIITextFilter:
    @pytest.mark.asyncio
    async def test_smart_quotes_and_dashes_normalized(self):
        filt = ASCIITextFilter()
        text = "\u201cHello\u201d \u2014 world\u2026"
        result = await filt.filter(text)
        assert result == '"Hello" - world...'

    @pytest.mark.asyncio
    async def test_unmapped_non_ascii_removed(self):
        filt = ASCIITextFilter()
        # é (U+00E9) is not in the char map → stripped
        assert await filt.filter("café") == "caf"

    @pytest.mark.asyncio
    async def test_pure_ascii_unchanged(self):
        filt = ASCIITextFilter()
        text = "Hello, world! 123 #$%"
        assert await filt.filter(text) == text

    @pytest.mark.asyncio
    async def test_non_breaking_spaces_become_regular_spaces(self):
        filt = ASCIITextFilter()
        # Both U+00A0 and U+202F should become regular space
        assert await filt.filter("A\u00a0B\u202fC") == "A B C"

    @pytest.mark.asyncio
    async def test_all_dash_variants_become_hyphen(self):
        filt = ASCIITextFilter()
        dashes = "\u2010\u2011\u2012\u2013\u2014\u2015"
        assert await filt.filter(dashes) == "------"
