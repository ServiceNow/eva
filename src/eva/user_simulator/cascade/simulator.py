"""Cascade (STT -> LLM -> TTS) implementation of the EVA simulated caller.

The STT's final transcripts build the caller's turn history. While the agent speaks, barge-in
decisions and barge-in replies hear the agent's line as audio, so they never wait on or read a
partial transcript.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from contextlib import aclosing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eva.assistant.services.llm import LiteLLMClient
from eva.models.config import PERSONA_GENDER, CascadeSimulatorConfig, PerturbationConfig, gender_word
from eva.models.results import BackChannel
from eva.user_simulator.audio_bridge import BotToBotAudioBridge
from eva.user_simulator.base import AbstractUserSimulator
from eva.user_simulator.cascade.barge_in import BargeIn, pcm_ms
from eva.user_simulator.cascade.interruptor import DecisionsInterruptor
from eva.user_simulator.cascade.line_audio import LineAudio
from eva.user_simulator.cascade.phrase_cache import OPENER_SOUND, PhraseCache
from eva.user_simulator.cascade.realtime_reply import RealtimeReplier, TurnSession
from eva.user_simulator.cascade.stt import INPUT_SAMPLE_RATE, create_caller_stt
from eva.user_simulator.cascade.tts import CALLER_SPEED, TTS_SAMPLE_RATE, CartesiaTTS
from eva.utils.logging import get_logger
from eva.utils.prompt_manager import get_prompt_manager

logger = get_logger(__name__)

TURN_SETTLE_SECONDS = 1.0
"""Assistant silence required before the caller replies."""
TRANSCRIPT_WAIT_SECONDS = 10.0
"""How long after a commit to wait for the final transcript before failing the call.

A late final just delays the caller's reply (or, for a barge-in, the interrupted line reaching
history), so this is a guard against a final that never arrives, not a latency budget. It is
generous so a slow STT final or an event-loop stall under concurrency does not fail the call.
Finals usually arrive within a few hundred ms; only a stalled final costs this wait."""
INACTIVITY_TIMEOUT_SECONDS = 120.0
"""Assistant silence that ends the call, matching ElevenLabsUserSimulator's 12 keep-alives."""
PLAYBACK_DRAIN_SECONDS = 15.0
FINAL_FLUSH_SECONDS = 4.0
POLL_SECONDS = 0.05

MIN_SPEECH_SECONDS = 0.1
"""Speech-level agent audio (see ``LineAudio.speech_seconds``) shorter than any word. An untranscribed line with
less than this said nothing audible, so the caller keeps listening instead of asking for a repeat."""

MAX_UNTRANSCRIBED_IN_A_ROW = 2
"""Agent lines in a row the caller could not transcribe before the call fails: one is a bad line,
repeated ones mean the caller cannot hear the agent, and the conversation would not be a fair test."""

INAUDIBLE = "[inaudible]"
"""Stands in for an agent line the caller heard but could not transcribe."""
INAUDIBLE_NOTE = f"""The agent just said something you could not make out ({INAUDIBLE} above). \
Ask them briefly to repeat it, the way a caller on a bad line would."""

ASSISTANT_AUDIO_TICK_S = 0.02
"""Bridge input tick: the agent's audio reaches the line audio (and the barge-in reply's session) this often, as
it arrives, so a barge-in hears the line up to the moment it fires."""

STT_SEND_BYTES = int(0.25 * INPUT_SAMPLE_RATE)
"""The STT is sent the agent's audio 250ms at a time: it only produces finals for history, so the 20ms ticks
would only multiply its sends. What is batched is sent before each commit."""

REALTIME_OPEN_LEAD_SECONDS = 1.0
"""A line's barge-in reply session opens this long before the line could first be interrupted
(``interruption_min_seconds``), so lines too short to interrupt never open one."""

DECISION_AUDIO_SECONDS = 60.0
"""Most recent part of the agent's line a decision hears. Decision latency grows with the audio (8kHz
mu-law: median ~0.5s for 30s, ~0.8s for 60s, ~1.2s for 90s), and a slow decision does not fire
(interruption_max_decision_ms); the barge-in reply still hears the whole line."""

PAUSE_CHECK_SECONDS = 0.05
"""With pause-paced decisions, how often the watch checks the line for a pause between polls (the line
audio grows every 20ms bridge tick)."""

SOUND_PLAY_MARGIN_SECONDS = 0.5
"""Slack past a sound's own length before giving up on it: one that never finishes means the send
loop has stopped, and the caller counts as speaking (blocking barge-ins and turns) until it is given up."""
SOUND_MIN_PROBABILITY = 0.2
"""No sound plays while its chance is below this."""
SOUND_MAX_PROBABILITY = 0.5
"""Where a sound's chance stops climbing."""

BARGE_IN_NOTE = """The agent is still speaking: the audio above is their line so far, cut off where you stopped \
listening. You are cutting them off now, and you have ALREADY said "{opener}" out loud. Write only \
the words that come right after it, picking up mid-sentence. Do not repeat "{opener}" or say anything \
like it: no apology, no "wait", and no other interjection or filler to get their attention, in any \
language. Start directly with what you need to say in the language of the conversation.

You are still the caller, never the agent: say only what the caller needs to correct or ask, in a sentence \
or two. Do not finish, repeat or summarize the agent's cut-off line (their code, number, list or \
sentence), and do not take over the agent's job of explaining, summarizing or confirming. Reply with \
the words to say only, as plain text."""


@dataclass
class Sound:
    """A sound-bank sound the caller can play over the agent's line (see ``_due_sound``)."""

    name: str
    cache: PhraseCache
    heard_seconds: float = 0.0
    """Seconds of agent speech heard since it last played (or since the call began)."""


_FENCE = re.compile(r"^```[a-z]*\s*|\s*```$", re.MULTILINE)

END_CALL_DESCRIPTION = """Use this to end the phone call and hang up.

Call this function when it is time to end the call and one of the following is true:
1. The agent has confirmed your request is resolved and all steps are completed.
2. The agent has initiated a transfer to a live agent.
3. The agent has been unable to make progress for at least 5 consecutive turns.
4. The agent says goodbye or indicates the conversation is over.
5. The agent indicates that the remainder of your request cannot be fulfilled.
6. The assistant reports an unrecoverable processing error.

Only once one of these is true, say a brief goodbye and call this tool in that same response.
Your goodbye is spoken in full before the call hangs up, so do not wait for another turn to call it.

That same-response rule is only for goodbyes. Never call this tool in a response that gives the
agent data, an identifier, an approval to proceed, a transfer request, or any other information,
or that asks the agent anything: that response needs the agent's reply first. A response that
calls this tool contains only your goodbye."""
"""Written for the cascade, not shared with OpenAI Realtime: the caller hangs up in the goodbye turn
itself, since the cascade speaks a response's text before acting on its end_call, and waiting for a
later turn stalls when the agent doesn't answer the goodbye."""

END_CALL_TOOL = {
    "type": "function",
    "function": {
        "name": "end_call",
        "description": END_CALL_DESCRIPTION,
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


KEEP_LISTENING_DESCRIPTION = """Use this instead of replying when the agent has not finished its turn.

Agents pause mid-turn while they look something up, so what you heard may be only a first part: a
filler like "Let me check that", "One moment", or "I'll look that up", or an announcement of what
they are about to do. A caller waits through those in silence. Call this tool, with no text, to keep
listening; the rest of the agent's turn will follow.

Never use it when the agent asked you a question, gave you a result, or said goodbye: those need
your reply."""

KEEP_LISTENING_TOOL = {
    "type": "function",
    "function": {
        "name": "keep_listening",
        "description": KEEP_LISTENING_DESCRIPTION,
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

MAX_KEEP_LISTENING_IN_A_ROW = 2
"""After this many silent waits the tool is withheld, so a caller that keeps waiting still answers
rather than stalling the call until the inactivity timeout."""


def extract_turn(message: Any) -> tuple[str, bool]:
    """Read (utterance, end_call) from LiteLLMClient output: a bare str, or a message with tool calls."""
    if isinstance(message, str):
        return _FENCE.sub("", message).strip(), False
    content = getattr(message, "content", None) or ""
    calls = getattr(message, "tool_calls", None) or []
    end_call = any(getattr(call.function, "name", "") == "end_call" for call in calls)
    return _FENCE.sub("", content).strip(), end_call


def calls_tool(message: Any, name: str) -> bool:
    """Whether a LiteLLMClient message called the tool ``name``."""
    return any(getattr(call.function, "name", "") == name for call in getattr(message, "tool_calls", None) or [])


class CascadeUserSimulator(AbstractUserSimulator):
    """Simulated caller built from independently chosen streaming STT, LLM, and TTS models."""

    def __init__(
        self,
        current_date_time: str,
        persona_config: dict,
        goal: dict,
        server_url: str,
        output_dir: Path,
        agent_id: str,
        timeout: int = 600,
        perturbation_config: PerturbationConfig | None = None,
        language: str = "en",
        *,
        simulator_config: CascadeSimulatorConfig,
    ) -> None:
        super().__init__(
            current_date_time=current_date_time,
            persona_config=persona_config,
            goal=goal,
            server_url=server_url,
            output_dir=output_dir,
            agent_id=agent_id,
            timeout=timeout,
            perturbation_config=perturbation_config,
            language=language,
            provider="cascade",
        )
        if perturbation_config and perturbation_config.accent is not None:
            raise ValueError("Cascade caller does not support ElevenLabs-specific accent variants")
        self.simulator_config = simulator_config
        self._stt = create_caller_stt(
            simulator_config.stt, simulator_config.stt_model, language=language, domain=agent_id.removeprefix("agent_")
        )
        self._tts = CartesiaTTS(simulator_config.tts_model, language=language)
        self._llm = LiteLLMClient(model=simulator_config.model)
        open_after = max(0.0, simulator_config.interruption_min_seconds - REALTIME_OPEN_LEAD_SECONDS)
        self._replier = (
            RealtimeReplier(
                simulator_config.barge_in_model,
                self._messages,
                lambda: not self._turn_active and self._barge_in_possible() and self._line_audio.seconds >= open_after,
                warm_cache=simulator_config.interruption_caching,
            )
            if simulator_config.interruptions
            else None
        )
        """Writes barge-in replies from a Realtime session that hears each agent line as it is spoken."""
        # None is a commit marker: commit the STT segment once the audio queued ahead of it is sent.
        self._assistant_audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._commit_after_next_chunk = False
        self._line_audio = LineAudio()
        """The agent's line since the caller last spoke, which decisions and barge-in replies hear."""
        self._hearing_line = False
        """A barge-in is waiting on the interrupted line's final; no pause commit may close another segment
        meanwhile, or its text would be taken with the interrupted line."""
        self._history: list[dict[str, str]] = []
        self._system_prompt: str | None = None
        self._kept_listening = 0
        self._interruptor = (
            DecisionsInterruptor(
                simulator_config.interruption_model, history_turns=simulator_config.interruption_history_turns
            )
            if simulator_config.interruptions
            else None
        )
        self._next_poll_at: float | None = None
        """With pause-paced decisions, when the next regular poll is due (a pause can wake the watch before)."""
        self._paused_at_speech: int | None = None
        """The line's speech bytes at the last pause that woke the watch: one wake per pause."""
        gender = self.caller_gender
        self._opener_phrases = PhraseCache.from_bank(OPENER_SOUND, language, gender)
        self._sounds = [
            Sound(name, PhraseCache.from_bank(name, language, gender))
            for name in dict.fromkeys(simulator_config.back_channel)
        ]
        self._sound_playing = False
        """A sound is playing or about to: no other plays over it."""
        self._hung_up = False
        """The caller called end_call: it never speaks, decides or barges in again."""
        self._turn_active = False
        """A caller turn (regular or barge-in) is being generated or spoken; no new barge-in starts."""
        self._barge_in_count = 0
        """Barge-ins so far; a decision requested before the latest one is stale and never fires."""
        self._tails_recorded = 0
        """Talked-over tails of interrupted agent lines recorded so far (see ``_record_talked_over_tail``)."""
        self._caller_turns = 0
        """Caller replies so far (regular or barge-in): each one ends an agent turn."""
        self._agent_talked_over = False
        """Agent audio arrived while a caller utterance (not a sound) was playing; reset as that utterance ends."""
        self._stt_batch = bytearray()
        """Agent audio not yet sent to the STT (see ``STT_SEND_BYTES``)."""

    @property
    def caller_gender(self) -> str:
        return PERSONA_GENDER.get(self.persona_config.get("user_persona_id"), "F")

    @property
    def caller_voice(self) -> str:
        if self.caller_gender == "M":
            return self.simulator_config.male_voice
        return self.simulator_config.female_voice

    def _build_prompt(self) -> str:
        gender_instruction = get_prompt_manager().get_prompt(
            "user_simulator.gender_instruction", gender_word=gender_word(self.caller_gender)
        )
        return super()._build_prompt() + "\n\n" + gender_instruction

    async def run_conversation(self) -> str:
        try:
            await self._run_cascade_conversation()
        except Exception as exc:
            logger.error(f"Cascade caller simulation error: {exc}", exc_info=True)
            self._end_reason = "error"
            self.event_logger.log_error(str(exc))
            self.signal_conversation_ending("error")
        finally:
            # Logged last, after any error, so the final event carries the true end reason.
            self.event_logger.log_connection_state("session_ended", {"reason": self._end_reason})
            self.event_logger.save()
        return self._end_reason

    async def _run_cascade_conversation(self) -> None:
        self._audio_interface = BotToBotAudioBridge(
            websocket_uri=self.server_url,
            conversation_id=self.output_dir.name,
            record_callback=self._record_audio,
            event_logger=self.event_logger,
            conversation_done_callback=self._on_conversation_end,
            perturbator=self._perturbator,
            disconnect_reason="assistant_disconnect",
            input_chunk_duration=ASSISTANT_AUDIO_TICK_S,
            open_mic=bool(self._sounds),
        )
        tasks: list[asyncio.Task] = []
        try:
            # The TTS socket opens here, so the first line pays no handshake. Openers render at the barge-in
            # speed: callers speed up when they cut in.
            renders = [
                self._tts.connect(),
                *(sound.cache.render(self._tts, self.caller_voice) for sound in self._sounds),
            ]
            if self._interruptor is not None:
                renders.append(self._opener_phrases.render(self._tts, self.caller_voice, speed=CALLER_SPEED))
            await asyncio.gather(*renders)
            # Opened last, just before the agent's audio starts: Scribe closes a session that gets no audio for
            # a while, and the renders above took up to 36s with several calls starting together.
            await self._stt.start()
            await self._audio_interface.start_async()
            self._audio_interface.start(self._on_assistant_audio)
            self.event_logger.log_connection_state(
                "connected",
                {
                    "server_url": self.server_url,
                    "caller_provider": self.provider,
                    "caller_stt": f"{self.simulator_config.stt}/{self.simulator_config.stt_model}",
                    "caller_llm": self.simulator_config.model,
                    "caller_barge_in_llm": self.simulator_config.barge_in_model,
                    "caller_interruption_model": self.simulator_config.interruption_model,
                    "caller_tts": f"{self.simulator_config.tts}/{self.simulator_config.tts_model}",
                    "caller_voice": self.caller_voice,
                },
            )
            completion_task = asyncio.create_task(self._wait_for_conversation_end())
            tasks = [completion_task, asyncio.create_task(self._forward_assistant_audio())]
            tasks.append(asyncio.create_task(self._run_turns()))
            if self.simulator_config.interruptions or self._sounds:
                tasks.append(asyncio.create_task(self._watch_for_interruptions()))

            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if completion_task not in done and not self._conversation_done.is_set():
                finished = next(iter(done))
                # exception() raises CancelledError on a cancelled task, which would skip the error path below.
                error = None if finished.cancelled() else finished.exception()
                raise error or RuntimeError("Cascade caller task stopped unexpectedly")

            # Mark the bridge stopped, as ElevenLabs' end_session() does: an assistant that hangs up on
            # signal_conversation_ending (e.g. Cartesia) drops the socket during the flush below, and a
            # still-running bridge would report that as a disconnect mid-conversation.
            self._audio_interface.stop()
            # Allow final goodbye audio and transcripts to flush before closing.
            await asyncio.sleep(FINAL_FLUSH_SECONDS)
        except Exception:
            # Tell the assistant before teardown, as the base contract asks of every terminal path.
            self.signal_conversation_ending("error")
            raise
        finally:
            for task in tasks:
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
            await self._stt.stop()
            await self._tts.close()
            if self._interruptor is not None:
                await self._interruptor.close()
            if self._replier is not None:
                await self._replier.close()
            await self._audio_interface.stop_async()
            self._save_clean_user_audio(TTS_SAMPLE_RATE)

    async def _wait_for_conversation_end(self) -> None:
        try:
            await asyncio.wait_for(self._conversation_done.wait(), timeout=self.timeout)
        except TimeoutError:
            self.event_logger.log_event("timeout", {"duration": self.timeout})
            self._on_conversation_end("timeout")

    def _on_assistant_audio(self, mulaw_audio: bytes) -> None:
        # Forwarded unconditionally, silence included, so the caller keeps hearing while it speaks.
        if mulaw_audio:
            self._assistant_audio_queue.put_nowait(mulaw_audio)
            if self._commit_after_next_chunk:
                self._commit_after_next_chunk = False
                self._assistant_audio_queue.put_nowait(None)

    def _caller_speaking(self) -> bool:
        """A caller utterance (regular or barge-in) is playing; a back-channel sound is not one."""
        return self._audio_interface.is_caller_playing() and not self._sound_playing

    def _request_commit(self) -> None:
        """Commit once the next bridge chunk is forwarded.

        The bridge flags the assistant's audio as ended before it hands over the tick that holds
        the tail, so committing right away would cut the last word into the next segment.
        A request already waiting for that chunk covers this one too.
        """
        if self._commit_after_next_chunk:
            return
        self._commit_after_next_chunk = True
        self._stt.expect_commit()

    async def _forward_assistant_audio(self) -> None:
        while True:
            item = await self._assistant_audio_queue.get()
            if item is None:
                await self._flush_stt()
                await self._stt.commit()
            else:
                bridge = self._audio_interface
                if bridge is not None and bridge.is_assistant_playing() and self._caller_speaking():
                    self._agent_talked_over = True
                # The STT first: turn history must never wait on the barge-in reply's session.
                self._stt_batch += item
                if len(self._stt_batch) >= STT_SEND_BYTES:
                    await self._flush_stt()
                if self._line_audio.append(item) and self._replier is not None:
                    await self._replier.feed(item)

    async def _flush_stt(self) -> None:
        if self._stt_batch:
            batch = bytes(self._stt_batch)
            self._stt_batch.clear()
            await self._stt.send(batch)

    async def _run_turns(self) -> None:
        """Reply once the assistant's turn has settled; end the call if it goes quiet for too long."""
        loop = asyncio.get_running_loop()
        bridge = self._audio_interface
        assistant_spoke = False
        committed_at: float | None = None
        last_activity = loop.time()
        untranscribed = 0
        tails_recorded = self._tails_recorded
        speaking = False
        talked_over_starts: int | None = None
        """The bridge's agent-start count when a caller utterance ended over agent speech that had stopped."""

        while not self._conversation_done.is_set():
            await asyncio.sleep(POLL_SECONDS)
            now = loop.time()
            if speaking and not self._caller_speaking():
                # Agent speech the caller talked over, after which the agent stopped, is owed no reply: the
                # agent yielded and answers the caller next. Replying would talk over that answer too.
                stopped = self._agent_talked_over and not bridge.is_assistant_playing()
                talked_over_starts = bridge.assistant_audio_starts if stopped else None
                self._agent_talked_over = False
            speaking = self._caller_speaking()
            if self._tails_recorded != tails_recorded:
                # A barge-in answered what the assistant had said; wait for it to speak again.
                tails_recorded, assistant_spoke, committed_at, last_activity = self._tails_recorded, False, None, now
            if bridge.is_assistant_playing():
                assistant_spoke, committed_at, last_activity = True, None, now
                continue
            if bridge.is_caller_playing():
                last_activity = now
                continue
            if not assistant_spoke:
                if now - last_activity > INACTIVITY_TIMEOUT_SECONDS:
                    self._on_conversation_end("inactivity_timeout")
                    return
                continue

            # Commit each pause, so a mid-turn pause closes a segment and the rest accumulates.
            if committed_at is None:
                if self._hearing_line:
                    continue
                self._request_commit()
                committed_at = now
            # The caller starting to speak clears the bridge's end time, so a line the assistant finished
            # during the caller's turn settles from when this pause was first seen instead.
            ended_at = bridge.assistant_audio_ended_at or committed_at
            if now - ended_at < TURN_SETTLE_SECONDS:
                continue

            if self._turn_active:
                continue  # a barge-in is replying; this pause is part of it
            # Claimed before awaiting the transcript, so a barge-in decision landing meanwhile is discarded
            # rather than speaking over this turn.
            self._turn_active = True
            try:
                heard = await self._collect_heard_text(committed_at)
                speech_seconds = self._line_audio.speech_seconds
                self._end_line()
                assistant_spoke = False
                talked_over = talked_over_starts is not None and bridge.assistant_audio_starts == talked_over_starts
                talked_over_starts = None
                if talked_over:
                    self._record_talked_over_speech(heard, speech_seconds)
                    last_activity = loop.time()
                    continue
                if not heard and speech_seconds < MIN_SPEECH_SECONDS:
                    # Nothing audible was said: some agents send short bursts of near-silent audio (gpt-live, as
                    # a response starts or is cancelled), which the bridge counts as the agent speaking. A caller
                    # does not ask for a repeat of a click or a breath, and nothing goes into history.
                    self.event_logger.log_event("agent_non_speech_audio", {"speech_seconds": speech_seconds})
                    last_activity = loop.time()
                    continue
                if heard:
                    untranscribed = 0
                else:
                    # Staying silent would stall the call until the inactivity timeout; a caller asks again.
                    self.event_logger.log_event("assistant_audio_untranscribed", {"speech_seconds": speech_seconds})
                    untranscribed += 1
                    if untranscribed >= MAX_UNTRANSCRIBED_IN_A_ROW:
                        raise RuntimeError(f"Caller could not transcribe {untranscribed} agent lines in a row")
                starts = bridge.assistant_audio_starts
                if await self._take_turn(heard or None):
                    return
            finally:
                self._turn_active = False
            last_activity = loop.time()
            if bridge.assistant_audio_starts != starts:
                # The assistant spoke while the caller was generating (e.g. "One moment."). The polls above
                # never saw it play, so without this it would go uncommitted, merge into the next turn, or
                # leave the caller silent until the inactivity timeout if the assistant waits for an answer.
                self.event_logger.log_event("assistant_spoke_during_caller_turn", {})
                assistant_spoke, committed_at = True, None

    def _record_talked_over_speech(self, heard: str, speech_seconds: float) -> None:
        """Agent speech the caller talked over and the agent then dropped: heard, but owed no reply.

        It goes into history after the caller's utterance it overlapped, since the caller heard it. With no
        words (the agent starting a reply and stopping a moment later) there is nothing to record, and the
        caller does not ask for a repeat. ``speech_seconds`` is how much agent speech reached the caller's
        input, which the STT was sent too: speech with no transcript means the transcript was lost.
        """
        self.event_logger.log_event("agent_talked_over", {"text": heard, "speech_seconds": speech_seconds})
        if heard:
            self._history.append({"role": "assistant", "content": heard})
            self._on_assistant_speaks(heard)

    async def _collect_heard_text(self, committed_at: float) -> str:
        """Return what the assistant said; a final that never arrives fails the call."""
        remaining = TRANSCRIPT_WAIT_SECONDS - (asyncio.get_running_loop().time() - committed_at)
        try:
            await asyncio.wait_for(self._stt.committed_event.wait(), timeout=max(remaining, 0))
        except TimeoutError:
            # After an event-loop stall the timer can fire before an already-arrived final is processed.
            if self._stt.committed_event.is_set():
                return self._stt.take()
            # Acting on the partial would answer a cut-off line; failing lets the call be rerun.
            raise RuntimeError(f"No final transcript within {TRANSCRIPT_WAIT_SECONDS}s of the commit") from None
        return self._stt.take()

    async def _take_turn(self, heard: str | None) -> bool:
        """Generate and speak one regular caller turn. Returns True when the caller hangs up.

        ``heard`` is None when the agent spoke but nothing was transcribed: the caller asks them to repeat.
        """
        self._turn_active = True
        try:
            return await self._generate_turn(heard)
        finally:
            self._turn_active = False

    async def _generate_turn(self, heard: str | None) -> bool:
        self._history.append({"role": "assistant", "content": heard or INAUDIBLE})
        if heard:
            self._on_assistant_speaks(heard)

        messages = self._messages()
        if not heard:
            messages.append({"role": "system", "content": INAUDIBLE_NOTE})
        message, stats, spoke = await self._speak(messages)
        utterance, end_call = extract_turn(message)
        self._log_llm_response(messages, message, stats)

        if calls_tool(message, "keep_listening") and not end_call:
            self._kept_listening += 1
            return False
        self._finish_caller_turn(utterance, spoke)

        if end_call:
            self._hung_up = True
            self.event_logger.log_event("tool_call", {"name": "end_call", "arguments": "{}"})
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wait_for_caller_playback(), timeout=PLAYBACK_DRAIN_SECONDS)
            self._on_conversation_end("goodbye")
            return True
        return False

    def _finish_caller_turn(self, utterance: str, spoke: bool) -> None:
        """Record a caller turn (regular or barge-in) that answered the agent's line."""
        self._kept_listening = 0
        self._caller_turns += 1
        if utterance:
            self._history.append({"role": "user", "content": utterance})
            self._on_user_speaks(utterance)
        if spoke:
            # A trailing partial chunk is what lets the bridge detect the end of the utterance.
            self._audio_interface.output(b"\x00\x00")
            self._audio_interface.notify_user_utterance_complete()

    async def _speak(self, messages: list[dict[str, Any]]) -> tuple[Any, dict[str, Any], bool]:
        """Generate the whole caller line, then speak it in one TTS request with the audio streamed back.

        One request per line keeps the audio gap-free (Cartesia renders faster than real time) and
        the prosody continuous, the way an ElevenLabs caller sounds. Streaming the text as it is
        written would start audio sooner, but a stall in the LLM stream can let the bridge end the
        utterance mid-sentence. Streaming is reserved for barge-ins (``_speak_barge_in``), where the
        reply must start before the rest of the line exists.

        Returns the assembled final message, its stats, and whether any audio was sent.
        """
        message: Any = ""
        stats: dict[str, Any] = {}
        tools = [END_CALL_TOOL]
        if self._kept_listening < MAX_KEEP_LISTENING_IN_A_ROW:
            tools.append(KEEP_LISTENING_TOOL)
        async for kind, payload in self._llm.complete_stream(messages=messages, tools=tools):
            if kind == "final":
                message, stats = payload
        utterance, _ = extract_turn(message)
        spoke = False
        if utterance and not calls_tool(message, "keep_listening"):
            async for chunk in self._tts.stream(utterance, voice_id=self.caller_voice):
                if not spoke:
                    # A caller finishes their "mhm" before speaking, so the line queues behind it.
                    await self._audio_interface.wait_for_back_channel()
                self._audio_interface.output(chunk)
                spoke = True
        return message, stats, spoke

    async def _speak_barge_in(
        self, session: TurnSession, note: str, barge_in: BargeIn
    ) -> tuple[Any, dict[str, Any], bool]:
        """Speak a barge-in reply as it is written, over one TTS context.

        The reply is written by the line's Realtime session (text only) and spoken in the caller's Cartesia
        voice, like every other caller line. Its text goes to Cartesia as it streams in (``continue``), and
        Cartesia's own buffering decides when there is enough to start speaking, in any language, so audio
        starts before the reply is finished and the line keeps one continuous prosody. The reply's leading
        silence is dropped as it arrives. No tools are offered: the opener is already out, so the caller must
        say something; hanging up waits for a regular turn.

        Returns the assembled final message, its stats, and whether any audio was sent.
        """
        loop = asyncio.get_running_loop()
        message: Any = ""
        stats: dict[str, Any] = {}
        started = loop.time()
        context = self._tts.context(voice_id=self.caller_voice, speed=CALLER_SPEED)

        async def play() -> bool:
            spoke = False
            async for chunk in context.audio():
                if chunk := barge_in.audible(chunk, loop.time()):
                    self._audio_interface.output(chunk)
                    spoke = True
            return spoke

        player = asyncio.create_task(play())
        try:
            async with aclosing(session.reply(note)) as reply:
                async for kind, payload in reply:
                    if kind == "final":
                        message, stats = payload
                        barge_in.text_done_at = loop.time()
                        continue
                    if barge_in.text_at is None:
                        payload = payload.lstrip()
                        if not payload:
                            continue
                        barge_in.text_at = loop.time()
                        self.event_logger.log_event(
                            "barge_in_reply", {"first_text_ms": (loop.time() - started) * 1000.0}
                        )
                    await context.send(payload)
            await context.finish()
            spoke = await player
        finally:
            player.cancel()
            context.close()
        barge_in.content, _ = extract_turn(message)
        return message, stats, spoke

    def _barge_in_possible(self) -> bool:
        """Whether this agent turn could still be interrupted; Realtime sessions are opened only for such lines.

        That is: interruptions on, past ``interruption_first_turn``, under ``interruption_max_per_call``, not hung up.
        """
        config = self.simulator_config
        return (
            config.interruptions
            and not self._hung_up
            and self._caller_turns >= config.interruption_first_turn
            and (config.interruption_max_per_call is None or self._barge_in_count < config.interruption_max_per_call)
        )

    def _can_interrupt(self) -> bool:
        """Barge in only on the agent's speech: not over the caller's own, a turn in progress, or a hang-up."""
        bridge = self._audio_interface
        return (
            bridge.is_assistant_playing()
            and not bridge.is_caller_playing()
            and not self._turn_active
            and not self._hung_up
        )

    async def _watch_for_interruptions(self) -> None:
        """Every ``interruption_poll_seconds`` while the agent speaks, ask for a decision on its line so far.

        Seconds count agent speech: polls where a barge-in could fire. No decision is requested where no
        barge-in may fire: the first ``interruption_min_seconds`` of each agent turn, agent turns before
        ``interruption_first_turn``, the ``interruption_cooldown_seconds`` after a barge-in, and once
        ``interruption_max_per_call`` barge-ins have fired. There (or with interruptions off) a sound
        may play instead; where a decision is requested, it plays only if the decision does not fire.

        One decision is in flight at a time: a poll that lands while the last is still out requests none,
        and the next poll after it returns sends the line as heard by then. Overlapping requests slowed each
        other down (p50 0.7s with one in flight, 3.6s with three, 14s with eight), so most came back too
        late to fire, and the load they put on the process stalled the other calls' sockets. A poll where
        no speech has been heard since the last decision on the line requests none either: its answer
        could not change.

        The decision connection is warmed (in the background) as the first line that can be interrupted
        starts, ``interruption_min_seconds`` before its first decision, rather than at the start of the
        call, where it would have gone idle by then.

        Pause-paced (``interruption_pause_seconds`` set), a pause in the agent's speech also wakes the watch
        between polls and requests a decision right away, since a reason to cut in is a clause the agent has
        finished; a regular poll then requests one only after ``interruption_pause_fallback_seconds`` without
        one. Only polls count speech and roll sounds, so their cadence is unchanged.
        """
        config = self.simulator_config
        goal = self._decision_goal()
        poll = config.interruption_poll_seconds
        paced = config.interruption_pause_seconds is not None
        decisions: set[asyncio.Task] = set()
        """Decision, sound, and warm-up tasks, cancelled when the watch ends."""
        deciding: asyncio.Task | None = None
        turn, heard = self._caller_turns, 0.0
        fired, since_barge_in = 0, 0.0
        decided_speech: int | None = None
        """The line's speech bytes when its last decision was requested (None: none yet on this line)."""
        since_decision = 0.0
        """Seconds of polls since the last decision was requested (pause-paced only)."""
        warmed = False
        try:
            while not self._conversation_done.is_set():
                paused = await self._wait_for_poll()
                if not self._can_interrupt():
                    continue
                if self._caller_turns != turn:
                    turn, heard, decided_speech = self._caller_turns, 0.0, None
                if self._barge_in_count != fired:
                    fired, since_barge_in = self._barge_in_count, 0.0
                if not paused:
                    for sound in self._sounds:
                        sound.heard_seconds += poll
                    heard += poll
                    since_barge_in += poll
                    since_decision += poll
                if not warmed and self._interruptor is not None and self._barge_in_possible():
                    warmed = True
                    task = asyncio.create_task(self._warm_up_decisions(goal))
                    decisions.add(task)
                    task.add_done_callback(decisions.discard)
                if not config.interruptions or (
                    heard <= config.interruption_min_seconds
                    or turn < config.interruption_first_turn
                    or (fired and since_barge_in <= config.interruption_cooldown_seconds)
                    or (config.interruption_max_per_call is not None and fired >= config.interruption_max_per_call)
                ):
                    if not paused and (sound := self._due_sound()):
                        task = asyncio.create_task(self._play_sound(sound))
                        decisions.add(task)
                        task.add_done_callback(decisions.discard)
                    continue
                if deciding is not None and not deciding.done():
                    continue
                forced = self._forces_interruption(turn, heard)
                waits_for_pause = paced and not paused and since_decision < config.interruption_pause_fallback_seconds
                if not forced and (self._line_audio.speech_bytes == decided_speech or waits_for_pause):
                    if not paused and (due := self._due_sound()):
                        task = asyncio.create_task(self._play_sound(due))
                        decisions.add(task)
                        task.add_done_callback(decisions.discard)
                    continue
                decided_speech, since_decision = self._line_audio.speech_bytes, 0.0
                barge_in = BargeIn(decision_ms=0.0, p_interrupt=0.0, forced=forced)
                line_wav = self._line_audio.wav(max_seconds=DECISION_AUDIO_SECONDS)
                # Not awaited, so polls keep counting speech (and rolling sounds) while it is out. A decision
                # woken by a pause rolls no sound if it does not fire: only polls roll them.
                deciding = asyncio.create_task(
                    self._decide(goal, line_wav, self._line_audio.seconds, barge_in, roll_sound=not paused)
                )
                decisions.add(deciding)
                deciding.add_done_callback(decisions.discard)
        finally:
            for task in decisions:
                task.cancel()

    async def _wait_for_poll(self) -> bool:
        """Wait for the next poll; with pause-paced decisions, return True early when the agent pauses first.

        A pause wakes the watch once (until more speech is heard), and leaves the next poll where it was.
        """
        config = self.simulator_config
        pause = config.interruption_pause_seconds
        if pause is None:
            await asyncio.sleep(config.interruption_poll_seconds)
            return False
        loop = asyncio.get_running_loop()
        if self._next_poll_at is None:
            self._next_poll_at = loop.time() + config.interruption_poll_seconds
        while (left := self._next_poll_at - loop.time()) > 0:
            await asyncio.sleep(min(PAUSE_CHECK_SECONDS, left))
            line = self._line_audio
            if line.pause_seconds >= pause and line.speech_bytes != self._paused_at_speech:
                self._paused_at_speech = line.speech_bytes
                return True
        self._next_poll_at = None
        return False

    async def _warm_up_decisions(self, goal: str) -> None:
        """Open the decision connection; a failure only costs the first decision a handshake."""
        assert self._interruptor is not None
        try:
            await self._interruptor.warm_up(goal)
        except Exception as exc:
            logger.warning(f"Interruption decision warm-up failed: {exc!r}")

    def _forces_interruption(self, turn: int, heard: float) -> bool:
        """Whether forced_interruption_every_turns overrides this decision.

        ``turn`` is the 0-based agent turn, ``heard`` the seconds of agent speech heard in it so far.
        """
        every = self.simulator_config.forced_interruption_every_turns
        return (
            self.simulator_config.interruptions
            and every is not None
            and (turn + 1) % every == 0
            and heard >= self.simulator_config.forced_interruption_after_seconds
        )

    async def _decide(
        self, goal: str, line_wav: bytes, line_seconds: float, barge_in: BargeIn, *, roll_sound: bool = True
    ) -> None:
        """One decision; an ``interrupt`` fires if barging in is still allowed and nothing fired since.

        It hears the agent's line so far (``line_wav``, ``line_seconds`` long). ``barge_in`` carries
        whether the decision is forced, and times the barge-in if it fires. If it does not fire, a sound
        may play instead (unless ``roll_sound`` is off).
        """
        loop = asyncio.get_running_loop()
        requested_at = self._barge_in_count
        asked_at = loop.time()
        if self._interruptor is None:
            return
        try:
            choice, p_interrupt = await self._interruptor.decide(goal, list(self._history), line_wav)
        except Exception as exc:
            # TODO: surface failures (result.json / run summary); a run whose decisions all fail looks valid.
            logger.warning(f"Interruption decision failed: {exc}")
            return
        decision_ms = (loop.time() - asked_at) * 1000.0
        max_decision = self.simulator_config.interruption_max_decision_ms
        too_slow = not barge_in.forced and max_decision is not None and decision_ms > max_decision
        # An opener with no reply able to follow it fails the call: a turn whose Realtime session never opened
        # (handshakes time out under load) would have to reconnect mid-barge-in. That turn is not interrupted.
        reply_ready = self._replier is not None and self._replier.ready()
        fire = (
            (
                barge_in.forced
                or (choice == "interrupt" and p_interrupt >= self.simulator_config.interruption_min_probability)
            )
            and not too_slow
            and reply_ready
            and self._can_interrupt()
            and self._barge_in_count == requested_at
        )
        self.event_logger.log_event(
            "interruption_decision",
            {
                "line_seconds": line_seconds,
                "choice": choice,
                "p_interrupt": p_interrupt,
                "decision_ms": decision_ms,
                "forced": barge_in.forced,
                "too_slow": too_slow,
                "reply_ready": reply_ready,
                "fired": fire,
                "input_tokens": getattr(self._interruptor, "last_input_tokens", None),
                "on_pause": not roll_sound,
            },
        )
        if fire:
            barge_in.decision_ms, barge_in.p_interrupt = decision_ms, p_interrupt
            barge_in.missed_ms = max(0.0, self._line_audio.seconds - line_seconds) * 1000.0
            await self._interrupt(barge_in)
        elif roll_sound and (sound := self._due_sound()):
            await self._play_sound(sound)

    def _due_sound(self) -> Sound | None:
        """The first sound whose roll succeeds, if one may play now; its heard seconds start over.

        Sounds play only where a barge-in could start, and one at a time. A sound's chance is its seconds of
        agent speech since it last played over ``back_channel_ramp_seconds``, capped at ``SOUND_MAX_PROBABILITY``,
        and it cannot play below ``SOUND_MIN_PROBABILITY``. Earlier sounds in the list roll first.
        """
        if self._sound_playing or not self._can_interrupt():
            return None
        ramp = self.simulator_config.back_channel_ramp_seconds
        for sound in self._sounds:
            probability = min(SOUND_MAX_PROBABILITY, sound.heard_seconds / ramp)
            if sound.cache and probability >= SOUND_MIN_PROBABILITY and random.random() < probability:
                sound.heard_seconds = 0.0
                self._sound_playing = True  # before any await, so no other roll plays over it
                return sound
        return None

    async def _play_sound(self, sound: Sound) -> None:
        """Play a pre-rendered sound over the agent's line, and record where it landed.

        No reply is generated, and it is not a turn: it stays out of ``_history`` and the transcript, since
        the agent's line is still in progress and the caller's next turn answers it as usual. The bridge
        sends it without any speech start/stop signal, so nothing marks it as the caller interrupting.
        """
        phrase, pcm = sound.cache.pick()
        agent_turn, heard_seconds = self._caller_turns, self._line_audio.seconds
        try:
            started_at, ended_at = await asyncio.wait_for(
                self._audio_interface.play_back_channel(pcm),
                timeout=pcm_ms(len(pcm)) / 1000.0 + SOUND_PLAY_MARGIN_SECONDS,
            )
        except Exception as exc:
            logger.warning(f"Sound {sound.name!r} failed: {exc!r}")
            return
        finally:
            self._sound_playing = False
        back_channel = BackChannel(
            sound=sound.name,
            phrase=phrase,
            agent_turn=agent_turn,
            heard_seconds=heard_seconds,
            timestamp_ms=int(started_at * 1000),
            duration_ms=(ended_at - started_at) * 1000.0,
        )
        self.back_channels.append(back_channel)
        self.event_logger.log_event("back_channel", back_channel.model_dump())

    async def _interrupt(self, barge_in: BargeIn) -> None:
        """Sequential barge-in: play an opener now, then generate and speak the reply behind it.

        The reply is written by the line's Realtime session, which has heard the line as it was spoken, so it
        never waits on a transcript or an upload. The line's final transcript, requested now, reaches history
        once it arrives. The agent may keep talking. A failure ends the call as an error, as a failed regular
        turn does.
        """
        self._turn_active = True  # before any await, so a concurrent decision cannot fire too
        self._barge_in_count += 1
        bridge = self._audio_interface
        loop = asyncio.get_running_loop()
        starts, caller_starts = bridge.assistant_audio_starts, bridge.user_audio_starts
        # The opener is the cover the reply starts behind.
        phrase, pcm = self._opener_phrases.pick()
        bridge.output(pcm)
        barge_in.play_opener(phrase, pcm, loop.time())
        # What the agent says from here on is talked over: the next line, not the interrupted one.
        self._line_audio.clear()
        session = self._replier.take_line() if self._replier is not None else None
        # Close the segment being heard: its final is the interrupted line's text.
        self._request_commit()
        self._hearing_line = True
        heard = asyncio.create_task(self._hear_interrupted_line(loop.time()))
        try:
            if session is None:
                raise RuntimeError("No Realtime session heard the interrupted line")
            await self._take_barge_in_turn(session, heard, barge_in)
            if bridge.user_audio_starts == caller_starts + 1 and bridge.user_audio_started_at is not None:
                barge_in.opener_on_wire(bridge.user_audio_started_at)  # the utterance the opener started
            await self._record_talked_over_tail(starts)
        except Exception as exc:
            heard.cancel()
            logger.error(f"Cascade caller barge-in failed: {exc}", exc_info=True)
            self.event_logger.log_error(f"Barge-in failed: {exc}")
            self._on_conversation_end("error")
            return
        finally:
            self._hearing_line = False
            self._turn_active = False
            if self._replier is not None:
                self._replier.close_later(session)
        latency = barge_in.record()
        self.barge_ins.append(latency)
        self.event_logger.log_event("barge_in", latency.model_dump())
        # A barge-in that went quiet too long breaks realism, and a live call cannot redo it: rerun the record.
        max_gap = self.simulator_config.max_barge_in_gap_ms
        if latency.gap_ms is not None and max_gap is not None and latency.gap_ms > max_gap:
            logger.error(f"Cascade caller barge-in gap {latency.gap_ms:.0f}ms exceeds {max_gap:.0f}ms")
            self.event_logger.log_error(f"Barge-in gap {latency.gap_ms:.0f}ms exceeds {max_gap:.0f}ms")
            self._on_conversation_end("error")

    def _end_line(self) -> None:
        """The agent's line is in history as text: start the next line's audio, and its Realtime session, afresh."""
        self._line_audio.clear()
        if self._replier is not None:
            self._replier.end_line()

    async def _hear_interrupted_line(self, committed_at: float) -> str:
        """The interrupted line's final transcript, logged as the agent's speech as soon as it arrives.

        Logged then rather than after the reply, so the transcript lands on the agent turn it belongs to.
        """
        try:
            heard = await self._collect_heard_text(committed_at)
        finally:
            self._hearing_line = False
        if heard:
            self._on_assistant_speaks(heard)
        return heard

    async def _take_barge_in_turn(self, session: TurnSession, heard: asyncio.Task[str], barge_in: BargeIn) -> None:
        """Generate and speak a barge-in reply from the line's Realtime session (history as text, line as audio).

        History gets the interrupted line once its final transcript (``heard``) arrives, then the barge-in.
        """
        note = BARGE_IN_NOTE.format(opener=barge_in.opener)
        message, stats, _ = await self._speak_barge_in(session, note, barge_in)
        self._log_llm_response([*self._messages(), {"role": "system", "content": note}], message, stats)
        barge_in.heard = await heard
        self._history.append({"role": "assistant", "content": barge_in.heard or INAUDIBLE})
        # The opener is part of what the caller said, so history keeps it too.
        self._finish_caller_turn(f"{barge_in.opener} {barge_in.content}".strip(), spoke=True)

    async def _record_talked_over_tail(self, starts: int) -> None:
        """Record what the agent said over the barge-in, if that was only the rest of the interrupted line.

        It goes into history after the caller's barge-in, since the caller heard it, but gets no reply
        of its own: the caller already answered that line, and a tail with no words (the agent stopping
        a moment after the opener) would read as an inaudible line. Left for a regular turn when the
        agent is still talking or has started a new line (``starts`` is the bridge's count at the
        barge-in), since the caller owes that a reply.
        """
        bridge = self._audio_interface
        if bridge.assistant_audio_starts != starts or bridge.is_assistant_playing():
            return
        self._request_commit()
        tail = await self._collect_heard_text(asyncio.get_running_loop().time())
        self._end_line()
        if tail:
            self._history.append({"role": "assistant", "content": tail})
        self._tails_recorded += 1
        self.event_logger.log_event("barge_in_tail", {"text": tail})

    def _decision_goal(self) -> str:
        """The caller's goal as the decision model reads it: what they want and what they hold."""
        tree = self.goal.get("decision_tree", {})
        return "\n".join(
            [
                f"GOAL: {self.goal.get('high_level_user_goal', '')}",
                f"MUST HAVE: {tree.get('must_have_criteria', '')}",
                f"INFORMATION YOU HAVE READY: {self.goal.get('information_required', '')}",
                f"RESOLVED WHEN: {tree.get('resolution_condition', '')}",
            ]
        )

    def _log_llm_response(self, messages: list[dict[str, str]], message: Any, stats: dict[str, Any]) -> None:
        """Record exactly what the caller LLM was sent and returned, for diagnosing turn decisions."""
        calls = getattr(message, "tool_calls", None) or []
        self.event_logger.log_event(
            "caller_llm_response",
            {
                "response_type": type(message).__name__,
                "content": message if isinstance(message, str) else getattr(message, "content", None),
                "tool_calls": [
                    {
                        "name": getattr(call.function, "name", None),
                        "arguments": getattr(call.function, "arguments", None),
                    }
                    for call in calls
                ],
                "finish_reason": stats.get("finish_reason"),
                "model": stats.get("model"),
                "parameters": json.loads(json.dumps(stats.get("parameters"), default=str)),
                "message_roles": [m["role"] for m in messages],
                "last_message": messages[-1]["content"] if len(messages) > 1 else None,
                "latency": stats.get("latency"),
                "prompt_tokens": stats.get("prompt_tokens"),
                "cached_tokens": stats.get("cached_tokens"),
                "cache_warm": stats.get("cache_warm"),
            },
        )

    async def _wait_for_caller_playback(self) -> None:
        while self._audio_interface.is_caller_playing():
            await asyncio.sleep(POLL_SECONDS)

    def _messages(self) -> list[dict[str, str]]:
        """The shared caller prompt plus history, with roles flipped into the caller LLM's own frame.

        ``_history`` keeps conversation-truth roles; the caller LLM is the "assistant" in its own
        frame, so without the flip it reads the agent's lines as its own prior output.
        """
        flipped = [
            {"role": "assistant" if turn["role"] == "user" else "user", "content": turn["content"]}
            for turn in self._history
        ]
        if self._system_prompt is None:
            # Built once: PromptManager re-reads its YAML (~35ms, blocking the loop), which on a barge-in
            # landed between queuing the opener and the bridge sending it.
            self._system_prompt = self._build_prompt()
        return [{"role": "system", "content": self._system_prompt}, *flipped]
