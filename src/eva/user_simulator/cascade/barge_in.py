"""State of a cascade caller barge-in, and the silence gap between its opener and reply."""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

try:
    import audioop
except ImportError:  # Python 3.13+
    import audioop_lts as audioop

from eva.models.results import BargeInRecord
from eva.user_simulator.cascade.tts import TTS_SAMPLE_RATE

SILENCE_RMS = 200
"""PCM16 RMS per window below which caller audio counts as silence (opener trimming and the gap)."""
WINDOW_BYTES = TTS_SAMPLE_RATE * 2 // 100
"""10ms of PCM16 mono."""
MIN_GAP_MS = 130.0
"""Least silence between the opener and the reply; a reply butted right against it sounds spliced."""

TARGET_GAP_MS = 250.0
"""The pause an opener is chosen to leave before the reply: a caller's natural beat after "Hold on, wait—"."""
REPLY_READY_PRIOR_MS = 1000.0
"""Opener start -> reply's first audio assumed before any barge-in in this process has been timed."""
REPLY_READY_WINDOW = 20
"""Recent barge-ins the expected reply time is the median of."""


def pcm_ms(num_bytes: int) -> float:
    """Duration of PCM16 mono at the caller TTS rate."""
    return num_bytes / (TTS_SAMPLE_RATE * 2) * 1000.0


def loud_windows(pcm: bytes) -> list[int]:
    """Byte offsets of the 10ms windows at or above SILENCE_RMS."""
    return [i for i in range(0, len(pcm), WINDOW_BYTES) if audioop.rms(pcm[i : i + WINDOW_BYTES], 2) >= SILENCE_RMS]


def trim_silence(pcm: bytes) -> bytes:
    """Drop leading and trailing quiet windows, so an opener's playout is all cover."""
    loud = loud_windows(pcm)
    return pcm[loud[0] : loud[-1] + WINDOW_BYTES] if loud else pcm


class ReplyReadyEstimate:
    """How long a barge-in's reply takes to start sounding, from its opener's start, for choosing the opener.

    The median of the last ``REPLY_READY_WINDOW`` barge-ins, or ``REPLY_READY_PRIOR_MS`` before any.
    """

    def __init__(self, prior_ms: float = REPLY_READY_PRIOR_MS, window: int = REPLY_READY_WINDOW) -> None:
        self.prior_ms = prior_ms
        self._recent: deque[float] = deque(maxlen=window)

    def observe(self, first_audio_ms: float) -> None:
        self._recent.append(first_audio_ms)

    def expected_ms(self) -> float:
        return statistics.median(self._recent) if self._recent else self.prior_ms

    def opener_target_ms(self) -> float:
        """The opener length that would end ``TARGET_GAP_MS`` before the reply is expected to start."""
        return self.expected_ms() - TARGET_GAP_MS


REPLY_READY = ReplyReadyEstimate()
"""Shared by every call in the process: they see the same network and the same API latencies, and a call has
only a few barge-ins of its own to learn from."""


@dataclass
class BargeIn:
    """One barge-in, timed on the event-loop clock (seconds).

    The bridge plays queued caller audio in real time, filling any stall with silence, so the opener
    plays from ``opener_at`` for ``opener_ms``, and the reply's first audible sample plays at the later
    of the opener ending and its arrival. The gap is the difference, as the script reads it off its
    replayed track.
    """

    decision_ms: float
    p_interrupt: float
    forced: bool = False
    """Fired by forced_interruption_every_turns, whatever the decision model said."""
    missed_ms: float | None = None
    """Agent speech that arrived after the decision's audio snapshot, before the barge-in fired."""
    opener: str = ""
    opener_at: float = 0.0
    """The opener went out: queued, then moved to its first frame on the wire by ``opener_on_wire``."""
    opener_ms: float = 0.0
    expected_first_audio_ms: float | None = None
    """Opener start -> reply's first audio expected when the opener was chosen."""
    heard: str = ""
    """What the reply was written from: everything heard when the opener started."""
    content: str = ""
    text_at: float | None = None
    """First reply text arrived from the reply model."""
    text_done_at: float | None = None
    """The reply model finished: all of the reply's text has been handed to TTS."""
    first_chunk_at: float | None = None
    """First reply chunk of any kind (silent included) arrived from TTS."""
    audible_at: float | None = None
    """First audible reply chunk arrived from TTS."""

    def play_opener(self, phrase: str, pcm: bytes, now: float) -> None:
        self.opener, self.opener_at, self.opener_ms = phrase, now, pcm_ms(len(pcm))

    def opener_on_wire(self, at: float) -> None:
        """Time the opener from its first frame on the wire rather than from when it was queued.

        Anything synchronous between queuing it and the event loop's next turn delays that frame.
        """
        self.opener_at = at

    def audible(self, chunk: bytes, now: float) -> bytes:
        """Record a reply chunk's arrival; returns it with any leading silence of the reply dropped.

        Causal, as a real-time player could do it: only audio that has already arrived is inspected.
        A reply ready within MIN_GAP_MS of the opener ending is padded out to it; a later one is not.
        """
        if self.audible_at is not None:
            return chunk
        if self.first_chunk_at is None:
            self.first_chunk_at = now
        loud = loud_windows(chunk)
        if not loud:
            return b""
        opener_end = self.opener_at + self.opener_ms / 1000.0
        self.audible_at = now
        pad = round(max(0.0, opener_end + MIN_GAP_MS / 1000.0 - max(now, opener_end)) * TTS_SAMPLE_RATE) * 2
        return b"\x00" * pad + chunk[loud[0] :]

    def record(self) -> BargeInRecord:
        opener_end = self.opener_at + self.opener_ms / 1000.0
        gap_ms = None if self.audible_at is None else max(MIN_GAP_MS, (self.audible_at - opener_end) * 1000.0)

        def since_opener(at: float | None) -> float | None:
            return None if at is None else (at - self.opener_at) * 1000.0

        return BargeInRecord(
            heard=self.heard,
            missed_ms=self.missed_ms,
            opener=self.opener,
            content=self.content,
            p_interrupt=self.p_interrupt,
            forced=self.forced,
            decision_ms=self.decision_ms,
            gap_ms=gap_ms,
            opener_ms=self.opener_ms,
            expected_first_audio_ms=self.expected_first_audio_ms,
            first_text_ms=since_opener(self.text_at),
            text_done_ms=since_opener(self.text_done_at),
            first_chunk_ms=since_opener(self.first_chunk_at),
            first_audio_ms=since_opener(self.audible_at),
        )
