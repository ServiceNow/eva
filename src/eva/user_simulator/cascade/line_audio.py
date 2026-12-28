"""The agent's line as the cascade caller heard it: audio for barge-in decisions and replies."""

from __future__ import annotations

import struct

try:
    import audioop
except ImportError:  # Python 3.13+
    import audioop_lts as audioop

from eva.user_simulator.cascade.stt import INPUT_SAMPLE_RATE

SILENCE_RMS = 200
"""PCM16 RMS below which a chunk counts as silence; a line starts at its first chunk at or above it."""

WAVE_FORMAT_MULAW = 7


def mulaw_wav(mulaw: bytes, rate: int = INPUT_SAMPLE_RATE) -> bytes:
    """Wrap 8-bit mu-law samples in a WAV (WAVE_FORMAT_MULAW) file: fmt, fact and data chunks."""
    fmt = struct.pack("<HHIIHHH", WAVE_FORMAT_MULAW, 1, rate, rate, 1, 8, 0)
    pad = b"\x00" if len(mulaw) % 2 else b""
    body = b"".join(
        [
            b"WAVE",
            b"fmt " + struct.pack("<I", len(fmt)) + fmt,
            b"fact" + struct.pack("<II", 4, len(mulaw)),
            b"data" + struct.pack("<I", len(mulaw)) + mulaw + pad,
        ]
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


class LineAudio:
    """The agent's audio since the caller last spoke, kept as the 8kHz mu-law the bridge delivers.

    Silence before the agent starts speaking is dropped (the caller's own turn and the settle wait
    would otherwise lead every line); pauses within the line are kept. It is sent as a mu-law WAV, the
    phone signal itself: half the bytes of PCM16 with nothing lost, which is what latency scales with
    (Decision 2 answered 60s of mu-law in ~0.8s, as fast as 30s of PCM16).
    """

    def __init__(self) -> None:
        self._mulaw = bytearray()
        self._speech_bytes = 0
        self._quiet_bytes = 0

    def append(self, mulaw: bytes) -> bool:
        """Add a chunk of the agent's audio; returns whether it is part of the line (not leading silence)."""
        loud = audioop.rms(audioop.ulaw2lin(mulaw, 2), 2) >= SILENCE_RMS
        if loud:
            self._speech_bytes += len(mulaw)
            self._quiet_bytes = 0
        if self._mulaw or loud:
            self._mulaw += mulaw
            if not loud:
                self._quiet_bytes += len(mulaw)
            return True
        return False

    @property
    def pause_seconds(self) -> float:
        """Silence since the line's last speech-level chunk: how long the agent has paused (0 while speaking)."""
        return self._quiet_bytes / INPUT_SAMPLE_RATE

    @property
    def seconds(self) -> float:
        return len(self._mulaw) / INPUT_SAMPLE_RATE

    @property
    def speech_seconds(self) -> float:
        """Audio at speech level in the line (its pauses and trailing silence excluded)."""
        return self._speech_bytes / INPUT_SAMPLE_RATE

    def wav(self, *, max_seconds: float | None = None) -> bytes:
        """The line so far as a WAV file; with ``max_seconds``, only its most recent part."""
        mulaw = bytes(self._mulaw)
        if max_seconds is not None:
            mulaw = mulaw[-int(max_seconds * INPUT_SAMPLE_RATE) :]
        return mulaw_wav(mulaw)

    @property
    def speech_bytes(self) -> int:
        """Speech-level audio taken in so far: unchanged between two reads means nothing new was said."""
        return self._speech_bytes

    def clear(self) -> None:
        self._mulaw.clear()
        self._speech_bytes = 0
        self._quiet_bytes = 0
