"""Record the quiet tail a backend forwards after each stretch of assistant speech.

The user simulator stamps assistant ``audio_end`` at the arrival of the last audio chunk it receives, so quiet
audio a backend forwards after speech (e.g. a hold that bridges pauses inside speech) counts as agent speech.
A backend that forwards such audio reports, for each span of forwarded audio, how long it ran on after the last
loud chunk; the metrics processor moves the matching ``audio_end`` back by that much. Only the metrics change:
what the simulator hears, and when, is untouched.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eva.assistant.pipeline.observers import FrameworkLogWriter

SPEECH_TAIL_EVENT = "assistant_speech_tail"
# A send gap longer than this starts a new span. Matches the simulator's end-of-audio detection
# (SILENCE_DETECTION_THRESHOLD_S in eva.user_simulator.audio_bridge), so spans line up with its audio_end events.
SPAN_GAP_MS = 200


class SpeechTailRecorder:
    """Track forwarded chunks and log each span's quiet tail to framework_logs.jsonl.

    Call ``on_chunk_sent`` for every chunk sent to the simulator, with the wall time it was sent, and ``flush``
    when the session ends. A span is logged when the next chunk arrives after a gap, or on ``flush``; the entry is
    timestamped at the span's last send, which is where the simulator puts its ``audio_end``.
    """

    def __init__(self, fw_log: "FrameworkLogWriter | None"):
        self._fw_log = fw_log
        self._last_sent_ms: int | None = None
        self._last_loud_ms: int | None = None

    def on_chunk_sent(self, loud: bool, sent_ms: int) -> None:
        if self._last_sent_ms is not None and sent_ms - self._last_sent_ms > SPAN_GAP_MS:
            self.flush()
        self._last_sent_ms = sent_ms
        if loud:
            self._last_loud_ms = sent_ms

    def flush(self) -> None:
        if self._fw_log and self._last_sent_ms is not None and self._last_loud_ms is not None:
            tail_ms = self._last_sent_ms - self._last_loud_ms
            if tail_ms > 0:
                self._fw_log.write(
                    SPEECH_TAIL_EVENT, {"frame": SPEECH_TAIL_EVENT, "tail_ms": tail_ms}, timestamp_ms=self._last_sent_ms
                )
        self._last_sent_ms = None
        self._last_loud_ms = None
