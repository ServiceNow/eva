"""Tests for SpeechTailRecorder."""

from unittest.mock import MagicMock

from eva.assistant.speech_tail import SPAN_GAP_MS, SPEECH_TAIL_EVENT, SpeechTailRecorder


def _logged(fw_log: MagicMock) -> list[tuple[int, int]]:
    return [(c.kwargs["timestamp_ms"], c.args[1]["tail_ms"]) for c in fw_log.write.call_args_list]


def _send(rec: SpeechTailRecorder, start_ms: int, pattern: str) -> int:
    """Send one 20 ms chunk per character of *pattern* ('L' loud, 'q' quiet); return the next send time."""
    t = start_ms
    for c in pattern:
        rec.on_chunk_sent(c == "L", t)
        t += 20
    return t


def test_logs_quiet_tail_of_each_span_at_last_send():
    fw_log = MagicMock()
    rec = SpeechTailRecorder(fw_log)
    _send(rec, 0, "LLLqqq")  # last loud at 40, last send at 100
    _send(rec, 100 + SPAN_GAP_MS + 1, "LLqq")  # gap starts a new span
    rec.flush()
    assert fw_log.write.call_args_list[0].args[0] == SPEECH_TAIL_EVENT
    assert _logged(fw_log) == [(100, 60), (301 + 60, 40)]


def test_pause_within_gap_stays_one_span():
    fw_log = MagicMock()
    rec = SpeechTailRecorder(fw_log)
    t = _send(rec, 0, "LLqq")
    _send(rec, t + SPAN_GAP_MS - 20, "Lq")  # pause shorter than the gap: the earlier quiet is not a tail
    rec.flush()
    assert len(_logged(fw_log)) == 1


def test_no_entry_when_span_ends_loud_or_without_log():
    fw_log = MagicMock()
    rec = SpeechTailRecorder(fw_log)
    _send(rec, 0, "qLL")
    rec.flush()
    fw_log.write.assert_not_called()

    rec = SpeechTailRecorder(None)
    _send(rec, 0, "Lqq")
    rec.flush()  # no log writer: nothing to do, no error
