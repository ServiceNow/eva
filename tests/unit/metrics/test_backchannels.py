"""Tests for agent backchannel classification and dropping backchannels from the conversation trace."""

from eva.metrics.backchannels import classify_backchannel_turns, drop_backchannel_entries
from eva.metrics.experience.conciseness import ConcisenessJudgeMetric
from eva.metrics.processor import (
    _fix_interruption_labels,
    _mark_backchannel_entries,
    _ProcessorContext,
    _TurnExtractionState,
)
from eva.models.config import PipelineType
from eva.utils.log_processing import group_consecutive_turns

from .conftest import make_judge_metric, make_metric_context

# Turn 3 of a real phonic-1 record: user speaks 978.39-988.23; the agent says "Mm-hmm" and "Uh-huh"
# (each ~0.6s, 3.7s apart) while the user talks, then replies after the user stops.
USER_SEGS = {3: [(978.39, 988.232)]}
ASST_SEGS = {3: [(980.974, 981.555), (985.311, 985.904), (989.408, 1117.99)]}
BACKCHANNELS = [(980.974, 981.555), (985.311, 985.904)]


class TestClassifyBackchannelTurns:
    def test_backchannels_then_reply(self):
        segments, only_turns = classify_backchannel_turns(USER_SEGS, ASST_SEGS)
        assert segments == {3: BACKCHANNELS}
        assert only_turns == {3}

    def test_short_overlap_without_reply_is_not_a_backchannel(self):
        # The agent's only speech in the turn: that was its turn, not a backchannel.
        segments, only_turns = classify_backchannel_turns({1: [(0.0, 5.0)]}, {1: [(2.0, 2.5)]})
        assert segments == {}
        assert only_turns == set()

    def test_backchannel_next_to_a_real_interruption(self):
        # Short "Mm-hmm" at 1.0s, then a 3s barge-in at 3.0s: the backchannel is hidden, the turn
        # stays an interruption.
        segments, only_turns = classify_backchannel_turns({1: [(0.0, 8.0)]}, {1: [(1.0, 1.4), (3.0, 6.0)]})
        assert segments == {1: [(1.0, 1.4)]}
        assert only_turns == set()


def _context(trace: list[dict], pipeline_type: PipelineType) -> _ProcessorContext:
    ctx = _ProcessorContext()
    ctx.record_id = "test"
    ctx.pipeline_type = pipeline_type
    ctx.audio_timestamps_user_turns = dict(USER_SEGS)
    ctx.audio_timestamps_assistant_turns = dict(ASST_SEGS)
    ctx.conversation_trace = trace
    return ctx


def _s2s_trace() -> list[dict]:
    # S2S assistant transcripts arrive after their audio ends.
    return [
        {"role": "user", "content": "Yes, March 25 to LAX.", "timestamp": 979394, "type": "intended", "turn_id": 3},
        {
            "role": "assistant",
            "content": "[assistant interrupts] Mm-hmm. Uh-huh.",
            "timestamp": 989086,
            "type": "transcribed",
            "turn_id": 3,
        },
        {
            "role": "assistant",
            "content": "Sure. I can help with that.",
            "timestamp": 1118200,
            "type": "transcribed",
            "turn_id": 3,
        },
    ]


def _intended_trace() -> list[dict]:
    # Intended assistant text (cascade audit entries, or an S2S server's own output text) is logged just
    # before its audio starts.
    return [
        {"role": "user", "content": "Yes, March 25 to LAX.", "timestamp": 979000, "type": "transcribed", "turn_id": 3},
        {"role": "assistant", "content": "Mm-hmm.", "timestamp": 980800, "type": "intended", "turn_id": 3},
        {"role": "assistant", "content": "Uh-huh.", "timestamp": 985100, "type": "intended", "turn_id": 3},
        {
            "role": "assistant",
            "content": "Sure. I can help with that.",
            "timestamp": 989200,
            "type": "intended",
            "turn_id": 3,
        },
    ]


class TestMarkBackchannelEntries:
    def test_s2s_entry_covering_two_backchannels_is_hidden(self):
        trace = _s2s_trace()
        ctx = _context(trace, PipelineType.S2S)
        _mark_backchannel_entries(trace, ctx)
        assert [e.get("backchannel", False) for e in trace] == [False, True, False]
        assert ctx.backchannel_segments == {3: BACKCHANNELS}
        assert ctx.backchannel_turns == {3}

    def test_intended_entries_matched_by_start_time(self):
        trace = _intended_trace()
        ctx = _context(trace, PipelineType.CASCADE)
        _mark_backchannel_entries(trace, ctx)
        assert [e.get("backchannel", False) for e in trace] == [False, True, True, False]

    def test_long_entry_is_not_hidden(self):
        # Timing says backchannel, but the matched text holds far more than a short utterance.
        trace = _s2s_trace()
        trace[1]["content"] = "I can help you with that, let me pull up the flights for March 25th right now."
        ctx = _context(trace, PipelineType.S2S)
        _mark_backchannel_entries(trace, ctx)
        assert not any(e.get("backchannel") for e in trace)


class TestJudgeFacingTranscript:
    def _processed(self) -> _ProcessorContext:
        trace = _s2s_trace()
        ctx = _context(trace, PipelineType.S2S)
        _mark_backchannel_entries(trace, ctx)
        ctx.conversation_trace = group_consecutive_turns(trace)
        state = _TurnExtractionState()
        state.assistant_interrupted_turns = {3}
        _fix_interruption_labels(ctx, state)
        ctx.conversation_trace = drop_backchannel_entries(ctx.conversation_trace)
        return ctx

    def test_backchannel_not_merged_into_reply_and_reply_not_labeled(self):
        ctx = self._processed()
        assistant = [e["content"] for e in ctx.conversation_trace if e.get("role") == "assistant"]
        assert assistant == ["Sure. I can help with that."]

    def test_real_interruption_label_moves_past_hidden_backchannel(self):
        trace = [
            {"role": "user", "content": "I want to fly", "timestamp": 1000, "type": "intended", "turn_id": 1},
            {
                "role": "assistant",
                "content": "[assistant interrupts] Mm-hmm.",
                "timestamp": 1500,
                "type": "transcribed",
                "turn_id": 1,
            },
            {
                "role": "assistant",
                "content": "Where to? I can book that.",
                "timestamp": 6100,
                "type": "transcribed",
                "turn_id": 1,
            },
        ]
        ctx = _ProcessorContext()
        ctx.pipeline_type = PipelineType.S2S
        ctx.audio_timestamps_user_turns = {1: [(0.0, 8.0)]}
        ctx.audio_timestamps_assistant_turns = {1: [(1.0, 1.4), (3.0, 6.0)]}
        _mark_backchannel_entries(trace, ctx)
        ctx.conversation_trace = group_consecutive_turns(trace)
        state = _TurnExtractionState()
        state.assistant_interrupted_turns = {1}
        _fix_interruption_labels(ctx, state)
        shown = [e["content"] for e in drop_backchannel_entries(ctx.conversation_trace) if e.get("role") == "assistant"]
        assert shown == ["[assistant interrupts] Where to? I can book that."]

    def test_conciseness_judge_does_not_see_backchannel(self):
        ctx = self._processed()
        metric = make_judge_metric(ConcisenessJudgeMetric)
        transcript = metric.format_transcript(make_metric_context(conversation_trace=ctx.conversation_trace))
        assert "Mm-hmm" not in transcript
        assert "assistant interrupts" not in transcript
        assert "assistant: Sure. I can help with that." in transcript


class TestGroupConsecutiveTurns:
    def test_assistant_entries_far_apart_stay_separate(self):
        trace = [
            {"role": "assistant", "content": "One.", "timestamp": 1000, "turn_id": 1},
            {"role": "assistant", "content": "Two.", "timestamp": 2000, "turn_id": 1},
            {"role": "assistant", "content": "Three.", "timestamp": 6000, "turn_id": 1},
        ]
        assert [e["content"] for e in group_consecutive_turns(trace)] == ["One. Two.", "Three."]

    def test_user_entries_merge_regardless_of_gap(self):
        trace = [
            {"role": "user", "content": "Zulu.", "timestamp": 1000, "turn_id": 1},
            {"role": "user", "content": "Kilo.", "timestamp": 9000, "turn_id": 1},
        ]
        assert [e["content"] for e in group_consecutive_turns(trace)] == ["Zulu. Kilo."]

    def test_backchannel_never_merged(self):
        trace = [
            {"role": "assistant", "content": "Mm-hmm.", "timestamp": 1000, "turn_id": 1, "backchannel": True},
            {"role": "assistant", "content": "Sure.", "timestamp": 1100, "turn_id": 1},
        ]
        grouped = group_consecutive_turns(trace)
        assert [(e["content"], e.get("backchannel", False)) for e in grouped] == [("Mm-hmm.", True), ("Sure.", False)]

    def test_does_not_mutate_input(self):
        trace = [
            {"role": "assistant", "content": "One.", "timestamp": 1000, "turn_id": 1},
            {"role": "assistant", "content": "Two.", "timestamp": 1100, "turn_id": 1},
        ]
        group_consecutive_turns(trace)
        assert trace[0]["content"] == "One."
