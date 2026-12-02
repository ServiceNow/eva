"""Agent backchannel classification from per-turn audio timestamps.

An agent utterance that overlaps the user's speech is a backchannel ("Mm-hmm") when it is short and
the user keeps talking after it: the agent did not take the turn. The classification is computed once
in the metrics postprocessor (``MetricsContextProcessor``) and shared through ``MetricContext``:
turn_taking scores backchannel turns on response latency, and backchannel utterances are dropped
from ``conversation_trace`` (see ``drop_backchannel_entries``), so no other metric sees them.
"""

from dataclasses import dataclass

Segment = tuple[float, float]

BACKCHANNEL_MAX_MS: float = 1500
BACKCHANNEL_MERGE_GAP_MS: float = 300  # agent fragments closer than this form one utterance
BACKCHANNEL_USER_CONTINUES_MS: float = 200  # user keeps talking at least this long after it

BACKCHANNEL_KINDS = frozenset({"backchannel", "late_backchannel"})


@dataclass(frozen=True)
class OverlapUtterance:
    """An agent utterance that overlaps the user's speech in a turn."""

    kind: str  # "backchannel" | "late_backchannel" | "interruption"
    start: float
    end: float
    n_overlap_segments: int  # how many of its raw agent segments overlap the user


def agent_utterances(
    assistant_segments: list[Segment] | None, merge_gap_ms: float = BACKCHANNEL_MERGE_GAP_MS
) -> list[list[Segment]]:
    """Group a turn's agent segments into utterances (gaps of at most ``merge_gap_ms``)."""
    utterances: list[list[Segment]] = []
    for seg in sorted(assistant_segments or []):
        if utterances and (seg[0] - max(e for _, e in utterances[-1])) * 1000 <= merge_gap_ms:
            utterances[-1].append(seg)
        else:
            utterances.append([seg])
    return utterances


def classify_overlapping_utterances(
    user_segments: list[Segment] | None,
    assistant_segments: list[Segment] | None,
    *,
    max_ms: float = BACKCHANNEL_MAX_MS,
    merge_gap_ms: float = BACKCHANNEL_MERGE_GAP_MS,
    user_continues_ms: float = BACKCHANNEL_USER_CONTINUES_MS,
) -> list[OverlapUtterance]:
    """Classify each agent utterance that overlaps the user's speech in one turn.

    ``kind`` is:
      - "backchannel": lasts at most ``max_ms`` and ends at least ``user_continues_ms`` before the
        user segment it overlaps most ends;
      - "late_backchannel": just as short, but still playing when that user segment ends (or ending
        less than ``user_continues_ms`` before it);
      - "interruption": longer than ``max_ms``.
    """
    if not user_segments:
        return []

    def overlaps(a_start: float, a_end: float) -> list[tuple[float, float]]:
        return [
            (min(u_end, a_end) - max(u_start, a_start), u_end)
            for u_start, u_end in user_segments
            if min(u_end, a_end) - max(u_start, a_start) > 0.001
        ]

    result: list[OverlapUtterance] = []
    for segs in agent_utterances(assistant_segments, merge_gap_ms):
        a_start, a_end = segs[0][0], max(e for _, e in segs)
        utterance_overlaps = overlaps(a_start, a_end)
        if not utterance_overlaps:
            continue
        _, user_end = max(utterance_overlaps)
        if (a_end - a_start) * 1000 > max_ms:
            kind = "interruption"
        elif (user_end - a_end) * 1000 < user_continues_ms:
            kind = "late_backchannel"
        else:
            kind = "backchannel"
        result.append(OverlapUtterance(kind, a_start, a_end, sum(1 for s, e in segs if overlaps(s, e))))
    return result


def response_after_user_ms(
    user_segments: list[Segment] | None,
    assistant_segments: list[Segment] | None,
    merge_gap_ms: float = BACKCHANNEL_MERGE_GAP_MS,
) -> float | None:
    """Latency (ms) from the end of the user's speech to the first agent utterance starting after it.

    None when the agent does not speak again after the user stops.
    """
    if not user_segments:
        return None
    user_last_end = user_segments[-1][1]
    starts = [segs[0][0] for segs in agent_utterances(assistant_segments, merge_gap_ms) if segs[0][0] > user_last_end]
    return (min(starts) - user_last_end) * 1000 if starts else None


def classify_backchannel_turns(
    user_turns: dict[int, list[Segment]],
    assistant_turns: dict[int, list[Segment]],
) -> tuple[dict[int, list[Segment]], set[int]]:
    """Find backchannel utterances across all turns.

    Returns ``(backchannel_segments, backchannel_only_turns)``:
      - ``backchannel_segments[turn]``: the (start, end) of each backchannel utterance in that turn,
        listed only when the agent says something else in the turn too (a barge-in or its reply after
        the user stops). A short overlap that is the agent's only speech was its turn, not a backchannel.
      - ``backchannel_only_turns``: turns whose overlapping agent speech is all backchannels and where
        the agent replies after the user stops. turn_taking scores these on reply latency, not as
        interruptions, and the judge transcript drops their "[assistant interrupts]" label.
    """
    segments: dict[int, list[Segment]] = {}
    only_turns: set[int] = set()
    for turn_id, a_segs in assistant_turns.items():
        utterances = classify_overlapping_utterances(user_turns.get(turn_id), a_segs)
        backchannels = [(u.start, u.end) for u in utterances if u.kind in BACKCHANNEL_KINDS]
        if not backchannels:
            continue
        has_interruption = any(u.kind == "interruption" for u in utterances)
        has_reply = response_after_user_ms(user_turns.get(turn_id), a_segs) is not None
        if has_interruption or has_reply:
            segments[turn_id] = backchannels
        if has_reply and not has_interruption:
            only_turns.add(turn_id)
    return segments, only_turns


def drop_backchannel_entries(conversation_trace: list[dict]) -> list[dict]:
    """The conversation trace without agent backchannel entries."""
    return [e for e in conversation_trace if not e.get("backchannel")]
