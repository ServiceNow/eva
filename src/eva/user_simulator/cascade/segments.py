"""Where a barge-in reply's first segment ends, so its audio can start before the rest is written.

A barge-in reply is spoken as two Cartesia SSE requests: the first segment, sent the moment it is speakable,
and the rest of the reply once it is written (usually ~0.3-0.5s later, long before the first segment's audio
ends). Against one WebSocket context fed every token, this held first audio under load: p90 ~0.85s against
~1.6s with 6 at once, at a ~150ms higher median when a request runs alone.
"""

from __future__ import annotations

import re

FIRST_MIN_WORDS = 3
"""The first segment ends at a break only once it has this many words, so TTS has enough to phrase."""
FIRST_MAX_WORDS = 8
"""With no break by then, the first segment ends at the last whole word, rather than wait for one."""
CJK_CHARS_PER_WORD = 2
"""Scripts written without spaces count their characters, this many to a word."""

SPACED_BREAKS = ".?!,;:—–"
"""Sentence and clause marks in scripts with spaces; one counts only before whitespace, so "4.5" never splits."""
CJK_BREAKS = "。？！，、；："
"""。？！，、；： which need no space after them."""

_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯豈-﫿]")


def _words(text: str) -> float:
    cjk = len(_CJK.findall(text))
    return len(_CJK.sub(" ", text).split()) + cjk / CJK_CHARS_PER_WORD


def first_segment(buffer: str) -> tuple[str, str]:
    """Split the first speakable segment off the reply so far; returns (segment, rest), or ("", buffer).

    It ends at the first sentence or clause break with ``FIRST_MIN_WORDS`` before it, or once ``FIRST_MAX_WORDS``
    whole words are written. A break right after a spelled-out letter or digit ("F F W,") is skipped: said last in
    its own request, it sounds clipped.
    """
    for index, char in enumerate(buffer):
        if char in CJK_BREAKS:
            spaced_break = False
        elif char in SPACED_BREAKS and index + 1 < len(buffer) and buffer[index + 1].isspace():
            spaced_break = True
        else:
            continue
        head = buffer[:index]
        if _words(head) < FIRST_MIN_WORDS:
            continue
        if spaced_break and len(head.split()[-1]) == 1:
            continue
        return buffer[: index + 1].strip(), buffer[index + 1 :]
    # No break yet: cut once there are enough whole words (a trailing word may still be partial).
    if _CJK.search(buffer) and " " not in buffer.strip():
        cut = FIRST_MAX_WORDS * CJK_CHARS_PER_WORD  # every written character is whole
        return (buffer[:cut].strip(), buffer[cut:]) if len(buffer) >= cut else ("", buffer)
    complete = buffer if buffer[-1:].isspace() else buffer[: max(buffer.rfind(" "), 0)]
    if len(complete.split()) >= FIRST_MAX_WORDS:
        return complete.strip(), buffer[len(complete) :]
    return "", buffer
