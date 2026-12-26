"""Barge-in decisions for the cascade caller, over the Gemini Decisions API.

The decision hears the agent's in-progress line as audio, so it acts on what the agent actually said,
with no transcription lag and no transcription errors; the earlier turns go in as text.
"""

from __future__ import annotations

import asyncio
import base64
import os

import httpx

from eva.user_simulator.cascade.line_audio import mulaw_wav

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DECISIONS_PATH = "/decisions"
"""Not a LiteLLM route (the Decisions API is on the Gemini Developer API only), so the request goes straight
to Google with GEMINI_API_KEY or GOOGLE_API_KEY."""

KEEPALIVE = httpx.Limits(max_keepalive_connections=8, keepalive_expiry=300.0)
"""A dedicated pool: decisions must not queue behind reply streams or open a TLS handshake (~100ms)."""

QUESTION = "interrupt"

DECISION_INSTRUCTIONS = """You are the caller on a live phone call with a support agent, in any language. \
The agent is speaking; the audio is their line so far, and they have not finished it.

Keep listening by default. Cut in only when something the agent has ALREADY FULLY SAID would derail your call:
1. Wrong caller detail. The agent reads back or uses a detail of yours (name, code, ID, date, time, flight, \
amount, item) that is not yours and acts on it, or stops reading an identifier after a small part and moves on.
2. Failed lookup on a wrong value. The agent reports that a search or check on a value that is not yours failed.
3. Unwanted action. The agent reports doing, or announces starting, something you did not agree to or that \
breaks a MUST HAVE in your goal, including a transfer or handoff you refused or have not yet answered.
4. Contradiction. The agent states a key fact that plainly conflicts with what it or you said earlier.

Not reasons: correct read-backs; describing your current record; questions, offers, options, fees or policies; \
a failed lookup on a value that is yours; anything you can simply answer after the line.

Timing. Cut in on the agent's report, not your prediction of it. A suspicious read-back is not yet a reason: \
wait for what the agent did with it (lookup result, action, transfer). The agent must have finished saying the \
reporting clause, even if you can guess its ending. Then cut in right away. If you cannot name the exact words \
the agent said and the fact they break, keep listening.

Should the caller cut in on the agent right now?"""

DECISION_CRITERIA = {
    "true_description": "A clause the agent has finished saying reports something that derails the call: a wrong "
    "or cut-short caller detail acted on, a failed lookup on a value that is not yours, an action or transfer you "
    "did not agree to, or a plain contradiction of a key fact.",
    "false_description": "The default. Nothing said so far derails the call, or the reporting clause is still "
    "being spoken.",
}

WARM_UP_AUDIO = mulaw_wav(b"\xff" * 800)
"""100ms of silence, in the format real decisions send: warm-up requests carry audio, as they do."""


def decisions_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")


class DecisionsInterruptor:
    """Asks whether the caller should cut in on the agent's in-progress line."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=GEMINI_API_BASE,
            headers={"x-goog-api-key": decisions_api_key()},
            timeout=10.0,
            limits=KEEPALIVE,
        )

    async def decide(self, goal: str, history: list[dict[str, str]], line_wav: bytes) -> tuple[str, float]:
        """Return (choice, P(interrupt)) for the agent's line as heard so far.

        ``history`` is the conversation the caller has had so far, in conversation-truth roles
        ("assistant" is the agent); ``line_wav`` is the agent's in-progress line as a WAV file.
        ``choice`` is ``interrupt`` when P(interrupt) is at least 0.5, else ``keep_listening``.
        """
        conversation = "\n".join(
            f"{'Agent' if turn['role'] == 'assistant' else 'Caller'}: {turn['content']}" for turn in history
        )
        response = await self._client.post(
            DECISIONS_PATH,
            json={
                "model": self.model,
                "input": [
                    {
                        "type": "text",
                        "text": f"<user_goal>\n{goal}\n</user_goal>\n\n<conversation>\n{conversation}\n"
                        "</conversation>\n\nAgent (speaking now, audio):\n",
                    },
                    {"type": "audio", "data": base64.b64encode(line_wav).decode("ascii"), "mime_type": "audio/wav"},
                ],
                "questions": {
                    QUESTION: {"type": "noul", "instructions": DECISION_INSTRUCTIONS, "criteria": DECISION_CRITERIA}
                },
            },
        )
        if response.is_error:
            raise RuntimeError(f"Decisions API {response.status_code}: {response.text[:500]}")
        answer = response.json()["answers"][QUESTION]
        p_interrupt = float(answer["noul"])
        return ("interrupt" if p_interrupt >= 0.5 else "keep_listening"), p_interrupt

    async def warm_up(self, goal: str, *, connections: int = 1) -> None:
        """Open ``connections`` pooled connections now, so no handshake lands on a barge-in."""
        await asyncio.gather(*(self.decide(goal, [], WARM_UP_AUDIO) for _ in range(connections)))

    async def close(self) -> None:
        await self._client.aclose()
