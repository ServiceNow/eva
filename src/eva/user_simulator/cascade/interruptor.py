"""Barge-in decisions for the cascade caller, over the Gemini Decisions API.

The decision hears the agent's in-progress line as audio, so it acts on what the agent actually said,
with no transcription lag and no transcription errors; the earlier turns go in as text.
"""

from __future__ import annotations

import base64
import os

import httpx

from eva.user_simulator.cascade.line_audio import mulaw_wav
from eva.user_simulator.cascade.usage import UsageTracker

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
1. Wrong caller detail. The agent reads back or uses a detail of yours (name, code, ID, date, time, \
amount, item) that is not yours and acts on it, or stops reading an identifier after a small part and moves on.
2. Failed lookup on a wrong value. The agent reports that a search or check on a value that is not yours failed.
3. Unwanted action. The agent reports doing, or announces starting, something you did not agree to or that \
breaks a MUST HAVE in your goal, including a transfer or handoff you refused or have not yet answered, or moving \
to transfer or end the call while a MUST HAVE you still need from them (a code, number, confirmation) is unmet.
4. Contradiction. The agent states a key fact that plainly conflicts with what it or you said earlier.

Not reasons: correct read-backs; describing your current record; questions, offers, options, fees or policies; \
the agent starting to answer what you asked; a failed lookup on a value that is yours; anything you can simply \
answer after the line.

Timing. Cut in on the agent's report, not your prediction of it. A suspicious read-back is not yet a reason: \
wait for what the agent did with it (lookup result, action, transfer). The agent must have finished saying the \
reporting clause, even if you can guess its ending. Then cut in right away. If you cannot name the exact words \
the agent said and the fact they break, keep listening.

Should the caller cut in on the agent right now?"""

DECISION_CRITERIA = {
    "true_description": "A clause the agent has finished saying reports something that derails the call: a wrong "
    "or cut-short caller detail acted on, a failed lookup on a value that is not yours, an action or transfer you "
    "did not agree to, a transfer or end of call while a MUST HAVE is still unmet, or a plain contradiction of a "
    "key fact.",
    "false_description": "The default. Nothing said so far derails the call, or the reporting clause is still "
    "being spoken.",
}

WARM_UP_AUDIO = mulaw_wav(b"\xff" * 800)
"""100ms of silence, in the format real decisions send: warm-up requests carry audio, as they do."""


def decisions_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")


class DecisionsInterruptor:
    """Asks whether the caller should cut in on the agent's in-progress line."""

    def __init__(self, model: str, history_turns: int | None = None, *, usage: UsageTracker | None = None) -> None:
        self.model = model
        self.usage = usage or UsageTracker()
        self.history_turns = history_turns
        """Most recent turns of history a decision reads (None: all of them)."""
        self.last_input_tokens: int | None = None
        """Input tokens the last decision was billed for, as the API reports them."""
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
        turns = [f"{'Agent' if turn['role'] == 'assistant' else 'Caller'}: {turn['content']}" for turn in history]
        if self.history_turns is not None and len(turns) > self.history_turns:
            turns = ["(earlier turns omitted)", *turns[len(turns) - self.history_turns :]]
        conversation = "\n".join(turns)
        # 8kHz mu-law WAV: one byte per sample (the header is negligible).
        self.usage.add("decisions", self.model, requests=1, audio_seconds_sent=len(line_wav) / 8000)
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
        body = response.json()
        self.last_input_tokens = (body.get("usage") or {}).get("total_input_tokens")
        self.usage.add("decisions", self.model, body.get("usage"), responses=1)
        p_interrupt = float(body["answers"][QUESTION]["noul"])
        return ("interrupt" if p_interrupt >= 0.5 else "keep_listening"), p_interrupt

    async def warm_up(self, goal: str) -> None:
        """Open the pooled connection now, so no handshake lands on the first decision."""
        await self.decide(goal, [], WARM_UP_AUDIO)

    async def close(self) -> None:
        await self._client.aclose()
