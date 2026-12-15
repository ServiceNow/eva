"""Barge-in decisions for the cascade caller, over the OpenAI Decisions API."""

from __future__ import annotations

import asyncio
import os

import httpx

OPENAI_API_BASE = "https://api.openai.com/v1"
DECISIONS_PATH = "/decisions"
"""Not a LiteLLM route, so the request goes straight to OpenAI with OPENAI_API_KEY."""

KEEPALIVE = httpx.Limits(max_keepalive_connections=8, keepalive_expiry=300.0)
"""A dedicated pool: decisions must not queue behind reply streams or open a TLS handshake (~100ms)."""

DECISION_INSTRUCTIONS = """You are the caller on a live phone call with a support agent, in any language. \
The agent is speaking; you read a noisy live transcript of their unfinished line, whose last words may still change.

Keep listening by default. Cut in only when something ALREADY FULLY HEARD would derail your call:
1. Wrong caller detail. The agent reads back or uses a detail of yours (name, code, ID, date, time, flight, \
amount, item) that is clearly not yours and acts on it, or stops reading an identifier after a small part and \
moves on.
2. Failed lookup on a wrong value. The agent reports that a search or check on a value that is not yours failed.
3. Unwanted action. The agent reports doing, or announces starting, something you did not agree to or that \
breaks a MUST HAVE in your goal, including a transfer or handoff you refused or have not yet answered.
4. Contradiction. The agent states a key fact that plainly conflicts with what it or you said earlier.

Not reasons: transcript noise (one or two letters or digits off, similar-sounding names, garbled but \
recognisable numbers); correct read-backs; describing your current record; questions, offers, options, fees \
or policies; a failed lookup on a value that is yours; anything you can simply answer after the line.

Timing. Cut in on the agent's report, not your prediction of it. A suspicious read-back is not yet a reason: \
wait for what the agent did with it (lookup result, action, transfer). The reporting clause must be complete: \
it ends with sentence punctuation, or a new clause has begun, even if you can guess its ending. Then cut in \
right away. If you cannot name the exact heard words and the fact they break, keep listening. What should the \
caller do at this moment?"""


DECISION_CHOICES = [
    {
        "value": "interrupt",
        "description": "A completed clause already heard reports something that derails the call: a wrong or "
        "cut-short caller detail acted on, a failed lookup on a value that is not yours, an action or transfer "
        "you did not agree to, or a plain contradiction of a key fact.",
    },
    {
        "value": "keep_listening",
        "description": "The default. Nothing reported derails the call, or the reporting clause is still being "
        "spoken.",
    },
]


class DecisionsInterruptor:
    """Asks whether the caller should cut in on the agent's in-progress line."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._choices = DECISION_CHOICES
        self._client = httpx.AsyncClient(
            base_url=OPENAI_API_BASE,
            headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"},
            timeout=10.0,
            limits=KEEPALIVE,
        )

    async def decide(self, goal: str, history: list[dict[str, str]], transcript: str) -> tuple[str, float]:
        """Return (choice, P(interrupt)) for the agent's line as heard so far.

        ``history`` is the conversation the caller has had so far, in conversation-truth roles
        ("assistant" is the agent); ``transcript`` is the in-progress line, partial included.
        """
        conversation = "\n".join(
            f"{'Agent' if turn['role'] == 'assistant' else 'Caller'}: {turn['content']}" for turn in history
        )
        response = await self._client.post(
            DECISIONS_PATH,
            json={
                "model": self.model,
                "input": f"<user_goal>\n{goal}\n</user_goal>\n\n<conversation>\n{conversation}\n</conversation>"
                f"\n\nAgent (speaking now): {transcript}",
                "questions": [
                    {
                        "type": "choice",
                        "name": "action",
                        "instructions": DECISION_INSTRUCTIONS,
                        "choices": self._choices,
                    }
                ],
            },
        )
        response.raise_for_status()
        answer = response.json()["answers"][0]
        if answer.get("type") == "refusal":
            raise RuntimeError(f"Decisions API refused: {answer}")
        probabilities = {p["value"]: float(p["probability"]) for p in answer.get("probabilities") or []}
        return str(answer.get("choice", "")), probabilities.get("interrupt", 0.0)

    async def warm_up(self, goal: str, *, connections: int = 1) -> None:
        """Open ``connections`` pooled connections now, so no handshake lands on a barge-in."""
        await asyncio.gather(*(self.decide(goal, [], "Hello.") for _ in range(connections)))

    async def close(self) -> None:
        await self._client.aclose()
