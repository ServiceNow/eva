"""Shared base for delegation assistant servers.

A delegation server runs two models behind one session: a frontend voice model talks with the caller and
delegates requests to a backend (delegation) Responses model, which picks and calls EVA's tools; the voice
model speaks the backend's answer. GPT-Live (``openai_live``) and Muse Realtime Voice (``muse_realtime_voice``)
work this way. ``DelegationAssistantServer`` owns everything but the wire protocol, so a new provider only adds
its SDK calls:

- prompts: both models get the regular realtime system prompt (``realtime_agent.system_prompt``, with the agent
  instructions and the language addendum, as every S2S server), followed by the voice model's or the delegation
  model's addendum (``delegation_agent`` in ``configs/prompts/simulation.yaml``). The only provider-specific text
  is ``_delegate_action``, how that provider's voice model delegates. Judges see the agent instructions and both
  addenda (``judge_instructions``), the same for every provider;
- configuration: ``s2s_params.delegation_model`` and ``delegation_reasoning_effort`` (per-provider defaults),
  the backend's function tools and the parallel tool call setting;
- the backend step loop: tool calls start when they arrive and run concurrently; when the step ends their
  outputs are sent in call order and the delegation is continued once. A failed step gets its outputs and is
  retried (backing off when rate limited); any other unfinished step drops its calls;
- bookkeeping: the ``delegation_session``, ``delegation`` and ``delegation_response_done`` framework-log records
  (read by the ``delegation_rate`` metric) and ``provider_events.jsonl``, the session's non-audio events in both
  directions;
- the greeting text and the session task loop.

A subclass implements ``_send_tool_output``, ``_continue_delegation`` and ``_send_greeting`` and calls
``_record_delegation_session``, ``_record_delegation_created``, ``_on_delegated_tool_call`` and
``_on_delegation_step_done`` from its event handling.
"""

import asyncio
import json
import re
import time
from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from eva.assistant.base_server import AbstractAssistantServer
from eva.models.agents import AgentConfig
from eva.utils.logging import get_logger
from eva.utils.prompt_manager import PromptManager

logger = get_logger(__name__)

# Frameworks whose server class is a DelegationAssistantServer.
DELEGATION_FRAMEWORKS = frozenset({"openai_live", "muse_realtime_voice"})
EVENT_LOG_NAME = "provider_events.jsonl"
# A failed backend step (e.g. a backend API error) is retried this many times.
MAX_STEP_RETRIES = 2
# A rate-limited backend step is retried after each of these delays.
RATE_LIMIT_RETRY_DELAYS_S = (2.0, 4.0, 8.0)
# Assistant speech is one turn until a tool call, the caller speaking, or this long without assistant speech.
ASSISTANT_TURN_QUIET_MS = 1500
# What judges are told the voice model does to delegate, in place of a provider's mechanism.
NEUTRAL_DELEGATE_ACTION = "hand the request to the delegation model"


_SENTENCE_END = re.compile(r"(?<=\.)\s")


def tool_summaries(agent: AgentConfig) -> str:
    """One line per tool for the voice model's prompt: its function name and the first sentence of its description."""
    return "\n".join(
        f"- {tool.function_name}: {_SENTENCE_END.split(tool.description.strip(), maxsplit=1)[0]}"
        for tool in agent.tools
    )


def build_delegation_addenda(agent: AgentConfig, backchanneling: str, delegate_action: str) -> tuple[str, str]:
    """The (voice model, delegation model) addenda that follow the realtime system prompt."""
    prompts = PromptManager()
    frontend = prompts.get_prompt(
        "delegation_agent.frontend_addendum",
        backchannel_policy=prompts.get_prompt(f"delegation_agent.backchannel_policy.{backchanneling}"),
        tool_list=tool_summaries(agent),
        delegate_action=delegate_action,
    )
    return frontend.strip(), prompts.get_prompt("delegation_agent.backend_addendum").strip()


def judge_instructions(agent_instructions: str, agent: AgentConfig, backchanneling: str) -> str:
    """The agent-instructions text judge metrics see for a delegation run, the same for every provider."""
    frontend, backend = build_delegation_addenda(agent, backchanneling, NEUTRAL_DELEGATE_ACTION)
    note = PromptManager().get_prompt(
        "delegation_agent.judge_note", frontend_addendum=frontend, backend_addendum=backend
    )
    return f"{agent_instructions.strip()}\n\n{note.strip()}"


def build_function_tools(agent: AgentConfig) -> list[dict[str, Any]]:
    """Convert agent tools to the flat function-tool format used in ``delegation.responses.tools``."""
    return [
        {
            "type": "function",
            "name": tool.function_name,
            "description": f"{tool.name}: {tool.description}",
            "parameters": {
                "type": "object",
                "properties": tool.get_parameter_properties(),
                "required": tool.get_required_param_names(),
            },
        }
        for tool in agent.tools
    ]


def optional_param_names(agent: AgentConfig) -> dict[str, set[str]]:
    """Optional parameter names per tool function name."""
    return {
        tool.function_name: {p if isinstance(p, str) else p.name for p in tool.optional_parameters}
        for tool in agent.tools
    }


def drop_empty_optional_args(arguments: dict[str, Any], optional: set[str]) -> tuple[dict[str, Any], list[str]]:
    """Remove optional arguments the backend model sent as "" or null.

    The delegation model fills optional parameters it means to omit with empty strings (for example
    ``rebook_flight(flight_number="")``), which the tools reject as invalid values; it then retried the
    same call 26 times in one trial. Empty required arguments are kept so the tool reports them.
    """
    dropped = [k for k, v in arguments.items() if k in optional and v in ("", None)]
    return {k: v for k, v in arguments.items() if k not in dropped}, dropped


def parse_tool_arguments(arguments_raw: Any) -> dict[str, Any]:
    """Parse function arguments, falling back to an empty object for anything that is not a JSON object."""
    if isinstance(arguments_raw, dict):
        return arguments_raw
    if not isinstance(arguments_raw, str):
        return {}
    try:
        arguments = json.loads(arguments_raw or "{}")
    except json.JSONDecodeError:
        return {}
    return arguments if isinstance(arguments, dict) else {}


@dataclass
class _DelegatedCall:
    """A backend tool call: it runs as soon as it arrives; its output is sent when its step ends."""

    call_id: str
    name: str
    task: asyncio.Task[Any]


class DelegationAssistantServer(AbstractAssistantServer):
    """Base class for assistant servers whose voice model delegates tool use to a backend Responses model.

    A server that reuses another server's protocol handling lists this class first, e.g.
    ``class MuseRealtimeVoiceAssistantServer(DelegationAssistantServer, OpenAIRealtimeAssistantServer)``.
    """

    _service_name: str
    # How this provider's voice model delegates, completing "To delegate, ..." in the voice model's addendum.
    _delegate_action: str
    # Defaults for s2s_params.delegation_model / delegation_reasoning_effort; a None model makes the param required.
    _default_delegation_model: str | None = None
    _default_delegation_reasoning_effort: str | None = None
    # Used when pipeline_config.parallel_tool_calls is unset; None leaves it to the API.
    _default_parallel_tool_calls: bool | None = None
    # Event types not written to provider_events.jsonl: audio (saved as WAV files) and per-token deltas.
    _unlogged_event_types: frozenset[str] = frozenset()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        s2s = self.pipeline_config.s2s_params or {}
        for key in ("model", "api_key"):
            if not s2s.get(key):
                raise ValueError(f"s2s_params.{key} is required for {self._service_name}")
        self._model: str = s2s["model"]

        delegation_model = self._delegation_param("model") or self._default_delegation_model
        if not delegation_model:
            raise ValueError(f"s2s_params.delegation_model is required for {self._service_name}")
        self._delegation_model: str = delegation_model
        self._delegation_reasoning_effort: str | None = (
            self._delegation_param("reasoning_effort") or self._default_delegation_reasoning_effort
        )
        parallel = self.pipeline_config.parallel_tool_calls
        self._delegation_parallel_tool_calls: bool | None = (
            parallel if parallel is not None else self._default_parallel_tool_calls
        )
        self._delegation_tools: list[dict[str, Any]] = build_function_tools(self.agent)
        self._optional_params: dict[str, set[str]] = optional_param_names(self.agent)

        system_prompt = self._build_system_prompt()
        frontend, backend = build_delegation_addenda(
            self.agent, self.pipeline_config.backchanneling, self._delegate_action
        )
        self._frontend_instructions = f"{system_prompt.rstrip()}\n\n{frontend}"
        self._backend_instructions = f"{system_prompt.rstrip()}\n\n{backend}"

        self._event_log_path = self.output_dir / EVENT_LOG_NAME
        # delegation id -> monotonic time its delegation was created, to log how long the backend took.
        self._delegation_started: dict[str | None, float] = {}
        self._pending_calls: dict[str | None, list[_DelegatedCall]] = {}
        self._step_retries: dict[str | None, int] = {}
        self._retry_tasks: set[asyncio.Task[None]] = set()

    def _delegation_param(self, name: str) -> Any:
        """``s2s_params.delegation_<name>``, falling back to the older ``backend_<name>``."""
        s2s = self.pipeline_config.s2s_params or {}
        return s2s.get(f"delegation_{name}") or s2s.get(f"backend_{name}")

    def _greeting_text(self) -> str:
        """The instruction that has the voice model speak EVA's greeting."""
        return PromptManager().get_prompt("delegation_agent.greeting", initial_message=self.initial_message).strip()

    # ── Provider primitives ───────────────────────────────────────────

    @abstractmethod
    async def _send_greeting(self, conn: Any) -> None:
        """Have the voice model speak ``_greeting_text()``."""
        ...

    @abstractmethod
    async def _send_tool_output(self, conn: Any, delegation_id: str | None, call_id: str, output: str) -> None:
        """Send one tool call's output (JSON text) to the delegation model."""
        ...

    @abstractmethod
    async def _continue_delegation(self, conn: Any, delegation_id: str | None) -> None:
        """Run the delegation's next backend step (or rerun a failed one)."""
        ...

    # ── Session ───────────────────────────────────────────────────────

    def _reset_delegation_state(self) -> None:
        """Clear per-session delegation state; call when a session starts."""
        for task in [*self._retry_tasks, *(c.task for calls in self._pending_calls.values() for c in calls)]:
            task.cancel()
        self._delegation_started = {}
        self._pending_calls = {}
        self._step_retries = {}
        self._retry_tasks = set()

    async def _run_session_tasks(
        self, tasks: list[asyncio.Task[Any]], *, also_cancel: Iterable[asyncio.Task[Any]] = ()
    ) -> None:
        """Wait until the first session task ends, then cancel the others (and ``also_cancel``)."""
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in [*pending, *also_cancel]:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.error(f"Session task failed: {e}")
        for task in done:
            if not task.cancelled() and task.exception():
                logger.error(f"Session task failed: {task.exception()}")

    def _log_provider_event(self, direction: str, event: dict[str, Any]) -> None:
        """Append one event (``client`` or ``server``) to provider_events.jsonl, without audio or token deltas.

        Conversation items can echo a caller turn's audio as base64 (about 1 MB a turn), so their ``audio`` is dropped.
        """
        if self._event_log_path is None or event.get("type") in self._unlogged_event_types:
            return
        # Providers that wrap backend events (GPT-Live's response.event) are filtered on the inner type too.
        inner = event.get("event")
        if isinstance(inner, dict) and inner.get("type") in self._unlogged_event_types:
            return
        item = event.get("item")
        if isinstance(item, dict) and isinstance(item.get("content"), list):
            content = [
                {k: v for k, v in part.items() if k != "audio"} if isinstance(part, dict) else part
                for part in item["content"]
            ]
            event = {**event, "item": {**item, "content": content}}
        entry = {"ts_ms": int(time.time() * 1000), "dir": direction, "event": event}
        with open(self._event_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    # ── Bookkeeping ───────────────────────────────────────────────────

    def _record_delegation_session(self) -> None:
        """Mark the run as delegation-capable, so delegation_rate can tell "no delegations" from "no delegation"."""
        if self._fw_log:
            self._fw_log.write("delegation_session", {"frame": "delegation_session"})

    def _record_delegation_created(self, delegation_id: str | None, response_id: str | None = None) -> None:
        """Log a new delegation; delegation_rate counts these records per user turn."""
        logger.info(f"Delegation {delegation_id} created")
        self._delegation_started[delegation_id] = time.monotonic()
        if self._fw_log:
            self._fw_log.write(
                "delegation", {"frame": "delegation", "delegation_id": delegation_id, "response_id": response_id}
            )

    def _record_delegation_step_done(
        self,
        delegation_id: str | None,
        status: str | None,
        *,
        output_text: str | None = None,
        error: str | None = None,
    ) -> None:
        """Log the end of one backend step (a Responses response) of a delegation."""
        started = self._delegation_started.get(delegation_id)
        elapsed_s = round(time.monotonic() - started, 3) if started is not None else None
        since = f", {elapsed_s:.1f}s since delegation created" if elapsed_s is not None else ""
        logger.info(
            f"Delegation {delegation_id} step {status}{since}: "
            f"{(output_text or '')[:300]!r}{f' error={error}' if error else ''}"
        )
        if self._fw_log:
            self._fw_log.write(
                "delegation_response_done",
                {
                    "delegation_id": delegation_id,
                    "status": status,
                    "output_text": output_text,
                    "error": error,
                    "elapsed_s": elapsed_s,
                },
            )

    # ── Backend step loop ─────────────────────────────────────────────

    def _on_delegated_tool_call(self, delegation_id: str | None, call_id: str, name: str, arguments_raw: Any) -> None:
        """Start a backend tool call; its output is sent when its step ends."""
        task = asyncio.create_task(self._run_delegated_tool(name, arguments_raw))
        self._pending_calls.setdefault(delegation_id, []).append(_DelegatedCall(call_id, name, task))

    async def _on_delegation_step_done(
        self,
        conn: Any,
        delegation_id: str | None,
        status: str | None,
        *,
        output_text: str | None = None,
        error: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """End one backend step: send its tool outputs, then continue, retry or end the delegation.

        - ``completed``: with tool outputs, the delegation is continued once; without, its answer was final.
        - ``failed``: its outputs are still sent (the tools ran), then the step is retried while retries remain.
        - anything else (``incomplete``, ``superseded``, ...): the step will not continue; its calls are dropped.
        """
        self._record_delegation_step_done(delegation_id, status, output_text=output_text, error=error)
        if status not in ("completed", "failed"):
            self._drop_pending_calls(delegation_id, status)
            return
        sent = await self._send_pending_outputs(conn, delegation_id)
        if status == "completed":
            # The retry budget is per step: after a step succeeds, the next one gets all its retries.
            self._step_retries.pop(delegation_id, None)
            if sent:
                await self._continue_delegation(conn, delegation_id)
            return

        retries = self._step_retries.get(delegation_id, 0)
        rate_limited = "rate_limit" in (error_type or "")
        delays = RATE_LIMIT_RETRY_DELAYS_S if rate_limited else (0.0,) * MAX_STEP_RETRIES
        if retries >= len(delays):
            logger.error(f"Delegation {delegation_id} step failed {retries + 1} times; giving up: {error}")
            return
        self._step_retries[delegation_id] = retries + 1
        logger.warning(f"Retrying delegation {delegation_id} step in {delays[retries]:g} s after: {error}")
        if delays[retries]:
            # In a task, so the session's speech events keep flowing while it waits.
            task = asyncio.create_task(self._retry_step(conn, delegation_id, delays[retries]))
            self._retry_tasks.add(task)
            task.add_done_callback(self._retry_tasks.discard)
        else:
            await self._continue_delegation(conn, delegation_id)

    async def _retry_step(self, conn: Any, delegation_id: str | None, delay: float) -> None:
        """Run the delegation's failed step again after ``delay`` seconds, unless the session has ended."""
        await asyncio.sleep(delay)
        try:
            await self._continue_delegation(conn, delegation_id)
        except Exception as e:
            logger.info(f"Delegation {delegation_id} retry dropped (the session has likely ended): {e}")

    async def _send_pending_outputs(self, conn: Any, delegation_id: str | None) -> int:
        """Send the step's tool outputs in call order; return how many calls it had."""
        pending = self._pending_calls.pop(delegation_id, [])
        for call in pending:
            # _run_delegated_tool turns failures into an output: the backend waits for one for every call.
            result = await call.task
            try:
                await self._send_tool_output(conn, delegation_id, call.call_id, json.dumps(result, ensure_ascii=False))
            except Exception as e:
                logger.error(f"Failed to send output for {call.name} ({call.call_id}): {e}", exc_info=True)
        return len(pending)

    def _drop_pending_calls(self, delegation_id: str | None, status: str | None) -> None:
        """The step will not continue, so its started tool calls have nobody to answer to."""
        pending = self._pending_calls.pop(delegation_id, [])
        for call in pending:
            call.task.cancel()
        if pending:
            logger.error(f"Delegation {delegation_id} step {status}; dropped {len(pending)} pending tool call(s)")

    async def _run_delegated_tool(self, name: str, arguments_raw: Any) -> Any:
        """Run one backend tool call and return its output; failures become an error output.

        The backend waits for an output for every call, so this never raises except on cancellation.
        """
        arguments = parse_tool_arguments(arguments_raw)
        logger.info(f"Tool call: {name}({json.dumps(arguments, ensure_ascii=False)})")
        arguments, dropped = drop_empty_optional_args(arguments, self._optional_params.get(name, set()))
        if dropped:
            logger.info(f"Tool call {name}: dropped empty optional argument(s) {dropped}")
        try:
            result = await self.execute_tool(name, arguments)
        except asyncio.CancelledError:
            # execute_tool already recorded the call, so complete the audit pair before re-raising.
            self.audit_log.append_tool_response(
                name, {"status": "error", "error_type": "cancelled", "message": "Tool execution was cancelled"}
            )
            raise
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}", exc_info=True)
            result = {"status": "error", "error_type": "execution_error", "message": f"Tool {name} failed: {e}"}
            self.audit_log.append_tool_response(name, result)
        if self._fw_log:
            self._fw_log.write(
                "tool_call", {"frame": "tool_call", "tool_name": name, "arguments": arguments, "result": result}
            )
        return result
