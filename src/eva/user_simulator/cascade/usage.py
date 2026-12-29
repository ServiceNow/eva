"""Billable usage of the cascade caller, summed per component and model so a run can be priced.

Each call writes ``USAGE_FILE`` into its record directory, and ``aggregate_usage`` sums those over a run.
Only quantities are recorded (requests, tokens, characters, audio seconds); prices are left to the reader.

Components: ``caller_llm`` (regular turns), ``barge_in_reply`` and ``barge_in_cache_warm`` (Realtime),
``decisions``, ``stt`` and ``tts``. A request that never reported usage (cancelled, failed or closed first)
shows as ``requests`` exceeding ``responses``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from eva.utils.logging import get_logger

logger = get_logger(__name__)

USAGE_FILE = "user_simulator_usage.json"


class UsageTracker:
    """Running totals of one call's billable usage."""

    def __init__(self) -> None:
        self.totals: defaultdict[str, defaultdict[str, defaultdict[str, float]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(int))
        )
        """component -> model -> quantity -> total."""

    def add(self, component: str, model: str, usage: Any = None, **counts: float | None) -> None:
        """Add ``counts``, and every number in a provider's ``usage`` object, to a component's totals."""
        bucket = self.totals[component][model]
        for name, value in [*_numbers(usage), *counts.items()]:
            if value is not None:
                bucket[name] += value

    def save(self, path: Path) -> None:
        """Write the totals; a failure is logged and never fails the call."""
        if not self.totals:
            return
        try:
            path.write_text(json.dumps(self.totals, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning(f"Could not save user simulator usage to {path}: {exc}")


def _numbers(usage: Any, prefix: str = "") -> list[tuple[str, float]]:
    """The numeric fields of a provider usage object, nested names joined with dots.

    Entries of a per-modality list (``[{"modality": "audio", "tokens": 5}]``) are named by their modality.
    """
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    if isinstance(usage, bool) or usage is None:
        return []
    if isinstance(usage, int | float):
        return [(prefix, usage)]
    if isinstance(usage, list):
        return [
            pair
            for entry in usage
            if isinstance(entry, dict) and "modality" in entry
            for pair in _numbers(entry, f"{prefix}.{str(entry['modality']).lower()}")
        ]
    if isinstance(usage, dict):
        return [pair for key, value in usage.items() for pair in _numbers(value, f"{prefix}.{key}" if prefix else key)]
    return []


def aggregate_usage(records_dir: Path) -> dict[str, Any] | None:
    """Sum the usage of every conversation under ``records_dir``, failed and rerun attempts included.

    Returns None when no conversation recorded any.
    """
    total = UsageTracker()
    conversations = 0
    for path in sorted(records_dir.glob(f"*/{USAGE_FILE}")):
        try:
            components = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"Skipping unreadable user simulator usage {path}: {exc}")
            continue
        conversations += 1
        for component, models in components.items():
            for model, quantities in models.items():
                total.add(component, model, **quantities)
    if not conversations:
        return None
    return {"conversations": conversations, "components": total.totals}
