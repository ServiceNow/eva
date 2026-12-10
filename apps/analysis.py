#!/usr/bin/env python3
"""Streamlit Analysis App for EVA benchmark results.

Visualizes benchmark outputs including transcripts, metrics, conversation traces,
and audio. Supports cross-run comparison, run-level overviews, and per-record
detail exploration.

Usage:
    streamlit run src/eva/app/analysis.py
"""

import html
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from diff_viewer import diff_viewer
from statsmodels.stats.multitest import multipletests

import eva.metrics  # noqa: F401
from apps.audio_plots import preload_audio_data, render_audio_analysis_tab
from eva.metrics.registry import get_global_registry
from eva.models.record import EvaluationRecord
from eva.models.results import ConversationResult, RecordMetrics
from eva.utils.bootstrap import paired_bootstrap_ci, paired_permutation_pvalue, run_seed

# ============================================================================
# Configuration
# ============================================================================

_DEFAULT_OUTPUT_DIR = os.environ.get("EVA_OUTPUT_DIR", "output")


def _build_metric_group_map() -> dict[str, str]:
    """Build metric name -> display category mapping from the metric registry."""
    registry = get_global_registry()
    return {
        # Normalize category to title case, take first segment if compound
        name: getattr(metric_class, "category", "other").split("/")[0].replace("_", " ").strip().title()
        for name, metric_class in registry.get_all().items()
    }


_METRIC_GROUP: dict[str, str] = _build_metric_group_map()

# Ordered categories for display; anything not listed sorts to the end
_CATEGORY_ORDER = ["Accuracy", "Experience", "Conversation Quality", "Diagnostic", "Validation"]

# Per-turn metrics keyed by the role they apply to
_KNOWN_PER_TURN_METRICS: dict[str, str] = {
    "transcription_accuracy_key_entities": "user",
    "stt_wer": "user",
    "agent_speech_fidelity": "assistant",
    "user_speech_fidelity": "user",
    "turn_taking": "assistant",
    "speech_fluency": "assistant",
    "llm_to_tts_accuracy": "assistant",
    "conciseness": "assistant",
    "speakability": "assistant",
    "conversation_progression": "assistant",
}

_ACRONYMS = {"tts", "stt", "wer", "llm", "db"}

# Categories to include in bar charts (exclude Diagnostic/Validation)
_BAR_CHART_CATEGORIES = {"Accuracy", "Experience"}

_CATEGORY_COLORS = {
    "Accuracy": "#3366CC",
    "Experience": "#FF9900",
    "Conversation Quality": "#22AA99",
    "Diagnostic": "#994499",
    "Validation": "#999999",
    "Other": "#AAAAAA",
}

_NON_NORMALIZED_METRICS = {
    "response_speed",
    "tool_call_validity__num_tool_calls",
    "time_to_completion",
    "turns_to_completion",
}

# Axis title + hover suffix for non-normalized metrics. Sub-metrics fall back to their parent's entry.
_NON_NORMALIZED_UNITS: dict[str, tuple[str, str]] = {
    "response_speed": ("Seconds", "s"),
    "tool_call_validity__num_tool_calls": ("Count", ""),
    "time_to_completion": ("Seconds", "s"),
    "turns_to_completion": ("Turns", ""),
}


def _non_normalized_unit(name: str) -> tuple[str, str]:
    """Return (x-axis title, hover suffix) for a non-normalized metric."""
    if name in _NON_NORMALIZED_UNITS:
        return _NON_NORMALIZED_UNITS[name]
    parent = name.split("__", 1)[0]
    return _NON_NORMALIZED_UNITS.get(parent, ("Value", ""))


# Prefix shown in front of metric labels when the metric is lower-is-better.
_LOWER_IS_BETTER_PREFIX = "↓ "


def _is_lower_is_better(name: str) -> bool:
    """Return True if a metric or sub-metric reads lower-is-better.

    Parent metric direction comes from the metric class (via the registry).
    Sub-metric direction is derived from the key suffix: ``_rate`` → lower is
    better, ``_accuracy`` → higher is better, otherwise inherit the parent.
    Sub-metric keys are encoded as ``<parent>__<sub_key>`` in the analysis app.
    """
    parent, _, sub_key = name.partition("__")
    metric_class = get_global_registry().get(parent)
    parent_higher_is_better = True if metric_class is None else metric_class.higher_is_better
    if not sub_key:
        return not parent_higher_is_better
    if sub_key.endswith("_rate"):
        return True
    if sub_key.endswith("_accuracy"):
        return False
    return not parent_higher_is_better


# EVA composite scores to show in the bar chart
_EVA_BAR_COMPOSITES = ["EVA-A_pass", "EVA-X_pass", "EVA-A_mean", "EVA-X_mean"]

_EVA_COMPOSITE_DISPLAY = {
    "EVA-A_pass": "EVA-A pass@1",
    "EVA-X_pass": "EVA-X pass@1",
    "EVA-A_mean": "EVA-A Mean",
    "EVA-X_mean": "EVA-X Mean",
}


_RE_NUMBER = re.compile(r"(\d+)")


def split_numbers(s: str) -> list[str | int]:
    """Split a string into a list of parts, with numbers converted to `int`.

    This function may be used as the `key` to sort strings in a natural order similar to files in macOS's Finder.

    Args:
        s: A string that may contain numbers. For example, `"$42k"`.

    Returns:
        A list of parts, with numbers converted to `int`. For example, `["$", 42, "k"]`.
    """
    parts = _RE_NUMBER.split(s)
    parts[1::2] = map(int, parts[1::2])
    return parts


# ============================================================================
# Data Loading
# ============================================================================


def get_run_directories(output_dir: Path) -> list[Path]:
    """Get all run directories in output_dir, sorted newest first."""
    if not output_dir.exists():
        return []
    run_dirs = [d for d in output_dir.iterdir() if d.is_dir() and (d / "records").exists()]
    return sorted(run_dirs, key=lambda d: d.name, reverse=True)


def _system_name_from_run(run_dir: Path) -> str:
    """Extract the system name used to deduplicate runs in filter_latest_runs.

    For suffixed folders (<timestamp>_<system>) returns the suffix directly.
    For timestamp-only folders, derives the system name from config.json so
    that two runs with different LLMs (e.g. claude-haiku-4-5 vs
    claude-haiku-4-5-no-reasoning) are treated as distinct systems, and
    multiple runs of the same model are deduplicated to the latest.
    """
    m = re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+_(.+)$", run_dir.name)
    if m:
        return m.group(1)
    config = _load_run_config(run_dir)
    return _model_suffix_from_config(config) or run_dir.name


def filter_latest_runs(run_dirs: list[Path]) -> list[Path]:
    """Keep only the most recent run per (system name, domain) combination.

    Assumes run_dirs is already sorted newest-first (as returned by
    get_run_directories), so the first occurrence of each (system, domain) wins.
    Including domain in the key prevents collapsing runs of the same system on
    different datasets (e.g., airline vs medical_hr).
    """
    seen: set[tuple[str, str]] = set()
    result = []
    for d in run_dirs:
        key = (_system_name_from_run(d), _domain_from_config(_load_run_config(d)))
        if key not in seen:
            seen.add(key)
            result.append(d)
    return result


def get_record_directories(run_dir: Path) -> list[Path]:
    """Get all record directories in a run, sorted by record ID."""
    records_dir = run_dir / "records"
    if not records_dir.exists():
        return []
    return sorted([d for d in records_dir.iterdir() if d.is_dir()], key=lambda d: split_numbers(d.name))


def load_record_result(record_dir: Path) -> ConversationResult | None:
    """Load ConversationResult from result.json."""
    result_path = record_dir / "result.json"
    if not result_path.exists():
        return None
    try:
        with open(result_path) as f:
            return ConversationResult(**json.load(f))
    except Exception as e:
        print(f"Failed to load result.json: {e}", file=sys.stderr)
        return None


def load_record_metrics(record_dir: Path) -> RecordMetrics | None:
    """Load RecordMetrics from metrics.json."""
    metrics_path = record_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    try:
        with open(metrics_path) as f:
            return RecordMetrics(**json.load(f))
    except Exception as e:
        print(f"Failed to load metrics.json: {e}", file=sys.stderr)
        return None


def load_evaluation_record(run_dir: Path, record_id: str) -> EvaluationRecord | None:
    """Load EvaluationRecord from dataset referenced in config."""
    config_path = run_dir / "config.json"
    dataset_path = None
    if config_path.exists():
        try:
            with open(config_path) as f:
                config = json.load(f)
                dataset_path = Path(config.get("dataset_path", ""))
        except Exception:
            pass

    if not dataset_path or not dataset_path.exists():
        return None

    try:
        records = EvaluationRecord.load_dataset(dataset_path)
        for record in records:
            if record.id == record_id:
                return record
        return None
    except Exception as e:
        print(f"Failed to load dataset: {e}", file=sys.stderr)
        return None


def _load_run_config(run_dir: Path) -> dict:
    """Load config.json for a run."""
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            with open(config_path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _domain_from_config(run_config: dict) -> str:
    """Return the dataset domain for a run, defaulting to 'airline' when absent."""
    return run_config.get("domain") or "airline"


def _load_metrics_summary(run_dir: Path) -> dict:
    """Load metrics_summary.json for a run."""
    path = run_dir / "metrics_summary.json"
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _load_evaluation_summary(run_dir: Path) -> dict:
    """Load evaluation_summary.json for a run."""
    path = run_dir / "evaluation_summary.json"
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def format_transcript(transcript_path: Path) -> pd.DataFrame:
    """Load and format transcript.jsonl as a DataFrame."""
    if not transcript_path.exists():
        return pd.DataFrame()
    try:
        with open(transcript_path) as f:
            entries = [json.loads(line) for line in f if line.strip()]
        if not entries:
            return pd.DataFrame()
        df = pd.DataFrame(entries)
        cols = [c for c in ["timestamp", "role", "content"] if c in df.columns]
        cols.extend(c for c in df.columns if c not in cols)
        return df[cols] if cols else df
    except Exception as e:
        print(f"Failed to load transcript: {e}", file=sys.stderr)
        return pd.DataFrame()


# ============================================================================
# Helpers
# ============================================================================


def _is_sub_metric(name: str) -> bool:
    """Return True if the metric name is a sub-metric (contains __ separator)."""
    return "__" in name


def _sort_metrics_by_category(metric_names: list[str]) -> list[str]:
    """Group metric names by category while preserving input order within each category.

    Python's ``sorted`` is stable, so keying on the category index only keeps the
    relative order of items that share a category (e.g., the insertion order from
    ``_collect_run_metrics``, which already matches each metric's ``sub_metrics`` order).
    """

    def _sort_key(m: str) -> int:
        cat = _METRIC_GROUP.get(m, "Other")
        return _CATEGORY_ORDER.index(cat) if cat in _CATEGORY_ORDER else len(_CATEGORY_ORDER)

    return sorted(metric_names, key=_sort_key)


def _direction_prefix(name: str) -> str:
    """Return the lower-is-better prefix (e.g. ``"↓ "``) if applicable, else ``""``."""
    return _LOWER_IS_BETTER_PREFIX if _is_lower_is_better(name) else ""


def _make_category_header_rename(metric_names: list[str]) -> dict[str, str]:
    """Prefix metric names with their category for display."""
    return {m: f"[{_METRIC_GROUP.get(m, 'Other')}] {_direction_prefix(m)}{m}" for m in metric_names}


def _format_metric_name(name: str) -> str:
    """Format a metric name for display, preserving acronyms."""
    parts = name.split("_")
    formatted = " ".join(p.upper() if p.lower() in _ACRONYMS else p.capitalize() for p in parts)
    return f"{_direction_prefix(name)}{formatted}"


def _score_color(score: float | None) -> str:
    """Return a hex color for a normalized score."""
    if score is None:
        return "#888"
    if score >= 0.8:
        return "#4caf50"
    if score >= 0.5:
        return "#ff9800"
    return "#f44336"


def _classify_metrics(
    metrics: RecordMetrics,
) -> tuple[dict[str, dict], dict[str, dict[str, dict]], dict[str, dict[str, dict]]]:
    """Split metrics into conversation-level, user per-turn, and assistant per-turn."""
    conversation_metrics: dict[str, dict] = {}
    user_per_turn: dict[str, dict[str, dict]] = {}
    assistant_per_turn: dict[str, dict[str, dict]] = {}

    for name, metric_score in metrics.metrics.items():
        details = metric_score.details or {}
        per_turn_keys = [k for k in details if k.startswith("per_turn")]
        known_role = _KNOWN_PER_TURN_METRICS.get(name)

        if per_turn_keys or (known_role and not details):
            entry = {
                "score": metric_score.score,
                "normalized_score": metric_score.normalized_score,
                "details": details,
                "sub_metrics": getattr(metric_score, "sub_metrics", None),
            }
            role = known_role or "user"
            if role == "assistant":
                assistant_per_turn[name] = entry
            else:
                user_per_turn[name] = entry
        else:
            conversation_metrics[name] = {
                "score": metric_score.score,
                "normalized_score": metric_score.normalized_score,
                "details": details,
                "error": metric_score.error,
            }

    return conversation_metrics, user_per_turn, assistant_per_turn


def _get_turn_metric_info(turn_id: int, per_turn_metrics: dict[str, dict]) -> list[dict]:
    """Get per-turn metric info (rating, explanation) for a given turn_id."""
    results = []
    tid = str(turn_id)
    for metric_name, metric_data in per_turn_metrics.items():
        details = metric_data["details"]
        rating = None
        explanation = ""

        if metric_name == "turn_taking":
            score = (details.get("per_turn_score") or {}).get(tid)
            if score is None:
                continue
            reason = (details.get("per_turn_reason") or {}).get(tid, "")
            evidence = (details.get("per_turn_evidence") or {}).get(tid, {}) or {}
            # Compose a short summary: reason + primary timing value.
            if reason == "latency" and "latency_ms" in evidence:
                short = f"latency {evidence['latency_ms']:.0f}ms"
            elif reason == "agent_interrupt" and "overlap_ms" in evidence:
                short = f"agent interrupt (overlap {evidence['overlap_ms']:.0f}ms)"
            elif reason == "backchannel" and "post_interrupt_latency_ms" in evidence:
                short = f"backchannel (response {evidence['post_interrupt_latency_ms']:.0f}ms after user)"
            elif reason == "user_interrupt" and "yield_ms" in evidence:
                short = f"user interrupt (yield {evidence['yield_ms']:.0f}ms)"
            elif reason == "dual_interrupt":
                o = evidence.get("overlap_ms")
                y = evidence.get("yield_ms")
                short = (
                    f"dual interrupt (overlap {o:.0f}ms, yield {y:.0f}ms)"
                    if o is not None and y is not None
                    else "dual interrupt"
                )
            else:
                short = reason or "turn"
            results.append(
                {
                    "metric_name": metric_name,
                    "short_name": short,
                    "rating": score,
                    "explanation": "",
                }
            )
            continue

        if "per_turn_ratings" in details and tid in details["per_turn_ratings"]:
            rating = details["per_turn_ratings"][tid]
        elif "per_turn_normalized" in details and tid in details["per_turn_normalized"]:
            rating = details["per_turn_normalized"][tid]
        elif "per_turn_wer" in details and tid in details["per_turn_wer"]:
            wer = details["per_turn_wer"][tid]
            rating = round(1.0 - wer, 3) if wer is not None else None

        if "per_turn_explanations" in details and tid in details["per_turn_explanations"]:
            explanation = details["per_turn_explanations"][tid]

        if rating is None:
            continue

        short_name = metric_name.replace("transcription_accuracy_", "").replace("_", " ")
        results.append(
            {
                "metric_name": metric_name,
                "short_name": short_name,
                "rating": rating,
                "explanation": explanation,
            }
        )
    return results


def _render_turn_metric_badges(turn_metrics: list[dict]) -> str:
    """Build HTML badge strings from turn metric info."""
    badges = []
    for info in turn_metrics:
        color = _score_color(info["rating"])
        tooltip = html.escape(info["explanation"], quote=True).replace("$", "&#36;") if info["explanation"] else ""
        badges.append(
            f'<span title="{tooltip}" style="display:inline-block; background:{color}22; '
            f"color:{color}; border:1px solid {color}44; border-radius:4px; "
            f'padding:1px 6px; margin:2px 4px 2px 0; font-size:0.75em; cursor:help;">'
            f"{info['short_name']}: {info['rating']:.2f}</span>"
        )
    return "".join(badges)


def _get_record_data_dirs(record_dir: Path) -> list[tuple[str, Path]]:
    """Get data directories for a record, handling trial/non-trial layouts."""
    trial_dirs = []
    if record_dir.exists():
        trial_dirs = sorted(
            [
                d
                for d in record_dir.iterdir()
                if d.is_dir() and any(f for f in d.iterdir() if f.suffix in (".json", ".wav", ".jsonl"))
            ],
            key=lambda d: split_numbers(d.name),
        )
    if trial_dirs:
        return [(d.name, d) for d in trial_dirs]
    return [("", record_dir)]


def _extract_model_details(run_config: dict) -> dict[str, str]:
    """Extract model details from a run config into a flat dict for display."""
    model_cfg = run_config.get("pipeline") or run_config.get("model") or {}
    details: dict[str, str] = {}

    # Speech-to-speech
    s2s = model_cfg.get("s2s") or model_cfg.get("realtime_model") or ""
    if s2s:
        s2s_params = model_cfg.get("s2s_params") or {}
        label = s2s_params.get("alias") or s2s_params.get("model") or s2s
        details["S2S"] = label
    else:
        # Audio LLM
        audio_llm = model_cfg.get("audio_llm") or ""
        if audio_llm:
            audio_llm_params = model_cfg.get("audio_llm_params") or {}
            details["Audio LLM"] = audio_llm_params.get("alias") or audio_llm_params.get("model") or audio_llm
        else:
            # Cascade: LLM
            llm = model_cfg.get("llm") or model_cfg.get("llm_model") or ""
            if llm:
                details["LLM"] = llm

        # STT (cascade only, not S2S/AudioLLM)
        if not audio_llm:
            stt = model_cfg.get("stt") or model_cfg.get("stt_model") or ""
            if stt:
                stt_params = model_cfg.get("stt_params") or {}
                label = stt_params.get("alias") or stt_params.get("model") or stt
                details["STT"] = f"{stt} ({label})" if label != stt else stt

        # TTS (cascade and AudioLLM)
        tts = model_cfg.get("tts") or model_cfg.get("tts_model") or ""
        if tts:
            tts_params = model_cfg.get("tts_params") or {}
            label = tts_params.get("alias") or tts_params.get("model") or tts
            details["TTS"] = f"{tts} ({label})" if label != tts else tts

    # Turn strategy
    turn_strategy = model_cfg.get("turn_strategy")
    if turn_strategy:
        details["Turn Strategy"] = turn_strategy

    return details


def _model_suffix_from_config(run_config: dict) -> str:
    """Build a short model suffix from config.json, mirroring folder naming on newer runs."""
    model_cfg = run_config.get("pipeline") or run_config.get("model") or {}
    if not model_cfg:
        return ""

    # Speech-to-speech
    s2s = model_cfg.get("s2s") or model_cfg.get("realtime_model") or ""
    if s2s:
        s2s_params = model_cfg.get("s2s_params") or {}
        parts = [s2s_params.get("alias") or s2s_params.get("model") or s2s]
        return "_".join(p for p in parts if p)

    # Audio LLM (2-part)
    audio_llm = model_cfg.get("audio_llm") or ""
    if audio_llm:
        audio_llm_params = model_cfg.get("audio_llm_params") or {}
        tts_params = model_cfg.get("tts_params") or {}
        parts = [
            audio_llm_params.get("alias") or audio_llm_params.get("model") or audio_llm,
            tts_params.get("alias") or tts_params.get("model") or model_cfg.get("tts") or "",
        ]
        return "_".join(p for p in parts if p)

    # Cascade (stt + llm + tts)
    stt_params = model_cfg.get("stt_params") or {}
    tts_params = model_cfg.get("tts_params") or {}
    parts = [
        stt_params.get("alias") or stt_params.get("model") or model_cfg.get("stt") or model_cfg.get("stt_model") or "",
        model_cfg.get("llm") or model_cfg.get("llm_model") or "",
        tts_params.get("alias") or tts_params.get("model") or model_cfg.get("tts") or model_cfg.get("tts_model") or "",
    ]
    return "_".join(p for p in parts if p)


_TIMESTAMP_RUN_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+)_(.+)$")
_TIMESTAMP_ONLY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+)$")


def _get_system_and_timestamp(run_name: str, run_config: dict) -> tuple[str, str]:
    """Return (system_name, timestamp) for a run."""
    m = _TIMESTAMP_RUN_RE.match(run_name)
    if m:
        return m.group(2), m.group(1)
    # Timestamp-only directory (no system name suffix) — still extract the timestamp
    m = _TIMESTAMP_ONLY_RE.match(run_name)
    if m:
        suffix = _model_suffix_from_config(run_config)
        return suffix or "", m.group(1)
    suffix = _model_suffix_from_config(run_config)
    if suffix and suffix not in run_name:
        return f"{suffix} ({run_name})", ""
    return run_name, ""


def _get_run_label(run_name: str, run_config: dict) -> str:
    """Build a display label for a run (used for chart legends)."""
    system, timestamp = _get_system_and_timestamp(run_name, run_config)
    return f"{system} ({timestamp})" if timestamp else system


def _color_cell(val):
    """Color-code a metric cell value. Uses semi-transparent backgrounds for dark/light mode compat."""
    if pd.isna(val):
        return "background-color: rgba(128, 128, 128, 0.15)"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val >= 0.8:
            return "background-color: rgba(76, 175, 80, 0.2)"
        elif val >= 0.5:
            return "background-color: rgba(255, 152, 0, 0.2)"
        else:
            return "background-color: rgba(244, 67, 54, 0.2)"
    return ""


def _collect_run_metrics(run_dir: Path) -> tuple[list[dict], list[str]]:
    """Collect all metrics rows for a run. Returns (rows, metric_names).

    Column order is preserved in first-seen insertion order so each metric's
    ``sub_metrics`` dict drives the column layout (alphabetical sorting would
    scramble logical groupings like `mean_latency_ms, p50, p90, on_time_rate, ...`).

    Rows are marked with ``_is_failed_attempt=True`` when either the directory
    is named ``*_failed_attempt_*`` or the output_id appears in the run's
    ``failed_record_ids`` (covers final failures the orchestrator may have left
    at the original path).
    """
    record_dirs = get_record_directories(run_dir)
    summary_failed_ids = set((_load_evaluation_summary(run_dir).get("simulation") or {}).get("failed_record_ids") or [])
    rows: list[dict] = []
    ordered_names: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name not in seen:
            seen.add(name)
            ordered_names.append(name)

    for record_dir in record_dirs:
        record_id = record_dir.name
        data_dirs = _get_record_data_dirs(record_dir)

        for trial_label, data_path in data_dirs:
            metrics = load_record_metrics(data_path)
            if not metrics:
                continue

            output_id = f"{record_id}/{trial_label}" if trial_label else record_id
            is_failed_attempt = (
                "_failed_attempt_" in record_id or "_failed_attempt_" in trial_label or output_id in summary_failed_ids
            )
            row: dict = {"record": record_id, "_is_failed_attempt": is_failed_attempt}
            if trial_label:
                row["trial"] = trial_label

            for metric_name, metric_score in metrics.metrics.items():
                _add(metric_name)
                row[metric_name] = (
                    None
                    if metric_score.error
                    else metric_score.normalized_score
                    if metric_score.normalized_score is not None
                    else metric_score.score
                )

                sub_metrics = getattr(metric_score, "sub_metrics", None)
                if sub_metrics:
                    for sub_key, sub_ms in sub_metrics.items():
                        col = f"{metric_name}__{sub_key}"
                        row[col] = (
                            None
                            if sub_ms.error
                            else sub_ms.normalized_score
                            if sub_ms.normalized_score is not None
                            else sub_ms.score
                        )
                        _add(col)
                        if col not in _METRIC_GROUP:
                            _METRIC_GROUP[col] = _METRIC_GROUP.get(metric_name, "Other")
                        if metric_name in _NON_NORMALIZED_METRICS:
                            _NON_NORMALIZED_METRICS.add(col)

            for comp_name, comp_value in metrics.aggregate_metrics.items():
                row[comp_name] = comp_value

            rows.append(row)

    return rows, ordered_names


def _extract_eva_scatter_point(
    run_dir: Path,
    run_config: dict,
    metrics_summary: dict,
) -> dict | None:
    """Extract EVA-A/EVA-X scores from a run's metrics_summary for all view modes.

    Returns a dict with keys: label, run, model_details, and per-view scores
    (pass_at_1, pass_at_k, pass_power_k, mean) each containing eva_a and eva_x.
    Returns None if no overall_scores available.
    """
    overall = metrics_summary.get("overall_scores", {})
    if not overall:
        return None

    model_suffix = _model_suffix_from_config(run_config)
    result: dict = {
        "run": run_dir.name,
        "label": _get_run_label(run_dir.name, run_config),
        "short_label": model_suffix or run_dir.name,
        "model_details": _extract_model_details(run_config),
        "pipeline_type": _classify_pipeline_type(run_config),
        "domain": _domain_from_config(run_config),
    }

    # pass@1: mean of EVA-A_pass and EVA-X_pass
    eva_a_pass = (overall.get("EVA-A_pass") or {}).get("mean")
    eva_x_pass = (overall.get("EVA-X_pass") or {}).get("mean")
    if eva_a_pass is not None and eva_x_pass is not None:
        result["pass_at_1"] = {"eva_a": eva_a_pass, "eva_x": eva_x_pass}

    # mean: mean of EVA-A_mean and EVA-X_mean
    eva_a_mean = (overall.get("EVA-A_mean") or {}).get("mean")
    eva_x_mean = (overall.get("EVA-X_mean") or {}).get("mean")
    if eva_a_mean is not None and eva_x_mean is not None:
        result["mean"] = {"eva_a": eva_a_mean, "eva_x": eva_x_mean}

    # pass@k and pass^k from pass_k section
    pass_k = overall.get("pass_k", {})
    eva_a_pk = pass_k.get("EVA-A_pass", {})
    eva_x_pk = pass_k.get("EVA-X_pass", {})
    if eva_a_pk.get("pass_at_k") is not None and eva_x_pk.get("pass_at_k") is not None:
        result["pass_at_k"] = {
            "eva_a": eva_a_pk["pass_at_k"],
            "eva_x": eva_x_pk["pass_at_k"],
        }
    if eva_a_pk.get("pass_power_k_observed") is not None and eva_x_pk.get("pass_power_k_observed") is not None:
        result["pass_power_k"] = {
            "eva_a": eva_a_pk["pass_power_k_observed"],
            "eva_x": eva_x_pk["pass_power_k_observed"],
        }

    return result


def _compute_pareto_frontier(points: list[dict]) -> list[dict]:
    """Compute the Pareto frontier (non-dominated points) from a list of {x, y} dicts."""
    frontier = []
    for p in points:
        dominated = any(q["x"] >= p["x"] and q["y"] >= p["y"] and (q["x"] > p["x"] or q["y"] > p["y"]) for q in points)
        if not dominated:
            frontier.append(p)
    return sorted(frontier, key=lambda p: p["x"])


_SCATTER_VIEW_MODES = {
    "pass@1": {
        "key": "pass_at_1",
        "description": (
            "Average of per-sample scores, where each sample scores 1 if all metrics "
            "in the category surpass metric-specific thresholds, else 0."
        ),
    },
    "pass@k (k=3)": {
        "key": "pass_at_k",
        "description": (
            "Percent of scenarios where at least 1 of k=3 trials surpasses "
            "metric-specific thresholds in all metrics in the category."
        ),
    },
    "pass^k (k=3)": {
        "key": "pass_power_k",
        "description": ("Per-scenario probability of all k=3 trials succeeding, averaged across scenarios."),
    },
    "Mean": {
        "key": "mean",
        "description": (
            "Average of per-sample scores, where each sample's score is the mean of the sub-metrics in that category."
        ),
    },
}

_MODEL_COLORS = px.colors.qualitative.Prism + px.colors.qualitative.Antique + px.colors.qualitative.Pastel

# Pipeline type colors (matching website ScatterPlot.tsx)
_PIPELINE_TYPE_COLORS = {
    "Cascade": "#A78BFA",  # purple
    "Audio-Native": "#34D399",  # emerald
    "Speech-to-Speech": "#F59E0B",  # amber
    "Unknown": "#9CA3AF",  # gray
}

# Pipeline type labels
_PIPELINE_CASCADE = "Cascade"
_PIPELINE_S2S = "Speech-to-Speech"
_PIPELINE_AUDIO_NATIVE = "Audio-Native"
_PIPELINE_UNKNOWN = "Unknown"


def _classify_pipeline_type(run_config: dict) -> str:
    """Classify a run's pipeline type from its config."""
    model_cfg = run_config.get("pipeline") or run_config.get("model") or {}
    if model_cfg.get("realtime_model") == "ultravox":
        return _PIPELINE_AUDIO_NATIVE
    if model_cfg.get("s2s") or model_cfg.get("realtime_model"):
        return _PIPELINE_S2S
    if model_cfg.get("audio_llm"):
        return _PIPELINE_AUDIO_NATIVE
    if model_cfg.get("llm") or model_cfg.get("llm_model"):
        return _PIPELINE_CASCADE
    return _PIPELINE_UNKNOWN


def _extract_llm_model_name(run_config: dict) -> str:
    """Extract the primary model name from config."""
    details = _extract_model_details(run_config)
    return next(
        (details[k] for k in ("S2S", "Audio LLM", "LLM") if k in details),
        "unknown",
    )


def _extract_all_models(run_config: dict) -> set[str]:
    """Extract all model names with their role (LLM/STT/TTS) from config."""
    details = _extract_model_details(run_config)
    models: set[str] = set()
    for role in ("S2S", "Audio LLM", "LLM"):
        if role in details:
            models.add(f"{details[role]} (LLM)")
            break
    if "STT" in details:
        models.add(f"{details['STT']} (STT)")
    if "TTS" in details:
        models.add(f"{details['TTS']} (TTS)")
    return models or {"unknown"}


def _extract_system_label(run_config: dict) -> str:
    """Build a human-readable system label like 'nova-3 + gpt-4.1-mini + sonic-3'."""
    details = _extract_model_details(run_config)
    if "S2S" in details:
        return details["S2S"]
    parts = []
    if "STT" in details:
        parts.append(details["STT"])
    if "Audio LLM" in details:
        parts.append(details["Audio LLM"])
    elif "LLM" in details:
        parts.append(details["LLM"])
    if "TTS" in details:
        parts.append(details["TTS"])
    return " + ".join(parts) if parts else "unknown"


def _extract_providers(run_config: dict) -> set[str]:
    """Extract all providers (LLM, STT, TTS) from config."""
    model_list = run_config.get("model_list") or []
    model_cfg = run_config.get("pipeline") or run_config.get("model") or {}
    providers: set[str] = set()

    # LLM provider from model_list
    primary = _extract_llm_model_name(run_config)
    for entry in model_list:
        if entry.get("model_name") == primary:
            litellm_model = (entry.get("litellm_params") or {}).get("model", "")
            if "qwen" in litellm_model:
                providers.add("qwen")
            elif "/" in litellm_model:
                providers.add(litellm_model.split("/")[0])
            break

    # Audio Native provider — prefer model name (e.g. ultravox) over serving platform (e.g. vllm)
    audio_llm_params = model_cfg.get("audio_llm_params") or {}
    audio_llm_provider = (
        audio_llm_params.get("alias") or audio_llm_params.get("model") or model_cfg.get("audio_llm") or ""
    )
    if audio_llm_provider:
        providers.add(audio_llm_provider)
    # S2S provider
    s2s = model_cfg.get("s2s")
    if s2s:
        providers.add(s2s)
    # Realtime provider
    realtime = model_cfg.get("realtime_model")
    if realtime:
        providers.add(realtime)
    # STT provider — normalize to base provider name
    stt = model_cfg.get("stt_model") or model_cfg.get("stt") or ""
    if stt:
        stt_model = (model_cfg.get("stt_params") or {}).get("model") or ""
        if "voxtral" in stt_model:
            providers.add("mistral")
        else:
            providers.add(stt.split("-")[0] if "-" in stt else stt)

    # TTS provider — normalize to base provider name
    tts = model_cfg.get("tts_model") or model_cfg.get("tts") or ""
    if tts:
        providers.add(tts.split("-")[0] if "-" in tts else tts)

    return providers or {"unknown"}


def _render_eva_scatter_plot(scatter_data: list[dict]):
    """Render the EVA-A vs EVA-X scatter plot with view mode selector."""
    # Filter to views that have data in at least one run
    available_views = {
        label: cfg for label, cfg in _SCATTER_VIEW_MODES.items() if any(cfg["key"] in d for d in scatter_data)
    }

    if not available_views:
        st.info(
            "No EVA composite scores available for scatter plot. "
            "Ensure runs have the required metrics (task_completion, faithfulness, "
            "agent_speech_fidelity, conversation_progression, turn_taking, conciseness)."
        )
        return

    view_labels = list(available_views.keys())
    selected_view = st.segmented_control(
        "View mode",
        view_labels,
        default=view_labels[0],
        key="scatter_view_mode",
        label_visibility="collapsed",
    )
    show_pareto = st.toggle("Pareto frontier", value=True, key="scatter_show_pareto")
    label_mode = st.segmented_control(
        "Labels",
        ["Pareto", "All", "None"],
        default="Pareto",
        key="scatter_label_mode",
    )
    if label_mode is None:
        label_mode = "Pareto"
    if selected_view is None:
        selected_view = view_labels[0]
    view_cfg = available_views[selected_view]
    view_key = view_cfg["key"]

    # Build plot data
    plot_points = []
    for d in scatter_data:
        scores = d.get(view_key)
        if scores and "eva_a" in scores and "eva_x" in scores:
            details = d.get("model_details", {})
            plot_points.append(
                {
                    "label": d["label"],
                    "short_label": d.get("short_label", d["label"]),
                    "x": scores["eva_a"],
                    "y": scores["eva_x"],
                    "llm": details.get("LLM", ""),
                    "stt": details.get("STT", ""),
                    "tts": details.get("TTS", ""),
                    "pipeline_type": d.get("pipeline_type", _PIPELINE_UNKNOWN),
                    "domain": d.get("domain", ""),
                }
            )

    if not plot_points:
        st.info(f"No runs have data for the '{selected_view}' view.")
        return

    # Determine subscript label
    subscript_map = {
        "pass_at_1": "pass@1",
        "pass_at_k": "pass@k",
        "pass_power_k": "pass^k",
        "mean": "mean",
    }
    subscript = subscript_map.get(view_key, view_key)

    st.html(
        f"<div style='text-align:center'>"
        f"<h4 style='margin-bottom:0.2em'>EVA-A vs EVA-X ({subscript})</h4>"
        f"<p style='color:gray;font-size:0.85em;margin-top:0'>{view_cfg['description']}</p>"
        f"</div>"
    )

    fig = go.Figure()

    # Pareto frontier
    frontier = _compute_pareto_frontier([{"x": p["x"], "y": p["y"]} for p in plot_points])
    frontier_set = {(p["x"], p["y"]) for p in frontier}
    if show_pareto and len(frontier) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[p["x"] for p in frontier],
                y=[p["y"] for p in frontier],
                mode="lines",
                line={"color": "#06B6D4", "width": 2, "dash": "dash"},
                name="Pareto Frontier",
                hoverinfo="skip",
            )
        )

    # Data points — color by pipeline type
    # Track which types we've added to legend to avoid duplicates
    legend_types_shown: set[str] = set()
    for p in plot_points:
        ptype = p["pipeline_type"]
        color = _PIPELINE_TYPE_COLORS.get(ptype, _PIPELINE_TYPE_COLORS[_PIPELINE_UNKNOWN])
        hover_parts = [
            f"<b>{p['label']}</b>",
            f"EVA-A<sub>{subscript}</sub>: {p['x']:.3f}",
            f"EVA-X<sub>{subscript}</sub>: {p['y']:.3f}",
            f"Type: {ptype}",
            *([f"Domain: {p['domain']}"] if p.get("domain") else []),
            *(f"{model.upper()}: {p[model]}" for model in ("llm", "stt", "tts") if p[model]),
        ]

        on_frontier = (p["x"], p["y"]) in frontier_set
        show_text = label_mode == "All" or (label_mode == "Pareto" and on_frontier)
        show_legend = ptype not in legend_types_shown
        legend_types_shown.add(ptype)
        fig.add_trace(
            go.Scatter(
                x=[p["x"]],
                y=[p["y"]],
                mode="markers+text" if show_text else "markers",
                marker={"color": color, "size": 14},
                text=[p["short_label"]] if show_text else None,
                textposition="middle right",
                textfont={"size": 10},
                name=ptype,
                legendgroup=ptype,
                showlegend=show_legend,
                hovertemplate="<br>".join(hover_parts) + "<extra></extra>",
            )
        )

    fig.update_layout(
        xaxis={
            "title": f"Accuracy (EVA-A<sub>{subscript}</sub>)",
            "range": [-0.05, 1.05],
            "dtick": 0.2,
            "gridcolor": "rgba(128,128,128,0.2)",
            "constrain": "domain",
            "scaleanchor": "y",
            "scaleratio": 1,
        },
        yaxis={
            "title": f"Experience (EVA-X<sub>{subscript}</sub>)",
            "range": [-0.05, 1.05],
            "dtick": 0.2,
            "gridcolor": "rgba(128,128,128,0.2)",
            "constrain": "domain",
        },
        height=700,
        showlegend=True,
        legend={"yanchor": "middle", "y": 0.5},
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 60, "r": 10, "t": 10, "b": 60},
    )

    st.plotly_chart(fig)


def _aggregate_summary_by_system(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse cross-run summary rows of the same system across domains.

    Numeric metric/composite columns are averaged; record/error counts are
    summed; ``metrics_with_errors`` dicts are merged (per-metric counts summed);
    other identity columns take the first value within each system group.
    """
    if summary_df.empty or "system_name" not in summary_df.columns:
        return summary_df

    sum_cols = [c for c in ("records", "conversation_failures", "records_with_errors") if c in summary_df.columns]
    identity_cols = {
        "system_name",
        "domain",
        "run",
        "label",
        "run_output_dir",
        "run_timestamp",
        "pipeline_type",
        "metrics_with_errors",
    }
    metric_cols = [
        c
        for c in summary_df.columns
        if c not in identity_cols and c not in sum_cols and pd.api.types.is_numeric_dtype(summary_df[c])
    ]

    summary_df = summary_df.copy()
    for c in sum_cols:
        summary_df[c] = pd.to_numeric(summary_df[c], errors="coerce").fillna(0)

    def _merge_metric_errors(series: pd.Series) -> dict:
        merged: dict = {}
        for d in series:
            if isinstance(d, dict):
                for k, v in d.items():
                    try:
                        merged[k] = merged.get(k, 0) + int(v)
                    except (TypeError, ValueError):
                        continue
        return merged

    agg_map: dict = dict.fromkeys(metric_cols, "mean")
    for c in sum_cols:
        agg_map[c] = "sum"
    if "metrics_with_errors" in summary_df.columns:
        agg_map["metrics_with_errors"] = _merge_metric_errors
    if "run_timestamp" in summary_df.columns:
        agg_map["run_timestamp"] = "max"
    for c in summary_df.columns:
        if c == "system_name" or c in agg_map:
            continue
        agg_map[c] = "first"

    aggregated = summary_df.groupby("system_name", as_index=False, sort=False).agg(agg_map)
    if "domain" in aggregated.columns:
        aggregated["domain"] = "(averaged)"
    if "run" in aggregated.columns:
        aggregated["run"] = ""
    if "label" in aggregated.columns:
        aggregated["label"] = aggregated["system_name"]
    return aggregated


def _aggregate_scatter_by_system(scatter_data: list[dict], run_to_system: dict[str, str]) -> list[dict]:
    """Average EVA scatter points across runs sharing the same system."""
    score_keys = ("pass_at_1", "pass_at_k", "pass_power_k", "mean")
    by_system: dict[str, list[dict]] = {}
    for d in scatter_data:
        sys = run_to_system.get(d.get("run", ""))
        if not sys:
            continue
        by_system.setdefault(sys, []).append(d)

    aggregated: list[dict] = []
    for sys, points in by_system.items():
        first = points[0]
        merged: dict = {
            "run": "",
            "label": sys,
            "short_label": first.get("short_label") or sys,
            "model_details": first.get("model_details", {}),
            "pipeline_type": first.get("pipeline_type", _PIPELINE_UNKNOWN),
            "domain": "(averaged)",
        }
        for key in score_keys:
            vals = [p[key] for p in points if isinstance(p.get(key), dict) and "eva_a" in p[key] and "eva_x" in p[key]]
            if vals:
                merged[key] = {
                    "eva_a": sum(v["eva_a"] for v in vals) / len(vals),
                    "eva_x": sum(v["eva_x"] for v in vals) / len(vals),
                }
        aggregated.append(merged)
    return aggregated


# ============================================================================
# Views
# ============================================================================


def render_cross_run_comparison(run_dirs: list[Path]):
    """Render a comparison view across multiple runs."""
    st.markdown("### Cross-Run Comparison")
    st.caption("Compare aggregate metrics across all runs that have metrics data.")

    # Pre-load configs for filtering
    run_configs = {d.name: _load_run_config(d) for d in run_dirs}

    # Collect filter options
    all_providers: set[str] = set()
    all_types: set[str] = set()
    providers_by_run: dict[str, set[str]] = {}
    system_by_run: dict[str, str] = {}
    for run_name, cfg in run_configs.items():
        providers_by_run[run_name] = _extract_providers(cfg)
        system_by_run[run_name] = _extract_system_label(cfg)
        all_providers.update(providers_by_run[run_name])
        all_types.add(_classify_pipeline_type(cfg))

    # Render filters — Provider is rendered before System so its selection can
    # constrain which systems are shown (cascading filter).
    sel_types = st.multiselect("Pipeline Type", sorted(all_types), default=all_types, key="type", bind="query-params")
    sel_providers = st.multiselect(
        "Provider", sorted(all_providers), default=all_providers, key="provider", bind="query-params"
    )

    # Only show systems that contain at least one model from a selected provider.
    available_systems = sorted(
        {system_by_run[run_name] for run_name, providers in providers_by_run.items() if providers & set(sel_providers)}
    )
    sel_systems = st.multiselect(
        "System", available_systems, default=available_systems, key="model", bind="query-params"
    )

    # Apply filters
    filtered_dirs = [
        d
        for d in run_dirs
        if system_by_run[d.name] in sel_systems and _classify_pipeline_type(run_configs[d.name]) in sel_types
    ]

    if not filtered_dirs:
        st.warning("No runs match the selected filters.")
        return

    run_summaries: list[dict] = []
    ordered_metric_names: list[str] = []
    seen_names: set[str] = set()

    def _add_name(n: str) -> None:
        if n not in seen_names:
            seen_names.add(n)
            ordered_metric_names.append(n)

    scatter_data: list[dict] = []

    for run_dir in filtered_dirs:
        run_name = run_dir.name
        run_config = run_configs[run_name]
        metrics_summary = _load_metrics_summary(run_dir)
        eval_summary = _load_evaluation_summary(run_dir)
        simulation = eval_summary.get("simulation") or {}
        records_count = simulation.get("successful_records")
        if records_count is None:
            records_count = (metrics_summary or {}).get("total_records", 0)

        # Try metrics_summary.json first, fall back to per-record loading
        if metrics_summary and "per_metric" in metrics_summary:
            per_metric = metrics_summary["per_metric"]
            metric_names = list(per_metric.keys())
            for n in metric_names:
                _add_name(n)
            model_details = _extract_model_details(run_config)
            system_name, run_timestamp = _get_system_and_timestamp(run_name, run_config)
            data_quality = metrics_summary.get("data_quality") or {}
            summary: dict = {
                "run": run_name,
                "run_output_dir": str(run_dir.parent),
                "label": _get_run_label(run_name, run_config),
                "system_name": system_name,
                "domain": _domain_from_config(run_config),
                "run_timestamp": run_timestamp,
                "records": records_count,
                "conversation_failures": simulation.get("failed_records"),
                "records_with_errors": data_quality.get("records_with_errors"),
                "metrics_with_errors": data_quality.get("metrics_with_errors") or {},
                "pipeline_type": _classify_pipeline_type(run_config),
                **model_details,
            }
            for m, stats in per_metric.items():
                if stats.get("mean") is not None:
                    summary[m] = stats["mean"]
                for sub_key, sub_stats in (stats.get("sub_metrics") or {}).items():
                    if sub_stats.get("mean") is not None:
                        col = f"{m}__{sub_key}"
                        summary[col] = sub_stats["mean"]
                        _add_name(col)
                        if col not in _METRIC_GROUP:
                            _METRIC_GROUP[col] = _METRIC_GROUP.get(m, "Other")
                        if m in _NON_NORMALIZED_METRICS:
                            _NON_NORMALIZED_METRICS.add(col)
            # Add EVA composite scores from overall_scores
            overall = metrics_summary.get("overall_scores", {})
            for composite in _EVA_BAR_COMPOSITES:
                val = (overall.get(composite) or {}).get("mean")
                if val is not None:
                    summary[composite] = val
            run_summaries.append(summary)
        else:
            rows, metric_names = _collect_run_metrics(run_dir)
            if not rows:
                continue
            for n in metric_names:
                _add_name(n)
            df = pd.DataFrame(rows)
            model_details = _extract_model_details(run_config)
            system_name, run_timestamp = _get_system_and_timestamp(run_name, run_config)
            summary = {
                "run": run_name,
                "run_output_dir": str(run_dir.parent),
                "label": _get_run_label(run_name, run_config),
                "system_name": system_name,
                "domain": _domain_from_config(run_config),
                "run_timestamp": run_timestamp,
                "records": records_count,
                "conversation_failures": simulation.get("failed_records"),
                "records_with_errors": None,
                "metrics_with_errors": {},
                "pipeline_type": _classify_pipeline_type(run_config),
                **model_details,
            }
            for m in metric_names:
                if m in df.columns:
                    vals = df[m].dropna()
                    if len(vals) > 0:
                        summary[m] = vals.mean()
            run_summaries.append(summary)

        # Scatter plot data from metrics_summary
        point = _extract_eva_scatter_point(run_dir, run_config, metrics_summary)
        if point:
            scatter_data.append(point)

    if not run_summaries:
        st.warning("No runs with metrics data found")
        return

    metric_names = _sort_metrics_by_category(ordered_metric_names)
    if not st.session_state.get("show_sub_metrics"):
        metric_names = [m for m in metric_names if not _is_sub_metric(m)]

    col_rename = _make_category_header_rename(metric_names)
    summary_df = pd.DataFrame(run_summaries)

    complete_runs_only = st.sidebar.toggle(
        "Complete runs only",
        value=True,
        key="complete_runs_only",
        bind="query-params",
        help="Hide runs that have any failed records (conversation generation failures).",
    )
    if complete_runs_only and not summary_df.empty:
        failures = pd.to_numeric(summary_df["conversation_failures"], errors="coerce").fillna(0)
        summary_df = summary_df[failures == 0]
        complete_runs = set(summary_df["run"])
        scatter_data = [d for d in scatter_data if d["run"] in complete_runs]

    avg_across_domains = st.sidebar.toggle(
        "Average across domains",
        value=False,
        key="avg_across_domains",
        bind="query-params",
        help="Collapse runs of the same system across domains into a single row (records summed, metrics averaged).",
    )
    summary_df_by_domain = summary_df.copy()
    if avg_across_domains and not summary_df.empty:
        run_to_system = dict(zip(summary_df["run"], summary_df["system_name"]))
        summary_df = _aggregate_summary_by_system(summary_df)
        scatter_data = _aggregate_scatter_by_system(scatter_data, run_to_system)

    ordered_metrics = [m for m in metric_names if m in summary_df.columns]

    # EVA-A vs EVA-X scatter plot
    if scatter_data:
        _render_eva_scatter_plot(scatter_data)

    st.markdown("#### Mean Metrics per Run")

    def _safe_int(value: object) -> int:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return 0
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _has_any_errors(row: pd.Series) -> bool:
        return bool(_safe_int(row.get("records_with_errors")) or _safe_int(row.get("conversation_failures")))

    # Grouped bar chart: Accuracy/Experience metrics + EVA composites
    bar_metrics = [m for m in ordered_metrics if _METRIC_GROUP.get(m) in _BAR_CHART_CATEGORIES]
    bar_composites = [c for c in _EVA_BAR_COMPOSITES if c in summary_df.columns]
    bar_keys = bar_composites + bar_metrics
    bar_labels = [_EVA_COMPOSITE_DISPLAY[c] for c in bar_composites] + [_format_metric_name(m) for m in bar_metrics]
    if bar_keys and len(run_summaries) > 1:
        bar_fig = go.Figure()
        for i, (_, row) in enumerate(summary_df.iterrows()):
            domain = row.get("domain", "") or ""
            bar_fig.add_trace(
                go.Bar(
                    x=bar_labels,
                    y=[row.get(m) for m in bar_keys],
                    name=row["label"],
                    marker_color=_MODEL_COLORS[i % len(_MODEL_COLORS)],
                    customdata=[[domain]] * len(bar_labels),
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>Domain: %{customdata[0]}<br>%{x}: %{y:.3f}<extra></extra>"
                    ),
                )
            )
        bar_fig.update_layout(
            barmode="group",
            yaxis={"title": "Score", "range": [0, 1.05]},
            xaxis={"tickangle": -45},
            legend={"orientation": "h", "yanchor": "top", "y": -0.55, "xanchor": "center", "x": 0.5},
            height=450,
            margin={"l": 50, "r": 10, "t": 10, "b": 120},
        )
        st.plotly_chart(bar_fig)

    # Split metrics into three groups by category
    eva_a_composites = [c for c in ["EVA-A_pass", "EVA-A_mean"] if c in summary_df.columns]
    eva_x_composites = [c for c in ["EVA-X_pass", "EVA-X_mean"] if c in summary_df.columns]
    accuracy_metrics = [m for m in ordered_metrics if _METRIC_GROUP.get(m) == "Accuracy"]
    experience_metrics = [m for m in ordered_metrics if _METRIC_GROUP.get(m) == "Experience"]
    other_metrics = [m for m in ordered_metrics if _METRIC_GROUP.get(m) not in {"Accuracy", "Experience"}]

    multiple_output_dirs = summary_df["run_output_dir"].nunique() > 1
    multiple_domains = (not avg_across_domains) and summary_df["domain"].nunique() > 1
    id_cols = (
        ["system_name"]
        + (["domain"] if multiple_domains else [])
        + ["run_timestamp"]
        + (["run_output_dir"] if multiple_output_dirs else [])
        + ["records"]
    )
    id_rename = {
        "system_name": "System",
        "domain": "Domain",
        "run_timestamp": "Timestamp",
        "run_output_dir": "Output Dir",
        "records": "# Records",
    }
    summary_df["system_name"] = [
        f"{name} ⚠️" if _has_any_errors(row) else name
        for name, (_, row) in zip(summary_df["system_name"], summary_df.iterrows())
    ]
    link_series = "/run_overview?output_dir=" + summary_df["run_output_dir"] + "&run=" + summary_df["run"]
    if not st.session_state.get("latest_only", True):
        link_series = link_series + "&latest_only=false"
    if st.session_state.get("show_sub_metrics"):
        link_series = link_series + "&show_sub_metrics=true"

    def _show_subtable(heading: str, composites: list, metrics: list) -> None:
        if not composites and not metrics:
            return
        st.markdown(f"#### {heading}")
        composite_rename = {c: f"[EVA] {_EVA_COMPOSITE_DISPLAY[c]}" for c in composites}
        cols = id_cols + composites + metrics
        sub_df = summary_df[cols].copy()
        if not avg_across_domains:
            sub_df.insert(0, "link", link_series)
        sub_df = sub_df.rename(columns={**id_rename, **composite_rename, **col_rename})
        score_cols = [composite_rename[c] for c in composites] + [col_rename[m] for m in metrics]
        styled = sub_df.style.map(_color_cell, subset=score_cols)
        styled = styled.format(dict.fromkeys(score_cols, "{:.3f}"), na_rep="—")
        column_config: dict = {"System": st.column_config.Column(pinned=True)}
        if not avg_across_domains:
            column_config["link"] = st.column_config.LinkColumn("Run", display_text="🔍", width=40, pinned=True)
        st.dataframe(styled, column_config=column_config)

    _show_subtable("Accuracy Metrics (EVA-A)", eva_a_composites, accuracy_metrics)
    _show_subtable("Experience Metrics (EVA-X)", eva_x_composites, experience_metrics)
    _show_subtable("Diagnostic & Other Metrics", [], other_metrics)

    # === Metric by Domain pivot ===
    candidate_metrics = [c for c in _EVA_BAR_COMPOSITES if c in summary_df_by_domain.columns]
    candidate_metrics += [m for m in ordered_metrics if m in summary_df_by_domain.columns]
    if candidate_metrics and "domain" in summary_df_by_domain.columns:
        st.markdown("#### Metric by Domain")

        def _pivot_metric_label(m: str) -> str:
            if m in _EVA_COMPOSITE_DISPLAY:
                return f"[EVA] {_EVA_COMPOSITE_DISPLAY[m]}"
            return _format_metric_name(m)

        default_pivot_index = candidate_metrics.index("EVA-A_pass") if "EVA-A_pass" in candidate_metrics else 0
        selected_pivot_metric = st.selectbox(
            "Metric",
            candidate_metrics,
            index=default_pivot_index,
            format_func=_pivot_metric_label,
            key="domain_pivot_metric",
        )
        domain_pivot = summary_df_by_domain.pivot_table(
            index="system_name",
            columns="domain",
            values=selected_pivot_metric,
            aggfunc="mean",
        )
        if not domain_pivot.empty:
            domain_pivot.index.name = "System"
            domain_pivot.columns.name = "Domain"
            pivot_styled = domain_pivot.style.map(_color_cell).format("{:.3f}", na_rep="—")
            st.dataframe(pivot_styled)

    error_rows = []
    for _, row in summary_df.iterrows():
        total = _safe_int(row.get("records"))
        conv_failures = _safe_int(row.get("conversation_failures"))
        judge_errors = _safe_int(row.get("records_with_errors"))
        if not (conv_failures or judge_errors) or not total:
            continue
        metric_errors = row.get("metrics_with_errors") or {}
        if not isinstance(metric_errors, dict):
            metric_errors = {}
        metric_breakdown = ", ".join(f"{m} ({n})" for m, n in sorted(metric_errors.items())) or "—"
        error_rows.append(
            {
                "System": row["system_name"],
                "Timestamp": row["run_timestamp"],
                "# Records": total,
                "Conversation Failures": conv_failures,
                "Judge Errors": judge_errors,
                "Judge Error Rate": judge_errors / total,
                "Metrics with Errors": metric_breakdown,
            }
        )
    if error_rows:
        st.markdown("#### Errors")
        st.caption(
            "**Conversation Failures**: records where conversation generation failed. "
            "**Judge Errors**: records where one or more metrics failed to compute."
        )
        errors_df = pd.DataFrame(error_rows)
        errors_styled = errors_df.style.format({"Judge Error Rate": "{:.1%}"})
        st.dataframe(errors_styled, hide_index=True)

    csv = summary_df.drop(columns=["label"]).to_csv(index=False)
    st.download_button("Download CSV", csv, file_name="cross_run_comparison.csv", mime="text/csv")

    if not avg_across_domains:
        _render_per_sample_heatmap(filtered_dirs, summary_df, ordered_metrics)

    _render_paired_comparison(summary_df_by_domain, ordered_metrics, avg_across_domains)


def _render_per_sample_heatmap(filtered_dirs: list[Path], summary_df: pd.DataFrame, ordered_metrics: list[str]):
    """Render a system x record heatmap for one selected metric."""
    st.markdown("---")
    st.markdown("#### Per-Sample Heatmap")

    # Collect per-record rows for all runs present in summary_df
    run_label_map = dict(zip(summary_df["run"], summary_df["label"]))
    heatmap_rows: list[dict] = []
    for run_dir in filtered_dirs:
        run_name = run_dir.name
        if run_name not in run_label_map:
            continue
        label = run_label_map[run_name]
        per_record_rows, _ = _collect_run_metrics(run_dir)
        for row in per_record_rows:
            if row.get("_is_failed_attempt"):
                continue
            metric_vals = {k: v for k, v in row.items() if k not in ("record", "_is_failed_attempt", "trial")}
            heatmap_rows.append({"system": label, "record": row["record"], **metric_vals})

    if not heatmap_rows:
        st.info("No per-record data available for heatmap.")
    else:
        heatmap_df = pd.DataFrame(heatmap_rows)

        # Metric selector: use ordered_metrics filtered to those present in heatmap_df
        available_heatmap_metrics = [m for m in ordered_metrics if m in heatmap_df.columns]
        if not st.session_state.get("show_sub_metrics"):
            available_heatmap_metrics = [m for m in available_heatmap_metrics if not _is_sub_metric(m)]

        if available_heatmap_metrics:
            with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
                selected_heatmap_metric = st.selectbox(
                    "Metric",
                    available_heatmap_metrics,
                    format_func=_format_metric_name,
                    key="heatmap_metric",
                )
                with st.container(width="content", gap=None):
                    st.space(28)  # Height of the selectbox's label.
                    swap_axes = st.toggle("Swap axes", key="heatmap_swap_axes")

            # Build pivot: rows=system, columns=record, values=selected metric
            pivot = heatmap_df.pivot_table(
                index="system",
                columns="record",
                values=selected_heatmap_metric,
                aggfunc="mean",
            )

            colorscale = "RdYlGn_r" if _is_lower_is_better(selected_heatmap_metric) else "RdYlGn"
            metric_display = _format_metric_name(selected_heatmap_metric)

            if swap_axes:
                z_data = pivot.T.values.tolist()[::-1]
                x_labels = list(pivot.index)  # systems on x-axis
                y_labels = list(pivot.columns)[::-1]  # samples on y-axis, reversed so first sample is at top
                x_title, y_title = "System", "Sample"
            else:
                z_data = pivot.values.tolist()
                x_labels = list(pivot.columns)  # samples on x-axis
                y_labels = list(pivot.index)  # systems on y-axis
                x_title, y_title = "Sample", "System"

            heatmap_fig = go.Figure(
                data=go.Heatmap(
                    z=z_data,
                    x=x_labels,
                    y=y_labels,
                    colorscale=colorscale,
                    colorbar={"title": metric_display},
                    hovertemplate=(
                        f"{x_title}: %{{x}}<br>{y_title}: %{{y}}<br>{metric_display}: %{{z:.3f}}<extra></extra>"
                    ),
                )
            )
            heatmap_fig.update_layout(
                title=f"Per-Sample Heatmap: {metric_display}",
                xaxis={"title": x_title, "tickangle": -45},
                yaxis={"title": y_title},
                height=max(350, 80 + 40 * len(y_labels)),
                margin={"l": 20, "r": 20, "t": 50, "b": 120},
            )
            st.plotly_chart(heatmap_fig, width="stretch")


# ============================================================================
# Paired bootstrap comparison
# ============================================================================

_PAIRED_ALPHA = 0.05
_PAIRED_TIE_TOL = 1e-9


def _scenario_frame(run_dir: Path) -> pd.DataFrame:
    """Per-scenario metric values for a run: trial mean per record, failed attempts excluded.

    Index is the record (scenario) id; columns are metric, sub-metric and composite names.
    Errored trials are NaN and skipped by the mean, matching ``scenario_means_for_metric``.
    """
    rows, _ = _collect_run_metrics(run_dir)
    rows = [r for r in rows if not r.get("_is_failed_attempt")]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop(columns=["_is_failed_attempt", "trial"], errors="ignore")
    return df.groupby("record").mean(numeric_only=True)


def _paired_comparison_table(
    frames_a: dict[str, pd.DataFrame],
    frames_b: dict[str, pd.DataFrame],
    metrics: list[str],
    *,
    seed_key: str,
    flip_seed: bool = False,
) -> pd.DataFrame:
    """Paired scenario-level comparison of system B vs system A for each metric.

    ``frames_a`` / ``frames_b`` map domain -> per-scenario frame (see ``_scenario_frame``).
    Scenarios are paired on (domain, record id); a scenario is used for a metric only
    when both systems have a value. ``dropped_a`` / ``dropped_b`` count scenarios left
    out because only A / only B lacked a value (errored, missing, or not run), since
    one-sided drops can bias the difference toward the system that errors more.
    Domains are weighted equally (each domain's mean delta, averaged), and the
    bootstrap resamples scenarios within each domain.

    ``seed_key`` identifies the system pair independent of A/B order, and ``flip_seed``
    is True when A/B are the reverse of that order, so swapping A and B yields the
    exact mirror image of the result.
    """
    rows: list[dict] = []
    for metric in metrics:
        a_vals, b_vals, strata = [], [], []
        dropped_a = dropped_b = 0
        for domain in sorted(set(frames_a) & set(frames_b)):
            fa, fb = frames_a[domain], frames_b[domain]
            col_a = fa[metric] if metric in fa.columns else pd.Series(np.nan, index=fa.index)
            col_b = fb[metric] if metric in fb.columns else pd.Series(np.nan, index=fb.index)
            both = pd.concat([col_a.rename("a"), col_b.rename("b")], axis=1, join="outer")
            dropped_a += int((both["a"].isna() & both["b"].notna()).sum())
            dropped_b += int((both["b"].isna() & both["a"].notna()).sum())
            joined = both.dropna()
            a_vals.extend(joined["a"].tolist())
            b_vals.extend(joined["b"].tolist())
            strata.extend([domain] * len(joined))
        if not a_vals:
            continue

        a = np.asarray(a_vals, dtype=float)
        b = np.asarray(b_vals, dtype=float)
        strata_arr = np.asarray(strata)
        deltas = b - a
        seed = run_seed(f"paired:{seed_key}:{metric}")
        # Bootstrap on the canonical-order deltas so swapping A/B mirrors the CI exactly.
        canon = -deltas if flip_seed else deltas
        lo, hi = paired_bootstrap_ci(canon, strata_arr, seed=seed, alpha=_PAIRED_ALPHA)
        if flip_seed:
            lo, hi = -hi, -lo

        weights = pd.Series(strata_arr).map(pd.Series(strata_arr).value_counts()).to_numpy()
        weights = 1.0 / (len(set(strata)) * weights)
        mean_a = float(a @ weights)
        mean_b = float(b @ weights)
        delta = mean_b - mean_a

        lower_better = _is_lower_is_better(metric)
        oriented = -deltas if lower_better else deltas
        row = {
            "metric": metric,
            "n_pairs": len(deltas),
            "dropped_a": dropped_a,
            "dropped_b": dropped_b,
            "n_domains": len(set(strata)),
            "mean_a": mean_a,
            "mean_b": mean_b,
            "delta": delta,
            "ci_lower": lo,
            "ci_upper": hi,
            "rel_change": delta / abs(mean_a) if abs(mean_a) > _PAIRED_TIE_TOL else None,
            "b_wins": int((oriented > _PAIRED_TIE_TOL).sum()),
            "ties": int((np.abs(oriented) <= _PAIRED_TIE_TOL).sum()),
            "a_wins": int((oriented < -_PAIRED_TIE_TOL).sum()),
            "lower_is_better": lower_better,
            "p": paired_permutation_pvalue(canon, strata_arr, seed=seed),
        }
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table

    _, holm, _, _ = multipletests(table["p"].to_numpy(dtype=float), alpha=_PAIRED_ALPHA, method="holm")
    table["p_holm"] = holm
    # "better": the 95% CI excludes 0 (uncorrected). "holm_significant": survives Holm correction.
    ci_excludes_zero = (table["ci_lower"] > 0) | (table["ci_upper"] < 0)
    b_better = (table["delta"] > 0) != table["lower_is_better"]
    table["better"] = np.where(ci_excludes_zero, np.where(b_better, "B", "A"), "—")
    table["holm_significant"] = table["p_holm"] < _PAIRED_ALPHA
    return table


_COMPARABILITY_FIELDS: dict[str, Callable[[dict], Any]] = {
    "Dataset": lambda c: ((c.get("provenance") or {}).get("dataset") or {}).get("sha256") or c.get("dataset_path"),
    "User simulator": lambda c: c.get("user_simulator"),
    "Judge models (metric_configs)": lambda c: c.get("metric_configs") or {},
    "Metrics version": lambda c: (c.get("provenance") or {}).get("metrics_version"),
}
_SENSITIVE_KEY_PARTS = ("key", "token", "secret", "password")


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts to ``{"a.b": leaf}`` so differences can be listed per setting."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: value}


def _short(value: Any) -> str:
    """Display form of a config value: ``default`` for None, long strings (hashes) cut to 12 chars."""
    if value is None:
        return "default"
    text = str(value)
    return f"{text[:12]}…" if isinstance(value, str) and len(text) > 40 else text


def _config_differences(cfg_a: dict, cfg_b: dict) -> list[str]:
    """Describe settings that differ between two runs and could make pairing unfair.

    Compares the dataset (by hash, falling back to path), user simulator, judge model
    overrides and metrics version. Values under sensitive-looking keys are not shown.
    """
    diffs: list[str] = []
    for label, get in _COMPARABILITY_FIELDS.items():
        flat_a, flat_b = _flatten(get(cfg_a)), _flatten(get(cfg_b))
        for key in sorted(set(flat_a) | set(flat_b)):
            va, vb = flat_a.get(key), flat_b.get(key)
            if va == vb:
                continue
            name = f"{label} `{key}`" if key else label
            if any(part in key.lower() for part in _SENSITIVE_KEY_PARTS):
                diffs.append(f"{name}: differs")
            else:
                diffs.append(f"{name}: A = `{_short(va)}`, B = `{_short(vb)}`")
    return diffs


def _paired_metric_label(metric: str) -> str:
    if metric in _EVA_COMPOSITE_DISPLAY:
        return f"[EVA] {_EVA_COMPOSITE_DISPLAY[metric]}"
    return _format_metric_name(metric)


def _render_paired_forest_plot(table: pd.DataFrame) -> None:
    """Forest plot of oriented deltas (positive = B better) for 0-1 normalized metrics."""
    plot_df = table[~table["metric"].isin(_NON_NORMALIZED_METRICS)].iloc[::-1]
    if plot_df.empty:
        return
    sign = np.where(plot_df["lower_is_better"], -1.0, 1.0)
    x = plot_df["delta"].to_numpy() * sign
    lo = np.where(sign > 0, plot_df["ci_lower"], -plot_df["ci_upper"])
    hi = np.where(sign > 0, plot_df["ci_upper"], -plot_df["ci_lower"])
    colors = plot_df["better"].map({"B": "#2E8B57", "A": "#C0392B"}).fillna("#999999").tolist()
    labels = [_paired_metric_label(m) for m in plot_df["metric"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=labels,
            mode="markers",
            marker={"color": colors, "size": 9},
            error_x={"type": "data", "symmetric": False, "array": hi - x, "arrayminus": x - lo, "color": "#888"},
            customdata=np.stack([plot_df["n_pairs"], lo, hi], axis=1),
            hovertemplate=(
                "<b>%{y}</b><br>Δ (B better +): %{x:.3f}<br>95% CI: [%{customdata[1]:.3f}, %{customdata[2]:.3f}]"
                "<br>Pairs: %{customdata[0]}<extra></extra>"
            ),
        )
    )
    for xi, label, is_sig in zip(x, labels, plot_df["holm_significant"]):
        if is_sig:
            fig.add_annotation(x=xi, y=label, text="★", showarrow=False, yshift=13, font={"size": 14, "color": "#333"})
    fig.add_vline(x=0, line_dash="dash", line_color="#666")
    fig.update_layout(
        xaxis={"title": "← A better   |   B better →", "zeroline": False},
        yaxis={"automargin": True},
        height=max(350, 80 + 42 * len(plot_df)),
        margin={"l": 10, "r": 10, "t": 10, "b": 50},
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def _render_paired_comparison(
    summary_df_by_domain: pd.DataFrame, ordered_metrics: list[str], avg_across_domains: bool
) -> None:
    """Paired bootstrap comparison of two systems at the scenario level."""
    st.markdown("---")
    st.markdown("#### Paired Comparison")
    st.caption(
        "Pairs the two systems scenario by scenario (trials averaged per scenario) and bootstraps the "
        "mean difference B − A with a 95% percentile CI. Follows the **Average across domains** toggle: "
        "when on, scenarios from all shared domains are pooled with each domain weighted equally "
        "(resampled within domain)."
    )
    if summary_df_by_domain.empty:
        return
    runs = summary_df_by_domain[["run", "run_output_dir", "system_name", "domain", "run_timestamp"]]
    systems = sorted(runs["system_name"].unique())
    if len(systems) < 2:
        st.info("Select at least two systems in the filters above to compare.")
        return

    col_a, col_b = st.columns(2)
    sys_a = col_a.selectbox("System A", systems, index=0, key="paired_a")
    sys_b = col_b.selectbox("System B", [s for s in systems if s != sys_a], index=0, key="paired_b")

    domains_a = set(runs.loc[runs["system_name"] == sys_a, "domain"])
    domains_b = set(runs.loc[runs["system_name"] == sys_b, "domain"])
    common_domains = sorted(domains_a & domains_b)
    if not common_domains:
        st.warning(f"**{sys_a}** and **{sys_b}** share no domains, so there are no scenarios to pair.")
        return
    if avg_across_domains:
        domains = common_domains
        only_one = sorted(domains_a ^ domains_b)
        if only_one:
            st.caption(f"Excluded (domain run for only one system): {', '.join(only_one)}")
    elif len(common_domains) > 1:
        domains = [st.selectbox("Domain", common_domains, key="paired_domain")]
    else:
        domains = common_domains

    # Pick the latest run per (system, domain); warn when older runs are being ignored.
    def _latest_runs(system: str) -> dict[str, Path]:
        chosen: dict[str, Path] = {}
        for domain in domains:
            cand = runs[(runs["system_name"] == system) & (runs["domain"] == domain)]
            cand = cand.sort_values("run_timestamp", ascending=False)
            if len(cand) > 1:
                st.warning(
                    f"**{system}** has {len(cand)} runs on **{domain}**; using only the latest "
                    f"({cand.iloc[0]['run_timestamp']})."
                )
            top = cand.iloc[0]
            chosen[domain] = Path(top["run_output_dir"]) / top["run"]
        return chosen

    dirs_a, dirs_b = _latest_runs(sys_a), _latest_runs(sys_b)

    for domain in domains:
        diffs = _config_differences(_load_run_config(dirs_a[domain]), _load_run_config(dirs_b[domain]))
        if diffs:
            st.warning(
                f"**{domain}**: these runs differ in settings that affect scores, so differences may not be "
                "due to the systems alone:\n- " + "\n- ".join(diffs)
            )

    available = list(_EVA_BAR_COMPOSITES) + list(ordered_metrics)
    with st.expander(f"Metrics ({len(available)} available)"):
        selected_metrics = st.multiselect(
            "Metrics", available, default=available, format_func=_paired_metric_label, key="paired_metrics"
        )

    frames_a = {d: _scenario_frame(p) for d, p in dirs_a.items()}
    frames_b = {d: _scenario_frame(p) for d, p in dirs_b.items()}
    for domain in domains:
        ids_a, ids_b = set(frames_a[domain].index), set(frames_b[domain].index)
        unmatched = len(ids_a ^ ids_b)
        if unmatched:
            st.caption(f"{domain}: {len(ids_a & ids_b)} shared scenarios, {unmatched} present in only one system.")

    seed_pair = sorted([sys_a, sys_b])
    table = _paired_comparison_table(
        frames_a,
        frames_b,
        selected_metrics,
        seed_key=f"{seed_pair[0]}|{seed_pair[1]}|{','.join(domains)}",
        flip_seed=seed_pair[0] != sys_a,
    )
    if table.empty:
        st.info("No paired scenario values for the selected metrics.")
        return

    n_a, n_b = (table["better"] == "A").sum(), (table["better"] == "B").sum()
    sig_a = (table["holm_significant"] & (table["better"] == "A")).sum()
    sig_b = (table["holm_significant"] & (table["better"] == "B")).sum()
    st.markdown(
        f"**A = {sys_a}**, **B = {sys_b}**. Of {len(table)} metrics, the 95% CI favors B on **{n_b}** "
        f"(★ {sig_b} after Holm correction) and A on **{n_a}** (★ {sig_a}); no clear difference on "
        f"**{len(table) - n_a - n_b}**."
    )
    st.caption(
        "Dot color: the 95% CI excludes 0 (green = B better, red = A better, gray = CI includes 0). "
        "★ marks metrics whose paired permutation p-value is below 0.05 after Holm correction across "
        "the selected metrics."
    )
    _render_paired_forest_plot(table)
    if table["metric"].isin(_NON_NORMALIZED_METRICS).any():
        st.caption("Metrics in seconds or counts are left out of the plot because their scales differ; see the table.")

    display = pd.DataFrame(
        {
            "Metric": [_paired_metric_label(m) for m in table["metric"]],
            "Pairs": table["n_pairs"],
            "Dropped (A / B)": [f"{a} / {b}" for a, b in zip(table["dropped_a"], table["dropped_b"])],
            "A mean": table["mean_a"],
            "B mean": table["mean_b"],
            "Δ (B − A)": table["delta"],
            "CI low": table["ci_lower"],
            "CI high": table["ci_upper"],
            "Rel. Δ": table["rel_change"],
            "B / tie / A wins": [
                f"{b} / {t} / {a}" for b, t, a in zip(table["b_wins"], table["ties"], table["a_wins"])
            ],
            "Better": table["better"],
            "p": table["p"],
            "Holm p": table["p_holm"],
            "★": np.where(table["holm_significant"], "★", ""),
        }
    )
    fmt = dict.fromkeys(["A mean", "B mean", "Δ (B − A)", "CI low", "CI high"], "{:.3f}")
    fmt.update({"Rel. Δ": "{:+.1%}", "p": "{:.4f}", "Holm p": "{:.4f}"})

    def _better_color(val: str) -> str:
        return {"B": "color: #2E8B57; font-weight: 600", "A": "color: #C0392B; font-weight: 600"}.get(val, "")

    styled = display.style.format(fmt, na_rep="—").map(_better_color, subset=["Better"])
    st.dataframe(styled, hide_index=True, column_config={"Metric": st.column_config.Column(pinned=True)})
    st.caption(
        "Dropped (A / B) counts scenarios left out because only A or only B lacked a value; if one side "
        "drops many more, its harder scenarios may be missing, which biases the difference in its favor. "
        "Wins count scenarios where each system did better on that metric (direction-aware). "
        f"{_LOWER_IS_BETTER_PREFIX}marks lower-is-better metrics."
    )
    st.download_button(
        "Download paired comparison CSV",
        table.to_csv(index=False),
        file_name=f"paired_{sys_a}_vs_{sys_b}.csv",
        mime="text/csv",
        key="paired_csv",
    )


def render_run_overview(run_dir: Path):
    """Render run-level overview with aggregate metrics and per-record table."""
    # Model details at the top
    run_config = _load_run_config(run_dir)
    model_details = _extract_model_details(run_config)
    if model_details:
        cols = st.columns(len(model_details))
        for col, (label, value) in zip(cols, model_details.items()):
            col.metric(label, value)
        st.divider()

    rows, metric_names = _collect_run_metrics(run_dir)

    if not rows:
        st.warning("No metrics data found for any record")
        return

    has_trials = "trial" in rows[0]
    df = pd.DataFrame(rows)
    metric_names = _sort_metrics_by_category(metric_names)
    if not st.session_state.get("show_sub_metrics"):
        metric_names = [m for m in metric_names if not _is_sub_metric(m)]

    col_rename = _make_category_header_rename(metric_names)

    # --- Aggregate summary ---
    st.markdown("### Aggregate Metrics")

    summary_data = {}
    for m in metric_names:
        if m in df.columns:
            vals = df[m].dropna()
            if len(vals) > 0:
                summary_data[m] = {
                    "mean": vals.mean(),
                    "std": vals.std(),
                    "min": vals.min(),
                    "max": vals.max(),
                    "count": int(len(vals)),
                }

    if summary_data:
        is_light = st.get_option("theme.base") == "light"
        error_bar_color = "#333333" if is_light else "#E0E0E0"

        # Separate non-normalized metrics (e.g. response_speed in seconds)
        normalized_data = {m: s for m, s in summary_data.items() if m not in _NON_NORMALIZED_METRICS}
        standalone_data = {m: s for m, s in summary_data.items() if m in _NON_NORMALIZED_METRICS}

        # Build a dataframe for the bar chart (normalized 0-1 metrics only)
        chart_rows = [
            {
                "metric": _format_metric_name(m),
                "raw_metric": m,
                "mean": stats["mean"],
                "std": stats["std"],
                "min": stats["min"],
                "max": stats["max"],
                "count": stats["count"],
                "category": _METRIC_GROUP.get(m, "Other"),
            }
            for m, stats in normalized_data.items()
        ]

        if chart_rows:
            chart_df = pd.DataFrame(chart_rows)

            # Sort by category order, then raw metric name so sub-metrics stay next to their parent.
            cat_order = {c: i for i, c in enumerate(_CATEGORY_ORDER + ["Other"])}
            chart_df["_cat_sort"] = chart_df["category"].map(lambda c: cat_order.get(c, len(cat_order)))
            chart_df = chart_df.sort_values(["_cat_sort", "raw_metric"], ascending=[True, True]).drop(
                columns=["_cat_sort", "raw_metric"]
            )

            fig = go.Figure()
            for cat in _CATEGORY_ORDER + ["Other"]:
                cat_data = chart_df[chart_df["category"] == cat]
                if cat_data.empty:
                    continue
                fig.add_trace(
                    go.Bar(
                        y=cat_data["metric"],
                        x=cat_data["mean"],
                        orientation="h",
                        name=cat,
                        marker_color=_CATEGORY_COLORS.get(cat, "#AAAAAA"),
                        error_x={
                            "type": "data",
                            "array": cat_data["std"].tolist(),
                            "visible": True,
                            "color": error_bar_color,
                            "thickness": 2,
                        },
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Mean: %{x:.3f}<br>"
                            "Std: %{customdata[0]:.3f}<br>"
                            "Min: %{customdata[1]:.3f}<br>"
                            "Max: %{customdata[2]:.3f}<br>"
                            "n=%{customdata[3]}"
                            "<extra></extra>"
                        ),
                        customdata=cat_data[["std", "min", "max", "count"]].values,
                    )
                )

            fig.update_layout(
                xaxis_title="Score",
                xaxis_range=[0, 1.05],
                yaxis={"categoryorder": "array", "categoryarray": list(reversed(chart_df["metric"].tolist()))},
                legend_title="Category",
                height=max(350, len(chart_df) * 35 + 100),
                margin={"l": 10, "r": 10, "t": 10, "b": 40},
            )
            st.plotly_chart(fig)

        # Render standalone metrics (non-normalized) as separate bar charts
        for m, stats in standalone_data.items():
            display_name = _format_metric_name(m)
            cat = _METRIC_GROUP.get(m, "Other")
            axis_title, suffix = _non_normalized_unit(m)
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    y=[display_name],
                    x=[stats["mean"]],
                    orientation="h",
                    marker_color=_CATEGORY_COLORS.get(cat, "#AAAAAA"),
                    error_x={
                        "type": "data",
                        "array": [stats["std"]],
                        "visible": True,
                        "color": error_bar_color,
                        "thickness": 2,
                    },
                    hovertemplate=(
                        f"<b>{display_name}</b><br>"
                        f"Mean: %{{x:.3f}}{suffix}<br>"
                        f"Std: {stats['std']:.3f}{suffix}<br>"
                        f"Min: {stats['min']:.3f}{suffix}<br>"
                        f"Max: {stats['max']:.3f}{suffix}<br>"
                        f"n={stats['count']}"
                        "<extra></extra>"
                    ),
                )
            )
            fig.update_layout(
                xaxis_title=axis_title,
                yaxis={"categoryorder": "array", "categoryarray": [display_name]},
                height=150,
                margin={"l": 10, "r": 10, "t": 10, "b": 40},
                showlegend=False,
            )
            st.plotly_chart(fig)

    st.divider()

    # --- Errors ---
    metrics_summary = _load_metrics_summary(run_dir)
    data_quality = (metrics_summary or {}).get("data_quality") or {}
    eval_summary = _load_evaluation_summary(run_dir)
    simulation = eval_summary.get("simulation") or {}
    judge_errors = data_quality.get("records_with_errors") or 0
    conv_failures = simulation.get("failed_records") or 0
    total_records = (
        data_quality.get("total_records")
        or (metrics_summary or {}).get("total_records")
        or simulation.get("total_records")
    )
    metric_errors = data_quality.get("metrics_with_errors") or {}
    if (judge_errors or conv_failures) and total_records:
        st.markdown("### Errors")
        summary_parts = []
        if conv_failures:
            summary_parts.append(f"**{conv_failures}** conversation failures ({conv_failures / total_records:.1%})")
        if judge_errors:
            summary_parts.append(f"**{judge_errors}** records with judge errors ({judge_errors / total_records:.1%})")
        st.caption(f"Out of {total_records} records — " + " · ".join(summary_parts))
        if metric_errors:
            metric_error_df = pd.DataFrame(
                [
                    {
                        "Metric": _format_metric_name(m),
                        "# Errors": int(n),
                        "Error Rate": int(n) / total_records,
                    }
                    for m, n in sorted(metric_errors.items(), key=lambda kv: kv[1], reverse=True)
                ]
            )
            st.dataframe(
                metric_error_df.style.format({"Error Rate": "{:.1%}"}),
                hide_index=True,
            )
        st.divider()

    # --- Per-record table ---
    st.markdown("### Per-Record Metrics")

    has_failed_attempts = df["_is_failed_attempt"].any()
    show_failed = False
    if has_failed_attempts:
        show_failed = st.toggle("Show failed attempts", value=False)

    table_df = df if show_failed else df[~df["_is_failed_attempt"]]

    run_name = run_dir.name
    leading_cols = ["record"]
    if has_trials:
        leading_cols.append("trial")
    composite_cols = [c for c in _EVA_BAR_COMPOSITES if c in table_df.columns]
    ordered_metrics = [m for m in metric_names if m in table_df.columns]
    table_df = table_df[leading_cols + composite_cols + ordered_metrics]

    # Add link column to navigate to Record Detail
    latest_only = st.session_state.get("latest_only", True)
    show_sub_metrics = bool(st.session_state.get("show_sub_metrics"))

    def _record_link(row):
        params = f"/record_detail?output_dir={run_dir.parent}&run={run_name}&record={row['record']}"
        if "trial" in row and pd.notna(row.get("trial")):
            params += f"&trial={row['trial']}"
        if not latest_only:
            params += "&latest_only=false"
        if show_sub_metrics:
            params += "&show_sub_metrics=true"
        return params

    table_df = table_df.copy()
    table_df.insert(0, "link", table_df.apply(_record_link, axis=1))
    composite_rename = {c: _EVA_COMPOSITE_DISPLAY[c] for c in composite_cols}
    table_df = table_df.rename(columns={**col_rename, **composite_rename})

    renamed_composites = [composite_rename[c] for c in composite_cols]
    renamed_metrics = [col_rename[m] for m in ordered_metrics]
    score_cols = renamed_composites + renamed_metrics
    styled = table_df.style.map(_color_cell, subset=score_cols)
    styled = styled.format(dict.fromkeys(score_cols, "{:.3f}"), na_rep="—")
    st.dataframe(
        styled,
        hide_index=True,
        column_config={
            "link": st.column_config.LinkColumn(" ", display_text="🔍", width=40),
        },
    )

    csv = table_df.drop(columns=["link"]).to_csv(index=False)
    st.download_button("Download CSV", csv, file_name=f"{run_dir.name}_metrics.csv", mime="text/csv")


def _render_eva_composite_cards(metrics: RecordMetrics) -> None:
    """Render EVA composite scores (EVA-A/EVA-X pass@1 and Mean) as st.metric cards."""
    composites = [(c, metrics.aggregate_metrics.get(c)) for c in _EVA_BAR_COMPOSITES]
    composites = [(c, v) for c, v in composites if v is not None]
    if not composites:
        return
    cols = st.columns(len(composites))
    for col, (name, value) in zip(cols, composites):
        col.metric(_EVA_COMPOSITE_DISPLAY[name], f"{value:.3f}")


def render_metrics_tab(metrics: RecordMetrics | None):
    """Render the metrics tab with judge ratings and scores."""
    if not metrics:
        st.warning("No metrics.json found for this record")
        return

    st.markdown("### Metrics")
    _render_eva_composite_cards(metrics)

    # Group metrics by category, preserving insertion order within each group
    grouped: dict[str, list[tuple[str, object]]] = {}
    for metric_name, metric_score in metrics.metrics.items():
        cat = _METRIC_GROUP.get(metric_name, "Other")
        grouped.setdefault(cat, []).append((metric_name, metric_score))

    for cat in _CATEGORY_ORDER + [c for c in grouped if c not in _CATEGORY_ORDER]:
        if cat not in grouped:
            continue
        st.markdown(f"#### {cat}")
        for metric_name, metric_score in grouped[cat]:
            with st.expander(
                f"**{metric_name}**: {metric_score.normalized_score:.3f}"
                if metric_score.normalized_score is not None
                else f"**{metric_name}**"
            ):
                cols = iter(st.columns([1, 3]))

                with next(cols):
                    st.metric("Score", f"{metric_score.score:.3f}" if metric_score.score is not None else "N/A")
                    st.metric(
                        "Normalized",
                        f"{metric_score.normalized_score:.3f}" if metric_score.normalized_score is not None else "N/A",
                    )
                    if metric_score.error:
                        st.caption(f"⚠ {metric_score.error}")

                    # Dimension scores (e.g. faithfulness, conversation_progression)
                    explanation = metric_score.details.get("explanation") if metric_score.details else None
                    dimensions = explanation.get("dimensions") if isinstance(explanation, dict) else None
                    if dimensions:
                        st.markdown("**Dimensions**")
                        for dim_name, dim_data in dimensions.items():
                            if isinstance(dim_data, dict):
                                rating = dim_data.get("rating")
                                flagged = dim_data.get("flagged", False)
                                label = dim_name.replace("_", " ").title()
                                score_str = f"{rating}/3" if rating is not None else "N/A"
                                prefix = "⚠ " if flagged else ""
                                st.markdown(f"{prefix}**{label}:** {score_str}")

                with next(cols):
                    if metric_score.details:
                        st.markdown("**Details:**")
                        if "explanation" in metric_score.details:
                            st.write(metric_score.details["explanation"])

                        if "judge_prompt" in metric_score.details:
                            with st.expander("View Judge Prompt"):
                                prompt = metric_score.details["judge_prompt"]
                                if isinstance(prompt, str):
                                    st.text(prompt)
                                else:
                                    st.json(prompt)
                        elif "judge_prompts" in metric_score.details:
                            with st.expander("View Judge Prompts"):
                                prompts = metric_score.details["judge_prompts"]
                                if isinstance(prompts, list):
                                    for i, prompt in enumerate(prompts):
                                        st.markdown(f"**Turn {i + 1}:**")
                                        st.text(prompt)
                                        st.divider()
                                else:
                                    st.json(prompts)

                        details_to_show = {
                            k: v
                            for k, v in metric_score.details.items()
                            if k not in ["explanation", "judge_prompt", "judge_prompts"]
                        }
                        if details_to_show:
                            st.json(details_to_show)


def render_processed_data_tab(metrics: RecordMetrics | None):
    """Render the processed data tab with all context variables."""
    if not metrics or not metrics.context:
        st.warning("No processed data available (metrics context not found)")
        return

    context = metrics.context

    st.markdown("### Processed Variables from Metrics Context")
    st.info("These variables are processed by the MetricsContextProcessor and used for metric computation.")

    # Conversation trace
    with st.expander("Conversation Trace", expanded=True):
        if context.get("conversation_trace"):
            for turn in context["conversation_trace"]:
                role = turn.get("role", "")
                content = turn.get("content", turn.get("message", ""))
                turn_type = turn.get("type", "")

                if role == "user":
                    st.markdown(f"**User:** {content}")
                elif role == "assistant":
                    st.markdown(f"**Assistant:** {content}")
                elif turn_type == "tool_call":
                    tool_name = turn.get("tool_name", "unknown")
                    params = turn.get("parameters", {})
                    st.code(f"[Tool Call: {tool_name}({params})]", language=None)
                elif turn_type == "tool_response":
                    response = turn.get("tool_response", "")
                    st.code(f"[Tool Response: {response}]", language=None)
        else:
            st.info("No conversation trace data")

    # Tool data
    with st.expander("Tool Parameters"):
        if context.get("tool_params"):
            st.json(context["tool_params"])
        else:
            st.info("No tool parameters data")

    with st.expander("Tool Responses"):
        if context.get("tool_responses"):
            st.json(context["tool_responses"])
        else:
            st.info("No tool responses data")

    # Transcripts by speaker
    cols = iter(st.columns(2))
    with next(cols):
        with st.expander("Assistant Transcript (by Turn)"):
            if context.get("transcribed_assistant_turns"):
                st.json(context["transcribed_assistant_turns"])
            else:
                st.info("No assistant transcript data")
    with next(cols):
        with st.expander("User Transcript (by Turn)"):
            if context.get("transcribed_user_turns"):
                st.json(context["transcribed_user_turns"])
            else:
                st.info("No user transcript data")

    # TTS text
    cols = iter(st.columns(2))
    with next(cols):
        with st.expander("Assistant TTS Text (by Turn)"):
            if context.get("intended_assistant_turns"):
                st.json(context["intended_assistant_turns"])
            else:
                st.info("No assistant TTS text data")
    with next(cols):
        with st.expander("User TTS Text (by Turn)"):
            if context.get("intended_user_turns"):
                st.json(context["intended_user_turns"])
            else:
                st.info("No user TTS text data")

    # Stats
    with st.expander("Conversation Statistics"):
        stats = {}
        if "num_assistant_turns" in context:
            stats["Assistant Turns"] = context["num_assistant_turns"]
        if "num_user_turns" in context:
            stats["User Turns"] = context["num_user_turns"]
        if "conversation_finished" in context:
            stats["Conversation Finished"] = context["conversation_finished"]
        if stats:
            st.json(stats)
        else:
            st.info("No statistics data")

    with st.expander("Agent Instructions"):
        if context.get("agent_instructions"):
            st.text(context["agent_instructions"])
        else:
            st.info("No agent instructions data")


def render_conversation_trace_tab(metrics: RecordMetrics | None, record_dir: Path):
    """Render conversation trace with chat-like visualization and per-turn metrics."""
    if not metrics or not metrics.context:
        st.warning("No processed data available (metrics context not found)")
        return

    context = metrics.context
    trace = context.get("conversation_trace", [])
    if not trace:
        st.info("No conversation trace data")
        return

    # Classify metrics
    conversation_metrics, user_per_turn, assistant_per_turn = _classify_metrics(metrics)
    all_per_turn = {**user_per_turn, **assistant_per_turn}
    has_turn_metrics = bool(all_per_turn)

    # Build lookup dicts
    intended_user = context.get("intended_user_turns", {})
    transcribed_assistant = context.get("transcribed_assistant_turns", {})
    intended_user = {int(k): v for k, v in intended_user.items()} if intended_user else {}
    transcribed_assistant = {int(k): v for k, v in transcribed_assistant.items()} if transcribed_assistant else {}

    # WER details
    stt_wer_details = user_per_turn.get("stt_wer", {}).get("details", {})
    per_turn_wer = stt_wer_details.get("per_turn_wer", {})
    per_turn_errors = stt_wer_details.get("per_turn_errors", {})

    # --- Metrics overview at the top ---
    all_top_metrics = {**conversation_metrics}
    for name, m in all_per_turn.items():
        all_top_metrics[name] = m

    if all_top_metrics:
        selected = st.session_state.get("selected_metric")

        st.html(
            """<style>
            div[class*="st-key-metric_btn_"] button {
                height: 4.5rem;
            }
            </style>"""
        )
        st.markdown("### Metrics Overview")
        _render_eva_composite_cards(metrics)

        grouped: dict[str, list[str]] = {}
        for name in all_top_metrics:
            group = _METRIC_GROUP.get(name, "Other")
            grouped.setdefault(group, []).append(name)

        # Accuracy / Experience / Diagnostic / Validation side by side in 4 columns
        col_groups = ["Accuracy", "Experience", "Diagnostic", "Validation"]
        present_col_groups = [g for g in col_groups if grouped.get(g)]
        if present_col_groups:
            outer_cols = st.columns(len(present_col_groups))
            for outer_col, group in zip(outer_cols, present_col_groups):
                names_in_group = grouped[group]
                with outer_col:
                    st.caption(group)
                    for name in names_in_group:
                        m = all_top_metrics[name]
                        score = m["normalized_score"]
                        display_name = _format_metric_name(name)
                        score_str = f"{score:.3f}" if score is not None else "N/A"
                        icon = None if score is None else "🟢" if score >= 0.8 else "🟡" if score >= 0.4 else "🔴"
                        st.button(
                            f"{display_name}\n{score_str}",
                            key=f"metric_btn_{name}",
                            on_click=st.session_state.update,
                            kwargs={"selected_metric": None if selected == name else name},
                            type="primary" if selected == name else "secondary",
                            icon=icon,
                            width="stretch",
                        )

        # Any remaining groups (Other, Conversation Quality, etc.) rendered below
        for group in [g for g in grouped if g not in col_groups]:
            names_in_group = grouped[group]
            st.caption(group)
            cols = st.columns(min(len(names_in_group), 5))
            for i, name in enumerate(names_in_group):
                m = all_top_metrics[name]
                score = m["normalized_score"]
                with cols[i % len(cols)]:
                    display_name = _format_metric_name(name)
                    score_str = f"{score:.3f}" if score is not None else "N/A"
                    icon = None if score is None else "🟢" if score >= 0.8 else "🟡" if score >= 0.4 else "🔴"
                    st.button(
                        f"{display_name}\n{score_str}",
                        key=f"metric_btn_{name}",
                        on_click=st.session_state.update,
                        kwargs={"selected_metric": None if selected == name else name},
                        type="primary" if selected == name else "secondary",
                        icon=icon,
                        width="stretch",
                    )

        # Show details for selected metric
        if selected and selected in conversation_metrics:
            m = conversation_metrics[selected]
            details = m.get("details", {})
            details_to_show = {
                k: v for k, v in details.items() if k not in ("judge_prompt", "judge_prompts", "judge_raw_response")
            }
            st.markdown(f"**{_format_metric_name(selected)}**")
            explanation = details.get("explanation") or details.get("message", "")
            if explanation and isinstance(explanation, str):
                st.write(explanation)

            # Scenario DB diff for task_completion
            if selected == "task_completion":
                expected_db = context.get("expected_scenario_db")
                final_db = context.get("final_scenario_db")
                if expected_db and final_db:
                    expected_str = json.dumps(expected_db, indent=2, sort_keys=True, default=str, ensure_ascii=False)
                    actual_str = json.dumps(final_db, indent=2, sort_keys=True, default=str, ensure_ascii=False)
                    diff_viewer(expected_str, actual_str, lang="json", key="task_completion_diff")
            elif details_to_show:
                st.json(details_to_show)

        elif selected and selected in all_per_turn:
            m = all_per_turn[selected]
            details = m.get("details", {})
            st.markdown(f"**{_format_metric_name(selected)}** — per-turn breakdown")

            # Turn-taking: dump the flat sub-metric scores as a simple {key: score} dict.
            if selected == "turn_taking":
                sub_metrics = m.get("sub_metrics") or {}
                sub_scores = {
                    k: (getattr(sm, "score", None) if not isinstance(sm, dict) else sm.get("score"))
                    for k, sm in sub_metrics.items()
                }
                if sub_scores:
                    st.caption("Sub-metrics")
                    st.json(sub_scores)
                    st.divider()

            turn_ids: set[str] = set()
            for k, v in details.items():
                if k.startswith("per_turn") and isinstance(v, dict):
                    turn_ids.update(v.keys())
            turn_ids_sorted = sorted(turn_ids, key=lambda x: int(x) if x.isdigit() else x)

            if turn_ids_sorted:
                for tid_str in turn_ids_sorted:
                    if selected == "turn_taking":
                        score = (details.get("per_turn_score") or {}).get(tid_str)
                        reason = (details.get("per_turn_reason") or {}).get(tid_str, "")
                        evidence = (details.get("per_turn_evidence") or {}).get(tid_str, {}) or {}
                        color = _score_color(score)
                        score_str = f"{score:.2f}" if isinstance(score, (int, float)) else "N/A"
                        reason_label = {
                            "latency": "Latency",
                            "agent_interrupt": "Agent interrupted user",
                            "backchannel": "Agent backchannel",
                            "user_interrupt": "User interrupted agent",
                            "dual_interrupt": "Both interrupted",
                        }.get(reason, reason or "—")
                        evidence_parts = []
                        if "latency_ms" in evidence:
                            evidence_parts.append(f"latency {evidence['latency_ms']:.0f}ms")
                        if "overlap_ms" in evidence:
                            evidence_parts.append(f"overlap {evidence['overlap_ms']:.0f}ms")
                        if "yield_ms" in evidence:
                            evidence_parts.append(f"yield {evidence['yield_ms']:.0f}ms")
                        evidence_str = " · ".join(evidence_parts) if evidence_parts else ""
                        st.html(
                            f'<div style="margin-bottom:8px; padding:6px 10px; background:rgba(128,128,128,0.1); border-radius:6px; border-left:3px solid {color};">'
                            f"<strong>Turn {tid_str}</strong> — "
                            f'<span style="color:{color}; font-weight:600;">{score_str}</span> '
                            f'<span style="opacity:0.7;">{html.escape(reason_label)}</span>'
                            f"{'<br><span style=font-size:0.88em;opacity:0.75;>' + html.escape(evidence_str) + '</span>' if evidence_str else ''}"
                            f"</div>"
                        )
                    else:
                        rating = None
                        explanation = ""
                        if "per_turn_ratings" in details:
                            rating = details["per_turn_ratings"].get(tid_str)
                        elif "per_turn_normalized" in details:
                            rating = details["per_turn_normalized"].get(tid_str)
                        elif "per_turn_wer" in details:
                            wer = details["per_turn_wer"].get(tid_str)
                            rating = round(1.0 - wer, 3) if wer is not None else None
                        if "per_turn_explanations" in details:
                            explanation = details["per_turn_explanations"].get(tid_str, "")

                        color = _score_color(rating)
                        rating_str = f"{rating:.2f}" if isinstance(rating, (int, float)) else str(rating)
                        st.html(
                            f'<div style="margin-bottom:8px; padding:6px 10px; background:rgba(128,128,128,0.1); border-radius:6px; border-left:3px solid {color};">'
                            f"<strong>Turn {tid_str}</strong> — "
                            f'<span style="color:{color}; font-weight:600;">{rating_str}</span>'
                            f"{'<br><span style=font-size:0.88em;opacity:0.75;>' + html.escape(str(explanation)) + '</span>' if explanation else ''}"
                            f"</div>"
                        )
            else:
                details_to_show = {
                    k: v for k, v in details.items() if k not in ("judge_prompt", "judge_prompts", "judge_raw_response")
                }
                if details_to_show:
                    st.json(details_to_show)

            st.divider()

    # --- Conversation Trace ---
    st.markdown("### Conversation Trace")

    if all_per_turn:
        legend_parts = [f"`{mn.replace('transcription_accuracy_', '').replace('_', ' ')}`" for mn in all_per_turn]
        st.caption(f"Per-turn metrics shown inline: {', '.join(legend_parts)}")

    prev_role = None
    for entry in trace:
        role = entry.get("role", "")
        content = html.escape(entry.get("content", "")).replace("$", "&#36;")
        entry_type = entry.get("type", "")
        turn_id = entry.get("turn_id")
        tool_name = entry.get("tool_name", "")

        if role == "assistant":
            raw_reverse = transcribed_assistant.get(turn_id, "") if turn_id is not None else ""
            reverse_text = html.escape(raw_reverse).replace("$", "&#36;")
            reverse_html = ""
            if raw_reverse and reverse_text != content:
                reverse_html = (
                    f'<div style="font-size:0.78em; opacity:0.65; margin-top:6px; '
                    f'border-top:1px solid rgba(25,118,210,0.2); padding-top:4px;">'
                    f"<em>transcribed (STT): {reverse_text}</em></div>"
                )
            badges_html = ""
            turn_metrics = []
            if turn_id is not None and assistant_per_turn:
                turn_metrics = _get_turn_metric_info(turn_id, assistant_per_turn)
                if turn_metrics:
                    badges_html = (
                        f'<div style="margin-top:6px; border-top:1px solid rgba(25,118,210,0.2); '
                        f'padding-top:4px;">{_render_turn_metric_badges(turn_metrics)}</div>'
                    )

            if has_turn_metrics:
                col_left, col_right = st.columns([3, 1])
            else:
                col_left = st.container()
                col_right = None

            with col_left:
                st.html(
                    f'<div style="background-color:rgba(25, 118, 210, 0.15); padding:10px 14px; border-radius:8px; '
                    f'border-left:4px solid #1976d2; margin-bottom:8px; color:inherit;">'
                    f'<strong style="color:#42a5f5;">Assistant</strong> '
                    f'<span style="font-size:0.72em; opacity:0.5;">turn {turn_id}</span><br>{content}'
                    f"{reverse_html}{badges_html}</div>"
                )

            if turn_metrics and col_right is not None:
                explanations = [m for m in turn_metrics if m["explanation"]]
                if explanations:
                    with col_right:
                        if prev_role != "assistant":
                            st.html(
                                '<div style="border-top:2px solid #1976d2; margin-bottom:6px; padding-top:4px;">'
                                '<strong style="color:#42a5f5; font-size:0.85em;">Assistant Metrics</strong></div>'
                            )
                        for m in explanations:
                            color = _score_color(m["rating"])
                            st.html(
                                f'<div style="font-size:0.82em; margin-bottom:8px;">'
                                f"<strong>{m['short_name']}</strong> "
                                f'<span style="color:{color}; font-weight:600;">{m["rating"]:.2f}</span>'
                                f'<br><span style="font-size:0.85em; opacity:0.7;">{html.escape(str(m["explanation"]))}</span>'
                                f"</div>"
                            )
            prev_role = "assistant"

        elif role == "user":
            raw_reverse = intended_user.get(turn_id, "") if turn_id is not None else ""
            reverse_text = html.escape(raw_reverse).replace("$", "&#36;")
            reverse_html = ""
            if raw_reverse and reverse_text != content:
                reverse_html = (
                    f'<div style="font-size:0.78em; opacity:0.65; margin-top:6px; '
                    f'border-top:1px solid rgba(123,31,162,0.2); padding-top:4px;">'
                    f"<em>intended (TTS): {reverse_text}</em></div>"
                )
            badges_html = ""
            turn_metrics = []
            if turn_id is not None and user_per_turn:
                turn_metrics = _get_turn_metric_info(turn_id, user_per_turn)
                if turn_metrics:
                    badges_html = (
                        f'<div style="margin-top:6px; border-top:1px solid rgba(123,31,162,0.2); '
                        f'padding-top:4px;">{_render_turn_metric_badges(turn_metrics)}</div>'
                    )

            # WER error details
            wer_html = ""
            tid = str(turn_id) if turn_id is not None else ""
            if tid in per_turn_wer:
                wer_val = per_turn_wer[tid]
                errors = per_turn_errors.get(tid, {})
                error_parts = []
                for sub in errors.get("substitutions", []):
                    error_parts.append(f"{sub['expected']} -> {sub['actual']}")
                for d in errors.get("deletions", []):
                    error_parts.append(f"-{d}")
                for ins in errors.get("insertions", []):
                    error_parts.append(f"+{ins}")
                wer_color = _score_color(1.0 - wer_val if wer_val is not None else None)
                wer_pct = f"{wer_val:.0%}" if wer_val is not None else "?"
                errors_str = ", ".join(error_parts) if error_parts else "no errors"
                wer_html = (
                    f'<div style="font-size:0.78em; margin-top:4px; '
                    f'border-top:1px solid rgba(123,31,162,0.2); padding-top:4px; color:{wer_color};">'
                    f"WER {wer_pct}: {errors_str}</div>"
                )

            if has_turn_metrics:
                col_left, col_right = st.columns([3, 1])
            else:
                col_left = st.container()
                col_right = None

            with col_left:
                st.html(
                    f'<div style="background-color:rgba(123, 31, 162, 0.15); padding:10px 14px; border-radius:8px; '
                    f'border-left:4px solid #7b1fa2; margin-bottom:8px; color:inherit;">'
                    f'<strong style="color:#ce93d8;">User</strong> '
                    f'<span style="font-size:0.72em; opacity:0.5;">turn {turn_id}</span><br>{content}'
                    f"{reverse_html}{wer_html}{badges_html}</div>"
                )

            if turn_metrics and col_right is not None:
                explanations = [m for m in turn_metrics if m["explanation"]]
                if explanations:
                    with col_right:
                        if prev_role != "user":
                            st.html(
                                '<div style="border-top:2px solid #7b1fa2; margin-bottom:6px; padding-top:4px;">'
                                '<strong style="color:#ce93d8; font-size:0.85em;">User Metrics</strong></div>'
                            )
                        for m in explanations:
                            color = _score_color(m["rating"])
                            st.html(
                                f'<div style="font-size:0.82em; margin-bottom:8px;">'
                                f"<strong>{m['short_name']}</strong> "
                                f'<span style="color:{color}; font-weight:600;">{m["rating"]:.2f}</span>'
                                f'<br><span style="font-size:0.85em; opacity:0.7;">{html.escape(str(m["explanation"]))}</span>'
                                f"</div>"
                            )
            prev_role = "user"

        elif tool_name:
            if has_turn_metrics:
                col_left, _ = st.columns([3, 1])
            else:
                col_left = st.container()
            with col_left:
                if entry_type == "tool_call":
                    params_str = json.dumps(entry.get("parameters", {}), indent=2, ensure_ascii=False)
                    with st.expander(f"Tool Call — `{tool_name}`", expanded=False):
                        st.code(params_str, language="json")
                elif entry_type == "tool_response":
                    tool_response = entry.get("tool_response", "")
                    response_str = (
                        json.dumps(tool_response, indent=2, ensure_ascii=False)
                        if isinstance(tool_response, dict)
                        else str(tool_response)
                    )
                    with st.expander(f"Tool Response — `{tool_name}`", expanded=False):
                        st.code(response_str, language="json")


def _render_sidebar_run_metadata(run_name: str, run_config: dict):
    """Render run metadata in the sidebar."""
    metadata_parts = [f"**Run:** {run_name}", f"**Domain:** {_domain_from_config(run_config)}"]
    for label, value in _extract_model_details(run_config).items():
        metadata_parts.append(f"**{label}:** {value}")
    if run_config.get("num_trials"):
        metadata_parts.append(f"**Trials:** {run_config['num_trials']}")
    provenance = run_config.get("provenance", {})
    if provenance.get("git_branch"):
        metadata_parts.append(f"**Branch:** {provenance['git_branch']}")
    st.sidebar.info("\n\n".join(metadata_parts))


def _get_run_dirs():
    """Get run directories, showing an error if none found."""
    output_dirs_input = st.sidebar.text_area(
        "Output directories (one per line)", value=_DEFAULT_OUTPUT_DIR, key="output_dir", bind="query-params"
    )
    output_dirs = [Path(stripped) for p in output_dirs_input.splitlines() if (stripped := p.strip())]

    run_dirs = sorted(
        [rd for od in output_dirs for rd in get_run_directories(od)],
        key=lambda d: d.name,
        reverse=True,
    )

    latest_only = st.sidebar.toggle("Latest run per system only", value=True, key="latest_only", bind="query-params")
    if latest_only:
        run_dirs = filter_latest_runs(run_dirs)

    st.sidebar.toggle("Show sub-metrics", value=False, key="show_sub_metrics", bind="query-params")

    if not run_dirs:
        st.warning(f"No run directories found in: {', '.join(str(d) for d in output_dirs)}")
        st.stop()

    return run_dirs, latest_only


def _select_run(run_dirs: list[Path]):
    st.sidebar.header("Run Selection")
    multiple_output_dirs = len({d.parent for d in run_dirs}) > 1
    selected_run_dir = st.sidebar.selectbox(
        "Select Run",
        run_dirs,
        format_func=lambda d: str(d) if multiple_output_dirs else d.name,
        key="run",
        bind="query-params",
    )

    run_config = _load_run_config(selected_run_dir)
    if run_config:
        _render_sidebar_run_metadata(selected_run_dir.name, run_config)
    else:
        st.sidebar.info(f"**Run:** {selected_run_dir.name}")

    return selected_run_dir


def render_record_detail(selected_run_dir: Path):
    record_dirs = get_record_directories(selected_run_dir)

    if not record_dirs:
        st.warning(f"No records found in {selected_run_dir / 'records'}")
        return

    # Sidebar: record selection
    st.sidebar.header("Record Selection")
    record_names = [d.name for d in record_dirs]
    selected_record_name = st.sidebar.selectbox("Select Record", record_names, key="record", bind="query-params")
    selected_record_dir = selected_run_dir / "records" / selected_record_name

    # Detect trial subdirectories
    trial_dirs = (
        sorted(
            [
                d
                for d in selected_record_dir.iterdir()
                if d.is_dir() and any(f for f in d.iterdir() if f.suffix in (".json", ".wav", ".jsonl"))
            ],
            key=lambda d: d.name,
        )
        if selected_record_dir.exists()
        else []
    )

    selected_trial = None
    if trial_dirs:
        trial_names = [d.name for d in trial_dirs]
        selected_trial = st.sidebar.selectbox("Select Trial", trial_names, key="trial", bind="query-params")
        selected_record_dir = selected_record_dir / selected_trial

    # Load data
    result = load_record_result(selected_record_dir)
    metrics = load_record_metrics(selected_record_dir)
    eval_record = load_evaluation_record(selected_run_dir, selected_record_name)

    # Header
    header = f"Record: {selected_record_name}"
    if selected_trial:
        header += f" / {selected_trial}"
    st.header(header)

    # Result summary
    if result:
        cols = iter(st.columns(3))
        with next(cols):
            if result.completed:
                st.success(f"Completed ({result.conversation_ended_reason or 'ok'})")
            else:
                st.warning(f"Failed: {result.error or 'unknown'}")
        with next(cols):
            st.metric("Duration", f"{result.duration_seconds:.1f}s")
        with next(cols):
            st.metric("Turns", result.num_turns)

    # Audio player
    audio_path = selected_record_dir / "audio_mixed.wav"
    el_audio_path = selected_record_dir / "elevenlabs_audio_recording.mp3"
    if audio_path.exists() or el_audio_path.exists():
        st.markdown("### Audio Recording")
        if audio_path.exists():
            st.audio(audio_path)
        if el_audio_path.exists():
            st.caption("ElevenLabs recording")
            st.audio(el_audio_path)

    # User goal & ground truth
    with st.expander("User Goal", expanded=False):
        if eval_record:
            try:
                user_goal_data = json.loads(eval_record.user_goal)
                st.json(user_goal_data)
            except (json.JSONDecodeError, TypeError):
                st.write(eval_record.user_goal)
        else:
            st.info("No user goal available")

    if eval_record and hasattr(eval_record, "ground_truth") and eval_record.ground_truth:
        with st.expander("Ground Truth (Expected Scenario DB)", expanded=False):
            st.json(eval_record.ground_truth.expected_scenario_db)

    st.divider()

    # Pre-load audio data before the tabs so the cache is warm when the user
    # opens the Audio Analysis tab (or switches trials).
    preload_audio_data(selected_record_dir)

    # Tabs
    tab_names = (
        "Conversation Trace",
        "Transcript",
        "Metrics Detail",
        "Processed Data",
        "Turn Taking Analysis",
    )
    tabs = iter(st.tabs(tab_names))

    with next(tabs):
        render_conversation_trace_tab(metrics, selected_record_dir)

    with next(tabs):
        st.markdown("### Transcript")
        transcript_df = None
        if metrics and metrics.context and "turns_transcript" in metrics.context:
            try:
                turns = metrics.context["turns_transcript"]
                transcript_df = pd.DataFrame(turns) if turns else pd.DataFrame()
            except Exception:
                transcript_df = None  # fall back to transcript.jsonl
        if transcript_df is None:
            transcript_df = format_transcript(selected_record_dir / "transcript.jsonl")
        if transcript_df.empty:
            st.info("No transcript data available")
        else:
            transcript_df = transcript_df.set_index(["timestamp", "role"])
            column_config = {
                "timestamp": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss.SSS"),
                "role": st.column_config.MultiselectColumn(options=("user", "assistant"), color=("purple", "blue")),
            }
            st.dataframe(transcript_df, column_config=column_config)

    with next(tabs):
        render_metrics_tab(metrics)

    with next(tabs):
        render_processed_data_tab(metrics)

    with next(tabs):
        render_audio_analysis_tab(selected_record_dir)


# ============================================================================
# Main App
# ============================================================================


def cross_run_comparison():
    run_dirs, _ = _get_run_dirs()
    render_cross_run_comparison(run_dirs)


def run_overview():
    run_dirs, _ = _get_run_dirs()
    render_run_overview(_select_run(run_dirs))


def record_detail():
    run_dirs, _ = _get_run_dirs()
    render_record_detail(_select_run(run_dirs))


def main():
    st.set_page_config(page_title="EVA Results Analysis", layout="wide", page_icon="website/public/favicon.svg")

    pages = (
        st.Page(cross_run_comparison, title="Cross-Run Comparison", icon=":material/compare_arrows:"),
        st.Page(run_overview, title="Run Overview", icon=":material/summarize:"),
        st.Page(record_detail, title="Record Detail", icon=":material/article:"),
    )
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
