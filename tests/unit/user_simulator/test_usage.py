"""Tests for the cascade caller's usage totals."""

from eva.user_simulator.cascade.usage import USAGE_FILE, UsageTracker, aggregate_usage


def test_add_flattens_nested_and_per_modality_usage():
    tracker = UsageTracker()
    usage = {
        "input_tokens": 10,
        "input_token_details": {"audio_tokens": 4, "cached_tokens_details": {"text_tokens": 2}},
        "input_tokens_by_modality": [{"modality": "AUDIO", "tokens": 4}],
        "type": "tokens",
    }
    tracker.add("c", "m", usage, requests=1, cached_tokens=None)
    tracker.add("c", "m", usage, requests=1)

    assert tracker.totals["c"]["m"] == {
        "requests": 2,
        "input_tokens": 20,
        "input_token_details.audio_tokens": 8,
        "input_token_details.cached_tokens_details.text_tokens": 4,
        "input_tokens_by_modality.audio.tokens": 8,
    }


def test_aggregate_sums_every_attempt(tmp_path):
    for name in ("1.1", "1.1_failed_attempt_1"):
        (tmp_path / name).mkdir()
        tracker = UsageTracker()
        tracker.add("tts", "sonic", characters=5)
        tracker.save(tmp_path / name / USAGE_FILE)

    assert aggregate_usage(tmp_path) == {"conversations": 2, "components": {"tts": {"sonic": {"characters": 10}}}}


def test_aggregate_without_usage_is_none(tmp_path):
    assert aggregate_usage(tmp_path) is None
