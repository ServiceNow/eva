"""Unit tests for the paired comparison logic in apps/analysis.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("diff_viewer")

from apps.analysis import _paired_comparison_table  # noqa: E402


def _frame(values: dict[str, list[float | None]], ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(values, index=pd.Index(ids, name="record"))


IDS = [f"s{i}" for i in range(20)]


def test_pairs_on_shared_scenarios_and_drops_missing():
    a = _frame({"task_completion": [0.0] * 20}, IDS)
    b_vals = [1.0] * 20
    b_vals[0] = None  # missing on B -> dropped for this metric only
    b = _frame({"task_completion": b_vals}, IDS[:19] + ["extra"])  # "s19" only in A, "extra" only in B
    table = _paired_comparison_table({"d": a}, {"d": b}, ["task_completion"], seed_key="k")
    row = table.iloc[0]
    assert row["n_pairs"] == 18
    assert row["delta"] == pytest.approx(1.0)
    assert row["b_wins"] == 18 and row["a_wins"] == 0
    assert row["better"] == "B"
    assert row["holm_significant"]


def test_no_difference_is_not_significant():
    rng = np.random.default_rng(0)
    vals = rng.uniform(0, 1, 20).tolist()
    a = _frame({"task_completion": vals}, IDS)
    b = _frame({"task_completion": vals}, IDS)
    table = _paired_comparison_table({"d": a}, {"d": b}, ["task_completion"], seed_key="k")
    row = table.iloc[0]
    assert row["delta"] == 0 and row["ties"] == 20
    assert row["p"] == 1.0
    assert row["better"] == "—"
    assert not row["holm_significant"]


def test_lower_is_better_direction():
    # response_speed: lower is better, so B being faster (smaller) means B is better.
    a = _frame({"response_speed": [2.0 + 0.01 * i for i in range(20)]}, IDS)
    b = _frame({"response_speed": [1.0 + 0.01 * i for i in range(20)]}, IDS)
    table = _paired_comparison_table({"d": a}, {"d": b}, ["response_speed"], seed_key="k")
    row = table.iloc[0]
    assert row["delta"] == pytest.approx(-1.0)
    assert row["b_wins"] == 20
    assert row["better"] == "B"


def test_domains_weighted_equally():
    a = {"x": _frame({"m": [0.0] * 18}, IDS[:18]), "y": _frame({"m": [0.0] * 2}, IDS[:2])}
    b = {"x": _frame({"m": [1.0] * 18}, IDS[:18]), "y": _frame({"m": [0.0] * 2}, IDS[:2])}
    table = _paired_comparison_table(a, b, ["m"], seed_key="k")
    row = table.iloc[0]
    assert row["n_pairs"] == 20 and row["n_domains"] == 2
    assert row["delta"] == pytest.approx(0.5)
    assert row["mean_b"] == pytest.approx(0.5)


def test_swapping_systems_mirrors_result():
    rng = np.random.default_rng(1)
    a = _frame({"m": rng.uniform(0, 1, 20)}, IDS)
    b = _frame({"m": rng.uniform(0, 1, 20)}, IDS)
    ab = _paired_comparison_table({"d": a}, {"d": b}, ["m"], seed_key="k", flip_seed=False).iloc[0]
    ba = _paired_comparison_table({"d": b}, {"d": a}, ["m"], seed_key="k", flip_seed=True).iloc[0]
    assert ba["delta"] == pytest.approx(-ab["delta"])
    assert ba["ci_lower"] == pytest.approx(-ab["ci_upper"])
    assert ba["ci_upper"] == pytest.approx(-ab["ci_lower"])
    assert ba["p"] == ab["p"]


def test_holm_correction_applied():
    rng = np.random.default_rng(2)
    metrics = {f"m{i}": rng.uniform(0, 1, 20) for i in range(5)}
    a = _frame(metrics, IDS)
    b = _frame({k: v + rng.normal(0, 0.05, 20) for k, v in metrics.items()}, IDS)
    table = _paired_comparison_table({"d": a}, {"d": b}, list(metrics), seed_key="k")
    assert (table["p_holm"] >= table["p"]).all()


def test_scenario_frame_drops_record_level_failed_attempts(tmp_path):
    import json

    from apps.analysis import _scenario_frame

    def write(record: str, score: float) -> None:
        d = tmp_path / "records" / record
        d.mkdir(parents=True)
        metric = {"name": "task_completion", "score": score, "normalized_score": score}
        (d / "metrics.json").write_text(
            json.dumps({"record_id": record, "metrics": {"task_completion": metric}, "aggregate_metrics": {}})
        )

    write("A1", 1.0)
    write("A1_failed_attempt_1", 0.0)
    frame = _scenario_frame(tmp_path)
    assert list(frame.index) == ["A1"]
    assert frame.loc["A1", "task_completion"] == 1.0
