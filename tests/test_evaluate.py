"""Scoring tests using small, deterministic forecasts rather than local outputs."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import evaluate


def test_test_window_uses_each_materials_last_observation():
    panel = pd.DataFrame(
        {"copper": range(12), "steel": [1.0] * 10 + [np.nan, np.nan]},
        index=pd.date_range("2025-01-01", periods=12, freq="MS"),
    )
    assert evaluate.test_start(panel, ["copper", "steel"]) == {
        "copper": pd.Timestamp("2025-04-01"),
        "steel": pd.Timestamp("2025-02-01"),
    }


def test_split_uses_delivery_month_and_includes_boundary():
    forecasts = pd.DataFrame(
        {
            "target": ["copper"] * 3,
            "origin": pd.to_datetime(["2025-09-01"] * 3),
            "horizon": [3, 6, 9],
        }
    )
    before = forecasts.copy(deep=True)
    result = evaluate.assign_sets(forecasts, {"copper": pd.Timestamp("2026-03-01")})
    assert result["set"].tolist() == ["validation", "test", "test"]
    assert result["target_month"].tolist() == list(
        pd.to_datetime(["2025-12-01", "2026-03-01", "2026-06-01"])
    )
    assert_frame_equal(forecasts, before)


def test_score_compares_model_with_naive_on_matching_origins_only():
    origins = pd.date_range("2021-01-01", periods=12, freq="MS")
    rows = []
    for i, origin in enumerate(origins):
        common = {
            "target": "copper",
            "origin": origin,
            "horizon": 3,
            "kind": "month",
            "actual": np.log(1.1),
            "lo": np.nan,
            "hi": np.nan,
        }
        # No naive forecast for the last origin: its model error must be excluded.
        if i < 11:
            rows.append({**common, "model": "Naive", "pred": 0.0})
        rows.append(
            {
                **common,
                "model": "Perfect",
                "pred": np.log(1.1) if i < 11 else 10.0,
                "lo": 0.0,
                "hi": 0.2,
            }
        )

    scores = evaluate.score(pd.DataFrame(rows), {"copper": pd.Timestamp("2026-01-01")})
    row = scores.loc[
        (scores["period"] == "Validation 2015+") & (scores["model"] == "Perfect")
    ].iloc[0]
    assert row["n"] == 11
    assert row["MAPE %"] == pytest.approx(0.0)
    assert row["MAPE naive %"] == pytest.approx(100 / 11)
    assert row["Skill %"] == pytest.approx(100.0)
    assert row["Direction %"] == pytest.approx(100.0)
    assert row["Coverage 80 %"] == pytest.approx(100.0)


@pytest.mark.parametrize("n", [5, 20])
def test_dm_test_returns_nan_for_identical_losses(n):
    losses = np.arange(n, dtype=float)
    assert np.isnan(evaluate.dm_test(losses, losses, 3))


def test_dm_test_requires_at_least_ten_forecasts():
    assert np.isnan(evaluate.dm_test(np.arange(9), np.zeros(9), 3))
