"""Regression tests for target alignment and information available at origin."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from data_prep import DRIVERS, EVENTS
from features import HORIZONS, make_features, make_target


@pytest.fixture
def panel():
    months = pd.date_range("2020-01-01", periods=30, freq="MS")
    frame = pd.DataFrame(
        {name: np.arange(30, dtype=float) + 100 for name in DRIVERS}, index=months
    )
    frame["copper_eur"] = np.arange(30, dtype=float) ** 2 + 100
    for name in EVENTS:
        frame[name] = 0
    return frame


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("kind", ["month", "quarter"])
def test_target_uses_correct_future_prices(panel, horizon, kind):
    result = make_target(panel, "copper_eur", horizon, kind)
    prices = panel["copper_eur"].to_numpy()
    expected = []
    for origin in range(len(prices) - horizon):
        if kind == "month":
            future = prices[origin + horizon]
        else:
            future = prices[origin + horizon - 2 : origin + horizon + 1].mean()
        expected.append(np.log(future / prices[origin]))

    np.testing.assert_allclose(result.iloc[:-horizon], expected, atol=1e-14)
    assert result.iloc[-horizon:].isna().all()
    assert result.index.equals(panel.index)


def test_quarter_target_requires_all_three_prices(panel):
    panel.loc[panel.index[2], "copper_eur"] = np.nan
    result = make_target(panel, "copper_eur", 3, "quarter")
    assert pd.isna(result.iloc[0])
    assert pd.notna(result.iloc[3])


def test_unknown_target_kind_is_rejected(panel):
    with pytest.raises(ValueError, match="annual"):
        make_target(panel, "copper_eur", 3, "annual")


def test_features_respect_publication_lags(panel):
    before = panel.copy(deep=True)
    result = make_features(panel, "copper_eur")

    # Survey data is usable one month later; market prices are available now.
    assert_series_equal(
        result["eu_ind_conf_lvl"],
        panel["eu_ind_conf"].shift(1),
        check_names=False,
    )
    assert_series_equal(result["cu_curve_lvl"], panel["cu_curve"], check_names=False)
    expected = np.log(panel["energy_ppi_eu"].iloc[4] / panel["energy_ppi_eu"].iloc[1])
    assert result["energy_ppi_eu_chg3m"].iloc[5] == pytest.approx(expected)
    assert_frame_equal(panel, before)


def test_future_data_cannot_change_past_features(panel):
    cutoff = panel.index[18]
    before = make_features(panel, "copper_eur")
    panel.loc[panel.index > cutoff, :] *= 100
    after = make_features(panel, "copper_eur")
    assert_frame_equal(before.loc[:cutoff], after.loc[:cutoff])
