"""
Step 4 - Scoring, with a VALIDATION set and a held-out TEST set.

Split (by the month a forecast is FOR, not the month it is made):
    Test set        forecasts whose target month is in the last TEST_MONTHS (=9) months with data
                    for that material (e.g. Jan-Sep 2026 when the last price is Sep 2026).
                    For the quarter-average target, the quarter's last month decides.
    Validation set  all earlier forecasts (target months from 2015 up to the test window).
                    ALL model comparisons and choices are made here.
    Train set       not a fixed block: at every forecast month t the models are (re)trained on
                    examples whose outcome was known at t (walk-forward, see models.py).

Every model is compared with the naive forecast on exactly the same forecasts.
    MAPE           mean absolute % error of the price forecast
    Skill          1 - MAPE_model / MAPE_naive   (> 0: better than naive)
    DM p-value     Diebold-Mariano test (HLN small-sample correction, Newey-West variance for
                   overlapping forecasts); only computed with >= 10 forecasts
    Direction      share of forecasts with the right sign of change (ignoring ~flat outcomes)
    Coverage 80%   share of outcomes inside the 10%-90% range (ideal 80%)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TEST_MONTHS = 9
VALIDATION_START = "2015-01-01"
TEST_LABEL = f"Test (last {TEST_MONTHS} months)"
PERIODS = {  # label -> (set, first origin)
    "Validation 2015+": ("validation", "2015-01-01"),
    "Validation 2021+": ("validation", "2021-01-01"),
    TEST_LABEL: ("test", "1900-01-01"),
}
MIN_N = {"validation": 10, "test": 5}


def test_start(panel: pd.DataFrame, targets) -> dict:
    """First target month of the test window, per material."""
    return {t: panel[t].last_valid_index() - pd.DateOffset(months=TEST_MONTHS - 1) for t in targets}


def assign_sets(bt: pd.DataFrame, starts: dict) -> pd.DataFrame:
    """Adds target_month and set ('validation' / 'test') to every forecast row."""
    bt = bt.copy()
    bt["target_month"] = [o + pd.DateOffset(months=int(h)) for o, h in zip(bt["origin"], bt["horizon"])]
    ts = bt["target"].map(starts)
    bt["set"] = np.where(bt["target_month"] >= ts, "test", "validation")
    return bt


def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray, h: int) -> float:
    d = loss_model - loss_bench
    n = len(d)
    if n < 10 or np.allclose(d, 0):
        return np.nan
    dc = d - d.mean()
    lag = max(h - 1, 0)
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if var <= 0:
        return np.nan
    dm = d.mean() / np.sqrt(var / n)
    dm *= np.sqrt(max(n + 1 - 2 * h + h * (h - 1) / n, 1e-9) / n)  # HLN correction
    return float(2 * stats.t.sf(abs(dm), df=n - 1))


def _with_naive(bt: pd.DataFrame) -> pd.DataFrame:
    """Adds the naive forecast's absolute % error to every row (same forecast, same outcome)."""
    keys = ["target", "origin", "horizon", "kind"]
    bt = bt.dropna(subset=["actual", "pred"])
    nv = bt[bt.model == "Naive"].set_index(keys)["pred"].rename("naive_pred")
    bt = bt.join(nv, on=keys).dropna(subset=["naive_pred"])
    bt["ape"] = np.abs(np.exp(bt.pred - bt.actual) - 1) * 100
    bt["ape_naive"] = np.abs(np.exp(bt.naive_pred - bt.actual) - 1) * 100
    return bt


def _metrics(g: pd.DataFrame, h: int, model: str) -> dict:
    moved = (g.actual.abs() > 0.005) & (g.pred != 0)
    band = g.lo.notna() & g.hi.notna()
    return {
        "n": len(g), "MAPE %": g.ape.mean(), "MAPE naive %": g.ape_naive.mean(),
        "Skill %": (1 - g.ape.mean() / g.ape_naive.mean()) * 100,
        "DM p-value": dm_test(g.ape.to_numpy(), g.ape_naive.to_numpy(), h) if model != "Naive" else np.nan,
        "Direction %": (np.sign(g.pred[moved]) == np.sign(g.actual[moved])).mean() * 100 if moved.any() else np.nan,
        "Coverage 80 %": ((g.actual >= g.lo) & (g.actual <= g.hi))[band].mean() * 100 if band.any() else np.nan,
    }


def score(bt: pd.DataFrame, starts: dict) -> pd.DataFrame:
    """Per material x horizon x target x model, for each period (validation 2015+, 2021+, test)."""
    bt = _with_naive(assign_sets(bt, starts))
    rows = []
    for period, (which, first) in PERIODS.items():
        sub = bt[(bt.set == which) & (bt.origin >= first)]
        for (tgt, h, kind, model), g in sub.groupby(["target", "horizon", "kind", "model"]):
            if len(g) >= MIN_N[which]:
                rows.append({"period": period, "target": tgt, "horizon": h, "kind": kind, "model": model,
                             **_metrics(g.sort_values("origin"), h, model)})
    return pd.DataFrame(rows)


def test_summary(bt: pd.DataFrame, starts: dict) -> pd.DataFrame:
    """Test set pooled over all materials (54 forecasts per horizon), per model x horizon x target.
    'Beats naive' = number of materials where the model's test MAPE is below naive's."""
    bt = _with_naive(assign_sets(bt, starts))
    t = bt[bt.set == "test"]
    rows = []
    for (h, kind, model), g in t.groupby(["horizon", "kind", "model"]):
        per_mat = g.groupby("target")[["ape", "ape_naive"]].mean()
        moved = (g.actual.abs() > 0.005) & (g.pred != 0)
        rows.append({"horizon": h, "kind": kind, "model": model, "n": len(g), "materials": len(per_mat),
                     "MAPE %": g.ape.mean(), "MAPE naive %": g.ape_naive.mean(),
                     "Skill %": (1 - g.ape.mean() / g.ape_naive.mean()) * 100,
                     "Beats naive (materials)": int((per_mat.ape < per_mat.ape_naive).sum()),
                     "Direction %": (np.sign(g.pred[moved]) == np.sign(g.actual[moved])).mean() * 100
                     if moved.any() else np.nan})
    return pd.DataFrame(rows)


def select_on_validation(scores: pd.DataFrame, test_sum: pd.DataFrame) -> pd.DataFrame:
    """The 'final model' per horizon and target type = best average skill on Validation 2015+
    (only models available for all 6 materials). Then its test result is looked up."""
    v = scores[(scores.period == "Validation 2015+") & (scores.model != "Naive")]
    full = v.groupby(["kind", "horizon", "model"]).filter(lambda g: g.target.nunique() == 6)
    avg = full.groupby(["kind", "horizon", "model"])["Skill %"].mean().reset_index()
    best = avg.loc[avg.groupby(["kind", "horizon"])["Skill %"].idxmax()]
    out = best.rename(columns={"Skill %": "Validation skill %"}).merge(
        test_sum.rename(columns={"Skill %": "Test skill %"})[
            ["kind", "horizon", "model", "Test skill %", "MAPE %", "MAPE naive %", "Beats naive (materials)", "n"]],
        on=["kind", "horizon", "model"], how="left")
    return out.rename(columns={"model": "Selected model", "MAPE %": "Test MAPE %", "MAPE naive %": "Test MAPE naive %"})
