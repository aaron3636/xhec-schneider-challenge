"""
Step 2 - Features, two models, an honest backtest, and a forecast from "today".

Idea in one sentence
--------------------
Standing at the end of month t, predict the % change of a material price
between t and t+h (h = 3, 6, 9 months), using only what is known at t.

Why predict the CHANGE and not the price level?
    Prices trend and jump between regimes (2021 surge, 2022 energy shock).
    A model fitted on levels just learns "the price is about what it was".
    The change, log(price[t+h] / price[t]), is much closer to stationary, and
    the naive benchmark is simply "change = 0", which makes the comparison clean.

Model 1 - Naive (random walk):  price[t+h] = price[t].
    Hard to beat for commodity prices. Any ML model must beat this to be useful.

Model 2 - Ridge regression (linear, L2-regularised):
    change[t -> t+h] = w . features[t]
    Why Ridge and not a random forest / boosting / LSTM?
      * ~100 monthly observations: a flexible model would memorise noise.
      * Coefficients are readable: you can see which driver pushes which way.
      * Regularisation keeps it stable with correlated drivers (oil, gas, power).
    Two deliberate settings (both can be changed live in the Streamlit app):
      * fit_intercept=False -> with all features "neutral" the model predicts
        a change of 0, i.e. it falls back to the naive forecast. With an
        intercept, Ridge learned "prices rise ~X% per quarter" from the
        2020-21 boom and kept predicting that drift afterwards.
      * alpha=100 (strong shrinkage) -> only ~30-100 training rows for 16
        correlated features. NOTE: alpha was chosen after looking at backtest
        results (10 / 30 / 100 tried), so the scores are slightly optimistic.
        A proper next step is to tune alpha inside each training window.

Features (all known at the end of month t)
    own_ret_1m/3m/6m/12m  past % change of the material itself (momentum)
    own_gap_ma12          price vs its own 12-month average (mean reversion)
    <driver>_chg3m        3-month % change of energy, FX, ore, alloy metals, LME stocks
    cu_curve / al_curve   LME 3-month price minus cash price (market expectation)

Backtest (walk-forward, expanding window)
    For each month t from 2021 onwards: fit on everything whose outcome was
    already known at t (rows s with s + h <= t), forecast t -> t+h, compare
    with what actually happened. This mimics using the model in real time.

Simplification to keep in mind: we assume month-t data is available at the
end of month t. In reality public data arrive with a 2-6 week lag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import DRIVERS, TARGETS, build_panel

HORIZONS = [3, 6, 9]
ALPHA = 100.0                   # Ridge regularisation strength (see docstring)
FIT_INTERCEPT = False           # False = shrink towards the naive forecast
BACKTEST_START = "2021-01-01"   # first forecast origin in the backtest
MIN_TRAIN_ROWS = 24             # never fit on fewer than 2 years of examples

LEVEL_DRIVERS = ["cu_curve", "al_curve"]                       # already a %, use as is
CHANGE_DRIVERS = [d for d in DRIVERS if d not in LEVEL_DRIVERS]  # use 3m % change

FEATURE_LABELS = {
    "own_ret_1m": "Own price, 1-month change",
    "own_ret_3m": "Own price, 3-month change",
    "own_ret_6m": "Own price, 6-month change",
    "own_ret_12m": "Own price, 12-month change",
    "own_gap_ma12": "Own price vs 12-month average",
    **{f"{d}_chg3m": f"{DRIVERS[d].split(',')[0]}, 3-month change" for d in CHANGE_DRIVERS},
    **{d: DRIVERS[d] for d in LEVEL_DRIVERS},
}


# ---------------------------------------------------------------- features
def make_features(panel: pd.DataFrame, target: str) -> pd.DataFrame:
    y = np.log(panel[target])
    X = pd.DataFrame(index=panel.index)
    for k in (1, 3, 6, 12):
        X[f"own_ret_{k}m"] = y - y.shift(k)
    X["own_gap_ma12"] = y - np.log(panel[target].rolling(12).mean())
    for d in CHANGE_DRIVERS:
        X[f"{d}_chg3m"] = np.log(panel[d]) - np.log(panel[d].shift(3))
    for d in LEVEL_DRIVERS:
        X[d] = panel[d]
    return X


def make_target(panel: pd.DataFrame, target: str, h: int) -> pd.Series:
    """log change from t to t+h, stored on row t."""
    y = np.log(panel[target])
    return y.shift(-h) - y


def _new_model(alpha: float = ALPHA, fit_intercept: bool = FIT_INTERCEPT):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha, fit_intercept=fit_intercept))


# ---------------------------------------------------------------- backtest
def backtest(panel: pd.DataFrame, target: str, h: int, **model_kw) -> pd.DataFrame:
    X = make_features(panel, target)
    yh = make_target(panel, target, h)
    price = panel[target]
    feat_ok = X.notna().all(axis=1) & price.notna()

    rows = []
    origins = [t for t in panel.index if t >= pd.Timestamp(BACKTEST_START) and feat_ok[t] and pd.notna(yh[t])]
    for t in origins:
        # training rows: features complete AND outcome known at time t
        cutoff = t - pd.DateOffset(months=h)
        train = feat_ok & yh.notna() & (panel.index <= cutoff)
        if train.sum() < MIN_TRAIN_ROWS:
            continue
        m = _new_model(**model_kw).fit(X[train], yh[train])
        pred_logret = float(m.predict(X.loc[[t]])[0])
        p0 = price[t]
        rows.append({
            "origin": t,
            "target_month": t + pd.DateOffset(months=h),
            "price_at_origin": p0,
            "actual": p0 * np.exp(yh[t]),
            "naive": p0,
            "ridge": p0 * np.exp(pred_logret),
            "actual_logret": yh[t],
            "ridge_logret": pred_logret,
            "n_train": int(train.sum()),
        })
    return pd.DataFrame(rows)


def score(bt: pd.DataFrame) -> dict:
    """Errors in % of the actual price, so materials are comparable."""
    ape_naive = (bt["naive"] / bt["actual"] - 1).abs() * 100
    ape_ridge = (bt["ridge"] / bt["actual"] - 1).abs() * 100
    moved = bt["actual_logret"].abs() > 0.005  # ignore ~flat periods for direction
    return {
        "n_forecasts": len(bt),
        "MAPE naive %": ape_naive.mean(),
        "MAPE ridge %": ape_ridge.mean(),
        "Skill vs naive %": (1 - ape_ridge.mean() / ape_naive.mean()) * 100,
        "Ridge beats naive (share of months) %": (ape_ridge < ape_naive).mean() * 100,
        "Direction hit rate ridge %": (np.sign(bt.loc[moved, "ridge_logret"]) ==
                                       np.sign(bt.loc[moved, "actual_logret"])).mean() * 100,
    }


# ---------------------------------------------------------------- forecast from today
def final_forecast(panel: pd.DataFrame, target: str, h: int, bt: pd.DataFrame, **model_kw):
    """Fit on all known outcomes, forecast from the latest month with complete features."""
    X = make_features(panel, target)
    yh = make_target(panel, target, h)
    price = panel[target]
    feat_ok = X.notna().all(axis=1) & price.notna()
    train = feat_ok & yh.notna()
    m = _new_model(**model_kw).fit(X[train], yh[train])

    origin = feat_ok[feat_ok].index.max()
    pred = float(m.predict(X.loc[[origin]])[0])
    p0 = price[origin]
    # Uncertainty band = 10th / 90th percentile of past backtest errors (in log terms)
    err = bt["actual_logret"] - bt["ridge_logret"]
    lo, hi = np.percentile(err, [10, 90]) if len(err) > 5 else (np.nan, np.nan)
    forecast = {
        "target": target, "horizon": h, "origin": origin,
        "target_month": origin + pd.DateOffset(months=h),
        "last_price": p0, "naive": p0, "ridge": p0 * np.exp(pred),
        "ridge_low_p10": p0 * np.exp(pred + lo), "ridge_high_p90": p0 * np.exp(pred + hi),
        "ridge_change_%": (np.exp(pred) - 1) * 100,
    }
    coefs = pd.Series(m[-1].coef_, index=X.columns, name="coef")  # standardised -> comparable
    return forecast, coefs


# ---------------------------------------------------------------- run everything
def run_all(alpha: float = ALPHA, fit_intercept: bool = FIT_INTERCEPT):
    kw = {"alpha": alpha, "fit_intercept": fit_intercept}
    panel = build_panel()
    backtests, scores, forecasts, coefs = [], [], [], []
    for tgt in TARGETS:
        for h in HORIZONS:
            bt = backtest(panel, tgt, h, **kw)
            bt.insert(0, "horizon", h)
            bt.insert(0, "target", tgt)
            backtests.append(bt)
            scores.append({"target": tgt, "horizon": h, **score(bt)})
            fc, cf = final_forecast(panel, tgt, h, bt, **kw)
            forecasts.append(fc)
            coefs.append(cf.rename_axis("feature").reset_index().assign(target=tgt, horizon=h))
    return {
        "panel": panel,
        "backtest": pd.concat(backtests, ignore_index=True),
        "scores": pd.DataFrame(scores),
        "forecasts": pd.DataFrame(forecasts),
        "coefs": pd.concat(coefs, ignore_index=True),
    }


if __name__ == "__main__":
    from pathlib import Path

    res = run_all()
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    for name in ("panel", "backtest", "scores", "forecasts", "coefs"):
        res[name].to_csv(out / f"{name}.csv", index=(name == "panel"))
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.precision", 1)
    print(res["scores"].to_string(index=False))
    print()
    print(res["forecasts"][["target", "horizon", "origin", "target_month", "last_price", "ridge",
                            "ridge_low_p10", "ridge_high_p90", "ridge_change_%"]].to_string(index=False))
    print(f"\nSaved CSVs to {out}")
