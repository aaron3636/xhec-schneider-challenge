"""
Step 2 - Features (what the ML models see at month t) and targets (what they predict).

Targets, both expressed as a log change vs today's price P[t]:
    "month"   : price in month t+h                    log(P[t+h] / P[t])
    "quarter" : AVERAGE price of the 3 months ending t+h  log(mean(P[t+h-2..t+h]) / P[t])
                -> h=3 is "next quarter", h=6 "the quarter after", h=9 "the one after".
                Closer to how Schneider buys (quarterly price adjustments) and smoother.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_prep import DRIVERS, EVENTS

HORIZONS = [3, 6, 9]
TARGET_TYPES = ["month", "quarter"]

# How each driver enters the model
LOG_CHANGE_3M = ["brent_eur", "ttf_eur", "coal", "eurusd", "iron_ore", "nickel", "zinc", "copper_usd",
                 "cu_stocks", "al_stocks", "energy_ppi_eu", "us_indpro"]
DIFF_3M = ["us10y", "eu_ind_conf", "china_cli"]
LEVEL = ["cu_curve", "al_curve", "cu_cot_net", "gscpi", "eu_ind_conf", "china_cli"]
LOG_LEVEL = ["vix", "gpr", "epu"]
CORE_DRIVERS = ["brent_eur", "ttf_eur", "eurusd", "iron_ore", "nickel", "zinc", "copper_usd"]  # must be known at origin

FEATURE_LABELS = {
    "own_ret_1m": "Own price, 1-month change", "own_ret_3m": "Own price, 3-month change",
    "own_ret_6m": "Own price, 6-month change", "own_ret_12m": "Own price, 12-month change",
    "own_gap_ma12": "Own price vs 12-month average", "own_vol_6m": "Own price volatility (6 months)",
    **{f"{d}_chg3m": f"{DRIVERS[d][0].split(',')[0]}, 3-month change" for d in LOG_CHANGE_3M + DIFF_3M},
    **{f"{d}_lvl": f"{DRIVERS[d][0].split(',')[0]}, level" for d in LEVEL + LOG_LEVEL},
    **{e: e.replace("_", " ").capitalize() for e in EVENTS},
}


def feature_label(k: str) -> str:
    if k in FEATURE_LABELS:
        return FEATURE_LABELS[k]
    if k in INPUT_FEATURE_LABELS:
        return INPUT_FEATURE_LABELS[k]
    if k in FUTURES_FEATURE_LABELS:
        return FUTURES_FEATURE_LABELS[k]
    if k.startswith("in_") and k.endswith("_chg3m"):
        return f"Input: {DRIVERS[k[3:-6]][0].split(',')[0].split(' (')[0]}, 3-month change"
    return "Material (which one)" if k == "material_id" else k


def _lagged(panel: pd.DataFrame) -> pd.DataFrame:
    """Apply publication lags: a statistic for month m is only usable from month m+lag."""
    out = panel.copy()
    for d, (_, _, lag) in DRIVERS.items():
        if lag:
            out[d] = out[d].shift(lag)
    return out


def make_features(panel: pd.DataFrame, target: str) -> pd.DataFrame:
    p = _lagged(panel)
    y = np.log(p[target])
    X = pd.DataFrame(index=p.index)
    for k in (1, 3, 6, 12):
        X[f"own_ret_{k}m"] = y - y.shift(k)
    X["own_gap_ma12"] = y - np.log(p[target].rolling(12).mean())
    X["own_vol_6m"] = y.diff().rolling(6).std()
    for d in LOG_CHANGE_3M:
        X[f"{d}_chg3m"] = np.log(p[d]) - np.log(p[d].shift(3))
    for d in DIFF_3M:
        X[f"{d}_chg3m"] = p[d] - p[d].shift(3)
    for d in LEVEL:
        X[f"{d}_lvl"] = p[d]
    for d in LOG_LEVEL:
        X[f"{d}_lvl"] = np.log(p[d])
    for e in EVENTS:
        X[e] = p[e]
    return X.replace([np.inf, -np.inf], np.nan)


def make_target(panel: pd.DataFrame, target: str, h: int, kind: str = "month") -> pd.Series:
    p = panel[target]
    if kind == "month":
        fut = p.shift(-h)
    elif kind == "quarter":
        fut = pd.concat([p.shift(-(h - 2)), p.shift(-(h - 1)), p.shift(-h)], axis=1).mean(axis=1, skipna=False)
    else:
        raise ValueError(kind)
    return np.log(fut) - np.log(p)


# ======================================================================= v3: production inputs
INPUT_FEATURE_LABELS = {
    "cost_chg3m": "Production cost index, 3-month change",
    "cost_chg6m": "Production cost index, 6-month change",
    "cost_gap": "Price vs production cost (vs its 3-year norm)",
    "producers_ret3m": "Producers' share prices, 3-month return",
    "producers_ret6m": "Producers' share prices, 6-month return",
    "eurusd_chg3m": "EUR/USD rate, 3-month change",
}


def cost_index(panel: pd.DataFrame, target: str, lagged: bool = True) -> pd.Series:
    """Weighted average of the inputs' log prices (NaN while any input is missing)."""
    from data_prep import INPUTS
    p = _lagged(panel) if lagged else panel
    return sum(w * np.log(p[c]) for c, w in INPUTS[target]["weights"].items())


def make_input_features(panel: pd.DataFrame, target: str, specific: bool = True) -> pd.DataFrame:
    """Own-price features + cost index + price-vs-cost gap + producers' shares (+ each input).
    specific=False keeps only columns that exist for every material (for the pooled model)."""
    from data_prep import INPUTS
    p = _lagged(panel)
    y = np.log(p[target])
    X = make_features(panel, target)[["own_ret_1m", "own_ret_3m", "own_ret_6m", "own_ret_12m",
                                      "own_gap_ma12", "own_vol_6m"]]
    cost = cost_index(panel, target)
    X["cost_chg3m"] = cost - cost.shift(3)
    X["cost_chg6m"] = cost - cost.shift(6)
    gap = y - cost  # log margin proxy; only its CHANGE vs its own recent norm is meaningful
    X["cost_gap"] = gap - gap.rolling(36, min_periods=24).mean()
    eq = np.log(p[INPUTS[target]["producers"]])
    X["producers_ret3m"] = eq - eq.shift(3)
    X["producers_ret6m"] = eq - eq.shift(6)
    X["eurusd_chg3m"] = np.log(p["eurusd"]) - np.log(p["eurusd"].shift(3))
    if specific:
        for c in INPUTS[target]["weights"]:
            X[f"in_{c}_chg3m"] = np.log(p[c]) - np.log(p[c].shift(3))
    return X.replace([np.inf, -np.inf], np.nan)


# ======================================================================= v4: futures + EU producers
FUTURES_FEATURE_LABELS = {
    "fut_slope3": "Futures: expected change to 3 months (curve)",
    "fut_slope6": "Futures: expected change to 6 months (curve)",
    "fut_slope9": "Futures: expected change to 9 months (curve)",
    "fut_ret3m": "Futures price (China), 3-month change",
    "fut_eom_vs_mid": "Futures price, month-end vs mid-month",
    "fut2_slope6": "2nd futures product: expected change to 6 months",
    "fut2_ret3m": "2nd futures product, 3-month change",
    "eu_producers_ret3m": "European producers' shares, 3-month return",
    "eu_producers_ret6m": "European producers' shares, 6-month return",
}


def make_futures_features(panel: pd.DataFrame, target: str) -> pd.DataFrame:
    """Own-price features + the futures curve of the matching Chinese contract(s) + EU producers' shares.
    Futures and share prices are month-end market prices -> no publication lag."""
    from data_prep import FUTURES_MAP, PRODUCERS_EU
    X = make_features(panel, target)[["own_ret_1m", "own_ret_3m", "own_ret_6m", "own_ret_12m",
                                      "own_gap_ma12", "own_vol_6m"]].copy()
    prods = FUTURES_MAP[target]
    for i, prod in enumerate(prods[:2]):
        pre = "fut" if i == 0 else "fut2"
        k1 = panel.get(f"f_{prod}_k1")
        if k1 is None:
            continue
        ret3 = np.log(k1) - np.log(k1.shift(3))
        if i == 0:
            for t in (3, 6, 9):
                X[f"fut_slope{t}"] = panel.get(f"f_{prod}_slope{t}")
            X["fut_ret3m"] = ret3
            X["fut_eom_vs_mid"] = panel.get(f"f_{prod}_eom_vs_mid")
        else:
            X["fut2_slope6"] = panel.get(f"f_{prod}_slope6")
            X["fut2_ret3m"] = ret3
    eq = panel.get(PRODUCERS_EU[target])
    if eq is not None:
        leq = np.log(eq)
        X["eu_producers_ret3m"] = leq - leq.shift(3)
        X["eu_producers_ret6m"] = leq - leq.shift(6)
    X["eurusd_chg3m"] = np.log(panel["eurusd"]) - np.log(panel["eurusd"].shift(3))
    return X.replace([np.inf, -np.inf], np.nan)


def lead_lag(panel: pd.DataFrame, target: str, start: str = "2005-01-01") -> pd.DataFrame:
    """Correlation of each input's 3-month change at month t with the material's change
    over the same 3 months, and over the NEXT 3 / 6 / 9 months. In-sample, for exploration."""
    from data_prep import DRIVERS, INPUTS
    p = _lagged(panel).loc[:]
    y = np.log(p[target])
    series = {DRIVERS[c][0]: np.log(p[c]) for c in INPUTS[target]["weights"]}
    series["→ Production cost index"] = cost_index(panel, target)
    series["→ Producers' share prices"] = np.log(p[INPUTS[target]["producers"]])
    rows = {}
    for name, s in series.items():
        x = (s - s.shift(3)).loc[start:]
        rows[name] = {
            "Same 3 months": x.corr((y - y.shift(3)).loc[start:]),
            **{f"Next {h} months": x.corr((y.shift(-h) - y).loc[start:]) for h in HORIZONS},
        }
    return pd.DataFrame(rows).T


def origin_ok(panel: pd.DataFrame, target: str, X: pd.DataFrame) -> pd.Series:
    """Months where a forecast can be made: own price + own history + core drivers known."""
    own = ["own_ret_12m", "own_gap_ma12", "own_vol_6m"]
    core = [f"{d}_chg3m" for d in CORE_DRIVERS]
    return panel[target].notna() & X[own + core].notna().all(axis=1)
