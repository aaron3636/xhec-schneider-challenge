"""
Step 4 - Scoring. Every model is compared with the naive forecast on exactly the same months.

MAPE           mean absolute % error of the price forecast
Skill          1 - MAPE_model / MAPE_naive   (> 0: better than naive)
DM p-value     Diebold-Mariano test (with Harvey-Leybourne-Newbold small-sample correction and
               Newey-West variance for overlapping forecasts): is the difference vs naive real or
               luck? p < 0.05 = convincing, p > 0.2 = could easily be luck.
Direction      share of months where the sign of the predicted change was right (ignoring ~flat months)
Coverage 80%   share of actual outcomes inside the model's 10%-90% range (ideal: 80%)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PERIODS = {"2015 onwards": "2015-01-01", "2021 onwards": "2021-01-01"}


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
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)  # HLN correction
    return float(2 * stats.t.sf(abs(dm), df=n - 1))


def score(bt: pd.DataFrame) -> pd.DataFrame:
    """bt: one row per (target, origin, horizon, kind, model) with pred, lo, hi, actual (log changes)."""
    bt = bt.dropna(subset=["actual", "pred"])
    naive = bt[bt.model == "Naive"].set_index(["target", "origin", "horizon", "kind"])["pred"]
    rows = []
    for period, start in PERIODS.items():
        sub = bt[bt.origin >= start]
        for (tgt, h, kind, model), g in sub.groupby(["target", "horizon", "kind", "model"]):
            key = list(zip(g.target, g.origin, g.horizon, g.kind))
            nv = naive.reindex(key).to_numpy()
            ok = ~np.isnan(nv)
            g, nv = g[ok], nv[ok]
            if len(g) < 10:
                continue
            ape_m = np.abs(np.exp(g.pred - g.actual) - 1).to_numpy() * 100
            ape_n = np.abs(np.exp(nv - g.actual.to_numpy()) - 1) * 100
            moved = (g.actual.abs() > 0.005) & (g.pred != 0)
            has_band = g.lo.notna() & g.hi.notna()
            rows.append({
                "period": period, "target": tgt, "horizon": h, "kind": kind, "model": model, "n": len(g),
                "MAPE %": ape_m.mean(), "MAPE naive %": ape_n.mean(),
                "Skill %": (1 - ape_m.mean() / ape_n.mean()) * 100,
                "DM p-value": dm_test(ape_m, ape_n, h) if model != "Naive" else np.nan,
                "Direction %": (np.sign(g.pred[moved]) == np.sign(g.actual[moved])).mean() * 100 if moved.any() else np.nan,
                "Coverage 80 %": ((g.actual >= g.lo) & (g.actual <= g.hi))[has_band].mean() * 100 if has_band.any() else np.nan,
            })
    return pd.DataFrame(rows)
