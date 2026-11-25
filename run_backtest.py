"""
Runs every model through the same walk-forward backtest and saves results for the app.

    python run_backtest.py                 # run models that are not cached yet, then score
    python run_backtest.py --rerun ridge   # recompute one model group (naive, futures, ets_arima,
                                           #   ridge, gbm, chronos, chronos_cov) or "all"

Backtest design: forecast origins are every month from Jan 2015 to the latest month with data.
At each origin a model may only use data up to that month, and training examples whose outcome
was not yet known (origin + h > t) are excluded. The latest origin = the live forecast.
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import models
from data_prep import TARGETS, build_panel
from evaluate import TEST_LABEL, assign_sets, score, select_on_validation, test_start, test_summary
from features import HORIZONS, TARGET_TYPES, make_features, make_target, origin_ok

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("SCHNEIDER_OUTPUT_DIR", HERE / "outputs")).resolve()
CACHE = OUT / "cache"
BACKTEST_START = "2015-01-01"


def get_origins(panel: pd.DataFrame) -> dict:
    origins = {}
    for tgt in TARGETS:
        ok = origin_ok(panel, tgt, make_features(panel, tgt))
        origins[tgt] = list(ok[ok & (ok.index >= BACKTEST_START)].index)
    return origins


def actuals(panel: pd.DataFrame, origins: dict) -> pd.DataFrame:
    rows = []
    for tgt, ors in origins.items():
        for h in HORIZONS:
            for kind in TARGET_TYPES:
                y = make_target(panel, tgt, h, kind).reindex(ors)
                rows.append(pd.DataFrame({"target": tgt, "origin": ors, "horizon": h, "kind": kind,
                                          "actual": y.to_numpy(), "price0": panel[tgt].reindex(ors).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def main():
    seed = int(os.environ.get("SCHNEIDER_SEED", "0"))
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    rerun = sys.argv[sys.argv.index("--rerun") + 1] if "--rerun" in sys.argv else ""
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    origins = get_origins(panel)
    print({t: f"{o[0]:%Y-%m}..{o[-1]:%Y-%m} ({len(o)})" for t, o in origins.items()})

    groups = {
        "naive": lambda: models.naive(origins),
        "futures": lambda: models.futures(panel, origins),
        "ets_arima": lambda: models.ets_arima(panel, origins),
        "ridge": lambda: models.ridge(panel, origins),
        "gbm": lambda: models.gbm(panel, origins),
        "chronos": lambda: models.chronos(panel, origins, with_drivers=False),
        "chronos_cov": lambda: models.chronos(panel, origins, with_drivers=True),
        # v3: same models, but fed each material's production inputs + producers' share prices
        "ridge_inputs": lambda: models.ridge(panel, origins, models._input_features_specific, "Ridge (inputs)"),
        "gbm_inputs": lambda: models.gbm(panel, origins, models._input_features_generic, "Gradient boosting (inputs)"),
        "chronos_inputs": lambda: models.chronos_inputs(panel, origins),
        # v4: Chinese futures curves and European producers' shares
        "futures_china": lambda: models.futures_china(panel, origins),
        "ridge_futures": lambda: models.ridge(panel, origins, models._futures_features, "Ridge (futures + producers)"),
        "chronos_futures": lambda: models.chronos_futures(panel, origins),
        "chronos_eu_producers": lambda: models.chronos_eu_producers(panel, origins),
    }
    preds = []
    for name, fn in groups.items():
        f = CACHE / f"{name}.parquet"
        if f.exists() and rerun not in (name, "all"):
            preds.append(pd.read_parquet(f))
            continue
        t0 = time.time()
        res = fn()
        if isinstance(res, tuple):  # (predictions, explanation table)
            res, extra = res
            extra.to_parquet(CACHE / f"{name}_explain.parquet")
        res.to_parquet(f)
        preds.append(res)
        print(f"  {name:12s} {len(res):6d} rows  {time.time() - t0:6.1f}s")

    preds = pd.concat(preds, ignore_index=True)
    preds = pd.concat([preds,
                       models.ensemble(preds, "Ensemble", exclude=models.INPUT_MODELS + models.FUT_MODELS),
                       models.ensemble(preds, "Ensemble + inputs", exclude=models.FUT_MODELS),
                       models.ensemble(preds, "Ensemble + futures", exclude=models.INPUT_MODELS)],
                      ignore_index=True)
    bt = preds.merge(actuals(panel, origins), on=["target", "origin", "horizon", "kind"], how="left")
    for c in ("pred", "lo", "hi", "actual"):
        bt[f"{c}_price"] = bt["price0"] * np.exp(bt[c])

    last = {t: o[-1] for t, o in origins.items()}
    live = bt[[o == last[t] for t, o in zip(bt.target, bt.origin)]].copy()
    live["target_month"] = [o + pd.DateOffset(months=h) for o, h in zip(live.origin, live.horizon)]

    starts = test_start(panel, TARGETS)
    scores = score(bt, starts)
    test_sum = test_summary(bt, starts)
    selected = select_on_validation(scores, test_sum)
    bt = assign_sets(bt, starts)
    bt.to_parquet(OUT / "backtest.parquet")
    scores.to_parquet(OUT / "scores.parquet")
    test_sum.to_parquet(OUT / "test_summary.parquet")
    selected.to_parquet(OUT / "selected_models.parquet")
    pd.Series({t: s.strftime("%Y-%m") for t, s in starts.items()}, name="test_start").to_frame() \
        .to_parquet(OUT / "test_windows.parquet")
    live.to_parquet(OUT / "forecasts.parquet")
    panel.to_parquet(OUT / "panel.parquet")

    pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 1)
    print("\nTest windows (target months):",
          {t: f"{s:%Y-%m} -> {panel[t].last_valid_index():%Y-%m}" for t, s in starts.items()})
    s = scores[scores.period == "Validation 2015+"]
    piv = s.pivot_table(index="model", columns=["kind", "horizon"], values="Skill %", aggfunc="mean")
    print("\nVALIDATION - average skill vs naive across materials (%), target months 2015 -> test start:")
    print(piv.sort_values(("month", 3), ascending=False).round(1))
    print(f"\nFINAL MODELS chosen on validation, scored once on the {TEST_LABEL.lower()} (pooled, 6 materials):")
    print(selected.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
