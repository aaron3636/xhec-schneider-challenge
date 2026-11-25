"""
Step 3 - The model zoo. Every model answers the same question for every (material, origin month t):
"what is the log change of the price from t to the target (month t+h, or the quarter ending t+h)?"
and, where the model can, gives a 10%-90% range.

All functions return a long table with columns
    target, origin, horizon, kind, model, pred, lo, hi        (log changes vs P[t])

Models
------
Naive                      price stays where it is (pred = 0)
Futures (LME 3M)           copper/aluminium only: the LME 3-month vs cash spread at t
ETS, ARIMA                 classical univariate time-series models on log price (statsforecast)
Ridge                      linear, one model per material (v1 model, now with more data/features)
Gradient boosting (pooled) ONE tree model trained on ALL materials together (more examples)
Chronos-2                  pretrained foundation model (Amazon), zero-shot on the price history
Chronos-2 + drivers        same, also given energy/FX/ore/alloy-metal prices as past covariates
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import CORE_DRIVERS, HORIZONS, TARGET_TYPES, make_features, make_target

# Early origins have no LME data yet; the imputer then skips those columns (expected).
warnings.filterwarnings("ignore", message="Skipping features without any observed values")

QUANTS = (0.1, 0.5, 0.9)
MIN_TRAIN_ROWS = 24
RIDGE_ALPHA = 100.0
GBM_PARAMS = dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=30,
                  l2_regularization=1.0, random_state=0)
GBM_REFIT_EVERY = 3  # months
CHRONOS_MODEL = "amazon/chronos-2"
CHRONOS_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


def _rows(target, origins, h, kind, model, pred, lo=None, hi=None) -> pd.DataFrame:
    n = len(origins)
    return pd.DataFrame({"target": target, "origin": list(origins), "horizon": h, "kind": kind, "model": model,
                         "pred": pred, "lo": np.nan if lo is None else lo, "hi": np.nan if hi is None else hi},
                        index=range(n))


# ======================================================================= simple benchmarks
def naive(origins: dict) -> pd.DataFrame:
    out = []
    for tgt, ors in origins.items():
        for h in HORIZONS:
            for kind in TARGET_TYPES:
                out.append(_rows(tgt, ors, h, kind, "Naive", np.zeros(len(ors))))
    return pd.concat(out, ignore_index=True)


def futures(panel: pd.DataFrame, origins: dict) -> pd.DataFrame:
    """Market-implied: 3M price / cash price. Only a 3-month tenor is available, so the same
    ratio is used for 6 and 9 months (i.e. 'flat after 3 months')."""
    curve_col = {"copper_eur": "cu_curve", "aluminium_eur": "al_curve"}
    out = []
    for tgt, col in curve_col.items():
        ors = origins[tgt]
        pred = np.log1p(panel[col].reindex(ors).to_numpy() / 100)
        for h in HORIZONS:
            for kind in TARGET_TYPES:
                out.append(_rows(tgt, ors, h, kind, "Futures (LME 3M)", pred))
    return pd.concat(out, ignore_index=True).dropna(subset=["pred"])


# ======================================================================= path models
def _paths_to_rows(paths: pd.DataFrame, model: str) -> pd.DataFrame:
    """paths: target, origin, step(1..9), mean, lo, hi as LOG PRICE; logp0 = log price at origin."""
    out = []
    for (tgt, origin), g in paths.groupby(["target", "origin"], sort=False):
        g = g.sort_values("step")
        m, lo, hi, p0 = g["mean"].to_numpy(), g["lo"].to_numpy(), g["hi"].to_numpy(), g["logp0"].iloc[0]
        for h in HORIZONS:
            sl = slice(h - 3, h)
            vals = {
                "month": (m[h - 1], lo[h - 1], hi[h - 1]),
                # average of the 3 monthly prices; averaging the bounds is an approximation
                "quarter": tuple(np.log(np.mean(np.exp(a[sl]))) for a in (m, lo, hi)),
            }
            for kind, (a, b, c) in vals.items():
                out.append((tgt, origin, h, kind, model, a - p0, b - p0, c - p0))
    return pd.DataFrame(out, columns=["target", "origin", "horizon", "kind", "model", "pred", "lo", "hi"])


def _histories(panel: pd.DataFrame, origins: dict, cols: list[str] | None = None) -> pd.DataFrame:
    """One series per (material, origin): the history known at that origin.
    Small gaps inside a history are forward-filled (path models need regular series)."""
    from features import _lagged
    frames = []
    src = _lagged(panel)  # covariates respect publication lags
    for tgt, ors in origins.items():
        s = panel[tgt]
        s = s.loc[s.first_valid_index():].ffill()
        # Price-like covariates: log, leading gaps back-filled (flat start).
        # Spread-like covariates (futures curve slopes, can be <= 0): raw, leading gaps = 0 ("no signal").
        extra = None
        if cols:
            extra = src[cols].ffill()
            for c in cols:
                if (extra[c].dropna() > 0).all():
                    extra[c] = np.log(extra[c].bfill())
                else:
                    extra[c] = extra[c].fillna(0.0)
            extra = extra.bfill()
        for t in ors:
            h = s.loc[:t]
            f = pd.DataFrame({"unique_id": f"{tgt}|{t:%Y-%m-%d}", "ds": h.index, "y": h.to_numpy()})
            if cols:
                f = f.join(extra.loc[h.index].reset_index(drop=True))
            frames.append(f)
    return pd.concat(frames, ignore_index=True)


def ets_arima(panel: pd.DataFrame, origins: dict) -> pd.DataFrame:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS

    df = _histories(panel, origins)
    df["y"] = np.log(df["y"])
    sf = StatsForecast(models=[AutoETS(season_length=1), AutoARIMA(season_length=1)], freq="MS", n_jobs=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = sf.forecast(df=df, h=9, level=[80])
    fc[["target", "origin"]] = fc["unique_id"].str.split("|", expand=True)
    fc["origin"] = pd.to_datetime(fc["origin"])
    fc["step"] = fc.groupby("unique_id").cumcount() + 1
    last = df.groupby("unique_id")["y"].last()
    fc["logp0"] = fc["unique_id"].map(last)
    out = []
    for name in ("AutoETS", "AutoARIMA"):
        paths = fc.rename(columns={name: "mean", f"{name}-lo-80": "lo", f"{name}-hi-80": "hi"})
        out.append(_paths_to_rows(paths, "ETS" if name == "AutoETS" else "ARIMA"))
    return pd.concat(out, ignore_index=True)


def chronos_inputs(panel: pd.DataFrame, origins: dict) -> pd.DataFrame:
    """Chronos-2 given each material's OWN production inputs + its producers' share index
    (run per material because the inputs differ)."""
    from data_prep import INPUTS
    out = []
    for tgt in origins:
        cols = list(INPUTS[tgt]["weights"]) + [INPUTS[tgt]["producers"]]
        out.append(chronos(panel, {tgt: origins[tgt]}, with_drivers=True, cols=cols, name="Chronos-2 + inputs"))
    return pd.concat(out, ignore_index=True)


# ======================================================================= v4: futures & EU producers
FUT_MODELS = ["Futures (China curve)", "Ridge (futures + producers)", "Chronos-2 + futures", "Chronos-2 + EU producers"]


def futures_china(panel: pd.DataFrame, origins: dict) -> pd.DataFrame:
    """Pure market forecast: the expected change read off the Chinese futures curve of the matching
    product (3/6/9-month price vs 1-month price), applied to the European price."""
    from data_prep import FUTURES_MAP
    out = []
    for tgt, ors in origins.items():
        p = FUTURES_MAP[tgt][0]
        cols = [f"f_{p}_slope{t}" for t in (3, 6, 9)]
        if not all(c in panel for c in cols):
            continue
        sl = panel[cols].reindex(ors).to_numpy()
        curve = np.column_stack([np.zeros(len(ors)), sl])  # tenors 1, 3, 6, 9
        ten = np.array([1, 3, 6, 9])
        for h in HORIZONS:
            for kind in TARGET_TYPES:
                at = h if kind == "month" else h - 1  # quarter ending t+h ~ centred on t+h-1
                pred = np.array([np.interp(at, ten, row) if np.isfinite(row).all() else np.nan for row in curve])
                out.append(_rows(tgt, ors, h, kind, "Futures (China curve)", pred))
    return pd.concat(out, ignore_index=True).dropna(subset=["pred"])


def chronos_futures(panel: pd.DataFrame, origins: dict) -> pd.DataFrame:
    from data_prep import FUTURES_MAP
    out = []
    for tgt in origins:
        p = FUTURES_MAP[tgt][0]
        cols = CORE_DRIVERS + [f"f_{p}_k1", f"f_{p}_slope3", f"f_{p}_slope6", f"f_{p}_slope9"]
        out.append(chronos(panel, {tgt: origins[tgt]}, True, cols=cols, name="Chronos-2 + futures"))
    return pd.concat(out, ignore_index=True)


def chronos_eu_producers(panel: pd.DataFrame, origins: dict) -> pd.DataFrame:
    from data_prep import PRODUCERS_EU
    out = []
    for tgt in origins:
        cols = CORE_DRIVERS + [PRODUCERS_EU[tgt]]
        out.append(chronos(panel, {tgt: origins[tgt]}, True, cols=cols, name="Chronos-2 + EU producers"))
    return pd.concat(out, ignore_index=True)


def _futures_features(panel, tgt):
    from features import make_futures_features
    return make_futures_features(panel, tgt)


_PIPE = None


def chronos(panel: pd.DataFrame, origins: dict, with_drivers: bool, cols: list[str] | None = None,
            name: str | None = None) -> pd.DataFrame:
    import torch
    from chronos import Chronos2Pipeline

    global _PIPE
    if _PIPE is None:
        _PIPE = Chronos2Pipeline.from_pretrained(
            CHRONOS_MODEL, revision=CHRONOS_REVISION, device_map="cpu",
        )
    pipe = _PIPE
    df = _histories(panel, origins, (cols or CORE_DRIVERS) if with_drivers else None)
    df = df.rename(columns={"unique_id": "item_id", "ds": "timestamp", "y": "target"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = pipe.predict_df(df, prediction_length=9, quantile_levels=list(QUANTS), batch_size=64)
    fc[["target_name", "origin"]] = fc["item_id"].str.split("|", expand=True)
    fc["origin"] = pd.to_datetime(fc["origin"])
    fc["step"] = fc.groupby("item_id").cumcount() + 1
    last = df.groupby("item_id")["target"].last()
    fc["logp0"] = np.log(fc["item_id"].map(last))
    paths = pd.DataFrame({"target": fc["target_name"], "origin": fc["origin"], "step": fc["step"],
                          "mean": np.log(fc["0.5"].clip(lower=1e-6)), "lo": np.log(fc["0.1"].clip(lower=1e-6)),
                          "hi": np.log(fc["0.9"].clip(lower=1e-6)), "logp0": fc["logp0"]})
    return _paths_to_rows(paths, name or ("Chronos-2 + drivers" if with_drivers else "Chronos-2"))


# ======================================================================= feature-based ML
def _ridge_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         Ridge(alpha=RIDGE_ALPHA, fit_intercept=False))


def _input_features_specific(panel, tgt):
    from features import make_input_features
    return make_input_features(panel, tgt, specific=True)


def _input_features_generic(panel, tgt):
    from features import make_input_features
    return make_input_features(panel, tgt, specific=False)


def ridge(panel: pd.DataFrame, origins: dict, feat_fn=make_features, name: str = "Ridge"):
    """Walk-forward, refit every month, one model per material x horizon x target type."""
    out, coefs = [], []
    for tgt, ors in origins.items():
        X = feat_fn(panel, tgt)
        for h in HORIZONS:
            for kind in TARGET_TYPES:
                y = make_target(panel, tgt, h, kind)
                usable = y.notna() & X["own_ret_12m"].notna()
                preds = []
                for t in ors:
                    train = usable & (X.index <= t - pd.DateOffset(months=h))
                    if train.sum() < MIN_TRAIN_ROWS:
                        preds.append(np.nan)
                        continue
                    m = _ridge_model().fit(X[train], y[train])
                    preds.append(float(m.predict(X.loc[[t]])[0]))
                out.append(_rows(tgt, ors, h, kind, name, preds))
                # coefficients of the last (most recent) fit, for the "drivers" tab
                names = m[0].get_feature_names_out(X.columns)
                coefs.append(pd.DataFrame({"model": name, "target": tgt, "horizon": h, "kind": kind,
                                           "feature": names, "coef": m[-1].coef_}))
    return pd.concat(out, ignore_index=True).dropna(subset=["pred"]), pd.concat(coefs, ignore_index=True)


def _pooled_table(panel: pd.DataFrame, origins: dict, h: int, kind: str, feat_fn=make_features) -> pd.DataFrame:
    parts = []
    for i, tgt in enumerate(origins):
        X = feat_fn(panel, tgt)
        X["material_id"] = i
        X["y"] = make_target(panel, tgt, h, kind)
        X["target"] = tgt
        X["origin"] = X.index
        parts.append(X[X["own_ret_12m"].notna()])
    return pd.concat(parts, ignore_index=True)


def gbm(panel: pd.DataFrame, origins: dict, feat_fn=make_features, name: str = "Gradient boosting (pooled)"):
    """One gradient-boosting model for ALL materials (material id is a feature),
    3 quantile fits (10/50/90%), refit every 3 months (and at the final origin)."""
    from sklearn.inspection import permutation_importance

    all_or = sorted({t for ors in origins.values() for t in ors})
    refits = [t for t in all_or if (t.month - 1) % GBM_REFIT_EVERY == 0] + [all_or[-1]]
    refits = sorted(set(refits))
    out, imps = [], []
    for h in HORIZONS:
        for kind in TARGET_TYPES:
            tab = _pooled_table(panel, origins, h, kind, feat_fn)
            feats = [c for c in tab.columns if c not in ("y", "target", "origin")]
            for k, r in enumerate(refits):
                nxt = refits[k + 1] if k + 1 < len(refits) else r + pd.DateOffset(days=1)
                train = tab["y"].notna() & (tab["origin"] <= r - pd.DateOffset(months=h))
                if train.sum() < 5 * MIN_TRAIN_ROWS:
                    continue
                pred_rows = tab[(tab["origin"] >= r) & (tab["origin"] < nxt)]
                pred_rows = pred_rows[[o in set(origins[t]) for t, o in zip(pred_rows["target"], pred_rows["origin"])]]
                if pred_rows.empty:
                    continue
                # inputs that never vary in this window (e.g. event flags before 2020, LME before 2016) are dropped
                use = [c for c in feats if tab.loc[train, c].nunique() > 1]
                cat = [use.index("material_id")]
                qp = {}
                for q in QUANTS:
                    m = HistGradientBoostingRegressor(loss="quantile", quantile=q, categorical_features=cat,
                                                      **GBM_PARAMS).fit(tab.loc[train, use], tab.loc[train, "y"])
                    qp[q] = m.predict(pred_rows[use])
                    if q == 0.5 and r == refits[-1] and kind == "month":
                        pi = permutation_importance(m, tab.loc[train, use], tab.loc[train, "y"],
                                                    n_repeats=3, random_state=0, scoring="neg_mean_absolute_error")
                        imps.append(pd.DataFrame({"model": name, "horizon": h, "feature": use,
                                                  "importance": pi.importances_mean}))
                lo, mid, hi = np.sort(np.vstack([qp[0.1], qp[0.5], qp[0.9]]), axis=0)  # no quantile crossing
                out.append(pd.DataFrame({"target": pred_rows["target"].values, "origin": pred_rows["origin"].values,
                                         "horizon": h, "kind": kind, "model": name,
                                         "pred": mid, "lo": lo, "hi": hi}))
    return pd.concat(out, ignore_index=True), pd.concat(imps, ignore_index=True)


INPUT_MODELS = ["Ridge (inputs)", "Gradient boosting (inputs)", "Chronos-2 + inputs"]


def ensemble(preds: pd.DataFrame, name: str = "Ensemble", exclude: list[str] | None = None) -> pd.DataFrame:
    """Equal-weight average of all models (naive included). Decided before seeing results.
    Range = average of the members' 10% and 90% bounds (where available).
    "Ensemble" = the 8 v2 models; "Ensemble + inputs" = all models incl. the v3 input models."""
    keys = ["target", "origin", "horizon", "kind"]
    members = preds[~preds["model"].str.startswith("Ensemble") & ~preds["model"].isin(exclude or [])]
    g = members.groupby(keys)
    ens = g.agg(pred=("pred", "mean"), lo=("lo", "mean"), hi=("hi", "mean"), n_models=("model", "nunique"))
    return ens.reset_index().assign(model=name)
