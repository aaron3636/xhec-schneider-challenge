"""
Streamlit front end.   1) python fetch_external.py   2) python run_backtest.py   3) python margin.py
                       4) streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_prep import DRIVERS, EVENTS, FUTURES_LABELS, FUTURES_MAP, INPUTS, PRODUCERS_EU, TARGETS
from evaluate import PERIODS, TEST_LABEL, TEST_MONTHS
from features import HORIZONS, cost_index, feature_label, lead_lag
from margin import GOAL_MARGIN, GROWTH, ML_MODEL, SERIES, compare, compare_yearly
from margin import HORIZONS as M_HORIZONS

OUT = Path(__file__).resolve().parent / "outputs"
st.set_page_config(page_title="RM Price Model Lab", layout="wide")

# One fixed style per model (colour follows the model everywhere; families share a hue)
STYLE = {
    "Actual":                     dict(color="#2a78d6", dash="solid", width=2.5),
    "Naive":                      dict(color="#eb6834", dash="dot", width=2),
    "Futures (LME 3M)":           dict(color="#eda100", dash="dash", width=2),
    "ETS":                        dict(color="#6250d6", dash="dashdot", width=2),
    "ARIMA":                      dict(color="#6250d6", dash="solid", width=2),
    "Ridge":                      dict(color="#e34948", dash="solid", width=2),
    "Ridge (inputs)":             dict(color="#e34948", dash="dash", width=2),
    "Gradient boosting (pooled)": dict(color="#008300", dash="solid", width=2),
    "Gradient boosting (inputs)": dict(color="#008300", dash="dash", width=2),
    "Chronos-2":                  dict(color="#e87ba4", dash="dot", width=2),
    "Chronos-2 + drivers":        dict(color="#e87ba4", dash="dash", width=2),
    "Chronos-2 + inputs":         dict(color="#e87ba4", dash="solid", width=2.5),
    "Futures (China curve)":      dict(color="#eda100", dash="solid", width=2),
    "Ridge (futures + producers)": dict(color="#e34948", dash="dot", width=2),
    "Chronos-2 + futures":        dict(color="#e87ba4", dash="dashdot", width=2.5),
    "Chronos-2 + EU producers":   dict(color="#e87ba4", dash="longdash", width=2),
    "Ensemble":                   dict(color="#1baf7a", dash="dash", width=2.5),
    "Ensemble + inputs":          dict(color="#1baf7a", dash="dot", width=2.5),
    "Ensemble + futures":         dict(color="#1baf7a", dash="solid", width=3),
}
INPUT_PAIRS = [("Ridge", "Ridge (inputs)"), ("Gradient boosting (pooled)", "Gradient boosting (inputs)"),
               ("Chronos-2 + drivers", "Chronos-2 + inputs"), ("Ensemble", "Ensemble + inputs"),
               ("Futures (LME 3M)", "Futures (China curve)"), ("Ridge", "Ridge (futures + producers)"),
               ("Chronos-2 + drivers", "Chronos-2 + futures"), ("Chronos-2 + drivers", "Chronos-2 + EU producers"),
               ("Ensemble", "Ensemble + futures")]
MODELS = [m for m in STYLE if m != "Actual"]
NEG, MID, POS = "#e34948", "#f0efec", "#2a78d6"
HZ = {3: "3 months", 6: "6 months", 9: "9 months"}
KIND = {"month": "Price in month t+h", "quarter": "Average price of the quarter ending t+h"}


@st.cache_data
def load():
    need = ["backtest", "scores", "forecasts", "panel"]
    if not all((OUT / f"{n}.parquet").exists() for n in need):
        return None
    d = {n: pd.read_parquet(OUT / f"{n}.parquet") for n in need}
    for n in ("test_summary", "selected_models", "test_windows"):
        f = OUT / f"{n}.parquet"
        d[n] = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    for n, default in [("ridge", "Ridge"), ("gbm", "Gradient boosting (pooled)")]:
        parts = []
        for suffix, model in [("", default), ("_inputs", None)]:
            f = OUT / "cache" / f"{n}{suffix}_explain.parquet"
            if f.exists():
                x = pd.read_parquet(f)
                if "model" not in x:
                    x["model"] = model
                parts.append(x)
        d[f"{n}_explain"] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return d


@st.cache_data
def load_margin():
    names = ["margin_lines", "margin_cost", "margin_realised", "margin_yearly", "margin_price", "margin_projection"]
    if not all((OUT / f"{n}.parquet").exists() for n in names) or not (OUT / "margin_meta.json").exists():
        return None
    m = {n: pd.read_parquet(OUT / f"{n}.parquet") for n in names}
    m["meta"] = json.loads((OUT / "margin_meta.json").read_text())
    return m


def layout(fig, title, ytitle, height=430):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), height=height, hovermode="x unified",
                      margin=dict(l=10, r=10, t=60, b=10), yaxis_title=ytitle,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    fig.update_xaxes(showgrid=False)
    return fig


def stars(p):
    return "" if pd.isna(p) else "**" if p < 0.05 else "*" if p < 0.10 else ""


d = load()
if d is None:
    st.error("No results yet. Run `python fetch_external.py` and `python run_backtest.py` first.")
    st.stop()
bt, scores, fcs, panel = d["backtest"], d["scores"], d["forecasts"], d["panel"]
avail = [m for m in MODELS if m in set(scores.model)]

# ---------------------------------------------------------------- sidebar
st.sidebar.header("What to predict")
target = st.sidebar.selectbox("Material", list(TARGETS), format_func=lambda k: TARGETS[k]["label"])
h = st.sidebar.radio("Horizon", HORIZONS, format_func=HZ.get, horizontal=True)
kind = st.sidebar.radio("Target", list(KIND), format_func=KIND.get,
                        help="Quarter average = mean price of months t+h-2 … t+h. Closer to quarterly purchasing.")
period = st.sidebar.radio("Evaluate on", list(PERIODS),
                          help=f"Validation = forecasts for months from 2015 up to the test window; all model choices are "
                               f"made here. Test = forecasts for the last {TEST_MONTHS} months of data (9 per material "
                               f"and horizon): reported, never used for choosing.")
is_test = PERIODS[period][0] == "test"
st.sidebar.header("Charts")
show = st.sidebar.multiselect("Models to draw (max 4)", avail, max_selections=4,
                              default=[m for m in ["Naive", "Ensemble + futures", "Chronos-2 + EU producers", "Futures (China curve)"] if m in avail])

meta, unit = TARGETS[target], TARGETS[target]["unit"]
st.title("Raw-material price forecasting: model lab")
st.caption(f"{len(avail)} models, walk-forward backtest from Jan 2015, 6 materials, horizons 3/6/9 months. "
           "Skill > 0 means better than the naive forecast (price stays where it is).")

t_lead, t_bt, t_fc, t_inp, t_drv, t_data, t_mrg, t_how = st.tabs(
    ["1 · Leaderboard", "2 · Backtest detail", "3 · Forecast", "4 · Inputs & producers", "5 · Drivers", "6 · Data",
     "7 · Margin", "How it works"])

sel = scores[(scores.period == period) & (scores.kind == kind)]

# ================================================================= LEADERBOARD
with t_lead:
    selm, tsum, tw = d["selected_models"], d["test_summary"], d["test_windows"]
    if not selm.empty:
        st.subheader(f"Final models: chosen on validation, scored once on the test set")
        win = ", ".join(f"{TARGETS[t]['label'].split(' (')[0]}: {s} →" for t, s in tw["test_start"].items()) if not tw.empty else ""
        fm = selm[selm.kind == kind][["horizon", "Selected model", "Validation skill %", "Test skill %",
                                      "Test MAPE %", "Test MAPE naive %", "Beats naive (materials)", "n"]]
        st.dataframe(fm.style.format({"Validation skill %": "{:+.1f}", "Test skill %": "{:+.1f}", "Test MAPE %": "{:.1f}",
                                      "Test MAPE naive %": "{:.1f}"}), hide_index=True, width="stretch")
        st.caption(f"Rule (fixed in advance): per horizon, the model with the best average skill on Validation 2015+ "
                   f"(models covering all 6 materials). Test = forecasts for each material's last {TEST_MONTHS} months "
                   f"({win} last month), pooled over 6 materials = {int(fm['n'].iloc[0]) if len(fm) else 0} forecasts. "
                   "The test covers ONE 9-month period, so treat it as a sanity check, not a precise ranking.")
        with st.expander("Test set: all models (for information only, do not pick a model from this table)"):
            ta = tsum[tsum.kind == kind].pivot_table(index="model", columns="horizon",
                                                       values=["Skill %", "Beats naive (materials)"])
            ta.columns = [f"{a} {b}m" for a, b in ta.columns]
            ta = ta[[f"Skill % {hh}m" for hh in HORIZONS] + [f"Beats naive (materials) {hh}m" for hh in HORIZONS]]
            st.dataframe(ta.sort_values(f"Skill % {h}m", ascending=False).style.format("{:+.1f}", subset=[
                f"Skill % {hh}m" for hh in HORIZONS]).format("{:.0f}", subset=[
                f"Beats naive (materials) {hh}m" for hh in HORIZONS]), width="stretch")
            st.caption("Example of why: plain Ridge is the worst model over 11 years of validation but looks best "
                       "on these 9 months. Choosing it here would be fitting to one short period.")

    st.subheader(f"Skill vs naive, {HZ[h]} ahead · {KIND[kind].lower()} · {period}")
    s = sel[(sel.horizon == h) & (sel.model != "Naive")]
    z = s.pivot(index="model", columns="target", values="Skill %").reindex(index=[m for m in avail if m != "Naive"],
                                                                         columns=list(TARGETS))
    p = s.pivot(index="model", columns="target", values="DM p-value").reindex_like(z)
    text = [[("" if pd.isna(v) else f"{v:+.0f}%{stars(pv)}") for v, pv in zip(zr, pr)] for zr, pr in zip(z.values, p.values)]
    fig = go.Figure(go.Heatmap(z=z.values, x=[TARGETS[c]["label"].split(" (")[0] for c in z.columns], y=z.index,
                               zmin=-40, zmax=40, colorscale=[[0, NEG], [0.5, MID], [1, POS]], xgap=2, ygap=2,
                               text=text, texttemplate="%{text}", textfont=dict(size=13),
                               hovertemplate="%{y} → %{x}<br>skill %{z:.1f}%<extra></extra>",
                               colorbar=dict(title="skill %")))
    fig.update_layout(height=120 + 38 * len(z), margin=dict(l=10, r=10, t=10, b=10))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Blue = lower error than naive, red = higher. ** = difference vs naive significant at 5% "
               "(Diebold-Mariano test), * = at 10%. Without a star the difference may be luck. "
               "Futures only exists for copper and aluminium.")

    st.subheader("Average over all materials")
    avg = sel[sel.model != "Naive"].groupby(["model", "horizon"]).agg(
        skill=("Skill %", "mean"), sig_better=("DM p-value", lambda x: 0), n=("n", "sum")).reset_index()
    sig = sel[(sel.model != "Naive")].assign(win=lambda x: (x["DM p-value"] < 0.10) & (x["Skill %"] > 0),
                                             loss=lambda x: (x["DM p-value"] < 0.10) & (x["Skill %"] < 0))
    wins = sig.groupby(["model", "horizon"])[["win", "loss"]].sum().reset_index()
    tab = avg.merge(wins, on=["model", "horizon"]).pivot(index="model", columns="horizon", values=["skill", "win", "loss"])
    out = pd.DataFrame(index=tab.index)
    for hh in HORIZONS:
        out[f"Skill {hh}m %"] = tab[("skill", hh)]
    for hh in HORIZONS:
        out[f"Sig. better / worse {hh}m"] = [f"{int(w)} / {int(l)}" for w, l in zip(tab[("win", hh)], tab[("loss", hh)])]
    out = out.sort_values(f"Skill {h}m %", ascending=False)

    def _c(v):
        if not isinstance(v, (int, float)) or pd.isna(v):
            return ""
        a = min(abs(v) / 30, 1) * 0.45
        return f"background-color: rgba(42,120,214,{a})" if v > 0 else f"background-color: rgba(227,73,72,{a})"

    st.dataframe(out.style.format({c: "{:+.1f}" for c in out.columns if c.startswith("Skill")})
                 .map(_c, subset=[c for c in out.columns if c.startswith("Skill")]), width="stretch")
    st.caption("'Sig. better / worse' counts materials (out of 6) where the model beats / loses to naive "
               "with p < 0.10.")

# ================================================================= BACKTEST DETAIL
with t_bt:
    s = sel[(sel.target == target) & (sel.horizon == h)].set_index("model").reindex(avail).dropna(how="all")
    s = s[["n", "MAPE %", "Skill %", "DM p-value", "Direction %", "Coverage 80 %"]].sort_values("MAPE %")
    st.subheader(f"{meta['label']} · {HZ[h]} · {KIND[kind].lower()} · {period}")
    st.dataframe(s.style.format({"n": "{:.0f}", "MAPE %": "{:.1f}", "Skill %": "{:+.1f}", "DM p-value": "{:.2f}",
                                 "Direction %": "{:.0f}", "Coverage 80 %": "{:.0f}"}, na_rep="–"), width="stretch")
    st.caption("Direction: 50% = coin flip. Coverage 80%: share of outcomes inside the model's 10–90% range; "
               "ideal is 80%, far below = overconfident.")

    first = "2024-01-01" if is_test else PERIODS[period][1]
    b = bt[(bt.target == target) & (bt.horizon == h) & (bt.kind == kind) & (bt.origin >= first)]
    if not is_test and "set" in b:
        b = b[b.set == "validation"]
    b = b.assign(when=b["target_month"] if "target_month" in b else
                 [o + pd.DateOffset(months=h) for o in b.origin]).dropna(subset=["actual"])
    act = b[b.model == "Naive"].sort_values("when")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=act.when, y=act.actual_price, name="Actual", line=STYLE["Actual"]))
    for m in show:
        g = b[b.model == m].sort_values("when")
        fig.add_trace(go.Scatter(x=g.when, y=g.pred_price, name=m, line=STYLE[m]))
    what = "average of quarter ending" if kind == "quarter" else "price in"
    tw = d["test_windows"]
    if not tw.empty and target in tw.index:
        t0 = (pd.Timestamp(tw.loc[target, "test_start"]) - pd.DateOffset(days=15)).strftime("%Y-%m-%d")
        t1 = (panel[target].last_valid_index() + pd.DateOffset(days=15)).strftime("%Y-%m-%d")
        fig.add_vrect(x0=t0, x1=t1, fillcolor="rgba(137,135,129,0.18)", line_width=0)
        fig.add_annotation(x=t0, y=1, yref="paper", text="test set", showarrow=False, xanchor="left",
                           yanchor="bottom", font=dict(size=12, color="#898781"))
    st.plotly_chart(layout(fig, f"Forecasts made {h} months earlier vs actual ({what} that month)", unit),
                    width="stretch")
    if is_test:
        st.caption(f"Test view: forecasts from 2024 for context; only the grey window (last {TEST_MONTHS} months) "
                   "is scored in the table above.")

# ================================================================= FORECAST
with t_fc:
    f = fcs[(fcs.target == target) & (fcs.kind == kind)]
    origin, p0 = f.origin.iloc[0], f.price0.iloc[0]
    st.markdown(f"**Forecast made at: {origin:%B %Y}** (latest month with the price and core drivers). "
                f"Last price: **{p0:,.1f} {unit}**.")
    band_model = st.radio("Show 10–90% range of", [m for m in ["Ensemble + inputs", "Ensemble", "Chronos-2 + inputs",
                          "Chronos-2 + drivers", "ARIMA"] if m in set(f.model)], horizontal=True)
    hist = panel[target].dropna().loc["2021-01-01":]
    fig = go.Figure()
    g = f[f.model == band_model].sort_values("horizon")
    xs = [origin] + list(g.target_month)
    fig.add_trace(go.Scatter(x=xs + xs[::-1], y=[p0] + list(g.hi_price) + list(g.lo_price[::-1]) + [p0],
                             fill="toself", fillcolor="rgba(27,175,122,0.15)", line=dict(width=0), mode="lines",
                             name=f"{band_model}: 10–90% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Actual", line=STYLE["Actual"]))
    for m in show:
        g = f[f.model == m].sort_values("horizon")
        if not g.empty:
            fig.add_trace(go.Scatter(x=[origin] + list(g.target_month), y=[p0] + list(g.pred_price), name=m,
                                     line=STYLE[m], mode="lines+markers", marker=dict(size=8)))
    st.plotly_chart(layout(fig, f"{meta['label']}: forecasts 3 / 6 / 9 months ahead", unit), width="stretch")
    tbl = f.pivot_table(index="model", columns="horizon", values="pred_price").reindex([m for m in avail if m in set(f.model)])
    chg = (tbl / p0 - 1) * 100
    show_tbl = pd.concat({f"{hh}m ({(origin + pd.DateOffset(months=hh)):%b %Y})": tbl[hh] for hh in HORIZONS}, axis=1)
    for hh, col in zip(HORIZONS, show_tbl.columns):
        show_tbl[col] = [f"{v:,.0f}  ({c:+.1f}%)" for v, c in zip(tbl[hh], chg[hh])]
    st.dataframe(show_tbl, width="stretch")
    st.caption("Before trusting a model's forecast, check its row in the Leaderboard for this material and horizon.")

# ================================================================= INPUTS & PRODUCERS
with t_inp:
    rec = INPUTS[target]
    st.subheader(f"What goes into {meta['label'].split(' (')[0].lower()}")
    st.markdown(rec["recipe"])
    c1, c2 = st.columns([2, 3])
    w = pd.DataFrame({"Input": [DRIVERS[k][0] for k in rec["weights"]], "Weight in cost index": list(rec["weights"].values()),
                      "Source": [DRIVERS[k][1] for k in rec["weights"]]})
    c1.dataframe(w.style.format({"Weight in cost index": "{:.0%}"}), hide_index=True, width="stretch")
    c1.caption(f"Weights = rough share of production cost (rules of thumb). Producers' shares: "
               f"{DRIVERS[rec['producers']][0]}. **Missing (no free data):** {rec['missing']}.")

    start = "2012-01-01"
    price = panel[target].loc[start:].dropna()
    cost = np.exp(cost_index(panel, target, lagged=False)).loc[start:].dropna()
    eq = panel[rec["producers"]].loc[start:].dropna()
    fig = go.Figure()
    for s_, name, color in [(price, meta["label"].split(" (")[0], STYLE["Actual"]["color"]),
                            (cost, "Production cost index", "#eb6834"), (eq, "Producers' share prices", "#6250d6")]:
        if not s_.empty:
            fig.add_trace(go.Scatter(x=s_.index, y=s_ / s_.iloc[0] * 100, name=name, line=dict(color=color, width=2)))
    layout(fig, "Price vs. production cost and producers' shares", "Index, first month = 100", height=430)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0))
    c2.plotly_chart(fig, width="stretch")

    st.subheader("Do the inputs move BEFORE the material?")
    ll = lead_lag(panel, target)
    fig = go.Figure(go.Heatmap(z=ll.values, x=ll.columns, y=ll.index, zmin=-0.6, zmax=0.6,
                               colorscale=[[0, NEG], [0.5, MID], [1, POS]], xgap=2, ygap=2,
                               text=np.round(ll.values, 2), texttemplate="%{text}", textfont=dict(size=13),
                               hovertemplate="%{y}<br>%{x}: %{z:.2f}<extra></extra>", colorbar=dict(title="corr")))
    fig.update_layout(height=80 + 45 * len(ll), margin=dict(l=10, r=10, t=10, b=10))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Correlation between each input's 3-month % change at month t and the material's % change over the "
               "same 3 months, and over the next 3/6/9 months (2005 onwards, in-sample). 'Same 3 months' = they move "
               "together; the 'Next' columns = the input is a leading indicator. Values around 0.3 are useful signals "
               "for monthly price changes.")

    # ---------------- v4: futures curve and European producers
    fprod = FUTURES_MAP[target][0]
    if f"f_{fprod}_k1" in panel:
        st.subheader(f"Futures curve: {FUTURES_LABELS[fprod]}")
        fc1, fc2 = st.columns([2, 3])
        sl = panel[[f"f_{fprod}_slope{t}" for t in (3, 6, 9)]].dropna()
        if not sl.empty:
            last_m = sl.index[-1]
            curve = [0.0] + list(sl.iloc[-1].to_numpy())
            fig = go.Figure(go.Scatter(x=[1, 3, 6, 9], y=np.expm1(curve) * 100, mode="lines+markers",
                                       line=dict(color="#eda100", width=2), marker=dict(size=9),
                                       hovertemplate="%{x} months: %{y:+.1f}%<extra></extra>"))
            fig.add_hline(y=0, line=dict(color="#898781", width=1))
            layout(fig, f"Curve at end of {last_m:%b %Y}: price for delivery in … months vs 1 month", "% vs 1-month price",
                   height=360).update_layout(hovermode="closest", xaxis_title="Months to delivery")
            fc1.plotly_chart(fig, width="stretch")
            hist_sl = sl[f"f_{fprod}_slope6"] * 100
            fig = go.Figure(go.Scatter(x=hist_sl.index, y=hist_sl, line=dict(color="#eda100", width=2),
                                       name="6M vs 1M futures"))
            fig.add_hline(y=0, line=dict(color="#898781", width=1))
            layout(fig, "History: 6-month futures vs 1-month (above 0 = market expects higher prices)", "%",
                   height=360)
            fc2.plotly_chart(fig, width="stretch")
        st.caption("Chinese exchange prices in CNY: the curve's SHAPE (expected change) is used, not the price level. "
                   "Built from contracts with open interest ≥ 1,000 on the last trading day of each month.")
    eqx = PRODUCERS_EU[target]
    if eqx in panel:
        from fetch_equities import COMPANIES
        group = eqx.replace("eqx_", "")
        members = [n for n in COMPANIES[group] if f"eq_{n}".replace(" ", "_").replace("(", "").replace(")", "") in panel]
        st.caption(f"Producers' share index used for this material (equal-weighted, via Alpha Vantage): "
                   f"**{', '.join(members)}**.")

    st.subheader("Does the input data improve the models?")
    rows = []
    for base, new in INPUT_PAIRS:
        for hh in HORIZONS:
            a = sel[(sel.model == base) & (sel.horizon == hh)].set_index("target")["Skill %"]
            b = sel[(sel.model == new) & (sel.horizon == hh)].set_index("target")["Skill %"]
            if len(a) and len(b):
                rows.append({"Model": new, "Compared with": base, "Horizon": f"{hh}m",
                             "Baseline (avg skill)": a.mean(), "New (avg skill)": b.mean(), "Change": b.mean() - a.mean(),
                             f"{meta['label'].split(' (')[0]}: without": a.get(target, np.nan),
                             f"{meta['label'].split(' (')[0]}: with": b.get(target, np.nan)})
    if rows:
        cmp_ = pd.DataFrame(rows)
        st.dataframe(cmp_.style.format({c: "{:+.1f}" for c in cmp_.columns if c not in ("Model", "Compared with", "Horizon")},
                                       na_rep="–"), hide_index=True, width="stretch")
        st.caption(f"Skill vs naive in % ({KIND[kind].lower()}, {period}). Each v3 model is compared with the same "
                   "model without the production-input data (v2).")

# ================================================================= DRIVERS
with t_drv:
    gi = d["gbm_explain"]
    which = st.radio("Input set", ["v2 (macro, risk, market)", "v3 (production inputs)"], horizontal=True)
    v3 = which.startswith("v3")
    if not gi.empty:
        gname = "Gradient boosting (inputs)" if v3 else "Gradient boosting (pooled)"
        g = gi[(gi.horizon == h) & (gi.model == gname)].copy()
        g["label"] = g.feature.map(feature_label)
        g = g.sort_values("importance").tail(20)
        fig = go.Figure(go.Bar(x=g.importance * 100, y=g.label, orientation="h", marker=dict(color=POS),
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        layout(fig, f"{gname} (all materials), {HZ[h]}: top inputs by permutation importance",
               "", height=560).update_layout(hovermode="closest", xaxis_title="Increase in error if shuffled (% points of log change × 100)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Permutation importance: how much worse the model gets when one input is randomly shuffled. "
                   "Measured on training data of the final fit, price-in-month target.")
    rc = d["ridge_explain"]
    if not rc.empty:
        rname = "Ridge (inputs)" if v3 else "Ridge"
        c = rc[(rc.target == target) & (rc.horizon == h) & (rc.kind == kind) & (rc.model == rname)].copy()
        c["label"] = c.feature.map(feature_label)
        c["pct"] = c.coef * 100
        c = c.reindex(c.pct.abs().sort_values().index).tail(20)
        fig = go.Figure(go.Bar(x=c.pct, y=c.label, orientation="h",
                               marker=dict(color=np.where(c.pct >= 0, POS, NEG)),
                               hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>"))
        layout(fig, f"{rname}, {meta['label']}, {HZ[h]}: effect of a 1-std move (top 20)", "", height=560) \
            .update_layout(hovermode="closest", xaxis_title="Change in forecast (% points)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Blue = input rising pushes the forecast up. Check whether signs make economic sense.")

# ================================================================= DATA
with t_data:
    st.subheader("Sources")
    rows = [{"Series": m["label"], "Role": "Target", "Source": m["source"], "Publication lag used": "–",
             "From": f"{panel[k].first_valid_index():%Y-%m}", "To": f"{panel[k].last_valid_index():%Y-%m}"}
            for k, m in TARGETS.items()]
    rows += [{"Series": lbl, "Role": "Driver", "Source": src, "Publication lag used": f"{lag} month" if lag else "none",
              "From": f"{panel[k].first_valid_index():%Y-%m}", "To": f"{panel[k].last_valid_index():%Y-%m}"}
             for k, (lbl, src, lag) in DRIVERS.items()]
    rows += [{"Series": e.replace("_", " "), "Role": "Event flag", "Source": f"hand-coded {a[:7]} → {b[:7]}",
              "Publication lag used": "none", "From": "1999-01", "To": "2026-10"} for e, (a, b) in EVENTS.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Material vs. a driver (both rebased to 100)")
    c1, c2 = st.columns([1, 3])
    rebaseable = [k for k in DRIVERS if (panel[k].dropna() > 0).all()]
    drv = c1.selectbox("Driver", rebaseable, index=rebaseable.index("ttf_eur"), format_func=lambda k: DRIVERS[k][0])
    start = c1.selectbox("Rebase month", ["2008-01-01", "2013-01-01", "2016-01-01", "2021-01-01"], index=1,
                         format_func=lambda s: s[:7])
    fig = go.Figure()
    for col, color, name in [(target, STYLE["Actual"]["color"], meta["label"]), (drv, "#eb6834", DRIVERS[drv][0])]:
        s_ = panel.loc[start:, col].dropna()
        if not s_.empty:
            fig.add_trace(go.Scatter(x=s_.index, y=s_ / s_.iloc[0] * 100, name=name, line=dict(color=color, width=2)))
    for e, (a, b) in EVENTS.items():
        if b >= start:
            fig.add_vrect(x0=a, x1=b, fillcolor="rgba(137,135,129,0.15)", line_width=0)
    c2.plotly_chart(layout(fig, "", f"Index, {start[:7]} = 100 (grey = event periods)"), width="stretch")

# ================================================================= MARGIN
# Cost blocks of the unit cost chart, in fixed categorical order (validated palette, slots 1-6)
COST_BLOCKS = {
    "Steel (carbon, galvanised, stainless)": (["mat_steel_hdg_de", "mat_steel_cr_de", "mat_stainless_304"], "#2a78d6"),
    "Copper & brass": (["mat_copper_eur"], "#eb6834"),
    "Plastics & epoxy": (["mat_plastics_eu", "mat_epoxy"], "#1baf7a"),
    "Packaging & other material": (["packaging", "mat_hicp_fr"], "#eda100"),
    "Process & labour": (["process", "labour"], "#e87ba4"),
    "Overhead (22.5 %)": (["overhead"], "#008300"),
}
H_COLOR = {3: "#2a78d6", 6: "#eb6834", 9: "#1baf7a"}  # one colour per horizon (palette slots 1-3)
with t_mrg:
    mg = load_margin()
    if mg is None:
        st.info("No margin results yet. Run `python margin.py` (after `run_backtest.py`).")
    else:
        mm, mres, myr, mcost = mg["meta"], mg["margin_realised"], mg["margin_yearly"], mg["margin_cost"]
        st.subheader(f"Realised margin of the {mm['product']}")
        st.caption(
            f"Every month a unit is sold for delivery in 3, 6 or 9 months at the {mm['price_col'].split()[0]} list "
            f"price of the {mm['price_year']} year (price benchmark). Realised margin = price − unit cost in the "
            "delivery month, from the cost workbook. No forecast is used. The three horizons are separate scenarios.")
        c1, c2 = st.columns([1.5, 1])
        growth = c1.radio("Process, labour & packaging grow with", list(GROWTH), format_func=GROWTH.get)
        as_pct = c2.radio("Show margin as", ["€ per unit", "% of price"], horizontal=True) == "% of price"

        r = mres[mres.growth == growth]
        col, ytitle = ("margin_pct", "% of price") if as_pct else ("margin", "€ per unit")
        fig = go.Figure()
        for hh in M_HORIZONS:
            x = r[r.horizon == hh].sort_values("sold")
            fig.add_trace(go.Scatter(
                x=x.sold, y=x[col], name=f"Delivered after {hh} months", mode="lines",
                line=dict(color=H_COLOR[hh], width=2), customdata=np.c_[x.delivery.dt.strftime("%Y-%m"), x.cost],
                hovertemplate=("%{y:.1f} %" if as_pct else "€%{y:,.0f}") + " (delivery %{customdata[0]}, "
                              "cost €%{customdata[1]:,.0f})<extra>%{fullData.name}</extra>"))
        st.plotly_chart(layout(fig, "Realised margin per unit, by month of sale", ytitle, height=420), width="stretch")
        st.caption("The step each January is the new yearly list price (the price benchmark gives one price per "
                   f"year). Costs are known to {mm['series_end']['stainless_304']} (stainless), so the last sales "
                   "shown are those delivered by then.")

        st.markdown("**Average per year of sale**")
        yt = myr[myr.growth == growth].pivot_table(index="year", columns="horizon",
                                                   values=["price", "cost", "margin", "margin_pct", "min_margin_pct"])
        yt = yt.reindex(columns=["price", "cost", "margin", "margin_pct", "min_margin_pct"], level=0)
        names = {"price": "Price €", "cost": "Cost at delivery €", "margin": "Margin €", "margin_pct": "Margin %",
                 "min_margin_pct": "Worst month %"}
        yt.columns = [f"{names[a]} · {b}m" for a, b in yt.columns]
        st.dataframe(yt.style.format("{:,.1f}", na_rep="–"), width="stretch")
        with st.expander("Table: every sale (month × horizon)"):
            st.dataframe(r.assign(sold=r.sold.dt.strftime("%Y-%m"), delivery=r.delivery.dt.strftime("%Y-%m"))
                         [["sold", "horizon", "delivery", "price", "cost_at_sale", "cost", "cost_change", "margin",
                           "margin_pct"]].style.format({c_: "{:,.1f}" for c_ in ["price", "cost_at_sale", "cost",
                                                        "cost_change", "margin", "margin_pct"]}),
                         hide_index=True, width="stretch")

        # ------------------------------------------------------------- with the ML cost projections
        st.divider()
        st.subheader("With our ML cost projections and a goal margin")
        st.caption("At the sale, the unit cost at delivery is projected with the model's forecast for each raw "
                   "material (copper, carbon / galvanised / stainless steel, plastics; epoxy follows plastics; "
                   "inflation-linked items use the latest 12-month rate). Price = projected cost ÷ (1 − goal margin). "
                   "Improvement = margin with ML − status-quo margin (P50 price), for the same sales.")
        g1, g2, g3 = st.columns([1.2, 1.4, 1])
        goal = g1.slider("Goal margin (% of price)", 40, 85, int(round(GOAL_MARGIN * 100)), 1) / 100
        pmodels = [m for m in MODELS if m in set(mg["margin_projection"].model) and m != "Naive"]
        pmodel = g2.selectbox("ML model for the cost projection", pmodels,
                              index=pmodels.index(ML_MODEL) if ML_MODEL in pmodels else 0,
                              help=f"Default = {ML_MODEL}, fixed in advance (README recommendation).")
        hh = g3.radio("Months between sale and delivery", list(M_HORIZONS), horizontal=True, key="ml_h")
        cmp = compare(mres, mg["margin_projection"], goal=goal, model=pmodel)
        cmp = cmp[cmp.growth == growth]
        cy = compare_yearly(cmp)

        k = st.columns(len(M_HORIZONS))
        for i, hz in enumerate(M_HORIZONS):
            a_ = cy[(cy.horizon == hz) & (cy.year == "All")].iloc[0]
            k[i].metric(f"{hz} months: improvement per unit", f"€{a_.improvement:+,.0f}",
                        f"{a_.margin_pct:.1f} % → {a_.margin_ml_pct:.1f} %", delta_color="off",
                        help="Average over all sales; status-quo margin → margin with ML pricing.")

        x = cmp[cmp.horizon == hh].sort_values("sold")
        ml_color = STYLE.get(pmodel, {}).get("color", "#1baf7a")
        ml_name = f"Priced on {pmodel} cost projection"
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("Realised margin (% of price)", "Price asked (€ per unit)"))
        for row, (sq_col, ml_col, fmt) in enumerate([("margin_pct", "margin_ml_pct", "%{y:.1f} %"),
                                                     ("price", "price_ml", "€%{y:,.0f}")], start=1):
            fig.add_trace(go.Scatter(x=x.sold, y=x[sq_col], name="Status quo (P50 benchmark price)", mode="lines",
                                     line=dict(color="#2a78d6", width=2), hovertemplate=fmt, legendgroup="sq",
                                     showlegend=row == 1), row=row, col=1)
            fig.add_trace(go.Scatter(x=x.sold, y=x[ml_col], name=ml_name, mode="lines",
                                     line=dict(color=ml_color, width=2), hovertemplate=fmt, legendgroup="ml",
                                     showlegend=row == 1), row=row, col=1)
        fig.add_hline(y=goal * 100, line=dict(color="#898781", width=1, dash="dash"), row=1, col=1,
                      annotation_text=f"goal {goal:.0%}", annotation_position="bottom right")
        fig = layout(fig, f"Margin and price by month of sale, delivery after {hh} months", "", height=640)
        fig.update_yaxes(title_text="% of price", row=1, col=1)
        fig.update_yaxes(title_text="€ per unit", row=2, col=1)
        fig.update_layout(legend=dict(y=1.06))
        st.plotly_chart(fig, width="stretch")
        st.caption("Top: distance of the ML line from the goal = the forecast error; distance between the two lines = "
                   "the improvement. Bottom: the price we would ask (projected cost ÷ (1 − goal)) vs the P50 benchmark "
                   "price. The improvement comes mostly from the price following the cost instead of a fixed yearly "
                   "list price: we would ask more in 2021–22 when costs jumped, and less than the benchmark in 2026 "
                   "when it rose 40 %.")

        st.markdown("**Improvement per year of sale** (€ per unit, and margin points)")
        iy = cy.pivot_table(index="year", columns="horizon", values=["improvement", "improvement_pp", "gap_to_goal_pp"])
        iy = iy.reindex(columns=["improvement", "improvement_pp", "gap_to_goal_pp"], level=0)
        nm = {"improvement": "Improvement €", "improvement_pp": "Improvement pp", "gap_to_goal_pp": "ML vs goal pp"}
        iy.columns = [f"{nm[a_]} · {b_}m" for a_, b_ in iy.columns]
        st.dataframe(iy.style.format("{:+,.1f}", na_rep="–"), width="stretch")
        with st.expander("Table: every sale, status quo vs ML pricing"):
            st.dataframe(cmp.assign(sold=cmp.sold.dt.strftime("%Y-%m"), delivery=cmp.delivery.dt.strftime("%Y-%m"))
                         [["sold", "horizon", "delivery", "cost_projected", "cost", "projection_error_pct", "price",
                           "price_ml", "margin", "margin_ml", "improvement", "margin_pct", "margin_ml_pct"]]
                         .style.format({c_: "{:,.1f}" for c_ in ["cost_projected", "cost", "projection_error_pct",
                                        "price", "price_ml", "margin", "margin_ml", "improvement", "margin_pct",
                                        "margin_ml_pct"]}), hide_index=True, width="stretch")

        st.divider()
        c = mcost[mcost.growth == growth]
        fig = go.Figure()
        for name, (cols, color) in COST_BLOCKS.items():
            cols = [col_ for col_ in cols if col_ in c]
            fig.add_trace(go.Scatter(x=c.index, y=c[cols].sum(axis=1), name=name, stackgroup="cost", mode="lines",
                                     line=dict(color=color, width=0.5), fillcolor=color,
                                     hovertemplate="€%{y:,.0f}"))
        st.plotly_chart(layout(fig, f"Unit cost, rebuilt monthly (workbook method, base month {mm['base_month']} = "
                                    f"€{mm['total']:,.2f})", "€ per unit", height=420), width="stretch")
        with st.expander("Table: unit cost per month"):
            st.dataframe(c.drop(columns="growth").rename_axis("month").style.format("{:,.1f}"), width="stretch")

        with st.expander("Unit cost build-up (base month) and known data issues"):
            ln = mg["margin_lines"].assign(series=lambda x: x.series.map(SERIES))
            st.dataframe(ln[["part", "material", "mass_g", "qty", "mass_kg_total", "rate_eur_kg", "rate_class",
                             "scrap", "base_eur", "series"]].sort_values("base_eur", ascending=False),
                         hide_index=True, width="stretch")
            st.markdown(
                f"- Packaging: {mm['bom_mass_kg']:.1f} kg × €{mm['packaging_rate']:.2f}/kg = €{mm['packaging']:,.2f}; "
                f"process €{mm['process']:.2f}; labour €{mm['labour']:.2f}; overhead {mm['overhead_rate']:.1%} of "
                f"direct cost = €{mm['overhead']:,.2f}. **Total €{mm['total']:,.2f}** (workbook €{mm['bench_total']:,.2f}).\n"
                "- **Used as is, known issues:** fasteners are 2,500 g × 200 pcs (500 kg, €648) and HV bolts "
                "600 g × 18; packaging is charged on the resulting 715 kg (datasheet: 275 kg). With per-line totals "
                "the unit cost would be about €1,190.\n"
                "- Each rate is the price in the base month and moves with its series (rate × price_t / price_base). "
                "Brass follows copper. Epoxy before 2018 is chained to EU plastics. Lines without a market price "
                "(SF6, wood, paper, labels, seals) follow inflation.")

# ================================================================= HOW IT WORKS
with t_how:
    st.markdown((Path(__file__).parent / "README.md").read_text(encoding="utf-8"))
