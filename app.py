"""
Streamlit front end.   1) python fetch_external.py   2) python run_backtest.py   3) streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_prep import DRIVERS, EVENTS, FUTURES_LABELS, FUTURES_MAP, INPUTS, PRODUCERS_EU, TARGETS
from features import HORIZONS, cost_index, feature_label, lead_lag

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
period = st.sidebar.radio("Evaluate on forecasts made", ["2015 onwards", "2021 onwards"],
                          help="2021+ includes the 2021 surge, 2022 shock and 2025-26 copper rally only.")
st.sidebar.header("Charts")
show = st.sidebar.multiselect("Models to draw (max 4)", avail, max_selections=4,
                              default=[m for m in ["Naive", "Ensemble + futures", "Chronos-2 + EU producers", "Futures (China curve)"] if m in avail])

meta, unit = TARGETS[target], TARGETS[target]["unit"]
st.title("Raw-material price forecasting: model lab")
st.caption(f"{len(avail)} models, walk-forward backtest from Jan 2015, 6 materials, horizons 3/6/9 months. "
           "Skill > 0 means better than the naive forecast (price stays where it is).")

t_lead, t_bt, t_fc, t_inp, t_drv, t_data, t_how = st.tabs(
    ["1 · Leaderboard", "2 · Backtest detail", "3 · Forecast", "4 · Inputs & producers", "5 · Drivers", "6 · Data",
     "How it works"])

sel = scores[(scores.period == period) & (scores.kind == kind)]

# ================================================================= LEADERBOARD
with t_lead:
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

    b = bt[(bt.target == target) & (bt.horizon == h) & (bt.kind == kind) & (bt.origin >= period[:4])]
    b = b.assign(when=[o + pd.DateOffset(months=h) for o in b.origin]).dropna(subset=["actual"])
    act = b[b.model == "Naive"].sort_values("when")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=act.when, y=act.actual_price, name="Actual", line=STYLE["Actual"]))
    for m in show:
        g = b[b.model == m].sort_values("when")
        fig.add_trace(go.Scatter(x=g.when, y=g.pred_price, name=m, line=STYLE[m]))
    what = "average of quarter ending" if kind == "quarter" else "price in"
    st.plotly_chart(layout(fig, f"Forecasts made {h} months earlier vs actual ({what} that month)", unit),
                    width="stretch")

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

# ================================================================= HOW IT WORKS
with t_how:
    st.markdown((Path(__file__).parent / "README.md").read_text(encoding="utf-8"))
