"""
Streamlit front end for the benchmark.   Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model
from data_prep import DRIVERS, TARGETS

st.set_page_config(page_title="RM Price Benchmark", layout="wide")

# Chart colours: fixed roles, same everywhere
C_ACTUAL, C_NAIVE, C_RIDGE = "#2a78d6", "#eb6834", "#1baf7a"
C_POS, C_NEG, C_MID = "#2a78d6", "#e34948", "#f0efec"
HZ_LABEL = {3: "3 months", 6: "6 months", 9: "9 months"}


@st.cache_data(show_spinner="Running walk-forward backtest…")
def get_results(alpha: float, fit_intercept: bool):
    return model.run_all(alpha=alpha, fit_intercept=fit_intercept)


def base_layout(fig, title, y_title, height=420):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15)),
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        yaxis_title=y_title,
    )
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Selection")
target = st.sidebar.selectbox("Material", list(TARGETS), format_func=lambda k: TARGETS[k]["label"])
h = st.sidebar.radio("Forecast horizon", model.HORIZONS, format_func=HZ_LABEL.get, horizontal=True)

st.sidebar.header("Ridge settings")
alpha = st.sidebar.select_slider("Regularisation α", [1.0, 10.0, 30.0, 100.0, 300.0, 1000.0], value=model.ALPHA,
                                 help="Higher = coefficients shrink towards 0 = forecast closer to naive.")
fit_intercept = st.sidebar.checkbox("Fit intercept (learn an average drift)", value=model.FIT_INTERCEPT,
                                    help="Off = with neutral features the model predicts 'no change', like naive.")
st.sidebar.caption("Change these and watch the backtest scores move. That is the main lesson of this app.")

res = get_results(alpha, fit_intercept)
panel, bt_all, scores, fcs, coefs = res["panel"], res["backtest"], res["scores"], res["forecasts"], res["coefs"]
meta = TARGETS[target]
unit = meta["unit"]

st.title("Raw-material price forecasting: first benchmark")
st.caption("Naive (price stays where it is) vs. Ridge regression on energy, FX, ore, alloy metals and LME market data. "
           "Monthly data Nov 2016 → Oct 2026.")

tab_data, tab_bt, tab_fc, tab_drv, tab_how = st.tabs(
    ["1 · Data", "2 · Backtest", "3 · Forecast", "4 · What drives Ridge", "How it works"])

# ================================================================= 1 DATA
with tab_data:
    st.subheader("What we combined")
    rows = []
    for k, m in TARGETS.items():
        s = panel[k].dropna()
        rows.append({"Series": m["label"], "Role": "Target (forecast)", "Source": m["source"],
                     "Used for (BOM)": m["bom"], "From": s.index.min().strftime("%Y-%m"),
                     "Last month": s.index.max().strftime("%Y-%m")})
    for k, lbl in DRIVERS.items():
        s = panel[k].dropna()
        rows.append({"Series": lbl, "Role": "Driver (input)", "Source": "data/ energy & RM csv" if k in
                     ("brent_eur", "ttf_eur", "power_de", "eurusd", "iron_ore", "nickel", "zinc") else "LME xlsx",
                     "Used for (BOM)": "", "From": s.index.min().strftime("%Y-%m"),
                     "Last month": s.index.max().strftime("%Y-%m")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Different 'last months' = different publication lags. Each material is forecast from the "
               "latest month where it AND all drivers are known.")

    st.subheader("Material vs. a driver (both rebased to 100)")
    c1, c2 = st.columns([1, 3])
    drv = c1.selectbox("Driver", list(DRIVERS), index=1, format_func=DRIVERS.get)
    start = c1.selectbox("Rebase month", ["2016-11-01", "2019-01-01", "2021-01-01", "2023-01-01"],
                         format_func=lambda s: s[:7])
    sub = panel.loc[start:, [target, drv]].dropna(how="all")
    fig = go.Figure()
    for col, color, name in [(target, C_ACTUAL, meta["label"]), (drv, C_NAIVE, DRIVERS[drv])]:
        s = sub[col].dropna()
        if col in model.LEVEL_DRIVERS:  # spreads can be negative: show raw instead of rebasing
            continue
        fig.add_trace(go.Scatter(x=s.index, y=s / s.iloc[0] * 100, name=name, line=dict(color=color, width=2)))
    if drv in model.LEVEL_DRIVERS:
        c1.info("LME spreads can be negative, so they can't be rebased. See the correlation map below instead.")
    c2.plotly_chart(base_layout(fig, "", f"Index, {start[:7]} = 100"), width="stretch")

    st.subheader(f"Which inputs have predicted the next {HZ_LABEL[h]}?")
    st.caption("Correlation between each feature at month t and the material's % change from t to t+h "
               "(full sample, in-sample, for exploration only). Blue = feature up → price tends to rise later.")
    corr = {}
    for tgt in TARGETS:
        X = model.make_features(panel, tgt)
        y = model.make_target(panel, tgt, h)
        corr[TARGETS[tgt]["label"].split(" (")[0]] = X.corrwith(y)
    corr = pd.DataFrame(corr)
    corr.index = [model.FEATURE_LABELS.get(i, i) for i in corr.index]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-0.8, zmax=0.8,
        colorscale=[[0, C_NEG], [0.5, C_MID], [1, C_POS]], xgap=2, ygap=2,
        text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=11),
        hovertemplate="%{y}<br>→ %{x}: %{z:.2f}<extra></extra>", colorbar=dict(title="corr")))
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")

# ================================================================= 2 BACKTEST
with tab_bt:
    sc = scores[(scores.target == target) & (scores.horizon == h)].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Naive error (MAPE)", f"{sc['MAPE naive %']:.1f}%")
    k2.metric("Ridge error (MAPE)", f"{sc['MAPE ridge %']:.1f}%",
              delta=f"{sc['MAPE ridge %'] - sc['MAPE naive %']:+.1f} pts", delta_color="inverse")
    k3.metric("Skill vs naive", f"{sc['Skill vs naive %']:+.1f}%", help="> 0 means Ridge is better than naive")
    k4.metric("Direction right (Ridge)", f"{sc['Direction hit rate ridge %']:.0f}%", help="50% = coin flip")

    bt = bt_all[(bt_all.target == target) & (bt_all.horizon == h)]
    hist = panel[target].dropna().loc["2019-01-01":]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Actual", line=dict(color=C_ACTUAL, width=2)))
    fig.add_trace(go.Scatter(x=bt.target_month, y=bt.naive, name=f"Naive forecast made {h} m earlier",
                             line=dict(color=C_NAIVE, width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=bt.target_month, y=bt.ridge, name=f"Ridge forecast made {h} m earlier",
                             line=dict(color=C_RIDGE, width=2)))
    st.plotly_chart(base_layout(fig, f"{meta['label']}: what each model predicted {HZ_LABEL[h]} ahead", unit),
                    width="stretch")
    st.caption("Each point on the forecast lines is placed at the month it was predicting. The naive line is "
               "just the actual line shifted right by h months; the gap to the blue line is its error.")

    st.subheader("All materials × horizons")
    tbl = scores.copy()
    tbl["Material"] = tbl.target.map(lambda k: TARGETS[k]["label"])
    tbl = tbl[["Material", "horizon", "n_forecasts", "MAPE naive %", "MAPE ridge %", "Skill vs naive %",
               "Ridge beats naive (share of months) %", "Direction hit rate ridge %"]]
    def _skill_color(v):  # blue = Ridge better than naive, red = worse
        a = min(abs(v) / 40, 1) * 0.45
        return f"background-color: rgba(42,120,214,{a})" if v > 0 else f"background-color: rgba(227,73,72,{a})"

    st.dataframe(tbl.style.format(precision=1).map(_skill_color, subset=["Skill vs naive %"]),
                 hide_index=True, width="stretch")
    st.caption("Backtest = walk-forward from Jan 2021: at every month the model is refit only on data known "
               "at that time. MAPE = mean absolute % error of the price. Skill = 1 − MAPE_ridge / MAPE_naive.")

# ================================================================= 3 FORECAST
with tab_fc:
    f = fcs[fcs.target == target].sort_values("horizon")
    origin = f.origin.iloc[0]
    st.markdown(f"**Forecast origin: {origin:%B %Y}** (latest month with the material and all drivers known). "
                f"Last price: **{f.last_price.iloc[0]:,.1f} {unit}**.")
    hist = panel[target].dropna().loc["2021-01-01":]
    x_fc = [origin] + list(f.target_month)
    fig = go.Figure()
    p0 = f.last_price.iloc[0]
    fig.add_trace(go.Scatter(x=x_fc + x_fc[::-1],
                             y=[p0] + list(f.ridge_high_p90) + list(f.ridge_low_p10[::-1]) + [p0],
                             mode="lines", fill="toself", fillcolor="rgba(27,175,122,0.15)", line=dict(width=0),
                             name="Ridge 10–90% band (from backtest errors)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Actual", line=dict(color=C_ACTUAL, width=2)))
    fig.add_trace(go.Scatter(x=x_fc, y=[f.last_price.iloc[0]] * 4, name="Naive",
                             line=dict(color=C_NAIVE, width=2, dash="dot"), marker=dict(size=8), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=x_fc, y=[f.last_price.iloc[0]] + list(f.ridge), name="Ridge",
                             line=dict(color=C_RIDGE, width=2), marker=dict(size=8), mode="lines+markers"))
    st.plotly_chart(base_layout(fig, f"{meta['label']}: forecast 3 / 6 / 9 months ahead", unit),
                    width="stretch")
    show = f.assign(Material=meta["label"])[["horizon", "target_month", "naive", "ridge", "ridge_change_%",
                                             "ridge_low_p10", "ridge_high_p90"]]
    show.columns = ["Horizon (m)", "For month", "Naive", "Ridge", "Ridge change %", "Ridge p10", "Ridge p90"]
    st.dataframe(show.style.format({"For month": "{:%Y-%m}", "Naive": "{:,.1f}", "Ridge": "{:,.1f}",
                                    "Ridge change %": "{:+.1f}", "Ridge p10": "{:,.1f}", "Ridge p90": "{:,.1f}"}),
                 hide_index=True, width="stretch")
    st.caption("The band is wide on purpose: it is the spread of the model's own past mistakes. "
               "Read it as 'how wrong this kind of forecast has been', not as a guarantee.")

# ================================================================= 4 DRIVERS
with tab_drv:
    cf = coefs[(coefs.target == target) & (coefs.horizon == h)].copy()
    cf["label"] = cf.feature.map(lambda k: model.FEATURE_LABELS.get(k, k))
    cf["pct"] = cf.coef * 100   # effect of a 1-std move in the feature on the forecast % change
    cf = cf.reindex(cf.pct.abs().sort_values().index)
    fig = go.Figure(go.Bar(
        x=cf.pct, y=cf.label, orientation="h",
        marker=dict(color=np.where(cf.pct >= 0, C_POS, C_NEG), line=dict(width=0)),
        hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>"))
    base_layout(fig, f"{meta['label']}, {HZ_LABEL[h]}: effect of a 1-standard-deviation move in each input",
                "", height=560)
    fig.update_layout(hovermode="closest", xaxis_title="Change in forecast (% points)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Model refit on all data. Inputs are standardised, so bar lengths are comparable. Blue = input "
               "rising pushes the forecast up. With ~100 overlapping monthly observations, treat small bars as noise. "
               "Ask whether each sign makes economic sense; if it doesn't, the model is probably fitting coincidence.")

# ================================================================= HOW IT WORKS
with tab_how:
    st.markdown(open(__file__.replace("app.py", "README.md"), encoding="utf-8").read())
