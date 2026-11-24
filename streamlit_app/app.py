"""Business-facing preview built from Julius's dual-product margin outputs."""
import os
import sys
from html import escape
from math import ceil
from pathlib import Path

import altair as alt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airset_market_screen import render_market_screen
from forecasts import DEFAULT_OUTPUTS, forecast_model, load_decisions

OUT = os.environ.get("SCHNEIDER_OUTPUT_DIR", str(DEFAULT_OUTPUTS))
RM6 = "RM6_NE_IQI_433520"
AIR = "RMAirSeT IIQ 24kV IEC"
NAMES = {RM6: "RM6 NE-IQI", AIR: "RM AirSeT IIQ"}

st.set_page_config(page_title="Schneider Electric · Decisions", layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"] .block-container{max-width:1160px;padding-top:2.4rem}
[data-testid="stMetric"]{background:rgba(61,205,88,.08);padding:1rem;border-radius:.65rem}
[class*="st-key-adoption_premium_"] [data-testid="stMetricValue"]{color:#b42318}
[class*="st-key-adoption_discount_"] [data-testid="stMetricValue"]{color:#08783c}
[class*="st-key-cost_driver_"] [data-testid="stMetric"]{background:transparent;padding:0}
[class*="st-key-cost_driver_"] [data-testid="stMetricValue"]{font-size:1.65rem}
[class*="st-key-cost_driver_up_"] [data-testid="stMetricValue"]{color:#b42318}
[class*="st-key-cost_driver_down_"] [data-testid="stMetricValue"]{color:#08783c}
[class*="st-key-purchasing_board"] .purchase-table{overflow-x:auto}
.purchase-table table{width:100%;border-collapse:collapse;font-size:.87rem}
.purchase-table th,.purchase-table td{padding:.66rem .7rem;border-bottom:1px solid rgba(115,134,126,.24);text-align:left}
.purchase-table th{background:rgba(61,205,88,.09);white-space:nowrap}
.purchase-table td{font-variant-numeric:tabular-nums}
.purchase-table small{display:block;opacity:.72;white-space:nowrap}
[class*="st-key-unit_cost_up_"] [data-testid="stMetricDelta"]{color:#b42318}
[class*="st-key-unit_cost_up_"] [data-testid="stMetricDelta"] svg{fill:currentColor}
.purchase-table .cost-up{color:#b42318;font-weight:650}
.purchase-table .cost-down{color:#08783c;font-weight:650}
.purchase-table abbr{text-decoration:none;cursor:help}
.quote-threshold{font-size:clamp(1.2rem,2.1vw,1.85rem);line-height:1.2;overflow-wrap:anywhere}
</style>""", unsafe_allow_html=True)
st.caption("SCHNEIDER ELECTRIC × X-HEC  /  GROUP 3")
st.title("Switchgear Decision Desk")
st.caption("Local model outputs · Cost and pricing scenarios")
try:
    meta, forecast, projections, lines = load_decisions(OUT)
except (OSError, ValueError, KeyError) as error:
    st.error(f"Cannot load local decision inputs. {error}")
    st.info("Run run_backtest.py and margin.py first. See the README for local data and output paths.")
    st.stop()

controls = st.columns([1.55, .85, 1.25])
decision = controls[0].radio("Decision basis", ["Quarter-average purchasing", "Single delivery month"],
                             horizontal=True, help="Quarter-average uses the three months ending at the target date. Single delivery month uses only the target month.")
horizon = controls[1].radio("Horizon", [3, 6, 9], format_func=lambda h: f"{h}m", horizontal=True,
                            help="Months from the forecast origin. Sets the detail views; the Purchasing tab compares all three horizons.")
growth = controls[2].selectbox("Factory cost scenario", ["Local inflation, labour and power", "Flat 5% annual growth"],
                              help="Sets the factory cost assumptions for both products. Material forecast paths stay the same.")
kind = "quarter" if decision.startswith("Quarter") else "month"
growth_id = "flat5" if growth.startswith("Flat") else "inflation"
model = forecast_model(kind, horizon)
active = projections.query("kind == @kind and horizon == @horizon and growth == @growth_id")
selected = active[active.model.eq(model)]
baseline = active[active.model.eq("Naive") & active.scenario.eq("Central")].set_index("product")
points = selected[selected.scenario.eq("Central")].set_index("product")
if set(points.index) != set(NAMES):
    st.error("The scenario bundle does not cover both products for these settings.")
    st.stop()
active_forecasts = forecast.query("kind == @kind and horizon == @horizon and model == @model")
target = active_forecasts.target_month.max()
target_months = sorted(active_forecasts.target_month.unique())
windows = ", ".join(f"{pd.Timestamp(month):%b %Y}" for month in target_months)
window_label = "Quarter ending" if kind == "quarter" else "Target month"
st.caption(f"Model: {model} · {window_label}: {windows} · Local cost-driver base: {meta['base_month']}")
if len(target_months) > 1:
    st.caption("Material target months differ. The product scenario combines each material’s latest forecast at the selected horizon. The market screen uses the latest target month.")
if kind == "quarter":
    st.caption("Quarter-average mode applies the average material-price forecast to the cost scenario. "
               "It does not model a purchase schedule or guarantee the cost of a single delivery.")

purchase, compare, quote, adopt, evidence = st.tabs(
    ["Purchasing", "Cost outlook", "Quote review", "AirSeT adoption", "Evidence & assumptions"]
)


def eur(value):
    return f"€{value:,.2f}"


def required_price(cost, margin):
    return cost / (1 - (margin / 100))


def material_change_color(value):
    amount = round(value, 2)
    if amount > 0:
        return "color: #b42318"
    if amount < 0:
        return "color: #08783c"
    return ""


with purchase:
    st.subheader("Material Purchasing Outlook")

    timing_product = st.radio("Product to compare", list(NAMES), format_func=NAMES.get,
                              horizontal=True, key="procurement_timing_product")
    materials = {
        "copper_eur": ("Copper", "Review fixed price or indexation on uncommitted volume."),
        "steel_cr_de": ("Carbon steel", "Compare supplier lock-in terms, especially for AirSeT."),
        "stainless_304": ("Stainless steel", "Use the next-quarter signal in surcharge discussions."),
        "steel_hdg_de": ("Galvanised steel", "Check the supplier’s grade, reset date and surcharge."),
        "plastics_eu": ("Plastics index", "Review contract reset timing and grade-specific pass-through."),
        "aluminium_eur": ("Aluminium", "Check regional premiums separately from the metal benchmark."),
    }
    exposure = lines[lines["product"].eq(timing_product)].groupby("series").base_eur.sum()
    purchasing_rows = []
    material_paths = []
    for target_key, (label, action) in materials.items():
        row = {"Material": label, "Direct exposure (€/unit)": exposure.get(target_key, 0.0), "Buyer action": action}
        central_prices = {}
        for months in (3, 6, 9):
            chosen_model = forecast_model(kind, months)
            match = forecast.query(
                "target == @target_key and kind == @kind and horizon == @months and model == @chosen_model"
            ).sort_values("origin")
            if match.empty:
                row[f"{months}m"] = ("—", "", "", "")
                continue
            value = match.iloc[-1]
            change = value.pred_price / value.price0 - 1
            end = pd.Timestamp(value.target_month)
            start = end - pd.DateOffset(months=2)
            window_label = f"{start:%b}–{end:%b %Y}" if kind == "quarter" else f"{end:%b %Y}"
            rounded = round(change * 100, 1)
            change_text = f"{rounded:+.1f}%" if rounded else "0.0%"
            style = "cost-up" if rounded > 0 else "cost-down" if rounded < 0 else ""
            detail = (f"{chosen_model} · origin {value.origin:%b %Y}. "
                      f"Benchmark {value.price0:,.2f} → {value.pred_price:,.2f}. "
                      "Change = forecast ÷ origin benchmark − 1.")
            row[f"{months}m"] = (change_text, window_label, style, detail)
            central_prices[months] = value.pred_price
            material_paths.append({"Material": label, "Horizon": f"{months}m",
                                   "Impact": row["Direct exposure (€/unit)"] * change,
                                   "Window": window_label, "Model": chosen_model})
        row["Lowest benchmark"] = (f"{min(central_prices, key=central_prices.get)}m"
                                   if central_prices and row["Direct exposure (€/unit)"] > 0 else "—")
        purchasing_rows.append(row)
    purchasing = pd.DataFrame(purchasing_rows).sort_values("Direct exposure (€/unit)", ascending=False)
    top = purchasing.iloc[0]
    with st.container(border=True):
        st.markdown(f"**Start with {top['Material'].lower()} · {eur(top['Direct exposure (€/unit)'])}/unit of direct exposure**")
        st.write(top["Buyer action"])
        if top["Material"] == "Copper":
            st.caption("Copper's directional forecasts showed little advantage over Naive. Check supplier terms before changing timing.")

    headers = [
        ("Material", "Forecast material benchmark; grades and supplier prices may differ."),
        ("Exposure", "Base BOM cost per product unit for directly mapped materials, before overhead."),
        *((f"{months}m", "Change from the forecast origin benchmark. Hover over a value for the model and price basis.")
          for months in (3, 6, 9)),
        ("Lowest forecast", "Window with the lowest central market benchmark among the available rows."),
    ]
    heading = "".join(f'<th scope="col"><abbr title="{escape(help_text)}">{label} ⓘ</abbr></th>'
                      for label, help_text in headers)
    body = []
    for _, row in purchasing.iterrows():
        cells = []
        for months in (3, 6, 9):
            change_text, window_label, style, detail = row[f"{months}m"]
            cells.append(f'<td><abbr class="{style}" title="{escape(detail)}">{escape(change_text)}</abbr>'
                         f'<small>{escape(window_label)}</small></td>')
        body.append(f'<tr><th scope="row">{escape(row["Material"])}</th>'
                    f'<td>{eur(row["Direct exposure (€/unit)"])}</td>{"".join(cells)}'
                    f'<td>{escape(row["Lowest benchmark"])}</td></tr>')
    with st.container(key="purchasing_board"):
        st.html(f'<div class="purchase-table"><table aria-label="Material forecast by purchasing window">'
                f'<thead><tr>{heading}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')
    st.caption("Red = benchmark increase · Green = benchmark decrease · Pricing changes are relative to each forecast origin.")
    if material_paths:
        with st.expander("Chart · material impact by purchasing window", expanded=True):
            paths = pd.DataFrame(material_paths)
            choices = list(paths.Material.unique())
            chosen = st.multiselect("Materials to compare", choices, default=choices,
                                    help="Select multiple materials. Click a legend item to temporarily hide its line.")
            if not chosen:
                st.caption("Select at least one material to show the comparison.")
            else:
                palette = dict(zip(choices, ["#183f93", "#08783c", "#9b5b08", "#7e458f", "#137785", "#a14158"]))
                fig = go.Figure()
                for material in chosen:
                    shown = paths[paths.Material.eq(material)]
                    fig.add_scatter(
                        x=shown.Horizon, y=shown.Impact, name=material, mode="lines+markers",
                        line=dict(color=palette[material], width=2.5), marker=dict(size=7),
                        customdata=shown[["Window", "Model"]],
                        hovertemplate="%{y:+.2f} €/unit<br>%{customdata[0]}<br>%{customdata[1]}",
                    )
                fig.update_layout(
                    height=300, margin=dict(l=8, r=12, t=12, b=10), hovermode="x unified",
                    legend=dict(orientation="h", y=-0.22, x=0),
                    yaxis=dict(title="Change vs origin (€/unit)", zeroline=True, zerolinecolor="#87968e"),
                    xaxis=dict(type="category", categoryorder="array", categoryarray=["3m", "6m", "9m"]),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(f"{NAMES[timing_product]} · Direct BOM exposure × benchmark change. "
                       "Materials with no direct exposure stay at €0/unit.")
    with st.expander("How to use the material signals"):
        for _, row in purchasing.iterrows():
            if row["Direct exposure (€/unit)"] > 0:
                st.markdown(f"**{row['Material']}** · {row['Buyer action']}")
        st.caption("Exposure is base BOM cost per unit before overhead. Brass and epoxy appear separately in the cost breakdown. "
                   "Check storage, financing, demand and supplier commitments before buying.")
        st.caption("Forecasts used · " + " · ".join(f"{months}m: {forecast_model(kind, months)}" for months in (3, 6, 9)))
    st.divider()
    st.subheader("Unit Cost by Purchasing Window",
                 help="Central uses the selected model. Upper stress applies simultaneous upper material forecasts. It is a sensitivity scenario.")
    timing_rows = []
    for months in (3, 6, 9):
        timing_model = forecast_model(kind, months)
        costs = projections.query(
            "product == @timing_product and kind == @kind and growth == @growth_id "
            "and horizon == @months and model == @timing_model"
        ).set_index("scenario")
        if "Central" not in costs.index:
            continue
        central = costs.loc["Central"]
        months_used = forecast.query("kind == @kind and horizon == @months and model == @timing_model").target_month
        price_window = ", ".join(f"{pd.Timestamp(month):%b %Y}" for month in sorted(months_used.unique()))
        upper = costs.at["All-material upper stress", "total"] if "All-material upper stress" in costs.index else None
        timing_rows.append({"Horizon": f"{months}m", "Price window": price_window, "Central cost": central.total,
                            "Upper-stress cost": upper})
    if timing_rows:
        timing = pd.DataFrame(timing_rows)
        timing["vs. 3m"] = timing["Central cost"] - timing.iloc[0]["Central cost"] if timing.iloc[0].Horizon == "3m" else None
        display = timing.rename(columns={"vs. 3m": "Central change vs. 3m"}).copy()
        for column in ("Central cost", "Upper-stress cost"):
            display[column] = display[column].map(lambda value: eur(value) if pd.notna(value) else "—")
        display["Central change vs. 3m"] = display["Central change vs. 3m"].map(
            lambda value: f"{value:+,.2f} €/unit" if pd.notna(value) else "—"
        )
        st.table(display.set_index("Horizon"))
        lowest = min(timing_rows, key=lambda row: row["Central cost"])
        st.write(f"**Lowest modeled central cost: {lowest['Horizon']} · {eur(lowest['Central cost'])}/unit.**")
    st.caption("Check holding costs, supplier commitments and lead times before changing purchase timing. "
               "The upper-stress column shows a simultaneous material shock scenario.")
with compare:
    left, right = st.columns([2.3, 1], gap="large")
    with left:
        st.subheader("Unit Manufacturing Cost Comparison")
        for card, (key, label) in zip(st.columns(2), NAMES.items()):
            cost = points.at[key, "total"]
            change = round(cost - meta["products"][key]["total"], 2)
            delta = f"{change:+,.2f} EUR vs cost base" if change else "0.00 EUR vs cost base"
            panel = card.container(key=f"unit_cost_up_{key}") if change > 0 else card
            panel.metric(label, eur(cost), delta, delta_color="inverse" if change else "off",
                        help="Modeled manufacturing cost per unit using the team's BOM v1 configuration.")
        cost_compare = go.Figure()
        for label, data, color in (
            ("Selected forecast", points, "#08783c"),
            ("Naive", baseline, "#628394"),
        ):
            cost_compare.add_bar(
                x=data.total.reindex(NAMES), y=list(NAMES.values()), orientation="h",
                name=label, marker_color=color, hovertemplate="€%{x:,.2f}/unit",
            )
        cost_compare.update_layout(
            barmode="group", height=235, margin=dict(l=8, r=14, t=44, b=16),
            xaxis=dict(title="Modeled cost (€/unit)", automargin=True),
            yaxis=dict(automargin=True),
            legend=dict(orientation="h", x=0, xanchor="left", y=1, yanchor="bottom",
                        font=dict(size=11)),
        )
        st.plotly_chart(cost_compare, use_container_width=True, config={"displayModeBar": False})
    drivers = {
        "steel_cr_de": "Carbon steel", "steel_hdg_de": "Galvanised steel",
        "stainless_304": "Stainless steel", "copper_eur": "Copper",
        "brass_eur": "Brass", "aluminium_eur": "Aluminium", "plastics_eu": "Plastics",
        "epoxy": "Epoxy", "hicp_fr": "Other materials", "hicp_hu": "Other materials",
    }
    exposure = lines.groupby(["product", "series"]).base_eur.sum()
    changes = {}
    driver_bases = {}
    for key in NAMES:
        contributions = {}
        base_by_material = {}
        for series, amount in exposure.loc[key].items():
            label = drivers.get(series, series)
            column = "mat_hicp" if series in {"hicp_fr", "hicp_hu"} else f"mat_{series}"
            contributions[label] = contributions.get(label, 0.0) + points.at[key, column] - amount
            base_by_material[label] = base_by_material.get(label, 0.0) + amount
        changes[key] = pd.Series(contributions)
        driver_bases[key] = base_by_material
    impact = pd.DataFrame(changes).fillna(0)
    with right:
        st.subheader("Key cost drivers")
        for key, label in NAMES.items():
            driver = impact[key].abs().idxmax()
            change = float(impact.at[driver, key])
            base_cost = driver_bases[key][driver]
            forecast_cost = base_cost + change
            sign = "up" if round(change, 2) > 0 else "down" if round(change, 2) < 0 else "flat"
            with st.container(border=True, key=f"cost_driver_{sign}_{key}"):
                st.caption(label)
                st.metric(
                    driver, f"{change:+,.2f} €/unit",
                    help=f"Forecast direct {driver.lower()} cost ({eur(forecast_cost)}/unit) "
                         f"minus base cost ({eur(base_cost)}/unit) = {change:+,.2f} €/unit. "
                         "This material has the largest absolute change for this product. "
                         "The calculation excludes packaging, labour, process and overhead.",
                )
        st.caption("Largest direct material change vs. base")

    st.subheader("Material Cost Variance vs. Base")
    st.caption("Change in direct material cost per unit. Packaging, labour, process and overhead appear in the breakdown below.")
    impact = impact.loc[impact.abs().max(axis=1).sort_values(ascending=False).index].rename(columns=NAMES)
    material_table = impact.rename_axis("Material").reset_index()
    st.dataframe(material_table.style.map(material_change_color, subset=list(NAMES.values())),
                 column_config={name: st.column_config.NumberColumn(name, format="%+.2f €/unit") for name in NAMES.values()},
                 hide_index=True, use_container_width=True)

    with st.expander("Chart · material cost increases and decreases"):
        bars = go.Figure()
        for product_name, opacity in zip(NAMES.values(), (1, 0.63)):
            values = impact[product_name]
            colors = ["#b42318" if v > 0 else "#087747" if v < 0 else "#a0aca6" for v in values]
            bars.add_bar(x=values, y=impact.index, orientation="h", name=product_name,
                         marker_color=colors, opacity=opacity, hovertemplate="%{x:+.2f} €/unit")
        bars.update_layout(
            barmode="group", height=330, margin=dict(l=8, r=8, t=8, b=8),
            xaxis=dict(title="Change vs base (€/unit)", zeroline=True, zerolinecolor="#87968e"),
            yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(bars, use_container_width=True, config={"displayModeBar": False})
    with st.expander("Manufacturing cost breakdown"):
        fields = [
            ("Materials", "material_parts", "BOM v1 × base rates × 1.08 scrap; indices move each line. Includes modeled residuals."),
            ("Packaging", "packaging", "€1.50/kg × each BOM v1 product mass, then local inflation or flat growth. Separate pallet treatment needs confirmation."),
            ("Process and electricity", "process", "Process base scaled by mass. Local scenario uses 70% inflation and 30% plant power."),
            ("Direct labour", "labour", "Mass-scaled hours with assumed €35/h in France and €14/h in Hungary; then labour index or flat growth."),
            ("Direct cost subtotal", "direct", "Materials + packaging + process and electricity + direct labour."),
            ("Overhead", "overhead", "22.5% of forecast direct cost without extra smoothing."),
            ("Total unit cost", "total", "Direct cost subtotal + overhead."),
        ]
        breakdown = points.copy()
        breakdown["material_parts"] = breakdown.material - breakdown.packaging
        breakdown["direct"] = breakdown.total - breakdown.overhead
        st.dataframe(pd.DataFrame([{"Cost component": label, **{n: eur(breakdown.at[p, key]) for p,n in NAMES.items()},
                                   "Source or assumption": note} for label,key,note in fields]),
                     hide_index=True, use_container_width=True)

with quote:
    thresholds, decision_panel = st.columns([1.75, 1], gap="large")
    with thresholds:
        st.subheader("Fixed-Price Quote Review")
        if kind == "quarter":
            st.info("This quote uses quarter-average costs. Choose Single delivery month above for a specific delivery.")
        with st.container(border=True):
            st.markdown("**Offer settings**")
            settings = st.columns(3)
            product = settings[0].selectbox("Product", list(NAMES), format_func=NAMES.get)
            margin = settings[1].number_input("Target gross margin (%)", min_value=0, max_value=95, value=82,
                                             help="82% is the branch's base assumption. Price = cost ÷ (1 − margin).")
            stress = settings[2].selectbox("Cost-risk scenario", ["Copper-only stress", "All-material upper stress"],
                                          help="Copper-only raises copper to its upper forecast. All-material stress applies upper forecasts together. Neither assigns a probability to the resulting unit cost.")
        central_cost = points.at[product, "total"]
        upper = selected.query("product == @product and scenario == @stress").total.iloc[0]
        central_quote = ceil(required_price(central_cost, margin) * 100) / 100
        stress_quote = ceil(required_price(upper, margin) * 100) / 100
        with st.container(border=True):
            st.markdown("**Calculated quote thresholds**")
            st.caption(f"{NAMES[product]} · {margin}% target gross margin · {stress}")
            for card, label, amount in zip(
                st.columns(3), ["Central quote", "Stress quote", "Additional price buffer"],
                [central_quote, stress_quote, stress_quote - central_quote]
            ):
                with card.container(border=True):
                    st.caption(label)
                    st.markdown(f'<strong class="quote-threshold">{eur(amount)}</strong>', unsafe_allow_html=True)
            with st.expander("Pricing basis"):
                st.write(f"Central unit cost **{eur(central_cost)}** · Stress unit cost **{eur(upper)}**")
                st.caption(f"Naive quote at the same margin: {eur(required_price(baseline.at[product, 'total'], margin))}. "
                           "Stress thresholds reflect the selected sensitivity.")
    with decision_panel:
        st.subheader("Quote decision")
        offer = st.number_input("Customer offer (€ per unit)", value=None, min_value=.01, step=1.0,
                                format="%.2f",
                                help="Enter the proposed fixed selling price to test it against the target gross margin.")
        if offer is None:
            st.metric("Price that covers both scenarios", eur(max(central_quote, stress_quote)),
                      help="Higher of the central and stress thresholds at the selected target margin.")
        else:
            for label, cost, threshold in (
                ("Central", central_cost, central_quote),
                (stress, upper, stress_quote),
            ):
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    shortfall = round(threshold - offer, 2)
                    if shortfall > 0:
                        st.error(f"Negotiate to at least {eur(threshold)}/unit")
                        st.caption(f"{eur(shortfall)}/unit above the current offer")
                    else:
                        st.success("Meets target")
                    st.caption(f"{1 - cost / offer:.2%} modeled gross margin · Minimum {eur(threshold)}/unit")
            margin_points = pd.DataFrame({
                "Scenario": ["Central", "Stress"],
                "Margin": [1 - central_cost / offer, 1 - upper / offer],
                "Status": ["Meets target" if offer >= threshold else "Below target"
                           for threshold in (central_quote, stress_quote)],
            })
            dots = alt.Chart(margin_points).mark_circle(size=85).encode(
                x=alt.X("Margin:Q", title="Gross margin", axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)),
                y=alt.Y("Scenario:N", sort=["Central", "Stress"], title=None),
                color=alt.Color("Status:N", scale=alt.Scale(
                    domain=["Meets target", "Below target"], range=["#087747", "#b42318"]), legend=None),
                tooltip=["Scenario", "Status", alt.Tooltip("Margin:Q", format=".2%")],
            )
            goal = alt.Chart(pd.DataFrame({"Target": [margin / 100]})).mark_rule(
                strokeDash=[4, 4], color="#62746b"
            ).encode(x=alt.X("Target:Q", scale=alt.Scale(zero=False)), tooltip=alt.Tooltip("Target:Q", format=".0%"))
            st.caption(f"Gross margin at this offer · dashed line = {margin}% target")
            st.altair_chart((dots + goal).properties(height=76), use_container_width=True)

with adopt:
    st.subheader("AirSeT Quote Comparison")
    scenario_costs = selected[selected.scenario.eq(stress)].set_index("product").total
    quotes = pd.DataFrame({
        "Central quote": points.total.map(lambda cost: required_price(cost, margin)),
        stress: scenario_costs.map(lambda cost: required_price(cost, margin)),
    }).reindex(list(NAMES))
    gap = quotes.loc[AIR] - quotes.loc[RM6]
    st.caption(f"Target-margin quotes · {margin}% gross margin and {stress.lower()} from Quote review · EUR per unit")
    st.dataframe(quotes.rename(index=NAMES).rename_axis("Product").reset_index(),
                 column_config={name: st.column_config.NumberColumn(name, format="€%.2f") for name in quotes},
                 hide_index=True, use_container_width=True)
    cards = st.columns(2)
    for index, (card, (scenario, amount)) in enumerate(zip(cards, gap.items())):
        amount = round(amount, 2)
        status = "premium" if amount > 0 else "discount" if amount < 0 else "parity"
        panel = card.container(key=f"adoption_{status}_{index}")
        panel.metric(f"AirSeT quote gap · {scenario}", eur(amount),
                     help="AirSeT quote minus RM6 quote at the same target margin. "
                          "Positive means AirSeT costs more upfront.")
    if gap.iloc[0] > 0:
        st.write(f"At the central quotes, a buyer would need **{eur(gap.iloc[0])}/unit** in verified lifecycle savings "
                 "at present value for AirSeT to break even.")
    else:
        st.write("At the central quotes, AirSeT is at or below the RM6 upfront quote.")
    st.divider()
    st.subheader("AirSeT negotiation range",
                 help="The profit-preserving floor matches RM6 gross profit per unit. "
                      "The upper end applies the same gross-margin target to AirSeT.")
    negotiation_case = st.radio("Cost basis for negotiation", ["Central", stress], horizontal=True,
                                key="airset_negotiation_basis")
    costs = points.total if negotiation_case == "Central" else scenario_costs
    rm6_cost, air_cost = costs.loc[RM6], costs.loc[AIR]
    rm6_offer = ceil(required_price(rm6_cost, margin) * 100) / 100
    target_offer = ceil(required_price(air_cost, margin) * 100) / 100
    rm6_profit = rm6_offer - rm6_cost
    profit_floor = ceil(round((air_cost + rm6_profit) * 100, 8)) / 100
    if profit_floor <= target_offer:
        with st.container(border=True):
            st.markdown(f"**{eur(profit_floor)}–{eur(target_offer)}/unit** preserves at least RM6’s modeled "
                        f"gross profit of **{eur(rm6_profit)}/unit** through the {margin}% target-margin quote.")
    else:
        st.info("The equal-profit price is above the target-margin quote for this cost basis.")
    st.caption(f"{negotiation_case} cost basis · RM6 {eur(rm6_cost)}/unit · AirSeT {eur(air_cost)}/unit")
    offer_options = [
        ("Preserve RM6 gross profit", profit_floor),
        ("Apply target gross margin", target_offer),
    ]
    negotiation = pd.DataFrame([
        {"AirSeT pricing option": label, "Quote / unit": price,
         "Gross margin": 100 * (price - air_cost) / price,
         "vs target (pp)": round(100 * (price - air_cost) / price - margin, 2),
         "Gross profit / unit": price - air_cost,
         "Profit change vs RM6": round(price - air_cost - rm6_profit, 2),
         "Profit change vs AirSeT target": round(price - target_offer, 2)}
        for label, price in offer_options
    ])
    st.dataframe(
        negotiation.style.map(lambda value: material_change_color(-value),
                              subset=["Profit change vs RM6", "Profit change vs AirSeT target"])
        .map(lambda value: "color: #2462ae" if value < 0 else "", subset=["vs target (pp)"]),
        column_config={
            "Quote / unit": st.column_config.NumberColumn(format="€%.2f"),
            "Gross margin": st.column_config.NumberColumn(format="%.2f%%"),
            "vs target (pp)": st.column_config.NumberColumn(
                format="%+.2f pp", help="AirSeT gross margin minus the target gross margin, in percentage points."),
            "Gross profit / unit": st.column_config.NumberColumn(format="€%.2f"),
            "Profit change vs RM6": st.column_config.NumberColumn(format="%+.2f €"),
            "Profit change vs AirSeT target": st.column_config.NumberColumn(format="%+.2f €"),
        },
        hide_index=True, use_container_width=True,
    )
    st.divider()
    render_market_screen(target, kind)

with evidence:
    st.subheader("Forecast Evidence & Cost Assumptions")
    st.caption("Forecasts come from the local main pipeline. Date and model provenance are shown below. High-side stresses are cost sensitivities.")
    st.write("Rachel recommended 22.5% on forecast direct costs without additional smoothing. Olivier’s 275 kg packaging instruction "
             "relates to the legacy RM6 reference teardown. This branch’s comparison uses 310 kg and 547.3 kg from BOM v1, "
             "which needs reconciliation with packaging scope and pallet/crate treatment.")
    showing = forecast.query("kind == @kind and horizon == @horizon and model == @model")[[
        "target", "model", "origin", "target_month", "price0", "pred_price", "hi_price"]]
    st.dataframe(showing, hide_index=True, use_container_width=True)
    with st.expander("BOM costs, unit rates and price mappings"):
        st.dataframe(lines[["product", "part", "mass_kg_total", "rate_eur_kg", "scrap", "base_eur", "series"]],
                     hide_index=True, use_container_width=True)
