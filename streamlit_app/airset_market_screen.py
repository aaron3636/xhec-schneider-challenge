"""Screen markets for 24 kV switchgear using sourced regulatory milestones."""
import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html

EU = frozenset("""
040 056 100 191 196 203 208 233 246 250 276 300 348 372
380 428 440 442 470 528 616 620 642 703 705 724 752
""".split())
COLORS = {
    "Restriction in force": "#08783c",
    "Transition watch": "#ad6b00",
    "No binding date in scope": "#b42318",
    "Not assessed": "#ccd2d0",
}
EU_SOURCE = "https://eur-lex.europa.eu/eli/reg/2024/573/oj/eng"
CA_SOURCE = "https://ww2.arb.ca.gov/sites/default/files/barcu/board/15day/sf6/fro.pdf"
GB_SOURCE = "https://assets.publishing.service.gov.uk/media/6ad75df7e2ddccf405a7bf3c/pathways-to-sf6-free-networks.pdf"


def market_status(reference, cutoff, milestone, binding):
    if binding and milestone <= reference:
        return "Restriction in force"
    if milestone <= cutoff:
        return "Transition watch"
    return "No binding date in scope" if not binding else "Not assessed"


def svg_ring(ring):
    """Unwrap dateline crossings, then draw each visible world copy."""
    points = []
    previous = ring[0][0]
    for lon, lat in ring:
        lon += 360 * round((previous - lon) / 360)
        points.append((lon, lat))
        previous = lon
    return [
        "M" + " L".join(f"{lon + 180 + offset:.2f},{90 - lat:.2f}" for lon, lat in points) + " Z"
        for offset in (-360, 0, 360)
        if min(lon for lon, _ in points) + offset < 180
        and max(lon for lon, _ in points) + offset > -180
    ]


def svg_region(polygons, name, status, border=".28"):
    rings = [path for polygon in polygons for ring in polygon for path in svg_ring(ring)]
    title = escape(f"{name} · {status}")
    return f'<path d="{" ".join(rings)}" fill="{COLORS[status]}" stroke-width="{border}"><title>{title}</title></path>'


def render_customer_lookup(countries):
    st.markdown("**Check a customer operating market**")
    st.caption("New 24 kV sites · Sources reviewed Nov 2026")
    options = {row["properties"]["name"]: row.get("id") for row in countries}
    # Natural Earth's low-resolution map omits Malta.
    options["Malta"] = "470"
    market = st.selectbox("Customer operating country or market", sorted(options),
                          index=None, placeholder="Choose the installation location",
                          help="Use the equipment site, which can differ from the customer's headquarters.")
    if market is None:
        return
    if options[market] in EU:
        st.success("Binding · 1 January 2026")
        st.write("The EU restriction generally applies to putting new medium-voltage switchgear for primary or "
                 "secondary distribution up to and including 24 kV into operation when it relies on fluorinated "
                 "greenhouse gases for insulation or breaking. Check exemptions and the site commissioning date.")
        st.markdown(f"[EU Regulation 2024/573, Article 13]({EU_SOURCE})")
    elif options[market] == "826":
        territory = st.selectbox("Installation territory", ["Great Britain", "Northern Ireland"], index=None)
        if territory == "Great Britain":
            st.warning("Research roadmap · 2028–29 indicative")
            st.write("A study published by DESNZ outlines a possible transition for new switchgear up to 24 kV. "
                     "The reviewed source gives no binding switchgear phase-out date for Great Britain.")
            st.markdown(f"[DESNZ research, October 2026, pp. 56–57]({GB_SOURCE})")
        elif territory:
            st.info("Northern Ireland needs a separate applicability check. This lookup has no verified entry for it.")
    elif options[market] == "840":
        territory = st.selectbox("Installation state", ["California", "Another state"], index=None)
        if territory == "California":
            st.success("Binding · 1 January 2025 for covered aboveground 24 kV equipment")
            st.write("California's acquisition restrictions depend on the switchgear configuration and rating. "
                     "Check the exact product and applicable exceptions.")
            st.markdown(f"[California Air Resources Board, final regulation]({CA_SOURCE})")
        elif territory:
            st.info("This lookup has no verified entry for that state.")
    else:
        st.info("This market has no verified entry in the current lookup. Check the local regulator for applicable rules and proposals.")



def render_market_screen(target, kind):
    st.subheader("Where to prioritize AirSeT")
    st.caption("SF₆-related rules for new 24 kV switchgear · Selected jurisdictions reviewed in November 2026")
    years = st.slider("Asset planning horizon (years)", 1, 50, 40,
                      help="The UK DESNZ study uses 40 years to annualize switchgear capital costs. "
                           "Use a shorter horizon for a customer with an earlier planned refresh.")
    reference = target.to_period("M").start_time
    cutoff = reference + pd.DateOffset(years=years)
    basis = "quarter-end month" if kind == "quarter" else "delivery month"
    st.caption(f"Screening from {reference:%B %Y} ({basis}) through {cutoff:%B %Y}")
    eu = market_status(reference, cutoff, pd.Timestamp("2026-01-01"), True)
    ca = market_status(reference, cutoff, pd.Timestamp("2025-01-01"), True)
    gb = market_status(reference, cutoff, pd.Timestamp("2028-01-01"), False)

    countries = json.loads(Path(__file__).with_name("assets").joinpath("world-countries-110m.geojson").read_text())
    for country in countries:
        country["properties"]["status"] = eu if country.get("id") in EU else "Not assessed"
    paths = []
    for feature in countries:
        if feature.get("id") == "010":
            continue
        geometry = feature["geometry"]
        polygons = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polygons = [polygons]
        status = feature["properties"]["status"]
        name = feature["properties"]["name"]
        paths.append(svg_region(polygons, name, status))
        if feature.get("id") == "826":
            # The mainland polygon extends east of Greenwich; Northern Ireland does not.
            mainland = [polygon for polygon in polygons if any(lon > 0 for lon, _ in polygon[0])]
            paths.append(svg_region(mainland, "Great Britain", gb, border=".16"))
    california = json.loads(Path(__file__).with_name("assets").joinpath("california.geojson").read_text())
    polygons = california["coordinates"]
    if california["type"] == "Polygon":
        polygons = [polygons]
    paths.append(svg_region(polygons, "California", ca, border=".16"))
    map_panel, lookup_panel = st.columns([2.1, 1], gap="medium")
    with map_panel:
        html('<body style="margin:0"><svg role="img" aria-label="Map of reviewed 24 kV switchgear markets" '
                'viewBox="0 0 360 155" style="display:block;width:100%;max-height:265px;overflow:hidden" '
                'stroke="white" stroke-width=".28" fill-rule="evenodd">' + "".join(paths) + "</svg></body>", height=265)
        st.markdown(" · ".join(f"<span style='color:{color}'>●</span> {label}" for label, color in COLORS.items()),
                    unsafe_allow_html=True)
        st.caption("Shading follows the reviewed jurisdiction. Grey indicates areas outside this review.")
    with lookup_panel.container(border=True):
        render_customer_lookup(countries)

    plans = [
        ("European Union", eu, "Jan 2026",
         "Prioritize in-scope tenders. Confirm commissioning date and any exemption.", EU_SOURCE),
        ("California", ca, "Jan 2025",
         "Screen covered aboveground acquisitions. Confirm configuration and local approvals.", CA_SOURCE),
        ("Great Britain", gb, "2028–29 · indicative",
         "Qualify a pilot around the buyer’s specification and refresh schedule. Recheck policy before quoting.", GB_SOURCE),
    ]
    for card, (name, status, timing, action, source) in zip(st.columns(3), plans):
        with card.container(border=True):
            st.markdown(f"**{name}**")
            st.markdown(f"<span style='color:{COLORS[status]}'>●</span> {status}", unsafe_allow_html=True)
            st.caption(timing)
            st.write(action)
            st.markdown(f"[Source]({source})")
    with st.expander("Scope and planning assumptions"):
        st.write("The screen tracks restrictions on new equipment. An installed unit does not automatically "
                 "need replacement at these dates. Check servicing, major upgrades, replacement projects "
                 "and exemptions separately.")
        st.write("Great Britain’s 2028–29 range is indicative. The watch starts at the earliest year in the "
                 "study and stays indicative even if the selected month passes that date.")
        st.markdown(f"The 40-year default is a capital-cost modelling life, not a mandatory replacement interval. "
                    f"[DESNZ study, pp. 36 and 56–57]({GB_SOURCE})")
        st.caption("Map boundaries: Natural Earth via World Atlas (1:110m); California via PublicaMundi.")
