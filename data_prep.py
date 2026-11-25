"""
Step 1 - Combine all sources into ONE monthly table ("the panel"), Jan 1999 onwards.

Sources
-------
external/external_monthly.csv       free public data, long history (run fetch_external.py first)
Copia de Europe Steel INDEXES.xlsx  CRU steel prices in EUR/t (Schneider)     -> steel targets
LME_Copper_Aluminium_...xlsx        LME 3-month vs cash spread, LME stocks    -> 2016+
Event flags                          COVID and 2022 energy/war shock (hand-coded)

Nothing is interpolated: missing months stay NaN; models deal with them.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("SCHNEIDER_DATA_DIR", HERE.parent)).resolve()

TARGETS = {
    "copper_eur":    {"label": "Copper (LME, EUR/t)",                "unit": "EUR/t", "source": "IMF via FRED / FX", "bom": "RM6 busbars & contacts (12.5% of mass)"},
    "aluminium_eur": {"label": "Aluminium (LME, EUR/t)",             "unit": "EUR/t", "source": "IMF via FRED / FX", "bom": "Both products (small share)"},
    "steel_cr_de":   {"label": "Carbon steel CR coil Germany (CRU)", "unit": "EUR/t", "source": "Steel INDEXES.xlsx, CRU Flat", "bom": "RM AirSeT 52% of mass; likely ~45% of RM6"},
    "steel_hdg_de":  {"label": "Galvanised HDG coil Germany (CRU)",  "unit": "EUR/t", "source": "Steel INDEXES.xlsx, CRU Flat", "bom": "RM6 (6.8% of mass)"},
    "stainless_304": {"label": "Stainless 304 Germany (CRU, base+alloy)", "unit": "EUR/t", "source": "Steel INDEXES.xlsx, CRU Stainless", "bom": "RM AirSeT 16%, RM6 18% of mass"},
    "plastics_eu":   {"label": "EU plastics PPI (index 2021=100)",   "unit": "index", "source": "Eurostat sts_inppd_m C2016", "bom": "PBT / PET / engineering plastics"},
}

# Inputs, grouped for the app. (name, label, source, publication-lag months applied)
DRIVERS = {
    # market prices: known at month end -> no lag
    "brent_eur":     ("Brent crude, EUR/bbl", "IMF via FRED", 0),
    "ttf_eur":       ("EU gas TTF, EUR/MWh", "IMF via FRED", 0),
    "coal":          ("Thermal coal Australia, USD/t", "IMF via FRED", 0),
    "eurusd":        ("EUR/USD rate", "FRED (EXUSEU)", 0),
    "iron_ore":      ("Iron ore, USD/t", "IMF via FRED", 0),
    "nickel":        ("Nickel, USD/t", "IMF via FRED", 0),
    "zinc":          ("Zinc, USD/t", "IMF via FRED", 0),
    "copper_usd":    ("Copper, USD/t", "IMF via FRED", 0),
    "vix":           ("VIX (US equity volatility)", "FRED (VIXCLS)", 0),
    "us10y":         ("US 10-year yield, %", "FRED (GS10)", 0),
    "cu_curve":      ("Copper LME 3M minus cash, %", "LME xlsx (2016+)", 0),
    "al_curve":      ("Aluminium LME 3M minus cash, %", "LME xlsx (2016+)", 0),
    "cu_stocks":     ("Copper LME stocks, t", "LME xlsx (2016+)", 0),
    "al_stocks":     ("Aluminium LME stocks, t", "LME xlsx (2016+)", 0),
    "cu_cot_net":    ("Copper speculators' net position, % of open interest", "CFTC COT", 0),
    # statistics & surveys: published with a lag -> shift by 1 month
    "energy_ppi_eu": ("EU energy producer prices (D35)", "Eurostat", 1),
    "us_indpro":     ("US industrial production", "FRED (INDPRO)", 1),
    "eu_ind_conf":   ("EU industry confidence", "Eurostat", 1),
    "china_cli":     ("China leading indicator (OECD CLI)", "OECD", 1),
    "gscpi":         ("Global supply chain pressure (NY Fed)", "NY Fed", 1),
    "gpr":           ("Geopolitical risk index", "Caldara & Iacoviello", 1),
    "epu":           ("Global economic policy uncertainty", "policyuncertainty.com", 1),
    # ---- v3: production inputs (in EUR) and producers' share prices
    "iron_ore_eur":  ("Iron ore, EUR/t", "IMF via FRED / FX", 0),
    "coal_eur":      ("Coal (Australia), EUR/t", "IMF via FRED / FX", 0),
    "nickel_eur":    ("Nickel, EUR/t", "IMF via FRED / FX", 0),
    "zinc_eur":      ("Zinc, EUR/t", "IMF via FRED / FX", 0),
    "scrap_eur":     ("Iron & steel scrap (US PPI, in EUR)", "BLS via FRED (WPU1012)", 1),
    "petchem_eur":   ("Petrochemicals (US PPI, in EUR)", "BLS via FRED (PCU325110325110)", 1),
    "steel_ppi_eu":  ("EU steel & ferro-alloys producer prices (chrome proxy)", "Eurostat C241", 1),
    "eu_orgchem":    ("EU organic basic chemicals (ethylene, paraxylene…)", "Eurostat C2014", 1),
    "eu_refined":    ("EU refined petroleum products (naphtha, pet coke…)", "Eurostat C19", 1),
    "eq_steel":      ("Steel producers' shares (Nasdaq US Iron & Steel)", "Nasdaq via FRED", 0),
    "eq_metals":     ("Metal miners' shares (Nasdaq US Industrial Metals & Mining)", "Nasdaq via FRED", 0),
    "eq_chem":       ("Chemical producers' shares (Nasdaq US Chemicals)", "Nasdaq via FRED", 0),
}

# ---- v3: what goes into each material. Weights = rough share of production cost
# (industry rules of thumb, NOT exact; a sensitivity check is a sensible next step).
# The cost index is the weighted average of the inputs' log prices -> its change is the
# weighted % change in production cost.
INPUTS = {
    "steel_cr_de": {
        "recipe": "Blast-furnace route (~55-60% of EU steel): ~1.5 t iron ore + ~0.8 t coking coal per t of steel. "
                  "Electric-arc route: ~1.1 t scrap + ~0.5 MWh power. Rolling and annealing add gas and power.",
        "weights": {"iron_ore_eur": 0.35, "coal_eur": 0.20, "scrap_eur": 0.20, "energy_ppi_eu": 0.15, "ttf_eur": 0.10},
        "producers": "eq_steel",
        "missing": "Coking coal (thermal coal used as proxy), CO2 allowance prices (EU ETS), import quotas",
    },
    "steel_hdg_de": {
        "recipe": "Cold-rolled coil + hot-dip zinc coating (~2-4% of mass, but a visible share of cost).",
        "weights": {"iron_ore_eur": 0.32, "coal_eur": 0.18, "scrap_eur": 0.18, "energy_ppi_eu": 0.14, "ttf_eur": 0.10,
                    "zinc_eur": 0.08},
        "producers": "eq_steel",
        "missing": "Coking coal, CO2 allowances, zinc premiums",
    },
    "stainless_304": {
        "recipe": "18% chromium + 8% nickel + iron (mostly scrap) melted in electric-arc furnaces. Nickel alone is "
                  "~40% of the price, which is why the 'alloy surcharge' tracks nickel.",
        "weights": {"nickel_eur": 0.45, "steel_ppi_eu": 0.15, "scrap_eur": 0.15, "energy_ppi_eu": 0.15, "ttf_eur": 0.10},
        "producers": "eq_steel",
        "missing": "Ferrochrome price (EU steel & ferro-alloy PPI used as proxy), molybdenum",
    },
    "aluminium_eur": {
        "recipe": "~1.9 t alumina + ~14 MWh electricity + ~0.45 t carbon anodes (petroleum coke) per t. "
                  "Electricity is ~35-40% of smelting cost; Chinese smelters run on coal power.",
        "weights": {"energy_ppi_eu": 0.35, "ttf_eur": 0.15, "coal_eur": 0.25, "eu_refined": 0.15, "brent_eur": 0.10},
        "producers": "eq_metals",
        "missing": "Alumina and bauxite prices (no free series)",
    },
    "copper_eur": {
        "recipe": "Mined ore (~0.5-1% Cu) -> concentrate -> smelting and refining. Costs: diesel and power at "
                  "mines, energy at smelters. The price is set by global supply/demand, not by cost.",
        "weights": {"brent_eur": 0.40, "energy_ppi_eu": 0.30, "coal_eur": 0.30},
        "producers": "eq_metals",
        "missing": "Treatment & refining charges (TC/RCs), concentrate prices",
    },
    "plastics_eu": {
        "recipe": "PET = PTA (from paraxylene) + MEG (from ethylene); PBT similar. Both come from naphtha "
                  "(crude oil) or gas. Feedstock is ~70-80% of polymer cost.",
        "weights": {"eu_orgchem": 0.45, "eu_refined": 0.15, "brent_eur": 0.20, "petchem_eur": 0.10, "ttf_eur": 0.10},
        "producers": "eq_chem",
        "missing": "Paraxylene, PTA, MEG contract prices (ICIS, licensed)",
    },
}

# Event periods (inclusive). Known at the time they happen, so usable as features.
EVENTS = {
    "covid_regime": ("2020-03-01", "2020-12-01"),
    "energy_war_regime": ("2022-02-01", "2022-12-01"),
}


# ---- v4: futures curves (Shanghai/Zhengzhou) and European producers' shares
# material -> futures products (first = main one). Codes: see fetch_futures.PRODUCTS
FUTURES_MAP = {
    "copper_eur": ["cu"], "aluminium_eur": ["al"], "steel_cr_de": ["hc", "rb"], "steel_hdg_de": ["hc", "zn"],
    "stainless_304": ["ss", "ni"], "plastics_eu": ["ta"],
}
FUTURES_LABELS = {"cu": "Copper (SHFE)", "al": "Aluminium (SHFE)", "zn": "Zinc (SHFE)", "ni": "Nickel (SHFE)",
                  "hc": "Hot-rolled coil (SHFE)", "rb": "Rebar (SHFE)", "ss": "Stainless steel (SHFE)",
                  "ao": "Alumina (SHFE)", "ta": "PTA, PET feedstock (CZCE)"}
# material -> group index of producers' shares (fetch_equities.COMPANIES)
PRODUCERS_EU = {"copper_eur": "eqx_copper", "aluminium_eur": "eqx_alu", "steel_cr_de": "eqx_steel",
                "steel_hdg_de": "eqx_steel", "stainless_304": "eqx_stainless", "plastics_eu": "eqx_chem"}


def load_optional(name: str) -> pd.DataFrame:
    f = HERE / "external" / name
    return pd.read_csv(f, parse_dates=["month"], index_col="month") if f.exists() else pd.DataFrame()


def _to_month_start(d) -> pd.Timestamp:
    return pd.Timestamp(d.year, d.month, 1)


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else np.nan


def load_external() -> pd.DataFrame:
    path = HERE / "external" / "external_monthly.csv"
    if not path.exists():
        raise FileNotFoundError("Run `python fetch_external.py` first.")
    return pd.read_csv(path, parse_dates=["month"], index_col="month")


def load_cru_steel() -> pd.DataFrame:
    """CRU Flat: col 12 = CR coil Germany avg, col 18 = HDG Germany avg.
    CRU Stainless: 304 Germany = base (col 1) + alloy surcharge (col 2)."""
    wb = openpyxl.load_workbook(DATA_DIR / "Copia de Europe Steel INDEXES.xlsx", read_only=True, data_only=True)
    flat = pd.DataFrame([{"month": _to_month_start(r[0]), "steel_cr_de": _num(r[12]), "steel_hdg_de": _num(r[18])}
                         for r in wb["CRU Flat"].iter_rows(values_only=True) if isinstance(r[0], dt.datetime)])
    st = pd.DataFrame([{"month": _to_month_start(r[0]), "stainless_304": _num(r[1]) + _num(r[2])}
                       for r in wb["CRU Stainless"].iter_rows(values_only=True) if isinstance(r[0], dt.datetime)])
    return flat.set_index("month").join(st.set_index("month"), how="outer")


def load_lme() -> pd.DataFrame:
    ws = openpyxl.load_workbook(DATA_DIR / "LME_Copper_Aluminium_EU_Monthly_2016_2026.xlsx",
                                read_only=True, data_only=True)["Monthly Prices"]
    rows = []
    for r in ws.iter_rows(values_only=True):
        if isinstance(r[0], dt.datetime) and r[1] == "Completed month":
            cu_cash, cu_3m, al_cash, al_3m = (_num(v) for v in r[2:6])
            rows.append({"month": _to_month_start(r[0]),
                         "cu_curve": (cu_3m - cu_cash) / cu_cash * 100,
                         "al_curve": (al_3m - al_cash) / al_cash * 100,
                         "cu_stocks": _num(r[13]), "al_stocks": _num(r[14])})
    return pd.DataFrame(rows).set_index("month")


def build_panel() -> pd.DataFrame:
    ext = load_external()
    panel = ext.join(load_cru_steel(), how="left").join(load_lme(), how="left")
    panel = panel.loc["1999-01-01":"2026-10-01"]  # drop partial Nov-2026 rows
    for name, (a, b) in EVENTS.items():
        panel[name] = ((panel.index >= a) & (panel.index <= b)).astype(float)
    cols = list(TARGETS) + list(DRIVERS) + list(EVENTS)
    # v4 (optional files): futures curves f_*, producers' share indices eqx_* and single companies eq_*
    extra = load_optional("futures_monthly.csv").join(load_optional("equities_monthly.csv"), how="outer")
    if not extra.empty:
        extra = extra.reindex(panel.index)
        panel = panel.join(extra[[c for c in extra.columns if c not in panel.columns]])
        cols += [c for c in extra.columns if c not in cols]
    return panel[cols].sort_index()


if __name__ == "__main__":
    p = build_panel()
    print(p.apply(lambda s: f"{s.first_valid_index():%Y-%m} -> {s.last_valid_index():%Y-%m}  ({s.notna().sum()} months)").to_string())
