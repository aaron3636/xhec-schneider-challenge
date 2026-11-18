"""
Step 1 - Combine all sources into ONE monthly table ("the panel").

Every source is turned into a monthly series indexed by the first day of the
month, then everything is joined on that index. Nothing is interpolated here:
a missing month stays NaN, and the model step decides what to do with it.

Sources used
------------
data/rm_prices_monthly_wide.csv      public metal prices & producer price indices
data/energy_prices_monthly_wide.csv  public energy prices (leading indicators)
Copia de Europe Steel INDEXES.xlsx   CRU steel prices in EUR/t (Schneider)
LME_Copper_Aluminium_...xlsx         LME 3-month forward vs cash + LME stocks
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent  # .../Data

# --------------------------------------------------------------------------
# What we forecast. One entry per material that matters for the two RMUs.
# --------------------------------------------------------------------------
TARGETS = {
    "copper_eur":     {"label": "Copper (LME, EUR/t)",                "unit": "EUR/t", "source": "data/ D01 = S01 / S06",            "bom": "RM6 busbars & contacts (12.5% of mass)"},
    "aluminium_eur":  {"label": "Aluminium (LME, EUR/t)",             "unit": "EUR/t", "source": "data/ D02 = S02 / S06",            "bom": "Both products (small share)"},
    "steel_cr_de":    {"label": "Carbon steel CR coil Germany (CRU)", "unit": "EUR/t", "source": "Steel INDEXES.xlsx, CRU Flat",     "bom": "RM AirSeT 52% of mass; likely ~45% of RM6"},
    "steel_hdg_de":   {"label": "Galvanised HDG coil Germany (CRU)",  "unit": "EUR/t", "source": "Steel INDEXES.xlsx, CRU Flat",     "bom": "RM6 (6.8% of mass)"},
    "stainless_304":  {"label": "Stainless 304 Germany (CRU, base+alloy)", "unit": "EUR/t", "source": "Steel INDEXES.xlsx, CRU Stainless", "bom": "RM AirSeT 16%, RM6 18% of mass"},
    "plastics_eu":    {"label": "EU plastics PPI (index 2021=100)",   "unit": "index", "source": "data/ S11 (Eurostat)",             "bom": "PBT / PET / engineering plastics"},
}

# Explanatory series (drivers). These are inputs only, never forecast.
DRIVERS = {
    "brent_eur":    "Brent crude, EUR/bbl (ED01)",
    "ttf_eur":      "EU gas TTF, EUR/MWh (ED02)",
    "power_de":     "German power, EUR/MWh (E09)",
    "eurusd":       "EUR/USD rate (S06)",
    "iron_ore":     "Iron ore, USD/t (S04)",
    "nickel":       "Nickel, USD/t (S03)",
    "zinc":         "Zinc, USD/t (S05)",
    "cu_curve":     "Copper LME 3M minus cash, % of cash",
    "al_curve":     "Aluminium LME 3M minus cash, % of cash",
    "cu_stocks":    "Copper LME stocks, t",
    "al_stocks":    "Aluminium LME stocks, t",
}


def _to_month_start(d) -> pd.Timestamp:
    """CRU stainless is dated on the 15th; align everything to the 1st."""
    return pd.Timestamp(d.year, d.month, 1)


def _num(x):
    """Excel cells contain numbers, '-' or None. Keep only numbers."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else np.nan


def load_public() -> pd.DataFrame:
    rm = pd.read_csv(DATA_DIR / "data/rm_prices_monthly_wide.csv", parse_dates=["month"], index_col="month")
    en = pd.read_csv(DATA_DIR / "data/energy_prices_monthly_wide.csv", parse_dates=["month"], index_col="month")
    out = pd.DataFrame(index=rm.index)
    out["copper_eur"] = rm["D01"]
    out["aluminium_eur"] = rm["D02"]
    out["plastics_eu"] = rm["S11"]
    out["eurusd"] = rm["S06"]
    out["iron_ore"] = rm["S04"]
    out["nickel"] = rm["S03"]
    out["zinc"] = rm["S05"]
    out["brent_eur"] = en["ED01"]
    out["ttf_eur"] = en["ED02"]
    out["power_de"] = en["E09"]
    return out


def load_cru_steel() -> pd.DataFrame:
    """
    CRU Flat: col 12 = CR coil Germany monthly AVERAGE, col 18 = HDG Germany AVERAGE.
    CRU Stainless: col 1 = 304 Germany BASE price, col 2 = 304 Germany ALLOY surcharge.
    The real purchase price of stainless = base + alloy surcharge.
    """
    wb = openpyxl.load_workbook(DATA_DIR / "Copia de Europe Steel INDEXES.xlsx", read_only=True, data_only=True)
    rows = []
    for r in wb["CRU Flat"].iter_rows(values_only=True):
        if isinstance(r[0], dt.datetime):
            rows.append({"month": _to_month_start(r[0]), "steel_cr_de": _num(r[12]), "steel_hdg_de": _num(r[18])})
    flat = pd.DataFrame(rows).set_index("month")

    rows = []
    for r in wb["CRU Stainless"].iter_rows(values_only=True):
        if isinstance(r[0], dt.datetime):
            rows.append({"month": _to_month_start(r[0]), "stainless_304": _num(r[1]) + _num(r[2])})
    stainless = pd.DataFrame(rows).set_index("month")
    return flat.join(stainless, how="outer")


def load_lme() -> pd.DataFrame:
    """
    Westmetall LME file. Only 'Completed month' rows (drop November month-to-date).
    The 3-month-minus-cash spread is the market's own short-term expectation:
    positive (contango) = market sees no shortage, negative (backwardation) = tight.
    """
    ws = openpyxl.load_workbook(DATA_DIR / "LME_Copper_Aluminium_EU_Monthly_2016_2026.xlsx",
                                read_only=True, data_only=True)["Monthly Prices"]
    rows = []
    for r in ws.iter_rows(values_only=True):
        if isinstance(r[0], dt.datetime) and r[1] == "Completed month":
            cu_cash, cu_3m, al_cash, al_3m = (_num(v) for v in r[2:6])
            rows.append({
                "month": _to_month_start(r[0]),
                "cu_curve": (cu_3m - cu_cash) / cu_cash * 100,
                "al_curve": (al_3m - al_cash) / al_cash * 100,
                "cu_stocks": _num(r[13]),
                "al_stocks": _num(r[14]),
            })
    return pd.DataFrame(rows).set_index("month")


def build_panel() -> pd.DataFrame:
    """One row per month (Nov 2016 onwards), one column per series."""
    panel = load_public().join(load_cru_steel(), how="left").join(load_lme(), how="left")
    panel = panel.loc["2016-11-01":]
    cols = list(TARGETS) + list(DRIVERS)
    return panel[cols].sort_index()


if __name__ == "__main__":
    p = build_panel()
    print(p.tail(4).T)
    print("\nLast available month per series:")
    print(p.apply(lambda s: s.last_valid_index().date()).to_string())
