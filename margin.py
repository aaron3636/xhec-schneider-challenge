"""
Part 2 - Dual-product unit cost, price, and realised margin model for Schneider Electric RMUs.

Products (from RM_Prices_XHEC_Challenge_v1.xlsx, sheet "BOM_Materials"):
  1. RM6_NE_IQI_433520      — France (ETO_FR0900, SFCME), SF6-insulated, 310.0 kg total mass
  2. RMAirSeT IIQ 24kV IEC  — Hungary (ETO_HU1100, Duna Smart Power Systems), SF6-free (Pure Air), 547.3 kg total mass

    python margin.py            # needs outputs/panel.parquet and outputs/backtest.parquet
    python margin.py --refresh  # also re-download the French & Hungarian inflation/labour series

1. Unit cost decomposition for product p in {RM6, AirSeT}:
     Cost_t^(p) = (1 + tau_oh) * [ MatCost_t^(p) + PackCost_t^(p) + ProcCost_t^(p) + LabCost_t^(p) ]
   where tau_oh = 22.5 % overhead rate (from the reference cost workbook):
   - MatCost_t^(p): sum over BOM(p) of mass_{p,m} * scrap (1.08) * rate_{m,base} * (I_{m,t} / I_{m,base})
     using exact v1.xlsx masses for Carbon Steel (CR coil), Stainless Steel 304L, Galvanised Steel (HDG),
     Copper, Brass (0.65 * Copper + 0.35 * Zinc), Aluminium, Epoxy Resin, Engineering Plastics (PBT/ETP),
     Standard Plastics (PET/PP/PE/PVC), and Other/Remainder (plant-country HICP).
   - PackCost_t^(p): true product mass (310.0 kg RM6 vs 547.3 kg AirSeT) * 1.50 EUR/kg, indexed to local HICP
     (fixing the 715.2 kg fastener bug in the legacy teardown workbook where packaging alone was 1,072.81 EUR).
   - ProcCost_t^(p): plant process & electricity cost, blending plant-country HICP (70 %) and local wholesale
     electricity (30 %: E10 France for RM6, E11 Hungary for AirSeT) from energy_prices_monthly_wide.csv.
   - LabCost_t^(p): plant manufacturing labour cost, indexed to Eurostat quarterly manufacturing labour cost
     index (lc_lci_r2_q) for France (FR, 35 EUR/h base) and Hungary (HU, 14 EUR/h base).

2. Selling price regimes:
   - Status-Quo Benchmark (Price_{SQ,t}^(p)):
     * RM6 NE-IQI: Schneider Electric annual P50 (ML) series from the price benchmark workbook.
     * RM AirSeT IIQ:
       - Approach 1 ("cost_parity", default): RM6 P50 scaled by base-month unit cost ratio
         kappa = Cost_base^(AirSeT) / Cost_base^(RM6) (equal baseline gross margin % in steady state).
       - Approach 2 ("green_convergence"): Pre-2026 green premium (P90 tier, ~+13 % above RM6 P50)
         converging in 2026 to the 12,233 EUR SF6-ban marker price.
   - Dynamic ML Cost-Projection Pricing (Price_{ML,t,h}^(p)):
     * Projected cost at t+h as seen at sale month t using out-of-sample ML forecasts, divided by (1 - m_goal).
     * Also provides a Copper P90 Risk-Buffer projection (using the model's P90 forecast on LME copper).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from fetch_external import RAW, download

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("SCHNEIDER_OUTPUT_DIR", HERE / "outputs")).resolve()
DATA_DIR = Path(os.environ.get("SCHNEIDER_DATA_DIR", HERE.parent)).resolve()
BOM_V1_XLSX = DATA_DIR / "RM_Prices_XHEC_Challenge_v1.xlsx"
COST_XLSX = DATA_DIR / ("benchmark-modules-fonctionnels-rm6-ne-iqi-3-fonctions-400a-appareillage-"
                        "isolement-et-coupure-dans-le-gaz-sf6.xlsx")
PRICE_XLSX = DATA_DIR / "RMU_IQI_EU_Price_Benchmark_2017-2026_Synthetic (1).xlsx"
EPOXY_XLSX = DATA_DIR / "Epoxy for student.xlsx"
ENERGY_CSV = DATA_DIR / "data" / "energy_prices_monthly_wide.csv"

LEGACY_PRODUCT = "Schneider RM63NIQIC4A1W01"
LEGACY_BOM_SHEET = "BOM Schneider RM63NIQIC4A1W01"

PRODUCTS = {
    "RM6_NE_IQI_433520": {
        "short": "RM6 NE-IQI",
        "label": "RM6 NE-IQI (France · ETO_FR0900 · SF6 · 310 kg)",
        "plant_code": "ETO_FR0900",
        "plant_name": "SFCME (France)",
        "country": "FR",
        "insulation": "SF6 gas-insulated",
        "hicp": "hicp_fr",
        "lci": "lci_fr",
        "elec": "elec_fr",
        "hourly_labour_eur": 35.0,
        "total_mass_kg": 310.0,
    },
    "RMAirSeT IIQ 24kV IEC": {
        "short": "RM AirSeT IIQ",
        "label": "RM AirSeT IIQ 24kV (Hungary · ETO_HU1100 · SF6-free · 547 kg)",
        "plant_code": "ETO_HU1100",
        "plant_name": "Duna Smart Power Systems (Hungary)",
        "country": "HU",
        "insulation": "SF6-free (Pure Air + vacuum)",
        "hicp": "hicp_hu",
        "lci": "lci_hu",
        "elec": "elec_hu",
        "hourly_labour_eur": 14.0,
        "total_mass_kg": 547.2929936305733,
    },
}
DEFAULT_PRODUCT = "RM6_NE_IQI_433520"
PRODUCT = DEFAULT_PRODUCT

AIRSET_PRICE_APPROACHES = {
    "cost_parity": "Approach 1 · Cost-scaled base margin parity (κ × RM6 P50)",
    "green_convergence": "Approach 2 · Pre-2026 Green Premium (P90, ~+13%) → 2026 SF6 marker (€12,233)",
}

BRAND = "Schneider Electric"
PRICE_COL = "P50 (ML)"
BASE_MONTH: str | None = None
PRICE_YEAR = "signing"
CONTRACT_START = "2017-01-01"
HORIZONS = (3, 6, 9)
GOAL_MARGIN = 0.82
GOAL_MARGIN_GREEN = 0.77
ML_MODEL = "Ensemble + futures"
FLAT_RATE = 0.05
PROC_ELEC_WEIGHT = 0.30  # share of plant process cost moving with local wholesale electricity (E10 FR / E11 HU)
SCRAP_RATE = 1.08

GROWTH = {
    "inflation": "Actual plant-country inflation, labour index & electricity (FR / HU)",
    "flat5": f"Flat +{FLAT_RATE:.0%} per year",
}

_ESTAT = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
INFLATION = {
    "hicp_fr": (_ESTAT + "PRC_HICP_MINR/M.I15.TOTAL.FR?format=SDMX-CSV&startPeriod=2005-01", "estat_hicp_fr.csv"),
    "lci_fr": (_ESTAT + "lc_lci_r2_q/Q.CA.I20.C.D1_D4_MD5.FR?format=SDMX-CSV&startPeriod=2005-Q1",
               "estat_lci_manuf_fr.csv"),
    "hicp_hu": (_ESTAT + "PRC_HICP_MINR/M.I15.TOTAL.HU?format=SDMX-CSV&startPeriod=2005-01", "estat_hicp_hu.csv"),
    "lci_hu": (_ESTAT + "lc_lci_r2_q/Q.CA.I20.C.D1_D4_MD5.HU?format=SDMX-CSV&startPeriod=2005-Q1",
               "estat_lci_manuf_hu.csv"),
}
FFILL_MONTHS = 6

SERIES = {
    "steel_cr_de": "Carbon steel, CR coil (CRU)",
    "stainless_304": "Stainless 304L (CRU base + alloy)",
    "steel_hdg_de": "Galvanised steel, HDG (CRU)",
    "copper_eur": "Copper (LME, EUR)",
    "brass_eur": "Brass (65% Copper LME + 35% Zinc LME, EUR)",
    "aluminium_eur": "Aluminium (LME, EUR)",
    "plastics_eu": "EU plastics (PPI)",
    "epoxy": "Epoxy resin EU",
    "hicp_fr": "French HICP inflation (no market price)",
    "hicp_hu": "Hungarian HICP inflation (no market price)",
}
# All 6 forecasted raw-material targets in panel.parquet / backtest.parquet
MARKET_SERIES = ["stainless_304", "steel_cr_de", "steel_hdg_de", "copper_eur", "aluminium_eur", "plastics_eu"]

# Fabricated base-month material rates (EUR/kg) from the cost workbook + CRU / Epoxy base-month market rates
BASE_RATES_EUR_KG = {
    "Carbon steel": (1.20, "steel", "steel_cr_de"),
    "Stainless steel": (2.728, "stainless_steel", "stainless_304"),  # CRU 304 Germany 2,728 EUR/t in 2026-08
    "Galvanised steel": (1.20, "steel_hdg", "steel_hdg_de"),
    "Copper": (9.50, "copper", "copper_eur"),
    "Brass": (7.00, "brass", "brass_eur"),
    "Aluminium": (2.80, "aluminium", "aluminium_eur"),               # workbook 2.80 EUR/kg (~2,803 EUR/t LME)
    "Epoxy": (5.07, "epoxy", "epoxy"),                               # Epoxy for student.xlsx 5,069.62 EUR/t in 2026-08
    "Engineering plastic": (5.50, "engineeringPlastic", "plastics_eu"),
    "Plastic": (3.20, "plastic", "plastics_eu"),
    "Other": (4.00, "default", "local_hicp"),
    "To confirm": (4.00, "default", "local_hicp"),
}


# ----------------------------------------------------------------------------------------- workbooks
def read_legacy_workbook() -> dict:
    """Reads the reference process, labour, packaging, and overhead parameters from the RM6 teardown workbook,
    plus the legacy 715.2 kg totals so we can quantify the fastener distortion removal."""
    wb = openpyxl.load_workbook(COST_XLSX, data_only=True)
    rows = list(wb["Sources & how calculated"].iter_rows(values_only=True))
    start = next(i for i, r in enumerate(rows) if r[0] == LEGACY_PRODUCT)
    sections = {"material", "process", "labour", "overhead"}
    p, section = {}, None
    for r in rows[start + 1:]:
        a, b, c, d = (list(r) + [None] * 4)[:4]
        if a is not None:
            if a in sections:
                section = a
                p[f"{a}_sheet"] = float(d) if isinstance(d, (int, float)) else None
                if a == "overhead":
                    p["overhead_rate"] = float(re.search(r"=\s*([\d.]+)\s*%", str(b)).group(1)) / 100
                continue
            if re.fullmatch(r"D\d+", str(a)):
                continue
            break
        if section == "material" and b and c and str(b).split(" · ")[0].strip() == "Packaging":
            p["packaging_rate"] = float(re.search(r"€([\d.]+)/kg", str(c)).group(1))

    ws = wb["Benchmark"]
    col = next(c for c in range(2, ws.max_column + 1) if LEGACY_PRODUCT.split()[-1] in str(ws.cell(5, c).value))
    sheet = {str(ws.cell(r, 1).value): float(ws.cell(r, col).value) for r in range(7, 12)}
    p.update(
        ref_process=sheet["process"],
        ref_labour=sheet["labour"],
        legacy_bench_material=sheet["material"],
        legacy_bench_overhead=sheet["overhead"],
        legacy_bench_total=sheet["total"],
        legacy_bom_mass_kg=715.205,
        legacy_fastener_mass_kg=500.0,
        legacy_packaging_eur=715.205 * p["packaging_rate"],
    )
    return p


def read_v1_bom(levels: pd.DataFrame | None = None, base: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Reads the dual-product BOM from RM_Prices_XHEC_Challenge_v1.xlsx (sheet 'BOM_Materials')
    and builds the per-product line items and fixed cost parameters."""
    ref = read_legacy_workbook()
    wb = openpyxl.load_workbook(BOM_V1_XLSX, data_only=True)
    ws = wb["BOM_Materials"]

    # Update exact base-month market rates for stainless_304 and epoxy if levels & base are passed
    ss_rate = float(levels.loc[base, "stainless_304"]) / 1000.0 if (levels is not None and base is not None) else 2.728
    ep_rate = float(levels.loc[base, "epoxy"]) / 1000.0 if (levels is not None and base is not None) else 5.0696

    raw_rows = []
    implied_masses = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        prod = r[0]
        if prod in PRODUCTS and isinstance(r[6], (int, float)):
            raw_rows.append({
                "product": str(prod).strip(),
                "plant_code": str(r[1]).strip(),
                "plant_name": str(r[2]).strip(),
                "part": str(r[3]).strip(),
                "material": str(r[4]).strip(),
                "share_pct": float(r[5]) if isinstance(r[5], (int, float)) else np.nan,
                "mass_kg_total": float(r[6]),
                "eu_series_ids": str(r[7] or ""),
                "ww_series_ids": str(r[8] or ""),
                "comment": str(r[9] or ""),
            })
        elif isinstance(prod, str) and isinstance(r[6], (int, float)):
            if "Implied total mass – RMAirSeT" in prod:
                implied_masses["RMAirSeT IIQ 24kV IEC"] = float(r[6])
            elif "Source total mass – SFCME / RM6" in prod:
                implied_masses["RM6_NE_IQI_433520"] = float(r[6])

    bom = pd.DataFrame(raw_rows)
    rates_list, classes_list, series_list = [], [], []
    for row in bom.itertuples():
        pmeta = PRODUCTS[row.product]
        if "epoxy" in row.part.lower():
            rate, rclass, ser = ep_rate, "epoxy", "epoxy"
        elif row.material == "Stainless steel":
            rate, rclass, ser = ss_rate, "stainless_steel", "stainless_304"
        else:
            rate, rclass, ser = BASE_RATES_EUR_KG[row.material]
        if ser == "local_hicp":
            ser = pmeta["hicp"]
        rates_list.append(rate)
        classes_list.append(rclass)
        series_list.append(ser)

    bom["mass_g"] = bom["mass_kg_total"] * 1000.0
    bom["qty"] = 1.0
    bom["rate_eur_kg"] = rates_list
    bom["rate_class"] = classes_list
    bom["scrap"] = SCRAP_RATE
    bom["base_eur"] = bom["mass_kg_total"] * bom["rate_eur_kg"] * bom["scrap"]
    bom["series"] = series_list

    params: dict[str, dict] = {}
    rm6_mass = implied_masses.get("RM6_NE_IQI_433520", PRODUCTS["RM6_NE_IQI_433520"]["total_mass_kg"])
    for prod, pmeta in PRODUCTS.items():
        sub = bom[bom["product"] == prod]
        tot_mass = implied_masses.get(prod, pmeta["total_mass_kg"])
        mass_ratio = tot_mass / rm6_mass
        wage_ratio = pmeta["hourly_labour_eur"] / PRODUCTS["RM6_NE_IQI_433520"]["hourly_labour_eur"]

        packaging_rate = ref["packaging_rate"]
        overhead_rate = ref["overhead_rate"]
        process_eur = ref["ref_process"] * mass_ratio
        labour_eur = ref["ref_labour"] * mass_ratio * wage_ratio
        packaging_eur = tot_mass * packaging_rate
        mat_only_eur = float(sub.base_eur.sum())
        material_eur = mat_only_eur + packaging_eur
        overhead_eur = overhead_rate * (material_eur + process_eur + labour_eur)
        total_eur = material_eur + process_eur + labour_eur + overhead_eur

        # Variable raw-material share (excluding 'Other'/'To confirm' HICP lines)
        var_sub = sub[~sub.series.isin(["hicp_fr", "hicp_hu"])]
        var_mat_eur = float(var_sub.base_eur.sum())
        ss_plast_eur = float(var_sub[var_sub.series.isin(["stainless_304", "plastics_eu", "epoxy"])].base_eur.sum())
        cu_brass_eur = float(var_sub[var_sub.series.isin(["copper_eur", "brass_eur"])].base_eur.sum())
        cr_steel_eur = float(var_sub[var_sub.series == "steel_cr_de"].base_eur.sum())

        params[prod] = {
            "product": prod,
            "short": pmeta["short"],
            "label": pmeta["label"],
            "plant_code": pmeta["plant_code"],
            "plant_name": pmeta["plant_name"],
            "country": pmeta["country"],
            "insulation": pmeta["insulation"],
            "hicp_col": pmeta["hicp"],
            "lci_col": pmeta["lci"],
            "elec_col": pmeta["elec"],
            "hourly_labour_eur": pmeta["hourly_labour_eur"],
            "bom_mass_kg": tot_mass,
            "labelled_mass_kg": float(sub.mass_kg_total.sum()),
            "packaging_rate": packaging_rate,
            "overhead_rate": overhead_rate,
            "raw_material_only": mat_only_eur,
            "variable_material_eur": var_mat_eur,
            "ss_plastics_epoxy_share_pct": (ss_plast_eur / var_mat_eur * 100.0) if var_mat_eur else 0.0,
            "copper_brass_eur": cu_brass_eur,
            "carbon_steel_eur": cr_steel_eur,
            "packaging": packaging_eur,
            "material": material_eur,
            "process": process_eur,
            "labour": labour_eur,
            "overhead": overhead_eur,
            "total": total_eur,
            "bench_material": ref["legacy_bench_material"],
            "bench_overhead": ref["legacy_bench_overhead"],
            "bench_total": ref["legacy_bench_total"],
            "legacy_bom_mass_kg": ref["legacy_bom_mass_kg"],
            "legacy_packaging_eur": ref["legacy_packaging_eur"],
        }
    return bom, params


def read_list_prices(params: dict[str, dict] | None = None, col: str = PRICE_COL) -> pd.DataFrame:
    """Yearly list prices (EUR ex-VAT) for RM6 and AirSeT under both status-quo benchmark approaches.
    Returns DataFrame indexed by Year with columns:
      - RM6_P50, RM6_P10, RM6_P90
      - AirSeT_cost_parity (Approach 1: kappa * RM6 P50, where kappa = Cost_base^AirSeT / Cost_base^RM6)
      - AirSeT_green_convergence (Approach 2: P90 green premium in 2017-2025 -> 2026 SF6 marker 12,233 EUR)
    """
    x = pd.read_excel(PRICE_XLSX, sheet_name="ML_Trend", header=3)
    x = x[x["Brand"] == BRAND].copy()
    x["Year"] = x["Year"].astype(int)
    x = x.set_index("Year")
    p50 = x[col].astype(float)
    p10 = x["P10 (ML)"].astype(float)
    p90 = x["P90 (ML)"].astype(float)

    if params is not None:
        kappa = params["RMAirSeT IIQ 24kV IEC"]["total"] / params["RM6_NE_IQI_433520"]["total"]
    else:
        kappa = 1.38  # fallback if called without params

    airset_parity = p50 * kappa
    # Approach 2: Pre-2026 Green Premium (P90 tier, ~+13% above RM6 P50) converging to 2026 SF6 marker (P50 = 12,233)
    airset_green = p90.copy()
    if 2026 in airset_green.index:
        airset_green.loc[2026] = p50.loc[2026]

    return pd.DataFrame({
        "list_price": p50,  # legacy backward-compatible column (RM6 P50)
        "RM6_NE_IQI_433520": p50,
        "RM6_P10": p10,
        "RM6_P90": p90,
        "RMAirSeT IIQ 24kV IEC": airset_parity,
        "AirSeT_cost_parity": airset_parity,
        "AirSeT_green_convergence": airset_green,
        "kappa_cost_ratio": kappa,
    })


def read_list_price(col: str = PRICE_COL) -> pd.Series:
    """Backward-compatible helper returning RM6 yearly list price Series."""
    return read_list_prices(col=col)["list_price"]


# ----------------------------------------------------------------------------------------- prices
def _to_month(s) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(s)).to_period("M").to_timestamp()


def load_inflation() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    cols = {}
    for name, (url, file) in INFLATION.items():
        df = pd.read_csv(download(url, file))
        if "Q" in str(df.TIME_PERIOD.iloc[0]):
            vals = {}
            for q, v in zip(pd.PeriodIndex(df.TIME_PERIOD, freq="Q"), df.OBS_VALUE):
                for k in range(3):
                    vals[(q.asfreq("M", "start") + k).to_timestamp()] = v
            cols[name] = pd.Series(vals)
        else:
            cols[name] = pd.Series(df.OBS_VALUE.to_numpy(), index=_to_month(df.TIME_PERIOD))
    return pd.DataFrame(cols).sort_index()


def load_epoxy() -> pd.Series:
    x = pd.read_excel(EPOXY_XLSX, header=None, skiprows=1, usecols=[0, 6], names=["month", "epoxy"]).dropna()
    return pd.Series(x.epoxy.astype(float).to_numpy(), index=_to_month(x.month), name="epoxy")


def load_plant_electricity(panel: pd.DataFrame) -> pd.DataFrame:
    """Loads E10 (France wholesale electricity, EUR/MWh) and E11 (Hungary wholesale electricity, EUR/MWh)
    from data/energy_prices_monthly_wide.csv, chaining pre-2016-11 months to EU energy PPI (energy_ppi_eu)."""
    if not ENERGY_CSV.exists():
        return pd.DataFrame({"elec_fr": panel["energy_ppi_eu"], "elec_hu": panel["energy_ppi_eu"]}, index=panel.index)
    e = pd.read_csv(ENERGY_CSV, parse_dates=["month"], index_col="month")[["E10", "E11"]].rename(
        columns={"E10": "elec_fr", "E11": "elec_hu"}
    )
    out = panel[["energy_ppi_eu"]].join(e, how="left")
    for col in ("elec_fr", "elec_hu"):
        first = out[col].first_valid_index()
        if first is not None and "energy_ppi_eu" in out:
            out.loc[:first, col] = (
                out.loc[:first, "energy_ppi_eu"] * out.at[first, col] / out.at[first, "energy_ppi_eu"]
            )
        out[col] = out[col].ffill(limit=FFILL_MONTHS)
    return out[["elec_fr", "elec_hu"]]


def load_series(panel: pd.DataFrame) -> pd.DataFrame:
    """Monthly price levels of every series a cost line can follow (+ zinc, plant inflation/labour, plant power)."""
    keep = MARKET_SERIES + (["zinc_eur"] if "zinc_eur" in panel else [])
    s = panel[keep].copy()
    s = s.join(load_epoxy(), how="left").join(load_inflation(), how="left").join(load_plant_electricity(panel), how="left")
    # Epoxy starts in 2018: earlier months chained to EU plastics PPI (S11 / plastics_eu)
    first = s.epoxy.first_valid_index()
    s.loc[:first, "epoxy"] = s.loc[:first, "plastics_eu"] * s.at[first, "epoxy"] / s.at[first, "plastics_eu"]
    infl_cols = [c for c in ("hicp_fr", "lci_fr", "hicp_hu", "lci_hu", "elec_fr", "elec_hu") if c in s]
    s[infl_cols] = s[infl_cols].ffill(limit=FFILL_MONTHS)
    return s


def base_month(levels: pd.DataFrame) -> pd.Timestamp:
    if BASE_MONTH:
        return pd.Timestamp(BASE_MONTH)
    return levels.dropna().index.max()


def relative(levels: pd.DataFrame, base: pd.Timestamp) -> pd.DataFrame:
    """Each series / its base-month value, plus composite brass (65% Cu + 35% Zn) and the flat5 growth path."""
    rel = levels / levels.loc[base]
    if "zinc_eur" in rel:
        rel["brass_eur"] = 0.65 * rel["copper_eur"] + 0.35 * rel["zinc_eur"]
    else:
        rel["brass_eur"] = rel["copper_eur"]
    years = (rel.index.year - base.year) + (rel.index.month - base.month) / 12
    rel["flat5"] = (1 + FLAT_RATE) ** years
    return rel


# ----------------------------------------------------------------------------------------- cost
def unit_cost(rel: pd.DataFrame, lines: pd.DataFrame, p: dict, growth: str) -> pd.DataFrame:
    """Monthly unit cost decomposition (EUR) for a single product `p`."""
    hicp_col = p.get("hicp_col", "hicp_fr")
    lci_col = p.get("lci_col", "lci_fr")
    elec_col = p.get("elec_col", "elec_fr")

    infl = rel[hicp_col] if growth == "inflation" else rel["flat5"]
    lab = rel[lci_col] if growth == "inflation" else rel["flat5"]
    if growth == "inflation" and elec_col in rel:
        proc_idx = (1.0 - PROC_ELEC_WEIGHT) * infl + PROC_ELEC_WEIGHT * rel[elec_col]
    else:
        proc_idx = infl

    sub = lines[lines["product"] == p["product"]] if "product" in lines.columns else lines
    out = pd.DataFrame(index=rel.index)
    for ser, base_eur in sub.groupby("series").base_eur.sum().items():
        if ser in ("hicp_fr", "hicp_hu"):
            out["mat_hicp"] = out.get("mat_hicp", 0.0) + base_eur * infl
        else:
            out[f"mat_{ser}"] = base_eur * rel[ser]
    out["packaging"] = p["packaging"] * infl
    out["material"] = out.sum(axis=1, min_count=len(out.columns))
    out["process"] = p["process"] * proc_idx
    out["labour"] = p["labour"] * lab
    out["overhead"] = p["overhead_rate"] * (out.material + out.process + out.labour)
    out["total"] = out[["material", "process", "labour", "overhead"]].sum(axis=1, min_count=4)
    return out


# ----------------------------------------------------------------------------------------- margin
def realised_margin(cost: pd.Series, price_df: pd.DataFrame | pd.Series, growth: str,
                    product: str = DEFAULT_PRODUCT) -> pd.DataFrame:
    """One row per sale month t and horizon h: status-quo price of the sale (or delivery) year vs unit cost in t+h."""
    if isinstance(price_df, pd.Series):
        p_main = price_df
        p_green = price_df
    else:
        p_main = price_df[product]
        p_green = price_df["AirSeT_green_convergence"] if product == "RMAirSeT IIQ 24kV IEC" else price_df[product]

    sold = cost.loc[CONTRACT_START:].index
    rows = []
    for h in HORIZONS:
        delivery = pd.DatetimeIndex([t + pd.DateOffset(months=h) for t in sold])
        year = sold.year if PRICE_YEAR == "signing" else delivery.year
        rows.append(pd.DataFrame({
            "product": product,
            "sold": sold,
            "horizon": h,
            "delivery": delivery,
            "price": p_main.reindex(year).to_numpy(),
            "price_cost_parity": p_main.reindex(year).to_numpy(),
            "price_green_convergence": p_green.reindex(year).to_numpy(),
            "cost_at_sale": cost.reindex(sold).to_numpy(),
            "cost": cost.reindex(delivery).to_numpy(),
        }))
    r = pd.concat(rows, ignore_index=True).dropna(subset=["price", "cost"]).reset_index(drop=True)
    r["margin"] = r.price - r.cost
    r["margin_pct"] = r.margin / r.price * 100
    r["cost_change"] = r.cost - r.cost_at_sale
    r["growth"] = growth
    return r


def with_airset_price(res: pd.DataFrame, approach: str = "cost_parity") -> pd.DataFrame:
    """Returns a copy of `res` with AirSeT's status-quo price set to the chosen benchmark approach."""
    r = res.copy()
    col = "price_green_convergence" if approach == "green_convergence" else "price_cost_parity"
    if col in r:
        r["price"] = r[col]
        r["margin"] = r.price - r.cost
        r["margin_pct"] = r.margin / r.price * 100
    return r


def yearly(res: pd.DataFrame) -> pd.DataFrame:
    """Per product, growth scenario, horizon and sale year (+ 'All'): average and worst realised margin."""
    grp_cols = (["product"] if "product" in res else []) + ["growth", "horizon", "year"]
    agg = {
        "n": ("margin", "size"),
        "price": ("price", "mean"),
        "cost": ("cost", "mean"),
        "margin": ("margin", "mean"),
        "margin_pct": ("margin_pct", "mean"),
        "min_margin_pct": ("margin_pct", "min"),
        "cost_change": ("cost_change", "mean"),
    }
    by_year = res.assign(year=res.sold.dt.year.astype(str)).groupby(grp_cols).agg(**agg)
    total = res.assign(year="All").groupby(grp_cols).agg(**agg)
    return pd.concat([by_year, total]).sort_index().reset_index()


# ----------------------------------------------------------------------------------------- ML pricing
def projected_rel(bt: pd.DataFrame, rel: pd.DataFrame, levels: pd.DataFrame, base: pd.Timestamp,
                  model: str, kind: str = "month", val_col: str = "pred_price",
                  copper_p90: bool = False) -> pd.DataFrame:
    """Series values expected in t+h as seen at the sale month t (relative to the base month).
    Rows = (sold, horizon). Only information available at t is used."""
    sub_bt = bt[(bt.kind == kind) & (bt.model == model)]
    if sub_bt.empty:
        return pd.DataFrame()
    fc = (sub_bt.pivot_table(index=["origin", "horizon"], columns="target", values=val_col)
          .reindex(columns=MARKET_SERIES).dropna())
    if fc.empty:
        return pd.DataFrame()
    if copper_p90 and "hi_price" in sub_bt.columns:
        cu_piv = sub_bt[sub_bt.target == "copper_eur"].pivot_table(index=["origin", "horizon"], values="hi_price")
        if "hi_price" in cu_piv.columns:
            cu_hi = cu_piv.reindex(fc.index)["hi_price"]
            fc["copper_eur"] = cu_hi.fillna(fc["copper_eur"])

    fc = fc[fc.index.get_level_values("origin") >= CONTRACT_START]
    fc.index = fc.index.set_names(["sold", "horizon"])
    t = fc.index.get_level_values("sold")
    h = fc.index.get_level_values("horizon").to_numpy()
    out = pd.DataFrame(fc.to_numpy() / levels.loc[base, MARKET_SERIES].to_numpy(), index=fc.index,
                       columns=MARKET_SERIES)
    # Composite brass: 65% projected copper + 35% current LME zinc (naive no-change forecast at sale month t)
    zn_t = rel["zinc_eur"].reindex(t).to_numpy() if "zinc_eur" in rel else out["copper_eur"].to_numpy()
    out["brass_eur"] = 0.65 * out["copper_eur"].to_numpy() + 0.35 * zn_t
    # Epoxy resin follows the EU plastics PPI forecast from its level at month t
    out["epoxy"] = rel.epoxy.reindex(t).to_numpy() * out.plastics_eu.to_numpy() / rel.plastics_eu.reindex(t).to_numpy()
    # Inflation & labour indices: last published value (1-month lag) x last 12-month YoY rate, extrapolated to t+h
    for col in ("hicp_fr", "lci_fr", "hicp_hu", "lci_hu"):
        if col in rel:
            last, yoy = rel[col].shift(1), rel[col].shift(1) / rel[col].shift(13)
            out[col] = last.reindex(t).to_numpy() * yoy.reindex(t).to_numpy() ** ((h + 1) / 12)
    # Plant wholesale electricity: latest known monthly level at sale month t
    for col in ("elec_fr", "elec_hu"):
        if col in rel:
            out[col] = rel[col].reindex(t).to_numpy()
    out["flat5"] = rel.flat5.reindex(t).to_numpy() * (1 + FLAT_RATE) ** (h / 12)
    return out


def projections(bt: pd.DataFrame, rel: pd.DataFrame, levels: pd.DataFrame, base: pd.Timestamp,
                lines: pd.DataFrame, params: dict[str, dict]) -> pd.DataFrame:
    """Projected unit cost at delivery for both products across all models covering the 6 BOM targets.
    Includes point projection (`cost_projected`), Copper P90 safety buffer (`cost_projected_p90_cu`),
    quarterly-average projection (`cost_projected_qtr`), and P10/P90 cost bands (`cost_projected_lo/hi`)."""
    rows = []
    for model in sorted(bt.model.unique()):
        pr_main = projected_rel(bt, rel, levels, base, model, kind="month", val_col="pred_price")
        if pr_main.empty:
            continue
        pr_cu90 = projected_rel(bt, rel, levels, base, model, kind="month", val_col="pred_price", copper_p90=True)
        pr_qtr = projected_rel(bt, rel, levels, base, model, kind="quarter", val_col="pred_price")
        pr_lo = projected_rel(bt, rel, levels, base, model, kind="month", val_col="lo_price")
        pr_hi = projected_rel(bt, rel, levels, base, model, kind="month", val_col="hi_price")

        for prod, p in params.items():
            for growth in GROWTH:
                c = unit_cost(pr_main, lines, p, growth).total.rename("cost_projected").to_frame()
                c["cost_projected_p90_cu"] = unit_cost(pr_cu90, lines, p, growth).total if not pr_cu90.empty else c["cost_projected"]
                if not pr_qtr.empty:
                    c["cost_projected_qtr"] = unit_cost(pr_qtr, lines, p, growth).total.reindex(c.index)
                else:
                    c["cost_projected_qtr"] = c["cost_projected"]
                c["cost_projected_lo"] = unit_cost(pr_lo, lines, p, growth).total if not pr_lo.empty else np.nan
                c["cost_projected_hi"] = unit_cost(pr_hi, lines, p, growth).total if not pr_hi.empty else np.nan
                rows.append(c.reset_index().assign(product=prod, model=model, growth=growth))
    return pd.concat(rows, ignore_index=True)


def compare(realised: pd.DataFrame, proj: pd.DataFrame, goal: float = GOAL_MARGIN,
            model: str = ML_MODEL, product: str | None = None,
            cost_col: str = "cost_projected", airset_approach: str = "cost_parity") -> pd.DataFrame:
    """Status quo (benchmark list price) vs ML pricing (projected cost / (1 - goal)), same sales."""
    res = with_airset_price(realised, approach=airset_approach)
    if product is not None and "product" in res.columns:
        res = res[res["product"] == product]
    join_cols = (["product"] if "product" in res.columns and "product" in proj.columns else []) + ["growth", "sold", "horizon"]
    pcols = [c for c in ["cost_projected", "cost_projected_p90_cu", "cost_projected_qtr",
                         "cost_projected_lo", "cost_projected_hi"] if c in proj]
    pj = proj.loc[proj.model == model, join_cols + pcols]
    r = res.merge(pj, on=join_cols, how="inner")
    use_cost = r[cost_col] if cost_col in r else r["cost_projected"]
    r["cost_used_for_pricing"] = use_cost
    r["price_ml"] = use_cost / (1 - goal)
    r["margin_ml"] = r.price_ml - r.cost
    r["margin_ml_pct"] = r.margin_ml / r.price_ml * 100
    r["improvement"] = r.margin_ml - r.margin
    r["improvement_pp"] = r.margin_ml_pct - r.margin_pct
    r["gap_to_goal_pp"] = r.margin_ml_pct - goal * 100
    r["projection_error_pct"] = (use_cost / r.cost - 1) * 100
    return r


def compare_yearly(cmp: pd.DataFrame) -> pd.DataFrame:
    grp_cols = (["product"] if "product" in cmp and cmp["product"].nunique() > 1 else []) + ["growth", "horizon", "year"]
    agg = {
        "n": ("margin", "size"),
        "price": ("price", "mean"),
        "price_ml": ("price_ml", "mean"),
        "margin": ("margin", "mean"),
        "margin_ml": ("margin_ml", "mean"),
        "improvement": ("improvement", "mean"),
        "margin_pct": ("margin_pct", "mean"),
        "margin_ml_pct": ("margin_ml_pct", "mean"),
        "improvement_pp": ("improvement_pp", "mean"),
        "gap_to_goal_pp": ("gap_to_goal_pp", "mean"),
        "abs_gap_to_goal_pp": ("gap_to_goal_pp", lambda s: s.abs().mean()),
        "min_margin_ml_pct": ("margin_ml_pct", "min"),
    }
    by_year = cmp.assign(year=cmp.sold.dt.year.astype(str)).groupby(grp_cols).agg(**agg)
    total = cmp.assign(year="All").groupby(grp_cols).agg(**agg)
    return pd.concat([by_year, total]).sort_index().reset_index()


# ----------------------------------------------------------------------------------------- main
def main():
    levels = load_series(pd.read_parquet(OUT / "panel.parquet"))
    base = base_month(levels)
    rel = relative(levels, base)
    lines, params = read_v1_bom(levels, base)
    price_df = read_list_prices(params)

    costs, results = [], []
    for prod, p in params.items():
        for growth in GROWTH:
            c = unit_cost(rel, lines, p, growth).dropna(subset=["total"]).loc[CONTRACT_START:]
            results.append(realised_margin(c.total, price_df, growth, product=prod))
            costs.append(c.assign(product=prod, growth=growth))
    costs = pd.concat(costs)
    res = pd.concat(results, ignore_index=True)
    year_tab = yearly(res)
    proj = projections(pd.read_parquet(OUT / "backtest.parquet"), rel, levels, base, lines, params)

    proj.to_parquet(OUT / "margin_projection.parquet")
    for old in ("margin_backtest.parquet", "margin_summary.parquet"):
        (OUT / old).unlink(missing_ok=True)
    lines.to_parquet(OUT / "margin_lines.parquet")
    costs.to_parquet(OUT / "margin_cost.parquet")
    res.to_parquet(OUT / "margin_realised.parquet")
    year_tab.to_parquet(OUT / "margin_yearly.parquet")
    price_df.to_parquet(OUT / "margin_price.parquet")

    rm6_p = params["RM6_NE_IQI_433520"]
    air_p = params["RMAirSeT IIQ 24kV IEC"]
    kappa = air_p["total"] / rm6_p["total"]
    meta = {k: v for k, v in rm6_p.items() if isinstance(v, (int, float))}
    meta.update(
        base_month=f"{base:%Y-%m}",
        product=DEFAULT_PRODUCT,
        price_col=PRICE_COL,
        price_year=PRICE_YEAR,
        kappa_cost_ratio=kappa,
        proc_elec_weight=PROC_ELEC_WEIGHT,
        products=params,
        series_end={k: f"{levels[k].last_valid_index():%Y-%m}" for k in levels},
    )
    (OUT / "margin_meta.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"=== Dual-Product Unit Cost Model (RM_Prices_XHEC_Challenge_v1.xlsx, base month {base:%Y-%m}) ===")
    print(f"Cost ratio kappa (AirSeT / RM6) = {kappa:.4f} | Legacy flawed RM6 workbook (715.2 kg) = €{rm6_p['bench_total']:,.2f}\n")
    for prod, p in params.items():
        print(f"Product: {p['label']} [{p['plant_code']} - {p['plant_name']}]")
        print(f"  Total unit cost: €{p['total']:,.2f}  (Material+Pack: €{p['material']:,.2f} | "
              f"Raw mat only: €{p['raw_material_only']:,.2f} | Packaging: €{p['packaging']:,.2f} "
              f"[{p['bom_mass_kg']:.1f} kg x €{p['packaging_rate']:.2f}/kg])")
        print(f"  Process & power: €{p['process']:.2f} | Labour: €{p['labour']:.2f} (€{p['hourly_labour_eur']:.0f}/h) | "
              f"Overhead ({p['overhead_rate']:.1%}): €{p['overhead']:.2f}")
        print(f"  Stainless 304L + Plastics/Epoxy share of variable material value: {p['ss_plastics_epoxy_share_pct']:.1f}% | "
              f"Copper+Brass: €{p['copper_brass_eur']:.2f} | Carbon Steel: €{p['carbon_steel_eur']:.2f}")
        sub = lines[lines["product"] == prod]
        print("  Base-month raw material cost by price series (EUR):")
        print("   ", sub.groupby("series").base_eur.sum().round(2).to_dict(), "\n")

    for prod, p in params.items():
        print(f"--- {p['short']}: Realised vs ML-Projected Margin ({ML_MODEL}, goal {GOAL_MARGIN:.0%}, actual inflation) ---")
        cmp = compare(res, proj, product=prod)
        cmp_inf = cmp[cmp.growth == "inflation"]
        cy = compare_yearly(cmp_inf)
        cols = ["price", "price_ml", "margin_pct", "margin_ml_pct", "improvement", "gap_to_goal_pp"]
        print(cy.pivot_table(index="year", columns="horizon", values=cols).reindex(columns=cols, level=0).round(1).to_string())
        print()

    rows = []
    for prod, p in params.items():
        for m in sorted(proj.model.unique()):
            c = compare(res, proj, model=m, product=prod)
            c = c[c.growth == "inflation"]
            for h, g in c.groupby("horizon"):
                rows.append({
                    "product": p["short"],
                    "model": m,
                    "horizon": h,
                    "|gap to goal| pp": g.gap_to_goal_pp.abs().mean(),
                    "improvement €": g.improvement.mean(),
                })
    print(f"Forecast error comparison (|GapToGoal| pp, actual inflation, goal {GOAL_MARGIN:.0%}): RM6 vs AirSeT")
    print(pd.DataFrame(rows).pivot_table(index="model", columns=["product", "horizon"],
                                         values="|gap to goal| pp").round(2).to_string())


if __name__ == "__main__":
    main()
