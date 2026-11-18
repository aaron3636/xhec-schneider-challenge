"""
Part 2 - Realised margin of a Schneider RMU over the last years.

Product: Schneider RM6 NE-IQI, ref. RM63NIQIC4A1W01 (3 functions, 400 A, SF6), plant SFCME (France).

    python margin.py            # needs outputs/panel.parquet (run_backtest.py)
    python margin.py --refresh  # also re-download the two inflation series

1. Unit cost, rebuilt with the method of the cost workbook (sheet "Sources & how calculated"):
     material = sum(mass x qty x rate x scrap 1.08) + packaging (BOM mass x 1.50 EUR/kg)
     overhead = 22.5 % x (material + process + labour)
   It reconciles to the workbook's 3,008.86 EUR. Masses and quantities are read from the BOM sheet,
   rates from the method sheet, so a corrected BOM in the Excel flows straight through.
   The BOM is used AS IS (known issues: fasteners 2.5 kg x 200 pcs, packaging on 715 kg; see README).
2. Cost over time: each workbook rate is the price in the base month and moves with its market series
   (rate x price_t / price_base). Lines without a market series, packaging and process follow French
   consumer prices (HICP), labour the French labour cost index (manufacturing). Scenario "flat5":
   all of these grow 5 % a year instead.
3. Realised margin: every month t a unit is sold for delivery in t+h (h = 3, 6, 9), at the P50 list
   price of the price benchmark (year of signing; PRICE_YEAR = "delivery" uses the delivery year).
     realised margin(t, h) = P50 price - unit cost in t+h
   No forecast enters here: this is the margin that was actually earned. Each (t, h) is one row;
   the three horizons are separate scenarios and are never averaged together.
4. With our ML models: at the sale month t the unit cost in t+h is PROJECTED with the model's
   backtest forecasts for each raw material (copper, carbon / galvanised / stainless steel, plastics;
   epoxy follows the plastics forecast; inflation-linked items use the latest 12-month inflation
   rate, or +5 %/year in "flat5"). The price is then set to reach a goal margin:
     price_ml  = projected cost / (1 - goal margin)
     margin_ml = price_ml - unit cost in t+h          improvement = margin_ml - realised margin
   The gap between margin_ml and the goal is the forecast error alone.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from fetch_external import RAW, download

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DATA_DIR = HERE.parent
COST_XLSX = DATA_DIR / ("benchmark-modules-fonctionnels-rm6-ne-iqi-3-fonctions-400a-appareillage-"
                        "isolement-et-coupure-dans-le-gaz-sf6.xlsx")
PRICE_XLSX = DATA_DIR / "RMU_IQI_EU_Price_Benchmark_2017-2026_Synthetic (1).xlsx"
EPOXY_XLSX = DATA_DIR / "Epoxy for student.xlsx"

PRODUCT = "Schneider RM63NIQIC4A1W01"       # name in the method sheet and the Benchmark sheet
BOM_SHEET = "BOM Schneider RM63NIQIC4A1W01"
BRAND = "Schneider Electric"                # name in the price benchmark
PRICE_COL = "P50 (ML)"                      # list price used; P10 / P90 for a sensitivity
BASE_MONTH: str | None = None               # None = latest month in which every series has data
PRICE_YEAR = "signing"                      # "signing": price of the year the sale is made; or "delivery"
CONTRACT_START = "2017-01-01"               # first year of the price benchmark
HORIZONS = (3, 6, 9)                        # months between sale and delivery
GOAL_MARGIN = 0.70                          # target margin (share of the price) when pricing on the ML cost
ML_MODEL = "Ensemble + futures"             # README recommendation for the business case (fixed in advance)
FLAT_RATE = 0.05
GROWTH = {"inflation": "Actual inflation (FR consumer prices; labour cost index for labour)",
          "flat5": f"Flat +{FLAT_RATE:.0%} per year"}

_ESTAT = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
INFLATION = {  # column -> (url, cached file). Both France, where the product is made.
    "hicp_fr": (_ESTAT + "PRC_HICP_MINR/M.I15.TOTAL.FR?format=SDMX-CSV&startPeriod=2005-01", "estat_hicp_fr.csv"),
    "lci_fr": (_ESTAT + "lc_lci_r2_q/Q.CA.I20.C.D1_D4_MD5.FR?format=SDMX-CSV&startPeriod=2005-Q1",
               "estat_lci_manuf_fr.csv"),
}
FFILL_MONTHS = 6  # carry the last inflation value forward at most this long (labour index is quarterly, late)

SERIES = {  # price series a cost line can follow
    "stainless_304": "Stainless 304 (CRU)",
    "steel_cr_de": "Carbon steel, CR coil (CRU)",
    "steel_hdg_de": "Galvanised steel, HDG (CRU)",
    "copper_eur": "Copper (LME, EUR)",
    "plastics_eu": "EU plastics (PPI)",
    "epoxy": "Epoxy resin EU",
    "hicp_fr": "Inflation (no market price)",
}
MARKET_SERIES = ["stainless_304", "steel_cr_de", "steel_hdg_de", "copper_eur", "plastics_eu"]  # from the panel
INDEX_OVERRIDE: dict[str, str] = {}  # part name -> series key, to change one mapping by hand


def series_for(material: str, rate_class: str) -> str:
    """Which market series moves a BOM line's rate. The workbook's rate class decides; steel is split by grade."""
    m = material.lower()
    if rate_class == "steel":
        if "stainless" in m:
            return "stainless_304"
        if "zinc" in m or "galvan" in m:
            return "steel_hdg_de"
        return "steel_cr_de"
    if rate_class in ("copper", "brass"):  # brass is ~60-70 % copper; zinc has no forecast
        return "copper_eur"
    if rate_class in ("plastic", "engineeringPlastic"):
        return "plastics_eu"
    if "epoxy" in m:
        return "epoxy"
    return "hicp_fr"  # SF6, wood, paper, labels, seals


# ----------------------------------------------------------------------------------------- workbook
def read_cost_workbook() -> tuple[pd.DataFrame, dict]:
    """Returns the BOM lines (with rate, base cost, series) and the fixed cost parameters."""
    wb = openpyxl.load_workbook(COST_XLSX, data_only=True)

    bom = pd.DataFrame([{"part": str(r[0]).strip(), "material": str(r[1]).strip(), "process": r[2],
                         "mass_g": float(r[3]), "qty": float(r[4])}
                        for r in wb[BOM_SHEET].iter_rows(min_row=3, values_only=True)
                        if isinstance(r[3], (int, float)) and isinstance(r[4], (int, float))])

    # Method sheet: the product's block runs from its name to the next product's name in column A
    rows = list(wb["Sources & how calculated"].iter_rows(values_only=True))
    start = next(i for i, r in enumerate(rows) if r[0] == PRODUCT)
    sections = {"material", "process", "labour", "overhead"}
    rates, p, section = {}, {}, None
    for r in rows[start + 1:]:
        a, b, c, d = (list(r) + [None] * 4)[:4]
        if a is not None:
            if a in sections:
                section = a
                p[f"{a}_sheet"] = d
                if a == "overhead":
                    p["overhead_rate"] = float(re.search(r"=\s*([\d.]+)\s*%", b).group(1)) / 100
                continue
            if re.fullmatch(r"D\d+", str(a)):
                continue
            break  # next product
        if section != "material" or not b or not c:
            continue
        part = str(b).split(" · ")[0].strip()
        if part == "Packaging":
            p["packaging_rate"] = float(re.search(r"€([\d.]+)/kg", c).group(1))
            continue
        rate = re.search(r"€([\d.]+)/kg \(([^)]+)\)", c)
        scrap = re.search(r"scrap ×([\d.]+)", c)
        rates[part] = {"rate_eur_kg": float(rate.group(1)), "rate_class": rate.group(2).split(":")[0].strip(),
                       "scrap": float(scrap.group(1)) if scrap else 1.0}

    missing = sorted(set(bom.part) - set(rates))
    if missing:
        raise ValueError(f"No rate in 'Sources & how calculated' for BOM lines: {missing}")
    lines = bom.join(pd.DataFrame.from_dict(rates, orient="index"), on="part")
    lines["mass_kg_total"] = lines.mass_g * lines.qty / 1000
    lines["base_eur"] = lines.mass_kg_total * lines.rate_eur_kg * lines.scrap
    lines["series"] = [INDEX_OVERRIDE.get(pt, series_for(m, c))
                       for pt, m, c in zip(lines.part, lines.material, lines.rate_class)]

    # Benchmark sheet: unrounded totals of the reference product (column B)
    ws = wb["Benchmark"]
    col = next(c for c in range(2, ws.max_column + 1) if PRODUCT.split()[-1] in str(ws.cell(5, c).value))
    sheet = {str(ws.cell(r, 1).value): ws.cell(r, col).value for r in range(7, 12)}
    p.update(process=float(sheet["process"]), labour=float(sheet["labour"]),
             bench_material=float(sheet["material"]), bench_overhead=float(sheet["overhead"]),
             bench_total=float(sheet["total"]))
    p["bom_mass_kg"] = float(lines.mass_kg_total.sum())
    p["packaging"] = p["bom_mass_kg"] * p["packaging_rate"]
    p["material"] = float(lines.base_eur.sum()) + p["packaging"]
    p["overhead"] = p["overhead_rate"] * (p["material"] + p["process"] + p["labour"])
    p["total"] = p["material"] + p["process"] + p["labour"] + p["overhead"]
    return lines, p


def read_list_price(col: str = PRICE_COL) -> pd.Series:
    """Yearly list price of the brand (EUR ex-VAT) from the price benchmark, index = year."""
    x = pd.read_excel(PRICE_XLSX, sheet_name="ML_Trend", header=3)
    x = x[x["Brand"] == BRAND]
    return pd.Series(x[col].astype(float).to_numpy(), index=x["Year"].astype(int), name="list_price")


# ----------------------------------------------------------------------------------------- prices
def _to_month(s) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(s)).to_period("M").to_timestamp()


def load_inflation() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    cols = {}
    for name, (url, file) in INFLATION.items():
        df = pd.read_csv(download(url, file))
        if "Q" in str(df.TIME_PERIOD.iloc[0]):  # quarterly -> the quarter's value in each of its 3 months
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


def load_series(panel: pd.DataFrame) -> pd.DataFrame:
    """Monthly price levels of every series a cost line can follow (+ labour cost index)."""
    s = panel[MARKET_SERIES].copy()
    s = s.join(load_epoxy(), how="left").join(load_inflation(), how="left")
    # epoxy starts in 2018: earlier months chained to EU plastics (the closest series we have)
    first = s.epoxy.first_valid_index()
    s.loc[:first, "epoxy"] = s.loc[:first, "plastics_eu"] * s.at[first, "epoxy"] / s.at[first, "plastics_eu"]
    s[["hicp_fr", "lci_fr"]] = s[["hicp_fr", "lci_fr"]].ffill(limit=FFILL_MONTHS)
    return s


def base_month(levels: pd.DataFrame) -> pd.Timestamp:
    if BASE_MONTH:
        return pd.Timestamp(BASE_MONTH)
    return levels.dropna().index.max()


def relative(levels: pd.DataFrame, base: pd.Timestamp) -> pd.DataFrame:
    """Each series / its base-month value, plus the flat-growth path (1.0 in the base month)."""
    rel = levels / levels.loc[base]
    years = (rel.index.year - base.year) + (rel.index.month - base.month) / 12
    rel["flat5"] = (1 + FLAT_RATE) ** years
    return rel


# ----------------------------------------------------------------------------------------- cost
def unit_cost(rel: pd.DataFrame, lines: pd.DataFrame, p: dict, growth: str) -> pd.DataFrame:
    """Unit cost (EUR) for each row of `rel` (series values relative to the base month)."""
    infl = rel["hicp_fr"] if growth == "inflation" else rel["flat5"]
    lab = rel["lci_fr"] if growth == "inflation" else rel["flat5"]
    out = pd.DataFrame(index=rel.index)
    for ser, base_eur in lines.groupby("series").base_eur.sum().items():
        out[f"mat_{ser}"] = base_eur * (infl if ser == "hicp_fr" else rel[ser])
    out["packaging"] = p["packaging"] * infl
    out["material"] = out.sum(axis=1, min_count=len(out.columns))
    out["process"] = p["process"] * infl
    out["labour"] = p["labour"] * lab
    out["overhead"] = p["overhead_rate"] * (out.material + out.process + out.labour)
    out["total"] = out[["material", "process", "labour", "overhead"]].sum(axis=1, min_count=4)
    return out


# ----------------------------------------------------------------------------------------- margin
def realised_margin(cost: pd.Series, price: pd.Series, growth: str) -> pd.DataFrame:
    """One row per sale month t and horizon h: price of the sale (or delivery) year, unit cost in t+h."""
    sold = cost.loc[CONTRACT_START:].index
    rows = []
    for h in HORIZONS:
        delivery = pd.DatetimeIndex([t + pd.DateOffset(months=h) for t in sold])
        year = sold.year if PRICE_YEAR == "signing" else delivery.year
        rows.append(pd.DataFrame({"sold": sold, "horizon": h, "delivery": delivery,
                                  "price": price.reindex(year).to_numpy(),
                                  "cost_at_sale": cost.reindex(sold).to_numpy(),
                                  "cost": cost.reindex(delivery).to_numpy()}))
    r = pd.concat(rows, ignore_index=True).dropna(subset=["price", "cost"]).reset_index(drop=True)
    r["margin"] = r.price - r.cost
    r["margin_pct"] = r.margin / r.price * 100
    r["cost_change"] = r.cost - r.cost_at_sale  # how much the unit cost moved between sale and delivery
    r["growth"] = growth
    return r


def yearly(res: pd.DataFrame) -> pd.DataFrame:
    """Per growth scenario, horizon and sale year (+ 'All'): average and worst realised margin."""
    agg = {"n": ("margin", "size"), "price": ("price", "mean"), "cost": ("cost", "mean"),
           "margin": ("margin", "mean"), "margin_pct": ("margin_pct", "mean"),
           "min_margin_pct": ("margin_pct", "min"), "cost_change": ("cost_change", "mean")}
    by_year = res.assign(year=res.sold.dt.year.astype(str)).groupby(["growth", "horizon", "year"]).agg(**agg)
    total = res.assign(year="All").groupby(["growth", "horizon", "year"]).agg(**agg)
    return pd.concat([by_year, total]).sort_index().reset_index()


# ----------------------------------------------------------------------------------------- ML pricing
def projected_rel(bt: pd.DataFrame, rel: pd.DataFrame, levels: pd.DataFrame, base: pd.Timestamp,
                  model: str) -> pd.DataFrame:
    """Series values expected in t+h as seen at the sale month t (relative to the base month).
    Rows = (sold, horizon). Only information available at t is used."""
    fc = (bt[(bt.kind == "month") & (bt.model == model)]
          .pivot_table(index=["origin", "horizon"], columns="target", values="pred_price")
          .reindex(columns=MARKET_SERIES).dropna())  # the model must cover every raw material of the BOM
    fc = fc[fc.index.get_level_values("origin") >= CONTRACT_START]
    fc.index = fc.index.set_names(["sold", "horizon"])
    t = fc.index.get_level_values("sold")
    h = fc.index.get_level_values("horizon").to_numpy()
    out = pd.DataFrame(fc.to_numpy() / levels.loc[base, MARKET_SERIES].to_numpy(), index=fc.index,
                       columns=MARKET_SERIES)
    # epoxy has no forecast of its own: it moves with the plastics forecast
    out["epoxy"] = rel.epoxy.reindex(t).to_numpy() * out.plastics_eu.to_numpy() / rel.plastics_eu.reindex(t).to_numpy()
    # inflation-linked items: last published value (1-month lag) x last 12-month rate, extrapolated to t+h
    for col in ("hicp_fr", "lci_fr"):
        last, yoy = rel[col].shift(1), rel[col].shift(1) / rel[col].shift(13)
        out[col] = last.reindex(t).to_numpy() * yoy.reindex(t).to_numpy() ** ((h + 1) / 12)
    out["flat5"] = rel.flat5.reindex(t).to_numpy() * (1 + FLAT_RATE) ** (h / 12)
    return out


def projections(bt: pd.DataFrame, rel: pd.DataFrame, levels: pd.DataFrame, base: pd.Timestamp,
                lines: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Projected unit cost at delivery, for every model that forecasts all BOM raw materials."""
    rows = []
    for model in sorted(bt.model.unique()):
        pr = projected_rel(bt, rel, levels, base, model)
        if pr.empty:
            continue
        for growth in GROWTH:
            c = unit_cost(pr, lines, p, growth).total.rename("cost_projected").reset_index()
            rows.append(c.assign(model=model, growth=growth))
    return pd.concat(rows, ignore_index=True)


def compare(realised: pd.DataFrame, proj: pd.DataFrame, goal: float = GOAL_MARGIN,
            model: str = ML_MODEL) -> pd.DataFrame:
    """Status quo (P50 list price) vs ML pricing (projected cost / (1 - goal)), same sales."""
    pj = proj.loc[proj.model == model, ["growth", "sold", "horizon", "cost_projected"]]
    r = realised.merge(pj, on=["growth", "sold", "horizon"], how="inner")
    r["price_ml"] = r.cost_projected / (1 - goal)
    r["margin_ml"] = r.price_ml - r.cost
    r["margin_ml_pct"] = r.margin_ml / r.price_ml * 100
    r["improvement"] = r.margin_ml - r.margin
    r["improvement_pp"] = r.margin_ml_pct - r.margin_pct
    r["gap_to_goal_pp"] = r.margin_ml_pct - goal * 100
    r["projection_error_pct"] = (r.cost_projected / r.cost - 1) * 100
    return r


def compare_yearly(cmp: pd.DataFrame) -> pd.DataFrame:
    agg = {"n": ("margin", "size"), "price": ("price", "mean"), "price_ml": ("price_ml", "mean"),
           "margin": ("margin", "mean"), "margin_ml": ("margin_ml", "mean"), "improvement": ("improvement", "mean"),
           "margin_pct": ("margin_pct", "mean"), "margin_ml_pct": ("margin_ml_pct", "mean"),
           "improvement_pp": ("improvement_pp", "mean"), "gap_to_goal_pp": ("gap_to_goal_pp", "mean"),
           "min_margin_ml_pct": ("margin_ml_pct", "min")}
    by_year = cmp.assign(year=cmp.sold.dt.year.astype(str)).groupby(["growth", "horizon", "year"]).agg(**agg)
    total = cmp.assign(year="All").groupby(["growth", "horizon", "year"]).agg(**agg)
    return pd.concat([by_year, total]).sort_index().reset_index()


# ----------------------------------------------------------------------------------------- main
def main():
    lines, p = read_cost_workbook()
    price = read_list_price()
    levels = load_series(pd.read_parquet(OUT / "panel.parquet"))
    base = base_month(levels)
    rel = relative(levels, base)

    costs, results = [], []
    for growth in GROWTH:
        c = unit_cost(rel, lines, p, growth).dropna(subset=["total"]).loc[CONTRACT_START:]
        results.append(realised_margin(c.total, price, growth))
        costs.append(c.assign(growth=growth))
    costs = pd.concat(costs)
    res = pd.concat(results, ignore_index=True)
    year_tab = yearly(res)
    proj = projections(pd.read_parquet(OUT / "backtest.parquet"), rel, levels, base, lines, p)
    cmp = compare(res, proj)

    proj.to_parquet(OUT / "margin_projection.parquet")
    for old in ("margin_backtest.parquet", "margin_summary.parquet"):  # earlier forecast-based version
        (OUT / old).unlink(missing_ok=True)
    lines.to_parquet(OUT / "margin_lines.parquet")
    costs.to_parquet(OUT / "margin_cost.parquet")
    res.to_parquet(OUT / "margin_realised.parquet")
    year_tab.to_parquet(OUT / "margin_yearly.parquet")
    price.to_frame().to_parquet(OUT / "margin_price.parquet")
    meta = {k: v for k, v in p.items() if isinstance(v, (int, float))}
    meta.update(base_month=f"{base:%Y-%m}", product=PRODUCT, price_col=PRICE_COL, price_year=PRICE_YEAR,
                series_end={k: f"{levels[k].last_valid_index():%Y-%m}" for k in levels})
    (OUT / "margin_meta.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"Unit cost rebuilt for {PRODUCT} (base month {base:%Y-%m}):")
    for k in ("material", "overhead", "total"):
        print(f"  {k:9s} {p[k]:10.2f}   workbook {p['bench_' + k]:10.2f}   diff {p[k] - p['bench_' + k]:+.4f}")
    print(f"  process {p['process']:.2f}, labour {p['labour']:.2f}, packaging {p['packaging']:.2f} "
          f"({p['bom_mass_kg']:.1f} kg x {p['packaging_rate']:.2f})")
    print("\nBase-month cost by price series (EUR):")
    print(lines.groupby("series").base_eur.sum().round(2).to_string())
    for growth, label in GROWTH.items():
        t = year_tab[year_tab.growth == growth]
        print(f"\nRealised margin per unit ({label}; price = {PRICE_COL} of the {PRICE_YEAR} year):")
        print(t.pivot_table(index="year", columns="horizon", values=["price", "cost", "margin", "margin_pct"])
              .reindex(columns=["price", "cost", "margin", "margin_pct"], level=0).round(1).to_string())

    cols = ["margin_pct", "margin_ml_pct", "improvement", "gap_to_goal_pp"]
    cy = compare_yearly(cmp)
    for growth, label in GROWTH.items():
        print(f"\nWith {ML_MODEL} cost projections and a {GOAL_MARGIN:.0%} goal margin ({label}):"
              "\n  margin_pct = status quo (P50), margin_ml_pct = with ML, improvement = EUR per unit")
        t = cy[cy.growth == growth]
        print(t.pivot_table(index="year", columns="horizon", values=cols).reindex(columns=cols, level=0)
              .round(1).to_string())
    rows = []
    for m in sorted(proj.model.unique()):
        c = compare(res, proj, model=m)
        c = c[c.growth == "inflation"]
        for h, g in c.groupby("horizon"):
            rows.append({"model": m, "horizon": h, "n": len(g), "improvement €": g.improvement.mean(),
                         "ML margin %": g.margin_ml_pct.mean(), "|gap to goal| pp": g.gap_to_goal_pp.abs().mean(),
                         "below goal −2 pp %": (g.gap_to_goal_pp < -2).mean() * 100})
    print(f"\nAll models (actual inflation, goal {GOAL_MARGIN:.0%}): |gap to goal| measures the forecast error alone")
    print(pd.DataFrame(rows).pivot_table(index="model", columns="horizon",
                                         values=["|gap to goal| pp", "below goal −2 pp %"]).round(2).to_string())


if __name__ == "__main__":
    main()
