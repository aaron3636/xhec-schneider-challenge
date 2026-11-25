"""
Step 0 - Download free public data that (a) extends history back to ~2000 and
(b) adds macro, positioning and risk indicators.

    python fetch_external.py            # uses cached raw files where present
    python fetch_external.py --refresh  # re-download everything

Raw downloads -> external/raw/   (left untouched)
Clean result  -> external/external_monthly.csv  (one row per month, 1999-01 onwards)

Every source is public and free; no API key or personal data is sent.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "external" / "raw"
OUT = HERE / "external" / "external_monthly.csv"
START = "1999-01-01"
REFRESH = "--refresh" in sys.argv

# -------------------------------------------------------------------- sources
FRED = {  # id -> column name. IMF commodity prices, FX, US macro (FRED, St. Louis Fed)
    "PCOPPUSDM": "copper_usd", "PALUMUSDM": "alu_usd", "PNICKUSDM": "nickel", "PZINCUSDM": "zinc",
    "PIORECRUSDM": "iron_ore", "POILBREUSDM": "brent_usd", "PNGASEUUSDM": "ttf_usd", "PCOALAUUSDM": "coal",
    "EXUSEU": "eurusd", "GS10": "us10y", "INDPRO": "us_indpro", "VIXCLS": "vix",
    "WPU1017": "us_steel_ppi", "PCU325211325211": "us_plastics_ppi",
    # v3: production inputs (US producer price indices, BLS)
    "WPU1012": "scrap_usd", "WPU051": "us_coal_usd", "PCU325110325110": "petchem_usd", "WPU0614": "us_orgchem_usd",
    # v3: share prices of producers (Nasdaq US Benchmark industry indices, daily -> monthly mean)
    "NASDAQNQUSB55102010": "eq_steel", "NASDAQNQUSB55102000": "eq_metals", "NASDAQNQUSB55201000": "eq_chem",
}
EUROSTAT_PPI = {  # NACE code / geo -> column. Producer prices, domestic market, 2021=100
    ("C2016", "EU27_2020"): "plastics_eu", ("C241", "EU27_2020"): "steel_ppi_eu",
    ("C241", "DE"): "steel_ppi_de", ("D35", "EU27_2020"): "energy_ppi_eu",
    # v3: plastics feedstock. C2014 = other organic basic chemicals (ethylene, paraxylene, ...),
    #     C19 = coke & refined petroleum products (naphtha, petroleum coke)
    ("C2014", "EU27_2020"): "eu_orgchem", ("C19", "EU27_2020"): "eu_refined",
}
URLS = {
    "fred": "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}",
    "eurostat_ppi": ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/sts_inppd_m/"
                     "M.PRC_PRR_DOM.{nace}.NSA.I21.{geo}?format=SDMX-CSV&startPeriod=1999-01"),
    "eu_conf": ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/ei_bsin_m_r2/"
                "M.BS-ICI.SA.BAL.EU27_2020?format=SDMX-CSV&startPeriod=1999-01"),
    "china_cli": ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/"
                  "CHN.M.LI...AA...H?startPeriod=1999-01&format=csv"),
    "gscpi": "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx",
    "gpr": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
    "epu": "https://www.policyuncertainty.com/media/Global_Policy_Uncertainty_Data.xlsx",
    "cot_old": "https://www.cftc.gov/files/dea/history/deacot1986_2016.zip",
    "cot_year": "https://www.cftc.gov/files/dea/history/deacot{year}.zip",
}
COPPER_COT_CODE = "085692"  # CFTC contract code: COMEX copper


def download(url: str, name: str) -> Path:
    path = RAW / name
    if path.exists() and not REFRESH:
        return path
    if os.environ.get("SCHNEIDER_OFFLINE_DATA") == "1":
        raise FileNotFoundError(f"Required snapshot missing: {path}. Data downloads are disabled.")
    # curl rather than urllib: FRED stalls on Python's default HTTP client
    subprocess.run(["curl", "-sSfL", "--max-time", "300", "--retry", "2", "-o", str(path), url], check=True)
    print(f"  downloaded {name} ({path.stat().st_size / 1e3:,.0f} kB)")
    return path


def monthly(s: pd.Series) -> pd.Series:
    """Index -> first day of month; average if several observations per month."""
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    return s.groupby(level=0).mean()


# -------------------------------------------------------------------- loaders
def load_fred() -> pd.DataFrame:
    cols = {}
    for fid, name in FRED.items():
        df = pd.read_csv(download(URLS["fred"].format(id=fid), f"fred_{fid}.csv"))
        df = df.set_index(df.columns[0])
        cols[name] = monthly(df.iloc[:, 0])  # VIX is daily -> monthly mean
    return pd.DataFrame(cols)


def _sdmx_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    return monthly(df.set_index("TIME_PERIOD")["OBS_VALUE"])


def load_eurostat() -> pd.DataFrame:
    cols = {}
    for (nace, geo), name in EUROSTAT_PPI.items():
        cols[name] = _sdmx_csv(download(URLS["eurostat_ppi"].format(nace=nace, geo=geo), f"estat_{nace}_{geo}.csv"))
    cols["eu_ind_conf"] = _sdmx_csv(download(URLS["eu_conf"], "estat_industry_confidence.csv"))
    return pd.DataFrame(cols)


def load_china_cli() -> pd.Series:
    return _sdmx_csv(download(URLS["china_cli"], "oecd_cli_china.csv")).rename("china_cli")


def load_risk() -> pd.DataFrame:
    g = pd.read_excel(download(URLS["gscpi"], "gscpi.xlsx"), engine="xlrd", header=None, skiprows=5).dropna()
    gscpi = monthly(pd.Series(g[1].values, index=pd.to_datetime(g[0], format="%d-%b-%Y")))

    gp = pd.read_excel(download(URLS["gpr"], "gpr.xls"), engine="xlrd")
    gpr = monthly(gp.set_index("month")["GPR"])

    e = pd.read_excel(download(URLS["epu"], "epu_global.xlsx"))
    e = e[pd.to_numeric(e["Year"], errors="coerce").notna()]
    idx = pd.to_datetime(dict(year=e["Year"].astype(int), month=e["Month"].astype(int), day=1))
    epu = monthly(pd.Series(e["GEPU_current"].values, index=idx))
    return pd.DataFrame({"gscpi": gscpi, "gpr": gpr, "epu": epu})


def load_copper_cot() -> pd.Series:
    """Net speculative (non-commercial) position in COMEX copper, % of open interest, monthly mean."""
    files = [download(URLS["cot_old"], "cot_1986_2016.zip")]
    for y in range(2017, pd.Timestamp.today().year + 1):
        files.append(download(URLS["cot_year"].format(year=y), f"cot_{y}.zip"))
    parts = []
    for f in files:
        z = zipfile.ZipFile(f)
        df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), low_memory=False)
        df = df[df["CFTC Contract Market Code"].astype(str).str.strip() == COPPER_COT_CODE]
        net = (df["Noncommercial Positions-Long (All)"] - df["Noncommercial Positions-Short (All)"]) \
            / df["Open Interest (All)"] * 100
        parts.append(pd.Series(net.values, index=pd.to_datetime(df["As of Date in Form YYYY-MM-DD"])))
    s = pd.concat(parts)
    s = s[~s.index.duplicated()]
    return monthly(s).rename("cu_cot_net")


def build() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    print("FRED…");      a = load_fred()
    print("Eurostat…");  b = load_eurostat()
    print("OECD…");      c = load_china_cli()
    print("Risk indices…"); d = load_risk()
    print("CFTC…");      e = load_copper_cot()
    df = pd.concat([a, b, c, d, e], axis=1).sort_index().loc[START:]
    # Derived: EUR prices, as in the course dataset (D01, D02, ED01, ED02)
    df["copper_eur"] = df["copper_usd"] / df["eurusd"]
    df["aluminium_eur"] = df["alu_usd"] / df["eurusd"]
    df["brent_eur"] = df["brent_usd"] / df["eurusd"]
    df["ttf_eur"] = df["ttf_usd"] * 3.412 / df["eurusd"]  # USD/MMBtu -> EUR/MWh
    # v3: inputs in EUR terms (what a European producer pays)
    for usd, eur in [("iron_ore", "iron_ore_eur"), ("coal", "coal_eur"), ("nickel", "nickel_eur"),
                     ("zinc", "zinc_eur"), ("scrap_usd", "scrap_eur"), ("petchem_usd", "petchem_eur")]:
        df[eur] = df[usd] / df["eurusd"]
    return df.replace([np.inf, -np.inf], np.nan)


if __name__ == "__main__":
    df = build()
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index_label="month")
    print(f"\nSaved {OUT.relative_to(HERE)}: {df.shape[0]} months x {df.shape[1]} series")
    print(df.apply(lambda s: f"{s.first_valid_index():%Y-%m} -> {s.last_valid_index():%Y-%m}").to_string())
