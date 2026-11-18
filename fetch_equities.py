"""
Share prices of the major (mostly European) producers, via the Alpha Vantage API (free tier:
25 requests/day). Monthly adjusted close (dividends and splits included).

The API key is read from the ALPHAVANTAGE_API_KEY environment variable or from the private file
benchmark/.alphavantage_key (never stored in code). Every symbol is cached in
external/raw/equities/, so a symbol costs one request ever; rerunning only fetches what is missing.

    python fetch_equities.py

Output: external/equities_monthly.csv
    one column per company (adjusted close, local currency or USD for ADRs) and one
    equal-weighted index per group: eqx_steel, eqx_stainless, eqx_chem, eqx_alu, eqx_copper
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "external" / "raw" / "equities"
OUT = HERE / "external" / "equities_monthly.csv"

# group -> company -> candidate symbols (tried in order until one works)
#   .DEX = Xetra (Germany); plain = US listing; ...Y/...F = US-traded ADR / foreign share (in USD)
COMPANIES = {
    "steel": {"ArcelorMittal": ["MT"], "thyssenkrupp": ["TKA.DEX", "TKAMY"], "Salzgitter": ["SZG.DEX", "SZGPY"],
              "voestalpine": ["VLPNY", "VOE.VIE"]},
    "stainless": {"Outokumpu": ["OUTKY", "OUT1V.HEL"], "Acerinox": ["ANIOY", "ACX.MCE"], "Aperam": ["APEMY", "APAM.AMS"]},
    "chem": {"BASF": ["BAS.DEX", "BASFY"], "LyondellBasell": ["LYB"], "Indorama Ventures (PET)": ["IDVPF", "IVTJY"]},
    "alu": {"Norsk Hydro": ["NHYDY", "NHY.OSL"], "Alcoa": ["AA"], "Century Aluminum": ["CENX"]},
    "copper": {"Freeport-McMoRan": ["FCX"], "Southern Copper": ["SCCO"], "Antofagasta": ["ANFGY"]},
}


def api_key() -> str:
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    f = HERE / ".alphavantage_key"
    if not key and f.exists():
        key = f.read_text().strip()
    if not key:
        sys.exit("No Alpha Vantage key: set ALPHAVANTAGE_API_KEY or create benchmark/.alphavantage_key")
    return key


class QuotaExhausted(Exception):
    pass


def fetch_symbol(symbol: str, key: str) -> pd.Series | None:
    """Monthly adjusted close; None if the symbol is unknown. Raises QuotaExhausted on rate limit."""
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{symbol}.json"
    if f.exists():
        data = json.loads(f.read_text())
    else:
        q = urllib.parse.urlencode({"function": "TIME_SERIES_MONTHLY_ADJUSTED", "symbol": symbol, "apikey": key})
        with urllib.request.urlopen(f"https://www.alphavantage.co/query?{q}", timeout=60) as r:
            data = json.loads(r.read())
        time.sleep(13)  # free tier: max ~5 requests per minute
        msg = " ".join(str(data.get(k, "")) for k in ("Information", "Note")).lower()
        if "rate limit" in msg or "requests per day" in msg or "call frequency" in msg:
            raise QuotaExhausted(msg[:200])
        f.write_text(json.dumps(data))  # also cache "unknown symbol" answers, so they cost only once
    ts = data.get("Monthly Adjusted Time Series")
    if not ts:
        return None
    s = pd.Series({pd.Timestamp(d): float(v["5. adjusted close"]) for d, v in ts.items()}).sort_index()
    s.index = s.index.to_period("M").to_timestamp()
    return s[s > 0]


def basket(cols: pd.DataFrame) -> pd.Series:
    """Equal-weighted index of monthly log returns of the members available each month (=100 at start)."""
    r = np.log(cols).diff().mean(axis=1, skipna=True)
    r[cols.notna().sum(axis=1) == 0] = np.nan
    first = r.first_valid_index()
    return 100 * np.exp(r.loc[first:].fillna(0).cumsum()).reindex(cols.index)


def build() -> pd.DataFrame:
    key = api_key()
    series, used = {}, {}
    try:
        for group, companies in COMPANIES.items():
            for name, symbols in companies.items():
                for sym in symbols:
                    s = fetch_symbol(sym, key)
                    if s is not None and len(s) > 24:
                        series[(group, name)] = s
                        used[name] = sym
                        print(f"  {group:9s} {name:26s} {sym:10s} {s.index.min():%Y-%m} -> {s.index.max():%Y-%m}")
                        break
                else:
                    print(f"  {group:9s} {name:26s} not found ({', '.join(symbols)})")
    except QuotaExhausted as e:
        print(f"\nDaily Alpha Vantage limit reached ({e}). Rerun tomorrow; cached symbols are kept.")
    df = pd.DataFrame({f"eq_{n}": s for (_, n), s in series.items()})
    df.columns = [c.replace(" ", "_").replace("(", "").replace(")", "") for c in df.columns]
    for group in COMPANIES:
        members = [f"eq_{n}".replace(" ", "_").replace("(", "").replace(")", "") for (g, n) in series if g == group]
        if members:
            df[f"eqx_{group}"] = basket(df[members])
    return df.loc["2000-01-01":]


if __name__ == "__main__":
    df = build()
    df.to_csv(OUT, index_label="month")
    print(f"\nSaved {OUT.relative_to(HERE)}: {df.shape}")
