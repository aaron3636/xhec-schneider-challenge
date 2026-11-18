"""
Futures curves from the Shanghai (SHFE) and Zhengzhou (CZCE) exchanges, via the open-source
`akshare` package (it reads the exchanges' public daily settlement files).

For the LAST trading day of every month we take all listed contracts of a product and build
its forward curve: the futures price for delivery in 1, 3, 6 and 9 months.

    python fetch_futures.py            # uses cached daily files in external/raw/futures/
    python fetch_futures.py --refresh  # re-download

Output: external/futures_monthly.csv with, per product,
    f_<p>_k1               futures price for delivery next month (spot proxy, CNY)
    f_<p>_slope3/6/9       log(F[3/6/9 months] / F[1 month]) = the market's expected change
    f_<p>_eom_vs_mid       log(month-end price / mid-month price) of the 1-month contract:
                           how far the price moved in the second half of the month

Not used: the Dalian exchange (iron ore, coking coal, MEG, PP/PE) blocks automated access.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "external" / "raw" / "futures"
OUT = HERE / "external" / "futures_monthly.csv"
START, END = "2013-01-01", "2026-10-31"
REFRESH = "--refresh" in sys.argv
MIN_OPEN_INTEREST = 1000  # ignore illiquid contracts (their settlement prices are not real trades)

PRODUCTS = {  # product code -> (exchange, description)
    "CU": ("SHFE", "Copper"), "AL": ("SHFE", "Aluminium"), "ZN": ("SHFE", "Zinc"), "NI": ("SHFE", "Nickel"),
    "HC": ("SHFE", "Hot-rolled steel coil"), "RB": ("SHFE", "Steel rebar"), "SS": ("SHFE", "Stainless steel"),
    "AO": ("SHFE", "Alumina"), "TA": ("CZCE", "PTA (PET feedstock)"),
}
TENORS = [1, 3, 6, 9]


def _day(market: str, day: pd.Timestamp) -> pd.DataFrame | None:
    """All contracts of one exchange on one day (cached). None if no trading that day."""
    import akshare as ak

    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{market}_{day:%Y%m%d}.csv"
    if f.exists() and not REFRESH:
        df = pd.read_csv(f)
        return None if df.empty else df
    try:
        df = ak.futures_daily(start_date=f"{day:%Y%m%d}", end_date=f"{day:%Y%m%d}", market=market)
    except Exception:
        df = None
    time.sleep(0.4)  # be polite to the exchange servers
    if df is None or len(df) == 0:
        pd.DataFrame().to_csv(f, index=False)
        return None
    df.to_csv(f, index=False)
    return df


def _trading_day(market: str, target: pd.Timestamp, back: int = 8) -> tuple[pd.Timestamp, pd.DataFrame] | None:
    """The given day, or the closest earlier trading day (holidays, weekends)."""
    for i in range(back):
        d = target - pd.Timedelta(days=i)
        if d.weekday() >= 5:
            continue
        df = _day(market, d)
        if df is not None:
            return d, df
    return None


def _parse(df: pd.DataFrame, obs: pd.Timestamp) -> pd.DataFrame:
    """symbol -> product, delivery month, months to delivery k."""
    s = df["symbol"].astype(str).str.upper().str.extract(r"^([A-Z]+)(\d{3,4})$")
    df = df.assign(product=s[0], code=s[1]).dropna(subset=["product", "code"])
    years, months = [], []
    for c in df["code"]:
        mm = int(c[-2:])
        if len(c) == 4:
            yy = 2000 + int(c[:2])
        else:  # CZCE 3-digit codes: one digit for the year -> pick the decade closest after `obs`
            yy = (obs.year // 10) * 10 + int(c[0])
            if yy < obs.year - 1:
                yy += 10
        years.append(yy)
        months.append(mm)
    df["k"] = (np.array(years) - obs.year) * 12 + (np.array(months) - obs.month)
    for c in ("settle", "close", "open_interest", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["price"] = df["settle"].where(df["settle"] > 0, df["close"])
    return df


def _curve(df: pd.DataFrame, product: str) -> dict:
    """Log-linear interpolation of the liquid contracts at tenors 1/3/6/9 months.
    Beyond the last liquid contract the curve is held flat (no extrapolation)."""
    c = df[(df["product"] == product) & (df["k"] >= 1) & (df["price"] > 0)]
    liquid = c[c["open_interest"] >= MIN_OPEN_INTEREST].sort_values("k")
    if len(liquid) < 2:
        return {}
    k, lp = liquid["k"].to_numpy(float), np.log(liquid["price"].to_numpy(float))
    return {t: float(np.exp(np.interp(t, k, lp))) for t in TENORS}


def build() -> pd.DataFrame:
    rows = []
    months = pd.date_range(START, END, freq="MS")
    for i, m in enumerate(months):
        row = {"month": m}
        for market in sorted({ex for ex, _ in PRODUCTS.values()}):
            end = _trading_day(market, m + pd.offsets.MonthEnd(0))
            mid = _trading_day(market, m + pd.Timedelta(days=14))
            if end is None:
                continue
            d_end, df_end = end
            df_end = _parse(df_end, m)
            df_mid = _parse(mid[1], m) if mid else None
            for p, (ex, _) in PRODUCTS.items():
                if ex != market:
                    continue
                cur = _curve(df_end, p)
                if not cur:
                    continue
                row[f"f_{p.lower()}_k1"] = cur[1]
                for t in (3, 6, 9):
                    row[f"f_{p.lower()}_slope{t}"] = np.log(cur[t] / cur[1])
                if df_mid is not None:
                    cm = _curve(df_mid, p)
                    if cm:  # same delivery month: at mid-month the 1-month contract is k=1 as well
                        row[f"f_{p.lower()}_eom_vs_mid"] = np.log(cur[1] / cm[1])
        rows.append(row)
        if i % 12 == 0:
            print(f"  {m:%Y-%m} done")
    return pd.DataFrame(rows).set_index("month")


if __name__ == "__main__":
    df = build()
    df.to_csv(OUT)
    print(f"\nSaved {OUT.relative_to(HERE)}: {df.shape}")
    k1 = [c for c in df.columns if c.endswith("_k1")]
    print(df[k1].apply(lambda s: f"{s.first_valid_index():%Y-%m} -> {s.last_valid_index():%Y-%m} ({s.notna().sum()})").to_string())
