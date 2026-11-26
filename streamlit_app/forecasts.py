"""Build the decision views from local outputs written by main."""
from pathlib import Path
import json
import os

import pandas as pd

import margin

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS = ROOT / "outputs"


def forecast_model(kind, months):
    return "Ensemble + futures" if kind == "quarter" and months == 3 else "Chronos-2 + EU producers"


def load_model_selection(output_dir):
    selected = pd.read_parquet(Path(output_dir) / "selected_models.parquet")
    columns = ["kind", "horizon", "Selected model"]
    if not set(columns).issubset(selected.columns):
        raise ValueError("selected_models.parquet must contain kind, horizon and Selected model.")
    selected = selected[columns]
    expected = {(kind, months) for kind in ("month", "quarter") for months in (3, 6, 9)}
    keys = set(zip(selected["kind"], selected["horizon"]))
    names = selected["Selected model"]
    if (keys != expected or len(selected) != len(expected)
            or not names.map(lambda name: isinstance(name, str) and bool(name.strip()) and name != "Naive").all()):
        raise ValueError("selected_models.parquet must specify one forecast model for each of the six kind/horizon pairs.")
    return selected.set_index(["kind", "horizon"])["Selected model"].to_dict()


def load_decisions(output_dir: str, *, model_selection=None):
    out = Path(output_dir).expanduser().resolve()
    meta = json.loads((out / "margin_meta.json").read_text())
    panel = pd.read_parquet(out / "panel.parquet")
    forecasts = pd.read_parquet(out / "forecasts.parquet")
    lines = pd.read_parquet(out / "margin_lines.parquet")
    # Match the same local files used when running margin.py.
    source = Path(os.environ.get("SCHNEIDER_DATA_DIR", margin.DATA_DIR)).expanduser().resolve()
    margin.EPOXY_XLSX = source / margin.EPOXY_XLSX.name
    margin.ENERGY_CSV = source / "data" / "energy_prices_monthly_wide.csv"
    levels = margin.load_series(panel)
    base = pd.Timestamp(meta["base_month"])
    rel = margin.relative(levels, base)
    rows = []
    latest_rows = []
    required = set(margin.MARKET_SERIES)
    for kind in ("month", "quarter"):
        for months in (3, 6, 9):
            model = (forecast_model(kind, months) if model_selection is None
                     else model_selection[(kind, months)])
            latest = forecasts.query(
                "kind == @kind and horizon == @months and model == @model"
            ).sort_values("origin").drop_duplicates("target", keep="last")
            latest = latest[latest.target.isin(required)]
            if set(latest.target) != required or latest[["price0", "pred_price", "hi_price"]].isna().any().any():
                raise ValueError(f"Incomplete forecast or upper bound for {model}, {kind}, {months}m.")
            latest_rows.append(latest)
            # Retain original dates in the evidence. Only the cost engine's join key
            # is normalized, to the validated BOM/cost base used for local drivers.
            aligned = latest.assign(origin=base)
            scenarios = [
                (model, "Central", aligned, "pred_price", False),
                (model, "Copper-only stress", aligned, "pred_price", True),
                (model, "All-material upper stress", aligned, "hi_price", False),
                ("Naive", "Central", aligned.assign(model="Naive", pred_price=aligned.price0), "pred_price", False),
            ]
            for name, scenario, inputs, column, copper in scenarios:
                projected = margin.projected_rel(inputs, rel, levels, base, name, kind=kind,
                                                 val_col=column, copper_p90=copper)
                for product, params in meta["products"].items():
                    for growth in margin.GROWTH:
                        cost = margin.unit_cost(projected, lines, params, growth).reset_index()
                        if len(cost) != 1 or not pd.notna(cost.total.iloc[0]):
                            raise ValueError(f"Missing unit cost for {product}, {kind}, {months}m, {growth}.")
                        rows.append(cost.assign(product=product, growth=growth, kind=kind,
                                                model=name, scenario=scenario))
    return meta, pd.concat(latest_rows), pd.concat(rows, ignore_index=True), lines
