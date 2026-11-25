"""Export saved model results to the challenge's exact 13-column CSV schema.

Run from any directory:
    python generate_submission.py --preliminary
    python generate_submission.py

By default each material uses its latest saved forecast origin; each BOM uses
its latest saved cost forecast origin with a matching observed total cost.
origin_month records the last data used, and target_month is origin + horizon.
Strict mode refuses incomplete data; draft mode writes blanks and a separate
issues report. Neither mode changes forecast dates or fabricates predictions.

Confirmed submission choices:
* Six distinct modeled material proxies, EU region, monthly (not quarterly)
  targets, and the per-horizon models in selected_models.parquet.
* IDs D01/D02/L01/L02/L03/S11 correspond to the actual modeled series, rather
  than labeling licensed CRU prices as public PPI series S09/S10.
* Plastics are rebased to origin=100, since their source is a PPI, not EUR/t.
* BOM index = total manufacturing cost, including packaging, process, labour
  and overhead, with the inflation scenario and origin cost=100.
* Saved cost_projected_lo/hi aggregate material bounds jointly. The team has
  approved these approximate BOM P10/P90 bounds based on its reported empirical
  coverage of approximately 80%; the exporter does not recalibrate them.

Only existing local outputs are read. No training or network access occurs.
Dependencies: pandas and pyarrow (already used by the repo).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HORIZONS = (3, 6, 9)
COLUMNS = [
    "team_id", "target_type", "target_id", "region", "origin_month",
    "horizon_m", "target_month", "unit", "p10", "p50", "p90",
    "model_name", "ai_tools",
]
# source target -> (submission ID, is a source price index)
MATERIALS = {
    "copper_eur": ("D01", False),
    "aluminium_eur": ("D02", False),
    "steel_cr_de": ("L01", False),
    "stainless_304": ("L02", False),
    "steel_hdg_de": ("L03", False),
    "plastics_eu": ("S11", True),
}
PRODUCTS = ("RM6_NE_IQI_433520", "RMAirSeT IIQ 24kV IEC")


def read_output(directory: Path, name: str) -> pd.DataFrame:
    path = directory / f"{name}.parquet"
    if not path.is_file():
        raise ValueError(f"Missing {path}; generate the repository outputs first.")
    return pd.read_parquet(path)


def one_row(frame: pd.DataFrame, label: str, issues: list[str]):
    if len(frame) != 1:
        issues.append(f"{label}: expected one source row, found {len(frame)}.")
        return None
    return frame.iloc[0]


def generate(directory: Path, origin: pd.Timestamp | None = None, growth: str = "inflation"):
    issues: list[str] = []
    selected = read_output(directory, "selected_models")
    # Historical origins are needed because forecasts.parquet is latest-per-series.
    forecasts = read_output(directory, "backtest")
    projection = read_output(directory, "margin_projection")
    costs = read_output(directory, "margin_cost")
    rows = []

    def add(target_type, target_id, horizon, unit, model, values, row_origin):
        rows.append(dict(zip(COLUMNS, [
            "team_03", target_type, target_id, "EU", row_origin.strftime("%Y-%m"),
            horizon, (row_origin + pd.DateOffset(months=horizon)).strftime("%Y-%m"),
            unit, *values, model, "claude, gpt-6",
        ])))

    for horizon in HORIZONS:
        choice = one_row(
            selected[(selected.kind == "month") & (selected.horizon == horizon)],
            f"Selected month model h={horizon}", issues,
        )
        model = str(choice["Selected model"]) if choice is not None else "UNRESOLVED"
        for target, (target_id, is_index) in MATERIALS.items():
            source = forecasts[
                (forecasts.target == target)
                & (forecasts.horizon == horizon) & (forecasts.kind == "month")
                & (forecasts.model == model)
            ]
            row_origin = origin if origin is not None else source.origin.max()
            if pd.isna(row_origin):
                raise ValueError(f"No saved monthly forecasts for {target}, {model}, h={horizon}.")
            row = one_row(source[source.origin == row_origin],
                          f"Material {target} at {row_origin:%Y-%m}, h={horizon}", issues)
            values = [np.nan] * 3
            if row is not None:
                values = [float(row[c]) for c in ("lo_price", "pred_price", "hi_price")]
                if is_index:
                    base = float(row.price0)
                    if np.isfinite(base) and base > 0:
                        values = [100 * v / base for v in values]
                    else:
                        issues.append(f"{target}: invalid origin index level {base}.")
                        values = [np.nan] * 3
            add("material", target_id, horizon,
                "index (origin=100)" if is_index else "EUR/t", model, values, row_origin)

        for product in PRODUCTS:
            source = projection[
                (projection.horizon == horizon)
                & (projection.model == model) & (projection["product"] == product)
                & (projection.growth == growth)
            ]
            product_costs = costs[
                (costs["product"] == product)
                & (costs.growth == growth)
            ]
            available = source[source.sold.isin(product_costs.index)]
            row_origin = origin if origin is not None else available.sold.max()
            if pd.isna(row_origin):
                raise ValueError(f"No matching BOM forecast and origin cost for {product}, h={horizon}.")
            row = one_row(source[source.sold == row_origin],
                          f"BOM {product} at {row_origin:%Y-%m}, h={horizon}", issues)
            base = one_row(product_costs[product_costs.index == row_origin],
                           f"BOM origin cost {product} at {row_origin:%Y-%m}", issues)
            values = [np.nan] * 3
            if row is not None and base is not None:
                denominator = float(base.total)
                if np.isfinite(denominator) and denominator > 0:
                    values = [100 * float(row[c]) / denominator for c in (
                        "cost_projected_lo", "cost_projected", "cost_projected_hi",
                    )]
                else:
                    issues.append(f"BOM {product}: invalid origin cost {denominator}.")
            add("bom_index", product, horizon, "index (origin=100)",
                f"{model} | total_cost_{growth}", values, row_origin)

    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values(
        ["target_type", "target_id", "horizon_m"], ignore_index=True,
    )
    validate(frame, issues)
    return frame, list(dict.fromkeys(issues))


def validate(frame: pd.DataFrame, issues: list[str]):
    if list(frame.columns) != COLUMNS or len(frame) != 24:
        raise ValueError("Expected the exact submission header and 24 rows.")
    keys = ["target_type", "target_id", "region", "origin_month", "horizon_m"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate submission keys.")
    for row in frame.itertuples(index=False):
        origin = pd.to_datetime(row.origin_month, format="%Y-%m", errors="raise")
        expected = (origin + pd.DateOffset(months=row.horizon_m)).strftime("%Y-%m")
        if row.horizon_m not in HORIZONS or row.target_month != expected:
            raise ValueError(f"Incorrect horizon/date for {row.target_id}.")
        values = np.array([row.p10, row.p50, row.p90], dtype=float)
        label = f"{row.target_id}, h={row.horizon_m}"
        if not np.isfinite(values).all():
            issues.append(f"{label}: missing or non-finite P10/P50/P90.")
        elif not (0 < row.p10 <= row.p50 <= row.p90):
            issues.append(f"{label}: require 0 < p10 <= p50 <= p90.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--origin", help="Optional fixed YYYY-MM origin; default: latest per target")
    parser.add_argument("--growth", choices=("inflation", "flat5"), default="inflation")
    parser.add_argument("--preliminary", action="store_true", help="Write a DRAFT with gaps explicitly blank")
    parser.add_argument("--output", type=Path, help="Override destination filename")
    args = parser.parse_args()
    try:
        origin = pd.to_datetime(args.origin, format="%Y-%m", errors="raise") if args.origin else None
        if origin is not None and origin.strftime("%Y-%m") != args.origin:
            raise ValueError("--origin must be YYYY-MM")
        frame, issues = generate(args.outputs_dir, origin, args.growth)
        if not args.preliminary and issues:
            raise ValueError("Final CSV not written:\n- " + "\n- ".join(issues))
        suffix = ".preliminary.csv" if args.preliminary else ".csv"
        # For mixed origins, name the file after the most recent data month used.
        stamp = frame.origin_month.max().replace("-", "")
        output = args.output or args.outputs_dir / f"team_03_forecast_{stamp}{suffix}"
        if args.preliminary and "preliminary" not in output.name:
            raise ValueError("Draft filename must contain 'preliminary'.")
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output, index=False, encoding="utf-8", float_format="%.10f", na_rep="")
        if args.preliminary:
            output.with_suffix(".issues.json").write_text(json.dumps({
                "status": "PRELIMINARY — not ready to submit", "issues": issues,
                "confirmed_choices": __doc__.split("Confirmed submission choices:")[1]
                    .split("Only existing local outputs")[0].strip(),
            }, indent=2, ensure_ascii=False), encoding="utf-8")
        complete = np.isfinite(frame[["p10", "p50", "p90"]].to_numpy()).all(axis=1).sum()
        print(f"Wrote {output}: {len(frame)} rows, {complete} with complete forecasts.")
        for issue in issues:
            print(f"- {issue}")
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
