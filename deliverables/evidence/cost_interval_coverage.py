"""Audit coverage of propagated cost bands against modelled realised costs."""
from pathlib import Path

import pandas as pd


def main():
    here = Path(__file__).resolve().parent
    outputs = here.parents[1] / "outputs"
    projected = pd.read_parquet(outputs / "margin_projection.parquet")
    realised = pd.read_parquet(outputs / "margin_realised.parquet")
    keys = ["product", "growth", "sold", "horizon"]
    assert not projected.duplicated(keys + ["model"]).any()
    assert not realised.duplicated(keys).any()
    matched = projected.merge(
        realised[keys + ["delivery", "cost"]], on=keys, validate="many_to_one"
    )
    rows = []
    for sample in ["All", "Delivery before 2026", "Delivery 2026"]:
        sub = matched
        if sample == "Delivery before 2026":
            sub = sub[sub.delivery < "2026-01-01"]
        elif sample == "Delivery 2026":
            sub = sub[sub.delivery >= "2026-01-01"]
        for (product, growth, model, horizon), g in sub.groupby(keys[:2] + ["model", "horizon"]):
            valid = g[["cost", "cost_projected_lo", "cost_projected_hi"]].notna().all(axis=1)
            v = g[valid]
            assert (v.cost_projected_lo <= v.cost_projected_hi).all()
            below = int((v.cost < v.cost_projected_lo).sum())
            above = int((v.cost > v.cost_projected_hi).sum())
            inside = len(v) - below - above
            rows.append(dict(sample=sample, product=product, growth=growth, model=model,
                             horizon=horizon, matched=len(g), n=len(v), missing_bounds=int((~valid).sum()),
                             inside=inside, below=below, above=above,
                             coverage_pct=100 * inside / len(v) if len(v) else float("nan")))
    summary = pd.DataFrame(rows)
    summary.to_csv(here / "cost_interval_coverage.csv", index=False)
    selected = summary[(summary.growth == "inflation") & summary.model.isin(
        ["Chronos-2 + EU producers", "Ensemble + futures"])]
    print(selected.to_string(index=False))
    print("\nPOOLED (inflation scenario, all horizons, both products)")
    pooled = selected.groupby(["sample", "model"])[["n", "inside", "below", "above", "missing_bounds"]].sum()
    pooled["coverage_pct"] = 100 * pooled.inside / pooled.n
    print(pooled.to_string())
    print("\nALL-SAMPLE DATES", matched.sold.min(), matched.sold.max(), matched.delivery.min(), matched.delivery.max())


if __name__ == "__main__":
    main()
