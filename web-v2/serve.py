"""Serve Version 2 from local Parquet outputs without retraining."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import webbrowser
from zipfile import BadZipFile, ZipFile

WEB = Path(__file__).resolve().parent
REQUIRED = ("forecasts.parquet", "selected_models.parquet", "panel.parquet",
            "margin_lines.parquet", "margin_meta.json")
PRODUCTS = ["RM6_NE_IQI_433520", "RMAirSeT IIQ 24kV IEC"]
DRIVERS = {
    "copper_eur": "Copper", "steel_cr_de": "Carbon steel", "stainless_304": "Stainless steel",
    "plastics_eu": "Plastics", "aluminium_eur": "Aluminium", "steel_hdg_de": "Galvanised steel",
    "brass_eur": "Brass", "epoxy": "Epoxy", "hicp_fr": "Other materials", "hicp_hu": "Other materials",
}
TARGETS = list(DRIVERS)[:6]
ENERGY = Path("data/energy_prices_monthly_wide.csv")


def output_directory(source, temp):
    if source.is_dir():
        return source
    result = temp / "outputs"
    result.mkdir()
    with ZipFile(source) as archive:
        names = set(archive.namelist())
        for filename in REQUIRED:
            member = next((name for name in (filename, f"outputs/{filename}") if name in names), None)
            if member is None:
                raise ValueError(f"Missing {filename} in {source.name}.")
            (result / filename).write_bytes(archive.read(member))
    return result


def local_inputs(source, temp):
    result = temp / "inputs"
    (result / "data").mkdir(parents=True)
    epoxy = source / "Epoxy for student.xlsx"
    if not epoxy.is_file():
        raise FileNotFoundError(f"Missing {epoxy}.")
    shutil.copy2(epoxy, result / epoxy.name)
    if (source / ENERGY).is_file():
        shutil.copy2(source / ENERGY, result / ENERGY)
    elif (source / "data.zip").is_file():
        with ZipFile(source / "data.zip") as archive:
            if ENERGY.as_posix() in archive.namelist():
                (result / ENERGY).write_bytes(archive.read(ENERGY.as_posix()))
    return result


def model_bundle(repo, out, inputs):
    adapter = repo / "streamlit_app"
    if not (adapter / "forecasts.py").is_file():
        raise ValueError("Point --repo at the Streamlit app branch checkout.")
    sys.path[:0] = [str(adapter), str(repo)]
    os.environ["SCHNEIDER_DATA_DIR"] = str(inputs)
    from forecasts import load_decisions, load_model_selection

    selection = load_model_selection(out)
    _, forecasts, costs, lines = load_decisions(str(out), model_selection=selection)
    exposure = lines.groupby(["product", "series"]).base_eur.sum()
    bundle = {
        "exposures": [[float(exposure.get((p, t), 0)) for p in PRODUCTS] for t in TARGETS],
        "electricitySource": "Plant electricity CSV" if (inputs / ENERGY).exists() else "EU energy PPI proxy",
        "cases": {},
    }
    for (kind, horizon, growth), section in costs.groupby(["kind", "horizon", "growth"]):
        model = selection[(kind, horizon)]
        forecast = forecasts.query("kind == @kind and horizon == @horizon").set_index("target").loc[TARGETS]
        central = section.query("scenario == 'Central' and model == @model").set_index("product").loc[PRODUCTS]
        impacts = {}
        for index, product in enumerate(PRODUCTS):
            for series, base in exposure.loc[product].items():
                driver = DRIVERS.get(series, series)
                column = "mat_hicp" if series in ("hicp_fr", "hicp_hu") else f"mat_{series}"
                impacts.setdefault(driver, [0.0, 0.0])[index] += float(central.at[product, column] - base)
        scenarios = {
            name: section[rows].set_index("product").loc[PRODUCTS].total.tolist()
            for name, rows in {
                "naive": section.model.eq("Naive"),
                "copper": section.scenario.eq("Copper-only stress"),
                "upper": section.scenario.eq("All-material upper stress"),
            }.items()
        }
        bundle["cases"][f"{kind}:{horizon}:{growth}"] = {
            "components": [
                [r.material - r.packaging, r.packaging, r.process, r.labour, r.total - r.overhead, r.overhead, r.total]
                for r in central.itertuples()
            ],
            "pct": ((forecast.pred_price / forecast.price0 - 1) * 100).tolist(),
            "impacts": impacts,
            "originMonths": sorted({d.strftime("%b %Y") for d in forecast.origin}),
            "targetMonths": sorted({d.strftime("%Y-%m") for d in forecast.target_month}),
            "model": model,
            **scenarios,
        }
    expected = {f"{k}:{h}:{g}" for k in ("quarter", "month") for h in (3, 6, 9) for g in ("inflation", "flat5")}
    if set(bundle["cases"]) != expected:
        raise ValueError("The model outputs do not cover all 12 scenarios.")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="Team checkout; defaults to this web app’s repository")
    parser.add_argument("--outputs", type=Path, help="Defaults to outputs/ in the team checkout")
    parser.add_argument("--data-dir", type=Path, help="Defaults to the parent of the team checkout")
    parser.add_argument("--port", type=int, default=8512)
    parser.add_argument("--open", action="store_true", help="Open the ready app in your default browser")
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve() if args.repo else WEB.parent
    output_source = args.outputs or Path(os.environ.get("SCHNEIDER_OUTPUT_DIR", repo / "outputs"))
    data_source = args.data_dir or Path(os.environ.get("SCHNEIDER_DATA_DIR", repo.parent))
    with TemporaryDirectory(prefix="se-web-model-") as workspace:
        temp = Path(workspace)
        try:
            out = output_directory(output_source.expanduser().resolve(), temp)
            inputs = local_inputs(data_source.expanduser().resolve(), temp)
            bundle = model_bundle(repo, out, inputs)
            payload = json.dumps(bundle, allow_nan=False)
        except (OSError, ValueError, KeyError, ImportError, BadZipFile) as error:
            parser.exit(1, f"Cannot prepare local web preview: {error}\n"
                        "For the received November bundle, use PyArrow 26.0.1.\n")
        site = temp / "site"
        site.mkdir()
        for name in ("app.js", "controls.js", "workflow.js", "style.css", "market-map.svg", "market-map-outside.svg"):
            shutil.copy2(WEB / name, site / name)
        shutil.copytree(WEB / "fonts", site / "fonts")
        html = (WEB / "index.html").read_text(encoding="utf-8")
        (site / "index.html").write_text(html.replace('<script defer src="controls.js">',
            '<script defer src="received-model.js"></script><script defer src="controls.js">', 1), encoding="utf-8")
        (site / "received-model.js").write_text(f"window.receivedModel = {payload};\n", encoding="utf-8")
        handler = partial(SimpleHTTPRequestHandler, directory=str(site))
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Outputs: {output_source.expanduser().resolve()}", flush=True)
            print(f"Cost inputs: {data_source.expanduser().resolve()}", flush=True)
            print(f"Version 2 · {len(bundle['cases'])} scenarios · {bundle['electricitySource']}", flush=True)
            url = f"http://127.0.0.1:{server.server_port}/"
            print(url, flush=True)
            if args.open:
                try:
                    opened = webbrowser.open(url, new=2)
                except (OSError, webbrowser.Error):
                    opened = False
                if not opened:
                    print("Open the URL above in your browser.", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
