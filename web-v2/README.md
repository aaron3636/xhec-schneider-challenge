# Switchgear Decision Desk · Web app

## Run with local model outputs

Use the same Python environment that generated the Parquet files. From the existing team checkout:

### macOS / Linux

```bash
git fetch origin web-app
git switch --track origin/web-app  # first checkout only
.venv/bin/python -m pip install -r streamlit_app/requirements.txt
.venv/bin/python web-v2/serve.py
```

### Windows (PowerShell)

```powershell
git fetch origin web-app
git switch --track origin/web-app  # first checkout only
.\.venv\Scripts\python.exe -m pip install -r streamlit_app/requirements.txt
.\.venv\Scripts\python.exe web-v2/serve.py
```

On either platform, if you already have a local `web-app` branch, use `git switch web-app` and `git pull --ff-only` after fetching. If your Python environment has another name, use its Python executable.

With the project environment already activated, this one command runs the app and opens it in the default browser on Windows, macOS, or desktop Linux:

```text
python web-v2/serve.py --open
```

Keep the terminal open while using the app. The command uses the existing model outputs and dependencies. On a headless machine, omit `--open` and use the printed URL.

Open <http://127.0.0.1:8512/>. Add `--port 8513` if port 8512 is in use. The launcher finds the repository’s `outputs/` automatically. It uses the same forecast and cost adapter as the decision Streamlit app and prepares all 12 combinations without retraining. If the Parquet files were generated with PyArrow 26.0.1 and an older reader reports a histogram error, install the writer version in your environment:

```bash
.venv/bin/python -m pip install pyarrow==26.0.1
```

```powershell
.\.venv\Scripts\python.exe -m pip install pyarrow==26.0.1
```

## Input locations

| Input | Default path relative to the repository | Use |
|---|---|---|
| `forecasts.parquet`, `panel.parquet` | `outputs/` | Forecasts and prepared historical market series from `run_backtest.py` |
| `margin_lines.parquet`, `margin_meta.json` | `outputs/` | BOM quantities, rates and base-cost assumptions from `margin.py` |
| `Epoxy for student.xlsx` | Repository parent | Epoxy price history used by `margin.py` |
| `energy_prices_monthly_wide.csv` | `../data/` or `data/energy_prices_monthly_wide.csv` inside `../data.zip` | France E10 and Hungary E11 plant electricity indices |
| HICP and labour CSVs | `external/raw/` | Local public inputs used by the repository’s cost engine |

The launcher prints the resolved input locations and electricity mode. If it finds no plant CSV, the cost engine uses the EU energy PPI proxy. To make Streamlit use the same power source, place the CSV in `data/` under the same local input directory. Streamlit currently expects the unpacked file.

For a different layout, set `SCHNEIDER_OUTPUT_DIR` or `SCHNEIDER_DATA_DIR`, or pass `--outputs` (directory or ZIP) and `--data-dir`. The launcher serves a temporary export on loopback. Keep all input workbooks, Parquet files and the generated browser payload local.

Run the local launcher to supply the model outputs. The map uses public boundaries from [Natural Earth via World Atlas](https://github.com/topojson/world-atlas) and [PublicaMundi](https://github.com/PublicaMundi/MappingAPI/blob/master/data/geojson/us-states.json).
