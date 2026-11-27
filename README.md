# Raw-material forecasting and RMU cost planning

X-HEC × Schneider Electric Data Challenge 2026: forecast raw-material prices and translate them into manufacturing costs and pricing decisions for **RM6 NE-IQI (France)** and **RM AirSeT IIQ (Hungary)**.

The project compares **18 models** across **six materials** at **3, 6 and 9 months**, for both single-month prices and quarterly averages. Materials are copper, aluminium, carbon steel, galvanised steel, stainless steel 304 and EU plastics. Models include a naive benchmark, statistical models, Ridge, gradient boosting, Chronos-2 and ensembles, using market prices, energy, macroeconomic indicators, futures curves and producers’ share prices.

## Run the pipeline

Use **Python 3.12 or 3.13** on Windows or Linux, or native Apple Silicon Python on macOS. From the repository root:

```bash
python main.py --mode submission
```

Use `python3` if that is your Python command. The launcher creates an isolated environment, installs pinned dependencies, runs the backtest and cost engine, and generates the submission CSV and a run manifest in `outputs/`. It uses bundled market-data snapshots; the first run needs internet access for packages and Chronos-2 weights.

Keep the following challenge inputs in the repository’s parent folder, or select their location with `--data-dir`:

```text
Data/
├── Copia de Europe Steel INDEXES.xlsx
├── LME_Copper_Aluminium_EU_Monthly_2016_2026.xlsx
├── RM_Prices_XHEC_Challenge_v1.xlsx
├── benchmark-modules-fonctionnels-rm6-ne-iqi-3-fonctions-400a-appareillage-isolement-et-coupure-dans-le-gaz-sf6.xlsx
├── RMU_IQI_EU_Price_Benchmark_2017-2026_Synthetic (1).xlsx
├── Epoxy for student.xlsx
├── data/energy_prices_monthly_wide.csv
└── benchmark/                    # this repository, including external/ snapshots
```

To verify inputs without installing dependencies or training models:

```bash
python main.py --mode submission --check-inputs
```

Challenge workbooks and generated outputs stay local and are excluded from version control.

## Explore the results

After generating the outputs, launch the decision web app:

```bash
python main.py --mode web
```

The app opens at [localhost:8512](http://127.0.0.1:8512/) and uses the saved forecasts and cost outputs without retraining. See [web-v2/README.md](web-v2/README.md) for configuration.

## Main files

| File or folder | Purpose |
|---|---|
| `main.py` | Submission and web-app launcher |
| `data_prep.py`, `features.py` | Data preparation and forecasting features |
| `models.py`, `run_backtest.py`, `evaluate.py` | Models, walk-forward backtest and model selection |
| `margin.py` | Dual-product manufacturing costs and margin scenarios |
| `generate_submission.py` | Submission export and validation |
| `external/` | Bundled public market-data snapshots |
| `outputs/` | Forecasts, evaluation tables, cost and margin results, and submission CSV |
| `web-v2/` | Decision web app |
| `app.py`, `streamlit_app/` | Model lab and decision Streamlit app |

## Current results

Models are selected on walk-forward validation and evaluated on each material’s final nine months of observed prices. The saved selections in `outputs/selected_models.parquet` are:

| Target | Horizon | Selected model | Test error reduction vs naive |
|---|---|---|---|
| Single month | 3 months | Chronos-2 + EU producers | 3.6% |
| Single month | 6 months | Chronos-2 + EU producers | 1.2% |
| Single month | 9 months | Chronos-2 + EU producers | 3.0% |
| Quarterly average | 3 months | Ensemble + futures | 10.6% |
| Quarterly average | 6 months | Chronos-2 + EU producers | 3.8% |
| Quarterly average | 9 months | Chronos-2 + EU producers | 3.3% |

Error reduction is measured against the naive “price stays unchanged” forecast using mean absolute percentage error (MAPE) pooled across the six materials.

The cost engine combines both products’ bills of materials with material prices, plant electricity, inflation, labour, packaging, process and overhead costs. It produces historical costs, forecast ranges and margin scenarios. The current submission, `outputs/team_03_forecast_202609.csv`, contains P10/P50/P90 forecasts for six EU material proxies and two total manufacturing-cost indices at all three horizons.

