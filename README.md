# Model lab: 18 models, 6 materials, 3 horizons

**Goal:** find out which models and which data really improve 3/6/9-month raw-material price forecasts over the naive "price stays where it is" benchmark, and be honest about what is luck.

## One-command submission

From the repository root, with Python **3.12 or 3.13** installed (Windows x64 or
macOS with native Apple Silicon Python):

```bash
python main.py --mode submission
```

On macOS, use `python3 main.py --mode submission` if the executable is named
`python3`. No environment activation or shell-specific setup command is needed.
The launcher creates `.venv-submission/`, installs the pinned CPU pipeline
dependencies from `requirements-submission.txt`, and runs these steps in order:

1. Check the six challenge workbooks, plant-power CSV, and seven bundled public
   snapshots before installing anything. By default the challenge files live in
   the parent `Data/` folder shown below. Use `--data-dir "/path/to/Data"` to
   select another location.
2. Run `run_backtest.py --rerun all`: ingest data, build lagged features, fit the
   statistical/Ridge/gradient-boosting models at the walk-forward training
   windows, run the pretrained Chronos variants, generate all backtest/live
   forecasts, evaluate against naive, and select models on validation.
3. Run `margin.py`: calculate total manufacturing costs for both products,
   including packaging, process, labour and overhead, and their forecast bounds.
4. Generate and validate `outputs/team_03_forecast_<YYYYMM>.csv` with the exact
   submission header, six EU material proxies and two BOM indices at 3/6/9 months.
   Each row uses its latest available forecast origin. The filename uses the
   latest origin month across the rows. Plastics and BOM indices use origin=100.
   BOM P10/P90 use the team's approved approximation from jointly aggregated
   material bounds.

All market data is loaded from local snapshots. The launcher never invokes
`fetch_equities.py`, `fetch_futures.py`, or `fetch_external.py` as refresh jobs,
and it disables missing-data downloads in the cost loader. The saved equities
snapshot is used without an API key. Internet access is needed to install
packages and download the pinned public Chronos-2 weights on the first run.

`requirements-submission.txt` excludes Streamlit, plotting, and data-refresh
packages because the submission command does not use them. Direct dependencies
and the Chronos model revision are pinned. The run fixes the random seed and
records installed package versions, input/code/output SHA-256 hashes, settings,
and stage timings in `outputs/submission_run.json`. Floating-point results can
still differ across operating systems or hardware. The launcher uses standard
Python subprocess/venv APIs and selects Windows or POSIX paths automatically.
The pinned modern PyTorch stack does not supply Intel macOS wheels; on an Apple
Silicon Mac, use native arm64 Python rather than an Intel interpreter under
Rosetta. See [PyTorch's macOS x86 support announcement](https://dev-discuss.pytorch.org/t/pytorch-macos-x86-builds-deprecation-starting-january-2024/1690).

Useful optional commands:

```bash
python main.py --mode submission --check-inputs
python main.py --mode submission --outputs-dir outputs/fresh_submission
python main.py --mode submission --skip-setup --reuse-cache
```

The last command is for an already installed environment and explicitly reuses
model prediction caches; the default command always recomputes every model group.
Existing outputs are regenerated, and a failed stage stops the pipeline before
the next stage. Full retraining is compute-intensive; cached predictions are
not required for the default command.

## Setup on a new machine

### What is in this repository, and what is not
| | In the repo? | Where it comes from |
|---|---|---|
| Code | yes | |
| **Public data** in `external/`: FRED, Eurostat, OECD, NY Fed, CFTC positioning, risk indices, SHFE/CZCE futures curves, producers' share prices, French inflation | **yes** (ready to use) | `fetch_external.py`, `fetch_futures.py`, `fetch_equities.py`, `margin.py`. Not included: the CFTC zip files (45 MB), re-downloaded by `fetch_external.py` |
| **Schneider / challenge data** (6 Excel files, below) | **no, keep local** | the challenge's `Data/` folder |
| Results in `outputs/` | no (they contain the licensed CRU prices) | re-created by `run_backtest.py` and `margin.py` |
| Alpha Vantage API key | no | only needed to refresh the share prices |

### 1. Put the files in place
The scripts look for the Schneider files in the folder **one level above** the repository, so clone the repository *inside* the challenge's `Data/` folder:

```
Data/                                                         (local only, never pushed)
├── Copia de Europe Steel INDEXES.xlsx                        CRU steel prices (licensed)       -> run_backtest.py
├── LME_Copper_Aluminium_EU_Monthly_2016_2026.xlsx            LME curve and stocks              -> run_backtest.py
├── benchmark-modules-fonctionnels-rm6-ne-iqi-3-fonctions-400a-appareillage-isolement-et-coupure-dans-le-gaz-sf6.xlsx
│                                                             cost workbook (BOM, rates)        -> margin.py
├── RMU_IQI_EU_Price_Benchmark_2017-2026_Synthetic (1).xlsx   list prices (P50)                 -> margin.py
├── Epoxy for student.xlsx                                    epoxy resin prices                -> margin.py
├── RM_Prices_XHEC_Challenge_v1.xlsx                           corrected dual-product BOM         -> margin.py
├── data/energy_prices_monthly_wide.csv                        French / Hungarian plant power     -> margin.py
└── benchmark/                                                this repository
```
The file names must match exactly. The price benchmark must be the **"(1)"** version; the first version is password-protected and cannot be read. The current submission pipeline needs the plant-power CSV listed above; `v1_archive/` additionally uses the course's original raw-material CSV tables.

### 2. Install and run
Python 3.11–3.13 (developed on 3.13, macOS). Internet is needed for the first backtest run (the Chronos-2 model, a few hundred MB, is downloaded from Hugging Face).

```bash
cd Data
git clone https://github.com/aaron3636/xhec-schneider-challenge.git benchmark
cd benchmark
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python run_backtest.py            # all models, about 20 min the first time (cached in outputs/cache)
.venv/bin/python margin.py                  # part 2: unit cost and margins (seconds)
.venv/bin/streamlit run app.py              # the app, at http://localhost:8501
```
Windows: use `.venv\Scripts\python` instead of `.venv/bin/python`. If port 8501 is taken, add `--server.port 8502`.

`run_backtest.py --rerun ridge` recomputes one model group (`naive, futures, ets_arima, ridge, gbm, chronos, chronos_cov, ridge_inputs, gbm_inputs, chronos_inputs, futures_china, ridge_futures, chronos_futures, chronos_eu_producers` or `all`).

### Decision Streamlit app (streamlit-app branch)

From your existing checkout, switch to the decision app branch and launch it on port 8508:

```bash
git fetch origin streamlit-app
git switch --track origin/streamlit-app  # first checkout only; use git switch streamlit-app later
.venv/bin/python -m pip install -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/app.py --server.address 127.0.0.1 --server.port 8508
```

Open <http://127.0.0.1:8508/>. The existing model lab still runs via `streamlit run app.py`.

| Required local output in `outputs/` | Generated by |
|---|---|
| `forecasts.parquet`, `panel.parquet` | `python run_backtest.py` |
| `margin_lines.parquet`, `margin_meta.json` | `python margin.py` |

If you already have those outputs from the merged dual-product pipeline, reuse them without retraining. A fresh checkout can point at an existing output directory with `SCHNEIDER_OUTPUT_DIR="/absolute/path/to/outputs"` in the launch environment. Keep the original local epoxy workbook and plant-electricity inputs available to reconstruct forecast costs. Set `SCHNEIDER_DATA_DIR` to the folder used by your original `margin.py` run if it is not the parent of this checkout. The app reads `Epoxy for student.xlsx` and, when present, `data/energy_prices_monthly_wide.csv` from that folder. With no plant-power CSV it uses main's EU energy PPI proxy.

The decision app uses Ensemble + futures for 3-month quarter-average forecasts and Chronos-2 + EU producers for the other selections. It uses each material's latest output and lists all target months when they differ. The BOM base month anchors the local cost drivers in the cost engine. The Naive comparison holds each material at its forecast-origin benchmark, using the same factory assumptions. Stress inputs use upper forecast prices and are cost sensitivities.

Keep all Schneider workbooks and generated outputs local. The map uses public boundaries from [Natural Earth via World Atlas](https://github.com/topojson/world-atlas) and [PublicaMundi](https://github.com/PublicaMundi/MappingAPI/blob/master/data/geojson/us-states.json).

### Decision web app

After the submission run has generated local outputs, open the decision desk with:

```bash
python main.py --mode web
```

On macOS or Linux, use `python3` if that is the installed command. The launcher reuses `.venv-submission/` when available. See the [web app setup and input paths](web-v2/README.md).

### 3. Refresh the public data (optional)
The data in `external/` runs to Oct/Nov 2026. To update it:
```bash
.venv/bin/python fetch_external.py --refresh   # FRED, Eurostat, OECD, NY Fed, CFTC, risk indices (about 1 min)
.venv/bin/python fetch_futures.py              # Chinese futures curves: only fetches days not yet in external/raw/futures
.venv/bin/python fetch_equities.py             # producers' shares: needs a free Alpha Vantage key (below)
.venv/bin/python margin.py --refresh           # re-downloads French inflation and labour costs
.venv/bin/python run_backtest.py --rerun all   # cached forecasts are only recomputed with --rerun
```
For the share prices, put a free Alpha Vantage key in `benchmark/.alphavantage_key` (git-ignored) or in the `ALPHAVANTAGE_API_KEY` environment variable.

| File | What it does |
|---|---|
| `fetch_external.py` | Downloads free data: FRED, Eurostat, OECD, NY Fed, CFTC, risk indices |
| `data_prep.py` | Joins everything into one monthly table, Jan 1999 – Oct 2026 |
| `features.py` | Inputs at month *t*, with publication lags, and the two targets |
| `models.py` | The 13 models (v2 + v3 input variants + 2 ensembles) |
| `evaluate.py` | Error, skill, Diebold-Mariano significance test, direction, range coverage |
| `run_backtest.py` | Walk-forward backtest and live forecast, saved to `outputs/` |
| `margin.py` | Part 2: unit cost of the Schneider RMU over time and realised margin, status quo vs forecasts (§9) |
| `app.py` | Streamlit app |
| `v1_archive/` | The first benchmark (naive vs Ridge), kept for reference |

## 1. What changed vs. v1

| | v1 | v2 |
|---|---|---|
| History | Nov 2016 → | **Jan 1999 →** (CRU flat steel from 2012, stainless from 2008, plastics from 2002) |
| Test | ~65 forecasts per case, 2021+ | **~140 per case, 2015+**, also shown for 2021+ |
| Targets | price in month t+h | **also the average price of the quarter ending t+h** (closer to quarterly purchasing) |
| Significance | none | **Diebold-Mariano test** vs naive |
| Data | prices, energy, LME | **plus** macro, positioning, supply-chain and geopolitical risk, event flags |
| Models | naive, Ridge | **naive, futures, ETS, ARIMA, Ridge, pooled gradient boosting, Chronos-2, Chronos-2 + drivers, ensemble** |
| Ranges | from past errors | **10–90% ranges** from the models themselves, with their coverage checked |

## 2. Data added (all free)

| Group | Series | Source |
|---|---|---|
| Long price history | Copper, aluminium, nickel, zinc, iron ore, Brent, TTF gas, coal; EUR/USD | IMF and FRED |
| | EU plastics and steel producer prices, EU energy producer prices | Eurostat |
| Macro and demand | US industrial production, US 10-year yield, **EU industry confidence**, **China leading indicator** (OECD) | FRED, Eurostat, OECD |
| Financial markets | VIX; **COMEX copper speculators' net position** (% of open interest) | FRED, CFTC |
| Risk and disruption | **Geopolitical Risk Index** (the "war indicator"), **NY Fed Global Supply Chain Pressure Index** (the "COVID / disruption indicator"), Global Economic Policy Uncertainty | Caldara & Iacoviello, NY Fed, policyuncertainty.com |
| Event flags | `covid_regime` (Mar–Dec 2020), `energy_war_regime` (Feb–Dec 2022) | hand-coded |

**Publication lags:** statistics and surveys (Eurostat, OECD, NY Fed, risk indices, US industrial production) are shifted by **one month**, so the model only uses what was actually published at the time. Market prices are used as of month end.

**Not added (needs paid data or no clean free source):** full futures curves (only the LME 3-month price is free), Chinese steel output and exports (worldsteel has no API), SHFE stocks, LME cancelled warrants, PMIs.

## 3. The models

| Model | Idea | Why it is in the race |
|---|---|---|
| **Naive** | Price stays where it is | The benchmark to beat |
| **Futures (LME 3M)** | 3-month price ÷ cash price (copper and aluminium only) | The market's own forecast |
| **ETS, ARIMA** | Classical models fitted on each material's own history | Standard statistical benchmarks |
| **Ridge** | Linear regression, one per material (the v1 model) | Simple and readable |
| **Gradient boosting (pooled)** | One tree model for all 6 materials together (material is an input), 10/50/90% quantiles, refit every 3 months | Pooling gives 6× more examples; handles non-linear effects |
| **Chronos-2** | Amazon's pretrained time-series foundation model (Oct 2025), zero-shot on the price history | "Pretrained neural network" option, no training needed |
| **Chronos-2 + drivers** | Same, also given Brent, TTF, EUR/USD, iron ore, nickel, zinc and copper as extra input series | Pretrained model **plus** our data |
| **Ridge / Gradient boosting / Chronos-2 + inputs** (v3) | Same models fed each material's production inputs and producers' share prices (see 5b) | Tests the "what is it made of" idea |
| **Ensemble** | Equal-weight average of the v2 models, naive included | Combining forecasts is usually robust. The rule was **fixed before seeing results**. |
| **Ensemble + inputs** | Same rule, all 12 models | |

## 4. How it is tested: train, validation and test sets
For every month from Jan 2015 we pretend it is that month. Each model only sees data up to then, and training examples whose outcome was not yet known are excluded. Then we forecast 3, 6 and 9 months ahead. The latest month is the live forecast.

The forecasts are split by the month they are **for** (`evaluate.py`):

| Set | What it contains | Used for |
|---|---|---|
| **Train** | Re-created at every forecast month *t*: all examples whose outcome was known at *t* (months *s* with *s* + *h* ≤ *t*). Ridge and ETS/ARIMA refit monthly, gradient boosting every 3 months; Chronos-2 is pretrained (no training). | Fitting the models |
| **Validation** | Forecasts for months from 2015 up to the test window (about 130 per material and horizon). Also shown for 2021+. | **All** comparisons and model choices |
| **Test** | Forecasts for each material's **last 9 months** of data: Jan–Sep 2026 (copper, aluminium, plastics), Feb–Oct 2026 (steel), Dec 2025–Aug 2026 (stainless). 9 per material and horizon, 54 pooled. | Reported once, **never** used for choosing |

**The final model is chosen by a fixed rule:** per horizon and target type, the model with the best average validation skill among models covering all 6 materials. Its test score is then reported (`outputs/selected_models.parquet`, top of the app's Leaderboard).

| Horizon (month target) | Selected on validation | Validation skill | Test skill | Beats naive (of 6 materials, test) |
|---|---|---|---|---|
| 3m | Chronos-2 + EU producers | +7.0% | +3.6% | 5 |
| 6m | Chronos-2 + EU producers | +3.4% | +1.2% | 4 |
| 9m | Chronos-2 + EU producers | +5.1% | +3.0% | 4 |
| 3m, quarterly average | Ensemble + futures | +10.5% | +10.7% | 5 |

The selected models stay positive on the test set, somewhat below validation, which is the normal pattern. The test is small and covers **one** 9-month period (2026: rising copper and steel). Its ranking of *all* models is therefore noisy: plain Ridge, the worst model on 11 years of validation, looks best on these 9 months. That is exactly why the test is never used to pick a model.

**Honesty note:** these test months were already visible while developing v1–v4, so this first test is not fully blind. The window always moves to the latest 9 months, so it becomes a clean test as new data arrives.

- **Skill** = 1 − MAPE_model / MAPE_naive (above 0 means better than naive). MAPE is the average absolute % error of the price.
- **DM p-value:** is the difference to naive real? Below 0.05 is convincing. Above 0.2 could easily be luck.
- **Coverage 80%:** share of outcomes inside the 10–90% range. The ideal is 80%; far below means overconfident.

## 5. Results (2015 onwards; month target unless stated)

Average skill vs naive across the 6 materials:

| Model | 3m | 6m | 9m | Quarter avg 3m |
|---|---|---|---|---|
| **Chronos-2 + drivers** | **+5.6%** | +2.1% | +3.7% | +8.6% |
| **Ensemble** | +5.1% | +1.3% | −0.1% | **+9.0%** |
| Chronos-2 | +3.1% | −1.5% | −0.6% | +5.9% |
| Futures (copper/alu) | +0.8% | +0.4% | +0.7% | +1.3% |
| Gradient boosting (pooled) | +0.4% | −9.6% | −9.8% | +2.7% |
| ARIMA | −0.8% | −7.8% | −9.9% | +4.3% |
| ETS | −2.6% | −8.8% | −10.6% | +0.9% |
| Ridge | −6.1% | −14.8% | −22.5% | −3.8% |

**What we learned**

1. **Big, significant gains where prices are "sticky":** EU plastics (+15–18% at 3m, p < 0.05) and stainless 304 (+8–9%). Both are producer or contract prices that adjust slowly and follow their cost drivers (oil and nickel) with a lag.
2. **Copper can't be beaten.** It is a deep, liquid exchange market, so all public information is already in the price. The LME futures model is essentially naive (+0–2%). For copper, **naive is the right forecast**; the value lies in the range, not the point.
3. **Carbon and galvanised steel:** small, not significant gains at 3 months (about +5% for Chronos-2 + drivers). At 6–9 months most models are **worse** than naive. Steel prices move in cycles that the inputs don't anticipate.
4. **The pretrained model with drivers is the best single model**, and its edge also holds on forecasts made from Jan 2025, after its likely training cutoff (+5.5% at 3m). That makes memorisation of the test data unlikely, though the sample is small. The plain version without drivers is weaker, so **our data adds value even to a foundation model**.
5. **The ensemble is the most reliable choice.** It is close to the best model, but with more significant wins (aluminium, plastics and stainless at 3m, all p < 0.05) and it was chosen in advance, so there is no selection bias.
6. **The quarter-average target is easier** (ensemble +9% at 3m vs +5% for the single month) and fits quarterly purchasing better.
7. **More complex is not better here.** Pooled gradient boosting and Ridge, with 30+ inputs, lose to naive at 6–9 months. With about 300 monthly points the inputs carry little stable signal beyond 3 months. Gradient boosting's ranges are also far too narrow (49% coverage instead of 80%).
8. **Ranges:** ARIMA, ETS and Chronos cover 71–76% (ideal 80%), so they are slightly overconfident. Widen them a little before using them in a budget.

## 5b. v3: production inputs and producers' share prices

**Idea:** forecast each material from what it is *made of* and from the stock market's view of its producers.

**What was added** (all free; recipes in `data_prep.INPUTS`, shown in the app's "Inputs & producers" tab):

| Material | Inputs in its cost index (rough cost shares) | Producers' shares |
|---|---|---|
| Carbon / galvanised steel | iron ore 35%, coal 20%, scrap 20%, EU energy 15%, gas 10% (+ zinc 8% for galvanised) | Nasdaq US Iron & Steel |
| Stainless 304 | nickel 45%, EU steel & ferro-alloy prices (chrome proxy) 15%, scrap 15%, energy 15%, gas 10% | Nasdaq US Iron & Steel |
| Aluminium | EU energy 35%, coal 25%, gas 15%, refined petroleum (anode coke) 15%, Brent 10% | Nasdaq US Industrial Metals & Mining |
| Copper | Brent 40%, EU energy 30%, coal 30% | Nasdaq US Industrial Metals & Mining |
| EU plastics | EU organic chemicals (ethylene, paraxylene) 45%, Brent 20%, refined petroleum 15%, US petrochemicals 10%, gas 10% | Nasdaq US Chemicals |

New inputs for each material:
- **Cost index** change (3 and 6 months).
- **Price-vs-cost gap**: the price relative to its cost index, compared with the last 3 years.
- **Producer share returns** (3 and 6 months).
- Each input's 3-month change.

Three new models use them: **Ridge (inputs)**, **Gradient boosting (inputs)** and **Chronos-2 + inputs**. **Ensemble + inputs** averages all 12 models; "Ensemble" keeps its v2 members, for a clean comparison.

**Lead-lag analysis (in-sample, 2005+)**, correlation with the material's change over the next 3 months:
- **Producer shares** lead every material: 0.2–0.37.
- **Cost index** leads stainless (0.36; nickel alone 0.40), plastics (0.35; Brent 0.47) and steel (0.27; iron ore 0.29).
- For copper and aluminium the cost index leads **nothing**: exchange prices are set by supply and demand, not by cost.

**Backtest result: no improvement out of sample.**

| Average skill vs naive (2015+, month) | 3m | 6m | 9m |
|---|---|---|---|
| Chronos-2 + drivers (v2) | **+5.6%** | **+2.1%** | **+3.7%** |
| Chronos-2 + inputs (v3) | +4.1% | −1.3% | −0.2% |
| Ensemble (v2) | +5.1% | +1.3% | −0.1% |
| Ensemble + inputs (v3) | +4.9% | +0.7% | +0.5% |
| Ridge → Ridge (inputs) | −6.1% → −2.2% | −14.8% → −11.9% | −22.5% → −13.5% |
| Gradient boosting → (inputs) | +0.4% → −4.4% | −9.6% → −9.4% | −9.8% → −9.6% |

Diagnostic (not in the leaderboard): Chronos-2 + drivers **+ producers' shares only** gave +5.3 / +1.5 / +3.3%, the same as without them.

**Why it didn't help**
1. **The inputs that truly lead (nickel, iron ore, Brent) were already in v2.** The new ones (scrap, energy and chemical producer prices) move *with* the material (0.6–0.8 in the same 3 months) but barely *before* it (0.0–0.16 for the next 3 months). They are also published with a 1-month lag.
2. **Producer shares lead in-sample but are a weak signal here.** The free indices are US-only and start in 2011. US steel shares are up about 350% since 2020 (tariff protection) while EU steel prices are flat, so they track US, not EU, prices. They also react mostly to the same metal prices the model already sees.
3. **The one real gain:** Ridge with a few inputs grounded in economics is clearly better than Ridge with 32 generic ones. That confirms "fewer, relevant inputs" for linear models, but Ridge still loses to naive.

**Takeaway:** with free data we have reached the point where more inputs no longer help. Further gains need **forward-looking** data (futures curves), **European** producer shares (ArcelorMittal, Outokumpu, Aperam, Norsk Hydro, BASF; via Bloomberg/LSEG), and real input prices (ferrochrome, alumina, coking coal, paraxylene; CRU, Fastmarkets, ICIS).

## 5c. v4: futures curves and European producers' share prices

**Data** (scripts `fetch_futures.py`, `fetch_equities.py`):
- **Futures curves** from the Shanghai (SHFE) and Zhengzhou (CZCE) exchanges, read with the open-source `akshare` package. We use the last trading day of each month since 2013 and only contracts with open interest ≥ 1,000.

  | Material | Futures product |
  |---|---|
  | Copper | CU |
  | Aluminium | AL |
  | Carbon steel | hot-rolled coil HC (+ rebar) |
  | Galvanised steel | HC (+ zinc) |
  | Stainless | stainless SS (2019+) (+ nickel) |
  | Plastics | PTA, the main PET feedstock |

  From each curve: the price for delivery in 3/6/9 months vs 1 month (= the market's expected change), the 3-month change of the futures price, and month-end vs mid-month price. The Dalian exchange (iron ore, coking coal, MEG) blocks automated access and is not used.
- **Producers' share prices** via Alpha Vantage (free key, stored privately in `.alphavantage_key`, never in code). Monthly adjusted close, equal-weighted per group:

  | Group | Companies |
  |---|---|
  | Steel | ArcelorMittal, thyssenkrupp, Salzgitter, voestalpine |
  | Stainless | Outokumpu, Acerinox, Aperam |
  | Chemicals / PET | BASF, LyondellBasell, Indorama Ventures |
  | Aluminium | Norsk Hydro, Alcoa, Century Aluminum |
  | Copper | Freeport-McMoRan, Southern Copper (Antofagasta not available) |

**New models:**
- **Futures (China curve):** the curve itself as the forecast.
- **Ridge (futures + producers):** own-price inputs + curve + producer returns.
- **Chronos-2 + futures:** core drivers + the curve.
- **Chronos-2 + EU producers:** core drivers + the producer index.
- **Ensemble + futures:** the v2 models + these 4.

**Results** (average skill vs naive, 2015+):

| Model | 3m | 6m | 9m | Quarter avg 3m |
|---|---|---|---|---|
| **Chronos-2 + EU producers** | **+6.5%** | **+3.0%** | **+4.8%** | +9.6% |
| **Ensemble + futures** | +6.4% | +2.3% | +2.5% | **+10.3%** |
| Chronos-2 + futures | +5.7% | +1.8% | +3.5% | +8.7% |
| Ridge (futures + producers) | +5.5% | −4.8% | −9.9% | +9.9% |
| *Chronos-2 + drivers (previous best)* | *+5.6%* | *+2.1%* | *+3.7%* | *+8.6%* |
| *Ensemble (previous)* | *+5.1%* | *+1.3%* | *−0.1%* | *+9.0%* |
| Futures (China curve), alone | −1.1% | −1.9% | +0.9% | +0.2% |

**What we learned**
1. **European producers' shares help, a little but consistently.** About +1 point at every horizon and in both periods, and more significant wins: aluminium and stainless at 3m (p < 0.05). US-listed indices (v3) did not help; European producers track European prices.
2. **Futures curves add value inside the ensemble, mostly for steel at 6–9 months.** Steel's −8% (Ensemble) becomes about −2% (Ensemble + futures) in 2015+. The PTA curve is informative for plastics (the curve alone: +14% at 3m in 2021+).
3. **A futures curve alone is not a good forecast.** It is close to naive, and clearly worse for aluminium (−6 to −8%, significant), because Chinese and LME aluminium prices often diverge. Futures mostly price in storage costs, not price moves.
4. **Ridge becomes competitive at 3 months** (+5.5%, plastics +17% and galvanised steel +9%, both significant). It still breaks down at 6–9 months.
5. **Copper is still unbeaten.** Every model is within ±3% of naive.
6. **Robustness:** the gains hold for 2021+ and for forecasts made from 2025. Ranges still cover only about 73% instead of 80%.

**Caveat:** this is our third round of adding data and models to the same backtest. Each round is fair, but trying many variants raises the chance that the best one is partly luck. The differences between the top models (5.6 → 6.5%) are smaller than their uncertainty. The robust conclusion is the ranking of *groups* (Chronos-2 with market data and the ensembles ≫ classical models and Ridge/boosting), not the exact winner.

## 6. Recommendation for the business case
- **Default model: Ensemble + futures** (or Chronos-2 + EU producers), reported as a range (10–90%), not as a single number.
- **Trust the point forecast** most for plastics and stainless at 3–6 months.
- **Use the range only** for copper and aluminium (naive plus uncertainty), and for steel beyond 3 months.
- Forecast **quarterly averages**, since that matches how contracts are re-priced.

## 7. Caveats
- **Picking the best model per material from this table would overfit** (selection bias). The ensemble avoids that.
- **Chronos-2 may have seen parts of these public series during pre-training.** The check on 2025+ forecasts is reassuring, but it covers only about 12 months.
- The event flags can't predict new shocks. They only keep the 2020 and 2022 outliers from distorting what the models learn.
- Futures beyond 3 months are not free, so the futures model is "flat after 3 months".
- Some inputs are revised after publication (Eurostat, OECD). We use today's vintage, which is slightly optimistic for the ML models.

## 8. Next steps
1. **Paid data via HEC (Bloomberg / LSEG):** full futures curves (LME 15/27M, CME HRC steel, SGX iron ore, TTF/EEX power forwards), PMIs, Chinese steel exports. Most promising for steel.
2. Fine-tune Chronos-2 on the 6 materials, or try TimesFM / Moirai.
3. Calibrate the ranges (conformal prediction) to reach a true 80%.
4. Realised margin per RMU and the ML pricing comparison are done (§9). Next: scenarios such as "gas −30%"; a corrected BOM; P10/P90 cost projections for a safety margin.

## 9. Part 2: realised margin of the Schneider RMU (`margin.py`, app tab "7 · Margin")

**Question:** Schneider sells 3, 6 or 9 months ahead at a price fixed at the sale, while the unit cost is only known at delivery. What margin was actually earned since 2017 (status quo), and how much more would pricing on our ML cost projections with a goal margin have earned?

**Product:** Schneider RM6 NE-IQI, ref. **RM63NIQIC4A1W01** (3 functions, 400 A, SF6), cost workbook sheets *Benchmark*, *BOM Schneider RM63NIQIC4A1W01* and *Sources & how calculated*.

### Unit cost: the workbook's method, reproduced exactly
| Block | Method (sheet "Sources & how calculated") | € (workbook = ours) |
|---|---|---|
| Material | Σ mass × qty × rate × scrap 1.08 (steel €1.20/kg, copper €9.50, brass €7.00, plastic €3.20, engineering plastic €5.50, default €4.00) + packaging 715.2 kg × €1.50 | 2,403.99 |
| Process | seconds per operation × machine rate | 21.54 |
| Labour | 52.6 min × €35/h | 30.69 |
| Overhead | 22.5 % × (material + process + labour) | 552.65 |
| **Total** | | **3,008.86** |

Masses and quantities are read from the BOM sheet and rates from the method sheet, so editing the Excel flows through. `margin.py` prints the reconciliation on every run.

**The BOM is used as is.** Known issues, kept on purpose for now: fasteners are 2,500 g × **200** pcs (500 kg, €648), HV bolts 600 g × 18, and packaging is charged on the resulting 715 kg (datasheet: 275 kg). With per-line totals the unit cost would be about €1,190. Consequence: galvanised steel (the fasteners) is €671 of the €1,107 that moves with raw-material prices, and it drives most of the margin surprise.

### Unit cost over time
Each workbook rate is the price in the **base month** (Aug 2026, the latest month with every series) and moves with its market series: rate × price_t / price_base.

| BOM lines (rate class) | Series | € in base month |
|---|---|---|
| Steel: zinc-plated (fasteners, mechanisms) | Galvanised HDG (CRU) | 671 |
| Steel: sheet, frame, shafts, springs | Carbon steel CR coil (CRU) | 108 |
| Steel: stainless tank and welds | Stainless 304 (CRU) | 37 |
| Copper, CuCr/Ag contacts, CuW tips, **brass** | Copper (LME, EUR) | 287 |
| Plastic, engineering plastic | EU plastics PPI | 5 |
| Cast epoxy insulators | Epoxy resin EU (`Epoxy for student.xlsx`; before 2018 chained to EU plastics) | 13 |
| SF6, wood pallet, paper, labels, seals + packaging, process | French consumer prices (HICP, Eurostat) | 211 + 1,073 + 22 |
| Labour | French labour cost index, manufacturing (Eurostat, quarterly) | 31 |
| Overhead | stays 22.5 % of direct cost, so it moves with the rest | 553 |

Scenario **flat5**: everything on inflation grows 5 % a year instead. Average unit cost: €2,254 (2017) → €2,935 (2021, steel and copper boom) → €2,924 (2026).

### Realised margin
Every month t from Jan 2017 a unit is sold for delivery in t+3, t+6 or t+9 months:
- **Price** = Schneider's **P50** list price (price benchmark, `RMU_IQI_EU_Price_Benchmark_2017-2026_Synthetic (1).xlsx`) of the year of the sale (`PRICE_YEAR = "delivery"` uses the delivery year).
- **Cost** = the unit cost above, in the delivery month.
- **Realised margin** = price − cost. No forecast is used. Each (sale month, horizon) is one row in `outputs/margin_realised.parquet`; the three horizons are separate scenarios, never averaged together.

Average realised margin per unit, by year of sale (actual inflation):

| Year | Price (P50) | Margin 3 m | Margin 6 m | Margin 9 m |
|---|---|---|---|---|
| 2017 | €7,230 | €4,972 (68.8 %) | €4,958 (68.6 %) | €4,940 (68.3 %) |
| 2018 | €7,295 | €5,009 (68.7 %) | €5,025 (68.9 %) | €5,051 (69.2 %) |
| 2019 | €7,318 | €5,117 (69.9 %) | €5,139 (70.2 %) | €5,148 (70.3 %) |
| 2020 | €7,261 | €4,962 (68.3 %) | €4,749 (65.4 %) | €4,504 (62.0 %) |
| 2021 | €7,748 | €4,678 (60.4 %) | €4,609 (59.5 %) | €4,690 (60.5 %) |
| 2022 | €8,311 | €5,399 (65.0 %) | €5,511 (66.3 %) | €5,538 (66.6 %) |
| 2023 | €8,407 | €5,642 (67.1 %) | €5,660 (67.3 %) | €5,659 (67.3 %) |
| 2024 | €8,727 | €6,012 (68.9 %) | €6,014 (68.9 %) | €6,024 (69.0 %) |
| 2025 | €8,740 | €5,984 (68.5 %) | €5,935 (67.9 %) | €5,867 (67.1 %) |
| 2026* | €12,233 | €9,270 (75.8 %) | €9,250 (75.6 %) | – |

\* costs are known to Aug 2026, so 2026 covers sales delivered by then (Jan–May for 3 m, Jan–Feb for 6 m).

**What we see**
1. **The margin is high and stable (about 67–70 %)**, except when raw-material costs jump after the sale: sales made in late 2020 for delivery in 2021 (steel and copper boom) lost up to 8 points, more the longer the lead time (62 % at 9 m vs 68 % at 3 m for 2020 sales).
2. **2021 is the worst year** (about 60 %): the list price rose 6.7 %, the unit cost about 33 %. The worst single sale: Oct 2021, delivered Apr 2022 (6 m), 54.7 %.
3. **Steel drives the cost swings**, because of the fasteners line (galvanised steel is €671 of the €1,107 that moves with raw-material prices).
4. With flat 5 % growth instead of actual inflation, margins are about 1–3 points higher up to 2023 (lower costs going backwards from the 2026 base) and the same from 2025.

**Caveats:** list prices are synthetic and yearly (hence the steps each January, and the +40 % in 2026); the BOM is used as is (see above).

### With our ML cost projections and a goal margin
At the sale month t the unit cost in t+h is **projected** with the ML forecasts for each raw material (backtest forecasts made with data up to t only): copper, carbon / galvanised / stainless steel and plastics; epoxy follows the plastics forecast; inflation-linked items (packaging, process, labour, other lines) use the latest published 12-month rate, extrapolated (or +5 %/year in the flat scenario). Then:
- **Price** = projected cost ÷ (1 − goal margin). Default goal **70 %** (`GOAL_MARGIN`, slider in the app).
- **Margin with ML** = that price − actual cost at delivery. **Improvement** = margin with ML − status-quo margin (P50), for the same sales.
- **ML vs goal** = margin with ML − goal: this part is the forecast error alone.

Model: **Ensemble + futures** (fixed in advance, §6; any model can be chosen in the app). Actual inflation, 70 % goal:

| Sale year | Improvement 3 m | Improvement 6 m | Improvement 9 m |
|---|---|---|---|
| 2017 | +€320 | +€350 | +€323 |
| 2018 | +€354 | +€374 | +€396 |
| 2019 | +€60 | +€78 | +€93 |
| 2020 | +€109 | +€131 | +€143 |
| 2021 | **+€2,271** | **+€2,307** | **+€2,284** |
| 2022 | +€1,670 | +€1,780 | +€1,839 |
| 2023 | +€925 | +€998 | +€1,090 |
| 2024 | +€399 | +€425 | +€470 |
| 2025 | +€369 | +€377 | +€383 |
| 2026* | −€2,563 | −€2,752 | – |
| **All** | **+€575** (67.7 → 69.9 %) | **+€694** (67.2 → 69.7 %) | **+€784** (66.7 → 69.6 %) |

**What we see**
1. **Pricing on the projected cost keeps the margin close to the goal**: on average 0.1–0.4 points below 70 %, typically within 1.1 (3 m), 1.7 (6 m) and 1.9 points (9 m). It misses by more than 2 points in 10 % (3 m) to 17 % (9 m) of sales, mostly sales made in 2020 for delivery in the 2021 boom (−7 points at 9 m).
2. **The gain comes from the price following the cost.** The P50 list price rose 6.7 % in 2021 while the unit cost rose about 33 %; pricing on the projected cost would have earned about €2,300 more per unit on 2021 sales. The other way round, the synthetic +40 % list price in 2026 is far above a cost-based price, so the status quo wins in 2026.
3. **The size of the gain depends on the goal.** At 70 % (about the margin in normal years) it is +€575–784 per unit on average; at 60 % ML pricing earns less than the P50 list price. The forecast error (ML vs goal) does not depend on the goal.

**Caveat:** customers are assumed to accept the cost-based price (no lost orders when it is above the list price).
