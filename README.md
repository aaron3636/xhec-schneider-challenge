# Model lab: 18 models, 6 materials, 3 horizons

**Goal:** find out which models and which data really improve 3/6/9-month raw-material price forecasts over the naive "price stays where it is" benchmark, and be honest about what is luck.

## Data needed (not in this repository)
This repository contains **code only**. Data, results and API keys are deliberately not committed (licensed CRU/MEPS steel prices, Schneider-internal data). The scripts expect the repository folder (`benchmark/`) to sit **inside the challenge's `Data/` folder**, next to:
- `data/` (the course dataset: `rm_prices_monthly_wide.csv`, `energy_prices_monthly_wide.csv`, …)
- `Copia de Europe Steel INDEXES.xlsx` (CRU steel prices)
- `LME_Copper_Aluminium_EU_Monthly_2016_2026.xlsx`

For the producers' share prices, put a free Alpha Vantage key in `benchmark/.alphavantage_key` (git-ignored) or in the `ALPHAVANTAGE_API_KEY` environment variable.

## Run it

```bash
cd benchmark
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python fetch_external.py     # download free public data (about 1 min, cached in external/raw)
.venv/bin/python fetch_futures.py      # Chinese futures curves (about 10 min the first time, cached)
.venv/bin/python fetch_equities.py     # producers' shares (needs a free Alpha Vantage key in .alphavantage_key)
.venv/bin/python run_backtest.py       # all models (about 20 min the first time, cached in outputs/cache)
.venv/bin/streamlit run app.py         # the app
```
`run_backtest.py --rerun ridge` recomputes one model group (`naive, futures, ets_arima, ridge, gbm, chronos, chronos_cov, ridge_inputs, gbm_inputs, chronos_inputs` or `all`).

| File | What it does |
|---|---|
| `fetch_external.py` | Downloads free data: FRED, Eurostat, OECD, NY Fed, CFTC, risk indices |
| `data_prep.py` | Joins everything into one monthly table, Jan 1999 – Oct 2026 |
| `features.py` | Inputs at month *t*, with publication lags, and the two targets |
| `models.py` | The 13 models (v2 + v3 input variants + 2 ensembles) |
| `evaluate.py` | Error, skill, Diebold-Mariano significance test, direction, range coverage |
| `run_backtest.py` | Walk-forward backtest and live forecast, saved to `outputs/` |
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

## 4. How it is tested
For every month from Jan 2015 we pretend it is that month. Each model only sees data up to then, and training examples whose outcome was not yet known are excluded. Then we forecast 3, 6 and 9 months ahead. That gives about 140 forecasts per material, horizon and target. The latest month is the live forecast.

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
4. Turn forecasts into **€ per RMU** with `bom_materials.csv`, and run scenarios such as "gas −30%".
