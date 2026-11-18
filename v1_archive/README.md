# First benchmark: naive vs. Ridge

**Goal:** understand the data and set a baseline, not build the best model. Every choice below is deliberately simple.

## Run it

```bash
cd benchmark
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python model.py          # prints scores + forecasts, writes outputs/*.csv
.venv/bin/streamlit run app.py     # opens the app in the browser
```

| File | What it does |
|---|---|
| `data_prep.py` | Reads the 4 sources and joins them into one monthly table |
| `model.py` | Features, naive + Ridge, walk-forward backtest, forecast from today |
| `app.py` | Streamlit front end |
| `outputs/` | CSVs of everything (panel, backtest, scores, forecasts, coefficients) |

## 1. How the data is combined

Every source becomes a monthly series dated on the 1st of the month, and they are joined on the month.

| What | From | Why |
|---|---|---|
| **Targets** (what we forecast) | | |
| Copper, aluminium in EUR/t | `data/` D01, D02 | Direct prices, converted to EUR because the plants buy in EUR |
| Carbon steel CR coil, galvanised HDG coil, Germany, EUR/t | Steel INDEXES.xlsx (CRU) | **Real €/t purchase prices.** The public `data/` only has a steel *index* (S09); the licensed columns are empty |
| Stainless 304 Germany = base + alloy surcharge | Steel INDEXES.xlsx (CRU) | The surcharge is how nickel/chrome moves reach the invoice |
| EU plastics PPI | `data/` S11 | Best free proxy for PBT/PET |
| **Drivers** (inputs only) | | |
| Brent, TTF gas, German power (EUR) | `data/` energy | Energy is the main variable cost of metal & plastic production |
| EUR/USD | `data/` S06 | Metals are priced in USD |
| Iron ore, nickel, zinc | `data/` S03–S05 | Raw inputs of carbon steel, stainless and galvanising |
| LME 3-month minus cash spread; LME stocks | LME xlsx | The **market's own expectation** (forward curve) and how tight supply is |

Not used yet: epoxy (short history, not in the BOM file), the PPI indices that overlap the CRU prices, and the supplier and benchmark files (they belong to the business part, not the price model).

**Publication lags matter.** The latest month differs by series (CRU flat steel Oct 2026, stainless Aug 2026, most others Sep 2026). Each material is forecast from the latest month where it **and all drivers** are known.

## 2. What exactly we predict

Standing at month *t*, predict the **% change** from *t* to *t + h*, for h = 3, 6 and 9 months (one model per material and horizon = 18 models). The price forecast is then `price[t] × (1 + change)`.

Why the change and not the price? Prices trend and jump between regimes. A model of the *level* mostly learns "the price is about what it was". Predicting the change makes the comparison with naive clean: naive simply predicts a change of 0.

## 3. The two models

**Naive (random walk):** the price in h months equals today's price. It sounds dumb, but for commodities it is famously hard to beat, because markets already price in most of what is known.

**Ridge regression:** a linear regression with a penalty that shrinks coefficients. Why this and not random forest, XGBoost or an LSTM?
- About **100 monthly observations**, and overlapping ones at that (two 9-month windows share 8 months). Flexible models would memorise noise.
- Coefficients are **readable**: you can check whether each sign makes economic sense.
- Oil, gas and power move together. Ridge handles such correlated inputs without blowing up.

**Features** (16, all known at month *t*):
- The material's own 1, 3, 6 and 12-month change (momentum) and its distance to its 12-month average (mean reversion).
- 3-month change of each driver (energy, FX, ore, nickel, zinc, LME stocks).
- The LME copper and aluminium curve (3-month minus cash, in %).

## 4. How it is tested: walk-forward backtest

For every month from Jan 2021 onwards we pretend it is that month. The model is fit **only on outcomes already known then**: a 6-month-ahead example from March can only be used from September. We forecast, move one month forward, refit, and repeat. That gives about 60–67 out-of-sample forecasts per material and horizon, including the 2021 surge, the 2022 energy shock and the 2025–26 copper rally.

Metrics:
- **MAPE:** average absolute % error of the price.
- **Skill** = 1 − MAPE_ridge / MAPE_naive. Above 0 means Ridge beats naive.
- **Direction hit rate:** how often Ridge got up/down right. 50% is a coin flip.

## 5. What we learned

1. **The naive model is hard to beat.** With the default settings, Ridge beats naive clearly only on **EU plastics**: +9% skill at 3 months and +11% at 6 months, with about 75% of directions right. That matches the README finding that Brent leads the plastics index. On metals and on steel at 3 months, Ridge is roughly at naive level, slightly worse. On **steel at 6–9 months it is much worse** (about −30% to −40%).
2. **The first version was worse than naive everywhere.** Two changes fixed most of it, and both are about *trusting naive more*:
   - **No intercept.** With an intercept, Ridge learned "prices rise X% per quarter on average" from the 2020–21 boom and kept predicting that drift into the 2022–23 decline. Without it, neutral inputs give a forecast of "no change".
   - **Strong regularisation (α = 100 instead of 10).** This pulls the model towards naive and only lets strong signals through.
   *Honesty note:* both settings were chosen after looking at backtest results, so the reported skill is slightly optimistic. Try other values in the sidebar.
3. **Some "drivers" are coincidences.** For carbon steel, Ridge puts weight on aluminium and copper LME stocks, which has no economic reason. With this little data a linear model fits coincidences. The "What drives Ridge" tab is there to spot this.
4. **Steel moves in cycles that past momentum doesn't capture.** Steel went from a 2021 peak to falling prices and back up in 2026. Momentum features extrapolate the last trend, which hurts most at 6–9 months.
5. **The uncertainty bands are wide.** That is the honest message for procurement: a ±10–20% range at 6–9 months is normal for these materials.

## 6. Limitations (on purpose, to keep it simple)

- We assume month-*t* data is known at the end of month *t*. In reality it arrives 2–6 weeks later, so the backtest is slightly optimistic.
- One model per material and horizon. Information isn't shared across materials.
- No imputation: rows with any missing input are dropped.
- Correlations in the Data tab are in-sample (full history). They are for exploration, not evidence.

## 7. Sensible next steps

1. Tune α inside each training window (nested time-series CV) instead of by hand.
2. Model the publication lag explicitly by shifting the drivers by one month.
3. Fewer, economically chosen features per material: steel ← iron ore, gas, power; stainless ← nickel; plastics ← Brent.
4. Add the LME 3-month price as a forecast of its own (a "market forecast" benchmark) for copper and aluminium.
5. Try one non-linear model (gradient boosting) only once the linear baseline is understood.
6. Turn the price forecasts into **€ per RMU** using `bom_materials.csv`: kg × €/t.
