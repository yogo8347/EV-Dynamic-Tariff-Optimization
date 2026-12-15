# Agentic Dynamic-Tariff Optimisation for EV Charging Networks

Three cooperating agents (demand prediction, tariff pricing, monitoring and learning) built on the open
**UrbanEV** dataset (Shenzhen, 275 traffic zones, 1,362 stations, 17,532 charging piles, hourly, Sep 2022 to Feb 2023).
The task is the Society of Business Open Project 2026 analytics case: replace a fixed Rs 15/kWh tariff with a
dynamic one and measure revenue, utilisation and congestion.

> **Read this first.** UrbanEV is observational data. Nobody ran a pricing experiment, so every pricing number in
> this repository is a **simulation** under an assumed price sensitivity, not a measured outcome of a live pilot.
> The sensitivity is estimated from the data as an association, and every headline result is re-computed over a
> grid of alternative sensitivities (see [Robustness](#robustness)). No causal claims are made.

## Headline results (untouched test month, Feb 2023, intervals are 95% day-block bootstrap)

| Question | Result |
|---|---|
| Can demand be forecast a day ahead? | Utilisation R² **0.83** (0.81 to 0.85), RMSE 0.061, MAE 0.041. Load: pooled R² 0.94 (0.93 to 0.95), but **zone-normalised R² only 0.54**: the pooled figure is carried by a few large zones. Congestion (occupancy ≥ 80%): ROC-AUC 0.989 (0.986 to 0.991), PR-AUC 0.77 (0.72 to 0.82) against a 1.6% base rate |
| Is that better than a simple rule? | Yes, by less than the first version of this README implied. Against *same hour yesterday* the utilisation R² is 0.74 (not 0.63, which is same-hour-last-week) and LightGBM cuts squared error by 36% (28 to 43%). For congestion, "was it congested at this hour yesterday" already scores ROC-AUC 0.947 / PR-AUC 0.75; the model's PR-AUC edge (0.77) is **inside the noise** |
| Does the model over- or under-fit? | No visible gap. Utilisation R²: 0.82 in-sample, 0.75 on January (validation), 0.83 on February (test). The learning curve flattens (validation R² 0.68, 0.74, 0.74, 0.75 after 1, 2, 3, 4 training months), so more months of the same city add little; the weak spot is zone-normalised load (R² 0.49 in-sample, 0.41 validation) |
| Revenue vs fixed Rs 15 (simulated) | **+1.3%** (0.8 to 1.7) surge + discount, **+2.0%** (1.7 to 2.3) surge only |
| Off-peak uplift (kWh in hours with utilisation < 30%) | **+3.0%** (2.7 to 3.4) surge + discount |
| Congestion (queue-length proxy) | surge + discount: **−5.7%, interval −3.8% to +13.6%: not distinguishable from no change**; surge only: **−17.8%** (10.5 to 26.4%) |
| Pricing efficiency | Rs **15.27** per kWh vs 15.00 (surge + discount), Rs 15.66 (surge only) |
| Does the monitoring loop learn? | Yes, in simulation: from wrong starting beliefs it ends within about 0.1 of the true sensitivity (−0.90 vs −0.80, −0.60 vs −0.50, −0.39 vs −0.30), at a small congestion cost from exploration |

The honest summary: **dynamic pricing helps modestly here** (low single digits) because charging demand is price
inelastic and the network is rarely congested (mean utilisation 17%). Surge pricing is the lever that pays;
blanket discounting loses revenue. **The revenue and off-peak figures depend on the assumed price sensitivity**: the
estimated value is −0.57 with a 95% CI of −1.04 to −0.10, and across that range the revenue gain runs from +2.7% to
+0.3%, while the congestion benefit of discounting turns into extra queueing when drivers are more elastic than −0.5
(`validation_pricing.csv`). With revenue = kWh × price, any surge looks profitable when |elasticity| < 1 by
construction; what the forecast adds is *where* to surge: the same multipliers assigned to random zone-hours lose 1.5%
revenue and make the queue proxy about six times worse.

## What changed in the validation pass (corrections to the first published numbers)

Everything below is reproduced by `python scripts/validate.py` (`outputs/tables/validation_*.csv`).

1. **Load R² 0.94 was flattered.** On the pooled kWh scale a mean model already scores 0.68 and "same hour yesterday"
   0.93. On the zone-normalised scale the model scores 0.54 against 0.27 for yesterday and 0.47 for Ridge.
2. **The baseline was weak.** The README compared with same-hour-last-week only (R² 0.63 / 0.85). Persistence is the
   stronger comparator (0.74 / 0.93). Gains over it are real but smaller.
3. **Congestion ROC-AUC 0.99 is mostly the base rate** (1.6% positives). PR-AUC 0.77 against 0.75 for persistence is
   not a significant improvement.
4. **The congestion cap (0.40) had been picked on the test month.** It is now chosen on January with forecasts from
   models that never saw it (best feasible value 0.30, `validation_cap_choice.csv`) and the test month is scored once.
   Effect on the headline: revenue +1.1% → +1.3%, off-peak +3.7% → +3.0%, queue −3.1% → −5.7% (interval spans zero).
5. **"Congestion −3.1%" was reported without an interval and its interval includes zero.**
6. The brief-literal rule, historic ToU and surge-only rows are unchanged.

What was checked and found fine: no feature reads data inside the forecast window (lags ≥ 24 h; tested by rewriting
all data from a cut-off onwards and confirming earlier features do not move, `tests/test_service.py`); zone
descriptors (piles, mean volume, utilisation ceiling) come from the train months only; the split is chronological
(Sep–Dec fit, Jan validate, Feb test); elasticity is estimated without the test month. Still optimistic: observed
weather stands in for a weather forecast, and early stopping used January.

## Findings that shaped the design

1. **The brief's 80% / 30% thresholds do not fit this network on absolute utilisation.** Only 0.4% of zone-hours
   exceed 80% utilisation and 82% sit below 30%. Applied literally, the rule almost never surges (0.03% of hours),
   discounts 86% of hours and *loses* 1.7% revenue (`policy_comparison.csv`). The agent therefore applies the same
   80% / 30% thresholds to utilisation **relative to each zone's own ceiling** (its p95 on the training months).
2. **The busiest hours are overnight, 00:00 to 07:00** (utilisation 22 to 24%, versus about 15% mid-afternoon), which is
   also when energy is cheapest and when congestion concentrates. Evening is not the peak in this data.
3. **Utilisation and occupancy are different things.** Utilisation counts charging hours; occupancy counts busy piles.
   A zone can look idle on utilisation while most piles are occupied. A first version of the agent discounted into
   congestion for exactly this reason; discounts are now guarded by yesterday / last-week occupancy.
4. **Learning from your own price changes is biased** when you choose which hours to reprice using the same forecast
   you then measure against. The monitoring agent gives a random 10% of zone-hours a randomised ±10% price nudge and
   learns only from those. In my tests, learning from all repriced hours left the belief stuck near −0.2 to −0.5 when the truth was −0.8, while the holdout version recovered it.

## Key figures

![Mean utilisation by hour and weekday](outputs/figures/03_hour_by_weekday_heatmap.png)
*Demand is highest overnight (00:00 to 07:00), not in the evening.*

![Day-ahead forecast vs actual](outputs/figures/07_forecast_vs_actual.png)
*City-wide load, one untouched test week: day-ahead forecast against actual.*

![Policy comparison](outputs/figures/09_policy_comparison.png)
*Simulated outcomes against the Rs 15 fixed tariff. Queue-proxy bars are clipped at -60% for readability (true values are printed on the bars).*

![Monitoring agent learning the price sensitivity](outputs/figures/11_monitoring_learning.png)
*The monitoring agent's belief about price sensitivity (blue) moving towards the true value (red dashed) from three different wrong starting points; the static agent (grey) never moves.*

All twelve figures are in `outputs/figures/`.

## The three agents

| Agent | Module | What it does |
|---|---|---|
| Demand Prediction | `src/evtariff/demand.py` | Zone-hour forecasts 24 h ahead: expected load (kWh), utilisation, probability of congestion. LightGBM vs Ridge vs seasonal-naive. Lags ≥ 24 h only (no leakage), calendar, public holidays, weather. Fit Sep–Dec, early-stop on Jan, refit Sep–Jan, report on Feb. |
| Tariff Pricing | `src/evtariff/tariff.py` | Price-to-target rule: if predicted relative utilisation r > 0.8, set the multiplier so demand is pushed back to 0.8; if r < 0.3, discount so it rises to 0.3. Multiplier m = (target / r)^(1/ε), clipped to 0.6x to 1.5x of Rs 15 (Rs 9 to 22.5). Discounts withheld where recent occupancy is high. Evaluated in a constant-elasticity simulator. |
| Monitoring & Learning | `src/evtariff/monitor.py` | Daily loop over the test month: price from forecast and current belief, observe realised demand (with 10% metering noise; 10% of zone-hours get randomised ±10% price nudges used for learning), update the elasticity belief with a conjugate Gaussian update, log waiting-time proxy, response rate and pricing efficiency. Compared with a static agent that never learns. |

## Metrics (as defined in the brief)

* **Revenue Gain %** = (New − Old) / Old × 100, revenue = kWh × tariff, per zone-hour, summed.
* **Charger utilisation before / after**: mean and p95 (`mean_util_*`, `p95_util_*` columns).
* **Off-peak uplift**: change in kWh in zone-hours whose baseline utilisation is below 30%.
* **Average waiting-time reduction**: reduction in the *queue-length proxy* = piles × max(0, occupancy − 80%).
  This is a proxy for piles-equivalent of excess demand, not a measured waiting time in minutes.
* **Customer response rate** (demand-elasticity proxy): share of repriced zone-hours (price moved by more than 2%)
  where realised kWh moved in the direction demand theory predicts. It is noisy by construction because the forecast
  error is large relative to a 5 to 10% price effect.
* **Pricing efficiency score** = revenue per kWh (Rs).

## Results in detail

### Policy comparison (simulated, test month, price sensitivity −0.57, 30% of displaced demand re-appears off-peak)

| Policy | Revenue | Margin | kWh | Off-peak uplift | Queue proxy (reduction) | Rs / kWh |
|---|---|---|---|---|---|---|
| Fixed Rs 15 (baseline) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 15.00 |
| Historic time-of-use (rescaled) | −5.1% | −14.9% | +8.1% | +6.4% | −287.6% | 13.17 |
| Brief rule on absolute utilisation | −1.7% | −5.9% | +2.4% | +4.5% | −77.8% | 14.39 |
| Agent: surge only | +2.0% | +5.7% | −2.3% | −0.5% | +17.8% | 15.66 |
| Agent: discount only | −0.9% | −3.4% | +1.5% | +2.8% | −6.9% | 14.64 |
| **Agent: surge + discount** | **+1.3%** | **+2.4%** | −0.5% | **+3.0%** | **+5.7%** | **15.27** |

A positive "queue proxy" figure is a *reduction* of the queue proxy (an improvement).
Queue-proxy percentages sit on a small base: baseline congestion is rare (about 540 pile-hours of queue proxy in the
whole test month), so they swing widely. Read them together with the absolute levels in `policy_comparison.csv`.
The "historic time-of-use" row is the observed tariff schedule rescaled to a Rs 15 mean; it is a different pricing
design, not a recommendation either way.

### Price sensitivity (`elasticity_estimate.csv`)

Log kWh on log price with zone × hour-of-day and date fixed effects (clustered by zone, train + validation months
only): **−0.57 (95% CI −1.04 to −0.10)**. Without the date effects: −0.69. The price variation that identifies this is
small (residual price s.d. about 1.6%), so the estimate is imprecise and is treated as an assumption, not a finding.

### Monitoring & learning (`monitoring_summary.csv`)

| Starting belief → truth | Agent | Final belief | Revenue | Waiting-time proxy |
|---|---|---|---|---|
| −0.2 → −0.8 | static | −0.20 | +1.7% | −172.9% |
| −0.2 → −0.8 | learning | −0.90 | +0.6% | −38.1% |
| −0.5 → −0.5 | static | −0.50 | +1.5% | −19.7% |
| −0.5 → −0.5 | learning | −0.60 | +1.4% | −17.0% |
| −0.9 → −0.3 | static | −0.90 | +0.7% | +9.9% |
| −0.9 → −0.3 | learning | −0.39 | +3.1% | +8.8% |

Learning moves the belief to within about 0.1 of the truth in all three scenarios. It is worth most when the starting
belief is too elastic (revenue +3.1% vs +0.7%, congestion about the same). When the belief is too inelastic the static
agent over-surges, earns more revenue and congests badly; learning cuts the congestion from −173% to −38% but gives up
revenue. Learning is not free: 10% of zone-hours receive random ±10% price nudges so the update is unbiased, and that
exploration costs some congestion (note the slightly negative waiting proxy even with a correct prior). The
elasticities in this table are simulation settings: the loop shows the mechanism recovers them, not that Shenzhen
drivers respond this way. Waiting-time percentages are on a small baseline queue and swing widely.

### Robustness

`robustness_elasticity_shift.csv` re-runs the same agent (which still believes −0.57) in worlds with true elasticity
−0.1 to −0.8 and a demand-shifting share of 0 to 60%:

* Revenue gain stays between **+0.5% and +2.7%** in this grid, but beyond it (true elasticity −1.04, the CI edge, or −1.5) it falls to +0.3% and −0.3%, and the queue proxy gets 24 to 44% worse (`validation_pricing.csv`).
* Congestion reduction ranges from **+21% to −54%**. When demand is much more elastic than the agent believes
  (−0.8) and displaced demand re-appears off-peak, discounts pull in too much load and queues grow. This is the case
  for keeping the learning loop and the occupancy guard.
* `sensitivity_thresholds.csv` sweeps the surge / discount targets. A (0.7, 0.4) setting scores +3.4% revenue and
  +8.1% off-peak uplift, but it was found by searching the test month, so it is shown as a sensitivity only. **The
  headline uses the brief's 0.8 / 0.3, fixed in advance.**
* `sensitivity_guard.csv` sweeps the discount congestion cap on the test month for information only. The cap actually used (0.30) was chosen on the validation month (`validation_cap_choice.csv`), so the test numbers are not tuned on.

## Assumptions and limitations (please read)

* **Simulation, not experiment.** Demand response is an assumed constant-elasticity curve plus a demand-shifting
  share. No claim is made that drivers will behave this way.
* **Tariff currency.** Source prices are electricity + service price in CNY. They are rescaled so the six-month mean
  tariff equals the brief's Rs 15/kWh, and the electricity share becomes "energy cost" (about Rs 8.5/kWh). The
  absolute rupee level is therefore an assumption; relative changes are what the results show.
* **Revenue per session** cannot be computed from this data (no session records); revenue is computed per zone-hour as
  kWh × tariff.
* **Fleet vs public** is not labelled in UrbanEV. Zones are clustered by the shape of their weekday load profile into
  overnight-heavy / daytime-public / mixed-evening groups, a proxy that should not be read as a true user split.
* **ACN-Data was not used.** It needs a personal API token from Caltech. UrbanEV covers the temporal and spatial
  demand patterns; session-level behaviour (arrival, dwell time, requested energy) is out of scope.
* **Missing values.** None in the raw tables (0 NaN, 0 missing timestamps). Weather gaps are forward-filled for at most
  3 hours. Zero-volume hours (5.5%) are genuine idle hours and are kept. Utilisation and occupancy are clipped to [0, 1].
* **Weather** is the observed weather, standing in for a weather forecast the production system would use.
* **Holidays** are the Chinese public-holiday schedule hard-coded in `demand.py`.
* One city, six months, 275 zones. No external validity claim.

## Using it day to day (command line)

```bash
pip install .                                    # installs the `evtariff` command (Python 3.10+)
python scripts/download_data.py                  # 65 MB, only needed to train or to cut a demo input
evtariff train  --raw data/raw --out models/evtariff.joblib        # a few minutes; fits on Sep-Feb
evtariff sample --raw data/raw --end "2023-02-20 23:00" --out sample_history.csv   # demo input
evtariff forecast --model models/evtariff.joblib --input sample_history.csv \
                  --now "2023-02-21 00:20" --out forecast.csv
```

**Input** (`forecast --input`): a long CSV, one row per zone-hour, local time, at least 15 days of history ending at
the latest complete hour: `time, zone, volume, duration, occupancy` (kWh, charging hours, busy piles) and optionally
`T, U, nRAIN`. Zone ids and pile counts must be those in `inf.csv`.

**Output** (`forecast.csv`): for each zone and each of the next 24 hours: `util_pred`, `load_kwh_pred`,
`congestion_prob`, `rel_util_pred` (utilisation relative to the zone's own ceiling), `multiplier`,
`tariff_inr_per_kwh`, `action` (surge / discount / hold) and `data_quality` (ok / gaps / extreme / over_capacity / stuck_occupancy).

**Warnings and refusals** (printed to stderr; exit code 2 on refusal): too little history, missing columns, history
more than 24 h older than `--now` (refused unless `--allow-stale`; 3 h to 24 h only warns), unknown zones, duplicate or
negative rows, zones with more than 10% gaps, zones averaging 8x their normal load, capacity mismatches, zones whose piles all show occupied with zero kWh for a week (zone 890 in the demo input does exactly that), weather not
supplied (climatology is used), forecasts outside Sep to Feb (never seen in training), and dates after Feb 2023 (the
holiday calendar is hard-coded). Every run also prints the standing caveat that tariffs are simulation-based.
Model bundles are pickles: only load files you trained yourself.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download_data.py        # 65 MB, CC0, verifies sizes; safe to re-run after a network drop
python scripts/run_pipeline.py         # a few minutes (LightGBM); writes outputs/tables and caches data/processed
python scripts/validate.py             # honest validation: baselines, intervals, cap chosen on validation (about 8 min)
python scripts/make_figures.py         # figures 07 to 12 (01 to 06 are written by the pipeline's EDA step)
python scripts/build_deck.py           # outputs/EV_Dynamic_Tariff_Deck.pptx (7 slides, numbers read from the tables)
pytest tests -q                        # unit tests: pricing rules, simulator, learning loop, no-leakage, CLI and input checks
```

The notebook `notebooks/01_results_walkthrough.ipynb` reads the saved tables and figures and explains each stage.

## Repository layout

```
src/evtariff/   config, data, eda, demand, tariff, monitor, validate, service (forecast + warnings), cli
scripts/        download_data, run_pipeline, make_figures, build_deck
tests/          unit tests (multiplier bounds, congestion guard, simulator invariants, learning direction)
notebooks/      executed results walkthrough
outputs/tables  all result CSVs (policy comparison, robustness, monitoring, zone ranking, tariff schedule sample ...)
outputs/figures 12 figures
outputs/EV_Dynamic_Tariff_Deck.pptx
data/           raw data and caches are git-ignored; recreate with scripts/download_data.py
```

## Data and licences

* Data: **UrbanEV**, IntelligentSystemsLab, CC0 1.0. <https://github.com/IntelligentSystemsLab/UrbanEV>;
  Dataset paper: *UrbanEV: An Open Benchmark Dataset for Urban Electric Vehicle Charging Demand Prediction*,
  Scientific Data (2025). Not redistributed here.
* Code: MIT (`LICENSE`).
