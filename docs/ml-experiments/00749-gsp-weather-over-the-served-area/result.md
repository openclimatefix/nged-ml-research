---
id: "00749"
slug: gsp-weather-over-the-served-area
title: >-
  Does the grid supply point neural network forecast better when it also reads the weather forecast
  averaged over the area each grid supply point serves?
theme: production-reference-and-best-guess
also_relevant_to:
  - weather-products-and-blending
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores area-weight tables, area-mean weather tables built from
  data already on disk (the ECMWF ENS archive and the ERA5 box of experiment 607), and 2 arms x 12
  folds x 10 seeds of fitted networks and forecasts; (2) more than one design could test the idea
  (extra columns beside the single cell, swapping the single cell for the area mean in the lag-time
  weather as well, or a control area away from the customers), and this experiment tests only the
  first, which the maintainer agreed in outline, with a same-column-count placebo control, so a null
  result covers only appended columns; (3) it spans experiment 740's import closure (the chain of
  experiment 669), whose callers cannot be named without searching; (4) it touches no serving path
  and no degradation rule; (5) it changes no contract. Opus plan review, Opus code review, a second
  Opus review of the fixed code, a smoke test, an Opus review of the write-up against the printed
  report, an Opus prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 740's arm R, the lag-enabled mixture-density neural network for the 2 grid supply
  points (GSPs), reads the ECMWF ENS weather forecast at one cell: the H3 resolution-5 cell holding
  the GSP's own map point. That point lies outside the GSP's region in NESO's GSP boundary map, about
  26 km from the region's centre at Walpole (series 27) and 16 km at Bicker Fen (series 28), and
  outside the Primaries each GSP feeds. Appending three columns to the network's trailing-weather
  block (B1), holding the ENS mean shortwave irradiance, temperature, and wind speed averaged over
  the NESO region, lowers the network's CRPS at the GSPs, most at midday. The experiment does not
  test why: a gain could come from where the customers are or from smoothing the ENS over a larger
  area.
prediction: >-
  Written before any fit. Arm A (area-mean columns) has a lower CRPS over NGED's 13 delivery levels
  than arm P (placebo columns, same count), by at least 0.10 points of capacity pooled over both
  GSPs, and at each GSP. Outside the verdict, the gain is larger in the 09:00 to 15:00 UTC valid-
  time band than over the whole day, and at series 28 arm A moves the share of readings below the
  median toward 50% and shrinks the midday mean error of the median (experiment 748 found 54.7%
  below the median and a midday median that is too high). The prediction can fail: the NESO regions
  cover about 1,830 to 1,960 square km against about 250 square km for one ENS cell, the region may
  span only a few distinct ENS grid points, and the weather 16 to 26 km away may be close enough.
decision_rule: >-
  Threshold 0.10 points of CRPS (about 1% of arm R's CRPS at either GSP), because the change adds a
  pipeline step to production: an area-weight table per GSP and three area-mean columns built from
  ENS cells production already ingests. Pre-fit stop rule: if the served area's ENS weights fall on
  the same 0.25-degree source points as the home cell, or the correlation of area-mean and home-cell
  midday (09:00 to 15:00 UTC) ENS shortwave exceeds 0.995 at both GSPs, stop before fitting and
  report the descriptive check. Primary contrast C0: arm A minus arm P, CRPS over the 13 delivery
  levels averaged over the two GSPs with equal weight, all 12 folds, all leads, 10 seeds per arm
  paired by seed (seed s gives both arms the same initial weights and batch order). Interval: two-
  sided 95% paired month-block bootstrap over the 12 monthly blocks from `studies.bootstrap`, on the
  mean over the 10 seed pairs. Secondary contrasts C1 (series 28, Bicker Fen, D1) and C2 (series 27,
  Walpole, D6), the same at 97.5% (Bonferroni over 2). Seed rule: A beats P in at least 8 of the 10
  seed pairs on C0. Map: supported if C0's interval lies wholly below zero, its point estimate is at
  most -0.10, the seed rule holds, and neither C1 nor C2 has an interval wholly above zero; partly
  supported if C0 meets those conditions except that C1 or C2 has an interval wholly above zero (a
  loss at one GSP), which also triggers an audit; small gain if C0's interval lies wholly below zero
  and the seed rule holds but the point estimate is above -0.10; not supported if C0's interval lies
  inside plus or minus 0.10; refuted if C0's interval lies wholly above zero; inconclusive
  otherwise. Placebo check (audit trigger 5): arm P minus experiment 740's stored arm R seeds 0 and
  1 should move CRPS by no more than the half-width of its own paired interval. The midday
  contrasts, contrasts by lead day, the share of readings below the median, and the mean error of
  the median in MW at series 28 are reported and are not in the verdict.
benchmark: >-
  Arm P, the same-column-count placebo: arm R's recipe plus three columns holding the home cell's
  shortwave, temperature, and wind speed built by the same code path as arm A's columns with weight
  1 on the home cell (ENS in fine-tuning and testing, ERA5 in pre-training), refitted on the same
  folds and seeds. References: experiment 740's stored arm R forecasts (seeds 0 and 1), month-by-
  half-hour climatology, and the production manual heuristic, as stored by experiment 740.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (D6 384.3 MW, D1 170.9 MW), as 2 times the mean pinball
  loss over NGED's 13 delivery quantile levels; the normalised MAE of the median (percent of
  capacity); the MAE and mean error of the median in MW; the share of readings below the median;
  q05 to q95 coverage; and q01, q05, q95, and q99 coverage and pinball loss, by series, arm, lead
  day, valid-time band, and month.
protocol: none
date: 2026-12-04
verdict: not supported
best_arm: >-
  None. No network was fitted: the stop rule written before the run fired, because the ENS
  weather averaged over each GSP's NESO region was almost identical to the weather at the GSP's own
  cell.
headline: >-
  Midday ENS shortwave averaged over the NESO region correlated 0.9995 with the home cell at
  Bicker Fen (series 28) and 0.9991 at Walpole (series 27), above the pre-registered 0.995 stop
  limit, so arms A and P were not fitted. Post hoc, after removing the month-by-half-hour cycle,
  the correlation was still 0.995 to 0.999 at every lead, and the area mean tracked PV_Live's solar
  anomaly no better than the home cell (0.800 against 0.798 at Bicker Fen, 0.801 against 0.791 at
  Walpole, on lead day 0). Interim, with PV_Live values known only after the event: arm R's midday
  error moved by -0.75 MW (95% interval -0.91 to -0.62) at Bicker Fen and -1.61 MW (-1.82 to -1.39)
  at Walpole per MW of unusual solar output, before 2026-07-01.
lessons: >-
  The ECMWF ENS shortwave field is too smooth for an average over a GSP's region of about 1,900
  square km to differ from the cell over the GSP's map point 16 to 26 km away, so moving the ENS
  sample point or averaging it cannot add information at this scale. Arm R nevertheless misses a
  large share of day-to-day changes in embedded solar output, about half at Bicker Fen on lead day
  0 and nearly all of it beyond day 6, so the limit is the skill of the ENS sunshine forecast, not
  where it is sampled. The anomaly regression cannot explain experiment 748's month-long offsets,
  because the anomaly averages to zero within each month.
take_home_message: >-
  Averaging the ECMWF ensemble weather forecast over the whole area a grid supply point serves gives
  almost exactly the same numbers as the single cell the grid supply point forecast already reads,
  so the experiment stopped before training any network. The grid supply point forecast does miss
  much of the day-to-day swing in embedded solar output, but the cause is the weather forecast's
  skill, so a sharper weather product or a live solar estimate is the next idea to test.
advice:
  - >-
    Do not average the ECMWF ENS over a GSP's area to sharpen the weather input: over regions of
    about 1,900 square km the midday shortwave anomaly correlated 0.995 to 0.999 with the GSP's own
    cell (post hoc check).
  - >-
    State a similarity stop rule on anomalies with the daily and seasonal cycle removed, not on raw
    values, which carry the cycle and overstate how alike two weather series are (stop rule).
  - >-
    Expect the GSP network's midday error to follow unusual solar output: about -0.75 MW per MW at
    Bicker Fen and -1.6 MW per MW at Walpole, steeper at long leads, on ex-post PV_Live estimates
    (Part B).
  - >-
    Map a GSP to PV_Live or NESO regions by name (BICF_1 is PV_Live gsp_id 24, WALP_B is 298): the
    GSP's own map point lies outside its region at both GSPs (Part B and descriptive check).
production_status: not-for-production
adopted_in: none
---

**Take-home.** Averaging the ECMWF ensemble weather forecast (ENS) over the whole area each grid
supply point serves gives almost the same numbers as the single cell the forecast already reads, so
the experiment stopped before training any neural network. The grid supply point forecast does miss
much of the day-to-day swing in embedded solar output, about half of it at Bicker Fen on the first
forecast day. The limit is the skill of the weather forecast, not where it is sampled. The verdict
is "not supported".

**We asked whether the grid supply point (GSP) neural network forecasts better when it can see the
weather where its customers are.** The network ([experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)'s arm R) forecasts the power flow
at two GSPs, the substations where the transmission grid feeds NGED's distribution network: Bicker
Fen 132kV (series 28) and Walpole 132kV (series 27). It reads the ENS at one cell, the one over the
GSP's map point, and that point lies outside the region the GSP serves at both GSPs. We built the
ENS averaged over each GSP's region in NESO's boundary map, and planned to train the network with
and without those averages. The plan included a rule, written before any training: stop if the
averaged sunshine forecast is nearly identical to the single cell's.

**The rule fired.** The averaged midday sunshine forecast moved almost exactly with the single
cell's at both GSPs, even after removing the daily and seasonal cycles. A second, read-only part of
the experiment compared arm R's stored forecasts with Sheffield Solar's PV_Live estimates of solar
output in each GSP's region. When solar output was higher than usual for the month and time of day,
arm R's median forecast was too high by about three quarters of the extra output at Bicker Fen, and
by more than the extra output at Walpole.

## Verdict

**Not supported: the stop rule, written before the run, fired before any network was trained.**
The rule stopped the experiment if the correlation between area-mean and home-cell midday (09:00 to
15:00 UTC) ENS shortwave exceeded 0.995 at both GSPs. The correlation was 0.9995 at Bicker Fen and
0.9991 at Walpole, over 944 daily runs. The two regions draw on 22 and 20 distinct 0.25-degree ENS
grid points, so the similarity does not come from a shared grid point. Arms A and P (planned below)
were not fitted, and no CRPS contrast exists.

| | Bicker Fen (series 28) | Walpole (series 27) |
|---|---|---|
| NESO region (area) | `BICF_1` (1,831 square km) | `WALP_B` (1,976 square km) |
| Region centre to GSP map point | 16 km | 26 km |
| Distinct ENS grid points in the region | 22 | 20 |
| Midday ENS correlation with home cell: shortwave, temperature, wind | 0.9995, 0.9995, 0.995 | 0.9991, 0.9995, 0.994 |
| Midday shortwave root-mean-square gap | 6.7 W per square metre | 8.8 W per square metre |

**Post hoc, the similarity survives removing the cycles.** The raw correlation carries the daily
and seasonal cycle, which overstates how alike the two series are. A check written after the rule
fired removes each GSP's month-by-half-hour mean. On origins from 2025-11 to valid times before
2026-07-01, the anomaly correlation was 0.995 to 0.999 at every lead day, and the root-mean-square
gap was 4 to 13 W per square metre against an anomaly standard deviation of 60 to 115. Against
PV_Live's solar anomaly on lead day 0, the area mean correlated 0.800 and the home cell 0.798 at
Bicker Fen; at Walpole, 0.801 and 0.791. The rule was not loosened.

![Area-mean against home-cell midday shortwave anomaly](area_vs_home_shortwave.svg)

![Example days of area-mean and home-cell shortwave](area_vs_home_example_days.svg)

![The NESO regions, the Primaries' areas, the ENS cells, and each GSP's map point](served_area_map.svg)

## Part B: arm R misses much of the day-to-day swing in solar output

**Interim, using PV_Live values known only after the event.** The error is the reading minus arm
R's median forecast in MW, on half-hours ending 09:00 to 15:30 UTC, both seeds. The PV anomaly is
PV_Live's output minus its month-by-half-hour mean, in MW. A slope of -1 means the forecast misses
the extra solar output one for one. Intervals are 95%, resampling whole months.

| Valid times before 2026-07-01 | Bicker Fen (series 28) | Walpole (series 27) |
|---|---|---|
| Midday mean error | -24.8 MW | +20.7 MW |
| Slope on PV anomaly | -0.75 (-0.91 to -0.62) | -1.61 (-1.82 to -1.39) |
| R² on PV anomaly (range by month) | 0.19 (0.04 to 0.36) | 0.11 (0.04 to 0.41) |
| Slope on PV output within each half-hour of day | -0.38 (-0.63 to -0.16) | -0.89 (-1.54 to -0.40) |
| Slope on PV anomaly, lead day 0 and lead day 13 | -0.53 and -0.88 | -0.98 and -2.03 |

**The miss grows with lead time.** At Bicker Fen the forecast misses about half of an unusual
solar swing on lead day 0 and nearly all of it by day 13, as the ENS loses the ability to foresee
cloud. Walpole's slope steeper than -1 means its reading falls by more than PV_Live's extra output:
either PV_Live undercounts solar in `WALP_B`, or sunny days also lower demand there, and this
diagnostic cannot tell which. The PV anomaly averages to zero within each month, so it cannot
explain the month-long offsets of [experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md), whose monthly midday
errors at Bicker Fen this part reproduces exactly for 2025-11 to 2026-09.

![Bicker Fen midday error against PV anomaly](pvlive_error_vs_anomaly_series_28.svg)

![Walpole midday error against PV anomaly](pvlive_error_vs_anomaly_series_27.svg)

**Whether PV_Live is known at a forecast origin is open.** The fetched table holds only the latest
revision of each estimate. PV_Live's publication lag and revision size were not checked, and an
input experiment would need the initial estimates.

**What the next experiment could answer.** Two directions follow from these results, neither
agreed: a weather product with finer resolution than the ENS (ICON-D2 or the Met Office UKV) at
short leads, and PV_Live's near-real-time estimate as a lag input, if its publication lag allows.

## Checks

- **Median minus mean forecast, per site:** no new forecasts were made; arm R's median sits 6.4 MW
  above its mean at Bicker Fen (experiment 748).
- **Error of the median beside each quantile-score contrast:** no CRPS contrast exists; Part B
  reports only errors of the median.
- **Triggers:** none fired. Trigger 2 (a result against its prediction) does not apply, because the
  stop came from a pre-registered rule and its explanation, the smoothness of the ENS field, was
  tested by the post hoc check above.
- **Known answers:** with weight 1 on the home cell, the area code reproduced experiment 633's ENS
  summaries and the pre-training ERA5 features with a gap of 0.0.
- **Time alignment:** PV_Live's time stamp and the reading's `valid_time` both mark the end of the
  half-hour; the data agree, though weakly at Walpole (the correlation at a one-half-hour shift was
  within 0.0014 of the unshifted correlation).
- **Not shown:** example forecasts and training-loss plots, because no network was trained.

## Method

**Architecture (planned, not run).**

- Arm A was experiment 740's arm R (the lag-enabled mixture-density neural network, shared by both
  GSPs) plus three columns appended to its 14-column trailing-weather block (B1): ENS mean
  shortwave irradiance, 2-metre temperature, and 10-metre wind speed, averaged over the GSP's NESO
  region.
- Arm P had the same three columns at the home cell, built by the same code with weight 1, so both
  arms had the same column count and parameter shapes.
- Every ENS value came from the 00:00 UTC run of the origin day, 9 hours before the native 09:00
  UTC origin; a test refuses a run issued after the origin.

**Training regime (planned, not run).**

- Monthly refits for 2025-11 to 2026-10 on arm R's recipe, 10 seeds per arm, pre-training on ERA5
  averaged the same way, fine-tuning and testing on ENS.
- No GPU time was used.

**Measurement.**

- **Served area:** NESO's GSP Regions 20260209 (NESO Open Data Licence), `BICF_1` for series 28
  and `WALP_B` for series 27, each holding 99.8% of the union of the areas of the Primaries that
  GSP feeds (700 and 635 square km). Of the 13 EHV and HV customers fed directly from the two GSPs, 12
  lie inside their NESO region and one lies 1 km outside it.
- **Weights:** each ENS H3 resolution-5 cell weighted by its share of the region's H3
  resolution-9 cells; each ERA5 0.25-degree point by the share of resolution-9 centroids nearest to
  it; weights sum to 1.
- **Stop rule:** the correlation of raw midday area-mean and home-cell ENS shortwave over all 944
  runs from 2024-04-01 to 2026-10-31, at a limit of 0.995 at both GSPs.
- **Part B:** experiment 740's stored arm R forecasts, seeds 0 and 1, the 12 monthly folds of the
  backtest year to 2026-10-31; PV_Live's regional estimates (gsp_id 24 for `BICF_1`, 298 for
  `WALP_B`) from 2024-01 to 2026-11, load factor on PV_Live's `capacity_mwp`; ordinary least
  squares of the error on each regressor; month-block bootstrap from `studies.bootstrap`.

## Files

- `ml-experiments/00749-gsp-weather-over-the-served-area/e00749_common.py`: constants, review-gate
  markers, and the hook that points experiment 740's code at this experiment.
- `e00749_area.py`: builds the region weights and the area-mean and home-cell ENS and ERA5 tables;
  run once.
- `e00749_describe.py`: the descriptive check, the stop rule, and `served_area_map.svg`.
- `e00749_posthoc_anomaly.py`: the post hoc anomaly correlations.
- `e00749_stop_figures.py`: `area_vs_home_shortwave.svg` and `area_vs_home_example_days.svg`.
- `e00749_fetch_pvlive.py`: fetches the PV_Live estimates, one cached file per region and quarter.
- `e00749_pvlive_diagnostic.py`: Part B's regressions and figures.
- `e00749_lookup.py`, `e00749_fit.py`, `e00749_score.py`, `e00749_report.py`,
  `e00749_figures.py`, `gpu.sh`, `run_all.sh`, `test_e00749_guards.py`: the fit, scoring, and
  report chain for arms A and P, with its tests; the tests ran and passed, the fits did not run.
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/neso/`: NESO's GSP region files
  (read; private copy).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/inputs/`: the weights and the
  area-mean and home-cell tables (written).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/describe/`: `describe.json` and
  `posthoc_anomaly.parquet` (written).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/pvlive/`: the PV_Live estimates
  (written).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/pvlive_diag/`: Part B's tables and
  run log (written).
- `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/arm_R/`: arm R's stored
  forecasts and readings (read).
