---
id: "00790"
slug: solar-autumn-data-glitch-and-ens-model-change
title: >-
  Is the solar neural network's larger autumn under-forecast in the second year caused by a data
  fault at one farm, or by ECMWF's cycle 50r1 of 12 May 2026, which revised the cloud scheme?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - weather-products-and-blending
status: finished
kind: other
date: 2026-12-12
size: >-
  Anything else, light tier. (1) Stores private Parquet tables of per-farm monthly errors and of
  daily weather-model irradiance in the data folder only; fits no model and writes no predictions.
  (2) One design is defensible: re-score stored forecasts and compare the stored weather inputs
  with two past-weather products. (3) Spans code from experiments 745 and 788, whose inputs and
  scoring functions this folder imports. (4) Touches no serving path, no degradation rule, and no
  production package. Reviews: a fresh Opus review of the code (verdict file ending PASS or FAIL),
  an Opus review of the write-up against the printed facts, and a Sonnet prose review.
hypothesis: >-
  The growth of the autumn error between the first and second year (-5.74 points of capacity,
  experiment 788) is not caused by a data fault, and it lines up with ECMWF's IFS cycle 50r1
  (implemented 12 May 2026, with a revised convection and cloud-microphysics scheme), because the
  ensemble's irradiance, read against CAMS, became lower relative to the observed sky in the months
  after that date than in the same months a year earlier.
prediction: >-
  Written before the ensemble-against-CAMS comparison and the per-farm tables were computed.
  (1) Data fault: the change has the same sign in at least 5 of the 6 farms; dropping any one farm
  leaves the change between -4.5 and -7.0 points; the share of half-hours that the cleaning rule or
  a gap removes changes by under 3 points between the autumns at every farm; the clear-sky yield
  index (observed power per CAMS clear-sky irradiance on near-clear hours) changes by under 5% at
  every farm. (2) Model change: the mean daily difference between the ensemble's clear-sky index and
  CAMS's (K_ens minus K_CAMS, day-ahead rows) falls by 0.02 to 0.06 in the window from 12 May to
  31 October between the second year and the first year (S2), and does not fall between the first
  year and the year before (S1, the effect of cycle 49r1 of 12 November 2024). (3) A change-point
  scan on the seasonally differenced monthly series places the best split at May or June of the
  second year. (4) Predicted verdict: `supported` for a model-change link.
decision_rule: >-
  Written before the ensemble-against-CAMS comparison was run. Part 1 (data fault), rows and
  errors as in experiment 788 (daylight half-hours, 20-seed averaged median, refit age 0, points of
  capacity): a farm drives the change when dropping it moves D (the second-year minus first-year
  autumn error, mean of September and October) by more than half of |D|, or when the change has the
  same sign in fewer than 4 of the 6 farms; a data fault is also flagged when the share of
  half-hours without a cleaned reading changes by 10 points or more at a farm, or a farm's clear-sky
  yield index falls by 10% or more (the share and the index are reported as counts and ranges, with
  no farm label). Part 2 (model change): daily K_ens minus K_CAMS, for the ensemble's day-ahead
  rows (24 to 48 hours after the 00 UTC run), at each farm's cell, with K_CAMS the CAMS
  global horizontal irradiance over CAMS's clear-sky value, and the same against ERA5 up to
  2026-09-10
  (the last day of the ERA5 download). S2 is the mean over farms and days from 12 May to 31 October
  of the second year minus the same calendar window of the first year; S1 is the first year minus
  the year before it (inputs start 2024-04-01). Intervals resample 7-day blocks of days, 20,000
  times, at 95%. A seasonally differenced monthly series (month minus the same month a year
  earlier) is scanned for the single split of the 18 months from May of the first year that
  minimises the sum of squared errors. The model-change link holds when the interval of S2
  excludes zero on the negative side, S1 is under half of |S2|, and the best split is in May or June
  of the second year. The link is `refuted` when the interval of S2 includes zero. Any other case
  is `partly supported`. A data fault found in Part 1 changes the verdict to `partly supported` at
  best, with the fault named. The smallest gain worth porting is not applicable: nothing is changed.
benchmark: >-
  Experiment 788's printed facts (the error by month and D), the stored 20-seed forecasts of
  experiment 782's family N0 that it re-scored, and CAMS's hourly irradiance at the six farms.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  D and the leave-one-farm-out D (points of capacity); the per-farm sign count; the share of
  half-hours without a cleaned reading; the clear-sky yield index; S1 and S2 (change in K_ens minus
  K_CAMS, unitless); and the best change-point month.
verdict: refuted
best_arm: >-
  None. The experiment fits no arm. The second-year autumn error change (-5.74 points of capacity)
  has the same sign at all 6 farms, and the ensemble-against-CAMS irradiance contrast did not detectably
  step at ECMWF's cycle 50r1 (S2 -0.017, 95% interval -0.046 to +0.011).
headline: >-
  Neither candidate cause explains the larger second-autumn under-forecast. No single farm drives
  it: the change has the same sign at all 6 farms, and dropping any one farm leaves it between
  -6.42 and -4.92 points of capacity (-5.74 with all six). The ensemble irradiance did not step down
  at ECMWF's cycle 50r1 of 12 May 2026. Against CAMS the second-year window (12 May to 31 October)
  was 0.017 lower in ensemble-minus-CAMS clear-sky index than the first-year window (95% interval
  -0.046 to +0.011), and
  the best split of the monthly series fell in September of the first year, not May or June of the
  second.
lessons: >-
  The pre-registered rule returns `refuted` for the model-change link, and it flags a data fault
  only because one farm's share of half-hours without a cleaned reading changed by 19 points, which
  was a fall in missing data. October of the second year looks sunnier than the ensemble forecast
  (CAMS clear-sky index up 0.117 from the first year, the ensemble's up 0.031), but ERA5 gives a
  different answer for September (its record ends on 9 September), the two products disagree, and
  only one weather year was
  tested. The observed clear-sky yield index rose by 8.6% to 14.4% at every farm, which is
  unexplained. The weather-year reading is post hoc.
take_home_message: >-
  The solar forecast's larger autumn under-forecast in the second year is not caused by one bad
  farm, and it does not line up with ECMWF's May 2026 model upgrade. The six farms moved together,
  and the ensemble's sunshine forecast did not detectably drop at the upgrade. One remaining
  candidate is a sunnier second October than the weather forecasts expected, which two years of
  data cannot confirm.
advice:
  - >-
    Do not look for a single-farm or cleaning-rule cause of the solar autumn under-forecast: the
    change has the same sign at 6 of 6 farms and leaving any farm out moves it by at most 14% (Part
    1).
  - >-
    Do not attribute the second-year autumn error to ECMWF cycle 50r1 without a second source: the
    S2 interval against CAMS includes zero, and ERA5's S2 has the opposite sign with an interval
    that
    also includes zero (Part 2).
  - >-
    Compare forecast irradiance with an observed-sky product at the farms' cells for each autumn
    before any further model change, and use both CAMS and ERA5, because CAMS shows the second
    October clearer than the ensemble and
    ERA5 has no second October (figure 2).
  - >-
    Investigate why the near-clear-day yield index of every farm rose by 8.6% to 14.4% in the
    second autumn before reading small error changes as weather (yield index, Part 1).
production_status: not-for-production
adopted_in: none
---

**The larger second-autumn under-forecast has no single-farm cause, and the weather forecasts show no
detectable step at ECMWF's model upgrade.** We asked why the solar neural network's median forecast
(the middle value of 20 stored training seeds) under-forecast the output of 6 anonymised solar farms
by about 5.7 more points of stored effective capacity (percentage points of the farm's capacity)
in September and October of the second year than of the first. Two causes were open: a data fault at
one farm, and a change in the weather forecasts that feed the neural network. We re-scored the stored
forecasts farm by farm, counted each farm's missing or cleaned-away readings, and compared the stored
ECMWF ensemble sunshine forecasts with two records of the real sky: CAMS (Copernicus Atmosphere
Monitoring Service satellite estimates) and ERA5 (ECMWF's reanalysis of past weather). The
comparison ran before and after ECMWF's forecast-model upgrade, cycle 50r1, of 12 May 2026, which
revised the cloud scheme. The 5.7-point change has the same sign at every farm, and the ensemble's
clear-sky index did not detectably change against CAMS at the upgrade.

**Verdict: `refuted` for the model-change link, by the pre-registered rule.** The interval of S2
includes zero. S2 is the change in the ensemble's mean daily clear-sky index minus CAMS's, from the
first-year window of 12 May to 31 October to the same window of the second year. The best split of
the monthly series is not May or June of the second year, and the earlier contrast S1 is not under
half of |S2|. The rule also flags a data fault, and the section "Data bugs" says why that flag is
not evidence of a fault that explains the change.

**Units.** Errors are means over 6 farms and 20 stored seeds, in
points of the stored effective capacity, and no farm is named or labelled.

![Change in the ensemble's clear-sky index against CAMS and ERA5, by month](fig1_ensemble_bias_by_month.svg)

**The ensemble's irradiance bias did not step at cycle 50r1.** Against CAMS the monthly change
swings between -0.12 and +0.05 before the upgrade as well. Against ERA5 the second-year months
are mostly near zero, and the window-level S2 has the opposite sign to CAMS's, over a shorter
window. The 16-month ERA5
series has its best split before March of the second year, not May.

| Contrast (change in K_ens minus K_reference) | Against CAMS, 95% interval | Against ERA5, 95% interval |
|---|---|---|
| S2, 12 May to 31 October, second year minus first | -0.017 (-0.046 to +0.011) | +0.011 (-0.010 to +0.033) |
| S1, same window, first year minus the year before | -0.014 (-0.042 to +0.015) | -0.020 (-0.044 to +0.003) |
| S2, autumn months only | -0.039 (-0.092 to +0.012) | +0.064 (+0.031 to +0.179) |

The ERA5 rows end on 9 September, so its autumn-only row holds 9 days of September and no October.
Its interval rests on about two 7-day blocks and is unreliable.

![Autumn clear-sky index of the ensemble and CAMS](fig2_autumn_clear_sky_index.svg)

**October of the second year was clearer than the ensemble forecast, according to CAMS.** The
ensemble's mean clear-sky index rose by 0.031 between the two Octobers (0.604 to 0.635) while
CAMS's rose by 0.117 (0.554 to 0.671). ERA5 has no October of the second year. This is
descriptive, from one weather year and two products that disagree, and the reading was chosen after
the numbers were seen.

## Part 1: no farm drives the change

- **Same sign everywhere.** D, the second-year minus first-year autumn error (mean of September and
  October), is -5.74 points pooled. The change has the same sign at 6 of 6 farms, with farm values
  from -14.08 to -2.80.
- **Leave-one-out.** Dropping any one farm leaves D between -6.42 and -4.92. The largest relative
  move is 14%.
- **Missing readings.** The share of daylight half-hours without a cleaned reading ranges from 0
  and 65% (first autumn) and 0 and 46% (second autumn) across farms. The change of share ranges
  from -19.1 to +1.7 points. One farm moved by 10 points or more, and it moved down. No cleaning
  rule flagged any half-hour in either autumn.
- **Clear-sky yield index.** Observed power per CAMS clear-sky irradiance on near-clear days rose
  by 8.6% to 14.4% at every farm. No farm fell by 10% or more. The fewest near-clear days at any
  farm in one autumn is 3 days. The rise is unexplained.

## Prediction scorecard

- **Prediction 1 (no data fault) partly failed.** The sign count and leave-one-out held. The yield
  index changed by more than 5% at every farm (a rise), and at least one farm's missing share
  changed by
  more than 3 points (a fall).
- **Prediction 2 failed.** S2 was a fall of 0.017, smaller than the predicted 0.02 to 0.06, its
  interval includes zero, and S1 also fell (0.014), so S1 is not under half of |S2|.
- **Prediction 3 failed.** The best split was before month 9 of the first year.
- **Prediction 4 failed.** The predicted `supported` became `refuted`.

## Data bugs

- **No exact-zero readings and almost no night rows from April 2026.** The stored and cleaned
  power table changes character in April 2026. The analysis counts a zero reading as missing in
  both autumns so the two are comparable. Found by the Opus code review, after the share of missing
  readings looked wrong.
- **ERA5 ends on 9 September 2026.** The download holds 23 hours for 10 September, so 9 September
  is the last complete day and September of the second year has 9 ERA5 days. The ERA5 change-point
  scan therefore covers 16 months, not the 18 the plan states.
- **The yield index uses near-clear days, not hours.** The plan's wording said hours.
- **The missing-share flag fired on a fall.** The plan's absolute 10-point rule flagged one farm
  whose missing share fell by 19 points. The flag does not name a fault that grows the error.

## Checks

- **Median minus mean forecast:** not applicable; no model is fitted and the forecast is the
  stored 20-seed median of experiment 782.
- **Mean error beside the quantile score:** the experiment scores the error of the median only.
- **Audit triggers.** None fired. The result contradicts its prediction and the page records an
  explanation tested here (Part 1 and Part 2 above); the weather-year reading is untested.
- **Reviews.** Four Opus code-review rounds (three FAIL, then PASS at commit `cd5ea2a34`).

## Method

- **Architecture.** Nothing is fitted. The experiment re-scores the 20-seed forecasts that
  [experiment 788](../00788-solar-autumn-bias-decomposition/result.md) scored, from
  [experiment 782](../00782-solar-seasonal-bias-calendar-input-and-monthly-refits/result.md)'s
  family N0, and reads the ensemble `ghi_mean` inputs of
  [experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) arm C.
- **Weather inputs.** The ensemble rows are the 00 UTC runs and take the day-ahead lead of 24 to 48
  hours after the run, so each row carries only what was known at the forecast origin. CAMS hourly
  irradiance and clear-sky values come from the cached CAMS table with its extension to 31 October.
  ERA5 comes from the Open-Meteo download to 9 September 2026.
- **Training regime.** None. No hours of GPU or CPU model fitting were spent.
- **Measurement.** The error is `100 * (q50 / capacity - actual)` in points of stored effective
  capacity, over daylight half-hours with sun elevation of 5 degrees or more, refit age 0. K_ens,
  K_CAMS, and K_ERA5 are each a clear-sky index: the day's mean global horizontal irradiance from the
  ensemble, CAMS, or ERA5, divided by CAMS's clear-sky value for the same day. Intervals
  resample 7-day blocks 20,000 times at 95%. The change-point scan uses a seasonally differenced
  monthly series and one split that minimises the sum of squared errors.
- **ECMWF changes.** Cycle 49r1 (12 November 2024) and cycle 50r1 (12 May 2026) are from ECMWF's
  change log, paraphrased below.

**ECMWF's own change log** (read from
[Changes to the forecasting
system](https://confluence.ecmwf.int/display/FCST/Changes+to+the+forecasting+system),
[IFS Cycle 49r1](https://confluence.ecmwf.int/display/FCST/Implementation+of+IFS+Cycle+49r1), and
[IFS Cycle 50r1](https://confluence.ecmwf.int/display/FCST/Implementation+of+IFS+Cycle+50r1)) lists
two IFS cycles from January 2024 to November 2026. Cycle 49r1 was implemented on 12 November 2024
(a new stochastic perturbation scheme for the ensemble, and land-surface updates, with no change in
ensemble size or resolution). Cycle 50r1 was implemented on 12 May 2026 (a revised convection and
cloud-microphysics scheme, with total cloud cover forecasts improved by 1 to 2%, and a coupled
ocean model). The Artificial Intelligence Forecasting System (AIFS) of ECMWF changed on 25 February 2025,
1 July 2025, and 12 May 2026, and the stored inputs do not use them.

## Files

- `ml-experiments/00790-solar-autumn-data-glitch-and-ens-model-change/e00790_analysis.py`: Part 1
  and Part 2, the decision rule, and the private tables. Writes `facts.json`.
- `ml-experiments/00790-.../e00790_charts.py`: draws the two figures from `printed_facts.json`.
- `ml-experiments/00790-.../printed_facts.json`: a copy of `facts.json`, the numbers this page
  quotes.
- `ml-experiments/00788-solar-autumn-bias-decomposition/e00788_decompose.py`: scored rows, read by
  import (experiment 788's folder is on `PYTHONPATH` and in `pyproject.toml`'s `extra-paths`).
- `data/ml-experiments/00790-.../private/farm_change.parquet`: per-farm table under private labels;
  never committed.
- `data/ml-experiments/00790-.../reviews/`: the Opus verdict files; never committed.
