---
id: "00793"
slug: national-demand-gb-part-1-data-benchmarks-and-gam
title: >-
  Given only what is known at 09:00 UTC on the day before, does a published additive model of
  Great Britain's national demand with a Kalman filter forecast the next day's demand within 25% of
  NESO's day-ahead error?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: Elexon's initial national demand outturn
  (INDO) from March 2016, every issue of NESO's National Demand Forecast (NDF) from mid-2021,
  every settlement run of Elexon's regional demand (AGV), NESO's historic demand data from 2001,
  NESO's archive of embedded solar and wind forecasts from 2019, the census population of every
  output area, the GSP group outlines, the bank holidays, the ECMWF ENS 925 hPa temperature for
  Great Britain (34 to 76 GB of transfer, about 6 to 8 GB stored on `/mnt/data`), the population
  weights on the ENS cells and on the ERA5 grid, the national and regional hourly tables, 41
  monthly fits of a generalised additive model (GAM) with its Kalman filter at each of 3 origins,
  the benchmarks' forecasts, and the scores, all private. (2) More than one defensible design: yes
  (the origins, the GAM's terms, the filter's noise settings, NESO's debiasing window, the
  correction of ENS to ERA5, the population weights, the settlement-run rules), so each choice is
  fixed by the series plan and by this page. (3) Spans code whose callers cannot be named without
  searching: no; the code is new and imports the reviewed code of experiments 778 and 779 without
  editing it. A new fit, so the full review tier, with an Opus code review before any real run.
hypothesis: >-
  A GAM of the form that Obst, de Vilmarest, and Goude fitted to French demand, with a smooth term
  in short-wave radiation multiplied by NESO's embedded solar capacity added for Great Britain,
  refitted monthly on ERA5 temperature and re-weighted daily by a Kalman filter, forecasts the next
  British calendar day's hourly national demand with a mean absolute error (MAE) at most 1.25 times
  the MAE of NESO's day-ahead National Demand Forecast, when both read only what was published by
  09:00 UTC on the day before. The error is measured against Elexon's initial national demand
  outturn (INDO) over the 41 development months, January 2023 to May 2026.
prediction: >-
  Written before any table is built. P0: the GAM code of this experiment, run with experiment 778's
  French terms on experiment 778's positive-control fold, reproduces 778's stored positive-control
  mean absolute percentage errors (MAPE: 1.565% without the filter, 1.544% with it) to 0.001
  percentage points, as a regression test of the per-country terms. P1: NESO's NDF at 09:00 UTC has
  an hourly MAE of 550 to 800 MW. P2: the GAM with the filter (arm `GK`) has an MAE of 1.05 to 1.30
  times NESO's, so C1 is supported or inconclusive. P3: the filter lowers the GAM's MAE by 5% to 15%
  (`GK` against the GAM without the filter, arm `G`). P4: the debiased NESO forecast's MAE is
  within 3% of NESO's. P5: the month-by-hour climatology's MAE is 3 to 8 times NESO's. A ratio
  outside 1.05 to 1.30 in P2 falsifies the main prediction.
decision_rule: >-
  Two planned contrasts, each read through a 97.5% interval (Bonferroni across two) from 20,000
  resamples of whole calendar months of target days through
  `studies.bootstrap.bootstrap_difference_at_level`, with a t-test over the 41 monthly differences
  that must agree in sign at the same level for a gain. C1 is the per-row absolute error of `GK`
  minus 1.25 times the per-row absolute error of NESO's NDF at 09:00 UTC. C2 is the per-row
  absolute error of `GK` minus that of `G`. Supported: C1's upper bound is below zero and the
  t-test agrees. Refuted: C1's lower bound is above zero. Inconclusive: neither. The verdict is
  C1's; C2 is read by the same rule with a threshold of zero and sets no verdict. If P0 misses by
  more than 0.001 points, the GAM code is suspect and the verdict is invalid until the miss is
  explained. The 1.25 is the gate of experiment 778, so that the French and British GAMs are judged
  alike: a GAM within the gate is a credible bar for the K1 neural network of GB part 2, and a
  refuted GAM still serves as that bar's lower rung.
benchmark: >-
  NESO's National Demand Forecast, the newest issue published by each origin; the same forecast
  with its mean error of the previous 28 days at each local hour removed; the same hour 7 days
  before; and a month-by-hour climatology.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the point (median) forecast in MW against INDO, hourly (each the mean of the hour's two
  half-hours), with the MAPE and the MAE normalised by mean demand beside it, sliced by season, the
  coldest tenth of days, days below 0 °C, winter weekdays, bank holidays, the Christmas period, the
  evening peak (17:00 local time), and the sunniest tenth of summer middays.
---

**This page is the plan of GB part 1 of the [GB national demand series](../national-demand-gb-plan.md),
written before any table is built.** We ask how close a published statistical method gets to the
day-ahead forecast of Great Britain's national electricity demand that the National Energy System
Operator (NESO) publishes, when the method is given only what a forecaster knows at 09:00 UTC on the
day before. [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527) built a
generalised additive model (GAM) of French demand: a sum of smooth curves in temperature, time of
year, and past demand, which a Kalman filter re-weights each day to follow the latest demand. [De
Vilmarest, Browell, Fasiolo, Goude, and Wintenberger (2024)](https://arxiv.org/abs/2301.10090)
applied adaptive GAMs of the same family to the net load of Great Britain's 14 regions. [Experiment
778 (France: data, benchmarks, GAM)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)
re-implemented the French model, and this experiment reuses that code with one British change: a
smooth term in sunshine multiplied by the solar capacity inside the distribution networks, because
that solar output lowers national demand at midday by up to 16 GW.

**GB part 1 also builds every table that GB parts 2 to 4 read.** The tables hold the national demand
as Elexon first publishes it, every issue of NESO's forecast, the demand of the 14 Grid Supply Point
(GSP) groups with the settlement run each value came from, the weather forecast of the European
Centre for Medium-Range Weather Forecasts (ECMWF) averaged over each group by population, and NESO's
estimate of the solar and wind capacity inside the distribution networks as known on each day. We
thank NESO and Elexon for publishing the data this experiment rests on.

## Plan

### What is forecast and when

- **Target:** national demand (ND) as NESO measures it in real time, published by Elexon as the
  initial national demand outturn (INDO). INDO is never revised, so the target carries no
  information that a forecaster at the origin lacked.
- **Rows:** one row per local hour of each British calendar day, each the mean of the hour's two
  half-hours, so a day holds 24 rows, or 23 and 25 on the days the clocks change. A row is scored
  where both half-hours exist in INDO and in NESO's forecast at the 09:00 UTC origin.
- **Origins:** 09:00 UTC on the day before (the headline, every arm); 12:00 UTC on the day before
  (the GAM and the benchmarks, a second row-set id); and 08:00 UTC on the day before (the GAM only,
  for comparison with France's headline origin).
- **Development window:** the 41 months from January 2023 to May 2026, one fold per month. The
  months from June 2026 onwards are sealed, and every script refuses them without `--sealed`.
- **Training cutoffs:** a fold's demand targets end at 00:00 UTC 3 days before its first day; every
  row fed by ERA5 ends 7 days before its first day; the ENS correction reads ERA5 valid at least 8
  days before each target day; NESO's debiasing window ends 2 days before each target day.

### Arms and benchmarks

- **`GK`:** the GAM with the Kalman filter. One GAM per local hour, with the terms of experiment
  778 (day type by clock state, the day lag by day type, the week lag, and smooths in the time
  trend, the time of year, the trend by temperature, two smoothed temperatures, and the smoothed
  daily minimum and maximum) plus a smooth in hourly short-wave radiation times NESO's embedded
  solar capacity in GW. The day types are the 7 weekdays and a bank holiday of England and Wales.
  The GAM trains on the population-weighted ERA5 temperature and short-wave radiation of Great
  Britain from 1 April 2016, and forecasts from the ECMWF ENS ensemble mean corrected to ERA5's
  level at each UTC hour.
- **`G`:** the same GAM without the filter.
- **`GK-era5`:** a check, not an arm. `GK` given ERA5 in place of ENS on the target days, which
  bounds how much of the GAM's error comes from the weather forecast.
- **NESO's NDF:** the newest half-hourly value published by the origin, averaged to hours. A
  sensitivity row scores every 09:00 UTC forecast against NESO's newest issue by 09:30 UTC.
- **Debiased NESO:** the NDF minus its mean error (forecast minus INDO) at the same local hour over
  the 28 local days ending 2 days before the target day.
- **Last week:** INDO at the same local hour 7 local days before, else 14.
- **Climatology:** the mean INDO of the same month, local hour, and weekday or weekend over the
  fold's training rows.
- **Regional benchmarks:** the last week and the climatology of each GSP group, scored on the SF
  settlement run, on R3 where it exists, and on the rows whose estimated share is under 5%.

### Contrasts and verdict mapping

| Contrast | Difference | Threshold | Reads the verdict |
|---|---|---|---|
| C1 | `GK` minus 1.25 times NESO's NDF, 09:00 UTC | 1.25 times NESO | Yes |
| C2 | `GK` minus `G`, 09:00 UTC | Zero | No |

Both are read through 97.5% intervals over 20,000 month resamples, with a t-test over the 41 monthly
differences. Supported: the upper bound is below zero and the t-test agrees. Refuted: the lower
bound is above zero. Inconclusive: neither. Two sensitivity analyses are reported beside each
contrast and change no verdict: resampling months within each season, and resampling moving blocks
of 3 consecutive months. The page prints the paired 95% interval half-widths of every unlike pair,
for GB parts 2 to 4.

### Predictions

| Prediction | Range |
|---|---|
| P0: the per-country GAM code on experiment 778's positive control | 1.565% and 1.544% MAPE, ±0.001 points |
| P1: NESO's NDF at 09:00 UTC, hourly MAE | 550 to 800 MW |
| P2: `GK`'s MAE over NESO's | 1.05 to 1.30 |
| P3: the filter's gain over `G` | 5% to 15% |
| P4: the debiased NESO forecast against NESO | within 3% |
| P5: climatology's MAE over NESO's | 3 to 8 |

### Look-ahead rules, each asserted row by row by a test

- **INDO:** each lag's `publish_time` is at or before the origin.
- **NESO's NDF:** each issue's `publish_time` is at or before the origin.
- **NESO's embedded capacity:** each issue's forecast time, in UTC, is at or before the origin.
- **ENS:** each run read was committed to Dynamical's store by the origin, else the previous run is
  read; each run is at or before the origin's permitted run.
- **Regional inputs:** each value comes from a settlement run published (2 days after its
  `flow_run_date`) before the origin; regional training targets from a run published before the
  fold's training cutoff.
- **ERA5:** each value in a training row is valid at least 7 days before the fold's first day, and
  each value in the ENS correction at least 8 days before the target day.
- **Declared exceptions:** the fixed PV_Live group shares of 1 January 2020, and NESO's capacity as
  stated today in its historic demand data, read only for rows before the first issue of NESO's
  embedded forecast archive.

### Standing practices

The experiment follows the `ml-experiment` skill's standing practices, with the five departures of
the series plan (no `substation_zero` cleaning or D15 and D18 cut, no avoidable-curtailment cost, a
winter week and a summer week in place of the 14-day plot, no synthetic-world gallery, no load-shift
scenarios). The GAM is closed-form with a likelihood search, so no loss curve is drawn. Every fit is
saved, the code passes `ty check` with no suppression, and each phase checks its review marker.

### Compute

CPU only: about 34 to 76 GB of transfer for the 925 hPa temperature and under 5 GB for the other
sources; about 10 GB stored; about 4 CPU-hours to reduce the 2,249 ENS runs of the production table
to hourly group means, and under 4 CPU-hours of GAM fitting (41 folds at 3 origins). The stop line is
100 GB of transfer and 10 GB stored for the 925 hPa download, and 8 CPU-hours for the fits.
