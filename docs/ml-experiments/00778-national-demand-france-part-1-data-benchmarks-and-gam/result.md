---
id: "00778"
slug: national-demand-france-part-1-data-benchmarks-and-gam
title: >-
  Given only what is known at 08:00 UTC on the day before, does a published additive model of French
  demand with a Kalman filter forecast the next day's national demand within 25% of RTE's error?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: the 2013 to 2023 backfill of demand and station
  temperature, the ECMWF ENS download for France (about 40 to 80 GB), the regional and national
  hourly tables, 12 monthly fits of a generalised additive model (GAM) with their Kalman filter
  states, the forecasts of every benchmark, and the scores, all private. (2) More than one
  defensible design: yes (the GAM's terms, the filter's noise settings, the debiasing window of
  RTE's forecast, the population weights of the ENS cells), so each choice is fixed in this plan.
  (3) Spans code whose callers cannot be named without searching: no; the code is new and reads
  the France study's data folder. A new fit, so the full review tier.
hypothesis: >-
  A GAM of the form that Obst, de Vilmarest, and Goude fitted to French demand, refitted monthly
  and re-weighted daily by a Kalman filter, forecasts the next French calendar day's hourly
  national demand with a mean absolute error (MAE) at most 1.25 times the MAE of RTE's day-ahead
  forecast, when the GAM reads only the ECMWF ENS forecast of two days before and the demand known
  at 08:00 UTC on the day before. The error is measured against ENTSO-E's actual load for France
  over the 12 development months, July 2025 to June 2026.
prediction: >-
  Written before any table is built. P1: RTE's day-ahead MAE is 1.0% to 1.6% of mean demand
  (0.5 to 0.8 GW). P2: the GAM with the filter (arm `GK`) has an MAE of 1.10 to 1.40 times RTE's.
  P3: the filter lowers the GAM's MAE by 3% to 10% (arm `GK` against the GAM without the filter,
  arm `G`). P4: the debiased RTE forecast's MAE is within 3% of RTE's. P5: the month-by-hour
  climatology's MAE is 4 to 8 times RTE's.
decision_rule: >-
  Two planned contrasts, each read through a 97.5% interval (Bonferroni across two) from 20,000
  resamples of 7-day blocks of target days. C1 is the per-row loss of `GK` minus 1.25 times the
  per-row loss of RTE's forecast, where a row's loss is its absolute error in MW. C2 is the MAE of
  `GK` minus the MAE of `G`. Supported: C1's upper bound is below zero. Refuted: C1's lower bound
  is above zero. Inconclusive: C1's interval contains zero. C2 is reported and sets no verdict.
  The 1.25 is the accuracy gate that the France study set for its own demand model; a GAM within
  the gate is a credible bar for the networks of experiments 779 to 781, and a GAM outside it says
  that the published method, without the inputs the papers had, falls well short of RTE.
benchmark: >-
  RTE's day-ahead forecast as published on ENTSO-E; the same forecast with its recent bias removed;
  a same-day-last-week forecast; and a month-by-hour climatology.
row_set_id: france_national_d1_08utc_hourly_2025_07_to_2026_06
metric: >-
  MAE of the point (median) forecast in MW against ENTSO-E's actual load for France, hourly, with
  the mean absolute percentage error (MAPE) and the MAE normalised by mean load beside it, sliced
  by season, cold days, winter weekdays, public holidays and bridge days, and the evening peak.
---

**This experiment is planned and has not run.** The series plan, with the data, the basis, the
origin time, and the folds shared by all four parts, is on the [national demand plan
page](../national-demand-france-plan.md).

**We will ask how close a published statistical method gets to RTE's day-ahead forecast of French
national demand, when the method is given only what a forecaster knows at 08:00 UTC on the day
before.** RTE (Réseau de Transport d'Électricité) runs France's high-voltage electricity network and
publishes a forecast of each hour's national demand on the day before. [Obst, de Vilmarest, and
Goude (2020)](https://arxiv.org/abs/2009.06527) built a generalised additive model (GAM) of French
demand and corrected it day by day with a Kalman filter. Their paper reports errors of about 1.3%
of demand, but their model read the measured temperature and all of the previous day's demand. This
experiment re-implements their model with weather forecasts and the demand known at the forecast's
issue time, and compares its error with RTE's on every hour of a year.

**The experiment also downloads the weather forecasts and builds the tables that experiments 779 to
781 read, and measures how small a difference between two forecasts these rows can resolve.**

## What the experiment does

1. **Finishes the backfill download** of 2013 to 2023 demand and station temperature, which the
   maintainer approved on 11 December 2026 and which is running, and runs the `data-validation`
   checklist on its output.
2. **Downloads ECMWF ENS from Dynamical** (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`, CC BY 4.0
   and ECMWF's terms of use): the 00:00 UTC runs from 15 October 2020, all 51 members, leads 0 to
   72 hours, the box over mainland France, and 8 variables (`temperature_2m`,
   `dew_point_temperature_2m`, `downward_short_wave_radiation_flux_surface`,
   `downward_long_wave_radiation_flux_surface`, `wind_u_10m`, `wind_v_10m`, `precipitation_surface`,
   and `temperature_925hpa`). The script checks free disk first, measures one run before the rest,
   writes each run to its own file, and follows the `data-download` skill. The maintainer's ruling
   that this download may run on the workstation is quoted in the script's README.
3. **Builds the population weights of the ENS cells.** Each of the 34,380 communes in the France
   study's commune table gives its population to the nearest ENS cell; a region's weight on a cell
   is the population of the region's communes in that cell over the region's population.
4. **Builds the hourly tables.** The national table holds ENTSO-E's actual load and RTE's
   day-ahead forecast from 2015, rebuilt from the raw files with the France study's corrections,
   with hours that ENTSO-E does not report or that the download filled dropped from scoring. The
   regional table holds éCO2mix consumption per region from 2013, with labels moved 30 minutes
   earlier and the clock-change duplicates removed. The weather table holds, for each series (France
   and the 12 regions), each origin, and each target hour: the population-weighted ENS mean and
   member spread of each variable, interpolated from 3-hourly leads to hours, and the measured
   temperature from the stations up to 06:00 UTC on the day before.
5. **Runs the look-ahead test**, which asserts row by row that every ENS value comes from the
   00:00 UTC run of two days before the target day or an older run, that every measured value is
   from 06:00 UTC on the day before or earlier, and prints one example row.
6. **Checks the Tempo announcement time** and records RTE's published time for announcing the next
   day's colour, with its source, and fetches the Tempo history before 2024.
7. **Fits the GAM and the filter, and scores every forecast.**

## The arms and the benchmarks

- **`G`, the GAM:** one GAM per hour of the French day, following equation 1 of Obst and
  co-authors: a level per day type and clock-change state, the day lag and the week lag of demand
  multiplied by a coefficient per day type, smooth effects of time, time of year, temperature, the
  temperatures smoothed with factors 0.95 and 0.99, and the smoothed daily minimum and maximum
  temperature. The temperature is the national population-weighted temperature. The day lag is the
  demand at 06:00 UTC on the day before, not the same hour of the day before, because the same hour
  is not known at the origin. The day types add French public holidays and bridge days. The
  splines are penalised least squares, fitted with NumPy. Each monthly refit trains on measured
  temperature from 2015 to the month's first day minus 3 days, as Obst and co-authors' GAM did, and
  forecasts from the ENS mean.
- **`GK`, the GAM with a Kalman filter:** `G`'s effects frozen and re-weighted every day by the
  "Kalman Dynamic" filter of Obst and co-authors' Algorithm 1, with the state noise chosen by their
  greedy likelihood search on the training rows. The filter updates on each day's demand once that
  demand is known, so the forecast for day D reads filter states updated up to 06:00 UTC on the
  day before.
- **RTE:** RTE's day-ahead forecast as published on ENTSO-E.
- **RTE debiased:** RTE's forecast minus, for each hour of the day, RTE's mean error over the 28
  days ending 2 days before the target day.
- **Last week:** the demand of the same hour 7 days before.
- **Climatology:** the mean demand of the same month and hour on weekdays or weekend days, from the
  fold's training rows, from `baseline_forecasters.climatology.ClimatologyForecaster`.

## Method (planned)

### Architecture

- **Inputs:** the national ENS temperature forecast from the run of two days before, measured
  temperature up to 2 hours before the origin, French public holidays, bridge days, day of the
  week, clock-change state, time of year, and two demand lags (06:00 UTC on the day before, and the
  same hour 7 days before the target).
- **Output:** one number per hour; the GAM is a point forecast, so its quantile score is not
  reported.

### Training regime

- **Folds:** 12 monthly refits, test months 2025-07 to 2026-06, training on every row before the
  month minus a 3-day embargo. The screen months of the series (2025-07, 2025-10, 2026-01, and
  2026-04) are reported as interim first.
- **Compute:** the ENS download takes about 4 hours at 600 Mbps, stop line 12 hours; the fits take
  under 1 CPU-hour, stop line 4 CPU-hours.

### Measurement

- **Rows:** every hour of every French calendar day in the 12 months where ENTSO-E's actual load,
  RTE's forecast, and every arm exist.
- **Interval:** 7-day blocks of target days, 20,000 resamples.
- **Power for the later parts:** the half-width of C2's interval, in MW and as a share of `GK`'s
  MAE, is printed as the smallest difference that experiments 779 to 781 can resolve.

## Files (planned)

- **`e00778_fetch_backfill.py`:** the 2013 to 2023 backfill of ENTSO-E load, éCO2mix consumption,
  and station temperature (written and reviewed; running).
- **`e00778_fetch_ens.py`:** the ENS download.
- **`e00778_tables.py`:** builds the cell weights and the national, regional, and weather tables.
- **`e00778_lookahead.py`:** the look-ahead test, reused by experiments 779 to 781.
- **`e00778_gam.py`:** fits `G` and runs the filter of `GK`.
- **`e00778_score.py` and `e00778_report.py`:** score every arm and print every number the page
  will quote.
- **Read:** the France study's folder, `data/studies/per_study/france_dec_2026_misses/`.
- **Written:** `data/ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/`.
