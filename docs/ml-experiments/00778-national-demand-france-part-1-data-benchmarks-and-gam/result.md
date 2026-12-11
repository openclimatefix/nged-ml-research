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
  weather, the 2015 to 2023 Tempo and school-holiday calendars, the ECMWF ENS download for France
  (about 40 to 80 GB), the regional and national hourly tables, a positive control, 48 monthly fits
  of a generalised additive model (GAM) with their Kalman filter states (24 folds, 2 origins), the
  forecasts of every benchmark, and the scores, all private. (2) More than one defensible design:
  yes (the GAM's terms, the filter's noise settings, the debiasing window of RTE's forecast, the
  population weights of the ENS cells, the correction of ENS to the stations), so each choice is
  fixed in this plan. (3) Spans code whose callers cannot be named without searching: no; the code
  is new and reads the France study's data folder. A new fit, so the full review tier.
hypothesis: >-
  A GAM of the form that Obst, de Vilmarest, and Goude fitted to French demand, refitted monthly
  and re-weighted daily by a Kalman filter, forecasts the next French calendar day's hourly
  national demand with a mean absolute error (MAE) at most 1.25 times the MAE of RTE's day-ahead
  forecast, when the GAM reads only the ECMWF ENS forecast of two days before and the demand known
  at 08:00 UTC on the day before. The error is measured against ENTSO-E's actual load for France
  over the 24 development months, July 2024 to June 2026.
prediction: >-
  Written before any table is built. P0: the positive control reproduces Obst and co-authors'
  published MAPE (1.39% without the filter, 1.26% with it) within 0.15 percentage points each.
  P1: RTE's day-ahead MAE over all hours of the 24 months is 0.5 to 1.1 GW. P2: the GAM with the
  filter (arm `GK`) has an MAE of 1.10 to 1.40 times RTE's. P3: the filter lowers the GAM's MAE by
  3% to 10% (arm `GK` against the GAM without the filter, arm `G`). P4: the debiased RTE forecast's
  MAE is 3% to 25% below RTE's, because the France study found RTE 0.95 GW above ENTSO-E's load at
  winter midday. P5: the month-by-hour climatology's MAE is 4 to 8 times RTE's.
decision_rule: >-
  Two planned contrasts, each read through a 97.5% interval (Bonferroni across two) from 20,000
  resamples of whole calendar months of target days through
  `studies.bootstrap.bootstrap_difference_at_level`, with a t-test over the 24 monthly differences
  required to agree in sign at the same level. C1 is the per-row loss of `GK` minus 1.25 times the
  per-row loss of RTE's forecast, where a row's loss is its absolute error in MW. C2 is the MAE of
  `GK` minus the MAE of `G`. Supported: C1's upper bound is below zero. Refuted: C1's lower bound
  is above zero. Inconclusive: C1's interval contains zero. C2 is reported and sets no verdict.
  If the positive control misses P0 by more than 0.3 percentage points, the GAM's code is suspect
  and the verdict is invalid until the miss is explained. The 1.25 is the accuracy gate that the
  France study set for its own demand model. A GAM within the gate is a credible bar for the
  networks of experiments 779 to 781; a refuted GAM still serves as their benchmark, and says that
  the published method, without the measured temperature and full previous day the paper had,
  falls well short of RTE.
benchmark: >-
  RTE's day-ahead forecast as published on ENTSO-E; the same forecast with its recent bias removed;
  a same-day-last-week forecast; and a month-by-hour climatology.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the point (median) forecast in MW against ENTSO-E's actual load for France, hourly, with
  the mean absolute percentage error (MAPE) and the MAE normalised by mean load beside it, sliced
  by season, cold days, winter weekdays, public holidays and bridge days, and the evening peak.
---

**This experiment is planned and has not run.** The series plan, with the data, the basis, the
origin time, the folds, and the finalist rule shared by all four parts, is on the [national demand
plan page](../national-demand-france-plan.md).

**We will ask how close a published statistical method gets to RTE's day-ahead forecast of French
national demand, when the method is given only what a forecaster knows at 08:00 UTC on the day
before.** RTE (Réseau de Transport d'Électricité) runs France's high-voltage electricity network and
publishes a forecast of each hour's national demand on the day before. [Obst, de Vilmarest, and
Goude (2020)](https://arxiv.org/abs/2009.06527) built a generalised additive model (GAM) of French
demand and corrected it day by day with a Kalman filter. Their paper reports errors of about 1.3%
of demand, but their model read the measured temperature and all of the previous day's demand. This
experiment first reproduces their result with their inputs, then re-runs their model with weather
forecasts and the demand known at the forecast's issue time, and compares its error with RTE's on
every hour of two years.

**The experiment also downloads the weather forecasts and builds the tables that experiments 779 to
781 read, and prints how small a difference between two forecasts these rows can resolve.**

## What the experiment does

1. **Finishes the backfill download** of 2013 to 2023 demand and station weather, which the
   maintainer approved on 11 December 2026 and which is running, and runs the `data-validation`
   checklist on its output. The checklist includes, per region, how many stations measure global
   radiation and humidity, and on what share of hours.
2. **Fetches the Tempo colours and the school-holiday calendar for 2015 to 2023**, two small
   fetches, and records RTE's published time for announcing the next day's Tempo colour, with its
   source.
3. **Downloads ECMWF ENS from Dynamical** (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`, CC BY 4.0
   and ECMWF's terms of use): the 00:00 UTC runs from 15 October 2020, all 51 members, leads 0 to
   72 hours, the box over mainland France, and 8 variables (`temperature_2m`,
   `dew_point_temperature_2m`, `downward_short_wave_radiation_flux_surface`,
   `downward_long_wave_radiation_flux_surface`, `wind_u_10m`, `wind_v_10m`, `precipitation_surface`,
   and `temperature_925hpa`). The script checks free disk first, measures one run before the rest,
   writes each run to its own file, and follows the `data-download` skill. The maintainer's ruling
   that this download may run on the workstation is quoted in the script's README.
4. **Builds the population weights of the ENS cells.** Each of the 34,380 communes in the France
   study's commune table gives its population to the nearest ENS cell; a region's weight on a cell
   is the population of the region's communes in that cell over the region's population.
5. **Builds the hourly tables.**
    - The national table holds ENTSO-E's actual load and RTE's day-ahead forecast from 2015,
      rebuilt from the raw files with the France study's corrections. The scored rows are fixed
      here, from those two series alone: hours that ENTSO-E does not report, or that the download
      filled, are dropped.
    - The regional table holds éCO2mix consumption per region from 2013, with labels moved 30
      minutes earlier and the clock-change duplicates removed. Centre-Val de Loire, where missing,
      is éCO2mix's national consumption minus the other 11 regions. Each region is rescaled to
      ENTSO-E's basis by the ratio of ENTSO-E's national load to the sum of the regions over the 28
      days ending at 06:00 UTC on the day before.
    - The weather table holds, for each series (France and the 12 regions), each origin, and each
      target hour: the population-weighted ENS mean and member spread of each variable, interpolated
      from 3-hourly leads to half-hours by the series plan's rule for each variable and averaged
      to hours, the temperature-history columns of experiment 779, and the measured weather from
      the stations up to 2 hours before the origin. The ENS temperature, dew point, and short-wave
      radiation carry a correction to the stations' level: the mean of ENS minus stations, per
      region, variable, and hour of the day, over the 28 days ending 2 days before the target day.
    - The COVID-19 lockdowns (17 March to 10 May 2020, 30 October to 14 December 2020, and 3 April
      to 2 May 2021) are flagged so that every training set drops them.
6. **Runs the look-ahead test** for each origin (08:00 and 09:00 UTC on the day before). The test
   asserts row by row that every ENS value comes from the permitted run or an older run, that every
   measured value, the ENS correction, and the regional rescaling use only values from 2 hours
   before the origin or earlier, and that the Tempo and holiday columns are known at the origin. The
   test prints one example row.
7. **Runs the positive control, fits the GAM and the filter, and scores every forecast.**

## The arms and the benchmarks

- **Positive control:** `G` and `GK` refitted with Obst and co-authors' own inputs (the measured
  national temperature and the whole previous day's demand) on their training period to 31 August
  2019, starting in 2015 where theirs started in 2012, and scored on their test period, 1 September
  2019 to 15 March 2020, against éCO2mix's consolidated national consumption, which their paper
  used.
- **`G`, the GAM:** one GAM per hour of the French day, following equation 1 of Obst and
  co-authors: a level per day type and clock-change state, the day lag and the week lag of demand
  multiplied by a coefficient per day type, smooth effects of time, time of year, temperature, the
  temperatures smoothed with factors 0.95 and 0.99, and the smoothed daily minimum and maximum
  temperature. The temperature is the national population-weighted temperature. The day lag is the
  demand at 06:00 UTC on the day before, not the same hour of the day before, because the same hour
  is not known at the origin. The day types add French public holidays and bridge days. The
  splines are penalised least squares, fitted with NumPy. Each monthly refit trains on measured
  temperature from 2015 to the month's first day minus 3 days, without the lockdowns, as Obst and
  co-authors' GAM did, and forecasts from the corrected ENS mean.
- **`GK`, the GAM with a Kalman filter:** `G`'s effects frozen and re-weighted every day by the
  "Kalman Dynamic" filter of Obst and co-authors' Algorithm 1, with the state noise chosen by their
  greedy likelihood search on the training rows. The filter updates on a day's rows only once the
  whole French calendar day is known, because each row's daily minimum and maximum temperature
  need the whole day. The forecast for day D therefore reads filter states updated to the end of
  day D-2; the demand of D-1 up to 2 hours before the origin reaches the forecast through the day
  lag. The positive control follows the paper and updates on the whole of D-1.
- **09:00 UTC twins of `G` and `GK`:** the same fits, reading the ENS run of the day before and
  the demand to 07:00 UTC, scored on the 09:00 UTC row set
  (`france_national_d1_09utc_hourly_2024_07_to_2026_06`) for experiment 779's contrast.
- **RTE:** RTE's day-ahead forecast as published on ENTSO-E.
- **RTE debiased:** RTE's forecast minus, for each hour of the day, RTE's mean error over the 28
  days ending 2 days before the target day.
- **Last week:** the demand of the same hour 7 days before.
- **Climatology:** the mean demand of the same month and hour on weekdays or weekend days, from the
  fold's training rows, from `baseline_forecasters.climatology.ClimatologyForecaster`.

## Method (planned)

### Architecture

- **Inputs:** the national ENS temperature forecast from the run of two days before, corrected to
  the stations' level, measured temperature up to 2 hours before the origin, French public
  holidays, bridge days, day of the week, clock-change state, time of year, and two demand lags
  (06:00 UTC on the day before, and the same hour 7 days before the target).
- **Output:** one number per hour; the GAM is a point forecast, so its quantile score is not
  reported.

### Training regime

- **Folds:** 24 monthly refits, test months 2024-07 to 2026-06, training on every row from 2015 to
  the month's first day minus a 3-day embargo, without the lockdowns. The screen months of the
  series (2025-07, 2025-10, 2026-01, and 2026-04) are reported as interim first.
- **Compute:** the ENS download takes 4 to 8 hours at up to 600 Mbps, stop line 16 hours; the fits
  take under 2 CPU-hours, stop line 6 CPU-hours.

### Measurement

- **Rows:** every hour of every French calendar day in the 24 months where ENTSO-E's actual load
  and RTE's forecast exist and neither was filled. Every arm must forecast every row.
- **Interval:** whole calendar months, 20,000 resamples, with the t-test guard over the 24 monthly
  differences.
- **Resolution for the later parts:** the half-widths of the paired intervals of `GK` against RTE,
  `GK` against the debiased RTE forecast, and `G` against `GK`, in MW and as shares of the MAE, are
  printed as a guide to the smallest differences that experiments 779 to 781 can resolve.
- **Figures:** a winter week and a summer week of `GK`, RTE, and the debiased RTE forecast against
  measured demand; MAE by hour of day and by month for each forecast; and the positive control's
  errors beside the paper's.

## Files (planned)

- **`e00778_fetch_backfill.py`:** the 2013 to 2023 backfill of ENTSO-E load, éCO2mix consumption,
  and station weather (written and reviewed; running).
- **`e00778_fetch_calendars.py`:** the Tempo and school-holiday history.
- **`e00778_fetch_ens.py`:** the ENS download.
- **`e00778_tables.py`:** builds the cell weights and the national, regional, and weather tables.
- **`e00778_lookahead.py`:** the look-ahead test, reused by experiments 779 to 781.
- **`e00778_gam.py`:** fits `G` and runs the filter of `GK`, including the positive control.
- **`e00778_score.py` and `e00778_report.py`:** score every arm and print every number the page
  will quote.
- **Read:** the France study's folder, `data/studies/per_study/france_dec_2026_misses/`.
- **Written:** `data/ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/`.
