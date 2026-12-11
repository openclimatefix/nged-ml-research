---
id: "00779"
slug: national-demand-france-part-2-k1-network
title: >-
  Does the K1 demand neural network, trained on France and its 12 regions, forecast the next day's
  French national demand better than a published additive model with a Kalman filter?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, production-reference-and-best-guess]
status: planned
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: 124 three-step training chains of a neural
  network (36 monthly folds times 3 seeds, a 4-fold, 1-seed calendar control, and a 12-fold,
  1-seed variant issued at 09:00 UTC), their forecasts for France and the 12 regions, and the
  scores, all private. (2) More than one defensible design: yes (the pooled series, the weather
  columns, the lag freshness, the scale of the target), so each choice is fixed in the series plan.
  (3) Spans code whose callers cannot be named without searching: yes; the network classes come
  from the folders of experiments 559, 560, 574, 591, and 677, imported and not edited. New fit
  code, so the full review tier.
hypothesis: >-
  The K1 architecture and three-step training recipe of experiment 702's global arm, trained from
  scratch on France and its 12 regions with population-weighted ECMWF ENS weather, a French
  calendar, and demand lags, forecasts the next French calendar day's hourly national demand,
  issued at 08:00 UTC on the day before, with a lower mean absolute error (MAE) of its median than
  experiment 778's additive model with a Kalman filter (arm `GK`), by at least 2% of `GK`'s MAE,
  over the 12 development months July 2025 to June 2026.
prediction: >-
  Written before any fit. C1 (K1 minus `GK`): -3% to -10% of `GK`'s MAE. C2 (K1 minus RTE's
  day-ahead forecast): between -10% and +20% of RTE's MAE; we do not predict the sign. C3 (K1 minus
  the debiased RTE forecast): within 5% of C2. The calendar control's MAE is within 2% of K1's on
  the four screen months. The variant issued at 09:00 UTC, which reads the ENS run of the day
  before, has an MAE 2% to 6% below K1's.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of 7-day blocks of target days and the seeds 0, 1, and 2, with each seed of K1
  paired with the same rows of the benchmark. C1 is K1's MAE minus `GK`'s, C2 is K1's MAE minus
  RTE's, and C3 is K1's MAE minus the debiased RTE forecast's, all in MW. The verdict reads C1:
  supported when C1's upper bound is at or below -2% of `GK`'s MAE; small gain when C1's upper
  bound is below zero and above -2%; refuted when C1's lower bound is above zero; inconclusive
  otherwise. The 2% threshold is replaced by the half-width that experiment 778 measures, if that
  half-width is larger, in a commit made before the first fit. The threshold is above zero because
  a neural network needs a GPU to train and three steps to refit, where the additive model needs
  neither. C2 and C3 set no verdict; the page states whether K1 beat RTE (C2's upper bound below
  zero) and whether K1 beat the debiased RTE forecast (C3's upper bound below zero). The calendar
  control is a check: an MAE more than 5% below K1's, or more than 5% above, triggers an audit.
  The 09:00 UTC variant is reported with its own interval against RTE and sets no verdict.
benchmark: >-
  Experiment 778's `GK` and `G`, RTE's day-ahead forecast, the debiased RTE forecast, the
  same-day-last-week forecast, and the month-by-hour climatology, on the same rows.
row_set_id: france_national_d1_08utc_hourly_2025_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
---

**This experiment is planned and has not run, and runs only after experiment 778 (national demand
France part 1: data, benchmarks, and a GAM with a Kalman filter) has a verdict.** The series plan,
with the data, the basis, the origin time, and the folds shared by all four parts, is on the
[national demand plan page](../national-demand-france-plan.md).

**We will ask whether the neural network behind our Primary substation demand forecast, rebuilt for
France, beats a published statistical forecast of French demand.** The neural network is K1, the
version that [experiment
702](../00702-per-substation-versus-global-training-of-the-modular-demand-network/result.md) kept as
the production recipe. The statistical forecast is the additive model with a Kalman filter of
[experiment 778 (national demand France part 1: data, benchmarks, and a GAM with a Kalman
filter)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md), which follows
[Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527). Both forecasts read only
what is known at 08:00 UTC on the day before, and both are set beside RTE's day-ahead forecast. K1
trains on France and its 12 regions together, and the national forecast is K1's output for the
France series.

## Method (planned)

The bullets describe K1 and then the differences of the calendar control and the 09:00 UTC variant.

### Architecture

- **Parts:** K1's weather encoder, date-time encoder, one lag encoder shared by the day lag and
  the week lag with an embedding naming the lag, a mixer, an 8-wide embedding per series read by
  all four parts, a row of monthly offset knots per series, and an output of a mixture of three
  Gaussian components read as 11 quantiles. The classes are imported from the folders of
  experiments 574, 591, and 677; the input widths change.
- **Series:** France and its 12 regions, 13 series in all, each divided by its mean over the
  fold's training window. Only France is scored here; the regional forecasts are stored for
  experiment 781.
- **Weather encoder inputs:** for each series, the population-weighted mean over the series' area
  of the three ENS variables that the weather stations also measure: 2 m temperature, 2 m dew
  point, and downward short-wave radiation. The encoder also reads the trailing-temperature and
  solar-gain columns, built from measured temperature up to 06:00 UTC on the day before and the
  ENS mean after.
- **Mixer-only inputs:** the other five ENS variables (downward long-wave radiation, the two 10 m
  wind components, precipitation, and the 925 hPa temperature), the 925 hPa temperature minus the
  2 m temperature, the spread across the 51 members of each of the 8 variables, and the lead
  time. These columns enter step 2's fresh mixer directly, the way K1's ensemble-spread columns
  do, because no measured history of them exists for step 1.
- **Date-time inputs:** hour of the French day, day of the week, the 11 French public holidays,
  bridge days, the share of the population on school holiday, days from Christmas, the clock-change
  state, the height of the sun, day of the year, and the Tempo columns known at the origin (the
  colour of the day before and the red days left in the season).
- **Lag inputs:** the 24 hours of demand ending at 06:00 UTC on the day before, and the target
  day's hours 7 days earlier.
- **Origin time:** every ENS value comes from the 00:00 UTC run of two days before the target day
  (leads 47 to 71 hours), and every measured value is from 06:00 UTC on the day before or
  earlier, which experiment 778's look-ahead test asserts row by row.
- **Calendar control:** K1 without the day-of-year column, so the network cannot tie a level to a
  date through that column. The monthly offset knots stay, because the knots are how K1 follows a
  slow change in level, and part of the question is whether that mechanism transfers.
- **09:00 UTC variant:** K1 issued at 09:00 UTC on the day before, reading the 00:00 UTC ENS run
  of the day before (leads 23 to 47 hours) and demand to 07:00 UTC. RTE may use this fresher run.

### Training regime

- **Step 1** pre-trains every weight except the fine-tune mixer on measured weather, from 2015 to
  the fold's training end: the population-weighted station temperature, the dew point computed
  from station temperature and humidity, and the station global radiation. AdamW, learning rate
  0.0005, up to 60 epochs, patience 8.
- **Step 2** draws a fresh mixer, freezes the weather and date-time encoders, and trains on the
  ENS forecasts from 15 October 2020 with a 3-day embargo, at learning rate 0.0002 (0.0005 for
  the fresh mixer).
- **Step 3** fine-tunes with a 90-day half-life, a 7-day embargo, and half weight on the next 7
  days, without K1's synthetic load shifts.
- **Early stopping:** one held week in 12, grouped by valid time.
- **Folds and seeds:** a refit on the first day of each of the 36 months from July 2023 to June
  2026, seeds 0, 1, and 2. Only the 12 months from July 2025 are scored; the 24 earlier months
  give experiment 781 regional forecasts made without seeing their own month. The calendar
  control runs on the four screen months with seed 0, and the 09:00 UTC variant on the 12 scored
  months with seed 0.
- **Compute:** about 12 GPU-process-hours, stop line 18, after one chain is measured. Every fitted
  network and its loss history is saved.

### Measurement

- **Rows:** every hour of every French calendar day in the 12 months where ENTSO-E's actual load,
  RTE's forecast, and every arm and benchmark exist.
- **Metrics:** as in the front matter, with the slices of the series plan.
- **Screen:** the four months 2025-07, 2025-10, 2026-01, and 2026-04 are scored first and labelled
  interim. K1 advances to the other 32 months unless its screen MAE is more than 20% above `GK`'s,
  a rule set to stop a broken adaptation from using the rest of the GPU budget.
- **Regional basis:** each region's ratio to ENTSO-E's national load is printed by month, because
  the regional series are on éCO2mix's basis.
- **Sealed block:** none of K1's forecasts from 1 July 2026 are scored here; the finalist of the
  series is scored there once, after the maintainer approves.
- **Figures:** a winter week and a summer week of K1, `GK`, and RTE against measured demand with
  K1's bands; MAE by hour of day for each forecast; and the training and validation losses of one
  fold and seed.

## Files (planned)

- **`e00779_world.py`:** builds the pooled training rows of the 13 series from experiment 778's
  tables.
- **`e00779_model.py`, `e00779_train.py`, and `e00779_fit.py`:** set K1's input widths, run the
  three steps, and write each fold's forecasts for all 13 series.
- **`e00779_score.py` and `e00779_report.py`:** score every arm and print every number the page
  will quote.
- **Read:** experiment 778's tables and forecasts, and the France study's folder.
- **Written:** `data/ml-experiments/00779-national-demand-france-part-2-k1-network/`.
