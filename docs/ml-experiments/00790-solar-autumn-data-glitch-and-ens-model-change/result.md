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
status: planned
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
  global horizontal irradiance over CAMS's clear-sky value, and the same against ERA5 up to 2026-09-10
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
---

Planned. The question, the arithmetic of the contrasts, and the verdict mapping are in the front
matter above, and were written before the ensemble-against-CAMS comparison was computed.

**ECMWF's own change log** (read from
[Changes to the forecasting system](https://confluence.ecmwf.int/display/FCST/Changes+to+the+forecasting+system),
[IFS Cycle 49r1](https://confluence.ecmwf.int/display/FCST/Implementation+of+IFS+Cycle+49r1), and
[IFS Cycle 50r1](https://confluence.ecmwf.int/display/FCST/Implementation+of+IFS+Cycle+50r1)) lists
two IFS cycles from January 2024 to November 2026. Cycle 49r1 was implemented on 12 November 2024
(a new stochastic perturbation scheme for the ensemble, and land-surface updates, with no change in
ensemble size or resolution). Cycle 50r1 was implemented on 12 May 2026 (a revised convection and
cloud-microphysics scheme, with total cloud cover forecasts improved by 1 to 2%, and a coupled
ocean model). The artificial-intelligence forecasts (AIFS) of ECMWF changed on 25 February 2025,
1 July 2025, and 12 May 2026, and the stored inputs do not use them.
