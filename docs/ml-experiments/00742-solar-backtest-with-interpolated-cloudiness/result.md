---
id: "00742"
slug: solar-backtest-with-interpolated-cloudiness
title: >-
  Does spreading the ensemble's 3-hourly shortwave radiation over its half-hours with production's
  interval-aware upsampler remove the steps at 09, 12, and 15 UTC from the one-year solar backtest,
  and does it improve the solar forecast?
theme: generator-forecasting
also_relevant_to:
  - production-reference-and-best-guess
status: planned
kind: other
date: 2026-12-03
size: >-
  Anything else. (1) Stores private Parquet forecasts, fitted-network state files, and per-epoch
  loss histories in the data folder only. (2) One design is defensible, because the change swaps
  one function for production's own function. (3) Spans code from experiments 666, 659, 310, and
  430, which this folder imports or copies, and from `ml_core`, which pins production's
  upsampler. (4) Touches no serving path and no degradation rule. (5) Changes no contract.
hypothesis: >-
  Replacing the constant-within-window spreading of the ECMWF ENS shortwave radiation in
  experiment 666's solar inputs with production's interval-aware upsampler
  (`ml_core.features._radiation._resample_radiation`) removes the half-hour steps in the solar
  backtest at the edges of the ensemble's 3-hour windows, and lowers the daylight CRPS slightly,
  most of all next to the window edges.
prediction: >-
  Written before any score. (1) The window-edge excess of the median forecast (the mean absolute
  half-hour change in q50 at the half-hours ending 09:30, 12:30, and 15:30 UTC, minus the mean of
  the same statistic at the two half-hours either side, each as a share of the series' maximum
  q50, over leads up to 144 h) falls by at least 75% from experiment 666's value. (2) Skill: the
  best guess is a small gain, a change in daylight CRPS (742 minus 666) of about -0.05 points of
  capacity overall (a range of -0.15 to +0.02), concentrated in the half-hours next to a window
  edge (about -0.08) with about 0 elsewhere, and largest in the 1-day and 2-3-day bands, where the
  windows are 3 hours wide for all leads. Against climatology, the skill score (1 minus the ratio
  of CRPS) rises by about 1 percentage point. The change in the normalised MAE of the median has
  the same sign and a similar size. (3) The same edge statistic on observed power shows no edge
  excess (within 0.3 percentage points of zero), which makes it the reference for a smooth
  series.
decision_rule: >-
  Headline rows are daylight half-hours whose valid time is before 2026-07-01. The experiment is
  supported when the window-edge excess falls by 75% or more AND the upper end of the Bonferroni-
  corrected 95% interval of the paired change in daylight CRPS (742 minus 666, resampling whole
  origins) is below +0.05 points of capacity. The +0.05 bound is a non-inferiority guard for
  replacing the stored deliverable, because production already uses the upsampler, so the change
  costs nothing to port and any gain whose interval excludes zero is worth having. The verdict is
  `supported` when the guard holds and the interval of the overall CRPS change excludes zero on
  the negative side; `small gain` when it excludes zero but the edge excess falls by less than
  75%; `partly supported` when the edge excess falls by 75% or more and the interval of the CRPS
  change includes zero but stays below +0.05; `refuted` when the edge excess falls by less than
  75%; `not supported` when the upper end reaches +0.05 or more. The family of contrasts is
  {daylight CRPS, normalised MAE of the median} x {all rows, 4 lead bands, rows next to a window
  edge, other rows}, 14 contrasts, so each interval has coverage 100 x (1 - 0.05 / 14) = 99.64%
  and 20,000 resamples. Months 2026-07 to 2026-10 (by origin) are descriptive only.
benchmark: >-
  Experiment 666's stored `solar.parquet`, read and not refitted, on the same rows; and
  `climatology` as experiment 666's `e00666_score.py` builds it, for the skill score of both.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median in points of capacity,
  q05-q95 coverage, tail shares above q99 and below q01, the skill score against climatology, and
  the window-edge excess of q50, by lead band (days 1, 2-3, 4-7, and 8-14).
---
**We ask whether a smoother way of turning the weather forecast's 3-hourly sunshine figures into
half-hourly figures removes visible steps from the solar forecast, and whether it makes the forecast
more accurate.** A recipient of the one-year solar backtest of
[experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md) saw sharp
steps in the forecast at 12:00 to 12:30 UTC. The ECMWF ensemble publishes shortwave radiation as
an average over each 3-hour window (6-hour after 144 hours ahead). Experiment 666 spread each
average over the window's half-hours in proportion to the sun's height, which holds the ratio of
the forecast sunshine to clear-sky sunshine constant inside each window, so the half-hourly
sunshine input jumps at each window edge. Within single forecast runs, the mean absolute
half-hour change in the median forecast, as a share of the series' maximum, is 7.2% for the
half-hour ending 12:30 against 1.0% (ending 12:00) and 0.7% (ending 13:00), and 7.9% at 09:30 and
15:30. This experiment refits the 12 solar networks on inputs that production's own upsampler
produces, scores the new forecast against experiment 666's on the same rows, and reports both the
size of the steps and the change in accuracy.

## Design

**The change touches only the shortwave input of the solar network.** Production's
[`_resample_radiation`](https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/#radiation-resampling)
computes each window's clear-sky index against a Haurwitz clear-sky curve, interpolates the index
linearly between window midpoints within each daylight block, multiplies it by the half-hour
clear-sky curve, and rescales so each window keeps its native mean. Experiment 742 applies it to
each of the 51 members separately, and then computes the same 18 inputs as experiment 666. The
inputs that change are `ghi_mean`, `ghi_sd`, and the four physics-lite columns derived from
shortwave (`pl_mean`, `pl_sd`, `cell_mean`, `cell_sd`). The other 12 inputs are unchanged.

**Wind needs no change**, because the wind network reads no radiation. The 6 solar farms, the
runs (00 UTC, 2024-04-01 to 2026-10-31), the 51 members, the rows, and experiment 666's daylight
flag stay as they were, so that the two forecasts are scored on identical rows.

**Weather is origin-time only.** Every half-hour's inputs come from the same 00 UTC run, and the
interpolation reads only windows of that run, so no input is newer than the origin.

**Standing practices followed:** monthly-or-quarterly refits as experiment 666 (4 refits: 2025-11-01,
2026-02-01, 2026-05-01, 2026-08-01), 3 seeds, model state files and loss histories saved in the data
folder, cleaned data, the capacity rule of experiment 666, stored forecasts of experiment 666 reused
as the benchmark, and tails reported. Departures: no climatology arm is refitted (the
climatology of experiment 666's scorer is rebuilt as it builds it), and no load-shift scenarios
apply.

## Method

- **Architecture.** The solar network PLP of experiment 666: 18 inputs, two hidden layers of 64
  units, a three-component Gaussian mixture centred on the mean physics-lite power, no pretraining,
  no farm column.
- **Changed input.** The per-member half-hour shortwave comes from `_resample_radiation` on the
  native per-member shortwave, instead of the native value times the ratio of the half-hour's cosine
  of the zenith to its window's mean cosine. Temperature and wind speed are interpolated linearly
  as in experiment 666.
- **Training regime.** Same as experiment 666: 20 epochs of AdamW (learning rate 2e-3, weight decay
  1e-4, batch 2048), stopping window of the last 61 days, 4 refits, 3 seeds, daylight half-hours at
  leads from 12 h to under 348 h, capacity at the 99.9th percentile of cleaned power over 730 days.
  Per-epoch training and stopping-window losses are stored per fit.
- **Export.** Same layout as experiment 666's `solar.parquet`; every quantile is zero on half-hours
  where the sun is not above the horizon at the middle of the half-hour.
- **Measurement.** Daylight rows with valid time before 2026-07-01 are the headline; origins from
  2026-07 are descriptive. Scores are in points of capacity against cleaned observed power over the
  stored effective capacity. Intervals come from `studies.bootstrap` resampling whole origins at
  the Bonferroni level above. "Next to a window edge" means a half-hour whose end falls 30 minutes
  before, at, 30 minutes after, or 60 minutes after a window end (the two half-hours on either side
  of the edge), counted on the ensemble's 3-hour windows to 144 h and 6-hour windows after.
- **Skill score.** One minus the ratio of the model's CRPS to the CRPS of experiment 666's
  climatology (the farm's own power at the same month and half-hour before each refit, as
  `e00666_score.py` builds it), on the same headline rows, for experiment 666 and experiment 742,
  overall and by lead band.
- **Edge statistic.** For each series and forecast, the absolute change in q50 from the previous
  half-hour, divided by the series' maximum q50; the excess at an edge half-hour is its value minus
  the mean of the half-hour before and the half-hour after, averaged over 09:30, 12:30, and 15:30,
  at leads up to 144 h. The same statistic is computed on observed power.

## Charts

**The write-up shows whether the new inputs make the forecast smoother with three kinds of
chart, drawn after the full run.** The rules for choosing the example days are fixed before any
chart is looked at. The chart farm is the first by label. A candidate day has at least 95% of
its observed half-hours between 04:00 and 20:00 UTC, and its clear-sky index is its observed energy
over the 90th percentile of that energy on candidate days within 15 days. The sunny, the
broken-cloud, and the overcast examples are the candidate days at the 5/6, 3/6, and 1/6 quantile
of that index, and a fourth example is the day at the median of the mean absolute half-hour change
of observed power among the days between the 1/3 and 2/3 quantiles. (1) For each example day, one
forecast run's day-ahead q50 and q05-q95 band of experiments 666 and 742, over the observed power,
with vertical rules at 09, 12, and 15 UTC. (2) For the same runs, the 51 members' half-hour
shortwave input of both experiments, which shows whether the steps disappear. (3) The mean absolute
half-hour change in q50 by half-hour of day, for experiments 666 and 742 and for observed power.
The charts name the farms "Solar farm A", "Solar farm B", and so
on, plot power as a fraction of capacity, give no generator name or identifier and no calendar
date on any axis or caption (only "example day 1" and hours UTC), and are exported as optimised
SVG files.

## Files (planned)

- Code, in `ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/`:
  `e00742_solar_inputs.py`, `e00742_solar_fit.py`, `e00742_export.py`, `e00742_score.py`,
  `e00742_synthetic_check.py`, `e00742_charts.py`, and `e00742_common.py` (paths). The code imports
  the other pieces from the folder of
  [experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md).
- Data (private): `data/ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/`
  (`solar_inputs/`, `fits/`, `models/`, `export/solar.parquet`, `scores/`).
