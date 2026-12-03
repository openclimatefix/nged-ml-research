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
  loss histories in the data folder only. (2) One design is defensible for the headline arm,
  because the change swaps one function for production's own function; a secondary arm and a
  placebo arm answer two questions the code review raised. (3) Spans code from experiments 666,
  659, 310, and 430, which this folder imports or copies, and from `ml_core`, which pins
  production's upsampler. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract.
hypothesis: >-
  Replacing the constant-within-window spreading of the ECMWF ENS shortwave radiation in
  experiment 666's solar inputs with production's interval-aware upsampler
  (`ml_core.features._radiation._resample_radiation`) removes the half-hour steps in the solar
  backtest at the edges of the ensemble's 3-hour windows, and lowers the daylight CRPS slightly,
  most of all at the half-hours either side of a window edge.
prediction: >-
  Written before any full-run score. (1) Arm I's window-edge excess of the median forecast (the
  mean absolute half-hour change in q50 at the half-hours ending 09:30, 12:30, and 15:30 UTC, minus
  the mean of the same statistic at the half-hours either side, each as a share of the farm's
  stored effective capacity, over leads up to 144 h) falls by at least 75% from experiment 666's
  value. (2) Skill: the best guess is a small gain, a change in daylight CRPS (arm I minus
  experiment 666) of about -0.05 points of capacity overall (a range of -0.15 to +0.02),
  concentrated at the window ends (about -0.08), smaller at the shoulders, and about 0 in the
  window middles, and largest in the 1-day and 2-3-day bands. Against climatology, the skill
  score (1 minus the ratio of CRPS) rises by about 1 percentage point. The change in the
  normalised MAE of the median has the same sign and a similar size. (3) The same edge statistic
  on observed power shows no edge excess (within 0.3 percentage points of zero). (4) Arm IX, which
  also interpolates the four extra inputs, lowers the edge excess by a few percentage points more
  than arm I, and its CRPS change differs from arm I's by less than 0.01 points. (5) The placebo arm
  P differs from experiment 666 by less than 0.01 points of daylight CRPS overall.
decision_rule: >-
  Headline rows are daylight half-hours whose valid time is before 2026-07-01. Arm I is the
  headline arm. Two quantities decide the verdict. F is the fall in arm I's window-edge excess from
  experiment 666's value, as a point estimate. [L, U] is the 99.861% interval, resampling 14-day
  blocks of origins, of the paired change in overall daylight CRPS (arm I minus experiment 666),
  in points of capacity. The +0.05 bound on U is a non-inferiority guard for replacing the stored
  deliverable, because production already uses the upsampler, so the change costs nothing to port
  and any gain whose interval excludes zero is worth having. The placebo holds when |P - 666| is
  less than half of |I - 666| in overall daylight CRPS (point estimates). The verdict is the first
  match in this ordered list. (a) U is +0.05 or more: `not supported`. (b) F is below 75%, the
  placebo holds, and U is below 0: `small gain`. (c) F is below 75%: `refuted`. (d) F is 75% or
  more, the placebo holds, and U is below 0: `supported`. (e) Every other case (F is 75% or more,
  U is below +0.05, and either U is 0 or more or the placebo fails): `partly supported`. An
  interval wholly below zero (U below 0) counts as excluding zero on the negative side, whatever
  its width. When the placebo fails, the report states that the skill change is not separable from
  training noise, and the skill claim is `inconclusive` whatever its interval; the claim about the
  window-edge steps (F against 75%) stands on its own and is reported separately. Arm IX is
  secondary and answers whether the extras explain any remaining step. The deliverable to the
  recipient is whichever of arms I and IX passes both the 75% rule and the +0.05 guard, with the
  larger fall in edge excess; if neither passes,
  experiment 666's file stays. Intervals resample whole 14-day blocks of origins. The family of
  contrasts is arms I and IX, each with {daylight CRPS, normalised MAE of the median} x {all rows,
  4 lead bands, window ends, window shoulders, window middles} plus the ends-minus-middle
  difference of each metric: 36 contrasts, so each interval has coverage 100 x (1 - 0.05 / 36) =
  99.861% and 72,000 resamples. Arm P's intervals, and the resampling of single origins and of
  calendar months, are reported at the same level outside the family. Months 2026-07 to 2026-10
  (by origin) are descriptive only.
benchmark: >-
  Experiment 666's stored `solar.parquet`, read and not refitted, on the same rows; arm P,
  experiment 666's inputs refitted with the same seeds; and `climatology` as experiment 666's
  `e00666_score.py` builds it, for the skill score of every file.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median in points of capacity,
  q05-q95 coverage, tail shares above q99 and below q01, the skill score against climatology, each
  seed's CRPS, and the window-edge excess of q50 and of six inputs, by lead band (days 1, 2-3, 4-7,
  and 8-14) and by position inside the native window.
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
half-hour change in the median forecast across the 12:00 window edge is about 7 to 10 times the
change between the neighbouring half-hours, and the same holds at 09:00 and 15:00. This experiment
refits the solar networks on inputs that production's own upsampler produces, scores the new
forecast against experiment 666's on the same rows, and reports both the size of the steps and the
change in accuracy.

## Design

**The headline change touches only the shortwave input of the solar network.** Production's
[`_resample_radiation`](https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/#radiation-resampling)
computes each window's clear-sky index against a Haurwitz clear-sky curve, interpolates the index
linearly between window midpoints within each daylight block, multiplies it by the half-hour
clear-sky curve, and rescales so each window keeps its native mean. Experiment 742 applies it to
each of the 51 members separately, and then computes the same 18 inputs as experiment 666. The
inputs that change are `ghi_mean`, `ghi_sd`, and the four physics-lite columns derived from
shortwave (`pl_mean`, `pl_sd`, `cell_mean`, `cell_sd`).

**Four other inputs also step at every window edge, because experiment 666 holds them constant
inside each window.** `relative_humidity`, `longwave`, `precipitation`, and `pressure_surface` are
ensemble means joined on the end of the native window that holds the half-hour, so all the
half-hours of one window share one value. Temperature and wind speed are already interpolated
linearly in time. A secondary arm tests whether these four extras explain any step the shortwave
change leaves behind.

**The experiment has three arms, each fitted with experiment 666's seeds and refits:**

- **Arm I (interpolated shortwave)** is the headline arm: shortwave from production's upsampler,
  the four extras as in experiment 666.
- **Arm IX (interpolated extras)** is arm I plus the four extras interpolated linearly in time,
  each half-hour taking the value at its own midpoint. Relative humidity and surface pressure are
  instantaneous values at the stamp's valid time, so each native value sits at its stamp, lead 0
  included. Longwave and precipitation are means over the window that ends at the stamp, so each
  native value sits at its window's midpoint. Half-hours outside the run's first and last anchors
  hold the nearest value.
- **Arm P (placebo)** refits the network on experiment 666's own stored inputs. Arm P minus
  experiment 666 measures how much a refit alone moves the score, and checks that the fit code
  reproduces experiment 666.

**Wind needs no change**, because the wind network reads no radiation. The 6 solar farms, the
runs (00 UTC, 2024-04-01 to 2026-10-31), the 51 members, the rows, and experiment 666's daylight
flag stay as they were, so that every forecast is scored on identical rows.

**Weather is origin-time only.** Every half-hour's inputs come from the same 00 UTC run, and both
interpolations read only windows of that run, so no input is newer than the origin.

**Standing practices followed:** monthly-or-quarterly refits as experiment 666 (4 refits: 2025-11-01,
2026-02-01, 2026-05-01, 2026-08-01), 3 seeds, model state files and loss histories saved in the data
folder, cleaned data, the capacity rule of experiment 666, stored forecasts of experiment 666 reused
as the benchmark, a per-phase time log, review markers before each phase, and tails reported.
Departures: no climatology arm is refitted (the climatology of experiment 666's scorer is rebuilt
as it builds it), and no load-shift scenarios apply.

## Method

- **Architecture.** The solar network PLP of experiment 666: 18 inputs, two hidden layers of 64
  units, a three-component Gaussian mixture centred on the mean physics-lite power, no pretraining,
  no farm column.
- **Changed inputs.** Arms I and IX: the per-member half-hour shortwave comes from
  `_resample_radiation` on the native per-member shortwave, instead of the native value times the
  ratio of the half-hour's cosine of the zenith to its window's mean cosine. Arm IX also
  interpolates the four extras as above. Temperature and wind speed are interpolated linearly as in
  experiment 666 in every arm.
- **Training regime.** Same as experiment 666: 20 epochs of AdamW (learning rate 2e-3, weight decay
  1e-4, batch 2048), stopping window of the last 61 days, 4 refits, 3 seeds, daylight half-hours at
  leads from 12 h to under 348 h, capacity at the 99.9th percentile of cleaned power over 730 days.
  Per-epoch training and stopping-window losses are stored per fit. The 36 fits (3 arms, 4 refits,
  3 seeds) run one at a time on one GPU.
- **Training truth.** Every arm trains on exactly the observed power that experiment 666 and arm P
  train on: arms I and IX read `actual` from experiment 666's stored inputs, joined on the run and
  the half-hour, and the input build asserts that the row keys and the null pattern of `actual`
  equal experiment 666's. The cleaned-power store has since dropped 3,378 half-hours of one farm
  between 2024-04-01 and 2024-06-16, so rebuilding `actual` from it would have changed the
  training target. The scoring divisor, `capacity_before`, differs from experiment 666's stored
  `new_mw` by up to 0.11%; every arm, arm P included, and experiment 666's stored forecast are
  scored with the same divisor, so the difference cancels in every paired contrast.
- **Export.** Same layout as experiment 666's `solar.parquet`, one file per arm; every quantile is
  zero on half-hours where the sun is not above the horizon at the middle of the half-hour.
- **Measurement.** Daylight rows with valid time before 2026-07-01 are the headline; origins from
  2026-07 are descriptive. Scores are in points of capacity against cleaned observed power over the
  stored effective capacity. Intervals come from `studies.bootstrap`, resampling whole 14-day
  blocks of origins (block = floor((origin date - 2025-11-01) / 14 days), passed as the month
  grouping), at the Bonferroni level above. Resampling single origins and calendar months gives
  sensitivity rows for the overall CRPS change and its ends-minus-middle difference.
- **Position inside the native window.** The ends of a window are its first and last half-hour
  (the pair straddling each edge), the shoulders its second and second-last, and the middle the
  rest, for 3-hour windows to lead 144 h and 6-hour windows after. The headline test of where the
  effect lies is the change at the ends minus the change in the middle, bounded by a block
  bootstrap of the two means.
- **Skill score.** One minus the ratio of each file's CRPS to the CRPS of experiment 666's
  climatology (the farm's own power at the same month and half-hour before each refit, as
  `e00666_score.py` builds it), on the same headline rows, overall and by lead band.
- **Edge statistic.** For each series and forecast, the absolute change in q50 from the previous
  half-hour, divided by the farm's stored effective capacity (the same divisor the scores use,
  for every arm and for observed power); the excess at an edge half-hour is its value minus the
  mean of the half-hour before and the half-hour after, averaged over 09:30, 12:30, and 15:30, at
  leads up to 144 h. A diagnostic computes the same statistic on the inputs `ghi_mean`, `pl_mean`,
  and the four extras, for experiment 666's inputs and arms I and IX, each divided by the input's
  daylight standard deviation in experiment 666's inputs at the same farm.
- **Retraining noise.** The report prints each seed's CRPS on the headline rows for every arm and
  for experiment 666, from the per-seed fit files, beside the contrasts, and applies the placebo
  rule.

## Charts

**The write-up shows whether the new inputs make the forecast smoother with three kinds of
chart, drawn after the full run.** The rules for choosing the example days are fixed before any
chart is looked at. The chart farm is the farm labelled "A". A candidate day has at least 95% of
its observed half-hours between 04:00 and 20:00 UTC, and its clear-sky index is its observed energy
over the 90th percentile of that energy on candidate days within 15 days. The sunny, the
broken-cloud, and the overcast examples are the candidate days at the 5/6, 3/6, and 1/6 quantile
of that index, and a fourth example is the day at the median of the mean absolute half-hour change
of observed power among the days between the 1/3 and 2/3 quantiles; each half-hour change is taken
over the whole series sorted by time before the hours are filtered. (1) For each example day, the
forecast made at 12:00 UTC on the previous day (valid times 28 to 44 hours after its 00 UTC run):
q50 and the q05-q95 band of experiment 666 and of the deliverable arm, over the observed power,
with vertical rules at 09, 12, and 15 UTC and each half-hour drawn at its middle. (2) For the same
runs, the 51 members' half-hour shortwave input of experiment 666 and of arms I and IX, which shows
whether the steps disappear. (3) The mean absolute half-hour change in q50 by time of day, drawn at
the boundary between the two half-hours compared, for experiment 666, arms I and IX, and observed
power. The farm labels "Solar farm A" to "Solar farm F" are drawn once with
`secrets.SystemRandom().shuffle`, stored only in the private data folder, and never derived from a
seed in committed code. The charts plot power as a fraction of capacity and give no generator name
or identifier and no calendar date on any axis or caption (only "example day 1" and hours UTC), and
are exported as optimised SVG files.

## Deviations

**This plan was amended after a code review and after one smoke-test number had been seen.** The
first smoke test scored headline origins 2025-11-01 to 2025-11-03 for one farm and one refit, and
its edge excess (2.95 to 0.79 percentage points of the series' maximum, a 73% fall) was seen. The
14-day blocks of origins, arm IX and the input edge diagnostic, the effective-capacity divisor of
the edge statistic, and the split into window ends, shoulders, and middles were added after that
number was seen; arm P and the per-seed scores were added at the same time. Every later smoke test
reads origins before 2025-11-01 only.

**A second code review, before any full-run number existed, amended the plan again.** The verdict
mapping became the ordered list in the decision rule, which covers every case, including an
interval wholly below zero whose upper end is below +0.05 and a placebo failure. Arm IX's
relative humidity and surface pressure are anchored at their stamps, because both are
instantaneous; the first plan anchored all four extras at window midpoints. Arms I and IX read
their training target from experiment 666's stored inputs. The resamples rose from 40,000 to
72,000. Prediction (3) stays as written, but a smooth diurnal curve gives observed power a
non-zero edge excess of its own (the half-hour change near noon is small and rises towards
morning and evening), so the observed value is reported as a reference for the forecasts' excess,
not as a test of the plan.

**Every phase's review marker is created before the unattended full run starts**, so no review
happens between phases; the markers guard against starting a phase by accident, not against a
result seen mid-run.

## Files (planned)

- Code, in `ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/`:
  `run_e00742.sh` (runs the phases in order behind their review markers, under memory-capped
  scopes, and writes the time log), `e00742_solar_inputs.py` (arms I and IX),
  `e00742_solar_fit.py` (every arm), `e00742_export.py`, `e00742_score.py`,
  `e00742_synthetic_check.py`, `e00742_charts.py`, and `e00742_common.py` (paths, arms, and the
  private labels). The code imports the other pieces from the folder of
  [experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md).
- Data (private): `data/ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/`
  (`solar_inputs/<arm>/`, `fits/<arm>/`, `models/<arm>/`, `export/<arm>/solar.parquet`,
  `scores/`, `charts/<arm>/` (arms I and IX), `review_markers/`, `time_log.csv`, `run_log.txt`, and
  `private/labels.json`). Arm P reads experiment 666's `solar_inputs/`.
