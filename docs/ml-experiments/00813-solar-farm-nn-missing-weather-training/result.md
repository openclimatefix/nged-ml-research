---
id: "00813"
slug: solar-farm-nn-missing-weather-training
title: >-
  Can the solar farm neural network be trained to forecast when some or all of its ensemble weather
  input is missing, so that the serving code needs no separate power-climatology fallback?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - metered-solar-farms
status: planned
kind: other
date: 2026-12-16
size: >-
  Anything else, full tier. (1) Stores 2 arms x 15 refits x 5 seeds of refitted A2 networks, their
  quantile tables at the 13 delivery levels for every masking pattern, and the climatology tables of
  arm B, all private in the data folder. (2) More than one design defends the hypothesis (arm A,
  arm B, and masks of several kinds), so the design lives in the pre-registered arms below.
  (3) Callers: this folder's scripts, which import experiments 666, 742, 745, 785, 791, 792, 795,
  807, 808, and 812. (4) Touches no serving path and no degradation rule; it states what a bundle
  would have to carry. (5) Changes no contract. Reviews: an Opus plan review and an Opus code
  review, both run by the manager, then a review of the write-up against the printed report, and a
  prose review. The manager records the markers.
hypothesis: >-
  Arm A2 of experiment 795 (the solar farm network trained on analysis weather and fed the
  ensemble-mean weather) can be refitted with missing weather in its training rows, so that on rows
  whose weather is missing it forecasts at least as well as today's fallback (the farm's power
  climatology by month and half-hour) at every lead from day 1 to day 14, loses no skill on rows
  with full weather, and widens its quantile band as more weather is missing. Arm A fills the
  missing weather with a fixed value and adds indicator columns. Arm B fills it with the weather
  climatology of the farm's grid cell (mean and spread, by day of year and half-hour) and adds the
  same indicators. The maintainer's hunch favours arm B, and arm A is preferred if it matches arm B.
prediction: >-
  Written before any fit. On rows with the whole run missing, both arms beat the power climatology
  by 5% to 20% of its CRPS at lead days 1 to 3, and tie it (within 1%) at lead days 10 to 14, where
  weather skill is small. Arm B beats arm A on the whole-run pattern by under 3% of CRPS, because a
  network that sees the indicator can learn the same climatology of weather by itself from the farm
  and the day of year. On full-weather rows, both arms are within 0.5% of the control's CRPS. The
  band's mean width on masked rows exceeds its width on full-weather rows at the same leads by 5% to
  40%, and grows with the share missing.
decision_rule: >-
  Fixed before any fit. See "Pre-registered judge" below. In one line: an arm is `supported` if it
  passes lines J1 to J4 (CRPS and calibration against today's fallback on masked rows, no loss on
  full-weather rows, widening); `partly supported` if it passes J3 and J4 and fails J1 or J2 only at
  lead days 11 to 14; `not supported` otherwise. If both arms are `supported`, arm A wins unless arm
  B's CRPS is lower by more than 1% on the whole-run pattern (interval excluding 0.01 of the CRPS).
benchmark: >-
  Control C0 (the current A2 on full weather, experiment 795's stored tables of seeds 300 to 304)
  for full-weather rows, and the fallback F (experiment 785's `climatology()`, the month by
  half-hour quantiles of each farm's cleaned power up to each refit's cut-off) for masked rows.
row_set_id: >-
  The 15 monthly refits 2025-09 to 2026-11 of experiment 795 (daylight half-hours with a lead below
  348 hours, six farms), each scored on its own month, as in experiment 795 and experiment 807's
  back-test. A December check on the runs of 2026-12 follows for the winning arm. Not comparable
  with the leaderboard.
metric: >-
  Daylight CRPS from the 13 delivery quantiles, in points of the capacity scale; share of readings
  below each of the 13 levels; share inside the 5% to 95% band; shares below q01 and above q99; mean
  band width (q95 minus q05, in points of the capacity scale); the median's mean absolute error.
---

**We ask whether the solar farm forecast can cope with weather that did not arrive, without a
separate fallback.** The forecast is a neural network that reads the ensemble weather forecast at
one grid cell near each of six metered solar farms and outputs 13 quantiles of the farm's power. Its
production version (experiment 812, "Solar farm neural net v1") has no way to handle a weather
forecast that is missing or partly missing, so serving falls back to the farm's power climatology.
Arm A (input masking) and arm B (weather climatology as a stand-in) retrain the network with parts
of its weather input removed, and the experiment scores them against that fallback. The experiment
has not run yet; this page holds the plan.

## Pre-registered design

**The forecaster is arm A2 of experiment 795, refitted monthly on the same rows as experiments 795
and 812.** A2 trains on analysis weather and forecasts from the ensemble-mean weather. Its 11 inputs
are 8 weather columns (`ghi_mean`, `temp_mean`, `wind_mean`, `relative_humidity`, `precipitation`,
`pressure_surface`, `pl_mean` (the physics-lite power of experiment 666), and `cell_mean` (the
physics-lite cell temperature)) and 3 sun-position columns (`elevation_deg`, `azimuth_sin`,
`azimuth_cos`). The sun-position columns are never missing, because they are computed from the
clock. The network is a mixture of three Gaussians whose centre is `pl_mean`.

**Each farm reads exactly one grid cell, so "a share of H3 cells missing" reduces to "a share of
farm-run pairs missing".** The A2 tables hold one nearest cell per farm and the mean over 51 members
only. Losing a cell therefore means losing the farm's weather for that run, which is the same
row-level mask as a missing run, applied to an independent share of farm-run pairs instead of every
farm. The experiment reports this as the cells pattern and checks that its masked rows score the same
as the whole-run rows of the same pairs. A farm that read several cells could degrade partially;
this network cannot.

**Five masking patterns are implemented, each a deterministic function of the run, the farm, and
the lead.** A masked weather value is replaced by the arm's fill (below). The mask is drawn from a
hash of the seed, run, and farm, so every arm sees the same masked rows.

- **Whole run missing:** all 8 weather columns of every lead of one run are missing.
- **Leads past a cut-off:** the 8 weather columns are missing at leads of `c` hours or more, with
  `c` in 96, 168, and 240 hours.
- **Short run:** the run reaches only `c` hours, with `c` in 24 and 48 hours (the same mask as a
  cut-off, at the short end; the two are reported separately because they are different faults).
- **Share of cells:** a share `p` of farm-run pairs is missing entirely, with `p` in 0.25, 0.5, and
  0.75.
- **Share of members:** `k` of the 51 members survive, with `k` in 25, 10, and 2. The tables hold
  member means and standard deviations only, so the mean over `k` members is simulated as the stored
  mean plus a Gaussian draw whose variance is the stored standard deviation squared times
  `(1/k - 1/51) * 51/50` (the sampling variance of a mean of `k` of 51 members drawn without
  replacement). This applies to the 7 columns that have a stored standard deviation (`ghi`, `temp`,
  `wind`, `pl`, `cell`, `rh`, `precip`). `pressure_surface` has none and is left unchanged. The
  simulation is an approximation and the page says so.

**Two arms differ in what replaces missing weather.** Both arms add the same extra inputs: `w_missing`
(1 where the 8 weather columns are missing, else 0) and `member_share` (the share of members missing,
0 where all are present).

- **Arm A, input masking.** A missing column takes the mean of that column over the training rows
  with full weather, so it standardises to zero. A missing `pl_mean` also takes that mean, so the
  mixture centre is a constant. The network has 13 inputs.
- **Arm B, weather climatology as a stand-in.** A missing column takes the farm's climatological
  mean of that column for the row's day of year and half-hour, and 8 extra inputs carry the
  climatological standard deviation of the same columns (0 where the weather is present). The network
  has 21 inputs. The climatology is built from the analysis weather of the refit's training rows only,
  by day of year (a 31-day circular window, centred on the day) and half-hour, per farm.

**Training adds a masked copy of every training row.** The training and stopping rows are the
original rows (full weather, indicators 0) plus one masked copy, in which each run draws one pattern
and one parameter: 25% full weather (copy equals the original), 20% whole run, 15% cut-off, 10% short
run, 15% cells, and 15% members, with the parameters drawn uniformly from the values above. The mask
is fixed once per fit, not redrawn per epoch. Early stopping uses the stopping window's original and
masked copies together. The input standardisation (mean and standard deviation) uses the original
rows only, so full-weather rows standardise exactly as in the control.

**The weather at every masked or unmasked row comes from the row's own run, so no weather looks
ahead of the forecast origin.** A masked row can only lose information. The climatology of arm B
uses only analysis weather at half-hours before the refit's cut-off (the refit minus one day); a test
asserts this. The fallback F uses power up to the same cut-off.

**The stop line is 10 GPU-process-hours and the warn line is 8.** The estimate is 150 fits for the
main contrast (2 arms x 15 refits x 5 seeds, seeds 300 to 304) at about 70 seconds each on the
GPU, so about 3 GPU-process-hours, plus about 3 for the calibrator stage below, so about 6 in all.
The experiment uses cores 8 to 13, one BLAS thread per process, one GPU process at a time, a 12 GB
memory cap per fit, and `taskset` on those cores only.

## Pre-registered scoring

**Rows and truth.** The rows are the daylight half-hours with a lead below 348 hours of experiment
795's tables (the `daylight` flag and the lead filter that A2 trains on), scored on each refit's own
month. The truth is the cleaned power over the refit's capacity scale. The control C0 is experiment
795's stored A2 tables of seeds 300 to 304. Every arm forecast is the five-seed mean of the sorted
quantiles, capped at 1.025 times the capacity scale. The lead day of a row is the lead in hours
divided by 24, rounded down, plus 1 (so lead day 1 covers leads of 12 to 24 hours, and lead day 14
covers leads of 324 to 347.5 hours).

**The fallback F is the month-by-half-hour quantiles of the farm's cleaned power (experiment 785's
`climatology()`) up to the refit's cut-off.** F is scored on the same masked rows as each arm.

**Scored configurations.** Each masking pattern and parameter above is one configuration. In the
whole-run, cut-off, short-run, and cells configurations, the scored rows are the masked rows. In the
members configurations, every row is scored. The full-weather configuration (no mask) scores arms A
and B and the control on every row. A secondary control (not pre-registered as a pass line) scores
the control network C0 on the whole-run configuration with the previous day's run as its weather
(serving's "latest available run" rule), because the fallback in use may become that rule.

**Intervals are 95% block bootstrap intervals with one day of valid time per block,** paired across
arms on the same rows, with 20,000 resamples, pooled over the 15 refit months and six farms. There
are 4 pass lines tested per arm, so the page reports each interval at the 1 - 0.05/4 level (98.75%)
as the deciding level and the 95% level beside it.

### Pre-registered judge

- **J1, CRPS against the fallback.** For each masking pattern and lead day 1 to 14, arm X passes if
  the upper end of the interval of (CRPS of X minus CRPS of F) is at most 1% of F's CRPS (a
  non-inferiority margin). Arm X passes J1 if it passes at every lead day of the whole-run pattern
  and at every lead day that has rows of every other masked pattern.
- **J2, calibration of the 13 quantiles.** For each masked configuration and each of three lead
  bands (days 1 to 3, days 4 to 7, days 8 to 14), the calibration error is the mean over the 13
  levels of the absolute gap between the share of readings below the quantile and its level. Arm X
  passes J2 if its error is at most F's error plus 0.01 in every lead band of the whole-run pattern
  and the cut-off patterns.
- **J3, no loss on full weather.** Arm X passes J3 if the upper end of the interval of (CRPS of X
  minus CRPS of C0) on full-weather rows is at most 0.5% of C0's CRPS at the pooled level and at most
  1% of it in each lead band of days 1 to 3, 4 to 7, and 8 to 14.
- **J4, the band widens.** The mean band width (q95 minus q05, in points of the capacity scale) of
  arm X on a masked configuration is divided by the width of arm X on full-weather rows at the same
  lead days, per lead band and per pattern (whole run, cut-off, cells, members). Arm X passes J4 if
  the ratio exceeds 1 for every lead band and every pattern, and if the width never falls by more than
  2% between a configuration and the next one with a larger missing share (cut-offs 240, 168, 96;
  short runs 48 and 24; members 25, 10, and 2). The page plots band width against the missing share
  and coverage against the missing share for every arm, with the share defined as the share of
  weather values missing (0 to 1) of the scored rows.
- **Coverage lines (reported at stage 1, tested at stage 2).** The shipped forecast is A2 followed by
  the V-clean calibrator, and the calibrator is trained on A2's full-weather residuals. The
  coverage lines of experiment 812 (85% to 95% of readings inside the 5% to 95% band, and at most
  1.5% below q01 and at most 1.5% above q99 at every lead day) are therefore tested on the calibrated
  forecast of the winning arm at stage 2. Stage 1 reports the same shares for the uncalibrated
  forecasts of arms A and B and the control, and tests only that arm X's inside-band share on masked
  rows is within 3 points of its own inside-band share on full-weather rows.

**Verdict map.** `invalid` if a gate fails (the control reproduction gate, the leakage test, or the
mask determinism test). `supported` for an arm that passes J1 to J4 and the stage 1 coverage line.
`partly supported` if it passes J3 and J4 and fails J1 or J2 only at lead days 11 to 14. `not
supported` otherwise. If both arms are `supported`, arm A wins unless arm B's whole-run CRPS is lower
than arm A's by more than 1% of A's CRPS with an interval that excludes that margin. A winning arm's
number is a candidate for production, and the page states what the bundle must carry: for arm A, the
fill rule (the training-mean of each weather column and the `w_missing` and `member_share` inputs,
13 inputs in all); for arm B, those inputs plus a climatology table of 8 means and 8 standard
deviations per farm for 366 days and 48 half-hours (about 270,000 values per farm, so about 1.6
million values for six farms). The page also says how serving would set `w_missing` and
`member_share`.

### Stage 2, calibrator, December check (conditional)

**If an arm is `supported` or `partly supported`, the calibrator and the December check follow.**
Stage 2 refits the V-clean calibrator (experiment 807, 5 seeds) on the winning arm's A2 forecasts of
the 26 monthly refits from 2024-10 to 2026-11, with full-weather and masked rows in the calibrator's
training rows in the same proportions as the A2 training, and adds `w_missing` and `member_share` to
the calibrator's 21 inputs. It then refits the winning A2 at 2026-12-01 (10 seeds), forecasts the runs
of 2026-12 with the December inputs of experiment 812 under each masking pattern, and applies the
coverage lines of experiment 812. The evidence floor is defined on rows that can exist: at least 10
distinct valid days, and at least 4 farms with observed power on at least 50% of that farm's daylight
half-hours (the half-hours in the December rows whose `daylight` flag is true) from 2026-12-01 to the
last valid time with observed power. If either floor fails, the December result is `inconclusive`.
Stage 2 fits about 130 A2 networks and 5 calibrator networks, about 3 GPU-process-hours. A stage 2
that would push the total above the stop line waits for the manager.

## Checks and smoke test

**Pre-registered checks.** (i) The control reproduction gate: arm A2 of experiment 795 refitted by
this experiment's data loader at one refit (2026-11-01, seed 300, full weather, no mask) matches
experiment 795's stored table to 1e-4 of the capacity scale. (ii) Mask determinism: the same seed,
run, and farm give the same mask in the training and scoring code. (iii) Leakage: no weather column
of a row comes from another run, and the climatology of arm B uses no half-hour at or after the
refit's cut-off. (iv) A synthetic check: with `w_missing` = 1 and a constant fill, a network's
quantiles do not change when the masked columns' original values are changed. (v) The synthetic
world gallery is not needed (no simulated power), but the page plots, for each pattern, the fill
values of arms A and B against the true weather for one farm and week, and day-ahead and 14-day
forecasts with and without masked weather.

**Smoke test, after the code review and before the first fit that produces a quoted number.** One
epoch of each arm on one farm and one refit, on the real device and files, with output under
`.claude/scratch/`, then the scoring and figure code on the stopping rows only. The smoke test never
reads the scored months.

**Data folder.** `data/ml-experiments/00813-solar-farm-nn-missing-weather-training/`. Nothing is
written into the data folder of an earlier experiment.

## Reading earlier advice

The plan follows the advice of experiment 812 to define the evidence floor on daylight half-hours,
to read the lower tail by farm before widening the band, and to archive each month's 13-level A2
forecasts for the calibrator. It departs from nothing in the earlier advice that bears on weather
inputs.
