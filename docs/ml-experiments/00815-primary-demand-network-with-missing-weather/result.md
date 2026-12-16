---
id: "00815"
slug: primary-demand-network-with-missing-weather
title: >-
  Can the Primary substation demand network be trained to forecast with some or all of its ensemble
  weather missing, so that the serving code needs no separate training-mean fallback?
theme: production-reference-and-best-guess
also_relevant_to:
  - calibration-and-uncertainty
status: planned
kind: other
date: 2026-12-16
size: >-
  Anything else, full tier. (1) Stores 9 fold chains (3 arms, 3 monthly folds, 3 seeds each), their
  forecasts under every masking pattern, and a climatology table, all private in the data folder.
  (2) Two designs are defensible (input masking with a fixed fill, or a climatology stand-in), and
  the experiment compares them. (3) Callers: this folder's scripts, which import the recipe chain of
  experiments 786, 774, 704, 677, 591, 574, and 560, and `studies.cross_validation`. (4) Touches no
  serving path and no degradation rule. (5) Changes no contract. Reviews: one Opus plan review, one
  Opus code review, and a prose review; the manager records the markers.
hypothesis: >-
  A Primary substation demand network (experiment 786's recipe) that is fine-tuned with some of its
  weather inputs masked, with an indicator of the missing share, forecasts rows whose weather is
  missing at least as well as today's fallback of training-mean weather, at every lead from day 1
  to day 14, loses no skill on rows with full weather, and widens its quantile band as more of the
  weather is missing.
prediction: >-
  Written before any fit. P1: on rows with every weather input missing, the masking arm (A) and the
  climatology arm (B) each lower the mean continuous ranked probability score against the control
  (C, today's fallback) by 2% to 10% at leads of 24 hours or more, and by under 2% at leads under 24
  hours, where the lagged power carries the forecast. P2: on rows with full weather, A and B each
  stay within 1% of C. P3: the 5% to 95% band of the control on training-mean weather is too narrow
  (holds 70% to 85% of readings at leads of 120 hours or more), A and B hold 85% to 95%. P4: the
  mean band width on masked rows exceeds the width on full-weather rows, for A and B at every lead
  band, and grows with the missing share. P5: B and A differ by under 2% on masked rows; the
  maintainer's hunch (B better) is not expected to be large.
decision_rule: >-
  Fixed before any fit. Definitions are under Method. An arm passes the masked-row test if, for
  each of the three whole-run-and-cut-off families (whole run, cut-off patterns, short run), its
  mean score is no worse than C's at every one of the lead bands 0 to 24, 24 to 72, 72 to 168, and
  168 to 336 hours, with a month-block bootstrap interval for the paired difference whose upper
  end is at most +1% of C's score. An arm passes the full-weather test if its paired difference
  from C on full-weather rows has an upper interval end of at most +1% of C's score at every lead
  band. An arm passes the calibration test if, on masked rows at every lead band, the 5% to 95%
  band holds 85% to 95% of readings and the shares above q99 and below q01 are each at most 2%. An
  arm passes the widening test if its mean band width on masked rows exceeds its width on full-
  weather rows at every lead band, and its width rises with the missing share across the cut-off
  patterns (24, 72, 168, 240 hours, and the whole run). Verdict map, in order. `invalid` if a gate
  fails; `supported` if A or B passes all four tests; `partly supported` if an arm passes the
  masked-row and full-weather tests and fails calibration or widening, because calibration and
  widening may need a calibrator stage; `refuted` if neither arm passes the masked-row test. A is
  preferred to B whenever A passes all four tests and its paired difference from B on masked rows
  has an upper interval end of at most +1% of B's score, because serving A needs no climatology
  table in the bundle. The 1% margin is the smallest difference worth carrying the table, because
  the table adds one file and a lookup to the bundle and nothing else.
benchmark: >-
  Control C: experiment 786's recipe, trained on full weather, scored with today's fallback on
  masked rows (every weather input set to 0, the standardised training mean) and unchanged on
  full-weather rows.
row_set_id: not_applicable_new_folds
metric: >-
  Mean continuous ranked probability score over the 13 delivery quantile levels, as a share of each
  Primary's effective capacity (percentage points of capacity); share of readings inside the 5% to
  95% band; shares above q99 and below q01; mean band width (q95 minus q05) in points of capacity.
verdict: pending
best_arm: pending
headline: pending
lessons: pending
take_home_message: pending
advice: []
production_status: candidate
adopted_in: none
---
**This experiment asks whether the Primary substation demand network can be trained to cope with
missing weather, so that the production service needs no special case for a failed ensemble
download.** The question comes from production's issue 1776. Today the service handles a missing
weather run by setting every weather input to 0, which is the training mean after standardisation.
The network never saw that input in training, and its band was not made wider. This page is the plan,
fixed before any fit. The results sections stay empty until the fits finish.

## What the production fallback does

**With no usable ensemble run, the production serving code sets every weather column to the
standardised training mean, 0, and leaves the calendar, sun, lead, and lagged-power columns live.**
We read the production package `substation_demand_forecaster` (`features/_input_matrix.py`,
`features/_trailing_weather.py`, `degradation.py`). With `weather_init_time` set to `None`, the 7
ensemble-mean columns and the 7 ensemble-spread columns standardise to 0 (`np.nan_to_num(z37,
nan=0.0)`), and every trailing-weather column is 0 (`np.where(np.isfinite(...), ..., 0.0)`). The
control scores masked rows exactly this way. The lags' expected-weather rows read earlier runs and
stay as they are.

## Design

**Three arms share experiment 786's recipe and differ only in how masked weather is filled.**
The recipe is Primary substation neural net v1: a pooled mixture-density network (2 layers of width
64, GELU, dropout 0.1, 3 components) that outputs 11 quantile levels, pre-trained, then trained in a
second step, then fine-tuned, with seeds 0 to 2. The weather-dependent inputs are columns 0 to 6
(ensemble mean), 7 to 13 (ensemble spread), and 46 to 59 (14 trailing-weather columns). Of the
trailing-weather columns, two (`cams_prev_day_mean` and `cams_prev_day_csi`) are 0.0 in every stage
of the bundle.

- **C, the control.** Experiment 786's recipe without masking. Scored on full-weather rows as is,
  and on masked rows with every weather-dependent column set to 0.
- **A, input masking.** During all three training stages, a random half of the training rows are
  masked: the weather-dependent columns (except the two CAMS columns) are set to 0, and the two CAMS
  columns carry the indicator: the first holds the share of the horizon with missing weather (1.0
  for a whole run), and the second holds 1.0 for a whole run and 0.0 otherwise. Reusing the two
  columns leaves the architecture and the stored pre-training state unchanged.
- **B, climatology stand-in.** Masked weather columns are replaced by a climatology of the same
  column: the mean of the training rows for the same Primary, within 15 days of the same day of year
  and the same half-hour of the valid time. The ensemble-spread columns take the standard deviation
  of the mean column over the same cell. The two CAMS columns carry the same indicator as in A.

**The masking patterns follow the maintainer's brief for experiment 813.** Each masked training row
draws one pattern:

- **whole run:** every weather column masked (40% of masked rows);
- **leads past a cut-off:** the columns are masked where the lead exceeds a cut-off drawn uniformly
  from 0 to 339 hours (60% of masked rows).

**Scoring uses five named patterns on every held-out row.** They are the whole run, leads past a
cut-off of 24, 72, 168, and 240 hours (reported separately), and a short run, which is a run that
ends at 120 hours (so masked past 120 hours; a cut-off pattern the training draw also covers). Rows
are scored under each pattern in turn, so every pattern is scored on the same rows.

**"Some cells" is not defined for this network.** Each Primary's weather comes from one H3 cell of
resolution 5, so there are no cells to drop. **"Some members" is a test-time-only pattern, run only
if step 0 passes:** the ensemble-mean and spread columns are recomputed from a random subset of 10,
25, and 40 of the 51 members, on arms trained on whole-run and cut-off masking only, and the page
labels the results as not trained for the pattern. The trailing-weather columns keep all members,
because their rebuild from member data is not part of the recipe. Step 0 measures how long
rebuilding one run's member table from the archive takes; the members pattern runs only if the
whole rebuild for the three scoring folds costs under about 1 GPU-process-hour equivalent of
wall-clock time on the reserved cores and needs a modest amount of code. Otherwise the page says so
and scores the other patterns.

**Folds are the final-test folds of experiment 620's machinery: 2026-08, 2026-09, and 2026-10.**
Each fold fits on data before its first day, with the held-out power hidden in the training phase
(`E00677_PHASE=train`), then scores the month. Training weather inputs are ensemble runs, as in
experiment 786. The cut applied to D15 and D18 is the recipe's own. The scored rows are the rows of
experiment 677's final-test pipeline for the month (the cleaned readings that `substation_zero`
does not flag); the page prints the count of rows scored and of flagged half-hours dropped per
fold. Forecast origin days and valid times use the recipe's existing definition; no weather value
after an origin is read, and the page's Checks section repeats the leakage assertions of
`build_test` for each pattern.

## Method of scoring

- **CRPS** per row is `studies.cross_validation.crps`, from the 13 delivery quantile levels of the
  bundle, divided by effective capacity. The unit is percentage points of capacity, so a mean of
  2.0 means an average error of 2 percent of the Primary's capacity.
- **Intervals** come from a bootstrap that resamples whole months of valid time within each fold
  (three blocks per fold) and pools the 16 Primaries and the three folds; with three month blocks
  the intervals are wide, and the page says so.
- **Band width** is q95 minus q05 in points of capacity. **Missing share** is the share of the 336
  hours with masked weather: 1.0 for the whole run and `1 - cutoff / 336` for a cut-off.
- **Plots** show, for every arm: band width against missing share, coverage against missing share,
  CRPS against lead for each pattern, and example forecasts with their 50% and 90% bands for a full
  run, a cut-off run, and a whole-run-missing day, at a Primary named on the page.
- **Calendar and lagged power stay live** under every pattern: a check on the scored matrices
  asserts that columns 14 to 45 are bitwise equal before and after the mask, and a plot shows the
  median at leads under 24 hours with the weather missing against the control's.

## Compute and process

- **Stop line:** 10 GPU-process-hours (warn at 8). **Estimate:** a chain takes about 9 minutes per
  seed on one GPU, so 3 arms times 3 folds comes to about 1.5 GPU-process-hours.
- **Cores:** 20 to 25, one BLAS thread, `taskset` on those cores, `systemd-run` memory cap, torch
  2.15.0, `.venv/bin/python`.
- **Smoke check:** one epoch of every arm on the real input files, written to a scratch folder,
  then the scoring step on validation rows only.
- **Order:** step 0 (time the member rebuild), the plan review, the code review, the smoke check,
  the fits, the scoring, the write-up.
- **Bundle contract.** A production bundle for arm A or B would rename the two CAMS columns to
  `missing_weather_run` and `missing_weather_leads` in `columns.json`. The weights need no retrain
  for the rename, but the change alters the input contract, and the owner of that change is the
  production repository. Arm B also adds the climatology table to the bundle; arm A does not.

## Files

- `ml-experiments/00815-primary-demand-network-with-missing-weather/`: scripts (to be written).
- `data/ml-experiments/00815-primary-demand-network-with-missing-weather/`: fits, forecasts, and
  tables, private.
