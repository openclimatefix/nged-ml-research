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
  Anything else (not simple). (1) What gets stored: 250 two-step training chains of a neural network
  (24 scored monthly folds, 3 seeds, and 2 origins; a calendar control, a control without the 925
  hPa columns, a control without the temperature-history columns, and a control pre-trained on
  station weather, each on 4 folds with 1 seed; an ablation of the daily temperature summary, 3
  arms on 6 winter folds with 3 seeds; and, after
  the verdict, 12 earlier folds with 3 seeds for experiment 781), their forecasts for France and the
  12 regions, and the scores, all private. (2) More than one defensible design: yes (the pooled
  series, the weather columns, the lag freshness, the scale of the target), so each choice is fixed
  in the series plan. (3) Spans code whose callers cannot be named without searching: yes; the
  network classes come from the folders of experiments 559, 560, 574, 591, and 677, imported and not
  edited. New fit code, so the full review tier.
hypothesis: >-
  The K1 architecture of experiment 702's global arm, trained from scratch with experiment 710's
  two-step recipe on ECMWF ENS forecasts alone, on France and its 12 regions with
  population-weighted ECMWF ENS weather, a French calendar, and demand lags, forecasts the next
  French calendar day's hourly national demand, issued at 08:00 UTC on the day before, with a lower
  mean absolute error (MAE) of its median than experiment 778's additive model with a Kalman filter
  (arm `GK`), by at least 2% of `GK`'s MAE, over the 24 development months July 2024 to June 2026.
prediction: >-
  Written before any fit. C1 (K1 against 0.98 times `GK`): K1's MAE 3% to 10% below `GK`'s. C2
  (K1 minus RTE's day-ahead forecast): between -10% and +20% of RTE's MAE; we do not predict the
  sign. C3 (K1 minus the debiased RTE forecast): 0% to 15% of the debiased forecast's MAE above
  C2's share, because the debiased forecast is the harder benchmark. C4 (the 09:00 UTC twin minus
  RTE): 2 to 6 percentage points of RTE's MAE below C2. The calendar control's MAE is within 2% of
  K1's on the four screen months, and the control without the 925 hPa columns within 1%. The
  control without the temperature-history columns has an MAE 0% to 3% above K1's.
decision_rule: >-
  Four planned contrasts, each read through a 98.75% interval (Bonferroni across four) from 20,000
  resamples of whole calendar months of target days and the seeds 0, 1, and 2 through
  `studies.bootstrap.bootstrap_difference_at_level`, with each seed of K1 paired with the same rows
  of the benchmark and a t-test over the 24 monthly differences required to agree in sign at the
  same level. C1 is the per-row loss of K1 minus 0.98 times the per-row loss of `GK`; C2 is K1's
  MAE minus RTE's; C3 is K1's MAE minus the debiased RTE forecast's; C4 is the 09:00 UTC twin's
  MAE minus RTE's on the 09:00 UTC row set; losses are absolute errors in MW. The verdict reads C1
  and the plain difference of K1's MAE and `GK`'s: supported when C1's upper bound is below zero;
  small gain when C1's interval contains zero and the plain difference's upper bound is below
  zero; refuted when the plain difference's lower bound is above zero; inconclusive otherwise. The
  2% threshold is set by the cost of adopting the network: a neural network needs a GPU to train
  and three steps to refit, where the additive model needs neither. C2, C3, and C4 set no verdict;
  the page states whether K1 beat RTE and the debiased RTE forecast at each origin (upper bound
  below zero). The calendar control is a check: an MAE more than 5% below K1's, or more than 5%
  above, triggers an audit.
benchmark: >-
  Experiment 778's `GK` and `G` and their 09:00 UTC twins, RTE's day-ahead forecast, the debiased
  RTE forecast, the same-day-last-week forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
---

**This experiment is planned and has not run, and runs only after experiment 778 (national demand
France part 1: data, benchmarks, and a GAM with a Kalman filter) has a verdict.** The series plan,
with the data, the basis, the origin time, the folds, and the finalist rule shared by all four
parts, is on the [national demand plan page](../national-demand-france-plan.md).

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
France series. The comparison is of two systems, not of two kinds of model: K1 reads more weather
variables and more hours of past demand than the GAM, which follows the paper's inputs.

## Smoke test

**The smoke test on 12 December 2026 ran every stage of the experiment on the real GPU and the real
input files, and every stage finished without an error.** The smoke test trains each of the nine
arms for one epoch per step, on the test month 2025-07 with seed 0, and writes everything to a
scratch folder rather than the experiment's data folder. No number from the smoke test is a result:
a network trained for one epoch forecasts a nearly flat line.

- **Fits:** all 9 chains exited with code 0 and wrote their forecasts, both fitted networks, and
  their loss histories. Each chain took 15 to 20 seconds, and the run logged 0.04
  GPU-process-hours in total, against the slot's limit of 0.5.
- **GPU memory:** the largest chain, the station arm, peaked at 0.39 GB, and K1 at 0.34 GB.
  The launcher reserves 3 GB per chain, so it refused 3 workers in the slot's 9 GB share and ran
  with 2 workers.
- **Rows:** each chain forecast 19,656 rows, the held-out weeks of 13 series between July 2023
  and May 2025, and no row of the test month. The scorer, the report, and the figures read only
  those validation rows.
- **Look-ahead check:** every ENS row at both origins (649,896 rows at 08:00 UTC and 650,208 at
  09:00 UTC) and every station row passed every rule that keeps an input inside what was known at
  the forecast origin.
- **Benchmarks:** the scorer read all 12 sets of benchmark forecasts from experiment 778 (national
  demand France part 1: data, benchmarks, and a GAM with a Kalman filter), 17,514 rows each,
  without scoring them.
- **Figure fix:** the loss figure first left out `t-max`, `t-min`, and `t-mean`, because the
  report gave those three arms no colour. The report now colours all 9 arms and draws each
  ablation arm from the first winter month of the ablation when the arm has no fit in the screen
  month.

## Method (planned)

The bullets describe K1 and then the differences of the 09:00 UTC twin and the four controls.

### Architecture

- **Parts:** K1's weather encoder, date-time encoder, one lag encoder shared by the day lag and
  the week lag with an embedding naming the lag, a mixer, an 8-wide embedding per series read by
  all four parts, a row of monthly offset knots per series, and an output of a mixture of three
  Gaussian components read as 11 quantiles. The classes are imported from the folders of
  experiments 559, 560, 574, 591, and 677; the input widths change. A row after the newest knot
  reads that knot, as in K1, so the test month holds the level of the last training month.
- **Series:** France and its 12 regions, 13 series in all. Each region is first rescaled to
  ENTSO-E's basis by experiment 778's trailing ratio, and each series' target is standardised as
  K1 does: the series' mean over the fold's training rows is subtracted and the result divided by
  the series' standard deviation. The lags are scaled the same way. Only France is scored here;
  the regional forecasts are stored for experiment 781.
- **Weather encoder inputs:** for each series, the population-weighted ENS mean over the series'
  area of all 8 variables (2 m temperature, 2 m dew point, downward short-wave and long-wave
  radiation, the two 10 m wind components, precipitation, and the 925 hPa temperature), and the
  925 hPa temperature minus the 2 m temperature.
- **Temperature-history inputs to the weather encoder:** French demand responds strongly to
  temperature, and buildings warm and cool over days, so K1 also reads, per series, the
  population-weighted 2 m temperature smoothed exponentially with half-lives of 12 hours, 1.5
  days, and 4 days; the heating degree-hours below 15 °C and the cooling degree-hours above 22 °C
  summed over the 24 hours and the 72 hours before the target hour; the target day's forecast
  minimum and maximum temperature; the change in daily mean temperature from the day before the
  target day to the target day; and the mean short-wave radiation over the 24 hours before the
  target hour. The columns are built from the ensemble mean of the first 24 hours of each earlier
  day's 00:00 UTC ENS run, with a 14-day warm-up, and from the current run after, so every weather
  column comes from one product and every value is known at the origin.
- **Time interpolation:** experiment 778's weather table interpolates each member's 3-hourly
  values to half-hours by the series plan's rule for each variable, averages the two half-hours of
  each target hour, and takes the member spread after interpolation. No value is held flat across a
  3-hour window.
- **Mixer inputs beside the encoders:** the spread across the 51 members of each of the 8
  variables, and the lead time, as K1 feeds its ensemble-spread columns.
- **Date-time inputs:** hour of the French day, day of the week, the 11 French public holidays,
  bridge days, the share of the series' population on school holiday (each region by its own
  zones), days from Christmas, the clock-change state, the height of the sun, day of the year, and
  the Tempo columns known at the origin (the colour of the day before and the red days left in the
  season).
- **Lag inputs:** the 24 hours of demand ending at 06:00 UTC on the day before, and the target
  day's hours 7 days earlier. 779 builds the day lag itself: each target hour reads the same hour
  on the newest day whose hour ends by the cutoff, so a target day's 24 lags are the 24 hours
  ending at the cutoff. The week lag is experiment 778's.
- **Origin time:** every ENS value comes from the 00:00 UTC run of two days before the target day
  (leads 47 to 71 hours, or 46 to 70 in summer), and every measured value is from 06:00 UTC on the
  day before or earlier, which experiment 778's look-ahead test asserts row by row.
- **09:00 UTC twin:** K1 issued at 09:00 UTC on the day before, reading the 00:00 UTC ENS run of
  the day before (leads 23 to 47 hours, or 22 to 46 in summer) and demand to 07:00 UTC. RTE very
  probably uses this run, so in winter the twin is the like-for-like comparison with RTE.
- **Calendar control:** K1 without the day-of-year column. The monthly offset knots, days from
  Christmas, and the sun's height stay, because the knots are how K1 follows a slow change in
  level and the other two carry physics and holidays; the control tests only the column that can
  tie a level to a date most directly.
- **Temperature-history control:** K1 without the temperature-history columns. The columns were
  added in planning, so the control measures what they add, on all rows and on the coldest tenth
  of days. An MAE more than 5% below K1's triggers an audit.
- **925 hPa control:** K1 without the 925 hPa temperature and the inversion column. The column was
  chosen after the fog episode of 7 December 2026, so the control is also scored on the sealed
  block if K1 or a network built on K1's inputs is the finalist.
- **Ablation of the daily temperature summary:** the France study found a weak lead for the daily
  maximum temperature (see the series plan's leads from the France study), so three arms vary only
  the target day's summary columns, all from the ENS run that the origin reads, so none looks past
  the origin. `T-mm` is K1 itself, with the forecast minimum and maximum; `T-max` keeps the maximum
  only; `T-min` keeps the minimum only; `T-mean` replaces both with the target day's forecast mean
  temperature. Every other temperature-history column is unchanged. The arms run at the 08:00 UTC
  origin on the six winter months of the development window (December to February of 2024-25 and
  2025-26) with seeds 0, 1, and 2; `T-mm` reuses K1's own chains. The ablation is exploratory and
  sets no verdict: each arm minus `T-mean` is read through a 95% paired interval from 20,000
  resamples of whole ISO weeks, on two slices, the ordinary winter weekdays (Monday to Friday,
  December to February, not a public holiday, a bridge day, or 20 December to 5 January) and the
  days of the series' coldest tenth that fall in those months, each at all hours and at midday
  (the four hours starting 10:00, 11:00, 12:00, and 13:00 UTC). The page also plots the errors on
  the days that combine cold with dull weather, the rare combination behind the miss of 7 December
  2026.
- **Station pre-training control:** K1's three-step recipe, with a first step that pre-trains on
  station weather from 2015 (the population-weighted temperature and the dew point computed from
  temperature and humidity), then the ENS step with frozen encoders, then the fine-tune. From the
  ENS step on, the weather encoder reads the ENS temperature and dew point on the station scale,
  and the mixer alone reads the other six ENS variables, the inversion column, and the
  temperature-history columns. Every step runs up to 60 epochs with patience 8, as in experiment
  702. The ENS step reads all ENS rows from 15 October 2020, as K1 does, rather than experiment
  702's 730 days, so that the control differs from K1 only by the pre-training. Global radiation is
  left out because the backfill found only 2 of Auvergne-Rhône-Alpes's 20 stations measuring it on
  90% of hours. The control tests whether a longer measured history adds to 5.7 years of ENS.

### Training regime

- **Recipe:** experiment 710's arm `FTh90d`, which trains on ENS forecasts alone and matched or
  beat K1's three-step recipe at NGED's Primaries. With about 5.7 years of ENS, experiment 707 found
  that pre-training on estimates of past weather kept about a third of its benefit at the
  apparent-power Primaries and none at the signed-megawatt Primaries.
- **Step 1** trains every weight from scratch on the ENS forecasts from 15 October 2020 to the
  fold's training end minus a 3-day embargo: AdamW at learning rate 0.0005, batch 16,384, weight
  decay 0.001, gradient clip 1.0, up to 60 epochs (experiment 710 used 40), patience 6. K1 reads
  730 days of ENS; the longer history departs from experiment 751's advice to retest it first,
  because France has no shorter history that would allow a fair test.
- **Step 2** fine-tunes every weight at learning rate 0.0002 with a 90-day half-life, a 7-day
  embargo, and half weight on the next 7 days, without K1's synthetic load shifts.
- **Lockdowns:** the three COVID-19 lockdowns are dropped from every training set.
- **Early stopping:** one held week in 12, grouped by valid time. The held weeks' demand still
  reaches neighbouring rows through the lags, which affects only when training stops.
- **Folds and seeds:** a refit on the first day of each of the 24 months from July 2024 to June
  2026, at each origin, seeds 0, 1, and 2. After the verdict, the 08:00 UTC fits are extended to the
  12 months from July 2023, which are never scored and give experiment 781 regional forecasts made
  without seeing their own month. The four controls run on the four screen months with seed 0.
- **Compute:** about 19 GPU-process-hours, stop line 28, after one chain is measured. Every fitted
  network and its loss history is saved.

### Measurement

- **Rows:** experiment 778's rows for each origin, every hour of every French calendar day in the
  24 months where ENTSO-E's actual load and RTE's forecast exist; every arm must forecast every
  row.
- **Metrics:** as in the front matter, with the slices of the series plan.
- **Screen:** the four months 2025-07, 2025-10, 2026-01, and 2026-04 are scored first and labelled
  interim. K1 advances to the other 20 months unless its screen MAE is more than 20% above `GK`'s,
  a rule set to stop a broken adaptation from using the rest of the GPU budget.
- **Regional basis:** each region's ratio to ENTSO-E's national load is printed by month. The
  rescaling removes the level difference between the consolidated and real-time regional series,
  but not a difference in their shape within a day.
- **Sealed block:** no forecast from 1 July 2026 is scored here; the series plan's finalist rule
  decides what is scored there.
- **Peak memory:** scoring streams one fold at a time, under 2 GB.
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
