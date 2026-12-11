---
id: "00780"
slug: national-demand-france-part-3-msa-network
title: >-
  Does an axial-attention neural network that reads France's last 14 days as a grid forecast the
  next day's national demand better than the adapted K1 neural network?
theme: hierarchy-and-pooling
also_relevant_to: [lagged-power-and-error-correction]
status: planned
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: 108 three-step training chains (3 arms, 12
  folds, 3 seeds), their forecasts, attention weights for one fold, and the scores, all private.
  (2) More than one defensible design: yes (the row layout across clock changes, the history
  depth, the placebo's draw), so each choice is fixed in this plan. (3) Spans code whose callers
  cannot be named without searching: yes; the network classes come from experiment 713's folder,
  imported and not edited. New fit code, so the full review tier.
hypothesis: >-
  An axial-attention neural network that reads a grid of the target day and the last 14 days of
  demand, weather, and calendar (experiment 713's design, rebuilt for France and its 12 regions)
  forecasts the next French calendar day's hourly national demand, issued at 08:00 UTC on the day
  before, with a lower mean absolute error (MAE) of its median than experiment 779's K1 neural
  network, by at least 2% of K1's MAE, over the 12 development months July 2025 to June 2026; and
  the gain comes from the real past days, because the same network fed 14 random past days does
  worse.
prediction: >-
  Written before any fit. C1 (`M` minus K1): -1% to -5% of K1's MAE. C2 (`M` minus the placebo
  `P`): -3% to -10%. C3 (`M` minus the read-out without attention `K`): within 2%, because in
  experiment 713 the read-out came within 0.06 points of capacity of the full network.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of 7-day blocks of target days and the seeds 0, 1, and 2, with arms paired on
  the seed. C1 is `M`'s MAE minus K1's, C2 is `M`'s MAE minus `P`'s, and C3 is `M`'s MAE minus
  `K`'s, all in MW. Supported: C1's upper bound is at or below -2% of K1's MAE and C2's upper
  bound is below zero. Small gain: C1's and C2's upper bounds are below zero and C1's is above -2%.
  Partly supported: C1's upper bound is below zero and C2's interval contains zero. Refuted: C1's
  lower bound is above zero. Inconclusive otherwise. C3 credits the attention layers only when
  C3's upper bound is below zero. The 2% threshold is replaced by the half-width that experiment
  778 measures, if larger, in a commit made before the first fit. The threshold is above zero
  because the axial-attention network is slower to train and to serve than K1.
benchmark: >-
  Experiment 779's K1 network, experiment 778's additive model with a Kalman filter (`GK`), RTE's
  day-ahead forecast, the debiased RTE forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2025_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
---

**This experiment is planned and has not run, and runs only after experiment 779 (national demand
France part 2: the adapted K1 neural network) has a verdict.** The series plan, with the data, the
basis, the origin time, and the folds shared by all four parts, is on the [national demand plan
page](../national-demand-france-plan.md).

**We will ask whether a neural network that looks back over the last two weeks of French demand, day
by day, forecasts the next day better than a neural network that reads only yesterday morning and
the same day last week.** The look-back network is the axial-attention ("multiple sequence
alignment") design of [experiment 713](../00713-msa-axial-attention-demand-network-part-1/result.md),
which forecast six Primary substations slightly better than the production network. On one national
series, looking back does two jobs: the network can weight the past days whose weather and day type
match the target day, and the network can follow a change in the level of demand between two
monthly refits. The Kalman filter of [experiment 778 (national demand France part 1: data,
benchmarks, and a GAM with a Kalman
filter)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md) does the second
job for the additive model, following [Obst, de Vilmarest, and Goude
(2020)](https://arxiv.org/abs/2009.06527) and [de Vilmarest and Goude
(2021)](https://arxiv.org/abs/2110.00334). A placebo fed random past days tests whether the real
past days matter.

## The arms

- **`M`, the axial-attention network:** experiment 713's design with the changes under
  "Architecture".
- **`P`, the placebo:** `M` with the 14 history rows drawn at random, without repeats, from the
  days 15 to 365 days before the origin, with a fixed seed per origin.
- **`K`, the read-out without attention:** `M` with the two axial blocks removed, so the forecast is
  the learned similar-day read-out over the 14 history rows (experiment 713's arm `K`).

## Method (planned)

### Architecture

- **The grid:** one sample is one series and one origin. Row 0 is the target day and rows 1 to 14
  are the 14 French calendar days before it, newest first. Each row has 25 columns, one per hour
  of the French day in order; column 25 exists only on the day the clocks go back, and the missing
  hour on the day the clocks go forward is masked. Row 1, the day before the target, is visible
  only up to 06:00 UTC, 2 hours before the origin.
- **Token inputs:** the target row reads experiment 779's inputs: the population-weighted ENS
  mean and member spread of the 8 variables from the 00:00 UTC run of two days before the target
  day, and the date-time columns. The history rows read measured weather (the station
  temperature, the dew point, and the global radiation, weighted by population), the date-time
  columns, and the series' demand divided by its training mean. Measured weather is known at the
  origin, so every history row can be built live, unlike experiment 713's history rows, which used
  weather analyses published days later.
- **Network:** width 64, experiment 713's weather and date-time encoders, an embedding per series,
  a learned hour-of-day embedding, an age embedding per history row, two axial blocks (attention
  within each day, then across days at each hour, 4 heads each), and experiment 713's similar-day
  read-out with a day-type table extended to French public holidays and bridge days. The output is
  a mixture of three Gaussian components read as 11 quantiles.
- **Series:** France and its 12 regions, as in experiment 779; only France is scored.

### Training regime

- **Steps:** the three steps of experiment 779, with the same learning rates, embargoes, the 90-day
  half-life in step 3, and early stopping on one held week in 12, grouped by valid time. In step
  1 the target row reads measured weather from 2015; in steps 2 and 3 the target row reads ENS
  from 15 October 2020.
- **Folds and seeds:** 12 monthly refits, seeds 0, 1, and 2, for each of `M`, `P`, and `K`.
- **Compute:** about 10 GPU-process-hours, stop line 15, after one chain is measured. Every fitted
  network and its loss history is saved.

### Measurement

- **Rows, metrics, and screen:** as in experiment 779, with the same advance rule against K1.
- **Sealed block:** no forecast from 1 July 2026 is scored here; the finalist of the series is
  scored there once, after the maintainer approves.
- **Figures:** a winter week and a summer week of `M`, K1, and RTE against measured demand with
  `M`'s bands; the attention weights across days for a holiday, a bridge day, and a cold snap; the
  similar-day read-out's weights by age and day type; and the training and validation losses of one
  fold and seed per arm.

## Files (planned)

- **`e00780_grid.py`:** builds the grid samples of the 13 series from experiment 778's table.
- **`e00780_model.py`, `e00780_train.py`, and `e00780_fit.py`:** adapt experiment 713's network,
  run the three steps, and write each fold's forecasts.
- **`e00780_attention.py`:** extracts the attention weights for the figures.
- **`e00780_score.py` and `e00780_report.py`:** score every arm and print every number the page
  will quote.
- **Read:** experiment 778's table, experiment 779's forecasts, and the France study's folder.
- **Written:** `data/ml-experiments/00780-national-demand-france-part-3-msa-network/`.
