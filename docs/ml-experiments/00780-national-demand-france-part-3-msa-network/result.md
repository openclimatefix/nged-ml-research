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
  Anything else (not simple). (1) What gets stored: 246 two-step training chains (3 arms, 24
  folds, and 3 seeds, plus a full placebo on the 4 screen folds with 3 seeds, and one arm of the
  daily temperature ablation on 6 winter folds with 3 seeds), their forecasts,
  attention weights for one fold, and the scores, all private.
  (2) More than one defensible design: yes (the row layout across clock changes, the history
  depth, the placebo's draw), so each choice is fixed in this plan. (3) Spans code whose callers
  cannot be named without searching: yes; the network classes come from experiment 713's folder,
  imported and not edited. New fit code, so the full review tier.
hypothesis: >-
  An axial-attention neural network that reads a grid of the target day and the last 14 days of
  demand, weather, and calendar (experiment 713's design, rebuilt for France and its 12 regions)
  forecasts the next French calendar day's hourly national demand, issued at 08:00 UTC on the day
  before, with a lower mean absolute error (MAE) of its median than experiment 779's K1 neural
  network, by at least 2% of K1's MAE, over the 24 development months July 2024 to June 2026; and
  the gain comes from choosing similar past days, because the same network given the real day
  before and week before but 12 random other past days does worse.
prediction: >-
  Written before any fit. C1 (`M` against 0.98 times K1): `M`'s MAE 1% to 5% below K1's. C2 (`M`
  minus the placebo `Q`): -1% to -4% of `Q`'s MAE. The full placebo `P` is 3% to 10% worse than
  `M` on the screen months. C3 (`M` minus the read-out without attention `K`): within 2%, because in
  experiment 713 the read-out came within 0.06 points of capacity of the full network.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of whole calendar months of target days and the seeds 0, 1, and 2 through
  `studies.bootstrap.bootstrap_difference_at_level`, with arms paired on the seed and a t-test over
  the 24 monthly differences required to agree in sign at the same level. C1 is the per-row loss of
  `M` minus 0.98 times the per-row loss of K1, C2 is `M`'s MAE minus `Q`'s, and C3 is `M`'s MAE
  minus `K`'s; losses are absolute errors in MW. Supported: C1's upper bound and C2's upper bound
  are below zero. Small gain: C1's interval contains zero, the plain difference of `M`'s MAE and
  K1's has an upper bound below zero, and C2's upper bound is below zero. Partly supported: C1's
  upper bound, or the plain difference's, is below zero and C2's interval contains zero. Refuted:
  the plain difference's lower bound is above zero. Inconclusive otherwise. C3 credits the
  attention layers only when C3's upper bound is below zero. The 2% threshold is set by the cost of
  adopting the network: the axial-attention network is slower to train and to serve than K1.
benchmark: >-
  Experiment 779's K1 network, experiment 778's additive model with a Kalman filter (`GK`), RTE's
  day-ahead forecast, the debiased RTE forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
---

**This experiment is planned and has not run, and runs only after experiment 779 (national demand
France part 2: the K1 neural network on France and its regions) has a verdict.** The series plan,
with the data, the basis, the origin time, the folds, and the finalist rule shared by all four
parts, is on the [national demand plan page](../national-demand-france-plan.md).

**We will ask whether a neural network that looks back over the last two weeks of French demand, day
by day, forecasts the next day better than a neural network that reads only yesterday morning and
the same day last week.** The look-back network is the axial-attention ("multiple sequence
alignment") design of [experiment
713](../00713-msa-axial-attention-demand-network-part-1/result.md), which forecast six Primary
substations slightly better than the production network. On one national series, looking back does
two jobs: the network can weight the past days whose weather and day type match the target day, and
the network can follow a change in the level of demand between two monthly refits. The Kalman filter
of [experiment 778 (national demand France part 1: data, benchmarks, and a GAM with a Kalman
filter)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md) does the second
job for the additive model, following [Obst, de Vilmarest, and Goude
(2020)](https://arxiv.org/abs/2009.06527) and [de Vilmarest and Goude
(2021)](https://arxiv.org/abs/2110.00334). A placebo that keeps the day before and the week before,
which K1 also reads, but fills the other 12 history rows with random past days tests whether
choosing similar days matters.

## The arms

- **`M`, the axial-attention network:** experiment 713's design with the changes under
  "Architecture".
- **`Q`, the placebo:** `M` with rows 1 and 7 (the day before and the week before the target) kept,
  and the other 12 history rows drawn at random, without repeats, from the days 15 to 365 days
  before the origin, with a fixed seed per origin. `Q` holds the information K1 has, so C2 credits
  the choice of similar days alone.
- **`P`, the full placebo:** `M` with all 14 history rows drawn the same way, run on the four
  screen months only, as a check that the history rows carry information at all.
- **`K`, the read-out without attention:** `M` with the two axial blocks removed, so the forecast is
  the learned similar-day read-out over the 14 history rows (experiment 713's arm `K`).

## Method (planned)

### Architecture

- **The grid:** one sample is one series and one origin. Row 0 is the target day and rows 1 to 14
  are the 14 French calendar days before it, newest first. Each row has 25 columns, one per hour
  of the French day in order; column 25 exists only on the day the clocks go back, and the missing
  hour on the day the clocks go forward is masked. Row 1, the day before the target, is visible
  only up to 06:00 UTC, 2 hours before the origin.
- **Token inputs:** the target row reads experiment 779's inputs, the temperature-history columns
  included: the population-weighted ENS
  mean and member spread of the 8 variables from the 00:00 UTC run of two days before the target
  day, and the date-time columns. Each history row reads the population-weighted ENS mean of the 8
  variables from the first 24 hours of that day's own 00:00 UTC run, the date-time columns, and
  the series' demand divided by its training mean. Every one of those runs is known at the origin,
  so every history row can be built live, unlike experiment 713's history rows, which used weather
  analyses published days later, and the target row and the history rows read one weather
  product. Each region is rescaled to ENTSO-E's basis by experiment 778's trailing ratio.
- **Network:** width 64, experiment 713's weather and date-time encoders, an embedding per series,
  a learned hour-of-day embedding, an age embedding per history row, two axial blocks (attention
  within each day, then across days at each hour, 4 heads each), and experiment 713's similar-day
  read-out with a day-type table extended to French public holidays and bridge days. The output is
  a mixture of three Gaussian components read as 11 quantiles.
- **Series:** France and its 12 regions, as in experiment 779; only France is scored.

### Training regime

- **Steps:** the two steps of experiment 779 (experiment 710's ENS-only recipe), with the same
  settings, embargoes, the 90-day half-life in the fine-tune, and early stopping on one held week in
  12, grouped by valid time. Every row reads ENS from 15 October 2020; nothing is pre-trained on
  station weather.
- **Lockdowns:** the three COVID-19 lockdowns are dropped from every training set.
- **Folds and seeds:** 24 monthly refits from July 2024, seeds 0, 1, and 2, for each of `M`, `Q`,
  and `K`, at the 08:00 UTC origin; `P` on the four screen months. The finalist rule of the series
  plan refits a finalist at both origins for the sealed block.
- **Daily temperature ablation:** `M` refitted with the daily temperature summary that
  experiment 779's ablation ranked best among `T-max`, `T-min`, and `T-mean`, or with `T-mean` if
  `T-mm` ranked best, on the same six winter months with seeds 0, 1, and 2, and read the same
  way. The ablation is exploratory and sets no verdict.
- **Compute:** about 60 GPU-process-hours (0.24 per chain, the time of one fit in experiment 713),
  stop line 75, after one chain is measured. Every fitted
  network and its loss history is saved.

### Measurement

- **Rows, metrics, and screen:** as in experiment 779, with the same advance rule against K1.
- **Sealed block:** no forecast from 1 July 2026 is scored here; the series plan's finalist rule
  decides what is scored there.
- **Leakage through early stopping:** the held validation weeks reach neighbouring samples through
  the 14 history rows, which affects only when training stops.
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
