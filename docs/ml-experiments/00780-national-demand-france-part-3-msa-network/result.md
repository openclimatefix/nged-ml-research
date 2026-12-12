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
  Anything else (not simple). (1) What gets stored: 250 two-step training chains (3 arms, 24
  folds, and 3 seeds, plus a full placebo on the 4 screen folds with 3 seeds, a calendar control
  on the 4 screen folds with 1 seed, and one arm of the daily temperature ablation on 6 winter
  folds with 3 seeds), their forecasts,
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
  are below zero. Small gain: C1's upper bound is not below zero, the plain difference of `M`'s
  MAE and K1's has an upper bound below zero, and C2's upper bound is below zero. Partly supported:
  C1's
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
- **`K`, the read-out without attention:** `M` without the attention layers of its two axial
  blocks, which keep their transition layers, so the forecast is the learned similar-day read-out
  over the 14 history rows (experiment 713's arm `K`).
- **`m-no-doy`, the calendar control:** `M` without the day-of-year columns (`doy_sin` and
  `doy_cos`) in every row, on the four screen months with seed 0 only. The calendar control is an
  interim check and sets no verdict.

## Amendments before the first fit

**These amendments were written after a code review and before any network was fitted.** The plan
above already carries them where a sentence of the plan changed.

**The "small gain" branch of the verdict needs C1's upper bound not to be below zero, rather than
C1's interval to contain zero.** The two wordings differ only when C1's interval lies wholly above
zero while the plain difference and C2 lie wholly below zero. The plan's wording sends that case to
"inconclusive"; experiment 779's scorer sends that case to "small gain", and this experiment follows
experiment 779.

**A calendar control, `m-no-doy`, joins the screen.** `m-no-doy` is `M` without the day-of-year
columns in every row, on the four screen months with seed 0, about 1 GPU-process-hour. The control
is read like experiment 779's controls: an interim contrast against `M` at 95%, resampling ISO
weeks, with an audit triggered when the control's MAE differs from `M`'s by more than 5%. The
control is not a planned contrast and sets no verdict. The chains rise from 246 to 250.

**C1 pairs `M` with K1 seed by seed, and K1's MAE in C1 is the mean of the per-seed MAEs.** That
MAE is 854 MW for K1 issued at 08:00 UTC, the figure experiment 779 reports. The scorer also
reports a second MAE for K1 and for `M`: the MAE of the median averaged over the three seeds, which
is 840 MW for K1.

**The daily temperature ablation runs `m-t-mean`.** Experiment 779's ablation ranked the daily
temperature summaries by MAE, averaged over its four scopes: `T-mm` 1,566 MW, `T-max` 1,642 MW,
`T-min` 1,648 MW, and `T-mean` 1,670 MW. `T-mm` ranked best, so the plan's clause "or with `T-mean`
if `T-mm` ranked best" picks `T-mean`. The launcher refuses any other ablation arm.

**This experiment has no 09:00 UTC twin.** Every arm is issued at 08:00 UTC. If `M` becomes the
finalist, the sealed refit needs a 09:00 UTC arm, and the look-ahead test has to pass at 09:00 UTC
first. A 09:00 UTC arm can read the 00:00 UTC ENS run of the day before on most days, provided
production ingests that run by about 09:00 UTC: Dynamical's ENS store had the day's run complete
between 08:15 and 08:40 UTC on 36 of the 51 days from 23 October to 12 December 2026, and the runs
of 3 to 17 November arrived together at 15:08 UTC on 17 November. On a late day the arm
falls back to the previous run. Production's ENS ingest at about 10:32 UTC reflects its one forecast
a day at midday, not when the data arrives. The 08:00 UTC origin reads the run of two days before
the target day, so this experiment's arms need no fall-back.

**The code departs from the plan's method in 13 places:**

- **Demand is standardised** by each series' mean and standard deviation, as experiment 779 does,
  rather than divided by its training mean, so the network's demand inputs are scaled like K1's.
- **A batch holds 256 samples**, experiment 713's batch size for this network, rather than
  experiment 779's 16,384 rows, because one sample is a grid of 375 tokens.
- **The two steps add no knot penalty**, because the axial-attention network has no monthly offset
  knots for the penalty to act on.
- **A placebo draws only from days with a complete row**, so that no drawn row is empty. Early in
  the training data the pool is small, and `Q` draws 321,750 ages against 324,948 nominal.
- **Arm `K` keeps experiment 713's transition layers** and removes only the attention, as experiment
  713's arm `K` does.
- **Row 1 reads the run of two days before the target day**, at leads 24 to 47 hours. The plan's
  claim that every history row's own run is known at the origin is wrong for row 1, whose own run is
  published at about 09:00 UTC. A missing run falls back to the newest older run that reaches the
  hour.
- **Arm `Q`'s random rows take the age embedding of the row position they fill**, not of their real
  age, so the network cannot tell a drawn row's age from its embedding.
- **The fine-tune always keeps at least one epoch**, because the first epoch always improves on the
  starting loss; experiment 779's code behaves the same way, and experiment 779's audit found it.
- **Attention weights are stored for every seed-0 chain's test month**, not only for the figure
  days, so the figure days can be chosen after the fits.
- **Bridge days get their own day-type prior** in the similar-day read-out: a bridge day attending
  to another bridge day gets the same-type prior, and a bridge day attending to a Saturday gets the
  weekday prior.
- **History weather is held on the device as 16-bit floats** to fit the grid in GPU memory; the
  tests allow an error of 2e-3 for the rounding.
- **Arm `Q`'s contrast against K1 pairs seed s with K1's seed s**, as C1 does for `M`.
- **The launcher and the scorer take a smoke-only `--limit-days` cap**, so that a CPU smoke run
  stays small.

**The Files list below names the real files**, and the chain runs experiment 779's two steps.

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
  day, and the date-time columns. Rows 2 to 14 read the population-weighted ENS mean of the 8
  variables from the first 24 hours of that day's own 00:00 UTC run. Row 1, the day before the
  target, reads the 00:00 UTC run of two days before the target at leads 24 to 47 hours, because
  the run of the day before is published at about 09:00 UTC, after the 08:00 UTC origin. Every
  history row also reads the date-time columns and the series' standardised demand. Every run a
  row reads is known at the origin, so every history row can be built live, unlike experiment
  713's history rows, which used weather analyses published days later, and the target row and
  the history rows read one weather product. Each region is rescaled to ENTSO-E's basis by
  experiment 778's trailing ratio.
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
- **Compute:** about 60 GPU-process-hours for the 250 chains (0.24 per chain, the time of one fit
  in experiment 713), of which about 1 is the calendar control's 4 chains, with a stop line of 75.
  The launcher's `measure` phase fits one chain of `M` alone on the GPU before the screen; its
  hours enter the time log, and its seconds per epoch project the hours of all 250 chains at the
  measured epochs and at every step's epoch cap. Every fitted network and its loss history is
  saved.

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

- **`e00780_settings.py`:** the arms, the grid's shape, and the chains of each phase.
- **`e00780_world.py`:** builds the grid samples of the 13 series from experiment 778's tables.
- **`e00780_model.py` and `e00780_train.py`:** adapt experiment 713's network and train one step.
- **`e00780_chain.py`:** runs one chain's two steps, writes its forecasts, and stores the
  attention weights of every seed-0 chain.
- **`e00780_launch.py`:** runs a phase's chains, logs their hours, holds the stop line, and
  measures one chain.
- **`e00780_lookahead.py`:** checks that every input is known at the origin.
- **`e00780_gate.py` and `e00780_paths.py`:** the review gate, the exit codes, and the import
  paths.
- **`e00780_score.py` and `e00780_report.py`:** score every arm, draw the figures, and print every
  number the page will quote.
- **`test_e00780_world.py` and `test_e00780_network.py`:** the tests of the grid, the network, and
  the tooling.
- **Read:** experiment 778's table, experiment 779's forecasts, and the France study's folder.
- **Written:** `data/ml-experiments/00780-national-demand-france-part-3-msa-network/`.
