---
id: "00805"
slug: solar-learned-28-day-correction
title: >-
  Can a small learned model that reads statistics of the last 28 days of forecast errors, and the
  ENS-trained solar network's forecast for the future, beat both that network (arm E0) and its fixed
  28-day correction (arm E0B) on the continuous ranked probability score and on bias?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
status: planned
kind: other
date: 2026-12-14
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (quantile tables of extra monthly E0
  refits, the combiner's feature table, its fitted weights per fold, and corrected quantile tables)
  in the data folder only. (2) More than one design would test the hypothesis (a linear
  log-multiplier model, a small gradient-boosted tree, or a tiny neural network); the plan fixes one
  and asks the plan reviewer to challenge it. (3) Spans code from experiments 666, 788, 792, 795, and
  796, imported unchanged. The combiner, its feature builder, and its driver are new fit code, so
  the full tier applies; the 80 extra E0 fits reuse experiment 795's fit code unchanged. (4) Touches
  no serving path, no degradation rule, and no production package. (5) Changes no contract.
  Reviews: a fresh Opus review of this plan, a fresh Opus review of the new code before the first
  run (markers `code_review`, `smoke_review`, `fixed_code_review`, recorded by the manager), the
  manager's audit, a fresh Opus review of the write-up, and a Sonnet prose review.
hypothesis: >-
  A small learned model (arm L) that reads the ENS-trained solar network's own errors over the last
  7, 14, and 28 days, together with that network's forecast for the target half-hour, and rescales
  the network's 11 quantiles (a multiplier on the level and separate widening factors for the lower
  and upper halves), has a smaller continuous ranked probability score (CRPS) over the 14 origin
  months than both the network (arm E0) and the network with the fixed trailing 28-day multiplier
  (arm E0B), and a smaller bias than both in the four autumn months and in November 2026. The
  mechanism is that the fixed multiplier carries all of the recent bias forward at every lead, which
  helps when the bias persists and harms when it does not, while a learned model can shrink the
  carried bias with lead and with how well the recent errors predicted themselves.
prediction: >-
  Written before any fit. B is the mean over a block's months of the absolute monthly mean error of
  the median, in points of capacity; CRPS contrasts are L minus the comparison arm, so a negative
  value favours L. (1) CRPS(L) - CRPS(E0) over Y: -0.03 (-0.20 to +0.12). (2) CRPS(L) - CRPS(E0B)
  over Y: -0.30 (-0.55 to -0.08), because E0B's CRPS is 0.28 above E0's in experiment 795. (3) B in
  D: E0 5.46, E0B 3.44, L 3.8 (2.5 to 5.0), L-bias 3.7 (2.5 to 5.0). (4) B in K: E0 8.63, E0B 1.65,
  L 4.0 (1.5 to 6.5). L is expected to keep less of the recent bias than E0B in November 2026,
  because the shrinkage that spares the 14-month CRPS also spares that month's persistent error.
  (5) Inside90 over Y for L: 90% (86% to 93%); share above q99 over Y: 1.5% (0.8% to 2.5%). (6) L
  minus L-bias on CRPS over Y: -0.04 (-0.12 to +0.03), so most of any gain comes from the level and
  not from the ranges. (7) Predicted verdict: `partly supported` (bias gain against E0 with CRPS
  non-inferior, but a CRPS gain below the 0.15-point bar, or a bias that does not beat E0B in K).
  The most likely failures are the CRPS bar and the bias contrast against E0B.
decision_rule: >-
  Written before any fit. See the verdict mapping below, which is part of the decision rule. Rows,
  truth, blocks, and the month-block bootstrap are experiment 795's, unchanged (row set
  `solar_origins_2025-09_to_2026-11_v1`): daylight half-hours (sun at least 5 degrees up) of the six
  metered solar farms on 00 UTC runs at leads 12 to 347.5 hours. Y is the 14 origin months 2025-09
  to 2026-10 without experiment 788's data gap; D is the four autumn months (2025-09, 2025-10,
  2026-09, 2026-10); K is the runs of 2026-11-01 to 2026-11-27, scored once after the facts of Y and
  D are committed. Intervals resample the four origin blocks of each month, 20,000 resamples, one
  set of draws for every arm, RNG seed 805, each draw's deviation inflated by the square root of
  4/3. Four deciding contrasts at 98.75% (Bonferroni across four): CRPS L minus E0 over Y, CRPS L
  minus E0B over Y, B(E0) minus B(L) over D, and B(E0B) minus B(L) over D. Non-inferiority margin
  +0.10 CRPS points (as in experiment 796; 1.4% of E0's 7.09). Smallest CRPS gain worth porting
  against E0: 0.15 points (2.1% of E0's 7.09 over Y), because L adds a stage that needs 43 days of
  stored forecasts, observed power under a day old, and at least eight months of stored forecasts to
  train on. Smallest bias gain worth porting: 1.0 point of capacity on B in D, as in experiment 795.
benchmark: >-
  Arm E0 (the 11-input network trained and fed on ENS, seeds 310 to 319) and arm E0B (E0 times its
  trailing 28-day ratio), both from experiment 795's stored quantile tables. Descriptive: L-bias (L
  restricted to a multiplier on the level), L-nocal (L without the month inputs), E0R of experiment
  796 (E0 with a trailing spread scaling), and a month-by-half-hour climatology.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight CRPS (twice the mean pinball loss over the 11 quantile levels), the bias statistic B, the
  mean absolute error (MAE) of the median, inside90, and the share above q99, all in points of
  stored effective capacity or percent as defined on this page.
---

PLAN ONLY. The sections below are written before any fit or score.

We ask whether a small learned model can use the last 28 days of a solar forecast's own errors to
correct that forecast better than a fixed rule does. The forecast is experiment 795's arm E0, a
neural network that forecasts the power of six metered solar farms from the ENS ensemble weather
forecast, as 11 quantiles from the 1st to the 99th percentile. The fixed rule is arm E0B, which
multiplies every quantile by the ratio of observed power to E0's median over the last 28 days. E0B
cut the November 2026 bias from 8.63 to 1.65 points of capacity, but it raised the 14-month CRPS
from 7.09 to 7.37 and its 90% ranges held 98.4% of observations in November 2026. The maintainer
expects production to have observed power less than a day old, so a correction from recent errors
is feasible. The new model (arm L) reads several descriptors of the recent errors and the
forecast for the target half-hour, and outputs a level multiplier and two widening factors.

## Design

**The combiner is a log-linear model of three factors, fitted by minimising the pinball loss of
the corrected quantiles.** For one scored row (a farm, a 00 UTC run, and a valid time), E0 gives
quantiles q_1 to q_11 with median q_6. The corrected quantiles are `q'_k = m * (q_6 + s_side(k) *
(q_k - q_6))`, clipped to 0 and to the farm's capacity and then sorted, where `side(k)` is lower
for q01 to q40 and upper for q60 to q99, and the median is `q'_6 = m * q_6`. The three factors are
`log m`, `log s_lower`, and `log s_upper`, each a linear function of the features plus an intercept.
Arm L-bias fixes both widening factors at 1 and learns `log m` only, which separates the level
effect from the effect on the ranges. Arm E0B is the case with `log m` equal to the clipped log
ratio of the last 28 days and the widening factors equal to 1, so L contains E0B; L also contains
E0, with all weights zero.

**The features use only observations and forecasts that were available at the run.** Every row's
cutoff is its run time minus 12 hours, so the latest observed valid time it may use is 12:00 UTC on
the day before the run, which is experiment 795's rule for E0B (the run time plus 12 hours is the
origin, and the window ends 1 day before it). A forecast row enters a window only if its own run
is before the row's run. A window needs at least 50 daylight rows, as in E0B; a feature whose window
holds fewer takes the value that means "no information" (log ratio 0, shares 0.05, difference 0),
which makes L reduce to E0 for that feature. The 19 features are:

- **Past level (7 features).** The log of the clipped ratio of observed power to E0's median, summed
  over the window's daylight half-hours, for windows of 7, 14, and 28 days (clip [0.5, 2.0] as in
  E0B); the mean difference (observed minus median, in points of capacity) over the same three
  windows; and the 28-day log ratio computed only over the half-hours in the row's lead band (days
  0 to 1, 2 to 4, 5 to 9, 10 to 14) and hour-of-day bucket (before 09:00, 09:00 to 15:00, and after
  15:00 UTC), which falls back to the pooled 28-day log ratio when the cell holds fewer than 100
  rows.
- **Past spread (6 features).** The share of window observations above the row's stored q95 minus
  0.05, and the share below q05 minus 0.05, for the 7-day and 28-day windows (4 features); the
  standard deviation of the 28-day errors (in points of capacity divided by 100); and the log of
  the ratio of the 28-day mean absolute error to the mean width q95 minus q05 of the window's
  forecasts.
- **Forecast for the target (6 features).** The row's q50 and its width q95 minus q05 (both divided
  by the farm's capacity), the lead in days (minus 7, divided by 7), the sine of the sun's
  elevation, and the sine and cosine of the month of the year.
- Features are standardised with the training mean and standard deviation. L-nocal drops the month
  sine and cosine (17 features), which is the control for calendar memorisation.

**The effective parameter count is at most 60, and a ridge penalty shrinks the weights towards
E0.** L has 3 outputs times (19 weights plus an intercept) = 60 parameters; L-bias has 20; L-nocal
has 54. The penalty is λ times the squared weights (intercepts excluded) added to the mean pinball
loss. A linear model is chosen because the training set holds 6 farms and a few hundred origin-days
to a few thousand origin-days of farm series, so a model with hundreds of parameters would fit the
noise of single weather regimes. A gradient-boosted tree or a tiny neural network would also fit
the aim and cost more parameters; the plan reviewer is asked to challenge the choice. The
optimiser is Adam (learning rate 0.05, 300 full-batch steps, weights initialised at zero, so every
fit is deterministic), in torch 2.15.0 on the CPU.

**λ is chosen on the last 61 days of each fold's training window.** The grid is 1e-4, 1e-3, 1e-2,
and 1e-1. For each fold, a first fit trains on rows whose valid time is before the start of the
61-day window and scores the window's rows; the λ with the smallest mean pinball loss is then
refitted on all training rows with the same 300 steps. The chosen λ and the number of weights above
0.05 in absolute value are printed for every fold and arm.

## Training data and folds

**The combiner trains only on out-of-fold E0 forecasts, with an embargo equal to the E0B cutoff.**
Experiment 795 stored E0's seed-averaged quantiles for the runs of each month from 2025-08, each
from a network refitted on the first day of that month (refit age 0). Those 16 refits give out-of-
fold forecasts from 2025-08-01, and a window of 28 days needs another month, so training rows could
start only in September 2025. The fold of September 2025 would then have 1 month to train on. This
experiment therefore adds 8 monthly E0 refits, 2024-12-01 to 2025-07-01, with experiment 795's fit
code and recipe unchanged (10 seeds, 310 to 319), the same ENS inputs, and the same cleaned observed
power. ENS runs and observed power exist from 2024-04-01. The 2024-12-01 refit feeds the windows of
2025-01 and is not trained on. Training rows are the daylight half-hours of 00 UTC runs from
2025-01-01 (the first run with a full 28-day window of stored forecasts), at leads 12 to 347.5
hours, with a full row set as in experiment 795.

**Fold f is one origin month, and its combiner sees only rows whose valid time is at most the
cutoff of the fold's first run.** The cutoff is 00:00 UTC on the fold's first day minus 12 hours.
Training rows are therefore the rows from runs before the fold with valid time at most that cutoff,
which excludes the last 14.5 days of each earlier run's horizon, because its observations were not
yet known. Expected sizes, to be printed as exact counts of origin-days, farm-days, and rows for every
fold: the fold of September 2025 has about 240 origin-days (1,440 farm-days, about 0.39 million
rows) and the fold of November 2026 about 670 origin-days (4,000 farm-days, about 1.08 million rows).
The 15 folds are refitted monthly, as the standing practice says; each arm (L, L-bias, L-nocal)
fits once per fold.

**K stays confirmatory.** Every combiner is fitted before any score, because each uses only rows
from before its fold. The scorer refuses to run `--part confirm` until the committed `facts_dev.json`
equals the stored one, as in experiment 795, and K is scored once.

**Extra refits are weaker networks.** The refit at 2025-01-01 trains on about 9 months of ENS
history, against 17 months at 2025-09-01 and 28 months at 2026-11-01. The combiner therefore learns
partly from forecasts of a weaker network than the network it corrects. The write-up states this and
prints the monthly CRPS of the extra refits beside the 795 refits.

## Contrasts and verdict mapping

**Contrasts, pre-registered.** The deciding contrasts are the four named under "decision_rule".
Reported with 95% intervals and deciding nothing: CRPS and MAE of L minus L-bias over Y and D; L
minus L-nocal on CRPS over Y (a gap above 0.05 means calendar inputs matter and caps the verdict at
`partly supported`); B over Y; inside90 and the share above q99 over Y, D, and K; the same contrasts
over Y outside D (Y10); and per-month contrasts. Calibration conditions on point estimates over Y:
inside90 between 85% and 95%, and the share above q99 at most 2.5%.

**Terms.** A contrast "gains" when its inflated interval excludes zero in L's favour, "loses" when
it excludes zero against L, and is "non-inferior" on CRPS against E0 when the upper bound of the
interval of L minus E0 is below +0.10.

**Verdict mapping (first match).**

- **(a) `invalid`:** any leakage found.
- **(b) `inconclusive`:** a control fails (a look-ahead assertion, reproduction of E0's, E0B's, and
  experiment 796's E0R numbers to 0.001 points, the sanity check of the extra refits, or the
  all-weights-zero check), fewer than 3 non-empty blocks in a scored month, or a stop line reached
  before every deciding fit exists.
- **(c) `refuted`:** L loses to E0 on CRPS over Y and does not gain on B in D against E0.
- **(d) `supported`:** the CRPS contrasts of L against E0 and against E0B over Y both gain; the
  point estimate of the first is at most -0.15; both bias contrasts over D have point estimates of
  at least +1.0 (against E0) and at least 0 (against E0B), with the first gaining and the second not
  losing; in K the point estimates favour L against both E0 and E0B on B and on CRPS; both
  calibration conditions hold; the contrasts of L against L-nocal and L-bias do not change the
  conclusion (`partly supported` cap above).
- **(e) `small gain`:** every condition of (d) holds except that the point estimate of the CRPS
  contrast against E0 lies between -0.15 and 0, or the bias gain over D is between 0 and 1.0.
- **(f) `partly supported`:** L is non-inferior to E0 on CRPS over Y and gains on B in D against E0,
  but (d) and (e) fail. The verdict sentence names every failed condition.
- **(g) `not supported`:** L is not non-inferior to E0 on CRPS over Y, or does not gain on B in D
  against E0, and (c) does not apply.

**No arm, threshold, month, or row filter changes after the first score of a block.** A later
reading is labelled post hoc and reported after the registered one.

## Production port check

**A production version needs stored forecasts and fresh observed power, and falls back to E0 when
either is missing.** It must store E0's 11 quantiles for every 00 UTC run, farm, and daylight
half-hour, for at least 43 days before the run (28 days of window plus 14.5 days of lead, since a
valid time in the window is covered by up to 14 earlier runs), and the farm's observed power through
12:00 UTC on the day before the run. For training the combiner monthly it also needs at least 8
months of stored forecasts, which the production repository does not hold today, so the first port
would start with experiment-time forecasts. When observed power is late, a feature whose window
holds fewer than 50 daylight rows takes its no-information value, so a total outage returns E0
exactly. A single missing day shrinks windows but cannot break the correction. The combiner's
weights are a file of at most 60 numbers per arm per month.

## Look-ahead, checks, and standing practices

**Checks before any score.** Every feature row stores its window's latest observed valid time and
latest forecast run; an assertion fails the phase unless both are before the row's cutoff and the
row's run. A brute-force rebuild of the features of 60 rows (the first, middle, and last run of
each of 20 origin months, six farms) from the stored tables with explicit filters must match the
stored features to 1e-9. A known-answer check rebuilds E0B's corrected quantiles from the log-ratio
feature and must reproduce experiment 795's E0B CRPS and B to 0.001 points. A unit test places
the fold start mid-month. The extra refits must reproduce experiment 795's stored E0 table of
2025-09-01 to 0.10 points of mean error when refitted with seed 300, as in experiment 795.

**Practices followed.** Monthly refits; cleaned data (the `substation_zero` flags enter through
experiment 666's observed power) and the number of rows dropped per fold; model files and fit
histories saved (the weights per fold and per arm, the λ grid losses, and the training and
validation loss of each fit, plotted for one fold with solid lines for training and dashed lines
for validation); a climatology row; tails (q01, q05, q95, q99) and the median minus the mean
forecast; a day-ahead forecast and a 14-day horizon against observed power; a draft pull request; a
per-phase time log; no `# ty: ignore` in new code. The example-forecast figure draws its run and
farm from a private file in the data folder, labels the farm anonymously, and shows days after the
run, never dates.

**Advice followed.** Experiment 795: compare any bias fix with a trailing 28-day multiplicative
correction of E0 (E0B is the control); experiment 796: factors for the lower and upper half
separately, and do not expect a spread scaling to improve E0's CRPS over the 14 months (E0R changed
it by +0.006), so the plan expects any CRPS gain of L to come from the level; experiment 796's
margin of +0.10 is kept. **Departs from:** none.

**The GB demand queue is lower priority.** The maintainer ruled on 2026-12-14 that these solar
experiments run ahead of the GB demand work.

## Compute, memory, and stop lines

- **GPU.** The 80 extra E0 fits take about 23 seconds each, 0.5 GPU-process-hours; plan on 0.6,
  warn at 1.0 and stop at 1.5. One GPU process on cores 8 to 13 in one `systemd-run` scope with
  `MemoryMax=12G`. The combiner uses no GPU.
- **CPU.** About 225 combiner fits (15 folds, 3 arms, 4 values of λ for the selection fit and one
  refit each, less the 15 selection fits shared across arms for the cached features) at about 10
  seconds each on 6 cores, and about 1 hour for the feature tables: plan on 4 CPU-process-hours, warn
  at 6, stop at 10.
- **Memory.** The training table peaks at about 1.1 million rows of 40 `float32` columns, 0.2 GB;
  scoring streams one fold at a time. Expected peak under 6 GB, capped at 12 GB, to be measured.
- **Wall clock.** About 6 hours from the first marker.

## Method

To be completed in the write-up.

## Files

To be completed in the write-up.
