---
id: "00750"
slug: gsp-lag-network-ten-seeds
title: >-
  Does averaging 10 seeds of the grid supply point neural network give a lower CRPS than the
  2-seed average that production serves?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores 120 pre-trained, 120 step-2, and 120 fine-tuned
  networks (one arm, 12 folds, 10 seeds) and their forecasts at 13 levels; (2) one design is
  defensible, because the question fixes the network, the folds, and the seeds; (3) it runs
  experiment 740's reviewed scripts unchanged, whose import closure (experiment 669 and the 24
  experiments under it) cannot be named without searching, through a new launcher and a new scorer;
  (4) it touches no serving path and no degradation rule; (5) it changes no contract. The manager's
  brief sets the reviews: an Opus plan review, an Opus code review, a second Opus review of the
  fixed code before the long run, a review of the write-up against the printed report, a prose
  review, and an audit if a trigger fires.
hypothesis: >-
  Averaging the 13 delivery quantiles of 10 seeds of experiment 740's arm R (the lag-enabled
  mixture-density neural network at the 2 grid supply points, trained on the right sign of series
  28) gives a lower CRPS than averaging 2 seeds, which is what production serves, because arm R's
  2 seeds differed by 0.18 points of CRPS at each grid supply point in experiment 740, so seed noise
  is a large share of its error.
prediction: >-
  Written before any fit. At series 28 (Bicker Fen 132kV, D1), the 10-seed average scores at least
  0.03 points of capacity lower CRPS than the mean of the five disjoint 2-seed averages, on valid
  times before 2026-07-01. The pinball loss is convex in the quantile, so the 10-seed average can
  never score worse than the mean of its five 2-seed averages, and the prediction fails if the gain
  is below 0.03 points or its interval includes zero. Series 27 (Walpole 132kV, D6) is predicted to
  gain in the same direction, by an unpredicted amount.
decision_rule: >-
  Two contrasts, each the 13-level CRPS of the 10-seed quantile average minus the mean CRPS of the
  five disjoint 2-seed averages (seeds 0 and 1, 2 and 3, 4 and 5, 6 and 7, 8 and 9), on valid times
  before 2026-07-01: C1 at series 28 and C2 at series 27. Each contrast is read through
  `studies.bootstrap.bootstrap_difference_at_level` with month blocks (8 blocks, 2025-11 to
  2026-06) at 97.5%, a Bonferroni correction over the 2 contrasts. The threshold is 0.03 points of
  capacity, the plan's prediction, because porting the change adds 8 weight files to the bundle and
  5 times the inference passes, which is small but not free. Verdict map for each contrast, written
  before the run: supported if the interval's upper bound is below zero and the point estimate is
  at or below -0.03; small gain if the upper bound is below zero and the point estimate is above
  -0.03; inconclusive if the interval includes zero. The experiment's verdict is C1's verdict, as
  the plan's prediction names series 28; C2 is reported beside it. The reproduction gate comes
  first: seeds 0 and 1, refitted here, must match experiment 740's stored arm R forecasts at all 13
  levels on all 12 folds to a maximum absolute difference of 1e-3 of capacity, experiment 740's
  own reproduction gate, or the experiment stops and reports the gap before any seed from 2 to 9
  is fitted.
benchmark: >-
  The production recipe: the quantile average of arm R's seeds 0 and 1, as experiment 740 stored
  it and as production's 2026-10 bundle serves it. Also month-by-half-hour climatology and the
  production manual heuristic, as experiment 740 stored them for arm R.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median
  (percent of capacity), the MAE and mean error of the median in MW, q05 to q95 coverage, and q01,
  q05, q95, and q99 coverage and pinball loss, per series, by lead band and by month.
date: 2026-12-04
---

**Plan, written before any fit.**

**We ask how much the forecast of the grid supply point (GSP) neural network improves when the
quantiles of 10 training runs are averaged instead of 2.** The neural network forecasts the power at
Bicker Fen 132kV (series 28, D1) and Walpole 132kV (series 27, D6), the two substations where the
transmission grid feeds NGED's distribution network in this project. Each training run starts from a
different random seed, and production averages the quantiles of 2 seeds. In [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the GSP retrain after series 28's
sign repair), the two seeds of the production recipe (arm R) differed by 0.18 points of capacity in
continuous ranked probability score (CRPS) at each GSP. That gap was larger than any effect
experiment 740 tested, so the size of the seed noise sets what later GSP experiments can detect.

**The experiment refits arm R with seeds 0 to 9 on experiment 740's 12 monthly folds and scores the
averages of 1, 2, 3, 5, and 10 seeds.** The 10-seed average is the control for every later GSP
experiment in the 2026-12-04 GSP research plan, and the recipe that a 2026-12 production bundle
would refit on data to 2026-11-30.

## Design

- **One arm, arm R's recipe unchanged, seeds 0 to 9.** The fits run experiment 740's reviewed
  scripts (`e00740_inputs.py`, `e00740_fit.py`, and `e00740_baselines.py`) with no edit, under
  this experiment's own root (`E00740_ROOT`), so nothing under experiment 740's data folder is
  written. The architecture, inputs, schedule, folds, cleaning, and origin are experiment 740's arm
  R, which the Method section of this page will list in full.
- **Reproduction gate.** Seeds 0 and 1 are refitted, not copied, and must match experiment 740's
  stored arm R forecasts at all 13 levels on all 12 folds to 1e-3 of capacity, the tolerance of
  experiment 740's own gate. The GSP research plan of 2026-12-04 proposed 1e-5, but experiment
  740's arm W reproduced experiment 669 only to 1.2e-5, so GPU non-determinism alone could fail a
  1e-5 gate. The largest gap is reported whatever its size.
- **Review markers.** Experiment 740's scripts refuse to run when experiment 740's review markers
  are stale, and they are: commit 04d3c8544 added `Args:` docstring sections to `e00740_common.py`
  and `e00740_fit.py` after the markers were written, and changed no code. A wrapper
  (`e00750_run740.py`) points experiment 740's gate at markers in this experiment's data folder,
  written only after this experiment's code review has checked that diff.
- **Contrasts C1 and C2** are in the front matter. The averages are taken quantile by quantile and
  then sorted, as production does.
- **Readouts outside the verdict.** On the selection months and, separately, on all 12 months: the
  CRPS of each single seed and of the mean over every combination of 2, 3, and 5 seeds and of all
  10 (the seed-count curve); the standard deviation of the single-seed CRPS; and the standard
  deviation of the difference between two disjoint k-seed averages for k of 1, 2, and 5, over every
  split, extrapolated to k of 10 by the fitted power law in k. That last number is the seed-noise
  margin a later two-arm contrast at 10 seeds has to beat, and the month-block bootstrap
  half-width of the disjoint 5-against-5 contrast is reported beside it.
- **Also reported.** The 10-seed average and the production 2-seed average (seeds 0 and 1) against
  climatology and the manual heuristic, by lead band (days 0 to 1, 1 to 3, 3 to 7, 7 to 10, and 10
  to 14) and by month; the normalised mean absolute error (MAE) of the median; the tail table (q01,
  q05, q95, and q99 coverage and pinball loss); the window-edge excess of the median at 09:30,
  12:30, and 15:30 UTC (experiment 742's statistic); the training and validation losses of every
  seed for one fold; and example forecasts against the readings at both GSPs, a day-ahead and a full
  14-day horizon, in winter and in summer.
- **What the selection months guard.** Only valid times before 2026-07-01 decide the verdict. The
  folds from 2026-07 to 2026-10 are scored and reported, as in experiments 669 and 740, and inform
  no choice.

## Standing practices

- **Followed:** monthly refits; cleaned data (experiment 398's flags, as in experiment 740); every
  fitted state file and loss history saved in the data folder; stored forecasts reused (experiment
  740's arm R seeds as the reproduction reference, its baselines as the climatology and heuristic
  rows); tails; loss plots; forecast example plots; a draft pull request; origin-time inputs (the
  origin test of `e00740_fit.py` reruns under this root).
- **Not applicable:** the D15 and D18 cut (both series are GSPs); load-shift scenarios (NGED's event
  log holds no GSP event in the year); the synthetic world gallery (nothing is simulated); the
  avoidable-curtailment cost (experiment 669 reports none for GSPs).
- **Not rerun:** the hidden-power gate of experiment 740 (seed 0 only, fold 2026-03), because the
  code it tests is unchanged and the gate does not depend on the seed list.
- **Weather at the lag times and at the origin:** ECMWF ENS 00:00 UTC runs issued before the origin,
  and the two previous-day CAMS columns, which CAMS publishes at midnight UTC, exactly as in
  experiment 740. Both are available at forecast time.

## Compute

- **120 fits**: pre-training, step 2, and fine-tuning for 12 folds and 10 seeds, one GPU process at
  a time on cores 24 to 29. Experiment 740's arm R spent about 12 GPU-minutes on 24 fits, so the
  estimate is about 1 GPU-process-hour, with a stop line at 2.5.
- **Memory:** experiment 740's fits peaked at 2.6 GB resident and 0.43 GB of GPU memory. Each phase
  runs in a `systemd-run` scope capped at 16 GB with swap off. The scorer streams one seed at a time
  into per-row losses; its expected peak is under 6 GB (12 folds of about 243,000 rows, 13 levels,
  10 seeds held as float32 quantiles is about 0.25 GB per series).
