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
  0.03 points of capacity lower CRPS than the mean over all 45 pairs of seeds of the 2-seed
  average, on valid times before 2026-07-01. Each seed's quantiles are sorted, so the pinball loss,
  which is convex in the quantile, guarantees a gain of at least zero on every row; the question is
  only the size. The prediction fails if the gain's interval lies wholly above -0.03, closer to
  zero. Series 27 (Walpole 132kV, D6) is predicted to gain too, by an unpredicted amount.
decision_rule: >-
  Two contrasts, each the 13-level CRPS of the 10-seed quantile average minus the mean CRPS over all
  45 pairs of seeds of the 2-seed quantile average, on valid times before 2026-07-01: C1 at series
  28 and C2 at series 27. Each contrast's interval is point plus or minus z times the square root of
  the sum of two variances, at 97.5% (a Bonferroni correction over the 2 contrasts). The data
  variance comes from a month-block bootstrap of the per-row contrast (`studies.bootstrap`, 8
  blocks by origin month, 2025-11 to 2026-06, one pseudo-seed). The seed variance comes from a
  delete-one-seed jackknife: for each left-out seed, the 9-seed average minus the mean over the 36
  pairs without that seed, rescaled to a 10-seed contrast by the factor (1/10 - 1/2) / (1/9 - 1/2)
  that the model CRPS(k) = A + B/k gives. The threshold is 0.03 points of capacity, because porting
  the change adds 8 weight files to the bundle and 5 times the inference passes, which is small but
  not free. Verdict map for each contrast, written before the run: supported if the interval's upper
  bound is at or below -0.03; refuted if its lower bound is above -0.03; inconclusive if the
  interval contains -0.03. The experiment's verdict is C1's, as the prediction names series 28; C2
  is reported beside it. No seed is excluded. The reproduction gate comes first: seeds 0 and 1,
  refitted here, are compared with experiment 740's stored arm R forecasts at all 13 levels on all
  12 folds; a largest absolute difference of at most 1e-4 of capacity passes, one from 1e-4 to
  1e-3 continues and is reported as a loose reproduction, and one above 1e-3 stops the experiment
  before any seed from 2 to 9 is fitted.
benchmark: >-
  The production recipe: the quantile average of arm R's seeds 0 and 1, refitted here (experiment
  740's stored copies, which production's 2026-10 bundle serves, are used only for the
  reproduction gate, and differ from the refits by the gate's reported gap). Also
  month-by-half-hour climatology and the production manual heuristic, as experiment 740 stored
  them for arm R.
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
  scripts (`e00740_inputs.py` and `e00740_fit.py`) with no edit, under
  this experiment's own root (`E00740_ROOT`), so nothing under experiment 740's data folder is
  written. The architecture, inputs, schedule, folds, cleaning, and origin are experiment 740's arm
  R, which the Method section of this page will list in full.
- **Reproduction gate.** Seeds 0 and 1 are refitted, not copied, and compared with experiment
  740's stored arm R forecasts at all 13 levels on all 12 folds: at most 1e-4 of capacity passes,
  1e-4 to 1e-3 continues as a loose reproduction, and above 1e-3 stops. The GSP research plan of
  2026-12-04 proposed 1e-5, but experiment 740's arm W reproduced experiment 669 only to 1.2e-5, so
  GPU non-determinism alone could fail a 1e-5 gate. Experiment 740's own gate allowed 1e-3 on 11
  research levels; this gate covers all 13. The torch, CUDA, and driver versions are recorded
  beside experiment 740's.
- **The refitted seeds feed every average.** Seeds 0 and 1 enter the averages as refitted here, so
  every seed comes from one code path.
- **Review markers.** Experiment 740's scripts refuse to run when experiment 740's review markers
  are stale, and they are: commit 04d3c8544 added `Args:` docstring sections to `e00740_common.py`
  and `e00740_fit.py` after the markers were written, and changed no code. A wrapper
  (`e00750_run740.py`) points experiment 740's gate at markers in this experiment's data folder,
  written only after this experiment's code review has checked that diff.
- **Contrasts C1 and C2** are in the front matter. The averages are taken quantile by quantile and
  then sorted, as production does.
- **Seed-noise margin for later GSP experiments, fixed before the fits.** The margin is the seed
  part of a null contrast between two arms of 10 seeds each: z at 98.75% (the level of a later
  2-contrast Bonferroni family) times the standard deviation, over all 126 disjoint splits of the
  10 seeds into two groups of 5, of the CRPS of one group's average minus the other's, times the
  square root of 5/10. It is computed per series, on the 13-level CRPS, on the selection months,
  and that selection-month number is the one carried forward. The square-root scaling assumes the
  spread shrinks as one over the square root of k, which is conservative. The exponent fitted to the
  same statistic at k of 1, 2, and 5 is reported as a sensitivity. The margin belongs to arm R: in
  experiment 740, arm W's two seeds differed by 0.03 and 0.007 points against arm R's 0.18.
- **Seed-count readouts outside the verdict.** On the selection months and, separately, on all 12
  months: the CRPS and normalised mean absolute error (MAE) of the median of each single seed, per
  GSP; the CRPS of the mean over every combination of 2, 3, and 5 seeds and of all 10 (the
  seed-count curve), each with a month-block interval from `bootstrap_absolute`; the standard
  deviation of the single-seed CRPS; the cross-check 0.8 times (mean single-seed CRPS minus mean
  2-seed CRPS), which estimates the same gain as C1 under the model CRPS(k) = A + B/k; the best
  validation loss of every seed and fold; and C1 and C2 recomputed without the worst seed, as a
  readout only.
- **Also reported.** The 10-seed average and the production 2-seed average (seeds 0 and 1) against
  climatology and the manual heuristic, by lead band (days 0 to 1, 1 to 3, 3 to 7, 7 to 10, and 10
  to 14) and by month; the normalised mean absolute error (MAE) of the median; the tail table (q01,
  q05, q95, and q99 coverage and pinball loss); the window-edge excess of the median at 09:30,
  12:30, and 15:30 UTC (experiment 742's statistic); the training and validation losses of every
  seed for one fold; and example forecasts against the readings at both GSPs, a day-ahead and a full
  14-day horizon, in winter and in summer, with the 10 single seeds' medians drawn behind the
  10-seed average so the seed spread is visible.
- **What the selection months guard.** Only valid times before 2026-07-01 decide the verdict. The
  folds from 2026-07 to 2026-10 are scored and reported, as in experiments 669 and 740, and inform
  no choice. The scorer asserts that every selection row comes from a fold of 2026-06 or earlier,
  that all 10 seeds hold the same rows (an anti-join both ways), and reports the rows in each month
  block; the June block is smaller, because its late origins' valid times run into July.
- **Truth.** The cleaned readings with experiment 398's flags and series 28 right-signed, read
  through experiment 740's `cleaned_truth` under arm R, exactly as experiment 740 scored arm R.
- **Out of scope.** The 2026-12 production bundle (arm R refitted on data to 2026-11-30, 10 seeds,
  through `e00740_bundle.py`) is the production session's export; this experiment measures what
  10 seeds gain and does not build it.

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
  into per-row losses; its expected peak is under 6 GB (about 260,000 rows per series over the
  year, 13 levels, and 10 seeds held as float32 quantiles is about 0.14 GB per series).
