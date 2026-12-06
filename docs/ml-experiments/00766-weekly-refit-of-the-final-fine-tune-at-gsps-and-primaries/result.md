---
id: "00766"
slug: weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries
title: >-
  Does refitting only the last training stage every week, instead of every month, make the grid
  supply point neural network and Primary substation neural net v1 forecast demand better?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
  - lagged-power-and-error-correction
status: finished
verdict: inconclusive
kind: change
protocol: demand-v2
size: >-
  Anything else. (1) It stores about 2,100 fitted stage-3 network state files (about 1,760 at the
  grid supply points, about 175 in the Primary weekly arm, and up to 155 in the Primary placebo),
  their forecasts at 13 levels, per-row score tables, and loss histories, all in the data folder
  only. (2) More than one design would test the hypothesis: the weekly fit could start
  from stage 2 or from the previous week's fit, the placebo could change the seed or the row
  order, and the first week could be refitted or reused; the plan fixes one of each and gives the
  reason. (3) It patches the cut-off schedule inside experiment 760's import closure of experiment
  669 and 574 code, and inside experiment 677's step-5 chain as experiments 754 and 759 run it, and
  the callers of those closures cannot be named without searching. (4) It touches no serving path
  and no degradation rule. (5) It changes no contract. Reviews, set by the manager's brief: an Opus
  plan review, an Opus code review, a second Opus review of the fixed code if the first finds many
  problems, a smoke test on the real device, an Opus results review that re-derives the headline
  numbers, an Opus review of the write-up against the printed report, an Opus prose review, and an
  audit if a trigger fires. Sonnet agents write the code and the write-up.
hypothesis: >-
  Refitting only the final fine-tune (stage 3) every 7 days from each fold's stored stage-2
  network, instead of once at the start of the month, lowers the 13-level CRPS of the grid supply
  point neural network (arm R) at series 28 and of Primary substation neural net v1 at the six
  Primaries metered in signed MW, at lead days 0 to 5. The level offsets in the readings last a
  few weeks (experiment 748 measured a week-to-week correlation of 0.67 in the error of the median
  at series 28 and a month-to-month correlation of 0.19), so a fine-tune whose newest training row
  is at most 7 days old can follow offsets that a fine-tune up to 30 days old misses.
prediction: >-
  Written before any fit. W1 (weekly minus monthly, series 28, lead days 0 to 5, 20 development
  folds, 10-seed average) has a point estimate between -0.02 and -0.15 points of effective
  capacity, best guess -0.07, smaller than the 0.13 to 0.19 points of experiments 87, 510, and 511,
  because arm R already reads two power lags at least 3.5 hours old that carry part of the recent
  level. W2 (weekly minus monthly, pooled six signed-MW Primaries, lead days 0 to 5, 8 development
  folds, 5-seed average) has a point estimate between 0.00 and -0.08, best guess -0.03, because
  Primary NN v1's lags are at least 24 hours old and its fine-tune drops the newest 7 days. The
  effect on the origins of days 7 to 31 of each month alone is about four thirds of the all-origin
  effect, because the first 7 origins of each month are forecast by the same network in both arms.
  The placebo P (weekly refits on the month-start rows with a new training seed) differs from the
  monthly control by less than 0.03 points at series 28. The range of the monthly mean error of the
  median at series 28 over the 20 development folds shrinks by 5 to 20 MW from its monthly-refit
  value. Predicted verdict: `partly supported` (W1 a gain, W2 not resolved), with `small gain`
  about as likely.
decision_rule: >-
  Two counted contrasts, each the 13-level CRPS of an arm's seed-averaged quantiles (the mean of
  the seeds' quantiles, level by level, sorted within the row) minus the monthly control's
  seed-averaged quantiles, on the same rows and the same seeds, all origins of each fold's month.
  W1: grid supply point arm W minus experiment 760's stored arm R, series 28, lead days 0 to 5
  (lead hours 0 to 144 from the 12:00 UTC contract origin), development folds 2024-11 to 2026-06
  (valid times before 2026-07-01, 20 origin-month blocks), seeds 0 to 9. W2: Primary arm W minus
  Primary NN v1's stored monthly fits (experiment 754's arm C and experiment 759's arm P0), pooled
  over the six signed-MW Primaries, lead days 0 to 5, the 8 development refits 2024-11, 2024-12,
  2025-01, 2025-03, 2025-11, 2026-02, 2026-04, and 2026-06, seeds 0 to 4. Each interval is the
  point plus or minus z = 2.2414 (the two-sided 97.5% normal quantile, a Bonferroni correction over
  the 2 counted contrasts) times the square root of the sum of the month-block bootstrap variance of
  the per-row contrast (blocks by origin month, 20,000 resamples) and the delete-one-seed jackknife
  variance taken on the paired difference, because the weekly arm and the control share stages 1
  and 2 and the seed at every fit, as experiment 760's `e00760_stats.contrast` computes it. The
  porting threshold T is 0.05 points at series 28 and 0.03 points pooled at the six, the GSP
  research plan's thresholds, because a weekly refit adds a scheduled training job to production.
  Reading of each contrast: "gain" if the upper bound is below 0 and the point is at or below -T;
  "small gain" if the upper bound is below 0 and the point is above -T; "harm" if the lower bound
  is above 0; "ruled out" if the lower bound is above -T and the upper bound is at or above 0;
  "unresolved" otherwise. Verdict, first rule that applies: (1) `invalid` if a look-ahead test or
  the hidden-power gate fails; (2) `failed` if the reproduction gate fails at either network and its
  cause cannot be fixed before any score is read; (3) `supported` if both contrasts read "gain";
  (4) `partly supported` if exactly one reads "gain"; (5) `small gain` if neither reads "gain" and
  at least one reads "small gain"; (6) `refuted` if both read "ruled out" or "harm"; (7)
  `inconclusive` otherwise. Port rule: a weekly stage-3 job is recommended for a network only if
  its contrast reads "gain", the sign of the same contrast on the sealed block is negative, and the
  seam check below does not flag. The sealed block (grid supply point folds 2026-07 to 2026-11 and
  the Primary refit 2026-08) is scored once, after the development verdict is committed, and can
  veto a port but cannot create one. Replication of experiments 87, 510, and 511: "replicates" if
  W1 (for experiment 87's supply points) or W2 (for experiments 510 and 511's Primaries) reads
  "gain" and its interval contains -0.13; "smaller" if its upper bound is above -0.13 and below 0;
  "does not replicate" if its interval contains 0. Stop and ask the manager at 6.0
  GPU-process-hours.
benchmark: >-
  The monthly control at both networks, read from stored forecasts and never refitted: experiment
  760's arm R (the lag-enabled grid supply point mixture-density neural network, stage 3 fitted at
  00:00 UTC on the first day of each fold's month, 25 folds, seeds 0 to 9), and Primary NN v1
  (experiment 677's step-5 network with the two CAMS columns at zero, experiment 754's arm C at
  refits 2025-11, 2026-02, 2026-04, 2026-06, and 2026-08, and experiment 759's arm P0 at refits
  2024-11, 2024-12, 2025-01, and 2025-03). Also the month-by-half-hour climatology that experiment
  760 refitted at every fold, as a reference row.
row_set_id: gsp_extended_folds_2024_11_to_2026_11_daily_12utc+primary_p0_eight_refits_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW; each Primary's own
  capacity as experiment 754 defines it), as 2 times the mean pinball loss over NGED's 13 delivery
  quantile levels, at lead days 0 to 1, 1 to 3, 3 to 7, 7 to 14, and 0 to 5. Also the normalised
  MAE of the median, the mean error of the median in MW per fold, the median minus the mixture
  mean, q01, q05, q95, and q99 coverage and pinball loss, the threshold-weighted CRPS above each
  series' 90th percentile, cold winter nights, the weekly seam excess defined in the plan, the
  window-edge excess of the median at 09:30, 12:30, and 15:30 UTC, and the mean absolute second
  difference of the median.
date: 2026-12-05
best_arm: >-
  M, the monthly stage-3 refit, which is the control. Weekly arm W is not distinguishable from M at
  series 28 and is no better at the six signed-MW Primaries.
headline: >-
  Weekly stage-3 refit minus monthly (CRPS, points of capacity, lead days 0 to 5, 97.5% interval):
  series 28 -0.058 [-0.165, +0.049], 20 folds, 10 seeds, reading "unresolved" (the interval holds
  both 0 and -0.13); six signed-MW Primaries +0.017 [-0.014, +0.048], 8 refits, 5 seeds, reading
  "ruled out". The weekly-refit placebo scores -0.007 at series 28 and +0.010 at the six. Sealed
  block: -0.022 at series 28 over 5 folds and -0.478 at one Primary refit, neither of which can
  establish an effect.
lessons: >-
  The gain from a weekly refit in experiments 87, 510, and 511 is ruled out at the six Primaries,
  and at series 28 the data cannot tell that gain from no gain. The series-28 average rests on one
  fold (2025-10), where the weekly refits chased a falling level and lost 0.616 points; dropping
  that fold alone turns the reading into "gain" (-0.097 [-0.165, -0.029]), a post hoc result. The
  gain does not grow with the share of newer training rows, and at the day-14 fits the weekly
  refit's gain equals the placebo's.
take_home_message: >-
  Refitting only the last training stage every week, instead of once a month, did not give a
  reliable improvement, so this experiment gives no reason to add a weekly job to production. At
  the six Primary substations the weekly refit was no better, and a gain of 0.03 points or more is
  ruled out. At the grid supply point that the experiment counts, the weekly refit scored 0.058
  points better on average, but the data cannot tell that gain from none, and one month decides how
  large it looks. The gain also does not grow with the amount of newer data, so it probably is not
  the newer data that helps; the networks already read recent power as inputs, which is an untested
  explanation. A later experiment could test a refit that starts only when the recent errors show a
  level offset, and could count more grid supply points.
advice:
  - >-
    Do not add a weekly stage-3 refit to production for the grid supply point network or Primary
    NN v1 on this evidence: the Primary gain of 0.03 points or more is ruled out and the series-28
    gain is unresolved (Checks, first bullet; Figures, "W minus M by lead band").
  - >-
    Before trusting a refit-cadence gain, run a placebo that swaps the network every week without
    newer rows, and compare the gain at each fit day with it: here the day-14 gain equals the
    placebo's (Checks, mechanism bullet).
  - >-
    Report the leave-one-fold-out reading beside any contrast built from 20 monthly folds, because
    dropping fold 2025-10 alone changes the series-28 reading from "unresolved" to "gain" (Checks,
    leave-one-out bullet).
  - >-
    Report a sealed block with its number of folds and its interval type: one Primary refit has no
    month-to-month variance, so its interval of -0.478 [-0.599, -0.356] reflects seeds only
    (Caveats).
production_status: not-for-production
adopted_in: none
---

**Refitting only the last training stage every week, instead of once a month, did not give a
reliable improvement, so this experiment gives no reason to add a weekly job to production.** Scores
are in points, where a point is 1% of a substation's effective capacity in the continuous ranked
probability score (CRPS), and a lower score is better. At the six Primary substations that the
experiment counts, the weekly refit was no better than the monthly refit, and a gain of 0.03 points
or more is ruled out. At the one grid supply point that the experiment counts, Bicker Fen 132kV
(series 28), the weekly refit scored 0.058 points better on average. The data cannot tell that gain
from no gain, and one month of the 20 decides how large the gain looks. The gain also does not grow
with the amount of newer training data, which suggests that the newer data is not what helps. One
untested explanation is that both networks already read recent power as inputs. A later experiment
could test a refit that starts only when recent errors show a level offset, and could count more
grid supply points.

**We asked whether the forecast improves when the last of three training stages is refitted every 7
days instead of once a month.** The two networks are the grid supply point neural network (arm R of
[experiment 760](../00760-gsp-extended-folds-arm-r-family/result.md), at series 28 and series 27)
and Primary substation neural network v1 (Primary NN
v1). Production refits all three stages once a month. The error of the median forecast at series 28
keeps its sign for a few weeks and loses it from one month to the next ([experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md)), so a network refreshed
every week might follow those offsets better. Earlier experiments on other forecast models found a
gain of 0.13 to 0.19 points from weekly refitting ([experiment
87](../00087-bg2-best-guess-assembled-with-drop-one-ablations/result.md), [experiment
510](../00510-lagless-demand-network-weekly-finetune-and-recency-weights/result.md), and [experiment
511](../00511-lagless-network-refit-cadence-half-life-and-mixed-pretraining/result.md)). We refitted
only stage 3, starting from the stored stage-2 weights, so the weekly arm and the monthly control
share every earlier weight. A placebo arm swapped the network every week without giving it any newer
row. A negative contrast means the weekly arm scored better.

**The verdict is `inconclusive`, the pre-registered mapping of "unresolved" at series 28 and "ruled
out" at the six Primaries.** The sealed block was scored once, after the development verdict was
committed in commit 477b494df, and could not change the verdict. The sealed block is the five
newest grid supply point folds and the newest Primary refit, held back until the verdict was fixed.

- **Arms:** M is the monthly stage-3 control, read from stored forecasts. W is the weekly refit. P
  is the placebo, with weekly refits on month-start rows and a new training seed each week.
- **Rows:** 163,812 scored rows at series 28 (20 development folds, 2024-11 to 2026-06) and 411,205
  at the six signed-MW Primaries (8 development refits). Arm W used 10 seeds at the grid supply
  points and 5 at the Primaries; arm P used 10 and 5.
- **W1, series 28, W minus M:** -0.058 [-0.165, +0.049], reading "unresolved". The interval holds 0
  and also holds -0.13, so the data cannot tell a gain of 0.13 points from no gain.
- **W2, six Primaries, W minus M:** +0.017 [-0.014, +0.048], reading "ruled out". The interval
  excludes -0.13 and excludes the porting threshold of -0.03.
- **Absolute CRPS, lead days 0 to 5:** series 28, M 10.052, P 10.045, W 9.994. Six Primaries, M
  2.547, P 2.556, W 2.563.
- **Placebo P minus M:** -0.007 [-0.030, +0.015] at series 28 and +0.010 [-0.011, +0.031] at the
  six. Swapping the network each week without newer rows changes nothing detectable.
- **Replication:** the gain of experiments 87, 510, and 511 does not replicate under the
  pre-registered rule, because both intervals contain 0. At series 28 the interval also contains
  -0.13, so that half of the statement is "cannot tell". At the Primaries, -0.13 lies outside the
  interval, so there the earlier gain is ruled out.
- **Sealed block, scored once:** series 28 (5 folds, 2026-07 to 2026-11) scored -0.022
  [-0.130, +0.086]. Primary refit 2026-08 scored -0.478 [-0.599, -0.356].
- **Seam:** arm W's weekly seam excess is 0.16 points at series 28 against 1.88 for arm M's month
  boundaries, so the seam check did not flag (Figures, "seam excess").

## Figures

**The headline chart shows weekly minus monthly at both networks in each lead band.** The band of
lead days 0 to 5, which the verdict counts, is last. All figures show grid supply points and Primary
substations only; no figure shows a metered generator.

![Arm W minus arm M at series 28 and at the six Primaries, per lead band, with 97.5% intervals](contrasts_by_band.svg)

**The weekly arm beats the monthly arm in 15 of the 20 folds at series 28, and one fold, 2025-10,
scores 0.616 points worse.**

![Arm W minus arm M at series 28 for each development fold](per_fold_series_28.svg)

**At series 28 the gain of arm W over arm M does not grow with the fit day, and at the day-14 fits
it equals the placebo's gain.** Each bar pools the scored rows of one fit day over the 20 folds.
Weekly minus monthly is -0.078, -0.025, -0.114, and -0.104 at fit days 7, 14, 21, and 28. Placebo
minus monthly is -0.010, -0.025, +0.001, and +0.007. Weekly minus placebo is -0.068, +0.000, -0.115,
and -0.111.

![Arm W minus arm M and arm P minus arm M at series 28, per fit day](by_fit_day_series_28.svg)

**The gain does not grow with the share of training rows that a weekly cut-off adds.** Each point is
one weekly cut-off of one fold at series 28.

![Arm W minus arm M against the share of newer training rows, per weekly cut-off](share_of_newer_rows.svg)

**Arm W narrows the range of the monthly mean error of the median at series 28 over the 20 folds
by 0.65 points (1.1 MW), far less than the 3 to 12 points (5 to 20 MW) predicted.**

![Mean error of the median at series 28 per fold, arms W and M](monthly_mean_error_series_28.svg)

**A weekly refit adds a seam, a jump in the median between consecutive daily forecasts where the
network changes, and the seam excess of arm W is smaller than the seam excess of arm M's month
boundaries.** The first chart compares the excess of each arm. The second chart shows the
medians of two consecutive daily forecasts of series 28 across the day-14 refit of January 2025.

![Weekly seam excess of each arm at both networks](seam_excess.svg)

![Medians of consecutive daily forecasts of series 28 across a weekly refit](seam_example.svg)

**Example forecasts: the median and the 50% and 90% bands of arms W and M against the readings, one
day ahead and 14 days ahead, in a winter month and a summer month.** Series 28 comes first.

![Series 28, winter, day ahead](examples_series_28_winter_day_ahead.svg)

![Series 28, winter, 14 days](examples_series_28_winter_14_day.svg)

![Series 28, summer, day ahead](examples_series_28_summer_day_ahead.svg)

![Series 28, summer, 14 days](examples_series_28_summer_14_day.svg)

![Series 27, winter, day ahead](examples_series_27_winter_day_ahead.svg)

![Series 27, winter, 14 days](examples_series_27_winter_14_day.svg)

![Series 27, summer, day ahead](examples_series_27_summer_day_ahead.svg)

![Series 27, summer, 14 days](examples_series_27_summer_14_day.svg)

**Two Primaries, D5 and D9, in the same two seasons.** The Primary summer example is June 2026, a
development refit.

![Primary D5, winter, day ahead](examples_primary_D5_winter_day_ahead.svg)

![Primary D5, winter, 14 days](examples_primary_D5_winter_14_day.svg)

![Primary D5, summer, day ahead](examples_primary_D5_summer_day_ahead.svg)

![Primary D5, summer, 14 days](examples_primary_D5_summer_14_day.svg)

![Primary D9, winter, day ahead](examples_primary_D9_winter_day_ahead.svg)

![Primary D9, winter, 14 days](examples_primary_D9_winter_14_day.svg)

![Primary D9, summer, day ahead](examples_primary_D9_summer_day_ahead.svg)

![Primary D9, summer, 14 days](examples_primary_D9_summer_14_day.svg)

## Checks

- **Median minus mean, and error of the median beside each CRPS contrast.** The median forecast
  minus the mixture mean, averaged over lead days 0 to 5, is +1.79 points (M) and +1.83 (W) at
  series 28, +2.79 and +2.72 at series 27, and -0.126 and -0.113 at the six Primaries pooled. The
  per-Primary values for M and W agree within 0.05 points, except D15 (-6.80 and -6.35) and D10
  (-0.38 and -0.40). The two arms differ by at most 0.07 points at the grid supply points and 0.45
  points at D15, so no arm's spread shifts the forecast differently from the control's. The mean
  error of the median is +3.98 points (M) and +3.85 (W) at series 28 and -0.340 and -0.324 at the
  six. The MAE of the median contrast is -0.149 [-0.41, +0.11] at series 28 and +0.023 [-0.019,
  +0.065] at the six, so every quantile-score contrast and its error contrast point the same way
  (trigger 3, which tests whether the error of the median contradicts a CRPS contrast, did not
  fire).
- **Triggers 2 and 4 fired.** Trigger 2 tests whether the result contradicts its prediction or
  earlier experiments, and trigger 4 tests whether dropping one fold or Primary flips a reading. The
  Opus results review of this experiment is in the private briefs folder
  (`data/ml-experiments/briefs/e766_results_review.md`). It re-derived W1, W2, and the sealed
  numbers from the stored forecasts with independent code and matched every one to three decimals.
  Triggers 1, 3, 5, 6, and 7 did not fire. Trigger 1 tests whether a control fails, which here
  means a gate or the placebo. Trigger 5 tests whether a nested arm beats the arm that contains it,
  or whether a control that should change nothing moves the score by more than its interval's
  half-width. Trigger 6 tests whether the interval is more than twice or less than half as wide as
  the same contrast's interval in experiment 760, on the same rows. Trigger 7 tests whether a later
  experiment's design depends on this result's headline number or sign before anyone has replicated
  it.
- **Trigger 2, a result that contradicts its prediction and earlier experiments.** W2 (+0.017) lies
  outside the predicted range of 0.00 to -0.08, the monthly mean-error range at series 28 shrank by
  0.65 points (39.35 to 38.70, about 1.1 MW) against a predicted 3 to 12 points (5 to 20 MW), and
  the
  gain of 0.13 to 0.19 points in experiments 87, 510, and 511 did not appear. Triage: the mechanism
  bullet below tests one explanation, that newer training rows help, and finds no support for it.
  The explanation that the lag inputs already carry the level is untested and stays a candidate.
- **Trigger 4, leave-one-out flips a reading.** Dropping the 2025-10 fold alone gives W1 = -0.097
  [-0.165, -0.029], which reads "gain". Dropping 2024-11
  gives -0.070 [-0.177, +0.038], still "unresolved". No dropped refit or Primary changes W2 from
  "ruled out" (the worst cases are +0.007 without 2024-11 and +0.002 without D10). Triage: the
  leave-one-out result is post hoc, so the pre-registered verdict stays `inconclusive`, and the
  series-28 gain is treated as dependent on one fold.
- **Why fold 2025-10 is the outlier.** At series 28 the weekly mean reading fell from 66 to 1 to -34
  to -52 MW through the month. The weekly refits followed the readings the wrong way: arm W's mean
  error of the median at days 14 to 28 was +17 to +29 MW against +3 to +17 MW for arm M, and arm W
  scored worse in every week. Fold 2024-11 shows the same pattern from day 14, with readings falling
  from 85 to -7 MW.
- **Mechanism: no dose-response, and the day-14 gain equals the placebo's.** The weekly
  cut-offs add 0 to 6.3% newer training rows, and 4 cut-offs add none. The correlation of that share
  with W minus M is +0.14, which has the wrong sign for the mechanism. Cut-offs with a share under
  2% (37 of them) show the largest gain (-0.133), and cut-offs with 4% or more (17) show +0.027. At
  the day-14 fits, W minus M is -0.025 and P minus M is -0.025, so the weekly gain equals the
  placebo's. At fit days 7, 21, and 28 the placebo's P minus M is -0.010, +0.001, and +0.007, so the
  placebo shows little of the weekly gain there.
- **Placebo.** The placebo moves each contrast by less than its interval half-width (trigger 5 did
  not fire). W minus P is -0.050 [-0.158, +0.057] at series 28 and +0.007 [-0.026,
  +0.040] at the six, so the value of the newer rows is not resolved at series 28, and the Primaries
  show no sign of a gain.
- **Tails.** At series 28, the share of readings below q01 is 0.98% (M) and 0.93% (W), and above q99
  is 0.94% and 0.99%; at the six, 2.6% and 2.5% below q01, and 4.6% and 4.5% above q99. The 90%
  interval covers 89.4% (M) and 89.8% (W) at series 28, and 81.6% and 82.0% at the six. The
  threshold-weighted CRPS is 0.298 (M) and 0.299 (W) at series 28. On cold winter nights W minus M
  is -0.136 at series 28 and -0.008 at the six.
- **Gates.** The hidden-power gate and the reproduction gate passed at both networks, and the
  look-ahead scans of arms W and P passed, before any score was read.

## Caveats and what to try next

- **The weekly arm's day-0 fit is the control's own network, so arms W and M are identical on the
  first 7 origins of each month.** All figures count every origin; the origins of days 7 to 31 alone
  give -0.075 [-0.215, +0.064] at series 28 and +0.022 [-0.018, +0.062] at the six.
- **The sealed Primary block is one refit.** Its interval, -0.478 [-0.599, -0.356], reflects seeds
  only, because one block has no month-to-month variance. Primary D14's contrast is -1.77, which is
  62% of the sum over the six Primaries, because the monthly forecast sat about 1.0 MW above D14's
  readings of about 4.7 MW all month and arm W cut that offset to 0.77 MW. Dropping D14 leaves
  -0.218, and five of the six Primaries gain. The sealed result conflicts with the development
  result and cannot establish an effect.
- **The sealed grid supply point block is five folds.** It scored -0.022 [-0.130, +0.086]. Series 27
  is not a counted contrast; it scored -0.184 [-0.378, +0.011] on development folds and -0.467
  sealed, which 2026-11 dominates at -1.94.
- **The Primary extension rows carry no synthetic load shift.** The weekly build adds rows whose
  lags fall outside the range that the monthly build covered, and only the monthly build's rows get
  synthetic shifts. The day-0 fit is reproduced exactly (the reproduction gate).
- **Next, if the question stays open:** a refit that starts when recent errors show a level offset,
  tested at the 16 Primaries and at more grid supply points than series 28, because the one counted
  series and one outlier fold limit what the 20 folds can show.

## Compute

**The experiment used 3.39 GPU-process-hours, against the plan's estimate of about 4.6 and a stop
line of 6.0.** The sum is over every GPU phase in `logs/phase_times.tsv` (152 of the 256 phases; the
other 104 phases took 0.56 hours on the CPU), including the gates and the sealed block.

- **Measured seconds per fit (stage 3, forecast included):** arm W at the grid supply points,
  median 1.19 s and mean 1.42 s over 1,003 fits in the development, sealed, and gate logs; arm P,
  median 1.15 s over 780 fits. Arm W at the Primaries, median 8.8 s and mean 8.5 s over 180 fits,
  gate fits included; arm P, median 7.8 s over 155 fits.
- **Measured seconds to build a month's rows:** mean 4.2 s at the grid supply points and 45.3 s at
  the Primaries, from the `timing_*.json` logs.
- **Production cost of one weekly job, from those means:** at the grid supply points 4.2 s + 10
  seeds x 1.42 s = 18.4 s; at the Primaries 45.3 s + 5 seeds x 8.51 s = 87.9 s. Both networks
  together take 106.3 s, or 0.030 GPU-hours, per weekly job.
- **What a weekly refit adds:** a monthly refit runs the same job once per 4.35 weeks (30.44 days /
  7), which is 106.3 s / 4.35 = 24.4 s per week. The weekly refit therefore adds 106.3 s - 24.4 s =
  81.9 s, or 0.023 GPU-hours, per week, and uses 4.35 times the stage-3 compute of the monthly
  refit. The compute of stages 1 and 2 was not measured here, so the ratio to a refit of all three
  stages is not reported.

## Method

**Arm W carries the headline, so its method comes first, and the other arms follow as differences.**

Architecture:

- **Grid supply point network:** arm R of experiment 760, built on [experiment
  750](../00750-gsp-lag-network-ten-seeds/result.md) and [experiment
  751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md) (a lag-enabled mixture-density
  neural network reading ECMWF ensemble summaries and two power lags at least 3.5 hours old), at
  series 28 and 27, with the stored stage-1 and stage-2 weights of experiment 760.
- **Primary network:** Primary NN v1 ([experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md)'s step-5
  network with the two CAMS columns at zero, as in [experiment
  754](../00754-primary-demand-seed-spread-training-settings/result.md) and [experiment
  759](../00759-primary-level-following-persistent-steps-part-1/result.md)), reading
  power lags at least 24 hours old, with the stored stage-1 and stage-2 weights.
- **Weather inputs:** stage 3 reads the same ECMWF ensemble (ENS) summaries as the stored stages.
  The ENS rows are interpolated to half-hours per ensemble member before the mean and spread are
  taken. [Experiment 772](../00772-gsp-network-inputs-step-holding-audit/result.md) (pull request
  486, a read-only audit of the step-holding of the grid supply
  point network's inputs) found those ENS summaries smooth (5.9% of nonzero shortwave pairs equal,
  under 1% of other columns' pairs), and the smoke test of this experiment agrees (14.1% unchanged
  shortwave pairs excluding night-time zeros). The stage-1 ERA5 and CAMS rows hold each hourly value
  across the following half-hour, and stage 3 of this experiment does not refit those weights.
- **Look-ahead:** each fit reads only rows with origin at or before its cut-off and valid time at
  least 3.5 hours before it, after the three-day embargo of [experiment
  574](../00574-part-d-primaries-only-modular-recipe-lag-encoder-offset-and-add-one-arms/result.md)
  (grid supply points) or the seven-day embargo of [experiment
599](../00599-nra-refit-embargo-and-down-weighting-of-the-newest-rows-against-load-shift-absorption/result.md)
  (Primaries). Each scored origin is forecast by the latest fit at or before it. Each row reads the
  ENS run issued at 00:00 UTC on its origin day.

Training regime:

- **Arm W:** stage 3 is fitted at days 0, 7, 14, 21, and 28 of each month (days 0 to 21 in a 28-day
  February). Each fit starts from the fold's stored stage-2 network of the same seed and forecasts
  the origins up to the next cut-off. The recency weight has a 90-day half-life measured from the
  cut-off, and the early-stopping rows are the fixed held-out weeks of [experiment
  422](../00422-mdn-train-with-varied-origin-hour-and-age-inputs-stale-input-step-2/result.md), at
  most 200,000 rows.
- **Arm M (control):** stage 3 fitted once at 00:00 UTC on the first day of the month, read from the
  stored forecasts of experiments 754, 759, and 760. No control was refitted.
- **Arm P (placebo):** as arm W, but each weekly fit reads exactly the month-start rows and uses
  training seed plus 1,000 times the week index.
- **Folds and seeds:** 20 development folds at the grid supply points (2024-11 to 2026-06) with 10
  seeds, and 8 development Primary refits (2024-11, 2024-12, 2025-01, 2025-03, 2025-11, 2026-02,
  2026-04, 2026-06) with 5 seeds. The sealed block is the grid supply point folds 2026-07 to 2026-11
  and the Primary refit 2026-08.
- **Compute:** one GPU process per job under `systemd-run`, with a 16 GB memory cap, one BLAS
  thread, and a 12 GB GPU memory cap; 3.39 GPU-process-hours in total (Compute section).

Measurement:

- **Metric:** the 13-level CRPS of each arm's seed-averaged quantiles (the mean of the seeds'
  quantiles, level by level, sorted within the row), in points of effective capacity (series 27
  384.3 MW, series 28 170.9 MW, each Primary's own capacity), minus the control's, on the same rows
  and seeds, at lead days 0 to 5 (lead hours 0 to 144 from the 12:00 UTC contract origin).
- **Rows:** valid times before 2026-07-01 for the development folds, all origins of each month.
- **Intervals:** the point plus or minus 2.2414 times the square root of the sum of the month-block
  bootstrap variance (20,000 resamples) and the delete-one-seed jackknife variance of the paired
  difference. The multiplier is the two-sided 97.5% normal quantile, a Bonferroni correction over
  the two counted contrasts.
- **Reading and verdict:** "gain" if the upper bound is below 0 and the point is at or below the
  threshold T (0.05 at series 28, 0.03 at the six); "small gain" if the upper bound is below 0 and
  the point is above -T; "harm" if the lower bound is above 0; "ruled out" if the lower bound is
  above -T and the upper bound is at or above 0; "unresolved" otherwise. The verdict is `supported`
  if both contrasts read "gain", `partly supported` if exactly one does, `small gain` if neither
  does and one reads "small gain", `refuted` if both read "ruled out" or "harm", and `inconclusive`
  otherwise. A port needs a "gain" reading, a negative sealed contrast, and no seam flag.
- **Replication:** "replicates" if the contrast reads "gain" and its interval contains -0.13;
  "smaller" if its upper bound is above -0.13 and below 0; "does not replicate" if its interval
  contains 0.
- **Seam check:** the seam excess is the mean absolute difference of the median between forecasts
  from origins o and o plus 1 day, over valid times at least 24 hours ahead, on origin pairs where
  the network changes, minus the same mean where it does not. The check flags arm W if its weekly
  excess exceeds arm M's month-boundary excess by more than half.
- **Gates:** a hidden-power gate (fold 2024-11, seed 0, day 14, forecast equal within 1e-5), a
  reproduction gate (day 0 refitted under the weekly row build, equal to the stored fit's row report
  and within 1e-3 in forecast), and look-ahead scans of every fit log. A failure voids the scores.
- **Other read-outs:** every lead band, the origins of days 7 to 31, the placebo contrasts, the mean
  error of the median per fold, the tail coverage and pinball losses at q01, q05, q95, and q99, the
  threshold-weighted CRPS above each series' 90th percentile, and cold winter nights (December to
  February, 18:00 to 06:00 London time).

## Files

- Code: `ml-experiments/00766-weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries/`.
  `e00766_common.py` holds the constants, the cut-off schedule, and the review-marker check.
  `e00766_weekly.py` fits arm W and arm P at stage 3, `e00766_gsp.py` and `e00766_primary.py` drive
  the two networks, `e00766_gate.py` runs the hidden-power and reproduction gates,
  `e00766_unchanged.py` counts unchanged half-hour pairs, `e00766_score.py` writes the per-fold
  score tables, `e00766_stats.py` computes the intervals, `e00766_report.py` prints the numbers on
  this page, `e00766_sealed.py` scores the sealed block, `e00766_figures.py` draws the figures, and
  `run_phases.sh` and `gpu.sh` run the phases. `test_e00766_guards.py` tests the schedule and the
  guards.
- Data, written:
  `data/ml-experiments/00766-weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries/` holds
  `gsp/arm_W`, `gsp/arm_P`, `primary/arm_W`, and `primary/arm_P` (fitted stage-3 states, 13-level
  forecasts, loss histories), `scores/dev/` and `scores/sealed/` (per-fold sums of CRPS and error,
  `contrasts.json`, `readouts.json`, `verdict.json`, `sealed.json`), `logs/` (per-fit and per-phase
  timing, `phase_times.tsv`), `checks/` (gates and scans), and `reviews/` (review markers).
- Data, read only: the stored forecasts and stage-2 networks of experiments 754, 759, and 760, and
  experiment 760's cleaned truth `scores/truth.parquet`.
- Review: `data/ml-experiments/briefs/e766_results_review.md`, the Opus re-derivation of the
  headline numbers.
