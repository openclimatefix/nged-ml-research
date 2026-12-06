---
id: "00763"
slug: gsp-capacity-awareness-cheat-arms
title: >-
  Does telling the grid supply point neural network how much solar capacity sits behind each grid
  supply point lower its forecast error, beyond what a plain time trend gives?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores about 7.5 GB of fitted networks and forecasts; (2) more
  than one design is defensible (an input channel, a capacity-scaled solar branch, a longer window);
  (3) it patches experiment 753's and 755's reviewed training code, whose callers cannot be named
  without searching; (4) it touches no serving path and no degradation rule; (5) it changes no
  contract. The manager's brief sets the reviews: Opus for planning and every review, Sonnet for
  code and the write-up.
hypothesis: >-
  The lag-enabled mixture-density neural network of experiment 740 (arm R) forecasts net demand at
  Bicker Fen 132kV (series 28) better at leads up to 5 days when it receives the solar capacity
  behind the grid supply point as an input, because the unmetered solar there grew from about 113 to
  about 297 MWp (megawatts peak, DC) and the neural network otherwise infers the growth only from
  its power lags, its monthly output offsets, and its recency weighting. The first test is a
  "cheat": the capacity is PV_Live's latest revision, which looks ahead of every forecast origin.
prediction: >-
  Written before any fit. At series 28, leads above 0 and up to 120 hours, development months, the
  capacity input (arm Ca) lowers the 13-level CRPS by less than 0.05 points of capacity against its
  time-trend placebo (arm Ta), because the stage 1 monthly offsets and the power lags already carry
  most level shifts; the capacity-scaled solar branch (arm Cb) has a point estimate at or below its
  placebo's (arm Tb). The expected verdict is inconclusive or small gain. The minimum detectable
  effect is about 0.06 to 0.09 points, so a gain at the 0.05 threshold may be undetectable.
decision_rule: >-
  Two counted contrasts at series 28 (13-level CRPS of the 10-seed quantile average, points of
  capacity, leads above 0 and up to 120 hours, development months, paired by seed): Q1 = Ca minus Ta
  and Q2 = Cb minus Tb. Interval: point plus or minus 2.2414 times the square root of the
  month-block bootstrap variance plus the delete-one-seed jackknife variance (97.5%, Bonferroni
  over 2). A contrast is supported if its upper bound is below 0 and at least 7 of 10 seed pairs are
  below 0, and refuted if its lower bound is at or above 0. For an arm A in {Ca, Cb} with placebo T,
  G(A) = A minus RL at series 28 on the same rows (reported with the same interval, not counted).
  A cheat arm shows an IMPROVEMENT, which alone unlocks the as-of arm Cd and its fetch, if its
  placebo contrast (Q1 for Ca, Q2 for Cb) is supported and G(A) has a point estimate at or below
  -0.05 points. The threshold is 0.05 because adopting the capacity input in production adds a
  daily input and an as-of data feed. Cd is built on the improving arm (the arm with the lower
  G(A) if both improve) and its control is RL. Verdicts: supported if an improvement exists and
  Cd minus RL has an upper bound below 0 and a point estimate at or below half of G(A); partly
  supported if an improvement exists and Cd was not run or fails that condition; small gain if Q1 or
  Q2 is supported with no improvement; refuted if neither Q1 nor Q2 is supported, and both lower
  bounds are above -0.05; inconclusive otherwise. A gain at the 0.05 threshold is detectable only if
  it is near 0.08 or larger. Phase A numbers are interim and change no arm, threshold, or trigger
  of phase B. The sealed block (origins 2026-07 to 2026-11) is scored once after the development
  verdict is committed, and can veto a port but cannot create one.
benchmark: >-
  RL (experiment 751's R3L in the interim pilot, experiment 760's RL in the full design), plus
  month-by-half-hour climatology, the manual heuristic, and experiment 757's constant-scaling arm as
  context.
row_set_id: gsp_development_2024_11_to_2026_06_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels, plus the normalised MAE of the median,
  tail coverage and pinball loss, and strata defined by the forecast.
date: 2026-12-05
verdict: inconclusive
best_arm: >-
  No arm met the improvement rule. At series 28 the capacity input (arm Ca) scored 9.536 points of
  CRPS against 9.580 for its time-trend placebo (arm Ta) and 9.487 for the control without capacity
  (arm RL); at series 27 the three scored 11.397, 11.129, and 10.921. The solar-branch arm Cb scored
  9.439 against its placebo Tb's 9.441 and RL's 9.487 at series 28, and 10.938, 10.939, and 10.921
  at series 27.
headline: >-
  Over the 20 development folds (2024-11 to 2026-06), Q1 (Ca minus Ta) was -0.043 points of
  effective capacity (97.5% interval -0.251 to +0.165) at series 28 and +0.269 (-0.099 to +0.636) at
  series 27, and Q2 (Cb minus Tb) was -0.002 (-0.030 to +0.026) and -0.001 (-0.008 to +0.006). The
  gaps to the control RL were +0.050 and +0.476 for Ca and -0.047 and +0.017 for Cb. Every interval
  spans zero, so no arm met the improvement rule and the verdict is inconclusive. The capacity is
  PV_Live's latest revision, which looks ahead of the forecast origin. Every number for arms Ca and
  Cb is therefore an optimistic bound. The sealed block (2026-07 to 2026-11, points only) gave Q1 of
  -0.204 and -0.511, Q2 of -0.013 and +0.002, and created no improvement. The leads covered are 0 to
  5 days.
lessons: >-
  The capacity input gave no measurable gain over a time-trend placebo with the same start and end
  capacity, even though the capacity looks ahead of the origin. The small gain of the solar branch
  against the control at series 28 (-0.047) is almost all present in its placebo (Tb scores 0.046
  below RL). The point estimate points to the solar branch, not the capacity. Capacity steps fall
  inside a test month in only two folds, and the largest excess over the training maximum is under 1
  MW in every other fold, so the experiment says little about how the neural networks respond to
  capacity far outside their training range. Q1 changes sign between the two series. The intervals
  are wide (the Q1 half-width at series 28 is 0.208 points, four times the 0.05 threshold), so only
  a large effect could have been seen.
take_home_message: >-
  Telling the grid supply point forecast how much solar capacity sits behind each point did not make
  the forecast measurably better over 20 test months, even though the capacity came from a source
  that looks ahead of the forecast date and so favours the capacity input. A straight line between
  the same start and end capacity did as well as the real capacity steps, so the timing of the steps
  showed no measurable gain at the 2 grid supply points tested. The result gives no reason to build
  a feed of capacity values as published at each forecast origin.
advice:
  - >-
    Do not build the as-of PV_Live capacity feed for the grid supply point neural network, because
    the capacity input did not beat its time-trend placebo or the control at either series even
    with look-ahead capacity (Verdict).
  - >-
    Compare any new capacity or solar-scaling input with a placebo that has the same start and end
    capacity, because at these 2 points the solar branch's gain against the control at series 28
    (-0.047) appears in its placebo as well (Results).
  - >-
    Report Bicker Fen and Walpole contrasts apart and do not pool them, because the capacity input's
    contrast against its placebo has opposite signs at the two grid supply points (Q1 -0.043 and
    +0.269) (Verdict).
  - >-
    Test a capacity input on folds where a capacity step falls inside the test month, because only
    fold 2025-01 at series 28 and fold 2024-12 at series 27 contain one, and the other folds'
    capacity exceeds the training maximum by under 1 MW (Out-of-distribution check).
  - >-
    Read a sealed-block contrast against the control as well as the placebo, because the placebo
    scored 0.45 to 0.54 points worse than the control in the sealed block and made Q1 negative
    without a gain from the capacity (Sealed block).
  - >-
    Keep the outcome-defined sunny stratum beside the forecast-defined strata at series 28, where
    the control's median error in the short-wave stratum is 10.5 points against 20.6 in the outcome
    stratum, and retire it only at series 27 against the short-wave stratum (Strata).
production_status: not-for-production
adopted_in: none
---

**The experiment asked whether a forecast of net demand at two grid supply points improves when the
forecasting neural network is told how much solar capacity sits behind each point.** A grid supply
point is a substation where the transmission network feeds a distribution network. The two points
here are Bicker Fen 132kV (series 28) and Walpole 132kV (series 27). The unmetered solar capacity
behind both points grew in steps, for example by 70 megawatts peak (MWp) at Bicker Fen on
2025-01-30.

**We fitted four variants of the neural network of experiment 740 (the lag-enabled neural network
for the two grid supply points), and compared the four variants with that unchanged neural network,
the control, over 20 monthly test periods from November 2024 to June 2026.** Two variants receive
the capacity figure for each point from PV_Live, Sheffield Solar's estimate of solar capacity and
output, in two different ways. The two "placebo" partners receive a straight line that rises from
the same start value to the same end value, so the placebo carries the level of the capacity but not
the timing of the steps. A forecast was scored on how closely its probability bands matched what
happened, for lead times up to 5 days.

**The forecast did not get measurably better.** The difference between each capacity-aware variant
and its placebo was smaller than the month-to-month noise, at both points. The experiment therefore
cannot say whether the capacity figure helps. A further 5 test months, scored once after that
conclusion was committed, did not change the conclusion. The capacity figure comes from PV_Live's
latest revision, which was published after the forecast dates. The test therefore favoured the
capacity input, and still showed no gain.

## Verdict

**The development verdict is inconclusive: neither capacity-aware arm beat its placebo, and neither
arm beat the control by the 0.05-point threshold.** The verdict covers the 20 development folds,
2024-11 to 2026-06, and was committed before the sealed block was scored. A fold is one monthly test
period, and the sealed block is the final 5 folds, 2026-07 to 2026-11, which the experiment scored
once. An arm is a way of fitting the neural network. Ca receives the capacity as an input. Ta is
Ca's placebo, which receives a straight line between the same start and end capacity instead of the
real capacity steps. Cb adds a small solar branch scaled by the capacity, and Tb is Cb's placebo.
RL is the control, the neural network without any capacity input. The Method section defines every
arm. CRPS (the continuous ranked probability score, here 2 times the mean pinball loss over the 13
delivery quantile levels of National Grid Electricity Distribution, NGED) is in points of effective
capacity, and a negative contrast means the first arm named is better. Each pair of numbers in
parentheses in the table is the 97.5% interval.

| Contrast | Series 28 (Bicker Fen) | Series 27 (Walpole) |
|---|---|---|
| Q1: Ca minus Ta (capacity input against time-trend placebo) | -0.043 (-0.251 to +0.165) | +0.269 (-0.099 to +0.636) |
| Q2: Cb minus Tb (capacity-scaled solar branch against its placebo) | -0.002 (-0.030 to +0.026) | -0.001 (-0.008 to +0.006) |
| G_Ca: Ca minus RL (gap to the control) | +0.050 (-0.180 to +0.280) | +0.476 (-0.177 to +1.129) |
| G_Cb: Cb minus RL (gap to the control) | -0.047 (-0.116 to +0.022) | +0.017 (-0.036 to +0.069) |

**Every interval spans zero, so no arm met the improvement rule.** Each arm was fitted 10 times with
different random seeds, and a seed pair is one fit of each of the two arms in a contrast, sharing a
seed. The rule asks for a supported placebo contrast (an upper bound below 0 and at least 7 of 10
seed pairs below 0) and a gap to the control at or below -0.05. Q1 at series 28 has 7 of 10 seed
pairs below 0 and an upper bound of +0.165. Q2 at series 28 also has 7 of 10 pairs below 0 and an
upper bound of +0.026. The decision rule gives "inconclusive" rather than "refuted" because Q1's
lower bound (-0.251) is not above -0.05. A further arm, Cd, would have received the capacity as
PV_Live first published it at each forecast origin. The rule runs Cd only after an improvement, so
neither Cd nor the fetch of PV_Live's first-published capacity was run.

**The pre-registered prediction held.** The prediction was a Q1 gain at series 28 smaller than 0.05
points (the point estimate is -0.043), a Cb point estimate at or below its placebo's (-0.002), and
an inconclusive or small-gain verdict.

**Read every number for arms Ca and Cb as an optimistic bound.** Four limits apply to the whole
page:

- **The capacity looks ahead of the forecast origin.** The capacity is PV_Live's latest revision,
  last updated between 2026-05-07 and 2026-10-15. A step that PV_Live back-dates is visible to the
  neural network at origins before PV_Live published the step. The weather inputs, the power lags,
  and the readings carry no look-ahead. Experiment 740's origin test checks every input for
  look-ahead.
- **The ensemble weather inputs are smooth, and only the stage 1 pre-training rows are held flat.**
  Experiment 772 (an audit of whether the weather inputs of the grid supply point neural network are
  held flat across forecast windows) found that the ECMWF ensemble summaries that every arm reads
  are smooth: among half-hour pairs with a nonzero value, 5.9% of short-wave pairs and under 1% of
  every other column's pairs are exactly equal. Experiment 760 (the extended-folds run of the arm R
  family, with ensemble forecasts from 2021-10 on 25 monthly folds) reported 64% unchanged
  short-wave rows, which are night-time zeros. The ERA5 and CAMS rows of stage 1 hold short-wave,
  long-wave, and precipitation flat for 1 hour (48% to 56% of half-hour pairs are equal), and every
  arm inherits the stage 1 neural networks trained on those rows. The contrasts between arms share
  these inputs.
- **The stage 1 networks come from experiment 760 and differ from experiment 750's.** The log of
  phase B records that 12 of the 132 stage 1 files shared by both experiments are byte-identical.
  Experiment 760's reproduction check found that fold 2026-04 differs from experiment 750 in 5 of 10
  seeds. This page reports the difference between the two sets of stage 1 neural networks and draws
  no conclusion from the difference.
- **The last sealed fold covers about 6 days.** Readings end on 2026-11-06 and PV_Live ends on
  2026-10-14, so fold 2026-11 scores about 6 days, and the capacity for fold 2026-11 is PV_Live's
  2026-10-14 value held flat.

## Results

**The capacity-aware arms score within 0.48 points of the control at both points, and the placebos
score within 0.27 points of their partners.** The tables report every metric on the counted rows of
the development folds: a lead above 0 and up to 120 hours from the 09:00 UTC origin of each day, and
a valid time before 2026-07-01. Each arm's forecast is the sorted average of its 10 seeds'
quantiles. "MAE of the median" is the mean absolute error of the median forecast as a percentage of
the effective capacity (170.9 MW at series 28 and 384.3 MW at series 27). The project calls this
percentage the normalised MAE. "Below q01" is the share of readings below the 1% quantile forecast,
which would be 0.01 for a calibrated forecast, and "above q99" is the matching share above the 99%
quantile. "In 90% band" is the share of readings between the 5% and the 95% quantile (0.90 if
calibrated). Smaller is better for CRPS and MAE. Ca-cut is Ca's fitted neural networks read out with
the test capacity held at the value on the training cut-off date. Climatology and the manual
heuristic are the stored baselines of experiment 740.

**Series 28 (Bicker Fen).** The capacity input scores 9.536 against its placebo's 9.580 and the
control's 9.487. The solar branch scores 9.439 against its placebo's 9.441.

| Arm | Rows | CRPS | MAE of median | In 90% band | Below q01 | Below q05 | Above q95 | Above q99 |
|---|---|---|---|---|---|---|---|---|
| RL | 136,625 | 9.487 | 20.669 | 0.904 | 0.0094 | 0.0438 | 0.0520 | 0.0078 |
| Ca | 136,625 | 9.536 | 20.656 | 0.899 | 0.0085 | 0.0423 | 0.0585 | 0.0117 |
| Ta | 136,625 | 9.580 | 20.645 | 0.897 | 0.0087 | 0.0438 | 0.0588 | 0.0132 |
| Cb | 136,625 | 9.439 | 20.630 | 0.902 | 0.0092 | 0.0441 | 0.0538 | 0.0073 |
| Tb | 136,625 | 9.441 | 20.611 | 0.902 | 0.0093 | 0.0441 | 0.0537 | 0.0076 |
| Ca-cut | 136,625 | 9.538 | 20.658 | 0.899 | 0.0085 | 0.0424 | 0.0585 | 0.0117 |
| climatology | 136,625 | 13.533 | 30.865 | 0.887 | 0.0232 | 0.0606 | 0.0524 | 0.0146 |
| manual_heuristic | 136,625 | 14.163 | 30.254 | 0.801 | 0.0749 | 0.1048 | 0.0942 | 0.0655 |

**Series 27 (Walpole).** The capacity input scores 11.397, which is worse than its placebo's 11.129
and the control's 10.921. The solar branch scores 10.938 against its placebo's 10.939.

| Arm | Rows | CRPS | MAE of median | In 90% band | Below q01 | Below q05 | Above q95 | Above q99 |
|---|---|---|---|---|---|---|---|---|
| RL | 145,065 | 10.921 | 23.396 | 0.856 | 0.0210 | 0.0840 | 0.0602 | 0.0163 |
| Ca | 145,065 | 11.397 | 24.615 | 0.839 | 0.0288 | 0.1015 | 0.0600 | 0.0174 |
| Ta | 145,065 | 11.129 | 23.997 | 0.840 | 0.0240 | 0.0979 | 0.0618 | 0.0178 |
| Cb | 145,065 | 10.938 | 23.437 | 0.853 | 0.0212 | 0.0852 | 0.0614 | 0.0166 |
| Tb | 145,065 | 10.939 | 23.435 | 0.853 | 0.0213 | 0.0855 | 0.0612 | 0.0166 |
| Ca-cut | 145,065 | 11.393 | 24.603 | 0.839 | 0.0288 | 0.1014 | 0.0600 | 0.0174 |
| climatology | 145,065 | 12.626 | 27.573 | 0.855 | 0.0240 | 0.0601 | 0.0845 | 0.0341 |
| manual_heuristic | 145,065 | 13.341 | 28.690 | 0.774 | 0.0907 | 0.1182 | 0.1074 | 0.0767 |

**The tails of the forecast show the same absence of an effect.** The tables give the pinball loss
(in points of effective capacity) at the four tail levels, and the threshold-weighted CRPS (twCRPS).
The upper-tail twCRPS clips both quantiles and readings below the series' 90th percentile of the
cleaned readings of 2024-11-01 to 2025-11-01, and counts the demand tail. The lower-tail twCRPS
clips above the 10th percentile, where solar output lowers net demand, and is reported only.

**Series 28 (Bicker Fen): tail pinball loss and twCRPS (points of effective capacity).**

| Arm | q01 | q05 | q95 | q99 | twCRPS upper tail | twCRPS lower tail |
|---|---|---|---|---|---|---|
| RL | 0.765 | 2.744 | 2.448 | 0.566 | 0.542 | 1.418 |
| Ca | 0.743 | 2.716 | 2.561 | 0.592 | 0.542 | 1.414 |
| Ta | 0.742 | 2.714 | 2.630 | 0.622 | 0.538 | 1.405 |
| Cb | 0.752 | 2.721 | 2.417 | 0.555 | 0.543 | 1.394 |
| Tb | 0.756 | 2.728 | 2.421 | 0.556 | 0.543 | 1.396 |
| Ca-cut | 0.743 | 2.716 | 2.561 | 0.592 | 0.542 | 1.414 |
| climatology | 1.003 | 4.080 | 2.696 | 0.613 | 0.706 | 2.006 |
| manual_heuristic | 1.996 | 4.783 | 2.925 | 0.964 | 0.779 | 2.071 |

**Series 27 (Walpole): tail pinball loss and twCRPS (points of effective capacity).**

| Arm | q01 | q05 | q95 | q99 | twCRPS upper tail | twCRPS lower tail |
|---|---|---|---|---|---|---|
| RL | 1.046 | 3.724 | 2.476 | 0.606 | 0.968 | 0.960 |
| Ca | 1.085 | 3.846 | 2.497 | 0.616 | 1.018 | 0.957 |
| Ta | 1.064 | 3.718 | 2.481 | 0.611 | 0.993 | 0.941 |
| Cb | 1.048 | 3.731 | 2.478 | 0.605 | 0.967 | 0.959 |
| Tb | 1.049 | 3.734 | 2.477 | 0.605 | 0.967 | 0.959 |
| Ca-cut | 1.085 | 3.845 | 2.497 | 0.616 | 1.018 | 0.957 |
| climatology | 1.089 | 3.946 | 2.780 | 0.713 | 1.112 | 1.046 |
| manual_heuristic | 2.059 | 4.430 | 3.018 | 1.107 | 1.196 | 1.108 |

**The solar branch lowers the series 28 gap to the control, but its placebo does the same.** The gap
G_Cb is -0.047 (interval -0.116 to +0.022), while Tb scores 9.441 against the control's 9.487, a
difference of -0.046 between the two rounded scores in the table. The point estimate points to the
branch, not the capacity, although the interval spans zero.

**Every neural-network arm is better than both stored baselines at both series.** At series 28,
climatology scores 13.533 and the manual heuristic 14.163, and at series 27 they score 12.626 and
13.341.

**At Walpole the capacity input scores worse than its placebo and the control, but not
significantly.** Ca minus Ta is +0.269 at series 27 (interval -0.099 to +0.636), and the gap to the
control G_Ca is +0.476 (-0.177 to +1.129). Neither interval excludes zero.

![Contrast points and intervals](contrasts.svg)

![Per-fold CRPS gaps](per_fold_gap.svg)

**The per-fold gap between Ca and Ta swings widely in the first three folds and then settles.** At
series 28, the per-fold Ca minus Ta is +0.216 in 2024-11, -1.541 in 2024-12, and +0.205 in 2025-01
(the three entries come from the bootstrap blocks in `contrasts.json`), and lies between -0.37 and
+0.28 afterwards. The first three folds drive the width of the Q1 interval.

![Capacity paths and the time-trend placebo](capacity_paths.svg)

## Strata

**The experiment defines "sunny" from the forecast, because a stratum defined from the outcome
selects rows by the quantity being forecast.** A sunny stratum is the top decile, per series and
over the counted rows of every development fold, of one of three values, with thresholds shared by
all arms. The first is the forecast ensemble-mean short-wave radiation at the valid time. The second
is the forecast clear-sky index, which is the forecast short-wave radiation divided by the clear-sky
short-wave radiation, on rows where the clear-sky short-wave radiation is at least 200 W/m2. The
third, reported beside the two forecast-defined values as descriptive, is the observed load factor
from PV_Live (generation over capacity) at the valid time, which is defined by the outcome. The
thresholds are 446.0 and 455.2 W/m2 for the short-wave stratum, and a clear-sky index of 0.936 and
0.934, at series 28 and 27.

**The pre-registered retirement rule keeps the outcome-defined stratum at series 28 and retires it
at series 27 in favour of the short-wave stratum.** The rule retires the outcome stratum if the
median error of the control's median forecast in the forecast stratum is under half of the error in
the outcome stratum. At series 28 the median errors are 10.5 and 20.6 points, so the outcome stratum
stays. At series 27 they are 1.4 and 6.4 points, so the rule retires it against the short-wave
stratum (the clear-sky stratum keeps it, at 7.5 against 6.4).

**Series 28 (Bicker Fen): CRPS by stratum (points of effective capacity; smaller is better).**

| Stratum | Rows | CRPS RL | CRPS Ca | CRPS Ta | CRPS Cb | CRPS Tb |
|---|---|---|---|---|---|---|
| All counted rows | 136,625 | 9.487 | 9.536 | 9.580 | 9.439 | 9.441 |
| Sunny by forecast short-wave | 13,663 | 11.769 | 11.847 | 11.754 | 11.551 | 11.539 |
| Sunny by forecast clear-sky index | 4,455 | 13.329 | 12.689 | 12.808 | 13.062 | 13.149 |
| Sunny by observed output | 13,660 | 13.283 | 13.051 | 12.969 | 12.777 | 12.827 |
| Leads 12 to 36 hours | 27,967 | 8.529 | 8.585 | 8.628 | 8.482 | 8.484 |

**Series 28 (Bicker Fen): median signed error of the median forecast (points; positive means too
high).**

| Stratum | Median error RL | Median error Ca | Median error Ta | Median error Cb | Median error Tb |
|---|---|---|---|---|---|
| All counted rows | 1.005 | 0.231 | 0.209 | 0.897 | 0.895 |
| Sunny by forecast short-wave | 10.546 | 9.245 | 8.596 | 7.746 | 7.841 |
| Sunny by forecast clear-sky index | 24.473 | 22.505 | 21.916 | 23.177 | 23.275 |
| Sunny by observed output | 20.584 | 19.382 | 18.740 | 17.780 | 17.857 |
| Leads 12 to 36 hours | 0.027 | -0.554 | -0.504 | -0.133 | -0.143 |

**Series 27 (Walpole): CRPS by stratum (points of effective capacity; smaller is better).**

| Stratum | Rows | CRPS RL | CRPS Ca | CRPS Ta | CRPS Cb | CRPS Tb |
|---|---|---|---|---|---|---|
| All counted rows | 145,065 | 10.921 | 11.397 | 11.129 | 10.938 | 10.939 |
| Sunny by forecast short-wave | 14,507 | 8.195 | 7.993 | 7.924 | 8.194 | 8.183 |
| Sunny by forecast clear-sky index | 4,833 | 9.861 | 9.965 | 9.521 | 9.741 | 9.754 |
| Sunny by observed output | 14,505 | 8.795 | 8.848 | 8.667 | 8.746 | 8.743 |
| Leads 12 to 36 hours | 29,691 | 10.467 | 11.004 | 10.716 | 10.484 | 10.487 |

**Series 27 (Walpole): median signed error of the median forecast (points; positive means too
high).**

| Stratum | Median error RL | Median error Ca | Median error Ta | Median error Cb | Median error Tb |
|---|---|---|---|---|---|
| All counted rows | 1.007 | 1.668 | 1.413 | 1.000 | 1.010 |
| Sunny by forecast short-wave | 1.413 | 2.392 | 1.621 | 0.759 | 0.857 |
| Sunny by forecast clear-sky index | 7.508 | 8.247 | 6.866 | 6.802 | 7.051 |
| Sunny by observed output | 6.359 | 7.595 | 6.687 | 5.897 | 6.072 |
| Leads 12 to 36 hours | 1.001 | 1.678 | 1.286 | 0.955 | 0.956 |

**No capacity-aware arm is reliably better than its placebo in any sunny stratum, and the solar
branch lowers the error against the control at series 28 with the placebo as well.** At series 28,
Cb minus RL in the stratum defined by observed output is -0.506 (interval -0.840 to -0.172), the
only stratum contrast at series 28 whose interval excludes zero, but Tb shows the same gap (12.827
against the control's 13.283). The gap therefore appears without the capacity. At series 27, Cb
minus RL in the clear-sky stratum is -0.120 (-0.184 to -0.057), with Tb at 9.754 against Cb's 9.741
and the control's 9.861, so the placebo shows nearly the same gain. These stratum contrasts are
reported and not counted, and each uses the same 97.5% interval as the counted contrasts without a
further correction.

![CRPS by stratum](strata_crps.svg)

![Median error by stratum](strata_median_error.svg)

**The median forecast runs high on sunny half-hours, and most of all at series 28.** The signed
error of the median forecast over the clear-sky stratum is +22 to +24 points at series 28 and +6.8
to +8.2 at series 27, for every arm. A forecast that is too high in sunny rows suggests that the
forecast of net demand does not subtract enough solar output. Arm Ca and its placebo Ta lower the
error only a little (+22.5 and +21.9 at series 28 against the control's +24.5).

**Contrasts by stratum (development; point and 97.5% interval; points of effective capacity). The
intervals are not counted and carry no further correction.**

| Series 28 | All rows | Sunny, short-wave | Sunny, clear-sky index | Sunny, observed | Leads 12 to 36 h |
|---|---|---|---|---|---|
| Q1 | -0.043 (-0.251 to +0.165) | +0.093 (-0.233 to +0.419) | -0.120 (-0.919 to +0.680) | +0.082 (-0.366 to +0.531) | -0.043 (-0.266 to +0.180) |
| Q2 | -0.002 (-0.030 to +0.026) | +0.012 (-0.167 to +0.190) | -0.088 (-0.425 to +0.250) | -0.050 (-0.268 to +0.168) | -0.002 (-0.029 to +0.025) |
| G_Ca | +0.050 (-0.180 to +0.280) | +0.078 (-0.448 to +0.603) | -0.640 (-1.675 to +0.395) | -0.232 (-0.828 to +0.365) | +0.056 (-0.220 to +0.331) |
| G_Cb | -0.047 (-0.116 to +0.022) | -0.219 (-0.600 to +0.163) | -0.267 (-0.730 to +0.196) | -0.506 (-0.840 to -0.172) | -0.048 (-0.129 to +0.033) |

| Series 27 | All rows | Sunny, short-wave | Sunny, clear-sky index | Sunny, observed | Leads 12 to 36 h |
|---|---|---|---|---|---|
| Q1 | +0.269 (-0.099 to +0.636) | +0.069 (-0.125 to +0.263) | +0.444 (-0.077 to +0.965) | +0.181 (-0.049 to +0.411) | +0.288 (-0.103 to +0.679) |
| Q2 | -0.001 (-0.008 to +0.006) | +0.011 (-0.022 to +0.045) | -0.013 (-0.060 to +0.033) | +0.004 (-0.031 to +0.039) | -0.002 (-0.009 to +0.005) |
| G_Ca | +0.476 (-0.177 to +1.129) | -0.203 (-0.568 to +0.163) | +0.104 (-0.585 to +0.793) | +0.054 (-0.369 to +0.476) | +0.537 (-0.183 to +1.257) |
| G_Cb | +0.017 (-0.036 to +0.069) | -0.001 (-0.087 to +0.084) | -0.120 (-0.184 to -0.057) | -0.048 (-0.171 to +0.075) | +0.017 (-0.040 to +0.075) |

## Timing around the 2025-01-30 step

**The first three folds, before the step, and the next five, after it, give different pictures at
Walpole and the same one at Bicker Fen.** The timing slice splits the contrasts into folds 2024-11
to 2025-01, whose cut-offs lie before the 2025-01-30 step at series 28, and folds 2025-02 to
2025-06, whose cut-offs lie after it. The slices are pre-registered, uncounted, and rest on three
and five month blocks. The same split applies at series 27, whose capacity steps are on 2024-06-19
and 2024-12-19.

- **Series 28, Q1:** -0.396 (-1.489 to +0.697) on the early folds, and -0.129 (-0.282 to +0.024) on
  the late folds.
- **Series 28, Q2:** -0.013 (-0.041 to +0.015) early, and -0.053 (-0.123 to +0.017) late.
- **Series 27, Q1:** +1.639 (+0.294 to +2.984) early, and +0.056 (-0.177 to +0.289) late. The early
  interval excludes zero in the direction where Ca is worse than Ta.
- **Series 27, Q2:** -0.012 (-0.032 to +0.008) early, and +0.004 (-0.012 to +0.020) late.

**The late-fold gap between the solar branch and the control is the only timing interval that
favours a capacity-aware arm.** G_Cb is -0.163 (-0.320 to -0.005) at series 28 and -0.032 (-0.060 to
-0.004) at series 27 on the late folds, but the placebo contrast Q2 is -0.053 at series 28 and
+0.004 at series 27, so most of the gain appears with the placebo as well.

![Timing slices](timing_slices.svg)

## Out-of-distribution check

**Most test origins have a capacity above the training maximum, but in all except two folds by less
than 1 MW.** The capacity of a grid supply point rises over time, so each test month starts above
the training maximum. The table lists, per development fold and series, the share of the test
month's daily origins whose capacity is above the largest capacity at any training origin, and the
largest excess. The shares are 77% to 100% at series 28 and 90% to 100% at series 27. The largest
excess within a month is 0.24 to 0.79 MW at series 28 (0.11% to 0.27% of the level) and 0.28 to 0.96
MW at series 27 (0.13% to 0.44%), with two exceptions: 70.5 MW (32.4%) at series 28 in fold 2025-01,
from the 70 MW step (217.8 to 288.3 MW), and 10.4 MW (5.2%) at series 27 in fold 2024-12, from the
10 MW step on 2024-12-19. The table leaves out the sealed folds.

| Fold | Share above the training maximum, series 28 | Excess (MW), series 28 | Share, series 27 | Excess (MW), series 27 |
|---|---|---|---|---|
| 2024-11 | 97% | 0.40 (0.18%) | 100% | 0.37 (0.19%) |
| 2024-12 | 90% | 0.24 (0.11%) | 97% | 10.43 (5.22%) |
| 2025-01 | 77% | 70.53 (32.38%) | 97% | 0.41 (0.20%) |
| 2025-02 | 86% | 0.46 (0.16%) | 93% | 0.65 (0.31%) |
| 2025-03 | 94% | 0.77 (0.27%) | 94% | 0.71 (0.34%) |
| 2025-04 | 100% | 0.56 (0.19%) | 100% | 0.46 (0.22%) |
| 2025-05 | 100% | 0.49 (0.17%) | 100% | 0.73 (0.35%) |
| 2025-06 | 97% | 0.58 (0.20%) | 97% | 0.66 (0.31%) |
| 2025-07 | 100% | 0.39 (0.13%) | 100% | 0.82 (0.38%) |
| 2025-08 | 100% | 0.41 (0.14%) | 100% | 0.61 (0.28%) |
| 2025-09 | 100% | 0.66 (0.23%) | 100% | 0.64 (0.30%) |
| 2025-10 | 100% | 0.79 (0.27%) | 100% | 0.85 (0.39%) |
| 2025-11 | 93% | 0.77 (0.26%) | 90% | 0.50 (0.23%) |
| 2025-12 | 100% | 0.32 (0.11%) | 100% | 0.28 (0.13%) |
| 2026-01 | 81% | 0.50 (0.17%) | 90% | 0.50 (0.23%) |
| 2026-02 | 100% | 0.48 (0.16%) | 96% | 0.67 (0.30%) |
| 2026-03 | 94% | 0.53 (0.18%) | 97% | 0.75 (0.34%) |
| 2026-04 | 100% | 0.49 (0.16%) | 100% | 0.71 (0.32%) |
| 2026-05 | 97% | 0.62 (0.21%) | 100% | 0.63 (0.29%) |
| 2026-06 | 100% | 0.49 (0.16%) | 100% | 0.96 (0.44%) |

**Arm Ca scales the capacity per fold and per series, so the standardised input stays near the range
it trained on.** The standardised value is `z = (capacity - mean) / std`, where the mean and
standard deviation come from the daily origins before the fold's cut-off, and `z` is held at its
origin value across the 14-day horizon. The training standard deviation grows over the folds from
42.5 MW to 67.5 MW at series 28 and from 25.4 MW to 45.0 MW at series 27. A test `z` exceeds the
largest training `z` by the excess divided by the standard deviation (for example, 0.46 MW over 43.4
MW is 0.01 in fold 2025-02). The largest test `z` of any fold is 2.84 at series 28 and 2.86 at
series 27.

**No arm clips the capacity or takes its ratio to the training maximum.** Arm Cb takes the ratio to
the capacity at the cut-off, so its ratio is 1 within a month except around a step.

**Ca's networks barely respond to the small capacity changes inside a month.** The readout Ca-cut,
which holds the capacity at its cut-off value, scores within 0.005 points of Ca: Ca minus Ca-cut is
-0.0014 (-0.0045 to +0.0017) at series 28 and +0.0044 (-0.0032 to +0.0119) at series 27. A readout
with the capacity multiplied by 1.2 (Ca+20) was written and not scored, so the experiment does not
show how Ca behaves for a capacity far outside the training range.

## Sealed block

**The sealed block gives point estimates that do not change the verdict.** The sealed folds are
2026-07 to 2026-11, with valid times before 2026-12-01. The block was scored once, after the
development verdict was committed. The block is report-only, and nothing was tuned on it. The stored
files compute intervals for the block, but this page does not report them, by design. The strata
thresholds of the sealed block come from the sealed rows. The PV_Live-defined outcome stratum is
empty or nearly empty after 2026-10-14. A development improvement would be vetoed by a sealed gap or
placebo contrast at or above 0. No arm had a development improvement, so the sealed block creates no
improvement and vetoes none.

| Contrast (sealed, points) | Series 28 | Series 27 |
|---|---|---|
| Q1: Ca minus Ta | -0.204 | -0.511 |
| Q2: Cb minus Tb | -0.013 | +0.002 |
| G_Ca: Ca minus RL | +0.246 | +0.030 |
| G_Cb: Cb minus RL | +0.006 | -0.005 |

**The sealed Q1 is negative because the placebo scores worse than the control, not because the
capacity input scores better.** Ta scores 10.177 against the control's 9.726 at series 28, and
10.172 against 9.630 at series 27. Ca scores 9.973 at series 28 (0.246 above the control) and 9.661
at series 27 (0.030 above). The solar branch again matches its placebo and the control.

**Series 28 (Bicker Fen): sealed block, CRPS and tail shares by arm (CRPS and MAE in points of
effective capacity).**

| Arm | Rows | CRPS | MAE of median | In 90% band | Below q01 | Below q05 | Above q95 | Above q99 |
|---|---|---|---|---|---|---|---|---|
| RL | 36,050 | 9.726 | 21.353 | 0.888 | 0.0064 | 0.0369 | 0.0749 | 0.0097 |
| Ca | 36,050 | 9.973 | 21.865 | 0.873 | 0.0076 | 0.0397 | 0.0878 | 0.0167 |
| Ta | 36,050 | 10.177 | 22.285 | 0.870 | 0.0066 | 0.0358 | 0.0937 | 0.0185 |
| Cb | 36,050 | 9.732 | 21.412 | 0.885 | 0.0084 | 0.0424 | 0.0723 | 0.0088 |
| Tb | 36,050 | 9.745 | 21.427 | 0.882 | 0.0082 | 0.0421 | 0.0758 | 0.0097 |
| Ca-cut | 36,050 | 9.973 | 21.866 | 0.873 | 0.0076 | 0.0396 | 0.0878 | 0.0167 |
| climatology | 36,050 | 12.133 | 24.519 | 0.867 | 0.0284 | 0.0673 | 0.0660 | 0.0325 |
| manual_heuristic | 36,050 | 13.087 | 24.571 | 0.740 | 0.0933 | 0.1190 | 0.1405 | 0.1055 |

**Series 27 (Walpole): sealed block, CRPS and tail shares by arm (CRPS and MAE in points of
effective capacity).**

| Arm | Rows | CRPS | MAE of median | In 90% band | Below q01 | Below q05 | Above q95 | Above q99 |
|---|---|---|---|---|---|---|---|---|
| RL | 36,050 | 9.630 | 20.775 | 0.857 | 0.0288 | 0.1046 | 0.0380 | 0.0096 |
| Ca | 36,050 | 9.661 | 20.916 | 0.848 | 0.0323 | 0.1158 | 0.0359 | 0.0082 |
| Ta | 36,050 | 10.172 | 22.138 | 0.832 | 0.0357 | 0.1323 | 0.0353 | 0.0088 |
| Cb | 36,050 | 9.626 | 20.752 | 0.853 | 0.0301 | 0.1098 | 0.0376 | 0.0098 |
| Tb | 36,050 | 9.623 | 20.727 | 0.851 | 0.0303 | 0.1115 | 0.0373 | 0.0099 |
| Ca-cut | 36,050 | 9.661 | 20.916 | 0.848 | 0.0323 | 0.1159 | 0.0359 | 0.0082 |
| climatology | 36,050 | 11.610 | 25.747 | 0.860 | 0.0399 | 0.0812 | 0.0587 | 0.0245 |
| manual_heuristic | 36,050 | 12.443 | 26.386 | 0.775 | 0.0781 | 0.1017 | 0.1229 | 0.0895 |

## Example forecasts

**Both capacity-aware arms and the control draw near-identical median curves, and the bands follow
the weather.** The figures show the forecast of arms RL, Ca, Ta, and Cb against the reading, in
megawatts, for the sunniest and the cloudiest origin of each of two folds (2025-06 and 2026-05). The
sunniest origin has the highest mean forecast short-wave over the day after the origin, and the
cloudiest origin the lowest. The day ahead is the day after the origin day, from midnight to
midnight UTC. The 14-day figures use fold 2025-06 and mark the 5-day limit of the scored leads. The
medians are smooth in the way the ensemble-mean weather input allows, and the bands widen at long
leads. Net demand falls below zero around midday on sunny days, because solar output exceeds demand.

### Day ahead

![Series 28, 2025-06, sunniest origin](example_day_ahead_s28_2025-06_sunny.svg)

![Series 28, 2025-06, cloudiest origin](example_day_ahead_s28_2025-06_cloudy.svg)

![Series 28, 2026-05, sunniest origin](example_day_ahead_s28_2026-05_sunny.svg)

![Series 28, 2026-05, cloudiest origin](example_day_ahead_s28_2026-05_cloudy.svg)

![Series 27, 2025-06, sunniest origin](example_day_ahead_s27_2025-06_sunny.svg)

![Series 27, 2025-06, cloudiest origin](example_day_ahead_s27_2025-06_cloudy.svg)

![Series 27, 2026-05, sunniest origin](example_day_ahead_s27_2026-05_sunny.svg)

![Series 27, 2026-05, cloudiest origin](example_day_ahead_s27_2026-05_cloudy.svg)

### The full 14-day horizon

![Series 28, 2025-06, sunniest origin, 14 days](example_14_day_s28_2025-06_sunny.svg)

![Series 28, 2025-06, cloudiest origin, 14 days](example_14_day_s28_2025-06_cloudy.svg)

![Series 27, 2025-06, sunniest origin, 14 days](example_14_day_s27_2025-06_sunny.svg)

![Series 27, 2025-06, cloudiest origin, 14 days](example_14_day_s27_2025-06_cloudy.svg)

## Training behaviour

**The loss histories of one fold and seed show that the networks trained, and the weight norms of
every saved network show that the capacity weights moved.** The loss is the negative log-likelihood
of the mixture on standardised targets. In fold 2025-06, seed 0, the loss curves of Ca and Ta look
alike and reach a lower loss than RL, Cb, and Tb in both stages. Every arm stops on its lowest
validation loss. The figure shows one fold and one seed, because the full set of 250 histories per
arm would crowd the plot.

![Training and validation loss](loss_history.svg)

**No capacity vector or solar output layer stayed near zero.** All of these weights start at zero.
Across the 500 saved networks of each arm (stage 2 and fine-tuning, 25 folds, 10 seeds), the
smallest norm is 0.129 for Ca's capacity vectors, 0.168 for Ta's, 0.085 for Cb's output layer, and
0.081 for Tb's. The pre-registered bug stop is a norm below 1e-6 anywhere. A norm above zero shows
that the capacity input received gradient. The placebo's norms are as large as the real capacity's,
so a non-zero norm does not show that the network used the timing of the steps.

![Weight norms](weight_norms.svg)

## Checks

**The gates and checks passed. One audit trigger fires, on two differences too small to matter.**

- **Known-answer gates.** Arm Ca0 (Ca's code with the capacity weights pinned to zero) matches the
  control RL on folds 2026-05 and 2026-06, seeds 0 and 1, with a largest quantile difference of
  4.96e-6 of capacity (the gate fails above 1e-3). Arm Cb0 gives 5.03e-6.
- **Hidden-power gates.** On fold 2024-11, seed 0, a run that hides the readings from the cut-off on
  differs from the real run by at most 3.87e-6 in any quantile for Ca and 2.09e-6 for Cb. After
  fine-tuning, the largest weight difference is 4.45e-6 for Ca and 1.18e-6 for Cb. The gate warns
  above 1e-5 and fails above 1e-3.
- **Origin tests.** Every arm's origin test and the capacity origin test wrote their result files
  under each arm's `checks/` folder. The capacity origin test recomputes `z` with a loop that shares
  no code with the tables, and recomputes the standardiser from pre-cut-off origins only. A failed
  test raises.
- **Bug stop.** No capacity vector or solar output layer fell below 1e-6 in any of the 2,000 saved
  networks (500 per arm).
- **Control reproduction.** The scorer asserts that the control RL's CRPS equals experiment 760's
  stored per-month values to 1e-6, and the assertion held.
- **Climatology rule.** No arm scored worse than climatology on any series of the development rows
  or the sealed rows.
- **Median minus mean forecast.** The median forecast lies above the mean forecast, on average over
  the 20 folds, by +1.42 (series 28) and +3.09 (series 27) points of capacity for RL, +1.14 and
  +3.06 for Ca, +1.00 and +2.81 for Ta, +1.39 and +3.02 for Cb, and +1.39 and +3.02 for Tb. The
  per-fold range is -2.25 to +7.51. No two arms' averages differ by more than 0.42 points at series
  28 or 0.28 points at series 27, and both largest gaps are between RL and Ta.
- **Error of the median beside CRPS.** At series 28, Ca minus Ta is -0.043 in CRPS and +0.011 in MAE
  of the median (20.656 against 20.645). At series 27, Ca minus Ta is +0.269 in CRPS and +0.618 in
  MAE. Cb minus Tb is -0.002 in CRPS and +0.019 in MAE at series 28, and -0.001 and +0.002 at series
  27.
- **Audit triggers.** Trigger 3 fires for Q1 and Q2 at series 28: the quantile-score contrast and
  the contrast on the error of the median point in different directions. The MAE differences are
  0.011 and 0.019 points, inside intervals that span zero. Triggers 1, 2, and 5 do not fire: trigger
  1 is a failed control, trigger 2 a result against its prediction, and trigger 5 a control that
  moves the score by more than its interval's half-width (Ta minus RL is +0.093 against a half-width
  of 0.395 at series 28). Triggers 4, 6, and 7 were not assessed. No audit was run, and no decision
  rests on the two MAE contrasts. The Q1 sign differs between the two series (-0.043 and +0.269),
  which is why the page reports the series apart.
- **Reviews.** The code-review, smoke-test, and second-review markers exist in the experiment's
  `reviews/` folder. The sealed scorer ran only after its marker named a commit that held the
  development verdict.
- **Unit tests.** `test_e00763_guards.py` passed with 110 tests and 1 skipped test in the run before
  the fits. The tests that need `torch` run on the workstation.

## Compute and storage

**Phase A used 1.149 GPU-process-hours and phase B used 3.763, a total of 4.912 against a stop line
of 9.0 GPU-process-hours.** The CPU time was 0.107 hours in phase A and 0.162 in phase B. One GPU
process ran at a time, with 12 GB of GPU memory and cores 12 to 15. The experiment's data folder
holds 7.5 GB (both phases, with the fitted networks of arms Ca, Ta, Cb, and Tb, their forecasts, and
the scores). `/mnt/data` is 92% full, with 151 GB free. Phase B pruned the assembled variants and
the 11-level forecasts after each readout.

## Caveats

- **The capacity is a best case, not an as-of feed.** The experiment did not fetch a feed that
  publishes the capacity as known at the forecast origin, so the experiment cannot show what that
  feed would do.
- **The experiment covers only two grid supply points, and a capacity step falls inside a test month
  in only two development folds.** Among the development folds, the step at series 28 (fold 2025-01)
  and the step at series 27 (fold 2024-12) are the only moments where a network that holds the
  capacity at its origin value could show a response to a capacity step.
- **The intervals are wide.** The Q1 half-width at series 28 is 0.208 points, more than four times
  the 0.05 threshold, so an effect of the size that justified the threshold cannot be detected with
  20 monthly blocks.
- **The sealed results are reported as point estimates.** The stored files compute intervals, which
  this page leaves unreported by design.

## Lessons and what to try next

**The capacity input gave no measurable gain over a smooth time trend, even in the best case this
experiment can test.** The capacity input and its time-trend placebo score alike at series 28, and
the placebo scores better at series 27. The solar branch changes the score by -0.002 and -0.001
points against its placebo. The experiment leaves open whether a network trained on many more
capacity steps, or a physical solar model that uses the capacity, would respond. The options that
this result leaves are a larger set of grid supply points with more capacity steps, an injected
synthetic step, or a different way to use the capacity (for example, to rescale the solar term of a
physical solar model). The experiment commits the project to none of them.

## Method

### Architecture

- **Control (arm RL).** Experiment 740's arm R, the lag-enabled mixture-density neural network for
  the two grid supply points, whose stage 1 states come from experiment 760's arm R (10 seeds, 25
  folds). The network reads the ensemble-mean and ensemble-spread weather summaries, the date-time
  encoding, the substation embedding, and power lags of at least 3.5 hours before the origin, and
  outputs a mixture whose 13 NGED delivery quantiles are the forecast. Stages 2 and 3 follow
  experiment 751's arm R3L recipe, which experiment 760 reuses as arm RL.
- **Arm Ca.** The same network plus one standardised number `z` per row (the capacity behind the
  point at the origin, held over the horizon). The network adds `z` times a vector to the output of
  the first linear layer of the weather encoder, of the date-time encoder, and of the mixer. The
  three vectors are top-level parameters that start at exactly zero, so the network at the start of
  stage 2 equals RL whatever `z` is.
- **Arm Ta.** Arm Ca with `z` taken from a straight line in time, from the capacity at the start of
  the stage 2 window to the capacity at the fold's cut-off, held at the cut-off value afterwards.
  Ta's capacity line starts and ends at the same capacity as Ca's input, so Q1 tests the timing and
  shape of the steps.
- **Arm Cb.** No capacity vectors. The network adds `r * max(cos_zenith, 0) * h(.)` to the three
  mixture component means, where `r` is the capacity divided by the capacity at the cut-off and `h`
  is a neural network with one hidden layer of width 16 and a Gaussian error linear unit (GELU)
  activation that reads the standardised ensemble-mean short-wave, the standardised ensemble-spread
  short-wave, `cos_zenith`, and the substation embedding. The output layer of `h` starts at zero, so
  Cb starts equal to RL.
- **Arm Tb.** Arm Cb with `r` taken from the same time-trend placebo.
- **Gates Ca0 and Cb0.** The code of Ca and of Cb with every capacity weight pinned to exact zero.
- **Readout Ca-cut.** Ca's saved networks read out with the test capacity held at the cut-off value.
- **No look-ahead except the capacity.** Each input with a valid time carries only what was known at
  the origin (experiment 740's origin test), except that the capacity is PV_Live's latest revision.

### Training regime

- **Data.** Cleaned data throughout: half-hours flagged by the `substation_zero` rule are dropped
  from training rows, lags, inference inputs, and scoring readings. The ensemble weather is
  experiment 760's ensemble summaries, one file per origin day from 2020-10-15.
- **Stages.** No arm pre-trains. Each fold starts from experiment 760's stage 1 networks, runs stage
  2 on the long ensemble window that starts on 2021-10-01, and then fine-tunes on the recent window
  (stage 3). Stages 2 and 3 freeze the weather and date-time encoders. Both stages stop on the
  lowest validation loss.
- **Loss and optimiser.** The loss is the mixture's negative log-likelihood (the network's code also
  holds experiment 591's auxiliary loss). The capacity vectors and the solar branch train at the
  same learning rate as the other trainable parameters, with weight decay 1e-3.
- **Folds, seeds, and refit.** The 25 monthly folds are 2024-11 to 2026-11, refitted monthly, with
  seeds 0 to 9. Folds 2024-11 to 2026-06 are the development folds, and the other five folds are
  sealed.
- **Cut-off.** A fold's cut-off is the start of its month, and training origins end 3.5 hours before
  it. The standardiser of each fold uses only the daily origins before that time.
- **Phase A.** Phase A was a pilot of Ca and Ta on 8 folds (2025-11 to 2026-06), with experiment
  750's stage 1 networks and experiment 751's control. Phase A's numbers are interim and set no arm,
  threshold, or trigger of phase B. This page does not quote its numbers.
- **Compute.** 4.912 GPU-process-hours in all.

### Measurement

- **Rows.** Development rows are the daily origins of 2024-11 to 2026-06 at series 28 and 27, with a
  lead above 0 and up to 120 hours and a valid time before 2026-07-01 (136,625 and 145,065 scored
  rows). The row set's identifier, `gsp_development_2024_11_to_2026_06_daily_12utc`, carries a
  "12utc" label that is a naming slip, because the origins are at 09:00 UTC. No valid time on or
  after 2026-07-01 is scored in the development block.
- **Truth.** The cleaned reading of the grid supply point from experiment 760's observed power,
  scored as a share of the effective capacity through experiment 753's row metrics.
- **Metrics.** The 13-level CRPS, the normalised MAE of the median, the share of readings inside the
  90% band, the tail shares and pinball losses at q01, q05, q95, and q99, the twCRPS (upper tail
  counted, lower tail reported), and the strata of the Strata section.
- **Interval.** A contrast is the difference in mean CRPS of two arms. Its interval is the point
  plus or minus 2.2414 times the square root of the month-block bootstrap variance (20,000 resamples
  of whole origin months, 20 blocks) plus the delete-one-seed jackknife variance, paired by seed,
  using experiment 751's `e00751_stats.contrast`. The 97.5% level is a Bonferroni correction over
  the two counted contrasts.
- **Counted contrasts.** Q1 (Ca minus Ta) and Q2 (Cb minus Tb) at series 28. A contrast is supported
  if its upper bound is below 0 and at least 7 of 10 seed pairs are below 0. G_Ca (Ca minus RL) and
  G_Cb (Cb minus RL) are reported with the same interval and not counted.
- **Improvement.** An arm improves if its placebo contrast is supported and its gap to RL has a
  point estimate at or below -0.05 points. The threshold is 0.05 because adopting the capacity input
  in production adds a daily input and an as-of data feed. Cd is built only on an improving arm.
- **Verdict map.** Supported if an improvement exists and Cd minus RL has an upper bound below 0 and
  a point estimate at or below half of G; partly supported if an improvement exists and Cd was not
  run or fails; small gain if Q1 or Q2 is supported without an improvement; refuted if neither is
  supported and both lower bounds are above -0.05; inconclusive otherwise.
- **Baselines.** The control RL, month-by-half-hour climatology, and the manual heuristic. The
  climatology rule stops the chain if any arm scores worse than climatology on a series.
- **Context not repeated here.** Experiment 755 (three estimates of the solar capacity behind the
  two grid supply points) has arms SL (the PV_Live capacity path) and SQ (the same path 12 months
  late), and experiment 757 (multiplying the solar input by a constant, with no information about
  when the capacity grew) has arm K. All three arms were planned as context.
- **Leads.** Counted leads run to 5 days. This page makes no claim about leads beyond 5 days: the
  stored forecasts cover 14 days and the 14-day example figures show the whole horizon, but only
  leads up to 120 hours are scored.

### Earlier experiments reused

- **Experiment 740** ([write-up](../00740-gsp-retrain-after-series-28-sign-repair/result.md)): the
  lag-enabled network, the readout, the baselines, and the origin test.
- **Experiments 750 and 751** ([750](../00750-gsp-lag-network-ten-seeds/result.md),
  [751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md)): the ten-seed arm R, the arm
  R3L recipe of stage 2 on the long ensemble window, the paired block-and-jackknife contrast, and
  phase A's inputs.
- **Experiment 753**
  ([write-up](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md)): the window
  cut, the row metrics, and the truth loader of the scorer.
- **Experiment 755** ([write-up](../00755-gsp-pv-capacity-three-methods-and-s-cap-test/result.md)):
  the PV_Live capacity steps that the capacity tables validate.
- **Experiment 757:** the constant-scaling arm, context only.
- **Experiment 760:** the extended folds, the stage 1 networks and the B1 scales (the scales of the
  B1 thermal-lag and solar-gain input columns), the control RL's forecasts, the observed power, the
  flags, and the ensemble summaries. Experiment 760's code is copied into `e00763_ext760.py` from
  commit `44a618acc8ef7166c29d829a5277dd6615f0d67f`, because experiment 760's branch is not merged.

## Files

### Python and shell files

- `ml-experiments/00763-gsp-capacity-awareness-cheat-arms/e00763_common.py`: the paths, constants,
  review-marker gate, and exit codes that every other file reads.
- `.../e00763_capacity.py`: reads PV_Live's file; builds the capacity lookup, the per-fold
  standardiser, the time-trend placebo, and the validation of the known steps; writes
  `inputs/capacity/` (CPU).
- `.../e00763_model.py`: the network `CapacityLagMdn` (arms Ca, Ta, Cb, and Tb, and the gates).
- `.../e00763_ext760.py`: the copy of experiment 760's phase B code, with the input and control
  links (GPU closure).
- `.../e00763_fit.py`: the per-arm commands (prepare, test rows, step 2, fit, assemble, readout,
  readout variants, origin tests, hidden-power gate, known-answer gate, and weights log).
- `.../e00763_score.py`: the development scorer; writes `scores/` and the verdict.
- `.../e00763_sealed.py`: the sealed scorer, which runs once after the verdict commit.
- `.../e00763_ood.py`: the out-of-distribution table (reads PV_Live only).
- `.../e00763_report.py`: the figures of this page, and `tables.md`, from the stored scores.
- `.../test_e00763_guards.py`: the guard tests of the fit, scorer, and gates.
- `.../gpu.sh` and `.../run_fits.sh`: the launcher (one GPU process, a memory cap, and a time log)
  and the chain of phases.

### Data files

All under `data/ml-experiments/00763-gsp-capacity-awareness-cheat-arms/` (private, never committed):

- `phase_b/<arm>/arm_RL/work/gsp/seed_preds13/K_LG35_B1/<month>_s<seed>.parquet` (written): each
  arm's forecasts, the 13 quantiles and the mixture mean, per origin and valid time;
  `seed_preds13_cut` holds Ca-cut's forecasts, and `seed_preds13_plus20` holds the unscored Ca+20
  readout.
- `phase_b/<arm>/arm_RL/work/gsp/models/` and `step2/` (written): the saved networks.
- `phase_b/<arm>/arm_RL/work/gsp/loss_history/{step2,finetune}/<month>_s<seed>.json` (written): the
  training and validation loss per epoch and the stored epoch.
- `phase_b/<arm>/checks/` and `phase_b/<arm>/arm_RL/checks/` (written): the weights log, the prepare
  manifest, the gate results, and the origin tests.
- `phase_b/inputs/capacity/` (written): `lines.parquet`, `standardisers.parquet`,
  `collinearity.parquet`, and `validation.json`.
- `phase_b/scores/` (written): `metrics.parquet`, `per_fold.parquet`, `contrasts.json`,
  `blocks.json`, `timing_slices.json`, `verdict.json`, `meta.json`, `ood.parquet`, `tables.md`,
  `per_fold_gaps.csv`, `report_weight_norms.json`, and `sealed/` for the sealed block.
- `logs/phase_times.tsv` and `reviews/` (written): the time log and the review markers. The run logs
  of the chains stay in the worktree's `.claude/scratch/` and are not committed.
- `Ca/`, `Ta/`, `Ca0/`, and `scores/` (written): phase A's interim pilot.
- `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/` (read): `inputs/observed.parquet`,
  `inputs/flagged_keys.parquet`, `inputs/ens_summary_nodes/init=<day>.parquet`, `arm_R/work/gsp/`
  (stage 1 networks), and `arm_RL/work/gsp/{seed_preds13,loss_history}/` (the control).
- `data/studies/downloads/market/pv_live_gsp/pv_live_gsp.parquet` (read): PV_Live's latest revision
  of the capacity and generation at grid supply point (GSP) 24 (series 28) and GSP 298 (series 27).
