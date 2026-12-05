---
id: "00756"
slug: gsp-msa-level-following-arms-part-1
title: >-
  Does the axial-attention demand network, given ways to follow a shift in the demand level,
  forecast the two grid supply points better than the production GSP neural network (arm R)?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
  - hierarchy-and-pooling
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores about 370 fitted state files of the axial-attention
  network (40 three-stage fits of arm M0 and 120 two-stage fits of arms M1 to M3 over 8 monthly
  folds and 5 seeds, plus 2 gate fits), their forecasts at 13 levels, loss
  histories, and score tables, about 1.5 GB in all; (2) more than one design defensibly tests the
  hypothesis (which level-following mechanism, where an added input enters the network, how many
  seeds, whether the GSP's children enter as rows), so the plan fixes one and gives each choice its
  reason; (3) it adapts experiment 713's network, experiment 716's history path, and experiment
  725's history-weather rule to experiment 740's GSP input closure (experiment 669 and the
  experiments under it), whose callers cannot be named without searching; (4) it touches no serving
  path and no degradation rule; (5) it changes no contract. Reviews, set by the manager's brief:
  an Opus plan review, an Opus design review, an Opus code review, a second Opus review of the fixed
  code before the long run, a smoke run, an Opus results review, a review of the write-up against
  the printed report, a prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 713's axial-attention demand network (the MSA), trained at series 28 (Bicker Fen
  132kV, D1) and series 27 (Walpole 132kV) with one of three level-following additions (M1:
  training on injected persistent level steps that shift history and target together; M2: an
  explicit input, the night-time level of the last 2 days minus that of the last 14 days; M3:
  PV_Live's estimate of the GSP region's solar generation as a history channel, at least 48 hours
  old at the origin), forecasts series 28 with a lower CRPS than experiment 740's arm R averaged
  over experiment 750's 10 seeds, because a network that reads 14 days of the GSP's own readings
  and is taught to carry a recent level forward can follow the month-scale level swings that
  experiment 748 found arm R misses.
prediction: >-
  Written before any fit. At series 28, on valid times before 2026-07-01 and all leads from 0 to
  336 hours after the 12:00 UTC origin: (a) M0, the MSA with no addition, does not beat arm R (C0's
  point estimate at or above zero), because the MSA's newest reading is 24 hours old at the 09:00
  UTC origin (experiment 713 hides the newest 48 half-hours) against arm R's 3.5 hours, and the
  MSA trains on 2 series; (b) M2 beats arm R by at
  least 0.10 points of capacity (C2's point at or below -0.10), M2 beats M0 (D2 below zero), and
  more than half of D2's gain falls on the half-hours within 14 days after a detected level shift.
  M2's input covers only the night, where experiment 748 found the median well calibrated (48.9%
  of readings below it), so M2 can address only the night part of the error unless a midday input
  is added (see the pre-fit checks). The prediction fails if C0's point is below zero, if C2's
  point is above -0.10, if D2 is at or
  above zero, or if the post-shift slice carries less than half of D2. The likeliest verdict row is
  8 (`inconclusive`), because the expected half-width of each counted interval is about 0.2 to 0.3
  points at series 28.
decision_rule: >-
  Four counted contrasts, each the 13-level CRPS of an M arm's 5-seed quantile average minus arm
  R's 10-seed quantile average (experiment 750's stored forecasts), at series 28, all leads, valid
  times before 2026-07-01 (8 origin-month blocks, 2025-11 to 2026-06): C0 (M0 minus R), C1 (M1
  minus R), C2 (M2 minus R), and C3 (M3 minus R). Each interval is the point plus or minus z =
  2.4977 (two-sided 98.75%, a Bonferroni correction over 4 contrasts) times the square root of the
  data variance (a month-block bootstrap of the per-row contrast, 8 blocks, 20,000 resamples) plus
  the seed variance (the delete-one-seed jackknife variance of each average, summed over the arm
  and arm R), as in experiment 753. The smallest gain worth porting, g, is 0.17 points of capacity
  at series 28: porting any M arm adds a new model family and a history-matrix pipeline to
  production (M3 also a daily PV_Live feed), and 0.17 is experiment 750's 10-against-10 seed-noise
  half-width at series 28 (0.1232, a 97.5% figure with z = 2.2414) rescaled to the counted 98.75%
  level (times 2.4977 / 2.2414, giving 0.137) and to 5 seeds against 10 (times the square root of
  1.5, giving 0.168). The scaling assumes that the MSA's seed variance equals arm R's, which the
  report tests by printing both standard deviations.
  Each nested reading Dk is Mk minus M0, paired by seed, with a 97.5% interval of the same form; it
  is not counted. Verdict, first row that matches: (0) stopped, a stop rule fired, verdict as the
  stop rule states (the timing-gate stop gives no verdict, and the manager decides); (1)
  `invalid`, a leakage, poison, or origin-time test failed on a scored run;
  (2) `failed`, an arm has fewer than 4 seeds on any of the 8 folds; (3) `supported`, for some
  k in 1 to 3, Ck's upper bound is below 0, Ck's point is at or below -g, at least 4 of the 5 seed
  pairs (Mk seed i minus R seed i) are below 0, and Dk's point is below 0; (4) `small gain`, for
  some k in 1 to 3, Ck's upper bound is below 0 and Dk's point is below 0, and row 3 fails; (5)
  `partly supported`, C0's upper bound is below 0, or some Ck (k in 1 to 3) has its upper bound
  below 0 with Dk's point at or above 0 (the MSA helps, the level-following addition does not);
  (6) `refuted`, the lower bounds of C1, C2, and C3 are all above -g, which rules out a gain worth
  porting; (7) `not supported`, the screen's
  futility rule fired; (8) `inconclusive`, every other case. Stop rules: the timing gate stops the
  run and asks the manager if the projected total exceeds 8 GPU-process-hours; after the four screen
  folds (2025-11, 2026-01, 2026-03, 2026-06) the run stops with row 7 if every M arm's 5-seed CRPS
  at series 28 is at least 0.40 points above arm R's on the same rows (an interim reading), and
  stops for a bug audit, with no verdict, if any M arm scores worse than climatology there; the
  run stops at 8.0 GPU-process-hours spent, whatever the phase. Extra seeds are left to a
  follow-up experiment, and the verdict is read at 5 seeds.
benchmark: >-
  Experiment 750's stored arm R, seeds 0 to 9, 13 levels, the folds 2025-11 to 2026-06
  (not refitted). Also month-by-half-hour climatology and the production manual heuristic, as
  experiment 740 stored them for arm R. M0 is the reference for the nested readings D1 to D3.
row_set_id: >-
  backtest_year_2025_11_to_2026_10_daily_12utc, restricted to valid times before 2026-07-01 for
  every counted and secondary reading.
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median,
  the MAE and mean error of the median in MW, the share of readings below the median by month,
  q05 to q95 coverage, q01, q05, q95, and q99 coverage and pinball loss, per series, by lead band
  (days 0 to 1, 1 to 3, 3 to 7, 7 to 10, and 10 to 14), by month, and in the four level-shift
  slices; the level-swing oracle gain of experiment 748; the follow share on injected steps; and
  two smoothness measures (the lead-day seam excess at 12:00 UTC and experiment 742's window-edge
  excess).
date: 2026-12-05
verdict: inconclusive
best_arm: >-
  No arm is supported. M1 (the axial-attention network trained on injected persistent level steps)
  scored best of the four at series 28, with a 5-seed 13-level CRPS (continuous ranked probability
  score, in points of capacity) of 12.617 against 12.718 for arm R (the production network, 10
  seeds). The pre-registered contrast C1 (M1 minus arm R) is -0.1007 (98.75% interval -0.5056 to
  +0.3041), so the interval contains zero and the gain of 0.17 points that would be worth porting
  is not shown.
headline: >-
  At series 28 (Bicker Fen 132kV), all leads, valid times before 2026-07-01, the four counted
  contrasts of an axial-attention arm minus arm R were C0 (M0) +0.1036 (98.75% interval -0.3226 to
  +0.5298), C1 (M1) -0.1007 (-0.5056 to +0.3041), C2 (M2) +0.0965 (-0.3407 to +0.5336), and C3 (M3)
  +0.1013 (-0.3255 to +0.5280), so the verdict is row 8, inconclusive. The prediction failed:
  C2's point is +0.0965, not at or below -0.10. At series 27 (Walpole 132kV) the four points
  are +0.1622, +0.1739, +0.1295, and +0.1620, with intervals about 0.7 points on each side. The
  half-widths of the counted intervals (0.405 to 0.437) are larger than the 0.315-point headroom
  that experiment 748 measured and than the 0.17-point porting threshold, so the design could not
  have shown a gain worth porting. On this page's oracle, arm R's headroom is 0.088 (experiment
  748's 0.315 used a different oracle), so a gain worth porting is even harder to detect.
lessons: >-
  M2 and M3 left the forecasts almost as M0 made them: the median absolute change of the median
  forecast against M0 is 0.2166 points of capacity for M2 and 0.0149 for M3 at series 28, and M2's
  input correlates 0.0077 at night and -0.0495 at midday with arm R's median error before any fit.
  M1 is the only arm that moved the forecasts (median absolute change 2.0093 points at series 28).
  M1's gain over M0 at series 28 (D1 -0.2043, 97.5% interval -0.4079 to -0.0007) comes with wider
  and less biased bands: coverage of the 90% band 0.8891 against 0.8649, and mean error of the
  median +5.945 against +6.691 points. M1 followed a temporary move more than M0 did (0.374 against
  0.298 at lead day 1, series 28; the ideal is 0). Every axial-attention arm has a jump in the
  median at each 12:00 UTC seam between lead days: 1.7454 to 1.8212 points at series 28 and 3.7804
  to 3.8412 at series 27, against -0.0696 and -0.0018 for arm R. At series 28 the arms'
  oracle-gain table (0.2309 to 0.2529 points) contradicts the label "shrinks the level swing" that
  the plan's rule gives M1, because arm R's oracle gain in the same table is 0.0881.
take_home_message: >-
  Teaching the axial-attention network to follow level changes did not measurably cut forecast
  error at the two grid supply points, and the comparison with production's network varies too much
  from month to month (intervals of about ±0.4 points of capacity) to show a gain worth porting.
  The injected-step version beat the plain network by 0.2 points at Bicker Fen, but not at Walpole,
  with wider bands and a smaller bias that suggest that the gain comes from recalibration. Every
  version of this network jumps at 12:00 UTC each day, so a later experiment should fix that jump
  and test against a plain recalibration.
advice:
  - >-
    Do not read a gap of 0.4 points of capacity or less between a 5-seed axial-attention arm and arm
    R at series 28 as a result: month-block resampling gives counted half-widths of 0.405 to 0.437,
    more than experiment 750's seed-only 0.12 (Verdict, Power).
  - >-
    Plan a contrast of an axial-attention arm against arm R at the grid supply points with a
    month-pairing design, or against its own base arm, because the data standard error of the
    contrast against arm R is 0.148 to 0.162 and of M1 against M0 is 0.052 (Verdict, D1).
  - >-
    Do not credit M2's night-level input or M3's PV_Live channel with an effect: the median
    forecast moved by 0.2166 and 0.0149 points of capacity at series 28, and M2's pre-fit reach
    correlations were 0.0077 at night and -0.0495 at midday (Checks, M2 and M3).
  - >-
    Test injected-step training against a post hoc recalibration of the base network before
    crediting level following, because M1's gain over M0 came with a 90% coverage of 0.8891
    against 0.8649 and a smaller mean error (Checks, M1).
  - >-
    Remove the daily jump at the 12:00 UTC seam of the axial-attention network before showing its
    forecasts to expert readers: the excess is 1.7454 to 1.8212 points at series 28 and 3.7804 to
    3.8412 at series 27 (Figures, smoothness).
  - >-
    Read the oracle-gain table beside any "shrinks the level swing" label, and use one oracle
    definition for arm R and the comparison arms, because arm R's gain is 0.0881 here against 0.315
    in experiment 748 (Checks, level swing).
production_status: not-for-production
adopted_in: none
---

**We asked whether a neural network that reads a grid supply point's last 14 days of readings, and
is taught to carry a recent change in the demand level (the typical size of the readings, such as
their average over a night) forward, forecasts the two grid supply points better than the neural
network that production serves.** A grid supply point (GSP) is a substation where the transmission
grid feeds the distribution network of National Grid Electricity Distribution (NGED). Series 28
(Bicker Fen 132kV) and series 27 (Walpole 132kV) are the two GSPs in this project. Production serves
arm R (an arm is one version of a forecaster that an experiment compares) of [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the GSP retrain after series 28's
sign repair), a neural network that outputs a mixture of probability distributions. [Experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md) (the diagnosis of series
28's median bias) found that arm R's median forecast sits too high in some months and too low in
others at series 28.

**We tested the axial-attention demand network (the MSA) of [experiment
713](../00713-msa-axial-attention-demand-network-part-1/result.md), which forecasts one target day
from a matrix of the 14 previous days, in four arms.** M0 is the MSA unchanged. M1 is trained on
level steps (sudden, persistent shifts of the demand level) that we injected into the history and
the target. M2 reads an extra input, the night-time level of the last 2 days minus that of the last
14 days. M3 reads PV_Live's estimate of solar generation in the GSP's region (PV_Live is Sheffield
Solar's published estimate). We fitted each arm in 8 monthly refits, from 2025-11 to 2026-06, with 5
random starting points (seeds) per refit, and scored the forecasts against the same readings that
arm R's 10-seed forecasts were scored on.

**The result is inconclusive, and the prediction written before any fit failed.** The counted
contrasts are each arm's continuous ranked probability score (CRPS, the error of the forecast's
whole range of quantiles) minus arm R's. The CRPS is in points of capacity: one point is 1% of the
series' effective capacity, which is 170.9 MW at series 28 and 384.3 MW at series 27. At series 28
the contrasts are +0.1036 (M0), -0.1007 (M1), +0.0965 (M2), and +0.1013 (M3), and every interval
contains zero. Each interval has a 98.75% level instead of 95%, because four contrasts are counted
and the Bonferroni correction for four contrasts gives each one 98.75%. The intervals are about
0.43 points on each side, so the experiment could not have shown a gain of the 0.17 points that
would justify porting an arm to production. That threshold is the seed noise of [experiment
750](../00750-gsp-lag-network-ten-seeds/result.md) at series 28, rescaled to 5 seeds and to the
98.75% level (see "Measurement").

## Take-home message

**The level-following arms did not measurably cut the CRPS at the GSPs, and the
design's noise is larger than the gain it was built to find.** The error of every arm swings from
month to month: the pre-registered contrast of M0 against arm R at series 28 runs from -0.50 points
in 2026-05 to +0.65 in 2026-03. The scored period has 8 such months, so the counted intervals are
0.405 to 0.437 points on each side, against the 0.17-point threshold and experiment 748's
0.315-point headroom. A gain equal to the whole 0.315-point headroom would not by itself have moved
a counted interval off zero.

**M2 and M3 are effectively M0.** The median forecast of M2 differs from M0's by a median of 0.2166
points of capacity at series 28, and M3's by 0.0149. Before any fit, M2's input correlated 0.0077 at
night and -0.0495 at midday with arm R's median error. The mechanism that M2 and M3 were meant to
test did not operate, so the M2 and M3 results say nothing about night-level inputs or PV_Live
history in general.

**M1 is the only arm that moved the forecasts, and it helped mainly by calibration.** M1 scored
0.2043 points better than M0 at series 28 (difference D1, 97.5% interval -0.4079 to -0.0007), and
0.0117 worse at series 27. At series 28, M1's 90% band covers 0.8891 of readings against 0.8649 for
M0, and its mean error of the median is +5.945 against +6.691 points. M1 follows a temporary level
move more than M0 does, which is the wrong behaviour (0.374 against 0.298 at lead day 1, series 28;
ideal 0). M1 follows persistent steps more than M0 does, too (0.612 against 0.479 for a step 13 days
old, lead day 1, series 28; ideal 1).

**Every MSA arm leaves a jump in the median at 12:00 UTC (Coordinated Universal Time).** The jump is
1.7454 to 1.8212 points of capacity at series 28 and 3.7804 to 3.8412 at series 27, against -0.0696
and -0.0018 for arm R. Expert readers judge forecasts by eye, so the 12:00 UTC jump is a
believability problem before it is a score problem.

**The next experiment should remove the 12:00 UTC jump and test M1's injected-step training against
a plain recalibration of M0**, before any further level-following mechanism is added (see "What
the next experiment should answer").

## Verdict

**The pre-registered result comes first.** The verdict map in the front matter gives row 8,
`inconclusive`, and the prediction fails on its stated rule.

- **C0 to C3 at series 28 each have an interval that contains zero.** The points and 98.75%
  intervals are C0 +0.1036 (-0.3226 to +0.5298), C1 -0.1007 (-0.5056 to +0.3041), C2 +0.0965
  (-0.3407 to +0.5336), and C3 +0.1013 (-0.3255 to +0.5280), on 157,906 rows in 8 origin-month
  blocks. The data standard errors are 0.1581, 0.1479, 0.1623, and 0.1583, and the seed standard
  errors are 0.0641, 0.0663, 0.0655, and 0.0643. The seed pairs below zero are 1, 2, 1, and 1 of 5.
- **The row-3 rule for `supported` fails for every arm, because no upper bound is below 0.** Rows 4
  and 5 fail for the same reason (C0's upper bound is +0.5298). Row 6 (`refuted`) fails because the
  lower bounds of C1, C2, and C3 (-0.5056, -0.3407, and -0.3255) are below -0.17, so a gain worth
  porting is not ruled out. Row 7 does not apply, because the screen's futility rule did not fire.
- **The prediction fails.** The prediction was that C0's point is at or above zero (true, +0.1036),
  that C2's point is at or below -0.10 (false, +0.0965), that D2 is below zero (true by a hair,
  -0.0071), and that more than half of D2's gain falls within 14 days after a detected level shift
  (false: D2 is +0.0012 inside the slice and -0.0071 over all rows). The prediction fails on its own
  rule, because C2's point is above -0.10.
- **The nested readings D1 to D3 are not counted.** At series 28 over all rows, D1 (M1 minus M0) is
  -0.2043 (97.5% interval -0.4079 to -0.0007), D2 is -0.0071 (-0.1739 to +0.1596), and D3 is -0.0023
  (-0.1657 to +0.1611). In the slice of 0 to 14 days after a detected onset, D1 is -0.1968 (-0.4087
  to +0.0152), D2 is +0.0012, and D3 is -0.0025. At series 27 over all rows, D1 is +0.0117
  (-0.3366 to +0.3599), D2 is -0.0327, and D3 is -0.0002.
- **The contrasts at series 27 are descriptive.** C0 to C3 at series 27 are +0.1622 (-0.5168 to
  +0.8412), +0.1739 (-0.5545 to +0.9022), +0.1295 (-0.5529 to +0.8119), and +0.1620 (-0.5188 to
  +0.8428). Every MSA arm scores worse than arm R at series 27 by 0.13 to 0.17 points, and no
  interval resolves the difference.

**The experiment could not have detected a gain worth porting.** The counted half-widths are 0.426,
0.405, 0.437, and 0.427 points, against experiment 748's oracle headroom of 0.315 and the
porting threshold of 0.17 points. On this page's oracle, arm R's headroom is 0.088 (experiment
748's 0.315 used a different oracle), so a gain worth porting is even harder to detect. The plan expected
0.2 to 0.3 points, taken from experiment 753's
variants of arm R, which track each other from month to month and so give a narrow paired interval.
The MSA arms do not track arm R: the month-by-month difference of C0 at series 28 is -0.3703
(2025-11), -0.3621, +0.2284, +0.6361, +0.6489 (2026-03), +0.2457, -0.5035 (2026-05), and +0.4313.
Experiment 750's 0.12-point figure is seed noise alone. The seed standard deviation of the MSA arms'
5-seed CRPS at series 28 is 0.1132 to 0.1353 against 0.1399 for arm R, so the MSA arms' seed
variance is no larger than arm R's, as the plan assumed.

### Absolute scores

**Every arm beats month-by-half-hour climatology and the manual heuristic at both GSPs.** The
table gives the 13-level CRPS and the error of the median on the 157,906 scored rows of each series
(valid times before 2026-07-01, all leads). The error of the median is in the report's points of
capacity: the mean absolute error (MAE), then the mean error (positive means the median is too high).

| Forecast | CRPS, series 28 | MAE of the median, series 28 | Mean error of the median, series 28 | CRPS, series 27 | MAE of the median, series 27 | Mean error of the median, series 27 |
|---|---|---|---|---|---|---|
| Arm R (production, 10 seeds) | 12.7180 | 29.2985 | +10.5384 | 11.4773 | 25.3652 | -2.2768 |
| M0 (MSA) | 12.8216 | 28.7878 | +6.6912 | 11.6395 | 25.6646 | -6.3454 |
| M1 (injected steps) | 12.6173 | 28.2847 | +5.9447 | 11.6512 | 25.7569 | -6.0200 |
| M2 (night-level input) | 12.8145 | 28.7639 | +6.5074 | 11.6068 | 25.5621 | -6.2762 |
| M3 (PV_Live channel) | 12.8193 | 28.7864 | +6.6883 | 11.6393 | 25.6623 | -6.2905 |
| Climatology | 14.7919 | 35.6772 | +17.8040 | 12.2585 | 27.3220 | -6.4231 |
| Manual heuristic | 15.6721 | 35.2135 | +13.3753 | 12.8394 | 28.3378 | -5.2721 |

## Figures

![The counted and nested contrasts](headline.svg)

*Figure 1. Each arm's CRPS minus arm R's (C0 to C3) and minus M0's (D1 to D3), at both GSPs, with
the intervals and the 0.17-point porting threshold. Every counted interval crosses zero, and the
intervals are wider than the gain they were built to find.*

![The monthly level swing at series 28](level_swing.svg)

*Figure 2. The mean error of each system's median at series 28 by origin month, and each system's
oracle gain (the CRPS removed by subtracting each month's own mean error). The oracle gain is
larger for every MSA arm than for arm R.*

![CRPS in the four level-shift scenarios](slices.svg)

*Figure 3. CRPS in the four scenarios of the plan (all rows; outside, neither inside nor after;
inside, 0 to 14 days after a detected onset; and after, 14 to 21 days after a detected onset). The
detected onsets come from a hindsight rule on the readings, because NGED's event log holds no GSP
event.*

![Tails and cold winter nights](tails.svg)

*Figure 4. CRPS and mean error of the median in the lowest 5% of readings, the highest 5%, and cold
winter nights. At series 28 the lowest readings fall below M0's q01 forecast (the 1% quantile) in
18.4% of cases, and below arm R's in 12.2%.*

![Smoothness at the 12:00 UTC seam](smoothness.svg)

*Figure 5. The jump of the median forecast at the 12:00 UTC seam between lead days and at the
window edges. The MSA's lead-day rows come from separate samples, so each arm shows a seam that arm
R does not have.*

![Follow share on injected steps](follow_share.svg)

*Figure 6. The share of an injected 10%-of-capacity step that the median forecast copies, by step
age and lead day. The ideal is 1 for a persistent step and 0 for a temporary move.*

![A 14-day forecast, series 28, winter](forecasts_series_28_winter_14_days.svg)

*Figure 7. The full 14-day horizon of one winter forecast at series 28, against the readings, for
arm R and each arm.*

![A day-ahead forecast, series 28, summer](forecasts_series_28_summer_day_ahead.svg)

*Figure 8. The day-ahead forecast of one summer origin at series 28, against the readings, for arm R
and each arm.*

### More figures

**The remaining figures show the synthetic steps that M1 trains on, the detected level shifts, the
forecasts at both GSPs, the loss curves, and the attention maps.**

![Injected steps, windows 1 to 8, part 1](gallery_steps_1.svg)

*Synthetic-world gallery, part 1: four of the eight 15-day windows of real GSP readings with M1's
injected steps, each with the clean series, the injected series, and their difference (exactly zero
before the onset).*

![Injected steps, windows 1 to 8, part 2](gallery_steps_2.svg)

*Synthetic-world gallery, part 2: the other four windows.*

![Drawn depths, onset ages, and injected share](gallery_draws.svg)

*Synthetic-world gallery: the drawn step depths (3 to 30% of capacity, random sign), the onset ages,
and the share of samples injected per training pass (planned 30%).*

![Night levels with detected onsets](gallery_night_levels.svg)

*The real night-time level of each GSP from 2024 to 2026, with the onsets of the hindsight detector
marked.*

![A 14-day forecast, series 28, summer](forecasts_series_28_summer_14_days.svg)

*A 14-day forecast at series 28 from a summer origin.*

![A day-ahead forecast, series 28, winter](forecasts_series_28_winter_day_ahead.svg)

*A day-ahead forecast at series 28 from a winter origin.*

![A 14-day forecast, series 27, winter](forecasts_series_27_winter_14_days.svg)

*A 14-day forecast at series 27 from a winter origin.*

![A 14-day forecast, series 27, summer](forecasts_series_27_summer_14_days.svg)

*A 14-day forecast at series 27 from a summer origin.*

![A day-ahead forecast, series 27, winter](forecasts_series_27_winter_day_ahead.svg)

*A day-ahead forecast at series 27 from a winter origin.*

![A day-ahead forecast, series 27, summer](forecasts_series_27_summer_day_ahead.svg)

*A day-ahead forecast at series 27 from a summer origin.*

![Detected level shifts at series 28, part 1](level_shifts_series_28_part_1.svg)

*Four detected onsets at series 28, from 14 days before to 21 days after each, with the stitched
lead-day-1 and lead-day-7 medians of M0, the best MSA arm, and arm R.*

![Detected level shifts at series 28, part 2](level_shifts_series_28_part_2.svg)

*Four more detected onsets at series 28.*

![Detected level shifts at series 28, part 3](level_shifts_series_28_part_3.svg)

*The remaining detected onsets at series 28.*

![Detected level shifts at series 27, part 1](level_shifts_series_27_part_1.svg)

*Four detected onsets at series 27, drawn as at series 28.*

![Detected level shifts at series 27, part 2](level_shifts_series_27_part_2.svg)

*Four more detected onsets at series 27.*

![Detected level shifts at series 27, part 3](level_shifts_series_27_part_3.svg)

*The remaining detected onsets at series 27.*

![Smoothness, zoomed at the 12:00 UTC seams](smoothness_zoom.svg)

*Zoomed panels of the median forecast across the 12:00 UTC seams, where the MSA arms step and arm R
does not.*

![Loss curves](loss_curves.svg)

*Training and validation loss per pass of every arm and stage, for fold 2026-03 and seed 0, with
the pass whose state is stored marked.*

![Across-day attention at series 28](attention_across_series_28.svg)

*The attention that each day's row gives to the other days, for M0, M1, and M2 at series 28, on a
quiet origin and on origins 1, 3, and 7 days after a detected onset.*

![Across-day attention at series 27](attention_across_series_27.svg)

*The same across-day attention at series 27.*

![Read-out weights at series 28](attention_readout_series_28.svg)

*The weight that the read-out gives to each of the 14 history ages at series 28.*

![Read-out weights at series 27](attention_readout_series_27.svg)

*The same read-out weights at series 27.*

## Checks

- **Mean minus median forecast.** The mean forecast minus the median forecast, in points of capacity
  over the 157,906 scored rows, is -1.4479 (M0), -1.3650 (M1), -1.3895 (M2), -1.4463 (M3), and
  -3.6493 (arm R) at series 28, and -1.7985, -1.6265, -1.8321, -1.8022, and -3.0398 at series 27.
  The spread shifts the forecast of arm R by about twice as much as that of an MSA arm.
- **The error of the median beside each CRPS contrast.** At series 28 the MAE of the median is
  28.788 (M0), 28.285 (M1), 28.764 (M2), and 28.786 (M3) against 29.298 for arm R, and the mean
  error is +6.691, +5.945, +6.507, and +6.688 against +10.538. The share of readings below the
  median is 0.557, 0.550, 0.555, and 0.557 against 0.588. At series 27 the MAE of the median is
  25.665, 25.757, 25.562, and 25.662 against 25.365, and the mean error is -6.345, -6.020, -6.276,
  and -6.290 against -2.277. The three arms other than M1 are better than arm R at the median and
  worse in CRPS at series 28, so the two measures disagree in direction (trigger 3, see "Audit").
- **Which audit triggers fired.** Triggers 2, 3, and 6 fired, and triggers 1, 4, 5, and 7 did not
  hold for a counted contrast (see "Audit" for the triage).
- **M2 and M3 are effectively M0.** The median absolute change of the median forecast against M0 on
  the seed averages is 1.3805 (M1), 0.1212 (M2), and 0.0144 (M3) points of capacity at series 27,
  and 2.0093, 0.2166, and 0.0149 at series 28. The 90th percentile of the absolute change is 5.0280
  (M1), 1.0400 (M2), and 0.0811 (M3) points at series 28.
- **M2's reach before any fit was nil.** At series 28, over 242 origins, the correlation of M2's
  night-level input with arm R's median error over the next 14 days is 0.0077 for night half-hours
  and -0.0495 for midday half-hours. The plan's rule adds a midday input only if the midday
  correlation exceeds the night correlation, so no midday input was added, and M2 can address only
  the night part of the error.
- **M1 calibrates more than it follows.** At series 28, M1's 90% band covers 0.8891 of readings
  against 0.8649 for M0, 0.8685 for arm R, and 0.8607 for climatology. In the lowest 5% of readings,
  M1's median error is 53.72 points against 57.29 for M0, and 0.1535 of those readings fall below
  M1's q01, against 0.1843 for M0 and 0.1215 for arm R.
- **Following a step.** At lead day 1, series 28, the follow share of a persistent step by step age
  of 2, 4, 8, and 13 days is 0.0383, 0.1164, 0.3382, and 0.4788 for M0 (ideal 1) and 0.0483, 0.1512,
  0.4255, and 0.6120 for M1. The follow share of a temporary move that ended 2 days before the
  origin is 0.2977 for M0 and 0.3744 for M1 (ideal 0). The bank has folds 2026-01 and 2026-06 and
  seeds 0 and 1, and arm R is not run on it.
- **The level-swing reading contradicts the plan's label.** The monthly mean error of the median at
  series 28 has a standard deviation over the 8 months of 11.865 (arm R), 11.470 (M0), 9.819 (M1),
  11.472 (M2), and 11.473 (M3). The oracle gain (the CRPS removed by subtracting each month's own
  mean error) is 0.0881 for arm R and 0.2519 (M0), 0.2309 (M1), 0.2473 (M2), and 0.2529 (M3) for
  the MSA arms, so at series 28 each MSA arm leaves more level error to remove than arm R does. At
  series 27 the
  order reverses: arm R's oracle gain is 0.4363 against 0.2059 to 0.2569 for the MSA arms. The
  standard deviations of the monthly mean error are 9.819 to 11.473 for the MSA arms against 11.865
  for arm R at series 28, and 8.069 to 8.815 against 10.094 at series 27. The plan's rule
  labels an arm as shrinking the swing if its oracle gain is below 0.25 and its CRPS is not above
  arm R's. The printed report applies that label to M1 only. The label rests on a threshold taken
  from experiment 748, whose oracle gain for arm R was 0.315, and the Opus results review found
  that experiment 748 defined the oracle differently. This page therefore does not claim that M1
  shrinks the level swing.
- **Seam and window-edge excess.** The seam excess at 12:00 UTC (the absolute change of the median
  across the boundary minus the mean absolute change across neighbouring half-hours) is 1.7454
  (M0), 1.8212 (M1), 1.7477 (M2), and 1.7491 (M3) at series 28 against -0.0696 for arm R, and
  3.7958, 3.7804, 3.8412, and 3.7973 at series 27 against -0.0018. The seam table includes the July
  forecast medians of late-June origins (forecast
  medians only; no readings after 2026-06-30 are used). Arm R's window-edge excess at
  the 570-, 750-, and 930-minute edges is -0.1152, -0.1997, and +0.7331 at series 28, against
  -0.7011,
  -1.4190, and -2.4734 for M0.
- **Slices.** Of the 157,906 rows at series 28, 92,256 lie in the 0 to 14 days after a detected
  onset, so the "inside" slice holds 58% of the rows and selects little. The detector found 29
  onsets in all (14 at series 28 and 15 at series 27), of which 10 at series 28 and 11 at series 27
  fall in the selection months. CRPS inside the slice at series 28 is 12.3065 (M0), 12.1098 (M1),
  12.3078 (M2), 12.3040 (M3), and 12.3264 (arm R).
- **Fits.** No fit hit the pass cap of 120. Stage 3 stored its first pass in 26 of 40 fits of M0, 22
  of M1, 25 of M2, and 26 of M3, so stage 3 barely trains. The median best pass is 33 (stage 1), 5
  to 6 (stage 2), and 1 (stage 3).
- **Origin-time and leakage tests passed.** The poison test of prediction leaves every arm's
  forecast unchanged (maximum difference 0.0 for M0 to M3), and its negative control moves the
  forecasts by 0.2561 (M0), 0.2576 (M1), 0.2560 (M2), and 41.6790 (M3). The poison test of
  training compared 10,110, 2,988, and 2,988 samples in stages 1, 2, and 3 of fold 2026-03, and its
  negative control changed a batch in each stage. The hidden-power gate (fold 2026-03, seed 0,
  from a power file with every reading from the cutoff set to missing) matches the normal fits
  with a maximum difference of 0.0 for M0 and M1. The origin checks per fold are in
  `checks/origin_<fold>.json`.
- **Truth and sign.** Series 28's cleaned truth mean is +0.1374 (sign as expected), and the same
  value comes from the rebuilt cleaned table.
- **PV_Live coverage.** PV_Live is complete for every stage 2 window except 4 half-hours in the
  window of fold 2026-05 and 7 half-hours in the window of fold 2026-06, at each series. The stored
  file holds counts, not times.
- **Training weather fallback.** The share of training history cells that fall back from the ECMWF
  (European Centre for Medium-Range Weather Forecasts) ensemble (ENS) to analysis weather is 0.2366
  (2025-11), 0.1955, 0.1531, 0.1106, 0.0723, 0.0298, 0.0247, and 0.0247 (2026-06). Fold 2025-11 has
  0.2607 (series 28) and 0.2125 (series 27) of its history on fallback, and its month's contrast
  (-0.3703 at series 28, +0.2689 at series 27) does not stand out from the other months, whose
  contrasts range from -0.5035 to +0.6489 at series 28.
- **The CAMS-zero read-out.** Setting the two previous-day CAMS (Copernicus Atmosphere Monitoring
  Service) columns to zero lowers the CRPS by 0.1115 (M0) and 0.1042 (M1) at series 27 and by 0.0601
  and 0.0317 at series 28, so zeroing the columns, as production serves arm R, does not worsen the
  forecasts.
- **Screen and stop rules.** The four-fold screen passed and the futility rule did not fire. No
  arm scored worse than climatology there, and no stop rule fired.
- **Sizes of the run.** The run used 160 main fits and 2 hidden-gate fits, and 3.992
  GPU-process-hours against the 8.0-hour limit, read-outs included (the CAMS-zero read-out added
  0.218 h). The folder holds 2.337 GB, against
  the plan's 1.5 GB estimate and 3 GB ceiling.

## Audit

**Seven audit triggers were checked, and the Opus audit and the Opus results review both ran after the
code and write-up reviews.** The audit and review reports are in the maintainer's chat summary and
are not on disk, so this section records their findings as the session received them. A figure
marked "audit code" below comes from the audit's own re-derivation and is not printed by a
committed script.

- **Trigger 1 (a control fails): did not fire.** The poison tests, the hidden-power gate, and the
  sign check passed (see "Checks").
- **Trigger 2 (a result contradicts its prediction): fired and holds.** The prediction fails
  because C2's point is +0.0965. The page records the explanation: M2 barely changed the forecast,
  and its pre-fit reach was nil.
- **Trigger 3 (CRPS and the median error disagree): fired for C0, C2, and C3 at series 28, and the
  audit explained it from the lower tail.** CRPS is 0.10 points worse than arm R's while the median
  is better (MAE 28.79 against 29.30, mean error +6.7 against +10.5). The M arms' lowest 5% of
  readings fall below the forecast q01 in 18.4% of cases against 12.2% for arm R, so the M arms'
  lower quantiles are too high. By lead (audit code), M0 beats arm R at days 0 to 7 (by 0.09 to 0.24
  points) and loses at days 7 to 14 (by 0.31 and 0.39 points).
- **Trigger 4 (leaving one month out flips a contrast): does not hold for the counted contrasts.**
  The leave-one-month-out range at series 28 is +0.0208 to +0.1959 for C0, -0.1737 to -0.0001 for
  C1, +0.0133 to +0.1880 for C2, and +0.0186 to +0.1937 for C3, so no sign flips. At series 27,
  dropping 2026-03 flips all four contrasts to negative (-0.0589, -0.0753, -0.0898, and -0.0599).
  Series 27's contrasts are descriptive.
- **Trigger 5 (a nested arm beats its container): did not fire.**
- **Trigger 6 (the interval is more than twice as wide as a sister experiment's): fired and is
  explained.** The counted half-widths of 0.405 to 0.437 points exceed experiment 750's 0.1232 by
  3.3 to 3.5 times. Experiment 750's figure is seed noise alone, and the month-block data variance
  of the MSA contrast is the larger part (data standard error 0.148 to 0.162, seed 0.064 to 0.066).
- **Trigger 7 (a later design depends on this headline): not applicable.** The next step depends on
  the checks and not on the sign of a counted contrast.
- **The audit found no numerical error.** It reproduced the stored CRPS to 4e-15.

**The Opus results review passed the page's numbers, and the session accepted every finding.** The
findings, as the session received them, were that the half-width of 0.43 is real (the contrast
swings from -0.50 in 2026-05 to +0.65 in 2026-03 across 8 blocks); that the plan's 0.2 to 0.3 came
from experiment 753's variants of arm R; that the interval exceeds the 0.315 headroom, so the design
could not detect full removal of the swing; that M2 and M3 are effectively M0; that M1's gain is
largely widening and debiasing; that the oracle-gain table contradicts the label "shrinks the level
swing"; and that the seam excess is a believability concern. The session recorded no rejected
finding. One number in the review's summary does not appear in the printed report, and the page
leaves it out: a median absolute change of 5.3 points for M1 (the report prints 2.0093 at
series 28 and 1.3805 at series 27). The review also gave a temporary-move follow share of 0.32
against 0.24 (this matches series 27 at lead day 1,
0.3142 for M1 against 0.2445 for M0).

## What the next experiment should answer

**The next experiment should remove the 12:00 UTC seam and ask whether M1's gain over M0 survives a
plain recalibration of M0.** Three questions follow from this experiment's results. First, does an
MSA that forecasts the target day in one pass, or smooths across the 12:00 UTC boundary, lose the
seam without losing score? Second, does M0 with its quantiles widened and debiased by a fitted
correction, with no injected steps, match M1's 0.20-point gain over M0 at series 28? Third, does an
MSA that reads GSP power at the 3.5-hour delay that GSP readings allow, instead of the 24-hour delay
that experiment 713 keeps, close M0's loss against arm R at days 7 to 14? A follow-up would use a
contrast with less month-to-month noise than a contrast against arm R, because M1 minus M0 had a
data standard error of 0.052 against 0.148 for M1 minus arm R.

## Method

**The plan's full text, as committed with status `planned` before any fit, is in commit
`902558888`.** The front matter above still holds its hypothesis, prediction, and decision rule as
written.

### Architecture

- **The network is experiment 713's axial-attention demand network (the MSA), at the 2 GSPs.**
  [Experiment 713](../00713-msa-axial-attention-demand-network-part-1/result.md) (the MSA part 1)
  forecasts one target day of 48 half-hours from a matrix of the 14 previous days, with attention
  along the days and along the half-hours, and the number of series is set to 2 (series 28 is row 0,
  series 27 is row 1, the order of the GSP group's pool). M0 is experiment 713's `M1` arm (not this
  page's M1), with weather, date-time, and embedding encoders loaded from the pre-training of
  experiment 750's arm R for the same fold and seed and frozen.
- **The output is a 3-component mixture, read out at NGED's 13 delivery quantile levels.** The
  read-out bisects the mixture's distribution function (experiment 740's `mixture_quantiles_at`),
  rescales to shares of capacity, and stores the forecasts in experiment 750's layout (native 09:00
  UTC origin, 13 levels, and the mean).
- **M0 reads power with experiment 713's 24-hour delay.** The newest visible reading ends 24 hours
  before the 09:00 UTC native origin (`POWER_CAP_STEPS` is 48), although GSP readings are available
  after 3.5 hours ([experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md), the
  one-year backtest at the bulk and grid supply points). Arm R reads power at 3.5 hours.
- **The history rows read the weather that a live service holds at the origin.** The rule is
  [experiment 725](../00725-msa-live-buildable-history-weather/result.md)'s: ECMWF ensemble runs
  held at the origin at ages 2 to 6 days, CAMS analyses only up to UTC day D - 3, and ERA5 (ECMWF's
  fifth-generation reanalysis) analyses only from age 7. Every scored target row reads the ECMWF
  ensemble 00:00 UTC run of the origin day, issued 9 hours before the native origin.
- **M1 adds no parameters.** Its stages 2 and 3 train on persistent steps: each training sample
  receives a step with probability 0.3, with an onset drawn uniformly over the visible history
  tokens, a depth drawn uniformly from 3% to 30% of effective capacity with a random sign, added to
  every history token at or after the onset and to every target token (in standardised units).
  Missing half-hours stay missing. The design follows [experiment
  710](../00710-ens-only-one-shot-training-recipe/result.md)'s synthetic switching with the opposite
  reward, as the GSP research plan of 2026-12-04 proposed.
- **M2 adds about 400 parameters, all starting at zero.** The input `Δ` is the mean standardised
  reading over the visible night half-hours (periods ending 22:30 to 03:00 UTC) of the 2 newest
  history days minus the same mean over all 14, with a flag that is 1, and `Δ` 0, where fewer than 8
  night half-hours are visible. `[Δ, flag]` enters through a zero-initialised linear map (2 to 64)
  added to every target-row token and as 2 extra head inputs with zero weights.
- **M3 adds about 2,300 parameters, starting at zero.** M3 feeds PV_Live's half-hourly generation
  through [experiment 716](../00716-msa-unmetered-pv-part-1-history-estimate/result.md)'s
  history-token path after dividing by the series' effective capacity. The generation is for
  `BICF_1` (`gsp_id` 24, series 28) and `WALP_B` (`gsp_id` 298, series 27), stamped at the
  half-hour's end as [experiment
  753](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md) (the PV_Live
  auxiliary target) established. A history token sees the value only where its end stamp is at least
  48 hours before the native origin.
- **The GSP's children do not enter as rows.** [Experiment
  715](../00715-msa-neighbour-row-group-in-the-axial-attention-demand-network/result.md) found no
  gain from neighbour rows at the Primaries.
- **No input looks ahead of the origin.** Tests assert that each weather run was issued at or before
  the native origin, that the power mask hides every reading after the native origin minus 24
  hours, and that PV_Live is visible only where at least 48 hours old. The poison tests under
  "Checks" prove the power and PV_Live masks on the stored inputs.

### Training regime

- **Training follows experiment 713's three stages.** Stage 1 trains on daily origins from 2019-10
  to the fold's cutoff with ERA5 and CAMS target weather. Stage 2 trains on the 730 days before the
  cutoff with the ECMWF ensemble 00:00 UTC run, targets cut 3 further days. Stage 3 uses targets cut
  7 further days, a 90-day recency half-life, and the lag-only temporary shifts of [experiment
  581](../00581-robust-multiweek-lag-encoder-x3/result.md)'s bank, which teach the MSA not to follow
  a move that has ended.
- **M0 fits all three stages, and M1 to M3 fit stages 2 and 3 from M0's stage 1 of the same fold and
  seed.** Every Dk (Mk minus M0) is therefore paired by seed.
- **The optimiser is AdamW with batch 256 and a patience of 8.** Block dropout of history power
  follows experiment 713. The warm-up lasts 3 passes instead of 300 steps, and the pass cap is 120
  with no rerun (experiment 713 capped at 60 and reran capped stages at 120), because a pass at 2
  GSPs holds about one eighth of the samples of a pass over 16 Primaries. PyTorch's deterministic
  mode is on.
- **The data are series 28 and series 27, pooled in one network per fold and seed.** Series 28
  carries the corrected sign everywhere, read through experiment 740's observed-power file and
  `cleaned_truth`. The `substation_zero` rule's flags (855 at series 28 and 1 at series 27) are
  dropped. Every training process sets the cleaned power to missing from the fold's cutoff on.
  Prediction runs in a separate process.
- **There are 8 monthly folds, 2025-11 to 2026-06, each refitted on the first of its month, and 5
  seeds (0 to 4) per arm.** The folds 2026-07 to 2026-09 are not fitted, because their valid times
  decide nothing. The fold 2026-10 is not fitted either, because the ERA5 weather table ends on
  2026-10-31 and does not cover the fold's forecast windows. The first plan fitted it at 2 seeds for
  report-only plots, and that departure is disclosed here.
- **The fits are 160 main fits (40 three-stage fits of M0 and 120 two-stage fits of M1, M2, and M3)
  and 2 hidden-gate fits, for 3.992 GPU-process-hours.** The fitted state files, forecasts at 13
  levels, loss histories, and score tables fill 2.337 GB.
- **The synthetic world is M1's injected steps.** The gallery draws them on the real stage 2 stream
  of fold 2026-03, seed 0, and the smoke check confirmed that the injected samples (884 samples,
  31.7% of the stream, depths 0.0327 to 0.2985, both signs) carry a nonzero step from the onset on.
- **The timing projection was corrected before any main-run fit.** The first formula multiplied each
  arm's seed-0 fit and predict time (251 s for M0, 183 s for M1, 171 s for M2, and 160 s for M3) by
  40, which counted the fixed time of each fit (building the fold's data) once per seed. One process
  fits and predicts all 5 seeds of an arm and fold and spends that time once. The first formula
  projected 9.73 GPU-process-hours (`p3.log`), above the 8.0-hour stop line. The corrected formula
  takes each arm's fixed time from the smoke run, counts it 8 times, and adds the marginal per-seed
  time 40 times, and projects 6.53 GPU-process-hours (`p3h.log`). Phase P3
  also scored fold 2026-03 at seed 0 before the correction, and nobody read those scores before the
  correction.
- **The last code fixes had different levels of review.** The commit history shows the fixes after
  the second Opus code review: the predict script's closure hash, the exit trap of the launcher, the
  seam filter, sourcing `env.sh` once, the scorer's error on a missing onsets file, the skip of the
  one-seed jackknife, and docstring edits. Each of these fixes was checked by one Opus diff
  re-check or by the tests alone, as the commit subjects show (`e8c2abdd8`, `7615ee738`,
  `1605f64c2`, `d684123c8`, `f8bff8983`, `8c4daa146`, `8e6171513`, and `50a38923a`), and the commit
  messages carry no record of which commit had which check. Three later commits changed the figure
  code after the results review: `50a38923a` (figures), `36d80fc3f` (the finished write-up draft and
  figure fixes), and `e0a24dd7e` (clipping every figure window at the selection end), and
  `c314d409b` regenerated the night-level gallery from source. No stored figure was patched by
  hand; every SVG is regenerated by the committed scripts. The smoke review marker was re-recorded
  after these small edits. The marker lines in the logs print 196, 195, 194, and 193 matching script
  hashes in different
  runs (the logs also print 192 in four lines), and this page does not explain the difference.

### Measurement

- **The counted contrasts are C0 to C3, the 13-level CRPS of an M arm's 5-seed quantile average
  minus arm R's 10-seed quantile average, at series 28, all leads, valid times before 2026-07-01 (8
  origin-month blocks).** Arm R's forecasts are experiment 750's stored seeds 0 to 9, read in place
  and not refitted. The seeds' quantiles are averaged level by level and sorted.
- **Each interval is the point plus or minus z = 2.4977 (two-sided 98.75%, a Bonferroni correction
  over 4 contrasts) times the square root of the data variance plus the seed variance.** The data
  variance comes from a month-block bootstrap of the per-row contrast (8 blocks, 20,000 resamples),
  and the seed variance is the delete-one-seed jackknife variance of each average, summed over the
  arm and arm R, as in experiment 753.
- **The nested readings D1 to D3 (Mk minus M0, paired by seed) use a 97.5% interval and are not
  counted.** The same holds for C0 to C3 at series 27.
- **The smallest gain worth porting is 0.17 points of capacity at series 28.** The reasons are that
  any MSA arm adds a model family and a history-matrix pipeline to production (M3 adds a daily
  PV_Live feed), and that 0.17 is experiment 750's 10-against-10 seed-noise half-width at series 28
  (0.1232, a 97.5% figure) rescaled to 98.75% (times 2.4977 / 2.2414) and to 5 seeds against 10
  (times the square root of 1.5).
- **The verdict rows and stop rules are in the front matter's decision rule.** The timing gate, the
  four-fold screen's futility rule, the 8.0-hour GPU line, and the 5 GB storage line each stopped
  nothing.
- **Metrics are in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times
  the mean pinball loss over the 13 levels.** The report also prints the MAE and mean error of the
  median, the share of readings below the median by month, the 90% band's coverage, the lowest 5%,
  highest 5%, and cold-winter-night groups, and the lead bands (days 0 to 1, 1 to 3, 3 to 7, 7 to
  10, and 10 to 14). Every MSA arm, arm R, and the baselines are scored on the intersection of their
  keys. The baselines are month-by-half-hour climatology and the production manual heuristic, as
  experiment 740 stored them.
- **The level shifts are detected by a hindsight rule, used only for slices and plots.** The night
  level of day d is the mean reading over the night ending on day d (at least 8 of the 10 night
  half-hours present). The statistic is the mean night level of days d to d + 6 minus that of days
  d - 7 to d - 1 (each with at least 5 nights). An onset is a day whose statistic is at least 8% of
  effective capacity in magnitude, is the largest in magnitude within 7 days either side, and lies
  at least 14 days after the previous onset. The slices are all rows, outside (neither inside nor
  after), inside (0 to 14 days after an onset), and after (14 to 21 days after an onset).
- **The level-swing reading** compares each arm's monthly mean error of the median, its standard
  deviation over the 8 months, and the hindsight oracle gain of experiment 748.
- **The follow share on injected steps** is prediction only: on the test origins of folds 2026-01
  and 2026-06, seeds 0 and 1, each arm forecasts with a persistent step of plus or minus 10% of
  capacity injected into the history from a mid-day onset (13:30 UTC) at ages 2, 4, 8, and 13 days,
  and with a temporary move of the same depth that ended 2 days before the origin. The share is the
  change in the median divided by the step.
- **Smoothness** is the lead-day seam excess at 12:00 UTC and experiment 742's window-edge excess at
  09:30, 12:30, and 15:30 UTC up to 144 hours of lead.
- **The seed standard deviation of the 5-seed CRPS is printed beside arm R's** to test the plan's
  assumption of equal seed variance: 0.1399 (arm R), 0.1132 (M0), 0.1353 (M1), 0.1138 (M2), and
  0.1133 (M3) at series 28.
- **The standing practices followed** are monthly refits, cleaned data, every fitted state file and
  loss history saved, stored forecasts reused, a screen first with a stop rule, tails, forecast
  example plots, level-shift plots, loss plots, origin-time tests, scoring one fold at a time, a
  per-phase time log, review markers that gate each phase, a mid-day-onset test and oracle check of
  the follow share, the synthetic-world gallery, and a draft pull request. The D15 and D18 cut and
  the avoidable-curtailment cost do not apply to the GSPs.
- **Earlier advice followed and departed from.** The experiment followed experiment 750's advice to
  use arm R's 10-seed average as the control and to read contrasts against its seed-noise
  half-width, experiment 753's expected half-widths (which proved too small for the MSA), experiment
  748's advice to measure a median's bias by the share of readings below it, experiment 740's
  corrected sign and CAMS-zero read-out, experiment 725's live-buildable history weather, and
  [experiment 733](../00733-msa-forecaster-with-untangled-d8-history/result.md)'s advice to time a
  fit before fixing the pass cap. It departed from experiment 750's 10 seeds per arm (5 seeds, to
  halve GPU time), from experiment 713's advice to score a learned read-out with no attention, from
  experiment 716's advice to use a wrong-day placebo for a history input (M3 has none), and from
  [experiment 738](../00738-msa-survival-mixture-prevailing-forecast/result.md)'s longer memory (the
  brief fixed 14 days).

## Files

**Code, in `ml-experiments/00756-gsp-msa-level-following-arms-part-1/`.**

- `e00756_common.py` holds the constants, paths, review gates, the time log, and the failure
  records.
- `e00756_patch.py` sets the number of series of experiment 713's network to 2.
- `e00756_model.py` holds `GspMsaNet`, the axial-attention network with each arm's additions.
- `e00756_level.py` holds M2's input, M1's step injection, and the hindsight detector (it feeds
  slices and plots only).
- `e00756_inputs.py` adapts experiment 669's GSP input closure to the network, and builds the dense
  inputs.
- `e00756_train.py` is the stage loop with the arms' additions.
- `e00756_fit.py` fits one arm and fold at several seeds (GPU).
- `e00756_predict.py` forecasts the scored origins of one arm and fold in a separate process.
- `e00756_checks.py` runs the pre-fit and between-fit checks (adapter, M2's reach, PV_Live coverage,
  ENS fallback, origin time, poison tests, hidden-power comparison, storage).
- `e00756_gallery.py` draws the synthetic-world gallery of M1's injected steps.
- `e00756_readouts.py` runs the follow-share bank, the attention read-out, and the CAMS-zero
  forecast.
- `e00756_score.py` writes per-row losses and seed-jackknife sums, one fold at a time.
- `e00756_stored.py` computes the oracle, gap, and tails readings from the stored forecasts.
- `e00756_report.py` computes the contrasts, the verdict, and the screen, and writes
  `logs/report.txt` and `scores/verdict.json`.
- `e00756_prints.py` prints the readings that the report omits (seam, follow share, early stopping,
  slices with the baselines, oracle gains, the median change against M0, and per-month contrasts).
  Its output is the source of the page's numbers that the report does not print.
- `e00756_figures.py` draws the figures in this folder, and `e00756_plots.py` holds shared chart
  constants.
- `e00756_run740.py` runs one of experiment 740's scripts unchanged, gated on this experiment's copy
  of its review markers.
- `gpu.sh` and `run_phases.sh` launch each phase in a memory-capped scope, on cores 16 to 23, with
  at most one GPU process.
- `test_e00756_guards.py` and `test_e00756_prints.py` test imported names, level logic, the scorer,
  the verdict, and the printed readings.
- The scripts import experiments 713, 716, 725, 740, and 753 (see [experiment
  713](../00713-msa-axial-attention-demand-network-part-1/result.md) and the others linked in
  "Method"), and are outside the review-marker hashes. Git shows no change to them since the plan commit
  (`git diff 902558888 HEAD --stat` over those experiments' folders is empty).

**Data, under `data/ml-experiments/00756-gsp-msa-level-following-arms-part-1/` (private, never
committed).**

- `models/<arm>/` holds the fitted state files (read by prediction, written by fitting).
- `loss_history/<arm>/` holds each fit's training and validation loss per pass.
- `seed_preds13/<arm>/` and `seed_preds13/<arm>_camszero/` hold each seed's 13-level forecasts and
  the CAMS-zero variants of M0 and M1.
- `scores/` holds per-row losses (`losses/<month>.parquet`), seam and window-edge tables (`seam/`,
  `edge/`), the stored-forecast readings (`stored/`), `meta.json`, `screen_passed.json`, and
  `verdict.json`.
- `checks/` holds the JSON output of every check, among them `delta_reach.json`, `detector.json`,
  `pvlive_coverage.json`, `ens_fallback_<fold>.json`, `origin_<fold>.json`, `hidden_compare.json`,
  `synthetic_2026-03.json`, and `storage.json`.
- `readouts/` holds the follow-share bank (`follow*.parquet`) and the attention read-outs.
- `cache/` holds the dense input arrays of the 2 series. `hidden/` holds the hidden-power gate fits.
  `chain/` holds the arm R chain files. `reviews/` holds the review markers.
- `logs/` holds `report.txt`, `phase_times.tsv`, and the failure records.

**Inputs from earlier experiments.** Arm R's 10-seed forecasts, pre-trained encoders, and cleaned
truth come from [experiment 750](../00750-gsp-lag-network-ten-seeds/result.md) and [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md). The injected-shift bank is
experiment 581's. The MSA is [experiment
713](../00713-msa-axial-attention-demand-network-part-1/result.md).
