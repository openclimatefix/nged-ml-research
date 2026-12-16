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
status: finished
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
  (arm E0B), a smaller bias than E0 in the four autumn months, and a bias not significantly larger
  than E0B's in those months and in November 2026. The mechanism is that the fixed multiplier
  carries all of the recent bias forward at every lead, which helps when the bias persists and
  harms when it does not, while a learned model can shrink the carried bias with lead and with how
  well the recent errors predicted themselves.
prediction: >-
  Written before any fit. Every contrast is the comparison arm minus L, so a positive value favours
  L. B is the mean over a block's months of the absolute monthly mean error of the median, in points
  of capacity; the signed mean error is printed beside it. (1) CRPS(E0) - CRPS(L) over Y: +0.02
  (-0.07 to +0.11). (2) CRPS(E0B) - CRPS(L) over Y: +0.30 (+0.09 to +0.51), because E0B's CRPS is
  0.28 above E0's in experiment 795. (3) B in D: E0 5.46, E0B 3.44, L 3.9 (3.0 to 4.8), so B(E0) -
  B(L) is +1.6 (+0.4 to +2.8) and B(E0B) - B(L) is -0.5 (-1.5 to +0.5). (4) B in K: E0 8.63, E0B
  1.65, L 4.0 (1.5 to 6.5); L is expected to carry less of the November bias than E0B, because the
  shrinkage that spares the 14-month CRPS also spares that month's persistent error. (5) Inside90
  over Y for L: 90% (86% to 93%); share above q99 over Y: 1.5% (0.8% to 2.5%). (6) CRPS(L-bias) -
  CRPS(L) over Y: +0.04 (-0.03 to +0.12), so most of any gain comes from the level and not from the
  ranges. (7) Predicted verdict: `partly supported`. The bias contrast against E0B is likely to be
  below zero in point estimate (E0B fixes the autumn bias better than a shrunk correction does), and
  that alone keeps `supported` and `small gain` out of reach; the CRPS gain against E0 is also
  unlikely to reach the 0.15-point bar.
decision_rule: >-
  Written before any fit. See the verdict mapping below, which is part of the decision rule. Rows,
  truth, blocks, and the month-block bootstrap are experiment 795's, unchanged (row set
  `solar_origins_2025-09_to_2026-11_v1`): daylight half-hours (sun at least 5 degrees up) of the six
  metered solar farms on 00 UTC runs at leads 12 to 347.5 hours. Y is the 14 origin months 2025-09
  to 2026-10 without experiment 788's data gap; D is the four autumn months (2025-09, 2025-10,
  2026-09, 2026-10); K is the runs of 2026-11-01 to 2026-11-27, scored once after the facts of Y and
  D are committed. Intervals resample the four origin blocks of each month, 20,000 resamples, one
  set of draws for every arm, RNG seed 805 (overriding experiment 795's), each draw's deviation
  inflated by the square root of 4/3. All contrasts are the comparison arm minus L. Deciding
  contrasts, all at 97.5% (a verdict needs every one of its conditions to hold together, so no
  multiplicity correction applies): CRPS E0 minus L over Y, CRPS E0B minus L over Y, B(E0) minus
  B(L) over D, and B(E0B) minus B(L) over D. A gain is an inflated interval wholly above zero, a loss
  is one wholly below zero, and L is non-inferior to E0 on CRPS when the lower bound of the interval
  of E0 minus L is above -0.10 (the margin of experiment 796, 1.4% of E0's 7.09). Power check on
  stored tables (read-only, written to `scores/power_check.json`). Two real contrasts: E0 minus E0B
  has 97.5% half-widths of 0.18 CRPS points over Y and 0.83 points of B over D. One proxy for L,
  a shrunk correction (E0 times the square root of the 28-day ratio, "E0H"): E0H against E0
  has a CRPS point of -0.019 over Y with half-width 0.073, so non-inferiority at -0.10 is reachable
  but only just, and a B contrast point of +0.91 over D with half-width 0.40; E0B minus E0H has a
  CRPS point of +0.267 over Y and a B point of -1.118 over D, so a shrunk correction loses to E0B on
  bias. A CRPS contrast against E0 for a combiner of this kind therefore has a half-width of about
  0.07 to 0.1 points, so a point estimate near +0.1 would be needed for the interval to exclude
  zero; the 0.15 bar below is set by the cost of porting and is not derived from this power check.
  Smallest CRPS gain worth porting against E0: 0.15 points (2.1% of 7.09), because L adds a stage
  that needs 71 days of stored forecasts, observed power under a day old, and eight months of
  stored forecasts to train on. Smallest bias gain worth porting: 1.0 point of B in D, as in
  experiment 795.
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
verdict: partly supported
best_arm: >-
  L (the learned combiner) for CRPS against E0, 0.36 points of capacity better in November 2026
  (97.5% interval 0.10 to 0.52), and no better than E0 over the 14 months (0.01 points, interval
  -0.04 to 0.05). E0B (the fixed 28-day multiplier) for bias, 1.65 points in November 2026 against
  6.85 for L.
headline: >-
  A learned combiner of the last 28 days of forecast errors improves on the ENS-trained solar
  network's bias (1.17 points of capacity less in the four autumn months, interval 0.82 to 1.51) and
  repairs the network's CRPS loss from the fixed 28-day multiplier (0.30 points over 14 months,
  interval 0.15 to 0.46), but it does not improve CRPS over the network itself, and it leaves 5.2
  points more November 2026 bias than the fixed multiplier does.
lessons: >-
  The ridge penalty shrinks the learned correction so far that the combiner keeps about a quarter of
  the fixed multiplier's November 2026 bias reduction (1.78 points against 6.98). Validation chose
  the strongest penalty in the grid for 10 of 15 folds, and in all 10 the validation loss was
  lowest at that end of the grid, so a wider grid might move the result. The calendar inputs help in
  November 2026 and not over the 14 months.
take_home_message: >-
  Correcting the solar forecast with a learned regression model of its own recent errors gives better-behaved
  forecast ranges than the fixed 28-day correction, but leaves most of the autumn under-forecast in
  place, and it is no more accurate than the uncorrected neural network over the 14 months. The fixed
  28-day correction removes more of the bias and costs more in CRPS. A learned correction with a
  weaker ridge penalty is the next idea to test, and is not worth porting as it stands.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Do not port the learned 28-day combiner of experiment 805 as it stands: over the 14 months its
    CRPS equals the ENS-trained network's, and in November 2026 it leaves 5.2 points more bias than
    the fixed 28-day multiplier (C1, and the K bias contrast against E0B).
  - >-
    Before testing a learned correction of recent forecast errors again, extend the ridge grid
    upward and downward, because the strongest penalty won in 10 of 15 folds and validation loss
    was lowest there in all 10 (the lambda table).
  - >-
    Compare a correction that targets autumn bias against the fixed 28-day multiplier on a month
    whose bias persisted, because the fixed multiplier is the best arm there (the November 2026 bias
    contrast against E0B).
  - >-
    Keep the calendar inputs out of a recent-error combiner unless a test month needs them: they
    moved CRPS by 0.003 over the 14 months and by 0.125 in November 2026 (the calendar control).
---

**We asked whether a small regression model, fitted to the last 28 days of a solar forecast's own
errors, can correct that forecast better than a fixed rule can.** The forecast is a neural network
that predicts the power of six metered solar farms from the ENS weather forecast, as 11 quantiles
from the 1st to the 99th percentile. The fixed rule multiplies every quantile by the ratio of the
farms' observed power to the neural network's median over the last 28 days. We fitted a combiner on
25 summaries of the recent errors and of the forecast itself. The combiner outputs one multiplier for
the level and two widening factors for the lower and upper quantiles. We scored it on 15 forecast
months, 2025-09 to 2026-11. The combiner cut the autumn under-forecast by about a fifth and matched
the neural network's accuracy over the 14 months, but the fixed rule removed far more of the November
2026 under-forecast. The verdict is `partly supported`.

## Arms and measures

**Arms.** E0 is the seed-averaged ENS-trained solar network of
[experiment 795 (solar network trained on CAMS and ERA5, fed ENS)](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md).
E0B is E0 times its trailing 28-day ratio, as in experiment 795. L is the combiner described under
"Method". L-bias learns only the level multiplier. L-nocal drops the month inputs. L-late is trained
on rows from 2025-09 on, for the folds from 2026-03. E0R is the reference of
[experiment 796 (solar A2 band recalibration)](../00796-solar-a2-band-recalibration/result.md).

**Measures, all in points of capacity (power divided by the farm's capacity scale, times 100).**
CRPS is twice the mean pinball loss over the 11 quantiles; smaller is better. E is the mean error of
the median forecast, positive when the median is too high. B is the mean over a block's months of
the absolute monthly E; smaller is better. Blocks: Y is the 14 origin months 2025-09 to 2026-10, D
is the four autumn months within Y, and K is November 2026, scored once after the facts of Y and D
were committed. Every contrast is the comparison arm minus L, so a positive value favours L.

## Verdict

**The verdict is `partly supported`, branch (f) of the registered mapping, as the plan predicted.**
L is non-inferior to E0 on CRPS, gains on bias against E0 in D, and does not lose to E0B on CRPS.
The conditions that failed are: CRPS gain against E0 over Y (the point is +0.01, below the
+0.15 bar and with an interval that includes zero), the bias contrast against E0B in D (E0B is
better, not a tie), and the confirmation block (the K bias contrast against E0B is a loss for L).
The Y and D facts were committed in the pull request before K was scored.

**The CRPS gain against E0 comes from November 2026 alone.** Over the 14 development months L
equals E0 (+0.010, interval -0.041 to +0.054), and that is why the condition `crps_gain_vs_E0`
failed. In K the gain is +0.361 (0.10 to 0.52), one month in which E0's bias was 8.6 points.

The registered conditions of the three upper branches, each also needing every control to pass:

- **(d) `supported`:** CRPS of E0 minus L and of E0B minus L both gain over Y, the first by at least
  +0.15; B of E0 minus L gains over D by at least +1.0; B of E0B minus L has a point of at least 0
  and is not a loss; in K the points of the two CRPS contrasts and of B against E0 are positive and
  B against E0B is not a loss; both calibration conditions hold; and the calendar control does not
  cap.
- **(e) `small gain`:** as (d), except that the CRPS gain against E0 over Y has an interval above
  zero and a point below +0.15.
- **(f) `partly supported`:** L is non-inferior to E0 on CRPS over Y (lower bound of E0 minus L above
  -0.10), B of E0 minus L gains over D or CRPS of E0 minus L gains over Y, and CRPS of E0B minus L is
  not a loss over Y, but (d) and (e) fail.

L meets (f). It fails (d) and (e) on the CRPS gain against E0 (C1 below) and on the autumn bias
against E0B (C4 below).

| Block | Measure | E0 | E0B | L |
|---|---|---|---|---|
| Y | CRPS | 7.088 | 7.374 | 7.078 |
| Y | MAE of the median | 13.688 | 13.855 | 13.686 |
| Y | inside90 (%) / share above q99 (%) | 88.9 / 1.32 | 87.4 / 4.21 | 91.1 / 1.36 |
| D | B (E, all four months negative) | 5.46 | 3.44 | 4.29 |
| D | CRPS | 7.906 | 7.953 | 7.767 |
| K | B (E) | 8.63 (-8.63) | 1.65 (-1.65) | 6.85 (-6.85) |
| K | CRPS | 6.647 | 6.709 | 6.286 |
| K | inside90 (%) / share above q99 (%) | 86.1 / 4.81 | 98.4 / 0.00 | 90.7 / 1.55 |

**Deciding contrasts, comparison minus L, at 97.5%.** C1 is CRPS of E0 minus L over Y: +0.010
(-0.041 to +0.054). C2 is CRPS of E0B minus L over Y: +0.296 (+0.150 to +0.457). C3 is B of E0
minus L over D: +1.171 (+0.822 to +1.507). C4 is B of E0B minus L over D: -0.856 (-1.413 to
-0.124), so E0B has the smaller autumn bias.

**Confirmation in K, comparison minus L, at 97.5%.** CRPS E0 minus L is +0.361 (+0.101 to +0.516).
CRPS E0B minus L is +0.422 (-0.239 to +1.192). B of E0 minus L is +1.780 (+1.548 to +1.986). B of
E0B minus L is -5.202 (-6.905 to -0.315). In K the mean error of the median is -8.63 for E0, -1.65
for E0B, and -6.85 for L, so all three arms forecast too low. **These K results come from one month,
so they may not repeat.**

![Monthly mean error of the median for E0, E0B, and L](monthly-error.svg)

**E0B corrects the persistent autumn error and overshoots when the error reverses.** In 2026-03
the median is too high by 8.4 points for E0, 8.1 for L, and 4.5 for E0B. In 2026-04 E0B's mean error
is -8.0, while E0's is +0.1 and L's is -2.3.

## Calibration, controls, and variants

**L's 90% ranges are close to calibrated over the 14 months and in K.** Inside90 is 91.1% in Y and
90.7% in K, and the share of observations above q99 is 1.36% in Y and 1.55% in K. Both pass the
registered calibration conditions (85% to 95%, and at most 2.5%). E0B's ranges are too narrow in Y
(4.21% above q99) and too wide in K (98.4% inside90).

**The calendar inputs did not matter over the 14 months and mattered in K.** L-nocal minus L is +0.003
CRPS points over Y (-0.019 to +0.028) and -0.037 (-0.072 to -0.002) over D, and its D bias is 0.28
points smaller than L's. In K the contrast is +0.125 (0.039 to 0.230), so removing the month inputs
costs CRPS there. K is a single month, so the contrast may not repeat. Neither registered
calendar threshold (+0.05 CRPS, +0.5 B) is exceeded in Y or D.

**The other variants.** L-bias minus L is -0.006 CRPS over Y (-0.020 to +0.008) and +0.087 for B
(-0.028 to +0.153), so the widening factors add little in CRPS. L-late minus L is +0.016
(-0.048 to +0.085) over the 9 folds from 2026-03, so the weaker early refits do not matter. In K,
L-late has the lowest CRPS of the combiners (6.264, against 6.286 for L).

## Checks

- **Median minus mean forecast.** The scorer stores the gap per arm in the facts files. This page
  does not tabulate it, and the value is approximate for the arms that widen the quantiles.
- **Mean error beside every quantile contrast.** L beats E0 on both CRPS and the MAE of the median
  in K (6.286 against 6.647, and 12.19 against 12.63), and beats E0B on both (12.19 against 12.59).
  Over Y the MAE of L and E0 is the same (13.686 and 13.688). No contrast points in opposite
  directions on the two measures.
- **Leave-one-farm-out (trigger 4).** Dropping each of the six farms in turn changed the class of
  no CRPS contrast on K or Y. The K CRPS contrast against E0 stayed between +0.232 and +0.435, and
  the K bias contrast against E0B stayed between -5.44 and -4.68, but its interval reaches zero
  when the first farm is dropped (upper bound +0.083) and when the fourth is dropped (+0.276). The
  Y CRPS contrast against E0 stayed at -0.021 to +0.031 and changed sign in 2 of 6 drops.
- **Triggers.** Trigger 4 did not fire. Trigger 5 fires on K only: the L-nocal control moves CRPS by
  0.125, above its 95% half-width of about 0.10, and the Y gap is zero. Triggers 1, 2, 3, and 7 did
  not fire, and trigger 6 was not evaluated, because K is one month and its interval is wider by
  construction. No audit was run.
- **Controls.** Look-ahead (4,362 runs, 312 recomputed, no mismatch), brute-force rebuild of 60
  farm-run pairs (largest difference 2.2e-7), the known-answer test against experiment 795's E0B
  ratio (4.3e-5, below the 1e-4 tolerance), the all-zero check (7e-15), the reused-fit check (mean
  difference 0.0 points), the sign and verdict-branch unit tests, and the reproduction of
  experiment 795's E0 and E0B numbers in Y, D, and K (largest difference 3.6e-15) all passed.
- **Loss and convergence.** The loss figure shows the fit that chose lambda for L in the fold of
  2026-10. The last-50-step change exceeded 1e-3 in 2 of 15 L fits, 0 of 15 L-bias fits, 3 of 15
  L-nocal fits, and 5 of 9 L-late fits (10 in all). The unconverged fits are in the stored fold
  files and are not dropped.
- **No example forecast plot is shown.** The page has no day-ahead or 14-day forecast plot against
  observed power, so a reader cannot see here how the bands widen with lead time.

![Training and validation loss of one L fit](loss.svg)

**Lambda was the top of the grid for most folds.** The table counts the folds that chose each
lambda, and gives L's validation loss (mean pinball loss, points of capacity) averaged over its 15
folds.

| lambda | L | L-bias | L-nocal | L-late | L mean validation loss |
|---|---|---|---|---|---|
| 0.01 | 0 | 1 | 2 | 0 | 3.567 |
| 0.1 | 3 | 0 | 4 | 2 | 3.564 |
| 1 | 2 | 0 | 2 | 1 | 3.543 |
| 10 | 10 | 14 | 7 | 6 | 3.500 |

In all 10 folds where L chose lambda = 10, its validation loss at 10 was lower than at 1. In every
fold that chose lambda = 10, no weight exceeded 0.05, and the largest absolute weight of any chosen
L fit was 0.144. These facts point at a combiner that the penalty holds close to E0 (L is nearly E0
plus a small level correction). A wider grid is a follow-up for the maintainer; the grid stayed as
registered.

## Production port

**The learned combiner is not for production version 1.0.** It beats no arm on CRPS over the 14
months and trails the fixed 28-day multiplier on bias in D and K. The port requirements in the plan
stand if a later experiment changes that: stored 11-quantile forecasts for at least 71 days, observed
power under a day old, hindcasts of the served 18-input network, and E0 returned when the 28-day
window has fewer than 50 daylight half-hours or is more than 7 days stale.

## Data bugs found and how they were corrected

- **Float32 sum in experiment 795's E0B ratio.** `trailing_ratios` sums float32 observed power with a
  float32 cumulative sum, so the log ratio of its E0B carries an error of at most 4.3e-5. The
  known-answer check detects it. This experiment scores experiment 795's published E0B unchanged,
  and the check's tolerance is 1e-4. With the sum cast to float64 the difference is 5.6e-17.
- **Float32 observed power in the brute-force check.** `obs_mw` is float32, so the rebuild of the
  features differs from the stored features by up to 2.2e-7. The check's tolerance is 1e-5. A window
  shifted by one half-hour differs by up to 0.029, so the check still detects a wrong window.
- **A farm with a 49-day gap in observed power at the start of the scored period.** Its 28-day window
  fails the 50-half-hour floor, so 1,959 rows (0.29% of Y and 1.08% of D, all in D) are served as E0.
  No row is dropped.
- **32 farm-months with under 80% of the median monthly count of observed half-hours.** Five or six
  farms fall below the line in each month from 2024-10 to 2025-02, and one farm in each of 2024-06,
  2025-03, and 2025-08. The 50-half-hour floor stops a sparse window from producing a feature.
- **Windows that differ from experiment 795's E0B window.** The extra refits feed windows that
  experiment 795 built from its own refits only, so 2.4% of Y rows (8.9% of D rows) have a 28-day
  window that differs from E0B's. No K row does.
- **One extra refit above the flag line.** The extra refit of 2025-03 has CRPS 10.84, above the 10.4
  flag line and below the 13.9 drop line. It is kept, and no refit is dropped.
- **An empty 28-day window.** The brute-force check takes a mean over a window that is empty for the
  farm with the gap. The check guards the empty case, and a unit test covers it.

## Review findings answered or accepted

Fresh Opus agents reviewed the plan and the code before any score. They found 3 blockers and 19
should-fix items, and every one is fixed. Eleven minor items are accepted without a fix, because none
can produce a wrong number: for example, a docstring that overstates what a check recomputes, and a
`timeout` command without a kill-after option. The plan, with the verdict mapping and the
prediction, was committed with status `planned` before any fit.

## Method

**Architecture.**

- L is a log-linear model with three outputs: `log m` (level multiplier), `log s_lower`, and
  `log s_upper` (widening factors for q01 to q40 and q60 to q99). Each output is a linear function
  of 25 features plus an intercept, 78 parameters in all.
- The corrected quantiles are `q'_k = m * (q_6 + s_side(k) * (q_k - q_6))`, clipped to 0 and to the
  refit's capacity scale, then sorted. All weights and intercepts at zero give E0.
- The 25 features are: 9 past-level (log ratio and mean difference over 7, 14, and 28 days; the 28-day
  ratio within the row's lead band and hour bucket; the earlier 28-day ratio and its product with the
  current one), 6 past-spread (shares of observations above q95 and below q05 over 7 and 28 days, and
  two 28-day ratios of error size to forecast width), 3 interactions with lead, and 7 describing the
  target (q50, width, lead and its square, the sine of the solar elevation, and the month sine and
  cosine).
- Every window ends at experiment 795's E0B cutoff, 12 hours after 00:00 UTC on the day before the
  run, and a forecast row enters only if its own run is before the row's run. A row whose 28-day
  window holds fewer than 50 daylight half-hours, or is more than 7 days stale, is served as E0.
- Features are scaled by their training standard deviation, not centred.

**Training regime.**

- Rows are the daylight half-hours (sun at least 5 degrees up) of 00 UTC runs at leads 12 to 347.5
  hours, from 2025-01, with E0 forecasts from monthly refits (10 seeds averaged). Eight extra monthly
  E0 refits, 2024-12 to 2025-07, run experiment 795's fit code unchanged (0.28 GPU-process-hours),
  so the combiner has training rows from 2025-01.
- Each of the 15 folds is one origin month, refitted monthly. A fold trains on rows from runs before
  the fold whose valid time is at most the fold's first-run cutoff.
- The loss is the mean pinball loss over the 11 levels with a ridge penalty lambda times the squared
  weights. The optimiser is Adam (learning rate 0.05, 300 full-batch steps, weights initialised at
  zero) in torch 2.15.0 on the CPU. Lambda comes from (0.01, 0.1, 1, 10) by blocked validation on the
  last two whole months of the training window.
- The arms phase took about 8.7 CPU-process-hours (the plan estimated 10, warned at 12). The 80 extra
  fits and the reused-fit job used 0.28 GPU-process-hours. Cores 8 to 13, memory caps in the phases
  script.

**Measurement.**

- Rows, truth, blocks, and the month-block bootstrap are experiment 795's: 20,000 resamples of the
  four origin blocks of each month, one set of draws for all arms, seed 805, each draw's deviation
  inflated by the square root of 4/3. Deciding contrasts at 97.5%, others at 95%.
- The registered verdict mapping (first match) is the one in the plan commit: (a) `invalid` for any
  leakage; (b) `inconclusive` for a failed control; (c) `refuted` if CRPS of E0 minus L over Y is a
  loss; (d) `supported`, (e) `small gain`, (f) `partly supported`, (g) `not supported`. Bars: CRPS
  gain +0.15, bias gain 1.0 in D, non-inferiority margin -0.10, calendar cap +0.05 CRPS and +0.5 B,
  calibration inside90 85% to 95% and share above q99 at most 2.5%.
- Climatology (month by half-hour) has an MAE of 16.29 points over Y, against 13.69 for E0.

## Files

- `ml-experiments/00805-solar-learned-28-day-correction/e00805_common.py`: constants, paths, the
  25 feature names, and the smoke switch.
- `e00805_features.py`: window, run, and per-farm cumulative-sum features; the feature table build.
- `e00805_combiner.py`: the three-output log-linear model, loss, and Adam fit.
- `e00805_arms.py`: lambda choice, the monthly fold fits, and the corrected quantile tables for L,
  L-bias, L-nocal, and L-late.
- `e00805_score.py`: scores the blocks, the contrasts, the verdict mapping, and the reproduction
  control; writes `scores/facts_dev.json` and `scores/facts_confirm.json`.
- `e00805_checks.py`: look-ahead, brute-force, known-answer, all-zero, window-difference, observed
  counts, reused-fit, and protected-tree checks.
- `e00805_power_check.py`, `test_e00805_units.py`, `e00805_phases.sh`: the read-only power check, 7
  unit tests, and the phase driver with review-marker gates.
- `e00805_figures.py`: draws the two figures on this page from the stored facts and fold files.
- `facts_dev.json` (beside this page): aggregates of Y and D, the gate for scoring K.
- Experiment 795's stored E0 tables and `00795-.../` code, experiment 796's E0R tables, and
  experiments 788 and 792's scoring modules are read, never written.
- Private data, not committed, under `data/ml-experiments/00805-solar-learned-28-day-correction/`:
  `e0_extra/` (extra refit tables), `features/` (feature and run tables), `arms/<arm>/refit=*.parquet`
  (corrected quantile tables), `combiner/<arm>/fold=*.json` (weights, lambda, loss history),
  `scores/` (facts, power check, `loo.json`), `checks.json`, `time_log.csv`, and `review/`.
