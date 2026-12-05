---
id: "00759"
slug: primary-level-following-persistent-steps-part-1
title: >-
  Does Primary substation neural net v1 forecast demand better when its training also injects
  persistent level steps into its lagged power and its target, and does any gain come from learning
  to follow a new level or from robustness to steps?
theme: lagged-power-and-error-correction
also_relevant_to:
  - production-reference-and-best-guess
  - switching-labels-in-the-forecast
status: planned
kind: change
protocol: demand-v2
date: 2026-12-05
size: >-
  Anything else, not simple. (1) The experiment stores the stage-1, stage-2, and stage-3 state files
  of about
  295 fits of Primary substation neural net v1 (each under 0.3 MB), their native forecasts at 11
  quantile levels (about 12 MB per fit), per-epoch loss histories, two prediction-only banks of
  injected shifts, and score tables, about 4 GB in all (at most 4.5 GB), in the data folder only.
  (2) More than one
  design defensibly tests the hypothesis: how a step injected into a 14-day history matrix (the
  rule of experiment 756's arm M1) translates to a network whose only history is a day-ago and a
  week-ago power lag, whether steps are drawn per row or per forecast run, and whether they are
  redrawn every epoch; the plan fixes one translation and gives each choice its reason. (3) It
  patches experiment 574's training loop inside the step-5 chain of experiments 677, 704, and 754,
  whose callers cannot be named without searching. (4) The experiment touches no serving path and no
  degradation rule. (5) The experiment changes no contract. Reviews, set by the manager's brief:
  Opus reviews of
  the plan, of the code, of the fixed code before the long run, of the results, and of the prose; a
  review of the write-up against the printed report; a smoke run; and an audit if a trigger fires.
  Sonnet writes the code and the write-up.
hypothesis: >-
  Primary substation neural net v1 (experiment 677's step-5 network with the two CAMS columns set to
  zero, experiment 704's arm B, trained as experiment 754's arm C) forecasts demand at the 14
  scored Primaries with a lower CRPS when stages 2 and 3 of its training also inject persistent
  level steps (arm P1): with probability 0.3 per forecast run, a step of 3% to 30% of effective
  capacity with a random sign, starting at a random visible lag time and added to every visible lag
  value from that time and to every target of the run. The gain comes from learning to follow a
  level that has moved, not from robustness to steps alone: P1 also beats a placebo (arm P1P) that
  receives steps of the same size and frequency in its lags, with an independent step in its
  target, provided that the placebo does not widen the forecast bands by more than 0.5 points of
  capacity (the noise check below).
prediction: >-
  Written before any fit. On the development rows (8 monthly refits from 2024-11 to 2026-06, valid
  times before 2026-07-01, all leads, 10 seeds), the change in 11-level CRPS of the 10-seed served
  forecast is L1 (P1 minus P0, the six signed-MW Primaries) about -0.02 points of capacity (-0.06
  to +0.02), L2 (P1 minus P0, the eight MVA-only Primaries) about -0.02 (-0.07 to +0.03), and L3
  (P1 minus P1P, all 14 Primaries) about -0.005 (-0.03 to +0.02), so that most of any gain is
  robustness. On experiment 677's held-out bank of lag-only shifts (moves the forecast should not
  copy), the share of the shift that the median copies rises from about 0.07 (P0, experiment 731's
  0.071) to 0.10 to 0.20 for P1, and stays at 0.05 to 0.10 for P1P. On the persistent-step bank
  (moves the forecast should copy), the copied share rises from 0.3 to 0.5 for P0 to 0.5 to 0.8 for
  P1. The expected 98.33% half-widths are about 0.03 to 0.05 points at the six and 0.04 to 0.06 at
  the eight. The placebo P1P is expected to widen the mean q05-to-q95 band by 0.1 to 0.3 points
  of capacity relative to P1, inside the noise check's limit of 0.5. The likeliest verdict is
  `inconclusive`, then `small gain`.
decision_rule: >-
  Three counted contrasts, each the 11-level CRPS (2 times the mean pinball loss over q01, q05,
  q10, q25, q40, q50, q60, q75, q90, q95, and q99, in points of effective capacity) of one arm's
  10-seed served forecast (the per-level mean over seeds 0 to 9, sorted within the row) minus
  another's, on the development rows: L1, P1 minus P0, pooled over the six signed-MW Primaries
  (D5, D9, D10, D11, D14, D16); L2, P1 minus P0, pooled over the eight MVA-only Primaries (D2, D3,
  D4, D8, D12, D19, D21, D22); L3, P1 minus P1P, pooled over all 14. Each interval is the point plus
  or minus z = 2.3940 (two-sided 98.33%, a Bonferroni correction over 3) times the square root of
  the month-block data variance (a bootstrap of the paired per-row contrast over the 8 refit
  months, 20,000 resamples) plus the delete-one-seed jackknife variance of the paired contrast
  (seed k deleted from both arms). The smallest gain worth porting, g, is 0.03 points at the six
  (about 1% of P0's CRPS of 2.84 in experiment 754), because the change retrains Primary NN v1's
  weights with no new input and no pipeline step, but every retrain of the production network
  costs a release cycle. The noise check, pre-registered here: P1P adds label noise that P1 does
  not, so L3 is biased toward P1. The mean q05-to-q95 width of P1P's 10-seed served forecast minus
  P1's, pooled over the 14 Primaries and the 8 development refits, must be at most 0.5 points of
  capacity. If the difference is larger, L3 is labelled "confounded by target noise" and cannot
  satisfy any verdict row below that names L3. The sealed block (refits 2026-07 to 2026-10 at 5
  seeds, scored once after the development verdict is committed) agrees with a contrast when the
  sealed point estimate has the same sign; the sealed L1 and L2 are the same contrasts at the
  sealed rows. A contrast "resolves" when its upper bound is below 0. Verdict, the first row that
  applies. (1) `failed`, with no verdict: the P0
  reproduction gate fails beyond the fallback that the plan allows, or a look-ahead or leakage test
  fails. (2) `not supported` by futility: after the first 2 refits (2025-11 and 2026-02), the
  interim points of L1 and L2 are both above +0.05. (3) `refuted`: L1's lower bound is above 0. (4)
  `refuted at the eight`: L2's lower bound is above 0 (row 3 did not apply). (5) `supported`: L1
  resolves, L1's point is at or below -0.03, L2's lower bound is not above 0, L3's point is below 0
  and L3 is not confounded, the sealed L1 point is below 0, and no Primary's point estimate of P1
  minus P0 is above +0.15. (6) `small gain`: as row 5, but L1's point lies between -0.03 and 0.
  (7) `partly supported`, labelled "robustness, not level following": L1 resolves, L2's lower bound
  is not above 0, the sealed L1 point is below 0, and L3's point is at or above 0 and L3 is not
  confounded; if L3 is confounded the label is "gain of undetermined source, L3 confounded by
  target noise". (8) `partly supported`, labelled "gain at the eight only": L1 does not resolve,
  L2 resolves, L3's point is below 0 and L3 is not confounded, and the sealed L2 point is below
  0. (9) `partly supported`, labelled "harm at a Primary": L1 resolves, L3's point is below 0 and
  L3 is not confounded, the sealed L1 point is below 0, and a Primary's P1 minus P0 point is above
  +0.15. (10) `not supported`: neither L1 nor L2 resolves (both upper bounds are at or above 0),
  and the intervals of L1 and L2 both lie within -0.05 to +0.05. (11) `inconclusive`: every other
  case, including a development gain whose sealed sign disagrees. Every case reaches exactly one
  row, because the rows are tried in order and row 11 takes the remainder. The sealed block can
  veto a port but cannot create one.
benchmark: >-
  P0, Primary substation neural net v1 trained by experiment 754's arm C recipe (constant
  pre-training rate 5e-4, best epoch of at most 60, experiment 731's lag-only injected shifts in
  stage 3). At the refits 2025-11, 2026-02, 2026-04, and 2026-06, P0 is experiment 754's stored arm
  C forecasts of seeds 0 to 9, if the reproduction gate passes. At 2024-11, 2024-12, 2025-01, and
  2025-03, P0 is fitted here in full with the same code. Climatology and the manual heuristic of
  experiment 704's scorer, repeated once per seed, are reference rows.
row_set_id: >-
  primary_nn_v1_dev_refits_2024_11_to_2026_06_daily_12utc: the 12:00 UTC contract rows (experiment
  667's export) of the monthly refits 2024-11, 2024-12, 2025-01, 2025-03, 2025-11, 2026-02, 2026-04,
  and 2026-06, each scoring the daily origins of its own month over 14 days, valid times before
  2026-07-01, cleaned readings, D15 and D18 rows before 2025-03-01 removed, at the 14 scored
  Primaries plus the
  2 report-only Primaries (D15 and D18).
  The sealed rows are the same construction for the refits 2026-07 to 2026-10, with readings to
  2026-11-06 14:00 UTC.
metric: >-
  11-level CRPS in points of effective capacity (a point is 1% of a Primary's effective capacity),
  per group and per Primary, at leads of 0.5 hours to 14 days and, as a secondary reading, 1 to 10
  days. Also the normalised MAE of the median, the mean error of the median, q01, q05, q95, and q99
  coverage and pinball loss, 90% band coverage, cold-winter-night CRPS, the avoidable-curtailment
  cost at the six, the four load-shift scenarios, the share of an injected shift that the median
  copies on two banks, the share of rows on which a persistent step and a temporary shift give the
  same lag pattern, the mean q05-to-q95 width of each arm, and the training-minus-validation loss
  gap of each stage.
advice: []
---

**Planned, no number read yet.** The page holds the plan only, and the write-up replaces it.

**The experiment tests whether training on persistent level steps improves the production demand
neural network for Primary substations.** The network is trained on examples in which demand moves
to a new level and stays there, and the question is whether it then forecasts better. Primary
substation neural net v1 (Primary NN v1 below) already trains on short moves of its lagged power
that the
target does not share, which teach it not to copy a move that ends. The experiment adds the
opposite kind of example: a step that moves the lagged power and the demand to be forecast
together. A second, placebo version moves the lagged power and the demand by unrelated amounts. A
third, reported version moves only the lagged power. If the network trained on linked steps beats
the placebo, the network has learned to follow a new level; if both beat the unchanged network
equally, the gain is robustness to steps. The idea comes
from [experiment 756](../00756-gsp-msa-level-following-arms-part-1/result.md), where the same
training rule (arm M1) improved the axial-attention network at one grid supply point by 0.20
points of capacity. Fourteen Primaries average out more month-to-month noise than two grid supply
points can, and [experiment 754](../00754-primary-demand-seed-spread-training-settings/result.md)
measured paired training-recipe contrasts at the Primaries to about ±0.02 to ±0.03 points.

## Arms

**Every arm shares Primary NN v1's stage-1 network for each refit and seed, so every contrast is
paired.** Primary NN v1 trains in three stages: stage 1 pre-trains every layer on ERA5 and CAMS
rows, stage 2 trains on ECMWF ENS rows from the 730 days before the refit with no recency weight,
and stage 3 fine-tunes on the same rows with a 90-day recency half-life and experiment 731's
lag-only injected shifts. The network's history is two lagged power values per row: the newest
reading at
the same time of day at least 24 hours before the origin (the day lag), and the newest reading at
the same time of week at least 24 hours before the origin (the week lag).

- **P0 (default):** Primary NN v1 as experiment 754's arm C trained it.
- **P1 (default plus persistent steps):** P0 plus persistent steps in stages 2 and 3, drawn afresh
  each epoch for each forecast run (one Primary and one origin). With probability 0.3 a run gets a
  step. The step's onset is uniform over the distinct times of the run's visible lags (the lags
  that are present and not hidden by experiment 558's block dropout), so a step always touches at
  least one lag the network sees. The depth is uniform in 3% to 30% of effective capacity, with a
  random sign. The step is added to every visible lag value at or after the onset and to every
  target of the run. The existing lag-only shifts stay. Validation rows get no step. The rule is
  experiment 756's M1 rule translated to a network whose history is two lags.
- **P1P (placebo):** as P1, with the same runs, onsets, and lag steps (the same random stream), but
  each target gets an independent draw of depth and sign. The augmentation has the same size and
  frequency, so P1P tests robustness to steps with no information linking the lag step to the
  target.
- **P1L (lag step only, reported):** as P1, with the same runs, onsets, depths, and lag steps (the
  same random stream), but no step in any target. P1L runs at the 4 reused refits only, seeds 0 to
  9. The augmentation changes the lagged power alone, so P1L separates the effect of a lag that
  moves from the effect of a target that moves. P1L is reported and decides nothing.
- **P0-rc (recalibrated P0, reported):** P0 with a per-Primary, per-seed map fitted on P0's
  forecasts and cleaned readings of earlier refits only (valid times before the refit's cut-off):
  an additive shift of all 11 quantiles equal to the median of (reading minus median forecast),
  then a spread factor that scales each quantile's distance from the shifted median so that 0.90 of
  those earlier rows fall inside the q05 to q95 band (bisection on the factor over 0.25 to 4). The
  first refit (2024-11) has no calibrator and keeps P0's forecast; every P0-rc reading is also
  given without that refit.
- **P2 (conditional):** P0 plus experiment 756's M2 input (the mean night reading of the 2 newest
  visible days minus that of the 14 newest, with a flag where too few nights are visible) fed to the
  stage-2 and stage-3 mixer, with zero-initialised input weights so that P2 starts as P0. P2 runs
  only if a reach check passes: the Pearson correlation, over every development forecast run, of
  that input with P0's mean median error over the run's 14 days exceeds 0.10 in magnitude at the
  pooled six or the pooled eight. Experiment 756's same check gave 0.008 at series 28. If P2 runs,
  its code gets its own Opus review first.

## Folds, seeds, and the sealed block

**Eight development refits at 10 seeds, then a sealed block of 4 refits at 5 seeds scored once.**
A refit is named by its cut-off month and scores that month's daily origins over a 14-day horizon.

- **Reused refits:** 2025-11, 2026-02, 2026-04, and 2026-06. Experiment 754 stored arm C's stage-1
  states for seeds 0 to 19 there, and its stage-2 states, stage-3 states, and forecasts. P1 and P1P
  start from those stage-1 states for seeds 0 to 9.
- **New refits:** 2024-11, 2024-12, 2025-01, and 2025-03, where P0 is fitted in full (all three
  stages) with seeds 0 to 9, and P1 and P1P start from those new stage-1 states. These refits add a
  second winter, as [experiment
  752](../00752-temperature-history-features-for-primary-demand-in-cold-snaps/result.md)'s
  replicate advised.
- **Sealed block:** refits 2026-07, 2026-08, 2026-09, and 2026-10 at seeds 0 to 4 for P0, P1, and
  P1P. At 2026-08, P0 is experiment 754's stored arm C (its held-out refit); at the other three, P0
  is fitted in full. D14's lower-tail break in 2026-08 is read there as a named case.
- **Sealed-block mechanics:** the development verdict (`scores/verdict_dev.json` and the printed
  report) is copied into the experiment's code folder and committed first. The commit's hash goes in
  the marker file `review_markers/sealed_commit.txt`. The sealed fits, the sealed forecasts, and the
  sealed scorer refuse to start unless the marker holds a commit that is an ancestor of `HEAD` and
  whose committed verdict file has the same SHA-256 as the data folder's. The sealed scorer runs
  once and refuses if its output exists. The sealed scorer's numbers are reported, not tuned on.
- **Order:** P1 and P1P at 2025-11 (timing gate), then 2026-02. If the reproduction gate fell back
  (see the departures below), P0's stages 2 and 3 are refitted at 2025-11 and 2026-02 in that same
  phase, so that the futility check on those two refits has a P0 to compare with. The futility
  check follows. Then P0 in full at the four new refits, P1 and P1P at the remaining six refits,
  P1L at the four reused refits, the banks, the development scorer, the reach check, and the
  sealed block.

## Counted and reported contrasts

**The three counted contrasts (L1, L2, and L3) and the verdict rows are in the front matter.** All
three use the 10-seed served forecast. The month-block bootstrap resamples the 8 refit months, as
the plan's specification asks; the 7-day-block bootstrap within refit months that experiment 754
used is reported beside each counted interval and decides nothing.

**A second month-block interval, with the variance inflated by n/(n-1), is reported beside each
counted interval and decides nothing.** A bootstrap over n = 8 months understates the variance of
the pooled mean by a factor of (n-1)/n, so the reported interval multiplies the month-block
variance by 8/7 before adding the seed variance.

**The placebo's noise check is pre-registered at 0.5 points of capacity.** Unrelated target steps
in P1P add label noise that P1 does not receive, and the noise can widen P1P's bands, which would
bias L3 toward P1. The limit of 0.5 points on the difference of mean q05-to-q95 widths (P1P minus
P1) is a judgement fixed before any fit, not a figure derived from data. The limit is about ten
times the expected L3 half-width, so that a width excess large enough to move the 11-level CRPS
by a visible amount is flagged. The check is part of the decision rule: a failed check labels L3
"confounded by target noise" and removes L3 from every verdict row that names it.

**The lag-pattern overlap is a pre-registered readout that the copied shares and L3 are read
against.** In Primary NN v1's day-lag and week-lag inputs, a persistent step and a temporary shift
can give the same pattern: when a shift or a step starts before both lag times and has not ended,
both lags move by the same amount whichever it is. The readout is, over one epoch of stage-3
training rows on a real refit (2025-11), the share of each lag pattern (day lag only, week lag
only, both) under persistent steps and under experiment 731's temporary shifts, and the overlap:
the share of persistent-step rows whose pattern a temporary shift also produces on at least 1% of
its rows. The gallery phase computes the overlap on real refit rows, and the smoke run checks that
it is finite and printed. When the overlap is above 0.5, the write-up says that the two kinds of
example look alike to the network on most rows, so that a small difference between P1 and P1P and
a small rise of the copied share on the persistent-step bank are expected whatever the network
could learn.

**Reported, not counted:**

- P1 minus P0-rc, P0-rc minus P0, and P1P minus P0, per group, with the same interval method.
- P1L minus P0 and P1 minus P1L, per group, at the 4 reused refits only (the paired P0 and P1
  rows of the same refits), with the same interval method; the month-block interval rests on 4
  months and is wide.
- The mean q05-to-q95 width of P0, P1, P1P, and P1L, per group, and P1P minus P1 pooled over all
  14 Primaries (the noise check).
- P2 minus P0, if P2 ran.
- Per-Primary P1 minus P0 at each of the 14 Primaries, with Holm-adjusted 95% intervals, to show
  whether a pooled gain rests on one or two Primaries. The protocol's per-Primary harm mark of 0.05
  points is shown beside the plan's 0.15.
- The copied share on two banks, prediction-only, at the reused refits, seeds 0 to 2, for P0, P1,
  and P1P: experiment 677's held-out bank of lag-only shifts (the forecast should copy none) and a
  persistent-step bank (onset at 13:30 UTC on day 7 of the refit month, no end, depths 5%, 15%, and
  30% of capacity with both signs; the forecast should copy all). The copied share is the
  least-squares slope of the median's change on the shift, over rows whose day lag lies inside the
  shift, read separately for rows with only the day lag shifted and rows with both lags shifted.
- The training-minus-validation loss gap at the kept epoch, per arm and stage.
- The 0.5 to 240 hour (days 1 to 10) CRPS of every counted contrast, the protocol's headline range.
- The four load-shift scenarios (all rows; outside events and 7 days after; inside events; the 7
  days after an event) on experiment 704's event set (experiment 653's logged events plus the two
  verified transfers), extended back to 2024-11, with at least 6 event plots across both groups.
- The 66 logged transfers of experiment 738 as a slice. All 66 start between 2019-11 and 2023-11,
  before the first ENS origin on disk (2024-04-01), so no scored row lies inside one and the slice
  is reported as empty.
- Tails (q01, q05, q95, q99 coverage and pinball loss), cold winter nights, the
  avoidable-curtailment
  cost at the six, the median minus the mean per Primary, and absolute scores against climatology
  and the manual heuristic.

## Departures from the plan's specification, disclosed before the first fit

- **The report-only Primaries D15 and D18 are absent from the forecasts at 2024-11 to 2025-03.**
  The report-only Primaries D15 and D18 are absent from the forecasts at 2024-11 to 2025-03
  because they have no training rows then. The scorer drops their rows at those four refits and
  asserts that each of the 14 scored Primaries keeps 672 half-hours in every run. The one exception
  is D14 at 2025-03, whose forecast files lack the half-hour at 2025-03-05 12:30 UTC, so its five
  runs from origins 2025-03-01 to 2025-03-05 hold 671 half-hours.
- **CRPS is read at 11 quantile levels, not NGED's 13.** Primary NN v1 exports q01, q05, q10, q25,
  q40, q50, q60, q75, q90, q95, and q99, and experiment 754's stored forecasts hold only those.
- **P0-rc is defined inside this experiment.** The plan says P0-rc uses E12's map. E12 is
  experiment 761, whose code is on an unmerged branch and which has produced no result. Experiment
  759 copies the form of experiment 761's planned map (an additive shift and a spread factor
  on the 90% band) and fits the map on its own earlier refits, per Primary and per seed.
- **The sealed block has 4 refits, not 5.** The ENS summaries for the Primaries end with the
  origin of 2026-10-31, and the readings end at 2026-11-06 14:00 UTC, so refit 2026-11 has neither
  inputs nor readings. Refit 2026-10 is scored to 2026-11-06 only.
- **The sealed block costs about 1.4 GPU-process-hours, not 0.5.** Stage-1 states exist only at
  2026-08, so P0 is fitted in full at 2026-07, 2026-09, and 2026-10. The planned total is 7.7 (8.9
  with P2), against the plan's 6.0; the stop line stays at 9.0.
- **The early refits train on less ENS history.** ENS summaries start with the origin of
  2024-04-01, so stage 2 and stage 3 at 2024-11 see 7 months of ENS rows, and at 2025-03 11 months,
  against 19 months at 2025-11. D15 has no ENS rows before 2025-01-23 and D18 none before
  2024-11-27; both are report-only and unscored before 2025-03-01.
- **The short-history cut of D15 and D18 applies to the scored truth and the reference forecasts
  only, not to training.** P0 must reproduce experiment 754's arm C, which trains on the production
  recipe without the cut.
- **The reproduction gate runs at one refit with 3 seeds, not at all 4 reused refits, and has a
  fallback.** The plan stops with no verdict if P0 refitted at the reused refits does not reproduce
  arm C to 1e-3 of capacity. The gate refits P0's stages 2 and 3 at 2026-04, seeds 0 to 2, from
  experiment 754's stage-1 states, to save about 0.25 GPU-process-hours. If the largest quantile
  difference is
  above 1e-3 but at most 5e-3, and every seed's CRPS differs by at most 1e-4 points, the difference
  is read as GPU nondeterminism (experiment 754's own gate saw 1.06e-3): P0's stages 2 and 3 are
  then refitted with this experiment's code at all four reused refits (about 0.6 GPU-process-hours)
  and used instead of the stored files. The refits at 2025-11 and 2026-02 run inside the first fit
  phase, before the futility check, so that the check has a P0 fitted with the same code as P1. A
  larger difference stops the experiment.
- **The steps are drawn per forecast run and redrawn each epoch,** because Primary NN v1 trains on
  single rows (one origin, one target half-hour), and a step must move all rows of a run together
  to be persistent.
- **`kind: change` names Primary NN v1 as the default, not Primary demand research default 3.** The
  experiment does not ask to adopt into the research default; a supported arm is a candidate for a
  weights-only retrain of Primary NN v1. Scoring follows `demand-v2` where the plan is silent.
- **The 66 logged transfers give no scored rows** (above).
- **The copied share is read on experiment 677's bank of lag-only shifts, not experiment 726's.**
  Experiment 726's bank is for the axial-attention network on grid supply points, and Primary NN v1
  has a different input layout.
- **The futility check reads refits 2025-11 and 2026-02.** The two refits are this plan's choice,
  not ones that the specification names, and are the first two refits that P1 and P1P fit.
- **Disk is about 4 GB (at most 4.5 GB), not the 3 GB of the specification.** Forecasts of about 295
  fits at 12 MB each take 3.5 GB, and states, histories, banks, and scores add under 1 GB.
- **The `supported` and `small gain` rows also need the sealed L1 sign,** which makes them stricter
  than the specification, which asks only for the development interval.
- **Two extra verdict rows, "gain at the eight only" and "refuted at the eight",** cover a gain or
  harm that the six signed-MW Primaries do not show and the eight MVA-only Primaries do. The
  specification has neither row.
- **Arm P1L is added.** P1L steps the lagged power only, at the 4 reused refits, and is reported
  and not counted.
- **The noise check on the placebo is added.** A failed check labels L3 "confounded by target
  noise" and removes L3 from the verdict rows that name it.

## ECMWF ensemble interpolation

**Primary NN v1 reads ECMWF ENS weather that production's half-hourly interpolation has already
smoothed, and experiment 759 changes none of its inputs.** The network's ensemble inputs come from
`ml_core.features._nwp._upsample_nwp_to_half_hourly`, applied per ensemble member, so nothing is held
flat over a 3-hour or 6-hour window. [Experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)
records that Primary NN v1 reads interpolated inputs, and experiment 754 found no window-edge step
above 0.024 points of capacity in any arm. The standing rule on smooth ENS inputs is therefore met,
and no smooth control rerun is needed.

## Compute, memory, and disk

**The planned total is about 7.7 GPU-process-hours, 8.9 if P2 runs, and 8.3 or 9.5 if the gate falls
back, with a stop line at 9.0.**
Per-seed costs come from experiment 754's time log: a full three-stage fit takes about 0.045
GPU-process-hours (pre-training about 100 to 125 seconds per seed, stage 2 about 25 to 35, stage 3
fit and forecast about 25), and stages 2 and 3 alone about 0.015, which this plan raises to 0.018
for
the per-epoch step draws. The timing gate also measures the per-epoch cost of drawing the steps.

| Phase | Fits or passes | GPU-process-hours |
|---|---|---|
| Smoke run | 1-epoch fits of every arm | 0.15 |
| Reproduction gate | P0 stages 2 and 3, 2026-04, 3 seeds | 0.05 |
| P1 and P1P, reused refits | 80 stage-2-and-3 fits | 1.45 |
| P0 in full, new refits | 40 full fits | 1.80 |
| P1 and P1P, new refits | 80 stage-2-and-3 fits | 1.45 |
| P1L, reused refits (reported) | 40 stage-2-and-3 fits | 0.70 |
| Banks | 216 prediction passes (3 arms, 4 refits, 3 seeds, 6 passes) | 0.70 |
| Sealed block | 15 full P0 fits, 40 stage-2-and-3 fits | 1.40 |
| P0 gate fallback, conditional | 37 stage-2-and-3 fits (10 seeds at 4 refits, less the gate's 3) | 0.67 |
| P2, conditional | 80 stage-2-and-3 fits | 1.20 |

- **Timing gate:** after P1 and P1P at 2025-11, the time log projects the total, including P1L and
  the per-epoch cost of drawing steps; above 9.0 the experiment drops P1L first, then P2, and stops
  and asks the manager if the projection is still above 9.0. The stop line stays at 9.0, and P1L and
  P2 go first because P1L decides nothing and P2 is conditional.
- **Slot:** cores 16 to 23, one GPU process at a time (about 7 GB of resident memory per process in
  experiment 754), `systemd-run` with `MemoryMax=16G`, `MemorySwapMax=0`, `OOMPolicy=continue`, 1
  BLAS thread, `taskset`.
- **Scorer peak memory:** the scorer streams one refit at a time. A refit holds about 320,000
  contract rows; one seed's 11 quantiles in float64 take about 28 MB, so 4 arms (P0, P1, P1P,
  P0-rc) at 10 seeds take about 1.1 GB, and the served forecasts, the delete-one-seed forecasts, and
  the truth add under 1 GB. Expected peak: about 3 GB, run under an 8 GB cap, with the measured peak
  recorded in the time log.
- **Disk:** about 4 GB in the data folder. Only the plain native forecast of each fit is written
  (about 12 MB); the copies with lags removed or aged, which experiment 754 wrote, are switched off.
  About 295 fits give 3.5 GB of forecasts; states, histories, banks, and scores add under 1 GB.
  The data disk has about 116 GB free.

## Standing practices

- **Followed:** monthly refits; cleaned readings everywhere, with the dropped `substation_zero`
  half-hours counted per refit; every fitted state saved; stored forecasts reused (experiment 754's
  arm C); tails, cold winter nights, and the curtailment cost reported; a day-ahead and a 14-day
  example forecast per arm in winter and summer; at least 6 load-shift event plots and the
  unlogged-event caveat; training and validation loss plots with the kept epoch marked, from the
  stored histories; a draft pull request; the fits-starting line to the manager; a per-phase time
  log; review markers before every phase; the hash of every edited reviewed script; a test at a
  mid-day onset with an oracle for the copied share; a synthetic world gallery of injected steps
  (targets on real days, P1 beside P1P) run on real refit rows right after the smoke
  run, embedded in this page before the first fit and again in the write-up, with a smoke check that
  the injected share and depths are nonzero where they should be; and an
  anonymisation check (Primaries only, no generator series).
- **Look-ahead:** the ENS run of each row is the one issued at the origin minus 9 hours (asserted
  per origin by experiment 574's `build_month` and `build_test`); every lag is at least 24 hours
  before its origin (asserted by experiment 572's `check_lag_ages`); a test asserts that an injected
  step's onset is a visible lag time, so at or before the origin minus 24 hours; and in the
  training phase the cleaned readings from each refit's cut-off on are hidden (experiment 677's
  fold module).
- **Departed from:** the short-history cut in training and the other departures listed above.

## Review gates and smoke run

- **Order:** Opus plan review; Sonnet writes the code; Opus code review; a second Opus review of
  the fixed code; the smoke run; the gallery run on real refit rows; the long run; an Opus results
  review that re-derives L1 to L3; the
  write-up; a review of the write-up against the printed report; the audit if a trigger fires; the
  Opus prose review.
- **Markers:** `review_markers/<phase>.ok` gates each phase of `run_e00759.sh`, and
  `review_markers/sealed_commit.txt` gates the sealed block. The gate and fit phases also require
  `review_markers/gallery.ok`, which the session writes after the gallery plots are embedded in this
  page and checked.
- **Smoke run:** 1 epoch per stage into `.claude/scratch/759-smoke`: P0 in full at 2024-11 (seed 0),
  P1 and P1P at 2025-11 (seed 0) from experiment 754's stage-1 states, both banks for one pass, the
  scorer with every score suppressed, the gate script, the sealed scorer's refusal without a marker,
  the lag-pattern overlap, and a deliberate failure that must leave a failure record and exit code
  9.

## Synthetic world gallery

**The gallery draws persistent steps on real rows of the 2025-11 refit, before any fit.** The
gallery script ran on CPU against experiment 754's stored arm C rows. It drew steps for 60 forecast
runs of the eight MVA-only Primaries (substations only, so no metered generator is shown). Of those
runs, 18 (0.300) received a step, and the mean absolute depth was 0.127 of capacity. Each plot shows
one injected run: the observed demand, the target after P1's step, and the target after P1P's
independent step, in shares of capacity, against hours after the origin.

![One injected run: observed demand, P1 target, and P1P target](gallery_run1.svg)

![A second injected run](gallery_run66.svg)

**Persistent steps and temporary shifts shift the same lags on most rows, so the lag inputs alone
cannot tell them apart.** In the smoke run's first stage-3 epoch of P1 at 2025-11, persistent steps
shifted the day lag only on 0.46 of the shifted rows, the week lag only on 0.05, and both on 0.49.
Experiment 731's temporary shifts gave 0.16, 0.29, and 0.55. The pre-registered overlap (the share
of temporary patterns that persistent steps also produce on at least 1% of rows) is 1.000, which is
automatic when both produce all three patterns. A frequency-weighted overlap, the sum of the smaller
share of each pattern, is about 0.70. Only the moved target distinguishes the two kinds of shift, so
a small or null L3 (P1 minus P1P) does not refute level-following. The first fit phase records the
figures on the full stage-3 epoch, and the write-up reports the weighted overlap beside the
pre-registered one.

## Files

**The files are listed when the results are written.** The section is empty until then.
