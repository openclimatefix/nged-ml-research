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
status: finished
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
verdict: inconclusive
best_arm: >-
  No arm is shown better than Primary NN v1 as trained today (P0). P1 (trained with persistent
  steps) differs from P0 by -0.061 [-0.343, +0.222] points of capacity at the six signed-MW
  Primaries (L1) and by -0.193 [-0.548, +0.162] at the eight MVA-only Primaries (L2); neither
  interval excludes zero (98.33%, 11-level continuous ranked probability score, CRPS, 8 development
  refits, 10 seeds).
headline: >-
  The verdict is `inconclusive` (verdict row 11). L1 (P1 minus P0, six signed-MW Primaries) is
  -0.061 [-0.343, +0.222], L2 (eight MVA-only Primaries) is -0.193 [-0.548, +0.162], and L3 (P1
  minus P1P, all 14 Primaries) is -0.092 [-0.195, +0.010], in points of capacity, 98.33% intervals,
  where a negative number favours the first arm. L3 is confounded by target noise: P1P's mean
  q05-to-q95 band is 5.94 points wider than P1's, against a limit of 0.5. The intervals are about
  10 times wider than experiment 754's, because the gain at the six comes from the refits 2024-11
  and 2024-12, where P0 has trained on only 7 to 8 months of ECMWF (European Centre for
  Medium-Range Weather Forecasts) ensemble forecasts and its median is biased. At the four refits
  that reuse experiment 754's forecasts, P1's point estimates are worse than P0's (L1 +0.059, L2
  +0.062, each with half-width about 0.10), and each interval includes zero. P1 copies 0.62 of a
  persistent step but also 0.47 of a temporary lag-only move (ideal 1 and 0), so the lag inputs do
  not separate the two.
lessons: >-
  Training on persistent steps does not show a gain at the four refits that resemble production,
  and the gain at the six signed-MW Primaries rests on two early refits where the unchanged
  network fails for lack of ECMWF ensemble history. The CRPS gain at the six comes from wider
  bands (90% coverage 80% to 88%), not a better centre: the median absolute error favours P0
  (+0.069 for P1 minus P0). The network cannot tell a persistent step from a temporary lag-only
  move with a day lag and a week lag alone, because both kinds of shift produce the same lag
  patterns (frequency-weighted overlap about 0.70), so P1 learns to copy lag moves in general
  (0.47 of temporary moves against 0.065 for P0). The placebo P1P widens the bands so much that
  L3 cannot be read. In CRPS (points of capacity), P1 is better inside logged load-shift events
  (4.23 against 4.49 at the six) and worse in the 7 days after an event ends (3.84 against 3.65).
  D14 is worse under P1 at all 8 refits (+0.11) and D5 at 7 of 8 (+0.13).
take_home_message: >-
  Training the Primary demand neural network on examples in which demand moves to a new level and
  stays there did not make its forecasts measurably better or worse: the change in error is
  smaller than the noise between months. The apparent gain comes from two early retraining months
  in which the unchanged network had seen only 7 to 8 months of weather forecasts, and at the four
  later months that resemble production the point estimates are slightly worse, within the noise.
  The network also copies temporary moves of its recent power almost as readily as lasting ones,
  so the next try should give it inputs that tell the two apart.
advice:
  - >-
    Do not retrain Primary substation neural net v1 with persistent level steps in its lagged power
    and target on this evidence: at the four refits that resemble production, P1's point estimates
    are worse than P0's (+0.059 at the six signed-MW Primaries and +0.062 at the eight MVA-only
    Primaries), each interval includes zero, and the gain rests on 2024-11 and 2024-12 (Checks).
  - >-
    Do not read a gain from refits with under 12 months of ECMWF ensemble history as evidence for
    production, where history is 19 months or more: at 2024-11 and 2024-12 the unchanged network
    has a median bias of 9 to 14 points of capacity at five Primaries (Checks, early refits).
  - >-
    Give the network an input that separates a persistent step from a temporary lag-only move
    before training on both: with a day lag and a week lag only, P1 copies 0.62 of persistent
    steps and 0.47 of temporary moves, and the lag-pattern overlap is about 0.70 (Figure 3).
  - >-
    Check the band width of a placebo before reading a contrast against it: the placebo P1P widened
    the mean q05-to-q95 band by 5.94 points over P1 against a limit of 0.5, so L3 could not be read
    (Checks, noise check).
  - >-
    Read the median absolute error beside every quantile-score contrast for a training change that
    widens bands: P1 lowers CRPS at the six signed-MW Primaries by 0.061 while its median error is
    0.069 higher (Checks, trigger 3).
  - >-
    Compare an arm fitted at 4 refits with the other arms only at those same 4 refits: the
    development report's pooled readings put P1L over 4 refits beside P0 over 8, so compare them
    at the reused refits (six signed-MW Primaries: 2.887 against 2.845) (Checks, absolute scores).
production_status: not-for-production
adopted_in: none
---

**We asked whether the demand neural network that production serves for Primary substations
forecasts better when its training also includes artificial level shifts that stay in place.**
Primary substation neural net v1 (Primary NN v1 below) reads two recent power readings for each
forecast, the reading at the same time of day and the reading at the same time of week, each at
least 24 hours old. In training we added a step of random size and sign to those readings from a
random time onward. We compared three versions: P0, Primary NN v1 as production trains it; P1,
trained with steps that also move the target (the demand to be forecast), so that the step is a
level the network should follow; and P1P, a placebo trained with steps in the readings and an
independent step in the target. A refit is one monthly retraining of the network, and we scored 8
refits on 14 Primaries. The first two refits (2024-11 and 2024-12) are months where the unchanged
network had seen only 7 to 8 months of weather forecasts. Of the other six refits, four reuse
[experiment 754's](../00754-primary-demand-seed-spread-training-settings/result.md) stored forecasts
and resemble production. **The result is inconclusive: the gain comes from the first two refits, and
at the four refits that resemble production P1's point estimates are slightly worse than P0's,
within the noise.** The idea comes from [experiment 756](../00756-gsp-msa-level-following-arms-part-1/result.md),
which tried the same training rule on an axial-attention network at one grid supply point.

**Verdict: `inconclusive` (row 11 of the pre-registered decision rule).** A counted contrast is one
of the three comparisons named in the plan before any fit. A contrast resolves when its whole
98.33% interval lies below zero, and none does. The numbers are changes in the 11-level continuous
ranked probability score (CRPS), in points of capacity, a point being 1% of a Primary's effective
capacity, over 8 refits and 10 seeds; a negative change favours the first-named arm. The six
signed-MW Primaries report signed power in megawatts, and the eight MVA-only Primaries report
unsigned apparent power in megavolt-amperes.

| Contrast | Primaries | Change in CRPS | Reading |
|---|---|---|---|
| L1, P1 minus P0 | six signed-MW | -0.061 [-0.343, +0.222] | does not resolve |
| L2, P1 minus P0 | eight MVA-only | -0.193 [-0.548, +0.162] | does not resolve |
| L3, P1 minus P1P | all 14 | -0.092 [-0.195, +0.010] | confounded by target noise |

**The intervals are about 10 times wider than experiment 754's, because the gain comes from the
first two refits.** At those refits P0's median is biased by 9 to 14 points of capacity at five
Primaries. At the four reused refits, P1's point estimates are worse than P0's (L1 +0.059 ± 0.098,
L2 +0.062 ± 0.105), and each interval includes zero. The first two refits alone give L1 -0.168 ±
0.495. Figure 2 gives each refit.

![Figure 1: change in CRPS of the three counted contrasts.](contrasts.svg)

**Figure 1 shows every interval reaching across zero, so no contrast resolves.**

![Figure 2: P1 minus P0 at each of the 8 refits.](per_refit.svg)

**Figure 2 shows P1's gain at the six signed-MW Primaries at 2024-11 (-0.38) and 2024-12 (-0.73),
and positive changes at five of the other six refits.** At the eight MVA-only Primaries the gain is
mostly at 2024-11 (-1.21), and the other refits range from -0.21 to +0.17.

![Figure 3: share of an injected shift that each arm's median copies.](banks.svg)

**Figure 3 shows that P1 copies 0.62 of a persistent step but also 0.47 of a temporary lag-only
move, where the ideal is 1 and 0.** P0 copies about 0.04 to 0.11 of persistent steps and 0.065 of
temporary moves, and P1P copies about 0.02 to 0.05 of both. The lag inputs cannot separate the two
kinds of shift: both move the day lag, the week lag, or both, and the share of rows on which a
persistent step and a temporary shift give the same pattern (the overlap) is 1.0, or about 0.70
when weighted by how often each pattern occurs.

![Figure 4: day-ahead forecast of P0, P1, and P1P at one signed-MW Primary, winter origin.](forecast_day_ahead_winter_D10.svg)

![Figure 5: 14-day forecast at the same Primary and origin.](forecast_14day_winter_D10.svg)

**Figures 4 and 5 show the three arms' forecasts against the reading, with bands that widen with
lead.** The Primary is the median-CRPS Primary of the six under P0, so the choice cannot favour an
arm. The summer pair and the eight MVA-only Primaries' pairs stay in the data folder.

![Figure 6: P0 and P1 around the largest level change at each signed-MW Primary.](level_change.svg)

**Figure 6 shows how P0 and P1 respond to the largest real level change at each signed-MW Primary
in the development refits.** The per-Primary changes, the lag-pattern chart, and the loss curves
stay in the data folder. At D14, P1 minus P0 is +0.115 (worse at all 8 refits), and at D5 +0.126
(worse at 7 of 8). The training-minus-validation loss gaps of P1 (+0.10 and +0.13 at stages 2 and 3)
and P1P (+0.32 and +0.30) come from steps in the training rows only, since validation rows get no
step.

## Checks

- **Median minus mean of each forecast distribution, pooled over the six and over the eight (points
  of capacity):** P0 -0.147 and -0.190, P1 -0.049 and -0.133, P1P -0.121 and -0.172. The report
  prints no per-Primary figure, so the check is pooled.
- **Error of the median beside the CRPS contrasts:** at the six signed-MW Primaries, P1 minus P0 is
  -0.061 in CRPS but +0.069 in the normalised mean absolute error (MAE) of the median (+0.106 for
  the mean forecast), so the two point in different directions. P1's median bias is +0.73 against
  P0's +0.25, and its 90% band covers 87.9% of readings against 80.1%. The CRPS gain comes from
  wider bands, not from a better centre. At the eight and for L3 the two measures agree in sign.
- **Trigger 3 (CRPS and median error disagree) fired** at L1. Triaged by reporting both and not
  calling the gain a better forecast.
- **Trigger 4 (leaving out one Primary flips a sign) fired:** leaving out D11 turns L1 from -0.061 to
  +0.034. L2 and L3 keep their sign under every leave-one-out. Triaged by the verdict
  `inconclusive`.
- **Trigger 6 (an interval more than twice as wide as a sister experiment's) fired:** L1's half-width
  of 0.28 is more than 10 times experiment 754's. Triaged by the two early refits above.
- **Trigger 1 (a control fails) fired through the noise check:** P1P's mean q05-to-q95 band is 5.94
  points wider than P1's (month-block 98.33% interval +4.99 to +6.88) against a limit of 0.5, so L3
  is labelled "confounded by target noise" and has no verdict role. L3's 7-day-block and
  days-1-to-10 intervals exclude zero, and the page does not read them as support for level
  following.
- **Trigger 2 (a result contradicts its prediction) fired, and two predictions were wrong.** The
  band widening was predicted at 0.1 to 0.3 and is 5.94, and P1's copied share of temporary moves
  was predicted at 0.10 to 0.20 and is 0.47. P0's copied share of persistent steps was predicted at
  0.3 to 0.5 and is about 0.04 to 0.11. The likely reason for the last is that P0 never trained on
  persistent steps, but we have not tested that explanation.
- **Trigger 5 did not fire.** P1L (steps in the readings only, reported) is worse than P0 at the
  reused refits (+0.042 at the six, +0.036 at the eight, intervals above zero), and P1 minus P1L is
  +0.017 and +0.026, so P1 does not beat P1L.
- **P0-rc, P0 recalibrated on earlier refits' errors, is worse than P0 (+0.38 at the six),** because
  the map learns the biased early refits, so P0-rc is not a fair comparator.
- **Logged events, CRPS in points of capacity:** P1 is better inside logged load-shift events (4.23
  against 4.49 at the six, 4.90 against 5.58 at the eight) and worse in the 7 days after an event
  ends (3.84 against 3.65 at the six). NGED's logs may miss events, so these slices undercount.
- **Absolute scores, CRPS pooled over 8 refits (six, eight):** P0 3.333 and 4.324, P1 3.272 and
  4.131, P1P 3.291 and 4.279, climatology 4.315 and 5.603, manual heuristic 4.250 and 4.972. P1L is
  compared with P0 at the reused refits only (six: 2.887 against 2.845; eight: 3.798 against 3.762).
- **Data caveats:** the report-only Primaries D15 and D18 are absent or ragged at 2024-11 to
  2025-03, and D14 lacks the half-hour at 2025-03-05 12:30 UTC. The 66 logged transfers of
  [experiment 738](../00738-msa-survival-mixture-prevailing-forecast/result.md) (a survival-mixture
  forecast of the prevailing level) give no scored rows.
- **The audit** is `data/ml-experiments/briefs/e759_audit_2026-12-05.md`. The audit re-derived L1 to
  L3 to four decimal places and agreed with row 11.

## Lessons

- **Do not read a gain from refits with under 12 months of ECMWF ensemble history as evidence for
  production,** where 19 months or more are available.
- **A step in a lagged input that the target shares teaches the network to copy lag moves, not to
  tell which ones last.** The day lag and the week lag cannot tell the two kinds apart.
- **A placebo needs its band width checked first.** P1P's bands are too wide to read L3.

## What the next experiment should answer

**The next experiment should ask whether a network can tell a persistent step from a temporary move
when it sees more than a day lag and a week lag, using only refits with 19 months or more of ECMWF
ensemble history.** Two options remain open for the maintainer. The first is arm P2, which adds
experiment 756's night-level input: the mean night reading of the 2 newest visible days minus that
of the 14 newest. P2 passes its reach check, the correlation between that input and P0's mean median
error over the next 14 days, which must exceed 0.1 in absolute value (-0.40 at the six and -0.11 at
the eight). P2 was not run, because the night-level input is not yet wired into Primary NN v1, and
it would cost about 1 GPU-process-hour plus code and review. The second is the sealed block, the
refits 2026-07 to 2026-10, not scored. Every sealed sign gives row 11, so the block cannot change the
verdict, and it would cost about 1.4 GPU-process-hours. It would add the 2026-08 refit, where D14's
readings fall below its q01 forecast on 58% of half-hours in experiment 754.

## Method

### Architecture

- **Network:** Primary NN v1 is the step-5 network of [experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md)
  (building up the candidate demand network one component at a time) with the two CAMS (Copernicus
  Atmosphere Monitoring Service) columns set to zero, as in [experiment
  704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md)'s arm B. It has a
  date-time encoder (21 columns), a weather encoder (7 weather means, 7 spread columns, and 14
  thermal-lag and solar-gain columns), a lag encoder, an 8-wide Primary embedding, encoders of 64 to
  32 units, and a mixer of 64 units, with dropout 0.1.
- **Outputs:** a three-component Gaussian mixture, read as 11 sorted quantiles (q01, q05, q10, q25,
  q40, q50, q60, q75, q90, q95, q99).
- **History:** two lagged power values per row, the newest reading at the same time of day and the
  newest reading at the same time of week, each at least 24 hours before the origin.
- **Weather:** ECMWF ensemble forecasts, read through production's half-hourly interpolation per
  ensemble member, so nothing is held flat over a step ([experiment
  745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)).
- **No look-ahead:** each row's ensemble run is the one issued 9 hours before the origin, every lag
  is at least 24 hours old, a test asserts that each step's onset is a visible lag time, and the
  cleaned readings from each refit's cut-off on are hidden in training.

### Training regime

- **Stages:** stage 1 pre-trains every layer on ERA5 and CAMS rows at a constant learning rate of
  5e-4, keeping the best epoch of at most 60. Stage 2 trains on ensemble rows from the 730 days
  before the refit with no recency weight. Stage 3 fine-tunes on the same rows with a 90-day recency
  half-life and the lag-only injected shifts of [experiment
  731](../00731-step-5-recency-and-injection-ablations-monthly-refits/result.md) (recency weights
  and injected switching events in the step-5 network). The loss is the negative log-likelihood of
  the mixture, with AdamW (weight decay 1e-3), batches of 8192 rows, and early stopping with
  patience 8. The training loop
  is that of [experiment
  574](../00574-part-d-primaries-only-modular-recipe-lag-encoder-offset-and-add-one-arms/result.md)
  (the Primaries-only modular recipe), patched for steps.
- **P1:** with probability 0.3 per forecast run (one Primary and one origin), a step of 3% to 30% of
  effective capacity with a random sign starts at a random visible lag time and is added to every
  visible lag value from then on and to every target of the run, in stages 2 and 3, redrawn each
  epoch. Validation rows get no step. P1's rule is experiment 756's rule, translated to a network
  whose history is two lags.
- **P1P:** the same runs, onsets, and lag steps as P1, with an independent depth and sign for each
  target.
- **P1L (reported):** the same lag steps as P1, no target step, at the 4 reused refits.
- **P0-rc (reported):** P0 with a per-Primary, per-seed shift and spread map fitted on earlier
  refits' forecasts.
- **Refits and seeds:** 8 monthly development refits (2024-11, 2024-12, 2025-01, 2025-03, 2025-11,
  2026-02, 2026-04, 2026-06) at seeds 0 to 9. At 2025-11, 2026-02, 2026-04, and 2026-06, P0 is
  experiment 754's stored arm C forecasts and every arm starts from its stage-1 states; at the four
  early refits P0 is fitted in full. The early refits train on 7 months (2024-11) to 11 months
  (2025-03) of ensemble rows.
- **Compute:** the time log sums to 4.16 GPU-process-hours over 103 fit and bank jobs (plus about
  0.1 CPU-hours), inside the stop line of 9.0 GPU-process-hours.

### Measurement

- **Rows:** one origin per day of each refit's month, each forecasting 14 days ahead at half-hourly
  steps (the 12:00 UTC contract rows), valid times before 2026-07-01, cleaned readings, D15 and D18
  rows before 2025-03-01 removed. The 14 scored Primaries are the six signed-MW (D5, D9, D10, D11,
  D14, D16) and the eight MVA-only (D2, D3, D4, D8, D12, D19, D21, D22); D15 and D18 are
  report-only.
- **Metrics and leads:** 11-level CRPS (twice the mean pinball loss over the 11 quantiles) in points
  of effective capacity at leads of 0.5 hours to 14 days, with days 1 to 10 as a secondary reading;
  the normalised MAE of the median; q01, q05, q95, and q99 coverage and pinball loss; band width;
  the four load-shift scenarios; and the copied share of an injected shift on two prediction-only
  banks (the held-out bank of lag-only shifts of experiment 677, and a persistent-step bank at depths
  of 5%, 15%, and 30% of capacity) at seeds 0 to 2.
- **Baselines:** climatology and the manual heuristic of experiment 704's scorer, repeated once per
  seed.
- **Intervals:** each point plus or minus z = 2.3940 (98.33%, a Bonferroni correction over 3) times
  the square root of the month-block bootstrap variance (8 refit months, 20,000 resamples) plus the
  delete-one-seed jackknife variance.
- **Decision rule:** the 11 rows in the front matter. The smallest gain worth porting is 0.03
  points at the six, and the noise check requires P1P's mean q05-to-q95 width minus P1's to be at
  most 0.5 points.
- **Departures from the plan's specification:**
    - CRPS is read at 11 quantile levels, not NGED's 13.
    - P0-rc is defined here, because experiment 761 (a recalibration map and seam stitching for the
      attention network) is unfinished and has no page.
    - The short-history cut applies to scoring only, not to training.
    - The reproduction gate ran at one refit with 3 seeds, with a fallback.
    - The steps are drawn per forecast run and redrawn each epoch.
    - The sealed block has 4 refits, not 5, and was not scored, because it cannot change the verdict.
    - P2 was not run, because the night-level input is not yet wired into Primary NN v1.
    - P1L and the noise check were added.
    - The `supported` and `small gain` rows also need the sealed sign of L1, and two extra rows cover
      gain or harm at the eight only.
    - The banks pool all 16 Primaries.
    - `kind: change` names Primary NN v1 as the default, not a research default.
    - The code fingerprint changed after the development verdict through docstring-only edits. The
      verdict records the fingerprint `e6f04150...` (SHA-256
      `e6f041502613a93920f1d5aa771d7ed5eed26173a0feb98035e4936d94fb878b`). The reproduction gate
      was re-run on the edited code, and `gate.json` carries `6d4545a1...` (SHA-256
      `6d4545a1ffc5dedb24703241dbe0a30b7b217de133b6361f50e28007c68024a8`). The syntax tree of each
      edited file, with docstrings removed, is equal before and after the edit (the table is in the
      commit message of the docstring-only commit).
    - The committed copies of the verdict files carry a final newline that the data folder's
      copies lacked. The same newline was appended to the data folder's copies, so both hold the
      verdict with SHA-256 `2a75d923a7d994412daeed874a41e78d1f57eb0ae794515c7ed25631ad2be6c3`.

## Files

- `ml-experiments/00759-primary-level-following-persistent-steps-part-1/e00759_common.py`: arms,
  refits, seeds, paths, gates, and constants shared by the scripts.
- `.../e00759_level.py`: the numpy pieces that draw persistent steps (no torch, no data access).
- `.../e00759_train.py`: experiment 574's training loop with per-epoch persistent steps and a loss
  history; stages 1 to 3.
- `.../e00759_run.py`: runs experiment 677's step-5 chain with an arm's steps patched in.
- `.../e00759_chain.sh` and `run_e00759.sh`: the chain for one arm and refit, and the phase script
  with its review-marker gates.
- `.../e00759_gate.py`: the reproduction gate and the timing gate.
- `.../e00759_gallery.py`: the gallery of injected steps on real rows.
- `.../e00759_bankp.py` and `e00759_banks.py`: the persistent-step bank pass on saved models, and the
  reading of both banks with the lag-pattern overlap.
- `.../e00759_stats.py` and `e00759_score.py`: the paired contrasts, the noise check, the verdict
  rule, and the development scorer.
- `.../e00759_reach.py`: the reach check for P2.
- `.../e00759_sealed.py`: the sealed-block scorer, not run.
- `.../e00759_k1.py`: the fit of K1, the lag-and-gate network of [experiment
  620](../00620-bakeoff-final-test-demand-networks-at-primaries/result.md) (a bake-off of three
  frozen candidate demand networks), which the chain calls.
- `.../e00759_charts.py`: the figures. The embedded figures are `contrasts`, `per_refit`, `banks`,
  `forecast_day_ahead_winter_<label>`, `forecast_14day_winter_<label>`, and `level_change`. The
  charts folder also holds `per_primary`, `lag_patterns`, `loss`, and the summer and MVA-only
  forecast figures.
- `.../test_e00759_charts.py`, `test_e00759_guards.py`, and `test_e00759_level.py`: the tests of the
  charts, the guards, and the step rule.
- `.../pythonpath_folders.txt`: the earlier experiments' folders that the scripts import.
- `.../dev_verdict/verdict_dev.json`, `report_dev.txt`, `banks.json`, and `reach.json`: the committed
  development verdict, its printed report, the copied shares, and the reach check.
- `data/ml-experiments/00759-primary-level-following-persistent-steps-part-1/`: the stored states,
  forecasts (11 quantiles per row), loss histories, banks, scores, `time_log.csv`, and `charts/`
  (the figure SVGs); written by this experiment, never committed. The experiment reads
  `data/ml-experiments/00754-primary-demand-seed-spread-training-settings/arms/C`, which
  [experiment 754](../00754-primary-demand-seed-spread-training-settings/result.md) wrote.
- `data/ml-experiments/briefs/e759_audit_2026-12-05.md`: the audit report.
