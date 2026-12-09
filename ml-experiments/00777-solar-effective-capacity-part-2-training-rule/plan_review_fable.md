# Experiment 777: plan review (fresh Fable reviewer, 2026-12-09)

**Verdict: the plan is not ready to hand to the coding agent.** Arms R2, TA, PA, and PB are sound
and can go ahead after small fixes. Arm F has two blockers, and arms D and E rest on a wrong account
of what the training loss identifies. The plan under review is
`docs/ml-experiments/00777-solar-effective-capacity-part-2-training-rule/result.md` ("the plan"
below).

**What I checked against sources.** Every part-1 number the plan quotes matches part 1's page (6.7%
and 1.0% of 477 farm-days, 32 failures on 22 dates, 22 of 32 and 27 of 32, +0.0114 [-0.0098,
+0.0348], +0.0344, 0.77 points, +0.0107, 3.1032, +0.0071 [-0.0026, +0.0135], spread 0.003 to 0.054,
cap 1.000 to 1.008). Experiment 618's figures match (0.67 false steps a year, 74% raw coverage,
factor 2.25, penalty grid 3 to 60, minimum segment 5, winsorising at 4 sigma). The CAMS latency
(2 days before February 2026, 1 day after) matches the lag-features study, and the 15-minute CAMS
file's README gives 2019-09-01 to 2026-06-30. The Bonferroni arithmetic is right (24 intervals,
99.79%, percentiles 0.1042 and 99.8958, 31 draws a tail at 30,000). I read `e00666_network.py`,
`e00666_solar_fit.py`, `e00745_solar_fit.py`, `e00745_solar_inputs.py`, `e00618_common.py`, and
`e00775_predict.py`, and I read part 1's stored `scores/days_PM30.parquet` (read-only, no fit) to
count failures by block.

## Blockers

### B1. Arm F's location is a typical plateau level, so arm F lowers the cap below R2's cap

- **File and quote.** Plan, "The update rule": "The day's observation is z_d, the logarithm of the
  median cleaned power in megawatts over those half-hours." Plan, "The distribution over capacity":
  "Its location is mu = m(O) minus the logarithm of `capacity_before` of the refit, and its spread
  is s(O)" and "the cap sits near exp(mu) times `capacity_before`".
- **Why it fails.** `capacity_before` is the 99.9th percentile of 730 days of cleaned power
  (`e00666_common.capacity_before`), which is roughly the 35 highest half-hours of two years. exp(m)
  is the geometric mean of daily medians on the plateau. A mean of medians sits below an extreme
  percentile at every farm whose plateau is not perfectly flat, so mu is negative at an unchanged
  farm. The spread s(O) is the standard error of the segment mean, k times sigma over the root of
  the update-day count, which falls to well under 0.01 on a long segment. Arm C's quantile code
  clamps Z at 1.0 (`e00775_predict.quadrature_quantiles`), so arm F's q99 cannot exceed about
  exp(mu + 2.33 s) times `capacity_before`. By construction about half of the saturated half-hours
  of an ordinary update day exceed exp(z_d). Arm F as written therefore puts the q99 below the
  observed peak on a large share of clear, saturating days, which is the opposite of aim (b).
  Experiment 618's own caveat says the same of its index: "a level of 1 is the farm's long-run
  level, not its rated capacity". The plan turns a relative index into an absolute capacity without
  an anchor. Prediction 14 ("differs from `capacity_before` by 3% or more at no more than two
  farms") has no evidence behind it.
- **Suggested fix.** Anchor the estimate so that arm F equals R2 at a farm with no change. For
  example: mu(O) = m(O) minus m_ref(r), where m_ref(r) is the highest segment level of the same
  causal fit inside the 730 days before refit r (the level that produced `capacity_before`). Make
  the spread the predictive spread of a day's plateau (include the day-to-day sigma, not only the
  standard error of the mean), because the cap and NGED's exceedance question are both about how
  high one day can go. Add a no-fit gate before arm F trains: print, per farm and refit,
  exp(mu) and the share of update days before the refit whose observed peak exceeds
  exp(mu + 2.33 s) times `capacity_before`; stop arm F if that share exceeds R2's at an unchanged
  farm.

### B2. Arm F's known-answer test tunes two of its three pass bars on the test, and its recall bar does not say "causally, by when"

- **File and quote.** Plan, "The update rule": "The penalty is the smallest ... that keeps false
  steps at or below 1 a year on 7-day-block shuffles" and "The widening factor k is chosen ... so
  that the causal 90% interval covers the planted truth on 90% of update days". Plan, "Known-answer
  test": "false steps on 7-day-block shuffles are at most 1 a year at every farm; and the causal
  90% interval covers the planted truth on 85% to 95% of update days, pooled" and "An 8% step is
  found at least 80% of the time".
- **Why it fails.** The false-step bar and the coverage bar are met by construction, because the
  penalty and k are chosen to meet them on the same pre-2025-11-01 series. Only the recall bar can
  fail. The recall bar does not define "found": experiment 618 scored a retrospective fit over the
  whole series, while arm F refits causally at every origin. With a minimum segment of 5 update
  days and a penalty near 40 noise variances, a causal fit needs roughly 40 / (step / sigma)^2
  update days after a step, which is about 7 days at sigma 0.033 and about 29 at sigma 0.068 for an
  8% step. Experiment 618 found about 150 sunny days per farm in 7 years (65 and 38 at two farms),
  so the causal lag can be a whole summer. A three-week string outage holds 0 to 5 update days and
  cannot be found at all. The deliverable's "calibration" is then in-sample, on a stationary base
  that experiment 618 itself called "slightly smoother than the real series".
- **Suggested fix.** (1) Define "found" causally: the as-of median is within half the planted step
  of the truth within N update days of the step (pre-register N, for example 15), and report recall
  against N. (2) Split the pre-2025-11-01 series in time, tune the penalty and k on the earlier
  part, and score the three bars on the later part with fresh plants. (3) Add a real-data positive
  control and a negative control from experiment 618: the causal estimator must find the 12.6% fall
  that experiment 618 dated at one farm, and must show no step at the farms where experiment 618
  found none. (4) Add an out-of-sample check on real data: the share of update days from 2025-11-01
  to 2026-06-30 whose z_d falls inside the as-of 90% predictive interval made 3 days earlier. (5)
  State coverage separately for days with no update day in the last 90 days, because the winter
  hold with the 0.033-a-year drift term is never tested.

## Major findings

### M1. Arms D and E: lambda_f is identified, but as a per-farm yield offset, not as capacity

- **File and quote.** Plan, "Arms with a learned uncertain capacity": "The training target is not
  capped, so the network can rescale its mixture to offset any lambda_f: the loss pins lambda_f only
  through the physics-lite centre `pl_mean`, which S multiplies, and through the prior."
- **Why it is wrong.** The solar neural network has no farm input. Its 18 columns
  (`e00666_solar_fit.COLUMNS`) are weather, sun position, and lead, and the six farms are pooled.
  A farm-blind neural network can absorb only the part of lambda_f common to all farms. Each farm's
  deviation is well identified, and it is the farm's output relative to what the pooled neural
  network expects from the weather: tilt, DC-to-AC ratio, soiling, and bias in `pl_mean`. Arms D
  and E therefore add a one-number farm embedding. Three consequences follow. A farm with
  below-average yield gets lambda_f below zero, which moves its cap below `capacity_before` and
  makes B worse for a reason unrelated to capacity. A CRPS change in arm D or E against R2 is
  confounded with giving the neural network farm identity. And the synthetic-farm check will
  probably pass while proving nothing about capacity.
- **Suggested fix.** (1) Rewrite the paragraph. (2) Score the synthetic check on the difference
  between a farm's planted and unplanted lambda_f at the same seed, not on the absolute value, and
  name the two synthetic farms by a rule written now. (3) Add a no-fit control arm, PE: arm E's
  neural networks predicted with the cap held at `capacity_before`, so that E minus PE isolates the
  moved cap and PE minus R2 isolates the farm embedding. (4) Report lambda_f as a "per-farm scale",
  and flag any lambda_f within 0.005 of the ±0.10 bound.

### M2. The prior's weight against the data is not specified, and it decides arms D and E

- **File and quote.** "with a normal prior of standard deviation 0.05 centred on 0 added to the loss
  at every refit".
- **Why it matters.** `MixtureHead.nll` returns a mean over rows. Added unscaled to a mean loss, the
  prior term lambda^2 / (2 × 0.05^2) is 0.5 nats per row at lambda = 0.05, which outweighs any data
  term and pins lambda_f to zero. Divided by the farm's training-row count (about 200,000), the
  prior is negligible and the ±10% bound does the work. The identifiability window (+0.045 to
  +0.10) passes or fails on that choice alone.
- **Suggested fix.** Pre-register the scale (the proper one divides by the number of training rows
  of the farm) and exclude the raw lambda and raw spread parameters from AdamW's weight decay.

### M3. The stored epoch is chosen on a winter or autumn window that cannot see the capacity parameters

- **File and quote.** Method: "the last 61 days before each refit as the stopping window ... 20
  epochs". A stored PM30 history has `best_epoch` 5.
- **Why it matters.** The stopping windows are September to October, December to January, and March
  to April. Lambda_f and sigma_f matter near the cap, which the first two windows never reach, so
  the stored epoch is picked blind to them and may fall while they are still moving.
- **Suggested fix.** Print lambda_f and sigma_f at the stored epoch and at epoch 20, and
  pre-register that a difference above 0.01 marks the parameter as "not converged". For arm C, fit
  the smoke-test seeds from two starting spreads (part 1's value and 0.03): if the final spread
  follows its start, the spread is not identified, which the plan's check never tests.

### M4. The quadrature known-answer test does not cover narrow mixture components

- **File and quote.** "the quadrature loss matches a Monte Carlo of 10^6 draws of S within 1e-3 on a
  synthetic mixture at spreads of 0.03 and 0.10".
- **Why it matters.** The component standard deviation can fall to exp(-6) = 0.0025
  (`parameters_of` clamps the log at -6). At a spread of 0.05 and y near 0.8, the 21 nodes sit about
  0.01 to 0.02 apart in y, wider than such a component, so the integral is wrong and training can
  place narrow components on the nodes to gain a spurious likelihood.
- **Suggested fix.** Test on a grid: component standard deviation 0.0025 to 0.3, y from 0.01 to
  1.1, spread 0.003 to 0.10, with a relative tolerance. If the grid fails, integrate on the
  component side where the component is the narrower factor, or raise the node count, before any
  fit. Print the smallest fitted component standard deviation per arm.

### M5. The gain test on B reuses the rows on which part 1 already saw the gain

- **File and quote.** "the 477 forecast-clear day-ahead farm-days that part 1 defined"; "this
  experiment's decision rule puts believability first".
- **Why it matters.** Part 1 measured the 1.025 margin cutting B from 6.7% to 1.0% on these exact
  farm-days, and B became the primary metric after that reading. PA here is part 1's arm A on a
  refit, and TA is expected to match PB. A `partly supported` verdict is therefore close to certain
  before any fit and is not independent evidence. I checked the power: part 1's 32 failures fall in
  13 of 18 blocks, and a block-only 99.79% interval for arm A minus R0 in B is about [-16.1, -1.2]
  points, so K1-B will clear zero. Sixteen of the 32 failures sit in one block.
- **Suggested fix.** Say so in the hypothesis and in Limitations, and pre-register that a port
  needs confirmation on valid times from 2026-07-01, which the `ml-experiment` skill keeps for a
  finalist. Print K1-B with the largest block left out.

### M6. PB may be the arm to port, but it has no verdict line and no equivalence rule

- **File and quote.** "If arm TA and arm PB agree, a port needs no retraining, only a raised cap";
  table row "K3 (outside) ... Printed".
- **Why it matters.** The model family is closed under the change of unit (`pl_mean` is an input and
  the centre), so TA minus PB measures retraining noise and little else. The practical conclusion
  rests on K3 and K4, which sit outside the family with no rule, so "agree" will be judged after
  the scores.
- **Suggested fix.** Put PB minus R2 (B, CRPS, q01 pinball, T) in the family as PB's own verdict
  line (28 intervals, 99.82%), and pre-register equivalence for K3, for example a 95% interval of
  TA minus PB inside ±0.005 points of CRPS and ±1.5 points of B.

### M7. The harm guard lets a statistically significant CRPS rise pass, which aim (a) forbids

- **File and quote.** "The harm guard passes when the upper end of K1-CRPS is below +0.02 points";
  arm F: "(c) the harm guard passes ... `supported`, read as 'does no harm'".
- **Why it matters.** An interval of [+0.005, +0.019] passes and can read `supported`. The guard is
  also pooled only: arm D, E, or F can lower one farm's cap and hurt that farm while the pool
  passes.
- **Suggested fix.** Add to every arm's guard that the lower end of the arm minus R2 in CRPS is not
  above zero. Print the CRPS difference per farm and per lead band with a pre-registered flag (for
  example, any farm worse by more than 0.05 points).

### M8. Arm F can earn `supported` by doing nothing

- **File and quote.** "Otherwise the farm has no eligible day at refit r, and arm F uses
  `capacity_before` for that farm, with a spread of 1e-6"; "With fewer than 10 update days ... arm F
  uses `capacity_before`".
- **Why it matters.** Whether a farm saturates below about 750 W/m² (so that 1.15 times G_sat is
  reachable in Great Britain) is unknown before the hinge fits. If few farms qualify, arm F is R2
  and passes its no-harm rule vacuously.
- **Suggested fix.** Pre-register an activity gate: arm F's line is `inconclusive (inactive)` unless
  at least three farms saturate at every refit and at least 20% of headline rows carry a mu or s
  that differs from the fallback. Run the saturation fits and count update days before the code for
  arm F's training path is written, because that count also decides B2.

### M9. B misses exceedances that a reader sees when the peak and the q99 maximum fall at different half-hours

- **File and quote.** "the observed daily peak ... exceeds the largest q99 of the served forecast
  on that day".
- **Suggested fix.** Keep B as the deciding measure, and print beside it the share of forecast-clear
  farm-days with any half-hour above its own q99, and the same share at leads of 2 to 7 days.

### M10. Compute table: the low end omits prediction time, and the high end does not double the quadrature arms

- **File and quote.** "All six arms, 30 seeds each | 540 | 5.5 | 11.6"; "plus about 0.25
  GPU-process-hours per arm at 30 seeds".
- **Why it matters.** Recomputing from the plan's own figures: 3 × 0.71 + 3 × 1.5 × 0.71 + 0.1 =
  5.4 (the plan's 5.5), which leaves out 3 × 0.25 = 0.75 of prediction; with prediction the low end
  is 6.2, already above the line. The 20-seed low end is 4.65, not 4.1. The high end triples the
  low base for arms C, D, and F but does not also double for two concurrent processes, although
  those arms run in concurrent pairs; a true high end is near 18 at 30 seeds and 13 at 20.
- **Suggested fix.** Correct the table, and note that `--budget-seconds` in `e00745_solar_fit.py`
  counts one process's own fits, so the stop line needs a shared ledger or a budget per process.

### M11. Anonymisation of Figures 5 and 7

- **File and quote.** Figure 5: "G_sat as a dashed vertical rule ... against CAMS irradiance in
  W/m²", per farm. Figure 7: "against months since the first month shown", with the plan stating
  the series starts 2019-09-01.
- **Why it matters.** Per-farm G_sat with the hinge height is the farm's DC-to-AC ratio, a design
  value that planning documents often state, so it can single out one of six farms. Figure 7's
  shared month axis plus the stated start date, and dots that appear only in summer, give the month
  of each farm's capacity change, which is a date of one farm. Experiment 618 published step sizes
  and timings under the `pv_sites` labels, so a distinctive step also links part 1's private labels
  to those labels.
- **Suggested fix.** Draw Figure 5 on G over G_sat with no farm label, and give G_sat only as a
  range over farms. Draw Figure 7 against years since each farm's own first update day, omit the
  start date from the page, and ask the maintainer whether step size and timing per anonymous farm
  may be published. Keep `estimates.parquet` private, as planned.

## Minor findings

- **Reproduction tolerance, wrong justification.** "a quarter of experiment 742's 0.04 points of
  retraining noise per refit period for three seeds". Experiment 745's seed curve (+0.0003
  [-0.0016, +0.0021] from 20 to 30 seeds) implies a standard deviation near 0.002 between two
  30-seed sets, so 0.01 is about five standard deviations. Cite that instead.
- **Vacuous control.** "At least 8 of the 18 blocks hold a forecast-clear day-ahead farm-day": the
  rows are part 1's and all 18 blocks do. Replace with "R2's failing farm-days fall in at least 7
  blocks", below which K1-B's upper end cannot go below zero at this level.
- **Over-correction.** The guard intervals are joined by "and", which needs no multiplicity
  correction, and 18 blocks cannot support a 99.79% percentile interval with confidence. Say in
  Limitations that the level is nominal.
- **Unequal seed counts.** State which seeds a contrast uses when an arm has 20, and that a stopped
  pair uses only seeds complete at all three refits.
- **Front matter.** `size` says "up to 360 network state files"; six arms at 30 seeds give 540.
  Prediction 6 (MAE within 0.05) is looser than PA's own +0.0344 and cannot fail; use 0.01.
- **PB's path.** Part 1's `predict_capped` calls `mixture_quantiles` with an infinite ceiling and
  then takes the minimum; the plan describes a different call. Either works; name one.
- **`e00775_predict.py` is not in the reused list**, and its `predict_spread` loops over unique
  spreads, which arm F's per-row values make unusable. The per-row quantile code is new code.
- **Archived CAMS and cleaned power.** State that the archived CAMS series may differ from the
  values served at the time, and check whether `scan_power`'s cleaning reads later data.
- **`HANDOVER.md` is stale**: it says the plan is not committed, and commit `b8217a8ff` holds it.
- **Figures.** The overlay charts omit observed power. Figure 2's 5% rule needs the label "part 1's
  bar, decides nothing". Figure 6(a) draws six colours, against the plan's own limit of four, and
  its 80% rule applies only at 8%. Figures 5 and 8 separate marks by dash or shape alone, against
  "colour first". Figure 3 needs a legend entry for the stored-epoch mark.
- **Prose (CLAUDE.md).** Pronoun openers ("It no longer waits", "It is private", "It then runs",
  "It measures"); history ("no longer waits for approval", "Arm C is unchanged"); "costs no fit",
  "costs least", and "trade" as money metaphors; bare "network" throughout; PLP, CAMS, and BLAS
  never expanded; "them" in a heading. The finished page must shrink to about a screen.
- **Scope.** Six fitted arms, a new estimator, and a deliverable exceed "one hypothesis". Consider
  running arm F and its deliverable as part 3 once B1 and B2 are fixed.

## Answers to the five open questions

1. **GPU stop line.** Fit arms C, D, E, and F on 20 seeds from the start, and ask the maintainer
   now to set the line at 9.0 for this experiment, with a message to the manager at 6.0. Do not
   leave arms D and C unfitted to save about 2 hours; the corrected low end at 30 seeds is already
   6.2.
2. **Full read of experiment 745's files in place of a marker.** Accept, on three conditions: the
   verdict file says no reviewed commit exists, R2 passes the reproduction control before any other
   arm is read, and the manager is told that experiment 745's page still says "review pending".
3. **CPU stop line of 30.** Accept. The estimate of 25 is dominated by the bootstrap, and the
   known-answer estimate assumes about 600 update days where experiment 618 found about 150, so it
   is high.
4. **Extending the 15-minute CAMS file past 2026-06-30.** Yes, for the deliverable only, as a
   separate CPU step after the scored run, with the penalty, k, and thresholds frozen. A capacity
   "now" dated 2026-06-30 is five months old and misses most of the 2026 update days. No scored row
   may read the extension, and the `data-download` and `data-validation` skills apply.
5. **Whether arm E fits if its identifiability check fails.** Fit it, because arm E is firm and is
   the least expensive capacity arm, but give it the line `inconclusive (location not identified)`
   with its numbers printed as descriptive, as arm D gets. Apply M1's corrected check first.
