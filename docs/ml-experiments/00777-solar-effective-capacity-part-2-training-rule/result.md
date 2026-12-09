---
id: "00777"
slug: solar-effective-capacity-part-2-training-rule
title: >-
  Does retraining the solar neural network against a capacity 2.5% above its effective capacity make
  clear-day forecasts more believable without making the forecast worse?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - calibration-and-uncertainty
status: finished
kind: other
date: 2026-12-09
size: >-
  Anything else. (1) Stores 360 network state files from the main fits and 12 from the checks (372
  fits in all), their per-seed quantile tables and loss histories, the served forecasts of ten arms,
  a daily capacity estimate per farm with its 90% interval, and printed reports, in the data folder
  only. (2) More than one design would test the hypothesis: the margin can enter training through
  the target alone (chosen, because a production capacity change would do the same) or through the
  target and the mixture's centre, and a capacity can be uncertain with a learned spread (arm C), a
  learned per-farm scale and spread (arm D), a learned per-farm scale only (arm E), or a location
  and spread read from a causal estimator that updates only on clear, saturating days (arm F); arms
  D, E, and F are firm by maintainer decision on 2026-12-09. (3) Spans code from experiments 618,
  666, 742, 745, and 775, whose functions this folder imports unedited, and whose callers are listed
  in those experiments' Files sections. (4) Touches no serving path and no degradation rule. (5)
  Changes no contract. Review tier: full (new fit code), so every phase has a review marker.
  Reviews: two plan reviews (Fable and Opus), seven Opus code reviews, one Opus results audit, a
  review of the write-up against the printed report, and a prose review.
hypothesis: >-
  The six metered solar farms' served forecast looks more believable on days the weather forecast
  expects to be clear when solar neural network PLP is retrained with the training target divided
  by 1.025 times the effective capacity (arm TA), instead of the effective capacity itself (the
  control refit R2): the share of forecast-clear day-ahead farm-days on which the observed daily
  peak beats the forecast's largest 99% quantile (q99) of the day falls. Arm TA raises neither the
  overall daylight continuous ranked probability score (CRPS) by a statistically significant amount
  nor its upper interval end to +0.02 points of capacity. Arm TA also has a lower overall daylight
  CRPS than the same 1.025 margin applied after the fact, by multiplying every quantile of the
  control refit by 1.025 (arm PA), because training with the margin leaves the median where the
  data put it while the after-the-fact margin lifts the median by 2.5%. The 477 farm-days that
  measure believability are the farm-days on which part 1 already saw the after-the-fact margin's
  gain, so a gain here is not independent evidence, and a port needs confirmation on valid times
  from 2026-07-01, which are kept for a finalist. Four further arms treat the capacity as uncertain
  inside training: arm C learns a per-farm spread around `capacity_before`, arm D learns a per-farm
  scale and spread, arm E learns a per-farm scale only, and arm F reads a location and spread for
  every forecast origin from a causal capacity estimator anchored to the plateau that produced
  `capacity_before`. Arms C, D, and E are judged against R2 and PA by the same rule as arm TA. Arm F
  is judged by a harm rule only: arm F must not raise the CRPS and must not make the clear-day
  forecast less believable.
prediction: >-
  Written before any fit of this experiment. On the headline rows, with intervals from the joint
  resampling of seeds and 14-day blocks of origins: (1) the control refit R2 does not reproduce
  experiment 745's stored PM30 per-seed quantiles bit for bit, because the dependency upgrade of
  2026-12-08 moved `torch` from 2.14.1 to 2.15.0 and the CUDA libraries from 13.0 to 13.2, but R2's
  served daylight CRPS is within the reproduction tolerance of PM30's 3.1032, a tolerance computed
  from PM30's own seed spread and frozen before any fit; (2) R2's believability share is 5%
  to 8%, near part 1's 6.7%; (3) arm TA's believability share is 2% to 4%, and the interval of TA
  minus R2 lies wholly below zero; (4) TA minus R2 in overall daylight CRPS is between -0.002 and
  +0.004 points, and its interval includes zero; (5) TA minus R2 in the upper-tail pinball loss T
  is between -0.008 and +0.002 points; (6) TA's normalised mean absolute error (MAE) of the median
  differs from R2's by less than 0.01 points, against part 1's +0.0344 for the after-the-fact
  margin; (7) TA minus PA in overall daylight CRPS is between -0.015 and -0.005 points, but the
  interval includes zero, because part 1's interval for the same margin against the unchanged
  forecast was 0.045 points wide; (8) arm TA and arm PB, the control refit's neural networks run
  again with their cap raised from 1.0 to 1.025, are equivalent by the pre-registered rule (the 95%
  interval of TA minus PB inside the equivalence margins in CRPS and in the believability share,
  margins computed from retraining noise and frozen before any fit), and arm PB's verdict line is
  `supported`; (9) the predicted verdict on the hypothesis is `partly
  supported`, which part 1's result makes close to certain before any fit; (10) arm C's learned
  spread ends below 0.02 in log units at five or more of the six farms, arm C's T is within 0.005
  points of R2's, and arm C's verdict line is `not supported`; (11) arm D passes the
  synthetic-farm check, its per-farm scale differs from 1 by more than 3% at two or more farms,
  which reflects each farm's yield against the pooled neural network rather than its capacity, and
  the interval of D minus PD in the believability share includes zero; (12) arm E's per-farm scale
  matches arm D's within 1% at five or more farms, and arm E's verdict line matches arm D's; (13)
  arm F's estimator passes every bar (planted 8% steps found within 15 update days at least 80% of
  the time at three or more farms, at most 1 false step a year, 85% to 95% coverage of planted
  truth by the 90% interval of the level, the real fall that experiment 618 dated found and no
  step where experiment 618 found none, and 80% to 97% out-of-sample coverage by the 90% predictive
  interval), F minus R2 in CRPS lies between -0.01 and +0.01 points, F minus R2 in the
  believability share lies between -1.5 and +1.5 points, and arm F's verdict line
  is `supported` (no harm) without a gain; (14) arm F's capacity at the latest refit differs from
  `capacity_before` by 3% or more at no more than two farms, the number of farms at which experiment
  618 found a step.
decision_rule: >-
  Headline rows are experiment 745's and part 1's: the 434,600 daylight half-hours (sun above the
  horizon at the half-hour's midpoint) at the six farms with valid time from 2025-11-01 to before
  2026-07-01, at leads of 0 to 14 days, from refits on 2025-11-01, 2026-02-01, and 2026-05-01. B is
  the believability share on the 477 forecast-clear day-ahead farm-days that part 1 defined; T is
  the mean of the q95 and q99 pinball losses on the rows of those farm-days; CRPS is the 11-level
  daylight CRPS on all headline rows; all scores are of the served (seed-averaged) forecast, in
  points of the stored effective capacity. Twenty-eight deciding intervals form the Bonferroni
  family, so every interval is 99.82% (1 - 0.05/28). Every interval follows experiment 745's joint
  bootstrap (`e00745_score.draw_difference`, `resample`, and `centred`): 2,000 seed draws, each
  drawing the seed indices with replacement, the same indices for every arm of a seed set; then
  40,000 resamples, each pairing a random stored seed draw with a draw of the 18 blocks of 14 days
  of origins with replacement, with the seed deviation inflated by sqrt(n / (n - 1)) for n seeds;
  and the interval centred on the point estimate, read from the 0.0893rd and 99.9107th percentiles
  of the resamples (35 resamples a tail). The deciding intervals are: for each of arms TA, C, D,
  and E, the arm minus R2 in B, CRPS, the q01 pinball loss, and T, and the arm minus PA in CRPS (20
  intervals); and for each of arms PB and F, the arm minus R2 in B, CRPS, the q01 pinball loss, and
  T (8 intervals). A contrast with a 20-seed arm uses R2's seeds 100 to 119 and PA built from them;
  a pair stopped by the GPU line uses only the seeds complete at all three refits. The family stays
  at 28 if an arm does not fit. For arm TA the intervals are K1-B, K1-CRPS, K1-q01, K1-T, and
  K2-CRPS. The harm guard of an arm X passes when all of these hold: the upper end of X minus R2 in
  CRPS is below +0.02 points and its lower end is not above zero; the upper end of X minus R2 in q01
  pinball is below +0.05 points; the upper end of X minus R2 in T is below +5% of R2's T; X's pooled
  share of headline rows above q99 is at least 0.5%; and no farm has X minus R2 in CRPS above +0.05
  points with a 95% interval wholly above zero. Verdict on the hypothesis (arm TA), first match: (a)
  a control fails (any part-1 margin is not 1.025, the fit script at a margin of 1.0 does not
  reproduce experiment 745's `fit_and_predict` on the smoke test to 1e-6, or R2's failing farm-days
  fall in fewer than 6 of the 18 blocks): `inconclusive`, and the run stops; (b) the lower end of
  K1-B is above zero, or the lower end of K1-CRPS is above +0.02: `refuted`; (c) the upper end of
  K1-B is below zero, the harm guard passes, and the upper end of K2-CRPS is below zero:
  `supported`; (d) the upper end of K1-B is below zero and the harm guard passes, but the upper end
  of K2-CRPS is not below zero: `partly supported`; (e) every other case: `not supported`. R2's
  reproduction of experiment 745's stored PM30 decides no verdict: if R2's served daylight CRPS
  differs from PM30's 3.1032 by more than the frozen reproduction tolerance (4 times the standard
  deviation of the difference between two independent 30-seed served forecasts, from PM30's own
  seed draws), only the reading of K5 (R2 minus PM30) is labelled "R2 does not reproduce PM30",
  and every paired contrast inside this experiment stands. A separate, tighter stop threshold (3
  such standard deviations) halts the run before arms F, E, D, and C fit. A `supported` or `partly
  supported` verdict is stated as resting on the farm-days part 1 already used, with a port
  conditional on confirmation from 2026-07-01. Part 1's believability bar (a pooled share at or
  below 5% and no farm with at least 10 farm-days above 10%) is printed for every arm and decides
  nothing. Arms C, D, and E each get their own verdict line by the same mapping, with the arm in
  place of TA. Arm D fits only if it passes the synthetic-farm check, and otherwise its line is
  `inconclusive (scale check failed)`. Arm E fits whatever the check shows, and if arm E fails the
  check its line is `inconclusive (scale check failed)` with its numbers printed as descriptive. A
  `supported` or `partly supported` line for arm D or E is labelled "from the per-farm scale" unless
  the arm minus its no-fit control (PD or PE, the same forecast with the cap held at
  `capacity_before`) in B, printed at 99.82% outside the family, lies wholly below zero. Arm PB's
  line, first match: (b) as for TA, with PB in place of TA: `refuted`; (c) the upper end of PB minus
  R2 in B is below zero and the harm guard passes with PB: `supported`; (d) every other case: `not
  supported`. Arms TA and PB, first match: "equivalent" when the 95% interval of TA minus PB lies
  inside plus or minus the CRPS margin and inside plus or minus the B margin, read as "a port needs
  only a raised cap"; "different" when the 95% interval of TA minus PB in CRPS or in B excludes
  zero, read as "the better of the two by that interval is the one to port, if its line is
  `supported` or `partly supported`"; "undetermined" otherwise, read as "the data cannot tell
  retraining from a raised cap; port PB, the simpler change, if PB's line is `supported`". The CRPS
  margin is the larger of 0.005 points and the reproduction tolerance, and the B margin is the
  larger of 1.5 points and 4 times the standard deviation of the difference in B between two
  independent 30-seed served forecasts, both from PM30's seed draws and frozen before any fit; the
  report prints each 95% half-width beside its margin. Arm F's line, first match: (a) the capacity
  estimator fails any of its five bars, or the anchor gate fails: `inconclusive`, and arm F is not
  fitted; (b) the activity gate fails: `inconclusive (inactive)`; (c) the lower end of F minus R2 in
  B is above zero, or the lower end of F minus R2 in CRPS is above +0.02: `refuted`; (d) the harm
  guard passes with arm F and the upper end of F minus R2 in B is below +2.0 points: `supported`,
  read as "does no harm"; (e) every other case: `not supported`. The verdict on the hypothesis stays
  arm TA's. No arm parameter, threshold, slice, or example day changes after the first score; a
  change after it is post hoc.
benchmark: >-
  R2, the control refit (experiment 745's PM30 recipe, seeds 100 to 129, run through this
  experiment's fit script at a margin of 1.0), as the paired reference of K1 and of every capacity
  arm; PA, part 1's arm A rule (every per-seed quantile of R2 times 1.025) as the paired reference
  of K2; PE and PD, arms E's and D's forecasts with the learned per-farm scale applied and the cap
  held at `capacity_before`, as the no-fit controls that separate a moved cap from a per-farm
  scale; experiment 745's stored PM30 per-seed tables as the reproduction control of R2; part 1's
  served R0 and arm A on PM30 (descriptive); and the climatology row as experiment 745's scorer
  builds it.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  The believability share B (forecast-clear day-ahead farm-days whose observed daily peak exceeds
  the day's largest q99); the upper-tail pinball loss T (mean of q95 and q99 pinball) on the rows
  of those farm-days; daylight CRPS (11 levels) and the normalised MAE of the median on all
  headline rows, in points of the stored effective capacity; q01, q05, q95, and q99 coverage and
  pinball loss on all headline rows and on the forecast-clear rows; shares above q99 and below q01;
  the share of forecast-clear farm-days with any half-hour above its own q99, day-ahead and at
  leads of 2 to 7 days; the clip-binding share; the share of farm-days whose observed peak beats the
  q99 peak by more than 2 points of capacity; by lead band (days 1, 2-3, 4-7, 8-14), by calendar
  month, by farm, and on forecast-clear and forecast-cloudy slices. For arm F's capacity estimator:
  recall against update days since a planted step, false steps a year, step-size error, detection
  lag, 90% interval coverage of planted truth, the real-data positive and negative controls, and
  out-of-sample predictive coverage.
verdict: not supported
best_arm: >-
  Arm PB (R2's stored neural networks with the cap raised from 1.0 to 1.025, no retraining) has the
  lowest believability share of the arms that pass the harm guard. PB minus R2 in B is -4.19 points
  [-14.81, -0.08] at 99.82%, and in daylight CRPS +0.0001 [-0.0004, +0.0006]. The verdict line of PB
  is `supported`, but the hypothesis is about arm TA, whose verdict is `not supported`.
headline: >-
  On the 477 clear-forecast day-ahead farm-days of the six metered solar farms, retraining the solar
  neural network with a 2.5% margin in the training target (arm TA) cut the believability share B
  (the share of farm-days on which the observed daily peak beats the forecast's largest q99) from
  6.5% to 2.1%, and raising the cap of the control's own networks from 1.0 to 1.025 (arm PB) cut it
  to 2.3%. TA minus R2 (the plain retraining) in B is -4.40 points [-14.99, +0.23] and in daylight
  CRPS +0.0012 points of capacity [-0.0201, +0.0234], at 99.82%. The pre-registered verdict on TA is
  `not supported` because the CRPS interval's upper end, +0.0234, exceeds the harm limit of +0.02.
  The seed noise of any retrained arm is wider than that limit (a half-width of about 0.0226), so
  the data cannot rule out harm of +0.02 points but did not show harm. PB passes the guard (CRPS
  +0.0001 [-0.0004, +0.0006]) and is `supported`, but its B interval ends at -0.08, and about
  three-quarters of its gain sits in one fortnight of spring (16 of the 21 farm-days that TA
  removes). TA and PB are equivalent. Arms C (learned spread), D (learned scale and spread), and E
  (learned scale) are `not supported` and did not improve on the raised cap. Arm F (a capacity
  re-estimated on clear, bright days) is `inconclusive`: its estimator fails 4 of 5 bars and is
  inactive at 5 of 6 farms. The R2 control reproduces experiment 745's PM30 (daylight CRPS 3.0959
  against 3.1032). The 477 farm-days are part 1's, so adopting the raised cap needs confirmation on
  forecast target times from 2026-07-01.
lessons: >-
  The believability gain comes from the higher cap and not from a wider spread: the mean daily q99
  peak rises from 89.53% of stored capacity (R2) to 90.69% (TA) and 90.62% (PB), while the
  q99-minus-q50 gap on clear rows widens by only 0.27 and 0.24 points (post hoc). TA and PB are
  equivalent (95% interval of TA minus PB in CRPS +0.0011 [-0.0099, +0.0127] against a margin of
  0.0290, and in B -0.21 [-1.29, +0.56] against 1.73), so retraining adds nothing detectable beyond
  the raised cap. About three-quarters of the gain sits in one fortnight of spring: one block holds
  16 of the 21 failing farm-days that TA removes, and without it TA minus R2 in B is -1.18 [-4.00,
  +0.77] against -4.40, and PB minus R2 is -0.95 against -4.19. The harm guard's +0.02 limit is
  narrower than the retraining noise: two 30-seed forecasts differ with a standard deviation of
  0.0073 points, which gives a 99.82% half-width of about 0.0226, so a retrained arm needs a CRPS
  point estimate below about -0.003 to pass, and the plan could have computed this before the fits.
  Arms D and E learn each farm's yield scale against the pooled neural network and not its capacity:
  at one farm the location sits at the -10% bound in 20 of 20 seeds at refits 2 and 3, and E's B
  (10.48%) is higher than R2's within noise (E minus R2: +3.77 [-5.81, +12.33]). Arm C's spread is
  below 0.02 at three farms and ties the raised cap in B. Arm F's estimator found 97.2% of planted
  8% steps at the one farm that saturates, but its level interval covered planted truth on 74.2% of
  update days (the bar is 85% to 95%), so the capacity deliverable for NGED is uncalibrated. Part
  1's quantile calculation mis-places the quantiles of narrow mixture components by up to 0.017 of
  capacity, and part 1's arm C carries that error.
take_home_message: >-
  Raising the cap of the solar forecast by 2.5% (the cap is the largest value the forecast allows, a
  high percentile of the farm's earlier output) cuts the share of clear-forecast days on which a
  farm's observed peak beats the forecast's 99% limit from 6.5% to about 2%, and leaves the overall
  forecast error unchanged. Retraining the neural network with the margin gives the same gain as
  raising the cap on the existing networks, so the cap is what matters and the simpler change is the
  one to adopt, after a check on data from July 2026 onwards: the 477 farm-days that measure the
  gain are the ones on which the margin was chosen, and about three-quarters of the gain sits in one
  fortnight of spring. Learning a per-farm scale or a capacity spread did not improve on the raised
  cap, and the capacity estimator cannot yet give a trustworthy capacity for any farm.
advice:
  - >-
    Adopt the raised cap of 1.025 on the stored networks (arm PB) and not a retraining with the
    margin, because TA and PB are equivalent in CRPS and in B (K3); confirm it on forecast target
    times from 2026-07-01 and in a second spring first, because the 477 farm-days are part 1's and
    about three-quarters of the gain sits in one April fortnight (K1-L).
  - >-
    Compute the half-width of a harm guard from the frozen seed noise before the fits, because a
    guard of +0.02 points at 99.82% needs a retrained arm to have a CRPS point estimate below about
    -0.003 (the verdict lines of TA, C, D, and E; the guard table).
  - >-
    Compare a raised cap with a retrained arm by reusing the control's networks, because the seed
    noise then cancels and the PB interval in CRPS is 0.0010 wide against 0.0435 for TA (K1 and
    KB1).
  - >-
    Do not learn a per-farm scale in a neural network that has no farm input, because the scale
    measures yield and not capacity: it sits at the -10% bound at one farm in 20 of 20 seeds, and
    E's B is 10.48% against 6.71% for its control (KE1; the checks list).
  - >-
    Do not add a learned capacity spread to the quantiles on this evidence, because arm C ties the
    raised cap in B (1.89% against 2.31%) and adds a quadrature step to serving (KC1, KB1).
  - >-
    Use the quadrature module of experiment 777 and not part 1's for any mixture quantile with a
    capacity spread, because part 1's mis-places the quantiles of narrow components by up to 0.017
    of capacity (the checks list, disclosures).
  - >-
    Test a capacity estimator on at least three saturating farms before training on it, because only
    one of six farms saturates at the frozen threshold and the estimator's interval covered planted
    truth on 74.2% of update days against a bar of 85% to 95% (the checks list).
  - >-
    Read the believability gain beside the mean daily q99 peak, because the gain came from a higher
    cap (89.53% to 90.69% of stored capacity) and not from a wider upper spread (post hoc; the
    checks list).
production_status: not-for-production
adopted_in: none
---
**Status: finished.** **The 2.5% higher cap cut the share of clear-forecast days on which a solar
farm beats its forecast's top limit from 6.5% to about 2%, retraining the neural network added
nothing detectable to that cut, and the learned-capacity arms did not improve on it.** We asked
whether the forecast of a solar farm looks more believable on days that the weather forecast expects
to be clear when the small neural network behind the forecast is retrained against a slightly larger
capacity figure, and whether that retraining makes the forecast worse. The capacity figure,
`capacity_before`, is the 99.9th percentile of the farm's cleaned power over the 730 days before
each refit. The neural network forecasts output as a fraction of that figure, and the cap is the
largest fraction it may forecast (1.0 of `capacity_before`). On about 1 clear-forecast farm-day in
15, the observed daily peak of a farm beats the largest 99% quantile (q99) of the forecast for the
day, where the q99 is the limit that output should stay below on 99 half-hours in 100. We retrained
the neural network for 6 metered solar farms with a 2.5% margin built into training, with a learned
capacity spread, and with a learned per-farm scale, with and without the spread. We compared each
version (an "arm") with a plain retraining and with the same margin applied to the finished
forecast. We also built a capacity estimator from clear, bright days, but it failed its own tests
and was not trained. This experiment is part 2 of a series that began with [experiment
775](../00775-solar-effective-capacity-part-1/result.md). It ran by maintainer decision on
2026-12-09, although part 1's rule for running part 2 (a part 1 verdict of `supported` or `partly
supported`) was not met, because part 1's verdict was `not supported`.

**Take-home message.** Raising the cap of the existing neural networks by 2.5% (arm PB) lowers the
believability share B, the share of clear-forecast farm-days on which the observed daily peak beats
the day's largest q99, from 6.5% to 2.3%, and it leaves the overall error unchanged (the change in
the continuous ranked probability score, CRPS, is +0.0001 points of capacity, 99.82% interval
-0.0004 to +0.0006). Retraining the neural network with the margin (arm TA) gives the same
believability (2.1%), so the retraining adds nothing detectable beyond the raised cap, within
equivalence margins of 0.029 CRPS points and 1.73 B points. The simpler change, the raised cap, is
the one to adopt in the production forecast, but only after it is confirmed on forecast target times
from 2026-07-01 onwards. The confirmation matters, because the 477 farm-days that measure B are the
farm-days on which part 1 chose the margin, and about three-quarters of the gain sits in one
fortnight of spring. A learned per-farm scale learns each farm's yield against the shared neural
network and not its capacity, and the capacity estimator cannot yet give a calibrated capacity for
any farm.

**Verdicts, by the pre-registered mapping.** CRPS is the overall error of the whole quantile
forecast, and smaller is better. The harm guard is the pre-registered limit on how much an arm may
worsen the overall error: the upper end of its CRPS interval must stay below +0.02 points of
capacity, and four more conditions must hold (listed in "Pre-registration").

- **Hypothesis (arm TA): `not supported`.** The believability gain is there (-4.40 points, 99.82%
  interval -14.99 to +0.23), but the harm guard fails because the upper end of the CRPS interval,
  +0.0234, is above the limit of +0.02. The point estimate is +0.0012. The seed noise of any
  retrained arm is wider than the limit, so a retrained arm would need a CRPS point estimate below
  about -0.003 to pass. `Not supported` therefore means that harm of +0.02 points cannot be ruled
  out, not that harm was found. Arms C, D, and E fail the same way.
- **Arm PB (raised cap, no retraining): `supported`.** PB reuses the control's neural networks, so
  the seed noise cancels and the guard passes. The result is fragile: the upper end of the B
  interval is -0.08 under the pre-registered centred interval and 0.00 under a plain percentile
  interval.
- **Arms TA and PB are `equivalent`** by the pre-registered rule, so adopting the raised cap needs
  no retraining.
- **Arms C, D, and E: `not supported`.** **Arm F: `inconclusive`:** its estimator failed 4 of its 5
  bars, so it was not trained.

| Arm | What it is | Seeds | B (%) | Daylight CRPS | MAE of the median | T | Rows above q99 (%) |
|---|---|---|---|---|---|---|---|
| R2 | Control: plain retraining of solar neural network PLP | 30 | 6.50 | 3.0959 | 11.868 | 0.4782 | 1.31 |
| TA | Margin of 1.025 inside training | 30 | 2.10 | 3.0971 | 11.868 | 0.4760 | 1.00 |
| PA | R2's forecast times 1.025 (part 1's arm A) | 30 | 1.05 | 3.1074 | 11.900 | 0.4866 | 0.68 |
| PB | R2's networks with the cap at 1.025 | 30 | 2.31 | 3.0961 | 11.869 | 0.4773 | 1.01 |
| R2, first 20 seeds | Control for C, D, and E | 20 | 6.71 | 3.0969 | 11.875 | 0.4784 | 1.30 |
| C | Learned capacity spread | 20 | 1.89 | 3.0942 | 11.867 | 0.4801 | 0.98 |
| D | Learned per-farm scale and spread | 20 | 3.77 | 3.0887 | 11.852 | 0.4671 | 1.07 |
| E | Learned per-farm scale | 20 | 10.48 | 3.0823 | 11.834 | 0.4776 | 1.48 |
| PD, PE | D's and E's forecasts with the learned scale applied and the cap held at 1.0 | 20 | 8.18, 8.81 | 3.0886, 3.0817 | 11.852, 11.833 | 0.4672, 0.4712 | 1.37, 1.51 |
| PM30 | [Experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)'s stored forecast | 30 | 6.71 | 3.1032 | 11.912 | 0.4788 | 1.35 |
| F | Capacity re-estimated from clear, bright days | 0 | not trained | | | | |

**Every score is of the seed-averaged forecast, in points of the farm's stored effective capacity,
except B (a share of farm-days) and the last column (a share of rows).** B is the share of the 477
clear-forecast day-ahead farm-days on which the observed daily peak beats the forecast's largest q99
of the day. CRPS is the continuous ranked probability score over 11 quantile levels on the 434,600
daylight half-hours of the headline rows. MAE of the median is the normalised mean absolute error of
the median forecast. T is the mean of the q95 and q99 pinball losses on the 11,138 half-hours of the
477 farm-days. **The control R2 reproduces experiment 745's stored forecast PM30:** its CRPS is
3.0959 against 3.1032, inside the frozen reproduction tolerance of 0.0290 (contrast K5, R2 minus
PM30: -0.0072, 95% interval -0.0260 to +0.0094).

## Figures

![Median and q99 of arms R2, TA, PA, and PB on the six example days](fig1_overlay_margin.svg)

**Figure 1 shows that training with the margin and raising the cap afterwards lift the q99 curve in
the same way, and that only PA also lifts the median.** Each panel is one clear-forecast day-ahead
farm-day, chosen on R2 before any other arm was drawn. Grey dots are observed power, dashed lines
the median, and solid lines the q99, one colour per arm. The per-arm galleries
(`fig1_gallery_R2.svg`, `fig1_gallery_TA.svg`, `fig1_gallery_PA.svg`, `fig1_gallery_PB.svg`,
`fig1_gallery_C.svg`, `fig1_gallery_D.svg`, and `fig1_gallery_E.svg`) and a second overlay
(`fig1_overlay_capacity.svg`, arms R2, C, and E) sit in this folder.

![Believability, upper-tail loss, and rows above q99 for arms R2, TA, PA, PB, and PM30](fig2_tail_margin.svg)

**Figure 2 shows that every arm with a raised cap has a lower B than R2, and that the intervals are
wide.** Each panel is one measure, with the arm's value as a dot and its 95% interval as a line. The
dashed rules mark the nominal 1% and part 1's 5% bar, which decides nothing. The companion
`fig2_tail_capacity.svg` draws arms C, D, and E, and shows E's B above the control's.

![Training and stopping-window loss by epoch for arms R2, TA, C, D, and E](fig3_loss.svg)

**Figure 3 shows the training loss and the stopping-window loss of seed 100 at each refit, with the
stored epoch marked.** Each arm has its own panel because arm TA's loss sits about log(1.025) per
row away from the others. `fig3_parameters.svg` draws the learned per-farm scales and spreads
against the epoch at the first refit.

![One forecast's 14-day horizon, arms R2 and TA](fig4_horizon.svg)

**Figure 4 shows that, in this one 14-day forecast, the q05-to-q95 bands of R2 and TA are almost
identical, and neither widens visibly with lead.** Each arm has its own panel, with its band and
median against observed power, behind example day 3.

![How the saturation threshold is found](fig5_saturation.svg)

![Recall of planted capacity steps and four planted runs](fig6_known_answer.svg)

**Figures 5 and 6 show the capacity estimator, which failed.** Figure 5 pools the 7 farm-and-refit
fits that saturate at the refit thresholds, with no farm label, to show where the irradiance
threshold sits. At the known-answer threshold, which the tests use, only one farm saturates. Figure
6a shows recall of planted capacity changes by update days since the change, for that one farm, and
marks the bar the estimator needed. Figure 6b shows four planted runs. Two private figures, the
estimated capacity through time for each farm and the capacity now, are not published, because a
step size and timing per anonymous farm could link this page to experiment 618's labels.

**No published figure names a generator.** Figures 1 to 6 show aggregates over the six farms, or one
forecast with no date, farm label, identifier, size, or coordinates. The farm-level figures stay in the
private data folder.

## Checks, triggers, and disclosures

- **The median forecast minus the mean forecast, per farm, is +0.72 to +0.97 points of capacity at
  every farm for R2, and arm TA moves it by at most +0.035.** This one range is quoted from the Opus
  results audit, which recomputed it, and no stored scorer table holds the per-farm values. The mean
  forecast sits below the median, so a spread that lifts the upper quantiles does not shift the
  median here.
- **The error of the mean and of the median forecast sits beside the quantile contrasts** (the audit
  recomputed the mean forecast, and the scorer prints the median). TA minus R2: CRPS +0.0012, MAE of
  the median -0.0006 [-0.1115, +0.1187] at 99.82%, MAE of the mean forecast -0.0118, each under 10%
  of its interval's half-width. PB minus R2: CRPS +0.0001, MAE of the median +0.0010, MAE of the
  mean forecast -0.0038, all inside their intervals. PA minus R2: CRPS +0.0115, MAE of the median
  +0.0320, MAE of the mean forecast -0.056, so lifting the whole forecast helps the mean forecast
  and hurts the median.
- **Seven audit triggers were checked, and four fired (triggers 1, 2, 3, and 5).** The Opus results audit
  (`results_audit_opus.md`) re-derived the contrasts from the stored per-seed tables and found no
  wrong contrast.
    - **Trigger 1 (a control fails) fired for arm F only.** The margins, the smoke known answer, the
      blocks control (R2's failing farm-days fall in 12 of 18 blocks), and K5 pass. Arm F's
      estimator failed bars 1, 3, 4, and 5, so arm F was not trained and its line is `inconclusive`.
    - **Trigger 2 (a result contradicts its prediction) fired: the predicted `partly supported`
      became `not supported`.** The frozen standard deviation of one 30-seed forecast in CRPS is
      0.00513 points. Two independent 30-seed forecasts differ with a standard deviation of 0.0073,
      so a 99.82% half-width is about 3.12 x 0.0073 = 0.0226, above +0.02, and TA needed a point
      estimate below about -0.003 to pass. The plan's author could have computed this before the
      fits. PB passes because it reuses R2's networks. Independently, TA's B interval reaches +0.23.
      The lines of TA and PB differ through retraining noise and a 0.31-point margin on one interval
      end, not because the margin harms the forecast.
    - **Trigger 3 (the quantile-score contrast and the mean-or-median-error contrast point in
      different directions) fired formally on K1, at noise level,** as the second bullet shows.
    - **Trigger 4 (leaving one site out flips a contrast) did not fire:** leaving out each farm
      keeps TA minus R2 in B between -3.47 and -5.40 points and in CRPS between +0.0004 and +0.0018.
      Leaving out each block keeps B negative, but one block (origins in the second half of April)
      holds 16 of R2's 31 failing farm-days and none of TA's, so it holds 16 of the 21 farm-days
      that TA removes. Without it, TA minus R2 in B is -1.18 [-4.00, +0.77] (K1-L) against -4.40,
      and PB minus R2 is -0.95 against -4.19. About three-quarters of the gain sits in one
      fortnight.
    - **Trigger 5 (a nested arm beats the arm that contains it, or a control moves the score) fired
      formally without a method fault:** arm E, nested in D with no spread, beats D in CRPS by
      -0.0064 [-0.0474, +0.0320], which is noise, while D beats E in B by 6.71 [+0.71, +13.68]. The
      no-fit controls behave as they should (PB minus R2 in q01 pinball loss: exactly 0; E minus PE
      in CRPS: +0.0006 [-0.0005, +0.0019]).
    - **Trigger 6 (a headline interval is twice or half as wide as a sister experiment's) did not
      fire.**
    - **Trigger 7 (a later design depends on an unreplicated result) applies to any adoption of
      PB:** the gain rests on part 1's 477 farm-days and is not replicated.
- **Arms D and E learn a yield scale, not a capacity.** At one farm the learned location sits at the
  -10% bound in 20 of 20 seeds at refits 2 and 3, in both arms. Arm E's cap there is 0.905 of
  `capacity_before` and observed peaks exceed it. E's B (10.48%) is higher than R2's, within noise
  (E minus R2: +3.77 [-5.81, +12.33]), and higher than PA's by 9.43 [+3.23, +15.47]. D's gain over
  R2 in B (-2.94) comes from its moved cap (D minus PD: -4.40 [-15.26, +0.43]) and not from its
  per-farm scale. The synthetic-farm check passed for both arms, which shows only that the code
  moves the scale with the stated capacity.
- **The believability gain comes from the higher cap and not from a wider spread (post hoc).** The
  mean daily q99 peak over the 477 farm-days rises from 89.53% of stored capacity (R2) to 90.69%
  (TA) and 90.62% (PB), against 91.77% for PA and a mean observed peak of 76.53%. The audit finds
  the q99-minus-q50 gap on clear-forecast rows widens by only 0.27 points (TA) and 0.24 points (PB),
  from 15.14 for R2.
- **The capacity estimator is uncalibrated and inactive at 5 of 6 farms.** Only one farm saturates
  at the known-answer threshold, so only that farm was tested. The estimator has five bars.
    - **Bar 1 (recall)** needs an 8% planted step found within 15 update days at least 80% of the
      time at 3 or more farms. The estimator found 97.2% at the one tested farm, and the bar fails
      because 3 farms are needed.
    - **Bar 2 (false steps)** needs at most 1 false step a year. The estimator made 0.07, and the
      bar passes.
    - **Bar 3 (coverage of planted truth)** needs the 90% level interval to cover planted truth on
      85% to 95% of update days. Coverage was 74.2% (93.9% in the winter hold), so the bar fails.
    - **Bar 4 (real controls)** needs the estimator to find the fall that experiment 618 dated and
      no step larger than 4% where experiment 618 found none. The fall was not found, because the
      farm where it happened never saturates at the known-answer threshold, and the estimator could
      run at only one of the three negative-control farms, where its largest change was 10.2%, above
      the 4% limit. The bar fails.
    - **Bar 5 (out-of-sample coverage)** needs the 90% predictive interval to cover 80% to 97% of
      update days. Coverage was 73.0% on 37 update days, so the bar fails.
    - **The two gates:** the anchor gate (the share of update days whose observed peak exceeds the
      estimator's cap must not exceed R2's by more than 1 point pooled, or 5 points at any farm)
      passed, and the activity gate (at least 3 active farms and at least 20% of headline rows away
      from the fallback) failed, with 1 active farm and 15.0% of rows.
    - **The capacity deliverable for NGED (private) therefore cannot give a calibrated capacity now
      for any farm.**
- **Disclosures.**
    - **Scorer:** the first scoring run crashed on its fit-history file patterns. The session
      corrected the patterns and checked the change itself, with no separate reviewer.
    - **Part 1's quantiles:** part 1's quantile calculation mis-places the quantiles of narrow
      mixture components by up to 0.017 of capacity. This experiment's own quadrature module fixes
      that, so part 1's arm C quantiles carry the error.
    - **Missing print:** the plan said to print the smallest fitted component standard deviation,
      and it was not recorded for arms C, D, and E.
    - **Arm C's spread** is not identified at one farm (two starting spreads end more than 0.01
      apart). Eleven farm-months qualify as real-loss months, and no arm F contrast was run.
    - **CAMS extension:** the stored capacity tables end 3 days after the 15-minute file's last day,
      which shows that the extension past the file was not run.
    - **Look-ahead rule:** the score report prints no assertion of the origin rule, and the code
      reviews checked it in the code.
    - **Fit tables:** the fit tables, `gates.json`, and `identifiability/` use the dataset's site
      keys, which differ from the published labels at 5 of 6 farms, so no per-farm number from them
      is quoted.
- **Reviews.** Two plan reviews (one by Fable, one by Opus) changed the plan before any fit. Seven
  Opus code reviews followed, then one Opus results audit. Each finding was verified against the
  code and fixed, or rejected with its reason in the review files.

## Lessons for later experiments

**A harm guard narrower than the seed noise cannot be passed by a retrained arm.** A guard of +0.02
points on a 99.82% interval needs a CRPS point estimate below about -0.003, because the seed noise
alone gives a half-width of about 0.0226. Reuse the control's networks (as PB does), use more seeds,
or set the limit from the noise before the fits.

**Adopt the raised cap, not the retraining, once it is confirmed.** TA and PB are equivalent within
margins of 0.029 CRPS points and 1.73 B points, PB needs one number per farm and refit, and PB's
CRPS is unchanged. The confirmation needs forecast target times from 2026-07-01, because the gain is
not independent evidence and about three-quarters of it sits in one spring fortnight, so it also
needs a second spring.

**Do not give the neural network a learned per-farm scale from the pooled loss.** The neural network
has no farm input, so each farm's scale measures yield against it and binds at the limit at one
farm. A learned capacity spread (arm C) ties the raised cap in B and needs a quadrature step, so it
is not worth adopting on this evidence.

**Test a capacity estimator on more than one farm before training on it.** Only one farm saturated
at the frozen threshold, so the estimator's bars failed and its deliverable is uncalibrated. The
approach needs farms whose PV system is driven to its maximum output on enough clear days.

**What the next experiment should answer.** Does a cap of 1.025 times `capacity_before` keep its
believability gain and its unchanged CRPS on forecast target times from 2026-07-01, and what cap
suits the farms whose output saturates? That experiment needs no refit, because PB uses stored
networks.

## Pre-registration

**The hypothesis, prediction, decision rule, benchmark, row set, and metrics sit in the front
matter, written before any fit.** The 28 deciding intervals are 99.82% (Bonferroni across the
family), from experiment 745's joint bootstrap of 2,000 seed draws and 40,000 resamples of 14-day
blocks of origins. For arms TA, C, D, and E the contrasts are the arm minus R2 in B, CRPS, q01
pinball loss, and T, plus the arm minus PA in CRPS. For arms PB and F they are the same four against
R2. Twenty-four of the 28 intervals ran, because arm F was not trained. The contrast labels are K1
(TA minus R2), K2 (TA minus PA), K3 (TA minus PB), K4 (PA minus R2), K5 (R2 minus PM30), K6 (E minus
D), KB1, KC1, KD1, and KE1 (PB, C, D, and E minus R2), and K1-L (K1 without one block).

| Contrast (arm minus R2) | B (points) | CRPS | q01 pinball | T | Verdict |
|---|---|---|---|---|---|
| TA (K1) | -4.40 [-14.99, +0.23] | +0.0012 [-0.0201, +0.0234] | +0.0004 [-0.0009, +0.0017] | -0.0022 [-0.0182, +0.0089] | not supported |
| PB (KB1) | -4.19 [-14.81, -0.08] | +0.0001 [-0.0004, +0.0006] | +0.0000 [-0.0000, +0.0000] | -0.0009 [-0.0099, +0.0037] | supported |
| C (KC1) | -4.82 [-15.36, +0.24] | -0.0028 [-0.0304, +0.0290] | +0.0001 [-0.0016, +0.0019] | +0.0017 [-0.0167, +0.0176] | not supported |
| D (KD1) | -2.94 [-14.80, +5.12] | -0.0083 [-0.0530, +0.0432] | +0.0006 [-0.0020, +0.0035] | -0.0113 [-0.0395, +0.0393] | not supported |
| E (KE1) | +3.77 [-5.81, +12.33] | -0.0147 [-0.0651, +0.0422] | -0.0001 [-0.0022, +0.0018] | -0.0008 [-0.0341, +0.0464] | not supported |
| F | not trained | | | | inconclusive |

**Other contrasts.** TA minus PA in CRPS (K2): -0.0103 [-0.0455, +0.0175]. TA minus PB at 95% (K3):
CRPS +0.0011 [-0.0099, +0.0127] against a margin of 0.0290, and B -0.21 [-1.29, +0.56] against a
margin of 1.73. PA minus R2 in B (K4): -5.45 [-16.24, -0.90]. E minus D in B (K6): +6.71 [+0.71,
+13.68].

**The harm guard of an arm passes when five conditions hold.** The upper end of the arm minus R2 in
CRPS is below +0.02, and its lower end is not above zero. The upper end in q01 pinball loss is below
+0.05. The upper end in T is below 5% of R2's T. The arm's pooled share of rows above q99 is at
least 0.5%. No farm has a CRPS rise above +0.05 with a 95% interval wholly above zero. TA fails only
the first condition. C fails the first. D and E fail the first and the T condition.

**The verdict mapping, first match, for TA.** (a) A control fails: `inconclusive`. (b) The lower end
of K1-B is above zero, or the lower end of K1-CRPS is above +0.02: `refuted`. (c) The upper end of
K1-B is below zero, the guard passes, and the upper end of K2-CRPS is below zero: `supported`. (d)
The upper end of K1-B is below zero and the guard passes: `partly supported`. (e) Every other case:
`not supported`. Arm PB uses (b), then (c) with PB's guard, else `not supported`. Arm F's line is
`inconclusive` if the estimator fails any of its five bars or the anchor gate (a), or `inconclusive
(inactive)` if the activity gate fails (b). The front matter states the full rule.

**The predictions of the plan.** Held: R2 reproduces PM30 within tolerance (1); R2's B is 5% to 8%
(2); TA's B is 2% to 4%; TA minus R2 in CRPS, T, and MAE of the median are in the predicted ranges
(4, 5, 6); TA minus PA is in its range (7); TA and PB are equivalent and PB is `supported` (8); arm
D passes the synthetic-farm check, differs from 1 by more than 3% at two or more farms, and D minus
PD in B includes zero (11); arm E's scale matches arm D's within 1% at five of six farms at each
refit, and its line matches D's (12). Failed: the interval of TA minus R2 in B does not lie wholly
below zero (3, its upper end is +0.23); the verdict `partly supported` became `not supported` (9);
arm C's spread ends below 0.02 at three farms, not five or more (10); arm F's estimator fails four
bars (13). Not testable: arm F's capacity at the latest refit (14).

**Post hoc.** The mean daily q99 peak, the q99-minus-q50 widening, the mean-forecast errors, the
leave-one-farm-out ranges, the three-quarters share of one block, and the reading that a retrained
arm cannot meet the guard are post hoc. The leave-one-block-out contrast (K1-L) was named in the
plan, outside the family.

## Method

- **Architecture, the headline arm PB.** Solar neural network PLP (physics-lite power) of
  [experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), with the
  inputs of [experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)'s
  arm PM, under production's smooth interpolation of the weather, as the standing rule requires. The
  neural network has 18 inputs: the member mean and standard deviation of shortwave radiation, air
  temperature, 10 m wind speed, the physics-lite power, and the Faiman cell temperature, the
  ensemble means of relative humidity, longwave radiation, precipitation, and surface pressure, the
  sun's elevation, the sine and cosine of its azimuth, and the lead from the 00 UTC run. It has two
  hidden layers of 64 GELU units and a 3-component Gaussian mixture over the residual of the target
  from the physics-lite power. The 11 quantiles are read by 40 bisection steps, clamped to the cap,
  and sorted. The neural network has no farm input, and the six farms are pooled.
- **Arm PB's cap.** PB runs R2's stored neural networks in prediction only, through part 1's
  `e00775_predict.predict_capped`, with the cap set to 1.025 instead of 1.0 at every row.
- **No leakage from the forecast origin.** Every weather value comes from the 00 UTC run of the
  European Centre for Medium-Range Weather Forecasts ensemble (ENS) on the origin's day, which is
  available three hours before the 12:00 UTC origin. `capacity_before` reads data from before the
  refit only.
- **Training regime of R2 and PB.** Six farms pooled, ENS runs from 2024-04-01, refits on
  2025-11-01, 2026-02-01, and 2026-05-01. Half-hours before the day before the refit train the
  neural network, and the last 61 days serve as the stopping window. The target is cleaned power
  divided by `capacity_before`, on half-hours with the sun above the horizon at their midpoint.
  AdamW at a learning rate of 0.002, a batch of 2,048, a weight decay of 0.0001, 20 epochs, and the
  epoch with the lowest stopping-window negative log likelihood is kept. R2 fits 30 seeds (100 to
  129) at 3 refits. The fit script is a copy of experiment 745's `e00745_solar_fit.py` run at a
  margin of 1.0, and all fitted arms ran under one set of locked dependencies in one week. R2's
  per-seed tables are not bit for bit identical to PM30's, as predicted, because the dependency
  upgrade of 2026-12-08 moved `torch` from 2.14.1 to 2.15.0.
- **Time spent.** The 372 fit processes (360 main fits and 12 check fits) took 4.78
  GPU-process-hours, summed over the processes, against a stop line of 15.0. The processes ran
  concurrently, so the four GPU phases took less wall time (10,292 seconds, 2.9 hours). The logged
  CPU phases took 1,261 seconds of wall time, and the scoring and export time is not in the log. The
  first run of the `predict_pb` phase did not start, because its review marker named a file hash
  that had since changed. The review gate refused it, no number came from it, and the phase ran
  about 53 minutes later.
- **Measurement.** The headline rows are part 1's, read from its stored tables: 434,600 daylight
  half-hours at the six farms with valid time from 2025-11-01 to before 2026-07-01, at leads of 0 to
  14 days. The clear-forecast day-ahead farm-days are the 477 farm-days on which the ensemble-mean
  clear-sky index is at least 0.75 at a lead of 12 to 36 hours and at least 90% of the daylight
  half-hours are observed. Scores are against cleaned power divided by the stored effective
  capacity, for the seed-averaged forecast. Each contrast pairs an arm with R2 on the same seeds,
  and the intervals come from experiment 745's joint bootstrap, centred on the point estimate.
  Climatology is scored as in experiment 745. The normalised MAE of the median is reported beside
  every metric.
- **Differences, arm TA.** The training target is divided by 1.025 times `capacity_before` (part 1's
  margin, asserted equal to 1.025 at all three refits), the mixture's centre is unchanged, and the
  clamped quantiles are multiplied back to megawatts. Seed s starts from the same weights and batch
  order as R2's seed s, with 30 seeds (100 to 129).
- **Differences, arm PA.** Every quantile of every R2 table is multiplied by 1.025, which is part
  1's arm A on the control refit. There is no fit.
- **Differences, arms C, D, and E.** The farm's power as a fraction of `capacity_before` is y = S
  times Z, where Z follows the mixture and log S is normal with a per-farm location and spread. The
  loss is the negative log likelihood of y with S integrated out by 21-node Gauss-Hermite
  quadrature. The quantiles come from this experiment's own quadrature module, which integrates
  narrow components over Z and wide components over log S. Arm C learns the spread with a fixed
  location of 0, arm D learns the location (bounded to +-10% by a tanh, with a normal prior of
  standard deviation 0.05) and the spread, and arm E learns the location only, with no spread. The
  capacity parameters carry no weight decay, and each refit warm-starts its location from the
  earlier refit's stored epoch. Each arm fits 20 seeds (100 to 119) at 3 refits.
- **Differences, arm F.** The estimator reads cleaned power and 15-minute irradiance from the
  Copernicus Atmosphere Monitoring Service at update days at least 3 days before the origin, finds
  the change-point level of experiment 618's `fit_levels` with a penalty of 8 and a widening factor
  of 2.0, and was gated by five bars on a known-answer test. It was not trained.
- **Decision rule and vetoes.** The mapping in "Pre-registration" gives each verdict. No arm
  parameter, threshold, or slice changed after the first score.

## Files

- `ml-experiments/00777-solar-effective-capacity-part-2-training-rule/e00777_common.py`: the paths,
  arms, seeds, refits, the margin check, the review-marker check, the GPU ledger helper, and the
  failure record.
- `e00777_fit.py`: the fit driver for arms R2, TA, C, D, E, and F, which writes per-seed tables,
  loss histories, learned parameters, and neural network states to the data folder.
- `e00777_quadrature.py`: the quadrature loss and the per-row quantiles, with their grid
  known-answer test.
- `e00777_predict_pb.py`: arm PB's prediction-only run of R2's stored networks.
- `e00777_identifiability.py`: the synthetic-farm check of arms D and E and the two-start check of
  arm C.
- `e00777_capacity.py` and `e00777_capacity_known_answer.py`: arm F's saturation fits, update days,
  change-point estimates, gates, and known-answer test, importing experiment 618's `fit_levels`.
- `e00777_tolerances.py`, `e00777_reproduce.py`, and `e00777_ledger.py`: the frozen tolerances, R2's
  reproduction of PM30, and the GPU-hours ledger.
- `e00777_phases.sh`: runs the phases behind their review markers, with memory caps and the time
  log.
- `analysis/e00777_export.py`, `analysis/e00777_score.py`, `analysis/e00777_charts.py`, and
  `analysis/e00777_analysis_common.py`: the served forecasts, the controls, the bootstrap, every
  verdict line, the printed report, and Figures 1 to 6. Figures 7 and 8 stay private.
- `ml-experiments/00777-solar-effective-capacity-part-2-training-rule/code_review_opus.md` to
  `code_review_opus_round7.md`, `plan_review_fable.md`, `plan_review_opus.md`, and
  `results_audit_opus.md`: the review files.
- `data/ml-experiments/00777-solar-effective-capacity-part-2-training-rule/` (private; written by
  this experiment): `fits/<arm>/` (per-seed quantile tables and loss histories), `models/`,
  `served/`, `scores/` (`verdict.json`, `contrasts.parquet`, `measures.json`, `slices.parquet`,
  `farm_days.parquet`, `capacity_parameters.parquet`, `real_loss_months.parquet`, and
  `score_report.txt`), `capacity/` (the NGED deliverable, `gates.json`, and the known-answer
  tables), `identifiability/`, `checks/reproduce.json`, `charts/`, `gpu_ledger.csv`, and
  `time_log.csv`.
- Read, not written: experiment 745's `solar_inputs/PM/` and `fits/PM30/` ([experiment
  745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)); part 1's
  `parameters.parquet`, `scores/base_rows.parquet`, `scores/farm_days.parquet`, and private labels
  ([experiment 775](../00775-solar-effective-capacity-part-1/result.md)); the shared backtest
  folder's `series_capacity.parquet`; and the 15-minute CAMS file of [experiment
  744](../00744-ens-half-hourly-interpolation-against-observed-weather/result.md). Experiment 618's
  [change-point code](../00618-solar-effective-capacity-sunny-rows-and-known-answer-test/result.md)
  and experiment 742's training loop are imported unedited ([experiment
  742](../00742-solar-backtest-with-interpolated-cloudiness/result.md)).
