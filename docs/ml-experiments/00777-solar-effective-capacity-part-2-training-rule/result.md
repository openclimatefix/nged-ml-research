---
id: "00777"
slug: solar-effective-capacity-part-2-training-rule
title: >-
  Does training the solar neural network against a capacity 2.5% above its effective capacity,
  against a capacity with a learned spread or location, or against a capacity that is re-estimated
  from clear, saturating days, make the clear-day forecast more believable without making the
  forecast worse?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - calibration-and-uncertainty
status: planned
kind: other
size: >-
  Anything else. (1) Stores up to 360 network state files, their per-seed quantile tables and loss
  histories, the served forecasts of eight arms, a daily capacity estimate per farm with its 90%
  interval, and printed reports, in the data folder only. (2) More than one design would test the
  hypothesis: the margin can enter training through the target alone (chosen, because a production
  capacity change would do the same) or through the target and the mixture's centre, and a capacity
  can be uncertain with a learned spread (arm C), a learned location and spread (arm D), a learned
  location only (arm E), or a location and spread read from a causal estimator that updates only on
  clear, saturating days (arm F); arms D, E, and F are firm by maintainer decision on 2026-12-09.
  (3) Spans code from experiments 618, 666, 742, 745, and 775, whose functions this folder imports
  unedited, and whose callers are listed in those experiments' Files sections. (4) Touches no
  serving path and no degradation rule. (5) Changes no contract. Reviews, by fresh agents, by
  maintainer order on 2026-12-09: a Fable plan review; an Opus agent writes the code; an Opus code
  review of the new scripts before the smoke test; an Opus read-only `git diff` verdict on the
  reused code; a Sonnet review of the write-up against the printed report; and a Sonnet prose
  review.
hypothesis: >-
  The six metered solar farms' served forecast looks more believable on days the weather forecast
  expects to be clear when solar network PLP is retrained with the training target divided by 1.025
  times the effective capacity (arm TA), instead of the effective capacity itself (the control refit
  R2): the share of forecast-clear day-ahead farm-days on which the observed daily peak beats the
  forecast's largest 99% quantile (q99) of the day falls. Arm TA does not raise the overall daylight
  continuous ranked probability score (CRPS) by 0.02 points of capacity or more. Arm TA also has a
  lower overall daylight CRPS than the same 1.025 margin applied after the fact, by multiplying every
  quantile of the control refit by 1.025 (arm PA), because training with the margin leaves the
  median where the data put it while the after-the-fact margin lifts the median by 2.5%. Four
  further arms treat the capacity as uncertain inside training, with the capacity integrated out of
  the training loss or used as a learned scale: arm C learns a per-farm spread around
  `capacity_before`, arm D learns a per-farm location and spread, arm E learns a per-farm location
  only, and arm F reads a location and spread for every forecast origin from a causal capacity
  estimator. Arms C, D, and E are judged against R2 and PA by the same rule as arm TA. Arm F is
  judged by a harm rule only: it must not raise the CRPS and must not make the clear-day forecast
  less believable.
prediction: >-
  Written before any fit of this experiment. On the headline rows, with intervals from the joint
  resampling of seeds and 14-day blocks of origins: (1) the control refit R2 does not reproduce
  experiment 745's stored PM30 per-seed quantiles bit for bit, because the dependency upgrade of
  2026-12-08 moved `torch` from 2.14.1 to 2.15.0 and the CUDA libraries from 13.0 to 13.2, but R2's
  served daylight CRPS is within 0.01 points of PM30's 3.1032; (2) R2's believability share is 5% to
  8%, near part 1's 6.7%; (3) arm TA's believability share is 2% to 4%, and the interval of TA minus
  R2 lies wholly below zero; (4) TA minus R2 in overall daylight CRPS is between -0.002 and +0.004
  points, and the upper end of its interval is below +0.02; (5) TA minus R2 in the upper-tail
  pinball loss T is between -0.008 and +0.002 points; (6) TA's normalised mean absolute error (MAE)
  of the median differs from R2's by less than 0.05 points, against part 1's +0.0344 for the
  after-the-fact margin; (7) TA minus PA in overall daylight CRPS is between -0.015 and -0.005
  points, but the interval includes zero, because part 1's interval for the same margin against the
  unchanged forecast was 0.045 points wide; (8) TA is within 0.003 points of CRPS and 1.5 points of
  believability share of arm PB, the control refit's networks run again with their cap raised from
  1.0 to 1.025, because dividing the target by 1.025 is close to a change of unit that the network
  can absorb, so the training adds little beyond the raised cap; (9) the predicted verdict is
  `partly supported`; (10) arm C's learned spread ends below 0.02 in log units at five or more of
  the six farms, arm C's T is within 0.005 points of R2's, and arm C's verdict line is `not
  supported`; (11) the synthetic-farm identifiability check passes for arm D, arm D learns a
  location within ±3% of `capacity_before` at five or more of the six farms, its believability share
  lies between R2's and arm TA's, and its verdict line is `not supported` or `partly supported`; (12)
  arm E's location matches arm D's within 1% at five or more farms, and arm E's verdict line matches
  arm D's; (13) arm F's capacity estimator passes its known-answer test (an 8% planted step found
  at least 80% of the time at four or more farms, at most 1 false step a year, and pooled 90%
  interval coverage of 85% to 95%), F minus R2 in CRPS lies between -0.01 and +0.01 points with an
  upper end below +0.02, F minus R2 in the believability share lies between -1.5 and +1.5 points,
  and arm F's verdict line is `supported` (no harm) without a gain; (14) arm F's estimate differs
  from `capacity_before` by 3% or more at no more than two farms at the latest refit.
decision_rule: >-
  Headline rows are experiment 745's and part 1's: the 434,600 daylight half-hours (sun above the
  horizon at the half-hour's midpoint) at the six farms with valid time from 2025-11-01 to before
  2026-07-01, at leads of 0 to 14 days, from refits on 2025-11-01, 2026-02-01, and 2026-05-01. B is
  the believability share on the 477 forecast-clear day-ahead farm-days that part 1 defined; T is
  the mean of the q95 and q99 pinball losses on the rows of those farm-days; CRPS is the 11-level
  daylight CRPS on all headline rows; all scores are of the served (seed-averaged) forecast, in
  points of the stored effective capacity. Twenty-four deciding intervals form the Bonferroni
  family, so every interval is 99.79% (1 - 0.05/24), from 30,000 joint resamples of the seeds (the
  same drawn seeds for every arm) and of 14-day blocks of origins, as experiment 745 resampled: for
  each of arms TA, C, D, and E, the arm minus R2 in B, CRPS, the q01 pinball loss, and T, and the arm
  minus PA in CRPS (20 intervals); and for arm F, F minus R2 in B, CRPS, the q01 pinball loss, and T
  (4 intervals). The family stays at 24 if an arm does not fit. For arm TA these are K1-B,
  K1-CRPS, K1-q01, K1-T, and K2-CRPS. The harm guard passes when the upper end of K1-CRPS is below
  +0.02 points, the upper end of K1-q01 is below +0.05 points, the upper end of K1-T is below +5% of
  R2's T, and TA's pooled share of headline rows above q99 is at least 0.5%. Verdict, first match:
  (a) a control fails (R2's served daylight CRPS differs from PM30's 3.1032 by more than 0.01
  points, any part-1 margin is not 1.025, the fit script at a margin of 1.0 does not reproduce the
  default path on the smoke test to 1e-6, or fewer than 8 blocks hold a forecast-clear day-ahead
  farm-day): `inconclusive`, and the run stops; (b) the lower end of K1-B is above zero, or the
  lower end of K1-CRPS is above +0.02: `refuted`; (c) the upper end of K1-B is below zero, the harm
  guard passes, and the upper end of K2-CRPS is below zero: `supported`; (d) the upper end of K1-B
  is below zero and the harm guard passes, but the upper end of K2-CRPS is not below zero: `partly
  supported`; (e) every other case: `not supported`. Part 1's believability bar (a pooled share at
  or below 5% and no farm with at least 10 farm-days above 10%) is printed for every arm and decides
  nothing. Arms C, D, and E each get their own verdict line by the same mapping, with the arm in
  place of TA. Arm D fits only if it passes the synthetic-farm identifiability check, and otherwise
  its verdict line is `inconclusive`. Arm F's verdict line, first match: (a) its capacity
  estimator fails the known-answer test: `inconclusive`, and arm F is not fitted; (b) the lower end
  of F minus R2 in B is above zero, or the lower end of F minus R2 in CRPS is above +0.02:
  `refuted`; (c) the harm guard passes with arm F in place of TA, and the upper end of F minus R2 in
  B is below +2.0 points: `supported`, read as "does no harm"; (d) every other case: `not
  supported`. The verdict on the hypothesis stays arm TA's. No arm parameter, threshold, slice, or
  example day changes after the first score; a change after it is post hoc.
benchmark: >-
  R2, the control refit (experiment 745's PM30 recipe, seeds 100 to 129, run through this
  experiment's fit script at a margin of 1.0), as the paired reference of K1 and of every capacity
  arm; PA, part 1's arm A rule (every per-seed quantile of R2 times 1.025) as the paired reference of
  K2; experiment 745's stored PM30 per-seed tables as the reproduction control of R2; part 1's served
  R0 and arm A on PM30 (descriptive); and the climatology row as experiment 745's scorer builds it.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  The believability share B (forecast-clear day-ahead farm-days whose observed daily peak exceeds
  the day's largest q99); the upper-tail pinball loss T (mean of q95 and q99 pinball) on the rows of
  those farm-days; daylight CRPS (11 levels) and the normalised MAE of the median on all headline
  rows, in points of the stored effective capacity; q01, q05, q95, and q99 coverage and pinball loss
  on all headline rows and on the forecast-clear rows; shares above q99 and below q01; the
  clip-binding share; the share of farm-days whose observed peak beats the q99 peak by more than 2
  points of capacity; by lead band (days 1, 2-3, 4-7, 8-14), by calendar month, by farm, and on
  forecast-clear and forecast-cloudy slices. For arm F's capacity estimator: recall, false steps a
  year, step-size error, detection lag, and 90% interval coverage on planted capacity changes.
---
**Status: planned.** We ask whether the solar forecasts of six solar farms look more believable on
clear days when the small neural network behind them is retrained with a different idea of each
farm's capacity. The capacity figure is a high percentile of the farm's earlier output, the network
forecasts output as a fraction of that figure, and the forecast cannot go above the figure. On about
1 clear-forecast day in 15, a farm's observed peak beats the highest limit the forecast gives for
that day, the limit that output should stay below on 99 half-hours in 100. The first part of this
series, [experiment 775](../00775-solar-effective-capacity-part-1/result.md), raised that limit
after the fact by multiplying the whole stored forecast by 1.025. The clear-day misses fell from
6.7% of days to 1.0%, but the margin also lifted the forecast's middle value by 2.5%, so the
whole-year error rose by an amount the data could not tell from zero. This experiment retrains the
network five ways: with the 2.5% margin built in; with a capacity whose spread is learned; with a
capacity whose centre, or centre and spread, is learned; and with a capacity re-estimated through
time from the farm's output on clear days bright enough to drive the farm to its maximum output. It
compares each with a plain retraining and with the after-the-fact margin, on the same year of
backtest (forecasts replayed for past dates).

**The experiment has three aims, set by the maintainer on 2026-12-09, in this order.**

1. **Do not hurt forecast skill, measured by the CRPS.** Every arm must pass a harm guard on the
   whole-year CRPS, the low tail, and the upper tail.
2. **Make the forecast look more believable to a human.** A forecast whose observed power often
   exceeds its q99 is hard to trust, so the share of clear-forecast days on which the observed peak
   beats the q99 should fall, and must not rise.
3. **Optionally, give NGED an estimated effective capacity for each farm through time, as a
   distribution, and especially the capacity now.** A capacity with a median and a 90% interval at
   the latest forecast origin would help NGED forecast exceedances of a farm's capacity. Arm F's
   capacity estimator produces it as a by-product.

**The maintainer made seven decisions on 2026-12-09, and this plan follows each.**

- **Arm E (learned location only) is firm.** It no longer waits for approval.
- **Arm D is firm, on four conditions.** It learns its location afresh at each refit, warm-started
  from the previous refit's value, bounded to ±10%, with a normal prior of standard deviation 0.05.
  A synthetic-farm identifiability check runs first, and arm D fits only if it passes. Arm C is
  unchanged.
- **Arm F is firm.** It is a time-varying effective capacity that tracks panel degradation, strings
  taken offline, and commissioning in stages, on a scale of days to weeks. The capacity updates only
  on days that are forecast-clear and on which the CAMS irradiance is comfortably above the
  irradiance that saturates the farm's PV system, and it is held constant on every other day.
- **The bar for arm F is no harm, not a gain.** Arm F must not raise the CRPS and must not make the
  forecast less believable. Months with a real loss of capacity are reported separately.
- **Arm F's capacity series is a deliverable for NGED,** as a distribution through recent history
  and at the latest forecast origin, checked by a known-answer test with planted capacity steps.
- **The stop line stays at 6.0 GPU-process-hours unless the plan shows that the arms cannot fit
  under it.** "Compute, memory, and the stop line" shows that they may not, and flags the choice.
- **A fresh Fable agent reviews this plan, an Opus agent writes the code, and a fresh Opus agent
  reviews the code.**

**Part 2 runs by maintainer decision on 2026-12-09, against the gate that part 1's plan set.** The
part 1 plan said part 2 runs only on a verdict of `supported` or `partly supported`, and part 1's
verdict is `not supported`. The maintainer reads part 1 as no statistically significant change in
the whole-year error together with a clear gain in how believable the clear-day forecast looks: the
2.5% margin cut the share of clear-forecast farm-days on which a farm's peak beat the q99 from 6.7%
to 1.0%, with a change in the daylight CRPS of +0.0114 [-0.0098, +0.0348] points of capacity. The
maintainer's rule is that the forecasts must look believable to experts and that skill must not be
compromised, so this experiment's decision rule puts believability first and the whole-year error
second, as a harm guard. Part 1's gain test on the upper-tail loss T, which part 1 failed, is kept
here as a guard on T, not as the test of a gain.

**The sketch's caveat in part 1 does not apply, because the cap binds on 69% of the failing
farm-days.** Part 1's sketch of part 2 said that if the cap bound on fewer than 20% of the farm-days
on which the observed peak beat the q99, part 2 should target the shape of the clear-day tail
instead of the capacity. Part 1 found the served q99 at 99.5% or more of the cap at the forecast's
peak half-hour on 22 of the 32 failing farm-days of the headline file (68.8%), and that share is a
lower bound, because the seed average sits below the cap where only some seeds reach it. Two other
findings of part 1 limit what this experiment can show. The misses are small: on 27 of the 32
failing farm-days the observed peak beats the q99 by less than 2 points of capacity. And the stored
share's 95% interval, 2.5% to 13.2%, includes the 5% that a calibrated forecast with correlated
errors at the clear-day plateau would show, so part 1 could not say that the stored forecast is
wrong on clear days.

## The plan

### The question and why it is open

**Training with the margin may keep the believability gain of the after-the-fact margin without
lifting the median.** Multiplying a stored forecast by 1.025 raises every quantile, the median
included, by 2.5%, and part 1 measured the median's rise at 0.77 points of capacity on average and
the q95 pinball loss on clear days rising by 0.0107 points. A network trained on the target divided
by 1.025 times `capacity_before` (the 99.9th percentile of the farm's cleaned power over the 730
days before the refit) learns its median in the new unit, so the median in megawatts stays where the
data put it, and only the cap at 1.0 of the new unit moves up by 2.5% in megawatts.

**Dividing the target by 1.025 is close to a change of unit, so the training may add little beyond
the raised cap.** The network's output is a three-component Gaussian mixture over the residual of
the target from the farm's physics-lite power `pl_mean`, which is not scaled by capacity. A network
can absorb a change of the target's unit by shifting the residual by about -2.4% of the target and
narrowing the mixture by the same factor, so the trained forecast should be close to the control's
mixture with its cap raised from 1.0 to 1.025. Arm PB tests that reading directly, and costs no fit:
arm PB reruns the control refit's networks with a cap of 1.025. If arm TA and arm PB agree, a port
needs no retraining, only a raised cap. Part 1's arm B raised the cap to each farm's largest earlier
daily output, which was 1.000 to 1.008 times `capacity_before` at five of the six farms, so part 1
did not test a uniform raised cap of 1.025.

**A capacity that follows the farm through time may fix a cap that is wrong for a while, but the
earlier evidence says it rarely helps the score.** `capacity_before` is fixed for three months at a
time and reads two years of output, so a farm that loses strings, or gains a commissioning stage,
keeps the old cap until the next refit and for longer. [Experiment
618](../00618-solar-effective-capacity-sunny-rows-and-known-answer-test/result.md) found a 12.6%
fall at one farm and a dip at another from very sunny days alone. Three earlier results found no
forecast gain from a moving capacity: [experiment
464](../00464-solar-efficiency-history-stage-0-post-hoc-scaling/result.md) found that scaling the
stored solar forecasts by each farm's recent efficiency lowered the score at no farm; [experiment
26](../00026-capacity-features-solar-wind/result.md) found a 28-day capacity feature inconclusive;
and the [effective-capacity study](../../studies/forecasts/effective-capacity.md) found that a
daily Kalman filter raised the day-ahead error by 0.255 points [+0.004, +0.563], and by +0.841
points [+0.032, +1.604] from December to February. A hold-at-static detector (HYST) changed the
error by -0.081 points [-0.216, +0.015]. Arm F is therefore expected to do no harm rather than to
gain, and its bar is no harm.

### The arms

**Six arms are fitted (R2, TA, C, D, E, and F) and two are built from the control's networks
without a fit (PA and PB); arms C to F are defined in the next two sections.** Every fitted arm
follows experiment 745's PM30 recipe, which is production's methods: the 18 inputs of solar network
PLP built from the 00 UTC ECMWF ensemble (ENS) run of the origin's day, spread over half-hours by
production's interpolation, trained on the half-hours with the sun above the horizon at their
midpoint, with refits on 2025-11-01, 2026-02-01, and 2026-05-01. "Seed count", below, sets the
seeds of each arm.

- **R2 (control refit).** This experiment's fit script at a margin of 1.0, which trains on cleaned
  power divided by `capacity_before`, exactly as experiment 745's `e00745_solar_fit.py` does for
  PM30. R2 is refitted, rather than read from experiment 745's stored fits, so that R2 and every
  other fitted arm run through the same script, on the same device, under the same locked
  dependencies, in the same week. R2's per-seed tables are compared with PM30's stored per-seed
  tables as a reproduction control.
- **TA (the margin inside training).** The same script with the training target divided by m_r
  times `capacity_before`, where m_r is part 1's margin for refit r, read from part 1's private
  `parameters.parquet` and asserted equal to 1.025 at all three refits. The mixture's centre
  `pl_mean` is unchanged, as a production capacity change would leave the physics-lite input
  unchanged. The predicted quantiles are clamped to [0, 1] in the new unit and multiplied by m_r
  times `capacity_before` to give megawatts. Seed s of arm TA starts from the same weights and
  draws the same batch order as seed s of R2, so the two arms are paired seed by seed.
- **PA (the margin after the fact).** Every quantile of every per-seed table of R2 multiplied by
  m_r, which is part 1's arm A applied to the control refit. No fit.
- **PB (the raised cap after the fact).** R2's stored networks run in prediction only through
  `e00666_network.mixture_quantiles` with `ceiling` set to m_r (1.025) instead of 1.0, as part 1's
  arm B path does with a per-farm cap. No fit, CPU only.

### Arms with a learned uncertain capacity: C, D, and E

**Arms C, D, and E model the farm's power as a scaled draw from the network's mixture, and differ
only in which parameters of the scale they learn.** Each arm models the farm's power as a fraction
of `capacity_before`, y, as y = S times Z, where Z follows the network's mixture in units of the
farm's true capacity and log S is normal with a per-farm location lambda_f and spread sigma_f. The
training loss is the negative log likelihood of y, kept in the fixed units of `capacity_before`, so
that every arm's loss is comparable, and S is integrated out by the 21-node Gauss-Hermite
quadrature of part 1's arm C. The predicted quantiles are part 1's arm C quantiles: Z is clamped at
1.0 of the true capacity, the cap's atom is integrated exactly, and each quantile is found by 40
bisection steps. Scoring still divides megawatts by the stored effective capacity, as for every
other arm.

- **C (fixed location, learned spread).** lambda_f = 0, so the capacity's centre is
  `capacity_before`. sigma_f is learned per farm through a softplus, initialised at part 1's
  sigma_f,r (0.003 to 0.054 in log units).
- **D (learned location and learned spread; firm).** lambda_f and sigma_f are both learned per farm.
  lambda_f is bounded to ±10% by lambda_f = 0.1 tanh(raw), with a normal prior of standard
  deviation 0.05 centred on 0 added to the loss at every refit. sigma_f starts at part 1's value, as
  in arm C.
- **E (learned location only; firm).** lambda_f is learned as in arm D, with the same bound, prior,
  and warm start, and sigma_f is 0, so S is a learned per-farm scale with no spread, and the loss
  needs no quadrature.

**Each refit learns its own location, warm-started from the previous refit's value, so the location
never looks ahead.** A single lambda_f fitted jointly on the three refits' training rows would let
refit 1 read power from after its own refit date. At the first refit, lambda_f starts at 0. At
refits 2 and 3, seed s starts from seed s's final lambda_f at the refit before, which read only
power before that earlier refit. The prior stays centred on 0, so the warm start sets where the
optimiser begins and not where the prior pulls. The report prints each farm's lambda_f at each
refit, so the reader sees whether the location is stable.

**The location is weakly identified by the training loss, so a synthetic-farm check runs before
arm D fits.** The training target is not capped, so the network can rescale its mixture to offset
any lambda_f: the loss pins lambda_f only through the physics-lite centre `pl_mean`, which S
multiplies, and through the prior. The cap enters only at prediction, where lambda_f moves the cap
to exp(lambda_f) times `capacity_before`. The check fits arms D and E at the first refit, seeds 100
and 101, with two synthetic farms among the six: at one farm `capacity_before` is divided by 1.1,
so the farm's true capacity is 1.1 times the stated capacity (log 1.1 = +0.095), and at another it
is multiplied by 1.1 (log of 1/1.1 = -0.095). **The check passes for an arm when, at both seeds,
lambda_f ends between +0.045 and +0.10 at the first synthetic farm and between -0.10 and -0.045 at
the second**, which is at least half the true shift in the right direction. Arm D fits only if arm
D passes. Arm E is firm and fits whatever the check shows, and the write-up reports arm E's
locations as not identified if arm E fails the check.

**Part 1's evidence points away from a capacity spread, which the write-up will read beside arms C,
D, and E's results.** First, part 1's after-the-fact arm C raised T on the headline file by +0.0071
[-0.0026, +0.0135], and on the held-constant-weather file C30 and experiment 666's file with
intervals wholly above zero. Second, a loss that integrates a capacity factor out is fitted to the
same observed power as the control's loss, so the fitted predictive distribution differs from the
control's mainly through the cap, whose effect arm PB measures without a fit; a learned location
that the loss barely identifies adds little to that. Third, the quadrature inside the loss is new
training code with a new gradient path, which gets its own Opus review and the known-answer tests
in "Controls, known answers, and the smoke test".

### Arm F: a capacity re-estimated on clear, saturating days

**Arm F reads, for every forecast origin, a capacity distribution from a causal estimator, and uses
the distribution exactly as arm C uses its learned spread.** The estimator watches each farm's
output on days that are both forecast-clear and bright enough to drive the farm's PV system to its
maximum output. On such a day the farm's output sits on its plateau, so the plateau is a direct
reading of the farm's effective capacity that day. On every other day the estimate is held. The
design takes three lessons from the earlier evidence. The effective-capacity study's Kalman filter
raised winter error because its level followed a seasonal shape, 0.72 to 0.88 of each plant's
median in December, so arm F never updates on a winter day that does not saturate the farm. HYST,
which held the static capacity until a drop persisted, was the only estimator that stayed still
when nothing changed, so arm F uses experiment 618's change-point fit, which moved on at most 0.67
false steps a year. And experiment 618's raw interval covered the true level only 74% of the time,
so arm F's interval is widened by a factor chosen on a known-answer test, as experiment 618's
factor of 2.25 was.

#### Inputs, and the rule that keeps them to what was known at the forecast origin

**Arm F's capacity for a forecast made at origin O reads only data from days at least three days
before O's date.** The forecast origin is 12:00 UTC on the origin's day, as for every other arm. The
three-day gap covers the CAMS latency of 2 days before February 2026 and 1 day after, which the
[lag-features study](../../studies/forecasts/lag-features.md) recorded, plus one day of margin for
the cleaned power. The inputs are:

- **Cleaned power** of each farm, read through `studies.power.scan_power`, on update days d with d
  at most O's date minus 3 days.
- **15-minute CAMS irradiance** at each farm (global horizontal irradiance and its clear-sky value),
  from experiment 744's validated file, which covers 2019-09-01 to 2026-06-30, averaged to
  half-hours. The 15-minute product follows the maintainer's rule of 2026-12-04 for all CAMS work.
- **The forecast clear-sky index K_ens** of each update day d, from the 00 UTC ENS run of day d-1,
  as part 1 defines it. That run was available more than 3 days before O.
- **The saturation threshold of the refit that serves O**, derived only from data before that refit
  date, which is at or before O.

**The scorer asserts the origin rule row by row before any score is printed.** For every origin of
every forecast and every training row, the latest update day the estimate read is at most the
origin's date minus 3 days, and the threshold's source window ends before the refit date. A training
row of refit r uses the threshold of refit r, which reads data from after that training row's own
origin but before r. That use reads nothing after the refit, which every training rule allows, and
the write-up states it.

#### The saturation threshold, derived from data before each refit

**The threshold is the CAMS irradiance at which each farm's clear-sky output stops rising, found by
a hinge fit that this plan fixes before any refit.** For each farm and each refit r:

1. Take the half-hours in the 730 days before r with cleaned power present, a CAMS clear-sky index
   (global over clear-sky irradiance) of at least 0.9, and the sun at least 20 degrees up.
2. Bin those half-hours by CAMS global horizontal irradiance G in bins 25 W/m² wide from 100 W/m²,
   keep bins holding at least 30 half-hours, and take the 0.9 quantile of power over
   `capacity_before` in each bin.
3. Fit the hinge p = min(a times G, P) to the bin quantiles by least squares, with the knee searched
   on a 5 W/m² grid. The saturating irradiance is G_sat = P / a.
4. **The farm saturates at refit r** if at least 3 kept bins lie at or above 1.15 times G_sat, and
   the slope of a straight line fitted to those bins is below 10% of a. Otherwise the farm has no
   eligible day at refit r, and arm F uses `capacity_before` for that farm, with a spread of 1e-6,
   which makes arm F equal to arm C at zero spread for that farm.

**"Comfortably above" is pre-registered as at least 1.15 times G_sat.** A clear winter day with the
sun low does not reach that irradiance, so it cannot update the capacity, as the maintainer
required. The report prints each farm's G_sat, P, and a at each refit, and whether the farm
saturates, before the first fit of arm F.

#### The update rule

**An update day is a day that is forecast-clear and holds at least 4 half-hours with CAMS irradiance
at or above 1.15 times G_sat.** Forecast-clear means K_ens of at least 0.75, part 1's rule. The
day's observation is z_d, the logarithm of the median cleaned power in megawatts over those
half-hours.

**The estimate at origin O is the last segment of experiment 618's change-point fit to the update
days up to O's date minus 3 days.** The fit is `e00618_common.fit_levels`: an exact optimal
partition of the z_d series into segments of at least 5 update days, with a penalty per step in
units of the series' noise variance, values winsorised at 4 standard deviations. The fit is redone
at every origin on the series as known then, so the estimate is causal. The location m(O) is the
mean of z_d over the last segment. **On a day that is not an update day, the estimate does not
change.** With fewer than 10 update days in the farm's history, arm F uses `capacity_before` with a
spread of 1e-6.

**The penalty and the interval widening are chosen on a known-answer test that reads only data
before 2025-11-01, the first refit.** The penalty is the smallest on experiment 618's grid (3 to 60
times the noise variance) that keeps false steps at or below 1 a year on 7-day-block shuffles of
the real update-day series, which is experiment 618's rule. The widening factor k is chosen from
experiment 618's grid (1.0 to 3.5) so that the causal 90% interval covers the planted truth on 90%
of update days in separate tuning runs.

#### The distribution over capacity, and how it enters training and forecasting

**Arm F's capacity at origin O is log-normal, with median exp(m(O)) megawatts and a log-scale
standard deviation s(O).** s(O) squared is (k times the noise standard deviation) squared over the
number of update days in the last segment, plus (0.033 times the years since the last update day)
squared. The second term widens the interval during a winter with no update days, at experiment
618's drift scenario of a 10% fall over three years. The 90% interval is exp(m(O) ± 1.645 s(O)).

**The capacity enters training and forecasting the same way, through arm C's quadrature with a
location and spread fixed per row instead of learned per farm.** Each row, training or forecast,
has an origin O. Its location is mu = m(O) minus the logarithm of `capacity_before` of the refit,
and its spread is s(O). The training loss is arm C's negative log likelihood with those per-row
values, and arm F adds no learnable parameter and no network input. The predicted quantiles are arm
C's, so the cap sits near exp(mu) times `capacity_before`, spread by s(O). Training rows use the
same causal estimate a forecast at their origin would have used, so the network trains on the
estimator's errors as it meets them in serving. Arm F's seed s is paired with R2's seed s.

#### Known-answer test of the estimator

**Before any fit of arm F, the estimator must find capacity changes planted in the real update-day
series, as experiment 618's estimator did.** The planted series are the real update-day
observations before 2025-11-01, with the real steps removed by dividing by their own fitted levels,
as experiment 618 built its injection base. The test plants:

- steps of 4%, 8%, 12%, and 20%, up and down, at 40 random start days per size at each farm;
- a slow fall of 10% over three years, for degradation;
- a staged commissioning of three 5% rises six weeks apart;
- a string outage: an 8% fall that lasts three weeks and then recovers.

**The estimator passes when three bars, written now, all hold.** An 8% step is found at least 80% of
the time at four or more of the six farms; false steps on 7-day-block shuffles are at most 1 a year
at every farm; and the causal 90% interval covers the planted truth on 85% to 95% of update days,
pooled. The report also prints the step-size error, the median detection lag in days, and the
final level after the slow fall. A failure gives arm F the verdict line `inconclusive`, arm F is
not fitted, and the capacity deliverable is reported as uncalibrated.

#### Farm-months with a real loss of capacity, reported separately

**F minus R2 is also printed on the farm-months that show a real loss, chosen without arm F's
estimate.** A farm-month has a real loss when its mean daylight output, as a share of its stored
effective capacity, divided by the mean of the other five farms' shares in the same month, is below
0.9 times the farm's median of that ratio over the two years before 2025-11-01. This rule follows
the neighbour ratio of the effective-capacity study. The contrast is exploratory, printed with 95%
intervals, and outside the Bonferroni family; the report says how many farm-months qualify, which
may be none.

### Arm F's capacity deliverable for NGED

**The deliverable is a daily capacity distribution for each farm from 2019-09-01 to 2026-06-30, and
the capacity at the latest origin and at the latest refit.** It is private, carries the farms' real
identifiers and megawatts, and leaves the project only to NGED. The tables, in the experiment's
data folder:

- **`capacity/estimates.parquet`:** one row per farm and day: the as-of median, 5% and 95%
  quantiles in megawatts, m and s in log units, the median over `capacity_before` and over the
  stored effective capacity, the update days in the last segment, the days since the last update
  day, the date of the last step, and the refit whose threshold was used. Days before 2025-11-01 use
  the first refit's threshold, which reads data up to 2025-11-01, and the column says so.
- **`capacity/now.parquet`:** one row per farm, at the latest origin the data allow (2026-06-30)
  and at the latest refit (2026-05-01): the median and 90% interval in megawatts and as a share of
  the stored effective capacity, and the days since the last update day.
- **`capacity/update_days.parquet`:** one row per farm and day: K_ens, the count of half-hours above
  1.15 times G_sat, whether the day updated the estimate, and z_d.
- **`capacity/saturation.parquet`:** one row per farm and refit: G_sat, P, a, the kept bins, and
  whether the farm saturates.
- **`capacity/known_answer.parquet`:** one row per planted run: the scenario, the farm, the size,
  the start day, whether the step was found, the size error, the lag, and the coverage.

**The deliverable's calibration is the known-answer test above.** The published page reports the
pooled and per-farm coverage of the causal 90% interval against planted truth, the recall of planted
steps, and the lag, so NGED can judge how far to trust a 90% interval of the capacity now.

### Seed count

**R2 and arm TA fit 30 seeds; arms C, D, E, and F fit 30 seeds if the smoke test's times allow, and
20 seeds (100 to 119) otherwise.** Experiment 745's seed-count curve found that the served PM30
forecast gains +0.0003 [-0.0016, +0.0021] points of CRPS from 20 to 30 seeds, so 20 seeds would
serve as well as 30. This experiment's intervals, though, resample the seeds as well as the weather,
and the seed part of a paired refit contrast's spread falls with the square root of the seed count,
so 30 seeds narrow it by a factor of about 0.82 against 20. Thirty seeds for R2 also let R2 be
checked seed by seed against all 90 of PM30's stored tables, and let arm PA be compared with part
1's 30-seed arm A. An arm on 20 seeds is paired with R2's seeds 100 to 119 only. "Compute, memory,
and the stop line" sets the rule.

### Rows, slices, and metrics

**Every row, slice, and metric is part 1's, read from part 1's stored tables.** The scorer reads
part 1's `scores/base_rows.parquet` and `scores/farm_days.parquet` read-only, and asserts 434,600
headline rows and 477 eligible forecast-clear day-ahead farm-days. A forecast-clear farm-day is a
farm and a valid day on which the forecast's clear-sky index K_ens (the ensemble-mean shortwave
summed over the half-hours with the sun at least 10 degrees up, over the Haurwitz clear-sky
irradiance) is at least 0.75, at a lead of 12 to 36 hours, with at least 90% of the day's daylight
half-hours observed. K_ens reads only forecast inputs, never observed power. The truth is cleaned
power read through `studies.power.scan_power`, divided by the stored effective capacity
(`series_capacity.parquet`), which scales every arm's score by the same per-farm constant and never
enters a forecast.

**The believability measure is part 1's believability share B.** B is the share of forecast-clear
day-ahead farm-days on which the observed daily peak (the largest cleaned half-hour) exceeds the
largest q99 of the served forecast on that day. B is printed pooled, per farm with its count of
farm-days, and by calendar month, because part 1 found 15 of its 32 failures in April (post hoc).
Beside B the scorer prints the share of farm-days whose observed peak beats the q99 peak by more
than 2 points of capacity, the gap a reader sees in a day-ahead chart, and part 1's bar (a pooled
share at or below 5% and no farm with at least 10 farm-days above 10%). Neither decides anything.

**The other metrics are part 1's:** T on the forecast-clear day-ahead rows; daylight CRPS and the
normalised MAE of the median on all headline rows; coverage and pinball loss at q01, q05, q95, and
q99 on all headline rows and on the forecast-clear rows; the shares above q99 and below q01; the
clip-binding share (the share of farm-days whose served q99 at the forecast's peak half-hour is at
least 99.5% of the arm's cap in megawatts); and every metric by lead band, calendar month, farm,
and on the forecast-cloudy slice (K_ens below 0.4).

### Planned contrasts, intervals, and the harm guard

**Twenty-four deciding intervals form the Bonferroni family, so every interval is two-sided at
99.79%.** The family holds five intervals for each of arms TA, C, D, and E, and four for arm F. The
family stays at 24 if arm D fails its identifiability check or a stop leaves an arm unfitted.

| Contrast | Difference | Metrics | Role |
|---|---|---|---|
| K1 | TA minus R2 | B; CRPS; q01 pinball; T | B decides the gain; the other three are the harm guard |
| K2 | TA minus PA | CRPS | Decides whether training beats the after-the-fact margin |
| KC1, KC2 | C minus R2; C minus PA | As K1; as K2 | Arm C's verdict line |
| KD1, KD2 | D minus R2; D minus PA | As K1; as K2 | Arm D's verdict line |
| KE1, KE2 | E minus R2; E minus PA | As K1; as K2 | Arm E's verdict line |
| KF1 | F minus R2 | B; CRPS; q01 pinball; T | Arm F's no-harm line |
| K2 (outside) | TA minus PA | B; T | Printed at the same level, decides nothing |
| K3 (outside) | TA minus PB | B; CRPS; T | Printed; says whether a raised cap alone would do |
| K4 (outside) | PA minus R2, PB minus R2 | B; CRPS; T | Printed; repeats part 1's arms on the refit |
| K5 (outside) | R2 minus stored PM30 | CRPS; B | Printed; the size of a pure refit's change |
| K6 (outside) | D minus C; E minus D | B; CRPS; T | Printed; what the learned location and the spread add |
| K7 (outside) | F minus C | B; CRPS; T | Printed; what a moving location adds to a spread |
| K8 (outside) | F minus R2 on real-loss farm-months | CRPS; B; T | Printed at 95%; exploratory |

**The intervals cover the retraining noise as well as the weather.** Arm TA and R2 are different
networks, so a seed-free interval would be too narrow. Each of the 30,000 draws resamples the seed
ids with replacement, using the same drawn ids for every arm, and the 18 blocks of 14 days of
origins with replacement (block = floor((origin date - 2025-11-01) / 14 days), as part 1 defines
it). The draw rebuilds each arm's served forecast from the drawn seeds as experiment 745's export
does (the mean of the seeds' quantiles level by level, sorted within the row, then the night clamp),
and computes each paired difference. The interval is built as experiment 745's joint bootstrap
builds it, from the 0.1042nd and 99.8958th percentiles of the draws, so each tail holds 31 draws.
B is resampled with one row per farm-day, keyed on the day's first daylight half-hour, as part 1's
K4 did. T's draws use only the blocks that hold a forecast-clear day-ahead farm-day, and the report
prints that count.

**The harm guard is part 1's, with T added.** The harm guard passes when the upper end of K1-CRPS is
below +0.02 points (part 1's limit, the solar-v1 headline tolerance), the upper end of K1-q01 is
below +0.05 points (the solar-v1 tail tolerance), the upper end of K1-T is below +5% of R2's T, and
arm TA's pooled share of headline rows above q99 is at least 0.5%. The +0.02 limit is kept because
it is the limit the maintainer's reading of part 1 is measured against. The T term is new: part 1
judged 5% of T the smallest change in the clear-day tail that a reader would see in a day-ahead
chart, and a margin that lifted the q95 by more than that would trade one visible fault for another.
Arm F's guard is the same, with arm F in place of TA.

**The verdict mapping is the ordered list in the front matter's `decision_rule`.** In brief:

- **`inconclusive`:** a control fails, and the run stops before any arm is read.
- **`refuted`:** arm TA makes the clear-day forecast less believable (K1-B wholly above zero), or
  raises the whole-year error by more than the harm limit (K1-CRPS wholly above +0.02).
- **`supported`:** arm TA makes the clear-day forecast more believable (K1-B wholly below zero),
  passes the harm guard, and has a lower whole-year error than the after-the-fact margin (K2-CRPS
  wholly below zero).
- **`partly supported`:** arm TA is more believable and passes the harm guard, but is not shown to
  beat the after-the-fact margin.
- **`not supported`:** every other case.
- **Arm F's line:** `supported` means arm F passes the harm guard and the upper end of KF1-B is
  below +2.0 points, which reads as "does no harm"; a gain is reported if KF1-B or KF1-CRPS lies
  wholly below zero, and is not required.

**The pre-registered numbers are reported first, and every number designed after the first score is
labelled post hoc.** Every contrast prints the change in the normalised MAE of the median beside it.

### Controls, known answers, and the smoke test

**Seven controls run before any arm is read.** The run stops at `inconclusive` if any of the first
four fails. A failure of one of the last three stops only the arm concerned, gives that arm the
verdict line `inconclusive`, and leaves arm TA's run going.

- **Margins.** Part 1's m_r is 1.025 at all three refits, asserted from part 1's stored
  `parameters.parquet`; this experiment computes no margin.
- **Known answer for the margin code.** On the smoke test, the fit script at a margin of 1.0 and at
  the default path give identical per-seed tables (to 1e-6 of `capacity_before`) for the same seed,
  and the script at a margin of 1.025 writes no quantile above 1.025 times `capacity_before`.
- **Reproduction of PM30.** R2's per-seed tables are compared with experiment 745's stored PM30
  per-seed tables at every row and level, and the maximum and the mean absolute difference are
  printed. The dependency upgrade of 2026-12-08 changed `torch` and the CUDA libraries, so a
  bit-for-bit match is not expected. The control passes when R2's served daylight CRPS on the
  headline rows is within 0.01 points of PM30's 3.1032, a quarter of experiment 742's 0.04 points
  of retraining noise per refit period for three seeds; the report states how far R2 differs from
  PM30, and K5 measures that difference.
- **Blocks.** At least 8 of the 18 blocks hold a forecast-clear day-ahead farm-day.
- **Known answers for the quadrature arms.** Before any real fit: at a spread of 1e-6 and a location
  of 0, the quadrature loss of arms C, D, and F equals the control's loss to 1e-5 per row; the
  quadrature loss matches a Monte Carlo of 10^6 draws of S within 1e-3 on a synthetic mixture at
  spreads of 0.03 and 0.10; and the predicted quantiles match part 1's arm C code on the same
  network and spread to 1e-6. Arm F's per-row location and spread give the same loss as arm C's
  per-farm values when every row of a farm carries the same values.
- **Identifiability of the location.** The synthetic-farm check above, for arms D and E.
- **Arm F's estimator.** The known-answer test above, and an assert that every estimate obeys the
  three-day origin rule.

**The smoke test runs every phase on the real files and the real devices before any fit whose
numbers are quoted.** It fits one farm, seeds 100 and 101, every fitted arm, at one refit dated
2025-09-01 with ENS runs from 2025-05-01 to 2025-09-30, as experiment 745's smoke test did, for one
epoch on the GPU. It then runs arm PB's prediction on the CPU, arm F's estimator at that refit, the
export, the scorer on origins before 2025-11-01 (which those networks trained on, so the scores
check the code path and decide nothing), and the charts, all into `.claude/scratch/777-smoke/`. The
smoke test reads no test month. It measures one fit's time and peak host and GPU memory for each
arm, and the compute projection is redone from those times. The three guards of the `ml-experiment`
skill are in the code: a test that every imported attribute exists, a failure record holding the
message and the traceback, and an exit code that differs from the launcher's GPU-busy refusal.

### The look-ahead test

**Every input with a valid time carries only what was known at the forecast origin, and the code
asserts each case before any score is printed.**

- **Weather.** Each forecast reads the 00 UTC ENS run of the origin's own day, available by 09:00
  UTC, three hours before the 12:00 UTC origin. The scorer asserts row by row that the run's
  initialisation time is the origin's day at 00 UTC and at least 9 hours before the origin, for
  every arm's inputs and for K_ens, as part 1's `e00775_rows.py` does.
- **Training rows.** A refit trains on half-hours before the refit minus one day and on runs before
  the refit, which the fit script asserts, as experiment 745's script does.
- **Capacity of arms R2 to E.** `capacity_before` and m_r read cleaned power from before the refit
  only, and every origin a refit serves is at or after that refit. m_r comes from part 1's held-out
  year before each refit, and part 1's parameter table records the latest timestamp read.
  Arms D and E learn lambda_f from training rows before the refit, warm-started from an earlier
  refit.
- **Capacity of arm F.** The estimate at origin O reads power, CAMS, and K_ens of update days at
  most O's date minus 3 days, and a threshold derived before the refit; the scorer asserts both per
  origin, for forecast rows and training rows.
- **Scoring only.** The stored effective capacity and the observed power on or after the origin
  enter the scoring and never a forecast.

**The weather is spread over half-hours by production's smooth interpolation, under the standing
rule.** Every fitted arm reads experiment 745's arm PM inputs, built by production's
`ml_core.features._nwp._upsample_nwp_to_half_hourly` with the daylight flag set at each half-hour's
own sun position, so the forecast has no flat hold inside a 3-hour ENS window. Experiment 745 found
that this interpolation removes the window-edge steps from the served PM30 forecast.

### Figures

**The charts follow the repository's `dataviz` skill: colours from `plotting.ocf_theme`, colour
first, width `CONTENT_WIDTH_PX`, keys above the plot, SVG through `svgo`, and every chart
self-contained.** Every informative mark in a figure gets a legend entry whose glyph matches the
mark, under the `dataviz` skill's "Legends" section: a dashed line gets a short dashed line of the
same colour and width, a solid line a short solid line, a dot a dot of the same colour and size, a
shaded band a swatch of the same shade, a reference rule a short line of the same style, and an
interval line a short bar with caps. In Altair every channel that sets a mark apart is encoded,
never set as a mark property: each mark gets a constant field with the same title and an explicit
scale `domain` and `range` on its colour channel and on its dash (or shape) channel, so Vega-Lite
merges the channels into one entry. A band's legend uses `symbolType="square"` with the band's
opacity. A figure that mixes a band, dashed and solid lines, and dots gets one legend per kind of
mark, placed together above the plot. A sentence in the subtitle does not replace a legend entry.
The worker renders every chart and checks each legend glyph against its mark before the write-up,
because part 1's exported gallery drew a solid q99 line with a dashed legend glyph. The text of
every figure is collected into one file and reviewed before the figures are first rendered.

1. **Example clear days, one gallery per arm.** Six forecast-clear day-ahead farm-days, chosen
   before any arm other than R2 is drawn, by part 1's rule applied to R2: rank every
   forecast-clear day-ahead farm-day by the ratio of its observed peak to R2's daily peak of q99,
   and take the days at the 1/12, 3/12, 5/12, 7/12, 9/12, and 11/12 quantiles of that ratio. Each
   arm (R2, TA, PA, PB, C, D, E, and F) gets one gallery of six stacked panels on the same y-axis:
   observed power as dots, the q50 as a dashed line, the q99 as a solid line, and the q05-to-q95
   band as a shade, over hours 4 to 20 UTC labelled at 4, 8, 12, 16, and 20, each panel titled
   "example day 1" to "example day 6". Two overlay charts draw the q50 (dashed) and q99 (solid) on
   the same six days, one colour per arm: one for R2, TA, PA, and PB, and one for R2, C, E, and F,
   because more than four colours would crowd the panels. The curves must look smooth, with no flat
   hold inside a 3-hour window; any step is reported.
2. **Believability and the upper tail by arm.** Two dot-chart panels (the `dot_chart` of experiment
   700) of B, the share above q99, T, and CRPS, intervals as lines, and the nominal 1% and part 1's
   5% as labelled rules: one panel with lanes for R2, TA, PA, PB, and stored PM30, and one with
   lanes for R2, C, D, E, and F, because the `dataviz` skill limits a dot chart to about five
   systems.
3. **Training and validation loss.** The training loss and the stopping-window loss against the
   epoch for each fitted arm, seed 100 at each refit, with the stored epoch marked. Arm TA's loss is
   in units of 1.025 times `capacity_before` and differs from the others by about log(1.025) per
   row, so the chart draws each arm on its own panel. A second panel set draws arms D's and E's
   learned locations and arms C's and D's learned spreads against the epoch, per farm under the
   anonymous labels.
4. **One forecast's 14-day horizon.** The forecast behind example day 3 over its 14 days, for R2,
   arm TA, and arm F, against observed power, so the reader sees whether the bands widen with lead.
5. **How the saturation threshold is found.** One panel per farm under the anonymous labels: the
   0.9 quantile of power over `capacity_before` in each irradiance bin as dots, the fitted hinge as
   a solid line, G_sat as a dashed vertical rule, and 1.15 times G_sat as a dotted vertical rule,
   against CAMS irradiance in W/m², at the latest refit. Power is a share of `capacity_before`, and
   no panel carries a date.
6. **The estimator finds planted capacity changes.** (a) Recall of planted steps against step size,
   one coloured line per farm, with the 80% bar as a dashed rule. (b) Four example runs (an 8% step
   down, the slow fall, the staged commissioning, and the string outage): the planted truth as a
   dashed line, the causal median as a solid line, and the causal 90% interval as a band, against
   days since the start of the run.
7. **Estimated effective capacity through time, the NGED deliverable.** One panel per farm under the
   shuffled labels, stacked: the causal median of the capacity over the stored effective capacity
   as a solid line, its 90% interval as a band, the update-day observations as dots, and 1.0 (the
   stored effective capacity) as a dashed rule, against months since the first month shown. The
   axis carries no calendar date, and the text gives only the span in years.
8. **The capacity now.** A dot-and-interval chart, one row per farm under the shuffled labels: the
   median and 90% interval of the capacity over the stored effective capacity at the latest origin
   (a filled dot with a capped interval) and at the latest refit (a hollow diamond with a capped
   interval), with 1.0 as a dashed rule.

**Every chart is anonymised.** The farm labels "Solar farm A" to "Solar farm F" are part 1's,
drawn with `secrets.SystemRandom().shuffle` and read from part 1's private `labels.json`; no label
derives from a seed in committed code. The CAMS file's own site labels differ from part 1's, so the
code maps both through the private site list and writes only part 1's labels. Power and capacity
are shares of a farm's own `capacity_before` or stored effective capacity, never megawatts. No
axis, title, or caption carries a calendar date, a generator name, an identifier, or a size; the
example days carry no farm label; Figure 7's axis counts months, not dates; and `aria=False` is set
on every mark that draws a farm's series. The page's per-farm numbers are shares and counts under
the anonymous labels only.

### Compute, memory, and the stop line

**At 30 seeds for every arm the six fitted arms need 5.5 to 11.6 GPU-process-hours, so the 6.0 stop
line holds only at the low end; with arms C, D, E, and F on 20 seeds they need 4.1 to 8.8.** The
estimate rests on experiment 745's PM30 fits, which took a mean of 25.7, 28.0, and 31.9 seconds per
fit at the three refits (30 fits each, from the fit histories), a mean of 28.5 seconds. Ninety
fits (30 seeds at 3 refits) of a plain arm therefore take 0.71 GPU-process-hours, and 60 fits take
0.48. The low end uses those times. The high end doubles them, which covers two concurrent
processes halving each other's speed or experiment 609's time of about 1 minute per fit. Arms C, D,
and F evaluate the mixture at 21 quadrature nodes for every training row, which is estimated,
before any timing, to make each fit 1.5 (low) to 3 (high) times as long as R2's, plus about 0.25
GPU-process-hours per arm at 30 seeds (0.17 at 20) to predict on the GPU inside the fit. Arm E
needs no quadrature and costs what R2 costs. The smoke test and the identifiability check add about
0.1 (low) to 0.15 (high).

| Arms and seeds | Fits | GPU-process-hours, low | GPU-process-hours, high |
|---|---|---|---|
| R2 and TA, 30 seeds each | 180 | 1.4 | 2.9 |
| All six arms, 30 seeds each | 540 | 5.5 | 11.6 |
| R2 and TA on 30 seeds; C, D, E, and F on 20 | 420 | 4.1 | 8.8 |
| As above, without arm D (identifiability check failed) | 360 | 3.4 | 7.2 |

**The 6.0 GPU-process-hour stop line is kept, and the smallest change that may let every arm fit
under it is 20 seeds for arms C, D, E, and F.** The rule, applied once the smoke test has timed one
fit of each arm:

- **If the projection with every arm at 30 seeds is 5.5 or less,** every arm fits 30 seeds.
- **Otherwise, if the projection with arms C, D, E, and F at 20 seeds is 5.5 or less,** those four
  arms fit seeds 100 to 119.
- **Otherwise the worker asks the maintainer before the last pair of arms in the fit order starts.**
  The high end of the 20-seed row, 8.8, is above the line, so this case is likely if the
  quadrature arms run near three times R2's time.

**Flag for the maintainer: the 6.0 line cannot be shown to fit all six firm arms before the smoke
test.** The choices, if the smoke test projects above 5.5 at 20 seeds, are to raise the stop line
to 9.0 for this experiment, which covers the high end of the 20-seed row, or to leave arms D and C,
last in the fit order, unfitted, with their verdict lines `inconclusive`. At 4.5 the worker messages
the manager. At 6.0, or at the line the maintainer sets, the fit script stops before the next fit
with exit code 8 (the `--budget-seconds` guard of experiment 745's script) and the worker asks the
manager.

**The fits run in three pairs, R2 with TA, then F with E, then D with C, so a stop never strands
arm TA's contrasts.** R2 and arm TA run as two concurrent processes that take the same seeds and
refits in the same order, refit by refit and seed by seed, so a stop at any point leaves R2 and arm
TA with the same completed seeds, and arm PA and arm PB are built from R2 without a fit. A pair
starts only if the time log and the smoke-test times project the pair to finish under the line.
Arms F and E come second because arm F carries the NGED deliverable and arm E costs least. Arms D
and C come last, and arm D only if it passed its identifiability check; if arm D does not fit, arm
C runs alone.

**The CPU work needs about 25 CPU-core-hours, so the CPU stop line rises from 16 to 30, a change
flagged for the maintainer.** The joint bootstrap of 30,000 draws re-averages seven arms' seeds (R2,
TA, C, D, E, F, and PB; PA is derived from R2) over 434,600 rows per draw, at about 0.3 seconds per
arm per draw, which is about 17.5 CPU-core-hours on 4 single-thread workers on cores 8 to 15, about
4.4 hours of wall time. Arm F's known-answer test refits experiment 618's change-point model at
every update day of every planted run, about 6 seconds per run at about 600 update days, which
gives about 6 CPU-core-hours for the planted runs, the placebo shuffles, and the widening runs.
Arm F's estimates at every origin and the saturation fits take minutes, and arm PB runs 90 networks
in prediction only at about 3 seconds each (part 1's measured time for its arm B). Arms C, D, and F
predict on the GPU inside the fit, and that time is counted in the GPU log.

**Expected peak memory: under 1 GB of GPU memory and about 6 GB of host memory per fit process, and
about 12 GB for the scorer.** Experiment 745's PM30 fits peaked at 0.33 to 0.74 GB of GPU memory at
refits 1 to 3. A fit process holds the six farms' arm PM inputs (about 1.5 million training rows by
22 columns in 64-bit floats, about 0.3 GB, with copies), and arm F's per-row location and spread
add two columns. The scorer holds each arm's per-seed quantiles on the headline rows in 32-bit
floats, 30 seeds × 434,600 rows × 11 levels × 4 bytes, about 0.57 GB per arm, so a contrast group
of R2, PB, and two fitted arms takes about 2.3 GB per worker, and four bootstrap workers take about
9 to 10 GB. Each worker holds only the arms of the contrast group it is computing, and arm PA is
computed from R2 inside the draw. Every Python command runs in `systemd-run --user --scope -p
MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue .venv/bin/python ...` with one BLAS thread,
never under `uv run`, and a phase starts only when `free -g` shows at least 25 GB available. Two fit
processes run at once, each well under the slot's 12 GB of GPU memory, after `nvidia-smi` confirms
that no other session's share is exceeded. The measured peaks go on the page.

**A per-phase time log records each phase's device, start, end, and status.** The phases are: smoke
(GPU and CPU); arm F's saturation fits and known-answer test (CPU); identifiability check (GPU); fit
R2 and TA (GPU, concurrent); arm F's estimates at every origin (CPU); fit F and E (GPU,
concurrent); fit D and C (GPU, concurrent); reproduction check (CPU); predict PB (CPU); export
(CPU); score (CPU); and charts (CPU). The log is summed into GPU-process-hours and CPU-core-hours
after each phase. Before the first fit the worker sends the manager a "fits starting" line with
the fit count (360 to 540), the projected GPU-process-hours recomputed from the smoke test's times,
the memory caps (16 GB host per process, 12 GB GPU per process), and the cores (8 to 15).

### Review markers

**Every phase refuses to start without its review marker, and a marker hashes the files this
experiment adds or edits.** The new scripts, `e00777_*.py` and `e00777_phases.sh`, get an Opus code
review before the smoke test, and a second Opus review of the fixed code if the first finds many
problems; each marker records the SHA-256 of every file this experiment adds or edits, and cites
the review. An edit to a reviewed script records the new hash and gets a re-check limited to the
diff before the script runs again.

**The reused code is imported unedited and gets a read-only Opus `git diff` verdict instead of a
hash of its import closure.** The reused files are experiment 666's `e00666_common.py`,
`e00666_network.py`, and `e00666_solar_fit.py`; experiment 742's `e00742_solar_fit.py`; experiment
745's `e00745_common.py`, `e00745_fitting.py`, `e00745_solar_fit.py`, `e00745_export.py`, and
`e00745_score.py` (the joint bootstrap); part 1's `e00775_common.py`, `e00775_rows.py`, and
`e00775_score.py`; and, for arm F, experiment 618's `e00618_common.py` (`fit_levels`,
`sigma_from_differences`, and `segment_halfwidth`). Arm F's known-answer test copies experiment
618's injection and shuffle logic into this experiment's folder rather than importing it, because
the observation differs, so that copy is new code and gets the normal code review.

**A search on 2026-12-09 found a reviewed commit recorded for part 1 only.** The rule takes the
reviewed commit from the earlier experiment's own review marker. The search read `git log`, the
`ml-experiment` skill's review-marker rule, and the data folders of experiments 618, 666, 742, 745,
and 775 in the shared data folder:

- **Part 1 (775).** Every marker in `review_markers/` names the Opus code review at `bc8057330`,
  with diff re-checks at `11d7ca8ec` and `b99a7ebdb`, so the reviewed commit is `b99a7ebdb`. Since
  then, `e00775_common.py`, `e00775_rows.py`, and `e00775_score.py` have changed only in the rule
  names inside `# ty: ignore` comments, which the reviewer confirms.
- **Experiment 745.** The data folder has no `review_markers/` folder, no commit message records a
  passed review of the fit or scoring code, and the write-up's phase table still says "review
  pending" for the code review before the fits. The PM30 fits ran from 17:50 to 18:49 UTC on
  2026-12-04, by experiment 745's `time_log.csv`. The last commit to touch the reused 745 files
  before then is `c6029ab36` (16:41 UTC), and `git diff c6029ab36..HEAD` over the five reused 745
  files is empty. **No reviewed commit exists for experiment 745 by the rule's definition.**
- **Experiment 742.** The `review_markers/` folder holds empty marker files that name no commit. The
  commits `fc975c039` and `f66a712a4` apply its code reviews, and `af88239e5` applies its audit and
  write-up review, which is the last change to `e00742_solar_fit.py`.
- **Experiment 666.** No marker folder exists. The reused files last changed at `eb01acf75`
  (2026-11-09), and experiments 742 and 745 imported them after that.
- **Experiment 618.** No marker folder exists. The commit `2fadeb942` triages its review findings,
  and the two later commits `592c27b34` and `4ede6c01d` change `# ty: ignore` comments only.
- **`pyproject.toml` and `uv.lock`.** The commit `be4365120` (2026-12-08) upgraded every locked
  dependency, among them `torch` from 2.14.1 to 2.15.0, the CUDA libraries from 13.0 to 13.2,
  `numpy` from 2.5.4 to 2.5.5, and `polars` from 2.1.0 to 2.2.0. Every fit reaches those lines.

**The plan replaces the missing marker for experiment 745 with a full read-only review, and asks
the manager to accept that replacement.** The Opus reuse reviewer reads `e00745_common.py`,
`e00745_fitting.py`, `e00745_solar_fit.py`, `e00745_export.py`, and `e00745_score.py` in full at
`c6029ab36`, the commit that produced experiment 745's stored PM30 tables, rather than reviewing an
empty diff. The verdict file says plainly that experiment 745 recorded no reviewed commit. The
other bases are `b99a7ebdb` for part 1, `af88239e5` for experiment 742, `eb01acf75` for experiment
666, and `2fadeb942` for experiment 618, each named as found above and not from a marker except
part 1's. For the dependency upgrade, the evidence that the fits compute the same values is R2's
reproduction control against PM30's stored tables, an equivalence test on stored inputs; R2 must
pass it before any other arm is read.

**The reviewer runs `git diff <base>..HEAD` over each set of reused files, `pyproject.toml`, and
`uv.lock`, and writes `review_markers/reuse_verdict.txt` in this experiment's data folder.** The
file records each command and, for each changed line, the evidence that no entry point of this
experiment reaches the line or that the line computes the same values, and the full-read findings
for experiment 745's files. The file ends with a line reading `PASS` or `FAIL`. After a `PASS`, the
worker writes the fit marker, which cites the verdict file and the code review. After a `FAIL`, or
if the classifier denies a marker write, the worker stops and tells the manager.

### Order of work and reviews

**The order follows the `ml-experiment` skill, with the reviewers set by the maintainer on
2026-12-09.**

1. **A fresh Fable agent reviews this plan,** reading the plan and the files it cites, and the
   worker triages the findings and commits the plan as the first commit.
2. **An Opus sub-agent writes the code** from this plan: `e00777_*.py` and `e00777_phases.sh`.
3. **A fresh Opus agent reviews the code against this plan** (the margin's path through the target
   and back to megawatts, the quadrature inside the loss of arms C, D, and F, the bounds, prior, and
   warm start of the location of arms D and E, arm F's threshold, update rule, origin rule, and
   interval, the pairing of seeds, the look-ahead asserts, the reproduction control, the joint
   bootstrap, the believability share, and the anonymisation of Figures 5 to 8), and a second fresh
   Opus agent reviews the fixed code if the first review finds many problems.
4. **A read-only Opus agent writes the reuse verdict** described under "Review markers".
5. **The smoke test runs, arm F's known-answer test and the identifiability check run, the manager
   receives the "fits starting" line, and the fits run** in the order above.
6. **A Sonnet agent writes the result, a fresh Sonnet agent checks the write-up against the printed
   report, and another fresh Sonnet agent runs the prose review.** Any audit trigger gets a fresh
   audit agent.

### Standing practices and earlier advice

**Standing practices followed:** cleaned data through `studies.power.scan_power`; stored
predictions reused as controls before fitting (PM30's per-seed tables, part 1's rows and farm-days);
every fitted network's state saved in the data folder; tails and coverage at q01, q05, q95, and q99;
day-ahead galleries and one 14-day horizon; training and validation loss plots; the origin-time
test, including arm F's three-day rule; smooth ENS interpolation; 15-minute CAMS for every CAMS
read; scoring streamed one arm group at a time with the peak memory stated; a per-phase time log; a
"fits starting" line; review markers before each phase, hashing the files this experiment adds or
edits; the reuse verdict for unedited reused code; an anonymisation check before the pull request
leaves draft; the normalised MAE of the median beside every contrast; a climatology row; `ty check`
clean without a new `# ty: ignore`; and a short `HANDOVER.md`.

**Departures, with reasons:** quarterly refits, not monthly, because the comparison is with part 1
and experiment 745, whose networks refit quarterly; no four-month screen, because the full 8 months
of headline rows are needed for the believability share's 477 farm-days; no valid time from
2026-07-01, which keeps the rows identical to part 1's; no load-shift scenarios, because the farms
are generators; no avoidable-curtailment cost, which no solar experiment on these files has
computed. The planted capacity changes of arm F's known-answer test are changes to real update-day
observations, not simulated generator output, so the synthetic-world gallery takes the form of
Figure 6(b) and the synthetic farms of the identifiability check, shown as their stated and true
capacities in the report.

**Earlier advice followed:** report the pinball losses and the CRPS beside the believability share
(part 1, K1); read the share by month (part 1, the April concentration); choose the clear-day slice
by the forecast's own weather input (part 1, K_ens); read a median-error change beside every tail
change (part 1, arm C); recompute the capacity from the cleaned record (part 1, the R2 reproduction
control); fit and serve 20 or more seeds for solar network PLP (experiment 745, the seed-count
curve); interpolate the ENS weather with production's method (experiments 742 and 745); expect
retraining noise of about 0.04 points per refit period at three seeds (experiment 742, the reason
for 30 seeds and the seed resampling); estimate a solar farm's capacity from very sunny half-hours
with an exact change-point fit, and widen its interval by a factor chosen on a known-answer test
(experiment 618); and use the estimate to date steps rather than to track a slow drift, which arm F
reports as a limitation (experiment 618, the drift placebo). **Earlier advice departed from:** part
1 advised settling the believability share of a calibrated forecast before choosing a bar. This
experiment does not settle that share, so the gain is judged by the paired change in the share
against R2, not by a bar, and part 1's bar is printed beside the verdict and decides nothing.
Experiment 618 advised against its method at a farm with fewer than about 20 sunny half-hours a
month; arm F's rule replaces the sunny-row filter with the saturation rule, and a farm with fewer
than 10 update days keeps `capacity_before`.

### Limitations

**A paired fall in the share shows that arm TA looks more believable than R2, not that arm TA is
calibrated on clear days.** Without a calibrated reference share, the experiment cannot say how far
below R2's share a well-calibrated forecast would sit.

**The 477 farm-days rest on fewer independent days, because the six farms share their weather.**
Part 1 found its 32 failures on 22 dates, and 15 of them in April. The block resampling of whole
14-day periods carries that dependence into the intervals.

**Arm F can move only between April and September, and an outage looks like a capacity change.**
The update rule needs high irradiance, so a change in winter is dated to the first update day of
spring. No log of curtailment or outages exists, so a plateau lowered by an export limit or by
curtailment is read as a lower capacity; for NGED's purpose that lower plateau is the effective
capacity. A farm whose inverters derate in hot weather shows a lower summer plateau, which arm F
reads as capacity. A farm that loses enough strings no longer saturates at the threshold set before
the loss, so its update days thin out until the next refit's threshold.

## Method

- **Architecture:** solar network PLP of [experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), with experiment
  745's PM inputs. The network has 18 inputs (the member mean and standard deviation of shortwave,
  air temperature, 10 m wind speed, the physics-lite power, and the Faiman cell temperature; the
  ensemble means of relative humidity, longwave, precipitation, and surface pressure; the sun's
  elevation and the sine and cosine of its azimuth; and the lead from the 00 UTC run), two hidden
  layers of 64 GELU units, and a 3-component Gaussian mixture over the residual of the target from
  the physics-lite power, with 11 quantiles read by 40 bisection steps, clamped at 1.0, and sorted.
  Every weather value comes from the 00 UTC ENS run of the origin's day.
- **Architecture, the arms:** to be completed from the run; the plan's definitions are in "The
  arms", "Arms with a learned uncertain capacity", and "Arm F".
- **Arm F's capacity estimator:** to be completed from the run: the saturation threshold per farm
  and refit, the chosen penalty and widening factor, the update-day counts per farm and month, and
  the known-answer results.
- **Training regime:** to be completed from the run: the six metered solar farms pooled, ENS runs
  from 2024-04-01, the last 61 days before each refit as the stopping window, AdamW at a learning
  rate of 0.002, a batch of 2,048, a weight decay of 0.0001, 20 epochs, the seeds of each arm,
  refits on 2025-11-01, 2026-02-01, and 2026-05-01, the identifiability check's result, and the
  measured GPU-process-hours.
- **Measurement:** to be completed from the run: the headline rows, the forecast-clear farm-days,
  the joint bootstrap, each verdict line, the real-loss farm-months, and the anonymisation.

## Files (planned)

- **Code**, in `ml-experiments/00777-solar-effective-capacity-part-2-training-rule/`:
    - `e00777_common.py`: the paths, the arms, the seeds, the refits, the margin read from part 1's
      parameters with its assert, the review-marker check, the failure record and exit codes, and
      the attribute-existence check.
    - `e00777_fit.py`: a copy of experiment 745's `e00745_solar_fit.py` driver with a `--margin`
      option that divides the training target by the margin times `capacity_before` and multiplies
      the clamped quantiles back, a `--capacity` option for arms C, D, and E that adds the per-farm
      location and spread parameters, the warm start, the bound, the prior, the quadrature loss, and
      part 1's arm C quantiles, and a `--capacity-table` option for arm F that reads a per-row
      location and spread; writes per-seed tables, loss histories, learned parameters, and network
      states to this experiment's data folder, and stops at the GPU-hours line.
    - `e00777_identifiability.py`: the synthetic-farm check of arms D and E.
    - `e00777_capacity.py`: arm F's saturation fits, update days, causal change-point estimates at
      every origin and training row, the interval, and the deliverable tables, importing
      `e00618_common.fit_levels`, `sigma_from_differences`, and `segment_halfwidth`.
    - `e00777_capacity_known_answer.py`: arm F's planted steps, slow fall, staged commissioning,
      string outage, placebo shuffles, the penalty and widening choice, and the pass bars, with
      experiment 618's injection and shuffle logic copied in.
    - `e00777_predict_pb.py`: runs R2's networks in prediction only with the cap at 1.025.
    - `e00777_reproduce.py`: compares R2's per-seed tables with PM30's stored tables.
    - `e00777_export.py`: builds the served forecasts of every arm with experiment 745's export
      code.
    - `e00777_score.py`: the controls, the joint bootstrap, the 24 deciding intervals, the outside
      contrasts, the real-loss farm-months, the tail tables, the slices, every verdict line, and the
      printed report.
    - `e00777_charts.py`: Figures 1 to 8 under part 1's anonymous labels.
    - `e00777_phases.sh`: runs the phases behind their review markers, with the memory caps, the
      free-memory check, and the per-phase time log.
- **Data (private)**, under `data/ml-experiments/00777-solar-effective-capacity-part-2-training-rule/`:
  `fits/<arm>/`, `models/<arm>/`, `predict/PB/`, `served/<arm>/`, `capacity/` (the deliverable
  tables `estimates.parquet`, `now.parquet`, `update_days.parquet`, `saturation.parquet`, and
  `known_answer.parquet`), `identifiability/`, `scores/`, `charts/`, `review_markers/` (with
  `reuse_verdict.txt`), `time_log.csv`, `run_log.txt`, and `failures/`.
- **Read:** experiment 745's `solar_inputs/PM/` and `fits/PM30/`; part 1's `parameters.parquet`,
  `scores/base_rows.parquet`, `scores/farm_days.parquet`, `served/PM30/`, and
  `private/labels.json`; the shared backtest folder's `series_capacity.parquet`; and the 15-minute
  CAMS file `data/studies/downloads/reanalysis/CAMS/fifteen_minute/cams_fifteen_minute.parquet`,
  which [experiment 744](../00744-ens-half-hourly-interpolation-against-observed-weather/result.md)
  fetched and validated.
