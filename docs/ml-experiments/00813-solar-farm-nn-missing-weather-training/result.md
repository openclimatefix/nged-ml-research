---
id: "00813"
slug: solar-farm-nn-missing-weather-training
title: >-
  Can the solar farm neural network be trained to forecast when some or all of its ensemble weather
  input is missing, so that the serving code needs no separate power-climatology fallback?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - metered-solar-farms
status: finished
verdict: not supported
kind: other
date: 2026-12-16
size: >-
  Full tier, because it adds new fit code and a data source's masks. (1) Stores 2 arms x 15 refits x
  5 seeds of refitted A2 networks, their quantile tables at the 13 delivery levels for every masking
  pattern, and the climatology tables of arm B, all private in the data folder. (2) More than one
  design defends the hypothesis (arm A, arm B, and masks of several kinds), so the design lives in
  the pre-registered arms below. (3) Callers: this folder's scripts, which import experiments 666
  (solar network backtest), 742, 745, 785 (solar release refit), 791, 792, 795 (A2 trained on
  analysis weather), 807 (solar calibrator), 808, and 812 (Solar farm neural net v1 bundle). (4)
  Touches no serving path and no degradation rule; it states what a bundle would have to carry. (5)
  Changes no contract. Reviews: an Opus plan review and an Opus code review, both run by the
  manager, then a review of the write-up against the printed report, and a prose review. The manager
  records the markers.
hypothesis: >-
  Arm A2 of experiment 795 (the solar farm network trained on analysis weather and fed the
  ensemble-mean weather) can be refitted with missing weather in its training rows, so that on rows
  whose weather is missing it forecasts at least as well as today's fallback (the farm's power
  climatology by month and half-hour) at every lead from day 1 to day 14, loses no skill on rows
  with full weather, and widens its quantile band as more weather is missing. Arm A fills the
  missing weather with a fixed value and adds indicator columns. Arm B fills it with the weather
  climatology of the farm's grid cell (mean and spread, by day of year and half-hour) and adds the
  same indicators. The maintainer's hunch favours arm B, and arm A is preferred if it matches arm B.
prediction: >-
  Written before any fit. The network has no lead input, so for a whole missing run its forecast
  is the same at every lead and depends only on the sun's position, and on arm B's climatological
  spread. On the whole-run pattern both arms therefore tie the power climatology F (within 3% of
  F's CRPS) at every lead day, and beat F by under 10% at lead days 1 to 3, where the power
  climatology conditioned on the sun's position is sharper than one conditioned on month and
  half-hour only. Arm B beats arm A on the whole-run pattern by under 3% of CRPS, because a network
  that sees the indicator can learn the climatology of the weather from the sun's position. On
  full-weather rows, arms A and B are within 0.5% of control C (the same network, no masking). The
  band of a masked row is wider than the band of the same row with full weather.
decision_rule: >-
  Fixed before any fit. See "Pre-registered judge" below. Stage 1 selects an arm that passes lines
  J1 to J4 (CRPS and calibration against today's fallback on masked rows, no loss on full-weather
  rows, widening) on the uncalibrated network. Stage 2 reruns J1 to J4 and the coverage lines on the
  calibrated forecast of the selected arm, and the verdict follows stage 2: `supported` if every
  line passes at every lead day; `partly supported` if J3 and J4 pass and J1, J2, or a coverage line
  fails only at lead days 11 to 14; `not supported` otherwise. No arm passed stage 1, so stage 2 ran
  on arm A only, by the manager's decision, and is exploratory. If both arms are selected, arm A
  wins unless arm B's whole-run CRPS is lower by more than 1% (interval excluding 0.01 of the CRPS).
benchmark: >-
  Control C (the unmasked network of experiment 795, refitted by this experiment's loader on the
  same refits and the same 5 seeds as the arms, and gated against experiment 795's stored tables
  at the 2026-11-01 refit, seed 310) for full-weather rows. The fallback F (experiment 785's
  `climatology()`, the month by half-hour quantiles of each farm's cleaned power up to each
  refit's cut-off) and the previous day's run (serving's rule of 2026-12-02: use the latest
  available run) for masked rows.
row_set_id: >-
  The 14 monthly refits 2025-09 to 2026-10 of experiment 795 (block Y of experiment 807: daylight
  half-hours with a lead below 348 hours, six farms), each scored on its own month, decide every
  pass line. The refit of 2026-11 is a confirmatory month, scored and reported separately, as in
  experiment 807. A December check on the runs of 2026-12 follows for the winning arm. Not
  comparable with the leaderboard.
metric: >-
  Daylight CRPS from the 13 delivery quantiles, in points of the capacity scale; share of readings
  below each of the 13 levels; share inside the 5% to 95% band; shares below q01 and above q99; mean
  band width (q95 minus q05, in points of the capacity scale); the median's mean absolute error.
best_arm: >-
  Arm A (training-mean fill plus indicators), uncalibrated, on rows whose weather is missing: over
  the 14 decisive months it beats the power-climatology fallback by 0.16 to 0.18 CRPS points at
  every lead day on whole-run-missing rows (98.75% upper bound 0.07 to 0.09 below zero), with 91%
  of readings inside the 5% to 95% band. Exploratory; arm A is 0.0258 CRPS points worse than the
  unmasked control on full-weather rows, which fails the pre-registered line J3.
headline: >-
  The verdict is `not supported`, because both arms lose to the unmasked network on full weather
  (arm A by 0.0258 CRPS points, arm B by 0.0162, against a margin of 0.5% of the control's CRPS,
  about 0.014). On rows with the whole weather run missing, arm A beats the farm's power climatology
  at every lead day. A calibrator trained on arm A (exploratory stage 2) did not improve that
  forecast and probably worsened it (the 98.75% interval of the change includes 0): coverage falls
  to 84% to 86% inside the band, the tails exceed their limits, and the band no longer widens beyond
  lead day 3. In the held-back month and in December the CRPS gain over the fallback did not appear.
  The confirmatory month 2026-11 (41 days with scored readings) does not repeat the gain over the
  fallback.
lessons: >-
  Training the network with missing weather cost it skill on full weather over the 14 decisive
  months, which favours separate networks for missing and for full weather, chosen by whether the
  weather arrived. No stage ran that switched design, and the arms were not tested without masking,
  so the loss may come from the added indicator inputs. A calibrator trained on full-weather and
  masked rows together narrowed the band on masked rows and probably worsened their CRPS, and the
  reason was not investigated. The network has no lead input, so its whole-run forecast does not
  depend on the lead, and its band is as wide at lead day 14 as at lead day 1. The December rows
  stored with the release inputs stop a day short of the live observed power, so a December
  rescoring must read the live power and cut valid time at the last valid time of the experiment it
  reproduces.
take_home_message: >-
  The solar farm forecast can be trained to cope with weather that has not arrived, but not inside
  the same network that serves full weather: training with missing weather made the full-weather
  forecast slightly worse over the 14 months, and the held-back month showed the opposite sign. A
  design the results favour is to keep today's network when weather is present and to use a second
  network, trained with the weather masked, only when it is missing. That second network beat the
  farm's average-output fallback by about 0.17 points of CRPS (a forecast-error score for quantile
  forecasts) at every lead day over 14 months, with its 5% to 95% band holding 91% of readings, but
  it did not repeat that gain in the one month of November 2026 that was held back. Calibrating it
  probably made it worse. The gain over the fallback also did not appear in December 2026
  (14 days) or in the held-back month, so the case for switching serving to it is mixed.
advice:
  - >-
    Test, on more months than 2025-09 to 2026-10, serving the unmasked network (with its
    calibrator) when weather is present and the uncalibrated masked-training network when weather
    is missing, instead of one network for both (the full-weather loss in stage 1 and the width
    table under "Figures and table"). The gain over the fallback did not repeat in the held-back
    month or in December.
  - >-
    Leave missing-weather rows uncalibrated, or test a calibrator trained on missing-weather rows
    only, because a calibrator trained on full-weather and masked rows together probably worsened the
    masked rows' forecasts (stage 2).
  - >-
    Fill missing weather with the training mean plus indicator inputs, because the training-mean
    fill beat the climatology fill of arm B on whole-run-missing rows (B minus A CRPS +0.078, 98.75%
    interval 0.006 to 0.154) (stage 1).
  - >-
    Rescore a December check on the live observed power and cut valid time at the last valid time
    of the experiment being reproduced, because experiment 812's stored December input tables stop a
    day before the live observed power (stage 2).
production_status: not-for-production
adopted_in: none
---

**We asked whether the solar farm power forecast can cope with weather forecasts that did not
arrive, without switching to a separate fallback forecast.** The forecast is a neural network. It
reads an ensemble weather forecast (51 simulations of the next 14 days) at one grid cell near each
of six solar farms, and outputs 13 quantiles of each farm's power (the 5% and 95% quantiles bound a
band that should hold about 90% of the readings). When the weather forecast is missing, the code
that serves the forecast instead forecasts each farm's average power for the month and half-hour
(the fallback). We retrained the network with weather removed from part of its training rows, in two
ways: arm A fills the missing weather with its training average, and arm B fills it with the typical
weather of that place and day of the year. Both arms get indicator inputs that say how much weather
is missing. We then scored them against the fallback for 14 months, on test cases (one farm, one
forecast run, one half-hour) in which we removed all of the weather forecast, its later hours, or
some of its ensemble members.

**On the test fixed before any fit the answer is "not supported", and one design that the results
favour is explored separately.** Both arms lose a little skill on rows with full weather, so these
two ways of training do not give one neural network that serves both cases. Arm A beats the fallback
at every lead day on rows with all weather missing, and its band is 1.6 to 1.8 times wider there
than on full-weather rows. The results favour using today's neural network, with its calibrator (a
second neural network that corrects the band widths), when weather is present, and uncalibrated arm
A when it is missing. That design rests on one 14-month block, and the one held-back month (2026-11,
41 days with scored readings) does not repeat the gain over the fallback.

## Stage 1 result

**The pre-registered verdict is "not supported": both masked-training arms lose to the unmasked
control on full weather.** The four pass lines are J1 (the CRPS of the arm minus the CRPS of the
fallback has an upper bound below zero, within a margin of 1% of the fallback's CRPS), J2 (the
share of readings below each quantile level is no further from its nominal value than the
fallback's plus 0.015), J3 (no CRPS loss against the control on full weather, within 0.5% of the
control's CRPS pooled and 1% per lead band), and J4 (the band is wider when weather is missing). A
lead day is a day of lead time: day 1 is leads of 12 to 35.5 hours and day 14 is 324 to 347.5
hours. A refit is a monthly refitting of the networks, and the decisive months are the 14 refits
from 2025-09 to 2026-10. The control (C) is the current network, refitted by this experiment's
loader on the same refits and seeds. Scores are the continuous ranked probability score (CRPS) in
points of the capacity scale, lower is better, over the 14 decisive months 2025-09 to 2026-10
(791,395 scored rows, 440 days with scored readings, 6 farms, 5 seeds averaged; a scored row is
one farm, one forecast run, and one half-hour, and the capacity scale expresses power as a
percentage of the farm's capacity). Intervals are the 98.75%
block-bootstrap intervals that the plan fixed.

- **Arm A (training-mean fill plus indicators) is 0.0258 worse than C on full weather** (control
  CRPS 2.775). The upper end of the 98.75% interval is 0.0367 against a margin of 0.5% of C's CRPS
  (about 0.014), and arm A fails in all three lead bands (days 1 to 3, 4 to 7, and 8 to 14).
- **Arm B (climatology fill plus indicators) is 0.0162 worse than C** (upper end 0.0268). It passes
  at lead days 1 to 3 and 4 to 7 under the 1% band margin, and fails at lead days 8 to 14 (0.0233
  worse).
- **Arm A beats the fallback (the farm's power climatology) on every masking pattern at every lead
  day.** On whole-run-missing rows its CRPS is about 0.18 below the fallback's 2.94 (the upper end
  is 0.09 below at lead day 1 and 0.07 below at lead day 14). It passes the CRPS test against the
  fallback (J1) and the calibration test (J2) in all 107 combinations of masking pattern and lead
  day. Its share of readings inside the 5% to 95% band is 91.4% at lead day 1 and 90.9% at lead day
  14, against 85.2% for the fallback.
- **Arm B is worse than arm A on whole-run-missing rows.** Its whole-run CRPS is 0.078 higher
  (deciding interval 0.006 to 0.154), so B does not beat A, and one of its 107 combinations fails
  (the 25% share-of-grid-cells pattern at lead day 7).
- **Reusing the previous day's weather run (the stale comparison) is worse than arm A.** Serving's
  rule of 2026-12-02 is to use the latest available run, and control C fed the previous run has a
  pooled CRPS of 2.834 against 2.757 for arm A and 2.929 for the fallback, with 72% of readings
  inside the band. By lead band its CRPS is 2.350, 2.845, and 3.070 (the fallback's is 2.938,
  2.935, and 2.922), so it beats the fallback at lead days 1 to 7 and loses at 8 to 14. The previous
  run covers every lead day from 1 to 13 and none of day 14 (the share of rows it covers is 1.0
  and 0.0).
- **The bands widen when weather is missing, as they should.** The mean 5% to 95% band is 29.5
  points wide on full weather, 31.1 to 32.3 points with 25 to 2 ensemble members, and 49.0 points
  with the whole run missing (arm A). The paired width ratio whole over full is 1.76, 1.70, and
  1.60 in the three lead bands, with lower bounds well above 1.
- **The confirmatory month 2026-11 (41 days with scored readings, 31,088 rows) does not repeat the
  masked-row gain.** J1 fails for both arms in all 107 combinations, and J2 in 38 of 107 for arm A
  and 6 of 107 for arm B. Arm A's CRPS against the fallback is 0.04 lower at lead day 1, but its
  upper bound exceeds the margin, and it is 0.04 higher at lead day 7 and 0.10 higher at lead day
  14, with upper bounds above zero. On that month arm A is better than C on full weather (0.029
  lower pooled), the opposite sign to the decisive months. One month with 41 days of scored readings
  is a small sample, and the page does not read more into it.

The verdict stays "not supported" under the plan's verdict map, which gives that verdict whenever
J3 fails. The scores are of the uncalibrated network. Any production claim waits for stage 2 on the
calibrated forecast.

## Stage 2 result (exploratory)

**A calibrator trained on arm A did not improve the forecast on rows whose weather is missing, and
probably worsened it, so the results favour keeping the uncalibrated arm A for those rows.** This
section is not part of the pre-registered verdict, which stays "not supported". It tests a serving
design that the manager chose after stage 1: use control C (the current network) when weather is
present, and arm A only when weather is missing, so the full-weather loss of stage 1 never applies.
No arm was selected at stage 1, so the stage 2 calibrator trains on arm A only. The calibrator is
the V-clean calibrator of experiment 807 (a study of calibrator losses for solar farms), which adds
`w_missing` (1 when the weather is missing) and `member_share` (the share of ensemble members that
arrived) to its 21 inputs, 23 in all, and trains on arm A's forecasts of earlier months (26 monthly
refits from 2024-10, 5 calibrator seeds).

- **The calibrated forecast still beats the fallback on CRPS.** On rows with the whole weather run
  missing, its CRPS is 0.125 points below the fallback's at lead day 1 and 0.084 below at lead day
  14 (the upper ends of the 98.75% intervals are 0.052 and 0.011 below zero). J1 passes at every
  lead day of the whole-run pattern and fails in one of 107 combinations of masking pattern and
  lead day (the 25% share-of-grid-cells pattern at lead day 7). J2 passes everywhere.
- **The calibrated bands are too narrow on those rows: the tail limits fail at every lead day, and
  the inside-band share falls under 85% from lead day 11.** The share of readings inside the 5% to
  95% band is 85.9% at lead day 1, 84.98% at lead day 11, and 84.2% at lead day 14 (target 85% to
  95%). The share below q01 is 3.4% to 3.5% and the share above q99 is 2.0% to 2.9%, against a limit
  of 1.5%.
- **The band does not widen enough when weather is missing.** The paired ratio of the whole-run
  band width to the full-weather band width is 1.16 at lead days 1 to 3, 0.99 at 4 to 7, and 0.93
  at 8 to 14. J4 therefore fails from lead day 4.
- **Calibration probably worsens arm A's forecast on these rows, and the mechanism was not
  investigated.** Uncalibrated arm A (stage 1) was 0.16 to 0.18 points below the fallback, with 91%
  inside the band and tails within the limits. Calibration worsens arm A's whole-run CRPS by 0.066
  (95% interval 0.012 to 0.122; the deciding 98.75% interval is -0.001 to 0.138 and includes 0). On
  full-weather rows it improves CRPS by 0.268 (98.75% interval 0.196 to 0.340), as in experiment
  807.
- **The confirmatory month 2026-11 (41 days with scored readings) fails J1, and J2 passes in 100 of
  107 combinations.** About 80% of readings are inside the band (80.1% pooled, 79.0% to 82.5% by
  lead day).
- **In December the CRPS gain over the fallback does not appear.** On the same 9,801 rows,
  calibrated whole-run rows have a pooled CRPS of 1.342 and uncalibrated arm A has 1.336, against
  1.278 for the fallback. Calibrated rows are worse than the fallback at lead days 1 to 10 (by 0.107
  at day 1 and 0.005 at day 10) and better at day 11 (by 0.026). Uncalibrated arm A is worse at
  lead days 1 to 11 (by 0.08 to 0.003). The window is 14 days, so it is short evidence.
- **The December check passes the like-for-like comparison.** On the 9,801 rows and 14 valid days
  that experiment 812 scored, control C through the same calibrator gives 96.27% inside and 1.95%
  below q01, within 0.5 points of experiment 812's calibrated 96.449% and 1.888% (gaps 0.18 and
  0.06). The December floor is met (15 days with power; 5 of 6 farms with power on at least half the
  daylight half-hours). Calibrated whole-run rows give 94.4% inside, 1.94% below q01 (over the 1.5%
  limit), and 0.84% above q99. The fallback gives 93.5% inside.
  A later day (1,229 rows, scored separately) shows 98.9% inside for whole-run rows, for the
  calibrated and the uncalibrated forecast and for the fallback alike, from a single day.

**What follows for serving.** The evidence for switching serving to a design that keeps control C
(with its calibrator) when weather is present, and uses uncalibrated arm A when the weather run is
missing, is mixed. On the 14 decisive months uncalibrated arm A meets the coverage and width lines
and beats the fallback by 0.16 to 0.18 CRPS points. That CRPS gain did not appear in the held-back
month 2026-11 or in the 14 days of December, where arm A scores worse than the fallback at most
lead days. Both are short windows.

## Figures and table

**The uncalibrated arm A has a band 1.6 to 1.8 times wider on whole-run-missing rows than on
full-weather rows, and it holds about 91% of readings at every lead day.** The table gives, for each
lead day, the share of readings inside the 5% to 95% band and the mean band width (q95 minus q05) in
points of the capacity scale, over the 14 decisive months. "Whole run missing" means that the
whole ensemble weather forecast of the run is replaced by the arm's stand-in. The last column is
the calibrated forecast of stage 2.

| Lead day | Rows | Inside, full weather (%) | Inside, whole run missing (%) | Inside, fallback (%) | Below q01, whole run missing (%) | Above q99, whole run missing (%) | Width, full weather (points) | Width, whole run missing (points) | Inside, calibrated whole run missing (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 56,807 | 81.6 | 91.4 | 85.2 | 1.4 | 0.6 | 27.8 | 49.1 | 85.9 |
| 2 | 56,770 | 79.8 | 91.3 | 85.2 | 1.4 | 0.6 | 27.9 | 49.1 | 85.9 |
| 3 | 56,741 | 77.2 | 91.3 | 85.2 | 1.4 | 0.6 | 27.9 | 49.1 | 85.9 |
| 4 | 56,667 | 75.2 | 91.3 | 85.1 | 1.4 | 0.6 | 28.3 | 49.1 | 85.9 |
| 5 | 56,611 | 73.3 | 91.3 | 85.2 | 1.4 | 0.6 | 28.6 | 49.0 | 85.8 |
| 6 | 56,564 | 71.7 | 91.2 | 85.2 | 1.4 | 0.6 | 29.1 | 49.0 | 85.6 |
| 7 | 56,527 | 70.3 | 91.2 | 85.3 | 1.4 | 0.6 | 29.6 | 49.0 | 85.5 |
| 8 | 56,497 | 69.6 | 91.2 | 85.3 | 1.4 | 0.6 | 29.9 | 49.0 | 85.4 |
| 9 | 56,459 | 69.3 | 91.1 | 85.3 | 1.4 | 0.7 | 30.2 | 48.9 | 85.3 |
| 10 | 56,420 | 69.4 | 91.1 | 85.4 | 1.4 | 0.7 | 30.5 | 48.9 | 85.2 |
| 11 | 56,382 | 68.7 | 91.1 | 85.4 | 1.4 | 0.7 | 30.7 | 48.9 | 85.0 |
| 12 | 56,348 | 69.1 | 91.1 | 85.3 | 1.4 | 0.7 | 30.9 | 48.9 | 84.7 |
| 13 | 56,317 | 68.7 | 91.0 | 85.2 | 1.4 | 0.7 | 31.0 | 48.8 | 84.4 |
| 14 | 56,285 | 68.2 | 90.9 | 85.1 | 1.4 | 0.7 | 31.2 | 48.8 | 84.2 |

![Share inside the band and band width against lead day, uncalibrated arm A](band_by_lead_day.svg)

**Figure 1: the uncalibrated arm A on rows with the whole run missing keeps its band wide and its
coverage near 91% at every lead day.** The panels show the share of readings inside the 5% to 95%
band and the mean band width, for full weather, 2 of 51 members, the whole run missing, and the
fallback. The 25-member and 10-member lines are not drawn; their numbers are in
`figures_numbers.json` in the private data folder.

![Calibrated against uncalibrated arm A on whole-run-missing rows](calibrated_vs_raw_by_lead_day.svg)

**Figure 2: calibration narrows the band on whole-run-missing rows and pushes coverage under 85%
from lead day 11.** Stage 2 (exploratory), whole-run-missing rows, over the 14 decisive months.

![Day-ahead and 14-day forecasts of farm W1](forecast_examples.svg)

**Figure 3: forecast examples for one farm (W1, a rank label in a private order) and one run.** The
panels show a day-ahead forecast and the 14-day horizon, with the truth, uncalibrated arm A on full
weather and with the whole run missing, and the fallback. Times are hours after the run origin.

![Training and validation loss of arms A, B, and C](loss_curves.svg)

**Figure 4: training and validation loss of arms A, B, and control C** for one refit and seed
(seed 310, the refit of 2026-10-01). Solid lines are the training loss and dashed lines are the
validation loss on held-out weeks. The best epoch of each stored network is marked.

## Pre-registered design

**The forecaster is arm A2 of experiment 795, refitted monthly on the same rows as experiments 795
and 812.** A2 trains on analysis weather and forecasts from the ensemble-mean weather. Its 11 inputs
are 8 weather columns (`ghi_mean`, `temp_mean`, `wind_mean`, `relative_humidity`, `precipitation`,
`pressure_surface`, `pl_mean` (the physics-lite power of experiment 666), and `cell_mean` (the
physics-lite cell temperature)) and 3 sun-position columns (`elevation_deg`, `azimuth_sin`,
`azimuth_cos`). The sun-position columns are never missing, because they are computed from the
clock. The network is a mixture of three Gaussians whose centre is `pl_mean`.

**Each farm reads exactly one grid cell, so "a share of H3 cells missing" reduces to "a share of
farm-run pairs missing".** The A2 tables hold one nearest cell per farm and the mean over 51 members
only. Losing a cell therefore means losing the farm's weather for that run, which is the same
row-level mask as a missing run, applied to an independent share of farm-run pairs instead of every
farm. The experiment reports this as the cells pattern and checks that its masked rows score the
same as the whole-run rows of the same pairs. A farm that read several cells could degrade
partially; this network cannot.

**Five masking patterns are implemented, each a deterministic function of the run, the farm, and the
lead.** A masked weather value is replaced by the arm's fill (below). Training masks are drawn from
a hash of the fit's seed, the run, and the farm, so arms A and B (which share seeds 310 to 314) see
the same masked training rows. Scoring masks and member-noise draws depend only on the run, the
farm, the lead, and the pattern parameter, never on the seed or the arm, so every arm and F score
the same masked rows.

- **Whole run missing:** all 8 weather columns of every lead of one run are missing.
- **Leads past a cut-off:** the 8 weather columns are missing at leads of `c` hours or more, with
  `c` in 96, 168, and 240 hours.
- **Short run:** the run reaches only `c` hours, with `c` in 24 and 48 hours (the same mask as a
  cut-off, at the short end; the two are reported separately because they are different faults).
- **Share of cells:** a share `p` of farm-run pairs is missing entirely, with `p` in 0.25, 0.5, and
  0.75.
- **Share of members:** `k` of the 51 members survive, with `k` in 25, 10, and 2. The tables hold
  member means and standard deviations only, so the mean over `k` members is simulated as the stored
  mean plus a Gaussian draw whose variance is the stored standard deviation squared times `(1/k -
  1/51) * 51/50` (the sampling variance of a mean of `k` of 51 members drawn without replacement).
  The columns `ghi_mean`, `pl_mean`, and `cell_mean` are strongly correlated across members, so they
  share one draw (cell temperature takes the same sign as the irradiance); every other column takes
  its own draw; `pressure_surface` has no stored standard deviation and is left unchanged. In
  training the draw perturbs analysis values, which have no members, so it is a stand-in for the
  noise that ensemble means carry. **The members pattern is therefore approximate and is reported,
  not decisive: no pass line depends on it.** The draws depend only on the row's run day, farm,
  lead, and `k`, never on the seed or the arm.

**Three arms are fitted.** Control C is experiment 795's unedited `train_and_forecast`, run through
this experiment's loader on the same refits and seeds, with no masking and 11 inputs. Arms A and B
differ in what replaces missing weather. Both arms add the same extra inputs: `w_missing` (1 where
the 8 weather columns are missing, else 0) and `member_share` (the share of members missing, 0 where
all are present).

- **Arm A, input masking.** A missing column takes the mean of that column over the training rows
  with full weather, so it standardises to zero. A missing `pl_mean` also takes that mean, so the
  mixture centre is a constant. The network has 13 inputs.
- **Arm B, weather climatology as a stand-in.** A missing column takes the farm's climatological
  mean of that column for the row's day of year and half-hour, and 8 extra inputs carry the
  climatological standard deviation of the same columns (0 where the weather is present). The
  network has 21 inputs. The climatology is built from the analysis weather of the refit's training
  rows only, by day of year (a 31-day circular window, centred on the day) and half-hour, per farm.
  Each training row's own value is removed from its climatology before the fill (leave-one-out), so
  the fill never contains the value it replaces. The page prints, for every refit, the smallest
  number of values behind any day-of-year and half-hour cell that a row looks up, and the share of
  rows whose cell needed a window of 61 or 121 days instead of 31 days (a cell takes the narrowest
  window with at least 5 values). The analysis weather starts on 2024-03-31, so the cells of the
  earliest refits rest on 1 to 2 years, and the page says so.

**Training adds a masked copy of every training row.** The training and stopping rows are the
original rows (full weather, indicators 0) plus one masked copy, in which each run draws one pattern
and one parameter: 25% full weather (copy equals the original), 20% whole run, 15% cut-off, 10%
short run, 15% cells, and 15% members, with the parameters drawn uniformly from the values above.
The mask is fixed once per fit, not redrawn per epoch. Early stopping uses the stopping window's
original and masked copies together. The input standardisation (mean and standard deviation) uses
the original rows only, so full-weather rows standardise exactly as in the control.

**The weather at every masked or unmasked row comes from the row's own run, so no weather looks
ahead of the forecast origin.** A masked row can only lose information. The climatology of arm B
uses only analysis weather at half-hours before the refit's cut-off (the refit minus one day); a
test asserts this. The fallback F uses power up to the same cut-off.

**The stop line is 10 GPU-process-hours and the warn line is 8.** The arithmetic, at about 70
seconds per masked fit and 35 seconds per control fit: stage 1 is 2 arms x 15 refits (14 decisive
and the 2026-11 confirmatory month) x 5 seeds = 150 fits (2.9 h) plus control C, 15 x 5 = 75 fits
(0.7 h), so 3.6 h. Stage 2 for the winning arm adds the 11 refits of 2024-10 to 2025-08 that stage 1
did not fit, 11 x 5 = 55 fits (1.1 h), because experiment 807's calibrators train on 26 monthly
refits (130 fits in all, 75 of them already fitted at stage 1), and the December refit at 2026-12-01
with 10 seeds (0.2 h) plus a December control C (0.1 h), so 1.4 h. The calibrator fits are CPU work
(experiment 807's calibrator is 2,156 parameters). The total is about 5 GPU-process-hours. The stop
line reads the GPU time log before each job, so it can undercount (the data loading and any crashed
job are not logged) and can overshoot by one job per worker; the page states the logged total and
the wall time beside it. The experiment uses cores 8 to 13, one BLAS thread per process, one GPU
process at a time, a 12 GB memory cap per fit, and `taskset` on those cores only.

## Pre-registered scoring

**Rows and truth.** The rows are the daylight half-hours with a lead below 348 hours of experiment
795's tables (the `daylight` flag and the lead filter that A2 trains on), scored on each refit's own
month. The truth is the cleaned power over the refit's capacity scale. Control C is the unmasked
network refitted at seeds 310 to 314. Every arm forecast is the five-seed mean of the sorted
quantiles, capped at 1.025 times the capacity scale. The lead day of a row is the lead in hours
minus 12, divided by 24, rounded down, plus 1, so lead day 1 covers leads of 12 to 35.5 hours and
lead day 14 covers leads of 324 to 347.5 hours. The scorer asserts that every scored row has a lead
day from 1 to 14.

**The fallback F is the month-by-half-hour quantiles of the farm's cleaned power (experiment 785's
`climatology()`) up to the refit's cut-off.** F is scored on the same masked rows as each arm. The
scorer asserts that arms A, B, C, and F cover identical row keys and identical row counts in every
configuration. No mask or noise draw depends on the seed or the arm, so every arm and F see the same
masked rows.

**Scored configurations.** Each masking pattern and parameter above is one configuration. In the
whole-run, cut-off, short-run, and cells configurations, the scored rows are the masked rows. In the
members configurations, every row is scored. The full-weather configuration (no mask) scores arms A
and B and the control on every row. Control C also scores the whole-run rows with the previous day's
run as its weather (serving's "latest available run" rule of 2026-12-02), and the page reports that
comparison per lead day beside F and arms A and B. The comparison is reported and is not a pass
line. It covers only valid times that the previous run still reaches (a valid time past the previous
run's last lead has no stale forecast), and the page prints the share of rows it covers per lead
day.

**Intervals are 95% block bootstrap intervals with one day of valid time per block,** paired across
arms on the same rows, with 20,000 resamples, pooled over the 14 decisive refit months and six farms
(2026-11 is scored separately). There are 4 pass lines tested per arm, so the page reports each
interval at the 1 - 0.05/4 level (98.75%) as the deciding level and the 95% level beside it.

### Pre-registered judge

**Stage 1 only picks the arm.** Production ships A2 followed by the V-clean calibrator, and the
uncalibrated A2 band is overconfident on full-weather rows (experiment 812 measured the calibrated
band as too wide and its predecessor as too narrow). Coverage and widening at stage 1 are therefore
diagnostics of the uncalibrated network. Lines J1 to J4 are pass lines at stage 1 for choosing
between arms A and B, and **stage 2 reruns J1 to J4 and the coverage lines on the calibrated
forecast, which is the only result that supports a production claim.**

- **J1, CRPS against the fallback.** For each lead day 1 to 14 and each masked pattern (whole run,
  cut-off at 96, 168, and 240 hours, short run of 24 and 48 hours, and cells), arm X passes at that
  lead day if the upper end of the interval of (CRPS of X minus CRPS of F) is at most 1% of F's CRPS
  (a non-inferiority margin). Arm X passes J1 if it passes at every lead day of the whole-run
  pattern and at every lead day that has rows of each other masked pattern.
- **J2, calibration of the 13 quantiles, per lead day.** On the same rows, the calibration error of
  a lead day is the mean over the 13 levels of the absolute gap between the share of readings below
  the quantile and its level. Arm X passes J2 if its error is at most F's error plus 0.015 at every
  lead day of the whole-run pattern and of each cut-off and short-run pattern that has rows at the
  lead day. J2 is judged on the point estimates, and a lead day with fewer than 500 rows for a
  pattern is not judged (the page lists it). J1 uses the same row minimum.
- **J3, no loss on full weather.** Arm X passes J3 if the upper end of the interval of (CRPS of X
  minus CRPS of C) on full-weather rows is at most 0.5% of C's CRPS pooled over lead days, and at
  most 1% of it in each of the bands of lead days 1 to 3, 4 to 7, and 8 to 14.
- **J4, the band widens, on rows that stay fixed.** The band width is q95 minus q05, in points of
  the capacity scale. A masked row's input does not depend on the rest of its run, so the whole-run
  forecast of a row is the same whatever cut-off made it masked. The ratio of arm X's band width on
  the whole-run forecast to its band width on the full-weather forecast is therefore taken on the
  same rows, paired, for each lead band (days 1 to 3, 4 to 7, 8 to 14) and each pattern's masked
  rows. At stage 1 arm X passes J4 if the lower end of the 98.75% interval of that ratio exceeds
  1.00 in every lead band of every pattern. At stage 2 the bound is 1.00 in lead bands days 1 to 3
  and 4 to 7 and 0.98 in days 8 to 14, because the calibrated full-weather band is already near
  climatological width at long leads, so a true ratio near 1.00 would fail a bound of 1.00 by
  construction. The page also plots band width and coverage against the share of members missing (0,
  0.51, 0.80, 0.96, and 1 for a whole run missing) on the one fixed row set of all rows, for every
  arm. That plot is diagnostic and no pass line depends on it, because the members pattern is
  approximate.
- **Coverage lines (diagnostic at stage 1, tested at stage 2).** The lines are 85% to 95% of
  readings inside the 5% to 95% band at every lead day, and at most 1.5% below q01 and at most 1.5%
  above q99 on masked rows. Stage 1 reports them for the uncalibrated forecasts of arms A, B, and C
  and tests only that arm X's inside-band share on masked rows is at least that of F's (F is the
  reference for what today's fallback achieves).

**Verdict map.** `invalid` if a gate fails (the control reproduction gate at 2026-11-01 seed 310,
the scorer's reproduction of experiment 812's December numbers, the leakage test, or the mask
determinism test). At stage 1 an arm is `selected` if it passes J1 to J4. If both are selected, arm
A wins unless arm B's whole-run CRPS is lower than arm A's by more than 1% of A's CRPS with an
interval that excludes that margin. If no arm is selected because J1 or J3 fails, the verdict is
`not supported`, since a failed J1 or J3 is evidence against the hypothesis. If J2 or J4 alone fails
at stage 1, stage 2 still runs for the arm with the fewer failures, because the calibrator may
repair them. The final verdict follows stage 2 on the calibrated forecast of the selected arm over
the 14 decisive months: `supported` if it passes J1 to J4 and the coverage lines at every lead day;
`partly supported` if it passes J3 and J4 and fails J1, J2, or a coverage line only at lead days 11
to 14; `not supported` otherwise. The December check and the 2026-11 month confirm and never raise a
verdict. If the December floor fails, the December result is reported as `inconclusive` and the
verdict stays. If the floor holds and a December coverage line fails, the verdict drops one step
(`supported` to `partly supported`, `partly supported` to `not supported`) and the page says so. A
winning arm is a candidate for production, and the page states what the bundle must carry: for arm
A, the fill rule (the training-mean of each weather column and the `w_missing` and `member_share`
inputs, 13 inputs in all); for arm B, those inputs plus a climatology table of 8 means and 8
standard deviations per farm for 366 days and 48 half-hours (about 270,000 values per farm, so about
1.6 million values for six farms). The page also says how serving would set `w_missing` and
`member_share`.

### Stage 2, calibrated forecast (required for any production claim)

**Stage 2 follows experiment 807's cross-fitting and then checks December.** For each of the 14
decisive origin months and the confirmatory month of 2026-11, the calibrator trains only on the
selected arm's A2 forecasts of earlier months (valid time before the fold's refit minus one day, the
807 fold rule), and the calibrator's own weather inputs are masked in step with the A2 inputs: the
four member standard deviations (`ghi_sd`, `temp_sd`, `wind_sd`, `pl_sd`) take their training-mean
value on every row whose weather is missing. That rule works on rows, so it applies in the same way
under the whole-run, cut-off, short-run, and cells patterns. Under the members pattern the stored
standard deviations are kept (the tables hold no member-level values), which is approximate.
`w_missing` and `member_share` join its 21 inputs. The calibrator's training rows contain
full-weather and masked rows in the proportions of the A2 training. It needs the arm's A2 forecasts
of the 26 monthly refits from 2024-10 to 2026-11 (130 fits at 5 seeds; stage 1 fitted 75, so 55
more). J1 to J4 and the coverage lines are then scored on the calibrated forecast over the 14
decisive months, with F as the benchmark, and over 2026-11 separately. The December check follows:
the selected arm is refitted at 2026-12-01 (10 seeds), the runs of 2026-12 are forecast with the
December inputs of experiment 812 under each masking pattern, and the coverage lines of experiment
812 are applied. Before any masked December score, the scorer reproduces experiment 812's published
December numbers (96.449% of readings inside the 5% to 95% band and 1.888% below q01, over 9,801
rows and 14 valid days) from 812's stored forecasts to 3 decimals, and a December control C refitted
by this experiment lands within 0.5 points of those shares. The evidence floor is defined on rows
that can exist: at least 10 distinct valid days, and at least 4 farms with observed power on at
least 50% of the daylight half-hours that the scored rows cover, from 2026-12-01 to the last valid
time with observed power at any farm (one pooled date). If either floor fails, the December result
is `inconclusive` (see the verdict map).

## Checks and smoke test

**Pre-registered checks.** (i) The control reproduction gate: control C (experiment 795's unedited
`train_and_forecast`) refitted through this experiment's loader at 2026-11-01, seed 310, matches
experiment 795's stored 11-level table to 1e-4 of the capacity scale, and the 13-level read-out of
the stored network matches experiment 666's 11-level function at the 11 stored levels. (ii) Mask
determinism: the same seed, run, and farm give the same training mask, and the scoring masks and
member-noise draws are identical for every seed and arm. (iii) Leakage: no weather column of a row
comes from another run, and the climatology of arm B uses no half-hour at or after the refit's
cut-off. (iv) A synthetic check: with `w_missing` = 1 and a constant fill, a network's quantiles do
not change when the masked columns' original values are changed. (v) The synthetic world gallery is
not needed (no simulated power). The page plots, for each pattern, the fill values of arms A and B
against the true weather, and day-ahead and 14-day forecasts with and without masked weather. Every
figure that shows a farm's power uses ranked farm labels in a private order and times relative to
the run origin (hours after the run), never a calendar date.

**Smoke test, after the code review and before the first fit that produces a quoted number.** One
epoch of each arm on one farm and one refit, on the real device and files, with output under
`.claude/scratch/`. The smoke target is the refit's stopping-window rows (the last 61 days before
the cut-off, which the fit also uses for early stopping), never the refit's own month, and the
scorer refuses a smoke fit table that holds a valid time at or after the cut-off. The scoring and
figure code run on those rows only. A one-farm, one-epoch scratch run that scored a month's rows was
made before this rule was written into the code. No number from it is quoted anywhere, and the
write-up's Method section records it as a procedural breach.

**Data folder.** `data/ml-experiments/00813-solar-farm-nn-missing-weather-training/`. Nothing is
written into the data folder of an earlier experiment.

## Reading earlier advice

The plan follows the advice of experiment 812 to define the evidence floor on daylight half-hours,
to read the lower tail by farm before widening the band, and to archive each month's 13-level A2
forecasts for the calibrator. It departs from nothing in the earlier advice that bears on weather
inputs.

## Checks

- **Median minus mean forecast, per farm:** not computed. The scored quantity is the 13-level
  quantile table, which holds no mean, and the experiment does not change the spread's effect on
  the median.
- **Error of the median forecast beside the CRPS contrasts:** the scorers store the median's mean
  absolute error. On full weather over the 14 decisive months it is 11.42 for arm A and 11.41 for
  control C (points of the capacity scale), so the median agrees with the CRPS in showing a small
  loss.
- **Audit triggers:** the skill's trigger 5 (a nested arm beats the arm that contains it) fired,
  because the uncalibrated arm A beats the calibrated arm A on whole-run rows. It is the finding of
  stage 2, and the audit is the stage 2 comparison itself (calibrated minus uncalibrated CRPS with
  an interval). Trigger 7 (a later experiment's design depends on this result) is open: serving
  design work depends on the exploratory stage 2.
- **Leakage:** every weather input of a row comes from its own run; arm B's climatology uses no
  half-hour at or after the refit's cut-off (leave-one-out within the training rows); the stage 2
  calibrator trains only on valid times before the fold's refit minus one day.
- **Control reproduction gate:** control C through this experiment's loader matches experiment
  795's stored table at the 2026-11-01 refit, seed 310, on 37,845 rows (maximum gap 0.0, limit
  1e-4).
- **Data bugs found:** (1) training rows hold daylight half-hours only, so some day-of-year by
  half-hour climatology cells had no values (fixed with a 31-, 61-, and 121-day window and a
  fallback cell); (2) importing experiment 807's A2 prediction module hid the GPU through
  `CUDA_VISIBLE_DEVICES` (fixed by copying the two read-out functions); (3) the December input
  tables of experiment 812 stop at 2026-12-13, a day short of the live observed power (fixed by
  joining the live power); (4) experiment 812's December score reads the live power, so it now
  scores 11,030 rows over 15 valid days instead of its published 9,801 over 14 (fixed by cutting
  valid time at 2026-12-14 14:00 UTC, the time that returns 9,801 rows).

## Method

### Architecture

- **The network is arm A2 of experiment 795:** a mixture of three Gaussians whose centre is the
  physics-lite power `pl_mean` of experiment 666, with 11 inputs (8 weather columns and 3 sun
  columns) and no lead input. Control C is this network unchanged and has 11 inputs.
- **Arm A has 13 inputs.** Missing weather is replaced by the training mean, and two indicators are
  added: `w_missing` (1 when the weather is missing) and `member_share` (the share of ensemble
  members that arrived).
- **Arm B has 21 inputs.** Missing weather is replaced by the leave-one-out mean of the farm's
  weather at that day of year and half-hour, the 8 climatological standard deviations are added,
  and so are the same two indicators.
- **The stage 2 calibrator is experiment 807's V-clean calibrator,** which rescales the offsets of
  the 12 quantiles from the median and keeps the median.
- **No input looks ahead of the run:** the weather of a row is the ensemble mean of its own run.

### Training regime

- **Data:** six metered solar farms, daylight half-hours with a lead below 348 hours, the same rows
  as experiments 795 and 812, trained on analysis weather (CAMS and ERA5) and forecast from the
  ensemble mean.
- **Masks:** a masked copy of every training row is added. Per run one of five masking patterns, or
  full weather, is drawn (full weather 0.25, whole run missing 0.20, leads past a cut-off 0.15, a
  short run 0.10, a share of grid cells 0.15, a share of ensemble members 0.15) with parameters
  cut-off 96, 168, or 240 hours, short run 24 or 48 hours, cell share 0.25, 0.5, or 0.75, and
  members kept 25, 10, or 2 of 51. Each farm has one grid cell, so a share of cells is a share of
  farm-run pairs.
- **Fits:** 3 arms (A, B, C) at 15 monthly refits (2025-09 to 2026-11) and 5 seeds (310 to 314),
  plus arm A at 11 earlier refits (2024-10 to 2025-08) for the calibrator, plus arm A and control C
  at 2026-12-01 with 10 seeds. GPU time is 3.83 process-hours (stop line 10).
- **Stage 2:** the calibrator trains per fold on arm A's earlier forecasts (valid time before the
  fold's refit minus one day), stops on the last 61 days of that pool, drops exact-zero rows, and
  is averaged over 5 seeds. It trains on five-seed means and is applied to ten-seed means in
  December.

### Measurement

- **Rows and truth:** daylight half-hours with a lead below 348 hours, scored on each refit's own
  month, against the cleaned power over the capacity scale; 14 decisive months (2025-09 to
  2026-10) and the confirmatory month 2026-11 reported separately; December 2026 as a final check.
- **Lead day:** floor of (lead in hours minus 12) over 24, plus 1. Day 1 is 12 to 35.5 hours and day
  14 is 324 to 347.5 hours.
- **Benchmark:** the fallback F, experiment 785's month by half-hour power climatology up to each
  refit's cut-off.
- **Metrics:** CRPS from the 13 delivery quantiles in points of the capacity scale, the share of
  readings inside the 5% to 95% band, shares below q01 and above q99, and the mean band width.
- **Pass lines:** J1, the upper end of the 98.75% interval of the paired CRPS difference to the
  fallback is at most 1% of the fallback's CRPS; J2, the calibration error is at most the fallback's
  plus 0.015; J3, no CRPS loss against control C on full weather (0.5% of C's CRPS pooled, 1% per
  lead band); J4, the paired ratio of whole-run to full-weather band width has a lower bound above
  1.00 (0.98 at lead days 8 to 14 in stage 2). The coverage line asks for 85% to 95% inside the band
  and at most 1.5% below q01 and above q99.
- **Intervals:** block bootstrap, one valid day per block, 20,000 resamples, paired across arms;
  98.75% is the deciding level (Bonferroni across four lines) and 95% is reported beside it.
- **Simulated member noise:** the stored tables hold no member-level values, so the members
  patterns draw noise from the stored member standard deviations; no pass line depends on it.

## Files

- `ml-experiments/00813-solar-farm-nn-missing-weather-training/e00813_common.py`: paths, constants,
  time log, and failure guard.
- `e00813_masks.py`: the mask patterns, the climatology, and the input design of each arm.
- `e00813_readout.py`: the 13-level read-out of the mixture (copied from experiment 807).
- `e00813_fit.py`: fits arms A, B, and C, writes five configurations per fit, and runs the control
  reproduction gate.
- `e00813_fallback.py`: writes the fallback quantiles for each refit.
- `e00813_score.py`: stage 1 scorer and verdict map.
- `e00813_phases.sh`: stage 1 launcher, with review markers and the GPU stop line.
- `e00813_s2_cal.py`, `e00813_dec_fit.py`, `e00813_s2_score.py`, `e00813_s2_phases.sh`: stage 2
  calibrator fits, December fits, scorer, and launcher.
- `e00813_figures.py`: the figures and the lead-day table.
- `test_e00813_*.py`: unit tests of each script.
- Data (not committed): `data/ml-experiments/00813-solar-farm-nn-missing-weather-training/`
  (`fits/`, `fallback/`, `models/`, `scores/`, `stage2/`, `logs/`), read from experiment 795's
  tables and experiment 812's December inputs; the stage 2 markers are in
  `data/ml-experiments/00813-stage2-markers/`.

## Departures from the plan

- **Stage 2 ran on arm A although no arm was selected at stage 1.** The plan said "the selected
  arm", and the manager chose arm A.
- **Planned outputs not produced:** the coverage and width plot against the share of members
  missing, the plot of the fill values against the true weather, the list of lead days under 500
  rows (the judge files hold it as `lead_days_under_minimum_rows`), and score tables for the
  cut-off, short-run, and cells patterns beyond the J1 and J2 counts.
- **A one-farm, one-epoch scratch run scored a month's rows before the smoke rule was written.** No
  number from it is quoted.
- **The stage 2 smoke test wrote `december_reproduction_812.json` and one failure file into the real
  data folder.** The file holds experiment 812's reproduction only, and the real run checks it
  against the recomputed shares.
- **One `.py` edit followed the smoke review** (December targets read the live observed power), and
  the reviewer's delta check passed it.
- **The 2026-11 refit ran through the calibrator in the smoke** for a memory check, with no scores
  read from it.
- **`pyproject.toml` gains an import-not-found override** for this experiment's folder, because
  experiment 785's module does not resolve for `ty`.
