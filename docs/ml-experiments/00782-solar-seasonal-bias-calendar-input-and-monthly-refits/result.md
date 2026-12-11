---
id: "00782"
slug: solar-seasonal-bias-calendar-input-and-monthly-refits
title: >-
  Does the solar neural network's seasonal bias, high in spring and low in autumn, go away with
  monthly refits, with a calendar input (the sine and cosine of the day of year), or with both?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
  - calibration-and-uncertainty
status: finished
kind: other
date: 2026-12-11
size: >-
  Anything else. (1) Stores private Parquet fit tables (quantiles per refit and seed), fitted-
  network
  state files, and per-epoch loss histories in the data folder only. (2) More than one design would
  test the hypothesis: four separately fitted arms (one per cadence and input set), or two fitted
  families whose forecasts are served under both cadences (chosen, because a monthly refit's
  network, scored on the origins of its first, second, and third month, is exactly what a quarterly
  refit would have served, so one set of fits answers every question and also separates refit age
  from season). (3) Spans code from experiments 666, 742, 745, and 775, whose input tables, fit
  loop, and scoring functions this folder imports, and whose callers are listed in those
  experiments' Files sections. (4) Touches no serving path, no degradation rule, and no production
  package. (5) Changes no contract. Reviews: a fresh Opus review of this plan, then the full tier
  (markers `code_review`, `smoke_review`, and `fixed_code_review`, each by a fresh Opus agent), an
  Opus review of the write-up against the printed report, and a Sonnet prose review.
hypothesis: >-
  At least one of three changes removes the seasonal bias. The median forecast of production's
  solar network (network PLP on production's half-hourly upsampler, 20 seeds) at the six metered
  solar farms is too high in spring and too low in autumn because the network has no calendar
  input and refits only once a quarter. A calendar input (the sine and cosine of the day of the
  year, two extra columns) lowers the seasonal bias, measured as the mean over calendar months of
  the absolute monthly mean error of the median on daylight half-hours, by at least half. Monthly
  refits alone lower it by less than a fifth, because the bias is already present in the month
  that a refit serves first. Neither change raises the daylight continuous ranked probability
  score (CRPS) by 0.02 points of capacity or more, and the verdict rule asks only whether at least
  one of the three arms removes the bias.
prediction: >-
  Written before any fit of this experiment. The control is the quarterly cadence without the
  calendar input (arm Q0). (1) In the development block (valid times from 2025-11-01 to before
  2026-07-01), Q0's seasonal bias SB is between 2.0 and 3.5 points of capacity. (2) Refit age adds
  little: the mean absolute error of the median at refit age 2 months minus the one at age 0
  months, averaged over calendar months, is between -0.3 and +0.7 points, and its interval
  includes zero. (3) Arm M0 (monthly refits, no calendar input) lowers SB by 0% to 20%. (4) Arm QC
  (quarterly refits, calendar input) lowers SB by 40% to 70%, arm MC (monthly refits, calendar
  input) by 40% to 75%, and the interval of MC minus QC includes zero. (5) Every arm's daylight
  CRPS differs from Q0's by less than 0.02 points of capacity, and no arm's share of observations
  above q99 falls below 0.5%. (6) The placebo arm NP (a calendar pair whose day of the year is
  permuted) lowers SB by less than 15%. (7) Predicted verdict: `partly supported`, because the
  autumn half of the bias lies in the confirmatory block, where the interval will be wide. The
  control's confirmatory numbers were seen in the table below before this prediction was written,
  so the confirmatory block is sealed for the three treatments only.
decision_rule: >-
  Written before any fit. Rows: daylight half-hours at the six metered solar farms (sun above the
  horizon at the half-hour's midpoint, experiment 745's rows), at every lead from 0 to 14 days,
  grouped by the calendar month of the origin date, so that every origin month has all its leads and
  the refit age (whole months from the refit to the origin's month) is exact. Origins whose 14 days
  are not fully observed are dropped from every arm. Error: 100 times (q50 minus observed power)
  over the farm's stored effective capacity (one constant per farm), in points of capacity,
  positive when the median is too high. E(m) is the pooled mean error over the half-hours with sun
  elevation of 5 degrees or more of origin month m. SB is the mean of |E(m)| over the months of a
  block; SB_high is the same over the pre-registered high-bias months (origin months February to
  April in the development block and August to October in the confirmatory block). Dawn and dusk
  half-hours (elevation under 5 degrees) are reported apart and enter no verdict. Development
  block: origins from 2025-11-01 to 2026-06-16, so that every valid time is before 2026-07-01 (8
  months). Confirmatory block: origins from 2026-07-01 to the last origin with 14 observed days,
  scored once, after the development report is committed; origins from 2026-06-17 to 2026-06-30
  belong to neither block. Arms: Q0 (control), M0, QC, and MC. The development family holds 13
  deciding intervals, so each is two-sided at 99.615% (1 - 0.05/13): SB of M0, QC, and MC minus SB
  of Q0 (3); the daylight CRPS, the q01 pinball loss, and the upper-tail loss T of M0, QC, and MC
  minus the same metrics of Q0 (9); and the age contrast A, the mean over the 8 development months
  of |E(m)| at refit age 2 minus |E(m)| at refit age 0 in family N0 (1). T is the mean of the q95
  and q99 pinball losses on forecast-clear day-ahead rows, as in experiment 775. Intervals come
  from 100,000 resamples of 7-day blocks of origins, stratified by origin month so that every month
  keeps its own blocks, paired on run and valid time; the scorer prints the number of distinct
  resamples. The confirmatory block tests only the arm that the development block names best, at
  95% (two-sided). An arm passes the harm guard in a block when the upper end of its CRPS interval
  is below +0.02 points, the upper end of its q01 interval is below +0.05, the upper end of its T
  interval is below +0.05 (the solar-v1 tolerances), and its pooled share above q99 stays at or
  above 0.5%; a guard whose interval is wider than its limit is undecided and counts as failed.
  A treatment removes the seasonal bias in a block when its SB is at most half of Q0's SB, the upper
  end of its SB-difference interval is below zero, and it passes the harm guard. Verdict, first
  match: (a) a control fails (the identity check of the fit script against experiment 745's own
  script
  rerun on the current lock, the reproduction check of Q0 against experiment 745's PM30 on the
  development block within 0.03 points of CRPS and within the half-width of the placebo's SB
  interval, the look-ahead test, or fewer than 3 non-empty blocks in a development month):
  `inconclusive`, and the run stops; (b) at least one of M0, QC, and MC removes the seasonal bias in
  the development block, and the best arm lowers SB by at least 25% with the interval's upper end
  below zero and passes the harm guard in the confirmatory block: `supported`; (c) at least one arm
  lowers SB in the development block with the interval's upper end below zero, but removes less than
  half of it, fails the confirmatory block, or removes half of it and fails the harm guard (the
  headline then says so): `partly supported`; (d) every other case: `not supported`. If the
  maintainer's exception for valid times after 2026-07-01 is refused, the confirmatory block is not
  scored and `partly supported` is the highest verdict. The best arm is the arm of the highest
  verdict with the lowest SB. Contrast A, the interaction (MC minus QC) minus (M0 minus Q0), the
  table by origin month and refit age, and the placebo arm NP explain the result and decide nothing.
  The smallest gain worth porting is zero: monthly refits are the production cadence from 2026-12-01
  (so M0 adds no cost), and the calendar input adds two columns to a network that is refitted
  anyway. No arm, month, or threshold changes after the first score of a block; a change after it is
  post hoc and labelled so.
benchmark: >-
  Arm Q0, which is the fresh 20-seed refit of experiment 745's arm PM recipe served quarterly, and
  experiment 745's stored 30-seed forecast PM30 as an independent reproduction of Q0; month-by-
  half-hour climatology from experiment 745's scorer.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  SB (mean over calendar months of the absolute monthly mean error of the median, points of
  capacity, daylight half-hours with sun elevation of 5 degrees or more); the daylight CRPS (11
  levels); the normalised MAE of the median; the pinball loss at q01, q05, q95, and q99; T; the q99
  exceedance share; all in points of the stored effective capacity.
verdict: not supported
best_arm: >-
  None. No arm lowered SB in the development block, so the decision rule scores no confirmatory arm.
  Monthly refits without the calendar input (M0) came closest in the post hoc confirmatory scoring,
  at SB 5.12 against 5.29 for the control, with a 95% interval of -0.30 to +0.00.
headline: >-
  None of monthly refits, a calendar input, or both lowered the seasonal bias of the solar
  network's median in the development block (origins from 2025-11-01 to 2026-06-16). SB, the mean
  over 8 origin months of the absolute pooled error of the median, was 3.19 points of capacity for
  the control (quarterly refits, no calendar input) and 3.28 for monthly refits (+0.08, 99.615%
  interval -0.13 to +0.32), 3.81 for quarterly refits with the calendar input (+0.61, +0.04 to
  +1.09), and 3.58 for monthly refits with the calendar input (+0.38, -0.03 to +0.87). Contrast A,
  SB at refit age 2 months minus SB at age 0 months in the family without the day of the year, was
  +0.17 points (-0.29 to +0.42), so refit age explains little. Post hoc, the autumn error of the
  control was -7.5 points in
  September and -10.3 in October, and no treatment arm moved SB in the four confirmatory months
  (July to October) by more than 0.16 points.
lessons: >-
  The seasonal bias does not belong to the age of the fitted network, because the error of the
  median in March is +8.9, +7.9, and +8.0 points at refit ages 0, 1, and 2 months in the family
  without the day of the year. The calendar input made the spring error larger (February +3.6 to
  +5.5 and March +7.9 to +10.3 points, control to quarterly refits with the calendar input; +9.4
  with monthly refits), and the
  permuted-calendar placebo (NP) had a lower SB than the true calendar input on the same 5 seeds
  (-0.44, -1.04 to -0.07), so the calendar input did not act as a season. The refit cadence and a
  calendar column are therefore ruled out as the cause; the weather inputs, the physics-based
  power estimate, the stored capacity, the observed power, and the single spring of training data
  remain untested candidates. The experiment has one test year, so the numbers cannot
  separate a systematic season from that year's weather.
take_home_message: >-
  The solar forecast's median runs too high in spring and too low in autumn, by 8 points of
  capacity in March and 10 points in October, and refitting the network every month or giving it
  the day of the year does not remove the error. The error is the same whether the network was
  fitted 0, 1, or 2 months before, so the fault does not lie in the refit schedule or a calendar
  column, and the next experiment should test the weather inputs, the physics-based power
  estimate, and the stored capacity.
advice:
  - >-
    Do not add a day-of-year input to the solar network to remove the seasonal bias of the median;
    it raised February error by 1.9 points and March error by 1.5 points (arm MC; 2.4 for arm QC)
    against the control in the development block.
  - >-
    Keep the monthly refit cadence for the solar network on grounds other than the seasonal bias;
    refit age changed SB by +0.17 points (-0.29 to +0.42, contrast A), and in the post hoc
    confirmatory months monthly refits lowered daylight CRPS by 0.024 points (-0.033 to -0.014).
  - >-
    Look for the cause of the spring over-forecast and the autumn under-forecast in the weather
    inputs (cloud and irradiance products) and in the training years, with a test that holds the
    refit cadence and the calendar input fixed.
  - >-
    Fit the same recipe on the current dependency lock before comparing with a stored fit, because
    experiment 745's stored fit differs from a rerun of its own script by a mean of 1.3% of capacity
    in q50 (torch 2.14.1 against 2.15.0).
production_status: not-for-production
adopted_in: none
---

We asked whether a seasonal error in the solar forecast goes away when the forecast is refitted more
often or is given the time of year. The forecast comes from a neural network that predicts the
output of six metered solar farms, and its median forecast runs too high in spring and too low in
autumn. We refitted the network every month 14 times, trained a second version that also receives
the sine and cosine of the day of the year, and scored each refit's forecasts for the month it was
made and the two months after, which separates the age of a fitted network from the season of the
year. None of the changes lowered the seasonal error. The version with the time of year made the
spring error larger, and the age of the fitted network made almost no difference.

**The verdict is `not supported`: refitting monthly and adding the day of the year did not remove
the seasonal error.** On this page, "points of capacity" are percentage points of each farm's stored
effective capacity, and an error is positive when the median forecast is too high. The control
(the network refitted every quarter, as production did, without the day of the year) has a mean
error of +7.9 points in March and -10.3 points in October, and it has the same error whether the
network was fitted 0, 1, or 2 months earlier. Refit cadence and a calendar column are therefore
not the cause. The weather inputs, the physics-based power estimate the network corrects, the
stored capacity, and the observed power are candidates that this experiment did not test. The
experiment has one test year, so the numbers do not separate a systematic season from that year's
weather. The result does not choose the cap of 1.025 on the solar quantiles, which belongs to
experiment 783 (the solar quantile cap), and experiment 783 does not choose the calendar input.

## Result

**No arm lowered SB in the development block.** SB is the mean over the 8 origin months
(2025-11 to 2026-06) of the absolute pooled mean error of the median, over half-hours with the sun
at least 5 degrees up, in points of the stored effective capacity; the error is positive when the
median is too high. The decision rule scores the confirmatory block (origins from 2026-07-01) only
for the best arm, and no arm qualified, so the confirmatory block was not scored by the rule.

| Arm | SB | SB minus the control (99.615% interval) | SB_high (Feb to Apr) | Daylight CRPS |
|---|---:|---|---:|---:|
| Q0: quarterly refits, no calendar input (control) | 3.19 | reference | 4.19 | 3.127 |
| M0: monthly refits, no calendar input | 3.28 | +0.08 (-0.13 to +0.32) | 4.45 | 3.131 |
| QC: quarterly refits, calendar input | 3.81 | +0.61 (+0.04 to +1.09) | 5.99 | 3.126 |
| MC: monthly refits, calendar input | 3.58 | +0.38 (-0.03 to +0.87) | 5.44 | 3.127 |
| NP: monthly refits, permuted calendar input (placebo) | 2.93 | -0.26 (-0.84 to +0.30) | 3.99 | 3.155 |
| Climatology, month by half-hour (reference) | | | | 3.570 |

Each interval resamples 7-day blocks of origins within each origin month, 100,000 times, and covers
the weather and not the seed. The CRPS is the 11-level pinball loss on daylight half-hours, in
points of capacity, with Q0's value 3.127 against 3.132 for the experiment-745 forecast PM30.

![Mean error of the median by origin month for each arm, development origins](fig1_error_by_month_dev.svg)

**Refit age does not explain the seasonal bias.** SB of family N0 at refit age 2 months minus SB at
age 0
months (contrast A) is +0.17 points (-0.29
to +0.42). The March error is +8.9,
+7.9, and +8.0 points at ages 0, 1, and 2 months, and the pattern by month is the same at every
age.

![Mean error of the median by origin month and refit age for the two families](fig2_error_by_age.svg)

**The calendar input raised the spring error, and the permuted calendar scored better than the true
calendar input.** February and March errors rise from +3.6 and +7.9 points (control) to +5.5 and
+9.4 points
(MC) and +5.5 and +10.3 points (QC). On the same 5 seeds, the permuted calendar (NP) has an SB 0.44
points lower than the true calendar (-1.04 to -0.07), so the network gains no usable information
about the season from the calendar input. That interval resamples origins and not seeds: NP is lower
on only 3 of the 5 seeds, and SB
varies by about 0.6 points between seeds, so the evidence is weaker than the interval suggests. The
interaction (MC minus QC) minus (M0 minus Q0) is -0.31 points (-0.46 to -0.10) and decides nothing.

**Autumn is reported apart, and the autumn error is larger than the spring error.** The four
confirmatory months (origins from 2026-07-01) were scored post hoc
for every arm after the development report was committed. The control's error is -1.8, -1.6, -7.5,
and -10.3 points in July, August, September, and October. No treatment arm moves SB by more than
0.16 points; monthly refits come closest (-0.16, 95% interval -0.30 to +0.00), and monthly refits
also lowered the daylight CRPS by 0.024 points (-0.033 to -0.014) in these months. The CRPS gain is
post hoc and small against a CRPS of 3.42 for the control.

![Mean error of the median by origin month, confirmatory origins (post hoc)](fig1_error_by_month_conf.svg)

**Dawn and dusk carry little of the error.** The error on half-hours with the sun under 5 degrees is
between -0.7 and -0.2 points in every development month for the control.

![Seven days of day-ahead forecasts at one solar farm in each development month](fig3_seven_day_windows_dev.svg)

![A day-ahead and a 14-day forecast in March 2026 against the observation](fig4_forecast_examples_dev.svg)

**The upper tail did not worsen.** T, the mean of the q95 and q99 pinball losses on forecast-clear
day-ahead rows, is 0.494 for the control and 0.489, 0.497, and 0.497 for M0, QC, and MC. The share
of observations above q99 is 1.39% for the control and 1.37%, 1.30%, and 1.33% for the three
treatments, against 1% for a calibrated q99.

![The upper-tail pinball loss and the share above q99 for each arm](fig6_upper_tail_dev.svg)

![Training and stopping-window losses of one refit and seed of each family](fig5_losses.svg)

## Checks

- **Triggers.** Two triggers of the experiment skill fired. A nested arm scored worse than the arm
  it contains: the control Q0 beats QC, which adds two inputs, and the permuted calendar NP beats
  the true calendar NC on the same 5 seeds. The result also contradicts predictions 3, 4, and 7. A
  fresh Opus agent audited the headline by rederiving it from the stored fit tables with its own
  code. Every headline number and the sign of every contrast reproduced (SB, SB minus Q0, contrast
  A, and March error by age, to within 3e-14), the rows are the same in every arm, and the calendar
  columns are correct at fit and at serving (the stored network reproduces its median to 3.6e-7 of
  capacity). QC minus Q0 is positive for 17 of 20 seeds, and in all six leave-one-farm-out runs
  (+0.44 to +0.63). The audit also found that shifting the day of the year by half a year moves the
  median of arm NC by -15.4 points of capacity in March, so the network leans heavily on the input;
  each refit has seen only one spring (the training data start on 2024-04-01), which would let the
  input learn that spring's error, and the audit could not prove or exclude that explanation.
- **The median and the mean forecast differ by under 1 point of capacity.** The mixture mean sits
  0.65 to 0.89 points of capacity below the median at
  each of the 6 farms (Q0).
- **Median error beside the quantile scores.** The development CRPS differences to the control are
  within 0.004 points for M0, QC, and MC (NP is +0.027) with intervals that include zero, and the SB
  differences move in the
  same direction as the median error, so trigger 3 did not fire.
- **No single farm decides the control's SB.** SB with each of the 6 farms left out is between 3.15
  and 3.30, so no
  single farm decides the control's SB.
- **The controls passed.** The fit identity gap to experiment 745's own script rerun on the current
  lock is
  0.0, the known-answer checks pass, Q0's CRPS is within 0.03 of PM30's, and Q0's SB (3.19) is
  within the seed placebo's half-width (0.30) of PM30's (3.30).
- **Predictions.** Four of the seven predictions held: Q0's SB (3.19) lay in 2.0 to 3.5; refit age
  added little (+0.17, interval includes zero); every arm's CRPS differs from Q0's by under 0.02
  points as a point estimate (the guard's CRPS interval is 0.031 points wide for M0 and 0.048 for
  QC and MC, wider than its 0.02 limit, so the guard is undecided); and NP lowered SB by 8.3%,
  under 15%. Three failed: M0 raised SB by 2.6% where a 0%
  to 20% fall was predicted; QC and MC raised SB by 19% and 12% where a 40% to 70% (QC) and a 40%
  to 75% (MC) fall was predicted; and the verdict is `not supported` where `partly supported` was
  predicted.
- **The library difference.** Experiment 745's stored fit was made on torch 2.14.1, and every fit
  here ran on torch 2.15.0. The fit of experiment 745's own unedited script on the current lock
  differs from the stored fit by a mean of 1.3% of capacity in q50 (largest 22%, and 24% over all
  quantiles), and its best epoch is 3 where the stored fit's is 5 (the identity phase prints the
  q50 figures, and the two loss histories give the epochs). The production monthly refits run on
  the current lock and
  meet the same difference.

## Method

**Architecture.**

- The network is production's solar network PLP of experiment 745's arm PM: a neural network with
  two hidden layers of 64 units that outputs the weights, means, and spreads of 3 mixture components
  around a physics-based power estimate, and 11 quantiles are read from the mixture.
- Family N0 takes 18 inputs: weather from the ENS forecast on production's half-hourly
  interpolation, physics-based terms, the sun's position, and the lead time; the stored inputs are
  experiment 745's arm PM files.
- Family NC adds `cal_sin` and `cal_cos`, the sine and cosine of the day of the year of the valid
  time minus 15 minutes, so the network has 20 inputs.
- Family NP is NC with the day of the year replaced by a fixed random permutation of its 366 values
  (seed 782), applied at fit and at prediction. The permutation is keyed on the ordinal day of the
  year, so in a leap year (2024 lies in the training window) every date after 28 February takes the
  value of the next calendar date. The pair still identifies the date, so the placebo works.
- Only rows with the sun above the horizon at the half-hour's midpoint and a lead under 348 hours
  are
  fitted and forecast; every input is known at the forecast origin.

**Training regime.**

- The loss is the mixture's negative log-likelihood, and the stored network is the epoch with the
  lowest stopping-window loss.
- Each refit trains on half-hours before the refit minus one day whose forecast run is before the
  refit, with a 61-day stopping window at the end, 20 epochs, AdamW at 2e-3 with weight decay 1e-4,
  batches of 2,048, and the 99.9th-percentile capacity of the 730 days before the refit.
- There are 14 refits, on the first day of each month from 2025-09-01 to 2026-10-01; each forecasts
  the origins of its own month and the two months after.
- Families N0 and NC each use 20 seeds (300 to 319) and NP uses 5 (300 to 304), 630 fits in all,
  4.76 GPU-process-hours (stop line 9) on 3 processes with a memory cap of 6 GB each and host peak
  4.1 GB.
- The experiment saves every fitted network state, the loss history of every fit, and the quantile
  table of every fit in its private data folder.

**Measurement.**

- The four arms reuse the same fits. Q0 serves family N0 on the quarterly refits (2025-11-01,
  2026-02-01, 2026-05-01, 2026-08-01), M0 serves N0 at refit age 0 (monthly), QC serves NC
  quarterly, and MC serves NC monthly. Each quantile is the mean over the 20 seeds, sorted within
  the row.
- Origins whose forecast runs past the last observed valid time are dropped, and a half-hour without
  an observation is dropped from every arm alike (5.4% of daylight rows); the plan said to drop an
  origin whose 14 days are not fully observed, and the audit found that applying that rule would
  keep 299 of 1,368 farm-origins and give a larger QC minus Q0 (+1.12).
- The error is `100 * (q50 - observed) / stored effective capacity`, positive when the median is
  too high; E(m) is the pooled mean over half-hours with the sun at least 5 degrees up, by origin
  month; SB is the mean of |E(m)| over the months. Contrast A is the difference of SB between
  refit age 2 months and age 0 months .
- Development origins run from 2025-11-01 to 2026-06-16, the gap to 2026-06-30 is dropped, and
  confirmatory origins start on 2026-07-01 and are scored after the `development.ok` marker.
- The intervals resample 7-day blocks of origins within each origin month (4 blocks per month,
  3 for June), with the same draws for every arm, at 99.615% for the 13-interval family of the
  development block and 95% in the confirmatory block.
- The harm guard requires the CRPS contrast interval's upper end below +0.02, the q01 below +0.05, T
  below +0.05, and the share above q99 at least 0.5%; an interval wider than its limit is undecided
  and fails.
- Verdict: `inconclusive` if a control fails; `supported` if an arm removes at least half of SB in
  the development block and the best arm lowers SB by at least 25% in the confirmatory block with
  the guard passed; `partly supported` if an arm lowers SB but not as that rule requires; otherwise
  `not supported`.
- Amendments before the first fit, after the Opus code review: development months need at least
  3 non-empty blocks; the placebo is compared with NC on the same 5 seeds; the identity reference is
  experiment 745's script rerun on the current lock. The pre-fit print of expected half-widths, the
  182-day calendar-shift diagnostic, the lead-band coverage tables, and the climatology per monthly
  refit were not built; each was descriptive.
- Departures: the post hoc scoring of every arm in the confirmatory block, which the rule would not
  have run, was added after the development result and is labelled post hoc; the 6 GB fit cap
  replaced the planned peak plus 20%, because later refits train on more rows (the largest host
  peak was 4.1 GB).
- Reviews: an Opus plan review; Opus code, smoke, and fixed-code reviews (the first code review
  found two verdict bugs and a smoke-test wiring fault, all fixed before any fit); and an Opus
  review of this page against the printed report.

## Files

- `ml-experiments/00782-solar-seasonal-bias-calendar-input-and-monthly-refits/e00782_common.py`:
  paths, constants, the calendar columns, review-marker gate, and the guarded entry point.
- `.../e00782_solar_fit.py`: fits families N0, NC, and NP at each monthly refit and seed and
  forecasts three months; writes `fits/<family>/refit=<date>_seed=<seed>.parquet`, a `.json` loss
  history, and `models/<family>/*.pt` in the data folder.
- `.../e00782_identity.py`: the fit identity check against a rerun of experiment 745's script.
- `.../e00782_cells.py`: averages seeds and builds the scored cells (error, losses, elevation, the
  forecast-clear flag) from experiment 775's functions.
- `.../e00782_analysis.py`: the arms, the stratified block bootstrap, SB, the contrasts, the age
  contrast, the placebos, the controls, and the verdict; writes `scores/<part>/facts.json`.
- `.../e00782_charts.py`: the figures. `.../e00782_checks.py`: known-answer and look-ahead checks.
  `.../e00782_phases.sh`: the phases in order, each behind its review marker.
- `.../development_facts.json` and `.../confirmatory_post_hoc_facts.json`: the printed facts, with
  farms keyed by shuffled labels.
- Reused from [experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md):
  the stored arm PM inputs and the PM30 forecast, the fit loop of experiment 742, the neural network
  of experiment 666, and the scoring functions of
  [experiment 775](../00775-solar-effective-capacity-part-1/result.md).
- Data (not committed):
  `data/ml-experiments/00782-solar-seasonal-bias-calendar-input-and-monthly-refits/`
  holds `fits/`, `models/`, `cells/`, `scores/`, `charts/`, `controls.json`, `checks.json`,
  `time_log.csv`, `identity_reference/`, and the private farm labels.
