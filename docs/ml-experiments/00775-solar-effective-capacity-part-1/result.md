---
id: "00775"
slug: solar-effective-capacity-part-1
title: >-
  Does more room above the effective capacity (a headroom margin, a raised clip, or a capacity
  distribution), applied after the fact to stored solar forecasts, lift the 99% quantile on clear
  days without making the forecast worse?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - calibration-and-uncertainty
status: planned
kind: other
date: 2026-12-08
size: >-
  Anything else. (1) Stores private Parquet forecast tables (one per file and arm), per-refit
  capacity parameters, and printed reports in the data folder only; fits nothing and saves no new
  network. (2) More than one design would test the hypothesis: post-hoc changes to stored forecasts
  (chosen, part 1) or refits with the capacity rule inside training (part 2, sketched below and run
  only if part 1 passes its gate). (3) Spans code from experiments 666, 742, and 745, whose
  prediction, export, and scoring functions this folder imports, and whose callers are listed in
  those experiments' Files sections. (4) Touches no serving path and no degradation rule. (5)
  Changes no contract. Reviews: an Opus plan review, a Sonnet code review before the first
  predict-only run, a Sonnet review of the write-up against the printed report, and a Sonnet prose
  review.
hypothesis: >-
  The 99% quantile (q99) of the six metered solar farms' one-year backtest sits below observed
  output on clear days partly because each network's quantiles are capped at an effective capacity
  (the 99.9th percentile of the farm's power over the 730 days before each refit) that clear-day
  output exceeds. Giving the forecast room above that capacity after the fact, by any of three
  rules whose parameters come from power before each refit, lowers the upper-tail pinball loss on
  days the weather forecast expects to be clear, without raising the overall daylight CRPS by 0.02
  points of capacity or more. The three rules are a headroom margin on the capacity (arm A), a clip
  raised to the farm's largest earlier daily output (arm B), and a log-normal distribution over the
  capacity (arm C).
prediction: >-
  Written before any number of this experiment exists. On experiment 745's 30-seed served forecast
  trained on production's smooth weather interpolation (file PM30), on forecast-clear day-ahead
  farm-days: (1) the share of farm-days whose observed daily peak exceeds the forecast's daily peak
  of q99 (the believability share) is between 20% and 40% for the stored forecast; (2) on the
  farm-days where that happens, the served q99 sits within 0.5% of its cap at the peak half-hour on
  30% to 60% of them, so the cap explains part, not all, of the shortfall; (3) arm B lowers the
  upper-tail pinball loss (the mean of the q95 and q99 pinball losses) by 3% to 8% and changes the
  overall daylight CRPS by less than 0.005 points; (4) arm A, at a margin of 1.04 to 1.10, lowers
  the believability share the most of the three but raises the overall CRPS by 0.01 to 0.04 points
  and may fail the harm guard; (5) arm C, at a spread of 0.03 to 0.08 in log units, lowers the
  upper-tail pinball loss by 2% to 5% with an overall CRPS change inside ±0.01; (6) no arm brings
  the believability share to 5% or below, so the expected verdict is `partly supported`; (7) the
  stored forecast on held-constant weather (file C30) has a believability share within 5 percentage
  points of PM30's, so the weather interpolation is not the main cause.
decision_rule: >-
  Headline file PM30; headline rows are experiment 745's: daylight half-hours (sun above the horizon
  at the half-hour's midpoint) at the six farms with valid time from 2025-11-01 to before
  2026-07-01. T is the upper-tail pinball loss on forecast-clear day-ahead rows; CRPS is the
  11-level daylight CRPS on all headline rows; both in points of the stored effective capacity.
  Eight planned contrasts (K1 to K3: arm A, B, and C minus the stored forecast R on PM30, each in T
  and in CRPS; K4: R on PM30 minus R on C30 in T and in the believability share), so every interval
  is 99.375% (1 - 0.05/8), from 40,000 resamples of 14-day blocks of origins. An arm passes the harm
  guard when the upper end of its CRPS interval is below +0.02 points (the solar-v1 headline
  tolerance), the upper end of its q01 pinball-loss change is below +0.05 points (the solar-v1 tail
  tolerance), and its pooled share above q99 on all headline rows stays at or above 0.5%. An arm
  gains when the upper end of its T interval is below its threshold: 0 for arms A and B, which port
  as one number per farm per refit, and -5% of R's T for arm C, which adds a quadrature step to
  serving and a spread per farm. The believability criterion is a point estimate of the
  believability share at or below 5% on PM30. Verdict, first match: (a) the control R does not
  reproduce experiment 745's printed scores of PM30 and C30 to 4 decimal places, or predict-only
  with the cap at 1.0 does not reproduce the stored per-seed quantiles within 1e-6 MW:
  `inconclusive`, and the run stops; (b) an arm gains, passes the harm guard, meets the
  believability criterion, and has a negative T point estimate on C30 too: `supported`; (c) an arm
  gains and passes the harm guard but misses the believability criterion or the C30 sign: `partly
  supported`; (d) only arm C's T interval excludes zero on the gain side and misses its -5%
  threshold, with the harm guard passed: `small gain`; (e) every other case: `not supported`. The
  best arm is the arm of the highest verdict with the lowest T. K4 is reported as its own finding on
  the interpolation and does not change the verdict. Part 2 runs only on verdict `supported` or
  `partly supported`.
benchmark: >-
  R, the stored served forecasts unchanged: experiment 745's PM30 (headline) and C30 (30 seeds
  each), experiment 742's arm IX and experiment 666's `solar.parquet` (3 seeds each, descriptive),
  scored on identical rows; and the climatology row as experiment 745's scorer builds it.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Upper-tail pinball loss T (mean of q95 and q99 pinball) on forecast-clear day-ahead rows; the
  believability share (forecast-clear day-ahead farm-days whose observed daily peak exceeds the
  daily peak of q99); daylight CRPS (11 levels) and normalised MAE of the median, in points of the
  stored effective capacity; q01, q05, q95, and q99 coverage and pinball loss; shares above q99 and
  below q01; the clip-binding share; by lead band (days 1, 2-3, 4-7, 8-14), by month, by farm, and
  on forecast-clear, forecast-cloudy, and observed-clear slices.
---
**We ask whether the solar forecasts' 99% quantile falls short of clear-day output because the
forecast is capped at a capacity figure the farms exceed, and whether giving the forecast more room
fixes the shortfall without making the forecast worse.** A user of the one-year solar backtest saw
a farm's observed peak on a clear day about 13% above the top of the 99% band. Every
solar forecast in the backtest is a small neural network's forecast of the farm's output as a
fraction of a capacity figure, capped at 1.0 of that figure and multiplied back into megawatts. The
experiment changes only the capacity figure and the cap, after the fact, on stored forecasts, and
fits no neural network. It tests three ways to add room: multiply the capacity by a margin, raise
the cap to the largest output the farm reached before, and treat the capacity as uncertain. Experts
read these forecasts by eye, so the experiment scores how believable the forecast looks on clear
days as well as its accuracy.

**This page is the plan, committed before any number of the experiment exists.** It is part 1 of a
series whose slugs share the words `solar-effective-capacity`. Part 2, which would refit the
network with a capacity rule inside training, runs only if part 1 shows that the capacity scale is
a real lever.

## Why the question is open

**The capacity rule that the backtest uses was chosen on pooled tail shares, and the clear-day tail
was never fixed.** The pages below establish the facts the plan rests on:

- [Experiment 453](../00453-effective-capacity-upper-bound-data-look/result.md) rejected each
  farm's maximum as a capacity, because one farm's maximum is a two-half-hour spike at 1.49 of its
  capacity, and recommended the 99.9th percentile of earlier power. That percentile cut the pooled
  share of observations above q99 from 3.42% to 1.48%, against a nominal 1% and a project limit of
  1.5%.
- [Experiment 505](../00505-rolling-p99-9-effective-capacity-for-wind-and-solar/result.md) found
  that the 730-day window, the window the final networks use, gives a pooled solar share above q99
  of 1.449%, with one farm at 1.506%.
- [Experiment 659](../00659-simple-shared-network-with-fixed-physics-lite-power-wind-and-solar/result.md)
  found that on 27 very sunny farm-days, 10.6% to 12.7% of observations exceed q99 in every simple
  solar arm. The sunny days were picked by observed power, so part of that excess is expected even
  from a calibrated forecast, as "Metrics" explains.
- [Experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md) caps
  every quantile at 1.0 of the 730-day 99.9th percentile, which is 1.02 to 1.12 times the stored
  effective capacity, and observed solar output exceeds the stored capacity on 5% to 9% of April
  daylight half-hours.
- [Experiment 451](../00451-farm-a-upper-tail-exceedances-and-capacity-state/result.md) raised the
  cap from 1.0 to the largest earlier output over capacity at a wind farm, which cut that farm's
  share above q99 from 1.76% to 1.17%. Nobody has tried the raised cap on solar.
- [Experiment 618](../00618-solar-effective-capacity-sunny-rows-and-known-answer-test/result.md)
  found clear-day output levels that differ between years by 11% to 14% at two farms, and
  [experiment 26](../00026-capacity-features-solar-wind/result.md) and the
  [effective-capacity study](../../studies/forecasts/effective-capacity.md) found that a capacity
  feature or a daily capacity estimate did not lower the forecast error detectably. No experiment we
  found has tested a distribution over the capacity.

**The shortfall may come only partly from the cap.** The quantile mixture of the solar network can
put mass above 1.0, because the training target is not capped, so a q99 that sits below the cap
on a clear day points to a tail that is too narrow, whatever the capacity. The clip-binding
diagnostic below separates the two causes before any arm is judged.

## The stored forecasts and the rows

**Every arm is applied to four stored solar backtest files, which differ in how the weather input
was spread over half-hours and in how many network seeds were averaged.** All four forecast the six
metered solar farms from the 00 UTC run of the ECMWF ensemble (ENS) on the origin's day, with the
origin at 12:00 UTC, quarterly refits on 2025-11-01, 2026-02-01, and 2026-05-01, and the
physics-lite power network (arm PLP) of experiment 666.

| File | Source | Weather spread over half-hours | Seeds | Role |
|---|---|---|---|---|
| PM30 | [Experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) | Production's interpolation | 30 | Headline |
| C30 | Experiment 745 | Held constant inside each 3-hour window | 30 | Interpolation contrast and replicate |
| IX | [Experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) | All five inputs interpolated | 3 | Descriptive |
| 666 | Experiment 666's `solar.parquet` | Held constant | 3 | Descriptive; probably the file the user read (unchecked) |

**PM30 carries the headline because production already interpolates the weather this way, and
because 30 seeds average away most of the retraining noise.**
[Experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) found that a refit
of this network moves its three-seed mean CRPS by about 0.04 points of capacity per refit period, so
a refit-based test of a capacity rule would drown in that noise. A post-hoc change to a stored
forecast has no retraining noise: the arm and the control share every network weight, and the
paired interval measures only the change the arm makes.

**The headline rows are experiment 745's: 434,600 daylight half-hours at the six farms with valid
time from 2025-11-01 to before 2026-07-01.** A half-hour is daylight when the sun is above the
horizon at its midpoint. Refit 4 (origins from August 2026) and every valid time from 2026-07-01 are
left out of every number, as the skill's rule for valid times on or after 2026-07-01 requires;
no confirmatory block is scored in part 1. The scores divide megawatts by the stored effective
capacity (`series_capacity.parquet`, each farm's 99th percentile over its whole cleaned record).
That divisor looks ahead into the test months, but the divisor only scales every arm's score by the
same per-farm constant and never enters a forecast, as on the pages of experiments 742 and 745.

## The arms

**Each arm changes the capacity scale or the cap of every per-seed forecast, then rebuilds the
served forecast with the export code of the file's own experiment** (the mean of the seeds'
quantiles level by level, sorted within the row, then the night clamp). The network's output is a
three-component Gaussian mixture over the farm's output as a fraction of `capacity_before`, the
99.9th percentile of the farm's cleaned power over the 730 days before the refit. Every parameter
below is computed per farm f and refit r from cleaned power with time before r only.

- **R (control).** The stored served forecast, unchanged. R must reproduce experiment 745's printed
  daylight CRPS of 3.1032 (PM30) and 3.1141 (C30), and its shares above q99 of 0.0135 and 0.0133, on
  the headline rows.
- **R-po (predict-only control).** The stored network state files, run in prediction only on the
  stored inputs with the cap at 1.0. R-po must equal the stored per-seed quantile tables within
  1e-6 MW. Arms B and C reuse the R-po code path, so R-po proves that path before either arm is
  read.
- **A (headroom margin).** Every quantile of every seed times m_r, which is the same as setting the
  capacity to m_r times `capacity_before` with the cap at 1.0. The margin comes from a held-out
  earlier year of power, never from a forecast or a test month. For each farm with cleaned power
  from r minus 1,095 days, cap'_f is the 99.9th percentile over [r - 1,095 d, r - 365 d), and e_f(m)
  is the share of the daylight half-hours in the held-out year [r - 365 d, r) whose power exceeds m
  times cap'_f. m_r is the smallest value on the grid 1.000, 1.005, ..., 1.300 at which the
  row-weighted mean of e_f(m) over those farms is at most 0.05%. One margin per refit serves all six
  farms, because a single held-out year per farm is too noisy to set a margin farm by farm; the
  per-farm values are printed beside it. A farm without 1,095 days of history before r takes the
  pooled margin and contributes nothing to it.
- **B (raised clip).** Predict-only with the cap at c_f,r instead of 1.0, where c_f,r is the largest
  third-highest half-hour of any day in [r - 730 d, r), divided by `capacity_before`, and at least
  1.0. The third-highest half-hour drops a spike of one or two half-hours, such as the 1.49 spike
  that experiment 453 found, while keeping a genuine clear-day plateau. The capacity scale is
  unchanged, so arm B moves only the quantiles that the cap had cut.
- **C (capacity distribution).** Predict-only with the capacity treated as `capacity_before` times
  S, where log S is normal with mean 0 and standard deviation sigma_f,r. The predictive CDF of each
  seed is G(y) = E[F(y / S)], where F is the network's mixture CDF in fractions of
  `capacity_before`, held at 1 above the cap of 1.0. The expectation uses 21-node Gauss-Hermite
  quadrature over log S, and each of the 11 quantiles is found by bisection on G, as experiment
  666's `mixture_quantiles` finds them on F. sigma_f,r is the sample standard deviation of the log
  of the 99.9th percentile of power in each non-overlapping 365-day block ending at r, r - 365 d,
  r - 730 d, and so on back to the start of the cleaned record, counting only blocks with at least
  80% of their daylight half-hours present. A farm with fewer than 3 such blocks takes the median
  sigma of the other farms at that refit. The spread measures how far the farm's top-percentile
  output moved from year to year, which is what an uncertain capacity means here.
- **Descriptive grids, outside every decision.** Arm A at m in {1.02, 1.05, 1.10} and arm C at sigma
  in {0.02, 0.05, 0.10}, on PM30 and C30, to draw how T, CRPS, and the believability share respond
  to the size of the change.

**Arm C widens the lower tail as well as the upper tail**, because a capacity below
`capacity_before` is as likely as one above it in log units. The harm guard's q01 term catches a
lower tail that the widening damages.

## Metrics and slices

**A forecast-clear farm-day is a day the weather forecast itself expected to be clear, so the
calibration of q99 on such days is a fair test.** A slice chosen by observed output, such as
experiment 659's very sunny days, selects the days whose outcome was high, so even a calibrated
forecast has more than 1% of observations above q99 there. A slice chosen by the forecast's own
input does not have that bias. The forecast's clear-sky index K_ens of a farm-day is the sum of the
half-hourly ensemble-mean shortwave (`ghi_mean`) over the day's half-hours with the sun at least 10
degrees above the horizon, divided by the sum of the Haurwitz clear-sky irradiance over the same
half-hours. K_ens is read from experiment 745's arm C inputs for every file. Holding a window's
value constant and production's interpolation both keep each 3-hour window's mean, so the daily sum,
and the slice, is the same for every file. A farm-day is forecast-clear when K_ens is at least 0.75.
If fewer than 60 forecast-clear day-ahead farm-days exist in the headline rows, the threshold falls
to each farm's top decile of K_ens by calendar month, a rule that reads no observed power.

**Day-ahead means the valid day after the origin's day: leads from 12 to 36 hours.** The
believability share and T are read at day-ahead leads, because that is the forecast a reader looks
at first and the 12-to-36-hour band that the solar-v1 protocol scores. Every metric is also printed
by lead band (days 1, 2-3, 4-7, and 8-14).

**The metrics:**

- **T, the upper-tail pinball loss:** the mean of the q95 and q99 pinball losses over every daylight
  half-hour of the forecast-clear day-ahead farm-days, in points of the stored effective capacity.
- **The believability share:** the share of forecast-clear day-ahead farm-days on which the
  observed daily peak (the largest cleaned half-hour) exceeds the forecast's largest q99 of that
  day. A farm-day counts only when at least 90% of its daylight half-hours have an observation. A
  calibrated forecast whose errors at the peak half-hours were perfectly correlated would score
  about 1%, and one whose errors at about four peak half-hours were independent would score about
  4%, so the criterion is 5%.
- **The clip-binding share:** on the same farm-days, the share whose served q99 at the forecast's
  peak half-hour is at least 99.5% of the cap in megawatts, printed separately for the farm-days
  that fail the believability test. A share below 20% on the failing farm-days means the cap is not
  the main cause of the shortfall.
- **Daylight CRPS and the normalised MAE of the median** on all headline rows, as experiment 745
  scores them.
- **Tails:** q01, q05, q95, and q99 coverage and pinball loss, and the shares above q99 and below
  q01, on all headline rows and on the forecast-clear rows.
- **Slices:** all headline rows, forecast-clear, forecast-cloudy (K_ens below 0.4), lead band,
  calendar month, and farm. An observed-clear slice (the CAMS clear-sky index at least 0.8 over the
  day, from the CAMS data that experiments 433 and 618 used; the worker confirms the path) is
  printed for comparison with experiment 659 and decides nothing, because the slice is chosen by
  the outcome's weather.

## Planned contrasts, intervals, and the verdict

**Eight planned contrasts form the Bonferroni family, so every interval is a two-sided 99.375%
interval.** The contrasts are paired on the run and the valid time through
`experiment_store.losses_for_bootstrap`, and read through
`studies.bootstrap.bootstrap_difference_at_level` with 14-day blocks of origins (block =
floor((origin date - 2025-11-01) / 14 days), passed as the month grouping, as experiment 742 does)
and 40,000 resamples, so each tail holds 125 draws.

| Contrast | Difference | Metrics |
|---|---|---|
| K1 | Arm A minus R, on PM30 | T; daylight CRPS |
| K2 | Arm B minus R, on PM30 | T; daylight CRPS |
| K3 | Arm C minus R, on PM30 | T; daylight CRPS |
| K4 | R on PM30 minus R on C30 | T; believability share |

**The smallest gain worth porting differs by arm, because the arms differ in what they add to
serving.** Arms A and B each add one number per farm per refit, computed from power the serving
path already stores, so any gain whose interval excludes zero is worth porting. Arm C adds a
spread per farm per refit and a quadrature over the network's mixture at every forecast, so arm C
must lower T by at least 5% of R's T. The 5% is the smallest change in the clear-day tail that we
judge a reader would see in a day-ahead chart, and the judgement has no measurement behind it.

**The verdict mapping is the ordered list in the front matter's `decision_rule`, written before any
number exists.** Its five outcomes, in brief:

- **`inconclusive`:** a control fails, and the run stops before any arm is read.
- **`supported`:** an arm lowers T past its threshold, passes the harm guard, brings the
  believability share to 5% or below on PM30, and lowers T on C30 as well.
- **`partly supported`:** an arm gains and passes the harm guard, but misses the believability
  criterion or the C30 replicate.
- **`small gain`:** only arm C's T interval excludes zero, short of its 5% threshold.
- **`not supported`:** every other case.

**The pre-registered numbers are reported first, and every number designed after the first score is
labelled post hoc.** The arms are reported on C30, IX, and 666 at the same interval level, outside
the family. Every contrast prints the normalised MAE of the median beside it.

## Separating the weather interpolation from the capacity question

**The interpolation and the capacity are separated by applying every arm to forecasts that share
the network recipe and the seeds, and differ only in how the weather was spread over
half-hours.** PM30 and C30 are 30-seed served forecasts of experiment 666's recipe with seeds 100 to
129. PM30 trains on production's interpolation and on the half-hours with the sun above the horizon
at their midpoints, and C30 on held-constant weather and experiment 666's window-mean daylight rule,
so K4 measures the interpolation and the daylight rule together, as experiment 745's PM30 minus C30
contrast does. Three readings follow:

- **K4** says how much of the clear-day shortfall the smooth interpolation removes on its own.
- **Each arm's effect on PM30 against its effect on C30** says whether a capacity fix works the same
  way whatever the interpolation. The difference of the two effects is printed with its interval,
  outside the family.
- **The 3-seed files IX and 666** repeat the comparison at the seed count of the backtest the user
  read.

**The limit of the separation:** a held-constant weather input could change the shape of the
network's clear-day peak, not only its level, and no stored file holds a held-constant forecast
with the PM30 daylight rule. Experiment 745's PMw10 file (production's interpolation with the
window-mean daylight rule, 10 seeds) is scored as a descriptive row so that the daylight rule's
share can be read off.

## The look-ahead test

**Every input with a valid time carries only what was known at the forecast origin, and the code
asserts each case before any score is printed.**

- **Weather.** Each forecast reads the 00 UTC ENS run of the origin's own day, available by 09:00
  UTC, three hours before the 12:00 UTC origin. The stored inputs of experiments 666, 742, and 745
  assert the run time; this experiment asserts again, row by row, that the run's initialisation
  time is the origin's day at 00 UTC and is at least 9 hours before the origin, for the arm inputs
  and for K_ens.
- **Capacity parameters.** `capacity_before`, m_r, c_f,r, and sigma_f,r read cleaned power with time
  before the refit date only, and every origin a refit serves is at or after that date. The code
  asserts the latest timestamp each parameter read.
- **Scoring only.** The CAMS clear-sky index and the stored effective capacity enter the scoring and
  never a forecast; the page states both.

## Diagnostics before the arms

**A data look comes first, and plots the raw power before any forecast.** For each farm under an
anonymous label, the worker prints and plots the ratio of each day's observed peak to that
refit's `capacity_before` on forecast-clear days, the parameters m_r, c_f,r, and sigma_f,r per farm
and refit, and the clip-binding share of R on every file. These numbers are printed before any
arm's score is computed, and are labelled interim.

## Figures

**The charts follow the repository's `dataviz` skill: colours from `plotting.ocf_theme`, colour
first, width `CONTENT_WIDTH_PX`, keys above the plot, SVG through `svgo`, and every chart
self-contained.** Farm labels "Solar farm A" to "Solar farm F" are drawn once with
`secrets.SystemRandom().shuffle` and stored only in the private data folder; no label derives from a
seed in committed code. Power is a fraction of the stored effective capacity, no axis or caption
carries a calendar date or a generator name, identifier, or size, and `aria=False` is set on every
mark that draws a farm's series.

1. **Raw data:** for each farm, the distribution of observed daily peak over `capacity_before` on
   forecast-clear days, with vertical rules at 1.0, at m_r, and at c_f,r. One panel per farm,
   stacked.
2. **Day-ahead gallery:** six forecast-clear day-ahead farm-days from PM30, chosen before any arm is
   drawn. Rank every forecast-clear day-ahead farm-day by the ratio of its observed peak to R's
   daily peak of q99, and take the days at the 1/12, 3/12, 5/12, 7/12, 9/12, and 11/12 quantiles of
   that ratio. Each panel shows observed power as dots, R's median as a line and q05-to-q95 band as
   a shade, and the q99 of R, A, B, and C as lines in four colours, over hours 4 to 20 UTC labelled
   at 4, 8, 12, 16, and 20, titled "example day 1" to "example day 6". A second gallery repeats the
   same six farm-days on C30.
3. **Upper tail by arm:** a dot chart (the `dot_chart` of experiment 700) of the share above q99,
   the believability share, and T, with rows for each file and lanes for the four arms, intervals
   as lines, and the nominal 1% and the 5% criterion as labelled rules.
4. **Response curves:** T, daylight CRPS, and the believability share against the descriptive grids
   of m (arm A) and sigma (arm C), on PM30 and C30, with the pre-registered values marked.
5. **Clip binding:** the distribution of R's q99 over the cap at the peak half-hour of each
   forecast-clear day-ahead farm-day, on PM30 and C30, coloured by whether the farm-day failed the
   believability test.
6. **One forecast's 14-day horizon:** the forecast behind gallery day 3, from R and the best arm,
   against observed power, so the reader sees whether the bands widen with lead.

**No loss plot is drawn, because the experiment fits no network.**

## Controls, smoke test, and compute

**Three known-answer checks run before any real number:** arm A at m = 1, arm B at a cap of 1.0, and
arm C at sigma = 0 each reproduce R-po exactly; arm C's quadrature matches a Monte Carlo of 10^6
draws of S on a synthetic three-component mixture within 0.001 in fraction units at every level;
and a synthetic farm whose true capacity is 1.1 times `capacity_before` shows arm B's cap and arm
A's margin moving the right way.

**The smoke test runs every arm on the real files and the real device (CPU) before the full
run.** It uses two PM30 seeds of refit 1 and one farm, writes to `.claude/scratch/`, and reads no
observed power from a test month: the R-po identity check compares predicted quantiles only, and
the scorer is exercised on origins before 2025-11-01 that the refit-1 networks trained on, which
checks the code path and decides nothing. The three guards of the skill are in the code: a test that
every imported attribute exists, a failure record holding the message and the traceback, and an
exit code that differs from the launcher's GPU-busy refusal.

**The run needs no GPU.** Predict-only covers 90 networks each of PM30 and C30 and 9 each of IX and
666 (refits 1 to 3), on about 145,000 headline rows per network and refit. The estimate is about 3
seconds of bisection per network for R-po and B, and about 1 minute for C with 21 nodes, so about
12 CPU-core-hours in all, run as 8 single-thread workers inside the slot the manager assigns. The
stop line is 20 CPU-core-hours, after which the worker asks the manager. The per-phase time log
records each job's device, start, and end.

**The expected peak memory is under 2 GB per worker, capped at 6 GB.** A served file's headline rows
hold about 435,000 rows by 11 quantiles in float64, about 40 MB; one network's predict-only frame
holds 145,000 rows by 18 inputs; arm C's quadrature runs in chunks of 20,000 rows by 21 nodes by 3
components, about 10 MB per array; and the bootstrap keeps per-block loss sums, not rows. Scoring
streams one file at a time, and the measured peak goes on the page.

## Order of work and reviews

**The order follows the skill's exploratory-series loop.** A first Sonnet agent writes the code; a
fresh Sonnet agent reviews the code against this plan (look-ahead, the parameter windows, the
predict-only path, the export match with experiments 742 and 745, and the scoring) before the first
predict-only run; a second fresh Sonnet agent reviews the fixed code if the first review finds many
problems; a third Sonnet agent runs the smoke test and then the phases behind their review markers;
a fourth Sonnet agent writes the result. A fresh Sonnet agent checks the write-up against the
printed report, and another runs the prose review. The plan review goes to Opus, which the manager
assigns for plans; the maintainer's standing rule that Opus runs every review overrides the skill's
Sonnet default wherever the manager applies the rule. Any audit trigger gets a fresh audit agent.

## Standing practices and earlier advice

**Standing practices followed:** cleaned data everywhere, through `studies.power.scan_power`;
stored predictions reused as controls before anything is fitted; tails and coverage at q01, q05,
q95, and q99; a day-ahead gallery and one 14-day horizon; the origin-time test; scoring streamed one
file at a time with the peak memory stated; a per-phase time log; review markers before each phase;
an anonymisation check before the pull request leaves draft; and the normalised MAE of the median
beside every contrast.

**Departures, with reasons:** no refit, so no monthly refit, no saved model, and no loss plot; no
four-month screen, because post-hoc arms cost minutes and the scored year is already stored; no
load-shift scenarios, because the farms are generators; no curtailment cost, which no solar
experiment on these files has computed; and no climatology refit, because experiment 745's scorer
builds the climatology row.

**Earlier advice followed:** clip a quantile at the largest earlier output, not at 1.0 (experiment
451, arm B); do not use a farm's maximum for solar (experiment 453, the third-highest half-hour in
arm B); judge a share limit by an interval, not a point (experiment 505, the K4 and arm intervals);
interpolate the ENS weather with production's method (experiment 742, the PM30 headline); expect
retraining noise of about 0.04 points per refit period (experiment 742, the reason part 1 refits
nothing); and check tail calibration month by month (experiment 468, the month slice). **Earlier
advice departed from:** experiment 453's advice to set capacity at the 99.9th percentile is the
starting point that arms A and C question, and experiment 499's two-constant tail widening is not
repeated, because experiment 659 found that the widening roughly doubled the solar share above q99.

## Part 2, sketched

**Part 2 runs only if part 1's verdict is `supported` or `partly supported`, and refits the solar
network with the winning capacity rule inside training.** The arms would be the PM30 recipe with
seeds 100 to 129: a control refit, the training target divided by the part-1 rule's capacity (a
margin or a raised cap), and, if arm C wins, a per-farm log-scale term whose spread starts at part
1's sigma and is integrated out of the training loss by the same quadrature, so the network learns
the spread jointly with the forecast. At about 1 minute per seed per refit (experiment 609), 3
arms, 30 seeds, and 3 refits take about 4.5 GPU-process-hours, inside a weekend's free workstation
GPU. Part 2 would test whether a capacity rule inside training beats the same rule applied after
the fact; a training-path change has retraining noise, which the 30 seeds and a seed-resampling
interval (experiment 745's method) cover. If part 1 finds the cap binding on fewer than 20% of the
failing farm-days, part 2 instead targets the shape of the clear-day tail, for example a widening
of the upper quantiles conditioned on K_ens and fitted on earlier months.

## Open questions for the maintainer

- **Is the 5% believability criterion the right bar,** or does an expert reader need a stricter one,
  such as the q99 peak above the observed peak on 19 of 20 forecast-clear days at every farm?
- **May a q99 above the farm's export limit appear in a forecast?** Experiment 636 found 0.4% to
  1.1% of half-hours at the inverter limit, so a q99 above the largest earlier output would look
  wrong to an expert who knows the farm's limit; arm B respects the limit and arms A and C may not.
- **Which file did the user read?** The page assumes experiment 666's `solar.parquet`; if the user
  read another file, that file joins the descriptive rows.

## Files (planned)

- **Code**, in `ml-experiments/00775-solar-effective-capacity-part-1/`:
    - `e00775_common.py`: the paths, files, arms, rows, and private labels; the attribute-existence
      check; the failure record and exit code.
    - `e00775_parameters.py`: computes `capacity_before`, m_r, c_f,r, and sigma_f,r per farm and
      refit from cleaned power before each refit, asserts the latest timestamp read, and prints the
      parameter table.
    - `e00775_predict.py`: predict-only for R-po, B, and C on the stored state files and inputs of
      experiments 666, 742, and 745, using experiment 666's network code; writes per-seed tables and
      the served forecast per file and arm.
    - `e00775_known_answer.py`: the identity checks, the quadrature check against Monte Carlo, and
      the synthetic-capacity check.
    - `e00775_score.py`: the slices, K_ens, the metrics, the eight contrasts, the verdict mapping,
      and the descriptive rows, printed to `scores/score_report.txt`.
    - `e00775_charts.py`: Figures 1 to 6.
- **Data (private)**, under `data/ml-experiments/00775-solar-effective-capacity-part-1/`:
  `parameters.parquet`, `predict/<file>/<arm>/` (per-seed tables and the served forecast),
  `scores/`, `charts/`, `time_log.csv`, and `private/labels.json`.
- **Read:** experiment 745's `export/PM30/`, `export/C30/`, and `export/PMw10/`, its `models/`,
  `fits/`, and `solar_inputs/`; experiment 742's `export/IX/`, `models/IX/`, and `solar_inputs/IX/`;
  and experiment 666's `models/`, `fits/solar/`, `solar_inputs/`, and the shared backtest folder's
  `solar.parquet`, `ground_truth_solar.parquet`, and `series_capacity.parquet`.
