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
  Changes no contract. Reviews, all by fresh Opus agents under the maintainer's standing rule: a
  plan review, a code review before the first predict-only run (and a second if the first finds
  many problems), a review of the write-up against the printed report, and a prose review.
hypothesis: >-
  The 99% quantile (q99) of the six metered solar farms' one-year backtest sits below observed
  output on clear days partly because each neural network's quantiles are capped at an effective
  capacity (the 99.9th percentile of the farm's power over the 730 days before each refit) that
  clear-day output exceeds. Giving the forecast room above that capacity after the fact, by any of
  three rules whose parameters come from power before each refit, lowers the upper-tail pinball loss
  on days the weather forecast expects to be clear, without raising the overall daylight CRPS by
  0.02 points of capacity or more. The three rules are a headroom margin on the capacity (arm A), a
  clip raised to the farm's largest earlier daily output (arm B), and a log-normal distribution over
  the capacity (arm C).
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
  upper-tail pinball loss by 2% to 5% with an overall CRPS change inside ±0.01; (6) no arm meets
  the believability bar (a pooled share at or below 5% and no farm above 10%), so the expected
  verdict is `partly supported`; (7) the
  stored forecast on held-constant weather (file C30) has a believability share within 5 percentage
  points of PM30's, so the weather interpolation is not the main cause.
decision_rule: >-
  Headline file PM30; headline rows are experiment 745's: daylight half-hours (sun above the horizon
  at the half-hour's midpoint) at the six farms with valid time from 2025-11-01 to before
  2026-07-01. T is the upper-tail pinball loss on forecast-clear day-ahead rows; CRPS is the
  11-level daylight CRPS on all headline rows; both in points of the stored effective capacity.
  Every score is of the served (seed-averaged) forecast, and every contrast pairs an arm with the
  reference R0, which is the served forecast rebuilt from the predict-only control R-po by the same
  code as the arms. Nine deciding intervals (K1 to K3: arm A, B, and C minus R0 on PM30, each in T,
  in CRPS, and in the q01 pinball loss) form the Bonferroni family, so every interval is
  99.444% (1 - 0.05/9), from 40,000 resamples of 14-day blocks of origins; K4 (R on PM30 minus R
  on C30, in T and in the believability share) is printed at the same level outside the family. An
  arm passes the
  harm guard when the upper end of its CRPS interval is below +0.02 points (the solar-v1 headline
  tolerance), the upper end of its q01 pinball-loss interval is below +0.05 points (the solar-v1
  tail tolerance), and its pooled share above q99 on all headline rows stays at or above 0.5%. An
  arm gains when the upper end of its T interval is below its threshold: 0 for arms A and B, which
  port as one number per farm per refit, and -5% of R0's T for arm C, which adds a quadrature step
  to serving and a spread per farm. An arm meets the believability bar on PM30 when the pooled point
  estimate of the believability share is at or below 5% and no farm with at least 10
  forecast-clear day-ahead farm-days has a share above 10%. Verdict, first match: (a) R does not
  reproduce experiment 745's printed scores of PM30 and C30 to 4 decimal places, R-po differs from
  the stored per-seed quantiles by more than 1e-4 of `capacity_before` at any row and level, or
  fewer than 8 of the 14-day blocks hold a forecast-clear day-ahead farm-day: `inconclusive`, and
  the run stops; (b) an arm gains, passes the harm guard, meets the believability bar, and has a
  negative T point estimate on C30 too: `supported`; (c) an arm gains and passes the harm guard but
  misses the believability bar or the C30 sign: `partly supported`; (d) no arm meets (b) or (c),
  and arm C's T interval lies wholly below zero but its upper end is not below its -5% threshold,
  with the harm guard passed: `small gain`; (e) every other case: `not supported`. The best arm is
  the arm of the highest verdict with the lowest T. No arm parameter, slice, or threshold changes
  after the data look; a change after it is post hoc. Part 2 runs only on verdict `supported` or
  `partly supported`.
benchmark: >-
  R, the stored served forecasts unchanged: experiment 745's PM30 (headline) and C30 (30 seeds
  each), experiment 742's arm IX and experiment 666's `solar.parquet` (3 seeds each, descriptive),
  and the calibrated copy `solar_calibrated.parquet` (descriptive, R and arm A only), scored on
  identical rows; R0, the served forecast rebuilt from the predict-only control, as the paired
  reference of every arm; and the climatology row as experiment 745's scorer builds it.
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
  share above q99 from 1.76% to 1.17%. No experiment we found has tried the raised cap on solar.
- [Experiment 618](../00618-solar-effective-capacity-sunny-rows-and-known-answer-test/result.md)
  found clear-day output levels that differ between years by 11% to 14% at two farms, and
  [experiment 26](../00026-capacity-features-solar-wind/result.md) and the
  [effective-capacity study](../../studies/forecasts/effective-capacity.md) found that a capacity
  feature or a daily capacity estimate did not lower the forecast error detectably. No experiment we
  found has tested a distribution over the capacity.

**The shortfall may come only partly from the cap.** The Gaussian mixture of the solar neural
network can put mass above 1.0, because the training target is not capped, so a q99 that sits below
the cap on a clear day points to a tail that is too narrow, whatever the capacity. The clip-binding
diagnostic below separates the two causes before any arm is judged.

**A rescale of the stored quantiles cannot widen the tail relative to the median, so arms B and C
rerun the stored neural networks.** Arm A multiplies q50 and q99 by the same margin, so the ratio
of q99 to q50 is unchanged and the median rises with the tail. A cap raised on the stored quantiles
changes nothing, because every stored quantile already sits at or below 1.0 and the mass the cap
removed is lost. Arm B therefore recomputes the quantiles from the mixture with a higher cap, and
arm C recomputes them from a wider distribution, and both need the saved state files of every
seed. The state files exist for PM30, C30, IX, and 666 in the table below: 120 for each 30-seed
file and 12 for each 3-seed file, over 4 refits. The calibrated copy has no state files of its own,
because a post-processing step built the calibrated copy from experiment 666's file.

## The stored forecasts and the rows

**Every arm is applied to four stored solar backtest files, which differ in how the weather input
was spread over half-hours and in how many neural-network seeds were averaged, and R and arm A are
also applied to a fifth file, a calibrated copy of experiment 666's file.** All five forecast the
six metered solar farms from the 00 UTC run of the ECMWF ensemble (ENS) on the origin's day, with
the origin at 12:00 UTC, quarterly refits on 2025-11-01, 2026-02-01, and 2026-05-01, and the
physics-lite power neural network (arm PLP) of experiment 666.

| File | Source | Weather spread over half-hours | Seeds | Role |
|---|---|---|---|---|
| PM30 | [Experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) | Production's interpolation | 30 | Headline |
| C30 | Experiment 745 | Held constant inside each 3-hour window | 30 | Interpolation contrast and replicate |
| IX | [Experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) | All five inputs interpolated | 3 | Descriptive |
| 666 | Experiment 666's `solar.parquet` | Held constant | 3 | Descriptive; a candidate for the file the user read |
| 666cal | The shared backtest folder's `solar_calibrated.parquet` | Held constant | 3 | Descriptive, R and arm A only; the other candidate |

**Experiment 666's file and its calibrated copy are two candidates for the file the user read, and
the headline stays on the experiment 745 files.** The calibrated copy scales each quantile's
distance from q50 by a factor per farm, origin month, and lead band, fitted on the 90 days before
the origin month, so its q50 is the same as experiment 666's and its q99 differs. The believability
share, the clip-binding share, and T of both files print beside PM30's, outside the family. The
identity of the file the user read was settled outside this experiment, by comparing plotted q50
values with the stored files (see "Controls, smoke test, and compute"). The code
`e00775_file_identity.py` stays in the folder for a run in which the private query file exists.

**PM30 carries the headline because production already interpolates the weather this way, and
because 30 seeds average away most of the retraining noise.**
[Experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) found that a refit
of this network moves its three-seed mean CRPS by about 0.04 points of capacity per refit period, so
a refit-based test of a capacity rule would drown in that noise. A post-hoc change to a stored
forecast has no retraining noise: the arm and the control share every neural-network weight, and the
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
quantiles level by level, sorted within the row, then the night clamp). For the 666 file the night
clamp is experiment 668's (`e00668_clamp_fixes.py`), which the shared backtest folder's
`solar.parquet` carries; for PM30, C30, and IX it is the clamp inside the export code of experiments
745 and 742. The neural network's output is a three-component Gaussian mixture over the farm's
output as a fraction of `capacity_before`, the 99.9th percentile of all the farm's non-null cleaned
half-hours over the 730 days before the refit (`e00666_common.capacity_before`). Effective capacity
is a percentile of the farm's past power, not a physical limit, so every arm may put a quantile
above 1.0 of `capacity_before`. Every parameter below is computed per farm f and refit r from
cleaned power (`studies.power.scan_power`) with time before r only, and "day" means a UTC calendar
day.

- **R (control).** The stored served forecast, unchanged. R must reproduce experiment 745's printed
  daylight CRPS of 3.1032 (PM30) and 3.1141 (C30), and its shares above q99 of 0.0135 and 0.0133, on
  the headline rows.
- **R-po (predict-only control) and R0.** The stored state files of every seed, run in prediction
  only on the stored inputs through `e00666_network.predict_quantiles` with the cap at 1.0. R-po
  must equal the stored per-seed quantile tables to within 1e-4 of `capacity_before` at every row
  and level; the maximum and the mean absolute difference are printed. The tolerance allows for the
  stored tables having been computed on the GPU in float32, and the predict-only run uses the
  device the arms use. **For file 666 only, the stored table is first rescaled by its farm's capacity
  ratio, which is R-po's `new_mw` over the stored table's own `new_mw` column, and the 1e-4
  tolerance then applies unchanged.** The stored 666 forecasts were built on 9 November, before the
  cleaned power record was rewritten, so the capacity that the current record gives for one farm is
  0.04% to 0.11% above the stored capacity (ratios 1.0004 to 1.0011 over refits 1 to 3). The
  difference rescales every stored quantile of that farm by one factor. The same rescaling applies
  to every farm of file 666, with no farm special-cased. A ratio outside [0.995, 1.005] for any
  table fails the control, and the ratios go to `controls.json`, keyed by file 666's one-letter
  farm label and the refit number. This decision was made before any arm result existed. The files
  PM30, C30, and IX agree with the recomputed capacity and are compared without rescaling. R0 is
  the served forecast built from R-po's per-seed tables by the export code, and it is the paired
  reference of every arm, so that an arm at its null setting equals R0 exactly. Arms B and C reuse
  the R-po code path, so R-po proves that path before either arm is read.
- **A (headroom margin).** Every quantile of every per-seed table times m_r, which is the same as
  setting the capacity to m_r times `capacity_before` with the cap at 1.0. Arm A is applied to the
  R-po tables, and to the served file directly for 666cal. The margin comes from a held-out earlier
  year of power, never from a forecast or a test month. For each farm with cleaned power from r
  minus 1,095 days, cap'_f is the 99.9th percentile of all non-null half-hours over [r - 1,095 d,
  r - 365 d), and e_f(m) is the share of the daylight half-hours in the held-out year [r - 365 d, r)
  whose power exceeds m times cap'_f. m_r is the smallest value on the grid 1.000, 1.005, ...,
  1.300 at which the mean of e_f(m) over those farms, weighted by each farm's count of daylight
  half-hours, is at most 0.05%; if no grid value qualifies, m_r is 1.300 and the report says so.
  One margin per refit serves all six farms, because a single held-out year per farm is too noisy
  to set a margin farm by farm; the per-farm values are printed beside it. A farm without 1,095
  days of history before r takes the pooled margin and contributes nothing to it; five of the six
  farms have that history at every refit.
- **B (raised clip).** Predict-only through `e00666_network.mixture_quantiles` with `ceiling` set
  to c_f,r instead of 1.0. For each day in [r - 730 d, r) with at least 3 non-null cleaned
  half-hours, take the day's third-highest half-hour of power; c_f,r is the largest of those values
  divided by `capacity_before`, and at least 1.0. The third-highest half-hour drops a spike of one
  or two half-hours, such as the two-half-hour spike at 1.49 of capacity that experiment 453 found,
  while keeping a genuine clear-day plateau. The capacity scale is unchanged, so arm B moves only
  the quantiles that the cap had cut, and the bisection bracket of `mixture_quantiles` (2.0 either
  side of the mixture's centre) holds every cap arm B can set.
- **C (capacity distribution).** Predict-only with the capacity treated as `capacity_before` times
  S, where log S is normal with mean 0 and standard deviation sigma_f,r. Let M be the CDF of the
  neural network's mixture in fractions of `capacity_before`, and F the CDF of the mixture as
  `mixture_quantiles` clamps it: 0 below 0, M from 0 to 1, and 1 at and above 1, so F has an atom
  of mass 1 - M(1) at 1. The predictive CDF of each seed is G(y) = E[F(y / S)], which for y above
  0 is G(y) = (1 - M(1)) Phi(ln(y) / sigma_f,r) + sum over j of w_j M(min(y / s_j, 1)), where Phi
  is the standard normal CDF, s_j = exp(sqrt(2) sigma_f,r x_j), and w_j = h_j / sqrt(pi) from the
  21 nodes x_j and weights h_j of Gauss-Hermite quadrature
  (`numpy.polynomial.hermite.hermgauss(21)`). The first term integrates the atom at the cap
  exactly; the nodes integrate only the continuous part. Putting the atom through the nodes
  instead spreads its mass over 21 separate steps, and missed a Monte Carlo of a mixture with 5% of
  its mass above 1.0 by 0.007 in fraction units at 21 and at 41 nodes, against 0.0014 or less for
  the exact atom. Each of the 11 quantiles is found by
  40 steps of bisection on G over [0, max_j s_j], then the 11 are sorted, as `predict_quantiles`
  sorts them.
  sigma_f,r is the sample standard deviation (one degree of freedom removed) of the log of the
  99.9th percentile of all non-null half-hours in each non-overlapping 365-day block [r - 365 d, r),
  [r - 730 d, r - 365 d), and so on back to the start of the cleaned record, counting only blocks
  with at least 80% of their daylight half-hours present. A farm with fewer than 3 such blocks takes
  the median sigma of the other farms at that refit. The spread measures how far the farm's
  top-percentile output moved from year to year, which is what an uncertain capacity means here.
- **Descriptive grids, outside every decision.** Arm A at m in {1.02, 1.05, 1.10} on PM30 and C30
  costs no neural-network run, so it covers every seed. Arm C at sigma in {0.02, 0.05, 0.10} runs
  on PM30 only, and on only 10 of its 30 seeds: the 10 lowest seed ids, 100 to 109. Each sigma-grid
  row is scored against R0 served from the same 10 seeds (`R0s10`), never against the 30-seed R0,
  and every table and chart labels the row "on 10 of 30 seeds". The grid rows never enter the
  nine-interval family; the code asserts that the family holds exactly the nine deciding
  intervals. The grid draws how T, CRPS, and the believability share respond to the size of the
  change.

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
half-hours. K_ens is read from experiment 745's arm C inputs for every file, so every file is
scored on the same farm-days; the computation reads the inputs' `ghi_mean` and `elevation_deg`
columns and never their `actual` column. A farm-day is forecast-clear when K_ens is at least 0.75.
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
  day. A farm-day counts only when at least 90% of its daylight half-hours have an observation. The
  share is printed pooled, per farm with its count of farm-days, and with its 95% interval from the
  same 14-day blocks.
- **The believability bar:** a pooled share at or below 5%, and no farm with at least 10
  forecast-clear day-ahead farm-days above 10%. A calibrated forecast whose errors at the peak
  half-hours were perfectly correlated would score about 1%, and one whose errors at the six to
  eight half-hours of a clear-day plateau were independent would score at most about 6% to 8%, so a
  pooled 5% is what a calibrated forecast with strongly correlated errors at the plateau would
  reach. The six farms sit in one small area and share their weather, so the pooled share rests on
  far fewer independent days than farm-days, and one farm can fail badly while the pool passes. The
  per-farm limit stops a pooled pass from hiding one farm whose forecast an expert would see as
  wrong day after day. The share whose observed peak exceeds the q99 peak by more than 2 points of
  capacity, a gap a reader sees in a day-ahead chart, is printed beside the share and decides
  nothing.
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

**Nine deciding intervals form the Bonferroni family, so every interval is a two-sided 99.444%
interval.** The family holds every interval that can change the verdict: T, daylight CRPS, and the
q01 pinball loss for each of the three arms. K4 decides nothing and is printed at the same level
outside the family. The contrasts are paired on the run and the valid time through
`experiment_store.losses_for_bootstrap`, and read through
`studies.bootstrap.bootstrap_difference_at_level` with 14-day blocks of origins (block =
floor((origin date - 2025-11-01) / 14 days), passed as the month grouping, as experiment 742 does)
and 40,000 resamples, so each tail holds about 111 draws. The headline rows span 18 blocks, and
the T contrasts resample only the blocks that hold a forecast-clear day-ahead farm-day; the report
prints that count, and fewer than 8 such blocks makes the run `inconclusive`. The block-level
believability share of K4 is built with one loss row per farm-day, keyed on the day's first
daylight half-hour.

**Every interval is an interval over the weather, not over the seeds.** Each arm and its reference
are seed-averaged served forecasts that share every neural-network weight, so the frames carry one
constant `seed` value and the resampling draws only 14-day blocks. The arm's effect could differ
from seed to seed; the interval does not cover that spread, and part 2's refits do.

| Contrast | Difference | Metrics |
|---|---|---|
| K1 | Arm A minus R0, on PM30 | T; daylight CRPS; q01 pinball loss |
| K2 | Arm B minus R0, on PM30 | T; daylight CRPS; q01 pinball loss |
| K3 | Arm C minus R0, on PM30 | T; daylight CRPS; q01 pinball loss |
| K4 | R on PM30 minus R on C30 (outside the family) | T; believability share |

**The smallest gain worth porting differs by arm, because the arms differ in what they add to
serving.** Arms A and B each add one number per farm per refit, computed from power the serving
path already stores, so any gain whose interval excludes zero is worth porting. Arm C adds a
spread per farm per refit and a quadrature over the network's mixture at every forecast, so arm C
must lower T by at least 5% of R0's T. The 5% is the smallest change in the clear-day tail that we
judge a reader would see in a day-ahead chart, and the judgement has no measurement behind it.

**The verdict mapping is the ordered list in the front matter's `decision_rule`, written before any
number exists.** Its five outcomes, in brief:

- **`inconclusive`:** a control fails, or fewer than 8 blocks hold a forecast-clear day-ahead
  farm-day, and the run stops before any arm is read.
- **`supported`:** an arm lowers T past its threshold, passes the harm guard, meets the
  believability bar on PM30, and lowers T on C30 as well.
- **`partly supported`:** an arm gains and passes the harm guard, but misses the believability bar
  or the C30 replicate.
- **`small gain`:** no arm reaches `supported` or `partly supported`, and arm C's T interval lies
  wholly below zero, short of its 5% threshold, with the harm guard passed.
- **`not supported`:** every other case.

**The pre-registered numbers are reported first, and every number designed after the first score is
labelled post hoc.** The arms are reported on C30, IX, and 666, and R and arm A on 666cal, at the
same interval level, outside the family. Every contrast prints the normalised MAE of the median
beside it.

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
arm's score is computed, and are labelled interim. The data look reads observed power in the test
months, so every arm parameter, slice, and threshold is fixed by the rules on this page before the
data look runs, and a change after it is post hoc.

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
   as lines, and the nominal 1% and the pooled 5% of the believability bar as labelled rules.
4. **Response curves:** T, daylight CRPS, and the believability share against the descriptive grids
   of m (arm A, PM30 and C30) and sigma (arm C, PM30 only, labelled "on 10 of 30 seeds" and drawn
   against R0 on the same 10 seeds), with the pre-registered values marked.
5. **Clip binding:** the distribution of R's q99 over the cap at the peak half-hour of each
   forecast-clear day-ahead farm-day, on PM30 and C30, coloured by whether the farm-day failed the
   believability test.
6. **One forecast's 14-day horizon:** the forecast behind gallery day 3, from R and the best arm,
   against observed power, so the reader sees whether the bands widen with lead.

**No loss plot is drawn, because the experiment fits no network.**

## Controls, smoke test, and compute

**Three known-answer checks run before any real number:** arm A at m = 1, arm B at a cap of 1.0, and
arm C at sigma = 0 each reproduce R-po exactly; arm C's quadrature matches a Monte Carlo of 10^6
draws of S at every level, within 0.001 in fraction units on a synthetic three-component mixture
with no mass above 1.0, and within 0.005 on a synthetic mixture with 5% of its mass above 1.0, at
sigma 0.03, 0.08, and 0.10; a stored table scaled by 1.001 passes the identity tolerance after the
file 666 rescaling and fails without it, and one scaled by 1.02 fails on its capacity ratio; and a
synthetic farm whose true capacity is 1.1 times `capacity_before` shows arm B's cap and arm A's
margin moving the right way. If a quadrature check fails, the node count rises to 41 and the
compute estimate is redone before the full run.

**The smoke test runs every arm on the real files and the real device (CPU) before the full
run.** It uses two PM30 seeds of refit 1 and one farm, writes to `.claude/scratch/`, and reads no
observed power from a test month: the R-po identity check compares predicted quantiles only, and
the scorer is exercised on origins before 2025-11-01 that the refit-1 neural networks trained on,
which checks the code path and decides nothing. The smoke test could not run the file identity check
of "The stored forecasts and the rows", because the private query file is absent. The identity
question was settled outside the run: the maintainer's plotted q50 values match experiment 666's
stored solar file and its calibrated copy, and do not match experiment 745's files. The values,
the series, and the dates stay private. The phases script skips the `file_identity` phase in the
full run with a logged line whenever the query file is absent, and the headline stays on the
experiment 745 files. The three guards of the skill are
in the code: a test that every imported attribute exists, a failure record holding the message and
the traceback, and an exit code that differs from the launcher's GPU-busy refusal.

**The run needs no GPU.** Predict-only covers 90 neural networks each of PM30 and C30 and 9 each of
IX and 666 (refits 1 to 3), on about 125,000 to 185,000 rows per network and refit. The estimate is
about 3 seconds of bisection per neural network for R-po and B. The smoke test measured 21 seconds
per 14,700 rows for one run of arm C on one core, so about 228 seconds per run at 155,000 rows.
Arm C runs at the pre-registered sigma on all 30 seeds of PM30 and of C30 (90 networks each) and on
all seeds of IX and 666 (9 each): 198 runs. The three descriptive sigma values run on PM30 only,
on the 10 lowest seed ids, 100 to 109, at 3 refits: 90 runs. The total is 288 runs of arm C, about
18 CPU-core-hours, run as at most 5 single-thread workers on cores 8 to 15.

**The descriptive sigma grid was cut to 10 PM30 seeds before any real-data number was seen.** The
full grid (the 3 values on all 30 seeds of PM30 and of C30, beside the 198 runs at the
pre-registered sigma) would have been 738 runs, about 47 CPU-core-hours (range 38 to 57) at the
measured time per run, more than twice the stop line. The cut leaves the nine deciding intervals
unchanged, because the headline contrasts use only the pre-registered sigma.

**The stop line stays at 20 CPU-core-hours, and the manager approved the cut and kept that line.**
The worker sends the manager a "jobs starting" line with the job count, the projected
CPU-core-hours, the memory cap, and the cores, and a message at 15 CPU-core-hours. At 20 the code
stops before the next job and the worker asks the manager; a higher line that the manager agrees
is a one-line change to `CORE_HOURS_STOP`, re-checked like any other edit to reviewed code. The
per-phase time log records each job's device, start, and end.

**Every predict phase runs in its own systemd scope capped at 14 GB with no swap, every other
phase at 12 GB, and the cap never rises above 14 GB without asking the manager.** The smoke test's
largest process peaked at 2.06 GB. The full run uses 5 workers (`E775_WORKERS`, default 5, ceiling
8), so the 5 workers take about 10 GB of the 14 GB scope, and the other phases stay under 4 GB. A
phase starts only when `free -g` shows at least 25 GB available and the 1-minute load average in
`/proc/loadavg` is at most 24: the script re-checks every 5 minutes for up to 2 hours, prints one
line per check, and then refuses to start. A predict-only worker scans one farm's inputs at a time
with only the 22 columns the network reads, so it never holds a whole input file, and holds about
185,000 rows by 18 inputs (about 30 MB), the mixture's 9 parameters per row (about 13 MB), and arm
C's quadrature in chunks of 20,000 rows by 21 nodes by 3 components (about 10 MB per array).
Serving runs after the workers exit, and holds 30 seeds' per-seed tables of one refit, about
185,000 rows by 18 columns each, about 1 GB together. A served file's headline rows hold about
435,000 rows by 11 quantiles in float64, about 40 MB, and the bootstrap's loss frame about 435,000
rows per arm. Scoring streams one file at a time, and the measured peak goes on the page.

## Limitations and open questions

**The stored 666 forecasts of one farm were built with a capacity 0.04% to 0.11% below the current
record's.** The cleaned power record was rewritten after the stored 666 fits were made, so the R-po
identity check rescales the stored 666 tables by the capacity ratio. Every arm is paired with R0,
which the experiment's code rebuilds, so the arm comparisons are unaffected, and the headline files
PM30 and C30 are unaffected.

**The sigma grid uses 10 of the 30 PM30 seeds, so its rows carry more retraining noise than the
headline.** Each grid row is compared only with R0 served from the same 10 seeds, and the page
shows the grid as a description of the response shape, never as a test.

**Whether to move the headline to the 666 file is the maintainer's decision.** The maintainer's
plotted q50 values match experiment 666's stored solar file and its calibrated copy, and the
headline stays on the 745 files until that decision is made. The plan prints the 666 and 666cal
rows beside PM30's so that the decision has the numbers.

## Order of work and reviews

**The order follows the skill's exploratory-series loop, with every review by Opus under the
maintainer's standing rule.** A first Sonnet agent writes the code. A fresh Opus agent reviews the
code against this plan (look-ahead, the parameter windows, the predict-only path, arm C's
quadrature, the export match with experiments 666, 742, and 745, and the scoring) before the first
predict-only run, and a second fresh Opus agent reviews the fixed code if the first review finds
many problems. A third Sonnet agent runs the smoke test and then the phases behind their review
markers, and a fourth Sonnet agent writes the result. A fresh Opus agent checks the write-up
against the printed report, and another fresh Opus agent runs the prose review. Any audit trigger
gets a fresh Opus audit agent.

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
    - `e00775_known_answer.py`: the R-po identity checks, the quadrature checks against Monte
      Carlo, the synthetic-capacity check, and the check that the sigma grid runs on PM30's 10
      lowest seeds only, for 288 runs of arm C in all.
    - `e00775_file_identity.py`: the check of which stored file the user read, from the private
      q50 values and q99 peaks; prints to the private report only.
    - `e00775_score.py`: the slices, K_ens, the metrics, the nine deciding intervals and K4, the
      verdict mapping, and the descriptive rows, printed to `scores/score_report.txt`.
    - `e00775_charts.py`: Figures 1 to 6.
- **Data (private)**, under `data/ml-experiments/00775-solar-effective-capacity-part-1/`:
  `parameters.parquet`, `predict/<file>/<arm>/` (per-seed tables and the served forecast),
  `scores/`, `charts/`, `time_log.csv`, and `private/labels.json`.
- **Read:** experiment 745's `export/PM30/`, `export/C30/`, and `export/PMw10/`, its `models/`,
  `fits/`, and `solar_inputs/`; experiment 742's `export/IX/`, `models/IX/`, and `solar_inputs/IX/`;
  experiment 666's `models/`, `fits/solar/`, and `solar_inputs/`; experiment 668's
  `e00668_clamp_fixes.py` (the night clamp of the 666 file); and the shared backtest folder's
  `solar.parquet`, `solar_calibrated.parquet` (built by experiment 689's
  `e00689_make_calibrated_supply_and_solar.py`), `ground_truth_solar.parquet`, and
  `series_capacity.parquet`.
