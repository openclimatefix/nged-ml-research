---
id: "00743"
slug: solar-backtest-with-mean-preserving-spline-cloudiness
title: >-
  Does a mean-preserving spline of the clear-sky index, continuous across the ensemble's 3-hour
  and 6-hour windows, remove the window-edge kinks that production's upsampler leaves in the
  one-year solar backtest, and does it change the solar forecast's skill?
theme: generator-forecasting
also_relevant_to:
  - production-reference-and-best-guess
status: finished
kind: other
date: 2026-12-03
size: >-
  Anything else. (1) Stores private Parquet inputs and forecasts, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the
  hypothesis (a cubic histospline instead of Ruiz-Arias's quadratic splines, or Ruiz-Arias's own
  cubic relaxation where the bound binds); this experiment follows the published quadratic
  mean-preserving splines where the bound does not bind, and a discrete minimum-curvature fit
  where it does.
  (3) Spans code from experiments 742 and 666, which this folder imports, and production's
  clear-sky curve in `ml_core`. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract.
hypothesis: >-
  Replacing production's interval-aware shortwave upsampler (experiment 742's arm I), which
  rescales each native window on its own and so leaves a kink in the clear-sky index at every
  window edge, with a mean-preserving spline of the clear-sky index that keeps every window's mean
  exactly and is continuous with a continuous slope across window edges (arm S), removes most of
  the window-edge excess that arm I leaves in the median solar forecast, without changing the
  daylight CRPS by more than a few hundredths of a point of capacity.
prediction: >-
  Written before any run of arm S on backtest rows. (1) F, the fall of arm S's window-edge excess
  of q50 from arm I's (experiment 742's statistic, leads up to 144 h), is at least 50%, with a best
  guess of 70%, and the paired arm S minus arm I excess has an interval wholly below zero. (2) At
  the input level, the window-edge excess of `ghi_mean` falls by at least 75% from arm I's, and
  arm S's excess is within 1 percentage point of the input's daylight standard deviation of zero.
  (3) Skill: the overall daylight CRPS change (arm S minus arm I) is about -0.005 points of
  capacity, in a range of -0.02 to +0.01, with an interval that includes zero; the change at the
  window ends is about -0.01, and the change in the window middles about 0. The normalised MAE of
  the median moves by a similar amount with the same sign, and the skill score against climatology
  moves by less than 0.5 percentage points. (4) The predicted verdict is therefore `partly
  supported`.
decision_rule: >-
  Headline rows are daylight half-hours whose valid time is before 2026-07-01; arm S is the
  treatment and arm I the benchmark, each with ten seeds (0 to 9); arm I's seeds 0 to 2 are
  experiment 742's stored fits and seeds 3 to 9 are refitted here with experiment 742's arm I code
  and inputs. Every contrast pairs arm S's seed k with arm I's seed k on the same rows, and its
  change is the mean over the ten seeds of the paired per-seed change. Three quantities decide the
  verdict. F is the fall of the window-edge excess of the ten-seed mean forecast of arm S from that
  of arm I, as a point estimate; E is the upper end of the interval of the paired per-seed arm S
  minus arm I edge excess. [L, U] is the interval of the overall daylight CRPS change (arm S minus
  arm I), in points of capacity; this per-seed paired estimand, the mean over the ten seeds of the
  per-seed paired loss difference, decides the verdict. Beside it, the report prints the
  export-level change for overall daylight CRPS and normalised MAE of the median: the score of S10
  minus the score of I10, where S10 and I10 are the ten-seed mean forecasts after sorting within the
  row and the night zero, with an interval that resamples 14-day blocks of origins at the same
  Bonferroni level. The two estimands differ by design: the CRPS of a mean of forecasts is at most
  the mean of their CRPS, so the export-level change differs from U's point estimate by the
  difference between the arms in that ensemble gain. The export-level rows are outside the family
  and decide nothing, but a sign disagreement between U's point estimate and the export-level CRPS
  change triggers an audit before the result is written up. Every interval is at 99.737% (Bonferroni
  over the 19 contrasts below) and resamples 14-day blocks of origins and seeds jointly: each draw
  takes the blocks with replacement and the seeds 0 to 9 with replacement, and averages the paired
  change over the drawn blocks' rows and the drawn seeds, so the interval includes refit noise. The
  blocks-only interval, with all ten seeds in every draw, is a sensitivity row. The headline rows
  span about 18 blocks, so the ends of a 99.737% percentile interval rest on about 50 of the 40,000
  resampled means in each tail and are coarse. The kinks count as removed when F is 50% or more and
  E is below 0. The seed check holds when the overall change, arm S minus arm I, and at least 8 of
  the 10 per-seed changes in daylight CRPS share a sign. When the seed check fails, the skill change
  is reported as not separable from seed noise and no skill claim is made. Experiment 742's arm P is
  no placebo for this experiment: arm P refits experiment 666's stored inputs, but the effective
  capacity is recomputed from the current cleaned power, which is 0.04% to 0.11% above experiment
  666's stored value at three of the four refits, and arm P reproduces experiment 666 exactly at the
  refit where the two agree. P minus 666 therefore measures that capacity drift, not training noise.
  Arms S and I share the capacity, the truth, the rows, the seeds, and the network, so S minus I
  needs no correction from arm P. The smallest skill gain worth porting is 0.02 points of capacity
  (U below -0.02): porting the spline means a new resampler in `ml_core`, a review of it, and
  retraining or re-checking every model that reads shortwave, the Primary substation network
  included, so a gain that a paired interval only just separates from zero does not pay for that
  work on skill alone; 0.02 points is about the size of the gain experiment 742's plan expected at
  the window ends. The verdict is the first match in this ordered list. (a) U is +0.02 or more: `not
  supported`; this non-inferiority guard does not depend on the seed check. (b) The kinks are not
  removed: `refuted`, whatever the skill change, which is reported. (c) U is below -0.02 and the
  seed check holds: `supported`. (d) U is below 0 and the seed check holds: `small gain`. (e) Every
  other case (the kinks are removed and U lies between 0 and +0.02, or the seed check fails):
  `partly supported`. A `small gain` therefore needs the kinks removed as well. A `partly supported`
  or `small gain` result is a production candidate for smoothness only if the maintainer judges the
  recipient's complaint about steps worth the porting work; the page will say so rather than
  recommend it. The family of contrasts is arm S minus arm I with {daylight CRPS, normalised MAE of
  the median} x {all rows, 4 lead bands, window ends, window shoulders, window middles}, the
  ends-minus-middle difference of each metric, and the edge-excess contrast: 19 contrasts, 40,000
  resamples each. The blocks-only interval, and single origins and calendar months resampled jointly
  with seeds, give sensitivity rows for the overall CRPS change, outside the family. Months 2026-07
  to 2026-10 (by origin) are descriptive only.
benchmark: >-
  Arm I with ten seeds: experiment 742's stored per-seed fit files of seeds 0 to 2, read and not
  refitted, and seeds 3 to 9 refitted here into `fits/I_extra` with experiment 742's arm I code and
  inputs, averaged into `export/I10/solar.parquet` as arm S's export is, on the same rows;
  experiment 742's three-seed arm I export (`export/I/solar.parquet`, named I3) as the deliverable
  reference only; experiment 742's arm P (experiment 666's inputs refitted, which differs from
  experiment 666 by the drift in effective capacity described in the decision rule) for reference;
  experiment 666's stored `solar.parquet` for reference; and the climatology that experiment 742's
  scorer builds, for the skill score of every file.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median in points of capacity,
  q05-q95 coverage, tail shares above q99 and below q01, the skill score against climatology, each
  seed's CRPS, the window-edge excess of q50 by window position, and the window-edge excess of the
  inputs `ghi_mean` and `pl_mean`, by lead band (days 1, 2-3, 4-7, and 8-14).
verdict: not supported
best_arm: >-
  I (production's upsampler, ten seeds), the benchmark: daylight CRPS 2.6895 percentage points of
  capacity on the headline rows. Arm S (mean-preserving spline, ten seeds) is smoother, with a
  window-edge excess of q50 of 0.681 against 1.175 points of capacity, but its per-seed paired
  daylight CRPS change against arm I is +0.0090 [-0.0383, +0.0820] points of capacity (99.737%
  interval over 14-day blocks of origins and seeds), so arm S is not shown to be as accurate.
headline: >-
  The pre-registered verdict is `not supported`, by rule (a): the upper end U of the 99.737%
  interval of the per-seed paired daylight CRPS change, arm S minus arm I, is +0.0820 percentage
  points of capacity, above the +0.02-point limit on a loss. The spline cut the window-edge excess
  of the ten-seed median forecast by 42.1%, from 1.175 to 0.681 points of capacity, short of the 50%
  fall the decision rule required, although the paired per-seed edge excess, -0.475 [-0.875, -0.123]
  points of capacity, lies wholly below zero. The skill change is +0.0090 points of capacity per
  seed and +0.0034 [-0.0126, +0.0223] at the level of the ten-seed exports; only 5 of the 10
  per-seed changes share the sign of the overall change, so the skill change is not separable from
  retraining noise.
lessons: >-
  A mean-preserving spline of the clear-sky index removed the step from the shortwave input itself
  (the input's window-edge excess went from +0.78% to -0.69% of its daylight standard deviation) but
  removed only 42.1% of the window-edge excess of the forecast, so in this experiment most of what
  remained in arm I's forecast did not come from the shortwave upsampler. Arm S changed shortwave
  only, and the four inputs still held flat inside each 3-hour window carry the rest: in the audit's
  post-hoc prediction-only check, arm S's stored neural networks given those four inputs
  interpolated in time had an edge excess of -0.160 points of capacity, against 0.681 on their own
  inputs (the neural networks were trained on flat inputs, so the check tests their response and is
  not a refit). Ten seeds per arm showed how large retraining noise is for this solar neural
  network: per-seed paired changes ran from -0.064 to +0.125 points of capacity, a single seed's
  daylight CRPS over the headline rows had a standard deviation of 0.031 (arm I) and 0.039 (arm S)
  points of capacity across seeds, and pairing seed k of one arm with seed k of the other carried no
  information (correlation -0.12, post hoc).
take_home_message: >-
  A smooth curve that spreads the weather forecast's 3-hourly sunshine over half-hours, keeping
  each 3-hour average, made the jumps still left in the solar forecast at 09, 12, and 15 UTC 42%
  smaller than the live service's method leaves them, short of the 50% fall the experiment set out
  to show. The experiment could not tell whether the curve changed accuracy: the average daylight
  error changed by +0.009 percentage points of capacity, with an uncertainty range from -0.038 to
  +0.082 points that does not rule out a loss four times the 0.02-point limit, so the curve is not
  worth adding to the live service on this evidence. Giving the already-trained neural networks
  the four other weather inputs (humidity, longwave, precipitation, and surface pressure)
  interpolated in time as well, without retraining, removed the remaining jumps.
advice:
  - >-
    Interpolate every window-held ECMWF ENS input in time before judging a shortwave upsampler by
    the window-edge excess of a solar forecast; with only shortwave changed, the mean-preserving
    spline removed 42.1% of arm I's excess and left an excess of 0.681 points of capacity, while
    experiment 742's arm IX, with the other four inputs interpolated, reached 0.229 points of
    capacity (window-edge results).
  - >-
    Do not port the mean-preserving spline of the clear-sky index to production for skill: its
    per-seed paired daylight CRPS change against production's upsampler is +0.0090 [-0.0383,
    +0.0820] points of capacity, and 5 of 10 seeds agree in sign (verdict).
  - >-
    Fit at least ten seeds per arm, and resample seeds jointly with 14-day blocks of origins, for
    any skill contrast of experiment 666's solar neural network PLP; here the per-seed paired
    changes ran from -0.064 to +0.125 points of capacity, and even ten seeds leave a 95% half-width
    of about ±0.032 points of capacity from retraining alone, wider than a 0.02-point threshold
    (retraining-noise check).
  - >-
    Do not read a seed check from pairing seed k of one arm with seed k of another for this solar
    neural network: the two are independent training runs (correlation -0.12 here), and 8 or more
    of 10 changes shared a sign in only 5.1% of random pairings of the same 20 fits (post-hoc
    seed-pairing check).
  - >-
    Report the export-level change of the ten-seed mean forecasts beside the per-seed paired change;
    averaging ten seeds lowered the daylight CRPS by 0.030 (arm I) and 0.036 (arm S) points of
    capacity, so the two estimands differ by the difference in that gain (retraining-noise check).
production_status: not-for-production
adopted_in: none
---
**We asked whether a smoother way of turning the weather forecast's 3-hourly sunshine figures into
half-hourly figures removes the last small jumps at 09, 12, and 15 UTC from the solar forecast in
our one-year backtest, and whether it changes the forecast's accuracy.** The forecast comes from a
small neural network that forecasts the output of six metered solar farms up to 14 days ahead from
the ensemble weather forecast of the European Centre for Medium-Range Weather Forecasts (ECMWF). The
ensemble gives sunshine (shortwave radiation) as an average over each 3-hour window (6-hour after
144 hours ahead). [Experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md)
spread those averages over half-hours with the method our live forecasting service uses. That method
interpolates the ratio of forecast sunshine to clear-sky sunshine (the clear-sky index) and then
rescales each window on its own to keep the window's average. The rescaling leaves a bend in the
index at every window edge. This experiment replaced the live service's method with a
mean-preserving spline based on the published method of [Ruiz-Arias
(2022)](https://doi.org/10.1016/j.solener.2022.10.038), which fits one smooth curve through each
day's sunlit windows while keeping every window's average exactly. We trained the same neural
network on the new sunshine input ten times, once per random seed, brought experiment 742's version
up to ten seeds as well, and compared the two versions on the same half-hours.

**The smooth curve removed the bend from the sunshine input and 42% of the leftover jump from the
forecast, and the experiment could not tell whether accuracy changed: the uncertainty range does not
rule out a loss of up to 0.082 percentage points of capacity.** The pre-registered verdict is `not
supported`: the uncertainty range reaches above the 0.02-point loss the experiment set as its
limit, and the 42% fall is short of the 50% the plan required. We measured the jumps as the excess
jump: the jump in the median forecast across a window edge, minus the average jump across the
neighbouring half-hours, as a percentage of each farm's capacity. Percentage points of capacity are
written "points of capacity" below. The excess jump fell from 1.175 points of capacity with the live
service's method to 0.681 with the smooth curve; observed power has an excess of 0.116 points of
capacity. The forecast's average daylight error changed by +0.009 points of capacity, on an error
of about 2.7 points of capacity, with an uncertainty range from -0.038 to +0.082. Measured on a
single seed of each version, the change ran from -0.064 to +0.125 points of capacity, depending on
the seed.

## Verdict

**The daylight CRPS is the forecast's average probabilistic error, in points of capacity, and a
negative change is an improvement.** CRPS (continuous ranked probability score) is here the mean
over the 11 forecast quantiles of the pinball loss, scored on daylight half-hours with a valid time
before 2026-07-01 (502,266 scored half-hours, one per farm, forecast origin, and valid time). The
normalised MAE (mean absolute error) of the median is the mean absolute difference between q50 (the
median forecast) and observed power, in the same units. The window-edge excess is the excess jump
defined above, averaged over 09:30, 12:30, and 15:30 UTC at leads up to 144 hours. Arm S is the
mean-preserving spline and arm I is the live service's upsampler
(`ml_core.features._radiation._resample_radiation`), each the solar neural network PLP of
[experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md)
(physics-lite power plus raw weather) trained with ten seeds. Every contrast pairs seed k of arm S
with seed k of arm I, and every interval is at 99.737% (Bonferroni over 19 contrasts) and resamples
14-day blocks of origins and seeds jointly.

**The pre-registered verdict is `not supported`, by rule (a): the decision rule gives that verdict
whenever U, the upper end of the interval of the overall daylight CRPS change of arm S minus arm I,
is +0.02 points of capacity or more, and U is +0.0820.** `e00743_score.py` applied the decision rule
exactly as written before the run and printed:

| Quantity | Value | Rule | Result |
|---|---|---|---|
| F, fall of the ten-seed window-edge excess, arm S from arm I | 42.1% | 50% or more | not met |
| E, upper end of the paired per-seed edge-excess change (points of capacity) | -0.123 | below 0 | met |
| Overall daylight CRPS change, arm S minus arm I, points of capacity (U is the upper end) | +0.0090 [-0.0383, +0.0820] | (a) U below +0.02 | not met |
| Seed check: per-seed changes sharing the overall sign | 5 of 10 | 8 or more | not met |

**Rule (a) is the first match, so the verdict is `not supported` whatever the other three
quantities say.** Rule (b), which gives `refuted` when the spline does not remove the kinks (F below
50%, or E not below zero), would also have applied, because F is below 50%. The plan predicted F of
50% or more with a best guess of 70%, and the verdict `partly supported`; both predictions failed.
Rule (a) applies because the interval is wide, not because arm S scored clearly worse: its point
estimate, +0.0090, is inside the range of -0.02 to +0.01 that the plan predicted.

### How the window-edge excess changed

**The spline cut the window-edge excess of the ten-seed median forecast by 42.1%, and most of what
remains sits at 12:30 UTC.** Every number comes from the score section of `run_log.txt`. Arm I3 is
experiment 742's three-seed arm I export, and arm P is experiment 742's refit of experiment 666's
inputs. Every column is in points of capacity.

| Forecast | Edge excess | Excess at 09:30 | Excess at 12:30 | Excess at 15:30 |
|---|---|---|---|---|
| Observed power | 0.116 | 0.308 | 0.005 | 0.035 |
| Arm I (ten seeds) | 1.175 | 0.875 | 1.941 | 0.709 |
| Arm S (ten seeds) | 0.681 | 0.376 | 1.400 | 0.266 |
| Arm I3 (experiment 742, three seeds) | 1.151 | 0.649 | 2.196 | 0.608 |
| Arm P (experiment 742) | 3.599 | 2.657 | 4.502 | 3.638 |
| Experiment 666 | 3.489 | 2.588 | 4.483 | 3.396 |

**The paired per-seed change in edge excess, arm S minus arm I, is -0.475 [-0.875, -0.123] points
of capacity**, over 22,962 edge half-hours (one per farm, forecast, and window edge), 18 blocks of
14 days, and ten seeds, with no edge half-hour dropped. The spline therefore makes the forecast
smoother at the edges when seeds are resampled too, though by less than the plan predicted.
Experiment 742's arm IX, which kept the live service's sunshine method and interpolated the four
other window-held inputs in time, reached an excess of 0.229 points of capacity on the same
statistic.

**The spline removed the step from the sunshine input itself.** In units of each input's daylight
standard deviation in experiment 666's inputs, the window-edge excess of the ensemble-mean
shortwave `ghi_mean` was 14.28% in experiment 666, 0.78% in arm I, and -0.69% in arm S; for the
mean physics-lite power `pl_mean`, the figures are 14.54%, 0.74%, and -0.72%. Arm S's input jumps
slightly less across an edge than across the neighbouring half-hours. Prediction (2) therefore
held: the input excess fell by more than 75% from arm I's and ended within 1 percentage point of
zero. Arm I's shortwave spread inputs also stepped at 12:30 UTC, by 8.52% (`ghi_sd`) and 8.50%
(`pl_sd`), and the spline cut those to 0.71% and 0.63%. At the other two edges the spline raised
the excess of `ghi_sd` slightly, from 1.39% to 2.09% at 09:30 and from 1.64% to 2.26% at 15:30
(post hoc, audit).

**Away from the clear-sky floor the fall is 40.4%, so the floor boundaries do not explain the
shortfall (descriptive).** A floor-boundary edge has a neighbouring 3-hour window whose clear-sky
average is below 20 W/m2, where both arms keep a constant clear-sky index. Over the 17,916 edges
where both neighbouring windows are above the floor, the excess fell from 1.542 to 0.918 points of
capacity. Over the 5,046 floor-boundary edges the excess was already negative in both arms (-0.384
in arm I and -0.438 in arm S).

**Arm S changed shortwave only, and interpolating the four inputs still held flat inside each window
removed the remaining excess without retraining (post hoc, audit).** The four inputs are relative
humidity, longwave, precipitation, and surface pressure. The audit gave the stored neural networks
the same inputs with those four replaced by experiment 742's values interpolated in time, and
predicted again without refitting. Arm S's neural networks then had an edge excess of -0.160 points
of capacity, against 0.681 on their own inputs; the negative excess means the forecast changes
slightly less across an edge than across the neighbouring half-hours. The neural networks were
trained on flat inputs, so the check tests the trained neural networks' response and is not a
refit. The control, arm S's neural networks on arm S's inputs run on the CPU, reproduces the stored
export to 7.7e-6 MW. Arm I's neural networks on arm IX's inputs (0.283) come close to experiment
742's refitted arm IX (0.229, three seeds). The table gives the edge excess of the ten-seed mean
q50, from `scores/audit_checks_report.txt`, printed by `e00743_audit_checks.py`; the audit report is
in the private `data/ml-experiments/briefs/` folder.

| Neural networks and inputs | Mean (points of capacity) | 09:30 | 12:30 | 15:30 |
|---|---|---|---|---|
| Arm S, arm S inputs (control) | 0.681 | 0.376 | 1.400 | 0.266 |
| Arm S, all four held inputs interpolated | -0.160 | -0.073 | -0.317 | -0.090 |
| Arm S, humidity interpolated alone | -0.006 | -0.658 | 1.075 | -0.435 |
| Arm S, longwave interpolated alone | 0.703 | 0.968 | 0.565 | 0.578 |
| Arm S, precipitation interpolated alone | 0.591 | 0.446 | 1.003 | 0.325 |
| Arm S, pressure interpolated alone | 0.670 | 0.364 | 1.367 | 0.280 |
| Arm I, arm I inputs (control) | 1.175 | 0.875 | 1.941 | 0.709 |
| Arm I, arm IX inputs | 0.283 | 0.207 | 0.373 | 0.268 |

**No single input removes the excess at every edge.** The steps of humidity and longwave partly
cancel each other at 09:30 and 15:30, and longwave carries the largest share at 12:30.

### How the accuracy changed

**Every neural-network forecast except arm P scored within 0.008 points of capacity of every other,
and arm S's skill score against climatology is 0.11 percentage points of skill score below arm
I's.** Climatology forecasts each half-hour from the farm's own power at the same month and
half-hour before each refit date, and the skill score is one minus the ratio of a forecast's CRPS to
the climatology's. The table gives scores on the headline rows, from the score section of
`run_log.txt`; the arms are ten-seed means.

| Forecast | Daylight CRPS (points of capacity) | Normalised MAE of the median (points of capacity) | q05-q95 coverage (share) | Skill score against climatology (%) |
|---|---|---|---|---|
| Arm I (ten seeds) | 2.6895 | 10.3296 | 0.881 | 13.03 |
| Arm S (ten seeds) | 2.6929 | 10.3456 | 0.878 | 12.92 |
| Arm I3 (experiment 742) | 2.6958 | 10.3635 | 0.882 | 12.83 |
| Arm P (experiment 742) | 2.7241 | 10.5028 | 0.879 | 11.91 |
| Experiment 666 | 2.6969 | 10.3438 | 0.880 | 12.79 |
| Climatology | 3.0924 | 11.8995 | 0.915 | 0 |

**The paired changes by lead and by position inside the weather window all have intervals that
include zero.** The table gives the change, arm S minus arm I, averaged over the ten per-seed
changes, with 99.737% intervals over 14-day blocks of origins and seeds. Lead bands count days from
the 12:00 UTC forecast origin. The window ends are the two half-hours either side of a window edge,
the shoulders the next two in, and the middle the rest.

| Rows | Daylight CRPS change (points of capacity) | Normalised MAE change (points of capacity) |
|---|---|---|
| All | +0.0090 [-0.0383, +0.0820] | +0.0260 [-0.2012, +0.3526] |
| Lead 1 day | -0.0033 [-0.0415, +0.0455] | -0.0206 [-0.1601, +0.1804] |
| Lead 2-3 days | +0.0026 [-0.0443, +0.0584] | +0.0201 [-0.1741, +0.2577] |
| Lead 4-7 days | +0.0091 [-0.0548, +0.0942] | +0.0275 [-0.2655, +0.3920] |
| Lead 8-14 days | +0.0126 [-0.0393, +0.0949] | +0.0337 [-0.2458, +0.4256] |
| Window ends | +0.0075 [-0.0365, +0.0719] | +0.0309 [-0.1718, +0.3120] |
| Window shoulders | +0.0073 [-0.0358, +0.0674] | +0.0236 [-0.1855, +0.2919] |
| Window middle | +0.0104 [-0.0446, +0.0944] | +0.0249 [-0.2416, +0.4063] |
| Ends minus middle | -0.0029 [-0.0303, +0.0207] | +0.0059 [-0.1279, +0.1305] |

**The sensitivity rows, outside the family, agree in sign with the headline change and include
zero.** With all ten seeds in every draw (blocks only), the overall CRPS change is +0.0090 [-0.0096,
+0.0325]. Resampling single origins with seeds gives [-0.0332, +0.0646], and calendar months with
seeds [-0.0416, +0.0917].

**The export-level change agrees in sign with the per-seed change, so the decision rule did not
require its audit for a sign disagreement.** The export-level change compares the ten-seed mean
forecasts, S10 minus I10: +0.0034 [-0.0126, +0.0223] points of capacity for daylight CRPS and
+0.0160 [-0.0722, +0.1127] for the normalised MAE of the median, with intervals over 14-day blocks
only. The export-level rows decide nothing.

**The per-seed changes split five and five, so the seed check fails and no skill claim is made.**
The paired daylight CRPS change of each seed, arm S minus arm I:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Change (points of capacity) | +0.0072 | +0.0224 | +0.0461 | -0.0162 | -0.0240 | -0.0242 | -0.0169 | -0.0641 | +0.0346 | +0.1246 |

Seed 9 carries the largest change: arm S's seed 9 has the worst daylight CRPS of arm S's ten seeds
(2.8087) and arm I's seed 9 the best of arm I's (2.6841). Seed 9's change, +0.1246, pulls the upper
end of the joint interval up.

**Pairing seed k of arm S with seed k of arm I carries no information, so the seed check measures
noise (post hoc, audit).** Across the ten seeds, the correlation between arm S's and arm I's
single-seed CRPS is -0.12, and the standard deviation of the paired changes, 0.0521, exceeds the
unpaired value of 0.0493. Seed k of arm S and seed k of arm I are independent training runs: arm S
trains on different inputs, arm I's seeds 0 to 2 are experiment 742's fits, and seeds 3 to 9 are
refits. Over 2,000 random pairings of the same 20 fits, 8 or more of the 10 changes share a sign in
5.1% of pairings (median 6 of 10), so with a true change near zero the seed check almost never
passes. U runs from +0.053 to +0.090 over 200 pairings (median +0.079) and never falls below +0.02,
so rule (a) does not depend on the pairing.

**Months from July 2026 are descriptive and split two and two.** By origin month, arm S's CRPS was
lower than arm I's in July (3.1431 against 3.1794) and August (3.0624 against 3.0817), and higher in
September (3.7439 against 3.6831) and October (3.5316 against 3.4746).

### Retraining noise (post hoc)

**Ten seeds per arm give a direct estimate of how far retraining alone moves this solar neural
network's score, and the noise is a little larger than experiment 742's audit implied, by less than
ten seeds can resolve.** `e00743_posthoc.py` prints, on the headline rows, the standard deviation
across seeds of a single seed's daylight CRPS: 0.0309 points of capacity for arm I (seeds from
2.6841 to 2.7801) and 0.0385 for arm S (2.6623 to 2.8087). The ten paired per-seed changes have a
standard deviation of 0.0521, so the ten-seed mean change has a standard error of 0.0165 and a rough
95% half-width of ±0.032 points of capacity, from retraining noise alone.

**Experiment 742's audit implies a single-seed standard deviation over the year of 0.028 points of
capacity.** That audit put the retraining part of a contrast of two three-seed means over the
headline year at a standard deviation of 0.0230, and 0.0230 / sqrt(2/3) = 0.028. This experiment
measured 0.031 (arm I) and 0.0385 (arm S).

**Counting the 14-day blocks as well widens the interval of the overall per-seed paired daylight
CRPS change (post hoc, audit).** For that change, the audit's joint bootstrap of blocks and seeds at
95% gives -0.0226 to +0.0505, and the blocks-only 95% interval is -0.0039 to +0.0237.

**Averaging ten seeds lowers the daylight CRPS by about 0.03 points of capacity, by slightly more
for arm S, which is why the export-level change is smaller than the per-seed change (post hoc).**
The mean single-seed CRPS is 2.7197 for arm I and 2.7287 for arm S, against 2.6895 and 2.6929 for
the ten-seed exports: gains of 0.030 and 0.036 points of capacity.

## Figures

**Figure 1 shows the day-ahead median forecasts of the two arms lying almost on top of each other on
four example days, except that on example day 4 both arms drop at 09 UTC, arm S by more.** The days
are experiment 742's example days, chosen by its pre-registered rule before any chart was drawn.
Solar farm A is one of the six solar farms, under a label drawn at random and kept privately; power
is a share of capacity, and no day carries a date.

![Day-ahead forecasts of arms I and S on four example days at Solar farm A, with observed
power](forecast_examples.svg)

**Figure 2 shows the half-hourly shortwave input of both arms on the same four days, where the two
ensemble means are hard to tell apart at this scale.** The thin lines are 9 of the 51 ensemble
members, and the bold lines the ensemble mean.

![Half-hourly shortwave input of arms I and S on the same four days](shortwave_examples.svg)

**Figure 3 shows the jump across the 09, 12, and 15 UTC window edges shrinking from experiment 666
to arm I to arm S, over all six farms and every forecast up to 6 days ahead.** Observed power has no
spike at the window edges. Arm S keeps a spike at 12 UTC, smaller than arm I's.

![Mean absolute half-hour change in the median forecast by time of day, for experiment 666, arms
I and S, and observed power](edge_profile.svg)

**Figure 4 shows the spline on a synthetic run, where the truth is known: the spline follows the
smooth truth, and the live service's upsampler bends at every window edge, most visibly on the
6-hour windows.**

![Clear-sky index of three synthetic members: the truth, the live service's upsampler, and the
spline](synthetic_index.svg)

**Figure 5 shows the same comparison on four real days from runs before the backtest year, at Solar
farm A's location.** Some of the upsampler's member curves bend at window edges, and the spline's
member curves do not; the ensemble means of the two methods stay close.

![Half-hourly shortwave of the live service's upsampler and the spline on four real
days](real_shortwave.svg)

**Figure 6 shows the training and stopping-window losses of one fit per arm, which behave alike
(added post hoc).** The fit is the one at the second of the four refit dates, seed 0. The
stopping-window loss flattens after about 3 epochs, and the kept epoch is 9 for arm I and 7 for arm
S.

![Training and stopping-window losses per epoch for arms I and S, second refit, seed
0](losses.svg)

**Figure 7 shows one forecast over its whole 14-day horizon, where the two arms are hard to tell
apart at this scale (added post hoc).** The forecast is the one that example day 2 of Figure 1 comes
from, at Solar farm A.

![One 14-day forecast of arms I and S at Solar farm A, with observed power](horizon.svg)

## Checks

- **Reproducibility:** arm I's seed 0, refitted here at the first refit date, equals experiment
  742's stored seed-0 file on all 185,472 rows, with a largest difference of 0 MW, so the refitted
  arm I seeds 3 to 9 come from the same code path as experiment 742's.
- **Median forecast minus mean forecast, per farm (post hoc):** the mean comes from a
  piecewise-linear quantile function through the 11 levels, held flat below q01 and above q99. On
  the headline rows, q50 minus the mean is +0.76 (arm I) and +0.80 (arm S) points of capacity
  overall, and positive at every farm, from +0.63 to +0.89. Arm S's median sits higher against
  observed power than arm I's at every farm (not tested against retraining noise): q50 minus
  observed power is +0.81 (arm I) and +1.08 (arm S) overall.

    | Farm | q50 minus mean, arm I (points of capacity) | q50 minus mean, arm S (points of capacity) | q50 minus observed, arm I (points of capacity) | q50 minus observed, arm S (points of capacity) |
    |---|---|---|---|---|
    | A | +0.85 | +0.89 | +0.66 | +0.92 |
    | B | +0.63 | +0.67 | +1.06 | +1.28 |
    | C | +0.73 | +0.78 | +2.24 | +2.62 |
    | D | +0.77 | +0.82 | -0.57 | -0.32 |
    | E | +0.78 | +0.82 | +1.20 | +1.46 |
    | F | +0.76 | +0.81 | +0.17 | +0.46 |
    | All | +0.76 | +0.80 | +0.81 | +1.08 |

- **Error of the median beside every quantile-score contrast:** printed for every row of every
  contrast above. Overall, both metrics move the same way (+0.0090 and +0.0260).
- **Triggers:**
    - Trigger 2 (a result contradicts its own prediction) fired: F was 42.1% against a predicted
      50% or more, and the verdict was `not supported` against a predicted `partly supported`. The
      audit tested the explanation post hoc; "How the window-edge excess changed" gives the result.
    - Trigger 3 (the quantile score and the error of the median disagree in sign) fired only for
      the ends-minus-middle difference (CRPS -0.0029 against median error +0.0059), where both
      intervals include zero; per seed, the two metrics agree in sign at 8 of 10 seeds (post hoc,
      audit).
    - Trigger 4 (leaving one site out flips a sign or a verdict) did not fire, checked post hoc by
      the audit on the per-seed paired change that decides U. Without one farm the change runs
      from +0.0056 to +0.0112 and U from +0.069 to +0.090, and 5 of 10 seeds share the sign each
      time, so no farm flips the sign, the seed check, or the verdict.

        | Farm left out | Change (points of capacity) | 99.737% interval | Seeds sharing the sign |
        |---|---|---|---|
        | A | +0.0100 | [-0.0378, +0.0858] | 5 of 10 |
        | B | +0.0081 | [-0.0411, +0.0821] | 5 of 10 |
        | C | +0.0056 | [-0.0402, +0.0687] | 5 of 10 |
        | D | +0.0112 | [-0.0390, +0.0900] | 5 of 10 |
        | E | +0.0092 | [-0.0378, +0.0838] | 5 of 10 |
        | F | +0.0096 | [-0.0405, +0.0886] | 5 of 10 |

    - Triggers 1 (a control fails), 5 (a nested arm or a null control moves the score), 6 (a
      headline interval more than twice or less than half as wide as a sister experiment's), and 7
      (a later experiment depends on an unreplicated headline) did not fire. The reproducibility
      check passed. The joint interval of the overall CRPS change is 1.96 times as wide as
      experiment 742's interval for arm I against experiment 666, because this experiment's
      interval also resamples seeds; the blocks-only interval of the same change is 0.69 times as
      wide (both ratios post hoc).
- **Look-ahead:** every input of every arm comes from the 00 UTC run of the forecast's own day, and
  the spline reads only windows of that run; a synthetic check asserts that a second run passed
  alongside leaves the first run's values unchanged.
- **Spline solver:** across the six farms' inputs, the lower bound on the clear-sky index was
  active in 1.5% to 2.0% of (window, member) pairs, and no run needed the least-squares fallback.
- **Anonymisation:** the figures show one farm under a randomly drawn private label, as a share of
  capacity, on undated example days and on days counted from the forecast origin; the page gives no
  generator name, identifier, or size.

## Design

**The only change from experiment 742's arm I is the half-hour shortwave.** Arm S builds the 18
solar inputs exactly as arm I does: the six metered solar farms, the 00 UTC runs from 2024-04-01 to
2026-10-31, the 51 members, the rows, experiment 666's daylight flag, the training target read from
experiment 666's stored inputs, temperature and wind speed interpolated in time, and the four other
inputs held constant inside each native window. Only each member's half-hour shortwave comes from
the spline instead of from `ml_core.features._radiation._resample_radiation`, so the changed inputs
are `ghi_mean`, `ghi_sd`, and the four physics-lite columns derived from shortwave (`pl_mean`,
`pl_sd`, `cell_mean`, `cell_sd`). The fits, the refits, the neural network, and the export are
experiment 742's, imported from its folder; the number of seeds is not (next paragraph).

**Each arm has ten seeds, because three seeds cannot resolve the skill thresholds.** Experiment
742's audit found that refitting the same recipe moves the three-seed mean daylight CRPS by about
as much as this experiment's thresholds: a single seed's CRPS has a standard deviation of about
0.05 points of capacity within one refit, so with three seeds an arm S minus arm I contrast cannot
resolve a 0.02-point threshold. Arm S is therefore fitted with seeds 0 to 9 (40 fits: ten seeds at
each of the four refit dates). Arm I reuses experiment 742's stored seeds 0 to 2 and refits seeds 3
to 9 (28 fits: seven seeds at each of the four refit dates) with experiment 742's arm I
code and inputs, into this experiment's own folder; nothing is written to experiment 742's folder.
Before those fits, a reproducibility check refits arm I's seed 0 at the first refit date into this
experiment's folder and compares its quantiles with experiment 742's stored seed-0 file; a
difference is reported with its size and the run continues. Both arms' exports average the ten
seeds quantile by quantile.

**The spline follows the mean-preserving splines (mp-splines) of
[Ruiz-Arias (2022)](https://doi.org/10.1016/j.solener.2022.10.038), applied to the clear-sky
index.** Inside each native window the clear-sky index is a quadratic in time. Over a run of
contiguous usable windows, one linear system holds three kinds of equation: each window's average
of the half-hour shortwave (the index times production's Haurwitz half-hour clear-sky curve) equals
the ensemble's window average; the index and its slope are continuous at every inner window edge;
and, as in Ruiz-Arias, the second derivative is continuous at the first and last inner edge. The
average is therefore weighted by the clear-sky curve, so the window's sunshine, not its index, is
what is kept. A run of two windows takes a straight-line index and a single window a constant index.
The system is solved once per run of windows and shared by the 51 members.

**A spline never crosses a missing window, a window below the daylight floor, or a night.** A
window joins the spline only when its clear-sky average is at least production's
`DAYLIGHT_FLOOR_W_M2` (20 W/m2); a window below the floor keeps a constant clear-sky index, as in
production, and a window with no sunlight keeps its average as a constant. An edge where the
half-hours on both sides have no clear-sky sunshine ends the run of windows. That rule matters
after lead 144 h in summer, when the 18-24 and 00-06 UTC 6-hour windows both pass the floor:
without the rule, one spline would run across the nights for up to about 9 days. The 6-hour
windows after lead 144 h are wider pieces of the same spline, so the index stays continuous where
the width changes. The step between a window below the floor and its sunlit neighbour remains in
both arms, which the floor split of F in "How the window-edge excess changed" measures.

**The clear-sky index is bounded below by zero, and every window keeps its average exactly.** Where
a member's quadratic spline dips below zero on a sunlit half-hour anywhere in a run of windows, that
member's run is solved instead as a small quadratic programme. The unknowns are the run's half-hour
clear-sky index values, the objective is the sum of their squared second differences, and the
constraints are the exact clear-sky-weighted window averages and an index of at least zero on every
sunlit half-hour. Runs where the bound does not bind therefore use the quadratic spline, and runs
where the bound binds use this discrete minimum-curvature fit, which stays smooth through the bound
window instead of stepping at its edges. [Rymes and Myers
(2001)](https://doi.org/10.1016/S0038-092X(01)00052-4) restore each period's mean after clipping
negative values, which leaves a step at the edges of a clipped window, and Ruiz-Arias replaces the
offending quadratic and its neighbours with cubics; this experiment uses neither.

**A primal active-set method solves the quadratic programme, and the bound binds in under 2% of
(window, member) pairs.** The method both adds and drops bounds. On 118 runs of one farm spread over
the archive (plan-time smoke check), the bound was active in 1.7% of (window, member) pairs,
and at window edges next to a bound window the mean excess of the half-hour shortwave change was 1.9
W/m2 (95th percentile 5.7 W/m2), against 5.1 W/m2 (19.8 W/m2) for clipping each window and shifting
its other half-hours. The input build prints the share for every farm. There is no upper bound on
the index.

**The synthetic check (`e00743_synthetic_check.py`) passes.** On experiment 742's synthetic run (51
members whose clear-sky index is a smooth sine, at 53 degrees north near midsummer), every window
keeps its mean to 5e-16 of the largest window mean. The mean absolute change of the index across a
3-hour window edge is 0.0179 against 0.0178 inside a window (truth 0.0177 and 0.0178), where
production's upsampler gives 0.0269 against 0.0157. On the 6-hour windows the spline gives 0.0181
against 0.0169, and production's upsampler 0.0561 against 0.0118. The root mean square error of the
index against the truth falls from 0.0046 (production's upsampler) to 0.0003.

**In the synthetic check, the quadratic programme keeps the index non-negative and smooth next to a
dark window.** A dark window between bright windows makes the quadratic spline dip to an index of
-0.120. The quadratic programme keeps every half-hour non-negative and every window's average to
6e-13 W/m2, and its largest index excess at the dark window's edges is 0.051, against 0.138 for
clip-and-shift. On 200 random runs of windows, a quarter with two neighbouring windows of zero
average, the active-set method reaches the optimum of SciPy's SLSQP solver to 2e-14. The floor, gap,
night, run-independence, and width-change checks pass.

**Standing practices followed:** experiment 742's refit dates (2025-11-01, 2026-02-01, 2026-05-01,
2026-08-01), ten seeds per arm, neural network state files and loss histories saved in the data
folder, cleaned data, the capacity rule of experiment 666, stored forecasts of experiments 742 and
666 reused as the benchmark and references, a per-phase time log, review markers before each phase,
and tails reported. Departures: no climatology arm is refitted, and no load-shift scenarios apply.
Advice from earlier experiments followed: the effective-capacity divisor (experiment 453), and
scoring on identical rows (experiment 742).

## Method

**Architecture.**

- The solar neural network PLP (physics-lite power plus raw weather) of experiment 666, as in
  experiment 742: 18 inputs (the ensemble mean and spread of shortwave, temperature, and wind
  speed; relative humidity, longwave, precipitation, and surface pressure; the mean and spread of
  physics-lite power and cell temperature; the sun's elevation and the sine and cosine of its
  azimuth; and the lead), two hidden layers of 64 units, a three-component Gaussian mixture
  centred on the mean physics-lite power, no pretraining, and no farm column. Physics-lite power is
  a fixed irradiance-and-cell-temperature formula for solar power, computed for each ensemble
  member. The output is 11 quantiles (q01 to q99) read from the mixture.
- Arm S's per-member half-hour shortwave comes from `e00743_spline.py` ("Design") on the native
  per-member shortwave; arm I's comes from the live service's `_resample_radiation`. Every other
  input is built as in experiment 742's arm I.
- Every half-hour's inputs come from the 00 UTC run of the forecast's own day, and the spline reads
  only windows of that run, so no input is newer than the forecast origin.

**Training regime.**

- The weather is the 51-member ECMWF ensemble (ENS) forecast, 00 UTC runs from 2024-04-01 to
  2026-10-31, with the six metered solar farms and experiment 666's rows and daylight flag; the
  training target is read from experiment 666's stored inputs, as in experiment 742.
- Same as experiment 742: 20 epochs of AdamW (learning rate 2e-3, weight decay 1e-4, batch 2048),
  stopping window of the last 61 days, four refit dates (2025-11-01, 2026-02-01, 2026-05-01, and
  2026-08-01), daylight half-hours at leads from 12 h to under 348 h, and capacity at the 99.9th
  percentile of cleaned power over 730 days. Per-epoch training and stopping-window losses are
  stored per fit.
- Seeds 0 to 9 for arm S (40 fits: ten seeds at each of the four refit dates); arm I's seeds 0 to 2
  are experiment 742's stored fits, and seeds 3 to 9 were refitted here (28 fits: seven seeds at
  each of the four refit dates), after one reproducibility fit of seed 0 at the first refit date.
  The 69 fits ran one at a time on one GPU in 2,403 s by `time_log.csv` (35 s for the
  reproducibility fit, 979 s for arm I, and 1,389 s for arm S), about 0.67 GPU-process-hours, inside
  the 1.5 GPU-hour budget. The whole run took 48 minutes of wall time on cores 8 to 15.
- Export: the ten seeds of each arm averaged quantile by quantile, sorted within each row, and set
  to zero on half-hours where the sun is not above the horizon at the middle of the half-hour, in
  experiment 666's `solar.parquet` layout.

**Measurement.**

- Daylight rows with valid time before 2026-07-01 are the headline; origins from 2026-07 are
  descriptive. Each score compares the forecast with cleaned observed power, both divided by the
  farm's stored effective capacity, in points of capacity, with experiment 742's scorer functions.
- Each seed's forecast is sorted within the row and zeroed where the sun is down, as the export is.
  Contrasts pair seed k of arm S with seed k of arm I, and the change is the mean over the ten
  seeds of the paired per-seed change.
- Intervals resample 14-day blocks of origins and the ten seeds jointly, with replacement, 40,000
  times, at 99.737% (Bonferroni over 19 contrasts). The family is {daylight CRPS, normalised MAE of
  the median} x {all rows, four lead bands, window ends, window shoulders, window middles}, the
  ends-minus-middle difference of each metric, and the edge-excess contrast. The blocks-only
  interval, single origins, calendar months, and the export-level change S10 minus I10 are
  sensitivity rows outside the family.
- Window-edge excess: for each farm and forecast, the absolute change in q50 from the previous
  half-hour over the farm's stored effective capacity; the excess at an edge half-hour is that
  change minus the mean change at the half-hour before and the half-hour after, averaged over
  09:30, 12:30, and 15:30 UTC, at leads up to 144 h. F uses the ten-seed exports; the edge-excess
  contrast pairs each seed's excess on its daylight rows. The same statistic on `ghi_mean` and
  `pl_mean` is divided by each input's daylight standard deviation in experiment 666's inputs.
- Window position: the ends of a window are its first and last half-hour, the shoulders its second
  and second-last, and the middle the rest (3-hour windows to lead 144 h, 6-hour after).
- Skill score: one minus the ratio of each file's CRPS to the CRPS of experiment 742's climatology
  (the farm's own power at the same month and half-hour before each refit), on the same headline
  rows.
- Retraining noise: each seed's CRPS on the headline rows for arms S and I, and each seed's paired
  change for the seed check. `e00743_posthoc.py` adds, post hoc, the spread across seeds, the
  ensemble gain, the median-minus-mean table, and the leave-one-farm-out change at the export level
  (S10 minus I10, outside the family). `e00743_audit_checks.py` adds, post hoc, the
  leave-one-farm-out per-seed paired change that decides U, which "Checks" reports, the input edge
  diagnostic of all 18 inputs, the prediction-only check of the four held inputs, and the
  seed-pairing check.
- Measured peaks: 1.5 GB (synthetic check), 1.6 GB (inputs), 2.9 to 4.4 GB (fits), 4.2 GB (each
  export), 6.3 GB (score), and 1.6 GB (charts), each under its cap in `run_e00743.sh`.

## Deviations

**The run followed the plan, with no code fix between the plan's last amendment and the full
run.** Every phase ran once, at the plan's last commit, behind its review marker. The plan was
amended three times before the full run, each time before any run on rows of the backtest year:
to bound the clear-sky index with the quadratic programme and break runs of windows at nights, to
fit ten seeds per arm with the joint bootstrap and the seed check, and to print the export-level
change.

**Four additions came after the scores were seen, and each is labelled post hoc on this page:**
`e00743_posthoc.py` (the retraining-noise spread, the ensemble gain, the median-minus-mean table,
and the export-level leave-one-farm-out change); the audit's `e00743_audit_checks.py`, with its
output in `scores/audit_checks_report.txt` (the input edge diagnostic, the prediction-only check of
the four held inputs, the per-seed leave-one-farm-out change, and the seed-pairing check); and
Figures 6 and 7 (`e00743_extra_charts.py`). The two synthetic charts were renumbered from Figures 1
and 2 to Figures 4 and 5 for this page. Figures 4 and 5 come from a rerun of
`e00743_synthetic_check.py`, which printed the same check results as the full run.

## Files

- **Code**, in `ml-experiments/00743-solar-backtest-with-mean-preserving-spline-cloudiness/`:
    - `run_e00743.sh` runs the phases in order behind their review markers, under memory-capped
      scopes on cores 8 to 15, and writes the time log and the run log.
    - `e00743_spline.py` holds the mean-preserving spline and the minimum-curvature quadratic
      programme, as pure functions.
    - `e00743_synthetic_check.py` checks the spline on synthetic runs with a known answer and draws
      Figures 4 and 5.
    - `e00743_solar_inputs.py` builds arm S's 18 inputs, one parquet per farm.
    - `e00743_solar_fit.py` fits arm S, the extra seeds of arm I, and the reproducibility fit, and
      writes the per-seed quantile tables, the loss histories, and the neural network state files.
    - `e00743_export.py` averages each arm's ten seeds into its `solar.parquet`.
    - `e00743_score.py` prints the pre-registered report and the verdict.
    - `e00743_charts.py` draws Figures 1 to 3, and `e00743_extra_charts.py` Figures 6 and 7.
    - `e00743_posthoc.py` prints the post-hoc checks.
    - `e00743_audit_checks.py` prints the audit's post-hoc checks, from the stored neural networks
      and forecasts, with no refit.
    - `e00743_common.py` holds the paths, the seeds, and the private labels.

    The code imports the folders of [experiment
    742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) and [experiment
    666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), and the clear-sky
    curve and the upsampler from `ml_core`.

- **Data written (private)**, under
  `data/ml-experiments/00743-solar-backtest-with-mean-preserving-spline-cloudiness/`:
    - `solar_inputs/S/` holds arm S's inputs.
    - `fits/S/`, `fits/I_extra/`, and `fits/I_repro/` hold one quantile table (MW) and one loss
      history (`train`, `stop`, `best_epoch`) per refit date and seed; `models/` holds the matching
      neural network state files; `reproducibility_I.json` holds the reproducibility check.
    - `export/S/solar.parquet` and `export/I10/solar.parquet` are the ten-seed forecast files.
    - `scores/` holds the report's tables (`contrasts.csv`, `edge_excess.csv`,
      `edge_excess_floor_split.csv`, `input_edge_excess.csv`, `seed_scores.csv`, `seed_changes.csv`,
      and others), `posthoc_report.txt`, and `audit_checks_report.txt`; `run_log.txt` holds the
      printed report; `time_log.csv` the per-phase times; and `charts/` the rendered figures.
- **Data read:** experiment 742's `export/I/`, `export/P/`, `fits/I/`, `fits/P/`,
  `solar_inputs/I/`, `solar_inputs/P/` (the daylight flags), and `private/labels.json`; experiment
  666's `solar_inputs/`, `fits/solar/`, and stored `solar.parquet`; the ECMWF ENS store and the
  cleaned power.
