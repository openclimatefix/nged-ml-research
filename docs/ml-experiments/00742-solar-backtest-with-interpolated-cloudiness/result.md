---
id: "00742"
slug: solar-backtest-with-interpolated-cloudiness
title: >-
  Does spreading the ensemble's 3-hourly shortwave radiation over its half-hours with production's
  interval-aware upsampler remove the steps at 09, 12, and 15 UTC from the one-year solar backtest,
  and does it improve the solar forecast?
theme: generator-forecasting
also_relevant_to:
  - production-reference-and-best-guess
status: finished
kind: other
date: 2026-12-03
size: >-
  Anything else. (1) Stores private Parquet forecasts, fitted-network state files, and per-epoch
  loss histories in the data folder only. (2) One design is defensible for the headline arm,
  because the change swaps one function for production's own function; a secondary arm and a
  placebo arm answer two questions the code review raised. (3) Spans code from experiments 666,
  659, 310, and 430, which this folder imports or copies, and from `ml_core`, which pins
  production's upsampler. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract.
hypothesis: >-
  Replacing the constant-within-window spreading of the ECMWF ENS shortwave radiation in
  experiment 666's solar inputs with production's interval-aware upsampler
  (`ml_core.features._radiation._resample_radiation`) removes the half-hour steps in the solar
  backtest at the edges of the ensemble's 3-hour windows, and lowers the daylight CRPS slightly,
  most of all at the half-hours either side of a window edge.
prediction: >-
  Written before any full-run score. (1) Arm I's window-edge excess of the median forecast (the
  mean absolute half-hour change in q50 at the half-hours ending 09:30, 12:30, and 15:30 UTC, minus
  the mean of the same statistic at the half-hours either side, each as a share of the farm's
  stored effective capacity, over leads up to 144 h) falls by at least 75% from experiment 666's
  value. (2) Skill: the best guess is a small gain, a change in daylight CRPS (arm I minus
  experiment 666) of about -0.05 points of capacity overall (a range of -0.15 to +0.02),
  concentrated at the window ends (about -0.08), smaller at the shoulders, and about 0 in the
  window middles, and largest in the 1-day and 2-3-day bands. Against climatology, the skill
  score (1 minus the ratio of CRPS) rises by about 1 percentage point. The change in the
  normalised MAE of the median has the same sign and a similar size. (3) The same edge statistic
  on observed power shows no edge excess (within 0.3 percentage points of zero). (4) Arm IX, which
  also interpolates the four extra inputs, lowers the edge excess by a few percentage points more
  than arm I, and its CRPS change differs from arm I's by less than 0.01 points. (5) The placebo arm
  P differs from experiment 666 by less than 0.01 points of daylight CRPS overall.
decision_rule: >-
  Headline rows are daylight half-hours whose valid time is before 2026-07-01. Arm I is the
  headline arm. Two quantities decide the verdict. F is the fall in arm I's window-edge excess from
  experiment 666's value, as a point estimate. [L, U] is the 99.861% interval, resampling 14-day
  blocks of origins, of the paired change in overall daylight CRPS (arm I minus experiment 666),
  in points of capacity. The +0.05 bound on U is a non-inferiority guard for replacing the stored
  deliverable, because production already uses the upsampler, so the change costs nothing to port
  and any gain whose interval excludes zero is worth having. The placebo holds when |P - 666| is
  less than half of |I - 666| in overall daylight CRPS (point estimates). The verdict is the first
  match in this ordered list. (a) U is +0.05 or more: `not supported`. (b) F is below 75%, the
  placebo holds, and U is below 0: `small gain`. (c) F is below 75%: `refuted`. (d) F is 75% or
  more, the placebo holds, and U is below 0: `supported`. (e) Every other case (F is 75% or more,
  U is below +0.05, and either U is 0 or more or the placebo fails): `partly supported`. An
  interval wholly below zero (U below 0) counts as excluding zero on the negative side, whatever
  its width. When the placebo fails, the report states that the skill change is not separable from
  training noise, and the skill claim is `inconclusive` whatever its interval; the claim about the
  window-edge steps (F against 75%) stands on its own and is reported separately. Arm IX is
  secondary and answers whether the extras explain any remaining step. The deliverable to the
  recipient is whichever of arms I and IX passes both the 75% rule and the +0.05 guard, with the
  larger fall in edge excess; if neither passes,
  experiment 666's file stays. Intervals resample whole 14-day blocks of origins. The family of
  contrasts is arms I and IX, each with {daylight CRPS, normalised MAE of the median} x {all rows,
  4 lead bands, window ends, window shoulders, window middles} plus the ends-minus-middle
  difference of each metric: 36 contrasts, so each interval has coverage 100 x (1 - 0.05 / 36) =
  99.861% and 72,000 resamples. Arm P's intervals, and the resampling of single origins and of
  calendar months, are reported at the same level outside the family. Months 2026-07 to 2026-10
  (by origin) are descriptive only.
benchmark: >-
  Experiment 666's stored `solar.parquet`, read and not refitted, on the same rows; arm P,
  experiment 666's inputs refitted with the same seeds; and `climatology` as experiment 666's
  `e00666_score.py` builds it, for the skill score of every file.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median in points of capacity,
  q05-q95 coverage, tail shares above q99 and below q01, the skill score against climatology, each
  seed's CRPS, and the window-edge excess of q50 and of six inputs, by lead band (days 1, 2-3, 4-7,
  and 8-14) and by position inside the native window.
verdict: refuted
best_arm: >-
  IX (shortwave from production's upsampler and the four other window-held inputs interpolated in
  time): window-edge excess of q50 down 93.5%, from 3.489 to 0.229 points of capacity; daylight
  CRPS change against experiment 666 -0.0123 [-0.0515, +0.0327] points of capacity (99.861%
  interval).
headline: >-
  The pre-registered headline arm I (shortwave from production's upsampler only) cut the excess
  half-hour change of the median forecast at 09:30, 12:30, and 15:30 UTC by 67.0%, short of the
  75% the hypothesis needed, so the hypothesis is refuted. Arm IX, which also interpolates
  humidity, longwave, precipitation, and surface pressure, cut the excess by 93.5% and is partly
  supported: its edge claim holds, and its skill claim is inconclusive because the placebo refit
  moved by more than half of its change. Against experiment 666's stored forecast, daylight CRPS
  changed by -0.0011 (arm I) and -0.0123 (arm IX) points of capacity, both with intervals about
  0.03 wide either side of zero. Post hoc, against the placebo refit that shares their capacity
  divisor and seeds, the changes are -0.0283 [-0.0638, +0.0045] and -0.0395 [-0.1055, +0.0152].
lessons: >-
  The steps in experiment 666's solar backtest came from every weather input that was held
  constant inside a 3-hour window, not only from shortwave: shortwave alone removed two thirds of
  the excess, and interpolating humidity, longwave, precipitation, and surface pressure removed
  nearly all the rest. Smoother inputs did not make the forecast measurably worse, and may make
  it slightly better at leads of 1 to 7 days. The placebo refit failed to reproduce experiment
  666, because the cleaned power store had changed since experiment 666 ran, which moved each
  refit's capacity divisor by up to 0.11%; with an unchanged divisor (the last refit) the refit
  reproduced experiment 666 bit for bit. A rescale of the target that small moved the three-seed
  mean CRPS by 0.027 points of capacity, which is as large as the input effect, so contrasts of
  this size need the stored divisor reused or more seeds.
take_home_message: >-
  Interpolating all the weather inputs in time, not only the sunshine, removes the visible steps
  at 09, 12, and 15 UTC from the solar backtest (93.5% of the excess step gone), and the forecast's
  accuracy stays about the same as the file sent before. The smoother file (arm IX) is ready to
  replace the solar backtest file. Production already upsamples shortwave this way and
  interpolates its other weather inputs in time, so there is nothing new to port.
advice:
  - >-
    Upsample ECMWF ENS shortwave with production's `_resample_radiation`, and interpolate every
    other window-held input in time as well; shortwave alone left a third of the window-edge step
    in the solar forecast (verdict; input edge table).
  - >-
    Reuse the reference experiment's stored capacity divisor (`new_mw`) in a placebo refit, or
    check that `capacity_before` still equals it; a 0.04-0.11% drift sent the placebo down a
    different training path and moved its CRPS by 0.027 points (post-hoc check).
  - >-
    Expect a refit of a solar PLP network on a target rescaled by about 0.1% to move the
    three-seed mean CRPS by about 0.03 points of capacity; do not read input effects smaller than
    that from one three-seed refit (post-hoc check; seed table).
  - >-
    Measure window-edge steps with the edge excess of q50 (change at the edge minus the mean of
    the neighbouring changes, over capacity) and the same statistic on each input, so the input
    that causes a step is found before refitting (input edge table).
production_status: not-for-production
adopted_in: none
---
**We asked whether a smoother way of turning the weather forecast's 3-hourly figures into
half-hourly figures removes the sharp steps that a recipient saw in our one-year solar forecast,
and whether it changes the forecast's accuracy.** The forecast is the one-year solar backtest of
[experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md): a small
neural network that forecasts the output of 6 metered solar farms up to 14 days ahead from the
ECMWF ensemble weather forecast. The ensemble gives sunshine (shortwave radiation) and four other
inputs (humidity, longwave radiation, precipitation, and surface pressure) as one value per 3-hour
window. Experiment 666 held each window's value flat across the window's half-hours, scaling only
the sunshine by the sun's height, so the network's inputs jumped wherever two windows met, at 09,
12, and 15 UTC, and the forecast jumped with them. We refitted the same neural network twice on
smoother inputs: once with the sunshine spread by the method that production uses, and once with
the four other inputs also interpolated in time. We measured the steps as the jump in the median
forecast across each window edge, minus the average jump across the neighbouring half-hours, as a
share of each farm's capacity.

**Smoothing the sunshine alone removed 67% of that excess jump, and smoothing all five inputs
removed 93.5% of it, while the forecast's accuracy stayed about the same.** The excess jump fell
from 3.49 percentage points of capacity in experiment 666 to 1.15 with the sunshine smoothed and to
0.23 with all five inputs smoothed; observed power has an excess of 0.12. The forecast's average
error (defined below) moved by less than its uncertainty in both cases. The version with all five
inputs smoothed is the file to send in place of experiment 666's solar file.

## Verdict

**The pre-registered hypothesis is refuted, because the headline arm removed less than the 75% of
the excess jump that the prediction required.** The experiment has three arms, each a refit of
experiment 666's solar network with 3 seeds and 4 refits: arm I takes shortwave from production's
upsampler (`ml_core.features._radiation._resample_radiation`), arm IX is arm I plus the four other
inputs interpolated in time, and arm P is a placebo that refits on experiment 666's own inputs. The
decision rule, applied by `e00742_score.py` exactly as written before the run, printed:

| Arm | Fall in the edge excess | Daylight CRPS change against experiment 666 (99.861% interval) | Placebo rule holds | Verdict |
|---|---|---|---|---|
| I (headline) | 67.0% | -0.0011 [-0.0289, +0.0324] | no | `refuted` |
| IX (secondary) | 93.5% | -0.0123 [-0.0515, +0.0327] | no | `partly supported` |

**Arm IX passes the deliverable rule and arm I does not.** The rule asks for a fall of 75% or more
and an upper interval bound below +0.05 points of capacity, so `e00742_score.py` printed
"deliverable: IX". For both arms the skill claim is inconclusive whatever its interval, because the
placebo arm P moved by +0.0272 points against experiment 666, more than half of either arm's
change. The window-edge claim stands on its own: met by arm IX, not met by arm I.

**The daylight CRPS is the forecast's average probabilistic error, in percent of the farm's
capacity, and a negative change is an improvement.** CRPS (continuous ranked probability score) is
here the mean over the 11 forecast quantiles of the pinball loss, scored on daylight half-hours with
a valid time before 2026-07-01 (502,266 rows across the 6 farms). A change of -0.03 points means the
forecast's average error fell by 0.03% of capacity, on errors of about 2.7% of capacity.

## How the accuracy changed

**Against experiment 666's stored forecast, neither arm changed the overall error by more than
0.013 points of capacity, and both intervals straddle zero.** Every number in the table comes from
`scores/score_report.txt`, on the headline rows.

| Forecast | Daylight CRPS (points of capacity) | Normalised MAE of the median (points of capacity) | Skill score against climatology (%) |
|---|---|---|---|
| Experiment 666 (stored) | 2.6969 | 10.3438 | 12.79 |
| Arm I | 2.6958 | 10.3635 | 12.83 |
| Arm IX | 2.6846 | 10.2800 | 13.19 |
| Arm P (placebo refit) | 2.7241 | 10.5028 | 11.91 |
| Climatology | 3.0924 | 11.8995 | 0 |

**The placebo refit, which should have landed on experiment 666, scored 0.027 points worse, so the
pre-registered contrast mixes the input change with a second change.** The post-hoc check below
finds that second change: a drift in the capacity divisor of the training target, which arms I and
IX share with arm P. Arm P is therefore the cleaner comparison for the effect of the inputs: arm P
shares the capacity divisor, the training truth, the rows, the seeds, and the network with arms I
and IX, and differs only in the inputs. The comparison against arm P was chosen after the scores
were seen, so every number from it is labelled post hoc.

**Post hoc, against arm P, smoothing the sunshine lowered the error by 0.028 points of capacity,
and smoothing all five inputs lowered it by 0.040, with both intervals reaching just past zero.**
The table gives the paired change in daylight CRPS, arm minus comparison, in points of capacity,
with 99.861% intervals that resample 14-day blocks of forecast origins. Lead bands count days from
the 12:00 UTC forecast origin; window ends are the two half-hours either side of a window edge,
shoulders the next two in, and middle the rest.

| Rows | I minus 666 (pre-registered) | IX minus 666 (pre-registered) | I minus P (post hoc) | IX minus P (post hoc) |
|---|---|---|---|---|
| All | -0.0011 [-0.0289, +0.0324] | -0.0123 [-0.0515, +0.0327] | -0.0283 [-0.0638, +0.0045] | -0.0395 [-0.1055, +0.0152] |
| Lead 1 day | -0.0577 [-0.1054, -0.0098] | -0.0358 [-0.0816, +0.0230] | -0.0448 [-0.0771, -0.0112] | -0.0228 [-0.0699, +0.0255] |
| Lead 2-3 days | -0.0441 [-0.0845, -0.0012] | -0.0167 [-0.0670, +0.0373] | -0.0343 [-0.0721, -0.0024] | -0.0069 [-0.0572, +0.0412] |
| Lead 4-7 days | -0.0175 [-0.0420, +0.0121] | -0.0180 [-0.0736, +0.0477] | -0.0374 [-0.0668, -0.0041] | -0.0378 [-0.1090, +0.0286] |
| Lead 8-14 days | +0.0294 [-0.0139, +0.0771] | -0.0042 [-0.0530, +0.0450] | -0.0189 [-0.0684, +0.0266] | -0.0524 [-0.1384, +0.0213] |
| Window ends | -0.0253 [-0.0536, +0.0077] | -0.0263 [-0.0730, +0.0230] | -0.0439 [-0.0783, -0.0097] | -0.0449 [-0.1039, +0.0084] |
| Window shoulders | -0.0138 [-0.0395, +0.0171] | -0.0122 [-0.0509, +0.0303] | -0.0246 [-0.0536, +0.0028] | -0.0230 [-0.0753, +0.0205] |
| Window middle | +0.0157 [-0.0208, +0.0549] | -0.0059 [-0.0460, +0.0392] | -0.0229 [-0.0653, +0.0138] | -0.0444 [-0.1214, +0.0179] |
| Ends minus middle | -0.0410 [-0.0762, -0.0103] | -0.0204 [-0.0436, +0.0048] | -0.0210 [-0.0407, +0.0015] | -0.0004 [-0.0237, +0.0256] |

**The median forecast's error moves the same way against arm P.** The normalised mean absolute
error of the median changes by -0.1393 [-0.3211, +0.0200] points for arm I minus arm P and by
-0.2228 [-0.5384, +0.0136] for arm IX minus arm P (post hoc). Against experiment 666 the same
changes are +0.0197 [-0.1208, +0.1879] for arm I and -0.0638 [-0.2433, +0.1323] for arm IX.

**The post-hoc gains are as large as the movement of the placebo itself, so they are suggestive
and not established.** The block bootstrap resamples forecast origins and treats the three-seed mean
as fixed; it does not include how far a refit can move. The placebo shows that distance: a 0.04% to
0.11% rescale of the training target moved the three-seed mean CRPS by +0.0272 points, about the
same size as the -0.0283 of arm I minus arm P. The single seeds of one arm spread over 0.02 to 0.07
points: experiment 666's from 2.705 to 2.725, arm P's from 2.728 to 2.767, arm I's from 2.698 to
2.723, and arm IX's from 2.695 to 2.763. The pattern in the post-hoc table, where arm I gains most
at leads of 1 to 7 days and at the window ends, is what smoother inputs should give, which a random
refit would not give systematically.

## Figures

**Figure 1 shows the median forecast losing its kink at 12 UTC on four example days, and keeping
the same shape elsewhere.** The days were chosen by the rule in "Chart rules (pre-registered)",
before any chart was drawn. Farm A is one of the 6 solar farms, under a label drawn at random and
kept privately; power is a share of capacity, and no day carries a date. The new forecast is arm
IX, the deliverable.

![Day-ahead forecasts of experiment 666 and arm IX on four example days at Solar farm A, with
observed power](forecast_examples.svg)

**Figure 2 shows where the kink came from: experiment 666's half-hourly sunshine input drops at
each window edge, and the upsampler's input does not.** The thin lines are 9 of the 51 ensemble
members, and the bold lines the ensemble mean.

![Half-hourly shortwave input of experiment 666 and of arms I and IX on the same four
days](shortwave_examples.svg)

**Figure 3 shows the excess jump at 09:30, 12:30, and 15:30 UTC shrinking from experiment 666 to
arm I to arm IX, over all 6 farms and every forecast up to 6 days ahead.** Observed power has no
spike at the window edges. Arm I keeps a smaller spike at 12:30, which arm IX removes.

![Mean absolute half-hour change in the median forecast by time of day, for experiment 666, arms
I and IX, and observed power](edge_profile.svg)

**The input diagnostic in `scores/score_report.txt` names the cause of arm I's remaining spike.**
In units of each input's daylight standard deviation, experiment 666's shortwave jumped by an
excess of 14.28% at the window edges, and the upsampler cut that to 0.78%. The four other inputs
stayed flat inside each window in arm I, and their excess jumps were 50.83% (humidity), 25.10%
(longwave), 27.00% (precipitation), and 8.90% (surface pressure). Arm IX cut all four to between
-1.19% and 0.00%.

**Figure 4 shows the training and stopping-window losses of one fit per arm, which behave alike in
all three arms.** The fit is the second of the four refits, seed 0. The training loss still falls
slowly at epoch 20, the stopping-window loss flattens after about 3 epochs, and arm IX's lowest
stopping-window loss fell at the last epoch. The stopping-window loss sits below the training loss
because the stopping window is the 61 winter days before the refit, when a farm's output is low.

![Training and stopping-window losses per epoch for arms I, IX, and P, second refit, seed
0](losses.svg)

## Why the placebo moved (post hoc)

**The placebo refit differs from experiment 666 only through the capacity divisor of its training
target, and reproduces experiment 666 bit for bit where the divisor is unchanged.** Each fit divides
the training target by the ratio of a new capacity (`capacity_before`, the 99.9th percentile of the
farm's cleaned power over the 730 days before the refit) to the farm's stored capacity, and
multiplies the forecast by that new capacity. `capacity_before` is recomputed from today's cleaned
power store, which has changed since experiment 666 ran. `e00742_posthoc.py` reads the fit files
and prints, per refit and seed (`scores/posthoc_report.txt`):

- **At the last refit,** arm P's new capacity equals experiment 666's stored `new_mw` at every farm,
  and arm P's q50 equals experiment 666's at every row for all 3 seeds. The monthly table of
  `score_report.txt` shows arm P's CRPS equal to experiment 666's for the three origin months that
  refit covers.
- **At the other three refits,** arm P's new capacity is up to 0.111%, 0.037%, and 0.075% above
  experiment 666's (never below), and arm P's q50 differs from experiment 666's by 0.79 to 2.57
  points of capacity on average and by up to 59 points on single half-hours.
- **Arms I and IX share arm P's new capacity** at every refit and seed, which the script asserts.

**A rescale of 0.1% cannot by itself move a forecast by tens of points, so the rescale must send
training down a different path.** The network's training is deterministic for fixed inputs, target,
and seed, as the last refit shows, and a slightly different target changes every gradient step. The
movement of arm P is therefore the movement of a refit on a target perturbed by about 0.1%, and the
same holds for arms I and IX against experiment 666.

## Checks

- **Median forecast minus mean forecast, per site:** not computed, because the stored forecasts
  are 11 quantiles with no mean.
- **Error of the median beside every quantile-score contrast:** printed for every row of every
  contrast. Against experiment 666, arm I's overall CRPS change (-0.0011) and its change in the
  error of the median (+0.0197) point in different directions, which is audit trigger 3; both
  intervals straddle zero, and against arm P the two changes agree in sign (post hoc).
- **Triggers that fired:** trigger 1 (the placebo control failed its rule) and trigger 2 (prediction
  5, that the placebo would land within 0.01 points of experiment 666, failed). This session tested
  an explanation and recorded it in "Why the placebo moved". Trigger 3 fired as above. Triggers 4
  to 7 did not fire: no leave-one-site-out check was run, the placebo's change sits inside its own
  interval's half-width, no sister experiment scores these rows, and no later experiment depends on
  the headline number. No audit has run yet; a manager decides whether one runs before merge.
- **Look-ahead:** every input of every arm comes from the 00 UTC run of the forecast's own day, and
  both interpolations read only windows of that run.
- **Anonymisation:** the figures show one farm under a randomly drawn private label, as a share of
  capacity, on undated example days; the page gives no generator name, identifier, or size.

## Lessons for later experiments

**Every input held flat inside a weather window makes a step, and the inputs other than shortwave
made a third of the steps here.** Find the input behind a step with the input edge diagnostic
before refitting.

**A placebo refit needs the reference's exact training target, including its capacity divisor.**
A drift of 0.04% to 0.11% in the divisor moved the three-seed mean CRPS by 0.027 points, as large
as the input effect under test. A later placebo should reuse the stored `new_mw`, or assert that
the recomputed value equals the stored one.

**Contrasts of a few hundredths of a point between two three-seed refits of this network are near
the size of refit-to-refit movement.** More seeds, or a seed-resampling interval, would be needed to
establish a gain of that size.

## Design

**The headline change touches only the shortwave input of the solar network.** Production's
[`_resample_radiation`](https://openclimatefix.github.io/nged-substation-forecast/architecture/nwp-variable-conventions/#radiation-resampling)
computes each window's clear-sky index against a Haurwitz clear-sky curve, interpolates the index
linearly between window midpoints within each daylight block, multiplies it by the half-hour
clear-sky curve, and rescales so each window keeps its native mean. Experiment 742 applies it to
each of the 51 members separately, and then computes the same 18 inputs as experiment 666. The
inputs that change are `ghi_mean`, `ghi_sd`, and the four physics-lite columns derived from
shortwave (`pl_mean`, `pl_sd`, `cell_mean`, `cell_sd`).

**Four other inputs also step at every window edge, because experiment 666 holds them constant
inside each window.** `relative_humidity`, `longwave`, `precipitation`, and `pressure_surface` are
ensemble means joined on the end of the native window that holds the half-hour, so all the
half-hours of one window share one value. Temperature and wind speed are already interpolated
linearly in time. A secondary arm tests whether these four extras explain any step the shortwave
change leaves behind.

**The experiment has three arms, each fitted with experiment 666's seeds and refits:**

- **Arm I (interpolated shortwave)** is the headline arm: shortwave from production's upsampler,
  the four extras as in experiment 666.
- **Arm IX (interpolated extras)** is arm I plus the four extras interpolated linearly in time,
  each half-hour taking the value at its own midpoint. Relative humidity and surface pressure are
  instantaneous values at the stamp's valid time, so each native value sits at its stamp, lead 0
  included. Longwave and precipitation are means over the window that ends at the stamp, so each
  native value sits at its window's midpoint. Half-hours outside the run's first and last anchors
  hold the nearest value.
- **Arm P (placebo)** refits the network on experiment 666's own stored inputs. Arm P minus
  experiment 666 measures how much a refit alone moves the score, and checks that the fit code
  reproduces experiment 666.

**Wind needs no change**, because the wind network reads no radiation. The 6 solar farms, the
runs (00 UTC, 2024-04-01 to 2026-10-31), the 51 members, the rows, and experiment 666's daylight
flag stay as they were, so that every forecast is scored on identical rows.

**Weather is origin-time only.** Every half-hour's inputs come from the same 00 UTC run, and both
interpolations read only windows of that run, so no input is newer than the origin.

**Standing practices followed:** monthly-or-quarterly refits as experiment 666 (4 refits: 2025-11-01,
2026-02-01, 2026-05-01, 2026-08-01), 3 seeds, model state files and loss histories saved in the data
folder, cleaned data, the capacity rule of experiment 666, stored forecasts of experiment 666 reused
as the benchmark, a per-phase time log, review markers before each phase, and tails reported.
Departures: no climatology arm is refitted (the climatology of experiment 666's scorer is rebuilt
as it builds it), and no load-shift scenarios apply.

## Method

- **Architecture.** The solar network PLP of experiment 666: 18 inputs, two hidden layers of 64
  units, a three-component Gaussian mixture centred on the mean physics-lite power, no pretraining,
  no farm column.
- **Changed inputs.** Arms I and IX: the per-member half-hour shortwave comes from
  `_resample_radiation` on the native per-member shortwave, instead of the native value times the
  ratio of the half-hour's cosine of the zenith to its window's mean cosine. Arm IX also
  interpolates the four extras as above. Temperature and wind speed are interpolated linearly as in
  experiment 666 in every arm.
- **Training regime.** Same as experiment 666: 20 epochs of AdamW (learning rate 2e-3, weight decay
  1e-4, batch 2048), stopping window of the last 61 days, 4 refits, 3 seeds, daylight half-hours at
  leads from 12 h to under 348 h, capacity at the 99.9th percentile of cleaned power over 730 days.
  Per-epoch training and stopping-window losses are stored per fit. The 36 fits (3 arms, 4 refits,
  3 seeds) ran one at a time on one GPU, in 452 s (arm I), 418 s (arm IX), and 421 s (arm P) by
  `time_log.csv`, about 0.36 GPU-process-hours in all.
- **Training truth.** Every arm trains on exactly the observed power that experiment 666 and arm P
  train on: arms I and IX read `actual` from experiment 666's stored inputs, joined on the run and
  the half-hour, and the input build asserts that the row keys and the null pattern of `actual`
  equal experiment 666's. The cleaned-power store has since dropped 3,378 half-hours of one farm
  between 2024-04-01 and 2024-06-16, so rebuilding `actual` from it would have changed the
  training target. The scoring divisor, `capacity_before`, differs from experiment 666's stored
  `new_mw` by up to 0.11%; every arm, arm P included, and experiment 666's stored forecast are
  scored with the same divisor, so the difference cancels in every paired contrast.
- **Training divisor (found after the run).** The fits also divide the training target by the
  ratio of `capacity_before` to the stored capacity, and multiply the forecast by `capacity_before`,
  so the same 0.04% to 0.11% drift changes the training target of arms I, IX, and P at three of the
  four refits, though not the stored forecast of experiment 666. "Why the placebo moved" gives the
  evidence.
- **Export.** Same layout as experiment 666's `solar.parquet`, one file per arm; every quantile is
  zero on half-hours where the sun is not above the horizon at the middle of the half-hour.
- **Measurement.** Daylight rows with valid time before 2026-07-01 are the headline; origins from
  2026-07 are descriptive. Scores are in points of capacity against cleaned observed power over the
  stored effective capacity. Intervals come from `studies.bootstrap`, resampling whole 14-day
  blocks of origins (block = floor((origin date - 2025-11-01) / 14 days), passed as the month
  grouping), at the Bonferroni level above. Resampling single origins and calendar months gives
  sensitivity rows for the overall CRPS change and its ends-minus-middle difference.
- **Position inside the native window.** The ends of a window are its first and last half-hour
  (the pair straddling each edge), the shoulders its second and second-last, and the middle the
  rest, for 3-hour windows to lead 144 h and 6-hour windows after. The headline test of where the
  effect lies is the change at the ends minus the change in the middle, bounded by a block
  bootstrap of the two means.
- **Skill score.** One minus the ratio of each file's CRPS to the CRPS of experiment 666's
  climatology (the farm's own power at the same month and half-hour before each refit, as
  `e00666_score.py` builds it), on the same headline rows, overall and by lead band.
- **Edge statistic.** For each series and forecast, the absolute change in q50 from the previous
  half-hour, divided by the farm's stored effective capacity (the same divisor the scores use,
  for every arm and for observed power); the excess at an edge half-hour is its value minus the
  mean of the half-hour before and the half-hour after, averaged over 09:30, 12:30, and 15:30, at
  leads up to 144 h. A diagnostic computes the same statistic on the inputs `ghi_mean`, `pl_mean`,
  and the four extras, for experiment 666's inputs and arms I and IX, each divided by the input's
  daylight standard deviation in experiment 666's inputs at the same farm.
- **Retraining noise.** The report prints each seed's CRPS on the headline rows for every arm and
  for experiment 666, from the per-seed fit files, beside the contrasts, and applies the placebo
  rule.
- **Post-hoc contrasts.** `e00742_posthoc.py` scores arms I and IX against arm P's stored file in
  place of experiment 666's, on the same headline rows, with the same metrics, scopes, 14-day-block
  bootstrap, 72,000 resamples, and 99.861% level as `e00742_score.py`, whose functions it imports.
  The script also compares each refit's and seed's fit file of arm P with experiment 666's.

## Chart rules (pre-registered)

**The write-up shows whether the new inputs make the forecast smoother with three kinds of
chart, drawn after the full run.** The rules for choosing the example days are fixed before any
chart is looked at. The chart farm is the farm labelled "A". A candidate day has at least 95% of
its observed half-hours between 04:00 and 20:00 UTC, and its clear-sky index is its observed energy
over the 90th percentile of that energy on candidate days within 15 days. The sunny, the
broken-cloud, and the overcast examples are the candidate days at the 5/6, 3/6, and 1/6 quantile
of that index, and a fourth example is the day at the median of the mean absolute half-hour change
of observed power among the days between the 1/3 and 2/3 quantiles; each half-hour change is taken
over the whole series sorted by time before the hours are filtered. (1) For each example day, the
forecast made at 12:00 UTC on the previous day (valid times 28 to 44 hours after its 00 UTC run):
q50 and the q05-q95 band of experiment 666 and of the deliverable arm, over the observed power,
with vertical rules at 09, 12, and 15 UTC and each half-hour drawn at its middle. (2) For the same
runs, the 51 members' half-hour shortwave input of experiment 666 and of arms I and IX, which shows
whether the steps disappear. (3) The mean absolute half-hour change in q50 by time of day, drawn at
the boundary between the two half-hours compared, for experiment 666, arms I and IX, and observed
power. The farm labels "Solar farm A" to "Solar farm F" are drawn once with
`secrets.SystemRandom().shuffle`, stored only in the private data folder, and never derived from a
seed in committed code. The charts plot power as a fraction of capacity and give no generator name
or identifier and no calendar date on any axis or caption (only "example day 1" and hours UTC), and
are exported as optimised SVG files.

## Deviations

**This plan was amended after a code review and after one smoke-test number had been seen.** The
first smoke test scored headline origins 2025-11-01 to 2025-11-03 for one farm and one refit, and
its edge excess (2.95 to 0.79 percentage points of the series' maximum, a 73% fall) was seen. The
14-day blocks of origins, arm IX and the input edge diagnostic, the effective-capacity divisor of
the edge statistic, and the split into window ends, shoulders, and middles were added after that
number was seen; arm P and the per-seed scores were added at the same time. Every later smoke test
reads origins before 2025-11-01 only.

**A second code review, before any full-run number existed, amended the plan again.** The verdict
mapping became the ordered list in the decision rule, which covers every case, including an
interval wholly below zero whose upper end is below +0.05 and a placebo failure. Arm IX's
relative humidity and surface pressure are anchored at their stamps, because both are
instantaneous; the first plan anchored all four extras at window midpoints. Arms I and IX read
their training target from experiment 666's stored inputs. The resamples rose from 40,000 to
72,000. Prediction (3) stays as written, but a smooth diurnal curve gives observed power a
non-zero edge excess of its own (the half-hour change near noon is small and rises towards
morning and evening), so the observed value is reported as a reference for the forecasts' excess,
not as a test of the plan.

**Every phase's review marker is created before the unattended full run starts**, so no review
happens between phases; the markers guard against starting a phase by accident, not against a
result seen mid-run.

## Files

- **Code**, in `ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/`:
    - `run_e00742.sh` runs the phases in order behind their review markers, under memory-capped
      scopes, and writes the time log.
    - `e00742_solar_inputs.py` builds the 18 inputs of arms I and IX, one parquet per farm.
    - `e00742_solar_fit.py` fits every arm (4 refits, 3 seeds), and writes the per-seed quantile
      tables, the loss histories, and the network state files.
    - `e00742_export.py` averages the seeds, zeroes the night, and writes each arm's
      `solar.parquet` in experiment 666's layout.
    - `e00742_synthetic_check.py` checks the shortwave upsampler and the interpolation of the four
      extras on synthetic days with a known answer, before the fits.
    - `e00742_score.py` scores every arm against experiment 666 and prints the pre-registered
      report and verdicts.
    - `e00742_charts.py` draws Figures 1 to 3, and `e00742_loss_chart.py` draws Figure 4.
    - `e00742_posthoc.py` prints the post-hoc capacity check and the contrasts against arm P.
    - `e00742_common.py` holds the paths, the arms, and the private labels.

    The code imports the other pieces from the folder of [experiment
    666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md) and production's
    upsampler from `ml_core`.

- **Data (private)**, under `data/ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/`:
    - `solar_inputs/<arm>/` holds the inputs of arms I and IX (written); arm P reads experiment
      666's `solar_inputs/` (read).
    - `fits/<arm>/` holds one quantile table (MW, with `new_mw`) and one loss history (`train`,
      `stop`, `best_epoch`) per refit and seed; `models/<arm>/` holds the network state files.
    - `export/<arm>/solar.parquet` is each arm's forecast file; `export/IX/` is the deliverable,
      with `DELIVERABLE_NOTES.md` beside it.
    - `scores/score_report.txt` is the pre-registered report, `scores/posthoc_report.txt` the
      post-hoc report, and `scores/contrasts.csv` and `scores/posthoc_contrasts_vs_P.csv` their
      contrast tables.
    - `charts/I/`, `charts/IX/`, and `charts/losses/` hold the rendered figures; `time_log.csv` and
      `run_log.txt` record the run; `private/labels.json` maps farms to their chart letters.
- **Read from experiment 666:** its stored `solar.parquet` in the shared backtest folder, its
  per-seed fit files in `fits/solar/`, and its inputs in `solar_inputs/`.
