---
id: "00788"
slug: solar-autumn-bias-decomposition
title: >-
  Is the solar neural network's autumn under-forecast a season that recurs every year, a trend over
  time such as panel degradation, or a stale capacity scale, a weather-model cloud bias, or low-sun
  shading?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: finished
kind: other
date: 2026-12-12
size: >-
  Anything else, light tier. (1) Stores one private Parquet table of per-half-hour errors and a
  JSON of printed facts in the data folder; fits no model and writes no predictions. (2) One design
  is defensible: re-score stored forecasts. (3) Spans code from experiments 666, 742, 745, 775, and
  782, whose functions it imports; their callers are in those experiments' Files sections. (4)
  Touches no serving path, no degradation rule, and no production package. Reviews: a fresh Opus
  review of the scorer and driver code that ends in PASS or FAIL (the light tier, under 1
  GPU-process-hour, here no GPU at all), an Opus review of the write-up against the printed report,
  and a Sonnet prose review.
hypothesis: >-
  The autumn under-forecast of the solar network's median recurs at the same calendar months in
  every year, so it is seasonal. It is not a time trend: panel degradation (about 0.5% of output
  per year for crystalline silicon) can lower the observed output by well under 1 point of capacity
  over the span studied, far below the 7.5 to 10.3 points of September and October 2026.
prediction: >-
  Written before the September and October 2025 forecasts were scored. (1) Arithmetic first:
  degradation of 0.5% per year of the mean daylight output explains at most 0.2 points of capacity
  in a year, and at most 0.5 points at a farm's peak output. (2) Autumn 2025 (origin months
  September and October 2025, the confirmatory block, never scored by experiment 782) has a pooled
  mean error of the median below -4 points in each of the two months, with the same sign as in
  2026 and at least half the size (at least 3.8 points in September and 5.2 points in October).
  (3) The mean of the two differences (error in 2026 minus error in 2025) has a 95% interval that
  includes zero or lies within 3 points of it, and its magnitude is under half of the mean 2026
  autumn error. (4) The per-refit capacity scale is within 5% of the stored effective capacity at
  every refit and varies by under 10% across refits, so a scale error of that size could move the
  error by under 3 points. (5) The physics-based power estimate, before the network corrects it,
  is biased in autumn by less than half the network's autumn error (the network, and not the
  weather-model cloud forecast, adds most of the bias). (6) Error does not concentrate below 10
  degrees of sun elevation. (7) Predicted verdict: `supported` (seasonal).
decision_rule: >-
  Written before the September and October 2025 forecasts were scored. Rows: daylight half-hours
  (sun elevation of 5 degrees or more) at the six metered solar farms, at every lead from 0 to 14
  days, of the monthly-refit forecast of experiment 782's family N0 (20 seeds, seed-averaged q50)
  served at refit age 0, origin months 2025-09 to 2026-10 (14 months). Error: 100 times (q50 minus
  observed power) over the farm's stored effective capacity, positive when the median is too
  high. E(y, m) is the pooled mean error of origin month m in year y. Origins whose 348 hours are
  not all observed are dropped, as in experiment 782. Development block: origin months
  2025-11 to 2026-10, which experiment 782 scored (July to October 2026 post hoc, so that look is
  exploratory). Confirmatory block: origin months 2025-09 and 2025-10, which no earlier experiment
  scored; they are opened once, after this plan is committed and pushed and the scorer's code has a
  PASS. Contrasts, all at 95% (two-sided; 7-day blocks of origins resampled within each origin
  month, 20,000 resamples, paired across the arms of a contrast): S, E(2025, m) for m = September
  and October; D, mean over m of E(2026, m) minus E(2025, m); R, the least-squares trend (points
  per year) of E on month-of-year effects plus a linear time trend over the 14 months (identified
  only by the two repeated months, which the page says). Verdict mapping, first match: (a) a
  control fails (the error reproduces experiment 782's stored age-0 cells within 0.05 points in
  every shared month, or fewer than 3 non-empty blocks in a month): `inconclusive`; (b) the
  seasonal reading holds (both S are negative with the interval's upper end below zero, each at
  least half the 2026 value in size, and the interval of D includes zero or its magnitude is under
  half the mean 2026 autumn error): `supported`; (c) the trend reading holds (the interval of D
  excludes zero, is negative, and its magnitude is at least half the mean 2026 autumn error, with
  S not negative): `refuted`; (d) every other case: `partly supported`, with the candidates a to c
  named. The candidates are descriptive and decide nothing: (a) the capacity-scale ratio `new_mw`
  (99.9th percentile of cleaned power over 730 days) to the stored effective capacity, and to the
  farm's 99.9th percentile of power in the 60 days before the refit; (b) the forecast
  clear-sky index of experiment 775's `kens` against the observed clear-sky index (observed daily
  energy over the farm's seasonal clear-day envelope), and the error of the physics-based power
  estimate `pl_mean` before the network corrects it, both by origin month, on day-ahead rows (12
  to 36 hours after the 12:00 UTC origin); (c) the mean error by sun-elevation bin (5 to 10, 10 to
  20, 20 to 30, 30 to 40, 40 degrees or more), autumn against the other months. No threshold or
  month changes after the first score of a block; a change after it is post hoc and labelled so.
  The smallest gain worth porting is not applicable: the experiment changes nothing.
benchmark: >-
  Experiment 782's stored age-0 cells of family N0 (control reproduction), and the same error
  computed in autumn 2025 against autumn 2026.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Pooled mean error of the median, E(y, m), in points of stored effective capacity (daylight
  half-hours with sun elevation of 5 degrees or more), by origin month and year, with 95%
  intervals from 7-day block resamples of origins within each origin month.
verdict: partly supported
best_arm: >-
  None. The experiment fits no arm. The autumn error has the same sign in both years, but its size
  grew from -3.4 and -2.1 points (September and October of the first year) to -7.0 and -10.0
  points (second year).
headline: >-
  The solar median's autumn under-forecast recurs in sign but not in size. Mean error of the
  median was -3.37 (95% interval -5.39 to -2.05) points of capacity in September and -2.13
  (-3.50 to -1.07) in October of the first year, and -7.02 (-10.55 to -2.81) and -9.96 (-11.74 to
  -7.00) a year later. The mean of the two differences, D, is -5.74 points (-8.11 to -3.02). Panel
  degradation can explain at most 0.17 points (0.5% of the mean daylight output of 34.9 points),
  or 0.5 points at full output.
lessons: >-
  Degradation explains at most 0.5 of the 5.7 points by which the autumn error grew, so the change
  between the two autumns has another cause. The capacity scale (the ratio of the refit's capacity
  scale to the stored capacity is 1.06 at every refit) and low sun (the autumn error is largest
  at 20 to 30 degrees of elevation, and smallest below 10 degrees) do not explain it. The weather
  side explains it better: the physics-based power estimate under-forecasts the autumn by more than
  the network does in every autumn month (-5.3, -3.7, -7.0, and -11.8 points), and the forecast
  clear-sky index minus the observed index fell by 0.03 in September and 0.14 in October between
  the two years, so the weather-model forecast became relatively more cloudy than the observed
  skies. Only two autumns exist, so a weather-year difference and a trend cannot be separated.
take_home_message: >-
  The solar forecast's median is too low in autumn in both years we can test, but the error grew
  from about 3 points of capacity to about 8.5 points. Panel degradation is far too small to
  explain a change of that size. The autumn error follows the weather-model forecast, which
  became more cloudy than the observed skies, so the next experiment should test the weather
  inputs and the physics-based estimate rather than the capacity scale, the refit schedule, or
  the low sun.
advice:
  - >-
    Do not blame panel degradation or the capacity scale for the solar autumn error: degradation
    is at most 0.5 points of capacity and the capacity scale is the same at every refit
    (candidate tests (a), section Candidates).
  - >-
    Test the weather inputs and the physics-based power estimate as the cause of the autumn
    under-forecast, because the physics estimate is more negative than the network in every
    autumn month (Candidates, physics estimate).
  - >-
    Treat one autumn as one weather year: score solar changes over at least two autumns before
    calling a seasonal bias fixed or unfixed (contrast D).
production_status: not-for-production
adopted_in: none
---

We asked whether the solar network's autumn under-forecast is a season that recurs each year or a
slow trend, such as panel degradation. The network forecasts the output of six metered solar farms.
We re-scored its stored forecasts for every month from September of the first year to October of
the second year, which gives two autumns to compare, and tested four other candidate causes on the
same half-hours. The error is negative in both autumns, but its size grew from about 3 points of
capacity to about 8.5. Degradation cannot be that large.

**The verdict is `partly supported`: autumn is negative in both years, but the first-year error
is under half the size of the second-year error.** On this page, "points of capacity" are
percentage points of each farm's stored effective capacity, an error is positive when the median
forecast is too high, and "Y1" and "Y2" are the first and second year of origin months. Arithmetic
first: panel degradation of 0.5% of output a year explains at most 0.17 points of capacity at the
mean daylight output of 34.9 points, and 0.5 points at full output. The observed change between the
two autumns, D, is -5.74 points (95% interval -8.11 to -3.02), so degradation is ruled out as the
main cause. The seasonal reading failed its half-size condition in both months (September Y1 -3.37
against a limit of -3.51, October Y1 -2.13 against -4.98), and the trend reading failed because the
first-year autumn error is itself negative with an interval below zero. The experiment has two
autumns, so a trend and a weather-year difference cannot be separated.

![Error of the solar median by origin month, 14 months](fig1_error_by_month.svg)

| Origin month | Year 1: error (95% interval) | Year 2: error (95% interval) | Second minus first |
|---|---|---|---:|
| September | -3.37 (-5.39 to -2.05) | -7.02 (-10.55 to -2.81) | -3.65 |
| October | -2.13 (-3.50 to -1.07) | -9.96 (-11.74 to -7.00) | -7.83 |

Intervals resample the 7-day blocks of origins within each month, 20,000 times. The regression of
the 14 monthly errors on month-of-year effects plus a linear trend gives a trend of -5.74 points a
year (-8.11 to -3.02), the same number as D: only the two repeated months identify the trend.
Five of the six farms have a negative error in each first-year autumn month and all six in each
second-year autumn month; in September Y1 the six farms' errors range from -6.4 to +13.8 points.

## Candidates

**The capacity scale (a) does not change between the autumns.** The fit's capacity scale (the 99.9th
percentile of cleaned power over 730 days) is 1.06 times the stored capacity at every refit (median
over farms; per farm 1.02 to 1.12). The ratio of that scale to each farm's 99.9th percentile of
power over the 60 days before the refit is 1.01 to 1.04 in the four autumn refits, so the scale is
not stale in autumn. The ratio runs up to 1.7 in winter only because the recent peak is low then.
A scale error would need to be 10% to 51% to explain the autumn errors at the mean forecast output.

**The weather side (b) changed between the autumns.** The physics-based power estimate, before
the network corrects it, has a day-ahead error of -5.3 and -3.7 points in September and October of Y1,
and -7.0 and -11.8 in Y2. The network's own day-ahead error is -0.8, -1.2, -3.3, and -8.4, so the
network corrects part of the physics error, and the physics error is larger than the network's
in all four months. The forecast clear-sky index minus the observed index (a proxy: the two indices
have different scales, so only the change is read) fell from +0.006 to -0.021 in September and from
+0.111 to -0.025 in October. Across the 14 months its correlation with the day-ahead error is only
0.26, so this is suggestive and not established.

![Day-ahead error of the median and of the physics-based estimate, autumn](fig2_network_and_physics.svg)

**Low sun (c) does not explain the autumn error.** The autumn error is -1.8 points at 5 to 10
degrees of sun elevation, -4.0 at 10 to 20, -7.8 at 20 to 30, -6.4 at 30 to 40, and -1.5 above
40, so the largest errors sit at mid elevations.

![Error of the median by sun elevation, autumn against other months](fig3_error_by_elevation.svg)

## Checks

- **Triggers.** One trigger of the experiment skill fired: the result contradicts predictions 2, 3,
  and 5. The candidates above are the tested explanations. An Opus agent re-derived the headline
  numbers from the stored forecasts as part of the write-up review (see Method). The median and the
  mean forecast, and the quantile scores, are not scored here, because the experiment scores only the
  median.
- **The control passed.** The error of the median reproduces experiment 782's stored refit-age-0
  cells to 1.8e-15 points in all 12 shared months. The plan's wording of rule (a) says the control
  fails when the error reproduces; the intended meaning, which the code uses, is that it fails when
  it does not.
- **Predictions.** Predictions 1 (degradation at most 0.2 and 0.5 points), 6 (error does not
  concentrate below 10 degrees), and part of 4 (the median farm's scale ratio stays between
  1.058 and 1.065 at every autumn refit) held. Prediction 2 failed: -3.37 and -2.13
  against a limit of -3.8 and -5.2 (half of
  experiment 782's -7.5 and -10.3, which come from its quarterly control; this experiment's own
  monthly second-year values are -7.02 and -9.96, giving limits of -3.51 and -4.98, and the verdict
  uses those). Prediction 3 failed (D excludes zero). Prediction 4 failed on its first clause: the
  scale is within 5% of the stored capacity for the median farm and not for all (1.02 to 1.12).
  Prediction 5 failed: the physics-based estimate is biased by more than the network. Prediction 7
  predicted `supported`.
- **Months with too few blocks.** None; every month has at least 3 non-empty blocks.
- **Code review.** The first Opus review of the script failed with two blockers, in the verdict
  function's trend condition and in the null filter of the observed clear-sky index; both were
  fixed and a second Opus review passed. The module docstring still says each resample draws 4
  blocks; the code draws as many as the month has non-empty blocks.

## Method

**Architecture.** The experiment fits no model.

- The forecasts are the stored 20-seed forecasts of experiment 782's family N0 (production's solar
  network PLP on half-hourly interpolated ensemble weather, 18 inputs), served at refit age 0,
  which is the production cadence of one refit per month.
- Each served quantile is the mean over the 20 seeds, sorted within the row; the median is the 6th
  of the 11 quantiles.
- Every input is known at the forecast origin, because experiment 745's inputs use the 00 UTC
  weather run 12 hours before the origin.

**Training regime.**

- Nothing is trained. The fits are experiment 782's, each trained on the half-hours before its
  refit date with the capacity scale of the 730 days before the refit; the 14 refits run from the
  first day of September of Y1 to the first day of October of Y2.
- The compute is CPU only, on cores 16 to 23 under a 16 GB memory cap, with 1-thread BLAS.

**Measurement.**

- Rows are the daylight half-hours (sun elevation of 5 degrees or more) at the six metered solar
  farms with an observation, at every lead to 14 days; origins from 2026-06-17 to 2026-06-30 and
  origins whose 348 hours are not all observed are dropped, as in experiment 782 (680,326 rows).
- The error is 100 times (median minus observed power) over the stored effective capacity.
- Intervals resample 7-day blocks of origins within each origin month, 20,000 times, at 95%.
- The development block is the months experiment 782 scored (origins from November of Y1 to
  October of Y2, with July to October a post hoc look in experiment 782, so exploratory here). The
  confirmatory block is September and October of Y1, never scored before and opened after the code
  review passed.
- Candidate (a) compares the fit's capacity scale with the stored capacity and with the 99.9th
  percentile of observed power in the 60 days before the refit. Candidate (b) compares the physics
  estimate `pl_mean * scale` with observed power on day-ahead rows (12 to 36 hours after the
  origin), and compares experiment 775's forecast clear-sky index with an observed index (daily
  observed energy over the 0.9 quantile of the daily energy of days within 15 days of the same day
  of the year, over the inputs' three years). Candidate (c) bins the error by sun elevation.
- Reviews: two Opus reviews of the script (a FAIL, then a PASS) and an Opus review of this page
  against the printed facts.

## Files

- `ml-experiments/00788-solar-autumn-bias-decomposition/e00788_decompose.py`: builds the scored
  rows, runs the control, the error table, the contrasts D and R, the candidates, and the decision;
  writes `facts_dev.json` and `facts_all.json` in the data folder.
- `.../e00788_charts.py`: draws the three figures from `printed_facts.json`.
- `.../printed_facts.json`: the printed facts of the full run; farms appear only as ranges.
- Reused from [experiment 782](../00782-solar-seasonal-bias-calendar-input-and-monthly-refits/result.md):
  the stored fits and cells, and the month helper; from
  [experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md): the input
  tables; from [experiment 775](../00775-solar-effective-capacity-part-1/result.md): the definition
  of the forecast clear-sky index.
- Data (not committed): `data/ml-experiments/00788-solar-autumn-bias-decomposition/` holds the
  facts, the private per-farm table under labels drawn from the operating system's entropy, and the
  review verdict files.
