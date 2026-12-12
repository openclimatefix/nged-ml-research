---
id: "00788"
slug: solar-autumn-bias-decomposition
title: >-
  Is the solar neural network's autumn under-forecast a season that recurs every year, or a trend
  over time such as panel degradation, a stale capacity scale, a cloud bias, or low-sun shading?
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
  grew from -3.37 and -2.13 points of capacity (September and October of the first year) to -7.02
  and -9.96 points (second year).
headline: >-
  The solar neural network's autumn under-forecast recurs in sign but not in size. The mean error
  of its median forecast was -3.37 (95% interval -5.39 to -2.05) points of capacity in September
  and -2.13 (-3.50 to -1.07) in October of the first year, and -7.02 (-10.55 to -2.81) and -9.96
  (-11.74 to -7.00) a year later. The mean of the two differences, second year minus first year, is
  -5.74 points (-8.11 to -3.02). Panel degradation of 0.5% of output a year can explain at most
  0.17 points (at the second-year autumn's mean observed daylight output of 34.9 points of
  capacity), or 0.5 points at full output.
lessons: >-
  Degradation explains at most 0.5 of the 5.7 points by which the autumn error grew, so the change
  between the two autumns has another cause. Two candidates do not explain it: the fit's capacity
  scale is 1.06 to 1.07 times the stored capacity at every refit, and the autumn error is largest
  at 20 to 30 degrees of sun elevation, not at low sun. A third candidate is suggestive and not
  established. The physics-based power estimate under-forecast more in the second autumn, mostly in
  October (-3.7 to -11.8 points), and the forecast cloudiness moved the same way against an observed
  proxy, but the estimate is below the network's median in 13 of the 14 months, and the same
  cloudiness gap appears in months with small errors. Only two autumns exist, so a weather-year
  difference and a trend cannot be separated.
take_home_message: >-
  The solar forecast's median is too low in autumn in both years we can test, but the average
  error of September and October grew from about 3 points of capacity to about 8.5 points.
  Panel degradation is far too small to explain a change of that size, and neither the capacity
  scale nor low sun explains it. The physics-based power estimate under-forecast more in the
  second autumn, but it is also low in most other months, so the cause is still open.
advice:
  - >-
    Do not blame panel degradation or the capacity scale for the solar autumn under-forecast:
    degradation is at most 0.5 points of capacity and the capacity scale is 1.06 to 1.07 times the
    stored capacity at every refit (the capacity-scale candidate).
  - >-
    Test the weather inputs and the physics-based power estimate against the autumn
    under-forecast, and compare them with the other months, because the physics estimate is below
    the network's median in 13 of 14 months (the physics-estimate candidate).
  - >-
    Score solar changes over at least two autumns before calling a seasonal bias fixed or unfixed,
    because the autumn error changed by -5.74 points between two consecutive autumns (second year
    minus first year).
production_status: not-for-production
adopted_in: none
---

We asked whether the autumn under-forecast of the solar neural network's median forecast is a
season that recurs every year or a trend over time. The neural network forecasts the output of six
metered solar farms. We re-scored its stored forecasts for the 14 months from September of the
first year to October of the second year, so that September and October appear twice. We also tested
three other candidate causes on the same half-hours: the capacity scale, the weather-driven physics
estimate, and low sun. The error of the median is negative (too low) in both autumns, but the
average of the September and October errors grew from about 3 points of capacity to about 8.5.
Panel degradation is far too small to be the reason.

**The verdict is `partly supported`: autumn is negative in both years, but the first-year error
is under half the size of the second-year error.** On this page, "points of capacity" are
percentage points of each farm's stored effective capacity, and an error is positive when the median
forecast is too high. The error is pooled over the six farms and all lead times from 0 to 14 days.
"First year" and "second year" (Y1 and Y2 in the figures) are the first and second year of origin
months, and an origin month is the month in which a forecast was issued. The page calls the seasonal
reading "supported" when both first-year autumn errors are negative, with intervals below zero, and at
least half the size of the second-year errors. It calls the trend reading "supported" when the change
between the years, D (the second-year error minus the first-year error, averaged over September and
October), is negative with an interval below zero, and at least half the size of the second-year
autumn error.

**Degradation is ruled out as the main cause by arithmetic.** Degradation of 0.5% of output a year
explains at most 0.17 points of capacity at the second-year autumn's mean observed daylight output
of 34.9 points, and at most 0.5 points at full output. D is -5.74 points (95% interval -8.11 to
-3.02). The seasonal reading fails its half-size condition in both months (September first year
-3.37 against a limit of -3.51, October first year -2.13 against -4.98), and the trend reading fails
because the first-year autumn error is negative with an interval below zero. Two autumns cannot
separate a trend from a difference in weather between two years.

![Error of the solar median by origin month, 14 months](fig1_error_by_month.svg)

| Origin month | First year: error (95% interval) | Second year: error (95% interval) | Second minus first |
|---|---|---|---:|
| September | -3.37 (-5.39 to -2.05) | -7.02 (-10.55 to -2.81) | -3.65 |
| October | -2.13 (-3.50 to -1.07) | -9.96 (-11.74 to -7.00) | -7.83 |

Intervals resample the 7-day blocks of origins within each month, 20,000 times. Each month holds at
most 4 blocks, so the intervals are coarse and should be read as rough. A regression of the 14
monthly errors on month-of-year effects plus a linear trend gives a trend of -5.74 points a year
(-8.11 to -3.02), the same number as D, because only the two repeated months identify the trend.
Five of the six farms have a negative error in each first-year autumn month and all six in each
second-year autumn month; in September of the first year the six farms' errors range from -6.4 to
+13.8 points.

## What else could explain the change between the autumns

**The capacity scale is the same at every refit.** The fit's capacity scale (the 99.9th percentile
of cleaned power over 730 days) is 1.06 to 1.07 times the stored capacity at every refit (median
over farms; per farm 1.02 to 1.12). The ratio of the scale to each farm's 99.9th percentile of
power in the 60 days before the refit has a median over farms of 1.01 to 1.04 in the four autumn
refits (per farm 0.99 to 1.33). It reaches a median of 1.7 in winter (per farm up to 2.2) only
because the recent peak is low then. A scale error would have to be 10% to 51% to explain the
autumn errors, which is each month's error over its mean forecast output (11.1%, 10.2%, 21.0%, and
51.3% for September and October of the first and second years). Across the 14 months, the error
correlates with the ratio of scale to stored capacity at 0.47 and with the ratio of scale to recent
peak at 0.57, but both ratios follow the season (the recent peak is low in winter), so the
correlations do not separate the capacity scale from the season.

**The physics-based power estimate under-forecast more in the second autumn, and the evidence that
it is the cause is weak.** The physics-based power estimate is the weather-driven power the network
corrects. Its day-ahead error (12 to 36 hours after the origin) is -5.3 and -3.7 points in
September and October of the first year and -7.0 and -11.8 in the second year. The network's own
day-ahead error is -0.8, -1.2, -3.3, and -8.4, so the network corrects part of the physics error.
However, the physics estimate is below the network's median in 13 of the 14 months, for example in
March (-4.5 against +2.9) and April (-7.3 against +0.8), when the network's error is small.
The forecast clear-sky index minus an observed clear-sky index (a proxy whose two indices have
different scales, so only changes are read) fell from +0.006 to -0.021 in September and from +0.111
to -0.025 in October, but the second-year values match May to August of the first year (-0.025 to
-0.045), when the network's errors were only -1.1 to -1.9 points. The correlation of this index gap
with the day-ahead error across the 14 months is 0.25. The weather side moved in the same
direction as the error, and none of these numbers establishes it as the cause.

![Day-ahead error of the median and of the physics-based estimate, autumn](fig2_network_and_physics.svg)

**Low sun does not explain the autumn error.** In September and October of both years, the error is
-1.8 points at 5 to 10 degrees of sun elevation, -4.0 at 10 to 20, -7.8 at 20 to 30, -6.4 at 30 to
40, and -1.5 above 40, so the largest errors sit at mid elevations.

![Error of the median by sun elevation, autumn against other months](fig3_error_by_elevation.svg)

## Checks

- **Triggers.** One trigger of the experiment skill fired: the result contradicts predictions 2, 3,
  4, 5, and 7. The sections above test explanations, and none is established. The Opus review of
  this page re-derived the four autumn errors and D from the stored forecasts with its own code and
  matched them to 0.01 points. The experiment scores only the median, so there is no mean-forecast
  or quantile-score comparison.
- **The control passed.** The error of the median reproduces experiment 782's stored refit-age-0
  cells (experiment 782: monthly refits and a calendar input for the solar network) to 9e-16 points
  in all 12 shared months.
- **Predictions held:** 1 (degradation at most 0.2 and 0.5 points), 6 (the error does not
  concentrate below 10 degrees), and the second half of 4 (the scale varies little across refits).
- **Predictions failed:** 2 (first-year errors of -3.37 and -2.13 against limits of -3.51 and -4.98;
  the plan's -3.8 and -5.2 came from experiment 782's quarterly control, and this experiment's
  monthly second-year values give the first pair, which the verdict uses), 3 (D excludes zero), 4
  (the scale is 1.06 to 1.07 times the stored capacity at the median farm, above the 5% predicted),
  5 (the physics-based estimate is biased by more than the network), and 7 (`supported` was
  predicted).
- **The farm mix differs between the autumns.** Between 4% and 17.5% of autumn daylight half-hours
  have no observation, unevenly by farm, so one farm holds about 7% of the rows in September of
  the first year and October of the second year against about 18% in other months. Weighting the six
  farms equally gives -1.56, -1.89, -6.94, and -9.69 points and D = -6.59, so the verdict does not
  change, and about half of September's first-year error comes from the farm mix.

## Method

**Architecture.** The experiment fits no model.

- The forecasts are the stored 20-seed forecasts of experiment 782's family N0 (production's solar
  neural network, with two hidden layers of 64 units, a Gaussian mixture around a physics-based
  power estimate, and 18 inputs from half-hourly interpolated ensemble weather), served at refit
  age 0, which is the production cadence of one refit per month.
- Each served quantile is the mean over the 20 seeds, sorted within the row, and the median is the
  6th of the 11 quantiles.
- Every input is known at the forecast origin, because experiment 745's inputs (experiment 745:
  fast-path ensemble interpolation for shipping models) use the 00:00 UTC weather run 12 hours
  before the 12:00 UTC origin.

**Training regime.**

- Nothing is trained. The fits are experiment 782's, each trained on the half-hours before its
  refit date with the capacity scale of the 730 days before the refit; the 14 refits run from the
  first day of September of the first year to the first day of October of the second year.
- The work is CPU only, with single-thread linear algebra, and uses no GPU.

**Measurement.**

- Rows are the daylight half-hours (sun elevation of 5 degrees or more) at the six metered solar
  farms that have an observation, at every lead to 14 days. Origins in the last two weeks of June
  of the first year are dropped, as in experiment 782, and so are origins whose 348-hour horizon
  runs past the last observation (680,326 rows).
- The error is 100 times (median minus observed power) over the stored effective capacity.
- Intervals resample 7-day blocks of origins within each origin month, 20,000 times, at 95%, and
  draw as many blocks as the month has non-empty blocks.
- The development block is the months experiment 782 scored (origins from the third month of the
  first year to the last month of the second year, with the last four of those a post hoc look in
  experiment 782, so exploratory here). The confirmatory block is September and October of the
  first year, which no earlier experiment scored, opened after the code review passed.
- The capacity-scale candidate compares the fit's capacity scale with the stored capacity and with
  the 99.9th percentile of observed power in the 60 days before the refit. The physics candidate
  compares the physics estimate times the capacity scale with observed power on day-ahead rows, and
  compares the forecast clear-sky index of experiment 775 (experiment 775: effective capacity of
  solar farms) with an observed index, the daily observed energy over the 0.9 quantile of the daily
  energy of days within 15 days of the same day of the year, across the three years of inputs. The
  sun-elevation candidate bins the error by elevation.
- Reviews: two Opus reviews of the script (the first a FAIL, with two blockers in the verdict
  function and in the null filter of the observed index, both fixed; the second a PASS), an Opus
  review of this page against the printed facts, and a Sonnet prose review. The script's module
  docstring still says each resample draws 4 blocks, where the code draws as many as the month has.

## Files

- `ml-experiments/00788-solar-autumn-bias-decomposition/e00788_decompose.py`: builds the scored
  rows, runs the control, the error table, the contrasts, the three candidates, and the decision;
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
