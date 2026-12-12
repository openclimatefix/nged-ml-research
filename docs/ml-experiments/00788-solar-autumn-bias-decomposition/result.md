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
status: planned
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
---

Planned. The question, the arithmetic of what degradation can explain, the contrasts, and the
verdict mapping are in the front matter above, and were written before the autumn 2025 forecasts
were scored.
