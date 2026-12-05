---
id: "00767"
slug: previous-day-blend-retest-on-extended-folds
title: >-
  Does averaging each grid supply point forecast with the previous day's forecast lower the CRPS at
  lead days 7 to 13 on 19 months that the first test did not use?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
status: planned
kind: other
size: >-
  Simple. (1) It stores under 0.3 GB (per-row quantiles of two forecasts, and score tables). (2) One
  design is fixed: experiment 762's test 4, unchanged. (3) It adds one CPU script folder that reads
  stored forecasts and imports the numpy helpers of experiments 761 and 762. (4) It touches no
  serving path and no degradation rule. (5) It changes no contract. Reviews, set by the manager's
  brief: an Opus review of the plan, an Opus review of the code, a smoke run, an Opus review of the
  results, a review of the write-up against the printed report, and an Opus prose review. Sonnet
  writes the code and the write-up.
hypothesis: >-
  Averaging each forecast of the 10-seed arm R network at the grid supply points (series 28, Bicker
  Fen 132kV, and series 27, Walpole 132kV) with the forecast that the same network issued 24 hours
  earlier for the same valid time lowers the 13-level CRPS (points of effective capacity, lower is
  better) at lead days 7 to 13, with a weight fitted on earlier months only.
prediction: >-
  Written before any score is read. At series 28, lead days 7 to 13, the blend minus arm R is -0.04
  (-0.10 to +0.02) on the 19 scored months (rows that have a previous-day partner), with the point
  estimate negative in at least 12 of the
  19 months. Experiment 762 read -0.025 (-0.122 to +0.072) on 7 development months and -0.102 on 4
  sealed months, so the prediction sits between them. The median absolute change of the q50 between
  consecutive issues at series 28, lead days 7 to 13 (pooled median), falls by at least 25%. The
  blend equals arm R at leads below 60 hours by construction. The prediction fails if the point
  estimate is positive.
decision_rule: >-
  One counted contrast (D1): the 13-level CRPS of the blend minus arm R's 10-seed quantile average,
  at series 28, lead days 7 to 13 (168 to 336 hours from the 12:00 UTC stamp), on the rows that have
  a previous-day partner (experiment 762's D1 row set; the rows without one, at 324 to 336 hours and
  at the first origin of the first fold, would add a difference of exactly 0), on the 19 scored
  development months (origin months 2024-12 to 2026-06; the fold of 2024-11 has no earlier month to
  fit on and is a warm-up). The estimate is the sum of the per-row differences over the number of
  rows. The interval is the estimate plus or minus t (95%, 18 degrees of freedom) times the standard
  deviation of a month-block bootstrap (19 blocks by origin month, 20,000 resamples, seed 20261205,
  each resample taking the same ratio) times sqrt(19/18), the correction that experiment 762 applied
  because a bootstrap over few blocks understates the variance. The plain percentile interval is
  reported beside it. One contrast is counted, so no multiplicity correction applies. The page also
  reports the number of the 19 months in which D1 is negative, and the same contrast over the 7
  months that experiment 762 already scored (2025-12 to 2026-06) and over the 12 months that it did
  not (2024-12 to 2025-11). Reading of D1: "gain" if the interval is below 0 and the point estimate
  is at most -0.05; "small gain" if the interval is below 0 and the point estimate is above -0.05;
  "no gain" if the interval contains 0; "harm" if the interval is above 0. The 0.05 threshold is the
  smallest gain that justifies adding one stored-forecast post-processing step to production, as in
  experiment 762: a gain under 0.05 points (about 0.4% of arm R's score) is not one a forecast
  reader sees. An interval bound of exactly 0 counts as containing 0.
  Verdict: `supported` if D1 reads "gain" at series 28; `partly supported` if D1 reads "small gain"
  at series 28; `not supported` if D1 reads "no gain" or "harm"; `invalid` if the perturbation check
  or a row-set gate fails. Series 27, each lead band, the tails, the weights, and the smoothness
  measure are reported and not counted. The sealed block (origins 2026-07 to 2026-11) is neither
  read nor scored here: experiment 760 (extended folds) scores it once, and the scorer of this
  experiment raises on
  any fold from 2026-07 or any valid time on or after 2026-07-01.
benchmark: >-
  Arm R's 10-seed quantile average from experiment 760 (stored under `arm_R/work/gsp/seed_preds13/
  K_LG35_B1/`, folds 2024-11 to 2026-06), the unblended control of this contrast.
row_set_id: >-
  Experiment 760's development rows at series 28 and 27: the half-hours of the 672-half-hour
  windows (origin stamped 12:00 UTC, valid time before 2026-07-01) that hold a cleaned reading in
  experiment 760's `scores/truth.parquet`.
metric: >-
  13-level CRPS in points of effective capacity, by lead band 0 to 1, 1 to 3, 3 to 7, and 7 to 14
  days; the mean absolute error of the median in points of capacity (the normalised mean absolute
  error of the median forecast, since the readings are already shares of capacity); q01, q05, q95,
  and q99 coverage and pinball loss; the median absolute change of the q50 between consecutive
  issues.
date: 2026-12-05
---

**This page is the plan.** No score has been read and no number on this page is a result.

**This experiment asks whether a forecast that is averaged with the one issued a day earlier is more
accurate
from day 7 to day 13.** The averaged forecast should be smoother from one day to the next, because
the two forecasts that go into it come from different runs of the weather model. Experiment 762
([stored-forecast corrections and blends, part
1](../00762-stored-forecast-corrections-and-blends-part-1/result.md))
found a gain on 4 months that it kept back and no gain on the 7 months that it developed on, so it
recommended a re-test. This experiment scores the same recipe, unchanged, on 19 monthly folds of
experiment 760 (the extended folds of the grid supply point network, on branch
`e11-gsp-extended-folds` until it merges) and reads no month that experiment 760 keeps back.

## Standing practices

- **Reused forecasts, one fitted weight:** every forecast is experiment 760's arm R (10 seeds, 20
  monthly
  folds). Nothing is fitted except one blend weight per lead day and month.
- **Interpolation:** arm R reads ECMWF ensemble summaries that are probably held flat over the
  ensemble's 3-hour and 6-hour steps. In experiment 760's summary file of 2026-12-04, shortwave
  radiation is unchanged between consecutive half-hours in 64% of the rows, which suggests, without
  proving, that the radiation is held flat. The standing rule on smooth ensemble inputs forbids new
  networks on such inputs. This experiment fits no network, so it stays within the rule, and its
  result applies to a network that reads step-held inputs. A network on smoothly interpolated
  inputs might already change less from one day to the next, and the blend might then help less.
- **Cleaned data:** the readings are experiment 760's cleaned truth, which drops the flagged
  `substation_zero` half-hours. The scorer prints how many rows of arm R have no cleaned reading,
  per fold and series.
- **Cadence:** monthly refits (experiment 760's cadence).
- **Look-ahead:** the forecast of origin d and its partner of origin d - 1 are both stored forecasts
  issued before the 12:00 UTC stamp of day d. The weight of month m is fitted on rows whose valid
  time is before 05:30 UTC on the first origin day of month m, the latest time a reading could reach
  the forecast at the 12:00 UTC stamp. A perturbation check corrupts every reading and forecast from
  that moment on
  and requires the fitted weights to stay bit-identical.
- **Not computed:** the avoidable-curtailment cost (the series are demand at grid supply points,
  not generators) and the load-shift scenarios (no load-shift events are scored).

## The recipe (experiment 762's test 4, unchanged)

- **Windows:** experiment 760 stores each window with an origin of 09:00 UTC. As in experiment 762,
  the origin is relabelled to 12:00 UTC (3 hours later), rows before that stamp are dropped, and the
  672 half-hours from the stamp are scored. Partners come from the uncut stored window, which runs
  to 00:00 UTC on day d + 15, so lead day 13 has partners up to a lead of 324 hours.
- **Partner:** for each row, the forecast of the previous origin (24 hours earlier) for the same
  valid time. The first origin of a month is partnered with the last window of the month before,
  which comes from a different monthly refit. A row has no partner when the previous origin is
  missing or its window ends before the valid
  time, and keeps its own forecast.
- **Blend:** the quantiles of the row are `(1 - u) q + u q_partner`, per level, with `u`
  interpolated
  linearly in lead hours between the 14 lead-day centres (12, 36, ... hours plus 24 each).
- **Weight rule:** `u` is 0 for lead days 0 to 2, so the blend equals arm R below 60 hours (the
  centre of lead day 2) and the weight rises linearly to lead day 3's value at 84 hours. For each
  lead day 3 to 13, `u` is the value in
  {0, 0.1, ..., 0.5} that minimises the mean 13-level CRPS over the earlier rows of that lead day
  that have a partner and a cleaned reading (an expanding window of all earlier folds). Lead day 13
  repeats lead day 12's value if it has fewer than 100 such rows. Fold 2024-11 has no earlier rows
  and uses `u = 0`.
- **Arm R's forecast:** the 10-seed per-quantile mean, sorted. The partner is the same average of
  the previous origin.

## Method

- **Architecture:** no neural network is fitted. Arm R is [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)'s lag-enabled mixture-density
  neural network as refitted by experiment 760 with seeds 0 to 9 at every fold.
- **Training regime:** none. The weight is the only fitted number, per lead day and month.
- **Measurement:** folds 2024-12 to 2026-06 (19 scored origin months, valid times before
  2026-07-01), series 28 and 27; each row's 13-level CRPS and the other metrics above; a
  month-block bootstrap of the per-month mean differences; the rows of each lead band are those
  with a lead in the band; the 672-half-hour window of experiment 750 is the scored window.
- **Gates:** (1) the perturbation check above, run at the origin months 2025-06 and 2026-06, with
  a power control that corrupts the 10 days before the cutoff and must change a weight; (2) every
  fold holds 10 seeds with identical keys and finite quantiles; (3) the blend equals arm R at
  leads below 60 hours to 1e-6; (4) at least 90% of each series-month's window rows hold a cleaned
  reading. The scorer also prints the rows dropped for lack of a cleaned reading, and the rows
  without a partner, per fold and series. The truth file is filtered to valid times before
  2026-07-01 before it is loaded, the joins check for duplicate keys, and the month list excludes
  the sealed block.
- **Overlap with experiment 762:** the 7 months that experiment 762 scored use a different arm R
  (experiment 760's refit, not experiment 750's) and rows cut at 2026-07-01, so their contrast is
  not a reproduction of experiment 762's.
- **Order:** experiment 760's development verdict is not yet committed. This experiment reads only
  arm R's forecasts and the readings, not experiment 760's scores, and unseals nothing. It merges
  after experiment 760.
- **Figures (plenty):** the per-month D1 difference, the difference by lead day, the fitted weights
  by lead day and month, example forecasts (the 14-day horizon of arm R and of the blend for
  twelve origins, six per series, across winter, spring, summer, and autumn, with the actual
  readings, the median, and the 50% and 90% bands), the day-ahead forecasts of the same origins
  (equal by construction at leads below 60 hours), and the q50 change between consecutive issues.

## Files

- `ml-experiments/00767-previous-day-blend-retest-on-extended-folds/`: scripts, named after this
  experiment's id; written with the code.
-
  `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/arm_R/work/gsp/seed_preds13/K_LG35_B1/`:
  read only (arm R's forecasts, `{month}_s{seed}.parquet`, folds 2024-11 to 2026-06 only).
- `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/scores/truth.parquet`: read only, valid
  times before 2026-07-01 only.
