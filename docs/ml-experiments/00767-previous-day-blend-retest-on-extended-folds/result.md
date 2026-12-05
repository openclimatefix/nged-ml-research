---
id: "00767"
slug: previous-day-blend-retest-on-extended-folds
title: >-
  Does averaging each grid supply point forecast with the previous day's forecast lower the CRPS at
  lead days 7 to 13 on 19 monthly forecast sets of a later refit?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
status: finished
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
verdict: invalid
best_arm: >-
  The blend of arm R with the previous day's forecast (u fitted per lead day, 0 below lead day 3):
  at series 28, lead days 7 to 13, CRPS -0.063 points (-0.097 to -0.030) against arm R, a post hoc
  reading because the pre-registered row gate failed.
headline: >-
  The pre-registered verdict is invalid, because 2 of 40 series-months fail the gate that at least
  90% of window rows hold a cleaned reading (series 28 in 2025-08 and 2025-09, where the readings
  have a gap). In a post hoc reading at the grid supply point series 28 (Bicker Fen 132kV),
  averaging each forecast of arm R with the forecast issued 24 hours earlier lowers the 13-level
  CRPS at lead days 7 to 13 by 0.063 points of effective capacity (95% interval -0.097 to -0.030;
  negative in 16 of 19 months; arm R scores 13.030). At series 27 (Walpole 132kV) the change is
  -0.029 (-0.047 to -0.010).
lessons: >-
  The gain is small but consistent: 0.5% of arm R's CRPS at series 28. On the 12 months that
  experiment 762 did not score it is -0.072 (-0.108 to -0.035); on the 7 months it did score it is
  -0.049 (-0.131 to +0.033), and an interval this wide over 7 months is consistent with experiment
  762's failure to see the gain. The blend lowers the
  median absolute change of the q50 between consecutive issues by 39% at series 28 and 31% at series
  27 at lead days 7 to 13. The fitted weight reaches the grid limit of 0.5 at lead days 8 to 13 in
  many months, so the grid may be too short. The median's mean absolute error falls in step with the
  CRPS (0.5% at series 28).
take_home_message: >-
  Averaging each grid supply point forecast with the forecast issued 24 hours earlier lowered the
  continuous ranked probability score (CRPS) at lead days 7 to 13 by 0.063 points of capacity at
  series 28 (about 0.5%) and by 0.029 at series 27. The averaged forecast also changed less from one
  daily run to the next. The score fell in 16 of 19 months at each series. Experiment 762, the first
  test of this blend, used 7 months and may have had too few to show the gain. The pre-registered
  verdict is invalid, because a gap in series 28's readings failed a data-coverage gate, so the gain
  is a post hoc reading. Whether the blend goes into production waits on a run that passes its
  gates.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Test a previous-day blend of stored forecasts on at least 19 monthly folds, not 7, because its
    post hoc gain at lead days 7 to 13 is 0.063 points at series 28 and 0.029 at series 27, and the
    7-month interval is wider than the gain (D1).
  - >-
    Widen the weight grid beyond 0.5 for lead days 8 to 13 before deciding the blend's size,
    because the fitted weight sits at the 0.5 limit in many months (weights figure).
  - >-
    Gate a scorer on the share of window rows with a cleaned reading per series, at a level set
    after looking at the data coverage, because only 35% and 65% of series 28's window rows hold a
    cleaned reading in 2025-08 and 2025-09 (Checks).
---

**Under the plan's own rule this experiment is `invalid`, but a post hoc reading finds a small
gain.** We averaged each forecast of electricity demand at two grid supply points (substations where
the transmission network meets a distribution network) with the forecast issued 24 hours earlier for
the same time. At lead days 7 to 13, the averaging lowered the continuous ranked probability score
(CRPS) by 0.063 points of effective capacity at Bicker Fen (series 28) and by 0.029 at Walpole
(series 27), about 0.5% and 0.2% of the score. The score fell in 16 of 19 monthly forecast sets at
each series. The verdict is `invalid` because the plan required at least 90% of each series-month's
scored half-hours to hold a cleaned reading, and a gap in Bicker Fen's readings broke that rule in
2025-08 and 2025-09.

## What was asked, and what was found

**We asked whether a forecast of electricity demand at two grid supply points is more accurate at
lead days 7 to 13 if it is averaged with the forecast issued 24 hours earlier.** A grid supply point
is a substation where the national transmission network meets a distribution network; series 28 is
Bicker Fen 132kV and series 27 is Walpole 132kV. Experiment 762 tested this blend on 7 months of
forecasts and found no gain. On 4 months it had kept back, it found a gain. We scored the same
blend, with the same weight rule, on 19 monthly forecast sets (origin months 2024-12 to 2026-06)
from the neural network that experiment 760 refitted each month (its arm R, averaged over 10 random
starting points). The blend takes each forecast quantile as `(1 - u)` times today's value plus `u`
times the value of the forecast issued 24 hours earlier, with `u` fitted on earlier months only. We
opened no forecast from the origin months 2026-07 to 2026-11, which experiment 760 keeps back for
one final scoring.

**The 13-level continuous ranked probability score (CRPS) is lower with the blend at lead days 7 to
13 at both series, and the gain is small.** CRPS here is twice the mean pinball loss over NGED's 13
delivery quantiles, in points of effective capacity (a score of 13 means an error of about 13% of
capacity; lower is better). At series 28 the blend scores 12.967 against 13.030 for arm R, a change
of -0.063 (95% interval -0.097 to -0.030). Under the plan's rule, this -0.063 change reads as
"gain": the interval is below 0 and the point estimate is at most -0.05. The gain is not firmly
above the 0.05 threshold. The 95% interval runs from a gain of 0.030 to a gain of 0.097 points, and
80% of the bootstrap resamples lie below -0.05. At
series 27 the change is -0.029 (-0.047 to -0.010), "small
gain" and not counted.

**The pre-registered verdict is `invalid`, and the gain is a post hoc reading.** The plan said that
a run fails unless at least 90% of each series-month's window rows hold a cleaned reading. A window
is the 672 half-hours (14 days) scored from one 12:00 UTC issue time. Series 28 holds 35% of its
window rows in origin month 2025-08 and 65% in 2025-09, because the cleaned readings have a gap from
2025-08-18 to 2025-09-18 (849 of 1,488 half-hours present in valid month 2025-08, and 603 of 1,440
in 2025-09; the gate counts by origin month because each window runs 14 days). The gate fails in
those 2 of 40 series-months (20 origin months, two series, the warm-up month included), and the plan
maps a failed gate to `invalid`.

**The gap in the readings has nothing to do with the blend, and leaving out the two gap months
barely moves the result.** The gap is in the readings of experiment 760's truth table, and the
blend's recipe is the same in every month. Leaving out the two months, a post hoc choice, gives
-0.061 (-0.097 to -0.026) at series 28 over 17 months. Series 27 has no gap, so leaving out the same
two months there tests nothing.

## Results

![The change in CRPS at lead days 7 to 13 for each origin month](crps_change_by_month.svg)

**Figure 1: the blend lowers the score in most months at both series.** The change is negative in 16
of 19 months at series 28 and in 16 of 19 at series 27. The largest gain is in 2026-01 at series
28 (about -0.20) and the largest loss is in 2025-12 at series 28 (about +0.07).

![The change in CRPS by lead day](crps_change_by_lead_day.svg)

**Figure 2: the gain shows from about lead day 8, and a single lead day has a wide interval.** The
blend equals arm R before 60 hours (halfway through lead day 2) by construction, and changes the
score by less than its
interval at lead days 3 to 7. At series 28 the blend is worse at lead day 7 itself (+0.024) and
better at lead days 8 to 13 (-0.081, -0.120, -0.015, -0.064, -0.126, and -0.060).

| Series | Lead band | Arm R CRPS | Blend CRPS | Blend minus arm R (95% interval) |
|---|---|---|---|---|
| 28 | 0 to 1 days | 8.757 | 8.757 | 0.000 |
| 28 | 1 to 3 days | 9.585 | 9.585 | +0.000 (-0.003 to +0.003) |
| 28 | 3 to 7 days | 11.284 | 11.295 | +0.011 (-0.021 to +0.042) |
| 28 | 7 to 14 days | 13.018 | 12.959 | -0.059 (-0.090 to -0.028) |
| 28 | D1: days 7 to 13, partner rows (counted) | 13.030 | 12.967 | -0.063 (-0.097 to -0.030) |
| 28 | all leads | 11.718 | 11.692 | -0.026 (-0.045 to -0.007) |
| 27 | 3 to 7 days | 11.777 | 11.774 | -0.003 (-0.023 to +0.017) |
| 27 | 7 to 14 days | 12.210 | 12.183 | -0.027 (-0.044 to -0.010) |
| 27 | D1: days 7 to 13, partner rows | 12.266 | 12.237 | -0.029 (-0.047 to -0.010) |
| 27 | all leads | 11.769 | 11.755 | -0.014 (-0.026 to -0.003) |

**Table 1: CRPS by lead band, in points of effective capacity.** Intervals resample whole origin
months (19 blocks), with the correction in the Method section. "D1" is the counted contrast: lead
days 7 to 13 on rows that have a previous-day partner.

| Months | Series 28: D1 (95% interval) | Months negative | Series 27: D1 (95% interval) | Months negative |
|---|---|---|---|---|
| All 19 | -0.063 (-0.097 to -0.030) | 16 of 19 | -0.029 (-0.047 to -0.010) | 16 of 19 |
| The 7 that experiment 762 scored (2025-12 to 2026-06) | -0.049 (-0.131 to +0.033) | 5 of 7 | -0.030 (-0.068 to +0.008) | 6 of 7 |
| The 12 it did not score (2024-12 to 2025-11; 2025-11 was its warm-up month) | -0.072 (-0.108 to -0.035) | 11 of 12 | -0.028 (-0.052 to -0.004) | 10 of 12 |
| 17, without 2025-08 and 2025-09 (post hoc) | -0.061 (-0.097 to -0.026) | 15 of 17 | -0.025 (-0.040 to -0.009) | 15 of 17 |

**Table 2: the same contrast over subsets of months.** The 7-month rows use a different arm R
(experiment 760's refit) and rows cut at 2026-07-01, so they do not reproduce experiment 762's
numbers (-0.025 on its 7 development months).

![Fitted weight on the previous day's forecast](blend_weights.svg)

**Figure 3: the fitted weight is small before lead day 7 and often reaches the grid limit of 0.5
later.** Of the weights fitted (one per origin month, series, and lead day from 3 to 13), 29% sit at
0.5; at series 28 that is 79% of
months at lead day 8, 100% at day 9, 84% at day 11, and 74% at day 12. The weight is fitted on
earlier months only, so the warm-up month 2024-11 has `u = 0`.

![Median change between consecutive issues](issue_to_issue_change.svg)

**Figure 4: the blend lowers the median absolute change of the q50 between consecutive issues.** At
lead days 7 to 13 the change falls from 4.69 to 2.86 points at series 28 (39%) and from 2.91 to
2.00 at series 27 (31%). At lead days 3 to 6 it falls from 5.25 to 4.57 (13%) at series 28 and from
3.75 to 3.34 (11%) at series 27.

![Example 14-day forecasts at series 28](example_forecasts_series_28.svg)

![Example 14-day forecasts at series 27](example_forecasts_series_27.svg)

![Example day-ahead forecasts](example_forecasts_day_ahead.svg)

**Figures 5 to 7: example forecasts show that the two forecasts differ little, and only late in the
horizon.** Each panel is one origin, on the 15th of a month at 12:00 UTC, in winter, spring,
summer, and autumn. The origins are chosen by date before any plot was drawn, not by score. The
day-ahead panels coincide, because the blend starts at 60 hours. About 12% of readings fall outside
the 5% to 95% band at lead days 7 to 13 (10% nominal), and the blend leaves that share almost
unchanged.

## Tails and the median

| Series, rows | Measure | Arm R | Blend |
|---|---|---|---|
| 28, lead days 7 to 13 | Mean absolute error of the median (points of capacity) | 29.22 | 29.07 |
| 28, lead days 7 to 13 | Share of readings below q05 (nominal 0.05) | 0.074 | 0.073 |
| 28, lead days 7 to 13 | Share of readings above q95 (nominal 0.05) | 0.049 | 0.048 |
| 28, lead days 7 to 13 | Share below q01 / above q99 (nominal 0.01) | 0.019 / 0.006 | 0.018 / 0.006 |
| 28, lead days 7 to 13 | Pinball loss at q05 / q95 | 3.988 / 2.735 | 3.959 / 2.731 |
| 27, lead days 7 to 13 | Mean absolute error of the median (points of capacity) | 27.05 | 27.00 |
| 27, lead days 7 to 13 | Share of readings below q05 / above q95 | 0.073 / 0.069 | 0.072 / 0.068 |

**Table 3: the blend leaves the tails and the median almost unchanged.** Arm R's lower tail is
under-covered (7.4% of readings fall below q05 where 5% is nominal), and the blend moves that share
by under 0.2 percentage points. The 7-to-13-day median error falls by 0.5% at series 28 and 0.2% at
series 27. No curtailment measure applies, because the series are demand, not generation.

## Checks

- **Median minus mean:** arm R's 10-seed median forecast sits above its mean forecast by 3.70
  points of capacity at series 28 and 3.18 at series 27, averaged over the scored rows. The blend
  mixes quantiles, so no blended mean exists. The median's mean absolute error falls in step with
  the CRPS (Table 3), so no trigger-3 disagreement arises.
- **Triggers fired:** trigger 6 fires. The interval over 19 months (width 0.067) is under half the
  width of experiment 762's interval over 7 months (0.194), as expected from the block count, and
  the 7-month subset of this experiment has width 0.164, close to experiment 762's. The row-count
  gate also failed (above). The narrow power control of the perturbation check, a deliberate
  corruption of the one day before the cutoff, did not change any fitted weight at 2026-06, so the
  check cannot detect a leak of a single day on a weight grid with steps of 0.1. The broad control,
  which corrupts 10 days, did change a weight. An Opus results review
  re-derived the headline contrast from the stored forecasts; its findings are triaged in the
  pull request.
- **Rows dropped for lack of a cleaned reading:** series 28 loses 1,694 row-windows in 2025-01,
  138 in 2025-03, 1,150 in 2025-04, 13,624 in 2025-08, 7,040 in 2025-09, and 14 in 2026-03; series
  27 loses 12 in 2025-06, 2 in 2025-07, and 14 in 2026-03. Each count is an origin and valid-time
  pair, so one missing half-hour appears in up to 14 windows.
- **Fold 2026-06 is truncated:** the cut at 2026-07-01 leaves 6,184 D1 rows in that fold, with lead
  day 13 at 424 rows against 1,080 at lead day 7. Leaving the fold out gives -0.066 at series 28.
- **Cleaning:** 15 isolated readings of 0.0002 to 0.008 of capacity survive inside series 28's
  outage (2025-08-18 to 2025-09-18). The 15 readings affect 93 D1 rows and move the series 28
  contrast by under 0.0001. The 15 readings suggest that the `substation_zero` rule misses near-zero
  readings, which experiment
  760's truth build could check.
- **Unproven:** the post hoc reading rests on a gate that failed. Nothing here shows that the gain
  holds on the origin months 2026-07 to 2026-11, which experiment 760 scores once.

## Method

- **Architecture:** no neural network is fitted. Arm R is [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)'s lag-enabled mixture-density
  neural network, as refitted by experiment 760 with seeds 0 to 9 at every monthly fold. Its
  forecast is the sorted per-quantile mean over the 10 seeds, at the 13 quantiles 0.01, 0.02, 0.05,
  0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99.
- **Blend:** each quantile is `(1 - u)` times today's value plus `u` times the value of the forecast
  issued 24 hours earlier for the same valid time. The weight `u` is 0 for lead days 0 to 2 and is
  searched in {0, 0.1, ..., 0.5} for lead days 3 to 13, then interpolated linearly in lead hours
  between lead-day centres, so the blend equals arm R below 60 hours.
- **Windows:** experiment 760 stores each window with an origin of 09:00 UTC. The origin is
  relabelled to 12:00 UTC, rows before that stamp are dropped, and the 672 half-hours from the
  stamp are scored. Partners come from the uncut stored window, which runs to 00:00 UTC on the 15th
  day after the origin day, so lead day 13 has partners up to a lead of 324 hours. The first origin
  of a month is
  partnered with the last window of the month before, which comes from a different refit.
- **Training regime:** the weight of an origin month is the value of `u` that minimises the mean
  CRPS over all earlier rows of that lead day that have a partner and a cleaned reading, with a
  valid time before 05:30 UTC on the month's first origin day. No other quantity is fitted. Lead
  day 13 repeats lead day 12 if fewer than 100 rows exist. No GPU is used. The run takes about
  3 minutes on 4 CPU cores at 1 thread each.
- **Measurement:** origin months 2024-12 to 2026-06 are scored and 2024-11 is the warm-up, because
  it has no earlier month to fit on. The rows are those with a cleaned reading in experiment 760's
  truth table (the `substation_zero` rule's flagged half-hours dropped), valid times before
  2026-07-01. CRPS and pinball losses are in points of effective capacity. The counted contrast is
  D1: the 13-level CRPS of the blend minus that of arm R, series 28, lead days 7 to 13, rows with
  a partner. The estimate is the sum of differences over the number of rows. The interval is the
  estimate plus or minus t (95%, 18 degrees of freedom) times the standard deviation of a
  month-block bootstrap (20,000 resamples of 19 origin months, seed 20261205) times sqrt(19/18).
  The percentile interval of the same bootstrap is in `stats.json` (series 28, D1: -0.095 to
  -0.033). A gain needs an interval below 0 and a point at most -0.05, the smallest gain that
  justifies one more post-processing step in production.
- **Gates:** the perturbation check passed. It corrupts every reading and forecast from the cutoff
  on, at the origin months 2025-06 and 2026-06, and every fitted weight stayed bit-identical. Its
  10-day power control changed a weight, and its 1-day power control changed none at 2026-06. The
  blend equals arm R below 60 hours, to bit
  identity (passed). All 10 seeds share their keys, and every quantile is finite (passed). Every
  closed window holds 672 rows (passed). At least 90% of a series-month's window rows hold a
  cleaned reading: **failed** at series 28 in 2025-08 (35%) and 2025-09 (65%).
- **Cleaning:** readings are experiment 760's cleaned truth. The cut of the noisy start of two
  short-history Primary substations does not apply, because the series are grid supply points. The
  truth file is filtered to valid times before
  2026-07-01 before it is loaded.
- **Interpolation:** arm R reads ensemble summaries from the European Centre for Medium-Range
  Weather Forecasts (ECMWF) that are probably held flat over the
  ensemble's 3-hour and 6-hour steps. This experiment fits no neural network, so the standing rule
  on smooth ensemble inputs (no new experiment may feed step-held ensemble inputs to a neural
  network) does not bar it, and the result applies to a neural network on step-held inputs. A neural
  network on smoothly interpolated inputs might already change less from one day to the next.
- **Look-ahead:** the forecast and its partner are both stored forecasts issued before the 12:00
  UTC stamp of the origin day. The fitted weights read no row with a valid time after the cutoff.
- **Reviews:** an Opus review of the plan (the plan review found the 60-hour error in the
  blend-equals-arm-R claim, the partner-row definition,
  the bootstrap's understated variance, and the need for a power control; all applied), an Opus
  review of the code (the code review found the partner-row mask, the mean-versus-median change, and
  the missing
  verdict wiring; all applied), and an Opus review of the results.

## Files

- `ml-experiments/00767-previous-day-blend-retest-on-extended-folds/e00767_run.py`: reads arm R's
  10 seeds for each month, runs the walk-forward fit and blend (the functions of experiment 762's
  `e00762_core.py`), runs the gates and the perturbation check, and writes the tables below.
- `e00767_stats.py`: reads `month_band_sums.parquet` and `rows.parquet`, and writes `stats.json`
  (contrasts, intervals, subsets, the median change, and the verdict).
- `e00767_figures.py`: draws the SVG figures of this page.
- `e00767_checks.py`: computes the median-minus-mean check.
- Experiment 760's stored forecasts, read only: the folder
  `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/arm_R/work/gsp/seed_preds13/K_LG35_B1/`
  holds `{month}_s{seed}.parquet` (`time_series_id`, `power_fcst_init_time`, `valid_time`, 13
  quantile columns, and `mean`). Only origin months 2024-11 to 2026-06 were opened.
- `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/scores/truth.parquet`: read only,
  cleaned readings (`time_series_id`, `valid_time`, `observed` as a share of capacity), filtered to
  valid times before 2026-07-01.
- `data/ml-experiments/00767-previous-day-blend-retest-on-extended-folds/`: written here.
  `rows.parquet` (one row per scored half-hour and series, with the readings, arm R's 13
  quantiles `R_q01`..`R_q99`, the blend's `B_q01`..`B_q99`, and the change of the median from the
  previous issue), `month_band_sums.parquet` (per month, series, and band sums of every score),
  `weights.parquet` (fitted `u` per month, series, and lead day), `gates.json`, `stats.json`,
  `median_minus_mean.json`, and `logs/`.
- [Experiment 762](../00762-stored-forecast-corrections-and-blends-part-1/result.md): the recipe
  (`ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/e00762_core.py`) and the
  numpy scoring helpers of experiment 761 are imported, not copied.
