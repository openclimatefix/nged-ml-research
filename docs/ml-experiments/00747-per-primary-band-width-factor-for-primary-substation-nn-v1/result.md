---
id: "00747"
slug: per-primary-band-width-factor-for-primary-substation-nn-v1
title: >-
  Does one band-width factor per Primary, fitted only on earlier months and the same at every
  lead, bring the quantile bands of Primary substation neural net v1 to their nominal coverage
  without making CRPS worse?
theme: calibration-and-uncertainty
also_relevant_to:
  - production-reference-and-best-guess
status: planned
kind: other
date: 2026-12-04
size: >-
  Medium. (1) It stores one table of calibrated quantiles per arm and the fitted factors, in this
  experiment's private data folder; no forecasting model is fitted. (2) More than one design is
  defensible (the factor can minimise CRPS or match the 90% band's coverage; one factor per
  Primary or one for all), so the plan fixes the arms and the rule before any score is read. (3)
  The scripts import the scoring code of experiments 668, 667, 704, and 521, whose callers are
  known. No serving path, degradation rule, or contract is touched. Reviews (manager's brief): an
  Opus plan review, an Opus code review and a second Opus review of the fixed code before the
  first scored run, an Opus write-up review, and an Opus prose review.
hypothesis: >-
  The quantile bands of Primary substation neural net v1 are too narrow at most Primaries by a
  roughly constant share at every lead, so one factor per Primary on the half-width of every band,
  fitted only on forecasts whose outcome was already observed, brings each band's coverage close
  to nominal without making the CRPS worse.
prediction: >-
  Written before any score is read. Scored rows: origin months 2025-12 to 2026-06 of experiment
  677's monthly refits of the step-5 network (the parent of v1), valid times before 2026-07-01.
  P1. The uncalibrated q05-to-q95 coverage there is 82% to 86% pooled; this is known already,
  because experiment 677 printed 78.9% to 87.4% per origin month for the same months. P2. Arm K
  (the factor that minimises CRPS on earlier months) takes median factors of 1.03 to 1.12 across
  the 16 Primaries, raises pooled q05-to-q95 coverage by 1 to 4 points, and changes CRPS by
  between -0.02 and +0.01 points of capacity. P3. Arm C (the factor that makes the 90% band cover
  90% of earlier months) reaches 87% to 90% pooled coverage, and raises CRPS by +0.01 to +0.06
  points of capacity, because experiment 688 found that the winter misses come mostly from error
  in the median, which widening cannot remove. P4. The one factor per Primary over-covers the 50%
  band (q25 to q75) by more than it under-covers the 98% band (q01 to q99) under arm C. P5.
  Per-Primary factors (arm K) beat one pooled factor (arm P) on CRPS by less than 0.01 points of
  capacity. P6. No arm adds a step at the weather-window edges or at the lead-day boundaries
  larger than 0.1 points of capacity.
decision_rule: >-
  Fixed before any score is read. Rows, truth, and masks are experiment 704's: each seed's native
  09:00 UTC forecast becomes the 12:00 UTC contract forecast, seeds 0, 1, and 2 are averaged level
  by level and sorted within the row (as production serves v1), the truth is cleaned power with
  the `substation_zero` half-hours dropped, D15 and D18 are cut before 2025-03-01, and no valid
  time on or after 2026-07-01 is scored. Every arm scales the half-width about the median, q' =
  q50 + f (q
  - q50), at all 11 levels, with one f per Primary (one for all Primaries in arm P), the same at
  every lead. For origin month m, f is fitted on the rows whose valid time is before 00:00 UTC on
  the first day of m, from all earlier origins (an expanding window from 2025-11). Grid: f from
  0.80 to 2.00 in steps of 0.005. Arm K takes the f with the lowest mean CRPS on the window; arm C
  the smallest f whose q05-to-q95 coverage on the window is at least 90%; arm P the f with the
  lowest CRPS pooled over all Primaries. Headline arm: C, because the question asks for nominal
  coverage. Coverage gate (pooled over the 16 Primaries and the scored months): coverage within 3
  points of nominal for the q25-to-q75 (50%), q10-to-q90 (80%), and q05-to-q95 (90%) bands, and
  within 1.5 points for the q01-to-q99 (98%) band; and q05-to-q95 coverage within 3 points of 90%
  at 12 or more of the 16 Primaries. CRPS gate (non-inferiority): the upper bound of the 98.33%
  interval of the CRPS of the arm minus the uncalibrated forecast is below M = 0.03 points of
  capacity (the margin of experiment 745, about 0.7% of the CRPS). Intervals: a block bootstrap
  over origin days in blocks of 14 consecutive days, 20,000 resamples, at 98.33% (Bonferroni over
  the three planned CRPS contrasts: C1 = C minus uncalibrated, C2 = K minus uncalibrated, C3 = K
  minus P); the month bootstrap of `studies.bootstrap` is reported beside it as a sensitivity.
  Power check: if the half-width of C1's or C2's interval is 0.03 or more, that contrast's CRPS
  gate is reported as underpowered and cannot pass. Step gate: for q05 and q95, the step statistic
  S of experiment 745 at the weather-window edges (excess over control clock times) and at the
  lead boundaries of 24, 72, and 168 hours is at most the uncalibrated value times the arm's
  largest factor plus 0.1 points of capacity. Transfer check (veto): on the served arm's own
  stored forecasts (experiment 704 arm `drop`, origin months 2026-02, 2026-04, and 2026-06), the
  recommended arm, with the factors fitted on the parent's earlier months, must raise q05-to-q95
  coverage and change CRPS by less than +0.03 points of capacity. Verdict, first match:
  `supported` if arm C passes the coverage, CRPS, and step gates and the transfer check; `partly
  supported` if arm C passes the coverage gate but not the CRPS gate while arm K passes the CRPS
  gate and raises pooled q05-to-q95 coverage with a 98.33% interval excluding zero, or if arm C
  passes every gate except the per-Primary count; `not supported` if no arm raises coverage while
  passing the CRPS gate; `inconclusive` if the power check fails for both C1 and C2.
  Recommendation for production, by the same order: arm C's factors if `supported`, arm K's if K
  passes its gates, otherwise none. The factors recommended for the bundle are fitted once on all
  the parent's rows with valid times before 2026-07-01. Porting threshold: zero, because the
  factor adds one number per Primary to the bundle and one multiply to serving.
benchmark: >-
  The uncalibrated seed-mean forecasts of experiment 677's step 5 at monthly refits (arm
  `k1_5w_sp1`, seeds 0, 1, and 2) and of experiment 704's arm `drop` (the same network run without
  the two previous-day CAMS irradiance columns, which is the network v1 serves); climatology and
  the manual heuristic as scored by experiment 704.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  Coverage of the 50%, 80%, 90%, and 98% central bands; CRPS (twice the mean pinball loss over the
  11 levels, in points of capacity) and normalised MAE of the median; pinball loss and coverage at
  q01, q05, q95, and q99; band width; the median minus the mean forecast; the step statistic S of
  experiment 745 at the weather-window edges and the lead boundaries; all by Primary, metering
  group, lead day, and origin month.
---

**Status: planned.** We ask whether the bands of the demand forecast that production serves for
the 16 primary substations ("Primaries") can be made honest by widening them. The forecast is
Primary substation neural net v1. Its 90% band, the range between its 5th and 95th percentiles,
should contain the observed demand nine times in ten, and in a year of stored forecasts from the
same network it contained the demand about eight times in ten. We will widen each Primary's bands
by one factor, the same at every lead time, fitted only on forecasts whose outcome was already
observed, and check whether the bands then contain the demand as often as they should without the
forecast's overall error getting worse.

## Arms

- **U (uncalibrated):** the seed-mean forecast as production serves it.
- **K:** one factor per Primary that minimises CRPS on earlier months.
- **C (headline):** one factor per Primary, the smallest that makes the 90% band cover 90% of
  earlier months.
- **P:** one factor for all 16 Primaries that minimises CRPS on earlier months.
- **References:** climatology and the manual heuristic, as experiment 704 scores them.

## Standing practices

- **Followed:** cleaned data with the `substation_zero` half-hours dropped (count reported per
  month); the D15 and D18 cut before 2025-03-01; reuse of stored forecasts (no fitting of any
  forecasting model); monthly refits (the stored forecasts are monthly refits); tails, cold winter
  nights, and the four load-shift scenarios of experiment 704 reported beside CRPS; example plots
  of a day-ahead and a 14-day forecast, with calibrated against uncalibrated bands; every input
  carries only what was known at the origin, because the factor for month m reads only valid times
  before month m starts.
- **Not applicable:** saving fitted models and loss curves, because no model is fitted; the
  synthetic world gallery, because nothing is simulated; the four-fold screen, because the whole
  scored year costs a few CPU-minutes.
- **Not reported:** the avoidable-curtailment cost of `studies.node_curtailment`, because it needs
  forecasts of the generators under a node and this experiment changes only the Primaries' bands.
  Experiment 704's per-Primary curtailment cost for the six signed-MW Primaries is reported.

## Compute

- CPU only, cores 24 to 29, one memory-capped scope of at most 32 GB with swap off. The expected
  peak is about 6 GB: 4 million rows of 11 quantiles in float64 for two sources, plus the 241
  factors of the grid evaluated one Primary at a time.
