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
  Sanity reproduction, not a prediction: the uncalibrated q05-to-q95 coverage there is 82% to 86%
  pooled, because experiment 677 printed 78.9% to 87.4% per origin month for the same months.
  P1. Arm K (the factor that minimises CRPS on earlier months) takes median factors of 1.03 to
  1.12 across the 16 Primaries, raises pooled q05-to-q95 coverage by 1 to 4 points, and changes
  CRPS by between -0.02 and +0.01 points of capacity. P2. Arm C (the factor that makes the 90% band
  cover 90% of earlier months) reaches 87% to 90% pooled coverage, and raises CRPS by +0.01 to
  +0.06 points of capacity, because experiment 688 found that the winter misses come mostly from
  error in the median, which widening cannot remove. P3. Under arm C the 50% band (q25 to q75)
  over-covers by more than the 98% band (q01 to q99) under-covers. P4. Per-Primary factors (arm K)
  beat one pooled factor (arm P) on CRPS by less than 0.01 points of capacity. P5. Coverage under
  arm C still varies by more than 5 points between origin months, because the shortfall is
  seasonal. P6. No arm adds a step at the weather-window edges or at the lead-day boundaries larger
  than 0.1 points of capacity.
decision_rule: >-
  Fixed before any score is read. ROWS. Experiment 704's rows, truth, and masks: each seed's native
  09:00 UTC forecast becomes the 12:00 UTC contract forecast, seeds 0, 1, and 2 are averaged level
  by level and sorted within the row (as production serves v1), the truth is cleaned power with the
  `substation_zero` half-hours dropped, D15 and D18 are cut before 2025-03-01, and no valid time on
  or after 2026-07-01 is fitted or scored (the 2026-10 file of arm `drop` is not read). The
  cleaning flags are applied identically to every arm and to U, so any look-ahead in them cannot
  favour an arm. ARMS. Every arm scales the half-width about the median, q' = q50 + f (q - q50), at
  all 11 levels, with one f per Primary (one for all Primaries in arm P), the same at every lead.
  Walk-forward arms K, C, and P: for origin month m, f is fitted on the rows whose valid time is
  before 00:00 UTC on the first day of m (known at the first origin of m, 12 hours later, under
  the 6-hour telemetry delay that experiment 668 assumes), from all earlier origins (an expanding
  window from 2025-11). Each fitting row is weighted so that every lead day carries equal weight
  per Primary, which removes the short-lead excess of the window's last origins. Grid: f from 0.80
  to 2.00 in steps of 0.005. Arm K takes the f with the lowest weighted mean CRPS; arm C the
  smallest f whose weighted q05-to-q95 coverage is at least 90%, capped at 2.00 (each capped
  Primary-month is counted and flagged); arm P the f with the lowest CRPS pooled over all
  Primaries. A Primary with fewer than 2,000 fitting rows takes arm P's f. Fixed arm CF: arm C's
  rule fitted once on the valid times before 2026-03-01 and applied unchanged to origin months
  2026-03 to 2026-06, as a bundle factor that is never refitted would be. Headline arm: C, because
  the question asks for nominal coverage. GATES. Coverage gate (pooled over the 16 Primaries and
  the scored months): coverage within 3 points of nominal for the q25-to-q75 (50%), q10-to-q90
  (80%), and q05-to-q95 (90%) bands, and within 1.5 points for the q01-to-q99 (98%) band; and
  q05-to-q95 coverage within 3 points of 90% at 12 or more of the 16 Primaries (each Primary's
  coverage is reported with its interval). CRPS gate (non-inferiority): the upper end of the
  two-sided 98.33% interval of the CRPS of the arm minus U is below M = 0.03 points of capacity
  (the margin of experiments 704 and 745, about 0.8% of the CRPS). Coverage-raise test: the lower
  end of the two-sided 98.33% interval of the arm's q05-to-q95 coverage minus U's is above zero.
  Intervals: a bootstrap of non-overlapping 14-day blocks of origin days, anchored at the first
  scored origin day, with the last partial block kept, 20,000 resamples. The level is set by a
  Bonferroni correction over the three gating CRPS contrasts, C1 = C minus U, C2 = K minus U, and
  C4 = CF minus U on 2026-03 to 2026-06; C3 = K minus P is descriptive and outside the correction.
  The month bootstrap of `studies.bootstrap` is reported beside each gating interval as a
  sensitivity. Power check: a gating contrast whose interval half-width is 0.03 or more is
  underpowered and its CRPS gate cannot pass. Step gate: for q05 and q95, the step statistic S of
  experiment 745, at the weather-window edges (excess over control clock times) and at the lead
  boundaries of 24, 72, and 168 hours, is at most f S(q) + |1 - f| S(q50) + 0.1 points of
  capacity, with f the arm's largest factor. Because f is constant in lead, the gate is close to a
  tautology and is kept as a check of the code. Fixed-factor gate: CF passes the CRPS gate (C4) and
  brings 2026-03 to 2026-06 pooled q05-to-q95 coverage within 3 points of 90%. Transfer gate, on
  the served arm's stored forecasts (experiment 704 arm `drop`, origin months 2026-02, 2026-04, and
  2026-06, with the walk-forward factors from the parent): pooled q05-to-q95 coverage within 3
  points of 90% (for arm K: above U's), and a CRPS change below +0.03 points of capacity as a point
  estimate (its interval is reported, and is wide on three months). Descriptive: factors fitted by
  the same rule on the served arm's own earlier months (2025-11 for 2026-02, and so on) against the
  parent's, per Primary, expected within 0.05 at 12 or more Primaries; coverage by lead band, every
  band expected within 4 points of 90% under arm C. VERDICT, first match: (1) `inconclusive` if C1
  and C2 are both underpowered; (2) `supported` if arm C passes the coverage, CRPS, step,
  fixed-factor, and transfer gates; (3) `partly supported` if arm C passes every gate except one
  of the per-Primary count, the fixed-factor gate, or the transfer gate (the page names it); (4)
  `small gain` if arm C fails the CRPS gate or the coverage gate, while arm K passes the CRPS gate,
  the coverage-raise test, the step gate, and the transfer gate; (5) `not supported` otherwise.
  RECOMMENDATION for production: arm C's rule if (2) or (3) holds, with the per-Primary factors
  refitted on all the parent's rows with valid times before 2026-07-01; arm K's rule, fitted the
  same way, if (4) holds; otherwise none. If CF fails while C passes, the recommendation is to
  refit the factor at every refit of the network, not to ship one factor for the year. Porting
  threshold: zero, because the factor adds one number per Primary to the bundle and one multiply to
  serving.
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
- **CF:** arm C's rule fitted once on the months before 2026-03 and never refitted, as a bundle
  factor would be.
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

## Known limits, stated before the run

- **The factors are fitted on the parent network, not on v1 itself.** v1's own stored forecasts
  cover only three scored months, so they serve as the transfer gate, and the factors that v1's
  own earlier months give are reported beside the parent's.
- **The stored forecasts come from monthly refits, each scored in the month after its training
  cut-off.** A bundle that production serves for longer than a month without a refit ages, its
  errors grow, and a factor fitted on fresh refits may then be too small. Arm CF measures part of
  this, because its factor is not refitted, but its network still is.
- **The scored months stop at 2026-06,** so the July and August 2026 load transfers at Primaries
  13 and 16, which experiment 683 found a fitted scale cannot follow, are outside the test.
