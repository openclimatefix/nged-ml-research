---
id: "00761"
slug: gsp-msa-seam-stitching-and-recalibration
title: >-
  Can the axial-attention demand network's daily jump at 12:00 UTC be removed after the fact, and
  does a plain recalibration of the unchanged network match the network trained on injected level
  steps?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
  - calibration-and-uncertainty
status: planned
kind: other
size: >-
  Simple to medium. (1) It stores under 0.1 GB (per-row score tables and calibrator parameters;
  forecasts are recomputed, never stored); (2) more than one design defensibly tests the hypothesis
  (how the seam jump is measured, how long the blend window is, which rows fit the recalibration
  map), so the plan fixes one of each and gives the reason; (3) it adds one new CPU script folder and
  reads experiment 756's stored forecasts without importing its torch modules; (4) it touches no
  serving path and no degradation rule; (5) it changes no contract. Reviews, set by the manager's
  brief: an Opus review of the plan and the code together, a smoke run, an Opus results review, a
  review of the write-up against the printed report, an Opus prose review, and an audit if a trigger
  fires.
hypothesis: >-
  Two claims about the stored forecasts of experiment 756's axial-attention network (the MSA) at
  series 28 (Bicker Fen 132kV) and series 27 (Walpole 132kV). (a) The jump of every quantile at each
  12:00 UTC seam between lead days can be removed by subtracting the seam's jump from the next lead
  day with a weight that falls from 1 to 0 over the first 6 hours, without raising the 13-level
  CRPS. (b) A per-series recalibration of M0 (the MSA with no addition), fitted on earlier folds'
  forecasts and readings only, scores as well as M1 (the MSA trained on injected persistent level
  steps), so M1's 0.20-point gain over M0 at series 28 is calibration and not level following.
prediction: >-
  Written before any score is read. At series 28, all leads, valid times before 2026-07-01 (8 folds,
  2025-11 to 2026-06): K1 (M1 minus M0-rc) has a 97.5% interval that contains zero and a point
  above -0.05 (M1's gain is calibration); K2 (M0-st minus M0, M0 with the seam stitched) has an
  upper bound below +0.05 (stitching does not raise CRPS by more than the margin); and the seam
  excess of the median after stitching is below 0.2 points at both series, against 1.75 and 3.78 for
  M0 before it. Either claim can fail. The likeliest failure is K1: a calibrator fitted on the
  previous folds may track month-to-month level swings too slowly to match M1, so K1 may be
  positive with an interval that contains zero, which counts as calibration only if its point
  is above -0.05.
decision_rule: >-
  Two counted contrasts at series 28, all leads, 8 fold blocks, paired where the arms share fits,
  each with a 97.5% interval (z = 2.2414, a Bonferroni correction over 2). K1 is M1_avg minus
  M0-rc_avg (different fits, so the seed variances of the two sides add). K2 is M0-st_avg minus
  M0_avg (the same fits, so the delete-one-seed jackknife is taken on the difference). The interval
  is the point plus or minus z times the square root of the fold-block bootstrap data variance
  (20,000 resamples, 8 blocks) plus the delete-one-seed jackknife variance, as in experiment 756.
  Reading of K1: "M1's gain is calibration" if the interval contains 0 and the point is above -0.05;
  "M1 keeps a gain" if the upper bound is below 0; otherwise "not decided". Reading of K2:
  non-inferior if the upper bound is below +0.05. Claim (a) holds if K2 is non-inferior and the
  stitched seam excess of M0-st and M1-st is below 0.2 points at both series. Claim (b) holds if K1
  reads "M1's gain is calibration". Verdict, first row that matches: (1) `invalid`, a reproduction
  gate or a unit test of the guards failed (below); (2) `supported`, claims (a) and (b) both hold; (3) `partly
  supported`, exactly one holds; (4) `not supported`, neither holds and K1 reads "M1 keeps a gain"
  or K2 is not non-inferior with its lower bound above 0; (5) `inconclusive`, every other case. The
  pre-registered rule for experiment E15 (experiment 756's follow-up on the extended folds): its M1
  arms run only if K1's point is below -0.05. The margin 0.05 is the manager's plan's choice; it is
  about a third of the 97.5% half-width of experiment 756's D1 (0.13), so a non-inferior K2 means
  stitching cannot cost more than a small share of what M1 gained. The stitching and the
  recalibration cost nothing to port (they act on stored forecasts), so any gain whose interval
  excludes zero would be worth porting, and the thresholds above are for deciding the E15 gate and
  the claims, not for porting.
benchmark: >-
  Experiment 756's stored 5-seed averages of M0 and M1 (not refitted), on the rows of its loss
  tables (valid times before 2026-07-01). Arm R is not rescored here.
row_set_id: >-
  backtest_year_2025_11_to_2026_10_daily_12utc, restricted to valid times before 2026-07-01 and to
  the keys of experiment 756's `M0_avg` rows in `scores/losses`.
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the mean
  pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median, the
  mean error of the median in points, 90% band coverage, q01, q05, q95, and q99 coverage and
  pinball loss, the seam excess of the median (experiment 756's definition), and the difference of
  training and validation loss at the stored epoch of each arm, stage, and fold.
---

**Planned, no number read yet.** This page is the plan. The write-up replaces it.

## Question

**Experiment 756 left two loose ends.** Every arm of the axial-attention demand network (the MSA,
[experiment 713](../00713-msa-axial-attention-demand-network-part-1/result.md)) jumps in its median
forecast at 12:00 UTC each day, by 1.7454 to 1.8212 points of capacity at series 28 and 3.7804 to
3.8412 at series 27 (arm R of [experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)
has none). M1, the MSA trained on injected level steps, beat M0, the plain MSA, by 0.2043 points at
series 28 ([experiment 756](../00756-gsp-msa-level-following-arms-part-1/result.md)), with wider
bands and a smaller mean error, which looks like a calibration gain. We ask whether both can be
handled by free post hoc corrections of the stored forecasts: no model is refitted.

## Arms

**All arms are transforms of experiment 756's stored 5-seed forecasts; the seed average is the
per-quantile mean over seeds, then sorted.** The forecasts hold 13 quantiles per half-hour for 14
days from a 09:00 UTC origin, so lead day 1 starts at 12:00 UTC (the seam is the boundary between
two separate samples of the MSA, one per target day).

- **M0 and M1:** unchanged.
- **M0-st and M1-st:** at each of the 13 seams the jump of each quantile (the value at the first
  half-hour of day k+1 minus the value extrapolated linearly from the last two half-hours of day k)
  is subtracted from day k+1's first W = 12 half-hours, times the weight 0.5 (1 + cos(pi j / W)) for
  half-hour j = 0 to W - 1. Quantiles are re-sorted. W is fixed now, not tuned, and the shorter lead
  day is treated as the better estimate.
- **M0-rc and M1-rc:** a per-series map fitted on the stored seed average and the cleaned readings
  of every earlier fold, using only rows whose valid time is before the fold's first origin: an
  additive shift of all 13 quantiles equal to the median over those rows of (reading minus median
  forecast), then a spread factor s that scales each quantile's distance from the shifted median
  so that the share of those rows inside the 90% band (q05 to q95) is 0.90 (bisection on s). The
  first fold (2025-11) has no earlier fold and keeps the unchanged forecast.

## Departures from the plan, disclosed before any score is read

- **The calibrator pools all earlier folds and all leads.** The plan says "trailing median over the
  preceding folds"; this page reads that as an expanding window over every earlier fold, and one
  shift and one spread factor per series and fold across all leads.
- **Rows whose valid time reaches into the scored fold are excluded from the calibrator.** A 14-day
  forecast from the last origin of a fold has valid times in the next month; the calibrator for
  fold k uses only rows with valid time before the first origin of fold k.
- **The jackknife transforms each delete-one-seed average and refits the calibrator on it.** That
  gives the seed variance of the calibrated arms.
- **K1's seed variance sums the two arms' jackknife variances.** The brief says "paired by seed" for
  every contrast, but M1 and M0-rc come from different fits, so only K2 is paired. Summing matches
  experiment 756's D1 and is conservative.
- **The stitching blend ends at a weight of 0.017, not 0.** The weight 0.5 (1 + cos(pi j / 12)) for
  j = 0 to 11 reaches 0 at j = 12, so a step of 1.7% of the seam's jump remains at the last blended
  half-hour.
- **The seam target is read on the absolute value.** The stitched seam excess counts as below 0.2
  when its absolute value at both series is below 0.2, so an over-correction also fails.
- **Experiment 756's training loss of M1 is measured on batches with injected steps,** so the
  training-minus-validation gap of M1 is not like for like with M0's.
- **The stored files stamp 09:00 UTC origins; experiment 756's tables stamp 12:00 UTC.** The scorer
  adds 3 hours to the origin, as experiment 756 does, so that the keys join. The plan's "12:00 UTC
  origins" is that stamp, the first valid time of lead day 1.
- **No avoidable-curtailment cost and no load-shift slices are scored.** Experiment 756 stored
  neither the GSP's generators nor event labels for the GSPs, so the standing curtailment bullet
  cannot be met here; tails are scored at q01, q05, q95, and q99.

## Row set, checks, and gates

- **Rows:** the keys of experiment 756's `M0_avg` rows in `scores/losses` with a valid time before
  2026-07-01, 8 folds, series 28 and 27, with readings from experiment 756's `scores/truth.parquet`
  (cleaned, `substation_zero` half-hours already dropped). No month after 2026-06 is read.
- **Reproduction gate:** the unchanged M0 and M1 5-seed average CRPS, per series, must match the
  means in experiment 756's `scores/losses` to 1e-4 points, and M0's seam excess must match
  experiment 756's `scores/seam` (1.7454 at series 28). A mismatch gives `invalid`.
- **Leakage tests:** a unit test that the calibrator of fold k does not change when the readings of
  fold k, or of any valid time at or after fold k's first origin, are replaced by noise; a test that
  the stitching of one seam changes no half-hour before the seam; and a test with a synthetic
  forecast with a known jump that stitching removes to 0 and leaves a continuous forecast unchanged.
- **Memory and compute:** CPU only, 1 BLAS thread, about 22 MB per fold-series-arm, expected peak
  under 2 GB, wall time under 10 minutes. No GPU. Disk: under 0.1 GB (per-row score tables as
  float32, calibrator parameters).
- **Standing practices:** no refit, so monthly refit, short-history cut, model saving, and
  training-loss plots do not apply (the stored loss histories are read for the overfitting
  reading). No weather input is used. Plots: day-ahead and 14-day forecasts before and after
  stitching, with 12:00 UTC marked, at both series in winter and summer, and at least 8 example
  plots in all.

## Reported, not counted

- The seam excess before and after stitching (target below 0.2 points), at both series.
- K1 and K2 at series 27; M1-rc minus M0-rc; K1 and K2 without the first fold.
- Coverage of the 90% band, mean error of the median, and tail coverage per arm.
- Experiment 756's training-minus-validation loss gap at the best epoch, per arm and stage.

## Files

To be written with the results.
