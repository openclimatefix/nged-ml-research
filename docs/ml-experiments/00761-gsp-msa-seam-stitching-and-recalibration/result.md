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
status: finished
kind: other
size: >-
  Simple to medium. (1) It stores under 0.1 GB (per-row score tables and calibrator parameters;
  forecasts are recomputed, never stored); (2) more than one design defensibly tests the hypothesis
  (how the seam jump is measured, how long the blend window is, which rows fit the recalibration
  map), so the plan fixes one of each and gives the reason; (3) it adds one new CPU script folder
  and reads experiment 756's stored forecasts without importing its torch modules; (4) it touches no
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
  "M1 keeps a gain" if the upper bound is below 0; otherwise "not decided". Reading of K2: non-
  inferior if the upper bound is below +0.05. Claim (a) holds if K2 is non-inferior and the stitched
  seam excess of M0-st and M1-st is below 0.2 points at both series. Claim (b) holds if K1 reads
  "M1's gain is calibration". Verdict, first row that matches: (1) `invalid`, a reproduction gate or
  a unit test of the guards failed (below); (2) `supported`, claims (a) and (b) both hold; (3)
  `partly supported`, exactly one holds; (4) `not supported`, neither holds and K1 reads "M1 keeps a
  gain" or K2 is not non-inferior with its lower bound above 0; (5) `inconclusive`, every other
  case. The pre-registered rule for experiment E15 (experiment 756's follow-up on the extended
  folds): its M1 arms run only if K1's point is below -0.05. The margin 0.05 is the manager's plan's
  choice; it is about a third of the 97.5% half-width of experiment 756's D1 (0.13), so a non-
  inferior K2 means stitching cannot raise CRPS by more than a small share of M1's gain. The
  stitching and the recalibration cost nothing to port (they act on stored forecasts), so any gain
  whose interval excludes zero would be worth porting, and the thresholds above are for deciding the
  E15 gate and the claims, not for porting.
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
date: 2026-12-05
verdict: inconclusive
best_arm: >-
  No arm is best on the counted contrasts. Seam stitching (M0-st) scored 12.8319 against 12.8216 for
  the unchanged M0 at series 28 (K2 +0.0103, 97.5% interval -0.0268 to +0.0474, inside the +0.05
  margin) and cut the jump at the 12:00 UTC seams from 1.7454 to 0.2429 points. Recalibrating M0 on
  earlier folds (M0-rc) scored 13.2006, worse than M0 (K1, M1 minus M0-rc, -0.5833, interval -1.4154
  to +0.2488).
headline: >-
  At series 28 (Bicker Fen 132kV), all leads, valid times before 2026-07-01, K1 (M1 minus M0-rc) is
  -0.5833 (97.5% interval -1.4154 to +0.2488, "not decided") and K2 (M0-st minus M0) is +0.0103
  (-0.0268 to +0.0474, non-inferior). The stitched seam excess is 0.2429 (M0-st) and 0.2936 (M1-st)
  at series 28, above the 0.2 target, and 0.1362 and 0.1420 at series 27, below it. The verdict is
  row 5, inconclusive. M0-rc is worse than M0 because the level error of M0 changes sign from month
  to month, so a shift fitted on earlier months points the wrong way in January and February and
  overshoots in December.
lessons: >-
  A per-series shift of all quantiles fitted on earlier months raised the CRPS of M0 by 0.56 points
  at series 28 (row-weighted, folds 2025-12 to 2026-06, audit-corrected), because M0's mean error of
  the median runs +17.4, +7.7, -13.8, -7.2, +12.0, +18.0, +12.5, and +6.3 points over the 8 folds.
  M1 scored 0.2043 points better than M0 and 0.1943 better after both were recalibrated, so M1 stays
  ahead by about the same margin, although the second interval contains zero. Removing each fold's
  own mean error from M0 (a hindsight bound) gains 0.180 points, less than the 0.224 that M1 gains
  over M0 on the same folds.
take_home_message: >-
  The daily jump in the axial-attention network's forecast at 12:00 UTC can be smoothed away after
  the fact within the 0.05-point margin we set, cutting the jump from 1.7 to 0.24 points of capacity
  at Bicker Fen, just above our 0.2-point target, and from 3.8 to 0.14 at Walpole. A simple
  recalibration fitted on earlier months does not reproduce the gain of the network trained on
  injected level steps. The level error swings between months, so that gain is not shown to be
  calibration. The next experiment on that network should keep its injected-step arm.
advice:
  - >-
    Do not fit a per-series shift of the quantiles on earlier months for the axial-attention network
    at series 28: the shift raised CRPS by 0.56 points because the monthly mean error changes sign
    (Checks, post hoc diagnosis).
  - >-
    Stitch the lead-day seams of the axial-attention network after the fact before showing
    forecasts to expert readers, with the 6-hour cosine blend: the jump falls from 1.7454 to 0.2429
    points at series 28 and from 3.7958 to 0.1362 at series 27 at a CRPS change of +0.0103 and
    +0.0015 (K2).
  - >-
    Keep M1 (training on injected persistent steps) in the extended-fold test of the mechanism, and
    judge it against M0 and a placebo, not against a recalibrated M0: M1 minus M0 is -0.2043 and M1
    minus M0 after recalibrating both is -0.1943 (Verdict, K1 by fold).
  - >-
    Plan a recalibration of a level-swinging series with a calibrator that is updated within the
    month, or fitted on the trailing weeks only, because a calibrator refitted once a month from
    all earlier months lags the level swing (Checks, post hoc diagnosis).
production_status: not-for-production
adopted_in: none
---

**We asked whether two loose ends of the axial-attention demand network (MSA, short for
multi-series axial attention) can be repaired after the fact, without refitting it.** The MSA is the
network of [experiment 713](../00713-msa-axial-attention-demand-network-part-1/result.md), which
forecasts one target day at a time. [Experiment
756](../00756-gsp-msa-level-following-arms-part-1/result.md) used it to forecast the two grid supply
points (GSPs) of this project, series 28 (Bicker Fen 132kV) and series 27 (Walpole 132kV), in
several variants (each variant is an "arm"). Forecast errors are in points of capacity, where one
point is 1% of the series' effective capacity (170.9 MW at series 28, 384.3 MW at series 27). The
first loose end is that the median forecast of every arm jumps at 12:00 UTC (Coordinated Universal
Time) each day, where one target day ends and the next begins. We measure the jump as the seam
excess: the change of the median across 12:00 UTC, minus the average change of the half-hours just
before and after it. Our target is a seam excess below 0.2 points. The second loose end is that M1,
the MSA trained on persistent jumps in the demand level that we injected into its inputs, scored
0.2043 points better than M0, the plain MSA, at series 28, with wider 90% forecast bands (q05 to
q95, where qNN is the NN% quantile) and a smaller mean error, which looks like a gain from
calibration.

**We changed the stored forecasts of experiment 756, each averaged over 5 training runs with
different random seeds, in two ways and scored them against the same readings.** The stitched arms
(M0-st and M1-st) subtract the jump at each 12:00 UTC seam from the next 6 hours with a cosine
weight. The recalibrated arms (M0-rc and M1-rc) shift all quantiles and widen or narrow the bands,
with the correction fitted on the forecasts and readings of earlier monthly folds (each fold is one
monthly refit of experiment 756) only.

**The result is inconclusive.** Stitching cut the seam excess from 1.7454 to 0.2429 points at series
28 and from 3.7958 to 0.1362 at series 27. It changed the continuous ranked probability score (CRPS,
the error of the forecast's whole range of quantiles) by +0.0103 at series 28 (97.5% interval
-0.0268 to +0.0474, below the +0.05 margin we set). The target is missed at series 28 (0.2429 and
0.2936 for M0-st and M1-st). Recalibration made M0 worse by 0.3790 points at series 28 (13.2006
against 12.8216). The contrast K1 (M1 minus M0-rc) is therefore -0.5833, with an interval from
-1.4154 to +0.2488. Our rule reads that as "not decided": the interval contains zero, and the point
is below -0.05, the limit above which we would call M1's gain calibration.

## Take-home message

**The 12:00 UTC jump can be removed after the fact with a CRPS change inside our margin, but a
recalibration fitted on earlier months cannot stand in for M1.** M1 minus M0 is -0.2043 (97.5%
interval -0.4079 to -0.0007; negative means M1 is better) and is -0.1943 (-0.5256 to +0.1370) after
both arms are recalibrated. The gain is therefore not explained by the calibration we could build.
The next experiment on the MSA should keep M1 and apply the stitching to every arm before forecasts
are plotted. It should not credit M1's gain to calibration or to level following until a calibrator
that updates faster is tested.

**The calibrator failed because the level error of M0 changes sign from month to month.** The mean
error of the median forecast of M0 at series 28 by fold is +17.4, +7.7, -13.8, -7.2, +12.0, +18.0,
+12.5, and +6.3 points (2025-11 to 2026-06). The shift fitted on earlier folds is negative in every
fold from December on (-16.8, -14.3, -5.2, -1.7, -1.3, -4.7, and -4.9 points), so it points the
wrong way in January and February and overshoots in December. K1 for the January fold alone is
-3.10.

**The pre-registered rule says to run the M1 arms of experiment E15 (experiment 756's follow-up on
the extended folds), but only because the recalibration of M0 failed.** K1's point (-0.5833) is
below -0.05. That point comes from the failure of the recalibration of M0, not from a gain of M1.
K1 without January is about -0.20, the size of M1 minus M0.

## Verdict

**The verdict is row 5, `inconclusive`, and the prediction partly fails.** The prediction held that
K1 contains zero with a point above -0.05 (false), that K2's upper bound is below +0.05 (true), and
that the stitched seam excess is below 0.2 at both series (false at series 28, 0.2429 and 0.2936).

- **K1 at series 28 reads "not decided".** The point is -0.5833 (97.5% interval -1.4154 to +0.2488),
  data standard error 0.3581, seed standard error 0.0979, on 157,906 rows in 8 fold blocks. Without
  the first fold (2025-11, which has no calibrator) it is -0.6583 (-1.5748 to +0.2581). At series 27
  it is +0.0065 (-0.5217 to +0.5347).
- **K2 at series 28 is non-inferior, marginally.** The point is +0.0103 (-0.0268 to +0.0474).
  Without the first fold the upper bound is +0.0530, above the margin, and May alone gives +0.1106.
  At series 27 K2 is +0.0015 (-0.0390 to +0.0421).
- **The reported contrasts at series 28:** M1-rc minus M0-rc is -0.1943 (-0.5256 to +0.1370), M1-st
  minus M1 is +0.0092 (-0.0249 to +0.0432), and M1 minus M0 reproduces experiment 756's D1 at
  -0.2043 (-0.4079 to -0.0007).
- **The claims.** Claim (a), stitching costs nothing and removes the seam, fails on the seam target
  at series 28 only. Claim (b), M1's gain is calibration, fails. Neither claim holds, and row 4
  (`not supported`) does not match, because K1's upper bound is above 0 and K2's lower bound is
  below 0.

### Absolute scores

**The table gives selection-row means (valid times before 2026-07-01, all leads) per arm.** CRPS and
the mean absolute error (MAE) of the median are in points of capacity; the mean error of the median
is positive where the median is too high; `In 90%` is the share of readings between q05 and q95.

| Arm | CRPS 28 | MAE 28 | Mean error 28 | In 90% 28 | CRPS 27 | MAE 27 | Mean error 27 | In 90% 27 |
|---|---|---|---|---|---|---|---|---|
| M0 | 12.8216 | 28.7878 | +6.6912 | 0.8649 | 11.6395 | 25.6646 | -6.3454 | 0.8750 |
| M0-st | 12.8319 | 28.7838 | +6.6850 | 0.8641 | 11.6411 | 25.6586 | -6.2048 | 0.8746 |
| M0-rc | 13.2006 | 29.5635 | +0.4780 | 0.8797 | 11.6447 | 25.6436 | +0.7763 | 0.9255 |
| M1 | 12.6173 | 28.2847 | +5.9447 | 0.8891 | 11.6512 | 25.7569 | -6.0200 | 0.8973 |
| M1-st | 12.6265 | 28.2838 | +5.8962 | 0.8886 | 11.6553 | 25.7627 | -5.8899 | 0.8971 |
| M1-rc | 13.0063 | 29.0553 | -0.2308 | 0.8865 | 11.6568 | 25.7242 | +0.3952 | 0.9286 |

**Tails.** Shares of readings below q01 and above q99, and pinball losses, are in `logs/report.txt`.
At series 28 the share below q01 is 0.0175 (M0), 0.0085 (M0-rc), and 0.0136 (M1); the share above
q99 is 0.0061, 0.0082, and 0.0034.

## Figures

![The contrasts](headline.svg)

*Figure 1. Each contrast with its 97.5% interval at both GSPs. The recalibration contrasts (left)
are wide; the seam-stitching contrasts (right) are narrow and sit within the +0.05 margin.*

![The jump at the seams](seam.svg)

*Figure 2. The seam excess of the median of every arm. Stitching cuts the seam excess at both
series. A recalibration leaves the seam excess unchanged, because shifting and scaling about the
median do not move the median's seam.*

![Forecast, series 28, winter, 14 days](forecast_series_28_winter_14_days.svg)

*Figure 3. A 14-day forecast at series 28 from 2026-01-14 (origin 09:00 UTC): M0 and M0-st, M0-rc
with its 50% and 90% bands, and M1 and M1-st, against the readings (black).*

![Forecast, series 28, summer, 14 days](forecast_series_28_summer_14_days.svg)

*Figure 4. The same at series 28 from 2026-06-10.*

![Forecast, series 28, winter, first days](forecast_series_28_winter_first_days.svg)

*Figure 5. The first three lead days of the winter forecast at series 28, where the first seam
shows.*

![Forecast, series 28, summer, first days](forecast_series_28_summer_first_days.svg)

*Figure 6. The first three lead days of the summer forecast at series 28.*

![Forecast, series 27, winter, 14 days](forecast_series_27_winter_14_days.svg)

*Figure 7. A 14-day forecast at series 27 from 2026-01-14.*

![Forecast, series 27, summer, 14 days](forecast_series_27_summer_14_days.svg)

*Figure 8. A 14-day forecast at series 27 from 2026-06-10.*

![Forecast, series 27, winter, first days](forecast_series_27_winter_first_days.svg)

*Figure 9. The first three lead days at series 27, winter.*

![Forecast, series 27, summer, first days](forecast_series_27_summer_first_days.svg)

*Figure 10. The first three lead days at series 27, summer. The seam at 12:00 UTC on 2026-06-11
shows a visible step in M0 and M1 that M0-st and M1-st remove.*

![Mean error by fold](monthly_error.svg)

*Figure 11. The mean error of the median by fold. The error at series 28 changes sign from month to
month, and the recalibrated arms follow it with a lag.*

![The calibrators](calibrators.svg)

*Figure 12. The shift and the spread factor fitted before each fold.*

## Checks

- **Median forecast minus mean forecast** (5-seed averages, selection rows, in points of capacity):
  M0 +1.4479 at series 28 and +1.7985 at series 27; M1 +1.3650 and +1.6265. The stitched and
  recalibrated arms transform the quantiles only, so they have no mean forecast.
- **Error of the median beside each contrast.** K2's CRPS point is +0.0103 and the MAE of the median
  changes by -0.0040 (M0-st 28.7838 against 28.7878), so the CRPS change and the MAE change point in
  different directions at magnitudes far inside the interval. K1's CRPS point is -0.5833 and the MAE
  of the median differs by -1.2788 (M1 28.2847 against M0-rc 29.5635), the same direction.
- **Post hoc diagnosis, folds 2025-12 to 2026-06, row-weighted, series 28 (audit-corrected).** CRPS
  of M0 is 12.6594 unchanged, 13.2224 with the shift only, 12.6146 with the spread factor only,
  13.0939 with both, and 12.4792 with each fold's own mean error removed (a hindsight bound, never a
  forecast). M1 is 12.4355, 12.9412, 12.4318, 12.8815, and 12.2882. At series 27 M0's CRPS is
  11.0351 unchanged, 10.9138 with the shift only, and 11.1011 with the spread factor only. Every
  number in this bullet is post hoc.
- **Which triggers fired.** Trigger 2 (the result contradicts the prediction) fired, and the post
  hoc diagnosis above is the tested explanation. Trigger 3 fired: K2's CRPS point is +0.0103 and the
  MAE of the median moves -0.0040 (M1-st minus M1 at series 28: +0.0092 and -0.0009; K2 at series
  27: +0.0015 and -0.0060). Both effects sit far inside the intervals, so we treat the split as
  noise, not a defect. Trigger 6 fired: K1's half-width of 0.83 is about 4 times that of M1 minus M0
  (0.20). Trigger 7 fired: E15's rule depends on K1's sign. A fresh Opus agent re-derived K1, K2,
  the seam excess, and the intervals by its own code and matched them to 4 decimals, found no bug
  and no leakage, and reported the flaws listed in "Audit triage". The audit report is
  `data/ml-experiments/briefs/audit_761_seam_recalibration.md`.

## Audit triage

- **Accepted:** the post hoc table pooled folds with an unweighted mean and left fold 2025-11 out of
  one variant only, and the "own mean error removed" bound subtracted the mean over all scored rows
  but was scored on the selection rows; both errors are fixed, and the numbers above are the
  corrected ones.
- **Accepted:** K1 tests a calibrator refitted once a month from all earlier months, not calibration
  in general, and K2's non-inferiority is marginal without the first fold; both limits are stated
  above.
- **Accepted:** the calibrator cut-off is the 12:00 UTC stamp, so 6 half-hours of the last fold's
  first day were not excluded from the earlier fold's data; the effect is negligible and unchanged.

## Method

- **Architecture of the stored forecasts.** Nothing is fitted here. The forecasts are those of
  [experiment 756](../00756-gsp-msa-level-following-arms-part-1/result.md), whose network is the
  axial-attention demand network of [experiment
  713](../00713-msa-axial-attention-demand-network-part-1/result.md). It forecasts one target day of
  48 half-hours from a matrix of the 14 previous days, with attention along the days and along the
  half-hours, for both GSPs in one network (series 28 and series 27 as two embedding rows). Its
  output is a 3-component mixture of distributions, read out at NGED's 13 delivery quantile levels
  as shares of effective capacity, so each 14-day forecast is 14 separate target days, which is
  where the seam comes from. M0 is the network with weather, date-time, and embedding encoders
  frozen from experiment 750's arm R pre-training of the same fold and seed. M1 adds no
  parameters and differs only in training (below).
- **No input looks ahead of the origin.** The network reads power with a delay of 24 hours before
  the 09:00 UTC native origin, and the history weather is what a live service holds at the origin
  (ECMWF ensemble runs at ages 2 to 6 days, CAMS analyses only up to day D - 3, ERA5 analyses only
  from age 7). Experiment 756 tests this; the post hoc corrections here use only forecasts and
  readings of earlier folds, which the unit tests check.
- **Seam stitching.** At each of the 13 seams the jump of each quantile (the first half-hour of lead
  day k + 1 minus the value extrapolated linearly from the last two half-hours of day k) is
  subtracted from the first 12 half-hours of day k + 1, times 0.5 (1 + cos(pi j / 12)) for half-hour
  j = 0 to 11. The quantiles are re-sorted. The weight at the last blended half-hour is 0.017.
- **Recalibration.** Per series and fold, the shift is the median over earlier folds' rows of
  (reading minus median forecast); the spread factor, found by bisection, scales each quantile's
  distance from the shifted median so that 90% of those rows lie between q05 and q95. Only rows
  whose valid time precedes the fold's first origin are used. The first fold has no calibrator.
- **Training regime of the stored forecasts (experiment 756).** Stage 1 trains M0 on daily origins
  from 2019-10 to the fold's cut-off with ERA5 and CAMS weather; stage 2 trains on the 730 days
  before the cut-off with the ECMWF ensemble 00:00 UTC run; stage 3 uses a 90-day recency half-life
  and lag-only temporary shifts. M1 fits stages 2 and 3 from M0's stage 1 of the same fold and seed,
  with each training sample receiving, with probability 0.3, a persistent step of random sign and
  depth 3% to 30% of effective capacity that starts at a random history token and also shifts every
  target token. The loss is the negative log likelihood of the mixture, the optimiser is AdamW with
  batch 256 and a patience of 8, and there are 8 monthly folds (2025-11 to 2026-06) refitted on the
  first of the month with 5 seeds each. Series 28 carries the corrected sign, and the
  `substation_zero` half-hours are dropped.
- **This experiment fits nothing.** It uses no weather input, no seed other than experiment 756's
  seeds 0 to 4, and no GPU. The scorer ran in about 15 seconds on 2 CPU cores.
- **Measurement.** The rows are those of experiment 756's `M0_avg` selection rows (valid times
  before 2026-07-01, 8 folds 2025-11 to 2026-06, 157,906 rows per series), with experiment 756's
  cleaned readings. CRPS is twice the mean pinball loss over the 13 delivery levels. The interval is
  the point plus or minus 2.2414 (97.5%, a Bonferroni correction over 2) times the square root of
  the fold-block bootstrap variance (20,000 resamples, 8 blocks) plus the delete-one-seed jackknife
  variance; the jackknife transforms each delete-one-seed average and refits the calibrator. K2 is
  paired, so its jackknife is taken on the difference; K1 sums the variances of two different fits.
- **Departures from the plan, disclosed before any score was read.** The calibrator pools all
  earlier folds and all leads, where the plan says "trailing median over the preceding folds". It
  excludes rows whose valid time reaches the fold's first origin. The jackknife transforms each
  delete-one-seed average and refits the calibrator on it. K1's seed variance sums the two arms'
  jackknife variances, because M1 and M0-rc come from different fits, although the brief says
  "paired by seed". The stitching blend ends at a weight of 0.017, not 0. The seam target is read on
  the absolute value of the excess. The stored files stamp 09:00 UTC origins and experiment 756's
  tables stamp 12:00 UTC, so the scorer adds 3 hours as experiment 756 does. No avoidable-
  curtailment cost and no load-shift slices are scored, because experiment 756 stored no generators
  or event labels for the GSPs.
- **Corrections to the pre-registered text.** The decision rule calls 0.05 about a third of the
  97.5% half-width of experiment 756's D1; D1's half-width is 0.2036, so 0.05 is about a quarter of
  it. The prediction's "3.78 for M0" at series 27 is M1's value; M0's is 3.7958 (corrected in the
  plan before any score was read). The margin itself is unchanged.
- **The seam excess is read on whole forecast windows.** Experiment 756's seam table and ours use
  every half-hour of each window, so the last origins of 2026-06 include valid times in July 2026.
  The seam excess therefore reads 14 days of each window, while the CRPS contrasts use only valid
  times before 2026-07-01.
- **Reproduction gate.** The unchanged M0 and M1 match experiment 756's stored CRPS to within
  4.0e-7 points and its seam excess to 2.2e-16, with identical row counts.
- **Reviews.** An Opus review of the plan and the code found one wrong index in the loss-gap table
  (fixed), asked for the plot script and for four disclosures (done), and found no leakage. The
  smoke run found two bugs (the origin stamp and an integer overflow in the seam minutes), fixed
  before any quoted number. The Opus audit is above.
- **Not scored:** avoidable-curtailment cost and load-shift slices, which experiment 756 stored no
  data for. Months after 2026-06 are not read.

## Files

- `ml-experiments/00761-gsp-msa-seam-stitching-and-recalibration/e00761_core.py`: stitching,
  calibrator, CRPS, and the seam excess, on arrays only.
- `.../e00761_run.py`: reads experiment 756's seed files and builds and scores the six arms and
  every delete-one-seed variant; runs the reproduction gate.
- `.../e00761_report.py`: K1, K2, the reported contrasts, the verdict, the per-arm table, and
  experiment 756's training-minus-validation loss gap at the best pass (M0 stage 1 -0.2155, stage 2
  -0.1472, stage 3 -0.1615; M1 stage 2 -0.1012, stage 3 -0.1152; M1's training loss is measured on
  step-injected batches, so its gap is not like for like).
- `.../e00761_posthoc.py`, `.../e00761_checks.py`: the post hoc diagnosis and the median minus mean
  check. `.../e00761_figures.py`: the figures. `.../test_e00761_guards.py`: 9 unit tests of the
  stitching, the calibrator, and the leakage guard.
- `data/ml-experiments/00761-gsp-msa-seam-stitching-and-recalibration/scores/` (read and written):
  `rows/<month>.parquet` (per-row scores, 6 arms), `jack/`, `calibrators.parquet`, `seam.parquet`,
  `gates.json`, `verdict.json`, `posthoc.parquet`; `logs/` holds the printed reports (49 MB in all).
- Read from experiment 756 (`data/ml-experiments/00756-gsp-msa-level-following-arms-part-1/`):
  `seed_preds13/{M0,M1}`, `scores/losses`, `scores/seam`, `scores/truth.parquet`, `loss_history/`.
