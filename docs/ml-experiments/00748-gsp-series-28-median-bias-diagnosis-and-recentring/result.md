---
id: "00748"
slug: gsp-series-28-median-bias-diagnosis-and-recentring
title: >-
  Where does the high median forecast at Bicker Fen 132kV (series 28) come from, and does shifting
  the forecast by its recent errors remove it without making the forecast worse?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
  - calibration-and-uncertainty
status: planned
kind: other
date: 2026-12-04
size: >-
  Anything else, not simple. (1) It stores per-row losses and shifted forecasts for 4 recentring
  arms built from experiment 740's stored arm R forecasts, and no fitted model; (2) more than one
  design could test the fix (an additive shift, a refit with a different recency weighting, a
  different early-stopping rule), and this experiment tests only the cheapest, a post-hoc shift on
  stored forecasts, because the grid supply point model ships before mid-December; (3) it reads
  only experiment 740's stored files and imports nothing from other experiments' folders; (4) it
  touches no serving path and no degradation rule. One Opus plan review, one Opus code review, one
  review of the write-up against the printed report, one prose review, and an audit if a trigger
  fires.
hypothesis: >-
  Part of the +13 MW mean error of arm R's median forecast at series 28 (Bicker Fen 132kV, D1) is a
  level error that persists for weeks, so shifting all 13 quantiles of each forecast by the median
  of the errors over the trailing K days of readings known at the forecast origin moves the share
  of readings below the median closer to 50%, without raising the continuous ranked probability
  score (CRPS) by more than 1% at either grid supply point.
prediction: >-
  Written before any shifted forecast was scored. The diagnosis on stored forecasts found that 54.7%
  of series 28's readings fall below arm R's median over the year (target 50%), that about 6.4 MW of
  the +13 MW is the median sitting above the mean of a skewed forecast distribution, and that the
  monthly share below the median at lead day 0 ranges from 18% to 75%. The selected recentring arm
  brings the share below the median at series 28 to within 2 percentage points of 50% over the 12
  months, and its CRPS at series 28 is no worse than arm R's by more than 1% (upper 97.5% bound at
  most +0.121 points). The CRPS gain is not predicted: an earlier 14-day additive correction on the
  4 bulk and grid supply points raised the quantile score by 0.36 points with an interval including
  zero (experiment 21), so a loss is a live outcome.
decision_rule: >-
  The threshold for porting is zero CRPS gain, because a shift by recent errors is one cheap step
  after the network and needs only the readings production already stores. Arms: S14, S28, and S56
  shift every quantile by the median of (reading minus median forecast) over the trailing 14, 28,
  or 56 days of readings known at the origin (valid time at or before the native 09:00 UTC origin
  minus 3.5 hours), taking each reading's error from the stored forecast of the latest earlier
  origin at lead day 0; S28h shifts by half of S28's shift. Before 3 days of errors exist the shift
  is zero. Each seed is shifted by its own errors. Selection: the arm with the lowest mean CRPS over
  both series on origins 2025-11 to 2026-06 with valid times before 2026-07-01. Verdict contrasts,
  Bonferroni over 2 (97.5%): V1, selected arm minus arm R, CRPS over 13 levels, series 28, all 12
  months; V2, the same at series 27 (Walpole 132kV, D6). Margin: 1% of arm R's CRPS per series
  (0.121 points at series 28, 0.104 at series 27). Power check: if either interval's half-width
  exceeds its margin, that contrast is inconclusive. Map: supported if V1 and V2 upper bounds are at
  most their margins and the share below the median at series 28 moves to within 2 points of 50%;
  a CRPS interval wholly below zero at series 28 is reported as a gain; refuted if either upper
  bound exceeds its margin with a half-width inside the margin, or if the share below the median
  moves away from 50%; partly supported if the share moves toward 50% but stays more than 2 points
  away while both series are non-inferior; inconclusive otherwise. The months 2026-07 to 2026-10,
  outside the selection, are reported separately as a held-out check and do not set the verdict.
benchmark: >-
  Arm R of experiment 740 (the lag-enabled mixture-density grid supply point network trained on
  series 28's corrected sign, two seeds, monthly refits), its month-by-half-hour climatology, and the
  production manual heuristic, all as stored by experiment 740.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (D1 170.9 MW, D6 384.3 MW), as 2 times the mean pinball loss
  over NGED's 13 delivery quantile levels; the share of readings below the median; the mean error
  and the normalised mean absolute error of the median; q01, q05, q95, and q99 coverage and pinball
  loss; by series, arm, month, lead band, and hour of day.
---

**Status: planned.** This page is the plan. The diagnosis numbers quoted in the prediction come
from experiment 740's stored forecasts and were read before this plan was written; no recentred
forecast had been scored.

## Plan

**We ask why the grid supply point network's median forecast at Bicker Fen 132kV runs high, and
whether a cheap shift fixes it.** The [GSP retrain on series 28's corrected sign (experiment
740)](../00740-gsp-retrain-after-series-28-sign-repair/result.md) found the median of arm R about
+13 MW above the readings over the year 2025-11 to 2026-10. Production will serve arm R's 2026-10
refit, so the question decides whether production needs a correction step.

**Diagnosis, from stored forecasts only (CPU).**

- Split the mean error of the median into the part that comes from the forecast's skew (median
  minus mixture mean) and the part that is a calibration error (the share of readings below the
  median).
- Show the error by month, by lead band, and by hour of day, and series 28's quarterly level history
  by time of day since 2019, to separate a growing midday export from a month-scale level regime.
- Check each suspect the brief names: the offset knots (the newest knot per fold), the flagged
  zeros (when the 855 `substation_zero` half-hours fall), the recency weighting (the 90-day
  half-life against the growth of midday export), and early stopping (the kept epoch per fold
  against that fold's bias).
- Plot the forecast against the readings in the most biased months.

**Fix, pre-registered above.** Four recentring arms on arm R's stored forecasts, selected on months
before 2026-07, scored on all 12 months with the four held-out months shown separately.

**Standing practices.** Cleaned data (experiment 740's truth, which drops the `substation_zero`
half-hours); no refit, so no loss plots and no saved models; stored predictions reused; tails
reported; forecast examples plotted; draft pull request; the shift reads only readings at or before
the origin minus 3.5 hours, with a test. The D15 and D18 cut does not apply. Load-shift reporting does
not apply, because no load-shift event at either grid supply point is logged in the year.
