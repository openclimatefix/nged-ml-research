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
status: finished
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
  A shift that is non-inferior on CRPS at both grid supply points and moves the share of readings
  below the median toward 50% is recommended for porting, because it is one cheap step after the
  network that needs only the readings production already stores; a CRPS gain is reported but not
  required. Arms: S14, S28, and S56 shift every quantile by the median of (reading minus median
  forecast) over the readings whose valid time lies in the trailing 14, 28, or 56 days up to 05:30
  UTC on the origin day (the native 09:00 UTC origin minus the network's 3.5-hour lag cap, which is
  the relabelled 12:00 origin minus 6.5 hours); S28h shifts by half of S28's shift. Each reading's
  error comes from the scored window at relabelled lead day 0 (valid time under 24 hours after the
  12:00 origin), so it comes from the previous day's origin and every reading has one error. Before
  3 days of errors exist the shift is zero; no stored forecast precedes 2025-11-01, so S56 equals
  S28 until late December. Each seed is shifted by its own errors, and only seeds 0 and 1 are
  scored. Selection: the arm with the lowest mean over both series of CRPS on origins 2025-11 to
  2026-06 with valid times before 2026-07-01. Verdict contrasts, two-sided 97.5% month-block
  intervals (Bonferroni over 2): V1, selected arm minus arm R, CRPS over 13 levels, series 28, all
  12 months; V2, the same at series 27 (Walpole 132kV, D6). Margin: 1% of arm R's CRPS per series
  (about 0.121 points at series 28 and 0.104 at series 27). Share outcome: the change in the share
  of readings below the median at series 28 (both seeds pooled, all leads, 12 months), with the same
  kind of interval; "toward 50%" means the absolute distance from 50% falls. Map: a contrast is
  non-inferior if its upper bound is at most the margin; it is inferior if its lower bound is above
  the margin, or its upper bound is above the margin with a half-width inside the margin; otherwise
  it is unresolved. Refuted if V1 or V2 is inferior, or if the share moves away from 50%. Supported
  if V1 and V2 are non-inferior, the share interval excludes zero in the direction of 50%, and the
  held-out point estimate of V1 on origins 2026-07 to 2026-10 (outside the selection, too few
  months for an interval) is at most the margin. Partly supported if V1 and V2 are non-inferior and
  the share moves toward 50% but one of the other two conditions fails. Inconclusive otherwise. A
  V1 interval wholly below zero is reported as a gain. All four arms' V1 and V2 are reported, so the
  effect of the selection is visible. Exploratory and outside the verdict: an oracle that removes
  each month's own median error at series 28 (the headroom), and S28dn, which shifts the valid hours
  09:00 to 15:30 UTC and the other hours by separate trailing medians.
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
verdict: inconclusive
best_arm: >-
  None for porting. S28h (half of the median error over the trailing 28 days), selected on the
  months before 2026-07, changed CRPS by -0.142 points at series 28 (97.5% interval -0.392 to
  +0.084) and +0.022 at series 27 (-0.198 to +0.280), and moved the share of series 28's readings
  below the median from 54.7% to 53.6%.
headline: >-
  About half of arm R's +13.0 MW mean error of the median at series 28 is the skew of its forecast
  distribution (the median sits 6.4 MW above the mixture mean), and the rest is a level error that
  swings from +48 MW (2025-11) to -27 MW (2026-10) by month. The selected shift, S28h, was
  non-inferior at series 28 (CRPS -0.142 points, 97.5% interval -0.392 to +0.084, margin 0.121) but
  unresolved at series 27 (+0.022, -0.198 to +0.280, margin 0.104), and the share below the median
  moved by only -1.1 points (-4.1 to +1.7). Full-strength shifts made series 27 worse (S14 +0.63,
  S28 +0.25 points). A hindsight oracle that removes each month's own median error gained 0.315
  points at series 28 (-0.564 to -0.092), so the most any level correction could gain is small.
lessons: >-
  The mean error of a median forecast is not a bias measure for a skewed forecast: at series 28 the
  mixture's median sits 6.4 MW above its mean, so half of the +13 MW is expected. The share of
  readings below the median (54.7%) is the measure. The remaining error is a month-scale level
  that persists for weeks (week-to-week correlation of day-0 errors 0.67) but not from one month to
  the next (0.19), so a shift by the last 2 to 8 weeks of errors chases levels that have already
  moved, and at full strength widens the tails. The 90-day half-life fine-tune's offset knots move
  by about 1.4 MW per fold, too little to explain a 40 MW month, and the 855 flagged zeros fall in
  fine-tuning windows only, where the cleaning drops them.
take_home_message: >-
  The grid supply point forecast at Bicker Fen is not as biased as its +13 MW average error
  suggests: half of that number comes from the forecast's lopsided spread, and the rest swings up
  and down by month in a way that recent errors cannot predict. Shifting the forecast by its recent
  errors did not help reliably and made the Walpole forecast worse at full strength, so production
  should serve the retrained network as it is, with no correction step.
advice:
  - >-
    Measure the bias of a median forecast by the share of readings below it, not by its mean error,
    wherever the forecast distribution is skewed: at series 28 the median sits 6.4 MW above the
    mixture mean, half of the +13 MW mean error (Diagnosis).
  - >-
    Do not add a shift by recent errors after the grid supply point network: the selected half-size
    28-day shift was unresolved at series 27, and full-size 14-day and 28-day shifts raised series
    27's CRPS by 0.63 and 0.25 points (Verdict).
  - >-
    Bound the gain of a level correction with a hindsight oracle before building one: removing each
    month's own median error at series 28 gained only 0.315 points of CRPS, 2.6% (Verdict).
  - >-
    Look for the cause of series 28's month-long level swings in NGED's running arrangements or a
    generator's availability, not in the weather: the swings show at lead day 0 (18% to 75% of
    readings below the median by month), and day-0 weekly errors at series 27 and 28 correlate
    -0.37 (Diagnosis).
production_status: not-for-production
adopted_in: none
---

**Take-home.** The grid supply point forecast at Bicker Fen 132kV is less biased than its +13 MW
average error suggests. Half of that number comes from the forecast's lopsided spread, and the rest
is a level that swings up and down by month in a way that recent errors cannot predict. Shifting the
forecast by its recent errors did not help reliably, and at full strength made the Walpole forecast
worse. Production should serve the retrained network ([experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md), arm R) as it is, with no
correction step.

**We asked why the median forecast at Bicker Fen 132kV (series 28) runs about 13 MW above the
readings, and whether a cheap correction removes the excess.** The forecast comes from the neural
network that production will serve at the two grid supply points (GSPs), the substations where the
transmission grid feeds NGED's network. Experiment 740 retrained the network with series 28's
corrected sign and forecast a year (2025-11 to 2026-10) from a 12:00 UTC origin each day, 14 days
ahead. We first took apart the stored forecasts' error by month, lead time, and hour. We then tried
shifting each forecast up or down by the median of its errors over the previous 2, 4, or 8 weeks,
using only readings that would have been known when the forecast was made.

**Half of the 13 MW is not an error.** The network forecasts a lopsided distribution with a long
tail towards export, so its median sits 6.4 MW above its mean. A well-placed median has half the
readings below it, and 54.7% of series 28's readings fell below this one. The rest of the excess is
a level that is too high in some months and too low in others: the share below the median was 72%
to 76% in 2025-11, 2025-12, and 2026-04, but 18% in 2026-01 at lead day 0. The shift by recent
errors moved that share only from 54.7% to 53.6%.

## Verdict

**Inconclusive.** The pre-registered rule needed the selected shift to be non-inferior on the
continuous ranked probability score (CRPS) at both GSPs, and the share below the median to move
towards 50% with an interval excluding zero. CRPS is twice the mean pinball loss over NGED's 13
quantile levels, in points of effective capacity (percent of 170.9 MW at series 28 and 384.3 MW at
series 27); lower is better, so 0.12 points at series 28 is 0.2 MW. The non-inferiority margin was 1%
of arm R's CRPS. The intervals resample whole months and a seed, at 97.5% (Bonferroni over 2).

| Contrast (S28h minus arm R) | Estimate | 97.5% interval | Margin | Status |
|---|---|---|---|---|
| V1: CRPS, series 28 (Bicker Fen, D1) | -0.142 | -0.392 to +0.084 | 0.121 | non-inferior |
| V2: CRPS, series 27 (Walpole, D6) | +0.022 | -0.198 to +0.280 | 0.104 | unresolved |
| Share below the median, series 28 (points) | -1.1 | -4.1 to +1.7 | | includes zero |
| V1 on the held-out months 2026-07 to 2026-10 | +0.057 | (4 months) | 0.121 | below the margin |

**The selection picked the half-size 28-day shift (S28h) on the months before 2026-07.** Mean CRPS
over both series on those months was 12.158 for S28h, 12.230 for arm R, 12.338 for S56, 12.382 for
S28, and 12.696 for S14. V2's interval is wider than its margin, so the design could not show
non-inferiority at Walpole. The full-strength shifts did worse there: S14 +0.630 points (-0.413 to
+2.496) and S28 +0.250 (-0.214 to +0.875).

**Even perfect hindsight gains little.** An oracle that removes each origin month's own median error
cut CRPS by 0.315 points at series 28 (-0.564 to -0.092), 2.6% of arm R's 12.143, and by 0.487 at
series 27 (-0.863 to -0.154). No causal correction can beat this oracle on month-level bias.

## Figures

![Share of readings below the median by month and lead](share_below_median_by_month.svg)

**The level error lasts whole months and shows at every lead, including lead day 0.** Lags of power
3.5 hours old do not pull the median back.

![Series 28's level history](level_history.svg)

**Series 28's midday export has grown each spring since 2022** (April to June midday mean +16 MW in
2022, -17 MW in 2023, -30 MW in 2024, -76 MW in 2025, and -113 MW in 2026), while the night level
has stayed between about -10 and +42 MW since 2023. Climatology, fitted on each fold's history, is
biased +27.5 MW, twice the network's error.

![Forecast examples](forecast_examples.svg)

**In 2025-11 the median sits above the readings for most of the fortnight; in 2026-10 it sits below
them after the first week.** Each panel starts at the first origin of the fold.

![Recentring against arm R](recentring.svg)

**The shift trims the high months by a few MW but follows the level after it has moved.** The
oracle, which knows each month's level, flattens the monthly error to between -1 and +10 MW.

## Results

**Every number below comes from the same 243,437 scored rows per seed and series, holding 17,751
distinct half-hourly readings from 365 origin days, scored per seed and averaged.**

| Series | System | CRPS | nMAE (%) | Mean error (MW) | Below median | q05-q95 coverage |
|---|---|---|---|---|---|---|
| 28 | arm R | 12.143 | 27.59 | +12.99 | 54.7% | 87.5% |
| 28 | S28h | 12.001 | 27.11 | +11.11 | 53.6% | 87.3% |
| 28 | S28 | 12.119 | 27.04 | +9.23 | 52.6% | 85.9% |
| 28 | oracle | 11.828 | 25.55 | +4.48 | 50.0% | 84.5% |
| 27 | arm R | 10.430 | 22.75 | +5.79 | 49.2% | 86.9% |
| 27 | S28h | 10.452 | 22.76 | +6.73 | 49.2% | 86.7% |
| 27 | S28 | 10.680 | 23.15 | +7.68 | 49.4% | 85.8% |

**The normalised mean absolute error (nMAE) of the median is the mean absolute error as a percentage
of effective capacity.** Its S28h minus arm R contrast was -0.479 points at series 28 (-1.238 to
+0.164) and +0.018 at series 27 (-0.442 to +0.549), the same directions as CRPS.

**The tails at series 28 barely move under S28h and widen under the full shifts.** Readings above
q99 were 0.6% for arm R, 1.1% for S28h, and 2.3% for S28 (target 1%); readings above q95 were 6.0%,
6.5%, and 8.0% (target 5%). Readings below q05 were 6.6%, 6.1%, and 6.1%, and below q01 1.3%, 1.2%,
and 1.2%. The q99 pinball loss was 0.621, 0.623, and 0.687 points.

## Diagnosis

- **Skew.** The median minus the mixture mean is +6.4 MW over the year (seed 0 +6.3, seed 1 +6.5),
  rising from +1.3 MW at lead day 0 to +9.5 MW at days 7 to 14. The mean forecast's error is +6.6 MW.
- **Lead.** The median's error grows from +3.7 MW (51.5% below) at days 0 to 1 to +18.2 MW (56.0%
  below) at days 7 to 14. Over the year the error at day 0 is small because high and low months
  cancel.
- **Time of day.** At days 0 to 3 the share below the median is 58.0% at midday (09:00 to 15:30
  UTC) and 48.9% at night (21:00 to 04:30 UTC), so the midday export growth leaves the short-lead
  median too high at midday only.
- **Month regimes.** The monthly mean error ranges from +48.5 MW (2025-11) to -26.9 MW (2026-10).
  The weekly day-0 error correlates 0.67 with the week before, but the monthly error correlates
  only 0.19 with the month before. Weekly day-0 errors at series 27 and 28 correlate -0.37 over 53
  weeks, a weak hint that power moves between the two GSPs.
- **Offset knots.** The newest knot of the output offset moves by a median of about 1.4 MW per fold
  (knot step times series 28's 73.8 MW standard deviation over the last two years, an
  approximation). The step correlates +0.68 with the fold's error, but it is far too small to make
  a 40 MW month.
- **Flagged zeros.** The 855 `substation_zero` half-hours fall in 2025-01 (121), 2025-04 (92),
  2025-08 (246), and 2025-09 (396), all in fine-tuning windows, and the cleaning drops them. None is
  scored. They cannot pull the forecast, because the network never trains on them.
- **Early stopping.** The 17 fits that kept fine-tuning epoch 1 or 2 average +16.2 MW of error;
  the 7 that kept a later epoch average +4.4 MW. The later epochs all fall in the folds 2026-05 to
  2026-10, so the comparison is confounded with season and shows no cause.
- **Recency weighting.** Not tested without a refit. The spring folds, whose 90-day half-life
  window holds mostly winter days, carry the largest midday error, which fits the explanation but
  does not prove it.

## Checks

- **Median minus mean forecast per site:** +6.4 MW at series 28 and the same quantity is reported
  for series 27 by experiment 740 (+2.870 points of capacity).
- **Error of the median beside each CRPS contrast:** nMAE contrasts point the same way as CRPS at
  both series (above), so audit trigger 3 did not fire.
- **Triggers.** Trigger 2 (a result against its prediction) applies to the share prediction, which
  failed; the session tested an explanation (month-to-month persistence 0.19 and the oracle's
  headroom) and recorded it here, so no audit was run. No control failed, no nested arm beat its
  container, and no later design depends on this result's sign.
- **Consistency:** this experiment's arm R CRPS matched experiment 740's stored per-row CRPS
  exactly (largest gap 0.0) on every row.
- **Origin-time inputs:** a test asserts that the shift reads no reading after 05:30 UTC on the
  origin day and matches an oracle median at a mid-day origin; the code review recomputed one
  shift by hand.
- **Caveat:** the errors use experiment 740's cleaned readings; the `substation_zero` rule is the
  same rule production applies at ingestion, so the shift saw no reading production would not.

## Method

### Architecture

- **The forecasts are experiment 740's arm R, unchanged**: the lag-enabled mixture-density neural
  network for the two GSPs (series 27 and 28 pooled, shared weights with a per-series embedding and
  output offset), reading 37 lag-free columns (ENS ensemble mean and spread of 7 weather variables,
  21 calendar columns, 2 lead columns), 8 lag columns with a 3.5-hour lag cap, the offset-knot
  position, and 14 thermal-lag and solar-gain columns. Its 13 quantiles are read off the mixture.
- **The recentring arms add a constant to all 13 quantiles of each forecast.** The constant is the
  median of (reading minus median forecast) over the readings in the trailing 14 (S14), 28 (S28),
  or 56 (S56) days up to 05:30 UTC on the origin day, or half of S28's (S28h). Each reading's error
  is from the previous day's forecast at lead day 0. With under 3 days of errors the shift is zero,
  and no stored forecast precedes 2025-11-01, so S56 equals S28 until late December. Each seed is
  shifted by its own errors.
- **Exploratory arms:** S28dn shifts midday rows (09:00 to 15:30 UTC) and the other rows by
  separate 28-day medians, needing 3 days of each block's own half-hours; the oracle removes each
  origin month's own median error with hindsight.

### Training regime

- No network was trained. The arms are tier 1 post-processing of experiment 740's stored forecasts
  (12 monthly refits, 2025-11 to 2026-10, seeds 0 and 1, 90-day half-life fine-tune on 730 days).
- Compute: about 2 CPU minutes for the shifts and 2 for the report, on 2 cores, peak 1.8 GB. No
  GPU. No loss plot, because nothing was fitted.

### Measurement

- **Rows:** experiment 740's scored rows, 243,437 per seed and series, cleaned of `substation_zero`
  half-hours. The valid times after 2026-07-01 are scored, as in experiments 669 and 740, but the
  arm was selected on origins before 2026-07 with valid times before 2026-07-01.
- **Metrics:** CRPS over 13 levels, the share below the median, the mean error and nMAE of the
  median, and q01, q05, q95, and q99 coverage and pinball loss, by series, month, and lead band.
- **Intervals:** `experiment_store.losses_for_bootstrap` and
  `studies.bootstrap.bootstrap_difference_at_level` with 12 month blocks and a seed draw, 10,000
  resamples, at 97.5%.
- **Verdict map:** as pre-registered in the front matter, after the plan review's changes and
  before any shifted forecast was scored.
- **Reviews:** an Opus plan review (eight findings, all accepted: a sharper cutoff statement, a
  power check that only applies to an interval straddling the margin, an interval on the share, all
  four arms reported, the oracle and S28dn arms added); an Opus code review (no leakage; four fixes
  applied, including a verdict-map bug) and a re-check of the diff.

## Files

- `ml-experiments/00748-gsp-series-28-median-bias-diagnosis-and-recentring/e00748_common.py`:
  paths, constants, the forecast and truth loaders, and the per-row scorer.
- `.../e00748_shift.py`: builds every arm's shifted forecasts and per-row losses; writes
  `losses/<arm>.parquet` and `shifts.parquet`.
- `.../e00748_report.py`: the consistency check, selection, contrasts, verdict, and tables; writes
  `report.json`.
- `.../e00748_diagnose.py`: the diagnosis tables (needs `torch` to read the offset knots); writes
  `diagnosis.json`.
- `.../e00748_figures.py`: the four figures on this page.
- `.../test_e00748_shift.py`: the origin-time and oracle tests of the shift.
- Read: `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/arm_R/` (stored
  13-level forecasts `work/gsp/seed_preds13/`, per-row losses `scores/test/losses/`, observed grid
  `inputs/observed.parquet`, fine-tune loss histories, and saved networks), and experiment 398's
  `flagged_keys.parquet`.
- Written: `data/ml-experiments/00748-gsp-series-28-median-bias-diagnosis-and-recentring/`
  (`losses/`, `shifts.parquet`, `report.json`, `diagnosis.json`, `reviewed_hashes.txt`).
