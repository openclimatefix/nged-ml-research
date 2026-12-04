---
id: "00750"
slug: gsp-lag-network-ten-seeds
title: >-
  Does averaging 10 seeds of the grid supply point neural network give a lower CRPS than the
  2-seed average that production serves?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores 120 pre-trained, 120 step-2, and 120 fine-tuned
  networks (one arm, 12 folds, 10 seeds) and their forecasts at 13 levels; (2) one design is
  defensible, because the question fixes the network, the folds, and the seeds; (3) it runs
  experiment 740's reviewed scripts unchanged, whose import closure (experiment 669 and the 24
  experiments under it) cannot be named without searching, through a new launcher and a new scorer;
  (4) it touches no serving path and no degradation rule; (5) it changes no contract. The manager's
  brief sets the reviews: an Opus plan review, an Opus code review, a second Opus review of the
  fixed code before the long run, a review of the write-up against the printed report, a prose
  review, and an audit if a trigger fires.
hypothesis: >-
  Averaging the 13 delivery quantiles of 10 seeds of experiment 740's arm R (the lag-enabled
  mixture-density neural network at the 2 grid supply points, trained on the right sign of series
  28) gives a lower CRPS than averaging 2 seeds, which is what production serves, because arm R's
  2 seeds differed by 0.18 points of CRPS at each grid supply point in experiment 740, so seed noise
  is a large share of its error.
prediction: >-
  Written before any fit. At series 28 (Bicker Fen 132kV, D1), the 10-seed average scores at least
  0.03 points of capacity lower CRPS than the mean over all 45 pairs of seeds of the 2-seed
  average, on valid times before 2026-07-01. Each seed's quantiles are sorted, so the pinball loss,
  which is convex in the quantile, guarantees a gain of at least zero on every row; the question is
  only the size. The prediction fails if the gain's interval lies wholly above -0.03, closer to
  zero. Series 27 (Walpole 132kV, D6) is predicted to gain too, by an unpredicted amount.
decision_rule: >-
  Two contrasts, each the 13-level CRPS of the 10-seed quantile average minus the mean CRPS over all
  45 pairs of seeds of the 2-seed quantile average, on valid times before 2026-07-01: C1 at series
  28 and C2 at series 27. Each contrast's interval is point plus or minus z times the square root of
  the sum of two variances, at 97.5% (a Bonferroni correction over the 2 contrasts). The data
  variance comes from a month-block bootstrap of the per-row contrast (`studies.bootstrap`, 8
  blocks by origin month, 2025-11 to 2026-06, one pseudo-seed). The seed variance comes from a
  delete-one-seed jackknife: for each left-out seed, the 9-seed average minus the mean over the 36
  pairs without that seed, rescaled to a 10-seed contrast by the factor (1/10 - 1/2) / (1/9 - 1/2)
  that the model CRPS(k) = A + B/k gives. The threshold is 0.03 points of capacity, because porting
  the change adds 8 weight files to the bundle and 5 times the inference passes, which is small but
  not free. Verdict map for each contrast, written before the run: supported if the interval's upper
  bound is at or below -0.03; refuted if its lower bound is above -0.03; inconclusive if the
  interval contains -0.03. The experiment's verdict is C1's, as the prediction names series 28; C2
  is reported beside it. No seed is excluded. The reproduction gate comes first: seeds 0 and 1,
  refitted here, are compared with experiment 740's stored arm R forecasts at all 13 levels on all
  12 folds; a largest absolute difference of at most 1e-4 of capacity passes, one from 1e-4 to
  1e-3 continues and is reported as a loose reproduction, and one above 1e-3 stops the experiment
  before any seed from 2 to 9 is fitted.
benchmark: >-
  The production recipe: the quantile average of arm R's seeds 0 and 1, refitted here (experiment
  740's stored copies, which production's 2026-10 bundle serves, are used only for the
  reproduction gate, and differ from the refits by the gate's reported gap). Also
  month-by-half-hour climatology and the production manual heuristic, as experiment 740 stored
  them for arm R.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median
  (percent of capacity), the MAE and mean error of the median in MW, q05 to q95 coverage, and q01,
  q05, q95, and q99 coverage and pinball loss, per series, by lead band and by month.
date: 2026-12-04
verdict: inconclusive
best_arm: >-
  The 10-seed average (arm R, seeds 0 to 9) scored 12.718 points of CRPS (continuous ranked
  probability score, in percent of capacity) at series 28 and 11.477 at series 27, against 12.7535
  and 11.5230 for a typical 2-seed average (the mean over all 45 pairs of seeds). The contrast,
  -0.0355 and -0.0457 points, is negative in expectation over pairs of seeds, but the 97.5%
  intervals contain the -0.03 threshold. Against seeds 0 and 1, the one pair production serves
  (12.859 and 11.501), the contrast is -0.141 at series 28 and -0.024 at series 27, which is smaller
  than 0.03 in magnitude.
headline: >-
  The 10-seed average minus the mean over all 45 pairs of seeds of the 2-seed average, in
  continuous ranked probability score (CRPS) over NGED's 13 delivery levels, was -0.0355 points of
  capacity at series 28 (97.5% interval -0.0476 to -0.0234) and -0.0457 at series 27 (-0.0678 to
  -0.0236). Both intervals contain the -0.03 porting threshold, so the verdict is inconclusive.
  C1's point estimate went beyond -0.03 as predicted, but its interval contains -0.03, so the
  prediction is not shown. Series 27's unscored prediction of a gain was met. Against seeds 0 and 1,
  which are one draw of a pair, the contrast is -0.141 at series 28 and -0.024 at series 27. The
  seed-noise half-width of a later 10-seed against 10-seed contrast is 0.1232 points at series 28
  and 0.1523 at series 27 on the 8 selection months (0.0849 and 0.0936 on all 12 months).
lessons: >-
  Averaging 10 seeds instead of 2 lowers the CRPS in every row against the mean over all 45 pairs
  of seeds, by convexity of the pinball loss, but not against every particular pair: seeds 0 and 1
  beat the 10-seed average at series 27 at days 0 to 1 (10.110 against 10.152), at days 1 to 3
  (10.782 against 10.813), and on the MAE of the median (25.3234 against 25.3652). The mean
  contrast matches the 1/k curve (0.8 times the single-seed minus pair gap gives 0.0351 and
  0.0439). The size is seasonal, from -0.058 in 2025-12 to about -0.022 to -0.026 in February, May,
  and June at series 28, so the selection-month figure is not an annual figure. Single seeds span
  about 0.43 points at series 28 and 0.52 at series 27, which is why the seed-noise half-width of a
  10-seed contrast is large (0.1232 and 0.1523 points on the selection months, 0.0849 and 0.0936 on
  all 12 months). Seed noise is large relative to the contrasts a later experiment may test, but
  small relative to the error itself: averaging 10 seeds removes about 0.3% of the score. The
  half-width is not a power statement, and it rests on 10 seeds, so the audit puts its 90% range at
  about 0.73 to 1.65 times the stated value.
take_home_message: >-
  Averaging 10 seeds (random starting points of a training run) of the grid supply point neural
  network instead of the 2 that production serves lowers the error score (CRPS, in points of
  capacity) by about 0.036 points at Bicker Fen (series 28) and 0.046 at Walpole (series 27), compared
  with a typical 2-seed average (the mean over all 45 pairs of seeds), which is about 0.3% and 0.4%
  of the score. Against seeds 0 and 1, the one pair production serves, the gain is 0.141 at Bicker
  Fen and 0.024 at Walpole, and seeds 0 and 1 are one draw of a pair. The gain is certain only on
  average over pairs, and one year of data cannot separate its size from the 0.03-point threshold
  for porting it. Seed noise is large, so a
  later grid supply point experiment must average 10 seeds and must beat a margin of about 0.12 to
  0.15 points to be told apart from seed noise.
advice:
  - >-
    Decide whether to serve 10 seeds of the grid supply point neural network instead of 2 on the
    cost: 8 more weight files, 5 times the inference passes, 5 times the training at every monthly
    refit, and new golden fixtures and a new reference check for the bundle. The contrast against
    the mean pair is -0.0355 and -0.0457 points, but its interval contains the -0.03 threshold (C1,
    C2), and against seeds 0 and 1 it is -0.141 and -0.024. Averaging can only lower the CRPS on
    average over pairs of seeds, so the maintainer may still choose to serve 10 seeds.
  - >-
    Average 10 seeds in later grid supply point experiments and use the 10-seed arm as the control
    if the effect sought is small, because single seeds of arm R span about 0.43 points at series
    28 and 0.52 at series 27 (Verdict, per-seed figure).
  - >-
    Treat a later grid supply point contrast as seed noise unless it exceeds about 0.12 points at
    series 28 or 0.15 at series 27 at 10 seeds against 10 seeds (0.08 and 0.09 on all 12 months),
    and plan for about 1.37 times that margin (about 0.17 and 0.21 points on the selection months)
    to detect a true effect with 80% power, before adding the data noise of the later contrast
    (Checks, seed-noise half-width).
  - >-
    Quote the seed-noise half-width as approximate, because all 126 splits share the same 10 seeds
    and the audit puts its 90% range at about 0.73 to 1.65 times the printed value; running 30 seeds
    would measure it directly if a decision hinges on it (Checks, audit).
  - >-
    Do not quote a seed-averaging gain over a single winter-heavy window as an annual figure: the
    contrast ranged from -0.058 to about -0.022 across months at series 28 (Checks, seasonal
    contrast).
production_status: not-for-production
adopted_in: none
---

**Take-home.** Averaging the quantile forecasts of 10 training runs of the grid supply point neural
network gives a lower error score than a typical average of 2 runs, by about 0.036 points of
capacity at series 28 and 0.046 at series 27, but one year of data cannot separate either size from
the 0.03-point threshold for porting the change. Here "typical" means the mean over all 45 pairs of
seeds. Against seeds 0 and 1, the one pair production serves, the gain is 0.141 points at series 28
and 0.024 at series 27 (below the threshold), and seeds 0 and 1 are one draw of a pair. The verdict
is **inconclusive**.

**The terms, in order.** A grid supply point (GSP) is a substation where the transmission grid feeds
the distribution network of National Grid Electricity Distribution (NGED). Series 28 (Bicker Fen 132
kV, substation D1) and series 27 (Walpole 132 kV, D6) are NGED's series and substation labels for
the 2 GSPs studied. A seed is the random starting point of one training run, and production
averages the quantiles of seeds 0 and 1. The error score is the continuous ranked probability score
(CRPS), the error of the forecast's whole range of quantiles, expressed in points of capacity:
0.036 points is 0.036% of the substation's capacity, and it is about 0.3% of the series 28 score.
Porting means adding a change to the production service. The 0.03-point threshold is the gain
judged worth the cost of porting, which is 8 more weight files and 5 times the inference passes.
The selection months are the 8 months whose valid times fall before 2026-07-01, the only months
that may inform a choice.

**Averaging is better on average over pairs, not against every pair, and seed noise is large.** The
convexity of the pinball loss guarantees that the 10-seed average is never worse than the mean over
all 45 pairs of seeds, but the guarantee does not cover any particular pair. At series 27, seeds 0
and 1 beat the 10-seed average at days 0 to 1 and 1 to 3 and on the MAE of the median (below). Single
seeds span about 0.43 points at series 28 and 0.52 at series 27, so a later experiment on these 2
substations needs 10 seeds in each arm, and a contrast must exceed the seed-noise half-width to be
told from seed noise. The seed-noise half-width is the amount a later contrast must exceed to be
told from seed noise: 0.12 points at series 28 and 0.15 at series 27 on the selection months (0.08
and 0.09 on all 12 months). Seed noise is large relative to the contrasts a later experiment may
test, but small relative to the error itself, because averaging 10 seeds removes about 0.3% of the
score.

**Serving 10 seeds is a decision for the maintainer, and the gain is untested in the served
configuration.** Averaging cannot raise the pair-mean CRPS, so the
maintainer may still choose to serve 10 seeds. The cost is 8 more weight files, 5 times the
inference passes, 5 times the training at every monthly refit, and regenerating the bundle's golden
fixtures and reference check. The gain was measured with real Copernicus Atmosphere Monitoring
Service (CAMS) inputs, while production feeds the 2 previous-day CAMS columns as zeros (the CAMS-zero
check of [experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md), the GSP
retrain after series 28's sign repair), so a port is untested in the served configuration. The
status is therefore `not-for-production`.

**We asked how much the forecast of the GSP neural network improves when the quantiles of 10 training
runs are averaged instead of 2.** In experiment 740, the 2 seeds of the production recipe (arm R)
differed by 0.18 points of CRPS at each GSP, so seed noise may limit what later GSP experiments can
detect.

**We refitted arm R with seeds 0 to 9 on experiment 740's 12 monthly folds and scored the averages
of 1, 2, 3, 5, and 10 seeds.** CRPS is 2 times the mean pinball loss over NGED's 13 delivery
quantile levels. The pre-registered contrast compares the 10-seed average with the mean over all 45
pairs of seeds of the 2-seed average, on the selection months. The prediction named C1 (series 28)
and asked for a gain of at least 0.03 points. C1's point estimate (-0.0355) went beyond -0.03, but
its interval contains -0.03, so the prediction is not shown. Series 27's unscored prediction, that
it would gain too, was met.

## Verdict

- **C1, series 28: the 10-seed average minus the mean 2-seed average is -0.0355 points, 97.5%
  interval -0.0476 to -0.0234.** The data standard error (8 month blocks) is 0.0041 and the seed
  standard error is 0.0035. The interval contains the -0.03 threshold, so the pre-registered verdict
  is inconclusive.
- **C2, series 27: -0.0457 points, interval -0.0678 to -0.0236, data standard error 0.0089, seed
  standard error 0.0042.** C2 is also inconclusive against -0.03.
- **Against seeds 0 and 1, the pair production serves, the contrast is -0.141 at series 28 and
  -0.024 at series 27.** The series 28 figure is 12.718 minus 12.859, and the series 27 figure is
  11.477 minus 11.501, which is smaller than the 0.03 threshold in magnitude. Seeds 0 and 1 are one
  draw of a pair, and their series 27 score (11.501) is better than the mean pair's (11.5230).
- **Scores.** The 10-seed average scores 12.718 at series 28 and 11.477 at series 27. Climatology
  scores 14.792 and 12.258, and the manual heuristic 15.672 and 12.839. The mean over pairs of
  seeds scores 12.7535 and 11.5230.
- **Seed noise.** The single-seed CRPS ranges from 12.575 (seed 5) to 13.01 (seed 0) at series 28,
  and from 11.4 (seed 8) to 11.918 (seed 4) at series 27. The standard deviation of the single-seed
  CRPS is 0.1399 and 0.1557. The seed-count curve follows CRPS(k) = A + B/k: the 10-seed average
  beats the average of 1, 2, 3, and 5 seeds by 0.0794, 0.0355, 0.0208, and 0.0089 points at series
  28, and by 0.1006, 0.0457, 0.0269, and 0.0115 at series 27. The cross-check is that the 1/k curve
  predicts the contrast as 0.8 times (mean single-seed CRPS minus mean pair CRPS), which gives
  0.0351 and 0.0439, against the contrasts' 0.0355 and 0.0457.
- **Seed-noise half-width for a later 10-seed against 10-seed contrast: 0.1232 points at series 28
  and 0.1523 at series 27 on the 8 selection months (157,906 scored rows per series), and 0.0849 and
  0.0936 on all 12 months.** Each is z times the root-mean-square CRPS gap between 2 groups of 5
  seeds, over all 126 splits of the 10 seeds into 2 groups of 5 (0.0777 and 0.0961 on the selection
  months), times the square root of 5/10. Here z = 2.2414, the 98.75% quantile of the normal
  distribution, which gives a two-sided 97.5% interval (a Bonferroni correction over 2 contrasts).
  A fitted exponent in place of the square root gives 0.1167 and 0.1508 on the selection months.
- **All 12 months, descriptive only.** The contrast is -0.0303 (interval -0.0395 to -0.0211) at
  series 28 and -0.0383 (-0.0542 to -0.0224) at series 27. The folds of 2026-07 to 2026-10 are
  scored and decide nothing.
- **By lead band at series 28, the 10-seed average beats seeds 0 and 1 at every band**, from 8.749
  against 8.874 at days 0 to 1 to 14.754 against 14.932 at days 10 to 14. At series 27, seeds 0 and
  1 beat the 10-seed average at two lead bands: 10.110 against 10.152 at days 0 to 1, and 10.782
  against 10.813 at days 1 to 3.

## Figures

![Seed-count gain](seed_count_gain.svg)

*How much CRPS the average of k seeds loses against the 10-seed average, at series 28 (top) and
series 27 (bottom), on the selection months. The line is the mean over every combination of k seeds,
and the shade is a 95% interval from resampling whole origin months.*

![CRPS of every seed](crps_per_seed.svg)

*The CRPS of each of the 10 seeds, of the 2-seed average (seeds 0 and 1, which production serves),
and of the 10-seed average, on the selection months.*

![Forecast examples at series 28](forecast_examples_series_28.svg)

*The 10-seed forecast against the cleaned readings at series 28, for the first 24 hours (the
day-ahead panels) and for 14 days (the 14-day panels), from the 12:00 UTC origin in winter (14
January 2026) and in summer (10 June 2026). The orange line is the median, the dark shade the q20
to q80 range (60%), the light shade the q05 to q95 range (90%), and the thin grey lines are the
medians of the 10 single seeds. The line of readings bridges gaps in the data.*

Further figures, on the same series and selection months:

- [`seed_count_curve.svg`](seed_count_curve.svg): the CRPS of the average of 1, 2, 3, 5, and 10
  seeds, with month-block intervals.
- [`crps_by_lead.svg`](crps_by_lead.svg): CRPS by lead band for the 10-seed average, the 2-seed
  average (seeds 0 and 1), climatology, and the manual heuristic, with a second panel for the
  difference.
- [`forecast_examples_series_27.svg`](forecast_examples_series_27.svg): the same four panels as the
  series 28 figure, at series 27.
- [`loss_histories.svg`](loss_histories.svg): the training and validation losses of the 10 seeds in
  the fine-tuning stage of the 2026-03 fold, with the epoch of the stored weights marked.

## Checks

- **Median minus mean, per series, on the selection months.** The forecast's median minus the
  forecast's mean (the `mean` column that the stored forecasts carry, as experiment 740's scorer
  defines `median_minus_mean`), in points of capacity, is 3.6493 at series 28 and 3.0398 at series
  27 for the 10-seed average, and 3.8121 and 3.0720 for seeds 0 and 1. Averaging 10 seeds therefore
  moves the median-to-mean gap by 0.16 points at series 28 and 0.03 at series 27.
- **Error of the median beside C1 and C2 (audit trigger 3).** The mean absolute error (MAE) of the
  median, 10-seed average minus mean pair, is -0.06148 points at series 28 (interval -0.09327 to
  -0.02968) and -0.11188 at series 27 (-0.17969 to -0.04407). The signs agree with the CRPS
  contrasts, and the MAE contrast is 1.7 and 2.4 times the CRPS contrast. At series 27, seeds 0 and
  1 beat the 10-seed average on the MAE of the median (25.3234 against 25.3652), which is seed luck.
- **Which audit triggers fired.** The audit is an Opus review that re-derives the headline numbers
  from the raw stored forecasts when a trigger fires. Trigger 7 fired: later GSP experiments use the
  10-seed arm and its margin as their control, and the headline has not been replicated. The audit
  (`data/ml-experiments/briefs/750_audit_report.md`) re-derived C1 and C2 with its own code,
  matched every headline number it re-derived, and found no blocker. It ran before the reviews of
  this write-up. Of the other six triggers, triggers 1, 2, 3, and 5 did not fire, trigger 4 (leave
  one site out) does not apply because each contrast is one site, and trigger 6 could not be
  assessed. For trigger 1, the reproduction gate passed (loosely, see Caveats). For trigger 2, the
  point estimates agree with the prediction's direction. For trigger 3, the signs agree (above). For
  trigger 5, replacing the refitted seeds 0 and 1 with experiment 740's stored copies changes
  neither contrast, and no row has a positive contrast against the mean over pairs. Seeds 0 and 1,
  a subset of the 10 seeds, beat the 10-seed average at series 27's first two lead bands and on
  the MAE of the median. That is seed luck, because that pair's 11.501 is better than the mean
  pair's 11.523, and it does not fire the trigger. Trigger 6 could not be assessed because
  experiment 740's intervals belong to a different contrast (arm R minus arm W, experiment 740's arm
  trained on the wrong sign of series 28, on 2 seeds), so no sister contrast on the same rows exists.
- **Additional robustness checks.** Dropping any one month does not change the verdict. Dropping
  the worst seed leaves C1 at -0.0331 (-0.0452 to -0.0209) and C2 at -0.0427 (-0.0622 to -0.0231),
  both inconclusive.
- **Audit finding 1: the margin is a seed-noise half-width, not a power statement.** An effect equal
  to the margin is detected about half the time. Detecting an effect with 80% power needs about 1.37
  times the margin, which is about 0.17 points at series 28 and 0.21 at series 27, before adding the
  data noise of the later contrast.
- **Audit finding 2: the margin is itself uncertain.** All 126 splits share the same 10 seeds, so
  the splits carry about 9 degrees of freedom. The audit estimates the 90% range of the true margin
  at about 0.73 to 1.65 times the stated value, which is about 0.09 to 0.20 points at series 28. The
  report prints a root-mean-square gap between the two groups, not a standard deviation.
- **Audit finding 3: the contrast is seasonal.** At series 28 the audit found -0.058 in 2025-12
  against about -0.022 to -0.026 in February, May, and June, so the selection-month figure is not an
  annual figure.
- **Audit finding 4: a t interval is wider.** With only 8 month blocks, a t-based interval with 7
  degrees of freedom is [-0.0502, -0.0208] at series 28 and [-0.0744, -0.0170] at series 27. Both
  are still inconclusive.
- **Audit finding 5: the verdict is robust.** No single month, no refit versus experiment 740's
  stored seeds 0 and 1, and no dropped seed flips it.
- **Tails, selection months, 10-seed average.** The share of rows inside the q05 to q95 band is
  86.845% at series 28 and 87.517% at series 27, against 90% nominal. The shares below q05 and above
  q95 are 6.63% and 6.525% at series 28 and 4.317% and 8.166% at series 27.
- **Window edge, a readout only.** The weather model's 3-hour windows end at the 09, 12, and 15 UTC
  window edges. The excess of the median is the median's change across an edge minus its change
  across the neighbouring half-hours, a statistic that [experiment
  742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) (the solar backtest with
  interpolated cloudiness) defined and that applies to leads up to a cap of 144 hours. It is 0.139
  points at series 28 and -0.074 at series 27 for the 10-seed average, against 0.013 and -0.316 for
  the readings.

## Caveats and what to try next

- **The reproduction gate passed only loosely, and the gap sits in one cell.** The worst gap between
  the refitted seeds 0 and 1 and experiment 740's stored forecasts was 0.000225 of capacity, in the
  2026-03 fold of seed 0. The other 23 fold-seeds are at or below 1.84e-5. The gap is above the
  1e-4 full-pass line and below the 1e-3 stop line (torch 2.14.1+cu130, CUDA 13.0, driver
  580.196.07; experiment 740's page does not record its torch version). A gate at 1e-5 would
  have failed, so 1e-4 is the full-pass line. Swapping in the stored seeds changes no contrast.
- **The 50% band could not be drawn,** because the stored levels have no q25 or q75. The figures
  use q20 to q80 (60%) and q05 to q95 (90%).
- **The 144-hour cap is measured from the 12:00 relabelled origin,** not from the 00:00 run time as
  in experiment 742. The readings in the example plots bridge gaps.
- **One year, two GSPs, one recipe.** The result says nothing about other years, other GSPs, or other
  recipes. The margin belongs to arm R, because arm W's 2 seeds differed by 0.03 and 0.007 points in
  experiment 740, against arm R's 0.18.
- **What to try next.** The GSP research plan of 2026-12-04, which is not published on this site,
  proposes reusing the 10-seed arm as the control and judging each contrast against the
  seed-noise half-width above. A run of 30 seeds would give 3 disjoint 10-seed averages and a first
  direct estimate of the 10-seed noise, and is worth running only if a decision hinges on the margin.

## Method

### Architecture

- **The neural network is the lag-enabled mixture-density neural network of [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) (the
  one-year backtest of the lag network at bulk and grid supply points) for the GSP group, trained
  with series 28's sign corrected (arm R of [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)), unchanged.** Series 27 and 28
  are pooled in one neural network, whose weights are shared except for the series embedding (2
  entries) and the output offset.
- **The neural network reads 37 lag-free columns.** They are the mean and standard deviation over
  the 51 members of 7 weather variables of the European Centre for Medium-Range Weather Forecasts
  (ECMWF) ensemble, at the series' cell of the H3 hexagonal grid at resolution 5 (14 columns); 21
  calendar columns (the cosine of the solar zenith angle, the sine and cosine of the azimuth, the
  sine and cosine of the local hour at periods of 24 and 12 hours, a one-hot day of week, a COVID
  flag, three Christmas columns, and three bank-holiday columns); and 2 lead columns (the lead in
  hours over 336, and its square root).
- **The 8 lag columns, with a lag cap of 3.5 hours.** For each of the day lag and the week lag: the
  power over capacity as a z-score clipped at plus or minus 5, a missing flag, and an age code (the
  lag's age in hours at the target time over 336), plus the grid indices of the two lag times. A
  missing lag reads as value 0, flag 1, and the age code of the longest lead.
- **The knot position and 14 thermal-lag and solar-gain columns.** One column places the valid time
  among the monthly knots of the output offset. The 14 columns read the ECMWF ensemble analysis
  proxy, and two of them read the previous UTC day's irradiance from CAMS, which publishes at
  midnight UTC.
- **The encoders, mixer, and output.** A lag encoder takes 83 inputs and a mixer takes 145 inputs.
  The loss is the mixture negative log-likelihood. The quantiles are read off the mixture by
  bisection at NGED's 13 delivery levels (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80,
  0.90, 0.95, 0.98, and 0.99) and sorted. The seeds' 13 quantiles are averaged level by level and
  sorted again.
- **Origin and look-ahead.** The neural network runs at its own 09:00 UTC origin (the 00:00 UTC
  weather run plus 9 hours), and the output is relabelled to 12:00 UTC. Every weather input is the
  ECMWF 00:00 UTC run issued before the origin, plus the two previous-day CAMS columns, and a test
  asserts that no input looks past the origin.

### Training regime

- **Schedule.** The recipe of experiment 669, as run in [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md): pre-training on ERA5 (the
  European Centre's reanalysis of past weather) and CAMS pseudo-runs ending 2026-07-31, a step 2
  with a fresh mixer of seed 12345 and frozen encoders, and a fine-tune with a 90-day half-life on
  the 730 days before the cut-off, with targets ending 3.5 hours before it, a 3-day embargo, and 30%
  lag dropout (15% of those days mask only the day lag).
- **Optimiser and stopping.** Every stage uses the AdamW optimiser, at most 40 epochs, and early
  stopping after 6 epochs without improvement of the validation loss, and the weights of the best
  epoch are stored. The fine-tune adds an L2-SP penalty that pulls the weights towards the step-2
  weights. A smoke run of all 14 phases on validation rows only preceded the chain.
- **Folds and seeds.** Experiment 669's 12 monthly folds, 2025-11 to 2026-10, each refitted on the
  first of the month, with daily origins at 12:00 UTC and a 14-day horizon. Each fold ran seeds 0
  to 9, so the experiment ran 120 pre-trainings, 120 step-2 fits, and 120 fine-tunes. Seeds 0 and 1
  were refitted here, so every seed comes from one code path.
- **Cleaning.** [Experiment
  398](../00398-load-shift-event-rescore-without-flagged-zero-actuals/result.md) (the load-shift
  event rescore without flagged zero actuals) supplies a flag file that holds only
  `substation_zero` flags for series 27 and 28. Series 28 carries its sign repair.
- **Compute.** The per-phase time log totals 0.72 GPU process-hours, on cores 24 to 29, one GPU
  process at a time. Every phase ran in a memory-capped `systemd-run` scope. A fit phase peaked at
  3.2 GB resident and 0.47 GB of GPU memory, and the scorer at 1.7 GB resident.

### Measurement

- **Rows and truth.** The selection months decide the verdict: 157,906 scored rows (one per origin
  and half-hourly valid time) per series, in 8 origin-month blocks (the June block, 15,456 rows, is
  smaller because late origins' valid times run into July). The truth is the cleaned readings with
  experiment 398's flags and series 28 right-signed, read through experiment 740's `cleaned_truth`
  under arm R. The scorer asserts that all 10 seeds hold the same rows, and that no quantile is
  unsorted.
- **Contrasts.** C1 (series 28) and C2 (series 27) are each the 13-level CRPS of the 10-seed
  quantile average minus the mean CRPS over all 45 pairs of seeds of the 2-seed average. The
  interval is the point plus or minus z (2.2414, the 98.75% quantile of the normal distribution,
  which gives a two-sided 97.5% interval, a Bonferroni correction over 2 contrasts) times the square
  root of the data variance plus the seed variance. The data variance comes from a month-block
  bootstrap of the per-row contrast over the 8 blocks, with 20,000 bootstrap resamples. The plan
  named `studies.bootstrap`, but that function returns bounds rather than a standard error, so the
  report uses a local month-block bootstrap with the same method. The seed variance comes from a
  delete-one-seed jackknife, rescaled to a 10-seed contrast by the factor (1/10 - 1/2) / (1/9 - 1/2)
  that the curve CRPS(k) = A + B/k gives.
- **Threshold and verdict map.** The threshold is 0.03 points of capacity, because porting the
  change adds 8 weight files to the bundle and 5 times the inference passes. The first draft of the
  verdict map used a zero bound and 5 disjoint pairs. It was rewritten after the Opus plan review
  and before any fit, because the zero bound could never be reached. The final map, written before
  any fit, is the pre-registered one: supported if the interval's upper bound is at most -0.03;
  refuted if its lower bound is above -0.03; inconclusive if the interval contains -0.03. C1 gives
  the verdict. No seed is excluded.
- **Reproduction gate.** Seeds 0 and 1, refitted, are compared with experiment 740's stored arm R
  forecasts at all 13 levels over 24 refits (2 seeds in each of 12 folds): at most 1e-4 of capacity
  passes, 1e-4 to 1e-3 is a loose reproduction, and above 1e-3 stops the experiment before seeds 2
  to 9 are fitted.
- **Seed-noise half-width.** z (the 98.75% quantile of the normal distribution) times the
  root-mean-square CRPS gap over all 126 splits of the 10 seeds into 2 groups of 5, times the square
  root of 5/10, per series. The 8 selection months and the 12 months are reported separately.
- **Metrics and baselines.** CRPS, the normalised MAE of the median (percent of capacity), the MAE
  and mean error of the median in MW, q05 to q95 coverage (the share of rows between the 5% and 95%
  quantiles), and q01, q05, q95, and q99 coverage and pinball loss, per series, by lead band (days 0
  to 1, 1 to 3, 3 to 7, 7 to 10, and 10 to 14) and by month. Baselines are month-by-half-hour
  climatology and the production manual heuristic, as experiment 740 stored them for arm R.
- **Reviews that ran.** An Opus plan review (all findings accepted), two Opus code reviews of the
  fit chain (no blockers), an Opus code review of the scorer and report (no blockers), and an Opus
  audit. The launcher code was written by Opus and the scorer code by Sonnet. The audit ran before
  the two reviews of this write-up, a numbers review against the printed files and a prose review,
  both by Opus. Their findings are applied in this revision.
- **Standing practices followed:** monthly refits; cleaned data; every fitted state file and loss
  history saved in the data folder; stored forecasts reused (experiment 740's arm R seeds as the
  reproduction reference, its baselines as the climatology and heuristic rows); tails; the loss
  plot; forecast example plots; origin-time inputs. The pull request opens as a draft.
  **Not applicable:** the D15 and D18 cut (both series are GSPs); load-shift scenarios (NGED's event
  log holds no GSP event in the year); the synthetic world gallery (nothing is simulated); the
  avoidable-curtailment cost (experiment 669 reports none for GSPs). **Not rerun:** the
  hidden-power gate of experiment 740, because the code it tests is unchanged. The review markers of
  experiment 740's scripts were stale because of two docstring-only commits. A wrapper pointed them
  at markers in this experiment's data folder, written after the code review checked those diffs.

## Files

- **`ml-experiments/00750-gsp-lag-network-ten-seeds/e00750_common.py`**: the roots, the seed list,
  the review gates, and the failure records.
- **`e00750_run740.py`**: runs one of experiment 740's scripts unchanged under this experiment's
  review markers.
- **`e00750_gate.py`**: the reproduction gate of seeds 0 and 1 against experiment 740's stored
  forecasts.
- **`e00750_grid.py`**: the fit grid of 12 folds and 10 seeds, which also checks that the rebuilt
  observed-power grid equals experiment 740's exactly (exit code 4 if not).
- **`gpu.sh` and `run_fits.sh`**: the memory-capped launcher and the fit chain, with the per-phase
  time log.
- **`e00750_score.py`**: streams one seed at a time into per-row losses, the contrasts, and the
  seed-count combinations.
- **`e00750_report.py`**: the printed report that the numbers on this page come from.
- **`e00750_checks.py`**: the median-minus-mean and error-of-the-median readouts. It reuses the
  reviewed scorer's loaders and was not separately code reviewed. It ran with
  `E750_ROOT=E00740_ROOT=$ROOT`, wrote `logs/checks.txt` and `scores/checks.json`, and will be
  committed.
- **`e00750_figures.py`**: the seven figures in
  `docs/ml-experiments/00750-gsp-lag-network-ten-seeds/`. The Opus scorer review covered it, and
  only the audit marker gated it.
- **`run_score.sh`**: the scoring chain.
- **Experiment 740's scripts, run unchanged:** `e00740_inputs.py` and `e00740_fit.py`, and the
  experiment 669 code that experiment 740's wrapper imports (see [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)).
- **Read:** the cached inputs and stored forecasts named in experiment 740's Files section, and
  experiment 740's stored arm R forecasts and per-row losses.
- **Written: `data/ml-experiments/00750-gsp-lag-network-ten-seeds/`**:
    - `arm_R/inputs/` (`observed.parquet`, `raw_test`, `w560`) and `arm_R/checks/` (the per-phase
      check records);
    - `arm_R/work/gsp/` with `fits`, `logs`, `raw`, `raw_pretrain`, `models`,
      `pretrained_K_LG35_B1`, `step2`, `loss_history`, `seed_preds`, `stats`, and `seed_preds13`
      (the stored forecasts at 13 levels);
    - `checks/` (`reproduction_gate.json`, `hashes_before.json`, `inputs.json`);
    - `scores/` (`meta.json`, `headline.json`, `checks.json`, `edge/`, `combos/`, `losses/`);
    - `logs/` (`report.txt`, `checks.txt`, `phase_times.tsv`, `peaks.jsonl`),
      `logs_run_fits.txt`, `logs_run_score.txt`, and `logs_run_figures.txt`;
    - `reviews/` (the review markers).
- **The audit report:** `data/ml-experiments/briefs/750_audit_report.md`.
