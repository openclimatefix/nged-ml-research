---
id: "00765"
slug: solar-network-on-smooth-rescale-shortwave
title: >-
  Does a solar forecast trained on the smooth re-scale shortwave of experiment 744 (SW-R) score as
  well as one trained on production's per-window-rescale shortwave (SW-P), and does it step less at
  the weather-window edges?
theme: production-reference-and-best-guess
also_relevant_to:
  - generator-forecasting
status: planned
kind: other
date: 2026-12-05
size: >-
  Anything else. (1) Stores private Parquet inputs, forecasts, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) One design: experiment 745's arm PM30
  recipe with only the shortwave input replaced, which is the maintainer's question. (3) Spans code
  from experiments 666, 742, 743, 744, and 745 and production's `ml_core` at the pinned commit. (4)
  Touches no serving path and no degradation rule. (5) Changes no contract. Reviews: an Opus plan
  review, a Sonnet code review and an Opus second review of the fixed code before the fit, a
  real-environment smoke test, an Opus result review, an audit if a trigger fires, and a Sonnet
  prose review.
hypothesis: >-
  Replacing production's shortwave rescale (SW-P: a linear clear-sky index between window midpoints,
  then each window's half-hours scaled to the window's mean) with experiment 744's smooth re-scale
  (SW-R: a PCHIP clear-sky index times a PCHIP correction factor, iterated until every window's
  mean is kept) in the inputs of the shipping solar network (network PLP) loses no daylight CRPS of
  M or more, where M = 0.03 points of capacity, and lowers the network's steps at the 3-hourly
  window edges, because SW-P's rescale jumps at the window edges and SW-R's does not.
prediction: >-
  Written before any input is built or any fit run. (1) SR20 minus PM20 in overall daylight CRPS is
  about 0.00 points of capacity (range -0.02 to +0.02), because experiment 745 found no change in
  skill between the held-flat and the production-interpolated shortwave. (2) The standard error of
  the deciding contrast at 20 seeds is about 0.0137 (experiment 745's 0.0112 at 30 seeds, scaled by
  the square root of 30/20), so a truly unchanged forecast comes out `supported` with probability
  about 0.7. (3) SW-R reproduces each window's native mean to within 1e-3 relative on real ENS runs
  for at least 99% of daylight windows, and its half-hourly shortwave differs from SW-P's most at
  sunrise, sunset, and broken-cloud windows. (4) SR20's own R_edge at q50 in the 3-hourly regime is
  below PM30's +1.08 points of capacity, and the paired edge mean of SR20 minus PM20 at 12:00 UTC
  is negative; against experiment 742's arm IX the screen passes in more of the six cells than
  PM30's three. The step screen decides nothing.
decision_rule: >-
  Headline rows are daylight half-hours (sun above the horizon at the half-hour's midpoint) with a
  valid time from 2025-11-01 to before 2026-07-01, the rows of experiment 745. The estimand is the
  served forecast: the mean of the seeds' quantiles, level by level, sorted, then the night clamp.
  Arms: SR20 (SW-R shortwave, seeds 100 to 119; fitted here) and PM20 (experiment 745's stored arm
  PM30, restricted to seeds 100 to 119 so that the seed numbers pair; not refitted). Margin: M =
  0.03 points of capacity of overall daylight CRPS, set by the brief. The threshold is that the
  change adds no model, data source, or pipeline step in production beyond one shortwave function,
  and the maintainer's margin from experiment 745 is kept for comparability. Deciding contrast: D =
  SR20 - PM20 in overall daylight CRPS, one-sided 95%, with experiment 745's interval machinery
  (2,000 seed draws of 20 seed indices with replacement, the same indices in both arms; 40,000
  resamples pairing a draw with a draw of 14-day blocks of origins; the interval centred on D).
  Secondary contrasts, which only separate `supported` from `partly supported`: normalised MAE of
  the median overall and daylight CRPS in each lead band (days 1, 2-3, 4-7, 8-14), each at
  two-sided 99%, against M scaled by PM20's ratio of that metric to its overall CRPS. SR20 - PM30
  (all thirty seeds against twenty, independent draws) is reported and decides nothing. Placebo:
  PM30's seeds 100 to 114 against 115 to 129, two-sided 95%. Verdict, first match: (b) the placebo
  interval excludes zero: `inconclusive`; (c) L >= M: `refuted`; (d) U >= M: `inconclusive`; (e)
  U < M: `supported`, or `partly supported` when a secondary contrast's lower end reaches its
  scaled margin. The step screen is experiment 745's paired gate and R_edge, H, K, and 2K/L
  statistics, computed for SR20 against PM20 and against IX20 (experiment 745's arm IX30 restricted
  to seeds 100 to 119), with seed terms from 200 random matched splits of the pooled twenty-and-twenty
  seeds (ten of each arm per mix). It is a screen, not a rerun of experiment 745's verdict, and no
  verdict rule reads it. Input checks, reported with the scores: SW-R's window means against the
  native means, SW-P rebuilt in `e00744_interp` against production's upsampler on the same runs,
  and an origin-time test. Months 2026-07 to 2026-10 are fitted and exported but descriptive only.
  Every number before the final scoring is interim. GPU stop line: 0.9 GPU-process-hours.
benchmark: >-
  Arm PM20 (experiment 745's PM30 on seeds 100 to 119), with IX20 (experiment 745's IX30 on seeds
  100 to 119) as the step screen's smooth reference, C30 as its unsmoothed reference, and the
  climatology that experiment 742's scorer builds.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median, in points of capacity,
  by lead band (days 1, 2-3, 4-7, 8-14); q05-q95 coverage; the jump H, the root-mean-square step R,
  the corner excess K, and 2K/L of q05, q50, and q95 by knot clock time and lead regime.
---

# Does the smooth re-scale shortwave (SW-R) train as good a solar forecast as production's (SW-P)?

**This page is the plan.** Nothing has been built or fitted. The write-up replaces it after the
fits.

## Question

**The experiment asks whether a solar network keeps its skill when its shortwave input is
smoothed.** Production turns each ECMWF ENS 3-hour or 6-hour mean shortwave into half-hourly values
by scaling the half-hours of every window so that their mean equals the window's mean (SW-P).
Where two neighbouring windows have different scale factors, the half-hourly shortwave jumps at
the window edge, which shows at 12:00 UTC on some days. Experiment 744 built a smooth alternative,
SW-R, a PCHIP curve of the clear-sky index times a PCHIP correction factor that keeps every window
mean. The maintainer asked whether a solar network trained on SW-R loses skill, or steps less, than
one trained on SW-P (the smooth-NWP session asked for it on 2026-12-05).

## Arms

- **SR20 (to fit):** the 18 inputs, rows, folds, refits, network, and 20 epochs of experiment 745's
  arm PM30. Each of the 51 members' shortwave comes from SW-R computed on the member's native
  windows of the same 00 UTC run. Every other field comes from production's
  `_upsample_nwp_to_half_hourly`. Seeds 100 to 119.
- **PM20 (stored, not refitted):** experiment 745's PM30 files for seeds 100 to 119.
- **References (stored):** C30 (held-flat shortwave) and IX30 (experiment 742's smooth arm).

## Standing practices

The experiment follows the standing practices of the `ml-experiment` skill and the smooth-ENS rule:
cleaned data, monthly-style quarterly refits as experiment 745's, saved models and loss histories,
origin-time weather only (each run's inputs read that run alone, checked by a test and by
`check_rows`), smooth interpolation for every field (production's upsampler, plus SW-R for
shortwave), and a per-phase time log. Experiment 745's stored PM30, IX30, and C30 are the controls.
The experiment simulates no data, so it has no synthetic world gallery, and it has no load-shift
events.

## Order of work

1. Plan reviewed (Opus), then committed. 2. Code written; Sonnet code review; fixes; Opus second
review. 3. Smoke test on the real device and files, then fits (about 0.7 GPU-process-hours at
experiment 745's 118 s per seed). 4. Score, charts, review, write-up, prose review, PR.

## Method

To be written with the results.

## Files

To be written with the results.
