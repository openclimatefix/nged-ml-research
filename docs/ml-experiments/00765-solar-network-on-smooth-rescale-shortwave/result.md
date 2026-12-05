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
status: finished
kind: other
date: 2026-12-05
size: >-
  Anything else. (1) Stores private Parquet inputs, forecasts, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) One design: experiment 745's arm PM30
  recipe with only the shortwave input replaced, which is the maintainer's question. (3) Spans code
  from experiments 666, 742, 743, 744, and 745 and production's `ml_core` at the pinned commit. (4)
  Touches no serving path and no degradation rule. (5) Changes no contract. Reviews: an Opus plan
  review, an Opus code review and an Opus second review of the fixed code before the fit, a
  real-environment smoke test, an Opus result review, an audit if a trigger fires, and an Opus
  prose review (the maintainer reserves Sonnet for writing code and write-ups).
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
  the deciding contrast at 20 seeds is taken from experiment 745's own machinery on its stored
  files (PM30 minus C30 restricted to seeds 100 to 119),  computed by `e00765_power.py` on
  2026-12-05 before any SR20 fit: PM20 minus C20 over 434,600 rows has D = -0.0178 and SE =
  0.0112, so a truly unchanged forecast comes out `supported` with probability 0.85, or 0.80 with
  the placebo rule (experiment 745 projected SE 0.0124 at 20 seeds). (3) SW-R
  reproduces each window's native mean to within 1e-3 relative on real ENS runs
  for at least 99% of daylight windows, and its half-hourly shortwave differs from SW-P's most at
  sunrise, sunset, and broken-cloud windows. (4) SR20's own R_edge at q50 in the 3-hourly regime
  is below PM20's own R_edge, and the paired edge mean of SR20 minus PM20 at 12:00 UTC is
  negative; against IX20 the screen passes SR20 in more of the six cells than it passes PM20. PM20
  against IX20 and C20 against IX20 (the positive control, which should fail the 3-hourly cells)
  are screened the same way, so the three arms have equal seed counts. The step screen decides
  nothing. (5) SW-R leaves a few daylight windows whose mean is not restored (the 20-iteration
  cap, or a window whose current mean is zero); the count and the shortwave energy in them are
  reported, and those windows stay as SW-R computed them.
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
  SR20's seeds 100 to 109 against 110 to 119 (two ten-seed served forecasts, each half's seeds
  drawn independently), two-sided 95%; PM20's halves are reported beside it. L is the lower end of
  the two-sided 90% interval, whose upper end is U. Verdict, first match: (b) the placebo
  interval excludes zero: `inconclusive`; (c) L >= M: `refuted`; (d) U >= M: `inconclusive`; (e)
  U < M: `supported`, or `partly supported` when a secondary contrast's lower end reaches its
  scaled margin. The step screen is experiment 745's paired gate and R_edge, H, K, and 2K/L
  statistics, computed for SR20 against PM20 and against IX20 (experiment 745's arm IX30 restricted
  to seeds 100 to 119), with seed terms from 200 random matched splits of the pooled
  twenty-and-twenty seeds (ten of each arm per mix, `default_rng(745)` as in experiment 745), and
  explicit seed subsets 100 to 119 passed to every arm, because the stored arms hold thirty seeds.
  It is a screen, not a rerun of experiment 745's verdict, and no
  verdict rule reads it. Input checks, reported with the scores: SW-R's window means against the
  native means, SW-P rebuilt in `e00744_interp` against production's upsampler on the same runs,
  and an origin-time test (perturbing the native shortwave of other runs leaves a run's SW-R
  unchanged). Arm SR's inputs equal arm PM's file bit for bit in every column except the six that
  depend on shortwave (`ghi_mean`, `ghi_sd`, `pl_mean`, `pl_sd`, `cell_mean`, `cell_sd`), asserted
  in the build. Smoke test: one seed of PM at one refit is refitted with today's code and compared
  with experiment 745's stored quantiles, to show the stored PM30 fits are a valid control. Months
  2026-07 to 2026-10 are fitted and exported but descriptive only. Every number before the final
  scoring is interim. GPU stop line: 1.0 GPU-process-hours.
benchmark: >-
  Arm PM20 (experiment 745's PM30 on seeds 100 to 119), with IX20 (experiment 745's IX30 on seeds
  100 to 119) as the step screen's smooth reference, C30 as its unsmoothed reference, and the
  climatology that experiment 742's scorer builds.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median, in points of capacity,
  by lead band (days 1, 2-3, 4-7, 8-14); q05-q95 coverage; the jump H, the root-mean-square step R,
  the corner excess K, and 2K/L of q05, q50, and q95 by knot clock time and lead regime.
verdict: supported
best_arm: >-
  SR20 (SW-R shortwave), daylight CRPS 3.1004 points of capacity against 3.1003 for PM20 (SW-P),
  difference +0.0001 with a one-sided 95% upper bound of +0.0125, inside the margin of 0.03
headline: >-
  A solar network trained on the smooth re-scale shortwave (SW-R) scored the same as one trained on
  production's per-window-rescale shortwave (SW-P): SR20 minus PM20 in daylight CRPS was +0.0001
  points of capacity, with an upper bound of +0.0125 against a margin of 0.03.
lessons: >-
  SW-R keeps the window means and removes the extra second difference that SW-P has next to 3-hour
  window edges (ratio 0.96 against 1.85). The forecast score did not change. The step screen reads
  mixed: SR20's own step statistic R_edge is below PM20's in all six cells, but the paired gate
  cannot say which arm steps more, its seed-term multiplier of 15.2 makes its floors too wide to
  inform, and two of the three step predictions are contradicted as written.
take_home_message: >-
  Feeding the solar forecast a smoothed shortwave input does not make the forecast worse: across
  the eight headline test months the difference in score was 0.0001 points of capacity, far inside the
  0.03 allowed. The input is visibly smoother at the edges of the weather model's 3-hour windows.
  The paired step screen did not show that the forecast's steps at those edges shrink.
advice:
  - >-
    Use SW-R for the shortwave of any solar network that needs smooth inputs, because it loses no
    daylight CRPS of 0.03 points of capacity or more (headline contrast).
  - >-
    Read a paired step gate only where its seed-term multiplier is small, and print the multiplier
    beside the pass count, because T = 15.2 made every floor of the SR20 against PM20 screen about
    1 to 3 points of capacity (step screen).
  - >-
    Report each arm's own R_edge and 2K/L beside a paired gate, because the paired form cannot say
    which arm has the step (step screen).
production_status: candidate
adopted_in: none
---
 **SR20 loses no daylight skill against PM20.** SR20 is the shipping solar network trained on SW-R,
the smooth re-scale shortwave of experiment 744. PM20 is the same network trained on SW-P,
production's per-window-rescale shortwave. The deciding contrast, SR20 minus PM20 in daylight
continuous ranked probability score (CRPS; lower is better; points of capacity, so 0.03 is 0.03
percentage points of installed capacity), is +0.0001 with a one-sided 95% interval whose upper end
is +0.0125. The margin is 0.03, so the verdict is `supported` (rule e). The forecast steps at the
window edges are a separate, mixed result, described below.

## Question

**The experiment asks whether a solar network keeps its skill when its shortwave input is
smoothed.** Production turns each 3-hour or 6-hour mean of the ECMWF ENS shortwave into half-hourly
values by scaling each window's half-hours to the window's mean (SW-P). SW-P's half-hourly values
can jump at a window edge. Experiment 744 (a smooth interpolation of weather-model fields) built
SW-R, a piecewise cubic Hermite interpolating polynomial (PCHIP) curve of the clear-sky index times
a PCHIP correction factor that keeps every window mean. The experiment trains the same network on
SW-P and on SW-R and compares the scores.

## Result

**SR20 and PM20 score alike, overall and in every lead band.** All contrasts are SR20 minus PM20;
the first row decides, and the other rows decide only between `supported` and `partly supported`.

| Metric (points of capacity) | SR20 | PM20 | SR20 − PM20 | Interval | Level |
|---|---|---|---|---|---|
| Daylight CRPS, overall | 3.1004 | 3.1003 | +0.0001 | upper 0.0125 | one-sided 95% |
| Normalised mean absolute error (MAE) of the median | 11.8934 | 11.8974 | −0.0039 | [−0.1216, +0.1025] | two-sided 99% |
| CRPS, day 1 | | | +0.0009 | [−0.0132, +0.0124] | two-sided 99% |
| CRPS, days 2–3 | | | −0.0006 | [−0.0185, +0.0131] | two-sided 99% |
| CRPS, days 4–7 | | | −0.0038 | [−0.0350, +0.0189] | two-sided 99% |
| CRPS, days 8–14 | | | +0.0025 | [−0.0266, +0.0325] | two-sided 99% |

**The secondary intervals do not reach their scaled margins, and the placebo interval includes
zero.** Every secondary interval's lower end is negative, so none reaches its scaled margin. The
smallest scaled margin is 0.021 (day 1), and the upper end closest to its margin is +0.0325 against
0.0334 (days 8–14). SR20's seeds 100–109 against 110–119 give +0.0206 with a two-sided 95% interval
of [−0.0104, +0.0577], which includes zero, so rule (b) does not apply. SR20 minus all 30 PM30 seeds
is −0.0027 [−0.0235, +0.0169] (two-sided 95%), and PM20 minus C20 (experiment 745's held-flat
shortwave) is −0.0178 [−0.0409, +0.0032] (two-sided 95%), the sign experiment 745 found.

**The pre-registered power was conservative.** The plan took the interval's standard error (SE) from
PM20 minus C20, 0.0112, and put the chance of `supported` for an unchanged forecast at 0.85. The
realised SE is 0.0077, because SR20 and PM20 differ less than PM20 and C20 do, which makes that
chance 0.99.

![Training and stopping loss by epoch, PM20 and SR20, refit of 2026-02-01, seed 100](losses.svg)

## Step screen

**The step screen is a screen, not a rerun of experiment 745's verdict, and decides nothing.** The
screen applies experiment 745's paired gate (the jump H at a window edge, the root-mean-square step
R, and their seed floors; R_edge is a forecast's own root-mean-square step at the edges minus the
same at control times, and 2K/L compares the corner excess K with the lead L) to SR20 against PM20
and against IX20 (experiment 745's smooth arm), with PM20 against IX20 and C20 against IX20 (the
positive control) screened the same way, on seeds 100–119 of every arm.

**Prediction (4) is mixed.**

- SR20's own R_edge at q50 in the 3-hour regime is below PM20's: −0.613 against +1.071. SR20's
  R_edge is below PM20's in all six quantile-and-regime cells, at point values with no interval, so
  the comparison is consistent with the prediction but does not demonstrate it.
- The paired edge mean at 12:00 UTC is negative at q50 in the 3-hour regime: it is +0.197 [+0.108,
  +0.304]. This part is contradicted as written. The q50 6 h (+1.005), q95 3 h (+0.204), and q95 6 h
  (+0.476) values are also positive. The q05 3 h value is +0.011 [−0.025, +0.047] and the q05 6 h
  value is −0.047, and both intervals include zero.
- Against IX20 the screen passes SR20 in more cells than PM20: SR20 passes 0 of 6 and PM20 passes 5
  of 6. This part is contradicted.

**A positive paired R_delta_edge does not mean that SR20 steps more.** The paired statistic is the
signed root of the mean squared difference in step height at the edges, minus the same at control
times. Swapping the two arms leaves the statistic unchanged, so the statistic says the two forecasts
differ at the edges and does not say which has the larger step. SR20 against PM20 reads +0.29 to
+1.02 with intervals that exclude zero, and 5 of 6 cells pass. SR20 against IX20 passes 0 of 6
(R_delta_edge +0.41 to +1.05). The own R_edge values and the shortwave check below are consistent
with SR20 removing steps that PM20 has, but the screen does not prove it.

**The pass counts of the three pairings are not comparable.** The seed-term multiplier T is 3.05 for
SR20 against IX20, 15.2 for SR20 against PM20, and 5.39 for PM20 against IX20. At T = 15.2 most of
the floors for SR20 against PM20 are 0.96 to 3.4 points of capacity, because the near-zero scale of
a signed statistic multiplies into a large floor (the q95 6 h cell, with a scale of about 0.008, has
a floor of only 0.118 and is the one cell that fails). Experiment 745's method, copied unchanged,
strains when two arms are this alike, so the 5-of-6 pass count carries no information. The positive
control behaves as intended: C20 against IX20 passes 0 of 6, with q50 3 h R_edge +6.49 against +0.94
for IX20.

| Arm | q50 3 h R_edge | q50 6 h R_edge | q50 3 h 2K/L |
|---|---|---|---|
| SR20 | −0.613 | −0.614 | 0.28 |
| PM20 | +1.071 | +0.989 | 0.38 |
| IX20 | +0.937 | +1.202 | 0.31 |
| C20 (held-flat shortwave) | +6.488 | +3.709 | 2.52 |

## The input shortwave

**SW-R removes the extra second difference that SW-P has next to a 3-hour window edge.** On 71 real
00 UTC ENS runs of farm D and all 51 members, the mean absolute second difference at the half-hours
next to a 3-hour window edge, divided by the same at half-hours an hour or more from an edge, is
1.85 for SW-P, 0.96 for SW-R, and 1.32 for the clear-sky curve alone.

**Three input checks on farm F, 2025-07-01 to 07-14, all passed.** SW-P rebuilt in `e00744_interp`
equals production's upsampler to 8e-6 W/m² on every daylight row. SW-R keeps window means: none of
the 51,408 daylight (window, member) pairs in the sample has an unrestored window mean. A run's SW-R
is unchanged when the other runs' shortwave is multiplied by 1.7, so it reads only that run's own
windows. Arm SR's input files equal arm PM's bit for bit in every column except the six that depend
on shortwave (`ghi_mean`, `ghi_sd`, `pl_mean`, `pl_sd`, `cell_mean`, `cell_sd`) for all 6 farms,
with the same schema and height.

![Shortwave of one day at farm D, SW-P against SW-R](shortwave_00_day.svg)

![Sunrise, 12:00 UTC, and sunset windows of two members, SW-P against SW-R, broken cloud](shortwave_00_zooms.svg)

![The same view for a second run](shortwave_02_zooms.svg)

![The same view for a third run](shortwave_04_zooms.svg)

![The same view for a fourth run](shortwave_06_zooms.svg)

## Example forecasts

**The forecasts of SR20, PM20, IX20, C20, and experiment 666 are close on every example day.** Each
chart shows one farm-day, labelled by a private farm letter and a season, against observed power
(dotted) and experiment 666's forecast. Each pair is the day and a zoom around 12:00 UTC.

![Farm-day 0](example_00.svg)

![Farm-day 0, zoom at 12:00 UTC](example_00_zoom.svg)

![Farm-day 1](example_01.svg)

![Farm-day 1, zoom at 12:00 UTC](example_01_zoom.svg)

![Farm-day 2](example_02.svg)

![Farm-day 2, zoom at 12:00 UTC](example_02_zoom.svg)

![Farm-day 3](example_03.svg)

![Farm-day 3, zoom at 12:00 UTC](example_03_zoom.svg)

## Checks

- The verdict follows the pre-registered rule: U = 0.0125 < M = 0.03, and the placebo includes zero.
  The cube's served CRPS equals the exported CRPS for every arm.
- The control is valid: today's code refits PM30's seed 100 bit for bit.
- Not done: the median forecast minus the mean forecast per site, a day-ahead and 14-day
  full-horizon forecast chart, and a count of unrestored SW-R windows over all runs and farms (the
  sample count is above). None of these can change the verdict, which rests on a deciding contrast
  of +0.0001.
- Audit triggers: the result contradicts parts of its own prediction (4), the step screen's
  multiplier is unusually large, and the nested arms share a seed numbering. An Opus result review
  found no defect in the verdict, and its step-screen reading is the one above.

## Method

- **Architecture:** experiment 745's PM30 recipe unchanged: the same 18 inputs, network, and 20
  epochs. Only `ghi_mean`, `ghi_sd`, `pl_mean`, `pl_sd`, `cell_mean`, and `cell_sd` change, because
  SW-R replaces SW-P in each member's shortwave.
- **Training regime:** the rows, folds, and quarterly refits of experiment 745; 20 seeds, 100 to
  119; 0.59 GPU-process-hours; 434,600 headline daylight rows from 2025-11-01 to before 2026-07-01.
- **Measurement:** the served forecast is the mean of the seeds' quantiles, sorted, with the night
  clamp. Intervals use 2,000 seed draws and 40,000 resamples of 14-day blocks, centred on the point
  estimate. The step screen uses 200 matched splits of the pooled 20 and 20 seeds.

## Files

- Code: `ml-experiments/00765-solar-network-on-smooth-rescale-shortwave/`. It imports the folders of
  experiments 666, 742, 743, 744, and 745.
- Data: `data/ml-experiments/00765-solar-network-on-smooth-rescale-shortwave/` (private; never
  committed).
