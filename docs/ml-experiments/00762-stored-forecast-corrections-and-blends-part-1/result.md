---
id: "00762"
slug: stored-forecast-corrections-and-blends-part-1
title: >-
  Can four cheap changes to stored forecasts lower their CRPS: a recent-error correction that fades
  with lead, a blend of two neural networks, a cold-night band widening, and a blend with the
  previous day's forecast?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
  - calibration-and-uncertainty
status: done
kind: other
size: >-
  Simple to medium. (1) It stores under 0.2 GB (per-row score tables and fitted parameters). (2) More
  than one design defensibly tests each idea, so the plan fixes one design per test and names the
  others. (3) It adds one CPU script folder, reads stored forecasts, and imports the scoring helpers
  of experiments 750, 754, and 761, whose callers are known. (4) It touches no serving path and no
  degradation rule. (5) It changes no contract. Reviews, set by the maintainer's brief: an Opus
  review of the plan, an Opus review of the code, a smoke run, an Opus review of the results, a
  review of the write-up against the printed report, an Opus prose review, and an audit if a trigger
  fires. Sonnet writes the code and the write-up.
hypothesis: >-
  Four changes to forecasts that are already stored lower the 13-level CRPS (points of effective
  capacity, lower is better) without any new fit of a neural network. Test 1: shifting every
  quantile of the 10-seed arm R forecast at the grid supply points (GSPs) series 28 (Bicker Fen
  132kV) and series 27 (Walpole 132kV) by the mean error of the last 3 days, with a weight that
  falls with lead and is zero from day 5, lowers CRPS at lead days 0 to 3. Test 2: a quantile
  average of arm R and the seam-stitched axial-attention network (MSA, experiment 761's M1-st)
  with weights fitted on earlier months beats the member that was better on earlier months. Test 3:
  widening the lower bands and shifting the median of Primary demand neural net v1 on cold nights,
  with parameters fitted on earlier refits, lowers CRPS on cold nights without raising it on all
  rows. Test 4: averaging each arm R forecast with the previous day's forecast for the same valid
  time lowers CRPS at lead days 7 to 13 and reduces the issue-to-issue jump of the median.
prediction: >-
  Written before any score is read. Test 1 (E1): A1 minus arm R at series 28, lead days 0 to 3, is
  -0.06 (-0.15 to +0.01); the fitted weights fall from about 0.5 at day 0 to 0 by day 5; E2 (lead
  days 4 to 5) has an upper bound below +0.02. A1 gains more than the 97.5th percentile of its
  permutation null. Test 2 (B1): the blend minus the better earlier member at
  series 28, all leads, is -0.04 (-0.12 to +0.03), and the weight on M1-st is at least 0.2 in most
  folds (no collapse), because arm R and the MSA differ in architecture and in lag input. Test 3
  (a pilot, not counted): the cold-night widening lowers pooled six-Primary cold-night CRPS by 0.05
    to 0.15 points and leaves all-row CRPS within +0.02. Test 4 (D1): the previous-day blend
  lowers CRPS at lead days 7 to 13 by 0.02
  to 0.06 at series 28, which may not clear the 0.05 threshold, and the median absolute change of the
  q50 between consecutive issues falls by at least 25%. Any claim can fail. The readings "small
  gain" or "no gain" are the likeliest for E1 and D1, because 10 seeds already remove 0.036 to
  0.046 points of noise (experiment 750). The likeliest failures are test 3 (only
  one refit month carries many cold nights) and test 2 (the weight collapses to arm R).
decision_rule: >-
  Four counted contrasts (E1, E2, B1, D1), each a 13-level CRPS difference (arm minus control) in
  points of effective capacity, with a two-sided interval at level 1 - 0.05/4 (z = 2.498), a
  Bonferroni correction for the four counted contrasts. The interval is the point plus or minus z
  times the square root of the fold-block bootstrap data variance (the forecast-origin months are
  the blocks; 20,000 resamples) plus the delete-one-seed jackknife variance, as in experiment 761.
  With 7 development blocks the bootstrap understates the variance by about 6/7 and the normal
  quantile is optimistic, so the page also reports in how many of the 7 months each contrast is
  negative. Everything else is reported and not counted, including all of test 3 (a pilot), series
  27, each lead band, the placebos and nulls, and the smoothness measures. Reading of a gain
  contrast (E1, B1, D1): "gain" if the interval is below 0 and the point is at most -0.05; "small
  gain" if the interval is below 0 and the point is above -0.05; "no gain" if the interval contains
  0; "harm" if it is above 0. The 0.05 threshold is a port cost: each change adds one
  stored-forecast post-processing step to production, which needs a gain a forecast reader can see
  (about 0.4% of arm R's score of 12.72). Reading of the non-inferiority contrast E2 (A1 minus arm
  R at series 28, lead days 4 to 5, where experiment 706's correction began to lose): non-inferior
  if the upper bound is below +0.02. Test verdicts, first row that applies: (1) `invalid`, the
  perturbation check or a reproduction gate fails; (2) `supported`, the gain contrast reads "gain",
  E2 holds where the test has it, and the sign of the same contrast on the sealed origins (2026-07
  to 2026-10, arm R only) is negative; (3) `partly supported`, the gain contrast reads "gain" or
  "small gain" but the sealed sign is positive, the test has no sealed readout, or E2 fails; (4)
  `not supported`, the contrast reads "no gain" or "harm", or test 2 is labelled "collapsed". A test
  with no sealed readout (test 2, whose MSA stops at 2026-06) tops out at `partly supported`, and
  the page says "supported, unconfirmed, no port". The experiment's verdict is `supported` if
  tests 1 and 4 and test 2 each reach `supported` or "supported, unconfirmed"; `partly supported`
  if at least one of tests 1, 2, and 4 is `supported` or `partly supported`; `not supported`
  otherwise; test 3 never sets it. Test 2 is labelled "collapsed" if every lead-band weight on M1-st
  at series 28 is below 0.2 in 5 or more of the 7 development folds.
benchmark: >-
  Arm R's 10-seed average from experiment 750 (series 28 and 27, 12 origin months 2025-11 to
  2026-10); the 5-seed average of experiment 756's M0 and M1 arms and their seam-stitched versions
  from experiment 761 (8 origin months 2025-11 to 2026-06); and the 20-seed served forecast of
  experiment 754's control C of Primary demand neural net v1 (refits 2025-11, 2026-02, 2026-04,
  2026-06, and the held-out 2026-08). Climatology and BG2 stay as references.
row_set_id: >-
  The scored rows of experiment 750's `avg_all` losses (series 28 and 27, valid times with cleaned
  readings, origin stamped 12:00 UTC) for tests 1 and 4; the rows common to those and to experiment
  761's rows for test 2; experiment 754's headline rows for test 3.
metric: >-
  13-level CRPS in points of effective capacity (11 levels at the Primaries), by lead band 0 to 1,
  1 to 3, 3 to 7, and 7 to 14 days; the normalised mean absolute error of the median forecast; the
  q05 to q95 coverage; the seam excess of the median at 12:00 UTC; the median absolute change of
  the q50 between consecutive issues.
date: 2026-12-05
verdict: inconclusive
best_arm: >-
  None yet: on the development months no counted contrast reads gain.
headline: >-
  Interim: on the 7 development months none of the three GSP contrasts reads gain.
lessons: >-
  Interim, before the sealed block and the Primary pilot are read.
take_home_message: >-
  Interim: averaging stored forecasts with each other or with the previous day's forecast, and
  shifting them by the last days' error, did not lower the error clearly on the development months.
  The final message replaces this one.
advice:
  - >-
    Treat the recent-error correction at series 28 as unproven: a shuffled shift gains as much
    (interim, test 1).
production_status: not-for-production
adopted_in: none
---

**We ask whether four small changes to forecasts that are already stored make them score better.**
No neural network is fitted. Each change reads stored forecasts and the readings of earlier days,
fits at most a few numbers on earlier months, and is then scored on later months. This page is the
plan; the results replace it when the analysis finishes.

## Plan

**All four tests share one set of rules.** They follow the missing-tricks review of 2026-12-05
(ideas 2, 7, 10, and 14). Lead hours and lead days are measured from the 12:00 UTC stamp of the
window, as experiment 750 scores them.

- **Walk-forward only.** Every fitted number for origin month k uses forecasts and readings of
  origin months before k whose valid times precede month k's first origin. Origin month 2025-11 is
  a fit-only warm-up at the GSPs. The correction at an origin uses only readings with a valid time
  at least 3.5 hours before the stored 09:00 UTC origin (the age of the newest lag arm R reads),
  which is 05:30 UTC on the origin day.
- **Perturbation checks.** (a) Corrupting every reading with a valid time after 05:30 UTC on the
  origin day, and every forecast issued after that origin, must leave the corrected forecast of that
  origin unchanged. (b) Corrupting all readings and forecasts with a valid time on or after origin
  month k's first origin must leave every parameter fitted for month k unchanged (the weights, the
  blend weights, u, f, m). (c) The readings are experiment 750's cleaned readings. The cleaning
  sets to missing the half-hours that the upstream `substation_zero` rule flags as exact zeros,
  one half-hour at a time. That rule lives in the production repository and was not audited for
  causality, and the corrections are not repeated with the readings as served; the page lists both
  as caveats.
- **Development and sealed months.** Development origins are 2025-12 to 2026-06 (7 months at the
  GSPs). The sealed block is origins 2026-07 to 2026-10, stored for arm R only (the MSA stops at
  2026-06; origin month 2026-11 is not stored). The recipe of each test is frozen by this plan. In
  the sealed block, the weights, u, and the Primaries' parameters are refitted walk-forward on
  every earlier month, development months and earlier sealed months included, with the same
  procedure. The sealed block is scored once, by a script that refuses to run unless a marker file
  holds the hash of the commit that holds the development verdict. The held-out 2026-08 Primary
  refit sits behind the same marker.
- **Stored inputs.** Arm R: `00750-.../arm_R/work/gsp/seed_preds13/K_LG35_B1/`. MSA: experiment
  756's `seed_preds13/{M0,M1}`, stitched by experiment 761's `stitch` function (its only constant
  is fixed, so stitching leaks nothing). Primaries: experiment 754's control C, through experiment
  754's loader. The arms of experiments 753, 755, and 757 are not run in part 1.
- **Strata.** Strata are set from what is known at the origin: the lead band. The sun-above-
  horizon stratum needs the GSPs' coordinates, which no stored file holds, and the
  sunny-half-hour decile of idea 3 needs the ENS clear-sky index, which no stored forecast holds,
  so part 1 reports neither. Test 3's cold-night stratum is defined from the forecast (below), and the outcome-defined
  stratum (the ERA5 temperature, experiment 754's `cold_nights` slice) is reported beside it.
- **Smoothness.** Every weight changes linearly in lead hours, never in steps at 12:00 UTC: the
  weights of tests 2 and 4 are interpolated between band or lead-day centres. Every arm reports the
  seam excess of the median at 12:00 UTC (experiment 761's statistic) and the median absolute
  change of the q50 between consecutive issues for the same valid time, and the page shows many
  example plots beside the CRPS tables. The fall in the issue-to-issue change under test 4 is a
  result of the averaging itself, and the page presents it so.
- **Plain-terms table.** For every test the page gives the CRPS change, with its interval, at lead
  days 0 to 1, 1 to 3, 3 to 7, and 7 to 14, at each series (or each Primary group).

### Test 1 (idea 2): recent-error correction that fades with lead

**The correction shifts all 13 quantiles by w(lead) times the recent error, then sorts them.**

- **A1 shift.** For an origin on day d, s is the mean of reading minus median over the half-hours
  with a valid time in the 72 hours up to 05:30 UTC on day d, each error taken from the forecast
  whose lead is shortest (lead day 0 of the origin that covers it). It is zero if fewer than 48
  errors exist.
- **A1 weight.** w(lead) is piecewise linear through five knots at the lead-day centres (12, 36,
  60, 84, and 108 hours) and falls to 0 at 132 hours, the middle of lead day 5. The knot values are
  fitted per series on earlier months by bounded least squares of the median error on the hat
  functions times s, bounded to [0, 1].
- **Nulls.** The permutation null applies the fitted w (not refitted) to a shift s that is shuffled
  across the origins of the same month; it is repeated 200 times, and the spread of its CRPS change
  is the data-based noise floor of E1. A1's change must lie beyond the null's 2.5th percentile. A3
  is a staleness readout, not a placebo: the same procedure with a shift from the 72 hours that end
  45 days before the cutoff, where the monthly error correlation is about 0.19 (experiment 748).
- **Not run.** Experiment 145's weather-matched analog days need the ENS summaries, which no stored
  forecast holds. The idea's second readout on Primary NN v1 is not run: each Primary refit stores
  one month of forecasts, so the 72-hour error window is missing at the start of every refit month.
- **Counted contrasts.** E1: A1 minus arm R, series 28, lead days 0 to 3. E2: A1 minus arm R,
  series 28, lead days 4 to 5, non-inferior at +0.02. Series 27 and all leads are reported.

### Test 2 (idea 7): blend of arm R and the stitched MSA

**The blend averages quantiles, level by level, with a weight per lead band.**

- **Members.** Arm R (10 seeds) and M1-st (experiment 761's M1, 5 seeds, stitched), on the rows
  both cover (8 origin months). No XGBoost forecast is a member.
- **Weights.** Weight w on M1-st per series and per lead band (days 0 to 2, 3 to 6, 7 to 13),
  chosen on a grid in steps of 0.1 to minimise CRPS on earlier months, and interpolated linearly in
  lead hours between the band centres.
- **Better member.** For a fold, the member with the lower all-lead CRPS at that series on the
  earlier months.
- **Jackknife.** Delete one seed from arm R (10 deletions) and one from M1-st (5 deletions), refit
  the weights each time, and add the two variances.
- **Counted contrast.** B1: blend minus the better member, series 28, all leads. Reported: the
  blend minus arm R, and series 27.
- **Noise floor.** The blend of arm R's seeds 0 to 4 with its seeds 5 to 9 on the same weight grid,
  minus the better half: what averaging two equal members gives.
- **Second stage.** Experiment 760 (extended folds and arms RL, RG, and RZ) has stored no
  forecasts as of 2026-12-05, so this stage runs with arm R and M1-st only. If experiment 760 has
  merged when the analysis finishes, a clearly labelled second stage adds RL, RG, and RZ.

### Test 3 (idea 10): cold-night tail calibration of Primary NN v1 (a pilot, not counted)

**The calibration shifts the median and widens the lower bands on rows the forecast calls a cold
night.** Experiment 754 stores one month of forecasts per refit (2025-11, 2026-02, 2026-04, and
2026-06, and the held-out 2026-08), so the cold nights sit almost entirely in the 2026-02 refit,
which has only the 2025-11 refit to fit on. The test therefore has too few months for an interval
that means anything, and is a pilot.

- **Stratum.** A row is a cold night if the sun is more than 5 degrees below the horizon and the
  ensemble-mean forecast 2 m temperature that the network read at its origin is at or below 3 degrees
  Celsius (the temperature threshold of experiment 754's `cold_nights` slice, applied to the
  forecast). The weight of the adjustment ramps from 0 at 5 degrees to 1 at 3 degrees, so the
  forecast has no step at the edge of the stratum. The code review confirms that the forecast
  temperature is stored in experiment 754's input frames; if it is not, the page uses the
  outcome-defined slice and says so.
- **P0.** The 20-seed served forecast of experiment 754's control C (11 quantiles) at the six
  signed-MW Primaries and, separately, the eight MVA-only Primaries (the short-history D15 and D18
  cut as in experiment 754).
- **T1.** On cold-night rows, every quantile moves by m, then each quantile below the shifted median
  is pulled away from it by the factor f, then the quantiles are sorted. The pair (f, m) minimises
  CRPS on the cold-night rows of earlier refits, per group. The factor builds on experiment 747's
  per-Primary half-width factor.
- **T2.** Experiment 500's rule, computed only where the stored forecasts of the same refit month
  supply a residual: shift every quantile by the median residual of the readings (at least 24 hours
  old) over the last 28 days, using as many days as the refit month holds, from day 4.
- **Readouts, all uncounted.** K1: T1 minus P0, six signed-MW Primaries, cold-night rows. K2: T1
  minus P0, all rows. The same for the eight; T2; q01 coverage on cold nights; each refit alone;
  intervals from 7-day origin blocks inside each refit, as experiment 754 uses; and a
  leave-one-refit-out cross-fit, labelled as not walk-forward, to show how large the effect could
  be.

### Test 4 (idea 14): blend with the previous day's forecast

**Each forecast is averaged, quantile by quantile, with the previous origin's forecast for the same
valid time.**

- **Weights.** u(lead day) in {0, 0.1, ..., 0.5} per series, fixed at 0 for lead days 0 to 2, chosen
  to minimise CRPS on earlier months, and interpolated linearly in lead hours between lead-day
  centres. The first origin of a fold uses the last origin of the fold before. The first origin of
  the data has no previous forecast and keeps u = 0. The previous origin's forecast ends at 00:00
  UTC fourteen days later, so the rows after that time have no partner and are excluded from D1 and
  from the fit; the page says how many rows that is.
- **Counted contrast.** D1: blend minus arm R, series 28, lead days 7 to 13, on the rows both
  forecasts cover.
- **Noise floor.** The seed-split blend of arm R (seeds 0 to 4 with seeds 5 to 9) minus the better
  half, which is what averaging alone gives.
- **Reported.** The median absolute change of the q50 between consecutive issues for the same
  valid time, M1-st, and series 27.

### Counted contrasts and the interval correction

**Four contrasts are counted: E1, E2, B1, and D1.** The interval level is 1 - 0.05/4. Every other
number is descriptive, and the page labels it so.

### Standing practices

- **Followed:** reuse stored predictions; cleaned data (experiment 750's and 754's cleaned
  truth); the D15 and D18 cut; tail and coverage tables; plots of day-ahead and 14-day forecasts;
  origin-time checks; streamed scoring one origin month at a time; a one-line report to the manager
  at the plan commit, the end of the analysis, and the merge.
- **Not applicable:** no model is fitted, so there is no refit cadence, model file, loss-history
  plot, GPU log, or synthetic data.
- **Advice from earlier experiments:** experiment 706 (look-back offsets at the Primaries) gained at
  days 1 and 2 and lost from day 5, which is why test 1's weight falls to zero by day 5 and E2 reads
  days 4 to 5; experiment 747 found the cold-night shortfall changes from month to month, which is
  why test 3 fits on earlier refits only.
- **Peak memory:** one origin month of one arm is about 42,000 rows by 13 quantiles by 10 seeds
  (under 40 MB), and the Primary refits hold 20 seeds of about 0.5 million rows by 11 quantiles
  (under 1 GB); the run stays under 8 GB, capped at 16 GB.

## Development result (interim, written before the sealed block is scored)

**On the 7 development months (origins 2025-12 to 2026-06), none of the three GSP contrasts reads
"gain", and E2 is not non-inferior.** Every number below is interim until the sealed block and the
reviews are done. Points of effective capacity; negative is better; interval level 1 - 0.05/4.

| Contrast | Point | Interval | Months negative (of 7) | Reading |
|---|---|---|---|---|
| E1: A1 minus arm R, series 28, days 0 to 3 | -0.199 | -0.793 to +0.396 | 4 | no gain |
| E2: A1 minus arm R, series 28, days 4 to 5 | -0.078 | -0.338 to +0.183 | 4 | not non-inferior |
| B1: blend minus better member, series 28, all leads | -0.088 | -0.248 to +0.072 | 5 | no gain |
| D1: previous-day blend minus R, series 28, days 7 to 13 | -0.025 | -0.122 to +0.072 | 5 | no gain |

- **Test 1.** At series 28 the shuffled-shift null gains as much as A1 (null mean -0.199, A1 -0.199),
  so the gain at series 28 comes from the month's level offset, not from the last days' error. At
  series 27 A1's change (-0.151) lies beyond the null's 97.5th percentile (+0.054).
- **Test 2.** The weight on the stitched MSA did not collapse (it was below 0.2 in 0 of 7 folds).
- **Test 4.** The seed-split averaging floor at series 28 is +0.003 (the interval contains 0).

The sealed block (origins 2026-07 to 2026-10, arm R only) is scored next, and the full results
replace this section.

## Files

- `ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/`: scripts, to be written
  after this plan is reviewed.
- `data/ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/`: per-row scores and
  fitted parameters, written by the scripts and never committed.
