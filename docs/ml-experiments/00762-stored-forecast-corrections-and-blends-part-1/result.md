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
status: planned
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
  -0.06 (-0.15 to +0.01); the fitted weights fall from about 0.5 at day 0 to 0 by day 4; E2 (all
  leads) has an upper bound below +0.02. The placebo A3 (errors that are 14 days stale) gains less
  than half of A1 at lead days 0 to 3. Test 2 (B1): the blend minus the better earlier member at
  series 28, all leads, is -0.04 (-0.12 to +0.03), and the weight on M1-st is at least 0.2 in most
  folds (no collapse), because arm R and the MSA differ in architecture and in lag input. Test 3
  (K1): the cold-night widening lowers pooled six-Primary cold-night CRPS by 0.05 to 0.15 points,
  and K2 (all rows) is within +0.02; the 28-day residual shift (T2) lowers q99 pinball loss as in
  experiment 500. Test 4 (D1): the previous-day blend lowers CRPS at lead days 7 to 13 by 0.02 to
  0.06 at series 28, which may not clear the 0.05 threshold, and the median absolute change of the
  q50 between consecutive issues falls by at least 25%. Any claim can fail. The likeliest failures
  are test 3 (only three walk-forward refits carry cold nights) and test 2 (the weight collapses to
  arm R).
decision_rule: >-
  Six counted contrasts (E1, E2, B1, K1, K2, D1), each a 13-level CRPS difference (arm minus
  control; Primaries use the 11 levels of experiment 754) in points, with a two-sided interval at
  level 1 - 0.05/6 (z = 2.638), a Bonferroni correction for the six counted contrasts. The interval
  is the point plus or minus z times the square root of the fold-block bootstrap data variance (the
  forecast-origin months are the blocks; 20,000 resamples) plus the delete-one-seed jackknife
  variance, as in experiment 761. Everything else is reported and not counted: series 27, each lead
  band, the placebo, the Primaries' second readout, the later stage of test 2, and every
  smoothness measure. Reading of a gain contrast (E1, B1, K1, D1): "gain" if the interval is below
  0 and the point is at most -0.05 (-0.03 for K1, pooled over 6 series), "small gain" if the
  interval is below 0 and the point is above that threshold, "no gain" if the interval contains 0,
  "harm" if it is above 0. Reading of a non-inferiority contrast (E2, K2): non-inferior if the upper
  bound is below +0.02. The threshold is a port cost: each change adds one stored-forecast
  post-processing step to production, which needs a gain that a forecast reader can see, so 0.05
  points at series 28 (about 0.4% of arm R's score of 12.72) and 0.03 pooled over the six Primaries
  (about 1% of 2.84). Test verdicts: a test is `supported` if its gain contrast reads "gain" and its
  non-inferiority contrast (where it has one) holds, and the sign of the same contrast on the sealed
  origins (2026-07 to 2026-10, arm R only) agrees; `partly supported` if the gain reads "small
  gain"; `not supported` if it reads "no gain" or "harm"; `inconclusive` if the sealed block
  disagrees in sign. The experiment's verdict is `supported` if at least three tests are, `partly
  supported` if at least one is supported or partly supported, and `not supported` otherwise. Test 2
  stops with the label "collapsed" if the fitted weight on the MSA is below 0.2 in 5 or more of the
  7 development folds.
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
---

# Four cheap tests on stored forecasts

**We ask whether four small changes to forecasts that are already stored make them score better.**
No neural network is fitted. Each change reads stored forecasts and the readings of earlier days,
fits at most a few numbers on earlier months, and is then scored on later months. This page is the
plan; the results replace it when the analysis finishes.

## Plan

**All four tests share one set of rules.** They follow the missing-tricks review of 2026-12-05
(ideas 2, 7, 10, and 14).

- **Walk-forward only.** Every fitted number for origin month k uses forecasts and readings of
  origin months before k whose valid times precede month k's first origin. Origin month 2025-11 is
  a fit-only warm-up at the GSPs. The correction at an origin uses only readings with a valid time
  at least 3.5 hours before the stored 09:00 UTC origin, the age of the newest lag arm R reads. A
  perturbation check corrupts every reading after the origin and every forecast made after it, and
  must leave the corrected output unchanged.
- **Development and sealed months.** Development origins are 2025-12 to 2026-06 (7 months at the
  GSPs, the months whose valid times experiment 750 scored in its selection). The sealed block is
  origins 2026-07 to 2026-10, stored for arm R only (the MSA stops at 2026-06). The recipe of each
  test is frozen by this plan. The sealed block is scored once, by a script that refuses to run
  unless a marker file holds the hash of the commit that holds the development verdict.
- **Stored inputs.** Arm R: `00750-.../arm_R/work/gsp/seed_preds13/K_LG35_B1/`. MSA: experiment
  756's `seed_preds13/{M0,M1}`, stitched by experiment 761's `stitch` function. Primaries:
  experiment 754's control C, 20 seeds, through experiment 754's loader.
- **Strata defined at the origin.** The stratum of a row is set by what the forecast or the
  calendar says at the origin (the lead, the forecast 2 m temperature, whether the sun is below the
  horizon). The outcome-defined stratum (the reading's temperature) is reported beside it.
- **Smoothness.** Every arm reports the seam excess of the median at 12:00 UTC (experiment 761's
  statistic) and the median absolute change of the q50 between consecutive issues for the same
  valid time. Many example plots sit beside the CRPS tables.

### Test 1 (idea 2): recent-error correction that fades with lead

**The correction shifts all 13 quantiles by w(lead) times the recent error, then sorts them.**

- **A1 shift.** For an origin on day d, s is the mean of reading minus median over the half-hours
  with a valid time in the 72 hours up to the cutoff (05:30 UTC on day d), each taken from the
  forecast whose lead is shortest (lead day 0 of the origin that covers it). It is zero if fewer
  than 48 errors exist.
- **A1 weight.** w(lead) is piecewise linear through five knots at the lead-day centres (12, 36,
  60, 84, and 108 hours) and falls to 0 at 132 hours; the knot values are fitted per series on
  earlier months by least squares of the median error on w times s, bounded to [0, 1].
- **A3 placebo.** The same procedure with a shift taken from the 72 hours that end 14 days before
  the cutoff.
- **Not run.** Experiment 145's weather-matched analog days need the ENS summaries, which no
  stored forecast holds; the idea's second readout on Primary NN v1 is dropped, because Primary NN
  v1 reads power at least 24 hours old, so the recent-error window is unavailable. Test 3's T2
  covers the recent-residual idea at the Primaries.
- **Counted contrasts.** E1: A1 minus arm R, series 28, lead days 0 to 3, threshold 0.05. E2: A1
  minus arm R, series 28, all leads, non-inferior at +0.02.

### Test 2 (idea 7): blend of arm R and the stitched MSA

**The blend averages quantiles, level by level, with a weight per lead band.**

- **Members.** Arm R (10 seeds) and M1-st (experiment 761's M1, 5 seeds, stitched), on the rows
  both cover (8 origin months). No XGBoost forecast is a member.
- **Weights.** Weight w on M1-st per series and per lead band (days 0 to 2, 3 to 6, 7 to 13),
  chosen on a grid in steps of 0.1 to minimise CRPS on earlier months.
- **Counted contrast.** B1: blend minus the member with the lower CRPS on earlier months, series
  28, all leads, threshold 0.05. Reported: the blend minus arm R, and series 27.
- **Second stage.** Experiment 760 (extended folds and arms RL, RG, and RZ) has stored no
  forecasts as of 2026-12-05, so this stage runs with arm R and M1-st only. If experiment 760 has
  merged when the analysis finishes, a clearly labelled second stage adds RL, RG, and RZ.

### Test 3 (idea 10): cold-night tail calibration of Primary NN v1

**The calibration widens the lower bands and shifts the median only on rows the forecast calls a
cold night.** A cold-night row is one where the sun is more than 5 degrees below the horizon and
the ensemble forecast 2 m temperature is at or below its own lowest decile in the fitting rows.

- **P0.** The 20-seed served forecast of experiment 754's control C (11 quantiles).
- **T1.** On cold-night rows, q' = q50 + m + f (q - q50) for quantiles below the median (f is the
  lower-band factor, m the median shift), and unchanged otherwise; f and m minimise CRPS on the cold
  night rows of earlier refits, pooled over the six signed-MW Primaries and, separately, over the
  eight MVA-only Primaries. The factor builds on experiment 747's per-Primary half-width factor.
- **T2.** Experiment 500's rule, pre-registered here: shift every quantile by the median residual
  of the last 28 days of readings (readings at least 24 hours old).
- **Counted contrasts.** K1: T1 minus P0, six signed-MW Primaries, cold-night rows, threshold
  0.03. K2: T1 minus P0, all rows, non-inferior at +0.02. Reported: T2, the eight MVA-only
  Primaries, q01 coverage, and each refit alone.
- **Power caveat.** Only three refits (2026-02, 2026-04, 2026-06) have earlier refits to fit
  on, and the first of them is fitted on one autumn month, so a null result here cannot rule the
  idea out. The held-out refit (2026-08) is reported as a summer sealed readout.

### Test 4 (idea 14): blend with the previous day's forecast

**Each forecast is averaged, quantile by quantile, with the previous origin's forecast for the same
valid time.**

- **Weights.** u(lead day) in {0, 0.1, ..., 0.5} per series, fixed at 0 for lead days 0 to 2,
  chosen to minimise CRPS on earlier months. The first origin of a fold uses the last origin of the
  fold before. The first origin of the data has no previous forecast and keeps u = 0.
- **Counted contrast.** D1: blend minus arm R, series 28, lead days 7 to 13, threshold 0.05.
  Reported: the median absolute change of the q50 between consecutive issues for the same valid
  time (it should fall), M1-st, and series 27.

### Counted contrasts and the interval correction

**Six contrasts are counted: E1, E2, B1, K1, K2, and D1.** The interval level is 1 - 0.05/6. Every
other number is descriptive, and the page labels it so.

### Noise floors

**Each contrast's noise floor is its own interval half-width, and each test reports a second floor
from the data.** E1: the A3 placebo's contrast. B1: the blend of arm R with a copy of arm R of
another seed subset (a blend that cannot add diversity). D1: the same blend of the previous day's
forecast with a forecast shifted by 7 days (a blend that cannot add information). K1: T1 fitted on
warm-season nights.

### Standing practices

- **Followed:** reuse stored predictions; cleaned data (experiment 750's and 754's cleaned
  truth); the D15 and D18 cut; tail and coverage tables; plots of day-ahead and 14-day forecasts;
  origin-time checks; streamed scoring one origin month at a time; a one-line report to the manager
  at the plan commit, the end of the analysis, and the merge.
- **Not applicable:** no model is fitted, so there is no refit cadence, model file, loss-history
  plot, GPU log, or synthetic data.
- **Advice from earlier experiments:** experiment 706 (look-back offsets at the Primaries) gained at
  days 1 and 2 and lost from day 5, which is why test 1's weight is zero from day 5; experiment 747
  found the cold-night shortfall changes from month to month, which is why test 3 fits on earlier
  refits only.
- **Peak memory:** one origin month of one arm is about 42,000 rows by 13 quantiles by 10 seeds
  (under 40 MB), and the Primary refits hold 20 seeds of about 0.5 million rows by 11 quantiles
  (under 1 GB); the run stays under 8 GB, capped at 16 GB.

## Files

- `ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/`: scripts, to be written
  after this plan is reviewed.
- `data/ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/`: per-row scores and
  fitted parameters, written by the scripts and never committed.
