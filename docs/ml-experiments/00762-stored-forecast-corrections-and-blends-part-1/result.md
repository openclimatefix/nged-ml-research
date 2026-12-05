---
id: "00762"
slug: stored-forecast-corrections-and-blends-part-1
title: >-
  Do four changes to stored forecasts lower their continuous ranked probability score (CRPS) without
  retraining any neural network?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
  - calibration-and-uncertainty
status: finished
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
verdict: not supported
best_arm: >-
  None: no counted contrast reads gain. The previous-day blend at series 28, lead days 7 to 13 (D1,
  -0.025, interval -0.122 to +0.072; sealed -0.102) is the one to re-test.
headline: >-
  At the grid supply point series 28 (Bicker Fen 132kV), the recent-error shift (E1, lead days 0 to
  3) changes CRPS by -0.199 (-0.793 to +0.396) against arm R, the production neural network averaged
  over 10 seeds. At lead days 4 to 5 the shift (E2) changes it by -0.078 (-0.338 to +0.183), which
  fails non-inferiority, and by +0.482 on the sealed months. The blend of arm R with the stitched
  axial-attention neural network (B1) changes CRPS by -0.088 (-0.248 to +0.072) against the better
  earlier member. The previous-day blend (D1, lead days 7 to 13) changes CRPS by -0.025 (-0.122 to
  +0.072) on development and by -0.102 on the sealed months. The cold-night pilot changes CRPS by
  -0.005 at the six Primaries that meter signed megawatts and by +0.331 at the eight that meter
  apparent power only, on forecast-cold nights. The verdict is not supported for tests 1, 2, and 4.
lessons: >-
  The shuffled-shift null contains later readings, so it is not a causal noise floor. A causal
  28-day level shift did not reach the month-level gain: it changes CRPS by -0.060 on development
  and by +0.125 on the sealed months. The fitted shift weights at series
  28 do not fade with lead, so the forced fall to 0 at day 5 sits inside E2. B1 lowers CRPS but
  raises the median's error (27.60 against 27.53), because the two members' median errors correlate
  at 0.96. D1 is negative in 9 of 11 months but flips sign on development without 2026-01. Every
  walk-forward fit of the cold-night adjustment (T1) kept the widening factor at 1.00, so T1 was a
  shift of the quantiles: +1.36 to +2.98 points at the 2026-02 refit, and 0.92 to 1.34 at the later
  refits. The held-out 2026-08 refit has no cold nights, so T1 changed nothing there.
take_home_message: >-
  None of four changes to stored forecasts made them clearly better. Shifting a forecast by the
  last 3 days' error made it worse at lead days 4 to 5 on the sealed months, and averaging two
  neural networks did not lower CRPS by more than its interval. Averaging with the previous day's
  forecast is the one change worth re-testing at lead days 7 to 13, and a cold-night shift fitted on
  one earlier month raised the error at the eight Primaries whose meters report apparent power only.
advice:
  - >-
    Do not port a recent-error shift that fades to zero at day 5 for series 28: E1 is -0.199
    (-0.793 to +0.396) and E2 is +0.482 on the sealed months (Verdict, test 1). Series 27, which
    the verdict does not count, looked favourable: days 1 to 3 change CRPS by -0.095, the interval
    excludes zero, the change is negative in 7 of 7 development months, it beats its null, and it is
    negative in 4 of 4 sealed months in every band.
  - >-
    Compare a recent-error correction with a shuffled-shift null built only from past readings,
    because shuffling within a month lets early origins use later readings (Checks, audit
    finding 1).
  - >-
    Do not average arm R with the stitched axial-attention neural network for series 28: B1 is -0.088
    (-0.248 to +0.072) and the median error rises from 27.53 to 27.60 (Checks, B1).
  - >-
    Re-test the previous-day blend (D1) at lead days 7 to 13 on origin months not used here, with the
    interval and threshold fixed first: D1 is -0.025 on development and -0.102 on the sealed months
    (Verdict, test 4).
  - >-
    Do not fit a cold-night median shift (T1) on one earlier refit for the eight Primaries that meter
    apparent power only: T1 is +0.331 on forecast-cold nights, and the fitted widening factor stayed
    at 1.00 (Primary pilot readout).
  - >-
    Expect the stitched axial-attention neural network's own seam excess (the median's jump where
    one day's forecast window joins the next, beyond the neighbouring half-hours) to stay above 0.2
    points at series 28 (0.37 against -0.06 for arm R). The blend's seam excess (0.20) depends on its
    weight on that neural network (Checks, seam).
production_status: not-for-production
adopted_in: none
---

**We asked whether four changes to forecasts that are already stored lower their continuous ranked
probability score (CRPS, where lower is better), without retraining any neural network.** The
forecasts come from two grid supply points (substations where the electricity transmission network
feeds the distribution network of NGED, National Grid Electricity Distribution) and from 14 Primary
substations (substations that feed local distribution feeders). Each change reads the stored
forecasts and the readings of earlier days, fits at most a few numbers on earlier months, and is
then scored on later months. The four changes are:

1. Test 1: shift the forecast by the mean error of the last 3 days, with a weight that falls with
   lead time.
2. Test 2: average two neural networks.
3. Test 3: widen the lower bands and shift the median on cold nights. This pilot counts towards no
   verdict.
4. Test 4: average each forecast with the previous day's forecast for the same valid time.

Three of the changes apply at the two grid supply points. The cold-night change applies at the 14
Primary substations: six meter signed real power (megawatts, "signed-MW"), and eight meter apparent
power only (megavolt-amperes, "MVA-only"). **None of the three tests that set the verdict (changes
1, 2, and 4) showed a clear gain.** The previous-day blend looked best on the four sealed months
(forecast origins 2026-07 to 2026-10, held back until the development verdict was written), which is
a reason to re-test it and not to adopt it.

**None of the four changes made the stored forecasts clearly better.** The shift by the recent error
made the forecast worse at lead days 4 to 5 on the sealed months (+0.482). Averaging with the
previous day's forecast is the one change worth re-testing at lead days 7 to 13. The pilot suggests
that a cold-night shift fitted on one earlier month raises the error at the eight MVA-only
Primaries. The verdict is `not supported`.

## Verdict

**The experiment verdict is `not supported`, because tests 1, 2, and 4 each read `not supported`
under the rule frozen in the plan.** Test 3 is an uncounted pilot and never sets the verdict.

**Arm R's own scores set the scale.** Arm R is the grid supply point neural network that production
serves, here averaged over 10 seeds (an average of 10 copies of the neural network, each trained
from a different random seed). Production serves a 2-seed average of this neural network, and the
10-seed average is the control of every contrast in this experiment. On the 7 development origin
months, arm R scores 12.41 at series 28 and 10.77 at series 27 over all leads. The 12.72 in the
decision rule is a different figure: it is the 10-seed score of experiment 750 over 12 origin months
at series 28. A gain of 0.05 points is about 0.4% of either score. The decision rule sets 0.05
points as the gain a change must show before it is worth porting to production. BG2 (the five-model
blend that is the best-guess Primary demand forecast) and climatology were not rescored here.

**Terms used in the table.** A1 is arm R with the recent-error shift of test 1. The stitched
axial-attention neural network is experiment 761's M1-st (an axial-attention neural network whose
daily forecast windows are stitched at 12:00 UTC). The "better earlier member" of test 2 is
whichever of arm R and the stitched axial-attention neural network had the lower CRPS on the months
before the month scored. Differences are in points of effective capacity (1 point is 1% of the
series' effective capacity, 170.9 MW at series 28 and 384.3 MW at series 27), a negative difference
is an improvement, and a difference is the 13-level CRPS of the changed forecast minus that of the
control. The four counted contrasts use series 28 (Bicker Fen 132kV), on the 7 development origin
months 2025-12 to 2026-06, with the interval at level 1 - 0.05/4 (z = 2.498).

| Contrast (series 28) | Point | Interval | Months negative (of 7) | Reading |
|---|---|---|---|---|
| E1: recent-error shift (A1) minus arm R, days 0 to 3 | -0.199 | -0.793 to +0.396 | 4 | no gain |
| E2: A1 minus arm R, days 4 to 5 | -0.078 | -0.338 to +0.183 | 4 | fails non-inferiority (upper bound above +0.02) |
| B1: blend of arm R and the stitched axial-attention neural network minus the better earlier member, all leads | -0.088 | -0.248 to +0.072 | 5 | no gain |
| D1: previous-day blend minus arm R, days 7 to 13 | -0.025 | -0.122 to +0.072 | 5 | no gain |

- **Test 1 (recent-error shift): `not supported`.** E1 reads no gain, and E2 fails non-inferiority.
  On the sealed months (origins 2026-07 to 2026-10, arm R only) E1 is -0.008, and E2 is +0.482, worse
  in all four sealed months. [Experiment
  706](../00706-inference-time-level-tracking-part-1-look-back-offsets-by-driver-on-stored-forecasts/result.md)
  (look-back offsets on stored forecasts) also lost from day 5, and the sealed result matches that
  loss. The fitted weights at series 28 stay high to day 4.5 and are then forced to 0. The weights
  fitted on development over-correct days 4 to 5 on the sealed months.
- **Test 2 (blend of two neural networks): `not supported`.** B1 reads no gain. The weight on the
  stitched axial-attention neural network did not collapse: in none of the 7 folds were all of its
  band weights below 0.2. The stitched neural network has no sealed months, because it stops at
  2026-06, so test 2 could not exceed `partly supported` in any case.
- **Test 4 (previous-day blend): `not supported`.** D1 reads no gain on development. On the sealed
  months D1 is -0.102 and negative in all four months, so 9 of the 11 months scored are negative.
  Dropping 2026-01 turns the development point to +0.004 (audit finding 6). The sealed result is a
  reason to re-test, and it does not change the verdict.
- **Test 3 (cold-night calibration of the Primaries): pilot, uncounted.** See the [Primary pilot
  readout](#primary-pilot-readout).

## Results in plain terms

**Only 3 of the 24 development cells exclude zero, and all three are at series 27.** Each cell is a
test, a series, and a lead band. The lead bands are half-open: days 0 to 1 means [0, 1) days, and
days 7 to 14 means lead days 7 to 13. The first table lists the change in CRPS by lead band, with its
98.75% interval. The second table lists the sealed months, with the number of the four sealed months
in which the change is negative in brackets. The sealed block has no interval and no test 2 values.

| Contrast | Series | Days 0 to 1 | Days 1 to 3 | Days 3 to 7 | Days 7 to 14 |
|---|---|---|---|---|---|
| Test 1: recent-error shift minus arm R | 28 | -0.158 (-0.74 to +0.42) | -0.215 (-0.90 to +0.47) | -0.091 (-0.33 to +0.15) | 0 (by construction) |
| Test 1: recent-error shift minus arm R | 27 | -0.399 (-0.94 to +0.14) | -0.095 (-0.19 to -0.003) | -0.003 (-0.013 to +0.006) | 0 (by construction) |
| Test 2: blend minus the better earlier member | 28 | -0.101 (-0.27 to +0.06) | -0.069 (-0.18 to +0.04) | -0.035 (-0.12 to +0.05) | -0.122 (-0.38 to +0.14) |
| Test 2: blend minus the better earlier member | 27 | -0.315 (-0.82 to +0.19) | -0.451 (-0.96 to +0.06) | -0.430 (-0.76 to -0.10) | -0.370 (-0.72 to -0.02) |
| Test 4: previous-day blend minus arm R | 28 | 0 (by construction) | -0.001 (-0.003 to +0.002) | +0.004 (-0.02 to +0.03) | -0.025 (-0.12 to +0.07) |
| Test 4: previous-day blend minus arm R | 27 | 0 (by construction) | +0.001 (-0.002 to +0.004) | +0.004 (-0.04 to +0.05) | -0.023 (-0.06 to +0.01) |

**Sealed months, arm R only.**

| Contrast | Series | Days 0 to 1 | Days 1 to 3 | Days 3 to 7 | Days 7 to 14 | All leads |
|---|---|---|---|---|---|---|
| Test 1: recent-error shift minus arm R | 28 | -0.553 [3 of 4] | +0.044 [2 of 4] | +0.349 [1 of 4] | 0 (by construction) | +0.068 [1 of 4] |
| Test 1: recent-error shift minus arm R | 27 | -0.365 [4 of 4] | -0.219 [4 of 4] | -0.028 [4 of 4] | 0 (by construction) | -0.067 [4 of 4] |
| Test 4: previous-day blend minus arm R | 28 | 0 (by construction) | -0.002 [4 of 4] | -0.033 [4 of 4] | -0.102 [4 of 4] | -0.059 [4 of 4] |
| Test 4: previous-day blend minus arm R | 27 | 0 (by construction) | 0.000 [0 of 4] | +0.001 [3 of 4] | +0.019 [3 of 4] | +0.009 [3 of 4] |

## Figures

![Change in CRPS by lead band for the three counted tests, with the sealed block as diamonds](crps_change_by_lead_band.svg)

**Figure 1: the intervals include zero almost everywhere.** The intervals exclude zero in only 3 of
24 cells, all at series 27. At series 28 the sealed block reverses the sign of test 1 at lead days 3
to 7 (+0.349).

![Fitted weights of the recent-error shift by lead, and the shift of each origin](a1_weights_and_shift.svg)

**Figure 2: the fitted weights at series 28 do not fade with lead.** The weights rise to 0.80 to
1.00 at 108 hours before the plan forces them to 0 at 132 hours. E2 fails non-inferiority because its
interval is wide: the point is -0.078 and the upper bound is +0.183. The audit ties the forced fall
from about 0.85 to 0 at 132 hours to the over-correction of lead days 4 to 5 on the sealed months
(audit finding 2).

![Shuffled-shift null against the recent-error shift](a1_permutation_null.svg)

**Figure 3: at series 28 the shift lowers CRPS no more than a random reassignment of the month's
shifts.** The shift's change of -0.199 equals the null's mean of -0.199 (2.5th to 97.5th percentile
-0.275 to -0.122). At series 27 the shift's change of -0.151 lies below the null's 2.5th percentile
of -0.113 (null mean -0.021).

![Weight on the stitched axial-attention neural network by origin month and lead band](blend_weight_on_msa.svg)

**Figure 4: in most months and lead bands, the blend gives the stitched axial-attention neural
network most of the weight.** The largest weight in a fold is 1.0 in 3 folds and 0.8 in the other 4,
so test 2 is not labelled collapsed.

![Weight on the previous day's forecast by lead day and origin month](previous_day_weight_u.svg)

**Figure 5: the fitted weight on the previous day's forecast changes from month to month.** Lead
days 0 to 2 are fixed at 0, as the plan states.

![Seam excess and issue-to-issue change of the median](smoothness.svg)

**Figure 6: stitching leaves the axial-attention neural network's seam higher than arm R's.** The
seam is the median's jump at 12:00 UTC, where one day's forecast window joins the next. The seam
excess is that jump minus the average change of the half-hours just before and after it (experiment
761's definition). The seam excess is 0.37 for the stitched neural network at series 28 against -0.06
for arm R on the common rows. The previous-day blend lowers the median absolute change of the q50
(the 50% quantile, which is the median) between consecutive issues. The averaging itself produces
that fall.

### Cold-night figures for the Primaries

![CRPS change on cold nights at the six and eight Primaries](primary_cold_night_crps.svg)

**Figure 7: the cold-night shift helps the six signed-MW Primaries a little on ERA5-cold nights and
hurts the eight MVA-only Primaries on forecast-cold nights.** The change is -0.107 at the six on
ERA5-cold nights and +0.331 at the eight on forecast-cold nights (pooled over the three refits).
Forecast-cold and ERA5-cold nights are defined in the [Primary pilot
readout](#primary-pilot-readout).

![Share of readings below the q01 forecast on cold nights](primary_cold_night_q01.svg)

**Figure 8: at the eight Primaries the shift raises the share of readings below q01 from 0.9% to
3.8% on forecast-cold nights.** The q01 is the 1% quantile of the forecast. At the six the share
rises from 0.2% to 0.7%, against a nominal 1%.

### Example forecasts

**The example forecasts show each arm against the readings, for five origins at each series.** Each
origin has a day-ahead and a 14-day plot. The origins are the largest positive shift, the largest
negative shift, a winter day, a calm day, and a summer day.

- Series 28: [2025-12-27, largest negative
  shift](example_s28_2025-12-27_largest_negative_shift_day_ahead.svg),
  [14-day](example_s28_2025-12-27_largest_negative_shift_14_day.svg); [2026-01-08, largest positive
  shift](example_s28_2026-01-08_largest_positive_shift_day_ahead.svg),
  [14-day](example_s28_2026-01-08_largest_positive_shift_14_day.svg); [2026-01-14,
  winter](example_s28_2026-01-14_winter_day_ahead.svg),
  [14-day](example_s28_2026-01-14_winter_14_day.svg); [2026-02-18,
  calm](example_s28_2026-02-18_calm_day_ahead.svg),
  [14-day](example_s28_2026-02-18_calm_14_day.svg); [2026-06-10,
  summer](example_s28_2026-06-10_summer_day_ahead.svg),
  [14-day](example_s28_2026-06-10_summer_14_day.svg).
- Series 27: [2026-01-01, largest positive
  shift](example_s27_2026-01-01_largest_positive_shift_day_ahead.svg),
  [14-day](example_s27_2026-01-01_largest_positive_shift_14_day.svg); [2026-01-14,
  winter](example_s27_2026-01-14_winter_day_ahead.svg),
  [14-day](example_s27_2026-01-14_winter_14_day.svg); [2026-02-02,
  calm](example_s27_2026-02-02_calm_day_ahead.svg),
  [14-day](example_s27_2026-02-02_calm_14_day.svg); [2026-02-10, largest negative
  shift](example_s27_2026-02-10_largest_negative_shift_day_ahead.svg),
  [14-day](example_s27_2026-02-10_largest_negative_shift_14_day.svg); [2026-06-10,
  summer](example_s27_2026-06-10_summer_day_ahead.svg),
  [14-day](example_s27_2026-06-10_summer_14_day.svg).
- Primaries, cold nights: [example 1](primary_cold_night_example_1.svg), [example
  2](primary_cold_night_example_2.svg), [example 3](primary_cold_night_example_3.svg).

![Series 28, 2026-01-14, day-ahead forecast](example_s28_2026-01-14_winter_day_ahead.svg)

![Series 28, 2026-01-14, 14-day forecast](example_s28_2026-01-14_winter_14_day.svg)

## Primary pilot readout

**T1 lowers cold-night CRPS by 0.005 at the six signed-MW Primaries, within its interval of zero,
and raises it by 0.331 at the eight MVA-only Primaries. T2 lowers it by 0.249 at the six and leaves
it unchanged at the eight (+0.019).** The pilot compares T1 (a shift of the quantiles on cold
nights) and T2 (a shift by the median residual of the last 28 days) with P0, the 20-seed served
forecast of Primary demand neural net v1, in points of effective capacity over 11 quantile levels.
Forecast-cold rows are night-time rows where the ensemble-mean forecast temperature (the ENS, the
ensemble forecast of the European Centre for Medium-Range Weather Forecasts, ECMWF) gives a full
cold-night weight. ERA5-cold rows are the rows of experiment 754's cold-night slice, which picks
them by the ERA5 temperature at the valid time (ERA5 is the reanalysis of observed weather from
ECMWF). The refits are 2026-02, 2026-04, and 2026-06, pooled. The intervals are 95% intervals from
7-day origin blocks.

| Variant minus P0, rows | Group | Days 0 to 1 | Days 1 to 3 | Days 3 to 7 | Days 7 to 14 |
|---|---|---|---|---|---|
| T1, forecast-cold nights | six | -0.058 (-0.18 to -0.01) | -0.068 (-0.17 to +0.01) | -0.012 (-0.05 to +0.09) | +0.020 (0.00 to +0.13) |
| T1, forecast-cold nights | eight | +0.144 (-0.53 to +0.35) | +0.172 (-0.57 to +0.36) | +0.364 (+0.29 to +0.76) | +0.370 (+0.34 to +0.48) |
| T1, ERA5-cold nights | six | -0.058 (-0.08 to -0.03) | -0.076 (-0.13 to -0.03) | -0.084 (-0.11 to +0.03) | -0.139 (-0.22 to 0.00) |
| T1, ERA5-cold nights | eight | +0.101 (-0.09 to +0.30) | +0.083 (-0.19 to +0.35) | +0.121 (+0.04 to +0.74) | -0.054 (-0.20 to 0.00) |
| T1, all rows | six | -0.005 (-0.01 to 0.00) | -0.007 (-0.01 to 0.00) | -0.004 (-0.01 to 0.00) | +0.006 (0.00 to +0.01) |
| T1, all rows | eight | -0.001 (-0.01 to +0.01) | -0.002 (-0.01 to +0.01) | +0.006 (0.00 to +0.01) | +0.026 (+0.01 to +0.05) |
| T2, forecast-cold nights | six | -0.365 (-0.49 to -0.10) | -0.388 (-0.52 to -0.19) | -0.369 (-0.42 to -0.26) | -0.138 (-0.16 to +0.14) |
| T2, forecast-cold nights | eight | -0.205 (-2.35 to -0.11) | -0.086 (-1.32 to -0.05) | +0.002 (-0.07 to +0.26) | +0.082 (+0.02 to +0.31) |
| T2, ERA5-cold nights | six | -0.328 (-0.55 to -0.03) | -0.297 (-0.38 to -0.01) | -0.362 (-0.45 to -0.02) | -0.218 (-0.52 to +0.16) |
| T2, ERA5-cold nights | eight | -0.054 (-0.13 to +0.05) | -0.047 (-0.14 to +0.05) | -0.071 (-0.12 to +0.20) | -0.127 (-0.59 to -0.03) |
| T2, all rows | six | -0.095 (-0.19 to -0.01) | -0.052 (-0.15 to +0.04) | -0.002 (-0.09 to +0.09) | +0.108 (+0.02 to +0.20) |
| T2, all rows | eight | -0.110 (-0.17 to -0.06) | -0.055 (-0.14 to +0.01) | +0.050 (-0.03 to +0.13) | +0.154 (+0.05 to +0.26) |

**T1 found no gain at the six and a loss at the eight on forecast-cold nights.** T1 is -0.005
(-0.040 to +0.006, 12,602 rows) at the six and +0.331 (+0.231 to +0.351, 12,360 rows) at the eight.
On the ERA5-cold slice T1 is -0.107 (-0.125 to -0.045) at the six and +0.028 (-0.003 to +0.048) at
the eight. The fitted widening factor stayed at 1.00 in every walk-forward fit. That is the lower
end of its search range of 1.0 to 2.5. T1 was therefore a shift of the quantiles: +1.36 points at
the six and +2.98 at the eight at the 2026-02 refit, which was fitted on the 2025-11 refit alone,
and 0.92 to 1.34 points at the later refits. The pilot cannot say whether a widening helps.

**T2 gains at the six and does not change the CRPS at the eight, but raises the all-rows CRPS at
the eight.** T2 is -0.249 (-0.316 to -0.168) at the six on forecast-cold nights and +0.019 (-0.009
to +0.051) at the eight. The all-rows CRPS at the eight rises by +0.072 (+0.008 to +0.140).

## Checks

- **Median forecast minus mean forecast, per site: not available.** The stored forecasts hold
  quantiles only, with no mean, so the check cannot be computed.

**The median's error moves the same way as the CRPS in every contrast except B1.** The table gives
the normalised mean absolute error of the median, in points of effective capacity, at series 28 on
the rows of each contrast.

| Contrast | Changed forecast | Control | Direction agrees with CRPS |
|---|---|---|---|
| E1, days 0 to 3 | 19.94 | 21.02 | yes |
| E2, days 4 to 5 | 26.15 | 26.66 | yes |
| B1, all leads | 27.60 | 27.53 (the better member) | no |
| D1, days 7 to 13 | 32.36 | 32.38 | yes |
| E1, sealed | 21.61 | 21.84 | yes |
| E2, sealed | 24.48 | 23.61 | yes |

- **B1 is the one contrast where the two scores disagree (trigger 3).** B1 lowers the CRPS by 0.088
  but raises the median's error from 27.53 to 27.60. The better member is the stitched
  axial-attention neural network in all 7 folds, so B1 is the blend minus that neural network. The
  blend gains at q01 to q20 and q65 to q99 and loses at q35 and q50. The two members' median errors
  correlate at 0.96, so mixing in arm R pulls the median toward arm R's bias with almost no
  cancellation. One weight per band is fitted on all 13 levels, of which the median is one.
- **Audit triggers.** The plan names triggers that start an independent audit. Trigger 3 is a
  disagreement between the CRPS and the median's error, and it fired for B1. Trigger 2 is a sealed
  result that contradicts the plan's prediction, and it is also met by E2. The audit is the private
  file `data/ml-experiments/briefs/audit_762_stored_forecast_tests.md`. It reproduced all four
  development points and the three sealed points from the raw stored forecasts with independent
  code, and it confirmed the three verdicts. The audit's nine findings, as facts about the result:
    1. The shuffled-shift null is not a causal noise floor, because shuffling within a month gives
       early origins shifts built from later readings. At series 28 the timing of the recent error
       added nothing over random reassignment within the month, and the page does not say the gain
       comes from the month's level offset. Applying each month's mean shift to every origin changes
       CRPS by -0.435, whereas a causal shift from a 28-day window changes CRPS by -0.060 on
       development and by +0.125 on the sealed months. A causal 28-day level shift did not reach the
       month-level gain. These two figures come from the audit's own code, not from a committed
       script.
    2. E2's sealed +0.482 is real and positive in all four months (+0.48, +0.44, +0.05, +0.95). The
       audit's measure of the slope of the error on the shift stays near 0.7 from day 0 to day 4 on
       development. On the sealed months the slope falls to 0.44 (day 2), 0.16 (day 4), and 0.08
       (day 5), so the development-fitted weights over-correct days 4 to 5.
    3. D1 is the most promising of the four changes. Its sealed result is negative in all four
       months, and 9 of the 11 months scored are negative. The verdict is unchanged.
    4. B1's disagreement between CRPS and median error is real and is explained above.
    5. The method's assumptions held: the origin-time cut-off of 05:30 UTC, the reproduction of the
       shift with independent code, and the bounded least squares.
    6. Leaving out one development month at a time, E1's point stays between -0.338 and -0.020,
       B1's between -0.123 and -0.057, and D1's turns to +0.004 when 2026-01 is left out.
    7. The z interval from 7 blocks is optimistic, but no plausible correction turns a contrast into
       a gain (see the caveats below).
    8. The blend weights are fitted as constants per band but applied interpolated between band
       centres (see Method).
    9. A docstring in `fit_u` says partners end at lead 312 hours, where they end at 324 hours. The
       code is correct.
- **Gates.** The perturbation checks (a) and (b), with their power controls, and the check on real
  data for 2026-06 and 2026-10 all passed (`gates.json`). Check (a) corrupts every reading after
  05:30 UTC on an origin's day and every later forecast, and requires the origin's corrected
  forecast to be unchanged. Check (b) corrupts every reading and forecast from a month's first
  origin onward, and requires the month's fitted numbers to be unchanged. The readings agreed with
  experiment 750 (the ten-seed grid supply point neural network) to within 6.6e-08 of effective
  capacity (the largest gap over all 12 origin months, sealed months included; 4.9e-08 on the
  development months), and the CRPS gap was 0.0. The stored summaries of experiment 754 (the Primary
  seed-spread settings) were reproduced at the Primaries to within 7.6e-08 (relative) at all four
  refits.
- **Seam.** The stitched axial-attention neural network's seam excess at series 28 is 0.37 on the
  common rows against -0.06 for arm R, and 0.20 for the blend (B1). [Experiment
  761](../00761-gsp-msa-seam-stitching-and-recalibration/result.md) (the seam stitching of the
  axial-attention neural network) reported 0.2936 for the stitched neural network over its 8 origin
  months, so stitching did not take the seam below its 0.2 target there either.
- **Smoothness by construction.** The previous-day blend lowers the median absolute change of the
  q50 between consecutive issues at series 28 from 5.50 to 3.49 points at lead days 7 to 13, and from
  5.57 to 4.45 over all leads. The fall comes from the averaging, so the page does not count the fall
  as a result.
- **Seed-split floor.** Averaging arm R's seeds 0 to 4 with its seeds 5 to 9 on the same weight
  grid, minus the better half, is +0.003 (-0.004 to +0.011) at series 28. Averaging two halves of
  the same neural network therefore adds nothing, so B1's -0.088 is not an artefact of averaging.
- **Seeds and rows.** Arm R has 10 seeds, and the axial-attention neural network has 5. Origin
  month 2026-11 is not stored. D1 excludes 4,875 rows at series 28 (days 7 to 14) that have no
  previous-day partner.

### Caveats

- **The cleaned readings were not audited for causality.** The cleaning rule (the upstream
  `substation_zero` flags, applied pointwise) was not checked, and the corrections were not repeated
  with the readings as served.
- **Two strata are not reported.** The sun-above-horizon stratum was planned as a calendar fact and
  not implemented. That is a deviation from the plan: the code did not find the grid supply points'
  coordinates in any stored file. The sunny-half-hour stratum is missing because no stored file
  holds the clear-sky index.
- **Three parts of the plan did not run.** The arms RL, RG, and RZ of experiment 760 (the extended
  folds of the axial-attention neural network) were not stored as of 2026-12-05, so the second stage
  of test 2 did not run. The weather-matched analog-day readout (A2) and the Primary readout of
  test 1 did not run.
- **The intervals are optimistic.** Seven blocks understate the variance. No plausible correction
  turns a contrast into a gain, and B1 would need a total standard error below 0.035 for its upper
  bound to reach 0.
- **The Primary pilot has little power.** One refit month (2026-02) carries 12,418 of the 12,602
  forecast-cold rows at the six Primaries and 12,233 of 12,360 at the eight, and the intervals come
  from 7-day origin blocks.
- **The held-out 2026-08 Primary refit (10 seeds, 290,283 rows) has no cold nights.** T1 changes its
  CRPS by less than 1e-9 points at both groups, so the refit gives no readout on the cold-night
  idea. T2 (the 28-day residual shift) changes the CRPS of the six signed-MW Primaries by -0.407
  points (interval -0.618 to -0.141) and of the eight MVA-only Primaries by -0.075 (interval -0.167
  to +0.036), on 124,369 and 165,914 rows (`primary/report/readouts_heldout.csv`).

## What the next experiment should answer

**The next experiment should re-test the previous-day blend on months nobody has used for fitting or
selecting.** D1 is the only counted gain contrast at series 28 that improved in all four sealed
months. The re-test needs origin months from 2026-11 onward (not yet stored) or earlier winters,
with the interval and the threshold fixed beforehand.

A second question is whether a recent-error shift can lower CRPS at series 28 when its null uses
past readings only. A third question is whether widening the lower quantiles on cold nights helps.
The walk-forward fitted factor stayed at 1.00, the bottom of its range, and a test needs a winter in
which more than one refit month carries cold nights.

## Method

**Architecture and what is computed.**

- **No neural network is fitted.** Every change is a post-processing step on stored quantile
  forecasts, scored as in [experiment 750](../00750-gsp-lag-network-ten-seeds/result.md) (the
  ten-seed grid supply point neural network) with lead measured from the 12:00 UTC stamp of the
  window.
- **Test 1 shifts the 13 quantiles of arm R by a weighted recent error, then sorts them.** The shift
  s is the mean of reading minus median over the 72 hours up to 05:30 UTC on the origin day, each
  error taken from the forecast of shortest lead, and is zero with fewer than 48 errors. The weight
  is piecewise linear through five knots at 12, 36, 60, 84, and 108 hours, falls to 0 at 132 hours,
  and is fitted per series by bounded least squares on [0, 1].
- **Test 2 averages quantiles level by level.** The members are arm R (10 seeds) and the
  seam-stitched axial-attention neural network of [experiment
  761](../00761-gsp-msa-seam-stitching-and-recalibration/result.md) (the seam stitching; its M1-st,
  5 seeds). The weight is fitted per series and lead band (days 0 to 2, 3 to 6, 7 to 13) from a grid
  in steps of 0.1. It is fitted as a constant per band and applied interpolated between the band
  centres (36, 120, and 252 hours). These blend-weight bands differ from the lead bands of the
  tables.
- **Test 4 averages each forecast with the previous origin's forecast for the same valid time.** The
  weight u is searched in steps of 0.1 up to 0.5, is fixed at 0 for lead days 0 to 2, and is
  interpolated between lead-day centres.
- **Test 3 shifts and widens the 11 quantiles of Primary demand neural net v1 on cold nights.** A
  row's weight ramps from 0 at 5 degrees Celsius to 1 at 3 degrees Celsius of ensemble-mean forecast
  temperature, with the sun more than 5 degrees below the horizon. The pair (factor f, shift m) is
  fitted per group, and f is searched from 1.0 to 2.5. T2 is the 28-day median-residual rule of
  [experiment 500](../00500-rolling-conformal-recalibration-of-the-demand-tails/result.md) (rolling
  conformal recalibration of the demand tails).
- **Look-ahead is excluded by construction and by test.** Every fitted number of tests 1, 2, and 4
  reads only rows with a valid time before 05:30 UTC on the first origin day of the month being
  scored. The T1 fit of each refit reads only earlier refits, before that refit's first origin. The
  rolling residual of T2 within the refit month reads only readings before each origin. The
  perturbation checks corrupt later data and require unchanged results.
- **The arms are as in earlier experiments.** Arm R is the grid supply point neural network of
  [experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the retrain after
  series 28's sign repair), M1 comes from [experiment
  756](../00756-gsp-msa-level-following-arms-part-1/result.md) (the axial-attention arms), and
  Primary demand neural net v1 is the control C of [experiment
  754](../00754-primary-demand-seed-spread-training-settings/result.md) (the Primary seed-spread
  settings).

**Training regime.**

- **Nothing is trained.** The stored forecasts are arm R (10 seeds, 12 origin months 2025-11 to
  2026-10), the axial-attention neural network (5 seeds, 2025-11 to 2026-06), and control C (20
  seeds, refits 2025-11, 2026-02, 2026-04, and 2026-06).
- **Fits are walk-forward.** Origin month 2025-11 is a fit-only warm-up at the grid supply points,
  and the 2025-11 refit is fit-only at the Primaries. In the sealed block the numbers are refitted
  on every earlier month.
- **Compute is CPU only.** The scripts run on 8 cores under a 16 GB cap, with no GPU time.

**Measurement.**

- **Rows.** The rows are the scored rows of experiment 750 (the ten-seed grid supply point neural
  network), which are the valid times with a cleaned reading: 142,450 per series on development. For
  test 3 the rows are the headline rows of experiment 754 (the Primary seed-spread settings). Those
  headline rows exclude D15 and D18, two Primaries with short history.
- **Metrics.** The metric is the 13-level CRPS (11 at the Primaries) in points of effective
  capacity, by lead band, beside the normalised mean absolute error of the median, the q05 to q95
  coverage (qNN is the NN% quantile), the seam excess, and the change of the q50 between issues.
- **Lead bands.** The table bands are half-open: [0, 1), [1, 3), [3, 7), and [7, 14) lead days. The
  blend-weight bands of test 2 (days 0 to 2, 3 to 6, and 7 to 13) differ from the table bands.
- **Intervals.** The interval is the point plus or minus z times the square root of the origin-month
  block bootstrap variance (20,000 resamples) plus the delete-one-seed jackknife variance, at level
  1 - 0.05/4 for the four counted contrasts. The Primary pilot uses 95% intervals from 7-day origin
  blocks.
- **Decision rule.** "Gain" needs an interval below 0 and a point of at most -0.05. E2 is
  non-inferior if its upper bound is below +0.02. Test verdicts take the first row that applies of
  the plan's rule, and the experiment verdict is `not supported` unless one of tests 1, 2, and 4 is
  at least `partly supported`.
- **Sealed block.** Origins 2026-07 to 2026-10 are scored once, for arm R only, behind a marker file
  that names the commit holding the development verdict (`dev_verdict_marker.txt`).
- **Baselines and controls.** The controls are arm R, the better earlier member, and P0. The
  shuffled-shift null (200 shuffles), A3 (a shift from 45 days earlier, a staleness readout), and
  the seed-split floor are uncounted.

## Files

**Scripts and Python files** in `ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/`:

- `e00762_core.py` holds the pure-numpy recipes of tests 1, 2, and 4 (shifts, weight fits, blends,
  partner rows).
- `e00762_checks.py` runs the plan's perturbation checks (a) and (b) with power controls on
  synthetic arrays.
- `e00762_gate.py` refuses to open the sealed block or the held-out refit unless the marker names a
  commit that holds the finished verdict.
- `e00762_gsp_run.py` scores tests 1, 2, and 4 one origin month at a time (`--block dev`, then
  `--block sealed`) and writes `scores_dev/` and `scores_sealed/`.
- `e00762_gsp_report.py` computes the counted contrasts, readings, and test verdicts and writes
  `scores_dev/verdict.json`.
- `e00762_primary_calib.py` holds the arithmetic of test 3 (T1 and T2, the walk-forward fits).
- `e00762_primary_inputs.py` reads the ENS forecast temperature, the sun's elevation, and the ERA5
  temperature and writes one pack per refit.
- `e00762_primary_run.py` runs the pilot in two stages, `prepare` and `score`.
- `e00762_figures.py` draws the figures and writes `scores_dev/plain_terms.csv`.
- `run_e762.sh` runs a script on CPU cores 24 to 31 under a 16 GB cap with one BLAS thread.
- `test_e00762_guards.py` and `test_e00762_primary_guards.py` are the unit tests of the recipes and
  the checks.

**Imported code:** `e00761_core.py` and its stitching function, `e00761_run.py` (as `run761`), and
`e00761_report.py` (`block_se` and `jackknife_variance`) from [experiment
761](../00761-gsp-msa-seam-stitching-and-recalibration/result.md) (the seam stitching), and the
loaders and scoring helpers of [experiment
754](../00754-primary-demand-seed-spread-training-settings/result.md) (the Primary seed-spread
settings), listed in its `pythonpath_folders.txt`.

**Stored inputs** (read, never written; under `data/ml-experiments/`):

- `00750-gsp-lag-network-ten-seeds/arm_R/work/gsp/seed_preds13/K_LG35_B1/` holds arm R's 10-seed
  quantile forecasts, from [experiment 750](../00750-gsp-lag-network-ten-seeds/result.md) (the
  ten-seed grid supply point neural network).
- `00756-gsp-msa-level-following-arms-part-1/` holds the `seed_preds13/{M0,M1}` forecasts and
  `scores/truth.parquet` of [experiment 756](../00756-gsp-msa-level-following-arms-part-1/result.md)
  (the axial-attention arms).
- `00754-primary-demand-seed-spread-training-settings/` holds control C's forecasts and summaries
  from [experiment 754](../00754-primary-demand-seed-spread-training-settings/result.md) (the
  Primary seed-spread settings).
- The local ECMWF ENS archive and the feature cache that experiment 668 (the one-year backtest
  files) and experiment 677 (the Candidate demand network built one component at a time) read supply
  the forecast temperature, the sun's elevation, and the ERA5 temperature.

**Written files** (under `data/ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/`,
never committed):

- `scores_dev/` and `scores_sealed/` hold per-month `fits`, `summary`, `null`, `seam`, `issue`, and
  `jack` tables, `gates.json`, and in `scores_dev/` also `verdict.json`, `plain_terms.csv`, and
  `figure_examples.npz`.
- `primary/packs/` holds one pack per refit (2025-11, 2026-02, 2026-04, 2026-06, and the held-out
  2026-08). `primary/report/` holds `gate_development.json`, `parameters_development.json`,
  `readouts_development.csv`, `gate_heldout.json`, `parameters_heldout.json`,
  `readouts_heldout.csv`, and per-refit row tables.
- `logs/` holds the run logs (`gsp_dev_run.log`, `gsp_sealed_run.log`, `primary_prepare.log`, and
  `primary_prepare_heldout.log`) and the printed reports (`gsp_dev_report.txt`,
  `gsp_final_report.txt`, `primary_score.txt`, and `primary_score_heldout.txt`).
- `dev_verdict_marker.txt` holds the commit hash that opens the sealed block.
- The audit is `data/ml-experiments/briefs/audit_762_stored_forecast_tests.md`.
