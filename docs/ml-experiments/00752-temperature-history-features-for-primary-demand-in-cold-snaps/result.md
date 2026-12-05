---
id: "00752"
slug: temperature-history-features-for-primary-demand-in-cold-snaps
title: >-
  Do 16 new features of the recent temperature history, given to the Primary substation demand
  neural network v1 in every training stage, lower its error on cold nights and in winter?
theme: demand-inputs
also_relevant_to:
  - production-reference-and-best-guess
status: done
kind: change
protocol: demand-v2
size: >-
  Anything else. (1) It stores 198 fitted neural networks (3 arms; 9 seeds at each of 5 monthly
  refits and 3 seeds at each of 3 refits, plus 3 seeds at each of 4 replicate refits) with their
  weights, loss histories, and per-row forecasts, plus a table of the 16 new columns per Primary and
  the input caches of the longer window of ECMWF ensemble (ENS) runs, about 7 GB, all private. (2)
  More than one design defensibly tests the hypothesis (weather encoder in all three stages or mixer
  only; one bundle or one arm per feature family), so the plan fixes one and names the others. (3)
  It patches code of experiments 735 part 2, 677, 574, 569, and 437, whose callers cannot be named
  without searching. (4) It touches no serving path or degradation rule here; a win would need a
  production serving change, which stops at the maintainer. Reviews are listed in the Method
  section.
hypothesis: >-
  The Primary substation demand neural network v1 (the step-5 neural network of experiment 677 with
  the two previous-day Copernicus Atmosphere Monitoring Service (CAMS) columns set to zero,
  experiment 704's arm B) reads the temperature means of the last 3, 6, and 24 hours, the changes
  over 3 and 6 hours, the minimum and maximum of the local day, and `t_cold_snap_days` (the days
  since the 24-hour mean last exceeded 5 degrees C, up to 10 days back). Sixteen new columns add
  what that version lacks: windows of 3 to 28 days, anomalies against a month-by-half-hour
  climatology, and season-so-far coldness (3-day and 7-day means and heating-degree sums,
  exponentially weighted means with half-lives of 6 hours to 7 days, a 72-hour minimum, day-on-day
  changes, and the anomaly and cold-day count since 1 September). Fed to the weather encoder in all
  three training stages with identical definitions, they lower the CRPS on cold nights and in winter
  at both metering groups, and a shuffled-day placebo of the same 16 columns does not.
prediction: >-
  Written before any fit. CRPS, arm minus reference, in points of capacity (a point is 1% of a
  Primary's capacity), days 1 to 10, 8 refit months, 9 seeds at refits 2025-11 to 2026-03 and 3
  seeds at refits 2026-04 to 2026-06. P1 (C1, TH minus R1 on cold nights): -0.02 to -0.10 at the six
  signed-MW Primaries and -0.03 to -0.10 at the eight MVA-only Primaries. P2 (C2, TH minus THP on
  cold nights): -0.02 to -0.08 at both groups. P3 (C3, TH minus R1 on all rows of December to
  February): 0.00 to -0.04 at both groups. P4: TH minus R1 on all rows of the 8 months lies within
  -0.02 to +0.02. P5: THP minus R1 on cold nights lies within -0.04 to +0.04. P6: a replay fit of R1
  on neural network v1's own 730-day window reproduces experiment 704's stored arm-B forecasts in
  2026-02 within 1e-5 of capacity. R1 on the longer window of this experiment is not replayable. The
  likeliest misses are P1 and P2, because neural network v1 already reads three trailing temperature
  means and a cold-run counter, and experiment 574's P6 arm (72-hour mean added to the same family
  of neural network) added nothing. At a true effect of 0.10 the cold-night power is about 55 to
  65%, and most of the range predicted for P1 (-0.02 to -0.10) lies below the minimum detectable
  effect, so a real gain inside that range would probably read as `inconclusive`. The likeliest
  verdict is `inconclusive` or `not supported`.
decision_rule: >-
  Six readings form the family, each a paired CRPS difference at days 1 to 10 over the 8 refit
  months (2025-11 to 2026-06, valid times before 2026-07-01), pooled over the seeds of each refit
  (seeds 0 to 8 at 2025-11 to 2026-03, seeds 0 to 2 at 2026-04 to 2026-06): C1 (TH minus R1, cold
  nights), C2 (TH minus THP, cold nights), and C3 (TH minus R1, all rows with valid times in
  December to February), each at the six signed-MW and the eight MVA-only Primaries. Cold nights
  are the demand-v2 slice of `studies.eval_protocol` (sun more than 5 degrees below the horizon,
  ERA5 temperature at 3 degrees C or below). Interval: experiment 735's two-level bootstrap (20,000
  draws: refit months, then seeds inside a month, then 7-day blocks of valid dates), read at 99.17%
  (95% Bonferroni over 6). A reading is a gain when its interval lies wholly below zero, its
  estimate is at most -0.02 (the demand-v2 minimum gain for a new input), and the seed-mean
  difference is negative in at least two thirds of the refit months that hold the slice and in at
  least two thirds of the fits. A reading wholly above zero is harm. No-harm condition per group
  (used in the verdict): TH minus R1 on all rows of the 8 months, read with the same two-level
  bootstrap (refit months, then seeds, then 7-day blocks) at 95%, interval not wholly above zero.
  This reading does not use demand-v2's month-block bootstrap, because that bootstrap resamples
  months only and treats each month's seed mean as one fixed forecast. Retraining noise of about
  0.05 points is as large as the effect sought, so an interval that ignores it would be too narrow
  and would grant no-harm too easily. The protocol's stricter test (one-sided 95% upper bound at
  most +0.02, with the q01 and q99 pinball tails within +0.05) is left for the adoption step,
  because a truly neutral TH would pass it only about 35% of the time with this plan's noise and
  about 23% of the time with the seed noise of experiment 735's SKE-R1 contrast. Placebo: THP minus
  R1 on cold nights at 95%, which fails when the interval lies wholly below zero. A failed placebo
  blocks the cold-night claim, as it did in experiment 735, and C2 then reports how much of the
  effect the placebo shares. Cold-night claim at a group: C1 and C2 are gains there, the no-harm
  condition holds there, and the placebo does not fail. Verdict, first rule that applies: (1)
  `refuted` when C1 is harm at either group, or C3 is harm at both groups; (2) `supported` when the
  cold-night claim holds at both groups; (3) `partly supported` when the cold-night claim holds at
  one group, or C3 is a gain at a group whose no-harm condition holds, provided that C3 is not harm
  at that group and that THP minus R1 on the December to February rows is not a gain at that group
  (by the gain definition above); (4) `small gain` when C1 or C3 has an interval wholly below zero
  with an estimate between 0 and -0.02; (5) `not supported` when every C1 and C3 interval includes
  zero and lies inside -0.09 to +0.09, which rules out a gain as large as the 0.093 and 0.104 that
  trailing windows gave other demand neural networks at the eight Primaries (experiments 526 and
  550); (6) `inconclusive` otherwise. Adoption follows demand-v2's six conditions and is not decided
  here, because a win needs a serving change.
benchmark: >-
  R1, the control (Primary substation demand neural network v1 re-pre-trained through this
  experiment's code with the new columns absent, and its ENS stages trained on the longer window);
  experiment 704's stored arm-B (`drop`) forecasts as the reference row `stored` and, through one
  small replay fit on neural network v1's own 730-day window, as the replay gate in 2026-02;
  experiment 677's stored `k1_5w_sp1` forecasts as a descriptive row; the manual heuristic,
  climatology, and BG2 (the XGBoost model of experiment 87) from experiment 677's joint pass on
  shared rows.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS (headline) and normalised MAE of the median, in points of capacity, with twCRPS, the signed
  error of the median, q01, q05, q95, and q99 coverage and pinball loss, q05-to-q95 coverage, the
  median minus the mean forecast, and a smoothness measure, by demand-v2 lead band (days 1 to 10
  headline), group, Primary, cold nights, winter, cold-snap onset, long cold snaps, unusually cold
  days, and the load-shift scenarios; avoidable-curtailment cost at the six signed-MW Primaries.
verdict: inconclusive
best_arm: >-
  None. No reading met the gain conditions. The closest is C1 at the six signed-MW Primaries (the
  version with the inputs, TH, minus the control without them, R1, on cold nights): -0.098 points of
  capacity (99.17% interval -0.279 to +0.097; 7 refit months, 51 fits). The replicate on winter
  2024-25 did not confirm the hint: C1 at the six was +0.007 (95% interval -0.166 to +0.200, which
  contains -0.098).
headline: >-
  Sixteen new inputs describing the last days of temperature did not lower the continuous ranked
  probability score (CRPS) of the Primary substation demand neural network on cold nights in a way
  these data can show. On cold nights at the six substations metered in signed megawatts, the
  version with the inputs (TH) scored -0.098 points of capacity against the control without them
  (R1), with a 99.17% interval of -0.279 to +0.097 (a negative number is better), and at the eight
  substations metered in megavolt-amperes it scored -0.013 (-0.165 to +0.170). The same inputs taken
  from another day (the placebo) moved the score by -0.010 and +0.045. Over all rows TH scored worse
  than R1 by +0.023 at the six (95% interval -0.073 to +0.112) and +0.054 at the eight (-0.014 to
  +0.140), with intervals that include zero. The replicate on winter 2024-25 did not confirm the
  cold-night hint: it gave +0.007 (-0.166 to +0.200) at the six and +0.056 at the eight. No planned
  interval excludes zero, so the verdict is `inconclusive` by rule 6, and no interval fits rule 5 as
  well as rule 6: the C1 intervals reach -0.279 at the six and +0.170 at the eight, outside the
  rule-5 band of -0.09 to +0.09. The realised minimum detectable effect (at 80% power) on cold
  nights was about 0.25 points at the six and 0.22 at the eight, against 0.11 to 0.13 planned, so a
  true gain of 0.05 to 0.10 is not ruled out.
lessons: >-
  The experiment cannot say whether temperature-history inputs help on cold nights, because the 8
  refit months hold one cold spell and the 99.17% intervals of C1 (the contrast of the version with
  the inputs, TH, against the control without them, R1, on cold nights) are 0.33 to 0.38 points wide
  (the intervals of the whole family span 0.26 to 0.48) against a predicted effect of 0.02 to 0.10.
  Two further findings narrow the search. First, the replicate did not confirm the hint at the six
  signed-MW Primaries: C1 was -0.098 in the experiment and +0.007 in winter 2024-25 (95% interval
  -0.166 to +0.200, which contains -0.098). The placebo (the same 16 columns from another day) kept
  a correlation of 0.63 to 0.91 with the real columns on 11 of the 16 columns, so the comparison of
  TH with the placebo tests only the part of the signal that is specific to the day. Second, TH
  scored worse than R1 on all rows at both groups (+0.023 and +0.054, +0.039 and +0.063 when each
  refit month is weighted by its rows alone, a post hoc reading), with intervals that include zero
  and the deficit concentrated in the refits 2025-11 and 2026-04. Stage 1 validation loss (a post
  hoc reading) was lower with the real columns than with R1 in all 54 fits (0.2011 against 0.2160),
  and lower than with the placebo in 47 of 54 (0.2088). One candidate explanation is that the
  encoder learns from the columns on reanalysis temperatures and does not keep the gain once it is
  fine-tuned on forecast temperatures. The explanation is untested: the stage 1 loss is not the
  scored metric, and the placebo also beat R1 in stage 1 (0.2088 against 0.2160). Two other
  candidate explanations, a shift between the analysis proxy and ERA5 in `t_anom` and the season
  columns, and season columns that are unusual early in a season, are also untested. The cold nights
  of the six signed-MW Primaries are badly calibrated in all three versions of the neural network
  (8.6% of actuals below the forecast q01, q05-to-q95 coverage 0.68 against 0.90 nominal, median 1.3
  points low), a larger problem than any input tested here.
take_home_message: >-
  Giving the Primary substation demand forecast 16 extra inputs about the last days of temperature
  did not make it more accurate in a way the data can show. On cold nights at the six substations
  metered in signed megawatts the error fell by 0.10 points of capacity (a point is 1% of a
  substation's capacity) with an interval from -0.28 to +0.10. The replicate did not confirm the
  hint: in winter 2024-25 the change was +0.007, with an interval of -0.166 to +0.200 that contains
  -0.098. Over all rows the error rose by 0.02 to 0.05, with intervals that include zero. Seeing a
  gain of 0.10 points would take about 6 times as many winters as this experiment, and seeing 0.05
  points about 25 times, if the interval narrows with the square root of the data. More seeds alone
  will not do it, because the noise between months does not fall with seeds. The next test should
  use a cheaper design, such as giving the inputs to the fine-tuning stage only, or should first fix
  the cold-night forecasts, whose bands are too narrow.
advice:
  - >-
    Plan a cold-night test of an input with at least 6 times the winters of this experiment's 8
    refit months, because the realised minimum detectable effect (at 80% power) was about 0.25
    points at the six signed-MW Primaries and 0.22 at the eight MVA-only Primaries against the
    planned 0.11 to 0.13, and 4 times the data brings it only to about 0.12. Seeing 0.10 needs about
    6 times the data and seeing 0.05 about 25 times, if the interval narrows with the square root of
    the data, and more seeds alone will not do it, because month-level noise does not fall with
    seeds (Verdict, "The realised minimum detectable effect").
  - >-
    Read the all-rows reading before the cold-night reading for a bundle of temperature inputs,
    because the version with the inputs (TH) scored worse than the control without them (R1) on all
    rows at both groups (+0.023 and +0.054 points, and +0.039 and +0.063 with each refit month
    weighted by its rows alone; the intervals include zero) with the deficit in the refits 2025-11
    and 2026-04 (Verdict, no-harm reading; months figure).
  - >-
    Replicate a cold-night hint on a second winter before building on it, because the cold-night
    contrast (C1) of -0.098 at the six signed-MW Primaries was +0.007 (interval -0.166 to +0.200,
    which contains -0.098) in winter 2024-25, so the replicate did not confirm the hint (Verdict,
    replicate).
  - >-
    Use a placebo that breaks the correlation with the real columns, or state that the contrast of
    the real version with its placebo tests only the day-specific part of the signal, because the
    shuffled-day placebo kept a correlation of 0.63 to 0.91 with TH on 11 of the 16 columns (C2;
    placebo correlation figure).
  - >-
    Test a fix of the cold-night calibration at the six signed-MW Primaries before testing another
    cold-night input, because all three versions of the neural network put 8.6% of cold-night
    actuals below q01 and cover only 0.68 between q05 and q95 (Checks, calibration item).
  - >-
    Treat cold-snap onset and long-cold-snap readings as anecdotes unless the scored months hold
    more than one spell, because the cold days of these 8 months lie in the single January 2026
    spell (Checks, descriptive slices).
  - >-
    Do not port temperature-history inputs to production on this evidence, because the port needs a
    serving change (store the analysis-proxy temperature, the ensemble mean of each run's first day,
    for about 10 months, and ship the climatology) and no reading here shows a gain (Method, "What
    production would have to compute").
production_status: not-for-production
adopted_in: none
---

**The 16 new inputs about the last days of temperature did not make the Primary substation demand
forecast more accurate in a way these data can show, and they may have made it slightly worse over
every scored half-hour.** On cold nights at the six substations metered in signed megawatts (so
their meters record export), the forecast error (CRPS, defined below) fell by 0.10 points of
capacity (a point is 1% of a substation's capacity). The 99.17% interval, the range of differences
that resampling the months, seeds, and weeks of the data produces, runs from -0.28 to +0.10. The
interval includes zero, so the data cannot tell this gain from no change. The same comparison in
winter 2024-25 gave +0.01 (interval -0.17 to +0.20), so the replicate did not confirm the hint. Over
every scored half-hour the error rose by 0.02 points at the six and 0.05 points at the eight
substations metered in megavolt-amperes, with intervals that include zero. The experiment could have
seen a gain (with 80% power, meaning an 80% chance of detecting a true gain of that size) only if it
was at least 0.22 to 0.25 points, so a true gain of 0.05 to 0.10 is not ruled out. A test that could
see a gain of 0.10 would need about 6 times as many winters, and a test that could see 0.05 about 25
times, if the interval narrows with the square root of the data. More seeds alone will not do it,
because the noise between months does not fall with seeds. The next test should be cheaper, for
example giving the inputs to the last of the three training stages, which fine-tunes on weather
forecasts, only. It could instead first repair the cold-night forecasts of the six signed-MW
substations, whose forecast bands (the range between the 5% and 95% quantiles) are too narrow in all
three versions of the neural network. The verdict is `inconclusive`.

**We asked whether the forecast of the power drawn at 16 Primary substations in Lincolnshire, up to
14 days ahead, becomes more accurate on cold nights and in winter when the neural network that makes
it is also told how cold the last days and weeks have been.** The neural network in production
(Primary substation demand neural network v1) already reads the forecast temperature, its averages
over the last 3, 6, and 24 hours, and the days since the last mild day. We added 16 inputs that
describe the temperature over the previous 3 to 28 days, how cold the night is for the time of year,
and how cold the season has been so far. We retrained the neural network 162 times (8 monthly
refits, 3 arms (versions of the neural network), 3 to 9 random seeds), and scored days 1 to 10 of
14-day forecasts from 12:00 each day, from November 2025 to June 2026, against the measured power.
The arm with the inputs (TH) was compared with the same neural network without them (R1) and with a
copy whose new inputs came from another, randomly chosen day (THP, the placebo). The error measure
is the continuous ranked probability score (CRPS) of the 11-quantile forecast, in points of
capacity, where a lower score is better. We repeated the comparison on winter 2024-25 (36 more fits)
as a descriptive check. The pre-registered descriptive readings (twCRPS, D8 with and without, D15
and D18) are in `scores/readings.csv` and `scores/metrics_by_group_slice.csv` of the private data
folder (Checks, "Where the descriptive readings are stored").

## Verdict

**The verdict is `inconclusive`, by the sixth rule of the pre-registered decision rule (front
matter, `decision_rule`): no planned reading has an interval wholly below zero, and none has one
wholly above zero.** No post hoc reading changes that verdict. No interval fits rule 5 as well as
rule 6, because the C1 intervals reach -0.279 at the six and +0.170 at the eight, outside the rule-5
band of -0.09 to +0.09. The rows are days 1 to 10 of the forecasts from 12:00 each day, with valid
times before 2026-07-01, pooled over the seeds of each refit month. C1, C2, and C3 are the three
readings of the family, each read at 99.17% (95% with a Bonferroni correction for 6 readings) with a
two-level bootstrap over refit months, seeds, and 7-day blocks of valid dates (20,000 draws). The
placebo and no-harm readings are read at 95%. A negative number favours the first arm named. The
cold-night claim fails at both groups, because no interval lies wholly below zero.

| Reading (arm minus reference, rows) | Six signed-MW Primaries | Eight MVA-only Primaries |
|---|---|---|
| C1: TH minus R1, cold nights | -0.098 [-0.279, +0.097] | -0.013 [-0.165, +0.170] |
| C2: TH minus THP, cold nights | -0.089 [-0.349, +0.134] | -0.058 [-0.176, +0.125] |
| C3: TH minus R1, December to February | -0.056 [-0.210, +0.111] | +0.014 [-0.080, +0.176] |
| Placebo: THP minus R1, cold nights (95%) | -0.010 [-0.108, +0.105] | +0.045 [-0.045, +0.134] |
| No harm: TH minus R1, all rows (95%) | +0.023 [-0.073, +0.112] | +0.054 [-0.014, +0.140] |
| Rows, C1 (cold nights) | 390,840 in 60 dates | 420,330 in 53 dates |
| Refit months and fits negative, C1 | 4 of 7 months, 30 of 51 fits | 2 of 7 months, 25 of 51 fits |

**C1 at the six signed-MW Primaries is negative at every lead day from 1 to 10 and in all six
leave-one-out readings, and it is the only reading that points the predicted way.** The estimate
runs from -0.05 to -0.14 across the lead days. Leaving out one of the six Primaries gives -0.038 to
-0.134, and the mean absolute error of the median forecast moves the same way (-0.111; Checks). The
estimate is still within the bootstrap's sampling noise: the interval includes zero, and 3 of the 7
refit months and 21 of the 51 fits are positive. At the eight MVA-only Primaries C1 has no
consistent direction: it is positive at lead days 1 to 4 and negative from day 5 on.

**The inputs scored worse than the control on all rows, and the weighting of the refit months does
not explain the deficit.** The scorer pools every fit's sums, so a refit month with 9 seeds counts
three times as heavily as a month with 3 seeds. `e00752_weighting.py` reads the stored sums per
Primary, local date, and lead day again with each refit month weighted by its rows alone. The
row-weighting reading is post hoc, because the plan did not include it. Printed output of that
script:

| Reading (TH minus R1) | Group | Seed-count pooling (the scorer) | Each month weighted by its rows |
|---|---|---|---|
| C1, cold nights | six signed-MW | -0.0983 | -0.0926 |
| C1, cold nights | eight MVA-only | -0.0129 | -0.0117 |
| C3, December to February | six signed-MW | -0.0559 | -0.0559 |
| C3, December to February | eight MVA-only | +0.0143 | +0.0143 |
| No harm, all rows | six signed-MW | +0.0226 | +0.0394 |
| No harm, all rows | eight MVA-only | +0.0541 | +0.0627 |

C3 has the same value under both weightings, because all four of its refit months have 9 seeds.
The no-harm deficit is larger when each month counts by its rows alone, +0.039 and +0.063.
The deficit sits in the refits 2025-11 (+0.127 at the six and +0.195 at the eight) and 2026-04
(+0.171 and +0.150), and January 2026 is the one month in which TH is better at both groups
(-0.175 and -0.011), as the months figure shows. The all-rows interval includes zero at both groups,
so the experiment shows neither harm nor its absence.

**P6 was met, P3 and P4 were missed at both groups, and P1, P2, and P5 were each met at one group.**
The prediction was written before any fit. P1 to P6 are in the front matter.

| Prediction | Predicted | Observed | Met |
|---|---|---|---|
| P1: C1 at the six; at the eight | -0.02 to -0.10; -0.03 to -0.10 | -0.098; -0.013 | Six yes; eight no (smaller) |
| P2: C2 at both groups | -0.02 to -0.08 | -0.089; -0.058 | Eight yes; six no (larger) |
| P3: C3 at both groups | 0.00 to -0.04 | -0.056; +0.014 | No at both |
| P4: no harm, all rows | -0.02 to +0.02 | +0.023; +0.054 | No at both |
| P5: placebo on cold nights | -0.04 to +0.04 | -0.010; +0.045 | Six yes; eight just outside |
| P6: replay gate reproduces experiment 704 | within 1e-5 of capacity | worst 7.9e-06, passed | Yes |

**The realised minimum detectable effect was about twice the planned one, so a gain of 0.05 to 0.10
points is not ruled out.** The plan put the minimum detectable effect (the smallest true difference
seen with 80% power) on cold nights at 0.11 to 0.13 points. For the realised data, the 99.17%
interval half-widths on C1 are 0.188 at the six and 0.167 at the eight. Their minimum detectable
effects are 0.25 and 0.22 points (1.32 times the half-width, which is 2.64 + 0.84 standard errors
where one standard error is the half-width divided by 2.64). Quadrupling the data would bring the
minimum detectable effect from 0.25 only to about 0.12 points, still above 0.10. Seeing 0.10 points
needs about 6 times the data and seeing 0.05 points about 25 times, if the interval narrows with the
square root of the data. More seeds alone will not do it, because month-level noise does not fall
with seeds. The interval of the no-harm reading at the eight (-0.014 to +0.140) shows that the
experiment also could not rule out a loss of 0.14 points over all rows. Each of the 8 refit months
and 7 months with cold nights counts as one cluster in the bootstrap, so the intervals rest on few
clusters. The January 2026 spell supplies most of the cold-snap rows.

**The replicate on winter 2024-25 did not confirm the cold-night hint at the six signed-MW
Primaries.** The replicate refits the three variants at the refits 2024-12 to 2025-03 (3 seeds each,
36 fits) and reads the contrasts at 95% as descriptive numbers, outside the verdict. C1 is +0.007
[-0.166, +0.200] at the six (4 months, 12 fits; the interval contains the full-experiment estimate
of -0.098) and +0.056 [-0.313, +0.286] at the eight. The no-harm reading is +0.060 [-0.067, +0.180]
at the six and +0.072 [-0.099, +0.219] at the eight, which again is worse than the control, with
intervals that include zero. C2 is +0.030 and -0.018, C3 is +0.013 and +0.012, and the placebo is
-0.023 and +0.074. The replicate used a patched scoring function (Method, measurement), and its rows
hold no `substation_zero` drops (Checks).

**Three findings narrow what to try next.** The all-rows deficit makes a second 16-column bundle
through every training stage a poor bet. The replicate did not confirm the hint at the six (+0.007,
interval -0.166 to +0.200, which contains -0.098), so the hint is a weak lead. The calibration of
the six signed-MW Primaries on cold nights is the larger fault. Three designs are open. The first
gives the inputs to the fine-tuning stage only, which trains one stage rather than three, but
experiment 735 part 1 found that a mixer-only input learned from the rows of the ECMWF ensemble
(ENS) alone could not show its effect, so the design needs more winters of ENS rows first. The
second keeps the full design and adds winters: about 4 times as many would bring the minimum
detectable effect only from about 0.25 to about 0.12 points, still above 0.10, so seeing 0.10 needs
about 6 times as many and seeing 0.05 about 25 times, if the interval narrows with the square root
of the data. More seeds alone will not do it, because the month-level noise does not fall with
seeds, but a cheaper design that shortens each fit makes more winters affordable. The third repairs
the calibration of the cold-night forecast before any new input is tested.

## Figures

![The family readings with their intervals](readings.svg)

![TH minus R1 in each refit month, on cold nights and on all rows](months.svg)

![Day-ahead forecasts of R1, TH, and THP at 6 Primaries over the January 2026 cold spell](cold_spell_day_ahead.svg)

![Day-5 forecasts of R1, TH, and THP at the same 6 Primaries](cold_spell_day_5.svg)

![The 14-day forecast of one signed-MW Primary from a winter and a summer origin](winter_summer_14_day.svg)

![Training and validation loss against epoch for the three arms, and the stage 1 loss of every fit](loss_curves.svg)

![Correlation between each TH column and its placebo column](placebo_correlation.svg)

![The family readings in the winter 2024-25 replicate](replicate.svg)

The cold-spell figures show Primaries D5, D10, D11 (signed-MW, power in MW) and D2, D4, D8
(MVA-only, power in MVA), chosen to show both metering groups and the one Primary, D8, whose actual
power jumps between levels in the figure. The forecasts are from refit 2026-01, seed 0, from the
lead day named in each title. The 14-day figure shows D5 from the 12:00 origins of 12 January 2026
and 10 June 2026, with the cleaned actual power in black. The loss figure shows refit 2026-01 and
seed 0 for stage 3, and every fit for stage 1, with one colour per arm. The stage 1 losses and the
stored-epoch counts are post hoc readings. In stage 3, the validation loss is lowest at epoch 1 for
all three arms, the stored epoch is 1 in 45 of 54 TH fits (36 of 54 for R1 and 37 of 54 for THP),
and the validation loss rises while the training loss also rises slowly. The months figure shows the
large dot as the mean over a month's seeds and each small dot as one fit. The 90% band of D5 in the
14-day figure does not widen steadily with lead time. Its mean width on the first day against the
last day is 0.89 against 1.33 MW (R1), 1.07 against 1.11 (TH), and 0.88 against 1.12 (THP) from the
winter origin, and 1.46 against 1.31, 1.34 against 1.26, and 1.43 against 1.37 from the summer
origin.

## Checks

- **Median forecast minus mean forecast, per Primary.** The mean forecast is the midpoint-rule mean
  of the 11 quantiles. The median is below the mean for all 16 Primaries in R1, in points of
  capacity, and TH moves the median toward the mean at 14 of 16 Primaries (equal at D11, farther at
  D16). The gap at the six signed-MW Primaries on cold nights is the same sign as the signed error
  of the median (-1.36 for R1, -1.26 for TH, -1.27 for THP).

| Primary | R1 | TH | THP | Primary | R1 | TH | THP |
|---|---|---|---|---|---|---|---|
| D2 | -0.165 | -0.129 | -0.169 | D12 | -1.657 | -1.601 | -1.655 |
| D3 | -0.077 | -0.065 | -0.083 | D14 | -0.084 | -0.058 | -0.078 |
| D4 | -0.157 | -0.123 | -0.140 | D15 | -5.648 | -5.277 | -5.645 |
| D5 | -0.248 | -0.205 | -0.231 | D16 | -0.172 | -0.190 | -0.186 |
| D8 | -1.028 | -0.657 | -1.087 | D18 | -0.026 | +0.022 | +0.003 |
| D9 | -0.163 | -0.146 | -0.160 | D19 | -0.246 | -0.197 | -0.236 |
| D10 | -0.526 | -0.443 | -0.544 | D21 | -0.074 | -0.058 | -0.084 |
| D11 | -0.085 | -0.085 | -0.099 | D22 | -0.086 | -0.048 | -0.094 |

- **Error of the median beside every CRPS contrast.** The mean absolute error of the median forecast
  (the normalised error of the family protocol, in points of capacity) moves in the same direction
  as the CRPS in all six readings (C1, C3, and the no-harm reading, each at both groups), so the
  audit's trigger 3 (CRPS and median error disagree) did not fire. TH minus R1: C1 -0.111 at the six
  (interval -0.277 to +0.082 at 95%) and -0.039 at the eight; C3 -0.106 and +0.052; no harm +0.027
  and +0.119. The slices hold 4,649,910 rows (six) and 6,206,076 rows (eight) over all rows. R1 was
  not scored against the BG2, `manual_heuristic`, or `climatology` reference forecasts, so the page
  gives no such comparison. Days 1 to 10 are the headline, and the stored scores at every lead day
  to 14 are in `scores/metrics_by_group_slice.csv`. The table below gives CRPS then mean absolute
  error of the median, in points of capacity.

| Arm | Group | All rows | Cold nights | December to February |
|---|---|---|---|---|
| R1 | six signed-MW | 3.386 / 5.781 | 4.883 / 7.159 | 3.903 / 6.429 |
| TH | six signed-MW | 3.409 / 5.808 | 4.785 / 7.048 | 3.847 / 6.322 |
| THP | six signed-MW | 3.377 / 5.770 | 4.874 / 7.156 | 3.879 / 6.396 |
| R1 | eight MVA-only | 3.647 / 6.590 | 3.329 / 5.777 | 3.569 / 6.452 |
| TH | eight MVA-only | 3.701 / 6.710 | 3.316 / 5.738 | 3.584 / 6.504 |
| THP | eight MVA-only | 3.647 / 6.578 | 3.373 / 5.824 | 3.575 / 6.445 |

- **Which audit triggers fired.** The Opus results audit re-derived the readings from the stored
  forecasts (its report was returned to the experiment's session in chat, and its scratch scripts
  are not committed), and it found that trigger 2, trigger 4, and trigger 5 fired. Trigger 1 (a control
  fails) did not fire, because the placebo interval includes zero at both groups. Trigger 3 did not
  fire (previous item). Triggers 6 and 7 did not fire in the audit.

    - **Trigger 2: a result contradicts its own prediction.** P4 missed at both groups (+0.023 and
      +0.054 against -0.02 to +0.02). Two candidate explanations are untested: the shift between the
      ERA5 temperature that stage 1 trains on and the analysis proxy of the later stages (in
      `t_anom` and the season columns), and season columns that take unusual values early in a
      heating season. The pre-fit diagnostic measured a mean proxy-minus-ERA5 bias of -0.11 to
      -0.18 K in December to March with a standard deviation of 0.67 to 0.74 K, and it did not test
      whether that shift explains the deficit. The triage is to record P4 as missed and leave the
      cause open.

    - **Trigger 4: leaving one Primary out flips a sign.** At the eight, C1 changes sign without D3
      (+0.023) and without D12 (+0.006). The flip is immaterial, because the full C1 is -0.013 and
      every interval includes zero. At the six, all six leave-one-out readings are negative (-0.038
      to -0.134). The largest single contribution is D10, alone -0.351.

    - **Trigger 5: a nested arm beats the arm that contains it.** R1 holds a subset of TH's inputs
      and beats TH on all rows at both groups (+0.023 and +0.054). The triage is the same as for
      trigger 2: the cause is untested, and the all-rows interval includes zero.

- **Calibration of the cold nights.** The six signed-MW Primaries are badly calibrated on cold
  nights in all three arms. For R1, TH, and THP, the share of actuals below the forecast q01 is
  0.086, 0.085, and 0.089 (nominal 0.01), the share below q99 is 0.876, 0.869, and 0.879 (nominal
  0.99), and the share between q05 and q95 is 0.676, 0.662, and 0.672 (nominal 0.90). The median
  is low by 1.36, 1.26, and 1.27 points. At the eight the shares below q01 are 0.011, 0.010, and
  0.012, below q99 0.972, 0.967, and 0.968, and between q05 and q95 0.828, 0.827, and 0.820. The
  pinball loss at q01 and q99 on cold nights at the six is 0.930 and 1.133 (R1), 0.890 and 1.101
  (TH), and 0.979 and 1.062 (THP).
- **The placebo shares most of the real columns.** The shuffled-day columns of THP keep a
  correlation of 0.63 to 0.91 with the real TH columns on 11 of the 16 columns (the means, the
  heating-degree sums, the weighted means, the 72-hour minimum, `season_cold_days`, and
  `days_since_cold`), and near zero on the other 5 (`t_anom`, `t_anom_mean_24h`, `t_change_24h`,
  `t_mean_24h_change`, `season_anom`). C2 therefore tests only the part of the signal that is
  specific to the day.
- **Descriptive slices rest on one cold spell.** The cold-snap onset, long cold snap, and cold-day
  slices come from the single January 2026 spell (6 and 10 dates at the six, which the protocol
  calls thin because they hold fewer than 20 dates), so they are anecdotes. TH minus R1 at the six
  is -0.116 [-0.640, +0.174] at cold-snap onset and -0.039 [-0.209, +0.104] in long cold snaps, and
  at the eight +0.018 [-0.131, +0.271] and -0.001 [-0.102, +0.139]. The unusually cold days (a daily
  mean at least 3 K below the climatology, 36 and 34 dates) give +0.006 and +0.050.
- **Where the descriptive readings are stored.** The pre-registered descriptive readings are in
  `scores/readings.csv` (rows named `desc ...`, `loo ...`, and `Primary D8`, `D15`, and `D18 ...`,
  the last giving D8 with and without, and D15 and D18 alone) and in the `twcrps` column of
  `scores/metrics_by_group_slice.csv`.
- **The two weightings** of the refit months are in the Verdict. Both give a C1 hint at the six and
  a larger all-rows deficit under row weighting.
- **Few clusters.** The intervals rest on 7 or 8 refit months and one winter of cold nights. At the
  six, the four refit months with a negative C1 are all 9-seed months, and both 3-seed months that
  hold cold nights (2026-04 and 2026-05) are positive (months figure).
- **Dropped half-hours.** The `substation_zero` rule drops 23 distinct half-hours, between
  2025-11-10 and 2026-03-05, from the cleaned actuals of the primary months. The per-refit counts
  are 6, 11, 0, 11, 3, 0, 0, and 0 for the refits 2025-11 to 2026-06, which sum to 31, probably
  because the forecasts of two refits reach a half-hour near a month boundary (inferred, not
  checked). The replicate months show 0 because the ground-truth file that lists the drops starts on
  2025-11-01, so the replicate rows could not drop the flagged half-hours. Whether the replicate
  months hold any `substation_zero` reading was not checked. `scores/row_counts.csv` lists the
  dropped and the unscored half-hours of every fit except R1's 2024-12 fits, which have no rows
  because those cells were reused from a first partial run.
- **Curtailment cost.** The avoidable-curtailment cost at the six signed-MW Primaries, summed over
  the Primaries and the 8 refit months and averaged over each month's seeds, is £67.9 million for
  R1, £68.0 million for TH, and £66.6 million for THP. The three totals differ by 0.1% to 2%. The
  audit noted that the scale of these totals looks large, and the scale was not checked here, so the
  numbers carry no weight beyond the comparison between arms.
- **Smoothness.** The mean absolute half-hour change of the median forecast is 2.027 (R1), 2.015
  (TH), and 2.015 (THP) points of capacity, against 3.156 in the readings themselves. The excess
  jump at the edges of ENS windows is 0.072 (R1), 0.057 (TH), and 0.057 (THP). The new inputs do
  not make the forecast jumpier.
- **Load-shift scenarios.** The experiment was not designed around load shifts. The four scenario
  sets (all rows, outside events, inside events, 7 days after) are in `scores/scenarios.csv`. For TH
  minus R1, every 95% interval includes zero except the rows outside events at the six signed-MW
  Primaries (+0.108, 0.017 to 0.224), which matches the all-rows deficit. The verified-transfer set
  has no rows at the eight MVA-only Primaries. Logs of load shifts may miss events, so the
  slices undercount.
- **Leakage and replay gate.** The leakage test passed on 10,000 rows of the ENS stages and 10,000
  rows of stage 1, with no non-finite values. The replay gate passed: R1 on neural network v1's own
  window reproduced experiment 704's stored forecast to a worst difference of 7.9e-06 of capacity,
  against the tolerance of 1e-5. The inputs read at a valid time carry only what was known at the
  forecast origin: the analysis proxy before the origin and the run's own forecast after it.
- **Synthetic data.** The experiment simulates no data, so it shows no synthetic world gallery.
  Every figure shows Primary substations, never a generator.

## Method

### Architecture

- **The neural network is Primary substation demand neural network v1, the step-5 neural network of
  [experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md) with the
  two previous-day CAMS columns set to zero** (the `drop` arm of [experiment
  704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md)). It has a weather
  encoder, a date-time encoder, a lag encoder, an 8-number embedding per Primary, and a mixer that
  outputs 11 quantiles (0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, and 0.99) for
  each half-hour of a 14-day horizon.
- **The weather encoder of R1 reads 7 ensemble-mean columns, 7 spread columns, and the 14 columns of
  the B1 input bundle (thermal-lag and sunshine columns from [experiment
  437](../00437-neural-demand-thermal-lag-solar-gain-and-tariff-feature-bundles/result.md)).** Eight
  B1 columns describe temperature (the means over the last 3, 6, and 24 hours, the changes over 3
  and 6 hours, the minimum and maximum of the local day, and `t_cold_snap_days`, the days since the
  24-hour mean last exceeded 5 degrees C, capped at 10). The other 6 describe sunshine, and 2 of
  those are the CAMS columns at zero.
- **TH adds 16 columns to the weather encoder, all built from one half-hourly temperature series
  `h`.** `t_anom` is `h` minus the climatology, `t_anom_mean_24h` its 24-hour mean, `t_mean_3d` and
  `t_mean_7d` the 72-hour and 168-hour means, `hdd_3d` and `hdd_7d` the heating-degree sums
  `max(15.5 - h, 0)` over 72 and 168 hours, `ewma_6h`, `ewma_1d`, `ewma_3d`, and `ewma_7d` the
  exponentially weighted means with half-lives of 6, 24, 72, and 168 hours over 28 days,
  `t_min_72h` the minimum over 72 hours, `t_change_24h` and `t_mean_24h_change` the day-on-day
  changes, `season_anom` the mean anomaly since 1 September, `season_cold_days` the count of
  completed local days since 1 September with a daily mean at or below 3 degrees C (capped at 30),
  and `days_since_cold` the days since the last such day (capped at 60). Each fold standardises the
  16 columns with the mean and standard deviation of its stage 1 rows.
- **The climatology is the mean ERA5 2 m temperature by Primary, calendar month, and half-hour over
  2019-09-01 to 2024-03-31.** It is built once, frozen, and read by every fold, stage, and arm. It
  ends before every row of stages 2 and 3 and before every scored month.
- **THP has the same 16 columns taken from a donor day, as a shuffled-day placebo.** Each local day
  takes a donor day from the same calendar month in a different season-year (or, where none exists,
  at least 14 days away), by a rule seeded 752, in all three stages.
- **The source of `h` differs by stage, and the look-ahead rule keeps every forecast to what was
  known at the origin.** Stage 1 reads ERA5 at every half-hour. Stages 2 and 3 and the scoring read
  the analysis proxy before the origin (the ensemble mean of the freshest run published by the
  origin that covers the half-hour) and the run's own forecast after it. ERA5 reaches the forecast
  about 5 days late, so no ENS-stage or scored row reads it. A trailing window of W hours at lead L
  hours holds max(W - L, 0) hours of proxy and min(W, L) hours of forecast. A leakage test passed
  before any fit.
- **The encoders are frozen in stages 2 and 3.** The three arms of one seed share the initial
  weights of every original input, and the first-layer weights of the 16 new columns come from one
  generator seeded 752, shared by TH and THP. Every arm trains its own stage 1.

### Training regime

- **Stage 1 pre-trains the encoders on ERA5 and CAMS pseudo-runs from 2019-09-17 to the refit.**
  Stage 2 trains the mixer on ECMWF ensemble (ENS) runs with the encoders frozen. Stage 3 fine-tunes
  with 90-day recency weights and injected load shifts, as in [experiment
  731](../00731-step-5-recency-and-injection-ablations-monthly-refits/result.md). The optimiser is
  AdamW with the constants of `e00510_common.py` ([experiment
  510](../00510-lagless-demand-network-weekly-finetune-and-recency-weights/result.md): learning rate
  5e-4 and weight decay 1e-3 in pre-training, at most 60 epochs, patience 8). The stored model of a
  stage is the epoch with the lowest validation loss.
- **The ENS window is longer than neural network v1's 730 days for the refits 2025-11 to 2026-02.**
  It starts on 2023-09-01 for those four refits and is filled from [experiment
  707](../00707-ens-backfill-pretraining-gain-against-ens-history-length/result.md)'s back-fill of
  the ENS archive, which adds winter 2023-24. The refits 2026-03 to 2026-06 keep the 730-day window,
  and the replicate refits use the 730 days before the refit. Every arm shares the window, so R1 is
  not a replay of neural network v1. The replay gate trains R1 once on neural network v1's own
  window and inputs at 2026-02, seed 0, and compares it with experiment 704's stored forecast.
- **There are 8 monthly refits (2025-11 to 2026-06), 3 arms, and 9 seeds at 2025-11 to 2026-03 and 3
  seeds at 2026-04 to 2026-06, which makes 162 fits.** The replicate adds 4 refits (2024-12 to
  2025-03), 3 arms, and 3 seeds, which makes 36 fits. Each fit stores its weights and its loss
  history. Training and scoring drop the half-hours that the `substation_zero` rule flags, and cut
  D15 and D18 before 2025-03-01.
- **The experiment used 11.46 GPU-process-hours.** The time log (`logs/phase_times.csv`) sums to
  11.06 hours on the GPU (pre-training 6.55, stage 2 2.18, stage 3 1.50, and the prediction pass
  0.84), the replay gate to 0.09, and the smoke test to 0.31. The plan's estimate was 12.0 hours.
  The GPU jobs ran from 2026-12-04 18:55 UTC to 2026-12-05 01:20 UTC (6.4 hours of wall time), two
  at a time. The scoring phase took 0.08 CPU hours and the figures phase 0.03.
- **Two limits changed during the run, and neither changes a score.** On 2026-12-04 the manager
  raised the launcher's guard on other agents' GPU processes from 2 to 5, because the GPU held 4
  processes using 7 GB of 49 GB. The manager and the maintainer raised the GPU-hours stop line from
  13.0 to 16.0 on the same day, because the primary fits and the replicate projected to about 12.5
  hours on a shared GPU. The run never reached 13.0.

### Measurement

- **The rows are the daily 12:00 UTC origins of `backtest_year_2025_11_to_2026_10_daily_12utc` at
  the Primaries, days 1 to 10 ahead (days 11 to 14 are stored), valid times before 2026-07-01.**
  Each forecast is scored against the cleaned actual power, in points of capacity (1% of a Primary's
  capacity). The six signed-MW Primaries are D5, D9, D10, D11, D14, and D16, which are metered in
  megawatts and can export power. The eight MVA-only Primaries are D2, D3, D4, D8, D12, D19, D21,
  and D22, which are metered in megavolt-amperes. D15 and D18 are scored but belong to neither
  group.
- **Cold nights are the demand-v2 slice: the sun more than 5 degrees below the horizon and the ERA5
  temperature at or below 3 degrees C.** Winter is a local valid date in December to February. A
  cold snap is a run of at least 3 days with a daily ERA5 mean at or below 3 degrees C (a long snap:
  at least 5 days), and an unusually cold day is at least 3 K below the climatology.
- **The change acts inside three fitted stages and the control R1 is neural network v1 re-run
  through this code, not a version of a research default.** The scored lead range is days 1 to 10,
  the range National Grid Electricity Distribution (NGED) cares about, and days 11 to 14 are stored
  but not read.
- **The metrics are the CRPS of the 11 quantiles (twice the mean pinball loss), the mean absolute
  error of the median, the signed error of the median, pinball loss and coverage at q01, q05, q95,
  and q99, the median minus the forecast mean, a smoothness measure, a window-edge step statistic,
  and the avoidable-curtailment cost at the six signed-MW Primaries.** The baselines are R1 (the
  control) and THP (the placebo). No climatology, BG2, or `manual_heuristic` row was scored. This
  departs from the plan, whose benchmark listed experiment 704's stored row, experiment 677's
  descriptive row, BG2, climatology, and the manual heuristic: the plan's six readings compare only
  the three arms, and the scorer scored only those arms.
- **The intervals come from a two-level bootstrap with 20,000 draws.** Each draw samples refit
  months with replacement, then the seeds of each drawn month, then 7-day blocks of valid dates
  (the same blocks for every seed). The reading is the pooled ratio of sums. The family is C1, C2,
  and C3 at two groups (6 readings, 99.17%). The no-harm and placebo readings are read at 95%.
- **A reading is a gain when its interval lies wholly below zero, its estimate is at most -0.02, and
  the difference is negative in at least two thirds of the refit months that hold the slice and of
  the fits.** The verdict follows six rules in order, written in the front matter before any fit.
  The cold-night claim at a group needs C1 and C2 to be gains, the no-harm condition to hold, and
  the placebo not to fail.
- **The replicate scoring uses a patched function.** `contract_from_fit` in `e00752_score.py` first
  calls experiment 667's `contract_rows`. When that function's assertion fails, as it did for the
  replicate months, the scorer runs a copy of the function that drops the origins lacking a full
  14-day horizon and accepts 14 or more Primaries instead of 16. The replicate months come from
  experiment 707's back-fill, whose archive lacks some runs, so some origins have no full 14-day
  horizon. The primary months pass the assertion and never reach the copy. The number of dropped
  origins was printed by the scoring run and is not recorded here.
- **Reviews.** A code review and a second review of the fixes ran before the first fit (two commits
  of fixes), and the Opus results audit ran after the scores. The review of this write-up and its
  prose review were not complete when this page was written. The figures script was edited after its
  review (a training-loss line and stored-epoch marker, a wider label area, and three new figures),
  and `e00752_weighting.py` is new, so neither has had a review. The replicate scoring patch
  `_contract_rows_complete_only` in `e00752_score.py`, built with `exec`, was added after both code
  reviews and has had no review. `ruff format` reformatted `e00752_phases.py` (one comment wrapped
  onto its own lines, no change of behaviour) so that the continuous integration (CI) format check
  passes, and `e00752_hashes.txt` records the hashes of the edited scripts.

### Earlier work on the idea

**Trailing temperature windows have helped other demand neural networks on cold nights by about 0.1
points of capacity, but none of the experiments in the table showed them to help the neural network
that neural network v1 grew from.** The table lists the experiments that tested temperature history
in a demand forecast of any kind (XGBoost, convex, or neural network), in id order. Experiments 192
and 419 tested other ideas and are not listed.

| Experiment | What it tested | Verdict |
|---|---|---|
| [94](../00094-explicit-heating-offset-primary-demand/result.md) | An explicit heating term in XGBoost | small gain (-0.143 in cold hours) |
| [279](../00279-dp-heating-curve-monotone-lagged-temperature-and-wind/result.md) | Lagged temperatures in the convex demand model | not supported |
| [437](../00437-neural-demand-thermal-lag-solar-gain-and-tariff-feature-bundles/result.md) | The thermal-lag bundle (now in neural network v1's 14 B1 columns) | not supported |
| [441](../00441-difficult-row-rescore-of-the-neural-demand-input-bundles/result.md) | Experiment 437's bundles on cold nights | inconclusive (minimum detectable effect 0.12 to 0.26) |
| [442](../00442-thermal-lag-cold-night-test-on-six-winter-folds/result.md) | Thermal lag on six winter folds | not supported (-0.086, -0.014) |
| [515](../00515-lagless-demand-network-trailing-weather-window-features/result.md) | 6, 24, and 72-hour means (W-T), lag-free neural network | inconclusive |
| [516](../00516-lagless-demand-network-learned-weather-window-cnn/result.md) | A learned convolution over the weather window, lag-free neural network | not supported |
| [526](../00526-lagless-demand-network-trailing-weather-window-placebo-repeat/result.md) | W-T against a shuffled-day placebo, 11 seeds | partly supported (-0.093 at the eight) |
| [548](../00548-lag-free-release-candidate-assembly-with-trailing-temperature-windows/result.md) | Lag-free release candidate with W-T assembled | partly supported |
| [550](../00550-lag-light-network-trailing-temperature-windows-with-placebo/result.md) | W-T beside the day and week lags | supported (-0.104 at the eight) |
| [553](../00553-lag-light-release-candidate-lag-dropout-with-trailing-temperature-windows/result.md) | Lag-light release candidate with lag dropout and W-T | partly supported |
| [562](../00562-modular-lag-free-network-null-input-retry-with-placebos/result.md) | B1 against a shuffled-day placebo | not supported (-0.231 on cold nights at the six) |
| [569](../00569-modular-network-inputs-through-matching-encoders-in-pretraining-and-fine-tuning-run-1/result.md) | B1 through the weather encoder in pre-training | not supported (one seed) |
| [574](../00574-part-d-primaries-only-modular-recipe-lag-encoder-offset-and-add-one-arms/result.md) | W-T added to B1 (arm P6) | partly supported; P6 added nothing |
| [622](../00622-bsp-gsp-lagged-against-lag-free-matched-d5-thermal-lag-rematch/result.md) | Thermal lag at the bulk and grid supply points | partly supported |

### What production would have to compute

**A win would ship as weights plus a feature definition, and it needs a serving change.** Production
would have to keep each Primary's analysis-proxy temperature (the first day of each run) for up to
about 10 months, back to the start of the heating season, where B1 needs 12 days. It would also ship
the climatology table of 16 Primaries by 12 months by 48 half-hours and compute the 16 columns. No
new data source is needed. No reading here shows a gain, so the experiment does not recommend the
change.

## Files

- `ml-experiments/00752-temperature-history-features-for-primary-demand-in-cold-snaps/e00752_arms.py`:
  the arms, the refit months, the seeds, and the ENS-window rule (written by this experiment).
- `e00752_features.py`: the 16 columns and the climatology. `e00752_rows.py`: the columns of any row
  for TH and THP from the stored tables. `e00752_build.py`: builds and checks the stored feature
  tables. `e00752_longwindow.py`: the longer ENS window, filled from experiment 707's back-fill.
- `e00752_model.py`: the step-5 neural network with 16 extra weather-encoder inputs.
  `e00752_stage1.py`: stage 1 pre-training and shared helpers. `e00752_k1.py`: the runner for
  stages 1, 2, and 3 and the prediction pass, a patched copy of experiment 735 part 2's runner.
- `e00752_run.sh` and `e00752_phases.py`: the GPU driver, and the phase runner with review markers
  and the GPU-hours stop line. `e00752_hashes.txt`: the hashes of the reviewed scripts.
- `e00752_synthetic.py`, `e00752_leakage.py`, and `e00752_model_check.py`: known-answer checks of
  the feature code and the donor rule, the leakage test, and CPU checks of the network.
  `e00752_proxy_diag.py`: the pre-fit diagnostic of the analysis proxy against ERA5.
  `e00752_winters.py` and `e00752_cold.py`: the cold-snap census and the cold-day definitions.
  `e00752_power.py`: the seed noise from experiment 735 part 2's stored cells, used to plan the
  power.
- `e00752_score.py`: the scorer, which writes the cells, the readings, the verdict, and the metric
  tables. `e00752_weighting.py`: the two month weightings and three checks, whose printed output is
  quoted in the Verdict. `e00752_figures.py`: draws the figures.
- Experiment code reused: experiments 677 (`e00677_fold` and the runner), 574, 581, 591, 510, 437,
  560, 667 (`e00667_export`), 668 (`e00668_score_lib`, `e00668_slices_primaries`), 704, 707, and 735
  part 2, plus `studies.pv_physics` and `studies.eval_protocol.slices`.
- `data/ml-experiments/00752-temperature-history-features-for-primary-demand-in-cold-snaps/arms/k1_<ARM>_sp1/work/`
  (written): per arm, the stage 1 to 3 weights, loss histories (`history_pre`, `history_step2`,
  `history`), and the forecasts (`fits/P5/<month>_d0_s<seed>.parquet`, 11 quantiles in megawatts).
- `data/ml-experiments/00752-temperature-history-features-for-primary-demand-in-cold-snaps/scores/`
  (written): `readings.csv` and `verdict.json`, `metrics_by_group_slice.csv`, `scenarios.csv`,
  `smoothness.csv`, `median_minus_mean_<ARM>.csv`, `curtailment_cost.csv`, `th_thp_correlation.csv`,
  `row_counts.csv`, `gate.json`, `cells/` (sums per Primary, local date, and lead day), and
  `replicate/` (the same tables for the replicate), and `weighting.txt` (the printed output of
  `e00752_weighting.py`). `logs/phase_times.csv` holds the time log,
  `work/checks/` the leakage test and the proxy diagnostic, and `figures/` the figures before
  optimisation.
- Read: experiment 704's stored forecasts and B1 statistics, experiment 677's stored inputs, the
  cleaned power table, the `ground_truth_primaries.parquet` of the backtest folder, ERA5 at the
  Primaries, and experiment 707's back-filled ENS runs.
- The figures in this folder are `readings.svg`, `months.svg`, `cold_spell_day_ahead.svg`,
  `cold_spell_day_5.svg`, `winter_summer_14_day.svg`, `loss_curves.svg`, `placebo_correlation.svg`,
  and `replicate.svg`, each optimised with `svgo`.
