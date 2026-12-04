---
id: "00751"
slug: gsp-ens-only-against-era5-cams-pretraining
title: >-
  At the 2 grid supply points, does pre-training the lag-enabled neural network on ERA5 and CAMS
  beat training it on ECMWF ensemble forecasts alone?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
  - weather-products-and-blending
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores 240 stage-2 networks and 240 fine-tuned networks (2 new
  arms, 12 folds, 10 seeds), their forecasts at 13 levels, and new ENS-derived input caches for
  series 27 and 28 from 2020-10-15 to 2024-03-31; (2) more than one design defensibly tests the
  hypothesis (how long the ENS history is, whether the encoders stay frozen, which scalers the long
  rows use); (3) it patches experiment 740's import closure at call time (experiment 669 and the 24
  experiments under it), whose callers cannot be named without searching; (4) it touches no serving
  path and no degradation rule; (5) it changes no contract. Reviews, as the manager's brief sets
  them: Opus plan review, Opus code review, a second Opus review of the fixed code before the long
  run, an Opus review of the scorer, an Opus review of the write-up against the printed report, and
  a prose review, plus an audit if a trigger fires. Sonnet agents write the code and the write-up.
hypothesis: >-
  At the 2 grid supply points, pre-training the lag-enabled mixture-density neural network on
  ERA5 and CAMS estimates of past weather teaches its weather encoder how sunshine drives the
  metered power, because CAMS measures the sunshine that the embedded solar panels received. A
  network trained on ECMWF ensemble (ENS) forecasts alone learns that response only through
  forecast cloud, whose error grows with lead. The solar signal at the grid supply points is two to
  five times larger, relative to capacity, than at the Primaries, where experiments 707 and 710
  found pre-training of little or no benefit.
prediction: >-
  Written before any fit. At series 28 (Bicker Fen 132kV, D1), on the selection months, the
  ENS-only arm O scores at least 0.05 points of capacity worse CRPS than the 3-step arm R3 at lead
  days 0 to 5 (C1 at least +0.05), and worse than arm R3L, which has the same long ENS history as O
  (C3 above 0). Arm R3L, which adds 2021-10-01 to 2024-03-31 to the ENS stage of arm R3, is within
  0.03 points of R3 over all leads (C4). As a description, not a test, the O minus R3 gap at days 6
  to 13 (C2) is expected to be smaller than at days 0 to 5. The prediction fails if C1's interval
  lies wholly below +0.05.
decision_rule: >-
  Five planned contrasts at series 28, each a 13-level CRPS difference over the selection months
  (valid times 2025-11-01 to 2026-06-30, 8 monthly folds): C1 = O minus R3 at lead days 0 to 5
  (the deciding contrast); C2 = O minus R3 at days 6 to 13; C3 = O minus R3L at days 0 to 5; C4 =
  R3L minus R3 at days 0 to 13; C5 = O minus R3 at days 0 to 13. Each arm's forecast is the
  quantile average of seeds 0 to 9, sorted. Each interval is the point estimate plus or minus t
  times the square root of the sum of two variances: the month-block bootstrap variance of the
  per-row contrast of the seed-averaged forecasts (8 blocks by origin month, `studies.bootstrap`),
  and the delete-one-seed jackknife variance, ((n - 1) / n) times the sum of squared deviations
  of the 10 leave-one-seed-out contrasts, with no rescaling. Seeds are paired by index: R3L and R3
  share step 1 at each seed, while the pairing of O with R3 is arbitrary, so O's jackknife is
  computed with each arm's seed left out in turn. t is the two-sided 99% quantile (Bonferroni over
  the 5 contrasts) of Student's t on 7 degrees of freedom, because the bootstrap has 8 blocks. The
  threshold for porting is zero, because every arm serves the same inputs and ships as weights
  only. Verdict map for the hypothesis, read on C1 and C3: supported if C1's lower bound is above 0
  and C3's point estimate is above 0 (pre-training, not the shorter ENS history, carries the
  gain); partly supported if C1's lower bound is above 0 and C3's point estimate is at or below 0;
  refuted if C1's upper bound is below 0; inconclusive otherwise. If C1's realised half-width
  exceeds 0.05 points, the experiment is reported as a screen and its verdict cannot be better
  than inconclusive; the predicted size of +0.05 is reported against C1 but does not change the
  verdict. Ship rule, read on the selection months: arm O replaces R3 in the shipped recipe only if
  C5's upper bound is below 0 and the same contrast's point estimate at series 27 is at or below 0;
  arm R3L replaces R3 only if C4's upper bound is below 0 and its series 27 point estimate is at or
  below 0; if both qualify, the one with the lower CRPS summed over the two series ships. If
  experiment 750's reproduction gate fails, this experiment has no control and stops before
  scoring. Series 27 (Walpole 132kV, D6) carries the same five contrasts as secondary readings,
  outside the family. The folds 2026-07 to 2026-10 are scored and reported as a confirmation
  reading only; they decide nothing.
benchmark: >-
  Arm R3, the ship candidate: experiment 750's 10 seeds of experiment 740's arm R (ERA5 and CAMS
  pre-training, step 2 on ENS, fine-tune with a 90-day half-life), read from experiment 750's
  stored forecasts. Also month-by-half-hour climatology and the production manual heuristic, as
  experiment 740 stored them for arm R.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels, by lead band (days 0 to 5 and 6 to
  13) and by valid-time band (09:00 to 15:00 UTC against the rest). Also the normalised MAE of the
  median (percent of capacity), the MAE and mean error of the median in MW, the share of readings
  below the median, q05 to q95 coverage, q01, q05, q95, and q99 coverage and pinball loss, the
  window-edge excess of the median at 09:30, 12:30, and 15:30 UTC (experiment 742's statistic),
  and a smoothness measure of the median (mean absolute second difference over half-hours, in
  points of capacity).
date: 2026-12-04
verdict: inconclusive
best_arm: >-
  No arm won. On the 8 selection months at series 28 (Bicker Fen 132kV, D1), the 3-step recipe on
  the long ENS history (R3L) scored the lowest CRPS, 12.376 points of capacity, against 12.583 for
  the ENS-only arm O and 12.718 for the control R3 (the ship candidate of experiment 750). At
  series 27 (Walpole 132kV, D6), arm O scored lowest, 11.324, against 11.376 for R3L and 11.477 for
  R3. The ship rule is met by neither new arm, so R3 stays.
headline: >-
  The deciding contrast C1, ENS-only arm O minus control R3 at lead days 0 to 5 at series 28, was
  -0.134 points of CRPS (99% interval -0.688 to +0.420). The prediction was +0.05, so the point
  estimate has the opposite sign, but the interval contains both 0 and +0.05, and the verdict is
  inconclusive. The interval's half-width of 0.554 exceeds the 0.05 screen limit, so the experiment
  is a screen. Arm O minus R3L at days 0 to 5 (C3) was +0.328 (+0.020 to +0.635): at equal ENS
  history, pre-training lowered the CRPS. The prediction's third part, that R3L is within 0.03
  points of R3 over all leads (C4), was not shown: C4 was -0.342 (-0.777 to +0.093), so R3L's point
  estimate was lower, but its interval contains 0 and the band.
lessons: >-
  At series 28, the winter advantage of ENS-only training over R3 comes from the longer ENS
  history, not from the absence of pre-training. In the post hoc per-month values (no intervals),
  C3 (arm O minus R3L, pre-training at equal history) is positive, so pre-training helped, in 11
  of 12 months (negative only in January, -0.12), while C4 (R3L minus R3, the longer history) is
  -0.62, -1.02, and -0.26 points in November, December, and January and +0.05, -0.44, and +0.06
  in April, May, and June. The cold winter nights agree: R3L scores 11.835 and O 11.877 against
  12.514 for R3. These values are a hypothesis for a later experiment, not a finding. The
  month-block standard error of a contrast between two training recipes is 0.07 to 0.21 points at
  the GSPs, 17 to 54 times the 0.004 of experiment 750's seed-count contrast, because the gap
  between two recipes changes sign from month to month. Eight selection months cannot resolve a
  0.05-point effect. On the 8 selection months, replacing the days 6 to 13 ENS inputs by monthly
  climatology raised every arm's CRPS at series 28 by 0.78 to 0.85 points (95% intervals exclude
  0), but the readout does not hold on the 4 confirmation folds (no arm moves at series 28, and
  arms O and R3L move at series 27) or on all 12 folds (no arm moves at either series), so the
  long-lead weather's value is not settled.
take_home_message: >-
  At the two grid supply points, training the neural network on ECMWF weather forecasts alone scored
  about the same as the production recipe that first pre-trains on past weather estimates (ERA5 and
  CAMS): 0.13 points of CRPS better at Bicker Fen at lead days 0 to 5 on the 8 selection months,
  with an interval that spans from 0.69 better to 0.42 worse. The 8 selection months cannot tell the
  two recipes apart, so the production recipe stays. Giving the production recipe a longer history
  of weather forecasts (from 2021-10) scored 0.34 points better at Bicker Fen over all leads, but
  that interval also contains 0.
advice:
  - >-
    Keep the 3-step recipe (ERA5 and CAMS pre-training, ENS step 2, 90-day-half-life fine-tune) for
    the grid supply point neural network, because neither new arm met the ship rule (C4, C5, ship
    rule).
  - >-
    Test the longer ENS history in step 2 (R3L: ENS rows from 2021-10-01) again before adopting it:
    it scored 0.34 points of CRPS better than R3 at series 28 and 0.10 better at series 27 on the
    selection months, but its interval at series 28 reaches +0.09, its median is less smooth, and
    at series 27 the confirmation folds give +0.33 (C4, smoothness, confirmation folds).
  - >-
    Pre-register one contrast for the longer ENS history and a separate one for pre-training before
    the next test at series 28, and split each by season: the post hoc per-month values put the
    winter gain in the history (C4) and show pre-training helping in 11 of 12 months (C3, per-month
    table).
  - >-
    Expect a contrast between two training recipes at a grid supply point to need a 99% half-width
    of about 0.3 to 0.8 points with 8 selection months, and plan the next recipe test on more folds
    or on paired arms that share step 1 (C1 to C5 intervals).
  - >-
    Do not read the long-lead ENS weather as unused or as used at series 28 from one readout:
    replacing days 6 to 13 ENS inputs by climatology raised every arm's CRPS by 0.78 to 0.85
    points on the selection months only (climatological-weather readout, all three scopes).
production_status: not-for-production
adopted_in: none
---

**Experiment 751 could not tell ENS-only training from pre-training at the two grid supply points
(GSPs), and the verdict is inconclusive.** The neural network that forecasts Bicker Fen 132kV
(series 28, D1) and Walpole 132kV (series 27, D6) trains in 3 steps: pre-training on ERA5 and CAMS
estimates of past weather, then ECMWF ensemble (ENS) weather forecasts, then a recency-weighted
fine-tune. The experiment asked whether the first step helps compared with training on ENS forecasts
alone, from 2021-10-01. Neither new arm met the ship rule, so the production recipe (arm R3 below,
experiment 750's 10 seeds) stays.

## The arms and the score

- **R3 (control):** the 3-step recipe of [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the GSP retrain after series
  28's sign repair), with ENS step 2 on the last 730 days. Its forecasts are the 10 seeds of
  [experiment 750](../00750-gsp-lag-network-ten-seeds/result.md) (ten seeds of arm R).
- **O (ENS-only):** no pre-training. Stage A trains the whole network from random weights on ENS
  rows from 2021-10-01, and stage B is R3's fine-tune.
- **R3L (3 steps on the long history):** R3's pre-trained network, then step 2 on ENS rows from
  2021-10-01, then R3's fine-tune.
- **Score:** CRPS (continuous ranked probability score, 2 times the mean pinball loss over NGED's 13
  quantile levels) in points of capacity (a score of 12.7 is a loss equal to 12.7% of the series'
  capacity); lower is better. Series 28 is the family (170.9 MW capacity), and series 27 is a
  secondary reading (384.3 MW). Every forecast averages 10 seeds. The verdict reads the 8 selection
  months (valid times before 2026-07-01); the 4 later months are a confirmation reading.

## Verdict

**The verdict is inconclusive, and the experiment is a screen.** C1 (O minus R3, days 0 to 5, series
28) is -0.134 points with a 99% interval of -0.688 to +0.420. The interval's half-width is 0.554
points, and the plan said an experiment with a half-width above 0.05 is reported as a screen whose
verdict cannot be better than inconclusive. The mechanical verdict map gives the same answer,
because the interval contains 0. The prediction's first two parts are not refuted: C1's point estimate
has the opposite sign, but its interval contains +0.05, and C3's point estimate is above 0. The
third part, that R3L is within 0.03 points of R3 over all leads, is not shown: C4's point estimate
is -0.342 and its interval (-0.777 to +0.093) contains the band but is far wider than the band.

| Contrast (series 28, selection months) | Point | 99% interval |
|---|---|---|
| C1: O minus R3, days 0 to 5 (decides) | -0.134 | -0.688 to +0.420 |
| C2: O minus R3, days 6 to 13 | -0.136 | -0.776 to +0.505 |
| C3: O minus R3L, days 0 to 5 | +0.328 | +0.020 to +0.635 |
| C4: R3L minus R3, all leads | -0.342 | -0.777 to +0.093 |
| C5: O minus R3, all leads | -0.135 | -0.727 to +0.457 |

A negative contrast means the first arm scored a lower (better) CRPS. At series 27, the points are
-0.286, -0.051, -0.091, -0.101, and -0.153, and every interval contains 0.

**The ship rule is met by neither arm.** O would replace R3 only if C5's upper bound were below 0 (it
is +0.457). R3L would replace R3 only if C4's upper bound were below 0 (it is +0.093). R3 stays.
Nothing would ship in any case but weights: if an arm had won, 10 weight files of that recipe,
refitted on data to 2026-11-30 by `e00740_bundle.py`, would be exported, with the serving inputs and
the inference code unchanged.

**One contrast excludes 0: C3, so at equal ENS history, pre-training lowered the CRPS at days 0 to
5.** Arm O scored 10.353 and R3L 10.025 points at days 0 to 5 at series 28. At series 27, C3 is -0.091
and its interval contains 0.

![The five planned contrasts at both series](contrasts.svg)

![CRPS by lead day for the three arms and the two baselines](crps_by_lead_day.svg)

## Days 0 to 5 decide; days 6 to 13 show the same gap

**The plan named days 0 to 5 as the deciding lead band, because the ENS irradiance forecast is
close to climatology beyond day 6, and C2 at days 6 to 13 shows a gap of the same size.** C2 is
-0.136 points and C1 is -0.134, so the predicted smaller gap at days 6 to 13 is not shown. The
readout with climatological weather replaces the 14 ENS columns at days 6 to 13 by
month-by-half-hour climatology. On the 8 selection months it raised the CRPS at series 28 by 0.78
(O), 0.80 (R3L), and 0.85 points (R3), each with a 95% interval that excludes 0, and at series 27
it moved no arm (-0.08 for each). On the 4 confirmation folds the series 28 readout reverses sign
(-0.20, -0.21, and -0.21) and moves no arm, and at series 27 it moves arms O (+0.17) and R3L
(+0.25). On all 12 folds it moves no arm at either series (series 28: +0.44 to +0.48). The
readout therefore does not settle whether the long-lead ENS weather carries information, and at
series 27 the plan reads C2 as shape and calibration rather than solar physics.

![The climatological-weather readout at days 6 to 13](climatology_readout.svg)

## Per-month contrasts

**At series 28, the winter advantage of ENS-only training over R3 sits in the longer ENS history
(C4), while pre-training at equal history (C3) helps in 11 of 12 months.** These per-month values
use every valid time of each fold, have no intervals, and were read after the scores, so they are
post hoc and a hypothesis for a later experiment. C1 (O minus R3, days 0 to 5) is -0.40, -0.70, and
-0.75 in November, December, and January, +0.05 and +0.04 in February and March, +0.53, -0.05, and
+0.27 in April, May, and June, and +0.76, +0.31, +0.14, and -0.04 in July to October (the last 4
are confirmation folds). C3 is positive in every month except January (-0.12), including
+0.34 in November and +0.59 in December. C4 (R3L minus R3, all leads) is -0.62, -1.02, and -0.26 in
November to January and +0.05, -0.44, and +0.06 in April to June. The cold winter nights agree:
at series 28, R3L scores 11.835 and O 11.877 against 12.514 for R3, so the two arms with the long
ENS history are better and pre-training at equal history changes little (O minus R3L is +0.04).

![Per-month contrasts of the 5 planned contrasts](contrasts_by_month.svg)

## Scores in detail

**The three arms score within 0.5 points of each other in every column, and all three beat
climatology and the manual heuristic by 2 to 3 points at series 28 and 0.8 to 1.5 at series 27.**
The table gives the CRPS on the 8 selection months, in points of capacity.

| Series | Arm | Days 0 to 5 | Days 6 to 13 | All leads | 09:00 to 15:00 UTC | Rest of the day |
|---|---|---|---|---|---|---|
| 28 | O (ENS only) | 10.353 | 14.306 | 12.583 | 14.899 | 11.811 |
| 28 | R3L | 10.025 | 14.192 | 12.376 | 14.560 | 11.648 |
| 28 | R3 (control) | 10.487 | 14.441 | 12.718 | 14.906 | 11.989 |
| 28 | Climatology | 14.754 | 14.821 | 14.792 | | |
| 28 | Manual heuristic | 15.533 | 15.780 | 15.672 | | |
| 27 | O (ENS only) | 10.734 | 11.780 | 11.324 | 12.535 | 10.920 |
| 27 | R3L | 10.825 | 11.803 | 11.376 | 12.437 | 11.023 |
| 27 | R3 (control) | 11.019 | 11.831 | 11.477 | 12.573 | 11.112 |
| 27 | Climatology | 12.291 | 12.233 | 12.258 | | |
| 27 | Manual heuristic | 12.810 | 12.862 | 12.839 | | |

## Forecasts look believable

**The medians of the two new arms are smoother than the readings, but less smooth than R3 at series
28.** The mean absolute second difference of the median at days 0 to 5 is 2.28 (O), 2.17 (R3L), and
1.70 (R3) points at series 28, against 7.94 for the readings and 1.63 for climatology. At series 27 the
values are 1.63, 1.67, and 1.54 against 4.70 for the readings. The window-edge excess at 09:30,
12:30, and 15:30 UTC is 0.127 (O), 0.098 (R3L), and 0.139 (R3) at series 28, and -0.187, -0.118, and
-0.074 at series 27, against 0.013 and -0.316 for the cleaned readings and 0.292 and -0.239 for
climatology, so no arm jumps at the window edges. The example forecasts below show a winter and a
summer day-ahead forecast and a full 14-day forecast for each arm at each series.

![Smoothness of the median](smoothness.svg)

![Example forecasts at series 28](forecast_examples_series_28.svg)

![Example forecasts at series 27](forecast_examples_series_27.svg)

## Checks

- **Median minus mean forecast (stored mean):** the median sits above the mean by 3.73 (O), 3.15
  (R3L), and 3.65 (R3) points of capacity at series 28, and by 2.84, 2.94, and 3.04 at series 27, so
  all three medians sit 3 to 4 points above the mean, and R3L's sits 0.5 points closer at series
  28.
- **Error of the median beside every CRPS contrast:** the contrast on the mean absolute error of the
  median has the same sign as the CRPS contrast in all 10 planned contrasts on the selection months.
  The normalised MAE of the median at series 28 is 29.107 (O), 28.500 (R3L), and 29.298 (R3) percent
  of capacity, and at series 27 24.761, 25.018, and 25.365.
- **Tails (selection months, percent of readings):** at series 28 the below-q01 shares are 1.31
  (O), 1.20 (R3L), and 1.18 (R3) and the above-q99 shares 0.48, 0.42, and 0.60 (nominal 1). The
  below-q05 shares are 6.35, 6.01, and 6.63 and the above-q95 shares 5.68, 5.84, and 6.53 (nominal
  5). The q05 to q95 coverage is 88.0, 88.2, and 86.8 (nominal 90). At series 27 the below-q05
  shares are 4.73, 4.92, and 4.32 and the above-q95 shares 7.63, 7.14, and 8.17, so the upper tail
  is under-covered in every arm. Cold winter nights (December to February, 18:00 to 06:00 London
  time) score 13.566 (O), 13.663 (R3L), and 13.738 (R3) at series 27.
- **Seeds (selection months, single-seed CRPS, lowest to highest):** at series 28, O 12.509 to
  12.801 (standard deviation 0.095), R3L 12.188 to 12.584 (0.121), and R3 12.575 to 13.010
  (0.140). At series 27, O 11.230 to 11.582, R3L 11.284 to 11.597, and R3 11.400 to 11.918. R3's
  10-seed score, 12.718 and 11.477, equals experiment 750's.
- **Gates before the fits:** experiment 707's step check at 2023-06-27 and 2024-04-01 passed (the
  largest step was 1.1 standard deviations, dew point at 2024-04-01), the rebuilt training rows
  matched experiment 633's stored rows on the overlap with no value beyond tolerance, and the
  origin-time test ran on both new arms.
- **Controls:** arm R3's unmodified readout matches experiment 750's stored forecasts within
  2.3e-4 of capacity (tolerance 1e-3), and both new arms' hidden-power gates (every power reading
  from the cut-off on set to missing) passed with a largest quantile difference of 1.6e-6.
- **Audit triggers:** none fired, and no audit was run. (1) The controls passed. (2) C1's interval
  contains the predicted +0.05, and C3's point estimate is above 0. C4's point estimate lies outside
  the predicted band of 0.03 points, but its interval contains the band, so the result does not
  contradict the prediction. The per-month values and the cold winter nights point to the longer ENS
  history in winter as the explanation. That explanation is post hoc. (3) The CRPS and median-error
  contrasts agree in sign. (4) There are only 2 sites, so no leave-one-out check applies. (5) Every
  arm serves the same inputs, so no arm is nested by input, and the controls (reproduction gate
  2.3e-4, hidden-power gate 1.6e-6 of capacity) moved far less than any half-width. (6) The sister
  contrast on the same rows is experiment 740's arm R minus arm W at series 28, with a 97.5%
  half-width of 0.385. C1's 99% half-width of 0.554 is 1.44 times the half-width of that sister
  contrast, and C5 on all 12 folds, 0.388, is 1.01 times the same half-width. (7) No later
  experiment's design depends on this result yet.
- **Confirmation folds (2026-07 to 2026-10, decide nothing):** C1 is +0.293 at series 28 (interval
  -0.631 to +1.217) and C5 is +0.130, so the sign of O minus R3 flips relative to the selection
  months; R3L minus R3 (C4) is -0.086 (-0.583 to +0.411).
- **Reviews and triage:** see the pull request body.

![Training and validation losses, one fold and one seed per arm](loss_histories.svg)

## Lessons

- **At the 2 GSPs, 8 selection months cannot resolve a 0.05-point effect.** The month-block standard
  error of a contrast between two recipes is 0.07 to 0.21 points, and the 99% half-width is 0.30
  to 0.80.
- **At series 28, the winter advantage of ENS-only training comes from the longer ENS history in
  the per-month values, and pre-training at equal history helps in 11 of 12 months.** The values
  are post hoc, so a later experiment should pre-register the contrasts.
- **R3L is the best arm at series 28 in the selection months, but its interval contains 0 and its
  median is less smooth than R3's.**
- **ENS-only training is competitive at series 27, where arm O has the lowest selection CRPS
  (11.324), and every interval there contains 0.**

## Method

**The text below is the plan committed in `bb59ae549` before any fit, with the amendments listed in
"What changed after the plan".**

**We ask whether the grid supply point (GSP) neural network needs to learn from estimates of past
weather before it learns from weather forecasts.** The neural network forecasts the power at Bicker
Fen 132kV (series 28, D1) and Walpole 132kV (series 27, D6), the two substations where the
transmission grid feeds NGED's distribution network in this project. Today it trains in three
steps. It first pre-trains on ERA5 (the European Centre for Medium-Range Weather Forecasts'
(ECMWF's) reanalysis of past weather) and CAMS (the Copernicus Atmosphere Monitoring Service's
satellite estimate of sunshine). It then trains on about two years of ECMWF ensemble (ENS) weather
forecasts, and finally fine-tunes on the last 730 days of ENS forecasts, weighting recent days more.
The alternative trains on ENS forecasts alone, but on a longer ENS history, from 2021-10-01.

**Each GSP carries two to five times more embedded solar than a Primary substation, relative to its
capacity, so pre-training on measured sunshine could matter more here than it did at the
Primaries.** At the Primaries, [experiment
707](../00707-ens-backfill-pretraining-gain-against-ens-history-length/result.md) (pre-training gain
against ENS history length) found pre-training changed CRPS by +0.019 points at the six signed-MW
Primaries and -0.041 at the eight MVA-only Primaries. [Experiment
710](../00710-ens-only-one-shot-training-recipe/result.md) (an ENS-only training recipe) found the
ENS-only recipe `FTh90d-i` 0.034 points better at the six. This experiment ports experiment 710's
ENS-only recipe to the GSP network of [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the GSP retrain after series 28's
sign repair).

### Arms

- **R3, the control: experiment 740's arm R recipe, seeds 0 to 9, read from [experiment
  750](../00750-gsp-lag-network-ten-seeds/result.md) (ten seeds of arm R).** Step 1 pre-trains the
  whole neural network on ERA5 and CAMS pseudo-runs from 2019-09. Step 2 freezes the weather and
  date-time encoders, gives the mixer fresh weights, and trains on ENS rows with flat weights. Step
  3 fine-tunes from step 2 with the encoders still frozen and a 90-day half-life. Steps 2 and 3
  read the 730 days before the cut-off, bounded below by the start of the cached ENS summaries, so
  the first ENS run trained on is 2024-04-10 for every fold from 2025-11 to 2026-04.
- **O, ENS-only: no step 1.** Stage A trains the whole neural network from random weights, with
  every part trainable, on ENS rows with valid times from 2021-10-01 to the cut-off, flat weights,
  experiment 740's pre-training learning rate and epoch limit, and early stopping on the held-out
  weeks of the whole window. Stage A is an `ft`-stage network, so it trains `mixer_ft`, which reads
  the ENS spread and lead columns. Every monthly offset knot is a trainable parameter in stage A,
  as in experiment 572's `OffsetFtOnly`, because in an `ft`-stage network every knot but the newest
  is a frozen buffer that arms R3 and R3L fill from pre-training. Stage A's knots are copied into
  the stage-B network, and a test asserts that arm O's knots from 2021-10 to the cut-off are not
  all zero. Stage B is arm R3's step 3 unchanged: the same rows, the same 90-day
  half-life, the same frozen encoders, started from stage A's weights. This is experiment 710's
  `FTh90d` (an ENS stage on the long window, then a 90-day fine-tune) on the GSP network. Arm O
  trains without synthetic event injection, as arm R3 does.
- **R3L, the 3-step recipe on the same long ENS history as O.** Step 1 is experiment 750's stored
  pre-trained network of the same fold and seed, so R3L and R3 share step 1 exactly. Step 2 reads
  ENS rows from 2021-10-01 to the cut-off instead of the last 730 days. Step 3 is R3's. R3L
  separates the two changes that arm O makes at once: C3 (O minus R3L) is the effect of
  pre-training at equal ENS history, and C4 (R3L minus R3) is the effect of the longer ENS history
  with pre-training kept.

**The research plan's arm R3h is dropped, because arm R3 already fine-tunes with the 90-day
half-life.** The plan proposed R3h as "the 3-step recipe with the 90-day half-life" from experiment
710's `M1h90`. Experiment 740's `Spec` sets `half_life=90.0` for arm P5, which arm R uses
(`e00574_fit.py`), so R3h would equal R3. R3L takes its slot.

**The ENS history starts on 2021-10-01, not on 2020-10-15.** Experiment 710's `FTh90d` used
experiment 707's window F, which starts on 2021-07-20, after the lockdown flag ends (the calendar
input `covid` is 1 from 2020-03-23 to 2021-07-19). Walpole's monthly mean power was also negative,
winter included, from 2020-05 to 2021-09, a regime unlike any month since. Starting both series on
2021-10-01 keeps both periods out of the two new arms. The input caches are still built from
2020-10-15, so that a later experiment can test a longer window without a rebuild.

**The long window has its own held-out weeks, and the fine-tune keeps arm R3's.** The 730-day
window is set in `e00397_prep.WINDOW_DAYS` and `e00510_common.WINDOW_DAYS`, and `select_rows` draws
its held-out weeks from the last 730 days only. Arm O's stage A and arm R3L's step 2 use the same
84-day purge cycle (`e00422_prep.purge_masks`, anchored at 2024-04-01) over the whole long window:
days 77 to 83 of each cycle are held out, and days 62 to 76 and 0 to 8 are purged. Both new arms
use the same rule, and the 3-day embargo applies. Stage B and step 3 keep the 730-day window, the
held-out weeks, and the embargo of arm R3 unchanged.

**Every scaler stays arm R3's.** The input standardiser, the per-series target mean and standard
deviation, the pooled lag statistics, and the B1 column scale are the ones arm R3 fits on its own
730-day rows. The long-window rows are standardised with them, and a test asserts that each fold's
scalers are byte-equal to arm R3's. Arm R3L must do this, because its frozen encoders were pre-
trained on inputs scaled that way. Arm O does the same, so that the two new arms differ from R3 only
in the rows of the stage before the fine-tune.

**A 15-minute CAMS pre-training arm (R3c) is not part of this experiment.** Arm R3 pre-trains on
the pre-training matrices of experiment 564, which carry hourly CAMS. Pre-training on 15-minute
CAMS needs those matrices rebuilt, and it changes step 1, so experiment 750's seeds would no longer
be its control. The arm belongs in its own experiment, after the ship decision of 2026-12-08. This
session fetches the 15-minute CAMS that it, and research plan item E4 (GSP solar capacity), need
(see "Data").

### What pre-training could teach at long leads

**At days 6 to 13 the ENS irradiance forecast is close to climatology, so pre-training can help
there only through the parts of the response that do not depend on that day's forecast weather.**
The research plan's diagnostic found that ENS forecast shortwave correlates with PV_Live's anomaly at
only 0.28 at days 6 to 13, and that arm R's error has no slope on it there. The parts that remain
are the seasonal and daily shape of solar output, the temperature response of demand, and the
calibration of the spread. Days 0 to 5 therefore decide (C1), and days 6 to 13 (C2) are read for
those other routes.

**A readout with climatological weather tests whether either arm uses the long-lead weather at
all.** At days 6 to 13, each arm is scored a second time, prediction only, with its 14 ENS columns
(the mean and standard deviation of 7 variables) replaced by their month-by-half-hour climatology.
The climatology is the mean of each column over the fold's 730-day fine-tune rows at the series'
cell whose lead is at least 147 hours from the 09:00 native origin (days 6 to 13 only), by UTC
calendar month and half-hour of the day. The restriction applies to the mean columns and to the
standard-deviation columns, so that the replacement spread is as large as the spread of the rows it
replaces. Only the forecast weather at the valid time is replaced. The B1 thermal-lag and solar-gain
columns and the lag-time expected-weather table read weather from before the origin, so they keep
their real values. An arm "moves" when the 95% paired month-block interval of its
climatology-minus-real CRPS excludes zero. If neither arm moves, neither arm uses the long-lead
weather, and C2 measures shape and calibration, not solar physics. This readout is descriptive and
outside the family.

### Data

- **ENS summaries for D1 and D6, 00:00 UTC runs from 2020-10-15 to 2024-03-31 (1,263 runs; the
  2024-01-03 run is missing from the archive).** Built with experiment 707's `run_summary`, which
  reads the archive through the production `Nwp.scan_delta`, for the two GSP cells only, into this
  experiment's data folder, beside links to experiment 633's 944 summaries from 2024-04-01.
  Experiment 707 flags an ENS resolution upgrade on 2023-06-27 and a change of source on
  2024-04-01. Experiment 707's step check runs at both dates on D1 and D6 before any fit, and its
  result is reported.
- **Stop rule before any fit: a known-answer check.** On the overlapping runs from 2024-04-01 to
  2024-06-30, the new summaries for D1 and D6 must match experiment 633's stored summaries to
  1e-4 in every column. The training rows rebuilt over the new summaries must match experiment
  633's stored rows key by key on the overlap (`e00633_nodes.check_overlap`).
- **Training rows, B1 thermal-lag and solar-gain columns, and expected-weather tables** are rebuilt
  for D1 and D6 into fresh folders, never into experiment 633's or 740's, because
  `e00560_data.raw_table` loads any existing cache without checking its length.
- **Power** is experiment 740's arm R grid (series 28 negated), which starts on 2019-09-17. The
  `substation_zero` flags for 2020-10-15 to 2024-04-30 come from the cleaned power table's
  `drop_reason`, the source of experiment 398's flag file, which starts on 2024-05-01. On
  2024-05-01 to 2026-03-05 the derived flags must equal experiment 398's for series 27 and 28.
- **15-minute CAMS.** Experiment 744 (ENS half-hourly interpolation) has fetched the 15-minute
  CAMS series at the D1 and D6 points from 2019-09-01 to 2026-06-30. This session fetches the same
  two points from 2026-07-01 to 2026-11-30 from the Atmosphere Data Store (free; the account has
  accepted the licence), following the `data-download` and `data-validation` skills. The manager
  assigned this fetch to the session on 2026-12-04, for research plan item E4 and a later 15-minute
  pre-training arm. No arm here reads it.

### Measurement

- **Rows:** experiment 740's 243,437 scored rows per series (365 daily origins at 12:00 UTC, 14
  days ahead). The verdict reads the selection months only. The folds 2026-07 to 2026-10 are a
  confirmation reading: the ml-experiment skill keeps valid times from 2026-07-01 for a finalist,
  and this experiment departs from it as experiments 740 and 750 did, because the ship candidate's
  backtest covers all 12 folds and the brief compares against it there.
- **Power:** a rough estimate from experiment 740's seed gap of 0.18 points puts the seed
  half-width of C1 near 0.14 points, so the predicted 0.05 points may be undetectable, and the
  screen rule above applies. C4 is better powered, because R3L and R3 share step 1 at each seed.
- **Tails and cost:** cold winter nights (December to February, 18:00 to 06:00 London time) are
  reported beside the tail table. The avoidable-curtailment cost does not apply, because the GSP
  network forecasts no generators.
- **Lead days** count from the 12:00 UTC contract origin: days 0 to 5 are leads below 144 hours,
  and days 6 to 13 are leads from 144 hours.
- **Every input with a valid time carries only what was known at the origin.** The origin-time test
  of experiment 740 runs on both new arms, and the hidden-power gate (every power reading from the
  cut-off on set to missing) runs on one fold at seed 0 for each new arm.
- **Robust to a missing ENS run:** the training rows of the missing 2024-01-03 run are absent, and
  serving is unchanged from arm R.
- **Figures:** CRPS by lead day for the three arms with intervals, the four contrasts, the
  climatological-weather readout, example forecasts at both GSPs (a winter and a summer day-ahead
  forecast and one full 14-day forecast), the smoothness measure, and the training and validation
  losses of stage A or step 2 and of the fine-tune for one fold and one seed per arm.
- **What would ship if O or R3L wins:** 10 weight files of that recipe refitted on data to
  2026-11-30 by `e00740_bundle.py`, with the serving inputs, the bundle layout, and the inference
  code unchanged.

### Compute

- **Scoring** streams one arm and one fold at a time; the expected peak is under 4 GB (243,437
  rows, 13 levels, 10 seeds, float32). A per-phase time log records each job's device and times,
  and the manager gets a "fits starting" line.
- **CPU (cores 30-31):** the ENS summaries, training rows, B1 tables, and expected-weather tables
  for D1 and D6, about 4 CPU core-hours.
- **GPU (cores 8-15, one GPU process, 12 GB cap, after experiment 746 ends):** arm O's stage A (about
  three times arm R3's step-2 rows, every part trainable) and fine-tune, arm R3L's step 2 and
  fine-tune, the readouts, and the hidden-power gates, about 2.5 GPU-process-hours, with a stop line
  of 4. Experiment 740's fits peaked at 475 MB of GPU memory and 3.2 GB of RAM.

### Standing practices

- Followed: monthly refits; cleaned data (`substation_zero` flags, counts reported per fold); every
  fitted network and its loss history saved in the data folder; stored predictions reused
  (experiment 750's forecasts and pre-trained networks); origin-time inputs shown by a test;
  example forecasts and loss plots; tails; a per-phase time log; a code review and a smoke test
  before the first fit; draft pull request.
- Not applicable: the D15 and D18 cut (both series are GSPs); the few-fold screen (the arms are
  compared on the ship candidate's 12 folds); load-shift scenarios; the synthetic world gallery
  (nothing is simulated); anonymisation of generators (series 27 and 28 are substations).
- No calendar input beyond arm R's own, which every arm shares.

## What changed after the plan

- **The rebuilt rows lack a stored twin from 2025-07-01.** Experiment 633's stored rows end before
  the rebuilt matrix does, so 5,055 rows at D1 and 5,042 at D6 have no stored counterpart. The
  `rows` gate in `e00751_inputs.py` has a named, counted exception for them, recorded as
  `seam_2025_07_01` in `rows_overlap_check.json`. The probable cause, a build boundary in experiment
  397's stored rows, is not confirmed.
- **Stage B and step 3 read arm R3's stored rows, not the rebuilt rows, after the code review.** A
  row-digest guard (exit 4) and a gate that the B1 tables equal experiment 633's enforce this.
- **The fits ran on cores 30 and 31 and took 0.88 GPU-process-hours, against the 2.5 planned.**
- **Arm R3L's hidden-power gate reuses experiment 750's step 1**, because R3L and R3 share step 1.
- **The readout's lead restriction (at least 147 hours from the 09:00 native origin, days 6 to 13
  only) and its mean-and-spread sentence were added to the plan in commit `cf94823e0`, before the
  smoke run and the first fit.** The `size` field's list of reviews also changed after the plan.
- **The smoke run read the 2026-03 test month only to check its gates.**
- **The scorer's 09:00 to 15:00 UTC band was empty in the first report because of an integer
  overflow, which the write-up review found.** The scorer is fixed and every number here comes from
  the re-run, which left every other number unchanged.

## Files

- **Code:** `ml-experiments/00751-gsp-ens-only-against-era5-cams-pretraining/`: `e00751_common.py`,
  `e00751_fit.py`, `e00751_inputs.py`, `e00751_fetch_cams15.py`, `e00751_validate_cams15.py`,
  `e00751_score.py`, `e00751_stats.py`, `e00751_report.py`, `e00751_figures.py`, `gpu.sh`,
  `run_fits.sh`, and the tests `test_e00751_guards.py` and `test_e00751_stats.py`.
- **Reused code:** experiment 740's scripts and their closure, experiment 750's pre-trained networks
  and forecasts, and experiment 707's `run_summary`.
- **Data (private):** `data/ml-experiments/00751-gsp-ens-only-against-era5-cams-pretraining/`:
  `inputs/`, `arm_O/`, `arm_R3L/`, `arm_R3/`, `cams15/`, `scores/`, and `logs/`.
- **Figures:** the 8 SVG files beside this page.
