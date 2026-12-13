---
id: "00795"
slug: solar-network-trained-on-cams-and-era5-forecast-with-ens
title: >-
  Does a solar network trained on CAMS and ERA5 estimates of past weather and fed the ENS forecast
  have a smaller autumn bias and a smaller error than the same network trained on ENS, by more than
  a
  trailing bias correction achieves?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: finished
kind: other
date: 2026-12-12
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (a 15-minute CAMS extension, the
  analysis-weather inputs rebuilt from it, quantile tables per refit and seed, network state files,
  and per-epoch loss histories) in the data folder only. (2) More than one design would test the
  hypothesis: the plan fixes the training weather (15-minute CAMS plus ERA5), the control for a
  level
  effect (a trailing 28-day bias correction of the ENS-trained arm), and a second control (the
  ENS-trained network trained on short leads only) and asks the plan reviewer to challenge each.
  (3) Spans code from experiments 666, 742, 744, 745, 782, 788, 791, and 792. (4) Touches no serving
  path, no degradation rule, and no production package. (5) Changes no contract. Reviews: a fresh
  Opus review of this plan, of the download wrapper (passed), of the reused code (a diff against the
  reviewed commit), and of the write-up; the full tier (markers `code_review`, `smoke_review`, and
  `fixed_code_review`, each by a fresh Opus agent, recorded by the manager); the manager's audit;
  and a Sonnet prose review.
hypothesis: >-
  A solar network trained on estimates of past weather (15-minute CAMS irradiance and ERA5) and fed
  the ENS forecast at forecast time (arm A2) has a smaller bias and a smaller mean absolute error of
  its median than the same network trained and fed on ENS (arm E0), pooled over the first and second
  autumns and on a fresh confirmatory month, by more than a trailing 28-day bias correction of E0
  (arm E0B) achieves, meaning that A2 also has a smaller mean absolute error of its median than E0B
  and a bias no larger than E0B's. The mechanism is that the network learns the map from irradiance
  to power
  without learning the bias of the ENS irradiance in its training years.
  Pre-fit decision of 2026-12-13 (manager): the verdict `supported` decides the bias claim only. It
  requires that A2 does no harm on the mean absolute error (a point estimate of at least -0.20
  points against E0 and against E0B), and it does not test that A2 has a smaller mean absolute
  error than either control.
prediction: >-
  Written before any fit. M(arm, y) is the mean error of the median over September and October of
  autumn y, in points of capacity (positive when too high). (1) M(E0, year 1) is -2.4 (-4 to -1) and
  M(E0, year 2) is -8.4 (-10 to -6); both copy experiment 791's E0, because the recipe is unchanged
  and only the seeds differ. (2) M(A2, year 1) is +2.0 (-0.5 to +4) and M(A2, year 2) is -1.7 (-3.5
  to
  0); both copy experiment 791's A2, which used hourly CAMS, because 15-minute CAMS should change
  the training irradiance by little. (3) The block statistic B (the mean over months of the absolute
  monthly mean error) falls from about 5.5 for E0 to about 2.5 for A2, so the contrast on bias, in
  the development block D, is +3.0 (+1.0 to +4.5). (4) The contrast on the mean absolute error is
  smaller, because bias is a small share of the error: +0.4 (-0.2 to +1.2) points. (5) On November
  2026 the ENS-to-CAMS irradiance ratio is near 1.01, so A2's level should be about right: the
  contrast on bias is +1.5 (-1 to +4), the contrast on the mean absolute error +0.2 (-0.3 to +0.7).
  (6) The control E0B removes most of E0's level error, so A2 minus E0B is +0.8 on bias (-1 to +3)
  and +0.2 on the mean absolute error (-0.3 to +0.7). (7) Predicted verdict: `partly supported`,
  most likely because the harm guard fails or E0B matches A2; a near-zero contrast in year 1 (A2's
  +2.0 against E0's -2.4) is a further risk. (8) A2 trains on weather without forecast error, and
  the 11 inputs hold no lead time or ensemble spread, so A2's bands are likely too narrow at long
  leads: the harm guard on the continuous ranked probability score (CRPS) may fail (A2 minus E0 +0.3
  points, -0.2 to +1.0, over the 14 months of Y; the mean absolute error guard +0.2, -0.2 to +0.8),
  and
  the share of observations above the 99th percentile forecast is about 2% for A2 against about 1%
  for E0. The per-autumn
  bias contrast is +0.4 in year 1 (-1.5 to +2) and +6.5 in year 2 (+4 to +8). The condition of (d)
  most likely to fail is the harm guard, then the control. The ENS-to-CAMS ratio fell from 1.088
  (2024) to 1.040 (2025) to 1.009 (2026) in experiment 794, which would give A2 a positive
  error in year 1 and a negative one in year 2, as in experiment 791.
  Pre-fit note of 2026-12-13: the predictions above stay as registered. Under the no-harm rule the
  registered point predictions would map to `supported`, because E0B matching A2 on the mean
  absolute error no longer blocks (d). The predicted `partly supported` therefore rests on the harm
  guard and the interval widths alone.
decision_rule: >-
  Written before any fit. See the verdict mapping below, which is part of the decision rule. Rows
  are
  the daylight half-hours (sun at least 5 degrees up) of the six metered solar farms on 00 UTC runs,
  leads 12 to 347.5 hours, at refit age 0, in three blocks. D (development): origin months 2025-09,
  2025-10, 2026-09, and 2026-10. K (confirmatory): runs 2026-11-01 to 2026-11-27, scored once, after
  the D facts are committed. Y (harm guard): the 14 origin months 2025-09 to 2026-10, without
  experiment 788's data gap (origins 2026-06-17 to 2026-06-30, for which the observed power has a
  gap). Intervals resample the four origin blocks of each month (days 1 to 7, 8
  to 14, 15 to 21, 22 to month end) within each month, 20,000 resamples, one set of draws for every
  arm, seed 795, and every deciding and control interval inflates each draw's deviation from the
  point estimate by the square root of 4/3 (the small-sample correction of experiment 791's audit)
  and prints the uninflated interval beside it. Deciding contrasts (97.5%): the bias contrast and
  the
  contrast on the mean absolute error, E0 minus A2, on D and on K. Control contrasts (95%): the
  same two contrasts for E0B minus A2 on D and K. Harm guard (95%, inflated interval): A2 minus E0
  on the mean absolute error and on the continuous ranked probability score, over Y and also over
  the 10 months of Y outside D; the guard fails if either interval lies wholly above zero.
  Per-autumn bias contrast: the mean over the autumn's two origin months of |monthly mean error of
  E0| minus |monthly mean error of A2|, so that the D bias contrast is exactly the mean of the two
  autumns' values; the brief's variant (|M(E0, y)| minus |M(A2, y)|) is printed beside it. Each bar
  applies to the point estimate of the contrast, and a gain also needs the inflated interval to
  exclude zero. Smallest gain worth porting, because A2
  adds two training data sources to the production retrain and nothing at forecast time: 1.0
  points of capacity on the bias contrast. The contrast on the mean absolute error carries a no-harm
  limit instead of a bar: its point estimate, E0 minus A2, must be at least -0.20 points
  (about 1.3% of the second-autumn error of about 16 points). Pre-fit decision of 2026-12-13
  (manager): the expected interval half-width on that contrast is 0.65 points, so a gain on it
  cannot be decided at this sample size.
benchmark: >-
  Arm E0 (the 11-input network trained and fed on ENS, seeds 310 to 319), arm E0B (E0 with a
  trailing 28-day multiplicative bias correction), a second control E0S (E0 trained on leads 12 to
  35.5 hours only, run after the main arms), experiment 791's stored A2 on hourly CAMS
  (descriptive),
  the production-like 18-input network (experiment 788's reference R and experiment 792's C0,
  descriptive), a seed-split null, and a month-by-half-hour climatology on the same rows.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  The mean error of the median by origin month and the block statistic B (the mean over the block's
  months of the absolute monthly mean error), the mean absolute error of the median (MAE), and the
  daylight continuous ranked probability score (CRPS), each in points of stored effective capacity,
  with the q01, q05, q95, and q99 pinball losses and the share of observations above q99.
verdict: partly supported
best_arm: >-
  A2 (trained on CAMS and ERA5, fed ENS): mean absolute monthly error 1.69 points of capacity over
  the four autumn months, against 5.46 for E0, the same network trained and fed on ENS.
headline: >-
  A solar neural network trained on estimates of past weather and fed the ENS forecast has a smaller
  autumn bias than the same network trained on ENS (3.77 points of capacity smaller, 97.5% interval
  0.93 to 5.09), but its probabilistic forecast is worse (CRPS 0.56 points higher over 14 months,
  95% interval 0.42 to 0.71).
lessons: >-
  Training on past-weather estimates removes most of the autumn level error of the ENS-trained
  solar network, and the mean absolute error of the median is 0.31 points lower over 14 months
  (interval 0.07 to 0.55). The forecast bands
  get too narrow: the share of observations above the 99th percentile is 5.9% for A2 against 1.6%
  for E0. A trailing 28-day correction of E0 gets about half of the bias gain without any new
  training data, and in November 2026 its point estimate beats A2 on bias (the interval includes
  zero). The first autumn shows no clear bias gain,
  because A2 over-forecasts by 2.1 points there.
take_home_message: >-
  Training the solar forecast on estimates of past weather instead of past ensemble forecasts
  removes most of the second-autumn under-forecast, at the six metered solar farms. The forecast
  becomes less reliable at the edges, because its stated ranges are too narrow. A simple correction
  of the ensemble-trained forecast by its last 28 days of error closes about half of the bias gap,
  so the gain from the new training data alone is smaller than the 3.77 points of the headline.
production_status: candidate
adopted_in: none
advice:
  - >-
    Before adding to production a solar network trained on CAMS and ERA5 and fed ENS, add a spread
    correction
    (the bands are too narrow, with 5.9% of observations above the 99th percentile), then retest
    CRPS over the 14 months (the harm guard).
  - >-
    Compare any new solar bias fix with a trailing 28-day multiplicative correction of the
    ENS-trained network, because that control closes about half of the autumn bias gap without any
    new training data (the A2 against E0B contrast and the November 2026 contrast).
  - >-
    Do not read the autumn bias gain of A2 as stable: it over-forecasts by 2.1 points in the first
    autumn and under-forecasts by 1.3 in the second, which follows the ENS-to-CAMS irradiance ratio
    (the per-autumn bias contrast in the results).
  - >-
    Do not expect training on short leads only to fix the autumn bias: the network trained on leads
    12 to 35.5 hours shows no smaller bias than E0 (the E0S check).
---

We asked whether a solar neural network forecasts the power of six metered solar farms better when
the network trains on estimates of past weather than when the network trains on the ensemble weather
forecasts that the network is later fed. The estimates of past weather are CAMS irradiance (the
Copernicus Atmosphere Monitoring Service's satellite-derived irradiance, here at 15-minute
resolution) and ERA5 (the European Centre for Medium-Range Weather Forecasts' (ECMWF's) reanalysis
of past weather). The ensemble forecast is ENS, ECMWF's forecast of 51 members. Each month, from
2025-08 to 2026-11, we trained 10 networks on each kind of weather (a refit), and called the two
sets E0 (trained on ENS) and A2 (trained on CAMS and ERA5). Both are fed ENS at forecast time. We
scored the networks on September and October of 2025 and 2026 (the four autumn months, where an
earlier experiment found an under-forecast), on 14 origin months in all, and on November 2026. We
also scored E0 multiplied by a factor that corrects its error over the last 28 days (E0B). A2 has a
smaller autumn bias than E0, but its forecast ranges are too narrow, and the correction of E0 closes
about half of the bias gap. The networks and the training recipe are those of [experiment
791](../00791-solar-network-trained-on-cams-and-era5-autumn-bias/result.md) (the first test of
training on estimates of past weather), used unchanged.

**Training on estimates of past weather removes most of the autumn bias, but makes the probabilistic
forecast worse.** In the four autumn months, the mean absolute monthly error of the median forecast
is 1.69 points of capacity for A2 and 5.46 for E0. One point of capacity is 1% of a farm's effective
capacity. The difference is 3.77 points (97.5% interval 0.93 to 5.09). The registered bias bar is
1.0 point, and the difference passes it. Over the four autumn months, the mean absolute error of the
median is 0.31 points lower for A2 (interval -0.40 to +1.00), which is no harm but not a gain. Over
all 14 origin months, A2's continuous ranked probability score (CRPS, a score that rewards
well-calibrated forecast ranges; smaller is better) is 0.56 points higher than E0's (95% interval
0.42 to 0.71). The registered harm guard fails because both of its CRPS intervals lie wholly above
zero (over the 14 months, +0.42 to +0.71, and over the 10 months outside the autumn months, +0.37 to
+0.70). The verdict is therefore `partly supported`.

**The first autumn shows no clear gain.** The bias contrast is +0.35 points in the first autumn
(interval -2.02 to +2.23), because A2 over-forecasts by 2.1 points there while E0 under-forecasts by
2.4. The contrast is +7.19 in the second autumn (interval 2.80 to 8.53).

**A trailing correction of E0 competes with A2.** Against E0B, the bias contrast over the four
autumn months is +1.74 (interval -0.80 to +3.05), so A2 is not clearly better than the correction.

**November 2026 keeps the direction against E0 and reverses the order against E0B.** A2 against E0
has a bias contrast of +2.63 (interval +0.38 to +4.63), a contrast on the mean absolute error of
+0.11 (-0.83 to +0.64), and a CRPS contrast of -0.94 (-1.21 to -0.65). Against E0B, A2's mean error
is -6.01 points and E0B's is -1.65, a bias contrast of -4.35 whose interval (-7.44 to +0.26)
includes zero. Restricted to valid times from 2026-11-15, E0's mean error is -7.41 points and A2's
is -5.24.

**Terms.** Bias is the mean over a block's months of the absolute monthly mean error of the median
forecast, in points of capacity. A contrast is E0's score minus A2's, so a positive bias, error, or
CRPS contrast favours A2. The harm guard reports the reverse sign (A2 minus E0), so a positive
harm-guard value means A2 is worse. Block D is the four autumn months, block K is November 2026,
scored once after the facts for D were committed, and block Y is the 14 origin months from September
2025 to October 2026, without the data gap of experiment 788.

## Figures

![Error of the median by origin month](error-by-month.svg)

![Contrasts over the four development months](contrasts.svg)

![Error by lead day in each autumn](error-by-lead-day.svg)

![Training and validation loss](training-loss.svg)

![Day-ahead forecast and 14-day horizon of one run](example-forecast.svg)

## Results by arm

All numbers are points of capacity. B is the bias statistic, MAE the mean absolute error of the
median, and CRPS the continuous ranked probability score. Intervals are in
[`facts_dev.json`](facts_dev.json) and [`facts_confirm.json`](facts_confirm.json).

| Arm | B in D | MAE in D | CRPS in D | CRPS over 14 months | Above q99 in D | B in K | CRPS in K |
|---|---|---|---|---|---|---|---|
| E0: trained and fed on ENS | 5.46 | 15.27 | 7.91 | 7.09 | 1.55% | 8.63 | 6.65 |
| A2: trained on CAMS and ERA5, fed ENS | 1.69 | 14.96 | 8.54 | 7.65 | 5.85% | 6.01 | 7.59 |
| E0B: E0 with a trailing 28-day correction | 3.44 | 15.12 | 7.95 | 7.37 | 1.75% | 1.65 | 6.71 |
| A2B: A2 with the same correction | 1.53 | 15.06 | 8.82 | 7.88 | 10.81% | 4.77 | 7.44 |
| E0S: E0 trained on leads under 36 hours | 6.18 | 15.25 | 8.13 | 7.23 | 2.89% | 7.86 | 7.12 |

A well-calibrated forecast has 1% of observations above its 99th percentile. A2's share is 5.85% in
D and 15.55% in K, so its upper ranges are too low. The lower ranges of A2 are too high as well:
15.1% of its observations lie below the 5th percentile in D, where 5% is ideal. According to the
audit report, the share of observations between the 5th and 95th percentiles of the forecast is 68%
to 71% for A2 against 88% to 89% for E0. The month-by-half-hour climatology has a mean absolute
error of 16.29 points on the same rows.

## Checks

- **Median minus mean forecast.** E0's median sits 2.19 points below its own mean in D, against 0.07
  for A2, so part of the bias gain on the median is a change in the shape of the forecast
  distribution. The pooled figures hide any single farm, and neither the mean forecast nor the
  median minus the mean per farm was scored.
- **Mean absolute error beside the quantile scores.** The contrast on the mean absolute error is
  +0.31 (A2 better) and the CRPS contrast is -0.63 (A2 worse). These point in different directions.
  The same holds for A2 against E0B in D (MAE +0.16, CRPS -0.58), for K (MAE +0.11, CRPS -0.94), and
  over the 14 months (the MAE of A2 is 0.31 points lower, interval 0.07 to 0.55, while CRPS is 0.56
  points higher).
- **Triggers.** Trigger 3 (a quantile-score contrast and an error contrast that disagree) and
  trigger 2 (a result that contradicts its prediction, here the share above the 99th percentile)
  fired. The audit report is stored in the private data folder (`briefs/795_audit_2026-12-13.md`)
  and is not published. The audit rebuilt every headline number from the stored quantile tables with
  its own code, found no leakage in the checks it ran, and changed no result. Trigger 1 (a failed
  control), trigger 4 (leaving one farm out flips a sign), and trigger 5 (a nested arm beating the
  arm that contains it, or a null control moving the score) did not fire. Trigger 6 (a headline
  interval twice as wide or half as wide as a sister experiment's) and trigger 7 (a later design
  depends on this result) were not assessed. Leaving one farm out does not flip a sign: the bias
  contrast ranges from +3.03 to +4.90 and the contrast on the mean absolute error from +0.15 to
  +0.39. The seed-split null (E0 seeds 310 to 314 against 315 to 319) gives -0.02 on bias, interval
  -0.17 to +0.12.
- **All 10 seeds agree.** The bias contrast is positive in every seed (range +3.24 to +4.04) and so
  is the contrast on the mean absolute error (+0.12 to +0.49).
- **Short-lead control.** E0S (E0 trained on leads under 36 hours) has a bias contrast against E0 of
  -0.72 (interval -1.56 to +0.15), so training on inputs with little forecast error shows no bias
  reduction and does not explain A2's gain.
- **Known-answer fits.** E0 and A2 refitted at 2025-09-01 with seed 300 reproduce experiment 791's
  stored tables to a mean error difference of 0.0 points and the same 61,032 row keys.
- **Look-ahead.** The weather at each scored row is its own 00 UTC run at or before the origin.
  Training rows end 1 day before the refit. The design matrix equals experiment 792's.
- **15-minute CAMS.** The extension has no gap. Its hourly means differ from the hourly CAMS on
  daylight hours by 0.015 W/m² on average, and by 22.9 W/m² in the worst single hour. Its timestamps
  line up with the sun's elevation at a shift of 0 half-hours.
- **Predictions that held.** The plan predicted `partly supported` through the harm guard failing,
  and that is what happened. The predicted bias contrast in D (+3.0 points, interval +1.0 to +4.5)
  came out at +3.77. The predicted MAE contrast in D (+0.4, interval -0.2 to +1.2) came out at
  +0.31, and the per-autumn bias contrasts (+0.4 and +6.5) came out at +0.35 and +7.19.
- **Predictions that missed or held only partly.** The share of observations above the 99th
  percentile for A2 was predicted at about 2% and is 5.85% in D and 15.55% in K. The CRPS harm over
  14 months was predicted at +0.3 points (interval -0.2 to +1.0) and is +0.56, inside that interval.
  A2 against E0B on bias was predicted at +0.8 points (interval -1 to +3), without naming a block.
  The contrast is +1.74 in D, inside that interval, and -4.35 in K, outside it. Only the share above
  the 99th percentile is a clear miss. The audit found that the bands of A2 are too narrow across
  the whole distribution, not only above the 99th percentile.

**What the audit found.**

- **Where the bias gain comes from.** About 95% of the bias gain comes from the second autumn
  (September and October 2026). Leaving out one month at a time leaves a bias contrast of +2.5 to
  +5.2, and leaving out one farm at a time leaves +3.0 to +4.9, so no single month and no single
  farm carries the gain, although the second autumn as a whole does.
- **Lead.** The bias contrast at leads of days 0 and 1 is +0.68 points, a post hoc reading.
- **Bands.** The median of A2's forecast is a candidate for a later experiment, and A2's bands are
  not, because of the coverage figures above.
- **November 2026.** A2's share above the 99th percentile is 15.55% and E0's is 4.8%, so that month
  is hard for both arms, not only for A2.
- **Scope of the no-harm rule.** The no-harm rule on the mean absolute error was written after the
  result of experiment 791 (the first test of training on estimates of past weather) for the same
  months was known. The autumn block D repeats the months of experiment 791, so D is not a fresh
  test of that rule.

## Data bugs found and how they were corrected

- **Twilight irradiance.** The night-time check on the 15-minute CAMS inputs failed for elevations
  between -3 and -2 degrees, where irradiance is up to 0.0304 W/m² across the six farms. We relaxed
  the check to elevations below -3 degrees, which is not a correction of the data, and recorded the
  largest value of each farm in `checks.json`.
- **No other input bug was found.** The look-ahead, training-row, 15-minute alignment, and
  known-answer checks all passed on the first full run.

## What the next experiment should answer

**Does A2 with wider forecast ranges keep its bias gain and pass the CRPS harm guard?** A correction
could widen the ranges more at long leads. The inputs of the network trained on past weather hold no
ensemble spread or lead time, which may be why its bands are too narrow; this was not tested. A test
of the network with the five ensemble-spread columns of experiment 792's 18-input network, trained
on past weather, is one design to try. A comparison with E0B in a further month would help, because
one month, November 2026, set the order of A2 and E0B.

## What was not done

- **The mean forecast was not scored.** Only the median and the quantiles are scored, so the share
  of the bias gain that comes from the shape of the forecast distribution is not separated.

- **No second confirmatory month.** K is one month, so a verdict of `supported` could not have
  rested on it alone.

## Plan as registered before any fit

### Arms

Every fitted arm uses experiment 791's network and training regime unchanged.

- **E0, trained on ENS, forecasts with ENS.** E0 is the control. E0 trains on the ENS ensemble means
  of the 11 columns of experiment 791 and forecasts from the same columns of each run.
- **A2, trained on CAMS and ERA5, forecasts with ENS.** A2 is the candidate. A2 trains on each
  training half-hour's analysis weather: 15-minute CAMS irradiance averaged to the half-hour, ERA5
  temperature, wind, dew point (giving relative humidity), pressure, and precipitation, plus the
  physics-lite power (a closed-form photovoltaic power estimate from irradiance, temperature, and
  wind) and the Faiman cell temperature (the module temperature from the Faiman heat-balance
  formula) recomputed on that irradiance, and the sun's position. At forecast time A2 reads exactly
  E0's ENS inputs for the run.
- **E0B, E0 with a trailing bias correction.** For each farm and run, every quantile and the mixture
  mean of E0 are multiplied by r, the ratio of observed power to E0's seed-averaged median summed
  over that farm's daylight half-hours whose valid time lies in the 28 days ending 1 day before the
  origin (run time plus 12 hours), taken from every stored E0 forecast whose run is before the
  origin. r is clipped to [0.5, 2.0], set to 1 when the window has under 50 daylight rows, and the
  result is capped at the capacity as E0's tables are. The same correction applied to A2 (A2B) is
  descriptive.
- **E0S, E0 trained on short leads only (second control).** E0 trained on rows with leads 12 to 35.5
  hours, which tests whether A2's gain comes from training on inputs with little forecast error and
  not from the analysis source. It is run after the main arms.
- **Descriptive rows.** A2h (experiment 791's stored A2 on hourly CAMS, development months), P (the
  production-like 18-input network: experiment 788's reference R and experiment 792's C0), a
  seed-split null (E0 seeds 310 to 314 against 315 to 319 through the same bootstrap), and the
  month-by-half-hour climatology.

### Design

- **Refits.** 16 first-of-month refits, 2025-08-01 to 2026-11-01, 10 seeds each (310 to 319), two
  families (E0 and the network trained on analysis weather that arm A2 uses), so 320 fits, plus two
  known-answer fits. The 2025-08-01 refit exists only so that E0B has E0 forecasts in the 28 days
  before the September 2025 origins.
- **Data.** ENS inputs and observed power are experiment 792's tables. The analysis half-hours are
  experiment 791's, with `ghi_mean`, `pl_mean`, and `cell_mean` replaced by values built from
  15-minute CAMS (the mean of the two 15-minute rows ending at the half-hour's stamp minus 15
  minutes and at the stamp, then experiment 666's `physics_lite` on that irradiance and the table's
  temperature and wind). The 15-minute CAMS is the shared file to 2026-07-01 and an extension
  fetched for this experiment (six requests, validated; `review/download_review.md` records the
  wrapper's review).
- **Look-ahead.** Every scored row's ENS inputs come from its own 00 UTC run at or before the
  origin; the design matrix scored for A2 and E0 is byte-identical to the 11 ENS columns of
  experiment 792's table; every training row has a valid time before the refit minus one day and a
  run before the refit; E0B's window uses only valid times at least one day before the origin and
  runs before the origin. A check script asserts each, row by row, and prints one example per block.
- **Known-answer controls.** A2 refitted at 2025-09-01 with seed 300 on experiment 791's hourly
  analysis tables must reproduce experiment 791's stored table
  `fits/A2/refit=2025-09-01_seed=300.parquet`, with the month's mean error within 0.10 points and
  the same row keys, because A2's loader and training function are new code. E0 refitted at
  2025-09-01 with seed 300 on experiment 792's tables must match experiment 791's stored table: the
  month's mean error within 0.10 points and the same keys.

### Further design notes

- **K shares weather with D.** The October 2026 origins in D already score both arms on valid times
  into mid-November, so K is fresh in its origins but not in its weather. K is also printed
  restricted to valid times from 2026-11-15 00:00 as a descriptive row.
- **One bootstrap object.** One resampling object spans all 15 origin months (2025-09 to 2026-11)
  with D, K, and Y as column subsets, which gives each subset valid marginal draws. August 2025 is
  not scored. June 2026 keeps about 2.3 usable blocks after the data gap, so the inflation
  understates that month's variance. B is a mean of absolute values and biases its intervals against
  A2 when A2's monthly error is near zero, so the signed contrasts are printed beside every B
  contrast.
- **E0B details.** The window runs from 28 days before the origin to 1 day before the origin, both
  inclusive. The ratio r multiplies all 11 quantiles and the mixture mean. The 50-row floor counts
  daylight half-hours (farm and valid time, not runs). E0B reads recent observed power, which A2
  does not.
- **A2's stopping window.** A2 stops early on analysis-fed validation rows, so the epoch is chosen
  for analysis inputs. A2's per-epoch loss on ENS-fed rows of the same window is logged as a
  descriptive check. No early-stopping variant arm is run.
- **Production caveat.** The 1-day refit gap suits CAMS (1 to 2 days late), but the final ERA5
  reanalysis arrives about 5 days late, so a production version would either use a longer gap or
  train on the preliminary release (ERA5T).
- **Printed diagnostics.**
- The ENS-to-CAMS irradiance ratio by month (2024-04 to 2026-11) beside S_y.
- The bias of the median by day band of lead per arm.
- The leave-one-farm-out range of both D contrasts (counts and ranges only).
- The median minus the mean forecast per arm.
- The experiment 791 cut (valid times to 2026-10-31 23:00) as a check against 791's numbers.
- The 95% intervals of the per-autumn readings.
- The contrasts of E0S against E0 and against A2.
- A check that the 15-minute CAMS stamps line up with the sun's elevation.
- The per-seed rule uses only seeds finished for both families at every refit and needs 80% of them
      (8 of 10 when all finish).
- **CAMS extension.** The 15-minute CAMS extension passed its validation: no gap, and hourly means
  of four rows differ from the hourly CAMS on daylight hours by 0.015 W/m² on average, against a
  limit of 1 W/m² on the mean.
- **Expected interval widths.** The registered bootstrap (inflated, 97.5%) on experiment 791's
  stored E0 and A2 tables over the same four development months and valid times to 2026-10-31 gives
  a half-width of 2.28 points for the bias contrast and 0.65 points for the contrast on the mean
  absolute error (`scores/facts_power_check_791.json`). A gain on the bias contrast therefore needs
  a point estimate above 2.28, and a gain on the contrast on the mean absolute error needs one above
  0.65, so the mean absolute error cannot be decided at this sample size. Pre-fit decision of
  2026-12-13 (manager): the deciding condition is the bias contrast, and the contrast on the mean
  absolute error is a no-harm condition (point estimate at least -0.20 points). A point estimate
  above +0.20 is reported as a bonus line, not required.
- **No hourly fallback.** The 15-minute CAMS extension passed its validation, so the plan has no
  fallback to hourly CAMS, and the code contains none.
- **Origin 2026-11-27 may drop out of K.** Experiment 792's base rows keep only origins whose whole
  348-hour horizon is observed, so the last origins of November 2026 can drop out of the
  confirmatory month. The origins scored are listed in `facts_confirm.json`.
- **Holdout rule.** The ml-experiment skill's rule that no experiment scores a valid time on or
  after 2026-07-01 does not apply to the solar farms, because the maintainer decided on 2026-12-05
  to use data to November 2026.

### Verdict mapping (first match)

- **(a) `invalid`:** any leakage found.
- **(b) `inconclusive`:** a control fails (a look-ahead assertion, a known-answer refit of E0 or of
  A2, the 15-minute CAMS validation), fewer than 3 non-empty blocks in a scored origin month, fewer
  than 3 finished seeds of either family at a refit, or the stop line is reached before every
  deciding fit exists.
- **(c) `refuted`:** a loss on the bias contrast or the contrast on the mean absolute error in D.
- **(d) `supported`:** all of: a gain on the D bias contrast of at least 1.0 point, and a D contrast
  on the mean absolute error (E0 minus A2) of at least -0.20 points in point estimate (pre-fit
  decision of 2026-12-13, manager; a point estimate above +0.20 is a bonus line); the per-autumn
  bias contrast positive in both autumns (point estimates); the K bias contrast at least zero and
  the K mean-absolute-error contrast at least -0.20 in point estimate, neither a loss; the control
  shows a point estimate of at least -0.20 against E0B on the mean absolute error and no loss on the
  bias contrast, both in D; the harm guard passes (none of its four intervals lies wholly above
  zero); and the D bias contrast favours A2, and the D contrast on the mean absolute error is at
  least -0.20, in at least 8 of the 10 per-seed readings.
- **(e) `small gain`:** every condition of (d) holds except that the bias bar of 1.0 point is
  missed.
- **(f) `partly supported`:** a gain on a D contrast, but (d) and (e) fail for any reason except a
  confirmatory loss. The verdict sentence names every failed condition.
- **(g) `not supported`:** neither D contrast is a gain, or a D gain is contradicted by a loss on a
  K contrast.

"A gain" means the inflated interval excludes zero in A2's favour, and "a loss" means it excludes
zero against A2. The second control E0S and the descriptive rows decide nothing. A loss against E0B
on either D contrast gives at most (f), with the reading "a trailing bias correction gets as much"
and `production_status: not-for-production`. Where the case table below and this list disagree, this
list governs.

**Opposite signs across the two autumns.** M(arm, y) is the mean of the monthly mean errors of
September and October of year y, and S_y = M(A2, y) - M(E0, y).

| Case | Example | Effect on the verdict |
|---|---|---|
| A2 closer to zero in both autumns, same sign as E0 | A2 -1, E0 -3 (year 1); A2 -2, E0 -8 (year 2) | Allows (d). |
| A2 closer to zero in both autumns, but A2's own error changes sign | A2 +2.3, E0 -2.4 (year 1); A2 -1.7, E0 -8.4 (year 2) | Allows (d); the verdict sentence must say A2's level is not stable from year to year, and the advice names the ENS-to-CAMS irradiance ratio as the monitor. |
| A2 closer to zero in one autumn, further in the other | bias contrast negative in year 1, positive in year 2 | Blocks (d) and (e); at best (f) "gain in one autumn only". |
| The shift S_y has opposite signs in the two autumns | S_year 1 < 0, S_year 2 > 0 | A2 is not a consistent upward correction of E0; report it; the verdict follows the other rows. |
| A2 further from zero in both autumns | bias contrast negative in both | (c) if a D contrast is a loss; (g) if neither D contrast is a gain; (f) if the contrast on the mean absolute error is a gain. |
| D gain, but K contradicts it | D bias gain, K bias loss | (g), also when every other condition of (d) holds. |
| D gain, K points the same way without a gain | K bias contrast positive, interval includes zero | Allows (d); K is a one-month check. |

No arm, threshold, month, or row filter changes after the first score of a block; a later reading is
labelled post hoc and reported after the registered one.

### Previous experiments that trained on estimates of past weather

- Experiments [1](../00001-era5-trained-stage1a-vs-ens-trained/result.md) (ERA5-trained stage 1a
  against ENS-trained, solar mean absolute error -0.57, supported to day 6),
  [12](../00012-solar-wind-stage1a-inputs-cams-and-training-start/result.md) (CAMS-trained against
  ERA5-trained, solar -0.140, inconclusive), and
  [20](../00020-solar-wind-stack-cams-stage0-spread-margin/result.md) (the full stack with CAMS,
  solar +0.035, no change) trained on analysis weather and fed ENS with the XGBoost staged recipe,
  on 53 Tuesday runs from July 2025 to June 2026. They cover the first autumn only and never scored
  the autumn bias.
- This experiment adds experiment 745's neural network, the second autumn, a confirmatory month, and
  a bias-correction control. [Experiment
  791](../00791-solar-network-trained-on-cams-and-era5-autumn-bias/result.md) is its direct
  predecessor, and [experiment 794](../00794-surface-irradiance-drift-of-ens-and-cams/result.md)
  gives the mechanism (the ENS-to-CAMS irradiance ratio fell from 1.088 in 2024 to 1.009 in 2026).

### Advice followed and standing practices

- **Followed.** Experiment 792's advice to include a control for a level or recency effect (E0B and
  E0S), to score a one-month confirmatory block only as a check against harm (K), and experiment
  791's advice to test the ENS-fed analysis-trained network as a production candidate. Experiment
  791's audit, which found that the four-block bootstrap understates variance, gives the inflation.
- **Standing practices.** Monthly refits; cleaned data (the `substation_zero` flags enter through
  experiment 666's observed power); a per-phase time log; saved models and loss histories; a
  climatology row; tails and the median-minus-mean check; example forecast plots; draft pull
  request; no `# ty: ignore` in new code except the two the `ty` rules force on imported modules
  without stubs.
- **Departs from.** None.

### GPU and CPU estimate, memory, and stop lines

- **GPU.** 320 fits at 23 s each, plus the two known-answer fits, is about 2.1 GPU-process-hours;
  plan on 2.5. The second control E0S adds about 160 fits and 1 GPU-process-hour. Warn the manager
  at 4 GPU-process-hours and stop at 6. At most three GPU processes, each in its own `systemd-run`
  scope with `MemoryMax=12G` on cores 14 to 19.
- **CPU.** About 3 CPU-process-hours for the inputs, the checks, and the scoring; warn at 4 and stop
  at 6. Scoring streams one refit at a time; the expected peak is under 8 GB (about 700,000 rows per
  arm, 11 quantiles, 10 seeds read one at a time).
- **Wall clock.** Tell the manager if the fits have not finished by 2026-12-13 06:00 UTC.

## Method

- **Architecture.** The network is experiment 745's mixture-density network: two hidden layers of 64
  units, three Gaussian components around the physics-lite power, and 11 quantiles.
- **Architecture (inputs).** The 11 columns are irradiance, 2 m temperature, 10 m wind speed,
  relative humidity, precipitation, surface pressure, the physics-lite power, the Faiman cell
  temperature, the sun's elevation, and the sine and cosine of its azimuth.
- **Training regime.** Fitting follows experiment 782: AdamW, the negative log-likelihood loss, 20
  epochs, a 61-day stopping window, a 1-day refit gap, and the capacity scale of experiment 666.
- **Training schedule.** There are 16 monthly refits from 2025-08-01 to 2026-11-01 and 10 seeds (310
  to 319) of two families (E0 and the network trained on analysis weather for A2), so 320 fits, plus
  the 160 fits of E0S and two known-answer fits. All fits took 2.5 GPU-process-hours, of which about
  2.3 were the main fits.
- **Training weather.** E0 trains on ENS ensemble means. A2 trains on estimates of past weather
  (analysis weather): 15-minute CAMS irradiance averaged to the half-hour and ERA5 temperature,
  wind, dew point, pressure, and precipitation.
- **Measurement.** Scored rows are the daylight half-hours (sun at least 5 degrees up) of the six
  farms on 00 UTC runs at leads 12 to 347.5 hours, and truth is the farm's observed power in points
  of its effective capacity. The 14 origin months of block Y hold 680,326 scored rows, and the 15
  origin months with November 2026 hold 706,499. Intervals resample four origin blocks per month
  with 20,000 resamples, widened by the square root of 4/3, at 97.5% for deciding contrasts and 95%
  elsewhere.
- **Verdict.** The registered verdict mapping above decides. `supported` needs the mean absolute
  error contrast (E0 minus A2) at no less than -0.20 points, a rule fixed on 2026-12-13 before any
  fit. The bias bar is 1.0 point and the no-harm limit is -0.20 points.

## Files

- `e00795_common.py` in the experiment's code folder,
  `ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/`: paths,
  constants, and the bars.
- `e00795_fetch_cams15.py` and `e00795_validate_cams15.py`: fetch the 15-minute CAMS extension and
  validate it against hourly CAMS.
- `e00795_inputs.py`: rebuilds the analysis half-hours from 15-minute CAMS.
- `e00795_solar_fit.py`: fits E0, A2, and E0S; `e00795_phases.sh` runs the chain with its review
  gates.
- `e00795_checks.py`: look-ahead, known-answer, keys, and verdict-mapping checks.
- `e00795_score.py`: scoring, intervals, and the verdict; `post/e00795_charts.py` draws the figures.
- `facts_dev.json` and `facts_confirm.json` in this folder: the printed numbers of the two blocks.
- Data (never committed):
  `data/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/` holds
  `inputs/`, `fits/`, `models/`, `scores/`, `checks.json`, `time_log.csv`, and `review/`. The
  experiment reads the tables of experiment 792 (extra ENS weather inputs) and the analysis tables
  of experiment 791.
