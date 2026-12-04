---
id: "00753"
slug: gsp-pvlive-auxiliary-target-and-clipped-solar-column
title: >-
  Does predicting PV_Live's solar load factor during pre-training, or feeding the grid supply point
  neural network an explicit clipped solar column, lower its CRPS at Bicker Fen?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores 240 pre-trained, 240 step-2, and 240 fine-tuned networks
  (2 arms, 12 folds, 10 seeds) and their forecasts at 13 levels, plus 4 gate fits; (2) more than
  one design is defensible (where the auxiliary head acts, how the solar load factor is defined);
  (3) it runs experiment 740's reviewed scripts through a new network class and a new launcher,
  and the import closure (experiment 669 and the 24 experiments under it) cannot be named without
  searching; (4) it touches no serving path and no degradation rule; (5) it changes no contract.
  The manager's brief sets the reviews: an Opus plan review, an Opus code review, a second Opus
  review of the fixed code before the long run, a review of the write-up against the printed
  report, a prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 740's arm R (the lag-enabled mixture-density neural network at series 28, Bicker Fen
  132kV, D1, and series 27, Walpole 132kV, D6) forecasts series 28 better at days 0 to 5 if (X) its
  pre-training also predicts PV_Live's solar load factor for the grid supply point's region, or (S)
  it reads an explicit solar load factor derived from the ensemble-mean shortwave radiation, with a
  learnable soft clip per grid supply point. Arm R misses about a third of the ensemble-forecast
  solar response at Bicker Fen, and the unmetered solar there is 1.4 to 1.6 times the DC capacity
  that PV_Live reports.
prediction: >-
  Written before any fit. At series 28, on valid times before 2026-07-01 and leads 0 to 5 days
  from the 12:00 UTC relabelled origin, each arm lowers the 13-level CRPS by at least 0.05 points of
  capacity against arm R's stored 10 seeds. Over all leads, each gain is under 0.05 points. The
  origin-known error slope (the slope of the median's error on the ensemble-mean shortwave
  anomaly) moves towards zero.
decision_rule: >-
  Two primary contrasts, each the 13-level CRPS of an arm's 10-seed quantile average minus the
  control's, at series 28, leads 0 to 5 days, valid times before 2026-07-01 (8 origin-month
  blocks): CX is arm X minus arm R, and CS is arm S minus arm R. The control is experiment 750's
  stored 10 seeds of arm R. Each interval is point plus or minus 2.2414 times the square root of
  the sum of the data variance (a month-block bootstrap of the per-row contrast, 20,000 resamples)
  and the seed variance (the delete-one-seed jackknife variance of each arm's 10-seed CRPS, summed
  over the arm and the control), at 97.5% (a Bonferroni correction over the 2 contrasts). Verdict
  map for each arm: supported if the interval's upper bound is below 0 and at least 7 of the 10
  seed pairs (arm seed i minus control seed i) are below 0; refuted if the lower bound is at or
  above 0; inconclusive otherwise. The size prediction is scored separately: met if the upper bound
  is at or below -0.05, failed if the lower bound is above -0.05, and not shown otherwise. Two
  known-answer gates come first (see "Stop rules").
benchmark: >-
  Experiment 750's stored arm R, seeds 0 to 9, 12 folds, 13 levels (not refitted). Also
  month-by-half-hour climatology and the production manual heuristic, as experiment 740 stored them
  for arm R.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median
  (percent of capacity), the MAE and mean error of the median in MW, q05 to q95 coverage, and q01,
  q05, q95, and q99 coverage and pinball loss, per series, by lead band and by month.
date: 2026-12-04
verdict: inconclusive
best_arm: >-
  Neither arm is supported. Arm S (the clipped solar column) and arm X (the auxiliary PV_Live
  target) both scored about 0.05 points of capacity better than the control at series 28, with
  10-seed CRPS (continuous ranked probability score, in percent of capacity) of 10.043 for arm S,
  10.044 for arm X, and 10.092 for the control, on the primary rows. The contrasts are -0.0488
  (97.5% interval -0.1492 to +0.0516) for arm S and -0.0476 (-0.1754 to +0.0802) for arm X, and
  both intervals contain zero.
headline: >-
  At series 28 (Bicker Fen 132kV, D1), leads 0 to 5 days, valid times before 2026-07-01, arm X
  minus the control (CX) was -0.0476 points of capacity (97.5% interval -0.1754 to +0.0802, 7 of 10
  seed pairs below zero), and arm S minus the control (CS) was -0.0488 (-0.1492 to +0.0516, 9 of 10
  pairs below zero). Both verdicts are inconclusive, and the size prediction (a gain of at least
  0.05 points) is not shown for either arm. At series 27 (Walpole 132kV, D6), CX was -0.0507
  (-0.2816 to +0.1801) and CS was -0.0099 (-0.2470 to +0.2271). Neither arm moved the error that
  the hypothesis targets: the median stays about 35.5 points of capacity from the reading in the
  top decile of PV_Live's load factor for the control and both arms.
lessons: >-
  The solar mechanism did not engage. In the top decile of PV_Live's load factor at series 28, the
  median sits about 35.5 points of capacity (60.7 MW) from the reading for the control (-35.511),
  arm X (-35.516), and arm S (-35.539). The error slope on the ensemble-mean shortwave anomaly moved
  from -0.0804 (control) to -0.0784 (arm X) and -0.0770 (arm S) MW per W/m2, about 3% to 4%, and the
  plan's yardstick of -0.04 was missed. The clip of arm S is active on a median of 0.002 of
  daylight test rows at series 28 and 0.000 at series 27 (maximum 0.041), and the fitted clip level
  moved from 0.769 up to medians of 0.836 and 0.870, so arm S is in effect one extra solar column.
  The point gains sit in the darkest months (arm X: -0.188 in 2025-11 and -0.185 in 2025-12; +0.077
  in 2026-06), and arm S loses in April to June (+0.030, +0.049, +0.046), the months a solar change
  should help. Arm S raises the window-edge excess of the median at series 28 from +0.160 to +0.246
  points, and arm X worsens the top decile at series 27 (CRPS +0.104, mean absolute error +0.375).
take_home_message: >-
  Teaching the grid supply point neural network to predict PV_Live's solar output during
  pre-training, or giving it an explicit solar column with a clip, did not make the forecast
  better in a way this year of data can show: each arm scored about 0.05 points of capacity better
  at Bicker Fen (series 28), which is well inside the 0.12-point margin that seed noise sets. The
  evidence also says the gain is not the solar effect that was intended, because the error in the
  sunniest hours did not change, the clip almost never acted, and the gains came in November and
  December. A later experiment on Bicker Fen's solar under-forecast should change the weather
  input itself rather than add a solar column or a solar target to the same weather.
advice:
  - >-
    Do not add PV_Live's load factor as a second pre-training target, or a clipped solar column, to
    the grid supply point neural network expecting a gain at Bicker Fen: both verdicts are
    inconclusive and neither changed the error in the top decile of PV_Live's load factor (CX, CS,
    Checks).
  - >-
    Read the top-decile error of PV_Live's load factor as the first check of any change meant to fix
    the solar under-response at Bicker Fen, because a CRPS gain of 0.05 points arrived with that
    error unchanged at about 35.5 points of capacity (Checks, top decile).
  - >-
    Set a clip's starting level from the data before testing whether a clip helps, because arm S's
    clip level moved up from 0.769 to 0.836 and 0.870 and bound on about 0.2% of daylight rows at
    series 28, so the arm tested an extra column and not a clip (Checks, clip level).
  - >-
    Plan a grid supply point contrast against the 10-seed control with a margin of at least 0.12
    points at series 28 and 0.15 at series 27, because contrasts of about 0.05 points with 9 of 10
    seed pairs below zero still gave intervals that contain zero (Verdict).
  - >-
    Report the window-edge excess of the median for any arm that reads experiment 633's ensemble
    summaries more directly, because arm S raised it from +0.160 to +0.246 points at series 28
    (Checks, window edge).
production_status: not-for-production
adopted_in: none
---

**We asked whether two changes to the grid supply point neural network improve its forecast of
electricity demand at Bicker Fen, a substation that has a lot of unmetered solar generation behind
it.** A grid supply point is a substation where the transmission grid feeds a distribution network.
Bicker Fen (series 28) and Walpole (series 27) are the two such substations that the neural network
forecasts. At Bicker Fen, the forecast misses about a third of the response to sunshine that the
ensemble weather forecast implies. Arm X taught the neural network to predict, besides the demand,
PV_Live's estimate of the solar output of the substation's region, as a fraction of capacity, while
the network was pre-trained on weather data. PV_Live is Sheffield Solar's published estimate of GB
solar generation. Arm S gave the network two extra inputs computed from the weather forecast's
sunshine: a solar fraction, and the same fraction with a soft upper limit that the network learns.

**We ran each arm with 10 random starting points (seeds) in 12 monthly refits, and compared the
forecast error with the 10 stored seeds of the control from [experiment
750](../00750-gsp-lag-network-ten-seeds/result.md).** The forecast error is the continuous ranked
probability score (CRPS), the error of the forecast's whole range of quantiles, in points of
capacity: 0.05 points is 0.05% of the substation's capacity. The result is that each arm scored
about 0.05 points better at Bicker Fen, but one year of data cannot tell that gain from seed noise.
The two checks that look directly at the solar response found no change. The verdict is
**inconclusive** for both arms.

**Take-home.** Neither change gives a forecast gain that this year of data can show, and the
checks say that the small gains are not the solar effect that the changes were built to produce.
Arm X (the PV_Live auxiliary target) and arm S (the clipped solar column) each lowered the CRPS by
about 0.05 points of capacity at series 28 on leads of 0 to 5 days, and the 97.5% intervals contain
zero. The margin that seed noise sets for a 10-seed against 10-seed contrast was 0.12 points at
series 28 and 0.15 at series 27 in experiment 750 (0.1232 and 0.1523 on the selection months). The
median forecast stayed about 35.5 points of capacity away from the reading in the sunniest hours,
the clip bound on about 0.2% of daylight rows, and the gains came from the darkest months, so the
next experiment should change the weather input to the neural network rather than add a solar
column or a solar target to the same weather.

## Verdict

- **The experiment's verdict is the pair (CX, CS), and it is (inconclusive, inconclusive).** CX is
  arm X minus the control and CS is arm S minus the control, each the 13-level CRPS of the 10-seed
  quantile average, at series 28, leads above 0 and up to 120 hours from the 12:00 UTC origin, on
  valid times before 2026-07-01 (57,470 rows, 8 origin-month blocks). The selection months are those
  8 months, and no later month informs a decision.
- **CX at series 28 is -0.0476 points, 97.5% interval -0.1754 to +0.0802.** The data standard
  error is 0.0316 and the seed standard error is 0.0475. The interval contains zero, and 7 of the
  10 seed pairs are below zero, so the verdict is inconclusive. A t interval with 7 degrees of
  freedom is -0.2132 to +0.1180.
- **CS at series 28 is -0.0488 points, interval -0.1492 to +0.0516.** The data standard error is
  0.0283 and the seed standard error is 0.0347. Nine of the 10 seed pairs are below zero, but the
  interval's upper bound is above zero, so the verdict is inconclusive. The t interval is -0.1795 to
  +0.0819.
- **The size prediction, a gain of at least 0.05 points, is not shown for either arm.** The upper
  bounds are above -0.05 and the lower bounds are below -0.05.
- **At series 27, which is descriptive, CX is -0.0507 (-0.2816 to +0.1801, 6 of 10 pairs below
  zero) and CS is -0.0099 (-0.2470 to +0.2271, 6 of 10 pairs below zero).** Both are inconclusive.
- **Scores on the primary rows.** At series 28 the CRPS of the 10-seed average is 10.092 for the
  control, 10.044 for arm X, and 10.043 for arm S, against 14.759 for month-by-half-hour
  climatology and 15.552 for the production manual heuristic. At series 27 the scores are 10.891,
  10.840, and 10.881, against 12.286 and 12.807. The normalised mean absolute error of the median
  (percent of capacity) at series 28 is 22.372 for the control, 22.265 for arm X, and 22.293 for
  arm S, and at series 27 it is 24.038, 23.862, and 24.014. The mean error of the median at series
  28 is +10.405 MW for the control, +9.929 for arm X, and +10.614 for arm S.
- **The prediction held in direction and in part.** The prediction asked for a gain of at least
  0.05 points at leads of 0 to 5 days (not shown), a gain under 0.05 points over all leads, and an
  error slope that moves towards zero. On the selection months and all leads at series 28, CX is
  -0.0582 (data-only 95% interval -0.0978 to -0.0164), which is past the predicted ceiling of 0.05,
  while CS is -0.0305. The error slope moved towards zero by 3% to 4%, which the plan's yardstick
  of -0.04 did not accept (Checks).
- **Secondary contrasts at series 28, descriptive, with data-only month-block intervals.** CX by
  lead band is -0.0539 at days 0 to 1, -0.0519 at days 1 to 3, -0.0358 at days 3 to 7, -0.0546 at
  days 7 to 10 (-0.0878 to -0.0167), and -0.0884 at days 10 to 14 (-0.1250 to -0.0488). CS is
  -0.0691, -0.0575, -0.0270 (-0.0529 to -0.0025), -0.0178, and -0.0194. The gains are not larger
  at the short leads, where a solar change should act most. On all 12 months, CX is -0.0192
  (-0.0703 to +0.0466) and CS is -0.0265 (-0.0541 to -0.0013).
- **Gains sit in the darkest months.** The CX block means at series 28 run from -0.1876 in
  2025-11 and -0.1853 in 2025-12 to +0.0083 in 2026-03, +0.0092 in 2026-04, +0.0110 in 2026-05,
  and +0.0773 in 2026-06. The CS block means run from -0.1424 in 2025-11 and -0.1630 in 2026-01 to
  +0.0299 in 2026-04, +0.0485 in 2026-05, and +0.0456 in 2026-06, so arm S loses in April to June.
  Leaving out any one month block keeps the sign of both contrasts (CX -0.064 to -0.027, CS -0.063
  to -0.032).

## Figures

![The primary contrasts](headline_contrast.svg)

*The CRPS of each arm's 10-seed average minus the control's, at series 28 (left) and series 27
(right), with the 97.5% interval.*

![Seed pairs](seed_pairs.svg)

*For each seed, the CRPS of arm X and of arm S minus the control's CRPS of the same seed at series
28, where a dot below the rule is a gain.*

![CRPS by lead](crps_by_lead.svg)

*The CRPS by lead band of the control, arm X, arm S, and climatology, at series 28 (top) and series
27 (bottom).*

![Top-decile error](top_decile_error.svg)

*The mean of reading minus median when PV_Live's load factor is in its top decile, for the
control and each arm, at both series.*

![Fitted clip level](kg_distribution.svg)

*The fitted clip level of every saved arm S network, by stage and grid supply point, against the
starting value of 0.77.*

![Smoothness and window edges](smoothness_and_edges.svg)

*The mean absolute second difference of the median over daylight half-hours, and the window-edge
excess of the median, for the control, each arm, and the readings.*

![Fine-tuning loss histories](loss_histories.svg)

*The training and validation negative log-likelihood of the fine-tuning stage in the 2026-03 fold,
one line per seed, for arm X (top) and arm S (bottom).*

![Auxiliary loss history](aux_loss_history.svg)

*Arm X's auxiliary validation loss in the pre-training of the 2026-03 fold, one line per seed,
against a constant predictor's loss on the same rows.*

![Forecast examples at series 28](forecast_examples_series_28.svg)

*The day-ahead forecast and the full 14-day forecast from the 12:00 UTC origin of 14 January 2026
(winter) and 10 June 2026 (summer) at series 28, for the control and both arms, against the
cleaned readings.*

![Forecast examples at series 27](forecast_examples_series_27.svg)

*The same four panels at series 27.*

![A sunny day at series 28](sunny_day_clip_series_28.svg)

*On 2026-06-10 at series 28, the solar column `u`, the clipped column, and PV_Live's load factor
(top) beside the medians of the control and both arms and the readings (bottom).*

![A cloudy day at series 28](cloudy_day_series_28.svg)

*The same two panels on 2026-05-12 at series 28.*

## Checks

- **The solar mechanism did not engage: the top-decile error is unchanged.** In the top decile of
  PV_Live's load factor at series 28 (7,182 rows, load factor above 0.520), the median sits about
  35.5 points of capacity (60.7 MW) from the reading for the control (-35.511), arm X (-35.516),
  and arm S (-35.539). The top-decile CRPS gains (arm X -0.0559, arm S -0.0623) have month-block
  intervals that span zero. At series 27 (7,196 rows), arm X worsens the top decile: the CRPS
  contrast is +0.1040 (-0.0334 to +0.1940), the mean absolute error contrast is +0.3754, and the
  median moves from -12.375 to -13.022 points from the reading. Arm S is -0.0293 there.
- **The error slope moved by 3% to 4%, and the plan's yardstick was missed.** The slope of the
  median's error on the ensemble-mean shortwave anomaly, at series 28, is -0.08039 MW per W/m2 for
  the control (interval -0.12316 to -0.05819), -0.07835 for arm X, and -0.07701 for arm S. The plan
  asked for a move above -0.04, which neither arm reached. At series 27 the slopes are -0.15414,
  -0.13579, and -0.14406, and the control's interval includes zero.
- **The clip almost never acts, so arm S is effectively one extra column.** The fitted clip level
  `k_g` started at 0.769 and moved up, towards less clipping, to medians of 0.805 (D1) and 0.843
  (D6) after pre-training and 0.836 and 0.870 after fine-tuning, with inter-quartile ranges of
  about 0.02 to 0.04 over 120 networks. The implied DC:AC ratio is 1.20 and 1.15, below the 1.3
  start. The share of daylight test rows where `u` exceeds `k_g` has a median of 0.002 at D1 and
  0.000 at D6 (maximum 0.041), so a gain of arm S cannot be attributed to the clip. The per-fold
  standard deviation of `k_g` across seeds was not printed; the checks print pooled quantiles only.
- **Median minus mean, per series, on the selection months.** At series 28 the median minus the
  stored mean is +3.6493 points for the control, +3.6654 for arm X, and +3.6197 for arm S. At
  series 27 it is +3.0398, +3.1354, and +3.0149. Neither arm gains through a shift between median
  and mean.
- **The error of the median beside each CRPS contrast (audit trigger 3).** The mean absolute error
  of the median, arm minus control, has the same sign as every CRPS contrast: CX -0.1069 (-0.3166
  to +0.0846) at series 28 against -0.0476, CS -0.0796 against -0.0488, CX -0.1760 at series 27
  against -0.0507, and CS -0.0242 against -0.0099. The report prints the error of the median, and
  does not print a separate error of the mean forecast.
- **Smoothness.** The mean absolute second difference of the median at series 28 is 2.3363 points
  for the control, 2.3492 for arm X, and 2.3354 for arm S, and at series 27 it is 1.5626, 1.6119,
  and 1.5863, so arm X is about 3% rougher at series 27. The "share of origins with a step above 2
  points" is 100% for every model, climatology and the readings included, so the statistic carries
  no information at that threshold and is not used.
- **Window edge.** The excess of the median across a weather window edge at series 28 is +0.1600
  points for the control, +0.0957 for arm X, and +0.2457 for arm S. Arm S's rise of about 50%
  matches the plan's risk note: arm S reads the ensemble summaries of [experiment
  633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md), whose
  upsampling steps at window edges, more directly than the control does.
- **Tails, series 28, selection months, all leads.** The share of rows inside the q05 to q95 band
  is 86.845% for the control, 87.038% for arm X, and 86.869% for arm S, against 90% nominal. The
  shares below q01, below q05, above q95, and above q99 are 1.175, 6.630, 6.525, and 0.595 for the
  control; 1.135, 6.480, 6.481, and 0.587 for arm X; and 1.160, 6.691, 6.440, and 0.572 for arm S.
  The pinball losses at q01, q05, q95, and q99 are 0.805, 3.318, 2.972, and 0.672 for the control;
  0.793, 3.282, 2.969, and 0.672 for arm X; and 0.797, 3.290, 2.970, and 0.672 for arm S. At series
  27 the q05 to q95 coverage is 87.517%, 87.847%, and 87.682% for the control, arm X, and arm S.
- **The avoidable-curtailment cost was not scored.** The scorer printed no curtailment line, because
  both series are grid supply points and [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md)
  reports none for them.
- **The known-answer gates passed.** Arm X0 reproduced experiment 750's seed 0 forecasts to
  3.76e-06 of capacity and arm S0 to 2.92e-06, against the 1e-4 line for a tight pass, with
  matching rows. Arm X's auxiliary validation loss was 0.062 to 0.073 of a constant predictor's
  over all 120 networks (the stop rule is 0.8). Arm S's `u` origin test gave a largest gap below
  1e-7 in every fold, and the next day's run changed about 95% of daylight rows (the rule is at
  least 50%).
- **Which audit triggers fired: none.** A fresh Opus reviewer re-derived the four contrasts, the
  intervals, the seed pairs, and the block means from the stored forecasts with its own code, and
  matched every printed value to the fourth decimal. It checked all seven triggers: no control
  failed, the prediction was not contradicted on its pre-registered intervals, the error of the
  median and CRPS agree in sign, no leave-one-site-out flip exists (series 27 has the same sign),
  the control arm does not beat either nested arm, the interval half-widths are 1.04 and 0.81 times
  experiment 750's at series 28, and no planned experiment depends on this headline. The review is
  reviewed in the pull request (`.claude/scratch/e753_results_review.md`).
- **Two caveats.** PV_Live's labels are its latest revisions (`updated_at` from 2026-05-09), so a
  fold before that date sees revisions made after its refit in arm X's pre-training target. The
  3-day label embargo does not cover revisions. The labels are a pre-training target only.

## What the next experiment should answer

**The next experiment should ask whether a different weather input, not a different solar
column, closes the under-forecast of solar output at Bicker Fen.** The two arms add information
that the weather encoder already holds, since arm S's column is a function of its shortwave input
and arm X's target is a function of weather and calendar, and the median in the sunniest hours did
not move. The size of the problem is known: the median sits about 35.5 points of capacity from the
reading in the top decile of PV_Live's load factor, against a seed-noise margin of 0.12 points.
A candidate should therefore be judged first on the top-decile error, and on CRPS second, with 10
seeds and a margin of about 0.17 points for 80% power at series 28 (experiment 750's figure).

## Method

### Architecture

- **The neural network is the lag-enabled mixture-density neural network of [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md)
  for the grid supply point group, trained with series 28's sign corrected (the control, arm R of
  [experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)).** Series 27 and
  28 are pooled in one neural network, whose weights are shared except for the series embedding (2
  entries) and the output offset.
- **The neural network reads 37 lag-free columns.** They are the mean and standard deviation over
  the 51 members of 7 weather variables of the European Centre for Medium-Range Weather Forecasts
  (ECMWF) ensemble, at the series' cell of the H3 hexagonal grid at resolution 5 (14 columns); 21
  calendar columns; and 2 lead columns.
- **The 8 lag columns use a lag cap of 3.5 hours.** For each of the day lag and the week lag: the
  power over capacity as a z-score clipped at plus or minus 5, a missing flag, and an age code,
  plus the grid indices of the two lag times.
- **One column places the valid time among the monthly knots of the output offset, and 14
  thermal-lag and solar-gain columns read the ensemble analysis proxy.** Two of the 14 read the
  previous UTC day's irradiance from the Copernicus Atmosphere Monitoring Service (CAMS).
- **The encoders, mixer, and output.** A lag encoder takes 83 inputs and a mixer takes 145 inputs.
  The loss is the mixture negative log-likelihood. The quantiles are read off the mixture by
  bisection at NGED's 13 delivery levels and sorted, and the seeds' quantiles are averaged level by
  level and sorted again.
- **Origin and look-ahead.** The neural network runs at its own 09:00 UTC origin (the 00:00 UTC
  weather run plus 9 hours), and the output is relabelled to 12:00 UTC. Every weather input is the
  ECMWF 00:00 UTC run issued before the origin, and a test asserts that no input looks past the
  origin. Arm S's solar column is formed from the same ensemble-mean shortwave input, and an origin
  test recomputes it from the run issued 9 hours before the origin.
- **Arm X differs from arm R by an auxiliary head and an extra pre-training target.** The head is a
  one-hidden-layer perceptron of 32 units that reads the weather encoder's output, the datetime
  encoder's output, and the series embedding, and returns one number. It is built last under a
  fixed random seed, so every other module's initial weights equal arm R's. At serving the head is
  dropped by deleting the `aux_pv.*` keys of the weights.
- **Arm S differs from arm R by 2 columns in the weather encoder's extra inputs.** The first,
  `u`, is a solar load factor: the shortwave over 1000 W/m2, times one plus the clear-sky fraction
  times the clear-sky tilt gain minus one, where the tilt gain is the plane-of-array over
  horizontal irradiance of a south-facing panel at 35 degrees. The second is `softmin(u, k_g)`, a
  soft clip with the learnable level `k_g` per grid supply point, starting at 1/1.3 = 0.769, and
  the softmin is -0.05 log(exp(-u/0.05) + exp(-k_g/0.05)). Both columns are scaled as (value -
  0.1) / 0.2, and the weather encoder's first layer is widened by 2 input columns that start at
  zero weight.

### Training regime

- **Schedule.** The recipe of experiment 669, as run in experiment 740 and experiment 750:
  pre-training on ERA5 (the European Centre's reanalysis of past weather) and CAMS pseudo-runs, a
  step 2 with a fresh mixer and frozen encoders, and a fine-tune with a 90-day half-life on the 730
  days before the cut-off, with targets ending 3.5 hours before it, a 3-day embargo, and 30% lag
  dropout.
- **Optimiser and stopping.** Every stage uses the AdamW optimiser, at most 40 epochs, and early
  stopping after 6 epochs without improvement of the validation loss, with the best epoch stored.
  The fine-tune adds an L2-SP penalty that pulls the weights towards the step-2 weights.
- **Folds and seeds.** Experiment 669's 12 monthly folds, 2025-11 to 2026-10, each refitted on the
  first of the month, with daily origins at 12:00 UTC and a 14-day horizon, and seeds 0 to 9, so
  each arm has 120 pre-trainings, 120 step-2 fits, and 120 fine-tunes. The control is not refitted:
  it is experiment 750's stored forecasts, seeds 0 to 9.
- **Arm X adds an auxiliary loss in pre-training only.** The loss is the mixture negative
  log-likelihood plus 0.2 times the mean over labelled rows of half the squared error of the load
  factor, scaled as (value - 0.1) / 0.2. In step 2 and fine-tuning, arm X runs arm R's code path
  unchanged, because the weather and datetime encoders are frozen there. Early stopping uses the
  main validation loss only.
- **Arm X's labels are PV_Live's half-hourly load factor for the grid supply point's region.** The
  2019-to-2026 download, whose `time` is the start of the half-hour, is shifted by 30 minutes to
  the end-of-half-hour labels used here, for `BICF_1` (PV_Live gsp_id 24, series 28) and `WALP_B`
  (gsp_id 298, series 27). The label is generation over PV_Live's own capacity, and a missing value
  carries no loss. The builder asserts, over the overlap with experiment 749's file, a correlation
  above 0.99 and a median absolute difference below 1 MW.
- **Leakage rule.** PV_Live is ex-post and revised, so it is a training target only. Labels exist
  only for pre-training rows with valid time at least 3 days before the refit, and the model raises
  if a label column reaches the forward pass in evaluation mode.
- **Arm S's clip parameters.** Weight decay acts on them, with a negligible pull of about 5e-7 of
  the raw parameter per step, and they train in step 2 and fine-tuning while the weather encoder
  weights that read the clipped column are frozen. At a lag's own time the solar slots read 0.
- **Compute.** The run used 2.17 GPU-process-hours, including both known-answer gates and the
  smoke run, with a peak of 3.8 GB. Every phase ran in a memory-capped `systemd-run` scope, and the
  per-phase time log is in the data folder.

### Measurement

- **Rows and truth.** The selection months decide the verdict, on the 12:00 UTC relabelled origin,
  leads above 0 and up to 120 hours (57,470 primary rows per series) or all leads (157,906). The
  truth is the cleaned readings with experiment 398's flags and series 28 right-signed. The scorer
  asserts identical rows across models and seeds, and no unsorted quantile in any model and seed.
- **Contrasts and intervals.** CX and CS are each the 13-level CRPS of an arm's 10-seed quantile
  average minus the control's. Each interval is the point plus or minus 2.2414 times the square root
  of the data variance (a month-block bootstrap of the per-row contrast, 20,000 resamples) plus the
  seed variance (the delete-one-seed jackknife variance of each 10-seed CRPS, summed over the arm
  and the control), at 97.5% (a Bonferroni correction over 2 contrasts).
- **Verdict map and size prediction.** Supported if the interval's upper bound is below 0 and at
  least 7 of the 10 seed pairs are below 0; refuted if the lower bound is at or above 0;
  inconclusive otherwise. The size prediction is met if the upper bound is at or below -0.05,
  failed if the lower bound is above -0.05, and not shown otherwise. The threshold for porting arm
  X's weights is zero, because the head is deleted at serving.
- **Metrics and baselines.** CRPS, the normalised mean absolute error of the median, the mean
  absolute error and mean error of the median in MW, q05 to q95 coverage, and q01, q05, q95, and
  q99 coverage and pinball loss, per series, by lead band and by month. Baselines are
  month-by-half-hour climatology and the production manual heuristic.
- **Gates.** Arms X0 (auxiliary weight 0) and S0 (both solar inputs forced to zero) must each
  reproduce experiment 750's seed 0 on the 2025-12 and 2026-06 folds to within 1e-4 of capacity;
  arm X's auxiliary loss must fall below 0.8 of a constant predictor's after 3 epochs; and arm S's
  origin test must pass.
- **Reviews that ran.** An Opus plan review, two Opus code reviews (the second of the fixed code
  before the long run), a smoke run, an Opus results review that doubled as the audit, and a prose
  review. The manager's brief set them.
- **Standing practices followed:** monthly refits; cleaned data; every fitted state file and loss
  history saved in the data folder; experiment 750's stored forecasts reused as the control; tails;
  loss plots; forecast examples; origin-time inputs. Not applicable: the D15 and D18 cut (both
  series are grid supply points), load-shift scenarios, and a synthetic world gallery, because
  nothing is simulated. No metered generator appears, and PV_Live is public.

## Files

- **`ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/e00753_common.py`**:
  the roots, the arms, the constants, and the review markers.
- **`e00753_run740.py`**: runs experiment 740's scripts unchanged under this experiment's markers.
- **`e00753_columns.py`**: the PV_Live label builder, the clear-sky solar grid, the reference
  formula for `u`, and the reader of experiment 633's node summaries.
- **`e00753_model.py`**: the network class with arm X's head and arm S's columns.
- **`e00753_fit.py`**: the fit script, with the origin test for `u`, the `k_g` log, and the
  auxiliary loss check.
- **`e00753_grid.py` and `e00753_gate.py`**: the fit grid and the known-answer gates.
- **`e00753_score.py`, `e00753_report.py`, `e00753_checks.py`, and `e00753_figures.py`**: the
  scorer, the printed report, the checks, and the figures.
- **`gpu.sh`, `run_fits.sh`, and `run_score.sh`**: the launcher and the chains.
- **`test_e00753_guards.py`**: the guard tests, including the label-column rule and equality with
  experiment 669's network at initialisation.
- **`data/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/`**: written by
  the experiment, one folder per arm (`X`, `S`, `X0`, `S0`), `inputs/solar_grid.npz`, `scores/`,
  `checks/`, `logs/` (`report.txt`, `checks.txt`, `phase_times.tsv`), and `reviews/`.
- **`data/ml-experiments/00750-gsp-lag-network-ten-seeds/`**: read, the control's 10 seeds of
  13-level forecasts ([experiment 750](../00750-gsp-lag-network-ten-seeds/result.md)).
- **`data/studies/downloads/market/pv_live_gsp/pv_live_gsp.parquet`**: read, PV_Live's half-hourly
  estimates for grid supply points 24 and 298.
- **`data/ml-experiments/00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/inputs/ens_summary_nodes/`**:
  read, the ensemble-mean weather summaries (`mean_shortwave`) of series 27 and 28.
