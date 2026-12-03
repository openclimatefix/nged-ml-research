---
id: "00740"
slug: gsp-retrain-after-series-28-sign-repair
title: >-
  Does training the lag-enabled demand network at the 2 grid supply points on series 28 with the
  right sign give better forecasts than training it with the wrong sign?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores 48 pre-trained networks, 48 step-2 networks, and 48
  fine-tuned networks (2 arms, 12 folds, 2 seeds each), the stored forecasts, and a production
  bundle, and it rebuilds the pre-training, fine-tuning, and test matrices per arm; (2) one design
  is defensible, because the question fixes the network and the folds; (3) it spans the import
  closure of experiment 669 (experiments 87, 397, 410, 418, 422, 428, 437, 448, 510, 511, 545, 558,
  559, 560, 562, 565, 568, 569, 572, 574, 591, 611, 622, and 633), whose callers cannot be named
  without searching; (4) it touches no
  serving path and no degradation rule; (5) it changes no contract. One Opus code review, one
  Sonnet review of the write-up, one Sonnet prose review, and an audit if a trigger fires.
hypothesis: >-
  The lag-enabled demand network, which is shared by the two grid supply points, forecasts both
  series 28 (Bicker Fen 132kV, D1) and series 27 (Walpole 132kV, D6) better when series 28 has the
  right sign in training than when it has the wrong sign, because with both series signed the same
  way the shared weights can learn behaviour common to both grid supply points, such as the
  response of demand and embedded solar output to the weather.
prediction: >-
  Written before any fit. Arm R has a lower CRPS than arm W on both series (C1 and C2 below zero).
  The mechanism is the shared weights. The lag statistics are pooled over both series, and the
  encoders and mixer are shared with only an additive per-series embedding, so in arm W they must
  learn D1's weather response with the opposite sign to D6's, and no weight symmetry maps W onto R.
  Parts of the network are sign-equivariant (the per-series z-scored targets, the per-series offset,
  the symmetric mixture loss, and the symmetric quantile levels), so the size of the gain is not
  predicted. The prediction can fail, and an equivalence result is the main alternative.
decision_rule: >-
  The threshold for adopting the retraining is zero, because the repaired tables exist and
  retraining costs production nothing extra. Verdict map, written before the run, for each of C1 (R
  minus W, CRPS, series 28, 12 folds) and C2 (the same for series 27): supported if the interval
  excludes zero in R's favour and each per-seed pair (R seed 0 minus W seed 0, R seed 1 minus W seed
  1) agrees in direction, which wins over equivalence because the threshold is zero; equivalent if
  the interval includes zero and lies inside the margin; refuted if the interval excludes zero in
  W's favour; inconclusive otherwise. The hypothesis is supported if C1 and C2 are both supported,
  and partly supported if only one is. The Bonferroni family holds C1 and C2 (level 1 minus 0.05
  over 2). The bootstrap uses the month blocks of `studies.bootstrap`, so there are 12 blocks, and
  it is fed per-seed losses so that resampling carries training noise. The margin is computed on
  the same metric and aggregation as C1 and C2, which is the 13-level CRPS over 12 folds: it is
  arm R's own seed 0 against seed 1 difference, fixed as a rule before the fits, although the number
  comes after them. The CAMS-zero check, which is prediction only, has its own rule: it passes if
  the upper bound of the paired interval over the 12 months, on the same networks, of CAMS-zero
  minus real-CAMS 13-level CRPS is at most 1% of arm R's mean 13-level CRPS for that series (the
  mean over both seeds), with no seed margin. The reproduction gate for
  arm W is that its stored forecasts match experiment 669's to a maximum absolute quantile
  difference of at most 1e-3 of capacity, per seed, on the 11 research levels, on all 12 folds;
  experiment 669's own seed-pair gap, computed by `e00740_margins.py` before any fit, sizes an
  explained miss only. The bundle of phase B is exported only if the reproduction gate passed, C1
  does not favour W, and arm R beats both climatology and the manual heuristic on both series (C1
  and C2) over the 12 folds.
benchmark: >-
  Arm W (the network trained on the wrong sign of series 28, a reproduction of experiment 669),
  month by half-hour climatology, and the production manual heuristic. Reference for the
  reproduction gate: experiment 669's stored GSP forecasts for the 12 folds.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (D6 384.3 MW, D1 170.9 MW), as 2 times the mean pinball
  loss over NGED's 13 delivery quantile levels, the normalised MAE of the median (percent of
  capacity) and the MAE and mean error of the median in MW, q05 to q95 coverage, and q01, q05, q95,
  and q99 coverage and pinball, by series, arm, lead band, and month. Experiment 669's 11 research
  levels are read out too, for the reproduction gate only.
date: 2026-12-03
verdict: inconclusive
best_arm: >-
  None. Arm R (trained on the right sign of series 28) and arm W (trained on the wrong sign) are
  indistinguishable: R minus W is -0.064 points of CRPS at series 28 and +0.026 at series 27, both
  with intervals that include zero and are wider than the seed-noise margin.
headline: >-
  R minus W CRPS over NGED's 13 delivery levels was -0.064 points of capacity at series 28 (97.5%
  interval -0.450 to +0.320; seeds +0.043 and -0.170) and +0.026 at series 27 (-0.365 to +0.347;
  seeds +0.111 and -0.060). The seed-noise margins were 0.183 and 0.177 points, so both contrasts are
  inconclusive and the pre-registered hypothesis is not supported. Arm R beat month-by-half-hour
  climatology and the manual heuristic at both series (CRPS 12.10 and 10.39 against 13.93 and 11.33,
  and 14.77 and 12.03). Arm W reproduced experiment 669 to 1.2e-5 of capacity on all 24 fold-seeds.
lessons: >-
  The sign of series 28 in training changed the forecast by less than this design can detect, at
  series 28 and at series 27, although the lag statistics differ between the arms (pooled day-lag
  mean 0.217 against 0.144 in the first fold). No lag of series 28 reached the clip at plus or minus
  5 in any fold, so the clip was not a route for the sign to matter. The two seeds disagreed in sign
  at series 28, so a single seed would have produced a spurious winner. Feeding the two
  previous-day CAMS columns as zeros did not hurt either series.
take_home_message: >-
  Retraining the grid supply point network on the corrected sign of series 28 made no detectable
  difference to the forecast at either Bicker Fen or Walpole. The network's skill therefore does not
  depend on that series' sign, and the scores of the earlier one-year backtest (experiment 669)
  stand. Production can use either network, and the retrained network (arm R) is the one packaged
  as the bundle.
advice:
  - >-
    Do not retrain the grid supply point network only because series 28's sign was repaired, and
    keep experiment 669's backtest scores for series 27 and 28 (C1 and C2).
  - >-
    Compare a retrained network with at least two seeds and a seed-noise margin, because the seeds
    disagreed in sign at series 28 (+0.043 and -0.170 points) and the margin was 0.18 points (C1).
  - >-
    Expect a gap of 0.1 to 0.2 points of CRPS between two seeds of the lag-enabled network at one
    grid supply point, and size a contrast against that gap before reading a winner (seed-noise
    reference).
  - >-
    Feed the two previous-day CAMS irradiance columns as zeros when serving this network, because
    zeros scored 0.06 and 0.11 points of CRPS better than the real columns at series 28 and series
    27 (CAMS-zero check).
  - >-
    Check that a clip is reachable before predicting that a sign matters through it: no lag of
    series 28 was clipped at plus or minus 5 in any of the 12 folds (fit checks).
production_status: candidate
adopted_in: none
---

**Take-home.** Retraining the grid supply point network on the corrected sign of series 28 made no
detectable difference to the forecast at either grid supply point. The network's skill therefore
does not depend on that series' sign, and the scores of the earlier one-year backtest ([experiment
669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md))
stand. Production can use either network, and the retrained network (arm R) is the one packaged as
the bundle.

**We asked whether a forecasting neural network learns better when one of its two training series
has the right sign.** The network forecasts the power at two grid supply points (GSPs), which are
the substations where the transmission grid feeds NGED's distribution network. NGED's files stored
one of them, Bicker Fen 132kV (series 28, labelled D1), with the wrong sign before 2026-11-25 08:30
UTC, as [experiment 739](../00739-sign-flip-audit-of-nged-metered-series/result.md) found. The
network of the [one-year backtest (experiment
669)](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) was
trained on that wrong sign. Production [PR 1731 (Negate series 28's power before 2026-11-25 08:30
UTC at ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731) repairs the
sign at ingestion, and the workstation's power tables were rebuilt with the repair on 2026-12-03.

**We repeated experiment 669's year of forecasts twice and compared the two runs.** In arm R,
series 28 had the right sign at every half-hour. In arm W, series 28 had the wrong sign at every
half-hour, which is NGED's old stored history, so arm W is a reproduction of experiment 669. The
other grid supply point, Walpole 132kV (series 27, D6), was identical in both arms. Each arm refitted
the network on the first of each month from 2025-11 to 2026-10, with 2 random seeds per refit, and
forecast 14 days ahead from a 12:00 UTC origin every day. We scored both arms on the same 243,437
rows, together with month-by-half-hour climatology and the production manual heuristic.

**The two arms forecast equally well, within what the seeds already differ by.** Neither arm was
better at either grid supply point, and the retrained arm R did not beat the old arm W at either
one. Both arms beat climatology and the manual heuristic at both series. Whether the retrained
network is better by up to 0.45 points of capacity or worse by up to 0.32 points at Bicker Fen, this
design cannot say, because it cannot tell a gap of that size from a change of random seed.

## Verdict

**Inconclusive at both grid supply points, and the hypothesis is not supported.** The hypothesis
was that arm R forecasts both series better than arm W, because the shared weights can learn the
weather response that the two series have in common. The decision rule, written before the run,
needed each interval to exclude zero in R's favour with both seed pairs agreeing. Neither interval
excluded zero, and neither interval fitted inside its seed-noise margin, so neither contrast was
supported, refuted, or equivalent. The hypothesis needed both contrasts to be supported, so the
rule's map gives "not supported". Every contrast below is R minus W in CRPS over NGED's 13 delivery
quantile levels, in points of effective capacity (D1 170.9 MW, D6 384.3 MW). A negative value favours
R. The interval is a paired bootstrap over the 12 monthly blocks, at 97.5% (Bonferroni over the 2
contrasts).

| Contrast | R minus W | 97.5% interval | Seed 0 | Seed 1 | Seed-noise margin | Verdict |
|---|---|---|---|---|---|---|
| C1: series 28 (D1, Bicker Fen) | -0.064 | -0.450 to +0.320 | +0.043 | -0.170 | 0.183 | inconclusive |
| C2: series 27 (D6, Walpole) | +0.026 | -0.365 to +0.347 | +0.111 | -0.060 | 0.177 | inconclusive |

**The seed-noise margin is the gap between arm R's own two seeds.** It is +0.183 points at D1 (95%
interval +0.005 to +0.353) and +0.177 at D6 (+0.001 to +0.359), fixed as a rule before the fits. An
interval that includes zero and lies inside the margin would have meant equivalence. Both intervals
are about twice the margin in half-width, so neither shows equivalence. The two seeds of the contrast
disagree in sign at both series, which is what a difference below the training noise looks like.

**Arm R scores well against the two baselines, and arm W reproduces experiment 669.** At the same
rows, arm R minus climatology is -1.786 points at D1 (95% interval -2.781 to -0.669) and -0.902 at D6
(-1.456 to -0.312). Arm R minus the manual heuristic is -2.629 at D1 (-3.922 to -1.312) and -1.599 at
D6 (-2.252 to -0.976). The reproduction gate passed: arm W matches experiment 669's stored forecasts
to at most 1.16e-05 of capacity on the 11 research levels, per seed, on all 12 folds (24 fold-seeds),
against a tolerance of 0.001, with the same number of rows and no unmatched rows in any fold.

## Figures

![CRPS by lead band for each arm and baseline](crps_by_lead.svg)

**CRPS by lead band.** Arm R and arm W lie on top of each other at both series in every lead band,
and both sit below climatology and the manual heuristic out to days 10 to 14.

![Monthly R minus W CRPS](monthly_r_minus_w.svg)

**Monthly R minus W.** The monthly gap runs in both directions at both series, with no run of months
in one direction (for example series 28 in 2026-09, R 11.818 against W 12.555, and in 2025-12, R
13.550 against W 12.975).

![Forecast examples from two folds](forecast_examples.svg)

**Forecast examples.** The panels show the observed power, and each arm's median forecast and 90%
band for a winter week and a summer week, and one 14-day forecast, at both series.

![Training and validation loss against epoch](loss_histories.svg)

**Training and validation loss.** In the example fold shown, both arms stored the fine-tune network
of epoch 1, because the validation loss rises from epoch 1 onwards. Across all folds, the stored
epoch was 1 or 2 in 17 of arm R's 24 fits and 15 of arm W's 24 fits, so fine-tuning moved the
step-2 weights little in most folds. The exceptions are the folds from 2026-06 to 2026-10, which
stored epochs 3 to 13.

## Results

**Every number comes from the same 243,437 scored rows, which hold 17,751 distinct half-hourly
readings from 365 origin days.** Each row is one origin time and one valid time. The forecast of each
network is the average of its two seeds, quantile by quantile, then sorted. nMAE is the mean absolute
error of the median forecast as a percentage of effective capacity. Coverage is the share of readings
inside the 5% to 95% quantile band, which should be 90%. Series 28 and series 27 are substations, so
the anonymisation rule does not restrict these figures.

| Series | Model | CRPS (points) | nMAE (%) | MAE (MW) | Coverage q05 to q95 (%) |
|---|---|---|---|---|---|
| 28 (D1) | arm R network | 12.103 | 27.505 | 47.02 | 87.62 |
| 28 (D1) | arm W network | 12.162 | 27.408 | 46.85 | 86.59 |
| 28 (D1) | climatology | 13.929 | 32.086 | 54.85 | 86.32 |
| 28 (D1) | manual heuristic | 14.772 | 31.202 | 53.34 | 75.51 |
| 27 (D6) | arm R network | 10.387 | 22.662 | 87.08 | 87.06 |
| 27 (D6) | arm W network | 10.363 | 22.620 | 86.92 | 88.87 |
| 27 (D6) | climatology | 11.333 | 24.936 | 95.82 | 85.60 |
| 27 (D6) | manual heuristic | 12.029 | 25.912 | 99.57 | 78.33 |

**By lead band, the gap between the arms never rose above about a tenth of a point.** At D1, arm R
scored 9.049 at days 0 to 1 and 13.500 at days 10 to 14, against arm W's 8.993 and 13.602. At D6, arm
R scored 8.601 and 11.033, against arm W's 8.712 and 10.985. Arm R's CRPS stayed below climatology's
in every lead band at both series (D1 days 10 to 14: 13.500 against 13.981; D6: 11.033 against
11.330).

**The arms differ in the tails and in the mean error at D6, but not in a consistent direction.** The
share of readings below the q05 forecast was 6.50% for arm R and 7.13% for arm W at D1, and 6.20% and
4.89% at D6, against a target of 5%. The share above q95 was 5.87% and 6.28% at D1, and 6.74% and
6.24% at D6. The mean error of the median was +12.99 MW (arm R) and +13.03 MW (arm W) at D1, and
+5.79 MW and +3.49 MW at D6.

**On cold winter nights (December to February, 18:00 to 06:00 London time, 30,240 rows from 104 days)
arm W scored slightly lower than arm R at both series.** At D1, arm R scored 12.778 and arm W 12.523
against 13.929 for climatology. At D6, arm R scored 13.719 and arm W 13.562 against 14.137.

**The network was not better than climatology in every month.** At D1 in 2026-10, arm R scored
13.336 against climatology's 10.597, and at D6 in 2025-11, 2026-01, and 2026-02 it scored 15.686,
14.731, and 15.056 against climatology's 15.575, 14.617, and 14.494.

## Checks

- **The median forecast minus the mixture mean forecast** is positive and about the same in both
  arms and both seeds, so no spread shifts the forecast differently in one arm. At D1 it is +3.767
  points of capacity for arm R (seed 0 +3.715, seed 1 +3.820) and +3.485 for arm W (+3.555, +3.416).
  At D6 it is +2.870 for arm R (+3.025, +2.715) and +2.998 for arm W (+3.126, +2.870).
- **The error of the median beside each CRPS contrast** points the other way at D1. C1's CRPS
  contrast is -0.064 points (favouring R), and the same contrast on the MAE of the median is +0.098
  points (97.5% interval -0.754 to +1.209; seed 0 +0.339, seed 1 -0.143), which favours W. At D6 both
  contrasts are positive (CRPS +0.026, MAE of the median +0.045, interval -1.092 to +0.858). Each
  interval at D1 includes zero by a wide margin, so the two contrasts are two noisy estimates of a
  difference near zero.
- **Audit triggers.** Two fired. Trigger 2 fired because the result contradicts the prediction that
  arm R has a lower CRPS than arm W on both series. Trigger 3 fired because at series 28 the CRPS
  contrast and the contrast on the MAE of the median point in different directions. The session
  tested one explanation for trigger 2, which is that the sign matters through the clip at plus or
  minus 5 on the lag z-scores. No lag of series 28 reached the clip in any fold, so that route did
  not operate. The other two routes, the pooled lag statistics and the shared weights, were not
  separated, because the experiment has no arm that changes only one of them.
  An Opus audit, written to `data/ml-experiments/briefs/e740_audit.md` in the private data folder,
  found nothing blocking. Recomputed from the stored forecasts, C1 was -0.065 and C2 +0.030 points,
  within 0.006 points of the scorer. The arms are different networks: their medians differ by about
  5 points of capacity, and series 28's median correlates +0.63 with the corrected readings in arm
  R and -0.64 in arm W. Leaving out any one month keeps C1 between -0.13 and 0 points. The split
  of trigger 3 comes from November and December, and the MAE contrast changes sign between seeds,
  so the audit read trigger 3 as noise. All findings were accepted and none needed a change.
- **The reproduction gate** passed: the largest gap to experiment 669's stored forecasts was 1.16e-05
  of capacity (2026-10, seed 1), against a tolerance of 0.001, with identical row counts and no
  unmatched rows in all 24 fold-seeds.
- **The isolation checks per fold** held in all 12 folds. The target mean of series 28 had opposite
  signs in the two arms (for example +0.0848 and -0.0848 in 2025-11, and +0.0137 and -0.0137 in
  2026-10), the target mean of series 27 was equal, and the 37-column standardiser and the
  scale of the 14 thermal-lag and solar-gain columns were identical across arms.
- **The lag statistics differ between the arms, and the clip was never reached.** The pooled day-lag
  mean was 0.217 for arm R and 0.144 for arm W in 2025-11, and 0.212 and 0.196 in 2026-10. The
  standard deviation was 0.394 and 0.426 in 2025-11, and 0.446 and 0.453 in 2026-10. The share of
  series 28's day and week lags clipped at plus or minus 5 was 0.0 in both arms in every fold.
- **The flag check** found one flag reason, `substation_zero`, with 855 flagged half-hours at series
  28 and 1 at series 27. All of them fall in the fine-tuning window of each fold, and none in a
  scored window, so the sign does not touch them and scoring dropped no half-hour.
- **The seed-noise reference** is +0.183 points at D1 and +0.177 at D6, as in the verdict table. Its
  own 97.5% intervals only just exclude zero (D1 +0.005 to +0.353, D6 +0.001 to +0.359), so the gap
  between two seeds of one arm is about as large as any gap between the arms.
- **The CAMS-zero check passed at both series.** Rescoring arm R with the two previous-day CAMS
  columns fed as zeros changed CRPS by -0.060 points at D1 (95% interval -0.225 to +0.091) and
  -0.115 at D6 (-0.272 to -0.001), against allowed upper bounds of +0.121 and +0.104 (1% of arm R's
  mean CRPS of 12.143 and 10.430). The bundle may therefore feed the two CAMS columns as zeros.
- **The leakage gate** passed. One fold was refitted at seed 0 with every power reading from the
  training cut-off on set to missing, and the forecasts moved by at most 3.6e-6 of capacity in arm W and 9.0e-5 in arm R, under the
  limit of 1e-3. **The origin-time test** passed in both arms, on 365 origins and 560 matched
  weather values. **The hash comparison** found all 1,206 shared cache files unchanged. The
  comparison's baseline was rewritten when the run resumed, so a file scan by modification time
  covered the first launch: nothing under experiments 607's, 633's, or 669's data folders changed
  during the run. **The equality test of the power grids** and the run itself exited 0 at every
  phase.
- **Compute** was 0.691 GPU process-hours and 0.322 CPU process-hours, as the time log totals them,
  against an estimate of about 2 GPU process-hours and a stop line of 4.

## Lessons

**A difference of 0.1 points of capacity between two networks cannot be read from a year of two-seed
fits.** The two seeds of one arm differ by 0.18 points at each series, which is more than the
contrast of interest. A comparison that used one seed would have found a winner at series 28 in
either direction (+0.043 or -0.170).

**The sign of one pooled series did not affect the forecast, although every learned input
differs.** The pooled lag mean differs by up to 0.07 in the first fold, the target mean of series 28
has the opposite sign, and the shared encoders cannot map one sign onto the other by symmetry. The
network scored the same, which agrees with the parts that are sign-equivariant in the design (the
per-series standardised targets, the per-series offset, the symmetric mixture loss, and the
symmetric quantile levels). The experiment did not test which of these carries the result.

**Series 28's repaired sign needs no retraining of the network at the grid supply points, and the old
backtest scores stand.** Experiment 669's scores for series 27 and 28 were produced from the wrong
sign, and arm W reproduces them exactly. Arm R's scores differ from them by less than the training
noise.

## Method

### Architecture

- **The network was the lag-enabled mixture-density neural network of [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) for
  the GSP group, unchanged.** [Final models](../final-models.md#demand-at-the-bsps-and-gsps) names it
  as the GSP model of the one-year backtest. Series 27 and 28 were pooled in one network, whose
  weights are shared except for the series embedding (2 entries) and the output offset.
- **The 37 lag-free columns.** The mean and standard deviation over the 51 members of the 7 weather
  variables of the ECMWF ensemble (ENS) at the series' H3 resolution-5 cell (14 columns), 21
  calendar columns (the cosine of the solar zenith angle, the sine and cosine of the azimuth, the
  sine and cosine of the local hour at periods of 24 and 12 hours, a one-hot day of week, a COVID
  flag, three Christmas columns, and three bank-holiday columns), and 2 lead columns (the lead in
  hours over 336, and its square root).
- **The 8 lag columns, with a lag cap of 3.5 hours.** For each of the day lag and the week lag: the
  power over capacity as a z-score clipped at plus or minus 5, a missing flag, and an age code (the
  lag's age in hours at the target time over 336), plus the grid indices of the two lag times. A
  missing lag reads as value 0, flag 1, and the age code of the longest lead. The newest power read
  is the 05:30 reading on the origin day.
- **The knot position and the 14 thermal-lag and solar-gain columns.** One column places the valid
  time among the monthly knots of the output offset (months since 2019-09-01, fractional). The 14
  thermal-lag and solar-gain columns come from experiments 437 and 622 and read the ENS analysis
  proxy. Two of them read the previous UTC day's CAMS irradiance, which the Copernicus Atmosphere
  Monitoring Service (CAMS) publishes at midnight UTC.
- **The encoders, mixer, and output.** A lag encoder takes 83 inputs (3 lag columns, the two
  32-wide expected-weather and expected-datetime embeddings, and the embeddings of the series and
  the lag), and a mixer takes 145 inputs. The loss is the mixture negative log-likelihood, so
  quantiles are read off the mixture by bisection at any levels and sorted. The expected-weather
  table of the lag encoder holds weather and calendar columns only, so it holds no power. The network
  has no width factor, spread column, signal column, synthetic load shift, or prevailing head.
- **Quantile levels.** Every arm read out NGED's 13 delivery levels (0.01, 0.02, 0.05, 0.10, 0.20,
  0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99), which the production `PowerForecast` stores
  ([PR 1709, Store PowerForecast as 13 quantile
  columns](https://github.com/openclimatefix/nged-substation-forecast/pull/1709)). The headline CRPS
  is 2 times the mean pinball loss over those 13 levels, divided by capacity, times 100. Experiment
  669's 11 research levels were also read out, for the reproduction gate against experiment 669 only.
- **Origin.** The network runs at its own 09:00 UTC origin (the 00Z run plus 9 hours), and the
  output is relabelled to 12:00 UTC. Every input read at 09:00 was available at 12:00.
- **The arms differ only in the sign of series 28.** Arm W took experiment 607's observed-power
  grid as stored, which holds NGED's old wrongly signed history. Arm R took the exact negation of
  series 28 in that grid. Experiment 607's grid holds 122,704 D1 readings and 125,117 D6 readings
  and ends 2026-11-06 14:00, and all of them predate 2026-11-25 08:30. Series 27 was identical in
  the two arms. Power enters the code only through `common.OBSERVED_PATH`, then
  `fd._series_and_arrays()` (cached per process), then `clean_stack`. `k633.redirect()`
  (`e00633_common.py`) resets `OBSERVED_PATH` to experiment 607's file on every call, and
  `e00669_fold.py`, `e00669_testrows.py`, and `e00669_score.py` all call it. The per-arm wrapper
  therefore patches the redirect for each arm before any import loads the arrays, and asserts after
  the install that D1's `clean_stack()` row has a positive mean in arm R and a negative mean in arm W.
- **Why the sign can matter to this network.** The lag statistics are not per series: `lag_stats`
  (`e00572_lags.py`) returns one mean and standard deviation per lag, pooled over both series. The
  missing-lag code 0 (30% lag dropout) sits between D1 and D6 in arm W, and near both in arm R. The
  encoders and mixer are shared, use GELU (which is not an odd function), and have only an additive
  per-series embedding (`e00591_model.py`), so in arm W they must learn D1's weather response with
  the opposite sign to D6's, and no weight symmetry maps arm W onto arm R. Four parts are
  sign-equivariant: the per-series z-scored targets (`e00428_data.py`), the per-series offset
  (`e00574_model.py`), the symmetric mixture loss, and the symmetric quantile levels. The pooled lag
  statistics, the shared weights, and the clip were the routes through which the hypothesis could
  hold.

### Training regime

- **Data facts that the design rested on, checked on 2026-12-03.** The rebuilt table has 1,107 extra
  D1 rows and 156 extra D6 rows beyond experiment 607's grid, all zeros with a non-null
  `drop_reason`, and its time column is `time`, not `valid_time`. On the shared keys the values
  match exactly, with D1 negated. Series 27 is identical in the old raw table and the rebuilt
  tables, and series 28's 124,711 readings in the old raw table are exactly the negation of the
  rebuilt values.
- **Schedule.** The full recipe of experiment 669, unchanged: ERA5 and CAMS pre-training on
  pseudo-runs ending 2026-07-31, a step 2 with a fresh mixer of seed 12345 and frozen encoders, and
  a fine-tune with a 90-day half-life on the 730 days before the cut-off, with targets ending 3.5
  hours before it, a 3-day embargo, and 30% lag dropout (15% of those days mask only the day lag).
  Pre-training and step 2 ran per fold and per seed, so the experiment ran 48 of each and 48
  fine-tunes. The pre-training rows needed no per-arm rebuild of weather, because their targets come
  from the cleaned arrays (`e00448_run.py`) and the experiment 633 caches hold weather only. Those
  caches are shared read-only, and their hashes were compared before and after the run.
- **Folds.** Experiment 669's 12 monthly folds, 2025-11 to 2026-10, each refitted on the first of the
  month, with daily origins at 12:00 UTC and a 14-day horizon. The fits were 2 arms, 12 folds, and 2
  seeds (0 and 1), and the seeds were averaged quantile by quantile and sorted. No input extension
  was needed: the cached ENS summaries run to 2026-10-31 and the observed-power grid to 2026-11-10,
  both inside every fold.
- **Departure from the skill.** The folds from 2026-07 score valid times after 2026-07-01, which the
  skill keeps for a finalist. Experiment 669 scored those months too, and the arms had to match its
  folds.
- **Per-arm isolation.** Each arm exported its own `E00669_ROOT` before any import, because
  `e00669_common.py` reads it at import. Otherwise the shared work folder, the pre-trained, step-2,
  model, and statistics files keyed only by month and seed (skipped when present), the `raw_test`
  files, and the `prep418.RAW_DIR` symlinks to experiment 564's `raw_pretrain` would have been shared
  between arms. Every cache that holds power, and the cache of `e00560_data.raw_table`, was
  redirected per arm into this experiment's data folder, because `raw_table` silently loads an
  existing cache of the wrong length. A per-arm scorer read `ROOT/work/gsp/seed_preds`, and the code
  never reused `e00669_score` or `e00669_export`, which read or write `SHARED`.
- **Cleaning.** Both arms kept experiment 669's flag file (experiment 398), so arm W changed nothing
  from experiment 669's recipe. For series 27 and 28 the file holds only `substation_zero` flags,
  which do not depend on the sign. The D15 and D18 cut does not apply, because both are Primaries.
- **Leakage guard.** The `E00669_HIDE=1` gate ran on one fold, as in experiment 669. A test asserted
  that every ENS run used was issued at or before the native origin, and that every lag reading is
  at or before the origin minus 3.5 hours.
- **CAMS-free inference check.** Arm R was rescored on the 12 folds, prediction only, with the two
  previous-day CAMS columns fed as zeros, as experiment 704 did for the Primaries (production stores
  no CAMS). Pre-registered: if the upper bound of the paired interval of the 13-level CRPS
  difference (CAMS-zero minus real CAMS) over the 12 months, on the same networks, is at most 1% of
  arm R's mean 13-level CRPS for that series (the mean over both seeds), the production bundle uses
  zeros. A CAMS-zero forecast that is significantly better also passes. The check used no seed
  margin.
- **Compute.** The estimate was about 2 GPU process-hours (experiment 669 spent about 2 for both
  groups and 12 folds), with a stop line at 4. Every run was inside a memory-capped `systemd-run`
  scope, and a per-phase time log records each job's device, start, and end. The log totals 0.691
  GPU process-hours and 0.322 CPU process-hours.
- **Guards and departures.** The code carried three cheap guards: a test that every attribute taken
  from an imported module exists, a failure record that stores the exception message and traceback,
  and a non-zero exit code for a failed chain that differs from the GPU-busy launcher's. The hash of
  every edited reviewed script was recorded, and a re-check limited to the diff preceded its next
  run. A smoke test ran every later stage on validation rows only. At the maintainer's request, Opus
  wrote and reviewed the code, where the skill's default is Sonnet.
- **Standing practices followed.** Monthly refits; cleaned data; every fitted model's state file and
  loss history saved in `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`;
  stored forecasts of experiment 669 reused as the reference; the tails; loss plots; forecast
  example plots; a draft pull request; origin-time inputs with a test. Not applicable: the
  avoidable-curtailment cost (experiment 669 reports none for GSPs) and the synthetic world gallery
  (nothing is simulated). Load-shift reporting applies only if NGED's event log holds GSP events
  inside the year, and this page reports no four-scenario scores.

### Measurement

- **Truth and rows.** Each arm was scored against truth in its own sign convention, which equals
  scoring arm W's negated and re-sorted series-28 quantiles against the right-signed truth, because
  CRPS is unchanged when forecast and truth are both negated. Arm W was scored on experiment 607's
  grid plus the flags of experiment 398, and arm R on its negation, so the rows are experiment 669's.
  Predictions are stored as Parquet in the experiment's data folder, outside `experiment_store`,
  because `write_predictions` raises for valid times at or after 2026-07-01. The fit code reads out
  only the 11 levels of `common.LEVELS`, so the 13 delivery levels were read out from the saved
  models in a separate pass. For the mean error and the one-sided tails, W's D1 values were negated
  (q01 swaps with q99) before the arms were compared.
- **Metrics.** Per series (27 and 28 separately) and arm: CRPS over the 13 delivery levels, the
  normalised MAE of the median, the MAE and the mean error of the median in MW, q05 to q95 coverage,
  and q01, q05, q95, and q99 coverage and pinball loss, by lead band (days 0 to 1, 1 to 3, 3 to 7, 7
  to 10, and 10 to 14) and by month. Every table gives the scored rows (origin times valid time),
  the distinct held-out readings, and the origin days behind each score.
- **Baselines.** Beside every arm sit the month-by-half-hour climatology from
  `baseline_forecasters.climatology.ClimatologyForecaster` and the production
  `ManualHeuristicForecaster`, both trained on each fold's training window and repeated once per
  seed. Arm W's baselines are in W's convention, so they equal arm R's after negation.
- **Margins and the reproduction gate.** The equivalence margin was a rule fixed before the fits:
  arm R's own seed 0 against seed 1 difference in 13-level CRPS, aggregated over the 12 folds as C1
  and C2 are. The number was read after the fits. The committed script `e00740_margins.py` computed,
  before any fit, experiment 669's seed-pair gaps per series and per fold from its stored forecasts
  (11 levels, which is not the same metric, so they would have sized only an explained gate miss).
  Experiment 669's own audit reproduced its 2026-03 GSP fold to 5e-6 of capacity, so the gate was
  strict: arm W had to match experiment 669's stored forecasts to a maximum absolute quantile
  difference of at most 1e-3 of capacity, per seed, on the 11 levels, on all 12 folds. The scoring
  code read experiment 669's Parquet files directly, because `experiment_store.read_predictions`
  raises on a different `row_set_id`.
- **Contrasts.** A paired bootstrap through `experiment_store.losses_for_bootstrap` and
  `studies.bootstrap.bootstrap_difference_at_level` used the default month blocks (12 blocks), a
  Bonferroni correction over 2 contrasts, and per-seed losses (R seed 0 paired with W seed 0, and R
  seed 1 with W seed 1), so that resampling carries training noise. Each contrast is also reported
  on the MAE of the median, for audit trigger 3.
    - **C1 (verdict).** R minus W, CRPS, series 28, 12 folds.
    - **C2 (verdict, with C1).** R minus W, CRPS, series 27, 12 folds. Series 27's own data are
      identical in both arms, so only the shared weights, the pooled lag statistics, and the clip
      differ.
    - **Seed-noise reference (outside the family).** Seed 0 against seed 1 of arm R, per series,
      at 95%.
- **Verdict map, written before the run.** For each of C1 and C2: supported if the interval excludes
  zero in R's favour and each per-seed pair agrees in direction; equivalent if the interval includes
  zero and lies inside the margin; refuted if the interval excludes zero in W's favour; inconclusive
  otherwise. The hypothesis is supported if C1 and C2 are both supported, and partly supported if
  only one is.
- **Statistical caveat.** The 12 monthly blocks share one year, and the 2 series are 2 of the 4
  bulk and grid supply points, so the interval says nothing about other years or other grid supply
  points.
- **Earlier advice followed.** Report a climatology row beside every contrast (experiment 10);
  refit monthly (experiments 17 and 34); keep the 3-day embargo, frozen encoders, and the P5
  recipe (experiment 574); keep the lag-enabled network at the GSPs (experiments 619, 622, and
  633); report coverage and the one-sided misses by month (experiments 619, 669, and 683); test
  with several seeds (experiments 703 and 704). The experiment departed from none, apart from the
  departure listed above.

## Phase B: production bundle

**Phase B ran after the scoring and changed no scored result.** Its gate held: the reproduction gate
passed, C1 does not favour W (-0.064 points), and arm R beat both climatology and the manual
heuristic on both series with intervals that exclude zero. The bundle is arm R's 2026-10 refit
(cut-off 2026-10-01), which matches the Primaries bundle `bundles/drop/2026-10`, so no new fit and no
input extension were needed. The bundle is in this experiment's data folder, at
`data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/bundle/2026-10/`. Its format is
bundle format 2 of [experiment 727](../00727-step-5-bundle-format-2-re-export/result.md) and
[experiment 705](../00705-production-export-bundle-for-the-primaries-step-5-network/result.md):
weights as one `.npz` per seed, the standardisers, the ordered input columns, the offset knots, a
configuration with the 13 delivery levels, a `model_release` field in the manifest, golden fixtures
of every raw and standardised input and every output at 5 origins, and a reference check that
reproduces the outputs with numpy, polars, and scipy only. A new exporter was needed, because this
network has 3.5-hour lags, 14 thermal-lag and solar-gain columns, the knot column, and a series
embedding. A prediction pass with arm R's root and sign captured the lag statistics and the
`target_mean`, as `e00705_capture.py` does, and the bundle carries the pooled lag statistics.
Nothing was pushed to nged-substation-forecast.
**The bundle's reference check passed.** Run with `python -I` on the 7,020 fixture rows of the 5
origins, `reference_check.py` reproduced the inputs to 4.8e-7, the raw outputs to 9.5e-7, the
quantiles to 2.2e-6 and the contract megawatts to 1.2e-6 of capacity, against limits of 1e-5 and
2e-5. The exporter's CPU quantiles matched the stored GPU readout to 3.7e-6 of capacity at seed 0
and 3.5e-6 at seed 1, against a limit of 2e-5. The bundle takes 5.9 MB.

**The bundle cannot fix five production gaps.** The network runs at a native 09:00 UTC origin that
is relabelled 12:00. Its 3.5-hour lags need power no older than 3.5 hours at run time. No rule exists
for a late ECMWF run. The lag encoder needs expected-weather rows at the lag times. The 14
thermal-lag and solar-gain columns need day 1 of earlier 00Z runs at serve time.

## Files

- **`ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/e00740_margins.py`**: computed the
  seed-pair gaps of experiment 669's stored forecasts per series and fold, before any fit.
- **`e00740_inputs.py`**: built the per-arm power grid, ran the equality tests and the flag check,
  and hashed the shared caches.
- **`e00740_common.py`**: the arms, their roots, the power patch, the review gates, and the failure
  records.
- **`e00740_fit.py`**: the per-arm wrapper over experiment 669's `e00669_fit.py` and
  `e00669_fold.py`, with the per-arm roots and redirected caches (pre-training, step 2, fine-tuning,
  and read-out).
- **`e00740_baselines.py`, `e00740_score.py`, `e00740_report.py`, and `e00740_figures.py`**: the
  baselines, the per-row losses with the reproduction gate and the contrasts, the printed report
  that every number on this page comes from, and the four figures.
- **`run_all.sh` and `gpu.sh`**: the phases script and the memory-capped launcher.
- **`test_e00740_guards.py`**: the tests of the guards.
- **`e00740_bundle.py`, `reference_check.py`, and `bundle_readme.md`**: the phase B exporter, the
  numpy, polars, and scipy reference check that is copied into the bundle, and the bundle's own
  README.
- **`docs/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`**: the figures
  `crps_by_lead.svg`, `monthly_r_minus_w.svg`, `forecast_examples.svg`, and `loss_histories.svg`.
- **Read: `data/NGED/` Delta tables** under `$DATA_PATH_INTERNAL`: the rebuilt
  `cleaned_power_time_series`, for the equality test and the truth.
- **Read: the cached inputs of experiments**
  [633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md) (ENS summaries to
  2026-10-31),
  [564](../00564-pooled-primary-bsp-gsp-m2-reduced/result.md) (pre-training rows),
  [607](../00607-bakeoff-extend-cached-inputs-to-2026-10-31/result.md) (the observed-power grid to
  2026-11-10),
  [620](../00620-bakeoff-final-test-demand-networks-at-primaries/result.md), and
  [398](../00398-load-shift-event-rescore-without-flagged-zero-actuals/result.md) (the flag file),
  and the stored forecasts of experiment 669 (reference and margins).
- **Written: `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`**: `arm_R/` and
  `arm_W/` (each with `inputs`, `work`, `baselines`, `scores`, `checks`, and `hidden_gate`: the
  per-arm matrices, the fitted state files and loss histories, the stored forecasts, and the checks),
  `scores/test/` (the contrasts), `margins/` (the seed-pair gaps), `checks/` (the input checks and
  the cache hashes), `logs/` (the time log), `reviews/` (the review markers), and
  `bundle/2026-10/` (the phase B bundle).
