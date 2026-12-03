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
  None. No difference between arm R (trained on the right sign of series 28) and arm W (trained on
  the wrong sign) was detectable: R minus W is -0.064 points of CRPS at series 28 and +0.026 at
  series 27, and both 97.5% intervals include zero and are wider than the seed-noise margin.
headline: >-
  R minus W continuous ranked probability score (CRPS) over NGED's 13 delivery levels was -0.064
  points of capacity at series 28 (97.5% interval -0.450 to +0.320; seeds +0.043 and -0.170) and
  +0.026 at series 27 (-0.365 to +0.347; seeds +0.111 and -0.060). The seed-noise margins, arm R's
  own seed 0 minus seed 1 gap from one seed pair, were 0.183 and 0.177 points, so both contrasts
  are inconclusive and the pre-registered hypothesis is not supported. Arm R beat month-by-half-hour
  climatology and the manual heuristic at both series (CRPS 12.10 and 10.39 against 13.93 and
  11.33, and 14.77 and 12.03). Arm W reproduced experiment 669 to 1.2e-5 of capacity on all 24
  fold-seeds.
lessons: >-
  The sign of series 28 in training changed the forecast by less than this design can detect, at
  series 28 and at series 27: at series 28 the interval allows arm R anywhere from 0.45 points
  better to 0.32 points worse. The lag statistics differ between the arms (pooled day-lag mean
  0.217 against 0.144 in the first fold), and no lag of series 28 reached the clip at plus or minus
  5 in any fold, so the clip was not a route for the sign to matter. Arm R's two seeds differed by
  0.18 points at each series, against arm W's 0.030 and 0.007 points and experiment 669's 0.008 and
  0.005 points on 11 levels, so the seed-noise margin is specific to arm R and rests on one seed
  pair. Feeding the two previous-day CAMS columns as zeros did not make either series worse by more
  than 1% of CRPS.
take_home_message: >-
  Retraining the grid supply point neural network on the corrected sign of series 28 made no
  difference this experiment could detect at Bicker Fen or Walpole, but the experiment cannot rule
  out a difference of up to about 0.4% of capacity in the forecast's error score either way. The
  earlier one-year backtest's scores (experiment 669) are not shown to be wrong, and the network
  trained on the wrong sign reproduces them. The retrained network (arm R) is packaged as the
  production bundle, at the maintainer's request.
advice:
  - >-
    Treat retraining the grid supply point neural network on series 28's corrected sign as untested
    for gains below about 0.4 points of CRPS: a 12-fold, 2-seed comparison could not detect a gain
    from retraining, and its 97.5% intervals reached about 0.4 points either side of the estimate
    (Verdict).
  - >-
    Compare a retrained network with at least two seeds and a seed-noise margin, because the two
    seeds' R minus W contrasts disagreed in sign at series 28 (+0.043 and -0.170 points) and arm
    R's own seed gap was 0.18 points (Verdict).
  - >-
    Measure the seed gap of the lag-enabled grid supply point network on more than one seed pair
    before sizing a contrast against it: arm R's two seeds differed by 0.18 points of CRPS at each
    series, arm W's by 0.030 and 0.007 points, and experiment 669's by 0.008 and 0.005 points on 11
    levels (seed-noise margin in the Verdict section).
  - >-
    Feed the two previous-day Copernicus Atmosphere Monitoring Service (CAMS) irradiance columns as
    zeros when serving this network, knowing the evidence is one arm and one year: zeros were not
    worse by more than 1% of CRPS at either series, and only series 27's interval (-0.272 to -0.001
    points) excluded zero, in favour of zeros (CAMS-zero check).
  - >-
    Check that a clip is reachable before predicting that a sign matters through it: no lag of
    series 28 was clipped at plus or minus 5 in any of the 12 folds (fit checks).
production_status: candidate
adopted_in: none
---

**Take-home.** Retraining the grid supply point neural network on the corrected sign of series 28
made no difference that this experiment could detect at either grid supply point. At Bicker Fen,
the experiment allows the retrained network to be anywhere from 0.45 points better to 0.32 points
worse, on an error score measured in percent of the substation's capacity. The scores of the earlier
one-year backtest ([experiment
669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md)) are
not shown to be wrong, and the network trained on the wrong sign reproduces them to 1.2e-5 of
capacity. The retrained network (arm R) is packaged as the production bundle.

**We asked whether a forecasting neural network learns better when one of its two training series
has the right sign.** The neural network forecasts the power at two grid supply points (GSPs), which
are the substations where the transmission grid feeds NGED's distribution network. NGED's files
stored one of them, Bicker Fen 132kV (series 28, labelled D1), with the wrong sign before 2026-11-25
08:30 UTC, as the sign-flip audit of NGED's metered series ([experiment
739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) found. The neural network of the
[one-year backtest (experiment
669)](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) was
trained on that wrong sign. Production [PR 1731 (Negate series 28's power before 2026-11-25 08:30
UTC at ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731) repairs the
sign at ingestion, and the workstation's power tables were rebuilt with the repair on 2026-12-03.

**We repeated experiment 669's year of forecasts twice and compared the two runs.** In arm R,
series 28 had the right sign at every half-hour. In arm W, series 28 had the wrong sign at every
half-hour, as in NGED's old stored history, so arm W reproduces experiment 669. The other grid
supply point, Walpole 132kV (series 27, D6), was identical in both arms. Each arm refitted the
neural network on the first of each month from 2025-11 to 2026-10, with 2 random seeds per refit,
and forecast 14 days ahead from a 12:00 UTC origin every day. We scored both arms on the same
243,437 rows, each row one pair of forecast origin and valid time, together with month-by-half-hour
climatology and the production manual heuristic.

**Neither arm forecast detectably better than the other at either grid supply point.** Both arms
beat climatology and the manual heuristic at both series. This design cannot say whether the
retrained neural network is better or worse at Bicker Fen. The interval allows anywhere from 0.45
points of capacity better to 0.32 points worse, and the design cannot tell a gap of that size from a
change of random seed.

## Verdict

**Inconclusive at both grid supply points, and the hypothesis is not supported.** The hypothesis
was that arm R forecasts both series better than arm W, because the shared weights can learn the
weather response that the two series have in common. The decision rule, written before the run,
needed each interval to exclude zero in R's favour with both seed pairs agreeing. Neither interval
excluded zero, and neither interval fitted inside its seed-noise margin, so neither contrast was
supported, refuted, or equivalent. The hypothesis needed both contrasts to be supported, so the
rule's map gives "not supported".

**Each contrast is arm R minus arm W in the continuous ranked probability score (CRPS) over NGED's
13 delivery quantile levels, so a negative value favours R.** CRPS is in points of effective
capacity, which is percent of D1's 170.9 MW and of D6's 384.3 MW. The interval is a paired bootstrap
over the 12 monthly blocks, at 97.5% (Bonferroni over the 2 contrasts). Contrast C1 is series 28 and
contrast C2 is series 27.

**The evidence is one year in 12 monthly blocks, at 2 grid supply points, with two seeds per arm.**
The intervals therefore say nothing about other years or other grid supply points. Both arms'
median forecast at series 28 is also biased high, by about +13 MW (about 7.6% of capacity) over the
year. The bias does not affect the contrast, but it is a forecast-quality problem, and arm W carries
it into its reproduction of experiment 669's backtest.

| Contrast | R minus W | 97.5% interval | Seed 0 | Seed 1 | Seed-noise margin | Verdict |
|---|---|---|---|---|---|---|
| C1: series 28 (D1, Bicker Fen) | -0.064 | -0.450 to +0.320 | +0.043 | -0.170 | 0.183 | inconclusive |
| C2: series 27 (D6, Walpole) | +0.026 | -0.365 to +0.347 | +0.111 | -0.060 | 0.177 | inconclusive |

**The seed-noise margin is the gap between arm R's own two seeds, measured on one seed pair.** The
margin is +0.183 points at D1 (95% interval +0.005 to +0.353) and +0.177 at D6 (+0.001 to +0.359).
The rule that defines the margin was fixed before the fits, and the number was read after them. The
margin is a 95% figure, while the contrast intervals are at 97.5%. An interval that includes zero
and lies inside the margin would have meant equivalence. Both contrast intervals are about twice the
margin in half-width, so neither shows equivalence. The two seeds of each contrast disagree in sign
at both series.

**Arm R's seed gap is much larger than arm W's or experiment 669's, so the margin is specific to arm
R and rests on a single draw.** Arm W's seed 0 minus seed 1 is -0.030 points at D1 and +0.007 at D6.
Experiment 669's seed-pair gaps, on its 11 research levels, were 0.008 points at series 28 and 0.005
at series 27. The larger seed gap in arm R is a finding in its own right, and the experiment did not
test its cause.

**Arm R beat both baselines at both series.** At the same rows, arm R minus climatology is -1.786
points at D1 (95% interval -2.781 to -0.669) and -0.902 at D6 (-1.456 to -0.312). Arm R minus the
manual heuristic is -2.629 at D1 (-3.922 to -1.312) and -1.599 at D6 (-2.252 to -0.976).

**Arm W reproduces experiment 669's forecasts.** The reproduction gate passed: arm W matches
experiment 669's stored forecasts to at most 1.16e-05 of capacity on the 11 research levels, per
seed, on all 12 folds (24 fold-seeds), against a tolerance of 0.001, with the same number of rows and
no unmatched rows in any fold.

## Figures

![CRPS by lead band for each arm and baseline](crps_by_lead.svg)

**Arm R and arm W are close in every lead band at both series, and both sit below climatology and
the manual heuristic out to days 10 to 14.** The largest gap between the arms is about 0.1 points,
at D6 days 0 to 1 and at D1 days 7 to 14.

![Monthly R minus W CRPS](monthly_r_minus_w.svg)

**The monthly gap between the arms has no consistent direction.** At series 28, arm W was ahead
from 2025-11 to 2026-01 and arm R from 2026-06 to 2026-09 (for example 2025-12, R 13.550 against W
12.975, and 2026-09, R 11.818 against W 12.555). The line is the two-seed average difference, and
each cross is one seed's difference. The shaded bar spans plus or minus arm R's own seed 0 against
seed 1 gap in that month.

![Forecast examples from two folds](forecast_examples.svg)

**Both arms follow the daily shape of the observed power more closely in the summer week than in
the winter week, and by the second week of the 14-day forecast their medians flatten towards a
typical day.** Each panel starts at the first origin of a fold: the first week of the 2026-01
(winter) and 2026-07 (summer) folds, and the full 14 days of the 2026-01 fold. Each arm's median and
5% to 95% band are the average of its two seeds. Arm W's series 28 is drawn in arm W's own wrong
sign. The black line is the observed power before cleaning.

![Training and validation loss against epoch](loss_histories.svg)

**In the 2026-01 fold at seed 0, both arms kept the weights saved after epoch 1 of fine-tuning,
because the validation loss stays above its epoch-1 value from then on.** Across all folds, arm W
kept epoch 1 or 2 in all 14 fits of the folds 2025-11 to 2026-05, and epochs 3 to 13 in all 10 fits
of the folds 2026-06 to 2026-10. Arm R kept epoch 1 or 2 in 17 of its 24 fits; the other 7, all in
the folds 2026-05 to 2026-10, kept epochs 5 to 13.

## Results

**Every number comes from the same 243,437 scored rows, which hold 17,751 distinct half-hourly
readings from 365 origin days.** Each row is one origin time and one valid time. The forecast of
each neural network is the average of its two seeds, quantile by quantile, then sorted. The
normalised mean absolute error (nMAE) is the mean absolute error (MAE) of the median forecast as a
percentage of effective capacity. Coverage is the share of readings inside the 5% to 95% quantile
band, which should be 90%. Series 28 and series 27 are substations, so the anonymisation rule does
not restrict these figures.

| Series | Model | CRPS (points) | nMAE (%) | MAE (MW) | Coverage q05 to q95 (%) | Scored rows | Distinct readings | Origin days |
|---|---|---|---|---|---|---|---|---|
| 28 (D1) | arm R network | 12.103 | 27.505 | 47.02 | 87.62 | 243,437 | 17,751 | 365 |
| 28 (D1) | arm W network | 12.162 | 27.408 | 46.85 | 86.59 | 243,437 | 17,751 | 365 |
| 28 (D1) | climatology | 13.929 | 32.086 | 54.85 | 86.32 | 243,437 | 17,751 | 365 |
| 28 (D1) | manual heuristic | 14.772 | 31.202 | 53.34 | 75.51 | 243,437 | 17,751 | 365 |
| 27 (D6) | arm R network | 10.387 | 22.662 | 87.08 | 87.06 | 243,437 | 17,751 | 365 |
| 27 (D6) | arm W network | 10.363 | 22.620 | 86.92 | 88.87 | 243,437 | 17,751 | 365 |
| 27 (D6) | climatology | 11.333 | 24.936 | 95.82 | 85.60 | 243,437 | 17,751 | 365 |
| 27 (D6) | manual heuristic | 12.029 | 25.912 | 99.57 | 78.33 | 243,437 | 17,751 | 365 |

**The table scores the seed-averaged forecast, so its R minus W differences differ slightly from the
contrasts in the verdict table.** In the table, R minus W is -0.059 points at D1 and +0.024 at D6.
The contrasts average the two per-seed differences instead, and give -0.064 and +0.026.

**By lead band, the gap between the arms was at most about 0.11 points at either series.** The
largest gaps were at D6 days 0 to 1, where arm R scored 8.601 against arm W's 8.712 (17,518 rows),
and at D1 days 7 to 10 and 10 to 14, where arm R scored 13.367 and 13.500 against arm W's 13.470 and
13.602 (52,101 and 68,796 rows). Arm R's CRPS stayed below climatology's in every lead band at both
series (D1 days 10 to 14: 13.500 against 13.981; D6: 11.033 against 11.330).

**The arms differ in the tails and in the mean error at D6, but not in a consistent direction.** The
share of readings below the q05 forecast was 6.50% for arm R and 7.13% for arm W at D1, and 6.20% and
4.89% at D6, against a target of 5%. The share above q95 was 5.87% and 6.28% at D1, and 6.74% and
6.24% at D6. The mean error of the median was +12.99 MW (arm R) and +13.03 MW (arm W) at D1, and
+5.79 MW and +3.49 MW at D6.

**On cold winter nights (December to February, 18:00 to 06:00 London time, 30,240 rows from 104
days), arm W had a slightly better (lower) CRPS than arm R at both series.** At D1, arm R scored
12.778 and arm W 12.523, against 13.929 for climatology, which by coincidence equals climatology's
all-year CRPS at D1 to three decimals. At D6, arm R scored 13.719 and arm W 13.562, against 14.137.

**Arm R scored worse than climatology in some months.** At D1 in 2025-11 and 2026-10, arm R scored
14.817 and 13.336, against climatology's 14.805 and 10.597. At D6 in 2025-11, 2026-01, and 2026-02,
arm R scored 15.686, 14.731, and 15.056, against climatology's 15.575, 14.617, and 14.494. Those
months hold 20,160 scored rows (2025-11), 20,832 (2026-01), 18,816 (2026-02), and 19,017 (2026-10)
per series.

## Checks

- **The median forecast sits above the mixture mean forecast by about the same amount in both arms
  and both seeds, so no spread shifts the forecast differently in one arm.** At D1 the median minus
  the mean is +3.767 points of capacity for arm R (seed 0 +3.715, seed 1 +3.820) and +3.485 for arm
  W (+3.555, +3.416). At D6 it is +2.870 for arm R (+3.025, +2.715) and +2.998 for arm W (+3.126,
  +2.870).
- **The error of the median beside each CRPS contrast** points the other way at D1. C1's CRPS
  contrast is -0.064 points (favouring R), and the same contrast on the MAE of the median is +0.098
  points (97.5% interval -0.754 to +1.209; seed 0 +0.339, seed 1 -0.143). The sign of the MAE
  contrast should not be quoted as favouring either arm, because the audit found that November and
  December drive it. At D6 both contrasts are positive (CRPS +0.026, MAE of the median +0.045,
  interval -1.092 to +0.858). Each interval includes zero by a wide margin, so the two contrasts are
  two noisy estimates of a difference near zero.
- **Audit triggers 2 and 3 fired.** Trigger 2 fired because the result contradicts the prediction
  that arm R has a lower CRPS than arm W on both series. Trigger 3 fired because at series 28 the
  CRPS contrast and the contrast on the MAE of the median point in different directions.
- **The clip was ruled out as a route for the sign to matter.** The session tested one explanation
  for trigger 2: that the sign matters through the clip at plus or minus 5 on the lag z-scores. No
  lag of series 28 reached the clip in any fold.
- **The other two routes were not separated.** The pooled lag statistics and the shared weights
  both differ between the arms, and the experiment has no arm that changes only one of them.
- **An Opus audit found nothing blocking.** The audit is in `data/ml-experiments/briefs/e740_audit.md`
  in the private data folder. Recomputed from the stored forecasts, C1 was -0.065 and C2 +0.030
  points, within 0.006 points of the scorer. The arms are different neural networks: their medians
  differ by about 5 points of capacity, and series 28's median correlates +0.63 with the corrected
  readings in arm R and -0.64 in arm W. Leaving out any one month keeps C1 between -0.125 and +0.003
  points. The split of trigger 3 comes from November and December, and the MAE contrast changes sign
  between seeds, so the audit read trigger 3 as noise. None of its findings changed a number or a
  conclusion.
- **The audit noted a bias at series 28.** Series 28's median is biased about +13 MW (about 7.6% of
  capacity) high in both arms (mean error +12.99 MW in arm R and +13.03 MW in arm W). The bias is a
  forecast-quality problem that arm W shares with experiment 669's backtest, which arm W reproduces.
- **The reproduction gate** passed: the largest gap to experiment 669's stored forecasts was
  1.16e-05 of capacity (2026-10, seed 1), against a tolerance of 0.001, with identical row counts
  and no unmatched rows in all 24 fold-seeds.
- **The isolation checks per fold** held in all 12 folds. The target mean of series 28 had opposite
  signs in the two arms (for example +0.0848 and -0.0848 in 2025-11, and +0.0137 and -0.0137 in
  2026-10), the target mean of series 27 was equal, and the 37-column standardiser and the scale of
  the 14 thermal-lag and solar-gain columns were identical across arms.
- **The lag statistics differ between the arms, and the clip was never reached.** The pooled
  day-lag mean was 0.217 for arm R and 0.144 for arm W in 2025-11, and 0.212 and 0.196 in 2026-10.
  The standard deviation was 0.394 and 0.426 in 2025-11, and 0.446 and 0.453 in 2026-10. The share
  of series 28's day and week lags clipped at plus or minus 5 was 0.0 in both arms in every fold.
- **The flag check found one flag reason, `substation_zero`, with 855 flagged half-hours at series
  28 and 1 at series 27.** All of the flagged half-hours fall in the fine-tuning window of every
  fold, and none in a scored window. The `substation_zero` rule does not depend on the sign, and
  scoring dropped no half-hour.
- **The seed-noise reference** is +0.183 points at D1 and +0.177 at D6, from arm R's one seed pair.
  Its own 95% intervals only just exclude zero (D1 +0.005 to +0.353, D6 +0.001 to +0.359). Arm W's
  seed gaps were -0.030 and +0.007 points, so the margin is specific to arm R.
- **The CAMS-zero check passed at both series.** Rescoring arm R with the two previous-day CAMS
  columns fed as zeros changed CRPS by -0.060 points at D1 (95% interval -0.225 to +0.091) and
  -0.115 at D6 (-0.272 to -0.001), against allowed upper bounds of +0.121 and +0.104 (1% of arm R's
  mean CRPS of 12.143 and 10.430). Only the interval at D6 excludes zero. The bundle may therefore
  feed the two CAMS columns as zeros.
- **The leakage gate passed.** One fold was refitted at seed 0 with every power reading from the
  training cut-off on set to missing, and the forecasts moved by at most 3.6e-6 of capacity in arm
  W and 9.0e-5 in arm R, under the limit of 1e-3.
- **The origin-time test passed in both arms, on 365 origins.** In each arm, 560 weather values
  matched the weather summary, and the share of day-lag and week-lag rows with a weather run found
  was 0.99989 of 256,230 rows per series.
- **The hash comparison found all 1,206 shared cache files unchanged.** The comparison's baseline
  was rewritten when the run was relaunched, so a scan of modification times covered the first
  launch. The scan found no file under the data folders of experiments 607, 633, or 669 changed
  during the run.
- **The equality test of the power grids passed, and every phase of the run exited with code 0.**
  The equality test found series 28 negated at every key and every other series unchanged.
- **Compute** was 0.691 GPU process-hours and 0.322 CPU process-hours, as the time log totals them,
  against an estimate of about 2 GPU process-hours and a stop line of 4. The CPU total excludes
  phase B's bundle export, which took 0.016 CPU process-hours. The run took three launches, because
  another session held the GPU, so some phases appear two or three times in the log, and both totals
  include the repeats.

## Lessons

**A difference of 0.1 points of capacity between two neural networks cannot be read from a year of
two-seed fits.** The 97.5% intervals of the two contrasts reach about 0.36 to 0.39 points either side
of the estimate. Arm R's two seeds differ by 0.18 points at each series, which is more than either
estimated contrast.

**Arm R's two seeds differed far more than arm W's, and the experiment did not test why.** Arm R's
seed 0 minus seed 1 was +0.183 points at D1 and +0.177 at D6. Arm W's was -0.030 and +0.007, and
experiment 669's 11-level gaps were 0.008 and 0.005. A seed-noise margin taken from one seed pair of
one arm is a single draw.

**The sign of series 28 changed the forecast by less than this design can detect, although every
learned input differs.** The pooled lag mean differs by up to 0.073 in the first fold, the target
mean of series 28 has the opposite sign, and the shared encoders cannot map one sign onto the other
by symmetry. One untested explanation is that the sign-equivariant parts of the design (the
per-series standardised targets, the per-series offset, the symmetric mixture loss, and the
symmetric quantile levels) absorb most of the sign. The experiment did not test the explanation.

**The one-year backtest's scores for series 27 and 28 are not shown to be wrong.** Experiment 669's
scores were produced from the wrong sign, and arm W reproduces them to 1.2e-5 of capacity. Arm R's
scores differ from arm W's by an amount this design cannot tell apart from zero.

## Method

### Architecture

- **The neural network was the lag-enabled mixture-density neural network of [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) (the
  one-year backtest) for the GSP group, unchanged.** [Final
  models](../final-models.md#demand-at-the-bsps-and-gsps) names it as the GSP model of the one-year
  backtest. Series 27 and 28 were pooled in one neural network, whose weights are shared except for
  the series embedding (2 entries) and the output offset.
- **The neural network reads 37 lag-free columns.** They are the mean and standard deviation over
  the 51 members of 7 weather variables of the European Centre for Medium-Range Weather Forecasts
  (ECMWF) ensemble (ENS), at the series' cell of the H3 hexagonal grid at resolution 5 (14 columns);
  21 calendar columns (the cosine of the solar zenith angle, the sine and cosine of the azimuth, the
  sine and cosine of the local hour at periods of 24 and 12 hours, a one-hot day of week, a COVID
  flag, three Christmas columns, and three bank-holiday columns); and 2 lead columns (the lead in
  hours over 336, and its square root).
- **The 8 lag columns, with a lag cap of 3.5 hours.** For each of the day lag and the week lag: the
  power over capacity as a z-score clipped at plus or minus 5, a missing flag, and an age code (the
  lag's age in hours at the target time over 336), plus the grid indices of the two lag times. A
  missing lag reads as value 0, flag 1, and the age code of the longest lead. The newest power read
  is the 05:30 reading on the origin day.
- **The knot position and the 14 thermal-lag and solar-gain columns.** One column places the valid
  time among the monthly knots of the output offset (months since 2019-09-01, fractional). The 14
  thermal-lag and solar-gain columns come from experiment 437 (input bundles for the pooled demand
  neural network) and experiment 622 (lag-enabled against lag-free neural networks at the bulk and
  grid supply points), and read the ENS analysis proxy. Two of them read the previous UTC day's
  irradiance, which the Copernicus Atmosphere Monitoring Service (CAMS) publishes at midnight UTC.
- **The encoders, mixer, and output.** A lag encoder takes 83 inputs (3 lag columns, the two
  32-wide expected-weather and expected-datetime embeddings, and the embeddings of the series and
  the lag), and a mixer takes 145 inputs. The loss is the mixture negative log-likelihood, so
  quantiles are read off the mixture by bisection at any levels and sorted. The expected-weather
  table of the lag encoder holds weather and calendar columns only, so it holds no power.
- **Quantile levels.** Every arm read out NGED's 13 delivery levels (0.01, 0.02, 0.05, 0.10, 0.20,
  0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99), which the production `PowerForecast` stores
  ([PR 1709, Store PowerForecast as 13 quantile
  columns](https://github.com/openclimatefix/nged-substation-forecast/pull/1709)). The headline CRPS
  is 2 times the mean pinball loss over those 13 levels, divided by capacity, times 100. Experiment
  669's 11 research levels were also read out, for the reproduction gate against experiment 669 only.
- **Origin.** The neural network runs at its own 09:00 UTC origin (the 00Z run plus 9 hours), and
  the output is relabelled to 12:00 UTC. Every input read at 09:00 was available at 12:00.
- **The arms differ only in the sign of series 28.** Arm W took the observed-power grid of
  experiment 607 (which extended the cached inputs to 2026-10-31) as stored, which holds NGED's old
  wrongly signed history. Arm R took the exact negation of series 28 in that grid. Experiment 607's
  grid holds 122,704 D1 readings and 125,117 D6 readings and ends 2026-11-06 14:00, and all of them
  predate 2026-11-25 08:30. Series 27 was identical in the two arms. Power enters the code only
  through `common.OBSERVED_PATH`, then `fd._series_and_arrays()` (cached per process), then
  `clean_stack`. `k633.redirect()` (`e00633_common.py`) resets `OBSERVED_PATH` to experiment 607's
  file on every call, and `e00669_fold.py`, `e00669_testrows.py`, and `e00669_score.py` all call
  it. The per-arm wrapper therefore patches the redirect for each arm before any import loads the
  arrays, and asserts after the install that D1's `clean_stack()` row has a positive mean in arm R
  and a negative mean in arm W.
- **Why the sign can matter to this neural network.** The lag statistics are not per series:
  `lag_stats` (`e00572_lags.py`) returns one mean and standard deviation per lag, pooled over both
  series. The missing-lag code 0 (30% lag dropout) sits between D1 and D6 in arm W, and near both in
  arm R. The encoders and mixer are shared, use GELU (which is not an odd function), and have only
  an additive per-series embedding (`e00591_model.py`), so in arm W they must learn D1's weather
  response with the opposite sign to D6's, and no weight symmetry maps arm W onto arm R. Four parts
  are sign-equivariant: the per-series z-scored targets (`e00428_data.py`), the per-series offset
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
  was needed: the cached ENS summaries run to 2026-10-31 and the observed-power grid to 2026-11-06
  14:00, both beyond every fold.
- **Departure from the ml-experiment skill.** The folds from 2026-07 score valid times after
  2026-07-01, a period the ml-experiment skill keeps for a finalist. Experiment 669 scored those
  months too, and the arms had to match its folds.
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
  previous-day CAMS columns fed as zeros, as experiment 704 (CAMS-free inference for the Primaries'
  neural network) did for the Primaries, because production stores no CAMS. Pre-registered: if the
  upper bound of the paired interval of the 13-level CRPS difference (CAMS-zero minus real CAMS) over
  the 12 months, on the same neural networks, is at most 1% of arm R's mean 13-level CRPS for that
  series (the mean over both seeds), the production bundle uses zeros. A CAMS-zero forecast that is
  significantly better also passes. The check used no seed margin.
- **Compute.** The estimate was about 2 GPU process-hours (experiment 669 spent about 2 for both
  groups and 12 folds), with a stop line at 4. Every run was inside a memory-capped `systemd-run`
  scope, and a per-phase time log records each job's device, start, and end. The log totals 0.691
  GPU process-hours and 0.322 CPU process-hours, not counting phase B's 0.016 CPU process-hours.
- **Guards and departures.** The code carried three cheap guards: a test that every attribute taken
  from an imported module exists, a failure record that stores the exception message and traceback,
  and a non-zero exit code for a failed chain that differs from the GPU-busy launcher's. The hash of
  every edited reviewed script was recorded, and a re-check limited to the diff preceded its next
  run. A smoke test ran every later stage on validation rows only. At the maintainer's request, Opus
  wrote and reviewed the code, where the ml-experiment skill's default is Sonnet.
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
  to 10, and 10 to 14) and by month. Every table gives the scored rows (one row per pair of origin
  time and valid time), the distinct held-out readings, and the origin days behind each score.
- **Baselines.** Beside every arm sit the month-by-half-hour climatology from
  `baseline_forecasters.climatology.ClimatologyForecaster` and the production
  `ManualHeuristicForecaster`, both trained on each fold's training window and repeated once per
  seed. Arm W's baselines are in W's convention, so they equal arm R's after negation.
- **Margins and the reproduction gate.** The equivalence margin was a rule fixed before the fits:
  arm R's own seed 0 against seed 1 difference in 13-level CRPS, aggregated over the 12 folds as C1
  and C2 are. The number was read after the fits. The committed script `e00740_margins.py` computed,
  before any fit, experiment 669's seed-pair gaps per series and per fold from its stored forecasts.
  Those gaps are on 11 levels, a different metric from the 13-level CRPS, so the plan used them only
  to judge whether a miss of the reproduction gate could be explained by seed noise. Experiment
  669's own audit reproduced its 2026-03 GSP fold to 5e-6 of capacity, so the gate was strict: arm W
  had to match experiment 669's stored forecasts to a maximum absolute quantile difference of at
  most 1e-3 of capacity, per seed, on the 11 levels, on all 12 folds. The scoring code read
  experiment 669's Parquet files directly, because `experiment_store.read_predictions` raises on a
  different `row_set_id`.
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
  with several seeds (experiments 703 and 704). The experiment followed all of this earlier advice.

## Phase B: production bundle

**Phase B ran after the scoring and changed no scored result.** Its gate held: the reproduction gate
passed, C1 does not favour W (-0.064 points), and arm R beat both climatology and the manual
heuristic on both series with intervals that exclude zero. The bundle is arm R's 2026-10 refit
(cut-off 2026-10-01), which matches the Primaries bundle `bundles/drop/2026-10`, so no new fit and no
input extension were needed. The bundle is in this experiment's data folder, at
`data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/bundle/2026-10/`. Nothing was
pushed to nged-substation-forecast.

**The page flags arm R as a production candidate because the maintainer asked for arm R's 2026-10
refit as the GSP production bundle.** Arm R trains on the corrected sign, its bundle was exported
only after the reproduction gate and the phase B gate passed, and it beats both baselines at both
series, though it is not shown to beat arm W.

**The bundle uses bundle format 2 of the step-5 bundle re-export ([experiment
727](../00727-step-5-bundle-format-2-re-export/result.md)) and the Primaries' production export
([experiment 705](../00705-production-export-bundle-for-the-primaries-step-5-network/result.md)).**
The bundle holds the weights as one `.npz` per seed, the standardisers, the ordered input columns,
the offset knots, a configuration with the 13 delivery levels, a `model_release` field in the
manifest, golden fixtures of every raw and standardised input and every output at 5 origins, and a
reference check that reproduces the outputs with numpy, polars, and scipy only. A new exporter was
needed, because this neural network has 3.5-hour lags, 14 thermal-lag and solar-gain columns, the
knot column, and a series embedding. A prediction pass with arm R's root and sign captured the lag
statistics and the `target_mean`, as `e00705_capture.py` does, and the bundle carries the pooled lag
statistics.

**The bundle's reference check passed.** Run with `python -I` on the 7,020 fixture rows of the 5
origins, `reference_check.py` reproduced the inputs to 4.8e-7, the raw outputs to 9.5e-7, the
quantiles to 2.2e-6 and the contract megawatts to 1.2e-6 of capacity, against limits of 1e-5 and
2e-5. The exporter's CPU quantiles matched the stored GPU readout to 3.7e-6 of capacity at seed 0
and 3.5e-6 at seed 1, against a limit of 2e-5. The bundle takes 5.9 MB.

**Five production gaps lie outside what the bundle can fix:**

- **The native origin is 09:00 UTC, relabelled 12:00.** The inputs have to be built as of 09:00
  UTC and the output labelled 12:00 UTC, which happens outside the bundle.
- **The 3.5-hour lags need power no older than 3.5 hours at run time.** Power that has not arrived
  by then reads as a missing lag, so the forecast loses the lag input whenever the telemetry is
  late.
- **The production code has no rule for a late ECMWF run.** The bundle cannot say which ENS run to
  use when the expected 00Z run has not arrived.
- **The lag encoder needs expected-weather rows at the lag times.** Those times lie before the
  origin, so the serving code has to keep weather rows for past times as well as for the forecast
  horizon.
- **The 14 thermal-lag and solar-gain columns need day 1 of earlier 00Z runs at serve time.** The
  serving code has to keep the first day of earlier ENS runs as well as the latest run.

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
  2026-11-06 14:00),
  [620](../00620-bakeoff-final-test-demand-networks-at-primaries/result.md) (the final test of the
  demand neural networks at the Primaries), and
  [398](../00398-load-shift-event-rescore-without-flagged-zero-actuals/result.md) (the flag file),
  and the stored forecasts of experiment 669 (reference and margins).
- **Written: `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`**: `arm_R/` and
  `arm_W/` (each with `inputs`, `work`, `baselines`, `scores`, `checks`, and `hidden_gate`: the
  per-arm matrices, the fitted state files and loss histories, the stored forecasts, and the checks),
  `scores/test/` (the contrasts), `margins/` (the seed-pair gaps), `checks/` (the input checks and
  the cache hashes), `logs/` (the time log), `reviews/` (the review markers), and
  `bundle/2026-10/` (the phase B bundle).
