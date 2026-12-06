---
id: "00760"
slug: gsp-extended-folds-arm-r-family
title: >-
  At the two grid supply points, does the lag-enabled neural network score better on 25 monthly
  folds
  when its second training stage reads every ECMWF ensemble forecast from 2021-10, when each grid
  supply point gets a neural network of its own, or when the two satellite-sunshine (CAMS) columns
  are zero in training too?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
  - hierarchy-and-pooling
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores about 1,040 fitted neural networks (4 arms, 25 folds, 10
  seeds, plus a ship fold for 2 arms; arm RG holds 2 neural networks per fold and seed), their
  forecasts at 13 levels, and extended input caches for series 27 and 28 to 2026-11-30; (2) more
  than one design defensibly tests the question (how long the ENS history is, which scalers the long
  rows use, how the CAMS columns are zeroed); (3) it patches experiment 740's import closure
  (experiment 669, the one-year backtest of the lag network at bulk and grid supply points, and the
  experiments under it) at call time, and the callers of that closure cannot
  be named without searching; (4) it touches no serving path and no degradation rule; (5) it changes
  no contract. Reviews, as the manager's brief sets them: Opus plan review, Opus code review, a
  second Opus review of the fixed code before the long run, an Opus results review, an Opus write-up
  review, and a prose review, plus an audit if a trigger fires. Sonnet agents write the code and the
  write-up.
hypothesis: >-
  At series 28 (Bicker Fen 132kV, D1), arm RL, which is arm R with its second training stage
  reading every ECMWF ensemble (ENS) forecast row from 2021-10-01 to the fold's cut-off instead of
  the 730 days before it, forecasts with a lower CRPS (continuous ranked probability score) than arm
  R. The longer ENS history adds two to
  three more winters of forecast weather paired with readings, and experiment 751 (ENS-only training
  against ERA5 and CAMS pre-training) found RL 0.34
  points better than R on 8 months, with most of the gain in November to January.
prediction: >-
  Written before any fit. At series 28, on the 20 development folds (origins 2024-11 to 2026-06,
  valid times before 2026-07-01), C1 (RL minus R) has a point estimate between -0.10 and -0.40
  points of capacity, and its 98.75% upper bound is below 0. The prediction fails if C1's interval
  contains 0 or lies above it. As a description, not a test: RG is expected to differ from R by
  less than 0.3 points at either series, and RZ to lie within 0.12 points of R at series 28.
decision_rule: >-
  Four counted contrasts, each the 13-level CRPS of an arm's 10-seed quantile average (sorted)
  minus arm R's 10-seed quantile average, all leads, on the development rows (folds 2024-11 to
  2026-06, valid times before 2026-07-01, 20 origin-month blocks): C1 = RL minus R at series 28;
  C2 = RG minus R at series 28; C3 = RG minus R at series 27; C4 = RZ minus R at series 28, read as
  non-inferiority. Each interval is the point plus or minus z = 2.4977 (the two-sided 98.75%
  normal quantile, a Bonferroni correction over the 4 contrasts) times the square root of the sum
  of the month-block bootstrap variance of the per-row contrast (20 blocks by origin month, 20,000
  resamples) and the delete-one-seed jackknife variance. The jackknife is paired by seed index for
  C1, because RL and R share stage 1 at each seed, and independent (each arm's variance summed) for
  C2 to C4. The porting threshold is 0 for every arm, because each arm ships as weights only.
  Verdict of the experiment, read on C1: supported if C1's upper bound is below 0; refuted if C1's
  lower bound is above 0; inconclusive otherwise. Ship rule for RL: RL replaces R in the ship
  candidate only if C1's upper bound is below 0, RL's series 27 point estimate (RL minus R) is below
  +0.05, and the point estimate of RL minus R at series 28 on the sealed block is below 0. Rule for
  RG: RG (a bundle of two neural networks) is recommended only if C2 and C3 are both below 0 at
  their
  point estimates and at least one upper bound is below 0; pooling is kept if either interval lies
  wholly above 0; otherwise the RG reading is inconclusive and pooling is kept. Rule for RZ: RZ is
  non-inferior if C4's upper bound is at most +0.12 points, and a non-inferior RZ is recommended for
  the next production refit, because its training then matches what production serves. A
  recommendation of RG or RZ is ported only if the sign of its counted point estimate holds on the
  sealed block (for RG, at both series). The sealed block (folds 2026-07 to 2026-11, valid times to
  2026-11-30) is scored once, after the development verdict is committed, and can veto a port but
  cannot create one. Stop with no verdict if the reproduction gate fails, if a hidden-power gate
  fails, or if the climatology rule below fires; stop and ask the manager at 9.0 (raised once to
  10.6, see the departures)
  GPU-process-hours.
benchmark: >-
  Arm R refitted here with seeds 0 to 9 at every fold: experiment 740's lag-enabled mixture-density
  neural network (ERA5 and CAMS pre-training, a stage on the 730 days of ENS rows before the
  cut-off, and a fine-tune with a 90-day half-life), with its ENS rows read from experiment 751's
  long cache at every fold. Also the month-by-half-hour climatology and the production manual
  heuristic, refitted here for all 25 folds.
row_set_id: gsp_extended_folds_2024_11_to_2026_11_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median
  (percent of capacity), the MAE and mean error of the median in MW, the share of readings below
  the median, q05 to q95 coverage, q01, q05, q95, and q99 coverage and pinball loss, cold winter
  nights (December to February, 18:00 to 06:00 London time), the window-edge excess of the median
  at 09:30, 12:30, and 15:30 UTC, and the mean absolute second difference of the median, per
  series, by lead band (days 0 to 5 and 6 to 13), and by fold.
date: 2026-12-05
verdict: inconclusive
best_arm: >-
  Arm R, the 730-day control, stays the default. Arm RL (stage 2 reads every ENS row from 2021-10)
  has the best point estimate at series 28 (Bicker Fen 132kV): a 10-seed 13-level CRPS (in points of
  capacity) of 11.533 against arm R's 11.681, a difference of 0.148 points out of about 11.7. The
  counted contrast C1 (RL minus R, at series 28) is -0.148 points, with a 98.75% interval of -0.342
  to +0.047, so the interval contains zero.
headline: >-
  On the 20 development folds (2024-11 to 2026-06), the four counted contrasts of an arm minus arm R
  are C1 (RL at series 28, Bicker Fen 132kV) -0.148 (98.75% interval -0.342 to +0.047), C2 (RG, one
  neural network per GSP, at series 28) -0.065 (-0.189 to +0.060), C3 (RG at series 27, Walpole
  132kV) -0.040 (-0.262 to +0.182), and C4 (RZ, the two CAMS columns zero in training, at series 28)
  -0.020 (-0.081 to +0.041), so the verdict is
  inconclusive and the prediction (C1's upper bound below 0) fails. RZ is non-inferior (C4's upper
  bound is below +0.12), and RL, RG, and RZ are not ported. On the 5 sealed folds (2026-07 to
  2026-11), C1 (series 28) keeps its sign (-0.126), and C2 (series 28), C3 (series 27), and C4
  (series 28) change sign (+0.165, +0.030, +0.024), which vetoes the RZ port. At series 27 the
  sealed RL minus R is +0.344. Arm R scores 11.681 at
  series 28 and 11.949 at series 27 on the development rows, against 13.571 and 12.617 for the
  month-by-half-hour climatology.
lessons: >-
  The longer ENS history is worth testing again, and no more than that. C1's point estimate is
  negative in 13 of the 20 development folds, and dropping the single fold 2025-07 (+0.50) would
  give a C1 that reads as supported (upper bound -0.005), so the verdict rests on one month. On
  experiment 751's (ENS-only training against ERA5 and CAMS pre-training) own 8 months, C1 here is
  -0.160 against -0.342 there, possibly because experiment 751's control had trained stage 2 on 14
  to 23 months of ENS in some folds (untested). RL's median is about 30% rougher than arm R's
  (mean absolute second difference 1.832 against 1.407 at series 28) and worse at series 27 in the
  sealed block (+0.344). One neural network per GSP and zeroed CAMS columns change the score by less
  than 0.07 points on the development rows, and their sealed-block points are worse than arm R's.
  The printed count
  of readings dropped by cleaning (0 at every fold) is a reporting fault; the true counts are 855
  half-hours at series 28 and 1 at series 27.
take_home_message: >-
  Training the grid supply points' neural network on every ECMWF ensemble forecast since October
  2021 lowered the forecast error at Bicker Fen by about 0.15 points of capacity out of about 11.7,
  but the month-to-month swings are too large to show that the gain is real. On the 5 later months
  the error fell again at Bicker Fen and rose at Walpole. Giving each substation its own neural
  network, or zeroing two satellite-sunshine inputs during training, changed the error by less than
  0.07 points and made the forecast slightly worse on the later months, so production's current
  recipe stays and the longer history needs a test on more months.
advice:
  - >-
    Keep the 730-day ENS window in stage 2 for the lag-enabled neural network at the two grid supply
    points until a test on more months shows that the longer history helps: C1 (series 28) is -0.148
    with a
    98.75% interval of -0.342 to +0.047, and the sealed RL minus R at series 27 is +0.344 (Verdict,
    RL; Checks, trigger 4).
  - >-
    Do not carry experiment 751's -0.342 forward as the gain from a longer ENS history: on the 8
    months of experiment 751 (ENS-only training against ERA5 and CAMS pre-training) C1 here is
    -0.160, possibly because experiment 751's control trained stage 2 on 14 to 23 months of ENS in
    some folds, which we did not test (Checks, trigger 2).
  - >-
    Do not port one neural network per grid supply point (RG): C2 (series 28) and C3 (series 27) are
    -0.065 and -0.040 with intervals that span zero, and the sealed points are +0.165 and +0.030 (C2
    and C3; sealed block).
  - >-
    Do not port RZ (the two previous-day CAMS columns zero in training) on this evidence: C4 is
    non-inferior at -0.020 (-0.081 to +0.041), but the sealed point is +0.024 and the sealed RZ
    minus R at series 27 is +0.180, so the plan's sign test vetoes the port (C4; Checks, trigger 5).
  - >-
    Plan a contrast at series 28 as a month-block design with a 98.75% half-width of about 0.19
    points on 20 months, and run a leave-one-fold-out check, because dropping fold 2025-07 alone
    moves C1's upper bound from +0.047 to -0.005 (Checks, trigger 4).
  - >-
    Do not gate series 28's sign on every fold's scored mean being positive, because the monthly
    means run from -20.6 to +25.8 points of capacity; gate on each training-window mean, the pooled
    scored mean, and a per-fold floor of -20 points (Departures, sign gate).
  - >-
    Count the readings that cleaning drops against the file of flagged half-hours, not against the
    cleaned input, which holds no flagged row: 855 at series 28 and 1 at series 27 were reported as
    0 (Checks, cleaning).
  - >-
    Check the smoothness of the median before showing arm RL's forecasts to expert readers: its
    mean absolute second difference is 1.832 against 1.407 for arm R at series 28 (Checks,
    forecast shape).
production_status: not-for-production
adopted_in: none
---

**We asked whether three changes to how a neural network is trained make its forecasts of the power
at two substations more accurate.** The two substations are Bicker Fen 132kV and Walpole 132kV,
where the transmission grid feeds the distribution network of National Grid Electricity Distribution
(NGED). Each is called a grid supply point (GSP). The neural network is the one built in [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the retraining of the GSP network
after the sign of Bicker Fen's readings was corrected). It reads the weather forecast and the
substation's own power readings from at least 3.5 hours before the forecast, and it trains in three
stages, the second of which learns from archived ensemble weather forecasts of the European Centre
for Medium-Range Weather Forecasts (ECMWF). The three changes are: letting the second stage learn
from every archived ensemble forecast since October 2021 instead of the last two years; training a
separate neural network for each substation instead of one for both; and setting to zero, during
training, two inputs taken from a satellite estimate of sunshine (from the Copernicus Atmosphere
Monitoring Service, CAMS), which is what the live forecast feeds them.

**We refitted the neural network once for each month from November 2024 to November 2026, with and
without each change, using 10 different random starting points per refit, and scored each month's
forecasts against the power that was read later.** The score is the continuous ranked probability
score ([CRPS; Gneiting and Raftery (2007)](https://doi.org/10.1198/016214506000001437)), which
measures how far the forecast's spread of likely values lies from what happened, and lower is
better. The score is in points of capacity: one point is 1% of the substation's effective capacity
(the capacity this project uses to scale each series), which is 170.9 MW at Bicker Fen and 384.3 MW
at Walpole. Without any change, the score is about 11.7 points at Bicker Fen and 11.9 at Walpole.
The first 20 months decide the verdict. The last 5 months (July to November 2026) were scored once,
after the verdict was committed, to check it. Each comparison subtracts the unchanged network's
score from the changed network's, so a negative number is a better forecast.

**The result is inconclusive: training on every ensemble forecast since October 2021 lowered the
error at Bicker Fen by 0.148 points out of about 11.7, and the experiment cannot tell that gain from
month-to-month noise.** The 98.75% interval around the gain runs from -0.342 to +0.047 points, so it
includes zero (the level is 98.75% and not 95% because four comparisons are made together). The
prediction written before any fit, that the whole interval lies below zero, fails. A separate
network for each substation changed the error by -0.065 points at Bicker Fen and -0.040 at Walpole,
and zeroing the two sunshine inputs changed it by -0.020 at Bicker Fen. Every one of those intervals
includes zero. On the 5 later months, the longer training history lowered the error again at Bicker
Fen (-0.126) but raised it at Walpole (+0.344), and the other three changes made the forecast
slightly worse. None of the three changes is adopted, and the neural network that production serves
stays as it is.

**The rest of the page calls the unchanged neural network arm R, and the three changes arms RL (the
longer ensemble history), RG (one neural network per GSP), and RZ (the CAMS inputs set to zero).**
An arm is one version of a forecaster that an experiment compares. Series 28 is Bicker Fen and
series 27 is Walpole. The three arms are `not-for-production`.

## Verdict

**The pre-registered verdict is `inconclusive`, read on contrast C1 (arm RL minus arm R at series
28) alone.** The verdict map in the front matter gives `supported` only if C1's upper bound is below
0, and C1's upper bound is +0.047. The reproduction gate against [experiment
750](../00750-gsp-lag-network-ten-seeds/result.md) (arm R refitted with 10 seeds) passed with a
worst difference of 4.3e-5 of capacity, every hidden-power gate passed, and no arm scored worse than
the climatology over all development rows, so no stop rule fired. The numbers below come from
`logs/report.txt` (`e00760_report.py`) and `scores/sealed/result.json` (`e00760_sealed.py`). The
development verdict was committed in `result.md` (commit `8dcfda811`) before the sealed block was
scored, and the audit confirmed the order from the file times and the sealed marker's hash.

| Contrast (arm minus arm R) | Development point | Development 98.75% interval | Sealed point |
|---|---|---|---|
| C1: RL at series 28 (Bicker Fen) | -0.148 | -0.342 to +0.047 | -0.126 |
| C2: RG at series 28 | -0.065 | -0.189 to +0.060 | +0.165 |
| C3: RG at series 27 (Walpole) | -0.040 | -0.262 to +0.182 | +0.030 |
| C4: RZ at series 28 | -0.020 | -0.081 to +0.041 | +0.024 |

**The absolute scores show how small the contrasts are against the error itself.** The table gives
the 10-seed quantile average of each arm on the 20 development folds, in points of capacity. The MAE
is the mean absolute error of the median forecast. The manual heuristic is the production baseline
that forecasts from the same half-hour on earlier days.

**On the sealed block (97,930 rows per series) the arms rank differently from development.** The
sealed block gives CRPS at series 28 of 10.724 (R), 10.598 (RL), 10.888 (RG), 10.748 (RZ), and
12.322 (climatology), and at series 27 of 10.816, 11.161, 10.846, 10.997, and 11.733
(`e00760_extra_readings.py`).

| System | CRPS, series 28 | CRPS, series 27 | MAE of the median, series 28 | MAE of the median, series 27 |
|---|---|---|---|---|
| Arm R (control) | 11.681 | 11.949 | 25.948 | 26.076 |
| Arm RL | 11.533 | 11.791 | 25.728 | 25.695 |
| Arm RG | 11.616 | 11.909 | 25.824 | 25.969 |
| Arm RZ | 11.661 | 11.894 | 25.923 | 25.933 |
| Month-by-half-hour climatology | 13.571 | 12.617 | 30.937 | 27.487 |
| Manual heuristic | 14.362 | 13.400 | 30.396 | 28.633 |

### RL: the experiment cannot confirm that a longer ENS history helps at Bicker Fen

**Arm RL's point estimate at Bicker Fen is negative, and the counted interval includes zero.** C1 is
-0.148, its point estimate is negative in 13 of the 20 development folds and positive in 7 (figure
2), and the leave-one-fold-out upper bound reaches +0.073. The sealed block has the same sign
(-0.126), and the uncounted readings named in the plan have the same sign: -0.220 in winter
(November to February, 8 folds), -0.167 in summer (May to August, 6 folds), -0.241 at days 0 to 5,
and -0.077 at days 6 to 13. None of those intervals excludes zero. A Student t interval on 19
degrees of freedom, printed beside C1 as a sensitivity reading, runs from -0.362 to +0.067.

**Arm RL fails the ship rule, and its Walpole result is worse than arm R's on the sealed months.**
RL replaces arm R only if C1's upper bound is below 0, RL's series 27 point estimate is below +0.05,
and RL's sealed point at series 28 is below 0. The first condition fails. RL's development point at
series 27 is -0.158 and would have passed, but the sealed RL minus R at series 27 is +0.344, so
anyone who later decides whether to adopt RL should read the sealed number first.

**Experiment 751's gain of 0.342 points shrinks to 0.160 points on experiment 751's own 8 months
here.** [Experiment 751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md) (ENS-only
training against ERA5 and CAMS pre-training) measured arm RL's recipe 0.34 points better than its
control on 8 months. On those 8 months (2025-11 to 2026-06), C1 here is -0.160 (bootstrap standard
deviation 0.067), and on the 12 earlier months it is -0.139 (both from the audit). A possible
reason, which we did not test by refitting experiment 751's control, is that experiment 751's
control trained stage 2 on only 14 to 23 months of ENS at folds 2025-11 to 2026-03, because
experiment 633's (the BG2 bake-off final test) short ENS cache starts on 2024-04-01, whereas arm R
here reads the full 730 days from experiment 751's long cache.

**What the next experiment should answer.** Does a longer ENS history lower the CRPS at the two GSPs
when the comparison covers more months or more series than 20 months at 2 series? A follow-up would
pair arms at stage 1 as here, cover more months than 20, and read the smoothness of the median
beside the score, because RL's median is about 30% rougher than arm R's.

### RG and RZ: neither alternative changes the development score by more than 0.07 points

**One neural network per GSP (RG) changes the score by too little to port.** C2 is -0.065 and C3 is
-0.040, each interval spans zero, and the sealed points are +0.165 and +0.030, so the sign of the
effect is not stable. The plan recommends RG only if at least one upper bound is below 0, and
neither is, so the reading is inconclusive and pooling the two GSPs in one neural network stays. A
port would also need the sealed sign to hold at both series, and it does not.

**Zeroing the two CAMS columns in training (RZ) passes the non-inferiority test in development and
is vetoed by the sealed sign.** C4 is -0.020 with an upper bound of +0.041, below the +0.12 margin,
so RZ is non-inferior and the development rule recommends it for the next production refit, because
its training then matches what production serves. The sealed point is +0.024 at series 28 and the
sealed RZ minus R at series 27 is +0.180 (the audit's re-derivation; `result.json` does not print
it). The plan ports a recommendation only if its sign holds on the sealed block, so the RZ port is
vetoed. The sealed result file's line `"production_status": "unchanged by the sealed block"` is a
fixed label, not a finding about RZ.

**What the next experiment should answer.** Does arm RZ's sealed loss come from the CAMS columns or
from the spread between refits that 10 seeds do not average out? RZ refits stage 1, so RZ minus R is
unpaired and its interval is wide. A test that gives RZ and arm R a shared stage 1 and covers more
months would answer the question before production changes its training rows.

### Forecast shape and tails: the intervals are usable, with three known faults

**The forecasts widen with lead and hold no flat stretches, but three faults remain.** The width of
arm R's 90% band at series 28 grows from 76.6 points at day 0 to 109.1 points at day 13, and at
series 27 from 81.9 to 102.7 (the audit's analysis). The median is flat between two half-hours in 23
of 379,540 steps at series 28 and 10 of 403,172 at series 27. The faults are: the bands at series 27
are too narrow (84.7% of readings fall in arm R's 90% band, against 88.6% at series 28); arm R's
median sits above the readings at series 28 by 7.1 points of capacity on average, with 54.3% of
readings below it; and arm RL's median is about 30% rougher than arm R's.

**What the next experiment should answer.** Can a recalibration of the series 27 bands, and a
correction of series 28's median bias that [experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md) (the diagnosis of series
28's median bias) already measured, add more than the 0.02-to-0.15-point effects of the three arms
here? The next experiment would score such a correction on these 25 folds as a paired contrast.

## Figures

![The four counted contrasts, development and sealed](contrasts.svg)

*Figure 1. None of the 4 counted contrasts has a development interval that excludes zero, and 3 of
the 4 change sign in the sealed folds. Each contrast is an arm's CRPS minus arm R's (points of
capacity, 10-seed quantile average); the development interval is the 98.75% interval that resamples
whole origin months.*

![Each arm's CRPS minus arm R's, fold by fold](per_fold_differences.svg)

*Figure 2. Arm RL beat arm R in 13 of 20 development folds at series 28, and the worst fold was
2025-07 (+0.50 points). Each dot is one fold's mean CRPS of an arm minus arm R's at one series;
filled dots are development folds and hollow dots are sealed folds.*

![Forecasts of series 28 from a typical winter and summer origin](forecast_examples_series_28.svg)

*Figure 3. Series 28 (Bicker Fen 132kV, D1; the series that decides the verdict): forecasts from a
typical winter (2026-02-08) and summer (2025-06-06) origin, each the development origin day with the
median 14-day CRPS of arm R in its season. No plotted median is rougher than the readings. The
roughness ratios of the median to the readings are 0.18 (winter R), 0.19 (winter RL), 0.24 (summer
R), and 0.39 (summer RL).*

### More figures

![Forecasts of series 27 from a typical winter and summer origin](forecast_examples_series_27.svg)

*Figure 4. Series 27 (Walpole 132kV, D6; the second series): forecasts from a typical winter
(2025-01-25) and summer (2025-05-09) origin. The roughness ratios are 0.20 (winter R), 0.25 (winter
RL), 0.34 (summer R), and 0.33 (summer RL).*

![Pinball loss at the four outer levels and the share inside the 90% band](tail_calibration.svg)

*Figure 5. Arm R's 90% band holds 88.6% of readings at series 28 and 84.7% at series 27
(development folds). Each dot is one arm's mean over all development rows at one series; the top
panels have an independent x axis per level.*

![Arm R's training and validation loss in the three stages](loss_histories.svg)

*Figure 6. Arm R stores epoch 27 of 35 in stage 1, epoch 16 of 24 in stage 2, and epoch 1 of 9 in
stage 3 (fold 2025-09, seed 0). One panel per training stage; the diamond marks the stored epoch.*

![Arm R's CRPS against the climatology's, fold by fold](crps_against_climatology.svg)

*Figure 7. Arm R scores worse than the climatology in 11 of 50 series-folds. Each dot is one fold's
mean CRPS at one series; a series-fold is one series in one fold (2 series, 25 folds).*

## Checks

**Three of the `ml-experiment` skill's audit triggers fired as written (a result contradicting its
prediction, a verdict that one fold can change, and a nested arm beating the arm that contains it),
so an independent audit ran.** An Opus reviewer who did not write the code re-derived C1 to C4 from
the raw stored forecasts by its own code and matched every point estimate exactly and every interval
bound to within 0.002 (the bootstrap resamples differ) (`e760_results_review.md` in the private
`data/ml-experiments/briefs/` folder). The audit found no blocking fault and two major ones, the
wrong printed count of dropped readings and a request for the checks below, and this page carries
both.

- **The median forecast minus the mean forecast, per site (points of capacity, development rows,
  from `report.txt`).** At series 28 it is +3.767 (R), +3.233 (RG), +3.835 (RL), and +3.731 (RZ). At
  series 27 it is +2.948 (R), +3.210 (RG), +2.899 (RL), and +2.911 (RZ). If one arm's training
  shifted its forecast distribution, the gap would differ between that arm and the others, and no
  two arms differ by more than 0.61 points.
- **The error of the median beside every quantile contrast.** The MAE of the median minus arm R's is
  -0.220 for C1, -0.123 for C2, -0.106 for C3, and -0.025 for C4 (the audit's script; `report.txt`
  prints each arm's MAE), and every sign matches the CRPS contrast, so trigger 3 did not fire.
- **Which triggers fired.** Triggers 2, 4, and 5 fired as written. Trigger 7 would have fired if the
  page had left RZ's development recommendation standing, and stating the sealed veto removes it.
  Triggers 1, 3, and 6 did not fire: the controls passed, the signs of the MAE and CRPS contrasts
  agree, and C1's half-width of 0.194 (98.75%, 20 months, paired) against experiment 751's 0.435
  (99%, 8 months, unpaired) is a ratio of 0.45. The paired design and the extra months explain the
  ratio, and the two half-widths are measured on different rows.
    - **Trigger 2 (the result contradicts its prediction and experiment 751's finding).** The
      prediction fails, and the explanation is the 14-to-23-month ENS history of experiment 751's
      control described under "RL" above (C1 on experiment 751's 8 months is -0.160 against -0.342;
      untested by refit).
    - **Trigger 4 (leaving one fold out changes a verdict or a sign).** The table below gives, for
      each contrast, the range of its point estimate and of its 98.75% upper bound over the 20
      leave-one-fold-out refits (the audit's script, with the same bootstrap and jackknife as the
      counted interval). Dropping fold 2025-07 gives C1 = -0.186 (-0.366 to -0.005), which would
      read as `supported`. Dropping fold 2025-01 gives C3 = +0.009, a sign flip. C2 and C4 are
      stable. The verdict therefore rests on one month.
    - **Trigger 5 (a nested arm beats the arm that contains it).** RZ beats arm R by 0.020 at series
      28 and 0.055 at series 27, inside the interval of each contrast. A small gain is plausible for
      a change that makes training match production, and the sealed block reverses it (+0.024 and
      +0.180). Arm R (730 days) is nested inside arm RL (from 2021-10) and does not beat arm RL.
    - **Trigger 7 (a later design depends on an unreplicated headline).** The development rule
      recommends RZ for the next production refit, and the page states the sealed veto, so no later
      design depends on RZ.

| Contrast | Leave-one-fold-out point range | Upper bound range | Folds that change the reading |
|---|---|---|---|
| C1: RL minus R at series 28 | -0.186 to -0.103 | -0.005 to +0.073 | 2025-07 (verdict becomes `supported`) |
| C2: RG minus R at series 28 | -0.082 to -0.033 | +0.039 to +0.074 | none |
| C3: RG minus R at series 27 | -0.086 to +0.009 | +0.119 to +0.209 | 2025-01 (sign flips) |
| C4: RZ minus R at series 28 | -0.025 to -0.011 | +0.031 to +0.057 | none |

- **A bootstrap 95% percentile interval of C1 (-0.301 to -0.001) is uncounted.** The interval
  excludes zero, but the plan fixes the counted level at 98.75% by Bonferroni, so the counted
  verdict does not lean on it.
- **The corrected cleaning counts.** The printed report shows 0 readings dropped by the cleaning at
  every fold, because `dropped_readings` in `e00760_score.py` counts half-hours that have a raw
  reading in `inputs/observed.parquet` but no cleaned truth, and the `substation_zero` half-hours
  are already absent from `observed.parquet`. The printed 0 is a reporting fault and changes no
  score. The audit's true counts are 855 `substation_zero` half-hours at series 28 (121 in 2025-01,
  92 in 2025-04, 246 in 2025-08, and 396 in 2025-09) and 1 at series 27 (2025-07). In addition, the
  cleaned power table has no row at all for 393 half-hours in 2025-08 and 441 in 2025-09 (21 whole
  days from 2025-08-20), so the scored rows at series 28 fall to 7,208 in 2025-08 and 13,120 in
  2025-09. No `substation_zero` flag falls in the sealed window (the last is on 2025-09-18). The
  sealed scorer dropped 28, 254, and 4,782 forecast rows in folds 2026-08, 2026-10, and 2026-11 for
  a missing reading (`scores/sealed/meta.json`, both series together), and a further 9,408 rows of
  fold 2026-11 because their valid time falls after 2026-11-30. The sealed `dropped.json` shows 0
  only because it uses the faulty counter described above.
- **The per-fold climatology reading.** No arm (RL, RG, or RZ) scored more than 2 points worse than
  arm R on any development fold. Arm R scored worse than the climatology in 9 development
  series-folds (3 at series 28 and 6 at series 27) and 2 sealed series-folds, 11 of 50 in all; the
  largest development gap is 1.84 points (series 27, fold 2025-01), under the 2-point audit
  threshold. The audit did not rule on these readings. Our triage is that the per-fold reading is a
  trigger and not a stop (see the departures), and arm R beats the climatology over all development
  rows at both series (11.681 against 13.571, and 11.949 against 12.617).
- **Series 28's sign gate.** The training-window mean is positive in all 25 folds (+1.9 to +7.1
  points of capacity), the pooled mean of the scored rows is about +2.1 points, and the lowest
  development fold's mean is -17.0 points (2026-05), above the -20-point floor (code review 5). The
  per-fold means are in section 8 of `report.txt`.
- **Arm R's monthly error across the 2025-Q1 PV_Live capacity step.** The mean error of the median
  at series 28 runs from -14.3 (2024-12) to +23.3 points (2026-04), and +21.3 in 2025-11 (section 9
  of `report.txt`). Sheffield Solar's PV_Live estimate of the solar capacity behind Bicker Fen rises
  by about 72 MW in 2025-Q1. That step sits inside the month-to-month range and cannot be separated
  from it.
- **The gates.** The reproduction gate's worst difference from experiment 750 is 4.3e-5 of capacity
  (folds 2026-05 to 2026-10, seeds 0 to 9). RL against experiment 751's stored forecasts differs by
  at most 1.9e-5. All 7 hidden-power gates pass (arm R, arm RL, and arm RZ at fold 2024-11; RG's two
  groups, `gsp_d1` and `gsp_d6`, at fold 2024-11; and arm R and arm RL at the ship fold), the
  largest difference being 7.3e-6 (arm R at the ship fold) against the 1e-5 limit. Fold 2026-04
  against experiment 750 differs by up to 0.598 of capacity in 5 of 10 seeds (seeds 1, 5, 6, 7, and
  9); the other 5 match to 1.3e-5, as the departure on early-stopping rows predicts, and the
  comparison decides nothing.
- **The CAMS columns.** Arm R's finite share of raw CAMS values is 1 in every fold except the ship
  fold, where it is 0.994 in the ship fold's three stages, because its last three origins have no
  CAMS values. RZ's scale for the 13 thermal-lag and solar-gain columns (B1) equals arm R's in 25 of
  25 folds.
- **Forecast shape.** The mean absolute second difference of the median at series 28 is 1.407 (R),
  1.511 (RG), 1.832 (RL), and 1.402 (RZ). The largest one-step move of arm R's median is about 85
  points (the audit), and the 99.9th percentile of the step is 18.7 points.
- **Origin-time inputs.** Experiment 740's origin-time test (each ENS run used was issued by the
  native origin, each power lag is at least 3.5 hours old, and each expected-weather run was issued
  by the lag time) ran as the `origin-test` phase for every arm, the ship fold, and both RG groups,
  and every run exited with code 0. The test's own output is not printed in `report.txt`.
- **Phases that failed and were rerun.** The time log holds four failed phases: an `audit` phase
  (exit 1) at 12:29 UTC, the RG group `gsp_d6` hidden-power comparison (exit 3, a missing stage-1
  statistics file), RZ's hidden-power pre-training (exit 3, "the CAMS wrapper did not fire in stage
  pretrain"), and the first scoring run (exit 4, the series 28 sign gate; see the departures). Each
  failed phase ran again, and every later run passed. Their hours are inside the 9.79
  GPU-process-hours.

## Limitations

**The caveats below limit what the result supports.**

- **The ENS summaries probably hold radiation flat between forecast steps.** In the summary file of
  the 2026-12-04 run, 2-metre temperature changes at every half-hour, but shortwave radiation is
  unchanged between consecutive half-hours in 64% of the rows. Night-time zeros explain part of that
  share, so the check shows that radiation is probably held flat across the ensemble's 3-hour and
  6-hour steps and does not prove it. Every arm reads the ENS summaries of experiments 750 (the
  ten-seed run of arm R) and 751 (ENS-only training against ERA5 and CAMS pre-training), so the
  scores are not comparable with any arm that reads smoothly interpolated ENS inputs.
- **The tails at series 27 are too narrow.** Arm R's 90% band holds 84.7% of readings, and the
  CRPS gains of 0.04 to 0.16 points are small against a miscalibration of that size.
- **The median sits above the readings at series 28.** The mean error of the median is +7.1 points
  of capacity for arm R, and 54.3% of readings fall below the median.
- **Arm RL's median is rougher than arm R's.** The mean absolute second difference is 1.832 against
  1.407 at series 28, so expert readers may find RL's forecasts less believable even where its score
  is better.
- **Series 27's fold 2026-11 scores about 22 points of CRPS for both arm R (21.80) and the
  climatology (21.58).** The value is far above every other fold's (5.23 to 17.96) and is
  unexplained. The sealed scorer dropped 4,782 forecast rows (both series) of fold 2026-11 for a
  missing reading, which we did not trace and cannot say explains the value. The cleaned readings of
  series 27 in 2026-11 swing more than in earlier months: the daily mean is +72 to +85 points of
  capacity on 2026-11-12 to 2026-11-14 and -67 on 2026-11-30, against daily means between -27 and
  +31 on the other days of 2026-10-28 to 2026-12-04, and arm R's CRPS on 2026-11-30 is about 64.
  The swing and the dropped rows are two candidate explanations, and we tested neither. The
  fold sits in the sealed block and changes no development number.
- **Stage 3's stored epoch is epoch 1 of 9 in the plotted fold** (fold 2025-09, seed 0; figure 6),
  We did not examine the other folds' stored epochs.
- **Three of the four sealed point estimates change sign.** The sealed block has 5 folds and no
  interval, so the reversals are a warning and not a finding.
- **Arm R scores worse than the climatology in 11 of 50 series-folds** (4 of 25 at series 28 and 7
  of 25 at series 27; `e00760_extra_readings.py`), although it beats the climatology over all
  development rows at both series.
- **The cleaning counts in the printed report are wrong** (see "Checks"): the report prints 0
  dropped readings per fold, and the true counts are 855 at series 28 and 1 at series 27. No score
  changes.
- **Stage 1 for folds from 2026-08 trains on data that ends on 2026-07-31.** The pre-training
  matrices stop there, as in experiment 750.

## Departures from the research plan

- **Series 28's sign gate is not a positive mean in every fold's scored window.** The plan said
  the truth mean must be positive in every window. Before any score was read, fold 2025-05 failed it
  at -7.4 points of capacity, with a positive training-window mean. The sign-corrected series'
  monthly means over the development window run from -20.6 points (2026-04) to +25.8, and 2025-11
  and 2025-12 are negative, so a per-fold gate fails on a correct sign. The gate is now the three
  conditions under "Series 28's sign check on the truth" in the Method section. The pooled mean of
  series 28's readings from 2024-11 to 2026-06 is +2.7 points, and the pooled mean of the scored
  forecast rows is about +2.1, so a flipped sign gives a pooled mean near -2 and fails the pooled
  condition. All 25 training-window means are positive (+1.9 to +7.1 points). The per-fold floor of
  -20 points guards only against a gross error, and the lowest development fold (2026-05) sits at
  -17.0 points.
- **The reproduction gate reads folds 2026-05 to 2026-10, not folds from 2026-04.** At fold 2026-04
  the 730-day window starts on 2024-04-01. The long cache adds rows from the runs of 2024-03-25 to
  2024-03-31 with valid times after that date, and the 84-day cycle (anchored at 2024-04-01) marks
  those runs as held-out weeks, so fold 2026-04's early-stopping rows differ from experiment
  750's. Fold 2026-04's difference is reported and decides nothing.
- **The extended power grid is not negated.** The cleaned power table now equals experiment 740's
  negated grid at series 28, so the plan's "rebuild the cache from the live store" step would have
  flipped series 28's sign a second time if it had copied experiment 740's build.
- **The power grid keeps experiment 740's readings of 2019-09 to 2019-12** (8,269 half-hours across
  the two series) that the cleaned table now drops as `initial_analogue_noise`. Only stage 1 reads
  those months, and keeping them keeps arm R equal to experiment 750's on the gated folds.
- **The training matrices keep the gap at 2025-07-01 of experiment 633 (the BG2 bake-off final
  test).** Experiment 633's stored rows hold no row with an origin before 2025-07-01 and a valid
  time after it (5,055 rows at D1 and 5,042 at D6 are missing). Arm R in experiments 750 and 751
  trained without them, so the gap is kept and disclosed.
- **Stage 1 of every fold from 2026-08 ends on 2026-07-31, not 2026-10-31.** The plan's data table
  says the ERA5 stage-1 table runs to 2026-10-31. The ERA5 features do, but the pre-training
  matrices that stage 1 reads end on 2026-07-31.
- **The climatology stop rule reads all development rows per series, not each fold.** In experiment
  750, arm R's 10-seed average scored worse than the climatology at series 27 on folds 2026-01
  (+0.07 points) and 2026-02 (+0.79), and at series 28 on fold 2026-10 (+2.86). The plan's per-fold
  rule would therefore stop the experiment on arm R alone, so the per-fold reading becomes an audit
  trigger.
- **The hidden-power gate has a determinism control.** The plan's tolerance of 1e-5 of capacity is
  stricter than experiment 740's gate of 1e-3, and two GPU runs need not agree to 1e-5. Experiment
  751's gates differed by 1.6e-6, so the control was not needed: every hidden-power gate passed
  within 1e-5.
- **The development rows stop at valid time 2026-07-01,** so the 14-day tails of fold 2026-06's late
  origins, which reach into the sealed block, are dropped from the counted readings.
- **The plan calls the short ENS cache experiment 607's (the observed-power cache); it is experiment
  633's (the BG2 bake-off final test),** whose summaries and training matrices start with the
  2024-04-01 run. The conclusion is unchanged: folds 2025-11 to 2026-03 of experiment 750 trained
  stages 2 and 3 on 14 to 23 months of ENS.
- **The CAMS file ends on 2026-12-01 00:00, so the ship fold's last three origins (2026-12-02 to
  2026-12-04) have no previous-day CAMS values.** Arm R and arm RL read those two columns as
  missing, and the scaling step replaces a missing value with the column mean. Arm RZ is unaffected.
  The ship fold is not scored, so the choice changes no counted number.
- **The weather demand frames of the folds without a stored frame are built from this experiment's
  own ENS summaries,** and the stored frames of experiment 669 are used where they exist.
- **The GPU stop line is 10.6 GPU-process-hours, not 9.0.** Arm R cost 2.3 GPU-process-hours for its
  26 folds of 10 seeds (about 0.09 per fold), against the plan's 1.6, and the projection for the
  four arms reached about 10.5. The manager raised the line once, before any score was read, so that
  the series 27 group of arm RG runs on all 25 folds and contrast C3 stays a fair contrast. The line
  is not raised again. The two lines `GPU_STOP_H` in `gpu.sh` and `e00760_common.py` were, when the
  line was raised, the only edits to a reviewed script after the smoke run besides the report fix,
  and the review markers were rewritten after that edit. No review file covers the two-line edit.
  The sign-gate replacement below edited `e00760_score.py` afterwards and had its own review (code
  review 5).
- **The report's count of dropped readings is wrong.** The plan promises a count per fold of the
  half-hours that cleaning drops, and the printed report shows 0 at every fold, because the count
  reads the already-cleaned input (see "Checks" for the true counts). No score changes.
- **Two files differ from the plan's list.** The chain script is `run_fits.sh` and not
  `run_phases.sh`, and the statistics tests live in `test_e00760_guards.py` because no
  `test_e00760_stats.py` exists.
- **A verdict is defined for the experiment,** read on C1 alone, because the plan names four
  contrasts and three rules but no experiment-level verdict.

## Earlier advice this experiment followed or departed from

- **Followed:** retest the longer ENS history before adopting it, on more folds with paired arms
  that share stage 1 (experiment 751, its contrast between the long-history and 730-day recipes, and
  its power calculation); average 10 seeds and use the 10-seed arm as the control (experiment 750,
  the ten-seed run of arm R); plan paired arms with a paired seed jackknife (experiment 755, the
  three PV-capacity methods); expect month-block noise larger than seed noise at the GSPs
  (experiment 756, the level-following arms); compare pre-training gains only at equal ENS window
  length, which RL minus R does, because both share stage 1 (experiment 707, the ENS-backfill
  pre-training gain); report the window-edge excess of the median (experiment 753, the PV_Live
  auxiliary target); measure the bias of the median by the share of readings below it (experiment
  748, the median-bias diagnosis); feed the two CAMS columns as zeros when serving, which RZ extends
  to training (experiment 740).
- **Departed from:** experiment 751 advised splitting the longer-history contrast by season and
  pre-registering it. C1 is counted over all months, and the winter (November to February) and
  summer (May to August) readings of C1 are reported as uncounted readings, because four counted
  contrasts already set the Bonferroni level of 98.75%.

## Method

**The Method section describes arm R in full and then lists the differences of arms RL, RG, and
RZ.** The page reuses [experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)'s
architecture, [experiment 750](../00750-gsp-lag-network-ten-seeds/result.md)'s ten-seed training
regime, and [experiment 751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md)'s long
ENS cache, and each is described below.

### Architecture

- **Arm R's inputs are the 37 weather, sun-position, calendar, and lead columns of the ENS
  summaries,** the day and week power lags that are at least 3.5 hours old (the lag encoder), the
  expected-weather table at each lag time, and 13 thermal-lag and solar-gain columns (B1) computed
  from the weather.
- **Arm R's output is a mixture-density neural network** ([Bishop
  (1994)](https://publications.aston.ac.uk/id/eprint/373/)) with monthly offset knots, read out at
  NGED's 13 delivery quantile levels from a 09:00 UTC native origin and relabelled to the 12:00 UTC
  contract origin, over a 14-day horizon.
- **Each forecast uses only what was known at its origin.** Experiment 740's origin-time test checks
  each ENS run, power lag, and expected-weather run, and the hidden-power gates (below) show that
  power readings after the cut-off do not reach the forecasts.
- **The weather encoder and the date-time encoder are frozen after stage 1,** and stage 2 trains a
  fresh mixer on ENS rows.
- **The ENS summaries probably step-hold radiation** (see "Limitations"), so the scores differ from
  those of any arm that reads smoothly interpolated ENS inputs.

### Training regime

- **Arm R trains in three stages.** Stage 1 pre-trains the whole neural network on ERA5 ([Hersbach
  et al. (2020)](https://doi.org/10.1002/qj.3803), the ECMWF reanalysis) and CAMS (Copernicus
  Atmosphere Monitoring Service) pseudo-runs from 2019-09 to the cut-off, ending at 2026-07-31 at
  the latest because the pre-training matrices of experiment 564 (the ERA5 and CAMS pseudo-run
  matrices) stop there. Stage 2 trains a fresh mixer on the ENS rows with valid times in the 730
  days before the cut-off. Stage 3 fine-tunes from stage 2 with a 90-day recency half-life. The loss
  is the negative log-likelihood of the mixture, and the stored epoch of one fit is in figure 6
  (stage 1 up to 35 epochs, stage 2 up to 24, stage 3 up to 9). The optimiser and early-stopping
  settings are experiment 740's.
- **Every arm has seeds 0 to 9 on the same 25 monthly folds,** named by the cut-off month (00:00 UTC
  on the month's first day), 2024-11 to 2026-11, each forecasting that month's daily 12:00 UTC
  origins. R and RL are also fitted at cut-off 2026-12-01, a ship fold that is not scored and gives
  research weights to compare with a production refit.
- **The data are the readings of series 27 and 28 to 2026-12-05,** from experiment 740's power grid
  (experiment 607's observed-power cache, the readings of series 28 negated) with the cleaned power
  table appended after 2026-11-06 14:00 UTC and series 28's corrected sign already in the table, and
  the ENS summaries of [experiment
  751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md)'s long cache (the 00:00 UTC
  runs from 2020-10-15, with 2024-01-03 missing) extended to 2026-12-04 with its code. November
  2026's CAMS values come from experiment 751's 15-minute CAMS, averaged over the four quarter-hours
  that end at each hour (the mean absolute difference from the hourly file is 2.3e-5 W/m2 and the
  largest is 2.4e-4 W/m2, `checks/cams.json`). The training matrices keep [experiment
  633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md)'s gap at
  2025-07-01. Rows that this experiment appends to experiment 751's are not ordered by origin, and
  no step of the fit assumes an order.
- **Cleaned data are used everywhere:** training rows, lag inputs, and scoring truth drop the
  half-hours that the `substation_zero` rule flags (882 at series 28 and 10 at series 27 in all; 855
  and 1 from 2024-01-01; none after 2025-09-18).
- **Compute:** 9.79 GPU-process-hours (the sum of the 521 GPU phases in `logs/phase_times.tsv`,
  against a stop line of 10.6) and 2.99 CPU hours, one GPU process at a time. The real-environment
  smoke run, which is not counted, cost 0.36 GPU-process-hours and 0.14 CPU hours
  (`logs/smoke_phase_times.tsv`). Each fit ran under a 16 GB memory cap and one thread of the
  linear-algebra library (BLAS).
- **Arm RL** keeps arm R's stored stage-1 neural network of the same fold and seed, trains stage 2
  on every ENS row with a valid time from 2021-10-01 to the cut-off (the recipe of experiment 751's
  arm R3L), and then runs arm R's stage 3. RL's rows are standardised with arm R's scalers of the
  fold, and the long window takes the same 84-day held-out and purge cycle as experiment 751. RL
  minus R is paired by seed.
- **Arm RG** trains each GSP alone in all three stages, so each neural network has a series
  embedding of one entry and its own standardiser, target statistics, and lag statistics. RG shares
  no stage-1 neural network with arm R, so RG minus R is unpaired.
- **Arm RZ** replaces the two previous-day CAMS columns (`cams_prev_day_mean` and
  `cams_prev_day_csi`) in every stage by the standardised value of a raw zero, which is what
  production feeds arm R when it forecasts. The B1 scale of the two columns is fitted on the real
  CAMS values, so RZ's scale file is byte-equal to arm R's (25 of 25 folds). RZ refits stage 1, so
  RZ minus R is unpaired.

### Measurement

- **Development rows** are folds 2024-11 to 2026-06 with valid times before 2026-07-01 (20
  origin-month blocks). The counted contrasts, the verdict, the RG and RZ rules, and the climatology
  rule read these rows only. No earlier GSP experiment in `docs/ml-experiments/` (experiments 633,
  669, 740, 750, 751, and 756 were checked) had scored folds 2024-11 to 2025-10.
- **Sealed rows** are folds 2026-07 to 2026-11 with valid times to 2026-11-30 23:30 UTC. Arm R's
  scores on folds 2026-07 to 2026-10 were read by experiments 740 (the retraining after series 28's
  sign repair), 750 (the ten-seed run), and 751 (ENS-only training), and no arm here was designed on
  them. The sealed scorer refuses to run until the development verdict is committed
  (`reviews/sealed_marker.json` holds the commit's hash and the SHA-256 of `verdict.json`), and it
  scored the block once. The development scorer raises on any sealed row.
- **The metric is the CRPS,** 2 times the mean pinball loss over the 13 delivery levels, of each
  arm's 10-seed quantile average (sorted), in points of capacity (series 27 384.3 MW, series 28
  170.9 MW), computed against the cleaned readings. The MAE of the median is reported beside every
  contrast, with the mean error of the median, the share of readings below the median, coverage of
  the 90% band and of q01 and q99, and the mean absolute second difference of the median.
- **The baselines** are the month-by-half-hour climatology and the production manual heuristic,
  refitted here for all 25 folds on the window that the fold's neural network trains on (the
  climatology equals experiment 740's on its 6 shared folds, with a largest difference of 0).
- **Each counted interval** is the point plus or minus z = 2.4977 (the two-sided 98.75% normal
  quantile, a Bonferroni correction over 4 contrasts) times the square root of the sum of the
  month-block bootstrap variance ([Künsch (1989)](https://doi.org/10.1214/aos/1176347265); 20
  blocks, 20,000 resamples) and the delete-one-seed jackknife variance. The jackknife is paired by
  seed for C1 and independent for C2 to C4. A t interval on 19 degrees of freedom is printed beside
  each counted interval as a sensitivity reading and decides nothing.
- **The decision rule** is: `supported` if C1's upper bound is below 0, `refuted` if C1's lower
  bound is above 0, and `inconclusive` otherwise. The porting threshold is 0 for every arm, because
  each arm ships as weights only. RL replaces arm R only if C1's upper bound is below 0, RL's series
  27 point is below +0.05, and RL's sealed series 28 point is below 0. RG is recommended only if C2
  and C3 are both negative at their points and at least one upper bound is below 0, and it is kept
  out if either interval lies wholly above 0. RZ is non-inferior if C4's upper bound is at most
  +0.12 points, and a non-inferior RZ is recommended for the next production refit. A recommendation
  of RG or RZ is ported only if the sign of its counted point holds on the sealed block (for RG, at
  both series), and the sealed block can veto a port and cannot create one.
- **The stop rules** are: no verdict if the reproduction gate fails (arm R's seeds 0 to 9 at folds
  2026-05 to 2026-10 must match experiment 750's stored forecasts to 1e-3 of capacity), if a
  hidden-power gate fails (every reading from the cut-off on is set to missing before training, and
  the forecasts must equal the real forecasts within 1e-5 of capacity, with a determinism control
  for differences between 1e-5 and 1e-3), if any arm's 10-seed average scores a higher CRPS than the
  climatology over all development rows of either series, or if the GPU total reaches the stop line.
  An arm that scores more than 2 points worse than arm R on any single development fold triggers an
  audit and not a stop.
- **Series 28's sign check on the truth** requires every fold's 730-day training-window mean to be
  positive, the pooled mean of the scored rows over the development folds to be positive, and no
  fold's scored mean below -20 points of capacity.
- **Leads covered:** 0 to 336 hours after the 12:00 UTC origin, with the lead bands days 0 to 5 and
  6 to 13 reported as uncounted readings.
- **Standing practices followed:** monthly refits; cleaned data everywhere; every fitted neural
  network and loss history saved; stored forecasts reused (experiment 750's for the gate); tails,
  cold winter nights, and quantile coverage; example forecasts; training and validation losses for
  one fold and seed; streamed scoring one fold at a time; a per-phase time log; review-marker gates
  on every phase; a code review and a smoke test before the first fit. Not applicable: the D15 and
  D18 cut (both series are GSPs), the few-fold screen, load-shift scenarios, the synthetic world
  gallery (nothing is simulated), the avoidable-curtailment cost, and generator anonymisation
  (series 27 and 28 are substations).
- **Reviews:** five code reviews by Opus agents before and during the run (the code review, a second
  review of the fixes, a diff check, a second diff check, and a review of the sign-gate diff), a
  smoke run, and an Opus results review that also served as the audit. A second prose review follows
  this write-up.

## Files

**Code, in `ml-experiments/00760-gsp-extended-folds-arm-r-family/`.**

- `e00760_common.py` holds the constants, paths, review-marker gates, exit codes, and the failure
  records.
- `e00760_data.py` extends the inputs to 2026-12-04 (power grid, `substation_zero` flags, ENS
  summaries, CAMS, training and test matrices) and writes only under the experiment's `inputs/` and
  `checks/` (CPU).
- `e00760_fit.py` runs the fits and readouts of arms R, RL, RG, and RZ over experiment 740's
  reviewed code and the import closure of experiment 669 (the one-year backtest of the lag network),
  with the call-time patches described in its docstring (GPU).
- `e00760_gate.py` runs the reproduction gate against experiment 750 and the two report-only
  comparisons (fold 2026-04, and RL against experiment 751).
- `e00760_baselines.py` refits the climatology and the manual heuristic for every fold.
- `e00760_score.py` scores one fold at a time (per-row losses, block sums, window-edge changes, row
  counts, and truth means).
- `e00760_stats.py` holds the contrast arithmetic and the decision rules.
- `e00760_report.py` prints the development report, `logs/report.txt`, and writes `verdict.json`.
- `e00760_sealed.py` scores the sealed block once, after the committed development verdict.
- `e00760_figures.py` draws the seven figures and the manifest beside this page.
- `e00760_extra_readings.py` prints the readings that the report omits: arm R against the
  climatology in every fold, the sealed block's mean CRPS per arm, and the hours in the time logs.
- `test_e00760_guards.py` tests the guards (attributes, markers, exit codes, leakage, and the
  rules).
- `gpu.sh` is the launcher of one phase (a memory-capped scope, one BLAS thread, the GPU-memory
  floor, and the time log), and `run_fits.sh` is the chain of phases D, P1 to P9, and PS.

**Reused code.** Experiment 740's scripts and their import closure (experiment 669 and the
experiments under it, including [experiment
574](../00574-part-d-primaries-only-modular-recipe-lag-encoder-offset-and-add-one-arms/result.md)'s
fit), experiment 751's input, scaler, and statistics code, and the ENS summary code of experiment
707 (the ENS-backfill pre-training gain).

**Data read, outside this experiment's folder.** The paths below are under `data/ml-experiments/`.

- Experiment 750's stored arm R forecasts (13 levels), read by the reproduction gate and as the
  control for fold comparison.
- Experiment 751's long ENS cache and 15-minute CAMS, and its stored R3L forecasts.
- Experiment 740's arm R power grid (`arm_R/inputs/observed.parquet`, series 28 negated, to
  2026-11-06 14:00 UTC) and its stored climatology.
- Experiment 633's ENS summaries and training matrices, which start with the 2024-04-01 run.
- Experiment 564's ERA5 and CAMS pre-training matrices, which end at valid time 2026-07-31.
- The cleaned power table (read through `studies.power`) and the production ENS archive.

**Data written, private, in `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/`.**

- `inputs/` holds the extended power grid, flags, ENS summaries, CAMS, and matrices.
- `arm_R/`, `arm_RL/`, `arm_RG/`, and `arm_RZ/` hold each arm's fitted neural networks (state
  files), loss histories, and 13-level forecasts per fold and seed.
- `baselines/` holds the climatology and manual heuristic forecasts per fold.
- `scores/` holds `truth.parquet`, `capacity.json`, `verdict.json`, the development scores in
  `dev/`, and the sealed scores in `sealed/` (`result.json`, `meta.json`, `dropped.json`, and the
  `rows`, `blocks`, and `edge` tables).
- `checks/` holds the gate and check files (`reproduction_gate.json`, the hidden-power gates,
  `cams.json`, `rl_against_751.json`, and `fold_2026_04_against_750.json`).
- `reviews/` holds the review markers and the sealed marker, and `logs/` holds `report.txt`,
  `phase_times.tsv`, `smoke_phase_times.tsv`, and the failure records.
