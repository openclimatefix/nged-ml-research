---
id: "00799"
slug: national-demand-gb-part-2-k1-network
title: >-
  Does the K1 demand neural network, trained on Great Britain and its 14 grid supply point groups,
  forecast the next day's national demand better than a published additive model with a Kalman
  filter?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned # stays planned while stages D1 and D2 have not run
date: 2026-12-13
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: about 564 training chains of a neural network
  (41 monthly folds at 3 seeds for each of 4 full-window arms, a screen of 4 months for 6 further
  arms, and 12 earlier folds), each of 2 or 3 steps, their forecasts for Great Britain and its 14
  grid supply point (GSP) groups, the pre-training tables, and the scores, all private. (2) More
  than one defensible design: yes (the origins, the weather columns, the pre-training start, the
  level-following rule), so each choice is fixed in the series plan and below. (3) Spans code whose
  callers cannot be named without searching: yes; the code adapts experiment 779's chain, world
  builder, and scorer, which import the network classes of experiments 559, 560, 574, 591, 677, and
  702. New fit code, so the full review tier.
hypothesis: >-
  The K1 architecture of experiment 702's global arm, trained from scratch with experiment 710's
  two-step recipe on ECMWF ENS forecasts, on Great Britain and its 14 GSP groups with
  population-weighted ENS weather, a British calendar, NESO's embedded-capacity columns, and demand
  lags, forecasts the next British calendar day's hourly national demand, issued at 09:00 UTC on the
  day before, with a lower mean absolute error (MAE) of its median than experiment 793's additive
  model with a Kalman filter (arm `GK`), by at least 2% of `GK`'s MAE, over the 41 development
  months January 2023 to May 2026.
prediction: >-
  Written before any fit. C1 (K1 against 0.98 times `GK`): K1's MAE 0% to 8% below `GK`'s, that is
  800 to 870 MW against `GK`'s 870 MW. C2 (K1 minus NESO's forecast, 09:00 UTC): K1's MAE 23% to
  34% above NESO's 650 MW. C3 (K1 minus the debiased NESO forecast): 22% to 33% above 656 MW. C4
  (`K1-12` minus NESO's 12:00 UTC forecast): 29% to 41% above 619 MW. C5 (`K1-P` minus K1): 0% to
  6% below. C6 (`K1-L` minus K1): 0% to 4% below. C7 (`K1-P01` minus `K1-P`): 0% to 3% below. Each
  control's prediction is in the controls table. All three NESO contrasts rest on one predicted K1
  MAE of 800 to 870 MW, so C2 is 23% to 34% above NESO's 650 MW, C3 is 22% to 33% above 656 MW,
  and C4 is 29% to 41% above NESO's 619 MW at 12:00 UTC (the series plan's 0% to 15% was written
  before experiment 793 measured the GAM's gap). The gap to NESO is the larger risk: experiment
  793 refuted its own gate, with `GK` at 1.34 times NESO's MAE.
decision_rule: >-
  Seven planned contrasts share a 99.29% interval (Bonferroni across 7), from 20,000 resamples of
  whole calendar months of target days and the seeds 0, 1, and 2, through
  `studies.bootstrap.bootstrap_difference_at_level`, with a t-test over the 41 monthly differences
  that must agree in sign at the same level. C1 is the per-row absolute error of K1 minus 0.98
  times that of `GK`. The verdict reads C1 and the plain difference of K1's MAE and `GK`'s:
  supported when C1's upper bound is below zero and the t-test agrees; small gain when C1's interval
  contains zero and the plain difference's upper bound is below zero; refuted when the plain
  difference's lower bound is above zero; inconclusive otherwise. C2 to C7 set no verdict and
  each has a decision below. The 2% threshold is set by the cost of adopting the network, not copied
  from France: K1 needs a GPU to refit each month, three steps per refit, the vintage-aware regional
  tables, and a full review tier for each change, where `GK` needs INDO, ENS, and ERA5 temperature
  and refits on a CPU in minutes. The threshold of C5, C6, and C7 is zero, because each change is
  already a step of the production recipe or costs no pipeline step.
benchmark: >-
  Experiment 793's `GK`, `G`, NESO's National Demand Forecast at each origin, the debiased NESO
  forecast, the same hour of last week, and the climatology by month, half-hour, and kind of day,
  read from its stored scores and forecasts.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the MAPE, the MAE normalised by mean
  demand, the 11-quantile score, and the coverage and pinball loss at the 1%, 5%, 95%, and 99%
  quantiles beside it, sliced as in the series plan.
verdict: small gain
best_arm: >-
  K1 issued at 09:00 UTC: mean absolute error (MAE) 752 MW over 29,925 hours, against 870 MW for
  experiment 793's additive model with a Kalman filter (`GK`) and 650 MW for NESO's day-ahead
  forecast; plain difference to `GK` -117.8 MW, 99.29% interval -194.0 to -15.6 MW; C1 (K1 minus
  0.98 times `GK`) -100.4 MW, 99.29% interval -176.2 to +1.4 MW. Stages A and B only; C5 and C7 are
  pending.
headline: >-
  The K1 neural network, trained on Great Britain and its 14 grid supply point groups, has a lower
  average error than the published additive model with a Kalman filter (MAE 752 MW against 870
  MW, 13.5% lower), but C1's interval touches zero by 1.4 MW, so the verdict is small gain. K1 is
  15.8% worse than NESO's own day-ahead forecast (650 MW; C2 +102.5 MW, interval +15.8 to +213.5
  MW) and 21.5% worse at 12:00 UTC (C4). Subtracting K1's recent error (K1-L) changes the MAE by
  +3.9 MW (interval -55.1 to +69.7 MW). Pre-training (C5, C7) has not run.
lessons: >-
  The paired 99.29% intervals of C1 to C4 are 178 to 203 MW wide (about 12% to 13% of K1's MAE on
  each side), so a 2% gain (about 17 MW) cannot be resolved on 41 months of one national series.
  K1's monthly mean error ranges from -1,247 MW to +764 MW, against -331 to +488 MW for `GK` and
  -308 to +278 MW for NESO, and the 28-day trailing correction of K1-L did not reduce the MAE.
  K1 beats NESO only in spring (721 MW against 737 MW, no interval) and loses most over Christmas
  (2,162 MW against 805 MW) and on days below 0 °C (1,040 MW against 483 MW). On the 4 screen months
  K1 was within 1.1% of NESO, so a 4-month screen understated the gap that 41 months showed. On the
  screen months over 3 seeds, adding NESO's embedded forecasts lowered K1's MAE by 10.3% (95%
  interval of the 3-seed difference -135.6 to -12.9 MW) and removing the temperature-history
  columns raised it by 7.0% (-10.3 to +111.1 MW; the t interval over the 3 seeds, +12.6 to +80.6
  MW, excludes zero). An audit found no data or code fault in either input, and K1's own seed 2
  scores 28.5 MW (4.2%) above its seed 0 on the same months, so the size of both effects is
  unresolved. Fine-tuning left the held-out loss worse than before
  fine-tuning in 76 of 126 K1 chains, because the code keeps the fine-tuned weights.
take_home_message: >-
  A neural network trained on Great Britain's national demand forecasts the next day with an
  average error of 752 MW, which is 13.5% lower than a published statistical model (870 MW) and
  15.8% higher than the system operator's own forecast (650 MW). The gain over the statistical
  model is small and its interval just touches zero, so the verdict is small gain. On 4 months and 3
  seeds, giving the network the system operator's forecasts of embedded solar and wind generation
  lowered its error by 10.3%. The network's
  level drifts by up to 1,247 MW in a month and it does worst over Christmas and on days below
  freezing, so the next steps are a level correction that copes with those days and the
  pre-training experiments that have not run yet.
advice:
  - >-
    Expect paired 99.29% intervals of about +/-90 to +/-100 MW (12% to 13% of K1's MAE) for K1
    against
    the additive model or NESO over 41 monthly folds of GB national demand, and set no threshold
    finer than that (C1 to C4).
  - >-
    Do not judge K1 against NESO from a 4-month screen: K1 scored 683 MW against NESO's 676 MW on
    the screen months and 752 MW against 650 MW over 41 months (screen and C2).
  - >-
    Replace K1-L's trailing 28-day bias subtraction with a Kalman filter on K1's output or a
    recent-error input, and test it on Christmas and on days below 0 C: K1-L changed the MAE by
    +3.9 MW (-55.1 to +69.7 MW) and K1's monthly mean error ranges from -1,247 MW to +764 MW (C6,
    monthly table).
  - >-
    Run a control on 3 seeds before reading it: K1's seed 2 scored 28.5 MW (4.2%) above its seed 0
    on the same 4 screen months, about 60% of the seed-0 moves of the two largest controls (+44.3
    and -47.0 MW), and the 3-seed means were +48.4 MW (+7.0%) and -70.2 MW (-10.3%) (Controls).
  - >-
    Keep the step-1 weights when fine-tuning does not lower the held-out loss: in 76 of 126 K1
    chains the fine-tuned weights scored worse on the held-out weeks than the weights before
    fine-tuning (Checks).
  - >-
    Build the bank-holiday flag with experiment 793's rule-based function, and test that the flag is
    1 on a known bank holiday before 2021: the GOV.UK file starts in 2021, so the flag was 0 on
    every earlier bank holiday in the training rows (data bugs).
  - >-
    Score Christmas and days below 0 C beside the all-hours MAE for any K1 forecast of GB demand:
    K1 scores 2,162 MW against 805 MW for NESO from 24 December to 1 January, and 1,040 MW against
    483 MW below 0 C (slice table).
  - >-
    Raise the cap of 100 epochs of the first training step or show that it does not bind: 35 of 126
    K1 chains ran all 100 epochs and 11 kept the last (Checks).
---
**We asked whether a neural network can forecast the next day's electricity demand for the whole of
Great Britain more accurately than a published statistical model, and how close it comes to the
forecast that the system operator publishes.** A neural network is a computer program that learns
patterns from past data. Ours is called K1. K1 reads weather forecasts, the calendar, and recent
demand, and forecasts 11 quantiles of the demand in each hour. K1 is also the recipe that we use to
forecast demand at the substations of NGED (National Grid Electricity Distribution), kept as that
recipe by [experiment 702 (per-substation versus global training of the demand
network)](../00702-per-substation-versus-global-training-of-the-modular-demand-network/result.md).
The statistical model, called `GK`, is the generalised additive model (GAM) of [Obst, de Vilmarest,
and Goude (2020)](https://arxiv.org/abs/2009.06527), which [experiment 793 (GB part 1: data,
benchmarks, GAM)](https://github.com/openclimatefix/nged-ml-research/tree/national-demand-gb-part-1)
fitted with a Kalman filter. A GAM adds up smooth curves of temperature, time of year, and past
demand, and the Kalman filter then adjusts the weight of each curve every day to match the latest
demand. We did not invent either method.

**We trained K1 on the demand of Great Britain and of its 14 grid supply point (GSP) groups, and
scored it on every hour from 1 January 2023 to 31 May 2026.** A GSP group is one of the 14 regions
into which Elexon splits the country. Elexon runs the settlement of electricity in Great Britain:
after each day, Elexon works out from meter readings how much electricity each GSP group took, and
publishes the result in a series of runs, the first 4 to 9 days after the day. K1 and `GK` each
forecast the 24 hours of the next British calendar day at 09:00 UTC (Coordinated Universal Time) on
the day before, using only the weather forecast and the demand records that exist by then. We scored
each forecast against the initial national demand outturn (INDO) that Elexon publishes. INDO
excludes station load, pumping, and interconnector exports, and the output of solar and wind farms
connected to the lower-voltage distribution networks, which NESO calls embedded generation, lowers
INDO rather than appearing in it. We also set both forecasts beside the day-ahead forecast of NESO
(the National Energy System Operator), which operates the electricity system of Great Britain. We
thank NESO and Elexon for publishing the demand, forecast, and settlement data that this experiment
reads.

**K1's average error was 752 MW against 870 MW for `GK` and 650 MW for NESO, so K1 is better than
the statistical model by a margin that the interval only just fails to settle, and it is worse than
NESO's own forecast.** The average error is the mean absolute error (MAE), the mean of the absolute
difference between the forecast and the measured demand, in megawatts (MW). K1's 752 MW is about
2.9% of the mean demand of Great Britain. The planned test of K1 against `GK` returns the verdict
"small gain", defined below. The difference to NESO's forecast is +103 MW (K1 worse), with an
interval that excludes zero.

**This page reports stages A and B of the experiment: stage A, the screen of the 4 screen months (48
chains), and stage B, the other 37 months and December 2022 (225 chains). The stages that pre-train
K1 on past weather (stages D1 and D2) have not run, because they wait for the Great Britain tables
of past weather from ERA5 (the reanalysis of the European Centre for Medium-Range Weather Forecasts,
ECMWF) and CAMS (the Copernicus Atmosphere Monitoring Service).** Two of the seven planned
contrasts, C5 and C7, are therefore pending, and so are the arms `K1-P` (K1 pre-trained on past
weather from 2015) and `K1-P01` (pre-trained from 2001). The controls are interim. A fresh reviewer
agent, a separate language-model session that had not worked on the experiment, audited the two
controls that moved the MAE by more than 5% and found no data or code fault behind either. The
Controls section gives the audit's result and a rerun of both controls with three seeds.

## Take-home message

**A neural network trained on Great Britain's national demand forecasts the next day with an average
error of 752 MW, which is 13.5% lower than a published statistical model (870 MW) and 15.8% higher
than the system operator's own forecast (650 MW).** The gain over the statistical model is small
and its interval just touches zero, so the verdict is "small gain" and not "supported". The neural
network loses to the system operator on all but one season, and loses most on days below freezing
and over Christmas. The neural network's monthly level drifts by up to 1,247 MW, and subtracting its
recent error did not fix the drift. The next steps are a level correction that copes with holidays
and cold days, and the pre-training that stages D1 and D2 will test. In the interim controls on 4
months and 3 seeds, adding NESO's forecasts of embedded solar and wind generation lowered the error
of K1 by 10.3%.

## Arms and terms

- **K1:** the demand neural network, trained from scratch on ensemble weather forecasts, a British
  calendar, NESO's embedded-capacity columns, and past demand, in two training steps. K1 is issued
  at 09:00 UTC unless stated.
- **K1-12:** the same network issued at 12:00 UTC on the day before, reading demand to 11:00 UTC
  and NESO's later issue (11:47 local time).
- **K1-L:** K1's stored forecasts with K1's own recent error removed; no network is fitted. For each
  target hour, the arm subtracts K1's mean error (forecast minus actual) at the same local hour over
  the 28 days that end 2 days before the target day.
- **`GK` and `G`:** `GK` is the GAM with the Kalman filter, and `G` is the same GAM without the
  filter. Both come from experiment 793 (GB part 1).
- **NESO and NESO debiased:** NESO's published National Demand Forecast, and the same forecast with
  its mean error at each local hour over the previous 28 days removed.
- **Same hour last week and climatology:** the demand at the same hour 7 days before, and the mean
  demand of the same month, half-hour, and kind of day in the training rows. The climatology's mean
  error
  of -2,592 MW is not a bug: its training rows reach back to years in which national demand was
  higher.
- **Control:** a copy of K1 with one input removed or added, run to test whether the input matters.
  The six controls are the no day-of-year control, the no 925 hPa control (hPa is hectopascal, a
  pressure level of the air), the no temperature-history control, the no embedded-capacity control,
  the control with NESO's embedded forecasts added, and the live GSP lags control, which reads each
  GSP group's recent demand as if Elexon published it without delay, a forecast that could not be
  issued in practice.
- **Fold, test month, and chain:** a fold is one refit of the neural network on all the data before
  a test month, made on the first day of that month, so 41 folds cover January 2023 to May 2026. A
  chain is one complete training run of one arm for one test month and one seed, and ends with a
  forecast of the test month.
- **Seed:** the random starting point of a training run. K1 runs with seeds 0, 1, and 2.
- **Screen months:** 2025-01, 2025-04, 2025-07, and 2025-10, one per season, which stage A scored
  first and labels interim.
- **Sealed block:** the hours from 1 June 2026, which no experiment here scores, so that a finalist
  can be tested on them once.
- **Mean error:** actual demand minus forecast, in MW, so a positive mean error means the forecast
  was too low. The level-following arm K1-L uses the opposite sign inside its own correction
  (forecast minus actual). Every mean error on this page is actual minus forecast.

## Verdict

### Verdict and the pre-registered contrast

**Small gain: the interval of C1 contains zero by 1.4 MW, and the interval of the plain difference
lies wholly below zero.** C1 is the per-row absolute error of K1 minus 0.98 times the per-row
absolute error of `GK`, so a negative number means K1 beat `GK` by more than 2% of `GK`'s error. C1
is -100.4 MW, with a 99.29% interval (a Bonferroni correction across the 7 planned contrasts) from
resampling whole calendar months of -176.2 to +1.4 MW, and a t interval over the 41 monthly
differences of -186.3 to -15.0 MW. The plain difference (K1 minus `GK`, without the 2%) is -117.8
MW, with a bootstrap interval of -194.0 to -15.6 MW and a t interval of -204.0 to -32.0 MW. The
verdict rule gives "supported" only when the bootstrap and the t upper bounds of C1 are both below
zero. The bootstrap upper bound is 1.4 MW too high, so the rule gives "small gain".

| Forecast, issued at 09:00 UTC unless stated | MAE (MW) | Mean absolute percentage error | Mean error, actual minus forecast (MW) |
|---|---|---|---|
| K1, mean of 3 seeds | 752 | 2.92% | -24 |
| K1-L, K1 minus its recent error | 756 | 2.93% | -3 |
| `GK`, GAM with Kalman filter | 870 | 3.43% | +36 |
| `G`, GAM without the filter | 910 | 3.57% | +35 |
| NESO's day-ahead forecast | 650 | 2.54% | -2 |
| NESO debiased (mean error of the last 28 days at each hour removed) | 656 | 2.56% | +3 |
| Same hour last week | 2,103 | 8.10% | -21 |
| Climatology (month, half-hour, and kind of day) | 2,934 | 12.00% | -2,592 |
| K1-12, issued at 12:00 UTC | 752 | 2.92% | -32 |
| `GK`, issued at 12:00 UTC | 883 | 3.48% | +38 |
| NESO's forecast, issued at 12:00 UTC | 619 | 2.41% | -15 |

Every row at one origin is scored on the same 29,925 hours. K1's three seeds score 740, 765, and
752 MW, and the MAE of K1's seed-averaged median is 733 MW. Later experiments must say which of the
two figures they compare with. K1's quantile score over 11 quantiles (the continuous ranked
probability score, CRPS, approximated from the 11 quantiles) is 214 MW. K1's coverage at the 1%, 5%,
95%, and 99% quantiles is 2.8%, 7.3%, 94.5%, and 98.7%, so the tails are slightly too narrow. Only
K1 and its variants give quantiles.

### The other planned contrasts

**K1 is worse than NESO's forecast at both origins, and the level-following arm K1-L does not
help.** Each contrast is read through a 99.29% interval (Bonferroni across the 7 contrasts) from
20,000 resamples of whole calendar months, with a t interval over the 41 monthly differences. Only
C1 sets the verdict.

| Contrast | Difference (MW) | Share of the reference MAE | 99.29% interval (MW) | t interval (MW) | Reading |
|---|---|---|---|---|---|
| C1: K1 minus 0.98 times `GK` | -100.4 | -11.8% | -176.2 to +1.4 | -186.3 to -15.0 | Small gain (verdict) |
| C2: K1 minus NESO | +102.5 | +15.8% | +15.8 to +213.5 | +2.5 to +201.1 | K1 worse |
| C3: K1 minus NESO debiased | +96.1 | +14.6% | +9.8 to +207.0 | -3.3 to +194.0 | Inconclusive (the t interval includes zero) |
| C4: K1-12 minus NESO, 12:00 UTC | +133.0 | +21.5% | +49.2 to +252.4 | +33.0 to +231.7 | K1-12 worse |
| C5: `K1-P` minus K1 | pending | | | | Stage D1 not run |
| C6: K1-L minus K1 | +3.9 | +0.5% | -55.1 to +69.7 | -56.7 to +64.0 | Inconclusive |
| C7: `K1-P01` minus `K1-P` | pending | | | | Stages D1 and D2 not run |

The bootstrap intervals of C1 to C4 are 178 to 203 MW wide, so a paired contrast on 41 months
resolves a difference of about 90 to 100 MW. The bootstrap interval of C6 is 125 MW wide. The
sensitivity resamplings (months within season, and moving blocks of 3 months) give the same signs
for C2, C4, and the plain difference. For C1, the 3-month blocks give -187.8 to +12.5 MW. At NESO's
09:30 UTC row the C2 estimate is +106.0 MW (+19.5 to +216.5 MW). K1 beat `GK` in 35 of the 41
months, NESO in 13, NESO debiased in 14, and K1-L beat K1 in 22.

### Pre-registered predictions

**None of the predictions of C1 to C4 and C6 held: K1 beat the best case of its prediction against
`GK`, lost by less than predicted against NESO, and K1-L was slightly worse than K1.** The
control rows are interim figures from 4 months and 1 seed.

| Prediction | Range | Result | Held |
|---|---|---|---|
| C1: K1's MAE below `GK`'s | 0% to 8% | 13.5% | No (K1 better than predicted) |
| C2: K1's MAE above NESO's | 23% to 34% | 15.8% | No (gap smaller than predicted) |
| C3: K1's MAE above NESO debiased | 22% to 33% | 14.6% | No (gap smaller) |
| C4: K1-12's MAE above NESO at 12:00 UTC | 29% to 41% | 21.5% | No (gap smaller) |
| C5: `K1-P` below K1 | 0% to 6% | pending | Stage D1 |
| C6: K1-L below K1 | 0% to 4% | 0.5% above | No (wrong sign) |
| C7: `K1-P01` below `K1-P` | 0% to 3% | pending | Stages D1 and D2 |
| No day-of-year columns: MAE rises | 0% to 2% | +1.6% | Yes |
| No 925 hPa columns: MAE rises | 0% to 2% | -2.9% | No (MAE fell) |
| No temperature-history columns: MAE rises | 1% to 4% | +6.6% | No (rise larger) |
| No embedded-capacity columns: MAE rises | 0% to 3% | +3.04% | No (just above the range) |
| NESO's embedded forecasts added: MAE falls | 0% to 2% | -7.0% | No (fall larger) |
| Live GSP lags: national MAE falls | 0% to 2% | -0.5% | Yes |
| Live GSP lags: regional MAE falls | 3% to 15% | -5.6% | Yes |

We have not tested an explanation of why K1 did better against `GK` than predicted. The prediction
of the gap to NESO rested on one assumed K1 MAE of 800 to 870 MW, and K1's 752 MW lies below it.

### Where K1 wins and loses (exploratory)

**K1 beats `GK` in every season and loses to it on the coldest days, on days below freezing, and
over Christmas, and K1 beats NESO only in spring.** These slice comparisons are exploratory: they
carry no intervals and were not planned contrasts. The table gives the MAE in MW at 09:00 UTC on the
slices that the series plan defined. "Coldest tenth of days" is the tenth of target days with the
lowest national temperature, and Christmas is 24 December to 1 January.

| Slice | Hours | K1 | `GK` | NESO | NESO debiased |
|---|---|---|---|---|---|
| All hours | 29,925 | 752 | 870 | 650 | 656 |
| Winter | 7,919 | 881 | 930 | 667 | 677 |
| Spring | 8,828 | 721 | 891 | 737 | 742 |
| Summer | 6,623 | 611 | 764 | 555 | 560 |
| Autumn | 6,555 | 782 | 877 | 606 | 612 |
| Coldest tenth of days | 3,024 | 872 | 855 | 703 | 702 |
| Days below 0 °C | 264 | 1,040 | 829 | 483 | 477 |
| Winter weekdays | 5,447 | 871 | 903 | 671 | 681 |
| Bank holidays | 720 | 1,215 | 1,251 | 805 | 844 |
| Christmas | 671 | 2,162 | 1,670 | 805 | 835 |
| Evening peak (17:00 local) | 1,247 | 921 | 970 | 741 | 759 |
| Sunniest tenth of summer middays | 84 | 792 | 804 | 745 | 646 |

The slice table of the Triad avoidance days and the Demand Flexibility Service days is missing,
because experiment 793 stores no list of those days. Triad avoidance days are the days on which
large users cut demand to avoid transmission charges, which are set by the three half-hours of
highest winter demand; on Demand Flexibility Service days, NESO paid consumers to reduce or shift
demand.

**K1's error by hour is lowest at night (486 MW at 02:00) and highest from 12:00 to 14:00 (about
1,100 MW), and K1 is below `GK` at every hour and above NESO at every hour.** K1's gap to NESO is
widest from 17:00 to 19:00 local time (180, 157, and 154 MW) and narrowest at 06:00 (47 MW), so K1
trails NESO most through the evening peak.

**K1's level drifts from month to month, and K1-L does not remove the drift.** K1's mean error in a
test month ranges from -1,247 MW (October 2023, when the MAE was 1,420 MW) to +764 MW (February
2024), against -331 to +488 MW for `GK` and -308 to +278 MW for NESO. K1-L's monthly mean error
ranges from -865 to +1,157 MW, so its trailing 28-day correction overshoots after a change of
level. K1's worst months by MAE are October 2023 (1,420 MW), December 2023 (1,189 MW), December
2024 (1,171 MW), February 2024 (1,147 MW), and December 2025 (1,088 MW).

**By decile of the day's national temperature, K1 under-forecasts the coldest tenth of days by 272
MW and over-forecasts the fourth decile by 220 MW.** The mean error of NESO stays within ±95 MW in
every decile, and the mean error of `GK` reaches +254 MW in the sixth decile.

### The 14 GSP groups

**K1 forecasts each GSP group with an MAE of 57 MW (London) to 127 MW (Eastern England).** A GSP
group is one of the 14 regions into which Elexon splits Great Britain for settlement, each served by
one distribution network operator's grid supply points. The regional forecasts are scored against
Elexon's final settlement run (SF) over 29,925 hours per group. Neither `GK` nor NESO forecasts the
GSP groups, and experiment 793 stores no regional benchmark, so the table has no reference system.
K1's mean error per group lies between -16 and +8 MW. North Scotland has a net demand that can be
negative, so its percentage error (70% of mean demand) is not meaningful, and the groups' MAE in MW
is the figure to read. K1-12, the same network issued at 12:00 UTC, has an MAE within 1 MW of K1's
in every group.

| GSP group | K1 MAE (MW) | K1 mean error (MW) | K1-12 MAE (MW) | K1-12 mean error (MW) |
|---|---|---|---|---|
| Eastern England | 127 | -1 | 127 | -2 |
| East Midlands | 115 | -16 | 115 | -16 |
| London | 57 | +1 | 58 | 0 |
| Merseyside and North Wales | 67 | -1 | 67 | -1 |
| West Midlands | 72 | -8 | 72 | -9 |
| North East England | 63 | 0 | 63 | 0 |
| North West England | 84 | -7 | 84 | -7 |
| Southern England | 117 | +8 | 116 | +8 |
| South East England | 67 | -4 | 67 | -4 |
| South Wales | 63 | -3 | 63 | -3 |
| South West England | 68 | -2 | 68 | -2 |
| Yorkshire | 87 | -9 | 86 | -9 |
| South and Central Scotland | 95 | -7 | 95 | -8 |
| North Scotland | 92 | +5 | 92 | +4 |

**The scores in the table and in the GSP-group figure are statistics that this experiment computed
from Elexon's settlement data, and the page names Elexon as their source.** Contains BMRS data ©
Elexon Limited copyright and database right 2026, under [Elexon's BMRS data
licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/).
The page shows no half-hourly or hourly series from Elexon. The licence text names the BMRS data on
Elexon's Insights Solution website and the historic BMRS data on its Elexon Portal website, and it
does not name the aggregated GSP group take that this table is scored against. Elexon's [open
settlement data page](https://elexon.co.uk/data/open-settlement-data) states no licence for that
take. The attribution above follows the BMRS licence's wording as a courtesy and is not a claim that
the licence covers the data.

### Controls (interim)

**The controls are interim, from the 4 screen months, and over 3 seeds NESO's embedded forecasts
lowered the MAE by 10.3% while dropping the temperature-history columns raised it by 7.0%.** K1's
own seed noise on those months (28.5 MW, 4.2%) is smaller than the two seed-0 effects (44.3 MW and
47.0 MW), and the audit and the rerun below say how far each effect can be trusted. Each control is
read through a 95% interval from resampling whole ISO weeks (ISO is the International Organization
for Standardization; Monday to Sunday weeks of the ISO 8601 calendar; 20 weeks), with seed 0 of the
control against seed 0 of K1 (reference MAE 673.3 MW). The audit of experiment 779 (the K1 network
on French national demand) showed that resampling weeks overstates the certainty of a control,
because K1's error in a month is mostly a level held for the whole month. A control is therefore a
lead and not a finding.

| Control | MAE (MW) | Difference from K1 (MW) | Share of K1's MAE | 95% interval (MW) | t interval (MW) | Audit trigger |
|---|---|---|---|---|---|---|
| No day-of-year columns | 683.8 | +10.5 | +1.6% | -19.4 to +42.2 | -26.0 to +51.3 | No |
| No 925 hPa columns | 654.0 | -19.3 | -2.9% | -48.0 to +6.3 | -46.6 to +11.3 | No |
| No temperature-history columns | 717.5 | +44.3 | +6.6% | +5.4 to +83.9 | -4.6 to +85.7 | Yes |
| No embedded-capacity columns | 693.7 | +20.5 | +3.0% | -27.3 to +75.6 | -25.1 to +82.7 | No |
| NESO's embedded forecasts added | 626.2 | -47.0 | -7.0% | -90.2 to -3.5 | -91.5 to -1.2 | Yes |
| Live GSP lags | 670.1 | -3.1 | -0.5% | -42.7 to +35.1 | -38.5 to +39.5 | Flagged (regional) |

**An audit of the two controls that moved the MAE by more than 5% found no data or code fault behind
either, and neither seed-0 move is much larger than the run-to-run noise of one seed.** On the same 4
screen months, K1's seed 2 scores 28.5 MW (4.2%) above K1's seed 0 with identical inputs. The 95%
interval of that seed difference from resampling ISO weeks, -8.0 to +69.0 MW, nearly excludes zero,
so the interval of a one-seed control leaves out most of the uncertainty that matters. Almost all of
the gap is January 2025, where seed 2 is 122 MW worse than seed 0.

**The control that adds NESO's embedded solar and wind forecasts (-47.0 MW, -7.0%) reads no issue
after the origin, and the gain is probably real in direction, with its size unresolved.** In all
49,656 target hours of the embedded table the issue read is at or before 09:00 UTC, with a median of
0.8 hours before the origin. Of the 49,656 hours, 49,176 of the 49,656 hours read the 08:12 issue.
If the column holds London time, reading the issue times as UTC can only make an issue look up to 1
hour later than it was, so the reading cannot hide a look-ahead. The control's gain is larger in
daylight hours in April, July, and October (local 09:00 to 15:59: -100, -82, and -167 MW, against
-39, -28, and -96 MW at other hours). INDO nets off embedded solar generation, and the pattern is
what better information about embedded solar generation would produce, from forecasts issued after
the 00:00 UTC ensemble run. In January 2025 the daylight hours are worse (+96 MW) and the control is
28 MW worse over the month.

**The rise in MAE when the 11 temperature-history columns are dropped (+44.3 MW, +6.6%) is
unexplained.** The audit found the columns finite and complete, with plausible training means and
standard deviations, and no test row imputed. January 2025 carries about two thirds of the change
(+115 MW), and January is also the month where K1's own seeds disagree most. The control also trains
step 1 on 5,055 more rows than K1 in every fold (462,771 against 457,716 for 2025-01): 337 hours of
each of the 15 demand series (Great Britain and its 14 GSP groups) in the first 2 weeks after 15
October 2020, which K1 drops because the temperature history of those hours would need ensemble runs
from before the first ensemble run on file. The change points the same way as the coldest-days slice
and sits within twice the seed noise. The rerun below does not remove the 5,055 rows, because the
row filter needs an edit of a reviewed script.

**Rerun with seeds 1 and 2 (interim): both effects keep their sign in all three seeds, and the
3-seed interval excludes zero for NESO's embedded forecasts but not, for the week bootstrap, for
dropping the temperature history.** The 3-seed means are +48.4 MW (+7.0%) without the
temperature-history columns and -70.2 MW (-10.3%) with NESO's embedded forecasts added. The
week-bootstrap interval of the no temperature-history difference, -10.3 to +111.1 MW, contains zero,
and its t interval over the 3 seeds, +12.6 to +80.6 MW, excludes zero; both intervals of the
embedded difference exclude zero (-135.6 to -12.9 MW, and -98.9 to -29.2 MW). The weeks resample
omits month-level error, so neither interval settles the question. The rerun fitted 16 more chains
(the two controls, seeds 1 and 2, on the 4 screen months; 0.13 hours of chain time on one graphics
processing unit (GPU) process). Each control seed is paired with the K1 seed of the same number, so
seed 1 of a control is compared with seed 1 of K1. The 16 new chains ran under code fingerprint
d996b6ae, and the K1 chains and the seed-0 control chains of the screen months under f83cac64. The
two fingerprints differ only in `e00799_score.py` and its test file, which no chain runs, so the
rerun chains ran code identical to K1's chains.

| Control | Seed 0 (MW) | Seed 1 (MW) | Seed 2 (MW) | Mean of 3 seeds (MW) | 95% interval of the 3-seed difference (MW) |
|---|---|---|---|---|---|
| No temperature-history columns, MAE minus K1's | +44.3 (+6.6%) | +22.9 (+3.4%) | +78.1 (+11.1%) | +48.4 (+7.0%) | -10.3 to +111.1 |
| NESO's embedded forecasts added, MAE minus K1's | -47.0 (-7.0%) | -75.0 (-11.1%) | -88.7 (-12.6%) | -70.2 (-10.3%) | -135.6 to -12.9 |

K1's three seeds score 673.3, 673.6, and 701.8 MW on the 4 screen months. The no temperature-history
control is worse than K1 in every month of every seed except April 2025 seed 1. January 2025 carries
about 70% of its mean change (+115, +75, and +215 MW over the three seeds). The control that adds
NESO's embedded forecasts is better in every month of every seed except January 2025 seed 0 (+28 MW)
and July 2025 seed 1 (+2 MW). The January 2025 change ranges from +28 to -205 MW over the seeds, so
the sign of the January result depends on the seed. The result is interim for three reasons: it
covers 4 months, the interval resamples weeks and so omits month-level error, and the third variant
(no temperature-history without the 5,055 extra rows) was not run, because it needs a row-filter
edit in a reviewed script.

**The live GSP lags control lowers the regional MAE by 5.6%, inside its predicted range of 3% to
15%.** The scorer flags the live GSP lags control only because the move exceeds 5%.

**On the coldest tenth of days, the no temperature-history control is worse than K1.** On those days
(4 ISO weeks, exploratory) the control is +186.2 MW worse than K1 (95% interval +51.2 to +233.5 MW,
t interval -35.7 to +356.5 MW).

**The 4 screen months understated K1's gap to NESO.** K1 averaged over 3 seeds scored 683 MW against
NESO's 676 MW on the 4 screen months, 1.1% above, and scored 15.8% above NESO over all 41 months.

## Figures

![Monthly difference of each planned contrast](contrast_months.svg)

**The figure draws the monthly mean difference of C1, C2, C3, C4, and C6, so each line is the
quantity that the planned contrast averages over 41 months.** C1 (the orange line) is below zero in
33 of the 41 months. The worst months of C1 are October 2023 (+626 MW), February 2024 (+283 MW), and
December 2023 (+261 MW), where K1's level was far from the demand. The lines of C2 (solid), C3
(dashed), and C4 (dotted) are drawn in one blue and move together, because the three NESO forecasts
are close to each other. The three lines lie above zero in 28, 27, and 32 of the 41 months. The
black line is zero, where the two forecasts of a contrast have the same error.

![Mean absolute error of K1, the GAM, and NESO by hour of the day](error_by_hour.svg)

**The figure draws the MAE by local hour of the target day for K1, `GK`, and NESO's forecast.**
K1 is below `GK` at all 24 hours and above NESO at all 24 hours. The comparison by hour is
exploratory and has no intervals.

![A winter week and a summer week of demand and forecasts](forecast_weeks.svg)

**The figure draws INDO, K1's median with its 10% to 90% band, and NESO's forecast for one winter
week and one summer week.** Each week shown is the Monday-to-Sunday week, among the weeks of its
season, whose K1 MAE is nearest to seed 0's average MAE over that season (863 MW against 862 MW for
the winter week from Monday 15 January 2024, and 604 MW against 607 MW for the summer week from
Monday 24 July 2023), so that neither week was picked for looking good. K1 is seed 0, and the lines
join hourly values with no smoothing.

![Training and validation loss of each arm](losses.svg)

**The figure draws the training loss and the validation loss (on the held-out weeks) of each arm,
for the test month 2025-07 and seed 0, with the stored epoch marked by a dot.** The first panel
shows the first step, on ensemble forecasts from epoch 20 on, so that the end of its curves is
readable, and the second panel the fine-tuning step. In the first step the validation loss is still
falling slowly when the step ends in several arms. The Checks section gives the count of chains that
reached the cap of 100 epochs. In the fine-tuning panel the validation loss is flat or rises, which
is why fine-tuning left the validation loss worse than before in 76 of the 126 K1 chains.

![Mean error by decile of national temperature](error_by_temperature.svg)

**The figure draws the mean error by decile of the day's national temperature for K1, `GK`, and
NESO.** Each decile holds about 125 days. K1's error is positive on the coldest days and negative
in the fourth decile, which is the monthly level drift described under Where K1 wins and loses, in
another form. The black line is zero, meaning no bias.

![Mean absolute error on each slice](mae_by_slice.svg)

**The figure draws the MAE of K1, `GK`, and NESO on the 12 slices of the table above.** K1 is the
best of the three only in spring, and its error at Christmas is 2,162 MW against 805 MW for NESO.

![Mean absolute error of K1 on each GSP group](mae_by_gsp_group.svg)

**The figure draws the MAE of K1 and K1-12 on each of the 14 GSP groups, sorted from Eastern
England (127 MW) to London (57 MW).** The two systems' dots lie within 1 MW of each other in every
group. Contains BMRS data © Elexon Limited copyright and database right 2026.

## Checks

- **Median forecast minus mean forecast:** not stored. K1's output is a mixture of three Gaussian
  components read as 11 quantiles, and the chains kept the quantiles and not the mixture's mean.
  The mean error of the median forecast against INDO (actual minus median) is -24.4 MW over all
  hours.
- **Error of the point forecast beside every quantile-score contrast:** every planned contrast is
  on the absolute error of the median forecast. The only quantile scores are K1's 214.1 MW, K1-L's
  214.3 MW, and K1-12's 213.9 MW, and K1-L is worse than K1 on both the MAE (756.1 against 752.2
  MW) and the quantile score, so no pair of contrasts points in different directions.
  The benchmarks are point forecasts, so no quantile-score contrast with them exists.
- **Audit triggers:** the `ml-experiment` skill lists 7 triggers, and any one of them calls for an
  audit before the experiment merges. Trigger 1 is a failed control. Trigger 2 is a result that
  contradicts its own prediction, with no tested explanation. Trigger 3 is a quantile-score contrast
  and the same contrast on the error of the median forecast pointing in different directions.
  Trigger 4 is a planned contrast whose sign or verdict flips when one site is left out. Trigger 5
  is a nested arm that beats the arm containing it, or a control that should change nothing moving
  the score by more than its own paired interval's half-width. Trigger 6 is a headline interval more
  than twice or less than half as wide as the same contrast's interval in a sister experiment on the
  same rows. Trigger 7 is a later experiment whose design depends on this result's headline number
  or sign, with the result not yet replicated.
- **Audit triggers that fired:** trigger 1 (the controls without temperature history and with NESO's
  embedded forecasts moved the MAE by 6.6% and 7.0%, and each contradicts its prediction); trigger
  2 (C1, C2, C3, C4, and C6 fell outside their predicted ranges, and no explanation has been
  tested); trigger 5 (the no 925 hPa control, which has fewer inputs than K1, scored 19.3 MW or 2.9%
  below K1, although its interval of -48.0 to +6.3 MW contains zero and is wider than the move; the
  audit did not examine this control, and its move is smaller than the 28.5 MW gap between K1's
  seeds); and trigger 7 (the designs of GB parts 3 and 4 depend on K1's headline number, and the
  result has not been replicated). **A fresh agent audited the write-up after it was drafted,
  although the pre-registered plan required an audit of the two large controls first.** The audit
  re-checked every number in the main tables against the stored scores and found no mismatch. The
  audit's findings on the two controls are under Controls (interim). The audit's fixes are applied
  on this page. The other triggers did not fire: trigger 3 could not fire, because no quantile-score
  contrast exists with a benchmark; trigger 4 does not apply to one national series; and trigger 6
  has no sister experiment at the same level (C6's half-width of about 62 MW is wider than
  experiment 793's half-width of about 15 MW for a pair of GAMs, because K1's monthly errors are
  larger).
- **Look-ahead test:** all 739,440 rows of each origin passed all 26 rules before any chain started,
  and the training-target check passed for 4 months (the first two folds, January and February 2023,
  and the last two, April and May 2026), not for every fold.
- **Training length:** in the first step, 35 of the 126 K1 chains ran all 100 epochs and 11 kept
  the 100th epoch (epoch 99, counting from 0), with a median kept epoch of 79. For K1-12, 33 of the
  123 chains ran all 100 epochs and 11 kept the 100th epoch, with a median kept epoch of 77. The
  fine-tuning step never reached its cap of 40 epochs (at most 17 epochs ran), and the median kept
  epoch is 1 for K1 and 0 for K1-12. The cap of 100 epochs bound for about a quarter of the chains,
  so more epochs might help. Fine-tuning left the held-out loss worse than its value before
  fine-tuning in 76 of the 126 K1 chains and in 72 of the 123 K1-12 chains, because
  `e00799_train.py` keeps the fine-tuned weights even when the held-out loss rose: the step-1
  weights are never a candidate. The loss figure's fine-tuning panel shows flat or rising held-out
  curves.
- **Failures:** 273 chains ran in stages A and B (48 in stage A, 225 in stage B) and none failed, and
  the time log holds 0 non-zero exit codes. The 16 chains of the controls rerun, which have no time
  log entries, also finished, with no failure file, so 289 chains are finished on disk.
- **GPU time:** the 273 chains of stages A and B ran for 2.57 GPU-process-hours (stage A 0.59, stage
  B 1.98) against the part's stop line of 42, and each chain took 0.0094 GPU-process-hours against
  the plan's 0.03. Stage B's record in `stage_B.json` says 2.57 because the figure sums the whole
  time log, which already holds stage A. The 16 chains of the rerun took 0.13 hours more. The peak
  memory of the scorer was not measured.
- **Reviews:** an Opus code review of the first version returned FAIL with four blocking findings
  (B1 to B4) and further findings labelled S1 to S7 and N1 to N7. The code review of the fixed code
  and the review of the smoke test returned PASS, and the managing agent wrote the three review
  markers (files that record the hash of every script and that the gate checks before a stage runs)
  from the verdicts. The markers now on disk were recorded at 16:16 UTC on 13 December for the final
  scripts, so the markers do not prove which script hashes were in place at the start of each stage.
  Each chain's `done.json` records the fingerprint of the code that ran it. The list of findings is
  in the next section.

### Data bugs found and corrected

- **B1, crash of the embedded-forecast reader:** the code passed the dates of a window as strings
  to `is_between`, which Polars read as column names. The Opus review found it by running the build
  on the real archive, and the fix wraps each string in a literal, with a test on a synthetic
  archive.
- **B2, crash on the ensemble tables:** experiment 793's 2,249 run files have three different
  schemas (before 2024-04-01, from 2024-04-01, and from 2024-09-05), so one scan of them raised. The
  review found it on the real files, and the code now scans with a union schema.
- **B3, total cloud cover is NaN (not a number) in 646,920 of 2,428,920 hourly rows:** the 599 runs
  from 1 April 2024 to 20 November 2025 have no total cloud cover, and the NaN made every lag index
  -1 in 11,160 of 11,160 test rows of fold 2025-01. The review found it by replaying the chain's
  data path on real rows. The fix drops the column from every arm, turns NaN into null, and makes
  the standardiser and the expected-input table raise on non-finite values.
- **B4, a resumed chain from older code was reused silently:** the launcher skipped any finished
  chain. Chains now record the code fingerprint, the launcher reruns a chain with another
  fingerprint, and the scorer refuses a chain with another fingerprint unless given
  `--accept-fingerprint`.
- **S1, the lag-weather rule passed on a null:** the build left the weather run of a lag null in
  the first days of each year. The review found 4,784 day-lag rows with a null weather run on one
  build. The fix builds the column once over all years and adds a rule against null; the 2,727
  remaining nulls are lags that fall before the first ensemble hour.
- **S3, K1-L would lose January 2023's window silently:** a missing December 2022 chain left the
  window empty. The scorer now raises unless every seed's December 2022 chain has finished.
- **The all-hours slice mask raised a shape error in the first real final scoring:** the mask was a
  constant. The fix replaces it with a per-row mask and stores the contrasts before the slice
  table, and a test fails on the old mask.
- **The controls scorer needed benchmark rows that the controls do not have:** the first run of the
  controls failed, and the scorer now skips benchmarks when it has none.
- **The validation scorer joined held-out weeks that could be empty:** an empty join would have
  passed. The validation scorer now raises on an empty join and scores the held-out weeks of the
  development months.
- **The first-chain cost check used 0.046 GPU-process-hours per chain, not the plan's 0.03 (S4):**
  the estimate included arms that this code does not run. The fix adds a per-chain estimate.
- **The bank-holiday flag is 0 on every bank holiday before 2021 in the training rows:**
  `e00799_world.bank_holiday_sets` reads only GOV.UK's `bank_holidays.json`, which starts on 1
  January 2021 for all three nations, so `public_holiday_flag` is 0 (not null) on earlier bank
  holidays. The second Opus review of the stage D1 plan found it. K1's training rows for step 1, on
  the ECMWF ensemble forecasts (ENS), and for fine-tuning, carry the wrong flag from the first ENS
  day (15 October 2020) to 31 December 2020, for example on 25 and 28 December 2020. None of the 41
  scored folds (January 2023 onwards) has a wrong flag in its test rows. The training rows with a
  wrong flag are 2 days (25 and 28 December 2020, the only bank holidays from 15 October to 31
  December 2020) among about 805 days of ENS training rows at the first fold. The bug is not
  corrected for the verdict, and its effect on C1 to C6 is probably small and untested. Experiment
  793's additive model is unaffected, because its calendar comes from
  `e00793_sources.bank_holidays`, which builds the England and Wales holidays by rule for 2001 to
  2030 and checks them against the file where the file exists (`calendar_daily.parquet` holds 7 to 8
  holidays in every year from 2016). The fix is to build the flag with that function and to test
  that the flag is 1 on a known bank holiday before 2021.
- **The code reviews and the audit found no other input bug.** The remaining findings (S2, S5, S6,
  S7, and N1 to N7) concern the order of work, missing tests, the gate, and thread pinning, and the
  code review's fixes cover them.

### Departures from the plan

- **Two hours are missing from the scored rows.** The 29,925 scored hours are 29,927 hours of the
  British calendar days less 2: 2023-07-17 and 2023-12-29 each have 23 hours besides the
  clock-change
  days. The gaps come from the row set of experiment 793, which this experiment reuses.
- **Total cloud cover is left out of every arm.** Every arm reads 9 ensemble variables and the 925
  hPa temperature, not 10 variables (B3 above).
- **NESO's embedded issue times are read as UTC.** The plan said to convert them from London time.
  The archive's text carries a literal `Z`, and the lineage note of experiment 793's download says
  the column is London local time. The reading makes an issue look at most 1 hour later than it was,
  so no origin reads an issue early, and the inputs are at most 1 hour staler than the plan
  intended.
- **About 42% of rows have a day lag more than 7 days before the target hour, and 44% have a week
  lag more than 7 days before it, almost always the 14-day fallback.** The national series' lags are
  1 to 2 days old. A GSP group's first settlement run is published 4 to 9 days after the settlement
  day, so a GSP group's lags are 6 to 10 days old. The live GSP lags control tests how much the age
  of the lags raises the error.
- **Held-out weeks before January 2023 are not scored.** No row before 1 January 2023 is scored,
  including the held-out weeks that stop training early; the December 2022 fold feeds K1-L only.
- **The Triad and Demand Flexibility Service slices are not scored,** because experiment 793 stores
  no day lists.
- **The audit of the two large controls ran after this write-up was drafted,** although the plan
  required it before. The audit's result is under Controls (interim).
- **The stage A chains were scored with `--accept-fingerprint`.** Stage A's chains record the code
  fingerprint f83cac64. After stage A started, four commits (the last is 66ce4d657) changed only the
  scorer and the test file, which no chain runs, so the scorer accepted that fingerprint. Stage B's
  chains record fingerprint 75d52885.
- **The launcher tolerates up to two other GPU processes,** so that the chains could run while
  other experiments used the GPU.
- **K1-S did not run:** the MIDAS Open (Met Office Integrated Data Archive System) station download
  is not validated.

### What this experiment did not test

**The experiment did not test pre-training on past weather, and it tested no change to K1's
structure.** The arms `K1-P` (pre-training from 2015) and `K1-P01` (from 2001), and so the
contrasts C5 and C7, wait for stages D1 and D2, which wait for the Great Britain ERA5 and CAMS
tables. The station pre-training arm `K1-S` did not run. The 2022 folds for GB part 4 (stage E)
did not run, except December 2022, because stage E runs only if the maintainer revisits GB part 4.
The experiment did not run a leave-one-out check, because K1 forecasts one national series, and the
experiment has no benchmark for the 14 GSP groups.

## What the next experiment should answer

**The next experiment should test whether a level correction that handles holidays and cold days
closes K1's gap to NESO, and stages D1 and D2 should test whether pre-training helps.** K1's
monthly mean error swings between -1,247 MW and +764 MW, K1-L's trailing correction did not reduce
the MAE (C6 is +3.9 MW), and K1 is far behind NESO over Christmas (2,162 MW against 805 MW) and on
days below 0 °C (1,040 MW against 483 MW). A Kalman filter on K1's output, K1's recent errors as an
input, or a Christmas-aware calendar are leads to test.

**Three leads in K1's code are untested.** First, K1's monthly level drift may come from the newest
monthly offset knot (a learned offset, added to the mean of each of the three mixture components,
for one series and one month). Each test month reads the newest knot of a row of monthly offset
knots per series (the last knot sits on the fold's first day, and positions are clamped). Only the
last weeks before the embargo inform that knot, and fine-tuning trains only that knot. Second, the
code should keep the step-1 weights when fine-tuning does not lower the held-out loss, because
fine-tuning raised the held-out loss in 76 of 126 K1 chains. Third, the bank-holiday flag should be
built with experiment 793's rule-based function (Data bugs found and corrected).

**The two large controls need the remaining variant and a full-window run before the page's
conclusions about them can be firm.** The no temperature-history control without the 5,055 extra
step-1 rows needs a row filter, which is an edit of a reviewed script. Both controls should then
run on all 41 months with three seeds, because 4 months and week resampling leave out most of the
uncertainty.

## Stage D1: longer first-step training of K1

**Letting the first training step of K1 run for up to 200 epochs instead of 100 did not improve the
forecast.** The arm `K1-E200` is K1 with the cap on the first training step raised from 100 to 200
epochs, and nothing else changed. Over the 41 monthly folds at the 09:00 UTC origin, `K1-E200` has a
MAE of 755.08 MW against 752.18 MW for K1. The difference, `K1-E200` minus K1, is +2.9 MW, with a
95% bootstrap interval of -7.0 to +15.2 MW and a t interval of -1.5 to +7.4 MW over the 41 monthly
blocks. The interval contains zero and the point estimate is slightly worse, so no difference is
detectable at this sample size.

**The question was whether the pre-training gains that later arms may show could merely be extra
training.** In the first step, 35 of the 126 K1 chains ran all 100 epochs allowed (Checks), so K1
may have been undertrained, and a pre-trained arm that trains for longer in total would then gain
for that reason alone. `K1-E200` tests that reading directly. None of its 123 first steps (41
months at 3 seeds) stopped at the cap of 200 epochs, so the longer cap never bound. Longer training
therefore did not remove K1's error, and the 35 chains that hit the cap of 100 epochs were not a
sign of an undertrained network. The comparison counts K1's 123 development chains only.

**The result is exploratory and narrow.** `K1-E200` is outside the Bonferroni family of seven
planned contrasts, so its interval is at 95% and sets no verdict. The comparison uses one metric,
the MAE of the median at 09:00 UTC, on the 41 development months and K1 only. It says nothing
about the other arms, the 12:00 UTC origin, or the fine-tuning step. All 123 chains finished and none
failed, in about 1.1 GPU-process-hours on one GPU process between 08:07 and 09:14 UTC on 14 December
2026.

**The code that ran stage D1 is not yet merged.** It sits on the branch `ml-exp-799-d1-code`, which
merges to `main` only after experiment 802 finishes. The scorer ran in its mode `d1c`, and the
chains were accepted under three code fingerprints: `633e3e03` for the `K1-E200` chains, and
`75d52885` and `f83cac64` for the stored K1 chains. The smoke test of the stage (one epoch, fold
2025-07, seed 0, on the GPU, log `k1-e200_smoke.log`) was reviewed for `K1-E200` and for the
control-check arm only, on code fingerprint `caf2c457`. The launcher's smoke lines in the time log
were not exercised, because the smoke phase of the rest of stage D1 needs weather tables that are
not built yet. The stage D1 arm `K1-P` is still pending, so the verdict above does not change.

## Stages not yet run

| Stage | Content | Chains | Estimate (GPU-process-hours) | Stop line | Waits for |
|---|---|---|---|---|---|
| D1 | `K1-P`, pre-training from 2015, 41 folds | 123 | 7.4 | 10 | Great Britain ERA5 and CAMS tables validated; verdict of experiment 798 (France) read |
| D2 | `K1-P01`, pre-training from 2001, 41 folds | 123 | 14.8 | 20 | D1 finished; 2001 ERA5 and NESO capacity tables validated |
| E | K1 on the other 11 months of 2022 | 33 | 1.0 | 2 | GB part 4 revisited |

The part's stop line is 42 GPU-process-hours, and stages A and B used 2.57. The exploratory
`K1-E200` run used about 1.1 more.

## Method

The bullets describe K1 and then the differences of the other arms.

### Architecture

- **Parts:** K1's weather encoder, date-time encoder, one lag encoder shared by the day lag and the
  week lag with an embedding naming the lag, a mixer, an 8-wide embedding per series read by all
  four parts, a row of monthly offset knots per series, and an output of a mixture of three
  Gaussian components read as 11 quantiles. The classes are imported from the folders of
  experiments 559 (three-step schedule), 560 (lag encoder), 574 (add-ons to the lag-encoder
  network), 591 (lag encoder shared across lags), and 677 (components of the Candidate demand
  network), through the adaptation of [experiment
  779](../00779-national-demand-france-part-2-k1-network/result.md); the input widths change.
- **Series:** Great Britain (INDO) and its 14 GSP groups, 15 series in all, in one pooled network.
  Each group's target is Elexon's aggregated GSP group take, import minus export, averaged to hours.
  Each series' target is standardised by the series' mean and standard deviation over the fold's
  training rows. Only the national series is scored against the benchmarks.
- **Weather encoder inputs:** for each series, the population-weighted ECMWF ensemble (ENS) mean of
  9 variables (2 m temperature, 2 m dew point, downward short-wave and long-wave radiation, the 10
  m and 100 m wind components, and precipitation), the 925 hPa temperature, the 925 hPa
  temperature minus the 2 m temperature, and the short-wave radiation and 100 m wind speed
  multiplied by NESO's solar and wind capacity. The population weights come from census output
  areas.
- **Temperature-history inputs to the weather encoder:** 11 columns per series (smoothed
  temperatures with half-lives of 12, 36, and 96 hours, heating and cooling degree-hours over 24
  and 72 hours, the target day's forecast minimum and maximum temperature, the change in daily mean
  temperature, and the mean short-wave radiation over the 24 hours before the target hour), built
  from the ensemble mean of each earlier day's 00:00 UTC run, as in experiment 779.
- **Mixer inputs:** the ensemble spread of 10 variables (the 9 above and the 925 hPa temperature),
  the lead time, and a flag for a week lag that fell back to 14 days.
- **Date-time inputs:** the hour of the day as a sine and cosine, the day of the week, a
  bank-holiday flag (England and Wales for the national series and for the 12 groups of England and
  Wales, and Scotland for the 2 Scottish groups), the share of the series' population on school
  holiday (by a fixed rule), days from Christmas, the summer-time and clock-change flags, the height
  of the sun, the day of the year as a sine and cosine, and NESO's solar and wind capacity as known
  at the origin.
- **Lag inputs:** the 24 hours of demand ending 1 hour before the origin, and the target day's hours
  7 days earlier (14 days if the 7-day value is missing), each read from the newest settlement run
  published by the origin. A missing lag is set to the training mean and flagged.
- **Origin time:** every ENS value comes from the newest 00:00 UTC run committed by the origin
  (09:00 UTC or 12:00 UTC), else the previous run; the 26 rules of the look-ahead test assert this
  choice of run row by row.
- **K1-12:** the same, issued at 12:00 UTC, reading the lags to 11:00 UTC and NESO's later issue,
  with the same 00:00 UTC ensemble run.
- **K1-L:** no network. Each quantile of K1's forecast of seed s has K1's mean error (forecast
  minus actual) removed at the same local hour over the 28 days ending 2 days before the target
  day, from whichever fold forecast each day. An hour with fewer than 14 days of errors keeps K1's
  forecast.
- **Controls:** each is K1 with one change. The no day-of-year control drops the two day-of-year
  columns; the no 925 hPa control drops the three 925 hPa columns; the no temperature-history
  control drops the 11 history columns; the no embedded-capacity control drops the four capacity
  columns; the NESO embedded forecasts control adds NESO's embedded solar and wind forecasts for the
  target hour; and the live GSP lags control reads each GSP group's lags from the newest settlement
  run ever published, whatever its publication time, for the same hours as K1 (those that end by the
  measured cutoff, 1 hour before the origin), so no forecaster could issue that forecast at the
  origin.

### Training regime

- **Recipe:** [experiment 710's](../00710-ens-only-one-shot-training-recipe/result.md) arm `FTh90d`,
  which trains on ENS forecasts alone.
- **Step 1** (called `ens`) trains every weight from scratch on all ENS rows from 15 October 2020
  to the fold's training end minus a 3-day embargo: the AdamW optimiser at learning rate 0.0005,
  batch 16,384, weight decay 0.001, gradient clip 1.0, up to 100 epochs (experiment 779 used 60),
  patience 6.
- **Step 2** (called `finetune`) fine-tunes every weight at learning rate 0.0002 on the last 730
  days with a 90-day half-life, a 7-day embargo, and half weight on the next 7 days, up to 40
  epochs, patience 6.
- **Early stopping:** one held week in 12, grouped by valid time; the held weeks' demand still
  reaches neighbouring rows through the lags.
- **Folds and seeds:** a refit on the first day of each of the 41 months from January 2023 to May
  2026 at each origin, seeds 0, 1, and 2, plus K1 on December 2022 for K1-L's first window. The six
  controls run on the 4 screen months with seed 0, and the no temperature-history control and the
  control with NESO's embedded forecasts also ran with seeds 1 and 2 (the rerun).
- **Screen:** the 4 screen months ran first. K1's interim MAE there was 683 MW against 986 MW for
  `GK`, under the limit the plan set for advancing to the remaining months, so K1 advanced to the
  other 37 months.
- **Compute:** 273 chains in 2.57 GPU-process-hours (stage A 0.59, stage B 1.98), run one at a time
  (the launcher allows up to 2 workers, and no two chains in the time log overlap) in a
  memory-capped, single-threaded unit. Every fitted network and its loss history is
  saved.

### Measurement

- **Rows:** every hour of every British calendar day from January 2023 to May 2026 that experiment
  793 scores at the 09:00 UTC origin (row set `gb_national_d1_09utc_hourly_2023_01_to_2026_05`) and
  at the 12:00 UTC origin: 29,925 hours each. Two hours are missing besides the clock changes, on
  2023-07-17 and 2023-12-29 (23 hours each), and they come from experiment 793's row set. Every arm
  forecasts every row, and K1's 89,775 rows
  are the 29,925 rows once per seed. No valid time from 1 June 2026 is scored.
- **Metrics:** the MAE of the median in MW against INDO, the mean absolute percentage error, the
  MAE normalised by mean demand, the mean error (actual minus forecast), the CRPS over 11
  quantiles, and coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles. The GSP groups
  are scored against Elexon's final settlement run.
- **Benchmarks:** `GK` and `G`, NESO's forecast, the debiased NESO forecast, the same hour last
  week, and the climatology, from experiment 793 on the same rows.
- **Intervals:** C1 to C7 at 99.29% (Bonferroni across 7) from 20,000 resamples of whole calendar
  months through `studies.bootstrap.bootstrap_difference_at_level`, with a t interval over the 41
  monthly differences, and two sensitivity resamplings (months within season, and moving blocks of
  3 months). The controls use 95% intervals from resamples of whole ISO weeks.
- **Verdict rule:** supported when C1's bootstrap and t upper bounds are below zero; small gain
  when C1 is not supported but the plain difference's bootstrap and t upper bounds are below zero;
  refuted when the plain difference's bootstrap and t lower bounds are above zero; inconclusive
  otherwise. The 2% threshold is set by the effort of adopting a neural network, which needs a GPU
  and three steps to refit, where the GAM refits on a central processing unit (CPU) in minutes.
- **Smoke test:** before stage A, one epoch of every arm on the real GPU and the real files ran on
  fold 2025-07 with seed 0, wrote to a scratch folder, and read validation rows only. All 8 arms
  finished in 13 to 16 seconds each, with a peak GPU memory of 0.37 GB per chain.

## Files

- **`e00799_settings.py` and `e00799_paths.py`:** the country settings, the arms, the stages with
  their stop lines, and the folders of the experiments that 799 imports.
- **`e00799_world.py`:** builds the vintages of every series, the NESO embedded tables, the pooled
  rows, the lags, and the arrays of a chain, from the tables of experiment 793.
- **`e00799_model.py` and `e00799_train.py`:** set K1's input widths and run the two training steps,
  with the early stopping on held weeks (these need `torch`).
- **`e00799_chain.py`:** fits one chain (one arm, month, and seed) and writes the forecasts, both
  fitted networks, and the loss history.
- **`e00799_launch.py` and `e00799_gate.py`:** launch the chains of each stage within the GPU and
  stop-line limits, write the time log, and check the review markers and script hashes.
- **`e00799_lookahead.py`:** the row-by-row look-ahead test.
- **`e00799_score.py`:** scores every arm one fold at a time, builds K1-L, and writes the contrasts,
  the verdict, the slices, the controls, and the screen.
- **`report/e00799_report.py`:** prints every number on this page except those of the controls
  rerun, and draws the seven figures.
- **`report/e00799_controls_rerun.py`:** scores the no temperature-history control and the control
  with NESO's embedded forecasts again on seeds 0, 1, and 2, prints the rerun table and the numbers
  quoted with it, and writes `scratch_controls_rerun/controls_rerun.json`.
- **`e00799_d1_score.py` (branch `ml-exp-799-d1-code`, not yet merged):** the stage D1 scorer. Its
  mode `d1c` scores `K1-E200` against K1 and writes `scores/d1_e200.json`, which holds contrast
  D-C4, the count of first steps at the 200-epoch cap, and the exploratory flag.
  `report/e00799_report.py` prints every number of the stage D1 section from that file and from
  `logs/time_log.jsonl`.
- **`test_e00799_code.py`:** CPU tests of the code above.
- **Read:** the tables, benchmarks, and fits of experiment 793 under
  `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/`, and the network
  classes of experiments 559, 560, 574, 591, and 677.
- **Written, under `data/ml-experiments/00799-national-demand-gb-part-2-k1-network/`:**
    - `chains/<arm>/<month>/s<seed>/`: the forecasts, both fitted networks, `losses.json`, and
      `summary.json` of each chain;
    - `scores/`: `final.json`, `verdict.json`, `screen.json`, `controls.json`, `slices.parquet`,
      `regional.parquet`, `temperature_deciles.parquet`, and `rows.parquet` (one row per scored
      hour, system, and seed);
    - `logs/`: the log of each chain, `stage_A.json`, `stage_B.json`, and `time_log.jsonl`;
    - `scratch_controls_rerun/`: `controls_rerun.json`, the 3-seed rerun of the two large controls,
      written by `report/e00799_controls_rerun.py`;
    - `lookahead/`, `review/`, and `tables/`: the look-ahead counts, the review markers, and the
      built tables.
- **Data sources:**
    - [Elexon's initial national demand outturn and NESO's day-ahead demand
      forecast](https://bmrs.elexon.co.uk/demand-outturn) from the Balancing Mechanism Reporting
      Service: [Elexon's BMRS
      licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/),
      with the attribution "Contains BMRS data © Elexon Limited copyright and database right 2026".
    - [Elexon's open settlement data](https://elexon.co.uk/data/open-settlement-data) (aggregated
      GSP group take, every run): the page states no licence, only that Elexon provides the data
      "to download and use as part of ad hoc analysis". The table of GSP groups carries the BMRS
      licence's attribution, "Contains BMRS data © Elexon Limited copyright and database right
      2026", and links to [Elexon's BMRS data
      licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/).
      That licence's text does not name this dataset.
    - NESO's [historic demand data](https://www.neso.energy/data-portal/historic-demand-data) and
      [embedded wind and solar
      forecasts](https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts): [NESO Open
      Data Licence v1.0](https://www.neso.energy/data-portal/neso-open-licence), with the
      attribution "Supported by National Energy System Operator Open Data".
    - [ECMWF Integrated Forecasting System (IFS) ENS
      forecasts](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/),
      processed by dynamical.org: CC BY 4.0 and [ECMWF's terms of
      use](https://apps.ecmwf.int/datasets/licences/general/); runs at 00:00 UTC from 15 October
      2020.
    - [Census 2021 and 2022 output areas](https://www.nomisweb.co.uk/sources/census_2021) for the
      population weights: Open Government Licence v3.0, including National Records of Scotland data
      © Crown copyright and database right 2024.
    - [GOV.UK bank holidays](https://www.gov.uk/bank-holidays): Open Government Licence v3.0.
