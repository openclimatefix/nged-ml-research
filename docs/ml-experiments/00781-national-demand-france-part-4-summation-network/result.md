---
id: "00781"
slug: national-demand-france-part-4-summation-network
title: >-
  Does a small neural network that reads the 12 regional demand forecasts give a better forecast
  of French national demand than the national series' own forecast?
theme: hierarchy-and-pooling
also_relevant_to: [weather-products-and-blending]
status: finished
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: 216 small fits (24 folds, 3 seeds, 3 arms),
  their national forecasts, and the scores, all private. (2) More than one defensible design: yes
  (the inputs of the summation network, its width, the training window of stored forecasts), so
  each choice is fixed in this plan. (3) Spans code whose callers cannot be named without
  searching: no; the code is new and reads experiment 779's stored forecasts. A new fit, so the
  full review tier.
hypothesis: >-
  A small neural network that reads experiment 779's forecasts for the 12 French regions and for
  France, all made without seeing their own month, forecasts the next French calendar day's hourly
  national demand, issued at 08:00 UTC on the day before, with a lower mean absolute error (MAE) of
  its median than experiment 779's forecast for the France series, by at least 1% of that MAE,
  over the 24 development months July 2024 to June 2026; and the regional forecasts carry the
  gain, because the same network given only the France forecast does worse.
prediction: >-
  Written before any fit. C1 (the summation network `N` against 0.99 times K1's France forecast):
  `N`'s MAE 1% to 4% below K1's. C2 (`N` minus the same network given only the France forecast,
  arm `F`): -0.5% to -3% of `F`'s MAE. C3 (`N` minus the scaled sum of the regional medians, arm
  `S`): -2% to -6% of `S`'s MAE.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of whole calendar months of target days and the seeds 0, 1, and 2 through
  `studies.bootstrap.bootstrap_difference_at_level`, with each seed of `N`, `F`, and `S` paired
  with the same seed of experiment 779's forecasts and a t-test over the 24 monthly differences
  required to agree in sign at the same level. C1 is the per-row loss of `N` minus 0.99 times the
  per-row loss of K1's France forecast, C2 is `N`'s MAE minus `F`'s, and C3 is `N`'s MAE minus
  `S`'s; losses are absolute errors in MW. Supported: C1's and C2's upper bounds are below zero.
  Small gain: C1's interval contains zero, the plain difference of `N`'s MAE and K1's has an upper
  bound below zero, and C2's upper bound is below zero. Partly supported: C1's upper bound, or the
  plain difference's, is below zero and C2's interval contains zero (the gain is recalibration,
  not the regions). Refuted: the plain difference's lower bound is above zero. Inconclusive
  otherwise. The 1% threshold is set by the cost of adopting the summation network: it trains in
  minutes on stored forecasts and adds no new data, but it adds a stage to the forecast. C3 sets
  no verdict.
benchmark: >-
  Experiment 779's forecast for the France series (K1), the France-only twin (`F`), the scaled sum
  of the regional medians (`S`), experiment 778's additive model with a Kalman filter (`GK`), RTE's
  day-ahead forecast, the debiased RTE forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
verdict: inconclusive
best_arm: >-
  None of the three arms beat K1. `F`, the France-only twin, scored the lowest mean absolute
  error (MAE) of the three, 860 MW; `N`, the summation network, scored 896 MW and `S`, the scaled
  sum, 887 MW, against 854 MW for K1 over 17,514 hours. `N` minus K1 is +41.8 MW, 98.33% interval
  -24.4 to +109.5 MW; C1 (`N` minus 0.99 times K1) is +50.3 MW, 98.33% interval -15.3 to +118.1 MW.
headline: >-
  A small neural network that reads the 12 regional forecasts and the France forecast of
  experiment 779 forecasts French national demand with a mean absolute error (MAE) of 896 MW,
  against 854 MW for experiment 779's own France forecast (K1), 860 MW for the same network given
  only the France forecast, and 887 MW for a rescaled sum of the regional medians. Every planned
  interval contains zero, so the verdict is inconclusive, but every point estimate goes against
  the prediction that the regions would lower the error by 1% to 4%. The summation network's
  quantile bands are too narrow: its 1% and 99% quantiles cover 3.6% and 95.6% of the hours. A
  post hoc audit found that the 120 regional quantile columns other than the medians cause `N`'s
  extra error.
lessons: >-
  The interim screen on 4 months put `N`'s MAE 5.0% below K1's (ratio 0.950), and the 24 months
  put it 4.9% above, so 4 months of one country's demand did not predict the sign of the full
  result. The three planned contrasts have 98.33% intervals 112 to 152 MW wide, so an effect of
  1% of K1's MAE (about 9 MW) cannot be resolved on 24 months. In a post hoc audit, the held-out
  weeks used for early stopping ranked the forecasts in the opposite order to the test months
  (held-out MAE `N` 692, `F` 717, K1 754 MW; test MAE 896, 860, and 854 MW), so held-out weeks
  inside the training months did not show how the networks carry over to a new month. A post hoc
  variant given the regional medians only, not every regional quantile, scored 859 MW, level with
  `F`, so the 120 other regional quantile columns cause `N`'s extra error and the regional medians
  add nothing measurable over the France forecast. `N`'s quantile bands are too narrow at both ends.
take_home_message: >-
  Combining forecasts of electricity demand for France's 12 regions and for France with a small
  neural network did not make the forecast of French national demand more accurate: the combined
  forecast's average error was 896 MW against 854 MW for the existing national forecast, a
  difference small enough to be chance over the 24 months scored. The same network given only the
  national forecast did no worse, so the regional forecasts added nothing measurable. An audit run
  after the results found that the network learned patterns peculiar to its training months that
  did not carry over to new months; the check used during training scored weeks set aside from
  those same months, so it could not reveal the problem.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Test whether the regions help French national demand only once the national forecast's level
    error is corrected, because K1's level error is the likely common cause and that explanation
    is untested here: `N` minus K1 is +41.8 MW (98.33% interval -24.4 to +109.5 MW) and `N`
    minus `F` is +36.1 MW (-35.6 to +116.4 MW) (plain contrast and C2).
  - >-
    Early-stop and calibrate a network that recalibrates stored forecasts on held-out months that
    follow its training months, not on weeks interleaved inside them: interleaved weeks ranked
    `N` 692, `F` 717, and K1 754 MW against test MAEs of 896, 860, and 854 MW, and two held-out
    final months ranked `N` (818 MW) behind `F` (800 MW) as the test did (post hoc audit, Checks).
  - >-
    Feed a learned combiner the regional medians, not every regional quantile: a post hoc variant
    on France's 11 quantiles and the 12 regional medians (53 inputs) scored 859 MW, level with
    `F` (-0.6 MW, 95% interval -33 to +31 MW) and 37 MW below `N` (post hoc audit, Checks).
  - >-
    Report the tail coverage of any network trained on another network's quantiles: `N`'s 1%
    and 99% quantiles cover 3.6% and 95.6% of the hours against 1.5% and 99.3% for K1 (absolute
    scores table).
  - >-
    Do not advance a French national demand arm on a 4-month screen alone: `N`'s interim MAE was
    5.0% below K1's on 4 months and 4.9% above on 24 months (screen and C1).
  - >-
    Expect GB part 4 (the summation network over groups of grid supply points) not to run under
    the draft GB plan's gate, which needs C2's upper bound below zero; C2's is +116.4 MW (C2,
    carrying the finding to Great Britain).
---

**We asked whether a forecast of France's electricity demand for the next day becomes more accurate
when a small neural network combines separate forecasts for the 12 administrative regions of
mainland France.** A neural network is a computer program that learns patterns from past data. The
forecasts it combined come from an earlier neural network, which forecasts the demand of each region
and of France as a whole every day. The question was whether the combining network, given the 12
regional forecasts and the forecast for France, could forecast France's demand better than the
earlier network's forecast for France alone. The idea comes from Great Britain, where Open Climate
Fix's national solar forecast combines the forecasts for small areas of the electricity network
through a combining neural network ([Open Climate Fix's PVNet summation
model](https://github.com/openclimatefix/pvnet-summation)).

**We trained the combining network to turn the earlier network's past forecasts into the demand
actually measured, using only months before the month being forecast, and then scored it on that
unseen month.** Repeating this for each month from July 2024 to June 2026 scored every hour of those
two years. Every forecast covers the 24 hours of the next French calendar day and is made at 08:00
UTC (Coordinated Universal Time) on the day before. We measured each forecast by its average error
(the [mean absolute error, MAE](#arms-and-terms)): the mean, over the 17,514 hours with measured
demand, of the absolute difference in megawatts (MW) between the forecast and the demand that
ENTSO-E (the European Network of Transmission System Operators for Electricity) publishes as
France's actual load. The other 6 hours of the two years have no published measurement.

**The combined forecast's average error was 896 MW, against 854 MW for the earlier network's own
forecast for France, so combining the regions did not help.** French demand averaged about 49,500 MW
over those hours, so both errors are under 2% of average demand. The difference of 42 MW is small
enough to be chance, but the combined forecast is the less accurate of the two. The same combining
network given only the forecast for France, without the 12 regional forecasts, scored 860 MW, so the
regional forecasts made the forecast no better. A plain sum of the 12 regional forecasts, converted
to a national figure by a straight line fitted to past national demand for each hour of the day,
scored 887 MW.

**The day-ahead forecast published by RTE (Réseau de Transport d'Électricité, which runs France's
high-voltage electricity network) scored 884 MW on the same hours.** RTE does not state when it
issues its forecast, and in winter RTE very probably reads a fresher weather forecast than the
08:00 UTC forecasts here, so the comparison with RTE is not like for like.

## Arms and terms

**An arm is one of the forecasts this experiment trains and compares; the other forecasts are
benchmarks that earlier experiments or RTE made.**

- **Quantile, median, and coverage:** a forecast's 1% quantile is the value it expects demand to
  fall below in 1% of hours. The 50% quantile is the median, and the MAE scores the median. The
  coverage of a quantile is the share of hours in which demand actually fell below it.
- **K1:** the earlier neural network of the opening paragraphs, named K1 in [experiment 779
  (national demand France part 2: the K1 neural network on France and its
  regions)](../00779-national-demand-france-part-2-k1-network/result.md), trained on France and its
  12 regions. This experiment reads K1's stored forecasts and fits no K1. K1's forecast for the
  France series is the benchmark the hypothesis names.
- **`N`, the summation network:** a small neural network that reads the 11 quantiles of K1's
  forecasts for the 12 regions and for France, the hour, the day type, and the forecast national
  temperature, and outputs the national forecast.
- **`F`, the France-only twin:** `N` without the 12 regional forecasts. `F` can learn the same
  correction of K1's past errors as `N`, so any gain of `N` over `F` comes from the regional
  forecasts alone.
- **`S`, the scaled sum:** the sum of K1's 12 regional medians, mapped to the national load by a
  straight line fitted for each hour of the French day. `S` gives a median and no quantiles.
- **`GK` and `G`:** benchmarks from [experiment 778 (national demand France part 1: data,
  benchmarks, and a GAM with a Kalman
  filter)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md), which
  re-implements [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527). `G` is a
  generalised additive model (GAM) of French demand: a sum of smooth curves in temperature, time of
  year, and past demand. `GK` adds a Kalman filter, which each day adjusts how much each curve
  contributes, to match the latest demand.
- **RTE and RTE debiased:** RTE's published day-ahead forecast, and the same forecast with its mean
  error at each hour over the previous 28 days subtracted.
- **Same hour last week and climatology:** the demand at the same hour 7 days before, and the mean
  demand of the same month, hour, and kind of day in the training rows.
- **MAE:** the mean absolute error of the median forecast in MW, against the actual load that
  ENTSO-E publishes for France on its [transparency platform](https://transparency.entsoe.eu/).
- **Pinball loss and CRPS:** the pinball loss of a quantile at level τ is τ times the amount by
  which demand exceeds the quantile, or 1 − τ times the amount by which demand falls short of it.
  The continuous ranked probability score (CRPS) is here approximated as twice the mean pinball loss
  over the 11 quantiles, in MW. Smaller is better for both, and only a forecast with quantiles has a
  CRPS.
- **Row, fold, test month, and chain:** a row is one target hour. A fold fits each arm on the rows
  before one test month and forecasts the test month, so 24 folds cover July 2024 to June 2026. A
  chain is one fit of one arm for one test month and one seed.
- **Seed:** the number that sets the random starting weights and the order of the training rows.
  Seed `s` of each arm reads seed `s` of K1's stored forecasts, and seeds 0, 1, and 2 run.
- **Day type and bridge day:** the day type is a weekday, Saturday, Sunday, public holiday, or
  bridge day. A bridge day is a Friday after a Thursday holiday or a Monday before a Tuesday
  holiday, as experiment 778 defines it.
- **Screen and screen months:** the screen is a first look at 4 months, 2025-07, 2025-10, 2026-01,
  and 2026-04 (one per season), which decided whether to run the other 20 months. Every number from
  the screen is interim.

## Verdict

**Inconclusive: every planned interval contains zero, and every point estimate goes against the
prediction.** The pre-registered mapping reads C1, C2, and the plain difference of `N` and K1. C1's
interval contains zero, the plain difference's interval contains zero, and C2's interval contains
zero, so the mapping gives none of "supported", "small gain", "partly supported", or "refuted".

**Each contrast is a difference of mean absolute errors in MW, and a positive contrast means `N` has
the larger error.** C1 asks whether `N` beat K1 by at least 1%: it is `N`'s error minus 0.99 times
K1's error, so a negative C1 means a gain of more than 1%. The plain contrast is `N` minus K1
without the 1%. C2 is `N` minus `F` and asks whether the regional forecasts help; C3 is `N` minus
`S` and asks whether a learned combination beats the plain scaled sum. Each interval is at 98.33%,
not 95%, because the 5% chance of a false finding is split across the three planned contrasts (a
Bonferroni correction). The bootstrap interval comes from 20,000 resamples that draw whole calendar
months of target days, and the three seeds, with each seed of an arm paired with the same seed of
K1. The t interval is a second interval, from Student's t-distribution over the 24 monthly
differences, and a bound counts as below or above zero only if both intervals agree.

| Contrast | Difference (MW) | Share of the reference MAE (worked out by hand) | 98.33% bootstrap interval (MW) | t interval (MW) |
|---|---|---|---|---|
| C1: `N` minus 0.99 times K1 | +50.3 | — | -15.3 to +118.1 | -12.0 to +114.5 |
| `N` minus K1 (plain) | +41.8 | +4.9% of K1's | -24.4 to +109.5 | -20.9 to +106.3 |
| C2: `N` minus `F` | +36.1 | +4.2% of `F`'s | -35.6 to +116.4 | -13.7 to +87.4 |
| C3: `N` minus `S` (sets no verdict) | +9.0 | +1.0% of `S`'s | -47.2 to +64.6 | -44.0 to +62.9 |

**None of the three pre-registered predictions held.** C1 predicted `N`'s MAE 1% to 4% below
K1's and found it 4.9% above; C2 predicted -0.5% to -3% of `F`'s MAE and found +4.2%; C3 predicted
-2% to -6% of `S`'s MAE and found +1.0%.

**The interim screen pointed the other way.** On the 4 screen months, `N`'s MAE was 836 MW against
K1's 880 MW, a ratio of 0.950, so the full 24-month run went ahead under the screen's rule (go ahead
unless the ratio exceeds 1.10). `F` scored 824 MW and `S` 858 MW on the same 4 months. These screen
numbers are interim. Over the 24 months the ratio is 1.049 (896 over 854, restated by hand).

**Three amendments made before the first fit matter most for reading the result.** First, `N` and
`F` train on the negative log-likelihood of a mixture of three Gaussian components, K1's loss, so
neither network is trained on the absolute error that scores the median. Second, no version of `N`
trained on K1's 09:00 UTC forecasts exists. In winter RTE very probably reads a fresher weather
forecast than the 08:00 UTC forecasts here, so the comparison with RTE is not like for like. Third,
`S` is a median only, so C3 compares medians and `S` has no CRPS or coverage. The full list of
amendments is under Method.

### Absolute scores

**K1, `F`, and RTE debiased are the three most accurate forecasts, and `N` is the least accurate of
the neural network forecasts.** Every row is scored on the same 17,514 hours, for forecasts issued
at 08:00 UTC on the day before. The networks' rows are the mean of the per-seed scores over seeds 0,
1, and 2. A positive mean error means the forecast was too low.

| Forecast | MAE (MW) | MAE / mean load | Mean error, actual minus median (MW) | CRPS (MW) | Coverage of 1%, 5%, 95%, 99% quantiles |
|---|---|---|---|---|---|
| `N`, summation network | 896 | 1.81% | +13 | 518 | 3.6%, 9.4%, 89.0%, 95.6% |
| `F`, France-only twin | 860 | 1.74% | -16 | 488 | 2.4%, 7.3%, 93.5%, 98.2% |
| `S`, scaled sum | 887 | 1.79% | +18 | — | — |
| K1, France series | 854 | 1.72% | +7 | 479 | 1.5%, 5.8%, 95.9%, 99.3% |
| `GK`, additive model with Kalman filter | 885 | 1.79% | -3 | — | — |
| `G`, additive model | 1,023 | 2.06% | +467 | — | — |
| RTE's day-ahead forecast | 884 | 1.78% | -44 | — | — |
| RTE debiased | 817 | 1.65% | +3 | — | — |
| Same hour last week | 3,452 | 6.97% | +58 | — | — |
| Month-by-hour climatology | 3,978 | 8.03% | -2,719 | — | — |

**The MAE of the seed-averaged median keeps K1 and `F` ahead of `N` and `S`.** Averaging the three
seeds' medians before scoring gives 875 MW for `N`, 842 MW for `F`, 877 MW for `S`, and 840 MW for
K1. The planned contrasts use the per-seed pairing above, as experiment 779 asks later experiments
to state.

**`N`'s quantile bands are too narrow at both ends.** The pinball loss at the 1%, 5%, 95%, and 99%
quantiles is 46, 136, 138, and 45 MW for `N`, against 36, 125, 111, and 30 MW for K1 and 42, 131,
117, and 34 MW for `F`. `N`'s lower quantiles sit above demand too often (3.6% of hours below the
1% quantile), and its upper quantiles below demand too often (89.0% of hours below the 95%
quantile). The audit's findings under Checks trace the narrow bands to the held-out weeks, on which
`N`'s coverage is close to nominal (post hoc).

### Where `N` wins and loses (exploratory)

**`N` is ahead of K1 on bridge days and at the evening peak, and behind K1 or level with K1 in
every season and on cold days.** These slice comparisons are exploratory: they carry no intervals
and were not planned contrasts. The slices are those of experiment 778 (national demand France
part 1). A cold day has a national mean measured temperature below 3 °C, and a dull day is one whose
forecast sunshine lies in the lowest third of winter days. The table gives the MAE in MW.

| Slice | Hours | `N` | `F` | `S` | K1 | RTE | RTE debiased |
|---|---|---|---|---|---|---|---|
| All hours | 17,514 | 896 | 860 | 887 | 854 | 884 | 817 |
| Winter | 4,314 | 1,119 | 1,080 | 1,071 | 1,064 | 1,131 | 1,064 |
| Spring | 4,414 | 808 | 802 | 828 | 807 | 854 | 810 |
| Summer | 4,416 | 895 | 859 | 899 | 826 | 742 | 681 |
| Autumn | 4,370 | 765 | 702 | 752 | 723 | 814 | 717 |
| Coldest tenth of target days | 1,775 | 1,523 | 1,465 | 1,450 | 1,448 | 1,182 | 1,145 |
| Days below 3 °C | 887 | 1,776 | 1,721 | 1,799 | 1,698 | 1,312 | 1,328 |
| Cold, dull days | 72 | 1,454 | 1,103 | 1,366 | 1,228 | 895 | 838 |
| Ordinary winter weekdays | 2,587 | 998 | 957 | 926 | 926 | 1,077 | 968 |
| Public holidays | 527 | 1,373 | 1,439 | 1,295 | 1,327 | 1,207 | 1,111 |
| Bridge days | 192 | 1,066 | 1,131 | 1,123 | 1,118 | 1,214 | 1,214 |
| Evening peak (19:00 local) | 729 | 992 | 926 | 945 | 1,038 | 938 | 938 |
| Midday | 2,920 | 1,124 | 1,067 | 1,144 | 1,054 | 1,096 | 1,022 |

**The learned correction helps at the evening peak, and the regions do not add to it.** At the
evening peak K1 forecasts 523 MW too low on average, `F` 107 MW too high, and `N` 33 MW too high.
Both networks lower K1's MAE at the evening peak. On the coldest tenth of days and on days below 3
°C, every K1-based forecast is 266 to 487 MW behind RTE (restated by hand from the table), as in
experiment 779. The cold, dull slice is 3 days, so its numbers carry little weight.

## Figures

![French national demand and its day-ahead forecasts in a winter week and a summer week](forecast_weeks.svg)

**The figure draws measured demand, `N` with its 10% to 90% band, `S`, K1, and RTE's forecast for
the week from Monday 12 January 2026 (top) and the week from Monday 7 July 2025 (bottom).** Every
day is forecast at 08:00 UTC on the day before, and every network is seed 0. In the summer week `N`,
`S`, and K1 all sit above measured demand at the weekday peaks of 7 to 11 July. A level error is a
forecast that runs too high or too low by about the same amount for days or weeks on end, and
combining the regions keeps K1's level error rather than removing it.

![The 24 hours of one forecast of 12 January 2026, with N's bands](forecast_day.svg)

**The figure draws the full horizon of one forecast, the 24 hours of Monday 12 January 2026, with
`N`'s median and its 1% to 99% and 10% to 90% bands against measured demand.** Every forecast in
this experiment covers one French day, so one day is the whole horizon. `N`'s median runs above
measured demand at every hour of that day, most of all from 08:00 to 12:00 UTC, and measured
demand stays inside the 1% to 99% band.

![Mean absolute error of each forecast by local hour and by month](error_by_hour_and_month.svg)

**The figure draws the MAE of `N`, `F`, `S`, K1, RTE, and debiased RTE by local hour (top) and by
target month (bottom), with the three seeds pooled.** The networks and `S` are close to one another
at night and in the evening. `N` and `S` are above K1 and `F` from late morning to mid-afternoon,
which the midday slice in the table above also shows. The month-to-month swings of `N`, `F`, and
`S` follow K1's. Experiment 779 (national demand France part 2) traced K1's month-to-month swings
to its monthly offset knots: K1 learns one level adjustment for each month of its training data,
and forecasts a new month with the previous month's adjustment (a post hoc explanation in
experiment 779).

![Training and held-out loss of N and F against the epoch](losses.svg)

**The figure draws the training and held-out loss of `N` and `F` for the test month July 2025 and
seed 0, with the kept epoch marked by a dot.** The loss is the negative log-likelihood, which can be
negative, and lower is better. `S` is a closed-form line and has no loss curve. In this chain `N`
kept epoch 48 with a held-out loss of -1.147, and `F` kept epoch 80 with -1.099.

**Post hoc, from the audit: the held-out weeks ranked the forecasts in the opposite order to the
test months.** On the held-out weeks the MAE is 692 MW for `N`, 717 MW for `F`, and 754 MW for K1,
against test MAEs of 896, 860, and 854 MW. Across folds, the held-out `N` minus `F` does not
predict the test `N` minus `F` (r = -0.14). On seed 0, `N`'s MAE grows by 137 MW from the training
rows to the test months, against 66 MW for `F`. When the last two stored months are held out
instead of interleaved weeks, the held-out set ranks `N` (818 MW) behind `F` (800 MW), as the test
months do.

![Share of N's attributions by input group](attributions.svg)

**`N` leans on the 12 regional forecasts for about 70% of its attribution, and on the forecast for
France for 21.6%.** The attribution of an input group is the absolute gradient of the mixture mean
times each standardised input, summed over the group and averaged over all 72 `N` chains; the figure
draws each group's share. The 12 regions together take about 70% (restated by hand as the sum of the
printed shares), led by Île-de-France at 9.9%. The hour, temperature, and day type take 3.0%, 2.8%,
and 2.6%. `N` therefore uses the regional forecasts, and the C2 contrast says that using them did
not lower the error.

![Correlation of K1's hourly regional errors between pairs of regions](regional_error_correlation.svg)

**The figure draws the correlation across hours of K1's regional errors (actual minus median) for
every pair of regions, seed 0, July 2024 to June 2026.** The correlations run from 0.13 (Bretagne
with Provence-Alpes-Côte d'Azur) to 0.60 (Bourgogne-Franche-Comté with Auvergne-Rhône-Alpes, and
Pays de la Loire with Bretagne), and neighbouring regions correlate most. Correlated errors were
the plan's reason to expect a learned combination to beat a plain sum. The plain sum `S` is within
9.0 MW of `N` (C3).

**Five faults of the figures are stated here rather than fixed, because fixing them needs an edit
to the report script, which has passed code review.**

1. The time axes of the week and day figures use 12-hour labels ("12 PM", "03 AM") instead of the
   24-hour labels 0, 6, 12, and 18 that this repository's charting rules ask for.
2. The same axes are correctly in UTC, but neither figure marks where each French day starts, at
   23:00 UTC in winter and 22:00 UTC in summer, so the day figure's 24 hours run from 23:00 UTC on
   11 January to 22:00 UTC on 12 January without saying so.
3. The week figure labels the last day of each week by month ("Jan 18", "Jul 13") and the other
   days by weekday.
4. The correlation figure's subtitle does not name its months, which are July 2024 to June 2026.
5. The day figure and the error figure draw a point marker on each value, but their legends show a
   plain line.

## Checks

- **Median forecast minus mean forecast:** not computed. `N` and `F` output a mixture of three
  Gaussian components read as 11 quantiles, and the chains kept the quantiles and not the
  mixture's mean. The mean error of the median (actual minus median) over all hours is +13 MW for
  `N`, -16 MW for `F`, +18 MW for `S`, and +7 MW for K1. France is the only series scored, so there
  is no per-site table.
- **Error of the median beside every quantile-score contrast:** every planned contrast is on the
  absolute error of the median. The quantile scores agree in direction with the MAE: `N`'s CRPS is
  518 MW against 488 MW for `F` and 479 MW for K1, beside MAEs of 896, 860, and 854 MW. No
  quantile-score contrast was planned, so these CRPS figures carry no interval.
- **Look-ahead test:** every training, held-out, and test row of every fold and seed passed every
  rule before any chain ran (`lookahead/counts.json`). The training rows per fold run from 7,824
  (July 2024) to 23,274 (June 2026), the held-out rows from 840 to 2,184, and the test rows from 672
  to 745 hours per month.
- **Training length:** all 144 network chains (72 of `N`, 72 of `F`) stopped on the patience rule,
  and none reached the cap of 200 epochs. `N`'s kept epoch has a median of 66 (30 to 103), and
  `F`'s a median of 90 (35 to 160). The counts come from the chains' `summary.json` files, counted
  by hand for this page.
- **Failures:** 216 chains ran (72 per arm) and none failed; the time log holds 216 entries, each
  with exit code 0.
- **Compute:** 0.70 CPU-process-hours in all for the measure, screen, and main phases, on one thread
  per chain, from 14:49 to 14:57 UTC on 12 December 2026. The measure phase projected 0.26
  process-hours (0.70 at the epoch cap), against a stop line of 3. No graphics processing unit (GPU)
  was used.
- **Reviews:** two code reviews by an Opus model (Anthropic's Claude), of which the first failed on
  the verdict mapping, which was fixed, and a review of the smoke test wrote their markers before
  the real run, and every phase checked the markers and the hashes of 13 scripts before it started.
- **Data bugs:** no new input bug showed up in this experiment. `N`, `F`, and `S` read K1's stored
  forecasts, which carry the September 2024 bug of 3 hours with a missing weather input that
  experiment 779 (national demand France part 2) documents, and the bugs and corrections of
  experiment 778 (national demand France part 1).

**Three audit triggers fired, and the audit's findings below explain the first two in part.** A
result contradicted its own prediction, because every point estimate goes against the predicted
direction (trigger 2). A nested arm beat the arm that contains it, because `F`, which is `N`
without the regions, scores 36.1 MW below `N` (trigger 5). A later design depends on this result,
because the draft Great Britain plan gates its part 4 on C2 (trigger 7). The other triggers did not
fire. No positive control exists (trigger 1). The CRPS and the MAE agree in direction (trigger 3).
France is one series, so no leave-one-out applies (trigger 4). No sister experiment has the same
contrast on the same rows to compare interval widths with (trigger 6).

**A fresh agent audited the experiment on 12 December 2026 with its own code and found no blocking
finding.** The report is the private file `data/ml-experiments/briefs/781_audit_2026-12-12.md`.
Triage: trigger 2 is explained in part by the held-out ranking and the regional quantile columns
below (accepted, post hoc); trigger 5 is the same finding (accepted); and trigger 7 is reported in
the Great Britain paragraph (accepted).

### Audit findings (post hoc)

**The audit reproduced every headline number and found the verdict `inconclusive` correct.** Every
finding below is post hoc and comes from the audit.

- **Re-derivation:** the audit's own code matched every contrast, interval, and seed-averaged MAE
  to the decimal, on the same 17,514 hours for every system and seed. A refit of seed 0 of `N` and
  `F` reproduced the stored quantiles exactly. `N` had a lower MAE than K1 in 6 of the 24 months,
  than `F` in 7, and than `S` in 12.
- **The held-out weeks ranked the forecasts the wrong way round:** see the loss figure's caption.
  Neither the held-out loss nor the held-out MAE could flag that `N` fits its training months more
  closely than `F` does.
- **The 120 regional quantile columns other than the medians cause `N`'s extra error:** a refit
  with France's 11 quantiles and only the 12 regional medians (53 inputs: those 23 forecast columns,
  the temperature, the 24 hour columns, and the 5 day-type columns; the same code; 3 seeds) scored
  859 MW.
  Against `F` it is -0.6 MW (95% interval -33 to +31 MW), against K1 +5.1 MW (-42 to +47 MW), and
  against `N` -36.7 MW (-85 to +2 MW). The regional medians add nothing measurable over the France
  forecast. The intervals are exploratory.
- **Part of `N`'s extra error is a month-level offset:** across months, `N` minus `F` correlates
  with `S` minus K1 at r = 0.70, and the worst months for `N` (June 2025, January 2025, and June
  2026) are months where the regional sum `S` is also far worse than K1. Removing each system's
  monthly mean error, as a diagnostic only, shrinks `N` minus `F` from 36 to 27 MW, so about a
  quarter of the gap is a month-level offset. The effect of the training window's length cannot be
  separated from month-to-month noise.
- **Calibration:** `N`'s tails are too narrow at both ends on the test months, with 4.4% of hours
  above its 99% quantile and 3.6% below its 1% quantile. On the held-out weeks, `N`'s coverage is
  close to nominal (1.1%, 4.5%, 96.4%, and 98.8%), so the mixture learns the spread of the training
  months. August 2024 alone holds 389 of `N`'s 1,885 misses below its 1% quantile (each hour counted
  once per seed), a month in which every system forecasts too high. The audit ruled out the quantile
  computation (no crossings), the target scaling, and the size of the held-out set.
- **Assumption checks passed:** every stored K1 chain's held-out days end at least 7 days before
  its own month; the 3-day embargo holds exactly; the standardisation uses training rows only; and
  `S` is fitted before the test month, with slopes from 0.965 to 1.052. The one minor finding,
  that `verdict.json` omits the plain contrast, is already a known limit below.

### Known limits of the code

**The two code reviews left these findings, which the code does not fix.**

- **The look-ahead test's check on the training end is weak.** The test compares each source
  chain's newest held-out day with the target month, but held weeks are 1 in 12, so that day
  falls weeks before the month (for the June 2026 chain, 19 April 2026). The check could miss a
  chain that trained into its own month. Experiment 779's own look-ahead test makes the full check
  on the stored forecasts this experiment reads.
- **The look-ahead test uses experiment 778's fixed 9-hour publication delay for ENS (the ensemble
  forecast of the European Centre for Medium-Range Weather Forecasts), not Dynamical's commit
  times.** Every forecast reads the 00:00 UTC ENS run of two days before the target day and
  is issued at 08:00 UTC on the day before, so the margin is about 23 hours and the result does not
  change. The fall-back to an earlier run on a late day comes from experiment 778's weather table.
- **The scaled sum `S` is exported with the quantile kind but holds only the 0.5 quantile.** `S`
  is a median forecast, so it has no CRPS, coverage, or pinball loss.
- **No code checks that experiment 779 has a verdict before this experiment runs.** The manager's
  gate makes that check.
- **The launcher does not check its own CPU affinity.** Only the `systemd-run` command in
  `HANDOVER.md` holds the run to cores 24 to 29 and a 16 GB memory cap.
- **`--max-epochs` on a real run is refused with exit code 6 (a failed chain) rather than 9 (refused
  arguments).** The run is still refused.
- **`verdict.json` holds C1 and C2 but not the plain contrast of `N` against K1**, which decides the
  "small gain" and "refuted" verdicts. `final.json` holds the plain contrast.
- **Some functions return or take a bare `dict` rather than a typed dictionary.**

## What the next experiment should answer

**The audit narrows the question: a combiner given only the regional medians ties the France-only
twin, so the regions add nothing measurable as `N` reads them, and held-out weeks inside the
training months cannot reveal that shortfall.** A next French test of the regions would read the
regional medians rather than every regional quantile, and would early-stop and calibrate on
held-out months that follow the training months. Both choices rest on post hoc evidence from one
country.

**The regions may help once K1's monthly level error is corrected, and that has not been tested.**
`N`, `F`, and `S` all read K1's forecasts, whose monthly level error experiment 779 (national
demand France part 2) traced to the monthly offset knots that hold the previous month's level (a
post hoc explanation in experiment 779). About a quarter of `N`'s gap to `F` is a month-level
offset. A test on forecasts with a daily level correction would show whether the regions help, and
whether the regions help once the level is right is untested. The debiased RTE forecast, which
corrects only its level, scores 817 MW.

**Experiment 780's network offers a second test of the regions that needs no new data.** The
axial-attention network of [experiment 780 (national demand France part 3: the axial-attention
neural network on France and its
regions)](../00780-national-demand-france-part-3-msa-network/result.md) trains on the same 13
series, so if its chains store the regional forecasts, a summation network can read them.

**Carrying the finding to Great Britain: under the draft Great Britain plan's own gate, its part 4
(the summation network over groups of grid supply points, GSPs) does not run as planned.** The
draft plan, `docs/ml-experiments/national-demand-gb-plan.md` on the branch `gb-national-demand-plan`
(PR #526, "Plan: national demand GB series (follow-on to the France series)", not yet merged), runs
Great Britain part 4 if and only if this experiment's C2 (`N` minus `F`) has an upper bound below
zero. C2's upper bound is +116.4 MW. Great Britain part 4 would combine the forecasts of about 14
GSP groups, each the sum of the GSPs in one group.

**The audit's evidence supports four design points for any Great Britain regional arm, all post hoc
and from one country:**

- **Regional medians only:** 11 quantiles from each of 14 groups would be 154 columns, and in
  France the medians-only refit recovered all of `N`'s 37 MW of extra error.
- **Early stopping and tail calibration on held-out months that follow the training months:** in
  France, interleaved weeks ranked `N` above `F` and K1, the opposite of the test, and two held-out
  final months ranked them as the test did.
- **`F`-style recalibration and the plain national forecast as controls:** in France, no learned
  combination of the regional forecasts beat `F` or K1, and the best variant tied `F`.
- **A longer training window and stronger regularisation are untested:** the window's effect could
  not be separated from month-to-month noise, and only one weight decay (0.001) ran.

## Method

The bullets describe `N`, and then the differences of `F` and `S`. The series plan, with the data,
the basis, the origin time, the folds, and the finalist rule shared by all four parts of the
series, is on the [national demand plan page](../national-demand-france-plan.md).

### Architecture

- **Inputs of `N` (173 columns):** the 11 quantiles (1%, 5%, 10%, 25%, 40%, 50%, 60%, 75%, 90%,
  95%, and 99%) of K1's stored forecast for France and for each of the 12 regions, in MW on
  ENTSO-E's basis (143 columns); 24 one-hot columns for the hour of the French day; 5 one-hot
  columns for the day type (weekday, Saturday, Sunday, public holiday, bridge day, where a holiday
  overrides a bridge day); and the national population-weighted mean 2 m temperature from the
  00:00 UTC run, two days before the target day, of the 51-member ensemble forecast (ENS) of the
  European Centre for Medium-Range Weather Forecasts (ECMWF), read from [Dynamical's
  catalogue](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) into
  experiment 778's `weather_08utc` table.
- **Input scaling:** each quantile column and the temperature are standardised by their own mean
  and standard deviation over the fold's training rows, and the target by the training mean and
  standard deviation of France's actual load.
- **Network:** the multi-layer perceptron of experiment 397 as K1 uses it, with two hidden layers of
  width 64 and GELU (Gaussian error linear unit) activations (`N` about 15,900 and `F` about 7,400
  weights), and a head giving a mixture of three Gaussian components, with the log standard
  deviation clamped to between -3 and 3. The 11 quantiles are read from the mixture by bisection and
  sorted. Nothing is frozen or reused from K1 apart from its stored forecasts.
- **Origin time:** every stored forecast was issued at 08:00 UTC on the day before its target day by
  the K1 fold whose test month is the forecast's own month, so no training forecast saw its own
  month. The ENS run is issued at 00:00 UTC two days before the target day. The look-ahead test
  refuses any training or held-out row from the test month or later, any row whose stored forecast
  came from a chain that trained into the row's own month, any training row less than 3 days before
  the test month, any test row outside the test month, and any test row that carries an actual
  load.
- **`F`:** the same network and inputs without the 12 regional forecasts (41 columns: France's 11
  quantiles, the 24 hour columns, the 5 day-type columns, and the temperature).
- **`S`:** for each hour of the French day, an ordinary least-squares line from the sum of K1's 12
  regional medians to ENTSO-E's actual load for France. `S` outputs the median only.

### Training regime

- **Training data:** for each test month, K1's stored 08:00 UTC forecasts of every month from July
  2023 to the month before the test month (12 to 35 months), with the last 3 days before the test
  month removed. Rows with a missing actual load or one that experiment 778 filled, rows inside a
  lockdown, and rows with no temperature are dropped. The regional forecasts sit on ENTSO-E's basis
  through experiment 778's trailing rescaling. No synthetic data is used.
- **Target:** ENTSO-E's actual load for France, hourly.
- **Early stopping:** 1 week in 12 is held out by experiment 779's held-week rule, with every
  hour of a held week held together; the kept state is the epoch with the lowest held-out loss.
- **Loss and optimiser:** the mixture's negative log-likelihood, AdamW at learning rate 0.001 and
  weight decay 0.001, batches of 1,024 rows, a gradient-norm clip of 1.0, up to 200 epochs, and
  patience 20 epochs, reset by an improvement of more than 0.00001.
- **Folds and seeds:** 24 monthly folds, July 2024 to June 2026, refitted monthly, with seeds 0,
  1, and 2. Seed `s` of each arm reads seed `s` of K1's forecasts. The 4 screen months (36 chains)
  ran first, and the other 20 months (180 chains) ran because `N`'s screen MAE was within 10% of
  K1's.
- **Compute:** CPU, one thread per chain, six chains at a time, 0.70 CPU-process-hours in all and
  no GPU hours. Every fitted network, its loss history, and its attributions are saved in the data
  folder.
- **`S`:** fitted in closed form on the training and held-out rows together, with no early
  stopping and no seed of its own beyond the seed of K1's forecasts it reads.

### Measurement

- **Rows:** every hour of every French calendar day in the 24 development months July 2024 to June
  2026 where ENTSO-E's actual load and RTE's forecast exist, at the 08:00 UTC origin: 17,514 hours,
  the rows of experiment 779 (row set `france_national_d1_08utc_hourly_2024_07_to_2026_06`). No
  forecast from 1 July 2026 is read, because that sealed block is kept for the series' finalist.
- **Metrics:** the MAE of the median in MW, the MAE normalised by mean load, the mean absolute
  percentage error, the mean error (actual minus median), the CRPS approximated from 11 quantiles,
  and coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles, against ENTSO-E's actual
  load for France, on all hours and on the slices of experiment 778.
- **Benchmarks:** K1 from experiment 779; `GK` and `G` from experiment 778; RTE's day-ahead forecast
  from its [éCO2mix data](https://www.rte-france.com/eco2mix); the debiased RTE forecast; the same
  hour last week; and the month-by-hour climatology.
- **Intervals:** C1, C2, C3, and the plain contrast at 98.33% (Bonferroni across three) from 20,000
  resamples of whole target months and the three seeds, with each seed of an arm paired with the
  same seed of K1, through `studies.bootstrap.bootstrap_difference_at_level`. A t interval over
  the 24 monthly differences must agree in sign for a bound to count as below or above zero.
- **Verdict rule:** supported when C1's and C2's upper bounds are below zero; small gain when C1's
  interval contains zero or lies above zero, the plain contrast's upper bound is below zero, and
  C2's upper bound is below zero; partly supported when C1's or the plain contrast's upper bound is
  below zero and C2's interval contains zero; refuted when the plain contrast's lower bound is
  above zero; inconclusive otherwise, including a C2 interval above zero beside a gain over K1. The
  1% threshold is set by the extra stage that adopting the summation network would add to the
  forecast. C3 sets no verdict.
- **Screen:** the 4 screen months were scored first and labelled interim, and the main run would
  have been refused if `N`'s screen MAE were more than 10% above K1's.
- **Leads:** one forecast a day, covering the 24 hours of the next French calendar day and issued
  at 08:00 UTC on the day before. The horizon of 1 to 10 days that National Grid Electricity
  Distribution (NGED) cares about is not covered.

### Amendments before the first fit

**The code departs from the plan in the ways listed here, each written before any fit or score
existed.** The planned text is in this page's git history, and the hypothesis, prediction, and
decision rule in the front matter are unchanged.

- **The loss is the negative log-likelihood of the three-Gaussian mixture, not a quantile loss.**
  K1 trains on that likelihood (`e00779_train.py` in [experiment
  779](../00779-national-demand-france-part-2-k1-network/result.md)), and the plan asks for K1's
  loss, so "quantile loss" in the plan was a slip.
- **Each input column is standardised by its own training mean and standard deviation, and the
  target by the training mean and standard deviation of France's actual load.** K1 standardises its
  target the same way. The plan's division of every quantile by the France series' training mean
  puts the 12 regional columns on scales about 5 to 20 times smaller than the France columns, so
  per-column standardisation gives every input the same scale at the first gradient step. The stored
  quantiles are already in MW on ENTSO-E's basis, so no input is multiplied back to MW.
- **The networks run on the CPU, and the stop line of 3 process-hours counts every device.** Each
  network has about 15,000 weights and trains on 8,000 to 24,000 rows, so reading the stored
  forecasts takes longer than the fit, and the GPU is shared with other experiments. A `measure`
  phase times one chain of each arm before the screen and projects the whole run; `--device cuda`
  stays available.
- **Four hyperparameters the plan leaves open are fixed here:** AdamW's weight decay 0.001 (K1's
  value), 1,024 rows per gradient step, a gradient-norm clip of 1.0, and an improvement of more
  than 0.00001 in the held-out loss to reset the patience count.
- **The scaled sum `S` gives a median only, and its 24 hourly lines are fitted on the training and
  held-out rows together.** A closed-form line needs no early stopping. `S` therefore enters C3
  and the MAE tables, and has no CRPS, coverage, or pinball loss.
- **A training row must have a known actual load that experiment 778 did not fill, lie outside
  every lockdown, and have a temperature.** The plan names only the 3-day embargo.
- **Each stored month is accepted only if its chain is finished, is not a smoke run, has no epoch
  cap, covers the whole month for all 13 series, and held out no day on or after its own month's
  first day.** The look-ahead test repeats the last condition on every training, held-out, and
  test row.
- **The verdict mapping treats a C2 interval above zero beside a gain over K1 as inconclusive.**
  The plan's mapping does not name that case.
- **`small gain` also covers a C1 interval above zero, not only one containing zero, when the
  plain contrast and C2 are both below zero.** C1 above zero with the plain contrast below zero
  means `N` beats K1 by a margin decisively under 1%. Under the plan's wording that case, with the
  regions shown to carry the gain (C2 below zero), fell to `inconclusive`, while the same intervals
  with C2 merely containing zero gave `partly supported`: a stronger result received a weaker
  verdict. A test checks every pair of interval positions that C1 and the plain contrast can take
  together, and finds no other case where moving an interval in `N`'s favour weakens the verdict.
- **A bound counts as below or above zero only when the bootstrap bound and the t bound agree.**
  The plan requires the two to agree in sign; an interval where they disagree counts as
  containing zero.
- **The scorer also prints the MAE of the seed-averaged median of every seeded system.** The
  planned contrasts keep the per-seed pairing, as experiment 779 asks later experiments to state.
- **The reference rows add experiment 778's additive model without a Kalman filter (`G`) and the
  same-hour-last-week forecast** to the benchmarks the plan names.
- **No 09:00 UTC twin of `N` is fitted, because experiment 779's stored 09:00 UTC twin forecasts
  start in July 2024.** A twin of `N` trained on twin forecasts would have none for July 2023 to
  June 2024, so its first folds could not meet the 12-month minimum. The series plan asks every
  part to score a twin. A possible exploratory follow-up, outside the planned contrasts, applies
  each fold's 08:00 UTC-trained `N` to the twin's test forecasts and the temperature of the run of
  the day before, with no new fit. That follow-up needs a second set of test rows, a look-ahead
  rule for the later ENS run, and twin benchmarks in the scorer, so this experiment leaves it out.
- **The figures add a single day-ahead forecast with its 1% to 99% and 10% to 90% bands, the error
  by hour of the French day and by month, and `N`'s attributions by input group.** An attribution
  is the absolute gradient of the mixture mean times each standardised input, summed over a group
  (France, each region, hour, day type, temperature) and shown as a share. The day-ahead forecast
  is the whole horizon of one forecast, since every forecast covers one French day.
- **Each network chain also writes `attributions.json`, and the look-ahead test writes
  `lookahead/counts.json`.**

## Files

- **`e00781_settings.py` and `e00781_paths.py`:** the arms, the recipe, the folds, the phases, and
  the stop line as data, and the earlier experiments' folders each script needs on `PYTHONPATH`
  (experiments 397, 545, 559, 560, 565, 572, 574, 591, 677, 778, and 779).
- **`e00781_rows.py` and `test_e00781_rows.py`:** build each chain's training, held-out, and test
  rows from K1's stored forecasts and experiment 778's tables, and test the builder.
- **`e00781_model.py` and `test_e00781_network.py`:** the summation network with its mixture head,
  its training loop, the quantile read-out, and the scaled sum, and their tests on the CPU.
- **`e00781_fit.py`:** fits one chain (one arm, month, and seed), computes the attributions, and
  writes its forecasts, the fitted network, `losses.json`, `attributions.json`, and
  `summary.json`.
- **`e00781_launch.py`, `e00781_gate.py`, and `test_e00781_gate.py`:** launch the chains of each
  phase (measure, screen, main) within the stop line, write the time log, and check the review
  markers and script hashes before every phase; the test also checks the verdict mapping.
- **`e00781_lookahead.py`:** the look-ahead test of every training, held-out, and test row.
- **`e00781_score.py` and `e00781_report.py`:** score every arm and benchmark, test the contrasts,
  map them to the verdict, print every number on this page, and draw the six figures.
- **`HANDOVER.md`:** the run order, the command, and the exit codes.
- **Read:** K1's stored forecasts for France and the 12 regions under
  `data/ml-experiments/00779-national-demand-france-part-2-k1-network/chains/` ([experiment 779
  (national demand France part 2)](../00779-national-demand-france-part-2-k1-network/result.md)),
  and the load, weather, calendar, and benchmark tables and forecasts under
  `data/ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/` ([experiment
  778 (national demand France part
  1)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)), whose write-up
  lists each source and its licence.
- **Written, under `data/ml-experiments/00781-national-demand-france-part-4-summation-network/`:**
    - `chains/<arm>/<month>/s<seed>/`: each chain's `predictions.parquet` (the 11 quantiles per
      hour and row kind), `model.pt`, `losses.json`, `attributions.json`, and `summary.json`;
    - `predictions/`: the exported forecasts of `n`, `f`, and `s` at 08:00 UTC;
    - `scores/`: `verdict.json`, `final.json`, `screen.json` (interim), `slices.parquet`,
      `temperature_deciles.parquet`, and `rows.parquet` (one row per scored hour, system, and seed);
    - `figures/`: the six figures on this page;
    - `logs/`: `run.log` (the printed report), `measure.json`, `time_log.jsonl`, and each chain's
      log;
    - `lookahead/counts.json` and `review/`: the look-ahead counts and the review markers.
