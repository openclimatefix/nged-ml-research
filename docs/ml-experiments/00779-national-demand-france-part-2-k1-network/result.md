---
id: "00779"
slug: national-demand-france-part-2-k1-network
title: >-
  Does the K1 demand neural network, trained on France and its 12 regions, forecast the next day's
  French national demand better than a published additive model with a Kalman filter?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, production-reference-and-best-guess]
status: finished
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: 250 training chains of a neural network, each of
  two steps except the station control's three, whose first step pre-trains on station weather
  (24 scored monthly folds, 3 seeds, and 2 origins; a calendar control, a control without the 925
  hPa columns, a control without the temperature-history columns, and a control pre-trained on
  station weather, each on 4 folds with 1 seed; an ablation of the daily temperature summary, 3
  arms on 6 winter folds with 3 seeds; and, after
  the verdict, 12 earlier folds with 3 seeds for experiment 781, a small network that reads the 12
  regional forecasts), their forecasts for France and the
  12 regions, and the scores, all private. (2) More than one defensible design: yes (the pooled
  series, the weather columns, the lag freshness, the scale of the target), so each choice is fixed
  in the series plan. (3) Spans code whose callers cannot be named without searching: yes; the
  network classes come from the folders of experiments 559 (three-step schedule), 560 (lag
  encoder), 574 (add-ons to the lag-encoder network), 591 (lag encoder shared across lags), and 677
  (components of the Candidate demand network), imported and not
  edited. New fit code, so the full review tier.
hypothesis: >-
  The K1 architecture of experiment 702's global arm, trained from scratch with experiment 710's
  two-step recipe on ECMWF ENS forecasts alone, on France and its 12 regions with
  population-weighted ECMWF ENS weather, a French calendar, and demand lags, forecasts the next
  French calendar day's hourly national demand, issued at 08:00 UTC on the day before, with a lower
  mean absolute error (MAE) of its median than experiment 778's additive model with a Kalman filter
  (arm `GK`), by at least 2% of `GK`'s MAE, over the 24 development months July 2024 to June 2026.
prediction: >-
  Written before any fit. C1 (K1 against 0.98 times `GK`): K1's MAE 3% to 10% below `GK`'s. C2
  (K1 minus RTE's day-ahead forecast): between -10% and +20% of RTE's MAE; we do not predict the
  sign. C3 (K1 minus the debiased RTE forecast): 0% to 15% of the debiased forecast's MAE above
  C2's share, because the debiased forecast is the harder benchmark. C4 (the 09:00 UTC twin minus
  RTE): 2 to 6 percentage points of RTE's MAE below C2. The calendar control's MAE is within 2% of
  K1's on the four screen months, and the control without the 925 hPa columns within 1%. The
  control without the temperature-history columns has an MAE 0% to 3% above K1's.
decision_rule: >-
  Four planned contrasts, each read through a 98.75% interval (Bonferroni across four) from 20,000
  resamples of whole calendar months of target days and the seeds 0, 1, and 2 through
  `studies.bootstrap.bootstrap_difference_at_level`, with each seed of K1 paired with the same rows
  of the benchmark and a t-test over the 24 monthly differences required to agree in sign at the
  same level. C1 is the per-row loss of K1 minus 0.98 times the per-row loss of `GK`; C2 is K1's
  MAE minus RTE's; C3 is K1's MAE minus the debiased RTE forecast's; C4 is the 09:00 UTC twin's
  MAE minus RTE's on the 09:00 UTC row set; losses are absolute errors in MW. The verdict reads C1
  and the plain difference of K1's MAE and `GK`'s: supported when C1's upper bound is below zero;
  small gain when C1's interval contains zero and the plain difference's upper bound is below
  zero; refuted when the plain difference's lower bound is above zero; inconclusive otherwise. The
  2% threshold is set by the cost of adopting the network: a neural network needs a GPU to train
  and three steps to refit, where the additive model needs neither. C2, C3, and C4 set no verdict;
  the page states whether K1 beat RTE and the debiased RTE forecast at each origin (upper bound
  below zero). The calendar control is a check: an MAE more than 5% below K1's, or more than 5%
  above, triggers an audit.
benchmark: >-
  Experiment 778's `GK` and `G` and their 09:00 UTC twins, RTE's day-ahead forecast, the debiased
  RTE forecast, the same-day-last-week forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
verdict: inconclusive
best_arm: >-
  K1 issued at 08:00 UTC: mean absolute error (MAE) 854 MW over 17,514 hours, against 885 MW for
  experiment 778's (national demand France part 1) additive model with a Kalman filter (`GK`);
  plain difference -31 MW, 98.75% interval -113 to +55 MW; C1 (K1 minus 0.98 times `GK`) -13 MW,
  98.75% interval -93 to +71 MW.
headline: >-
  The K1 neural network, trained on France and its 12 regions, has a lower average error than the
  published additive model with a Kalman filter (mean absolute error, MAE, 854 MW against 885 MW,
  3.5% lower) and than RTE's day-ahead forecast (884 MW), but the intervals include zero and the
  2% threshold, so the experiment cannot say that K1 is better. RTE's forecast corrected for its
  recent error scores 817 MW, below K1. K1's error varies by month more than `GK`'s, which a post
  hoc audit analysis traced to K1's monthly offset knots holding the previous month's level. In an
  exploratory slice with no interval, K1 is behind RTE on the coldest tenth of days.
lessons: >-
  The paired 98.75% intervals of the four planned contrasts are about 165 MW wide (about 9.6% of
  K1's MAE on each side), so a gain of 2% (about 18 MW) cannot be resolved on 24 months of one
  country's demand, and the observed gain of 3.5% over `GK` is within the noise. K1's monthly mean
  error ranges from -719 MW to +901 MW, against -237 MW to +228 MW for `GK`. The audit traced the
  swing to K1's monthly offset knots, which absorb each month's seasonal level, so the test month
  holds the knot fitted on the previous month (r = 0.89 across 23 months, a post hoc analysis),
  and the sign repeats in both years. In the first training step, 210 of the 214 chains ran all 60
  epochs and 91 kept the last epoch, so the cap on epochs may have limited every arm. The interim
  station-weather pre-training control had an MAE 107 MW (11.9%) below K1's seed 0 on 4 months,
  but its bootstrap interval resamples weeks within 4 months whose error is a constant level, and
  the t interval over the 4 months is -367 to +154 MW. The seed-averaged median scores 840 MW for
  K1 and 822 MW for the twin, and later experiments must say which K1 forecast they compare with.
take_home_message: >-
  A neural network trained on France and its 12 regions forecasts the next day's French national
  demand with an average error of 854 MW, about 3.5% lower than a published statistical model (885
  MW) and 3.4% lower than RTE's own day-ahead forecast (884 MW), but 24 months of data are too few
  to show that the gap is real, so the verdict is inconclusive. RTE's forecast with its recent
  error removed scores 817 MW and still beats the network, and the network's level drifts from the
  true level within a month. The next step is to give the network a daily level correction and
  more training epochs, and to test both on more than 24 months.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Expect paired 98.75% intervals of about ±82 MW (9.6% of K1's MAE) for K1 against the
    additive model with a Kalman filter, and set no threshold finer than that when comparing
    forecasts of French national demand over 24 monthly folds (contrasts C1 and plain K1 against
    `GK`).
  - >-
    Replace K1's flat extrapolation of its monthly offset knots with a daily level correction,
    such as a Kalman filter on its output or a recent-error input, or a seasonally aware knot
    extrapolation: K1's monthly mean error ranges from -719 MW to +901 MW against -237 MW to +228
    MW for `GK`, and the held knot's gap to the level the month needed correlates with that error
    at r = 0.89 (post hoc audit analysis, section 3).
  - >-
    Raise the cap on epochs of K1's first training step above 60, or show that the cap does not
    bind: 210 of 214 first-step chains ran all 60 epochs and 91 kept the last epoch (training
    losses figure).
  - >-
    Repeat the station-weather pre-training control with three seeds and on more months before
    adopting or dropping it: it scored 107 MW below K1 on 4 months, bootstrap interval -213
    to -15 MW over weeks, t interval over the 4 months -367 to +154 MW, and K1's own seeds differ
    by up to 46 MW on those months (controls). Judge any control on the month as the unit.
  - >-
    Score cold, dull winter days and the coldest tenth of days beside the all-hours MAE for any
    neural network forecast of French demand: K1 scores 1,448 MW against 1,182 MW for RTE on the
    coldest tenth of days (exploratory slice table, no interval).
---
**We asked whether a neural network can forecast the next day's electricity demand for the whole of
France more accurately than a published statistical model.** A neural network is a computer program
that learns patterns from past data. Ours is called K1, and it is the recipe that we use to forecast
demand at the substations of NGED (National Grid Electricity Distribution), kept as the recipe for
those substations by [experiment 702 (per-substation versus global training of the demand
network)](../00702-per-substation-versus-global-training-of-the-modular-demand-network/result.md).
The statistical model is called `GK`. It is the additive model with a Kalman filter of [experiment
778 (national demand France part 1: data, benchmarks, and a GAM with a Kalman
filter)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md), which
re-implements [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527). An additive
model adds up smooth curves of temperature, time of year, and past demand, and a Kalman filter then
adjusts the weight of each curve every day to match the latest demand.

**We trained K1 on the demand of France and of the 12 administrative regions of mainland France,
and scored its forecasts on every hour from 1 July 2024 to 30 June 2026.** Corsica is not in the
data. K1 and `GK` each forecast the 24 hours of the next French calendar day at 08:00 UTC
(Coordinated Universal Time) on the day before, using only the weather forecast and the demand
records that exist by then. The weather forecast is the 51-member ensemble forecast (ENS) of the
European Centre for Medium-Range Weather Forecasts (ECMWF). We scored each forecast against the
actual load that ENTSO-E (the European Network of Transmission System Operators for Electricity)
publishes for France, and we set both forecasts beside the day-ahead forecast of RTE (Réseau de
Transport d'Électricité), which runs France's high-voltage electricity network. We thank RTE for
publishing its forecast.

**K1's average error was 854 MW against 885 MW for `GK` and 884 MW for RTE, but 24 months are too
few to say that K1 is better.** The average error is the mean absolute error (MAE), the mean of the
absolute difference between the forecast and the measured demand in megawatts (MW). K1's 854 MW is
about 1.7% of French demand. The 98.75% interval of the difference between K1 and `GK` runs from
-113 MW (K1 better) to +55 MW (`GK` better). RTE's forecast with its own recent error removed scores
817 MW, 37 MW below K1.

**In exploratory comparisons without intervals, K1 improved on `GK` in winter and lost to it in
summer, and on the coldest tenth of days K1 (1,448 MW) was 266 MW behind RTE (1,182 MW).** A control
that pre-trains K1 on measured weather scored 107 MW below K1 on 4 months, a reading that is
interim and needs a repeat.

## Arms and terms

- **K1:** the demand neural network, trained from scratch on ENS forecasts of weather, a French
  calendar, and past demand, in two training steps. K1 is issued at 08:00 UTC unless stated.
- **K1 twin:** the same network issued at 09:00 UTC on the day before, reading the weather forecast
  of the day before. RTE very probably uses that forecast, so in winter the twin is the
  like-for-like comparison with RTE.
- **`GK` and `G`:** `GK` is the additive model with a Kalman filter, and `G` is the same additive
  model without the filter. Both come from experiment 778 (national demand France part 1).
- **RTE and RTE debiased:** RTE's published day-ahead forecast, and the same forecast with its mean
  error at each hour over the previous 28 days subtracted.
- **Same hour last week and climatology:** the demand at the same hour 7 days before, and the mean
  demand of the same month, hour, and kind of day in the training rows.
- **Control:** a copy of K1 with one change, run to test whether one part of K1 matters. The four
  controls are the calendar control (no day-of-year column), the control without 925 hPa columns
  (hPa is hectopascal, a pressure level of the air), the control without temperature-history
  columns, and the station control (pre-trained on measured weather).
- **Fold, test month, and chain:** a fold is one refit of the network on all the data before a test
  month, made on the first day of that month, so 24 folds cover July 2024 to June 2026. A chain is
  one complete training run (all its steps) of one arm for one test month and one seed, and ends
  with a forecast of the test month.
- **Seed:** the random starting point of a training run. K1 runs with seeds 0, 1, and 2.
- **Screen months:** 2025-07, 2025-10, 2026-01, and 2026-04, one per season, which are scored first
  and labelled interim.
- **Sealed block:** the hours from 1 July 2026, which no experiment here scores, so that a finalist
  can be tested on them once.
- **Knot:** one of the monthly level offsets that K1 adds to its output for each series. A forecast
  row after the newest knot reads that knot, so the test month holds the level fitted on the
  previous months.

## Verdict

### Verdict and the pre-registered contrast

**Inconclusive: C1's interval contains zero, and the plain difference's upper bound is above zero.**
C1 is the per-row absolute error of K1 minus 0.98 times that of `GK`, so a negative number means K1
beat `GK` by more than 2%. C1 is -13.4 MW, with a 98.75% interval from resampling whole calendar
months of -93.0 to +71.5 MW, and a t interval over the 24 monthly differences of -102.7 to +74.0 MW.
The plain difference (K1 minus `GK`, without the 2%) is -31.1 MW, 98.75% interval -112.6 to +55.2
MW, so the verdict rule gives neither "supported", "small gain", nor "refuted". The 2% threshold
(18 MW, 2% of `GK`'s MAE of 885.2 MW) sits inside an interval about 165 MW wide.

| Forecast, issued at 08:00 UTC unless stated | MAE (MW) | Mean absolute percentage error | Mean error, actual minus forecast (MW) |
|---|---|---|---|
| K1, mean of 3 seeds | 854 | 1.72% | +7 |
| K1 twin, issued at 09:00 UTC | 836 | 1.69% | +3 |
| `GK`, additive model with Kalman filter | 885 | 1.76% | -3 |
| `GK`, issued at 09:00 UTC | 861 | 1.71% | -1 |
| RTE's day-ahead forecast | 884 | 1.78% | -44 |
| RTE debiased (mean error of the last 28 days at each hour removed) | 817 | 1.64% | +3 |
| Same hour last week | 3,452 | 6.61% | +58 |
| Month-by-hour climatology | 3,978 | 8.12% | -2,719 |

Every row is scored on the same 17,514 hours. A positive mean error means the forecast was too low.
K1's three seeds score 856, 853, and 853 MW. K1's quantile score over 11 quantiles (the continuous
ranked probability score, CRPS) is 479 MW, and its coverage at the 1%, 5%, 95%, and 99% quantiles is
1.5%, 5.8%, 95.9%, and 99.3%. No other forecast in the table gives quantiles.

### Note after the verdict

**The 09:00 UTC twin's 836 MW is feasible in production on most days, provided production ingests
the 00:00 UTC ENS run by about 09:00 UTC, with a fall-back to the previous run on a late day.** The
twin assumes that the 00:00 UTC run of the European Centre for Medium-Range Weather Forecasts'
ensemble (ENS) is available at 09:00 UTC. The commit history of Dynamical's ENS store, read for 23
October to 12 December 2026, shows the day's 00:00 UTC run complete at the day's first "Update at"
commit, between 08:15 and 08:40 UTC, on 36 of those 51 days. The other 15 runs, those of 3 to 17
November, became available together at 15:08 UTC on 17 November, after an outage. On the days checked, later commits on
the same day rewrite the run without changing its 2 m temperature, 925 hPa temperature, or
short-wave radiation over Great Britain. The twin as scored reads the run of D-1 on every day, so it
does not apply that fall-back, and K1's 854 MW at 08:00 UTC stays the pre-registered headline.
Production's own ENS ingest commits each run at about 10:32 UTC, because production makes one
forecast a day, at midday; that time reflects production's cadence, not when the data arrives.

### The three other planned contrasts

**The three other planned contrasts do not separate K1 from RTE either.** Each is read through a
98.75% interval, and none sets a verdict.

| Contrast | Difference (MW) | Share of the reference MAE | 98.75% interval (MW) | t interval (MW) |
|---|---|---|---|---|
| C2: K1 minus RTE | -29.6 | -3.4% | -108.0 to +53.0 | -116.4 to +56.0 |
| C3: K1 minus debiased RTE | +37.0 | +4.5% | -38.0 to +119.3 | -47.5 to +120.7 |
| C4: K1 twin (09:00 UTC) minus RTE | -47.3 | -5.4% | -125.3 to +34.6 | -133.2 to +37.1 |

K1 did not beat RTE or the debiased RTE forecast with an interval below zero at either origin. K1
had a lower MAE than `GK` in 15 of the 24 months, than RTE in 14, and than the debiased RTE forecast
in 11.

### Pre-registered predictions

**Six of the seven pre-registered predictions held, and two of those sit on the edge of their
range.** The three control rows are interim figures from 4 months.

| Prediction | Range | Result | Held |
|---|---|---|---|
| K1's MAE below `GK`'s | 3% to 10% | 3.5% | Yes, near the lower edge |
| C2, K1 minus RTE | -10% to +20% of RTE's MAE | -3.4% | Yes |
| C3 over C2 | 0% to 15% of the debiased MAE | 8.2% | Yes |
| C4 below C2 | 2 to 6 percentage points | 2.0 | Yes, at the lower edge |
| Calendar control within 2% of K1 | ±2% | +0.7% | Yes |
| Control without 925 hPa columns within 1% | ±1% | +3.0% | No (band too tight) |
| Control without temperature history 0% to 3% above K1 | 0% to 3% | +2.8% | Yes |

### Where K1 wins and loses (exploratory)

**K1 beats `GK` in winter, on holidays, and in the evening, and loses to `GK` in summer and at
night.** These slice and hour-of-day comparisons are exploratory: they carry no intervals and were
not planned contrasts. The table gives the MAE in MW at 08:00 UTC on the slices that experiment 778
(national demand France part 1) defined. A cold day is one with a national mean measured
temperature below 3 °C, and a dull day is one whose forecast sunshine lies in the lowest third of
winter days.

| Slice | Hours | K1 | `GK` | RTE | RTE debiased |
|---|---|---|---|---|---|
| All hours | 17,514 | 854 | 885 | 884 | 817 |
| Winter | 4,314 | 1,064 | 1,253 | 1,131 | 1,064 |
| Spring | 4,414 | 807 | 866 | 854 | 810 |
| Summer | 4,416 | 826 | 707 | 742 | 681 |
| Autumn | 4,370 | 723 | 722 | 814 | 717 |
| Coldest tenth of target days | 1,775 | 1,448 | 1,489 | 1,182 | 1,145 |
| Days below 3 °C | 887 | 1,698 | 1,861 | 1,312 | 1,328 |
| Cold, dull days | 72 | 1,228 | 1,824 | 895 | 838 |
| Ordinary winter weekdays | 2,587 | 926 | 1,011 | 1,077 | 968 |
| Public holidays | 527 | 1,327 | 1,588 | 1,207 | 1,111 |
| Bridge days | 192 | 1,118 | 1,232 | 1,214 | 1,214 |
| Evening peak (19:00 local) | 729 | 1,038 | 1,060 | 938 | 938 |

**K1 improves on `GK` in most winter slices but remains behind RTE on cold days and on holidays.**
This comparison is also exploratory. On the coldest tenth of days K1 forecasts 753 MW too low on
average, against 482 MW for `GK` and 289 MW for RTE. The cold, dull slice is only 3 days (72 hours),
so its numbers carry little weight. K1's coverage of its 95% upper quantile falls to 90.3% on the
coldest tenth of days, and its 1% lower quantile covers 7.0% of public-holiday hours.

### Why K1's error changes sign from month to month

**K1's mean error changes sign from month to month by far more than `GK`'s.** K1's monthly mean
error runs from -719 MW (August 2024) to +901 MW (January 2026), against -237 MW to +228 MW for
`GK`. K1's worst month against `GK` is August 2024, with an MAE of 1,086 MW against 698 MW, and all
three seeds agree (1,078, 1,085, and 1,096 MW). August 2025 is the second, at 910 MW against 725 MW.

**A post hoc audit analysis traced the swing to K1's monthly offset knots.** The knots absorb the
seasonal level of each month, such as the August shutdown and the Christmas trough, and the test
month holds the knot at its own first day, which only the previous month's rows fit. In the last
fold (June 2026) the 69 knots run from October 2020 to June 2026, and the knots dip each August by
475 to 982 MW (the August knots of 2021 to 2025), 250 to 600 MW below the knots either side. For
each month, the gap between the held knot and the offset that the next fold fitted for that month
has a correlation coefficient of r = 0.89 with K1's monthly mean error across 23 months. In August
2024 the gap is -267 MW and the error -719 MW. The sign repeats in both years (August -719 and -401
MW, January +719 and +901 MW, May -479 and -653 MW, June +484 and +586 MW). The Kalman filter of
`GK` adjusts the level every day, so the knot hold is the lead to test.

**The audit ruled out five other causes.** They are the target standardisation (the standard
deviation of France's training demand moves by 0.3% from July to September 2024 and by 2.0% to
January 2026), the regional rescaling (France's factor is 1), the fold windows, the filled inputs
(September 2024's mean error is only -33 MW), and the dropping of the lockdowns.

**Within a month, K1's quantiles are miscalibrated.** In August 2024, 27.1% of the hours fall below
K1's 5% quantile, and in June 2026 only 85.5% of the hours fall below its 95% quantile. The overall
coverage is right only because months with opposite errors cancel.

### Controls (interim)

**The controls are interim, from the 4 screen months and one seed, and K1's seeds differ by up to 46
MW on those months.** K1's three seeds score 899, 853, and 887 MW on the 4 screen months, so a
control that moves the MAE by about 30 MW is within the seed-to-seed spread. Each control is read
through a 95% interval from resampling whole ISO weeks (Monday to Sunday weeks of the ISO 8601
calendar; 20 weeks), with seed 0 of the control against seed 0 of K1 (reference MAE 899 MW).

**The audit adds that resampling weeks overstates the certainty of every control and of the
ablation.** K1's error on a test month is mostly a level held constant for the whole month, so the
month is the unit of independence, and the weeks of one month are not independent.

| Control | MAE (MW) | Difference from K1 (MW) | 95% interval (MW) | t interval (MW) |
|---|---|---|---|---|
| Calendar: no day-of-year column | 906 | +6.2 | -34.3 to +39.8 | -52.1 to +52.8 |
| No 925 hPa columns | 926 | +26.7 | -45.6 to +98.6 | -81.7 to +104.1 |
| No temperature-history columns | 925 | +25.4 | -31.4 to +84.5 | -37.2 to +87.9 |
| Pre-trained on station weather | 792 | -107.0 | -213.4 to -14.6 | -260.7 to +14.0 |

On the coldest tenth of days (4 ISO weeks, exploratory), the control without temperature history is
+287.7 MW worse than K1, 95% interval -39.7 to +651.6 MW. **The station control's bootstrap interval
excludes zero because it resamples 20 weeks within 4 months, and the t interval over the 4 monthly
differences is -367 to +154 MW, so we report it as a lead and not a finding.** The 4 monthly
differences from K1's seed 0 are -164, +95, -294, and -65 MW, and each follows a change in the
newest knot that the chain holds (-757 MW in January 2026 against +63 MW for K1). Against the mean
of K1's three seeds (879.95 MW) the control's gain is -88 MW (792.40 MW). The same caveat applies to
the other three controls.

**The audit found no artefact in the station control.** The control and K1 forecast the same hours
with the same target scale and row counts, and measured station weather enters only the
pre-training rows. Reading the control as a gain would be a post hoc choice, and it does not change
the verdict.

### Ablation of the daily temperature summary

**The daily temperature summary ablation could not choose between the forecast minimum and maximum,
the maximum alone, the minimum alone, and the mean.** The arms differ only in the target day's
summary columns and run on 6 winter months with three seeds. On ordinary winter weekdays at all
hours, with `T-mean` as the reference (MAE 950 MW), `T-mm` (K1's own columns) is -23.0 MW (95%
interval -79.0 to +28.8 MW), `T-max` is +12.8 MW (-39.3 to +62.9 MW), and `T-min` is +13.7 MW (-38.9
to +65.9 MW). On the coldest tenth of winter days at midday, `T-mm` is -255.9 MW (-751.9 to +204.5
MW), but only 7 ISO weeks fall in that slice. Every 95% bootstrap interval of the ablation includes
zero, and the week resampling overstates its certainty as it does for the controls, so the France
study's weak lead for the daily maximum is not confirmed.

## Figures

![National demand and three day-ahead forecasts in the week from 12 January 2026](forecast_week.svg)

**The figure draws measured demand, K1 with its 10% to 90% band, `GK`, and RTE's forecast for the
week from Monday 12 January 2026, all issued at 08:00 UTC on the day before.** K1's curve is seed 0.
January 2026 is K1's worst month by MAE, at 1,385 MW against 1,709
MW for `GK`, and K1's mean error in the month is +901 MW.

![Mean absolute error of each forecast by local hour and by month](error_by_hour_and_month.svg)

**The figure draws the MAE of K1, `GK`, RTE, and the debiased RTE forecast, each at 08:00 UTC, and
of the K1 twin at 09:00 UTC, by local hour (top) and by target month (bottom).** K1 beats `GK` in 15
of the 24 months. K1 loses to `GK` by 389 MW in August 2024 (1,086 MW against 698 MW) and by 185 MW
in August 2025. By hour, K1 is below `GK` from 19:00 to 22:00 local time (by 99 MW at 20:00) and
above it in the night, for example by 44 MW at 00:00. The hourly comparison is exploratory and has
no intervals.

![Mean absolute error on cold days and on cold, dull days](cold_dull_days.svg)

**The figure draws the MAE on all hours, days below 3 °C, the coldest tenth of days, cold and dull
days, and ordinary winter weekdays, for each system at its own origin (the twin at 09:00 UTC and the
others at 08:00 UTC).** RTE or the debiased RTE forecast is the best at 08:00 UTC on each of the
three cold slices, and K1 is the best on ordinary winter weekdays. The slices are exploratory and
have no intervals, and the cold-dull slice is 3 days.

![Training and held-out loss of each arm at every step](losses.svg)

**The figure draws the training loss and the held-out loss of each arm, for seed 0 and the test
month July 2025 (December 2024 for the three ablation arms), with the kept epoch marked by a
dot.** The three panels show
the pre-training step (the station control only), the first step on ensemble forecasts (called
`ens`), and the fine-tuning step (called `finetune`). In the first step the held-out loss is still
falling at the cap of 60 epochs for most chains, and Checks gives the count.

## Checks

- **Median forecast minus mean forecast:** not stored. K1's output is a mixture of three Gaussian
  components read as 11 quantiles, and the chains kept the quantiles and not the mixture's mean. The
  mean error of the median forecast against the measured load (actual minus median) is +7.0 MW
  over all hours, and ranges by month as the verdict section says. The only series scored is France,
  so there is no per-site table.
- **Error of the point forecast beside every quantile-score contrast:** every planned contrast is
  on the absolute error of the median forecast. The one quantile score, K1's CRPS of 479 MW, has no
  counterpart because `GK`, RTE, and the benchmarks are point forecasts, so no contrast of quantile
  scores exists to disagree with the MAE.
- **Audit triggers that fired:** trigger 2, a result contradicting its prediction (the control
  without the 925 hPa columns moved the MAE by 3.0%, against a range of 1%); and trigger 7, a later
  experiment's design that depends on this result (experiments 780, an axial-attention network, and
  781, a small network that reads the 12 regional forecasts, build on K1's forecasts and compare
  with K1, and the station control, if confirmed, would change K1's recipe). The other triggers did
  not fire: trigger 3 could not fire, because no quantile-score contrast exists to disagree with a
  point-error contrast; no positive control exists in this experiment (1), the calendar control
  moved the MAE by 6.2 MW against a half-width of 37 MW (5), no contrast has a sister experiment's
  interval to compare with at the same level (6), and no leave-one-out applies to one series (4).
  The audit ran (a fresh agent, which re-derived every contrast from the raw chain predictions) and
  reported "FINDINGS (verdict unchanged)"; the report is the private file
  `data/ml-experiments/briefs/e00779_audit.md`. Triage: every headline contrast reproduces (the
  audit's bootstrap bounds differ in the first decimal place only); no look-ahead leak was found;
  the mechanism of K1's monthly level error (accepted, written above); the week resampling of the
  controls (accepted, reported with the t interval over months); the 925 hPa miss (accepted, below);
  the September 2024 data bug (corrected below); the fine-tune keeping one epoch (accepted, below).
- **Which K1 forecast later experiments compare with:** the MAE of the median averaged over the
  three seeds is 840 MW for K1 and 822 MW for the twin, against 854 MW and 836 MW for the means of
  the per-seed MAEs reported above. Experiments 780 and 781 (see above) must say which of the two
  they use.
- **Fine-tune keeps at least one epoch:** the early stopping starts its best loss at infinity, so
  the fine-tuning step always keeps one epoch, even when the epoch makes the held-out loss worse.
  In 34 of the 144 K1 and twin fine-tunes, the kept state's held-out loss is higher than before
  fine-tuning, including all three seeds of August 2024. The behaviour is inherited from the recipe
  of experiments 510 (weekly fine-tuning of a lag-free demand network) and 710 (training on
  ensemble forecasts alone).
- **925 hPa prediction band:** the audit found the 925 hPa control's +26.7 MW inside the noise of
  comparing two single-seed runs, whose standard deviation is about 34 MW (3.8%), so the
  pre-registered band of ±1% was too tight. Most of the change comes from January 2026 (+93 MW) and
  is the knot mechanism again.
- **Look-ahead test:** every ENS row at both origins (649,896 at 08:00 UTC and 650,208 at 09:00 UTC)
  and every station row (1,307,891) passed every rule, as in the smoke test, before any real chain
  started.
- **Training length:** in the first step on ensemble forecasts, 210 of the 214 scored chains ran all
  60 epochs, 91 kept the last epoch (epoch 59, counting from 0), and 207 kept epoch 55 or later. For
  K1, 70 of 72 chains hit the cap and 31 kept the last epoch, with a median kept epoch of 58. The
  median change in K1's held-out loss over the last 5 epochs is -0.0055, so the loss was still
  falling slowly. The fine-tuning step never hit its cap (median kept epoch 2.5 for K1). The cap may
  therefore have limited every arm, and this is the first lesson for the next experiment.
- **Failures:** 214 scored chains ran and none failed. The time log holds 0 non-zero exit codes.
- **Reviews:** two Opus code reviews returned FAIL and the third returned PASS before the smoke
  test, and the real run checked the review markers and the hashes of 12 scripts before every phase;
  the counts come from the body of PR #522 ("Experiment 779: K1 neural network on France and its
  12 regions (code and GPU smoke test)").

### Data bugs found and corrected

- **In the 08:00 UTC fold of September 2024, 3 French hours had a missing input, which the code sets
  to the training mean.** The ensemble run of 2024-09-05 in experiment 778 (national demand France
  part 1) has missing precipitation values at leads 57 to 59, which cover 09:00 to 11:00 UTC on
  2024-09-07. The 9 scored rows of K1 (3 hours in each of 3 seeds) are affected, and September
  2024's mean error is only -33 MW. Each chain counts its rows with a null feature, and the audit
  confirmed the cause. A NaN passes the null filter into training, and the code sets it to the
  training mean, which is harmless at this scale. The held weeks of 133 of the 214 chains held 5,187
  filled rows in all. The run of 2026-07-13, which also has missing values, lies in the sealed block
  and is never read.
- **No other input bug showed up in this experiment's real run.** The inputs, the tables, and the
  corrections of the data bugs of experiment 778 (national demand France part 1) (the one-hour-late
  ENTSO-E load in 2023, the station coverage floor, and the gaps in éCO2mix) come from [experiment
  778 (national demand France part
  1)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md).

## What the next experiment should answer

**The next experiment should test whether fixing the knot hold closes K1's gap to the debiased RTE
forecast, and should first test whether more epochs help.** K1's monthly mean error swings by -719
to +901 MW while `GK`'s stays within about ±240 MW, and the audit traced the swing to the monthly
offset knots, which hold the previous month's level. The debiased RTE forecast, which only corrects
its level, scores 817 MW against K1's 854 MW. A Kalman filter on K1's output, K1's recent errors as
an input, or a seasonally aware extrapolation of the knots answers that question; the knot hold is
the lead to test. The cap of 60 epochs bound for 210 of 214 chains, so one arm with a larger cap
should run beside it. The station pre-training control needs its own repeat with three seeds on more
months before anyone acts on it. Experiments 780 (an axial-attention network that reads the last 14
days as a grid) and 781 (a small network that reads the 12 regional forecasts) can use K1's stored
forecasts as their reference, must say whether they compare with the mean of the per-seed MAEs or
with the seed-averaged median, and must carry its interval of about ±82 MW, because K1's 3.5% lead
over `GK` is not resolved.

## Method

The bullets describe K1 and then the differences of the 09:00 UTC twin and the controls.

### Architecture

- **Parts:** K1's weather encoder, date-time encoder, one lag encoder shared by the day lag and the
  week lag with an embedding naming the lag, a mixer, an 8-wide embedding per series read by all
  four parts, a row of monthly offset knots per series, and an output of a mixture of three Gaussian
  components read as 11 quantiles. The classes are imported from the folders of experiments 559
  (three-step schedule for the modular demand network), 560 (lag encoder), 574 (add-ons to the
  lag-encoder network), 591 (lag encoder shared across lags), and 677 (components of the Candidate
  demand network); the input widths change. A row after the newest knot reads that knot, as in K1,
  so the test month holds the level of the last training month.
- **Series:** France and its 12 regions, 13 series in all. Each region is first rescaled to
  ENTSO-E's basis by the trailing ratio of experiment 778 (national demand France part 1), and each
  series' target is standardised as K1 does: the series' mean over the fold's training rows is
  subtracted and the result divided by the series' standard deviation. The lags are scaled the same
  way. Only France is scored here; the regional forecasts are stored for experiment 781 (a small
  network that reads the 12 regional forecasts).
- **Weather encoder inputs:** for each series, the population-weighted ENS mean over the series'
  area of all 8 variables (2 m temperature, 2 m dew point, downward short-wave and long-wave
  radiation, the two 10 m wind components, precipitation, and the 925 hPa temperature), and the
  925 hPa temperature minus the 2 m temperature.
- **Temperature-history inputs to the weather encoder:** French demand responds strongly to
  temperature, and buildings warm and cool over days, so K1 also reads, per series, the
  population-weighted 2 m temperature smoothed exponentially with half-lives of 12 hours, 1.5
  days, and 4 days; the heating degree-hours below 15 °C and the cooling degree-hours above 22 °C
  summed over the 24 hours and the 72 hours before the target hour; the target day's forecast
  minimum and maximum temperature; the change in daily mean temperature from the day before the
  target day to the target day; and the mean short-wave radiation over the 24 hours before the
  target hour. The columns are built from the ensemble mean of the first 24 hours of each earlier
  day's 00:00 UTC ENS run, with a 14-day warm-up, and from the current run after, so every weather
  column comes from one product and every value is known at the origin.
- **Time interpolation:** the weather table of experiment 778 (national demand France part 1)
  interpolates each member's 3-hourly values to half-hours by the series plan's rule for each
  variable, averages the two half-hours of each target hour, and takes the member spread after
  interpolation. No value is held flat across a 3-hour window.
- **Mixer inputs beside the encoders:** the spread across the 51 members of each of the 8
  variables, and the lead time, as K1 feeds its ensemble-spread columns.
- **Date-time inputs:** hour of the French day, day of the week, the 11 French public holidays,
  bridge days, the share of the series' population on school holiday (each region by its own
  zones), days from Christmas, the clock-change state, the height of the sun, day of the year, and
  the Tempo columns known at the origin (the colour of the day before and the red days left in the
  season).
- **Lag inputs:** the 24 hours of demand ending at 06:00 UTC on the day before, and the target day's
  hours 7 days earlier. This experiment builds the day lag itself: each target hour reads the same
  hour on the newest day whose hour ends by the cutoff, so a target day's 24 lags are the 24 hours
  ending at the cutoff. The week lag is that of experiment 778 (national demand France part 1). A
  lag that is missing is set to the training mean and flagged by an input of its own.
- **Origin time:** every ENS value comes from the 00:00 UTC run of two days before the target day
  (leads 47 to 71 hours, or 46 to 70 in summer), and every measured value is from 06:00 UTC on the
  day before or earlier, which the look-ahead test of experiment 778 (national demand France part 1)
  asserts row by row.
- **09:00 UTC twin:** K1 issued at 09:00 UTC on the day before, reading the 00:00 UTC ENS run of
  the day before (leads 23 to 47 hours, or 22 to 46 in summer) and demand to 07:00 UTC. RTE very
  probably uses this run, so in winter the twin is the like-for-like comparison with RTE.
- **Calendar control:** K1 without the day-of-year column. The monthly offset knots, days from
  Christmas, and the sun's height stay, because the knots are how K1 follows a slow change in
  level and the other two carry physics and holidays.
- **Temperature-history control:** K1 without the temperature-history columns, scored on all rows
  and on the coldest tenth of days.
- **925 hPa control:** K1 without three columns, the 925 hPa temperature, the inversion column,
  and the 925 hPa temperature's spread across the members (`temperature_925hpa_spread`, in the
  mixer).
- **Ablation of the daily temperature summary:** four arms vary only the target day's summary
  columns, all from the ENS run that the origin reads. `T-mm` is K1 itself, with the forecast
  minimum and maximum; `T-max` keeps the maximum only; `T-min` keeps the minimum only; `T-mean`
  replaces both with the target day's forecast mean temperature. The arms run at the 08:00 UTC
  origin on the six winter months of the development window (December to February of 2024-25 and
  2025-26) with seeds 0, 1, and 2; `T-mm` reuses K1's own chains. The ablation is exploratory and
  sets no verdict: each arm minus `T-mean` is read through a 95% paired interval from 20,000
  resamples of whole ISO weeks, on the ordinary winter weekdays (Monday to Friday, December to
  February, not a public holiday, a bridge day, or 20 December to 5 January) and on the coldest
  tenth of days that fall in those months, each at all hours and at midday (the four hours starting
  10:00, 11:00, 12:00, and 13:00 UTC).
- **Station pre-training control:** K1's three-step recipe, with a first step that pre-trains on
  station weather from 2015 (the population-weighted temperature and the dew point computed from
  temperature and humidity), then the ENS step with frozen encoders, then the fine-tune. From the
  ENS step on, the weather encoder reads the ENS temperature and dew point on the station scale,
  and the mixer alone reads the other six ENS variables, the inversion column, and the
  temperature-history columns. Every step runs up to 60 epochs with patience 8, as in experiment
  702. The ENS step reads all ENS rows from 15 October 2020, as K1 does, so that the control differs
  from K1 only by the pre-training. Global radiation is left out because the backfill found only 2
  of Auvergne-Rhône-Alpes's 20 stations measuring it on 90% of hours.

### Training regime

- **Recipe:** experiment 710's (training on ensemble forecasts alone) arm `FTh90d`, which trains on
  ENS forecasts alone and matched or beat K1's three-step recipe at NGED's Primaries. With about 5.7
  years of ENS, experiment 707 (whether ERA5 and CAMS pre-training still helps with a long ensemble
  history) found that pre-training on estimates of past weather kept about a third of its benefit at
  the apparent-power Primaries and none at the signed-megawatt Primaries.
- **Step 1** (called `ens` in the logs) trains every weight from scratch on the ENS forecasts from
  15 October 2020 to the fold's training end minus a 3-day embargo: AdamW at learning rate 0.0005,
  batch 16,384, weight decay 0.001, gradient clip 1.0, up to 60 epochs (experiment 710 used 40),
  patience 6. K1 reads about 460,000 training rows in step 1 (462,339 for July 2025, seed 0). K1
  reads all ENS history, not 730 days, because France has no shorter history that would allow a fair
  test; this departs from the advice of experiment 751 (pre-training at 2 grid supply points) to
  retest it first.
- **Step 2** (called `finetune`) fine-tunes every weight at learning rate 0.0002 with a 90-day
  half-life, a 7-day embargo, and half weight on the next 7 days, without K1's synthetic load
  shifts, on about 206,000 rows (206,112 for July 2025, seed 0).
- **Lockdowns:** the three COVID-19 lockdowns are dropped from every training set.
- **Early stopping:** one held week in 12, grouped by valid time. The held weeks' demand still
  reaches neighbouring rows through the lags, which affects only when training stops.
- **Folds and seeds:** a refit on the first day of each of the 24 months from July 2024 to June
  2026, at each origin, seeds 0, 1, and 2. The four controls run on the 4 screen months (2025-07,
  2025-10, 2026-01, and 2026-04) with seed 0. After the verdict, the 08:00 UTC fits were extended to
  the 12 months from July 2023 (36 chains, none failed), which are never scored and give experiment
  781 (a small network that reads the 12 regional forecasts) regional forecasts made without seeing
  their own month.
- **Screen:** the 4 screen months ran first, and K1's interim MAE there was 0.905 times `GK`'s,
  under the advance limit of 1.2, so K1 advanced to the other 20 months.
- **Compute:** the 214 chains of the scored phases used 2.46 GPU-process-hours (screen 0.54, main
  1.29, ablation 0.63), where a GPU-process-hour is one hour of one process using a graphics
  processing unit (GPU). The extension phase (36 chains, none failed) used a further 0.30, so the
  run used 2.77 GPU-process-hours in all. The launcher ran 4 workers in a 16 GB memory cap on 8
  cores with single-threaded matrix libraries. Every fitted network and its loss history is saved.

### Measurement

- **Rows:** the rows of experiment 778 (national demand France part 1) for each origin, every hour
  of every French calendar day in the 24 months where ENTSO-E's actual load and RTE's forecast
  exist: 17,514 hours. Every arm forecasts every row, and the 52,542 K1 rows are the 17,514 rows
  once per seed.
- **Metrics:** the MAE of the median forecast in MW against ENTSO-E's actual load, the mean
  absolute percentage error, the MAE normalised by the mean load, the mean error (actual minus
  forecast), the CRPS over 11 quantiles, and coverage and pinball loss at the 1%, 5%, 95%, and
  99% quantiles, on all rows and on the slices of the series plan.
- **Benchmarks:** `GK` and `G` and their 09:00 UTC twins from experiment 778 (national demand France
  part 1), RTE's day-ahead forecast, the debiased RTE forecast, the same hour last week, and the
  month-by-hour climatology.
- **Intervals:** C1 to C4 at 98.75% (Bonferroni across four) from 20,000 resamples of whole
  calendar months through `studies.bootstrap.bootstrap_difference_at_level`, with each seed of K1
  paired with the same rows of the benchmark and a t interval over the 24 monthly differences. The
  controls and the ablation use 95% intervals from resamples of whole ISO weeks.
- **Verdict rule:** supported when C1's upper bound is below zero; small gain when C1's interval
  contains zero and the plain difference's upper bound is below zero; refuted when the plain
  difference's lower bound is above zero; inconclusive otherwise. The 2% threshold is set by the
  extra work of adopting a neural network, which needs a GPU to train and three steps to refit.
- **Sealed block:** no forecast from 1 July 2026 is scored here.
- **Regional basis:** each region's ratio to ENTSO-E's national load is printed by month (from
  0.036 to 0.159 across the 12 regions and the months, and moving by up to 0.03 within a region).
  The rescaling removes the level difference between the consolidated and real-time regional
  series, but not a difference in their shape within a day.

### Smoke test

**The smoke test on 12 December 2026 ran every stage on the real GPU and the real input files
before the real run, and every stage finished without an error.** It trained each of the nine arms
for one epoch per step on the test month 2025-07 with seed 0, wrote to a scratch folder, and read
validation rows only. No number from it is a result, because a network trained for one epoch
forecasts a nearly flat line.

- **Fits:** all 9 chains exited with code 0 and wrote their forecasts, both fitted networks, and
  their loss histories, in 15 to 20 seconds each and 0.04 GPU-process-hours in all.
- **GPU memory:** the largest chain, the station arm, peaked at 0.39 GB, and K1 at 0.34 GB.
- **Look-ahead check and benchmarks:** every input row passed every rule at both origins, and the
  scorer read all 12 sets of benchmark forecasts from experiment 778 (national demand France part 1)
  without scoring them.
- **Figure fix:** the loss figure left out the three ablation arms because the report gave them no
  colour; the report now colours all 9 arms.
- **Empty figures in smoke mode:** the smoke scorer labels every origin "validation", so the
  report's origin filter keeps no rows and the smoke run draws the error and cold-day figures empty
  without raising an error. The real run is unaffected.

## Files

- **`e00779_settings.py` and `e00779_paths.py`:** the country settings, the arms, the folds, the
  seeds, and the paths of the data folder.
- **`e00779_world.py` and `test_e00779_world.py`:** build the pooled training rows of the 13 series
  from the tables of experiment 778 (national demand France part 1), and test the builder.
- **`e00779_model.py` and `e00779_train.py`:** set K1's input widths and run the training steps,
  with the early stopping on held weeks.
- **`e00779_chain.py`:** fits one chain (one arm, month, and seed), writes the forecasts, the
  fitted networks, and the loss history.
- **`e00779_launch.py` and `e00779_gate.py`:** launch the chains of each phase within the memory
  and GPU limits, write the time log, and check the review markers and script hashes.
- **`e00779_lookahead.py`:** the look-ahead test of every input row, reusing the rules of experiment
  778 (national demand France part 1).
- **`e00779_score.py` and `e00779_report.py`:** score every arm, test the contrasts, print every
  number on this page, and draw the four figures.
- **Read:** the tables and forecasts of experiment 778 (national demand France part 1) under
  `data/ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/`, and the
  network classes of experiments 559 (three-step schedule), 560 (lag encoder), 574 (add-ons to the
  lag-encoder network), 591 (lag encoder shared across lags), and 677 (components of the Candidate
  demand network).
- **Written, under `data/ml-experiments/00779-national-demand-france-part-2-k1-network/`:**
    - `chains/<arm>/<month>/s<seed>/`: the forecasts, both fitted networks, `losses.json`, and
      `summary.json` of each chain;
    - `scores/`: `verdict.json`, `final.json`, `screen.json`, `controls.json`, `ablation.json`,
      `slices.parquet`, `temperature_deciles.parquet`, and `rows.parquet` (one row per scored hour,
      arm, and seed);
    - `figures/`: the four figures on this page;
    - `logs/`: the log of each chain and `time_log.jsonl`, the time of each chain;
    - `lookahead/` and `review/`: the look-ahead counts and the review markers.
- **Extension:** the extension phase, K1 on July 2023 to June 2024 for experiment 781 (a small
  network that reads the 12 regional forecasts), finished with 36 chains and none failed. Its
  forecasts are not scored here.
