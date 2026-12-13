---
id: "00793"
slug: national-demand-gb-part-1-data-benchmarks-and-gam
title: >-
  Given only what is known at 09:00 UTC on the day before, does a published additive model of
  Great Britain's national demand with a Kalman filter forecast the next day's demand within 25% of
  NESO's day-ahead error?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: finished
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: Elexon's initial national demand outturn (INDO)
  from March 2016, every issue of NESO's National Demand Forecast (NDF) from December 2022, every
  settlement run of Elexon's regional demand (AGV), NESO's historic demand data from 2016, NESO's
  archive of embedded solar and wind forecasts from 2019, the census population of every output
  area, the GSP group outlines, the bank holidays, the ECMWF ENS 925 hPa temperature for Great
  Britain (projected at 34 to 76 GB of transfer and about 6 to 8 GB stored on `/mnt/data`; 72.8 GB
  and 9.6 GB measured), the population weights on the ENS cells and on the ERA5 grid, the national
  and regional hourly tables, 41 monthly fits of a generalised additive model (GAM) with its Kalman
  filter at 09:00 and 12:00 UTC and 20 at 08:00 UTC, the benchmarks' forecasts, and the scores, all
  private. (2) More than one defensible design: yes (the origins, the GAM's terms, the filter's
  noise settings, NESO's debiasing window, the correction of ENS to ERA5, the population weights,
  the settlement-run rules), so each choice is fixed by the series plan and by this page. (3) Spans
  code whose callers cannot be named without searching: no; the code is new and imports the reviewed
  code of experiments 778 and 779 without editing it. A new fit, so the full review tier, with an
  Opus code review before any real run.
hypothesis: >-
  A GAM of the form that Obst, de Vilmarest, and Goude fitted to French demand, with a smooth term
  in short-wave radiation multiplied by NESO's embedded solar capacity added for Great Britain,
  refitted monthly on ERA5 temperature and re-weighted daily by a Kalman filter, forecasts the next
  British calendar day's hourly national demand with a mean absolute error (MAE) at most 1.25 times
  the MAE of NESO's day-ahead National Demand Forecast, when both read only what was published by
  09:00 UTC on the day before. The error is measured against Elexon's initial national demand
  outturn (INDO) over the 41 development months, January 2023 to May 2026.
prediction: >-
  Written before any table is built. P0: the GAM code of this experiment, run with experiment 778's
  French terms on experiment 778's positive-control fold, reproduces 778's stored positive-control
  mean absolute percentage errors (MAPE: 1.565% without the filter, 1.544% with it) to 0.001
  percentage points, as a regression test of the per-country terms. P1: NESO's NDF at 09:00 UTC has
  an hourly MAE of 550 to 800 MW. P2: the GAM with the filter (arm `GK`) has an MAE of 1.05 to 1.30
  times NESO's, so C1 is supported or inconclusive. P3: the filter lowers the GAM's MAE by 5% to 15%
  (`GK` against the GAM without the filter, arm `G`). P4: the debiased NESO forecast's MAE is
  within 3% of NESO's. P5: the month-by-hour climatology's MAE is 3 to 8 times NESO's. A ratio
  outside 1.05 to 1.30 in P2 falsifies the main prediction.
decision_rule: >-
  Two planned contrasts, each read through a 97.5% interval (Bonferroni across two) from 20,000
  resamples of whole calendar months of target days through
  `studies.bootstrap.bootstrap_difference_at_level`, with a t-test over the 41 monthly differences
  that must agree in sign at the same level for a gain. C1 is the per-row absolute error of `GK`
  minus 1.25 times the per-row absolute error of NESO's NDF at 09:00 UTC. C2 is the per-row
  absolute error of `GK` minus that of `G`. Supported: C1's upper bound is below zero and the
  t-test agrees. Refuted: C1's lower bound is above zero. Inconclusive: neither. The verdict is
  C1's; C2 is read by the same rule with a threshold of zero and sets no verdict. If P0 misses by
  more than 0.001 points, the GAM code is suspect and the verdict is invalid until the miss is
  explained. The 1.25 is the gate of experiment 778, so that the French and British GAMs are judged
  alike: a GAM within the gate is a credible bar for the K1 neural network of GB part 2, and a
  refuted GAM still serves as that bar's lower rung.
benchmark: >-
  NESO's National Demand Forecast, the newest issue published by each origin; the same forecast
  with its mean error of the previous 28 days at each local hour removed; the same hour 7 days
  before; and a month-by-hour climatology.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the point (median) forecast in MW against INDO, hourly (each the mean of the hour's two
  half-hours), with the MAPE and the MAE normalised by mean demand beside it, sliced by season, the
  coldest tenth of days, days below 0 °C, winter weekdays, bank holidays, the Christmas period, the
  evening peak (17:00 local time), and the sunniest tenth of summer middays.
verdict: refuted
best_arm: >-
  `GK`, the generalised additive model (GAM) with a Kalman filter, issued at 09:00 UTC: mean
  absolute error (MAE) 870 MW against 650 MW for NESO's day-ahead National Demand Forecast over
  29,925 hours from January 2023 to May 2026, 1.34 times NESO's; C1 (`GK`'s error minus 1.25 times
  NESO's) +58.0 MW, 97.5% interval +12.3 to +105.2 MW.
headline: >-
  The generalised additive model (GAM) with a Kalman filter that matched the day-ahead forecast of
  French national demand by France's transmission operator, RTE, does not come within the limit of
  1.25 times NESO's error for Great Britain: its mean absolute error (MAE) is 870 MW against NESO's
  650 MW (1.34 times) at 09:00 UTC, and NESO's forecast has the lower error in 40 of the 41 months
  and at every hour of the day. The filter lowers the GAM's error by 4.4%. Given the measured (ERA5)
  weather in place of the ensemble forecast, the GAM's error in 2025 falls by only
  29 MW of the 210 MW gap to NESO that year, so the error of the forecast temperature and sunshine
  explains little of the gap. The gap is about 250 MW at
  night as well as about 200 MW at midday, and widest on bank holidays and over Christmas.
lessons: >-
  A GAM recipe that ties the operator's forecast in France falls 34% behind NESO's in Great Britain.
  The night-time gap of about 250 MW, with no sunshine to forecast, points at an input the GAM lacks
  rather than at the solar term: national demand as NESO measures it excludes the output of the wind
  and solar farms inside the distribution networks, and the GAM has no term for embedded wind. That
  explanation is untested by any fit, though a post hoc check, using an estimate NESO publishes
  afterwards, finds the GAM's night-time errors track the estimate of embedded wind output. The
  Kalman filter's gain is small here (4.4%, against 13.4% in France), perhaps because the GAM alone
  is already almost unbiased overall (mean error -35 MW); the explanation that the filter helps
  little because the GAM is already unbiased is untested too. A spline in an input that is almost
  always zero at some hours (sunshine at night) is barely identified, and a tiny forecast value
  there moved the GAM's forecast by up to 15 GW: hold such an input at exactly zero below a physical
  floor, and check the GAM against the GAM with a filter hour by hour, because the filter masked a 9
  to 15 GW error in the GAM alone.
take_home_message: >-
  A published statistical method, with a sunshine term added for Great Britain, forecasts the
  national electricity demand of Great Britain, given only what is known at 09:00 UTC on the day
  before, with a 34% larger average error than NESO's own day-ahead forecast (870 MW against 650 MW,
  about 3.3% and 2.5% of mean demand), so it fails the limit of 1.25 times NESO's error that the
  same method met in France. Perfect forecasts of temperature and sunshine would remove only a small
  part of the gap, and the forecast is behind NESO's at night as well as at midday, which suggests
  the method lacks an input NESO uses; the wind farms inside the distribution networks, which lower
  the demand NESO measures, are the first suspect. The forecast is the baseline that the neural
  networks of the next experiments in the series must beat.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Judge a forecast of Great Britain's national demand against NESO's day-ahead forecast at the
    same origin (MAE 650 MW at 09:00 UTC, 619 MW at 12:00 UTC over January 2023 to May 2026), not
    against France's transmission operator, RTE; the GAM recipe that tied RTE is 1.34 times NESO's
    error (verdict).
  - >-
    Test an embedded wind term (NESO's embedded wind capacity times a wind-speed forecast) first
    for a GB national demand forecast, because a post hoc check ties embedded wind output to the
    night-time error; the GAM's gap to NESO is about 250 MW at night, where the solar term
    contributes nothing, and measured temperature and short-wave radiation close only 29 MW of the
    210 MW gap in 2025 (MAE by hour figure; ERA5 check).
  - >-
    Set a spline input to exactly zero below a physical floor (1 W/m² of short-wave radiation here)
    when the input is almost always zero at some hours; without the floor, the interpolated night
    radiation of about 0.01 W/m² in the ensemble weather forecast (ENS) moved the GAM's forecast by
    9 to 15 GW at local midnight to 02:00 (data bugs: the night-hour solar spline).
  - >-
    Guard every GAM fold on the mean absolute gap between the GAM and the GAM with a Kalman filter
    at each local hour, not only on the filtered forecast's range; the filter masked a 9 to 15 GW
    error in the GAM alone at three night hours of a trial run on one month (smoke fold) (data
    bugs).
  - >-
    Report bank holidays and the Christmas period beside the all-hours MAE for any GB national
    demand forecast; the GAM with a filter scores 1,251 MW against NESO's 805 MW on bank holidays and
    1,670 MW against 805 MW over Christmas (slice table).
---

**We asked how close a published statistical method gets to the day-ahead forecast of national
electricity demand in Great Britain (GB) that the National Energy System Operator (NESO) publishes,
when the method is given only what a forecaster knows at 09:00 UTC on the day before.** National
demand is the power drawn from the transmission network each hour; it excludes the output of the
wind and solar farms connected inside the distribution networks, which lowers it. [Obst, de
Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527) built a generalised additive model
(GAM) of French demand: a sum of smooth curves in temperature, time of year, and past demand, which
a Kalman filter re-weights each day to follow the latest demand. [Experiment 778 (France: data,
benchmarks, GAM)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)
re-implemented that model and found it as accurate as the forecast of RTE, France's transmission
system operator. This experiment reuses experiment 778's code with one British change: a smooth
curve in sunshine multiplied by the solar capacity inside the distribution networks. [De Vilmarest,
Browell, Fasiolo, Goude, and Wintenberger (2024)](https://arxiv.org/abs/2301.10090) applied
adaptive GAMs of the same family to the net load (demand minus the output of the wind and solar
farms inside the distribution networks) of the 14 regions of Great Britain, which are the grid
supply point (GSP) groups.

**We gave the GAM the ensemble weather forecast (ENS) of the European Centre for Medium-Range
Weather Forecasts (ECMWF) and the demand published by 09:00 UTC, and scored its forecast of each
hour of the next day against Elexon's initial national demand outturn (INDO).** The ENS is the mean
of 51 runs of the weather model from slightly different starting states, and INDO is the first
measurement of national demand that Elexon publishes. The scored period is every hour from January
2023 to May 2026, 29,925 hours. The GAM is refitted each month on past demand and past measured
weather, up to a week before the month starts. The measured weather is ERA5, ECMWF's reconstruction
of past weather from observations.

**The GAM with the filter has a mean absolute error (MAE) of 870 MW, about 3.3% of mean demand,
against 650 MW (2.5%) for NESO's forecast: 1.34 times NESO's error, more than the limit of 1.25
times NESO's error, a limit the same method met in France.** NESO's forecast is better in 40 of the
41 months and at every hour of the day. The filter lowers the GAM's error by only 4.4%. Given the
measured weather in place of the forecast, the GAM's error in 2025 falls by only 29 MW, against a
gap to NESO of 210 MW that year, so the error of the forecast temperature and sunshine explains
little of the gap. The gap is about 250 MW at night, when there is no sunshine to forecast. The
suspect is the output of wind farms inside the distribution networks, which national demand
excludes and the GAM has no term for. A post hoc check, using an estimate NESO publishes
afterwards, supports this suspicion, but no fit has tested it.

**The experiment also built the demand, weather, and capacity tables that GB parts 2 to 4 read.**
GB parts 2 to 4 are the next three experiments in the [GB national demand
series](../national-demand-gb-plan.md). We thank NESO and Elexon for publishing the data this
experiment rests on.

## Verdict

**Refuted: the GAM with the Kalman filter (`GK`) is more than 1.25 times NESO's MAE at 09:00 UTC,
the pre-registered origin.** C1 is the per-row absolute error of `GK` minus 1.25 times the absolute
error of NESO's National Demand Forecast (NDF). Over the 29,925 scored hours, C1 is +58.0 MW. Its
97.5% interval is +12.3 to +105.2 MW, from 20,000 resamples of whole calendar months. An interval
from a t-test over the 41 monthly differences is +8.4 to +106.4 MW. The lower bound is above zero,
which is the pre-registered rule for "refuted". Both sensitivity analyses agree: resampling months
within each season gives +15.7 to +99.2 MW, and resampling moving blocks of 3 months gives +7.9 to
+115.0 MW.

**The margin of the refutation is thin, and rests partly on the Christmas period, which the GAM
has no day type for (post hoc).** The audit's exclusions, chosen after the result and so setting
no verdict, give C1 = +44.1 MW (+1.3 to +88.2 MW) without 24 December to 1 January, and +32.1 MW
(-7.6 to +69.2 MW) without the Christmas period, the bank holidays, and the three flagged months.
With a limit of 1.30 times NESO's error on all rows, C1 would be +25.5 MW (-22.8 to +73.0 MW). The
pre-registered rule covers all rows, so the verdict stays "refuted".

**The filter lowers the GAM's error, by 40 MW (4.4%).** C2 is the per-row absolute error of `GK`
minus that of the GAM without the filter (`G`): -40.0 MW, 97.5% interval -55.4 to -24.8 MW, with
the t interval (-56.6 to -24.3 MW) agreeing. C2 is read with a threshold of zero, so the filter's
gain is supported, but it sets no verdict.

**NESO's forecast has the lowest MAE of the six forecasts at 09:00 UTC.** The mean error is
forecast minus actual, so a negative value means the forecast is too low. The mean absolute
percentage error (MAPE) divides each hour's absolute error by that hour's demand.

| Forecast at 09:00 UTC | MAE (MW) | MAPE (%) | Mean error (MW) |
|---|---:|---:|---:|
| NESO's NDF | 650 | 2.54 | +2 |
| NESO's NDF minus its recent error at each hour | 656 | 2.56 | -3 |
| `GK`, the GAM with the Kalman filter | 870 | 3.43 | -36 |
| `G`, the GAM alone | 910 | 3.57 | -35 |
| Same hour 7 days before | 2,103 | 8.10 | +21 |
| Month-by-hour climatology | 2,934 | 12.00 | +2,592 |

Four of the six predictions were in range. P2 (`GK` at 1.34 times NESO's error, against a
predicted 1.05 to 1.30) falsifies the main prediction, and P3 also missed.

| Prediction | Range | Result | In range |
|---|---|---:|---|
| P0: the per-country GAM code on experiment 778's positive control (MAPE, `G` and `GK`) | 1.565% and 1.544%, ±0.001 points | 1.5655% and 1.5439% | Yes |
| P1: NESO's hourly MAE | 550 to 800 MW | 650 MW | Yes |
| P2: `GK`'s MAE over NESO's | 1.05 to 1.30 | 1.34 | No |
| P3: the filter's gain over `G` | 5% to 15% | 4.4% | No |
| P4: the debiased NESO forecast against NESO | within 3% | +1.0% | Yes |
| P5: climatology's MAE over NESO's | 3 to 8 | 4.5 | Yes |

**NESO's forecast has no error at each hour that a 28-day trailing correction removes: the debiased
forecast scores 656 MW, 1.0% worse than NESO's 650 MW.** The debiased NESO forecast subtracts NESO's
mean error at each local hour over the previous 28 days. Unlike RTE's forecast in France, where the
same correction helped ([experiment
778](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)), NESO's forecast
gains nothing from it.

**The other two origins agree.** At 12:00 UTC, `GK` scores 883 MW against NESO's 619 MW (1.43
times) and `G` 935 MW. At 08:00 UTC, on the April to September months only, `GK` scores 838 MW and
`G` 881 MW; on the 14,620 hours that NESO's 08:45 local issue covers, NESO scores 622 MW (1.35
times, `GK` against NESO on those hours). On the 09:00 UTC rows, NESO's newest issue by 09:30 UTC
has an MAE of 646 MW, against 650 MW for its issue by 09:00 UTC.

**Perfect temperature and short-wave radiation close only a small part of the gap.** The check
`GK-era5` gives the GAM the measured ERA5 weather on the target days in place of the ensemble
forecast, a deliberate look-ahead that bounds the weather forecast's share of the error. Over the
8,760 hours of 2025, `GK` scores 904 MW on the ensemble forecast and 875 MW on ERA5, against NESO's
694 MW: the error of the forecast temperature and short-wave radiation that the GAM reads accounts
for 29 MW of the 210 MW gap to NESO in 2025.

**`GK` falls furthest behind NESO on bank holidays and over Christmas, and is behind at every
hour.** Slices of the 09:00 UTC rows (MAE in MW):

| Slice | Hours | `GK` | `G` | NESO | Debiased NESO |
|---|---:|---:|---:|---:|---:|
| All hours | 29,925 | 870 | 910 | 650 | 656 |
| Winter (December to February) | 7,919 | 930 | 961 | 667 | 677 |
| Spring | 8,828 | 891 | 925 | 737 | 742 |
| Summer | 6,623 | 764 | 806 | 555 | 560 |
| Autumn | 6,555 | 877 | 934 | 606 | 612 |
| Coldest tenth of days | 3,024 | 855 | 928 | 703 | 702 |
| Days below 0 °C | 264 | 829 | 814 | 483 | 477 |
| Winter weekdays | 5,447 | 903 | 927 | 671 | 681 |
| Evening peak (17:00 local) | 1,247 | 970 | 1,053 | 741 | 759 |
| Bank holidays | 720 | 1,251 | 1,294 | 805 | 844 |
| Christmas period | 671 | 1,670 | 1,720 | 805 | 835 |
| Sunniest tenth of summer middays | 84 | 804 | 749 | 745 | 646 |

**On these 41 months, two closely related forecasts can be told apart when their MAEs differ by
about 14 MW.** The half-width of the paired 95% interval is 14 MW for `GK` against `G`.

## Figures

![Mean absolute error by month of GK, G, and NESO's day-ahead forecast](monthly_mae.svg)

**The figure draws the MAE of `GK`, `G`, and NESO's forecast, issued at 09:00 UTC, in each of the
41 months; NESO's forecast is better in every month but February 2025 (`GK` 754 MW, NESO 801 MW).**
`GK`'s worst months are October 2025 (1,287 MW), March 2026 (1,118 MW), and December 2024
(1,117 MW).

![Mean absolute error by local hour of GK, G, and NESO's day-ahead forecast](mae_by_hour.svg)

**The figure draws the MAE of the same three forecasts by local hour; `GK` is about 250 MW behind
NESO at night (639 to 647 MW against 388 to 415 MW at local hours 00 to 05) and about 200 MW behind
at midday (1,232 MW against 1,022 MW at 13:00).** The filter's gain is largest in the evening:
`G` scores 986 MW and `GK` 864 MW at 18:00.

![Actual demand, GK, and NESO's forecast in a winter week and a summer week](example_weeks.svg)

**The figure draws the actual demand, `GK`, and NESO's forecast, issued at 09:00 UTC, for the week
from Monday 13 January 2025 and the week from Monday 14 July 2025.** In the January week both
forecasts follow demand closely. In the July week `GK` is about 1 to 4 GW too low on the afternoons
of 16 to 18 July, while NESO's forecast follows demand.

## Checks

- **Median forecast minus mean forecast:** not applicable. Every forecast here is one number per
  hour, so there is no spread and no quantile score.
- **Error of the point forecast beside every quantile-score contrast:** not applicable for the same
  reason; both contrasts are on the absolute error of the point forecast.
- **Audit triggers that fired:** trigger 2 of the `ml-experiment` skill, the rule that a result
  contradicting its own predictions (P2 and P3) gets an audit. A fresh AI reviewer re-derived the
  scored rows from the raw downloads with its own code and reproduced every headline number, C1 and
  C2 included. The reviewer found NESO's forecast a fair benchmark: every issue used was published
  before the origin, and NESO's forecast tracks INDO rather than the settlement demand. The
  reviewer found no look-ahead in any of the rules listed under "Look-ahead rules", over all 29,925
  rows. The reviewer's findings and their triage:
    - **The mean-error sign was stated backwards:** accepted; the note under the verdict table now
      says forecast minus actual.
    - **The refutation's margin is thin and rests partly on Christmas:** accepted; stated under the
      verdict as post hoc.
    - **The ERA5 check measures only the two weather inputs the GAM reads:** accepted; the claims are
      scoped to temperature and short-wave radiation. In a post hoc look-ahead diagnostic, NESO's
      after-the-fact estimate of embedded wind output explains half the variance (R² 0.50) of the
      night-time error of `G`, with its mean for each month and hour removed, against 0.03 for
      NESO's error.
    - **September 2024:** accepted; the results are in the bullet below, and the frozen archive
      capacity is in the data-bugs list.
    - **Scotland's bank holidays are not coded, and the clamp caps the solar effect at the training
      maximum on 424 daylight rows:** accepted as known limits; neither changes a number.
- **Months and hours with a large error:** at 09:00 UTC, 10 of the 984 fold-hours have an MAE above
  2,000 MW for `G` or `GK`, all at local hours 10 to 14, in three months. The fold-hours are the
  cells of one monthly fold and one local hour. The 12:00 UTC origin flags the same months (9 of 984
  fold-hours); the 08:00 UTC origin, whose April to September folds hold neither October nor March,
  flags September 2024 only (4 of 480 fold-hours); and the `GK-era5` check flags none.
    - **September 2024:** (here, bias and error are actual minus forecast, so positive means the
      forecast is too low) `G` forecasts too low at midday by 1,754 MW on average (`GK` by 1,390
      MW), and the midday mean error is positive on 25 of the 30 days. The ensemble forecast's
      midday short-wave radiation at UTC hours 9 to 13 is not biased that month (338.8 W/m² against
      ERA5's 336.0 W/m²), so a bias in the forecast radiation does not explain the month. The audit
      found no problem in INDO that month (INDO minus the settlement demand is +3.8 MW). NESO's
      archive capacity steps up by 794 MW on 18 September 2024, but `G`'s midday error is positive
      before and after the step. In the audit's refits of the fold, ERA5 weather lowers `G`'s midday
      bias from +1,697 to +1,625 MW, and NESO's restated capacity (a deliberate look-ahead) to
      +1,435 MW, so the capacity series explains about 15% of the month's midday bias. NESO also
      forecast too low that month at local hours 07 to 09, and the largest errors fall on days with
      little embedded wind.
    - **October 2025:** no persistent bias (`G` +354 MW at midday), but daily midday errors swing
      between about -3 and +5 GW, and the filter makes midday worse (`GK` above `G` at local hours
      11 to 14).
    - **March 2026:** `G` forecasts too high at midday by 1,147 MW on average (`GK` by 680 MW), with
      daily swings of about ±4 GW; the ensemble's midday radiation is not biased (338.0 against
      338.8 W/m²).
- **Agreement of the GAM with and without the filter:** the largest mean absolute gap between `G`
  and `GK` over any fold-hour is 1,241 MW at 09:00 UTC, 1,291 MW at 12:00 UTC, 1,209 MW at 08:00
  UTC, and 1,304 MW in the `GK-era5` check, all under the 5,000 MW guard.
- **The solar input's floor and clamp on the 09:00 UTC test rows:** the floor (below) set 4,795 of
  the 29,925 rows to zero, 8 of them at local hours 08 to 15 (0.08% of those hours' rows). The
  clamp held 424 rows at their hour's training range, all at local hours 05 to 20, and none at an
  hour whose training solar is constant, so none changed a forecast.
- **Look-ahead test:** `check_gam_frame` passes every scored row at each origin, and every row of
  the benchmarks passes the benchmark rules. Each rule is listed under "Look-ahead rules" below.
- **P0 ran after the development folds and the scoring.** The positive control is a precondition of
  the verdict, and it ran on the reviewed code (the same script hashes as the folds) after the folds
  and the scoring had finished, rather than before them. The later order did not affect this check,
  which passed.
- **The real weather tables match the smoke copies.** The smoke copies are the tables built for the
  trial run on one month. The ERA5 table is identical. The ensemble
  correction and the day-ahead ensemble table differ only from 11 January to 6 February 2024,
  because the smoke folder's ensemble runs started in January 2024 and its trailing correction
  window was therefore short.
- **Reviews:** an AI code review and a review of the fixed code before every run whose numbers
  are quoted, re-done after each edit, and a review of the smoke test, each by a fresh AI agent
  that had not written the code. The real run checked the three review markers against the hashes
  of the experiment's 14 top-level scripts, and `fits/RUN_FINGERPRINT.txt` records the hash. The
  post-run report script `post/e00793_report.py` had a separate review of its own, which passed.

### Data bugs found and corrected

- **NESO's embedded forecast archive writes `Forecast_Datetime` in London local time**, while its
  other time columns are UTC. A probe of 2025 found it: the 12:12 issue's first half-hour ended at
  11:30 UTC in July and at 12:30 UTC in January, and 30 March 2025 had no 01:12 issue. The reader
  converts the issue times to UTC and, on every read, checks the convention in every calendar year
  up to May 2026 (the archive changed in June 2026; see below).
  A local time in the hour that the March clock change skips is read as one hour later.
- **The production ENS table has no run for 3 January 2024.** The code review found it as a 2-day
  step in `ens_commit_times.parquet`. Before the fix, the 24 hours of 4 January 2024 had no
  day-ahead ENS value, and the GAM held the last value flat through them, which touched the
  forecasts for 5 and 6 January 2024. `ens_day_ahead` now reads the run two UTC days before for an
  hour with no run one day before (leads 48 to 71 hours), flags the hour `day_ahead_fallback`, and
  prints the hours that read the fallback when the table is built.
- **Elexon's INDO lacks 990 of its 188,976 half-hours from 1 March 2016 to 10 December 2026**,
  spread over 42 local days. The fetched file has no row for those half-hours, and no row holds a
  null INDO value. Most gaps are one day or part of a day: 17 June 2016 (47 half-hours), 25 and 26
  September 2016, 1 and 2 June 2017, 9 and 10 November 2018, 16 and 17 February 2021, and 10 and
  11 March 2021, among others. From 9 to 12 January 2019 about half the half-hours of each day are
  missing, scattered through the day. Only two gaps fall in the development window, one half-hour
  each, on 17 July 2023 and 29 December 2023. The data-validation pass found the gaps. The code
  handles them as follows:
    - An hour enters the national table only when both of its half-hours have INDO, so a missing
      half-hour removes its hour.
    - An hour with no INDO has no training row and no scored row, so no forecast is scored against
      a missing target.
    - The day lag falls back to an earlier hour, up to 6 hours before the cutoff, and flags the
      fallback. The week lag, in the GAM and in the last-week benchmark, falls back from 7 days to
      14 and flags it.
    - A training row whose lag is still missing is dropped. A test hour whose lag is still missing
      stops its fold with "test hours lack a feature". No fold in the development window meets
      that case.
- **NESO's historic demand file for 2023 writes its dates with a two-digit year**, as `29-Oct-23`,
  while the 2016 to 2022 files write `01-JAN-2016` and the files from 2024 on write `2025-01-01`.
  The first version of the file reader tried the four-digit-year format first, without strict
  matching, and read `29-Oct-23` as the year 23, so all 17,520 half-hours of 2023 got dates 2,000
  years early. The smoke run found the bug: the national table stopped with "4 repeated half-hours
  in historic demand", because the misdated 29 and 30 October share a clock time at the autumn clock
  change. Without that coincidence, 2023 would have dropped out of the table silently. The reader
  now tries each two-digit-year format before its four-digit form, and both NESO readers refuse any
  date before 2001 or after the year after the current year.
- **NESO changed its embedded forecast archive in mid-June 2026, inside the sealed block.** The
  sealed block is the months from June 2026 onwards, which no script reads without the flag
  `--sealed`. From
  2019 to 12 June 2026, each issue came out at about 12 minutes past the hour and carried 624
  half-hours, and with `Forecast_Datetime` read as London local time the first half-hour ended 17
  minutes after the issue. From 13 June 2026 the issues come out at about 55 minutes past the hour
  and carry about 646 half-hours, and read the same way, the first half-hour ends 95 minutes after
  the issue from June to October 2026 and 30 minutes after it from November 2026. The 95-minute
  gap would be 35 minutes if `Forecast_Datetime` were now UTC, so the archive's clock convention is
  uncertain from the change. The whole-folder code review found the change by running the reader on
  the real archive: the clock check, which compares summer and winter gaps per year, failed on
  2026. The reader now runs the clock check only on issues before 1 June 2026, the start of the
  sealed block; every decision time of the development window falls before then. The 60,169
  issues before 1 June 2026 read exactly as before. An issue from 1 June 2026 on takes the later of
  its two possible times, London local converted to UTC or the text read as UTC, so a forecaster
  never reads an issue before it was published. The sealed block's convention needs a check of its
  own before the sealed run.
- **NESO's embedded solar capacity also steps down at the June 2026 archive change, by about
  1.26 GW (about 5%).** An old-format issue states a capacity that rises by about 6.5 MW a day across
  its 14 days, for example from 23,307 to 23,385 MW on 12 June 2026, and the reader takes the largest
  value, the one projected about 13 days ahead. A new-format issue states one flat value: 22,126 MW
  from 12 to 14 June 2026, then 23,301 MW in July. The second whole-folder code review found the
  step. The step falls in the sealed block only, so no development forecast reads it; the sealed
  block's convention check has to cover the capacity as well as the clock.
- **The production ENS table has no total cloud cover for the 599 runs of 1 April 2024 to 20
  November 2025.** In those init-time partitions the `total_cloud_cover_atmosphere` column is
  absent; every other column is present in all 2,249 partitions. The boundary matches ECMWF's open
  data: ECMWF added total cloud cover for the ENS members on Thursday 20 November 2025, from that
  day's 12:00 UTC run, so the first 00:00 UTC run with it is 21 November 2025 ([ECMWF forum
  announcement](https://forum.ecmwf.int/t/new-parameters-coming-to-ecmwf-open-data/14218)). The
  full ENS reduction found the gap: it stopped on the run of 1 April 2024 when it selected the
  column. The reduction now gives a run whose files lack the column NaN cloud-cover columns and a
  per-run flag `missing_tcc`, refuses a run that lacks any other variable, and records the runs in
  `tables/ens_hourly/lineage.json`. The GAM and the benchmarks read no cloud cover, so the gap
  changes no result of this experiment; a later experiment that reads cloud cover has to mask or
  drop it across those 599 runs.
- **One ENS member has one missing precipitation value.** In the production ENS table, member 35 of
  the run of 5 September 2024 (00:00 UTC) has no `precipitation_surface` value for 12:00 UTC on 7
  September 2024. A survey of all 2,249 runs found no other missing value in any variable. The full
  ENS reduction found the gap: it stopped on that run. The reduction now drops a member that holds a
  missing value from every variable of that run, the 925 hPa temperature included, before it takes
  the ensemble mean and spread, so that run's mean and spread use 50 members. The per-run column
  `dropped_members` and `tables/ens_hourly/lineage.json` record the drop, and a run with more than 5
  such members stops the reduction. This is a working decision, for the maintainer's review on
  Monday 14 December 2026.
- **ERA5's hourly solar radiation holds tiny negative values.** The ERA5 chunk of July to December
  2016 for surface solar radiation downwards reaches -1.9 J/m² in an hour (about -0.0005 W/m²);
  ERA5 stores the radiation accumulated over each hour, and turning it into hourly totals leaves
  values a hair below zero. The fetch's plausibility check found the values: it refused the chunk,
  because its floor was 0. The check now accepts values down to -10 J/m², and the build sets every
  negative grid-cell value to 0 before it takes the population-weighted mean, leaving every other
  value unchanged. `lineage.json` beside the ERA5 table records the count of grid-cell hours set
  to 0 and the minimum before the clip. This is a working decision, for the maintainer's review on
  Monday 14 December 2026.
- **NESO's archive of embedded capacity holds the solar capacity flat at 13,100 MW from July 2019
  to about June 2023, while NESO's restated capacity rises from 12.85 to 15.9 GW.** The GAM's
  solar input reads the archive from July 2019 and the restated capacity before, so the input's
  scale drifts within the training rows: the archive's share of the restated capacity falls from
  1.02 in 2019 to 0.84 in April 2023, then sits at 0.90 to 0.97 in the test years. The audit found
  it by comparing the two series. Reading the restated capacity would be a look-ahead, so the
  experiment leaves the archive in place as a modelling limitation; in the audit's refit of
  September 2024 the restated capacity lowered `G`'s midday bias by about 15%.
- **Elexon's initial transmission system demand outturn (ITSDO) has 28 null half-hours from 9 to 12
  January 2019.** The experiment reads INDO only, so the nulls touch no table.
- **Dynamical's store stopped updating from 3 to 16 November 2026.** The 15 runs of 3 to 17
  November were committed together at 15:08 UTC on 17 November. The commit-time table records the
  late commits, so the origins on those days read the previous run that was committed in time.
- **The GAM's solar curve produced forecasts of about 1e13 MW at night hours whose training sunshine
  was all zero.** At local hour 23 in April every training value of the solar input is exactly 0, so
  the curve's linear direction was left free, and the ensemble forecast's interpolated value of
  0.001 to 0.01 there sent the April 2025 smoke forecast of `G` to about 1e13 MW. The scorer's smoke
  run found it. The GAM now holds each hour's forecast solar input inside the range of that hour's
  training rows (a working decision of 2026-12-13, made after the April 2025 smoke folds, for the
  maintainer's review on Monday 14 December 2026). The clamp changes the forecast only at an hour
  whose training solar input is constant, because experiment 778's spline basis already clips a
  varying input to the same range.
- **The ensemble forecast's short-wave radiation is slightly above zero at night where ERA5 is zero,
  and the GAM's solar curve is barely identified at twilight hours.** In March 2025 the interpolated
  ensemble radiation is about 0.01 W/m² at local midnight to 02:00 on 29 days, where ERA5 is exactly
  0, and ERA5's own twilight values spread those hours' training inputs over a range of a few
  hundredths. On the March 2025 smoke fold, `G` missed by 9 to 15 GW at those hours, while `GK` and
  the same fold on ERA5 weather missed by under 1.1 GW. A second smoke run, on March, found it, by
  comparing the fold with its ERA5 check. The GAM now sets the solar input to zero wherever the
  short-wave radiation is below 1 W/m², in training and forecast rows alike, and each fold stops if
  the mean absolute gap between `G` and `GK` exceeds 5 GW at any local hour (a post hoc working
  decision of 2026-12-13, with the threshold chosen after the March fold, for the maintainer's
  review on Monday 14 December 2026). The decision and its effects are under "Decisions and working
  decisions".

## What the next experiment should answer

**A candidate next experiment would ask whether an embedded wind term closes the night-time gap.**
The gap to NESO is about 250 MW at night, where the solar term is zero, and perfect weather closes
only 29 MW of it, so better forecasts of temperature and sunshine would not close it. National
demand excludes the output of the wind farms inside the distribution networks, and NESO publishes
their capacity beside the solar capacity this experiment already reads. A post hoc check (using an
estimate NESO publishes afterwards) found that the estimate of embedded wind output explains half
the variance of the GAM's night-time error, against almost none of NESO's error. A smooth in that
capacity times the ensemble's 100 m wind speed needs only one new input, the wind speed. A gap that
survives an embedded wind term would point instead at the GAM's form: one fit per hour with one
shared smoothing parameter, and no interaction between the day type and the time of year, which the
bank-holiday and Christmas slices suggest.

## Method

### What is forecast and when

- **Target:** national demand (ND) as NESO measures it in real time, published by Elexon as the
  initial national demand outturn (INDO). INDO is never revised, so the target carries no
  information that a forecaster at the origin lacked.
- **Rows:** one row per local hour of each British calendar day, each the mean of the hour's two
  half-hours, so a day holds 24 rows, or 23 and 25 on the days the clocks change. A row is scored
  where both half-hours exist in INDO and in NESO's forecast at the 09:00 UTC origin.
- **Origins:** 09:00 UTC on the day before (the headline, every arm); 12:00 UTC on the day before
  (the GAM and the benchmarks, a second row-set id); and 08:00 UTC on the day before (the GAM only,
  for comparison with France's headline origin, on the April to September months of the
  development window only). At 08:00 UTC NESO's forecast is reported in a side table on the rows
  it covers, which are summer-time days only, because NESO publishes its day-ahead issue at 08:45
  local time.
- **Development window:** the 41 months from January 2023 to May 2026, one fold per month. The
  months from June 2026 onwards are sealed, and every script refuses them without `--sealed`.
- **Training cutoffs:** a fold's demand targets end at 00:00 UTC 3 days before its first day; every
  row fed by ERA5 ends 7 days before its first day; the ENS correction reads ERA5 valid at least 8
  days before each target day; NESO's debiasing window ends 2 days before each target day.

### Arms and benchmarks

- **`GK`:** the GAM with the Kalman filter. One GAM per local hour, with the terms of experiment 778
  (day type by clock state, the day lag by day type, the week lag, and smooths in the time trend,
  the time of year, the trend by temperature, two smoothed temperatures, and the smoothed daily
  minimum and maximum) plus a smooth in hourly short-wave radiation times NESO's embedded solar
  capacity in GW. The day types are the 7 days of the week and a bank holiday of England and Wales.
  The GAM trains on the population-weighted ERA5 temperature and short-wave radiation of Great
  Britain from 1 April 2016, and forecasts from the ECMWF ENS ensemble mean corrected to ERA5's
  level at each UTC hour.
- **`G`:** the same GAM without the filter.
- **`GK-era5`:** a check, not an arm. `GK` given ERA5 in place of ENS on the target days, which
  bounds how much of the GAM's error comes from the weather forecast. The check runs on the 12
  months of 2025 at 09:00 UTC.
- **NESO's NDF:** for each half-hour, the newest issue published by the origin that covers the
  half-hour, averaged to hours. NESO's issues cover different stretches of time, so a target day
  usually combines the 08:45 local issue with an earlier issue for the hours before 05:00. A
  sensitivity row scores every 09:00 UTC forecast against NESO's newest issue by 09:30 UTC.
- **Debiased NESO:** the NDF minus its mean error (forecast minus INDO) at the same local hour over
  the 28 local days ending 2 days before the target day.
- **Last week:** INDO at the same local hour 7 local days before, else 14.
- **Climatology:** the mean INDO of the same month, local hour, and weekday or weekend over the
  fold's training rows.
- **Regional benchmarks:** the last week and the climatology of each GSP group, scored on the first
  settlement run (SF), on the third reconciliation run (R3) where it exists, and on the rows whose
  estimated share is under 5%.

### Architecture and training regime of the headline arm `GK`

- **GAM form:** one GAM per local hour of the day, re-implemented by [experiment
  778](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md) from equation 1 of
  Obst, de Vilmarest, and Goude, and imported unchanged from that experiment's folder.
- **Smooth terms:** penalised regression splines fitted with NumPy and SciPy: cubic B-splines with a
  second-difference penalty, a cyclic basis for the time of year, and tensor products for the trend
  by temperature and for the daily minimum and maximum temperature.
- **Smoothing:** one smoothing parameter shared by every penalty, chosen by generalised
  cross-validation from a fixed grid, with each penalty scaled to the size of its block of the
  normal equations.
- **Spline range:** each spline's input is clipped to its training range, so the time trend is
  held flat after the training rows end, and the solar term is held at its training range at the
  hours where the training solar input never varies (the clamp in the data-bugs list).
- **Kalman filter:** the "Kalman Dynamic" filter of the paper's Algorithm 1 on 11 frozen,
  normalised effects (a bias, the 3 parametric blocks, and the 7 smooths), with a diagonal
  state-noise covariance chosen by the paper's greedy likelihood search over 0 and the powers of two
  from 2^-30 to 1.
- **Filter state:** the state for target day D holds the rows whose inputs were all known by D's
  measured cutoff, which is the end of each row's local day, because the daily minimum and maximum
  read the whole day.
- **Output:** a point forecast in MW for each local hour of the target day; the experiment makes no
  probabilistic forecast.
- **Training rows:** INDO from 1 April 2016 to the fold's demand cutoff (00:00 UTC 3 days before
  the fold's first day), excluding the three lockdowns from 23 March to 4 July 2020, 5 November to 2
  December 2020, and 6 January to 12 April 2021.
- **Training weather:** population-weighted ERA5 temperature and short-wave radiation for Great
  Britain up to 7 days before the fold's first day, then the corrected ENS mean of the run one UTC
  day before each hour; never a forecast that looks ahead of its hour.
- **Refits:** one fit per month and origin (41 months at 09:00 UTC, 41 at 12:00 UTC, and 20 at
  08:00 UTC), plus the 12 months of the `GK-era5` check; the GAM fit is closed-form for each grid
  value of the smoothing parameter, so there is no seed, no epoch, and no loss curve to plot.
- **Other arms:** `G` is the same fit without the filter, and `GK-era5` differs from `GK` only in
  reading ERA5 for every target hour.

### Contrasts and verdict mapping

| Contrast | Difference | Threshold | Reads the verdict |
|---|---|---|---|
| C1 | `GK` minus 1.25 times NESO's NDF, 09:00 UTC | 1.25 times NESO | Yes |
| C2 | `GK` minus `G`, 09:00 UTC | Zero | No |

C1 and C2 are read through 97.5% intervals over 20,000 month resamples, with a t-test over the 41
monthly differences. Supported: the upper bound is below zero and the t-test agrees. Refuted: the
lower bound is above zero. Inconclusive: neither. Two sensitivity analyses are reported beside each
contrast and change no verdict: resampling months within each season, and resampling moving blocks
of 3 consecutive months. The page prints the paired 95% interval half-widths of every unlike pair,
for GB parts 2 to 4.

### Predictions

| Prediction | Range |
|---|---|
| P0: the per-country GAM code on experiment 778's positive control | 1.565% and 1.544% MAPE, ±0.001 points |
| P1: NESO's NDF at 09:00 UTC, hourly MAE | 550 to 800 MW |
| P2: `GK`'s MAE over NESO's | 1.05 to 1.30 |
| P3: the filter's gain over `G` | 5% to 15% |
| P4: the debiased NESO forecast against NESO | within 3% |
| P5: climatology's MAE over NESO's | 3 to 8 |

### Look-ahead rules, each asserted row by row by a test

- **INDO:** each lag's `publish_time` is at or before the origin.
- **NESO's NDF:** each issue's `publish_time` is at or before the origin.
- **NESO's embedded capacity:** each issue's forecast time, converted from London local time to
  UTC, is at or before the origin. NESO writes `Forecast_Datetime` in local time, unlike its other
  time columns, and the reader checks that convention on every read.
- **ENS:** each run read was committed to Dynamical's store by the origin, else the previous run is
  read; each run is at or before the origin's permitted run. Only 88 of the production table's
  2,249 runs have a commit time in Dynamical's history (16 September to 12 December 2026). Every
  older run, including every run of the development window, is assumed committed 9 hours after
  its initialisation. The assumption may favour the forecasts: 73 of the 88 runs with a commit time
  arrived 8.2 to 8.7 hours after initialisation, but the 15 runs of 3 to 17 November 2026 were
  committed together on 17 November after the store stopped updating. A run's commit time is the
  first "Update at" commit after the "Expand dataset" commit that added the run. An independent
  check of the store confirmed that rule: on every day with a run, the day's 00:00 UTC run is the
  newest run at the day's first "Update at" commit (08:15 to 08:40 UTC). The 2 m temperature, the
  925 hPa temperature, and the short-wave radiation over Great Britain are already complete at that
  commit, and later commits on the same day do not change them. The same check found the runs of 3
  to 17 November first readable at 15:08 UTC on 17 November.
- **Regional inputs:** each value comes from a settlement run published (2 days after its
  `flow_run_date`) before the origin; regional training targets from a run published before the
  fold's training cutoff.
- **ERA5:** each value in a training row is valid at least 7 days before the fold's first day, and
  each value in the ENS correction at least 8 days before the target day's local midnight.
- **Declared exceptions:** the fixed group shares of 1 January 2020 from PV_Live (Sheffield Solar's
  estimate of GB solar output), and NESO's capacity as stated today in its historic demand data,
  read only for rows before the first issue of NESO's embedded forecast archive.

### Standing practices

The experiment follows the `ml-experiment` skill's standing practices, with the five departures of
the series plan (no `substation_zero` cleaning or D15 and D18 cut, no avoidable-curtailment cost, a
winter week and a summer week in place of the 14-day plot, no synthetic-world gallery, no load-shift
scenarios). The GAM is closed-form with a likelihood search, so no loss curve is drawn. Every fit is
saved, the code passes `ty check` with no suppression, and each phase checks its review marker.

### Compute

- **Transfer and storage:** the 925 hPa temperature took about 72.8 GB of transfer and 9.6 GB of
  storage over its 2,249 runs, summed from the three fetch logs. ERA5 over Great Britain from
  January 2016 to November 2026 took 44 requests to the Climate Data Store, and the other sources
  under 5 GB.
- **GAM fits:** 10.3 CPU-hours over 114 folds, as systemd measured each run: 3.66 at 09:00 UTC,
  3.60 at 12:00 UTC, 1.82 at 08:00 UTC, and 1.20 for the `GK-era5` check, run as 8 single-threaded
  workers on cores 0 to 7.
- **Benchmarks:** 0.17 CPU-hours, as systemd measured the run; the tables, the scoring, and P0 took
  a few CPU-minutes more.
- **ENS reduction:** at most about 1 CPU-hour, from 6 workers over about 10 minutes of wall time in
  three runs; the timing files do not record the workers' CPU time.
- **Total:** about 11.5 CPU-hours for the real runs, plus the smoke runs, which were not timed
  separately; no GPU was used.

### Data sources and licences

- **Elexon's INDO and NDF:** Elexon's [BMRS data
  licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/),
  with the attribution "Contains BMRS data © Elexon Limited copyright and database right [year]."
- **Elexon's AGV:** the [open settlement data page](https://elexon.co.uk/data/open-settlement-data)
  states no licence, only that the data is provided "to download and use as part of ad hoc
  analysis".
- **Scotland's output areas:** National Records of Scotland's usual residents and
  population-weighted centroids of the 2022 census, under the Open Government Licence v3.0, from
  the [2022 census geography products](https://www.nrscotland.gov.uk/publications/2022-census-geography-products)
  page.
- **NESO's historic demand data and embedded solar and wind forecasts:** NESO's [historic demand
  data](https://www.neso.energy/data-portal/historic-demand-data) and [embedded wind and solar
  forecasts](https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts), under the [NESO
  Open Data Licence v1.0](https://www.neso.energy/data-portal/neso-open-licence), with the
  attribution "Supported by National Energy System Operator Open Data."
- **GSP group outlines:** NESO's GeoJSON of the 14 distribution licence areas, from the NESO data
  portal, under the same NESO Open Data Licence.
- **England and Wales's output areas:** the Office for National Statistics' Census 2021 usual
  residents by output area, from [Nomis](https://www.nomisweb.co.uk/sources/census_2021), and its
  population-weighted output-area centroids, under the Open Government Licence v3.0.
- **Bank holidays:** GOV.UK's [bank holidays](https://www.gov.uk/bank-holidays.json) feed for
  England and Wales, under the Open Government Licence v3.0.
- **ERA5:** the Copernicus Climate Change Service's
  [ERA5 hourly data on single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels),
  under CC-BY-4.0, with the Copernicus attribution recorded in the download's lineage note.
- **ECMWF ENS 925 hPa temperature:** Dynamical's
  [copy of the ECMWF IFS ENS](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/),
  under CC-BY-4.0, with the attribution "ECMWF IFS ENS forecast data processed by dynamical.org
  from ECMWF Open Data."

### Known limits

The audit found three limits of the design that change no published number:

- The GAM has no day type for the days between Christmas and New Year, which count as ordinary
  weekdays; `GK`'s daily MAE reaches 3.2 to 3.7 GW on 30 and 31 December 2024 and on 24 and 25
  December 2025, against NESO's 0.6 to 0.8 GW.
- The bank holidays are those of England and Wales; Scotland's different bank holidays are not
  coded.
- On 424 daylight test rows at 09:00 UTC the forecast solar input exceeds its hour's training
  maximum, because embedded solar capacity keeps growing, so the solar effect is capped there.

The code review's remaining minor findings are left in place, each failing loudly or changing a
forecast only slightly:

- The tables `national_hourly` and `regional_hourly` hold values of the sealed months (June to
  December 2026) on disk, because their builders filter only on the first day. The three
  `regional_last_week_<origin>` tables do not: their target days end on the last development day.
  No development forecast reads a sealed row: each GAM fold's training rows stop at its target
  cutoff and its update rows at the fold's last day, the smoothers run forward in time, and each
  benchmark filters to its fold month, with lags, debiasing, and climatology bounded by the origin
  or the cutoff.
- A smoke run reads three tables from the experiment's real `tables/` folder, read-only:
  `population_h3.parquet`, `population_era5.parquet`, and `ens_commit_times.parquet`. Earlier steps
  built them, and no smoke run writes outside its own folder.
- At 08:00 UTC the scorer scores `last_week` and `climatology` on every row of the headline row set,
  but the benchmark rules for `last_week_publish_time` and `climatology_train_end` run only on rows
  with NESO's 08:00 UTC forecast. Both values are safe by construction on the other rows, which the
  assertion does not cover.
- The review gate hashes only this folder's `.py` files. An edit to an imported module of experiment
  778 or under `studies/` would not void a marker.
- The 925 hPa fetch must finish before the ENS step, because the hourly ENS table reads each run's
  925 hPa store and a run whose store is absent is written without `temperature_925hpa`.
- An 08:00 UTC fold whose run fell back to the run 3 days before would need leads up to 95 hours,
  and the hourly ENS table holds leads 0 to 71 hours, so the fold would refuse with "test hours
  lack a feature". Two missing runs in a row at 09:00 or 12:00 UTC would do the same. No April to
  September day of the current data has two missing runs in a row.
- The `debiased` benchmark cross-joins every local date and hour from NESO's first forecast with
  every NDF error of the same local hour before it filters. With that restriction the benchmarks'
  smoke run peaked at 4.88 GB, and the real run uses a 12 GB limit.
- The weather smoothers and the daily minimum and maximum temperatures advance over the rows that
  have an INDO value, so a gap in INDO on a target day changes that day's weather features slightly.
  The longest gaps, of about 2 days, all fall in the training years from 2016 to 2021.
- Nothing in the code asserts that INDO starts by April 2016, because a later start would shorten
  the GAM's training rows without an error. The data-validation pass checks it instead: the
  fetched INDO starts on 1 March 2016.

### Decisions and working decisions

**The ML experiment manager approved the CPU line, the departures under "Standing practices", and
the ERA5 fetch.** The experiment fetches its own ERA5 with experiment 789's ERA5 downloader,
adapted. The ERA5 fetch starts in January 2016 rather than January 2022, because the GAM trains
from April 2016 on ERA5. The working decisions listed for the maintainer's review on Monday 14
December 2026 are the 12:00 UTC origin defined only in the GB settings, the 2016 to 2018 GAM
training rows that read the capacity in NESO's historic demand data, and the regional estimated
share taken from experiment 773's flags of hours whose regional demand is mostly estimated (missing
before December 2021). The deferred items are school holidays, the Met Office's station
temperatures (the MIDAS archive), NESO's Demand Flexibility Service (DFS) utilisation report, the
regional day-lag ratio, a live capture of NDF issues as they are published (the NDF live capture),
and a cross-check of the GSP group locations.

**The GAM holds each hour's forecast short-wave input inside the range its training rows span, a
working decision made on 2026-12-13 after the April 2025 smoke folds, not a pre-registered
design.** The working decision awaits the maintainer's review on Monday 14 December
2026. The GAM's solar effect
`f7` is a spline in `solar` fitted separately for each local hour. At local hour 23 in April every
training value of `solar` is exactly 0, so the spline's linear direction is unpenalised and the
data cannot fix it. The ENS forecast interpolates `solar` to 0.001 and 0.01 at that hour on 20
and 26 April 2025, and the smoke forecast of `G` reached about 1e13 MW. `e00793_gam.py` now clamps
`solar` in the filter's update rows and the test rows to the training rows' minimum and maximum for
the same local hour, and logs and stores the number of clamped rows per fold and local hour. In
the eight smoke folds the clamp also caps about 45 daylight test hours per origin at the training
maximum, because embedded solar capacity grows from year to year. Those daylight clamps leave the
forecast unchanged: experiment 778's `margin_basis` already clips a spline input that varies in
training to the same range, and the smoke forecasts at those hours moved by at most 4e-12 MW
(`compare_clamp_r7_r8.txt` in the smoke folder). The clamp changes the forecast only at an hour
whose training `solar` is constant, which the saved predictions flag in `solar_constant_hour`
beside the unclamped input `solar_unclamped`. The real runs' clamp counts are in the Checks list.
Each fold also refuses a `G` or `GK` forecast outside 5 to
80 GW.

**The GAM sets `solar` to 0 wherever the hour's short-wave radiation is below 1 W/m², a post hoc
working decision made on 2026-12-13 after the March 2025 smoke fold.** The working decision awaits
the maintainer's review on Monday 14 December 2026. ENS's interpolated short-wave radiation is about
0.01 W/m² at local midnight to 02:00 on 29 days of March 2025, where ERA5 is exactly 0. ERA5's own
twilight values leave those hours' training `solar` spread over a range of a few hundredths, where
the `f7` spline is barely identified. On the March smoke fold, `G` missed by 9 to 15 GW at those
hours, while `GK` and the same fold on ERA5 weather missed by under 1.1 GW. The floor applies to the
training, update, and test rows alike, before the clamp, and the saved predictions flag each floored
row in `solar_floored`. The 1 W/m² threshold was chosen after seeing the March fold. Each fold also
refuses a local hour where the mean absolute gap between `G` and `GK` exceeds 5 GW, a check on the
pipeline rather than on forecast skill.

**The floor zeroes only twilight hours in the 09:00 UTC smoke folds of 2025, a post hoc table.**
Every floored row is, by construction, between 0 and 1 W/m², against a midday value of about 100
to 800 W/m². At local hours 09 to 15 the floor zeroes no row in any fold, and at hour 08 one
January test row. The rows it zeroes sit at the winter dawn and dusk hours (07 and 16 to 20) and
the summer night and early-morning hours (22 to 05). Each fold holds about 3,000 training rows per
local hour, and the floor zeroes 4.3% of the training rows at hours 06 to 18. Against the same
January, April, and July folds without the floor, the forecasts of `G` and `GK` at hours 08 to 15
change by at most 0.005 MW at all three origins. At the 08:00 UTC origin, hours 01 to 03
moved by 290–450 MW mean absolute, and the mean absolute error of `G` there fell from 700–740 MW
to 580–610 MW. On the March 2025 fold, the error of `G` at hours 00 to 02 is now 515–610 MW,
against 580–670 MW on ERA5 weather. Counts of floored rows per local hour (hours with
none omitted; the smoke folds at 09:00 UTC):

| Local hour | Training rows (Jan / Mar / Mar ERA5 / Apr / Jul) | Update rows | Test rows |
|---:|---|---|---|
| 00 | 0 / 4 / 0 / 4 / 3 | 0 / 32 / 0 / 3 / 9 | 0 / 29 / 0 / 2 / 6 |
| 01 | 0 / 4 / 0 / 4 / 4 | 0 / 32 / 0 / 8 / 13 | 0 / 29 / 0 / 7 / 13 |
| 02 | 0 / 4 / 0 / 4 / 4 | 0 / 32 / 0 / 8 / 13 | 0 / 29 / 0 / 7 / 13 |
| 03 | 313 / 313 / 313 / 317 / 342 | 0 / 10 / 0 / 8 / 32 | 0 / 10 / 0 / 7 / 29 |
| 04 | 743 / 743 / 743 / 747 / 791 | 0 / 11 / 0 / 2 / 34 | 0 / 11 / 0 / 0 / 31 |
| 05 | 321 / 321 / 321 / 329 / 344 | 0 / 11 / 9 / 4 / 0 | 0 / 11 / 9 / 2 / 0 |
| 06 | 291 / 291 / 294 / 300 / 301 | 0 / 8 / 7 / 1 / 0 | 0 / 8 / 4 / 0 / 0 |
| 07 | 412 / 429 / 429 / 429 / 429 | 32 / 0 / 0 / 0 / 0 | 29 / 0 / 0 / 0 / 0 |
| 08 | 0 / 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 / 0 |
| 16 | 522 / 539 / 539 / 539 / 539 | 23 / 0 / 0 / 0 / 0 | 20 / 0 / 0 / 0 / 0 |
| 17 | 156 / 178 / 177 / 177 / 177 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| 18 | 270 / 270 / 270 / 287 / 287 | 12 / 8 / 17 / 0 / 0 | 12 / 8 / 17 / 0 / 0 |
| 19 | 112 / 112 / 112 / 112 / 112 | 12 / 8 / 0 / 0 / 0 | 12 / 8 / 0 / 0 / 0 |
| 20 | 312 / 312 / 312 / 312 / 332 | 12 / 8 / 1 / 5 / 0 | 12 / 8 / 1 / 5 / 0 |
| 21 | 499 / 499 / 499 / 499 / 531 | 0 / 1 / 0 / 0 / 0 | 0 / 1 / 0 / 0 / 0 |
| 22 | 455 / 455 / 455 / 455 / 488 | 0 / 1 / 0 / 2 / 34 | 0 / 1 / 0 / 2 / 31 |
| 23 | 0 / 0 / 0 / 0 / 4 | 0 / 1 / 0 / 2 / 9 | 0 / 1 / 0 / 2 / 6 |

## Files

The scripts live in `ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/`, and
import experiment 778's GAM, filter, and smoothers from
`ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/` ([experiment
778](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)). The data paths are
relative to `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/`, the
private data folder, which is never committed.

- **`e00793_settings.py`:** the experiment's constants: the development and sealed months, the
  origins, the cutoffs, the lockdown dates, the GSP groups, and the ENS variables.
- **`e00793_fetch.py`:** downloads the public inputs other than weather into `inputs/`, one
  checkpointed file per chunk, with a `README.md` and a `lineage.json` per product: Elexon's INDO and
  every NDF issue, Elexon's Aggregated GSP Group Take (AGV) settlement runs, NESO's historic demand
  data and embedded solar and wind forecasts, the bank holidays, and the geography (census output
  areas with population and centroid, and NESO's GeoJSON of the 14 GSP groups).
- **`e00793_sources.py`:** reads those inputs into tidy hourly frames, and holds the functions that
  decide which NDF issue or settlement run a forecaster could read at an origin.
- **`e00793_era5.py`:** downloads ERA5 temperature and short-wave radiation over Great Britain from
  the Climate Data Store into `BULK_DATA_DIR/<experiment folder name>/era5/`, clips the negative
  radiation to zero, and builds the population-weighted hourly series of Great Britain and each GSP
  group (`inputs/era5/era5_population_weighted.parquet`, with its `README.md`, `lineage.json`, and
  `validation.json`).
- **`e00793_population.py`:** builds the population weights of the 14 GSP groups and of Great
  Britain on the H3 cells (Uber's hexagonal grid) of the ENS table (`tables/population_h3.parquet`)
  and on the ERA5 grid (`tables/population_era5.parquet`).
- **`e00793_ens.py`:** reduces each run of the production ENS table to hourly population-weighted
  means of Great Britain and of each GSP group (`tables/ens_hourly/`, one file per run).
- **`e00793_dynamical.py`:** records when Dynamical committed each ENS run to its store
  (`tables/ens_commit_times.parquet`), and downloads the 925 hPa temperature.
- **`e00793_tables.py`:** builds the hourly target and calendar tables
  (`tables/national_hourly.parquet`, `tables/regional_hourly.parquet`, and
  `tables/calendar_daily.parquet`), the ERA5 national table (`tables/era5_national.parquet`), the
  ENS correction to ERA5 (`tables/ens_correction.parquet` and `tables/ens_day_ahead.parquet`), the
  run each origin read (`tables/origins_<origin>.parquet`), and NESO's NDF at each origin
  (`tables/ndf_<origin>.parquet`).
- **`e00793_lookahead.py`:** the row-by-row look-ahead checks that every table and fit frame passes.
- **`e00793_benchmarks.py`:** writes the last-week, climatology, and debiased NESO benchmarks,
  national and regional, to `benchmarks/`.
- **`e00793_gam.py`:** fits `G` and `GK` for each fold, runs prediction P0, applies the solar floor
  and clamp and the two guards, and writes `fits/<origin>_<month>.parquet` and `.pkl` per fold and
  `fits/gam_<origin>.parquet` per origin, with `fits/RUN_FINGERPRINT.txt`.
- **`e00793_score.py`:** scores every arm and benchmark on the shared rows and writes the metrics,
  slices, contrasts with their intervals, regional scores, and NESO's 08:00 UTC side table to
  `scores/`.
- **`e00793_gate.py`:** checks the review markers in `review/` against the hash of the top-level
  scripts before each phase, and refuses any month from June 2026 onwards without `--sealed`.
- **`test_e00793_rules.py`:** the experiment's tests of the look-ahead rules, the floor, the clamp,
  the guards, and the resume rule.
- **`post/e00793_report.py`:** post-run analysis, reviewed separately in the light tier: prints the
  flagged months, the midday biases, the MAE by hour and month, the floor and clamp counts, and the
  CPU-hours to `logs/report.txt`, and draws the three figures on this page.
- **`inputs/`:** the downloaded sources, one folder per product (`elexon_demand_outturn`,
  `elexon_ndf`, `elexon_agv_all_runs`, `neso_historic_demand`, `neso_embedded`, `calendar`,
  `geography`, and `era5`), each with its `README.md` and `lineage.json`; written by `e00793_fetch.py`
  and `e00793_era5.py`, read by `e00793_tables.py`.
- **`tables/`:** the hourly tables every later step reads: INDO, the regional targets, the
  calendar, the ERA5 and ENS weather with the correction, the origins' ENS runs, NESO's NDF at each
  origin, and the population weights; columns `time` (UTC hour start), `local_date`, `local_hour`,
  and `summer_time` on every hourly table.
- **`benchmarks/`:** the national and regional benchmark forecasts per origin
  (`national_<origin>.parquet`, `regional_<origin>.parquet`), read by the scorer.
- **`fits/`:** per fold, the saved frame (`<origin>_<month>.parquet`) and the fitted GAM and filter
  state (`.pkl`); per origin, the combined test rows (`gam_<origin>.parquet` and
  `gam_09utc_era5_check.parquet`) with columns `g`, `gk`, `target`, `solar`, `solar_floored`,
  `solar_unclamped`, `solar_clamped`, `solar_constant_hour`, and the provenance columns the
  look-ahead checks read; and `RUN_FINGERPRINT.txt`.
- **`scores/`:** the metrics, slices, contrasts with their intervals, regional scores, and NESO's
  08:00 UTC side table.
- **The bulk stores:** the ENS 925 hPa temperature (one Zarr store per run, written by
  `e00793_dynamical.py`, read by `e00793_ens.py`) and the raw ERA5 chunks, under
  `BULK_DATA_DIR/<experiment folder name>/ens_t925/` and `.../era5/`, outside the experiment's data
  folder; `BULK_DATA_DIR` defaults to `/mnt/data/nged-ml-research`.
- **`logs/`:** the run logs, the per-origin error summaries (`origin_errors_<origin>.txt` and
  `.parquet`), the timing files, and `report.txt`.
- **`review/`:** the review markers and the download reviews.
