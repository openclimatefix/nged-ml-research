---
id: "00778"
slug: national-demand-france-part-1-data-benchmarks-and-gam
title: >-
  Given only what is known at 08:00 UTC on the day before, does a published additive model of French
  demand with a Kalman filter forecast the next day's national demand within 25% of RTE's error?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: finished
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: the 2013 to 2023 backfill of demand and station
  weather, the 2015 to 2023 Tempo and school-holiday calendars, the ECMWF ENS download for France
  (about 40 to 80 GB), the regional and national hourly tables, a positive control, 48 monthly fits
  of a generalised additive model (GAM) with their Kalman filter states (24 folds, 2 origins), the
  forecasts of every benchmark, and the scores, all private. (2) More than one defensible design:
  yes (the GAM's terms, the filter's noise settings, the debiasing window of RTE's forecast, the
  population weights of the ENS cells, the correction of ENS to the stations), so each choice is
  fixed in this plan. (3) Spans code whose callers cannot be named without searching: no; the code
  is new and reads the France study's data folder. A new fit, so the full review tier.
hypothesis: >-
  A GAM of the form that Obst, de Vilmarest, and Goude fitted to French demand, refitted monthly
  and re-weighted daily by a Kalman filter, forecasts the next French calendar day's hourly
  national demand with a mean absolute error (MAE) at most 1.25 times the MAE of RTE's day-ahead
  forecast, when the GAM reads only the ECMWF ENS forecast of two days before and the demand known
  at 08:00 UTC on the day before. The error is measured against ENTSO-E's actual load for France
  over the 24 development months, July 2024 to June 2026.
prediction: >-
  Written before any table is built. P0: the positive control reproduces Obst and co-authors'
  published MAPE (1.39% without the filter, 1.26% with it) within 0.15 percentage points each.
  P1: RTE's day-ahead MAE over all hours of the 24 months is 0.5 to 1.1 GW. P2: the GAM with the
  filter (arm `GK`) has an MAE of 1.10 to 1.40 times RTE's. P3: the filter lowers the GAM's MAE by
  3% to 10% (arm `GK` against the GAM without the filter, arm `G`). P4: the debiased RTE forecast's
  MAE is 3% to 25% below RTE's, because the France study found RTE 0.95 GW above ENTSO-E's load at
  winter midday. P5: the month-by-hour climatology's MAE is 4 to 8 times RTE's.
decision_rule: >-
  Two planned contrasts, each read through a 97.5% interval (Bonferroni across two) from 20,000
  resamples of whole calendar months of target days through
  `studies.bootstrap.bootstrap_difference_at_level`, with a t-test over the 24 monthly differences
  required to agree in sign at the same level. C1 is the per-row loss of `GK` minus 1.25 times the
  per-row loss of RTE's forecast, where a row's loss is its absolute error in MW. C2 is the MAE of
  `GK` minus the MAE of `G`. Supported: C1's upper bound is below zero. Refuted: C1's lower bound
  is above zero. Inconclusive: C1's interval contains zero. C2 is reported and sets no verdict.
  If the positive control misses P0 by more than 0.3 percentage points, the GAM's code is suspect
  and the verdict is invalid until the miss is explained. The 1.25 is the accuracy gate that the
  France study set for its own demand model. A GAM within the gate is a credible bar for the
  networks of experiments 779 to 781; a refuted GAM still serves as their benchmark, and says that
  the published method, without the measured temperature and full previous day the paper had,
  falls well short of RTE.
benchmark: >-
  RTE's day-ahead forecast as published on ENTSO-E; the same forecast with its recent bias removed;
  a same-day-last-week forecast; and a month-by-hour climatology.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the point (median) forecast in MW against ENTSO-E's actual load for France, hourly, with
  the mean absolute percentage error (MAPE) and the MAE normalised by mean load beside it, sliced
  by season, cold days, winter weekdays, public holidays and bridge days, and the evening peak.
verdict: supported
best_arm: >-
  `GK`, the generalised additive model (GAM) with a Kalman filter, issued at 08:00 UTC: mean
  absolute error (MAE) 885 MW against 884 MW for RTE's day-ahead forecast over 17,514 hours; C1
  (`GK`'s error minus 1.25 times RTE's) -219.4 MW, 97.5% interval -290.8 to -142.4 MW. RTE's
  forecast corrected by its own recent error at each hour scores 817 MW.
headline: >-
  The re-implemented GAM with a Kalman filter matches RTE's day-ahead forecast of French national
  demand over 24 months (MAE 885 MW against 884 MW), well inside the gate of 1.25 times RTE's MAE,
  at 08:00 UTC and at 09:00 UTC. RTE's forecast has a stable error at each hour of the day when
  measured against the load that ENTSO-E (the European Network of Transmission System Operators
  for Electricity) publishes, and the GAM's filter learns a correction for each hour from that
  same load. RTE's forecast given a 28-day correction for each hour scores 817 MW, 8%
  below the GAM. The GAM falls behind RTE on cold days, on public holidays, and at the evening peak.
lessons: >-
  A Kalman filter that re-weights a frozen GAM every day removes most of the GAM's level error: the
  GAM alone forecasts 467 MW too low on average, because its time trend is held flat after
  training, and the GAM with the filter only 3 MW too high; the filter lowers the MAE by 13.4%.
  RTE's forecast carries an error at each local hour that is stable across two years when measured
  against ENTSO-E's load, and a forecast trained on ENTSO-E's load does not, so RTE's forecast with
  that error removed is the fairer comparison. The positive control found a bug in the GAM's fit:
  the small stabilising penalty (the ridge) was sized once for all columns, from the average column
  scale, and swamped every smooth curve; sizing the penalty for each column fixed the control before
  any development score was seen. Paired intervals between unlike forecasts on these 24 months have
  half-widths of 55 to 64 MW (about 7% of the MAE) for the GAM with the filter against RTE's
  forecasts, and about 90 MW (10%) for the GAM with the filter against the GAM alone.
take_home_message: >-
  A published statistical forecast of French national demand, given only what is known at 08:00 UTC
  on the day before, is as accurate on average as RTE's own day-ahead forecast over two years
  (average error 885 MW against 884 MW, about 1.8% of demand). The forecast of RTE,
  France's transmission operator, has a stable error at each hour of the day against the load that
  ENTSO-E (the European network of transmission operators) publishes, and the statistical forecast
  learns a correction for each hour from that same load. RTE's forecast with a similar correction
  has an 8% lower error (817 MW). The statistical forecast falls behind RTE's on cold days, on public
  holidays, and at the evening peak, so the neural networks of experiments 779 to 781 are best
  judged against the corrected RTE forecast and on those days as well.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Compare a forecast of French national demand with RTE's forecast after subtracting RTE's mean
    error at each local hour over the previous 28 days (MAE 817 MW at 08:00 UTC), not only with
    RTE's published forecast (884 MW), because that correction alone lowers RTE's error by 7.5%
    and the statistical forecast's error at every hour is within ±60 MW while RTE's is not
    (prediction table and audit findings).
  - >-
    Report the cold-day, public-holiday, and evening-peak slices beside the all-hours MAE for any
    forecast of French national demand; the GAM with a Kalman filter ties RTE overall but scores
    1,489 MW against 1,182 MW on the coldest tenth of days and 1,588 MW against 1,207 MW on public
    holidays (slice table).
  - >-
    Give a GAM refitted monthly a way to follow the level of demand after its training rows end,
    such as a Kalman filter; with its time trend held flat, the GAM alone forecasts 467 MW too low
    on average, and the filter cuts its MAE by 13.4% (contrast C2).
  - >-
    Size a ridge (the small penalty that keeps a regression stable) for each column of the fit
    when columns in megawatts and spline columns between -1 and 1 share one fit; one ridge sized
    from the average column swamped every smooth curve, and the positive control scored 2.79% mean
    absolute percentage error with the bug against 1.55% with the per-column ridge (diagnosis of
    the positive control and the handover note; positive-control section).
  - >-
    Expect paired 95% intervals of about ±55 to 64 MW (7% of the MAE) between a GAM with a Kalman
    filter and RTE's forecasts of hourly French national demand over 24 months, and about ±90 MW
    (10%) between the GAM with and without the filter; set no threshold finer than that (resolution
    paragraph).
---

**We asked how close a published statistical method gets to RTE's forecast of French national
electricity demand for the next day, when the method is given only what a forecaster knows at 08:00
UTC (Coordinated Universal Time) on the day before.** RTE (Réseau de Transport d'Électricité) runs
France's high-voltage electricity network, and we thank RTE for publishing its day-ahead forecast of
each hour's national demand openly. [Obst, de Vilmarest, and Goude
(2020)](https://arxiv.org/abs/2009.06527) built a generalised additive model (GAM) of French demand:
a sum of smooth curves in temperature, time of year, and past demand. A Kalman filter then each day
adjusts how much each curve contributes, to match the latest demand. On their test period, 1
September 2019 to 15 March 2020, the GAM with a Kalman filter (`GK`) had a mean absolute percentage
error (MAPE) of 1.26%, but it read the measured temperature and all of the previous day's demand.

**We re-implemented their method and checked that our code reproduces their published error with
their inputs.** We then gave `GK` what a forecaster has at 08:00 UTC on the day before: the
51-member ensemble weather forecast of the European Centre for Medium-Range Weather Forecasts
(ECMWF) issued two days earlier, and the demand measured up to 06:00 UTC. Each forecast covers the
24 hourly values of the next French calendar day. We scored the forecasts against the actual load
that ENTSO-E (the European Network of Transmission System Operators for Electricity) publishes for
France, on every hour from July 2024 to June 2026.

**On average `GK` matched RTE's forecast: its mean absolute error (MAE) was 885 MW, about 1.8% of
demand, against 884 MW for RTE.** `GK` learns a correction for each hour of the day, updated daily,
from ENTSO-E's load. RTE's own forecast, given a similar correction from its errors over the
previous 28 days, has an 8% lower error (817 against 885 MW). `GK` falls behind RTE's forecast on
cold days, on public holidays, and at the evening peak. The experiment also built the weather,
demand, and calendar tables that experiments 779 to 781 read; those three experiments train neural
networks on the same data, and the [national demand plan page](../national-demand-france-plan.md)
describes the series.

## Verdict

**Supported: `GK` is within 1.25 times RTE's MAE at 08:00 UTC, the pre-registered origin, and the
09:00 UTC forecast agrees.** The origin is the time a forecast is issued. C1 is the per-row
absolute error of `GK` minus 1.25 times RTE's. At 08:00 UTC, C1 is -219.4 MW, with a 97.5%
interval of -290.8 to -142.4 MW from resampling whole calendar months, and a t interval over the
24 monthly differences of -298.7 to -139.4 MW. The forecast issued at 09:00 UTC, which reads the
weather forecast of the day before, gives -243.5 MW (-311.3 to -174.2 MW; t interval -316.9 to
-169.0 MW). C2 (`GK`'s MAE minus that of `G`, the GAM without the filter) is -137.4 MW at 08:00
UTC (-240.4 to -34.4 MW), so the filter lowers the error.

| Forecast | MAE (MW) | MAPE | Mean error, actual minus forecast (MW) |
|---|---|---|---|
| `GK`, GAM with Kalman filter | 885 | 1.76% | -3 |
| `GK`, issued at 09:00 UTC | 861 | 1.71% | -1 |
| `G`, GAM without the filter | 1,023 | 2.08% | +467 |
| RTE's day-ahead forecast | 884 | 1.78% | -44 |
| RTE debiased (mean error of the last 28 days at each hour removed) | 817 | 1.64% | +3 |
| Same hour last week | 3,452 | 6.61% | +58 |
| Month-by-hour climatology | 3,978 | 8.12% | -2,719 |

Every row is scored on the same 17,514 hours, at the 08:00 UTC origin unless the row says
otherwise. A positive mean error means the forecast was too low.

**`GK` ties RTE overall largely because both are measured against ENTSO-E's load, which `GK` also
learns from.** Measured against ENTSO-E's load, RTE's forecast has an error at each local hour that
is stable across the two years of the development window. An audit (described under Checks) found
977 MW and 721 MW at 13:00 local time, one value for each year, and errors of opposite signs, each
615 to 860 MW, at 22:00 and 23:00. `GK`'s mean error at every hour is within ±60 MW, so `GK` beats
RTE at 00:00 to 02:00, at 13:00, and at 22:00 to 23:00, and loses at 07:00 to 11:00 and 16:00 to
19:00. The gap may reflect how ENTSO-E's load and RTE's own consumption series are defined. We
checked only the timing: RTE's forecast fits best unshifted. We have not confirmed the cause, and
we would welcome RTE's view. The debiased RTE forecast removes the same kind of error and still
beats `GK`, by 817 MW against 885 MW.

**`GK` falls behind RTE on cold days, on public holidays, and at the evening peak.**

| Slice | Hours | `GK` MAE (MW) | RTE MAE (MW) | RTE debiased MAE (MW) |
|---|---|---|---|---|
| Coldest tenth of target days | 1,775 | 1,489 | 1,182 | 1,145 |
| Days with a national mean temperature below 3 °C | 887 | 1,861 | 1,312 | 1,328 |
| Public holidays | 527 | 1,588 | 1,207 | 1,111 |
| Evening peak (19:00 local) | 729 | 1,060 | 938 | 938 |
| Bridge days | 192 | 1,232 | 1,214 | 1,214 |
| Winter weekdays | 2,971 | 1,116 | 1,126 | 1,034 |

On the coldest tenth of days `GK` forecasts 482 MW too low on average, against 289 MW for RTE. `GK`
is slightly better than RTE on winter weekdays (1,116 against 1,126 MW) and ties on bridge days (a
day between a public holiday and a weekend). By season, `GK` beats RTE in summer (707 against 742
MW) and autumn (722 against 814 MW), and loses in spring (866 against 854 MW) and winter (1,253
against 1,131 MW).

**Three of the six pre-registered predictions held. P2 and P3 failed in the favourable direction,
and P0 failed in the unfavourable direction.**

| Prediction | Range | Result | Held |
|---|---|---|---|
| P0: positive control, MAPE of `G` and `GK` | 1.39% and 1.26%, ±0.15 points | 1.565% and 1.544% | No |
| P1: RTE's MAE | 0.5 to 1.1 GW | 884 MW | Yes |
| P2: `GK`'s MAE over RTE's | 1.10 to 1.40 | 1.00 | No |
| P3: the filter's gain over `G` | 3% to 10% | 13.4% | No |
| P4: the debiased RTE forecast's gain over RTE | 3% to 25% | 7.5% | Yes |
| P5: climatology's MAE over RTE's | 4 to 8 | 4.50 | Yes |

**The positive control missed the paper by 0.175 and 0.284 points against a tolerance of 0.15
points, and the miss of `GK` sits 0.016 points under the 0.3-point line that would void the
verdict.** The positive control re-runs our code with Obst and co-authors' inputs and the
pre-registered day types, the 7 weekdays: `G` scored 1.565% MAPE against the paper's 1.39%, and `GK`
1.544% against 1.26%. The candidate explanation is the day types. A post hoc run, added after the
pre-registered control missed and setting no verdict, uses the day types of the main forecasts (the
7 weekdays, a public holiday, and a bridge day) and scores 1.368% and 1.192%, inside the tolerance.

**Diagnosing the positive control found a bug in the GAM's fit, which was fixed before any
development score was seen.** Before the fix, the control scored 2.79% (`G`) and 1.92% (`GK`),
figures from the diagnosis of the control. The fit adds a small ridge penalty to keep the
regression stable, and the ridge was one number sized from the average diagonal entry of the
regression's normal equations. The demand columns are in megawatts and the spline columns lie
between -1 and 1, so the demand columns' diagonal entries are about 10^9 times larger, and the one
ridge swamped every smooth curve. A ridge sized from each diagonal entry fixed the fit, and gave
1.549% for `G` (from the experiment's handover note). Two input fixes from the first code review
then moved the control to 1.565%: the demand of a week before now steps back 7 local days rather
than 168 UTC hours, and a gap in the station temperature is carried forward from the last hour
measured rather than interpolated from a later hour.

**The filter state used for target day D holds rows only to the end of day D-2.** A row's inputs
include the day's smoothed minimum and maximum temperature, which are known only once the whole
French day has ended, so the filter cannot update on day D-1 before the 08:00 UTC origin. The
demand of D-1 up to 06:00 UTC reaches the forecast through the day lag, described under Method.

**Paired intervals on these rows have half-widths of 55 to 64 MW (about 7% of `GK`'s MAE) between
`GK` and RTE's forecasts, and about 90 MW (10%) between `G` and `GK`.** At 08:00 UTC the 95%
half-widths are 64.1 MW for `GK` against RTE, 62.1 MW for `GK` against the debiased RTE forecast,
and 89.8 MW for `G` against `GK`; at 09:00 UTC the half-widths are 57.2, 55.0, and 89.0 MW. These
widths show how small a gain experiments 779 to 781 can resolve.

**What the next experiment should answer.** The cold-day, holiday, and evening-peak slices are
where a neural network has most room to improve on `GK`, and the debiased RTE forecast is a
stricter comparison than RTE's published forecast. [Experiment
779](../00779-national-demand-france-part-2-k1-network/result.md) asks whether a neural network
trained on France and its 12 regions beats `GK`.

## Figures

![National demand and three day-ahead forecasts in a winter week and a summer week](weeks.svg)

**The figure draws measured demand, `GK`, RTE's forecast, and the debiased RTE forecast, all issued
at 08:00 UTC, for the week from 12 January 2026 and the week from 7 July 2025.** In the January
week `GK` sits above measured demand on most days. That matches `GK`'s average on days with a
national mean temperature of 5.3 to 11.6 °C, where `GK` is 249 to 328 MW too high; on the coldest
tenth of days `GK` is instead 482 MW too low on average. In the July week the three forecasts lie
close together. Both weeks fall inside the development window, which ends on 30 June 2026.

![Mean absolute error of every forecast by local hour and by month](mae_by_hour_and_month.svg)

**The figure draws the MAE of all six forecasts issued at 08:00 UTC, by local hour (top) and by
month (bottom); `GK` is close to RTE at every hour and in almost every month, and January 2026 is
`GK`'s worst month.** RTE's error rises at 13:00 and at 22:00 to 23:00, the hours of RTE's stable
error. The same-hour-last-week and climatology forecasts are 4 to 5 times worse.

![MAPE of the pre-registered positive control against the paper](positive_control.svg)

**The figure draws the MAPE of `G` and `GK` in the pre-registered positive control beside the
paper's; the control misses by 0.175 points for `G` and 0.284 points for `GK`.** The post hoc run
with calendar day types is not drawn.

## Checks

- **Median forecast minus mean forecast:** not applicable. Every forecast here is one number per
  hour, so there is no spread and no quantile score.
- **Error of the point forecast beside every quantile-score contrast:** not applicable for the same
  reason; every contrast is on the absolute error of the point forecast.
- **Audit triggers that fired:** trigger 1, a failed control (the positive control missed P0);
  trigger 2, a result that contradicts its own prediction (P2 and P3); and trigger 7, a result that
  later experiments build on (experiments 779 to 781). The audit was run by a fresh AI agent (Opus)
  that had not written the code, and re-derived the contrasts from the stored predictions with its
  own code. The audit's verdict was CLEAN, and none of the audit's findings needed a fix:
    - every forecast has the same 17,514 hours at each origin, and the stored sets match the fold
      outputs exactly;
    - the audit's own month-block bootstrap of `GK`'s MAE over RTE's gives a 95% interval of 0.934
      to 1.079 at 08:00 UTC and 0.914 to 1.042 at 09:00 UTC;
    - every record of when an input was known is at or before the cutoff: the newest filter row
      ends 7 to 31 hours before 06:00 UTC, at the end of D-2; the ensemble run is exactly the 00:00
      UTC run of D-2 for the 08:00 UTC origin and of D-1 for 09:00 UTC; and the training ends 3
      days before the month;
    - RTE's forecast is aligned in time: its MAE is lowest unshifted (884 MW, against 1,547 MW
      shifted by -1 hour and 2,041 MW by +1 hour), and RTE's forecast is on ENTSO-E's basis;
    - RTE's stable error at each local hour, and `GK`'s errors within ±60 MW, as the verdict
      section reports;
    - `GK`'s hour-to-hour changes correlate with the measured changes at 0.972, against 0.946 for
      RTE's;
    - `G`'s mean error comes from its time trend held flat after training while mean demand rose
      from 48.6 GW in 2023 to 49.6 GW in 2025, and `G` forecasts too low on average in 23 of the
      24 months;
    - an independent ridge regression with the same cutoffs scored 1,181 MW, and 1,129 MW with a
      correction for each hour;
    - Météo-France's files give each station reading as an instantaneous value at the full hour,
      and our table labels the reading as the hour starting then; the table therefore treats each
      reading as known an hour later than it was, which is conservative.
- **Look-ahead test:** all 701,701 rows of the weather table pass every rule at each origin, and
  `check_gam_frame` passes every scored row of both origins. The test checks that each ensemble
  value comes from the permitted run or an older run, published by the origin (run time plus 9
  hours); that every measured value, the ensemble correction, and the regional rescaling read only
  values from 2 hours before the origin or earlier; and that each GAM row's training rows and
  filter rows end before the cutoff.
- **Lag fallbacks:** the day lag never fell back on a scored row; the week lag fell back to 14
  days on 8 of the 17,514 scored hours at each origin, and the same-hour-last-week benchmark on the
  same 8 hours.
- **Reviews:** two code reviews before the first fit whose numbers are quoted, a review of the
  smoke test, and a review of the fixed code, each by a fresh AI agent that had not written the
  code; the real run checked the review marker and the hashes of its 14 scripts. One review
  finding was rejected and is a caveat: the ensemble correction is also applied to the hours of D-1
  after the cutoff, which are never scored but continue the temperature smoothers at shorter leads.

### Data bugs found and corrected

- **ENTSO-E's actual load for France is stamped one hour late from 21 July to 31 October 2023.** A
  month-by-month comparison with RTE's éCO2mix consolidated consumption (RTE's open data on French
  electricity, finalised months later) found the late stamps: in those months the hourly changes of
  ENTSO-E's load match éCO2mix's 4 to 5 times better one hour later. Our table builder moves the
  load one hour earlier inside the window and sets the two edge days to null; after the correction
  the comparison flags none of 140 months. The window affects training rows only. The correction
  for February and March 2024 that the [France December 2026
  study](../../studies/france-wind-solar-demand-misses-dec-2026.md) found is applied as well. We
  offer the month-by-month comparison to ENTSO-E and RTE.
- **The station coverage floor first left region 24 (Centre-Val de Loire) and France with no
  regional station value in 2016 to 2018.** The table build's output held no station rows for
  those two series in those years; the record of the first build says no more. The floor counted
  the weight of every station in a region, including stations that never report the variable. The
  floor now counts only the stations that report that variable in that year.
- **éCO2mix's consolidated national consumption has gaps in June to September 2015.** The national
  table's validation shows a 2015 ratio of consolidated consumption to ENTSO-E's load of 0.82,
  against 1.004 to 1.029 in the other full years. The missing hours are left as gaps and drop out
  of the positive control's training rows.
- **Centre-Val de Loire's consumption is missing in 2024.** The France December 2026 study had
  already found the gap, and the table build's count of missing hours per region and year confirms
  the gap. The table builder rebuilds the region as éCO2mix's national consumption minus the other
  11 regions for 8,781 hours of 2024.
- **The ensemble dew point at lead 0 has impossible values, down to -144 °C, in 62 runs.** The
  values sit over the Alps around 46.5°N 8°E in some members. Validation of all 2,249 stored runs
  found them. Those cells carry zero population weight, so no regional value is affected, and the
  lowest regional dew point is -19.5 °C. Nothing was changed.
- **Two ensemble runs hold missing values after lead 0:** the run of 2024-09-05 (94 precipitation
  values) and the run of 2026-07-13 (39 short-wave radiation and 221 precipitation values). The
  download's count of missing values found them. The GAM reads only temperature, so no score here
  is affected; experiments 779 to 781 must handle them.
- **The ODRÉ (Open Data Réseaux Énergies) export of national éCO2mix for October 2015 came back
  empty once during the download.** The download raised an error, and a rerun fetched the month.
- **On 2022-05-24 and 2024-02-20 RTE's Tempo file says blue where api-couleur-tempo.fr says
  white.** Tempo is EDF's tariff with red, white, and blue days, whose colours RTE sets. With RTE's
  colours the seasons 2021-22 and 2023-24 have 42 white days, against the 43 of a normal season.
  The calendar download sets both days to white and records them in the lineage note. We have not
  confirmed which source is right, and would welcome RTE's view. The GAM does not read Tempo
  colours.

## Method

### Architecture

- **One GAM per local hour of the French day,** following equation 1 of Obst and co-authors. The
  inputs are a level for each day type and clock-change state (whether France is on summer or
  winter time), the day lag and the week lag of demand (the day lag multiplied by a coefficient
  per day type), and smooth curves of time, time of year, temperature crossed with time, two
  smoothed temperatures, and the smoothed daily minimum and maximum temperature.
- **The smoothed temperatures** are exponential averages: each hour the average keeps 0.95² (or
  0.99²) of its previous value and takes the rest from the new temperature. The squares turn the
  paper's half-hourly factors of 0.95 and 0.99 into hourly factors.
- **The day types** are the 7 weekdays, a French public holiday (11 a year), and a bridge day (a
  Friday after a Thursday holiday or a Monday before a Tuesday holiday).
- **The day lag** is the national demand at 06:00 UTC on the day before (07:00 UTC for the 09:00
  UTC forecast), because the same hour of the day before is not known at the origin. **The week
  lag** is the demand at the same local hour 7 local days before, or 14 local days before where
  that hour is missing.
- **The temperature** is the national population-weighted mean. At forecast time the GAM reads the
  mean of the 51 members of ECMWF's Integrated Forecasting System ensemble (ENS) over 1,117 grid
  cells, each weighted by the population of the communes in the cell, from the 00:00 UTC run of
  two days before the target day (the day before for the 09:00 UTC forecast). The ensemble
  temperature is interpolated from 3-hourly to hourly values and corrected to the stations' level
  by the mean of the ensemble minus the stations at each hour of the day over the 28 days ending 2
  days before the target day. The forecast is spliced onto the measured temperature up to the
  cutoff, 2 hours before the origin, and the smoothed temperatures continue across the splice.
- **The smooth curves** are penalised cubic B-splines (P-splines) with 5 to 20 basis functions
  each, a cyclic basis for the time of year, and tensor products for temperature crossed with time
  and for the daily minimum and maximum. One smoothing parameter shared by every penalty is chosen
  by generalised cross-validation from a grid of 10^-4 to 10^4. A ridge of 10^-8 times each
  diagonal entry of the normal equations fixes the directions the centring leaves unidentified. A
  spline's input is clamped to its training range, so the time trend is held flat after the
  training rows end.
- **`GK`** freezes `G`'s 9 effects and a constant and re-weights them every day with the "Kalman
  Dynamic" filter of Obst and co-authors' Algorithm 1. The state noise is diagonal, each entry 0 or
  a power of two from 2^-30 to 1, chosen by their greedy likelihood search on the training rows.
  The filter updates only on rows whose inputs were all known at the cutoff, so the state for day D
  holds rows to the end of D-2.
- **The output** is one number per hour, a point forecast, so no quantile score is reported.

### Training regime

- **Training data:** every hour from 1 January 2015 to the end of the local day 3 days before the
  test month's first day, without the three COVID-19 lockdowns (17 March to 10 May 2020, 30 October
  to 14 December 2020, and 3 April to 2 May 2021): 79,398 to 96,192 hours per fold. The target is
  ENTSO-E's actual load. The GAM trains on the measured temperature from 240 Météo-France stations,
  as Obst and co-authors' GAM did, and forecasts from the corrected ensemble mean.
- **Folds:** 24 monthly refits for each origin, test months July 2024 to June 2026, 48 fits in all.
  No fit has a seed: the fit is penalised least squares in closed form and the noise search is
  deterministic. No loss curve is plotted, because no fit iterates over epochs.
- **Positive control:** the same code trained from 8 January 2015 to 31 August 2019 (37,970 hours)
  and tested from 1 September 2019 to 15 March 2020 (4,725 hours) against éCO2mix's consolidated
  consumption, with the measured temperature, the same hour of the day before as the day lag, the 7
  weekdays as day types, and the filter updated on the whole of the day before, as in the paper.
- **Compute:** CPU only, at most 4 processes on 8 cores with single-threaded BLAS (Basic Linear
  Algebra Subprograms, the matrix library). The whole real run, from the tables to the report, used
  5.68 CPU-hours by the unit's CPU accounting; the time log holds the phases. The ensemble store is
  57.8 GB on disk.
- **Data sources:**
    - [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) actual total load for France,
      data owner RTE: the target of every score. Actual load is not on ENTSO-E's list of data
      available for free re-use (18 October 2023), so ENTSO-E's general terms apply; as on the
      France December 2026 study page, we credit "ENTSO-E Transparency Platform, data owner RTE".
    - RTE's day-ahead total load forecast on the same platform: [CC BY
      4.0](https://creativecommons.org/licenses/by/4.0/), on ENTSO-E's list of data available for
      free re-use.
    - [éCO2mix national](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/)
      and [regional](https://odre.opendatasoft.com/explore/dataset/eco2mix-regional-cons-def/)
      consolidated consumption, RTE through the ODRÉ (Open Data Réseaux Énergies) portal: [Licence
      Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence).
    - [Météo-France hourly station data](https://meteo.data.gouv.fr/datasets/6569b4473bedf2e7abad3b72):
      Licence Ouverte 2.0.
    - [ECMWF IFS ENS forecasts](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/),
      processed by dynamical.org: CC BY 4.0 and [ECMWF's terms of
      use](https://apps.ecmwf.int/datasets/licences/general/); 2,249 runs at 00:00 UTC from 15
      October 2020, leads 0 to 72 hours, 8 variables.
    - Tempo day colours from [RTE's éCO2mix files](https://www.rte-france.com/eco2mix) (RTE's
      éCO2mix terms of use) and [api-couleur-tempo.fr](https://www.api-couleur-tempo.fr/) (no
      licence stated), and [French school holidays](https://www.data.gouv.fr/datasets/le-calendrier-scolaire)
      (Licence Ouverte 2.0): built for experiments 779 to 781; the GAM reads neither.
    - Commune populations from [geo.api.gouv.fr](https://geo.api.gouv.fr/communes), from the
      [France December 2026 study](../../studies/france-wind-solar-demand-misses-dec-2026.md), for
      the population weights of the ensemble cells; no licence is stated on the API's pages that
      we checked.

### Measurement

- **Rows:** every hour of every French calendar day from July 2024 to June 2026 where ENTSO-E's
  actual load and RTE's forecast both exist and neither was filled: 17,514 hours. Every forecast
  covers every row. The 09:00 UTC forecast is scored on the same hours under the row set
  `france_national_d1_09utc_hourly_2024_07_to_2026_06`. The target hours lie about 14 to 39 hours
  after the origin. No valid time on or after 1 July 2026 is scored.
- **Metrics:** the MAE in MW against ENTSO-E's actual load, the MAPE, the MAE normalised by the
  mean load, and the mean error (actual minus forecast).
- **Benchmarks:** RTE's day-ahead forecast; RTE's forecast minus its mean error at the same local
  hour over the 28 local days ending 2 days before the target day (the debiased RTE forecast); the
  same local hour 7 local days before; and the mean load of the same local month, local hour, and
  weekday or weekend over the fold's training rows. The climatology is computed in the
  experiment's code, because `baseline_forecasters.climatology.ClimatologyForecaster` reads the
  production contracts' frames and the British clock.
- **Intervals:** C1 and C2 at 97.5% (Bonferroni across two) from 20,000 resamples of whole calendar
  months, with a t interval over the 24 monthly mean differences that must agree for a gain. The
  resolution half-widths are paired 95% intervals.
- **Slices:** the four seasons; cold days (a national population-weighted measured mean below 3
  °C); the coldest tenth of target days; winter weekdays (December to February, Monday to Friday,
  not a holiday or bridge day); public holidays; bridge days; the evening peak (19:00 local); and
  the four screen months, one per season (2025-07, 2025-10, 2026-01, and 2026-04), which the
  series uses for quick first rankings. The mean error is also printed by decile of the daily
  national temperature.

## Files

- **`e00778_fetch_backfill.py`:** downloads ENTSO-E's load and RTE's forecast for 2015 to 2022,
  éCO2mix national and regional consumption for 2013 to 2023, and Météo-France station weather
  for 2015 to 2023, and surveys éCO2mix's label shift against ENTSO-E month by month.
- **`e00778_fetch_calendars.py`:** downloads the Tempo colours and the school-holiday calendar for
  2014 to 2024, with the two Tempo overrides.
- **`e00778_fetch_ens.py`:** downloads the ENS runs, one Zarr store per run, and counts NaN values
  and the range of every variable.
- **`e00778_settings.py`:** the country settings (origins, folds, windows, lockdowns, positive
  control) and the readers of each source, with the ENTSO-E one-hour windows.
- **`e00778_ens_interpolation.py` and `test_e00778_interpolation.py`:** interpolate each ENS
  variable from 3-hourly leads to half-hours, and test the rules.
  **`e00778_interpolation_figure.py`** draws the interpolation check.
- **`e00778_tables.py`:** builds the population weights of the ENS cells and the national, regional,
  station, and weather tables, and prints their validation and the lag survey.
- **`e00778_lookahead.py`:** the look-ahead test of the tables, the GAM's scored rows, and the
  benchmarks, reused by experiments 779 to 781.
- **`e00778_gam.py`:** fits `G` and runs the filter of `GK` for each fold and origin, and runs both
  positive controls.
- **`e00778_benchmarks.py`:** the four benchmarks.
- **`e00778_score.py` and `e00778_report.py`:** score every arm on the fixed rows, test the
  contrasts, print every number on this page, and draw the three figures.
- **`e00778_gate.py`:** the review-marker gate and the shared command-line arguments.
- **Read:** the France study's folder, `data/studies/per_study/france_dec_2026_misses/` (ENTSO-E
  and éCO2mix files from 2023 and 2024 on, station data from 2024, the commune table, and the
  2024 to 2026 calendars).
- **Written, under
  `data/ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/`:**
    - `inputs/`: the backfill, the calendars, and the ENS stores, each with a README and a lineage
      note;
    - `tables/`: the national, regional, station, and weather tables for both origins, which
      experiments 779 to 781 read;
    - `fits/`: the fitted GAMs and filter states of every fold and both positive controls;
    - `predictions/`: the forecasts of every arm and benchmark under both row sets;
    - `scores/`: the metrics, the contrasts, and `summary.json`;
    - `figures/`: the three figures on this page;
    - `logs/real_20261212T0234.log`: the real run's log and printed report, and
      `logs/time_log_20261212T0234.csv`, the time of each phase.
