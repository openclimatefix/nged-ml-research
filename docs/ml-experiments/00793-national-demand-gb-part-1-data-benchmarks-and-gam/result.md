---
id: "00793"
slug: national-demand-gb-part-1-data-benchmarks-and-gam
title: >-
  Given only what is known at 09:00 UTC on the day before, does a published additive model of
  Great Britain's national demand with a Kalman filter forecast the next day's demand within 25% of
  NESO's day-ahead error?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: Elexon's initial national demand outturn
  (INDO) from March 2016, every issue of NESO's National Demand Forecast (NDF) from mid-2021,
  every settlement run of Elexon's regional demand (AGV), NESO's historic demand data from 2001,
  NESO's archive of embedded solar and wind forecasts from 2019, the census population of every
  output area, the GSP group outlines, the bank holidays, the ECMWF ENS 925 hPa temperature for
  Great Britain (34 to 76 GB of transfer, about 6 to 8 GB stored on `/mnt/data`), the population
  weights on the ENS cells and on the ERA5 grid, the national and regional hourly tables, 41
  monthly fits of a generalised additive model (GAM) with its Kalman filter at each of 3 origins,
  the benchmarks' forecasts, and the scores, all private. (2) More than one defensible design: yes
  (the origins, the GAM's terms, the filter's noise settings, NESO's debiasing window, the
  correction of ENS to ERA5, the population weights, the settlement-run rules), so each choice is
  fixed by the series plan and by this page. (3) Spans code whose callers cannot be named without
  searching: no; the code is new and imports the reviewed code of experiments 778 and 779 without
  editing it. A new fit, so the full review tier, with an Opus code review before any real run.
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
---

**This page is the plan of GB part 1 of the [GB national demand series](../national-demand-gb-plan.md),
written before any table is built.** We ask how close a published statistical method gets to the
day-ahead forecast of Great Britain's national electricity demand that the National Energy System
Operator (NESO) publishes, when the method is given only what a forecaster knows at 09:00 UTC on the
day before. [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527) built a
generalised additive model (GAM) of French demand: a sum of smooth curves in temperature, time of
year, and past demand, which a Kalman filter re-weights each day to follow the latest demand. [De
Vilmarest, Browell, Fasiolo, Goude, and Wintenberger (2024)](https://arxiv.org/abs/2301.10090)
applied adaptive GAMs of the same family to the net load of Great Britain's 14 regions. [Experiment
778 (France: data, benchmarks, GAM)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)
re-implemented the French model, and this experiment reuses that code with one British change: a
smooth term in sunshine multiplied by the solar capacity inside the distribution networks, because
that solar output lowers national demand at midday by up to 16 GW.

**GB part 1 also builds every table that GB parts 2 to 4 read.** The tables hold the national demand
as Elexon first publishes it, every issue of NESO's forecast, the demand of the 14 Grid Supply Point
(GSP) groups with the settlement run each value came from, the weather forecast of the European
Centre for Medium-Range Weather Forecasts (ECMWF) averaged over each group by population, and NESO's
estimate of the solar and wind capacity inside the distribution networks as known on each day. We
thank NESO and Elexon for publishing the data this experiment rests on.

## Plan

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

- **`GK`:** the GAM with the Kalman filter. One GAM per local hour, with the terms of experiment
  778 (day type by clock state, the day lag by day type, the week lag, and smooths in the time
  trend, the time of year, the trend by temperature, two smoothed temperatures, and the smoothed
  daily minimum and maximum) plus a smooth in hourly short-wave radiation times NESO's embedded
  solar capacity in GW. The day types are the 7 weekdays and a bank holiday of England and Wales.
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
- **Regional benchmarks:** the last week and the climatology of each GSP group, scored on the SF
  settlement run, on R3 where it exists, and on the rows whose estimated share is under 5%.

### Contrasts and verdict mapping

| Contrast | Difference | Threshold | Reads the verdict |
|---|---|---|---|
| C1 | `GK` minus 1.25 times NESO's NDF, 09:00 UTC | 1.25 times NESO | Yes |
| C2 | `GK` minus `G`, 09:00 UTC | Zero | No |

Both are read through 97.5% intervals over 20,000 month resamples, with a t-test over the 41 monthly
differences. Supported: the upper bound is below zero and the t-test agrees. Refuted: the lower
bound is above zero. Inconclusive: neither. Two sensitivity analyses are reported beside each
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
- **Declared exceptions:** the fixed PV_Live group shares of 1 January 2020, and NESO's capacity as
  stated today in its historic demand data, read only for rows before the first issue of NESO's
  embedded forecast archive.

### Standing practices

The experiment follows the `ml-experiment` skill's standing practices, with the five departures of
the series plan (no `substation_zero` cleaning or D15 and D18 cut, no avoidable-curtailment cost, a
winter week and a summer week in place of the 14-day plot, no synthetic-world gallery, no load-shift
scenarios). The GAM is closed-form with a likelihood search, so no loss curve is drawn. Every fit is
saved, the code passes `ty check` with no suppression, and each phase checks its review marker.

### Compute

CPU only: about 63 GB of transfer and 7.7 GB stored for the 925 hPa temperature (measured on one
run), 44 requests to the Climate Data Store for this experiment's own ERA5 over Great Britain from
January 2016 to November 2026, and under 5 GB for the other sources. About 1 CPU-hour reduces the
2,249 ENS runs of the production table to hourly group means. The GAM fits take about 10.5
CPU-hours: 114 folds at about 330 s each (41 months at 09:00 UTC, 41 at 12:00 UTC, the 20 April to
September months at 08:00 UTC, and 12 months of the `GK-era5` check). The stop lines are 100 GB of
transfer and 10 GB stored for the 925 hPa download, 30 GB stored for the ERA5 download, and 13
CPU-hours for the fits on cores 0 to 7, with a stop to ask at 11 CPU-hours.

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
- **ERA5:** the Copernicus Climate Change Service's
  [ERA5 hourly data on single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels),
  under CC-BY-4.0, with the Copernicus attribution recorded in the download's lineage note.
- **ECMWF ENS 925 hPa temperature:** Dynamical's
  [copy of the ECMWF IFS ENS](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/),
  under CC-BY-4.0, with the attribution "ECMWF IFS ENS forecast data processed by dynamical.org
  from ECMWF Open Data."

### Input bugs found so far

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
  The first reader tried the four-digit-year format first, without strict matching, and read
  `29-Oct-23` as the year 23, so all 17,520 half-hours of 2023 got dates 2,000 years early. The
  smoke run found the bug: the national table stopped with "4 repeated half-hours in historic
  demand", because the misdated 29 and 30 October share a clock time at the autumn clock change.
  Without that coincidence, 2023 would have dropped out of the table silently. The reader now
  tries each two-digit-year format before its four-digit form, and both NESO readers refuse any
  date before 2001 or after the year after the current year.
- **NESO changed its embedded forecast archive in mid-June 2026, inside the sealed block.** From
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
- **One ENS member has one missing precipitation value.** In the production ENS table, member 35
  of the run of 5 September 2024 (00:00 UTC) has no `precipitation_surface` value for 12:00 UTC on
  7 September 2024. A survey of all 2,249 runs found no other missing value in any variable. The
  full ENS reduction found the gap: it stopped on that run. The reduction now drops a member that
  holds a missing value from every variable of that run, the 925 hPa temperature included, before
  it takes the ensemble mean and spread, so that run's mean and spread use 50 members. The per-run
  column `dropped_members` and `tables/ens_hourly/lineage.json` record the drop, and a run with
  more than 5 such members stops the reduction. Working decision, maintainer review Monday.
- **ERA5's hourly solar radiation holds tiny negative values.** The ERA5 chunk of July to December
  2016 for surface solar radiation downwards reaches -1.9 J/m² in an hour (about -0.0005 W/m²);
  ERA5 stores the radiation accumulated over each hour, and turning it into hourly totals leaves
  values a hair below zero. The fetch's plausibility check found the values: it refused the chunk,
  because its floor was 0. The check now accepts values down to -10 J/m², and the build sets every
  negative grid-cell value to 0 before it takes the population-weighted mean, leaving every other
  value unchanged. `lineage.json` beside the ERA5 table records the count of grid-cell hours set
  to 0 and the minimum before the clip. Working decision, maintainer review Monday.
- **ITSDO has 28 null half-hours from 9 to 12 January 2019.** The experiment reads INDO only, so
  the nulls touch no table.
- **Dynamical's store stopped updating from 3 to 16 November 2026.** The 15 runs of 3 to 17
  November were committed together at 15:08 UTC on 17 November. The commit-time table records the
  late commits, so the origins on those days read the previous run that was committed in time.

### Known limits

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
  September day of the current data has such a gap.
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

The manager approved the CPU line, the two cuts above, and the ERA5 fetch: the experiment fetches
its own ERA5 with experiment 789's downloader, adapted. The ERA5 fetch starts in January 2016
rather than January 2022, because the GAM trains from April 2016 on ERA5. The working decisions
listed for the maintainer's review are the 12:00 UTC origin defined only in the GB settings, the
2016 to 2018 GAM training rows that read the capacity in NESO's historic demand data, the regional
estimated share taken from experiment 773's flags (missing before December 2021), and the deferred
items (school holidays, MIDAS stations, the DFS utilisation report, the regional day-lag ratio, the
NDF live capture, figures, and the GSP-location cross-check).

**The GAM holds each hour's forecast short-wave input inside the range its training rows span, a
working decision made on 2026-12-13 after the April 2025 smoke folds, not a pre-registered
design.** The working decision awaits the maintainer's review on Monday. The GAM's solar effect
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
beside the unclamped input `solar_unclamped`. The counts per fold and local hour are reported
below once the real folds have run. Each fold also refuses a `G` or `GK` forecast outside 5 to
80 GW.

**The GAM sets `solar` to 0 wherever the hour's short-wave radiation is below 1 W/m², a post hoc
working decision made on 2026-12-13 after the March 2025 smoke fold.** The working decision awaits
the maintainer's review on Monday. ENS's interpolated short-wave radiation is about 0.01 W/m² at
local midnight to 02:00 on 29 days of March 2025, where ERA5 is exactly 0. ERA5's own twilight
values leave those hours' training `solar` spread over a range of a few hundredths, where the `f7`
spline is barely identified. On the March smoke fold, `G` missed by 9 to 15 GW at those hours,
while `GK` and the same fold on ERA5 weather missed by under 1.1 GW. The floor applies to the
training, update, and test rows alike, before the clamp, and the saved predictions flag each
floored row in `solar_floored`. The 1 W/m² threshold was chosen after seeing the March fold. Each
fold also refuses a local hour where the mean absolute gap between `G` and `GK` exceeds 5 GW, a
check on the pipeline rather than on forecast skill.

**The floor zeroes only twilight hours in the 09:00 UTC smoke folds of 2025, a post hoc table.**
Every floored row is, by construction, between 0 and 1 W/m², against a midday value of about 100
to 800 W/m². At local hours 09 to 15 the floor zeroes no row in any fold, and at hour 08 one
January test row. The rows it zeroes sit at the winter dawn and dusk hours (07 and 16 to 20) and
the summer night and early-morning hours (22 to 05). Each fold holds about 3,000 training rows per
local hour, and the floor zeroes 4.3% of the training rows at hours 06 to 18. Against the same
January, April, and July folds without the floor, the forecasts of `G` and `GK` at hours 08 to 15
change by at most 0.005 MW at all three origins. At the 08:00 UTC origin, hours 01 to 03
moved by 290 to 450 MW mean absolute, and the mean absolute error of `G` there fell from 700 to
740 MW to 580 to 610 MW. On the March 2025 fold, the error of `G` at hours 00 to 02 is now 515 to
610 MW, against 580 to 670 MW on ERA5 weather. Counts of floored rows per local hour (hours with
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
