# Plan: adapting our demand forecast to Great Britain's national demand

**This page plans a series of experiments that ask whether the neural network behind our Primary
substation demand forecast, rebuilt for Great Britain's 14 Grid Supply Point (GSP) groups, can
forecast Great Britain's electricity demand a day ahead as accurately as NESO (the National Energy
System Operator) does.** The series follows the [France national demand
series](national-demand-france-plan.md) and reuses its code through a settings entry for Great
Britain. GB part 1 builds the data, scores NESO's own day-ahead forecast and a published
statistical method, and measures how small a difference the later parts can detect. GB part 2
trains the K1 demand neural network on Great Britain and its 14 GSP groups. GB parts 3 and 4 repeat
France's axial-attention network and France's regional summation network, and run only if the
French verdicts call for them. No experiment id is reserved yet. Nothing runs until the series plan
has had its review and the ML research manager has given each part a compute slot.

**We thank NESO and Elexon for publishing the data this plan rests on.** NESO publishes every issue
of its day-ahead demand forecast, the national demand measured in real time, and its own estimates
of the solar and wind generation inside the distribution networks. Elexon, which runs electricity
settlement in Great Britain, publishes the settled energy that each GSP group takes from the
transmission system. Both organisations publish under open licences, listed under [The data and
their licences](#the-data-and-their-licences).

## The question and the bar to beat

**Every headline score in the series is the error of a forecast of the next British calendar day's
demand, issued at 09:00 UTC on the day before, measured against NESO's initial national demand
outturn (INDO), and set beside NESO's day-ahead forecast of the same hours.** NESO's day-ahead
forecast is the forecast a buyer of a national demand forecast already has, so NESO's forecast is
the benchmark that matters. NESO has asked to see our GSP forecasts, so the series also forecasts
each GSP group's demand, and favours designs that would extend from 14 GSP groups to every GSP in
Great Britain.

**NESO's day-ahead forecast of national demand had a mean absolute error (MAE) of 749 MW against
INDO over the 13 months from September 2025 to September 2026, about 2.9% of mean demand.** The
figure is a probe run while planning, on the half-hourly forecasts and outturns already on disk,
taking for each half-hour the newest forecast published by 09:00 UTC on the day before. NESO's own
forecast-performance file gives MAEs of 598 to 679 MW for the calendar years 2022 to 2025, and 756
MW for 2026 to 12 December. GB part 1 rebuilds the benchmark over the whole development window from
the full download.

**The closest published work is [de Vilmarest, Browell, Fasiolo, Goude, and Wintenberger
(2024)](https://arxiv.org/abs/2301.10090), who forecast net load in Great Britain's 14 regions from
2014 to 2021 with adaptive generalised additive models (GAMs).** The 14 regions of that paper are
the same GSP groups this plan uses. The French series' benchmark GAM follows [Obst, de Vilmarest,
and Goude (2020)](https://arxiv.org/abs/2009.06527), and GB part 1 reuses that code.

## What the target measures

**The target is national demand (ND) as NESO measures it in real time, published by Elexon as INDO,
because NESO's day-ahead forecast is a forecast of the same measure and NESO scores that forecast
against INDO.** NESO's demand terms differ in what they count:

- **National demand (ND)** is the demand that the transmission system supplies, excluding the power
  that power stations use themselves (station load), the pumping of pumped-storage stations, and
  exports through the interconnectors to other countries.
- **Transmission system demand (TSD)** is ND plus station load, pumping, and interconnector exports.
- **INDO and ITSDO** are the initial outturns of ND and TSD. Elexon publishes each half-hour's value
  about 30 minutes after the half-hour ends, and never revises the value.
- **NESO's historic demand data** carry a second version of ND, rebuilt from settlement data,
  published 21 days late, and corrected retrospectively.

**NESO's National Demand Forecast (NDF) forecasts ND, and its Transmission System Demand Forecast
(TSDF) forecasts TSD.** In the planning probe, the NDF issued by 09:00 UTC on the day before was
41 MW too high on average against INDO. The TSDF issued by the same time was 2,083 MW too low on
average against ITSDO, with an MAE of 2,171 MW. Interconnector exports explain most of that gap,
because the day-ahead electricity auctions that set the next day's exports close after 09:00 UTC.
A forecast of TSD would therefore be mostly a forecast of the auction result, so the series
forecasts ND.

**INDO is the scoring truth, and NESO's settlement-based ND is not.** NESO's forecast-performance
file scores NESO's day-ahead forecast against an outturn that equals INDO in every half-hour of the
13 months probed, once the file's time stamps are aligned (see [NESO's forecast
issues](#neso-publishes-a-day-ahead-issue-at-0845-local-time)). The settlement-based ND differs
from INDO by a mean of +28 MW and a mean absolute difference of 49 MW over January to November
2026, and NESO may revise the settlement-based ND months later. A target that is revised later
would leak information into training rows that a forecaster at the origin never had. INDO starts
in March 2016 on Elexon's data service. Pre-training rows before March 2016 use the
settlement-based ND, rescaled to INDO's level by the ratio over the overlap, and GB part 1 prints
that ratio.

## NESO's forecast issues and the origins

### NESO publishes a day-ahead issue at 08:45 local time

**NESO publishes one day-ahead issue each morning at 08:45 British local time, covering 05:00 on
the target day to 05:00 on the day after, so NESO's forecast of the whole target day exists by
09:00 UTC all year.** The planning probe read every issue of the NDF from September 2025 to
September 2026. NESO publishes a rolling issue about every 30 minutes. Each rolling issue covers
the half-hours from its publication to 05:00 local time, on the next morning until 11:47 local
time, and on the morning after from 11:47 onwards. The extra issue at 08:45 local time (08:45 UTC
in winter, 07:45 UTC in summer) covers the 48 half-hours from 05:00 on the target day. The newest
rolling issue covers the hours from midnight to 05:00 on the target day. At 09:00 UTC on the day
before, the two issues together cover every half-hour of the target day on 394 of 395 days. At
08:00 UTC they cover the whole day on 240 of 395 days, the summer days, when the 08:45 local issue
appears at 07:45 UTC.

**NESO's day-ahead forecast improves between 09:00 and 12:00 UTC: in the probe, the newest issue by
12:00 UTC scored 707 MW against 749 MW for the newest issue by 09:00 UTC.** The rolling issue at
11:47 local time is the first rolling issue to cover the whole target day, and later rolling
issues refine the 08:45 values.

**NESO's forecast-performance file labels its times differently from Elexon's data service, so
GB part 1 takes every issue time from Elexon.** In the file's summer months, the half-hour stamps
are local times labelled as UTC. Each forecast in the file equals the value of an Elexon issue
published about 48 minutes before the file's `Publish_Datetime` in winter, and about 108 minutes
before in summer. The file's publication times also change over the years (10:45 local time in most
rows of 2021 to 2024, 09:33 local time in most rows of 2026). We would welcome NESO's view of which
issue the file scores.

### Three origins, one headline

**The headline origin is 09:00 UTC on the day before, and two further origins measure what an
earlier and a later issue time change.** Each origin is a time at which every forecast in a row is
issued:

| Origin | NESO benchmark | ENS run read | Purpose |
|---|---|---|---|
| 09:00 UTC on D-1 (headline) | Newest issue by 09:00 UTC: the 08:45 local issue and the newest rolling issue | 00:00 UTC run of D-1 | The like-for-like comparison with NESO, all year |
| 12:00 UTC on D-1 | Newest issue by 12:00 UTC, including the 11:47 local issue | 00:00 UTC run of D-1 | The comparison with NESO's later, better forecast |
| 08:00 UTC on D-1 | None in winter; summer days only, in a side table | 00:00 UTC run of D-2 | Comparability with the French headline |

D is the target day and D-1 the day before. ENS is the 51-member ensemble forecast of the European
Centre for Medium-Range Weather Forecasts (ECMWF). The French series treats a 00:00 UTC run as
available 9 hours after it starts, so the run of D-1 is usable at 09:00 UTC and not at 08:00 UTC;
the table on disk holds the 00:00 UTC runs only, so the 12:00 UTC origin reads the same run as the
09:00 UTC origin and gains only 3 hours of measured demand.

**The 09:00 UTC origin makes the GB headline comparable with France's 09:00 UTC twin, not with
France's 08:00 UTC headline.** In France the 09:00 UTC twin was the like-for-like comparison with
RTE (Réseau de Transport d'Électricité, France's transmission operator) in winter.
The twin's forecasts scored 18 to 24 MW below the 08:00 UTC forecasts in experiments 778 and 779,
because the twin reads a fresher weather run. A GB result should therefore be set beside France's
09:00 UTC rows. The 08:00 UTC origin runs only for the GAM in GB part 1, so the two countries can
be compared at the French headline's origin at the cost of a few CPU-hours.

**The target day is the British calendar day in local time, 48 half-hours, or 46 and 50 on the days
the clocks change.** Elexon's settlement day is the same local day.

**Every score is on hourly values, each the mean of an hour's two half-hours, for the target, NESO's
forecast, and every arm alike.** The French code builds hourly rows throughout (24 rows per day, a
1-hour grid, and 1-hour cutoffs in the look-ahead test), and the maintainer asked for the French
code to be reused wherever possible. Averaging the target and the benchmark the same way keeps the
comparison fair, and halves the rows. A half-hourly version is listed under [New
code](#new-code), for the step from GSP groups to all GSPs.

## Embedded solar and wind

**Great Britain's national demand is measured at the transmission system, so the output of solar
panels and wind turbines inside the distribution networks lowers ND when the sun shines and the wind
blows.** NESO estimates that the solar capacity inside the distribution networks grew from 22.4 GW
to 25.0 GW during 2026, and that the solar output reached 16.5 GW, against a mean ND of about 26 GW.
NESO's estimate of embedded wind capacity was 5.9 to 6.4 GW. Embedded generation also nets off
French demand, but the GB share is larger, so the series gives the networks four inputs for
embedded generation and keeps ND as the target:

- **ENS short-wave radiation and 100 m wind for each GSP group.** The 100 m wind components are
  already in the ENS table on disk, unlike in the French download.
- **NESO's embedded solar and wind capacity, as known at the origin.** NESO's archive of its
  embedded solar and wind forecasts records each issue's time and the capacity it assumed. The
  networks read the capacity from the newest issue published before the origin, and the solar and
  wind columns are also offered multiplied by that capacity. [Experiment 755 (GSP PV capacity: three
  methods and a capacity-scaled solar test)](00755-gsp-pv-capacity-three-methods-and-s-cap-test/result.md)
  found a gain from a capacity-scaled solar column at one GSP that a wrongly timed capacity path
  matched, so GB part 2 tests the capacity input with a control.
- **NESO's own embedded solar and wind forecasts, from the newest issue before the origin**, as an
  arm of GB part 2. NESO's forecasts carry information that NESO had at the origin and the ENS run
  of D-1 may not.
- **PV_Live's estimate of each GSP group's installed solar capacity**, from Sheffield Solar, as a
  per-group weight for the short-wave column.

**The series does not train on gross demand (ND plus estimated embedded generation) as a target.**
Both estimates of embedded generation are themselves modelled and revised: NESO corrects its
historic embedded solar months later, and PV_Live updates each estimate the next day. A target
built from revised estimates would carry information a forecaster at the origin never had, and
NESO's benchmark forecasts ND, not gross demand. [Experiment 753 (GSP PV_Live auxiliary target and
clipped solar column)](00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md) found
no gain from PV_Live's solar as an auxiliary target at GSPs, so the series plans no auxiliary target
either.

## The GSP groups and Elexon's settlement runs

**The 14 regional series are the GSP groups `_A` to `_P`, the GB analogue of France's 12 regions,
and each region's demand is Elexon's Aggregated GSP Group Take Volume (AGV).** A GSP is a point
where the transmission system supplies a distribution network, and a GSP group is the set of GSPs
that supply one distribution licence area. AGV (Elexon's data flow CDCA-I029) is the energy each
group takes from the transmission system in each half-hour, in MWh. AGV is net of the generation
embedded in the group, like ND. Twice the sum of AGV over the 14 groups is about 0.93 of INDO
([study of Elexon's indicated demand and generation](../studies/indgen-inddem-and-gsp-take.md)).
The gap is the demand connected directly to the transmission system and the losses, which no GSP
group carries.

### How Elexon's settlement runs work

**Elexon publishes each half-hour's AGV several times, in settlement runs of increasing age, and a
later run can change the value.** The runs, earliest first, are `II` (interim information), `SF`
(initial settlement), `R1`, `R2`, `R3`, `RF` (final reconciliation), and `DF` (dispute final). In
the AGV files for 2026 on disk, the median delay from the settlement day to the run is:

| Run | Median delay (days) |
|---|---|
| II | 4 |
| SF | 20 |
| R1 | 48 |
| R2 | 113 |
| R3 | 214 |
| RF | 413 |
| DF | 848 |

**Between runs, about two in five half-hours change, by a few MW on a group's demand of 1 to 2
GW.** In the same files, 41% of group half-hours changed from II to SF, by a mean absolute 3.2 MWh
(6.4 MW), and 38% changed from SF to R3, by a mean absolute 2.8 MWh (5.5 MW).

**Elexon's grid-supply-point files mark which half-hours are estimated rather than metered, but the
group-level AGV flag does not mean the same.** [Experiment 773 (a survey of Elexon's estimated GSP
values)](00773-gsp-elexon-estimate-survey/result.md) read the per-GSP flows (data flow CDCA-I030)
for 371 GSP ids: in the latest run, 1.7% of half-hours carry the estimate flag `T`, 2.8% in the
first run, and the share falls as the run gets later. The AGV files flag `T` on 78% to 90% of rows
in every run, so the AGV flag cannot mark estimated meter readings, and Elexon's files do not say
what the flag means. GB part 1 therefore sums the per-GSP flows of each group, compares the sum
with AGV, and takes each group half-hour's estimated share from the per-GSP flags.

**A revised value leaks future information in two ways, and the series blocks both.** An input
read from a later run than the origin could see carries a correction nobody had at the origin. A
training target read from a later run than the fold's training cutoff could see teaches the
network from a more accurate history than a forecaster refitting at that cutoff had. The rules:

- **Every regional input reads the newest run published before the origin.** II arrives about 4
  days after the settlement day, so at an origin on D-1 the newest regional values are about 5 days
  old. A region's week lag (the target day's hours 7 days earlier) reads the II run where II has
  been published, and the hours 14 days earlier otherwise. A region's day lag has no public source
  in time, so the day lag is the national INDO lag multiplied by the region's share of the national
  total over the 28 days of the newest run available.
- **Every regional training target reads the newest run published before the fold's training
  cutoff**, so the last weeks of each fold's training rows are II values, as they would be for a
  forecaster refitting that day.
- **Every regional score reads the SF run.** SF exists for every month of the development window,
  the sealed block, and the prospective winter block within about 20 days, so every regional score
  reads the same run. GB part 1 also scores each regional benchmark on R3 for the months that have
  R3, and on the rows whose estimated share is under 5%, and reports both beside the SF scores.

**The national headline is untouched by the settlement runs, because INDO is never revised.** The
runs matter for the regional scores and for GB part 4, which reads the regional forecasts.

**A counterfactual arm assumes that NESO's live GSP data would be shared, as the French plan
assumed.** NESO measures every GSP in real time for operating the system. The arm reads regional
lags from the newest run as if each value were available 2 hours after the half-hour. The arm is
not a forecast anyone could issue from public data today, and its pages say so; it measures how
much live GSP data would add.

## The weather

**The weather is ECMWF ENS only, from the production ENS table already on disk, averaged over each
GSP group with population weights.** The production table holds the 00:00 UTC run of every day
from 15 October 2020, all 51 members, leads 0 to 360 hours (3-hourly to 144 hours, then 6-hourly),
on 1,671 cells of the H3 grid at resolution 5 (cells of about 250 km²) covering Great Britain. The
table holds 2 m temperature, 2 m dew point, downward short-wave and long-wave radiation, the 10 m
and 100 m wind components, precipitation, total cloud cover, and four further fields, in 384 GB.
Each H3 cell gets the population of the census output areas whose population-weighted centres fall
in the cell, and each GSP group's weather is the population-weighted mean of its cells. GSP groups
take their outlines from NESO's distribution licence areas, whose 14 polygons carry the GSP group
letters. The national weather is the population-weighted mean over Great Britain.

**Each ENS variable is interpolated in time by the French series' rules, and no value is held flat
across a 3-hour window.** Each member's population-weighted value is interpolated to half-hours,
the two half-hours of each hour are averaged, and the member spread is taken after interpolation:

- **2 m temperature, 2 m dew point, and 925 hPa temperature** take a piecewise cubic Hermite
  interpolating polynomial (PCHIP) through the stamps.
- **The 10 m and 100 m wind components** take a PCHIP through the stamps, with wind speed derived
  after.
- **Short-wave radiation** takes production's `_resample_radiation` (`ml_core.features._radiation`)
  at each group's population-weighted centre, which keeps each window's mean and follows the sun's
  height inside the window.
- **Long-wave radiation** takes a PCHIP through the window midpoints.
- **Precipitation** takes a PCHIP through the window midpoints, clipped at zero.

GB part 1 checks the production table's conventions before reusing the French code: which variables
are means over the 3 hours ending at the stamp, the precipitation unit, and that the 1,671 cells
cover the Scottish islands. The French download came from Dynamical's copy of ENS, so the table
adapter is new code.

**The 925 hPa temperature is the one ENS variable the production table lacks, and its download is
small enough for the workstation.** The French series added the 925 hPa temperature after fog under
an inversion caused RTE's miss of 7 December 2026. Dynamical stores each variable in chunks of 8°
by 8° holding all 85 leads and 51 members, and a box over Great Britain from 49.5°N to 61.5°N and
8.75°W to 2.25°E touches 6 chunks per run. The French download's estimate of 2.5 to 5.6 MB per
chunk gives 34 to 76 GB of transfer for the 2,249 runs from 15 October 2020, and the French store's
57.8 GB for 8 variables over a box of similar size gives about 6 to 8 GB stored. The transfer and
the store are both far below the few hundred GB above which a fetch moves to a virtual machine on
Amazon Web Services. A full
re-download of all 8 French variables for Great Britain, which the plan does not need, would
transfer about 0.3 to 0.8 TB and store about 60 GB.

**Pre-training and the GAM need a record of past weather from 2015, which ENS does not have.** Two
records are downloaded, following [experiment 789 (France ERA5 and CAMS for
pre-training)](https://github.com/openclimatefix/nged-ml-research/tree/ml-exp-789-france-era5-cams-download):

- **ERA5 reanalysis** for the same 9 variables (the 8 French variables and the 100 m wind
  components, with the 925 hPa temperature from ERA5's pressure levels), hourly, over the Great
  Britain box with a 1° margin, from 1 January 2015. About 2,600 cells, 105,000 hours, and 10
  variables come to about 11 GB as 32-bit floats. ERA5 arrives about 5 days late.
- **CAMS irradiance at a 15-minute step** at about 100 points, the population-weighted centres of
  1° blocks of the population-weighted cells, from 1 January 2015, as experiment 789 does for
  France. The CAMS radiation service publishes irradiation in Wh/m² summed over each 15-minute
  step, so each value is multiplied by 4 to give W/m².
- **Met Office MIDAS Open station weather**, hourly, at every Great Britain station that reports
  temperature, for the station pre-training arm. The 38 stations on disk cover 2017 to 2025; the
  download adds the other stations and 2015 to 2016. MIDAS Open is released yearly, so 2026 is not
  yet public, and the station arm pre-trains on rows to 31 December 2025.

**The GAM trains on ERA5's population-weighted temperature in place of the French stations, and
forecasts from ENS corrected to ERA5's level.** MIDAS Open stops at the end of 2025, and the GAM
refits monthly through 2026. The correction is the mean of ENS minus ERA5 at each hour of the day
over the 28 days ending 7 days before the target day, because ERA5 arrives about 5 days late.

## The calendar and the masks

**The calendar is British, and differs between England and Wales and Scotland.** The date-time
encoder reads the bank holidays of each nation, the clock-change state, days from Christmas, and the
height of the sun. The national series reads the bank holidays of England and Wales. The Scottish
groups (`_N` and `_P`) read Scotland's. School holidays have no national calendar in Great
Britain, so the encoder reads a rule-based share of pupils on holiday for England, Wales, and
Scotland, with Scotland's summer break starting in late June. The French Tempo tariff columns have
no GB analogue and go.

**The COVID-19 lockdowns are masked from training**: 23 March to 4 July 2020, 5 November to 2
December 2020, and 6 January to 12 April 2021 in England. GB part 1 checks the Welsh and Scottish
dates and widens a window where a nation's lockdown ran longer.

**Days on which NESO expected customers to cut demand in response to a price signal get their own
slice.** NESO's forecast-performance file records an estimate of Triad avoidance (large customers
cutting demand at the expected annual peaks) on 30 to 90 half-hours a year up to 2025. NESO's
Demand Flexibility Service has paid households to cut demand on some winter evenings since November
2022. GB part 1 lists both kinds of day, and every part reports a slice without them.

## The data and their licences

**Everything except the 925 hPa ENS temperature, ERA5, CAMS, the extra MIDAS stations, and the
longer histories is on disk.** The planning probes, run on 12 December 2026, returned the coverage
in the table.

| Input | Source and licence | What the probe found |
|---|---|---|
| INDO and ITSDO, half-hourly | [Elexon BMRS demand outturn](https://bmrs.elexon.co.uk/demand-outturn); [BMRS data licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/) | On disk September 2025 to September 2026; the API serves values from March 2016, published 30 minutes after each half-hour |
| NDF and TSDF, every issue | [Elexon BMRS day-ahead demand forecast](https://bmrs.elexon.co.uk/day-ahead-demand-forecast); BMRS data licence | On disk September 2025 to September 2026 (1,111,695 rows each); the API serves issues from mid-2021 (none on 1 June 2021, all 48 issues on 15 July 2021) |
| NESO's forecast-performance file (day-ahead forecast, outturn, Triad estimate) | [NESO data portal](https://www.neso.energy/data-portal/day-ahead-half-hourly-demand-forecast-performance); [NESO Open Data Licence](https://www.neso.energy/data-portal/ngeso-open-licence) | April 2021 to 12 December 2026, 99,905 rows; outturn equals INDO |
| NESO historic day-ahead forecasts | [NESO data portal](https://www.neso.energy/data-portal/1-day-ahead-demand-forecast); NESO Open Data Licence | From 2018, cardinal points only (the day's peaks and troughs), not half-hours |
| NESO historic demand data (settlement-based ND, TSD, embedded solar and wind, interconnector flows) | [NESO data portal](https://www.neso.energy/data-portal/historic-demand-data); NESO Open Data Licence | One file per year from 2001; 2026 runs to 21 November |
| NESO embedded solar and wind forecasts, every issue, with capacity | [NESO data portal](https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts); NESO Open Data Licence | Archives for 2019 to 2026; 5,465,982 rows in 2021, each with its forecast time |
| AGV, every run | [Elexon open settlement data](https://www.elexon.co.uk/data/open-settlement-data/), announced as open data | Zips by publication year from 2020; 2025 and 2026 on disk |
| Per-GSP flows with estimate flags (CDCA-I030) | Elexon open settlement data | All 371 ids, December 2021 to December 2026, in experiment 773's folder |
| PV_Live solar by GSP group, with capacity | [Sheffield Solar PV_Live](https://www.solar.sheffield.ac.uk/pvlive/); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | GSP-group series on disk September 2025 to September 2026; the API serves the history |
| ECMWF ENS, 51 members, 00:00 UTC runs | Production table (from [Dynamical](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/)); CC BY 4.0 and [ECMWF's terms of use](https://apps.ecmwf.int/datasets/licences/general/) | 2,249 runs, 15 October 2020 to 12 December 2026, 1,671 cells, 85 leads, no 925 hPa temperature |
| ENS 925 hPa temperature | [Dynamical](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/); CC BY 4.0 and ECMWF's terms | To download: 34 to 76 GB of transfer, about 6 to 8 GB stored |
| ERA5, hourly, 2015 onwards | Copernicus Climate Data Store, [single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) and [pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels); CC BY 4.0 | To download: about 11 GB |
| CAMS irradiance, 15-minute | [CAMS radiation service](https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries); Copernicus licence | To download: about 100 points |
| MIDAS Open station weather | [Met Office through CEDA](https://help.ceda.ac.uk/article/4982-midas-open-user-guide); [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) | 38 stations on disk, 2017 to 2025 |
| GSP group outlines | [NESO distribution licence areas](https://www.neso.energy/data-portal/gis-boundaries-gb-dno-license-areas); NESO Open Data Licence | 14 polygons named `_A` to `_P` |
| Population of census output areas | [Office for National Statistics](https://geoportal.statistics.gov.uk/) (England and Wales, Census 2021) and [National Records of Scotland](https://www.nrscotland.gov.uk/) (Census 2022); Open Government Licence v3.0 | To download |
| Bank holidays | [GOV.UK](https://www.gov.uk/bank-holidays.json); Open Government Licence v3.0 | To download; earlier years from a fixed rule |

**BMRS data carry the attribution "Contains BMRS data © Elexon Limited copyright and database right
2026"**, as Elexon's terms ask. The licence text of Elexon's open settlement data has not been
checked line by line, and the maintainer accepted the licence for the AGV download of October 2026.

## Folds, rows, the metric, and the intervals

**Each fold refits monthly and forecasts one month, the development window runs for 41 months from
January 2023 to May 2026, and the months from 1 June to 30 November 2026 are sealed.** Training rows
end at the fold's first day minus 3 days. The first fold trains on 26 months of ENS. The screen of
each part uses four test months, one per season: 2025-01, 2025-04, 2025-07, and 2025-10. The French
24-month window gave paired 98.75% intervals about ±82 MW wide (9.6% of K1's MAE) for K1 against the
GAM, too wide to resolve a 2% gain, and 41 months should narrow the intervals by roughly a quarter,
an estimate that GB part 1 replaces with measured widths.

**The confirmatory test has two blocks.** The sealed block, 1 June to 30 November 2026, is 6 months
of data that exist today and that no part scores until the finalist is chosen; 6 months is what
`studies.bootstrap` asks for. The sealed block holds no winter, so a prospective block, 1 December
2026 to 28 February 2027, scores the finalist on a winter that had not happened when the plan was
written. The finalist and the GAM refit monthly through both blocks with the development recipe.

**GB part 2 also forecasts the 12 months of 2022, so that GB part 4's summation network can train on
regional forecasts made without seeing their own month.** Those folds are never scored as a result.

**The finalist is chosen by a rule fixed now.** The finalist is the arm with the lowest
development-window MAE at 09:00 UTC among K1 and its pre-trained twin (GB part 2), the
axial-attention network (GB part 3), and the summation network (GB part 4), counting only arms whose
own verdict is supported or small gain; K1 is the finalist if none qualifies. The sealed headline
is the finalist's MAE minus NESO's and minus the debiased NESO forecast's, at 09:00 and 12:00 UTC.

**A row is one hour of one target day, and every arm and benchmark is scored on the same rows.** GB
part 1 fixes the rows once, from INDO and NESO's forecast alone: a row is kept where both halves of
the hour exist in INDO and in NESO's forecast at the 09:00 UTC origin. Every arm must forecast every
row; a missing forecast is a failure, not a dropped row. The 12:00 UTC rows are the same hours
under a second row-set id. The regional rows are the same hours, kept where the group's SF value
exists.

**The headline metric is the MAE of the median forecast, in MW, against INDO.** NESO publishes one
number per half-hour, so a point error is the only score that compares with NESO. Each table also
gives the mean absolute percentage error (MAPE), the MAE normalised by mean demand, the quantile
score over 11 quantiles (CRPS), and the coverage and pinball loss at the 1%, 5%, 95%, and 99%
quantiles. The slices are the coldest tenth of target days, days with a national mean temperature
below 0 °C, winter weekdays, bank holidays, the Christmas period, the evening peak (17:00 to 18:00
local time), the sunniest tenth of summer middays, Triad-avoidance and Demand Flexibility Service
days, and each forecast's mean error by decile of national temperature.

**Two benchmarks come from NESO's forecast.** The first is NESO's forecast as issued at the origin.
The second removes NESO's recent bias: it subtracts, hour by hour, NESO's mean error over the 28
days ending 2 days before the target day, all of which is known at the origin. In France, RTE's
forecast had a stable error at each hour against the load it was scored on, and the debiased RTE
forecast was 8% better than RTE's published forecast ([experiment
778](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)). NESO's forecast is
scored against INDO by NESO itself, so the gap is expected to be small in GB; the debiased NESO
forecast stays because a neural network trained on INDO would otherwise get credit for any stable
offset.

**An interval resamples whole calendar months, and seeds.**
`studies.bootstrap.bootstrap_difference_at_level` draws whole months of the 41-month window, 20,000
times. Each part corrects its planned contrasts with Bonferroni. Arms pair on the seed, and a
benchmark with no seed repeats once per seed. A gain also needs a t-test over the 41 monthly
differences to agree in sign at the same level. A threshold set as a share of a benchmark's MAE is
tested row by row, as in the French series.

**A look-ahead test asserts, row by row, that no input postdates the origin.** The test reuses
experiment 778's test with GB's origins, and adds four rules: each NESO issue and each embedded
forecast was published by the origin; each regional value comes from a settlement run published
before the origin; each regional training target comes from a run published before the fold's
training cutoff; and each ERA5 value used in the ENS correction is at least 7 days older than the
target day.

## What carries over from the French series

**Each French finding becomes a GB arm or a GB design choice.** The French experiments ran on the
same code, so a GB arm tests whether a French lead holds on a second country, with more months.

| French finding | Verdict or status | GB arm or design choice |
|---|---|---|
| The GAM with a Kalman filter tied RTE, and RTE's debiased forecast was 8% better ([experiment 778](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)) | Supported (GAM within 1.25 times RTE's MAE) | GB part 1 scores the GAM with and without the filter, NESO's forecast, and the debiased NESO forecast |
| K1 scored 854 MW against the GAM's 885 MW, with an interval from 113 MW better to 55 MW worse ([experiment 779](00779-national-demand-france-part-2-k1-network/result.md)) | Inconclusive | GB part 2's main arm, K1, on 41 months instead of 24 |
| K1's monthly mean error ran from -719 to +901 MW; the audit traced the swing to K1's monthly offset knots, because the test month holds the knot fitted on the previous month (experiment 779) | Post hoc analysis by the audit | GB part 2 adds the level-following arm `K1-L`, which subtracts K1's mean error at each hour over the 28 days ending 2 days before the target day; a Kalman filter on K1's output is proposed if `K1-L` helps |
| Pre-training on station weather scored 107 MW below K1's seed 0 on the 4 screen months, and 88 MW below the mean of K1's 3 seeds; the t interval over the 4 monthly differences is -367 to +154 MW (experiment 779) | Interim lead, 1 seed | GB part 2's arm `K1-S` pre-trains on MIDAS station weather, with 3 seeds on the screen months |
| ERA5 and 15-minute CAMS for France from 2015 ([experiment 789](https://github.com/openclimatefix/nged-ml-research/tree/ml-exp-789-france-era5-cams-download)) | Planned; a French pre-training fit follows | GB part 2's arm `K1-P` pre-trains on ERA5 and 15-minute CAMS from 2015, on the full window |
| Daily temperature summary: K1's daily minimum and maximum (`T-mm`) against the daily mean (`T-mean`), -23 MW, interval -79 to +29 MW (experiment 779) | Inconclusive | No GB arm; GB keeps K1's daily minimum and maximum, because the French intervals were 5 times the effect and a GB repeat on 6 winter months would be as wide |
| Removing the 925 hPa columns moved the MAE by +3.0% against a predicted ±1% (experiment 779) | Interim; prediction failed | GB downloads the 925 hPa temperature, and GB part 2 runs the same control on the screen months |
| The calendar control (+0.7%) and the temperature-history control (+2.8%) (experiment 779) | Interim | GB part 2 repeats both on the screen months |
| 210 of 214 first-step chains ran all 60 epochs (experiment 779) | Check failed | GB part 2 raises the first step's cap to 100 epochs, and reports the kept epochs |
| The 09:00 UTC twin, which reads the fresher weather run, scored 18 to 24 MW below the 08:00 UTC forecasts (experiments 778 and 779) | Measured | GB's headline origin is 09:00 UTC, built around NESO's 08:45 local issue; the 12:00 UTC origin uses NESO's 11:47 local issue |
| The axial-attention network ([experiment 780](00780-national-demand-france-part-3-msa-network/result.md)) | Planned, not yet run | GB part 3 runs only if experiment 780 is supported or a small gain |
| The regional summation network ([experiment 781](00781-national-demand-france-part-4-summation-network/result.md)) | Planned, not yet run | GB part 4 runs only if experiment 781 is supported or a small gain, or if experiment 781 finds that the regions carry information |
| Two ENS runs held missing values, and one fold had 39 target hours with a missing input (experiments 778 and 779) | Data bug, filled with the training mean | GB part 1 counts missing values in every production-table run, and drops a member with a missing value, as `studies.dp_ens_weather` does |
| ENTSO-E's French load was stamped one hour late in two windows (experiment 778) | Data bug, corrected | GB part 1 runs the same month-by-month lag survey of INDO against NESO's settlement-based ND |

## The experiments

**GB part 1 asks whether the GAM with a Kalman filter, given only what is known at 09:00 UTC on the
day before, comes within 25% of NESO's day-ahead MAE.** Part 1 downloads the inputs, builds the
national and regional tables and the look-ahead test, and scores NESO's forecast, the debiased NESO
forecast, a same-hour-last-week forecast, a month-by-hour climatology, and the GAM with and without
the filter, at all three origins. The GAM follows experiment 778's terms, with two GB changes: the
GAM trains on ERA5 temperature, and adds a smooth term in short-wave radiation multiplied by NESO's
embedded solar capacity, because ND falls at midday by up to 16 GW on sunny days. Experiment 778's
positive control reruns unchanged, as a regression test of the GAM code. A second check feeds the
GAM ERA5 temperature in place of ENS on the development window, which bounds how much of the GAM's
error comes from the weather forecast. Part 1 prints the paired interval widths of unlike forecasts,
for parts 2 to 4.

- **Prediction:** NESO's MAE on hourly values is 550 to 800 MW; the GAM with the filter has an MAE
  of 1.0 to 1.35 times NESO's; the filter lowers the GAM's MAE by 5% to 15%; the debiased NESO
  forecast is within 3% of NESO's.
- **Compute:** CPU only; downloads of about 120 GB of transfer and 30 GB stored; under 4 CPU-hours
  of fitting (41 folds at 3 origins).

**GB part 2 asks whether K1, trained on Great Britain and its 14 GSP groups, beats the GAM with a
Kalman filter on national MAE by at least 2%.** The national forecast is K1's own output for the
national series. The 2% is set by the cost of adopting the network, as in France. The arms:

- **`K1`:** experiment 710's ENS-only recipe on 15 series, at 09:00 UTC, 3 seeds, all folds.
- **`K1-12`:** the same at 12:00 UTC, 3 seeds, all folds.
- **`K1-P`:** pre-trained on ERA5 and 15-minute CAMS from 2015, then K1's ENS and fine-tune steps,
  3 seeds, all folds at 09:00 UTC.
- **`K1-L`:** `K1`'s stored forecasts minus their mean error at each hour over the 28 days ending
  2 days before the target day; no extra fit.
- **`K1-S`:** pre-trained on MIDAS station weather, 3 seeds, screen months.
- **Controls on the screen months, 1 seed each:** no day-of-year columns, no 925 hPa columns, no
  temperature-history columns, no embedded capacity columns, NESO's embedded forecasts added, and
  the counterfactual live GSP lags.

The planned contrasts are `K1` against 0.98 times the GAM with the filter (the verdict), `K1`
against NESO, `K1` against the debiased NESO forecast, `K1-12` against NESO at 12:00 UTC, and `K1-P`
against `K1` (threshold zero, because production's K1 already pre-trains on ERA5 and CAMS), each
through a 99% interval (Bonferroni across 5).

- **Prediction:** `K1`'s MAE 0% to 8% below the GAM's; `K1-P` 0% to 6% below `K1`.
- **Compute:** about 450 two-step or three-step chains, about 18 GPU-process-hours, stop line 28.

**GB part 3 asks whether the axial-attention network beats K1, and runs only if experiment 780 is
supported or a small gain.** The design is experiment 780's: the last 14 days as a grid, a placebo
with random history days, and the learned read-out without attention. If experiment 780 is refuted
or inconclusive, GB part 3 does not run, and the plan records the reason.

- **Compute if run:** 41 folds, 3 seeds, 3 arms, about 90 GPU-process-hours at the French rate of
  0.24 per chain; a stop line of 110. A smaller version runs only the full arm and the placebo.

**GB part 4 asks whether a small network that reads the 14 GSP-group forecasts gives a better
national forecast than K1's own, and runs only if experiment 781 is supported or a small gain.** The
design is experiment 781's, trained on GB part 2's stored forecasts from the 2022 folds onwards.
The regional forecasts read only public regional inputs, so the result is a test of public GSP data;
a twin reads the counterfactual live-lag forecasts.

- **Compute if run:** 41 folds, 3 seeds, 3 arms, under 3 GPU-process-hours.

**The sealed and prospective scoring runs the finalist and the GAM once, after the maintainer
approves.** About 6 GPU-process-hours for 9 monthly refits at two origins.

**Three ideas are proposed and not planned.** Each waits for parts 1 and 2:

- **One network across every GSP in Great Britain**, from the per-GSP flows of experiment 773, as
  [experiment 771 (a GSP network pooled across many GSPs)](00771-gsp-network-pooled-across-many-gsps/result.md)
  did for 50 public GSPs, with lags from the public run and the counterfactual live arm.
  The all-GSP network is the step that NESO's request points at, and needs the half-hourly code.
- **A Kalman filter on the last layer of the best network**, as [de Vilmarest and Goude
  (2021)](https://arxiv.org/abs/2110.00334) adapted a neural network, if `K1-L` shows that following
  the level helps.
- **ENS runs at 06:00 UTC for the 12:00 UTC origin**, which the production table does not hold.

## New code

**The French code takes one `CountrySettings` object per country, so most of the GB work is a
settings entry and its adapters.** Experiment 778's table builder, look-ahead test, GAM, filter,
benchmarks, and scorer contain no literal that names France, and experiment 779's `RunSettings`
wraps a country's settings. Experiments 780 and 781 read experiment 779's tables. The GB code adds:

- **A GB `CountrySettings` and `CountryAdapters`**: readers for INDO, NESO's issues, AGV with every
  run, the per-GSP flows, NESO's embedded forecasts, PV_Live, the census populations, the bank
  holidays, and the school-holiday rule. `tariff_days` is None.
- **A production-table ENS adapter**, which reads the H3 table through `delta_store.nwp` in place
  of Dynamical's Zarr stores, plus a 925 hPa download for Great Britain from experiment 778's
  fetch script with a GB box.
- **A third origin name**, `12utc`, in `OriginNameType`, and an NESO benchmark reader that takes the
  newest issue published by each origin.
- **Vintage-aware regional tables**: the newest settlement run before a given time, for lags at the
  origin and for targets at the training cutoff, and the SF run for scoring.
- **A separate gap for the ENS correction**, so the correction to ERA5 can end 7 days before the
  target day while the debiasing window still ends 2 days before.
- **GAM terms set per country**, so the GB GAM can add the solar term.
- **The level-following arm, the capacity columns, and NESO's embedded forecasts as columns** in
  experiment 779's world builder.
- **ERA5 and CAMS downloads for Great Britain**, from experiment 789's fetch scripts with a GB box
  and point table, and a MIDAS Open download of every Great Britain station.
- **A half-hourly row step**, for the proposed all-GSP network only. The French code assumes
  hourly rows in about 40 places (a 1-hour grid, 24 rows per day, and 1-hour cutoffs).

## Reviews, compute, and stop lines

**Each part is a new fit, so each runs at the full review tier.** Opus writes the code of each part,
as for France, and a fresh Opus agent reviews the code before the first fit, with a second review of
the fixed code. Each download script gets a fresh adversarial review before its first real run.
Then come a smoke test on the real device and files, the runs, a review of the results, the
write-up, a review of the write-up against the printed report, and a prose review. Every phase
checks its review marker before it starts.

| Part | Fits | Device | Estimate | Stop line |
|---|---|---|---|---|
| GB part 1 | Downloads; 41 GAM folds at each of 3 origins; the positive control | CPU and network | About 120 GB of transfer, 30 GB stored, under 4 CPU-hours | 200 GB of transfer, 8 CPU-hours |
| GB part 2 | `K1` and `K1-12`, 41 folds, 3 seeds (246 chains); `K1-P`, 41 folds, 3 seeds (123 chains); `K1-S` and 6 controls on 4 screen months (36 chains); 12 folds of 2022, 3 seeds (36 chains) | GPU | About 18 GPU-process-hours | 28 GPU-process-hours |
| GB part 3 (conditional) | 41 folds, 3 seeds, 3 arms (369 chains) | GPU | About 90 GPU-process-hours | 110 GPU-process-hours |
| GB part 4 (conditional) | 41 folds, 3 seeds, 3 arms (369 small fits) | GPU or CPU | Under 3 GPU-process-hours | 5 GPU-process-hours |
| Sealed and prospective | The finalist and the GAM, 9 refits, 2 origins | GPU | About 6 GPU-process-hours | 10 GPU-process-hours |

**The GPU estimates are rough, and each part measures one chain before it commits.** Experiment
779's 214 scored chains used 2.46 GPU-process-hours, about 0.012 per chain. The GB estimate allows
0.03 per chain for 15 series and a 100-epoch cap, and 0.06 for a chain pre-trained on 11 years of
ERA5. Peak memory is under 8 GB per fit, and scoring streams one fold at a time.

## Risks

- **NESO's day-ahead issue times may have changed during the development window.** The forecast-
  performance file shows changes between 2021 and 2026, and the probe covered only September 2025
  to September 2026. GB part 1 tabulates the issue time of the 08:45 local issue for every day from
  2023, and drops from the 09:00 UTC rows any day whose day-ahead issue came later than the origin.
- **The regional lags are days old.** Without live GSP data, the regional series lean on the
  national lag scaled by each region's share. The counterfactual arm measures the cost.
- **AGV and the per-GSP flows may not agree.** GB part 1 compares them per group and per run before
  either is trusted, and asks Elexon what the AGV estimate flag means if the comparison does not
  settle it.
- **Demand fell in 2022 as energy prices rose.** The development window starts in 2023, but the
  training rows hold the fall. K1's monthly knots and the GAM's filter both follow a level change,
  and `K1-L` tests whether K1 follows it fast enough.
- **Embedded solar capacity grew by about a tenth during 2026 alone.** A network that learns the
  response of ND to sunshine from earlier years under-forecasts the midday dip. The capacity columns
  and their control address the risk.
- **The 925 hPa download and the production table come from different copies of ENS.** The
  production table was built from the same Dynamical source by the production pipeline, so the
  values should agree; GB part 1 compares the 2 m temperature of both on one run before mixing them.

## Standing practices and earlier advice

**The series follows the `ml-experiment` skill's standing practices, with the five departures of the
French series, each for the same reason:** no `substation_zero` cleaning or D15 and D18 cut, no
avoidable-curtailment cost, no 14-day forecast plot (each write-up plots a winter week and a summer
week instead), no synthetic-world gallery, and no load-shift scenarios. Each part saves every fitted
network, writes a per-phase time log, sends the manager a "fits starting" line, and stops at its
stop line.

**The series follows six items of earlier advice:**

- **Keep one network across series** (experiment 702): parts 2 and 3 pool the nation with its
  groups.
- **Use a recency weight in the fine-tune** (experiment 710): the 90-day half-life stays.
- **Compare with the operator's forecast after removing its recent error** (experiment 778): the
  debiased NESO forecast.
- **Report the cold-day, holiday, and evening-peak slices** (experiments 778 and 779).
- **Give K1 a way to follow the level within a month** (experiment 779): arm `K1-L`.
- **Raise the cap on epochs of K1's first step** (experiment 779): 100 epochs.

**The series departs from two items:**

- **Experiment 751 advises testing a longer ENS history before adopting it, and the networks read
  ENS from October 2020.** Great Britain has no shorter history that would make a fair test, for the
  same reason as France.
- **Experiment 735 advises scoring a holiday input against a shifted twin, and the series does not
  test the bank-holiday columns.** No forecast of British demand could omit bank holidays.

XGBoost appears nowhere, following the maintainer's decision of 2 November 2026.

## Appendix: downloading the data

**Each snippet fetches one small piece of a source, so a reader can check the source before running
the full download script that GB part 1 will commit.** Every snippet uses public endpoints and needs
no key, except where it says so.

**INDO and ITSDO for one settlement day, from Elexon:**

```bash
curl "https://data.elexon.co.uk/bmrs/api/v1/demand/outturn?settlementDateFrom=2026-01-15&settlementDateTo=2026-01-15"
```

**Every NDF issue published on one day, from Elexon** (replace `NDF` by `TSDF` for TSDF):

```bash
curl "https://data.elexon.co.uk/bmrs/api/v1/datasets/NDF/stream?publishDateTimeFrom=2026-01-14T00:00Z&publishDateTimeTo=2026-01-14T23:59Z"
```

**A NESO data-portal file, by its resource id** (the ids below are the forecast-performance file,
the historic demand data for 2026, and the embedded solar and wind forecast archive for 2025):

```python
import requests

NESO = "https://api.neso.energy/api/3/action"
RESOURCES = {
    "forecast_performance.csv": "08e41551-80f8-4e28-a416-ea473a695db9",
    "historic_demand_2026.csv": "8a4a771c-3929-4e56-93ad-cdf13219dea5",
    "embedded_forecasts_2025.csv": "fc13df13-2dad-4a1c-b9e3-4569efba4955",
}
for filename, resource_id in RESOURCES.items():
    resource = requests.get(f"{NESO}/resource_show", params={"id": resource_id}, timeout=60)
    url = resource.json()["result"]["url"]
    with requests.get(url, timeout=600, stream=True) as response, open(filename, "wb") as out:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1 << 20):
            out.write(chunk)
```

`package_show?id=historic-demand-data` and `package_show?id=embedded-wind-and-solar-forecasts` list
the resource ids of the other years.

**AGV for every settlement run published in one year, from Elexon's open settlement data** (2020
onwards):

```bash
curl -L -o AGV_2025.zip "https://www.elexon.co.uk/open-data/AGV_2025.zip"
```

**PV_Live's solar estimate for one GSP group region** (PV_Live calls the regions PES regions; 0 is
Great Britain; the stamps are the ends of the half-hours):

```bash
curl "https://api.pvlive.uk/pvlive/api/v4/pes/0?start=2026-01-15T00:00:00Z&end=2026-01-16T00:00:00Z&extra_fields=installedcapacity_mwp"
```

**The ENS 925 hPa temperature for one run over the Great Britain box, from Dynamical:**

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="dynamical-ecmwf-ifs-ens",
    prefix="ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk",
    region="us-west-2",
    anonymous=True,
)
store = icechunk.Repository.open(storage).readonly_session("main").store
ens = xr.open_zarr(store, chunks=None)
t925 = (
    ens["temperature_925hpa"]
    .sel(
        init_time="2026-01-14T00:00",
        lead_time=slice("0h", "72h"),
        latitude=slice(61.5, 49.5),
        longitude=slice(-8.75, 2.25),
    )
    .load()
)
```

**ERA5 for one month over the Great Britain box, from the Climate Data Store** (needs a free CDS
account and the licence accepted in the account holder's name):

```python
import cdsapi

cdsapi.Client().retrieve(
    "reanalysis-era5-single-levels",
    {
        "product_type": ["reanalysis"],
        "variable": ["2m_temperature", "2m_dewpoint_temperature"],
        "year": ["2015"],
        "month": ["01"],
        "day": [f"{day:02d}" for day in range(1, 32)],
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": [62.5, -9.75, 48.5, 3.25],
        "data_format": "netcdf",
    },
    "era5_gb_2015_01.nc",
)
```

**CAMS 15-minute irradiance at one point, from the Atmosphere Data Store** (needs a free ADS
account; multiply each Wh/m² value by 4 for W/m²):

```python
import cdsapi

cdsapi.Client(url="https://ads.atmosphere.copernicus.eu/api").retrieve(
    "cams-solar-radiation-timeseries",
    {
        "sky_type": "observed_cloud",
        "location": {"latitude": 52.5, "longitude": -1.9},
        "altitude": ["-999."],
        "date": ["2015-01-01/2015-12-31"],
        "time_step": "15minute",
        "time_reference": "universal_time",
        "data_format": "csv",
    },
    "cams15_52.5_-1.9_2015.csv",
)
```

**The GSP group outlines, from NESO:**

```bash
curl -L -o dno_licence_areas.geojson "https://api.neso.energy/dataset/0e377f16-95e9-4c15-a1fc-49e06a39cfa0/resource/1c6a7dc0-1b6c-443a-bc67-5f7125649434/download/gb-dno-license-areas-20240503-as-geojson.geojson"
```

**The bank holidays of England and Wales, Scotland, and Northern Ireland, from GOV.UK:**

```bash
curl "https://www.gov.uk/bank-holidays.json"
```

**MIDAS Open station weather** needs a free CEDA account; the [MIDAS Open user
guide](https://help.ceda.ac.uk/article/4982-midas-open-user-guide) gives the archive paths, and
`studies/weather_downloads/fetch_midas_open.py` in the production repository is the script that
fetched the 38 stations on disk. **The census populations** come from the ONS geoportal (output
areas of England and Wales, with population-weighted centroids) and from National Records of
Scotland (output areas of Scotland); GB part 1's download script will name the exact files.
