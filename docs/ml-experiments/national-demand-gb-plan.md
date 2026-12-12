# Plan: adapting our demand forecast to Great Britain's national demand

**This page plans a series of experiments that ask whether the neural network behind our Primary
substation demand forecast, rebuilt for the 14 Grid Supply Point (GSP) groups of Great Britain (GB),
can forecast GB's electricity demand a day ahead as accurately as the National Energy System
Operator (NESO) does.** The series follows the [France national demand
series](national-demand-france-plan.md) and reuses its code, with a short list of settings that say
where GB's data live. GB part 1 builds the data, scores NESO's own day-ahead forecast and a
published statistical model (the GAM, defined under [Terms used on this
page](#terms-used-on-this-page)), and measures how small a difference the later parts can detect. GB
part 2 trains K1, our demand neural network, on GB and its 14 GSP groups. GB parts 3 and 4 repeat
two neural networks from the French series, and run only if the French results call for them. The
first is an axial-attention network, which reads the last 14 days of demand as a grid. The second is
a regional summation network, which reads the forecasts for the 14 GSP groups and learns how to
combine them.

**Nothing runs until the series plan has had its review.** No experiment id is reserved yet, and the
project's experiment scheduler must also give each part a compute slot. The maintainer, who reviews
and merges this repository's changes, reviews the design choices that are still open; each place
where one applies is marked *working decision* and links to [Design choices still open for
review](#design-choices-still-open-for-review).

**We thank NESO and Elexon for publishing the data this plan rests on.** NESO publishes every issue
of its day-ahead demand forecast, the national demand measured in real time, and its own estimates
of the solar and wind generation inside the distribution networks. Elexon, which runs electricity
settlement in Great Britain, publishes the settled energy that each GSP group takes from the
transmission system. The licence of each source is quoted under [The data and their
licences](#the-data-and-their-licences). This page is written for a reader who knows electricity
demand well and need not know neural networks, so the next section defines each term of the project
that the page uses before its own section reaches it.

## Terms used on this page

**Each term below is used on this page before its own section reaches it, so each is defined once
here.**

- **Origin:** the time at which a forecast is issued. Every input to the forecast must have been
  published before its origin.
- **Twin:** a second version of a forecast, issued at a different origin from the headline forecast.
- **Arm:** one variant of a forecast or neural network that the series compares with the others.
- **K1:** the name of our demand neural network, the one behind the Primary substation forecast. Its
  training recipe is that of [experiment 710 (an ENS-only, one-shot training
  recipe)](00710-ens-only-one-shot-training-recipe/result.md).
- **GAM:** a generalised additive model, a statistical model that adds smooth curves of its inputs.
  Here the GAM carries a Kalman filter, a method that corrects the forecast each day from the newest
  measured demand.
- **Pre-training:** fitting a neural network first on a long record of past weather and demand, then
  fitting it on the weather forecasts it will read.
- **ECMWF and ENS:** the European Centre for Medium-Range Weather Forecasts (ECMWF) publishes ENS,
  an ensemble of 51 members. Each member is one slightly different run of the same weather forecast.
- **ERA5:** ECMWF's fifth-generation reanalysis, a record of past weather rebuilt from observations
  with one fixed forecasting system.
- **CAMS:** the Copernicus Atmosphere Monitoring Service, the source of the sunlight (irradiance)
  estimates used here.
- **Fold:** one test month. The forecasts for the month come from a neural network refitted on data
  that end before the month.
- **Seed:** one random starting point of a neural network. An arm run with 3 seeds is trained 3
  times.
- **Chain:** one training run of a neural network through its two or three fitting steps, for one
  fold and one seed.
- **GPU-process-hours:** the unit of compute on this page, hours of one training process on a
  graphics processor.
- **Stop line:** the amount of compute at which a part stops and waits for review.
- **Contrast:** one planned comparison between two forecasts, such as K1 minus the GAM.
- **Screen months:** the 4 test months, one per season, on which the exploratory arms are read.
- **Sealed block and prospective block:** months held back from every design decision and scored
  once, at the end. The sealed block is June to November 2026, and the prospective block is the
  winter from December 2026 to February 2027.
- **Look-ahead:** the use of information that had not been published at the forecast's origin.
- **Probe:** a quick check run on existing files while writing this plan.
- **Production:** our live forecasting service, which lives in the `nged-substation-forecast`
  repository.
- **Dynamical:** a company that republishes ECMWF's ensemble forecasts as a public store of files.
- **Experiment scheduler:** the role in the project that assigns compute slots to experiments.

## The question and NESO's day-ahead forecast as the benchmark

**Every headline score in the series is the error of a forecast of the next British calendar day's
demand.** The forecast is issued at 09:00 UTC on the day before, scored against NESO's initial
national demand outturn (INDO), and set beside NESO's own day-ahead forecast of the same hours.
NESO's day-ahead forecast is the forecast that every user of national demand forecasts already has,
so it is the natural benchmark. The series also forecasts each GSP group's demand, and favours
designs that would extend from 14 GSP groups to every GSP in Great Britain.

**NESO's day-ahead forecast of national demand had a mean absolute error (MAE) of 749 MW against
INDO on half-hourly values over the 13 months from September 2025 to September 2026, about 2.9% of
mean demand.** The figure is a probe run while planning, on the half-hourly forecasts and outturns
already on disk, taking for each half-hour the newest forecast published by 09:00 UTC on the day
before. NESO's own forecast-performance file gives half-hourly MAEs of 598 to 679 MW for the
calendar years 2022 to 2025, and 756 MW for 2026 to 12 December. The series scores hourly values
(see [Three forecast issue times, one of them the
headline](#three-forecast-issue-times-one-of-them-the-headline)). Averaging 2 half-hours lowers an
MAE, so the series' hourly scores are not comparable with NESO's half-hourly figures. GB part 1
prints NESO's MAE on both and rebuilds the benchmark over the whole development window.

**The closest published work we found is [de Vilmarest, Browell, Fasiolo, Goude, and Wintenberger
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
(TSDF) forecasts TSD.** In the planning probe, the NDF issued by 09:00 UTC on the day before was 41
MW too high on average against INDO. The TSDF issued by the same time was 2,083 MW too low on
average against ITSDO, with an MAE of 2,171 MW. Interconnector exports explain most of that gap.
Most of the next day's interconnector flows follow from the European day-ahead auction. The results
appear after the gate closes at 12:00 Central European Time, which is 11:00 UTC in winter and 10:00
UTC in summer. The auction result is therefore unknown at the 09:00 UTC origin, and a forecast of
TSD would be mostly a forecast of the auction result, so the series forecasts ND.

**INDO is the scoring truth, and NESO's settlement-based ND is not.** NESO's forecast-performance
file scores NESO's day-ahead forecast against an outturn that equals INDO in every half-hour of the
13 months probed, once the file's time stamps are aligned (see [NESO's forecast
issues](#neso-publishes-a-day-ahead-issue-at-0845-local-time)). The settlement-based ND differs
from INDO by a mean of +28 MW and a mean absolute difference of 49 MW over January to November
2026, and NESO may revise the settlement-based ND months later. A target that is revised later
would leak information into training rows that a forecaster at the origin never had. Pre-training
may use revised values, so pre-training reads the settlement-based ND, which reaches back to 2001.

### How far back each demand series goes

**NESO's settlement-based ND is the longest usable demand series, starting on 1 January 2001, so
pre-training reaches back to 2001.** INDO starts in March 2016 and the regional series in May 2018.
Each first date below comes from reading the data on 12 December 2026, not from documentation:

| Series | First date | How the probe found the date |
|---|---|---|
| NESO's settlement-based ND (historic demand data) | 1 January 2001 | Downloaded all 26 yearly files, 2001 to 2026; the `ND` column is filled in every half-hour of every year |
| INDO (Elexon) | 23:30 to 00:00 UTC on 29 February 2016, the only half-hour of that day; complete days from 1 March 2016 | Queried Elexon's outturn endpoint day by day: no rows on 1 January, 15 January, 1 February, or 15 February 2016; one row on 29 February; 48 rows on every day of March 2016 except the clock-change day (46) |
| AGV (Elexon's regional demand series, defined under [The GSP groups and Elexon's settlement runs](#the-gsp-groups-and-elexons-settlement-runs)), all 14 GSP groups | 5 May 2018, in the DF run (the runs are explained under [How Elexon's settlement runs work](#how-elexons-settlement-runs-work)) | Downloaded every AGV zip Elexon publishes (publication years 2020 to 2026) and took the earliest settlement date of each run; Elexon serves no zip before 2020 (the URLs for 2016 to 2019 return 403), and the open settlement data page links none |

**NESO's settlement-based ND is the same measure as INDO, revised.** Over the months of overlap
probed (March 2016 to March 2017, and one month each in 2018, 2020, 2022, 2024, and 2025), the
monthly mean of INDO minus the settlement-based ND runs from -98 to +8 MW, and the ratio of the two
from 0.997 to 1.0004. Two windows stand out. From 29 February to 26 March 2016, INDO sits about 100
MW below the settlement-based ND every day, and the two agree within 25 MW on most days from 27
March 2016, the first day of British Summer Time. January 2024 shows the same offset of about 95 MW.
GB part 1 extends the month-by-month comparison to every month from March 2016 and lists every month
whose mean difference exceeds 50 MW. Before 2016 there is no INDO to compare with, so GB part 1
checks the settlement-based ND for steps instead. The demand outside England and Wales (`ND` minus
`ENGLAND_WALES_DEMAND`) falls smoothly from about 4,400 MW in January 2005 to 3,756 MW in April
2005, the month the British electricity market took in Scotland. The probe therefore found no step
at that change.

## When each forecast is issued: NESO's issue times and ours

### NESO publishes a day-ahead issue at 08:45 local time

**NESO publishes one day-ahead issue each morning at 08:45 British local time, covering 05:00 on the
target day to 05:00 on the day after, so NESO's forecast of the whole target day exists by 09:00 UTC
all year, according to Elexon's publication times.** The planning probe read every issue of the NDF
from September 2025 to September 2026.

**NESO also publishes a rolling issue about every 30 minutes, and two issues together cover the
whole target day.** A rolling issue published before 11:47 local time covers the half-hours from its
publication to 05:00 local time the next morning. A rolling issue published from 11:47 local time
onwards covers the half-hours to 05:00 local time on the morning after. The extra issue at 08:45
local time (08:45 UTC in winter, 07:45 UTC in summer) covers the 48 half-hours from 05:00 on the
target day. The newest rolling issue covers the half-hours from midnight to 05:00 on the target day.
At 09:00 UTC on the day before, the two issues together cover every half-hour of the target day on
394 of 395 days. At 08:00 UTC they cover the whole day on 240 of 395 days, the summer days, when the
08:45 local issue appears at 07:45 UTC.

**In winter, the 08:45 local issue may not be public by 09:00 UTC, and that uncertainty can only
favour NESO's benchmark.** Elexon's `publishTime` for the issue may be the nominal issue time rather
than the moment the issue reached the public. NESO's forecast-performance file stamps the same
values about 48 minutes later in winter, at about 09:33 UTC. If the issue becomes public after 09:00
UTC, the benchmark at the 09:00 UTC origin holds a forecast that a buyer did not yet have, so the
benchmark would look better than it was in practice, never worse. Two steps bound the effect:

- **A live capture before the rows are frozen.** GB part 1 polls Elexon's NDF endpoint once a
  minute from 08:50 to 09:05 UTC on at least 5 winter weekdays, and records when the 08:45 local
  issue first appears and the `publishTime` it carries.
- **A pre-registered 09:30 UTC sensitivity row.** Every arm's 09:00 UTC forecasts are also scored
  against NESO's newest issue published by 09:30 UTC. The row costs no fit, and tells the reader
  whether a verdict against NESO survives a benchmark 30 minutes fresher than the origin.

**NESO's day-ahead forecast improves between 09:00 and 12:00 UTC: in the probe, the newest issue by
12:00 UTC scored 707 MW against 749 MW for the newest issue by 09:00 UTC.** The rolling issue at
11:47 local time is the first rolling issue to cover the whole target day, and later rolling
issues refine the 08:45 values.

**NESO's forecast-performance file labels its times differently from Elexon's data service, so GB
part 1 takes every issue time from Elexon.** In the file's summer months, the half-hour stamps are
local times labelled as UTC. Each forecast in the file equals the value of an Elexon issue published
about 48 minutes before the file's `Publish_Datetime` in winter, and about 108 minutes before in
summer. The file's publication times also change over the years (10:45 local time in most rows of
2021 to 2024, 09:33 local time in most rows of 2026). [The first question for
NESO](#two-questions-for-neso-and-elexon) asks which issue the file scores.

### Three forecast issue times, one of them the headline

**The headline origin is 09:00 UTC on the day before, and two further origins measure what an
earlier and a later issue time change** ([*working
decision*](#design-choices-still-open-for-review)). In the table, D is the target day and D-1 the
day before, and ENS is defined under [Terms used on this page](#terms-used-on-this-page). Each
origin is a time at which every forecast in a row is issued:

| Origin | NESO benchmark | ENS run read | Who runs it |
|---|---|---|---|
| 09:00 UTC on D-1 (headline) | Newest issue by 09:00 UTC: the 08:45 local issue and the newest rolling issue; a sensitivity row uses the newest issue by 09:30 UTC | 00:00 UTC run of D-1 | Every arm |
| 12:00 UTC on D-1 (twin) | Newest issue by 12:00 UTC, including the 11:47 local issue | 00:00 UTC run of D-1 | The GAM, `K1-12`, and the finalist |
| 08:00 UTC on D-1 | None in winter; summer days only, in a side table | 00:00 UTC run of D-2 | The GAM only, for comparison with France |

The ENS table on disk holds the 00:00 UTC runs only, so the 12:00 UTC origin reads the same run as
the 09:00 UTC origin and gains only 3 hours of measured demand.

**A 09:00 UTC forecast can read the 00:00 UTC ENS run of D-1 on most days, provided production
ingests that run by about 09:00 UTC.** The arrival time that matters is when the run is complete in
Dynamical's store, and GB part 1 takes it from the store's own commit times. The commit history of
Dynamical's ENS store (`dynamical-ecmwf-ifs-ens`, Icechunk branch `main`), read on 12 December 2026
for every commit from 23 October to 12 December 2026, shows a daily "Expand dataset" commit at 08:05
UTC, which adds the day's 00:00 UTC run, followed by an "Update at" commit that completes it. On 36
of those 51 days the first "Update at" commit came between 08:15 and 08:40 UTC. On the three days
checked (23 October, 24 November, and 8 December), the store at that commit holds the day's run with
2 m temperature, 925 hPa temperature, and short-wave radiation over Great Britain complete for
ensemble member 0. Some days carry a second expansion and completion later the same day (at 11:15
UTC on 23 October, 09:01 UTC on 22 November, and 11:06 UTC on 24 November, for example), which
rewrites the same run without changing those three variables over Great Britain. The other 15 runs,
those of 3 to 17 November, were added together by one expansion on 17 November and completed at
15:08 UTC that day, after an outage that began with a rebuild of the store's archive on 2 November.

**On a day whose ENS run of D-1 is late or missing, the 09:00 UTC origin falls back to the newest
run committed before 09:00 UTC.** GB part 1 applies that fall-back run by run from Dynamical's
commit times, and reports how many days it moves. Production's publication delay for a weather run
(the constant `NWP_PUBLICATION_DELAY_HOURS`) is 9 hours, which matches the rule. Dynamical's
[dataset page](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) states no
target publication time, and its [pipeline status page](https://dynamical.org/status/pipeline/)
showed no data when read on 12 December 2026. ECMWF's
[dissemination schedule](https://confluence.ecmwf.int/display/DAC/Dissemination+schedule) starts
pushing the 00:00 UTC ENS steps to its own dissemination users between 06:40 and 07:40 UTC, which is
consistent with Dynamical finishing at about 08:30 UTC. That schedule covers ECMWF's push service,
not the ECMWF Open Data feed Dynamical copies.

**Production's ENS ingest commits each run at about 10:32 UTC, but only because production makes one
forecast a day, at midday.** The ingest time is a fact about production's cadence, not about when
the data arrives. A 09:00 UTC GB forecast would need the ingest moved to about 09:00 UTC.

**The 09:00 UTC origin makes the GB headline comparable with France's 09:00 UTC twin, not with
France's 08:00 UTC headline.** In France the 09:00 UTC twin was the like-for-like comparison with
RTE (Réseau de Transport d'Électricité, France's transmission operator) in winter. The twin's
forecasts scored 18 to 24 MW below the 08:00 UTC forecasts in experiments 778 (France: data,
benchmarks, GAM) and 779 (France: K1 network), because the twin reads a fresher weather run. A GB
result should therefore be set beside France's 09:00 UTC rows. The 08:00 UTC origin runs only for
the GAM in GB part 1, so the two countries can be compared at the French headline's origin for a few
CPU-hours of extra computation.

**The target day is the British calendar day in local time, 48 half-hours, or 46 and 50 on the days
the clocks change.** Elexon's settlement day is the same local day.

**Every score is on hourly values, each the mean of an hour's 2 half-hours, for the target, NESO's
forecast, and every arm alike** ([*working decision*](#design-choices-still-open-for-review)). The
French code assumes hourly rows in about 40 places, across the table builder of experiment 778
(France part 1: data, benchmarks, and the GAM), which has 1,690 lines, and the world builder of
experiment 779 (France part 2: the K1 network), which has 1,084 lines. The places are a 1-hour grid,
one row per local hour, 1-hour cutoffs in the look-ahead test, and one GAM per hour of the day (24
GAMs that would become 48). By our estimate, changing those places, re-running the tests, and
repeating the two Opus code reviews would take more than a day, which is the limit the project's
experiment scheduler set, so the series builds hourly rows. A target day has one row per local hour,
24 rows, or 23 and 25 on the days the clocks change. Averaging the target and the benchmark the same
way keeps the comparison fair. A half-hourly version is listed under [New code](#new-code), for the
step from GSP groups to all GSPs.

## Embedded solar and wind

**Great Britain's national demand is measured at the transmission system, so the output of solar
panels and wind turbines inside the distribution networks lowers ND when the sun shines and the wind
blows.** NESO's [embedded wind and solar
forecasts](https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts) estimate that the
solar capacity inside the distribution networks grew from 22.4 GW to 25.0 GW during 2026, and that
the solar output reached 16.5 GW, against a mean ND of about 26 GW. NESO's estimate of embedded wind
capacity was 5.9 to 6.4 GW. Embedded generation also nets off French demand, but the GB share is
larger, so the series gives the neural networks four inputs for embedded generation and keeps ND as
the target:

- **ENS short-wave radiation and 100 m wind for each GSP group.** The 100 m wind components are
  already in the ENS table on disk, unlike in the French download.
- **NESO's embedded solar and wind capacity, as known at the origin.** NESO's archive of its
  embedded solar and wind forecasts, from 2019, records each issue's `Forecast_Datetime` and the
  capacity the issue assumed. The neural networks read the capacity from the newest issue published
  before the origin, and the solar and wind columns are also offered multiplied by that capacity.
  Pre-training rows from 2001 to 2018 read the `EMBEDDED_SOLAR_CAPACITY` and
  `EMBEDDED_WIND_CAPACITY` columns of NESO's historic demand data (in the file for 2015, solar
  capacity rises from 5,994 MW to 9,063 MW, and wind capacity stays near 4,000 MW). Those columns
  hold NESO's capacity as stated today, not as known at each origin, so they feed pre-training only.
  The wind columns start in 2007, so earlier rows hold the first value of 2007 with an indicator
  column; the solar capacity before 2010 is zero.
- **A control for the capacity input.** [Experiment 755 (GSP PV capacity: three methods and a
  capacity-scaled solar test)](00755-gsp-pv-capacity-three-methods-and-s-cap-test/result.md) found a
  gain from multiplying the solar input by installed capacity at one GSP, and a version that used
  wrongly timed capacity values gained as much. GB part 2 therefore tests the capacity input with a
  control.
- **NESO's own embedded solar and wind forecasts, from the newest issue before the origin**, as an
  arm of GB part 2. NESO's forecasts carry information that NESO had at the origin and the ENS run
  of D-1 may not.
- **Fixed per-group weights for the short-wave column, from PV_Live's installed solar capacity**,
  published by Sheffield Solar. PV_Live is Sheffield Solar's estimate of solar output and installed
  capacity for Great Britain. PV_Live revises its capacity history as late registrations arrive, so
  the history served today is not what a forecaster knew. Each group's weight is the group's share
  of PV_Live's national capacity on 1 January 2020 as served at download, held fixed for every row.
  A fixed share cannot carry growth that happened after an origin. GB part 1 reports how far the
  shares move between 2020 and 2026 in today's vintage.

**The time stamps of NESO's embedded files need checking before any capacity is read.** In NESO's
historic demand data, each settlement period is numbered within the local day. In the embedded
forecasts, `TIME_GMT` marks the end of each half-hour in UTC. Whether the archive's
`Forecast_Datetime` is UTC or local time cannot be told in winter, when the two agree. GB part 1
therefore compares `Forecast_Datetime` with the first half-hour that each summer issue covers in
2026, because an issue covers the half-hours from its publication onwards.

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

**AGV is signed, and North Scotland (`_P`) exports to the transmission system in more than a third
of its half-hours.** In the SF run from September 2025 to September 2026, `_P` took a negative
volume in 36.8% of half-hours, down to -731 MW, with a mean of 85 MW. South West England (`_L`)
exported in 2.0% of half-hours, and South Wales (`_K`), the East Midlands (`_B`), and South and
Central Scotland (`_N`) in under 0.2%; the other 9 groups never exported. The group means run from
85 MW (`_P`) to 2,852 MW (`_A`). The regional target therefore keeps AGV's sign. No table reports a
mean absolute percentage error (MAPE) for `_P`, whose demand crosses zero, and the regional tables
report each group's MAE in MW and as a share of the group's mean absolute demand.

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

**Between runs, about two in five half-hours change, by a few MW on group means of 85 MW to 2,852
MW.** In the same files, 41% of group half-hours changed from II to SF, by a mean absolute 3.2 MWh
(6.4 MW), and 38% changed from SF to R3, by a mean absolute 2.8 MWh (5.5 MW).

**The earliest settlement day of each AGV run follows from the zips, the earliest of which hold the
runs published from 1 September 2020.** The zips hold each run from its earliest settlement day
onwards, with all 14 groups on every day and no gap:

| Run | Earliest settlement day |
|---|---|
| DF | 5 May 2018 |
| RF | 16 July 2019 |
| R3 | 30 January 2020 |
| R2 | 12 May 2020 |
| R1 | 15 July 2020 |
| SF | 11 August 2020 |
| II | 26 August 2020 |

A regional training target before August 2020 therefore reads a late run (DF, RF, or R3) even in a
fold where a forecaster would have had an earlier run. Every training cutoff in the series, the
folds of 2022 included, falls after December 2021. By then, the zips hold a run of every settlement
day from May 2018, so the rules below find a run for each of those days.

**Elexon's grid-supply-point files mark which half-hours are estimated rather than metered, but the
group-level AGV flag does not mean the same.** [Experiment 773 (a survey of Elexon's estimated GSP
values)](00773-gsp-elexon-estimate-survey/result.md) read the per-GSP flows (data flow CDCA-I030)
for 371 GSP ids from December 2021: in the latest run, 1.7% of half-hours carry the estimate flag
`T`, 2.8% in the first run, and the share falls as the run gets later. The AGV files flag `T` on 78%
to 90% of rows in every run, so the AGV flag cannot mark estimated meter readings, and Elexon's
published files do not document what the flag means. GB part 1 therefore sums the per-GSP flows of
each group, compares the sum with AGV, and takes each group half-hour's estimated share from the
per-GSP flags. The estimated share exists from December 2021, when the per-GSP flows on disk begin.

**A revised value leaks future information in two ways, and the series blocks both.** An input read
from a later run than the origin could see carries a correction nobody had at the origin. A training
target read from a later run than the fold's training cutoff could see teaches the network from a
more accurate history than a forecaster refitting at that cutoff had. Each AGV file carries a
`flow_run_date`, and the series treats each run as published at 00:00 UTC 2 days after that date,
the end of the day after the run. The rules:

- **Every regional input reads the newest run published before the origin.** II arrives about 4 days
  after the settlement day, so at an origin on D-1 the newest regional values are about 5 days old.
  A region's week lag (the target day's hours 7 days earlier) reads the newest run published before
  the origin where one exists, and the hours 14 days earlier otherwise; an indicator column marks
  each row that fell back to 14 days.
- **A region's day lag has no public source in time.** The day lag is therefore the national INDO
  lag multiplied by the region's ratio to INDO: the region's summed AGV divided by INDO's summed
  value over the same half-hours, across the 28 days of the newest run available. The ratio is
  signed, and the 14 ratios sum to about 0.93.
- **Every regional training target reads the newest run published before the fold's training
  cutoff**, the timestamp 00:00 UTC 3 days before the fold's first day. A target row with no run
  published by that timestamp is dropped, not filled, so each fold's last few regional training days
  are missing, as they would be for a forecaster refitting that day.
- **Every regional score reads the SF run.** SF exists for every month of the development window,
  the sealed block, and the prospective winter block within about 20 days, so every regional score
  reads the same run. GB part 1 also scores each regional benchmark on R3 for the months that have
  R3, and on the rows whose estimated share is under 5%, and reports both beside the SF scores.

**The national headline is untouched by the settlement runs, because INDO is never revised.** The
runs matter for the regional scores and for GB part 4, which reads the regional forecasts.

**A counterfactual arm assumes that NESO's live GSP data would be shared, as the French plan
assumed, and is labelled "not issuable today"** ([*working
decision*](#design-choices-still-open-for-review)). NESO measures every GSP in real time for
operating the system. The arm reads regional lags from the newest settlement run as if each value
were available 2 hours after the half-hour. The newest settlement run is more accurate than live
telemetry would be, so the arm overstates what live GSP data would add. Every table and chart that
shows the arm carries the label.

## The weather

**The weather is ECMWF ENS only, from the production ENS table already on disk, averaged over each
GSP group with population weights.** The production table holds the 00:00 UTC run of every day from
15 October 2020, all 51 members, leads 0 to 360 hours (3-hourly to 144 hours, then 6-hourly), on
1,671 cells of the H3 hexagonal grid at resolution 5 (cells of about 250 km²) covering Great
Britain. The table holds 2 m temperature, 2 m dew point, downward short-wave and long-wave
radiation, the 10 m and 100 m wind components, precipitation, total cloud cover, and four further
fields, in 384 GB.

**Each GSP group's weather is the population-weighted mean over the group, and GB part 1 builds the
weights from census output areas and NESO's licence-area polygons.** The steps, each with its
check:

- **Reproject the polygons.** NESO's licence-area GeoJSON is in the British National Grid
  (EPSG:27700, the code for that grid). GB part 1 reprojects the polygons to latitude and longitude
  explicitly and asserts that every polygon falls between 49.8°N and 60.9°N and between 8.7°W and
  1.8°E.
- **Join on the group letters through an asserted lookup.** Each polygon carries an `ID` from 10 to
  23 and a `Name` from `_A` to `_P`, and the ids do not follow the letters (id 17 is `_P`, 18 is
  `_N`, 19 is `_J`, and 20 is `_H`). The join uses the letters, and asserts the full table of 14 id
  and letter pairs.
- **Assign each output area by polygon.** Each census output area's population-weighted centre is
  assigned to the polygon that contains the centre, and to the H3 cell that contains the centre.
  GB part 1 reports the population whose centre falls inside no polygon.
- **Cross-check the polygons against Elexon's GSP groups.** Each GSP's location must fall inside
  the polygon of the group that Elexon assigns the GSP to. GB part 1 reports each GSP that does not,
  and the population of the output areas nearer that GSP than any GSP of the polygon's own group.
- **Write the weights for the ERA5 grid.** For the session that downloads ERA5, GB part 1 writes a
  Parquet file with the columns `group`, `latitude`, `longitude`, and `weight`, on the 0.25° ERA5
  grid, one row per group and grid point, the weights of each group summing to one. The groups are
  `_A` to `_P` and `GB` for the national weather.

**Each ENS variable is interpolated in time by the French series' rules, and no value is held flat
across a 3-hour window.** Each member's population-weighted value is interpolated to half-hours, the
2 half-hours of each hour are averaged, and the member spread is taken after interpolation:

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

**The 925 hPa temperature is the one ENS variable the production table lacks, and its download fits
the approved limit of 100 GB of transfer and 10 GB stored** ([*working
decision*](#design-choices-still-open-for-review)). Dynamical stores each variable in chunks of 8°
by 8° holding all 85 leads and 51 members, and a box over Great Britain from 49.5°N to 61.5°N and
8.75°W to 2.25°E touches 6 chunks per run. The French download's estimate of 2.5 to 5.6 MB per chunk
gives 34 to 76 GB of transfer for the 2,249 runs from 15 October 2020. The French store's 57.8 GB
for 8 variables over a box of similar size gives about 6 to 8 GB stored, on `/mnt/data`. The
download script measures one run first and stops before passing either limit.

**The French series added the 925 hPa temperature after a forecast miss on 7 December 2026.** On
that day the forecast of RTE, the French transmission operator, missed the outturn, and the weather
was fog under a temperature inversion (air near the ground colder than the air above).

**Pre-training and the GAM need a record of past weather back to 2001, which ENS does not have.**
The session running [experiment 789 (France ERA5 and CAMS for
pre-training)](https://github.com/openclimatefix/nged-ml-research/tree/ml-exp-789-france-era5-cams-download)
downloads both records for Great Britain once its French download is validated ([*working
decision*](#design-choices-still-open-for-review)). The maintainer asked for an arm pre-trained on
the longest history that the demand supports, beside the arm pre-trained from 2015. The longest
usable demand series, NESO's settlement-based ND, starts with the half-hour from 00:00 UTC on 1
January 2001 (see [How far back each demand series goes](#how-far-back-each-demand-series-goes)), so
the weather download starts in 2001. ERA5 reaches back to 1940, but no demand series reaches before
2001. The pre-training weather window and the pre-training demand window are separate quantities,
and GB part 2's two pre-trained arms differ only in their start:

| Window | `K1-P` starts | `K1-P01` starts | Both end |
|---|---|---|---|
| Pre-training weather, ERA5 | 1 January 2015 | 1 January 2001 | 7 days before each fold's first day |
| Pre-training weather, CAMS | 1 January 2015 | 1 February 2004, the first month of the all-sky product over Europe; earlier rows marked missing | 7 days before each fold's first day |
| Pre-training demand, national (NESO's settlement-based ND) | 1 January 2015 | 1 January 2001 | The fold's training cutoff, and never later than the ERA5 end |
| Pre-training demand, regional (AGV) | 5 May 2018; earlier rows national only | 5 May 2018; earlier rows national only | The fold's training cutoff, and never later than the ERA5 end |

- **ERA5 reanalysis**, hourly, from 1 January 2001, over the box from 48.5°N to 62.5°N and 9.75°W to
  3.25°E, the Great Britain box with a 1° margin. The variables are the 9 variables of experiment
  789 (France ERA5 and CAMS download), which are the 8 variables the K1 network reads from ENS,
  including the 925 hPa temperature, and total cloud cover, plus the two 100 m wind components, 11
  in all. The box holds 3,021 grid points (57 by 53). Over about 227,000 hours to November 2026, 11
  variables come to about 30 GB as 32-bit floats. The 14 years from 2001 to 2014, which only
  `K1-P01` reads, account for about 16 GB of the 30 GB. The historical download is the final ERA5,
  not the early release (ERA5T) that a forecaster would have read in the week after each day. The
  final values replace ERA5T about 2 to 3 months later, and the series accepts that small difference
  as a named look-ahead, a known use of information that a forecaster would not have had.
- **CAMS irradiance at a 15-minute step** at about 100 points, the population-weighted centres of 1°
  blocks of the population-weighted cells, as experiment 789 (France ERA5 and CAMS download) does
  for France. The CAMS radiation service's all-sky values start in February 2004 over the field of
  view of the Meteosat satellites, so the CAMS window starts on 1 February 2004, 3 years after the
  ERA5 window. Rows from 2001 to January 2004 read ERA5's short-wave radiation alone, with the CAMS
  columns marked missing. The service publishes irradiation in Wh/m² summed over each 15-minute
  step, so each value is multiplied by 4 to give W/m². About 800,000 steps at each of 100 points
  come to about 10 GB of CSV transfer and about 1.3 GB stored as 32-bit floats, of which the years
  from February 2004 to 2014, which only `K1-P01` reads, account for about half. GB part 1 checks
  the CAMS values at the northern points, where Meteosat views Great Britain at a low angle.
- **Met Office MIDAS Open (Met Office Integrated Data Archive System) station weather**, hourly, at
  every Great Britain station that reports temperature, for the station pre-training arm, which GB
  part 1 downloads itself. The 38 stations on disk cover 2017 to 2025; the download adds the other
  stations and 2015 to 2016. MIDAS Open is released yearly, so 2026 is not yet public, and the
  station arm pre-trains on rows to 31 December 2025.

**ERA5 is published about 5 days after real time, so every row fed by ERA5 or CAMS ends at least 7
days before the fold's first day.** The rule covers every training row and every pre-training step,
in the GAM and in the neural networks alike, and the look-ahead test asserts the rule row by row.
The 2 days of margin cover a late ERA5 release. The GAM's Kalman filter updates daily from outturns
up to the origin. The filter's updates on the days that ERA5 has not reached read the corrected ENS
temperature of the run of the day before each day, at the same leads as the forecast.

**The GAM trains on ERA5's population-weighted temperature in place of the French stations, and
forecasts from ENS corrected to ERA5's level.** MIDAS Open stops at the end of 2025, and the GAM
refits monthly through 2026. The correction is the mean of ENS minus ERA5 at each hour of the day
over the 28 days ending 8 days before the target day. For each past day in the window, the ENS
value is the forecast from the run of the day before, at the leads of 24 to 47 hours that the
09:00 UTC origin reads for its target day. An ERA5 value 8 days old at the target day is 7 days old
at the origin, which leaves the same 2 days of margin.

## Bank holidays, school holidays, and days left out of training

**The calendar is British, and differs between England and Wales and Scotland.** The date-time
encoder reads the bank holidays of each nation, the clock-change state, days from Christmas, and the
height of the sun. The national series reads the bank holidays of England and Wales. The Scottish
groups (`_N` and `_P`) read Scotland's. School holidays have no national calendar in Great Britain,
so the encoder reads a rule-based share of pupils on holiday for England, Wales, and Scotland, with
Scotland's summer break starting in late June. The French Tempo tariff columns (inputs describing
France's colour-coded tariff days) have no GB analogue and go.

**The COVID-19 lockdowns are masked from training**: 23 March to 4 July 2020, 5 November to 2
December 2020, and 6 January to 12 April 2021 in England. GB part 1 checks the Welsh and Scottish
dates and widens a window where a nation's lockdown ran longer.

**Days on which NESO expected customers to cut demand in response to a price signal get their own
slice.** NESO's forecast-performance file records an estimate of Triad avoidance (large customers
cutting demand at the expected annual peaks) on 30 to 90 half-hours a year up to 2025. NESO's
Demand Flexibility Service has paid households to cut demand on some winter evenings since November
2022, and NESO's Demand Flexibility Service dataset lists the event days. GB part 1 lists both
kinds of day, and every part reports a slice without them.

## The data and their licences

**Everything except the 925 hPa ENS temperature, ERA5, CAMS, the extra MIDAS stations, and the
longer histories is on disk.** The planning probes, run on 12 December 2026, returned the coverage
in the table.

| Input | Source and licence | What the probe found |
|---|---|---|
| INDO and ITSDO, half-hourly | [Elexon BMRS (Balancing Mechanism Reporting Service) demand outturn](https://bmrs.elexon.co.uk/demand-outturn); [BMRS data licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/) | On disk September 2025 to September 2026; the API serves values from the last half-hour of 29 February 2016, each with its `publishTime`, 30 minutes after each half-hour |
| NDF and TSDF, every issue | [Elexon BMRS day-ahead demand forecast](https://bmrs.elexon.co.uk/day-ahead-demand-forecast); BMRS data licence | On disk September 2025 to September 2026 (1,111,695 rows each); the API serves issues from mid-2021 (none on 1 June 2021, all 48 issues on 15 July 2021) |
| NESO's forecast-performance file (day-ahead forecast, outturn, Triad estimate) | [NESO data portal](https://www.neso.energy/data-portal/day-ahead-half-hourly-demand-forecast-performance); [NESO Open Data Licence](https://www.neso.energy/data-portal/ngeso-open-licence) | April 2021 to 12 December 2026, 99,905 rows; outturn equals INDO |
| NESO historic day-ahead forecasts | [NESO data portal](https://www.neso.energy/data-portal/1-day-ahead-demand-forecast); NESO Open Data Licence | From 2018, cardinal points only (the day's peaks and troughs), not half-hours |
| NESO historic demand data (settlement-based ND, TSD, embedded solar and wind with capacity, interconnector flows) | [NESO data portal](https://www.neso.energy/data-portal/historic-demand-data); NESO Open Data Licence | One file per year from 2001; 2026 runs to 21 November; `ND` in every half-hour from 1 January 2001; embedded wind capacity from 2007 |
| NESO embedded solar and wind forecasts, every issue, with capacity | [NESO data portal](https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts); NESO Open Data Licence | Archives for 2019 to 2026; 5,465,982 rows in 2021, each with its forecast time |
| Demand Flexibility Service event days | [NESO data portal](https://www.neso.energy/data-portal/demand-flexibility-service); NESO Open Data Licence | Utilisation reports by event; to download |
| AGV, every run | [Elexon open settlement data](https://www.elexon.co.uk/data/open-settlement-data/); no licence named on the page | Zips by publication year from 2020, holding settlement days from 5 May 2018 (DF run) |
| Per-GSP flows with estimate flags (CDCA-I030) | Elexon open settlement data; no licence named on the page | All 371 ids, December 2021 to December 2026, in the folder of experiment 773 (a survey of Elexon's estimated GSP values) |
| PV_Live solar by GSP group, with capacity | [Sheffield Solar PV_Live](https://www.solar.sheffield.ac.uk/pvlive/); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | GSP-group series on disk September 2025 to September 2026; the API serves the history |
| ECMWF ENS, 51 members, 00:00 UTC runs | Production table (from [Dynamical](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/)); CC BY 4.0 and [ECMWF's terms of use](https://apps.ecmwf.int/datasets/licences/general/) | 2,249 runs, 15 October 2020 to 12 December 2026, 1,671 cells, 85 leads, no 925 hPa temperature; each run complete in Dynamical's store by 08:40 UTC on 36 of 51 days checked, the other 15 late during one outage |
| ENS 925 hPa temperature | [Dynamical](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/); CC BY 4.0 and ECMWF's terms | To download: 34 to 76 GB of transfer, about 6 to 8 GB stored |
| ERA5, hourly, 2001 onwards | Copernicus Climate Data Store, [single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) and [pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels); CC BY | To download, by the session of experiment 789 (France ERA5 and CAMS download), from 2001: about 30 GB |
| CAMS irradiance, 15-minute | [CAMS solar radiation time-series](https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries); CC BY | To download, by the session of experiment 789 (France ERA5 and CAMS download), from February 2004: about 100 points, about 10 GB of transfer |
| MIDAS Open station weather | [Met Office through CEDA](https://help.ceda.ac.uk/article/4982-midas-open-user-guide); [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) | 38 stations on disk, 2017 to 2025 |
| GSP group outlines | [NESO distribution licence areas](https://www.neso.energy/data-portal/gis-boundaries-gb-dno-license-areas); NESO Open Data Licence | 14 polygons named `_A` to `_P`, in EPSG:27700, ids 10 to 23 |
| Population of census output areas | [Office for National Statistics](https://geoportal.statistics.gov.uk/) (England and Wales, Census 2021) and [National Records of Scotland](https://www.nrscotland.gov.uk/) (Census 2022); Open Government Licence v3.0, with Ordnance Survey attribution for the boundaries | To download |
| Bank holidays | [GOV.UK](https://www.gov.uk/bank-holidays.json); Open Government Licence v3.0 | To download; earlier years from a fixed rule |

**Each licence's own words, as read on 12 December 2026:**

- **Elexon's BMRS data licence** "grants You a worldwide, royalty-free, perpetual, non-exclusive
  licence to Use the BMRS Data", under which a user is free to "copy, publish, distribute and
  transmit the BMRS Data; adapt the BMRS Data; exploit the BMRS Data, including commercially". Every
  output carries the attribution "Contains BMRS data © Elexon Limited copyright and database right
  2026", with a link to the licence where possible.
- **Elexon's open settlement data page**, which serves AGV and the per-GSP flows, names no licence.
  The page says "We have provided this data for you to download and use as part of ad hoc
  analysis". Elexon's announcement of the page says that the first datasets on the page are "made
  available for free to anyone under an open data licence", and that Elexon is "working to make more
  of the datasets covered by the P114 licence available on our open Settlement data page under an
  open data licence". The maintainer accepted these terms for the AGV download of October 2026, and
  the series publishes AGV only as scores and charts of GSP groups, never as a redistributed file.
- **NESO's Open Data Licence** is "based on version 3.0 of the Open Government Licence with specific
  amendments for NESO" and grants "a worldwide, royalty-free, perpetual, non-exclusive licence to use
  the Information". Every output carries the attribution "Supported by National Energy SO Open
  Data".
- **PV_Live**: "PV_Live by Sheffield Solar is licensed under CC BY 4.0", in the words of [Sheffield
  Solar's PV_Live page](https://www.solar.sheffield.ac.uk/pvlive/).
- **ERA5 and CAMS**: the Climate Data Store's and the Atmosphere Data Store's dataset pages each
  name a "CC-BY licence".
- **MIDAS Open, the census populations, and the bank holidays** are under the Open Government
  Licence v3.0, under which a user is free to "copy, publish, distribute and transmit the
  Information; adapt the Information; exploit the Information commercially and non-commercially".
  The use in this series is permitted, so the MIDAS Open download is approved. The output-area
  boundaries also carry the Ordnance Survey attribution "Contains OS data © Crown copyright and
  database right 2026"; GB part 1 copies the exact statements from each download page into the
  write-up.

**Three quirks in NESO's historic demand data affect how the files are read.** The file for 2023
writes its years with two digits, and the reader corrects that. TSD is empty from 2001 to 2004 and
zero from January to March 2005, so TSD is usable from 1 April 2005; the series does not forecast
TSD, so the gap only affects the TSD columns of the probe. The embedded wind columns start in 2007,
and the embedded solar columns hold zero capacity until 2010.

### Two questions for NESO and Elexon

**Two questions are ready for the maintainer to send, and we would welcome NESO's and Elexon's help
with both.** The series does not depend on the answers, and records what the public files show in
place of each answer:

1. **To NESO:** which issue of the day-ahead national demand forecast does the [day-ahead
   half-hourly demand forecast performance
   file](https://www.neso.energy/data-portal/day-ahead-half-hourly-demand-forecast-performance)
   score? The file's forecasts match Elexon issues published about 48 minutes (winter) or 108
   minutes (summer) before the file's `Publish_Datetime`.
2. **To Elexon:** what does the estimate flag `T` mean in the Aggregated GSP Group Take Volume files
   (data flow CDCA-I029)? The flag is set on 78% to 90% of rows in every settlement run, while
   1.7% to 2.8% of the per-GSP half-hours (data flow CDCA-I030) carry the same flag.

## How forecasts are scored: test months, error measure, and intervals

**Each fold refits monthly and forecasts one month, the development window runs for 41 months from
January 2023 to May 2026, and the months from 1 June to 30 November 2026 are sealed** ([*working
decision*](#design-choices-still-open-for-review)). The training cutoff of each fold is the
timestamp 00:00 UTC 3 days before the fold's first day. Rows fed by ERA5 or CAMS end 7 days before
the fold's first day, and every pre-training step obeys the training cutoff and the 7-day limit.

**The first fold trains on 26 months of ENS.** The screen of each part uses 4 test months, one per
season: 2025-01, 2025-04, 2025-07, and 2025-10.

**The confirmatory test has two blocks.** The sealed block, 1 June to 30 November 2026, is 6 months
of data that exist today, and no forecast of ours is scored on them until the finalist is chosen;
the block is read once. The sealed block holds no winter, so a prospective block, 1 December 2026 to
28 February 2027, scores the finalist on a winter that had not happened when the plan was written.
**The planning probes have already read NESO's figures over part of both blocks, but no forecast of
ours.** The planning probes read NESO's day-ahead forecast and INDO over June to September 2026, and
NESO's forecast-performance file to 12 December 2026, so the benchmark side of the sealed block and
of the first 12 days of the prospective block has been seen; no forecast of ours has. The
prospective block holds 3 months, fewer than the 6 months that `studies.bootstrap` asks for, so the
block is reported descriptively on its own, and pooled with the sealed block (9 months) for the
confirmatory interval. The finalist and the GAM refit monthly through both blocks with the
development recipe.

**GB part 2 also forecasts the 12 months of 2022, so that GB part 4's summation network can train on
regional forecasts made without seeing their own month.** Those folds are never scored as a result.
The fold of January 2022 trains on about 14 months of ENS, from 15 October 2020, so the regional
forecasts of early 2022 come from a neural network with a shorter history than the scored folds.

**A row is one hour of one target day, and every arm and benchmark is scored on the same rows.** GB
part 1 fixes the rows once, from INDO and NESO's forecast alone: a row is kept where both
half-hourly values of the hour exist in INDO and in NESO's forecast at the 09:00 UTC origin. Every
arm must forecast every row; a missing forecast is a failure, not a dropped row. The 12:00 UTC rows
are the same hours under a second row-set id. The regional rows are the same hours, kept where the
group's SF value exists.

**The headline metric is the MAE of the median forecast, in MW, against INDO.** NESO publishes one
number per half-hour, so a point error is the only score we can compare with NESO's forecast. Each
table also gives the MAPE (national series and the groups other than `_P`), the MAE normalised by
mean demand, the quantile score over 11 quantiles, which approximates the continuous ranked
probability score (CRPS), and the coverage (the share of outturns below the quantile) and the
pinball loss (the standard score for a quantile forecast) at the 1%, 5%, 95%, and 99% quantiles. The
slices are the coldest tenth of target days, days with a national mean temperature below 0 °C,
winter weekdays, bank holidays, the Christmas period, the evening peak (17:00 to 18:00 local time),
the sunniest tenth of summer middays, Triad-avoidance and Demand Flexibility Service days, and each
forecast's mean error by decile of national temperature.

**Two benchmarks come from NESO's forecast.** The first is NESO's forecast as issued at the origin.
The second removes NESO's recent bias: it subtracts, hour by hour, NESO's mean error over the 28
days ending 2 days before the target day, all of which is known at the origin. In France, RTE's
forecast had a stable error at each hour against the load it was scored on, and the debiased RTE
forecast was 8% better than RTE's published forecast ([experiment 778 (France: data, benchmarks,
GAM)](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)). NESO's forecast is
scored against INDO by NESO itself, so the gap is expected to be small in GB. The debiased NESO
forecast stays because a neural network trained on INDO would otherwise look better than NESO's
forecast merely by learning a stable offset.

**Each interval resamples whole calendar months, so that errors within one month stay together, and
pairs arms on the seed.** `studies.bootstrap.bootstrap_difference_at_level` draws whole months of
the 41-month window, 20,000 times. Each part widens the intervals of its planned contrasts with the
Bonferroni correction, which makes a chance win unlikely when several contrasts are tested. Arms
pair on the seed, and a benchmark with no seed repeats once per seed. A gain also needs a t-test
over the 41 monthly differences to agree in sign at the same level. A threshold set as a share of a
benchmark's MAE is tested row by row, as in the French series. Every write-up plots the 41 monthly
differences of each planned contrast.

**Two pre-stated sensitivity analyses check the month bootstrap, which stays the primary interval.**
The first resamples months within each season, so every resample holds the window's mix of winters
and summers. The second resamples moving blocks of 3 consecutive months, which keeps errors that run
across a month boundary together. The two sensitivity analyses are reported beside each planned
contrast, and neither changes a verdict.

**A secondary analysis pools the French and GB contrasts of K1 against the GAM.** Each month's
difference is expressed as a share of the GAM's MAE, and the 24 French and 41 GB months are
resampled by month within each country. The pooled interval is reported descriptively and sets no
verdict.

**A contrast is supported when the upper bound of its interval lies below the threshold and the
t-test agrees in sign; the rule is the French series' rule.** For a contrast with a threshold, such
as an arm against 0.98 times a reference:

- **Supported:** the upper bound of the interval of the arm minus the threshold times the reference
  is below zero, and the t-test agrees in sign.
- **Small gain:** that interval contains zero, and the upper bound of the plain difference (the arm
  minus the reference) is below zero.
- **Refuted:** the lower bound of the plain difference is above zero.
- **Inconclusive:** none of the three above.

A contrast with a threshold of zero is supported, refuted, or inconclusive by the same bounds on the
plain difference.

**A look-ahead test asserts, row by row, that no input postdates the origin and no training row
postdates the fold's cutoffs.** The test reuses the look-ahead test of experiment 778 (France: data,
benchmarks, GAM) with GB's origins, and asserts these rules:

- **INDO:** each lag's per-row `publishTime` is at or before the origin.
- **NESO's forecasts:** each NDF issue's `publishTime` is at or before the origin, and each embedded
  forecast's `Forecast_Datetime`, in UTC after GB part 1's check, is at or before the origin.
- **Regional inputs:** each value comes from a settlement run published before the origin.
- **Regional training targets:** each value comes from a run published before the fold's training
  cutoff.
- **ERA5 and CAMS:** each value in a training or pre-training row is valid at least 7 days before
  the fold's first day, and each ERA5 value in the ENS correction is valid at least 8 days before
  the target day.
- **PV_Live:** no PV_Live value is an input. The fixed group shares of 1 January 2020 are a declared,
  time-invariant exception.
- **NESO's capacity for 2001 to 2018:** read from the historic demand data as stated today, in
  pre-training rows only, a declared exception.

**Each source's time-stamp convention is tested at 30-minute resolution before the look-ahead test
can be trusted.** On clear days, PV_Live's solar and NESO's embedded solar should each be symmetric
about solar noon, and a shift of half a period shows as an asymmetry of 15 minutes. The
cross-correlation of NESO's forecast with INDO should peak at a lag of zero half-hours. GB part 1
also repeats the month-by-month lag survey of experiment 778 (France: data, benchmarks, GAM) of INDO
against NESO's settlement-based ND.

## The experiments

**The planned contrasts of GB parts 1 and 2 can detect only large differences.** The French
24-month window gave a paired 98.75% interval about ±82 MW wide (9.6% of K1's MAE) for K1 against
the GAM. Scaled to 41 months and to GB part 2's 99.29% interval (Bonferroni across 7), the
half-width of a contrast between unlike forecasts is about ±7.9% of the reference's MAE, about ±55
MW at an MAE of 700 MW. The smallest effect such a contrast detects 4 times in 5 (the minimum
detectable effect) is about 1.31 times the half-width: about 10% of the MAE, or 73 MW. No French
interval exists for a like pair over a full window, so the plan assumes the same width for the
contrasts between K1's variants (`K1-P`, `K1-P01`, and `K1-L`),
and GB part 1 replaces every assumed width with a measured one. The sealed and prospective blocks
pooled (9 months, 6 contrasts at 99.17%) give a half-width of about ±17%.

### GB part 1: data, benchmarks, and the statistical model (GAM)

**GB part 1 asks whether the GAM with a Kalman filter, given only what is known at 09:00 UTC on the
day before, comes within 25% of NESO's day-ahead MAE.** Part 1 downloads the inputs, builds the
national and regional tables, the population weights, and the look-ahead test, and scores NESO's
forecast, the debiased NESO forecast, a same-hour-last-week forecast, a month-by-hour climatology,
and the GAM with and without the filter. The GAM follows the terms of experiment 778 (France: data,
benchmarks, GAM), with two GB changes: the GAM trains on ERA5 temperature, and adds a smooth term in
short-wave radiation multiplied by NESO's embedded solar capacity, because ND falls at midday by up
to 16 GW on sunny days. The positive control of experiment 778 (France: data, benchmarks, GAM)
reruns unchanged, as a regression test of the GAM code. A second check feeds the GAM ERA5
temperature in place of ENS on the development window, which bounds how much of the GAM's error
comes from the weather forecast. Part 1 prints the paired interval widths of unlike forecasts, for
parts 2 to 4.

- **Contrasts:** C1 is the GAM with the filter minus 1.25 times NESO's forecast at 09:00 UTC (the
  verdict); C2 is the GAM with the filter minus the GAM without it. Each is read through a 97.5%
  interval (Bonferroni across 2), with the verdict rule above.
- **Prediction:** the GAM with the filter has an MAE of 1.05 to 1.30 times NESO's, so C1 is
  supported or inconclusive; the filter lowers the GAM's MAE by 5% to 15%; NESO's MAE on hourly
  values is 550 to 800 MW; the debiased NESO forecast is within 3% of NESO's. A ratio outside 1.05
  to 1.30 falsifies the prediction.
- **Compute:** CPU only; 34 to 76 GB of transfer for the 925 hPa temperature and under 5 GB for the
  other sources; about 10 GB stored; under 4 CPU-hours of fitting (41 folds at 3 origins).

### GB part 2: the K1 network

**GB part 2 asks whether K1, trained on Great Britain and its 14 GSP groups, beats the GAM with a
Kalman filter on national MAE by at least 2%.** The national forecast is K1's own output for the
national series. The 2% threshold is set by the extra work of adopting K1 for Great Britain rather
than copied from France: K1 needs a GPU to refit each month, three steps per refit, the
vintage-aware regional tables, and a full review tier for each change. The GAM, by contrast, needs
INDO, ENS, and ERA5 temperature and refits on a CPU in minutes. The arms:

- **`K1`:** the recipe of experiment 710 (an ENS-only, one-shot training recipe) on 15 series, at
  09:00 UTC, 3 seeds, all folds.
- **`K1-12`:** the same at 12:00 UTC, 3 seeds, all folds.
- **`K1-P`:** the date-time and weather encoders pre-trained on ERA5 and 15-minute CAMS from 1
  January 2015, with NESO's settlement-based ND as the national target, then K1's ENS and fine-tune
  steps, 3 seeds, all folds at 09:00 UTC. The 2015 start matches the French download of experiment
  789 (France ERA5 and CAMS download).
- **`K1-P01`:** `K1-P` with the pre-training starting on 1 January 2001, the first half-hour of
  NESO's settlement-based ND, and otherwise identical. CAMS starts in February 2004, so the CAMS
  columns of the 37 months from January 2001 to January 2004 are marked missing, with an indicator
  column, and those rows read ERA5's short-wave radiation alone. From February 2004 the two arms
  read the same columns, so the contrast between them measures the 14 extra years and not a change
  of radiation source. An ERA5-only radiation input throughout was rejected because the contrast
  would then also measure the loss of CAMS.
- **Both pre-trained arms** treat rows before 5 May 2018, the first settlement day in the AGV
  files, as national only: the regional targets carry no loss and the regional inputs are marked
  missing.
- **`K1-L`:** `K1`'s stored forecasts minus their mean error at each hour over the 28 days ending
  2 days before the target day; no extra fit.
- **`K1-S`:** pre-trained on MIDAS station weather, 3 seeds, screen months.
- **Controls on the screen months, 1 seed each:** no day-of-year columns, no 925 hPa columns, no
  temperature-history columns, no embedded capacity columns, NESO's embedded forecasts added, and
  the counterfactual live GSP lags ("not issuable today").

**Seven planned contrasts share a 99.29% interval (Bonferroni across 7):**

| Contrast | Difference | Threshold | Prediction |
|---|---|---|---|
| C1 (the verdict) | `K1` minus 0.98 times the GAM with the filter | 2% | `K1`'s MAE 0% to 8% below the GAM's |
| C2 | `K1` minus NESO's forecast, 09:00 UTC | Zero | `K1`'s MAE 0% to 15% above NESO's |
| C3 | `K1` minus the debiased NESO forecast, 09:00 UTC | Zero | `K1`'s MAE 0% to 15% above the debiased forecast's |
| C4 | `K1-12` minus NESO's forecast, 12:00 UTC | Zero | `K1-12`'s MAE 0% to 15% above NESO's |
| C5 | `K1-P` minus `K1` | Zero, because production's K1 already pre-trains on ERA5 and CAMS | `K1-P`'s MAE 0% to 6% below `K1`'s |
| C6 | `K1-L` minus `K1` | Zero; post hoc, from the audit of experiment 779 (France: K1 network) | `K1-L`'s MAE 0% to 4% below `K1`'s |
| C7 | `K1-P01` minus `K1-P` | Zero | `K1-P01`'s MAE 0% to 3% below `K1-P`'s |

Each contrast is also scored at the 09:30 UTC sensitivity row where the benchmark is NESO's
forecast. The predicted gain in C1 is below the minimum detectable effect of about 10%, so an
inconclusive C1 is the likely result even if K1 is better than the GAM.

**Each contrast leads to a decision fixed now:**

- **C1:** supported or small gain makes K1 a candidate to replace the GAM for Great Britain;
  inconclusive or refuted means the GAM stays the reference, and parts 3 and 4 still run under their
  own conditions, because each tests a neural network against K1, not against the GAM.
- **C2 to C4:** reported as the headline comparison with NESO; none gates a later part.
- **C5:** supported makes `K1-P` eligible as finalist and the recipe for parts 3 and 4.
- **C6:** supported makes `K1-L` eligible as finalist and moves the proposed Kalman filter on
  K1's last layer into the next plan.
- **C7:** supported makes `K1-P01` eligible as finalist, and makes the 2001 start the pre-training
  recipe for parts 3 and 4 in place of the 2015 start; refuted or inconclusive keeps the 2015
  start, which needs half the pre-training compute. The minimum detectable effect of about 10%
  is far above the predicted gain, so C7 is likely to be inconclusive.

**`K1-S` and the six controls are exploratory, outside the Bonferroni family, and read on the 4
screen months only.** `K1-S` is read through a t interval over the 4 monthly differences of seed
means against `K1`. A full-window `K1-S` is proposed, not run, if its mean difference is below -2%
of K1's MAE and 3 of the 4 months are negative. Each control has a prediction in the style of
experiment 779 (France: K1 network):

- **No day-of-year columns:** MAE rises by 0% to 2%.
- **No 925 hPa columns:** MAE rises by 0% to 2%.
- **No temperature-history columns:** MAE rises by 1% to 4%.
- **No embedded capacity columns:** MAE rises by 0% to 3%.
- **NESO's embedded forecasts added:** MAE falls by 0% to 2%.
- **Counterfactual live GSP lags:** the national MAE falls by 0% to 2%, and the regional MAE falls
  by 3% to 15%.

A control that moves the MAE by more than 5% in either direction triggers an audit of that input
before the write-up is drafted.

- **Prediction:** as in the table and the control list.
- **Compute:** about 560 two-step or three-step chains, about 32 GPU-process-hours, stop line 42.
  `K1-P01` adds about 7 GPU-process-hours to the arms without it.

### GB part 3: the axial-attention network

**GB part 3 asks whether the axial-attention network beats K1, and runs if and only if the verdict
of experiment 780 (France: axial-attention network) is supported or a small gain.** If experiment
780 (France: axial-attention network) is refuted or inconclusive, GB part 3 does not run, and the
plan records the reason. The arms are those of experiment 780 (France: axial-attention network):

- **`M`:** the axial-attention network, reading the last 14 days as a grid.
- **`Q`:** the placebo, the same network reading 14 history days drawn at random.
- **`K`:** the learned read-out without attention.

The planned contrasts are C1 `M` minus 0.98 times `K1` (the verdict), C2 `M` minus `Q`, and C3 `M`
minus `K`, each through a 98.33% interval (Bonferroni across 3), with the verdict rule above.
Supported or small gain makes `M` eligible as finalist; C2 and C3 say whether a gain comes from the
history grid and from the attention. The prediction is copied from the result of experiment 780
(France: axial-attention network) before GB part 3 starts, scaled to Great Britain.

- **Compute if run:** 41 folds, 3 seeds, 3 arms (369 chains), about 90 GPU-process-hours at the
  French planning rate of 0.24 per chain, and a stop line of 110. The estimate is redone from the
  measured rate of experiment 780 (France: axial-attention network) once experiment 780 has run. A
  smaller version runs only `M` and `Q`.

### GB part 4: the regional summation network

**GB part 4 asks whether a small network that reads the 14 GSP-group forecasts gives a better
national forecast than K1's own.** GB part 4 runs if and only if contrast C2 of experiment 781
(France: summation network), N minus F ("the regions carry information"), has an upper bound below
zero. **Experiment 781 (France: summation network) gave C2 an upper bound of +116.4 MW, so GB part 4
does not run under this gate.** The design below is kept for the record. The audit of experiment
781 (France: summation network) found, post hoc, that a variant reading only the 12 regional
medians tied `F` and K1, and that early stopping on weeks interleaved with the training months
ranked `N` above `F` while the test months ranked it below. The design is that of experiment 781
(France: summation network), trained on GB part 2's stored forecasts from the 2022 folds onwards.
The arms:

- **`N`:** the summation network, reading K1's 14 regional forecasts and K1's national forecast.
- **`F`:** the national-only twin, the same network reading K1's national forecast alone.
- **`S`:** the scaled sum of the regional medians, with no fit.
- **`N-live`:** `N` trained and scored on K1 forecasts made with the counterfactual live GSP lags,
  labelled "not issuable today", outside the contrasts.

The planned contrasts are C1 `N` minus 0.99 times `K1` (the verdict), C2 `N` minus `F` ("the regions
carry information", supported when C2's upper bound is below zero), and C3 `N` minus `S`, each
through a 98.33% interval (Bonferroni across 3). As in experiment 781 (France: summation network),
supported and small gain both also need C2's upper bound below zero, and either makes `N` eligible
as finalist. The regional forecasts of `N` read only public regional inputs, so `N` tests public GSP
data. `N-live` needs K1 forecasts with live lags for the 41 scored and 12 unscored folds, which GB
part 2 does not make. The newest settlement run that the live lags read is more accurate than live
telemetry, so `N-live` overstates what live GSP data would add.

- **Compute if run:** 41 folds, 3 seeds, 3 arms (369 small fits), under 3 GPU-process-hours; the
  live-lag K1 forecasts, 53 folds and 3 seeds (159 chains), about 5 GPU-process-hours; about 8 in
  all, and a stop line of 11.

### Choosing the best forecast and scoring it on the held-back months

**The finalist is chosen by a rule fixed now.** `K1` is always eligible. `K1-P`, `K1-L`, and
`K1-P01` are eligible if their contrasts C5, C6, and C7 are supported, `M` if GB part 3's verdict
is supported or a small gain, and `N` if GB part 4's verdict is supported or a small gain. The
finalist is the eligible arm with the lowest development-window MAE at 09:00 UTC.

**The sealed and prospective scoring runs the finalist and the GAM once, after the maintainer
approves.** The sealed headline holds six contrasts at 99.17%: the finalist minus NESO's forecast,
minus the debiased NESO forecast, and minus the GAM with the filter, each at 09:00 and 12:00 UTC.
The interval pools the sealed and prospective blocks (9 months). The compute and the stop line
depend on the finalist:

| Finalist | Fits | Estimate | Stop line |
|---|---|---|---|
| `K1` or `K1-L` | 9 refits, 3 seeds, 2 origins (54 chains) | About 3 GPU-process-hours | 6 |
| `K1-P` | 54 chains, each pre-trained from 2015 | About 4 GPU-process-hours | 7 |
| `K1-P01` | 54 chains, each pre-trained from 2001 | About 7 GPU-process-hours | 10 |
| `M` | 54 chains at the measured rate of experiment 780 (France: axial-attention network) | About 13 GPU-process-hours at 0.24 per chain | 18 |
| `N` | The 54 K1 chains plus 54 small fits | About 4 GPU-process-hours | 7 |

### Ideas proposed, not planned

**Three ideas are proposed and not planned.** Each waits for parts 1 and 2:

- **One neural network across every GSP in Great Britain**, from the per-GSP flows of experiment 773
  (a survey of Elexon's estimated GSP values), as [experiment 771 (a GSP network pooled across many
  GSPs)](00771-gsp-network-pooled-across-many-gsps/result.md) did for 50 public GSPs, with lags from
  the public run and the counterfactual live arm. The all-GSP network is the step from 14 GSP groups
  to every GSP in Great Britain, and needs the half-hourly code.
- **A Kalman filter on the last layer of the best network**, as [de Vilmarest and Goude
  (2021)](https://arxiv.org/abs/2110.00334) adapted a neural network, if `K1-L` shows that following
  the level helps.
- **ENS runs at 06:00 UTC for the 12:00 UTC origin**, which the production table does not hold.

## What each French finding became in this plan

**Each French finding becomes a GB arm or a GB design choice.** The French experiments ran on the
same code, so a GB arm tests whether a French lead holds on a second country, with more months. The
arms `K1-L`, `K1-S`, `K1-P`, and `K1-P01` and the contrasts C6 and C7 are defined under [GB part 2:
the K1 network](#gb-part-2-the-k1-network).

| French finding | Verdict or status | GB arm or design choice |
|---|---|---|
| The GAM with a Kalman filter tied RTE, and RTE's debiased forecast was 8% better ([experiment 778 (France: data, benchmarks, GAM)](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)) | Supported (GAM within 1.25 times RTE's MAE) | GB part 1 scores the GAM with and without the filter, NESO's forecast, and the debiased NESO forecast |
| K1 scored 854 MW against the GAM's 885 MW, with an interval from 113 MW better to 55 MW worse ([experiment 779 (France: K1 network)](00779-national-demand-france-part-2-k1-network/result.md)) | Inconclusive | GB part 2's main arm, K1, on 41 months instead of 24 |
| K1's monthly mean error ran from -719 to +901 MW; the audit traced the swing to K1's monthly offset knots, because the test month holds the knot fitted on the previous month (experiment 779, France: K1 network) | Post hoc analysis by the audit | GB part 2 adds the level-following arm `K1-L` as planned contrast C6, inside the Bonferroni family; a Kalman filter on K1's output is proposed if `K1-L` is supported |
| Pre-training on station weather scored 107 MW below K1's seed 0 on the 4 screen months, and 88 MW below the mean of K1's 3 seeds; the t interval over the 4 monthly differences is -367 to +154 MW (experiment 779, France: K1 network) | Interim lead, 1 seed | GB part 2's arm `K1-S` pre-trains on MIDAS station weather, with 3 seeds on the screen months |
| ERA5 and 15-minute CAMS for France from 2015 ([experiment 789 (France ERA5 and CAMS download)](https://github.com/openclimatefix/nged-ml-research/tree/ml-exp-789-france-era5-cams-download)) | Planned; a French pre-training fit follows | GB part 2's arm `K1-P` pre-trains on ERA5 and 15-minute CAMS from 2015, on the full window; `K1-P01` starts the same pre-training in 2001 (contrast C7) |
| Daily temperature summary: K1's daily minimum and maximum (`T-mm`) against the daily mean (`T-mean`), -23 MW, interval -79 to +29 MW (experiment 779, France: K1 network) | Inconclusive | No GB arm; GB keeps K1's daily minimum and maximum, because the French intervals were 5 times the effect and a GB repeat on 6 winter months would be as wide |
| Removing the 925 hPa columns moved the MAE by +3.0% against a predicted ±1% (experiment 779, France: K1 network) | Interim; prediction failed | GB downloads the 925 hPa temperature, and GB part 2 runs the same control on the screen months |
| The calendar control (+0.7%) and the temperature-history control (+2.8%) (experiment 779, France: K1 network) | Interim | GB part 2 repeats both on the screen months |
| 210 of 214 first-step chains ran all 60 epochs (experiment 779, France: K1 network) | Check failed | GB part 2 raises the first step's cap to 100 epochs, and reports the kept epochs |
| The 09:00 UTC twin, which reads the fresher weather run, scored 18 to 24 MW below the 08:00 UTC forecasts (experiments 778, France: data, benchmarks, GAM, and 779, France: K1 network) | Measured | GB's headline origin is 09:00 UTC, built around NESO's 08:45 local issue; the 12:00 UTC origin uses NESO's 11:47 local issue |
| The axial-attention network ([experiment 780 (France: axial-attention network)](00780-national-demand-france-part-3-msa-network/result.md)) | Planned, not yet run | GB part 3 runs if and only if the verdict of experiment 780 (France: axial-attention network) is supported or a small gain |
| The summation network `N`, which read France's forecast and the 12 regional forecasts, scored 896 MW against 860 MW for the national-only twin `F` and 854 MW for K1; C2 (`N` minus `F`) was +36.1 MW, interval -35.6 to +116.4 MW ([experiment 781 (France: summation network)](00781-national-demand-france-part-4-summation-network/result.md)) | Inconclusive; audit: a post hoc variant reading only the 12 regional medians tied `F` and K1, and `N`'s held-out weeks ranked the arms wrongly | GB part 4 does not run under its gate, because C2's upper bound is above zero; if the maintainer revisits it, the French evidence points to regional medians only as inputs, and early stopping on the months after the training window |
| Two ENS runs held missing values, and one fold had 39 target hours with a missing input (experiments 778, France: data, benchmarks, GAM, and 779, France: K1 network) | Data bug, filled with the training mean | GB part 1 counts missing values in every production-table run, and drops a member with a missing value, as `studies.dp_ens_weather` does |
| ENTSO-E's French load was stamped one hour late in two windows (experiment 778, France: data, benchmarks, GAM) | Data bug, corrected | GB part 1 runs the same month-by-month lag survey of INDO against NESO's settlement-based ND |

## Design choices still open for review

**Six groups of design choices on this page are working decisions, which the maintainer reviews on
Monday 14 December 2026.** The project's experiment scheduler made each choice so that the plan
could be finished, and the page marks each place where a choice applies with a link to this section,
labelled *working decision*:

- **Origins.** The headline origin is 09:00 UTC on the day before, with a twin at 12:00 UTC. The
  08:00 UTC origin runs for the GAM only, for comparison with France.
- **Windows.** The development window runs from January 2023 to May 2026. The sealed block, June to
  November 2026, is read once. The prospective block is the winter from December 2026 to February
  2027.
- **Hourly rows.** The rows are hourly, because adapting the French code to half-hourly rows would
  take more than a day ([Three forecast issue times, one of them the
  headline](#three-forecast-issue-times-one-of-them-the-headline) gives the estimate).
- **No contact with NESO or Elexon.** The series reads public documents and published files only.
  The two questions for the maintainer to send are under [Two questions for NESO and
  Elexon](#two-questions-for-neso-and-elexon).
- **Weather downloads.** ERA5 (from 2001) and CAMS (from February 2004) for Great Britain come from
  the session running [experiment 789 (France ERA5 and CAMS
  download)](https://github.com/openclimatefix/nged-ml-research/tree/ml-exp-789-france-era5-cams-download)
  once its French download is validated. GB part 2 runs a pre-trained arm from 2015 and, at the
  maintainer's request, a second from 2001. GB part 1 downloads the ENS 925 hPa temperature, up to
  100 GB of transfer and 10 GB stored on `/mnt/data`, and MIDAS Open, whose licence allows the use.
- **The counterfactual live-GSP arm stays**, labelled "not issuable today".

## New code

**The French code takes one `CountrySettings` object per country, so most of the GB work is one new
settings object and the readers (adapters) for GB's files.** The table builder, look-ahead test,
GAM, filter, benchmarks, and scorer of experiment 778 (France: data, benchmarks, GAM) contain no
literal that names France, and the `RunSettings` of experiment 779 (France: K1 network) wraps a
country's settings. Experiments 780 (France: axial-attention network) and 781 (France: summation
network) read the tables of experiment 779. The GB code adds:

- **A GB `CountrySettings` and `CountryAdapters`**: readers for INDO, NESO's issues, AGV with every
  run, the per-GSP flows, NESO's embedded forecasts and historic capacity, PV_Live, the census
  populations, the bank holidays, the Demand Flexibility Service days, and the school-holiday rule.
  `tariff_days` is None.
- **A production-table ENS adapter**, which reads the H3 table through `delta_store.nwp` in place of
  Dynamical's Zarr stores, plus a 925 hPa download for Great Britain from the fetch script of
  experiment 778 (France: data, benchmarks, GAM) with a GB box, and a reader of each run's commit
  time in Dynamical's store.
- **A third origin name**, `12utc`, in `OriginNameType`, an NESO benchmark reader that takes the
  newest issue published by each origin, and the 09:30 UTC benchmark for the sensitivity row.
- **A live-capture script** for the NDF endpoint, run from 08:50 to 09:05 UTC.
- **Vintage-aware regional tables**: the newest settlement run published before a given timestamp,
  for lags at the origin and for targets at the training cutoff, the SF run for scoring, and the
  week-lag fallback indicator.
- **The population weights**: the reprojection, the asserted id and letter lookup, the output-area
  assignment, the cross-check against Elexon's GSP groups, and the Parquet file on the ERA5 grid.
- **Separate cutoffs for ERA5 and CAMS**, so rows fed by ERA5 or CAMS end 7 days before the fold's
  first day and the ENS correction ends 8 days before the target day, while the debiasing window
  still ends 2 days before.
- **GAM terms set per country**, so the GB GAM can add the solar term.
- **The level-following arm, the capacity columns, and NESO's embedded forecasts as columns** in the
  world builder of experiment 779 (France: K1 network), and regional masking in pre-training rows.
- **A MIDAS Open download of every Great Britain station.** The ERA5 and CAMS downloads for Great
  Britain belong to the session of experiment 789 (France ERA5 and CAMS download).
- **A half-hourly row step**, for the proposed all-GSP network only. The French code assumes
  hourly rows in about 40 places (a 1-hour grid, one row per local hour, and 1-hour cutoffs).

## Reviews and compute budgets

**Each part trains new neural networks, so each gets the full code and results review.** Opus writes
the code of each part, as for France, and a fresh Opus agent reviews the code before the first fit,
with a second review of the fixed code. Each download script gets a fresh adversarial review before
its first real run. Then come a smoke test on the real device and files, the runs, a review of the
results, the write-up, a review of the write-up against the printed report, and a prose review.
Every phase checks its review marker before it starts.

| Part | Fits | Device | Estimate | Stop line |
|---|---|---|---|---|
| GB part 1 | Downloads; 41 GAM folds at each of 3 origins; the positive control | CPU and internet transfer | 34 to 76 GB of transfer for ENS and under 5 GB for the rest, about 10 GB stored, under 4 CPU-hours | 100 GB of transfer and 10 GB stored for ENS, 8 CPU-hours |
| GB part 2 | `K1` and `K1-12`, 41 folds, 3 seeds (246 chains); `K1-P` and `K1-P01`, 41 folds, 3 seeds (246 chains); `K1-S` and 6 controls on 4 screen months (36 chains); 12 folds of 2022, 3 seeds (36 chains) | GPU | About 32 GPU-process-hours | 42 GPU-process-hours |
| GB part 3 (conditional) | 41 folds, 3 seeds, 3 arms (369 chains) | GPU | About 90 GPU-process-hours, redone from the rate of experiment 780 (France: axial-attention network) | 110 GPU-process-hours |
| GB part 4 (conditional) | 41 folds, 3 seeds, 3 arms (369 small fits); live-lag K1 forecasts (159 chains) | GPU | About 8 GPU-process-hours | 11 GPU-process-hours |
| Sealed and prospective | The finalist and the GAM, 9 refits, 2 origins | GPU | 3 to 13 GPU-process-hours, by finalist | 6 to 18 GPU-process-hours, by finalist |

**The GPU estimates are rough, and each part measures one chain before it commits.** The 214 scored
chains of experiment 779 (France: K1 network) used 2.46 GPU-process-hours, about 0.012 per chain.
The GB estimate allows 0.03 per chain for 15 series and a 100-epoch cap, 0.06 for a chain
pre-trained from 2015 (8 to 11 years of ERA5), and 0.12 for a chain pre-trained from 2001 (22 to 25
years), if each fold pre-trains afresh. A pre-trained network may be reused by later folds, never by
an earlier fold, which would lower the figure. Peak memory is under 8 GB per fit, and scoring
streams one fold at a time.

## Risks

- **NESO's day-ahead issue times may have changed during the development window.** The forecast-
  performance file shows changes between 2021 and 2026, and the probe covered only September 2025
  to September 2026. GB part 1 tabulates the issue time of the 08:45 local issue for every day from
  2023, and drops from the 09:00 UTC rows any day whose day-ahead issue came later than the origin.
- **The 08:45 local issue may reach the public after 09:00 UTC in winter.** The live capture and
  the 09:30 UTC sensitivity row bound the effect, which can only favour NESO.
- **The regional lags are days old.** Without live GSP data, the regional series lean on the
  national lag scaled by each region's ratio to INDO. The counterfactual arm measures an upper bound
  on how much the missing live data lower the regional forecasts' accuracy.
- **AGV and the per-GSP flows may not agree.** GB part 1 compares them per group and per run before
  either is trusted. [The second question](#two-questions-for-neso-and-elexon), about the meaning of
  the AGV estimate flag, is ready to send.
- **Demand fell in 2022 as energy prices rose.** The development window starts in 2023, but the
  training rows hold the fall. K1's monthly knots and the GAM's filter both follow a level change,
  and `K1-L` tests whether K1 follows it fast enough.
- **Embedded solar capacity grew by about a tenth during 2026 alone.** A neural network that learns
  the response of ND to sunshine from earlier years under-forecasts the midday dip. The capacity
  columns and their control address the risk.
- **The 925 hPa download and the production table come from different copies of ENS.** The
  production table was built from the same Dynamical source by the production pipeline, so the
  values should agree; GB part 1 compares the 2 m temperature of both on one run before mixing them.
- **The planned contrasts can detect only gains of about 10%.** The 2% threshold sits far below
  that, so GB part 2's verdict is likely to be inconclusive unless K1 is much better than the GAM.

## Practices carried over from earlier experiments

**The series follows the standing practices of the `ml-experiment` skill, with five departures.**
The French series made the same five departures, each for the same reason: no `substation_zero`
cleaning or D15 and D18 cut, no avoidable-curtailment cost, no 14-day forecast plot (each write-up
plots a winter week and a summer week instead), no synthetic-world gallery, and no load-shift
scenarios. Each part saves every fitted network, writes a per-phase time log, sends the experiment
scheduler a "fits starting" line, and stops at its stop line.

**The series follows six items of earlier advice:**

- **Keep one neural network across series** (experiment 702, per-substation versus global training
  of the modular demand network): parts 2 and 3 pool the nation with its groups.
- **Use a recency weight in the fine-tune** (experiment 710, the ENS-only one-shot training recipe):
  the 90-day half-life stays.
- **Compare with the operator's forecast after removing its recent error** (experiment 778, France:
  data, benchmarks, GAM): the debiased NESO forecast.
- **Report the cold-day, holiday, and evening-peak slices** (experiments 778, France: data,
  benchmarks, GAM, and 779, France: K1 network).
- **Give K1 a way to follow the level within a month** (experiment 779, France: K1 network): arm
  `K1-L`.
- **Raise the cap on epochs of K1's first step** (experiment 779, France: K1 network): 100 epochs.

**The series departs from two items:**

- **Experiment 751 (GSP ENS-only against ERA5 and CAMS pre-training) advises testing a longer ENS
  history before adopting it, and the networks read ENS from October 2020.** We know of no shorter
  ENS history for Great Britain that would make a fair test, for the same reason as France.
- **Experiment 735 (coast and school holiday signals in the step-5 network, part 1) advises scoring
  a holiday input against a shifted twin, and the series does not test the bank-holiday columns.** A
  forecast of British demand that omitted bank holidays would be badly wrong on bank holidays.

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
the resource ids of the other years; the historic demand data for 2015 to 2018 supply NESO's
embedded capacity for pre-training.

**AGV for every settlement run published in one year, from Elexon's open settlement data** (2020
onwards):

```bash
curl -L -o AGV_2025.zip "https://www.elexon.co.uk/open-data/AGV_2025.zip"
```

**PV_Live's solar estimate for one GSP group region** (PV_Live calls the regions PES regions, after
Public Electricity Suppliers; 0 is Great Britain; the stamps are the ends of the half-hours):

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

**ERA5 for one month over the Great Britain box, from the Climate Data Store** (the session running
experiment 789, the France ERA5 and CAMS download, runs the full download; needs a free CDS account
and the licence accepted in the account holder's name):

```python
import cdsapi

cdsapi.Client().retrieve(
    "reanalysis-era5-single-levels",
    {
        "product_type": ["reanalysis"],
        "variable": ["2m_temperature", "2m_dewpoint_temperature"],
        "year": ["2001"],
        "month": ["01"],
        "day": [f"{day:02d}" for day in range(1, 32)],
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": [62.5, -9.75, 48.5, 3.25],
        "data_format": "netcdf",
    },
    "era5_gb_2001_01.nc",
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
        "date": ["2004-02-01/2004-12-31"],
        "time_step": "15minute",
        "time_reference": "universal_time",
        "data_format": "csv",
    },
    "cams15_52.5_-1.9_2004.csv",
)
```

**The Demand Flexibility Service utilisation report, from NESO** (one row per accepted or rejected
bid, with its event date):

```bash
curl -L -o dfs_utilisation_report.csv "https://api.neso.energy/dataset/e5277fca-2a2b-4836-933b-f24a676b9ed8/resource/ed7019b0-32b7-425c-a2fb-5ba9e32733fb/download/dfs-utilisation-report.csv"
```

**The GSP group outlines, from NESO** (in EPSG:27700; reproject before use):

```bash
curl -L -o dno_licence_areas.geojson "https://api.neso.energy/dataset/0e377f16-95e9-4c15-a1fc-49e06a39cfa0/resource/1c6a7dc0-1b6c-443a-bc67-5f7125649434/download/gb-dno-license-areas-20240503-as-geojson.geojson"
```

**The bank holidays of England and Wales, Scotland, and Northern Ireland, from GOV.UK:**

```bash
curl "https://www.gov.uk/bank-holidays.json"
```

**MIDAS Open station weather** needs a free account with CEDA (the Centre for Environmental Data
Analysis); the [MIDAS Open user guide](https://help.ceda.ac.uk/article/4982-midas-open-user-guide)
gives the archive paths, and `studies/weather_downloads/fetch_midas_open.py` in the production
repository is the script that fetched the 38 stations on disk. **The census populations** come from
the geoportal of the Office for National Statistics (ONS) (output areas of England and Wales, with
population-weighted centroids) and from National Records of Scotland (output areas of Scotland); GB
part 1's download script will name the exact files.
