# Plan: adapting our demand forecast to French national demand

**This page plans a series of four experiments that ask whether the neural network behind our
Primary substation demand forecast, rebuilt for France's 12 regions, can forecast France's
electricity demand a day ahead as accurately as RTE (Réseau de Transport d'Électricité, the
operator of France's high-voltage electricity network) does.** Part 1 builds the data, scores
RTE's own forecast and a published statistical method, and measures how small a difference the
later parts can detect. Part 2 trains the K1 demand neural network, which experiment 702 kept as
the production recipe, on France and its regions. Part 3 trains the axial-attention ("multiple
sequence alignment") demand neural network of experiment 713 on the same series. Part 4 turns the
12 regional forecasts into one national forecast. Nothing runs until the series plan has had its
review and the ML research manager has given each part a compute slot.

The four experiments are:

- [experiment 778 (national demand France part 1: data, benchmarks, and a GAM with a Kalman
  filter)](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md);
- [experiment 779 (national demand France part 2: the K1 neural network on France and its
  regions)](00779-national-demand-france-part-2-k1-network/result.md);
- [experiment 780 (national demand France part 3: the axial-attention neural network on France and
  its regions)](00780-national-demand-france-part-3-msa-network/result.md);
- [experiment 781 (national demand France part 4: a network that sums the regional
  forecasts)](00781-national-demand-france-part-4-summation-network/result.md).

## The question and the bar to beat

**Every score in the series is the error of a forecast of the next French calendar day's hourly
demand, issued at 08:00 UTC on the day before, measured against ENTSO-E's actual load for France,
and set beside RTE's day-ahead forecast of the same hours.** RTE's day-ahead forecast is the
forecast a buyer of a national demand forecast already has, so RTE's forecast is the benchmark that
matters. The [France December 2026 study](../studies/france-wind-solar-demand-misses-dec-2026.md)
assumed the same 08:00 UTC issue time for RTE. No page the study found states RTE's issue time.
ENTSO-E's rules require only that the day-ahead load forecast be published 2 hours before the
day-ahead market closes, which is 09:00 UTC in winter and 08:00 UTC in summer.

**The headline result will be the best network's forecast against RTE's on Monday 7 and Tuesday 8
December 2026, beside the error over a whole year.** On the Monday, fog and low cloud made most
public weather forecasts too warm and too sunny, and RTE's day-ahead forecast fell 5.4 GW short of
midday demand. Two days are an anecdote, so every report of the two days also gives the full year's
mean absolute error. The two days sit in the sealed block below, so no design choice is tuned on
them.

**The published statistical forecasts of French demand reach about 1.3% mean absolute percentage
error (MAPE), but with inputs that a day-ahead forecast does not have, so 1.3% is an optimistic
bar.** [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527) fit one generalised
additive model (GAM) per half-hour of the day to French national demand from 2012. On their test
period from 1 September 2019 to 15 March 2020, the GAM scored 1.39% MAPE (1,085 MW root-mean-square
error). The same GAM with its effects re-weighted every day by a Kalman filter scored 1.26% (979
MW). Their GAM reads the measured national temperature, not a forecast, and the load of the whole
previous day, which a forecast issued at 08:00 UTC on the day before cannot see. The same group's
competition entry, [de Vilmarest and Goude (2021)](https://arxiv.org/abs/2110.00334), forecast in
our setting: data to 08:00 on the day before, for the whole next day, on the load of an undisclosed
location. There, a Kalman filter that adapts the coefficients of a GAM, and of the last layer of a
neural network, beat the same models without adaptation. [de Vilmarest and Wintenberger
(2022)](https://arxiv.org/abs/2104.10777) describe Viking, which also adapts the Kalman filter's
variances. [de Vilmarest, Browell, Fasiolo, Goude, and Wintenberger
(2024)](https://arxiv.org/abs/2301.10090) extend the adaptive GAM to probabilistic forecasts of
net load in the 14 regions of Great Britain's electricity network from 2014 to 2021.

**RTE's error on our rows is measured in part 1, not quoted.** The France study measured RTE's mean
absolute error at 1.39 GW over the midday hours of 144 normal winter weekdays. No figure on all
hours of all days exists yet.

## What changes from the Primary, BSP, and GSP demand forecasts

**The network architectures stay K1's and experiment 713's, the training recipe stays K1's, and
the data layer is new.** K1 reads a weather encoder, a date-time encoder, one lag encoder shared
by a one-day and a one-week lag of demand, and a mixer that outputs a mixture of three Gaussian
components, read as 11 quantiles. K1 trains in three steps: pre-training on estimates of past
weather, then training on ECMWF ensemble (ENS) forecasts, then a fine-tune whose row weights halve
every 90 days of age. A row of monthly offset knots per series, part of K1, lets the level of each
series move from month to month. No weight of an NGED-trained network carries over to France,
because every input column changes, so each part trains from scratch on French data. The changes:

- **The network trains on France and its 12 regions, with an embedding per series.** France is
  large, and a cold spell in Lille and a mild day in Marseille cancel out in a national
  temperature. Each region reads the weather over its own area. K1 pools 16 Primaries the same
  way, and experiment 702 found no gain from training each Primary alone.
- **The weather is ECMWF ENS from 15 October 2020, averaged over each region with population
  weights.** Part 1 downloads the 00:00 UTC runs from [Dynamical](https://dynamical.org/catalog/)
  for a box over mainland France: all 51 members, leads 0 to 72 hours, and 8 variables (2 m
  temperature, 2 m dew point, downward short-wave and long-wave radiation, the two 10 m wind
  components, precipitation, and the 925 hPa temperature). Each ENS grid cell gets the population
  of the communes nearest to it, and each region's weather is the population-weighted mean of its
  cells. K1's seven ensemble-spread columns become the spread across the 51 members of the
  regional means. The 925 hPa temperature minus the 2 m temperature marks an inversion, the set-up
  for fog and low cloud.
- **The forecast reads the 00:00 UTC ENS run of two days before the target day.** K1 treats the
  00:00 UTC run as available 9 hours after it starts, at 09:00 UTC, which is after an 08:00 UTC
  origin. The run from two days before covers the target day at leads of 47 to 71 hours (46 to 70
  in summer), which is why the download keeps leads to 72 hours. RTE may well use the fresher run
  of the day before, so part 2 also reports a secondary forecast issued at 09:00 UTC that reads the
  run of the day before.
- **The calendar is French.** The date-time encoder reads the 11 national public holidays, a flag
  for bridge days (a weekday between a public holiday and a weekend, which many people take off),
  the share of the population on school holiday across zones A, B, and C, days from Christmas, the
  clock-change state, and the height of the sun. K1's English bank holidays go.
- **Red days of EDF's Tempo tariff enter only as facts known at the origin.** A red day is one of
  22 winter weekdays a year on which Tempo customers pay the tariff's highest price, from 06:00 to
  22:00 French time. RTE announces the next day's colour on the morning of the day before, and the
  France study found no record of the exact time. The columns are the colour of the day before and
  the number of red days left in the season. The colour of the target day enters only if part 1
  finds that the announcement precedes 08:00 UTC.
- **The lags are fresher.** K1 reads no demand newer than 24 hours before its origin. ENTSO-E
  publishes actual load within an hour. The day lag is the 24 hours of demand ending at 06:00 UTC
  on the day before, 2 hours before the origin, and the week lag is the target day's hours 7 days
  earlier.
- **Each series is divided by its mean over the fold's training window, and every national score
  is in megawatts.** National demand runs from 30 GW to 90 GW. K1 divides each Primary by its
  capacity, which a region does not have.
- **No synthetic load shifts.** K1's fine-tune injects synthetic switching events, which move
  demand between Primary substations. A region's demand has no such switching, so the injection is
  dropped.

**The measured demand includes the output of generators that RTE does not meter, which pulls the
"demand" down when the sun shines and the wind blows.** Rooftop solar panels whose owners use the
power themselves and small wind farms on the distribution network both net off the load. The
downward short-wave radiation and the 10 m wind columns give the networks what they need to learn
both effects. The 100 m winds, which describe the output of large wind farms better, are not
downloaded in this series.

## The data

**Everything except ENS is on disk or arriving from a download that the maintainer approved on 11
December 2026.** The France study's data folder,
`data/studies/per_study/france_dec_2026_misses/` under the research checkout's data root, holds
2024 to 10 December 2026. Experiment 778's backfill, which is running, adds 2013 to 2023:

| Input | On disk | Backfill | Basis or note |
|---|---|---|---|
| ENTSO-E actual load for France, hourly | 2023 to 2026 (raw files) | 2015 to 2022 | The target of every national score |
| RTE's day-ahead forecast on ENTSO-E | 2023 to 2026 (raw files) | 2015 to 2022 | One value per hour before 2023, matching éCO2mix at minute 15 |
| éCO2mix regional consumption, half-hourly | 2024 to 2026 | 2013 to 2023 | Consolidated to August 2026, real-time after; labels 30 minutes late |
| Measured temperature at 240 stations, hourly | 2024 to 2026 | 2015 to 2023 | Météo-France; weights are each station's share of its region's population |
| Commune populations and positions | 34,380 communes | — | For the population weights of the ENS cells |
| Tempo colours and school holidays | 2024 to 2026 | — | The Tempo history before 2024 is a small fetch in part 1 |
| ECMWF ENS, 51 members, France, leads 0 to 72 h | — | 2020-10-15 to the present, in part 1 | 00:00 UTC runs only; 8 variables |

**The study's hourly ENTSO-E table fills actual load and RTE's forecast for 2026 only, so part 1
rebuilds the table from the raw files.** The raw files before 2026 are labelled in French local time,
and the actual load of February and March 2024 is stamped one hour late (the study's corrections
apply).

**The ENS download runs on the workstation, by the maintainer's ruling of 11 December 2026:
"100 GB (or even 200 GB) is fine to download on the workstation."** The ML research manager's
standing rule sends large archive downloads to a virtual machine on Amazon Web Services; the
maintainer's ruling covers this one fetch. Dynamical stores each chunk as 8° by 8° of every lead
and every member, so France needs 9 chunks per variable per run, and the transfer is about 0.4 to
0.9 TB for the 8 variables. Kept to the France box and leads to 72 hours, the store is about 40 to
80 GB. Part 1 measures one run before committing, checks the free disk first, and checkpoints every
run to disk.

## The basis and the origin time

**Every national score uses ENTSO-E's actual load, because the France study's evidence puts RTE's
forecast on the same basis.** éCO2mix's real-time consumption is 0.994 to 0.997 times ENTSO-E's
load, and éCO2mix's consolidated consumption, published months later, is 1.014 to 1.039 times.
RTE publishes its day-ahead forecast beside the real-time series, and the study found RTE's
day-ahead forecast on éCO2mix within 0.19 GW (mean absolute difference) of the copy on ENTSO-E.
Hours that ENTSO-E does not report, and hours that the ENTSO-E download filled from the hour
before, are dropped from scoring.

**RTE's day-ahead forecast is also scored after removing its recent bias, because part of its
error may be a difference of basis.** On normal winter weekdays, RTE's forecast sits 0.95 GW above
ENTSO-E's actual load at midday. A network trained on ENTSO-E's load learns no such offset, and
would beat RTE by the offset alone. The debiased benchmark subtracts, hour by hour, RTE's mean
error over the 28 days that end 2 days before the target day, all of which is known at the origin.

**The regional series sit on éCO2mix's basis, and only part 4 maps them to ENTSO-E's.** The
regional consumption is 1.4% to 3.9% above ENTSO-E's load from January to August 2026, and on
ENTSO-E's basis from September 2026. Each region is divided by its own training mean, so a
constant difference of basis does not reach the network, but a step in September 2026 does. The
step falls inside the sealed block, and parts 2 and 3 record each region's ratio to ENTSO-E's
national load by month.

**A look-ahead test asserts, row by row, that no input postdates the origin.** For every row, the
ENS run must be the 00:00 UTC run of two days before the target day or an older run, the newest
measured weather and demand must be from 06:00 UTC on the day before or earlier, and the Tempo and
holiday columns must be known at the origin. The test
prints one example row. Parts 2 to 4 reuse the test.

## Folds, rows, the metric, and the intervals

**Each fold refits monthly and forecasts one month, the development year runs from July 2025 to
June 2026, and the months from 1 July 2026 are sealed.** Training rows end at the fold's first day
minus 3 days. The screen of each part uses four test months, one per season: 2025-07, 2025-10,
2026-01, and 2026-04. A screen gives interim numbers only, and the full development year carries
every claim. The sealed block, 1 July to 10 December 2026, holds the December 2026 fog episode and
the start of the 2026 heating season. A finalist is scored on the sealed block once, after the
maintainer approves.

**Part 2 also forecasts the 24 months before the development year, so that part 4's summation
network can train on forecasts the regional network made without seeing them.** Those folds run
from July 2023 to June 2025 and are never scored as a result.

**A row is one hour of one target day, and every arm and benchmark is scored on the same rows.**
The target day is a French calendar day, so 24 hours, or 23 and 25 on the days the clocks change. A
row is kept only where ENTSO-E's actual load, RTE's day-ahead forecast, and every arm's forecast
exist. Days on which RTE's forecast is missing or zero are dropped by the study's rule, which prints
the dates it drops.

**The headline metric is the mean absolute error (MAE) of the median forecast, in megawatts.** RTE
publishes one number per hour, so a point error is the only score that compares with RTE. MAPE is
reported beside the MAE, for comparison with the papers, and so is the MAE normalised by the mean
load, which the `ml-experiment` skill requires. The quantile score (CRPS over 11 quantiles), and
the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles, describe the networks' bands,
which RTE does not publish. The tables also slice by cold days (national temperature below 3 °C),
winter weekdays, public holidays and bridge days, and the evening peak hour.

**An interval resamples 7-day blocks of target days, and seeds.** Neighbouring days share their
weather, so the bootstrap draws whole weeks, 20,000 times, through
`studies.bootstrap.bootstrap_difference_at_level`. Each part corrects its planned contrasts with
Bonferroni. Arms pair on the seed, and a benchmark with no seed repeats once per seed.

## The four experiments

**Part 1 ([experiment 778 (national demand France part 1: data, benchmarks, and a GAM with a
Kalman filter)](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)) asks whether
a re-implementation of Obst and co-authors' GAM with a Kalman filter, given only what is known at
08:00 UTC on the day before, comes within 25% of RTE's MAE.** Part 1 downloads ENS, builds the
regional and national tables and the look-ahead test, and scores RTE's forecast, the debiased RTE
forecast, a same-day-last-week forecast, a month-by-hour climatology, and the GAM with and without
the filter. The GAM is the published method that the networks must beat. Part 1 also measures the
width of a paired interval between two forecasts on these rows, which sets the smallest gain that
parts 2 to 4 can resolve. Part 1 runs on the CPU.

**Part 2 ([experiment 779 (national demand France part 2: the K1 neural network on France and its
regions)](00779-national-demand-france-part-2-k1-network/result.md)) asks whether K1, trained on
France and its 12 regions, beats the GAM with a Kalman filter on national MAE.** The national
forecast is K1's own output for the France series. The contrasts also set K1 against RTE and the
debiased RTE forecast. A control without the day-of-year column checks that the network has not
memorised the calendar.

**Part 3 ([experiment 780 (national demand France part 3: the axial-attention neural network on
France and its regions)](00780-national-demand-france-part-3-msa-network/result.md)) asks whether
reading the last 14 days of demand, weather, and calendar as a grid beats K1's two fixed lags.** The
grid's attention across days does two jobs: the network can pick the past days whose weather and
day type match the target day, and the network can follow a change in the level of demand between
two monthly refits. The Kalman filter of part 1 does the second job for the GAM. A placebo fed 14
random past days, and a learned read-out over the same 14 days without attention (experiment 713's
arm `K`), separate the two jobs.

**Part 4 ([experiment 781 (national demand France part 4: a network that sums the regional
forecasts)](00781-national-demand-france-part-4-summation-network/result.md)) asks whether a small
network that reads the 12 regional forecasts gives a better national forecast than the France
series' own output.** Weather-forecast errors are correlated across regions, so a plain sum of the
regional medians carries 12 correlated errors. In Great Britain, the national solar forecast
improved when the forecasts of the grid supply points were passed through a learned summation
network instead of being added up. Part 4 reads part 2's stored regional forecasts and trains on
the months before each test month.

**Four ideas are proposed and not planned.** Each waits for the results of parts 1 to 4:

- a Kalman filter on the last layer of the best network, as de Vilmarest and Goude adapted a neural
  network;
- the five Open-Meteo weather models (IFS, ICON-EU, ARPEGE, GFS, and AIFS) as extra columns beside
  ENS, which have forecasts only from 2024;
- a convolutional neural network that reads the ENS grid over each region instead of the
  population-weighted mean;
- each ENS member passed through the network one at a time, against the mean and spread.

## Reviews, compute, and stop lines

**Each part is a new fit, so each runs at the full review tier.** Opus writes the code of each
part, and a fresh Opus agent reviews the code before the first fit, with a second review of the
fixed code. Then come a smoke test on the real device and files, the runs, a review of the
results, the write-up, a Sonnet review of the write-up against the printed report, and a Sonnet
prose review. Every phase checks its review marker before it starts. The ML research manager gives
each part its compute slot.

| Part | Fits | Device | Estimate | Stop line |
|---|---|---|---|---|
| 778 | ENS download; 12 GAM fits | CPU and network | about 4 hours of download, under 1 CPU-hour of fitting | 12 hours of download, 4 CPU-hours |
| 779 | 36 folds, 3 seeds, plus a 4-fold, 1-seed calendar control and a 12-fold, 1-seed 09:00 UTC variant: 124 three-step chains | GPU | about 12 GPU-process-hours | 18 GPU-process-hours |
| 780 | 12 folds, 3 seeds, 3 arms: 108 three-step chains | GPU | about 10 GPU-process-hours | 15 GPU-process-hours |
| 781 | 12 folds, 3 seeds, 2 arms: 72 small fits | GPU or CPU | under 1 GPU-process-hour | 2 GPU-process-hours |

**The GPU estimates are rough, and each part measures one chain before it commits.** The French
training set holds 13 series, one origin per day, and hourly rows. Step 1 reads about 11 years of
measured weather, about 52,000 series-days, and step 2 about 6 years of ENS, about 28,000
series-days. K1's own step 1 read 7 to 8 million rows. Experiment 771's pooled grid supply point
network trained at about 0.0055 GPU-process-hours per chain without step 1. The estimates allow
about 0.1 GPU-process-hours per three-step chain for K1 and 0.1 for the axial-attention network.
Peak memory is under 8 GB per fit. Part 2 starts only after part 1's verdict, and parts 3 and 4 only
after part 2's.

## Standing practices

**The series follows the `ml-experiment` skill's standing practices, with five departures, each
forced by the French data:**

- **No `substation_zero` cleaning and no D15 or D18 cut**, because those rules belong to NGED's
  Primaries. The France study's corrections of ENTSO-E's and éCO2mix's time stamps apply instead,
  and `docs/ml-experiments/data-processing.md` gets an entry for each.
- **No avoidable-curtailment cost**, because the cost is defined for NGED's flexibility contracts.
  The tails are reported.
- **No 14-day forecast plot**, because the horizon is the next day. Each write-up plots a winter
  week and a summer week of forecasts against measured demand, and the training and validation
  losses of one fold and seed per arm.
- **No synthetic-world gallery**, because no data are simulated.
- **No load-shift scenarios**, because national and regional demand have no load-shift events.

**Each part saves every fitted network, writes a per-phase time log, sends the manager a "fits
starting" line, and stops at its stop line.**

## Earlier advice this plan follows

- **Keep one network across series** (experiment 702): parts 2 and 3 pool France with its regions.
- **Use a recency weight in the fine-tune** (experiment 710): the 90-day half-life stays.
- **A longer history of weather forecasts may help** (experiment 751, interim): step 2 reads ENS
  from October 2020.
- **Score a learned read-out without attention before crediting attention** (experiment 713): part
  3's arm `K`.
- **Score a calendar input against a twin** (experiment 735): part 2's calendar control tests the
  day-of-year column. The holiday columns themselves are not tested, because no French forecast
  could omit them.
- **Size the screen for the smallest gain worth having** (experiments 702 and 752): part 1 measures
  the interval width before parts 2 to 4 fix their thresholds.

**The plan departs from no earlier advice.** XGBoost appears nowhere, following the maintainer's
decision of 2 November 2026.
