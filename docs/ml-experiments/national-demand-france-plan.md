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
day-ahead market closes, which is 09:00 UTC in winter and 08:00 UTC in summer. Every part
therefore also scores a twin forecast issued at 09:00 UTC, which reads the fresher ENS run of the
day before; in winter the twin is the like-for-like comparison with RTE.

**The headline result will be the finalist's error against RTE's over the whole sealed block, 1 July
to 10 December 2026, with Monday 7 and Tuesday 8 December 2026 shown as a labelled case study.** On
the Monday, fog and low cloud made most public weather forecasts too warm and too sunny, and RTE's
day-ahead forecast fell 5.4 GW short of midday demand. The two days were picked because RTE missed
them, so any independent forecast is likely to look better there by chance alone; the two days
therefore illustrate the result and never carry it. The two days also shaped the design: the 925
hPa temperature column was chosen because fog under an inversion caused the miss, so part 2
scores a control without the 925 hPa columns on the sealed block too.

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

**Part 1 found that the GAM with a Kalman filter ties RTE, so the debiased RTE forecast is the
stricter comparison for parts 2 to 4.** Over all 17,514 hours of the 24 development months, RTE's
day-ahead forecast scored an MAE of 884 MW, the GAM with a Kalman filter 885 MW, and RTE's forecast
with its 28-day mean error at each hour removed 817 MW, as [experiment
778](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md) reports. A neural
network that beats the GAM therefore also beats RTE by about as much, and only the contrast against
the debiased RTE forecast tests a gain beyond a correction for each hour. The GAM falls behind RTE
on cold days, on public holidays, and at the evening peak, so each part reports those slices.
Paired 95% intervals on these rows have half-widths of 55 to 64 MW (about 7% of the MAE) between
the GAM with a Kalman filter and RTE's forecasts, and about 90 MW (10%) between the GAM with and
without the filter.

## What changes from the Primary, BSP, and GSP demand forecasts

**The network architectures stay K1's and experiment 713's, the training recipe is experiment
710's ENS-only version of K1's, and the data layer is new.** K1 reads a weather encoder, a date-time
encoder, one lag encoder shared by a one-day and a one-week lag of demand, and a mixer that outputs
a mixture of three Gaussian components, read as 11 quantiles. K1 trains in three steps: pre-training
on estimates of past weather, then training on ECMWF ensemble (ENS) forecasts, then a fine-tune
whose row weights halve every 90 days of age. A row of monthly offset knots per series, part of K1,
lets the level of each series move from month to month. No weight of an NGED-trained network carries
over to France, because every input column changes, so each part trains from scratch on French data.
The changes:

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
- **Each ENS variable is interpolated in time by a rule matched to what its values measure, and no
  value is held flat across a 3-hour window.** Earlier experiments found that the wrong rule puts
  steps or corners into a forecast at the 3-hourly stamps ([data-processing
  page](data-processing.md)). Each member's population-weighted regional value is interpolated to
  half-hours, the two half-hours of each target hour are averaged, and the member spread is taken
  after interpolation. The rules, by variable:
    - **2 m temperature, 2 m dew point, and 925 hPa temperature** are values at the stamp, so a
      piecewise cubic Hermite interpolating polynomial (PCHIP) through the stamps, which cannot
      overshoot between stamps and so leaves the daily minimum and maximum where the stamps put
      them.
    - **The two 10 m wind components** take a PCHIP through the stamps, with wind speed derived
      after ([experiment 745](00745-ens-interpolation-fast-path-for-shipping-models/result.md)).
    - **Short-wave radiation** is a mean over the 3 hours ending at the stamp, so production's
      `_resample_radiation` (`ml_core.features._radiation`) at each region's population-weighted
      centre keeps each window's mean and follows the sun's height inside the window ([experiment
      661](00661-pv-ens-time-resolution-shortwave-interpolation-audit-and-bias-adapter/result.md);
      [experiment 744](00744-ens-half-hourly-interpolation-against-observed-weather/result.md)
      found no smoother method as accurate). Never linear interpolation, and never the window mean
      spread by the sun's angle with a constant clear-sky index ([experiment 742](00742-solar-backtest-with-interpolated-cloudiness/result.md)).
    - **Long-wave radiation** is a window mean too, so a PCHIP through the window midpoints, as
      `_resample_radiation` does.
    - **Precipitation** is a window mean, so a PCHIP through the window midpoints, clipped at zero
      ([experiment 742](00742-solar-backtest-with-interpolated-cloudiness/result.md)), not
      production's anchoring at the stamp.

  The averaged variables have no value at lead 0, so a column built from the first 24 hours of a run
  reads their windows ending at leads 3 to 27 hours. A test on stored runs checks that the
  half-hourly short-wave curve averages back to each window's value, that no interpolated column
  jumps at the stamps by more than at the neighbouring half-hours, and that temperature stays
  within the range of its two neighbouring stamps. Part 1's write-up plots one day of each variable
  with its stamps.
- **The forecast issued at 08:00 UTC reads the 00:00 UTC ENS run of two days before the target
  day, and the twin issued at 09:00 UTC reads the run of the day before.** K1 treats the 00:00 UTC
  run as available 9 hours after it starts, at 09:00 UTC, which is after an 08:00 UTC origin. The
  run from two days before covers the target day at leads of 47 to 71 hours (46 to 70 in summer),
  which is why the download keeps leads to 72 hours. RTE very probably uses the run of the day
  before, so the 09:00 UTC twin has three seeds, a GAM twin, and a planned contrast against RTE.
- **The networks train on ENS forecasts alone, with no pre-training on estimates of past
  weather.** France has about 5.7 years of ENS. With that much ENS history, experiment 707 found
  that pre-training on ERA5 and CAMS kept about a third of its benefit at NGED's apparent-power
  Primaries and none at the signed-megawatt Primaries, and experiment 710's two-step recipe on ENS
  alone matched or beat K1's three steps. Part 2 keeps a control pre-trained on station weather
  from 2015, on the screen months only. The GAM, which follows its paper, trains on station
  temperature, so part 1 corrects the ENS temperature it forecasts from to the stations' level,
  using the mean of ENS minus stations over the 28 days ending 2 days before the target day.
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
| éCO2mix regional consumption, half-hourly | 2024 to 2026 | 2013 to 2023 | Consolidated to August 2026, real-time after; labels 30 minutes late; Centre-Val de Loire missing in 2024 |
| Measured temperature, humidity, and global radiation at 240 stations, hourly | 2024 to 2026 | 2015 to 2023 | Météo-France; weights are each station's share of its region's population; fewer stations measure radiation |
| Commune populations and positions | 34,380 communes | — | For the population weights of the ENS cells |
| Tempo colours and school holidays | 2024 to 2026 | 2015 to 2023, in part 1 | Small fetches of the Tempo history and the Ministry of Education's school calendar |
| ECMWF ENS, 51 members, France, leads 0 to 72 h | — | 2020-10-15 to the present, in part 1 | 00:00 UTC runs only; 8 variables |

**The study's hourly ENTSO-E table fills actual load and RTE's forecast for 2026 only, so part 1
rebuilds the table from the raw files.** The raw files before 2026 are labelled in French local
time, and the actual load of February and March 2024 is stamped one hour late (the study's
corrections apply).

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

**Every regional series is rescaled to ENTSO-E's basis with a ratio known at the origin, because
the regional history mixes two vintages.** The regional consumption to August 2026 is the
consolidated series, published months later and 1.4% to 3.9% above ENTSO-E's load; from September
2026 the regional consumption is the real-time series, on ENTSO-E's basis. A forecaster at the
origin sees only real-time values, so a lag read from the consolidated history carries a level
the forecaster never had, and the step in September 2026 falls inside the sealed block. Part 1
multiplies each region's demand, its target and its lags alike, by ENTSO-E's national load over
the sum of the 12 regions, averaged over the 28 days ending at 06:00 UTC on the day before. The
rescaling removes the level difference of the two vintages; a difference in the shape of the two
vintages within a day remains, and each page states the caveat. Where Centre-Val de Loire is
missing (2024 at least, which part 1 checks for every year), its demand is éCO2mix's national
consumption minus the other 11 regions.

**The COVID-19 lockdowns are masked from training.** France's three lockdowns, 17 March to 10 May
2020, 30 October to 14 December 2020, and 3 April to 2 May 2021, changed demand in ways no later
day repeats. Rows in those periods are dropped from every training set and from the lags'
training targets, and kept as inputs where a lag reaches into them.

**A look-ahead test asserts, row by row, that no input postdates the origin.** The test takes the
origin as a parameter. For an origin at 08:00 UTC on the day before, the ENS run must be the 00:00
UTC run of two days before the target day or an older run; for 09:00 UTC, the run of the day
before or older. The newest measured weather and demand must be 2 hours before the origin or
earlier, the ENS correction and the regional rescaling must use only those values, and the Tempo
and holiday columns must be known at the origin. The test prints one example row. Parts 2 to 4
reuse the test. The test checks time stamps, not vintages, so the regional rescaling above is
what handles the consolidated history.

## Folds, rows, the metric, and the intervals

**Each fold refits monthly and forecasts one month, the development window runs for 24 months
from July 2024 to June 2026, and the months from 1 July 2026 are sealed.** Training rows end at the
fold's first day minus 3 days. The screen of each part uses four test months, one per season:
2025-07, 2025-10, 2026-01, and 2026-04. A screen gives interim numbers only, and the full
development window carries every claim. 24 months, not 12, because an interval over 12 month
blocks cannot resolve a gain of a few per cent.

**Part 2 also forecasts the 12 months before the development window, so that part 4's summation
network can train on forecasts the regional network made without seeing them.** Those folds run
from July 2023 to June 2024, are never scored as a result, and run only after part 2's verdict.

**The finalist is chosen by a rule fixed now, and scored once on the sealed block after the
maintainer approves.** The finalist is the arm with the lowest development-window MAE among K1
(part 2), the axial-attention network (part 3), and the summation network (part 4), counting only
arms whose own verdict is supported or small gain; K1 is the finalist if none qualifies. The
finalist and the GAM refit monthly through the sealed months with the same recipe. The sealed
headline is the finalist's MAE minus RTE's and minus the debiased RTE forecast's, for both
origins, with the 09:00 UTC origin as the like-for-like comparison. The sealed block holds 5 months
and 10 days, fewer than the 6 months that `studies.bootstrap` asks for, so the sealed intervals are
reported with that flag.

**A row is one hour of one target day, and every arm and benchmark is scored on the same rows.**
The target day is a French calendar day, so 24 hours, or 23 and 25 on the days the clocks change.
Part 1 fixes the rows once, from ENTSO-E's actual load and RTE's day-ahead forecast alone: a row is
kept where both exist and neither was filled. Days on which RTE's forecast is missing or zero are
dropped by the study's rule, which prints the dates it drops. Every arm must forecast every row; a
missing forecast is a failure, not a dropped row. The rows of the 09:00 UTC twin are the same hours
under a second row-set id.

**The headline metric is the mean absolute error (MAE) of the median forecast, in megawatts.** RTE
publishes one number per hour, so a point error is the only score that compares with RTE. MAPE is
reported beside the MAE, for comparison with the papers, and so is the MAE normalised by the mean
load, which the `ml-experiment` skill requires. The quantile score (CRPS over 11 quantiles), and
the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles, describe the networks' bands,
which RTE does not publish. The tables also slice by cold days (national temperature below 3 °C,
and the coldest tenth of target days), winter weekdays, public holidays and bridge days, and the
evening peak hour, and print each forecast's mean error by decile of national temperature. RTE's
bias depends on temperature: over 158 normal winter weekdays the France study found RTE's midday
forecast about 0.95 GW too high on average but unbiased on the coldest tenth of days (a slope of
-0.098 GW per °C, 95% interval -0.172 to -0.023), so a 28-day debiasing window over-corrects RTE
on a cold day, and the cold slices show where that happens.

**An interval resamples whole calendar months, and seeds.** Neighbouring days share their weather,
so `studies.bootstrap.bootstrap_difference_at_level` draws whole months of the 24-month window,
20,000 times. Each part corrects its planned contrasts with Bonferroni. Arms pair on the seed, and a
benchmark with no seed repeats once per seed. As in experiment 713, a gain also needs a t-test over
the 24 monthly differences to agree in sign at the same level. A threshold set as a share of a
benchmark's MAE is tested row by row: the contrast for "at least 2% better than B" is the per-row
loss of A minus 0.98 times the per-row loss of B, which carries the estimate of B's MAE inside the
interval.

## The four experiments

**Part 1 ([experiment 778 (national demand France part 1: data, benchmarks, and a GAM with a
Kalman filter)](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md)) asks whether
a re-implementation of Obst and co-authors' GAM with a Kalman filter, given only what is known at
08:00 UTC on the day before, comes within 25% of RTE's MAE.** Part 1 downloads ENS, builds the
regional and national tables and the look-ahead test, and scores RTE's forecast, the debiased RTE
forecast, a same-day-last-week forecast, a month-by-hour climatology, and the GAM with and without
the filter. The GAM is the published method that the networks must beat. A positive control first
reproduces Obst and co-authors' published errors with their own inputs, so a weak GAM on our rows
can be read as the inputs' fault and not the code's. Part 1 also prints the width of paired
intervals between unlike forecasts on these rows (for example the GAM against RTE), which tells
parts 2 to 4 how small a gain their intervals can resolve; each part's threshold stays set by what
the change would cost to adopt. Part 1 runs on the CPU. The comparison of K1 with the GAM in part 2
compares two systems, not two kinds of model: K1 reads more weather variables and more lag hours
than the GAM, which follows the paper.

**Part 2 ([experiment 779 (national demand France part 2: the K1 neural network on France and its
regions)](00779-national-demand-france-part-2-k1-network/result.md)) asks whether K1, trained on
France and its 12 regions, beats the GAM with a Kalman filter on national MAE.** The national
forecast is K1's own output for the France series. The contrasts also set K1 against RTE and the
debiased RTE forecast, and the 09:00 UTC twin against RTE. A control without the day-of-year column
checks that the network has not memorised the calendar, and a control without the 925 hPa columns
measures what the column chosen after the fog episode adds. K1 reads a set of temperature-history
columns by default (temperature smoothed over half a day to 4 days, heating and cooling
degree-hours, and the target day's forecast minimum and maximum), and a control without them
measures what they add.

**Part 3 ([experiment 780 (national demand France part 3: the axial-attention neural network on
France and its regions)](00780-national-demand-france-part-3-msa-network/result.md)) asks whether
reading the last 14 days of demand, weather, and calendar as a grid beats K1's two fixed lags.** The
grid's attention across days does two jobs: the network can pick the past days whose weather and
day type match the target day, and the network can follow a change in the level of demand between
two monthly refits. The Kalman filter of part 1 does the second job for the GAM. A placebo that
keeps the day before and the week before but fills the other 12 history rows with random past days
removes the similar-day job and keeps K1's information, so the contrast against the placebo credits
the similar days alone. A learned read-out over the same 14 days without attention (experiment
713's arm `K`) tests whether attention adds anything over the read-out.

**Part 4 ([experiment 781 (national demand France part 4: a network that sums the regional
forecasts)](00781-national-demand-france-part-4-summation-network/result.md)) asks whether a small
network that reads the 12 regional forecasts gives a better national forecast than the France
series' own output.** Weather-forecast errors are correlated across regions, so a plain sum of the
regional medians carries 12 correlated errors. In Great Britain, the national solar forecast
improved when the forecasts of the grid supply points were passed through a learned summation
network instead of being added up. Part 4 reads part 2's stored regional forecasts and trains on
the months before each test month. A twin of the summation network that reads only the France
forecast separates the value of the regions from the value of recalibrating on past errors.

**Four ideas are proposed and not planned.** Each waits for the results of parts 1 to 4:

- a Kalman filter on the last layer of the best network, as de Vilmarest and Goude adapted a neural
  network;
- the five Open-Meteo weather models (IFS, ICON-EU, ARPEGE, GFS, and AIFS) as extra columns beside
  ENS, which have forecasts only from 2024;
- a convolutional neural network that reads the ENS grid over each region instead of the
  population-weighted mean;
- each ENS member passed through the network one at a time, against the mean and spread.

**A follow-on series for Great Britain is proposed, not planned.** The target would be NESO's
national demand, and the benchmark NESO's day-ahead forecast. In place of France's 12 regions, the
network would read about 14 regional series, each the sum of the grid supply points in one GSP
group. The series would assume that NESO shares its grid supply point data live, because the public
copy published by Elexon arrives too late to serve as a lag. Elexon's grid supply point files flag
some half-hours as estimated rather than metered (1.7% in the latest settlement run, mostly 20 of
371 ids that stay estimated for weeks; [experiment 773 (a survey of Elexon's estimated GSP
values)](00773-gsp-elexon-estimate-survey/result.md)), so a GB table keeps the estimate flag and the
settlement run, and checks estimated values against a second source before training on them.
Regional solar output from Sheffield Solar's PV_Live could be a second target. The ENS forecasts for
Great Britain are already on disk. The code of this series is written so that a settings file for
Great Britain can reuse it.

### Leads from the France study for parts 2 and 3

**The France study's exploratory fits suggest two inputs worth an ablation, and suggest checking the
neural networks on rare combinations of cold and dull weather before adding inputs.** The fits were
post hoc. Each was a 12-column XGBoost model of demand on measured weather, fitted in 36 folds that
each held out one month from 2024 to November 2026. Each was scored on the midday hours (10:00 to
14:00 UTC) of 145 ordinary winter weekdays. None of the leads below is adopted; the first one adds
the daily temperature ablation to parts 2 and 3.

- **Weak lead, the daily maximum temperature:** in place of the 24-hour mean, the daily maximum
  lowered the MAE by 0.20 GW on the 44 ordinary days of 2026 (95% interval -0.46 to +0.06 GW), and
  by 0.04 GW over all years. Part 2 tests the target day's forecast minimum and maximum, together
  and separately, against the forecast daily mean, on the ordinary winter weekdays and the coldest
  tenth of days, and part 3 repeats the best alternative.
- **Weak lead, a clearness index:** satellite sunlight divided by a clear-sky estimate (the
  Ineichen model in pvlib), in place of raw radiation. The index lowered the MAE by 0.02 GW on
  ordinary days, and by about 0.4 GW on the misses of 7 and 8 December 2026, which is about the
  size of seed noise. A clearness index from ENS short-wave would be a candidate ablation for
  part 3.
- **No gain, heating-slope weights:** weighting each region's temperature by its fitted heating
  slope instead of its population changed the MAE by +0.06 GW (-0.03 to +0.17 GW). Population
  weights stay.
- **No gain, a shorter trailing mean:** a 12-hour trailing mean temperature in place of the
  24-hour mean changed the MAE by +0.004 GW.
- **No signal, regional cloud:** on 7 December 2026, regional cloud did not track the demand that
  the weather left unexplained in each region (Spearman correlation +0.12 across the 12 regions),
  though 12 regions give the test little power.
- **Training settings mattered more than any input:** a second set of XGBoost hyperparameters
  lowered the MAE from 1.775 to 1.705 GW and moved the miss on Monday 7 December by 1.5 GW. The
  input swaps moved it by 0.4 to 0.8 GW. That Monday was not colder than every training day; it
  combined cold, dull weather with an unusually large warm error in Météo-France's ARPEGE weather
  forecast, a combination the training data holds rarely. Parts 2 and 3 keep the recipes of
  experiments 710 and 713, so the cold-tenth slice and the error by temperature decile are where a
  weakness on rare cold, dull days would show.

## Reviews, compute, and stop lines

**Each part is a new fit, so each runs at the full review tier.** Opus writes the code of each part,
by the maintainer's instruction of 11 December 2026 in place of the skill's Sonnet, and a fresh Opus
agent reviews the code before the first fit, with a second review of the fixed code. Then come a
smoke test on the real device and files, the runs, a review of the results, the write-up, a Sonnet
review of the write-up against the printed report, and a Sonnet prose review. Every phase checks its
review marker before it starts. The ML research manager gives each part its compute slot.

| Part | Fits | Device | Estimate | Stop line |
|---|---|---|---|---|
| 778 | ENS download; the positive control; 24 GAM folds at each of 2 origins | CPU and network | 4 to 8 hours of download, under 2 CPU-hours of fitting | 16 hours of download, 6 CPU-hours |
| 779 | 24 folds, 3 seeds, 2 origins (144 chains); 4-fold, 1-seed calendar, 925 hPa, temperature-history, and station pre-training controls (16 chains); the daily temperature ablation, 3 arms, 6 winter folds, 3 seeds (54 chains); after the verdict, 12 earlier folds, 3 seeds, for part 4 (36 chains): 250 chains | GPU | about 19 GPU-process-hours | 28 GPU-process-hours |
| 780 | 24 folds, 3 seeds, 3 arms (216 chains); the full placebo on the 4 screen months, 3 seeds (12 chains); the calendar control on the 4 screen months, 1 seed (4 chains); one daily temperature ablation arm, 6 winter folds, 3 seeds (18 chains): 250 two-step chains | GPU | about 60 GPU-process-hours | 75 GPU-process-hours |
| 781 | 24 folds, 3 seeds, 3 arms: 216 small fits | GPU or CPU | under 2 GPU-process-hours | 3 GPU-process-hours |
| Sealed | the finalist and its 925 hPa control, 6 refits, both origins | GPU | about 5 GPU-process-hours | 8 GPU-process-hours |

**The GPU estimates are rough, and each part measures one chain before it commits.** The French
training set holds 13 series, one origin per day, and hourly rows: about 5.7 years of ENS, about
27,000 series-days. Experiment 771's pooled grid supply point network trained at about 0.0055
GPU-process-hours per chain without pre-training. The estimates allow about 0.1 GPU-process-hours
per chain for K1, and 0.24 for the axial-attention network,
which is what one fit of experiment 713 took. Peak memory is under 8 GB per fit, and scoring streams
one fold at a time, with a peak under 2 GB (24 folds of about 730 rows, 3 seeds, 11 quantiles, and a
dozen arms and benchmarks). Part 2 starts only after part 1's verdict, and parts 3 and 4 only after
part 2's.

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
- **Score a learned read-out without attention before crediting attention** (experiment 713): part
  3's arm `K`.
- **Score a calendar input against a twin** (experiment 735): part 2's calendar control tests the
  day-of-year column.
- **Size the screen for the smallest gain worth having** (experiments 702 and 752): part 1 prints
  the interval widths of unlike forecasts, and each part's threshold stays set by the cost of
  adopting the change.

**The plan departs from two items of earlier advice:**

- **Experiment 751 advises testing the longer ENS history again before adopting it, and the
  networks read ENS from October 2020 instead of K1's 730 days.** The French series has no shorter
  history that would fit a fair test, because ENS starts in October 2020 and training needs as many
  winters as it can get. Each page states the departure.
- **Experiment 735 advises scoring a holiday input against a shifted twin, and the series does not
  test the French holiday columns.** No forecast of French demand could omit public holidays and
  bridge days, so a twin would answer a question nobody needs answered.

XGBoost appears nowhere, following the maintainer's decision of 2 November 2026.
