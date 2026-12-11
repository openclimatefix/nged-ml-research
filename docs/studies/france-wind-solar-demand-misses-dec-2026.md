# Why did France's demand and solar forecasts miss on 7 and 8 December 2026?

## Summary

**On Monday 7 December 2026, France's electricity demand ran 5.4 GW above the day-ahead forecast of
RTE (Réseau de Transport d'Électricité, the operator of France's high-voltage electricity network)
at midday, and solar output fell 3.1 GW short of RTE's day-ahead solar forecast.** The demand miss
was larger than on any of the 162 normal winter weekdays from 2024 to 2026, and the solar miss was
larger than on any of the 57 normal winter days of 2026 on which RTE's solar forecast can be scored.
Fog and low cloud
covered most of northern and central France that day. We read 8 weather models' forecasts through
the Open-Meteo service at one point in each of 12 regions. Every one of those forecasts expected
more sunshine than arrived, and six of the eight expected far more. Five of the eight,
Météo-France's ARPEGE weather model among them, also forecast Monday's midday temperature unusually
warm, measured against each forecast's usual error at the weather stations. Colder-than-forecast
weather may account for part of the demand miss, but by our estimates not all of it. RTE's same-day
forecast first departs from the day-ahead forecast at 09:00 UTC on Monday, and caught most of the
extra demand.

The demand and solar forecasts that this page builds are **toy models**: deliberately simple
machine-learning models built from decision trees (XGBoost models), made only to answer this page's
questions. They are not Open Climate Fix's
state-of-the-art demand or solar forecasts, and no sentence on this page compares those products
with RTE's. The analysis is one weather episode, studied after the event with hindsight. A
different episode, or RTE's own records of which weather forecast fed its forecast, could change
the explanation.

![Figure 1: demand, temperature, solar output, and wind output in France against day-ahead forecasts
from 1 to 9 December 2026, with the usual range of forecast errors on normal winter weekdays shaded;
demand ran far above forecast and solar output far below on Monday 7 and Tuesday 8
December.](assets/france-dec-2026/fig-headline.svg)

**Figure 1 shows the two misses side by side with the forecast that did not miss.** Each of the three
power panels draws one quantity hour by hour across 1 to 9 December: the measured value, RTE's day-ahead
forecast, and, on weekdays, shading where the measured value would lie on a normal winter weekday
(RTE's forecast plus the 5th to 95th percentile of its error at the same hour). Measured demand rose
above the shading and measured solar output fell below it on Monday and Tuesday, while wind output
stayed inside it. The temperature panel draws the population-weighted station temperature and
ARPEGE's day-ahead forecast at the regional points. At midday on normal winter weekdays, ARPEGE's
forecast reads on average about 2 °C below the station average, so the page compares Monday's
forecast against that usual gap rather than against the measured temperature itself.

- **How large were the misses, compared with RTE's normal forecast errors?** Very large. In the
  hours starting 10:00 to 14:00 UTC (11:00 to 16:00 French time, called "midday" on this page),
  demand averaged 5.4 GW above RTE's day-ahead forecast on Monday and 2.4 GW above on Tuesday. On a
  normal winter weekday RTE's forecast sits on average 0.95 GW above measured demand at midday, so
  Monday's miss relative to that usual bias was 6.3 GW. Solar output fell 3.1 GW short of forecast
  on Monday and 1.9 GW short on Tuesday. On 90 days of January, February, November, and 1 to 6
  December 2026, the 5th to 95th percentile of RTE's midday solar miss ran from about 1.2 GW too low
  to about 1.2 GW too high. Figure 1 shows both.
- **How much of the demand miss can colder-than-forecast weather explain?** Part of the miss, by our
  estimates. Five of the eight day-ahead temperature forecasts we examined were unusually warm at
  midday on Monday; ARPEGE's was 2.4 °C warmer than its usual error. Converted to demand, the
  temperature forecasts' errors account for between 0.15 and 5.2 GW of Monday's 6.3 GW midday miss,
  measured from RTE's usual bias. The low end is the German weather service's ICON-EU forecast,
  which was barely warmer than usual, passed through the original version of our toy demand model,
  which follows temperature slowly. The high end is ARPEGE's error multiplied by the revised
  version's largest sensitivity of demand to temperature, which assumes demand follows temperature
  at once. We do not know which temperature forecast RTE used. The temperature error matches the
  shape of the extra demand over the day, but not its size (Figure 6). A toy demand model given the
  measured weather still missed Monday by 5.1 to 8.2 GW, depending on which of its two versions is
  used.
- **Would a simple demand forecast built from public data have missed as badly?** Nearly as badly in
  raw terms; less badly once each forecast's usual bias is removed. Our toy demand model, given
  public weather forecasts and the previous days' demand, missed Monday's midday demand by 5.8 GW,
  against RTE's 5.4 GW. Measured from each forecast's usual midday error on normal winter weekdays,
  the toy model missed by 4.2 GW and RTE's forecast by 6.4 GW, larger than on 97% of those days for
  the toy model and on all of them for RTE's. On normal winter weekdays the toy model's mean absolute
  midday error is 1.45 times RTE's (Figure 4).
- **Why was solar output so far below forecast?** Fog and low cloud. On Monday every one of the
  8 weather models we examined forecast more midday sunshine than the satellite estimated, by 1.2 to
  4.2 times the usual day-to-day spread of its error (Table 4). Our toy solar forecast, given the
  mean of five of those weather models' forecasts two days ahead, also over-forecast Monday's midday
  solar output, by 1.85 GW against RTE's 3.08 GW. On normal winter days the toy solar forecast's
  mean absolute midday error is 1.38 times RTE's (Figure 10).
- **What happened to electricity prices?** The imbalance price paid by companies short of
  electricity averaged 788 euros per megawatt-hour on Monday, about 3 times a normal weekday's 271,
  and peaked at 4,711. The imbalance price rose sharply at the same time as the misses; this page
  does not test what drove the price. The day-ahead price, set before the misses were known, was only
  19% above normal (Figure 11).
- **What the data and methods can and cannot support.** The data can show how large the misses
  were, when in the day they built up, and that most of the weather forecasts expected too much sun
  and too much warmth. The data cannot show which weather forecast RTE used, or how RTE's forecast
  treats rooftop solar output, so the explanation of the demand miss stays a set of questions for
  RTE's forecasters. Every analysis in "Why demand ran so far above forecast" below was designed after
  we had seen Monday's numbers, so its results suggest explanations rather than test them.

> **How this page was made.** The research question came from a human. Everything else — the code
> behind every result, the analysis, the figures, and the text — was written by Claude, Anthropic's
> AI models (for this page, Claude Opus 5.5 and Claude Sonnet 5.5).
> Several independent Claude reviewers have checked the method, the evidence, and the prose
> adversarially.

## Key findings

- **Five of the eight day-ahead temperature forecasts we examined were unusually warm on Monday
  afternoon, in the same daytime shape as the extra demand.** ARPEGE's midday forecast was 2.43 °C
  warmer than its usual error, more than on any of the 145 normal winter weekdays with an ARPEGE
  forecast. The forecast from the European Centre for Medium-Range Weather Forecasts' (ECMWF's)
  Integrated Forecasting System (IFS) was at the 97th percentile. See [the temperature
  anomaly](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event).
- **The extra demand lasted after dark, which rooftop solar output cannot explain.** Monday's
  demand ran above RTE's day-ahead forecast by 6.9 to 7.7 GW more than on a normal winter weekday
  from 12:00 to 15:00 UTC, and still by 3.1 to 5.2 GW more from 17:00 to 22:00 UTC. That excess
  then fell to about zero at French midnight, where Tuesday's forecast begins. See [the shape of the
  extra demand](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event).
- **Rooftop solar output that households use themselves may account for about 0.7 GW of the midday
  miss, at the self-consumed solar capacity of the end of 2025**, if RTE's demand forecast assumed
  the sunny day that RTE's solar forecast assumed. See [self-consumed
  solar](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event).
- **RTE's same-day forecast first departs from the day-ahead forecast at 09:00 UTC on Monday, and
  caught most of the extra demand.** At 12:00 UTC its error was 2.2 GW against the day-ahead forecast's
  5.6 GW, and from 17:00 to 21:00 UTC the same-day forecast was within about half a gigawatt. See
  [RTE's same-day forecast](#rtes-same-day-forecast).
- **The fog episode began on Sunday 6 December.** Most weather models already forecast too much
  midday sunshine on Sunday, at 2.6 to 3.3 times the usual spread of their error for 5 of the 8
  weather models.
  See [Table 4](#every-weather-model-forecast-too-much-sunshine).
- **Wind output was close to forecast throughout.** RTE's day-ahead wind forecast missed by
  0.3 GW over Monday as a whole, an ordinary day. See [Wind](#wind).
- **A red Tempo day does not explain Monday's imbalance price on its own.** Households on EDF's
  Tempo tariff pay their highest price on a red day. Two earlier red weekdays, 26 and 30 November,
  had ordinary imbalance prices. See [Prices](#prices).

## Introduction

**France's demand forecast and solar forecast both missed by unusual amounts on Monday 7 December
2026, a cold and foggy weekday.** A high-pressure system held cold air and low cloud over northern
and central France from Sunday 6 to Tuesday 8 December. Monday and Tuesday were red days on Tempo,
EDF's electricity tariff under which households pay the highest price on up to 22 winter days a
year; RTE chooses which days are red. Demand ran above the day-ahead forecast and solar output ran
below it in the same hours, so the two misses added up: in the hour starting 13:00 UTC on Monday the
electricity system needed 9.7 GW more from other sources than the day-ahead forecasts had led it to
expect.

**RTE forecasts French demand, solar output, and wind output, and the weather forecasts behind
those forecasts come from Météo-France and other weather centres.** RTE publishes a day-ahead
forecast each morning for the following day, and a same-day forecast during the day. RTE's own
weather inputs and forecasting method are not public. This page does not assume that RTE used any
particular weather model.

**This page asks four questions:** how large the misses were against RTE's normal forecast errors;
how much of the demand miss colder-than-forecast weather can explain; whether a simple demand or
solar forecast built from public data would have missed as badly; and what the misses did to
electricity prices. The page is written to help the forecasters at RTE and Météo-France, who are
colleagues in keeping the electricity system secure and affordable as it decarbonises. Where the
evidence stops, the page asks RTE's forecasters a question rather than guessing an answer.

**We built two toy models to help answer those questions: a demand model and a solar model.** Both
are XGBoost models, a widely used type of machine-learning model built from many small decision
trees. Both are deliberately simple and trained only on public data. They are not Open Climate
Fix's state-of-the-art demand or solar forecasts, and their scores say nothing about those
products. The toy models serve as instruments: a model given the measured weather shows how much
of the demand miss the weather can explain, and a model given public weather forecasts shows how a
simple forecast would have fared on the same day.

## Data and methods

### Data sources

**Every input is public, and Table 1 lists each with its licence.** Times on this page are in UTC
(coordinated universal time) unless a sentence says otherwise; French local time in December is UTC
plus 1 hour. An hour is labelled by its start. "Midday" means the hours starting 10:00 to 14:00 UTC.
"Sunshine" means global horizontal irradiance: the power of sunlight reaching a square metre of flat
ground, in watts per square metre (W/m²).

**Every weather forecast on this page is read through Open-Meteo at one point in each of 12 regions
of mainland France.** The 8 weather models come from six weather centres: the European Centre for
Medium-Range Weather Forecasts (ECMWF), the German weather service (Deutscher Wetterdienst, DWD),
Météo-France, the US National Oceanic and Atmospheric Administration (NOAA), the Met Office, and the
Royal Netherlands Meteorological Institute (KNMI).

Table 1: data sources.

| Source | Publisher | What this page uses it for | Time step | Licence and credit |
|---|---|---|---|---|
| [éCO2mix](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/information/), national and regional | RTE, through the ODRÉ open-data portal | Demand and solar output from 2024; RTE's same-day demand forecast; regional demand | 15 to 30 minutes | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence). Source: RTE / ODRÉ – éCO2mix, downloaded 10 December 2026 |
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/), day-ahead load forecast and imbalance prices | ENTSO-E (the European Network of Transmission System Operators for Electricity); data owner RTE | RTE's day-ahead demand forecast; the imbalance price | 15 minutes | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), on ENTSO-E's "List of Data Available for Free Re-use" (18 October 2023); downloaded 10 and 11 December 2026 |
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/), measured load, wind and solar generation and forecasts | ENTSO-E; data owner RTE | Measured demand (the target of every demand score); measured solar and wind output; RTE's day-ahead and intraday solar and wind forecasts | 15 minutes to 1 hour | ENTSO-E Transparency Platform, data owner RTE; downloaded 10 and 11 December 2026 |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | Open-Meteo, serving runs of 8 weather models from ECMWF, DWD, Météo-France, NOAA, the Met Office, and KNMI | Day-ahead and two-day-ahead forecasts of temperature and sunshine at 12 regional points | 1 hour | [CC BY 4.0](https://open-meteo.com/en/terms), weather data by Open-Meteo.com |
| [Open-Meteo satellite radiation API](https://open-meteo.com/en/docs/satellite-radiation-api) | Open-Meteo, serving EUMETSAT's SARAH-3 retrieval (Surface Solar Radiation Data Set – Heliosat, edition 3) | Sunshine estimated from satellite images at the 12 regional points | 1 hour | CC BY 4.0, weather data by Open-Meteo.com; Open-Meteo names no separate licence for SARAH-3 |
| [Météo-France hourly station data](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires) | Météo-France | Measured temperature at weather stations, weighted by population | 1 hour | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence), Météo-France |
| [NASA GIBS](https://nasa-gibs.github.io/gibs-api-docs/) | NASA | The satellite photographs in Figure 9 | Daily | No use restrictions; acknowledgement below |
| [Energy-Charts price API](https://api.energy-charts.info/) | Fraunhofer ISE | The day-ahead price | 15 minutes to 1 hour | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Bundesnetzagentur \| SMARD.de |
| [Tempo calendar](https://www.api-couleur-tempo.fr/api) | api-couleur-tempo.fr, republishing the day colours that RTE sets for EDF's Tempo tariff | Which days were red, white, or blue | Daily | No licence found; the API page states none |
| [School-holiday calendar](https://data.education.gouv.fr/explore/dataset/fr-en-calendrier-scolaire/information/) | French education ministry | School holidays, a column of the toy demand model | Daily | Licence Ouverte 2.0 (etalab-2.0) |
| [geo.api.gouv.fr](https://geo.api.gouv.fr/communes) | French government | Population of each region, for the temperature weights | Static | Licence not looked up |
| [Bilan électrique 2025](https://assets.rte-france.com/analyse-et-donnees/2026-03/BE2025%20-%20Rapport%20Complet.pdf) | RTE | Installed capacity of self-consumed solar panels | Annual | RTE |

NASA's requested acknowledgement: "We acknowledge the use of imagery provided by services from
NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information
System (ESDIS)."

**The study also downloaded satellite radiation from the Copernicus Atmosphere Monitoring Service
(CAMS), Google's WeatherNext 3 forecasts, and airport
weather reports (METAR) for checks.** No script that produces a number or a figure on this page
reads those three sources, so Table 1 leaves them out.

**Every demand score on this page is measured against ENTSO-E's actual load for France.** We
assume that RTE's day-ahead load forecast on ENTSO-E is built on the same basis as ENTSO-E's actual
load, which would make that load the fairest measure of RTE's forecast; no document we found
confirms the assumption. On normal winter weekdays RTE's forecast sits on average 0.95 GW above
ENTSO-E's actual load at midday, and part of that gap may be a difference of basis rather than a
forecast error. éCO2mix's consolidated consumption, published to
31 August 2026, sits 0.8 to 1.7 GW above ENTSO-E's load on average, so éCO2mix's consolidated
consumption is not used as a target. ENTSO-E's measured solar output is the target of every solar
score, for the same reason.

### What "normal" forecast errors means here

**A normal winter weekday is a Monday-to-Friday French calendar day in December, January, or
February from 2024 to 2026, with every hour present, outside the fog episode.** The definition
excludes public holidays, bridge days (a weekday between a public holiday and a weekend, which many
people take off), 24 December to 1 January, the event days of 7 and
8 December 2026, and 6 December 2026, which belongs to the same fog episode. The definition also
excludes every day on which RTE's day-ahead forecast is missing from ENTSO-E: a code rule drops any
day whose solar forecast is zero through the daylight hours, or whose load forecast is missing or
zero, and prints the dates it drops. The rule leaves 163 normal winter weekdays for demand, of
which the tests of why demand ran so far above forecast use 162. The solar scores keep weekends,
and use 57 normal winter days from 9 January 2026 onwards. Scores that include
6 December are reported as a sensitivity.

**Each test uses a smaller set of those normal days when the test needs an input that starts
later.** Part A, below, needs the sunshine estimated from satellite images, which starts on
25 January 2024. Part B needs weather-forecast columns, which start in March 2024, and scores a
month only with a model refitted on the months before it. A test built on one weather model's
forecast keeps only the days on which that forecast exists. So the counts of normal days below
differ from test to test.

**A 95% interval on this page comes from resampling whole ISO weeks.** The resampling, called a
bootstrap, draws the weeks again at random, with repeats, many times, and the spread of the
recomputed result gives the interval. Neighbouring days share their weather, so the interval
resamples calendar weeks (2,000 resamples) rather than single days. A single day, such
as Monday, gets a percentile among the normal days instead of an interval.

### The toy demand model

**The toy demand model predicts national demand hour by hour from the weather and the calendar.**
It is one XGBoost model for all of mainland France, with these columns:

- the population-weighted temperature, its 24-hour and 72-hour trailing means, and the sunshine at
  ground level;
- the hour of the day, the day of the week, a public-holiday flag, the number of days to the nearest
  public holiday, the share of France on school holiday, days from Christmas, and the height of the
  sun;
- the Tempo colour of the day, in the version given measured weather only.

**Under the trees sits a straight-line response to cold.** The model first fits demand to the
number of degrees by which the temperature, and its 72-hour mean, fall below 15 °C, then fits the
trees to what that line leaves. A tree model cannot extrapolate beyond the coldest days in its
training data, and the straight line lets the forecast keep rising on a colder day than the model
has seen.

**The toy demand model is run in two set-ups, which answer two different questions; this page calls
them Part A and Part B.** Part A gives the model the measured weather. Part A is trained on 2024 to
November 2026 by cross-validation: each month is held out in turn, the model is fitted on the other
months, with 7 days left out on both sides of the held-out month, and the fitted model forecasts the
held-out month. The size of Part A's Monday error shows how much of the miss the measured weather
cannot explain. Part B gives the model only what a forecaster would have known at 08:00 UTC the day
before: each weather model's forecast issued two days ahead (or one day
ahead, which may be fresher than RTE could have used), plus the demand on the day before at 06:00
UTC, two days before, and a week before. Part B refits every month on everything before it. Part B's
main forecast, named in the plan before any result, uses the mean of the ECMWF IFS, DWD ICON-EU, and
Météo-France ARPEGE forecasts at two days ahead. Both versions average 2 fitting seeds, with 300
trees of depth 5 and a learning rate of 0.05.

### The toy solar model

**The toy solar model predicts each region's solar output from the forecast sunshine, the
temperature, and the sun's position.** It is one XGBoost model per region, and the 12 regional
forecasts are summed to a national figure. Each regional model reads four columns: the weather
model's forecast sunshine, its forecast temperature, the hour of the day, and the sun's height. The
training target is each region's éCO2mix solar output, rescaled hour by hour to ENTSO-E's national
level, so the toy forecast and RTE's forecast are scored on the same level. One version is trained
on each weather model's forecast, and further versions on the mean of several weather models. The
main forecast, named in the plan before any result, uses the mean of the five weather models
available two days ahead: ECMWF's IFS and AIFS, DWD's ICON-EU, Météo-France's ARPEGE, and NOAA's
GFS. Scored days are January, February, and December 2026 from 9 January onwards, because ENTSO-E's
copy of RTE's solar forecast is stamped one hour late before then (see [Data problems we found and
corrected](#data-problems-we-found-and-corrected)).

**Each regional model learns the region's output as a fraction of a stand-in for the region's
installed capacity, and the training rows use a stand-in centred on each row's day.** The stand-in
is the 99.5th percentile of the region's hourly output over 365 days. A stand-in taken over the 365
days before each day lags the growth of the solar fleet, which grew quickly through 2025. Spring
2025 output divided by that trailing stand-in gives fractions that are too high, and a toy model
trained on those fractions forecasts too much winter output. Each training row is therefore divided
by the 365-day stand-in centred on its own day, using only hours up to the training cutoff before
the test month; a day within 182 days of that cutoff takes the stand-in at the cutoff. A forecast
row uses the trailing stand-in as of the day before, which is all a forecaster would know.

### Planned and exploratory results

**A planned result is one whose test was written into the study plan before any result existed; an
exploratory result is any other number, and can suggest an explanation but not test one.** The plan
gives each planned comparison a letter, called a contrast, and this page uses those letters so that
a reader can find each comparison in the study's reports. The planned results are: the split of the
toy demand model's Monday error into weather and remainder (contrast a); France's midday sensitivity
of demand to temperature (contrast b); Part A's own Monday error against its normal days (contrast
c); the day-ahead temperature forecast error at the stations (contrast d); and Part B's and the toy
solar model's normal-day error and Monday error against RTE's. For the toy demand model, only the
original specification's results are planned (the next paragraph explains the two specifications).
Everything in [Why demand ran so far above
forecast](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event) was designed
after Monday's numbers were seen, and is exploratory.

**The toy demand model's specification was revised after Monday's numbers had been seen, so this
page shows both versions.** The planned specification (version 3) used a signed count of days to
the nearest holiday and a slowly rising trend column. A review found that both columns lowered the
forecast in early December for reasons unrelated to the weather, and that the trees flattened on
cold days. The revised specification (version 4) makes the holiday count unsigned, drops the trend
column, and adds the straight-line response to cold. The reviewer who proposed the changes had seen
Monday's numbers. Every Part A and Part B result on this page is therefore given for both versions,
and Monday's measured-weather miss is given as a range across them, never as one number.

**A statistically significant result is one whose 95% interval does not cross zero.** The
week-resampled test covers the day-to-day weather and the fitting seed; the test does not cover a
change of season or a different episode. An exploratory result with no real effect behind it still
has a nominal 5% chance of reaching statistical significance at the 5% level. The section on why
demand ran so far above forecast computes 41 exploratory results, which share their weeks, so
spurious results would cluster, and the page does not correct for multiple comparisons.

### What RTE's and ENTSO-E's solar and consumption figures include

**RTE documents that éCO2mix solar output includes the output of rooftop panels whose owners use
the power themselves, and that éCO2mix consumption is gross consumption, which includes that
self-consumed output.** RTE's [solar data
page](https://analysesetdonnees.rte-france.com/en/generation/solar) states that "the values
displayed include photovoltaic self-consumption". The [Bilan électrique
2025](https://assets.rte-france.com/analyse-et-donnees/2026-03/BE2025%20-%20Rapport%20Complet.pdf)
defines gross consumption as including self-consumption and network losses, and excluding pumped
storage and power-station auxiliaries. The [éCO2mix file
specification](https://assets.rte-france.com/prod/public/2025-06/Eco2mix%20-%20Sp%C3%A9cifications%20des%20fichiers%20en%20puissance.pdf)
says that the real-time solar figure combines telemetry with a model that estimates the output of
installations without telemetry, and that the consolidated figure uses RTE's and Enedis's meter
readings completed by estimates. RTE does not publish the estimation method.

**ENTSO-E's [data
description](https://eepublicdownloads.entsoe.eu/clean-documents/mc-documents/transparency-platform/MOP/DetailedDescriptionDocument.pdf)
defines actual load as net generation minus exports plus imports minus storage, and says nothing
about self-consumption.** RTE's French submission is not documented in that text.

**Our inference, from the data rather than from any document, is that ENTSO-E's French load and
solar figures leave out much of the self-consumed rooftop output that éCO2mix's consolidated
figures include.** Three measurements point that way. éCO2mix's consolidated consumption sits above
ENTSO-E's load at 99% of midday hours, and the gap grows with solar output. éCO2mix's consolidated
solar output sits about 6 to 17% above ENTSO-E's at midday, month by month. éCO2mix's real-time
series, used from September 2026 onwards, agrees with ENTSO-E's load to about 0.1 GW. RTE estimates
that 5.4 GW of France's 30.4 GW of solar capacity was in self-consumption at the end of 2025, and
that about 2.9 TWh was self-consumed in 2025. Whether RTE's day-ahead demand forecast models that
output, and on which basis, is the second question for RTE's forecasters below.

### Data problems we found and corrected

**We found ten problems and two smaller oddities in the published data, and we list them here so
that the publishers can check them and other users can avoid them.** Every result on this page
corrects or avoids each one. Each problem below gives what we saw, the dates, how we found it, the
evidence, and what we did.

1. **ENTSO-E's actual load for France is stamped one hour late from 1 February to 31 March 2024,
   and from August to October 2023.** We compared the hour-to-hour changes of ENTSO-E's actual load
   with those of ENTSO-E's own day-ahead load forecast, which needs no other source. In February
   2024 the changes matched with an error of 0.64 GW after moving the actual one hour earlier,
   against 1.35 GW as stamped; March 2024 gave 0.69 against 1.26 GW. éCO2mix's consolidated
   consumption agrees. We moved the 2024 values one hour earlier; the 2023 months fall outside the
   period this page uses.
2. **ENTSO-E's measured solar output for France is stamped one hour late, intermittently from
   25 August 2023 and on almost every day from 15 September 2023 to 1 April 2024.** We found the
   shift by comparing the centre of each day's solar curve with solar noon, a test that needs no
   other data source. The monthly median centre sits 49 to 65 minutes after solar noon from
   September 2023 to March 2024, and within a few minutes of solar noon in the months before and
   after the window. éCO2mix's solar output is
   on time throughout. Tests that use hourly values leave those days out, except Figure 2, which
   moves the late hours one hour earlier rather than dropping them; tests that use the whole
   daylight window (06:00 to 18:00 UTC) keep them, because in winter a curve one hour late keeps
   all its energy inside that window.
3. **ENTSO-E's measured onshore wind output for France is probably stamped one hour late from
   15 September 2023 to 1 April 2024.** We did not measure this shift: we inferred it by analogy
   with the solar output in item 2, which is late on almost every day of the same window. Figure 2
   moves the onshore wind output in that window one hour earlier.
4. **ENTSO-E's copy of RTE's day-ahead and intraday solar forecasts is stamped about 30 minutes late
   from 2023 to June 2025, and one hour late from 4 July 2025 to 8 January 2026.** The same
   solar-noon test puts the forecast's centre 15 to 45 minutes after the measured curve before July
   2025, and 57 minutes after it in December 2025. Moving the December 2025 forecast one hour
   earlier cut its mean absolute error against éCO2mix from 0.54 to 0.22 GW. We did not edit RTE's
   published forecast in any score: every scored solar day falls on or after 9 January 2026, when
   the forecast is on time. The exploratory hourly tests move the July 2025 to January 2026 window
   one hour earlier, and report a version with those days dropped. RTE's wind forecasts on ENTSO-E
   show a weaker version of the same pattern, and we left them uncorrected.
5. **éCO2mix's consolidated files label the measured consumption, wind, and solar columns 30 minutes
   later than ENTSO-E's start-of-period convention, which fits an end-of-period label.** National
   solar output from the consolidated files correlates with ENTSO-E's at 0.989 as
   stamped and 0.996 with the stamps moved 30 minutes earlier (March to August 2026). RTE's own
   forecast columns in the same files are on time: moving the day-ahead forecast column made its
   mean absolute difference from ENTSO-E's day-ahead forecast grow from 0.19 to 0.89 GW. We moved
   only the measured columns. The real-time files need no shift.
6. **RTE's day-ahead solar forecast on ENTSO-E is zero for every hour of 2 January, 1 February,
   1 March, and 25 to 31 March 2026.** On 1 February the measured output peaked at 6.86 GW, so the
   zeros mark a gap in publication rather than a forecast. We found the gap because 1 February first
   appeared in our scoring as RTE's largest error among the normal days, at 5.87 GW, although no
   forecast error lay behind it; the one day raised RTE's normal-day mean absolute error from 0.66
   to 0.74 GW. A rule in the code now drops every such day for every forecast compared.
7. **ENTSO-E's files for years before 2026 are labelled in French local time, with the autumn
   clock-change hour appearing twice.** The first column is headed `MTU (CET/CEST)`, so the labels
   cannot be parsed into unique times. We built each row's UTC time from the start time in the file
   name and the row's position, and checked that every file holds exactly as many rows as its time
   range: 8,760 hours, or 8,784 in 2024.
8. **ENTSO-E's 2026 imbalance-price file is labelled in French local time, although the other 2026
   files are labelled UTC.** The first column is headed `ISP (CET/CEST)`. We built the UTC time from
   the file name in the same way, and checked that every one of the 35,040 labels equals the local
   time we derived.
9. **The hour starting 23:00 UTC on 31 December 2025 is missing from ENTSO-E's generation files.**
   The 2025 file ends at French midnight and the 2026 file starts at 00:00 UTC, so neither holds
   that hour. The day keeps 23 hours and no result changes.
10. **The LSA SAF satellite radiation files for 2024 are empty.** The study plan named the Land
    Surface Analysis Satellite Application Facility's (LSA SAF's) radiation retrieval as the measured
    sunshine, but its 2024 files hold no values. We used the SARAH-3 retrieval in its place. The
    measured weather used on this page starts on 25 January 2024.
11. **Two smaller oddities.** ENTSO-E's measured solar output shows about 0.2 to 0.25 GW in winter at
    the hours starting 06:00, 07:00, 17:00, and 18:00 UTC, when the forecast and éCO2mix are both
    near zero. ENTSO-E's onshore wind output for the hour starting 13:00 UTC on 12 February 2026
    reads 8.58 GW between neighbours of 13.27 and 14.36 GW, where éCO2mix shows a shallower storm dip
    to about 13.6 GW. Neither touches a result on this page.

## Results

### The data

**Monday's misses stand out against three winters of RTE's forecasts, and nearly all of the
combined shortfall came from solar output.** Figure 2 ranks each winter day since December 2023 by
the hour in which solar and wind output together fell furthest below RTE's day-ahead forecast.

![Figure 2: for each winter day since December 2023, the largest hourly shortfall of solar and wind
output against RTE's day-ahead forecast; Monday 7 December 2026 ranks among the largest, and its
shortfall came almost entirely from solar output.](assets/france-dec-2026/fig-wind-solar-winters.svg)

**Ranked by its worst hour, Monday 7 December had the 24th largest wind-and-solar shortfall of
274 winter days, and the 6th largest of 183 once winter 2023-24 is left out.** RTE's onshore wind
forecast ran about 1 GW high on average in winter 2023-24, which lifts that winter's shortfalls.
The lower panel of Figure 2 draws each source's shortfall hour by hour on Monday, against the median
of the other winter days. Monday's shortfall was solar output, at up to 3.8 GW in the hour starting
12:00 UTC, while onshore wind ran slightly above its forecast at midday and offshore wind stayed
close to its forecast.

**éCO2mix and ENTSO-E describe the same solar output on two different levels.** In January and
February 2026, éCO2mix's consolidated national solar output sat 0.70 and 1.23 GW above ENTSO-E's at
midday. Part of that gap appears on every sunny hour, which fits the self-consumed output described
in [What RTE's and ENTSO-E's solar and consumption figures
include](#what-rtes-and-entso-es-solar-and-consumption-figures-include). The ratio of éCO2mix's to
ENTSO-E's solar output rises by a further 0.05 to 0.1 on hours with a day-ahead price at or below
zero, which fits output curtailed when prices were negative.

### Demand

#### The toy demand model is less accurate than RTE's forecast on ordinary days

![Figure 3: the toy demand model, given measured weather, in both specifications, against measured
demand and RTE's day-ahead forecast hour by hour on Monday 7 and Tuesday 8 December, with each
specification's mean absolute midday error on 144 normal winter weekdays compared with
RTE's.](assets/france-dec-2026/fig-demand-part-a.svg)

**Given the measured weather, the revised toy demand model's mean absolute midday error on normal
winter weekdays is 1.28 times RTE's, and the planned specification's is 1.54 times.** On the 144
normal winter weekdays whose measured demand and RTE forecast both come from ENTSO-E, the revised
toy model's mean absolute midday error is 1.77 GW, the planned specification's is 2.13 GW, and
RTE's is 1.39 GW. The plan set a gate before any result: Part A's split of Monday's miss counts as
a planned result only if the model's error is at most 1.25 times RTE's on the normal days of every
year, and the page labels the split "indicative" if the 2026 days alone disagree. The plan first
named the 2026 days as the gate, and moved the gate to every year after a quick trial run had been
seen; the move changes no result here, because both specifications fail on both sets of days. The
revised toy model's error is 1.28 times RTE's on every year and 1.79 times on 2026 alone; the
planned specification's is 1.54 and 1.56 times. The lower panel of Figure 3 draws each
specification's mean absolute midday error minus RTE's, with its 95% interval; both intervals lie
wholly above zero.

**The plan drops the split of Monday's miss into a weather part and a remainder (contrast a) when the
gate fails; this page still shows the split, as a disclosed departure from the plan, and the split
is indicative only.** The split swaps the measured weather for each weather model's day-ahead
forecast and measures how much Monday's toy forecast changes, against the change on a normal winter
weekday. In the revised specification, the weather part (temperature and sunshine together) is
1.88 GW for IFS, 0.95 GW for ICON-EU, and 2.74 GW for ARPEGE. The planned specification's
temperature part is given in the next section.

**Given the measured weather, the toy demand model still missed Monday's midday demand by 5.1 to
8.2 GW, so temperature and sunshine, as this model uses them, leave a large part of the miss
unexplained.** The range spans the two specifications; the planned specification sits at the upper
end, at 8.2 GW (contrast c, planned). The upper panels of Figure 3 show both specifications below
measured demand in every hour of Monday. The revised model missed Monday by 5.09 GW, or 4.34 GW
measured from its usual midday error on normal winter weekdays, at the 98.6th percentile of those
days; RTE's day-ahead forecast missed by 5.39 GW, or 6.33 GW measured from its own usual midday
error, at the 100th. The revised model's figures are a revision made after the event, not a
planned result.

#### How much of Monday's demand miss temperature explains

**The temperature part of the weather explanation lies somewhere between 0.15 and 5.2 GW, and these
data cannot narrow the range.** The range depends on which temperature forecast is assumed and on
how fast demand follows temperature, and we do not know which temperature forecast RTE used. The low
end comes from the planned specification. Swapping measured temperature for each weather model's
forecast changes the planned specification's Monday forecast, against the change on a normal day,
by 0.15 GW for ICON-EU, 0.6 GW for IFS, and 1.2 GW for ARPEGE (the temperature part of contrast a,
indicative only). The toy model takes most of its response to temperature from the 72-hour mean,
which the forecasts barely changed, so these lower figures assume demand reacts slowly. The high end
comes from the revised specification. Its sensitivity of demand to temperature runs from 1.8 to
2.1 GW per °C across normal winter weekdays, the coldest third of them, and Monday; applying that
sensitivity in full to ARPEGE's temperature error, which assumes demand reacts at once, gives 4.4
to 5.2 GW. The planned specification's sensitivity of 1.4 to 1.8 GW per °C, applied the same way,
gives 3.4 to 4.4 GW. ARPEGE serves here as one of the five forecasts that were unusually warm, not as
RTE's input.

**France's midday demand rises by between about 1.7 and 2.1 GW for each degree Celsius colder,
depending on the method, when the cold lasts 3 days** (contrast b). The planned specification gives
1.80 GW per °C for a 1 °C drop and 1.74 GW per °C for a 2 °C drop on normal winter weekdays (planned).
The revised specification, a revision made after the event, gives 2.14 and 2.08 GW per °C. A
straight-line fit of measured midday demand on temperature gives 1.79 GW per °C, and the same fit on
RTE's own forecast gives 1.69 GW per °C.

#### Which weather forecasts were too warm on Monday

**At midday on Monday, five of the eight day-ahead temperature forecasts we examined were unusually
warm.** Against their usual error on normal winter weekdays, the forecasts were warmer by 0.6 °C for
ICON-EU, 1.5 °C for IFS, 2.4 °C for ARPEGE, and 2.6 °C for Météo-France's AROME. Part of each error
is the forecast and part is where the forecast is read. Table 2 splits each weather model's error at
the stations into two parts (contrast d, planned), and measures both parts against ECMWF's IFS
analysis for every weather model, not against each model's own analysis. An analysis is a weather
model's best estimate of the current conditions, built from observations. The first part, forecast
minus the IFS analysis, is the weather model's own error. The second part, the IFS analysis minus
the stations, is the same for every weather model: on Monday the IFS analysis was 0.53 °C warmer
than the stations, relative to its usual difference, which is consistent with fog and still air near
the ground keeping the stations colder than the grid around them. Table 2 measures the usual error
over a shorter reference period, the 15 weekdays from 16 November to 5 December 2026, so its totals
differ from the anomalies above: ARPEGE's total is 1.74 °C rather than 2.4 °C. Against that
reference period, five weather models were warmer on Monday than on any of the 15 reference days,
while ICON-EU (+0.22 °C), the Met Office's model (+0.05 °C), and ECMWF's machine-learned AIFS
(−0.38 °C) were not unusually warm.

Table 2: Monday's midday temperature forecast error at the weather stations, against its mean over
the 15 weekdays from 16 November to 5 December 2026, split into two parts, °C.

| Weather model | Forecast minus ECMWF's IFS analysis | IFS analysis minus stations | Total, against the usual error |
|---|---|---|---|
| GFS (NOAA) | 3.47 | 0.53 | 4.00 |
| HARMONIE-AROME (KNMI) | 1.93 | 0.53 | 2.46 |
| AROME (Météo-France) | 1.54 | 0.53 | 2.08 |
| ARPEGE (Météo-France) | 1.21 | 0.53 | 1.74 |
| IFS (ECMWF) | 0.94 | 0.53 | 1.47 |
| ICON-EU (DWD) | −0.31 | 0.53 | 0.22 |
| Global deterministic (Met Office) | −0.48 | 0.53 | 0.05 |
| AIFS (ECMWF, machine-learned) | −0.92 | 0.53 | −0.38 |

**Monday is one weather episode, not a ranking of weather models.** Which weather model was closest
on one foggy day says little about which is closest on most days, and the regional points sample
patchy fog at one place per region.

#### A day-ahead demand forecast from public data

![Figure 4: the toy demand model given public weather forecasts and recent demand, against measured
demand and RTE's day-ahead forecast hour by hour on Monday 7 and Tuesday 8 December, with the toy
forecast's 90% band, and the mean absolute midday error of each weather input on 103 normal winter
weekdays compared with RTE's.](assets/france-dec-2026/fig-demand-part-b.svg)

**A simple day-ahead demand forecast built from public data missed Monday's midday demand nearly as
badly as RTE's forecast in raw terms, and less badly once each forecast's usual bias is removed.**
The toy forecast missed by 5.8 GW, against RTE's 5.4 GW. Measured from each forecast's usual midday
error on normal winter weekdays, the toy forecast missed by 4.2 GW and RTE's by 6.4 GW: larger than
on 97% of the normal winter weekdays for the toy forecast, and larger than on every one for RTE's.
On ordinary winter weekdays the toy forecast's mean absolute midday error is 1.45 times RTE's,
2.13 GW against 1.47 GW, a difference of 0.66 GW (95% interval 0.13 to
1.15); those figures come from the revised specification, a revision made after
the event. The planned specification missed Monday by 6.4 GW, and its mean absolute midday error on
ordinary days is 1.64 times RTE's, a difference of 0.94 GW (95% interval 0.44 to 1.43; planned). No
weather input stood out on Monday: toy forecasts built on IFS, ICON-EU, and ARPEGE alone missed by
5.4, 5.8, and 6.6 GW, and the study does not rank weather inputs on one day. The lower panel of
Figure 4 shows that on normal days none of the five weather inputs brought the toy forecast as close
to measured demand as RTE's forecast.

**The toy forecast's own uncertainty band missed Monday's demand in the early afternoon.** The
planned uncertainty forecast, a quantile XGBoost model, held the measured value inside its 90% band
in only 83% of ordinary midday hours, so this band was built after review instead. The purple band in
Figure 4 adds the 5th and 95th percentiles of the toy forecast's own earlier errors to the forecast.
The band is exploratory, and it held the measured value in 93% of ordinary midday hours against a
nominal 90%. Monday's demand lay above the band's 95% edge at 2 of the 5 midday hours, the hours
starting 13:00 and 14:00 UTC. On the 45 normal winter weekdays of 2026, a version trained only on
data from June 2025 onwards had a mean absolute midday error 1.34 times RTE's, against 1.40 times
for the version trained on data from March 2024 onwards, so these data do not show that a longer
history helps.

#### RTE's same-day forecast

**RTE's same-day forecast first departs from the day-ahead forecast at 09:00 UTC on Monday, and
caught most of the extra demand.** Table 3 compares the two forecasts' errors against éCO2mix's
real-time demand. éCO2mix does not record when each same-day value was issued, so the table shows
where the same-day forecast still missed, not when RTE updated it. The comparison is exploratory.

Table 3: measured demand minus forecast on Monday 7 December, GW, by hour starting (UTC).

| Hour starting | 07:00 | 09:00 | 12:00 | 15:00 | 17:00 | 20:00 | 22:00 |
|---|---|---|---|---|---|---|---|
| Day-ahead forecast | +0.8 | +2.3 | +5.6 | +7.0 | +4.7 | +3.6 | +1.8 |
| Same-day forecast | +0.8 | +1.3 | +2.2 | +1.2 | +0.4 to +0.6 | about 0 | −1.2 |

**From 17:00 to 21:00 UTC, the same-day forecast was within about half a gigawatt of measured
demand.** Which information drove the update — measured temperatures, fresh weather forecasts, or
the day's measured demand itself — and when each value was issued are questions for RTE's
forecasters below.

#### Why demand ran so far above forecast (exploratory, planned after the event)

**Everything in this section was planned after Monday's numbers were seen, and is exploratory.**
The section tests four explanations against Monday's hour-by-hour shape: a too-warm temperature
forecast, self-consumed solar output that did not arrive, a response to the red Tempo tariff that
did not happen, and an unusual day of a kind seen before. The section may say that an explanation
is consistent with the data, never that it caused the miss.

![Figure 5: demand minus RTE's day-ahead forecast, hour by hour from Saturday 5 to Tuesday
8 December, as a difference from its usual value on normal winter weekdays, with the same-day
forecast's error and, below, solar output minus RTE's solar forecast; Monday's excess built through
the day, peaked in the afternoon, and lasted after dark.](assets/france-dec-2026/fig-explain-hourly-excess.svg)

**Monday's extra demand built through the morning, peaked at +6.9 to +7.7 GW from 12:00 to
15:00 UTC, and was still +3.1 to +5.2 GW from 17:00 to 22:00 UTC.** The top panel of Figure 5
draws demand minus RTE's day-ahead forecast as a difference from its normal mean at the same hour,
with the middle 80% of the 162 normal weekdays shaded grey and the same-day forecast's error
dashed. The excess fell to about zero at 23:00 UTC, French midnight, where Tuesday's day-ahead
forecast takes over. Saturday and Sunday ran 1.4 and 1.8 GW above their usual weekend error at
midday, so the episode may have begun at the weekend. The lower panel draws solar output minus
RTE's solar forecast, which fell furthest short at midday on Monday and was zero after dark. A
cause tied to sunshine predicts no excess after dark, so most of the evening excess needs another
explanation.

![Figure 6: the extra demand on Monday hour by hour, beside the extra demand implied by the
day-ahead temperature forecasts' errors against their usual bias, with ARPEGE's and IFS's
temperature anomalies below.](assets/france-dec-2026/fig-explain-temperature-anomaly.svg)

**Several day-ahead temperature forecasts, ARPEGE's among them, were warmer than their usual error
on Monday afternoon, in a daytime shape like the extra demand, but the demand they imply is smaller
than the excess.** The lower panel of Figure 6 draws the anomaly: ARPEGE's rose from 0.1 to 0.3 °C
overnight to 2.6 to 2.9 °C from 12:00 to 14:00 UTC, and had faded to about zero by 20:00 UTC. The
upper panel converts each anomaly to demand. At midday, ARPEGE's anomaly implies 1.7 GW (95%
interval 0.9 to 2.7) from the day-to-day relation of RTE's error to ARPEGE's temperature error. That
1.7 GW is biased low if RTE's forecast did not use ARPEGE, because an input measured with error
weakens a fitted slope (the errors-in-variables effect). The revised toy demand model's sensitivity
of 1.8 to 2.1 GW per °C gives 4.4 to 5.2 GW, and the planned specification's sensitivity of 1.4 to
1.8 GW per °C gives 3.4 to 4.4 GW, against an excess of 6.3 GW. The shapes correlate at 0.91 from
08:00 to 18:00 UTC, but the excess lies inside the implied band in 0 of 11 hours. The rule fixed
before this test was run therefore says the temperature error does not account for the excess: it
matches the shape, not the size. A temperature error smoothed over 6 hours, a stand-in for buildings
cooling slowly, carries only 1.1 GW into the evening, against an evening excess of 4.4 GW.

![Figure 7: on normal winter weekdays, the day's demand miss against the day's solar miss, 06:00
to 18:00 UTC means, with Monday and Tuesday marked.](assets/france-dec-2026/fig-explain-solar-scatter.svg)

**On winter weekdays when solar output fell short of its forecast, demand tended to run above RTE's
forecast, and Monday had the largest shortfall of both.** Figure 7 plots one dot per normal winter
weekday. Across those days, each gigawatt of missing solar output goes with 0.43 GW (95% interval
0.00 to 0.92) of extra demand, and with 0.15 GW (−0.29 to 0.59) once ARPEGE's temperature error is
allowed for. Our inference from the data, not a published fact, is that ENTSO-E's solar
figures leave out self-consumed rooftop output; if so, a shortfall in that output shows up as extra
demand. RTE's capacity figures put the effect at about 0.7 GW of
Monday's midday miss, at the self-consumed solar capacity of the end of 2025. The ratio of
ENTSO-E's to éCO2mix's solar output puts it at 0.4 GW, and the gap between éCO2mix's and ENTSO-E's
consumption at 0.3 GW. Self-consumed solar output may therefore account for about 0.7 GW of the
6.3 GW midday excess, and only if RTE's demand forecast assumed the sunny day that RTE's solar
forecast assumed. The rest of the slope is lighting
or other causes that this chart cannot separate.

![Figure 8: RTE's midday demand miss on the 10 normal winter weekdays most similar to Monday, and
to Tuesday, in temperature, sunshine, and temperature-forecast error.](assets/france-dec-2026/fig-explain-analogues.svg)

**Among its 10 most similar normal winter weekdays, Monday had the largest midday demand miss, and
Tuesday the second largest among its own.** Similar means close on midday temperature, the day's
temperature range, midday sunshine, the 72-hour mean temperature, and ARPEGE's temperature anomaly.
Figure 8 draws each day's midday excess over RTE's forecast, one row per day. Days like Monday have
not, on this evidence, been routinely hard for RTE's forecast: Monday's midday excess was 6.3 GW,
against a mean of 0.9 GW for its 10 nearest neighbours.

**The extra demand did not follow the red Tempo day's boundaries.** The red day's peak-price hours
start at 06:00 and end at 22:00 French time. At 06:00 the excess showed no distinct step: it changed
by 0.2 GW less than on past red weekdays. At 22:00 the excess fell by 1.0 GW more than on past red
weekdays, a larger fall than on any of the 62 past red weekdays, then rose again slightly in the
next hour. The largest fall came at French midnight, where the forecast day ends: the excess fell by
3.0 GW more than on past red weekdays. On days with a midday temperature of 4 to 8 °C, red days and
white days show no detectable difference in RTE's midday miss (−0.12 GW, 95% interval −1.11 to
0.79). Both results argue against a red-day response that did not happen as the main explanation.

**A regional cut does not separate the explanations.** Across the 12 regions, Monday's unexplained
demand per head correlates with ARPEGE's regional temperature anomaly at 0.76 when the baseline is
driven by forecast temperature, and at 0.68 when it is driven by measured temperature. With
12 regions, neither correlation carries an interval.

### Solar

#### Satellite images of France on 6 to 8 December

**Low cloud covered most of northern and central France from Sunday to Tuesday, while the
Mediterranean coast stayed clear.** Figure 9 shows true-colour satellite photographs, mostly taken
in the early afternoon. The late-November day, chosen by rule as the day with the highest mean solar
output in the 14 days before 6 December, shows how the same country looks with little cloud. Each
panel gives the mean of RTE's day-ahead solar forecast and of measured solar output over the hours
starting 11:00, 12:00, and 13:00 UTC, a narrower window than this page's midday.

![Figure 9: four satellite images of France: a Saturday 28 November 2026, and Sunday 6, Monday 7, and
Tuesday 8 December 2026, when low cloud covered most of the north and centre of the country and solar
output fell short of RTE's day-ahead forecast; a clearer late-November day is shown for
contrast.](assets/france-dec-2026/fig-satellite.jpg)

*Draft figure: its text has not yet been reviewed.*

#### Every weather model forecast too much sunshine

**On Monday every one of the 8 weather models we examined forecast more midday sunshine than the
SARAH-3 satellite retrieval estimated, by 1.2 to 4.2 standard deviations of its own usual error.**
Table 4 compares each weather model's day-ahead forecast of sunshine at ground level with the
satellite, averaged over the 12 regional points and the midday hours, and expresses the excess as a
z-score: the excess minus the weather model's usual excess on winter days, divided by the usual
day-to-day spread. No toy model sits between the forecast and the satellite in this comparison.

Table 4: day-ahead forecast of midday sunshine minus the satellite's measurement, W/m², with its
z-score against the same weather model's December, January, and February days.

| Weather model (centre) | Sun 6 Dec | z | Mon 7 Dec | z | Tue 8 Dec | z |
|---|---|---|---|---|---|---|
| HARMONIE-AROME (KNMI) | +120 | 3.3 | +155 | 4.2 | +44 | 1.4 |
| IFS (ECMWF) | +85 | 2.6 | +122 | 3.9 | +47 | 1.3 |
| ARPEGE (Météo-France) | +98 | 3.0 | +120 | 3.7 | +46 | 1.4 |
| AIFS (ECMWF, machine-learned) | +56 | 3.2 | +65 | 3.6 | +23 | 1.8 |
| AROME (Météo-France) | +75 | 2.0 | +125 | 3.5 | +34 | 0.7 |
| GFS (NOAA) | +144 | 2.9 | +155 | 3.2 | +62 | 1.2 |
| Global deterministic (Met Office) | +26 | 1.6 | +40 | 2.1 | +32 | 1.8 |
| ICON-EU (DWD) | +28 | 1.1 | +31 | 1.2 | −3 | 0.0 |

**ICON-EU forecast the smallest excess on all three days, and the two-day-ahead forecasts tell the
same story.** At two days ahead, ICON-EU's Monday z-score is 1.8 against 3.0 to 3.6 for AIFS, IFS,
GFS, and ARPEGE. Monday is one weather episode read at one point per region, and fog is patchy at
scales far smaller than a region, so the table does not show which weather model handles fog
better in general. The satellite retrieval itself can struggle under fog, a limitation of the
satellite estimate rather than of the forecasts.

#### A day-ahead solar forecast from public data

![Figure 10: the toy solar forecast given public weather forecasts issued two days ahead, against
RTE's day-ahead solar forecast and measured output, hour by hour on Monday 7 and Tuesday
8 December, with the mean absolute midday error of each weather input on 57 normal winter days
compared with RTE's.](assets/france-dec-2026/fig-solar-part-c.svg)

**The toy solar forecast, given the mean of five weather models' forecasts issued two days ahead,
over-forecast Monday's midday solar output by 1.85 GW, against 3.08 GW for RTE's forecast, on a day
when every weather model forecast too much sun.** The upper panels of Figure 10 draw measured solar
output, RTE's day-ahead forecast, and the toy solar forecast hour by hour through the daylight hours
of Monday and Tuesday. Both forecasts sit above measured output through the middle of both days, and
the toy forecast sits between RTE's forecast and measured output. Monday's toy error was larger than
on 96% of the 57 normal winter days, and RTE's was larger than on all of them (planned). On Tuesday
the toy forecast over-forecast by 1.12 GW, at the 82nd percentile of the normal days, and RTE's
forecast by 1.85 GW, at the 98th.

**On normal winter days the toy solar forecast is less accurate than RTE's: its mean absolute midday
error is 0.82 GW against RTE's 0.60 GW, 1.38 times as large (planned).** The difference of 0.23 GW
(95% interval 0.06 to 0.40, from 10 weekly blocks) is statistically significant at the 5% level. The
toy forecast runs on average 0.20 GW high at midday on those days, and RTE's forecast 0.07 GW low,
so neither forecast's usual bias explains much of Monday's miss. The lower panel of Figure 10 draws
each weather input's mean absolute midday error minus RTE's, with its 95% interval. The toy
forecast with the smallest error is the one built on ECMWF's machine-learned AIFS alone, at
0.75 GW. The 95% interval of its difference from RTE's error, −0.03 to 0.34 GW, includes zero.
That comparison picks the best of eight weather inputs after the event, so it is exploratory.

**The score depends on which measure of solar output is taken as the truth.** Both forecasts sit
close to ENTSO-E's level of solar output. Over the 57 days, éCO2mix's consolidated national solar
output sits 0.87 GW above ENTSO-E's at midday. Scored against éCO2mix instead, both forecasts look
worse, and the toy forecast's mean absolute midday error is 0.95 times RTE's, because the toy
forecast's usual bias lies closer to éCO2mix's level.

**The national error hides larger errors region by region.** ICON-EU's one-day-ahead
forecast, for example, missed Monday's national midday output by only 0.03 GW, while the absolute midday
errors of its 12 regions sum to 1.69 GW. The one-day-ahead forecasts of some weather models may be
fresher than RTE could have used, so the conclusions above rest on the two-day-ahead forecasts.

### Wind

**Wind output stayed close to RTE's day-ahead forecast throughout the episode.** Over Monday as a
whole RTE's forecast was 0.29 GW above measured wind output, against an average of 0.21 GW on
normal winter days, an ordinary day at the 56th percentile. Tuesday
was similar, at 0.16 GW. Figure 2 shows that wind added little to Monday's combined shortfall: in
the hour starting 13:00 UTC, wind output ran 0.27 GW above forecast, slightly offsetting the solar
and demand misses.

### Prices

![Figure 11: electricity prices in France from 1 to 10 December 2026: the imbalance price paid by companies
short of electricity averaged 788 euros per megawatt-hour on Monday 7 December, about three times a
normal weekday, while the day-ahead price rose by about a fifth.](assets/france-dec-2026/fig-prices.svg)

*Draft figure: its text has not yet been reviewed.*

**The imbalance price rose sharply at the same time as the misses, while the day-ahead price did
not; this page does not test what drove the imbalance price.** The imbalance
price is what RTE charges a company that put less electricity into the grid, or took more out, than
it had contracted. On Monday that price averaged 788 euros per megawatt-hour and peaked at 4,711,
against a mean of 271 and a mean daily maximum of 475 on the 12 complete weekdays from 23 November
to 10 December, without 7 and 8 December. The day-ahead price, set in an auction on Sunday before
the misses were known, averaged 317 euros per megawatt-hour against 268. RTE may still revise the
December imbalance prices, because ENTSO-E marks the matching imbalance volumes as not yet final.

**A red Tempo day does not explain Monday's imbalance price on its own.** The reference set
holds two earlier red weekdays, 26 and 30 November, and both had ordinary imbalance prices.
Tuesday's imbalance price averaged 362 euros per megawatt-hour, above normal but far below
Monday's.

**Figure 11 draws both prices every 15 minutes from 1 to 10 December, then Monday's hourly prices
against the range and median of the other weekdays.** On Monday the imbalance price rose far above
the other weekdays' range from the morning to the early evening, French time, while the day-ahead
price stayed inside that range.

## Discussion

**For anyone forecasting French demand on a cold, foggy winter day, the evidence here points to the
temperature forecast as the place to look first, and to a same-day update as the fastest
safeguard.** Five of the eight day-ahead temperature forecasts we examined were unusually warm on
Monday afternoon, in the same shape as the extra demand, and RTE's same-day forecast, which first
departs from the day-ahead forecast at 09:00 UTC, caught most of the miss.
The evidence does not show how much of the miss the temperature forecast caused, because the size
of the implied demand depends on how fast demand follows temperature, which these data cannot pin
down.

**For anyone forecasting French solar output, averaging weather models did not remove Monday's
error, because every weather model we examined forecast too much sun.** The toy solar forecast built
on the mean of five weather models' forecasts issued two days ahead over-forecast Monday's midday
output by 1.85 GW, against 3.08 GW for RTE's forecast. The weather models disagreed about how much
too much, and the disagreement itself may be a useful warning sign; this page has not tested that.

**These questions for RTE's forecasters would settle what public data cannot:**

1. Which temperature forecast, and from which run, fed the day-ahead demand forecast for Monday 7
   December, and how fast does RTE's model let demand follow a temperature change?
2. Does the day-ahead demand forecast model self-consumed rooftop output, and on the basis of
   éCO2mix's gross consumption or of ENTSO-E's load? Which self-consumed solar output does each of
   éCO2mix's consolidated series, éCO2mix's real-time series, and ENTSO-E's load include?
3. When was each value of Monday's same-day forecast issued, and what moved the forecast from
   09:00 UTC: measured temperatures, a fresh weather forecast, or the day's measured demand?
4. Will the consolidated éCO2mix data revise Monday's real-time demand, and by how much?
5. What explains the day-ahead forecast's usual midday position about 0.9 GW above ENTSO-E's
   actual load on normal winter weekdays?

## Proposed follow-up study

**A follow-up could test, across past winters, whether a warm daytime temperature-forecast error in
fog predicts RTE's demand miss.** This study learned that Monday's temperature anomaly had the right
shape but explained only part of the size, and that the answer hinges on how fast demand follows
temperature. The follow-up would ask: on fog days since 2024, does the hour-by-hour
temperature-forecast anomaly, passed through a response with a fitted time lag, account for the size
of RTE's demand miss? The follow-up would also re-read Monday once the consolidated éCO2mix data for
December 2026 are published. Rough cost: about a day of agent time, a few megabytes of download, no
spend. The case for the follow-up is that it turns one episode into a test across many days; the
case against is that fog days with warm forecast errors may be too few to fit a time lag, and RTE's
answer to question 1 above might settle the matter faster.

## Limitations

- **One episode.** Monday and Tuesday are two days of one weather episode, and every statement about
  them is a case study.
- **Hindsight.** We chose the day after the event, and the toy models' designs were reviewed with
  the event in view. The toy demand model's revised specification was chosen after Monday's numbers
  had been seen, which is why both specifications are shown.
- **Toy models.** The demand and solar models are simple XGBoost models built for this page, not
  Open Climate Fix's forecasts. One national demand model with population-weighted temperatures is
  not how RTE forecasts.
- **Settled values can change.** Monday's measured demand and solar output are real-time
  estimates, and the December imbalance prices are not yet final.
- **Weather read at points.** Weather forecasts are read at one point per region, and patchy fog can
  sit on either side of a point.
- **Short solar history.** The 57 scored solar days fall in 10 ISO weeks, because ENTSO-E's copy
  of RTE's solar forecast is mis-stamped before 9 January 2026.
- **Two measures of solar output.** éCO2mix and ENTSO-E differ in level, and a forecast's score
  depends on which one it is scored against.
- **Unknown inputs.** RTE's weather inputs, issue times, and treatment of self-consumed output are
  not public, so no result here can be tied to RTE's method.
- **Exploratory tests.** The 41 exploratory results of the section on why demand ran so far
  above forecast share their weeks and are not corrected for multiple comparisons.

## Scope

The page covers mainland France's national demand, solar output, and wind output from 1 to
9 December 2026, and the day-ahead and imbalance prices. The page does not cover other countries,
the reasons for any individual consumer's demand, RTE's balancing actions, intraday markets, or how
the electricity system was operated on the day. Wind output is covered only as far as its forecast
error.

## Data and code availability

**Every input is public, and Table 1 gives each source's link and licence.** The appendix below
shows how to fetch each one. The code is in this repository under `studies/france_dec_2026_misses/`,
at the commit that merges this page. The toy demand and solar models use XGBoost 3.4.1, with 300
trees of depth 5, a learning rate of 0.05, a row subsample of 0.8, a column subsample of 1, and
2 seeds, fitted with XGBoost's `cuda` device, the study scripts' default. No result on this page was
posted to a leaderboard.

## Appendix: how we downloaded the data

**Every source is free; ENTSO-E needs a security token.** Register on the Transparency Platform,
then email transparency@entsoe.eu with the subject "Restful API access" to request a token, and keep
the token in the environment variable `ENTSOE_API_TOKEN`. Each snippet fetches a small slice with
the study's own parameters and needs `httpx` (and `polars` where shown).

**RTE éCO2mix** (use `eco2mix-national-tr` for real-time months after 31 August 2026, and
`eco2mix-regional-cons-def` for regions). The consolidated files stamp the measured columns
30 minutes late; the forecast columns are on time.

```python
import io
import httpx
import polars as pl

response = httpx.get(
    "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "eco2mix-national-cons-def/exports/csv",
    params={
        "where": "date_heure>=date'2026-01-01T00:00:00Z' AND date_heure<date'2026-02-01T00:00:00Z'",
        "select": "date_heure,consommation,eolien,solaire,prevision_j1,prevision_j",
        "order_by": "date_heure",
        "delimiter": ",",
        "timezone": "UTC",
    },
    timeout=120,
)
national = pl.read_csv(io.StringIO(response.text))
```

**ENTSO-E Transparency Platform.** The study used the website's CSV exports; the REST API returns
the same series as XML. Files before 2026 are in French local time (see the data problems above).

```python
import os
import httpx

params = {
    "securityToken": os.environ["ENTSOE_API_TOKEN"],
    "periodStart": "202612062300",
    "periodEnd": "202612072300",  # the French day of 7 December
}
FRANCE = "10YFR-RTE------C"
actual_load = httpx.get(
    "https://web-api.tp.entsoe.eu/api",
    timeout=120,
    params={**params, "documentType": "A65", "processType": "A16", "outBiddingZone_Domain": FRANCE},
).text
# Day-ahead load: processType A01. Solar forecast: documentType A69, processType A01,
# psrType B16, in_Domain FRANCE. Imbalance prices: documentType A85, controlArea_Domain FRANCE.
```

**Open-Meteo Previous Runs** (one point per region; the study used 8 weather models). Radiation is
a mean over the hour ending at the label; temperature is the value at the label.

```python
import httpx

hourly = httpx.get(
    "https://previous-runs-api.open-meteo.com/v1/forecast",
    params={
        "latitude": 48.7,
        "longitude": 2.5,
        "start_date": "2026-12-05",
        "end_date": "2026-12-08",
        "timezone": "GMT",
        "models": "meteofrance_arpege_europe",
        "hourly": "shortwave_radiation_previous_day2,temperature_2m_previous_day2",
    },
    timeout=120,
).json()["hourly"]
```

**Satellite radiation (SARAH-3) through Open-Meteo.** Ask for the retrieval by name, because the
default blends in a forecast.

```python
import httpx

hourly = httpx.get(
    "https://satellite-api.open-meteo.com/v1/archive",
    params={
        "latitude": 48.7,
        "longitude": 2.5,
        "start_date": "2026-12-05",
        "end_date": "2026-12-08",
        "timezone": "GMT",
        "models": "eumetsat_sarah3",
        "hourly": "shortwave_radiation",
    },
    timeout=120,
).json()["hourly"]
```

**Météo-France hourly stations** (one compressed file per département; `T` is the temperature in
°C, labelled in UTC).

```python
import gzip
import httpx

url = (
    "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/"
    "H_75_latest-2025-2026.csv.gz"
)
text = gzip.decompress(httpx.get(url, timeout=120).content).decode("utf-8")  # ';'-separated
```

**Energy-Charts day-ahead prices** (hourly until 30 September 2025, every 15 minutes after).

```python
import httpx

payload = httpx.get(
    "https://api.energy-charts.info/price",
    params={"bzn": "FR", "start": "2026-12-01", "end": "2026-12-09"},
    timeout=120,
).json()  # keys "unix_seconds" and "price"
```

**NASA GIBS satellite images.** A blank image of about 14 KB means the layer has no data that day.

```python
import httpx

image = httpx.get(
    "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi",
    params={
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
        "SRS": "EPSG:4326",
        "BBOX": "-5.5,41,10,51.5",
        "WIDTH": 1550,
        "HEIGHT": 1050,
        "FORMAT": "image/jpeg",
        "TIME": "2026-12-07",
    },
    timeout=120,
).content
```

**Tempo calendar, school holidays, and population.**

```python
import httpx

tempo = httpx.get(
    "https://www.api-couleur-tempo.fr/api/joursTempo", params={"periode": "2026-2027"}, timeout=60
).json()  # libCouleur: Rouge, ...
holidays = httpx.get(
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/"
    "fr-en-calendrier-scolaire/exports/csv",
    params={"delimiter": ";"},
    follow_redirects=True,
    timeout=120,
).text
communes = httpx.get(
    "https://geo.api.gouv.fr/communes",
    params={"fields": "code,population,centre,codeRegion", "format": "json"},
    timeout=120,
).json()
```

## Reproducing the figures

Set `DATA_PATH_INTERNAL` and the three dummy `NGED_S3_BUCKET_*` variables as `CLAUDE.md` describes,
put `S=$DATA_PATH_INTERNAL/studies/per_study/france_dec_2026_misses`, and run, in order, with
`PYTHONPATH=studies/france_dec_2026_misses`:

```bash
uv run python studies/france_dec_2026_misses/fetch_data.py
uv run --with dynamical-catalog --with xarray --with zarr --with icechunk \
    python studies/france_dec_2026_misses/fetch_extra.py
uv run python studies/france_dec_2026_misses/fetch_more.py --part all
uv run python studies/france_dec_2026_misses/fetch_satellite.py --output-dir $S/inputs/satellite \
    --eco2mix-dir $S/inputs/eco2mix --entsoe-dir $S/inputs/entsoe
uv run python studies/france_dec_2026_misses/entsoe_check.py
uv run python studies/france_dec_2026_misses/build_demand_inputs.py
uv run --no-sync python studies/france_dec_2026_misses/fit_demand.py
uv run --no-sync python studies/france_dec_2026_misses/fit_solar.py
uv run python studies/france_dec_2026_misses/solar_radiation_vs_satellite.py
uv run python studies/france_dec_2026_misses/explain_demand_miss.py --data-dir $S --output-dir $S
uv run python studies/france_dec_2026_misses/wind_solar_winters.py --data-dir $S --output-dir $S/figures
uv run python studies/france_dec_2026_misses/chart_satellite.py --data-dir $S/inputs/satellite \
    --output-dir $S/figures
uv run python studies/france_dec_2026_misses/chart_prices.py --data-dir $S --output-dir $S/figures
uv run python studies/france_dec_2026_misses/chart_results.py --data-dir $S \
    --output-dir $S/figures/results
```

**The ENTSO-E CSV exports were downloaded by hand** from the Transparency Platform's website into
`$S/inputs/entsoe` and `$S/inputs/entsoe_prices`, before `entsoe_check.py` runs. `chart_results.py`
draws Figures 1, 3, 4, and 10.
