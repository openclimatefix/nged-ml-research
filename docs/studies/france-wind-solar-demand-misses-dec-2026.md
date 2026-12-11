# Why did France's demand and solar forecasts miss on 7 and 8 December 2026?

*Last updated: 11 December 2026, 18:16 UTC.*

> **This study is not part of Open Climate Fix's forecasting work for NGED.** NGED (National Grid
> Electricity Distribution) is the British electricity distribution network operator whose
> substation forecasts the rest of this site describes. This page sits here only because this
> repository holds the tools we use to run, review, and publish studies.

## Summary

**Most of the weather forecasts we examined did not foresee how much low cloud, with fog at some
stations, would cover northern and central France on Monday 7 December 2026, and so expected too
much sun.** On the same day, France's midday electricity demand ran 5.4 GW above the day-ahead
forecast of RTE (Réseau de Transport d'Électricité, the operator of France's high-voltage
electricity network). French demand rises steeply in cold weather, because many homes heat with
electricity. A temperature forecast that is too warm therefore leads to a demand forecast that is
too low. Too-warm temperature forecasts may explain part of Monday's demand miss, but by our
estimates not all of it. For anyone forecasting French demand or solar output, Monday shows that one
low-cloud episode misled most of the public weather forecasts we examined at once. Averaging several
weather forecasts therefore gave little protection on Monday. Either of two pieces of evidence could
change the explanation of the demand miss: RTE's own records of which weather forecast fed its
demand forecast, or a test across many past low-cloud days.

The demand and solar forecasts that this page builds are **toy models**: deliberately simple
machine-learning models built from decision trees (XGBoost models), made only to answer this page's
questions. The toy models are not Open Climate Fix's own demand and solar forecasting products, and
no sentence on this page compares those products with RTE's. The analysis is one weather episode,
studied after the event with hindsight.

![Figure 1: demand, temperature, solar output, and wind output in France against day-ahead forecasts
from 1 to 9 December 2026, with the usual range of forecast errors on normal winter weekdays and
weekends shaded; demand ran far above forecast and solar output far below on Monday 7 and Tuesday 8
December.](assets/france-dec-2026/fig-headline.svg)

**Figure 1 shows the two misses side by side with the forecast that did not miss.** Each of the
three power panels draws one quantity hour by hour across 1 to 9 December: the measured value, RTE's
day-ahead forecast, and shading where the measured value lies on nine normal winter days in ten
(RTE's forecast plus the 5th to 95th percentile of its error at the same hour). The shading on
weekdays comes from normal winter weekdays, and the shading on Saturday and Sunday from normal
winter weekend days chosen by the same rules. A normal winter weekday, on this page, is a working
day from December to February, from January 2024 to 4 December 2026, outside public holidays and the
low-cloud episode; [What a normal winter day means here](#what-a-normal-winter-day-means-here) gives
the full rule. Measured demand rose above the shading and measured solar output fell below it on
Monday and Tuesday, while wind output stayed inside it.

**The temperature panel compares a weather forecast with measured temperature, and the forecast's
usual gap matters more than the gap on any one day.** The panel draws the measured temperature at
Météo-France's weather stations, weighted by population, and the day-ahead forecast of ARPEGE,
Météo-France's global weather model, read at 12 regional points. At midday on normal winter
weekdays, ARPEGE's forecast reads on average about 2 °C below the stations. Part of that gap comes
from reading the forecast at the 12 regional points rather than at the stations. Over the 15
weekdays from 16 November to 5 December 2026, ARPEGE's midday forecast read 2.09 °C below the
measured temperature at the regional points, and still 1.32 °C below when read at the stations
themselves. Every weather model we examined reads colder at the regional points than at the
stations. The page therefore measures Monday's forecast error from each forecast's usual gap. This
page calls the difference between two errors the forecast's temperature anomaly: the forecast's
error on the day (forecast minus measured temperature), minus the forecast's usual error at the same
hour. A positive anomaly means the forecast sat further above, or less far below, the measured
temperature than the forecast usually does. A forecast's lead is how far ahead the forecast was
issued. This page reads weather forecasts issued one day and two days ahead.

- **How large were the misses?** Larger than on any normal day we compared them with. Midday on this
  page means the hours starting 10:00 to 14:00 UTC (Coordinated Universal Time), which are the hours
  starting 11:00 to 15:00 French time; the page labels each hour by its start. At midday on Monday,
  demand ran 5.4 GW (provisional) above RTE's day-ahead forecast, more than on any of 162 normal
  winter weekdays. Solar output fell 3.1 GW (provisional) short of RTE's solar forecast. Both
  measured values come from ENTSO-E (the European Network of Transmission System Operators for
  Electricity), whose Transparency Platform republishes RTE's figures. On nine normal winter
  weekdays in ten, measured midday demand lay between 3.7 GW below and 1.6 GW above RTE's forecast
  (161 days, the normal winter weekdays whose measured demand and RTE forecast both come from
  ENTSO-E). On nine normal winter weekdays in ten, measured midday solar output lay between 0.8 GW
  below and 1.1 GW above RTE's solar forecast (the 40 normal winter weekdays from 9 January 2026,
  before which ENTSO-E's copy of RTE's solar forecast is mis-timed) (Figure 1). With 40 days, each
  end of that solar range rests on about 2 days. The weekend shading for solar and wind output in
  Figure 1 rests on 15 weekend days.
- **How much of the demand miss can colder-than-forecast weather explain?** Part of it, by our
  estimates, but how much depends on which temperature forecast is assumed. On the 145 normal winter
  weekdays of the toy demand model's comparison, RTE's forecast sits on average 0.95 GW above
  measured demand at midday. This page takes that figure as RTE's usual bias. Later sections give
  alternative biases measured on other sets of days, and label each alternative as such. Measured
  from that usual bias, Monday's miss was 6.3 GW. RTE's usual midday bias depends on temperature: on
  the coldest tenth of normal winter weekdays, RTE's forecast sat on average at about measured
  demand. Because that cold-day bias is about zero, Monday's miss measured from the cold-day bias,
  about 5.4 GW, equals the miss between measured demand and RTE's published forecast ([the demand
  explanation](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event) gives the
  cold-day figures and their caveat). The temperature errors of the weather forecasts we examined
  account for −1.5 to +3.1 GW of that 6.3 GW miss at one day ahead and −1.3 to +3.9 GW at two days
  ahead, when passed through the revised version of our toy demand model. The revised version was
  specified after Monday's numbers were seen; the planned version is described below. A negative
  figure comes from a weather forecast that was colder than usual on Monday, which would have pushed
  the demand forecast up rather than down.
- **Would a simple demand forecast built from public data have missed as badly?** About as badly:
  our toy demand forecast, given weather forecasts issued two days ahead and the previous days'
  demand, missed Monday's midday demand by 5.8 GW in its revised specification and 6.4 GW in its
  planned specification, against RTE's 5.4 GW (Figure 4). Measured from each forecast's usual bias,
  the comparison depends on which normal days set that bias: for the revised toy forecast, 4.2 GW
  against 6.4 GW for RTE's forecast on 101 normal winter weekdays, 4.5 against 6.2 GW on the 44
  normal winter weekdays of 2026, and 6.3 against 6.1 GW on the 4 normal winter weekdays of
  December 2026.
- **Why was solar output so far below forecast?** Low cloud, with fog at some stations. On Monday
  each of the eight weather models we examined forecast more midday sunshine than a satellite
  estimated. For 7 of the 8 weather models, read one day ahead, the excess over the weather model's
  usual error was 2.1 to 4.2 times the usual day-to-day spread of that error. For the eighth,
  ICON-EU, the excess was 1.2 times the usual spread (Table 4). ICON-EU is the European version of
  ICON (ICOsahedral Nonhydrostatic), the weather model of the German weather service (Deutscher
  Wetterdienst, DWD). Our toy solar forecast, given the mean of five of those weather models'
  forecasts issued two days ahead, also over-forecast Monday's midday solar output, by 1.85 GW
  against RTE's 3.08 GW (Figure 12). A toy solar forecast built on a single weather model's
  two-day-ahead forecast over-forecast by 0.68 GW (AIFS, the Artificial Intelligence Forecasting
  System, the machine-learned weather model of the European Centre for Medium-Range Weather
  Forecasts) to 2.63 GW (GFS, the Global Forecast System of the US National Oceanic and Atmospheric
  Administration), across the five weather models that serve a two-day-ahead forecast. ICON-EU, the
  weather model with the smallest excess sunshine relative to its usual spread, over-forecast by
  0.99 GW. With the toy model's alternative (sensitivity) hyperparameters, ICON-EU and AIFS swap
  places (0.81 against 0.90 GW). The ranking of single weather models by toy miss is therefore not
  robust.
- **What happened to electricity prices?** The imbalance price is what RTE charges a balance
  responsible party (a company answerable for a group of producers and consumers) whose group was
  short of electricity. Over Monday that price averaged 788 euros per megawatt-hour (provisional),
  about 3 times the 271 euros per megawatt-hour averaged on 12 other weekdays from 23 November to 10
  December. The day-ahead price, set before the misses were known, was only 19% above normal (Figure
  13). This page does not test what drove the imbalance price.
- **What the data and methods can and cannot support.** The data show how large the misses were,
  when in the day they built up, and that seven of the eight weather models we examined expected
  unusually much sun and most expected too much warmth. The data cannot show which weather forecast
  RTE used, or how RTE's forecast treats red Tempo days and the rooftop solar output that households
  use themselves. A red day of the Tempo retail tariff of EDF (Électricité de France) is one of 22
  winter weekdays a year on which Tempo customers pay the tariff's highest price, from 06:00 to
  22:00 French time. RTE sets the colour of each day. The explanation of the demand miss therefore
  stays a set of questions for RTE's forecasters. Every analysis in "Why demand ran so far above
  forecast" below was designed after Monday's numbers were seen.

Take-home messages, one per use:

- **For anyone forecasting French demand:** on a cold day under low cloud, check each temperature
  forecast against its own usual error. Our toy demand forecast's average midday error, ignoring
  sign, is 1.45 times RTE's average midday error on normal winter weekdays in the revised
  specification and 1.64 times in the planned specification. A simple public-data demand forecast is
  therefore no substitute for RTE's forecast.
- **For anyone forecasting French solar output:** averaging weather models did not remove Monday's
  error, because seven of the eight weather models we examined forecast unusually much sun under the
  low cloud. Toy solar forecasts, each built on a single weather model's two-day-ahead forecast,
  over-forecast by 0.68 to 2.63 GW across the five weather models that serve a two-day-ahead
  forecast. The toy model's hyperparameters change which single weather model gave the smallest toy
  miss. No single weather model therefore stood out.
- **For RTE's forecasters:** the page ends with six questions that public data cannot answer, among
  them which temperature forecast fed Monday's demand forecast and how that forecast allows for
  self-consumed solar output and red Tempo days.

> **How this page was made.** The research question came from a human. Everything else — the code
> behind every result, the analysis, the figures, and the text — was written by Claude, Anthropic's
> AI model (for this page, Claude Opus 5.5 and Claude Sonnet 5.5). Several independent Claude
> reviewers have checked the method, the evidence, and the prose adversarially.

## Key findings

- **Five of the eight day-ahead temperature forecasts we examined were unusually warm at midday on
  Monday.** At the weather stations, read one day ahead, five forecasts had a larger warm error than
  on any of the 15 reference weekdays of Table 2: GFS, HARMONIE-AROME (the high-resolution weather
  model of the Royal Netherlands Meteorological Institute), AROME (Météo-France's high-resolution
  weather model for France), ARPEGE, and IFS (the Integrated Forecasting System of the European
  Centre for Medium-Range Weather Forecasts, ECMWF). Against about 145 normal winter weekdays, the
  one-day-ahead midday temperature anomaly was the largest of those days for ARPEGE (2.43 °C), AROME
  (2.56 °C), and GFS (4.37 °C), and at the 97th percentile for IFS (1.45 °C). Read two days ahead,
  ARPEGE's anomaly was 2.60 °C and GFS's 4.81 °C, again the largest of the normal days. See [the
  temperature
  forecasts](#five-of-eight-day-ahead-temperature-forecasts-were-unusually-warm-on-monday).
- **The extra demand lasted after dark, which rooftop solar output cannot explain.** Monday's demand
  ran above RTE's day-ahead forecast by 6.9 to 7.7 GW more than on a normal winter weekday from
  12:00 to 15:00 UTC, and still by 3.1 to 5.2 GW more from 17:00 to 22:00 UTC. That excess then fell
  to about zero at French midnight, where RTE's day-ahead forecast for Tuesday, issued on Monday,
  takes over. See [the shape of the extra
  demand](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event).
- **Rooftop solar output that households use themselves may account for 0.3 to 0.7 GW of the midday
  miss.** Self-consumed output never passes through the grid's meters. Our reading of the data is
  that ENTSO-E's demand figures leave self-consumed output out. If RTE's demand forecast assumed the
  sunny day that RTE's solar forecast assumed, a shortfall in self-consumed output then shows up as
  extra demand on the grid. ENTSO-E's own rule on gross generation at sites that both generate and
  consume implies that self-consumed output should be included. Our reading therefore rests on the
  data alone. See [self-consumed
  solar](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event).
- **RTE's same-day forecast values for Monday were much closer to measured demand than its
  day-ahead forecast.** The same-day forecast first differs from the day-ahead forecast in the hour
  starting 09:00 UTC. In the hour starting 12:00 UTC the same-day forecast's error was 2.2 GW
  against the day-ahead forecast's 5.6 GW. From 17:00 to 21:00 UTC the same-day forecast's error was
  within about half a gigawatt. The data do not record when each same-day value was issued. See
  [RTE's same-day forecast](#rtes-same-day-forecast-was-much-closer-to-measured-demand).
- **The forecasts' excess sunshine had begun by Sunday 6 December.** Most weather models already
  forecast too much midday sunshine on Sunday, at 2.6 to 3.3 times the usual spread of their error
  for 5 of the 8 weather models. Saturday 5 December was as dull as Monday at Météo-France's
  pyranometers, which measure sunlight at the ground: 130 watts per square metre (W/m²) at midday
  against Monday's 127 W/m². See [Table
  4](#all-eight-weather-models-we-examined-forecast-too-much-sunshine).
- **Whether the red Tempo day played a part is unresolved.** The excess fell sharply at 22:00 French
  time, where the red day's peak-price hours ended, but that fall cannot be separated from the usual
  evening fall in demand or from the forecast-day boundary at French midnight. Nothing changed at
  06:00 French time, where the peak-price hours began. See [the Tempo
  boundaries](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event).
- **Wind output was close to forecast throughout.** RTE's day-ahead wind forecast ran 0.3 GW above
  measured wind output over Monday as a whole, an ordinary day. See
  [Wind](#wind-output-stayed-close-to-forecast).
- **A red Tempo day does not explain Monday's imbalance price on its own.** Two earlier red
  weekdays, 26 and 30 November, had ordinary imbalance prices. See
  [Prices](#the-imbalance-price-rose-to-about-three-times-normal-while-the-day-ahead-price-barely-moved).

## Introduction

**France's demand forecast and solar forecast both missed by unusual amounts on Monday 7 December
2026, a cold weekday under low cloud.** Cold air and low cloud lay over northern and central France
from Sunday 6 to Tuesday 8 December. Monday and Tuesday were red Tempo days. In the same hours,
demand ran above its day-ahead forecast and solar output ran below its own day-ahead forecast. The
two misses therefore added up: in the hour starting 13:00 UTC on Monday the electricity system
needed 9.7 GW more from other sources than the day-ahead forecasts had led system operators to
expect.

**RTE forecasts French demand, solar output, and wind output, and the weather forecasts behind
those forecasts come from Météo-France and other weather centres.** RTE publishes a day-ahead
forecast on the day before, and a same-day forecast during the day. RTE's own
weather inputs and forecasting method are not public. This page does not assume that RTE used any
particular weather model.

**This page asks five questions:** how large the misses were against RTE's normal forecast errors;
how much of the demand miss colder-than-forecast weather can explain; whether a simple demand or
solar forecast built from public data would have missed as badly; why solar output fell so far below
forecast; and what the misses did to electricity prices.

**The page is written for the forecasters at RTE and Météo-France, and where the evidence stops, the
page asks those forecasters a question rather than guessing.** The forecasters at RTE and
Météo-France are colleagues in keeping the electricity system secure and affordable as the
electricity system decarbonises.

**We built two toy models to help answer those questions: a demand model and a solar model.** Both
are XGBoost models, a widely used type of machine-learning model built from many small decision
trees, trained only on public data. The toy models serve as instruments: a toy model given the
measured weather shows how much of the demand miss the weather can explain, and a toy model given
public weather forecasts shows how a simple forecast would have fared on the same day.

## Data and methods

### Data sources

**Every input is public, and Table 1 lists each with its licence.** Times on this page are in UTC
(coordinated universal time) unless a sentence says otherwise; French local time in December is UTC
plus 1 hour. An hour is labelled by its start. "Midday" means the hours starting 10:00 to 14:00 UTC.
"Sunshine" means global horizontal irradiance: the power of sunlight reaching a square metre of flat
ground, in watts per square metre (W/m²).

**Every weather forecast on this page is read through Open-Meteo at one point in each of 12 regions
of mainland France, except in Table 2, which reads the forecasts at Météo-France's weather
stations.** Table 2 uses 20 stations in each of the 12 regions. Open-Meteo takes each weather
model's air temperature 2 m above the ground in the grid cell around a station, and adjusts that
temperature to the station's height at a fixed 6.5 °C per km. Under a winter inversion, when the air
near the ground is colder than the air above, that fixed adjustment can make a forecast read warmer
than it should at a low station. The eight weather models come from six weather centres: the
European Centre for Medium-Range Weather Forecasts (ECMWF), the German weather service (Deutscher
Wetterdienst, DWD), Météo-France, the US National Oceanic and Atmospheric Administration (NOAA), the
Met Office, and the Royal Netherlands Meteorological Institute (KNMI). Open-Meteo serves each
weather model's forecast issued one day ahead, at a lead of about 24 to 29 hours, and two days
ahead, at a lead about 24 hours longer. Open-Meteo's [Previous Runs API (application programming
interface) documentation](https://open-meteo.com/en/docs/previous-runs-api) describes how the
earlier runs are served. We assume that RTE issues its day-ahead forecast by 08:00 UTC on the day
before. No page we read gives RTE's issue time: ENTSO-E's [data
description](https://eepublicdownloads.entsoe.eu/clean-documents/mc-documents/transparency-platform/MOP/DetailedDescriptionDocument.pdf)
requires only that the day-ahead load forecast be published no later than 2 hours before the
day-ahead market's gate closure. The one-day-ahead forecast for the midday hours may come from a
weather run later than 08:00 UTC. Wherever the page discusses what RTE could have known, the page
therefore gives the two-day-ahead figure beside the one-day-ahead figure.

Table 1: data sources.

| Source | Publisher | What this page uses it for | Time step | Licence and credit |
|---|---|---|---|---|
| [éCO2mix](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/information/), national and regional | RTE, through the ODRÉ (Open Data Réseaux Énergies) open-data portal | Demand and solar output from 2024; RTE's same-day demand forecast; regional demand | 15 to 30 minutes | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence). Source: RTE / ODRÉ – éCO2mix, downloaded 10 December 2026 |
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/), day-ahead load forecast and imbalance prices | ENTSO-E (the European Network of Transmission System Operators for Electricity); data owner RTE | RTE's day-ahead demand forecast; the imbalance price | 15 minutes | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), on ENTSO-E's "List of Data Available for Free Re-use" (18 October 2023); downloaded 10 and 11 December 2026 |
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/), measured load, measured wind and solar generation, and wind and solar forecasts | ENTSO-E; data owner RTE | Measured demand (the target of every demand score); measured solar and wind output; RTE's day-ahead and intraday solar and wind forecasts | 15 minutes to 1 hour | ENTSO-E Transparency Platform, data owner RTE; downloaded 10 and 11 December 2026 |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | Open-Meteo, serving runs of 8 weather models from ECMWF, DWD, Météo-France, NOAA, the Met Office, and KNMI | Day-ahead and two-day-ahead forecasts of temperature and sunshine at 12 regional points | 1 hour | [CC BY 4.0](https://open-meteo.com/en/terms), weather data by Open-Meteo.com. ARPEGE and AROME © Météo-France, under Licence Ouverte 2.0; IFS and AIFS © ECMWF, under CC BY 4.0; the other weather centres' terms as Open-Meteo [lists them](https://open-meteo.com/en/licence) |
| [Open-Meteo satellite radiation API](https://open-meteo.com/en/docs/satellite-radiation-api) | Open-Meteo, serving the SARAH-3 retrieval (Surface Solar Radiation Data Set – Heliosat, edition 3), produced by the Satellite Application Facility on Climate Monitoring (CM SAF) of EUMETSAT, the European Organisation for the Exploitation of Meteorological Satellites | Sunshine estimated from satellite images at the 12 regional points | 1 hour | CC BY 4.0, weather data by Open-Meteo.com; Open-Meteo names no separate licence for SARAH-3 |
| [Météo-France hourly station data](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires) | Météo-France | Measured temperature at 20 stations in each of the 12 regions, the stations at or below 800 m that serve the most people, each weighted by the population of the communes nearest to that station; for the cloud checks, visibility, present weather, and global radiation from every station that reports them | 1 hour | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence). Source: Météo-France – Données climatologiques de base horaires, downloaded 10 December 2026 |
| [NASA GIBS](https://nasa-gibs.github.io/gibs-api-docs/) | NASA (the US National Aeronautics and Space Administration) | The satellite photographs in Figure 11 | Daily | No use restrictions; acknowledgement below |
| [Energy-Charts price API](https://api.energy-charts.info/) | Fraunhofer ISE | The day-ahead price | 15 minutes to 1 hour | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Bundesnetzagentur \| SMARD.de |
| [Tempo calendar](https://www.api-couleur-tempo.fr/api) | api-couleur-tempo.fr, republishing the day colours that RTE sets for EDF's Tempo tariff | Which days were red, white, or blue | Daily | No licence found; the API page states none |
| [School-holiday calendar](https://data.education.gouv.fr/explore/dataset/fr-en-calendrier-scolaire/information/) | French education ministry | School holidays, a column of the toy demand model | Daily | Licence Ouverte 2.0 (etalab-2.0) |
| [geo.api.gouv.fr](https://geo.api.gouv.fr/communes) | French government | Population of each region, for the temperature weights | Static | Licence not looked up |
| [Bilan électrique 2025](https://assets.rte-france.com/analyse-et-donnees/2026-03/BE2025%20-%20Rapport%20Complet.pdf) | RTE | Installed capacity of self-consumed solar panels | Annual | RTE |

NASA's requested acknowledgement: "We acknowledge the use of imagery provided by services from
NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information
System (ESDIS)."

**Every demand score on this page is measured against ENTSO-E's actual load for France, and every
solar score against ENTSO-E's measured solar output.** We assume that RTE's day-ahead load forecast
on ENTSO-E is built on the same basis as ENTSO-E's actual load, which would make ENTSO-E's actual
load the fairest of the available measures of RTE's forecast. No document we found confirms the
assumption. éCO2mix's consolidated figures sit on a higher level than ENTSO-E's, for reasons that
[the results section](#mondays-solar-and-wind-shortfall-and-the-two-measures-of-solar-output) on the
two measures of solar output sets out. The éCO2mix consolidated figures are therefore not used as a
target. If RTE's forecast were instead built on éCO2mix's consolidated basis, RTE's usual bias and
every Monday miss measured from it would shift. The shift on Monday cannot be measured until RTE
publishes the consolidated éCO2mix data for December 2026.

### What a normal winter day means here

**A normal winter weekday is a Monday-to-Friday French calendar day in December, January, or
February from 2024 to 2026, with every hour present, before 6 December 2026.** The definition
excludes:

- public holidays;
- bridge days, a weekday between a public holiday and a weekend, which many people take off;
- 24 December to 1 January;
- every day from 6 December 2026 onwards, because 6 to 8 December belong to the low-cloud episode
  and the later days come after it;
- every day on which RTE's day-ahead forecast is missing from ENTSO-E. A code rule drops any day
  whose solar forecast is zero through the daylight hours, or whose load forecast is missing or
  zero, and prints the dates it drops.

The rule leaves 162 normal winter weekdays for demand. Figure 1's shading on Saturday and Sunday
uses normal winter weekend days chosen by the same rules: 63 days for demand, and 15 days for solar
and wind from 9 January 2026.

**The solar scores also keep weekends, and use 55 normal winter days from 9 January to 5 December
2026, which fall in 9 ISO weeks (Monday-to-Sunday weeks as numbered by the ISO 8601 date
standard).** A sensitivity check that adds back the days after the event, with the event days still
left out, uses 57 days.

**A 95% interval on this page comes from resampling whole ISO weeks, and says how far the result
could move if the weather had fallen differently on other weeks.** The resampling, called a
bootstrap, draws the weeks again at random, with repeats, 2,000 times, and the spread of the
recomputed result gives the interval. Neighbouring days share their weather, so the interval
resamples calendar weeks rather than single days. Each toy model is fitted with two random seeds
(two starting points for the random parts of training), and the two fits are averaged before the
bootstrap rather than resampled. The solar intervals rest on only 9 weeks, so they are rough. A
single day, such as Monday, gets a percentile among the normal days instead of an interval.

### The toy demand model

**The toy demand model predicts national demand hour by hour from the weather and the calendar.**
The toy demand model is one XGBoost model for all of mainland France, with these columns:

- the population-weighted temperature, its 24-hour and 72-hour trailing means, and the sunshine at
  ground level;
- the hour of the day, the day of the week, a public-holiday flag, the number of days to the nearest
  public holiday, the share of France on school holiday, days from Christmas, and the height of the
  sun;
- the Tempo colour of the day, in the version given measured weather only.

**Each toy model is fitted with the page's primary hyperparameters, and some results are refitted
with an alternative set as a check.** Hyperparameters are the settings that control how XGBoost
grows its decision trees. The primary set is 300 trees of depth 5 with a learning rate of 0.05. The
alternative set was fixed in this repository's shared study code before any result was computed. The
alternative set is 1,200 trees of depth 4 with a learning rate of 0.03, a larger minimum weight per
leaf, and a stronger penalty on leaf values. A result that holds under both sets belongs to the
inputs rather than to the settings.

**The toy demand model's specification was revised after Monday's numbers had been seen, so this
page shows both versions.** The planned specification (version 3) used a signed count of days to
the nearest holiday and a slowly rising trend column. A review found that both columns lowered the
forecast in early December for reasons unrelated to the weather, and that the trees flattened on
cold days. The revised specification (version 4) makes the holiday count unsigned, drops the trend
column, and adds the straight-line response to cold described next. The reviewer who proposed the
changes had seen Monday's numbers. Every Part A and Part B result on this page (the two set-ups
defined below) is therefore given for both versions, and Monday's measured-weather miss is given as
a range across them, never as one number.

**In the revised specification, a straight-line response to cold sits under the trees.** The toy
demand model first fits demand to the number of degrees by which the temperature, and its 72-hour
mean, fall below 15 °C, then fits the trees to what that straight line leaves. A tree model cannot
extrapolate beyond the coldest days in its training data. The straight line lets the forecast keep
rising on a colder day than the toy demand model has seen.

**The toy demand model is run in two set-ups, which answer two different questions; this page calls
them Part A and Part B.** Part A gives the model the measured weather. Part A is trained on 2024 to
November 2026 by cross-validation: each month is held out in turn, the toy demand model is fitted on
the other months, with 7 days left out on both sides of the held-out month, and the fitted toy
demand model forecasts the held-out month. The size of Part A's Monday error shows how much of the
miss the measured weather cannot explain.

**Part B gives the toy demand model only what a forecaster would have known at 08:00 UTC the day
before, the issue time we assume for RTE's forecast.** Part B's inputs are each weather model's
forecast issued two days ahead (or one day ahead, which may be fresher than RTE could have used),
plus measured demand at 06:00 UTC on the day before, and measured demand at the same hour 2 days and
7 days before. Part B refits every month on everything before it. Part B's main forecast, named in
the plan before any result, uses the mean of the ECMWF IFS, DWD ICON-EU, and Météo-France ARPEGE
forecasts at two days ahead.

**Each test uses a smaller set of the normal days when the test needs an input that starts later.**
Part A needs the sunshine estimated from satellite images, which starts on 25 January 2024, so Part
A uses 145 of the 162 normal winter weekdays. Part B needs weather-forecast columns, which start in
March 2024, and scores a month only with a toy demand model refitted on the months before that
month. Those two conditions leave 103 of the 162 normal winter weekdays at two days ahead, and 101
at one day ahead. One more day drops out of any comparison measured only on days whose measured
demand and RTE forecast both come from ENTSO-E, leaving 144 normal winter weekdays in Part A and 102
in Part B at two days ahead (100 at one day ahead). A test built on one weather model's forecast
keeps only the days on which that forecast exists. So the counts of normal days below differ from
test to test, and each count names its set.

### The toy solar model

**The toy solar model predicts each region's solar output from the forecast sunshine, the
temperature, and the sun's position.** It is one XGBoost model per region, and the 12 regional
forecasts are summed to a national figure. Each regional toy solar model reads four columns: the
weather model's forecast sunshine, the weather model's forecast temperature, the hour of the day,
and the sun's height. The training target is each region's éCO2mix solar output, rescaled hour by
hour to ENTSO-E's national level, so the toy forecast and RTE's forecast are scored on the same
level. One version is trained on each weather model's forecast, and further versions on the mean of
several weather models. The main forecast, named in the plan before any result, uses the mean of the
five weather models available two days ahead: ECMWF's IFS and AIFS (Artificial Intelligence
Forecasting System), DWD's ICON-EU, Météo-France's ARPEGE, and NOAA's GFS (Global Forecast System).

**Solar scores start on 9 January 2026, because ENTSO-E's copy of RTE's solar forecast is stamped
one hour late before then.** [Data problems we found and
corrected](#data-problems-we-found-and-corrected) gives the evidence.

**Each regional toy solar model learns the region's output as a fraction of a stand-in for the
region's installed capacity: the 99.5th percentile of the region's hourly output over 365 days.** A
stand-in taken over the 365 days before each day lags the growth of the solar fleet, which grew
quickly through 2025. Spring 2025 output divided by that trailing stand-in gives fractions that are
too high, and a toy model trained on those fractions forecasts too much winter output. Each training
row is therefore divided by the stand-in taken over the 365 days centred on its own day. A centred
window needs 182 days after the day, and only hours before the training cutoff (the start of the
test month) may be used. A training day within 182 days of the cutoff therefore takes the stand-in
at the cutoff instead. A forecast row uses the trailing stand-in as of the day before, which is all
a forecaster would know.

### Planned and exploratory results

**A planned result is a result whose test was written into the study plan before any result
existed.** An exploratory result is any other number, and can suggest an explanation but cannot test
that explanation. The plan gives each planned comparison a letter, called a contrast, and this page
uses those letters so that a reader can find each comparison in the study's reports. The planned
results are:

- contrast (a): the split of the toy demand model's Monday error into a weather part and a
  remainder;
- contrast (b): France's midday sensitivity of demand to temperature;
- contrast (c): Part A's own Monday error against its normal days;
- contrast (d): the day-ahead temperature forecast error at the weather stations;
- contrasts (e) and (f): Part B's error on normal days and on Monday, against RTE's;
- the toy solar model's error on normal days and on Monday, against RTE's (the plan's Part C, which
  mirrors Part B without letters).

For the toy demand model, only the planned specification's results are planned. Everything in [Why
demand ran so far above
forecast](#why-demand-ran-so-far-above-forecast-exploratory-planned-after-the-event) was designed
after Monday's numbers were seen, and is exploratory.

**A statistically significant result is one whose 95% interval does not cross zero.** The
week-resampled test covers the day-to-day weather; the test does not cover a change of season or a
different episode.

**The 41 exploratory results of the section on why demand ran so far above forecast are not
corrected for multiple comparisons, so some could look real by chance.** The two subsections at the
end of that section, on four changes to the toy demand model's inputs and on regional cloud, add
further exploratory results, which are also uncorrected. The study's code prints those results in
`report_demand_part_a_d6.md` and `report_explain_d7_satellite.md`. The study's code lists the 41
exploratory results, numbered 1 to 41, in the table at the top of the study's
`report_explain_demand.md`. An exploratory result with no real effect behind it still has a 1 in 20
chance of reaching statistical significance at the 5% level. The 41 exploratory results are all
computed on the same weeks, so spurious results would cluster rather than fall independently.

### What RTE's and ENTSO-E's solar and consumption figures include

**RTE documents that éCO2mix solar output includes the output of rooftop panels whose owners use the
power themselves, and that gross consumption, as RTE defines it, includes that self-consumed
output.** RTE's [solar data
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
defines actual load as net generation minus exports plus imports minus the energy absorbed by
storage, and asks for gross generation to be taken at a site where both generation and consumption
exist.** That instruction would put self-consumed output inside ENTSO-E's actual load. RTE's French
submission is not documented in that text.

## Results

### Data problems we found and corrected

**We found 12 problems and two smaller oddities in the published data, and we list them here so that
the publishers can check them and other users can avoid them.** Every result on this page corrects
or avoids each problem. Each problem below gives what we saw, the dates, how we found it, the
evidence, and what we did. After the list come two approximations in our own processing, which
borrow information from 2026.

1. **ENTSO-E's actual load for France is stamped one hour late from 1 February to 31 March 2024,
   and from August to October 2023.** We compared the hour-to-hour changes of ENTSO-E's actual load
   with those of ENTSO-E's own day-ahead load forecast, which needs no other source. Over all hours
   of February 2024 the changes matched with an error of 0.64 GW after moving the actual one hour
   earlier, against 1.35 GW as stamped; March 2024 gave 0.69 against 1.26 GW. éCO2mix's consolidated
   consumption agrees. We moved the 2024 values one hour earlier. The 2023 months fall outside the
   period this page uses.
2. **ENTSO-E's measured solar output for France is stamped one hour late, intermittently from 25
   August 2023 and on almost every day from 15 September 2023 to 1 April 2024.** We found the shift
   by comparing the centre of each day's solar curve with solar noon, a test that needs no other
   data source. The monthly median centre sits 49 to 66 minutes after solar noon from September 2023
   to March 2024. In the months before and after the window the monthly median centre sits within
   about 10 minutes of solar noon, except in some autumn months, when the centre sits 12 to 16
   minutes after. Autumn months centre late in ENTSO-E's series and in éCO2mix's real-time series.
   éCO2mix's consolidated solar output, once item 5's 30-minute shift is corrected, centres within a
   few minutes of solar noon in every month from January 2024 to August 2026. From September 2026
   this page uses éCO2mix's real-time solar output, which centres 15 to 18 minutes after solar noon
   in its monthly medians. ENTSO-E's measured solar output centres 8 to 13 minutes after solar noon
   in the same months, so the real-time series sits about 6 minutes after ENTSO-E's. Tests that use
   hourly values leave out the days that ENTSO-E stamped one hour late, except Figure 2, which moves
   the late hours one hour earlier rather than dropping them. Tests that use the whole daylight
   window (06:00 to 18:00 UTC) keep those days, because in winter a curve one hour late keeps all
   its energy inside that window.
3. **ENTSO-E's measured onshore wind output for France is probably stamped one hour late from
   15 September 2023 to 1 April 2024.** We did not measure this shift: we inferred it by analogy
   with the solar output in item 2, which is late on almost every day of the same window. Figure 2
   moves the onshore wind output in that window one hour earlier.
4. **ENTSO-E's copy of RTE's day-ahead and intraday solar forecasts is stamped about 30 minutes late
   from 2023 to June 2025, and one hour late from 4 July 2025 to 8 January 2026.** The same
   solar-noon test puts the day-ahead forecast's monthly median centre 18 to 41 minutes after the
   measured curve before July 2025. In December 2025 the centre sat 49 minutes after the measured
   curve and 59 minutes after solar noon. Moving the December 2025 forecast one hour earlier cut its
   mean absolute error against éCO2mix, over all hours, from 0.54 to 0.21 GW. We did not edit RTE's
   published forecast in any score: every scored solar day falls on or after 9 January 2026, when
   the forecast is on time. The exploratory hourly tests move the July 2025 to January 2026 window
   one hour earlier, and report a version with those days dropped. RTE's wind forecasts on ENTSO-E
   show a weaker version of the same pattern, and we left the wind forecasts uncorrected.
5. **éCO2mix's consolidated files label the measured consumption, wind, and solar columns 30 minutes
   later than ENTSO-E's start-of-period convention, which fits an end-of-period label.** National
   solar output from the consolidated files correlates with ENTSO-E's at 0.989 as stamped and 0.996
   with the stamps moved 30 minutes earlier (March to August 2026). RTE's own forecast columns in
   the same files are on time: moving the day-ahead forecast column made its mean absolute
   difference from ENTSO-E's day-ahead forecast grow from 0.19 to 0.89 GW. We moved only the
   measured columns. The real-time files need no shift.
6. **RTE's day-ahead solar forecast on ENTSO-E is missing or zero for every hour of 2 January, 1
   February, 1 March, and 25 to 31 March 2026.** On 1 February the measured output peaked at 6.86
   GW, so the zeros mark a gap in publication rather than a forecast. We found the gap because 1
   February first appeared in our scoring as RTE's largest error among the normal days, at 5.87 GW.
   That one day raised RTE's mean absolute midday error on the normal days from 0.58 GW (55 days) to
   0.67 GW (56 days, with 1 February). A rule in the code now drops every day on which RTE's solar
   forecast is zero through the daylight hours, for every forecast compared.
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
10. **Open-Meteo's archive of the satellite radiation retrieval of the Land Surface Analysis
    Satellite Application Facility (LSA SAF) holds no values for 2024.** The study plan named LSA
    SAF's radiation retrieval, read through Open-Meteo, as the measured sunshine. We did not check
    LSA SAF's own archive, so the gap may be only in Open-Meteo's copy. We used the SARAH-3
    retrieval (Surface Solar Radiation Data Set – Heliosat, edition 3) of EUMETSAT's Satellite
    Application Facility on Climate Monitoring (CM SAF) in its place. The measured weather used on
    this page starts on 25 January 2024.
11. **Open-Meteo's one-day-ahead forecasts from the Met Office's global weather model and from
    HARMONIE-AROME, KNMI's high-resolution weather model for Europe, have gaps.** Part B's
    short-history forecasts, trained from June 2025 on the weather models that have data from
    November 2025, keep only the hours on which every one of those weather models has data. At one
    day ahead the gaps therefore leave the short-history forecasts fewer training rows than the same
    forecasts at two days ahead. We report each lead's training rows, and compare the two leads only
    on days both scored.
12. **ODRÉ's consolidated regional éCO2mix files hold no rows for Centre-Val de Loire before 2025.**
    The regional baseline therefore has 103 normal days for that region against 162 for the others.
    The straight-line fits of the regional cut need regional temperatures too, which leaves 103
    normal days in every region.
13. **Two smaller oddities.** ENTSO-E's measured solar output shows about 0.2 to 0.25 GW in winter
    at the hours starting 06:00, 07:00, 17:00, and 18:00 UTC, when the forecast and éCO2mix are both
    near zero. ENTSO-E's onshore wind output for the hour starting 13:00 UTC on 12 February 2026
    reads 8.58 GW between neighbours of 13.27 and 14.36 GW, where éCO2mix shows a shallower storm
    dip to about 13.6 GW. Neither oddity touches a result on this page.

**Two approximations in our own processing borrow information from 2026.** Both approximations are
small:

- The toy solar model's training target scales each consolidated hour that has no ENTSO-E value by
  one constant ratio fitted on March to August 2026, which is later than the January 2026 test
  month.
- Where an ENTSO-E hour is missing, which happens in 30 hours of the demand target, the target uses
  éCO2mix's consolidated consumption corrected to ENTSO-E's level, with a correction fitted on
  January to August 2026.

### Monday's solar and wind shortfall, and the two measures of solar output

**Monday's combined solar and wind shortfall ranked 24th of 274 winter days, and came almost
entirely from solar output.** Figure 2 ranks each winter day since December 2023 by the hour in
which solar and wind output together fell furthest below RTE's day-ahead forecast. Monday ranked
6th of 183 once winter 2023-24 is left out. RTE's onshore wind forecast ran about 1 GW high on
average in winter 2023-24, which lifts that winter's shortfalls. The mis-stamped wind output and
wind forecasts of data problems 3 and 4 may contribute to that 1 GW. The lower panel of Figure 2
draws each source's shortfall hour by hour on Monday, against a line for the median of the other
winter days. Monday's shortfall was solar output, at up to 3.8 GW in the hour starting 12:00 UTC,
while onshore wind ran slightly above its forecast at midday and offshore wind stayed close to its
forecast.

![Figure 2: for each winter day since December 2023, the largest hourly shortfall of solar and wind
output against RTE's day-ahead forecast; Monday 7 December 2026 ranks among the largest, and its
shortfall came almost entirely from solar output.](assets/france-dec-2026/fig-wind-solar-winters.svg)

**éCO2mix and ENTSO-E describe the same solar output and the same demand on two different levels.**
Of the 55 normal winter days used for the solar scores, 50 fall in January and February
2026. On those 50 days, éCO2mix's consolidated national solar output sat 0.70 GW above ENTSO-E's at
      midday in January and 1.23 GW above in February. The other 5 normal days fall in December
      2026, for which no consolidated data exist yet. Part of that gap appears on every sunny hour,
      which fits the self-consumed output described in [What RTE's and ENTSO-E's solar and
      consumption figures include](#what-rtes-and-entso-es-solar-and-consumption-figures-include).
      In 6 of the 7 months from February to August 2026, the ratio of éCO2mix's to ENTSO-E's midday
      solar output is higher on hours with a day-ahead price at or below zero than on other hours,
      by 0.013 to 0.077. In April the ratio is lower on those hours, by 0.035. This comparison
      cannot separate curtailment (solar output switched off when prices fall to zero or below,
      which one series may count and the other may not) from other differences between those hours.
      éCO2mix's consolidated consumption, published to 31 August 2026, sits about 0.8 to 1.7 GW
      above ENTSO-E's load in a monthly average over all hours from January to August 2026, and
      about 1.5 to 3.1 GW above at midday.

**Our inference, from the data rather than from any document, is that ENTSO-E's French load and
solar figures leave out much of the self-consumed rooftop output that éCO2mix's consolidated figures
include.** Two measurements support that inference. éCO2mix's consolidated consumption sits above
ENTSO-E's load at 94.8 to 100% of midday hours, month by month from January to August 2026, and the
gap grows with solar output. éCO2mix's consolidated solar output sits about 8 to 19% above ENTSO-E's
at midday, month by month from January to August 2026. ENTSO-E's own rule on gross generation at
sites that both generate and consume implies that self-consumed output should be included, so the
inference could be wrong. RTE estimates that 5.4 GW of France's 30.4 GW of solar capacity was in
self-consumption at the end of 2025, and that about 2.9 TWh was self-consumed in 2025. On normal
winter weekdays RTE's forecast sits on average 0.95 GW above ENTSO-E's actual load at midday. Part
of that 0.95 GW gap may be a difference of basis rather than a forecast error. Whether RTE's
day-ahead demand forecast models self-consumed output, and on which basis, is the second question
for RTE's forecasters below.

**éCO2mix's real-time series, used from September 2026 onwards, sits on ENTSO-E's basis, so its
agreement with ENTSO-E is not independent evidence about self-consumption.** The sum of éCO2mix's
regional consumption is 0.994 to 0.997 times ENTSO-E's load from September to December 2026, in the
real-time series, against 1.014 to 1.039 times from January to August 2026, in the consolidated
series.

### Demand

#### The toy demand model is less accurate than RTE's forecast on ordinary days

![Figure 3: the toy demand model, given measured weather, in both specifications, against measured
demand and RTE's day-ahead forecast hour by hour on Monday 7 and Tuesday 8 December, with each
specification's mean absolute midday error on 144 normal winter weekdays compared with
RTE's.](assets/france-dec-2026/fig-demand-part-a.svg)

**Given the measured weather, the revised toy demand model's mean absolute midday error on normal
winter weekdays is 1.28 times RTE's, and the planned specification's is 1.54 times.** On the 144
normal winter weekdays whose measured demand and RTE forecast both come from ENTSO-E (Part A's 145
days less one on which they do not), the revised toy model's mean absolute midday error is 1.77 GW,
the planned specification's is 2.13 GW, and RTE's is 1.39 GW. The lower panel of Figure 3 draws each
specification's mean absolute midday error minus RTE's, with its 95% interval. A value below zero
would mean closer to measured demand than RTE's forecast, and both intervals lie wholly above zero.

**The split of Monday's miss into a weather part and a remainder (contrast a) swaps the measured
weather for each weather model's day-ahead forecast and measures how much Monday's toy forecast
changes.** The change is measured against the change on a normal winter weekday. In the revised
specification, at one day ahead, the weather part (temperature and sunshine together) is 1.88 GW
for IFS, 0.95 GW for ICON-EU, and 2.74 GW for ARPEGE. The planned specification's temperature part
is given in a later section.

**Both specifications fail the accuracy gate that the plan set, on every year and on 2026 alone, so
the split is indicative only.** The plan counts the split as a planned result only if the toy demand
model's error is at most 1.25 times RTE's on the normal days of every year, and labels the split
"indicative" if the 2026 days alone disagree. The plan's first version set the gate on the 2026 days
alone. We then ran a quick trial and saw its results, and after that the plan moved the gate to
every year. The plan also holds a looser gate, of at most twice RTE's error, which both
specifications pass. The plan's history does not record which of the two gates was written first.
Both specifications fail the 1.25 gate whichever set of days is used: the revised toy model's error
is 1.28 times RTE's on every year and 1.79 times on 2026 alone, and the planned specification's is
1.54 and 1.56 times. The plan drops contrast (a) when the gate fails, so this page shows the split
as a disclosed departure from the plan.

#### Given the measured weather, the toy demand model still missed Monday by 5.1 to 8.2 GW

**Given the measured weather, the toy demand model still missed Monday's midday demand by 5.1 to 8.2
GW, so temperature and sunshine, as the toy demand model uses them, leave a large part of the miss
unexplained.** The range spans the two specifications under the page's primary hyperparameters. The
planned specification sits at the upper end, at 8.2 GW (contrast c, planned). The alternative
hyperparameters described below give the revised specification 3.59 GW. The upper panels of Figure 3
show both specifications below measured demand in every hour of Monday. The revised toy model missed
Monday by 5.09 GW, or 4.34 GW measured from its usual midday error on 145 normal winter weekdays, at
the 98.6th percentile of those days. RTE's day-ahead forecast missed by 5.39 GW, or 6.33 GW measured
from its own usual midday error, at the 100th percentile. The revised model's figures are a revision
made after the event, not a planned result.

**Part of the miss the measured weather leaves unexplained is the toy model's own under-forecast in
2026.** On the 44 normal winter weekdays of 2026, the revised toy model ran on average 2.02 GW below
measured demand at midday. Its 2026 gate ratio of 1.79 already signals that weakness. Measured from
that 2026 bias, the revised toy model missed Monday by 3.07 GW, at the 97.7th percentile of those
days, while RTE's forecast missed by 6.20 GW, at the 100th.

**The revised toy model's Monday result depends on its hyperparameters.** With the alternative
hyperparameters described in [The toy demand model](#the-toy-demand-model), the revised model missed
Monday by 3.59 GW, against 5.09 GW with the primary hyperparameters. Measured from the revised
model's usual midday error, Monday's miss is 2.93 GW, at the 93.8th percentile of the 145 normal
winter weekdays, and 1.65 GW, at the 84.1st percentile of the 44 normal winter weekdays of 2026.
Under the alternative settings, Monday's miss is large for the toy model but not extreme.

**With the alternative hyperparameters the toy model passes the plan's 1.25 accuracy gate on the 144
normal days but not on the 44 days of 2026, so the split of Monday's miss stays indicative.** With
the alternative settings the toy model's mean absolute midday error on the 144 normal days with
ENTSO-E data is 1.705 GW, against 1.775 GW with the primary settings. No interval was computed for
the difference between those two errors. With the alternative settings, the toy model's error is
1.23 times RTE's on the 144 normal days, inside the plan's 1.25 gate, and 1.69 times RTE's on the 44
days of 2026, outside the gate. The split of Monday's miss into a weather part and a remainder
therefore stays indicative under either setting.

#### Five of eight day-ahead temperature forecasts were unusually warm on Monday

**At midday on Monday, five of the eight day-ahead temperature forecasts we examined were warmer
than on any of 15 reference weekdays, and three of the four we also tested against about 145 normal
winter weekdays were the warmest of those days.** Table 2 sets the first count. Against their usual
error on normal winter weekdays, read one day ahead, the forecasts were warmer by 2.43 °C for ARPEGE
(100th percentile of 145 days), 2.56 °C for AROME, Météo-France's high-resolution weather model for
France (100th of 148), 4.37 °C for NOAA's GFS (100th of 148), 1.45 °C for IFS (97th of 138), and
0.57 °C for ICON-EU (86th of 145). Read two days ahead, which RTE could have used, ARPEGE was 2.60
°C warmer (100th of 148), GFS 4.81 °C (100th of 148), IFS 1.86 °C (97th of 138), and ICON-EU 1.54 °C
(99th of 148). Open-Meteo's archive holds no two-day-ahead values for AROME or HARMONIE-AROME.

**Table 2 splits each forecast's error at the stations into two parts: each forecast's departure
from IFS's short-range forecast, and a 0.53 °C gap between IFS's short-range forecast and the
stations.** IFS's short-range forecast, on this page, is the freshest run of ECMWF's IFS as
Open-Meteo's historical-forecast archive serves it. Table 2 uses IFS's short-range forecast as a
common reference for every weather model (contrast d, planned). The first part, forecast minus IFS's
short-range forecast, shows how far each forecast departed from that reference. The second part,
IFS's short-range forecast minus the stations, is the same for every weather model: on Monday IFS's
short-range forecast was 0.53 °C warmer than the stations, relative to its usual difference. A gap
of 0.53 °C is consistent with low cloud and still air near the ground keeping the stations colder
than the grid around them. Open-Meteo's fixed height correction of 6.5 °C per km, which goes wrong
under a winter inversion, could account for part of the 0.53 °C. IFS's short-range forecast could
itself have thinned the low cloud too early. The first part is therefore not a measure of each
weather model's whole error.

**Table 2 measures the usual error over a shorter reference period, the 15 weekdays from
16 November to 5 December 2026, so its totals differ from the anomalies above.** ARPEGE's total is
1.74 °C rather than 2.43 °C. Being warmer than on any of 15 days puts a forecast above about the
94th percentile of that short period. Five weather models (GFS, HARMONIE-AROME, AROME, ARPEGE, and
IFS) were warmer on Monday than on any of the 15 reference days, while ICON-EU (+0.22 °C), the Met
Office's global weather model (+0.05 °C), and ECMWF's machine-learned AIFS (−0.38 °C) were not
unusually warm.

Table 2: Monday's midday temperature forecast error at the weather stations, one day ahead, against
its mean over the 15 weekdays from 16 November to 5 December 2026, split into two parts, °C.

| Weather model | Forecast minus IFS's short-range forecast | IFS's short-range forecast minus stations | Total, against the usual error |
|---|---|---|---|
| GFS (NOAA) | 3.47 | 0.53 | 4.00 |
| HARMONIE-AROME (KNMI) | 1.93 | 0.53 | 2.46 |
| AROME (Météo-France) | 1.54 | 0.53 | 2.08 |
| ARPEGE (Météo-France) | 1.21 | 0.53 | 1.74 |
| IFS (ECMWF) | 0.94 | 0.53 | 1.47 |
| ICON-EU (DWD) | −0.31 | 0.53 | 0.22 |
| Global deterministic (Met Office) | −0.48 | 0.53 | 0.05 |
| AIFS (ECMWF, machine-learned) | −0.92 | 0.53 | −0.38 |

**Monday is one weather episode, not a ranking of weather models.** One day of low cloud says little
about which weather model is closest on most days. The regional points also sample patchy low cloud
and fog at only one place per region.

#### How much of the demand miss the temperature forecasts explain depends on the forecast

**France's midday demand rises by between about 1.7 and 2.1 GW for each degree Celsius colder,
depending on the method, when the cold lasts 3 days** (contrast b). The planned specification gives
1.80 GW per °C for a 1 °C drop and 1.74 GW per °C for a 2 °C drop on normal winter weekdays
(planned). The revised specification, a revision made after the event, gives 2.14 and 2.08 GW per
°C. A straight-line fit of measured midday demand on temperature gives 1.79 GW per °C, and the same
fit on RTE's own forecast gives 1.69 GW per °C.

**Passed through the revised toy demand model, the temperature forecasts' errors account for −1.5 to
+3.1 GW of Monday's midday miss of 6.3 GW, measured from RTE's usual bias, at one day ahead, and
−1.3 to +3.9 GW at two days ahead.** Each figure swaps the measured temperature for one weather
model's forecast, keeps the measured sunshine, and measures the change in Monday's toy forecast
against the change on that weather model's own normal days. At one day ahead the low end is ECMWF's
AIFS, which forecast colder than its usual error (69 normal days), and the high end is GFS (138
normal days). At two days ahead AIFS and GFS again set the two ends (68 and 138 normal days). AIFS's
midday temperature anomaly was negative on every day from Saturday 5 to Tuesday 8 December. AIFS's
usual error rests on a short baseline of about 69 days. The low end therefore may reflect a shift in
AIFS's usual error since that baseline, or an error across the whole episode, more than a cold
forecast for Monday alone. Against Table 2's 15 reference weekdays, AIFS's Monday error at the
stations is −0.38 °C. Open-Meteo also interpolates AIFS's 6-hourly output to hours, which can
flatten the midday peak of a forecast. Between the AIFS and GFS ends, at one day ahead, the
temperature part is 0.83 GW for ICON-EU, 1.16 GW for IFS, and 2.19 GW for ARPEGE. The revised
specification's figures are revisions made after the event. The planned specification gives 0.15 GW
for ICON-EU, 0.6 GW for IFS, and 1.2 GW for ARPEGE at one day ahead (the temperature part of
contrast a, indicative only), which is consistent with that specification taking most of its
response to temperature from the 72-hour mean, which the forecasts changed much less than the hourly
temperature.

**The toy model's figures assume demand reacts to temperature slowly; if demand reacts at once, the
same errors imply more.** Applying the revised specification's sensitivity in full to ARPEGE's
temperature anomaly gives 4.4 to 5.2 GW at one day ahead. That sensitivity, 1.81 to 2.14 GW per °C,
spans the revised specification's mean slope over three groups of days (all normal winter weekdays,
the coldest third of them, and Monday itself) and both temperature drops. The low end of that range
therefore sits below the 2.08 GW per °C above, which covers normal days alone. The top of that
range, 2.14 GW per °C, gives 5.6 GW at two days ahead. The planned specification's range, built the
same way, is 1.40 to 1.80 GW per °C, and gives 3.4 to 4.4 GW at one day ahead. Applied to GFS's much
larger error at two days ahead, the same construction gives 10.3 GW, more than the whole miss, so
this way of reading the errors overstates them for at least one weather model. ARPEGE serves here as
one of the forecasts that were unusually warm, not as RTE's input. ARPEGE was chosen for this test
and for the hour-by-hour tests below after Monday's numbers were seen. The choice rested on ARPEGE
having the largest Monday anomaly of the three weather models (ARPEGE, IFS, and ICON-EU) whose 2024
forecasts had been downloaded when the tests were planned. Which response speed is right, and which
forecast RTE used, these data cannot settle.

#### A simple demand forecast from public data missed Monday by about as much as RTE's

![Figure 4: the toy demand model given public weather forecasts and recent demand, against measured
demand and RTE's day-ahead forecast hour by hour on Monday 7 and Tuesday 8 December, with the toy
forecast's 90% band, and the mean absolute midday error of each weather input on 102 normal winter
weekdays compared with RTE's.](assets/france-dec-2026/fig-demand-part-b.svg)

**A simple day-ahead demand forecast built from public data missed Monday's midday demand by
5.8 GW, against 5.4 GW for RTE's forecast.** The toy forecast reads weather forecasts issued two
days ahead. Each forecast also has a usual bias on normal days, and measured from that bias the
comparison depends on which normal days set it:

- on the 101 normal winter weekdays up to 4 December 2026 that the toy forecast scored at both leads
  (one of them, 10 December 2025, has a target from éCO2mix rather than ENTSO-E), the toy forecast's
  usual midday error is +1.56 GW (the toy forecast runs below measured demand) and RTE's −1.01 GW
  (RTE's forecast runs above), an alternative to the Summary's 0.95 GW. Measured from each bias,
  Monday's miss is 4.2 GW for the toy forecast and 6.4 GW for RTE's;
- on the 44 normal winter weekdays of 2026, the biases are +1.29 and −0.82 GW, and the misses 4.5
  and 6.2 GW;
- on the 4 normal weekdays of December 2026, the biases are −0.51 and −0.73 GW, and the misses 6.3
  and 6.1 GW.

**The toy forecast looks better than RTE's only when its bias is taken from earlier winters, and
the December set is only 4 days.** The toy forecast's usual under-forecast had gone by early
December 2026, so subtracting that earlier under-forecast flatters Monday's toy miss. Monday's raw
toy miss was larger than on 97% of the 101 normal days, and RTE's larger than on all of them.

**On normal winter weekdays the toy demand forecast is less accurate than RTE's, by 0.66 GW of mean
absolute midday error.** On 102 normal winter weekdays the toy forecast's mean absolute midday error
is 2.14 GW against RTE's 1.48 GW, 1.45 times as large, a difference of 0.66 GW (95% interval 0.15 to
1.18). Those figures come from the revised specification, which was revised after the event. The
planned specification missed Monday by 6.4 GW, and its mean absolute midday error on normal days is
1.64 times RTE's, a difference of 0.95 GW (95% interval 0.48 to 1.44; planned). The lower panel of
Figure 4 shows that on normal days none of the five weather inputs (IFS, ICON-EU, and ARPEGE alone,
the mean of IFS and ICON-EU, and the mean of all three) brought the toy forecast as close to
measured demand as RTE's forecast.

**No weather input stood out on Monday.** Toy forecasts built on IFS, ICON-EU, and ARPEGE alone
missed by 5.4, 5.8, and 6.6 GW. The study does not rank weather inputs on one day.

**The toy forecast's own uncertainty band missed Monday's demand in the early afternoon.** The
planned uncertainty forecast, an XGBoost model trained to predict the band's edges directly, held
the measured value inside its 90% band in only 82.5% of ordinary midday hours, so the band drawn in
Figure 4 was built after review instead. The shaded band in Figure 4 (purple, labelled "Our toy
forecast's 5th-to-95th-percentile band") adds the 5th and 95th percentiles of the toy forecast's own
earlier errors to the forecast. The band is exploratory. The band held the measured value in 93% of
405 midday hours of normal winter weekdays, against a nominal 90%. Monday's demand lay above the
band's 95% edge at 2 of the 5 midday hours, the hours starting 13:00 and 14:00 UTC.

**These data do not show that a longer training history helps the toy demand forecast.** On the 44
normal winter weekdays of 2026, a version trained only on data from June 2025 onwards had a mean
absolute midday error 1.35 times RTE's, against 1.41 times for the version trained on data from
March 2024 onwards.

#### RTE's same-day forecast was much closer to measured demand

**RTE's same-day forecast first differs from the day-ahead forecast in the hour starting 09:00 UTC
on Monday, and its values for the rest of the day were much closer to measured demand.** Table 3
compares the two forecasts' errors against éCO2mix's real-time demand, the series that carries the
same-day forecast. That series sits on ENTSO-E's basis (the sum of its regions is 0.994 to 0.997
times ENTSO-E's load from September to December 2026), so the day-ahead row is close to the ENTSO-E
figures elsewhere on this page. éCO2mix does not record when each same-day value was issued, so an
evening value may have been issued after the demand of the same morning was measured. The table
therefore shows where the same-day forecast still missed, not when RTE updated it. The comparison is
exploratory.

Table 3: measured demand minus forecast on Monday 7 December, GW, by hour starting (UTC).

| Hour starting | 07:00 | 09:00 | 12:00 | 15:00 | 17:00 | 20:00 | 22:00 |
|---|---|---|---|---|---|---|---|
| Day-ahead forecast | +0.8 | +2.3 | +5.6 | +7.0 | +4.7 | +3.6 | +1.8 |
| Same-day forecast | +0.8 | +1.3 | +2.2 | +1.2 | +0.4 | about 0 | −1.2 |

**From 17:00 to 21:00 UTC, the same-day forecast was within about half a gigawatt of measured
demand.** Which information drove the update — measured temperatures, fresh weather forecasts, or
the day's measured demand itself — and when each value was issued are questions for RTE's
forecasters below.

#### Why demand ran so far above forecast (exploratory, planned after the event)

**Everything in this section was planned after Monday's numbers were seen, and is exploratory.**
The section tests four explanations against Monday's hour-by-hour shape: a too-warm temperature
forecast, self-consumed solar output that did not arrive, a response to the red Tempo tariff that
did not happen, and an unusual day of a kind seen before. The section may say that an explanation
is consistent with the data, never that it caused the miss. Every temperature forecast in this
section is read one day ahead.

![Figure 5: demand minus RTE's day-ahead forecast, hour by hour from Saturday 5 to Tuesday
8 December, as a difference from its usual value on normal winter weekdays, with the same-day
forecast's error and, below, solar output minus RTE's solar forecast; Monday's excess built through
the day, peaked in the afternoon, and lasted after dark.](assets/france-dec-2026/fig-explain-hourly-excess.svg)

**Monday's extra demand built through the morning, peaked at 6.9 to 7.7 GW above its normal size
from 12:00 to 15:00 UTC, and was still 3.1 to 5.2 GW above normal from 17:00 to 22:00 UTC.** The top
panel of Figure 5 draws demand minus RTE's day-ahead forecast as a difference from its normal mean
at the same hour, with the same-day forecast's error dashed. The grey shading spans the middle 80%
of the 162 normal weekdays, a narrower band than Figure 1's 5th to 95th percentile. The excess fell
to about zero at 23:00 UTC, French midnight, where RTE's day-ahead forecast for Tuesday, issued on
Monday, takes over. The lower panel draws solar output minus RTE's solar forecast, which fell
furthest short at midday on Monday and was zero after dark.

**Monday's midday excess is 6.3 GW measured from RTE's usual bias on all normal winter weekdays,
and about 5.4 GW measured from RTE's usual bias on cold days.** RTE's midday error (measured demand
minus RTE's forecast) depends on temperature. On 158 normal winter weekdays with a measured midday
temperature, the error rises by 0.098 GW for each degree Celsius colder (95% interval 0.023 to
0.172 GW per °C). The error averages −0.94 GW over all 158 days, but 0.03 GW, about zero, over the
coldest tenth of those 158 days: the 16 days with a midday temperature at or below 4.75 °C. Measured
from that cold-day bias, Monday's midday miss was 5.35 GW rather than 6.32 GW. The cold-day figure
may remove part of the effect being measured: if temperature forecasts usually run warm on cold
days, that warm error may be why RTE's forecast sits lower on cold days. The rest of this section
measures from the all-day bias, and gives the cold-day result for the size test below.

**The excess may have begun at the weekend, and most of it did not follow sunshine.** Saturday and
Sunday ran 1.4 and 1.8 GW above their usual weekend error at midday, at the 81st and 84th
percentiles of normal winter weekends, so the evidence for a weekend start is weak. A cause tied to
sunshine predicts no excess after dark, so most of the evening excess needs another explanation.

![Figure 6: the extra demand on Monday hour by hour, beside the extra demand implied by the
day-ahead temperature forecasts' errors against their usual bias, with ARPEGE's and IFS's
temperature anomalies below.](assets/france-dec-2026/fig-explain-temperature-anomaly.svg)

**Several day-ahead temperature forecasts, ARPEGE's among them, had a positive temperature anomaly
on Monday afternoon, in a daytime shape like the extra demand, but the demand they imply is smaller
than the excess.** The lower panel of Figure 6 draws the anomaly: ARPEGE's rose from 0.1 to 0.3 °C
overnight to 2.6 to 2.9 °C from 12:00 to 14:00 UTC, and had faded to about zero by 20:00 UTC. The
upper panel converts each anomaly to demand in two ways. The first conversion fits, across normal
days, how RTE's error moves with ARPEGE's temperature error. At midday, ARPEGE's anomaly then
implies 1.7 GW (95% interval 0.9 to 2.7). Monday's midday anomaly sat at the 100th percentile of the
145 normal winter weekdays with an ARPEGE forecast, the days behind the slope. Applying the slope to
Monday therefore extrapolates beyond the fitted range. That 1.7 GW is biased low if RTE's forecast
did not use ARPEGE: ARPEGE is then only a stand-in for whichever forecast RTE used. The scatter
between ARPEGE and RTE's real input weakens the fitted link and makes the slope too shallow. The
second conversion applies the revised toy demand model's sensitivity of 1.81 to 2.14 GW per °C, the
range built from three groups of days in [How much of the demand miss the temperature forecasts
explain](#how-much-of-the-demand-miss-the-temperature-forecasts-explain-depends-on-the-forecast),
which gives 4.4 to 5.2 GW, against an excess of 6.3 GW. Figure 6 draws that second conversion as an
orange band.

**The warm temperature error and the excess sunshine of the same forecasts may share one cause.** A
forecast that thins the low cloud by day lets the afternoon warm. The data are consistent with that
link, but this page does not test the link.

**By a rule fixed before this test was run, the temperature error matches the shape of the excess
but not its size.** The rule asked whether the excess lies between the two implied curves (the
fitted-slope curve and the top of Figure 6's orange band) in at least 7 of the 11 hours from 08:00
to 18:00 UTC, and whether the shapes correlate at 0.8 or more. The shapes correlate at 0.91, but the
excess lies above the top of the orange band in all 11 hours. The excess still lies above the band
in 11 of 11 hours when both RTE's usual load error and ARPEGE's usual temperature error are taken
from the coldest tenth of normal winter weekdays. When only the load bias comes from the coldest
tenth, and ARPEGE's temperature baseline still comes from all days, the excess lies above the band
in 8 of the 11 hours and inside the band in the other 3.

**Letting demand follow temperature slowly carries only 1.1 GW of the temperature error into the
evening, against an evening excess of 4.4 GW.** That figure smooths ARPEGE's anomaly over about
6 hours, a stand-in for buildings cooling slowly.

![Figure 7: on normal winter weekdays, the day's demand miss against the day's solar miss, 06:00
to 18:00 UTC means, with Monday and Tuesday marked.](assets/france-dec-2026/fig-explain-solar-scatter.svg)

**On winter weekdays when solar output fell short of its forecast, demand tended to run above RTE's
forecast, and Monday had both the largest solar shortfall and the largest demand excess of the days
drawn.** Figure 7 plots one dot per normal winter weekday (161 days). Across those days, in a fit
with year and weekday effects, each gigawatt of missing solar output goes with 0.43 GW (95% interval
0.00 to 0.92, from 35 weeks) of extra demand, and with 0.15 GW per GW (−0.29 to 0.59) once ARPEGE's
temperature error is allowed for. Figure 7 draws the 0.43 slope through the normal weekdays' mean.
The rest of the slope may be lighting or other causes that this chart cannot separate.

**Self-consumed rooftop solar output may account for 0.3 to 0.7 GW of Monday's 6.3 GW midday excess,
and only if RTE's demand forecast assumed the sunny day that RTE's solar forecast assumed.** Our
inference from the data, not a published fact, is that ENTSO-E's solar and load figures leave out
self-consumed rooftop output. If ENTSO-E's figures do leave that output out, a shortfall in
self-consumed output shows up as extra demand. ENTSO-E's own rule on gross generation at sites that
both generate and consume implies that self-consumed output should be included. The inference
therefore rests on the data alone. RTE's capacity figures put the effect at about 0.7 GW of Monday's
midday miss, at the self-consumed solar capacity of the end of 2025. The ratio of ENTSO-E's to
éCO2mix's solar output puts it at 0.4 GW, and the gap between éCO2mix's and ENTSO-E's consumption at
0.3 GW.

![Figure 8: RTE's midday demand miss on the 10 normal winter weekdays most similar to Monday, and
to Tuesday, in temperature, sunshine, and temperature-forecast error.](assets/france-dec-2026/fig-explain-analogues.svg)

**Among its 10 most similar normal winter weekdays, Monday had the largest midday demand miss, and
Tuesday the second largest among its own.** Similar means close on midday temperature, the day's
temperature range, midday sunshine, the 72-hour mean temperature, and ARPEGE's temperature anomaly.
Figure 8 has one panel for Monday and one for Tuesday, and draws each day's midday excess over RTE's
forecast as one dot per day. Monday lies outside the pool of normal days on ARPEGE's anomaly: its
2.43 °C was larger than on any normal winter weekday, against 0.39 to 1.66 °C for its 10 nearest
neighbours. Monday's midday temperature of 2.8 °C was also colder than every one of those neighbours
(3.4 to 8.7 °C), although the pool holds colder days. One of those colder days, 5 January 2026, was
dull, at 0.2 °C, and had a midday excess of 4.47 GW. The same day is among Tuesday's nearest
neighbours. Monday's 10 nearest neighbours are therefore the closest normal days, not days like
Monday. Monday's midday excess was 6.3 GW, against a mean of 0.9 GW for those neighbours. The
closest normal days were therefore not unusually hard for RTE's forecast.

**The Tempo evidence is weak: the excess fell sharply where the red day's peak-price hours ended,
but that fall coincides with the evening fall in demand, and nothing changed where the hours
began.** The red day's peak-price hours run from 06:00 to 22:00 French time (05:00 to 21:00 UTC). A
red-day response that did not happen would show as a step in the excess at 06:00 and 22:00 French
time. At 06:00 French time the excess showed no distinct step: it fell by 0.2 GW more than the
average step on the 62 past red weekdays, at the 26th percentile of those days. At 22:00 French time
the excess fell by 1.0 GW more than on past red weekdays, a larger fall than on any of them, then
rose again slightly in the next hour. The largest fall came at French midnight, where the forecast
day ends: the excess fell by 3.0 GW more than on past red weekdays. The fall at 22:00 French time
cannot be separated from the usual evening fall in demand or from that forecast-day boundary an hour
later. A missed red-day response is one possible reading of the fall at 22:00 French time, not the
only one.

**RTE's forecast shows no detectable difference between red and white days in general, but that
test cannot rule out a gap of up to about 1 GW either way and says nothing about Monday itself.** On
days with a midday temperature of 4 to 8 °C, RTE's midday miss on 18 red days and 14 white days
differed by −0.12 GW (95% interval −1.11 to 0.79). Red days are also the colder days, so the
difference is not a Tempo effect on its own.

**One open question is whether the red-day signal reached every Tempo customer, and in time.** We
found no sign that the red-day signal failed, but the search was small. The colour was public early:
on Saturday 5 December
[JeChange](https://www.jechange.fr/energie/electricite/news/jour-rouge-tempo-lundi-7-decembre-3e-hiver-aucun-an-dernier)
reported that RTE had classed Monday as a peak day two days ahead, and on Monday [Hello
Watt](https://www.hellowatt.fr/blog/tempo-rouge-2026-12-07-08/) reported Monday and Tuesday as red
days. A handful of searches of French websites for reports of failed EDF notifications or failed
signals to Linky smart meters found none; those searches were not exhaustive. The usual red-day
response is also far smaller than Monday's excess.
[EDF](https://particulier.edf.fr/fr/accueil/gestion-contrat/options/tempo/details.html) reports that
its Tempo customers cut their consumption by 23% on average on red days, which EDF puts at 51 GWh a
year. EDF's page also gives 22 red days a year and peak-price hours from 06:00 to 22:00, 16 hours a
day. Spread evenly over those 352 peak-price hours (22 × 16), 51 GWh is about 0.14 GW (51 GWh
divided by 352 hours), against Monday's midday excess of 6.3 GW. On those figures, a signal that
failed would explain only a small part of the excess. The question is listed for RTE's forecasters
below.

**A regional cut does not separate the explanations.** For each of the 12 regions, a straight line
fitted across the 103 normal winter weekdays with regional temperature data predicts midday
consumption from the midday temperature, the 72-hour mean temperature, and the day of the week.
Monday's consumption minus that prediction, per head of population, is the region's unexplained
demand. Across the 12 regions, the unexplained demand has a rank correlation with ARPEGE's regional
temperature anomaly of 0.76 when the line is fed ARPEGE's forecast temperature, and of 0.68 when it
is fed measured temperature. The 0.76 is partly built in: a region whose forecast was too warm gets
a lower predicted consumption, and so a larger unexplained demand. Neither correlation is given an
interval here.

#### Changing how the toy demand model reads temperature or sunshine did not close Monday's miss (exploratory, planned after the event)

**None of four single changes to the toy demand model's weather inputs closed or narrowed Monday's
midday miss, by rules fixed before the changes were fitted.** Each change swaps one input of the
revised toy demand model, given measured weather, and refits the model on the same days, folds,
and two seeds:

- **fitted region weights:** the national mean temperature gives each region a weight set by how
  strongly the region's consumption rises in the cold, instead of a weight set by population. The
  weights are fitted on the normal winter weekdays from January 2025 within each fold's training
  days, because the regional consumption records for all 12 regions start on 31 December 2024;
- **daily maximum:** the highest temperature of the whole French day, including hours after the
  hour being forecast, replaces the 24-hour mean temperature. Part A is given the whole day's
  measured weather, so a later hour is allowed;
- **12-hour mean:** the mean temperature over the previous 12 hours replaces the 24-hour mean;
- **clearness:** satellite-estimated sunlight divided by the sunlight a cloudless sky would give
  replaces satellite-estimated sunlight.

Every change uses the primary hyperparameters. A change closes the miss if Monday's miss, measured
from the changed model's usual midday error, falls below the 95th percentile of the changed model's
misses on normal winter weekdays. The unchanged model sits at the 98.6th. A change narrows the miss
if the miss falls by 1 GW or more from the unchanged model's 4.34 GW. Neither rule is a significance
test.

![Figure 9: for the unchanged toy demand model and four one-input changes, Monday's and Tuesday's
midday miss measured from each model's usual error, against each model's 95th percentile of normal
winter weekdays; beside it, each change's mean absolute midday error on normal days minus the
unchanged model's, with a 95% interval.](assets/france-dec-2026/fig-demand-a-d6.svg)

**Monday's miss stayed between 3.94 and 5.12 GW, against 4.34 GW for the unchanged model, and stayed
above every changed model's 95th percentile.** The changed models' Monday misses were 4.32 GW with
fitted region weights, 4.62 GW with the daily maximum, 5.12 GW with the 12-hour mean, and 3.94 GW
with clearness, at the 97.9th, 99.3rd, 100th, and 96.6th percentiles. With clearness, Monday's miss
fell by 0.40 GW and Tuesday's by 0.46 GW, and fell in each seed separately. Both falls are well
short of the 1 GW the rule set for narrowing. On Monday, the two seeds of one toy model differ by
about as much as the clearness change moved the miss: the unchanged model's two seeds put Monday's
raw midday error at 5.24 and 4.95 GW, and the clearness model's at 4.92 and 4.58 GW. On 11% of
normal winter weekdays the clearness change lowered the midday error by at least as much as on
Monday, and on 7% by at least as much as on Tuesday. The fall is therefore not distinguishable from
noise.

**None of the four changes made the toy demand model significantly more or less accurate on normal
days.** None of the four changes moved the mean absolute midday error on the 144 normal days with
ENTSO-E data by a statistically significant amount at the 5% level: every 95% interval includes
zero. On the 44 normal days of 2026 the largest of the four changes was the daily maximum's −0.20 GW
(95% interval −0.46 to 0.06 GW), also not statistically significant. The daily maximum raised
Monday's miss. The fitted region weights came close to statistical significance in the direction of
a larger error (+0.06 GW, 95% interval −0.03 to 0.17 GW). The plan refits any result near the 5%
level with the alternative hyperparameters as a check, so the toy model with fitted region weights
was refitted. With the alternative hyperparameters, the fitted region weights raised Monday's miss
from 2.93 to 3.29 GW. With the alternative hyperparameters the unchanged model already sits at the
93.8th percentile, so the rule for closing the miss says nothing under those settings.

**These four changes cover only single swaps of temperature and sunshine inputs, in one toy model
given measured weather.** The test leaves untried combinations of changes, inputs the toy model does
not hold at all (wind, humidity, snow), and a term for electric lighting, which rises when cloud
darkens the middle of the day. The test says nothing about RTE's own forecasting model.

**The clear-sky model behind the clearness input gives values close to 1 on clear days, as it
should; the plan's expected range was set too low.** The clearness input rests on a clear-sky model:
the Ineichen–Perez model in pvlib, an open-source Python library for solar power, with a monthly
climatology of atmospheric haze. On the five winter middays of 2025 with the most
satellite-estimated sunlight, all in February, the median clearness was 0.97. The study plan had
expected 0.65 to 0.85. Sunlight under a clear sky should come close to the cloudless-sky value, so
the plan's expected range was set too low. The range was a check on the code, not an input to any
result.

#### Regional cloud on Monday did not track each region's unexplained demand (exploratory, planned after the event)

**Across the 12 regions, the regions that were cloudier than usual at midday on Monday did not have
more demand left unexplained by their straight-line models.** The straight line is the line fitted
for each region in the regional cut above, on midday temperature, the 72-hour mean temperature, and
the day of the week. For each region, Monday's midday clearness is compared with the region's mean
midday clearness over the 145 of the 162 normal winter weekdays that have satellite data. Midday
clearness here is satellite sunlight divided by cloudless-sky sunlight, over the hours starting
10:00 to 14:00 UTC. The other 17 normal winter weekdays fall before the satellite record begins. The
straight lines themselves are fitted on 103 of those 162 days, the days with regional temperature
data. The unexplained demand is the measured-temperature version from the regional cut above.

![Figure 10: for each of France's 12 regions, Monday's midday clearness minus its usual value,
against Monday's unexplained midday demand per head of population, in two panels: with measured
temperature in the regional baseline, and with ARPEGE's forecast
temperature.](assets/france-dec-2026/fig-explain-d7-satellite.svg)

**Ten of the 12 regions were cloudier than usual, but across the 12 regions the cloudier regions did
not have more unexplained demand.** Cloudier regions sit to the left of Figure 10, so a cloud effect
would show as a negative correlation. The rank correlation between the clearness anomaly and the
unexplained demand per head was +0.12, with an approximate 95% interval of −0.50 to 0.66. Both
approximate 95% intervals in this subsection use the Fisher z transform of the rank correlation,
with variance 1.06/(n − 3) and n = 12, the number of regions. A rule fixed before the run would have
read the data as consistent with "the cloudiest regions had the most unexplained demand" only for a
correlation of −0.5 or below, an interval below zero, and a negative correlation with each region
left out in turn. With each region left out in turn, the correlation ranged from −0.09 to 0.37. The
two regions clearer than usual, Normandie and Provence-Alpes-Côte d'Azur, had unexplained demand of
−1 and −51 W per head, at or below zero.

**Cloud and the warm forecast did not go together across the regions, so the regional cut can in
principle tell them apart.** The plan fixed in advance that a rank correlation of 0.5 or more
between a region's clearness anomaly and ARPEGE's regional temperature anomaly would leave the
regional cut unable to separate cloud from the warm forecast. The measured rank correlation was 0.06
(approximate 95% interval −0.54 to 0.63). The lower panel of Figure 10, with ARPEGE's forecast
temperature in the straight line, is drawn for comparison only: as the plan fixed, this page draws
no conclusion from it. The lower panel's rank correlation is −0.035.

**The regional cut has little power, so the result does not rule out a cloud effect.** With 12
regions, 10 of them cloudy, the regional cut has little statistical power to detect a cloud effect.
A cloud effect spread evenly over France would also not show in a comparison between regions. The
result therefore does not show that cloud had no effect on Monday's demand.

### Solar

#### Satellite images of France on 6 to 8 December

**Low cloud covered most of northern and central France from Sunday to Tuesday, while the
Mediterranean coast stayed clear.** Figure 11 shows true-colour satellite photographs, mostly taken
in the early afternoon. The late-November day, Saturday 28 November, shows how the same country
looks with less cloud. A fixed rule chose Saturday 28 November as the day with the largest whole-day
mean national solar output in éCO2mix's real-time data in the 14 days before 6 December. Each panel
gives the mean of RTE's day-ahead solar forecast and of measured solar output, both from ENTSO-E,
over this page's midday. Monday's gap of 3.1 GW therefore matches Figure 1.

**Météo-France's weather stations recorded fog, a visibility below 1 km, at only a minority of
stations during the episode.** The low cloud itself rests on the satellite images in Figure 11 and on
the dull pyranometer readings described under Table 4. The fog shares below count every station that
reports visibility, 164 on Monday, without weighting by population. At midday, 11.3% of the
station-hours with a visibility reading had fog on Monday 7 December, at 23 of 164 stations. On
Sunday 6 December the share was 1.4%, at 5 of 157 stations, and on Tuesday 8 December 4.1%, at 12 of
158 stations. On most days from 15 November to 5 December the share was below 2%. Fog was more
widespread on Monday 30 November, at 17.7% of midday station-hours and 43 of 159 stations, than on
any day of the episode. The share of station-hours reporting fog in the station's coded description
of the current weather (its present-weather code) agrees closely with the visibility share on every
day.

![Figure 11: four satellite images of France: Saturday 28 November 2026, and Sunday 6, Monday 7, and
Tuesday 8 December 2026, when low cloud covered most of the north and centre of the country and
solar output fell short of RTE's day-ahead forecast; a clearer late-November day is shown for
contrast.](assets/france-dec-2026/fig-satellite.jpg)

#### All eight weather models we examined forecast too much sunshine

**On Monday every one of the eight weather models we examined forecast more midday sunshine than the
SARAH-3 satellite retrieval estimated.** Measured from each weather model's usual excess, Monday's
excess was 1.2 to 4.2 times the usual day-to-day spread, and only ICON-EU's, at 1.2, stayed below 2.
Table 4 compares each weather model's day-ahead forecast of sunshine at ground level with the
satellite, averaged over the 12 regional points and the midday hours. The table expresses the excess
as a z-score: the excess minus the weather model's usual excess on winter days, divided by the usual
day-to-day spread. Seven of the eight weather models have a z-score above 2 on Monday, and six have
a z-score above 3. No toy model sits between the forecast and the satellite in this comparison.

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

**ICON-EU had the smallest z-score on all three days, and the two-day-ahead forecasts show the same
ordering.** At two days ahead, ICON-EU's Monday z-score is 1.8 against 3.0 to 3.6 for AIFS, IFS,
GFS, and ARPEGE. Monday is one weather episode, read at one point per region, and low cloud and fog
are patchy at scales far smaller than a region. Table 4 therefore does not show which weather model
handles low cloud better in general.

**Météo-France's pyranometers, which measure sunlight at the ground, show that the satellite
estimate was no worse than usual at the stations on Monday.** Table 4 reads SARAH-3 at the 12
regional points, which this check does not cover. At the 195 stations with both a pyranometer
reading and a SARAH-3 value, SARAH-3 read 11 W/m² above the stations at midday on Monday, inside the
range of 0 to 33 W/m² on the other days from 15 November to 8 December. The stations measured 127
W/m² at midday on Monday, against 120 W/m² on 25 November and 130 W/m² on 5 December, two other dull
days on which SARAH-3 read 20 and 17 W/m² above the stations.

#### A simple solar forecast from public data missed Monday by less than RTE's

![Figure 12: the toy solar forecast given public weather forecasts issued two days ahead, against
RTE's day-ahead solar forecast and measured output, hour by hour on Monday 7 and Tuesday
8 December, with the mean absolute midday error of each weather input on 55 normal winter days
compared with RTE's.](assets/france-dec-2026/fig-solar-part-c.svg)

**On normal winter days the toy solar forecast is less accurate than RTE's: its mean absolute midday
error is 0.82 GW against RTE's 0.58 GW, 1.43 times as large (planned).** The difference of 0.25 GW
(95% interval 0.07 to 0.42, from 9 weekly blocks) is statistically significant at the 5% level. In a
sensitivity check that adds back the days after the event, on 57 days, the ratio is 1.38 and the
difference 0.23 GW (0.06 to 0.40). The toy forecast runs on average 0.18 GW high at midday on the 55
normal days, and RTE's forecast 0.10 GW low. Neither forecast's usual bias therefore explains much
of Monday's miss.

**None of the eight weather inputs we tried, five single weather models and three means of several,
made the toy solar forecast significantly more accurate than RTE's on normal days.** The lower panel
of Figure 12 draws each weather input's mean absolute midday error minus RTE's, with its 95%
interval. The toy forecast built on ECMWF's machine-learned AIFS alone has the smallest error, at
0.75 GW. The 95% interval of its difference from RTE's error, −0.01 to 0.36 GW, includes zero. That
comparison picks the best of eight weather inputs after the event, so it is exploratory. Open-Meteo
interpolates AIFS's 6-hourly output to hours, which can flatten the midday peak. AIFS's midday
scores therefore carry that extra caveat.

**The toy solar forecast, given the mean of five weather models' forecasts issued two days ahead,
over-forecast Monday's midday solar output by 1.85 GW, against 3.08 GW for RTE's forecast, on a day
when every weather model forecast too much sun.** The upper panels of Figure 12 draw measured solar
output, RTE's day-ahead forecast, and the toy solar forecast hour by hour through the daylight hours
of Monday and Tuesday. Both forecasts sit above measured output through the middle of both days. The
toy forecast sits between RTE's forecast and measured output. Monday's toy error was larger than on
96% of the 55 normal winter days, and RTE's error was larger than on any of the 55 normal days
(planned). On Tuesday the toy forecast over-forecast by 1.12 GW, at the 84th percentile of the
normal days, and RTE's forecast over-forecast by 1.85 GW, larger than on any of the 55 normal days.

**The score depends on which measure of solar output is taken as the truth.** Both forecasts sit
close to ENTSO-E's level of solar output. Over the 55 days, éCO2mix's consolidated national solar
output sits 0.90 GW above ENTSO-E's at midday. Scored against éCO2mix instead, both forecasts look
worse. Against éCO2mix, the toy forecast's mean absolute midday error is 0.96 times RTE's, because
the toy forecast's usual bias lies closer to éCO2mix's level.

**The national error hides larger errors region by region.** The toy solar forecast built on
ICON-EU's one-day-ahead forecast, for example, missed Monday's national midday output by only 0.03
GW. The absolute midday errors of that toy forecast's 12 regional forecasts, however, sum to 1.69
GW. The one-day-ahead forecasts of some weather models may be fresher than RTE could have used. The
conclusions above therefore rest on the two-day-ahead forecasts.

### Wind output stayed close to forecast

**Wind output stayed close to RTE's day-ahead forecast throughout the episode.** Over Monday as a
whole RTE's forecast was 0.29 GW above measured wind output. On 89 days of January, February,
November, and early December 2026, RTE's wind forecast sat on average 0.20 GW above measured output,
so Monday was an ordinary day for wind, at the 56th percentile of those 89 days. Tuesday was
similar, at 0.16 GW. Figure 2 shows that wind added little to Monday's combined shortfall. In the
hour starting 13:00 UTC, wind output ran 0.27 GW above forecast and slightly offset the solar and
demand misses.

### The imbalance price rose to about three times normal, while the day-ahead price barely moved

![Figure 13: electricity prices in France from 1 to 10 December 2026: the imbalance price charged to
balance responsible parties short of electricity averaged 788 euros per megawatt-hour on Monday 7
December, about three times the comparison weekdays' average, while the day-ahead price rose by
about a fifth.](assets/france-dec-2026/fig-prices.svg)

**Figure 13 draws both prices every 15 minutes from 1 to 10 December, then Monday's hourly prices
against 12 comparison weekdays, defined below.** Figure 13 alone among the page's figures is in
French local time. In the lower panels, the grey band spans the comparison weekdays' lowest to
highest price at each hour, and a dashed line marks the comparison weekdays' median. On Monday the
imbalance price rose far above the comparison weekdays' range from the morning to the early evening,
French time, while the day-ahead price stayed inside that range.

**The imbalance price rose sharply at the same time as the misses, while the day-ahead price did
not.** This page does not test what drove the imbalance price. The imbalance price is what RTE
charges a balance responsible party, the company answerable for a group of producers and consumers,
when the party's group put less electricity into the grid, or took more out, than the party had
contracted. On Monday that price averaged 788 euros per megawatt-hour over the whole French day and
peaked at 4,711 euros per megawatt-hour. On the 12 comparison weekdays, the complete weekdays from
23 November to 10 December without 7 and 8 December, the imbalance price averaged 271 euros per
megawatt-hour, and its daily maximum averaged 475 euros per megawatt-hour. The day-ahead price
averaged 317 euros per megawatt-hour on Monday, against 268 euros per megawatt-hour on the
comparison weekdays. The day-ahead price was set in an auction on Sunday, before the misses were
known. RTE may still revise the December imbalance prices, because ENTSO-E marks the matching
imbalance volumes as not yet final.

**A red Tempo day does not explain Monday's imbalance price on its own.** The 12 comparison weekdays
include two earlier red days, 26 and 30 November, and both had ordinary imbalance prices. Tuesday's
imbalance price averaged 362 euros per megawatt-hour, above normal but far below Monday's.

## Discussion

**For anyone forecasting French demand on a cold winter day under low cloud, the unusually warm
day-ahead temperature forecasts matched the shape of Monday's extra demand but not its size.**
Several day-ahead temperature forecasts were unusually warm on Monday afternoon, in the same shape
as the extra demand. How much of the miss the warm forecasts caused depends on which forecast RTE
used and on how fast demand follows temperature, and the public data pin down neither. The estimates
on this page run from below zero to more than the whole miss. RTE's same-day forecast values were
much closer to measured demand, but the data do not record when each value was issued.

**For anyone forecasting French solar output, averaging weather models did not remove Monday's
error, because seven of the eight weather models we examined forecast unusually much sun.** A toy
solar forecast built on a single weather model's two-day-ahead forecast over-forecast Monday's
midday output by 0.68 GW (AIFS) to 2.63 GW (GFS), across the five weather models that serve a
two-day-ahead forecast. The toy model's hyperparameters change which of those five weather models
gave the smallest toy miss: ICON-EU and AIFS swap places (0.99 against 0.68 GW, and 0.81 against
0.90 GW with the alternative hyperparameters). The weather models disagreed about how much too much
sun to expect. That disagreement may itself be a useful warning sign, but this page has not tested
whether it is.

**These questions for RTE's forecasters could settle what public data cannot:**

1. Which temperature forecast, and from which run, fed the day-ahead demand forecast for Monday 7
   December, and how fast does RTE's demand-forecasting model let demand follow a temperature
   change?
2. Does the day-ahead demand forecast account for self-consumed rooftop output, and on the basis of
   éCO2mix's gross consumption or of ENTSO-E's load? Which self-consumed solar output does each of
   éCO2mix's consolidated series, éCO2mix's real-time series, and ENTSO-E's load include?
3. When was each value of Monday's same-day forecast issued, and what moved the forecast from
   09:00 UTC: measured temperatures, a fresh weather forecast, or the day's measured demand?
4. Will the consolidated éCO2mix data revise Monday's real-time demand, and by how much?
5. What explains the day-ahead forecast's usual midday position 0.95 GW above ENTSO-E's actual load
   on the 145 normal winter weekdays of Part A?
6. How does the day-ahead demand forecast allow for a red Tempo day, and did Monday's red-day
   response match what the forecast expected? Did the red-day signal reach all Tempo customers, and
   in time? This question comes from the exploratory Tempo analysis above.

## Proposed follow-up study

**A follow-up could test, across past winters, whether a warm daytime temperature-forecast error
under low cloud predicts RTE's demand miss.** This study learned that Monday's temperature anomaly
had the right shape but explained only part of the size, and that the answer hinges on which
forecast is assumed and how fast demand follows temperature. The follow-up would ask: on low-cloud
days since 2024, does the hour-by-hour temperature-forecast anomaly, passed through a response with
a fitted time lag, account for the size of RTE's demand miss? The follow-up would also re-read
Monday once the consolidated éCO2mix data for December 2026 are published. The follow-up would take
about a day of an artificial-intelligence agent's time and a few megabytes of download, and would
spend no money. The case for the follow-up is that it turns one episode into a test across many
days. The case against is that low-cloud days with warm forecast errors may be too few to fit a time
lag, and that RTE's answer to question 1 above might settle the matter faster.

## Limitations

- **One episode.** Monday and Tuesday are two days of one weather episode, and every statement about
  the two days is a case study.
- **Hindsight.** We chose which day to study after the event had happened, and reviewers checked the
  toy models' designs with the event in view. The toy demand model's revised specification was
  chosen after Monday's numbers had been seen, which is why both specifications are shown.
- **Toy models.** The demand and solar models are simple XGBoost models built for this page, not
  Open Climate Fix's forecasts. The toy demand model is one national model with population-weighted
  temperatures; RTE's forecasting method is not public, and may differ from the toy model in any
  respect. The toy demand model's Monday miss depends on its hyperparameters: 4.34 GW measured from
  its usual error with the primary hyperparameters, and 2.93 GW with the alternative
  hyperparameters.
- **Provisional values can change.** Monday's measured demand and solar output are real-time
  estimates, and the December imbalance prices are not yet final.
- **Weather read at points.** Weather forecasts are read at one point per region, and patchy low
  cloud and fog can sit on either side of a point.
- **Forecast lead.** A one-day-ahead weather forecast may come from a weather run later than RTE
  could have used, so the page gives two-day-ahead figures beside the one-day-ahead figures where it
  can. Open-Meteo's archive holds no two-day-ahead values for AROME or HARMONIE-AROME.
- **Short solar history.** The solar scores rest on only 55 normal days, in 9 ISO weeks, because
  ENTSO-E's copy of RTE's solar forecast is mis-stamped before 9 January 2026.
- **Two measures of solar output.** éCO2mix and ENTSO-E differ in level, and a forecast's score
  depends on which of the two measures the forecast is scored against.
- **Unknown inputs.** RTE's weather inputs, issue times, and treatment of self-consumed output and
  red Tempo days are not public, so no result here can be tied to RTE's method.
- **Exploratory tests.** The 41 exploratory results of the section on why demand ran so far above
  forecast are all computed on the same weeks, so they are not independent, and none is corrected
  for multiple comparisons.

## Scope

The page covers mainland France's national demand, solar output, and wind output from 1 to
9 December 2026, and the day-ahead and imbalance prices. The page does not cover other countries,
the reasons for any individual consumer's demand, RTE's balancing actions, intraday markets, or how
the electricity system was operated on the day. Wind output is covered only as far as its forecast
error.

## Data and code availability

**Every input is public, and Table 1 gives each source's link and licence.** The appendix below
shows how to fetch each input. The code is in this repository under
`studies/france_dec_2026_misses/`, at the commit that merges this page. The toy demand and solar
models use XGBoost 3.4.1, with 300 trees of depth 5, a learning rate of 0.05, a row subsample of
0.8, a column subsample of 1, and 2 seeds. The study scripts fit the toy models on XGBoost's `cuda`
device by default. No result on this page was posted to a leaderboard.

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

**ENTSO-E Transparency Platform.** The study used the website's CSV (comma-separated values)
exports. The platform's REST API (the application programming interface that programs call) returns
the same series as XML (Extensible Markup Language) files. Files before 2026 are in French local
time (data problem 7 in [Data problems we found and
corrected](#data-problems-we-found-and-corrected) above).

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

**Open-Meteo Previous Runs** (one point per region; the study used eight weather models).
Open-Meteo's radiation value is a mean over the hour ending at its timestamp, and its temperature
value is the temperature at the timestamp.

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

**Satellite radiation (SARAH-3) through Open-Meteo.** Ask for the SARAH-3 retrieval by name, because
the API's default model blends in a forecast.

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

**NASA GIBS satellite images.** A blank image of about 14 kilobytes means the layer has no data
that day.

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
uv run python studies/france_dec_2026_misses/fetch_extra.py
uv run python studies/france_dec_2026_misses/fetch_more.py --part all
uv run python studies/france_dec_2026_misses/fetch_satellite.py --output-dir $S/inputs/satellite \
  --eco2mix-dir $S/inputs/eco2mix --entsoe-dir $S/inputs/entsoe
uv run python studies/france_dec_2026_misses/build_eco2mix_hourly.py
uv run python studies/france_dec_2026_misses/entsoe_check.py
uv run python studies/france_dec_2026_misses/build_demand_inputs.py
uv run --no-sync python studies/france_dec_2026_misses/fit_demand.py
uv run --no-sync python studies/france_dec_2026_misses/fit_demand.py --part-a-d2
uv run --no-sync python studies/france_dec_2026_misses/fit_solar.py
uv run python studies/france_dec_2026_misses/solar_radiation_vs_satellite.py
uv run python studies/france_dec_2026_misses/explain_demand_miss.py --data-dir $S --output-dir $S
uv run python studies/france_dec_2026_misses/explain_demand_d7_satellite.py --data-dir $S \
  --output-dir $S
uv run --no-sync python studies/france_dec_2026_misses/fit_demand_d6.py --device cuda --output-dir $S
uv run --no-sync python studies/france_dec_2026_misses/fit_demand_d6.py --device cuda \
  --setting sensitivity --variants base,heating_weighted --output-dir $S
uv run python studies/france_dec_2026_misses/data_problem_checks.py
uv run python studies/france_dec_2026_misses/wind_solar_winters.py --data-dir $S --output-dir $S/figures
uv run python studies/france_dec_2026_misses/chart_satellite.py --data-dir $S/inputs/satellite \
  --entsoe-hourly $S/entsoe_hourly.parquet --output-dir $S/figures
uv run python studies/france_dec_2026_misses/chart_prices.py --data-dir $S --output-dir $S/figures
uv run python studies/france_dec_2026_misses/chart_results.py --data-dir $S \
  --output-dir $S/figures/results
```

**The ENTSO-E CSV exports were downloaded by hand** from the Transparency Platform's website into
`$S/inputs/entsoe` and `$S/inputs/entsoe_prices`, before `entsoe_check.py` runs.
`build_eco2mix_hourly.py` writes Table 3 and the hourly éCO2mix demand tables that
`build_demand_inputs.py` and `explain_demand_miss.py` read. `fetch_extra.py` also fetches the Tempo
calendar. `chart_results.py` draws Figures 1, 3, 4, and 12.

**Each script writes its figures under `$S`, under names that differ from the page's.** Copy each
figure into `docs/studies/assets/france-dec-2026/` under the page's name: `fig_satellite.jpg`
becomes `fig-satellite.jpg`, `wind_solar_winters.svg` becomes `fig-wind-solar-winters.svg`,
`figure_prices.svg` becomes `fig-prices.svg`, `fig_demand_a_d6.svg` becomes `fig-demand-a-d6.svg`,
each `explain_*.svg` becomes `fig-explain-*.svg` with hyphens for underscores, and the four figures
under `$S/figures/results` keep their names. Then run each SVG through `npx svgo@4 --multipass
--precision=1 --final-newline`.
