# Why did France's demand and solar forecasts miss on 7 and 8 December 2026?

> **Draft.** This page is a skeleton that shows the planned structure. Every section marked TODO is
> still to be written, and every figure is added as soon as it is ready and reviewed. No number on
> this page is final.

## Summary

TODO: a bottom line of a few sentences, in plain words, stating how far demand and solar output
departed from RTE's day-ahead forecasts on Monday 7 and Tuesday 8 December 2026, and what most
likely explains each miss.

TODO: Figure 1, the headline figure: demand, solar output, and wind output against RTE's day-ahead
forecasts across 1 to 9 December, with the normal range of forecast errors shaded.

TODO: one bolded question-and-answer bullet per question:

- **How large were the misses, compared with RTE's normal forecast errors?** TODO
- **How much of the demand miss can colder-than-forecast weather explain?** TODO
- **Would a simple demand forecast built from public data have missed as badly?** TODO
- **Why was solar output so far below forecast?** TODO
- **What happened to electricity prices?** TODO
- **What the data and methods can and cannot support.** TODO

> **How this page was made.** The research question came from a human. Everything else — the code
> behind every result, the analysis, the figures, and the text — was written by Claude, Anthropic's
> AI model (for this page, TODO). Several independent Claude reviewers have checked the method, the
> evidence, and the prose adversarially.

## Key findings

TODO: the finer conclusions, one bolded sentence each, each linking to its results section.

## Introduction

TODO: what happened on 7 and 8 December 2026, who forecasts French demand and solar output (RTE),
who forecasts the weather behind those forecasts (Météo-France and other weather centres), and the
questions this page asks. The page is written to help the forecasters at RTE and Météo-France, not
to grade them.

TODO: a short explanation of the two forecasting models this page builds. **Both are toy models**,
built only to answer the questions here. Neither is Open Climate Fix's production demand or solar
forecast.

## Data and methods

### Data sources

TODO: a table of every data source, with its publisher, what the page uses it for, its time
resolution, and its licence. The sources are RTE's eCO2mix, ENTSO-E's Transparency Platform (load,
wind and solar generation, and imbalance prices), Open-Meteo's historical-forecast and
previous-runs archives, Météo-France's station observations, the SARAH-3 satellite radiation record,
NASA's satellite imagery, and Energy-Charts' day-ahead prices.

### What "normal" forecast errors means here

TODO: how normal days are chosen, how the missing-RTE-forecast days are dropped, and the
week-resampled intervals.

### The toy demand model

TODO: features, the heating-degree base, training periods, the measured-weather and forecast-weather
versions, and the probabilistic bands.

### The toy solar model

TODO: features, the weather models compared, the leads, and the training period.

### Planned and exploratory results

TODO: which contrasts were written into the plan before any result existed. A disclosure that the
demand model's specification was revised after Monday's numbers were seen, with the original
specification shown beside it.

## Results

### The data

TODO: figures of demand, solar, and wind against RTE's forecasts for the week and for past winters;
the gap between eCO2mix and ENTSO-E solar, and what curtailment and self-consumed output may
contribute.

### Demand

#### The toy demand model works on ordinary days

TODO: figure of out-of-sample demand forecasts against measured demand.

#### How much of Monday's demand miss temperature explains

TODO: Part A results, given as a range across the two model specifications.

#### Which weather forecasts were too warm on Monday

TODO: day-ahead temperature error of each weather model on Monday against station measurements.

#### A day-ahead demand forecast from public data

TODO: Part B results, for each weather model and the multi-model mean, with probabilistic bands.

### Solar

#### Satellite images of France on 6 to 8 December

TODO: one or two sentences on what the images show.

![Four satellite images of France: a Saturday 28 November 2026, and Sunday 6, Monday 7, and
Tuesday 8 December 2026, when low cloud covered most of the north and centre of the country and solar
output fell short of RTE's day-ahead forecast; a clearer late-November day is shown for
contrast.](assets/france-dec-2026/fig-satellite.jpg)

*Draft figure: its text has not yet been reviewed.*

#### Every weather model forecast too much sunshine

TODO: forecast radiation against satellite-measured radiation for each weather model.

#### A day-ahead solar forecast from public data

TODO: Part C results.

### Wind

TODO: wind output against RTE's forecast, and the combined shortfall of wind and solar against
normal winter days in 2023 to 2026.

### Prices

TODO: day-ahead and imbalance prices across 1 to 9 December, against normal weekdays.

![Electricity prices in France from 1 to 10 December 2026: the imbalance price paid by companies
short of electricity averaged 788 euros per megawatt-hour on Monday 7 December, about three times a
normal weekday, while the day-ahead price rose by about a fifth.](assets/france-dec-2026/fig-prices.svg)

*Draft figure: its text has not yet been reviewed.*

## Discussion

TODO: what the findings suggest for anyone forecasting French demand and solar output, limited to
what the evidence supports.

## Proposed follow-up study

TODO

## Limitations

TODO

## Scope

TODO

## Data and code availability

TODO: every source with its licence and a link; the commit of the code; the XGBoost version and
settings.

## Appendix: how we downloaded the data

TODO: a short code snippet for each source, enough for a reader to fetch the same data.

## Reproducing the figures

TODO: the commands, in order.
