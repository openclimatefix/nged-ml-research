---
id: "00789"
slug: france-era5-cams-for-pretraining
title: >-
  Can ERA5 reanalysis and 15-minute CAMS irradiance, downloaded for France from 2015, supply all 8
  weather variables that the K1 demand network reads, on the same population-weighted areas as
  experiment 778?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple), because it adds a data source. (1) What gets stored: ERA5 hourly
  fields for 9 variables over France and a 1-degree margin from 2015 to the newest day available,
  15-minute CAMS irradiance at about 90 points, and population-weighted series for France and its 12
  regions, all private under `data/`. (2) More than one defensible design: yes (where the CAMS
  points sit, how a point stands for the cells around it, whether to download ERA5 through the
  Climate Data Store or from a cloud copy), so each choice is fixed in this plan. (3) Spans code
  whose callers cannot be named without searching: no; the code is new and reads only experiment
  778's cell weights. No model is fitted, so no fit review and no GPU hours; the downloader gets one
  Opus review before its first full run.
hypothesis: >-
  ERA5 hourly fields and 15-minute CAMS irradiance, aggregated with experiment 778's population
  weights, form a record from 2015 that is complete (no missing hour for any of the 13 series),
  physically plausible, and in agreement with the station weather that experiment 778 already holds.
prediction: >-
  Written before the download. P1: after the 5-day publication lag, no hour from 1 January 2015
  is missing for any of the 9 ERA5 variables or any of the 13 series. P2: the population-weighted ERA5
  2 m temperature differs from experiment 778's population-weighted station temperature by a mean
  of -1 to +1 degree C, and by a mean absolute difference under 1.5 degrees C, in every month from
  2015 to 2026. P3: the hourly mean of the 15-minute CAMS global horizontal irradiance differs
  from ERA5's hourly downward short-wave radiation (J per square metre per hour divided by 3,600)
  by a mean absolute difference under 60 watts per square metre over France's daylight hours.
  P4: the downloader finds at least one defect in the raw data that a plain read would have missed,
  and the write-up lists each defect.
decision_rule: >-
  Supported when P1 holds, every check in the data-validation checklist passes or has a documented
  and corrected cause, and P2 holds in at least 90% of months. Partly supported when the ERA5 part
  passes and the CAMS part does not, or the reverse. Inconclusive when a gap in the record cannot
  be filled. No interval is computed, because no forecast is scored. The threshold for use in
  production is zero, because the data feed a pre-training step in research only.
benchmark: >-
  Experiment 778's population-weighted station temperature (`tables/stations_hourly.parquet`),
  and ERA5's own short-wave radiation for the CAMS part.
row_set_id: not-applicable-no-forecast-scored
metric: >-
  Bias and mean absolute difference per calendar month, in degrees C for temperature and watts per
  square metre for irradiance.
production_status: not-for-production
adopted_in: none
---

Planned. The finished write-up replaces this page.
