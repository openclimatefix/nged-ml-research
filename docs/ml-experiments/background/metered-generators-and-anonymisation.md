# Metered generators and anonymisation

**NGED meters 6 solar farms, 3 wind farms, and 3 other generator or storage series in the trial area,
and the output of every one of them may leave the private data store only under an anonymous
label.** This page lists the series, the export-cap record for the one generator under active
network management, and what a plot or pull request may show. Public data about generators is
treated differently, and the last section says how.

## The series

- **The 32 series that carry data include 6 solar farms, 3 wind farms, and 3 other generators or
  storage units.** The three are one battery energy storage system, one biofuel generator, and one
  series of type "Other (Generation)" (disk).
- **Of the 3 wind series, 1 is metered in MW and 2 in MVA** (disk).
- **A type of "Other (Generation)" need not be solar.** Do not assume a daylight profile (exp 182;
  one
  farm behind D8; provisional).
- **Read a farm's cleaned series from `cleaned_solar_farms.parquet` in
  `data/ml-experiments/00179-*/` and keep rows with a null `drop_reason`.** The file has no site
  column, so join `studies.pv_dataset.pv_sites()` on `time_series_id` for the label, the
  coordinates, and the capacity (exp 183; 6 farms; provisional).
- **Farms miss 7.6% to 27.6% of their half-hours.** Check coverage before comparing farms (exp 179;
  6
  farms; provisional).
- **About 3.0% of the daylight half-hours of the six solar farms read exactly zero.** Count a zero
  actual as inside a quantile forecast only by a rule stated in advance: the share at or below the
  0.01 quantile (3.3% to 3.5% for research default 1) counts them, and the share strictly below it
  (1.2% to 1.4%) does not (exp 321; 6 farms; provisional).
- **A flat top in a farm's output is not proof of clipping.** The cause is not settled (exp 179,
  183, 218; 6 farms; provisional). See the [metered solar farms
  theme](../themes/metered-solar-farms/index.md).
- **On forecast-clear days, a solar farm's observed daily peak stays at or below 1.048 times the
  99.9th percentile of its power over the 730 days before the refit, and exceeds that percentile on
  0% to 9.5% of the farm-days.** The percentile is `capacity_before`, the capacity figure of
  experiment 666's solar network (exp 775; 6 farms, 477 forecast-clear day-ahead farm-days;
  provisional).
- **The stored solar forecast's largest q99 of a forecast-clear day sits below the farm's observed
  peak on 6.7% of the farm-days (95% interval 2.5% to 13.2%), and on 27 of the 32 such days the
  shortfall is under 2 points of capacity.** The share is 5.5% to 7.3% in the other stored solar
  files, as [experiment 775](../00775-solar-effective-capacity-part-1/result.md) reports (exp 775; 6
  farms, 477 farm-days, 6 files; provisional).
- **Adding headroom to a stored solar forecast after the fact did not lower the upper-tail pinball
  loss on forecast-clear days.** A 2.5% margin, a raised clip, and a log-normal spread of the
  capacity gave intervals of -0.0204 to +0.0221, -0.0077 to +0.0017, and -0.0026 to +0.0135 points
  of capacity (exp 775; 6 farms, 18 blocks of 14 days; not supported; provisional). Part 1's spread
  quantiles mis-place narrow mixture components by up to 0.017 of capacity, so its arm C numbers
  carry that error (exp 777; provisional).
- **Raising the cap of the stored solar networks (the largest fraction of `capacity_before` they may
  forecast) from 1.0 to 1.025 cut the believability share from 6.5% to 2.3% and left the daylight
  CRPS unchanged (+0.0001 points, 99.82% interval -0.0004 to +0.0006).** The believability share is
  the share of clear-forecast farm-days on which the observed daily peak beats the forecast's
  largest q99. Retraining with the margin gave 2.1%, which is equivalent. About three-quarters of
  the gain sits in one fortnight of spring, and the 477 farm-days are part 1's, so adopting the cap
  needs forecast target times from 2026-07-01 (exp 777; 6 farms, 477 farm-days; arm PB supported,
  the hypothesis about arm TA not supported; provisional).
- **A learned per-farm scale of the capacity measures yield against the pooled neural network, not
  capacity.** At one farm the scale sat at the -10% bound in 20 of 20 seeds, and the learned-scale
  arm's believability share was 10.5% against 6.7% for its control (exp 777; 6 farms, 20 seeds; not
  supported; provisional).
- **The capacity estimator built from clear, bright days is uncalibrated.** Only 1 of 6 farms
  saturates at the frozen threshold, and the level interval covered planted truth on 74.2% of
  update days against a bar of 85% to 95% (exp 777; 6 farms; inconclusive; provisional).
- **A solar farm's exact-zero readings with the sun at least 5 degrees up are 2.84% of the scored
  rows and stop after March 2026.** One of the six farms holds 12,891 of the 19,336 zero rows over the
  14 origin months 2025-09 to 2026-10, and a calibrator trained without them holds 89.74% of
  observations in its 5% to 95% band against 93.73% with them (exp 807; 6 farms; supported;
  provisional). See [data processing](../data-processing.md).
- **A near-zero reading at a wind farm is not always low wind.** Of the half-hours above 1.5 times
  cut-in wind speed, 1.6%, 13%, and 30% sit in the idle band at W1, W2, and W3, and ERA5 wind speed
  finds only part of them (exp 210; 3 wind farms; provisional).
- **UKV wind lowered the error of the three wind farms by about 0.2 points of capacity at 24 to 54
  hours ahead**, using a research archive and not the live feed, so the gain is an upper limit (exp 54;
  3 wind farms; small gain; provisional). See the [generator forecasting
  theme](../themes/generator-forecasting/index.md).

## Active network management and the curtailment feed

- **One generator in the trial area is connected under active network management (ANM), and NGED has
  confirmed there are no others.** A generator with no cap record therefore ran free
  ([network
page](https://openclimatefix.github.io/nged-substation-forecast/background/network/#active-network-management-caps-what-a-generator-may-export);
  docs).
- **Two records exist and they are different quantities.** The setpoint history is one row per
  change
  of the export cap, in MW. The `curtailment/` feed on NGED's S3 bucket is a derived volume of MW lost
  ([data
sources](https://openclimatefix.github.io/nged-substation-forecast/roadmap/data-sources/#what-the-curtailment-feed-holds);
docs).
- **The setpoint history is the one to use.** The cap's sign, its start date, and the month the
  scheme goes live are on the [network
page](https://openclimatefix.github.io/nged-substation-forecast/background/network/#active-network-management-caps-what-a-generator-may-export)
  (docs).
- **The export sits in `data/studies/downloads/observations/NGED-ANM/`**, and `studies.export_cap`
  joins it onto an experiment's grid. It drops capped hours from training and keeps them at scoring
  (disk).
- **The clamp uses the cap in force, which a day-ahead forecast does not have**, so it is an upper
  bound on what the cap could buy (code).
- **Curtailment at substations is scored by cost, not by this feed.** The scoring code is a worked
  example on 2 bulk supply points and could not rank forecasts at the headline limit (exp 84; 2 BSPs,
  one scored year; provisional). See the [curtailment cost theme](../themes/curtailment-cost/index.md).

## What may be published

- **Never publish an NGED metered generator's time series with its name or identifier.** The rule
  covers charts, tables, leaderboards, dashboards, reports, and issue and pull request bodies. The
  full rule is in `CLAUDE.md` (docs).
- **Use the labels from `studies.anonymise`: "A" to "F" for the solar farms and W1 to W3 for the
  wind farms.** `site_labels_for` assigns them under a fixed seed, and it raises on a different
  count of generators (code).
- **Put no calendar dates on the axis of a generator's time series, and publish no output in MW.**
  Normalise by the generator's own capacity. The `dataviz` skill's anonymisation section and the
  `study` skill's anonymisation section own the rest (docs).
- **Keep any plot of one farm's time series, and the cleaned series, under `data/ml-experiments/`.**
  The private tables stay there (docs).
- **D1 to D22 label demand-side series, not generators in general.** The
  [glossary](../glossary.md#d-codes)
  defines them, and substations may be named (docs).

## Public generator data

- **Time series from public sources may be named.** The settled output of Balancing Mechanism Units
  in Elexon's published data may be shown with names, in MW, on calendar dates. A study that mixes
  public and NGED generators anonymises the NGED ones (docs).
- **The public-data studies are the [solar BMU census](../../studies/solar-bmu-census.md) and the
  [solar BMU disaggregation](../../studies/solar-bmu-disaggregation.md).** (docs)

Last checked against experiment 807.
