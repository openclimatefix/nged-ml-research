---
id: "00791"
slug: solar-network-trained-on-cams-and-era5-autumn-bias
title: >-
  Does a solar neural network trained on estimates of past weather (CAMS irradiance and ERA5), with
  no ensemble forecast in training, show the same autumn under-forecast as the ENS-trained network?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: planned
kind: other
date: 2026-12-12
size: >-
  Anything else, full tier. (1) Stores private Parquet input tables (analysis weather at the six
  metered solar farms), quantile tables per refit and seed, fitted network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the
  hypothesis; the plan fits two sets of networks (trained on analysis weather, and trained on ENS
  weather with the same reduced inputs) and scores the analysis-trained set on two input sources,
  because that separates "the weather inputs" from "the network and the farms". (3) Spans code
  from experiments 666, 742, 745, 782, and 788, whose fit loop, input tables, and scoring
  functions this folder imports; the callers are listed in those experiments' Files sections. (4)
  Touches no serving path, no degradation rule, and no production package. (5) Changes no
  contract. Reviews: a fresh Opus review of this plan, then the full tier (markers `code_review`,
  `smoke_review`, and `fixed_code_review`, each by a fresh Opus agent), an Opus review of the
  write-up against the printed report, and a Sonnet prose review.
hypothesis: >-
  The autumn under-forecast of the solar network's median is caused by the ENS weather inputs.
  A network trained on CAMS irradiance and ERA5 weather, and fed the same estimates of past
  weather at forecast time, has a second-autumn error at least half the size of the error of the same
  network trained and fed on ENS weather (arm E0), at the six metered solar farms. If the autumn error stays, the cause lies in the farms'
  observed power, the cleaning rule, the stored capacity, or the network, and not in the ENS
  inputs.
prediction: >-
  Written before any fit of this experiment. The reference R is experiment 788's monthly-refit
  forecast (experiment 782's family N0, 20 seeds, age 0), whose pooled mean error of the median in
  points of capacity was -3.37 and -2.13 in September and October of the first autumn and -7.02 and
  -9.96 in the second (means -2.75 and -8.49). (1) Arm E0 (the 10-input network trained and fed on
  ENS weather) has a second-autumn mean error within 1.5 points of R's. (2) Arm A1 (analysis-
  trained, analysis-fed) has a second-autumn mean error between -6 and -2 points, so it removes
  30% to 75% of E0's error, and a first-autumn mean error between -3 and +1. (3) Arm A2 (analysis-
  trained, ENS-fed) is descriptive; it is predicted to lie between A1 and E0. (4) Predicted verdict:
  `partly supported` (the ENS inputs explain about half of the autumn error).
decision_rule: >-
  Written before any fit. Rows: the daylight half-hours (sun at least 5 degrees above the horizon
  at the half-hour's midpoint) of the six metered solar farms on the 00 UTC runs, at every lead
  from 12 to 347.5 hours, origin months 2025-09 to 2026-10, the rows of experiment 788 cut to valid
  times up to 2026-10-31 23:00 (the end of the stored CAMS and ERA5 data; the cut applies to every
  arm). Error: 100 times (q50 minus observed power) over the farm's stored effective capacity,
  positive when the median is too high, pooled by origin month, E(y, m), from the seed-averaged q50
  (arms A1, A2, and E0: seeds 300 to 309; R: its 20 stored seeds 300 to 319). The deciding
  quantity is M(arm, y), the mean of E(y, September) and E(y, October) for autumn y in {2025,
  2026}. Two deciding intervals, so each is two-sided at 97.5%: M(A1, 2026) minus M(E0, 2026), and
  the step [M(A1, 2026) - M(A1, 2025)] minus [M(E0, 2026) - M(E0, 2025)]. Both arms share the
  network and the 10 input columns and differ only in the weather source of training and scoring.
  Intervals come from 20,000 resamples of 7-day blocks of origins within each origin month, with
  the same draws for every arm. Verdict, first match: (a) a control fails (R recomputed from the
  stored fits on the cut rows reproduces experiment 788's printed monthly errors within 0.05
  points in every month except 2026-10, where the cut allows 0.3; the look-ahead assertions; the
  known-answer check of the weather join; or fewer than 3 non-empty blocks in an origin month):
  `inconclusive`; (b) M(A1, 2026) is closer to zero than M(E0, 2026) by at least half of
  |M(E0, 2026)|, with the first interval excluding zero in that direction, and the step interval
  excludes zero in the same direction: `supported` (the ENS weather is the cause, because the same
  network is fed analysis weather); (c) the first interval excludes zero in that direction but the
  half-size margin or the step condition fails: `partly supported`; (d) the first interval
  includes zero or lies in the opposite direction: `refuted` (the cause is not the ENS weather).
  Arm A1 uses weather valid after the forecast origin by construction (an analysis-fed hindcast),
  so its scores answer the bias question only and are never forecast skill. Arm A2 is out of
  distribution (a network trained on sharp hourly analysis weather, fed smooth ensemble means) and
  decides nothing. R against E0 is a control that tells how much the dropped columns changed the
  error. A no-GPU step before any fit prints the physics-lite power computed on CAMS and ERA5
  weather against the observed power by month and autumn year, which shows whether observed output
  fell relative to irradiance in the second autumn (a farm cause). No threshold or month changes
  after the first score; a change after it is post hoc and labelled so. The smallest gain worth
  porting is not applicable: the experiment changes nothing in production.
benchmark: >-
  Experiment 788's stored errors of reference R (experiment 782's family N0 at refit age 0,
  seeds 300 to 309), and a month-by-half-hour climatology scored on the same rows.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Pooled mean error of the median, E(y, m), in points of stored effective capacity, by origin month
  and year, from 7-day block resamples of origins; the normalised MAE of the median; the daylight
  CRPS as a descriptive check only.
---

# Planned: a solar network trained on CAMS and ERA5 only

Plan only; no fit has run. The first plan review (Opus) found four blockers, all fixed below.

## What stored inputs exist

- **CAMS for the six farms is hourly, not 15-minute.** `beam_diffuse_cams.parquet` (with two
  extension files) holds `ghi_w_m2`, `clear_sky_ghi_w_m2`, and `reliability` per farm per hour to
  2026-10-31. No 15-minute CAMS for the six farms is stored, so the plan uses the hourly product; an
  hourly Wh/m² equals the mean W/m², so no factor of 4 applies. Where the main file and an
  extension overlap, the extension is checked against the main file and the main file wins; the
  differences are logged as data findings.
- **ERA5 at the grid cells near the farms (Open-Meteo frame, 20 cells)** holds `temp_c`, `ghi_w_m2`,
  and `bhi_w_m2` to 2026-10-31. The CDS `solar_variables` files (dew point, surface pressure,
  precipitation, longwave, 10 m wind) end on 2026-07-31, and no extension exists. The plan fetches
  2 m dew point, surface pressure, precipitation, and 10 m wind speed from Open-Meteo's ERA5
  archive for the 20 grid-cell coordinates only (never a farm's coordinates) through 2026-11-15,
  as a resumable, validated download, and drops longwave, which that archive does not serve.
- **Experiments 149, 418, and 765 built no table for the solar farms.** Experiments 149 and 418 work
  on the Primaries, and experiment 765 has ENS inputs only.
- **ERA5T.** ERA5 hours after 2026-07 can be preliminary (ERA5T); the build records `expver` where the
  source gives it, and the write-up reports A1 with and without those hours.

## Arms

- **R (reference).** Experiment 782's family N0 at refit age 0, 18 inputs, ENS-trained and
  ENS-fed; its 20 stored seeds, no refit.
- **E0 (ENS-trained, 10 inputs).** The same 10 input columns as A1, taken from the ensemble means
  of experiment 745's arm PM files, fitted like R. It isolates the weather source from the
  dropped columns.
- **A1 (analysis-trained, analysis-fed).** The 10 columns from CAMS and ERA5 at the training and the
  scored half-hours. The question is whether the bias exists without any ENS input.
- **A2 (analysis-trained, ENS-fed).** The same fitted networks as A1, scored with the ENS inputs of E0.
  Descriptive only.

## Inputs of the 10-column network

- **Columns.** Irradiance (CAMS), 2 m temperature, 10 m wind speed, relative humidity (from the
  dew point and temperature by the Magnus formula of arm PM), precipitation, surface pressure,
  the physics-lite power and Faiman cell temperature (experiment 666's `physics_lite`), and the sun's
  elevation and the sine and cosine of its azimuth. The five spread columns and `lead_hours` are
  dropped because analysis weather has no spread or lead, and longwave is dropped because the
  ERA5 archive that reaches 2026-10-31 does not serve it.
- **Half-hourly construction.** CAMS labels the hour ending at `time`. Each half-hour gets the
  hour's mean irradiance scaled by the half-hour's mean cosine of the zenith over the hour's mean
  cosine, capped at the service's clear-sky irradiance of the hour and zero when the hour's mean
  cosine is under 0.02. Other variables are interpolated linearly to the half-hour's end label.
  Each farm reads its nearest ERA5 cell (nearest to the farm; the cell's centre, not the farm, goes
  into any request).
- **Rows and duplication.** The keys (farm, run, half-hour) are those of experiment 745's arm PM
  files, so that every arm scores the same rows. Each valid half-hour appears in up to 14 runs
  (13.8 on average). A1 therefore trains on identical copies, which keeps the weighting of valid
  times and the number of optimiser steps the same as for E0 and R; this is deliberate.

## Training regime and compute

- The fit loop, 14 monthly refits (2025-09-01 to 2026-10-01), 20 epochs, the 61-day stopping
  window, AdamW at 2e-3, batches of 2,048, and the capacity rule are experiment 782's, imported from
  experiments 745 and 742 without editing them; seeds 300 to 309 for A1 and E0.
- Two fit sets (A1 and E0) of 14 refits and 10 seeds are 280 fits at about 27 seconds each, 2.1
  GPU-process-hours (stop line 3.5), cores 16 to 23, 16 GB cap, one-thread BLAS, after the manager
  grants a GPU slot. The largest refit trains on about 1.75 million rows of 10 inputs, about 0.15 GB.

## Checks and data-bug log

- **Look-ahead.** E0's and A2's inputs are asserted equal to arm PM's columns at the same keys; A1's
  inputs are asserted to depend on the valid time alone (identical across the runs that contain the
  half-hour) and to carry no valid time after 2026-10-31. A1 is labelled a hindcast.
- **Loader check.** The scorer reloads experiment 782's stored N0 states and reproduces the stored
  quantiles for one refit and seed.
- **Known answer.** The weather join is checked on a half-hour with a hand-computed CAMS value.
- **Data bugs.** Every bug in the CAMS, ERA5, and power inputs, how it was found, and how it was
  corrected is listed in the write-up; the `data-validation` checklist runs on each new table
  before the first fit.

## Reviews, gates, and anonymisation

A fresh Opus plan review (done), an Opus code review before the first fit, a smoke test on the real
device (one epoch of every arm, validation rows only), an Opus fixed-code review, and the markers.
Farms appear only as shuffled labels, counts, and ranges, with no calendar dates on any generator
axis (month names, first and second autumn). Porting needs nothing in production, because the
experiment changes no production recipe; if A1 is unbiased, the follow-up is a production request
for the ENS variables whose forecasts track analysis weather better.
