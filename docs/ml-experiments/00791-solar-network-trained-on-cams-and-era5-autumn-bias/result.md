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
  weather at forecast time, has a much smaller autumn error than the ENS-trained network at the six
  metered solar farms, in both autumns. If the autumn error stays, the cause lies in the farms'
  observed power, the cleaning rule, the stored capacity, or the network, and not in the ENS
  inputs.
prediction: >-
  Written before any fit of this experiment. The reference R is experiment 788's monthly-refit
  forecast (family N0 of experiment 782, seeds 300 to 309, age 0), whose pooled mean error of the
  median in points of capacity was -3.37 and -2.13 in September and October of the first autumn
  and -7.02 and -9.96 in the second (mean -2.75 and -8.49). (1) Arm A1 (analysis-trained,
  analysis-fed) has a mean error over September and October of the second autumn between -6 and
  -2 points, so it removes between 30% and 75% of R's second-autumn error, and a first-autumn
  mean error between -3 and +1 points. (2) Arm A2 (analysis-trained, ENS-fed) has a second-autumn
  error between -12 and -6 points, close to R's, because the ENS irradiance bias returns once the
  network is fed ENS. (3) Arm E0 (the reduced network trained on ENS) has a second-autumn error
  within 1.5 points of R's, so the input reduction does not explain any difference between A1 and
  R. (4) Predicted verdict: `partly supported` (the ENS inputs explain about half of the autumn
  error, and the second-year step remains in part).
decision_rule: >-
  Written before any fit. Rows: the daylight half-hours (sun at least 5 degrees above the horizon
  at the half-hour's midpoint) of the six metered solar farms on the 00 UTC runs, at every lead
  from 12 to 347.5 hours, origin months 2025-09 to 2026-10, exactly the rows of experiment 788
  (the same keys of experiment 745's arm PM input files). Error: 100 times (q50 minus observed
  power) over the farm's stored effective capacity, positive when the median is too high, pooled
  by origin month, E(y, m); the seed-averaged q50 of seeds 300 to 309. Arms: A1 and A2 (one set of
  fits), E0, and the reference R. The deciding quantity is M(arm, y), the mean of E(y, September)
  and E(y, October) for year y in {2025, 2026}. Four deciding intervals, so each is two-sided at
  98.75% (1 - 0.05/4): M(A1, 2026) minus M(R, 2026); M(A2, 2026) minus M(R, 2026); M(E0, 2026)
  minus M(R, 2026); and the step D(arm) = M(arm, 2026) minus M(arm, 2025) for A1 minus the same
  step for R. Intervals come from 20,000 resamples of 7-day blocks of origins within each origin
  month, with the same draws for every arm. Verdict, first match: (a) a control fails (the
  reproduction of R from experiment 788's stored cells within 0.05 points in every shared month; the
  look-ahead assertion on every input of A2 and E0; the known-answer check of the weather join; or
  fewer than 3 non-empty blocks in an origin month): `inconclusive`; (b) M(A1, 2026) is at least
  4.2 points closer to zero than M(R, 2026) (half of R's 8.49) with the first interval above zero,
  and M(A2, 2026) is not closer to zero than M(R, 2026) by more than 2 points: `supported` (the ENS
  inputs are the cause, since the same network is fed analysis weather); (c) the first interval
  excludes zero but the 4.2-point margin is not reached: `partly supported`; (d) the first
  interval includes zero or is below zero: `refuted` (the cause is not the ENS inputs). Arm A1
  uses weather valid after the forecast origin by construction (it is an analysis-fed hindcast),
  so its scores answer the bias question only and are never reported as forecast skill; A2 and E0
  read only inputs known at the origin. No threshold or month changes after the first score; a
  change after it is post hoc and labelled so. The smallest gain worth porting is not applicable:
  the experiment changes nothing in production.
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

Plan only; no fit has run. The page becomes the write-up after the reviews.

## What stored inputs exist

- **CAMS for the six farms is hourly, not 15-minute.** `data/studies/downloads/reanalysis/CAMS/site_points/beam_diffuse_cams.parquet`
  holds `ghi_w_m2`, `bhi_w_m2`, `dhi_direct_w_m2`, `clear_sky_ghi_w_m2`, and `reliability` per farm per
  hour from 2019-09-01 to 2026-09-11, and two extension files reach 2026-10-31. A 15-minute CAMS
  download for the six farms does not exist yet, so this plan uses the hourly product; hourly Wh/m²
  equals the mean W/m², so no factor of 4 applies.
- **ERA5 at the farms** is the hourly Open-Meteo frame (`ghi_w_m2`, `bhi_w_m2`, `temp_c`), the ERA5 wind
  site points, and the 20-cell `solar_variables` tables (2 m dew point, surface pressure, total
  precipitation, downward longwave, cloud cover) to 2026-09-10, with two extension files to
  2026-10-31. ERA5T (preliminary) hours are mixed with final hours from August 2026.
- **Experiments 149, 418, and 765 built no table for the solar farms.** Experiments 149 and 418 work
  on the Primaries, and experiment 765 has ENS inputs only. This experiment builds its own
  analysis-weather input tables.

## Arms

- **R (reference).** Experiment 782's family N0 at refit age 0, seeds 300 to 309, 18 inputs, ENS-trained and
  ENS-fed; stored, no refit.
- **A1 (analysis-trained, analysis-fed).** A network trained on analysis weather at the training
  half-hours and scored with analysis weather at the scored half-hours. The question is whether
  the bias exists without any ENS input.
- **A2 (analysis-trained, ENS-fed).** The same fitted networks as A1, scored with experiment 745's
  arm PM ensemble-mean inputs in the same columns. If A1 is unbiased and A2 is not, the ENS inputs
  carry the bias.
- **E0 (reduced network, ENS-trained, ENS-fed).** The control for the input reduction: the
  same reduced input columns as A1, filled from the ENS arm PM files and fitted the same way, so
  that a difference between A1 and R is not an artefact of dropping the standard-deviation inputs.

## Inputs of the analysis-trained network

- **Columns.** 11 inputs: ghi (CAMS, on the half-hour), temperature, 10 m wind speed, relative
  humidity, longwave, precipitation, surface pressure, the physics-lite power and the cell
  temperature (computed with experiment 666's `physics_lite` on the same columns), and the sun's
  elevation and azimuth sine and cosine. The four ensemble-spread columns (`ghi_sd`, `temp_sd`,
  `wind_sd`, `pl_sd`, `cell_sd`) and `lead_hours` are dropped because analysis weather has no
  spread or lead. E0 is fitted on the same 11 columns taken from the ENS ensemble means.
- **Half-hourly construction.** CAMS labels the hour ending at `time`. Each half-hour of the hour
  gets the hour's mean irradiance scaled by the half-hour's mean cosine of the zenith over the
  hour's mean cosine, which holds the clear-sky index (the held-index rule of experiment 666).
  ERA5 temperature and wind are interpolated linearly to the half-hour's end label. Dew point,
  longwave, precipitation, and surface pressure come from the nearest of the 20 cells.
- **Rows.** The keys (farm, run, half-hour) are those of experiment 745's arm PM files, so that A1,
  A2, E0, and R score the same rows. Each valid half-hour therefore appears in up to 14 runs, as
  in R's training rows.

## Training regime and compute

- The fit loop, the 14 monthly refits (2025-09-01 to 2026-10-01), 20 epochs, the 61-day stopping
  window, AdamW at 2e-3, batches of 2,048, and the capacity rule are experiment 782's, imported from
  experiments 745 and 742 without editing them; seeds 300 to 309.
- Two fit sets (analysis-trained, ENS-trained reduced) of 14 refits and 10 seeds are 280 fits.
  Experiment 782 spent 4.76 GPU-process-hours on 630 fits, so the plan expects 2.2 GPU-process-hours
  (stop line 3.5), on cores 16 to 23, 16 GB cap, one-thread BLAS, after the manager grants a GPU
  slot.
- Peak memory: the largest fit holds under 1 million rows of 11 inputs, so the plan expects a
  host peak under 6 GB and caps the scope at 16 GB.

## Checks and data-bug log

- **Look-ahead.** A2's and E0's inputs are asserted equal to the arm PM file at the same keys, and
  A1's inputs are asserted to be a function of the valid time alone (identical across the runs that
  contain the half-hour). A1 is labelled a hindcast.
- **Known-answer.** The analysis-weather join is checked on a half-hour with a hand-computed
  CAMS value; the reduced network is checked to reproduce experiment 782's R errors when fed R's own
  inputs (a loader check).
- **Data bugs.** Every bug found in the CAMS, ERA5, and power inputs, how it was detected, and how
  it was corrected is listed in the write-up (the `data-validation` checklist runs on each new
  table before the first fit).

## Reviews and gates

A fresh Opus review of this plan; Opus code review before the first fit, a smoke test on the real
device (one epoch of every arm, validation rows only), an Opus fixed-code review, and markers.
Anonymisation: farms appear only as shuffled labels or as counts and ranges, with no calendar
dates on any generator axis (month names, year 1 and year 2).
