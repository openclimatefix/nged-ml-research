---
id: "00794"
slug: surface-irradiance-drift-of-ens-and-cams
title: >-
  Did the ECMWF ensemble's sunshine forecast drift, or did the CAMS satellite estimate drift,
  when read against ground-measured irradiance?
theme: weather-products-and-blending
also_relevant_to:
  - generator-forecasting
  - metered-solar-farms
status: planned
kind: other
date: 2026-12-12
size: >-
  Anything else, light tier. (1) Stores private Parquet tables of matched station and product
  irradiance in the data folder only; fits no model. (2) One design is defensible, because the
  comparison is a paired bias of each product against the same station hours. (3) Spans code from
  experiment 744 (station matching, units, ENS reader), which this folder imports. (4) Touches no
  serving path, no degradation rule, and no production package. (5) Downloads one small public
  CAMS extract at the 10 radiation stations. Reviews: a fresh Opus plan review, a fresh Opus code
  review (verdict file ending PASS), an Opus review of the write-up, and a Sonnet prose review.
hypothesis: >-
  The fall in the ratio of ENS to CAMS irradiance for April to October (1.088 in 2024, 1.040 in
  2025, 1.009 in 2026; experiment 792) is mainly a change in the ENS forecast, not in CAMS: against
  ground-measured global horizontal irradiance at the Met Office's radiation stations, the ENS
  day-ahead bias falls from 2024 to 2025 by more than CAMS's bias changes.
prediction: >-
  Written before any product is compared with a station. (1) At the 10 stations, April to October,
  2025 minus 2024: the ENS bias (ENS minus station, W/m2 on matched daytime windows) falls by 5 to
  15 W/m2 (about 2% to 5% of mean daytime irradiance), CAMS's bias changes by less than 3 W/m2 in
  absolute value, SARAH-3's by less than 3 W/m2, and ERA5's by less than 5 W/m2. (2) The ENS bias
  against the stations is positive in 2024 (ENS too bright) and near zero in 2025. (3) Predicted
  verdict: `supported` (ENS drifted, CAMS did not). The 2026 part cannot be predicted, because no
  2026 ground truth is known to exist; the prediction for it is that none is free.
decision_rule: >-
  Fixed before the comparison. The unit is the bias of a product at a station month on matched
  rows, where every product is compared on the same station windows (a window is kept only if the
  station and every product have a value). Daylight windows only (sun at least 5 degrees up at
  the window centre). Rows whose MIDAS quality flag is not 6, 106, or the flag set the data
  validation shows to be the ordinary code are counted and reported, and the ones that mark
  suspect data are dropped. The statistic is D_p, the mean over April to October of the bias of
  product p in 2025 minus the same in 2024, over all 10 stations, in W/m2 and as a percentage of
  the stations' mean daytime irradiance in the two windows. Intervals resample days in 7-day
  blocks, 20,000 times, at 95%, and resample whole stations in a leave-one-station-out check. ENS
  drifted when the interval of D_ENS excludes zero on the negative side and the interval of D_CAMS
  includes zero or has a smaller magnitude than D_ENS by more than the half-width of the interval
  of D_ENS minus D_CAMS. CAMS drifted when the mirror holds. Both drifted when both intervals
  exclude zero and the interval of D_ENS minus D_CAMS includes zero. The data cannot say when both
  intervals include zero, or when leaving out one station flips the sign of a decision. The
  smallest drift worth reporting is 1% of mean daytime irradiance, because a drift of that size
  moves a solar forecast's mean error by about 1% of capacity. The same rule runs for 2026 against
  2025 when a free 2026 ground truth is found. If none is found, SARAH-3 is the only 2026
  reference, and the page states that SARAH-3 and CAMS share the Meteosat SEVIRI sensor, so
  SARAH-3 can confirm an ENS change but cannot separate a CAMS drift from a sensor drift.
benchmark: >-
  The bias of each product against the same station windows in 2024; no earlier experiment is
  beaten.
row_set_id: not applicable (no forecasts of power are scored)
metric: >-
  Bias in W/m2 and in percent of mean daytime irradiance, by month and year, with 95% block
  bootstrap intervals over 7-day blocks of days.
---

# Plan: does the ECMWF ensemble or CAMS drift against ground-measured irradiance?

Planned only; the write-up replaces this page after the run.

## Plan

- **Data on disk.** MIDAS Open hourly global irradiation at 10 stations to 2025-12-31 (kJ/m2 in the
  hour ending at the label, divided by 3.6 for W/m2), SARAH-3 half-hourly instantaneous global
  irradiance from 2021 to 2026-09-21, ERA5 hourly, and the ENS store.
- **Data to fetch.** CAMS is on disk only at farm, demand, and public points, not at the stations,
  so one small CAMS fetch at the 10 station coordinates (hourly, 2024-01-01 to 2026-10-31, free
  Atmosphere Data Store account already in use) follows the `data-download` skill, reuses
  `fetch_cams_public_points.py`, and is validated with the `data-validation` checklist.
- **Ground truth for 2026.** Check, and link with licence: a newer MIDAS Open dataset version,
  Met Office BSRN records (Camborne, Lerwick), the University of Reading Atmospheric Observatory,
  STFC Chilbolton on CEDA, and other UK pyranometer sets.
- **Matching.** ENS day-ahead (00 UTC run, valid 24 to 48 hours after the run, ensemble mean) is
  taken at its native window (the window means that experiment 744 documents), and the station,
  CAMS, SARAH-3, and ERA5 are averaged over the same window, on interval-end labels. The nearest
  cell is the primary and a 3 by 3 cell mean the sensitivity.
- **Look-ahead.** The ENS rows are the 00 UTC run of the valid day minus one, so every ENS value was
  known before its window. The other products are observations of the window, and are not forecasts.
- **Expected peak memory.** Under 4 GB, one month at a time; CPU only, cores 18 to 23, 1 thread of
  BLAS, under 3 CPU-process-hours.
- **Standing practices.** The ones about fitting models, GPU hours, load shifts, and generators do
  not apply, because nothing is fitted and no generator series is used. Station series are public.
