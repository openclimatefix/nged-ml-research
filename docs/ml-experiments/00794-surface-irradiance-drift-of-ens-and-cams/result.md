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
  Written before any product is compared with a station. (1) Gate: the ENS-to-CAMS ratio on the
  matched station windows, April to October, falls from 2024 to 2025 by 3% to 5% (the ratio of
  experiment 792 fell 4.4% at other points). (2) At the 10 stations, 2025 minus 2024: the ENS bias
  (ENS minus station, W/m2 on matched daytime windows) falls by 5 to 15 W/m2 (about 2% to 5% of mean
  daytime irradiance); CAMS's bias changes by less than 3 W/m2 in absolute value; SARAH-3's by less
  than 3 W/m2; ERA5's by less than 5 W/m2. ERA5 and SARAH-3 serve as controls for station drift and
  for the weather year, and a shift common to all products is read as station drift, not product
  drift. (3) The ENS bias is positive in 2024 (ENS too bright) and below 3 W/m2 in absolute value
  in 2025. (4) The change-point is a step at IFS cycle 49r1 (12 November 2024) or later, so the
  wording is "changed", not "drifted gradually". (5) Predicted verdict: `ENS changed`. (6) No free
  2026 ground truth exists for the 10 stations, because MIDAS Open's newest version (202607) stops
  on 2025-12-31.
decision_rule: >-
  Fixed before the comparison. Unit: the bias of product p (ENS, CAMS, SARAH-3, ERA5) at a station,
  on matched daytime rows: a row is a 3-hour ENS window of the day-ahead run (00 UTC run, valid 24
  to 48 hours after it, ensemble mean) with all three MIDAS hours present, and a row is kept only
  if every product has a value (sun at least 5 degrees up at the window centre, the same for every
  product). Station-months get equal weight. Rows with `ob_hour_count` not 1 or a negative total are
  dropped, with counts by MIDAS flag code reported; the sensitivity keeps flag 6 only. D_p is the
  mean over April to October of bias in 2025 minus 2024, in W/m2 and as a percentage of the pooled
  2024 and 2025 matched station mean, the same denominator for every product. The primary D_p is
  regime-adjusted: windows are binned into 5 bins of the station clear-sky index (Haurwitz clear
  sky from experiment 744), each product's bias change is taken in each bin, and the bins are
  reweighted to the pooled 2024 and 2025 distribution. The raw D_p is reported beside it. The raw
  verdict is the verdict that the same rule gives with the raw estimator and the raw gate.
  Intervals resample 7-day blocks of days
  20,000 times at 95%, jointly across stations (stations are spatially correlated), separately for
  each year. GATE: the ratio of mean ENS to mean CAMS on the matched windows must fall 2025 against
  2024 with an interval that excludes zero; otherwise the verdict is `stations do not show the
  effect; cannot attribute`. Floor: F is 1% of the pooled 2024 and 2025 matched station mean of daytime irradiance (about 3
  W/m2), the same denominator as D_p. "Beyond the floor" means the point estimate of D_p has the
  needed sign (D_ENS negative, D_CAMS positive) and magnitude at least F. "Within the floor" means
  the point estimate has magnitude below F, in either direction. The gate uses the regime-adjusted
  ratio, and every bootstrap resample repeats the regime reweighting. The 5 clear-sky-index bins
  have fixed edges 0 to 0.2, 0.2 to 0.4, 0.4 to 0.6, 0.6 to 0.8, and 0.8 and above. First match
  wins, in this order, after the gate. Estimator: within bin b and year y, the bias is the mean
  over station-months of each station-month's bin mean, and a station-month with no rows in bin b
  drops out of that bin. D_p = sum over bins of w_b times (bias in 2025 minus bias in 2024), where
  w_b is the pooled 2024 and 2025 share of rows in bin b. The gate ratio is the ratio of the
  bin-reweighted means of ENS and CAMS, and every bootstrap resample repeats all of this. The raw
  D_p and the raw gate use the same estimator with one bin. (d1) `a product moved against the
  hypothesised direction; cannot attribute (possible station drift)`: the interval of D_ENS lies
  above zero with a point estimate of at least F, or the interval of D_CAMS lies below zero with a
  point estimate of at most minus F. (d2) `arithmetic check failed`: D_ENS minus D_CAMS differs by more than 0.01 W/m2 from the change
  in the bin-reweighted mean of (ENS minus CAMS) on the same rows. (d2) is tested first, every
  time, and if it fires the code is debugged before any verdict is reported. The gate's fall in
  percent is printed beside (D_CAMS minus D_ENS) as a percentage of the pooled matched station
  mean, and decides nothing. F is printed to 0.1 W/m2. (a) `ENS changed`: the interval of D_ENS lies below zero, D_ENS is beyond the floor,
  and the signed point estimate of D_CAMS is below F. (b) `CAMS changed`: the interval of D_CAMS
  lies above zero, D_CAMS is beyond the floor, and the signed point estimate of D_ENS is above
  minus F. (c) `both changed`: both intervals exclude zero on the needed side and both are beyond
  the floor. (e) `cannot say`: everything else. SARAH-3 and ERA5 enter only the controls below,
  not the verdicts. Two overrides apply to a regime-adjusted verdict of (a), (b), or (c) only: the verdict
  becomes `cannot say` when removing any one station gives a different verdict
  (leave-one-station-out), or when the raw verdict is anything else, a raw gate failure
  included. A gate failure and (d1) are otherwise reported as they stand. Station drift check: a station is flagged when ERA5, SARAH-3,
  CAMS, and ENS all have a station-level regime-adjusted D_p of the same sign and magnitude above
  the network-wide F. When 1 or 2 stations are flagged, the verdict is the one from the rule rerun
  with those stations dropped, including a fresh leave-one-station-out and a fresh raw-versus-adjusted comparison, and the verdict with all
  stations is reported beside it. When 3 or more are flagged, which takes precedence over every verdict except (d2), the verdict is `cannot say: possible
  network-wide station drift`. D_p minus D_ERA5 is reported
  as a sensitivity. The 2026
  part runs the same rule for 2026 against 2025 if a free ground truth is found. If none is, the 2026 part reports the changes of ENS and CAMS against SARAH-3 and ERA5 only, with verdicts limited to `consistent with an ENS change` or `consistent with a CAMS change or shared-sensor drift`, never `ENS changed`. ERA5
  and SARAH-3 are the 2026 references. SARAH-3 and CAMS share the Meteosat SEVIRI sensor, so a
  move of ENS against SARAH-3 is either an ENS change or a shared-sensor drift, and the verdict
  says so; SARAH-3 can detect only a CAMS-only algorithm change, as a move of CAMS against SARAH-3.
  ERA5 is the sensor-independent reference, with the caveat of the weather year. The page lists
  the licensed products that would settle 2026 (full MIDAS under the CEDA licence and Met Office
  commercial data). The CAMS version of the new fetch is recorded, and 2 or 3 stored farm points are
  refetched to confirm that the new fetch agrees with the stored CAMS; the hour-end label is checked
  with a lag scan against MIDAS; CAMS hours with reliability below 1 are kept in the primary run and
  dropped in a sensitivity.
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
