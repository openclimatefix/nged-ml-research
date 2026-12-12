---
id: "00792"
slug: solar-network-extra-ens-weather-inputs
title: >-
  Does giving the solar neural network more ENS weather variables (cloud cover, humidity and dew
  point, and the rest of the production ENS table) lower its error, in autumn and in every month?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: planned
kind: other
date: 2026-12-12
size: >-
  Anything else, full tier. (1) Stores private Parquet input tables (extra ENS columns at the six
  metered solar farms), quantile tables per refit and seed, network state files, and per-epoch
  loss histories in the data folder only. (2) More than one design would test the hypothesis; the
  plan names the open design question (how to train when total cloud cover is missing from the
  ENS table from 2024-04 to 2025-10) and asks the plan reviewer to pick. (3) Spans code from
  experiments 666, 742, 745, 782, and 788. (4) Touches no serving path, no degradation rule, and no
  production package. (5) Changes no contract. Reviews: a fresh Opus review of this plan, the full
  tier (markers `code_review`, `smoke_review`, `fixed_code_review`, each by a fresh Opus agent),
  an Opus review of the write-up against the printed report, and a Sonnet prose review.
hypothesis: >-
  ENS forecasts do not use their own cloud knowledge well in their irradiance forecast, so a solar
  network that also reads ENS cloud cover, humidity, and dew point forecasts a lower error than a
  network that reads only irradiance, temperature, wind, and the four extras it reads now. The
  gain is largest in autumn months.
prediction: >-
  Written before any fit. Control C0 is the network's current 18 inputs. (1) Arm C1 (adds total
  cloud cover mean and spread across the 51 members, with a presence flag) lowers the autumn mean
  absolute error of the median (origin months 2026-09 and 2026-10 pooled) by 0.0 to 0.4 points of
  capacity relative to C0, and the all-month mean absolute error by 0.0 to 0.2. (2) Arm C2 (adds
  dew point mean and spread, and the spread of relative humidity) changes both by -0.2 to +0.2,
  because the mean of relative humidity is already an input. (3) Arm C3 (adds the 100 m wind speed
  mean, precipitation spread, the shares of members with rain, snow, and other precipitation
  types with a presence flag, mean sea-level pressure, and the 500 hPa height) changes both by -0.2
  to +0.2. (4) Arm C4 (all columns) is within 0.2 of the better of C1 and C2. (5) The placebo C1p
  (C1 with the cloud cover columns permuted across runs) changes both by -0.1 to +0.1. (6) No arm
  moves the autumn mean error of the median by more than 1.5 points toward zero. (7) Predicted
  verdict: `partly supported` for C1 (a gain in the development autumn that the one confirmatory
  month does not confirm), `not supported` for the rest. Cloud cover has been in the ENS table for
  only 12 of the 31 months of training history, so the evidence for C1, C3, and C4 is thin.
decision_rule: >-
  Written before any fit. Rows are experiment 788's, extended: the daylight half-hours (sun at
  least 5 degrees up) of the six metered solar farms on 00 UTC runs, leads 12 to 347.5 hours, served
  monthly at refit age 0. Cloud cover is absent from the ENS table for runs from 2024-04-01 to
  2025-11-20, so no arm with cloud cover can forecast an origin before 2025-11-21; every arm is
  therefore scored on origin months 2026-03 to 2026-10 (the development block, 8 months, which
  holds the second autumn, origin months 2026-09 and 2026-10) and on origins 2026-11-01 to
  2026-11-27 (the confirmatory block, whose 14-day horizons are observed to 2026-12-11; no earlier
  experiment scored them, and every arm is scored on them once, after the development report is
  committed). One year of autumn exists, so the experiment cannot test the first autumn. The metric
  is the mean absolute error of the median over stored effective capacity (MAE, points of
  capacity, lower is better), with the daylight CRPS, the q01, q05, q95, and q99 pinball losses,
  and the pooled mean error as descriptive checks. Contrasts: for each of C1, C2, C3, and C4, the
  MAE minus C0's on the development autumn and on all development months, 8 deciding intervals,
  two-sided at 99.375% (1 - 0.05/8); 20,000 resamples of 7-day blocks of origins within each origin
  month, paired on run and valid time. The confirmatory family is separate: the best arm minus C0
  on the confirmatory block, at 95%. The best arm is the arm with the lowest development all-month
  MAE among arms that gain. An arm gains in a block when the upper end of its interval is below
  zero, its gain is at least its own porting bar (0.05 points of MAE for an arm that adds up to
  three columns, 0.10 for an arm that adds more, because production would carry the extra reads),
  and its harm guard passes (upper end of the CRPS contrast below +0.02, of q01 below +0.05, of the
  upper-tail loss below +0.05, and the share above q99 at least 0.5%). Verdict for the best arm,
  first match: (a) a control fails (C0's inputs reproduce experiment 745's arm PM inputs and the
  stored `actual` of experiment 666 on the overlap; the look-ahead assertion per added column; or
  fewer than 3 non-empty blocks in a month): `inconclusive`; (b) the best arm gains on autumn and
  on all development months and gains on the confirmatory block: `supported`; (c) it gains on
  the development autumn or on all development months, but (b) does not hold, and its confirmatory
  interval shows no harm: the interval includes zero, or it shows a gain that misses its porting
  bar or its harm guard: `partly supported`; a confirmatory interval wholly above
  zero gives `not supported`; (d) its development interval excludes zero but its gain is under its
  bar:
  `small gain`; (e) otherwise `not supported`. The placebo C1p and the seed spread of C0 explain
  the result and decide nothing: a gain of C1 no larger than C1p's is not a cloud cover gain. No arm
  or threshold changes after the first score of a block; later changes are post hoc.
benchmark: >-
  Arm C0 (the current 18 inputs, refitted with this experiment's seeds), experiment 788's stored
  reference R (20 seeds, shown beside C0 for the rows they share), and a month-by-half-hour
  climatology on the same rows.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  The mean absolute error of the median over stored effective capacity (points of capacity), the
  daylight CRPS, the q01, q05, q95, and q99 pinball losses, and the pooled mean error by origin
  month.
---

## Planned: more ENS weather inputs for the solar network

Plan only; no fit has run. The first plan review (Opus) found three blockers (the cloud cover and
precipitation-type gaps, and a reproduction control that could not pass), fixed below. The code
review then found that refits before 2026-03 hold no cloud cover in their fit rows, so the
development block starts at 2026-03 (8 months).

## What the network reads now

The 18 inputs (experiment 666's `INPUTS`): the ensemble mean and spread of shortwave irradiance
(`ghi_mean`, `ghi_sd`), 2 m temperature (`temp_mean`, `temp_sd`), and 10 m wind speed
(`wind_mean`, `wind_sd`); the ensemble means of relative humidity, longwave, precipitation, and
surface pressure; the physics-lite power (`pl_mean`, `pl_sd`); the cell temperature (`cell_mean`,
`cell_sd`); the sun's elevation and the sine and cosine of its azimuth; and the lead in hours. The
weather enters through production's half-hourly upsampler (experiment 745's arm PM).

## Which brief variables the production ENS table holds

The production ENS table (`data/NWP`, 0.25 degrees, 51 members) holds 10 m and 100 m wind
components, 2 m temperature and dew point, surface and mean sea-level pressure, 500 hPa
geopotential height, shortwave and longwave radiation, precipitation, total cloud cover, and a
categorical precipitation type. It holds **no low, medium, or high cloud cover and no snowfall**,
so production cannot read them at forecast time and the experiment does not test them. Total cloud
cover is absent from runs 2024-04-01 to 2025-11-20 and present before and after; the precipitation
type is null for runs 2024-04-01 to 2024-11-12. The other candidate columns have no gaps.

## Arms (the same rows, refit cadence, and seeds)

- **C0.** The 18 current inputs.
- **C1, cloud.** C0 plus total cloud cover, ensemble mean and spread (2 columns), and a flag that
  is 1 where the run has cloud cover.
- **C2, humidity.** C0 plus dew point mean and spread, and the spread of relative humidity (3).
- **C3, other.** C0 plus the 100 m wind speed mean, precipitation spread, the shares of members with
  rain, snow, and other precipitation types, mean sea-level pressure, and the 500 hPa height (7,
  with a precipitation-type presence flag, 8).
- **C4, all.** C0 plus every column of C1, C2, and C3 (14, with both flags).
- **C1p, placebo.** C1 with its cloud cover columns permuted across runs, which controls for the
  extra columns.

## How the gap is handled

Every arm trains on the same rows of experiment 745's span (init times from 2024-04-01), and the
missing cloud cover or precipitation type is filled with the training mean and marked by the
presence flag, so the arms differ only in their columns. Refits and scored origins start where the
variable exists: refit months 2026-03 to 2026-11 (9 refits), so that arm C1 learns cloud cover from
the 2025-11-21 runs on. A refit trains on runs at least a day before it, and the 61 days before
that cut stop the fit, so the first refit whose fit rows hold cloud cover in volume is 2026-03
(about 3% of its fit rows, rising to about 6% at 2026-04); the refits of 2025-12 to 2026-02 would
train the cloud cover arms
on fewer than 1% of their rows and are not run. A column's mean and spread are taken over the fit
rows that hold it, and a fit raises when fewer than 5,000 fit rows hold a column. This keeps
production's own history, because production's ENS table has the same
gap. The multi-year history of 2020 to 2024, which holds cloud cover, is not used (it would need
a 2020 to 2024 input build and refits on older ECMWF cycles); the write-up names it as the follow-up
if the cloud cover arm shows a gain.

## Compute

Six arms, 9 refits, 6 seeds (300 to 305), 324 fits at about 30 seconds each, about 2.7
GPU-process-hours (stop line 6), cores 16 to 23, 16 GB cap, one-thread BLAS, after the manager
grants
a GPU slot. The input build is CPU only (experiment 745's build took 10 minutes for 31 months). The
build passes the extra native columns through production's `_upsample_nwp_to_half_hourly`, which
interpolates continuous columns and forward-fills the precipitation type per member; the member
shares are taken after the upsampling. Origin-time rule: every added column comes from the
half-hour's own 00 UTC run, and a test asserts it per column.

## Porting to production

Every added column is in the production ENS table, so production can read it at forecast time.
Porting needs the columns added to the production solar network's input list, and the training
rows with cloud cover absent (the gap) filled and flagged as here. The write-up says what each arm
needs.

## Checks, data bugs, and anonymisation

The look-ahead test and C0's identity check against experiment 745's PM files are the controls. The
write-up lists every input bug found (the cloud cover and precipitation-type gaps already), how it
was found, and how it was handled, and shows the farms only as shuffled labels, counts, and
ranges, with no calendar dates on a generator axis.

## Interim development report (before the confirmatory block)

**Interim, scored on the development block only.** The development block is origin months March to
October 2026, 445,167 scored rows at six farms. Intervals are at 99.375% (eight deciding contrasts).
Mean absolute error of the median, in points of capacity, is the deciding metric. Negative
differences favour the arm with the extra inputs.

| Contrast (arm minus C0) | Autumn (September and October) | All eight months |
|---|---|---|
| C1, cloud cover | -1.22 (-2.14 to -0.20) | -0.15 (-0.54 to 0.26) |
| C2, humidity | +0.01 (-0.17 to 0.18) | -0.02 (-0.11 to 0.07) |
| C3, wind, precipitation, pressure | -0.42 (-0.75 to -0.10) | +0.08 (-0.19 to 0.33) |
| C4, all 14 extras | -0.87 (-1.67 to -0.09) | +0.30 (-0.16 to 0.78) |
| C1p, cloud cover permuted (placebo) | -1.31 (-2.29 to -0.28) | -0.34 (-0.73 to 0.07) |
| C1 minus C1p | +0.09 (-0.07 to 0.36) | +0.20 (0.09 to 0.30) |

- **The best arm is C1, but the permuted-cloud placebo gains as much.** C1p keeps the presence flag
  and permutes the cloud values, so the gain does not come from the cloud values. C1 is worse than
  its placebo over all months (+0.20, interval 0.09 to 0.30).
- **The presence flag appears to act as a recency marker.** The mean error of the median in
  autumn is -8.56 for C0, -3.21 for C1, and -2.81 for C1p, so the flag moves the bias.
- **The seed spread of C0 (six seeds) is 14.15 to 14.53 over all months**, so differences under
  about 0.4 are within a refit-to-refit range.
- **Verdict if the confirmatory block shows no gain: `partly supported`** (the registered mapping),
  which the placebo makes a weak reading.
