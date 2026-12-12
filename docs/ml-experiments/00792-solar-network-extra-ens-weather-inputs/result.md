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
  cloud cover, mean and spread across the 51 members) lowers the autumn mean absolute error of
  the median (September and October pooled) by 0.1 to 0.6 points of capacity relative to C0, and
  the all-month mean absolute error by 0.0 to 0.3. (2) Arm C2 (adds dew point mean and spread, and
  the spread of relative humidity) changes the autumn mean absolute error by -0.2 to +0.2, because
  relative humidity's mean is already an input. (3) Arm C3 (adds the 100 m wind speed mean,
  precipitation spread, the share of members with each precipitation type, mean sea-level pressure,
  and the 500 hPa height) changes it by -0.2 to +0.2. (4) Arm C4 (everything) is within 0.2 of the
  better of C1 and C2 and does not beat C1 by more than 0.2. (5) No arm removes the autumn bias:
  the autumn mean error of the median moves by under 1.5 points toward zero in every arm.
  (6) Predicted verdict: `small gain` for C1 and `not supported` for the rest.
decision_rule: >-
  Written before any fit. Rows are experiment 788's: the daylight half-hours (sun at least 5
  degrees up) of the six metered solar farms on 00 UTC runs, leads 12 to 347.5 hours, origin
  months 2025-09 to 2026-10, served monthly at refit age 0. Development block: the second autumn
  (origin months 2026-09 and 2026-10, the development month group) together with the origin
  months 2025-11 to 2026-06; confirmatory block: origin months 2026-07 and 2026-08, plus 2025-09
  and 2025-10, which no arm has seen, scored once after the development report is committed. The
  metric is the mean absolute error of the median over capacity, in points of capacity (MAE, lower
  is better), the quantity of the family's evaluation protocol, with the daylight CRPS, the q01,
  q95, and q99 pinball losses, and the pooled mean error as descriptive checks. Contrasts: for each
  of C1, C2, C3, and C4, the MAE minus C0's (3 per arm x 2 months groups, autumn and all months),
  so 8 deciding intervals, two-sided at 99.375% (1 - 0.05/8); 20,000 resamples of 7-day blocks of
  origins within each origin month, paired on run and valid time, seeds 300 to 305. An arm gains in
  a block when the upper end of its interval is below zero and its harm guard passes (upper end of
  the CRPS contrast below +0.02, of q01 below +0.05, of the upper-tail loss below +0.05, and the
  share above q99 at least 0.5%). Verdict for the best arm, first match: (a) a control fails
  (reproduction of experiment 788's R within 0.05 points on the shared rows by the C0 arm's refit,
  look-ahead assertion, or fewer than 3 non-empty blocks in a month): `inconclusive`; (b) the best
  arm gains in autumn and in all months in the development block and gains again in the
  confirmatory block: `supported`; (c) it gains in the development autumn only or its confirmatory
  interval includes zero: `partly supported`; (d) its interval excludes zero but the gain is under
  0.05 points: `small gain`; (e) otherwise `not supported`. The smallest gain worth porting is 0.05
  points of MAE for C1 (one more ENS column the production table already holds), and 0.10 for
  every arm that adds more than three columns, because production would carry the extra reads.
  No arm or threshold changes after the first score of a block; later changes are post hoc.
benchmark: >-
  Arm C0 (the current 18 inputs, refitted under this experiment's own training rows), experiment
  788's stored reference R, and a month-by-half-hour climatology on the same rows.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  The mean absolute error of the median over stored effective capacity (points of capacity), the
  daylight CRPS, the q01, q05, q95, and q99 pinball losses, and the pooled mean error by origin
  month.
---

# Planned: more ENS weather inputs for the solar network

Plan only; no fit has run.

## What the network reads now

The 18 inputs (experiment 666's `INPUTS`): the ensemble mean and spread of shortwave irradiance
(`ghi_mean`, `ghi_sd`), 2 m temperature (`temp_mean`, `temp_sd`), and 10 m wind speed
(`wind_mean`, `wind_sd`); the ensemble means of relative humidity, longwave, precipitation, and
surface pressure; the physics-lite power (`pl_mean`, `pl_sd`); the cell temperature (`cell_mean`,
`cell_sd`); the sun's elevation and the sine and cosine of its azimuth; and the lead in hours. The
shortwave, temperature, and wind enter through production's half-hourly upsampler (experiment 745's
arm PM).

## Which brief variables the production ENS table holds

The production ENS table (`data/NWP`, 0.25 degrees, 51 members) holds 10 m and 100 m wind
components, 2 m temperature and dew point, surface and mean sea-level pressure, 500 hPa
geopotential height, shortwave and longwave radiation, precipitation, total cloud cover, and a
categorical precipitation type. It holds **no low, medium, or high cloud cover and no snowfall**,
so production cannot read them at forecast time and the experiment does not test them (ERA5
has them; a production ENS request for them is a separate decision). Wind and precipitation are
already inputs.

## Arms (all with the same rows, refit cadence, and seeds)

- **C0.** The 18 current inputs.
- **C1, cloud.** C0 plus total cloud cover, ensemble mean and spread (2 columns).
- **C2, humidity.** C0 plus dew point mean and spread, and the spread of relative humidity (3).
- **C3, other.** C0 plus the 100 m wind speed mean, precipitation spread, the shares of members
  with rain, snow, and other precipitation types, mean sea-level pressure, and the 500 hPa height
  (6).
- **C4, all.** C0 plus every column of C1, C2, and C3 (11).

## Open design question: total cloud cover is missing from 2024-04 to 2025-10

The ENS table has total cloud cover from 2020-10-15 to 2024-03, then none for 19 months, then it
again from 2025-11. Experiment 745's inputs start 2024-04-01, so C1 and C4 would train on rows
without the variable. The plan proposes this default, and the plan reviewer is asked to choose
between it and the alternatives.

- **Proposed default.** All five arms, including C0, train on the same rows: runs with total cloud
  cover present, namely 2020-10-15 to 2024-03-31 and 2025-11-01 onwards, so that the arms differ
  only in their columns. This needs experiment 745's arm PM input builder rerun for 2020-10-15 to
  2024-03-31 (its own new files; no earlier file is edited), and farm power from 2020 (five of the
  six farms have it; the sixth starts in mid-2024). It makes the network's first refits (2025-09 to
  2025-11) train on three-year-old forecasts only, which is the cost of the design.
- **Alternative 1.** Missing-value indicator: fill the gap rows with the arm's training mean and
  add a presence flag. It keeps the 2024-04 start but leaves no cloud rows before 2025-11 and no
  year-one autumn score for C1 and C4.
- **Alternative 2.** Score C1 and C4 only from the origin months after 2026-03, with training
  limited to rows with the variable. It shortens training to under 5 months.

## Compute

Five arms, 14 refits, 6 seeds (300 to 305), 420 fits. At the default design the training rows are
about 2.5 times experiment 782's, so a fit takes about 70 seconds and the plan expects 8 GPU-process-hours
(stop line 12), after the manager grants a GPU slot; cores 16 to 23, 16 GB cap, one-thread BLAS.
The input rebuild is CPU only (about 2 to 4 hours on 8 cores by the timing of experiment 745's
build). Origin-time rule: every added column comes from the same run that the half-hour's row
belongs to, with no stamp after the origin, and a test asserts it per column.

## Checks, data bugs, and anonymisation

The look-ahead test and the C0 reproduction control are as in experiment 791. The write-up lists
every input bug found (including the 19-month cloud cover gap), how it was found, and how it was
handled, and shows the farms only as shuffled labels, counts, and ranges, with no calendar dates on
a generator axis.
