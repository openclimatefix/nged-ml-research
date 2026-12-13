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
status: finished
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
verdict: partly supported
best_arm: >-
  C1 (the 18 current inputs plus total cloud cover mean and spread and a presence flag): autumn
  mean absolute error 14.65 against 15.87 for C0, but its permuted-cloud placebo C1p gains as much.
headline: >-
  C1 minus C0 in the development autumn: -1.22 points of capacity (99.375% interval -2.14 to
  -0.20). The placebo C1p gains -1.31 (-2.29 to -0.28), and in the confirmatory month C1 is -0.23
  (95% interval -0.46 to +0.12).
lessons: >-
  The registered rule gives `partly supported`, but the cloud values add nothing: C1 is worse than
  its placebo over all development months (+0.20, 0.09 to 0.30). The gain in autumn comes with
  the presence flag, which also removes much of the autumn under-forecast (mean error -8.56 for C0,
  -3.21 for C1, -2.81 for C1p), so the flag appears to act as a marker of recent runs. Humidity
  (C2) had no detectable effect, and the wind, precipitation, and pressure columns (C3) and all 14 extras
  (C4) gained in autumn only.
take_home_message: >-
  Adding more of the ensemble's weather columns, such as cloud cover or humidity, did not improve
  the solar forecast in a way that carries over: the autumn gain came with a flag that marks
  whether a run has cloud cover, and a placebo that scrambled the cloud values gained as much.
  Cloud cover itself showed no detectable gain. The flag also cut the autumn under-forecast, which
  suggests it stands in for how recent the run is.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Do not add the ENS cloud cover, humidity, or other extra columns to the solar network for
    skill, because the permuted-cloud placebo gained as much as cloud cover (C1 against C1p).
  - >-
    Include a placebo that keeps the presence flag whenever an experiment adds a column that is
    missing for part of the history, because a flag can proxy for recency (C1p).
  - >-
    Test whether a recency marker, not a weather column, reduces the solar autumn under-forecast
    (mean error -8.56 for C0 against -2.81 for C1p).
  - >-
    Score a confirmatory block of one month only as a check against harm, because one month's
    intervals are as wide as the gains it tests (confirmatory block).
---

**Adding cloud cover, humidity, and other ENS columns to the solar neural network gave no gain that
carries over, because a placebo that scrambled the cloud values gained as much as cloud cover.** We
asked whether the solar neural network, which forecasts the power of six metered solar farms,
forecasts better when it reads more of the weather columns that production's ensemble forecast (ENS,
from the European Centre for Medium-Range Weather Forecasts) already holds. We refitted the network
with six input sets (the 18 current inputs and five sets that add columns), using forecasts issued
from March to October 2026 (the development block), and scored one further month, November 2026,
once (the confirmatory block). In September and October 2026 (the autumn), adding cloud cover
lowered the median forecast's error by 1.2 points of capacity, but the placebo lowered it by 1.3.
The cloud values are therefore not what helped.

## Verdict: partly supported

**The registered rule gives `partly supported`, and it overstates the result.** The best arm, C1,
gained in the development autumn and not over all eight development months, and its confirmatory
interval includes zero. The rule counts that as partly supported. The placebo shows that the gain
does not come from cloud cover.

- **Arms.** Each arm adds columns to the 18 inputs the network reads now (C0). C1 adds total cloud
  cover (mean and spread) and a flag marking runs that hold cloud cover. C2 adds dew point and the
  spread of relative humidity. C3 adds the 100 m wind speed, the spread and the member shares of
  precipitation types, mean sea-level pressure, and the 500 hPa height. C4 adds all 14 columns. C1p
  is C1 with its cloud values permuted among the rows that hold cloud cover, which keeps the flag.
- **Metric.** Error is the mean absolute error of the median, in points of capacity (power over the
  farm's stored effective capacity, times 100); negative differences favour the arm with the extra
  inputs. Intervals resample 7-day blocks within each month, with the same draws for every arm.
- **Development autumn.** C1 -1.22 (99.375% interval -2.14 to -0.20), C3 -0.42 (-0.75 to -0.10),
  C4 -0.87 (-1.67 to -0.09), C2 +0.01 (-0.17 to +0.18), and the placebo C1p -1.31 (-2.29 to -0.28).
- **All eight development months.** C1 -0.15 (-0.54 to +0.26), C2 -0.02 (-0.11 to +0.07), C3 +0.08
  (-0.19 to +0.33), C4 +0.30 (-0.16 to +0.78), C1p -0.34 (-0.73 to +0.07). C1 minus C1p is +0.20
  (+0.09 to +0.30), so cloud values made the all-months error worse than the placebo's.
- **Confirmatory month (95% intervals).** C1 -0.23 (-0.46 to +0.12), C2 -0.14 (-0.31 to +0.01), C3
  +0.25 (+0.06 to +0.44, a harm), C4 -0.10 (-0.28 to +0.06), C1p -0.26 (-0.51 to +0.08). C1 fails
  its harm guard on the CRPS interval's upper end (+0.08 against a limit of +0.02).
- **Caveat.** The development block holds 8 months of one year, the confirmatory block
  holds 27 origin days, and C0's six seeds range from 14.15 to 14.53 in mean absolute error over
  all months.

## Figures

![Change in the median's error against C0, with intervals, for three blocks.](gain-over-c0.svg)

![Mean error of the median by development month for four input sets.](error-by-month.svg)

## Checks

- **C1 and C1p raise the median in every development month, not only in autumn.** The autumn mean
  error of the median is -8.56 for C0, -3.21 for C1, -2.81 for C1p, and -4.67 for C4. Over all
  development months, C1 minus C0 is +2.64 (+2.02 to +3.15) and C1p minus C0 is +2.76 (+2.14 to
  +3.27), and in months 5 and 6 C1's mean error is +5.4 against -1.9 and -2.0 for C0. The share of
  rows above the q99 quantile is 1.9% for C0, 2.4% for C1, and 3.3% for C4. This is a level shift of
  the median, so the autumn gain may come from the shift and not from a better forecast. A suggested
  reading is that the presence flag, which is 1 only for runs from 2025-11-21 on, stands in for how
  recent the run is, but no arm isolates the flag, and the constant fill of the cloud columns
  carries the same pattern.
- **Median minus mean.** The seed-averaged median minus mean forecast ranges from -19.3 to +20.9
  points across arms in the development block and from -12.8 to +12.4 in the confirmatory block.
  Its sign and size per farm are not computed.
- **Quantile-score contrasts.** The CRPS contrast agrees in sign with the mean absolute error
  contrast for C1 in the development autumn (-0.52) and in the confirmatory month (-0.11).
- **Controls.** C0's inputs equal experiment 745's arm PM inputs (worst relative difference 0.0 over
  335,361 rows), the look-ahead test passed for 32 columns, and the placebo changed 99.6% of the
  permuted cloud values.
- **Audit triggers.** Triggers 1, 2, 3, and 5 fire and trigger 4 is not computed, so an audit is
  required before merge.
    - Trigger 1 and trigger 5: the placebo C1p, a control that should change nothing, moves the
      score as much as C1 does, which is more than the paired interval's half-width.
    - Trigger 2: predictions 1, 3, 4, 5, and 6 are contradicted. The recency explanation is a
      suggestion that no arm tested.
    - Trigger 3: for C4 in the confirmatory month, the mean absolute error (-0.10) and the CRPS
      (+0.01) point in different directions.
    - Trigger 4: leave-one-farm-out is not computed. An Opus audit passed (see the next bullet), and
      a post hoc check of the ENS inputs follows in its own section after this list.
- **Opus audit: pass.** An Opus agent re-derived every contrast from the stored predictions with its
  own scorer and bootstrap (the intervals match to within 0.02 points), confirmed the verdict
  mapping, confirmed that the confirmatory month was scored once, 29 seconds after the development
  report was committed, and found both charts anonymised. It also found that prediction (6), no arm
  moving the autumn mean error by more than 1.5 points toward zero, failed: C1 moved it by 5.3
  points.
- **How the flag works (audit finding).** The flag depends only on the run date (0 before
  2025-11-21, 1 from then on), and every scored row has it at 1. C0 can learn autumn only from 2024
  and 2025 runs (221,886 September and October rows, all with the flag at 0). The ratio of measured
  power to the physics-lite power input rose each autumn: 1.08 and 1.23 (September and October of
  year 0), 1.25 and 1.27 (year 1), and 1.31 and 1.63 (year 2), and year 2 is the highest at all six
  farms. C2, which has no flag, leaves the autumn error unchanged (-8.57), C3, with the
  precipitation-type flag only, reaches -7.30, and C4, with both flags, reaches -4.67. Either the
  farms' output rose relative to their stored capacity, or the ENS irradiance changed, and this
  audit cannot separate the two.
- **The mean error contrast.** In the confirmatory month the mean error of C1 minus C0 is +1.10
  (+0.05 to +1.96), so C1 moves the median up by about 1 point there.

## Post hoc: the ENS inputs show no step change on the day cloud cover begins

**This section is post hoc; it was not registered.** A read-only check compared the ENS inputs of
the six farms with CAMS and ERA5 at the same valid times, by month from April 2024 to October 2026,
pooled over the farms (daylight half-hours, 00 UTC runs, leads 12 to 347.5 hours).

- **No step at the first run with cloud cover (2025-11-21).** The jump in the ENS-to-CAMS
  irradiance ratio, the irradiance spread, the temperature difference, and the temperature spread
  across that date lies between the 1st and 65th percentile of the same jump on other dates.
- **The date is not a model change.** The
  [ECMWF forum](https://forum.ecmwf.int/t/new-parameters-coming-to-ecmwf-open-data/14218) says
  ECMWF added total cloud cover to its open data on 20 November 2025, and the
  [Dynamical dataset page](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/)
  says the variable is NaN for runs from 2024-04-01 to 2025-11-20.
- **Two forecast-model cycles fall in the range.** The [ECMWF list of
  changes](https://confluence.ecmwf.int/display/FCST/Changes+to+the+forecasting+system) gives cycle
  49r1 on 12 November 2024 and cycle 50r1 on 12 May 2026. The jumps at 50r1 are typical (50th to
  87th percentile). At 49r1 the ratio dropped at the 97th to 99th percentile, and it was back at
  1.09 to 1.29 from December 2024 to February 2025. We found no ECMWF statement that either cycle
  changed surface solar radiation or 2 m temperature output.
- **The change is gradual.** The ENS-to-CAMS irradiance ratio for April to October was 1.088 in
  2024, 1.040 in 2025, and 1.009 in 2026, and for September and October it was 1.13, 1.06, and 1.01.
  In autumn 2026 CAMS irradiance rose 8% over 2025 while ENS rose 4%. These shifts are one to two
  month-to-month standard deviations, and swings that large occur in other months with no model
  change.
- **Experiment 790 agrees.** [Experiment 790 (solar autumn data glitch and ENS model
  change)](../00790-solar-autumn-data-glitch-and-ens-model-change/result.md) found no step in the
  ensemble irradiance at cycle 50r1 either.
- **Reading.** The data favours weather variation or a slow drift between ENS and CAMS over a model
  change, and cannot rule out a drift in CAMS itself. A network trained on years when ENS overstated
  autumn irradiance may learn to scale it down, which would fit a 2026 under-forecast.

## Data problems and how each was handled

- **Total cloud cover is absent from runs of 2024-04-01 to 2025-11-20.** Found when the first refits
  had no cloud cover rows. The development block starts at the 2026-03 refit, the fill uses the mean
  over the rows that hold cloud cover, and a fit raises when fewer than 5,000 rows hold a column.
- **The precipitation type is absent before 2024-11-13.** Handled the same way, with a presence
  flag.
- **`actual` differs between experiment 666's stored table and the current power table.** One farm's
  28,741 half-hours and 143 to 297 newly observed half-hours per farm differ. Training reads 666's
  value where it holds one, to match experiments 745 and 782, and scoring reads the current power.
- **The cloud-cover share of fit rows is small at the first refits** (about 3% at 2026-03 and 6% at
  2026-04), so C1's early refits rest on few cloud rows.

## Method

### What the network reads now

The 18 inputs (experiment 666's `INPUTS`): the ensemble mean and spread of shortwave irradiance
(`ghi_mean`, `ghi_sd`), 2 m temperature (`temp_mean`, `temp_sd`), and 10 m wind speed
(`wind_mean`, `wind_sd`); the ensemble means of relative humidity, longwave, precipitation, and
surface pressure; the physics-lite power (`pl_mean`, `pl_sd`); the cell temperature (`cell_mean`,
`cell_sd`); the sun's elevation and the sine and cosine of its azimuth; and the lead in hours. The
weather enters through production's half-hourly upsampler (experiment 745's arm PM).

### Which weather columns the production ENS table holds

The production ENS table (`data/NWP`, 0.25 degrees, 51 members) holds 10 m and 100 m wind
components, 2 m temperature and dew point, surface and mean sea-level pressure, 500 hPa geopotential
height, shortwave and longwave radiation, precipitation, total cloud cover, and a categorical
precipitation type. It holds **no low, medium, or high cloud cover and no snowfall**, so production
cannot read them at forecast time and the experiment does not test them. Total cloud cover is absent
from runs 2024-04-01 to 2025-11-20 (the multi-year history before 2024-04-01 holds it and is not
used) and present from 2025-11-21; the precipitation type is null for runs 2024-04-01 to 2024-11-12.
The other candidate columns have no gaps.

### The six arms

- **C0.** The 18 current inputs.
- **C1, cloud.** C0 plus total cloud cover, ensemble mean and spread (2 columns), and a flag that
  is 1 where the run has cloud cover.
- **C2, humidity.** C0 plus dew point mean and spread, and the spread of relative humidity (3).
- **C3, other.** C0 plus the 100 m wind speed mean, precipitation spread, the shares of members with
  rain, snow, and other precipitation types, mean sea-level pressure, and the 500 hPa height (7,
  with a precipitation-type presence flag, 8).
- **C4, all.** C0 plus every column of C1, C2, and C3 (14, with both flags).
- **C1p, placebo.** C1 with its cloud cover columns permuted within each farm, day band, and
  half-hour of the day among the rows that hold cloud cover, so it keeps each farm's seasonal and
  daily cloud pattern while breaking the link to the weather of the run (the real and shuffled cloud
  cover correlate at 0.09). Half the shuffled values come from later runs; they are forecasts with
  no power attached, so they leak no outcome. It controls for the
  extra columns.

### How the gap is handled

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

### Compute and training regime

- **Training.** Each fit is experiment 745's mixture-density network (two hidden layers of 64 units,
  3 Gaussian components, 11 quantiles) with 782's regime: AdamW, 20 epochs, a 61-day stopping
  window, and a 1-day gap before each monthly refit.
- **Fits.** Six arms, 9 refits, and 6 seeds (300 to 305) are 324 fits of 22 to 37 seconds each. They
  took 8,478 seconds (2.4 GPU-process-hours, against a stop line of 6), on a GPU shared with
  another experiment.
- **Origin-time rule.** Every added column comes from the half-hour's own 00 UTC run. A test asserts
  it per column, and the extra columns pass through production's half-hourly upsampler.
- **Measurement.** Scored rows are the daylight half-hours at the six farms on 00 UTC runs at leads
  12 to 347.5 hours, 445,167 rows in the development block and 26,173 in the confirmatory block.

## What a production version would need

**Nothing here is worth porting.** Every added column is in the production ENS table, but no arm
shows a gain that survives its placebo. A follow-up should test the recency marker without a
weather column.

## Files

- `ml-experiments/00792-solar-network-extra-ens-weather-inputs/e00792_common.py`: paths and the
  arm column lists.
- `e00792_inputs.py`: builds the per-farm input tables; `e00792_checks.py` runs the controls.
- `e00792_solar_fit.py`: fits each arm, refit, and seed; `e00792_phases.sh` runs the chain.
- `e00792_score.py`: scores the development and confirmatory blocks and writes the verdict;
  `post/e00792_charts.py` draws the figures.
- Data (never committed): `data/ml-experiments/00792-solar-network-extra-ens-weather-inputs/`
  holds `inputs/`, `fits/`, `models/`, `scores/facts_dev.json`, `scores/facts_confirm.json`,
  `checks.json`, and `time_log.csv`. Experiment 745's (solar network input files) arm PM tables
  and experiment 666's (solar power inputs) stored table are read, not written.

## Development report, written before the confirmatory block was scored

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
  about 0.4 are within a seed-to-seed range (C1's seeds range from 14.29 to 15.13).
- **Verdict if the confirmatory block shows no gain: `partly supported`** (the registered mapping),
  which the placebo makes a weak reading.
