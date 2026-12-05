---
id: "00772"
slug: gsp-network-inputs-step-holding-audit
title: >-
  Does any weather-derived input of the grid supply point neural network (the ECMWF ensemble
  summaries, the ERA5 and CAMS pre-training rows, the expected-weather table at lag times, or the
  thermal-lag and solar-gain columns) hold a value flat across a 3-hour or 6-hour weather window?
theme: weather-products-and-blending
also_relevant_to:
  - retraining-and-training-history
status: finished
date: 2026-12-05
kind: other
size: >-
  Simple, a read-only audit of stored input files with no model and no fit. (1) Stored: only
  `report.txt` and `results.json` under
  data/ml-experiments/00772-gsp-network-inputs-step-holding-audit/. (2) One design: exact equality
  of neighbouring half-hours. (3) Callers: this folder's script only. (4) Serving path and
  degradation rule: not touched. CPU only, one core, under 1 hour. Reviews: one Opus review of the
  exact-equality code, and one prose review.
hypothesis: >-
  The inputs that arm R of experiment 760 reads are already smooth in time, so a refit of arm R on
  "smooth ENS summaries" would change nothing but the random seed.
prediction: >-
  Written before the audit runs. In every weather-derived column that is not constant within a day
  by design, fewer than 10% of the neighbouring half-hour pairs that are not both zero hold exactly
  equal values, in all four inputs. The ENS shortwave column shows about 65% of all pairs equal
  because of night-time zeros, and under 10% of daytime pairs.
decision_rule: >-
  Per column, the share of neighbouring half-hour pairs, with at least one value not zero, whose
  float32 values are exactly equal. A column counts as smooth below 10% and as step-held at 50% or
  more (a 3-hour hold gives 83%, a 6-hour hold gives 92%). Between 10% and 50% the column is
  reported as unresolved. Columns that are constant within a day by design (`t_min_day`,
  `t_max_day`, `t_cold_snap_days`, `cams_prev_day_mean`, `cams_prev_day_csi`) are listed and do not
  count. A positive control (the same columns, held flat over each 3-hour window) must read 70% or
  more, and a negative control (a linear ramp) must read 0%, or the audit stops. All four inputs
  smooth: the planned refit of arm R on smoothed ENS summaries is cancelled, because its premise is
  false. Any input step-held: stop and report the column names and size to the manager.
benchmark: >-
  None; the audit compares each input with its two controls.
row_set_id: not-applicable
metric: >-
  Share of neighbouring half-hour pairs with exactly equal values, and share of complete 3-hour and
  6-hour windows whose values are all equal.
verdict: partly supported
best_arm: not-applicable
headline: >-
  The ECMWF ensemble (ENS) inputs of the grid supply point neural network are smooth: among
  half-hour pairs with a nonzero value, 5.9% of shortwave pairs and under 1% of every other column's
  pairs are exactly equal, against 79% or more for the same columns held flat over 3 hours. The ERA5
  and CAMS pre-training rows of stage 1 are not smooth: 48.2% of shortwave pairs, 50.1% of longwave
  pairs, and 55.5% of precipitation pairs are equal at D1 (series 28), because each hourly value is
  repeated into the next half-hour.
lessons: >-
  Experiment 760's "64% unchanged shortwave" is night-time zeros: 64.6% of all pairs but 8.1% of
  pairs with a nonzero value. A refit of arm R on "smooth ENS summaries" would read the same inputs,
  because experiment 707's `run_summary` already applies production's `_upsample_nwp_to_half_hourly`
  to each ensemble member before the mean and spread. The step-holding that remains is a 1-hour hold
  of radiation and precipitation in the stage 1 pre-training rows, and its effect on the forecast is
  untested.
take_home_message: >-
  The weather inputs that the grid supply point neural network reads when it is scored are already
  smooth, so training it again on smoother ensemble summaries would change only the random seed. Of
  the four inputs, the one held flat is the ERA5 and CAMS pre-training data, where each hourly value
  of radiation and rain is repeated for the next half-hour. Whether that hold hurts the forecast has
  not been tested.
advice:
  - >-
    Do not refit the grid supply point neural network on "smooth ENS summaries": the summaries of
    experiments 633, 751, and 760 are already built from production's per-member half-hourly
    interpolation, and a rebuilt run matches the stored file with a largest difference of 0.0
    (Method, check 1).
  - >-
    Count only half-hour pairs with a nonzero value when testing for a held series, because the
    night-time zeros of shortwave radiation make 64.6% of all pairs equal in a smooth series
    (Results, ens_run_file).
  - >-
    Test the ERA5 and CAMS pre-training rows before claiming a neural network with smooth inputs:
    shortwave, longwave, and precipitation repeat each hourly value into the following half-hour,
    with 48% to 56% of nonzero pairs equal (Results, pretrain_matrix).
production_status: not-for-production
adopted_in: none
---

**We asked whether any weather input of experiment 760's arm R repeats one value across every
half-hour of a weather-forecast step instead of changing smoothly.** Arm R is a neural network that
forecasts power at two grid supply points, Bicker Fen 132 kV (series 28, label D1) and Walpole 132
kV (series 27, label D6). The ensemble forecast of the European Centre for Medium-Range Weather
Forecasts (ECMWF ENS) publishes a value every 3 hours to about day 6 and every 6 hours after that,
so a value that is not interpolated stays flat for 3 or 6 hours. Experiment 760 scored arm R on
extended cross-validation folds. It suspected such a hold in the ENS summaries (the mean and the
spread across ensemble members of 7 weather variables), because shortwave radiation was unchanged
between neighbouring half-hours in 64% of pairs.

**We tested the four weather-derived inputs of arm R on the stored files of both grid supply
points.** The four inputs are the ENS summaries, the pre-training rows built from ERA5 (ECMWF's
reanalysis of past weather) and CAMS (the Copernicus Atmosphere Monitoring Service's satellite-based
solar radiation), the expected-weather table, and the thermal-lag and solar-gain columns. The test
counts the share of neighbouring half-hours whose values are exactly equal. A positive control, the
ENS columns held flat over each 3-hour window, read 79% or more. A negative control, a linear ramp,
read 0%.

**The inputs that the neural network reads when scored are smooth. The ERA5 and CAMS data behind
stage 1 pre-training are held flat over 1 hour, not over 3 or 6 hours.** The neural network trains
in three stages. Stage 1 pre-trains on ERA5 and CAMS rows, and stages 2 and 3 train on the ENS
summaries. The ENS summaries, the expected-weather table built from them, and the thermal-lag and
solar-gain columns hold no value flat over 3 or 6 hours. The ERA5 and CAMS rows, and the
expected-weather table built from them, repeat each hourly value of shortwave radiation, longwave
radiation, and precipitation into the next half-hour. The verdict is "partly supported": the
prediction held for the ENS summaries, the ENS expected-weather table, and the thermal-lag and
solar-gain columns, and failed for the ERA5 and CAMS rows and the expected-weather table built from
them.

## Results

**A pair is two values 30 minutes apart in one forecast run, and counts when at least one value is
not zero.** The table shows D1 (series 28, Bicker Fen); D6 (series 27, Walpole) differs by at most
0.1 percentage points. The full table for both series is in `report.txt`.

| Input and column | Share of pairs with a nonzero value that are exactly equal | Reading |
|---|---|---|
| Control: ENS columns held flat over 3 hours | 79% in the lowest column | Held series is detected |
| Control: linear ramp | 0% | Smooth series is not flagged |
| ENS training matrix, shortwave | 5.9% | Smooth |
| ENS training matrix, longwave | 0.7% | Smooth |
| ENS training matrix, every other column | 0.0% to 0.7% | Smooth |
| ENS scoring matrix, shortwave | 5.8% | Smooth |
| ENS run file of 2026-12-04, shortwave, both series | 8.1% of nonzero pairs, 64.6% of all pairs | Smooth; the 64% is night-time zeros |
| ERA5 and CAMS pre-training rows, shortwave | 48.2% | Held over 1 hour |
| ERA5 and CAMS pre-training rows, longwave | 50.1% | Held over 1 hour |
| ERA5 and CAMS pre-training rows, precipitation | 55.5% | Held over 1 hour |
| ERA5 and CAMS pre-training rows, temperature, dew point, pressure, and wind speed | 0.0% to 0.7% | Smooth |
| Expected-weather table from ENS | 12.6% for shortwave, under 1% elsewhere | Smooth (see below) |
| Expected-weather table from ERA5 and CAMS | same as the pre-training rows | Held over 1 hour |
| Thermal-lag and solar-gain columns | see below | No hold over 3 or 6 hours |

- **The hold is over each hour.** In the pre-training rows, a value at a half-hour that ends on the
  hour equals the value before it in 100% of longwave pairs, and a value at a half-hour that ends on
  the half-hour equals the value before it in 0.03%. The source is hourly, and the half-hourly rows
  repeat each hourly value. No 3-hour window of any pre-training column is constant.
- **The spread columns of the pre-training rows are zero by construction,** because each ERA5 and
  CAMS pseudo-run (an hour of reanalysis arranged as a forecast run) has one member. The spread
  columns have no pairs to test and are skipped.
- **The expected-weather table from ENS reads 12.6% for shortwave because of tiny night-time
  values.** Among the equal pairs are runs of 0.011 W/m² at night, which are not a hold of daytime
  radiation.
- **The 24-hour trailing mean of shortwave (a solar-gain column) stays at its last value after
  sunset** (42.8% of pairs equal), and the day columns `t_min_day`, `t_max_day`, `t_cold_snap_days`,
  `cams_prev_day_mean`, and `cams_prev_day_csi` are constant within a day by design. The audit lists
  the trailing mean and the five day columns and does not count them towards the verdict.
- **The 3-hour temperature change (a thermal-lag column) is equal in 18.6% of pairs because of
  linear interpolation.** Beyond about day 6 the ENS steps are 6 hours wide, and the 3-hour
  difference of a straight line is constant. The share is 0.0% to 0.01% on days 0 to 4 and about 30%
  on days 10 to 14, and the trailing mean it comes from changes at every half-hour.

## Checks

- **Median minus mean forecast, and the error of the mean forecast:** not applicable, because the
  audit scores no forecast.
- **Audit triggers:** none of the seven audit triggers of the `ml-experiment` skill ("Audit before
  merge") fired. The result corrects a caveat of experiment 760, which suspected a hold in the ENS
  summaries.
- **Reproduction of a stored file:** a rebuild of the run of 2025-12-04 for both series, with the
  pinned production code and experiment 707's `run_summary`, equals experiment 633's stored summary
  with a largest difference of 0.0 in all 14 columns.

## Limitations

- **The audit finds a hold in the inputs and says nothing about its effect on the forecast.**
  Whether the 1-hour hold in stage 1 changes the score is untested.
- **The thermal-lag and solar-gain verdict covers the derived columns as stored.** A trailing mean
  of a held series changes at every half-hour, so these columns read smooth whatever their source
  does. The sources are the ENS summaries, which are smooth.
- **The window test counts windows aligned to UTC multiples of 3 and 6 hours.** A hold offset by 30
  minutes reads 0% on that test. The verdicts use the pair shares, which have no alignment.

## What the next experiment should answer

**A test of the 1-hour hold needs its own plan.** The question is whether stage 1 trained on ERA5
and CAMS rows interpolated to half-hours, which production would also feed, scores differently from
stage 1 trained on the held rows.

## Method

- **Architecture:** none; the audit fits nothing. It reads the stored inputs of [experiment
  760](../00760-gsp-extended-folds-arm-r-family/result.md)'s arm R, which are the columns 0 to 13 of
  the 46-column input matrix of experiment 397 (the 7 weather means and 7 spreads of the ENS
  summaries), the thermal-lag and solar-gain columns of experiment 437, and the expected-weather
  table of experiment 560.
- **Training regime:** none.
- **Measurement:** for each column, the share of neighbouring half-hours, in one forecast run, whose
  float32 values are exactly equal, among pairs where at least one value is not zero. A pair counts
  only when its two values are exactly 30 minutes apart. The audit also reports the share of
  complete 3-hour and 6-hour windows whose values are all equal. A column reads smooth under 10%,
  held over 1 hour from 40% to 70%, and held over 3 hours or more at 70% and over; between those
  bands it is unresolved. The 3-hour hold in the positive control gives 5/6, and an hourly hold
  about 1/2. The 40% to 70% band for an hourly hold was set after the first run, which printed 48%
  to 56%, and the pre-registered 50% threshold is reported in the plan.
- **Reviews:** one Opus review of the exact-equality code found no error in the pair statistic and
  four wording problems, all fixed: the hourly band, columns with no active pair, the offset-window
  caveat, and the derived-column caveat.
- **Compute:** CPU only, one core, under 5 minutes.

## Files

- `ml-experiments/00772-gsp-network-inputs-step-holding-audit/e00772_audit.py` runs the controls and
  the audit and writes `report.txt` and `results.json` (CPU).
- `data/ml-experiments/00772-gsp-network-inputs-step-holding-audit/report.txt` and `results.json`
  hold the per-column tables; written here.
- Read: `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/inputs/` (`raw/summary`,
  `raw_test/summary`, `trailing437_nodes`, `ens_summary_nodes/init=2026-12-04.parquet`) and
  `data/ml-experiments/00564-pooled-primary-bsp-gsp-m2-reduced/work/raw_pretrain/` (the ERA5 and
  CAMS pre-training matrices, experiment 564).
