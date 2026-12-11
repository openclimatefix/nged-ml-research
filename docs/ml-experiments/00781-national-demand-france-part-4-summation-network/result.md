---
id: "00781"
slug: national-demand-france-part-4-summation-network
title: >-
  Does a small neural network that reads the 12 regional demand forecasts give a better forecast
  of French national demand than the national series' own forecast?
theme: hierarchy-and-pooling
also_relevant_to: [weather-products-and-blending]
status: planned
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: 216 small fits (24 folds, 3 seeds, 3 arms),
  their national forecasts, and the scores, all private. (2) More than one defensible design: yes
  (the inputs of the summation network, its width, the training window of stored forecasts), so
  each choice is fixed in this plan. (3) Spans code whose callers cannot be named without
  searching: no; the code is new and reads experiment 779's stored forecasts. A new fit, so the
  full review tier.
hypothesis: >-
  A small neural network that reads experiment 779's forecasts for the 12 French regions and for
  France, all made without seeing their own month, forecasts the next French calendar day's hourly
  national demand, issued at 08:00 UTC on the day before, with a lower mean absolute error (MAE) of
  its median than experiment 779's forecast for the France series, by at least 1% of that MAE,
  over the 24 development months July 2024 to June 2026; and the regional forecasts carry the
  gain, because the same network given only the France forecast does worse.
prediction: >-
  Written before any fit. C1 (the summation network `N` against 0.99 times K1's France forecast):
  `N`'s MAE 1% to 4% below K1's. C2 (`N` minus the same network given only the France forecast,
  arm `F`): -0.5% to -3% of `F`'s MAE. C3 (`N` minus the scaled sum of the regional medians, arm
  `S`): -2% to -6% of `S`'s MAE.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of whole calendar months of target days and the seeds 0, 1, and 2 through
  `studies.bootstrap.bootstrap_difference_at_level`, with each seed of `N`, `F`, and `S` paired
  with the same seed of experiment 779's forecasts and a t-test over the 24 monthly differences
  required to agree in sign at the same level. C1 is the per-row loss of `N` minus 0.99 times the
  per-row loss of K1's France forecast, C2 is `N`'s MAE minus `F`'s, and C3 is `N`'s MAE minus
  `S`'s; losses are absolute errors in MW. Supported: C1's and C2's upper bounds are below zero.
  Small gain: C1's interval contains zero, the plain difference of `N`'s MAE and K1's has an upper
  bound below zero, and C2's upper bound is below zero. Partly supported: C1's upper bound, or the
  plain difference's, is below zero and C2's interval contains zero (the gain is recalibration,
  not the regions). Refuted: the plain difference's lower bound is above zero. Inconclusive
  otherwise. The 1% threshold is set by the cost of adopting the summation network: it trains in
  minutes on stored forecasts and adds no new data, but it adds a stage to the forecast. C3 sets
  no verdict.
benchmark: >-
  Experiment 779's forecast for the France series (K1), the France-only twin (`F`), the scaled sum
  of the regional medians (`S`), experiment 778's additive model with a Kalman filter (`GK`), RTE's
  day-ahead forecast, the debiased RTE forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
---

**This experiment is planned and has not run, and runs only after experiment 779 (national demand
France part 2: the K1 neural network on France and its regions) has a verdict.** The series plan,
with the data, the basis, the origin time, the folds, and the finalist rule shared by all four
parts, is on the [national demand plan page](../national-demand-france-plan.md).

**We will ask whether the national forecast improves when a small neural network combines the 12
regional forecasts, instead of taking the national series' own forecast or adding up the regions.**
[Experiment 779 (national demand France part 2: the K1 neural network on France and its
regions)](../00779-national-demand-france-part-2-k1-network/result.md) trains one neural network
on France and its 12 regions together, and stores a forecast for every series. Weather-forecast
errors are correlated across neighbouring regions, so a plain sum of the 12 regional medians adds
up 12 correlated errors, and the sum of 12 medians is not the median of the sum. In Great Britain,
the national solar forecast improved when the forecasts of the grid supply points were passed
through a learned summation network instead of being added up. This experiment tests the same idea
on French demand.

## The arms

- **`N`, the summation network:** a small neural network that reads the 11 quantiles of the 12
  regional forecasts and of the France forecast, and outputs the national forecast.
- **`F`, the France-only twin:** `N` with the 12 regional forecasts removed, so `F` reads only the
  France forecast's quantiles, the hour, the day type, and the temperature. `F` learns the same
  recalibration on past errors as `N`, so `N` against `F` credits the regions alone.
- **`S`, the scaled sum:** the sum of the 12 regional medians, mapped to ENTSO-E's basis by a
  straight line fitted per hour of the French day on the same training forecasts. The line carries
  any difference left between the rescaled regional series and ENTSO-E's national load.
- **K1:** experiment 779's own forecast for the France series, the benchmark the hypothesis names.

## Method (planned)

### Architecture

- **Inputs of `N`:** for each target hour, the 11 quantiles of each of the 12 regional forecasts
  and of the France forecast, each multiplied back to MW by its series' training mean and divided
  by the France series' training mean; the hour of the French day; the day type (weekday,
  Saturday, Sunday, public holiday, bridge day); and the national population-weighted ENS mean
  2 m temperature from the run of two days before.
- **Network:** two hidden layers of width 64 with GELU activations, and an output of a mixture of
  three Gaussian components read as 11 quantiles, the output layer of K1.
- **Origin time:** every input is a stored forecast issued at 08:00 UTC on the day before, or a
  column of experiment 779 that experiment 778's look-ahead test covers.

### Training regime

- **Training rows:** for each test month, experiment 779's stored forecasts of every month from July
  2023 to the month before the test month (at least 12 months), each made by the fold whose test
  month it is, so no training forecast saw its own month. Training ends at the test month's first
  day minus 3 days.
- **Target:** ENTSO-E's actual load for France, divided by the France series' training mean.
- **Fit:** the quantile loss of K1, AdamW at learning rate 0.001, up to 200 epochs, patience 20,
  early stopping on one held week in 12, grouped by valid time.
- **Folds and seeds:** the 24 monthly folds from July 2024, seeds 0, 1, and 2, each seed of `N`,
  `F`, and `S` reading the same seed of experiment 779's forecasts.
- **Compute:** under 2 GPU-process-hours, stop line 3. Every fitted network and its loss history is
  saved.

### Measurement

- **Rows, metrics, and screen:** as in experiment 779. The screen months advance unless `N`'s
  screen MAE is more than 10% above K1's.
- **Sealed block:** no forecast from 1 July 2026 is scored here; the series plan's finalist rule
  decides what is scored there.
- **Regional basis:** the regional forecasts sit on ENTSO-E's basis only through experiment 778's
  trailing rescaling, which removes the level difference between the consolidated and real-time
  regional series but not a difference in their shape within a day.
- **Figures:** a winter week of `N`, `S`, K1, and RTE against measured demand; the correlation of
  the regional errors across regions; and the training and validation losses of one fold and
  seed per arm.

## Files (planned)

- **`e00781_rows.py`:** builds the training and test rows from experiment 779's stored forecasts.
- **`e00781_fit.py`:** fits `N` and `S` for each fold and seed and writes their forecasts.
- **`e00781_score.py` and `e00781_report.py`:** score every arm and print every number the page
  will quote.
- **Read:** experiment 779's forecasts and experiment 778's tables.
- **Written:** `data/ml-experiments/00781-national-demand-france-part-4-summation-network/`.
