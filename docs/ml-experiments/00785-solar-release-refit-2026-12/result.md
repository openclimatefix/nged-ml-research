---
id: "00785"
slug: solar-release-refit-2026-12
title: >-
  Can the solar neural network of experiment 745's arm PM30 be refitted at 2026-12-01 with 20 seeds,
  and does the same code reproduce arm PM30's own daylight CRPS at the 2026-05-01 refit within seed
  noise?
theme: production-reference-and-best-guess
also_relevant_to:
  - generator-forecasting
status: finished
kind: other
size: >-
  Anything else, light tier for the reused fit script and full tier for the new input-extension
  script. (1) It stores 40 fitted solar networks (20 seeds at 2 refit times), their per-seed
  quantile tables and loss histories, a climatology table and a capacity scale per farm and refit,
  all private in the data folder. (2) The brief fixes the recipe (arm PM30), so one design is
  defensible. (3) It reuses code from experiments 666, 742, 743, and 745 and production's `ml_core`
  at the pinned commit, and adds one script that extends experiment 745's inputs by 40 runs. (4) It
  touches no serving path and no degradation rule. (5) It changes no contract. Reviews: an Opus
  verdict file on the reuse of experiment 745's unedited fit script, an Opus code review, an Opus
  review of the fixed code and the smoke test, one review of the write-up against the printed
  reports, and a prose review.
hypothesis: >-
  Experiment 745's unedited fit script, run on the current lock (torch 2.15.0, where experiment 745
  ran on 2.14.1), refits solar network PLP of arm PM30 at 2026-05-01 with 20 seeds, and its served
  daylight CRPS on the daylight half-hours of the runs from 2026-05-01 with a valid time before
  2026-07-01 lies within seed noise of the CRPS of experiment 745's stored PM30 fits at the same
  rows. If the check passes, the same script refitted at 2026-12-01 on inputs extended to the runs
  of 2026-11-01 to 2026-12-10 gives the production solar release fits.
prediction: >-
  Written after the reproduction fits finished and before the release fit started. The reproduction
  passes: the 20-seed served CRPS differs from PM30's seeds 100 to 119 by less than two standard
  deviations of the difference of two independent 20-seed means. The extension rebuilds the stored
  runs of 2026-10-17 to 2026-10-31 identically to 1e-6. The observed power of November 2026 is
  thinner than that of earlier Novembers.
decision_rule: >-
  Descriptive, with one stop rule. The reproduction passes when the absolute difference in served
  daylight CRPS between the new 20-seed fits and PM30's seeds 100 to 119 is at most two standard
  deviations of a difference of two independent 20-seed means, estimated from 500 random 20-of-30
  subsets of PM30's seeds. If it fails, the release fit does not start and the manager is told.
benchmark: >-
  Experiment 745's stored PM30 fits at the 2026-05-01 refit (seeds 100 to 129).
row_set_id: not_applicable_refit_reproduction
metric: >-
  Served daylight CRPS and the mean absolute error of the median, in points of the refit's capacity
  scale (the 99.9th percentile of cleaned power over the 730 days before the refit), on the daylight
  half-hours of the runs from 2026-05-01 with valid time before 2026-07-01.
verdict: supported
best_arm: >-
  Not applicable (one recipe). On torch 2.14.1 the 20-seed reproduction refit has a served daylight
  CRPS of 2.8363 points of the capacity scale, equal to experiment 745's stored PM30 value.
headline: >-
  The release refit at 2026-12-01 (20 seeds, torch 2.14.1) is exported as a solar bundle. Its
  reproduction at 2026-05-01 gives the same served daylight CRPS as experiment 745's stored PM30
  fits (2.8363 against 2.8363 points of capacity), and torch 2.15.0 gives 2.8389, which is 0.0026
  higher and inside seed noise (a standard deviation of 0.0109 for the difference).
lessons: >-
  The refit script of experiment 745 reproduces its own stored forecasts bit for bit when the torch
  version is the same, so a stored result can be checked with one 10-minute refit. A newer torch
  version moves single networks by about 0.9 points of capacity but the 20-seed forecast by 0.17.
  The thin November 2026 power data (42% to 78% of daylight half-hours observed per farm) limits
  how far the release scores can be trusted.
take_home_message: >-
  The solar network that production will ship was refitted on data to the end of November 2026, and
  the same code, run again on an earlier date, gives exactly the forecasts that were stored before.
  The release forecasts are therefore as good as the stored ones, but the observed power of
  November 2026 is thin, so the first weeks of the release cannot be scored with confidence.
advice:
  - >-
    Refit the production solar network on torch 2.14.1, the version production pins, because that
    version reproduces experiment 745's stored forecasts exactly, and 2.15.0 moves the 20-seed
    median by 0.17 points of capacity on average (Checks, torch versions).
  - >-
    Set the quantile cap of the first solar release to 1.025 times the capacity scale, which moves
    the score by 0.0006 points of CRPS and brings the share of readings above the forecast 99th
    percentile from 1.06% to 0.98% (Checks, quantile cap).
  - >-
    Check the observed power of the newest weeks before scoring a release, because November 2026
    had only 42% to 78% of its daylight half-hours observed per farm (Checks, thin power).
production_status: candidate
adopted_in: none
---

# Solar release refit at 2026-12-01 and a reproduction refit at 2026-05-01

**The solar network that production will ship was refitted on power data to the end of November
2026, and the same code reproduces the forecasts that were stored for an earlier refit.** We asked
two questions. Can the solar neural network of [experiment
745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) (arm PM30, a network that
reads 51 weather-forecast members and gives 13 quantiles of a solar farm's output) be refitted with
data to 2026-11-30 for the first production release? And does the same refit script, run again for
2026-05-01, give the forecasts that experiment 745 stored? To answer, we ran the script 20 times (20
random starting points, called seeds) at each of the two dates, once under torch 2.14.1, the version
production pins, and once under torch 2.15.0. The reproduction gave the stored score exactly under
2.14.1, and within seed noise under 2.15.0. The release fits are written as a bundle that
production's solar forecaster can load.

**Verdict: supported.** The score is the continuous ranked probability score (CRPS) of the served
forecast, in points of the farm's capacity scale (the 99.9th percentile of its cleaned power over
the 730 days before the refit), where smaller is better. A CRPS of 2.84 means the forecast
distribution misses by about 2.84% of that scale on average. The served forecast is the mean of the
20 seeds' quantiles.

- **Reproduction under torch 2.14.1.** The served daylight CRPS is 2.8363, equal to the 2.8363 of
  experiment 745's stored PM30 fits at seeds 100 to 119 (a difference of 0.0000). The two quantile
  tables agree to a largest difference of 0.0 MW, so the refit is bit-for-bit.
- **Reproduction under torch 2.15.0.** The served CRPS is 2.8389, which is 0.0026 above, against a
  standard deviation of 0.0109 for the difference of two independent 20-seed means, so the check
  passes at two standard deviations.
- **Release refit.** 20 networks (seeds 100 to 119) were trained at 2026-12-01 on 1,927,667 daylight
  half-hours. They are stored beside their climatology tables and capacity scales, and exported to
  the bundle.

**Caveat: the observed power of November 2026 is thin.** Between 42% and 78% of each farm's daylight
half-hours in November 2026 were observed, against close to 100% in earlier Novembers, so the
release networks saw fewer recent rows than usual. The 3,594 daylight half-hours that the release
can be scored on (runs of 2026-12-01 to 2026-12-10, observed so far) are too few to compare with the
reproduction's 137,694.

![Day-ahead forecasts of the release refit](fig1_release_days.svg)

![Day-ahead forecasts of the reproduction refit](fig2_reproduction_days.svg)

![One 14-day forecast of the reproduction refit](fig3_reproduction_horizon.svg)

## Checks

- **Torch versions (2.15.0 minus 2.14.1).** On the reproduction rows the 20-seed median differs by
  0.17 points of capacity on average (largest 2.4), and a single seed's median differs by 0.89 on
  average (largest over rows 30.7). On the release rows the figures are 0.16 (largest 2.2) and 0.67
  (largest 33.0). The 20-seed mean therefore averages out most of the movement of single networks.
- **Quantile cap.** The stored fits clamp each quantile to 1.0 times the capacity scale, and the
  release uses 1.025. On the reproduction rows, cap 1.0 gives a CRPS of 2.8363 and cap 1.025 gives
  2.8369. The share of readings above the forecast 99th percentile is 1.06% at cap 1.0 and 0.98% at
  cap 1.025 (nominal 1%). On the release rows both caps give a CRPS of 1.0985, a median absolute
  error of 3.77, and 0.47% of readings above the 99th percentile (2.23% above the 95th).
- **Median error.** The mean absolute error of the median forecast is 10.482 on the reproduction
  rows, equal to the stored 10.482 under torch 2.14.1 (10.485 under 2.15.0). The forecast is
  quantiles only, so no mean forecast exists to subtract from the median.
- **Window-edge steps.** The jump of the served median at the edges of the weather model's 3-hour
  and 6-hour windows is measured as in experiment 745 (`R`, the signed root of the excess mean
  squared jump over control half-hours, in points of capacity). On the reproduction rows `R` is
  1.138 (3-hour windows) and 1.126 (6-hour windows), identical to the stored PM30 values. On the
  release rows it is 0.479 (300 edge knots) and 0.585 (480 edge knots). The release figures come
  from 10 winter runs, when output is small, so they are not comparable with the reproduction's.
- **Input extension.** The runs of 2026-11-01 to 2026-12-10 were built with experiment 745's
  functions. All 40 runs had every ensemble stamp. A rebuild of the runs of 2026-10-17 to 2026-10-31
  matched experiment 745's stored rows exactly.
- **Thin power.** The observed daylight share per farm in November 2026 is 42% to 78% (32% at one
  farm in October 2026). The merged inputs keep experiment 745's stored `actual` for the rows built
  earlier, so power observed only after experiment 745's build (9 to 14 November) is missing from
  those rows as a target. This lowers the training rows slightly and is not corrected.
- **Climatology.** All 576 month-and-half-hour cells exist for each farm; the smallest holds 47
  readings in the release table. Some low quantiles are negative because the raw power includes
  small negative readings, so the bundle states that production clips the table at 0 and applies the
  night rule.
- **Triggers.** No audit trigger fired. There is no contrast, no control that failed, and no nested
  arm.
- **Look-ahead.** Every input of a half-hour comes from the 00 UTC run alone, with the half-hour 12
  to 347.5 hours after the run. Training rows have a valid time before 2026-11-30 and a run before
  2026-12-01.

## Method

- **Architecture.** One pooled network serves all six farms and has no farm input. It reads 18
  inputs: the ensemble mean and standard deviation of shortwave radiation, 2 m temperature, and 10 m
  wind speed; the ensemble means of relative humidity, longwave radiation, precipitation, and
  surface pressure; the mean and standard deviation of a fixed physics-based power estimate and of
  the cell temperature; the sun's elevation and the sine and cosine of its azimuth; and the lead in
  hours. It has two hidden layers of 64 units with GELU, and 9 outputs: the weights, means, and log
  standard deviations (clamped to −6 to 1) of a three-component Gaussian mixture centred on the mean
  physics-based power estimate. The 13 delivery quantiles come from 40 steps of bisection over ±2
  around that centre.
- **Weather inputs.** Each of the 51 ECMWF ensemble members goes through production's
  `_upsample_nwp_to_half_hourly` at the pinned commit, with the farm's coordinates. A half-hour is
  daylight when the sun's apparent zenith, from pvlib, is below 90° at the end label minus 15
  minutes; at night every quantile is 0.
- **Training regime.** The fit uses daylight half-hours with a valid time before 2026-11-30 and a
  run before 2026-12-01, with lead below 348 hours (1,927,667 rows; 1,494,237 for the reproduction).
  The target is cleaned power over the refit's capacity scale. The optimiser is AdamW (learning rate
  2e-3, weight decay 1e-4, batch 2,048) for 20 epochs, and the epoch with the lowest loss on the
  last 61 days is kept (epoch 1 to 10, median 2). The 20 seeds are 100 to 119. The fit script is
  experiment 745's `e00745_solar_fit.py`, unedited. The GPU time was about 2,420 seconds in total
  (0.67 GPU-process-hours) for 80 fits across two torch versions.
- **Measurement.** The reproduction is scored on the daylight half-hours of the runs from 2026-05-01
  with a valid time before 2026-07-01 (137,694 rows), against experiment 745's stored PM30 fits. It
  passes when the difference of the served CRPS is within two standard deviations of a difference of
  two independent 20-seed means, estimated from 500 random 20-of-30 subsets of PM30's 30 seeds.
  Scores at the two caps re-predict from the saved networks. Anonymised farm labels (Solar farm A to
  F) are shuffled once from operating-system entropy.

**Disclosure.** The plan was committed after the reproduction fits and their score had been seen on
torch 2.15.0 (the earlier plan version carried the prediction, written before the release fit
started). The torch 2.14.1 runs were requested later and had no separate pre-registration.

## Files

- `ml-experiments/00785-solar-release-refit-2026-12/e00785_extend_inputs.py`: builds the inputs of
  the runs of 2026-11-01 to 2026-12-10 and merges them with experiment 745's stored rows.
- `e00785_climatology.py`: writes each farm's climatology table and capacity scale.
- `e00785_repro_score.py`, `e00785_cap_scores.py`, `e00785_steps.py`, `e00785_torch_gap.py`: the
  reproduction test, the scores at the two caps, the window-edge steps, and the difference between
  torch versions.
- `e00785_charts.py`: the three figures.
- `e00785_export_bundle.py` and `e00785_bundle_reference_check.py`: the bundle export and the
  standalone check that is copied into the bundle.
- `fit_chain.sh`, `record_environment.py`, and `HANDOVER.md`: the launcher, the environment record,
  and the handover notes.
- `data/ml-experiments/00785-solar-release-refit-2026-12/runs/torch-2.14.1/` and `torch-2.15.0/`
  (private): fits, networks, climatology, capacity scales, scores, and the environment record of
  each version; the 2.15.0 folder is the comparison.
- `data/ml-experiments/00785-solar-release-refit-2026-12/bundle/2026-12/` (private, never
  committed): the exported bundle.
