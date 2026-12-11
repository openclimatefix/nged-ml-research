---
id: "00786"
slug: primary-demand-bundle-torch-2-15-refit-2026-12
title: >-
  Can the Primary substation demand bundle be refitted on torch 2.15.0 with experiment 774's recipe
  and cut-off, and still pass the golden-fixture checks?
theme: production-reference-and-best-guess
also_relevant_to: []
status: finished
kind: other
size: >-
  Simple refit of reviewed code. (1) It stores three refitted neural networks (seeds 0 to 2) and a
  bundle; (2) the brief fixes the recipe and cut-off of experiment 774, so one design is defensible;
  (3) it reuses experiment 774's scripts, copied with the data folder renamed, so the callers are
  those of experiment 774. The experiment touches no serving path and no degradation rule. Light
  review tier: one Opus read of the diff between experiment 774's merge commit and this commit, one
  Opus review of the write-up, and one Sonnet prose review. The plan estimated 0.5 GPU-process-hours.
hypothesis: >-
  Refitting Primary substation neural net v1 on torch 2.15.0, with experiment 774's recipe,
  cut-off (readings to 2026-12-07, refit time 2026-12-08 00:00 UTC), and seeds 0 to 2, gives a
  bundle that records torch 2.15.0 in its manifest and reproduces its own golden fixtures, with
  day-ahead forecasts close to experiment 774's bundle.
prediction: >-
  Written before any fit. P0 (stop rule): a rerun of experiment 774's capture and export on the
  current lock reproduces the stored golden input matrices exactly. P1: `reference_check.py`
  reproduces the new bundle's fixtures (inputs and raw outputs to 1e-5, quantiles to 2e-5 of
  capacity). P2: on the five fixture origins, the new bundle's day-ahead median differs from
  experiment 774's bundle by less than 2 points of capacity on average over the Primaries
  (experiment 785 found a mean median shift of 0.17 points between the two torch versions for solar
  forecasts). P3: production's golden tests pass with the new bundle.
decision_rule: >-
  Descriptive. The experiment scores no contrast and adopts nothing. Gate P0 is a stop rule: if the
  input matrices differ, no refit runs and the manager is told. The experiment passes if P0, P1, and
  P3 hold; P2 is reported with its number. The bundle is `model_release` 2.
benchmark: >-
  Experiment 774's bundle (`model_release` 1, torch 2.14.1) at the same fixture origins.
row_set_id: not_applicable_bundle_export
metric: >-
  Largest absolute difference between the stored golden fixtures and the rerun or the standalone
  reference forward pass; mean absolute difference of the day-ahead median between the two bundles,
  in points of capacity (percentage points of each Primary's effective capacity).
verdict: partly supported
best_arm: >-
  Not applicable (one recipe, three seeds). Gate P0: input arrays identical. Reference check
  largest error 2.9e-06 on the raw network outputs and 0 on the quantiles.
headline: >-
  The Primary substation demand bundle refitted on torch 2.15.0 (the neural-network library) and
  holidays 0.107 (the calendar package) reproduces its own example forecasts. Its median forecast
  differs from experiment 774's torch 2.14.1 bundle by 1.2e-05 percentage points of capacity on
  average, and by at most 5.6e-04. Production's golden tests have not yet run on the new bundle.
lessons: >-
  The recipe reran in about 9 minutes of wall-clock time on one GPU. The export step asserts that
  the capture equals the stored forecast exactly, so a refit needs the capture's own prediction
  files copied in as the stored forecast first. The research lock's `holidays` 0.110 is not what
  production pins (0.107), so check every package in the manifest against production's pins before
  the first fit.
take_home_message: >-
  The Primary substation forecast has a candidate second set of neural-network weights, trained
  with the same recipe and the same readings (up to 7 December 2026) as the live set, but with the
  torch 2.15.0 neural-network library that the production forecasting service is moving to. On the
  five example days, the new weights give the same median forecast as the old weights to about
  1e-05 percentage points of each substation's capacity on average (at most 5.6e-04), so on those
  days the library change moves no forecast by an amount a user could see. Production's golden
  tests have not yet run on the new bundle. The new bundle is release 2, and experiment 774's
  bundle is release 1.
advice:
  - >-
    Before the first fit of a bundle, compare each package's version in this repository's `uv.lock`
    with the version the production repository requires, because a manifest that records a
    different version fails production's deploy check (Checks, Library versions).
  - >-
    Expect a refit of the Primary neural network on identical data and a new library version to move
    the median by about 1e-05 percentage points of capacity on average, and set the tolerance of a
    comparison of that kind far below the 2 points that a refit on newer data needs (Comparison
    with experiment 774).
production_status: candidate
adopted_in: none
---
**This experiment refitted the neural-network demand forecast for the 16 Primary substations on
torch 2.15.0, a newer version of the library that trains and runs the neural network, and measured
how far the forecasts moved.** The production forecasting service reads a bundle of four parts: the
trained weights, the factors that rescale each input, a manifest of the library versions that
produced the weights, and example forecasts called golden fixtures. A separate, standalone
re-implementation of the neural network (`reference_check.py`) must reproduce the golden fixtures.
The production service is moving to torch 2.15.0, and its deploy check refuses a bundle whose
manifest records any other torch version. We reran the training of [experiment
774](../00774-primary-substation-nn-v1-refit-2026-12/result.md), the refit of the live Primary
demand network, on the same half-hourly meter readings (up to 7 December 2026), with the same refit
time (the latest forecast origin used in training, 2026-12-08 00:00 UTC) and the same three random
seeds that initialise the three networks. Only the library versions differ: torch 2.14.1 became
2.15.0, numpy 2.5.4 became 2.5.5, and polars 2.1.0 became 2.2.0. The new bundle reproduces its own
golden fixtures. Its median forecast differs from the median forecast of experiment 774's bundle by
about 0.00001 percentage points of each substation's capacity on average (a percentage point of
capacity is one hundredth of the substation's effective capacity).

**The verdict is partly supported: three of four predictions held and the fourth, P3, has not been
tested, so the experiment has not yet met its pass condition.** P0 (the stop rule) held: the input
arrays that the prediction pass reads, rerun on torch 2.15.0, are identical to those of experiment
774. P1 (the bundle reproduces its own fixtures) held: `reference_check.py` reproduces the fixtures
(largest error 2.9e-06 on the raw network outputs, 0 on the input matrices and the quantiles). P2
(the median stays close to experiment 774's bundle) held: the median differs by 1.2e-05 points of
capacity on average, against the 2 points predicted. P3 (production's golden tests pass) was not
tested here: the golden tests need the bundle in the production repository, and the production
repository's own session runs them. The decision rule requires P3, so the bundle is not yet shown to
be usable.

## Comparison with experiment 774

**The two bundles' median forecasts differ by about 1e-05 points of capacity on average.** Points of
capacity are percentage points of each Primary's effective capacity, so a Primary with 18.2 MW of
capacity would differ by about 0.002 kW on average.

| Bundle compared with experiment 774's | Rows | Mean difference of the median (points of capacity) | Largest difference (points of capacity) |
|---|---|---|---|
| Experiment 786, holidays 0.107 (the bundle) | 53,760 | 1.2e-05 | 5.6e-04 |
| Experiment 786, holidays 0.110 (labelled comparison) | 53,760 | 8.8e-06 | 1.6e-03 |

- **What the table counts.** Half-hourly forecasts at the 16 Primaries for the five fixture origins
  (2026-12-01, 02, 05, 06, and 07), each issued at 12:00 UTC and 336 hours (672 half-hours) long.
  The 3,840 day-ahead rows, which lie 15 to 38 hours after the issue time, have a mean difference of
  9.3e-06 points of capacity. `e00786_median_difference.py` prints the table.
- **The weights differ slightly.** In the bundle (holidays 0.107), each seed's weights differ from
  experiment 774's by at most 5.5e-05, 8.4e-05, and 6.4e-05 in any element (seeds 0 to 2); in the
  comparison fit (holidays 0.110) the maxima are 6.4e-05, 8.4e-05, and 4.9e-05. Each fine-tune
  stopped at epoch 9. The validation negative log-likelihoods for seeds 0 to 2 were 0.4698, 0.4883,
  and 0.4881, which round to experiment 774's 0.470, 0.488, and 0.488. `e00786_gate_dump_compare.py`
  prints the weight differences.
- **Against the readings.** Both bundles' medians have a mean absolute error of 4.99 points of
  capacity over the cleaned readings from 2026-12-01 to the end of the readings store, counted once
  per overlapping fixture origin (26,910 pairs of a half-hour at a Primary and the fixture origin
  whose forecast covers it). The window runs past the refit time, so part of the window is outside
  the training data. The readings store has grown since experiment 774 scored 4.27 points of
  capacity over 13,470 half-hours of the first week, and that growth is why the two pages' figures
  differ. Both bundles share the figure, and part of the window lies inside training, so the figure
  says nothing about next week's skill.

## Checks

- **Median minus mean forecast, per site, and mean-forecast error beside each contrast:** not
  applicable, because the experiment scores no contrast.
- **Review triggers (conditions that call for an audit):** none. The experiment has no control and
  no contrast, and no prediction contradicts an earlier result.
- **Gate P0.** `gate_export.sh` reran experiment 774's capture on torch 2.15.0, from experiment
  774's stored networks. The export script then stopped at an assertion that the capture equals a
  stored forecast exactly. The stored forecast is the forecast of the torch 2.14.1 weights, and the
  new capture differs from it by 8.3e-07. `gate_compare.py` therefore never ran.
  `e00786_gate_dump_compare.py` compared the capture dump (54 arrays) with experiment 774's dump,
  and P0 was judged from that comparison. Every input array is identical, and the network outputs
  differ by at most 1.4e-06. The same holds for holidays 0.110 and holidays 0.107, so the two
  versions agree on the calendars of these dates.
- **Library versions.** The first fit recorded holidays 0.110, the version in this repository's
  `uv.lock`. The production repository requires holidays 0.107 and cannot move to 0.110, as the
  production repository's session reported, so the bundle was refitted after installing holidays
  0.107 in the environment; the lock is unchanged. The manifest records torch 2.15.0, numpy 2.5.5,
  polars 2.2.0, pvlib 0.16.1, holidays 0.107, and ml_core 0.2.1, and the run folder `arms/drop/`
  holds `environment.json` with the versions and the hash of `uv.lock`. The holidays 0.110 fit and
  bundle are kept under `h0110/` as a comparison.
- **Review gate.** Light tier: one read-only Opus reviewer compared this folder with experiment
  774's at its merge commit, traced which changed files the entry points reach, and wrote
  `reviews/diff_review_verdict.md`, which ends in `PASS`. The refit time was set to
  2026-12-08T00:00:00+00:00 at each launch, and gate P0 ran first. A `timeout` cap of 1 hour was set
  at each launch. No log records the cap. After the verdict, three edits were made. The first
  docstring line of `e00786_raw.py`, `e00786_run.py`, `e00786_compare.py`, and `e00786_redirect.py`
  was wrapped. The type-checker ignore comments were renamed to `import-not-found`. The environment
  record gained two package names. None of the three edits changes a computed value.
- **Stored forecast.** The export compares the capture with a stored forecast of the same weights
  and asserts equality. The chain does not write that forecast, so the prediction files written by
  an initial capture were copied in as the stored forecast. A second capture then reproduced those
  prediction files exactly.
- **Outside folders.** Experiments 727 and 741's scripts accept only an output path under a folder
  named `00727-*` or `00741-*`, so the outputs of those scripts (experiment 727 converts a bundle to
  format 2, and experiment 741 renames its files to the production names) went under `shadow/` in
  this experiment's data folder. A check with `find -newer` after the final export found one file
  written under experiment 741's folder. The file was a Python bytecode cache, created when
  `e00786_compare.py` imported the experiment 741 bundle's `reference_check.py`. The cache file was
  deleted. Nothing else under experiments 727, 741, or 774 changed.
- **The grid supply point bundle needs no refit for torch 2.15.0.** Experiment 776's bundle for the
  two grid supply points (series 27 and 28) was fitted after the research lock moved to torch 2.15.0
  on 2026-12-08, and its manifest already records torch 2.15.0, numpy 2.5.5, polars 2.2.0, and scipy
  1.18.1. A one-off rerun of experiment 776's bundle export on the current lock, from experiment
  776's stored networks, gave golden fixtures identical to those of the stored bundle. The largest
  difference was 0 in every column. The weights were identical in every element for both seeds. Only
  the manifest's release number and time stamps differed. The rerun's bundle and logs were deleted
  afterwards, so no record of this check is stored. No new bundle was made. The grid supply point
  bundle's manifest records no `holidays` version.
- **Mid-month refit.** As in experiment 774, the bundle is refitted on 8 December, in the middle of
  the month. The backtest of experiment 677 did not test a mid-month refit.

## Method

- **Architecture.** The network is Primary substation neural net v1: [experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md)'s step-5
  network, whose inputs are the 37 ensemble-weather, solar, and calendar columns, the day and week
  lag blocks, the offset knot position, and the 14 trailing-weather columns (60 input columns), with
  the two previous-day CAMS (Copernicus Atmosphere Monitoring Service) columns set to 0.0 in every
  stage ([experiment 704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md)'s
  arm B). The output is a mixture of distributions read out at the 13 quantile levels that NGED
  (National Grid Electricity Distribution) takes delivery of. Every ensemble run is the 00:00 UTC
  run of the origin day, so no weather value after the forecast origin is used.
- **Training regime.** Pre-training, step 2, and the fine-tune run as in experiment 774, with seeds
  0, 1, and 2 and the refit time 2026-12-08 00:00 UTC. Fine-tune rows have a valid time up to
  2026-12-07 20:30 UTC and an origin up to the refit time (5,678,536 rows, with 674,482 validation
  rows). The cleaned power excludes the half-hours that the `substation_zero` rule flags. The inputs
  are copies of experiment 774's input and work folders, so no input was rebuilt. The final chain
  took 9.2 minutes of wall-clock time on one GPU process (pre-training 5.2 minutes, step 2 1.9,
  fine-tune 2.0), about 0.15 GPU-process-hours. The experiment used about 0.5 GPU-process-hours in
  all: two chains (holidays 0.110, 10.6 minutes, and holidays 0.107, 9.2 minutes), two gate runs of
  about 1 minute, and two captures of about 2 to 4 minutes, against a stop line of 2
  GPU-process-hours.
- **Export.** `run_export.sh` captures the prediction pass on the GPU at the five fixture origins
  and writes the format 1 bundle. `finish_bundle.sh` runs experiments 727's and 741's scripts,
  unchanged, to reach format 2 and the production names, sets `model_release` to 2 with
  `e00786_set_release.py`, and runs the bundle's own `reference_check.py`.
- **Release number.** Experiment 774's bundle is `model_release` 1. This bundle is experiment 774's
  recipe and refit time retrained on torch 2.15.0, so it is release 2: production names a bundle by
  its release number, its research commit, and its refit month, and different weights must not share
  a number.
- **Measurement.** The reference check tolerance is 1e-5 for inputs and raw outputs and 2e-5 of
  capacity for quantiles.
- **Not done.** The fit stores no per-epoch loss history, so no loss plot is drawn, as in experiment
  774. The experiment draws no forecast plot, because it scores no forecast against readings after
  the refit time.

## Files

- `ml-experiments/00786-primary-demand-bundle-torch-2-15-refit-2026-12/`: copy of experiment 774's
  folder with the names changed from 774 to 786. `chain786.sh`, `e00786_run.py`, `e00786_k1.py`, and
  `e00786_redirect.py` run pre-training, step 2, and the fine-tune; `e00786_capture.py`,
  `e00786_export.py`, `e00786_check.py`, `run_export.sh`, and `reference_check.py` capture and
  export the format 1 bundle; `e00786_tables.py` and `e00786_raw.py` are copies kept for the input
  paths; `e00786_set_release.py` sets `model_release` 2.
- `gpu786.sh`: copy of experiment 677's `gpu.sh` that pins the cores and sets `MemorySwapMax` 0.
- `gate_export.sh`, `gate_compare.py`: gate P0, a rerun of experiment 774's capture on torch 2.15.0
  (`gate_compare.py` did not run, see Checks). `e00786_gate_dump_compare.py` compares the capture
  dumps and the weights.
- `finish_bundle.sh`: format 2 conversion, renames, release number, and reference check.
- `e00786_compare.py`, `e00786_median_difference.py`: the comparison with experiment 774's bundle.
- `e00786_record_environment.py`: writes `environment.json` into a run folder.
- `data/ml-experiments/00786-primary-demand-bundle-torch-2-15-refit-2026-12/`: `inputs/` and `work/`
  (copies of experiment 774's), `arms/drop/` (the chain, with `environment.json`),
  `bundles/drop/2026-12` (format 1), `shadow/` (the format 2 and renamed stages), `bundle/2026-12`
  (**the production bundle**, never committed), `gate/`, `h0110/` (the holidays 0.110 fit and
  bundle), `logs/`, and `reviews/`.
- `data/ml-experiments/00774-primary-substation-nn-v1-refit-2026-12/` and
  `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles_column_renames/drop/2026-12`:
  experiment 774's networks, capture dump, and bundle, read only.
