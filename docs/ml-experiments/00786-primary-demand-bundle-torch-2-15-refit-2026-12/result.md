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
  those of experiment 774. The experiment touches no serving path and no degradation rule. Reviews:
  one Opus read of the diff between experiment 774's merge commit and this commit (light tier, about
  0.5 GPU-process-hours), one Opus review of the write-up, and one Sonnet prose review.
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
  Not applicable (one recipe, three seeds). Gate P0: input matrices identical. Reference check
  largest error 2.9e-06 of capacity on the raw outputs.
headline: >-
  The Primary demand bundle refitted on torch 2.15.0 and holidays 0.107 reproduces its own golden
  fixtures, and its day-ahead median differs from experiment 774's torch 2.14.1 bundle by 9e-06
  points of capacity on average; production's golden tests had not been run when this page was
  written.
lessons: >-
  The recipe reran in about 9 minutes of wall-clock time on one GPU. The export step asserts that
  the capture equals the stored forecast exactly, so a refit needs the capture's own prediction
  files copied in as the stored forecast first. The research lock's `holidays` 0.110 is not what
  production pins (0.107), so check every package in the manifest against production's pins before
  the first fit.
take_home_message: >-
  The live Primary substation forecast now has a second bundle of neural-network weights trained
  with the same recipe, the same readings (up to 7 December 2026), and the new torch 2.15.0
  library that production is moving to. The new weights give the same forecasts as the 2.14.1
  weights to within a hundred-thousandth of a percentage point of capacity, so the library change
  moves no forecast that a user could see. The bundle is release 2.
advice:
  - >-
    Compare a package's version in the research lock with production's pin before the first fit of
    a bundle, because a manifest that records another version fails production's deploy check
    (Checks).
  - >-
    Expect a library-only refit of the Primary network on identical data to move the day-ahead
    median by well under 0.001 points of capacity, so set the tolerance of a similar comparison
    far below the 2 points that a refit on newer data needs (Comparison with experiment 774).
production_status: candidate
adopted_in: none
---
**This experiment refitted the demand forecaster for the 16 Primary substations on a newer
machine-learning library, and checked that the forecasts did not change.** The live service reads a
bundle: trained weights, input scalings, and example forecasts ("golden fixtures") that a separate
re-implementation must reproduce. Production is moving to torch 2.15.0, and its deploy check refuses
a bundle whose manifest records another torch version. We reran [experiment
774](../00774-primary-substation-nn-v1-refit-2026-12/result.md)'s recipe on the same readings (up to
7 December 2026), with the same refit time (2026-12-08 00:00 UTC) and the same three random seeds,
changing only the library. The new bundle passes the stop rule and the reference check, and its
forecasts differ from experiment 774's bundle by about a hundred-thousandth of a percentage point of
capacity.

**The verdict is partly supported: three of four predictions held, and the fourth waits for
production.** P0 held: the golden input matrices are identical to experiment 774's. P1 held:
`reference_check.py` reproduces the fixtures (largest error 2.9e-06 on the raw outputs, 0 on the
input matrices and the quantiles). P2 held: the day-ahead median differs from experiment 774's
bundle by 9.3e-06 points of capacity on average, against the 2 predicted. P3 was not tested here:
production's golden tests need the bundle in production's checkout, and the production worker runs
them.

## Comparison with experiment 774

**The two bundles' medians differ by about 1e-05 points of capacity, which is rounding-level.**
Points of capacity are percentage points of each Primary's effective capacity, so a Primary with
18.2 MW of capacity would differ by 0.002 kW.

| Bundle compared with experiment 774's | Rows | Mean difference of the median | Largest difference |
|---|---|---|---|
| Experiment 786, holidays 0.107 (the bundle) | 53,760 | 1.2e-05 | 5.6e-04 |
| Experiment 786, holidays 0.110 (labelled comparison) | 53,760 | 8.8e-06 | 1.6e-03 |

- **What the table counts.** Half-hourly forecasts at the 16 Primaries for the five fixture origins,
  2026-12-01, 02, 05, 06, and 07, each from 09:00 UTC and 351 hours long. Day-ahead rows (15 to 38
  hours after the origin, 3,840 rows) differ by 9.3e-06 on average. `e00786_median_difference.py`
  prints the table.
- **The weights differ slightly.** Each seed's weights differ from experiment 774's by at most 1e-04
  in any element, and each fit stopped at epoch 9 with a validation negative log-likelihood of
  0.4698, 0.4883, and 0.4881 for seeds 0 to 2, equal to experiment 774's 0.470, 0.488, and 0.488.
- **Against the readings.** The median of both bundles has a mean absolute error of 4.99 points of
  capacity over 26,910 half-hours with a cleaned reading, in the first week of December, which both
  bundles trained on. This compares the bundles with each other, not with future readings.

## Checks

- **Median minus mean forecast, per site, and mean-forecast error beside each contrast:** not
  applicable, because the experiment scores no contrast.
- **Triggers fired:** none. The experiment has no control and no contrast, and no prediction
  contradicts an earlier result.
- **Gate P0.** `gate_export.sh` reran experiment 774's capture on torch 2.15.0, from experiment
  774's stored networks. All 54 arrays of the capture are identical to experiment 774's, except the
  network outputs: the raw outputs differ by at most 1.4e-06 and the quantiles by at most 9.5e-07 of
  capacity. The same holds with holidays 0.110 and 0.107, so the two versions agree on the calendars
  of these dates.
- **Library versions.** The first bundle recorded holidays 0.110, the version in research's lock.
  Production pins holidays 0.107 and cannot move, so the bundle was refitted after installing
  holidays 0.107 in the environment (the lock is unchanged). The manifest records torch 2.15.0,
  numpy 2.5.5, polars 2.2.0, pvlib 0.16.1, holidays 0.107, and ml_core 0.2.1, and each run folder
  holds `environment.json` with the versions and the hash of `uv.lock`. The holidays 0.110 bundle is
  kept under `h0110/` as a comparison.
- **Review gate.** Light tier: one read-only Opus reviewer compared this folder with experiment
  774's at its merge commit, traced which changed files the entry points reach, and wrote
  `reviews/diff_review_verdict.md`, which ends in `PASS`. Its conditions were followed: the refit
  time is fixed in the launchers, gate P0 ran first, and each launch ran under a 1-hour `timeout`.
  After the verdict, `e00786_raw.py` and `e00786_run.py` had their first docstring line wrapped, and
  the environment record gained two package names; neither file changes a computed value.
- **Stored forecast.** The export compares the capture with a stored forecast of the same weights
  and asserts equality. The chain does not write that forecast, so the prediction files of a first
  capture were copied in as the stored forecast, and the second capture matched them exactly.
- **Outside folders.** Experiments 727 and 741's scripts accept only an output path under a folder
  named `00727-*` or `00741-*`, so their outputs went under `shadow/` in this experiment's data
  folder, and nothing under those experiments' data folders was written.
- **The grid supply point bundle needs no refit.** Experiment 776's bundle for the two grid supply
  points (series 27 and 28) was fitted after the research lock moved to torch 2.15.0 on 2026-12-08,
  and its manifest already records torch 2.15.0, numpy 2.5.5, polars 2.2.0, and scipy 1.18.1. A rerun
  of its bundle export on the current lock, from its stored networks, gave golden fixtures identical
  to the stored bundle's (largest difference 0 in every column) and weights identical in every
  element of both seeds. Only the manifest's release number and time stamps differed. The manifest
  records no `holidays` version. The rerun's bundle and logs were deleted, and no new bundle was made
  for that experiment.
- **Mid-month refit.** As in experiment 774, the 2026-12 configuration refits on 8 December, which
  experiment 677's backtest did not validate.

## Method

- **Architecture.** The network is Primary substation neural net v1: [experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md)'s step-5
  network, whose inputs are the 37 ensemble-weather, solar, and calendar columns, the day and week
  lag blocks, the offset knot position, and the 14 trailing-weather columns (60 input columns), with
  the two previous-day CAMS columns set to 0.0 in every stage ([experiment
  704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md)'s arm B). The output
  is a mixture of distributions read out at NGED's 13 delivery quantile levels. Every ensemble run
  is the 00:00 UTC run of the origin day, so no weather value after the forecast origin is used.
- **Training regime.** Pre-training, step 2, and the fine-tune run as in experiment 774, with seeds
  0, 1, and 2 and the refit time 2026-12-08 00:00 UTC. Fine-tune rows have a valid time up to
  2026-12-07 20:30 UTC and an origin up to the refit time (5,678,536 rows, with 674,482 validation
  rows). The cleaned power excludes the half-hours that the `substation_zero` rule flags. The inputs
  are copies of experiment 774's input and work folders, so no input was rebuilt. The chain took 9.2
  minutes of wall-clock time on one GPU process (pre-training 5.2 minutes, step 2 1.9, fine-tune
  2.0), about 0.15 GPU-process-hours; the experiment used about 0.4 in all, counting the earlier
  holidays 0.110 fit, the two gate runs, and the captures, against a stop line of 2.
- **Export.** `run_export.sh` captures the prediction pass on the GPU at the five fixture origins
  and writes the format 1 bundle; `finish_bundle.sh` runs experiments 727's and 741's scripts,
  unchanged, to reach format 2 and the production names, sets `model_release` to 2 with
  `e00786_set_release.py`, and runs the bundle's own `reference_check.py`.
- **Release number.** Experiment 774's bundle is `model_release` 1. This bundle is experiment 774's
  recipe and cut-off retrained on torch 2.15.0, so it is release 2: production names a bundle by its
  release number, its research commit, and its refit month, and different weights must not share a
  number.
- **Measurement.** The reference check tolerance is 1e-5 for inputs and raw outputs and 2e-5 of
  capacity for quantiles. The comparison with experiment 774 is described above.
- **Not done.** The fit stores no per-epoch loss history, so no loss plot is drawn, as in experiment
  774. The experiment draws no forecast plot, because it scores no forecast against future readings.

## Files

- `ml-experiments/00786-primary-demand-bundle-torch-2-15-refit-2026-12/`: copy of experiment 774's
  folder with the names changed from 774 to 786. `chain786.sh`, `e00786_run.py`, `e00786_k1.py`, and
  `e00786_redirect.py` run pre-training, step 2, and the fine-tune; `e00786_capture.py`,
  `e00786_export.py`, `e00786_check.py`, `run_export.sh`, and `reference_check.py` capture and
  export the format 1 bundle; `e00786_tables.py` and `e00786_raw.py` are copies kept for the input
  paths; `e00786_set_release.py` sets `model_release` 2.
- `gpu786.sh`: copy of experiment 677's `gpu.sh` that pins the cores and sets `MemorySwapMax` 0.
- `gate_export.sh`, `gate_compare.py`: gate P0, a rerun of experiment 774's capture on torch 2.15.0.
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
