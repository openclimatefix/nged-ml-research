---
id: "00741"
slug: primary-substation-nn-v1-bundle-rename
title: >-
  Can the 2026-10 bundle of Primary substation neural net v1 be re-exported under its new name,
  and with the bundle's names for the half-hour index and the trailing-weather columns, with every
  number unchanged?
theme: production-reference-and-best-guess
also_relevant_to: []
status: finished
kind: other
size: >-
  Simple. (1) It stores one renamed copy of one bundle; (2) one design is defensible, because the
  brief fixes every rename; (3) it imports nothing from other experiments, and its only reader is
  the production loader of nged-substation-forecast PR 1707; (4) it touches no serving path and no
  degradation rule; (5) it changes no contract. Reviews: code and prose.
hypothesis: >-
  Renaming the component of experiment 727's 2026-10 bundle from `step5` to
  `primary_substation_nn_v1` changes only folder names, JSON keys, the recipe kind, and the network
  name, so every array file and every other JSON value can stay byte-identical.
prediction: >-
  Every copied file of the renamed bundle has the SHA-256 of its source file, `config.json` and
  `manifest.json` equal the source's values once the renames are applied, and the bundle's own
  reference check passes at its tolerances of 1e-5 and 2e-5.
decision_rule: >-
  Supported if every check in the prediction holds. Any copied file whose hash differs, or any JSON
  value that differs beyond the renames, makes the result failed, and the bundle is not handed to
  production.
benchmark: >-
  Experiment 727's bundle `bundles/drop/2026-10`.
row_set_id: none
metric: >-
  Count of copied files whose SHA-256 equals the source file's, count of JSON values that differ
  beyond the renames, and the pass or failure of the bundle's reference check.
verdict: supported
best_arm: >-
  The renamed bundle `bundles/drop/2026-10`; 52 of 52 copied files byte-identical, and the bundle's
  reference check passes.
headline: >-
  The bundle of the October 2026 refit is re-exported with the component named
  `primary_substation_nn_v1`, and then with the half-hour index and `trailing_weather` names; no
  weight, standardiser, offset-knot, or fixture value changed at either stage.
lessons: >-
  A rename of a bundle's component needs no re-export of the numbers: copy the files byte for byte
  and rewrite only the JSON keys, the paths, and the SHA-256 hashes. The layout of the source
  bundle's JSON has to be read first: `network_name` sits under `shared` in `config.json`.
take_home_message: >-
  Production can read the demand forecaster for the 16 primary substations under its new name,
  Primary substation neural net v1, from a new bundle whose numbers are exactly those of the old
  bundle: every weight and test value is unchanged. Only folder names, configuration keys, column
  names, and the recipe name changed.
advice:
  - >-
    Rename a bundle's component by copying its array and fixture files byte for byte and rewriting
    only the JSON keys, paths, and hashes, then prove byte identity with a check that does not
    import the rename code (Checks).
  - >-
    Read the source bundle's JSON layout before writing a rename: `network_name` sits under
    `shared` in `config.json` and at the top level of `manifest.json` (Checks).
production_status: candidate
adopted_in: none
---

**Status: finished.** The production repository,
[nged-substation-forecast](https://github.com/openclimatefix/nged-substation-forecast), is renaming
the demand neural network it serves for the 16 primary substations ("Primaries") from the "step-5
network" (step 5 of the ladder of components that [experiment
677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md) built) to
Primary substation neural net v1, with the identifier `primary_substation_nn_v1`. Production reads
the neural network from a bundle: a directory of weights (the learned numbers of the neural
network), standardisers (the means and standard deviations that scale each input column),
configuration files, and test fixtures (stored inputs and outputs that production's code must
reproduce). We asked whether the bundle of the October 2026 monthly refit, which [experiment
727](../00727-step-5-bundle-format-2-re-export/result.md) exported, could be re-exported under the
new name without changing any number. We copied every file of that bundle and changed only folder
names, JSON keys, and the `kind` field of `manifest.json`. All 52 copied files have the same SHA-256
hash as their source, and no other value changed.

A second stage renames two research terms that the production review asked to change. Research
calls its half-hourly time axis the grid (half-hour 0 is 2019-09-01 00:00 UTC); the bundle now
calls it the half-hour index. Research calls the 14 thermal-lag and solar-gain input columns B1;
the bundle now calls them `trailing_weather`.

**Supported: both renamed bundles hold exactly the numbers of experiment 727's bundle.** The first
stage's bundle is at
`data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles/drop/2026-10`, and the
second stage's at
`data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles_column_renames/drop/2026-10`
(96.1 MiB each). Each earlier bundle stays where it was, unchanged, because production reads it
until the renamed loader of [PR #1707 (Serve the step-5 neural-network demand forecast for the 16
Primaries in the live service)](https://github.com/openclimatefix/nged-substation-forecast/pull/1707)
merges.

## What changed

- The folders `components/step5` and `fixtures/step5` are now `components/primary_substation_nn_v1`
  and `fixtures/primary_substation_nn_v1`.
- In `config.json`, the key `components.step5` is now `components.primary_substation_nn_v1`, and
  `shared.network_name` is `primary_substation_nn_v1`.
- In `manifest.json`, the component key, `network_name`, and the recipe kind (`kind`, formerly
  `demand_network_step5`) are `primary_substation_nn_v1`, and every path under
  `components.primary_substation_nn_v1.files` points at the renamed folders.
- `README.md` and `reference_check.py` are renamed copies of experiment 727's. The reference check
  differs only in the folder and key names it reads.
- `manifest.json` gains a `rename_reexport` section with the source bundle's path and manifest hash,
  the renames, this experiment's commit, and the SHA-256 of its code. The `sha256` listing is
  recomputed.
- Paths of research folders inside `manifest.json` (`source_chain_paths`,
  `export_checks.format_2_reexport.source_bundle`) and inside `standardisers.json` keep their
  `step-5` names, because they name folders that exist on disk under those names.

## What the second stage changed

The second stage, `e00741_rename_columns.py`, reads the first stage's bundle and renames:

- in `config.json`: `shared.grid_start_utc` to `shared.half_hour_index_start_utc`,
  `shared.grid_step_minutes` to `shared.half_hour_index_step_minutes`, and, under
  `components.primary_substation_nn_v1`, `lag_grid_index_columns` to `lag_half_hour_index_columns`,
  `column_slices.b1` to `column_slices.trailing_weather`, `n_b1` to `n_trailing_weather`, and
  `b1_constants` to `trailing_weather_constants`;
- in the rule texts `lags.rule` and `expected_weather.rule`: "grid steps", "grid index", and "B1
  slots" to "half-hour index steps", "half-hour index", and "trailing_weather slots";
- in `columns.json`: the names `day_lag_grid_index` and `week_lag_grid_index` to
  `day_lag_half_hour_index` and `week_lag_half_hour_index`, and the groups `lag_grid_index` and
  `b1` to `lag_half_hour_index` and `trailing_weather`;
- in `standardisers.json`: the key `b1` to `trailing_weather`;
- in `manifest.json`: `source_chain_paths.b1_statistics` to
  `source_chain_paths.trailing_weather_statistics`, with the path unchanged;
- in Parquet: `grid_index` and `grid_time` to `half_hour_index` and `half_hour_index_time` in
  `expected_weather_rows.parquet` and every `lag_and_expected_rows.parquet`, and
  `origin_grid_index`, `target_grid_index`, and the `raw__` and `std__` columns of
  `day_lag_grid_index` and `week_lag_grid_index` to the `half_hour_index` names in every
  `input_matrix.parquet`.

The free-text history `export_checks.format_1_export.input_matrix`, research paths on disk
(`stats/B1/`), and the research class string in `weights_index.json` keep the old names. The
bundle's `README.md` says once which research names the two new names replace.

## Checks

| Check | Result |
|---|---|
| Copied files with the SHA-256 of their source file (`e00741_verify.py`) | 52 of 52 (41 Parquet tables, 5 JSON files other than `config.json` and `manifest.json`, 3 numpy `.npz` and 3 PyTorch `.pt` weight files; 96.1 MiB) |
| The same comparison with `cmp`, outside the verify script | 52 identical, 0 differ |
| `config.json` and `manifest.json` values, types, and key order against the source with the renames applied | equal |
| `sha256` listing of the new manifest against the files on disk | every file listed, every hash matches |
| Folder names and component keys that still contain `step5` | none |
| The bundle's `reference_check.py`, all stages | passed in 8 s; largest absolute difference 2.6e-6 in the raw network outputs, and zero difference at every other stage |
| Experiment 727's manifest hash before and after the run | unchanged |
| Second stage: files byte-identical to the first stage's bundle (`e00741_verify_columns.py`) | 39 of 39 not renamed |
| Second stage: Parquet files with renamed columns, compared column by column for name, order, dtype, nulls, and bits | 11 files (1 `expected_weather_rows`, 5 `input_matrix`, 5 `lag_and_expected_rows`); 9,588,000 values, all equal |
| Second stage: `config.json`, `columns.json`, `standardisers.json`, and `manifest.json` against the first stage with the renames applied | equal; no old name left in a key, and none in a value outside the history, paths, and class string listed above |
| Second stage: the bundle's `reference_check.py` | passed in 8 s; same errors as the first stage |
| Second stage: the first stage's manifest hash before and after the run | unchanged |

- **The verify script was shown to fail on a broken bundle.** On a scratch copy with one flipped
  byte in `seed1.npz` and one changed value in `config.json`, it reported both and exited with
  status 1.
- **A fresh code review found three faults before the first run, and all three were fixed.**
  `e00741_rename.py` and `e00741_verify.py` both assumed that `network_name` was a top-level key of
  `config.json`, where it sits under `shared`. The first draft of `e00741_rename.py` also overwrote
  the source's `code_sha256` entry for `reference_check.py`. The source's `code_sha256` is now kept
  unchanged, and this experiment's code hashes sit under `rename_reexport`.
- The reference check's raw-output error of 2.6e-6 is the difference between the stored outputs of
  a graphics-processing-unit pass and this check's pass on the central processing unit, as in
  experiment 727.
- No forecast is scored, so the forecast-quality checks that other write-ups list here (the median
  forecast minus the mean forecast per site, and the error of the median forecast) do not apply, and
  no audit trigger can fire.

## Method

- **Architecture.** Unchanged from experiment 727: the neural network reads 60 input columns and
  outputs a mixture of three Gaussian distributions. Each of the 13 quantiles is found by bisection
  of the mixture's cumulative distribution function.
- **Weights.** The three seeds' weights come from arm B of [experiment
  704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md), refitted at
  2026-10-01. Arm B sets the two previous-day irradiance columns of the Copernicus Atmosphere
  Monitoring Service (CAMS) to zero.
- **Training regime.** No training.
- **Export.** `e00741_rename.py` copies every file except `manifest.json`, `config.json`,
  `README.md`, and `reference_check.py` with `shutil.copyfile`, into the renamed folders. It
  rewrites the two JSON files with only the renames listed above, builds the bundle in a temporary
  folder with the suffix `.partial`, and renames the folder on success.
- **Measurement.** `e00741_verify.py` re-derives the expected JSON from the source by its own code,
  compares the serialised JSON (so a change of type or key order fails), compares each copied
  file's SHA-256 with its source's, and checks the new manifest's hashes against the disk. The
  bundle's `reference_check.py` then runs on the new bundle with one thread.
- **Second stage.** `e00741_rename_columns.py` copies every file without a renamed name byte for
  byte, reads each Parquet file with a renamed column with Polars and writes it back with only the
  column names changed (zstd compression), and rewrites the four JSON files with only the renames.
  `e00741_verify_columns.py` applies the renames to the first stage's bundle by its own code and
  compares every Parquet column's name, order, dtype, nulls, and bit pattern, and every JSON value
  as serialised JSON. A first-stage rerun ships the `README.md` and `reference_check.py` of the
  commit the first stage was exported at, so the first stage stays reproducible.

## Files

- `ml-experiments/00741-primary-substation-nn-v1-bundle-rename/e00741_rename.py`: builds the renamed
  bundle from experiment 727's bundle.
- `ml-experiments/00741-primary-substation-nn-v1-bundle-rename/e00741_verify.py`: the byte-identity
  and JSON-equality checks.
- `ml-experiments/00741-primary-substation-nn-v1-bundle-rename/reference_check.py`: the renamed
  reference check, copied into the bundle.
- `ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundle_readme.md`: the bundle's
  `README.md`.
- `data/ml-experiments/00727-step-5-bundle-format-2-re-export/bundles/drop/2026-10`: the source
  bundle, read only.
- `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles/drop/2026-10`: the
  renamed bundle, written.
- `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/run_log.txt`: the printed output
  of the rename, the verify script, and the reference check.
- `ml-experiments/00741-primary-substation-nn-v1-bundle-rename/e00741_rename_columns.py`: builds the
  second stage's bundle from the first stage's.
- `ml-experiments/00741-primary-substation-nn-v1-bundle-rename/e00741_verify_columns.py`: the
  second stage's checks, which apply the renames by their own code.
- `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles_column_renames/drop/2026-10`:
  the second stage's bundle, written.
- `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/run_log_column_renames.txt`: the
  printed output of the second stage.
