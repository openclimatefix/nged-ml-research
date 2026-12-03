---
id: "00741"
slug: primary-substation-nn-v1-bundle-rename
title: >-
  Can the 2026-10 bundle of Primary substation neural net v1 be re-exported under its new name,
  with every number byte-identical?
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
  `primary_substation_nn_v1`; all 52 weight, standardiser, offset-knot, and fixture files are
  byte-identical to experiment 727's, and every JSON value is unchanged apart from the renames.
lessons: >-
  A rename of a bundle's component needs no re-export of the numbers: copy the files byte for byte
  and rewrite only the JSON keys, the paths, and the SHA-256 hashes. The layout of the source
  bundle's JSON has to be read first: `network_name` sits under `shared` in `config.json`.
take_home_message: >-
  Production can read the demand forecaster for the 16 primary substations under its new name,
  Primary substation neural net v1, from a new bundle whose numbers are exactly those of the old
  bundle: every weight and test file is a byte-for-byte copy. Only folder names, configuration
  keys, and the recipe name changed.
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

**Supported: the renamed bundle holds exactly the numbers of experiment 727's bundle.** The bundle
is at `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles/drop/2026-10`
(96.1 MiB). Experiment 727's bundle stays where it was, unchanged, because production reads it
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
