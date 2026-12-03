---
id: "00741"
slug: primary-substation-nn-v1-bundle-rename
title: >-
  Can the 2026-10 bundle of Primary substation neural net v1 be re-exported under its new name,
  with every number byte-identical?
theme: production-reference-and-best-guess
also_relevant_to: []
status: planned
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
---

**Status: planned.** The production repository renames the step-5 demand neural network, which it
serves for the 16 primary substations (Primaries), to Primary substation neural net v1, with the
identifier `primary_substation_nn_v1`. This experiment re-exports the 2026-10 bundle of
[experiment 727](../00727-step-5-bundle-format-2-re-export/result.md) under the new name, and checks
that no number changes.

## Plan

- `e00741_rename.py` copies every file of the source bundle byte for byte, with
  `components/step5` and `fixtures/step5` renamed to `components/primary_substation_nn_v1` and
  `fixtures/primary_substation_nn_v1`.
- The script rewrites `config.json` and `manifest.json` with the key `components.step5` renamed,
  `network_name` set to `primary_substation_nn_v1`, the recipe kind `demand_network_step5` renamed
  to `primary_substation_nn_v1`, and the manifest's file paths renamed. It replaces `README.md` and
  `reference_check.py` with this folder's renamed copies, and recomputes every file's SHA-256.
- `e00741_verify.py`, which does not import the rename script, checks the byte identity of every
  copied file, the equality of every JSON value after the renames, and the manifest's hashes.
- The bundle's own `reference_check.py` then runs on the new bundle.
- No neural network is trained, and no forecast is scored, so the standing practices on refits,
  cleaned data, tails, and example plots do not apply.
