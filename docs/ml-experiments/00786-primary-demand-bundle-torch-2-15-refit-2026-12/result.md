---
id: "00786"
slug: primary-demand-bundle-torch-2-15-refit-2026-12
title: >-
  Can the Primary substation demand bundle be refitted on torch 2.15.0 with experiment 774's recipe
  and cut-off, and still pass the golden-fixture checks?
theme: production-reference-and-best-guess
also_relevant_to: []
status: planned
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
---
**This experiment will refit the demand forecaster for the 16 Primary substations on torch 2.15.0.**
Production moves to torch 2.15.0 for its 1.0 release, and its deploy check refuses a bundle whose
manifest records another torch version. The plan keeps experiment 774's recipe and cut-off, so the
only change is the library.

## Plan

- **Gate P0.** `gate_export.sh` reruns experiment 774's capture and export on torch 2.15.0, from
  experiment 774's stored networks, and `gate_compare.py` compares the golden input matrices with
  experiment 774's bundle.
- **Fit.** `chain786.sh` runs pre-training, step 2, and the fine-tune for seeds 0 to 2, then
  `run_export.sh` captures and exports the bundle, and `e00786_set_release.py` sets `model_release` 2.
- **Environment record.** `e00786_record_environment.py` writes the library versions and the hash of
  `uv.lock` into each run folder.
- **Stop line.** 2 GPU-process-hours for experiments 786 and 787 together; the estimate is 0.5 for
  this experiment.
