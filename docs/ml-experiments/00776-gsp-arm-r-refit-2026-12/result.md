---
id: "00776"
slug: gsp-arm-r-refit-2026-12
title: >-
  Can the grid supply point neural network of experiment 740's arm R be refitted on readings up to
  December 2026 and exported as a format-2 bundle that reproduces its own golden fixtures?
theme: production-reference-and-best-guess
also_relevant_to: []
status: planned
kind: other
size: >-
  Complex data build, simple model. (1) It stores a refitted set of two neural networks (seeds 0 and
  1) and a bundle; (2) the brief fixes the recipe of experiment 740's arm R, so one design is
  defensible; (3) it patches the input paths and the cut-off of a pipeline that spans experiments
  397, 437, 510, 574, 591, 607, 633, 669, 727, 740, and 774, whose callers cannot be named without
  searching. The experiment touches no serving path and no degradation rule. Reviews: one Sonnet
  review of the plan, one Sonnet review of the code before the first fit, one Sonnet review of the
  write-up and prose.
hypothesis: >-
  Refitting the lag-enabled demand network at the two grid supply points (series 27, Walpole
  132kV, and series 28, Bicker Fen 132kV, with series 28 right-signed throughout) on readings up to
  the latest day that the cleaned power, ECMWF ensemble, ERA5, and CAMS inputs support, with
  experiment 740's arm R recipe unchanged, gives a bundle that reproduces its own golden fixtures
  and whose day-ahead forecasts stay close to the 2026-10 bundle's.
prediction: >-
  Written before any fit. P0: on the upgraded dependency stack (nged-ml-research PR 498), a rerun of
  experiment 740's capture and export for the 2026-10 refit reproduces the stored golden input
  matrices exactly and the outputs to within about 1e-6 of capacity. P1: `reference_check.py`
  reproduces the new bundle's fixtures (inputs and raw outputs to 1e-5, quantiles to 2e-5 of
  capacity). P2: on the five fixture origins, the new bundle's day-ahead median differs from the
  2026-10 bundle's by less than 2 points of capacity on average over the two series. P3: series
  28's median bias over the newly covered weeks is within 5 MW of zero (experiment 740 found about
  13 MW too high on the 12 backtest months, so this one can fail).
decision_rule: >-
  Descriptive. The experiment scores no contrast and adopts nothing. Gate P0 is a stop rule: if it
  fails, no refit runs and the manager is told. The experiment passes if P0 and P1 hold; P2 and P3
  are reported with their numbers whichever way they fall. Every score on the newly covered weeks is
  in-sample, because the refit trains on them, and is labelled so.
benchmark: >-
  The 2026-10 arm R bundle of experiment 740 (`model_release` 0, training cut-off 2026-09-30 20:30
  UTC) at the same fixture origins; for series 28's bias, experiment 740's arm R backtest.
row_set_id: not_applicable_bundle_export
metric: >-
  Largest absolute difference between the bundle's stored fixtures and the standalone reference
  forward pass (share of capacity); mean absolute difference of the day-ahead median between the two
  bundles (points of capacity); CRPS over NGED's 13 delivery levels and the median's mean error in
  MW against cleaned readings over the newly covered weeks (in-sample).
---

**Planned; no fit has run.** The maintainer approved this task through the manager on 2026-12-08.
Production issue 1741 records that the bundle of experiment 740's arm R (training cut-off
2026-09-30 20:30 UTC) is too old to serve.

## Plan

- **Recipe.** Experiment 740's arm R, unchanged: the lag-enabled mixture density network of
  experiment 669, seeds 0 and 1, series 28 right-signed (negated from experiment 607's grid),
  the same 37 lag-free columns, 3.5-hour lags, 14 thermal-lag and solar-gain columns, and the
  same CAMS handling (the two previous-day CAMS columns set to zero at inference, as the 2026-10
  bundle does). Only the refit time, and the input files that must reach it, change.
- **Interpolation of the ensemble inputs.** Experiment 740 read the ensemble summaries built by
  experiment 633's frames, which use `_upsample_nwp_to_half_hourly`, whose steps the standing rule
  of 2026-12-05 calls step-held. This experiment keeps that interpolation, because the maintainer
  asked for an exact refit, so the standing rule on smooth ensemble inputs does not apply.
- **Gate P0 before any refit.** Rerun experiment 740's phase B capture and export for the 2026-10
  refit on the upgraded stack, prediction only, from arm R's stored networks, writing to this
  experiment's data folder and never to experiment 740's. Compare every golden fixture with the
  stored bundle. Stop and report if the input matrices differ or the outputs differ by more than
  about 1e-6 of capacity.
- **Refit time.** The latest first-of-day that the inputs support, recorded in the manifest. The
  ensemble summaries of experiment 774 reach 2026-12-07, its ERA5 box 2026-12-02 23:00 UTC, and its
  CAMS tables 2026-12-03 00:00 UTC. Experiment 774 refitted the Primaries at 2026-12-08 00:00 UTC
  with readings to 2026-12-07 20:30 UTC. The grid supply point inputs (ensemble summaries at the
  nodes, thermal-lag tables, expected-weather tables, raw matrices) are rebuilt from the same local
  weather store with experiment 633's scripts, redirected to this experiment's folder.
- **Training data.** Pre-training rows are the stored table ending 2026-07-31, as in experiment
  774. Fine-tuning reads the 730 days before the cut-off.
- **Export.** Bundle format 2, NGED's 13 delivery quantile levels, `model_release` 1, golden fixtures
  at 5 origins, `reference_check.py`, from a clean commit.
- **Compute.** Two seeds, one GPU process at a time (at most 12 GB), cores 16 to 23, every command
  in a memory-capped `systemd-run` scope. Estimated under 0.5 GPU-hours, stop line 2.
- **Standing practices.** Cleaned data with `substation_zero` half-hours dropped; origin-time inputs
  checked by a test; fitted weights and loss histories saved in the data folder, never in git. The
  Primary cut at D15 and D18 and the load-shift reporting do not apply. Nothing is installed in
  nged-substation-forecast or AWS.
