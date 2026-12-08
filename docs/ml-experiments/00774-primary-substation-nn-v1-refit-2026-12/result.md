---
id: "00774"
slug: primary-substation-nn-v1-refit-2026-12
title: >-
  Can Primary substation neural net v1 be refitted on readings up to 2026-12-07 and exported as a
  format-2 bundle that reproduces its own golden fixtures and passes production's golden tests?
theme: production-reference-and-best-guess
also_relevant_to: []
status: planned
kind: other
size: >-
  Complex data build, simple model. (1) It stores a refitted set of three networks and a bundle;
  (2) one design is defensible, because the task fixes the recipe of the 2026-10 bundle; (3) it
  patches the input paths and the cut-off of a pipeline that spans experiments 397, 437, 510, 574,
  591, 667, 677, 704, 705, 727, and 741. It touches no serving path and no degradation rule.
  Reviews: one Sonnet code review before the first fit, one Sonnet review of the write-up and PR.
hypothesis: >-
  Refitting Primary substation neural net v1 (arm B of experiment 704: the step-5 network of
  experiment 677 with the two previous-day CAMS columns set to zero) on the readings up to
  2026-12-07 with experiment 677's unchanged recipe gives a bundle whose forecasts for the 16
  Primaries stay as plausible as the 2026-10 bundle's, and that production's golden tests accept.
prediction: >-
  Written before any fit. P1: `reference_check.py` reproduces the new bundle's fixtures (inputs and
  raw outputs to 1e-5, quantiles to 2e-5 of capacity). P2: on the five fixture origins, the new
  bundle's day-ahead median differs from the 2026-10 bundle's by less than 2 points of capacity on
  average over the Primaries. P3: production's `tests/test_substation_demand_forecaster_golden.py`
  passes with `PRIMARY_SUBSTATION_BUNDLE_PATH` set to the new bundle.
decision_rule: >-
  Descriptive. The experiment scores no contrast and adopts nothing. It passes if P1 and P3 hold;
  P2 is a sanity check, and a larger difference is reported and examined, not hidden.
benchmark: >-
  The 2026-10 bundle (experiment 741's column-renamed export) at the same fixture origins.
row_set_id: not_applicable_bundle_export
metric: >-
  Largest absolute difference between the bundle's stored fixtures and the standalone reference
  forward pass; mean absolute difference of the day-ahead median between the two bundles, in
  points of capacity.
---
**This experiment refits the first production demand network for the 16 Primaries on the newest
readings and exports it for the live service.** The live service reads a bundle of trained weights,
standardisers, and golden fixtures. The 2026-10 bundle is stale, so we repeat experiment 677's
step-5 recipe with experiment 704's arm B at a refit time of 2026-12-08 00:00 UTC.

## Plan

- **Refit time and cut-off.** The refit time is 2026-12-08 00:00 UTC, the maintainer's change from
  the first of the month. Training targets have a valid time up to 3.5 hours before it, and origins
  up to it. `refit_month` stays "2026-12". The offset knots of experiment 677 stay at the first of
  each month from 2019-09, so the December knot has a week of December targets behind it. Experiment
  677's backtest validated month-start refits only, so this configuration has not been backtested.
- **Data.** Cleaned power reaches 2026-12-08 02:00 UTC and ECMWF ENS runs reach 2026-12-07. ERA5 and
  the CAMS tables reach 2026-12-02 and 2026-12-03, because ERA5 arrives about 5 days late. Experiment
  677's pre-training rows are a stored table that ends in July 2026, and its fine-tune rows read ENS
  weather and cleaned power up to the refit time, so the late ERA5 limits only the weather-column
  tables, whose CAMS columns arm B sets to zero.
- **Method.** `e00774_build.py`, `e00774_derive_era5.py`, `e00774_fetch_*`, `e00774_tables.py`, and
  `e00774_raw.py` extend the inputs of experiment 607, 667, and 704; `chain774.sh` runs experiment
  677's pretrain, step 2, and fit with arm B and the refit time; the export reuses experiments 705,
  727, and 741 with an explicit refit-time argument.
- **Standing practices.** Cleaned data everywhere; the D15 and D18 cut before 2025-03-01; models
  saved in the experiment's data folder; no leaderboard post; no scoring of 2026-07 onwards beyond
  the fixtures.
