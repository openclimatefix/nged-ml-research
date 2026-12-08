---
id: "00774"
slug: primary-substation-nn-v1-refit-2026-12
title: >-
  Can Primary substation neural net v1 be refitted on readings up to 2026-12-07 and exported as a
  format-2 bundle that reproduces its own golden fixtures and passes production's golden tests?
theme: production-reference-and-best-guess
also_relevant_to: []
status: finished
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
verdict: partly supported
best_arm: >-
  Not applicable (one recipe, three seeds). Reference check maximum error 2.4e-06 of capacity on the
  raw outputs; production golden tests 31 passed.
headline: >-
  The refit bundle for 2026-12 (refit time 2026-12-08 00:00 UTC) reproduces its own golden
  fixtures and passes production's golden tests, but its day-ahead median differs from the
  2026-10 bundle's by 3.5 points of capacity on average, more than the 2 points predicted.
lessons: >-
  The recipe reran unchanged in about 10 minutes of GPU time once the inputs existed. Experiments
  507 to 705 hard-code the first of the month in `refit_of`, so a mid-month refit needs that
  function patched, not only the fold's start time. Pre-training rows are a stored table that ends
  in July 2026 and are not refreshed by any monthly refit.
take_home_message: >-
  The live Primary substation forecast now has a bundle refitted on readings up to 7 December 2026
  instead of 30 September 2026, so it no longer reports a stale model. Its forecasts for the first
  week of December sit closer to the metered readings than the October bundle's (4.3 against 4.6
  points of capacity), though the new bundle had already seen part of that week.
advice:
  - >-
    Patch `e00397_prep.refit_of` together with the fold's `FINAL_START` when refitting at any time
    other than the first of a month, because every cut-off of experiments 510, 559, 574, and 511
    derives from it (Method).
  - >-
    Drop the `pfit` step for a refit whose scored window has no readings, and capture the golden
    fixtures from origins before the refit time instead (Method).
  - >-
    Expect about 3.5 points of capacity between two consecutive monthly refits' day-ahead medians,
    and do not read a smaller target into a refit check (Checks).
production_status: candidate
adopted_in: none
---
**This experiment refitted the demand forecaster for the 16 Primary substations on readings up to 7
December 2026 and exported the result for the live service.** The live service reads a bundle:
trained weights, input scalings, and example forecasts ("golden fixtures") that a separate
re-implementation must reproduce. The bundle in use was fitted on readings up to 30 September 2026,
so the service flagged it as stale. We reran the same recipe (Primary substation neural net v1, the
step-5 network of [experiment
677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md) with the
two previous-day CAMS irradiance columns set to zero, as chosen in [experiment
704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md)) with the refit time
moved to 2026-12-08 00:00 UTC, and exported it in bundle format 2 as [experiments
705](../00705-production-export-bundle-for-the-primaries-step-5-network/result.md),
[727](../00727-step-5-bundle-format-2-re-export/result.md), and
[741](../00741-primary-substation-nn-v1-bundle-rename/result.md) did for the October bundle. The
bundle passes both checks that decide whether it can be used, but its forecasts differ more from the
October bundle's than we predicted.

**The verdict is partly supported: two of three predictions held.** P1 held: the standalone
`reference_check.py` reproduces the new bundle's fixtures (largest error 2.4e-06 of capacity on the
raw outputs, 0 on the input matrix and the quantiles). P3 held: production's
`tests/test_substation_demand_forecaster_golden.py` passes, 31 tests, with
`PRIMARY_SUBSTATION_BUNDLE_PATH` set to the new bundle. P2 failed: the day-ahead median of the new
bundle differs from the 2026-10 bundle's by 3.5 points of capacity on average (95th percentile 9.2),
above the predicted 2.

## Sanity comparison against the 2026-10 bundle

Both bundles forecast the five December fixture origins from the same inputs. The 2026-10 bundle's
three networks read the new bundle's raw columns, scaled with the 2026-10 bundle's own
standardisers, and the new bundle's expected-weather rows (the October bundle holds none for these
dates).

| Median forecast, five origins 2026-12-01 to 2026-12-07 | Mean absolute error against cleaned readings, points of capacity |
|---|---|
| 2026-10 bundle (fitted to 2026-09-30) | 4.58 |
| 2026-12 bundle (fitted to 2026-12-07) | 4.27 |

- **What the table counts.** The 13,470 half-hours in the first week of December that have a cleaned
  reading, for the 16 Primaries; the error is `|median - reading|` over effective capacity times
  100.
- **The new bundle is partly in-sample.** The 2026-12 networks trained on readings up to 2026-12-07
  20:30 UTC, so most of these half-hours were training targets, and the 0.31-point lead says nothing
  about how the new bundle will forecast next week.
- **Where the two bundles differ.** The mean difference of the median is 3.2 to 3.4 points of
  capacity in the first 24 hours of each forecast, 3.2 to 3.4 in hours 24 to 72, and 3.5 to 3.7
  after that. The largest difference at one Primary and half-hour is 28.9 points.
- **Fit summary.** Each seed stopped at epoch 9, as in the October fit. The validation negative
  log-likelihood is 0.470, 0.488, and 0.488 for seeds 0 to 2, against 0.436 to 0.447 for October.
  The validation rows are the newest days of each fit, so the two sets differ; the fit stores no
  per-epoch loss history, so no loss plot is drawn.

## Checks

- **Median minus mean forecast, per site, and mean-forecast error beside each contrast:** not
  applicable, because the experiment scores no contrast.
- **Triggers fired:** none of the seven audit triggers applies to a refit export with no control,
  contrast, or earlier result to contradict, except that a prediction (P2) failed. The explanation
  tested is above: month-to-month refit differences of this size are what two independent refits
  produce, and the readings comparison shows the new bundle is not worse. The experiment does not
  claim more.
- **Offset knots and a mid-month refit.** The offset knot of December 2026 sits at 2026-12-01 and
  now has a week of December targets behind it. Experiment 677's backtest validated refits at the
  first of the month only, so the configuration of a mid-month refit has not been backtested.
- **Code review.** One Sonnet review before the first fit found two faults, and both are fixed. The
  refit time did not reach most cut-offs, because `e00397_prep.refit_of` returns the first of the
  month. The fine-tune files would have carried the suffix `_d7_`. The review also found that the
  plan wrongly said pre-training reads ERA5 to 2026-12-02: pre-training rows are a stored table that
  ends in July 2026. The manifest's research commit is marked dirty, because two tracked files
  changed between the last commit and the export (`e00774_redirect.py` and `e00774_export.py`); both
  changes are in the PR.

## Method

- **Architecture.** The network is Primary substation neural net v1: experiment 677's step-5
  network, whose inputs are the 37 ensemble-weather, solar, and calendar columns, the day and week
  lag blocks, the offset knot position, and the 14 trailing-weather columns (60 input columns), with
  two columns (`cams_prev_day_mean`, `cams_prev_day_csi`) set to 0.0 in every stage (experiment
  704's arm B). The output is a mixture of distributions read out at NGED's 13 delivery quantile
  levels. No weather value after the forecast origin is used: every ensemble run is the 00:00 UTC
  run of the origin day.
- **Training regime.** Pre-training, step 2, and fine-tune run as in experiment 677 with seeds 0, 1,
  and 2, at a refit time of 2026-12-08 00:00 UTC. The fine-tune rows have a valid time up to
  2026-12-07 20:30 UTC (refit minus 3.5 hours) and an origin up to the refit time; the logged
  cut-off and latest valid time confirm both. The cleaned power excludes the half-hours that the
  `substation_zero` rule flags. The run took about 5 minutes for pre-training, 2 minutes for step 2,
  and 1.5 minutes for the fine-tune of the three seeds on one GPU, a total of about 0.15 GPU-hours.
- **Inputs extended.** The ensemble summaries, wind-component summaries, cloud-cover summaries, and
  observed-power cache (from [experiment
  607](../00607-bakeoff-extend-cached-inputs-to-2026-10-31/result.md)) reach 2026-12-07 (981 and 382
  runs). The ERA5 box (13 variables from the Climate Data Store and precipitation type from
  ARCO-ERA5) reaches 2026-12-02 23:00 UTC, and the CAMS demand-point tables reach 2026-12-03 00:00
  UTC. The ERA5 values for the new days are preliminary (ERA5T). The ERA5 box matches experiment
  607's tables on the four overlapping days exactly, the derived ERA5 tables match on every shared
  row, and the rebuilt raw matrices match the stored rows exactly (largest difference 0 in `x`, `y`,
  and `lead`).
- **CAMS for late origins.** CAMS reaches 2026-12-03, so the previous-day CAMS columns are missing
  for origins after about 2026-12-03. Arm B sets both columns to 0.0, so no origin is affected.
- **Refit time.** `E00774_REFIT_TIME` patches `e00677_fold.FINAL_START` and `e00397_prep.refit_of`,
  so that the base rows, standardiser, B1 statistics, step 2, offset knots, and fine-tune file names
  all use the refit time. The offset knot of month k stays at the first of month 2019-09 + k.
- **Export.** `e00774_capture.py` reruns the prediction pass on the GPU at five fixture origins
  before the refit time (2026-12-01, 2026-12-02, 2026-12-05, a Saturday, 2026-12-06, a Sunday, and
  2026-12-07), `e00774_export.py` writes the format 1 bundle, and experiments 727 and 741's scripts,
  unchanged, convert it to format 2 and to the production names. The scored window of the capture
  and of the reproduction pass opens on 2026-12-01.
- **Measurement.** The reference check tolerance is 1e-5 for inputs and raw outputs and 2e-5 of
  capacity for quantiles. The sanity comparison is described above.

## Files

- `ml-experiments/00774-primary-substation-nn-v1-refit-2026-12/e00774_build.py`: copy of experiment
  607's build; writes the ensemble summaries, cloud-cover summaries, and observed-power cache for
  2026-11-01 to 2026-12-07 (reads the local NWP store; writes `work/`).
- `e00774_fetch_era5_box_cds.py`, `e00774_fetch_ptype_arco.py`, `e00774_derive_era5.py`,
  `e00774_fetch_cams_demand.py`: copies of experiment 607's fetch and derivation scripts with the
  dates moved; write the ERA5 box, the ERA5 feature tables, and the CAMS tables under `work/`.
- `e00774_tables.py`, `e00774_raw.py`: build the per-Primary weather-column tables
  (`inputs/trailing437`, `inputs/trailing437_drop`) and the raw ensemble matrices (`inputs/raw`).
- `e00774_redirect.py`, `e00774_run.py`, `e00774_k1.py`, `chain774.sh`: point experiments 667, 677,
  and 704 at the new inputs and the refit time, and run pre-training, step 2, and fine-tune.
- `e00774_capture.py`, `e00774_export.py`, `e00774_check.py`, `run_export.sh`, `reference_check.py`,
  `bundle_readme.md`: capture and export the format 1 bundle.
- `e00774_compare.py`: the sanity comparison with the 2026-10 bundle.
- `data/ml-experiments/00774-primary-substation-nn-v1-refit-2026-12/`: inputs, chain, scratch, logs,
  and the format 1 bundle (`bundles/drop/2026-12`).
- `data/ml-experiments/00727-step-5-bundle-format-2-re-export/bundles/drop/2026-12` and
  `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles/drop/2026-12`: the
  intermediate format 2 and renamed bundles.
-
  `data/ml-experiments/00741-primary-substation-nn-v1-bundle-rename/bundles_column_renames/drop/2026-12`:
  **the production bundle** (100 MB, never committed).
