---
id: "00776"
slug: gsp-arm-r-refit-2026-12
title: >-
  Can the grid supply point neural network of experiment 740's arm R be refitted on readings up to
  December 2026 and exported as a format-2 bundle that reproduces its own golden fixtures?
theme: production-reference-and-best-guess
also_relevant_to: []
status: finished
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
  Refitting the lag-enabled demand network at the two grid supply points (series 27, Walpole 132kV,
  and series 28, Bicker Fen 132kV, with series 28 right-signed throughout) on readings up to the
  latest day that the cleaned power, ECMWF ensemble, ERA5, and CAMS inputs support, with experiment
  740's arm R recipe unchanged, gives a bundle that reproduces its own golden fixtures and whose
  day-ahead forecasts stay close to the 2026-10 bundle's.
prediction: >-
  Written before any fit. P0: on the upgraded dependency stack (nged-ml-research PR 498), a rerun of
  experiment 740's capture and export for the 2026-10 refit reproduces the stored golden input
  matrices exactly and the outputs to within about 1e-6 of capacity. P1: `reference_check.py`
  reproduces the new bundle's fixtures (inputs and raw outputs to 1e-5, quantiles to 2e-5 of
  capacity). P2: on the five fixture origins, the new bundle's day-ahead median differs from the
  2026-10 bundle's by less than 2 points of capacity on average over the two series. P3: series 28's
  median bias over the newly covered weeks is within 5 MW of zero (experiment 740 found about 13 MW
  too high on the 12 backtest months, so this one can fail).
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
verdict: partly supported
best_arm: >-
  Not applicable (one recipe, two seeds). Reference check passed; gate P0 reproduced experiment
  740's fixtures with a largest difference of 0.
headline: >-
  The 2026-12 grid supply point bundle (refit time 2026-12-08 00:00 UTC) reproduces its own golden
  fixtures, but its day-ahead median differs from the 2026-10 bundle's by 17.9 points of capacity at
  series 27 and 4.2 at series 28, and series 28's median bias is -7.3 MW, not within 5 MW of zero.
lessons: >-
  The refit ran in about 8 minutes of wall-clock time (about 6.5 on the GPU) once the inputs
  existed. The two review markers of experiment 740 hash its whole closure, so any dependency
  upgrade invalidates them, and a rerun needs a marker written for the new folder.
take_home_message: >-
  The grid supply point forecast for Walpole 132kV (series 27) and Bicker Fen 132kV (series 28) now
  has a bundle refitted on readings up to 7 December 2026 instead of 30 September 2026. The new
  weights agree with their own stored examples, but their day-ahead median is far from the 2026-10
  bundle's at Walpole (17.9 points of capacity), and the comparison with readings is on training
  data, so it shows no forecasting skill.
advice:
  - >-
    Do not install the 2026-12 bundle on the strength of this experiment alone: the day-ahead median
    moved by 17.9 points of capacity at series 27 against the 2026-10 bundle, and nothing here says
    which bundle is closer to the truth out of sample (Comparison with the 2026-10 bundle).
  - >-
    Score the October and November origins before adopting, because only the first week of December
    was run (Comparison with the 2026-10 bundle).
production_status: candidate
adopted_in: none
---

**This experiment refitted the grid supply point neural network of experiment 740's arm R on
readings up to 7 December 2026 and exported it for the live service.** The live service reads a
bundle: trained weights, input scalings, and example forecasts ("golden fixtures") that a separate
re-implementation must reproduce. The bundle in use was fitted on readings up to 30 September 2026
([experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md), a retrain after the
series 28 sign repair). We reran experiment 740's recipe unchanged, with the refit time at
2026-12-08 00:00 UTC, for two grid supply points: series 27 (Walpole 132kV) and series 28 (Bicker
Fen 132kV, right-signed throughout). The bundle passes the check that decides whether it is
internally consistent, but its forecasts differ from the October bundle's by more than we predicted.

**The verdict is partly supported: P0 and P1 held, P2 and P3 failed.** P0 held: on the upgraded
dependency stack, a rerun of experiment 740's export reproduced its stored fixtures exactly (largest
difference 0). P1 held: `reference_check.py` passes on the new bundle. P2 failed: the day-ahead
median differs from the 2026-10 bundle's by 17.9 points of capacity (percentage points of each
series' capacity) on average at series 27 and 4.2 at series 28, against a predicted 2. P3 failed on
the one week we measured (untested on October and November): series 28's median bias is -7.3 MW on
the five fixture origins and -6.8 MW on all seven December origins, both in-sample, outside the
predicted 5 MW and of the opposite sign to experiment 740's +13 MW.

## Comparison with the 2026-10 bundle

**The new bundle's median error against cleaned readings is smaller than the old bundle's, but the
new bundle trained on these half-hours.**

Both bundles forecast the five December fixture origins (2026-12-01, 03, 04, 05, and 07) from the
same raw inputs. The 2026-10 bundle's weights read the new bundle's raw columns, scaled with the
2026-10 bundle's own standardisers, and the new bundle's expected-weather rows (the October bundle
holds none for these dates). Error is against the cleaned readings (right-signed), in MW.

| Series                  | Bundle  | Mean absolute error of the median | Median bias of the median | Mean pinball loss over 13 levels |
| ----------------------- | ------- | --------------------------------- | ------------------------- | -------------------------------- |
| 27 (Walpole, 384 MW)    | 2026-10 | 66.9                              | +29.1                     | 17.4                             |
| 27 (Walpole, 384 MW)    | 2026-12 | 40.8                              | -14.8                     | 11.2                             |
| 28 (Bicker Fen, 171 MW) | 2026-10 | 22.2                              | -4.9                      | 5.3                              |
| 28 (Bicker Fen, 171 MW) | 2026-12 | 20.8                              | -7.3                      | 4.5                              |

- **What the table counts.** The 890 half-hours of each series that have a cleaned reading; bias is
  the median of forecast minus reading, so a positive value means the forecast is too high.
- **The new bundle is in-sample.** Every fixture origin lies inside the fine-tune window, so the
  2026-12 weights trained on most of these half-hours. The new bundle's lower error says nothing
  about next week's skill. The old bundle is out of sample here, and its inputs lie beyond its last
  offset knot, so some of the difference may come from that extrapolation; we did not test that.
- **Day-ahead difference.** Over the 240 day-ahead half-hours of each series, the mean absolute
  difference of the median is 17.9 points of capacity at series 27 (mean signed -17.9, largest 81.0)
  and 4.2 at series 28 (mean signed -1.1, largest 23.8).
- **Series 28 bias on all December origins.** The stored test-month predictions (7 origins, 1,246
  rows) give a median bias of -6.8 MW at series 28 and -15.7 MW at series 27.
- **Only the first week of December was scored.** The October and November origins that the refit
  newly covers were not run, so P3 is judged on seven origins, not on the newly covered weeks.

## Checks

- **Gate P0.** `gate_export.sh` reran experiment 740's capture and export for the 2026-10 refit on
  the upgraded stack. Every golden fixture (inputs and outputs) is identical to the stored bundle's.
- **Reference check.** `reference_check.py` prints PASSED on the new bundle (tolerances 1e-5 for
  inputs and raw outputs, 2e-5 of capacity for quantiles).
- **Review gate.** Experiment 740's GPU phases refuse to run unless a review marker's hashes match
  its folder, its closure modules, and `src/studies`, and the dependency upgrade changed those
  files. Two read-only Sonnet reviewers examined the changed hunks (`gate_verdict.md`,
  `gate_verdict_2.md`). The first reported not pass on one hunk of `e00087_offset.py` that changes a
  path. The second found no call path from this experiment to that hunk. On that basis the
  maintainer approved, in chat on 2026-12-09, a marker written for experiment 776's own review
  folder.
- **Code review.** One Sonnet review of the code found faults that are fixed: the test window must
  be set explicitly, the smoke month was not patched, the gate comparison ignored `NaN` positions
  and JSON bytes, and the finalise script lacked assertions.
- **Hidden-power leakage gate.** Not run.
- **Loss histories.** Saved under the data folder (`arm_R/work/gsp/loss_history`); no loss plot is
  drawn.
- **Triggers fired:** none of the audit triggers applies to a refit export with no control or
  contrast. Two predictions failed, and we did not test an explanation.
- **Mid-month refit.** Experiment 669's backtest validated refits at the first of the month only, so
  the configuration of a refit on 8 December has not been backtested.

## Method

- **Recipe.** Experiment 740's arm R unchanged: the lag-enabled mixture density network, pre-trained
  on the stored pseudo-run table that ends 2026-07-31, step 2 with mixer seed 12345 and frozen
  encoders, fine-tuned with a 90-day half-life on the 730 days before the cut-off, 3.5-hour lag cap,
  3-day embargo, 30% lag dropout, seeds 0 and 1, 13 delivery quantile levels. The two previous-day
  CAMS columns are real in training and zero at inference, as in the 2026-10 bundle.
- **Interpolation of the ensemble inputs.** Experiment 740 read ensemble summaries built by
  [experiment 633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md)'s
  frames, which use production's `_upsample_nwp_to_half_hourly`, a smooth interpolation, not a step
  hold.
- **Refit time.** 2026-12-08 00:00 UTC, with the training cut-off at 2026-12-07 20:30 UTC. The refit
  time follows [experiment 774](../00774-primary-substation-nn-v1-refit-2026-12/result.md) and its
  observed readings, which end at 2026-12-08 02:00 UTC. The CAMS tables ended 2026-12-03, so CAMS
  was topped up to 2026-12-08 00:00 UTC from the Atmosphere Data Store with experiment 774's fetch
  script; the new raw files sit in the shared CAMS folder. ERA5 reaches 2026-12-02 23:00 UTC.
- **Patches.** `e00776_run.py` redirects experiment 740's root, the refit function, and the fold
  start at runtime, so no earlier experiment's code changed.
- **Compute.** Pre-training 109 s, step 2 100 s, fine-tune 93 s, the 13-level readout 90 s, and the
  origin test 86 s: about 8 minutes of wall-clock time and 0.1 GPU-hours, against a stop line of 2.
- **Export.** Bundle format 2, `model_release` 1, five fixture origins, `reference_check.py`, from a
  clean commit (no dirty tracked files). `e00776_finalise.py` rewrites the refit time and cut-off
  fields, because experiment 740's exporter writes the first of the month.
- **Measurement.** `e00776_compare.py` produced the comparison above.

## Files

- `ml-experiments/00776-gsp-arm-r-refit-2026-12/`: `e00776_inputs.py` (inputs), `e00776_run.py`
  (fit, bundle, review markers), `e00776_finalise.py`, `e00776_compare.py`, `gate_export.sh`,
  `gate_compare.py`, `scoped.sh`, `smoke.sh`, `fit_all.sh`, `gate_verdict.md`, `gate_verdict_2.md`.
- Data folder `data/ml-experiments/00776-gsp-arm-r-refit-2026-12/`: `bundle/2026-12/` (the bundle,
  5.8 MB), `compare.json`, `gate/`, `arm_R/`, `logs/`.
