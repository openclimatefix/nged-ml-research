---
id: "00812"
slug: solar-farm-nn-v1-bundle-2026-12
title: >-
  Can the solar forecast of arm A2 plus the V-clean calibrator be refitted at 2026-12-01 and exported
  as a format 2 bundle named "Solar farm neural net v1" whose 13 delivery quantiles are not
  overconfident on the last held-out months?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
  - metered-solar-farms
status: planned
kind: other
date: 2026-12-14
size: >-
  Anything else, full tier. (1) Stores 10 refitted A2 networks, 5 calibrator networks, their
  quantile tables, a climatology table per farm, and a bundle folder, all private in the data
  folder. (2) The brief fixes the recipe (A2 and V-clean), so one design is defensible for the fit;
  the pass limits of the calibration check are the one open design, and the plan fixes them before
  any held-out score is read. (3) Callers: this folder's scripts, which import experiments 666, 742,
  745, 791, 792, 795, 806, 807, and 808, the export script of experiment 785, and production's
  `contracts` and `ml_core` at the pinned commit. (4) Touches no serving path and no degradation
  rule. (5) Changes no contract. Reviews: an Opus plan review, a read-only Opus reuse verdict file
  (`git diff` of the reused files, `pyproject.toml`, and `uv.lock` since the commits that
  experiments 795, 807, and 785 recorded), an Opus code review of the new scripts, an Opus review of
  the fixed code and the smoke test, one review of the write-up against the printed report, and a
  prose review. The manager records the markers.
hypothesis: >-
  The solar network of arm A2 (experiment 795: trained on analysis weather, fed ensemble weather),
  refitted at 2026-12-01 on the inputs of experiment 808, and read out at NGED's 13 delivery
  quantiles, followed by the V-clean calibrator of experiment 807 (the calibrator trained without
  exact-zero readings taken with the sun at least 5 degrees above the horizon), gives a release whose
  band is not overconfident on the last three held-out origin months: pooled over those months, from
  85% to 95% of readings fall inside the 5% to 95% band, and at most 1.5% fall above q99.
prediction: >-
  Written before any held-out score. Experiment 807 found V-clean's inside90 between 93.5% and 95%
  over its 14 origin months, so the three last held-out months read 91% to 95% inside the band, with
  0.5% to 1.5% of readings above q99 and 0.5% to 1.5% below q01. The cap binds on under 0.5% of
  half-hours. The shipped bundle reproduces its own golden fixtures to 1e-5 of the farm's `power_scale_mw`.
decision_rule: >-
  Fixed before any held-out score. Definitions. Rows are R0: every half-hour whose apparent solar
  elevation is above 0 degrees, as in experiment 807. A reading counts as inside the band when it
  lies between q05 and q95 inclusive. Every forecast scored is the five-seed mean of the calibrator
  after the ten-seed mean of A2, each seed and the mean capped at 1.025 times `power_scale_mw`, as
  experiment 807 does. The held-out months are the three origin months 2026-09, 2026-10, and
  2026-11 of experiment 807's out-of-fold V-clean tables, pooled and by month and by farm, scored
  once, with 95% block-bootstrap intervals (blocks of one week of valid time). Pass. The release
  passes if, pooled over the held-out months, (a) inside90 lies from 85% to 95%, (b) the share above
  q99 is at most 1.5% and the share below q01 is at most 1.5% (nominal 1%; the limits are looser than
  the wind release's 1.0% because the solar readings below q01 are bounded by 0), and (c) every
  held-out month has inside90 of at least 80%. The cap rate, the leave-one-farm-out values of
  experiment 807, the Dec 1 to 14 fortnight (below), and the per-lead-band numbers are reported and
  do not decide the verdict. Verdict map, in this order. `invalid` if a gate fails (the refit gate,
  the 13-level read-out gate, the fixture gate, or a leakage check); `supported` if (a), (b), and
  (c) hold; `partly supported` if (c) holds, inside90 is above 95% but at most 97%, and (b) holds
  (the band is too wide, which the maintainer prefers to too narrow); `not supported` if inside90
  is below 85% or either share in (b) is above its limit (overconfident); `inconclusive` for every
  outcome no earlier line matches. The bundle is exported whatever the verdict, and the page says
  plainly when it is not validated.
benchmark: >-
  Experiment 807's V-clean tables on the same rows (the release's own months), C-med rebuilt by
  experiment 807, and the month-by-half-hour climatology of each farm's cleaned power, built by
  experiment 785's `e00785_climatology.py`.
row_set_id: >-
  Held-out: R0 rows of the origin months 2026-09, 2026-10, and 2026-11 at the six metered solar
  farms (experiment 807's row set `solar_origins_2025-09_to_2026-11_v1`, last three months). Not
  comparable with the leaderboard.
metric: >-
  Share of readings inside the 5% to 95% band, below q01, above q99, and at the cap; daylight CRPS
  and the mean absolute error of the median in points of stored effective capacity (as experiment
  807 defines them); mean band width.
---

**This plan builds the first production bundle of the solar forecast, and its scientific question is
whether the release is overconfident.** The solar serving session asked for a format 2 bundle named
"Solar farm neural net v1" (component kind `solar_farm_nn_v1`, stages `weather_to_power` and
`calibrator`), refitted at 2026-12-01. The maintainer chose V-clean as the production calibrator on
2026-12-14. Nothing has run. No fit, download, or GPU job starts before the manager records the
review markers.

## What exists and what must be built

**Experiment 785's weights cannot be reused, so A2 is refitted.** Experiment 785's release refit is
the network of experiment 745's arm PM30, which trains on ensemble weather directly. Arm A2 is a
different network, trained on analysis weather (CAMS and ERA5) and fed ensemble weather when it
forecasts. Experiment 795's A2 fits stop at the refit of 2026-11-01 (10 seeds, 310 to 319), and
experiment 808 has since extended the analysis weather and the ensemble rows to 2026-11-30. A refit
at 2026-12-01 on the extended tables is therefore the only way to reach the release point. It costs
about 25 s per seed on the GPU (experiment 795's time log), so about 4 GPU-minutes for 10 seeds.

- **Reused unedited.** Experiment 795's `e00795_solar_fit.py` fit code (the network of experiments
  666 and 742, 20 epochs, a 61-day stopping window, a one-day gap, the 99.9th-percentile capacity
  scale of the 730 days before the refit), experiment 807's calibrator, rows, fit, and A2
  prediction code (`e00807_a2_predict.py`, `e00807_rows.py`, `e00807_calibrator.py`,
  `e00807_fit.py`), including its exact cleaning rule (`rows.drop_zero_rows`: remove rows with
  observed power exactly 0 where the sun is at least 5 degrees up, from the training and stopping
  rows), and experiment 785's `e00785_climatology.py`. The reuse verdict file checks each against the
  commit its own review marker names. **Experiment 807 is not merged yet, so this plan depends on
  its merge, or on its branch on `PYTHONPATH` for the reviewed run.** If 807's code changes after
  its reviews, the reuse verdict decides.
- **Built here.**
    1. `e00812_a2_release.py`: runs experiment 795's job list for refit 2026-12-01 only, with the
       paths of experiment 808's extended tables (the same move that 808's own scripts made on 791's
       and 795's builders). Output goes to this experiment's folder. It asserts that every training
       half-hour is before 2026-11-30 00:00 UTC and every training run is before 2026-12-01 00:00
       UTC.
    2. `e00812_calibrator_release.py`: builds the out-of-fold 13-level A2 tables for the months
       2024-10 to 2026-11 (experiment 807's stored tables for 2024-10 to 2026-10, and a prediction
       of the 2026-11 month from the 2026-11-01 refit on 808's extended ensemble rows), then calls
       experiment 807's fit for the V-clean arm at fold 2026-12 with 5 seeds.
    3. `e00812_calibration.py`: the held-out check and the figures below.
    4. `e00812_export_bundle.py`: the format 2 bundle, adapted from experiment 785's export with the
       names the maintainer decided (below).
    5. `reference_check.py`, shipped inside the bundle, adapted from experiment 785's.

## Design

**One release refit, two stages.** Stage `weather_to_power` is arm A2: 10 seeds, the 11 ensemble-mean
weather columns of experiment 792, divided by the farm's `power_scale_mw` (research's `new_mw`, the
99.9th percentile of cleaned power over the 730 days before the refit). Stage `calibrator` is
V-clean: 5 seeds, 13 delivery levels, 12 offsets plus the median fraction as inputs, 21 inputs and 12
outputs, and the same cap. Final megawatts are the quantiles multiplied by `power_scale_mw`.

**The cap is 1.025 times `power_scale_mw` on both stages.** The cap applies to each seed's table
and again after the seed mean, then the rows are sorted. Experiments 783 and 785 cap at 1.025 times
`new_mw`, which is what production's serving path should do; production's stored effective capacity
is a different number, 2% to 12% lower.

**The calibrator is applied to every half-hour with the sun above the horizon.** The calibrator was
trained, stopped, and scored on R0 (the sun above 0 degrees), so the bundle applies it on exactly
those rows. Rows with the sun at or below 0 degrees get zero quantiles, as experiment 668's night
clamp does.

**No new input column.** The calibrator's 21 inputs are A2's median divided by `power_scale_mw`,
A2's 12 offsets from the median, four ensemble spreads, the lead, the sun elevation, and two
day-of-year inputs. The bundle's `columns.json` lists each by its name. Before the export, the
worker sends the manager the list of names that the calibrator needs beyond A2's 11 columns (the
four spreads and the two day-of-year terms), so the solar serving session can confirm that
production's loader builds each. If any name cannot be built, the worker stops.

**The climatology fallback is clipped to [0, 1.025 times `power_scale_mw`] and then sorted.** Production
does this, whereas experiment 785's climatology clips only at 0. The export's climatology files keep
experiment 785's values, and `reference_check.py` applies the production clip and sort when it
assembles the fixture output, so the fixtures agree with production. The README states the rule.

**Manifest.** `model_release` is 0. `refit_month` is 2026-12. `refit_time_utc` is the training
cut-off, the latest cut-off of the two stages, and the manifest also records each stage's own
cut-off and rule. `built_utc` is separate. The manifest records the research commit, the
`library_versions`, a SHA-256 of each file, and no holiday calendar fields (the solar forecast uses
no holiday calendar).

## Closing the 15 open items of experiment 806's answers

Each item of the manager's file `solar_cmed_bundle_answers_2026-12-14.md` closes as follows.

| # | Item | How the bundle closes it |
|---|---|---|
| 1 | 13 delivery levels | A2 read at the 13 `DELIVERY_QUANTILES`; the calibrator has 12 offsets and uses `MEDIAN_INDEX` 6 (experiment 807's code); the 7-level shared-level known answer of experiment 807 is quoted |
| 2 | Cap | 1.025 times `power_scale_mw` on both stages, per seed and after the mean |
| 3 | Sun below 5 degrees | Calibrator on every half-hour with the sun above the horizon (R0); zero quantiles otherwise |
| 4 | Production's sun position | `reference_check.py` recomputes elevation and azimuth with production's `solar_position` and the bundle's `altitude_m` and `pressure_pa`, and prints the largest difference from pvlib's apparent values; the gate is at most 0.01 degrees, else the worker stops |
| 5 | Float32 humidity, precipitation, pressure | The fixtures use float64 inputs, as training and production do; the release scores state that the stored 807 tables were scored on float32-rounded inputs |
| 6 | Layout, manifest, hashes, library pins | Defined in the Design section above and written by the export |
| 7 | Stale-run lead | The fixtures include a stale-run origin (a run served on a later day), built as experiment 785's export builds it |
| 8 | Total cloud cover | Not an input of V-clean, so not in `columns.json` |
| 9 | Clip at 0 after the mean | Applied (harmless), and stated in the README |
| 10 | Night zeros and climatology | Night zeros as in item 3; climatology per farm by experiment 785's script, in `components/solar_farm_nn_v1/climatology/<time_series_id>.parquet` |
| 11 | Golden fixtures | `weather_to_power_inputs` and `weather_to_power_outputs_native` for four origins (summer, winter, clock change, stale run), plus calibrator input and output fixtures |
| 12 | Horizon-observed filter | Experiment 807's fold-2026-12 training and stopping rows are asserted to have valid time before 2026-11-30 00:00 UTC and run before 2026-12-01; if its row rule keeps any other row, the worker stops and asks |
| 13 | ERA5 versus ERA5T | The README of the bundle states that Open-Meteo's `era5` product could not be identified as final or preliminary from the stored files, and records the download dates of experiment 808 |
| 14 | Publication delays | Stated from experiment 795's page (CAMS 1 to 2 days, final ERA5 about 5 days) in the README, with the one-day gap the refit uses |
| 15 | Earliest build date | The refit at 2026-12-01 uses analysis weather to 2026-11-30, now available from experiment 808. The README states that a monthly build needs about 6 days after month end under final ERA5 |

## Gates before any quoted number

- **Refit gate:** the unedited fit script, run for refit 2026-11-01, seed 310, on torch 2.15.0 and
  the original paths, equals experiment 795's stored A2 table to 1e-4 of `new_mw`. Experiment 795 ran
  on the same torch version, so any larger difference stops the run.
- **Read-out gate:** A2 read at the 11 stored levels equals the stored tables of experiment 795 to
  1e-4 of `new_mw`; experiment 807's `a2_predict` known answer is repeated for the 2026-11 refit.
- **Calibrator gate:** the unedited V-clean fit for fold 2026-11, seed 0, equals experiment 807's
  stored seed table to 1e-4 of `new_mw`.
- **Extension gate:** the 2026-11 A2 prediction on 808's extended rows equals experiment 807's
  stored table on the rows both hold (808 already proved its overlap rows equal the stored ones).
- **Fixture gate:** `reference_check.py` recomputes every fixture from the raw columns of the
  fixture origins to 1e-5 of `power_scale_mw`.
- **Leakage check:** a test shows that every training half-hour of the release is before 2026-11-30
  00:00 UTC, every training run before 2026-12-01 00:00 UTC, and that the weather inputs of every
  scored row come from the run of that row's own origin.

## Calibration check

**The check reads three out-of-fold months that no refit trained on.** Experiment 807's V-clean
tables for the origin months 2026-09, 2026-10, and 2026-11 were each trained on months before the
fold, so they stand in for the release's behaviour on unseen months. The report gives inside90,
the share above q99, the share below q01, and the cap rate, pooled, by month, by farm, and by lead
band, with a 95% block-bootstrap interval, plus CRPS and the median's mean absolute error against
the climatology. **Leave-one-farm-out:** experiment 807's leave-one-farm-out values for V-clean are
quoted and labelled as experiment 807's, because refitting the release five more times would add no
information to the verdict. **First fortnight of December (supplementary, no verdict):** valid times
2026-12-01 to the end of the stored power, from the runs of 2026-11-27 to 2026-11-30 in experiment
808's ensemble rows, scored with the release itself. The refit cannot have seen these half-hours
(its training half-hours stop at 2026-11-30 00:00). Only four runs feed this fortnight, so the report
gives it as a count of rows and a coverage, with a wide interval.

## Compute and stop lines

- **Projection:** about 0.3 GPU-process-hours (the refit gate, 10 A2 seeds, and the smoke test) and
  about 1.5 CPU-process-hours (13-level prediction, the five calibrator seeds, the climatology, the
  fixtures, the scoring).
- **Stop lines:** 1.0 GPU-process-hours and 3.0 CPU-process-hours; the phases script stops and asks
  the manager at either. The GPU guard exits with code 75 at 3 or more compute processes.
- **Slot:** the worker asks the manager for cores; the plan assumes 4 cores, 12 GB for the A2 fit
  (experiment 795's cap), and 6 GB for the calibrator fits, each under `systemd-run`, with one BLAS
  thread, and `.venv/bin/python` on torch 2.15.0 from `uv sync --group gpu`.
- **Peak memory:** the scorer streams one fold and one seed at a time, at most 2 GB.
- **Order:** smoke test of every stage on real files and validation rows only (output to
  `.claude/scratch/`), then the phases `refit_gate`, `a2_release`, `a2_levels`, `calibrator_gate`,
  `calibrator_release`, `climatology`, `export`, `reference_check`, `score`, each checking its
  review marker first.

## Standing practices this plan follows

- It follows monthly refits, cleaned data (experiment 807's rule at the calibrator, and the
  `substation_zero` rule inside experiment 792's rows), saved models (every network's state and loss
  history in this experiment's folder), reused stored predictions as references, the per-phase time
  log, "fits starting" line to the manager, and no look-ahead in the weather.
- It departs from the experiment skill's practice of a climatology row per seed and from a
  pre-registered contrast between arms, because this experiment builds a release and compares no arms.
- The earlier `advice` lines about solar (cap at 1.025 times capacity, no cloud input, a coverage
  check beside CRPS) are followed. A synthetic world gallery is not needed: no data is simulated.

## Decisions of the manager (2026-12-14)

- **A2, not PM30.** The bundle holds A2 refitted at 2026-12-01 on experiment 808's inputs.
- **Levels.** 13 delivery levels, of which 12 are offsets, plus the median fraction `q50_frac`.
- **Cut-off.** `refit_time_utc` is the latest training cut-off of the two stages, `built_utc` is
  separate, and `training_cutoff_rule` states how each stage's cut-off is set.
- **Pass limits.** The limits in the decision rule stand. Experiment 807's V-clean numbers beside
  them: inside90 89.7% and 0.58% above q99 (the page quotes them from experiment 807's facts files).
- **Experiment 807's code.** It is imported unedited from its branch, pinned to one commit hash on
  `PYTHONPATH`, and the manifest records that hash as the research commit.
- **Slot.** CPU cores 20 to 23, and the GPU for the A2 refit when the guard admits the job.
- **New input names.** The calibrator's four ensemble spreads and two day-of-year terms are the only
  inputs beyond A2's 11 columns. The solar serving session confirms that production's loader builds
  them before the export.

## Files

- `docs/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/result.md`: this plan, then the
  write-up.
- `ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/`: the scripts named above, not yet written.
- Read, not written: experiment 795's `models/A2/`, `fits/A2/`, and `inputs/`; experiment 807's
  `a2_levels/`, `fits/Vclean/`, `seed_tables/Vclean/`, `models/Vclean/`, and facts files; experiment
  808's `inputs/` and `ens_extended/`; experiment 785's `bundle/2026-12/` layout and
  `e00785_export_bundle.py`. Paths are under `data/ml-experiments/` and are not committed.
- Written (private, never committed): `data/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/`.
