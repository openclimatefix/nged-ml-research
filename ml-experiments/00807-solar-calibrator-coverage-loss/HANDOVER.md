# Experiment 807 code: handover

The specification is `docs/ml-experiments/00807-solar-calibrator-coverage-loss/result.md`. This
folder holds the code only. Nothing in it has run on real data.

## Order of work

1. Export `DATA_PATH_INTERNAL`, then run every step through `e00807_phases.sh` (`.venv/bin/python`,
   cores 20-25, a capped systemd scope per worker with 6G and no swap, CPU only). Real runs set
   `E00807_REAL_RUN=1` themselves, and every writer refuses the real folder without it.
2. `e00807_phases.sh checks_cheap` runs the cheap checks and writes the folder fingerprints of the
   795, 796, and 806 folders (first).
3. The manager records `review/code_review.json` with `ml-experiments/gate_record.py`. Then
   `e00807_phases.sh --smoke smoke` runs every arm for two epochs on one farm in
   `.claude/scratch/807-smoke`: the fold 2026-04 trains on the rows of 2025-08 onward, and the
   predictions and scoring read the validation month 2026-02 (inside that fold's stopping window),
   never a test month. The smoke run covers the A2 pass for that farm, the selection, V-trail, the
   checks, the folder check, and the scorer; its cloud list Tc is the validation month, and it forms
   no verdict.
4. The manager records `review/fixed_code_review.json` and `review/smoke_review.json`. Each holds the
   SHA-256 of every `*.py` of this folder under `scripts`; editing any `.py` afterwards makes every
   marker stale (exit 5).
5. Phases in order: `a2_predict`, `fit_cmed`, `select_fit`, `select`, `fit_deciding`, `trail`,
   `step1`, `checks_data`, `score_dev`, `score_confirm`, `verify_folders`. The folder check runs
   just before `score_dev` and `score_confirm`, because the controls the verdict reads include it,
   and again last. Every phase after the smoke test needs both `fixed_code_review` and
   `smoke_review`.

## Exit codes

3 failure, 5 review marker missing or stale, 8 CPU stop line (5.0 CPU-process-hours; the launcher
warns at 4.0), 75 and 76 pass through from the GPU guard. No process uses the GPU.

## Modules

- `e00807_common.py`: paths, constants, the arm table, the environment assertion, folder
  fingerprints of the 795, 796, and 806 data folders, the time log.
- `e00807_a2_predict.py`: the prediction-only pass of the 26 A2 refits at 13 levels, with the known
  answer against stored A2.
- `e00807_rows.py`: calibration rows, cloud columns, the Tc rule, the V-clean filter, V-recent
  weights, the permuted placebo.
- `e00807_calibrator.py`: the network, the losses F1a to F4, the clip, the fit loop.
- `e00807_fit.py`: all fitted arms and seeds with atomic writes.
- `e00807_stats.py`: the statistics, the contrasts (seed 807), and the V-trail rescaling.
- `e00807_score.py`: the parts of scoring and the verdict code.
- `e00807_checks.py`: the checks, including the CPU projection from the time log.

## Row sets and night rule

- R0 is every row with the sun above the horizon (apparent elevation above 0 degrees). The
  calibrator is trained, stopped, and scored on R0, and the verdict reads R0. R5 (the sun at least
  5 degrees up) is 806's row set; the facts files carry `r5_arm_table` and `r5_contrasts` as the
  secondary table, and the A2S known answer against experiment 796 reads R5.
- Rows with the sun at or below the horizon are not rows. The serving rule is zero quantiles
  (`rows.zero_at_night`, after experiment 668's night clamp).
- `by_elevation_band` in the facts files reports every arm and reference for the bands 0-5, 5-15,
  15-30, and above 30 degrees. There is no separate low-sun phase.
- V-clean drops exact-zero rows only where the sun is at least 5 degrees up.
- Step 1 counts the R0 rows present in the stored E0, A2, and A2S tables and fails (exit 3) if the
  stored E0 table lacks more than 0.1% of R0 in any month. The same count for A2 and A2S is
  recorded, and a lacking table is replaced: A2 by the re-predicted 11-level table
  (`a2_levels/stored_levels/`), A2S by experiment 796's rule applied to that table.

## Scoring notes

- Experiment 806's stored C-med covers R5 rows only, so it is scored on R5 (`r5_arm_table`,
  `control_806`); the rebuilt 13-level C-med is the primary control on R0.
- The stored E0, A2, and A2S tables are capped at 1.0 times `new_mw`, so the 1.025 clip leaves them
  unchanged (`reference_clip_note`, `reference_max_q99_over_new_mw` in the facts files).
- `a2s_rebuild_check` compares A2S rebuilt from the re-predicted A2 with the stored A2S on the rows
  both hold (tolerance 5e-4 of `new_mw`). The trailing factors of A2S, and of V-trail, are fitted on
  rows with the sun at least 5 degrees up (experiment 796's `daylight_rows`) and applied to every
  R0 row.
- C-med-806clip is scored against C-med on its two folds (`clip_diagnostic_Cmed_806clip`).
- The placebo of the test month can read cloud from later runs of the same month, as the plan
  registers; this can only help the placebo, so a cloud claim stays conservative.
- Step 1 reads A2's coverage on the fold 2026-11 (a reference arm that experiments 795 and 806
  already scored), not an outcome of the confirmatory arms.
- Coverage conditions are tested under the 1.025 clip and the 1.0 clip on Y, on K, and in the
  leave-one-farm-out values.

## Known points for the reviewer

- The soft share with tau 0.01 biases hard coverage up by about 3.5 points when the band scale is
  0.04, so the positive control uses a noise scale of 0.08 with 200,000 rows.
- The cloud verdict maps no row to an interval above 0 whose lower bound is within the margin; the
  code reports `inconclusive` and a note.
- Step 1 does not compute C-med coverage on its own training rows.
- Tests that need `torch` import it with `pytest.importorskip`.
