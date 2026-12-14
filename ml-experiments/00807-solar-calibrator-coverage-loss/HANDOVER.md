# Experiment 807 code: handover

The specification is `docs/ml-experiments/00807-solar-calibrator-coverage-loss/result.md`. This
folder holds the code only. Nothing in it has run on real data.

## Order of work

1. `uv`-free setup: export `DATA_PATH_INTERNAL`, then run every step through `e00807_phases.sh`
   (it uses `.venv/bin/python`, cores 20-25, a capped systemd scope, and CPU only).
2. `e00807_phases.sh checks_cheap` runs the synthetic known answers, the positive control, the q05
   gradient, the verdict mapping, the step oracle, the parameter counts, and the environment check.
3. A reviewer writes `review/code_review` (ending in `PASS`). `e00807_phases.sh --smoke smoke` then
   runs one farm at one month in `.claude/scratch/807-smoke`.
4. After the review of the smoke run and the fixed code, the reviewer writes `review/smoke_review`
   and `review/fixed_code_review`. Each holds a line `code_sha256: <hash>` from
   `e00807_phases.sh hash` and ends in `PASS`. Any edit to a `.py` file makes both stale (exit 5).
5. Phases in order: `a2_predict`, `fit_cmed`, `select_fit`, `select`, `fit_deciding`, `trail`,
   `step1`, `checks_data`, `score_dev`, `score_confirm`, `verify_folders`.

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

## Known points for the reviewer

- The soft share with tau 0.01 biases hard coverage up by about 3.5 points when the band scale is
  0.04, so the positive control uses a noise scale of 0.08 with 200,000 rows.
- The cloud verdict maps no row to an interval above 0 whose lower bound is within the margin; the
  code reports `inconclusive` and a note.
- Step 1 does not compute C-med coverage on its own training rows.
- Tests that need `torch` import it with `pytest.importorskip`.
