# Experiment 813 code: handover

The specification is `docs/ml-experiments/00813-solar-farm-nn-missing-weather-training/result.md`.

## State

- The plan passed the manager's Opus plan review (two rounds). The code is written and unit-tested
  (14 tests); a one-farm, one-epoch scratch run (`E00813_DATA_DIR=.claude/scratch/e813`) ran every
  arm, the fallback, and the scorer end to end. No number from it is quoted. No real fit has run.
- Not written yet: stage 2 (calibrator on the selected arm, December check), the figures, and the
  write-up. They follow the stage 1 result.
- Waiting for: the Opus code review, then the smoke test, then the manager's markers.

## Order of work

1. `e00813_phases.sh gate` (GPU, one fit), `fallback`, `fits` (arms A, B, C), `score`.
2. Stage 1 verdict, then stage 2 only for a selected arm.

## Exit codes

3 failure, 5 review marker missing or stale, 8 GPU stop line (10 GPU-process-hours), 75 GPU busy,
76 under 12000 MiB of GPU memory free.

## Rules

- Nothing here writes into the data folder of an earlier experiment.
- Cores 8 to 13, one BLAS thread, `.venv/bin/python`, capped systemd scope.
- The 2026-11 refit is confirmatory; the 14 months 2025-09 to 2026-10 decide every pass line.
