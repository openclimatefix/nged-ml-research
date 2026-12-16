# Experiment 812 code: handover

The specification is `docs/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/result.md`. This
folder holds the code only. Nothing in it has run on real data.

## State

- The plan passed the manager's Opus plan review (delta review of head b29c31ba) and the should-fix
  items are folded in.
- The scripts were written by three Sonnet agents and the phases launcher by the worker. Nothing has
  been reviewed. No fit, download, or GPU job has run. The manager records the markers.

## Order of work

1. Pin experiment 807's code: a read-only checkout of its branch at one commit hash, named by
   `E00812_807_DIR` (the checkout's root folder, which holds `ml-experiments/`). The export records
   that hash as the research commit.
2. The code review, then the smoke test (every stage on real files, validation rows only, output
   under `.claude/scratch/`), then the fixed-code and smoke markers.
3. Phases through `e00812_phases.sh`: `refit_gate`, `a2_release`, `a2_levels`, `calibrator_gate`,
   `calibrator_release`, `december_inputs`, `climatology`, `export`, `reference_check`,
   `december_score`.

## Exit codes

3 failure, 5 review marker missing or stale, 8 CPU stop line (3.0 CPU-process-hours) or GPU stop
line (1.0 GPU-process-hours, checked before each phase and before each A2 seed), 75 GPU busy, 76
under 12000 MiB of GPU memory free.

The smoke script's optional last step runs production's golden test when `E00812_PROD_CHECKOUT`
names a checkout of branch `serve-solar-forecast-1755` with its own `.venv`. The step runs
`tests/test_solar_forecaster_golden.py` from the checkout root and fails when any test skips.

## Rules

- Nothing here writes into the data folder of experiment 785, 795, 806, 807, or 808
  (`e00812_common.safe_output`).
- December rows are never in a training or stopping set, and the December check is scored once.

## Finished (2026-12-14)

All phases ran, every gate passed, and the December check was scored once. The verdict is
`inconclusive`, because the pre-registered floor of at least 4 farms with observed power for at
least half of their December half-hours was not met (0 of 6 farms). The floor could not be met: it
divided by all 653 half-hours of December to date, night included, although the cleaned power drops
the night readings, so the six farms' shares are 0.361, 0.331, 0.299, 0.273, 0.265, and 0.092. The
floor is a defect in the pre-registration, not a finding about the data. The December numbers are
96.449% of readings inside the 5% to 95% band, 1.888% below q01, and 0.235% above q99. Post hoc, had
the floor been met, the lower tail would have read `not supported`, with the excess at two of six
farms. The bundle is delivered to the serving session as a candidate. The write-up is
`docs/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/result.md`. Do not rerun any phase or the
December scoring.
