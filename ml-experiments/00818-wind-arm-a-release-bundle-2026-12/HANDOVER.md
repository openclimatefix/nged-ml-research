# Experiment 818 handover

- **State (2026-12-16):** arm A (fixed fill plus indicator), per the maintainer's decision, not
  arm B. The plan is in PR 568. Code is written and fixed after the
  manager's code review (head 79ef89cd0 FAIL); it passes `ruff` and `ty`, and the CPU self-check
  passes. **No fit, GPU job, or held-out read has run.**
- **Order:** manager's markers (`code_review`, `fixed_code_review`, `smoke_review`) in the data
  folder's `review/`, then `e00818_smoke.sh`, then `e00818_phases.sh seed_shift dev_fit choose_k`,
  then `release`, `forecast`, `report`, `export`. The phases script refuses without markers.
- **Reuse:** the release fits run experiment 814's `e00814_fit.py` unedited. The manager's read-only
  reuse verdict covers experiment 814's and 811's files; markers hash only this folder.
- **Still to write:** charts (loss curves of one refit and seed; coverage and width against the
  share
  missing; the k curve), the write-up, and the theme plan row update at the finished commit.
- **Message the manager** with the smoke bundle's path and manifest format before the release fits
  end.
  The wind production session has the format (kind `wind_farm_nn_v2`).
- **Reuse check:** `e00818_reuse_check.sh` diffs 814 and 811 against `c7c97aaa6` and `4c09b4f94`.
  `pyproject.toml` differs from `c7c97aaa6` only in `ty` override lines for other experiments.
- **The `run_two` bash path** is exercised only by `E00818_PHASES_DRY=1` (it prints both commands,
  without `--budget-seconds`) until the first real `dev_fit`. The dry run needs the review markers
  and exits 5 until the manager writes them.
- **After export:** the export phase repeats the manifest SHA-256 check; production's
  `scripts/deploy/verify_bundle.py` runs in the production image and needs a wind registry entry.
- **2026-12-16 later:** `choose_k` found no k under the pre-registered rule; the plan's Amendment
  adopts a one-sided rule (k = 1.175, post hoc), run by the phase `amend_k` into
  `k_choice_amended.json`, which the scorer and exporter read. The power-climatology table is
  dropped: half-hours beyond 347.5 h are masked rows with lead terms from the 00 UTC run of the
  contract origin's day. The
  smoke test must be rerun after the markers are re-recorded, then `amend_k`, `forecast`, `report`,
  `export` follow the release fits.
