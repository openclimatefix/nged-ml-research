# Experiment 785 handover

State at the last update (2026-12-11 evening):

- **Fits done.** Torch 2.14.1 (production pin, `.venv-torch-2.14.1`) is the release; torch 2.15.0
  outputs are the comparison. Both under `data/ml-experiments/00785-.../runs/`. The 2.14.1
  reproduction equals experiment 745's stored PM30 exactly. GPU time about 0.67 of the 2.0
  GPU-process-hours.
- **Analyses done** for both versions: reproduction check, cap scores (1.0 and 1.025), window-edge
  steps, torch gap, climatology and capacity scales, charts.
- **Bundle exported** to `data/ml-experiments/00785-.../bundle/2026-12/` by `e00785_export_bundle.py`
  (rerun refuses when the folder is not empty; remove your own bundle folder first). Reviews in
  `reviews/` (Opus code review FAIL then PASS, smoke and fixed-code PASS, diff re-check PASS).
- **Write-up** committed; reviews of the fits and write-up and of the prose are in progress.
- **Remaining:** triage the two reviews, run `experiment_tables.py --check`, ruff, ty, pre-commit,
  open a draft pull request, send the manager the link. After merge, remove `.venv-torch-2.14.1`,
  scratch files, and the worktree; never touch `data/`.
- **Environment.** Run with `E00785_TORCH=<version>` for the scripts that read a run folder.
