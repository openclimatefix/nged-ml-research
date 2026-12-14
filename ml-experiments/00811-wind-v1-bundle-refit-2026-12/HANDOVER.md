# Experiment 811 handover

- **State (2026-12-14):** the plan is approved (PR 559, head 22a8532aa). The code is written and has
  passed `ruff`, `ty`, and a synthetic self-check. **No fit, download, or GPU job has run.** One CPU-only,
  read-only data script did run before the code review, on the manager's order: `e00811_extend_inputs.py
  --check-overlap` wrote `overlap_check.json` at 2026-12-14 14:44:52 UTC (largest difference 0.0 on
  six arm and farm pairs). That file is unreviewed; re-run the check after the markers. The manager
  records the three review markers before any other run.
- **What the self-check proved** (`e00811_selfcheck.py`, CPU, no data): half-open lead bands; the
  new 13-level read-out equals experiment 666's `mixture_quantiles` on the shared levels to 1e-6;
  widening spreads the band; the numpy PCHIP of `e00811_bundle_reference_check.py` equals SciPy's;
  the clamp, seed-mean, clamp order; `choose_k`; every branch of the verdict map.
- **What no run has tested yet:** the feature extension, the fit driver, the read-out gate, `choose-k`,
  the held-out report, the export script, and `reference_check.py` on a real bundle.

## Files (all in this folder)

| File | Job |
|---|---|
| `e00811_common.py` | paths, refits, seeds, levels, cap, k grid, exit codes, the failure record |
| `e00811_extend_inputs.py` | `--check-overlap`, `--build`, `--merge`: extends experiment 745's WS and WC tables to the run of 2026-12-14 |
| `e00811_data.py` | cases, capacity scales, a refit's training and target frames |
| `e00811_fit.py` | `--phase gate / dev / held-out / wl / release` |
| `e00811_readout.py` | read a stored network at the 13 levels, with k and the cap |
| `e00811_scoring.py` | metrics, week-block bootstrap, `choose_k`, the verdict map |
| `e00811_climatology.py` | wind wrapper around `e00785_climatology.climatology()` |
| `e00811_calibration.py` | `--stage readout-gate / choose-k / held-out / smoke` |
| `e00811_report.py` | the held-out block, scored once |
| `e00811_export_bundle.py`, `e00811_bundle_reference_check.py` | the format 2 bundle and its numpy-only check |
| `e00811_selfcheck.py`, `e00811_smoke.sh` | the synthetic check, and the real-device smoke test |

`e00811_charts.py` (day-ahead and 14-day examples, loss curves, reliability plot) is not written: it
needs the fits and the held-out scores, so it comes after the run.

## Run order (after the markers)

1. `e00811_smoke.sh` (two epochs, every farm, arms WS and WL, development month 2026-03-01: the
   self-check, both fits, the read-out gate, the scoring path with the PCHIP verdicts, and the export
   with `reference_check.py`; scratch folder only, cleaned first under a path guard).
2. `e00811_extend_inputs.py --check-overlap` (re-run: the earlier file is unreviewed), then
   `--build`, then `--merge` (CPU, no download).
3. `e00811_fit.py --phase gate`, then `e00811_calibration.py --stage readout-gate`.
4. `--phase dev` (120 fits), then `--stage choose-k` (writes `k_choice.json` once).
5. `--phase held-out` (100 fits) and `--phase wl` (100 fits), then `--stage held-out` (scores once).
6. `--phase release` (20 fits), then `e00811_export_bundle.py`.

Projected 4.0, stop line 6.5 GPU-process-hours, warn at 5.5 (341 fits).
Check the printed seconds per fit after the first held-out refit.

## Decisions to keep

- `training_cutoff_utc` equals `refit_time_utc` (exclusive; accepted by the manager 2026-12-14).
- The release stays on PCHIP (arm WS). Arm WL is a reported contrast only.
- k is fixed on the development block and never raised after a held-out score.
- The read-out gate reads experiment 784's `.pt` files (tolerance 1e-4 MW, as the refit gate).
  `state_path` returns 784's seed 100 to 104 networks for every development refit, and the dev
  phase refuses `--seeds` 100 to 104.
- The PCHIP rule is WS minus WL, upper 95% week-block bound at most +0.001 points of capacity; the
  report prints "no worse" or "worse", pooled and by lead band.
- Farm labels come from experiment 784's seed in `E00784_LABEL_SEED`; set it before the held-out
  stage and the export.
