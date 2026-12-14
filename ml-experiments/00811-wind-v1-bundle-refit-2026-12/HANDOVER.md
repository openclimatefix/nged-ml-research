# Experiment 811 handover

- **State (2026-12-14):** the plan is approved (PR 559, head 22a8532aa). The code is written and has
  passed `ruff`, `ty`, and a synthetic self-check. **No fit, download, or GPU job has run, and no
  script has read a stored file.** The manager records the three review markers before any run.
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

1. `e00811_smoke.sh` (two epochs, farm W1, development month 2026-03-01; scratch folder only).
2. `e00811_extend_inputs.py --check-overlap`, then `--build`, then `--merge` (CPU, no download).
3. `e00811_fit.py --phase gate`, then `e00811_calibration.py --stage readout-gate`.
4. `--phase dev` (120 fits), then `--stage choose-k` (writes `k_choice.json` once).
5. `--phase held-out` (100 fits) and `--phase wl` (25 fits), then `--stage held-out` (scores once).
6. `--phase release` (20 fits), then `e00811_export_bundle.py`.

Stop line 4.7 GPU-process-hours. Check the printed seconds per fit after the first held-out refit.

## Decisions to keep

- `training_cutoff_utc` equals `refit_time_utc` (exclusive; accepted by the manager 2026-12-14).
- The release stays on PCHIP (arm WS). Arm WL is a reported contrast only.
- k is fixed on the development block and never raised after a held-out score.
