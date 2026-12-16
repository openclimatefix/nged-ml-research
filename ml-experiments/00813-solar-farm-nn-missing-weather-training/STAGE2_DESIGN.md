# Experiment 813 stage 2 (EXPLORATORY): design of the code in this folder

Scope set by the manager: arm A only; calibrate it for masked rows; score against the power
climatology F over the 14 decisive months; report 2026-11 separately; then the December check.
Serving would keep control C when weather is present, so the J3 loss never applies there.

## Files

- `e00813_s2_cal.py`: builds calibrator rows from arm A's stored fits and trains experiment 807's
  V-clean calibrator (pinball loss, `F0`) per fold and seed. `--worker/--workers` split the
  (fold, seed) jobs; `--combine` averages a fold's 5 seeds; `--december` is the 2026-12-01 fold.
- `e00813_dec_fit.py`: arm A and control C at the December refit, 10 seeds, GPU, through the
  unedited `run_fit` and `run_c` of `e00813_fit.py`.
- `e00813_s2_score.py`: the EXPLORATORY judge, the December check, and the reproduction of
  experiment 812's December shares.
- `e00813_s2_phases.sh`: the launcher (markers `stage2_code_review`, `stage2_smoke_review`).
- `test_e00813_s2.py`: 11 tests (synthetic rows, no GPU).

## Calibrator rows (design question 1)

- **Inputs, 23 columns:** experiment 807's 21 (q50 as a fraction of `new_mw`, 12 offsets from the
  median, `ghi_sd temp_sd wind_sd pl_sd`, lead over 348 h, sun elevation, `doy_sin`, `doy_cos`)
  plus `w_missing` and `member_share` (1 - k/51; 0 on a whole-run-missing row), standardised as 807
  does except that the two indicators are left unstandardised (`InputSpec.flag`).
- **Base forecast:** arm A's five-seed mean of the sorted quantiles under the row's configuration,
  capped at 1.025, as stage 1 scores it.
- **Each training and stopping row appears twice:** once under `full` (w_missing 0, own spreads),
  and once as its masked copy. The copy's pattern comes from `masks.training_mask` (the stage 1
  draw, per run, with the A2 pattern weights), seeded `8130 + calibrator seed index`. A row whose
  mask has `w_missing` reads the `whole` configuration with the four spreads at the fold's training
  mean; a row with k surviving members reads `members<k>` with its stored spreads (approximate, as
  the plan says); otherwise the copy equals the original. Cut-off, short-run, and cells patterns
  therefore appear as a mix of `whole` and `full` rows within a run, as in A2's training.
- **Fold rule (807):** pool = observed rows of refit months before the fold month, valid time before
  the fold's refit minus one day, lead below 348 h; the last 61 days of the pool stop the fit.
  V-clean drops rows with `y == 0` and sun elevation at least 5 degrees from both.
- **Seeds:** calibrator seed index i uses torch seed `8070 + i` (807's base); 5 seeds; each seed's
  table is sorted and clipped at 1.025, then the five are averaged, sorted, and clipped again.
- **The pool needs all 26 refit months** (2024-10 to 2026-11). The 11 months 2024-10 to 2025-08 are
  arm A fits made by `e00813_fit.py --arms A --refits ...`; the loader refuses to run with fewer.

## Scoring (design question 2)

- Rows, row keys, lead days, patterns, F, the bootstrap, and the calibration error come from
  `e00813_score.py` unchanged (`pattern_rows`, `fallback_quantiles`, `block_bootstrap`,
  `calibration_error`, `seed_mean`, `row_losses`). The calibrated forecast is read under `whole`
  for every pattern (cut-off, short-run, cells are row subsets), and under `members25/10/2`.
- Per pattern and lead day (cells with under 500 rows are listed, not judged): J1 (upper 98.75%
  bound of the paired CRPS difference to F at most 1% of F's CRPS), J2 (calibration error at most
  F's plus 0.015, cells excluded), and the coverage flag (share inside the 5% to 95% band between
  85% and 95%). The same lines are printed for the uncalibrated arm A beside them.
- **Width:** the paired ratio of the calibrated whole-run band width to the calibrated full-weather
  width, by band; passes when the 98.75% lower bound exceeds 1.00 (0.98 at lead days 8 to 14).
- Also reported: a table of CRPS, width, inside share, tails and MAE for every system and band,
  and the paired calibrated-minus-raw CRPS of each configuration.

## Outputs (design question 3)

`stage2/scores/stage2_judge.json` (14 decisive months), `stage2_confirmatory_2026-11.json`,
`december_reproduction_812.json`, `stage2_december.json`. Every file carries the label
"EXPLORATORY (not part of the pre-registered verdict)".

## December

- **Fit:** `e00813_dec_fit.py` trains on experiment 812's release split (extended tables of
  experiment 808, training half-hours before 2026-11-30) and forecasts the runs of 2026-11-27
  onward; the scorer keeps runs of 2026-11-28 onward with valid times from 2026-12-01 (812's rows).
- **Calibrator:** the December fold trains on the 26 refit months' five-seed arm A forecasts with
  valid times before 2026-11-30, and is applied to the ten-seed December forecasts.
- **Reproduction first:** `reproduce_812` runs experiment 812's own functions on its stored A2
  table and calibrator networks and requires 96.449% inside, 1.888% below q01, 9,801 rows, 14 valid
  days (3 decimals). The same pipeline on the raw A2 table gives the raw shares that control C must
  match within 0.5 points (the A2 network and control C are the same network).
- **Floor:** at least 10 distinct valid days with power and at least 4 farms with power on at least
  50% of the daylight half-hours, counted from 2026-12-01 to the last valid time with power at any
  farm. The scorer prints the evidence and the coverage lines (inside 85% to 95%, below q01 and
  above q99 at most 1.5%); the verdict map of the plan decides what they mean.

## Cost

- GPU: 20 December fits, about 0.25 GPU-process-hours (the 11 extra arm A refits, about 0.4, are
  already running). Stage 1 used 3.1; the stop line is 10.
- CPU: 75 + 5 calibrator fits at roughly 3 to 4 minutes each (one epoch of about 1.85 million rows
  took 8 s), so about 1.5 CPU-hours over 6 cores, 25 to 40 minutes of wall time; scoring minutes.
