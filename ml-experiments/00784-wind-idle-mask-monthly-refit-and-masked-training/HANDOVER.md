# Experiment 784 handover

- State (2026-12-11): plan merged into draft PR 514. Part A deliverable A1 and R0 as of the refit
  done: `e00784_fetch_era5_extension.py` (ERA5 to 2026-12-05 23:00, overlap with the stored file
  exact), `e00784_build_handover.py` (reproduction gate passed; extended file written),
  `e00784_masks.py` (`--reproduce-210` gate passed; `--as-of 2026-12-01` written).
- Opus read-only review of the two data scripts: PASS; the important findings are fixed.
- Not yet reviewed: `e00784_masks.py` (CPU-only, light-tier verdict file still to write).
- A3 done (`e00784_fallback.py`): ensemble-mean wind agrees with ERA5 on the low-wind flag for 92% to
  95% of half-hours (kappa 0.50 to 0.84, bias -0.06 to -0.51 m/s) at leads of 9 to 33 hours.
- H2 done (`e00784_h2.py`): the mask rebuilt at a refit flags only 88.6% to 89% of the all-data
  mask's flagged half-hours for the refits of 2025-11 to 2026-03, 93% for 2026-04 to 2026-07, 95%
  for 2026-08, and 99.9% or more from 2026-09. The prediction of 95% fails for 9 of 14 refits.
  The as-of mask is a subset of M_final in every refit but 2026-09, because the fitted threshold
  rises as data accumulate (W3: 4.2 to 4.6 m/s).
- Next: A2 to A5 (texture rules, pseudo-label scores, 5-day fallback), then Part B
  after the full review gate and the manager's GPU confirmation.
- Finding: a production cleaning rule, added after experiment 210 ran, flags 4,320 half-hours per
  farm (2019-09-17 to 2019-12-16). The current power table omits them, which is why a mask built
  from it differs from experiment 210's by 1,855 and 27 rows. Write it up as a cleaning rule,
  never as data loss (maintainer fact, relayed by the manager 2026-12-11).

## Part A review triage (light tier, PASS)

- The mask now stops 5 days before the refit (`ERA5_LAG`); H2 and the 2026-12-01 mask were rerun.
- Still to fix before quoting: the fallback drops the 09:00 half-hour (use `since_stamp` in (0, 24]),
  the fallback winds are 15 minutes apart from ERA5's midpoint, and the plan's A3/A5/A6 text must say
  what ran (leads 9 to 33 h, no M_T, no wind-bin placebo, no year-block intervals on false drop).
- Verdict file: `data/ml-experiments/00784-.../review_part_a_verdict.md`.

## Cause of the drift from 745's stored WS20 file (found 2026-12-11)

- `e00784_drift_check.py`: today's training inputs give exactly the stored mean, standard deviation
  and constant (differences 0.0), and the stored network on today's inputs reproduces the stored
  forecast to 4.5e-5 MW. So the inputs (power, features, cleaning rule) did not change.
- The training differs: the lock was upgraded on 2026-12-08 (torch 2.14.1 to 2.15.0+cu132, numpy
  2.5.4 to 2.5.5), after experiment 745 trained on 2026-12-04/05. Today's reruns are bit-identical
  to each other and to a rerun of 745's own script. Which package causes it is not isolated.
- Write-up: record torch 2.15.0+cu132 (CUDA), numpy 2.5.5, polars 2.2.0; every score of 784 uses
  fits made under that stack, and the stored 745 WS20 rows are a reference trained under torch 2.14.1.

## Note for whoever builds the production fallback

- `e00784_fallback.py` omits the 09:00 UTC half-hour of every day, about 2% of half-hours, because its
  lead filter `[0, 24)` hours since the run stamp drops the half-hour where the earlier run has
  since_stamp 24 and the new run's first valid time is 09:30. Use `0 < since_stamp <= 24`
  (leads 9.5 to 33 hours) and shift the lead bands to match.
- The fallback takes the ensemble member winds at the half-hour's end and ERA5 at its midpoint (15
  minutes apart); average the member values at v - 30 min and v to compare like with like.
- Its leads are 9 to 33 hours only. The same-day 00 UTC run (leads 0 to 24 hours) is unscored.
