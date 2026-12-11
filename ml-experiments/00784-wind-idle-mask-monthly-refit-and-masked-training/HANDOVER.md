# Experiment 784 handover

- State (2026-12-11): plan merged into draft PR 514. Part A deliverable A1 and R0 as of the refit
  done: `e00784_fetch_era5_extension.py` (ERA5 to 2026-12-05 23:00, overlap with the stored file
  exact), `e00784_build_handover.py` (reproduction gate passed; extended file written),
  `e00784_masks.py` (`--reproduce-210` gate passed; `--as-of 2026-12-01` written).
- Opus read-only review of the two data scripts: PASS; the important findings are fixed.
- Not yet reviewed: `e00784_masks.py` (CPU-only, light-tier verdict file still to write).
- Next: A2 to A5 (texture rules, pseudo-label scores, 5-day fallback), then Part B
  after the full review gate and the manager's GPU confirmation.
- Finding: a production cleaning rule, added after experiment 210 ran, flags 4,320 half-hours per
  farm (2019-09-17 to 2019-12-16). The current power table omits them, which is why a mask built
  from it differs from experiment 210's by 1,855 and 27 rows. Write it up as a cleaning rule,
  never as data loss (maintainer fact, relayed by the manager 2026-12-11).
