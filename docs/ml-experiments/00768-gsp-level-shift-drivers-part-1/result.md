---
id: "00768"
slug: gsp-level-shift-drivers-part-1
title: >-
  Is a large persistent step in the power of Walpole or Bicker Fen grid supply point mirrored by an
  opposite step at a neighbouring grid supply point, in Elexon's public settlement data?
theme: lsc-detectors
also_relevant_to:
  - hierarchy-and-pooling
status: planned
date: 2026-12-05
kind: other
size: >-
  Medium, a descriptive data look with no forecast fitted. (1) Stored: about 2 GB of public Elexon
  zip files and a half-hourly power table of about 70 grid supply points (under 1 GB), under
  data/ml-experiments/00768-gsp-level-shift-drivers-part-1/ only. (2) More than one rule could
  call a step mirrored, so the rule, its thresholds, and the null are fixed below before any step
  is matched. (3) Callers: this folder's scripts only; nothing imports them. (4) Serving path and
  degradation rule: not touched. CPU only. Reviews: Opus plan review, Opus code review, Opus
  result review, Sonnet prose review.
hypothesis: >-
  A large persistent step in the power of Walpole or Bicker Fen grid supply point (GSP) is, in
  most cases, a transfer of load between two GSPs' areas, so the step is mirrored at a
  neighbouring GSP (opposite sign, similar size, within 3 days). The alternative is a temporary
  change, an embedded-generator signature, or a metering change, which has no mirror.
prediction: >-
  Written before any step is matched. (P0) The public Elexon series for Walpole and Bicker Fen
  agree with NGED's own series 27 and 28 (daily-mean correlation of at least 0.98 and a median
  absolute difference under 5% of the series' 99th percentile), so the public data can stand in
  for NGED's. (P1) At least 50% of the persistent large steps have a mirror at one of the other GSPs
  in the four GSP groups searched, and that share is at least twice the share that random non-step
  dates give. (P2) Among the steps with a mirror, the median ratio of mirror size to step size lies
  between 0.7 and 1.3. (P3) At least half of the steps without a mirror are temporary (they revert
  within 56 days) or daytime-shaped. The prediction can fail at each point.
decision_rule: >-
  A descriptive look has no gain threshold, because no change is proposed for production. The page
  reports P0 to P3 as held or not held, with counts and no interval that assumes independent dates.
  Verdict mapping, fixed before the run. `supported`: P0 holds, and P1 holds. `partly supported`: P0
  holds, and between 25% and 50% of persistent large steps are mirrored, or P1's share is at least
  twice the random-date share but under 50%. `refuted`: P0 holds and under 25% of persistent large
  steps are mirrored, or the mirrored share is under twice the random-date share. `inconclusive`:
  P0 fails or fewer than 8 persistent large steps can be tested.
benchmark: >-
  Random dates: the same matching rule applied at 2,000 dates per GSP drawn uniformly from days at
  least 60 days away from any listed step of that GSP, with the sign of the real step drawn at
  random.
row_set_id: >-
  Not applicable: no forecast is scored. The rows are all half-hours of the settled GSP power from
  Elexon's flow CDCA-I030 that survive the validation checks.
metric: >-
  Step size in MW (median of the 28 daily means after the step day minus the median of the 28
  before it), and the share of persistent large steps that have a mirror, in per cent.
---

**We ask whether the large steps in the power of Walpole 132 kV and Bicker Fen 132 kV, the two grid
supply points (GSPs) NGED forecasts, move load between neighbouring GSPs.** Experiment 758 listed 19
such steps (76 to 266 MW) and found no trace of them in the substations below. This experiment uses
the metered volume of every GSP in Elexon's open settlement data (flow CDCA-I030), which is public
and may be shown with names. It checks the public series against NGED's own, finds the same steps,
and tests whether any of about 70 neighbouring GSPs steps the opposite way within 3 days. No
forecast is fitted.

## Plan

- **Data.** Elexon "GSP Period Data" (`GP9_<year>.zip`, 2020 to 2026) holds the metered volume of each
  GSP for each half-hour, with the settlement run that produced it. The newest run (RF, then R3,
  R2, R1, SF, II, DF) is kept for each GSP and half-hour. Volumes (MWh per half-hour) are doubled
  to MW, import positive. The GSP groups kept are `_A` (Eastern), `_B` (East Midlands), `_E`
  (West Midlands), and `_M` (Yorkshire). Walpole is `WALP_B` and Bicker Fen is `BICF_1`. The
  `IPD_<year>.zip` files (inter-GSP-group connections) are downloaded too and shown as context.
- **Validation (P0).** The public series is checked against NGED's series 27 and 28 on
  the overlap, and by the checks of the `data-validation` skill (gaps, duplicates, flat runs,
  steps at the file boundaries where the run type changes).
- **Detector.** Experiment 758's detector, with the same window (28 days), persistence rule (the next
  28 days keep at least half the step), and local-maximum rule (14 days). The threshold is the
  larger of 3 times the series' robust spread and 2% of its 99.5th percentile of absolute flow,
  because the public data carry no effective capacity. A step is "large" at 3 times the spread and
  4% of the 99.5th percentile.
- **Mirror rule (fixed before matching).** A GSP mirrors a step when its own largest opposite-sign
  step statistic within 3 days either side is at least its own threshold and between 50% and 150%
  of the step. The 70 neighbours are tested together, so the benchmark above gives the rate that
  chance produces with the same number of candidates.
- **Classes.** Each step is labelled mirrored (a mirror exists), temporary (it reverts within 56
  days), daytime-shaped (the midday step and the night step differ by more than 30%), or
  unexplained, in that order.
- **Plots.** For each step, the Walpole or Bicker Fen daily power and the daily power of the
  best-mirroring GSP on shared axes, over 112 days, with the real calendar dates.
- **Standing practices.** No forecast is fitted, so the practices on refits, cleaned data, tails,
  and ENS interpolation do not apply. Elexon's volumes carry no weather input, so there is no
  look-ahead.
- **Compute.** CPU cores 8 to 11, a `systemd-run` scope with a 16 GB memory cap, one BLAS thread.
  The peak memory is the largest monthly file read (about 4 million rows).

## Files

- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_build.py` builds the half-hourly power table.
- `data/ml-experiments/00768-gsp-level-shift-drivers-part-1/raw/` holds the downloaded Elexon zip
  files (written), and `gsp_power.parquet` holds the power table (written).
