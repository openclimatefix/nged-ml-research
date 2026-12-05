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
  Written before any step is matched, and revised after the plan review. (P0a) The public series
  agree with NGED's series 27 and 28 in level: a half-hourly correlation of at least 0.95 and a
  median absolute difference under 3% of the series' 99th percentile of absolute power. (P0b) At
  least 10 of the 12 persistent steps that experiment 758 found (the 13th, on 2026-10-24, is left
  out) reappear in the public series within 3 days and within 30% of the size. (P1) At least 50% of
  those persistent large steps have a mirror among the other GSPs of the Eastern and East Midlands
  groups, and that share is at least twice the share that seasonal random dates give. (P2) Among the
  steps with a mirror, the median ratio of mirror size to step size is between 0.7 and 1.3. (P3) At
  least half of the steps without a mirror are temporary (they revert within 56 days) or
  daytime-shaped. The prediction can fail at each point.
decision_rule: >-
  A descriptive look has no gain threshold, because no change is proposed for production. The page
  reports P0a, P0b, P1, P2, and P3 as held or not held, with counts and no interval that assumes
  independent dates. The verdict is the first rule below that matches, in this order. (1) `invalid`:
  P0a fails, because the public series are then not NGED's flows. (2) `partly supported`, with the
  headline "the steps are absent from the public series": P0a holds and P0b fails, which points to
  NGED's own metering or data processing as the cause. (3) `inconclusive`: fewer than 8 persistent
  large steps can be tested, or the share of random dates that give a mirror is 50% or more, so that
  P1 cannot pass. (4) `supported`: P1 holds. (5) `partly supported`: at least 25% but under 50% of
  the steps are mirrored and that share is at least twice the random-date share. (6) `refuted`:
  everything else, that is, under 25% mirrored or under twice the random-date share.
benchmark: >-
  Seasonal random dates: for each step, 2,000 dates drawn from days within 30 days of the step's
  day of the year in other years (more than 180 days from the step), at least 60 days from any
  listed step of that series, each with a random sign and the real step's size, and the same
  matching rule applied.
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

**The primary test fixes its step list and neighbours before any step is matched.** The sections
below were revised after an Opus plan review and after validating the data, and before any step was
matched.

- **Data.** Elexon "GSP Period Data" (`GP9_<year>.zip`, 2020 to 2026) holds the metered volume of each
  GSP for each half-hour, with the settlement run that produced it. Volumes (MWh per half-hour) are
  doubled to MW, import positive. For each GSP and half-hour the build keeps the row of the latest
  settlement run (Dispute Final, then Final Reconciliation RF, R3, R2, R1, Initial Settlement SF,
  and Interim Information II). The GSP groups kept are `_A` (Eastern), `_B` (East Midlands), `_E`
  (West Midlands), and `_M` (Yorkshire). **Bicker Fen is `BICF_1`. Walpole is the sum of two
  Elexon ids, `WALP_1` (group `_A`) and `WALP_B` (group `_B`)**: the validation, run before any
  step was matched, showed that `WALP_B` alone correlates 0.28 with NGED's series 27 and the sum
  correlates 0.96. The inter-GSP-group connection files (`IPD_<year>.zip`) are downloaded and not
  used.
- **Validation (P0a, P0b).** The public series is compared with NGED's series 27 and 28 on the
  overlap, and checked with the `data-validation` skill (gaps, duplicates, flat runs, the share of
  rows from each run type). Every step is also flagged if more than 20% of the half-hours in the 28
  days either side come from a different run type than the half-hours before (a data-process
  change, not a flow change).
- **Detector.** Experiment 758's detector (`e00758_core`), with its 28-day window, persistence rule
  (the next 28 days keep at least half the step), and 14-day local-maximum rule. The threshold is
  the larger of 3 times the series' robust spread and 2% of its 99.5th percentile of absolute
  power, because the public data carry no effective capacity. A step is "large" at 4% of that
  percentile.
- **Step list.** The primary list is the 12 persistent GSP steps of experiment 758 (series 27 and
  28). Each is located in the public series as the largest same-sign step within 3 days. The step
  of 2026-10-24 is reported apart, because its persistence cannot be checked. The detector also
  runs on every public GSP, and the steps it finds are listed as secondary.
- **Mirror rule.** A candidate GSP mirrors a step when its largest opposite-sign step within 3 days
  either side is at least its own threshold and between 50% and 150% of the step. A candidate
  whose threshold exceeds 1.5 times the step cannot mirror it and is not counted as testable. The
  primary candidates are the other GSPs of groups `_A` and `_B` (the two groups that share the
  Walpole site and the East Midlands area). The secondary candidates add groups `_E` and `_M`. For
  each step the page reports the number of testable candidates, the number of mirrors, and the
  best mirror.
- **Classes.** Each step is labelled mirrored (a mirror exists), temporary (it reverts within 56
  days), daytime-shaped (the 28-day night step and midday step differ by more than 30%), or
  unexplained, in that order. Steps after 2026-07-01 are reported separately.
- **What each outcome means for a forecast (fixed before the run).** If most steps are mirrored, a
  forecast of one GSP should read the neighbour's flow or carry a joint level state, noting that
  settlement data arrive days late. If the steps are absent from the public series, the cause is in
  NGED's own metering, so SCADA-side cleaning is the fix. If the steps are unexplained, a fast
  level adaptation is the only defence.
- **Not tested.** Embedded generators (settled output of Balancing Mechanism wind farms, flow
  CDCA-I042 file `ABV`, about 2.5 GB more) are left for a follow-up, because that download is a
  large archive and the plan stays inside the data it needs for a mirror test. The experiment says
  so on the page, and does not claim to rule out an embedded generator.
- **Plots.** For each step, the daily power of the stepping GSP and of its best-mirroring GSP on
  shared axes over 112 days with real calendar dates, and the stepping GSP's power against NGED's
  series, with night and midday levels.
- **Standing practices.** No forecast is fitted, so the practices on refits, cleaned data, tails,
  and ENS interpolation do not apply. Elexon's volumes carry no weather input, so there is no
  look-ahead.
- **Compute.** CPU cores 8 to 11, a `systemd-run` scope with a 16 GB memory cap, one BLAS thread. The
  peak memory is the largest monthly file read (about 4 million rows).

## Files

- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_build.py`
  builds the half-hourly power table.
- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_validate.py`
  compares it with NGED's series.
- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_steps.py`
  finds the steps and tests them for a mirror.
- `data/ml-experiments/00768-gsp-level-shift-drivers-part-1/raw/` holds the downloaded Elexon zip
  files (written), and `gsp_power.parquet` holds the power table (written).
