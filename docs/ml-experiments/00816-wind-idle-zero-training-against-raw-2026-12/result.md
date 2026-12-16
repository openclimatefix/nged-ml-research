---
id: "00816"
slug: wind-idle-zero-training-against-raw-2026-12
title: >-
  Does training the wind network with idle half-hours set to zero give bands that hold the right
  share of raw readings on five held-out months, where training on raw power gives too few?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
status: planned
kind: other
size: >-
  Anything else, full tier. (1) Stores 220 fitted networks and their quantile tables, one mask file,
  and the scored report, all private under the data folder. (2) Two designs are defensible (set the
  idle target to zero, or drop the rows), and experiment 784 already refuted dropping, so the plan
  fixes arm Z, the widening rule, and the scoring targets before any score is read. (3) Callers: this
  folder's scripts, which import experiments 666, 742, 745, 784, 811, and 785 and `studies.*`. (4)
  Touches no serving path and no degradation rule. (5) Changes no contract. Reviews: the manager runs
  one Opus plan review and one Opus code review; a Sonnet smoke review and a Sonnet write-up review
  follow. The manager records the markers.
hypothesis: >-
  Experiment 811's wind network (arm R, trained on raw power) is overconfident against raw readings
  because the three metered farms report idle noise that a network trained on raw power forecasts as
  real output. H1: the same network trained with the flagged idle half-hours set to zero (arm Z, the
  experiment 784 mask rebuilt at each refit with no look-ahead) puts a share of raw readings inside
  its 5-95% band that is closer to the nominal 90% than arm R's share, when each arm's widening
  constant k is chosen on the development months by experiment 811's rule. H2: arm Z puts more raw
  readings above q99 than arm R at equal k, as it did in experiment 784 (2.1% against 1.5%), so the
  rule gives arm Z a larger k.
prediction: >-
  Written before any score. Arm R at k = 1.20 (experiment 811) holds 93.3% of raw readings inside
  the band and 95.1% of readings clipped at 0. H1 is predicted to fail or be small: arm Z holds
  between 92% and 95% of raw readings inside the band, which differs from arm R's 93.3% by less than
  1.5 points, because experiment 784 found arm Z and arm R equal in skill and raised the q99 share.
  The cleaned-zero target (below) is where arm Z is predicted to gain: its share inside the band
  against that target is predicted to be 1 to 3 points above arm R's, by construction, since arm Z
  trains to that target. The prediction can fail in either direction.
decision_rule: >-
  Fixed before any score is read. Targets (three readings of the same half-hours, scored on
  identical rows): RAW is the stored reading divided by the refit's `new_mw`, unclipped; CLIPPED is
  RAW clipped at 0, which is experiment 811's verdict target; CLEANED-ZERO is experiment 784's
  target (flagged half-hours at or below the farm's idle-band 95% value set to 0, the
  `outage_suspected` half-hours dropped, every other reading kept; mask M_final fitted on all the
  data, as in experiment 784). Arms: R is experiment 811's arm WS (PCHIP inputs; development seeds
  100 to 104 from experiment 784's stored networks, seeds 105 to 119 from experiment 811, held-out
  seeds 100 to 119 from experiment 811); Z is the same recipe with the targets of flagged
  half-hours set to zero (experiment 784's arm Z; the mask of each refit is rule R0 as of that
  refit, stopping 5 days before it). Arm Z reuses experiment 784's stored development networks
  for seeds 100 to 104 and fits seeds 105 to 119 at the eight development refits and seeds 100 to
  119 at the five held-out refits. Widening: k on the grid 1.00 to 1.50 in steps of 0.05, cap 1.025,
  20-seed mean, chosen for each arm separately on the development refits (2025-11-01 to 2026-06-01,
  valid times before 2026-07-01) as the smallest k with at least 91.5% of CLIPPED readings inside
  the band and at most 0.8% above q99, as in experiment 811. Arm R keeps k = 1.20 from experiment
  811's `k_choice.json`. Primary contrast: on the five held-out refits (2026-07-01 to 2026-11-01,
  valid times to 2026-12-14 08:00 UTC), the distance of the share of RAW readings inside the 5-95%
  band from 90%, arm Z at its own k minus arm R at k = 1.20, with a 95% interval from resampling
  whole weeks of valid time (2,000 resamples, both arms resampled together). H1 is `supported` if
  that difference is at most -0.5 points with an interval wholly below zero (arm Z is closer to
  90%), and all three guards hold for arm Z: the share of CLIPPED readings above q99 is at most
  1.0%, every lead band holds at least 88% of CLIPPED readings inside the band, and the quantile
  score exceeds arm R's by at most 0.05 points of capacity (13 levels, as experiment 811 defines
  it). It is `refuted` if the difference is at least +0.5 points with an interval wholly above zero.
  It is `small gain` if the interval is wholly below zero with a point estimate between -0.5 and
  0, and the guards hold. It is `not supported` if a guard fails. It is `inconclusive` otherwise.
  `invalid` if the refit gate (arm Z seed 100 at 2026-06-01 reproduces experiment 784's stored
  table to 1e-4 MW), the read-out gate, or a leakage check fails. The threshold is 0.5 points
  because arm Z needs a new mask build and a monthly ERA5 download in production, and a change
  smaller than that does not pay for them. Reported, deciding nothing: the shares inside, below q05,
  above q95, and above q99, the quantile score, and the median's absolute error, for each target,
  each arm, at k = 1.00, at R's k, and at the arm's own k; pooled, by lead band, per farm, by
  month, and on the flagged and unflagged half-hours of M_final. The write-up says which of the
  three targets production should treat as the truth, with the reasons; the recommendation is
  advice and does not change the verdict. The held-out block is scored once.
benchmark: >-
  Arm R, experiment 811's arm WS at k = 1.20, 20 seeds, on identical rows: 289,569 half-hours of
  held-out valid times (the row keys are asserted equal between arms).
row_set_id: >-
  Development: the half-hours of the 3 metered wind farms with valid times from 2025-11-01 to before
  2026-07-01 at the 8 refits of experiment 784's arm R. Held-out: valid times from 2026-07-01 to
  2026-12-14 08:00 UTC at the 5 refits 2026-07-01 to 2026-11-01, experiment 811's held-out rows.
  Not comparable with the leaderboard.
metric: >-
  Share of readings inside the 5-95% band, below q05, above q95, and above q99, and the quantile
  score over 13 levels (points of capacity), each against three targets, plus the median's mean
  absolute error.
---

**Plan only: no fit has run.** The sections below are written before any fit and filled in when the
experiment finishes.

## Method

- **Recipe.** Experiment 811's arm WS: one pooled network over the three farms, 10 ensemble weather
  summaries and three lead terms, three Gaussians, 40 epochs, stopping on the last 62 days before
  the refit, trained on power divided by the farm's capacity scale. The only change in arm Z is
  that the target of each flagged half-hour is 0 (`e00816_fit.py`, which re-uses experiment 784's
  `train_rows` rule and experiment 745's `fit_and_predict` unedited).
- **Mask without look-ahead.** The flags of a refit come from rule R0 fitted on the half-hours
  before the refit, stopping 5 days earlier (ERA5 delay). Experiment 784 stored the masks for 12
  refits; the mask as of 2026-11-01 is built here (`e00816_masks.py`) with the same code.
- **Reuse.** Arm R: experiment 811's stored networks and quantile tables, read out again at every k.
  Arm Z, seeds 100 to 104 at the development refits: experiment 784's stored networks, reused only
  after the refit gate reproduces seed 100 at 2026-06-01.
- **Compute.** 1 gate fit, 120 development fits, 100 held-out fits: 221 fits at about 58 seconds is
  3.6 GPU-process-hours. Stop line 6.5, warn 5.5. Cores 26 to 31, one thread per process, at most
  two GPU processes while the GPU is light. `MemoryMax=16G`.
- **Standing practices followed.** Monthly refits; cleaned data from `scan_power`; networks saved
  to the data folder; stored forecasts reused; tails reported; example forecasts plotted;
  generators anonymised (farm labels W1 to W3 from experiment 784's private seed).
- **Smoke test.** One epoch of arm Z on one farm and one development refit, written to a scratch
  folder, then the scoring path on that refit's validation rows only.
- **Earlier advice followed.** Experiment 784: do not drop idle rows (arm D is not run); check q99
  exceedance of any zero-target arm (a guard here). Experiment 811: choose k on development months
  and score the held-out months once; re-check on winter data (not possible: no winter month is
  held out).
