---
id: "00816"
slug: wind-idle-zero-training-against-raw-2026-12
title: >-
  Does training the wind network with idle half-hours set to zero change the share of raw readings
  that its 5-95% band holds, compared with training on raw power, at the same widening constant?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
status: planned
kind: other
size: >-
  Anything else, full tier. (1) Stores 222 fitted networks and their quantile tables, one mask file,
  and the scored report, all private under the data folder. (2) Two designs are defensible (set the
  idle target to zero, or drop the rows), and experiment 784 already refuted dropping, so the plan
  fixes arm Z, the widening rule, and the scoring targets before any score is read. (3) Callers: this
  folder's scripts, which import experiments 666, 742, 745, 784, 811, and 785 and `studies.*`. (4)
  Touches no serving path and no degradation rule. (5) Changes no contract. Reviews: the manager runs
  one Opus plan review and one Opus code review; a Sonnet smoke review and a Sonnet write-up review
  follow. The manager records the markers.
hypothesis: >-
  Experiment 811's wind network (arm R, trained on raw power) holds 93.3% of raw readings inside
  its widened 5-95% band, above the nominal 90%, and 95.1% of readings clipped at 0. The 1.8-point
  gap comes mostly from negative readings, which one farm reports on 5.9% of its held-out
  half-hours (2.1% pooled) and which sit below q05 for any widening constant, because every
  quantile is clamped at 0. H1: the same network trained with the flagged idle half-hours set to
  zero (arm Z, the experiment 784 mask rebuilt at each refit with no look-ahead) holds a share of
  raw readings inside its band that is closer to the nominal 90% than arm R's share, with each arm
  widened by its own constant k, set on the development months so that the band meets experiment
  811's two targets exactly (at least 91.5% of clipped readings inside, at most 0.8% above q99).
  H2: arm Z puts more raw readings above q99 than arm R at the same k, as in experiment 784 (2.1%
  against 1.5%).
prediction: >-
  Written before any score. From experiment 811's stored held-out report (`held_out_report.json`,
  read on 2026-12-16): arm R holds 90.5% of raw readings and 91.4% of clipped readings inside its
  unwidened band (quantile score 2.808), and 93.3% and 95.1% at k = 1.20 (quantile score 2.811).
  Arm R's interpolated k is about 1.20, so arm R lands about 3.3 points above 90% on raw readings,
  and that is the headroom the deciding contrast can use. H1 is predicted to fail or be small: the
  difference between the two arms' distances from 90% is within 0.5 points either way, because
  experiment 784 found arm Z and arm R equal in skill (-0.0128 [-0.0331, +0.0060] points of
  capacity on the cleaned-zero rows). H2 is predicted to hold: arm Z's share of raw readings above
  q99 at k = 1.00 is 0.2 to 0.8 points above arm R's 1.09%, so arm Z's interpolated k is above arm
  R's. On the cleaned-zero target, arm Z is predicted to hold 1 to 3 points more readings inside
  its band than arm R, by construction, since arm Z trains to that target. The prediction can fail
  in either direction.
decision_rule: >-
  Fixed before any score is read. Targets (three readings of the same half-hours): RAW is the
  stored reading divided by the refit's `new_mw`, unclipped; CLIPPED is RAW clipped at 0, which is
  experiment 811's verdict target; CLEANED-ZERO is experiment 784's target (flagged half-hours at or
  below the farm's idle-band 95% value set to 0, the `outage_suspected` half-hours dropped, every
  other reading kept), with the mask M_final fitted on all the data. M_final's ERA5 wind ends
  2026-12-05 23:00 UTC and the held-out rows run to 2026-12-14 08:00 UTC, so CLEANED-ZERO and the
  flagged and unflagged slices cover only half-hours up to 2026-12-05 23:00; the report states how
  many held-out rows that drops. RAW and CLIPPED cover every held-out row. The report states the
  share of raw readings below 0 in each farm and pooled (a floor under the share below q05 for both
  arms, at any k), the farm that holds the negative readings, and RAW coverage on the rows whose
  reading is at least 0 (an outcome-selected diagnostic that decides nothing). Arms. R is experiment
  811's arm WS (PCHIP inputs; development seeds 100 to 104 from experiment 784's stored networks,
  seeds 105 to 119 from experiment 811; held-out seeds 100 to 119 from experiment 811). Z is the
  same recipe with the training target of each flagged half-hour set to zero (experiment 784's arm
  Z; the flags of a refit are rule R0 fitted on the half-hours before the refit, stopping 5 days
  earlier, so the unflagged last 5 days before a refit train on their raw targets). Arm Z reuses
  experiment 784's stored development networks for seeds 100 to 104 and fits seeds 105 to 119 at
  the eight development refits and seeds 100 to 119 at the five held-out refits. Gates (all before
  any held-out number of arm Z is read). (G1) The refit gate: arm Z seed 100 at 2026-06-01
  reproduces experiment 784's stored table to 1e-4 MW. (G2) The empty-mask control: the fit code
  with an empty mask, seed 100 at 2026-06-01, reproduces experiment 811's arm WS table to 1e-4 MW,
  which shows that arm Z differs from arm R only by the mask. (G3) The read-out gate: experiment
  784's stored arm Z network, read at k = 1 and cap 1.0, reproduces its stored table to 1e-4 MW.
  (G4) The arm R reproduction gate: this experiment's read-out of arm R on the held-out rows
  reproduces experiment 811's stored pooled numbers (from `held_out_report.json`) at k = 1.20
  (95.1% of clipped readings inside the band, 93.3% of raw readings, 0.61% above q99, quantile
  score 2.811) and at k = 1.00 (91.4% of clipped readings, 90.5% of raw readings, 1.09% above q99,
  quantile score 2.808), to 1e-4. (G5) Leakage: every training case and every mask
  flag is before its refit. Any gate failing gives `invalid`. Deciding contrast. Each arm is
  widened by its own k, found on the eight development refits
  (valid times before 2026-07-01, 20 seeds, cap 1.025) by straight-line interpolation of the
  development table on experiment 811's grid (1.00 to 1.50 in steps of 0.05): the larger of the k
  that gives exactly 91.5% of clipped readings inside the band and the k that gives exactly 0.8%
  above q99. Interpolation removes the grid step, which at about 0.9 points of coverage per 0.05 of
  k is larger than the 0.5-point pass line. On the five held-out refits (2026-07-01 to 2026-11-01,
  valid times to 2026-12-14 08:00 UTC), the statistic is the distance of the share of RAW readings
  inside the 5-95% band from 90%, arm Z at its own k minus arm R at its own k, with a 95% interval
  from resampling whole weeks of valid time (2,000 resamples, both arms resampled together). A
  negative value means arm Z is closer to 90%. Reported and deciding nothing: the same statistic at
  matched k = 1.00 and at matched k = 1.20. Headroom rule. If arm R's own distance from 90% at the
  deciding setting is under 0.5 points, no arm can show a 0.5-point gain, and the verdict is
  `inconclusive` ("no headroom"). Power check. Before the held-out block opens, the report computes
  the deciding contrast on the development refits and prints its 95% interval. If the half-width
  of that interval exceeds 0.5 points, a difference of 0.5 points is not resolvable, and the verdict
  can be `supported` or `refuted` only if the held-out interval lies wholly beyond 0.5 points on
  the corresponding side of zero; otherwise it is `inconclusive`. Guards, all read for arm Z at its
  own k against arm R at its own k on the held-out block: (a) at most 1.0% of CLIPPED readings above
  q99, (b) at least 88% of CLIPPED readings inside the band in every lead band, (c) the quantile
  score on the RAW target (13 levels, points of capacity, as experiment 811 defines it) exceeds
  arm R's by at most 0.05 points, and (d) experiment 784's harm guard: the one-sided 95% upper
  bound of the harm of arm Z to the pooled q99 pinball loss on RAW readings is at most 0.05 points.
  Verdict map, in this order. `invalid` if a gate fails. `inconclusive` if the headroom rule
  applies. `refuted` if the deciding contrast is at least +0.5 points with an interval wholly
  above zero (subject to the power check). `not supported` if a guard fails, even where the
  contrast passes, because a guard is a harm limit; or if the interval is wholly above zero with a
  point estimate between 0 and +0.5 (arm Z is slightly further from 90%). `supported` if the
  contrast is at most -0.5 points with an interval wholly below zero (subject to the power check)
  and every guard holds. `small gain` if the interval is wholly below zero with a point estimate
  between -0.5 and 0 and every guard holds. `inconclusive` otherwise. The threshold is 0.5
  points because arm Z needs a new mask build and a monthly ERA5 download in production, and a
  smaller change does not pay for them. Also reported, deciding nothing: the shares inside, below
  q05, above q95, and above q99, the quantile score, and the median's absolute error, for each
  target and each arm at k = 1.00, k = 1.20, and its own k; pooled, by lead band, per farm, by
  month, and on the flagged and unflagged half-hours of M_final. The write-up says which of the
  three targets production should treat as the truth, with the reasons; that recommendation is
  advice and does not change the verdict. The held-out block is scored once.
benchmark: >-
  Arm R, experiment 811's arm WS, 20 seeds, on identical rows: the 289,569 held-out half-hours of
  experiment 811 (the row keys of the two arms are asserted equal).
row_set_id: >-
  Development: the half-hours of the 3 metered wind farms with valid times from 2025-11-01 to before
  2026-07-01 at the 8 refits of experiment 784's arm R. Held-out: valid times from 2026-07-01 to
  2026-12-14 08:00 UTC at the 5 refits 2026-07-01 to 2026-11-01, experiment 811's held-out rows.
  Not comparable with the leaderboard.
metric: >-
  Share of readings inside the 5-95% band, below q05, above q95, and above q99, and the quantile
  score over 13 levels (points of capacity), each against three targets, plus the median's mean
  absolute error and the pinball loss at q99 on raw readings.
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
- **Compute.** 2 gate fits (the refit gate and the empty-mask control), 120 development fits, 100
  held-out fits: 222 fits at about 58 seconds is 3.6 GPU-process-hours. One held-out fit (seed
  100 at 2026-11-01, the
  largest training set) is timed right after the gates, and the estimate is redone if it takes
  over 90 seconds. Stop line 6.5, warn 5.5. Cores 26
  to 31, one thread per process, at most two GPU processes while the GPU is light. `MemoryMax=16G`.
- **Standing practices followed.** Monthly refits; cleaned data from `scan_power`; networks saved
  to the data folder; stored forecasts reused; tails reported; example forecasts plotted;
  generators anonymised: the example-forecast chart shows normalised power with no dates and the
  farm labels W1 to W3 of experiment 784's private seed.
- **Smoke test.** Two epochs of arm Z on every farm and one development refit, written to a scratch
  folder, then the scoring path on that refit's validation rows only.
- **Earlier advice followed.** Experiment 784: do not drop idle rows (arm D is not run); check q99
  exceedance of any zero-target arm (a guard here). Experiment 811: choose k on development months
  and score the held-out months once; re-check on winter data (not possible: no winter month is
  held out).
