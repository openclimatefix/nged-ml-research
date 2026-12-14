---
id: "00807"
slug: solar-calibrator-coverage-loss
title: >-
  Can the calibrator of experiment 806 bring the 5% to 95% band of the solar forecast A2 close to 90%
  coverage without worse CRPS if its loss includes a coverage target, and does total cloud cover as
  an extra input help?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - calibration-and-uncertainty
status: planned
kind: other
date: 2026-12-14
size: >-
  Anything else, full tier. (1) Stores private Parquet quantile tables, calibrator state files, and
  loss histories in the data folder only. (2) Several designs would test the hypothesis (five loss
  forms, two input sets, three diagnosis arms), so the plan fixes a selection rule before any deciding score. (3) Spans
  code from experiments 806, 795, and 792 (imported, not edited). (4) Touches no serving path and no
  production package. (5) Changes no contract. About 1.1 CPU-process-hours projected, no GPU.
hypothesis: >-
  (Main claim, with competing explanations tested as arms.) Adding a coverage term to the loss of the calibrator of experiment 806 (arm C-med, which keeps
  A2's median and rescales the quantile offsets) brings the share of observations inside its 5% to
  95% band over the 14 origin months of block Y from 95.3% to between 87% and 93%, with daylight
  CRPS no more than 0.05 points of capacity above C-med's. Adding ENS total cloud cover as an input
  lowers CRPS or moves coverage closer to 90% beyond what the coverage term does.
prediction: >-
  Written before any score. The audit of experiment 806 found that C-med's band is too wide because
  of the shift between its training months and the scored months, so V-cov alone moves inside90 over
  Y from 95.3% to 94.5% (93% to 95.3%), failing the primary rule. V-trail (a trailing 28-day
  rescaling of the calibrated band) reaches 92% (90% to 94%) at CRPS within +0.03 of C-med's.
  V-recent and V-clean each reach 93.5% to 95%. V-tcc and V-cov-tcc do no better than their
  permuted-cloud placebos (the difference in CRPS is under 0.03 points in either direction),
  because earlier experiments 792 and 711 found no gain from cloud.
decision_rule: >-
  Written before any score. See "Verdict mapping". Primary: inside90 of the best candidate over Y
  between 87% and 93% with the upper clip at 1.025 times the stored effective capacity (the capacity that A2's tables are scaled by is a sensitivity), and CRPS(candidate) minus CRPS(C-med) over Y with a 97.5% interval upper
  bound of at most +0.05 points of capacity. A cloud-cover gain counts only against the permuted-cloud placebo, on the same rows.
benchmark: >-
  C-med (experiment 806's calibrator, rebuilt on the same rows), E0, A2, A2S, and the permuted-cloud
  placebo arms.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight CRPS in points of stored effective capacity, inside90, share above q99, bias B, MAE of the
  median, q01/q05/q95/q99 pinball loss, mean band width.
---

**Status: plan, not yet reviewed by the manager. No fit has run.**

We ask whether the 5% to 95% band of experiment 806's calibrator, which held 95.3% of observations
instead of 90%, can be brought near 90% by a coverage term in the loss, by training on rows that
resemble the scored months, by a trailing recalibration, or by removing suspect zero-power rows, and
whether ENS total cloud cover as an input helps.

## Question and why

Experiment 806's calibrator C-med keeps A2's median and rescales A2's quantiles. Its band held 95.3%
of observations over Y and 92.2% in the confirmatory month (ideal 90%, window 85% to 95%). The
maintainer prefers a slightly too wide band to an overconfident one, so the target is inside90 of
87% to 93% at CRPS no worse than C-med's.

**The loss is probably not the cause.** The pinball loss is a proper scoring rule, so with
in-distribution rows its minimiser has the right coverage. The [audit of experiment
806](../00806-solar-a2-calibration-network/result.md) found that C-med's coverage on its own training
rows is 91% to 94%, that A2's band held only 48% to 65% of observations in the training months against
61% to 78% in the scored months (so the calibrator learned to widen more than the scored months need),
and that daylight readings of exactly zero power pull C-med's 5th percentile to zero on 57% of rows
over Y. The plan tests that explanation directly, next to the coverage term the maintainer asked for.

## Addendum 3: NGED's delivery levels, the production clip, and low-sun rows

- **13 delivery levels.** Every calibrator arm, the C-med control, and A2 are fitted and scored at
  0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99. Experiment 806
  used 11 levels. The calibrator outputs 12 scale factors (one per level other than the median).
  CRPS is twice the mean pinball loss over the arm's own levels, in points of stored capacity.
  Contrasts of a 13-level arm against C-med use 13 levels. Contrasts against E0, A2, and A2S,
  which exist only at 11 levels, are scored on the levels shared by both tables, and the page
  says so on each such row.
- **Getting A2 at 13 levels.** A2's mixture can return any level, but its stored tables hold 11.
  A prediction-only pass reloads the saved A2 networks (experiment 795's seeds 310 to 319 for the
  16 monthly refits, and the extra refits that experiment 806 made for 2024-10 to 2025-07) and
  predicts the 13 levels for every calibration row and scored row, averaging the ten seeds quantile
  by quantile and sorting, as 795 does. No A2 refit runs. The known-answer check: the same pass,
  read at the 11 stored levels, equals 795's stored A2 tables to 1e-4. If the saved networks or the
  extra refits' files are missing for any refit, the worker stops and asks the manager.
- **13-level control against 806.** The 13-level C-med is scored on the 11 levels it shares with
  806's stored C-med, over Y, D, and K. The page prints both CRPS and inside90 and their
  difference, which is expected to be under 0.02 points of CRPS and 1 point of inside90. A larger
  gap is reported and is not by itself a failed control, because the loss and the input set differ.
- **Production clip.** Every arm's output is clipped to [0, 1.025 times the stored effective
  capacity] in training, stopping, and scoring. The calibrator's inputs still divide A2's quantiles
  by `new_mw`, as in 806, and the clip is converted to the same units. Scoring the same fitted
  tables with 806's clip at `new_mw` is the sensitivity.
- **A2 on low-sun rows.** A descriptive table scores A2's uncalibrated 13-level quantiles on the
  daylight rows with the sun 0 to 5 degrees up (the rows 806 never scored), by elevation band 0 to
  1, 1 to 2, 2 to 3, and 3 to 5 degrees: the number of rows, the share with exactly zero observed
  power, the mean observed power and mean median forecast in points of capacity, the pinball loss at
  q05, q50, and q95, inside90, and the share above q99. The rows follow the same cleaning as the
  scored rows. The table lets the maintainer choose the rule for those rows from numbers; no arm is
  scored on them.

## Step 1: diagnostics with no fit

- Coverage of A2's band and of C-med's band on the training rows and on the scored rows of every fold
  (reuses 806's stored tables), to test the shift explanation.
- Counts of exact-zero daylight rows (sun at least 10 degrees up, observed power exactly 0) by
  origin month, by farm label (ranked, no ID), and by farm-day share of zeros (at least 80% of the
  day's daylight half-hours), and the rule that finds them. This is a data bug to document under
  "Data bugs found". Scored rows stay unchanged in every arm.
- Coverage of every arm under the production upper clip, 1.025 times the stored effective capacity
  (primary), with 806's clip at the capacity that A2's tables are scaled by (`new_mw`, inside90
  95.28% for C-med) and a clip at the stored capacity itself (94.16%) as sensitivities.
- The count of training rows that hold ENS total cloud cover, per fold (see below).

## Total cloud cover

- **History.** [Experiment 792](../00792-solar-network-extra-ens-weather-inputs/result.md) (extra ENS
  inputs for the solar network): a cloud arm lowered the median's mean absolute error by 1.22 points of
  capacity in the development autumn, but an arm reading permuted cloud lowered it by 1.31, so cloud
  values added nothing. [Experiment
  711](../00711-ens-total-cloud-cover-for-primary-demand-and-solar-farms/result.md): real minus
  permuted-cloud CRPS +0.022 (99.44% interval -0.056 to +0.103), inconclusive. Two-sided coverage with
  and without cloud was never measured. Source: `briefs/total_cloud_cover_history_2026-12-14.md`.
- **Gap and trainability.** ENS total cloud has no values for runs 2024-04-01 to 2025-11-20 and values
  from 2025-11-21. The calibrator's training rows run from 2024-10, so a fold's training rows hold
  cloud only from 2025-11-21. Step 1 prints the count per fold. The cloud arms are **untrainable** for
  folds before 2026-03 (fewer than about 100 run-days with cloud) and are judged only on the cloud
  block Tc: origin months 2026-03 to 2026-10, plus the confirmatory month. Folds before 2026-03 still
  run, as a presence-flag-only model, so the arm exists for every fold.
- **Missing cloud.** Rows without cloud get cloud mean and spread set to zero after standardisation
  and a presence flag, as in experiments 711 and 792. Every arm is scored on the same rows. Experiment
  792's caveat applies: the flag may act as a recency marker, which would mimic V-recent. The
  permuted-cloud placebo carries the same flag and the same gaps, so the contrast real minus placebo
  removes the flag's effect.
- **Placebo.** `V-tcc-perm` and `V-cov-tcc-perm` read the cloud of another run-day, drawn within the
  same fold (the same permutation scheme as experiments 792 and 711, reused). Cloud is credited only
  if the real arm beats its placebo on the same rows with a 95% interval below zero in CRPS over Tc.
- **Definitions.** ENS `total_cloud_cover_atmosphere` is on a 0 to 100 scale (divided by 100 here),
  ERA5's `tcc` on 0 to 1. The ENS resolution change of 2023-06-27 shifted the ENS-minus-ERA5 cloud
  bias by 2.8 to 3.5 points, and cycle 50r1 (2026-05-12) changed ENS cloud by 1% to 2%, so both
  fall inside or before the cloud rows and are listed as caveats. A2 and the 806 calibrator hold
  no cloud input, and cloud enters only here, from ENS in training and serving (no CAMS/ERA5 cloud).
- **Inputs.** ENS member mean and standard deviation of total cloud cover at the valid time, and the
  presence flag (3 inputs added to C-med's 19, 2,188 parameters).

## Arms

- **C-med:** 806's calibrator, 19 inputs, refitted on the 13 delivery levels (below), so its stored
  11-level tables are not reused as the control.
- **V-cov:** C-med plus the coverage term, form chosen by the selection rule below.
- **V-recent:** C-med with training rows weighted by 0.5 to the power (age in days / 120), where age
  is the days between the row's valid time and the fold's refit. One setting, fixed now. (806's
  C-med-late, which dropped rows from weak early refits, was 0.038 points worse, so dropping is not
  tried.)
- **V-clean:** C-med trained with the exact-zero daylight rows removed from the training and stopping
  rows only, by the Step 1 rule (sun at least 10 degrees up, observed power 0).
- **V-trail:** C-med's bands then rescaled by the trailing 28-day factors of experiment 796's A2S,
  computed from C-med's own errors. No fit. If 796's function accepts only A2's tables, the rule is
  reimplemented and checked by reproducing A2S's CRPS (7.13 over Y) to 0.001.
- **V-tcc, V-tcc-perm:** C-med plus the cloud inputs, real and permuted.
- **V-cov-tcc, V-cov-tcc-perm:** V-cov plus the cloud inputs, real and permuted.
- **References:** E0, A2, A2S as in 806.
- **Not combined.** No arm stacks V-recent, V-clean, V-trail and V-cov. A combination, if run, is
  labelled post hoc.

## Loss forms compared on the selection block

All forms keep A2's median unchanged and C-med's architecture (2,092 parameters with 13 levels, 19 inputs). The pinball loss
p is the mean over the 13 delivery levels (below). The inside share s is the batch mean of
sigmoid((y - q05)/tau) x sigmoid((q95 - y)/tau), with tau = 0.01 of capacity.

- **F1a, F1b:** p + lambda (s - 0.90)^2, lambda = 10 and 30.
- **F2:** p + 1.0 times the interval score of the 5% to 95% band in units of capacity (width plus 20
  times the miss, a proper score for the same band).
- **F3:** F1a plus F2.
- **F4:** C-med's loss with early stopping on p + 10 (s - 0.90)^2 over the stopping rows.

**Selection rule, fixed now.** The selection block Z is origin months 2025-09 to 2026-02 (6 months),
three seeds. The chosen form has the inside90 nearest 90% on Z (mean of the two clamps) among forms
whose CRPS minus C-med's on Z is at most +0.05; ties go to the lower CRPS. No score outside Z is read
before the form is chosen. Y minus Z (8 months) is the clean read of the primary rule.

## Folds, blocks, and the confirmatory block

- **Folds and rows:** 806's: one calibrator per origin month 2025-09 to 2026-11, trained only on
  out-of-fold A2 rows before the fold's refit minus one day, the last 61 days as stopping rows.
  Five seeds per deciding arm.
- **Blocks:** Y, Y10, D as in 806; Z lies inside Y; Tc is defined above.
- **Confirmatory block.** K (2026-11) was scored once for 806, so using it here is a second use and
  is labelled so. A new block K2 is the 00 UTC runs from 2026-12-01 to the last run with 14 days of
  completed actuals when the Y facts are committed. K2 is the confirmatory block if it holds at least
  14 run-days (printed before scoring), and K is then descriptive.

## Verdict mapping

First matching row decides, for each candidate x in {V-cov, V-recent, V-clean, V-trail, V-tcc,
V-cov-tcc}. The experiment's verdict is the best candidate's, and the page names which candidate.

| Row | Condition | Verdict |
|---|---|---|
| a | Leakage check, environment assertion, or folder check fails | `invalid` |
| b | A control fails (A2, E0, A2S known answers; the re-predicted A2 mixture matches stored A2 at the 11 stored levels to 1e-4; the median equals A2's to 1e-9) | `inconclusive` |
| c | inside90 over Y outside 85% to 95% under the 1.025 clip, or the 97.5% interval of CRPS(x) minus CRPS(C-med) over Y has a lower bound above +0.05 | `refuted` |
| d | inside90 over Y in 87% to 93% under the 1.025 clip, the interval upper bound of CRPS(x) minus CRPS(C-med) at most +0.05, share above q99 at most 2.5%, the step check passes, and inside90 over K2 (or K) in 85% to 95% | `supported` |
| e | Row d holds except that confirmatory inside90 is outside 85% to 95%, the confirmatory block is missing, or leaving out one farm puts inside90 over Y outside 85% to 95% | `partly supported` |
| f | inside90 over Y in 85% to 87% or 93% to 95% under the 1.025 clip, the CRPS condition holds, and x is closer to 90% than C-med by at least 1 point | `small gain` |
| g | Otherwise | `not supported` |

**Cause claim.** If V-recent, V-clean, or V-trail passes row d or e and V-cov does not, the page says
the loss is not the cause of the wide band. **Cloud claim.** The page says cloud helps only if the
real-cloud arm beats its permuted-cloud arm in CRPS over Tc with a 95% interval below zero.

## Secondary reports (descriptive)

CRPS against E0 and A2S over Y; bias B over D and K (must equal C-med's, since the median is
unchanged); share above q99; mean band width in points of capacity; coverage by month and by season;
leave-one-farm-out inside90 and CRPS contrast with ranked keys and no farm IDs; tail pinball losses
and the MAE of the median beside every CRPS contrast.

## Compute, memory, and review gates

- **Tier: full.** The loss, the weights, and the cloud inputs are new fit code. Markers `code_review`,
  `smoke_review`, `fixed_code_review` come from the manager; the phase script refuses to run without
  them. No fit starts before the manager says the markers are recorded.
- **Slots:** cores 20 to 25, CPU only, one process per seed at one thread, `.venv/bin/python`,
  torch 2.15.0, 6 GB cap per process.
- **Projection.** Selection: 5 forms x 6 folds = 30 arm-month jobs. Deciding: V-cov, V-recent,
  V-clean, V-tcc, V-tcc-perm, V-cov-tcc, V-cov-tcc-perm = 7 arms x 15 folds = 105 jobs; V-trail is
  free. Total 135 jobs. Experiment 806's time log shows about 12 to 30 seconds per arm-month job
  (1.22 CPU-process-hours for 108 CPU jobs, 0.96 for the 90 arm-by-month jobs the brief cites); at
  30 s the projection is 1.1 CPU-process-hours, and the 13 levels add about 4% to the calibrator's
  output layer, so the fits stay near 1.15. The A2 prediction pass is new work: it predicts about 2
  million rows for each of 10 seeds and 26 refits, and its cost is unmeasured, so the smoke test
  measures one refit and the plan assumes at most 0.5 CPU-process-hours (to be replaced by the
  measured figure). **Stop line:** 2.5 CPU-process-hours for the prediction pass plus the fits (806's
  0.96 for fits alone, doubled, plus the new pass), warn at 2.0. The worker stops and asks the manager at the line, and may drop the two
  perm arms of the coverage form first (V-cov-tcc-perm) to stay inside it, stating so.
- **Memory:** scoring streams one fold; expected peak under 3 GB per process; the measured peak goes
  in the time log, which also records device, start, and end per job.
- **Smoke test:** one epoch of every arm on real files, writing to `.claude/scratch/`, validation
  rows only.
- **Look-ahead:** a test asserts that each row's run and valid time precede the fold's refit minus
  one day, that cloud inputs come from the row's own run, and that the permutation stays inside the
  fold's training window.

## Production port check

The coverage term, the weights, and the zero-row filter act only at training time, so a production
version of V-cov, V-recent, or V-clean needs nothing beyond C-med (A2, out-of-fold A2 forecasts, and
the four ENS spreads; see experiment 806). V-trail needs the last 28 days of telemetry, as A2S does.
The cloud arms add two ENS inputs and a presence flag, which production's ENS ingest holds only for
runs from 2025-11-21.

## Standing practices

Followed: cleaned data, monthly refits, stored C-med reuse, tails and MAE beside CRPS, forecast
plots (a day-ahead forecast and the 14-day horizon in two 7-day panels, at most 4 lines per panel),
loss plots (solid = training, dashed = validation), anonymised farms, torch 2.15.0. Not applicable:
load-shift scenarios, synthetic data. Audit triggers are listed in the write-up.

## Reviews and order of work

1. Opus plan review, findings triaged; plan PR number to the manager.
2. After the markers: code, Sonnet code review, smoke test, selection fits, commit the selected
   form, deciding fits, score Y, Y10, D, Z, commit facts, then K2 and K.
3. Write-up, Opus write-up review, prose review, manager merges.
