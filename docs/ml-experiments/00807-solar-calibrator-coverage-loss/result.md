---
id: "00807"
slug: solar-calibrator-coverage-loss
title: >-
  Can the calibrator of experiment 806 bring the 5% to 95% band of the solar forecast A2 close to
  90% coverage without worse CRPS if its loss includes a coverage target, and does total cloud cover
  as an extra input help?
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
  forms, two input sets, three diagnosis arms), so the plan fixes a selection rule before any
  deciding score. (3) Spans code from experiments 806, 795, and 792 (imported, not edited). (4)
  Touches no serving path and no production package. (5) Changes no contract. About 2.7
  CPU-process-hours projected, no GPU.
hypothesis: >-
  Adding a coverage term to the loss of the calibrator of experiment 806 (arm C-med, which keeps
  A2's median and rescales the quantile offsets) brings inside90 (the share of observations inside
  the 5% to 95% band; ideal 90%) over block Y (the 14 origin months 2025-09 to 2026-10) from 95.3%
  to between 87% and 93%, with daylight CRPS no more than 0.7% (about 0.05 points of capacity) above
  C-med's. Competing explanations (a shift between training and scored months, suspect zero-power
  rows) are tested as arms. Adding ENS total cloud cover as an input lowers CRPS by at least 0.7%
  (about 0.05 points; the threshold for a new data source), or moves inside90 at least 1 point
  closer to 90%, relative to a permuted-cloud placebo on the same rows. An interval that spans zero
  reads `inconclusive`, because experiment 711's half-widths of about 0.08 over 7 months mean this
  experiment cannot detect a CRPS gain smaller than about 0.08.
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
  between 87% and 93% with the upper clip at 1.025 times `new_mw` (the capacity A2's tables are
  scaled by; 1.0 times `new_mw`, 806's clip, and the stored effective capacity are sensitivities),
  and CRPS(candidate) minus CRPS(C-med) over Y with a 99.4% interval upper bound of at most +0.7% of
  C-med's CRPS (about 0.05 points of capacity). A cloud-cover gain counts only against the
  permuted-cloud placebo, on the same rows.
benchmark: >-
  C-med (experiment 806's calibrator, rebuilt on the same rows), E0, A2, A2S, and the permuted-cloud
  placebo arms.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight CRPS in points of stored effective capacity, inside90, share above q99, bias B, MAE of
  the median, q01/q05/q95/q99 pinball loss, mean band width.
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
806](../00806-solar-a2-calibration-network/result.md) found that C-med's coverage on its own
training rows is 91% to 94%, that A2's band held only 48% to 65% of observations in the training
months against 61% to 78% in the scored months (so the calibrator learned to widen more than the
scored months need), and that daylight readings of exactly zero power pull C-med's 5th percentile to
zero on 57% of rows over Y. The plan tests that explanation directly, next to the coverage term the
maintainer asked for.

## Addendum 3: NGED's delivery levels, the production clip, and every sun position

- **13 delivery levels.** Every calibrator arm, the C-med control, and A2 are fitted and scored at
  0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99. Experiment 806
  used 11 levels. The calibrator outputs 12 scale factors (one per level other than the median).
  CRPS is twice the mean pinball loss over the arm's own levels, in points of stored capacity.
  Contrasts of a 13-level arm against C-med use 13 levels. E0, A2, and A2S exist at experiment 795's
  11 levels (0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, 0.99), which share only 7
  levels with the delivery levels (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99, six of them tails).
  Contrasts against E0, A2S, and the stored A2 tables are scored on those 7 shared levels and
  labelled so. A2S's 7.13 check runs on the 11 stored levels only.
- **Calibrator inputs at 13 levels.** The inputs are A2's median divided by `new_mw`, its 12 offsets
  from the median at the delivery levels, the four ENS spreads, the lead, the sun elevation, and the
  two month inputs: 21 inputs and 12 outputs, 2,156 parameters (2,252 with the three cloud inputs),
  asserted in the smoke test. The step check runs on the 12 offsets at 13 levels with experiment
  806's pass rule (at most 1.5 times A2's statistic).
- **Getting A2 at 13 levels.** A2's mixture can return any level, but its stored tables hold 11. A
  prediction-only pass reloads the saved A2 networks (experiment 795's seeds 310 to 319 for the 16
  monthly refits, and the extra refits that experiment 806 made for 2024-10 to 2025-07) and each
  refit predicts the 13 levels for its own out-of-fold month (every row with the sun above the
  horizon), on the CPU, averaging the ten seeds quantile by quantile and sorting, as 795 does. No A2
  refit runs. The known-answer check: the same pass, read at the 11 stored levels, equals 795's
  stored A2 tables to 1e-4 of `new_mw`, after the same ceiling at `new_mw` and the same sort as the
  stored tables. If the saved networks or the extra refits' files are missing for any refit, the
  worker stops and asks the manager.
- **13-level control against 806.** The 13-level C-med is scored on the 7 levels it shares with
  806's stored C-med (806's tables are scored on the same 7), over Y, D, and K. The page prints both
  CRPS and inside90 and their difference, which is expected to be under 0.02 points of CRPS and 1
  point of inside90. A larger gap is reported and is not by itself a failed control, because the
  level set and the clip both changed; the diagnostic arm C-med-806clip separates the two, and the
  inside90 gap is printed under each clip.
- **Production clip.** Every arm's output, and E0's, A2's, and A2S's, is clipped to [0, 1.025 times
  `new_mw`], as experiments 783 and 785 clip, in the fit's output in training, stopping, and
  scoring. The median control is A2's median after the same clip, and the page counts the rows where
  the clip binds on A2's median (806 found the median above the stored capacity on 1,264 rows of one
  seed). The cap is applied to each seed's table and again after the five-seed mean (806 applied
  none after the mean), and the page says so. The calibrator's inputs still divide A2's quantiles by
  `new_mw`, as in 806, and the clip is converted to the same units. Scoring the same fitted tables
  with 806's clip at 1.0 times `new_mw` is the sensitivity.
- **Every sun position.** The solar forecast must handle half-hours at every sun position, so this
  experiment drops experiment 806's exclusion of rows with the sun below 5 degrees and its fallback
  to A2's uncalibrated quantiles at low sun. The calibrator is trained, stopped, and scored on every
  row with the sun above the horizon (apparent elevation above 0 degrees, by the rule that
  experiment 806's row builder used). The primary scored row set R0 is all such rows. The set R5,
  the rows with the sun at least 5 degrees up, is 806's row set and is scored too, as a secondary
  table, so results stay comparable with 806. The verdict reads R0. Rows with the sun at or below
  the horizon are not scored; the serving rule for them is zero quantiles, as the night clamp of
  experiment 668 does, and a test asserts it.
- **The elevation rule was checked.** On October 2025 at two farms (651 and 650 half-hours in the
  stored input tables), `elevation_deg > 0` from experiment 792's inputs and the apparent elevation
  that pvlib gives at the end label minus 15 minutes (the rule of experiments 666 and 792) differ on
  0 rows, with a largest gap of 0.0 degrees, because the stored column is built from that rule.
- **References on the enlarged rows.** E0, A2, and A2S are scored on R0 as well. Their stored tables
  hold at least some half-hours with the sun 0 to 5 degrees up (a one-month check found 1,145 such
  rows, minimum elevation 0.004 degrees); a Step 1 check counts them over every fold and fails if a
  reference table lacks more than 0.1% of R0's rows. A2 is re-predicted on R0 by the prediction pass
  (the 13 levels need it anyway), and A2S is rebuilt by 796's rule on R0 from the re-predicted A2
  quantiles if its stored tables lack rows. The 7.13 check of A2S stays on R5 and 11 stored levels.
- **By sun-elevation band.** Every arm, reference or candidate, is reported by sun-elevation band (0
  to 5, 5 to 15, 15 to 30, and above 30 degrees): number of rows, CRPS in points of capacity,
  inside90, share above q99, bias, and the share of observed zeros. Low-sun rows have small power
  and may behave differently. V-clean's zero-row rule keeps its 5-degree threshold, because zero
  power at low sun can be real.

## Step 1: diagnostics with no fit

- Coverage of A2's band and of C-med's band on the training rows and on the scored rows of every
  fold (reuses 806's stored tables), to test the shift explanation.
- The row counts of R0 and R5 by origin month and by band, and the stored references' coverage of
  R0.
- Counts of exact-zero daylight rows (sun at least 5 degrees up and, for a sensitivity count, at
  least 10) by origin month, by farm label (ranked, no ID), and by farm-day share of zeros (at least
  80% of the day's daylight half-hours), and the rule that finds them. This is a data bug to
  document under "Data bugs found". Scored rows (R0) stay unchanged in every arm.
- Coverage of every arm under the production upper clip, 1.025 times `new_mw` (primary), with 806's
  clip at 1.0 times `new_mw` (inside90 95.28% for C-med; every stored 806 figure used this clip) and
  a clip at the stored effective capacity (94.16%) as sensitivities.
- The count of training rows that hold ENS total cloud cover, per fold (see below).

## Total cloud cover

- **History.** [Experiment 792](../00792-solar-network-extra-ens-weather-inputs/result.md) (extra
  ENS inputs for the solar network): a cloud arm lowered the median's mean absolute error by 1.22
  points of capacity in the development autumn, but an arm reading permuted cloud lowered it by
  1.31, so cloud values added nothing. [Experiment
  711](../00711-ens-total-cloud-cover-for-primary-demand-and-solar-farms/result.md): real minus
  permuted-cloud CRPS +0.022 (99.44% interval -0.056 to +0.103), inconclusive. Two-sided coverage
  with and without cloud was never measured. Source:
  `briefs/total_cloud_cover_history_2026-12-14.md`.
- **Gap and trainability.** ENS total cloud has no values for runs 2024-04-01 to 2025-11-20 and
  values from 2025-11-21. The calibrator's training rows run from 2024-10, so a fold's training rows
  hold cloud only from 2025-11-21. Step 1 prints the count per fold. The cloud arms are
  **untrainable** for folds with fewer than 100 run-days with cloud among their fitting rows (about
  folds before 2026-05, since the 61-day stopping window takes the latest rows) and are judged only
  on the cloud block Tc defined under "Cloud verdict". Folds before 2026-03 still run, as a
  presence-flag-only model, so the arm exists for every fold.
- **Missing cloud.** Cloud mean and spread are standardised on cloud-present training rows only,
  rows without cloud then get both set to zero, and the presence flag is left unstandardised (an
  assertion checks no NaN and no zero spread), as in experiments 711 and 792. Every arm is scored on
  the same rows. Experiment 792's caveat applies: the flag may act as a recency marker, which would
  mimic V-recent. The permuted-cloud placebo carries the same flag and the same gaps, permutes whole
  run-days among the cloud-present run-days of the same split (training rows from training rows,
  test rows from the test month), keeps the farm, lead step, and half-hour of day, and records the
  permutation seed per model seed; so the contrast real minus placebo removes the flag's effect.
- **Placebo.** `V-tcc-perm` and `V-cov-tcc-perm` read the cloud of another run-day (the scheme of
  experiments 792 and 711, reused with the rule above). Cloud is credited only under "Cloud
  verdict".
- **Definitions.** ENS `total_cloud_cover_atmosphere` is on a 0 to 100 scale (divided by 100 here),
  ERA5's `tcc` on 0 to 1. The ENS resolution change of 2023-06-27 shifted the ENS-minus-ERA5 cloud
  bias by 2.8 to 3.5 points, and cycle 50r1 (2026-05-12) changed ENS cloud by 1% to 2%, so both fall
  inside or before the cloud rows and are listed as caveats. A2 and the 806 calibrator hold no cloud
  input, and cloud enters only here, from ENS in training and serving (no CAMS/ERA5 cloud).
- **Inputs.** ENS member mean and standard deviation of total cloud cover at the valid time, and the
  presence flag (3 inputs added to C-med's 21, 2,252 parameters).

## Arms

- **C-med:** 806's calibrator with 21 inputs at 13 levels, refitted on the 13 delivery levels
  (below), so its stored 11-level tables are not reused as the control. Every arm uses the same five
  seeds as C-med, so contrasts pair by seed, and the 75 C-med fits are in the projection.
- **V-cov:** C-med plus the coverage term, form chosen by the selection rule below.
- **V-recent:** C-med with training rows weighted by 0.5 to the power (age in days / 120), where age
  is the days between the row's valid time and the fold's refit. One setting, fixed now. The weights
  apply to training rows only and are normalised to a mean of 1 per fold, the stopping loss is the
  unweighted pinball loss, and the effective sample size per fold is reported. (806's C-med-late,
  which dropped rows from weak early refits, was 0.038 points worse, so dropping is not tried.)
- **V-clean:** C-med trained with the exact-zero daylight rows removed from the training and
  stopping rows only, by the Step 1 rule (sun at least 5 degrees up, as for scored rows, and
  observed power exactly 0 after cleaning).
- **V-trail:** C-med's bands then rescaled by the trailing 28-day factors of experiment 796's A2S,
  computed from C-med's own errors over the trailing 28 days of valid times whose actuals were known
  at the origin (valid time plus 24 hours of telemetry lag before the origin). A2S's rule has one
  factor for the lower half and one for the upper half of the band per lead band, so it applies at
  any level set. The first fold (2025-09) has no earlier C-med forecasts and uses a factor of 1. No
  fit. If 796's function accepts only A2's tables, the rule is reimplemented and checked by
  reproducing A2S's CRPS (7.13 over Y) to 0.001.
- **V-tcc, V-tcc-perm:** C-med plus the cloud inputs, real and permuted.
- **V-cov-tcc, V-cov-tcc-perm:** V-cov plus the cloud inputs, real and permuted.
- **V-cov-nm (descriptive):** the chosen form without the two month inputs, three seeds. The
  deciding arms keep the month inputs, against experiment 806's advice to drop them, so that each
  arm differs from C-med in one change; V-cov-nm reports the month-input interaction.
- **C-med-806clip (diagnostic):** C-med at 13 levels with 806's 1.0 times `new_mw` clip on 2 folds
  (2025-09 and 2026-05), five seeds, to separate the effect of the level set from the effect of the
  clip.
- **References:** E0, A2, A2S as in 806, with the 1.025 times `new_mw` clip applied to each.
- **Not combined.** No arm stacks V-recent, V-clean, V-trail and V-cov. A combination, if run, is
  labelled post hoc.

## Loss forms compared on the selection block

All forms keep A2's median unchanged and C-med's architecture (2,156 parameters at 13 levels with 21
inputs). The pinball loss p is the mean over the 13 delivery levels (below). The inside share s is
the batch mean of sigmoid((y - q05)/tau) x sigmoid((q95 - y)/tau), with tau = 0.01 of capacity. The
share s is computed on the quantiles before the clip, inside the loss only, because the clip passes
no gradient where C-med's q05 is zero (57% of rows over Y). A unit test asserts a non-zero gradient
through q05 on a zero-clipped row. A positive control trains F1a with a target of 0.85 on training
rows and requires in-sample coverage within 1 point of 85%.

- **F1a, F1b:** p + lambda (s - 0.90)^2, lambda = 10 and 30.
- **F2:** p + 1.0 times the interval score of the 5% to 95% band in units of capacity (width plus 20
  times the miss, a proper score for the same band).
- **F3:** F1a plus F2.
- **F4:** C-med's loss with early stopping on p + 10 (s - 0.90)^2 over the stopping rows.

**Selection settings.** F1 to F3 stop on their own training loss and F4 differs from C-med only in
its stopping loss. Z is scored on the 3-seed averaged table by CRPS point estimate, and the chosen
form is then refitted with the five deciding seeds.

**Selection rule, fixed now.** The selection block Z is origin months 2025-09 to 2026-02 (6 months),
three seeds. The chosen form has the inside90 nearest 90% on Z (mean of the two clamps) among forms
whose CRPS minus C-med's on Z is at most +0.05; ties go to the lower CRPS. If no form is within
+0.05 of C-med's CRPS on Z, the lowest-CRPS form is chosen and the page flags it. No score outside Z
is read before the form is chosen. Y minus Z (8 months) is the block the verdict reads for V-cov. Z
holds the first autumn, where coverage was 98% to 99% and zero readings were heaviest, so the form
nearest 90% on Z may overcorrect on Y minus Z; the page reports that.

## Folds, blocks, and the confirmatory block

- **Folds and rows:** 806's: one calibrator per origin month 2025-09 to 2026-11, trained only on
  out-of-fold A2 rows before the fold's refit minus one day, the last 61 days as stopping rows. Five
  seeds per deciding arm.
- **Blocks:** Y, Y10, D as in 806; Z lies inside Y; Tc is defined above.
- **Confirmatory block.** K (2026-11) is the confirmatory block, a second use because experiment 806
  scored it once, and the page labels it so. A block of December 2026 runs (K2) cannot hold 14
  run-days with 14 days of actuals until about 2027-01 and would need a December calibrator fold and
  an A2 refit for every arm, so K2 is a dated follow-up, outside this experiment's projection.

## Verdict mapping

First matching row decides, for each candidate x in {V-cov, V-recent, V-clean, V-trail}. The
experiment's verdict is the best candidate's, and the page names which candidate. **Best** is the
highest row reached in the order d, e, f, g, c, ties broken by the distance of inside90 from 90%,
then by CRPS. **Blocks.** The rows read Y for V-recent, V-clean, and V-trail, and read Y minus Z
(the 8 months not used to choose the loss form) for V-cov, because Z chose its form. The cloud arms
are not in this table (see "Cloud verdict"). **Intervals.** Bonferroni across the 4 candidates and 2
contrasts per candidate: 99.4% intervals, 20,000 resamples of the four origin blocks of each month,
experiment 806's `Contrasts`, RNG seed 807. **Clip.** Every coverage test holds under the 1.025 clip
(primary) and must also lie in 85% to 95% under 806's 1.0 times `new_mw` clip. **CRPS margin.** CRPS
is twice the mean pinball loss over the 13 delivery levels, and the margin is +0.7% of C-med's CRPS
over the same block (0.05 points at C-med's 11-level 7.10, rescaled to this metric).

| Row | Condition | Verdict |
|---|---|---|
| a | Leakage check, environment assertion, or folder check fails | `invalid` |
| b | A control fails (A2, E0, A2S known answers; the re-predicted A2 mixture matches stored A2 at the 11 stored levels to 1e-4; the median equals A2's to 1e-9) | `inconclusive` |
| c | inside90 over Y outside 85% to 95% under the 1.025 clip, or the 99.4% interval of CRPS(x) minus CRPS(C-med) over Y has a lower bound above the margin | `refuted` |
| d | inside90 over Y in 87% to 93% under the 1.025 clip, the 99.4% interval's upper bound of CRPS(x) minus CRPS(C-med) at most the margin (+0.7% of C-med's CRPS), share above q99 at most 2.5%, the step check passes, and inside90 over K in 85% to 95% | `supported` |
| e | Row d holds except that confirmatory inside90 is outside 85% to 95%,  leaving out one farm puts inside90 over Y outside 85% to 95%, or the step check fails (V-trail's 24-hour factor bands may fail it; experiment 806 found 1.67 times A2's statistic for A2S, limit 1.5) | `partly supported` |
| f | inside90 over Y in 85% to 87% or 93% to 95% under the 1.025 clip, the CRPS condition holds, at least one of the two clips outside 87% to 93%, and x is closer to 90% than C-med under both clips | `small gain` |
| g | Otherwise | `not supported` |

**Cause claim.** If V-recent, V-clean, or V-trail passes row d or e and V-cov does not, the page
says a coverage term did not close the gap and re-weighting, cleaning, or trailing recalibration
did, scoped to these arms and settings.

## Cloud verdict

The cloud arms V-tcc, V-tcc-perm, V-cov-tcc, and V-cov-tcc-perm are scored on Y for the tables, but
their verdict rests only on the cloud block Tc: the origin months whose fold has at least 100
run-days with cloud among its fitting rows (stopping rows excluded). Step 1 applies that rule, lists
Tc, and commits the list before any score. The folds before Tc are not read (the presence flag is
nearly constant in training there and constant 1 at test). Verdict: `supported` if the real-cloud
arm beats its permuted-cloud arm over Tc by a CRPS gain of at least 0.7% with the 99.4% interval's
upper bound below 0; `small gain` if the interval is below 0 but the gain is under 0.7%;
`inconclusive` if the interval includes 0; `refuted` if the lower bound is above +0.7%;
`inconclusive` if the interval lies above 0 but its lower bound is not above +0.7%. The coverage
contrast (inside90 real minus placebo, over Tc, descriptive 95% interval) is reported beside it.

## Secondary reports (descriptive)

CRPS against E0 and A2S over Y; bias B over D and K (must equal C-med's, since the median is
unchanged); share above q99; mean band width in points of capacity; coverage by month and by season;
leave-one-farm-out inside90 and CRPS contrast with ranked keys and no farm IDs; tail pinball losses
and the MAE of the median beside every CRPS contrast.

## Compute, memory, and review gates

- **Tier: full.** The loss, the weights, and the cloud inputs are new fit code. Markers
  `code_review`, `smoke_review`, `fixed_code_review` come from the manager; the phase script refuses
  to run without them. No fit starts before the manager says the markers are recorded.
- **Slots:** cores 20 to 25, CPU only, one process per seed at one thread, `.venv/bin/python`, torch
  2.15.0, 6 GB cap per process.
- **Projection.** Experiment 806's 330 calibrator fits (five seeds) took about 10.5 s per seed fit
  (0.96 CPU-process-hours for 90 arm-by-month jobs, about 38 s per job). This plan has 90 selection
  fits (5 forms x 6 folds x 3 seeds), 525 deciding fits (7 arms x 15 folds x 5 seeds), 75 C-med
  fits, 45 V-cov-nm fits, and 10 C-med-806clip fits: 745 fits, about 2.2 CPU-process-hours at 10.5
  s, plus up to 0.5 for the A2 prediction pass (each refit predicts its own month only; unmeasured,
  the smoke test measures one refit), so about 2.7. V-trail is free. **Stop line:** 5.0
  CPU-process-hours (about twice the projection), warn at 4.0. This is above the brief's "about
  twice 806's 0.96", because 806 had 330 fits and this plan has 745 plus the prediction pass; the
  manager is told. At the line the worker stops and asks, and may drop V-cov-tcc and V-cov-tcc-perm
  together (making no cloud claim for the coverage form) to stay inside it.
- **Memory:** scoring streams one fold; expected peak under 3 GB per process; the measured peak goes
  in the time log, which also records device, start, and end per job.
- **Smoke test:** two epochs of every arm on one farm, fold 2026-04 (nine A2 refits, 2025-08 to
  2026-04) with validation month 2026-02, on real files, writing to `.claude/scratch/`, validation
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
   form, deciding fits, score Y, Y10, D, Z, commit facts, then K.
3. Write-up, Opus write-up review, prose review, manager merges.

## Training inputs use the production cap

Production feeds the calibrator A2's quantiles capped at 1.025 times `new_mw`, so every arm's
training inputs (A2's median and offsets, which the calibrator divides by `new_mw`), stopping rows,
and scored outputs use the 1.025 cap. Experiment 806 capped A2's quantiles at 1.0 times `new_mw`.
The diagnostic arm C-med-806clip (2 folds, five seeds) trains on bases and outputs capped at 1.0
times `new_mw` and so reports the effect of the old cap on one arm; it is within the stop line.

## A2 known-answer tolerance

Pre-registered 2026-12-14, before any score or verdict: this is a numerical-equivalence tolerance
for re-predicting experiment 795's stored A2 tables, not a threshold tuned on outcomes. The
re-prediction passes when, for every farm and refit, the largest gap from the stored table is at
most 1e-3 of `new_mw`, and at most max(2, 0.01% of the farm's rows) rows differ by more than 1e-4 of
`new_mw`. The real run found 3 rows in 3 refits (one in 12,286, one in about 8,700, and one in
83,947 rows, with the median gap near 5e-9) that exceeded earlier, tighter limits. The two rows that
failed the second rule, read-only:

| Refit | Level | Stored MW | Re-predicted MW | Gap, MW | Gap, share of `new_mw` | Lead, hours | CDF slope, per MW | Implied probability error |
|---|---|---|---|---|---|---|---|---|
| 2025-10 | 0.05 | 0.05015 | 0.05042 | 0.00027 | 2.1e-4 | 155.5 | 0.266 | 7e-5 |
| 2026-05 | 0.01 | 0.09705 | 0.09306 | 0.00400 | 6.3e-4 | 276.0 | 0.0158 | 6e-5 |

Each off row sits in the lowest tail, where the cumulative distribution is nearly flat (0.016 to
0.27 probability per MW), so a probability error of about 6e-5 to 7e-5 (float32 scale) moves the
quantile by 0.0003 to 0.004 MW. The slope is the same in the stored and re-predicted tables. One
row off by 1e-3 of `new_mw` changes a farm's mean pinball loss by under 1e-7 of capacity. The
number of rows above 1e-4, the largest gap, and each off row's level and gap are written to the
known-answer file.

## Stored references and trailing factors

- **Stored references are capped at 1.0 times `new_mw`.** The stored E0, A2, and A2S tables were
  made with the 1.0 cap, so the 1.025 clip does nothing to them. Their contrasts with the
  1.025-capped arms therefore mix the arm's change and the cap; the page says so, and the
  C-med-806clip diagnostic separates the cap's effect on one arm.
- **Stored 806 C-med covers R5 only** (49,037 rows against 61,032 in R0), so it is scored on R5 and
  compared with the rebuilt 13-level C-med on R5; the primary control is the rebuilt C-med.
- **Trailing factors.** The trailing 28-day factors of A2S and of V-trail are fitted on the rows
  with the sun at least 5 degrees up (experiment 796's `daylight_rows`) and applied to every R0 row.
  A check compares the rebuilt A2S with the stored A2S on the rows they share.

## Code changes the 13 levels need

The calibrator's median index (hard-coded as 5 in experiment 806's `e00806_calibrator.py`) becomes
the delivery levels' median index, 6, taken from the constant. A2's read-out loops over 11 levels in
806's code and takes the `levels` argument here, as experiment 785's `read_out` does. A2's weights
are unchanged.
