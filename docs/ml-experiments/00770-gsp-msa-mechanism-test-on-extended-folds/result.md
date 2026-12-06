---
id: "00770"
slug: gsp-msa-mechanism-test-on-extended-folds
title: >-
  On 20 monthly folds at the 2 grid supply points, does the axial-attention demand network gain from
  training on injected persistent level steps because it learns to follow a level, and does it close
  its gap to the production network when it reads power at the 3.5-hour delay?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
  - hierarchy-and-pooling
status: finished
verdict: inconclusive
kind: other
size: >-
  Anything else, not simple. (1) It stores about 1,000 fitted state files of the axial-attention
  network, their forecasts at 13 levels, loss histories, and score tables, about 5 GB; (2) more than
  one design defensibly tests the hypothesis (which placebo, how the history-only arm is built, how
  the seam is stitched), so the plan fixes one of each and gives the reason; (3) it adapts
  experiment 756's code (about 9,000 lines) to a longer fold set and a longer ECMWF ensemble
  history, so its callers cannot be named without searching; (4) it touches no serving path and no
  degradation rule; (5) it changes no contract. Reviews, set by the manager's brief: an Opus review
  of the plan and the code together, a second Opus review of the fixed code before the first long
  run, a smoke run, an Opus results review, an Opus prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 756's axial-attention demand network (the MSA), trained on persistent level steps that
  shift the history and the target together (M1), scores better at series 28 (Bicker Fen 132kV) than
  the same network trained on steps whose size and sign are drawn independently for the history and
  the target (M1P, the placebo) and than the same network trained on steps in the history only (MH),
  because M1 learns to carry a recent demand level forward, and not merely to tolerate steps.
  Separately, the MSA with its newest power reading 3.5 hours old at the 09:00 UTC origin (M0f), as
  the production network reads it, scores closer to arm R than experiment 756's MSA, whose newest
  reading is 24 hours old.
prediction: >-
  Written before any fit. At series 28, all leads, development valid times before 2026-07-01 (20
  origin-month blocks, 2024-11 to 2026-06): N1 (M1 minus M1P) is below zero with an upper bound
  below zero; N2 (M1 minus MH) is below zero with an upper bound below zero; N3 (M0f minus arm R)
  has a point below +0.30 and may have an upper bound above zero. The prediction fails if either
  of N1 and N2 has its point above zero. Experiment 756's D1 (M1 minus M0, -0.20 on 8 months) and
  experiment 761's finding that a recalibration of M0 did not reproduce M1's gain suggest that M1's
  gain is real, but 761's recalibration failed, so the likeliest verdict is `inconclusive`.
decision_rule: >-
  Three counted contrasts at series 28, all leads, valid times before 2026-07-01 (20 origin-month
  blocks), each the 13-level CRPS (in points of effective capacity, negative is better) of the
  first arm minus the second: N1 (M1 minus M1P, paired by seed), N2 (M1 minus MH, paired by seed),
  N3 (M0f minus arm R, unpaired; arm R is experiment 760's 10-seed average, stitched forecasts of
  MSA arms against unstitched arm R). Each interval is the point plus or minus z = 2.3940 (two-sided
  98.33%, a Bonferroni correction over 3 contrasts) times the square root of the data variance (a
  month-block bootstrap of the per-row contrast, 20,000 resamples) plus the seed variance (the
  delete-one-seed jackknife variances of the two averages, summed), as in experiments 756 and 761.
  The smallest gain worth porting is not set: no MSA arm is portable before the believability and
  lower-tail problems are fixed, so every verdict is scientific. Porting would need N3's upper
  bound below -0.17 (experiment 756's threshold) after stitching. Verdict, first row that matches,
  tested in the order 0, 1, 5 (futility case only), 2, 3, 4, 5 (points case), 6 (a fired futility
  ends the run): (0) stopped, a stop rule fired, verdict as the stop rule states; (1) `invalid`, a
  leakage, poison, or origin-time test failed on a scored run; (2) `failed`, an arm has fewer than 4
  seeds on any development fold; (3) `supported`, N1 and N2 both have their upper bounds below 0;
  (4) `partly supported`, exactly one of N1 and N2 has its upper bound below 0, or N3's upper bound
  is below 0; (5) `not supported`, the futility rule fired, or both N1's and N2's points are above
  0; (6) `inconclusive`, every other case. The sealed block (origins of 2026-07 and 2026-08, valid
  times before 2026-09-15) is scored once, after the development verdict is committed and the
  manager has written the sealed marker; it can veto a port or a `supported` reading (a point of N1
  or N2 above zero there) and cannot create one. Stop rules: timing gate at 14.0 GPU-process-hours
  projected; after the four screen folds (2025-02, 2025-08, 2026-01, 2026-06) stop with row 5 if
  every arm's 4-seed CRPS at series 28 is at least 0.40 points above arm R's on the same rows; stop
  at 14.0 GPU-process-hours spent, whatever the phase. If the timing gate projects over 14.0, arm
  M0g is dropped first and the manager is told.
benchmark: >-
  Experiment 760's stored arm R (10 seeds, 13 levels, the 20 development folds 2024-11 to 2026-06),
  month-by-half-hour climatology, and the production manual heuristic as experiment 760 stored them.
  M0 is the reference for the reported contrasts.
row_set_id: >-
  extended_folds_2024_11_to_2026_09_daily_12utc (experiment 760's rows), restricted to valid times
  before 2026-07-01 for every counted and secondary reading.
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the mean
  pinball loss over NGED's 13 delivery quantile levels, after stitching each MSA arm. Also the
  normalised MAE of the median, the mean error of the median, q01, q05, q95, and q99 coverage and
  pinball loss, the lead-day seam excess at 12:00 UTC before and after stitching, and the mean
  absolute half-hourly change of the median forecast as a smoothness measure.
best_arm: >-
  No arm is best. At series 28 over the 20 development folds, M0f (power at 3.5-hour delay) scored
  11.678 and arm R 11.681 points of effective capacity. The step arm M1 scored 11.734, the plain
  MSA M0 11.753, and climatology 13.571.
headline: >-
  Training the axial-attention demand network on persistent level steps (M1) did not beat the
  placebo (-0.024, interval -0.243 to +0.194) or the history-only steps (-0.021, interval -0.241 to
  +0.198) at series 28. Reading power at 3.5-hour delay (M0f) gave no detectable difference from arm
  R (-0.003, interval -0.369 to +0.363).
take_home_message: >-
  Teaching the demand network to follow a level step did not give a gain that we can tell from noise
  at Bicker Fen, and its score at Walpole was no better (the point was worse, with an interval
  spanning zero). With the newest power reading 3.5 hours old, the network's score could not be told
  apart from arm R's. The interval is wide enough to hide a difference of 0.37 points of capacity
  either way, and the plain network at the 24-hour delay could not be told apart from arm R either.
lessons:
  - >-
    Of the step arms, only M1 followed a persistent step more than the plain MSA (0.27 against 0.21,
    ideal 1), and M1 followed a temporary move just as much (0.29, ideal 0). On 2 folds and 2 seeds
    the readout does not show step training teaching any arm to tell a level change from a blip.
  - >-
    With 4 seeds per arm, the seed term (0.05 to 0.07 points) and the month-to-month data term (0.06
    to 0.07 points for N1 and N2) were each larger than the contrasts' points (about 0.02), so the
    20 folds could not resolve a gain below about 0.2 points at series 28. More seeds alone would
    narrow N1's interval only to about 0.14 either side.
  - >-
    Experiment 760's stored ensemble table lacks series-28 rows on several day ranges, so history
    cells on those days fell back to analysis weather, and a pre-registered reading without the
    affected origins gave the same verdict row.
advice:
  - >-
    Do not run more step-injection arms of the axial-attention demand network at series 28 with 4
    seeds per arm, because the seed and data noise hide any gain below 0.2 points (N1, N2).
  - >-
    Read power at 3.5-hour delay when comparing the axial-attention demand network with arm R,
    because arm R reads power at that delay in production; at series 28 neither delay gave a
    detectable difference from arm R (N3).
  - >-
    Check experiment 760's stored ensemble table for missing series-28 days before using it as
    input, and report the share of history cells that fall back to analysis weather (ENS gap
    section).
date: 2026-12-05
production_status: not-for-production
adopted_in: none
---

**Question.** This experiment asks whether a neural network that forecasts demand at two grid
supply points gains from being trained on artificial persistent level steps added to both its input
history and its target, and whether giving it a 3.5-hour-old power reading changes how it scores
against arm R, the lag-enabled mixture-density neural network from experiment 740. The two sites are
series 28 (Bicker Fen 132kV, effective capacity 170.9 MW) and series 27 (Walpole 132kV, effective
capacity 384.3 MW). A grid supply point is where the electricity transmission network feeds a
distribution network.

**Result.** The experiment is inconclusive (verdict row 6: none of the three counted intervals
excludes zero). The score is CRPS (continuous ranked probability score) in percentage points of the
site's effective capacity, and lower is better. At series 28 over 20 monthly folds from 2024-11 to
2026-06, N1, N2, and N3 (the three contrasts the decision rule reads) all contain zero. The sealed
block (forecasts from origins in July and August 2026, held back until the verdict was committed)
was scored once afterwards and vetoes nothing.

## Arms in brief

- **M1** is the axial-attention network (the MSA) trained on persistent steps that shift the history
  and the target together. **M1P** is the placebo, with independent steps for target and history.
  **MH** has steps in the history only. **M0** is the plain MSA. **M0f** is M0 reading power at
  3.5-hour delay. **Arm R** is experiment 740's network, as experiment 760 stored it (10 seeds).

## Take-home message

**The step arms gained nothing we can tell from noise, and power at 3.5-hour delay could not be told
apart from arm R.**

- M1 minus M1P is -0.024 and M1 minus MH is -0.021, so the step arms are no better than their
  controls within the noise.
- M0f minus arm R is -0.003 (interval -0.369 to +0.363). The interval shows no detectable difference
  and cannot rule out a true difference of up to 0.37 points either way.
- At series 27, M1 scores worse than M0 (+0.176, interval -0.085 to +0.436), and all four seed pairs
  are worse. This reading is secondary and outside the decision rule.

## Readouts beyond the score

**Stitching cuts the jump at the 12:00 UTC seams by a factor of about ten and leaves the forecast's
roughness almost unchanged.** The seam excess of the stitched MSA arms is 0.10 to 0.18 points of
capacity, against 1.4 to 3.0 before stitching and about 0 for arm R. The mean absolute half-hourly
change of the median forecast (smoothness) is 3.0 to 3.5 points for the stitched MSA arms. Arm R's
is 3.0 at series 28 and 2.6 at series 27. Stitching changes the smoothness of every MSA arm by less
than 0.05 points.

**Of the three step arms, only M1 moved its median further after a persistent step than the plain
MSA did, and every arm moved about as far after a temporary move as after a persistent one.** On
the injected-step bank (both series, 2 folds, 2 seeds, mean over onset ages and lead days), M1 moved
its median by 0.27 of a persistent step, M0f by 0.26, M0 by 0.21, and M1P and MH by 0.16, where the
ideal is 1. After a temporary move, where the ideal is 0, the arms moved by 0.29 (M1), 0.23 (M0f),
0.21 (M0), and 0.16 (M1P and MH). The readout has no interval, and M1's two seeds differ by 0.03.

## Figures

![Counted contrasts and their intervals at series 28](headline.svg)

![Series 28, a winter forecast from 12:00 UTC, all 14 days](forecasts_series_28_winter.svg)

![Series 28, a summer forecast from 12:00 UTC, all 14 days](forecasts_series_28_summer.svg)

![Series 27, a winter forecast from 12:00 UTC, all 14 days](forecasts_series_27_winter.svg)

![Series 27, a summer forecast from 12:00 UTC, all 14 days](forecasts_series_27_summer.svg)

![Loss curves of the three training stages](loss_curves.svg)

![Gallery of the injected steps on real history](gallery_steps.svg)

**Stitching removes the jump at the 12:00 UTC seams without making the forecast rougher.** The seam
excess of the stitched MSA arms is 0.10 to 0.18 points of capacity, against 1.5 to 2.9 before
stitching. The mean absolute half-hourly change of the median forecast (smoothness) is 3.0 to 3.5
points, against 3.0 for arm R, and stitching barely changes it.

**The step arms follow a persistent step more, but not selectively.** On the injected-step bank (2
folds, 2 seeds, mean over onset ages and lead days) M1 moved its median by 0.27 of a persistent
step, M0f by 0.26, M0 by 0.21, and M1P and MH by 0.16. The ideal is 1. M1 also moved by 0.29 of a
temporary move, where the ideal is 0.

## Checks

- The leakage checks passed on the final code: the poison checks on prediction and training inputs
  at fold 2025-03, the origin-time checks on 4 folds chosen for spot checks with the default and
  fresh builds, and the hidden-power gate (maximum absolute difference 0.0 for M0, M1, and M0f).
- The synthetic check on fold 2026-01 found an injected step in 0.27 of the 256 training samples
  checked for M1, M1P, and MH, with both signs, and the placebo target differed from the history
  step on every sample.
- No arm had fewer than 4 seeds on any development fold, and the sensitivity reading without the
  series-28 gap-day origins gave row 6 again.
- The sealed block was scored once, after the verdict commit and the sealed marker. It was scored
  before the results review finished.

## Method

Every MSA arm refits monthly on the 20 extended folds in experiment 756's three training stages, and
reuses experiment 760's pre-trained stage 1 encoders. Each MSA arm reads ensemble summaries from the
European Centre for Medium-Range Weather Forecasts (ECMWF) that are held flat across each forecast
step. N3 therefore cannot be compared with an arm that reads smoothly interpolated ensemble weather.
Each arm has 4 seeds. Every MSA arm is stitched with experiment 761's rule before scoring. Intervals
combine a month-block bootstrap with a delete-one-seed jackknife, as the decision rule states. The
sections below are the plan as committed, with the notes added during the run.

## Files

- `ml-experiments/00770-gsp-msa-mechanism-test-on-extended-folds/`: `run_phases.sh` and `gpu.sh`
  run the phases, `e00770_fit.py` and `e00770_predict.py` fit and forecast, `e00770_score.py` and
  `e00770_report.py` score and write `scores/verdict.json`, `e00770_sealed.py` scores the sealed
  block, and `e00770_figures.py`, `e00770_gallery.py`, and `e00770_readouts.py` draw the figures.
- Experiments 578, 581, 632, 667, 709, 713, 725, 740, 753, and 761 supply imported modules.
- Private data are under `data/ml-experiments/00770-gsp-msa-mechanism-test-on-extended-folds/`.

## Why the step arms run

**Experiment 761 said to run the M1 arms, but only because a recalibration failed.** The
pre-registered rule of the research plan runs the M1 arms if K1 (M1 minus a recalibrated M0) has a
point below -0.05. K1 is -0.5833 (97.5% interval -1.4154 to +0.2488), so the rule says run. The
interval contains zero, and the recalibration scored worse than M0 itself, so K1 does not show that
M1 beats calibration. It shows that this recalibration cannot explain M1's gain. This experiment
exists to test the mechanism directly, with a placebo and a history-only arm.

**The one-network-per-GSP arm runs on a weak signal.** The plan runs M0g if experiment 760's RG
beats R by a point at either GSP on development months. RG minus R is -0.065 at series 28 and -0.040
at series 27. RG's sealed block read +0.165 at series 28, the opposite sign. Nothing ships on
experiment 760 alone, and M0g is a research arm that the timing gate drops first.

## Which weather interpolation each arm reads

**Every MSA arm reads step-held ECMWF ensemble summaries, so N3 is not comparable with a smooth-ENS
arm.** The history rows and target rows read the stored `ft` table of experiment 560 with experiment
562's B1 columns, which hold the ensemble mean and spread flat over each 3-hour or 6-hour step.
Experiment 760's arm R reads the same step-held summaries, so N3 compares like with like. The
standing smooth-ENS rule (experiment 745) says a contrast against an older step-held arm needs a
smooth control, or must say it is not comparable. N3 is against arm R, which is also step-held, and
no arm here has a smooth control. The recipe is not changed without asking the manager.

## Deviation from the plan: a gap in the stored ensemble table at series 28

**The first plan assumed that the long ensemble cache leaves no history cell on analysis weather.
That assumption is false.** Experiment 760's stored ensemble table (`expected_ft_*`) has no rows on
a few days, so a history cell on those days falls back to the analysis weather of the past (analysis
weather is past data, so there is no look-ahead). The days are, for series 28: 2023-05-05,
2025-01-18 to 2025-01-21, 2025-04-12 to 2025-04-14, 2025-07-01, 2025-08-18 to 2025-09-18,
2026-03-26, and 2026-08-16; and for series 27: 2023-05-05, 2025-07-01 to 2025-07-02, 2026-03-26, and
2026-08-16. The table was read from the stored file, and the check compares these days with the days
that the code finds missing in each fold's stage 2 window, fold by fold. In the 730-day window of
fold 2026-01, 4.87% of the half-hours of series 28 and 0.06% of series 27 are affected, which is
2.47% of both series' history cells. Experiment 760's page documents 21 whole days from 2025-08-20
with no cleaned power reading at series 28, and the August to September gap lies inside that
stretch, so that gap probably comes from the same missing readings. Experiment 760's arm R reads the
same stored table, so arm R shares every gap. The other gap days have not been matched to missing
readings.

**The first smoke run stopped on a 1% limit that this plan had not stated.** The code's limit on the
share of fallback cells per fold was 1%. The check failed at fold 2026-01 (2.47%), before any fit or
score existed, and the limit was then set to 5% per fold, as an input-coverage gate. The gate
applies to the share of the training window only, pooled and for each series alone, and the report
prints both for every fold. The shares at the scored origins are printed beside them and are not
gated, because the gap makes them large at series 28 in the months around it (a simulation gave 34%
at 2025-08, 71% at 2025-09, 13% at 2025-01, and 10% at 2025-04). Every arm, arm R included, reads
the same cells there.

**One sensitivity reading is pre-registered before any fit.** Drop every scored origin whose series
28 history window touches a series 28 gap day listed above, for all arms including arm R, and
recompute N1 to N3 and the screen. This reading is reported beside the primary reading and does not
replace it. The gap rows are not masked, because that would give the arms different row sets. The
seed term of the sensitivity intervals reuses the primary reading's delete-one-seed jackknife
variance, because the scorer keeps jackknife sums per fold and not per origin; the report states
this approximation.

## Arms

All arms have 4 seeds (0 to 3), as the seed note below explains. Every arm is stitched with
experiment 761's rule (a blend of the 12:00 UTC seam jump over the first 6 hours of the next lead
day) before scoring and plotting.

- **M0:** experiment 756's M0, refitted on the extended folds, with the long ensemble cache (from
  2020-10-15) for the history rows, so no training cell falls back to analysis weather because the
  short cache started in 2024-04.
- **M1:** M0's stage 1, then stages 2 and 3 on persistent steps (probability 0.3, depth 3% to 30% of
  capacity, random sign, added to every history token at or after the onset and to every target
  token). Paired with M0.
- **M1P (placebo):** as M1, with an independent draw of depth and sign for the target.
- **MH (history-only):** steps in the history only, target unchanged.
- **M0f (fresh power):** M0 with `POWER_CAP_STEPS` set so the newest reading is 3.5 hours old at the
  09:00 UTC origin. It changes stage 1, so it is unpaired with M0.
- **M0g (conditional):** M0 fitted separately for each GSP.

**Counted contrasts:** N1, N2, and N3, defined in the front matter. **Reported, not counted:** M1
minus M0, each arm minus arm R, M0g minus M0, the follow share on the injected-step bank, the
training-minus-validation loss gap, the seam excess after stitching, and the lower-tail coverage at
q01.

## Folds, data limits, and the sealed block

- **Development:** 20 monthly folds, 2024-11 to 2026-06. M0 fits stage 1 on arm R's frozen
  pre-trained encoders (experiment 760, same fold and seed). M1, M1P, and MH start from M0's stage
  1.
- **Sealed:** origins 2026-07 to 2026-08 (two origin-months), scored once, after the development
  verdict is committed and the manager has written the sealed marker.
- **Post hoc narrowing, made before any score:** the brief's sealed block was 2026-07 to 2026-09.
  The CAMS shortwave grid of the input closure ends on 2026-09-11, so 17 of the 30 origins of fold
  2026-09 read CAMS data that does not exist, and the fold is dropped. With two origin-months
  instead of 20, a sealed interval would be about three times as wide as a development interval (the
  square root of 20 over 2), so the sealed block gives a sign and no usable interval. It can veto a
  port and cannot create one.
- **No fold 2026-10 or later, and no November 2026 ERA5 fetch.** The maintainer has not approved the
  fetch.
- **Anonymisation:** only series 27 and 28, which are grid supply points. No metered generator
  series enters.

## Budget note: the stop line was raised once, before any score

**The stop line is 14.0 GPU-process-hours, raised once from 12.0 by the manager before any fit or
score.** The brief's 12.0 hours left out the 1.564 hours that the smoke run and the checks had
already spent. The rule that arm M0g is dropped first stays. If the projection without M0g still
exceeds 14.0, the timing gate stops the run and the manager decides the cut (the manager's candidate
is 4 seeds instead of 5) before any fit.

## Seed count: 4 seeds per arm, decided after the timing gate

**Every MSA arm has 4 seeds (0 to 3), not 5.** The timing gate (phase P3, fold 2026-01, seed 0)
projected 13.90 GPU-process-hours at 5 seeds without M0g, only 0.10 hours under the 14.0 stop line,
and 16.96 with M0g. The manager chose 4 seeds for every arm after the planned seed-0 timing score of
fold 2026-01, whose CRPS was not read by anyone (the log line printed only the row count). The cut
follows from the projection alone and applies to every arm. The same formula projects 12.27 hours at
4 seeds without M0g. Arm M0g is dropped. The decision rule already requires at least 4 seeds on
every fold, so rows 2 and 5 are unchanged. The seed term of the intervals comes from 4 seeds, which
widens it slightly. The paired contrasts N1 and N2 use seeds 0 to 3, and N3 compares the 4-seed M0f
average with arm R's 10-seed average.

## Injected share and fallback margin

**The share of injected samples is below 0.3 of all samples.** A sample with no visible history
token is never injected, so the realised share of all samples is about 0.19 to 0.24, as in
experiment 756. The `synthetic` check therefore divides by the injectable samples (those with at
least one visible history token) and fails a share more than 4 standard errors from 0.3.

**The fallback gate has little margin at series 28.** The share of series 28's training history
cells on analysis weather is 4.88% from fold 2025-10 on, against the 5% limit, a margin of 0.12
percentage points. The counts are fixed by the stored table and are not sampled, and the same gap
days stay in every later fold's window. A check over all 22 folds (default and fresh history ages)
gives a maximum pooled share of 2.47% and a maximum series 28 share of 4.88%.

## Run note: partial score files from the timing step

The planned timing step (phase P3) scored seed 0 of fold 2026-01 and wrote
`scores/losses/2026-01.parquet`, `scores/jack/2026-01.parquet`, and `scores/meta.json`. The scorer
writes each fold's tables atomically and rewrites `meta.json` on every run, so the screen scoring
(phase P4) and the full development scoring (phase P8A) overwrite those partial files with the
4-seed tables before the report reads them. The report counts the seeds of each arm per fold from
the model names in `scores/losses/<fold>.parquet`, so a partial file left in place would read as one
seed and give verdict row 2; the overwrite prevents that.

## Known minor limits of the code

- **Futility ignores the seed count on the screen folds.** An arm with fewer than 4 seeds on a
  screen fold would give row 5 instead of row 2. A failed fit stops the chain before scoring, so
  this is unlikely.
- **The jackknife docstring says "3 and 4 seeds" although every fold has 4 seeds.** No code change.
- **The label of `check-ens-fallback-all` in `run_phases.sh` is `cpu`.** See the departures section.
- **`logs/m0g_dropped` is not cleared by a later passing projection.** A run that dropped M0g keeps
  dropping it until the file is deleted by hand.

## Departures from the phase script

- **The step `check-ens-fallback-all` was labelled `cpu` and needs the GPU.** `gpu.sh` hides the GPU
  on a `cpu` step, and experiment 574's closure code moves a table to CUDA, so the step failed with
  "No CUDA GPUs are available" (exit 3). The three remaining steps of phase P0 were run by hand
  through `gpu.sh` with the same `code_review` gate: `ens-fallback-all` as a GPU step (exit 0),
  `synthetic` on fold 2026-01 (exit 0), and `storage` (exit 0). The label fix in `run_phases.sh` is
  left for a later pull request or a re-review that refreshes the markers.

## Compute

Slot: cores 0 to 7 and one GPU process (12 GB cap), a `systemd-run` scope (MemoryMax 32G,
MemorySwapMax 0, OOMPolicy continue), one BLAS thread, `taskset`. Estimate: M0 and M0f about 5.0
GPU-process-hours, M1, M1P, and MH about 3.6, the sealed folds about 0.6, so about 9; M0g adds
about 2.5. Timing gate at 14.0 projected, stop at 14.0 (see the budget note above). Peak memory of
the scorer: one fold and one seed at a time, under 8 GB.

**The timing gate's projection.** For each arm, S is the seed-0 time (fit plus predict) of the
timing fold 2026-01, F is the fixed cost measured on the smoke fold 2025-03, and the marginal cost
per fit is M = max(S - F, 0.2 S). The full run costs 22 folds times the sum of F, plus 22 folds
times 4 seeds times the sum of M. The projected total is the hours already spent, plus 1.1 times the
full run less the seed-0 lines already run, plus the hidden-power gate's fits, plus 0.3 hours for
the follow-share bank and 0.1 hours for the gallery. The gate prints the total with and without M0g.
A total over 14.0 hours without M0g stops the run and goes to the manager. The manager's pre-run
estimate is about 13 GPU-process-hours without M0g and about 16 with it, so the cut (candidates:
fewer seeds on MH and M0f, fewer folds) is the manager's to decide before any fit.

## Standing practices followed

Monthly refits, cleaned data (`substation_zero` half-hours dropped, counted per fold), and the
saved fitted models, stored forecasts reused (arm R from experiment 760), tails and smoothness
reported, example forecasts before and after stitching at both GSPs in winter and summer with the
12:00 UTC seams marked, loss histories plotted, a synthetic world gallery of the injected steps, and
a time log per phase. Every phase has its review marker, written by the manager after a fresh Opus
review.

## Development verdict

**Development verdict: inconclusive (verdict row 6).** All three counted intervals at series 28
contain zero. The development scorer printed the three counted contrasts, in percentage points of
effective capacity, for all leads on valid times before 2026-07-01, with z = 2.3940:

- N1, M1 minus M1P (paired by seed): -0.024, interval -0.243 to +0.194.
- N2, M1 minus MH (paired by seed): -0.021, interval -0.241 to +0.198.
- N3, M0f minus arm R (unpaired): -0.003, interval -0.369 to +0.363.

Mean CRPS at series 28 over the 20 development folds: M0f 11.678, arm R 11.681, M1 11.734, M0
11.753, MH 11.755, M1P 11.758, climatology 13.571. The four screen folds alone ranked the arms
differently (arm R 10.93, M0f 10.94, M0 10.98, M1 11.03, MH 11.07, M1P 11.08); the screen means
served only the futility check. At series 27, a secondary reading outside the decision rule, M1
minus M0 is +0.176 (interval -0.085 to +0.436), and all four seed pairs are worse for M1. The
pre-registered sensitivity reading drops every scored origin whose history window includes a day
missing from experiment 760's stored ensemble table at series 28, and it leaves 19 of the 20 month
blocks. It gives the same row. The sealed block can only veto a row-3 verdict, so with row 6 it
changes nothing.

## Sealed block

**The sealed block (origins 2026-07 and 2026-08) was scored once, after the development verdict, and
it vetoes nothing.** Its point estimates are read for their signs only, in points of effective
capacity:

- N1, M1 minus M1P: +0.014 at series 28, -0.078 at series 27.
- N2, M1 minus MH: -0.029 at series 28, +0.087 at series 27.
- N3, M0f minus arm R: +0.075 at series 28, -0.516 at series 27.

The development verdict is row 6, so the veto rule does not apply and the verdict stays
inconclusive. Had the development verdict been supported, the sealed N1 point at series 28 (+0.014)
would have vetoed it. The sealed N3 point at series 27 (-0.516) is unpaired, rests on 2 months, and
has no interval.
