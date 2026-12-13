---
id: "00800"
slug: solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens
title: >-
  Does a solar network pre-trained on 15-minute CAMS and ERA5 estimates of past weather and then
  fine-tuned on ENS forecasts have a smaller autumn bias, without a larger error, than the network
  trained on ENS and than the network trained on past weather and fed ENS, and does a trailing
  28-day bias correction add anything?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: planned
kind: other
date: 2026-12-13
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (quantile tables per refit and seed),
  network state files, and per-epoch loss histories in the data folder only. (2) More than one
  design would test the hypothesis: the plan fixes two routes (fine-tune the stored pre-trained
  network, arm F, and train one network on both kinds of rows with a source flag, arm M, then
  fine-tune it, arm MF) and a mandatory control for the extra training stage (arm E0F). (3) Spans
  code from experiments 666, 742, 745, 791, 792, and 795. The reused code is imported without
  edits, but the fine-tune loop (load a stored state, fresh AdamW at 2e-4, patience), the
  two-source design matrix of arm M, and the source-flag column are new code, and the code review
  is told so. (4) Touches no serving path, no degradation rule, and no production package. (5)
  Changes no contract. Reviews: a fresh Opus review of this plan (rounds 1 and 2 failed, round 3 checked
  the fixes),
  of the reused code (a diff against the reviewed commit), and of the write-up; the full tier
  (markers `code_review`, `smoke_review`, and `fixed_code_review`, recorded by the manager); the
  manager's audit; and a Sonnet prose review.
hypothesis: >-
  A solar network that is first pre-trained on 15-minute CAMS irradiance and ERA5 weather and then
  fine-tuned on ENS forecast rows (arm F) has a smaller autumn bias than the same network trained
  on ENS (arm E0), and a bias no larger than E0 with a trailing 28-day bias correction (arm E0B),
  without a higher mean absolute error or continuous ranked probability score (CRPS) than E0, and
  has a lower CRPS than the pre-trained network fed ENS without fine-tuning (arm A2) without an
  autumn bias larger than A2's by more than 1.0 point. The mechanism is that pre-training teaches
  the map from irradiance to power without the bias of the ENS irradiance in the training years,
  and the short fine-tune on ENS rows restores the bands that A2 lacks (A2's forecasts of
  experiment 795 exceed their 99th percentile in 5.9% of observations, against 1.6% for E0). The
  gain must come from the pre-training information: E0F, the E0 network given the same fine-tune,
  is the control for the extra training stage.
prediction: >-
  Written before any fit. B(arm, block) is the mean over the block's origin months of the absolute
  monthly mean error of the median, in points of capacity (experiment 795's statistic). Every
  contrast is written comparator minus subject (F, FB, M, or MF), so a positive value favours the
  subject. From experiment 795, block D: B(E0) 5.46, B(E0B) 3.44, B(A2) 1.69; block K: B(E0) 8.63,
  B(E0B) 1.65, B(A2) 6.01. (1) The fine-tune pulls the network back toward E0: B(F, D) is 3.5 (2.0
  to 5.0). So the contrast E0 minus F on bias in D is +2.0 (0 to +3.5), A2 minus F is -1.8 (-3.0
  to -0.5), and E0B minus F is -0.1 (-1.5 to +1.5). (2) E0 minus F on the mean absolute error
  (MAE) in D is +0.2 (-0.3 to +0.6), because experiments 275 and 430 found a gain of 0.55% and a
  loss of 0.30% for the same step on the older backtest. (3) E0 minus F on CRPS over Y is -0.1
  (-0.3 to +0.1), and A2 minus F on CRPS over Y is +0.4 (+0.2 to +0.6), because the fine-tune
  widens the bands. (4) The extra- stage control E0F keeps most of E0's bias: B(E0F, D) is 5.0
  (3.5 to 6.5), so E0F minus F on bias in D is +1.5 (0 to +3.0). (5) B(FB, D) is 2.4 (1.2 to 3.6),
  a gain of about 1.1 over F. (6) B(M, D) is 4.5 (3.0 to 6.0), so E0 minus M on bias is +1.0 (-0.5
  to +2.5), and MF is within 0.5 points of F on bias. (7) Per autumn (S_y = M(F, y) minus M(E0,
  y), y the autumn), E0 minus F on bias is +0.5 (-1.5 to +2) in autumn 2025 and +3.5 (+0.5 to
  +5.5) in autumn 2026. (8) On K, the blind block for F, FB, E0F, E0FB, M, MB, MF, and MFB (the
  reference arms' K scores are already published): B(F, K) is 7.0 (4.5 to 9.5), B(FB, K) is 3.0
  (0.5 to 6.0), B(E0F, K) is 8.0 (6.0 to 10.0), and E0 minus F on bias in K is +1.5 (-1 to +4).
  (9) Predicted verdict, which follows from the point predictions: criterion (b) of the decision
  rule fails (A2 minus F on bias is -1.8, under the -1.0 limit), criterion (a) is about even (+2.0
  against max(1.0, h), with h fixed by the pre-fit measurement of the design section), so the
  verdict is `partly supported` if criterion (a) holds, `small gain` otherwise if C1's interval
  excludes zero, and `not supported` if it does not, and the cap by E0B applies if E0B minus F
  falls below zero with its interval.
decision_rule: >-
  Written before any fit. The rows, blocks, bootstrap, inflation, 28-day correction, and harm
  guards are experiment 795's: daylight half-hours (sun at least 5 degrees up) of the six metered
  solar farms on 00 UTC runs, leads 12 to 347.5 hours, refit age 0, origin months 2025-09 to
  2026-11. D holds 2025-09, 2025-10, 2026-09, and 2026-10; K is 2026-11, and each arm's K is
  scored once, after that arm's D facts are committed; Y is the 14 origin months 2025-09 to
  2026-10 without the 2026-06-17 to 2026-06-30 origins. Intervals resample four origin blocks per
  month, 20,000 resamples, seed 800, one set of draws for every arm, with deviations inflated by
  the square root of 4/3 (the uninflated interval is printed beside). Every contrast is written
  comparator minus subject (F, FB, M, or MF), so a positive value favours the subject on all three
  metrics: bias B, MAE of the median, and CRPS. S_y and the signed differences are diagnostics of
  direction, written subject minus comparator, and decide nothing. Deciding contrasts, at 97.5%
  (the inflated interval): C1 bias E0 minus F on D; C2 CRPS A2 minus F on Y; C8 bias E0B minus F
  on D. No-harm limits, on point estimates (at least -0.20 points unless stated): MAE E0 minus F
  on D and on Y; CRPS E0 minus F on Y and on the 10 months of Y outside D; bias A2 minus F on D at
  least -1.0 point. Reference contrasts, at 95%: A2B minus FB, E0B minus FB, F minus FB (what the
  correction adds), F minus MF, E0 minus M, E0F minus F, E0FB minus FB, and the per-autumn bias
  contrasts. Criterion (a): C1 is above max(1.0, h), where h is the registered detectable bar of
  the design section, with its interval excluding zero, and the no-harm limits against E0 hold.
  Criterion (b): C2 is at least +0.20 with its interval excluding zero, and the bias limit against
  A2 holds. Confirmatory condition: C1 on K is at least zero in point estimate. A K loss is C1 on
  K with its 97.5% interval wholly below zero. Further conditions of `supported`: E0 minus F on
  bias is positive in both autumns (point estimates) and in at least 80% of the seeds finished for
  both F and E0 at every refit (8 of 10 when all finish); E0F minus F on bias in D is at least
  +0.5. C8 is a non-inferiority cap, not a gain condition. Its 97.5% level matches C1 and C2,
  because `partly supported` needs either of two contrasts (two at 97.5% hold the family at 95%),
  and `supported` needs all three (an intersection, which needs no correction). Smallest gain
  worth porting is 1.0 point of capacity on bias, because the fine-tuned network adds a second
  training stage and two data sources to the production retrain. The MAE has one role, the no-harm
  limit above, and the CRPS two, the limit against E0 and the gain of criterion (b). Post hoc
  readings are labelled and reported after the registered ones, and no arm, threshold, month, or
  row filter changes after a block's first score.
benchmark: >-
  Arm E0 (11-input network trained and fed on ENS), E0B, A2, and A2B, all read from experiment
  795's stored forecasts (seeds 310 to 319, refits 2025-08-01 to 2026-11-01), and a
  month-by-half-hour climatology on the same rows.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  The mean error of the median by origin month and the block statistic B, the MAE of the median
  (also normalised as the family's evaluation protocol defines), and the daylight CRPS, each in
  points of stored effective capacity, with the q01, q05, q95, and q99 pinball losses and the share
  of observations above q99.
production_status: not-for-production
adopted_in: none
---

**Experiment 800 asks whether training a solar forecast network in two stages keeps the small
autumn bias of a network trained on estimates of past weather and the well-calibrated ranges of a
network trained on ensemble forecasts.** The six metered solar farms are the test. The two stages
are a pre-training on 15-minute CAMS irradiance and ERA5 weather and a short fine-tune on ENS
forecasts. The reference networks are arms E0 and A2 of
[experiment 795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md). A
trailing 28-day correction of experiment 795 is applied on top to see whether it still adds
anything, and a copy of E0 given the same fine-tune checks that the extra training stage alone is
not the cause of any gain. This page is the plan, registered before any fit, and is revised after
a review (see "Review history").

## Prior work

- **Pre-train then fine-tune on ENS for metered solar farms was screened twice in October 2026 and
  gained nothing.** Experiment 275 (the long-history neural head, arm L3) was 0.55% better than
  ENS-only in point estimate, with an interval of -1.20% to 0.00% in the sign convention of that
  experiment's table, and experiment 430 (the unified solar forecaster, arm A6) was 0.30% worse
  than ENS-only. Both used a screening schedule without monthly refits, no bias correction, and the
  older backtest, and 430's pre-training rows were single-member.
- **No experiment combined a fine-tune with the trailing 28-day correction or used 15-minute CAMS
  for pre-training.** Experiments 791, 795, 796, and 797 trained on CAMS and ERA5 and fed ENS
  with no fine-tune. A mix of both kinds of rows with an input flag was tested in experiments 275
  (arm L2) and 284 (arm T3) only, and it beat ENS-only training by 0.47% (interval -1.11 to +0.07).
- **The gain from pre-training shrinks as the ENS history grows.** Experiment 707 (demand at six
  signed-MW Primaries) found that, and experiment 710's ENS-only recipe beat its three-stage
  recipe. Those experiments forecast demand, so they bear on this experiment only as a warning.
- **Pre-training here adds no days of history.** A2's pre-training rows are the same farm
  half-hours as E0's, with each half-hour repeated once per run and identical analysis weather in
  each copy. Pre-training adds a different weather source and no extra days, unlike the pre-training
  of experiments 275, 430, 707, and 710, which added years of history.

## Arms

Every arm uses experiment 745's mixture-density network (two hidden layers of 64 units, three
Gaussian components around the physics-lite power, 11 quantiles), AdamW with weight decay 1e-4,
batch size 2048, the capacity scale of experiment 666, the 1-day refit gap, and the 61-day
stopping window of experiment 795. The 16 monthly refits (2025-08-01 to 2026-11-01) and the seeds
310 to 319 are experiment 795's. At a refit, the **cut** is the refit minus 1 day, the **stopping
window** is the 61 days before the cut, and the **fit rows** are the rows whose valid time is before
the stopping window and whose run is before the refit. No fit row of any fitted arm has a valid time
inside the stopping window, because an analysis row and an ENS row of the same half-hour share one
target.

- **F: pre-train, then fine-tune on ENS.** The start is the stored best-epoch state of A2 for the
  same refit and seed (`models/solar_PLP_A2_<refit>_seed<seed>.pt` of experiment 795, trained on
  15-minute CAMS irradiance and ERA5 weather). The fine-tune uses A2's stored analysis-row
  standardisation unchanged (ENS inputs standardised by analysis statistics, as A2 is at forecast
  time) and a fresh AdamW whose moments start at zero. All weights are fine-tuned on E0's fit rows
  (ENS rows with ensemble-mean inputs). The learning rate is 2e-4 (a tenth of the pre-training rate
  of 2e-3), the epoch cap 8, and the patience 2 epochs without a fall in the ENS-fed loss on the
  stopping window, keeping the best epoch. At least one epoch is always taken, so F cannot equal A2.
  The history records the A2 state's ENS-fed stopping loss before any step (epoch 0), so the loss
  plot shows whether the forced first epoch helped, and each fine-tune's epoch count.
- **E0F: the E0 network given the same fine-tune (extra-training-stage control, mandatory).** The
  start is experiment 795's stored best-epoch state of E0 for the same refit and seed
  (`models/solar_PLP_E0_<refit>_seed<seed>.pt`, with its stored standardisation). The fine-tune is
  F's exactly: the same ENS fit rows, the same batch-order seed, a fresh AdamW at 2e-4, at most 8
  epochs, patience 2 on the ENS-fed loss of the stopping window, at least one epoch. E0F minus F
  isolates what the pre-training information adds once both networks have had the same second
  stage.
- **FB and E0FB: the networks with the trailing 28-day correction.** The multiplicative correction
  is experiment 795's, defined exactly as for E0B and A2B: the ratio r of observed power to the
  seed-averaged median of the same arm over the farm's daylight half-hours whose valid time lies in
  the 28 days ending 1 day before the origin, clipped to 0.5 to 2.0, set to 1 under 50 daylight
  rows, applied to every quantile and the mixture mean, with the result capped at the capacity.
- **M: one network trained on both kinds of rows with a source flag.** The input is the 11
  columns plus a flag (0 on a row of analysis weather, 1 on a row of ENS weather). The fit rows are
  the analysis rows and the ENS rows whose valid time is before the stopping window (the two kinds
  share the same farm half-hours, so their counts are equal, each half-hour appearing once per run
  in both). The stopping window is the ENS rows of the following 61 days, and the analysis rows of
  those 61 days are dropped. M trains from scratch for 20 epochs and stops on the ENS-fed stopping
  window. The flag is 1 at forecast time. The 12 inputs are standardised on the fit rows.
- **MF: M fine-tuned on recent ENS only.** The same fine-tune as F (2e-4, at most 8 epochs,
  patience 2, flag fixed at 1), on the ENS rows whose valid time lies in the 365 days before the
  start of the stopping window.
- **MFB and MB: MF and M with the trailing 28-day correction.** MB needs no extra fits.
- **Placebo, optional and run last (only if the stop line allows after every other arm):** the
  pre-training repeated on analysis rows with the power targets shuffled across days within the
  pre-training window, then fine-tuned as F. It cannot replace E0F, because a network pre-trained
  on shuffled targets is close to a climatology and would lose for a reason unrelated to the
  hypothesis. It costs about 1.5 GPU-process-hours.
- **References from stored forecasts of experiment 795:** E0, E0B, A2, A2B, and the
  month-by-half-hour climatology.

## Design

- **Rows and scoring are experiment 795's.** The scorer, the bootstrap, the blocks, the known-answer
  controls of the two reference families, and the verdict machinery are imported from the
  experiment 795 folder, and the new code adds the fits, the arms' names, and the contrasts.
- **Expected interval widths.** Before any fit, the registered bootstrap (seed 800, inflated,
  97.5%) on experiment 795's stored tables gives, for E0 minus E0B and for E0 minus E0S on the D
  bias contrast (stand-ins for E0 minus F), the distance from the point estimate to the lower
  bound of the inflated 97.5% interval, written to `scores/facts_power_check.json`. The larger of
  the two distances, h, is the registered detectable bar: criterion (a) needs C1 above max(1.0,
  h). The value of h and the predicted verdict that follows are committed to this page before
  phase 3 starts, and the phases script checks for that commit.
- **Registered h.** The pre-fit measurement on experiment 795's stored tables (written to
  `scores/facts_power_check.json` on 2026-12-13) gives distances from the point estimate to the
  lower bound of 0.91 for E0 minus E0B and 0.96 for E0 minus E0S, so h is 0.96 and criterion (a)
  needs C1 above 1.0. The point predictions give `partly supported`. The registration line follows.

Registered before phase 3: h = 0.96 points; predicted verdict: `partly supported`.

- **Look-ahead.** Every fit row has a valid time before the stopping window and a run before the
  refit. Every scored row's ENS inputs come from its own 00 UTC run at or before the origin and
  equal the 11 ENS columns of experiment 792's table byte for byte. The 28-day window of the
  corrected arms uses valid times at least 1 day before the origin and runs before the origin. The
  check script asserts each row by row, asserts that no fit row of any fitted arm has a valid time
  inside its refit's stopping window and that every analysis row of M has a valid time before the
  stopping window, and a unit test places an origin mid-window.
- **Known-answer controls.** The stored A2 state of refit 2025-09-01, seed 310, reloaded through
  the new loader and given one fine-tune epoch at learning rate 0 and weight decay 0, must equal
  experiment 795's stored forecast table to within 1e-5 points (this exercises the optimiser, the
  batch loop, and the standardisation path). The same test runs on one stored E0 state for E0F.
- **Fine-tune settings are fixed here and not tuned on D.** The learning rate, the epoch cap, and
  the patience are set to common values (a tenth of the base rate, 8, 2), and no run varies them.
- **Per-autumn, per-seed, and per-farm readings.** The per-autumn bias contrasts (E0 minus F and
  A2 minus F, the mean over each autumn's two origin months of the absolute monthly mean error, so
  that D is their mean) are printed with 95% intervals, with S_y beside them, and experiment 795's
  case table for opposite signs is reproduced with A2 replaced by F, S_y defined as M(F, y) minus
  M(E0, y), and its verdict column rewritten in this page's letters: F closer to zero than E0 in
  both autumns allows (c); F closer in one autumn only blocks (c) and gives at most (d), with the
  sentence 'gain in one autumn only'; S_y of opposite signs is reported and changes nothing; F
  further from zero in both autumns gives (b) if the refuted condition holds and otherwise follows
  the list. Where the table and the verdict mapping disagree, the verdict mapping governs. The D
  bias contrast E0 minus F is printed for each of the 10 seeds. The leave-one-farm-out range of C1
  and C2 is printed (counts and ranges only), as is a seed-split null of F (seeds 310 to 314
  against 315 to 319). B is a mean of absolute values and biases its intervals when an arm's
  monthly error is near zero, so the signed error difference is printed beside every B contrast.
- **Latency caveats.** The 1-day refit gap suits CAMS but not final ERA5, which arrives about 5
  days late, so a production version would use a 5-day gap or ERA5T. The 28-day window assumes the
  farms' metered power is available 1 day after each half-hour, as in experiment 795, and the
  write-up states the source of that latency.
- **K shares weather with D.** K is fresh only for the arms of this experiment, because the D months
  repeat experiments 791 and 795 and the reference arms' K scores are published. K is also printed
  restricted to valid times from 2026-11-15 00:00 as a descriptive row.
- **Not done by design.** No new data are downloaded, so no licence is accepted. The sources are
  those of experiments 791, 792, and 795 (CAMS from the Copernicus Atmosphere Monitoring Service,
  ERA5 from the Copernicus Climate Change Service, ENS from ECMWF open data), and the write-up lists
  their links and licences.

## Phases, stop lines, and verdict mapping

- **Phases, in order:** (1) the pre-fit interval-width measurement and the known-answer reloads of
  the A2 and E0 states, then commit h and the predicted verdict to this page (the phases script
  refuses phase 3 unless `h_committed.json` in the review folder names a commit that git shows
  contains a non-null h in this page); (2) the smoke test (one epoch per arm on the real device,
  scratch folder); (3) F and E0F; (4) scoring D for F, FB, E0F, and E0FB, and committing the D
  facts; (5) scoring K once for F, FB, E0F, and E0FB, and committing the K facts; (6) M, then MF;
  (7) scoring D, committing the D facts, then K, for M, MB, MF, and MFB. Scoring is CPU work and
  runs even when the GPU stop line has been reached. Each phase checks its review marker. If the
  stop line is reached after phase 3 has finished, M and MF are reported as not run and the
  verdict stands on F.
- **Verdict mapping (first match):**
    - (a0) `invalid`: leakage is found in any number the verdict uses, after scoring (a fit row
      inside its stopping window, or a scored input or correction window after the origin, found by
      the checks or by review). Leakage found only in M or MF rows marks those arms invalid, and the
      verdict stands on F.
    - (a) `inconclusive`: a known-answer control fails, a look-ahead assertion stops the run before
      any block is scored, fewer than 8 of 10 seeds finish for F or E0F at any refit, or the stop
      line is reached before F and E0F finish.
    - (b) `refuted`: E0 minus F on bias in D and E0 minus F on CRPS over Y both have their 95%
      intervals wholly below zero.
    - (b2) `not supported`: a K loss (C1 on K with its 97.5% interval wholly below zero) when
      criterion (a), criterion (b), or the condition of (e) holds, as in experiment 795.
    - (c) `supported`: criteria (a) and (b), the confirmatory condition, and the further
      conditions of the decision rule all hold, and C8's interval does not lie wholly below zero.
    - (d2) `not supported`, the E0F control: first, criterion (a) holds, E0F minus F on bias in D is
      under +0.5, and criterion (b) fails; or second, E0F minus F on bias in D has its 95% interval
      wholly below zero while criterion (a), criterion (b), or the condition of (e) holds. The
      verdict sentence says the gain over E0 comes from the second training stage, not from the
      pre-training. (d2) overrides (d) and (e) and does not override (a0), (a), (b), or (b2).
    - (d) `partly supported`: criterion (a) or criterion (b) holds. If C8's interval lies wholly
      below zero, the verdict is at most `partly supported`, the sentence says a trailing bias
      correction of E0 gets as much, and `production_status` stays `not-for-production`. C8 is
      printed for K as well.
    - (e) `small gain`: E0 minus F on bias is positive with an interval that excludes zero but is
      not above max(1.0, h), with no harm. Because (d) matches first, (e) is reachable only when
      neither criterion holds.
    - (f) `not supported`: otherwise.
- **The correction and the flag are reported, not decided.** The reference contrasts answer whether
  a trailing correction adds to the fine-tuned network and compare the routes. A finding on any of
  them goes in the take-home message and in `advice`.

## Advice followed and standing practices

- **Advice followed (experiments 795, 796, 797).** Compare any new level correction with E0B on the
  same rows (C8); score the correction over the whole year and on the 99th percentile tail, not on
  the autumn alone; keep ensemble forecasts as training inputs when the bands matter; expect a large
  November under-forecast whatever the arm. This plan departs from none of them.
- **Standing practices.** Monthly refits, cleaned data (the `substation_zero` flags enter through
  experiment 792's tables), models saved in the data folder, stored forecasts reused as controls,
  q01, q05, q95, and q99 coverage and pinball loss, the normalised MAE of the median in every metric
  table, training and stopping-window loss plots, a day-ahead and a 14-day forecast example, a
  per-phase time log, a "fits starting" line to the manager, the measured peak memory, the review
  gates, and the smoke test. The farms' series appear only as aggregates and as one labelled example
  with no dates (days counted from the run), whose label is drawn privately and never from a seed in
  the public repository. Every SVG is searched for farm names, identifiers, and calendar dates
  before commit.

## GPU and CPU estimate, memory, and stop lines

- **GPU.** F needs 160 fine-tunes of at most 8 epochs on the ENS rows (about 10 seconds each, 0.45
  GPU-process-hours), E0F the same (0.45), M 160 fits on both kinds of rows (about 45 seconds each,
  2.0), and MF 160 shorter fine-tunes (about 5 seconds each, 0.2), so 3.1 hours, and 3.15 with the
  known-answer and smoke fits. The plan is 3.2, warn the manager at 4 and stop at 5. One GPU
  process on the cores the manager assigns, with one BLAS thread, under `systemd-run --user` with
  `MemoryMax=12G`, using `.venv/bin/python` and `taskset`, on torch 2.15.0.
- **CPU.** About 2 CPU-process-hours for the checks and the scoring; warn at 3 and stop at 4.
  Scoring streams one refit at a time with an expected peak under 8 GB (about 700,000 rows per
  arm, 11 quantiles, seeds read one at a time).

## Method

To be written when the experiment finishes. Architecture, training regime, and measurement are the
bullets of the "Arms" and "Design" sections above, restated for the arm that carries the headline.

## Files

- Code (to be added): `ml-experiments/00800-solar-network-pretrained-on-cams-and-era5-then-fine-
  tuned-on-ens/`, which holds the fit driver, the checks, the scorer for the new arms, the phases
  script with its review gates, and the charts, importing the folders of experiments 666, 742,
  745, 791, 792, and 795.
- Figures (to be added, beside this page): `error-by-month.svg`, `contrasts.svg`,
  `error-by-lead-day.svg`, `training-loss.svg` (A2's pre-training curve and F's fine-tune curve on
  one epoch axis with both stored epochs marked), and `example-forecast.svg`, plus `facts_dev.json`
  and `facts_confirm.json`.
- Data (never committed): `data/ml-experiments/00800-solar-network-pretrained-on-cams-and-
  era5-then-fine-tuned-on-ens/` will hold `fits/`, `models/`, `scores/`, `checks.json`,
  `time_log.csv`, and `review/`. The experiment reads the stored states and forecasts of
  experiment 795 under `data/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-
  with-ens/`.

## Review history

**2026-12-13, round 1: the Opus plan review failed the first version** with 4 blocking findings, 7
should-fix items, and 7 nits. The first version (commit `d130d45f2` on this branch) is kept in git
history, and its registered prediction and decision rule follow, verbatim.

- **Blocking findings, all applied above.** The extra-training-stage control E0F was optional and
  is now mandatory. The fit rows of F, M, and MF now end before the stopping window. The decision
  rule had sign errors, an unnamed block, and a verdict-deciding contrast at the reference level,
  and now uses one convention. F was never compared with E0B, and C8 now caps the verdict.
- **Should-fix items and nits, all applied above,** except that the placebo stays optional, as the
  manager's brief says.

First-version prediction:

> Written before any fit. B(arm, block) is the mean over the block's origin months of the absolute
> monthly mean error of the median, in points of capacity (experiment 795's statistic). From
> experiment 795, block D: E0 5.46, E0B 3.44, A2 1.69. (1) Fine-tuning pulls the network back
> toward E0: B(F, D) is 3.5 (2.0 to 5.0), so the contrast E0 minus F on D is +2.0 (0 to +3.5) and
> the contrast F minus A2 on bias is -1.8 (-3.0 to -0.5). (2) The contrast on the mean absolute
> error, E0 minus F, is +0.2 (-0.3 to +0.6), because experiments 275 and 430 found a gain of 0.55%
> and a loss of 0.30% for the same step on the older backtest. (3) CRPS of F minus CRPS of E0 over
> Y is +0.1 (-0.1 to +0.3), and A2 minus F is +0.4 (+0.2 to +0.6), because the fine-tune widens
> the bands. (4) B(FB, D) is 2.4 (1.2 to 3.6), a gain of about 1.1 over F that the correction adds
> because F still carries part of E0's level error. (5) B(M, D) is 4.5 (3.0 to 6.0) and M minus E0
> on bias is +1.0 (-0.5 to +2.5); MF is within 0.5 points of F on bias. (6) Predicted verdict:
> `partly supported`, most likely because F's bias against A2 fails the 1.0 point limit, or `not
> supported` if the fine-tune restores E0's bias entirely.

First-version decision rule:

> Written before any fit. The rows, the blocks (D, K, Y), the bootstrap, the inflation, the 28-day
> correction, and the harm guards are experiment 795's: daylight half-hours (sun at least 5
> degrees up) of the six metered solar farms on 00 UTC runs, leads 12 to 347.5 hours, refit age 0,
> origin months 2025-09 to 2026-11. D holds 2025-09, 2025-10, 2026-09, and 2026-10; K is 2026-11,
> scored once after the D facts are committed; Y is the 14 origin months 2025-09 to 2026-10
> without the 2026-06-17 to 2026-06-30 origins. Intervals resample four origin blocks per month,
> 20,000 resamples, seed 800, one set of draws for every arm, with deviations inflated by the
> square root of 4/3 (the uninflated interval is printed beside). Deciding contrasts at 97.5%:
> bias (B) and mean absolute error (MAE) of E0 minus F on D and K (C1), and CRPS of F minus E0 on
> Y (guard). Reference contrasts at 95%: A2 minus F on bias and CRPS (C2); E0B minus FB (C3); A2B
> minus FB (C4); F minus FB for what the correction adds (C5); F minus MF and E0 minus M (C6, C7).
> Smallest gain worth porting is 1.0 point of capacity on bias, because the fine-tuned network
> adds a second training stage and two data sources to the production retrain. MAE and CRPS carry
> a no-harm limit of -0.20 points on the point estimate (the arm may not be worse than the
> comparison by more than 0.20 points). Criterion (a): E0 minus F on bias is at least +1.0 on D
> with an interval that excludes zero, and E0 minus F on MAE and F minus E0 on CRPS (both signed
> so that positive is a gain) are at least -0.20. Criterion (b): A2 minus F on CRPS is at least
> +0.20 with an interval that excludes zero, and A2's B minus F's B on D is at least -1.0.

**2026-12-13, round 2: the Opus re-review found the round-1 blockers resolved and 1 new blocker**
(the copied case table of experiment 795 used that experiment's verdict letters, and the plan had no
K-loss rule), plus 5 should-fix items and 5 nits, all applied above: the verdict mapping governs
over the case table; a K loss after a gain on D gives `not supported`; the E0F cap gives `not
supported` unless criterion (b) holds; `refuted` names its blocks; the hypothesis claims a bias no
larger than E0B's; the detectable bar h is registered before phase 3; K is scored for F, FB, E0F,
and E0FB straight after the D facts; and the per-seed, sign, and K-prediction nits.

**2026-12-13, round 3: the Opus diff-only re-check found all 11 round-2 items resolved and 1 new
blocker, now applied.** Verdict (e) `small gain` reads "not above max(1.0, h)", so a larger
significant gain cannot get a worse verdict than a smaller one. The same round names the two E0F
outcomes as (d2), defines the K-loss condition of (b2) by criterion (a), criterion (b), or the
condition of (e), adds the verdict for leakage found only in M or MF rows, names the commit gate
for h in the phase list, and fixes the sign wording, the K scoring wording, and the front matter.
