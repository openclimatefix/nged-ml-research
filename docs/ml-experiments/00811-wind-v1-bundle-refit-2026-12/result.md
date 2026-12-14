---
id: "00811"
slug: wind-v1-bundle-refit-2026-12
title: >-
  Can the wind network of experiment 784's arm R be refitted at 2026-12-01 and exported as a format 2
  bundle whose 13 delivery quantiles are not overconfident on held-out months?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
status: planned
kind: other
size: >-
  Anything else, full tier (the driver is new fit code that copies experiment 784's guards). (1)
  Stores 120 extra development fits, 100 held-out fits of arm WS, 100 of arm WL, 20 release fits, the
  scored quantile tables, and a bundle folder, all private under the data folder. (2) The brief
  fixes the recipe (arm R), so one design is defensible for the fit; the widening rule is the one
  open design, and the plan fixes it before any held-out score is read. (3) Callers: this folder's
  scripts, which import experiments 666, 742, 745, 784, and 785 and production's `contracts` and
  `ml_core`. (4) Touches no serving path and no degradation rule. (5) Changes no contract. Reviews:
  an Opus plan review, a read-only Opus reuse verdict file (`git diff` of the reused files,
  `pyproject.toml`, and `uv.lock` since the reviewed commits), an Opus code review, an Opus review
  of the fixed code, an Opus smoke review, one review of the write-up against the printed report,
  and a prose review. The manager records the three markers.
hypothesis: >-
  Arm R of experiment 784 (the wind network of experiment 745's arm WS20, trained on raw power with
  no idle mask), read out at NGED's 13 delivery levels and refitted at 2026-12-01, is a usable wind
  v1.0 release. H1: the 13 levels need no calibrator, because the network's mixture of three
  Gaussians can be read at any level. H2: the unwidened network is slightly overconfident on held-out
  months, as the development block was (88.75% inside the 5-95% band, 1.50% of readings above q99),
  and one constant k that scales the mixture's standard deviations, fixed on the development block,
  brings the held-out months to 90% to 93% inside the band and at most 1.0% above q99.
prediction: >-
  Written before any held-out score. The unwidened 20-seed network covers 87% to 90% inside the
  5-95% band and puts 1.2% to 2.0% of readings above q99 on the held-out months. The development
  rule picks k between 1.10 and 1.30. Most of the misses are in the upper tail (6.5% of dev readings
  above q95, against 4.8% below q05), so one symmetric k reaches the q99 limit while pushing the
  held-out band coverage towards the 93% ceiling, and the `partly supported` verdict is a likely
  outcome. Per farm, the unwidened q99 share on the development block was 0.96%, 1.35%, and 2.20%
  (farms in the private-label order of experiment 784); the widened share stays above 1.0% for the
  third farm, and the verdict reads the pooled share only. The widened network beats the
  climatology in every lead band, and is within 0.10 points of capacity of the unwidened network on
  the quantile score. Against the previous candidate (arm WS20) it is within 0.05 points either way.
decision_rule: >-
  Fixed before any held-out score. Definitions. A lead is the valid time minus the 00 UTC start of
  the run, not the 09:00 UTC publication stamp; the scored leads are 12 to 347.5 h, in four
  half-open bands ([12, 36), [36, 84), [84, 168), and [168, 347.5] h). Every forecast scored is the
  mean of the seeds (20 seeds, 100 to 119, for every block), clamped, sorted, and clamped again, in
  that order, with the cap at 1.025 times `new_mw`. The cap is fixed at 1.025 (the solar convention
  of issue 1733) before k is chosen. A reading counts as inside the band when it, clipped at 0, lies
  between q05 and q95 inclusive; the raw reading is reported beside it. Choice of k. The widening
  constant k multiplies every mixture component's standard deviation after its clamp. It is the
  smallest k on the grid 1.00, 1.05, ..., 1.50 for which, pooled over the eight development refits
  (2025-11-01 to 2026-06-01, valid times before 2026-07-01 only) at the same leads and the same
  20-seed mean, at least 91.5% of readings fall inside the 5-95% band and at most 0.8% fall above
  q99. If no k reaches both, the plan stops and goes back to the manager. Held-out block. The
  held-out months are the five refits 2026-07-01 to 2026-11-01, never fitted for arm R, with valid
  times to 2026-12-14 08:00 UTC (the end of the stored power). The block is scored once with k
  fixed. Pass. The release passes if, pooled over the held-out block, (a) the coverage of the 5-95%
  band is from 90.0% to 93.0%, the share above q99 is at most 1.0%, and the coverage is at least 88%
  in each lead band; (b) the quantile score (13 levels, points of capacity) is below the
  climatology's in every lead band; and (c) the widened network's quantile score is at most 0.10
  points above the unwidened network's. Verdict map, in this order. `invalid` if a gate fails (the
  refit gate, the read-out gate, or a leakage check); `supported` if (a), (b), and (c) all hold;
  `partly supported` if (b) and (c) hold, the pooled coverage is above 93.0%, the q99 share is at
  most 1.0%, and every lead band has coverage of at least 88% (the band is too wide, which the
  maintainer prefers to too narrow); `not supported` if the pooled coverage is below 90.0% or the
  q99 share is above 1.0% (overconfident); `inconclusive` for every outcome that no earlier line
  matches. The shipped k is the development k in every case. If the verdict is `not supported`, the
  page says the shipped k is not validated on held-out months, and any raise of k is labelled post
  hoc and goes to the manager. Intervals. The verdict reads point estimates. The page prints a 95%
  block-bootstrap interval (blocks of one week of valid time) beside the pooled coverage and the q99
  share, and reports coverage by refit month. The report also prints the development coverage and
  q99 share at the chosen k, and gives, without deciding the verdict, the misses below q05 and above
  q95 separately, pooled and per farm; cap 1.0 on the held-out block as a diagnostic; the unwidened
  network; per-farm numbers. Interpolation contrast (reported only). Arm WL (production's linear
  interpolation of the wind components, experiment 745's `wind_features/WC`) against arm WS (PCHIP),
  both unwidened, seeds 100 to 119 for each arm, on the five held-out refits. The report gives the paired
  difference of the quantile score, WS minus WL, with a 95% block-bootstrap interval, by lead band,
  plus both arms' coverage. The release stays on arm WS whatever the gap. "PCHIP is no worse than
  linear" means that the pooled paired difference of the quantile score, WS minus WL, has a 95%
  block-bootstrap interval whose upper end is at most +0.001 points of capacity. The margin is not
  0, because experiment 745 measured -0.0007 points with an interval from -0.0059 to +0.0047 on 20
  seeds, so a strict zero would fail on noise. Arm WL therefore also has 20 seeds, so the contrast
  does not carry extra seed noise from a smaller ensemble. The report prints that verdict as "no
  worse" or "worse", pooled and by lead band, and the
  maintainer decides whether production adopts PCHIP for wind (production's issue 1743).
benchmark: >-
  The month-by-half-hour climatology of each farm's cleaned power, trained before each refit, built
  by experiment 785's `e00785_climatology.py`. The previous candidate: experiment 745's arm WS20,
  with its stored networks (`models/WS20`) read out at the 13 levels by the same read-out at k = 1,
  on its refits 2026-07-01 to 2026-10-01 and the rows shared with the held-out block (it has no 2026-11-01
  refit, and its idle mask of experiment 210 was built on data to 2026-09-13, a small look-ahead in
  the reference's training targets only).
row_set_id: >-
  Development: the half-hours of the 3 metered wind farms with valid times from 2025-11-01 to before
  2026-07-01, at the 8 refits of experiment 784's arm R. Held-out: valid times from 2026-07-01 to
  2026-12-14 08:00 UTC (the end of the stored power), at the 5 refits 2026-07-01 to 2026-11-01. Not
  comparable with the leaderboard.
metric: >-
  Share of readings inside the 5-95% band, below q05, above q95, and above q99, the quantile score at
  13 levels (points of capacity, as experiment 33 defines it, with the 13 levels), and the mean
  absolute error of the median forecast, each by lead band and on two high-output subsets, per farm
  and pooled.
---

**This plan builds the wind v1.0 release bundle, and its main scientific question is whether the
release forecast is overconfident.** The wind production worker asked for a refit of arm R of
[experiment 784](../00784-wind-idle-mask-monthly-refit-and-masked-training/result.md) at 2026-12-01
under torch 2.15.0, exported in the format 2 layout of [experiment
785](../00785-solar-release-refit-2026-12/result.md)'s solar bundle, with a calibration report on
held-out months. Nothing has run. No fit, download, or GPU job starts before the manager records the
review markers.

## What exists and what must be built

**Experiment 784 holds raw weights and quantile tables only.** The 40 fits of arm R (5 seeds, 100 to
104, at 8 monthly refits from 2025-11-01 to 2026-06-01) store `models/R/wind_S_R_<date>_seed<N>.pt`,
each holding the network state, the standardiser mean and standard deviation, and the constant, and
a table at the 11 levels of experiment 666. There is no manifest, fixture, or quantile export.
Experiment 784 fitted no refit from 2026-07-01 on, so those months are held out for arm R.

- **Reused unedited.** The fit code of experiments 666, 742, and 745 (`fit_and_predict` of
  `e00745_wind_fit.py`) and the `climatology()` function of `e00785_climatology.py`, called from
  a wind wrapper whose cut-off is the refit time (its `main()` hard-codes `pv_sites()` and a
  one-day cut-off, so `main()` is not reused). A reuse verdict file checks that none of them
  changed since the commits that 784 and 785 recorded.
- **Built here.**
    1. `e00811_extend_inputs.py`: extends the `wind_features/WS` and `WC` tables from the run of
       2026-10-31 to the run of 2026-12-14, so the release refit has a target and the fixtures have
       December runs. Experiment 745's builder is not unedited-reusable, because it keeps only the
       case keys of experiment 666's stored tables, which stop at 2026-10-31. The script follows
       experiment 785's pattern instead: build the extension, merge into a new folder, and check the
       overlap by rebuilding the runs of 2026-10-17 to 2026-10-31 and matching the stored rows. The
       `data-validation` checklist runs on the result. Temperature stays linear, and only the wind
       components use PCHIP. No download is planned, but the plan first confirms that the local
       ECMWF ensemble table covers the three wind farms' cells to 2026-12-14, because experiment 808
       built solar sites.
    2. `e00811_fit.py`: a thin driver that calls `fit_and_predict` with no mask file, because arm R
       reads none and the masks of 2026-07-01 onward do not exist. It copies experiment 784's guards
       (below). It fits arm WS at 20 seeds for the five held-out refits, seeds 105 to 119 for the
       eight development refits (so k is chosen on the 20-seed mean that the held-out block and the
       release use), arm WL at seeds 100 to 119 for the held-out refits, and the release refit of
       arm WS (seeds 100 to 119 at 2026-12-01). Output goes to this experiment's folder only.
    3. `e00811_readout.py`: reads each stored network at the 13 levels of
       `contracts.common.DELIVERY_QUANTILES` by bisection on the mixture's cumulative distribution
       (experiment 785's `read_out`, with the standard deviation scaled by k).
    4. `e00811_calibration.py`: chooses k on the development block, then scores the held-out block
       once.
    5. `e00811_export_bundle.py`: the format 2 bundle, with four fixture origins and
       `reference_check.py`. The constant k sits in `manifest.json` and `config.json`, the fixtures
       carry k-widened outputs, and the README states that k multiplies each component's standard
       deviation after `exp(clamp(-6, 1))`.
    6. `e00811_charts.py`: the figures listed below.

**The 13 levels need no calibrator.** The network's output is the weights, means, and standard
deviations of three Gaussians, so the level is an argument of the read-out. The 11 stored levels
(0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, 0.99) hold only 7 delivery levels, so
every table is rebuilt from the stored states. The read-out order is clamp, sort, seed mean, clamp,
sort, as in experiment 785, and `reference_check.py` repeats that order.

## Design

**One wind model, one release.** Arm WS is the arm R network on PCHIP-interpolated wind inputs,
which the maintainer chose for wind v1.0 on production's issue 1743 on 2026-12-11. The bundle holds
one component, `wind_s`: the pooled network over the three metered wind farms (one-hot farm input),
20 seeds, the 10 weather summaries and lead terms of experiment 666, trained on raw power divided by
the farm's capacity scale. The capacity scale (`new_mw`) is the 99.9th percentile of the farm's
cleaned power over the 730 days before the refit. Final megawatts are the quantiles multiplied by
that scale. The release refit is 2026-12-01 00:00 UTC. The fit code trains on cases whose run stamp
and valid time are both before the refit, and the driver asserts that. **The manifest therefore
records `training_cutoff_utc` equal to `refit_time_utc`, not one day before, which departs from
experiment 785 on purpose.** Experiment 785's export sets the cut-off to the refit minus one day,
because its solar fit filters at that time. The manifest's `training_cutoff_rule` says the bound is
exclusive and names both filters (run stamp and valid time before the refit). Filtering one day
earlier would break the reproduction gate against experiment 784, and the capacity scale reads power
to the refit. The manager accepted this rule on 2026-12-14. The backtest also assumes that readings
to 23:30 are in hand by 09:00.

**The widening is inside the model and fixed on the development block.** The constant k scales each
Gaussian's standard deviation. It is chosen only on the eight development refits and is then
frozen for the held-out refits and the release. The earlier wind advice treats a spread factor as a
coverage fix, not a score gain, and the plan follows that: criterion (c) only bounds the score
loss. One symmetric k is kept because the production forecaster takes one constant, and the plan
expects it to be bound by the q99 limit and to widen the lower tail, where the clamp at 0 limits its
effect.

**Negative readings.** One farm reports negative power on 3.2% of its development half-hours. Every
quantile is clamped at 0, so those readings sit below q05 whatever k is. The
verdict reads coverage against the reading clipped at 0, and the page also gives the raw-reading
coverage.

**Gates before any quoted number.**

- **Refit gate:** seed 100 at 2026-06-01 must equal experiment 784's stored quantiles to 1e-4 MW
  under the same stack (torch 2.15.0+cu132).
- **Read-out gate:** the new read-out of the stored `.pt` files, at k = 1 and cap 1.0, must
  reproduce experiment 784's stored 11-level tables at the 7 shared levels to 1e-4 MW, the same
  limit as the refit gate, because experiment 784's tables came from a GPU and the read-out runs
  on a CPU, so the last float32 bits can differ. A difference above 1e-4 MW fails the gate and
  stops the run. The gate reads experiment 784's `.pt` files explicitly, never this experiment's
  own gate fit, and runs before k is chosen.

**The held-out report.** For the unwidened and widened networks, the climatology, and the previous
candidate, the report gives coverage of the 5-95% band, the misses below q05 and above q95, the
share above q99, the 13-level quantile score, and the mean absolute error of the median, each in the
four lead bands and for each refit month. Two high-output subsets are scored: half-hours whose
reading is at least 50% of the capacity scale (a diagnostic, because selecting on the outcome
rewards a forecast biased high, which [Lerch et al.
(2017)](https://doi.org/10.1214/16-STS588) call the forecaster's dilemma), and half-hours whose
median forecast in the widened network is at least 50% of the capacity scale (the
decision-relevant view, with the same rows for every arm). The report also gives the paired score
difference, widened network minus the previous candidate, on the four refits that they share
(2026-07-01 to 2026-10-01), with a week-block interval. Pooled and
per-farm numbers are both reported, with the farms labelled by the private labels of experiment 784,
so no wind farm name or dated series is published. Golden fixtures carry real series and stay in
the private bundle, never in git or on the page.

**Figures** (anonymised, no calendar dates): a day-ahead example forecast; a 14-day example
forecast; a training and validation loss plot of one refit and one seed (legend: solid = training,
dashed = validation, held-out weeks); and a reliability plot of the observed share below each of the
13 levels, unwidened against widened. Every mark has a legend glyph.

**Bundle conventions copied from experiment 785.** The cap is 1.025 times `new_mw`, applied per seed
and again after the seed mean. `refit_time_utc` is the training cut-off and `built_utc` is the build
time. The manifest holds a SHA-256 of every file, `model_release` 0 (no wind model is in production,
so the first wind bundle is release 0), `refit_month`, the research commit, `library_versions`, k,
and the answers to the 15 questions that `briefs/solar_cmed_bundle_answers_2026-12-14.md` lists,
each answered for the wind network. The wind network uses no holiday calendar, so
`holiday_calendar_sha256` and `holiday_calendar_years` are omitted. The bundle states the
interpolation: PCHIP through each member's native wind components at both heights over the run's
stamps (3-hourly to 144 h, 6-hourly after), with speed and direction derived afterwards. Climatology
tables run to 371.5 h, as in experiment 785, because a stale run needs them beyond its last lead of
347.5 h, and the decisions of production's issue 1733 apply to wind. `reference_check.py` runs under
`python -I`, and the export refuses to run on a dirty checkout.

## Caveats

**One data script ran before the code review.** On 2026-12-14 at 14:44 UTC, the manager ordered the
feature-extension overlap check (`e00811_extend_inputs.py --check-overlap`: local data, no
download, no fit, no GPU) to run before any review marker. It passed, with a largest difference of
0.0 on all six arm and farm pairs. Its output `overlap_check.json` is treated as unreviewed, and the
check is run again after the markers.

- **The recipe is not held out.** Experiment 745 chose PCHIP on refits that include 2026-07-01 to
  2026-10-01. The effect on calibration is probably negligible (the PCHIP and linear difference was
  -0.0007 points), but the held-out claim holds for the weights and k, not for every recipe choice.
- **The release weights are not the scored weights.** The release refit trains on the held-out
  months, so the report validates the recipe plus k, not the shipped weights.
- **Season.** The development refits forecast November to June and the held-out refits forecast July
  to November, so calibration may shift with season. The report gives coverage per refit month.

## Earlier advice followed

The advice lists of experiments 16 and 20 say to treat a wind spread factor as a coverage fix, to
refit it on earlier cases, and to avoid a fit per lead band on small samples; the plan fits one k.
Experiment 784's advice (arm R and arm Z are equal in skill, do not drop idle rows, check the q99
share) and experiment 745's (20 seeds) are followed: arm R trains on raw rows with 20 seeds, and the
q99 share is a criterion, as experiment 429's 1.5% exceedance limit also asks. The cap of 1.025
follows experiment 783 and issue 1733. No item is departed from.

## Cost, stop line, and guards

**Projected 4.0 GPU-process-hours, stop line 6.5 (warn at 5.5).** Experiment 784's fits took
about 42 seconds each (24 fits in 16.8 minutes). The plan needs 120 development fits (seeds 105 to
119), 100 held-out fits of arm WS, 100 of arm WL, 20 release fits, and 1 gate fit, which is 341 fits,
about 4.0 hours at 42 seconds each and up to 5.2 hours at 55 seconds.
The manager raised the stop line from 5.5 to 6.5 GPU-process-hours on 2026-12-14, before k was
chosen and before any held-out score was read, because the fits measured 62 seconds each against
42 to 45 seconds planned (the CPU and the GPU are shared with other jobs). The release fits are
the deliverable and must not wait for a later slot.
CPU-only work (feature extension, read-outs, scoring, export) is under 2 CPU-hours. The driver
prints seconds per fit after the first held-out refit as a stop-line check, because later fits may
take about 55 s.

- **Failure record and exit codes:** a failed fit writes a record with the message and traceback and
  exits 3; the budget stop (`--budget-seconds`) exits 8; the GPU-busy launcher refuses with a
  different code.
- **Run limits:** `systemd-run --user --scope` with `MemoryMax` and `MemorySwapMax=0`, `taskset` on
  the cores the manager assigns, and `.venv/bin/python` (`uv run` children leave the scope).
- **One GPU process at a time**, a per-phase time log, a "fits starting" line to the manager, a test
  that every attribute taken from an imported module exists, and no edit to any reused file.

## Standing practices

The plan follows the standing practices of the `ml-experiment` skill: monthly refits, cleaned data,
`ty` clean, a smoke test of every stage on the real device and files before any quoted fit, and a
private output folder.

## Experiment ids

The plan took id 811 because the manager's briefs name 809 and 810 for the GB experiments.
`reserve_experiment` returns 812 to the next caller, so the GB workers must create their markers by
hand.

## Files

- `ml-experiments/00811-wind-v1-bundle-refit-2026-12/`: the scripts above (none written yet).
- Data: `data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/` (private).
