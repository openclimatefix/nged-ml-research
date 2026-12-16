---
id: "00814"
slug: wind-network-with-missing-weather
title: >-
  Can the wind network of experiment 811 be trained to forecast with some or all of its ECMWF
  ensemble weather input missing, and beat the per-farm power climatology on the masked rows?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
status: planned
kind: other
date: 2026-12-16
size: >-
  Anything else, full tier. (1) Stores about 200 held-out fits and 20 release fits, their scored
  quantile tables, and the climatology of the weather summaries, all private under the data
  folder. (2) Two designs are defensible (arm A, input masking with a fill value; arm B, weather
  climatology as the stand-in), and the experiment compares them. (3) Callers: this folder's
  scripts, which import experiments 666, 742, 745, 784, and 811. (4) Touches no serving path and no
  degradation rule. (5) Changes no contract. Reviews: an Opus plan review, an Opus code review, a
  write-up review, and a prose review; the manager records the markers.
hypothesis: >-
  H1 (at every lead day from day 1 to day 14): a wind network trained
  with some runs masked (arm A, a fill value and an indicator column)
  or replaced by the weather climatology (arm B, the climatology's mean and spread and an
  indicator column) forecasts masked rows at least as well as today's fallback, the per-farm power
  climatology by month and half-hour, at every lead day. H2: on full-weather rows the same
  network loses no skill against experiment 811's network. H3: the quantile band widens with the
  share of weather that is missing. The maintainer's hunch favours arm B; arm A is preferred if it
  matches arm B, because serving then needs no climatology table in the bundle.
prediction: >-
  Written before any fit. Arm B beats the power climatology on masked rows at leads of 12 to 84 h
  by 0.3 to 1.0 points of capacity and ties it past day 7, because the weather climatology holds
  no information the power climatology lacks and the network can only re-learn the power
  climatology from it. Arm A is within 0.05 points of arm B pooled over masked rows. Both arms
  lose at most 0.01 points on full-weather rows. The band on whole-run masked rows is 1.3 to 2.0
  times as wide as on full-weather rows at the same leads. Both arms' coverage on masked rows sits
  at or
  above 90% because k = 1.20 already gives 95.1% on full-weather rows and masked rows get a wider
  band, so P2 compares each arm's distance from 90% with the fallback's rather than testing a
  window.
decision_rule: >-
  Fixed before any fit. See the Design section: the scenarios, the pass lines P1 to P4, the winner
  rule, and the verdict map are the decision rule.
benchmark: >-
  Today's fallback: the per-farm month-by-half-hour climatology of cleaned power (experiment 785's
  `climatology()`, wrapped by experiment 811's `e00811_climatology.py`), scored on the masked rows.
  Experiment 811's stored "widened" forecast (the quantile mean of arm WS seeds 100 to 119 at
  k = 1.20, `scored/widened.npy`), scored on full-weather rows.
row_set_id: >-
  Exactly the 289,569 rows of experiment 811's `scored/rows.parquet` (the 3 metered wind farms, the
  5 held-out refits of 2026-07-01 to 2026-11-01, valid times to 2026-12-14 08:00 UTC, leads 12 to
  347.5 h). Not comparable with the leaderboard.
metric: >-
  Quantile score at the 13 delivery levels (points of capacity, as experiment 811 defines it),
  share inside the 5-95% band, share below q01 and above q99, and the mean width q95 - q05, each
  by lead day, lead band, scenario, and arm, pooled over farms.
production_status: candidate
adopted_in: none
---

**This page fixes the design of experiment 814 before any fit. Nothing has run.** The question is
whether the wind network that experiment 811 refitted at 2026-12-01 can be trained so that
production needs no separate fallback when some or all of its ECMWF ensemble (ENS) weather is
missing. The source is production's issue 1776. Experiment 813 asks the same of the solar network,
and experiment 816 changes the wind targets, so this experiment shares neither folder.

## Design

### What a masked input is

- **The network's weather inputs are ten per-case summaries.** Each is the mean or the standard
  deviation, across the 51 ensemble members, of the 10 m wind speed, the 100 m wind speed, the
  sine and cosine of the 100 m direction, and the air temperature, at the farm's one H3 cell. The
  other inputs are the lead terms and a one-hot farm. The tables are experiment 811's `WS` tables.
- **A masked row has all ten summaries replaced.** The lead terms and the farm stay.
- **The H3-cell pattern does not apply to wind.** Each farm reads one cell, so a share of missing
  cells is either all of a farm's weather or none, which is the whole-run pattern.
- **The member pattern needs member rows, which the stored summaries lack.** It would need
  experiment 745's member-row build, rerun on a subset of members. The plan asks the manager
  whether to pay for that. Until the manager answers, the member pattern is reported as not tested.
- **The short-run pattern is the cut-off pattern.** A run that ends early is a run whose leads past
  one lead are missing, so one mechanism covers both.

### Arms

- **Control F (today's fallback).** The per-farm power climatology by month and half-hour, built
  before each refit, scored on the masked rows. No fit.
- **Control 811.** Experiment 811's stored "widened" forecast (`scored/widened.npy`: the quantile
  mean of arm WS seeds 100 to 119, widened by k = 1.20, clamped, sorted, and clamped as in
  experiment 811's decision rule), scored on full-weather rows. Its pooled quantile score is 2.8111
  points of capacity and 95.1% of readings fall inside the band.
- **Arm A (input masking).** Masked rows carry the training mean of each summary (which is
  approximately 0 after standardising) and a masked-row indicator column set to 1.
- **Arm B (weather climatology as the stand-in).** Masked rows carry the climatological mean of
  each summary for the farm, the day of year (a window of plus or minus 7 days), the half-hour,
  and the lead band (the four bands below, because the spread summaries grow with lead); a second
  block of ten columns carries the climatology's standard deviation, which is the standard
  deviation of that summary across the training cases in the same farm, day-of-year window,
  half-hour, and lead band (0 on unmasked rows; a cell with fewer than 30 training cases after
  leaving out the copy's year takes a window of plus or minus 21 days, and a cell still short pools
  the half-hours of the same farm and lead band over that window; a cell still empty stops the fit,
  because the only remaining source would include the copy's own year); and the same indicator
  column is set to 1. The climatology is built from the training cases only (run stamp and valid
  time before the refit).
  For a training copy, the climatology is leave-one-year-out: it excludes the copy's own
  calendar year, so the filled-in values are not the case's own weather averaged back in. At
  scoring time the climatology uses all training cases of the refit.
- **Every arm is fitted on 20 seeds, 100 to 119, as experiment 811 did,** so the ensemble mean of
  a masked arm is comparable with Control 811's.
- **Everything else is experiment 811's recipe:** arm WS inputs (PCHIP wind), raw power over
  `new_mw`, 40 epochs, the 62-day stopping window, one pooled network per refit and seed, the
  13-level read-out, and the cap of 1.025 times `new_mw`. k is fixed at 1.20 on every row.

### Training masks

- **Each training case is copied once, and the copy gets one random pattern.** The original stays
  unmasked, so every case is seen once unmasked and once masked. A pattern applies to every farm's
  rows of one run. The plan first fixed two copies; a measured fit time of 146 s with two copies
  (against 54 s for experiment 811's plain fit) put 200 fits over the stop line, so the plan uses one
  copy, which halves the mask diversity each seed sees. The write-up says so.
- **The pattern mix is 25% whole run and 75% cut-off,** with the cut-off lead drawn uniformly from
  12 h to 336 h in half-hour steps. The masks are drawn from the fit's seed.
- **A copy belongs to the split (fit or stopping) of the case it copies.**
- **The fit time is about twice experiment 811's plain fit** (about 110 s a fit against 54 s).

### Scoring scenarios (held-out refits, applied at scoring time only)

- **S0, full weather.** Nothing masked.
- **S1, whole run missing.** Every row masked.
- **S2, cut-off at 24 h, 72 h, and 144 h.** Rows past the cut-off are masked. This is also the
  short-run pattern.
- **S3, a share of runs missing: 25%, 50%, 75%.** The draws are by whole run (the 00 UTC
  run's day, all farms), one draw per refit and nested: one fixed uniform number per run (seed
  8140) is masked when it is below the share, so the 50% draw contains the 25% draw. Together
  with S0 and S1 this gives the x axis for
  band-width and coverage against missing share (0%, 25%, 50%, 75%, 100% of runs).
- **S0 is a near-no-change check against Control 811.** Arms A and B on full-weather rows differ
  from Control 811 only through the extra input columns and the masked training copies.
- **Every arm and both controls score exactly the 289,569 rows of experiment 811's `rows.parquet`,**
  asserted before any score is printed.
- **Masked rows are the rows where the scenario masks weather.** Full-weather rows are S0's rows.
  Rows of the same lead are compared across scenarios.

### Pass lines (P1 to P4), pre-registered

- **Lead days.** A lead is the valid time minus the run's 00 UTC start. Day 1 is leads from 12 h
  (the first scored lead) up to 24 h, so it holds 12 hours; day *d* from 2 to 14 is leads from
  24(*d* - 1) h up to 24*d* h; day 14 also holds leads to 347.5 h.
- **Which days and bands count.** P1 to P3 read only the lead days and lead bands that have masked
  rows in the scenario. For example, S2's cut-off at 144 h leaves days 1 to 6 unmasked, so those
  days are not read for that cut-off.
- **P1, masked rows score at least as well as the fallback at every lead day (non-inferiority).**
  For each arm and each of S1, S2, and S3, on each lead day with masked rows, the 95% upper bound
  of the paired week-block bootstrap interval of (arm minus Control F) quantile score is at most
  +0.50 points of capacity. The margin is a non-inferiority margin that a tie meets. Its size
  comes from measurement: experiment 811's stored "widened" minus "climatology" paired
  differences have per-day interval half-widths of 0.2 to 0.5 points of capacity (computed for
  this plan, 2000 week-block resamples of the 289,569 rows). A point estimate above 0 on any day is
  printed.
- **P2, masked rows are calibrated at least as well as the fallback at every lead day.** For each
  arm and scenario, on each lead day with masked rows, |share inside the 5-95% band minus 90| of
  the arm is at most the same quantity for Control F plus 2.5 points. The 2.5 points is the noise
  margin: the per-day 95% interval half-width of the fallback's share inside the band is 1.8 to
  2.1 points on experiment 811's rows. The shares below q01 and above q99 are each at most 1.5%.
  The lead bands are reported beside the days.
- **P3, the band widens (the maintainer's widening requirement).** For each arm, in S1, S2, and
  S3, the mean q95 - q05 on masked rows exceeds its mean on S0 rows at the same leads in every lead
  band, and along the missing-share
  axis (0%, 25%, 50%, 75%, 100% of runs) the mean width never falls and rises by at least 10%
  from 0% to 100%.
- **P4, full-weather rows lose no skill.** For each arm, the 95% upper bound of the paired
  week-block bootstrap interval of (S0 quantile score minus Control 811's) is at most +0.01
  points of capacity (experiment 745's paired 20-seed difference had a 95% interval from -0.0059
  to +0.0047, so +0.01 is about twice its half-width), and the shares inside the band and above
  q99 differ from Control 811's by at most 2 points and 0.5 points.
- **Intervals.** Every pooled difference prints a 95% block-bootstrap interval with weeks of valid
  time as blocks.

### Winner rule and verdict map

An arm "passes" if it passes P1 to P4. D is the masked-row quantile score of arm A minus that of
arm B, pooled over S1 to S3; D at most +0.05 points of capacity means arm A matches arm B.

1. `invalid` if a gate fails.
2. Both arms pass: arm A wins if D is at most +0.05, otherwise arm B wins. `supported`.
3. Only arm A passes: arm A wins. `supported`.
4. Only arm B passes: arm B wins. `supported`.
5. Neither arm passes, and at least one arm passes both P4 and P2: `partly supported`. The page
   names the arm with the better pooled masked-row score and lists the failed lines.
6. Neither arm passes, and no arm passes both P4 and P2: `not supported`.

Every outcome matches exactly one line, so `inconclusive` is not reachable by omission.

**An untested member pattern limits `supported`.** The member-subset pattern is not built,
so the verdict reads S1 to S3 only. The page says "supported for whole-run, cut-off, and
share-of-runs missing; the member-subset pattern is not tested", and never claims a bundle
that is safe for missing members.

- **The release.** If a winner exists, the winner is refitted at 2026-12-01 (20 seeds, 100 to 119)
  and the page states what the bundle must hold: for arm A, the fill values, the standardisation
  statistics, and the indicator rule; for arm B, the climatology table of the ten means and ten
  spreads per farm, day of year, half-hour, and lead band, with the same indicator rule.
- **Dropped: the masked-row k diagnostic.** The plan first listed a masked-row k fitted on a
  development block. It would need fits of both arms at the development refits, which the budget
  does not hold, so it is dropped. The judge lines stay at k = 1.20 and cap 1.025, and the
  write-up reports the observed coverage of masked rows at k = 1.20 without a refit of k.

### Gates, checks, and budget

- **Reproduction gate against experiment 811.** Before any new fit is scored, the scoring code
  reproduces experiment 811's stored pooled and per-band figures for "widened" (2.8111 points of
  capacity, 95.1% inside the 5-95% band, 0.61% above q99) and for "climatology" over all 289,569
  rows. The fallback on masked rows is also checked against 811's stored climatology arm
  (`scored/climatology.npy`) to 1e-6.
- **No-mask gate.** The new driver with masking and extra columns switched off reproduces
  experiment 811's stored table of one refit and seed to 1e-4 MW.
- **Leakage checks.** The climatology of arm B is built from cases with a run stamp and valid time
  before the refit; a script asserts this. Masks use only the run and the lead, never the target.
- **Smoke check.** `e00814_smoke.sh`: the self-check, then two epochs, every farm, one development
  refit (2026-03-01), both arms, in a scratch folder, then the forecast and report stages on those
  fits, which score the development refit's rows and read no held-out month.
- **Ledger and guards.** `e00814_phases.sh` sums the seconds of every fit in `fits/A` and `fits/B`
  (the no-mask gate in `fits/gate` is excluded), warns at 8 GPU-process-hours, exits with 8 at 10,
  exits with 75 at 3 or more GPU compute processes, runs at most two processes of this experiment,
  pins cores 14 to 19, and refuses to start without the `code_review`, `fixed_code_review`, and
  `smoke_review` markers.
- **Shared scenario draws.** Both arms and the fallback see the same masks: the S3 draws use one
  uniform number per run, shared by the arms.
- **Member-subset scoring.** No code was written for it; the write-up reports it as not tested.
- **Compute.** Arms A and B, 5 held-out refits, seeds 100 to 119: 200 fits (20 seeds per arm) at
  about 110 s, which is about 6.1 GPU-process-hours. The winner's release fits (20) add about 0.7.
  The plan projects 6.8, and the member-subset work is not built. The stop line is 10
  GPU-process-hours (warn at 8; the manager approved both lines on 2026-12-16 and neither is
  raised). Cores 14 to 19, one thread per BLAS, the GPU guard at 3 compute processes.
- **Anonymisation.** Farms carry the anonymous labels of experiment 784's private order; no name,
  identifier, size, or dated series of a farm's output reaches a page.

### Audit triggers and charts

- **Audit.** The write-up reports the `ml-experiment` skill's seven triggers and its "Checks"
  bullets: median minus mean forecast per farm, and the mean-forecast error beside each quantile
  score contrast.
- **Charts.** For every arm and Control F: band width against missing share, and coverage against
  missing share; coverage and the score difference by lead day; and forecast time series of one
  anonymised farm over a few days with no dates on the axis, full weather against whole run
  missing, for each arm.

## Member-subset scoring (approved by the manager, 2026-12-16; not built)

The manager approved a test-time-only member-subset scoring (random subsets of 5 and 25 of the 51
members, rebuilt from the raw ENS), to be dropped if it cost more than 2 CPU-hours or 1
GPU-process-hour. The plan's compute total has no room for the rebuild, and no code exists for it,
so the member pattern is reported as not tested.
