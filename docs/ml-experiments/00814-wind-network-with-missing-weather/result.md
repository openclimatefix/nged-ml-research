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
  Anything else, full tier. (1) Stores about 100 held-out fits and 20 release fits, their scored
  quantile tables, and the climatology of the weather summaries, all private under the data
  folder. (2) Two designs are defensible (arm A, input masking with a fill value; arm B, weather
  climatology as the stand-in), and the experiment compares them. (3) Callers: this folder's
  scripts, which import experiments 666, 742, 745, 784, and 811. (4) Touches no serving path and no
  degradation rule. (5) Changes no contract. Reviews: an Opus plan review, an Opus code review, a
  write-up review, and a prose review; the manager records the markers.
hypothesis: >-
  H1: a wind network trained with some runs masked (arm A, a fill value and an indicator column)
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
  lose at most 0.03 points on full-weather rows. The band on whole-run masked rows is 1.3 to 2.0
  times as wide as on full-weather rows at the same leads. Arm B's coverage on masked rows is
  within 85% to 95%; arm A's is at the top of that range or above, because arm A cannot tell a
  masked row from a calm one except through the indicator.
decision_rule: >-
  Fixed before any fit. See the Design section: the scenarios, the pass lines P1 to P4, the winner
  rule, and the verdict map are the decision rule.
benchmark: >-
  Today's fallback: the per-farm month-by-half-hour climatology of cleaned power (experiment 785's
  `climatology()`, wrapped by experiment 811's `e00811_climatology.py`), scored on the masked rows.
  Experiment 811's stored arm WS networks (seeds 100 to 109, held-out refits 2026-07-01 to
  2026-11-01) at k = 1.20, scored on full-weather rows.
row_set_id: >-
  The half-hours of the 3 metered wind farms with valid times from 2026-07-01 to 2026-12-14 08:00
  UTC at the 5 held-out refits of experiment 811, leads 12 to 347.5 h. Not comparable with the
  leaderboard.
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
- **Control 811.** Experiment 811's stored arm WS networks, seeds 100 to 109, scored on full-weather
  rows at k = 1.20 (experiment 811's release constant).
- **Arm A (input masking).** Masked rows carry the training mean of each summary (which is 0 after
  standardising) and a masked-row indicator column set to 1.
- **Arm B (weather climatology as the stand-in).** Masked rows carry the climatological mean of
  each summary for the farm, the day of year (a window of plus or minus 7 days), and the half-hour;
  a second block of ten columns carries the climatology's standard deviation (0 on unmasked rows);
  and the same indicator column is set to 1. The climatology is built from the training cases only
  (run stamp and valid time before the refit).
- **Everything else is experiment 811's recipe:** arm WS inputs (PCHIP wind), raw power over
  `new_mw`, 40 epochs, the 62-day stopping window, one pooled network per refit and seed, the
  13-level read-out, and the cap of 1.025 times `new_mw`. k is fixed at 1.20 on every row.

### Training masks

- **Each training case-day is copied twice, and each copy gets one random pattern.** The original
  stays unmasked, so every case is seen unmasked once and masked twice. A pattern applies to every
  farm's rows of one run.
- **The pattern mix is 25% whole run and 75% cut-off,** with the cut-off lead drawn uniformly from
  12 h to 336 h in half-hour steps. The masks are drawn from the fit's seed.
- **A copy belongs to the split (fit or stopping) of the case it copies.**
- **The fit time is about three times experiment 811's** (about 2 minutes a fit instead of 42 s).

### Scoring scenarios (held-out refits, applied at scoring time only)

- **S0, full weather.** Nothing masked.
- **S1, whole run missing.** Every row masked.
- **S2, cut-off at 24 h, 72 h, and 144 h.** Rows past the cut-off are masked. This is also the
  short-run pattern.
- **S3, a share of runs missing: 25%, 50%, 75%.** Whole runs masked at random by valid day, one
  draw per refit (fixed seed 8140). Together with S0 and S1 this gives the x axis for
  band-width and coverage against missing share (0%, 25%, 50%, 75%, 100% of runs).
- **Masked rows are the rows where the scenario masks weather.** Full-weather rows are S0's rows.
  Rows of the same lead are compared across scenarios.

### Pass lines (P1 to P4), pre-registered

- **P1, masked rows score at least as well as the fallback.** For each arm and each of S1, S2, and
  S3, the quantile score of the arm minus the quantile score of Control F is at most 0 in each of
  the four lead bands ([12, 36), [36, 84), [84, 168), [168, 348) h) and on at least 12 of the 14
  lead days. All 14 days are printed.
- **P2, masked rows are calibrated.** For each arm and scenario, in each lead band, the share
  inside the 5-95% band is from 85% to 95%, and the shares below q01 and above q99 are each at most
  1.5%.
- **P3, the band widens.** For each arm, in S1, S2, and S3, the mean q95 - q05 on masked rows
  exceeds its mean on S0 rows at the same leads in every lead band, and along the missing-share
  axis (0%, 25%, 50%, 75%, 100% of runs) the mean width never falls and rises by at least 10%
  from 0% to 100%.
- **P4, full-weather rows lose no skill.** For each arm, the pooled S0 quantile score minus Control
  811's (seeds 100 to 109) is at most +0.05 points of capacity, and the shares inside the band and
  above q99 differ by at most 2 points and 0.5 points.
- **Intervals.** Every pooled difference prints a 95% block-bootstrap interval with weeks of valid
  time as blocks. The pass lines read point estimates.

### Winner rule and verdict map

- **Arm A wins if it passes P1 to P4 and its masked-row quantile score, pooled over S1 to S3, is
  within 0.05 points of arm B's.** Otherwise arm B wins if it passes P1 to P4.
- **`supported`:** a winner exists. **`partly supported`:** an arm passes P4 and P2 but fails P1 at
  some leads, or fails only P3. **`not supported`:** both arms fail P2 or P4. **`invalid`:** a gate
  fails. **`inconclusive`:** every other outcome.
- **The release.** If a winner exists, the winner is refitted at 2026-12-01 (20 seeds, 100 to 119)
  and the page states what the bundle must hold: for arm A, the fill values, the standardisation
  statistics, and the indicator rule; for arm B, the climatology table of the ten means and ten
  spreads per farm, day of year, and half-hour, with the same indicator rule.
- **Whether masked rows need their own k** is a diagnostic. The page reports, for each arm, the
  smallest k on the experiment 811 grid (1.00 to 1.50) that gives masked rows at least 91.5% inside
  the band and at most 0.8% above q99. It is computed on the held-out block, so it is labelled post
  hoc and ships nothing.

### Gates, checks, and budget

- **No-mask gate.** The new driver with masking and extra columns switched off reproduces
  experiment 811's stored table of one refit and seed to 1e-4 MW.
- **Leakage checks.** The climatology of arm B is built from cases with a run stamp and valid time
  before the refit; a script asserts this. Masks use only the run and the lead, never the target.
- **Smoke check.** Two epochs, one farm, one refit, both arms, on the real tables in a scratch
  folder, then the scenario scoring path on that fit.
- **Compute.** Arms A and B, 5 held-out refits, seeds 100 to 109: 100 fits at about 2 minutes, which
  is about 3.5 GPU-process-hours. The winner's release fits (20) add about 0.7. The plan projects
  4.2 and the stop line is 10 GPU-process-hours (warn at 8). Cores 14 to 19, one thread per BLAS,
  the GPU guard at 3 compute processes.
- **Anonymisation.** Farms carry the anonymous labels of experiment 784's private order; no name,
  identifier, size, or dated series of a farm's output reaches a page.

## Questions for the manager

- **Member masking.** Rebuilding member summaries on a random subset of members needs the raw
  member files and a rerun of experiment 745's build on a subset. Should it be built (about
  an extra 1 to 2 CPU-hours), or reported as not tested?
