---
id: "00782"
slug: solar-seasonal-bias-calendar-input-and-monthly-refits
title: >-
  Does the solar neural network's seasonal bias, high in spring and low in autumn, go away with
  monthly refits, with a calendar input (the sine and cosine of the day of year), or with both?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
  - calibration-and-uncertainty
status: planned
kind: other
date: 2026-12-11
size: >-
  Anything else. (1) Stores private Parquet fit tables (quantiles per refit and seed), fitted-network
  state files, and per-epoch loss histories in the data folder only. (2) More than one design would
  test the hypothesis: four separately fitted arms (one per cadence and input set), or two fitted
  families whose forecasts are served under both cadences (chosen, because a monthly refit's
  network, scored on the origins of its first, second, and third month, is exactly what a quarterly
  refit would have served, so one set of fits answers every question and also separates refit age
  from season). (3) Spans code from experiments 666, 742, 745, and 775, whose input tables, fit
  loop, and scoring functions this folder imports, and whose callers are listed in those
  experiments' Files sections. (4) Touches no serving path, no degradation rule, and no production
  package. (5) Changes no contract. Reviews: a fresh Opus review of this plan, then the full tier
  (markers `code_review`, `smoke_review`, and `fixed_code_review`, each by a fresh Opus agent), an
  Opus review of the write-up against the printed report, and a Sonnet prose review.
hypothesis: >-
  The median forecast of production's solar network (network PLP on production's half-hourly
  upsampler, 20 seeds) at the six metered solar farms is too high in spring and too low in autumn
  because the network has no calendar input and refits only once a quarter. A calendar input (the
  sine and cosine of the day of the year, two extra columns) lowers the seasonal bias, measured as
  the mean over calendar months of the absolute monthly mean error of the median on daylight
  half-hours, by at least half. Monthly refits alone lower it by less than a fifth, because the bias
  is already present in the month that a refit serves first. Neither change raises the daylight
  continuous ranked probability score (CRPS) by 0.02 points of capacity or more.
prediction: >-
  Written before any fit of this experiment. The control is the quarterly cadence without the
  calendar input (arm Q0). (1) In the development block (valid times from 2025-11-01 to before
  2026-07-01), Q0's seasonal bias SB is between 2.0 and 3.5 points of capacity. (2) Refit age adds
  little: the mean absolute error of the median at refit age 2 months minus the one at age 0 months,
  averaged over calendar months, is between -0.3 and +0.7 points, and its interval includes zero.
  (3) Arm M0 (monthly refits, no calendar input) lowers SB by 0% to 20%. (4) Arm QC (quarterly
  refits, calendar input) lowers SB by 40% to 70%, arm MC (monthly refits, calendar input) by 40% to
  75%, and the interval of MC minus QC includes zero. (5) Every arm's daylight CRPS differs from Q0's
  by less than 0.03 points of capacity, and no arm's share of observations above q99 falls below
  0.5%. (6) Predicted verdict: `partly supported`, because the autumn half of the bias lies in the
  confirmatory block, where the interval will be wide.
decision_rule: >-
  Written before any fit. Rows: daylight half-hours at the six metered solar farms (sun above the
  horizon at the half-hour's midpoint, experiment 745's rows), at every lead from 0 to 14 days.
  Error: 100 times (q50 minus observed power) over the farm's stored effective capacity, in points
  of capacity, positive when the median is too high. E(m) is the pooled mean error over the
  half-hours with sun elevation of 5 degrees or more whose valid time falls in calendar month m.
  SB is the mean of |E(m)| over the months of a block. Dawn and dusk half-hours (elevation under 5
  degrees) are reported apart and enter no verdict. Development block: valid times from 2025-11-01
  to before 2026-07-01 (8 months). Confirmatory block: valid times from 2026-07-01 to the last
  observed half-hour, scored once, after the development report is written and committed. Arms: Q0
  (control), M0, QC, and MC. The deciding family holds 13 intervals, so each is two-sided at
  99.615% (1 - 0.05/13): SB of M0, QC, and MC minus SB of Q0 (3); the daylight CRPS, the q01 pinball
  loss, and the upper-tail loss T of M0, QC, and MC minus the same metrics of Q0 (9); and the age
  contrast A (refit age 2 minus refit age 0, in the mean absolute error of the median of arm Q0's
  fitted family, averaged over calendar months) (1). T is the mean of the q95 and q99 pinball
  losses on forecast-clear day-ahead rows, as in experiment 775. Intervals come from 100,000
  resamples of 14-day blocks of origins, paired on run and valid time. An arm passes the harm guard
  when the upper end of its CRPS interval is below +0.02 points, the upper end of its q01 interval
  is below +0.05, the upper end of its T interval is below +0.05 (the solar-v1 tolerances), and its
  pooled share above q99 stays at or above 0.5%. A treatment removes the seasonal bias in a block
  when its SB is at most half of Q0's SB, the upper end of its SB-difference interval is below zero,
  and it passes the harm guard. Verdict, first match: (a) a control fails (the identity check of
  the fit script against experiment 745's stored fit, the reproduction check of Q0 against
  experiment 745's PM30 within 0.03 points of CRPS, the look-ahead test, or fewer than 8 blocks in
  the development block): `inconclusive`, and the run stops; (b) at least one of M0, QC, and MC
  removes the seasonal bias in the development block, and the same arm lowers SB by at least 25%
  with the interval's upper end below zero in the confirmatory block: `supported`; (c) at least one
  arm lowers SB in the development block with the interval's upper end below zero and passes the
  harm guard, but removes less than half of it or fails the confirmatory block: `partly supported`;
  (d) every other case: `not supported`. The best arm is the arm of the highest verdict with the
  lowest SB. Contrast A and the month-by-age tables explain the result and decide nothing. The
  smallest gain worth porting is zero: monthly refits are the production cadence from 2026-12-01
  (so M0 adds no cost), and the calendar input adds two columns to a network that is refitted
  anyway. No arm, month, or threshold changes after the first score of a block; a change after it
  is post hoc and labelled so.
benchmark: >-
  Arm Q0, which is the fresh 20-seed refit of experiment 745's arm PM recipe served quarterly, and
  experiment 745's stored 30-seed forecast PM30 as an independent reproduction of Q0; month-by-
  half-hour climatology from experiment 745's scorer.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  SB (mean over calendar months of the absolute monthly mean error of the median, points of
  capacity, daylight half-hours with sun elevation of 5 degrees or more); the daylight CRPS (11
  levels); the normalised MAE of the median; the pinball loss at q01, q05, q95, and q99; T; the q99
  exceedance share; all in points of the stored effective capacity.
---

> **Status: plan, no fit has run.** This page is the plan for experiment 782. A draft pull request
> holds it, and no fit starts before the manager approves the compute slot and the Opus reviews of
> the plan and the code have passed.

**Question.** The solar neural network of the production release forecasts the median of each
farm's output too high in spring and too low in autumn. This experiment asks whether the bias goes
away when the network is refitted every month instead of every quarter, when the network is given
the day of the year as an input, or when both change. The experiment also asks how much of the bias
belongs to the season and how much to the age of the fitted network, which a quarterly refit over
one year cannot tell apart.

## What the stored forecasts already show (interim, before any plan decision)

**The stored forecast of experiment 745 shows the same bias on production's upsampler, and the
bias is not only a matter of refit age.** The table gives the pooled mean error of the median,
`100 * (q50 - observed power) / effective capacity`, over the daylight half-hours with a stored
non-zero median, by valid month, for experiment 745's 30-seed forecast PM30 (all leads, six farms,
quarterly refits on 2025-11-01, 2026-02-01, 2026-05-01, and 2026-08-01). The numbers come from a
scratch script that was not reviewed, and they set no threshold; the thresholds above come from the
sizes experiment 666 reported (+6.5 in March, -6.9 in September, -8.5 in October).

| Valid month | Months since the refit | Mean error (points of capacity) |
|---|---:|---:|
| 2025-11 | 0 | -3.7 |
| 2025-12 | 1 | -2.5 |
| 2026-01 | 2 | -0.8 |
| 2026-02 | 0 | +4.9 |
| 2026-03 | 1 | +5.8 |
| 2026-04 | 2 | +2.7 |
| 2026-05 | 0 | -1.0 |
| 2026-06 | 1 | -0.5 |
| 2026-07 | 2 | -0.3 |
| 2026-08 | 0 | -3.7 |
| 2026-09 | 1 | -3.1 |
| 2026-10 | 2 | -10.5 |

**Two readings of the table are open, and the experiment separates them.** The first month after a
refit already carries a bias of -3.7, +4.9, and -3.7 points, which points to a season effect.
October, at the oldest refit age, carries -10.5 points, which points to an age effect, or to a
change in the farms or the weather in October that the plan must rule out. The plan below therefore
scores every calendar month at refit ages of 0, 1, and 2 months, and checks October by farm.

## Planned contrasts

**The experiment fits two families of networks and builds four arms from them by choosing which
network serves which origin.** Family N0 is the control network: experiment 745's arm PM recipe with
its 18 inputs. Family NC is the same network with 20 inputs, the 18 plus the sine and the cosine of
the day of the year of the valid time. Each family is refitted on the first day of every month from
2025-09-01 to 2026-10-01 (14 refits), 20 seeds each, and each fit forecasts the origins of its own
month and of the next two months. The arms are views of those fits:

| Arm | Meaning | Built from |
|---|---|---|
| Q0 (control) | Quarterly refits, no calendar input | Family N0; the fits of 2025-11-01, 2026-02-01, 2026-05-01, and 2026-08-01 serve three months each, as experiment 745 does |
| M0 | Monthly refits, no calendar input | Family N0; each month is served by the fit of its own first day |
| QC | Quarterly refits, calendar input | Family NC, served as Q0 |
| MC | Monthly refits, calendar input | Family NC, served as M0 |

**Because the arms share their fits, each contrast changes exactly one choice.** M0 minus Q0 changes
only the serving cadence on the same networks, so the contrast isolates refit age. QC minus Q0
changes only the calendar input at the quarterly cadence. MC minus M0 changes only the calendar
input at the monthly cadence. MC minus QC and MC minus M0 together say whether the two changes add.
The 14 refits begin in 2025-09 so that the first month scored, 2025-11, has refit ages of 0, 1, and 2
months available.

**The refit-age contrast A separates age from season.** Within family N0, every origin month from
2025-11 to 2026-10 has a forecast at age 0 (served by that month's own fit), age 1 (by the previous
month's fit), and age 2 (by the fit two months before). Contrast A is the mean over calendar months
of the mean absolute error of the median at age 2 minus the one at age 0, on the same valid times.
A value near zero with every month's bias still present at age 0 is a season effect, and monthly
refits cannot remove it. A positive value, with a bias that grows from age 0 to age 2 within each
month, is an age effect. The table of error by calendar month and age is printed in full for every
arm.

**What the calendar input adds.** The input is the pair `sin(2*pi*(d - 1)/365.25)` and
`cos(2*pi*(d - 1)/365.25)`, where d is the day of the year of the valid time in UTC. The pair is a
pure function of the valid time, so it is known at the origin. The network standardises it with the
mean and standard deviation of the fit rows as it does the other inputs. Daylight, capacity, and the
half-hourly upsampler stay as in experiment 745: the inputs are experiment 745's arm PM files, read
without rebuilding, with production's `_upsample_nwp_to_half_hourly` for every weather input, a
daylight flag decided at each half-hour's own sun position, the capacity scale of the 99.9th
percentile of cleaned power over the 730 days before each refit, a one-day gap, a 61-day stopping
window, 20 epochs, and the epoch with the lowest stopping-window negative log-likelihood.

## Measures

- **Seasonal bias SB (primary).** The mean over calendar months of the absolute pooled mean error of
  the median on daylight half-hours with sun elevation of 5 degrees or more, in points of capacity.
  The valid time sets the month, so a forecast made at the end of a month for the next one counts
  in the next month; the origin sets the refit age.
- **Daylight-weighted bias (secondary).** The same error weighted by the sine of the sun elevation,
  and the relative error, `sum(q50 - y) / sum(y)`, which show whether the bias concentrates at
  midday.
- **Dawn and dusk (apart).** The same errors on half-hours with sun elevation under 5 degrees,
  printed in their own table. NGED cares little about calibration there, so no verdict uses them.
- **Upper tail.** T, the believability share (the share of forecast-clear day-ahead farm-days whose
  observed daily peak exceeds the forecast's daily peak of q99, experiment 775), the exceedance
  shares of q99 and q95, and the pinball losses at q95 and q99 on all daylight rows.
- **Harm guard and skill.** The daylight CRPS (the 11-level pinball loss, with the harm limit of
  +0.02 points of capacity from experiment 775), the pinball loss at q01 and q05, the normalised MAE
  of the median, and coverage of q05 to q95, each by lead band (0 to 1, 1 to 3, 3 to 7, and 7 to 14
  days).
- **Climatology.** The month-by-half-hour climatology of experiment 745's scorer, trained on the
  fit window of each refit, as an absolute reference row.
- **Checks printed beside the contrasts.** The median minus the mean forecast per farm (which the
  stored table cannot give; a new fit script stores the mixture mean), the error of the median
  beside every quantile-score contrast, leaving one farm out for SB, and October by farm.

## Intervals

**Every interval resamples 14-day blocks of origins.** Each block is a set of origins, whose farms
share their weather, so a block is the unit of independence, as in experiment 775. The development
block holds about 17 such blocks and the confirmatory block about 8. SB is not a row mean, so the
scorer stores, for every arm, farm, block, and valid month, the sum of the errors and the count of
half-hours, resamples blocks, rebuilds the monthly means from the resampled sums, and takes SB from
them; the contrasts use the same resampled blocks for both arms. The scorer reads the CRPS, q01,
and T contrasts through `studies.bootstrap.bootstrap_difference_at_level` with the seed-averaged
forecast, as experiment 775 does. Each interval covers the weather and not the seed, so a second
seed set (seeds 300 to 309 against 310 to 319 of arm Q0) gives a placebo: the contrast of the two
halves must lie inside its own interval of zero.

## Seeds, folds, and the sealed block

- **Seeds.** Seeds 300 to 319 (20 seeds, production's count) for both families, the same seeds in
  both families so that the contrasts are paired. Experiment 745 used seeds 100 to 129 and
  experiment 777 does not use 300 to 319.
- **Folds.** No fold: one refit per month, with the training window growing from 2024-04-01, and
  no hyperparameter is tuned. The 14 refit dates are 2025-09-01 and each first day through
  2026-10-01.
- **Development and confirmatory blocks.** The development block is experiment 745's headline
  rows, valid times from 2025-11-01 to before 2026-07-01. The confirmatory block is valid times
  from 2026-07-01 to the last observed half-hour, which includes the autumn months where the bias
  is most negative. The repository rule keeps valid times on or after 2026-07-01 for a finalist, and
  the maintainer allowed later months for new experiments of the 2026-12 series with a confirmatory
  block kept apart. The manager is asked to confirm the same exception for this experiment
  (see "Questions for the manager"). The confirmatory block is scored once, by a script that runs
  only after `development.ok` exists, and no arm, month, or threshold changes after that.

## Look-ahead

**Every input is what was known at the origin.** The 18 weather inputs are experiment 745's arm PM
files, built from the 00 UTC ENS run of the origin's day (a run that is treated as available at
09:00 UTC, with leads measured from 00 UTC); the new script reads them unchanged and checks their
stamp against experiment 745's. The calendar pair is computed from the valid time alone. A test
shows that the pair for a row is identical when the row's `init_time` changes, that a fit with
training rows cut at `refit - 1 day` and `init_time < refit` raises when a row after the cut is
present, and that no training row's valid time reaches the refit date.

## Compute, memory, and stop line

- **Fits.** 14 refits, 2 families, 20 seeds: 560 fits. Experiment 745 took 35 s per fit on
  average (400 fits, 13,913 s), and later refits train on more rows, so the estimate is 40 s per
  fit: 22,400 s, which is 6.2 GPU-process-hours. The smoke test adds about 0.05 GPU-process-hours.
- **Stop line.** 8 GPU-process-hours. A script stops before the next fit at the line (exit code 8)
  and the worker asks the manager.
- **Parallelism.** Four single-thread processes, each under a 16 GB memory cap, one slice of
  refits each, sharing the GPU (experiment 745 measured a peak under 12 GB per process). The wall
  time is about 1.7 hours. The worker sends the manager a "fits starting" line with the fit count,
  the projected GPU-process-hours, the caps, and the cores.
- **Scoring memory.** The scorer streams one refit and one arm at a time. A fit table holds about
  180,000 rows by 11 quantiles in float64 (16 MB), 20 seeds for a refit are 0.3 GB, and the
  per-block sums are small, so the expected peak is under 4 GB. The worker records the measured
  peak.
- **Time log.** Every job writes its device, start, and end to `time_log.csv`, and the worker sums
  it into GPU-process-hours after each phase.

## Standing practices

**This experiment follows these practices:** the Opus plan review; new code passes `ty check` with
no `# ty: ignore` (the imported experiments' suppressions are not copied); a refit on the first day
of each month; cleaned data (the stored inputs and `scan_power` already drop the flagged
half-hours); every fitted model is saved in the data folder; stored forecasts are reused (PM30 as an
independent reproduction of Q0); the tails and the normalised MAE of the median are reported;
examples of forecasts are plotted; the loss history of every fit is saved and one fold and one seed
per arm are plotted with the stored epoch marked; the pull request is a draft; origin-time inputs
are tested; the scorer streams; the scripts check review markers before each phase; and a short
`HANDOVER.md` is updated after each phase.

**These practices do not apply:** the D15 and D18 cut (Primaries only), the load-shift scenarios
and plots, the synthetic world gallery (nothing is simulated), and the leaderboard (the output has
no `PowerForecast` row keys for production). The rule to screen on four test months first is
replaced by a full run, because the experiment costs 6 GPU-process-hours and tuning nothing.

**Earlier advice.** The plan follows the advice of experiment 1 to add a control without calendar
columns whenever a calendar input is tested (family N0), and the advice of experiment 6 to add a
control of a half-year flag when a calendar column is cyclic. The half-year control is not run:
the cyclic pair already carries every shift of the season, and a half-year flag would add a third
input to a question about two. The plan departs from the advice of experiment 11 to include a
placebo calendar shifted by a fixed number of days, because a shifted sine and cosine pair is a
linear recombination of the pair itself and gives the network the same information.

## Diagnostics, checks, and figures

- **Memorisation check.** The fit stores the training and stopping-window losses of every epoch, so
  a network that memorises the calendar position shows a training loss far below the stopping-window
  loss. A predict-only diagnostic feeds family NC the day of the year shifted by 182 days, and
  prints how far the median moves. It is descriptive and decides nothing.
- **Reproduction.** Q0 against PM30 (30 seeds): the daylight CRPS and SB must agree within 0.03
  points and the table by valid month within seed noise; failing this stops the run (verdict a).
- **Fit identity.** One fit of family N0 at 2025-11-01 with seed 100 (a seed of experiment 745) is
  compared with experiment 745's stored fit table for the same refit and seed. The check runs in
  the smoke test, reads no observed power, and passes at 1e-4 of capacity or, if the GPU is not
  deterministic, within the spread of two reruns of experiment 745's recipe.
- **Triggers.** An audit runs if a nested arm beats the arm it contains, if one farm's removal
  flips the sign of an SB contrast, or if the quantile-score contrast and the error of the median
  point in different directions.
- **Figures** (chart rules from the `dataviz` skill; farms carry the shuffled labels of experiment
  775, day numbers 1 to 7 and no dates on the axes of any farm's time series, and the month and
  year in the text): (1) mean error of the median by calendar month for each arm, with intervals;
  (2) the same by refit age, one panel per age; (3) a seven-day window of the observed power, the
  median, and the q05 to q95 band at one labelled farm for the control and the best arm, for each
  of 12 months, with the window fixed in advance as the seven days that start on the eighth of the
  month; (4) one day-ahead forecast and one 14-day forecast against the observation; (5) training
  and stopping-window loss against the epoch for one refit and seed per arm; (6) the upper-tail
  losses T and the q99 exceedance share per arm. Every mark appears in the legend with a glyph that
  looks like it.
- **Anonymisation.** Published numbers are aggregates over the six farms, plus the shuffled labels,
  with no name, identifier, size, or date. Labels are drawn once with `secrets.SystemRandom` and
  stored only in the private folder, as in experiment 775.

## Review gate and order of work

**The gate is the full tier, because the experiment adds fit code and its plan is above 1
GPU-process-hour.** The new fit script, `e00782_solar_fit.py`, copies the loop of
`e00745_solar_fit.py` and adds the calendar columns and the monthly refit dates, so it is new fit
code. Experiment 745's input builder, experiment 742's `fit_network_with_history`, experiment 666's
network, and experiment 775's row and scoring functions are reused without edits. A read-only Opus
reviewer runs `git diff <reviewed commit>..HEAD` over the reused files, `pyproject.toml`, and
`uv.lock`, takes each reviewed commit from the earlier experiment's own review marker, and writes a
verdict file ending in `PASS` or `FAIL`.

1. Plan review (fresh Opus), then the draft plan pull request, then the manager approves the slot.
2. Code: the fit script, the input shim, the scorer, the charts, and the tests of the shared
   machinery that the experiment adds to `src/studies/` (none planned).
3. `code_review.ok` (fresh Opus), the smoke test on the real device and files with one epoch of
   every arm on validation rows, then `smoke_review.ok`, then `fixed_code_review.ok`.
4. The fits, with the stop line and the per-phase log; the development score and report, committed
   as `development.ok`; the confirmatory score once.
5. The write-up with the plots, an Opus review against the printed report, an audit if a trigger
   fires, a Sonnet prose review, and the experiment pull request, left as a draft for the manager.

## Questions for the manager

- **Does the 2026-12 exception for scoring valid times after 2026-07-01 apply to this experiment?**
  Without it the autumn months, which hold the largest bias, are not scored.
- **Which slot?** The plan needs four single-thread processes and a share of the GPU for about 1.7
  hours of wall time and 6.2 GPU-process-hours.

## Method

To be written with the results. The plan above holds the design.

## Files

To be written with the results.
