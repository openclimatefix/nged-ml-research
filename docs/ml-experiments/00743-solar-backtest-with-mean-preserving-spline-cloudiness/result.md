---
id: "00743"
slug: solar-backtest-with-mean-preserving-spline-cloudiness
title: >-
  Does a mean-preserving spline of the clear-sky index, continuous across the ensemble's 3-hour
  and 6-hour windows, remove the window-edge kinks that production's upsampler leaves in the
  one-year solar backtest, and does it change the solar forecast's skill?
theme: generator-forecasting
also_relevant_to:
  - production-reference-and-best-guess
status: planned
kind: other
date: 2026-12-03
size: >-
  Anything else. (1) Stores private Parquet inputs and forecasts, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the
  hypothesis (a cubic histospline instead of Ruiz-Arias's quadratic splines, or Ruiz-Arias's own
  cubic relaxation where the bound binds); this experiment follows the published quadratic
  mean-preserving splines where the bound does not bind, and a discrete minimum-curvature fit
  where it does.
  (3) Spans code from experiments 742 and 666, which this folder imports, and production's
  clear-sky curve in `ml_core`. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract.
hypothesis: >-
  Replacing production's interval-aware shortwave upsampler (experiment 742's arm I), which
  rescales each native window on its own and so leaves a kink in the clear-sky index at every
  window edge, with a mean-preserving spline of the clear-sky index that keeps every window's mean
  exactly and is continuous with a continuous slope across window edges (arm S), removes most of
  the window-edge excess that arm I leaves in the median solar forecast, without changing the
  daylight CRPS by more than a few hundredths of a point of capacity.
prediction: >-
  Written before any run of arm S on backtest rows. (1) F, the fall of arm S's window-edge excess
  of q50 from arm I's (experiment 742's statistic, leads up to 144 h), is at least 50%, with a best
  guess of 70%, and the paired arm S minus arm I excess has an interval wholly below zero. (2) At
  the input level, the window-edge excess of `ghi_mean` falls by at least 75% from arm I's, and
  arm S's excess is within 1 percentage point of the input's daylight standard deviation of zero.
  (3) Skill: the overall daylight CRPS change (arm S minus arm I) is about -0.005 points of
  capacity, in a range of -0.02 to +0.01, with an interval that includes zero; the change at the
  window ends is about -0.01, and the change in the window middles about 0. The normalised MAE of
  the median moves by a similar amount with the same sign, and the skill score against climatology
  moves by less than 0.5 percentage points. (4) The predicted verdict is therefore `partly
  supported`.
decision_rule: >-
  Headline rows are daylight half-hours whose valid time is before 2026-07-01; arm S is the
  treatment and arm I the benchmark, each with ten seeds (0 to 9); arm I's seeds 0 to 2 are
  experiment 742's stored fits and seeds 3 to 9 are refitted here with experiment 742's arm I code
  and inputs. Every contrast pairs arm S's seed k with arm I's seed k on the same rows, and its
  change is the mean over the ten seeds of the paired per-seed change. Three quantities decide the
  verdict. F is the fall of the window-edge excess of the ten-seed mean forecast of arm S from that
  of arm I, as a point estimate; E is the upper end of the interval of the paired per-seed arm S
  minus arm I edge excess. [L, U] is the interval of the overall daylight CRPS change (arm S minus
  arm I), in points of capacity; this per-seed paired estimand, the mean over the ten seeds of the
  per-seed paired loss difference, decides the verdict. Beside it, the report prints the
  export-level change for overall daylight CRPS and normalised MAE of the median: the score of S10
  minus the score of I10, where S10 and I10 are the ten-seed mean forecasts after sorting within the
  row and the night zero, with an interval that resamples 14-day blocks of origins at the same
  Bonferroni level. The two estimands differ by design: the CRPS of a mean of forecasts is at most
  the mean of their CRPS, so the export-level change differs from U's point estimate by the
  difference between the arms in that ensemble gain. The export-level rows are outside the family
  and decide nothing, but a sign disagreement between U's point estimate and the export-level CRPS
  change triggers an audit before the result is written up. Every interval is at 99.737% (Bonferroni
  over the 19 contrasts below) and resamples 14-day blocks of origins and seeds jointly: each draw
  takes the blocks with replacement and the seeds 0 to 9 with replacement, and averages the paired
  change over the drawn blocks' rows and the drawn seeds, so the interval includes refit noise. The
  blocks-only interval, with all ten seeds in every draw, is a sensitivity row. The headline rows
  span about 18 blocks, so the ends of a 99.737% percentile interval rest on about 50 of the 40,000
  resampled means in each tail and are coarse. The kinks count as removed when F is 50% or more and
  E is below 0. The seed check holds when the overall change, arm S minus arm I, and at least 8 of
  the 10 per-seed changes in daylight CRPS share a sign. When the seed check fails, the skill change
  is reported as not separable from seed noise and no skill claim is made. Experiment 742's arm P is
  no placebo for this experiment: arm P refits experiment 666's stored inputs, but the effective
  capacity is recomputed from the current cleaned power, which is 0.04% to 0.11% above experiment
  666's stored value at three of the four refits, and arm P reproduces experiment 666 exactly at the
  refit where the two agree. P minus 666 therefore measures that capacity drift, not training noise.
  Arms S and I share the capacity, the truth, the rows, the seeds, and the network, so S minus I
  needs no correction from arm P. The smallest skill gain worth porting is 0.02 points of capacity
  (U below -0.02): porting the spline means a new resampler in `ml_core`, a review of it, and
  retraining or re-checking every model that reads shortwave, the Primary substation network
  included, so a gain that a paired interval only just separates from zero does not pay for that
  work on skill alone; 0.02 points is about the size of the gain experiment 742's plan expected at
  the window ends. The verdict is the first match in this ordered list. (a) U is +0.02 or more: `not
  supported`; this non-inferiority guard does not depend on the seed check. (b) The kinks are not
  removed: `refuted`, whatever the skill change, which is reported. (c) U is below -0.02 and the
  seed check holds: `supported`. (d) U is below 0 and the seed check holds: `small gain`. (e) Every
  other case (the kinks are removed and U lies between 0 and +0.02, or the seed check fails):
  `partly supported`. A `small gain` therefore needs the kinks removed as well. A `partly supported`
  or `small gain` result is a production candidate for smoothness only if the maintainer judges the
  recipient's complaint about steps worth the porting work; the page will say so rather than
  recommend it. The family of contrasts is arm S minus arm I with {daylight CRPS, normalised MAE of
  the median} x {all rows, 4 lead bands, window ends, window shoulders, window middles}, the
  ends-minus-middle difference of each metric, and the edge-excess contrast: 19 contrasts, 40,000
  resamples each. The blocks-only interval, and single origins and calendar months resampled jointly
  with seeds, give sensitivity rows for the overall CRPS change, outside the family. Months 2026-07
  to 2026-10 (by origin) are descriptive only.
benchmark: >-
  Arm I with ten seeds: experiment 742's stored per-seed fit files of seeds 0 to 2, read and not
  refitted, and seeds 3 to 9 refitted here into `fits/I_extra` with experiment 742's arm I code and
  inputs, averaged into `export/I10/solar.parquet` as arm S's export is, on the same rows;
  experiment 742's three-seed arm I export (`export/I/solar.parquet`, named I3) as the deliverable
  reference only; experiment 742's arm P (experiment 666's inputs refitted, which differs from
  experiment 666 by the drift in effective capacity described in the decision rule) for reference;
  experiment 666's stored `solar.parquet` for reference; and the climatology that experiment 742's
  scorer builds, for the skill score of every file.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median in points of capacity,
  q05-q95 coverage, tail shares above q99 and below q01, the skill score against climatology, each
  seed's CRPS, the window-edge excess of q50 by window position, and the window-edge excess of the
  inputs `ghi_mean` and `pl_mean`, by lead band (days 1, 2-3, 4-7, and 8-14).
---
**We ask whether a smoother way of turning the weather forecast's 3-hourly sunshine figures into
half-hourly figures removes the last small steps from the solar forecast, and whether it changes
the forecast's accuracy.** The ECMWF ensemble publishes shortwave radiation as an average over each
3-hour window (6-hour after 144 hours ahead). Production's upsampler, which
[experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) tests in the
one-year solar backtest, interpolates the ratio of forecast sunshine to clear-sky sunshine (the
clear-sky index) between window midpoints and then rescales each window on its own so that it
keeps its average. That rescaling leaves a kink at every window edge: in an earlier look at the
upsampler, the clear-sky index jumped by about 0.025 at 09:30, 12:30, and 15:30 UTC against about
0.010 at other half-hours, roughly 3% of midday solar output. This experiment replaces the
upsampler with a mean-preserving spline, a published method that fits one smooth curve through the
whole day while keeping every window's average exactly. It refits experiment 742's solar network
on the new inputs, and compares the new forecast with experiment 742's on the same rows.

## Design

**The only change from experiment 742's arm I is the half-hour shortwave.** Arm S builds the 18
solar inputs exactly as arm I does: the 6 solar farms, the 00 UTC runs from 2024-04-01 to
2026-10-31, the 51 members, the rows, experiment 666's daylight flag, the training target read from
experiment 666's stored inputs, temperature and wind speed interpolated in time, and the four extra
inputs held constant inside each native window. Only each member's half-hour shortwave comes from
the spline instead of from `ml_core.features._radiation._resample_radiation`, so the changed inputs
are `ghi_mean`, `ghi_sd`, and the four physics-lite columns derived from shortwave (`pl_mean`,
`pl_sd`, `cell_mean`, `cell_sd`). The fits, the refits, the network, and the export are
experiment 742's, imported from its folder; the number of seeds is not (below).

**Each arm has ten seeds, because three seeds cannot resolve the skill thresholds.** Experiment
742's audit found that refitting the same recipe moves the three-seed mean daylight CRPS by about
as much as this experiment's thresholds: a single seed's CRPS has a standard deviation of about
0.05 points of capacity within one refit, so with three seeds an arm S minus arm I contrast cannot
resolve a 0.02-point threshold. Arm S is therefore fitted with seeds 0 to 9 (40 fits). Arm I reuses
experiment 742's stored seeds 0 to 2 and refits seeds 3 to 9 (28 fits) with experiment 742's arm I
code and inputs, into this experiment's own folder; nothing is written to experiment 742's folder.
Before those fits, a reproducibility check refits arm I's seed 0 at the first refit into this
experiment's folder and compares its quantiles with experiment 742's stored seed-0 file; a
difference is reported with its size and the run continues. Both arms' exports average the ten
seeds quantile by quantile.

**The spline follows the mean-preserving splines (mp-splines) of
[Ruiz-Arias (2022)](https://doi.org/10.1016/j.solener.2022.10.038), applied to the clear-sky
index.** Inside each native window the clear-sky index is a quadratic in time. Over a run of
contiguous usable windows, one linear system holds three kinds of equation: each window's average
of the half-hour shortwave (the index times production's Haurwitz half-hour clear-sky curve) equals
the ensemble's window average; the index and its slope are continuous at every inner window edge;
and, as in Ruiz-Arias, the second derivative is continuous at the first and last inner edge. The
average is therefore weighted by the clear-sky curve, so the window's sunshine, not its index, is
what is kept. A run of two windows takes a straight-line index and a single window a constant index.
The system is solved once per run of windows and shared by the 51 members.

**A spline never crosses a missing window, a window below the daylight floor, or a night.** A
window joins the spline only when its clear-sky average is at least production's
`DAYLIGHT_FLOOR_W_M2` (20 W/m2); a window below the floor keeps a constant clear-sky index, as in
production, and a window with no sunlight keeps its average as a constant. An edge where the
half-hours on both sides have no clear-sky sunshine ends the run of windows. That rule matters
after lead 144 h in summer, when the 18-24 and 00-06 UTC 6-hour windows both pass the floor:
without the rule, one spline would run across the nights for up to about 9 days. The 6-hour
windows after lead 144 h are wider pieces of the same spline, so the index stays continuous where
the width changes. The step between a window below the floor and its sunlit neighbour remains in
both arms, which the floor split of F below measures.

**The clear-sky index is bounded below by zero, and every window keeps its average exactly.**
Where a member's quadratic spline dips below zero on a sunlit half-hour anywhere in a run of
windows, that member's run is solved instead as a small quadratic programme. The unknowns are the
run's half-hour clear-sky index values, the objective is the sum of their squared second
differences, and the constraints are the exact clear-sky-weighted window averages and an index of
at least zero on every sunlit half-hour. Runs where the bound does not bind therefore use the
quadratic spline, and runs where the bound binds use this discrete minimum-curvature fit, which
stays smooth through the bound window instead of stepping at its edges.
[Rymes and Myers (2001)](https://doi.org/10.1016/S0038-092X(01)00052-4) restore each period's mean
after clipping negative values, which leaves a step at the edges of a clipped window, and
Ruiz-Arias replaces the offending quadratic and its neighbours with cubics; this experiment uses
neither. A primal active-set method that both adds and drops bounds solves the programme. On 118
runs of one farm spread over the archive, the bound bound in 1.7% of (window, member) pairs, and
at window edges next to a bound window the mean excess of the half-hour shortwave change was
1.9 W/m2 (95th percentile 5.7 W/m2), against 5.1 W/m2 (19.8 W/m2) for clipping each window and
shifting its other half-hours. The input build prints the share for every farm. There is no upper
bound on the index.

**Weather is origin-time only.** Each run's spline reads only that run's windows, and a synthetic
check asserts that a second run passed alongside leaves the first run's values unchanged.

**The synthetic check passed before this plan was written.** On experiment 742's synthetic run (51
members whose clear-sky index is a smooth sine, at 53 degrees north near midsummer), every window
kept its mean to 5e-16 of the largest window mean. The mean absolute change of the index across a
3-hour window edge was 0.0179 against 0.0178 inside a window (truth 0.0177 and 0.0178), where
production's upsampler gave 0.0269 against 0.0157. On the 6-hour windows the spline gave 0.0181
against 0.0169, and production's upsampler 0.0561 against 0.0118. The root mean square error of the
index against the truth fell from 0.0046 (production's upsampler) to 0.0003. A dark window between
bright windows makes the quadratic spline dip to an index of -0.120. The quadratic programme keeps
every half-hour non-negative and every window's average to 6e-13 W/m2, and its largest index
excess at the dark window's edges is 0.051, against 0.138 for clip-and-shift. On 200 random runs
of windows, a quarter with two neighbouring windows of zero average, the active-set method reached
the optimum of SciPy's SLSQP solver to 2e-14. The floor, gap, night, run-independence, and
width-change checks passed (`e00743_synthetic_check.py`).

**Standing practices followed:** experiment 742's refits (2025-11-01, 2026-02-01, 2026-05-01,
2026-08-01), 10 seeds per arm, model state files and loss histories saved in the data folder, cleaned
data, the capacity rule of experiment 666, stored forecasts of experiments 742 and 666 reused as
the benchmark and references, a per-phase time log, review markers before each phase, and tails
reported. Departures: no climatology arm is refitted, and no load-shift scenarios apply. Advice
from earlier experiments followed: the effective-capacity divisor (experiment 453), and scoring on
identical rows (experiment 742).

## Method

- **Architecture.** The solar network PLP of experiment 666, as in experiment 742: 18 inputs (the
  ensemble mean and spread of shortwave, temperature, and wind speed; relative humidity, longwave,
  precipitation, and surface pressure; the mean and spread of physics-lite power and cell
  temperature; the sun's elevation and the sine and cosine of its azimuth; and the lead), two
  hidden layers of 64 units, a three-component Gaussian mixture centred on the mean physics-lite
  power, no pretraining, and no farm column.
- **Changed input.** Arm S's per-member half-hour shortwave comes from `e00743_spline.py` (above)
  on the native per-member shortwave; arm I's comes from production's `_resample_radiation`.
- **Training regime.** Same as experiment 742: 20 epochs of AdamW (learning rate 2e-3, weight decay
  1e-4, batch 2048), stopping window of the last 61 days, 4 refits, daylight half-hours at leads
  from 12 h to under 348 h, capacity at the 99.9th percentile of cleaned power over 730 days. Seeds
  0 to 9 for arm S (40 fits) and seeds 3 to 9 for arm I (28 fits), plus the one reproducibility
  fit. Per-epoch training and stopping-window losses are stored per fit. The 69 fits run one at a
  time on one GPU, about 35 s each, so about 40 GPU-minutes, each GPU phase waiting for an idle
  GPU. The GPU budget is 1.5 GPU-hours of GPU-phase time: a fit script stops before its next fit
  once the budget is spent, the run stops, and the overrun is reported.
- **Measurement.** Daylight rows with valid time before 2026-07-01 are the headline; origins from
  2026-07 are descriptive. Scores are in points of capacity against cleaned observed power over the
  stored effective capacity, with experiment 742's scorer functions. Each seed's forecast is
  sorted within the row and zeroed where the sun is down, as the export does; contrasts pair seed
  k of arm S with seed k of arm I, and intervals resample 14-day blocks of origins and seeds
  jointly at the Bonferroni level above.
- **Window-edge excess.** Experiment 742's statistic: for each farm and forecast, the absolute
  change in q50 from the previous half-hour over the farm's stored effective capacity; the excess at
  an edge half-hour is that change minus the mean change at the half-hour before and the half-hour
  after, averaged over 09:30, 12:30, and 15:30 UTC, at leads up to 144 h. It is printed for
  observed power, experiment 666, the ten-seed arms I and S, I3, and arm P. F uses the ten-seed
  exports; the edge-excess contrast pairs each seed's excess on its daylight rows.
- **Window position.** The ends of a window are its first and last half-hour, the shoulders its
  second and second-last, and the middle the rest (3-hour windows to lead 144 h, 6-hour after); the
  ends-minus-middle difference of the paired change tests where any effect lies.
- **Input check.** The same edge statistic on `ghi_mean` and `pl_mean` for experiment 666, arm I,
  and arm S, in units of each input's daylight standard deviation in experiment 666's inputs.
- **Skill score.** One minus the ratio of each file's CRPS to the CRPS of experiment 742's
  climatology (the farm's own power at the same month and half-hour before each refit), overall
  and by lead band.
- **Seed noise.** Each seed's CRPS on the headline rows for arms S and I (the scorer asserts that
  each arm has exactly the planned seeds), for I3, arm P, and experiment 666, and each seed's
  paired change, arm S minus arm I, for the seed check above.
- **Floor-boundary edges.** F is split, descriptively, into floor-boundary edges, where one of the
  two 3-hour windows either side has a clear-sky average below the 20 W/m2 floor at that farm, and
  spline edges, where both pass. Neither arm can remove the step at a floor-boundary edge, because
  both keep a constant index in a window below the floor. In winter the 09:00 and 15:00 UTC edges
  are often floor-boundary edges, which dilutes F in winter.
- **Peak memory and time.** The smoke test (one farm, 95 runs before the backtest year, one refit,
  two seeds per arm, two epochs) peaked at 1.5 GB (synthetic check, 33 s), 1.4 GB (inputs, 45 s,
  of which the spline took 2 s), 1.8 GB (fits, under 10 s per GPU phase), 0.4 GB (each export),
  1.6 GB (score, 7 s), and 1.4 GB (charts, 32 s). The caps in `run_e00743.sh` are those peaks
  scaled to the full run with a factor of two to spare. The full run is projected at about an hour
  of CPU time on cores 8 to 15 and about 40 GPU-minutes.

## Charts

**The write-up will show whether the spline makes the forecast smoother with five charts, drawn
after the full run, with the example days fixed by experiment 742's rule.** (1) The clear-sky index
of three synthetic members: the truth, production's upsampler, and the spline. (2) The member
shortwave of production's upsampler and of the spline on four real days from runs before the
backtest year, at one anonymised farm. (3) On experiment 742's four example days at the farm
labelled "A", the day-ahead q50 and q05-q95 band of the ten-seed arms I and S over observed
power. (4) For the
same runs, the members' half-hour shortwave input of arms I and S. (5) The mean absolute half-hour
change in q50 by time of day for experiment 666, arms I and S, and observed power. The farm labels
are experiment 742's private labels, read and never redrawn; power is a share of capacity, and no
chart carries a generator name or identifier or a calendar date.

## Files (planned)

- Code, in `ml-experiments/00743-solar-backtest-with-mean-preserving-spline-cloudiness/`:
  `e00743_spline.py` (the spline, a pure function), `e00743_synthetic_check.py` (the synthetic
  checks and charts 1 and 2), `e00743_solar_inputs.py` (arm S's inputs), `e00743_solar_fit.py`,
  `e00743_export.py`, `e00743_score.py`, `e00743_charts.py` (charts 3 to 5), `e00743_common.py`
  (paths), and `run_e00743.sh` (runs the phases behind review markers, under memory-capped scopes
  on cores 8 to 15, and writes the time log). The code imports experiment 742's folder
  ([experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md)) and
  experiment 666's folder
  ([experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md)).
- Data read: experiment 742's `export/I/`, `export/P/`, `fits/I/`, `fits/P/`, `solar_inputs/I/`,
  `solar_inputs/P/` (the daylight flags), `private/labels.json`, and the last line of
  `run_log.txt`; experiment 666's `solar_inputs/`, `fits/solar/`, and the stored
  `solar.parquet`; the NWP store and the cleaned power.
- Data written (private):
  `data/ml-experiments/00743-solar-backtest-with-mean-preserving-spline-cloudiness/`
  (`solar_inputs/S/`, `fits/S/`, `models/S/`, `fits/I_extra/`, `models/I_extra/`, `fits/I_repro/`,
  `models/I_repro/`, `reproducibility_I.json`, `export/S/solar.parquet`,
  `export/I10/solar.parquet`, `scores/`, `charts/`, `review_markers/`, `time_log.csv`, and
  `run_log.txt`).
