---
id: "00760"
slug: gsp-extended-folds-arm-r-family
title: >-
  At the 2 grid supply points, does the lag-enabled neural network score better on 25 monthly folds
  when its second training stage reads every ECMWF ensemble forecast from 2021-10, when each grid
  supply point gets a network of its own, or when the two CAMS columns are zero in training too?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores about 1,040 fitted networks (4 arms, 25 folds, 10 seeds,
  plus a ship fold for 2 arms; arm RG holds 2 networks per fold and seed), their forecasts at 13
  levels, and extended input caches for series 27 and 28 to 2026-11-30; (2) more than one design
  defensibly tests the question (how long the ENS history is, which scalers the long rows use,
  how the CAMS columns are zeroed); (3) it patches experiment 740's import closure (experiment 669
  and the experiments under it) at call time, and the callers of that closure cannot be named
  without searching; (4) it touches no serving path and no degradation rule; (5) it changes no
  contract. Reviews, as the manager's brief sets them: Opus plan review, Opus code review, a second
  Opus review of the fixed code before the long run, an Opus results review, an Opus write-up
  review, and a prose review, plus an audit if a trigger fires. Sonnet agents write the code and
  the write-up.
hypothesis: >-
  At series 28 (Bicker Fen 132kV, D1), arm RL, which is arm R with its second training stage
  reading every ECMWF ensemble (ENS) forecast row from 2021-10-01 to the fold's cut-off instead of
  the 730 days before it, forecasts with a lower CRPS than arm R. The longer ENS history adds two to
  three more winters of forecast weather paired with readings, and experiment 751 found RL 0.34
  points better than R on 8 months, with most of the gain in November to January.
prediction: >-
  Written before any fit. At series 28, on the 20 development folds (origins 2024-11 to 2026-06,
  valid times before 2026-07-01), C1 (RL minus R) has a point estimate between -0.10 and -0.40
  points of capacity, and its 98.75% upper bound is below 0. The prediction fails if C1's interval
  contains 0 or lies above it. As a description, not a test: RG is expected to differ from R by
  less than 0.3 points at either series, and RZ to lie within 0.12 points of R at series 28.
decision_rule: >-
  Four counted contrasts, each the 13-level CRPS of an arm's 10-seed quantile average (sorted)
  minus arm R's 10-seed quantile average, all leads, on the development rows (folds 2024-11 to
  2026-06, valid times before 2026-07-01, 20 origin-month blocks): C1 = RL minus R at series 28;
  C2 = RG minus R at series 28; C3 = RG minus R at series 27; C4 = RZ minus R at series 28, read as
  non-inferiority. Each interval is the point plus or minus z = 2.4977 (the two-sided 98.75%
  normal quantile, a Bonferroni correction over the 4 contrasts) times the square root of the sum
  of the month-block bootstrap variance of the per-row contrast (20 blocks by origin month, 20,000
  resamples) and the delete-one-seed jackknife variance. The jackknife is paired by seed index for
  C1, because RL and R share stage 1 at each seed, and independent (each arm's variance summed) for
  C2 to C4. The porting threshold is 0 for every arm, because each arm ships as weights only.
  Verdict of the experiment, read on C1: supported if C1's upper bound is below 0; refuted if C1's
  lower bound is above 0; inconclusive otherwise. Ship rule for RL: RL replaces R in the ship
  candidate only if C1's upper bound is below 0, RL's series 27 point estimate (RL minus R) is below
  +0.05, and the point estimate of RL minus R at series 28 on the sealed block is below 0. Rule for
  RG: RG (a bundle of 2 networks) is recommended only if C2 and C3 are both below 0 at their point
  estimates and at least one upper bound is below 0; pooling is kept if either interval lies wholly
  above 0; otherwise the RG reading is inconclusive and pooling is kept. Rule for RZ: RZ is
  non-inferior if C4's upper bound is at most +0.12 points, and a non-inferior RZ is recommended
  for the next production refit, because its training then matches what production serves. A
  recommendation of RG or RZ is ported only if the sign of its counted point estimate holds on the
  sealed block (for RG, at both series). The sealed block (folds 2026-07 to 2026-11, valid times to
  2026-11-30) is scored once, after the development verdict is committed, and can veto a port but
  cannot create one. Stop with no verdict if the reproduction gate fails, if a hidden-power gate
  fails, or if the climatology rule below fires; stop and ask the manager at 9.0 (raised once to
  10.6, see the departures)
  GPU-process-hours.
benchmark: >-
  Arm R refitted here with seeds 0 to 9 at every fold: experiment 740's lag-enabled mixture-density
  neural network (ERA5 and CAMS pre-training, a stage on the 730 days of ENS rows before the
  cut-off, and a fine-tune with a 90-day half-life), with its ENS rows read from experiment 751's
  long cache at every fold. Also the month-by-half-hour climatology and the production manual
  heuristic, refitted here for all 25 folds.
row_set_id: gsp_extended_folds_2024_11_to_2026_11_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median
  (percent of capacity), the MAE and mean error of the median in MW, the share of readings below
  the median, q05 to q95 coverage, q01, q05, q95, and q99 coverage and pinball loss, cold winter
  nights (December to February, 18:00 to 06:00 London time), the window-edge excess of the median
  at 09:30, 12:30, and 15:30 UTC, and the mean absolute second difference of the median, per
  series, by lead band (days 0 to 5 and 6 to 13), and by fold.
date: 2026-12-05
---

**Experiment 760 asks whether the forecast at the two grid supply points (GSPs) improves under any of
three changes to the way the neural network is trained.** The network forecasts the power at Bicker
Fen 132kV (series 28) and Walpole 132kV (series 27), the two substations where the transmission grid
feeds NGED's distribution network in this project. The changes are: training the second stage on
every ECMWF ensemble weather forecast since October 2021 rather than on the last two years, giving
each substation a network of its own, and setting two inputs taken from a satellite estimate of
sunshine to zero during training, as production already does when it forecasts. Each change is
scored against the current recipe on 25 monthly refits, from November 2024 to November 2026, with
10 random starting points per refit. The verdict reads the 20 months to June 2026, and the last 5
months are kept back to confirm the direction afterwards.

**Every arm reads the ENS summaries of experiments 750 and 751, so the scores are not comparable
with any arm that reads smoothly interpolated ENS inputs.** In the summary file of the 2026-12-04
run, 2-metre temperature changes at every half-hour, but shortwave radiation is unchanged between
consecutive half-hours in 64% of the rows. Night-time zeros explain part of that share, so the check
shows that radiation is probably held flat across the ensemble's 3-hour and 6-hour steps and does
not prove it. The reproduction gate against experiment 750 needs identical inputs, so the plan keeps
them.

**This page is the plan.** No network has been fitted and no number on this page is a result. The
plan follows section E11 of the GSP research plan of 2026-12-05, revision 4. The section "Departures
from the research plan" lists every place where the plan differs from E11, with the reason.

## The arms

**Every arm keeps arm R's architecture, inputs, and serving path, and changes only how the network
is trained.** Arm R is [experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)'s
lag-enabled mixture-density neural network (the GSP retrain after series 28's sign repair), which
[experiment 750](../00750-gsp-lag-network-ten-seeds/result.md) refitted with 10 seeds. Arm R trains
in three stages: stage 1 pre-trains the whole network on ERA5 and CAMS pseudo-runs from 2019-09;
stage 2 freezes the weather and date-time encoders and trains a fresh mixer on ECMWF ensemble (ENS)
forecast rows; stage 3 fine-tunes from stage 2 with a 90-day recency half-life. Every arm has seeds
0 to 9 on the same 25 folds.

- **R (control):** stages 2 and 3 read the ENS rows with valid times in the 730 days before the
  cut-off, from experiment 751's long cache (runs from 2020-10-15), at every fold.
- **RL (the longer ENS history):** arm R's stored stage-1 network of the same fold and seed, then
  stage 2 on every ENS row with a valid time from 2021-10-01 to the cut-off, then arm R's stage 3.
  RL is the recipe of [experiment 751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md)'s
  arm R3L (ENS-only training against ERA5 and CAMS pre-training). As in experiment 751, RL's rows
  are standardised with arm R's scalers of the fold, and the long window takes the same 84-day
  held-out and purge cycle. RL minus R is paired, because the two arms share stage 1 at each seed.
- **RG (one network per GSP):** arm R with each GSP trained alone in all three stages, so each
  network has a series embedding of one entry and its own standardiser, target statistics, and lag
  statistics. RG shares no stage-1 network with R, so RG minus R is unpaired.
- **RZ (CAMS columns zero in training):** arm R with the two previous-day CAMS columns
  (`cams_prev_day_mean` and `cams_prev_day_csi`) replaced in every stage by the standardised value
  of a raw zero, which is what production feeds arm R when it forecasts. The B1 scale of the two
  columns is fitted on the real CAMS values, exactly as arm R's is, so RZ's scale file must be
  byte-equal to arm R's. The two columns enter stage 1, so RZ refits stage 1.
- **The ship fold:** R and RL are also fitted at cut-off 2026-12-01 with seeds 0 to 9 and are not
  scored. Whichever arm the experiment recommends then has research weights to compare with the
  production refit.

## The folds and the sealed block

**The experiment refits at 25 monthly cut-offs, and only the first 20 decide anything.** A fold is
named by the month of its cut-off (00:00 UTC on the month's first day) and forecasts that month's
daily 12:00 UTC origins over a 14-day horizon.

- **Development rows:** folds 2024-11 to 2026-06, keeping only valid times before 2026-07-01. The
  counted contrasts, the verdict, the RG and RZ rules, and the climatology rule read these rows
  only. Folds 2024-11 to 2025-10 have never been scored by a GSP experiment.
- **Sealed rows:** folds 2026-07 to 2026-11, with valid times to 2026-11-30 23:30 UTC. Arm R's
  scores on folds 2026-07 to 2026-10 were read by experiments 740, 750, and 751, but no arm here
  was designed on them, and November 2026 has never been scored.
- **The sealed scorer refuses to run until the development verdict is committed.** The development
  report writes `scores/verdict.json`. The write-up of the development verdict is then committed to
  `result.md`. A marker file, `reviews/sealed_marker.json`, records that commit's hash and the
  SHA-256 of `verdict.json`. The sealed scorer checks that the commit exists in the branch's
  history, that `result.md` at that commit holds the development verdict, and that `verdict.json`
  is unchanged, and it exits with code 5 otherwise. The sealed block is scored once, and its
  numbers are reported, never tuned on.
- **The development scorer refuses any row of the sealed block.** It raises if it reads a fold from
  2026-07 or a valid time on or after 2026-07-01, so the 14-day tails of fold 2026-06's late origins
  are dropped from every counted reading.

## The data

**Every input the folds need is on disk, so the data extension needs CPU time and no fetch.** The
extension writes only under this experiment's data folder and never edits another experiment's
files.

- **Readings of series 27 and 28:** experiment 740's arm R grid (experiment 607's observed-power
  cache with series 28 negated) runs to 2026-11-06 14:00 UTC. The cleaned power table holds both
  series to 2026-12-05 02:00 UTC, and its values equal experiment 740's grid on every shared
  half-hour, series 28 included, so the table now carries series 28's corrected sign. The
  extended grid keeps experiment 740's grid to 2026-11-06 14:00 unchanged and appends the cleaned
  table's readings after it, without negating them. Readings after 2026-11-30 serve only the
  hidden-power gate of the ship fold and are never scored.
- **ENS summaries:** experiment 751's cache holds the 00:00 UTC runs from 2020-10-15 to 2026-10-31,
  with the 2024-01-03 run missing. The extension summarises the 30 November 2026 runs and the 4 runs
  from 2026-12-01 to 2026-12-04 from the production ENS archive at the two GSP cells, with
  experiment 751's code, after a known-answer check that rebuilds the October 2026 runs and matches
  experiment 633's stored summaries to 1e-4.
- **Training matrices, test matrices, and the thermal-lag and solar-gain tables** are extended to
  the new runs, and the rows already stored are kept byte for byte.
- **CAMS hourly irradiance at the two GSPs** ends at 2026-11-01 00:00 UTC. November 2026 is filled
  from experiment 751's 15-minute CAMS (2026-07-01 to 2026-12-01), as the mean of the four
  quarter-hours ending at each hour. On 2026-07-01 to 2026-10-31, that mean matches the hourly
  file to within 2.6e-5 W/m2 on average (5,904 hours, checked while planning), and the data build
  repeats the check as a gate. RZ reads none of the CAMS values in its columns.
- **Stage-1 pre-training matrices** (experiment 564's ERA5 and CAMS pseudo-runs) end at valid time
  2026-07-31, so every fold from 2026-08, the ship fold included, pre-trains on data that ends at
  2026-07-31. Experiment 750's arm R had the same limit, and the extension leaves these matrices
  unchanged.
- **`substation_zero` flags:** the cleaned power table holds 882 half-hours of series 28 and 10 of
  series 27 (2019-12-25 to 2025-09-18, none after). From 2024-01-01 they are 855 and 1, and from
  2022-11-01, the earliest training row of fold 2024-11, they are 856 and 2. The scorer drops
  flagged rows through the cleaned truth and prints the count
  dropped per fold and series.

## Contrasts, rules, and verdict

**C1 decides the verdict, and C2 to C4 decide whether RG and RZ are recommended.** The front
matter states each contrast, the interval, the verdict map, and the ship rules in full. Series
27's contrasts for RL and RZ, the lead bands, and the per-fold contrasts are reported and not
counted.

**The intervals should be about 0.11 to 0.33 points wide on each side.** Experiment 751's contrasts
between two training recipes had month-block standard errors of 0.07 to 0.21 points on 8 months;
on 20 months the same spread of month effects gives about 0.045 to 0.13, and the paired C1 should
sit at the lower end. Experiment 755's paired arms, which shared stage-1 networks, reached
half-widths of about 0.05 points.

**The verdict map has three rows, in this order:**

1. **Stopped, no verdict:** a stop rule below fired.
2. **Supported, refuted, or inconclusive:** read on C1 as the front matter states.
3. **Port decision:** RL, RG, and RZ each follow their own rule, and the sealed block can veto any
   port. A supported C1 with an opposite sign on the sealed block keeps the verdict and sets
   `production_status` to `not-for-production`.

**A t quantile on 19 degrees of freedom is printed beside every counted interval, as a sensitivity
reading.** The counted interval uses the normal quantile, as experiment 756 did; the t interval is
about 10% wider (2.759 against 2.498) and decides nothing.

## Stop rules and gates

- **Reproduction gate:** arm R's seeds 0 to 9 at folds 2026-05 to 2026-10 must match experiment
  750's stored forecasts at all 13 levels, with a largest absolute difference of at most 1e-3 of
  capacity per fold and seed. A failure stops the experiment before RL, RG, or RZ is fitted.
- **Hidden-power gate:** at fold 2024-11 (all four arms, seed 0) and at the ship fold (R and RL,
  seed 0), every reading from the cut-off on is set to missing before training, and the forecasts
  must equal the arm's real forecasts within 1e-5 of capacity. The ship fold is compared on the
  origins of 2026-12-01 to 2026-12-04. A difference between 1e-5 and 1e-3 triggers a determinism
  control: the real run is repeated once, and the gate passes only if the hidden run's difference
  is at most twice the repeat's. A failure stops the experiment with no verdict.
- **Climatology rule:** stop with no verdict if any arm's 10-seed average scores a higher CRPS than
  the climatology over all development rows of either series. An arm that scores more than 2 points
  worse than arm R on any single development fold triggers an audit, not a stop.
- **GPU budget:** stop and ask the manager at 9.0 (raised once to 10.6, see the departures) GPU-
  process-hours, summed from the phase time log
  after every GPU phase.

## Checks the write-up will report

- The scored rows per fold and series, and the `substation_zero` rows dropped from each.
- Series 28's sign check on the truth, which catches a flipped sign. The truth mean of every fold's
  730-day training window must be positive, the pooled mean of the scored windows over the counted
  development folds must be positive, and no fold's scored mean may be below -20 points of
  capacity. Each fold's scored mean is reported and is not gated, because a solar-heavy month is
  legitimately negative.
- Arm R's monthly mean error of the median at series 28 from 2024-10 to 2025-06, across the step of
  about 72 MW in Bicker Fen's PV_Live capacity in 2025-Q1.
- RL's forecasts at folds 2026-05 to 2026-10 against experiment 751's stored R3L forecasts, as a
  report-only reproduction reading, and arm R's difference from experiment 750 at fold 2026-04,
  where the early-stopping rows differ (see the departures).
- The origin-time test of experiment 740 on every arm: each ENS run used was issued by the native
  origin, each power lag is at least 3.5 hours old, and each expected-weather run was issued by the
  lag time.
- The CAMS columns: the share of finite raw values in every fold's training and test rows of arm R,
  and the byte equality of RZ's B1 scale with arm R's.
- The median minus the mean forecast per series, the error of the median beside every CRPS
  contrast, and which audit triggers fired.
- Arm R's CRPS on the 25 folds beside experiment 750's on its 12 folds, as a description of how the
  error changes with more folds.

## Development verdict

Development verdict (committed before the sealed block is scored): **inconclusive**. No counted
contrast has a 98.75% interval that excludes zero, and arm RL is therefore not recommended for the
ship candidate. The numbers below are CRPS differences (arm minus arm R) in points of capacity over
the 20 development folds, from `scores/verdict.json`.

- **C1, RL minus R at series 28:** -0.148, interval -0.342 to +0.047.
- **C2, RG minus R at series 28:** -0.065, interval -0.189 to +0.060.
- **C3, RG minus R at series 27:** -0.040, interval -0.262 to +0.182.
- **C4, RZ minus R at series 28:** -0.020, interval -0.081 to +0.041. The upper bound is below
  +0.12, so arm RZ is non-inferior.
- **Absolute CRPS of arm R:** 11.681 at series 28 and 11.949 at series 27. Month-by-half-hour
  climatology scores 13.571 and 12.617, so no arm is worse than the climatology.
- **Gates:** the reproduction gate against experiment 750 passed (worst difference 4.3e-5 of
  capacity), and every hidden-power gate passed.

## Departures from the research plan

- **Series 28's sign gate is not a positive mean in every fold's scored window.** The plan said the
  truth mean must be positive in every window. Before any score was read, fold 2025-05 failed it at
  -7.4 points of capacity, with a positive training-window mean. The sign-corrected series' monthly
  means over the development window run from -20.6 points (2026-04) to +25.8, and 2025-11 and
  2025-12 are negative, so a per-fold gate fails on a correct sign. The gate is now the three
  conditions under "Checks the write-up will report". The pooled mean of series 28's readings from
  2024-11 to 2026-06 is +2.7 points, and the pooled mean of the scored forecast rows is about +2.1,
  so a flipped sign gives a pooled mean near -2 and fails the pooled condition. All 25 training-
  window means are positive (+1.9 to +7.1 points). The per-fold floor of -20 points guards only
  against a gross error, and the lowest development fold (2026-05) sits at -17.0 points.
- **The reproduction gate reads folds 2026-05 to 2026-10, not folds from 2026-04.** At fold 2026-04
  the 730-day window starts on 2024-04-01. The long cache adds rows from the runs of 2024-03-25 to
  2024-03-31 with valid times after that date, and the 84-day cycle (anchored at 2024-04-01) marks
  those runs as held-out weeks, so fold 2026-04's early-stopping rows differ from experiment
  750's. Fold 2026-04's difference is reported and decides nothing.
- **The extended power grid is not negated.** The cleaned power table now equals experiment 740's
  negated grid at series 28, so the plan's "rebuild the cache from the live store" step would have
  flipped series 28's sign a second time if it had copied experiment 740's build.
- **The power grid keeps experiment 740's readings of 2019-09 to 2019-12** (8,269 half-hours across
  the two series) that the cleaned table now drops as `initial_analogue_noise`. Only stage 1 reads
  those months, and keeping them keeps arm R equal to experiment 750's on the gated folds.
- **The training matrices keep experiment 633's gap at 2025-07-01.** Experiment 633's stored rows
  hold no row with an origin before 2025-07-01 and a valid time after it (5,055 rows at D1 and
  5,042 at D6 are missing). Arm R in experiments 750 and 751 trained without them, so the gap is
  kept and disclosed.
- **Stage 1 of every fold from 2026-08 ends on 2026-07-31, not 2026-10-31.** The plan's data table
  says the ERA5 stage-1 table runs to 2026-10-31. The ERA5 features do, but the pre-training
  matrices that stage 1 reads end on 2026-07-31.
- **The climatology stop rule reads all development rows per series, not each fold.** In experiment
  750, arm R's 10-seed average scored worse than the climatology at series 27 on folds 2026-01
  (+0.07 points) and 2026-02 (+0.79), and at series 28 on fold 2026-10 (+2.86). The plan's per-fold
  rule would therefore stop the experiment on arm R alone, so the per-fold reading becomes an audit
  trigger.
- **The hidden-power gate has a determinism control.** The plan's tolerance of 1e-5 of capacity is
  stricter than experiment 740's gate of 1e-3, and two GPU runs need not agree to 1e-5. Experiment
  751's gates differed by 1.6e-6, so the control is expected not to be needed.
- **The development rows stop at valid time 2026-07-01,** so the 14-day tails of fold 2026-06's late
  origins, which reach into the sealed block, are dropped from the counted readings.
- **The plan calls the short ENS cache experiment 607's; it is experiment 633's,** whose summaries
  and training matrices start with the 2024-04-01 run. The conclusion is unchanged: folds 2025-11
  to 2026-03 of experiment 750 trained stages 2 and 3 on 14 to 23 months of ENS.
- **The CAMS file ends on 2026-12-01 00:00, so the ship fold's last three origins (2026-12-02 to
  2026-12-04) have no previous-day CAMS values.** Arm R and arm RL read those two columns as missing,
  and the scaling step replaces a missing value with the column mean. Arm RZ is unaffected. The
  ship fold is not scored, so the choice changes no counted number.
- **The weather demand frames of the folds without a stored frame are built from this experiment's
  own ENS summaries,** and the stored frames of experiment 669 are used where they exist.
- **The GPU stop line is 10.6 GPU-process-hours, not 9.0.** Arm R cost 0.09 GPU-process-hours per fold
  (2.3 for 26 fits), against the plan's 1.6, and the projection for the four arms reached about 10.5.
  The manager raised the line once, before any score was read, so that the series 27 group of arm
  RG runs on all 25 folds and contrast C3 stays a fair contrast. The line is not raised again. The
  two lines `GPU_STOP_H` in `gpu.sh` and `e00760_common.py` are the only edits to a reviewed script
  after the smoke run besides the report fix, and the review markers were rewritten after that edit.
- **A verdict is defined for the experiment,** read on C1 alone, because the plan names four
  contrasts and three rules but no experiment-level verdict.

## Earlier advice this plan follows or departs from

- **Followed:** retest the longer ENS history before adopting it, on more folds with paired arms
  that share stage 1 (experiment 751, C4 and power); average 10 seeds and use the 10-seed arm as the
  control (experiment 750); plan paired arms with a paired seed jackknife (experiment 755); expect
  month-block noise larger than seed noise at the GSPs (experiment 756); compare pre-training gains
  only at equal ENS window length, which RL minus R does, because both share stage 1 (experiment
  707, C2); report the window-edge excess of the median (experiment 753); measure the bias of the
  median by the share of readings below it (experiment 748); feed the two CAMS columns as zeros
  when serving, which RZ extends to training (experiment 740).
- **Departed from:** experiment 751 advised splitting the longer-history contrast by season and
  pre-registering it. C1 is counted over all months, and the winter (November to February) and
  summer (May to August) readings of C1 are reported as uncounted readings, because four counted
  contrasts already set the Bonferroni level of 98.75%.

## Standing practices

- **Followed:** monthly refits; cleaned data everywhere (`substation_zero` flags, counts per fold);
  every fitted network and its loss history saved in the data folder; stored predictions reused
  (experiment 750's forecasts for the gate, its folds' scores for comparison); origin-time inputs
  shown by a test; tails, cold winter nights, and quantile coverage; example forecasts (a winter
  and a summer day-ahead forecast and one full 14-day forecast per arm and series); training and
  validation losses for one fold and seed per arm; streamed scoring with a stated peak; a per-phase
  time log; a "fits starting" line to the manager; review-marker gates on every phase; a code
  review and a smoke test before the first fit; a draft pull request.
- **Not applicable:** the D15 and D18 cut (both series are GSPs); the few-fold screen (the plan's
  question is the 25-fold result, and a fit costs about 22 seconds of GPU time); load-shift
  scenarios; the synthetic world gallery (nothing is simulated); the avoidable-curtailment cost
  (the GSP network forecasts no generator); anonymisation of generators (series 27 and 28 are
  substations).

## Compute, memory, and disk

- **GPU:** about 6.5 GPU-process-hours planned (R 1.6, RL 1.0, RG 2.4, RZ 1.6, including the ship
  fold, the readouts, and the hidden-power gates), one GPU process at a time, with a stop line of
  9.0. Experiment 750 spent 0.72 GPU-process-hours on 120 three-stage chains, about 0.006 per
  chain, and arm R here has 260 chains.
- **CPU:** about 1.5 hours on cores 0 to 7 for the data extension, with one BLAS thread and one
  Polars thread per process.
- **Memory:** each fit under a 16 GB cap (experiment 740's fits peaked at 3.2 GB of RAM and 475 MB of
  GPU memory). The scorer streams one fold at a time and holds about 40,000 rows per series with 13
  levels for 10 seeds of 4 arms and arm R; its expected peak is about 2 GB, run under an 8 GB cap,
  and the measured peak is recorded.
- **Disk:** about 5 GB expected under `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/`,
  with a cap of 10 GB: 1.3 GB of inputs, 2.1 GB of 13-level forecasts, 0.4 GB of arm R's 11-level
  forecasts, 0.3 GB of networks and loss histories, and 0.6 GB of scores. The assembled forecast
  variants that experiment 669's `assemble` writes (about 1.6 MB per fold, seed, and variant) are
  deleted after each readout check. The data disk had 116 GB free on 2026-12-05.

## Method

**This section describes the planned design; the write-up replaces it with what ran.**

- **Architecture:** experiment 740's arm R, unchanged in every arm: the 37 weather, sun-position,
  calendar, and lead columns of the ENS summaries, the lag encoder with day and week power lags at
  least 3.5 hours old, the expected-weather table at each lag time, the 13 B1 thermal-lag and
  solar-gain columns, monthly offset knots, and a mixture-density output read out at NGED's 13
  delivery levels from a 09:00 UTC native origin and relabelled to the 12:00 UTC contract origin.
  RG has one network per GSP with a one-entry series embedding.
- **Training regime:** stage 1 on ERA5 and CAMS pseudo-runs from 2019-09 to the cut-off (ending at
  2026-07-31 at the latest); stage 2 on ENS rows of the 730 days before the cut-off (RL: from
  2021-10-01); stage 3 on the 730-day rows with a 90-day half-life; seeds 0 to 9; 25 monthly folds
  2024-11 to 2026-11 plus the ship fold at 2026-12-01 for R and RL.
- **Measurement:** described in the front matter and in "Contrasts, rules, and verdict" above;
  baselines are the climatology and the manual heuristic, refitted for all 25 folds on the window
  that the fold's network trains on.

## Files

**This section lists the planned files; the write-up replaces it with the files that ran.**

- **Code:** `ml-experiments/00760-gsp-extended-folds-arm-r-family/`: `e00760_common.py` (constants,
  paths, review gates), `e00760_data.py` (the data extension), `e00760_fit.py` (fits and readouts
  of the four arms), `e00760_gate.py` (the reproduction gate), `e00760_baselines.py`,
  `e00760_score.py`, `e00760_stats.py`, `e00760_report.py`, `e00760_sealed.py`,
  `e00760_figures.py`, `gpu.sh`, and `run_phases.sh`, with the tests `test_e00760_guards.py` and
  `test_e00760_stats.py`.
- **Reused code:** experiment 740's scripts and their import closure, experiment 751's input,
  scaler, and statistics code, and experiment 707's ENS summary code.
- **Data read:** experiment 751's inputs and 15-minute CAMS, experiment 750's stored forecasts,
  experiment 740's arm R power grid, experiment 633's summaries, experiment 564's pre-training
  matrices, the cleaned power table, and the production ENS archive.
- **Data written (private):** `data/ml-experiments/00760-gsp-extended-folds-arm-r-family/`:
  `inputs/`, `arm_R/`, `arm_RL/`, `arm_RG/`, `arm_RZ/`, `baselines/`, `scores/`, `checks/`,
  `reviews/`, and `logs/`.
