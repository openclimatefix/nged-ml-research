---
id: "00740"
slug: gsp-retrain-after-series-28-sign-repair
title: >-
  Does retraining the lag-enabled demand network at the 2 grid supply points improve the forecasts
  now that the sign of series 28 (Bicker Fen) is repaired?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores 20 pre-trained networks, 20 step-2 networks, and 20 fine-tuned
  networks (2 arms, 5 folds, 2 seeds each), and the stored forecasts, and it rebuilds the pre-training,
  fine-tuning, and test matrices per arm; (2) one design is defensible, because the question fixes
  the network (the one that final-models.md names for the grid supply points), but the post-change
  period needs an arbitrary cut-off, extended weather inputs, and a new live-flag read, so the
  inputs are a second design question; (3) it spans the import closure of experiment 669, whose
  callers cannot be named without searching; (4) it touches no serving path and no degradation
  rule; (5) it changes no contract. One Sonnet plan review, one Sonnet code review before the first
  fit, one smoke test, one Sonnet review of the write-up, one Sonnet prose review, and an audit if
  a trigger fires.
hypothesis: >-
  Training the lag-enabled demand network on the repaired sign of series 28 (Bicker Fen 132kV, the
  grid supply point labelled D1) improves its forecasts of series 28, because a network trained on
  the wrong sign forecasts the mirror image of the true flow. The forecasts of series 27 (Walpole
  132kV, D6) change only by the effect of the shared weights.
prediction: >-
  Written before any fit. The repaired arm R beats the wrongly signed arm W on series 28 in the
  post-change fold P (C1), because a network trained on the mirror image forecasts the mirror
  image; the size is not predicted, because W's lags are correctly signed after the change and may
  pull W part of the way. R scored against the repaired truth also beats W by a large margin in the
  earlier folds E (C2), which is a sanity check and not a finding. Against W with its series-28
  quantiles negated and re-sorted ("sign-adjusted W"), R differs by less than 0.5 CRPS points in E
  (C4a), because the repair changes the sign and not the skill. On series 27, R and W differ by
  less than 0.3 points (C3a, C3b), a descriptive check read against the seed-noise reference. No
  prediction is made about the median bias of D1; the bias of R, W, and sign-adjusted W is reported
  descriptively. Each prediction can fail.
decision_rule: >-
  The threshold for adopting the retraining is zero, because the repaired tables exist and
  retraining is a scheduled step that costs production nothing extra. Verdict map, written before
  the run: supported if the interval of C1 excludes zero in R's favour; refuted if it excludes zero
  in W's favour; inconclusive otherwise. C2 is a pre-registered sanity check: scoring W against
  repaired truth makes C2 large by construction (series 28 has a mean of +23.7 MW and a standard
  deviation of 67.5 MW against a capacity of 170.9 MW). C4a is a separate finding: its interval
  inside plus or minus 0.5 CRPS points reads as "no difference beyond the sign", and an interval
  outside that band reads as a difference in skill. Each contrast uses a paired bootstrap that
  resamples origin days as blocks, at the level that a Bonferroni correction over the 6 contrasts
  sets. With 8 blocks in fold P, C1 can exclude zero only if nearly every origin day favours R.
  Gate for arm W: the median absolute difference between W's quantiles and experiment 669's stored
  quantiles on the same rows is at most 0.5 points of capacity per series and fold, and the CRPS of
  both against the old-sign truth agrees within 0.3 points, before any W number is quoted. Audit
  trigger 5 fires if C3a or C3b exceeds both its interval's half-width and the seed-noise
  difference.
benchmark: >-
  Arm W (the same network trained on the wrongly signed series 28), the sign-adjusted W, month by
  half-hour climatology, and the production manual heuristic. Reference for the reproduction gate:
  experiment 669's stored GSP forecasts for the 4 earlier folds.
row_set_id: e740_gsp_post_change_and_four_669_folds
metric: >-
  CRPS in points of effective capacity (D6 384.3 MW, D1 170.9 MW), the normalised MAE of the median
  (percent of capacity) and the MAE and mean error of the median in MW, q05 to q95 coverage, and q01,
  q05, q95, and q99 coverage and pinball, by series, arm, fold set, and lead band.
date: 2026-12-03
---

*Status: planned. No fit has run, and no result exists yet.*

**This experiment asks whether retraining the forecast networks for the 2 grid supply points
(GSPs) improves their forecasts now that the sign of one series is repaired.** NGED's files stored
the power of series 28 (Bicker Fen 132kV S STN, a GSP, labelled D1) with the wrong sign before the
half-hour stamped 2026-11-25 08:30 UTC, as [experiment
739](../00739-sign-flip-audit-of-nged-metered-series/result.md) found. The neural network of the
[one-year backtest (experiment
669)](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) was
trained on that wrong sign. Production [PR 1731 (Negate series 28's power before 2026-11-25 08:30
UTC at ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731) and PR 1732
correct the sign at ingestion, and the workstation's power tables were rebuilt on 2026-12-03.

**We will train the same network twice and score both on the same rows.** Arm R trains on the
repaired tables. Arm W trains on the same tables with series 28 negated again before the change, so
W reproduces the old training data exactly. Both arms forecast series 27 (Walpole 132kV S STN, D6)
and series 28 together, as experiment 669 did. We score them on 8 days after the change (fold P)
and on 4 earlier months, one per season (folds E), against month-by-half-hour climatology and the
production manual heuristic. **Results are pending, because the GPU is unavailable until the
maintainer restarts the workstation after a driver update.**

**The contrast of R with W over the earlier folds is large by construction, so the informative
parts are elsewhere.** W is scored against the repaired truth, and W forecasts the mirror image of
that truth, so C2 is only a sanity check. The experiment can still show how well R forecasts the 8
post-change days compared with the climatology and the manual heuristic (C1), whether R beats W
with its sign corrected afterwards (C4a), how far series 27 moves, and how the median bias of D1
differs between R, W, and sign-adjusted W.

## Planned figures

- **Series 28 over the post-change week.** The observed power, and R's and W's day-ahead median and
  q05 to q95 band, with the change instant marked.
- **One full 14-day forecast per arm** from one earlier fold, against what happened, with the
  bands widening over the 14 days.
- **CRPS by lead band** for each series, for R, W, sign-adjusted W, climatology, and the manual
  heuristic.
- **Training and validation loss against epoch** for one fold and one seed per arm, with the epoch
  of the stored model marked.

Series 27 and 28 are substations, not generators, so the anonymisation rule does not restrict these
figures.

## Checks

*Planned, with results to follow.*

- **The median forecast minus the mean forecast**, per series and arm.
- **The error of the median beside every CRPS contrast**, for audit trigger 3.
- **Which audit triggers fired**, and how each finding was triaged.
- **The reproduction gate** for arm W against experiment 669's stored quantiles.
- **The seed-noise reference**: seed 0 against seed 1 of arm R, per series.
- **The purge phase** and the effective last training target before 2026-11-25.
- **The flag check**: series 28's `drop_reason` flags do not depend on the sign, and the number of
  dropped half-hours per fold.
- **The equality test**: arm W's series 28, rebuilt by negation, equals the old raw table on every
  key.
- **The origin-time test**: every ECMWF ENS run used was issued at or before the native origin, and
  every lag reading is at or before the origin minus 3.5 hours.

## Method

### Architecture

- **The network is the lag-enabled mixture-density neural network of [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) for
  the GSP group.** We chose it because [final models](../final-models.md#demand-at-the-bsps-and-gsps)
  names it as the GSP model of the one-year backtest, and no newer page supersedes it. Series 27 and
  28 are pooled in one network, whose weights are shared except for the series embedding (2
  entries) and the output offset.
- **The 37 lag-free columns.** The mean and standard deviation over the 51 members of the 7 weather
  variables of the ECMWF ensemble (ENS) at the series' H3 resolution-5 cell (14 columns), 21
  calendar columns (the cosine of the solar zenith angle, the sine and cosine of the azimuth, the
  sine and cosine of the local hour at periods of 24 and 12 hours, a one-hot day of week, a COVID
  flag, three Christmas columns, and three bank-holiday columns), and 2 lead columns (the lead in
  hours over 336, and its square root).
- **The 8 lag columns, with a lag cap of 3.5 hours.** For each of the day lag and the week lag: the
  power over capacity as a z-score clipped at plus or minus 5, a missing flag, and an age code (the
  lag's age in hours at the target time over 336), plus the grid indices of the two lag times. A
  missing lag reads as value 0, flag 1, and the age code of the longest lead. The newest power read
  is the 05:30 reading on the origin day.
- **The knot position and the 14 thermal-lag and solar-gain columns.** One column places the valid
  time among the monthly knots of the output offset (months since 2019-09-01, fractional). The 14
  thermal-lag and solar-gain columns come from the trailing-437 tables of experiments 437 and 622;
  2 of them read the previous UTC day's CAMS irradiance, which the Copernicus Atmosphere
  Monitoring Service (CAMS) publishes at midnight UTC.
- **The encoders, mixer, and output.** A lag encoder takes 83 inputs (3 lag columns, the two
  32-wide expected-weather and expected-datetime embeddings, and the embeddings of the series and
  the lag), and a mixer takes 145 inputs. The output is a mixture density with 11 quantiles found by
  bisection and sorted. The expected-weather table of the lag encoder holds the weather and calendar
  columns of the freshest run issued at or before the lag's own time. No width factor, spread
  column, signal column, synthetic load shift, or prevailing head is used.
- **Origin.** The network runs at its own 09:00 UTC origin (the 00Z run plus 9 hours), and the
  output is relabelled to 12:00 UTC. Every input read at 09:00 was available at 12:00.
- **Arm W differs only in the sign of series 28 before 2026-11-25 08:30 UTC.** Arm R takes every
  power input from the rebuilt cleaned table: pre-training targets, step-2 and fine-tune targets,
  lags, the lag encoder's expected-weather tables, test rows, and scoring truth. Arm W takes the
  same inputs from the same table, with series 28 negated before the change. A test checks that the
  negated values equal the old raw table (kept at
  `/mnt/data/nged-substation-forecast/rebuild-2026-12-03/power_time_series.delta`) on every key.

### Training regime

- **Data facts that the plan rests on, checked on 2026-12-03.** Both rebuilt tables hold series 27
  and 28 to 2026-12-03 08:00 UTC. At or after 2026-11-25 08:30 there are 384 half-hourly readings
  per series (8 days), identical in both tables. Before the change, series 27 is identical in
  both tables (126,173 readings), and series 28's 124,711 readings are exactly the negation of the
  rebuilt values (1,107 of them are zero, so equal too). The two arms therefore differ only in the
  sign of series 28 before the change.
- **The post-change period is short.** Fold P rests on about 8 origin days and up to 384 readings
  per series. Every table reports the exact row counts.
- **Schedule.** The same three steps as experiment 669: pre-training on ERA5 and CAMS pseudo-runs,
  a step 2 with a fresh mixer of seed 12345 and frozen encoders, and a fine-tune with a 90-day
  half-life. The fine-tune uses the 730 days before the cut-off, with targets ending 3.5 hours
  before it, a 3-day embargo, and 30% lag dropout (15% of those days mask only the day lag).
  Pre-training and step 2 run per fold and per seed (one state file per month and seed), so the
  experiment runs 20 pre-trainings, 20 step-2 runs, and 20 fine-tunes. Everything is rebuilt per
  arm in this experiment's own data folder, and no earlier experiment's folder is overwritten.
- **Folds P and E.** Fold P is one refit per arm with the training cut-off at 2026-11-25 08:30
  UTC, all power at or after it hidden from training as `E00669_HIDE=1` does (the test lags
  legitimately read post-cut-off power, so the hiding applies to training only, and the hidden-run
  gate is rerun at the 08:30 cut-off), and origins labelled 12:00 UTC on
  2026-11-25 to 2026-12-02 (8 origins). Folds E are 4 of experiment 669's monthly folds, one per
  season, all before 2026-07-01: 2025-11, 2026-01, 2026-04, and 2026-06, each refit on the first
  of the month with daily origins at 12:00 and a 14-day horizon. The fits are 2 arms, 5 folds, and
  2 seeds (0 and 1). The seeds are
  averaged quantile by quantile and sorted. Fold P is also the screen: the 4 folds E are the
  standing practice's four-season screen.
- **A departure from the skill.** Fold P scores valid times after 2026-07-01, which the skill keeps
  for a finalist. The question cannot be answered otherwise, because the repair exists only after
  that date, and the one-year backtest already scored those months.
- **Cleaning.** Both arms take the drop flags from the rebuilt cleaned table's `drop_reason` (live
  cleaning), not from experiment 398's snapshot. The only `drop_reason` values seen are
  `initial_analogue_noise` and `substation_zero`. The plan checks each cleaning rule for sign
  dependence, and asserts that the flags agree between a run on arm R's power and a run on arm W's
  power. The page reports the number of dropped half-hours per fold. The D15 and D18 cut does not
  apply, because both are Primaries.
- **Off-month cut-off.** Experiment 669's code assumes month strings in `month_start`, `month_stop`,
  and `prep.refit_of` (in `e00510_common.py`), and in the asserts of its fold and assemble steps.
  The wrapper replaces them for fold P. The `build_fold` filters work with a datetime cut-off at
  08:30. `purge_masks` cycles from the first run day, so the plan prints the purge phase and the
  effective last training target before 2026-11-25, and the page reports them.
- **Inputs extended for fold P only.** ENS node summaries for runs 2026-11-01 to 2026-12-02 are
  built by experiment 633's `e00633_frames.py` and `e00633_nodes.py summaries`, and written to this
  experiment's folder. ERA5 features, which end 2026-10-31 23:00, are extended to at least
  2026-11-25 08:30 for the pre-training rows, the pseudo-run expected-weather table, and the
  thermal-lag tables. The `trailing437_nodes` tables are rebuilt to 2026-12-03. CAMS irradiance at
  the 4 nodes from 2026-11-01 to 2026-12-02 is fetched for the 2 thermal-lag columns that read the
  previous UTC day's CAMS. The fetch is small and follows the `data-download` and
  `data-validation` skills. If CAMS cannot be fetched, the pre-registered fallback is to fill those
  2 columns as the CAMS-free inference of experiments
  [703](../00703-cams-free-inference-for-the-primaries-candidate/result.md) and
  [704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md) does, in both
  arms and in fold P only. That evidence covers Primaries only, so the page would label the
  fallback as a departure.
- **Per-arm caches.** The observed-power grid, which holds `power` and the `power_lag_*` columns,
  is rebuilt per arm to 2026-12-03 08:00, and `GRID_END` moves to match. Every cache path that
  `e00669_fold.install` points at experiment 633's shared folders (`SUMMARY_DIR`, `RAW_DIR`,
  `W560`, `TRAILING_DIR`), and the cache of `e00560_data.raw_table`, is redirected per arm into this
  experiment's data folder, because `raw_table` silently loads an existing cache of the wrong
  length. The expected-weather tables hold weather and calendar columns only, not power, so both
  arms share them once they are rebuilt.
- **Origin-time weather.** A test asserts that every ENS run used was issued at or before the native
  origin, and that every lag reading is at or before the origin minus 3.5 hours. At the first
  origins of fold P, the day lag and the week lag read days before the change. Their sign in arm W
  is wrong, and the page says so beside the fold P results.
- **Compute.** The estimate is at most 3 GPU-process-hours, for 20 pre-trainings, 20 step-2 runs,
  and 20 fine-tunes (experiment 669 spent about 2 for 48 fine-tunes across two groups, with
  pre-training shared across folds), with a stop line at 4. The ENS, ERA5, and CAMS extension adds
  CPU-hours, which the time log records and the plan estimates after the smoke test.
  One GPU process uses 1 to 4 cores. Every run
  is inside a memory-capped `systemd-run` scope, with the cap set from the smoke test's measured
  peak. A "fits starting" line goes to the manager, and a per-phase time log records each job's
  device, start, and end.
- **Standing practices followed.** Monthly refits; cleaned data; every fitted model's state file and
  loss history saved in `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`;
  stored forecasts of experiment 669 reused as the reference; a four-fold screen; the tails; a
  draft pull request; origin-time inputs with a test. Not applicable: the avoidable-curtailment cost
  (experiment 669 reports none for GSPs, and this page computes none) and the synthetic world
  gallery (nothing is simulated). Load-shift reporting applies only if NGED's event log holds GSP
  events inside the scored windows. The plan checks that by filtering the log to series 27 and 28
  and to the 5 windows, and reports the four-scenario scores only if events are found.

### Measurement

- **Truth and rows.** Truth for both arms is the rebuilt cleaned table, the physical truth. Fold P
  scores every valid time up to 2026-12-03 08:00 with an observed reading. The data end at 08:00,
  so fold P holds about 376 distinct readings per series and roughly 1,650 scored rows per series,
  and only the 2026-11-25 origin reaches the 3 to 8 day band. The page states the origin count per
  lead band, and that fold P weights short leads more than folds E do. Folds E score the whole
  month of each fold's origins, at all 14 days of leads.
- **Metrics.** Per series, arm, and fold set: CRPS (2 times the mean pinball loss over the 11
  quantiles, divided by effective capacity, times 100), the normalised MAE of the median, the MAE
  and the mean error of the median in MW, q05 to q95 coverage, and q01, q05, q95, and q99 coverage
  and pinball loss. Lead bands are days 0 to 1, 1 to 3, and 3 to 8 for fold P, and days 0 to 1, 1 to
  3, 3 to 7, 7 to 10, and 10 to 14 for folds E. Every table gives the scored rows (origin times valid
  time), the distinct held-out readings, and the origin days behind each score. Cold winter nights
  are reported for the 2026-01 fold.
- **Baselines.** Beside every arm sit the month-by-half-hour climatology from
  `baseline_forecasters.climatology.ClimatologyForecaster` and the production
  `ManualHeuristicForecaster`, both trained on each fold's training window of the rebuilt table and
  repeated once per seed.
- **Reproduction gate.** Arm W on folds E is compared directly with experiment 669's stored GSP
  quantiles on the same rows, by the median absolute quantile difference per series, and by the
  CRPS of both scored against the old-sign truth. The tolerances are in the decision rule. The
  scoring code reads experiment 669's Parquet files directly, because
  `experiment_store.read_predictions` raises on a different `row_set_id`. The page does not quote W
  numbers until the gate is checked or the gap is explained. Two known differences are the live
  flag file and the extended observed-power grid.
- **Planned contrasts.** A paired bootstrap through `experiment_store.losses_for_bootstrap` and
  `studies.bootstrap.bootstrap_difference_at_level` uses a Bonferroni correction over 6 contrasts
  (level 1 minus 0.05 over 6). The bootstrap resamples whole calendar months from the `month`
  column, so the scoring code overwrites that column with the origin day and the blocks become
  origin days. Each contrast is also reported on the MAE of the median, for audit trigger 3.
    - **C1 (headline).** R minus W, CRPS, series 28, fold P.
    - **C2 (sanity check).** R minus W, series 28, folds E.
    - **C3a and C3b (descriptive).** R minus W, series 27, in P and in E. The weights are shared, so
      series 27 can move. The reading is against the seed-noise reference, with an interval inside
      plus or minus 0.3 points read as no difference.
    - **C4a and C4b.** R minus sign-adjusted W, series 28, in E and in P. Sign-adjusted W negates W's
      series-28 quantiles and re-sorts them. The negation is clean in E and approximate in P, where
      W's lags are partly correctly signed. C4a is reported as its own finding.
    - **Seed-noise reference (outside the Bonferroni family).** Seed 0 against seed 1 of arm R, per
      series, because the two-seed average keeps training noise out of the other intervals.
  The median bias (mean error of the median, in MW) of R, W, and sign-adjusted W is reported
  descriptively.
- **Statistical caveat.** Fold P rests on 8 origin days in one week of late November, so its
  intervals are wide and it cannot speak for other seasons. At the Bonferroni level, C1 can exclude
  zero only if nearly every one of the 8 days favours R. Folds E rest on four month-folds.
- **Scoring memory.** Scoring streams one fold and one seed at a time. A fold of 31 origins holds
  31 x 672 leads x 2 series x 11 quantiles x 4 bytes, about 1.8 MB, so the scoring peak is far below
  the fitting peak. The fitting peak is measured in the smoke test and sets the cap.
- **Earlier advice followed.** Report a climatology row beside every contrast (experiment 10);
  refit monthly (experiments 17 and 34); keep the 3-day embargo, frozen encoders, and the P5
  recipe (experiment 574); keep the lag-enabled network at the GSPs (experiments 619, 622, and
  633); report coverage and the one-sided misses by month (experiments 619, 669, and 683); test
  with several seeds, and with the series left out where a single series can drive a result
  (experiments 703 and 704). The plan departs from none, apart from the fold P departure above.

## Order of work

**Each phase starts only when its review marker exists, and the phases script checks the marker.**

1. A fresh Sonnet agent reviews the plan and the code before the first fit (leakage, the fit
   stopping at the cut-off, the arm-W equality test, the scoring, and a match with the recipe that
   experiment 669's code copies). Findings are triaged and fixed.
2. A smoke test of one epoch per arm, on the real device and real files, with every output in
   `.claude/scratch/`, followed by every later stage on validation rows only.
3. The input build: per-arm power grids, the W construction and its equality test, the ENS and
   CAMS extension with the `data-validation` checks.
4. The fits, after the maintainer restarts the workstation.
5. A results review, a write-up review against the printed report, a prose review, and an audit if
   a trigger fires.

## Files

- **Finishing pull request.** The pull request that adds the write-up also updates the series-28
  entry of `docs/ml-experiments/data-processing.md`: the tables are rebuilt, so the negation step
  can be dropped for tables read after 2026-12-03, and caches built before that date still carry
  the old sign.

- **`ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/e00740_inputs.py`** (planned):
  builds the per-arm power grids, constructs arm W and tests it against the old raw table, and
  extends the ENS and CAMS inputs.
- **`e00740_fit.py`** (planned): wraps experiment 669's `e00669_fit.py` and `e00669_fold.py` for the
  two arms and fold P. Experiment 669's fold code fixes the cut-off at 00:00 UTC on the first of a
  month, so the wrapper adds an arbitrary cut-off.
- **`e00740_baselines.py`, `e00740_score.py`, `e00740_report.py`, `e00740_figures.py`, and
  `run_all.sh`** (planned): the baselines, the scoring and contrasts, the printed report, the
  figures, and the phases script.
- **Read: `data/NGED/` Delta tables** under `$DATA_PATH_INTERNAL`: the rebuilt
  `power_time_series` and `cleaned_power_time_series`, and the old raw table at
  `/mnt/data/nged-substation-forecast/rebuild-2026-12-03/power_time_series.delta`.
- **Read: the ECMWF ENS archive** in `$DATA_PATH_INTERNAL/NWP`, and the cached inputs of experiments
  [633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md),
  [564](../00564-pooled-primary-bsp-gsp-m2-reduced/result.md),
  [607](../00607-bakeoff-extend-cached-inputs-to-2026-10-31/result.md), and
  [620](../00620-bakeoff-final-test-demand-networks-at-primaries/result.md), and the stored
  forecasts of experiment 669 (reference only).
- **Written: `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`**: the per-arm
  matrices, the extended inputs, the fitted state files and loss histories, the stored forecasts,
  and the checks.
