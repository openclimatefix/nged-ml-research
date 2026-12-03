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
  Anything else, not simple. (1) It stores 20 pre-trained networks, 20 step-2 networks, and 20
  fine-tuned networks (2 arms, 5 folds, 2 seeds each), 2 more fine-tunes for a production bundle,
  and the stored forecasts, and it rebuilds the pre-training, fine-tuning, and test matrices per
  arm; (2) one design is defensible for the network, because the question fixes it, but the
  post-change period needs an arbitrary cut-off and extended weather inputs, and the comparison
  with negating the sign at serving is a second design; (3) it spans the import closure of
  experiment 669, whose callers cannot be named without searching; (4) it touches no serving path
  and no degradation rule; (5) it changes no contract. One Sonnet plan review, one Opus plan review
  (done), one Sonnet code review before the first fit, one smoke test, one Sonnet review of the
  write-up, one Sonnet prose review, and an audit if a trigger fires.
hypothesis: >-
  Retraining the lag-enabled demand network on the repaired sign of series 28 (Bicker Fen 132kV,
  the grid supply point labelled D1) forecasts series 28 better than the maintainer's cheaper
  alternative, which keeps the network trained on the wrong sign and negates series 28's lags on
  input and its quantiles on output at serving (arm N). The forecasts of series 27 (Walpole 132kV,
  D6) change only by the effect of the shared weights.
prediction: >-
  Written before any fit. R beats W on series 28 in fold P (C1) and in folds E (C2); both are
  sanity checks, because the network treats a flipped sign symmetrically. The verdict-carrying
  prediction is C5, R minus N on series 28 in fold P: the interval lies inside the equivalence
  margin that experiment 669's seed-pair differences set (a sign flip at serving does as well as
  retraining), because the network's targets and lags are z-scored per series and its quantile
  levels and loss are symmetric. Against sign-adjusted W, R differs by less than the same kind of
  margin in folds E (C4a), for the same reason. On series 27, R and W differ by less than the
  margin (C3a, C3b). No prediction is made about the median bias of D1. Each prediction can fail.
decision_rule: >-
  The threshold for adopting the retraining is zero, because the repaired tables exist and
  retraining is a scheduled step that costs production nothing extra. The verdict comes from the
  final scoring (origins 2026-11-25 to 2026-12-16, truth read on 2026-12-17) and carries C5 and
  C4a, a Bonferroni family of 2 (level 1 minus 0.05 over 2). Supported if C5 excludes zero in R's
  favour and each per-seed pair (R seed 0 minus N seed 0, R seed 1 minus N seed 1) excludes zero in
  the same direction; equivalent (a sign flip at serving does as well as retraining) if the C5
  interval lies inside the margin derived from experiment 669's seed pairs; refuted if C5 excludes
  zero in N's favour; inconclusive otherwise. C4a is reported as its own finding with the same
  equivalence reading. C1 and C2 are sanity checks, C3a and C3b are descriptive, and the seed-noise
  reference lies outside the family. Every margin and gate tolerance is computed before any fit, by
  the committed script `e00740_margins.py`, from experiment 669's own seed 0 against seed 1
  forecasts, per series and per fold. The gate for arm W is that its gap to experiment 669's stored
  forecasts is no larger than experiment 669's seed-pair gap. The interim read (origins 2026-11-25
  to 2026-12-02) is labelled interim and decides nothing. The bundle in phase B is exported only if
  C1 does not favour W and arm R beats climatology and the manual heuristic on both fold sets
  (the interim read suffices).
benchmark: >-
  Arm N (the network trained on the wrong sign, with the sign negated at serving), arm W, the
  sign-adjusted W, month by half-hour climatology, and the production manual heuristic. Reference
  for the reproduction gate: experiment 669's stored GSP forecasts for the 4 earlier folds.
row_set_id: e740_gsp_post_change_and_four_669_folds
metric: >-
  CRPS in points of effective capacity (D6 384.3 MW, D1 170.9 MW), as 2 times the mean pinball
  loss over NGED's 13 delivery quantile levels, the normalised MAE of the median (percent of
  capacity) and the MAE and mean error of the median in MW, q05 to q95 coverage, and q01, q05, q95,
  and q99 coverage and pinball, by series, arm, fold set, and lead band. Experiment 669's 11
  research levels are read out too, for the reproduction gate only.
date: 2026-12-03
---

*Status: planned. No fit has run, and no result exists yet.*

**This experiment asks whether retraining the forecast networks for the 2 grid supply points
(GSPs) beats a cheaper fix, now that the sign of one series is repaired.** NGED's files stored the
power of series 28 (Bicker Fen 132kV S STN, a GSP, labelled D1) with the wrong sign before the
half-hour stamped 2026-11-25 08:30 UTC, as [experiment
739](../00739-sign-flip-audit-of-nged-metered-series/result.md) found. The neural network of the
[one-year backtest (experiment
669)](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) was
trained on that wrong sign. Production [PR 1731 (Negate series 28's power before 2026-11-25 08:30
UTC at ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731) and PR 1732
correct the sign at ingestion, and the workstation's power tables were rebuilt on 2026-12-03.

**We will train the same network on both signs and compare three ways of forecasting series 28.**
Arm R trains on the repaired tables. Arm W trains on the same tables with series 28 negated again
before the change, so W reproduces the old training data. Arm N takes W's networks and negates
series 28's lag readings on input and its quantiles on output, which is the cheap fix that needs no
retraining. Both networks forecast series 27 (Walpole 132kV S STN, D6) and series 28 together, as
experiment 669 did. We score them on days after the change (fold P) and on 4 earlier months, one per
season (folds E), against month-by-half-hour climatology and the production manual heuristic.
**Results are pending, because the GPU is unavailable until the maintainer restarts the workstation
after a driver update.**

**The contrasts of R with W are large by construction, so the verdict rests on R against N.** The
network z-scores each series' targets and lags and uses symmetric quantile levels and a symmetric
loss, so it treats a flipped sign symmetrically. In folds E, CRPS is unchanged when forecast and
truth are both negated, so sign-adjusted W scored against the repaired truth equals W scored against
the old truth. The informative contrasts are C5 (does retraining beat negating at serving?), C4a (does
training on the right sign improve skill beyond the sign?), the absolute skill of R against
climatology and the manual heuristic, and the median bias of D1.

## Planned figures

- **Series 28 over the post-change days.** The observed power, and the day-ahead median and q05 to
  q95 band of R, W, and N, with the change instant marked.
- **One full 14-day forecast per arm** from one earlier fold, against what happened, with the
  bands widening over the 14 days.
- **CRPS by lead band** for each series, for R, W, N, sign-adjusted W, climatology, and the manual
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
- **The margins and the reproduction gate**, from `e00740_margins.py`, and arm W against experiment
  669's stored quantiles.
- **The isolation asserts**: R and W state files have different hashes, and D1's `target_mean` has
  opposite signs in the two arms.
- **The seed-noise reference**: seed 0 against seed 1 of arm R, per series.
- **The purge phase** and the effective last training target before 2026-11-25, and an assert that no
  training target index is at or after the cut.
- **The flag check**: series 28's `drop_reason` flags do not depend on the sign, and the number of
  dropped half-hours per fold.
- **The equality test**: arm W's series 28, rebuilt by negation, equals the old raw table on every
  key.
- **The truth check**: the scorer reads truth only from the rebuilt cleaned table, and pre-change D1
  truth has a positive mean.
- **The origin-time test**: every ECMWF ENS run used was issued at or before the native origin, and
  every lag reading is at or before the origin minus 3.5 hours.
- **The CAMS-zero check**: arm R rescored on folds E with the two previous-day CAMS columns as zeros.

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
  thermal-lag and solar-gain columns come from experiments 437 and 622 and read the ENS analysis
  proxy; 2 of them read the previous UTC day's CAMS irradiance, which the Copernicus Atmosphere
  Monitoring Service (CAMS) publishes at midnight UTC.
- **The encoders, mixer, and output.** A lag encoder takes 83 inputs (3 lag columns, the two
  32-wide expected-weather and expected-datetime embeddings, and the embeddings of the series and
  the lag), and a mixer takes 145 inputs. The loss is the mixture negative log-likelihood, so
  quantiles are read off the mixture by bisection at any levels and sorted. The expected-weather
  table of the lag encoder holds the weather and calendar columns of the freshest run issued at or
  before the lag's own time, so it holds no power. No width factor, spread column, signal column,
  synthetic load shift, or prevailing head is used.
- **Quantile levels.** Every arm reads out NGED's 13 delivery levels (0.01, 0.02, 0.05, 0.10, 0.20,
  0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99), which the production `PowerForecast` stores
  ([PR 1709, Store PowerForecast as 13 quantile
  columns](https://github.com/openclimatefix/nged-substation-forecast/pull/1709)). The headline CRPS
  is 2 times the mean pinball loss over those 13 levels, divided by capacity, times 100. Experiment
  669's 11 research levels are also read out, for the reproduction gate against experiment 669 only.
- **Origin.** The network runs at its own 09:00 UTC origin (the 00Z run plus 9 hours), and the
  output is relabelled to 12:00 UTC. Every input read at 09:00 was available at 12:00.
- **Arm W differs only in the sign of series 28 before 2026-11-25 08:30 UTC.** Arm R takes every
  power input from the rebuilt cleaned table: pre-training targets, step-2 and fine-tune targets,
  lags, and test rows. Arm W takes the same inputs from the same table, with series 28 negated
  before the change. A test checks that the negated values equal the old raw table (kept at
  `/mnt/data/nged-substation-forecast/rebuild-2026-12-03/power_time_series.delta`) on every key.
- **Arm N (fold P only) is W's fitted networks with the sign flipped at serving.** Series 28's lag
  readings that were stored before the change are used as the network expects, and the repaired
  post-change lag readings are negated on input. Series 28's output quantiles are negated and
  re-sorted. No fit is needed.
- **Sign-adjusted W** negates W's series-28 quantiles and re-sorts them, with the lags untouched.
  The negation is clean in folds E and approximate in fold P, where W's lags are partly correctly
  signed.

### Training regime

- **Data facts that the plan rests on, checked on 2026-12-03.** Both rebuilt tables hold series 27
  and 28 to 2026-12-03 08:00 UTC. At or after 2026-11-25 08:30 there are 384 half-hourly readings
  per series (8 days), identical in both tables. Before the change, series 27 is identical in
  both tables (126,173 readings), and series 28's 124,711 readings are exactly the negation of the
  rebuilt values (1,107 of them are zero, so equal too). The two arms therefore differ only in the
  sign of series 28 before the change.
- **Schedule.** The same three steps as experiment 669: pre-training on ERA5 and CAMS pseudo-runs,
  a step 2 with a fresh mixer of seed 12345 and frozen encoders, and a fine-tune with a 90-day
  half-life. The fine-tune uses the 730 days before the cut-off, with targets ending 3.5 hours
  before it, a 3-day embargo, and 30% lag dropout (15% of those days mask only the day lag).
  Pre-training and step 2 run per fold and per seed, so the experiment runs 20 pre-trainings, 20
  step-2 runs, and 20 fine-tunes. The pre-training rows keep experiment 564's end of valid time
  2026-07-31, as experiment 669's August to October folds did, rebuilt per arm with series 28's sign
  per arm. The pre-training is not extended to the cut-off, because ERA5 arrives about 5 days late.
- **Folds P and E.** Fold P is one refit per arm with the training cut-off at 2026-11-25 08:30 UTC.
  Interim reading: origins labelled 12:00 UTC on 2026-11-25 to 2026-12-02 (8 origins), scored
  against truth to 2026-12-03 08:00. Final scoring: origins 2026-11-25 to 2026-12-16, scored against
  truth read on 2026-12-17 from the rebuilt cleaned table and the ENS runs to that date, with the
  fold P fits unchanged. Folds E are 4 of experiment 669's monthly folds, one per season: 2025-11,
  2026-01, 2026-04, and 2026-06, each refit on the first of the month with daily origins at 12:00
  and a 14-day horizon. The fits are 2 arms, 5 folds, and 2 seeds (0 and 1), and the seeds are
  averaged quantile by quantile and sorted. The 4 folds E are the standing practice's four-season
  screen.
- **Departures from the skill.** Fold P scores valid times after 2026-07-01, which the skill keeps
  for a finalist, because the repair exists only after that date and the one-year backtest already
  scored those months. The 2026-06 fold's 14-day horizon also runs into July 2026, past 2026-07-01.
  The skill's no-calendar-memorisation control is not applicable, because both arms share experiment
  669's recipe and calendar columns, and the question is the sign, not the calendar.
- **Hiding the future.** Experiment 669's `E00669_HIDE` takes its cut from `month_start` and
  replaces `build_test` and `window_frame` with `None`, so it cannot be reused at 08:30. Each arm
  holds two clean power arrays: a hidden one (NaN from the cut) for training, step 2, pre-training
  statistics, and z-score statistics, and the full one for test lags, which legitimately read
  post-cut power at least 3.5 hours old. An assert shows that no training target index is at or
  after the cut, and the hidden-run gate is rerun at the 08:30 cut.
- **Per-arm isolation.** Each arm exports its own `E00669_ROOT` before any import, because
  `e00669_common.py` reads it at import. Otherwise the shared work folder, the pre-trained, step-2,
  model, and statistics files keyed only by month and seed (skipped when present), the `raw_test`
  files (the test-row script skips existing files and asserts 365 origins), and the `prep418.RAW_DIR`
  symlinks to experiment 564's `raw_pretrain` would be shared between arms. Asserts show that the R
  and W state files have different hashes and that D1's `target_mean` has opposite signs in the two
  arms.
- **Per-arm caches.** The observed-power grid, which holds `power` and the `power_lag_*` columns,
  is rebuilt per arm to the end of the truth, and `GRID_END` moves to match. Every cache path that
  `e00669_fold.install` points at experiment 633's shared folders (`SUMMARY_DIR`, `RAW_DIR`,
  `W560`, `TRAILING_DIR`), and the cache of `e00560_data.raw_table`, is redirected per arm into this
  experiment's data folder, because `raw_table` silently loads an existing cache of the wrong
  length. The expected-weather tables hold weather and calendar columns only, so both arms share
  them once they are rebuilt.
- **Off-month cut-off.** Experiment 669's code assumes month strings in `month_start`, `month_stop`,
  and `prep.refit_of` (in `e00510_common.py`). Its fit script asserts that the months are a subset
  of its 12 months, and its assemble step asserts a day count per month and 702 rows per origin. The
  wrapper replaces all of them for fold P. The `build_fold` filters work with a datetime cut-off at
  08:30. `purge_masks` cycles from the first run day, so the plan prints the purge phase and the
  effective last training target before 2026-11-25, and the page reports them.
- **Cleaning.** Both arms take the drop flags from the rebuilt cleaned table's `drop_reason` (live
  cleaning), not from experiment 398's snapshot. The only `drop_reason` values seen are
  `initial_analogue_noise` and `substation_zero`. The plan checks each cleaning rule for sign
  dependence, and asserts that the flags agree between a run on arm R's power and a run on arm W's
  power. The page reports the number of dropped half-hours per fold. The D15 and D18 cut does not
  apply, because both are Primaries.
- **Inputs extended for fold P only.** ENS node summaries for runs 2026-11-01 to 2026-12-16 are
  built by experiment 633's `e00633_frames.py` and `e00633_nodes.py summaries`, and written to this
  experiment's folder. The `trailing437_nodes` tables are rebuilt to the end of the truth. ERA5 is
  not extended, because the pre-training ends 2026-07-31 and the thermal-lag columns read the ENS
  analysis proxy and the previous day's CAMS; the plan checks that no other input reads ERA5 past
  2026-10-31. CAMS irradiance at the 4 nodes from 2026-11-01 to 2026-12-16 is fetched for the 2
  thermal-lag columns that read the previous UTC day's CAMS, following the `data-download` and
  `data-validation` skills. If the CAMS-zero check passes (below), the bundle uses zeros and fold P
  could run without the fetch, but the fetch stays in the plan for the scoring with real CAMS. If
  the fetch fails, the pre-registered fallback is zeros in both arms in fold P only, as
  experiments [703](../00703-cams-free-inference-for-the-primaries-candidate/result.md) and
  [704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md) did for the
  Primaries, labelled a departure.
- **Origin-time weather.** A test asserts that every ENS run used was issued at or before the native
  origin, and that every lag reading is at or before the origin minus 3.5 hours. At the first
  origins of fold P, the day lag and the week lag read days before the change, so their sign in arm
  W is wrong. The page says so beside the fold P results.
- **CAMS-free inference check.** Arm R is rescored on folds E, prediction only, with the two
  previous-day CAMS columns fed as zeros, as experiment 704 did for the Primaries (production stores
  no CAMS). Pre-registered: if the CRPS difference lies inside the margin that `e00740_margins.py`
  derives, the production bundle uses zeros.
- **Compute.** The estimate is at most 3.3 GPU-process-hours, for 20 pre-trainings, 20 step-2 runs,
  and 20 fine-tunes (experiment 669 spent about 2 for 48 fine-tunes across two groups, with
  pre-training shared across folds), plus about 0.3 for phase B, with a stop line at 4. The ENS,
  CAMS, and trailing-table extension adds CPU-hours, which the time log records and the plan
  estimates after the smoke test. One GPU process uses 1 to 4 cores. Every run is inside a
  memory-capped `systemd-run` scope, with the cap set from the smoke test's measured peak. A "fits
  starting" line goes to the manager, and a per-phase time log records each job's device, start, and
  end.
- **Standing practices followed.** Monthly refits; cleaned data; every fitted model's state file and
  loss history saved in `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`;
  stored forecasts of experiment 669 reused as the reference; a four-fold screen; the tails; a
  draft pull request; origin-time inputs with a test. Not applicable: the avoidable-curtailment cost
  (experiment 669 reports none for GSPs, and this page computes none) and the synthetic world
  gallery (nothing is simulated). Load-shift reporting applies only if NGED's event log holds GSP
  events inside the scored windows. The plan checks that by filtering the log to series 27 and 28
  and to the 5 windows, and reports the four-scenario scores only if events are found.

### Measurement

- **Truth and rows.** Truth for every arm is the rebuilt cleaned table, the physical truth. The
  scorer reads truth only from that table, replacing the old-sign `observed.parquet` of experiment
  607 that the raw test rows' `y` (`e00669_testrows.py`) and `e00669_score.observed` read. An assert
  shows that pre-change D1 truth has a positive mean. Folds E score the whole month of each fold's
  origins, at all 14 days of leads. Fold P scores every valid time with an observed reading. In the
  interim read the data end at 2026-12-03 08:00, so the origin blocks are unequal in size (about 40
  to 376 rows each), five origins (2026-11-25 to 2026-11-29) reach the 3 to 8 day band, and fold P
  weights short leads more than folds E do. The page states the origin count per lead band.
- **Metrics.** Per series, arm, and fold set: CRPS over the 13 delivery levels (above), the
  normalised MAE of the median, the MAE and the mean error of the median in MW, q05 to q95 coverage,
  and q01, q05, q95, and q99 coverage and pinball loss. Lead bands are days 0 to 1, 1 to 3, and 3 to
  8 for fold P, and days 0 to 1, 1 to 3, 3 to 7, 7 to 10, and 10 to 14 for folds E. Every table
  gives the scored rows (origin times valid time), the distinct held-out readings, and the origin
  days behind each score. Cold winter nights are reported for the 2026-01 fold. The median bias of
  R, W, N, and sign-adjusted W is reported descriptively.
- **Baselines.** Beside every arm sit the month-by-half-hour climatology from
  `baseline_forecasters.climatology.ClimatologyForecaster` and the production
  `ManualHeuristicForecaster`, both trained on each fold's training window of the rebuilt table and
  repeated once per seed.
- **Margins and the reproduction gate.** Experiment 669's stored GSP forecasts
  (`data/ml-experiments/00669-*/work/gsp/seed_preds/K_LG35_B1/*_s{0,1}.parquet`, a fraction of
  capacity) differ between seed 0 and seed 1 by a median absolute quantile difference of about 3.4
  points of capacity on D1 and 3.8 on D6 on the 4 folds E, and single-seed CRPS differences reach
  0.30 to 0.42 points per month on D1. A fixed tolerance such as 0.3 or 0.5 points is therefore
  smaller than the training noise. The committed script `e00740_margins.py` computes, before any fit
  and per series and per fold, the quantile and CRPS gaps between experiment 669's two seeds. The
  gate is that arm W's gap to experiment 669 (the median absolute quantile difference on the 11
  research levels, and the CRPS of both against the old-sign truth) is no larger than that seed-pair
  gap. The equivalence margins of C3, C4a, and C5, and the CAMS-zero margin, are derived from the
  same script. The scoring code reads experiment 669's Parquet files directly, because
  `experiment_store.read_predictions` raises on a different `row_set_id`. The page does not quote W
  numbers until the gate is checked or the gap is explained. Two known differences are the live flag
  file and the extended observed-power grid.
- **Planned contrasts.** A paired bootstrap through `experiment_store.losses_for_bootstrap` and
  `studies.bootstrap.bootstrap_difference_at_level` resamples whole calendar months from the `month`
  column, so the scoring code overwrites that column with the origin day and the blocks become
  origin days. The Bonferroni family holds the 2 verdict-carrying contrasts, C5 and C4a. Each is
  also reported on the MAE of the median, for audit trigger 3, and each per-seed pair (R seed 0
  minus the comparator's seed 0, R seed 1 minus the comparator's seed 1) must exclude zero in the
  same direction, which meets the skill's "interval over repeated seeds" rule.
    - **C5 (verdict).** R minus N, CRPS, series 28, fold P (final scoring).
    - **C4a (finding).** R minus sign-adjusted W, series 28, folds E. C4b is the same in fold P and
      is descriptive.
    - **C1 (sanity check).** R minus W, series 28, fold P.
    - **C2 (sanity check).** R minus W, series 28, folds E.
    - **C3a and C3b (descriptive).** R minus W, series 27, in P and in E, read against the
      seed-noise reference and the seed-derived margin. The weights are shared, so series 27 can
      move. Audit trigger 5 fires only if C3 exceeds both its half-width and the seed-noise
      difference.
    - **Seed-noise reference (outside the family).** Seed 0 against seed 1 of arm R, per series,
      because the two-seed average keeps training noise out of the other intervals.
- **Statistical caveat.** Fold P rests on origin days in one spell of late-November to mid-December
  weather. The origin blocks are unequal in size and share that weather, so the percentile bootstrap
  may under-cover, and fold P cannot speak for other seasons. Folds E rest on four month-folds.
- **Scoring memory.** Scoring streams one fold and one seed at a time. A fold of 31 origins holds
  31 x 672 leads x 2 series x 13 quantiles x 4 bytes, about 2.2 MB, so the scoring peak is far below
  the fitting peak. The fitting peak is measured in the smoke test and sets the cap.
- **Earlier advice followed.** Report a climatology row beside every contrast (experiment 10);
  refit monthly (experiments 17 and 34); keep the 3-day embargo, frozen encoders, and the P5
  recipe (experiment 574); keep the lag-enabled network at the GSPs (experiments 619, 622, and
  633); report coverage and the one-sided misses by month (experiments 619, 669, and 683); test
  with several seeds (experiments 703 and 704). The plan departs from none, apart from the
  departures listed above.

## Phase B: production bundle

**Phase B follows the scoring and changes no scored result.** It runs only if C1 does not favour W
and arm R beats climatology and the manual heuristic on both fold sets (the interim read suffices).
It refits arm R's recipe at the 2026-12-01 monthly cut-off with 2 seeds, and exports the networks
in the bundle format 2 of [experiment
727](../00727-step-5-bundle-format-2-re-export/result.md), following [experiment
705](../00705-production-export-bundle-for-the-primaries-step-5-network/result.md): weights as one
`.npz` per seed, the standardisers, the ordered input columns, the offset knots, a configuration
with the 13 delivery levels, a `model_release` field in the manifest, golden fixtures of every raw
and standardised input and every output at 5 origins, and a reference check that reproduces the
outputs with numpy, polars, and scipy only. A new exporter is needed, because this network has
3.5-hour lags, 14 thermal-lag and solar-gain columns, the knot column, and a series embedding. Fold
P's fit stands as the bundle's held-out evidence, with 6 days less data than the bundle's fit.
Nothing is pushed to nged-substation-forecast.

**The bundle cannot fix three production gaps.** The network runs at a native 09:00 UTC origin that
is relabelled 12:00. Its 3.5-hour lags need power no older than 3.5 hours at run time. No rule exists
for a late ECMWF run.

## Order of work

**Each phase starts only when its review marker exists, and the phases script checks the marker.**

1. A fresh Sonnet agent reviews the code before the first fit (leakage, the fit stopping at the
   cut-off, the arm-W equality test, the isolation asserts, the scoring, and a match with the recipe
   that experiment 669's code copies). Findings are triaged and fixed.
2. `e00740_margins.py` runs on experiment 669's stored forecasts and its output is committed.
3. A smoke test of one epoch per arm, on the real device and real files, with every output in
   `.claude/scratch/`, followed by every later stage on validation rows only.
4. The input build: per-arm power grids, the W construction and its equality test, the ENS, CAMS,
   and trailing-table extension with the `data-validation` checks.
5. The fits, after the maintainer restarts the workstation, then the interim read.
6. The final scoring on 2026-12-17, the CAMS-zero check, a results review, a write-up review against
   the printed report, a prose review, and an audit if a trigger fires.
7. Phase B, if its gate passes.

## Files

- **Finishing pull request.** The pull request that adds the write-up also updates the series-28
  entry of `docs/ml-experiments/data-processing.md`: the tables are rebuilt, so the negation step
  can be dropped for tables read after 2026-12-03, and caches built before that date still carry
  the old sign.
- **`ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/e00740_margins.py`** (planned):
  computes the seed-noise margins and gate tolerances from experiment 669's seed pairs, before any
  fit.
- **`e00740_inputs.py`** (planned): builds the per-arm power grids, constructs arm W and tests it
  against the old raw table, and extends the ENS and CAMS inputs.
- **`e00740_fit.py`** (planned): wraps experiment 669's `e00669_fit.py` and `e00669_fold.py` for the
  two arms and fold P, with the arbitrary cut-off, the two clean arrays, and the per-arm roots.
- **`e00740_baselines.py`, `e00740_score.py`, `e00740_report.py`, `e00740_figures.py`, and
  `run_all.sh`** (planned): the baselines, the scoring (arms R, W, N, and sign-adjusted W) and
  contrasts, the printed report, the figures, and the phases script.
- **`e00740_bundle.py` and `reference_check.py`** (planned): the phase B exporter and its
  numpy, polars, and scipy reference check.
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
  the margins, the checks, and the phase B bundle.
