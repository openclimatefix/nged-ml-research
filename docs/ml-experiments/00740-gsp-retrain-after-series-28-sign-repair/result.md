---
id: "00740"
slug: gsp-retrain-after-series-28-sign-repair
title: >-
  Does training the lag-enabled demand network at the 2 grid supply points on series 28 with the
  right sign give better forecasts than training it with the wrong sign?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores 48 pre-trained networks, 48 step-2 networks, and 48
  fine-tuned networks (2 arms, 12 folds, 2 seeds each), the stored forecasts, and a production
  bundle, and it rebuilds the pre-training, fine-tuning, and test matrices per arm; (2) one design
  is defensible, because the question fixes the network and the folds; (3) it spans the import
  closure of experiment 669 (experiments 87, 397, 410, 418, 422, 428, 437, 448, 510, 511, 545, 558,
  559, 560, 562, 565, 568, 569, 572, 574, 591, 611, 622, and 633), whose callers cannot be named
  without searching; (4) it touches no
  serving path and no degradation rule; (5) it changes no contract. One Opus code review, one
  Sonnet review of the write-up, one Sonnet prose review, and an audit if a trigger fires.
hypothesis: >-
  The lag-enabled demand network, which is shared by the two grid supply points, forecasts both
  series 28 (Bicker Fen 132kV, D1) and series 27 (Walpole 132kV, D6) better when series 28 has the
  right sign in training than when it has the wrong sign, because with both series signed the same
  way the shared weights can learn behaviour common to both grid supply points, such as the
  response of demand and embedded solar output to the weather.
prediction: >-
  Written before any fit. Arm R has a lower CRPS than arm W on both series (C1 and C2 below zero).
  The mechanism is the shared weights. The lag statistics are pooled over both series, and the
  encoders and mixer are shared with only an additive per-series embedding, so in arm W they must
  learn D1's weather response with the opposite sign to D6's, and no weight symmetry maps W onto R.
  Parts of the network are sign-equivariant (the per-series z-scored targets, the per-series offset,
  the symmetric mixture loss, and the symmetric quantile levels), so the size of the gain is not
  predicted. The prediction can fail, and an equivalence result is the main alternative.
decision_rule: >-
  The threshold for adopting the retraining is zero, because the repaired tables exist and
  retraining costs production nothing extra. Verdict map, written before the run, for each of C1 (R
  minus W, CRPS, series 28, 12 folds) and C2 (the same for series 27): supported if the interval
  excludes zero in R's favour and each per-seed pair (R seed 0 minus W seed 0, R seed 1 minus W seed
  1) agrees in direction, which wins over equivalence because the threshold is zero; equivalent if
  the interval includes zero and lies inside the margin; refuted if the interval excludes zero in
  W's favour; inconclusive otherwise. The hypothesis is supported if C1 and C2 are both supported,
  and partly supported if only one is. The Bonferroni family holds C1 and C2 (level 1 minus 0.05
  over 2). The bootstrap uses the month blocks of `studies.bootstrap`, so there are 12 blocks, and
  it is fed per-seed losses so that resampling carries training noise. The margin is computed on
  the same metric and aggregation as C1 and C2, which is the 13-level CRPS over 12 folds: it is
  arm R's own seed 0 against seed 1 difference, fixed as a rule before the fits, although the number
  comes after them. The CAMS-zero check, which is prediction only, has its own rule: it passes if
  the upper bound of the paired interval over the 12 months, on the same networks, of CAMS-zero
  minus real-CAMS 13-level CRPS is at most 1% of arm R's mean 13-level CRPS for that series (the
  mean over both seeds), with no seed margin. The reproduction gate for
  arm W is that its stored forecasts match experiment 669's to a maximum absolute quantile
  difference of at most 1e-3 of capacity, per seed, on the 11 research levels, on all 12 folds;
  experiment 669's own seed-pair gap, computed by `e00740_margins.py` before any fit, sizes an
  explained miss only. The bundle of phase B is exported only if the reproduction gate passed, C1
  does not favour W, and arm R beats both climatology and the manual heuristic on both series (C1
  and C2) over the 12 folds.
benchmark: >-
  Arm W (the network trained on the wrong sign of series 28, a reproduction of experiment 669),
  month by half-hour climatology, and the production manual heuristic. Reference for the
  reproduction gate: experiment 669's stored GSP forecasts for the 12 folds.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (D6 384.3 MW, D1 170.9 MW), as 2 times the mean pinball
  loss over NGED's 13 delivery quantile levels, the normalised MAE of the median (percent of
  capacity) and the MAE and mean error of the median in MW, q05 to q95 coverage, and q01, q05, q95,
  and q99 coverage and pinball, by series, arm, lead band, and month. Experiment 669's 11 research
  levels are read out too, for the reproduction gate only.
date: 2026-12-03
---

*Status: planned. No fit has run, and no result exists yet.*

**This experiment asks whether training the forecast network for the 2 grid supply points (GSPs) on
the right sign of one series gives better forecasts than training it on the wrong sign.** NGED's
files stored the power of series 28 (Bicker Fen 132kV S STN, a GSP, labelled D1) with the wrong sign
before the half-hour stamped 2026-11-25 08:30 UTC, as [experiment
739](../00739-sign-flip-audit-of-nged-metered-series/result.md) found. The neural network of the
[one-year backtest (experiment
669)](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) was
trained on that wrong sign. Production [PR 1731 (Negate series 28's power before 2026-11-25 08:30
UTC at ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731) and PR 1732
correct the sign at ingestion, and the workstation's power tables were rebuilt on 2026-12-03.

**We will repeat experiment 669's year of forecasts twice, once with each sign of series 28.** In
arm R, series 28 has the right sign at every half-hour. In arm W, series 28 has the wrong sign at
every half-hour, which is the negation of arm R and equals NGED's old stored history, so arm W is a
reproduction of experiment 669. Series 27 (Walpole 132kV S STN, D6) is identical in both arms, and
the network forecasts both series together. Each arm refits on the first of each month from 2025-11
to 2026-10 and forecasts 14 days from a 12:00 UTC origin every day, and we compare the two arms on
the year, against month-by-half-hour climatology and the production manual heuristic. **Results are
pending, because the GPU is unavailable until the maintainer restarts the workstation after a driver
update.**

**The question is whether the network learns series 28 better with the right sign, not whether a
wrongly signed forecast is wrong.** Each arm is scored in its own sign convention. That is the same
as negating arm W's series-28 quantiles, re-sorting them, and scoring them against the right-signed
truth, because CRPS is unchanged when forecast and truth are both negated. A difference between the
arms can therefore come only from what the network learns, for example through the weights it shares
with series 27 and through the weather inputs. The hypothesis is that the right sign helps at both
grid supply points; equivalence is the main alternative.

## Planned figures

- **Series 28 and series 27 over one week** from a winter fold and a summer fold: the observed power
  and the day-ahead median and q05 to q95 band of each arm.
- **One full 14-day forecast per arm** from one fold, against what happened, with the bands widening
  over the 14 days.
- **CRPS by lead band and by month** for each series, for R, W, climatology, and the manual
  heuristic.
- **Training and validation loss against epoch** for one fold and one seed per arm, with the epoch of
  the stored model marked.

Series 27 and 28 are substations, not generators, so the anonymisation rule does not restrict these
figures.

## Checks

*Planned, with results to follow.*

- **The median forecast minus the mean forecast**, per series and arm.
- **The error of the median beside every CRPS contrast**, for audit trigger 3.
- **Which audit triggers fired**, and how each finding was triaged.
- **The margins and the reproduction gate**, from `e00740_margins.py`, and arm W against experiment
  669's stored forecasts on all 12 folds.
- **The isolation asserts**: a checks file per arm records `target_mean`, `target_std`, the lag
  statistics, and the B1 statistics (which live only in `mr.base` and `CTX["stats"]`). D1's
  `target_mean` has opposite signs in the two arms, and the 37-column standardiser is identical
  across arms. After the arms' power is installed, D1's `clean_stack()` row has a positive mean in
  arm R and a negative mean in arm W.
- **The lag statistics and clipping**: the pooled lag mean and standard deviation, and the share of
  D1's lags clipped at plus or minus 5, per arm per fold.
- **The equality test**: arm R's series 28 is the exact negation of experiment 607's grid, and
  equals the rebuilt cleaned table on every key where `drop_reason` is null.
- **The flag check**: experiment 398's flag file holds only `substation_zero` for these series (855
  flags at D1 and 1 at D6), which does not depend on the sign, and the number of dropped half-hours
  per fold.
- **The shared-cache check**: the hashes of the read-only shared weather caches are equal before
  and after the run, and no path under `SHARED` changes.
- **The leakage gate**: the `E00669_HIDE` run on one fold, and the origin-time test that every ENS
  run used was issued at or before the native origin and every lag reading is at or before the
  origin minus 3.5 hours.
- **The seed-noise reference**: seed 0 against seed 1 of arm R, per series.
- **The CAMS-zero check**: arm R rescored with the two previous-day CAMS columns as zeros.

## Method

### Architecture

- **The network is the lag-enabled mixture-density neural network of [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md) for
  the GSP group, unchanged.** We chose it because [final models](../final-models.md#demand-at-the-bsps-and-gsps)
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
  table of the lag encoder holds weather and calendar columns only, so it holds no power. No width
  factor, spread column, signal column, synthetic load shift, or prevailing head is used.
- **Quantile levels.** Every arm reads out NGED's 13 delivery levels (0.01, 0.02, 0.05, 0.10, 0.20,
  0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99), which the production `PowerForecast` stores
  ([PR 1709, Store PowerForecast as 13 quantile
  columns](https://github.com/openclimatefix/nged-substation-forecast/pull/1709)). The headline CRPS
  is 2 times the mean pinball loss over those 13 levels, divided by capacity, times 100. Experiment
  669's 11 research levels are also read out, for the reproduction gate against experiment 669 only.
- **Origin.** The network runs at its own 09:00 UTC origin (the 00Z run plus 9 hours), and the
  output is relabelled to 12:00 UTC. Every input read at 09:00 was available at 12:00.
- **The arms differ only in the sign of series 28.** Arm W takes experiment 607's observed-power
  grid as stored, which holds NGED's old wrongly signed history. Arm R takes the exact negation of
  series 28 in that grid. Experiment 607's grid holds 122,704 D1 readings and 125,117 D6 readings
  and ends 2026-11-06 14:00, and all of them predate 2026-11-25 08:30. Series 27 is identical in the
  two arms. Power enters the code only through `common.OBSERVED_PATH`, then
  `fd._series_and_arrays()` (cached per process), then `clean_stack`. `k633.redirect()`
  (`e00633_common.py`) resets `OBSERVED_PATH` to experiment 607's file on every call, and
  `e00669_fold.py`, `e00669_testrows.py`, and `e00669_score.py` all call it. The per-arm wrapper
  therefore patches `k633.redirect` (or `k633.E607`) for each arm before any import loads the
  arrays, and asserts after the install that D1's `clean_stack()` row has a positive mean in arm R
  and a negative mean in arm W.
- **Why the sign can matter to this network.** The lag statistics are not per series: `lag_stats`
  (`e00572_lags.py`) returns one mean and standard deviation per lag, pooled over both series. On
  experiment 607's history, arm W's pooled lag mean is 0.042 and standard deviation 0.430, against
  0.178 and 0.393 for arm R. The missing-lag code 0 (30% lag dropout) sits between D1 (-0.14) and
  D6 (+0.22) in arm W, and near both in arm R. D1's lag z-score runs from -3.1 to 3.8 in arm W and
  from -4.7 to 2.8 in arm R, so the plus or minus 5 clip differs. The encoders and mixer are shared,
  use GELU (which is not an odd function), and have only an additive per-series embedding
  (`e00591_model.py`), so in arm W they must learn D1's weather response with the opposite sign to
  D6's, and no weight symmetry maps arm W onto arm R. Four parts are sign-equivariant: the
  per-series z-scored targets (`e00428_data.py`), the per-series offset (`e00574_model.py`), the
  symmetric mixture loss, and the symmetric quantile levels. The pooled lag statistics, the shared
  weights, and the clip are the routes through which the hypothesis can hold. The page logs the lag
  statistics and the share of D1's lags clipped, per arm per fold.

### Training regime

- **Data facts that the plan rests on, checked on 2026-12-03.** The rebuilt table has 1,107 extra
  D1 rows and 156 extra D6 rows beyond experiment 607's grid, all zeros with a non-null
  `drop_reason`, and its time column is `time`, not `valid_time`. On the shared keys the values
  match exactly, with D1 negated. Before the change, series 27 is identical in the old raw table and
  the rebuilt tables, and series 28's 124,711 readings in the old raw table are exactly the negation
  of the rebuilt values.
- **Schedule.** The full recipe of experiment 669, unchanged: ERA5 and CAMS pre-training on
  pseudo-runs ending 2026-07-31, a step 2 with a fresh mixer of seed 12345 and frozen encoders, and
  a fine-tune with a 90-day half-life on the 730 days before the cut-off, with targets ending 3.5
  hours before it, a 3-day embargo, and 30% lag dropout (15% of those days mask only the day lag).
  Pre-training and step 2 run per fold and per seed, so the experiment runs 48 of each and 48
  fine-tunes. The pre-training rows need no per-arm rebuild of weather, because their targets come
  from the cleaned arrays (`e00448_run.py`) and the experiment 633 caches hold weather only. Those
  caches are shared read-only, and their hashes are asserted before and after the run.
- **Folds.** Experiment 669's 12 monthly folds, 2025-11 to 2026-10, each refit on the first of the
  month, with daily origins at 12:00 UTC and a 14-day horizon. The fits are 2 arms, 12 folds, and 2
  seeds (0 and 1), and the seeds are averaged quantile by quantile and sorted. No input extension is
  needed: the cached ENS summaries run to 2026-10-31 and the observed-power grid to 2026-11-10, both
  inside every fold.
- **Departure from the skill.** The folds from 2026-07 score valid times after 2026-07-01, which the
  skill keeps for a finalist. Experiment 669 scored those months too, and the arms must match its
  folds.
- **Per-arm isolation.** Each arm exports its own `E00669_ROOT` before any import, because
  `e00669_common.py` reads it at import. Otherwise the shared work folder, the pre-trained, step-2,
  model, and statistics files keyed only by month and seed (skipped when present), the `raw_test`
  files (the test-row script skips existing files and asserts 365 origins), and the `prep418.RAW_DIR`
  symlinks to experiment 564's `raw_pretrain` would be shared between arms. Every cache that holds
  power, and the cache of `e00560_data.raw_table`, is redirected per arm into this experiment's data
  folder, because `raw_table` silently loads an existing cache of the wrong length. The main check
  is the checks file of statistics (above), not a state-file hash, because any two GPU runs differ.
  `k.SHARED` ignores `E00669_ROOT`, so a per-arm scorer reads `ROOT/work/gsp/seed_preds`, and the
  plan never reuses `e00669_score` (which reads `k.SHARED/gsps.parquet`) or `e00669_export` without
  `--out` (which writes to `SHARED`). An assert shows that no path under `SHARED` changes.
- **Cleaning.** Both arms keep experiment 669's flag file (experiment 398), so arm W changes nothing
  from experiment 669's recipe. For series 27 and 28 the file holds only `substation_zero` flags (855
  at D1 and 1 at D6), which do not depend on the sign, and the plan checks that. The page reports the
  number of dropped half-hours per fold. The D15 and D18 cut does not apply, because both are
  Primaries.
- **Leakage guard.** The `E00669_HIDE=1` gate runs on one fold, as in experiment 669. A test asserts
  that every ENS run used was issued at or before the native origin, and that every lag reading is
  at or before the origin minus 3.5 hours.
- **CAMS-free inference check.** Arm R is rescored on the 12 folds, prediction only, with the two
  previous-day CAMS columns fed as zeros, as experiment 704 did for the Primaries (production stores
  no CAMS). Pre-registered: if the upper bound of the paired interval of the 13-level CRPS
  difference (CAMS-zero minus real CAMS) over the 12 months, on the same networks, is at most 1% of
  arm R's mean 13-level CRPS for that series (the mean over both seeds), the production bundle uses
  zeros. A CAMS-zero forecast that is significantly better also passes. The check uses no seed
  margin.
- **Compute.** The estimate is about 2 GPU-process-hours (experiment 669 spent about 2 for both
  groups and 12 folds), with a stop line at 4. One GPU process uses 1 to 4 cores. Every run is inside
  a memory-capped `systemd-run` scope, with the cap set from the smoke test's measured peak. A "fits
  starting" line goes to the manager, and a per-phase time log records each job's device, start, and
  end.
- **Guards and departures.** The code carries three cheap guards: a test that every attribute taken
  from an imported module exists, a failure record that stores the exception message and traceback,
  and a non-zero exit code for a failed chain that differs from the GPU-busy launcher's. The hash of
  every edited reviewed script is recorded, and a re-check limited to the diff precedes its next run.
  The smoke test runs every later stage on validation rows only. At the maintainer's request, Opus
  writes and reviews the code, where the skill's default is Sonnet.
- **Standing practices followed.** Monthly refits; cleaned data; every fitted model's state file and
  loss history saved in `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`;
  stored forecasts of experiment 669 reused as the reference; the tails; loss plots; forecast
  example plots; a draft pull request; origin-time inputs with a test. Not applicable: the
  avoidable-curtailment cost (experiment 669 reports none for GSPs, and this page computes none) and
  the synthetic world gallery (nothing is simulated). Load-shift reporting applies only if NGED's
  event log holds GSP events inside the year. The plan checks that by filtering the log to series 27
  and 28, and reports the four-scenario scores only if events are found.

### Measurement

- **Truth and rows.** Each arm is scored against truth in its own sign convention, which equals
  scoring arm W's negated and re-sorted series-28 quantiles against the right-signed truth. Arm W is
  scored on experiment 607's grid plus the flags of experiment 398, and arm R on its negation, so
  the rows are experiment 669's. The scorer reads no old-sign file other than that grid, and an
  assert shows that arm R's D1 truth has a positive mean. Predictions are stored as Parquet in the
  experiment's data folder, outside `experiment_store`, because `write_predictions` raises for valid
  times at or after 2026-07-01. The fit code reads out only the 11 levels of `common.LEVELS`, so the
  13 delivery levels are read out from the saved models in a separate pass. For the mean error and
  the one-sided tails, W's D1 values are negated (q01 swaps with q99) before the arms are compared.
  The expected scoring peak memory is below 1 GB: a month of 31 origins holds 31 x 672 leads x 2
  series x 13 quantiles x 4 bytes, about 2.2 MB per seed, and the scorer streams one fold and one
  seed at a time.
- **Metrics.** Per series (27 and 28 separately) and arm: CRPS over the 13 delivery levels, the
  normalised MAE of the median, the MAE and the mean error of the median in MW, q05 to q95 coverage,
  and q01, q05, q95, and q99 coverage and pinball loss, by lead band (days 0 to 1, 1 to 3, 3 to 7, 7
  to 10, and 10 to 14) and by month. Every table gives the scored rows (origin times valid time),
  the distinct held-out readings, and the origin days behind each score. Cold winter nights are
  reported from the winter folds.
- **Baselines.** Beside every arm sit the month-by-half-hour climatology from
  `baseline_forecasters.climatology.ClimatologyForecaster` and the production
  `ManualHeuristicForecaster`, both trained on each fold's training window and repeated once per
  seed. Arm W's baselines are in W's convention, so they equal arm R's after negation.
- **Margins and the reproduction gate.** Experiment 669's stored GSP forecasts
  (`data/ml-experiments/00669-*/work/gsp/seed_preds/K_LG35_B1/*_s{0,1}.parquet`, a fraction of
  capacity) differ between seed 0 and seed 1 by a median absolute quantile difference of about 3.4
  points of capacity on D1 and 3.8 on D6 on 4 of the folds, and single-seed CRPS differences reach
  0.30 to 0.42 points per month on D1, so a fixed tolerance of 0.3 or 0.5 points is smaller than
  the training noise. The equivalence margin is therefore a rule fixed before the fits: arm R's own
  seed 0 against seed 1 difference in 13-level CRPS, aggregated over the 12 folds as C1 and C2 are.
  The number is read after the fits. The committed script `e00740_margins.py` computes, before any
  fit, experiment 669's seed-pair gaps per series and per fold from its stored forecasts (11 levels,
  which is not the same metric, so they size only an explained gate miss). Experiment 669's own
  audit reproduced its 2026-03 GSP fold to 5e-6 of capacity, so the gate is strict: arm W matches
  experiment 669's stored forecasts to a maximum absolute quantile difference of at most 1e-3 of
  capacity, per seed, on the 11 levels, on all 12 folds. The scoring code reads experiment 669's
  Parquet files directly, because `experiment_store.read_predictions` raises on a different
  `row_set_id`. The page does not quote arm W numbers until the gate is checked or the gap is
  explained.
- **Planned contrasts.** A paired bootstrap through `experiment_store.losses_for_bootstrap` and
  `studies.bootstrap.bootstrap_difference_at_level` uses the default month blocks (12 blocks), a
  Bonferroni correction over 2 contrasts, and per-seed losses (R seed 0 paired with W seed 0, and R
  seed 1 with W seed 1), so that resampling carries training noise. Each is also reported on the
  MAE of the median, for audit
  trigger 3, and each per-seed pair must agree in direction.
    - **C1 (verdict).** R minus W, CRPS, series 28, 12 folds.
    - **C2 (verdict, with C1).** R minus W, CRPS, series 27, 12 folds. Series 27's own data are
      identical in both arms, so only the shared weights, the pooled lag statistics, and the clip
      differ.
    - **Seed-noise reference (outside the family).** Seed 0 against seed 1 of arm R, per series,
      because the two-seed average keeps training noise out of the other intervals.
- **Statistical caveat.** The 12 monthly blocks share one year, and the 2 series are 2 of the 4
  bulk and grid supply points, so the interval says nothing about other years or other grid supply
  points.
- **Earlier advice followed.** Report a climatology row beside every contrast (experiment 10);
  refit monthly (experiments 17 and 34); keep the 3-day embargo, frozen encoders, and the P5
  recipe (experiment 574); keep the lag-enabled network at the GSPs (experiments 619, 622, and
  633); report coverage and the one-sided misses by month (experiments 619, 669, and 683); test
  with several seeds (experiments 703 and 704). The plan departs from none, apart from the
  departure listed above.

## Phase B: production bundle

**Phase B follows the scoring and changes no scored result.** It runs only if the reproduction
gate passed, C1 does not favour W, and arm R beats both climatology and the manual heuristic on both
series (C1 and C2) over the 12 folds. The bundle is arm R's
2026-10 refit (cut-off 2026-10-01), which matches the Primaries bundle `bundles/drop/2026-10`, so no
new fit and no input extension are needed. It follows the bundle format 2 of [experiment
727](../00727-step-5-bundle-format-2-re-export/result.md) and [experiment
705](../00705-production-export-bundle-for-the-primaries-step-5-network/result.md): weights as one
`.npz` per seed, the standardisers, the ordered input columns, the offset knots, a configuration
with the 13 delivery levels, a `model_release` field in the manifest, golden fixtures of every raw
and standardised input and every output at 5 origins, and a reference check that reproduces the
outputs with numpy, polars, and scipy only. A new exporter is needed, because this network has
3.5-hour lags, 14 thermal-lag and solar-gain columns, the knot column, and a series embedding. A
prediction pass with arm R's root and sign captures the lag statistics and the `target_mean`, as
`e00705_capture.py` does, and the bundle carries the pooled lag statistics.
Nothing is pushed to nged-substation-forecast.

**The bundle cannot fix five production gaps.** The network runs at a native 09:00 UTC origin that
is relabelled 12:00. Its 3.5-hour lags need power no older than 3.5 hours at run time. No rule exists
for a late ECMWF run. The lag encoder needs expected-weather rows at the lag times. The 14
thermal-lag and solar-gain columns need day 1 of earlier 00Z runs at serve time.

## Order of work

**Each phase starts only when its review marker exists, and the phases script checks the marker.**

1. An Opus agent writes the code, and a separate Opus agent reviews it before the first fit
   (leakage, the isolation asserts, the equality test, the scoring, and a match with the recipe that
   experiment 669's code copies). Findings are triaged and fixed.
2. `e00740_margins.py` runs on experiment 669's stored forecasts and its output is committed.
3. A smoke test of one epoch per arm, on the real device and real files, with every output in
   `.claude/scratch/`, after the maintainer restarts the workstation.
4. The fits, then the scoring.
5. A results review, a write-up review against the printed report, a prose review, and an audit if a
   trigger fires.
6. Phase B, if its gate passes.
7. The finishing pull request also updates the series-28 entry of
   `docs/ml-experiments/data-processing.md`: the tables are rebuilt, so the negation step can be
   dropped for tables read after 2026-12-03, and caches built before that date still carry the old
   sign.

## Files

- **`ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/e00740_margins.py`** (planned):
  computes the seed-noise margins and gate tolerances from experiment 669's seed pairs, before any
  fit.
- **`e00740_inputs.py`** (planned): builds the per-arm power grid and runs the equality test.
- **`e00740_fit.py`** (planned): the per-arm wrapper over experiment 669's `e00669_fit.py` and
  `e00669_fold.py`, with the per-arm roots and redirected caches.
- **`e00740_baselines.py`, `e00740_score.py`, `e00740_report.py`, `e00740_figures.py`, and
  `run_all.sh`** (planned): the baselines, the scoring and contrasts, the printed report, the
  figures, and the phases script.
- **`e00740_bundle.py` and `reference_check.py`** (planned): the phase B exporter and its
  numpy, polars, and scipy reference check.
- **Read: `data/NGED/` Delta tables** under `$DATA_PATH_INTERNAL`: the rebuilt
  `cleaned_power_time_series`, for the equality test and the truth.
- **Read: the cached inputs of experiments**
  [633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md) (ENS summaries to
  2026-10-31),
  [564](../00564-pooled-primary-bsp-gsp-m2-reduced/result.md) (pre-training rows),
  [607](../00607-bakeoff-extend-cached-inputs-to-2026-10-31/result.md) (the observed-power grid to
  2026-11-10),
  [620](../00620-bakeoff-final-test-demand-networks-at-primaries/result.md), and
  [398](../00398-load-shift-event-rescore-without-flagged-zero-actuals/result.md) (the flag file),
  and the stored forecasts of experiment 669 (reference and margins).
- **Written: `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/`**: the per-arm
  matrices, the fitted state files and loss histories, the stored forecasts, the margins, the checks,
  and the phase B bundle.
