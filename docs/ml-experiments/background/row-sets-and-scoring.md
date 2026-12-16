# Row sets and scoring

**Two scores are comparable only when they cover the same rows, the same series, and the same
quantile levels.** This page lists the named row sets, the score and its intervals, the tail and
curtailment reporting that every forecasting experiment carries, and the retraining defaults. The
procedure is in the [`ml-experiment` skill](https://github.com/openclimatefix/nged-substation-forecast/blob/main/.claude/skills/ml-experiment/SKILL.md),
and terms are in the [glossary](../glossary.md).

## Series sets

- **The fold-A demand set has 22 demand-side series (D1 to D22):** 16 Primaries, 4 BSPs or GSPs,
  and a battery and a biofuel generator ([glossary](../glossary.md#d-codes)) (exp 3; fold A;
  established).
- **The generator experiments score 9 series** (6 solar farms and 3 wind farms) (exp 1; fold A;
  established).
- **The differentiable-physics (DP) series uses five long-history MW Primaries as its decision
  set** ([NGED power telemetry](nged-power-telemetry.md#gaps-ramp-up-and-regime-changes)) (exp 103;
  5 Primaries; established).

## Row sets

- **A row set is a named set of forecast origins, series, and valid times**, and
  `experiment_store.read_predictions` raises when a prediction set covers a different row set.
  State the `row_set_id` in the plan, and read the benchmark from the same row set (code).
- **No experiment scores a valid time on or after 2026-07-01.** The `ml-experiment` skill
  owns the rule and the reason (code).

| `row_set_id` | Rows | Defined in |
|---|---|---|
| `fold_a_tuesdays_v1` | 53 Tuesday ENS runs and the 9 generator series; every case of the first day sits on a Tuesday or Wednesday, so the set does not suit demand | Experiments 1 and 2 |
| `fold_a_every5d_v1` | Every fifth day at 00:00 UTC from 2025-07-01 (73 runs); each lead band has 14% of its cases on each weekday | Experiment 3 |
| `fold_a_daily_gap_v1` | The 292 daily 00:00 UTC runs from 2025-07-01 to 2026-06-30 that `fold_a_every5d_v1` does not hold | Experiment 48 |
| `control_fold_b_daily_v1` | 274 runs, 2023-07-01 to 2024-03-31, 9 km grid | Experiment 81 |
| `era5_val_*` | ERA5-based validation years (for example `era5_val_3folds_2023_07_to_2026_06_v1`) | Experiments 6 and 11 |
| `dp_mw_v1` | 508,341 half-hours at the MW decision series, after the start cuts, the fixed lockdown window, and the switching mask | Experiment 103 |
| `dp_mva_dark_v1` | 352,841 dark half-hours at the MVA-only Primaries | Experiment 103 |
| `dp_christmas_daily_v1`, `age1_daily_2025_07_to_2026_06_v1` | Christmas-period origins; the old-year training check | Experiments 173 and 93 |

- **Read the defining experiment before reusing a row set** (code).
- **The DP series uses season-years from July to June.** Tuning is 2023-24, the replicate year is
  2024-25, and the scored year is 2025-26 (`FIRST_SEASON_MONTH` in `studies.dp_calendar`;
  exp 109; DP series; established).
- **Count eligible long-history sites at each tuning year's first day.** Five Primaries qualify at
  2024-07-01 (exp 103; 5 Primaries; established).
- **Choose a row set that covers every weekday**, and give each experiment a climatology row
  (exp 3; fold A; provisional).
- **A score of a winter before 2025-11 drops no half-hours, and its dropped-half-hour count reads 0
  by construction.** The reason is in the [`data-processing`](../data-processing.md) entry on the
  `substation_zero` list (exp 752; 16 Primaries, winter 2024-25 replicate; provisional).

## The score and its intervals

- **The score, skill, baselines, capacity, and interval level are defined in the glossary.** See
  [quantile score](../glossary.md#quantile-score-and-pinball-loss),
  [skill](../glossary.md#skill), [capacity](../glossary.md#capacity-and-points-of-capacity),
  [interval-level convention](../glossary.md#interval-level-convention), and
  [rolling refit](../glossary.md#refit-and-rolling-refit). The procedure is in the `ml-experiment`
  skill (code).
- **Experiments 33, 34, and 48 use 9 quantile levels (0.05 to 0.95).** Experiment 87 and later use
  11 levels (those plus 0.01 and 0.99). Scores with different levels cannot be compared (exp 33,
  48, 87; all experiments; established).
- **The sample resolves gains of roughly 0.3 points of capacity or more**, on 16 Primaries,
  9 generator series, and one validation year ([experiments README](../README.md)) (exp 3; 16
  Primaries, 9 generators, one year; provisional).
- **Half-hours within a day, and members within a run, are strongly correlated**, so a row
  bootstrap understates the interval (code: `studies.bootstrap` resamples whole months).
- **A forecast-clear farm-day is a farm and a valid day at a lead of 12 to 36 hours on which the
  ensemble-mean clear-sky index is at least 0.75.** The year backtest of the six solar farms has 529
  such farm-days among 1,437, and 477 of them have at least 90% of their daylight half-hours
  observed. The believability share is the share of those farm-days on which the observed daily
  peak beats the forecast's largest q99 of the day (exp 775; 6 solar farms, one year; established).
- **A harm guard of +0.02 points of CRPS at 99.82% cannot be passed by an arm that retrains the
  neural network.** The seed noise of two 30-seed forecasts, 0.0073 points, gives a half-width of
  about 0.0226, so compare against a control that reuses the same networks, or use the noise to set
  the limit (exp 777; 6 solar farms, 30 seeds; established).
- **The coverage of a calibrated band depends on which capacity clamps its quantiles.** Clamping
  the calibrator's quantiles at the stored effective capacity instead of at `new_mw` lowers the
  coverage of every arm by 0.9 to 1.1 points. For the median-calibrated neural network, coverage
  falls from 95.28% to 94.16%, which moves the coverage from above the pre-registered window of 85%
  to 95% to inside the window ([experiment 806](../00806-solar-a2-calibration-network/result.md); 6
  solar farms; provisional).
- **A stored table of the solar neural network's forecasts holds every half-hour of every run, and
  the scored rows are a subset.** The table for September 2025 has 61,032 rows, while its scored
  rows number 49,037. Restrict the table to the scored rows before comparing it with another table,
  and check that every scored row is in the table and every row kept from the table is scored
  ([experiment 806](../00806-solar-a2-calibration-network/result.md); 6 solar farms; provisional).

## Tails and curtailment

- **Every forecasting experiment reports tail calibration beside the headline score.** The tail
  table gives coverage and pinball loss at 0.01, 0.05, 0.95, and 0.99, through
  `studies.tail_calibration` (code).
- **Write `q01` to `q99`, `actual`, `lead_hours`, and `time_series_id` in the predictions**, so the
  tail and curtailment metrics can score them (code).
- **The curtailment metric is `studies.node_curtailment`** (node plus its generators). The headline
  limit is a fraction f of the node's maximum observed export before the scored year, with f = 0.9
  by default and 0.75 and 0.5 as sweeps. The real published thermal limit appears only as a
  reference mark and in the event census, because NGED curtails so that one more fault still leaves
  headroom. Metric details: [cost-savings
metrics](https://openclimatefix.github.io/nged-substation-forecast/roadmap/cost-savings-metrics/#metric-2-curtailment-cost)
(code).
- **Report the manual-heuristic baseline arm (`capacity_forecast`) as the maintainer's unconfirmed
  understanding of NGED's practice.** Experiment 84 is the pattern to copy (exp 84; 2 bulk supply
  points; provisional).
- **Headline f = 0.5, instead of the default 0.9, when f = 0.9 gives fewer than 20 event
  half-hours.** At the Boston and Skegness bulk supply points, experiment 255 found 2 event
  half-hours at f = 0.9 and 5 at f = 0.75, so it headlined f = 0.5, which gives 72. Experiment 277
  also headlines the 0.5 limit (exp 255, 277; 2 bulk supply points, 6 Primaries; provisional).
- **Read the curtailment cost as a ranking, not as money saved.** BG2 costs GBP 7.35 million more
  than the GAM stack on the six Primaries at the 0.5 limit, and the windows around the seven logged
  load transfers hold too few half-hours to separate the two (exp 277; 6 Primaries, one year;
  provisional).
- **Pair a 00 UTC farm forecast with a 09 UTC node forecast only for valid times before 12 UTC the
  next day.** Later valid times need a run made after the node forecast (exp 255; 2 bulk supply
  points; provisional).
- **The scored lead band for curtailment is 12 to 36 hours**, because scoring needs a stored
  forecast in that window ([curtailment theme](../themes/curtailment-cost/index.md); exp 84;
  curtailment; provisional).
- **NGED's horizon is 1 to 10 days, so a result scored only at short leads carries that caveat.**
  The assembled solar-farm forecast beats climatology at every lead up to 10 days, by 39% at day 1
  and 10% at days 8 to 10 (exp 310; 6 farms; provisional).

## Retraining defaults in R&D

- **Do not use quarterly refits, three refits a year, or warm-start boosting** as a proxy for
  monthly retraining (exp 34, 85; XGBoost refit cadence, Primary demand; established).
- **Screen a demand-feature contrast with monthly refits on a rolling 12-month window, and judge
  cadence, absolute scores, and tail scores with weekly refits.** The
  [rolling refit](../glossary.md#refit-and-rolling-refit) glossary entry gives the settings (exp 34,
  48, 81; Primary demand; established).
- **Keep the convex demand model's monthly refits (0.4 s per substation), and give the small neural
  network that corrects the median no retraining schedule.** Quarterly refits of the convex model
  scored 0.010 points worse than monthly refits (not shown to be acceptable), weekly refits gained
  nothing, and retraining the neural network quarterly or monthly scored no better than training it
  once before the scored year (exp 278; 6 Primaries, one year; provisional).
- **Say in each write-up which schedule was used and whether the contrast could depend on it**
  (exp 34, 85; refit schedules; established).

## How to score and gate an experiment

- **Plan a cold-night contrast from the interval a similar experiment realised, not from the
  planned minimum detectable effect.** Experiment 752 planned 0.11 to 0.13 points of capacity and
  realised about 0.25 at the six signed-MW and 0.22 at the eight MVA-only Primaries, with all 7
  refit months that hold cold nights in one winter (exp 752; 14 Primaries, 7 months of cold nights; provisional).
- **Run a known-answer gate before reading any contrast.** Inject a known step or shift into real
  residuals, or use a fake-ensemble gate, so that a null cannot be a wiring fault. Experiments
  128, 142, and 172 narrowly missed or failed their gates, so their contrasts are inconclusive,
  not refuted (exp 111, 128, 142, 172, 175; DP series; established).
- **State the row definition and the lead range before any score.** A "sunny" gap was 0.05 MW over
  six substations, but 63% of it came from D5, and it shrank to 0.015 MW under a different
  definition of sunny (exp 178; 6 substations; provisional).
- **Use month-block intervals, and report D5 separately where one substation dominates** (exp
  111, 178, 180; DP Primaries; provisional).
- **Judge calibration where the loss sits: cold nights and daylight bands, not the all-row
  average.** Cold-night q95 coverage was 0.846 under experiment 160's smooth spread table and 0.896
  with widening of the upper quantiles only, while ensemble spread added nothing over all rows (exp
  160, 164, 169; DP Primaries; provisional).
- **Score a new model component on top of the family's research default, not on a partial stack.**
  The drift term improved the score by 0.40 on the bare GAM-K and worsened arm D by 0.03 once the
  filter, the winter night offset, and recipe R were in (exp 167, 170; DP Primaries; provisional).
  The [research default rule](../research-default.md) names the default and says when a win is
  adopted.
- **Gains do not always remove the same error: the correction network and the two-number solar
  summary added on arm A.** Together they scored 0.136 below arm A, 99% of the sum of their single
  gains of 0.099 and 0.038 (exp 220; 5 Primaries, one year; provisional).
- **Quote a neural network's score per seed, or say the seeds were averaged.** Averaging the
  quantiles of the three seeds of the correction network scored 0.123 below arm D at six
  substations, against 0.104 for the mean of the single-seed scores (exp 201, 220; 6 substations,
  one year; provisional).
- **A neural network refitted with the same seed and code reproduces its stored forecasts almost
  exactly, so a control re-run adds no noise of its own.** The re-pre-trained control R1 differed from
  experiment 677's stored forecasts by 4e-7 points of CRPS over 7.8 million scored rows (exp 735
  part 2; 16 Primaries, 8 refit months, 3 seeds; provisional).
- **Averaging 10 seeds instead of 2 lowers the grid supply point neural network's CRPS by about
  0.036 points of capacity at series 28 and 0.046 at series 27 against the mean over all 45 pairs
  of seeds, but one year cannot separate that size from a 0.03-point threshold.** The convexity
  guarantee holds against the mean over pairs, not against any particular pair: seeds 0 and 1, the
  pair production serves, are 0.141 and 0.024 points worse than the 10-seed average. The gain
  follows CRPS(k) = A + B/k, and it is seasonal: at series 28 it ran from -0.058 in 2025-12 to
  about -0.022 to -0.026 in February, May, and June (exp 750, the 10-seed run of the grid supply
  point network; 2 GSPs, 8 selection months, 10 seeds; provisional).
- **For a later grid supply point contrast between two 10-seed arms, the seed-noise half-width is
  about 0.12 points at series 28 and 0.15 at series 27 on 8 selection months (0.08 and 0.09 on all
  12 months), and detecting an effect with 80% power needs about 1.37 times that.** The
  half-width's own 90% range is about 0.73 to 1.65 times the stated value, because all 126 splits
  share the same 10 seeds, and the half-width belongs to arm R (exp 750; 2 GSPs, 10 seeds;
  provisional).
- **A paired contrast of two 10-seed arms at Bicker Fen on 20 monthly folds has a 98.75% half-width
  of about 0.19 points, and one fold can decide its verdict.** Dropping fold 2025-07 moved the
  upper bound of RL minus R from +0.047 to -0.005, and dropping fold 2025-01 flipped the sign of
  the one-network-per-GSP contrast at Walpole. Run a leave-one-fold-out check beside every counted
  month-block contrast ([experiment 760](../00760-gsp-extended-folds-arm-r-family/result.md))
  (exp 760; 2 GSPs, 20 folds, 10 seeds; provisional).
- **A same-seed refit can differ from stored forecasts by up to 2e-4 of capacity in one fold-seed,
  so do not gate a reproduction at 1e-5.** The worst gap over 24 refits (2 seeds in each of 12
  folds, at all 13 quantile levels) against experiment 740's stored forecasts was 0.000225 of
  capacity, and the scores did not change (exp 750; 2 GSPs, 12 folds; provisional).
- **The Primary demand neural network's seed spread sits mostly in one refit and one or two
  Primaries, so a ratio of spreads over 4 refits resolves far less than 76 degrees of freedom
  suggest.** The control's (a constant pre-training rate of 5e-4) within-refit seed standard
  deviation of single-seed CRPS was 0.1128 at 2025-11 and 0.0206 at 2026-06 at the six signed-MW
  Primaries. A 98.75% interval for the ratio of a constant 1.25e-4 rate's spread to the control's
  reached from 0.43 to 1.22 at an observed ratio of 0.71, and leaving one Primary out moved the
  ratio across 1 ([experiment 754](../00754-primary-demand-seed-spread-training-settings/result.md))
  (exp 754; 14 Primaries, 4 refits, 20 seeds; provisional).
- **Seeds 0 to 2, the three seeds production serves, were a lucky draw for the Primary demand
  control: quote the expected 3-seed served CRPS beside them.** On seeds 0 to 2 the control's served
  CRPS was 2.8540 at the six signed-MW Primaries and 3.7693 at the eight MVA-only Primaries, lower
  than the cosine-decay arm's by 0.0085 and 0.0271, while the mean over random 3-seed subsets was
  higher than that arm's by 0.0022 and 0.0042 (exp 754; 14 Primaries, 4 refits, 20 seeds;
  provisional).
- **A same-seed refit of the Primary demand network can differ from stored forecasts by 1.06e-3 of
  capacity in one quantile, with a CRPS difference of 7.8e-6 points, so a gate on the largest
  quantile difference at 5e-4 fails while the score reproduces.** The gate refitted seeds 0 to 2 at
  the 2026-04 refit (exp 754; 16 Primaries, 1 refit, 3 seeds; provisional).

- **Score a joint scenario set per family as well as jointly.** The joint variogram score over 16
  Primaries, 3 wind farms, and 6 solar farms moved by 2% or less between constructions, while the
  same score across the farms moved by 28% to 43%. The cross-family block holds the same gain
  whether or not the families are coupled, so it cannot test cross-family dependence (exp 436; 44
  Tuesday runs, 10 months; provisional).

- **Wind arms trained with idle half-hours set to zero gain almost only on the flagged rows.** Arm Z
  beat the raw-power arm by 0.0128 points on the cleaned-zero rows [-0.0331, +0.0060], including
  0.3311 on the flagged rows themselves, and scored +0.0114 on the unflagged rows (exp 784; 8
  refits, 5 seeds, 301,194 half-hours; provisional).
- **Five seeds do not settle a wind contrast of 0.03 points.** Arm Z's cleaned-zero difference
  from the raw-power arm ran from -0.0327 to +0.0146 over seeds 100 to 104 (exp 784; provisional).
- **A wind arm trained with idle targets at zero raised the q99 exceedance on raw rows from 1.5%
  to 2.1%** (exp 784; 301,194 half-hours; provisional).
- **A quantile of a Gaussian mixture is ill-conditioned where a component's weight sits on the
  quantile level, so a fixture or golden comparison of tail quantiles needs a hard bound.** At one
  origin, 3 of 2,839 daylight rows differed pairwise by about 3e-5 of `power_scale_mw` at the 1%
  level between three implementations. The reason was that a weight of 0.00999 sat on the 0.01
  level. The rule that held was a bound of 5e-4 of `power_scale_mw` on every row, and within 2e-5
  of `power_scale_mw` on at least 95% of rows (experiment 812, the Solar farm neural net v1 bundle;
  6 solar farms, 4 fixture origins; provisional).
- **A fixture built from a run that the serving table has since replaced reproduces only if the
  serving side pins the run that the fixture names** (experiment 812, the Solar farm neural net v1
  bundle; 1 stale-run origin; provisional).
- **An evidence floor defined on all half-hours cannot be met by a solar farm, because the cleaned
  power drops the night readings.** The floor of 4 farms with power for half of December's
  half-hours topped out at a share of 0.361, and a farm observed on every daylight half-hour would
  reach about 0.4 (experiment 812, the Solar farm neural net v1 bundle; 6 solar farms; provisional).
  Define such a floor on daylight half-hours.

Last checked against experiment 812.
