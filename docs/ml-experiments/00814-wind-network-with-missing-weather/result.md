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
status: finished
kind: other
date: 2026-12-16
size: >-
  Anything else, full tier. (1) Stores 200 held-out fits (no release fits, because no arm won),
  their scored quantile tables, and the climatology of the weather summaries, all private under
  the data folder. (2) Two designs are defensible (arm A, input masking with a fill value; arm B,
  weather climatology as the stand-in), and the experiment compares them. (3) Callers: this
  folder's scripts, which import experiments 666, 742, 745, 784, and 811. (4) Touches no serving
  path and no degradation rule. (5) Changes no contract. Reviews: an Opus plan review, an Opus
  code review, a write-up review, and a prose review; the manager records the markers.
hypothesis: >-
  H1 (at every lead day from day 1 to day 14): a wind network trained with some runs masked (arm
  A, a fill value and an indicator column) or replaced by the weather climatology (arm B, the
  climatology's mean and spread and an indicator column) forecasts masked rows at least as well as
  today's fallback, the per-farm power climatology by month and half-hour, at every lead day. H2:
  on full-weather rows the same network loses no skill against the network of experiment 811 (the
  wind-network release). H3: the quantile band widens with the share of weather that is missing.
  The maintainer's hunch favours arm B; arm A is preferred if it matches arm B, because serving
  then needs no climatology table in the bundle.
prediction: >-
  Written before any fit. Arm B beats the power climatology on masked rows at leads of 12 to 84 h
  by 0.3 to 1.0 points of capacity and ties it past day 7, because the weather climatology holds
  no information the power climatology lacks and the network can only re-learn the power
  climatology from it. Arm A is within 0.05 points of arm B pooled over masked rows. Both arms
  lose at most 0.01 points on full-weather rows. The band on whole-run masked rows is 1.3 to 2.0
  times as wide as on full-weather rows at the same leads. Both arms' coverage on masked rows sits
  at or above 90% because k = 1.20 already gives 95.1% on full-weather rows and masked rows get a
  wider band, so P2 compares each arm's distance from 90% with the fallback's rather than testing
  a window.
decision_rule: >-
  Fixed before any fit. See the Design section: the scenarios, the pass lines P1 to P4, the winner
  rule, and the verdict map are the decision rule.
benchmark: >-
  Today's fallback: the per-farm month-by-half-hour climatology of cleaned power (`climatology()`
  of experiment 785, the per-farm climatology, wrapped by `e00811_climatology.py` of experiment
  811 (the wind-network release)), scored on the masked rows. The stored "widened" forecast of
  experiment 811 (the wind-network release; the quantile mean of arm WS seeds 100 to 119 at k =
  1.20, `scored/widened.npy`), scored on full-weather rows.
row_set_id: >-
  Exactly the 289,569 rows of `scored/rows.parquet` in experiment 811 (the wind-network release;
  the 3 metered wind farms, the 5 held-out refits of 2026-07-01 to 2026-11-01, valid times to
  2026-12-14 08:00 UTC, leads 12 to 347.5 h). Not comparable with the leaderboard.
metric: >-
  Quantile score at the 13 delivery levels (points of capacity, as defined by experiment 811, the
  wind-network release), share inside the 5-95% band, share below q01 and above q99, and the mean
  width q95 - q05, each by lead day, lead band, scenario, and arm, pooled over farms.
verdict: not supported
best_arm: >-
  None. Arm B (weather climatology as the stand-in) came closest: on whole-run masked rows it
  scored 3.530 points of capacity against the fallback's 3.517, which is a tie.
headline: >-
  A wind network trained with some of its weather masked forecasts masked rows as well as today's
  fallback (the per-farm power climatology) and no better, and with the whole run's weather
  missing its 5-95% band holds 95% to 97% of readings against a 90% target, where the fallback's
  holds 92%. The band widens as more weather is missing, and full-weather skill is unchanged.
lessons: >-
  Training with masked weather works: full-weather skill is unchanged (the nothing-masked scenario
  minus the network of experiment 811 (the wind-network release): -0.001 points with arm A, -0.005
  with arm B, both intervals contain 0) and the band widens by 37% (arm A) or 30% (arm B) from no
  missing weather to all of it. On rows with missing weather the networks tie the fallback on
  score (arm A is 0.01 to 0.05 points worse, arm B is 0.03 worse to 0.01 better, against a
  pre-registered non-inferiority margin of 0.50) but are worse calibrated: with the whole run's
  weather missing they hold 95% to 97% of readings inside the 5-95% band, against 92% for the
  fallback and a 90% target, so the pre-registered calibration line P2 fails for both arms. The
  band is wide because the release constant k = 1.20 already gives 95.1% on full-weather rows.
take_home_message: >-
  When the weather forecast is missing, a wind network trained to cope forecasts as accurately as
  the existing fallback, no more accurately, and its uncertainty bands are wider than they need to
  be. Training with missing weather costs nothing when the weather is present, and the band widens
  as more weather is missing, which is what we hoped for. We did not get a gain in accuracy, and
  the calibration is worse than the fallback's, so production keeps its current fallback for wind.
advice:
  - >-
    Keep production's per-farm power climatology as the wind fallback, because a network trained
    with masked weather ties it on score and has wider, worse-calibrated bands (Results).
  - >-
    If a masked-weather wind network is wanted for simplicity, arm B (weather climatology as the
    stand-in) is the one to use, and its band needs a smaller k than 1.20 on masked rows, which
    this experiment did not test (Caveats).
production_status: not-for-production
adopted_in: none
---

**When the weather forecast is missing, a wind network trained to cope forecasts as accurately as
the existing fallback, no more accurately, and its uncertainty bands are wider than they need to
be.** We asked whether the wind network of
[experiment 811](../00811-wind-v1-bundle-refit-2026-12/result.md) can be trained so that production
needs no separate fallback when some or all of its ensemble weather is missing. The answer is no:
the trained network ties the fallback, so no fallback can be removed. The fallback is the per-farm
power climatology, which is each farm's typical output for the month and half-hour.

## What met the hopes and what did not

**Met: the band widens with the share of weather that is missing (line P3).** The mean width of
the 5-95% band grows from 54 points of capacity with no weather missing to 74 (arm A) or 71 (arm B)
with all of it missing.

**Met: no loss of skill when the weather is present (line P4).** On full-weather rows the networks
differ from the network of experiment 811 (the wind-network release) by -0.001 points (arm A, 95%
interval -0.007 to +0.006) and -0.005 points (arm B, -0.011 to +0.002) on a score of about 2.8.

**Not met: no gain in accuracy.** On rows with missing weather the networks score about the same as
the fallback. The weather inputs improve the score a great deal when present (about 2.8 against
about 3.5 for the fallback), so the result is that a network without weather cannot beat the
fallback.

**Not met: calibration is worse than the fallback's (line P2).** With the whole run's weather
missing, the band holds 95% to 97% of readings against a 90% target. The fallback holds 92%.

**The prediction was wrong on accuracy.** We wrote down before any fit that arm B would beat the
fallback by 0.3 to 1.0 points of capacity at leads of 12 to 84 hours. It tied the fallback (arm B
minus the fallback is between -0.058 and +0.006 points on days 1 to 3). The other predictions held:
arm A is 0.03 points worse than arm B on masked rows pooled over the whole-run scenario (within the
0.05 predicted), both arms lose at most 0.01 points on full-weather rows, the band on whole-run
masked rows is 1.30 times (arm B) or 1.37 times (arm A) as wide as on full-weather rows (predicted
1.3 to 2.0), and coverage stays above 90%.

## Arms and scores

**The pass lines.** P1 asks that, on each lead day, the upper end of the 95% interval of the arm's
score minus the fallback's score is at most +0.50 points. P2 asks that, on each lead day, the arm's
share of readings inside the 5-95% band is no further from 90% than the fallback's share plus 2.5
points, and that no more than 1.5% of readings fall below q01 or above q99. P3 asks that the band is
wider on masked rows than on the same rows unmasked, in every lead band, and widens by at least 10%
from no missing weather to all of it. P4 asks that, on full-weather rows, the score gap to the
network of experiment 811 (the wind-network release) has an upper bound of at most +0.01 points,
coverage differs by at most 0.02, and the share above q99 differs by at most 0.005. A lead day is 24
hours of lead: day 1 is leads from 12 to 24 hours, and day 14 also holds leads up to 347.5 hours.

- **The question in one line.** Can one network forecast wind power well whether or not its ECMWF
  ensemble weather is present?
- **Arm A (input masking).** In training, half the rows have all ten weather columns replaced by the
  training mean (which is approximately 0 after standardising), and an indicator column says so.
- **Arm B (weather climatology as the stand-in).** The same masked rows carry the weather's
  climatological mean for the farm, day of year, half-hour, and lead band, ten columns of its
  standard deviation, and the same indicator.
- **The fallback.** Each farm's month-by-half-hour climatology of cleaned power.
- **The score.** The quantile score at the 13 delivery levels, in points of capacity; lower is
  better. For example, 3.5 means the average pinball loss is 0.035 of a farm's capacity.
- **The rows.** The 3 metered wind farms, the 289,569 half-hours of the five held-out refits of
  experiment 811 (the wind-network release) (valid times from 1 July to 14 December 2026; no winter
  month), leads from 12 to 347.5 hours. The farms are pooled and no chart shows a date.
- **The scenarios.** S0 masks nothing. S1 masks the whole run. S2 masks every lead past 24, 72, or
  144 hours, which also covers a short run. S3 masks 25%, 50%, or 75% of runs at random. A farm has
  one weather cell, so "a share of cells missing" is the whole-run case.

![Band width and share of readings inside the band against the share of runs with missing weather](width_and_coverage_by_missing_share.svg)

![Score gap to the fallback and coverage by lead day, whole run missing](whole_run_missing_by_lead_day.svg)

## Results

**Verdict: not supported.** Neither arm passes every line, and the arm that fails fewer, arm B,
fails only P2. Arm A fails P1 on one lead day of one scenario (the 25%-of-runs scenario, day 9) as
well as P2.

**Score on masked rows (pooled over S1, whole run missing).** Arm A 3.562, arm B 3.530, fallback
3.517. The gap to the fallback is +0.044 points for arm A and +0.013 for arm B, and no scenario's
gap is more than +0.05 (arm A) or +0.03 (arm B). The pre-registered margin of +0.50 is about 18% of
a score near 2.8, so passing P1 means "no worse within noise", and a tie is not a gain.

- **Per lead day (whole run missing, arm minus fallback, points of capacity; below 0 is better).**
  The 95% intervals contain 0 on every day except day 3 for arm A (+0.099, interval +0.01 to
  +0.21).

  | Lead day | Arm A | Arm B |
  |---|---|---|
  | 1 | -0.002 | -0.058 |
  | 2 | +0.061 | -0.017 |
  | 3 | +0.099 | +0.006 |
  | 4 | +0.084 | +0.016 |
  | 5 | +0.081 | +0.048 |
  | 6 | +0.065 | +0.046 |
  | 7 | +0.057 | +0.051 |
  | 8 | +0.042 | +0.015 |
  | 9 | +0.021 | +0.008 |
  | 10 | +0.016 | +0.006 |
  | 11 | +0.016 | +0.001 |
  | 12 | +0.005 | -0.001 |
  | 13 | +0.006 | +0.002 |
  | 14 | +0.047 | +0.021 |

**Calibration on masked rows (whole run missing).** Share inside the 5-95% band: arm A 96.9%, arm B
95.3%, fallback 92.2%. Share above q99: arm A 0.24%, arm B 0.19%, fallback 1.67%. Share below q01:
0.00% for both arms. The arms fail P2 by being further from 90% than the fallback allows. Over the
whole-run scenario and the three leads-past-a-cut-off scenarios, no lead day passes P2 for either
arm. Over the 25%, 50%, and 75% scenarios, arm A passes P2 on 1, 0, and 0 of 14 lead days, and arm
B on 9, 4, and 0 of 14. Both arms pass the tail limits. Across all scenarios, the share inside the
band ranges from 93% to 98% for arm A and from 90% to 97% for arm B.

**Band width against missing share (points of capacity; 0%, 25%, 50%, 75%, 100% of runs).** Arm A
54.3, 58.5, 64.1, 69.1, 74.5. Arm B 54.7, 58.2, 63.1, 66.9, 71.1.

**Median forecast bias and error, pooled (points of capacity).** The median forecast is 3.6 to 3.7
points below the readings on full-weather rows for both arms and for the network of experiment 811
(the wind-network release). With the whole run's weather missing, the bias is -5.9 (arm A), -4.0
(arm B), and -5.6 (fallback), and the mean absolute error of the median is 15.0, 15.3, and 15.3.

## Caveats

- **Both arms are over-wide on masked rows, and this experiment did not test a smaller k.** The
  release constant k = 1.20 is kept on every row, as pre-registered. The development block of
  experiment 811 (the wind-network release) chose it for full-weather rows, and it gave 95.1% inside
  the band there. The masked-row k diagnostic planned on a development block was dropped, because it
  would need fits of both arms at the development refits, which the budget did not hold. A smaller k
  would bring arm B's masked-row coverage towards 90%, but that claim is untested.
- **Member-subset masking was not tested.** No code exists for it.
- **One masked copy per training row.** A measured fit time put 200 fits of two copies each over the
  stop line, so each seed sees one masked copy of every training row.
- **The held-out valid times, 1 July to 14 December 2026, hold no winter month,** as in experiment
  811 (the wind-network release).
- **The ledger counts completed fits only,** so it can undercount by minutes. A `--refits` order
  other than sorted misaligns rows in the forecast stage, and only the smoke test used one.
- **The report's top-level `fallback` key is empty;** the fallback's figures sit under each arm's
  scenarios in `report.json`.
- **Arm B's weather climatology is built from at most 2.7 years of data.** In 13% of its cells (8.2
  million of 63.2 million, summed over fits) the training copy's cell took a window of plus or minus
  21 days instead of 7; no cell needed the pooled half-hours.

## Checks

- **Compute.** 5.9 of the 10 GPU-process-hours (2.95 for each arm), 200 fits of about 106 s, two
  processes at once. No release fit was run because no arm won.
- **Gates.** The no-mask gate reproduced the stored table of experiment 811 (the wind-network
  release) at 2026-07-01 to 0.0 MW. The reproduction gate matched the stored "widened" and
  "climatology" forecasts of experiment 811 (the wind-network release) (score 2.8111, 95.1% inside
  the band, 0.61% above q99, and every lead band) and the fallback to 1e-6.
- **Audit triggers.** The median-minus-mean and mean-forecast error checks are replaced here by the
  median bias and error above, pooled over farms, because no per-farm figure may carry a label that
  could identify a generator. No other trigger fired.

## Files

- `docs/ml-experiments/00814-wind-network-with-missing-weather/result.md`: this write-up, with the
  two SVG charts beside it.
- `ml-experiments/00814-wind-network-with-missing-weather/`: `e00814_fit.py` (the masked fits and
  the no-mask gate), `e00814_masking.py` (masks, climatology, inputs), `e00814_scoring.py` and
  `e00814_score.py` (scenarios, pass lines, verdict), `e00814_phases.sh` and `e00814_smoke.sh`,
  `e00814_selfcheck.py`, and `charts/make_charts.py`.
- Private, under `data/ml-experiments/00814-wind-network-with-missing-weather/`: `fits/`,
  `models/`, `scored/`, `report.json`, `chart_tables.json`, `time_log.csv`, and `review/`.
