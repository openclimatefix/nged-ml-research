---
id: "00812"
slug: solar-farm-nn-v1-bundle-2026-12
title: >-
  Can the solar forecast of arm A2 plus the V-clean calibrator be refitted at 2026-12-01 and exported
  as a format 2 bundle named "Solar farm neural net v1" whose 13 delivery quantiles are not
  overconfident on December 2026 forecast runs?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
  - metered-solar-farms
status: finished
kind: other
date: 2026-12-14
size: >-
  Anything else, full tier. (1) Stores 10 refitted A2 networks, 5 calibrator networks, their
  quantile tables, a climatology table per farm, and a bundle folder, all private in the data
  folder. (2) The brief fixes the recipe (A2 and V-clean), so one design is defensible for the fit;
  the pass limits of the calibration check are the one open design, and the plan fixes them before
  any held-out score is read. (3) Callers: this folder's scripts, which import experiments 666, 742,
  745, 791, 792, 795, 806, 807, and 808, the export script of experiment 785, and production's
  `contracts` and `ml_core` at the pinned commit. (4) Touches no serving path and no degradation
  rule. (5) Changes no contract. Reviews: an Opus plan review, a read-only Opus reuse verdict file
  (`git diff` of the reused files, `pyproject.toml`, and `uv.lock` since the commits that
  experiments 795, 807, and 785 recorded), an Opus code review of the new scripts, an Opus review of
  the fixed code and the smoke test, one review of the write-up against the printed report, and a
  prose review. The manager records the markers.
hypothesis: >-
  The solar network of arm A2 (experiment 795: trained on analysis weather, fed ensemble weather),
  refitted at 2026-12-01 on the inputs of experiment 808 and read out at NGED's 13 delivery
  quantiles, followed by the V-clean calibrator of experiment 807 (the calibrator trained without
  exact-zero readings taken with the sun at least 5 degrees above the horizon), gives a release whose
  band is not overconfident on December 2026 forecast runs that neither stage saw: from 85% to 95%
  of readings fall inside the 5% to 95% band, and at most 1.5% fall above q99 and at most 1.5% fall
  below q01.
prediction: >-
  Written before any December score. Experiment 807 measured V-clean over its main block of 14
  origin months at 89.7% inside the band (interval 89.0% to 90.5%), 0.58% above q99, and 7.1% below
  q05. The December check therefore reads 86% to 93% inside the band, 0.3% to 1.5% above q99, and
  0.3% to 1.5% below q01. The cap binds on under 0.5% of half-hours. The bundle reproduces its own
  golden fixtures to 2e-5 of the farm's `power_scale_mw`.
decision_rule: >-
  Fixed before any December score. Definitions. Rows are R0: every half-hour whose apparent solar
  elevation is above 0 degrees at the end label minus 15 minutes, as in experiment 807. A reading
  counts as inside the band when it lies between q05 and q95 inclusive. Every forecast scored is the
  five-seed mean of the calibrator after the ten-seed mean of A2, each seed and each mean capped at
  1.025 times `power_scale_mw`. The December check scores, once, after every other gate has passed,
  the release on (i) the runs of 2026-12-01 onward whose valid times are observed and (ii) the valid
  times from 2026-12-01 of the runs of 2026-11-28 to 2026-11-30, pooled over the six farms, with a
  95% block-bootstrap interval (blocks of one day of valid time; the page prints the number of
  blocks, about 13). The release A2, which is the only A2 that can forecast those runs, forecasts
  the runs of 2026-11-28 to 2026-11-30 and every December run. The run of 2026-11-27 is excluded
  from the pre-registered set, because experiment 807's published score for 2026-11 already holds it
  (3,947 rows with valid times from 2026-12-01 to 2026-12-11); the page also prints the check with
  that run added, labelled as not pre-registered. Pass. The release passes if (a)
  inside90 lies from 85% to 95%, and (b) the share above q99 is at most 1.5% and the share below q01
  is at most 1.5% (the nominal share is 1%, and the extra 0.5 points allows for sampling noise in a
  fortnight of data). Verdict map, in this order. `invalid` if a gate fails (the refit gate, the
  read-out gate, the calibrator gate, the fixture gate, or a leakage check); `inconclusive` if the
  December check has fewer than 10 distinct valid days, or fewer than 4 farms with observed power
  for at least half of their December half-hours (the rows number about 10,000 but cover about 13
  distinct valid days, each counted by up to 17 runs, so a row count alone does not limit the
  evidence); `supported` if (a) and (b) hold; `partly
  supported` if (b) holds and inside90 is above 95% but at most 97% (the band is too wide, which
  the maintainer prefers to too narrow); `not supported` if inside90 is below 85% or either share
  in (b) is above its limit (overconfident); `inconclusive` (too wide) if inside90 is above 97%.
  When the verdict is `not supported`, the worker stops,
  tells the manager, and does not tune anything on the December rows. The bundle is exported
  whatever the verdict, and the page says plainly when the release is not validated. Reported,
  not decisive: the shares below q05 and above q95, the cap rate, the numbers by lead band and by
  farm (ranked labels), CRPS and the median's mean absolute error in points of stored effective
  capacity, and experiment 807's own back-test numbers, which the page prints beside the new ones
  and labels as experiment 807's.
benchmark: >-
  The month-by-half-hour climatology of each farm's cleaned power, built by experiment 785's
  `climatology()`, and experiment 807's stored back-test of V-clean for 2026-09 to 2026-11 (which
  the release trained on, so it is a reference and not a test).
row_set_id: >-
  The R0 rows of the six metered solar farms with valid times from 2026-12-01 to the end of the
  stored power, from the runs of 2026-11-28 onward (a new row set; the page prints its row count
  and its number of distinct valid days).
  Not comparable with the leaderboard.
metric: >-
  Share of readings inside the 5% to 95% band, below q01, below q05, above q95, above q99, and at
  the cap; daylight CRPS and the mean absolute error of the median in points of stored effective
  capacity (as experiment 807 defines them); mean band width.
verdict: inconclusive
best_arm: >-
  The release itself (arm A2 refitted at 2026-12-01, 10 seeds, then the V-clean calibrator, 5
  seeds): 96.449% of readings inside the 5% to 95% band (95% interval 95.068 to 97.637) and 1.888%
  below q01 (1.077 to 2.884), over 9,801 rows that cover 14 distinct valid days at 6 farms. No arms
  were compared.
headline: >-
  The verdict is `inconclusive`, because the pre-registered floor of at least 4 farms with observed
  power for at least half of their December half-hours could not be met by any farm: the floor
  divided by every half-hour, night included, and the cleaned power drops the night readings, so the
  six farms' shares are 0.361 to 0.092 and no farm could reach 0.5. The floor is a defect in the
  pre-registration, not a finding about the data. On the 14 valid days that could be scored, the
  5% to 95% band held 96.449% of readings (95% interval 95.068 to 97.637), 1.888% fell below q01
  (1.077 to 2.884), and 0.235% fell above q99 (0.0 to 0.538). Post hoc, had the floor been met, the
  pre-registered lines would have read `not supported` on the lower tail, because 1.888% is above
  the limit of 1.5%. Nothing was tuned on the December rows.
lessons: >-
  The pre-registered evidence floor counted all half-hours, night included, although the cleaned
  power drops the night readings, so no farm could reach half of December and the verdict was
  `inconclusive` by construction. Define a floor on the rows that can exist. What the fortnight does
  show is a band on the wide side (96.449% of readings inside the 5% to 95% band, against a nominal
  90%) and a lower tail that is too heavy (1.888% below q01 against a nominal 1%), concentrated at
  two farms (6.087% and 3.325%, against 0.0% to 0.061% at the other four). The cause of the
  lower-tail excess is not investigated. The release passed all seven gates, production's golden
  test, and the reference check. The comparison of a stored fixture with a recomputation needed a
  hard bound with a share-within-tolerance rule. The reason is that a quantile of a mixture of
  three Gaussians is ill-conditioned where one component's weight sits on the quantile level.
take_home_message: >-
  The first production version of the solar forecast has been built and passes every technical
  check of its files, but the December 2026 check could not decide whether its forecast ranges are
  too narrow. The rule fixed in advance asked for at least 4 farms with power for half of December's
  half-hours, which no farm could reach, because the count included the night half-hours that the
  cleaned power leaves out. For a future solar check, define the floor on daylight half-hours. So
  the result is inconclusive, and the bundle goes to the serving session as a candidate whose range
  calibration is not validated. On the 14 days that could be scored, the ranges were on the wide
  side (96% of readings fell inside a range meant to hold 90%). However, 1.9% of readings fell
  below the range's lowest quantile, which marks the 1% level (limit 1.5%), mostly at two of six
  farms. A lowest quantile that is too high makes the forecast too optimistic about the worst case.
production_status: candidate
adopted_in: none
advice:
  - >-
    Define an evidence floor on the rows that can exist, for example daylight half-hours, before the
    run, because a floor of at least 4 farms with power for half of all December half-hours could
    not be met by any farm (the best share was 0.361) (Verdict).
  - >-
    Judge a calibrated release's band on a month in which the floor can be met, because 14 days of
    December could not decide (Verdict).
  - >-
    Read the lower tail by farm before widening or narrowing the band, because 6.087% and 3.325% of
    readings fell below q01 at two farms and 0.0% to 0.061% at the other four (By-farm table under
    Verdict).
  - >-
    Compare a stored fixture with a recomputation of a mixture quantile by a hard bound plus a
    share-within-tolerance rule, not by excluding ill-conditioned rows, because the exclusion rule
    failed its own 0.5% cap with 141 of 2,839 rows excluded (Checks, "The fixture comparison rule").
  - >-
    Make the serving golden test pin the weather run that a stale-run fixture names, because a
    fixture built from a run that the serving table has since superseded cannot otherwise be
    reproduced (Checks, data bugs).
  - >-
    Read the fold notes of experiment 807 as a dictionary of removed zero rows with keys `train` and
    `stop`, not as one integer (Checks, data bugs).
  - >-
    Archive each month's 13-level A2 forecasts at every refit, because a production refit of the
    calibrator trains on earlier monthly A2 refits and cannot regenerate them from the shipped
    weights (Method, training regime).
---

**We asked whether the first production version of the solar forecast gives forecast ranges that are
too narrow on weather forecasts it never saw.** The forecast gives 13 quantiles of a solar farm's
power. A quantile at level p is a power that the actual reading should fall below with probability
p. The forecast is two neural networks in a row. The first, called A2 (from [experiment
795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md)), is trained on
analysis weather (the best reconstruction of past weather) and is fed an ensemble weather forecast
(many weather forecasts run at once). It turns that forecast into quantiles of power for one solar
farm. The second, called the V-clean calibrator (from experiment 807, which builds on [experiment
806](../00806-solar-a2-calibration-network/result.md)), widens or narrows those quantiles. It is
trained without readings of exactly zero taken while the sun was at least 5 degrees above the
horizon. The 5% to 95% band is the range between the q05 and q95 quantiles, so it should hold about
90% of readings.

**The pre-registered test and its pass lines were fixed before any December score.** A reading is
the metered power of one farm for one half-hour, and the scored rows are the daylight half-hours. A
run is one issue of the ensemble weather forecast. We refitted both networks with a data cut-off at
the start of 2026-11-30 and a refit date of 2026-12-01, exported them as a bundle (a packaged folder
of weights and test files) for the serving session (the production team's session), and scored the
forecast runs of 2026-11-28 onward against the power that six solar farms metered. The release
passes if 85% to 95% of readings fall inside the 5% to 95% band and at most 1.5% fall below q01 and
at most 1.5% fall above q99. The decision rule checks the evidence floors before it checks the pass
lines. The floors are at least 10 distinct valid days (days being forecast) and at least 4 farms
with observed power for at least half of their December half-hours.

**The check scored 9,801 readings, and 96.449% fell inside the band, but the evidence floor on farms
could not be met, so the verdict is `inconclusive`.** Those readings cover 14 valid days. The floor
on farms was a defect in the pre-registration, not a finding about the data, as the Verdict section
shows.

## Verdict

**The verdict is `inconclusive`, because the pre-registered floor on farms was not met, and the
floor could not be met by construction.** The decision rule required at least 10 distinct valid
days, which the check meets (14), and at least 4 farms with observed power for at least half of
their December half-hours. The scorer divides each farm's observed half-hours by 653, the number of
half-hours from 2026-12-01 00:00 UTC to the latest observed time (2026-12-14 14:00 UTC), night
included. The cleaned power drops the night readings, so a farm observed on every daylight half-hour
would reach only about 0.4 in December. The six farms' shares are 0.361, 0.331, 0.299, 0.273, 0.265,
and 0.092 (236, 216, 195, 178, 173, and 60 observed half-hours), so no farm reached 0.5 and the
count is 0 of 6.

**The verdict follows the pre-registered map, but the floor is a defect in the pre-registration, not
a finding about the data.** The decision rule checks the evidence floors before it checks the pass
lines, so the verdict is `inconclusive`.

**The share inside the 5% to 95% band is on the wide side.** It is 96.449% (95% interval 95.068 to
97.637), which is above 95% but not above 97%. The share of readings below q01 is 1.888% (1.077 to
2.884), which is above the limit of 1.5%, although its interval contains 1.5%. The share above q99
is 0.235% (0.0 to 0.538).

**Post hoc, had the floor been met, the pre-registered map would read `not supported` on the lower
tail.** The share inside the band (96.449%) is above the limit of 95% and not above 97%, so that
line alone would give `partly supported`. The share below q01 (1.888%) is above the limit of 1.5%,
so the map would read `not supported`. The 95% interval of the share below q01 contains 1.5%, and
the excess is concentrated at two of the six farms (Farm 6 at 6.087% and Farm 3 at 3.325%, by the
by-farm table below). Nothing was tuned on the December rows, and the cause of the lower-tail excess
is not investigated.

| Statistic of the December check | Value | 95% interval |
|---|---|---|
| Inside the 5% to 95% band (%; nominal 90, pass line 85 to 95) | 96.449 | 95.068 to 97.637 |
| Below q01 (%; nominal 1, limit 1.5) | 1.888 | 1.077 to 2.884 |
| Below q05 (%; nominal 5) | 2.265 | 1.376 to 3.500 |
| Above q95 (%; nominal 5) | 1.286 | 0.023 to 2.974 |
| Above q99 (%; nominal 1, limit 1.5) | 0.235 | 0.0 to 0.538 |
| Readings where q99 reaches the cap (%) | 0.0 | 0.0 to 0.0 |
| Daylight CRPS (points of capacity) | 2.537 | 2.140 to 2.933 |
| MAE of the median (points of capacity) | 5.236 | 3.847 to 6.692 |
| Mean width, q05 to q95 (points of capacity) | 27.597 | 25.577 to 29.061 |

**The pre-registered set holds 9,801 rows, 16 forecast runs, 6 farms, and 14 blocks of one day of
valid time.** A row is one half-hour of one farm in one run. Every share is a share of rows, and the
intervals resample the 14 day blocks. Points of capacity are percentage points of the farm's stored
effective capacity. A further check that adds the run of 2026-11-27 is not pre-registered, because
experiment 807's published score for 2026-11 already holds that run. With it, 10,522 rows from 17
runs give 96.474% inside the band (95.161 to 97.613), 1.920% below q01 (1.090 to 2.913), and 0.219%
above q99 (0.0 to 0.498). The rows split by origin month into 2,650 from runs of 2026-11 (96.34%
inside the band, 2.113% below q01) and 7,151 from runs of 2026-12 (96.49% inside, 1.804% below q01).

**Experiment 807's own back-test numbers are reference only, because the release trained on 2026-09
to 2026-11.** Experiment 807 measured 92.6%, 88.9%, and 89.0% inside the band in the origin months
2026-09, 2026-10, and 2026-11, 1.65% above q99 in 2026-11, and, over its main block of 14 origin
months, 89.7% inside (89.0 to 90.5), 0.58% above q99, and 7.1% below q05.

**The pre-registered prediction missed on three of the December numbers and held for the cap.** The
prediction expected 86% to 93% inside the band (observed 96.449%), 0.3% to 1.5% below q01 (observed
1.888%), and 0.3% to 1.5% above q99 (observed 0.235%, below the lower edge). It expected the cap to
bind on under 0.5% of half-hours, and the cap never binds.

**The prediction that the bundle reproduces its fixtures to 2e-5 of `power_scale_mw` missed in its
strict form.** The real bundle has 7 column-rows above 2e-5 (worst 7.33e-5), and production's golden
test found a worst gap of 3.31e-4. The bundle passed only the amended hard-bound rule, which was
fixed before the rerun (Checks, "The fixture comparison rule").

### By lead band and by farm

**The shares inside the band are within 1.1 points of one another across the four lead bands.** The
share below q01 is above 1% in every lead band.

| Lead band (hours since the run started) | Rows | Inside (%) | Below q01 (%) | Above q99 (%) | CRPS |
|---|---|---|---|---|---|
| 0 to 24 | 503 | 96.62 | 1.789 | 0.398 | 2.016 |
| 24 to 72 | 1,968 | 97.205 | 2.033 | 0.102 | 2.059 |
| 72 to 168 | 3,562 | 96.294 | 2.077 | 0.197 | 2.550 |
| 168 to 348 | 3,768 | 96.178 | 1.645 | 0.318 | 2.843 |

**The lower-tail misses concentrate at two of six farms.** Farm 6 has 6.087% of readings below q01
and Farm 3 has 3.325%, against 0.0% to 0.061% at the other four. The farm labels are anonymous, and
their order is private.

| Farm | Rows | Valid days | Inside (%) | Below q01 (%) | Above q99 (%) | CRPS |
|---|---|---|---|---|---|---|
| Farm 1 | 1,723 | 14 | 97.04 | 0.0 | 1.335 | 2.708 |
| Farm 2 | 652 | 11 | 94.939 | 0.0 | 0.0 | 3.856 |
| Farm 3 | 1,955 | 14 | 96.113 | 3.325 | 0.0 | 2.227 |
| Farm 4 | 1,878 | 14 | 99.095 | 0.0 | 0.0 | 2.466 |
| Farm 5 | 1,638 | 14 | 98.596 | 0.061 | 0.0 | 2.270 |
| Farm 6 | 1,955 | 14 | 92.43 | 6.087 | 0.0 | 2.547 |

## Figures

![Training loss (solid line) and validation loss (dashed line, the last 61 days before the cut-off,
held out) against the epoch, for release A2 seed 310 (upper panel) and calibrator seed 8070 (lower
panel), with the stored epoch marked by a diamond.](fig1_loss_curves.svg)

**The validation loss of both networks stops improving long before the training loss does.** The
stored epoch is the epoch whose weights were kept, the one with the lowest validation loss. The loss
of A2 is the negative log-likelihood of the target under the mixture of Gaussians, and the loss of
the calibrator is the pinball loss over the 13 levels. In the upper panel the validation loss of A2
seed 310 is lowest at the stored epoch 11 of 20 and fluctuates between -1.43 and -1.34 afterwards,
while the training loss keeps falling. In the lower panel the validation loss of calibrator seed
8070 is lowest at epoch 2, and the fit stopped after 6 epochs.

![Forecast of one anonymous solar farm, Farm 1, for the first day of one run (upper panel) and for
the whole 14-day horizon of the same run (lower panel). The solid line is the median, the shaded
band is the 5% to 95% band, and the dots are observed power, as a percentage of stored effective
capacity against hours since the run started.](fig2_forecast_day_and_fortnight.svg)

**Most observed readings fall inside the band, and a few midday readings lie above it.** The figure
shows one farm's undated forecast and readings, with the calendar date and the run left out, because
of the anonymisation rule. The farm label is anonymous and its order is private.

**The coverage chart is not published.** Its legend does not match its marks (see the data bugs
below), and the lead-band table above holds the same numbers.

## Checks

- **The median forecast minus the mean forecast is small and negative at every farm.** The gap is
  -0.434 points of capacity overall (95% interval -0.533 to -0.289), and -0.414, -0.391, -0.430,
  -0.427, -0.483, and -0.437 at Farm 1 to Farm 6. By lead band it runs from -0.294 (24 to 72 hours)
  to -0.573 (168 to 348 hours). The spread does not shift the median.
- **The error of the median sits beside the quantile score.** The MAE of the median is 5.236 points
  of capacity (3.847 to 6.692) and the daylight CRPS is 2.537 (2.140 to 2.933).
- **Audit triggers 1 to 4 did not fire.** Trigger 1 is "a control (gate or leakage check) fails".
  Trigger 2 is printed as "the verdict contradicts the pre-registered prediction". The verdict is
  `inconclusive`, so it cannot contradict the prediction, but the numbers missed the prediction (see
  the scorecard above). Trigger 3 is printed as "the CRPS and the median's error change in different
  directions", and needs two arms to compare. Trigger 4 is "leaving one farm out flips the verdict".
- **Audit triggers 5 to 7 cannot be evaluated.** They need a nested arm, a sister experiment on the
  same rows, or a later experiment that depends on the result, and this experiment has none. No
  audit ran.
- **The refit gate passed.** It refits A2 at 2026-11-01, seed 310, and equals experiment 795's
  stored table on 37,845 rows with a largest gap of 0 (limit 1e-4 of `new_mw`, the farm's capacity
  scale `power_scale_mw`: the 99.9th percentile of the farm's cleaned power over the 730 days before
  the refit).
- **The read-out gate passed.** It reads the saved networks on the CPU and agrees with the stored
  tables with a largest gap of 1.43e-6 of `new_mw` on 37,845 rows. The CPU read-out of each of the
  ten release seeds agrees with the GPU table on 5,097 rows to at most 8.22e-6 (seed 310).
- **The calibrator gate passed.** It reproduces experiment 807's stored V-clean seed table (seed
  8070, fold 2026-11-01) on 31,088 rows with a largest gap of 0.
- **The overlap gate passed.** It rebuilds the inputs of the runs of 2026-11-28 to 2026-11-30 and
  finds a largest difference of 0.0 against experiment 808's rows at all six farms.
- **The climatology gate passed.** The climatology tables equal experiment 785's at all six farms.
- **The fixture gate is the reference check below.**
- **The leakage gate passed.** It holds five checks, all true: the seeds are present, no training
  valid time and no stopping valid time is on or after 2026-11-30 00:00 UTC, and no training run and
  no stopping run starts on or after 2026-12-01 00:00 UTC.
- **The reference check and production's golden test passed on the real bundle.** The reference
  check lists rows above 2e-5 of `power_scale_mw` per origin, out of the daylight rows per column
  (rows where the calibrator and A2 ran): 0 of 1,241 at 2025-12-16, 7 of 2,839 at 2026-06-24 (all A2
  per-seed quantiles at the 1%, 2%, and 5% quantiles, worst 7.33e-5), 0 of 1,587 at 2026-10-25, and
  0 of 1,164 at 2026-12-06. Production's golden test (commit `50e6f526b` of branch
  `serve-solar-forecast-1755` in
  [nged-substation-forecast](https://github.com/openclimatefix/nged-substation-forecast)) passed 24
  of 24 tests on the real bundle, with a worst gap of 3.31e-4 against the hard bound of 5e-4, and a
  lowest share of values within 2e-5 of 0.9993 against the required 0.95. These golden-test numbers
  are as reported by production's golden test run on the real bundle on 2026-12-14. They come from
  that run's printed output, not from a stored research file.
- **The calibration check could not decide.** The check was scored once, after every gate passed.
  The bundle is delivered to the serving session as the first production candidate, and its band is
  not validated.

### Data and input bugs found, and how each was corrected

**Seven faults surfaced, and each one was corrected without changing the scored numbers.**

- **Fold notes stored as a dictionary (found by the smoke test).** Experiment 807's fold notes store
  `zero_rows_removed` as a dictionary, `{"train": N, "stop": M}`. The code reads both keys (for fold
  2026-12-01, 50,712 training rows and 0 stopping rows). The smoke test caught the first version,
  which read the value as one integer.
- **Unit tests that passed for the wrong reason (found while adding `match=`).** The unit tests of
  the reference check removed rows from a fixture before perturbing it, so they passed because the
  row count failed and not because of the perturbed value. Adding `match=` to the failure tests
  showed it, and the tests now perturb a non-null row in place.
- **A device mismatch in a read-out test.** The test failed with a CPU and CUDA mismatch when the
  GPU was visible. The failure came from the test environment, because the real phase hides the GPU
  before it reads out, and the test now does the same.
- **A stale-run fixture that production's table could not reproduce.** The fixture was built from a
  run that production's weather table has since superseded. Production's golden test pins the run
  that the fixture names.
- **Three implementations that disagreed by 3e-5 at one origin.** At origin 2026-06-24 the stored
  fixture, the numpy reference, and the torch golden recomputation differed pairwise by about 3e-5
  at 3 of 2,839 daylight rows, all at the 1% level. The next subsection gives the cause and the
  rule.
- **The evidence floor counted night half-hours.** The pre-registered floor of at least 4 farms with
  observed power for at least half of their December half-hours was defined on all half-hours,
  although the cleaned power drops the night readings. No farm could reach half (the best share was
  0.361), so the floor fixed the verdict at `inconclusive` before the data were read. The scored
  numbers are unchanged.
- **The coverage chart's legend did not match its marks.** The legend lists orange and purple marks
  for the shares below q01 and above q99, but the plotting code draws both in blue. The chart is not
  published, and the lead-band table holds its numbers.

### The fixture comparison rule (pre-registered 2026-12-14, before the rerun)

**The tolerance of 2e-5 of `power_scale_mw` stayed, but a quantile that no implementation reproduces
to that tolerance on every row is held to a hard bound.** The first real run stopped at the export:
at origin 2026-06-24, A2 seed 311's 1% quantile differed from the stored fixture by 2.88e-5 in the
reference check, and production's golden test found 3.52e-5. At the worst row the mixture's weights
were 0.00999, 0.688, and 0.302. The smallest weight sat on the 0.01 level. A weight change of about
1e-7 (the float32 rounding in the A2 network's raw outputs) therefore moved the quantile by about
3e-5, so the quantile is ill-conditioned there. The raw outputs agreed to 2.6e-6, inside their
tolerance of 1e-4.

**The rule is the same in `reference_check.py` and in production's golden test.**

- For each quantile-valued column (each A2 seed and level, the A2 seed mean, each calibrator seed
  and level, the calibrator seed mean, the 13 calibrator quantile inputs `q50_frac` and `off_qXX`,
  and the contract megawatts), at each fixture origin, on the daylight rows where the A2 network and
  the calibrator ran, every value must be within 5e-4 of `power_scale_mw` on every row.
- On at least 95% of those rows, every such value must also be within 2e-5 of `power_scale_mw`.
- The rows above 2e-5 are listed (series, valid time, column, gap) and counted per origin in the
  check's output and in `manifest.json`.
- The `raw__` columns of the 13 calibrator inputs built from the A2 seed-mean quantiles take the
  same two-tier bound, with no unit translation, because the columns are already fractions of
  `power_scale_mw`.
- The `std__` columns are compared at an absolute 1e-5 against the standardisation of the recomputed
  inputs (A2) or of the stored `raw__` values (calibrator). All other input columns keep a relative
  1e-5.

**Excluding ill-conditioned rows cannot work, because no perturbation size separates the disagreeing
rows from the rest.** A rule that perturbed each of the 3 mixture weights by a relative 1e-5 and
excluded a quantile whose shift reached 2e-5 excluded 141 of 2,839 rows (4.97%) at origin 2026-06-24
and 17 of 1,587 (1.07%) at 2026-10-25, against a cap of 0.5% of an origin's rows. At a perturbation
of 1e-6, production's test excluded 0, 7, 0, and 0 rows, but the kept rows at 2026-06-24 still
failed. The float32 noise on the mixture weights (relative gap between torch and numpy float32
softmax weights, over 10 seeds and 4 origins, 204,930 weights) had a median of 1.1e-7, a 99th
percentile of 1.4e-6, and a maximum of 6.1e-6. The maintainer chose the hard bound, and the real
bundle passed it, with the counts of the reference-check bullet above.

## Method

### Architecture

- **Stage `weather_to_power` is arm A2 of experiment 795, with 10 seeds (310 to 319).** The 11
  inputs are the member-mean weather columns of the ensemble forecast (experiment 792) at serving
  and the 11 analysis-weather columns (CAMS and ERA5) at training. Each input is standardised by the
  mean and the population standard deviation of the training rows outside the 61-day stopping window
  (floor 1e-6), and is not divided by the scale.
- **The A2 target is cleaned power divided by `power_scale_mw`, and the output is a mixture of three
  Gaussians read at 13 delivery quantiles.** The levels are q01, q02, q05, q10, q20, q35, q50, q65,
  q80, q90, q95, q98, and q99.
- **Stage `calibrator` is arm V-clean of experiment 807, with 5 seeds (8070 to 8074).** The
  calibrator neural network has 21 inputs, `Linear(21, 32)`, SiLU, `Linear(32, 32)`, SiLU, and
  `Linear(32, 12)` with the last layer initialised to zero (2,156 parameters). Each of the 12
  outputs is a log2 scale factor `3 * tanh(z)` applied to one offset from the median, so the factor
  is `2^(3 * tanh z)`. The median is copied, the levels are sorted, and the result is clipped to [0,
  1.025 times `power_scale_mw`].
- **The 21 calibrator inputs, in order, are:** `q50_frac` (A2's median divided by `power_scale_mw`);
  `off_q01`, `off_q02`, `off_q05`, `off_q10`, `off_q20`, `off_q35`, `off_q65`, `off_q80`, `off_q90`,
  `off_q95`, `off_q98`, and `off_q99` (A2's quantile minus A2's median, divided by
  `power_scale_mw`); `ghi_sd`, `temp_sd`, `wind_sd`, and `pl_sd` (the standard deviation over the 51
  ensemble members of shortwave radiation, 2 m temperature, 10 m wind speed, and the physics-lite
  power of experiment 666, each after production's half-hourly upsampling); `lead_scaled` (hours
  since the run's 00 UTC `init_time`, divided by 348); `elevation_deg` (90 minus the pvlib apparent
  zenith at the end label minus 15 minutes); and `doy_sin` and `doy_cos` (the sine and cosine of the
  day of year times 2 pi / 366). The calibrator's inputs are standardised by the mean and the ddof-0
  standard deviation of its training rows, and cast to float32.
- **The cap is 1.025 times `power_scale_mw` on both stages,** applied to each seed's table and again
  after the seed mean, before the levels are sorted. Production's stored effective capacity is 2% to
  12% lower than `power_scale_mw`.
- **The calibrator runs on every half-hour whose apparent elevation at the end label minus 15
  minutes is above 0 degrees, and other half-hours get zero quantiles.** The climatology fallback
  covers only a run served on a later day, for end labels from 347.5 to 371.5 hours after the run's
  own `init_time`, clipped, sorted, and zero at night, and the calibrator is not applied there.
- **Only forecast information known at the run time enters a row.** Every weather input of a scored
  row comes from the row's own run, and the leakage gate checks it.
- **The bundle (format 2, named "Solar farm neural net v1", component kind `solar_farm_nn_v1`)
  holds** `components/solar_farm_nn_v1/weather_to_power/`, `.../calibrator/`, and
  `.../climatology/<time_series_id>.parquet`, plus `config.json`, `farms.json` (`power_scale_mw`,
  `altitude_m`, and `pressure_pa` per farm), `manifest.json`, `README.md`, `reference_check.py`, and
  fixtures for four origins (clear summer 2026-06-24, cloudy winter 2025-12-16, clock change
  2026-10-25, and stale run, origin 2026-12-06, served from the previous day's run) for both stages.
  The manifest records the SHA-256 of every file, `model_release` 0, the research commit, the pinned
  production commit, and the library versions (torch 2.15.0, numpy 2.5.5, polars 2.2.0, pvlib
  0.16.1).

### Training regime

- **A2 is refitted at 2026-12-01 on analysis weather, on experiment 808's extended inputs.** The
  refit uses 1,929,287 training rows, 20 epochs at most, and a stopping window of the last 61 days
  before the cut-off. Every training half-hour is before 2026-11-30 00:00 UTC and every training run
  is before 2026-12-01 00:00 UTC. The `refit_time_utc` and `training_cutoff_utc` of the manifest are
  both 2026-11-30T00:00:00Z, and the manifest's `training_cutoff_rule` states the rule in full. The
  refit month is 2026-12 and the release is named "refitted at 2026-12-01", while the data cut-off
  is the start of 2026-11-30: valid times before 2026-11-30 and runs before 2026-12-01 are trained
  on. `power_scale_mw` uses power up to 2026-11-30T23:30:00Z, which is before every scored valid
  time (from 2026-12-01), so it cannot leak into the December scores.
- **The calibrator trains on the forecasts of the 26 earlier monthly A2 refits, on purpose.** The
  rows are those forecasts for their own months (2024-10 to 2026-11), read at 13 levels. The
  calibrator never sees the shipped A2's forecasts of its own training period, because their
  residuals are narrower than real forecast errors. The early vintages trained on far less history
  than the release A2, so the calibrator corrects an average across vintages. A production refit of
  the calibrator needs an archive of each month's 13-level A2 forecasts.
- **The calibrator's rows for fold 2026-12-01 follow experiment 807's `split_fold` and horizon
  filter.** The stored fold summary (`release_summary.json`) gives 1,446,138 rows in total,
  1,359,342 training rows, and 82,068 stopping rows (the last 61 days), all before removing exact
  zeros. The training and stopping rows sum to 1,441,410, and the summary does not say what the
  other 4,728 rows are. `drop_zero_rows` removes 50,712 training rows and 0 stopping rows, the
  exact-zero readings with the sun at least 5 degrees above the horizon. A2's own training keeps
  those rows. A production refit cannot apply the horizon filter, and filtering on valid time before
  the cut-off alone would add about 3 run-days.
- **The calibrator minimises the pinball loss over the 13 levels, with early stopping on the
  stopping rows.** The 5 seeds (8070 to 8074) ran for 6, 9, 12, 8, and 6 epochs.
- **Compute was 0.101 GPU-process-hours (11 A2 fits, including the refit gate) and 0.043
  CPU-process-hours for the logged CPU jobs,** against stop lines of 1.0 and 3.0. Each A2 seed took
  about 33 seconds on the GPU.
- **The code of experiment 807 is the pull-request commit `cb90043ba`,** which `main` holds as
  `ffa3ab014` (the Python files differ only in docstrings and one test string). The manifest records
  both, and this experiment's own commit.

### Measurement

- **The scored rows are R0: every half-hour whose apparent elevation at the end label minus 15
  minutes is above 0 degrees, as in experiment 807.** A reading is inside the band when it lies
  between q05 and q95 inclusive. Every forecast is the five-seed calibrator mean after the ten-seed
  A2 mean, each capped at 1.025 times `power_scale_mw`.
- **The pre-registered set pools the runs of 2026-11-28 onward over six solar farms.** Rows with
  valid times from 2026-12-01 are scored from the runs of 2026-11-28 to 2026-11-30, and every
  December run through the last run with an observed first day. The release A2 forecasts all of
  them, because it is the only A2 that can. The run of 2026-11-27 is excluded because experiment
  807's score for 2026-11 holds it.
- **The metrics are the shares inside the band, below q01, below q05, above q95, and above q99, the
  share at the cap, daylight CRPS, the MAE of the median, and the mean band width,** in percent of
  readings or points of capacity as experiment 807 defines them. Intervals are 95% block bootstrap
  intervals with one day of valid time per block (14 blocks). The truth is the cleaned power of
  experiment 792's cleaning rule.
- **The pre-registered lines are a share inside the 5% to 95% band from 85% to 95%, and at most 1.5%
  above q99 and 1.5% below q01.** The verdict map checks floors first: `invalid` if a gate fails,
  `inconclusive` if fewer than 10 distinct valid days or fewer than 4 farms have observed power for
  at least half their December half-hours, then `supported`, `partly supported` (a share inside the
  band above 95% to 97% with the tails passing), `not supported`, and `inconclusive` (a share inside
  the band above 97%).
- **The benchmarks are the month-by-half-hour climatology of each farm's cleaned power (experiment
  785's `climatology()`) and experiment 807's stored back-test,** which are references and not
  tests. No arms are compared, so the page has no contrast and no climatology row.
- **The anonymisation rule is that farms carry anonymous labels in a private order, with no name,
  identifier, size, or dates of any farm's output.**

## Files

- `docs/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/result.md`: this write-up, with
  `fig1_loss_curves.svg` and `fig2_forecast_day_and_fortnight.svg` beside it.
- `ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/e00812_a2_release.py`: refits A2 at
  2026-12-01 (10 seeds), runs the refit gate and the 13-level read-out, and writes the time log.
- `e00812_calibrator_release.py`: the calibrator gate and the 5 calibrator fits (seeds 8070 to
  8074) on experiment 807's stored 13-level A2 tables.
- `e00812_december_inputs.py`: builds the ensemble inputs of the December runs and runs the overlap
  gate against experiment 808.
- `e00812_export_bundle.py`: writes the climatology tables, the fixtures, and the format 2 bundle,
  and compares production's sun position with pvlib (largest difference 1.4e-14 degrees).
- `e00812_bundle_reference_check.py` and the bundle's `reference_check.py`: recompute every fixture
  from the raw member file under the comparison rule above.
- `e00812_gates.py`, `e00812_scores.py`, and `e00812_phases.sh`: collect the seven gates, score the
  December check once and draw the figures, and run the phases in order. `e00812_common.py` holds
  the paths and constants, the write guard `safe_output`, and the private farm-label order,
  `e00812_smoke.sh` the smoke test, and the `test_e00812_*.py` files the unit tests. `HANDOVER.md`
  records the state of the work.
- Read, not written, under `data/ml-experiments/`: experiment 795's stored A2 tables and models,
  experiment 807's 13-level A2 tables and V-clean seed tables, experiment 808's `inputs/` and
  `ens_extended/`, and experiment 785's capacity-scale file and climatology tables.
- Written, private and never committed, to
  `data/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12/`: `a2/` (fits, models, levels, gates),
  `calibrator/` (models, losses, gate, `release_summary.json`), `december_inputs/`, `climatology/`,
  `bundle/` (the delivered bundle), `scores/december_check.json`, `gates.json`, `time_log.csv`,
  `charts/`, and `review/`.
