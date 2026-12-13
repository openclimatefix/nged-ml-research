---
id: "00802"
slug: national-demand-gb-part-2b-pvlive-oracle
title: >-
  If we hand the K1 demand neural network the solar generation that actually happened, how much of
  its error in forecasting Great Britain's national demand disappears?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned
date: 2026-12-13
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: about 258 training chains of a neural network
  (2 arms at 3 seeds on 41 months, and a 12-chain placebo on the 4 screen months), each of 2 steps,
  their forecasts for Great Britain and its 14 grid supply point (GSP)
  groups, the new PV_Live table, and the scores, all private. (2) More than one defensible design:
  yes (which half-hours form an hour, whether to give the regional rows their own regional solar,
  how correlated the noise of the realistic arm is), so each choice is fixed below. (3) Spans code
  whose callers cannot be named without searching: yes; the code imports experiment 799's world
  builder, chain, and scorer. New fit code (one added input column), so the full review tier.
hypothesis: >-
  K1 (experiment 799's network, which forecasts Great Britain's next-day national demand at 09:00
  UTC on the day before) is held back mainly by not knowing the next day's embedded solar
  generation. If K1 is given Sheffield Solar's PV_Live estimate of the solar generation that
  actually happened in each target hour (an oracle, so never a forecast), the MAE of its median
  falls by at least 51 MW, half of K1's measured gap to the National Energy System Operator's
  (NESO's) own forecast. The gap is a yardstick only: NESO's forecast does not know the next day's
  solar either, so the oracle measures how much of K1's error comes from solar, not why K1 trails
  NESO.
prediction: >-
  Written before any fit. Experiment 799 measured K1's MAE at 752 MW and NESO's 09:00 UTC forecast
  at 650 MW, a gap of 102 MW. Prediction for `K1-O`: MAE 660 to 715 MW, which is 5% to 12% below
  K1's, so the oracle closes 36% to 90% of the 102 MW gap, with the best guess near 60%. The gain
  sits in the hours from 08:00 to 17:59 UTC, the sunniest tenth of days shows a larger gain than all
  days, and the evening peak (the 17:00 local-time hour, as in experiment 799) shows a gain under
  3%. `K1-Ns` (NESO's real solar forecast) closes 15% to 40% of the gap. The placebo (the PV_Live
  column taken from another year's same day of the month) moves K1's MAE by less than 2%. `K1-Ns`,
  K1 plus NESO's real embedded solar forecast, cuts K1's MAE by 3% to 8%: experiment 799's
  `neso-embedded` control (NESO's solar and wind forecasts together, four screen months) cut it by
  47 MW, about 7%, with an interval of -90 to -3.5 MW.
decision_rule: >-
  Three planned contrasts share a 98.33% interval (Bonferroni across 3), from 20,000 resamples of
  whole calendar months of target days and the seeds 0, 1, and 2, through
  `studies.bootstrap.bootstrap_difference_at_level`. C1 is `K1-O` minus K1, C2 is `K1-O` minus
  NESO's 09:00 UTC forecast, C3 is `K1-Ns` minus K1. The verdict reads C1 in MW against two lines
  fixed before any fit, at half and at one fifth of the 102 MW gap that experiment 799 measured (so
  the lines do not move with the bootstrap of the gap): `supported` when C1's upper bound is below
  -51 MW, `refuted` when C1's lower bound is above -20 MW (each bound is the bootstrap's and the t
  interval's, and both must clear the line), `partly supported` when neither holds and the point
  estimate lies from -51 to -20 MW, and `inconclusive` otherwise. The share (K1 - `K1-O`) / 102 MW
  is printed for the national row, with C1's interval scaled by 102 MW, and the page also gives the
  gain as a share of K1's own MAE over the daylight hours. The thresholds are the maintainer's, from
  the brief; the experiment gates no production change, because the oracle is never a candidate.
benchmark: >-
  K1 (experiment 799's chains `k1`, same folds and seeds), K1-L (experiment 799's level-corrected
  arm), NESO's National Demand Forecast at 09:00 UTC, and experiment 793's `GK`, all read from
  stored files.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the MAPE, the MAE normalised by mean
  demand, the 11-quantile score, and the coverage and pinball loss at the 1%, 5%, 95%, and 99%
  quantiles beside it, as in experiment 799.
---

**This page is the plan of GB part 2b of the GB national demand series, written before any fit.**
Every table and figure it produces carries the word "oracle". We ask how much of K1's error in
forecasting Great Britain's next-day electricity demand comes from not knowing the next day's solar
generation. K1 is the neural network behind our Primary substation demand forecast, and [experiment
799 (GB part 2: the K1 network)](../00799-national-demand-gb-part-2-k1-network/result.md) trained it
on Great Britain's demand. We rerun K1 with one extra input: the solar generation that Sheffield
Solar's PV_Live service estimates actually happened in each hour of the forecast day. The extra
input
is a deliberate cheat, because no forecast knows it at 09:00 UTC on the day before. If K1's error
falls by a lot, solar generation is a main part of K1's error. If the error barely moves, solar
generation is not the hard part. The National Energy System Operator's (NESO's) forecast does not
know the next day's solar either, so we use NESO's MAE only as a yardstick for the size of the
fall, and a second arm gives K1 NESO's own solar forecast to show what a realistic forecast helps.
We thank NESO,
Elexon, and Sheffield Solar for publishing the demand, forecast, and solar data this experiment
reads.

## Plan

### What is new against experiment 799

- **One input is added to K1's rows, and nothing else changes.** Each row is one series in one
  target hour, as in experiment 799 (the national series and 14 GSP groups, pooled). The oracle adds
  two columns to the weather encoder's inputs, in the way experiment 799's `neso-embedded` control
  added NESO's embedded forecasts: `pv_live_generation_mw` (PV_Live's generation for the row's own
  region, which is the national series for the Great Britain row and the group's licence area for a
  group row) and `pv_live_load_factor` (that generation divided by the region's `capacity_mwp`).
  Each is the mean of the two half-hours that form the target hour, grouped as experiment 793 groups
  half-hours into `national_hourly.parquet`. PV_Live labels a half-hour by its end, so the code
  subtracts 30 minutes first, as `data-processing.md` says.
- **Training rows get the same column.** A network trained on the oracle must see the oracle during
  training, so every training row carries PV_Live's value for its own target hour. This is
  deliberate: the oracle is a test of what the network does with exact solar, not a forecast.
- **Everything else is experiment 799's.** The 41 monthly folds (January 2023 to May 2026), the
  09:00
  UTC origin, the 3 seeds, the two-step recipe, the 100-epoch first step, the ENS and calendar
  columns, the capacity columns, the day and week demand lags, and the scorer. Experiment 799's
  chains for K1 are the reference, so the reference is not refitted.

### The PV_Live data, and a blocker the plan resolves with a download

**The national and GSP-group series are not on disk, so the experiment downloads them first.**
The checked folders are `data/studies/downloads/market/pv_live/` (NGED's four licence areas, 2025-09
to 2026-09 only) and `.../pv_live_gsp/` (two GSPs). Neither covers the national series or the other
10 groups, and neither covers 2020-10 to 2025-08. The PV_Live v4 API is public and its `pes_list`
holds the national series (`pes_id` 0) and 14 licence areas, which are the 14 GSP groups. A new
script, `e00802_fetch_pv_live.py`, fetches the 15 series for 2020-10-01 to 2026-05-31 by month and
area (about 1,000 requests, each checkpointed), writes `data/ml-experiments/00802-national-demand-
gb-part-2b-pvlive-oracle/inputs/pv_live/`,
and follows the `data-download` skill: one chunk measured first, the real parameter names (`pes_id`,
`start`, `end`, `extra_fields=installedcapacity_mwp,capacity_mwp`), a generated README, and a
lineage
note. The `data-validation` skill's checklist then runs on it: gaps, duplicate keys, nulls, the hour
profile (the daily maximum must fall at 12:00 UTC in June, which exposes a label error), night
values (they must be exactly zero, which `K1-Of` below relies on), capacity steps, and the sum of
the 14 areas against the national series. PV_Live's page states CC BY 4.0, credited to Sheffield
Solar; the `pv_live_gsp` README of an earlier download records the same wording, and the fetch
script's README quotes the page's text and date when it runs. A download that PV_Live refuses, or
that finds the licence terms changed, stops the experiment and goes to the manager. The training
window starts at experiment 799's first training row, and the plan checks coverage of 2020-10 to
2026-05: any missing training month, or more than 0.1% missing half-hours in a month, is reported
to the manager before the experiment goes on. The download holds PV_Live's latest revisions, not
the values first published, which is acceptable for an oracle and is stated on the page.

### Arms

- **`K1`:** the reference, experiment 799's `k1` chains and forecasts, read as stored.
- **`K1-O`:** K1 plus `pv_live_generation_mw` and `pv_live_load_factor`, as above, 3 seeds, 41
  folds.
- **`K1-Of` is dropped.** The brief asks for an arm given the oracle only in daylight hours. PV_Live
  reports exactly zero at night, which the validation step checks, so `K1-Of`'s inputs would equal
  `K1-O`'s and the arm would repeat `K1-O`. The write-up says so.
- **`K1-Ns`, replacing the synthetic noisy arm:** K1 plus NESO's real embedded solar forecast for
  the target hour, from the newest issue at or before the origin (`embedded_solar_forecast_gw` of
  experiment 799's `embedded_09utc.parquet`, solar only), 3 seeds, 41 folds. The brief proposed
  multiplying PV_Live by a lognormal error with NESO's spread, to show what a realistic solar
  forecast would help. NESO's real forecast does that with the real error, including its
  correlation across the hours of one day and its bias, and costs no modelling of the noise.
  Experiment 799's `neso-embedded` control already cut K1's screen-month MAE by about 7% with solar
  and wind together. The arm's rows and fits differ from that control only by dropping the wind
  column. The page also reports the spread of NESO's solar forecast against PV_Live, by hour of
  day, over the daylight hours.
- **`K1-Op`, a placebo control:** `K1-O` with the PV_Live columns of each date replaced by those of
  the same calendar month and day of the month in another year, the same donor year for all 15
  series, in training and test rows alike, 3 seeds (each seed shuffles the donor years with its own
  random order), on the 4 screen months. A donor is never in the row's own year, so no lag slot (the
  day lag and the week lag reach back up to 15 days) can read the true PV_Live of the row's own
  target hour, and the look-ahead check counts the lit rows where it does and requires zero. The
  network sees a solar-shaped input that tells it nothing about its own day. Its paired difference
  from K1 (3 seeds against K1's 3 seeds, 95% interval over the weeks) is reported and is not a gate;
  a placebo that moves K1's MAE by more than 5% stops the run for an audit, because it would mean
  the extra columns change the network's behaviour for a reason other than information.
- **Reference arms for the write-up:** K1-L (experiment 799's level-corrected arm) appears in the
  error-by-hour plot and the slice table as a second reference, and in no contrast.
- **Why not more arms:** an oracle for wind, for the day's temperature, or for demand lags is a
  different question. Nothing else in the brief asks for it.

### Contrasts, thresholds, and decisions

| Contrast | Difference | Prediction | Decision |
|---|---|---|---|
| C1 | `K1-O` minus K1 | MAE 5% to 12% below K1's | Size of the gain from perfect solar; reads in MW and as a share |
| C2 | `K1-O` minus NESO's 09:00 UTC forecast | `K1-O` 0% to 10% above NESO's | Whether perfect solar alone reaches NESO |
| C3 | `K1-Ns` minus K1 | MAE 3% to 8% below K1's | How much NESO's own solar forecast would help |
| Share | (K1 - `K1-O`) / 102 MW, national row | 36% to 90%, near 60% | Printed for the reader; the verdict reads C1 in MW |

The thresholds are zero for every contrast, because the oracle never ports to production and no
pipeline step is weighed; only the share's reading sets the verdict. Experiment 799 found that
adding or removing one input column moved K1's MAE by up to 3% on the four screen months, with a
paired interval of about ±30 MW, so a gain under about 4% is not resolved on the screen alone, and
the full 41 folds resolve smaller effects (the like-pair half-width in experiment 799 is the guide).
The page prints the measured half-widths.

**Slices, as in experiment 799, with three added.** The slices are the hours of the day (one per
hour), the evening peak (the 17:00 local-time hour, as in experiment 799), winter (December to
February), the coldest tenth of days, and the sunniest tenth of days. The sunniest tenth is the top
decile of the day's total PV_Live energy within each calendar month, so every season has sunny days
in it; PV matters most in the middle of a sunny day. A sunniest-day gain is worth reading beside the
all-days gain.

### Interpretation rule and the verdict mapping

NESO's forecast does not know the next day's solar either, so the oracle removes solar error that
NESO's forecast shares, and `K1-O` could close more than 100% of the gap while K1 handles solar as
well as NESO does. The rule therefore reads C1 as how much of K1's error is solar, and `K1-Ns`
(C3) with C2 as the answer to whether a realistic solar forecast would close the gap to NESO.

- **C1's upper bound below -51 MW (bootstrap and t bounds both):** solar is a main part of K1's
  error. Verdict `supported`.
- **C1's lower bound above -20 MW (bootstrap and t bounds both):** solar is not a main part. Verdict
  `refuted`, and the take-home message says the next experiment should look at the demand itself
  (the lags, the calendar, the level), not at solar.
- **Neither, and the point estimate from -51 to -20 MW:** solar is one of several contributors.
  Verdict `partly supported`.
- **Otherwise:** `inconclusive`.
- **A positive control must pass first:** pooled over the four screen months, `K1-O`'s MAE in the
  daylight hours (08:00 to 17:59 UTC) must be below K1's, and below K1's in April and July
  separately; January has too little solar to require it. If it is not, the extra columns do not
  reach the network and the run stops for an audit, because a null oracle that is really a bug looks
  the same as a null result.
- **K1 beats NESO under the oracle:** if `K1-O` is below NESO's MAE, the page says so and reads it
  against the rules above without changing them.

Every number printed before the final scoring is labelled interim.

### Stages, stop lines, and GPU-process-hours

**The experiment runs in two stages, and stops at 5 GPU-process-hours.** The estimate is about
0.011 GPU-process-hours per chain, from experiment 799's `time_log.jsonl` (a mean of 32 seconds per
chain in its stage B, at most 45, and 45 seconds in its stage A); 258 chains take about 2.9 hours.
The first chain of each stage is timed against the estimate before the rest start.

| Stage | Content | Chains | Estimate | Stop line | Starts when |
|---|---|---|---|---|---|
| A, screen | `K1-O`, `K1-Ns`, and `K1-Op` on the 4 screen months (3 seeds each) | 36 | 0.4 | 1 | Plan reviewed, code reviewed, smoke test passed, PV_Live validated |
| B, full window | `K1-O` and `K1-Ns` on the other 37 months | 222 | 2.5 | 4 | Stage A passes its gate |

**The futility gate of stage A** advances unless more than 5% of chains fail, or the positive
control above fails, or the placebo moves K1's screen MAE by more than 5%. It does not stop the
experiment because `K1-O` shows a small gain: a small oracle gain is the result the experiment is
asking about, and the 41 folds are cheap enough to resolve it. The chains run one process at a time
on the GPU, in one `systemd-run --user` unit with `MemoryMax=12G`, cores 14-19 set with `taskset`,
`.venv/bin/python` and not `uv run`, one-thread BLAS, and torch 2.15.0. The scorer streams one fold
at a time, with peak memory about 2 GB (one fold, 11 quantiles, 3 seeds, 15 series, 744 hours),
and the write-up records the measured peak.

### Look-ahead rules, each asserted row by row by a test

- **The only post-origin input is the PV_Live pair.** Every other column of a `K1-O` row is
  compared with the same row of experiment 799's K1: a test hashes each non-PV_Live column of the
  stored rows and asserts equality with the K1 rows, so the check proves that nothing else changed.
  The look-ahead script then lists the two PV_Live columns, and only those, as post-origin, and its
  output is the sentence the page prints.
- **Experiment 799's rules keep holding** (INDO and NESO's forecasts, ENS runs, regional inputs,
  ERA5-free training rows), each asserted by experiment 799's look-ahead script, which the new
  script calls on the unchanged columns.
- **PV_Live also reaches the network through the lag slots, and the plan states that channel.**
  Experiment 799's `add_weather` columns enter `layout.expected`, and `expected_table` gives each
  lag slot the column's value at the lag's own hour (the same hour a day and a week earlier). Those
  hours precede the origin, so no look-ahead results, but the network gets PV_Live's past values
  too. A test asserts that every `*_lag_time` that `expected_table` reads for a PV_Live column is at
  or before the origin, and that the lag columns of the demand itself equal experiment 799's. The
  page says which channel carries the gain only if a variant that masks the lagged PV_Live values
  is run; it is not planned.
- **A tested mapping joins PV_Live to the series.** PV_Live's `pes_id` 10 to 23 map to GSP group
  letters through its `pes_list` (the numbers do not follow the letters), and a test asserts all 14
  groups of `GB_REGIONS` are matched exactly once.
- **The 14 group series are not weighted by a shortcut.** `K1-O`'s regional rows read their own
  region's generation; the experiment does not rescale the national value by a share.
- **Declared exception:** the PV_Live revisions are the latest, made after the target day, which
  only strengthens an oracle.

### Standing practices

The experiment follows the `ml-experiment` skill's standing practices, with these exceptions.
It does not clean for `substation_zero` or cut D15 and D18, because the target is national demand,
as in experiment 799. It saves every fitted network and its loss history, writes a per-phase time
log with each job's device, sends the manager a "fits starting" line before stage B, and plots the
training and validation loss against epoch for one fold and seed of each arm. Every phase refuses to
start without its review marker. The reviews are: an Opus review of this plan before any code runs;
the full tier's Opus code review, fixed-code review, and smoke-test review, recorded by the manager;
a real-environment smoke test of every arm for one epoch on the GPU and the real files (outputs in
a scratch folder, validation rows only); a review of the write-up against the printed report; an
audit when a trigger of the skill fires; and a prose review. A test asserts that every attribute
imported from experiment 799's modules exists.

**The advice of earlier experiments the plan follows:** experiment 799's design (one pooled
network, the origin and the recipe), experiment 779's advice to read the level (`K1-L` stays a
reference), and `data-processing.md`'s PV_Live entries (end-of-half-hour label, latest revisions,
coverage per window). The plan departs from none of them.

### The write-up lists

Every input bug found, how it was detected, and how it was corrected; every data source with its
licence (Elexon, NESO, and Sheffield Solar's PV_Live under CC BY 4.0); the monthly differences of
each planned contrast; plots of predicted against actual demand for a sunny week and a cloudy week
in daylight hours for K1, `K1-O`, and NESO; and the error by hour of day for K1, `K1-O`, `K1-Ns`,
K1-L (experiment 799's level-corrected arm, kept as a second reference), and NESO, with smoothly
interpolated weather and no flat holds, so the forecasts look believable.
Each figure and table carries "oracle". The tone toward NESO, Elexon, and Sheffield Solar is
collegial.

## Files

- `ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/` (written):
  `e00802_fetch_pv_live.py` downloads PV_Live's 15 areas, and `e00802_validate_pv_live.py` runs the
  data-validation checks on the download. `e00802_settings.py` holds the arms, stages, and verdict
  lines, `e00802_paths.py` and `e00802_gate.py` the import folders and review markers, and
  `e00802_inputs.py` the oracle columns, the placebo shuffle, and the look-ahead audit.
  `e00802_lookahead.py` runs that audit on the real rows. `e00802_chain.py` fits one chain,
  `e00802_launch.py` runs a stage, and `e00802_score.py` scores the screen and the full window.
  `test_e00802_code.py` holds the CPU tests.
- `ml-experiments/00799-national-demand-gb-part-2-k1-network/` (imported, not edited): the world
  builder, network, chain, launcher, scorer, and look-ahead script of [experiment
  799](../00799-national-demand-gb-part-2-k1-network/result.md).
- `data/ml-experiments/00799-national-demand-gb-part-2-k1-network/` (read): `chains/k1/`, `tables/`,
  and `scores/final.json`.
- `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/` (read): the NESO
  forecast tables and the embedded-forecast archive.
- `data/ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/` (written):
  `inputs/pv_live/`,
  chains with models, loss histories, and predictions, and the scores.
