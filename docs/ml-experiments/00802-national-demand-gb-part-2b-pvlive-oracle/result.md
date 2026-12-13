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
  Anything else (not simple). (1) What gets stored: about 250 training chains of a neural network
  (2 arms at 3 seeds on the 37 months not in the screen, plus the 4 screen months, plus a 4-chain
  placebo), each of 2 steps, their forecasts for Great Britain and its 14 grid supply point (GSP)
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
  falls by at least half of K1's gap to the National Energy System Operator's (NESO's) own
  forecast.
prediction: >-
  Written before any fit. Experiment 799 measured K1's MAE at 752 MW and NESO's 09:00 UTC forecast
  at 650 MW, a gap of 102 MW. Prediction for `K1-O`: MAE 660 to 715 MW, which is 5% to 12% below
  K1's, so the oracle closes 36% to 90% of the 102 MW gap, with the best guess near 60%. The gain
  sits in the hours from 08:00 to 17:00 UTC, the sunniest tenth of days shows a larger gain than
  all days, and the evening peak shows a gain under 3%. `K1-Os` (a realistic solar forecast with
  the error NESO's own solar forecast makes) closes 10% to 40% of the gap. The placebo (the
  PV_Live column shuffled across days) moves K1's MAE by less than 2%.
decision_rule: >-
  Three planned contrasts share a 98.33% interval (Bonferroni across 3), from 20,000 resamples of
  whole calendar months of target days and the seeds 0, 1, and 2, through
  `studies.bootstrap.bootstrap_difference_at_level`. C1 is `K1-O` minus K1, C2 is `K1-O` minus
  NESO's 09:00 UTC forecast, C3 is `K1-Os` minus K1. The share of the gap closed is (K1 - `K1-O`)
  / (K1 - NESO), computed on the same 41 months, with its month-block bootstrap interval. The
  interpretation rule is written before any fit. If the share's interval lies wholly above 50%,
  solar is a main driver of the gap and the verdict is `supported`. If the interval lies wholly
  below 20%, solar is not the main driver and the verdict is `refuted`. If the point estimate lies
  from 20% to 50%, or the interval straddles a boundary, solar is a partial contributor and the
  verdict is `partly supported` (point estimate from 20% to 50%) or `inconclusive` (interval
  straddles a boundary and the point estimate is outside 20% to 50%). The threshold is the
  maintainer's, from the brief, and the experiment gates no production change: the oracle is never
  a candidate.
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
Solar's PV_Live service estimates actually happened in each hour of the forecast day. The extra input
is a deliberate cheat, because no forecast knows it at 09:00 UTC on the day before. If K1's error
falls by a lot, solar generation is a main reason K1 trails the National Energy System Operator's
(NESO's) forecast. If the error barely moves, solar generation is not the hard part. We thank NESO,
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
- **Everything else is experiment 799's.** The 41 monthly folds (January 2023 to May 2026), the 09:00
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
area (about 1,000 requests, each checkpointed), writes `data/ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/inputs/pv_live/`,
and follows the `data-download` skill: one chunk measured first, the real parameter names (`pes_id`,
`start`, `end`, `extra_fields=installedcapacity_mwp,capacity_mwp`), a generated README, and a lineage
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
- **`K1-O`:** K1 plus `pv_live_generation_mw` and `pv_live_load_factor`, as above, 3 seeds, 41 folds.
- **`K1-Of` is dropped.** The brief asks for an arm given the oracle only in daylight hours. PV_Live
  reports exactly zero at night, which the validation step checks, so `K1-Of`'s inputs would equal
  `K1-O`'s and the arm would repeat `K1-O`. The write-up says so.
- **`K1-Os`:** K1 plus the same two columns, each multiplied by a lognormal error. The error's
  spread equals the spread of NESO's own embedded-solar forecast against PV_Live, measured in the
  same months, so the arm shows how much a solar forecast as good as NESO's would help. The error
  has two parts, because real forecast errors are correlated across the hours of one day (one cloudy
  day is wrong at every hour). From NESO's forecast issued at or before 09:00 UTC on the day before,
  and PV_Live, over the hours in which PV_Live exceeds 5% of capacity, the code computes the log of
  forecast over PV_Live. It removes the mean (NESO's embedded solar and PV_Live differ in
  definition, so a level offset is not a forecast error), splits the variance into a day-level part
  (each day's mean over its daylight hours) and an hourly part (the rest), and draws one day factor
  and one hourly factor per row from fixed seeds. The draws are fixed per date and series, so every
  fold sees the same noisy value for a given hour, in training and in scoring. Those spreads use all
  41 months, including each fold's test month. That uses test-month data to set one noise level, which
  cannot leak a demand value, and the page states it. The 15-series rows share the day factor of the
  national row, because a cloudy day is cloudy everywhere in a region and the groups tile the country.
- **`K1-Op`, a placebo control:** `K1-O` with `pv_live_*` shuffled across days within the same
  calendar month (each date keeps its own hour profile of another date), 1 seed, on the 4 screen
  months. The network sees a solar-shaped input that tells it nothing about its own day. K1's MAE
  must not move beyond the placebo's interval; a move would mean the extra columns change the
  network's behaviour for a reason other than information.
- **Why not more arms:** an oracle for wind, for the day's temperature, or for demand lags is a
  different question. Nothing else in the brief asks for it.

### Contrasts, thresholds, and decisions

| Contrast | Difference | Prediction | Decision |
|---|---|---|---|
| C1 | `K1-O` minus K1 | MAE 5% to 12% below K1's | Size of the gain from perfect solar; reads in MW and as a share |
| C2 | `K1-O` minus NESO's 09:00 UTC forecast | `K1-O` 0% to 10% above NESO's | Whether perfect solar alone reaches NESO |
| C3 | `K1-Os` minus K1 | MAE 1.5% to 6% below K1's | How much a realistic solar forecast would help |
| Share | (K1 - `K1-O`) / (K1 - NESO) | 36% to 90%, near 60% | The interpretation rule decides the verdict |

The thresholds are zero for every contrast, because the oracle never ports to production and no
pipeline step is weighed; only the share's reading sets the verdict. Experiment 799 found that
adding or removing one input column moved K1's MAE by up to 3% on the four screen months, with a
paired interval of about ±30 MW, so a gain under about 4% is not resolved on the screen alone, and
the full 41 folds resolve smaller effects (the like-pair half-width in experiment 799 is the guide).
The page prints the measured half-widths.

**Slices, as in experiment 799, with three added.** The slices are the hours of the day (one per
hour), the evening peak (the 17:00 to 19:00 UTC rows), winter (December to February), the coldest
tenth of days, and the sunniest tenth of days. The sunniest tenth is the top decile of the day's
total PV_Live energy within each calendar month, so every season has sunny days in it; PV matters
most in the middle of a sunny day. A sunniest-day gain is worth reading beside the all-days gain.

### Interpretation rule and the verdict mapping

- **Closes more than half of the gap (interval wholly above 50%):** solar is a main driver of K1's
  gap to NESO. Verdict `supported`.
- **Closes less than 20% (interval wholly below 20%):** solar is not the main driver. Verdict
  `refuted`, and the take-home message says the next experiment should look at the demand itself
  (the lags, the calendar, the level) and not at solar.
- **Closes 20% to 50%:** solar is one of several contributors. Verdict `partly supported` when the
  point estimate is in this range; `inconclusive` when the interval straddles a boundary and the
  point estimate is outside this range.
- **A positive control must pass first:** `K1-O`'s MAE in daylight hours (08:00 to 17:00 UTC) must
  be below K1's in each of the four screen months. If it is not, the extra columns do not reach the
  network and the run stops for an audit, because a null oracle that is really a bug looks the same
  as a null result.
- **K1 beats NESO under the oracle:** if `K1-O` is below NESO's MAE, the page says so and reads it
  against the rule above without changing it.

Every number printed before the final scoring is labelled interim.

### Stages, stop lines, and GPU-process-hours

**The experiment runs in two stages, and stops at 5 GPU-process-hours.** The estimate is 0.012
GPU-process-hours per chain, from experiment 799's measured 20 to 25 seconds for each chain of K1
and the brief's estimate; the first chain of each stage is timed against the estimate before the
rest start.

| Stage | Content | Chains | Estimate | Stop line | Starts when |
|---|---|---|---|---|---|
| A, screen | `K1-O` and `K1-Os` on the 4 screen months (3 seeds); `K1-Op` (1 seed) | 12 + 12 + 4 | 0.34 | 1 | Plan reviewed, code reviewed, smoke test passed, PV_Live validated |
| B, full window | `K1-O` and `K1-Os` on the other 37 months | 111 + 111 | 2.7 | 4 | Stage A passes its gate |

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
- **No PV_Live value enters a lag.** The oracle column is the target hour's own value, not a lagged
  one; the day and week lags remain experiment 799's. A test asserts that no lag column differs from
  experiment 799's.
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
in daylight hours for K1, `K1-O`, and NESO; and the error by hour of day for K1, `K1-O`, `K1-Os`,
and NESO, with smoothly interpolated weather and no flat holds, so the forecasts look believable.
Each figure and table carries "oracle". The tone toward NESO, Elexon, and Sheffield Solar is
collegial.

## Files

- `ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/` (planned): `e00802_fetch_pv_live.py`
  (the download), `e00802_inputs.py` (the oracle columns, the noise, and the shuffle), the chain
  and launcher wrappers around experiment 799's, `e00802_score.py` (contrasts, share, slices), and
  the report scripts.
- `ml-experiments/00799-national-demand-gb-part-2-k1-network/` (imported, not edited): the world
  builder, network, chain, launcher, scorer, and look-ahead script of [experiment
  799](../00799-national-demand-gb-part-2-k1-network/result.md).
- `data/ml-experiments/00799-national-demand-gb-part-2-k1-network/` (read): `chains/k1/`, `tables/`,
  and `scores/final.json`.
- `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/` (read): the NESO
  forecast tables and the embedded-forecast archive.
- `data/ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/` (written): `inputs/pv_live/`,
  chains with models, loss histories, and predictions, and the scores.
