---
id: "00758"
slug: gsp-level-steps-across-connected-substations-part-1
title: >-
  When one of the two grid supply points (GSPs) shows a large persistent step in its power, do the
  other GSP, the bulk supply points (BSPs) below it, and the Primary substations below those BSPs
  show the matching step?
theme: lsc-detectors
also_relevant_to:
  - hierarchy-and-pooling
status: finished
date: 2026-12-05
kind: other
size: >-
  Medium, a descriptive data look, revised after the Opus plan review, before any step was
  listed. (1) Stored: small private tables and the source tables of the
  figures under data/ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/
  only (well under 1 GB). (2) More than one detector would defensibly find the steps, so the
  detector, its thresholds, and its sensitivity grid are fixed below before any step is listed. (3)
  Callers: this folder's scripts only, which read `studies.sources`, `studies.power`, and
  `studies.anonymise`; nothing imports them. (4) Serving path and degradation rule: not touched.
  (5) Contracts and data: read only. CPU only, no model fit, no GPU. Reviews: Opus plan review,
  Sonnet code review, Opus results review, Sonnet write-up review, Sonnet prose review.
hypothesis: >-
  A large persistent step in a GSP's power is, in most cases, a movement of load between circuits
  (a switching event) and is visible below the GSP: the one metered BSP below the GSP steps in the
  same direction at the same time, and one or more Primaries below that BSP step with it. A step
  that is mirrored at the other GSP (same time, similar size, opposite sign) is a transfer of load
  between the two GSPs' areas.
prediction: >-
  Written before any step is listed, and revised after the plan review. (P1) At least 60% of the
  large GSP steps have a same-sign step at the BSP below that GSP, within 3 days and above the BSP's
  own threshold, where the BSP has data (a timing test; the BSP's share of the GSP's megawatts is
  reported but is not a pass mark, because each GSP has one metered BSP and most of the GSP's flow
  is unmetered). (P2) At the BSP steps found from the bottom up (tier B), the Primaries below the
  BSP that step in the same direction carry a median of at least 50% of the BSP's step, counting the
  MW-metered Primaries only. (P3) Fewer than 25% of the large GSP steps have a mirror at the other
  GSP, and that rate is above the circular-shift null's rate by at least a factor of 2. (P4) In the
  circular-shift null, the share of the real GSP step dates at which the BSP shows a same-sign step
  is under 20%, so a matched step is not a coincidence. (P5) Among the steps that Switching Logs.xlsx
  labels as confirmed switching, the donor and receiver Primaries step in opposite directions by a
  similar number of MW at least as often as not. The prediction can fail at each point.
decision_rule: >-
  A descriptive look has no gain threshold, because no change is proposed for production. The page
  reports each of P1 to P5 as held or not held, with the count of steps (not an interval that
  assumes independent dates). The verdict is `supported` if P1 and P4 hold and P5 holds or has no
  labelled steps to test, `partly supported` if P1 holds but P4 does not, `refuted` if P1 fails, and
  `inconclusive` if fewer than 6 large GSP steps are found altogether (the verdict then rests on
  tier B).
benchmark: >-
  The circular-shift null: each connected substation's level series is shifted by a random whole
  number of days of at least 30 (wrapping around), 1,000 times, and the same detection and matching
  rule is applied at the real step dates and signs.
row_set_id: >-
  Not applicable: no forecast is scored. The rows are all half-hours that survive the cleaning
  rules below.
metric: >-
  Step size in MW (median of the days after the step day minus the median of the days before), and
  in points of capacity (percent of the series' effective capacity). Share of a step accounted for
  by a group of connected substations, in per cent.
verdict: refuted
best_arm: >-
  Not applicable: no arms. The headline is that 0 of the 9 large GSP steps with data at the BSP
  below show a step at that BSP.
headline: >-
  None of the 19 candidate GSP steps (76 to 266 MW) shows at the BSP below it (0 of 9 with BSP
  data), none of the 11 testable ones is mirrored at the other GSP, and the BSP steps (10 to 16
  MW) are spread thinly over the Primaries, with no Primary moving the opposite way.
lessons: >-
  Wind noise at the GSPs is far larger than the flow of the one metered BSP below each GSP, so a
  GSP step cannot be traced to the metered BSP and Primaries. A BSP step that its Primaries
  share is not evidence of switching, because the other BSP's Primaries share it too.
take_home_message: >-
  Looking at the substations below a grid supply point does not explain its large steps. The steps
  are 76 to 266 MW, which is more than the whole range of flow of the one metered bulk supply point
  below each, so they arise in the part of the area that these data do not meter. The 10 to 16 MW
  steps at the bulk supply points are spread over the Primaries with none moving the opposite way,
  which fits a change in weather or demand and not load moved between circuits.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Detect load-shift events at the Primaries and the bulk supply points, never at the grid supply
    points, because the grid supply points' wind-driven flow has a robust 28-day step spread of 25
    to 51 MW against steps of 10 to 16 MW at the bulk supply points (calibration table).
  - >-
    Do not use a match in the switching log within 3 days as a label for a step, because it fires
    within 3 days of 88% of random dates below Walpole and 80% below Bicker Fen (log null).
  - >-
    Compare a bulk supply point's step with the Primaries of the other bulk supply point as well
    as with a circular-shift null, because 6 of the 14 steps are shared by the other bulk supply
    point's Primaries (tier B).
  - >-
    Test the wind hypothesis for the grid supply point steps against the settled output of the
    Balancing Mechanism wind farms (public data, which may be shown with names), before
    attributing a grid supply point step to switching (Interpretation).
---

**We asked whether the other grid supply point, the bulk supply points, and the Primary substations
below them explain the large steps at the two grid supply points (GSPs) that we forecast.** The GSPs
are Walpole 132kV (series 27) and Bicker Fen 132kV (series 28), and each has one metered bulk supply
point (BSP) below it. We found every large persistent step in the GSPs' daily power from 2019-12 to
2026-12-05 (a step is a change in the median of 28 days either side of a day). We then looked for
the same step at the other GSP, at the BSP, and at the Primaries, and we compared each match with a
null made by shifting each substation's series by a random whole number of days. Separately, we
found the steps at the BSPs and looked at the Primaries below them. The answer is that the metered
substations explain none of the GSP steps, and this look cannot say what the GSP steps are. All
findings use hindsight, because every step is found with readings from both sides of it.

**Take-home message: looking at the substations below a GSP does not explain its large steps.** The
GSP steps are 76 to 266 MW. The BSP below each GSP has a 1st to 99th percentile range of flow of
only 57 to 66 MW, so the steps
arise in the part of each GSP's area that these data do not meter. The 10 to 16 MW steps at the BSPs
are spread thinly over the Primaries, with no Primary moving the opposite way, and the other BSP's
Primaries share most of the matches. That fits a change in weather or demand and not load moved
between circuits. Verdict under the pre-registered rule: `refuted`, because prediction P1 failed.

## Answers to the four questions

- **Is a GSP step mirrored at the other GSP?** No. Of the 11 testable large steps, none has a
  step of the opposite sign, of 50% to 150% of the size, within 3 days at the other GSP. The other 8
  large steps cannot be tested: 7 did not persist and are left out, and 1 sits at Bicker Fen
  where the Walpole threshold (153 MW) is above 1.5 times the step. Walpole and Bicker Fen are not
  independent: both export wind, so same-sign co-movement is common, but opposite-sign steps of
  matching size never occur.
- **Do the BSPs step with the GSP, and do the connected BSPs account for it?** No. Of the 9 large,
  persistent GSP steps with BSP data, 0 have a same-direction BSP step within 3 days. The BSP's
  largest same-direction move in that window was at most 9.9 MW, against GSP steps of 76 to 266 MW.
  The null expects 0.13 matches of 9, so a match would have stood out, but there were none.
- **Do the Primaries carry the step?** At the GSP steps, 1 of 9 has a Primary step (null mean 0.80
  of 9). At the 14 BSP-led steps, the MW Primaries below the BSP that step in the same direction
  carry a median of 9% of the BSP's step (quartiles 0% and 20%, maximum 45%), 9 of the 14 steps have
  at least one such Primary, and none has a Primary stepping the opposite way. The same-direction
  Primaries are not specific to the BSP: the MW Primaries below the other BSP step the same way on 6
  of the 14 dates.
- **Which kind of event is each step?** These data cannot say. The cues in the plan do not separate
  the classes, as the classification section shows.

## Figures

The figures show the daily mean power of the GSP, the BSP, and the 6 Primaries with the largest
change, over 112 days around a GSP step and 28 days around a BSP step. Blue is the whole-day mean
and orange is the night mean (00:00 to 05:00 UTC). Positive is import.

![Walpole 132kV on 2023-07-01, a step of -266 MW. The GSP's power changes from a steady import of
about 170 MW to swings between +200 and -250 MW, while the BSP and Primaries below show no
change at that date.](figures/gsp_step_01.svg)

![Boston on 2023-01-16, a step of +16 MW. The GSP shows nothing, and the Primaries each rise by
a little.](figures/bsp_step_03.svg)

![Real count of matches (orange) against the counts that 1,000 circular shifts give
(blue), for 5 comparisons.](figures/null_histogram.svg)

The other charts are `gsp_step_02.svg` to `gsp_step_06.svg` and `bsp_step_01.svg`,
`bsp_step_02.svg`, and `bsp_step_04.svg` to `bsp_step_06.svg` in the figures folder, and
`e00758_figures.py` draws more.

## Results

**Calibration, printed before any step was listed, shows why the GSPs cannot be read for small
steps.** The robust spread of the 28-day step statistic is 50.9 MW at Walpole and 25.0 MW at
Bicker Fen. The threshold (3 times the spread) is 153 MW and 75 MW. At a 7-day window the spread is
58.3 MW and 31.2 MW. The flow of the BSP below each GSP has a 1st to 99th percentile range of
-18.3 to 47.7 MW at Boston and -1.6 to 55.0 MW at Skegness.

**Tier A found 19 candidate steps at the GSPs, 13 at Walpole and 6 at Bicker Fen, and all 19 are
"large" (above 4% of effective capacity).** 18 fall before 2026-07-01 and 1 after (Walpole,
2026-10-24, whose persistence cannot be checked because it is within 28 days of the data's end).
Seven do not persist: the next 28 days return at least half of the step. The count is sensitive to
the setting: 50 at twice the spread, 7 at four times, 23 at a 14-day window, and 5 at a 56-day
window (the step statistic is the upper tail of a continuous spread, not a distinct set of events).

| Match, tier A (large, persistent steps) | Real | Null mean | Null 2.5% to 97.5% |
|---|---|---|---|
| BSP steps in the same direction (of 9 with BSP data) | 0 | 0.13 | 0 to 1 |
| At least one MW Primary steps (of 9) | 1 | 0.80 | 0 to 3 |
| Mirror at the other GSP (of 11 testable) | 0 | 0.04 | 0 to 1 |

The BSP has no usable readings before 2022-10-18, so 4 of the 13 Walpole steps have no BSP to
compare with. The null shifts each substation's series by 30 days or more, keeping its weather and
its structure, and applies the same match rule at the real dates and signs.

**Tier B found 14 BSP steps of 10 to 16 MW, 6 at Boston and 8 at Skegness.** Nine have a
same-direction Primary step, against a null mean of 1.25 (no shift of 1,000 reproduced 9), and 4
(all at Skegness) have a GSP that moves in the same direction by at least 2 spreads (null mean 1.0,
and 1.6% of shifts reach 4). The comparison with the other BSP's Primaries weakens the first
result: 6 of the 14 dates have a same-direction Primary step below the other, unconnected BSP, so
part of the excess over the null comes from a shared driver (the weather or the calendar), and the
null cannot separate it. No BSP step has a mirror at the other BSP (0 of 14, null mean 0.16).

**The classification cues cannot separate switching from a real change.** Applied as written in the
plan, the cues label 8 steps "switching" and 11 "unexplained". All 8 "switching" labels rest on the
log cue (a confirmed operation in the switching log within 3 days), because none has a mirror or a
pair of Primaries moving in opposite directions. The log cue fires within 3 days of 88% of random
dates below Walpole and 80% below Bicker Fen, so it does not distinguish a step date from any other
date. The cue also needs a constant-MW shape (night and midday steps within 30%). Post hoc, without
the log cue and with the reversed steps called "temporary", the labels are 7 "temporary" and 12
"unexplained", with none "switching". The artefact and outage cues never fired: no step falls within
3 days of an exact-zero run at the GSP or BSP, or within 7 days of the series 28 sign repair.

**Prediction check.** P1 (at least 60% of large GSP steps matched at the BSP): not held, 0 of 9, and
at most 1 of 9 if the match radius is widened to 14 days. P2 (the Primaries carry at least 50% of a
BSP step): not held, median 9%, and 0 of 14 reach 50%. P3 (under 25% mirrored, and above twice the
null): the first part holds (0%), the second cannot hold with a null mean of 0.04, so not held. P4
(null under 20%): held, but uninformative while the real count is zero. P5 (opposite donor and
receiver at confirmed log events): not tested as planned, because the log cue does not select
events, so not held. The decision rule gives `refuted`.

## Interpretation

**A GSP step of 76 to 266 MW is the size of the output of a large wind farm, but the data here
cannot say whether that is the cause.** The metered generators below the BSPs move by only a few MW.
Many night steps are as large as the whole-day steps, so solar output does not explain them. The
change in 2023-07-01's chart (Walpole's flow going from steady import to wide swings) looks like a
new large generator or a change in how one is connected. Public data of the settled output of
Balancing Mechanism wind farms could test this and may be shown with names. A single-site metered
generator below the BSPs is not shown anywhere on this page.

**What the Primaries' meters can see.** A whole Primary moved from one BSP to another changes the
BSP's meter and not the Primary's own meter. Only a transfer between two Primaries below the same
BSP shows on the Primaries' meters, and a transfer within one GSP's area cancels at the GSP. So
the plan's donor-and-receiver cue at the Primaries could detect only some switching events.

## Checks

- **Median forecast minus mean forecast, per site, and error of the mean beside each quantile
  score:** not applicable, because no forecast is made.
- **Triggers:** trigger 2 (a result contradicts its own prediction) fired for P1. The explanation
  was tested in the experiment: the GSP wind noise is larger than the whole range of the BSP's
  flow, and
  widening the match radius to 14 days adds at most one match. An Opus reviewer re-derived the 19
  steps and the headline counts with independent code and a different seed, and reproduced them
  exactly. No other trigger fired.
- **Data validation** (gaps, duplicate keys, runs of identical readings, range) on every series
  used: no duplicate keys, no long flat runs at the GSPs, BSPs, or Primaries (at most 3 half-hours,
  except Wrangle's transformers at 13 and 26), and 99.7% or more of the half-hours present at
  every series except Bicker Fen (98.6%, with a gap of 7.3 days) and Wrangle (98%). The metered
  generators have lower coverage (the lowest 5%, and one with a gap of 49 days). The output is in
  `validation.txt`. Series 12's daily change correlates positively with Boston's (0.23), as series
  13's does (0.39), so neither Wrangle transformer is sign-reversed relative to the BSP.
- **Unverified persistence:** 1 candidate step (Walpole, 2026-10-24) is within 28 days of the data's
  end, so its persistence is unverified.

## Method

### Series and hierarchy

- The hierarchy is NGED's `Substations.csv` (received 2026-10-15), joined to the `TimeSeriesMetadata`
  table (`metadata.parquet`) by substation number. Boston (series 1) is the one metered BSP below
  Walpole (27), and Skegness (series 2) is the one metered BSP below Bicker Fen (28). The Primaries
  are series 3, 12 with 13, 14, 15, 16, 17, 18, and 26 below Boston, and 7, 8, 9, 10, 11, 24, and 25
  below Skegness. The generators and the Primaries are siblings below the BSP.
- The readings are the cleaned half-hourly power from `studies.power.scan_power`, which drops every
  half-hour with a `drop_reason`. The dropped half-hours at the GSPs and BSPs are read separately
  from the Delta table to find exact-zero runs. Series 28 is read as stored, because the stored
  table carries the sign repair of production PR 1731 (stamp 2026-11-25 08:30 UTC;
  [experiment 740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)).
- Eight Primaries are metered in MVA (series 3, 9, 11, 14, 15, 24, 25, and 26), which is apparent
  power, never negative. Their steps are counted apart from the MW Primaries' steps and are not
  summed into MW.
- Wrangle's two transformers (series 12 and 13) are summed as one Primary. The sign check above
  found no reversal.
- The metered generators are used only in a per-GSP sum, which could not be computed for most
  dates (one generator below Walpole has 323 readings), so the page quotes no generator number.

### Detector

- **Level.** Per series and calendar day (UTC), the mean of the day's valid half-hours, kept only if
  the day has at least 40 of its 48 half-hours. The night level is the mean of the half-hours that
  start 00:00 to 04:30 UTC (at least 8 of 10), and the midday level is the mean of those that
  start 10:00 to 14:30 UTC (at least 8 of 10).
- **Step statistic `S(d)`.** The median of the levels of days `d` to `d+w-1` minus the median of
  the levels of days `d-w` to `d-1`, needing at least `5w/7` valid days in each window.
- **Persistence rule.** The median of the levels of days `d+w` to `d+2w-1` must differ from the
  median before the step by at least half of `S(d)` in the same direction. A candidate that fails
  is "reverted" and is listed but left out of the match counts. The window `w` is 28 days at the
  GSPs and 7 days at the BSPs and Primaries.
- **Threshold.** The larger of 3 times the series' robust spread of `S` (1.4826 times the median
  absolute deviation) and 2% of the series' effective capacity. A step is "large" at 4% of
  effective capacity. Candidates are local maxima of `|S|` within 14 days either side.
- **Tier A** detects at each GSP. **Tier B** detects at the BSPs only (the plan named the Primaries
  too; the Primaries are used as the substations that carry a BSP step). The sensitivity grid
  varies one factor at a time from the default.
- The detector is new: the detectors of experiments 730 to 739 work on signs or on forecast
  residuals, and the experiment uses neither.

### Matching, accounting, and the null

- **Match rule (the real dates and the null alike).** A substation steps at a date when its largest
  same-sign `S` within 3 days either side is at least its own threshold. The other GSP mirrors when
  its largest opposite-sign `S` in the window is at least its threshold and between 50% and 150%
  of the step. A step with no data in the window is left out of that comparison's denominator.
- **Null.** 1,000 circular shifts, each by a random whole number of days between 30 and the length
  of the record minus 30, applied independently to every substation's step statistic, with a fixed
  seed (758). The null mean and its 2.5% to 97.5% range are of the number of matched steps.
- **Accounting.** The tables in `tier_a_accounting.csv` give the GSP's, the BSP's, and the MW and
  MVA Primaries' `S` at the day, night, and midday levels. The generators' column is empty for most
  steps and is not quoted.

### Deviations from the plan, and post hoc analyses

- The tier B null, the log-row null (500 random dates per GSP), and the comparison with the other
  BSP's Primaries were added after the first run showed 9 of 14 matches and a log cue that fired
  on most steps. The null for the log cue is labelled post hoc.
- The post hoc classification (the log cue dropped, reverted steps called "temporary") is shown
  beside the plan's classification, and the plan's classification is the one that gives the
  verdict's context.
- The mirror test's testable steps (those where the other GSP's threshold is at most 1.5 times the
  step) are a rule added after the Opus results review found that the mirror test cannot fire for
  most Bicker Fen steps.
- The code was reviewed by a fresh Sonnet agent before the first run and then edited to fix the
  findings (the sign of the window peak, the null's denominators, the generator sum, the mirror
  radius, and the classification). The edits were not re-reviewed; an Opus reviewer then re-derived
  the headline numbers with independent code, which covers the changed lines.
- Cores 24 to 29 and CPU only. Peak memory was under 2 GB.

## What the next experiment should answer

**The GSP steps are the open question, and the substations below the GSPs cannot answer it.** An
experiment could test the wind hypothesis against the settled output of the Balancing Mechanism wind
farms that connect near Walpole and Bicker Fen (public data), or detect steps in the residual of the
stored day-ahead forecasts of the two GSPs, which removes the weather. A separate experiment could
ask whether the 10 to 16 MW BSP steps coincide with the logs of confirmed switching more often than
the 80% to 88% chance level, using only the logged pairs of Primaries.

## Files

- `ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/e00758_core.py`: the
  hierarchy builder, the daily levels, the step statistic, the persistence rule, and the matching
  helpers. Used by every other script.
- `.../e00758_run.py`: reads the cleaned power, the metadata, the hierarchy, the effective
  capacity, and `Switching Logs.xlsx`; detects the steps in tiers A and B; runs both nulls; writes
  the tables below. Runs in 20 seconds on one core.
- `.../e00758_report.py`: prints every number this page quotes, from the tables below; saved as
  `report.txt`.
- `.../e00758_validate.py`: the data-validation table, saved as `validation.txt`.
- `.../e00758_figures.py`: draws the step charts and the null histogram into `figures/`.
- `data/ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/`: the tables
  `thresholds.csv` (spread and threshold per series), `tier_a_steps.csv` (each candidate GSP
  step with its matches), `tier_a_classes.csv` (the classes), `tier_a_accounting.csv`,
  `tier_a_sensitivity.csv`, `tier_b_steps.csv` (each BSP step with the Primaries' matches),
  `null_tier_a.csv` and `null_tier_b.csv` (one row per circular shift), `real_tier_a_counts.csv`
  and `real_tier_b_counts.csv`, `log_rows_random_dates.csv`, `wrangle_sign_check.csv`, `report.txt`,
  and `validation.txt`. Written by this experiment and never committed.
- The inputs are `data/NGED/cleaned_power_time_series.delta`, `data/NGED/metadata.parquet`,
  `data/NGED/substation_hierarchy_2026-10-15/` (`Substations.csv` and `Switching Logs.xlsx`, whose
  Operator column is never read), and `data/effective_capacity`. Experiment 740's page is linked
  for series 28's sign repair; no other earlier experiment's files are read.
