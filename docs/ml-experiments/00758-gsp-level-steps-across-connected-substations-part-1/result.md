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
  The circular-shift null: each connected substation's step statistic is shifted by a random whole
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
  None of the 9 persistent GSP steps with BSP data (of 19 candidates, 76 to 266 MW) shows at the BSP
  below it, none of the 11 testable steps is mirrored at the other GSP, and the 14 BSP steps (10 to
  16 MW) are spread thinly over the Primaries, with no Primary moving the opposite way.
lessons: >-
  The GSPs' flow varies far more than the flow of the one metered BSP below each (robust step
  spread 25 to 51 MW against 3.4 to 4.6 MW), so a GSP step cannot be traced to the metered BSP and
  Primaries. A BSP step that its Primaries share is not evidence of switching, because the other
  BSP's Primaries share it on 6 of 14 dates.
take_home_message: >-
  Looking at the substations below a grid supply point does not explain its large steps. The steps
  are 76 to 266 MW, which is more than the whole range of flow of the one metered bulk supply point
  below each, so they arise in the part of the area that these data do not meter. The 10 to 16 MW
  steps at the bulk supply points are spread over the Primaries with none moving the opposite way,
  which does not show load moved between circuits, and cannot rule it out.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Detect load-shift events at the Primaries and the bulk supply points, never at the grid supply
    points, because the grid supply points' flow has a robust 28-day step spread of 25 to 51 MW
    against steps of 10 to 16 MW at the bulk supply points (Calibration paragraph under Results).
  - >-
    Do not use a match in the switching log within 3 days as a label for a step, because it fires
    within 3 days of 88% of random dates below Walpole and 80% below Bicker Fen (switching-log
    paragraph under Results).
  - >-
    Compare a bulk supply point's step with the Primaries of the other bulk supply point as well
    as with a circular-shift null, because 6 of the 14 steps are shared by the other bulk supply
    point's Primaries (tier B under Results).
  - >-
    Test the wind hypothesis for the grid supply point steps against the settled output of the
    Balancing Mechanism wind farms (public data, which may be shown with names), before
    attributing a grid supply point step to switching (Interpretation section).
---

---

**We asked whether the substations below the two grid supply points (GSPs) that we forecast explain
the large steps in the GSPs' power.** A GSP is the point where the National Grid Electricity
Distribution (NGED) network joins the transmission network. Here they are Walpole 132 kV and Bicker
Fen 132 kV (series 27 and 28, the project's identifiers for the two metered flows). Each GSP has one
metered bulk supply point (BSP) below it, and each BSP feeds several Primary substations, which step
33 kV down to 11 kV and are metered one by one. We listed the large steps that a documented detector
finds in the GSPs' daily mean power from 2019-12 to 2026-12-05 (the end of the record). A step is a
change of the median daily mean over the 28 days after a day against the 28 days before it, at least
3 times the series' usual spread and at least 4% of its effective capacity (a "large" step), that
persists (the median of the following 28 days keeps at least half of it). We then looked for the
same step at the other GSP, at the BSP, and at the Primaries. To tell a match from chance, we
repeated each match test after shifting every substation's series by a random whole number of days
(a "null"). We also found the steps at the BSPs and looked at the Primaries below them. The metered
substations explain none of the 9 persistent GSP steps that have BSP data. This data look cannot say
what the GSP steps are. All findings use hindsight, because every step is found with readings from
both sides of it. The four questions below are the maintainer's.

**Take-home message: looking at the substations below a GSP does not explain its large steps.** The
GSP steps are 76 to 266 MW. The BSP below each GSP has a 1st to 99th percentile range of flow of
only 57 to 66 MW, so the steps arise in the part of each GSP's area that these data do not meter.
The 10 to 16 MW steps at the BSPs are spread thinly over the Primaries, with no Primary moving the
opposite way, and the Primaries below the other BSP step the same way on 6 of the 14 dates, against
9 of 14 for the BSP's own Primaries. This pattern does not show load moved between circuits, and
cannot rule it out. Verdict under the pre-registered rule: `refuted`, because prediction P1 (at
least 60% of the large GSP steps have a same-direction BSP step within 3 days) failed. The test had
little power: a step of 10 to 16 MW cannot be seen in a GSP whose 28-day spread is 25 to 51 MW.

## Answers to the four questions

- **Is a GSP step mirrored at the other GSP?** No. None of the 11 testable large steps has a step of
  the opposite sign, of 50% to 150% of the size, within 3 days at the other GSP. The other 8 cannot be
  tested: 7 did not persist and are left out, and 1 is at Bicker Fen, where the Walpole threshold
  (153 MW) exceeds 1.5 times the step, so no mirror could be detected.
- **Do the BSPs step with the GSP, and do the connected BSPs account for it?** No. Of the 9
  persistent GSP steps with BSP data, 0 have a same-direction BSP step within 3 days. At each of the
  9, the BSP's largest same-direction move in that window was at most 9.9 MW, against GSP steps of 76
  to 266 MW. The null expects 0.13 matches of 9, so a match would have stood out.
- **Do the Primaries carry the step?** At the GSP steps, 1 of 9 has a Primary that steps (null mean
  0.80 of 9). At the 14 BSP steps, the MW Primaries below the BSP that step the same way carry a
  median of 9% of the BSP's step (quartiles 0% and 20%, maximum 45%). At 9 of the 14 steps, at
  least one Primary steps the same way. At none does a Primary step the opposite way. The MW
  Primaries below the other BSP step the same way on 6 of the 14 dates.
- **Which kind of event is each step?** These data cannot say. The cues in the plan do not separate
  the classes, as the classification paragraph below shows.

## Figures

Each chart shows the daily mean power of the GSP, the BSP, and the 6 Primaries with the largest
change, over 112 days around a GSP step and 28 days around a BSP step. Blue is the whole-day mean
and orange is the night mean (00:00 to 05:00 UTC). Positive is import.

![Walpole 132 kV on 2023-07-01, a step of -266 MW (night step -254 MW, midday step -221 MW).
Walpole's power changes character after the dashed line, while the Boston BSP and the Primaries
show no change at that date.](figures/gsp_step_01.svg)

![Boston on 2023-01-16, a step of +16 MW. No MW Primary steps by its own threshold, and the GSP's
7-day change is -27 MW, the opposite sign.](figures/bsp_step_01.svg)

![Real count of matches (orange) against the counts that 1,000 circular shifts give
(blue), for 5 comparisons.](figures/null_histogram.svg)

The other charts are `gsp_step_02.svg` to `gsp_step_06.svg` and `bsp_step_02.svg` to
`bsp_step_06.svg` in the figures folder, and `e00758_figures.py` draws more.

## Results

**Calibration, printed before any step was listed, shows that the GSPs vary far more than the BSPs
below them.** The robust spread of the 28-day step statistic is 50.9 MW at Walpole and 25.0 MW at
Bicker Fen. The threshold (3 times the spread) is 153 MW and 75 MW. At a 7-day window the spread is
58.3 MW and 31.2 MW. The spread at the BSPs is 4.6 MW at Boston and 3.4 MW at Skegness (7-day
windows, which is the window used there). The flow of each BSP has a 1st to 99th percentile range
of -18.3 to 47.7 MW at Boston and -1.6 to 55.0 MW at Skegness.

**Tier A listed 19 candidate steps at the GSPs, 13 at Walpole and 6 at Bicker Fen.** All 19 are
"large". Of the 19, 18 fall before 2026-07-01 and 1 after (Walpole, 2026-10-24). Of the 19, 7 did
not persist (the next 28 days return at least half of the step) and 12 did. Of the 12, 9 have BSP
data and 11 are testable for a mirror. The step on 2026-10-24 is counted as persistent, but its
persistence cannot be checked, because it is within 56 days of the end of the data. The count
depends on the setting: 50 at twice the spread, 7 at four times, 23 at a 14-day window, and 5 at a
56-day window. The step statistic has no gap between the steps and the rest of its values.

| Match, tier A (large, persistent steps) | Real | Null mean | Null 2.5% to 97.5% |
|---|---|---|---|
| BSP steps in the same direction (of 9 with BSP data) | 0 | 0.13 | 0 to 1 |
| At least one MW Primary steps (of 9) | 1 | 0.80 | 0 to 3 |
| Mirror at the other GSP (of 11 testable) | 0 | 0.04 | 0 to 1 |

Boston has no usable readings before 2022-10-18, so 4 of the 19 candidate steps (all at Walpole)
have no BSP to compare with. Widening the BSP match radius from 3 to 14 days finds 1 match of 9. The
null shifts each substation's step statistic by 30 days or more, with an independent offset for each
substation and level, so it keeps each series' own variation and loses any weather that two
substations share.

**Tier B found 14 BSP steps of 10 to 16 MW, 6 at Boston and 8 at Skegness.** Nine have a
same-direction Primary step, against a null mean of 1.25 (no shift of 1,000 reproduced 9). Four,
all at Skegness, have a GSP that moves in the same direction by at least 2 spreads (null mean 1.0,
and 1.6% of shifts reach 4). The comparison with the other BSP's Primaries weakens the Primary-step
result: 6 of the 14 dates have a same-direction step at a Primary below the other, unconnected BSP.
Part of the excess over the null therefore comes from a driver that both BSPs share, such as the
weather or the calendar, and the null cannot separate that shared driver from switching. No BSP
step has a mirror at the other BSP (0 of 14, null mean 0.16).

**The classification cues cannot separate switching from a real change.** Applied as written in the
plan, the cues label 8 steps "switching" and 11 "unexplained". All 8 "switching" labels rest on the
log cue (a confirmed operation in the switching log within 3 days), because none has a mirror or a
pair of Primaries moving in opposite directions. The log cue fires within 3 days of 88% of random
dates below Walpole and 80% below Bicker Fen, so it does not distinguish a step date from any other
date. The switching class also needs a constant-MW shape (night and midday steps within 30%).
Post hoc, without the log cue and with the steps that did not persist called "temporary", the
labels are 7 "temporary" and 12 "unexplained", with none "switching". The artefact and outage cues
never fired: no step falls within 3 days of a half-hour that the cleaning flags as an exact zero
(`substation_zero`) at the GSP or BSP, or within 7 days of the series 28 sign repair.

**Prediction check.**

- **P1** (at least 60% of large GSP steps matched at the BSP): not held, 0 of 9.
- **P2** (the Primaries carry at least 50% of a BSP step): not held, median 9%, and 0 of 14 reach 50%.
- **P3** (under 25% mirrored, and above twice the null): the first part holds (0%), the second
  cannot hold with a null mean of 0.04, so not held.
- **P4** (null under 20%): held, but uninformative while the real count is zero.
- **P5** (opposite donor and receiver at confirmed log events): not testable, because the log cue
  does not select events.

The decision rule gives `refuted`, because P1 failed. The Method lists the limits that make this a
test of low power.

## Interpretation

**The data here cannot say what causes a GSP step.** Several of the night steps are as large as the
whole-day steps (for example -254 MW at night and -266 MW over the whole day on 2023-07-01), so
solar output does not explain them. A hypothesis that this page does not test is that the steps come
from changes in output of generators that are not metered here, or in the way a generator is
connected. Public data on the settled output of Balancing Mechanism wind farms could test whether
wind explains the steps, and may be shown with names.

**A whole Primary moved to another BSP is invisible at the Primaries' own meters.** Such a move
changes the BSP's meter and not the Primary's. Only a transfer between two Primaries below the same
BSP shows on the Primaries' meters, and a transfer within one GSP's area cancels at the GSP. So the
plan's donor-and-receiver cue at the Primaries could detect only some switching events.

## Checks

- **Triggers:** trigger 2 (a result contradicts its own prediction) fired for P1. We tested the
  explanation that the GSP flow is too variable for the BSP to show a step. The GSP's 28-day spread
  (25.0 to 50.9 MW) is 7 to 11 times the BSP's 7-day spread (3.4 to 4.6 MW), and widening the match
  radius to 14 days finds 1 match of 9. No other trigger fired.
- **Data validation** (gaps, duplicate keys, runs of identical readings, range) on every series
  used: no duplicate keys, no long flat runs at the GSPs, BSPs, or Primaries (at most 3 half-hours,
  except Wrangle's two transformers at 13 and 26), and 99.7% or more of the half-hours present at
  every such series except Bicker Fen (98.6%, with a gap of 7.3 days) and Wrangle (98%). The metered
  generators have lower coverage: the lowest has 5% of its half-hours, and the longest gaps are 111,
  49, and 22 days. The output is in `validation.txt`. Series 12's daily change correlates positively
  with Boston's (0.23), as series 13's does (0.39), so neither Wrangle transformer is sign-reversed
  against the BSP.

## Method

### Series and hierarchy

- The hierarchy is NGED's `Substations.csv` (received 2026-10-15), joined to the `TimeSeriesMetadata`
  table (`metadata.parquet`) by substation number. Boston (series 1) is the one metered BSP below
  Walpole (series 27), and Skegness (series 2) is the one metered BSP below Bicker Fen (series 28).
  The Primaries below Boston are Sleaford Road Boston (3), Wrangle (12 and 13), Stickney (14),
  Langrick (15), Mount Bridge Boston (16), Kirton (17), Donington (18), and Marsh Lane (26). The
  Primaries below Skegness are Trusthorpe (7), Horncastle (8), Chapel St Leonards (9), Spilsby (10),
  Ingoldmells (11), Alford (24), and Warth Lane Skegness (25). The numbers are the project's series
  identifiers.
- The readings are the cleaned half-hourly power from `studies.power.scan_power`, which drops every
  half-hour with a `drop_reason`. The dropped half-hours at the GSPs and BSPs flagged
  `substation_zero` (exact zeros) are read separately from the Delta table, for the artefact cue.
  Series 28 is read as stored, because the stored table carries the sign repair of production pull
  request 1731 (stamp 2026-11-25 08:30 UTC; [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md), a retraining of the demand
  network on the repaired series).
- Eight Primaries are metered in megavolt-amperes (MVA), which is apparent power and never negative:
  series 3, 9, 11, 14, 15, 24, 25, and 26. Their steps are counted apart from the MW Primaries'
  steps and are not summed into MW.
- Wrangle's two transformers (series 12 and 13) are summed as one Primary. The sign check above
  found no reversal.
- The metered generators below the GSPs are attached to a GSP and not to a BSP in the hierarchy file,
  and one with a single reading is skipped. They are used only in a per-GSP sum, which is empty for
  most steps because one generator has too few readings. The page therefore quotes no generator
  number, and never names or plots a generator.
- Effective capacity is the series' capacity in MW from the `effective_capacity` table (384.3 MW at
  Walpole and 170.9 MW at Bicker Fen). A step's size in points of capacity is its size in MW
  divided by that capacity.

### Detector

- **Level.** Per series and calendar day (UTC), the mean of the day's valid half-hours, kept only if
  the day has at least 40 of its 48 half-hours. The night level is the mean of the half-hours that
  start 00:00 to 04:30 UTC (at least 8 of 10), and the midday level is the mean of those that
  start 10:00 to 14:30 UTC (at least 8 of 10).
- **Step statistic `S(d)`.** The median of the levels of days `d` to `d+w-1` minus the median of
  the levels of days `d-w` to `d-1`, needing at least `5w/7` valid days in each window.
- **Persistence rule.** The median of the levels of days `d+w` to `d+2w-1` must differ from the
  median before the step by at least half of `S(d)` in the same direction. A GSP candidate that
  fails is "reverted" (called "did not persist" above) and is listed but left out of the match
  counts. At the BSPs, a reverted step is discarded and not written to the table. The window `w` is
  28 days at the GSPs and 7 days at the BSPs and Primaries.
- **Threshold.** The larger of 3 times the series' robust spread of `S` (1.4826 times the median
  absolute deviation) and 2% of the series' effective capacity. A step is "large" at 4% of
  effective capacity. Candidates are local maxima of `|S|` within 14 days either side.
- **Tier A** detects at each GSP. **Tier B** detects at the BSPs only (the plan named the Primaries
  too; the Primaries are used as the substations that carry a BSP step). The sensitivity grid
  varies one factor at a time from the default.
- The detector is new. The detectors of experiments 730 to 739 (neural-network and Bayesian
  detectors of signs and of switched load) work on signs or on forecast residuals, and the
  experiment uses neither.

### Matching, accounting, and the null

- **Match rule (the real dates and the null alike).** A substation steps at a date when its largest
  same-sign `S` within 3 days either side is at least its own threshold. The other GSP mirrors when
  its largest opposite-sign `S` in the window is at least its threshold and between 50% and 150%
  of the step. A step with no data in the window is left out of that comparison's denominator.
- **Null.** 1,000 circular shifts of the step statistic, each by a random whole number of days
  between 30 and the length of the record minus 30, with an independent shift for every substation
  and level and a fixed seed (758). The null mean and its 2.5% to 97.5% range are of the number of
  matched steps.
- **Accounting.** The tables in `tier_a_accounting.csv` give the GSP's, the BSP's, and the MW and
  MVA Primaries' `S` at the day, night, and midday levels. The generators' column is empty for most
  steps and is not quoted.
- **Compute.** The scripts ran on CPU cores 24 to 29, with no GPU.

### Deviations from the plan, and post hoc analyses

- The tier B null, the log-row null (500 random dates per GSP), and the comparison with the other
  BSP's Primaries were added after the first run showed 9 of 14 matches and a log cue that fired
  on most steps. They are post hoc.
- The post hoc classification (the log cue dropped, reverted steps called "temporary") is shown
  beside the plan's classification. The plan's classification is the primary result.
- The Opus results review found that the mirror test cannot fire for most Bicker Fen steps, so we
  added a rule: a step is testable only where the other GSP's threshold is at most 1.5 times the
  step.
- A fresh Sonnet agent reviewed the code before the first run, and the code was then edited to fix
  the findings (the sign of the window peak, the null's denominators, the generator sum, the mirror
  radius, and the classification). The edits were not re-reviewed. An Opus reviewer then re-derived
  the headline numbers with independent code and a different seed and reproduced them, which
  covers the changed lines.

## Questions this experiment leaves open

**The GSP steps are the open question, and the substations below the GSPs cannot answer that
question.** One experiment could test the wind hypothesis against the settled output of the
Balancing Mechanism wind farms near Walpole and Bicker Fen (public data). Another could detect steps
in the residual of the stored day-ahead forecasts of the two GSPs, because the day-ahead forecast
already accounts for the weather. A third could ask whether the 10 to 16 MW BSP steps coincide with
logged, confirmed switching more often than the 80% to 88% chance level, using only the logged
pairs of Primaries.

## Files

- `ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/e00758_core.py`: the
  hierarchy builder, the daily levels, the step statistic, the persistence rule, and the matching
  helpers. Used by every other script.
- `.../e00758_run.py`: reads the cleaned power, the metadata, the hierarchy, the effective
  capacity, and `Switching Logs.xlsx`; detects the steps in tiers A and B; runs both nulls; writes
  the tables below.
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
  Operator column is never read), and `data/effective_capacity`. No earlier experiment's files are
  read.
