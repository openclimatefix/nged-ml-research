---
id: "00773"
slug: gsp-elexon-estimate-survey
title: >-
  How much of Elexon's grid supply point data is estimated, and when?
theme: lsc-detectors
also_relevant_to:
  - hierarchy-and-pooling
status: finished
date: 2026-12-07
kind: other
size: >-
  Simple, a descriptive survey with no model fitted. (1) Stored: one half-hourly table of estimate
  flags for all GSP ids (a few hundred MB), under data/ml-experiments/00773-gsp-elexon-estimate-survey/
  only. (2) One design: count the flags. (3) Callers: this folder's scripts only. (4) Serving path and
  degradation rule: not touched. CPU only. Reviews: one Opus code review, one Opus write-up review.
hypothesis: >-
  Elexon's estimate indicator (`T`) is rare across grid supply points (GSPs), and where `T`
  appears, `T` comes in spells that hit many GSPs at once (a data-feed outage) rather than one GSP
  at a time.
prediction: >-
  Written before any count. Under 2% of GSP half-hours over the last 5 years carry `T` in the latest
  run; at least half of the spell-days with a `T` involve 10 or more GSPs the same day; the share
  is higher in the first run (II) than in the latest run.
decision_rule: >-
  Descriptive. The hypothesis is supported if all three parts of the prediction hold. Each part is
  reported with its number whatever the outcome.
benchmark: >-
  Not applicable.
row_set_id: >-
  Not applicable: no forecast is scored.
metric: >-
  Share of GSP half-hours whose estimate indicator is `T`, by year and GSP, for the first run and
  the latest run.
verdict: not supported
best_arm: >-
  Not applicable: no arms. In the latest run, 1.7% of the half-hours of 371 GSP ids are estimated
  (2.8% in the first run).
headline: >-
  Two of the three parts of the prediction hold, so the hypothesis is not supported. In the latest
  run 1.7% of half-hours are estimated, below the predicted 2%, and the first run flags more (2.8%).
  The part that fails is the one that matters: 40% of the id-days with an estimate fall on days when
  10 or more ids are estimated, below the predicted half, and in the latest run only one UTC day
  (2026-10-29) has 10% of the ids estimated at once.
lessons: >-
  The estimated half-hours sit in a few ids and a few long spells: 20 of the 371 ids hold 53.6% of
  them and 80 spells longer than 30 days hold 78% of the estimated hours. The flag shows no
  dependence on the time of day or the weekday, and at most a weak link to a volatile stretch of
  power. Estimated values change from one half-hour to the next about as much as metered values do
  (median over ids of the ratio, estimated to metered, 0.98).
take_home_message: >-
  In the latest run of Elexon's public data, 1.7% of the half-hours of its grid supply point ids
  are flagged as estimated rather than metered (2.8% in the first run). Most of those half-hours
  belong to 20 of the 371 ids that stay estimated for weeks or months, and few come from outages
  that hit many ids together. Estimated values change from one half-hour to the next about as much
  as meter readings do, so smoothness does not mark them out. Dropping the estimated half-hours
  would remove 0.57% of the rows of experiment 771's 50 public GSPs (15.6% for one of them), so
  whether to drop them should depend on whether the values are right.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Keep Elexon's estimate indicator and run type in every table built from the GP9 files, and
    quote the run with any share of estimated half-hours (Survey result).
  - >-
    Do not expect estimated Elexon values to be smoother than metered ones when judging whether to
    drop them from training; test the values against a second source instead (Estimated values
    and metered values).
  - >-
    Check an id for an estimated spell before using its recent values as a target, because 20 of
    371 ids are still estimated at the newest half-hour (Estimates still in progress).
---

**We asked how much of the public data that Elexon (the company that runs electricity settlement in
Great Britain) publishes on grid supply points (GSPs, where the transmission network meets a
distribution network) is flagged as estimated rather than metered, and whether the flag follows a
pattern.** We read Elexon's half-hourly metered energy for all 371 GSP ids (an id is Elexon's code
for one GSP, such as `WALP_1`) over the 5 years to 1 December 2026. Elexon publishes each half-hour
several times, in settlement runs of increasing age, and marks each value `T` (estimated) or `F`
(metered). We counted the `T` flags in the first run and in the latest run, and looked for four
patterns: whether `T` clusters in a few ids, comes in long spells (a spell is a stretch of
consecutive half-hours of one id flagged `T`), hits many ids in the same half-hour, or follows the
time of day or the weekday. We also compared how much estimated and metered values change from one
half-hour to the next. Finally we counted the estimated rows among the 50 public GSPs on which
experiment 771 (a neural network trained on many GSPs) is trained.

**In the latest run, 1.7% of half-hours are estimated, and 2.8% in the first run. The estimates sit
mostly in a few ids and a few spells that last for weeks or months.** The 20 ids with the highest
shares hold 53.6% of the estimated half-hours. The 80 spells longer than 30 days hold 78% of the
estimated hours, and the median of the 2,129 spells is 5 hours. In the latest run, the most ids
estimated in any one half-hour is 38 of 371 (10.2%), on 2026-10-29. Estimated values change from
one half-hour to the next about as much as metered values do.

**Verdict: not supported.** The prediction had three parts. First, under 2% of half-hours are
estimated in the latest run: 1.7%, so this part holds. Second, at least half of the spell-days with
an estimate involve 10 or more ids on the same day: 40%, so this part fails. A UTC day is the unit
of a day here, and the measure counts id-days, meaning one id on one day. Third, the first run flags
more than the latest run: 2.8% against 1.7%, so this part holds. The decision rule needs all three,
and the part that fails is the one that makes the hypothesis a claim about outages. The background
page [Elexon's grid supply point data](../background/elexon-gsp-data.md) summarises the result.

## Figures

![Estimated share by week for each of 371 GSP ids](estimate_map.svg)

**Figure 1: the share of half-hours estimated in each week, for each id.** Rows are grouped by GSP
group (Elexon's name for a region, followed by the group's number of ids), and the id with the
highest mean share comes first in its group. The colour is the share of the week's half-hours that
Elexon flags as estimated in the latest run, and a blank cell means none. Long horizontal bars are
ids estimated for weeks or months. A weekly map cannot show an event that lasts one day, so the
outage-like days in "Survey result" do not appear.

![Estimated share by day and by year](estimate_share.svg)

**Figure 2: the share of half-hours of all ids that are estimated, each day and each year.** Top: the
7-day mean of the daily share in the latest run, and the same share counting only half-hours whose
latest run is `DF`, which stops in mid-2024 because later half-hours have no `DF` run yet. Bottom:
the share in each calendar year, in the first run and in the latest run. The latest run mixes run
age with year, because the newest months have only early runs. The figures for 2021 cover December
only, and the figures for 2026 end on 1 December.

![Estimated against metered mean absolute change per id](roughness.svg)

**Figure 3: the mean absolute change between consecutive half-hours, in estimated and in metered
half-hours, for each id.** Each dot is one id with a median daily range of at least 5 MW, in weeks
where the id has at least 48 changes between consecutive estimated half-hours and at least 48
between consecutive metered half-hours. The dashed line marks equal change in estimated and metered
half-hours, and a dot below it means the estimated values are smoother.

## Survey result

**The share is highest in the earliest runs, so years must be compared on the first run.** The
window holds 32.1 million half-hours of 371 ids, from 2021-12-02 to 2026-12-01. The latest run
available is, for each half-hour, the run of the latest type, and within that type the highest CDCA
(Central Data Collection Agent) run number, chosen once per id and half-hour over both flow
directions. Elexon's settlement runs, earliest first, are `II` (interim information), `SF` (initial
settlement), `R1`, `R2`, `R3`, `RF` (final reconciliation), and `DF` (dispute final). The first run
is `II`. Over the window, 2.8% of the half-hours are estimated in the first run and 1.7% in the
latest run. In calendar years 2022 to 2025 the first-run share is 2.1% to 2.9%, and the latest-run
share is 1.1% to 1.8%. In 2026 the first-run share is 4.5% and the latest-run share is 3.6%.

**The share falls as the run gets later.** The share of half-hours estimated in the latest run is
5.8% where the latest run is `II`, 5.9% for `SF`, 4.9% for `R1`, 3.8% for `R2`, 2.2% for `R3`, 1.6%
for `RF`, and 1.0% for `DF`. The per-id table, with the share by year, is
[`per_gsp.csv`](per_gsp.csv).

**Estimates concentrate in a few ids.** Of the 371 ids, 49 have no estimated half-hour, 91 have
more than 1%, and 14 have more than 10%. `TOWH` alone is estimated in every half-hour of the window
and holds 16.0% of all estimated half-hours. The 3 highest ids hold 23.3% of the estimated
half-hours, the 10 highest hold 37.4%, the 20 highest hold 53.6%, and the 50 highest hold 79.7%.

**Spells are many but short, and the few long spells hold most of the hours.** The window holds
2,129 spells in 322 ids, and a spell that began before the window starts is cut at its start. The
median spell is 5 hours, 22% last at most 1 hour, 83% last at most 24 hours, and the 90th
percentile is 89.5 hours. The 80 spells over 30 days hold 78% of the estimated hours, and spells
over 7 days hold 89%.

**In the latest run, no more than 10.2% of the ids are estimated in the same half-hour.** At most
38 ids are estimated at once, and 39 half-hours have 10% or more of the ids estimated, all on UTC
day 2026-10-29. In the first run, 130 half-hours have 10% or more of the ids estimated, on the UTC
days 2025-11-04, 2025-11-16, 2026-10-15, and 2026-10-29, with at most 44 ids (12.0%). These four
days look like outages. In the latest run, the 39 half-hours of 2026-10-29 hold 0.3% of the
estimated half-hours.
The median UTC day has 5 ids with an estimated half-hour, and 40% of the 12,628 id-days with an
estimate fall on days when 10 or more ids have one.

**The flag does not follow the clock, and follows volatility only weakly.** On the British clock,
the share is between 1.63% and 1.74% in every half-hour of the day and between 1.67% and 1.73% on
every weekday, counting the half-hours with fewer than 10% of ids estimated. For the 915 spells of
at least 6 hours, the median rank of the preceding 24 hours' mean absolute half-hour change, within
the id's history, is 0.55, where 0.5 means no link. Of these spells, 14.8% follow the most volatile
10% of stretches, against 10% if there were no link.

**Ids that share a site name with another id have a higher mean share, but two sites account for
the difference.** Of the 371 ids, 24 share the text before the underscore with another id, such as
`WALP_1` and `WALP_B`. Their mean share is 3.6%, against 1.6% for the other 347 ids. Without the
two sites `BARKR` (20.6% and 15.4%) and `LITT` (9.0% and 8.7%), the mean is 1.6% for the remaining
20 ids. The files do not say how many metering systems an id has, and sharing a site name is a
rough stand-in for several metering systems.

## Estimates still in progress

**At the newest published half-hour, 20 of the 371 ids are still estimated.** All 20 are in run
`II`, which a later run may replace. Of the 371 ids, 369 have only `II` at their newest half-hour.

## Estimated values and metered values

**In weeks where an id has both estimated and metered half-hours, estimated values are about as
rough as metered values.** For each of 169 ids with a median daily range of at least 5 MW, we took
the mean absolute change between consecutive half-hours in weeks with at least 48 changes of each
type (both estimated, or both metered). The median over ids of the ratio, estimated to metered, is
0.98. Of the 169 ids, 94 have smaller mean changes in their estimated half-hours, and 4 have a ratio
below 0.5. Most ids rest on 1 or 2 such weeks. The median over ids of the share of changes that are
exactly zero is 0.00% in estimated half-hours and 0.04% in metered half-hours. The median over ids of
the lag-1 autocorrelation of the changes (the correlation between one change and the next) is 0.29
in estimated half-hours and 0.26 in metered half-hours.

**Long spells give the same ratio.** For 102 ids with a spell of at least 7 days, we divided the
mean absolute change inside the long spells by the mean absolute change over all of the id's
metered half-hours. The median ratio is 0.97, with quartiles 0.83 and 1.05, and 7 ids have a ratio
below 0.5.

**In experiment 771's development window, 0.57% of the rows are estimated.** The window is
2022-11-01 to 2026-06-30, which experiment 771's admission rule reads. The count covers the 50 GSPs
that experiment 771 admitted, in the latest run. Of the 50 GSPs, 16 have no estimated row, and the
median share is 0.04%. Only `OLDB_1` (15.6%) would lose more than 5% of its rows if the estimated
rows were dropped. The next highest are `FERRA2` (4.6%) and `ELST_1` (3.2%). Experiment 771's plan
does not say whether it dropped the estimated rows.

## Checks

- **Median forecast minus mean forecast:** not applicable, no forecast.
- **Error of the mean or median forecast beside every quantile-score contrast:** not applicable.
- **Triggers fired:** none of the audit triggers apply, because the experiment has no control,
  arm, or earlier headline to contradict. One cross-check agrees with experiment 769 (Walpole's
  series 27 against Elexon): `WALP_1` is estimated in 9.2% of its half-hours over the window in the
  latest run, and in 40.0% of 2026.
- **Code review:** an Opus reviewer read the code before the results were final. Each id is counted
  once even where it sits in two GSP groups (`AXMI_H`, `ECLA_H`, and `FERRB1`), and the latest run
  is chosen once over both flow directions, because a later run can flip an id's flow direction.
  Every number on this page comes from the corrected tables.
- **Write-up review:** an Opus reviewer recomputed the numbers on this page from the stored tables
  and found them correct. The review changed the verdict, the outage wording, and the statement
  about sites sharing a name.

## Method

- **Architecture:** none. The experiment fits no forecasting model.
- **Training regime:** none.
- **Data:** Elexon's GP9 files (flow CDCA-I030), which experiment 768 (public GSP flows) downloaded,
  for 2021-11-01 to 2026-12-01. `e00773_build.py` reduces each monthly CSV to one row per id and
  half-hour: the first run's estimate flag, and the latest run's type, number, flag, and power. The
  latest run is chosen once over both flow directions, and a half-hour counts as estimated when any
  row of that run is flagged `T`.
- **Run rule:** the latest run available is the run of the latest type (in the order `DF`, `RF`,
  `R3`, `R2`, `R1`, `SF`, `II`) and, within that type, the highest CDCA run number. The first run is
  `II`.
- **Time:** Elexon's period start in UTC, as in experiment 769. The hour-of-day and weekday shares
  use the British clock.
- **Window:** 2021-12-02 to 2026-12-01, which is 5 years to the newest settlement date.
- **Spells:** stretches of consecutive half-hours of one id that are estimated in the latest run.
- **Simultaneous half-hours:** half-hours in which 10% or more of the ids reporting are estimated.
- **Roughness:** the absolute change between consecutive half-hours that are both estimated or both
  metered. A week is matched when it holds at least 48 changes of each type.
- **Experiment 771:** the 50 ids with `admitted` true in its `inputs/admission.parquet`, over its
  development window, in the latest run.
- **Scoring:** none. The decision rule is descriptive.

## Files

- `ml-experiments/00773-gsp-elexon-estimate-survey/e00773_build.py`: reads the GP9 zips that
  [experiment 768](../00768-gsp-level-shift-drivers-part-1/result.md) downloaded and writes
  `half_hours.parquet`.
- `ml-experiments/00773-gsp-elexon-estimate-survey/e00773_survey.py`: collapses the build step's
  rows to one row per id and half-hour (`collapsed.parquet`), and writes `tables/per_gsp.csv`.
- `ml-experiments/00773-gsp-elexon-estimate-survey/e00773_patterns.py`: writes the pattern tables
  and `tables/numbers.json`.
- `ml-experiments/00773-gsp-elexon-estimate-survey/e00773_figures.py`: draws the three figures in
  this folder.
- `data/ml-experiments/00773-gsp-elexon-estimate-survey/`: `half_hours.parquet`,
  `collapsed.parquet`, and `tables/`, written by this experiment, private, never committed.
- `per_gsp.csv` beside this page: the share of half-hours estimated per id, over the window and by
  year, in the first run and the latest run (public Elexon data).
- This experiment re-reads the raw files and does not import the module of [experiment
  769](../00769-walpole-series-27-step-versus-elexon/result.md).
