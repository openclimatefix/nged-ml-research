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
  Elexon's estimate indicator (`T`) is rare across grid supply points (GSPs) and, where it appears,
  it comes in spells that hit many GSPs at once (a data-feed outage) rather than one GSP at a time.
prediction: >-
  Written before any count. Under 2% of GSP half-hours over the last 5 years carry `T` in the latest
  run; at least half of the id-days with a `T` fall on days when 10 or more ids carry a `T`; the share
  is higher in the first run (II) than in the latest run.
decision_rule: >-
  Descriptive. The hypothesis is supported if all three parts of the prediction hold. Each part is
  reported with its number whatever the outcome. Two parts hold, so the verdict is partly supported.
benchmark: >-
  Not applicable.
row_set_id: >-
  Not applicable: no forecast is scored.
metric: >-
  Share of GSP half-hours whose estimate indicator is `T`, by year and GSP, for the first run and
  the latest run.
verdict: partly supported
best_arm: >-
  Not applicable: no arms. In the latest run, 1.7% of the half-hours of 371 GSP ids are estimated
  : >-
  Two of the three predictions hold: 1.7% of half-hours are estimated in the latest run, below the
  predicted 2%, and the first run flags more (2.8%). The third fails: only 40% of the id-days with
  an estimate fall on days when 10 or more ids are estimated, and no half-hour has more than 10.2%
  of the ids estimated, so the data show no feed-outage signature.
lessons: >-
  The estimated half-hours sit in a few ids and a few spells: 10 ids hold 37.4% of them and 80
  spells longer than 30 days hold 78% of the estimated hours. The flag does not follow the time of
  day, the weekday, or a volatile stretch of power, and estimated values change from one half-hour
  to the next about as much as metered values do (median ratio 0.98).
take_home_message: >-
  Elexon flags 1.7% of its public grid supply point half-hours as estimated rather than metered,
  and most of those half-hours belong to a few ids that stay estimated for months, not to short
  outages that hit many ids together. Estimated values are not smoother than meter readings, so
  dropping them from training would remove little data (0.57% of the rows of experiment 771's 50
  public GSPs), and the choice should rest on whether the values are right, not on how they look.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Keep Elexon's estimate indicator and run type in every table built from the GP9 files, and
    quote the run with any share of estimated half-hours (Survey result).
  - >-
    Do not expect estimated Elexon values to be smoother than metered ones when judging whether to
    drop them from training; test the values against a second source instead (Roughness).
  - >-
    Check an id for an estimated spell before using its recent values as a target, because 20 of
    371 ids are still estimated at the newest half-hour (Open spells).
---

**We asked how much of Elexon's public data on grid supply points (GSPs) is flagged as estimated
rather than metered, and whether the flag follows a pattern.** We read Elexon's half-hourly
metered volumes for all 371 GSP ids in its public files, over the 5 years to 1 December 2026. We
counted the half-hours that carry the estimate flag, in the first published run of each
half-hour and in the latest run, and looked for patterns across ids and across time. We also
compared how much estimated and metered values change from one half-hour to the next, and counted
the estimated rows among the 50 public GSPs that experiment 771 (a neural network trained on many
GSPs) trains on.

**The result is that 1.7% of half-hours are estimated in the latest run and 2.8% in the first run,
and the estimates sit mostly in a few ids and a few spells that last for months.** The 10 ids with
the highest shares hold 37.4% of the estimated half-hours. The 80 spells longer than 30 days hold
78% of the estimated hours, and the median of the 2,129 spells is 5 hours. No half-hour has more
than 38 of the 371 ids (10.2%) estimated in the latest run, so the data show no feed-outage
signature. The estimated values change from one half-hour to the next about as much as metered
values do.

**Verdict: partly supported.** The prediction had three parts. First, under 2% of half-hours are
estimated in the latest run: 1.7%, so this part holds. Second, at least half of the id-days with an
estimate fall on days when 10 or more ids are estimated: 40%, so this part fails. Third, the first
run flags more than the latest: 2.8% against 1.7%, so this part holds. A day here is a UTC day, and
an id-day is one id on one day. The committed plan wrote "spell-days" for the second part, and the
measure is id-days. The background page [Elexon's grid supply point
data](../background/elexon-gsp-data.md) digests the result.

## Figures

![Estimated share by week for each of 371 GSP ids](estimate_map.svg)

**Figure 1: the share of half-hours estimated in each week, for each id.** Rows are grouped by GSP
group (Elexon's name for the region, then the number of ids), and the id with the highest mean
share comes first in its group. The colour is the share of the week's half-hours that Elexon flags
as estimated in the latest run, and a blank cell means none. Long horizontal bars are ids estimated
for weeks or months. The map has no vertical column across many rows, which a feed outage would
leave.

![Estimated share by day and by year](estimate_share.svg)

**Figure 2: the share of id half-hours estimated each day (7-day mean), and each year.** The first
run flags more than the latest run in every year. Compare years on the first run: the latest run
mixes run age with year, because the newest months have only early runs. The figures for 2021 cover
December only, and the figures for 2026 end on 1 December.

![Estimated against metered mean absolute change per id](roughness.svg)

**Figure 3: the mean absolute change between consecutive half-hours, in estimated and in metered
half-hours, for each id.** Each dot is one id, in weeks where the id has at least 48 changes of
each kind. Dots below the dashed line mean the estimated values are smoother.

## Survey result

**The share depends on the run.** The window holds 32.1 million half-hours of 371 ids, from
2021-12-02 to 2026-12-01. The rule for "the latest run available" is: for each half-hour, take the
run with the latest type (`DF`, then `RF`, `R3`, `R2`, `R1`, `SF`, `II`) and then the highest CDCA
run number, once per id and half-hour over both flow directions. The first run is `II`. Over the
window, 2.8% of the half-hours are estimated in the first run and 1.7% in the latest run. In
calendar years 2022 to 2025 the first-run share is 2.1% to 2.9% and the latest-run share is 1.1%
to 1.8%. In 2026 the shares are 4.5% and 3.6%. The latest-run share is 5.8% where the latest run
is `II`, 5.9% for `SF`, 4.9% for `R1`, 3.8% for `R2`, 2.2% for `R3`, 1.6% for `RF`, and 1.0% for
`DF`. The per-id table, with the share by year, is [`per_gsp.csv`](per_gsp.csv).

**Estimates concentrate in a few ids.** 49 of 371 ids have no estimated half-hour, 91 have more
than 1%, and 14 have more than 10%. `TOWH` is estimated in every half-hour of the window. The 3
highest ids hold 23.3% of the estimated half-hours, the 10 highest hold 37.4%, the 20 highest hold
53.6%, and the 50 highest hold 79.7%.

**Spells are many but short, and the few long spells hold most of the hours.** The window holds
2,129 spells in 322 ids, and a spell that began before the window starts is cut at its start. The
median spell is 5 hours, 22% last at most 1 hour, 83% last at most 24 hours, and the 90th
percentile is 89.5 hours. The 80 spells over 30 days hold 78% of the estimated hours, and spells
over 7 days hold 89%.

**Simultaneous estimates are rare.** In the latest run, at most 38 ids (10.2% of the ids
reporting) are estimated in one half-hour, and 39 half-hours reach 10%. In the first run, 130
half-hours reach 10%, on the UTC days 2025-11-04, 2025-11-16, 2026-10-15, and 2026-10-29, with at
most 44 ids (12.0%). The median UTC day has 5 ids with an estimated half-hour, and 40% of the
12,628 id-days with an estimate fall on days with 10 or more such ids.

**The flag does not follow the clock or the volatility.** The share is between 1.63% and 1.74% in
every half-hour of the day and between 1.67% and 1.73% on every weekday. For the 915 spells of at
least 6 hours, the median rank of the preceding 24 hours' volatility within the id's history is
0.55 (0.5 means no link), and 14.8% of the spells follow the most volatile 10% of stretches.

**Ids that share a site name with another id are estimated about twice as often.** 24 ids share the
text before the underscore with another id. Their mean share is 3.6% (median 0.34%), against 1.6%
(median 0.11%) for the other 347 ids. The proxy is rough, because the files do not say how many
metering systems an id has.

## Open spells

**At the newest published half-hour, 20 of the 371 ids are still estimated.** All 20 are in run
`II`, where a later run may replace the estimate.

## Roughness

**Estimated values are not smoother than metered values.** In weeks with at least 48 consecutive
changes of each kind, 169 ids with a median daily range of at least 5 MW give a median ratio of 0.98
for the mean absolute change, estimated over metered. 94 ids are smoother in estimates, and 4 have a
ratio below 0.5. Exact-zero changes are 0.00% of estimated changes and 0.04% of metered changes, and
the lag-1 autocorrelation is 0.29 for estimated changes and 0.26 for metered changes. For long
spells, 102 ids give a median ratio of 0.97 (quartiles 0.83 and 1.05).

**Experiment 771's training window holds 0.57% estimated rows.** The window is 2022-11-01 to
2026-06-30, over its 50 admitted public GSPs, in the latest run. 16 GSPs have none and the median
is 0.04%. Only `OLDB_1` (15.6%) loses more than 5% of its rows if estimated rows are dropped. The
next highest are `FERRA2` (4.6%) and `ELST_1` (3.2%). This page makes no claim about what experiment
771 did with them.

## Checks

- **Median forecast minus mean forecast:** not applicable, no forecast.
- **Error of the mean or median forecast beside every quantile-score contrast:** not applicable.
- **Triggers fired:** none. Experiment 769's `WALP_1` result agrees: `WALP_1` is estimated in 9.2%
  of its half-hours over the window and 40.0% in 2026, and `BICF_1` in 0.07%.
- **Opus code review, triaged.** The reviewer found two bugs, and both are fixed and every number
  on this page was recomputed after the fixes. First, 3 ids (`AXMI_H`, `ECLA_H`, `FERRB1`) sit in
  two GSP groups in the files, which duplicated their rows and split their spells into about 9,900
  false half-hour spells; the key no longer includes the group. Second, a later run can flip an
  id's flow direction, which mixed an old run's rows with a new run's; the latest run is now chosen
  once over both directions. The reviewer also noted that the year comparison mixes run age with
  year (the page compares years on the first run), that the second prediction used UTC days and
  id-days (the page says so), and that a spell begun before the window is cut at its start (the
  page says so). A suggested sort-before-group-by guard was not applied, because `sort_by` inside
  the aggregation already fixes the order.

## Method

- **Architecture:** none. The experiment fits no model.
- **Training regime:** none.
- **Data:** Elexon's GP9 files (flow CDCA-I030), which experiment 768 downloaded, for 2021-11-01 to
  2026-12-01. `e00773_build.py` reduces each monthly CSV to one row per id, half-hour, and flow
  half-hour: the first run's estimate flag, and the latest run's type, number, flag, and power. The
  latest run is chosen once over both flow directions, and a half-hour counts as estimated when any
  row of that run is flagged `T`.
- **Run rule:** the latest run available means the latest run type, then the highest CDCA run
  number, and the first run means `II`.
- **Time:** Elexon's period start in UTC, as in experiment 769.
- **Window:** 2021-12-02 to 2026-12-01, which is 5 years to the newest settlement date.
- **Spells:** runs of consecutive estimated half-hours of one id in the latest run.
- **Concurrency:** a half-hour is wide when 10% or more of the ids reporting it are estimated.
- **Roughness:** the absolute change between consecutive half-hours that are both estimated or
  both metered. A week is matched when it holds at least 48 changes of each kind.
- **Experiment 771:** the 50 ids with `admitted` true in its `inputs/admission.parquet`, over its
  development window, latest run.
- **Scoring:** none. The decision rule is descriptive.

## Files

- `ml-experiments/00773-gsp-elexon-estimate-survey/e00773_build.py`: reads the GP9 zips that
  [experiment 768](../00768-gsp-level-shift-drivers-part-1/result.md) downloaded and writes
  `half_hours.parquet`.
- `ml-experiments/00773-gsp-elexon-estimate-survey/e00773_survey.py`: collapses import and export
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
