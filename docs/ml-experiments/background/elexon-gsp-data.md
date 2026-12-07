# Elexon's grid supply point data

**Elexon's public data on grid supply points (GSPs) gives half-hourly metered energy for 371 GSP
ids, and 1.7% of those half-hours over the last 5 years carry an "estimated" flag instead of a meter
reading.** The flag concentrates in a few ids and in spells that last for months. It does not show
the signature of a data-feed outage, and estimated values are not smoother than meter readings. This
page says what the data are, what experiment 769 found at Walpole and Bicker Fen, and what
[experiment 773](../00773-gsp-elexon-estimate-survey/result.md) found when it counted the flag
across every id.

## What the data are

- **The files are Elexon's flow CDCA-I030, published as the "GP9" zip files.** Each row holds one
  GSP id, one half-hour, one settlement run, a meter volume in MWh, an import or export indicator,
  the GSP group id, and an estimate indicator (disk; experiment 773).
- **Elexon describes the Central Data Collection Agent (CDCA) as collecting the data from the
  metering systems that parties to the Balancing and Settlement Code register.** The source for who
  owns the meters at each GSP is not established, and this page makes no claim about it
  (unchecked).
- **The estimate indicator is `T` where the volume is estimated and `F` where the volume is
  metered** (experiments 769 and 773; established).
- **Each half-hour is published several times, in settlement runs of increasing age and finality.**
  The run types, earliest first, are `II` (interim information), `SF` (initial settlement), `R1`,
  `R2`, `R3`, `RF`, and `DF` (final). A later run can replace an estimate with a meter reading, so
  every share of estimated half-hours depends on the run (experiment 773; established).
- **The files give each half-hour's volume under the period's start, and NGED's series are stamped at
  the period's end.** Move Elexon's stamp on by 30 minutes before joining the two
  ([experiment 769](../00769-walpole-series-27-step-versus-elexon/result.md); established).
- **Multiply the half-hourly volume in MWh by 2 to get MW, and make an import positive.** Some ids
  switch between import and export, because a later run can flip the direction of a half-hour. A
  half-hour's rows in one run are all in one direction, so take the latest run once per id and
  half-hour, over both directions, and sum only that run's rows (experiment 773; established).
- **Experiment 768's `gsp_power.parquet` holds 77 of the 371 ids and drops the estimate indicator
  and every run but the latest.** Experiment 773 reads the raw files instead, and keeps the
  indicator, the first run, and the latest run in
  `data/ml-experiments/00773-gsp-elexon-estimate-survey/half_hours.parquet` (disk).

## What experiment 769 found at Walpole and Bicker Fen

**At Walpole, Elexon flags every `WALP_1` half-hour from 16 August 2026 as estimated, and NGED's
series 27 and Elexon's flows split on that day.** From 15 October 2026 Elexon flags `WALP_B`, the
second Walpole id, too. Where Elexon's values are metered, series 27 and the sum of the two Walpole
ids differ by a mean of 3.7 MW, and where Elexon's values are estimated the mean difference is 77
MW. Bicker Fen's id, `BICF_1`, is estimated in 0.07% of its half-hours over the 5 years, and NGED's
series 28 agrees with it to a few MW throughout
([experiment 769](../00769-walpole-series-27-step-versus-elexon/result.md); 2 GSPs; provisional).

## What the survey of every id found

![Estimated share by week for each of 371 GSP ids](../00773-gsp-elexon-estimate-survey/estimate_map.svg)

**Figure 1: the share of half-hours estimated in each week, for each of the 371 ids.** Rows are
grouped by GSP group, and within a group the id with the highest mean share comes first. Long
horizontal bars are ids estimated for weeks or months, and a vertical column would be a feed outage
that hits many ids at once. The map shows many long bars and no such column.

**About 1.7% of GSP half-hours over the last 5 years are estimated in the latest run available, and
2.8% in the first run.** The window runs from 2021-12-02 to 2026-12-01 and holds 32.1 million
half-hours of 371 ids. Compare years on the first run (`II`), which every half-hour has: its share
is 2.1% to 2.9% in each of the calendar years 2022 to 2025, and 4.5% in 2026. The latest run is not
comparable across years, because the newest months have only early runs, which flag more. The share
in the latest run is 5.8% where that run is `II`, 5.9% for `SF`, 4.9% for `R1`, 3.8% for `R2`, 2.2%
for `R3`, 1.6% for `RF`, and 1.0% for `DF`. The latest-run share is 1.1% to 1.8% in 2022 to 2025
and 3.6% in 2026 (experiment 773; 371 ids, 5 years; provisional).

![Estimated share by day, and by year and run](../00773-gsp-elexon-estimate-survey/estimate_share.svg)

**Figure 2: the share of id half-hours estimated each day, and each year.** The daily share is the
mean over 7 days. The final run (`DF`) covers about 60% of the half-hours of 2024 and none of 2025 or
2026, so the rise in the latest-run share from 2025 mixes run age with any real change.

**Estimates are concentrated in a few ids.** Of the 371 ids, 49 have no estimated half-hour in the
window, 91 are estimated in more than 1% of their half-hours, and 14 in more than 10%. `TOWH` is
estimated in every half-hour of the window, which is 16.0% of all estimated half-hours on its own.
The 10 ids with the highest shares account for 37.4% of the estimated half-hours, and the top 50
account for 79.7% (experiment 773; provisional).

**Most of the estimated time sits in a few very long spells.** A spell is a run of consecutive
half-hours of one id that Elexon flags as estimated, in the latest run. The window holds 2,129
spells in 322 ids, and a spell that began before the window starts is cut at its start. The median
spell lasts 5 hours, 22% last 1 hour or less, and 83% last 24 hours or less. Yet the 80 spells
longer than 30 days hold 78% of all estimated hours, and spells longer than 7 days hold 89%
(experiment 773; provisional).

**Elexon's estimates do not show the signature of a data-feed outage.** In the latest run, no more
than 38 of the 371 ids (10.2%) are estimated in the same half-hour, and only 39 half-hours reach
10% of the ids. In the first run, 130 half-hours reach 10% of the ids, on 4 UTC days (2025-11-04,
2025-11-16, 2026-10-15, and 2026-10-29), with at most 44 ids (12.0%). Of the estimated half-hours,
99.7% fall in half-hours with fewer than 10% of ids estimated. The median UTC day has 5 ids with an
estimated half-hour, and 40% of the 12,628 id-days with an estimate fall on days with 10 or more
such ids. The flag therefore mostly marks a few ids at a time, not many ids at once (experiment 773;
provisional).

**The flag does not depend on the time of day or the day of the week.** The share of half-hours
estimated is between 1.63% and 1.74% for every half-hour of the day (British clock) and between
1.67% and 1.73% for every weekday, counting the half-hours where fewer than 10% of ids are estimated
(experiment 773; provisional).

**Ids that share a site name with another id are estimated about twice as often.** Elexon's files
do not say how many metering systems stand behind an id, so the survey uses a proxy: 24 ids share
the text before the underscore with another id, such as `WALP_1` and `WALP_B`. Their mean estimated
share is 3.6% and their median is 0.34%, against 1.6% and 0.11% for the other 347 ids (experiment
773; provisional).

**Spells of at least 6 hours do not start after unusually volatile stretches.** For each of 915
such spells, the mean absolute half-hour change in the 48 half-hours before the spell is ranked
within the same id's history. The median rank is 0.55, where 0.5 means no link, and 14.8% of the
spells follow a stretch in the most volatile 10% of the id's history, where 10% would mean no link.
The excess is small, and experiment 769 found no sign of volatility before the Walpole spells
either (experiment 773; provisional).

**At the newest published half-hour, 20 of the 371 ids are still estimated.** All 20 are in the
latest run `II`, where later runs may replace the estimates, because 369 of the 371 ids have only
`II` at their newest half-hour (experiment 773; provisional).

## Estimated values are not smoother than metered values

**In weeks where an id has both estimated and metered half-hours, the estimated values change by
about as much from one half-hour to the next as the metered values.** For each of the 169 ids with
a median daily range of at least 5 MW and at least one such week, the survey compares the mean
absolute change between consecutive half-hours of the same kind. The median ratio of estimated to
metered is 0.98, 94 ids are smoother in the estimated half-hours, and only 4 have a ratio below
0.5. The share of changes that are exactly zero is 0.00% in estimated half-hours and 0.04% in
metered ones, and the lag-1 autocorrelation of the changes is 0.29 in estimated half-hours and 0.26
in metered ones. Long spells give the same answer: in 102 ids with a spell of at least 7 days, the
median ratio of the mean change inside the spells to the mean change over all of the id's metered
half-hours is 0.97 (quartiles 0.83 and 1.05), and 7 ids have a ratio below 0.5 (experiment 773;
provisional).

![Mean absolute half-hour change, estimated against metered, for each id](../00773-gsp-elexon-estimate-survey/roughness.svg)

**Figure 3: the mean absolute half-hour change in estimated against metered half-hours, for each
id.** A dot on the dashed line means equal roughness.

## What the estimates would cost experiment 771's training rows

**Dropping the estimated rows would remove more than 5% of the rows of 1 of experiment 771's 50
admitted public GSPs.** Experiment 771 reads Elexon's latest run for the development window
2022-11-01 to 2026-06-30, which is 64,224 half-hours per id. Of those rows, 0.57% are estimated in
the latest run, 16 of the 50 GSPs have none, and the median share is 0.04%. The three highest are
`OLDB_1` (15.6%), `FERRA2` (4.6%), and `ELST_1` (3.2%). Only `OLDB_1` loses more than 5% of its
rows. Experiment 771's plan does not state whether it dropped estimated rows, and this page makes
no claim about what experiment 771 did (experiment 773; 50 GSPs; provisional).

## Working rules

- **Keep the estimate indicator and the run type whenever a table is built from the GP9 files.**
  The indicator is the only way to tell a meter reading from an estimate (experiments 769 and 773;
  provisional).
- **Do not treat an Elexon value flagged `T` as a check on NGED's telemetry.** The flag marks the
  Walpole values that disagree with NGED's series 27 (experiment 769; 2 GSPs; provisional).
- **State the run when quoting an Elexon share or value.** The latest run for the newest months is
  `II` or `SF`, and an estimate there may be replaced later (experiment 773; provisional).
