# Elexon's grid supply point data

**Elexon (the company that runs electricity settlement in Great Britain) publishes half-hourly
metered energy for 371 grid supply points (GSPs), and in the latest run 1.7% of those half-hours
over the last 5 years carry an "estimated" flag instead of a meter reading (2.8% in the first
run).** A GSP id is Elexon's code for one GSP, such as `WALP_1`. The flag concentrates in a few ids
and in spells that last for weeks or months. In the latest run it shows one outage-like day, and
estimated values change from one half-hour to the next about as much as meter readings do.

## What the data are

- **Elexon publishes each half-hour several times, in settlement runs of increasing age.** The run
  types, earliest first, are `II` (interim information), `SF` (initial settlement), `R1`, `R2`,
  `R3`, `RF` (final reconciliation), and `DF` (dispute final). A later run can replace an estimate
  with a meter reading, so every share of estimated half-hours depends on the run (experiment 773;
  established).
- **The files are Elexon's flow CDCA-I030, published as the "GP9" zip files.** Each row holds one
  GSP id, one half-hour, one settlement run, a meter volume in MWh, an import or export indicator,
  the GSP group id, and an estimate indicator (experiment 773; established).
- **The estimate indicator is `T` where the volume is estimated and `F` where the volume is
  metered** (experiments 769 and 773; established).
- **Elexon describes the Central Data Collection Agent (CDCA) as collecting the data from the
  metering systems that parties to the Balancing and Settlement Code register.** Who owns the
  meters at each GSP is not recorded in the files (unchecked).
- **The files give each half-hour's volume under the period's start, and NGED's telemetry series
  for a GSP is stamped at the period's end.** Move Elexon's stamp on by 30 minutes before joining
  Elexon's flows to NGED's series
  ([experiment 769](../00769-walpole-series-27-step-versus-elexon/result.md); established).
- **Multiply the half-hourly volume in MWh by 2 to get MW, and make an import positive**
  (experiment 773; established).
- **Take the latest run once per id and half-hour, over both flow directions.** A half-hour's rows
  in one run are all in one direction, and a later run can flip the direction, so summing the rows
  of every run would mix an old run with a newer one (experiment 773; established).
- **Experiment 768's `gsp_power.parquet` holds 77 of the 371 ids and drops the estimate indicator
  and every run but the latest.** Experiment 773 reads the raw files instead, and keeps the
  indicator, the first run, and the latest run in
  `data/ml-experiments/00773-gsp-elexon-estimate-survey/half_hours.parquet` (disk).

## What experiment 769 found at Walpole and Bicker Fen

**Elexon flags every `WALP_1` half-hour from 16 August 2026 as estimated.** NGED's series 27 and
Elexon's flows start to differ on that day. From 15 October 2026 Elexon flags `WALP_B`, the second
Walpole id, too. Where Elexon's values are metered, series 27 and the sum of the two Walpole ids
differ by a mean of 3.7 MW, and where Elexon's values are estimated the mean difference is 77 MW.
NGED's series 28 agrees with Elexon's `BICF_1`, the Bicker Fen id, to within a few MW throughout
([experiment 769](../00769-walpole-series-27-step-versus-elexon/result.md); 2 GSPs; provisional).
Experiment 773 finds that `BICF_1` is estimated in 0.07% of its half-hours over the 5 years
(experiment 773; provisional).

## What the survey of every id found

![Estimated share by week for each of 371 GSP ids](../00773-gsp-elexon-estimate-survey/estimate_map.svg)

**Figure 1: the share of half-hours estimated in each week, for each of the 371 ids.** Rows are
grouped by GSP group, and within a group the id with the highest mean share comes first. Long
horizontal bars are ids estimated for weeks or months. A weekly map cannot show an event that lasts
one day.

**In the latest run, 1.7% of GSP half-hours over the last 5 years are estimated, and 2.8% in the
first run.** The window runs from 2021-12-02 to 2026-12-01 and holds 32.1 million half-hours of 371
ids. Compare years on the first run (`II`), which nearly every half-hour has: its share is 2.1% to
2.9% in each of the calendar years 2022 to 2025, and 4.5% in 2026. The latest run is not comparable
across years, because the newest months have only early runs, which flag more (experiment 773; 371
ids, 5 years; provisional).

**The share in the latest run falls as that run gets later.** The share is 5.8% where the latest
run is `II`, 5.9% for `SF`, 4.9% for `R1`, 3.8% for `R2`, 2.2% for `R3`, 1.6% for `RF`, and 1.0% for
`DF`. The latest-run share is 1.1% to 1.8% in 2022 to 2025 and 3.6% in 2026 (experiment 773;
provisional).

![Estimated share by day, and by year and run](../00773-gsp-elexon-estimate-survey/estimate_share.svg)

**Figure 2: the share of half-hours of all ids that are estimated, each day and each year.** The
daily share is the mean over 7 days. The final run (`DF`) covers about 60% of the half-hours of 2024
and none of 2025 or 2026, so the rise in the latest-run share from 2025 to 2026 mixes run age with
any real change.

**Estimates are concentrated in a few ids.** Of the 371 ids, 49 have no estimated half-hour in the
window, 91 are estimated in more than 1% of their half-hours, and 14 in more than 10%. `TOWH` alone
is estimated in every half-hour of the window and holds 16.0% of all estimated half-hours. The 10
ids with the highest shares account for 37.4% of the estimated half-hours, the top 20 for 53.6%, and
the top 50 for 79.7% (experiment 773; provisional).

**Most of the estimated time sits in a few very long spells.** A spell is a stretch of consecutive
half-hours of one id that Elexon flags as estimated in the latest run. The window holds 2,129 spells
in 322 ids, and a spell that began before the window starts is cut at its start. The median spell
lasts 5 hours, 22% last 1 hour or less, and 83% last 24 hours or less. Yet the 80 spells longer than
30 days hold 78% of all estimated hours, and spells longer than 7 days hold 89% (experiment 773;
provisional).

**In the latest run, no more than 10.2% of the ids are estimated in the same half-hour.** At most
38 of the 371 ids are estimated at once, and 39 half-hours have 10% or more of the ids estimated,
all on UTC day 2026-10-29. In the first run, 130 half-hours have 10% or more of the ids estimated,
on 4 UTC days (2025-11-04, 2025-11-16, 2026-10-15, and 2026-10-29), with at most 44 ids (12.0%).
These days look like outages, and in the latest run the 39 half-hours hold 0.3% of the estimated
half-hours. The median UTC day has 5 ids with an estimated half-hour, and 40% of the 12,628 id-days
with an estimate fall on days when 10 or more ids have one (experiment 773; provisional).

**The flag does not depend on the time of day or the day of the week.** The share of half-hours
estimated is between 1.63% and 1.74% for every half-hour of the day (British clock) and between
1.67% and 1.73% for every weekday, counting the half-hours where fewer than 10% of ids are
estimated (experiment 773; provisional).

**Ids that share a site name with another id have a higher mean share, but two sites account for
the difference.** Elexon's files do not say how many metering systems stand behind an id, so the
survey uses a stand-in: 24 ids share the text before the underscore with another id, such as
`WALP_1` and `WALP_B`. Their mean estimated share is 3.6%, against 1.6% for the other 347 ids.
Without the sites `BARKR` and `LITT`, the mean for the remaining 20 ids is 1.6% (experiment 773;
provisional).

**Spells of at least 6 hours follow unusually volatile stretches only slightly more often than
chance would predict.** For each of 915 such spells, the mean absolute half-hour change in the 48
half-hours before the spell is ranked within the same id's history. The median rank is 0.55, where
0.5 means no link, and 14.8% of the spells follow a stretch in the most volatile 10% of the id's
history, where 10% would mean no link (experiment 773; provisional).

**At the newest published half-hour, 20 of the 371 ids are still estimated.** All 20 are in run
`II`, which a later run may replace. Of the 371 ids, 369 have only `II` at their newest half-hour
(experiment 773; provisional).

## Estimated values and metered values

**In weeks where an id has both estimated and metered half-hours, estimated values are about as
rough as metered values.** For each of 169 ids with a median daily range of at least 5 MW, the
survey compares the mean absolute change between consecutive half-hours of the same type (both
estimated, or both metered), in weeks with at least 48 changes of each type. The median over ids of
the ratio, estimated to metered, is 0.98. Of the 169 ids, 94 have smaller mean changes in their
estimated half-hours, and 4 have a ratio below 0.5. Most ids rest on 1 or 2 such weeks. The median
over ids of the share of changes that are exactly zero is 0.00% in estimated half-hours and 0.04% in
metered ones, and the median over ids of the lag-1 autocorrelation of the changes (the correlation
between one change and the next) is 0.29 in estimated half-hours and 0.26 in metered ones
(experiment 773; provisional).

**Long spells give the same ratio.** For 102 ids with a spell of at least 7 days, the median ratio
of the mean change inside the spells to the mean change over all of the id's metered half-hours is
0.97 (quartiles 0.83 and 1.05), and 7 ids have a ratio below 0.5 (experiment 773; provisional).

![Mean absolute half-hour change, estimated against metered, for each id](../00773-gsp-elexon-estimate-survey/roughness.svg)

**Figure 3: the mean absolute half-hour change in estimated against metered half-hours, for each
id.** A dot on the dashed line means estimated and metered half-hours change equally, and a dot
below it means the estimated values are smoother.

## How many of experiment 771's training rows are estimated

**Of experiment 771's 50 admitted public GSPs, 0.57% of the rows are estimated, and dropping them
would remove more than 5% of the rows of only one GSP.** Experiment 771 reads Elexon's latest run
for the development window 2022-11-01 to 2026-06-30, which is 64,224 half-hours per id. Of the 50
GSPs, 16 have no estimated row, and the median share is 0.04%. The three highest are `OLDB_1`
(15.6%), `FERRA2` (4.6%), and `ELST_1` (3.2%). Experiment 771's plan does not say whether the
estimated rows were dropped (experiment 773; 50 GSPs; provisional).

## Working rules

- **Keep the estimate indicator and the run type whenever a table is built from the GP9 files.**
  The indicator is the only field in the files that tells a meter reading from an estimate
  (experiments 769 and 773; provisional).
- **On the two GSPs checked, an Elexon value flagged `T` was not a reliable check on NGED's
  telemetry.** The flag marks the Walpole values that disagree with NGED's series 27 (experiment
  769; 2 GSPs; provisional).
- **State the run when quoting an Elexon share or value.** The latest run for the newest months is
  `II` or `SF`, and an estimate there may be replaced later (experiment 773; provisional).
- **Elexon's regional values reach the public about 5 to 10 days after the settlement day, so a
  group's newest 6 to 8 history days are hidden at a 09:00 UTC origin.** A history grid must mask
  each token by the publication time of its newest settlement run (experiment 801; 14 GSP groups,
  448 origins; provisional).
- **Elexon's national INDO is never revised and is published at least 60 minutes after each
  hour.** Every national history token that ends by the measured cutoff is visible at the origin
  (experiment 801; 448 origins; provisional).
