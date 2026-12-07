---
id: "00769"
slug: walpole-series-27-step-versus-elexon
title: >-
  Does NGED's Walpole series 27 fall from 24 October 2026 while Elexon's settled flows at Walpole
  do not?
theme: lsc-detectors
also_relevant_to: []
status: finished
date: 2026-12-05
kind: other
size: >-
  Small, a plot of two stored tables with no model. (1) Stored: `report.txt`, `agreement.txt`, and
  `gp9_runs.parquet` (Elexon's settlement runs and estimate flags for three GSP ids) under
  data/ml-experiments/00769-walpole-series-27-step-versus-elexon/. (2) One design: plot both
  sources unchanged. (3) Callers: this folder's scripts only. (4) Serving path and degradation
  rule: not touched. CPU only. Reviews: one Opus results review, which found that the split
  between the two sources starts on 16 August 2026; one prose review; and a second Opus review
  of the data and plots, which found that Elexon flags its Walpole values as estimated from 16
  August 2026.
hypothesis: >-
  NGED's series 27 (Walpole grid supply point) changes level on 24 October 2026, and the public
  Elexon flows at Walpole (ids `WALP_1` and `WALP_B`) do not.
prediction: >-
  Written from the window means of experiment 768, before the plots were drawn. The mean of series
  27 falls by about 200 MW between 10 to 23 October and 24 October to 9 November, and the Elexon
  sum moves by under 20 MW.
decision_rule: >-
  Descriptive. The hypothesis is supported if the mean of series 27 falls by more than 150 MW
  between the two windows and the mean of the Elexon sum moves by under 20 MW. Both conditions
  hold (a fall of 205 MW and a move of 9 MW). The hypothesis names only 24 October, and the page
  shows that series 27 and the Elexon sum had already split on 16 August.
benchmark: >-
  Not applicable.
row_set_id: >-
  Not applicable: no forecast is scored.
metric: >-
  Mean power in MW over half-hours that have all four series.
verdict: supported
best_arm: >-
  Not applicable: no arms. Series 27 averages 196.3 MW before and -8.8 MW after; the Elexon sum
  averages 131.0 MW and 140.2 MW.
headline: >-
  The window means move the way the hypothesis predicts. Series 27 had already split from the
  Elexon sum on 16 August 2026, the day from which Elexon flags every `WALP_1` value as estimated
  rather than metered, so the public data hold no metered reading to check series 27 against.
lessons: >-
  Since December 2021, series 27 and the Elexon sum differ by a mean of 3.7 MW where Elexon's
  values are metered and by 77 MW where Elexon flags them as estimated. Every Walpole split since
  2022 except October 2022 falls on Elexon's estimated half-hours, and in the spell of December
  2025 to January 2026 the later R3 run moved Elexon's estimates most of the way to series 27.
  Series 28 agrees with Elexon's `BICF_1` to a few MW over its whole history.
take_home_message: >-
  NGED's Walpole series 27 matched the public Elexon flows at Walpole to a few MW until 15 August
  2026. From 16 August Elexon flags every value of `WALP_1`, the larger of Walpole's two Elexon
  ids, as estimated rather than metered, and from 15 October it flags `WALP_B` too. Series 27
  departs from those estimates by tens to hundreds of MW, and averages -9 MW from 24 October to 9
  November against 140 MW in Elexon's estimates. The public data therefore cannot confirm or
  contradict series 27 after 15 August, and the questions for NGED are why Elexon's Walpole
  values are estimated and whether anything at Walpole changed on 24 October.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Do not use Elexon's `WALP_1` or `WALP_B` as a check on series 27 where Elexon flags the value as
    estimated (flow CDCA-I030's estimate indicator); keep the flag when building any table from
    Elexon's GP9 files (When the two sources agree).
  - >-
    Do not use series 27 as a Walpole training target from 2026-10-24 until NGED says whether its
    telemetry or circuits changed (Figures).
---

**NGED's series 27 for Walpole grid supply point matched the public Elexon flows at Walpole to a
few MW from December 2021 to 15 August 2026, then split from them.** Series 27 ran above the Elexon
sum from 16 August, and it fell below the Elexon sum from 24 October. Series 27 averaged 196 MW
from 10 to 23 October and -9 MW from 24 October to 9 November, while the Elexon sum stayed near 131
MW and 140 MW. We drew NGED's half-hourly series 27 on the same axes as Elexon's two settled flows
at Walpole, `WALP_1` and `WALP_B`, and their sum. Import is positive in every series.

**From 16 August 2026, Elexon's Walpole values are estimates, not meter readings.** Elexon's flow
CDCA-I030 marks each half-hour's volume as estimated or metered. Elexon marks every half-hour of
`WALP_1` as estimated from the start of 16 August 2026 (British time) to the last half-hour
published, 1 December 2026, and every half-hour of `WALP_B` from 15 October 2026. The split between
the two sources therefore starts on the day Elexon stops publishing metered values for `WALP_1`.
The public data cannot say whether series 27 is right after 15 August, and this page leaves the
cause to NGED (see "What is and is not known").

## Figures

![Two panels. Top: half-hourly power, 10 October to 9 November 2026, of NGED series 27 (thick
orange line), the sum of Elexon's WALP_1 and WALP_B (thinner blue line drawn on top), and the two
Elexon ids alone (thin sky-blue line and thin dashed green line). Bottom: the same four series as
daily means, each drawn at noon, on the same date axis. Light grey shading marks the whole window,
in which Elexon flags every WALP_1 value as estimated; darker shading from 15 October marks where
WALP_B is estimated too. A dashed line marks 24 October and a dotted line marks 21 October, when
Elexon's run type changes from R1 to initial settlement. After 24 October series 27 falls below the
Elexon sum: its daily mean is below 0 MW from 30 October to 11 November, while the Elexon sum's
daily mean stays between about 90 and 175 MW.](figures/step_window.svg)

**Series 27 falls from 24 October and is below 0 MW on every day from 30 October to 11
November.** The daily mean was 258 to 273 MW on 21 and 22 October, 106 MW on 24 October, 18 MW on
25 October, and below 0 MW from 30 October to 11 November. The fall is not smooth, because 26
October is back at 177 MW. Every Elexon value of `WALP_1` in this window is an estimate, and so is
every value of `WALP_B` from 15 October. The Elexon runs are R1 (first reconciliation) for 10 to 20
October and initial settlement for 21 October onward.

![Daily mean power, 1 July to 30 November 2026, of NGED series 27 (thick orange line), the sum of
Elexon's WALP_1 and WALP_B (thinner blue line on top), and the two Elexon ids alone (thin lines,
WALP_B dashed). Light grey shading from 16 August marks where Elexon flags WALP_1 as estimated, and
darker shading from 15 October marks where WALP_B is estimated too. Dotted lines mark the changes of
Elexon run type, and dashed lines mark 16 August and 24 October. Series 27 lies on the Elexon sum
until 15 August, runs above it from 16 August to late October, then falls below it and swings
widely.](figures/context.svg)

**Series 27 stays far from the Elexon sum after 24 October, in both directions.** From 12 November
to 1 December, the daily mean of series 27 ranges from -256 to 329 MW, and the Elexon sum's daily
mean stays between 87 and 175 MW from 24 October to 1 December. There is no new steady level, so
"step" describes only the 24 October fall.

## When the two sources agree

**Where Elexon's values are metered, NGED's data and Elexon's settled flows agree to a few MW, so
the split at Walpole in 2026 is far larger than the usual gap between the two sources.** We compare
two NGED grid supply points (GSPs) with Elexon's metered flows (flow CDCA-I030). NGED's series 27
(Walpole) is compared with the sum of Elexon's GSP ids `WALP_1` and `WALP_B`, and NGED's series 28
(Bicker Fen) with Elexon's `BICF_1`. Elexon files `WALP_1` under GSP group `_A` (Eastern) and
`WALP_B` and `BICF_1` under GSP group `_B` (East Midlands). The mapping is experiment 768's, and a
correlation check confirms the mapping: over the agreeing half-hours the correlation is 0.9999 at
Walpole and 0.9994 at Bicker Fen.

![Six panels, one week each, of half-hourly power in MW: Walpole and Bicker Fen for 3 to 9 February
2025, 2 to 8 June 2025, and 20 to 26 October 2025, the week of Walpole's largest flow (507 MW). In
every panel NGED's series (thick orange line) lies under Elexon's settled flow (thin blue line).
The mean difference per week is -3.7, -2.9, and -4.3 MW at Walpole and -0.6, 0.3, and 0.0 MW at
Bicker Fen. Light grey shading marks the 10 half-hours that Elexon flags as estimated, all at
Walpole in the week of 20 October 2025; the other five panels have none.](figures/agree_weeks.svg)

**In three ordinary weeks of 2025 the two lines lie on top of each other at both GSPs.** At Walpole,
NGED's series sits 3 to 4 MW below the Elexon sum in every week, and every half-hour's difference
falls between -6.5 and 3.6 MW. At Bicker Fen every half-hour's difference falls between -2.7 and 1.3
MW. The weeks are a winter week, a summer week, and the week holding Walpole's largest flow in the
agreeing period (507 MW at 18:00 UTC on 20 October 2025). Light grey shading in a panel marks
half-hours that Elexon flags as estimated, not metered. The six panels hold 10 such half-hours, all
in the Walpole panel of the week of 20 October 2025, and the two lines still lie on top of each
other there.

![Two columns, Walpole and Bicker Fen. Top: a binned scatter of NGED's half-hourly power against
Elexon's, with the 1:1 line; nearly every half-hour sits on the line. Bottom: histograms of NGED
minus Elexon, clipped at plus and minus 15 MW. Walpole: mean -3.2 MW, 95% of half-hours between -6.3
and -0.4 MW. Bicker Fen: mean 0.6 MW, 95% of half-hours between -1.2 and 3.9 MW, with a second hump
near +2.5 MW.](figures/agree_scatter.svg)

**Over the whole agreeing period, 95% of half-hours differ by less than 7 MW at Walpole and by less
than 4 MW at Bicker Fen.** The agreeing period is all of Bicker Fen's history (119,829 half-hours,
December 2019 to December 2026) and Walpole's half-hours from 1 December 2021 to 15 August 2026,
less three spells of disagreement (79,341 half-hours). The three Walpole spells are 4 October to 1
November 2022, 2 to 3 December 2025, and 22 December 2025 to 25 January 2026: the runs of days that
hold a half-hour differing by more than 15 MW. Walpole's difference has a mean of -3.2 MW and a 95%
range of -6.3 to -0.4 MW, so NGED reads a steady 3 MW below Elexon. Bicker Fen's difference has a
mean of 0.6 MW and a 95% range of -1.2 to 3.9 MW. Under 0.1% of the agreeing half-hours differ by
more than 15 MW at either GSP. The agreeing half-hours include 1,210 at Walpole and 113 at Bicker Fen that Elexon
flags as estimated, because the agreeing period removes spells of disagreement, not flagged
half-hours.

![Two panels, December 2019 to December 2026, of NGED minus Elexon on a symmetric-logarithmic axis:
each UTC day's mean as a line and the day's 5% to 95% range of half-hours as a band. A black strip
along the foot of each panel marks the half-hours Elexon flags as estimated, and a spell shorter
than 4 days is drawn 4 days wide so that it shows. Bicker Fen's brief excursions in early 2020 and
July 2025 sit on half-hours that Elexon flags as estimated. Walpole: the
difference swings by up to about 100 MW either way until 30 November 2021, sits near -3 MW from 1
December 2021, leaves that level in October 2022 and in December 2025 to January 2026, and splits
again from 16 August 2026; the last two departures sit over the black strip. Bicker Fen: the
difference stays between about -3 and +4 MW throughout, with brief excursions in early 2020 and
July 2025.](figures/difference_history.svg)

**Since December 2021, every Walpole split but one falls on half-hours that Elexon flags as
estimated.** Over the 79,523 half-hours since 1 December 2021 where both Walpole ids are metered,
series 27 differs from the Elexon sum by a mean absolute 3.7 MW, and 1.3% of half-hours differ by
more than 15 MW. Over the 8,157 half-hours where Elexon estimated either id, the mean absolute
difference is 77.3 MW, and 73% of half-hours differ by more than 15 MW. Both December 2025 spells
and the split from 16 August 2026 lie wholly on estimated half-hours. The October 2022 spell holds
no estimated half-hour, so the estimate flag does not explain the October 2022 spell. Elexon's
estimates are not always far off: Elexon also estimated `WALP_1` from 11 to 29 October 2023, and
series 27 stayed within a few MW of the Elexon sum then.

**Elexon revised its December 2025 estimates towards series 27 in a later settlement run.** From
22 December 2025 to 25 January 2026, the interim (II), initial settlement (SF), R1, and R2 runs
publish the same estimates, which differ from series 27 by a mean absolute 160.6 MW. The R3 run
replaced those estimates with values that differ from series 27 by a mean absolute 41.8 MW, though
Elexon still flags the R3 values as estimated.

**Walpole's series 27 matched Elexon to a few MW only from 1 December 2021, while Bicker Fen's
series 28 matched Elexon for the whole history.** Before 1 December 2021, series 27 tracked the
Elexon sum closely in shape but at about 0.64 times its size: the correlation over those 34,483
half-hours is 0.977, the slope of series 27 on the Elexon sum is 0.64, and 95% of half-hours differ
by between -134 and 119 MW. Between 30 November and 1 December 2021, the gap drops from tens of MW
to a steady -3 MW. The October 2022 spell shows series 27 at a different scale from the Elexon sum
(a slope of 0.78). Bicker Fen has 25 days with a half-hour beyond 15 MW in 7 years. Of those days,
17 fall between December 2019 and February 2020, and the largest excursion, 146 MW on 15 July 2025,
falls in a day and a half that Elexon estimated.

## The numbers

Means are over the half-hours that have all four series, 672 before and 804 after (4 November has
only 36 of series 27's 48 half-hours and is left out of the daily panels, so the daily lines bridge
that day). Every Elexon value of `WALP_1` in both windows is an estimate, and so is every value of
`WALP_B` from 15 October.

| Series | 10 to 23 Oct 2026 (MW) | 24 Oct to 9 Nov 2026 (MW) |
|---|---|---|
| NGED series 27 | 196.3 | -8.8 |
| Elexon `WALP_1` | 101.6 | 99.7 |
| Elexon `WALP_B` | 29.5 | 40.5 |
| Elexon `WALP_1` + `WALP_B` | 131.0 | 140.2 |

Series 27 is 65.3 MW above the Elexon sum before 24 October and 149.0 MW below it after. The two
sources split earlier than 24 October. The table gives series 27 minus the Elexon sum, as daily
means:

| Period | Days | Mean (MW) | Mean absolute (MW) | Standard deviation (MW) |
|---|---|---|---|---|
| 2025 | 364 | -2.7 | 3.9 | 4.7 |
| 1 Jul to 15 Aug 2026 | 46 | -2.9 | 2.9 | 0.5 |
| 16 Aug to 9 Oct 2026 | 54 | 44.4 | 48.8 | 38.3 |
| 10 to 23 Oct 2026 | 14 | 65.3 | 71.3 | 66.3 |
| 24 Oct to 9 Nov 2026 | 16 | -145.1 | 146.2 | 81.8 |

**The split of 16 August coincides with Elexon's estimate flag, not with a change of Elexon's run
type.** On 16 August the half-hourly gap jumps from -3 MW at 00:00 UTC to 51 MW at 06:00 UTC. Elexon
flags `WALP_1` as estimated from 23:00 UTC on 15 August, the start of 16 August in British Summer
Time, while Elexon is still on the R2 run. Elexon changes to R1 only on 18 August. The half-hourly
correlation between series 27 and the Elexon sum is 1.00 from 1 July to 15 August, 0.83 from 16
August to 9 October, 0.64 from 10 to 23 October, and 0.16 from 24 October to 9 November.

## What is and is not known

- **Known:** where Elexon's values are metered, series 27 and the Elexon sum agreed to a few MW
  from 1 December 2021 to 15 August 2026, apart from 4 October to 1 November 2022, so the two
  sources very probably measure the same boundary. Elexon flags every `WALP_1` value from 16
  August 2026 and every `WALP_B` value from 15 October 2026 as estimated. Series 27 and the Elexon
  sum have differed since 16 August 2026 (a Sunday), and the difference reversed in sign from 24
  October (a Saturday). Series 28 and Elexon's `BICF_1` at Bicker Fen agree to a few MW over the
  whole history, December 2019 to December 2026, including August to December 2026.
- **Not known: which series is right after 15 August 2026.** The public data hold no metered value
  of `WALP_1` after 15 August, so the public data cannot confirm or contradict series 27 there. In
  the December 2025 spell, Elexon's R3 run moved its estimates most of the way to series 27, so a
  later run may revise the August to November 2026 estimates too.
- **Not known: why Elexon estimated the Walpole values, or why series 27 fell on 24 October.** The
  estimate flag says only that Elexon had no usable meter reading for those half-hours. Series 27
  fell on 24 October while Elexon's estimates kept their level, and estimates cannot show whether
  the load at Walpole changed on that day.

**Questions for NGED:** does NGED know why Elexon has estimated the settlement meter volumes at
Walpole (`WALP_1` from 16 August 2026, `WALP_B` from 15 October 2026)? And did the telemetry, or
the list of circuits summed into series 27, change on 24 October 2026?

## Method

### Architecture

- No model is fitted.

### Training regime

- Not applicable.

### Measurement

- NGED's half-hourly series 27 is read with `studies.power.scan_power`, with period-end stamps.
- Elexon's `WALP_1` and `WALP_B` come from `gsp_power.parquet` of
  [experiment 768](../00768-gsp-level-shift-drivers-part-1/result.md) (Elexon flow CDCA-I030, the
  latest settlement run for each half-hour, import positive). The period-start stamps are moved
  30 minutes to the period end to match NGED.
- The estimate flags, and the values of every settlement run, are read from the same GP9 files
  experiment 768 downloaded (`Estimate Indicator` is `T` for an estimated volume). The latest run is
  chosen as experiment 768 chooses it, and the values of that run match `gsp_power.parquet` exactly.
- NGED's series 28 (Bicker Fen) is compared with Elexon's `BICF_1` from the same table, with the
  same 30-minute shift. Experiment 768's check of the shift found the highest correlation at no lag
  for both GSPs (Walpole 0.960 against 0.938 and 0.937 one half-hour either way; Bicker Fen 0.9994
  against 0.979). This review repeated the check from 2026-03-27 to 2026-08-15, after NGED's late
  time stamps were corrected: the correlation at no lag is 0.9999 at both GSPs, against 0.978 at
  Walpole and 0.972 at Bicker Fen one half-hour either way. Over the three days around each clock
  change of 2025 and March 2026, the mean absolute difference is under 3.4 MW at Walpole and under
  0.6 MW at Bicker Fen.
- A daily mean groups half-hours by the UTC day of the period start, and needs all 48 half-hours in
  all four series.
- The agreeing period is all of series 28's half-hours, and series 27's half-hours from 1 December
  2021 to 15 August 2026 less 4 October to 1 November 2022, 2 to 3 December 2025, and 22 December
  2025 to 25 January 2026. The three left-out spells are the runs of days, read off the daily
  largest absolute difference, that hold a half-hour differing by more than 15 MW.
- The Elexon run types are those stored in `gsp_power.parquet`, taken from the settlement dates
  (British local dates): R2 before 18 August, R1 from 18 August to 20 October, initial settlement
  (SF) from 21 October to 16 November, and interim information (II) from 17 November.

## Checks

- Median forecast minus mean forecast, the error of the mean or median forecast, and the audit
  triggers: not applicable, because no forecast is scored and no contrast is made.
- The Opus results review of this page checked every number against `report.txt` and the stored
  tables, and found the split of 16 August, which this page now reports.
- A second Opus review recomputed every number on this page from the stored tables, read the
  estimate indicator from Elexon's GP9 files, and split the December 2025 spell in two, because the
  days from 4 to 21 December 2025 agree to a few MW.
- No time series of an NGED metered generator is shown. Series 27 and 28 are grid supply point
  flows.
- A review of the figures checked the time stamps, units, and sign. Both sources are in MW of real
  power with import positive: experiment 768 converts Elexon's half-hourly MWh to MW by doubling
  it, and the slope of NGED on Elexon over the agreeing half-hours is 1.002 at Walpole and 0.997 at
  Bicker Fen. Every chart draws its dates on one UTC clock.

## Files

- `ml-experiments/00769-walpole-series-27-step-versus-elexon/e00769_data.py`: joins series 27 to
  Elexon's `WALP_1` and `WALP_B`, and series 28 to `BICF_1`, on the period-end stamp, and reads the
  estimate flags and every settlement run of the three ids from experiment 768's GP9 files.
- `ml-experiments/00769-walpole-series-27-step-versus-elexon/e00769_figures.py`: draws
  `step_window.svg` and `context.svg`, and writes `report.txt`, which holds every number on this
  page outside "When the two sources agree".
- `ml-experiments/00769-walpole-series-27-step-versus-elexon/e00769_agreement.py`: draws
  `agree_weeks.svg`, `agree_scatter.svg`, and `difference_history.svg`, and writes
  `agreement.txt`, which holds every number in "When the two sources agree".
- `data/ml-experiments/00768-gsp-level-shift-drivers-part-1/gsp_power.parquet` and `raw/gp9/`:
  read only; the table's columns are `gsp`, `time`, `mw`, and `rank` (settlement run).
- `data/ml-experiments/00769-walpole-series-27-step-versus-elexon/gp9_runs.parquet`: written; every
  settlement run's value and estimate flag of `WALP_1`, `WALP_B`, and `BICF_1`.
- `data/ml-experiments/00769-walpole-series-27-step-versus-elexon/report.txt`: written; the window
  means, daily means, gaps by period, run types, and estimated spells.
- `data/ml-experiments/00769-walpole-series-27-step-versus-elexon/agreement.txt`: written; the
  agreeing-period statistics of both GSPs, the Walpole spells, the differences by estimate flag,
  the December 2025 runs, and the chosen weeks.
- `docs/ml-experiments/00769-walpole-series-27-step-versus-elexon/figures/`: `step_window.svg`,
  `context.svg`, `agree_weeks.svg`, `agree_scatter.svg`, and `difference_history.svg`, written.
