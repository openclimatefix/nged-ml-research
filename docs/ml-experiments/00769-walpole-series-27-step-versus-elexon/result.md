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
  Small, a plot of two stored tables with no model. (1) Stored: nothing new, only `report.txt`
  under data/ml-experiments/00769-walpole-series-27-step-versus-elexon/. (2) One design: plot
  both sources unchanged. (3) Callers: this folder's scripts only. (4) Serving path and
  degradation rule: not touched. CPU only. Reviews: one Opus results review, which found that the
  split between the two sources starts on 16 August 2026, and one prose review.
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
  Elexon sum on 16 August 2026, and the public data cannot say which series is right.
lessons: >-
  Series 27 and the Elexon sum agreed to within about 3 MW on average through 2025 and until 15
  August 2026. From 16 August series 27 ran 44 MW above the Elexon sum, and from 24 October it ran
  below it. The Elexon sum moves by 9 MW between the 10 to 23 October and 24 October to 9
  November windows.
take_home_message: >-
  NGED's Walpole series 27 matched the public Elexon flows at Walpole to within about 3 MW until 15
  August 2026. It then ran above them, and from 24 October it fell below them, averaging -9 MW from
  24 October to 9 November against 140 MW in Elexon's data. The public data cannot say which
  series is right, so the question for NGED is whether the telemetry of series 27 changed on 16
  August and on 24 October.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Do not use series 27 as a Walpole training target from 2026-08-16 until NGED says whether its
    telemetry changed (Figures).
  - >-
    Compare series 27 with Elexon's `WALP_1` plus `WALP_B` before trusting a new level at Walpole,
    because series 27 and the Elexon sum agreed to within about 3 MW from 2025 to 15 August 2026
    (The numbers).
---

**NGED's series 27 for Walpole grid supply point matched the public Elexon flows at Walpole to
within about 3 MW until 15 August 2026, then split from them twice.** It ran above the Elexon sum
from 16 August, and it fell below the Elexon sum from 24 October. Series 27 averaged 196 MW from 10
to 23 October and -9 MW from 24 October to 9 November, while the Elexon sum stayed near 131 MW and
140 MW. We drew NGED's half-hourly series 27 on the same axes as Elexon's two settled flows at
Walpole, `WALP_1` and `WALP_B`, and their sum. Import is positive in every series. The public data
cannot say which series is right (see "What is and is not known").

## Figures

![Two panels. Top: half-hourly power, 10 October to 9 November 2026, of NGED series 27 (thick
orange line) and Elexon's WALP_1 (blue), WALP_B (sky blue), and their sum (purple). Bottom: the
same four series as daily means. A dashed line marks 24 October and a dotted line marks 21 October,
when Elexon's run type changes from R1 to initial settlement. After 24 October series 27 falls below
the Elexon sum: its daily mean is below 0 MW from 30 October to 11 November, while the Elexon
sum's daily mean stays between about 90 and 175 MW.](figures/step_window.svg)

**Series 27 falls from 24 October and is below 0 MW on every day from 30 October to 11
November.** The daily mean was 258 to 273 MW on 21 and 22 October, 106 MW on 24 October, 18 MW on
25 October, and below 0 MW from 30 October to 11 November. The fall is not smooth, because 26
October is back at 177 MW. The Elexon runs are R1 (first reconciliation) for 10 to 20 October and
initial settlement for 21 October onward.

![Daily mean power, 1 July to 30 November 2026, of NGED series 27 (thick orange line) and Elexon's
WALP_1, WALP_B, and their sum. Dotted lines mark the changes of Elexon run type, and dashed lines
mark 16 August and 24 October. Series 27 lies on top of the Elexon sum until 15 August, runs above
it from 16 August to late October, then falls below it and swings widely.](figures/context.svg)

**Series 27 stays far from the Elexon sum after 24 October, in both directions.** From 12 November
to 1 December, the daily mean of series 27 ranges from -256 to 329 MW, and the Elexon sum's daily
mean stays between 87 and 175 MW from 24 October to 1 December. There is no new steady level, so
"step" describes only the 24 October fall.

## The numbers

Means are over the half-hours that have all four series, 672 before and 804 after (4 November has
only 36 of series 27's 48 half-hours and is left out of the daily panels, so the daily lines bridge
that day).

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

**The split of 16 August is not an effect of the Elexon run type.** On 16 August the half-hourly gap
jumps from -3 MW at 00:00 UTC to 51 MW at 06:00 UTC, while Elexon is still on the R2 run. Elexon
changes to R1 only on 18 August. The half-hourly correlation between series 27 and the Elexon sum
is 1.00 from 1 July to 15 August, 0.83 from 16 August to 9 October, 0.64 from 10 to 23 October, and
0.16 from 24 October to 9 November.

## What is and is not known

- **Known:** series 27 and the Elexon sum agreed to about 3 MW for most of 2025 and until 15 August
  2026, so the two sources very probably measure the same boundary. They have differed since 16
  August (a Sunday), and the difference reversed in sign from 24 October (a Saturday).
- **Not known: which series is right.** Elexon's values for 21 October to 16 November are initial
  settlement, the earliest run, and for 10 to 20 October are R1. Later runs may differ from the
  initial-settlement and R1 values. When the R2 run for August to October is published, a second
  comparison will show whether the runs move towards series 27.
- **Not known: why the sources differ.** Both sources agreed until 15 August 2026, so a real change
  in load or in embedded generation would appear in both. The consistent causes are a change in the
  measurement or telemetry of one source, a change in which circuits one source adds up, and
  estimated values in Elexon's early runs.

**Questions for NGED: did the telemetry or the circuit list of series 27 change on 16 August 2026
and on 24 October 2026?**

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
- A daily mean groups half-hours by the UTC day of the period start, and needs all 48 half-hours in
  all four series.
- The Elexon run types are those stored in `gsp_power.parquet`, taken from the settlement dates
  (British local dates): R2 before 18 August, R1 from 18 August to 20 October, initial settlement
  (SF) from 21 October to 16 November, and interim information (II) from 17 November.

## Checks

- Median forecast minus mean forecast, the error of the mean or median forecast, and the audit
  triggers: not applicable, because no forecast is scored and no contrast is made.
- The Opus results review of this page checked every number against `report.txt` and the stored
  tables, and found the split of 16 August, which this page now reports.
- No time series of an NGED metered generator is shown. Series 27 is a grid supply point flow.

## Files

- `ml-experiments/00769-walpole-series-27-step-versus-elexon/e00769_data.py`: joins series 27 to
  Elexon's `WALP_1` and `WALP_B` on the period-end stamp.
- `ml-experiments/00769-walpole-series-27-step-versus-elexon/e00769_figures.py`: draws both figures
  and writes `report.txt`, which holds every number on this page.
- `data/ml-experiments/00768-gsp-level-shift-drivers-part-1/gsp_power.parquet`: read only; columns
  `gsp`, `time`, `mw`, and `rank` (settlement run).
- `data/ml-experiments/00769-walpole-series-27-step-versus-elexon/report.txt`: written; the window
  means, daily means, gaps by period, and run types.
- `docs/ml-experiments/00769-walpole-series-27-step-versus-elexon/figures/`: `step_window.svg` and
  `context.svg`, written.
