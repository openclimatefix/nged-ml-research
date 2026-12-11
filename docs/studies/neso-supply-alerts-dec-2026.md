# What was unusual about the forecasts behind NESO's margin notices of 7 and 8 December 2026?

*Draft written 11 December 2026. ERA5 re-run pending (15 December).*

## Summary

**On the mornings of 7 and 8 December 2026, Great Britain's demand was within its usual range, and
wind came in about 1.2 GW below its day-ahead forecast.** NESO (the National Energy System
Operator, which runs Great Britain's electricity transmission system) issued seven Electricity
Margin Notices on those two days. NESO's own wording is that such a notice is issued "to encourage
market actions to increase System Margins". Between 12:00 on the day before and the moment each
morning notice was issued, the forecast spare capacity (the de-rated margin) fell, and the forecast
of demand on the transmission system including exports rose, by more than on any of the comparison
days we examined. The notices did what NESO says they are for: the last notice for each period was
cancelled before the period ended, and the data do not show which market actions followed. This
page uses only public national data and no Flexpectation forecast. The data cannot show why the
margin fell, or who asked for emergency assistance that Monday. NESO's own margin calculation, which
is not public, could change these findings.

![Figure 1: Great Britain's wind generation and national demand from 6 to 9 December 2026 against
their day-ahead forecasts, with the seven notice periods of 7 and 8 December drawn above; wind came
in about 1,200 MW below its forecast on both notice mornings, while the demand error was within its
usual range.](assets/neso-supply-alerts-dec-2026/fig-01-timeline.svg)

**Figure 1 shows the seven notices, and the wind and demand that each morning notice covered.**
Panel A draws each notice from its issue to its cancellation or replacement. Panels B and C draw
the day-ahead forecast as it stood at 12:00 on the day before, and the measured outturn. On both
mornings the measured wind (purple) sits below the forecast (green) through the notice period,
while measured demand follows the forecast closely.

- **Did demand surprise NESO?** No evidence that it did. The mean demand error from 07:00 to 12:00
  was 575 MW above the day-ahead forecast on 7 December and 107 MW below it on 8 December. Both
  errors lie inside the range of the 40 comparison days nearest in temperature (Figure 4).
  Demand is also not what a notice was issued from: a notice is issued from forecasts, so an error
  visible only in outturn can explain a cancellation but not an issue.
- **Was wind forecast to be low?** Yes, both days, in the lowest quarter of comparison days. At the
  time of each notice, the wind forecast and the de-rated margin were each smaller than on at least
  32 of the 40 comparison days nearest in temperature, and the demand forecast was above the median
  (Figure 5, a planned comparison).
- **Did wind then come in below forecast?** Yes, by 1,232 MW on 7 December and 1,179 MW on 8
  December, a larger shortfall than on 36 and 31 of the 40 nearest comparison days (Figure 4,
  planned). This wind outturn is metered output after any curtailment, so the data cannot separate
  wind that was not blowing from wind that was held back. This shortfall can explain why notices
  were cancelled or shrank, not why they were issued.
- **What changed between noon the day before and the notice?** The de-rated margin fell by 5,806
  MW (7 December) and 4,702 MW (8 December), and the forecast of transmission demand including
  exports rose by 4,392 MW and 5,132 MW. Each change was larger than on any of the 39 or 40
  comparison days nearest in temperature (Figure 3, exploratory). The national demand forecast
  changed by 753 MW and 0 MW.
- **Do the public flow data show who asked for emergency assistance?** No. A neighbouring system
  operator asked twice for 500 MW on 7 December, and the notices do not name it. No neighbouring
  operator's flow dropped by about 500 MW in both request windows, and the test could not have
  detected a 500 MW drop on the links to France, the Netherlands, or Denmark in either window, or
  to Belgium in the second, because those links change by more than that on ordinary days (Figure
  7, planned). Elia's (Belgium's)
  flow dropped by 510 MW from 17:00 to 18:00, a larger drop than on 245 of 250 comparison days,
  and did not move in the first window. The hypothesis that the requester was RTE (France's
  transmission operator) is neither supported nor refuted. [The France study](france-wind-solar-demand-misses-dec-2026.md)
  gives the French side of 7 December.
- **What do these data and methods support?** Comparisons of forecasts and outturn with past
  weekdays of similar temperature. They cannot show cause, because NESO's margin calculation and
  the reasons for its inputs are not public. All figures except the notice table are descriptive
  comparisons, with no correction for multiple comparisons.

> **How this page was made.** The research question came from a human. Everything else — the code
> behind every result, the analysis, the figures, and the text — was written by Claude, Anthropic's
> AI model (for this page, Claude Opus 5.5, Claude Sonnet 5, and Claude Sonnet 5.5). Several
> independent Claude reviewers have checked the method, the evidence, and the prose adversarially.

<!-- Sources for the Summary: shortfall and timing, report.md "Part A"; demand error 575 and -107,
wind error -1,232 and -1,179 and their ranks 36 and 31 of 40, report.md "Part C, contrasts (a) and
(b) (planned)" and figure text of Figure 1 and Figure 4; the 32-of-40 bound, "Part B, contrast (f)
(planned)" (lolp_dm_min 36 and 34 of 40 larger, windfor_mean 33 and 32 of 40 larger); the changes
of -5,806, -4,702, +4,392, +5,132, +753, 0, and their comparison counts, computed from
results/vintage_changes.parquet (value_at_cutoff minus value_d1_1200, 07:00-12:00, rank against the
nearest-40 set of band_day_temperature.parquet); Elia -510 and 245 of 250, "Part D, contrast (d)
(planned)". -->

## Key findings

- **Read at 12:00 on the day before, the de-rated margin of 7 December was ordinary and its wind
  forecast was low.** The lowest de-rated margin of the morning (15,638 MW) was larger than on 38
  of 91 comparison days, and the wind forecast (7,688 MW) was smaller than on 77 of 95. [Figure
  6](#margin-and-wind-on-7-and-8-december-compared-with-the-november-notice-days) gives the place
  of each day among the November notice days. Every day in that figure is read at 12:00 on the day
  before.
- **At the notices, the forecast of transmission demand including exports sat further above the
  forecast of national demand than on comparison days, for all seven notices of December and 11 of
  the 13 notices of November.** At each notice's issue time, the difference between the two
  forecasts was above the comparison median. This comparison was chosen after seeing the
  first results (post hoc), and [its section](#the-margin-fell-and-forecast-transmission-demand-rose-after-noon-on-the-day-before)
  gives the numbers.
- **Measured net flow on the interconnectors was an export on both notice mornings, unlike most
  comparison weekdays.** From 07:00 to 12:00, net flow was 1,319 MW out of Great Britain on 7
  December and 1,530 MW out on 8 December, against a comparison median of 1,685 MW in. The flows
  to France were lower than on 94 of 95 comparison days on both mornings. These flows follow the
  notices and partly respond to them, so they are not evidence of what caused a notice.
- **Five of the 20 notices lack a cancellation message for their exact period.** The page infers
  their end times. [Data problems found](#data-problems-found) lists every data fault we found.

## Introduction

**NESO publishes an Electricity Margin Notice when it expects the margin between available
generation and demand to be smaller than it wants, and its wording says the notice is meant to
encourage the market to add capacity.** The notice states a period, a "system margin shortfall" in
megawatts, a contingency requirement in megawatts, and the megawatts of generation excluded from
the available margin because of system constraints. NESO does not publish how it calculates the
shortfall. Elexon (the company that runs Great Britain's electricity settlement) republishes every
notice in its warnings feed, which this study reads.

**This page asks which public forecast inputs were unusual when the notices of 7 and 8 December
were issued, and what changed until they were cancelled.** The study's questions are:

1. What did each notice say, and when?
2. At each notice's issue time, which public forecast inputs were unusual against comparable days:
   the national demand forecast, the wind forecast, declared generator availability, the margin
   forecasts, or interconnector availability?
3. Between each notice's first issue and its cancellation, which inputs changed, and by how much?
4. Did demand or wind outturn differ from the forecast by more than on comparable days?
5. How did net interconnector flows at the notice hours compare with comparable days, and is a
   step in any neighbouring operator's flow consistent with the two emergency-assistance requests
   of 7 December?
6. Were 7 and 8 December tight for the same reasons as the five days in November with notices?

**A notice is issued from forecasts, so an error that appears only in the outturn cannot have
caused the notice.** An outturn error can explain why a shortfall shrank or a notice was
cancelled. Questions 2 and 3 therefore use only data published before each notice, and question 4
is read as an explanation of cancellations, not of issues.

**NESO and Elexon are colleagues in this work, and the page credits the notices with working as
intended.** The last notice for each period of 7 and 8 December was cancelled before the period
ended. The last notice for 18:00 to 21:00 on 8 December was cancelled two hours before the period
began.

**Table 1 lists the seven notices of 7 and 8 December.** Every time is UTC, which equals UK local
time on these dates. A notice's cutoff is the earlier of the time stated in its text and the time
Elexon published it, so that no forecast issued after NESO wrote the notice is used.

| Notice | Cutoff | Period | Shortfall (MW) | Contingency (MW) | Excluded (MW) | Ended |
|---|---|---|---|---|---|---|
| N14 | 06 Dec 23:20 | 7 Dec 07:00-12:00 | 1,700 | 820 | 3,200 | 7 Dec 06:10, reissued |
| N15 | 7 Dec 06:10 | 7 Dec 07:00-12:00 | 770 | 120 | 3,200 | 7 Dec 10:50, cancelled |
| N16 | 7 Dec 21:15 | 8 Dec 07:00-12:00 | 2,632 | 990 | 2,200 | 8 Dec 06:12, reissued |
| N17 | 7 Dec 21:21 | 8 Dec 12:00-21:00 | 1,346 | 1,000 | 3,900 | 8 Dec 10:30, replaced by a notice for 18:00-21:00 (end inferred) |
| N18 | 8 Dec 06:12 | 8 Dec 07:00-12:00 | 700 | 0 | 1,400 | 8 Dec 09:40, cancelled |
| N19 | 8 Dec 10:30 | 8 Dec 18:00-21:00 | 961 | 450 | 2,900 | 8 Dec 14:18, reissued |
| N20 | 8 Dec 14:18 | 8 Dec 18:00-21:00 | 1,304 | 0 | 3,100 | 8 Dec 15:59, cancelled |

*Table 1: the seven notices of 7 and 8 December 2026, with the shortfall, contingency requirement,
and excluded generation stated in each.*

<!-- Table 1: report.md "Part A: every Electricity Margin Notice". N14's cutoff reads 06 Dec 23:20 in
the report and N14's reissue is N15. -->

**Two requests for emergency assistance on 7 December also appear in the warnings feed.** Both were
published at 17:48 and 17:49, after they ended. Each says that a request for emergency assistance
"has been agreed on a GB connected Interconnector", that "the requesting party was External TSO",
and that "GB net flow will decrease by 500 MW", from 12:30 to 14:00 and from 17:00 to 18:00. The
notices do not name the neighbouring operator. The maintainer's working hypothesis was that the
requester was RTE (Réseau de Transport d'Électricité, France's transmission operator).

## Data and methods

### Data sources

**Every input is public.** Table 2 gives each source, what the study read from it, and its licence.
The licence wording below was read from each provider's own page on 11 December 2026.

| Source | What the study read | Licence and attribution |
|---|---|---|
| [Elexon BMRS Insights API](https://bmrs.elexon.co.uk/api-documentation) (Balancing Mechanism Reporting Service) | Warnings (`SYSWARN`), day-ahead national and transmission demand forecasts (`NDF`, `TSDF`), initial demand outturn (`INDO`, `ITSDO`), wind forecast (`WINDFOR`), actual wind generation (`AGWS`), generation by fuel (`FUELHH`), interconnector outturn, indicated margin (`MELNGC`), de-rated margin and loss-of-load probability (`LOLPDRM`), 2 to 14 day availability by fuel (`FOU2T14D`), 2 to 14 day demand surplus (`OCNMFD`), and REMIT outage messages | [Elexon's licence to use BMRS open data](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/): a worldwide, royalty-free, perpetual, non-exclusive licence, on condition of the attribution statement and of not suggesting official status. *Contains BMRS data © Elexon Limited copyright and database right 2026.* |
| [Open-Meteo](https://open-meteo.com/) archive and Previous Runs APIs | Hourly 2 m temperature at eleven regional points in Great Britain: ERA5 values, and the forecasts issued one and two days earlier | [CC BY 4.0](https://open-meteo.com/en/licence) for the data. The free API is for non-commercial use ([terms](https://open-meteo.com/en/terms)). Weather data by [Open-Meteo.com](https://open-meteo.com/). |
| [ERA5 reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels), Copernicus Climate Change Service, read through Open-Meteo | The observed temperature behind the comparison days | Listed as CC-BY on the Copernicus Climate Data Store; cite [doi:10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47). |

*Table 2: the public sources, and the licence of each.*

**The study does not use NESO's data portal, ENTSO-E, or any restricted or paid data.** The
notices reach the study through Elexon's warnings feed. Open-Meteo's ERA5 values for 5 to 8
December were not yet published when the page was written. *ERA5 re-run pending (15 December).* For
those two notice days the study uses the Open-Meteo forecast of daily mean temperature issued two
days earlier, which differed from ERA5 by 0.67 °C (root mean square) over the 190 band days with
both.

**The day's temperature is a population-weighted mean over eleven regional points.** The weights
are approximate mid-2022 regional populations from the Office for National Statistics, and Scotland
has two points. ERA5 for recent months is preliminary (ERA5T); the study notes that 2 m temperature
rarely differs between the preliminary and final versions.

### Time and forecast vintage

**Every timestamp is UTC.** Elexon's `startTime` is UTC, and settlement periods follow UK local
time, which equals UTC on every date in the study because no clock change falls from November to
February. The study checks each series for a half-hour label shift against a sibling series. The
wind forecast `WINDFOR` labels each hour so that it matches actual wind generation read half an hour
after the label (an offset of -1 half-hours); the study uses that offset, and shows offset 0 as a
check.

**Each forecast half-hour is read from the latest issue published at or before a stated cutoff.** An
early issue of the day-ahead demand forecast holds only part of the next day (Figure 2), so a
single issue cannot be used. For the day-ahead comparison the cutoff is 12:00 on the day before.
For the notice comparison the cutoff is the notice's own cutoff, and every comparison day is read at
the same time of day as the notice, so that the comparison days carry the same vintage of forecast.

**Demand is compared like for like.** The national demand forecast (`NDF`) is compared with initial
national outturn (`INDO`), and the transmission demand forecast (`TSDF`, which includes exports,
pumping, and station load) with its own outturn (`ITSDO`). Both outturn series are initial
estimates. National demand excludes embedded wind and solar, so a miss in embedded generation
appears as a demand miss, and the study reads no embedded forecast.

### Comparison days

**Comparison days are weekdays from November to February, without holidays and without notice
days.** For forecast errors, the study uses the winters of 2023/24, 2024/25, and 2025/26, and 1
November to 4 December 2026: 250 days. For levels (wind, margin, demand, flow in megawatts) it uses
the weekdays from 1 November 2025, because fleet growth and new interconnectors make older winters
unlike: 95 days. The study excludes 7 public holidays in England, Wales, and Scotland, 24 December
to 1 January, and every day with a notice (the five November days, 7 and 8 December, and 8 January
2025).

**Temperature enters as nearness.** The 40 comparison days nearest in daily mean temperature to a
notice day are its nearest-40 set, and the page reports a rank such as "larger than 36 of 40 days"
rather than a percentile. The largest temperature gap in the sets of 7 and 8 December is 2.0 °C and
1.9 °C (Figure 8). Where the page says "comparison days" without "nearest", it means all of them.

### Planned, exploratory, and post hoc analyses

**A planned contrast was written into the study plan before any result existed.** The study has six
planned contrasts. They are: (f) the inputs at each notice's cutoff against comparison days; (a)
the day-ahead demand forecast error; (b) the wind forecast error; (c) wind outturn against the
levels band; (d) the net-flow step of each neighbouring operator in the two request windows; and
(e) each driver against the other notice days. Every other number is exploratory, and a comparison
chosen after seeing results is labelled post hoc.

**The study fits no model and has no confidence intervals.** The only statistics are ranks against
comparison days. Each rank covers weather days of one winter or three, not differences between
years or regions. The study makes no correction for multiple comparisons: an exploratory comparison
with no real effect behind it has a nominal 1 in 20 chance of ranking outside the middle 95% of the
comparison days, the number of such spurious comparisons is unknown, and the comparisons share their
days, so spurious results cluster.

**The study draws no conclusion about cause.** NESO does not publish its reserve figure or the full
calculation of a shortfall, so the page states which inputs changed by an amount comparable to the
stated shortfall (a rule of thumb: at least half of it) and goes no further.

## Results

### Wind and demand on the notice mornings

**Figure 1 shows demand following its forecast on both mornings, and Figure 2 shows how the
forecasts were read.**

![Figure 2: each issue of NESO's day-ahead national demand forecast for 7 and 8 December 2026,
with the number of half-hours of the next day each issue covers, and the 12:00 cutoff the study
uses.](assets/neso-supply-alerts-dec-2026/fig-02-forecast-coverage.svg)

**An early issue of the day-ahead demand forecast holds only part of the next day, and the whole
day is first available a little before 12:00.** This is why the study reads each half-hour from the
latest issue published by 12:00. The same rule applies to the wind forecast and the transmission
demand forecast. In the validation of the raw data, the issue at 11:00 on the day before held a
median of 10 of the 48 half-hours of the next day, over 400 days. This is a data check, with no
contrast.

<!-- Figure 2: report_validation.md "Data problems found", item 6 (median 10 of 48; first complete
issue 11.75 to 14.68 hours after 00:00 on D-1, median 11.78). -->

![Figure 4: the mean day-ahead forecast error of demand and wind from 07:00 to 12:00 on 7 and 8
December 2026, and wind outturn, against the 40 comparison days nearest in temperature to each
day.](assets/neso-supply-alerts-dec-2026/fig-04-demand-wind-errors.svg)

**Wind came in about 1.2 GW below its forecast on both mornings, more than on most comparison days
of similar temperature, while the demand error was ordinary.** From 07:00 to 12:00, the mean wind
error was -1,232 MW on 7 December and -1,179 MW on 8 December, where a negative number means less
wind than the day-ahead forecast. The shortfall was larger than on 36 of the 40 nearest comparison
days on 7 December and on 31 of the 40 on 8 December (planned contrast (b)). Against all 243 comparison
days the shortfall was larger than on 194 and 193. Wind outturn itself was 6,456 MW and 6,524 MW,
against a comparison median of 12,840 MW, and lower
than on 34 of the 40 nearest days (planned contrast (c)). The demand error was +575 MW on 7
December and -107 MW on 8 December, larger than on 32 and 20 of the 40 nearest days (planned
contrast (a)).

**The wind figure is metered output after curtailment, so it is not proof of weak wind.** The
metered outturn `AGWS` includes embedded wind and falls when wind farms are told to reduce output.
The forecast `WINDFOR` covers only wind farms metered in the Balancing Mechanism. The wind error
therefore carries a level difference between the two series (mean difference about 224 MW), and the
page cannot separate a wind forecast miss from curtailment. With the label offset set to 0, the
errors are -1,130 and -1,043 MW. With the temperature forecast from one day earlier instead of two
days earlier choosing the nearest 40 days, the shortfall is larger than on 30 and 29 of 40.

<!-- Figure 4 and the paragraph: report.md "Part C, contrasts (a) and (b) (planned)", "Part C,
contrast (c) (planned)", "Sensitivity: wind label offset", "Sensitivity: nearest-40 ranks ... with
previous_day1" (7 December wind_err_mean n_above_near 30; 8 December in the same table). Mean
difference 224 MW: "Wind label scan", offset -1. The 194 and 193 are n_above_all of 243 for N14
and N16. -->

### What the notice was issued from

![Figure 5: the de-rated margin, the wind forecast, and the demand forecast at each notice's cutoff
against the 40 comparison days nearest in temperature to 7 and 8
December.](assets/neso-supply-alerts-dec-2026/fig-05-inputs-at-cutoff.svg)

**At each notice's cutoff, the de-rated margin and the wind forecast were each in the lowest
quarter of the nearest comparison days, and the demand forecast was above the median.** For the
first notice of 7 December (cutoff 23:20 on 6 December), the lowest half-hour de-rated margin was
9,832 MW, smaller than on 36 of 40 nearest days, and the wind forecast was 7,257 MW, smaller than
on 33 of 40. The demand forecast was 36,686 MW, larger than on 28 of 40. For the first notice of 8
December (cutoff 21:15 on 7 December), the margin was 10,704 MW (smaller than on 34 of 40), the
wind forecast 7,744 MW (smaller than on 32 of 40), and the demand forecast 36,500 MW (larger than
on 31 of 40). This is planned contrast (f). The indicated margin (`MELNGC`) was not in the lowest
quarter: it was larger than on 22 of 40 nearest days on 7 December and on 17 of 40 on 8 December.

**The wind and margin readings agree with the notices' purpose, and they do not show cause.** A
low forecast of wind and of margin is the situation in which NESO says it issues a notice, so the
comparison confirms the inputs looked tight. The study does not know NESO's threshold.

<!-- Figure 5: report.md "Part B, contrast (f), forecasts and margins (planned)", rows N14 and N16
(n_below_near for lolp_dm_min 4 and 6, windfor_mean 7 and 8, ndf_mean 28 and 31, melngc_min 22 and
17, all of M_near 40). n_below_near counts comparison days with a smaller value, so "smaller than on
36 of 40" is n_above_near. -->

### The margin fell and forecast transmission demand rose after noon on the day before

![Figure 3: the change in each input between its 12:00 version on the day before and its version at
the notice cutoff, for 7 and 8 December and for the 40 comparison days nearest in
temperature.](assets/neso-supply-alerts-dec-2026/fig-03-forecast-vintage.svg)

**Between 12:00 on the day before and the notice cutoff, the de-rated margin and the forecast of
transmission demand including exports changed by more than on any of the nearest comparison days.**
This analysis is exploratory, because the plan named no contrast for the change. On 7 December the
lowest half-hour de-rated margin fell from 15,638 MW to 9,832 MW (a fall of 5,806 MW), and the
forecast of transmission demand from 37,275 MW to 41,667 MW (a rise of 4,392 MW). On 8 December the
margin fell from 15,406 MW to 10,704 MW (4,702 MW), and the transmission demand forecast rose from
37,104 MW to 42,237 MW (5,132 MW). Each change exceeded the change on all of the 39 or 40
comparison days nearest in temperature. The indicated margin fell by 6,474 MW and 7,996 MW, also
more than on all 39. The national demand forecast changed by +753 MW on 7 December (a larger
change than on 33 of 40 days) and by 0 on 8 December, and the wind forecast changed by -431 MW and
+40 MW.

**The rise in the transmission demand forecast is consistent with higher scheduled exports, but the
data do not show exports directly.** Transmission demand includes exports, pumping, and station
load, while national demand does not. The difference between the two forecasts, which this page
looked at after the first results (post hoc), was 4,980 MW at the cutoff of the first notice of 7
December and 5,737 MW at the cutoff of the first notice of 8 December, against 1,341 MW and 604 MW
when read at 12:00 on the day before. The difference at the cutoff was above the comparison median
for all seven notices of 7 and 8 December and for 11 of the 13 notices of November, so the pattern
is shared by notice days rather than special to December.

**Measured net flow on the interconnectors was an export on both mornings, which most comparison
weekdays were not.** From 07:00 to 12:00, mean net flow over all interconnectors was -1,319 MW on 7
December and -1,530 MW on 8 December (a negative number is power flowing out of Great Britain),
against a comparison median of +1,685 MW. The flow to France (RTE's links) was -1,527 MW and -1,715
MW, lower than on 94 of 95 comparison days both mornings, against a median of +2,499 MW. Flows to
the Netherlands were -400 and -601 MW and to Belgium -427 and -243 MW. These flows follow the
notices and partly respond to them, so the page treats them as description: they show what flowed,
not why, and they cannot say whether exports were scheduled before a notice or after it. Declared
interconnector availability, which is published before the notice, was 9,100 MW at 12:00 on the day
before, 750 MW below the comparison median and smaller than on 66 of 95 days.

<!-- Figure 3 and its text: results/vintage_changes.parquet, computed as value_at_cutoff minus
value_d1_1200 for window 07:00-12:00 of N14 (7 December) and N16 (8 December), band days in the
nearest-40 sets of results/band_day_temperature.parquet; lolp_dm_min n=39 days, tsdf_mean n=40.
ndf_mean 33 of 40 smaller in absolute change on 7 December. TSDF minus NDF: report.md "Part B, post
hoc: TSDF minus NDF", rows N14 and N16, both vintages; November counts from the same table (n_below_all
above 47 of 95 for N01 to N11, below for N12 and N13). Flows: report.md "Part D, flows over each
notice window" (ic:ALL 94 band days; ic:RTE 95), N14 and N16 7:00-12:00; interconnector
availability: "Part E" fou:TOTAL_INTERCONNECTORS 9,100, value_minus_median_band -750, n_below_band
22 and n_above_band 66 of 95 (read at 12:00 on the day before, 07:00-12:00 window). -->

### Margin and wind on 7 and 8 December compared with the November notice days

![Figure 6: where 7 and 8 December sit among the five November notice days on demand forecast,
wind forecast, de-rated margin, indicated margin, and wind forecast
error.](assets/neso-supply-alerts-dec-2026/fig-06-november-notices.svg)

**Read at 12:00 on the day before, 7 and 8 December were within the November notice days' range on
most inputs.** Every day in Figure 6 is read at 12:00 on the day before, so the ranks are like for
like across days but differ from Figure 5, which reads each notice at its own cutoff. The 12:00
de-rated margin on 7 December (15,638 MW) was larger than on 38 of 91 comparison days, and the
wind forecast (7,688 MW) was smaller than on 77 of 95. On the wind forecast error, 3 of the
other 5 notice days had a larger wind shortfall than 7 December, and 2 of the other 4 had a larger
shortfall than 8 December. With five November days
and two December days, the figure is a description and not a test (planned contrast (e) for the
November comparison; the wind forecast error row is exploratory).

<!-- Figure 6: report.md "Part E, contrast (e) (planned)", rows 2026-12-07 and 2026-12-08 (value,
n_below_band, n_above_band, M_band, n_below_nov, n_above_nov, M_nov). Check "lower than 3 of the other
5": wind_err_mean 2026-12-07 n_below_nov 3, n_above_nov 2, M_nov 5; 2026-12-08 n_below_nov 2,
n_above_nov 2, M_nov 4. "38 of 91" = n_below_band for lolp_dm_min 2026-12-07; "77 of 95" is
n_above_band for windfor_mean. -->

### Who asked for emergency assistance

![Figure 7: the change in net flow of each neighbouring operator's interconnectors in the two
request windows of 7 December 2026, against the same windows on the comparison
days.](assets/neso-supply-alerts-dec-2026/fig-07-interconnector-steps.svg)

**No single neighbouring operator's flow dropped by about 500 MW in both request windows, and the
public flow data cannot show which operator asked.** The study's rule, written into the plan before
any result, said a group's step was consistent with the request only if that group alone ranked
beyond every comparison day and matched 500 MW within 100 MW. No group satisfied the rule in either
window. In the first window (12:30 to 14:00), net flow over all interconnectors rose by 495 MW, and
no group's step was within 100 MW of -500 MW. In the second window (17:00 to 18:00), Elia's net
flow changed by -510 MW, a larger drop than on 245 of 250 comparison days. That is within 100 MW of
500 MW, but it did not rank beyond all comparison days, and it did not move in the first window.

**The test could not have detected a 500 MW drop on most of the groups.** On ordinary comparison
days, flows over the links to France, the Netherlands, and Denmark change by more than 500 MW in
both windows, and so do flows to Belgium in the second window, so a drop of 500 MW would not rank
beyond every comparison day. In the second window the comparison ranges are -2,738 to +1,070 MW for
RTE and -1,157 to +1,273 MW for Elia. The report marks these groups "rule could pass: no". Some
operators connect through several interconnectors: RTE's group is
IFA, IFA2, and ElecLink.

**The hypothesis that the requester was RTE is neither supported nor refuted.** RTE's flow changed
by +151 MW and +147 MW in the two windows, within the range of comparison days, and the test could
not have seen a 500 MW drop there. Elia's drop of 510 MW in the second window is reported neutrally:
many flows change by hundreds of megawatts in an hour for market reasons. The routine messages in
which NESO and RTE publish prices for transactions between the two operators are not evidence of
the request. [The France study](france-wind-solar-demand-misses-dec-2026.md) describes France's
demand and solar forecast misses that Monday, which it treats separately.

<!-- Figure 7: report.md "Part D, contrast (d): step of each group on 7 December (planned)": ALL
+495 (21 of 249 days a larger drop), RTE +151 and +147, Elia +175 and -510 (5 below, 245 above of
250), rule_could_pass "no" for ALL, Energinet, RTE, TenneT in window 1 and ALL, Elia, Energinet, RTE,
TenneT in window 2, "satisfies_rule" False everywhere. -->

### The comparison days are of similar temperature

![Figure 8: daily mean temperature of the comparison days, with the 40 days nearest to 7 and 8
December 2026 marked.](assets/neso-supply-alerts-dec-2026/fig-08-comparison-days.svg)

**The 40 comparison days nearest in temperature to 7 and 8 December are within 2.0 and 1.9 degrees
of them.** The comparison between days of similar temperature is therefore reasonable, but it
carries one weakness: the temperature of the two December days is a forecast from two days earlier,
not ERA5. *ERA5 re-run pending (15 December).* Using the forecast from one day earlier instead
moves some ranks (for example, the 7 December de-rated margin at 12:00 on the day before goes from
larger than 22 of 40 to larger than 15 of 40) and leaves the wind shortfall and the demand error in
the same part of the range. This is a method check, with no contrast.

<!-- Figure 8 and sensitivity: report.md "Sensitivity: nearest-40 ranks ... previous_day1";
"Previous Runs temperature minus ERA5": previous_day2 minus ERA5 rms 0.6656 over 190 days (the
figure text uses 0.67). -->

## Data problems found

**Every data fault found in the raw data is listed below with how it was detected and what the
study did.** The numbered items follow `report_validation.md`; the study's own tables repeat the
counts in `report.md`.

1. **Five of 20 notices have no cancellation message for exactly their period.** A later notice
   for a shorter period replaces them without a message. Detected by joining notices and
   cancellations on the stated period. The study infers the end time from the first later shorter
   notice or the first overlapping cancellation, and treats Part C's changes until the end as
   exploratory. Five further notices are superseded by a reissue for the same period, and take the
   reissue's cutoff as their end.
2. **A notice's publication time differs from the time stated in its text.** The difference ranges
   from -2 to 12 minutes for notices (and up to 88 minutes for cancellations). Detected by parsing
   the stated "Issued at" time. The study takes the earlier of the two as the cutoff.
3. **`NDF`, `TSDF`, and `MELNGC` hold 1,485 duplicate rows each.** Each row is an exact copy of
   another on publication time and start time. Detected by counting duplicated keys. The study drops
   them. A `LOLPDRM` start time can appear once per publishing period within one issue; the study
   keeps the latest.
4. **An early issue of `NDF`, `TSDF`, and `MELNGC` holds only part of the next day.** The issue at
   11:00 on the day before held a median of 10 of 48 half-hours, over 400 days. Detected by
   selecting the latest issue at the cutoff and counting rows. The study reads each half-hour from
   its own latest issue by 12:00 and prints the days that still lack a half-hour (none for `NDF` and
   `TSDF`, 7 of 257 for `MELNGC` and `LOLPDRM`).
5. **`LOLPDRM` issues reach only part of the next day.** Issues up to 11:34 on the day before reach
   only 03:30 on the next day, so the comparison days read `LOLPDRM` at 13:00 on the day before.
   A notice reads it at the notice's cutoff.
6. **`AGWS` has no data from 13:30 on 27 November to 08:30 on 4 December (327 half-hours) and
   single missing half-hours elsewhere.** Detected by anti-joining the half-hour grid with the rows.
   A half-hour counts only if onshore and offshore wind are both present, and a day whose window
   touches a gap is dropped from that wind metric's band. The notice windows of 27 November from
   13:30 have no wind outturn.
7. **`WINDFOR` is not on the scope of `FUELHH` wind, and its hourly label is shifted.** `WINDFOR` is
   within 2% of `AGWS` (onshore plus offshore) but 12% above `FUELHH` wind, so the study pairs it
   with `AGWS`. The label of each hour matches actual wind read 30 to 60 minutes earlier, so the
   study scans the offset and uses -1 half-hours. Detected by comparing the 3-hour-lead forecast
   with outturn and by the shift table.
8. **Interconnector flows hold seven impossible values.** Seven half-hours exceed an
   interconnector's nominal rating by more than 14% (for example 2,480 MW against a 1,400 MW
   rating). Detected by comparing each value with a plausible range per series. The study sets them
   to null, so a group's flow is null for that half-hour and any day whose window contains it drops
   out of that group's band.
9. **REMIT message identifiers are shared by unrelated messages.** 34 message identifiers (`mrid`)
   cover different assets, so a message is keyed on identifier, participant, asset, and unit.
   Detected by counting distinct assets per identifier. The latest revision published before the
   cutoff is used, and only active revisions of production unavailability events count.
10. **REMIT revisions are missing for 49 messages.** A revision whose event lies outside the
    listing window is not held, so the latest revision at a cutoff can be an older one that no
    longer reflects the message. Detected by comparing the number of revisions held with the gap
    between the first and last revision number. The study cannot repair this.
11. **REMIT capacities are inconsistent.** In 1,946 rows normal minus available differs from the
    published unavailable capacity by more than 1 MW, 38 rows have available above normal capacity,
    and 3 have negative capacities. The study takes the unavailable capacity as published.
    Permanent closures and pre-commissioning, which are not outages, are dropped (events ending on
    or after 1 January 2030, or whose cause names a station closure).
12. **Declared availability of the `OTHER` fuel category rises from about 2,000 MW in winter
    2025/26 to about 5,000 MW in November 2026.** Detected by tabulating the category by month. The
    study reads that as a change in the category's contents and ranks `OTHER` only against days
    from 1 November 2026.
13. **ERA5 temperature is missing for 5 to 12 December 2026.** ERA5 trails real time by about 5
    days. The study uses the two-day-ahead forecast for the two notice days, and `previous_day2`
    starts in February 2024, so the nearest-40 sets for forecast errors lose 60 days before that
    date. *ERA5 re-run pending (15 December).*
14. **`INDO` and `ITSDO` are initial outturn.** A miss in embedded generation appears as a demand
    miss. The study cannot separate the two.
15. **`NDF` and `TSDF` do not cover the same issues.** About 18,800 half-hour rows and 314 issues
    appear in one series and not the other. The study treats the two separately.
16. **Other gaps without effect on a result.** A few single half-hours are missing from `INDO`,
    `ITSDO`, `FUELHH`, and the interconnector series on 29 December 2023; `FOU2T14D` and `OCNMFD`
    have days with fewer issues than usual; some REMIT revisions are published before the revision
    that precedes them (33) or hold outage-profile steps outside zero to normal capacity (276).

<!-- Section sources: report_validation.md "Data problems found" items 1 to 42; report.md "Data
problems" items 1 to 10; "Days dropped from the bands"; "FOU2T14D usable output of the OTHER
category by month". -->

## Discussion

**For anyone reading the notices as a signal about the margin, the data point to forecast inputs
that moved after noon on the day before.** On both December notice days, the margin forecasts and
the forecast of transmission demand including exports moved by more than on any nearest-temperature
comparison day, while the national demand forecast barely moved. That pattern is consistent with a
tighter margin caused by something other than a demand surprise, such as scheduled exports, and the
data neither show nor rule out that. It would change if NESO's own record of the reasons for each
reissue were available.

**For anyone asking whether the notices were needed, the outturn gives a partial answer.** Wind
came in 1.2 GW below its forecast on both mornings, which lowers the margin and is consistent with
the market not having filled the shortfall by itself. The study does not know the margin NESO
saw, because NESO's calculation and the instructions it issued are not public. That is a question
for NESO's control room.

**For NESO, Elexon, and generators, the data are consistent with the notices doing what NESO says
they are for.** The last notice for each period was cancelled before the period ended. The shortfall
stated for 18:00 to 21:00 on 8 December rose from 961 MW to 1,304 MW at the reissue before the
cancellation, so the margin did not recover steadily. We have no evidence of which market actions
produced the recovery.

## Limitations

- **One episode, two days.** Seven notices on 7 and 8 December and thirteen in November are not
  enough to find a pattern, and each rank rests on 40 to 250 comparison days from one to three
  winters.
- **The comparison is ranks, not tests.** There are no confidence intervals, no correction for
  multiple comparisons, and the comparison days share their weather.
- **Hindsight.** The study chose the two days after the event. The exploratory analyses (the
  changes since noon, the transmission demand forecast minus the national one, and the flows) were
  chosen after the first results.
- **No cause.** NESO's reserve calculation is not public. The page cannot say which input drove a
  notice.
- **Wind measure.** Wind outturn is metered output after curtailment, `WINDFOR` covers only wind
  farms metered in the Balancing Mechanism, and a negative wind error can be curtailment as well as a
  forecast miss.
- **Temperature.** The temperature of 7 and 8 December is a forecast, not ERA5.
  *ERA5 re-run pending (15 December).*
- **Forecast vintage.** Each forecast is read at an exact cutoff, but the study cannot know which
  forecast NESO's control room saw.
- **Notice ends.** Five of 20 notices lack an exact cancellation, and their ends are inferred.
- **REMIT.** Revisions are missing for 49 messages, so a REMIT value at a cutoff can be an older
  revision.
- **Flows are outturn.** Interconnector flows follow the notices and partly respond to them, and
  the test of the emergency-assistance requests could not see a 500 MW drop on most groups.

## Scope

The page covers Great Britain's national demand, wind, margin, and interconnector flows around the
Electricity Margin Notices of 1 November to 11 December 2026, with a focus on 7 and 8 December. It
does not cover the Capacity Market, prices, individual generators or their bids, embedded
generation, regional or distribution-level demand, the instructions NESO issued, or NESO's
operation of the system on the day.

## Data and code availability

**Every input is public, and Table 2 gives each source's link and licence.** The appendix below
shows how to fetch each input. The code is in this repository under `studies/neso_dec_2026_alerts/`,
at the commit that merges this page. The plan is `PLAN.md` in that folder. Every number on the page
comes from `report.md` and the results tables that `analyse.py` writes; the HTML comments in this
page's source name the table of each number. The page fits no model, so no XGBoost or other
settings apply, and no result was posted to a leaderboard.

## Appendix: how we downloaded the data

**Every source is free and needs no key.** Each snippet fetches a small slice with the study's own
parameters and needs `httpx`. The Elexon API answers HTTP 200 with an empty list for data it has not
published yet, so wait a day before fetching the latest day. Attribute the data as the licences in
Table 2 say.

**Elexon BMRS Insights API.** The study sends `publishDateTimeFrom` and `publishDateTimeTo` for
forecast and warning datasets, and `settlementDateFrom` and `settlementDateTo` for outturn.
`TSDF` and `MELNGC` take the extra parameter `boundary=N`.

```python
import httpx

API = "https://data.elexon.co.uk/bmrs/api/v1"

# Warnings, forecasts and margins are filtered by publish time.
warnings = httpx.get(
    f"{API}/datasets/SYSWARN",
    params={
        "publishDateTimeFrom": "2026-12-07T00:00:00Z",
        "publishDateTimeTo": "2026-12-07T23:59:59Z",
    },
    timeout=300,
).json()["data"]

tsdf = httpx.get(
    f"{API}/datasets/TSDF",
    params={
        "publishDateTimeFrom": "2026-12-06T00:00:00Z",
        "publishDateTimeTo": "2026-12-06T23:59:59Z",
        "boundary": "N",
    },
    timeout=300,
).json()["data"]

# Outturn is filtered by settlement date; interconnector outturn has its own path.
flows = httpx.get(
    f"{API}/generation/outturn/interconnectors",
    params={"settlementDateFrom": "2026-12-07", "settlementDateTo": "2026-12-07"},
    timeout=300,
).json()["data"]
```

The other datasets the study reads are `NDF`, `INDO`, `ITSDO`, `WINDFOR`, `FUELHH`, `AGWS`,
`MELNGC`, `LOLPDRM`, `FOU2T14D`, and `OCNMFD`, all at `/datasets/<name>` with the parameters above.
The maximum range per request is 1 day for `NDF`, `TSDF`, and `MELNGC`, 12 hours for `LOLPDRM`, and
7 days for `AGWS`, `FUELHH`, `OCNMFD`, and the interconnector path, and the study pauses 0.3 seconds
between requests.

**REMIT outage messages.** List the revisions whose event overlaps a window (at most 7 days per
request), fetch their text in batches of 200 identifiers, then ask for every revision of each
`mrid`.

```python
import httpx

API = "https://data.elexon.co.uk/bmrs/api/v1"

listed = httpx.get(
    f"{API}/remit/list/by-event",
    params={
        "from": "2026-12-01T00:00:00Z",
        "to": "2026-12-07T23:59:59Z",
        "latestRevisionOnly": "false",
    },
    timeout=300,
).json()["data"]
ids = [message["id"] for message in listed][:200]

messages = httpx.get(f"{API}/remit", params={"messageId": [str(i) for i in ids]}, timeout=300).json()
# All revisions of one message:
# httpx.get(f"{API}/remit/revisions", params={"mrid": "<mrid>"})
```

**Open-Meteo.** Take the hourly 2 m temperature at each regional point from the archive API (ERA5),
and the forecasts issued one and two days earlier from the Previous Runs API. The study uses
eleven points whose coordinates are in `CITIES` in `studies/neso_dec_2026_alerts/fetch_elexon.py`.
The example uses one point.

```python
import httpx

point = {"latitude": 53.48, "longitude": -2.24, "timezone": "UTC"}  # Manchester

era5 = httpx.get(
    "https://archive-api.open-meteo.com/v1/archive",
    params={
        **point,
        "start_date": "2026-11-01",
        "end_date": "2026-11-07",
        "hourly": "temperature_2m",
        "models": "era5",
    },
    timeout=300,
).json()

previous_day2 = httpx.get(
    "https://previous-runs-api.open-meteo.com/v1/forecast",
    params={
        **point,
        "start_date": "2026-12-07",
        "end_date": "2026-12-08",
        "hourly": "temperature_2m_previous_day2",
    },
    timeout=300,
).json()
```

## Reproducing the figures

Set `DATA_PATH_INTERNAL` and the three dummy `NGED_S3_BUCKET_*` variables as `CLAUDE.md` describes,
and run the scripts in order from the repository root.

```bash
uv run python studies/neso_dec_2026_alerts/fetch_elexon.py --measure
uv run python studies/neso_dec_2026_alerts/fetch_elexon.py
uv run python studies/neso_dec_2026_alerts/validate_raw.py
uv run python studies/neso_dec_2026_alerts/analyse.py
uv run python studies/neso_dec_2026_alerts/chart_results.py \
    --output-dir "$DATA_PATH_INTERNAL/studies/neso_dec_2026_alerts/figures" \
    --docs-dir docs/studies/assets/neso-supply-alerts-dec-2026
```

**`fetch_elexon.py` writes the raw data to `$DATA_PATH_INTERNAL/studies/neso_dec_2026_alerts/raw/`,
`validate_raw.py` writes `report_validation.md`, and `analyse.py` writes `report.md` and the
results tables to `results/`.** Run the fetch again after 13 December to fill the last days and
after 15 December to replace the preliminary ERA5 values; then re-run `analyse.py` and
`chart_results.py`. `chart_results.py` draws the eight figures as SVG, optimises each with `npx
svgo@4 --multipass --precision=1 --final-newline`, and copies them to the docs folder.
