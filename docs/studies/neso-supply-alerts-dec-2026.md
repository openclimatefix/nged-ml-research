# What was unusual about the forecasts behind NESO's margin notices of 7 and 8 December 2026?

*Draft written 11 December 2026. ERA5 re-run pending (15 December). ERA5 is the European Centre
for Medium-Range Weather Forecasts' reconstruction of past weather.*

## Summary

**NESO (the National Energy System Operator, which operates Great Britain's electricity system in
real time) issued seven Electricity Margin Notices on 7 and 8 December 2026 (20 since 1 November);
this page compares the public forecasts behind them with ordinary winter weekdays ("comparison
days"). Before the first notice for each day, the forecast margin of spare capacity fell, and the
forecast of transmission demand (which includes scheduled exports) rose, after noon on the day
before by more than on comparison days of similar temperature (exploratory).** NESO's own wording
is that such a notice is issued "to encourage market actions to increase System Margins". The data
are consistent with exports being scheduled after noon on the day before. The indicated margin (a
margin forecast published through Elexon, the company that runs Great Britain's electricity
settlement) moves one-for-one with scheduled exports in the published data, so the public data
cannot show how much of the margin's fall was lower declared generation (post hoc). The study does
not show why declared availability may have fallen.

**Outturn errors in demand and wind cannot explain why the notices were issued, and they do not
explain the cancellations either.** A notice is issued from forecasts. Wind came in below its
forecast on both mornings, which made the margin tighter, not looser. Each notice was cancelled or
replaced before its period ended, which is consistent with what NESO says the notices are for. The
data do not show why the margin recovered. This page uses only public national data and no
Flexpectation forecast. NESO's margin calculation and its reasons for each reissue are not public,
and could change these findings.

![Figure 1: Great Britain's wind generation and national demand from 6 to 9 December 2026 against
their day-ahead forecasts, with the seven notice periods of 7 and 8 December drawn above; wind came
in about 1,200 MW below its forecast on both notice
mornings.](assets/neso-supply-alerts-dec-2026/fig-01-timeline.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**Figure 1 shows the seven notices, and the wind and demand that each morning notice covered.**
Panel A draws each notice from its issue to its cancellation or replacement. Panels B and C draw
the day-ahead forecast as it stood at 12:00 on the day before, and the measured outturn. On both
mornings the measured wind (purple) sits below the forecast (green) through the notice period.
Measured demand follows its forecast closely. The figure is background: the change after noon
shown in Figure 5 is the finding.

- **What changed after noon on the day before?** The lowest half-hour of the de-rated margin (a
  published forecast of spare capacity, read at 13:00 on the day before) fell by 5,806 MW before
  the first notice for 7 December and by 4,702 MW before the first notice for 8 December. Each fall
  was larger than on any of the 91 comparison days (Figure 5, exploratory). The fall in the margin
  is what a notice signals, so the fall is not an independent finding. The forecast of
  transmission demand rose by 4,392 MW and 5,132 MW, more than on any of the 40 comparison days
  nearest in temperature. The national demand forecast moved by +753 MW and 0 MW, and the wind
  forecast by -431 MW and +40 MW.
- **Do the public data show that declared generation fell?** No. Across 436,294 pairs of
  consecutive issues of the indicated margin, its change follows the change in scheduled exports
  with a slope of -0.92, and the de-rated margin does not follow exports (r² of 0.009). Added back
  to the transmission demand forecast, the indicated margin fell by 1,543 MW and 2,661 MW while it
  rose by about 2 GW on comparison days (Figures 5 and 6, post hoc).
- **Was demand or wind the surprise?** Wind was lower than forecast in direction, not in size. On
  both mornings the mean wind error from 07:00 to 12:00 was -1,232 MW and -1,179 MW, more negative
  than on 36 and 31 of the 40 comparison days nearest in temperature. In absolute size, those
  misses were larger than on only 20 and 16 of 40 days (Figure 3, planned for the sign and
  exploratory for the size). Demand was +575 MW and -107 MW against forecast, higher than on 32
  and 20 of 40 days in sign and larger in size than on 14 and 0.
- **What did the forecasts look like when the first morning notices were issued?** At the first
  notice of each morning, the wind forecast and the de-rated margin were each smaller than on at
  least 32 of the 40 comparison days nearest in temperature, and the demand forecast was above the
  median (Figure 4, planned). The three evening notices of 8 December do not fit this pattern.
- **Do the public flow data show who asked for emergency assistance?** No. A neighbouring system
  operator asked twice for a 500 MW cut in Great Britain's net flow on 7 December, and the notices
  do not name the operator. The test could not have detected a 500 MW drop on most links, and no
  neighbouring operator shows a matching drop in both windows (Figure 8, planned). The hypothesis
  that the requester was RTE (Réseau de Transport d'Électricité, France's transmission operator) is
  neither supported nor refuted. [The France study](france-wind-solar-demand-misses-dec-2026.md)
  covers France's forecasts on 7 December.
- **What can these data and methods support?** Comparisons of forecasts and outturn with past
  weekdays of similar temperature in Great Britain. The data cannot show cause. They do not control
  for continental drivers of exports, and no result is corrected for multiple comparisons.

> **How this page was made.** The research question came from a human. Everything else — the code
> behind every result, the analysis, the figures, and the text — was written by Claude, Anthropic's
> AI model (for this page, Claude Opus 5.5, Claude Sonnet 5, and Claude Sonnet 5.5). Several
> independent Claude reviewers have checked the method, the evidence, and the prose adversarially.

<!-- Sources for the Summary (results/report.md unless stated): "Part B (exploratory): change in
each input from 12:00 on D-1 to the notice cutoff", rows N14 and N16 (lolp_dm_min -5,806 and -4,702,
n_above_all 91 of 91; tsdf_mean +4,392 and +5,132, n_below_all 93 and 94 of 95, n_above_near 0 of
40; ndf_mean +753 and 0; windfor_mean -431 and +40; implied_mel_tsdf_mean -1,543 and -2,661, with
band_median_all 1,740 and 2,051); "Part B (post hoc): the indicated margin against scheduled
exports", "Issue-to-issue regression" (n_pairs 436294, d_melngc coef_d_exports -0.9241, d_lolp_dm
r_squared 0.009367); the signed and absolute error ranks, "Part C (exploratory for the absolute
rows): signed and absolute error ranks" and "Part C, contrasts (a) and (b) (planned)"
(n_below_near / n_above_near for wind 4/36 and 9/31, wind_abs_err_mean n_below_near 20 and 16,
ndf_err_mean n_below_near 32 and 20, ndf_abs_err_mean n_below_near 14 and 0); the 32-of-40 bound,
"Part B, contrast (f), forecasts and margins (planned)", rows N14, N15, N16, N18 (lolp_dm_min
n_above_near 36, 35, 34, 32; windfor_mean 33, 32, 32, 32; ndf_mean n_below_near 28, 26, 31, 31) and
rows N17, N19, N20 for the exceptions. -->

## Further findings

- **At 13:00 on the day before, 7 December's de-rated margin was ordinary and its wind forecast was
  low.** The lowest half-hour of the de-rated margin (15,638 MW) was larger than on 38 of 91
  comparison days, and the wind forecast (7,688 MW) was smaller than on 77 of 95. Every day in
  [Figure 7](#margin-and-wind-on-7-and-8-december-compared-with-the-november-notice-days) is read at
  the same time. The de-rated margin is read at 13:00 for every day, because earlier issues reach
  only part of the next day.
- **Net flow on the interconnectors was an export on both notice mornings, unlike most comparison
  weekdays.** From 07:00 to 12:00, mean net flow was 1,319 MW out of Great Britain on 7 December
  and 1,530 MW out on 8 December, against a comparison median of 1,685 MW in. Net imports from
  France were lower (exports to France were higher) than on 94 of 95 comparison days on both
  mornings. These flows follow the notices and partly respond to them, so the flows are not
  evidence of what caused a notice.
- **After allowing for measured net flow, the de-rated margin's fall was still larger than on every
  comparison day (post hoc).** Over comparison days, the change in the de-rated margin correlates
  weakly with the measured net flow over the same window (r = 0.35). After allowing for that flow,
  7 December's fall was 4,762 MW below the fitted value, lower than on all 90 comparison days. The
  predictor is the outturn net flow, which follows the notice, and not the scheduled flow.
- **Ten of the 20 notices have no cancellation message of their own.** Five end at a reissue for
  the same period, and five have an end inferred from a later notice. [Data features and faults
  found](#data-features-and-faults-found) lists every data feature and fault we found.

## Introduction

**NESO publishes an Electricity Margin Notice when it expects the margin between available
generation and demand to fall short of its requirement, and its wording says the notice is meant to
encourage the market to add capacity.** A notice states a period, a "system margin shortfall", a
contingency requirement, and the megawatts of generation excluded from the available margin because
of system constraints. NESO does not publish the reserve requirement or the full set of inputs
behind each notice's shortfall. Elexon publishes the system warnings that NESO sends it, which this
study reads. Great Britain (GB) is the area these notices cover.

**This page asks which public forecast inputs were unusual when the notices of 7 and 8 December
were issued, and how the inputs changed after noon on the day before.** The study's questions are:

1. What did each notice say, and when?
2. At each notice's issue time, which public forecast inputs were unusual against comparable days:
   the national demand forecast, the wind forecast, declared generator availability, the margin
   forecasts, or interconnector availability?
3. Between 12:00 on the day before and each notice, which inputs changed, and by how much?
4. Did demand or wind outturn differ from the forecast by more than on comparable days?
5. How did net interconnector flows at the notice hours compare with comparable days, and is a
   step in any neighbouring operator's flow consistent with the two emergency-assistance requests
   of 7 December?
6. Were 7 and 8 December tight for the same reasons as the five days in November with notices?

**A notice is issued from forecasts, so an error that appears only in the outturn cannot have
caused the notice.** Questions 2 and 3 therefore use only data published before each notice. An
outturn error that tightens the margin cannot explain a cancellation either, and an error that
loosens the margin could not be seen in the data as the reason for a cancellation. Question 4 is
read as a description of what happened, not as an explanation.

**Table 1 lists the seven notices of 7 and 8 December.** The study numbers all 20 notices of 1
November to 11 December in the order of issue. N01 to N13 are the notices of five November days,
and N14 to N20 are the notices of 7 and 8 December. Every time is Coordinated Universal Time (UTC),
which equals UK local time on these dates. The shortfall is NESO's stated system margin shortfall
in megawatts, the contingency is NESO's stated contingency requirement, and the excluded generation
is the megawatts NESO excludes from the available margin because of system constraints. A notice's
cutoff is the earlier of the time stated in its text and the time Elexon published it, so that no
forecast issued after NESO wrote the notice is used.

| Notice | Cutoff | Period | Shortfall (MW) | Contingency (MW) | Excluded (MW) | Ended |
|---|---|---|---|---|---|---|
| N14 | 6 Dec 23:20 | 7 Dec 07:00-12:00 | 1,700 | 820 | 3,200 | 7 Dec 06:10, reissued as N15 |
| N15 | 7 Dec 06:10 | 7 Dec 07:00-12:00 | 770 | 120 | 3,200 | 7 Dec 10:50, cancelled |
| N16 | 7 Dec 21:15 | 8 Dec 07:00-12:00 | 2,632 | 990 | 2,200 | 8 Dec 06:12, reissued as N18 |
| N17 | 7 Dec 21:21 | 8 Dec 12:00-21:00 | 1,346 | 1,000 | 3,900 | 8 Dec 10:30, replaced by a notice for 18:00-21:00 (end inferred) |
| N18 | 8 Dec 06:12 | 8 Dec 07:00-12:00 | 700 | 0 | 1,400 | 8 Dec 09:40, cancelled |
| N19 | 8 Dec 10:30 | 8 Dec 18:00-21:00 | 961 | 450 | 2,900 | 8 Dec 14:18, reissued as N20 |
| N20 | 8 Dec 14:18 | 8 Dec 18:00-21:00 | 1,304 | 0 | 3,100 | 8 Dec 15:59, cancelled |

*Table 1: the seven notices of 7 and 8 December 2026, with the shortfall, contingency requirement,
and excluded generation stated in each.*

<!-- Table 1: report.md "Part A: every Electricity Margin Notice". Ten of the 20 notices (N01, N02,
N04, N07, N09, N12, N14, N16, N17, N19) have no cancellation message of their own: five end at a
reissue for the same period and five have an inferred end. -->

**Each notice was cancelled or replaced before its period ended, which is consistent with what NESO
says the notices are for; the data do not show why the margin recovered.** The last notice for each
period (N15, N18, and N20) was cancelled before the period ended. N20 was cancelled two hours
before its period began. The notice N17 for 12:00 to 21:00 on 8 December was replaced, not
cancelled, by a notice for 18:00 to 21:00, and its end is inferred. N20's stated shortfall (1,304
MW) was larger than N19's (961 MW). The study sees only public forecasts and outturn, so it cannot
see the actions NESO took, the offers that generators made, or the reasons for any reissue.

**Two requests for emergency assistance on 7 December also appear in the warnings feed.** The first
was published at 17:48, after its window (12:30 to 14:00) ended, and the second at 17:49, during its
window (17:00 to 18:00). Each says that a request for emergency assistance "has been agreed on a GB
connected Interconnector", that "the requesting party was External TSO", and that "GB net flow will
decrease by 500 MW". The notices do not name the neighbouring operator. The maintainer's working
hypothesis was that the requester was RTE. An assistance request lowers GB's net import, so a
matching step is about -500 MW.

## Data and methods

### Data sources

**Every input is public.** Table 2 gives each source, what the study read from it, and its licence.
The licence wording below was read from each provider's own page on 11 December 2026.

| Source | What the study read | Licence and attribution |
|---|---|---|
| [Elexon BMRS Insights API](https://bmrs.elexon.co.uk/api-documentation) (Balancing Mechanism Reporting Service) | Warnings (`SYSWARN`), day-ahead national and transmission demand forecasts (`NDF`, `TSDF`), initial demand outturn (`INDO`, `ITSDO`), wind forecast (`WINDFOR`), actual wind generation (`AGWS`), generation by fuel (`FUELHH`), interconnector outturn, indicated margin (`MELNGC`), de-rated margin and loss-of-load probability (`LOLPDRM`), 2 to 14 day availability by fuel (`FOU2T14D`), 2 to 14 day demand surplus (`OCNMFD`), and outage messages that generators publish under the Regulation on Wholesale Energy Market Integrity and Transparency (REMIT) | [Elexon's licence to use BMRS open data](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/): a worldwide, royalty-free, perpetual, non-exclusive licence, on condition of the attribution statement and of not suggesting official status. *Contains BMRS data © Elexon Limited copyright and database right 2026.* |
| [Open-Meteo](https://open-meteo.com/) archive and Previous Runs APIs | Hourly 2 m temperature at 11 regional points in Great Britain: ERA5 values, and the forecasts issued one and two days earlier | [CC BY 4.0](https://open-meteo.com/en/licence) for the data. The free API is for non-commercial use ([terms](https://open-meteo.com/en/terms)). Weather data by [Open-Meteo.com](https://open-meteo.com/). |
| [ERA5 reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels), Copernicus Climate Change Service, read through Open-Meteo | The observed temperature behind the comparison days | Listed as CC-BY on the Copernicus Climate Data Store; cite [doi:10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47). |

*Table 2: the public sources, and the licence of each.*

**The study does not use NESO's data portal, ENTSO-E (the European Network of Transmission System
Operators for Electricity, which publishes continental data), or any restricted or paid data.** The
notices reach the study through Elexon's warnings feed. Open-Meteo's ERA5 values for 5 to 12
December were not yet published when the page was written. *ERA5 re-run pending (15 December).* For
those days the study uses the Open-Meteo forecast of daily mean temperature issued two days earlier,
which differs from ERA5 by 0.65 °C (root mean square) over the 189 comparison days that have both.

**The day's temperature is a population-weighted mean over 11 regional points.** The weights are
approximate mid-2022 regional populations from the Office for National Statistics, and Scotland
has two points. ERA5 for recent months is preliminary (ERA5T), which rarely differs from the final
version for 2 m temperature.

### Time and forecast vintage

**Every timestamp is UTC.** Elexon's `startTime` is UTC, and settlement periods follow UK local
time, which equals UTC on every date in the study because no clock change falls from November to
February. The study checks each series for a half-hour label shift against a sibling series. The
wind forecast `WINDFOR` labels each hour by its middle: the forecast labelled `t` matches actual
wind generation averaged over the two half-hours that start at `t` minus 30 minutes and at `t`,
which is an offset of -1 half-hours. The study uses that offset and shows offset 0 as a check
(Figure 3's section).

**Each forecast half-hour is read from the latest issue published at or before a stated cutoff.** An
early issue of the day-ahead demand forecast holds only part of the next day (Figure 2), so a
single issue cannot be used. For the day-ahead comparison the cutoff is 12:00 on the day before.
The exception is the de-rated margin, whose issues up to 11:34 on the day before reach only 03:30
on the next day, so the study reads it at 13:00 on the day before for every day, notice days
included. The wind forecast is read at 12:00. For the notice comparison the cutoff is the notice's
own cutoff, and every comparison day is read at the same time of day as the notice, so that the
comparison days carry the same vintage of forecast.

**Demand is compared like for like.** The national demand forecast (`NDF`) is compared with initial
national outturn (`INDO`), and the transmission demand forecast (`TSDF`, which includes exports,
pumping, and station load) with its own outturn (`ITSDO`). Both outturn series are initial
estimates. National demand excludes embedded wind and solar, so a miss in embedded generation
appears as a demand miss, and the study reads no embedded forecast.

**The margin inputs are published Elexon series, and the study does not know NESO's calculation.**
The de-rated margin (`LOLPDRM`) is a published margin used for scarcity pricing. The study does not
know whether NESO's notice calculation uses the same inputs. Elexon defines the indicated margin
(`MELNGC`) as the sum of the maximum export limits (MELs) that generators submit for a period minus
NESO's national demand forecast. The published data show that the indicated margin also follows
scheduled exports (see the section on the indicated margin), so the study does not read the
indicated margin as a measure of declared generation.

### Comparison days

**Comparison days are weekdays from November to February, without holidays and without notice
days.** For forecast errors, the study uses the winters of 2023/24, 2024/25, and 2025/26, and 1
November to 4 December 2026: 249 days. For levels (wind, margin, demand, and flow in megawatts) it
uses the weekdays from 1 November 2025, because fleet growth and new interconnectors make older
winters unlike: 95 days. The study excludes 7 public holidays in England, Wales, and Scotland, 24
December to 1 January, and every day with an Electricity Margin Notice or a Capacity Market Notice
(the five November days, 7 and 8 December, 8 January 2025, and 3 December 2024).

**The number of comparison days behind a rank varies between inputs, and the page states the count
with each rank.** A day with a gap in a series drops out of the comparison days for every input
that reads the gap. The gaps are listed in the data faults below. Nearest-40 sets can hold 38 to 40
days for the same reason, and the margin comparisons use 91 days, because a day lacking a
half-hour of a margin series by the cutoff drops out.

**Temperature enters as nearness.** The 40 comparison days nearest in daily mean temperature to a
notice day are its nearest-40 set, and the page reports a rank such as "larger than 36 of 40 days"
rather than a percentile. The comparisons of levels use sets whose largest temperature gaps are 2.0
°C and 1.9 °C for 7 and 8 December, and the comparisons of forecast errors use their own sets,
whose largest gaps are at most 0.90 °C and 0.88 °C for the wind error (0.85 °C and 0.87 °C for the
demand error; Figure 9). Where the page says "comparison days" without "nearest", it means all of
them. Conditioning on Great Britain's temperature does not control the weather in neighbouring
countries, which also drives exports.

### Planned, exploratory, and post hoc analyses

**A planned contrast was written into the study plan before any result existed.** The study has six
planned contrasts. They are: (f) the inputs at each notice's cutoff against comparison days; (a)
the day-ahead demand forecast error; (b) the wind forecast error; (c) wind outturn against the
levels comparison days; (d) the net-flow step of each neighbouring operator in the two request
windows; and (e) each driver against the other notice days. Every other number is exploratory, and
a comparison chosen after seeing results is labelled post hoc. The changes after noon (Figure 5)
are exploratory. The regression on measured net flow, and the analyses of the indicated margin
against scheduled exports (Figure 6), are post hoc.

**The study fits no forecasting model and has no confidence intervals.** The only statistics are
ranks against comparison days and some regressions over comparison days or over pairs of
consecutive issues. The ranks cover weather days of one winter or three, not differences between
years or regions. The study makes no correction for multiple comparisons: an exploratory comparison
with no real effect behind it has a nominal 1 in 20 chance of ranking outside the middle 95% of the
comparison days, the number of such spurious comparisons is unknown, and the comparisons share
their days, so spurious results cluster.

**The study draws no conclusion about cause.** NESO does not publish its reserve requirement or the
full calculation of a shortfall, so the page states which inputs changed and goes no further.

## Results

### Data checks

![Figure 2: each issue of NESO's day-ahead national demand forecast for 7 and 8 December 2026,
with the number of half-hours of the next day each issue covers, and the 12:00 cutoff the study
uses.](assets/neso-supply-alerts-dec-2026/fig-02-forecast-coverage.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**An early issue of the day-ahead demand forecast holds only part of the next day, and the whole
day is first available a little before 12:00.** The study therefore reads each half-hour from the
latest issue published by 12:00. The same rule applies to the wind forecast and the transmission
demand forecast. The issue at 11:00 on the day before held 10 of the 48 half-hours of the next day
for both notice days and for 4 December, and the median over the 400 days of the validation was 10.
This is a data check, with no contrast.

<!-- Figure 2: report.md "NDF half-hours of day D held by the latest issue at 11:00 UTC on D-1"
(10 for 4, 7, and 8 December; median 10.0) and report_validation.md "Data problems found", item 6
(median 10 of 48 over 400 days; first complete issue 11.75 to 14.68 hours after 00:00 on D-1). -->

### Demand and wind errors on the notice mornings

![Figure 3: the mean day-ahead forecast error of demand and wind from 07:00 to 12:00 on 7 and 8
December 2026, and wind outturn, against the 40 comparison days nearest in temperature to each
day.](assets/neso-supply-alerts-dec-2026/fig-03-demand-wind-errors.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**The wind forecast was too high by more than on most comparison days of similar temperature, and
the size of the wind miss was ordinary.** From 07:00 to 12:00, the mean wind error was -1,232 MW on
7 December and -1,179 MW on 8 December, where a negative number means less wind than the day-ahead
forecast. The wind error was more negative than on 36 of the 40 nearest comparison days on 7
December and on 31 of the 40 on 8 December, and more negative than on 193 and 192 of all 242
comparison days (planned contrast (b)). In absolute size, the miss was larger than on 20 of the 40
nearest days on 7 December and on 16 of 40 on 8 December (exploratory). Wind outturn itself was
6,456 MW and 6,524 MW, against a comparison median of 12,840 MW, and lower than on 34 of the 40
nearest days (planned contrast (c)).

**The demand error was ordinary in size on 7 December and the smallest of any comparison day on 8
December.** The demand error was +575 MW on 7 December and -107 MW on 8 December. In sign, +575 MW
was higher than on 32 of the 40 nearest days, and -107 MW was higher than on 20 (planned contrast
(a)). In absolute size, 575 MW was larger than on 14 of the 40 nearest days, and 113 MW on 8
December was smaller than on every one of the 249 comparison days (exploratory).

**The wind figure is metered output after curtailment, so the figure is not proof of weak wind.**
The metered outturn `AGWS` includes embedded wind and falls when wind farms are told to reduce
output. `WINDFOR` is within 2% of `AGWS` onshore plus offshore and 12% above `FUELHH` wind, so the
study pairs `WINDFOR` with `AGWS`. The mean difference between the two series is about 221 MW,
which the wind error carries, and the page cannot separate a wind forecast miss from curtailment.
The size of the miss depends on the label offset: with the offset set to 0, the errors are -1,130
MW and -1,043 MW, so the miss is 1.0 to 1.2 GW. With the temperature forecast from one day earlier
instead of two days earlier choosing the nearest 40 days, the wind error is more negative than on
30 and 29 of 40.

<!-- Figure 3 and its paragraphs: report.md "Part C, contrasts (a) and (b) (planned)", "Part C
(exploratory for the absolute rows): signed and absolute error ranks", "Part C, contrast (c) (planned)",
"Sensitivity: wind label offset" (-1,130 and -1,043 at offset 0), "Sensitivity: nearest-40 ranks ...
previous_day1" (wind_err_mean n_above_near 30 and 29), "Wind label scan" (mean_difference_mw 221 at
offset -1). ndf_abs_err_mean on 8 December: 113, n_below_all 0 of M_all 249. "More negative than" is
n_above (comparison days with a larger value). 193 and 192 are n_above_all of M_all 242. -->

### What the forecasts looked like at the first notice of each morning

![Figure 4: the de-rated margin, the wind forecast, and the demand forecast at each notice's cutoff
against the 40 comparison days nearest in temperature to 7 and 8
December.](assets/neso-supply-alerts-dec-2026/fig-04-inputs-at-cutoff.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**At the first notice of each morning, the de-rated margin and the wind forecast were each in the
lowest quarter of the nearest comparison days, and the demand forecast was above the median.** For
the first notice of 7 December (cutoff 23:20 on 6 December), the lowest half-hour de-rated margin
was 9,832 MW, smaller than on 36 of 40 nearest days, and the wind forecast was 7,257 MW, smaller
than on 33 of 40. The demand forecast was 36,686 MW, larger than on 28 of 40. For the first notice
of 8 December (cutoff 21:15 on 7 December), the margin was 10,704 MW (smaller than on 34 of 40), the
wind forecast 7,744 MW (smaller than on 32 of 40), and the demand forecast 36,500 MW (larger than on
31 of 40). All of this is planned contrast (f). The indicated margin (`MELNGC`) was not in the
lowest quarter: it was larger than on 22 of 40 nearest days on 7 December and on 17 of 40 on 8
December. Declared availability of generators other than wind and "other" (`FOU2T14D`, issued at
23:00 two days before) was larger than on 11 of 40 days on 7 December and on 8 of 40 on 8 December,
so the availability was in the lowest quarter on 8 December but not on 7 December. The total
leaves out `OTHER`, Elexon's catch-all fuel category.

**The pattern holds for the four morning notices only.** N14, N15, N16, and N18 each have a wind
forecast and de-rated margin smaller than on at least 32 of 40 nearest days, which puts both in
the lowest fifth of those days. The three evening notices do not fit: for N17, N19, and N20 the
wind forecast and the de-rated margin were smaller than on only 13 to 23 of 40 days, so they were
not in the lowest quarter. With the temperature forecast from one day earlier instead of two days
earlier choosing the nearest 40 days, the first notices' margin and wind forecast were smaller
than on at least 34 of 40 days.

**The wind and margin readings agree with the notices' purpose, and they do not show cause.** A low
forecast of wind and of margin is the situation in which NESO says it issues a notice, so the
comparison confirms the inputs looked tight. The study does not know NESO's threshold, and the
de-rated margin is a published Elexon series, not necessarily NESO's own calculation.

<!-- Figure 4: report.md "Part B, contrast (f), forecasts and margins (planned)", rows N14 to N20
(n_below_near counts comparison days with a smaller value, so "smaller than on 36 of 40" is
n_above_near: lolp_dm_min 36, 35, 34, 32 for N14, N15, N16, N18; N17 23, N19 21, N20 21; windfor_mean
33, 32, 32, 32 and N17 15, N19 13, N20 13). "Part B (exploratory): nearest-40 ranks at the cutoff,
previous_day1 temperature": N14 lolp_dm_min n_above 37, windfor 34; N16 37 and 34. Availability:
"Part B, contrast (f), FOU2T14D usable output by fuel (planned)", fou:TOTAL_EXCL_WIND_OTHER n_below_near
11 (7 Dec) and 8 (8 Dec). The "34 of 40" bound in the previous_day1 sentence is the smallest of the
four n_above values read from that table (N14 and N16 only). melngc_min n_below_near 22 (N14) and 17
(N18; N16 n_above_near 23). -->

### The margin fell, and the forecast of transmission demand rose, after noon on the day before

![Figure 5: the change in each input between its version on the day before and its version at the
notice cutoff, for 7 and 8 December and for the 40 comparison days nearest in temperature; the
last panel adds the transmission demand forecast back to the indicated
margin.](assets/neso-supply-alerts-dec-2026/fig-05-forecast-vintage.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**Between the day-ahead version and the notice cutoff, the de-rated margin fell, and the forecast of
transmission demand rose, by more than on any of the 39 or 40 comparison days nearest in
temperature.** This analysis is exploratory, because the plan named no contrast for the change. The
day-ahead version is the 12:00 version on the day before, and the 13:00 version for the de-rated
margin. The cutoff is the earlier of the notice's stated issue time and its publication time. On 7
December the lowest half-hour de-rated margin fell from 15,638 MW (13:00 version) to 9,832 MW (a
fall of 5,806 MW), and the transmission demand forecast rose from 37,274 MW to 41,667 MW (a rise of
4,392 MW). On 8 December the margin fell from 15,406 MW to 10,704 MW (4,702 MW), and the
transmission demand forecast rose from 37,104 MW to 42,237 MW (5,132 MW). The margin fell by more
than on all 91 comparison days and all 39 nearest days. The transmission demand forecast rose by
more than on 93 and 94 of the 95 comparison days and on all 40 nearest days.

**The fall in the margin is what a notice signals, so the fall is not an independent finding.** The
informative parts are the components. The national demand forecast changed by +753 MW on 7 December
(a larger change than on 33 of 40 nearest days in absolute size) and by 0 MW on 8 December, and the
wind forecast changed by -431 MW and +40 MW.

**Most of the rise in the transmission demand forecast is exports scheduled after noon, with
pumping and station load, and little of it is a rise in national demand.** At 12:00 the forecast of
transmission demand exceeded the forecast of national demand by only 1,341 MW (7 December) and 604
MW (8 December), and by 4,980 MW and 5,737 MW at the cutoffs of the first notices. The difference
rose by 3,639 MW and 5,132 MW, while the national demand forecast rose by 753 MW and 0 MW. On
comparison days the transmission demand forecast also rises after noon, by a median of +1,931 MW
and +1,962 MW over all 95 days and +2,227 MW and +1,975 MW over the nearest 40 days. The rises of
4,392 MW and 5,132 MW were larger than on 93 and 94 of the 95 comparison days. The days with larger
rises were colder days of heavy export, which lie outside the nearest-40 sets: 20 November 2025
(+5,712 MW, 1.0 °C, mean net flow -3,530 MW) and 5 January 2026 (+4,549 MW, -1.5 °C, -3,033 MW).

**The indicated margin fell by more than on 90 of 91 comparison days for 7 December and more than on
all 91 for 8 December.** One day, 5 November 2026 (-6,621 MW, 8.9 °C), had a larger fall in the
indicated margin than 7 December's. The next section shows that the indicated margin follows
scheduled exports, so the fall in the indicated margin cannot be read as a fall in declared
generation. Panel E of Figure 5 adds the transmission demand forecast back to the indicated margin,
which is the variant that counts scheduled exports as exports and not as lost generation. The sum
fell by 1,543 MW (7 December) and 2,661 MW (8 December), while on comparison days the sum rose by a
median of +2,188 MW and +2,128 MW over the nearest days. The fall was larger than on 87 of 91
comparison days and on 38 of the 39 nearest days for 7 December, and larger than on all 91 and all
39 for 8 December. The sum is not a clean measure of declared generation either, because the
maximum export limits of interconnector units may sit inside it, and the public data cannot show
whether they do.

**The measured net flow explains part of the rise in the transmission demand forecast, and not
all.** This analysis was chosen after seeing the results (post hoc). Over comparison days, the
change in the transmission demand forecast correlates with the mean measured net flow over the
same window (r = -0.74 for 7 December's window, slope -0.32 MW per MW). After allowing for the
flow, the change on 7 December was 1,283 MW above the fitted value, larger than on 92 of 94
comparison days, and on 8 December it was 1,913 MW above, larger than on 94 of 94. The de-rated
margin's change correlates weakly with net flow (r = 0.35), and after allowing for the flow, 7
December's change was 4,762 MW below the fitted value, lower than on all 90 comparison days, and
8 December's was 3,686 MW below, also lower than on all 90. The predictor is the outturn flow
level, which follows the notices and partly responds to them, and not the scheduled flow, so the
regression describes association, not cause.

**The rise in the transmission demand forecast is consistent with higher scheduled exports, but the
data do not show exports directly.** Measured net flow was an export on both mornings. From 07:00
to 12:00, mean net flow over all interconnectors was -1,319 MW on 7 December and -1,530 MW on 8
December (a negative number is power flowing out of Great Britain), against a comparison median of
+1,685 MW, and lower than on 81 and 84 of 94 comparison days. Net flow to France (RTE's links) was
-1,527 MW and -1,715 MW, against a median of +2,499 MW: net imports from France were lower, which
means exports to France were higher, than on 94 of 95 comparison days on both mornings. Flows to
the Netherlands were -400 MW and -601 MW and to Belgium -427 MW and -243 MW. These flows show what
flowed, not why, and they cannot say whether exports were scheduled before a notice or after it.
Declared interconnector availability, which is published before the notice, was 9,100 MW at 12:00
on the day before, 750 MW below the comparison median and smaller than on 66 of 95 days.

**With the temperature forecast from one day earlier instead of two days earlier choosing the
nearest 40 days, the changes remain larger than on all or nearly all of the comparison days in the
set.** The de-rated margin fell by more than on all 38 nearest days, and the transmission demand
forecast rose by more than on all 40. The sum in panel E fell by more than on 35 of 38 days for 7
December and on all 38 for 8 December. The all-days counts do not depend on the temperature.
*ERA5 re-run pending (15 December).*

<!-- Figure 5 and its text: report.md "Part B (exploratory): change in each input from 12:00 on D-1
to the notice cutoff" (N14 and N16 rows: value_d1_1200, value_at_cutoff, change_mw, n_above_all and
n_above_near, band_median_all 1,931 and 1,962, band_median_near 2,227 and 1,975 for tsdf_mean;
tsdf_mean n_below_all 93 and 94 of 95, n_below_near 40 and 40; ndf_mean n_abs_smaller_near 33;
melngc_min n_above_all 90 and 91 of 91; implied_mel_tsdf_mean -1,543 and -2,661, n_above_all 87 and
91 of 91, n_above_near 38 of 39 and 39 of 39, band_median_near 2,188 and 2,128); "Part B
(exploratory): change in each input, nearest-40 set centred on previous_day1" (lolp_dm_min
n_above_near 38 and 38, tsdf_mean n_below_near 40 and 40, implied_mel_tsdf_mean n_above_near 35 of 38
and 38 of 38); "Part B (exploratory): comparison days with a larger change than the notice day"
(20 November 2025, 5 January 2026, 5 November 2026); "Part B (post hoc): change in each input
regressed on measured net flow" (tsdf_mean r -0.7423, slope -0.3226, residual 1,283, n_residual_below
92 of 94; N16 residual 1,913, 94 of 94; lolp_dm_min r 0.3492, residual -4,762, n_residual_above 90
of 90; N16 -3,686, 90 of 90); "Part B, post hoc: TSDF minus NDF over each notice window" (4,980 and
5,737 at the cutoff; 1,341 and 604 at 12:00 for N14 and N16; the cross-day table gives the change as
3,639 and 5,132, and the cutoff-minus-12:00 difference for N16 is 5,133 by rounding); flows:
"Part D, flows over each notice window, levels band (exploratory)" ic:ALL 94 days (n_above_all 81
and 84), ic:RTE 95 (94 and 94), ic:TenneT, ic:Elia; interconnector availability "Part E"
fou:TOTAL_INTERCONNECTORS 9,100, value_minus_median_band -750, n_above_band 66 of 95. The "38
nearest days" counts are the M_near of the previous_day1 table (38). -->

### Whether the indicated margin follows scheduled exports

![Figure 6: the notice-window means of the transmission demand forecast, the indicated margin, and
the de-rated margin as each issue was published between 12:00 on the day before and the cutoff of
the first notice for 7 and 8
December.](assets/neso-supply-alerts-dec-2026/fig-06-issue-timeline.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**In the published data, the indicated margin moves one-for-one with scheduled exports, and the
de-rated margin does not (post hoc).** Scheduled exports here are the transmission demand forecast
minus the national demand forecast. Over 436,294 pairs of consecutive issues of the indicated
margin since 1 November 2025, the change in the indicated margin equals -0.92 times the change in
that difference, minus 1.00 times the change in the national demand forecast, with an r² of 0.27.
In the 14,244 pairs where the national demand forecast did not change and the transmission demand
forecast moved by more than 500 MW, the median ratio of the change in the indicated margin to the
change in the transmission demand forecast is -1.00. The de-rated margin does not follow exports:
its r² against the same two changes is 0.009, and the median ratio in the 14,244 pairs is -0.02.
The pairs are not independent, because each issue enters several pairs, so the coefficients
describe the published data and carry no standard errors.

**Issue by issue, the indicated margin stepped down by about the size of the step in the
transmission demand forecast in three of the four steps larger than 1,000 MW.** On 6 December,
before the first notice for 7 December, in the issue published at 13:18 the forecast of
transmission demand minus national demand rose from 1,341 MW to 3,138 MW, and the window mean of
the indicated margin fell from 34,519 MW to 32,741 MW. At 13:48 the difference rose to 4,772 MW,
and the indicated margin fell by only 512 MW, to 32,229 MW. On 7 December, before the first notice
for 8 December, the difference rose from 604 MW to 1,135 MW at 12:48 and to 3,750 MW at 13:18 (the
indicated margin fell from 35,130 MW to 32,519 MW), then to 5,417 MW at 13:48 (the indicated margin
fell from 32,519 MW to 30,839 MW). The lowest half-hour of the de-rated margin fell in the first
de-rated margin issue after the 13:18 issue, from 15,571 MW to 12,789 MW at 13:35 on 6 December and
from 15,438 MW to 12,463 MW at 13:36 on 7 December. The de-rated margin does not follow exports in
the pooled data, so the data cannot say what else moved in that issue.

**Across comparison days, the indicated margin's fall after allowing for exports remained larger
than on most days, which leaves room for lower declared generation and for any other input that
moved.** Across the 91 comparison days, the change in the window mean of the indicated margin
regressed on the change in the window mean of the difference has a slope of -1.4 (r = -0.68 for 7
December and -0.71 for 8 December). The notice days' indicated margin fell by 5,936 MW and 7,793 MW
against exports that rose by 3,639 MW and 5,132 MW, which is 3,506 MW and 3,233 MW below the
fitted value, lower than on 89 and 88 of the 91 comparison days. The same analysis for the evening
notices N19 and N20 leaves residuals of -1,666 MW and -1,468 MW, lower than on 75 and 70 of 91 days.
The two regressions differ in slope, and neither shows which part of the fall was lower declared
generation, so the public data cannot separate that part from export scheduling.

<!-- Figure 6 and its text: report.md "Part B (post hoc): the indicated margin against scheduled
exports": "Issue-to-issue regression" (n_pairs 436294; d_melngc intercept 16.4, coef_d_exports
-0.9241, coef_d_ndf -1.0, r_squared 0.273; d_lolp_dm coef_d_exports -0.1254, r_squared 0.009367; 14244
pairs, median ratios -1.00 and -0.02); "Cross-day regression" (N14 r -0.6844, N16 r -0.7095, slope
-1.4, notice_change_exports_mw 3,639 and 5,132, notice_change_melngc_mean_mw -5,936 and -7,793,
notice_residual_mw -3,506 and -3,233, n_residual_below 2 and 3 of 91, so lower than 89 and 88; N19
-1,666 with n_residual_above 75, N20 -1,468 with 70); "Issue timeline" for N14 (13:05 to 13:18 and
13:48 rows) and N16 (12:48, 13:18, 13:48 rows). The step sizes in the second paragraph are
differences between consecutive rows of that table. -->

### Margin and wind on 7 and 8 December compared with the November notice days

![Figure 7: where 7 and 8 December sit among the five November notice days on demand forecast,
wind forecast, de-rated margin, indicated margin, and wind forecast
error.](assets/neso-supply-alerts-dec-2026/fig-07-november-notices.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**Read at 12:00 on the day before, 7 and 8 December were within the November notice days' range on
most inputs.** Every day in Figure 7 is read at 12:00 on the day before (13:00 for the de-rated
margin) over its own notice window, so the ranks are like for like across days but differ from
Figure 4, which reads each notice at its own cutoff. The de-rated margin of 7 December (15,638 MW,
13:00 version) was larger than on 38 of 91 comparison days, and the wind forecast (7,688 MW) was
smaller than on 77 of 95. Each rank rests on 96 to 100 days for the demand forecast, the wind
forecast, and the two margins, and on 244 to 247 days for the wind forecast error.

**For the wind forecast error, 3 of the other 5 notice days had a larger wind shortfall than 7
December, and 2 of the other 4 had a larger shortfall than 8 December.** The wind forecast error is
planned contrast (e). When 7 or 8 December is ranked, the other November days are read over that
December day's window: 07:00 to 12:00 for 7 December, and 07:00 to 21:00 for 8 December, with a
wind error of -2,029 MW. The grey dots in the figure are each drawn over their own window. On 8
December four November days have a wind error, because 27 November falls in the gap in the metered
wind series (data fault 1). With five November days and two December days, the figure is a
description and not a test.

<!-- Figure 7: report.md "Part E, contrast (e) (planned)", rows 2026-12-07 and 2026-12-08 (value,
n_above_band, M_band, n_below_nov, n_above_nov, M_nov). lolp_dm_min 2026-12-07: n_above_band 53,
M_band 91, so larger than 38; windfor_mean 2026-12-07 n_above_band 77 of 95; wind_err_mean 2026-12-07
n_below_nov 3 of 5, 2026-12-08 n_below_nov 2 of 4 (value -2,029). M_both 96 to 100 for ndf_mean,
windfor_mean, lolp_dm_min, melngc_min and 244 to 247 for wind_err_mean (the drawn figure text says
95 to 100 and 242 to 247). -->

### Whether the flow data show who asked for emergency assistance

![Figure 8: the change in net flow of each neighbouring operator's interconnectors in the two
request windows of 7 December 2026, against the same windows on the comparison
days.](assets/neso-supply-alerts-dec-2026/fig-08-interconnector-steps.svg)

*Contains BMRS data © Elexon Limited copyright and database right 2026.*

**No single neighbouring operator's flow dropped by about 500 MW in both request windows, and the
public flow data cannot show which operator asked.** The study's rule, written into the plan before
any result, said a group's step was consistent with the request only if that group alone ranked
beyond every comparison day and matched 500 MW within 100 MW. No group satisfied the rule in either
window. An assistance request lowers GB's net import, so the expected sign of the step is negative.
In the first window (12:30 to 14:00), net flow over all interconnectors together rose by 495 MW,
the opposite sign, and the rise is within the comparison range: a larger rise occurred on 21 of 248
comparison days. In the second window (17:00 to 18:00), Elia's (Belgium's) net flow changed by -510
MW, a larger drop than on 244 of 249 comparison days. The change is within 100 MW of 500 MW, but it
did not rank beyond all comparison days. In the first window Elia's flow rose by 175 MW. The study
makes 16 group-window tests, which are eight groups (all interconnectors together being one) in two
windows, so one result near a 2.5% tail is not surprising: the chance of at least one is about 1 in
3.

**The test could not have detected a 500 MW drop on most of the groups.** For a negative step, at
least one comparison day's drop exceeds 600 MW, so even an exact 500 MW drop could not rank beyond
every comparison day, for all interconnectors together, Elia, Energinet (Denmark), RTE, and TenneT
(the Netherlands) in both windows. In the second window the comparison ranges are -2,738 to +1,070
MW for RTE and -1,157 to +1,273 MW for Elia. A column of the study's results marks nine of
the 16 rows as unable to pass, and not ten, because the column also allows a step of +500 MW, which
Elia's first-window comparison range (-636 to +375 MW) permits. Some operators connect through several
interconnectors: RTE's group is IFA, IFA2, and ElecLink. An assistance request is a trade against a
schedule, and may be hidden in outturn that also reflects market trades.

**The hypothesis that the requester was RTE is neither supported nor refuted.** RTE's flow changed
by +151 MW and +147 MW in the two windows, within the range of comparison days, and the test could
not have seen a 500 MW drop there. Elia's drop of 510 MW in the second window is reported
neutrally: many flows change by hundreds of megawatts in an hour for market reasons. The routine
messages in which NESO and RTE publish prices for transactions between the two operators are not
evidence of the request. [The France study](france-wind-solar-demand-misses-dec-2026.md) describes
France's demand and solar forecast misses that Monday, which it treats separately.

<!-- Figure 8: report.md "Part D, contrast (d): step of each group on 7 December (planned)": ALL
+495 (n_above 21 of 248), RTE +151 and +147, Elia +175 and -510 (n_below 5, n_above 244 of 249),
rule_could_pass "no" for ALL, Energinet, RTE, TenneT (window 1) and ALL, Elia, Energinet, RTE,
TenneT (window 2) = 9 rows; band_min below -600: those nine plus Elia in window 1 (-636, band_max
375, rule_could_pass "yes", because a +500 step could pass) = 10 rows; the drawn figure text says "9
of 16 rows" and describes them as rows where a comparison day's drop exceeds 600 MW, which is 10.
16 tests = 8 groups x 2 windows; 1 - 0.975^16 = 0.33. -->

### The comparison days are of similar temperature

![Figure 9: daily mean temperature of the comparison days, with the 40 days nearest to 7 and 8
December 2026 marked.](assets/neso-supply-alerts-dec-2026/fig-09-comparison-days.svg)

*Temperature: Open-Meteo (ERA5 reanalysis and Previous Runs), CC BY 4.0.*

**The 40 comparison days nearest in temperature to 7 and 8 December are within 2.0 and 1.9 degrees
of them for the level comparisons, and within at most 0.90 and 0.88 degrees for the forecast-error
comparisons.** Two kinds of set exist because forecast errors use only days with a forecast
temperature. The temperature of the two December days is a forecast from two days earlier, not ERA5.
*ERA5 re-run pending (15 December).* The two-day-ahead forecast gives 6.0 °C for 7 December and
the one-day-ahead forecast gives 7.9 °C, and 7.2 °C against 8.2 °C for 8 December. A difference of
1.9 °C is about the size of the largest gap inside a level set (2.0 °C), so the choice of forecast
moves which days are nearest. The choice moves some ranks (for example, the 7 December de-rated
margin at 13:00 on the day before goes from larger than 22 of 40 to larger than 15 of 40), and
leaves the wind shortfall and the demand error in the same part of the range. This is a method
check, with no contrast.

<!-- Figure 9 and sensitivity: report.md "Temperature of each notice day (descriptive)" (previous_day2
6.0 and 7.2; previous_day1 7.9 and 8.2), "Nearest-40 temperature sets (descriptive)" (gaps 2.0 and
1.9), the error-set gaps in Part C planned rows (demand 0.8488 and 0.8736; wind 0.8981 and 0.8784),
"Sensitivity: nearest-40 ranks ... previous_day1", "Previous Runs temperature minus ERA5":
previous_day2 minus ERA5 rms 0.653 over 189 days. -->

## Data features and faults found

**Every data feature and fault found in the raw data is listed below with how it was detected and
what the study did.** The numbering follows no source file. Counts come from the study's validation
and results reports, which Data and code availability names.

### Faults in the published data

1. **`AGWS` has no data from 13:30 on 27 November to 08:30 on 4 December (327 half-hours) and
   single missing half-hours elsewhere.** Detected by anti-joining the half-hour grid with the rows.
   The data fetched on 11 December still lacked these half-hours. A half-hour counts only if onshore
   and offshore wind are both present, and a day whose window touches a gap is dropped from that wind
   metric's comparison days. The notice windows of 27 November from 13:30 have no wind outturn.
2. **Seven interconnector half-hours exceed the link's nominal rating by more than 14%.** They are
   `INTVKL` at 11:00 and 11:30 on 27 November 2025 (2,480 MW and 1,938 MW against a 1,400 MW
   rating), `INTFR` on 23 January 2024 (2,630 MW and 2,582 MW), `INTELEC` at 12:00 on 3 December 2026
   (1,428 MW), and `INTNED` on 14 November 2023 (1,402 MW and 1,384 MW). Detected by comparing each
   value with a plausible range per series. The study sets them to null, so a group's flow is null
   for that half-hour and any day whose window contains it drops out of that group's comparison
   days.
3. **`NDF`, `TSDF`, and `MELNGC` hold 1,485 duplicate rows each.** Each row is an exact copy of
   another on publication time and start time. Detected by counting duplicated keys. The study drops
   them. A `LOLPDRM` start time can appear once per publishing period within one issue; the study
   keeps the latest.
4. **An early issue of `NDF`, `TSDF`, and `MELNGC` holds only part of the next day.** The issue at
   11:00 on the day before held a median of 10 of 48 half-hours, over 400 days. Detected by
   selecting the latest issue at the cutoff and counting rows. The study reads each half-hour from
   its own latest issue by 12:00 and prints the days that still lack a half-hour (none for `NDF` and
   `TSDF`, 7 of 256 for `MELNGC` and `LOLPDRM`).
5. **`LOLPDRM` issues reach only part of the next day.** Issues up to 11:34 on the day before reach
   only 03:30 on the next day, so the study reads the day-ahead `LOLPDRM` at 13:00 on the day
   before for every day, notice days included. The version at a notice's cutoff is the latest issue
   by the cutoff.
6. **REMIT message identifiers are shared by unrelated messages.** 34 message identifiers (`mrid`)
   cover different assets, so an identifier is unique only within a participant's messages, and a
   message is keyed on identifier, participant, asset, and unit. Detected by counting distinct assets
   per identifier. The latest revision published before the cutoff is used, and only active
   revisions of production unavailability events count.
7. **For 49 REMIT messages the revisions that the API returns have gaps.** One message, for example,
   is held with 57 of the revision numbers from 1 to 59. The study cannot tell whether a missing
   number was never published or lies outside the listing window, so the latest revision at a cutoff
   can be an older one that no longer reflects the message. Detected by comparing the number of
   revisions held with the gap between the first and last revision number. The study cannot repair
   this.
8. **REMIT capacities are inconsistent.** In 1,946 rows normal minus available differs from the
   published unavailable capacity by more than 1 MW, 38 rows have available above normal capacity,
   and 3 have negative capacities. The study takes the unavailable capacity as published.
   Permanent closures and pre-commissioning, which are not outages, are dropped (events ending on
   or after 1 January 2030, or whose cause names a station closure).
9. **Declared availability of the `OTHER` fuel category rises from about 2,000 MW in winter
   2025/26 to about 5,000 MW in November 2026.** Detected by tabulating the category by month. The
   study reads the rise as a change in the category's contents and ranks `OTHER` only against days
   from 1 November 2026.
10. **`NDF` and `TSDF` do not cover the same issues.** About 18,800 half-hour rows and 314 issues
    appear only in `NDF`, and about 18,900 rows and 315 issues appear only in `TSDF`. The study
    treats the two series separately.
11. **Other gaps without effect on a result.** A few single half-hours are missing from `INDO`,
    `ITSDO`, `FUELHH`, and the interconnector series on 29 December 2023; `FOU2T14D` and `OCNMFD`
    have days with fewer issues than usual; some REMIT revisions are published before the revision
    that precedes them (33) or hold outage-profile steps outside zero to normal capacity (276).

### Publication conventions the study had to handle

1. **Ten of the 20 notices have no cancellation message of their own.** They are N01, N02, N04,
   N07, N09, N12, N14, N16, N17, and N19. Five (N02, N12, N14, N16, and N19) end at a reissue for the
   same period. The other five have an end inferred from the first later shorter notice or the first
   overlapping cancellation. Detected by joining notices and cancellations on the stated period. The
   study treats any change measured until a notice's end as exploratory and does not use such
   changes on this page.
2. **A notice's publication time differs from the time stated in its text.** The difference ranges
   from -2 to 12 minutes for notices (and up to 88 minutes for cancellations). Detected by parsing
   the stated "Issued at" time. The study takes the earlier of the two as the cutoff.
3. **`WINDFOR` is not on the scope of `FUELHH` wind, and its hourly label is shifted.** `WINDFOR` is
   within 2% of `AGWS` (onshore plus offshore) but 12% above `FUELHH` wind, so the study pairs it
   with `AGWS`. The forecast labelled `t` matches generation averaged over the two half-hours that
   start at `t` minus 30 minutes and at `t`, so the hour is centred on its label. The study scans
   the offset and uses -1 half-hours. Detected by comparing the 3-hour-lead forecast with outturn
   and by the shift table.
4. **ERA5 temperature is missing for 5 to 12 December 2026.** ERA5 trails real time by about 5
   days. The study uses the two-day-ahead forecast for the two notice days, and `previous_day2`
   starts in February 2024, so the nearest-40 sets for forecast errors lose 60 days before that
   date. *ERA5 re-run pending (15 December).*
5. **`INDO` and `ITSDO` are initial outturn.** A miss in embedded generation appears as a demand
   miss. The study cannot separate the two.

<!-- Section sources: report_validation.md "Data problems found" items 1 to 42 (items 15 and 18 for
the interconnector values, with the table "Largest departures"; item 42 for the NDF and TSDF
mismatch: 18,825 rows and 314 issues only in NDF, 18,888 rows and 315 only in TSDF); report.md "Data
problems" items 1 to 10; "Days dropped from the bands"; "FOU2T14D usable output of the OTHER category
by month"; REMIT gap example computed from raw/REMIT (an NGET message with 57 revisions numbered
between 1 and 59). -->

## Discussion

**For anyone reading the notices as a signal about the margin, the data point to forecast inputs
that moved after noon on the day before, and the public data cannot separate lower declared
generation from scheduled exports.** On both December notice days, the margin forecasts fell, and
the forecast of transmission demand including exports rose, by more than on any nearest-temperature
comparison day, while the national demand forecast and the wind forecast moved little or in the
ordinary range. The indicated margin moves one-for-one with scheduled exports in the published
data, so the data are consistent with exports being scheduled after noon. Across comparison days,
the indicated margin's fall after allowing for exports stays larger than on most days, which leaves
room for lower declared generation and for other inputs, and the data neither show nor rule out
either. The reading would change if NESO's own record of the inputs and reasons for each reissue
were available.

**For anyone asking what outturn can explain, the answer is little about these notices.** Wind came
in 1.0 to 1.2 GW below its forecast on both mornings, which made the margin tighter after the
notices were issued, and the demand error was ordinary or small. Neither explains the
cancellations, and the data do not show what did. The study does not know the margin NESO saw,
because NESO's calculation and the instructions it issued are not public. The question belongs to
NESO's control room.

**For NESO, Elexon, and generators, the data are consistent with the notices doing what NESO says
they are for.** Each notice was cancelled or replaced before its period ended. The shortfall
stated for 18:00 to 21:00 on 8 December rose from 961 MW to 1,304 MW at the reissue before the
cancellation, so the margin did not recover steadily. We have no evidence of which market actions
produced the recovery.

## Limitations

- **One episode, two days.** Seven notices on 7 and 8 December and 13 in November are not enough to
  find a pattern, and each rank rests on 38 to 249 comparison days from one to three winters.
- **The comparison is ranks, not tests.** There are no confidence intervals, no correction for
  multiple comparisons, and the comparison days share their weather.
- **Hindsight.** The study chose the two days after the event. The exploratory analyses (the
  changes since noon and the flows) were chosen after the first results. The regression on net
  flow and the analyses of the indicated margin against scheduled exports are post hoc.
- **No cause.** NESO's reserve requirement and the full set of inputs to each shortfall are not
  public. The page cannot say which input drove a notice, and does not know whether NESO's
  calculation uses the de-rated margin that Elexon publishes.
- **The indicated margin follows scheduled exports.** The public data cannot separate lower
  declared generation from export scheduling. The maximum export limits of interconnector units may
  sit inside the sum that defines the indicated margin, and the data do not show whether they do.
  The sums built from the indicated margin (panel E of Figure 5) inherit this limit.
- **Wind measure.** Wind outturn is metered output after curtailment, and a negative wind error can
  be curtailment as well as a forecast miss. The wind miss is 1.0 to 1.2 GW depending on the label
  offset.
- **Temperature.** The temperature of 7 and 8 December is a forecast, not ERA5, and it differs
  between the two-day-ahead forecast (6.0 °C and 7.2 °C) and the one-day-ahead forecast (7.9 °C and
  8.2 °C). The difference between the two forecasts is about the size of the largest gap inside the
  nearest-40 set. Great Britain's temperature does not control continental weather, which also
  drives exports. *ERA5 re-run pending (15 December).*
- **Forecast vintage.** Each forecast is read at an exact cutoff, but the study cannot know which
  forecast NESO's control room saw.
- **Notice ends.** Ten of 20 notices lack a cancellation message of their own, and five of the ends
  are inferred.
- **REMIT.** Revisions are missing for 49 messages, so a REMIT value at a cutoff can be an older
  revision.
- **Flows are outturn.** Interconnector flows follow the notices and partly respond to them. The
  test of the emergency-assistance requests could not see a 500 MW drop on most groups, and an
  assistance request is a trade against a schedule that may be hidden in outturn.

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
comes from `report.md` and the results tables that `analyse.py` writes, and from `report_validation.md`
for the data checks; the HTML comments in this page's source name the table of each number. The page
fits no forecasting model, so no XGBoost or other settings apply, and no result was posted to a
leaderboard.

## Appendix: how we downloaded the data

**Every source is free and needs no key.** Each snippet fetches a small slice with the study's own
parameters and needs `httpx`. The Elexon API answers HTTP 200 with an empty list for data it has not
published yet, so wait a day before fetching the latest day. Attribute the data as the licences in
Table 2 say.

**Elexon BMRS Insights API.** The study sends `settlementDateFrom` and `settlementDateTo` for
`FUELHH` and for the interconnector path, and `publishDateTimeFrom` and `publishDateTimeTo` for
every other dataset, including `INDO`, `ITSDO`, and `AGWS`. A request for `AGWS` by settlement date
returns HTTP 400. `TSDF` and `MELNGC` take the extra parameter `boundary=N`.

```python
import httpx

API = "https://data.elexon.co.uk/bmrs/api/v1"

# Warnings, forecasts, margins, initial outturn, and AGWS are filtered by publish time.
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

# FUELHH and interconnector outturn are filtered by settlement date.
flows = httpx.get(
    f"{API}/generation/outturn/interconnectors",
    params={"settlementDateFrom": "2026-12-07", "settlementDateTo": "2026-12-07"},
    timeout=300,
).json()["data"]
```

The other datasets the study reads are `NDF`, `INDO`, `ITSDO`, `WINDFOR`, `AGWS`, `MELNGC`,
`LOLPDRM`, `FOU2T14D`, and `OCNMFD`, at `/datasets/<name>` with the publish-time parameters, and
`FUELHH` at `/datasets/FUELHH` with the settlement-date parameters. The maximum range per request is
1 day for `NDF`, `TSDF`, and `MELNGC`, 12 hours for `LOLPDRM`, and 7 days for `AGWS`, `FUELHH`,
`OCNMFD`, and the interconnector path, and the study pauses 0.3 seconds between requests.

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
11 points whose coordinates are in `CITIES` in `studies/neso_dec_2026_alerts/fetch_elexon.py`.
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
`chart_results.py`. `chart_results.py` draws the nine figures as SVG, optimises each with `npx
svgo@4 --multipass --precision=1 --final-newline`, and copies them to the docs folder.
