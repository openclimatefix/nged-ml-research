# Figure text for the NESO December 2026 supply-alerts study

This file holds every word that appears inside the eight figures, collected before any figure is
rendered. Every number a figure prints is read from `results/*.parquet`; none is typed in the chart
script. The numbers quoted in square brackets below are the current table values, given so that the
reviewer can check that each title says what the table says, and the script fills them in from the
tables.

Conventions that hold for every figure:

- Times are UTC, which equals UK local time on these dates.
- A "notice" is an Electricity Margin Notice. NESO (the National Energy System Operator) issued
  notices for 7 and 8 December 2026, warning that spare generation might fall short by the stated
  number of megawatts. The "notice cutoff" is the publication time of the last data NESO could have
  used before it issued the notice: 23:20 on 6 December for 7 December, and 21:15 on 7 December for 8
  December.
- ERA5 is the European Centre for Medium-Range Weather Forecasts' reconstruction of past weather. ONS
  is the Office for National Statistics.
- Bands: Figures 4 and 5 rank against the 40 nearest-temperature days from all three winters. Figure 6
  ranks against all comparison days since November 2025.
- Forecast and outturn lines in Figure 1 use green (forecast) and purple (outturn), so that orange and
  blue mean 7 and 8 December in every other figure.
- A forecast error is outturn minus forecast, so a positive error means demand or wind came out above
  the forecast, and a negative error means it came out below.
- "Comparison days" are the weekdays from November to February in the three winters 2023/24 to
  2025/26 and from 1 to 4 December 2026, minus public holidays, 24 December to 1 January, and every
  day with an Electricity Margin Notice. For levels (megawatts of wind, demand, or flow) the band is
  the winters from November 2025 only. "Nearest-temperature days" are the 40 comparison days closest
  in daily mean GB temperature.
- "Planned" means the contrast was written into the plan before any result existed. "Exploratory"
  means it was not. No figure applies a correction for making many comparisons.
- A figure never names an individual and never shows a time series of an NGED metered generator.
  Every series is a public Elexon (Balancing Mechanism Reporting Service) series, so calendar dates
  and megawatts may appear.
- Colour phrases: where a figure draws only solid lines, the subtitle colours each phrase to match its
  line. Where a mark is dashed, a dot, a band, or a bar, it also gets a legend entry whose glyph
  matches the mark.

## Data the scripts must save first

The saved tables do not yet hold everything the figures need. `analyse.py` needs to write four more
tables before `chart_results.py` can be written (no number would be typed by hand).

1. `timeline_hourly.parquet` for figure 1: hourly `start_time`, `wind_outturn_mw`, `windfor_mw` (the
   wind forecast as read at 12:00 on D-1), `indo_mw`, `ndf_mw` (read at 12:00 on D-1), for 6 to 9
   December. `hourly_d1` already builds the wind and demand series; the script only has to write
   them.
2. `ndf_issue_coverage.parquet` for figure 2: for each `NDF` issue in 5 to 8 December, `publish_time`,
   first and last `start_time`, and the number of half-hours of day D the issue holds, per day D.
3. `vintage_changes.parquet` for figure 3: for 7 and 8 December and for every comparison day, the value
   of each input read at 12:00 on D-1 and read at the notice cutoff (for comparison days, the
   equivalent clock time), so the change can be ranked.
4. `band_day_temperature.parquet` for figure 8: `day`, `temperature_c`, `is_nearest_40`, for every
   comparison day, plus the seven notice days from `notice_day_temperature.parquet`.

---

## Figure 1 (headline): the timeline

**What it plots.** Three stacked panels with a shared time axis from 00:00 on 6 December to 24:00 on 9
December. Panel A: horizontal bars, one per notice period, in rows (7 December 07:00 to 12:00; 8
December 07:00 to 12:00; 8 December 12:00 to 21:00, then 18:00 to 21:00), with the stated shortfall at
first issue and, as thinner bars, the later re-issued shortfalls. Panel B: GB wind, the day-ahead
forecast and the outturn, hourly. Panel C: national demand, the day-ahead forecast and the initial
outturn, half-hourly.

**Title.** Wind came in more than 1,000 MW below its forecast on both notice mornings, while the demand
error was within its usual range

**Subtitle (wrapped to the plot width).**

- Great Britain, 6 to 9 December 2026, times in UTC. The day-ahead forecasts are the versions
  published by 12:00 on the day before each day.
- Panels B and C: the <span in green>day-ahead forecast</span> and the <span in purple>measured
  outturn</span>. Wind error is outturn minus forecast, so a negative number means less wind than
  forecast.
- On the mornings of 7 and 8 December, wind was [1,232] and [1,179] megawatts below its forecast.
  That shortfall was larger than on [36] and [31] of the 40 comparison days nearest in temperature.
  Demand came in [575] megawatts above its forecast on 7 December and [107] below on 8 December,
  both within the usual range of the comparison days.

**Panel titles (left-aligned, above each panel).**

- A: Notice periods and the shortfall NESO stated (megawatts)
- B: Wind generation (megawatts)
- C: National demand (megawatts)

**Axis titles.** x: "Time (UTC), 6 to 9 December 2026" with ticks at 00:00 each day and 12:00,
labelled "Sun 6 Dec", "Mon 7 Dec", "Tue 8 Dec", "Wed 9 Dec". y, panel A: none (the row labels name
each notice period); bar length is time, and the stated shortfall prints at the right end of each bar
(for example "1,700 MW short"). y, panel B: "Wind generation (MW)". y, panel C: "National demand (MW)".

**Legend entries (key above the plot; each glyph matches its mark).**

- Thick bar: "Notice period, with the shortfall stated at first issue"
- Thin bar: "Later re-issue of the same notice, with its new shortfall"
- Solid green line: "Day-ahead forecast, as published by 12:00 on the day before"
- Solid purple line: "Measured outturn"
- Light grey vertical band across panels B and C: "Notice period" (a swatch of the same grey, the
  same opacity as the band)

**Annotations.** On panel A, the end of each bar is labelled with the time of cancellation (for
example "cancelled 10:50"). On panel B, a short label at the 7 December morning gap: "outturn [1,232
MW] below forecast, 07:00 to 12:00 mean". No annotation on panel C.

**Planned or exploratory.** The wind and demand error figures in the subtitle are planned contrasts (a)
and (b). The figure carries a small tag "planned contrasts (a) and (b)" under the subtitle.

---

## Figure 2: the data, and why the forecast cutoff is 12:00 on the day before

**What it plots.** One panel for the day-ahead national demand forecast (`NDF`). x: the time each issue
was published, 00:00 to 24:00 on D-1 (here D is 8 December, so 7 December). y: the number of the 48
half-hours of day D that the issue holds, drawn as a dot for each issue. A vertical rule marks 12:00.
A second small panel below repeats the same for 7 December (D-1 is 6 December).

**Title.** An early issue of the demand forecast holds only part of the next day, and the whole of the
next day is first available a little before 12:00

**Subtitle.**

- Each dot is one issue of NESO's day-ahead national demand forecast (the `NDF` series on Elexon's
  data portal), 6 and 7 December 2026, times in UTC. The height of the dot is how many of the 48
  half-hours of the next day that issue covers.
- Because an early issue covers only part of the next day, the study reads each half-hour from the
  latest issue published by 12:00 on the day before. The dashed line marks that cutoff. The same rule
  applies to the day-ahead wind forecast, the transmission demand forecast, and the indicated margin,
  and to every comparison day.

**Axis titles.** x: "Time the forecast issue was published (UTC), on the day before the day it
forecasts". y: "Half-hours of the forecast day that the issue holds (out of 48)".

**Legend entries.**

- Dot: "One issue of the demand forecast"
- Dashed vertical line: "12:00 cutoff for the day-ahead error comparisons (Figures 1 and 4)"

**Annotations.** Beside the first full-coverage dot: "first issue that holds all 48 half-hours:
[11:47] on the day before". The median coverage at 11:00 across comparison days ([10] of 48) is
printed under the cutoff line as "an 11:00 cutoff would have read a median of [10] of 48".

**Planned or exploratory.** Descriptive. The tag reads "data check, no contrast".

---

## Figure 3: forecast vintage, from 12:00 on the day before to the notice cutoff

**What it plots.** Four panels stacked, one per input: the national demand forecast, the wind forecast,
the de-rated margin, and transmission demand including exports. In each, x is the change in the input
(megawatts) between the version read at 12:00 on the day before and the version read at the notice's
cutoff. Grey dots (jittered vertically) show each comparison day's change. Two larger dots show 7
December (first notice, cutoff 23:20 on 6 December) and 8 December (cutoff 21:15 on 7 December).

**Title.** Between 12:00 on the day before and the notice cutoff, the demand forecast, wind forecast,
and margins changed by no more than they usually change over the same hours

(The script tests this on the absolute change against the comparison days. If the table does not
support it, the script uses a plain descriptive title: "How much each input changed between 12:00 on the day before and the
notice, against comparison days".)

**Subtitle.**

- Change in each input between its version at 12:00 on the day before and its version at the notice's
  cutoff, megawatts. A positive change means a higher value. For the margin, higher means more
  spare capacity, so a positive change loosens the margin. For demand, higher means a tighter
  margin. For wind, higher means a looser margin.
- The notice cutoff is the publication time of the last data NESO could have used before issuing the
  notice: 23:20 on 6 December for 7 December, and 21:15 on 7 December for 8 December.
- Dots in grey: the same hours on the comparison days. Dots in orange: 7 December. Dots in blue: 8
  December. Exploratory: no contrast was planned for the vintage change.

**Panel titles.**

- A: National demand forecast (day-ahead, megawatts)
- B: Wind forecast (megawatts)
- C: De-rated margin, the lowest value in the notice period (megawatts; higher means more spare
  capacity)
- D: Transmission demand including exports, pumping, and station load (megawatts)

**Axis titles.** x (shared): "Change from the 12:00 version to the version at the notice cutoff (MW)".
y: none (jittered dots; a faint label "comparison days" at left on panel A only).

**Legend entries.**

- Small grey dot: "One comparison day"
- Large orange dot: "7 December 2026"
- Large blue dot: "8 December 2026"

**Annotations.** A vertical rule at zero labelled "no change". Each large dot is labelled with its
rank, for example "larger than [X] of [M] days".

**Planned or exploratory.** Exploratory.

---

## Figure 4: demand and wind errors on the notice mornings against the comparison days (contrasts a to c)

**What it plots.** Three panels, one per quantity: demand forecast error, wind forecast error, and
wind outturn level, each for 07:00 to 12:00. Each panel draws the comparison days' values as a grey
distribution (dots stacked in a strip, with a band marking the middle 95%) and marks 7 December and 8
December as large dots. The panel uses the 40 nearest-temperature days for the band.

**Title.** On both notice mornings wind came in further below its forecast than on most of the 40
comparison days nearest in temperature ([36] and [31] of 40), while the demand error was within the
usual range

(Numbers filled from `n_above_near` and `M_near` for 7 and 8 December; the script tests the claim.)

**Subtitle.**

- Mean from 07:00 to 12:00 UTC on 7 and 8 December 2026, against the 40 comparison days nearest in
  daily mean temperature. Forecast error is outturn minus the forecast read at 12:00 on the day before,
  so a negative wind error means less wind than forecast.
- Wind outturn here is what the wind farms delivered, after any instruction to reduce output. The
  study cannot separate wind that was not blowing from wind that was held back, so a low outturn
  here is not proof of a weak wind.
- Planned: all three panels (contrasts a, b, and c).

**Panel titles.**

- A: Demand forecast error (megawatts; negative means demand below forecast)
- B: Wind forecast error (megawatts; negative means wind below forecast)
- C: Wind outturn (megawatts; lower means less wind generation)

**Axis titles.** x per panel as in the panel title. y: none.

**Legend entries.**

- Small grey dot: "One of the 40 nearest-temperature comparison days"
- Grey band: "Middle 95% of the 40 nearest-temperature days"
- Large orange dot: "7 December 2026"
- Large blue dot: "8 December 2026"
- Dashed vertical line: "Median of the 40 nearest-temperature days"

**Annotations.** Each large dot carries its rank in words: "a larger shortfall than on [36] of 40 days" for the wind error panel, and "larger than [N] of 40 days" or "smaller than [N] of 40 days" for the others.

**Planned or exploratory.** All three panels planned. The tag "planned contrasts (a), (b), and (c)" sits
under the subtitle.

---

## Figure 5: the inputs at issue time, ranked against the comparison days (contrast f)

**What it plots.** A rank chart. One row per input at each notice's cutoff, for the first notice of 7
December and the first notice of 8 December: national demand forecast, wind forecast, indicated
margin (`MELNGC`), de-rated margin (`LOLPDRM`), and the total of declared availability for
non-wind plant (`FOU2T14D`). x: the day's rank among the comparison days, as the share of the 40
nearest-temperature days that it is larger than, from 0 to 100 percent. A dot for each notice day
and a grey band for the middle of the range (10 to 90 percent, marked as the unremarkable zone).

**Title.** At the notice cutoffs the de-rated margin was lower than on all but [4] and [6] of the 40
comparison days, and the wind forecast lower than on all but [7] and [8]; the demand forecast was
near the middle

(The script fills the slots from the tables, tests each clause, and drops any clause the table does
not support.)

**Subtitle.**

- Each input is the latest value published on Elexon's data portal by the notice cutoff, averaged over the notice period
  (for the margins, the lowest value in the period), for 7 December (notice cutoff 23:20 on 6
  December) and 8 December (cutoff 21:15 on 7 December). The dot shows how many of the 40 comparison
  days nearest in temperature had a smaller value.
- A position near 0 percent means smaller than almost every comparison day. For the margins, smaller means less spare capacity, so a low position means a tighter margin.
  Planned: contrast (f).

**Axis titles.** x: "Share of the 40 nearest-temperature comparison days that the value exceeds
(percent)". y: none (row labels name the input).

**Row labels.** "National demand forecast (day-ahead)"; "Wind forecast"; "Indicated margin (lowest
half-hour)"; "De-rated margin (lowest half-hour)"; "Declared availability of non-wind plant".

**Legend entries.**

- Orange dot: "7 December 2026, at the cutoff of the first notice"
- Blue dot: "8 December 2026, at the cutoff of the first notice"
- Grey band: "Middle 80% of the comparison days' ranks (10 to 90 percent)"
- Dashed vertical line: "Median (50 percent)"

**Annotations.** The margin rows carry a right-hand note: "lower is a tighter margin". The wind row: "lower is a tighter margin".
The demand row: "higher is a tighter margin". The availability row: "lower is a tighter margin".

**Planned or exploratory.** Planned (contrast f). The tag "planned contrast (f)".

---

## Figure 6: the November notice days against 7 and 8 December (Part E)

**What it plots.** For five inputs (national demand forecast, wind forecast, de-rated margin, indicated
margin, and wind forecast error), seven dots per row: the five notice days of November (9, 24, 25, 26,
27) in grey with their dates, and 7 and 8 December in orange and blue. The dots are drawn on the
same percent-rank axis as figure 5, against the comparison days (levels band, with and without the
November notice days).

**Title.** The two December notice days differed from the November ones: November's notices came with a
low wind forecast on one day only, while both December mornings combined a low wind forecast with a
low de-rated margin

(The title is conditional on the table. The script checks it against `part_e.parquet` and falls back to
"Where 7 and 8 December sit among the six other notice days" if a clause does not hold. The
numbers in the table currently show 9 November with a very low wind forecast, and 24 November with a
high wind forecast.)

**Subtitle.**

- Each dot is the mean over that day's notice window, ranked against all 99 comparison days since
  November 2025 plus the November notice days other than the one ranked. The number of comparison days differs a little
  between inputs, because a day without a value is dropped from that input's band.
- Smaller means less (less wind, less margin, less demand). Exploratory, and with only five November
  days and two December days, a pattern here is a description and not a test.

**Axis titles.** x: "Share of comparison days that the value exceeds (percent)". y: none.

**Legend entries.**

- Grey dot, with the date written beside it: "A notice day in November 2026"
- Orange dot: "7 December 2026"
- Blue dot: "8 December 2026"
- Grey band: "Middle 80% of the comparison days" (one band for every row)

**Annotations.** Each November dot carries its day and month ("9 Nov"). Row ends carry the direction:
"lower is tighter" or "higher is tighter" as in figure 5.

**Planned or exploratory.** Exploratory (the comparison with the five November notice days is planned contrast (e)). Tag: "exploratory; only the November comparison is planned contrast (e)".

---

## Figure 7: interconnector steps by neighbouring system operator

**What it plots.** Two panels, one for each emergency-assistance window on 7 December (12:30 to 14:00,
17:00 to 18:00). In each, one row per neighbouring system operator (RTE, Elia, TenneT, Statnett,
Energinet, EirGrid, SONI) and one for all interconnectors together. x: the change in net flow, in
megawatts, over the window against the half-hour before it (positive means more import to GB). For
each row, a grey interval shows the middle 95% of the same change in the same clock window on the
comparison days, and a dot shows 7 December. A vertical reference band marks the 500 MW cut in net
import that the two requests describe (a leftward step of 400 to 600 MW).

**Title.** No single neighbouring system operator's flow dropped by about 500 MW in both windows, so the
public flow data do not identify who asked

(Conditional. Table: only Elia's flow in 17:00 to 18:00, at [-510] megawatts, matches in size, and
it ranks below [5] of [250] days; none matches in the other window; `satisfies_rule` is false for all
all 16 rows.)

**Subtitle.**

- On 7 December 2026 a neighbouring system operator asked NESO for emergency assistance, twice. Both
  requests, each for 500 MW, were published after they ended, and neither names the operator.
- Change in net flow over each window, in megawatts, with interconnectors grouped by the operator at
  the far end of each. A positive change means more power flowing into GB. A drop of 500 MW
  is the size of the two emergency-assistance requests that NESO published.
- Flows are the settled outturn for each interconnector and say what flowed, not why. Many flows
  change by hundreds of megawatts in an hour for ordinary market reasons, and some operators are two
  or more cables (RTE: IFA, IFA2, and ElecLink). The figure does not say which operator, if any,
  made a request. Exploratory.

**Axis titles.** x: "Change in net flow into GB over the window (MW; negative means less import)". y:
none (the row labels name each operator).

**Legend entries.**

- Dot in orange: "7 December 2026"
- Grey bar with end caps: "Middle 95% of the same window on the comparison days"
- Pale band: "Drop of 400 to 600 MW, the size of the published request"
- Dashed vertical line: "No change"

**Annotations.** Each dot carries its rank in words: "smaller than [245] of [250] days".

**Planned or exploratory.** Contrast (d) is planned, but its test (the grouped rule) is reported in the
text; the figure draws the data behind it. Tag: "planned contrast (d); the rule is in the table".

---

## Figure 8: how the comparison days were chosen, by temperature

**What it plots.** One strip of dots, one per comparison day, x: the daily mean GB temperature
(degrees Celsius). The 40 days nearest 7 December are drawn in a darker shade with an orange outline, and the 40
nearest 8 December in a darker shade with a blue outline; a day in both sets carries both outlines.
The seven notice days are marked as large dots (the five in November in grey, 7 December in orange,
8 December in blue). A second panel below plots the same days against date (x: date, y: mean
temperature) to show that the comparison days cover all three winters.

**Title.** The 40 comparison days nearest in temperature to 7 and 8 December are within [x] degrees
of them, so the comparison is between days of similar temperature

(The gap comes from `max_gap_c` in the rank tables.)

**Subtitle.**

- Daily mean temperature in Great Britain, population-weighted over one point per region (approximate
  weights from Office for National Statistics mid-2022 estimates), for the weekdays from November to February in the winters
  2023/24 to 2025/26 and 1 to 4 December 2026, without holidays, 24 December to 1 January, or any
  notice day.
- 7 and 8 December use the temperature forecast issued two days earlier, because the observed
  temperature (ERA5, the European Centre for Medium-Range Weather Forecasts' reconstruction of past weather) was not yet published. The forecast differs from ERA5 by [0.69] degrees (root
  mean square) on days with both. The other notice days use ERA5.

**Axis titles.** x (top panel): "Daily mean GB temperature (degrees Celsius)". x (bottom panel): "Date".
y (bottom panel): "Daily mean GB temperature (degrees Celsius)". y (top panel): none.

**Legend entries.**

- Small pale grey dot: "A comparison day"
- Small dark dot: "One of the 40 comparison days nearest in temperature to 7 December" (a second
  entry for 8 December, with the same glyph in the 8 December colour at a lighter shade)
- Large grey dot: "A notice day in November 2026"
- Large orange dot: "7 December 2026"
- Large blue dot: "8 December 2026"

**Annotations.** The nearest-days range is bracketed on the strip: "40 nearest to 7 December: [x] to [y]
degrees". The two December notice days carry the label "forecast, not observed".

**Planned or exploratory.** Descriptive. Tag: "method check, no contrast".
