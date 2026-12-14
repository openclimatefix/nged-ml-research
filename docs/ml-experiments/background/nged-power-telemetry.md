# NGED power telemetry

**The power readings are half-hourly telemetry from 32 time series in NGED's trial
area, and several of their properties change how an experiment must read them.** This page lists
the properties that have cost experiments time. The processing steps themselves are on the
[data-processing page](../data-processing.md), and the context of the network is on the [network
page](https://openclimatefix.github.io/nged-substation-forecast/background/network/).

## The series

- **There are 32 series that carry data.** They are 16 Primary substations, 6 solar farms, 3 wind
  farms, 2 grid supply points (GSPs), 2 bulk supply points (BSPs), and 3 other generators or storage
  units ([home page](../../index.md)) (disk).
- **The `TimeSeriesMetadata` table has 33 rows.** One row has no data. Count 32 series, and do not
  change 32 to 33 (disk).
- **"32" also counts something else on the network page.** The 41 connected hydro sites sit across
  "32 distinct primary substations" ([network
page](https://openclimatefix.github.io/nged-substation-forecast/background/network/)). That is a
count
  of Primaries across all four licence areas and has no link to the 32 trial series (docs).
- **The `time_series_type` column does not say what a generator is.** A type of "Other
  (Generation)" need not be solar, so do not assume a daylight profile (exp 182; one farm
  behind D8; provisional).
- **Label the generators "Solar farm A" to "Solar farm F" and similar outside the private data
  store.** `studies.anonymise` holds the labels. Substations may be named. The D codes (D1 to D22)
  that the write-ups use are anonymised labels of the demand-side series, defined in the
  [glossary](../glossary.md#d-codes) (code).

## Units

- **A series is metered in MW (signed active power) or in MVA (apparent power, never negative).**
  Read the unit from the `units` column. Eight of the 16 Primaries are metered only in MVA, so solar
  output behind one of them appears as demand in daylight (disk).
- **NGED reports 398 MVA-metered (non-directional) sites and 1,330 MW-metered (directional) sites in
  its whole network.** The 398 MVA sites are 23% of the 1,728 sites. Only the 1,330 MW sites report
  the sign of the flow, and the rows of the 398 MVA sites need the dark-row rule below. NGED gave
  both counts as rough numbers (NGED reply, November 2026; rough; provisional), and the counts cover
  the whole network, not only the Primaries.
- **Use an MVA Primary for demand only on dark rows.** The rule, its evidence, and the row counts
  are in the [data-processing page](../data-processing.md#decide-which-rows-are-demand) (exp 103; 8
  MVA Primaries; established).
- **A negative value at an MVA series is a fault between the meter and us**, not an export
  (`PowerTimeSeries` field description) (code).
- **NGED's history of series 28 (Bicker Fen 132kV, D1) has the wrong sign before 2026-11-25 08:30
  UTC, and the stored tables have carried the repair since their rebuild on 2026-12-03.** The
  convention, the fix, and the earlier results it affects are on [sign convention and flipped
  signs](sign-convention-and-flipped-signs.md) (exp 739; series 28; established).
- **No other series was found reversed, though three MW series cannot be tested** ([sign convention
  and flipped signs](sign-convention-and-flipped-signs.md#every-other-series)) (exp 739; every
  series to 2026-12-03; provisional).
- **GSPs and BSPs are not clean demand.** The BSPs sum the trial Primaries. The GSPs were judged
  "dominated by generation" on series 28's flipped sign, so that half needs re-checking
  ([data-processing page](../data-processing.md#decide-which-rows-are-demand); exp 103, computed on
  series 28's flipped sign; 2 GSPs, 2 BSPs; unchecked).

## Raw and cleaned tables

- **Two Delta tables hold the power: `data/NGED/power_time_series.delta` (raw) and
  `data/NGED/cleaned_power_time_series.delta` (cleaned).** The cleaned table holds every raw row
  plus a nullable `drop_reason` column that names the cleaning rule that flagged the row (code).
- **Read power through `studies.power.scan_power`.** `scan_power` keeps only the rows with a
  null `drop_reason`. A study must not name the raw table; a test enforces this (code).
- **Read the raw table only when the question is about availability.** The raw table is what NGED
  delivered, and it holds the rows that cleaning flags (exp 182; series 32 and 33; provisional).
- **One cleaning rule exists today: `substation_zero`.** It flags a reading of exactly 0 from a
  Primary, BSP, or GSP (`nged_data.cleaning`) (code).
- **`substation_zero` drops real zeros for a switched-out transformer.** Switching experiments
  that need those rows must treat the flagged rows as kept ([zero-reading
  entry](../data-processing.md#decide-which-rows-are-demand); exp 132; switching log, few events;
  provisional).
- **At the two grid supply points, `substation_zero` flags 855 half-hours of series 28 and 1 of
  series 27 from 2024-01-01 to 2025-09-18, and the cleaned table has no row at all for 21 whole
  days of series 28 from 2025-08-20.** The flags fall in 2025-01 (121), 2025-04 (92), 2025-08 (246),
  and 2025-09 (396), and the missing rows are 393 half-hours in 2025-08 and 441 in 2025-09, so the
  scored rows of 2025-08 and 2025-09 are 7,208 and 13,120. A count of dropped readings taken
  against the cleaned input prints 0 ([experiment
  760](../00760-gsp-extended-folds-arm-r-family/result.md)) (exp 760; series 28 and 27, 2024-01 to
  2025-09; provisional; series 27's missing rows not checked).
- **For `time_series_id` 32 and 33, the cleaned and raw tables hold identical rows** (exp 182,
  `e00182_check.py`; 2 series; provisional).

## Timestamps

- **The `time` column marks the end of the half-hour that the reading covers.** Do not shift it.
  Power timestamps show no 30-minute error on either side of NGED's fix of 2026-03-26 08:30 UTC
  ([data-processing page](../data-processing.md#timestamps-and-availability); exp 103; 6 metered
  solar farms, with the Primaries only weakly tested; provisional).
- **Before that instant, the ingest moves NGED's stamp 30 minutes earlier**
  (`PowerTimeSeries.correct_late_timestamps`). A study must not shift the stamp a second time
  (code).
- **Move a power stamp 30 minutes earlier before joining a half-hourly price, because the price stamp
  marks the start of the half-hour** (exp 697; one engine record of 44 days; provisional,
  [data processing](../data-processing.md#timestamps-and-availability)).
- **Join hourly power to a weather product that stamps the end of its hour on
  `(time - 1 µs).truncate("1h") + 1h`.** The evidence is on the
  [data-processing page](../data-processing.md#timestamps-and-availability) (exp 103; CAMS and 6
  metered solar farms; provisional).
- **Assume a power reading reaches the forecast 3.5 hours after the half-hour it covers.** No
  experiment has measured the delay on live telemetry (exp 87, 104, 106; assumption; provisional).

## Gaps, ramp-up, and regime changes

- **Count a series' history from its first unflagged row.** Only five Primaries hold long
  histories: D5, D10, and D11 from 2019-09, D14 from 2019-10, and D16 from 2020-12. The late
  starters begin between 2023 and 2025 (exp 103; 16 Primaries; established).
- **The start cuts and the fixed lockdown window are on the data-processing page.** See [trim the
  start of each series](../data-processing.md#trim-the-start-of-each-series) and [fixed
  windows](../data-processing.md#fixed-windows) (exp 6, 102, 103, 173; established).
- **Some series changed regime.** D8's weekday daytime demand fell from about 9 MW to about 3 MW
  between 2023-10 and 2025 (exp 103; D8; provisional).
- **A residual-only segmentation dates D8's break exactly but finds only about half of 10% steps.**
  At a penalty low enough to date the 2023-08-15 break it also finds 2 to 3 false regime changes per
  Primary-year, and a penalty that keeps false changes under 1 labels 42% of 14 to 60 day load
  shifts as states ([experiment
  295](../00295-regime-segmentation-part-b-persistent-regimes-without-labels/result.md); 14
  Primaries, injected steps; provisional).
- **D8's multi-day drops coincide with a gas-engine detector's running states.** The detector flags
  27 of the 28 drops that began after the engine left D8's reading, against about 1 in 5 comparable
  stretches. The link between the drops and the engine is not proved, because the drops and the
  detector both read D8's residual ([experiment
  291](../00291-d8-drops-engine-spells-load-shift/result.md); D8; provisional).
- **D8's engine shows as a rise in the reading when demand is below about 3 MVA.** D8's reading is
  apparent power and never negative, so it folds: from a level under 3 MVA, 626 of 627 merged steps
  of at least 1.5 MVA in 2023-09 to 2025-02 are rises, and from 8 to 10 MVA, 259 of 260 are falls
  ([experiment 694](../00694-gas-engine-state-tracker-part-1/result.md); D8; provisional).
- **A tracker that fits the engine's unit count and size from the reading alone finds three units
  at D8 and flags none at the other seven Primaries.** The tracker finds a 1 MW
  unit injected into other Primaries in only 13 of 44 segments ([experiment
  694](../00694-gas-engine-state-tracker-part-1/result.md); 8 Primaries, 44 injected segments;
  provisional).
- **Solar-farm outages are too rare to test an availability state.** Five of the six farms have at
  most 34 outage half-hours in the scored year, and the sixth has 165. An outage half-hour is a
  daylight half-hour with output under 5% of the physical power model's forecast (exp 301; 6 farms,
  one year; provisional). Stretches of zero readings that look like outages, which the cleaning rule
  does not flag, are described in the bullet on unflagged zero readings below.
- **About 3.0% of the six farms' scored daylight half-hours read exactly zero.** Count the zeros
  before reading coverage at the 0.01 quantile: in own history, 1.2% to 1.4% of actual values fall
  strictly below it (exp 321; 6 farms, scored year; provisional).
- **Unflagged readings of exactly zero in daylight make up 3% to 11% of the scored rows in every
  month up to 2026-03, and 0.04% to 0.9% from 2026-04 on.** The rows are those with the sun at
  least 5 degrees up. One farm holds 66% of the zero readings, and 27% of the zero readings fall in
  100 farm-days on which at least 80% of the daylight half-hours read zero. Those farm-days look
  like outages that the cleaning rule did not flag. Without the zero readings, the share of
  observations below the ENS-trained neural network's 5th percentile falls from 4.94% to 1.51%. The
  cause, and whether the drop in 2026-04 happened at the farm or in the data pipeline, are not
  known ([experiment 806](../00806-solar-a2-calibration-network/result.md); 6 farms; provisional).
- **A metered solar farm can climb to its rated output in stages over months.** One farm took eight
  months ([network
page](https://openclimatefix.github.io/nged-substation-forecast/background/network/#a-new-solar-farm-reaches-full-output-in-stages-over-months)).
  The metered farms miss 7.6% to 27.6% of their half-hours, so check coverage before comparing farms
  (exp 179; 6 farms, one year; provisional).
- **A flat top in a farm's output is not proof of clipping.** A pre-registered rule found AC
  clipping at 2 of 6 farms and a post hoc rule at 4 of 6, and an export cap or panel geometry
  makes the same shape (exp 179; 6 farms; provisional).
- **The farm series behind a disaggregated Primary can be almost absent.** For D8, one farm has one
  raw reading ever, so "missing" is the baseline (exp 182; D8; provisional).
- **A metered farm's `effective_capacity_mw` may itself be estimated from output.** Power over
  capacity near 1.0 is therefore not an independent level (exp 179, 183; 6 farms; provisional).
- **The causal engine tracker (which reads only data available at the time) finds about 65% of an
  injected engine's running half-hours.** At Primary D4, with a real gas engine's recorded output
  added to its reading, the half-hour F1 score (the harmonic mean of precision and recall) for "any
  unit running" is 0.785. Precision (the share of flagged half-hours that are running) is 0.998 and
  recall (the share of running half-hours found) is 0.647. The tracker flags 0.03% of D4's
  un-injected half-hours ([experiment 695](../00695-gas-engine-state-tracker-part-2-cleaned-target-and-climatology-add-back/result.md))
  (exp 695; one host Primary; provisional).

## Capacity

- **Scores are in points of capacity, where capacity is the 99th percentile of the absolute power
  over the series' whole observed history.** One point is 1% of that value. See the
  [glossary](../glossary.md#capacity-and-points-of-capacity) (code).
- **The capacity that the solar neural network's tables are scaled by (`new_mw`) is 2% to 12% above
  the stored effective capacity at every farm, on 96.9% of rows.** The neural network's median
  exceeded the stored capacity on 1,264 rows of one seed. Score in points of the stored capacity,
  and state which of the two capacities clips the quantiles ([experiment
  806](../00806-solar-a2-calibration-network/result.md); 6 farms; provisional).

Last checked against experiment 806.
