# Part D plan v2: why was France's demand so far above RTE's forecast on 7 December 2026?

Planner: Opus, working alone; no source file edited, no fit run. v2 accepts every finding of
`france_partD_plan_review_report.md` (M1–M9, S1–S9, its order section, and its addendum on
self-consumption scope with Route C) and takes the ENTSO-E timestamp windows from
`france_v4_fixes_rereview_report.md`. Errors are actual minus forecast; hours are UTC hour starts;
"midday" is 10 to 14 UTC (`MIDDAY_HOURS`); "excess" is an error minus its mean at the same hour on
the baseline days; `$S` is the study data folder.

## Status: all of Part D is exploratory and post hoc

**Every Part D test was chosen after Monday's numbers were seen.** The page labels Part D
"exploratory, planned after the event" in its heading and every caption. Part D studies one episode,
so the page may say a mechanism is *consistent with* the data and *would account for up to* so many
GW. It may not say a mechanism caused the miss, rank mechanisms as settled, or generalise beyond
cold, dull, anticyclonic winter days. **Part D's script computes 37 contrasts (listed in the
specification). No p-values are given, and an interval that excludes zero is a hint, not a
finding.** RTE's load-forecast method and weather inputs are not public: where a result depends on
them, the page asks RTE's forecasting team, collegially (plan item 22). ARPEGE is named only as one
weather model, never as RTE's input.

## Preliminary numbers (scratch checks by the planner and the reviewer; the script must reproduce them)

1. **Monday's excess began after the red Tempo day began and lasted after dark.** Against 2026
   normal winter weekdays: about +0.3 GW before 05 UTC; +0.07 GW at 05 UTC, when the red Tempo day
   began; growth from 06 UTC; +7.0 to +7.6 GW from 12 to 15 UTC; +3.2 to +5.4 GW from 17 to 22 UTC;
   −0.15 GW at 23 UTC (Paris midnight, where Tuesday's day-ahead forecast begins). Evening (17–21)
   share of the midday excess: about 0.70. Tuesday: +2.9 to +4.1 GW at 11–14 UTC, +1.8 to +2.6 GW in
   the evening. Saturday's and Sunday's midday excess against the *weekday* baseline was +2.2 and
   +2.6 GW, so the miss may have begun at the weekend; a weekend baseline is needed.
2. **The temperature forecast was unusually warm against its own usual bias.** At midday on normal
   winter weekdays every weather model reads 1 to 2 °C colder than the population-weighted stations.
   On Monday ARPEGE `d1` was +0.36 °C, an anomaly of +2.44 °C, above all 146 normal days; IFS +1.45
   °C (97th percentile); ICON-EU +0.57 °C (86th). ARPEGE's hourly anomaly is +0.1 to +0.3 °C
   overnight, rises from 08 UTC, peaks at +2.6 to +3.1 °C from 12 to 14 UTC, and fades by 19 UTC,
   the shape of the load excess. `d2` is as warm or warmer. At 0.72 GW/°C (cross-day slope,
   attenuated) that is 1.8 GW; at Part A's 1.4 to 1.8 GW/°C, 3.4 to 4.4 GW.
3. **Embedded (self-consumed) solar is about a tenth of the midday miss.** Route A (regression):
   −0.45 GW per GW over 238 weekdays of 2024–2026 (−0.49, −0.25, −0.65 by year), −0.28 with ARPEGE's
   temperature error as control, so +0.5 to +1.3 GW on Monday's −3.08 GW solar error. Route B (scope
   gap, within month): 0.00 to 0.19 GW per GW, about 0.1 to 0.6 GW. Route C (RTE's capacities): 0.4
   to 0.7 GW.
4. **RTE's same-day forecast (issue time not recorded) missed Monday's midday by +1.5 GW.**
5. **Raw RTE midday error by midday temperature, normal winter weekdays:** 0 to 3 °C +0.46 GW (SD
   2.52, 8 days, all red Tempo days); 7 to 10 °C −1.00 (1.44, 58); 10 to 13 °C −1.11 (1.49, 51).
6. **The weekend's error did not foretell Monday's:** correlation of Monday's midday error with
   Sunday's over 34 winter Mondays, 7 December excluded, is 0.00.

## ENTSO-E timestamp windows (from the re-review; the script hard-codes them)

`entsoe_check.corrected_generation` is not used: its fixes are pending and it misses the 2023
windows.

| Series | Window (UTC days) | Treatment in Part D |
|---|---|---|
| Measured load | Aug–Oct 2023; 1 Feb – 31 Mar 2024 | 2023 outside every row set; 2024 moved by `build_demand_inputs.read_entsoe_load` (sensitivity: dropped) |
| Measured solar | ~1 h late, 25 Aug 2023 (fully 15 Sep 2023) – 1 Apr 2024 | daylight-window tests keep; hourly tests drop |
| Solar day-ahead forecast | ~0.5 h late, 2023 – 3 Jul 2025 | not correctable; daylight-window tests keep; hourly tests drop |
| Solar day-ahead forecast | 1 h late, 4 Jul 2025 – 8 Jan 2026 | hourly tests move it 1 h earlier (sensitivity: dropped) |
| Wind forecasts | uncorrected | not used in Part D |

**The daylight window makes the solar tests immune to the shifts.** In November to February, solar
output is zero outside 06 to 18 UTC, so a series up to one hour late keeps its whole daily energy
inside the 06–18 window. Route A's primary fit uses 06–18 UTC daily means of both load and solar
error; its midday and hourly fits use only the hourly-clean days.

## Tests (first batch: one script, no ML fit)

### D1. Hour-by-hour shape of the excess, 5 to 8 December (headline)

Hourly excess against normal winter weekdays (all years; 2026-only as sensitivity), and for 5 and 6
December against normal winter Saturdays and Sundays. Windows: night (00–04), daylight (09–15),
evening (17–21). Each window's percentile among baseline days. Same for RTE's same-day forecast
(`j_gw`), worded as "issue time not recorded". Steps at 05, 21, 22→23 UTC; across normal days,
regress the 22→23 step on that day's midday excess (S3). **Reading, by shape, not one ratio:**
embedded solar predicts zero after dark; a daytime temperature-forecast error with thermal inertia
predicts a tail decaying through the evening; an all-day cause predicts a flat excess. Tuesday's
day-ahead forecast was probably issued on Monday morning, before most of Monday's miss, so Tuesday
cannot show whether RTE's forecast learned.

### D1b. The temperature forecast against its own usual bias, hour by hour (headline)

For ARPEGE, IFS, ICON-EU (`d1` and `d2`, from 2024) and AROME (`d1`, from November 2025): forecast
minus measured temperature minus that model's mean at the same hour on normal winter weekdays, 5 to
8 December; population-weighted, and heating-weighted (`_cw`) as sensitivity. Percentile of the
midday anomaly among all normal days and among D3's analogues. Translate to GW two ways: (i) per
hour, the slope of RTE's hourly excess on the anomaly across normal days; (ii) Part A's
thermosensitivity, read from `table_demand_a_slopes.csv` (v4 when it lands, 1.4 to 1.8 GW/°C until
then, labelled). Repeat with an exponentially smoothed anomaly, time constant 6 h (fixed now), to
test whether thermal inertia carries the daytime anomaly into the evening. **Tracking rule, fixed
now:** the implied curve "tracks" the excess if, over 08 to 18 UTC, their correlation is at least
0.8 and the excess lies inside the implied band (i)–(ii) in at least 7 of the 11 hours. **Reading:**
tracking makes Monday's miss *consistent with* the day-ahead temperature forecasts having missed the
fog's suppression of the daytime temperature rise. Which temperature forecast RTE used becomes the
first question for RTE. **Tension to report:** Part A, given measured temperature, still missed by 4
to 5 GW; D5 sets the two side by side hour by hour.

### D2. Embedded (self-consumed) solar: three routes

- **Route A, regression (lighting and embedded solar together):** daily 06–18 UTC mean of RTE's load
  error on RTE's solar error, with year and day-of-week effects; fitted without a control, with
  ARPEGE's bias-adjusted `d1` temperature error, and with IFS's (separate fits; `d2` as
  sensitivity). Secondary: midday and per-hour (09–15) slopes on the hourly-clean set. No Tempo
  control (collinear with cold). One page sentence on the common cause: a too-sunny weather forecast
  drives both RTE's solar and temperature forecasts.
- **Route B, scope gap:** `cons-def − ENTSO-E load` on eCO2mix metered solar, 08–15 UTC, month ×
  hour effects, January 2024 to August 2026 (the consolidated archive's end). The pooled slope is an
  artefact of month-to-month level changes and is not reported. Route B measures how RTE's
  *modelled* estimate of self-consumption inside `cons-def` scales with solar; the page says so.
- **Route C, RTE's capacities:** self-consumption capacity over grid-metered capacity (5.4 / 25.0 GW
  ≈ 0.22, from RTE's Bilan électrique 2025) and the energy ratio (0.12 / 0.88 ≈ 0.14), times
  Monday's ENTSO-E solar shortfall, midday and per hour. Assumes self-consumed PV fell short in
  proportion to capacity; roof orientation and region could break that.
- **Not observable:** Monday's own scope gap (`cons-def` ends 31 August 2026; real-time ≈ ENTSO-E).
- **Reading:** Routes B and C bound embedded solar at about 0.4 to 0.7 GW, roughly a tenth of the
  midday excess. Route A above that bound is lighting or residual confounding, and Route A cannot
  say which; Route A minus Route C is shown as description, never as a bound. Page wording:
  "self-consumed solar output that did not arrive would account for up to about 0.7 GW of Monday's
  5.4 GW midday miss, if RTE's forecast assumed the sunny day its solar forecast assumed."

### D3. Analogue days for RTE's error

Features per day: midday station temperature, daily temperature range, midday SARAH-3 radiation,
`temperature_72h` at 12 UTC, and D1b's ARPEGE midday anomaly, each standardised. Primary: Monday's
and Tuesday's rank of RTE's midday excess among the 10 nearest normal days. Sensitivity: the
thresholded set (midday ≤ 5 °C, radiation below the winter median; about 5 days). 2024 has null
radiation and drops out.

### D4. Tempo, revised (colour by date from `fetch_extra.fetch_tempo_calendar`, never `max()` of the hourly column)

All cold analogues are red, so red-versus-white on analogues is impossible. Instead: (a) excess
steps at 05 UTC (red day starts), 21 UTC (red peak ends), and 23 UTC (forecast day ends) on Monday,
Tuesday, and all past red weekdays; (b) red versus white midday excess where both occur, midday 4 to
8 °C; (c) 26 and 30 November 2026 (red; +0.71 and +0.05 GW; brighter), reported as anecdote.
**Reading:** excess that ignores the Tempo boundaries argues against an undelivered red-day response
as the main driver.

### D7 (first-batch part). Regional cut of the temperature anomaly

For each of the 12 regions: Monday's midday consumption residual from two linear baselines fitted on
that region's normal winter weekdays 2024–2026 (consumption on temperature, 72-hour mean, and day of
week), one driven by measured regional station temperature and one by ARPEGE `d1` regional
temperature (bias-adjusted). Set each residual per head against the region's ARPEGE midday anomaly.
**Reading:** the M5 story predicts that the forecast-driven residual follows the anomaly and the
measured-driven residual is small and flat. Spearman correlations are description only (12 regions,
no interval). First check the regional series for a basis step at 1 September 2026 (consolidated to
real-time).

## Later and conditional tests (not in the script)

- **D5, after the v4 Part A run:** Part A v4's measured-weather residual on Monday, Tuesday, and
  D3's analogues, *hour by hour* and at midday, beside D1 and D1b.
- **D6 (four Part A v4 variants: heating-weighted temperature, daily maximum, 12 h smoothed
  temperature, clearness index; about 1.5 GPU hours) and D7's satellite-cloud comparison:** run only
  if D1b's implied curve fails the tracking rule. D6 concerns the toy model given *measured* weather
  and cannot speak to RTE's forecast-temperature input.
- **Dropped:** wind chill and humidity (no wind in the station history; 35% of humidity null),
  working from home in fog, any ranking of D6 variants, inference from the 12-region correlations.
- **Downloads:** none now. Later: eCO2mix consolidated December 2026, when published, to see whether
  Monday's real-time value is revised; station wind (about 5 GB) only if D6 runs.

## Specification: `studies/france_dec_2026_misses/explain_demand_miss.py`

**Run:** `uv run python studies/france_dec_2026_misses/explain_demand_miss.py --data-dir $S
--output-dir <folder>`; CPU, `OMP_NUM_THREADS=1`; under a minute of compute. Opus code review and a
second round after fixes before the full run (plan item 21).

**Inputs (all on disk):**

- `$S/demand_inputs.parquet`: `demand_gw` (ENTSO-E, Feb–Mar 2024 corrected), `rte_da_gw`,
  `demand_cons_def_gw`, `temperature`, `temperature_72h`, `radiation` (SARAH-3), `temperature_cw`,
  `d1__/d2__{meteofrance_arpege_europe, ecmwf_ifs025, icon_eu}__temperature[_cw]`,
  `d1__meteofrance_arome_france__temperature`, `normal_winter_weekday`, `day_of_week`, `holiday`.
- `$S/national_demand_hourly.parquet`: `j_gw` (RTE same-day), `solar_national_gw` (eCO2mix metered).
- `$S/inputs/entsoe/GUI_WIND_SOLAR_GENERATION_FORECAST_SOLAR_*.csv` via
  `entsoe_check.read_generation` (raw), with the window table above applied by the script's own
  constants.
- `$S/inputs/tempo_calendar.json` via `fetch_extra.fetch_tempo_calendar`.
- `$S/hourly_demand_regional.parquet`; `$S/inputs/station_temperature_history.parquet` (by `region`,
  with `weight`); `$S/inputs/weather/meteofrance_arpege_europe_*` region-point files (`d1`
  temperature).
- `$S/table_demand_a_slopes.csv` (thermosensitivity; v4 when present).
- Helpers: `france_demand_shared.iso_week_bootstrap`, `missing_rte_load_days`,
  `missing_rte_solar_days`, `MIDDAY_HOURS`, `BOOTSTRAP_SEED`, `N_RESAMPLES`.

**Row sets (each printed with its day count and dropped dates):**

- R1 baseline: `normal_winter_weekday`, 2024-01-01 to 2026-12-04, minus `missing_rte_load_days`
  (about 163 days); R1-2026 as sensitivity (about 41). R1w: normal winter Saturdays and Sundays
  (same rules, no holiday), for 5 and 6 December only.
- R2 solar daylight set: R1 minus `missing_rte_solar_days`; 06–18 UTC quantities; drops-all-windows
  sensitivity.
- R3 solar hourly-clean set: R2 minus days in the measured-solar and half-hour forecast windows,
  with the 4 Jul 2025 – 8 Jan 2026 forecast moved 1 h earlier (sensitivity: those days dropped).
- R4 analogue pool: R1 days with non-null radiation (2025–2026).
- R5 red weekdays: calendar-red weekdays 2024–2026 except 5–8 December 2026.
- R6 regional: R1 days, per region, with every hour present.
- Event days 5 to 8 December 2026 are scored only, never in a baseline or fit; 6 December stays out
  of R1 as before.

**Interval method:** ISO-week block bootstrap of R1 (or R2, R3), 2,000 resamples, `BOOTSTRAP_SEED`,
refitting each slope per resample; implied GW = Monday's quantity × each resample's slope, 2.5 and
97.5 percentiles. A single-day quantity gets its percentile among the baseline days, not an
interval. Part A's thermosensitivity enters as a bracket (low and high slope), not an interval. The
number of ISO-week blocks is printed. Regional correlations get no interval.

**Contrasts (37):**

- D1 (10): Monday and Tuesday × three windows (6); Saturday and Sunday midday against R1w (2); the
  22→23 step slope across R1 (1); same-day forecast midday excess on Monday (1).
- D1b (11): midday anomaly percentile for ARPEGE, IFS, ICON-EU at `d1` and `d2`, and AROME `d1` (7);
  implied midday GW by method (i) and (ii) for the headline model ARPEGE `d1` (2); smoothed-anomaly
  evening GW (1); the tracking rule's verdict (1).
- D2 (8): Route A slope and implied GW without control, with ARPEGE, with IFS (3), `d2` controls
  (2); Route B (1); Route C capacity and energy ratios (2).
- D3 (2): 10-nearest rank; thresholded-set rank.
- D4 (4): steps at 05, 21, and 23 UTC against R5 (3); red versus white at 4–8 °C (1).
- D7 (2): Spearman of each residual against the ARPEGE anomaly.
- Headline contrasts, named now: D1's evening shape, D1b's tracking verdict, D2's Route C GW.

**Outputs** (to `--output-dir`): `report_explain_demand.md` (every table, the window table with days
dropped, row-set counts, and one sentence per contrast saying which way it points);
`table_explain_d1_hourly.csv`, `table_explain_d1_windows.csv`, `table_explain_d1_steps.csv`,
`table_explain_d1b_anomaly_hourly.csv`, `table_explain_d1b_midday.csv`, `table_explain_d1b_gw.csv`,
`table_explain_d2_routes.csv`, `table_explain_d2_hourly.csv`, `table_explain_d3_analogues.csv`,
`table_explain_d4_tempo.csv`, `table_explain_d7_regions.csv`, `table_explain_rowsets.csv`.

**Figures** (SVG through `svgo`, PNG preview; OCF theme; each caption says "exploratory, planned
after the event"; descriptive titles, no causal verbs):

1. `explain_hourly_excess.svg`: "Monday's extra demand built through the day and lasted after dark".
   RTE's day-ahead and same-day excess, 5 to 8 December, normal-day band in grey; solar shortfall in
   a panel beneath.
2. `explain_temperature_anomaly.svg`: hourly excess beside the GW implied by ARPEGE's and IFS's
   bias-adjusted anomaly, with a band for the thermosensitivity range.
3. `explain_solar_scatter.svg`: "On dull winter weekdays RTE's forecast tends to fall short; Monday
   was the dullest and furthest short". Route A scatter with Monday and Tuesday labelled; controlled
   slope and Route C bound in the caption.
4. `explain_analogues.svg`: RTE's midday excess on the 10 nearest analogue days, Monday and Tuesday
   marked.
