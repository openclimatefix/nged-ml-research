# Part D plan, D6 and D7's satellite part: exploratory follow-ups run after D1b passed

Planner: Opus, working alone; no source file edited and no fit run. `$S` is the study data folder,
hours are UTC hour starts, "midday" is 10 to 14 UTC (`MIDDAY_HOURS`), errors are actual minus
forecast, and "Monday" and "Tuesday" are 7 and 8 December 2026.

## Status: post hoc and exploratory

**Both tests are post hoc.** `PLAN_part_d.md` made them conditional on D1b failing its tracking
rule. D1b passed (the shape tracks, the size does not), and the maintainer asked for the tests
afterwards. The page labels every result "exploratory, planned after the event; run after D1b passed
its tracking rule". The readings and the "closes the miss" rule below are fixed now, before any
result exists. As the original plan requires, D6 ranks no variant and D7 draws no inference.

## D6: four one-input swaps of Part A's revised specification, given measured weather

**Fixed:** the `observed` arm of Part A's `base` variant (version 4): `HeatingBaseModel` under
XGBoost, `BASE_FULL`'s eight calendar columns, the 35 leave-one-month-out folds (January 2024 to
November 2026, 7-day purge) and the `final` fold (trained before 1 December 2026), seeds 0 and 1,
the `primary` setting, `colsample_bytree` 1, and `cuda` throughout. Every variant has the base's 12
columns in the base's order. `HeatingBaseModel` reads position 0 as the hourly temperature and
position 2 as the 72-hour mean, so a variant that keeps those positions keeps the straight-line base.

| Variant | Replaces (position) | Definition |
|---|---|---|
| `heating_weighted` | `temperature`, `temperature_24h`, `temperature_72h` (0, 1, 2) | station temperature with region weights fitted per fold (below), same hour-mean and trailing means |
| `daily_max` | `temperature_24h` (1) | maximum of hourly `temperature` over the Paris day; null if fewer than 20 hours valid |
| `smoothed_12h` | `temperature_24h` (1) | trailing mean of the 12 hourly values before the hour (`_trailing_mean`, width 12, at least 9 values) |
| `clearness` | `radiation` (3) | measured over clear-sky radiation (below) |

**`heating_weighted` swaps the whole temperature family, because the input under test is the
weighting**; swapping position 0 alone would mix two weightings inside the straight-line base. Per
fold, on that fold's training days only (so the test month and its purge never enter its weights),
keep the normal winter weekdays and fit, per region, daily mean consumption = a + b·max(0, 15 − T) +
weekday effects. Consumption is `$S/hourly_demand_regional.parquet` divided hour by hour by the ratio
of the regional sum to ENTSO-E's load, as `d7_regions` does; T is the region's daily mean from
`read_region_temperature`. A region's weight is max(b, 0) over the sum of the 12. Pass the weights to
`build_demand_inputs.station_national` and `spliced_temperature_features`, so the series is built
exactly like `temperature_cw`. Print each fold's weights and day counts (Centre-Val de Loire's
consumption starts in 2025). The `consumption_weights` variant in `predictions_demand_a.parquet`,
whose fixed weights use every winter including the test months, is printed beside D6 as a labelled
reference, not refitted.

**`daily_max` uses hours after the forecast hour,** which Part A's question allows: the toy demand
model is given the measured weather of the whole day. The page says so.

**`clearness` uses pvlib's Ineichen–Perez clear-sky model, with `lookup_linke_turbidity` (monthly
climatology) and `lookup_altitude` at the 12 points of `fetch_data.REGIONS`.** Average the clear-sky
irradiance, computed every 5 minutes, over the hour before each label, to match SARAH-3's
hour-ending mean. National clearness is Σ w·GHI / Σ w·GHI_clear with `radiation`'s population
weights, and demand hour t reads label t + 1, as `radiation` does; clip to [0, 1.5]. **Night:** where
the national clear-sky mean is below 20 W/m², write −1.0, which one tree split separates from day; a
null would drop the row and a zero would read as heavy overcast. The helper is a new function in
`france_demand_shared.py`, shared with D7, checked on the five clearest winter middays of 2025
(national clearness 0.65 to 0.85 expected).

**Row set:** the refitted base and every variant use one mask, the base's `valid_rows` and every
swapped column non-null. Print what it drops; stop if it drops over 0.5% of the base's rows or any
hour of 7 or 8 December. The refitted base must reproduce the page's 1.77 GW (mean absolute midday
error, 144 ENTSO-E normal days) and 5.09 GW (Monday) to 0.01 GW, or the script stops:
`demand_inputs.parquet` (09:57, 11 December) is newer than `predictions_demand_a.parquet` (09:46).

**Outputs, for each variant beside the base:**

- Monday's and Tuesday's midday miss, raw and measured from the variant's own mean midday error on
  the 145 normal winter weekdays and on the 2026 normal days, with its percentile (as
  `own_error_table`), and its seed 0 and seed 1 values;
- the change in that miss against the base, and the change's percentile among the same change on
  the normal days;
- the mean absolute midday error on the 145 and 144-day scopes, its ratio to RTE's, and the paired
  difference from the base with its 95% interval from `iso_week_bootstrap` (ISO weeks, 2,000
  resamples, seed 20261210), as `gate_table` computes.

**Closes Monday's miss (fixed now):** Monday's miss measured from the variant's usual error falls
below the 95th percentile of its normal-day errors (the base: 98.6th). **Narrows:** that miss falls by
1 GW or more from the base's 4.34 GW. Neither is a significance test. Refit under the `sensitivity`
setting only a variant that closes or narrows, or whose interval is near the 5% line (a bound within
20% of the interval's width from zero), with the base beside it.

**Runtime:** run the `final` and `2025-12` folds, all five fits, both seeds, to scratch, measuring
time and peak memory (`/usr/bin/time -v`); the original plan guessed 1.5 GPU hours. Run the full set
only if 36 folds extrapolate under 2.5 GPU-process-hours; otherwise drop seed 1, and say so.

**Script:** `fit_demand_d6.py` imports from `fit_demand.py`, never calls `run_part_a` or any writer
there, and prints each variant's 12 column names into its report. Options: `--folds`,
`--analyse-only`, `--device`, and `--output-dir` (required). It raises if an output already exists,
and writes only new names: `predictions_demand_a_d6.parquet`, `table_demand_a_d6_event.csv`,
`table_demand_a_d6_normal_mae.csv`, `table_demand_a_d6_weights.csv`, `report_demand_part_a_d6.md`,
and `fig_demand_a_d6.svg` (rows: base and 4 variants; left, Monday's and Tuesday's miss from usual
error; right, the MAE difference from the base with its interval).

## D7's satellite part: regional midday cloud against regional unexplained demand

**Data:** `$S/inputs/weather/satellite_sarah3_<region>_*.parquet` (`shortwave_radiation`, hourly at
the 12 region points, 25 January 2024 to 9 December 2026), read with
`build_demand_inputs.read_region_chunks`. Per region and UTC date, midday clearness is Σ GHI / Σ
GHI_clear over labels 11 to 15 (demand hours 10 to 14), with the shared helper; a ratio of sums is
steadier at low sun than a mean of ratios.

**Anomaly:** Monday's midday clearness minus its mean over D7's baseline days (R1 from
`explain_demand_miss.build_row_sets`, with all five satellite hours), and Monday's percentile among
them.

**Residuals:** `residual_measured_driven_w_per_head`, `residual_forecast_driven_w_per_head`, and
`arpege_midday_anomaly_c`, read from `$S/table_explain_d7_regions.csv` without recomputation; assert
all 12 regions.

**Statistics, description only:** Spearman's ρ of the clearness anomaly with each residual and with
ARPEGE's anomaly, each with the interval tanh(atanh(ρ) ± 1.96·1.06/√9), called approximate on the
page (the 1.06 is the Fieller–Hartley–Pearson factor for Spearman's ρ), plus the 12
leave-one-region-out values.

**Reading (fixed now).** The measured-driven residual is the pairing read, because measured
temperature is already in its baseline; a negative ρ means cloudier regions had more unexplained
demand. The data support "the cloudiest regions had the most unexplained demand" only if ρ ≤ −0.5,
the approximate interval lies below zero, and all 12 leave-one-out values are negative; even then
the page says "consistent with". The data do not support it if ρ > −0.3, if the interval spans zero,
or if the sign rests on one region. Provence-Alpes-Côte d'Azur is the likeliest: its midday
satellite radiation was about 320 W/m² against 57 to 155 W/m² in the other regions. If |ρ| between
the clearness anomaly and ARPEGE's anomaly is 0.5 or more, the page says the regional cut cannot
separate cloud from the warm temperature forecast. The forecast-driven pairing is printed, not read.

**Script:** `explain_demand_d7_satellite.py` (`--data-dir`, `--output-dir`), leaving
`explain_demand_miss.py` and its 41-contrast guard untouched. Outputs:
`table_explain_d7_satellite.csv` (per region: Monday's clearness, baseline mean, anomaly,
percentile, baseline days, and the three D7 columns), `report_explain_d7_satellite.md`, and
`explain_d7_satellite.svg` (two panels of 12 labelled points: each residual per head against the
clearness anomaly). Under a minute of CPU.

## Page, reviews, and reproduction

**Page:** two subsections at the end of "Why demand ran so far above forecast", each with its
figure, bolded lead, and post hoc label. One Key findings bullet is added only if a variant closes
Monday's miss. **No existing number, table, figure, or sentence changes;** the "5.1 to 8.2 GW"
heading stays. Before merging, diff every number outside the new subsections against `main`.

**Reviews, in order:** (1) a fresh Opus code review of `fit_demand_d6.py`, the clear-sky helper, and
`explain_demand_d7_satellite.py`, triaged before any run, the timing run included; (2) the timing
run, then the full runs; (3) a fresh Opus scientific-validity review of the results and the draft
subsections, with every requested re-run done; (4) a first-stumble and `prose-review` pass on the
figure text before the first render; (5) the same two reviews of the new page text.

**Compute:** D6 is one GPU process on cores 16 to 23, stopped at 2.5 GPU-process-hours; D7 runs on
cores 8 to 15. Both use single-thread BLAS and MemoryMax at the measured peak plus 20%:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=studies/france_dec_2026_misses
systemd-run --user --scope -p MemoryMax=<peak+20%> -p MemorySwapMax=0 taskset -c 16-23 \
  uv run --no-sync python studies/france_dec_2026_misses/fit_demand_d6.py --device cuda --output-dir $S
systemd-run --user --scope -p MemoryMax=<peak+20%> -p MemorySwapMax=0 taskset -c 8-15 \
  uv run --no-sync python studies/france_dec_2026_misses/explain_demand_d7_satellite.py \
  --data-dir $S --output-dir $S
```

Both commands join the page's "Reproducing the figures" list after `explain_demand_miss.py`.
