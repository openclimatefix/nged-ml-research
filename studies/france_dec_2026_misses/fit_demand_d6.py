r"""Fit and score D6 of the France December 2026 study: four one-input swaps of Part A's base model.

D6 is exploratory and post hoc: it was planned after the event and run after D1b passed its tracking
rule (`PLAN_part_d6_d7.md`). Every variant is Part A's `base` model (version 4: a linear
heating-degree base under XGBoost, `BASE_FULL`'s eight calendar columns, 35 leave-one-month-out
folds with a 7-day purge, and a final fit on every hour before 1 December 2026), given measured
weather. Each variant replaces one input and keeps the base's 12 columns in the base's order. D6
ranks no variant.

- `heating_weighted` replaces `temperature`, `temperature_24h`, and `temperature_72h` (positions 0,
  1, and 2) with station temperature built from region weights that are fitted on each fold's
  training days. The 12-region basis ratio needs all 12 regions, so the weight fit uses only the
  days from 31 December 2024 on (`WEIGHT_FIT_FIRST_DAY`). Folds 2024-01 to 2024-11 therefore get
  the final fit's weights. Fold 2024-12 does not, because its 7-day purge removes 2 to 7 January
  2025 from its training days. The first Paris day that any weight fit reads is computed from the
  rows, and the report prints it with each fold's day counts.
- `daily_max` replaces `temperature_24h` (position 1) with the day's maximum hourly temperature
  (Paris day, at least 20 valid hours).
- `smoothed_12h` replaces `temperature_24h` (position 1) with the trailing mean of the 12 hours
  before the hour.
- `clearness` replaces `radiation` (position 3) with measured over clear-sky radiation, `-1.0` at
  night.

Run with the study's folder on `PYTHONPATH`, `DATA_PATH_INTERNAL` and the `NGED_S3_BUCKET_*`
dummies set, and single-thread BLAS:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=studies/france_dec_2026_misses
uv run --no-sync python studies/france_dec_2026_misses/fit_demand_d6.py \
  --device cuda --output-dir "$S"
```

Options: `--output-dir` (required), `--folds` (fold names, `final` for the fit before December
2026), `--seeds`, `--setting primary|sensitivity`, `--variants`, `--analyse-only` (rebuild the
tables, the report, and the figure from the saved predictions), `--timing-run` (folds `final` and
`2025-12`, every variant, both seeds, with the fit time and peak memory printed and a 36-fold
extrapolation), `--smoke-analysis` (run `analyse` and `figure` on the predictions that a partial run
left in a scratch `--output-dir`, without the reproduction checks that need all 36 folds), and
`--device cuda|cpu`. A run of any fold subset, a timing run, and a smoke analysis each refuse the
study's folder as `--output-dir`, and so does a subset of `--variants` under `primary`.

The script never calls Part A's writers and raises, before any fit, if one of its own outputs
exists: `predictions_demand_a_d6.parquet`, `table_demand_a_d6_event.csv`,
`table_demand_a_d6_normal_mae.csv`, `table_demand_a_d6_weights.csv`, `report_demand_part_a_d6.md`,
and `fig_demand_a_d6.svg` with its PNG preview. A refit under the `sensitivity` setting adds
`_sensitivity` to every name.

After each fold, the script writes all the fold's variants and seeds to
`<output-dir>/d6_checkpoints/<fold>.parquet`, with a JSON file beside it that holds the variants,
the seeds, the setting, the device, the SHA-256 of this script, the resolved inputs path, the
modification times of `demand_inputs.parquet`, `hourly_demand_regional.parquet`, and the station and
satellite files, and the fold's training and test row counts. A rerun loads the folds whose
checkpoint matches and fits the rest, and raises if a checkpoint's JSON differs from the run's, or
if the loaded predictions hold another fold, other variants or seeds, or the wrong row count.
The checkpoint folder is not one of the outputs that make a run refuse.

Reproduction guard: the refit base must match the stored Part A base
(`predictions_demand_a.parquet`, same setting, same seeds) within 0.01 GW, on Monday's midday error
after the `final` fold and again on Monday's error and the mean absolute error on the 144 ENTSO-E
days in the analysis. The stored
two-seed primary values must also round to the page's 1.77 GW and 5.09 GW, and the scopes must hold
145 and 144 days.
"""

import argparse
import hashlib
import json
import resource
import textwrap
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Final, Literal, NamedTuple

import altair as alt
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from build_demand_inputs import (
    _trailing_mean,
    day_structure,
    hour_grid,
    national_series,
    region_analysis_and_satellite,
    region_weights,
    selftest,
    spliced_temperature_features,
    station_national,
)
from explain_demand_miss import read_region_temperature, save_figure
from fetch_data import REGIONS
from fit_demand import (
    ALL_NORMAL_SCOPE,
    FIRST_EVENT_MONTH,
    MIN_TEST_HOURS,
    MIN_TRAIN_ROWS,
    NORMAL_2026_SCOPE,
    PART_A_VARIANTS,
    PURGE_DAYS,
    bias_reference_sets,
    daily_midday,
    fit_regressor,
    gate_table,
    month_starts,
    next_month,
    own_error_table,
    part_a_arms,
    part_a_columns,
    prepare_frame,
    seed_average,
    truth_frame,
    valid_rows,
    wide_predictions,
)
from france_clear_sky import clearness_index, region_clear_sky
from france_demand_shared import (
    EVENT_DATES,
    HEATING_THRESHOLD_C,
    INPUTS_DIR,
    MIDDAY_HOURS,
    SEEDS,
    SETTINGS,
    STUDY_DIR,
    iso_week_bootstrap,
    iso_week_key,
    markdown_table,
    percentile_among,
    read_demand_inputs,
)
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import INPUTS_FOLDER, WEATHER_FOLDER

SettingNameType = Literal["primary", "sensitivity"]

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------

D6_VARIANTS: Final[tuple[str, ...]] = (
    "base",
    "heating_weighted",
    "daily_max",
    "smoothed_12h",
    "clearness",
)
"""The base and the four swaps, in the order of the figure's rows."""
POSITION_SWAPS: Final[dict[str, dict[int, str]]] = {
    "base": {},
    "heating_weighted": {
        0: "temperature_hw",
        1: "temperature_24h_hw",
        2: "temperature_72h_hw",
    },
    "daily_max": {1: "temperature_daily_max"},
    "smoothed_12h": {1: "temperature_12h"},
    "clearness": {3: "clearness"},
}
"""Per variant, the feature positions that it replaces and the new column's name. Positions 0 and 2
are the temperature and its 72-hour mean, which `HeatingBaseModel` reads, so every variant but
`heating_weighted` keeps the base's straight-line base."""
N_COLUMNS: Final[int] = 12
STATIC_COLUMNS: Final[tuple[str, ...]] = ("temperature_daily_max", "temperature_12h", "clearness")
"""The swapped columns that do not depend on the fold."""
VARIANT_LABELS: Final[dict[str, str]] = {
    "base": "Base",
    "heating_weighted": "Fitted region weights",
    "daily_max": "Daily maximum",
    "smoothed_12h": "12-hour mean",
    "clearness": "Clearness",
}
FIGURE_ROW_LABELS: Final[dict[str, str]] = {**VARIANT_LABELS, "base": "Base (unchanged model)"}
"""The row labels of the figure. `VARIANT_LABELS` feeds the event table, which keeps "Base"."""
REFERENCE_VARIANT: Final[str] = "consumption_weights"
REFERENCE_LABEL: Final[str] = "Reference: fixed consumption weights, every winter"
REFERENCE_PREDICTIONS_NAME: Final[str] = "predictions_demand_a.parquet"
BASE_MAE_REFERENCE_GW: Final[float] = 1.77
"""The page's mean absolute midday error of the base on the 144 ENTSO-E normal days."""
PAGE_DIGITS: Final[int] = 2
"""The decimal places of the page's values."""
PAGE_N_DAYS_ALL: Final[int] = 145
"""The normal winter weekdays that the page scores."""
PAGE_N_DAYS_ENTSOE: Final[int] = 144
"""The normal winter weekdays with ENTSO-E data that the page scores."""
BASE_MONDAY_REFERENCE_GW: Final[float] = 5.09
"""The page's raw midday error of the base on Monday 7 December."""
REPRODUCTION_TOLERANCE_GW: Final[float] = 0.01
BASE_MISS_REFERENCE_GW: Final[float] = 4.34
"""The page's Monday miss of the base, measured from its own mean error on the normal days."""
NARROWS_GW: Final[float] = 1.0
CLOSES_PERCENTILE: Final[float] = 95.0
NEAR_LINE_FRACTION: Final[float] = 0.2
MAX_DROPPED_SHARE: Final[float] = 0.005
MIN_DAILY_MAX_HOURS: Final[int] = 20
SMOOTH_CHECK_FROM_HOUR: Final[int] = 168
"""The reproduction check starts after the first week of the grid. The builder fills the first
days' trailing means from readings that its hourly `temperature` column leaves empty."""
SMOOTH_WIDTH: Final[int] = 12
SMOOTH_MIN_COUNT: Final[int] = 9
MIN_REGION_DAYS: Final[int] = 30
"""The fewest training days that a region's heating slope may be fitted on."""
MIN_DAY_HOURS: Final[int] = 20
"""A day's regional mean needs this many hourly values."""
CLEAR_SKY_CHECK_DAYS: Final[int] = 5
CLEAR_SKY_PLAN_RANGE: Final[tuple[float, float]] = (0.65, 0.85)
"""The range that the plan expected for the clearest winter middays. The script reports whether the
median falls inside it, and stops only outside `CLEAR_SKY_STOP_RANGE`."""
CLEAR_SKY_STOP_RANGE: Final[tuple[float, float]] = (0.5, 1.15)
"""A median clearness outside this range on the clearest winter middays means the clear-sky model,
the units, or the label convention is wrong."""
TIMING_FOLDS: Final[tuple[str, ...]] = ("2026-12", "2025-12")
"""The folds of the timing run: `final` and a December fold."""
TIMING_BUDGET_HOURS: Final[float] = 2.5
SCOPES_MAE: Final[tuple[str, ...]] = (ALL_NORMAL_SCOPE, "ENTSO-E days", "2026 ENTSO-E days")
FIGURE_MAE_SCOPE: Final[str] = "ENTSO-E days"
WEIGHT_FIT_FIRST_DAY: Final[date] = date(2024, 12, 31)
"""The first day that the region-weight fit reads. The 12-region basis ratio needs all 12 regions,
and the hourly regional demand holds all 12 only from 23:00 UTC on this day."""
CHECKPOINT_FOLDER_STEM: Final[str] = "d6_checkpoints"
FINAL_ALIAS: Final[str] = "final"
FINAL_FOLD: Final[str] = "2026-12"
"""The name of the fit trained on every hour before 1 December 2026, as Part A names it."""

# ---------------------------------------------------------------------------------------------
# Figure text and style
# ---------------------------------------------------------------------------------------------

FIGURE_NAME: Final[str] = "fig_demand_a_d6"
MONDAY_LABEL: Final[str] = "Monday 7 December"
TUESDAY_LABEL: Final[str] = "Tuesday 8 December"
P95_LABEL: Final[str] = "95th percentile of normal weekdays"
ZERO_LEFT_LABEL: Final[str] = "Model's usual midday error (zero)"
DIFFERENCE_LABEL: Final[str] = "Mean difference from base"
INTERVAL_LABEL: Final[str] = "95% interval (weeks resampled)"
ZERO_RIGHT_LABEL: Final[str] = "Same error as the base (zero)"
LEFT_AXIS_TITLE: Final[list[str]] = [
    "Midday miss: demand above forecast,",
    "beyond the model's usual error (GW;",
    "further right is a bigger miss)",
]
RIGHT_AXIS_TITLE: Final[list[str]] = [
    "Mean absolute midday error",
    "minus the base's (GW;",
    "negative is better)",
]
FIGURE_TITLES: Final[dict[str, str]] = {
    "primary": (
        "None of four one-input changes to the toy demand model brought Monday's midday miss "
        "inside its normal range"
    ),
    "sensitivity": (
        "Monday's and Tuesday's midday miss of the toy demand model and of fitted region weights, "
        "under the alternative hyperparameters"
    ),
}
SUBTITLE_HYPERPARAMETERS: Final[dict[str, str]] = {
    "primary": "the page's primary hyperparameters",
    "sensitivity": "the alternative (sensitivity) hyperparameters",
}
FIGURE_SUBTITLE: Final[str] = (
    'France, demand models trained on measured weather, using {hyperparameters}. "Base" is the '
    "unchanged model, which uses population-weighted station temperature. {other_rows} Left: the "
    "midday error (hours starting 10:00 to 14:00 UTC) of Monday 7 and Tuesday 8 December 2026, "
    "minus the model's mean midday error on the 145 normal winter weekdays. Right: the mean "
    "absolute midday error on the 144 normal winter weekdays with ENTSO-E data, minus the base "
    "model's. Exploratory, planned after the event."
)
OTHER_ROWS_CLAUSES: Final[dict[str, str]] = {
    "primary": (
        "Each other row changes one input: fitted region weights replace the population weights, "
        "the day's maximum or the 12-hour mean replaces the 24-hour mean, and satellite sunlight "
        "divided by cloudless-sky sunlight replaces satellite sunlight."
    ),
    "sensitivity": "The other row replaces the population weights with fitted region weights.",
}
TITLE_LINE_CHARS: Final[int] = 100
SUBTITLE_LINE_CHARS: Final[int] = 125
LEFT_PLOT_PX: Final[int] = 250
RIGHT_PLOT_PX: Final[int] = 170
ROW_PX: Final[int] = 34
LEGEND_ROW_PX: Final[int] = 16
LEGEND_PAD_PX: Final[int] = 14
TITLE_OFFSET_PX: Final[int] = 8
LABEL_LIMIT_PX: Final[int] = 160
MONDAY_OFFSET: Final[float] = -0.14
TUESDAY_OFFSET: Final[float] = 0.14
DOT_SIZE: Final[int] = 110
TICK_SIZE: Final[int] = 26
CAP_SIZE: Final[int] = 9
GREY: Final[str] = "#8C8C8C"
INTERVAL_SYMBOL: Final[str] = "M-1,0H1M-1,-0.5V0.5M1,-0.5V0.5"
VERTICAL_RULE_SYMBOL: Final[str] = "M0,-1L0,1"
"""A legend glyph for a vertical rule."""
TICK_SYMBOL: Final[str] = "M-0.05,-1L0.05,-1L0.05,1L-0.05,1Z"


class Fold(NamedTuple):
    """One fold: its name, its stage, and the dates it tests and trains on."""

    name: str
    stage: str
    test_start: date
    test_end: date
    train_low: date
    train_high: date


class FoldPlan(NamedTuple):
    """A fold with its data and the weights that `heating_weighted` fitted for it."""

    fold: Fold
    train: pl.DataFrame
    test: pl.DataFrame
    weights: dict[str, float]
    slopes: dict[str, float]
    days: dict[str, int]
    first_weight_day: date
    dropped_share: float
    dropped_rows: int
    base_valid_rows: int


def variant_columns(*, name: str) -> tuple[str, ...]:
    """Return a variant's 12 feature columns: the base's, with the swapped positions replaced.

    Args:
        name: One of `D6_VARIANTS`.

    Returns:
        The column names, in the base's order.

    Raises:
        RuntimeError: If the variant does not have 12 distinct columns.
    """
    observed = part_a_arms()[0]
    base = list(part_a_columns(arm=observed, variant=PART_A_VARIANTS["base"]))
    for position, column in POSITION_SWAPS[name].items():
        base[position] = column
    if len(base) != N_COLUMNS or len(set(base)) != N_COLUMNS:
        raise RuntimeError(f"Variant {name} has columns {base}, not {N_COLUMNS} distinct ones")
    return tuple(base)


def swapped_columns() -> tuple[str, ...]:
    """Return every column that a variant adds to the base's, in a fixed order."""
    return tuple(column for name in D6_VARIANTS for column in POSITION_SWAPS[name].values())


def union_columns() -> tuple[str, ...]:
    """Return the columns that the one row mask needs: the base's and every swapped column."""
    names = [*variant_columns(name="base"), *swapped_columns()]
    return tuple(dict.fromkeys(names))


def output_names(*, setting: SettingNameType) -> dict[str, str]:
    """Return the file name of each output, with `_sensitivity` added under that setting."""
    suffix = "_sensitivity" if setting == "sensitivity" else ""
    return {
        "predictions": f"predictions_demand_a_d6{suffix}.parquet",
        "event": f"table_demand_a_d6_event{suffix}.csv",
        "normal_mae": f"table_demand_a_d6_normal_mae{suffix}.csv",
        "weights": f"table_demand_a_d6_weights{suffix}.csv",
        "report": f"report_demand_part_a_d6{suffix}.md",
        "figure_svg": f"{FIGURE_NAME}{suffix}.svg",
        "figure_png": f"{FIGURE_NAME}{suffix}.png",
    }


def checkpoint_dir(*, output_dir: Path, setting: SettingNameType) -> Path:
    """Return the folder of the per-fold checkpoints of one setting."""
    suffix = "_sensitivity" if setting == "sensitivity" else ""
    return output_dir / f"{CHECKPOINT_FOLDER_STEM}{suffix}"


# ---------------------------------------------------------------------------------------------
# Inputs that the swaps need
# ---------------------------------------------------------------------------------------------


def check_grid(*, frame: pl.DataFrame) -> None:
    """Raise unless the frame is one row per UTC hour of the builder's grid, in order."""
    if not frame["time"].equals(hour_grid().alias("time")):
        raise RuntimeError("demand_inputs.parquet is not the builder's hourly grid")


def clearness_column(*, frame: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Return the national clearness of each demand hour, and the lines that check it.

    National clearness is the sum of population-weighted measured radiation over the sum of
    population-weighted clear-sky radiation at the 12 region points. Demand hour `t` reads label
    `t + 1`, as `radiation` does. It is `NIGHT_CLEARNESS` where the national clear-sky mean is
    below `NIGHT_CLEAR_SKY_W_M2` and NaN where the measured radiation is missing.

    Args:
        frame: The prepared hourly frame.

    Returns:
        The clearness array and the report lines of the checks (the measured series equals the
        frame's `radiation`; the five clearest winter middays of 2025).

    Raises:
        RuntimeError: If the measured national radiation differs from the frame's `radiation`, or
            the median clearness of the five clearest winter middays is outside the expected range.
    """
    n = frame.height
    weights = region_weights()["pop"]
    _, satellite = region_analysis_and_satellite()
    labels = hour_grid().alias("time") + timedelta(hours=1)
    clear = region_clear_sky(labels=labels)
    measured = national_series(
        long=satellite, value="radiation", weights=weights, label_shift_hours=1
    )[:n]
    clear_national = national_series(
        long=clear, value="clear_sky_w_m2", weights=weights, label_shift_hours=1
    )[:n]
    both = np.isfinite(measured) & frame["radiation"].is_not_null().to_numpy()
    difference = float(np.max(np.abs(measured[both] - frame["radiation"].to_numpy()[both])))
    if difference > 1e-6 or both.sum() == 0:
        raise RuntimeError(
            f"National radiation rebuilt from the satellite files differs from the frame's "
            f"`radiation` by {difference} W/m2 on {int(both.sum())} hours"
        )
    values = clearness_index(measured=measured, clear_sky=clear_national)
    lines = [
        (
            f"The national radiation rebuilt from the satellite files equals the frame's "
            f"`radiation` "
            f"(largest difference {difference:.2e} W/m2 over {int(both.sum())} hours)."
        ),
        "",
    ]
    check = (
        frame.with_columns(
            radiation_rebuilt=pl.Series(measured).fill_nan(None),
            clear_sky=pl.Series(clear_national),
            clearness=pl.Series(values).fill_nan(None),
        )
        .filter(
            (pl.col("paris_date").dt.year() == 2025)
            & pl.col("paris_date").dt.month().is_in([12, 1, 2])
            & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
            & pl.col("radiation_rebuilt").is_not_null()
        )
        .group_by("paris_date")
        .agg(
            pl.len().alias("hours"),
            pl.col("radiation_rebuilt").mean().alias("mean_radiation_w_m2"),
            pl.col("clear_sky").mean().alias("mean_clear_sky_w_m2"),
            pl.col("clearness").mean().alias("mean_clearness"),
        )
        .filter(pl.col("hours") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
        .sort("mean_radiation_w_m2", descending=True)
        .head(CLEAR_SKY_CHECK_DAYS)
    )
    median = float(check["mean_clearness"].median())  # ty: ignore[invalid-argument-type]
    inside_plan = CLEAR_SKY_PLAN_RANGE[0] <= median <= CLEAR_SKY_PLAN_RANGE[1]
    lines += [
        (
            f"Clear-sky check: the {CLEAR_SKY_CHECK_DAYS} winter middays (December to February) of "
            "2025 with the most measured radiation, hours starting 10:00 to 14:00 UTC. The plan "
            f"expected national clearness between {CLEAR_SKY_PLAN_RANGE[0]} and "
            f"{CLEAR_SKY_PLAN_RANGE[1]}; the median is {median:.3f}, "
            f"{'inside' if inside_plan else 'outside'} that range."
        ),
        "",
        markdown_table(frame=check.sort("paris_date"), digits=3),
        "",
    ]
    if not CLEAR_SKY_STOP_RANGE[0] <= median <= CLEAR_SKY_STOP_RANGE[1]:
        raise RuntimeError(
            f"Median clearness of the {CLEAR_SKY_CHECK_DAYS} clearest winter middays of 2025 is "
            f"{median:.3f}, outside {CLEAR_SKY_STOP_RANGE}:\n{check}"
        )
    return values, lines


def daily_max_column(*, frame: pl.DataFrame) -> pl.Series:
    """Return each Paris day's maximum hourly `temperature`, null on a day with too few hours."""
    valid = pl.col("temperature").is_not_null() & pl.col("temperature").is_not_nan()
    return frame.select(
        pl.when(valid.sum().over("paris_date") >= MIN_DAILY_MAX_HOURS)
        .then(pl.col("temperature").filter(valid).max().over("paris_date"))
        .otherwise(None)
        .alias("temperature_daily_max")
    )["temperature_daily_max"]


def smoothed_column(*, frame: pl.DataFrame) -> tuple[pl.Series, str]:
    """Return the trailing mean of the 12 hourly temperatures before each hour, and a check line.

    The same routine with the 24-hour width reproduces the frame's `temperature_24h`, which the
    returned line reports.

    Args:
        frame: The prepared hourly frame, one row per hour of the grid.

    Returns:
        The series (null where fewer than `SMOOTH_MIN_COUNT` of the 12 values are valid) and the
        report line.

    Raises:
        RuntimeError: If the 24-hour version of the routine differs from `temperature_24h`.
    """
    hourly = frame["temperature"].to_numpy()
    positions = np.arange(frame.height)

    def trailing(*, width: int, min_count: int) -> np.ndarray:
        out = np.full(frame.height, np.nan)
        out[width:] = _trailing_mean(
            hourly=hourly, positions=positions[width:], width=width, min_count=min_count
        )
        return out

    reproduced = trailing(width=24, min_count=18)
    existing = frame["temperature_24h"].to_numpy()
    both = np.isfinite(reproduced) & np.isfinite(existing)
    both[:SMOOTH_CHECK_FROM_HOUR] = False
    difference = float(np.max(np.abs(reproduced[both] - existing[both])))
    if difference > 1e-6:
        raise RuntimeError(
            f"The trailing-mean routine differs from temperature_24h by {difference}"
        )
    smoothed = trailing(width=SMOOTH_WIDTH, min_count=SMOOTH_MIN_COUNT)
    line = (
        "The trailing-mean routine at width 24 reproduces `temperature_24h` from the first week on "
        "(largest difference "
        f"{difference:.2e} C over {int(both.sum())} hours)."
    )
    return pl.Series("temperature_12h", smoothed).fill_nan(None), line


def add_static_columns(*, frame: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Add `temperature_daily_max`, `temperature_12h`, and `clearness`, with their check lines."""
    clearness, lines = clearness_column(frame=frame)
    smoothed, smooth_line = smoothed_column(frame=frame)
    return (
        frame.with_columns(
            daily_max_column(frame=frame),
            smoothed,
            pl.Series("clearness", clearness).fill_nan(None),
        ),
        [*lines, smooth_line, ""],
    )


class RegionalDaily(NamedTuple):
    """The regional daily series that the weight fit reads."""

    table: pl.DataFrame
    """Columns `region`, `paris_date`, `consumption_mw`, `temperature_c`, `weekday`, and
    `normal_winter_weekday`."""


def regional_daily(*, frame: pl.DataFrame) -> RegionalDaily:
    """Build each region's daily mean consumption and daily mean measured temperature.

    Consumption is `hourly_demand_regional.parquet` divided hour by hour by the ratio of the
    regional sum to ENTSO-E's load, as `explain_demand_miss.d7_regions` does, so the 1 September
    2026 basis step cancels. Temperature is the weighted mean of the region's stations. A day's
    value needs `MIN_DAY_HOURS` hours.

    Args:
        frame: The prepared hourly frame, with `demand_gw` and `paris_date`.

    Returns:
        The daily table of the 12 regions.
    """
    regional = pl.read_parquet(STUDY_DIR / "hourly_demand_regional.parquet")
    basis = (
        regional.group_by("time")
        .agg(pl.col("consommation").sum().alias("regions_mw"), pl.len().alias("n_regions"))
        .filter(pl.col("n_regions") == len(REGIONS))
        .join(frame.select("time", "demand_gw"), on="time", how="inner")
        .select("time", basis_ratio=pl.col("regions_mw") / 1000.0 / pl.col("demand_gw"))
    )
    days = frame.select("time", "paris_date")
    consumption = (
        regional.join(basis, on="time", how="inner")
        .join(days, on="time", how="inner")
        .group_by("region", "paris_date")
        .agg(
            (pl.col("consommation") / pl.col("basis_ratio")).mean().alias("consumption_mw"),
            pl.len().alias("n_consumption_hours"),
        )
        .filter(pl.col("n_consumption_hours") >= MIN_DAY_HOURS)
    )
    stations, _ = read_region_temperature(data_dir=STUDY_DIR)
    temperature = (
        stations.join(days, on="time", how="inner")
        .group_by("region", "paris_date")
        .agg(
            pl.col("temperature").mean().alias("temperature_c"),
            pl.len().alias("n_temperature_hours"),
        )
        .filter(pl.col("n_temperature_hours") >= MIN_DAY_HOURS)
    )
    flags = frame.group_by("paris_date").agg(
        pl.col("day_of_week").first().alias("weekday"),
        pl.col("normal_winter_weekday").first(),
    )
    table = (
        consumption.join(temperature, on=["region", "paris_date"], how="inner")
        .join(flags, on="paris_date", how="inner")
        .select(
            "region",
            "paris_date",
            "consumption_mw",
            "temperature_c",
            "weekday",
            "normal_winter_weekday",
        )
    )
    return RegionalDaily(table=table)


def fit_region_weights(
    *, daily: RegionalDaily, training_days: list[date], fold: Fold
) -> tuple[dict[str, float], dict[str, float], dict[str, int], date]:
    """Fit each region's heating slope on a fold's training days, and turn the slopes into weights.

    For each region, daily mean consumption is regressed on a constant,
    `max(0, 15 - temperature)`, and the weekday effects (Tuesday to Friday), on the normal winter
    weekdays among `training_days` that fall on or after `WEIGHT_FIT_FIRST_DAY`, the first day with
    all 12 regions in the basis ratio. A region's weight is its slope, floored at zero, over the sum
    of the 12 floored slopes.

    Args:
        daily: The regional daily table.
        training_days: The fold's training days, as `training_rows` of Part A defines them.
        fold: The fold, for the test-month and purge check.

    Returns:
        The weights, the slopes (MW per degree Celsius of heating degree), and the day counts, each
        keyed by region code, and the first Paris day that any region's fit reads.

    Raises:
        RuntimeError: If a day outside the training days enters the fit, if a region has fewer than
            `MIN_REGION_DAYS` days, or if every slope is zero or negative.
    """
    rows = daily.table.filter(
        pl.col("paris_date").is_in(training_days)
        & (pl.col("paris_date") >= WEIGHT_FIT_FIRST_DAY)
        & pl.col("normal_winter_weekday")
    ).drop_nulls(["consumption_mw", "temperature_c"])
    used = set(rows["paris_date"].to_list())
    if not used <= set(training_days):
        raise RuntimeError(f"Fold {fold.name}: a day outside the training days enters the weights")
    if fold.stage == "lomo":
        purge = timedelta(days=PURGE_DAYS)
        banned = [
            day
            for day in used
            if fold.test_start - purge <= day < fold.test_end + purge or day >= FIRST_EVENT_MONTH
        ]
    else:
        banned = [day for day in used if day >= FIRST_EVENT_MONTH]
    if banned:
        raise RuntimeError(
            f"Fold {fold.name}: test-month or purge days enter the weight fit: {sorted(banned)[:5]}"
        )
    slopes: dict[str, float] = {}
    counts: dict[str, int] = {}
    for code in REGIONS:
        region = rows.filter(pl.col("region") == code)
        if region.height < MIN_REGION_DAYS:
            raise RuntimeError(
                f"Fold {fold.name}: region {code} has {region.height} training days, "
                f"fewer than {MIN_REGION_DAYS}"
            )
        weekday = region["weekday"].to_numpy()
        design = np.column_stack(
            [
                np.ones(region.height),
                np.maximum(0.0, HEATING_THRESHOLD_C - region["temperature_c"].to_numpy()),
                *[(weekday == day).astype(float) for day in range(2, 6)],
            ]
        )
        coefficients = np.linalg.lstsq(design, region["consumption_mw"].to_numpy(), rcond=None)[0]
        slopes[code] = float(coefficients[1])
        counts[code] = region.height
    floored = {code: max(slope, 0.0) for code, slope in slopes.items()}
    total = sum(floored.values())
    if total <= 0.0:
        raise RuntimeError(f"Fold {fold.name}: every region's heating slope is zero or negative")
    first_day = min(rows["paris_date"].to_list())
    return {code: value / total for code, value in floored.items()}, slopes, counts, first_day


def hw_columns(*, weights: dict[str, float], frame: pl.DataFrame) -> list[pl.Series]:
    """Build the three `heating_weighted` temperature series, as `temperature_cw` is built.

    Args:
        weights: Region weights that sum to 1.
        frame: The prepared hourly frame.

    Returns:
        `temperature_hw`, `temperature_24h_hw`, and `temperature_72h_hw`.
    """
    day_rows, _, dates = day_structure(frame=frame)
    station = station_national(weights=weights)
    features = spliced_temperature_features(
        analysis=station,
        forecast=station,
        day_rows=day_rows,
        issue_indices=[frame.height + 1] * len(dates),
    )
    names = POSITION_SWAPS["heating_weighted"]
    return [
        pl.Series(names[position], features[source]).fill_nan(None)
        for position, source in enumerate(("temperature", "temperature_24h", "temperature_72h"))
    ]


def check_weight_machinery(*, frame: pl.DataFrame) -> str:
    """Raise unless `hw_columns` with population weights reproduces the frame's `temperature`."""
    series = hw_columns(weights=region_weights()["pop"], frame=frame)
    rebuilt = series[0].to_numpy()
    existing = frame["temperature"].to_numpy()
    both = np.isfinite(rebuilt) & np.isfinite(existing)
    difference = float(np.max(np.abs(rebuilt[both] - existing[both])))
    if difference > 1e-6 or both.sum() == 0:
        raise RuntimeError(f"Station series with population weights differs by {difference} C")
    return (
        "The station series built with population weights equals the frame's `temperature` "
        f"(largest difference {difference:.2e} C over {int(both.sum())} hours)."
    )


# ---------------------------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------------------------


def all_folds() -> list[Fold]:
    """Return Part A's 35 leave-one-month-out folds and the final fit, the final fit first."""
    folds = [Fold(FINAL_FOLD, "final", FIRST_EVENT_MONTH, date(2027, 1, 1), date.min, date.max)]
    for month in month_starts(first=date(2024, 1, 1), last=date(2026, 11, 1)):
        end = next_month(month=month)
        folds.append(
            Fold(
                f"{month:%Y-%m}",
                "lomo",
                month,
                end,
                month - timedelta(days=PURGE_DAYS),
                end + timedelta(days=PURGE_DAYS),
            )
        )
    return folds


def fold_rows(*, fold: Fold, dates: pl.Series) -> tuple[pl.Series, pl.Series]:
    """Return a fold's test mask and training mask over the frame's `paris_date` values."""
    test = (dates >= fold.test_start) & (dates < fold.test_end)
    if fold.stage == "final":
        return test, dates < FIRST_EVENT_MONTH
    training = (dates < FIRST_EVENT_MONTH) & ((dates < fold.train_low) | (dates >= fold.train_high))
    return test, training


def plan_folds(
    *, frame: pl.DataFrame, folds: list[Fold], daily: RegionalDaily
) -> tuple[list[FoldPlan], list[str]]:
    """Build every fold's training and test rows, weights, and dropped-row counts before any fit.

    The one row mask of a fold is the base's `valid_rows` and every swapped column non-null, so the
    base and the four variants fit and score the same rows. The function stops if the mask drops
    more than `MAX_DROPPED_SHARE` of the base's valid rows in a fold or any hour of the event days.

    Args:
        frame: The prepared frame with the static swapped columns.
        folds: The folds to plan.
        daily: The regional daily table.

    Returns:
        The plans, and the report lines that print the dropped rows.

    Raises:
        RuntimeError: If the mask drops too many rows or an event-day hour.
    """
    base_columns = variant_columns(name="base")
    mask_columns = union_columns()
    dates = frame["paris_date"]
    plans: list[FoldPlan] = []
    lines = [
        "| fold | base valid rows | dropped by the swaps | share | training rows | test rows |"
    ]
    lines.append("|---|---|---|---|---|---|")
    for fold in folds:
        test_rows, training_rows = fold_rows(fold=fold, dates=dates)
        training_days = sorted(frame.filter(training_rows)["paris_date"].unique().to_list())
        weights, slopes, counts, first_weight_day = fit_region_weights(
            daily=daily, training_days=training_days, fold=fold
        )
        fold_frame = frame.with_columns(*hw_columns(weights=weights, frame=frame))
        base_valid = valid_rows(frame=fold_frame, columns=base_columns)
        mask = valid_rows(frame=fold_frame, columns=mask_columns)
        lost = base_valid & ~mask
        event_lost = fold_frame.filter(lost).filter(pl.col("paris_date").is_in(list(EVENT_DATES)))
        n_base = int(base_valid.sum())
        share = int(lost.sum()) / max(n_base, 1)
        if event_lost.height:
            raise RuntimeError(
                f"Fold {fold.name}: the swaps drop event-day hours {event_lost['time'].to_list()}"
            )
        if share > MAX_DROPPED_SHARE:
            raise RuntimeError(
                f"Fold {fold.name}: the swaps drop {share:.2%} of the base's rows, over "
                f"{MAX_DROPPED_SHARE:.1%}"
            )
        train = fold_frame.filter(training_rows & mask)
        test = fold_frame.filter(test_rows & mask)
        lines.append(
            f"| {fold.name} | {n_base} | {int(lost.sum())} | {share:.3%} | {train.height} | "
            f"{test.height} |"
        )
        plans.append(
            FoldPlan(
                fold=fold,
                train=train,
                test=test,
                weights=weights,
                slopes=slopes,
                days=counts,
                first_weight_day=first_weight_day,
                dropped_share=share,
                dropped_rows=int(lost.sum()),
                base_valid_rows=n_base,
            )
        )
    return plans, lines


# ---------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------


def event_midday_error(*, predictions: pl.DataFrame, test: pl.DataFrame, day: date) -> float:
    """Return a day's mean midday error, actual minus the seed-averaged prediction.

    Args:
        predictions: Predictions with `time`, `seed`, `pred_gw`, and `actual_gw`.
        test: The fold's test rows, with `time` and `paris_date`.
        day: The Paris day.

    Returns:
        The mean error over the hours starting 10 to 14 UTC.

    Raises:
        RuntimeError: If the day lacks any of the five midday hours.
    """
    rows = (
        predictions.group_by("time")
        .agg(pl.col("pred_gw").mean(), pl.col("actual_gw").first())
        .join(test.select("time", "paris_date"), on="time", how="inner")
        .filter(pl.col("paris_date") == day)
        .filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
    )
    if rows.height != MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1:
        raise RuntimeError(f"{day} has {rows.height} midday hours in the predictions")
    return float((rows["actual_gw"] - rows["pred_gw"]).mean())  # ty: ignore[invalid-argument-type]


class Reference(NamedTuple):
    """The base's values that a refit must reproduce, from one stored or refitted wide table."""

    monday_gw: float
    """Monday's midday error on the normal-day scope, actual minus forecast."""
    mae_gw: float
    """The mean absolute midday error on the ENTSO-E normal days."""
    n_days_all: int
    n_days_entsoe: int


def base_values(*, wide: pl.DataFrame) -> Reference:
    """Return the base's reproduction values from its wide predictions.

    The stored Part A base and the refitted base both go through this function, which uses
    `own_error_table` and `gate_table`, the code that the analysis uses.

    Args:
        wide: The wide predictions of the base, with the truth.

    Returns:
        Monday's midday error, the ENTSO-E mean absolute error, and the two day counts.
    """
    own = own_error_table(wide=wide).filter(
        (pl.col("series") == "observed")
        & (pl.col("scope") == ALL_NORMAL_SCOPE)
        & (pl.col("date") == EVENT_DATES[0])
    )
    gate = gate_table(wide=wide)
    every = gate.filter(pl.col("scope") == ALL_NORMAL_SCOPE)
    entsoe = gate.filter(pl.col("scope") == FIGURE_MAE_SCOPE)
    return Reference(
        monday_gw=float(own["event_error_gw"][0]),
        mae_gw=float(entsoe["observed_mae_gw"][0]),
        n_days_all=int(every["n_days"][0]),
        n_days_entsoe=int(entsoe["n_days"][0]),
    )


def stored_reference(
    *, truth: pl.DataFrame, reference_path: Path, setting_name: SettingNameType, seeds: list[int]
) -> Reference:
    """Return the stored Part A base's values for one setting and the given seeds.

    Args:
        truth: The truth frame.
        reference_path: Part A's predictions.
        setting_name: The setting of the stored base to read.
        seeds: The seeds to keep.

    Returns:
        The reproduction values.

    Raises:
        FileNotFoundError: If the stored predictions are missing.
        RuntimeError: If the stored base lacks one of the seeds.
    """
    if not reference_path.exists():
        raise FileNotFoundError(
            f"{reference_path} is missing, so the reproduction guard cannot run"
        )
    stored = pl.read_parquet(reference_path).filter(
        (pl.col("variant") == "base")
        & (pl.col("arm") == "observed")
        & (pl.col("setting") == setting_name)
        & pl.col("seed").is_in(seeds)
    )
    missing = set(seeds) - set(stored["seed"].unique().to_list())
    if missing:
        raise RuntimeError(
            f"{reference_path.name} has no base, observed, {setting_name} predictions for "
            f"seeds {sorted(missing)}"
        )
    wide = wide_predictions(
        averaged=seed_average(predictions=stored),
        truth=truth,
        variant="base",
        setting=setting_name,
    )
    return base_values(wide=wide)


def check_page_values(*, reference: Reference) -> None:
    """Raise unless the stored two-seed primary base rounds to the page and has the page's days.

    Args:
        reference: The stored base's values under the primary setting and both seeds.

    Raises:
        RuntimeError: If a value or a day count differs from the page's.
    """
    if (
        round(reference.mae_gw, PAGE_DIGITS) != BASE_MAE_REFERENCE_GW
        or round(reference.monday_gw, PAGE_DIGITS) != BASE_MONDAY_REFERENCE_GW
        or reference.n_days_all != PAGE_N_DAYS_ALL
        or reference.n_days_entsoe != PAGE_N_DAYS_ENTSOE
    ):
        raise RuntimeError(
            f"The stored two-seed primary base gives {reference.mae_gw:.4f} GW (ENTSO-E days) and "
            f"{reference.monday_gw:.4f} GW (Monday) over {reference.n_days_all} and "
            f"{reference.n_days_entsoe} days; the page has {BASE_MAE_REFERENCE_GW} GW and "
            f"{BASE_MONDAY_REFERENCE_GW} GW over {PAGE_N_DAYS_ALL} and {PAGE_N_DAYS_ENTSOE} days"
        )


def check_monday(*, monday: float, reference: Reference, where: str) -> None:
    """Raise if a refitted Monday error differs from the stored base's by over the tolerance."""
    if abs(monday - reference.monday_gw) > REPRODUCTION_TOLERANCE_GW:
        raise RuntimeError(
            f"{where}: the refitted base gives {monday:.4f} GW for Monday's midday error; the "
            f"stored base ({REFERENCE_PREDICTIONS_NAME}) gives {reference.monday_gw:.4f} GW. "
            "demand_inputs.parquet is newer than the stored predictions, so an input may have "
            "changed."
        )


def file_sha256(*, path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_mtimes_ns(*, inputs_path: Path) -> dict[str, int]:
    """Return the modification time of every input file that the variants read, by path.

    The files are the demand inputs, the hourly regional demand, the station temperatures, and
    the SARAH-3 satellite chunks, found where the readers find them.
    """
    paths = [
        inputs_path,
        STUDY_DIR / "hourly_demand_regional.parquet",
        STUDY_DIR / INPUTS_FOLDER / "station_temperature_history.parquet",
        *sorted((INPUTS_DIR / WEATHER_FOLDER).glob("satellite_sarah3_[0-9][0-9]_*.parquet")),
    ]
    return {str(path.resolve()): path.stat().st_mtime_ns for path in paths}


def checkpoint_metadata(
    *,
    plan: FoldPlan,
    variants: tuple[str, ...],
    seeds: tuple[int, ...],
    setting_name: SettingNameType,
    device: str,
    inputs_path: Path,
) -> dict[str, object]:
    """Return what a checkpoint of one fold must match to be reused."""
    return {
        "variants": list(variants),
        "seeds": list(seeds),
        "setting": setting_name,
        "device": device,
        "script_sha256": file_sha256(path=Path(__file__)),
        "inputs_path": str(inputs_path.resolve()),
        "input_mtimes_ns": input_mtimes_ns(inputs_path=inputs_path),
        "train_rows": plan.train.height,
        "test_rows": plan.test.height,
    }


def load_checkpoint(
    *, directory: Path, fold: str, expected: dict[str, object]
) -> pl.DataFrame | None:
    """Return a fold's checkpointed predictions, or None if the fold has no finished checkpoint.

    The JSON file is written after the parquet file, so a parquet file without its JSON file is an
    unfinished checkpoint and the fold is fitted again.

    Args:
        directory: The checkpoint directory, holding one parquet file and one JSON file per fold.
        fold: The fold's identifier, which names both files.
        expected: The fields that `checkpoint_metadata` returns for this run, which a reused
            checkpoint must match exactly.

    Returns:
        The fold's predictions, or None if the fold has no JSON file yet.

    Raises:
        RuntimeError: If the JSON file differs from `expected`, or the loaded predictions hold
            another fold, other variants or seeds than `expected`, or a row count other than
            `len(variants) * len(seeds) * test_rows`.
    """
    data_path = directory / f"{fold}.parquet"
    meta_path = directory / f"{fold}.json"
    if not meta_path.exists():
        return None
    found = json.loads(meta_path.read_text())
    if found != expected or not data_path.exists():
        raise RuntimeError(
            f"Checkpoint {meta_path} holds {found} and {'has' if data_path.exists() else 'lacks'} "
            f"its parquet file, but this run has {expected}. Use another --output-dir."
        )
    predictions = pl.read_parquet(data_path)
    variants = list(expected["variants"])  # ty: ignore[invalid-argument-type]
    seeds = list(expected["seeds"])  # ty: ignore[invalid-argument-type]
    n_rows = len(variants) * len(seeds) * int(expected["test_rows"])  # ty: ignore[invalid-argument-type]
    if (
        predictions["fold"].unique().to_list() != [fold]
        or sorted(predictions["variant"].unique().to_list()) != sorted(variants)
        or sorted(predictions["seed"].unique().to_list()) != sorted(seeds)
        or predictions.height != n_rows
    ):
        raise RuntimeError(
            f"Checkpoint {data_path} does not hold fold {fold}, variants {variants}, seeds "
            f"{seeds}, and {n_rows} rows (it has {predictions.height}). Use another --output-dir."
        )
    return predictions


def save_checkpoint(
    *, directory: Path, fold: str, predictions: pl.DataFrame, metadata: dict[str, object]
) -> None:
    """Write a fold's predictions and then its JSON file, each through a `.tmp` file."""
    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / f"{fold}.parquet"
    meta_path = directory / f"{fold}.json"
    data_tmp = data_path.with_name(data_path.name + ".tmp")
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    predictions.write_parquet(data_tmp, compression="zstd")
    data_tmp.replace(data_path)
    meta_tmp.write_text(json.dumps(metadata))
    meta_tmp.replace(meta_path)


def fit_fold(
    *,
    plan: FoldPlan,
    variants: tuple[str, ...],
    seeds: tuple[int, ...],
    setting_name: SettingNameType,
    device: str,
) -> tuple[pl.DataFrame, float, int]:
    """Fit every variant and seed on one fold, and return its predictions, fit seconds, and fits."""
    setting = SETTINGS[setting_name]
    fold = plan.fold
    pieces: list[pl.DataFrame] = []
    fit_seconds = 0.0
    fits = 0
    for name in variants:
        columns = variant_columns(name=name)
        features = plan.train.select(columns).to_numpy()
        target = plan.train["demand_gw"].to_numpy()
        test_features = plan.test.select(columns).to_numpy()
        for seed in seeds:
            started = time.perf_counter()
            model = fit_regressor(
                features=features,
                target=target,
                setting=setting,
                seed=seed,
                device=device,
                heating_base=True,
            )
            fit_seconds += time.perf_counter() - started
            fits += 1
            predicted = model.predict(test_features)  # ty: ignore[missing-attribute]
            pieces.append(
                plan.test.select(
                    "time",
                    pl.lit(fold.stage).alias("stage"),
                    pl.lit(fold.name).alias("fold"),
                    pl.lit(name).alias("variant"),
                    pl.lit(setting_name).alias("setting"),
                    pl.lit(seed).cast(pl.Int8).alias("seed"),
                    pl.lit("observed").alias("arm"),
                    pl.lit("observed").alias("kind"),
                    pl.lit("observed").alias("model"),
                    pl.Series("pred_gw", predicted).cast(pl.Float32),
                    pl.col("demand_gw").cast(pl.Float32).alias("actual_gw"),
                    pl.col("rte_da_gw").cast(pl.Float32),
                    "target_source",
                )
            )
    return pl.concat(pieces), fit_seconds, fits


def fit_plans(
    *,
    plans: list[FoldPlan],
    variants: tuple[str, ...],
    seeds: tuple[int, ...],
    setting_name: SettingNameType,
    device: str,
    reference: Reference,
    checkpoints: Path,
    inputs_path: Path,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Fit every variant, seed, and fold, and return the out-of-fold predictions.

    Each fold's predictions are checkpointed as soon as the fold is fitted, and a fold with a
    matching checkpoint is loaded instead of fitted. After the `final` fold, fitted or loaded, the
    base's Monday error must match the stored base's within `REPRODUCTION_TOLERANCE_GW`, so a
    changed input stops the run before the other folds.

    Args:
        plans: The fold plans, the final fold first.
        variants: The variants to fit.
        seeds: The seeds.
        setting_name: The hyperparameter setting.
        device: The XGBoost device.
        reference: The stored base's values for this setting and these seeds.
        checkpoints: The folder of the per-fold checkpoints.
        inputs_path: The demand inputs file, whose path and modification time a checkpoint records.

    Returns:
        The predictions (Part A's columns, `arm` `observed`) and the timings: `fit_seconds`,
        `fits`.

    Raises:
        RuntimeError: If the base does not reproduce the stored base's Monday error, or a
            checkpoint does not match this run.
    """
    pieces: list[pl.DataFrame] = []
    fit_seconds = 0.0
    fits = 0
    for plan in plans:
        fold = plan.fold
        if plan.train.height < MIN_TRAIN_ROWS or plan.test.height < MIN_TEST_HOURS:
            print(
                f"Skipped D6 fold {fold.name}: {plan.train.height} training rows, "
                f"{plan.test.height} test rows.",
                flush=True,
            )
            continue
        expected = checkpoint_metadata(
            plan=plan,
            variants=variants,
            seeds=seeds,
            setting_name=setting_name,
            device=device,
            inputs_path=inputs_path,
        )
        fold_predictions = load_checkpoint(directory=checkpoints, fold=fold.name, expected=expected)
        if fold_predictions is None:
            fold_predictions, seconds, n_fits = fit_fold(
                plan=plan,
                variants=variants,
                seeds=seeds,
                setting_name=setting_name,
                device=device,
            )
            fit_seconds += seconds
            fits += n_fits
            save_checkpoint(
                directory=checkpoints,
                fold=fold.name,
                predictions=fold_predictions,
                metadata=expected,
            )
        else:
            print(f"D6 fold {fold.name}: loaded its checkpoint.", flush=True)
        pieces.append(fold_predictions)
        if fold.stage == "final" and "base" in variants:
            monday = event_midday_error(
                predictions=fold_predictions.filter(pl.col("variant") == "base"),
                test=plan.test,
                day=EVENT_DATES[0],
            )
            print(
                f"Final fold: the refitted base's Monday midday error is {monday:.4f} GW "
                f"(stored base {reference.monday_gw:.4f} GW)."
            )
            check_monday(monday=monday, reference=reference, where="Final fold")
        print(
            f"D6 fold {fold.name} done; {fits} fits, {fit_seconds / 60.0:.1f} fit minutes so far, "
            f"peak memory {peak_memory_gb():.2f} GB.",
            flush=True,
        )
    return pl.concat(pieces), {"fit_seconds": fit_seconds, "fits": float(fits)}


def peak_memory_gb() -> float:
    """Return this process's peak resident memory in gigabytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------


def daily_observed_error(*, wide: pl.DataFrame) -> pl.DataFrame:
    """Return each day's mean midday error of `observed`, actual minus forecast, with day flags."""
    rows = wide.drop_nulls(["observed"]).with_columns(
        observed_error_gw=pl.col("demand_gw") - pl.col("observed")
    )
    return daily_midday(frame=rows, columns=["observed_error_gw"])


def scope_days(*, daily: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Return the normal days of each scope of `own_error_table`."""
    all_normal = daily.filter(pl.col("normal_winter_weekday"))
    return {
        ALL_NORMAL_SCOPE: all_normal,
        NORMAL_2026_SCOPE: bias_reference_sets(normal=all_normal)["y2026"],
    }


def event_rows(*, wide: pl.DataFrame, label: str) -> list[dict[str, object]]:
    """Return one record per scope and event day of a variant's own-error summary."""
    own = own_error_table(wide=wide).filter(pl.col("series") == "observed")
    return [
        {
            "variant": label,
            "scope": row["scope"],
            "date": row["date"],
            "event_error_gw": row["event_error_gw"],
            "usual_error_gw": row["normal_mean_gw"],
            "miss_from_usual_gw": row["event_error_minus_normal_mean_gw"],
            "percentile_among_normal": row["percentile_among_normal"],
            "normal_p95_from_usual_gw": row["normal_p95_gw"] - row["normal_mean_gw"],
            "normal_n_days": row["normal_n_days"],
        }
        for row in own.iter_rows(named=True)
    ]


def seed_wide(
    *, predictions: pl.DataFrame, truth: pl.DataFrame, variant: str, seed: int, setting: str
) -> pl.DataFrame:
    """Return one variant's wide predictions for one seed, as `wide_predictions` builds them."""
    single = predictions.filter((pl.col("variant") == variant) & (pl.col("seed") == seed))
    return wide_predictions(
        averaged=seed_average(predictions=single), truth=truth, variant=variant, setting=setting
    )


def change_table(
    *,
    wides: dict[str, pl.DataFrame],
    base: str,
) -> pl.DataFrame:
    """Return the change in miss from the base, and its percentile, per variant, scope, and day.

    Args:
        wides: The wide predictions of each variant label.
        base: The label of the base in `wides`.

    Returns:
        Columns `variant`, `scope`, `date`, `change_vs_base_gw`, and
        `change_percentile_among_normal`.
    """
    dailies = {label: daily_observed_error(wide=wide) for label, wide in wides.items()}
    base_scopes = scope_days(daily=dailies[base])
    records = []
    for label, daily in dailies.items():
        if label == base:
            continue
        for scope, normal in scope_days(daily=daily).items():
            joined = normal.select(
                "paris_date", pl.col("observed_error_gw").alias("variant_error")
            ).join(
                base_scopes[scope].select(
                    "paris_date", pl.col("observed_error_gw").alias("base_error")
                ),
                on="paris_date",
                how="inner",
            )
            mean_variant = float(joined["variant_error"].mean())  # ty: ignore[invalid-argument-type]
            mean_base = float(joined["base_error"].mean())  # ty: ignore[invalid-argument-type]
            normal_changes = (
                (joined["variant_error"] - mean_variant) - (joined["base_error"] - mean_base)
            ).to_numpy()
            for day in EVENT_DATES:
                event_variant = daily.filter(pl.col("paris_date") == day)
                event_base = dailies[base].filter(pl.col("paris_date") == day)
                if event_variant.height == 0 or event_base.height == 0:
                    continue
                change = (float(event_variant["observed_error_gw"][0]) - mean_variant) - (
                    float(event_base["observed_error_gw"][0]) - mean_base
                )
                records.append(
                    {
                        "variant": label,
                        "scope": scope,
                        "date": day,
                        "change_vs_base_gw": change,
                        "change_percentile_among_normal": percentile_among(
                            normal=normal_changes, value=change
                        ),
                    }
                )
    return pl.DataFrame(records)


def scope_conditions() -> dict[str, pl.Expr]:
    """Return the row filters of `gate_table`'s three scopes."""
    return {
        ALL_NORMAL_SCOPE: pl.lit(True),
        "ENTSO-E days": pl.col("entsoe_day"),
        "2026 ENTSO-E days": pl.col("entsoe_day")
        & (pl.col("paris_date").dt.year() == EVENT_DATES[0].year),
    }


def mae_table(*, wides: dict[str, pl.DataFrame], base: str) -> pl.DataFrame:
    """Return each variant's midday mean absolute error and its difference from the base.

    The first block of columns is `gate_table`'s (mean absolute error, RTE's, the ratio). The
    paired difference from the base is the mean over the scope's days of the variant's absolute
    midday error minus the base's, with the 95% interval of `iso_week_bootstrap` (ISO weeks, 2,000
    resamples).

    Args:
        wides: The wide predictions of each variant label.
        base: The label of the base in `wides`.

    Returns:
        One row per variant and scope.
    """
    base_wide = wides[base].select("time", pl.col("observed").alias("base_observed"))
    records = []
    for label, wide in wides.items():
        gate = gate_table(wide=wide)
        for scope, condition in scope_conditions().items():
            row = gate.filter(pl.col("scope") == scope)
            if row.height == 0:
                continue
            record = dict(row.to_dicts()[0]) | {"variant": label}
            record.pop("gate_passed", None)
            record.pop("difference_gw", None)
            record.pop("difference_low_gw", None)
            record.pop("difference_high_gw", None)
            if label != base:
                joined = (
                    wide.drop_nulls(["observed"])
                    .join(base_wide, on="time", how="inner")
                    .drop_nulls(["base_observed"])
                    .filter(condition)
                    .with_columns(
                        abs_variant=(pl.col("demand_gw") - pl.col("observed")).abs(),
                        abs_base=(pl.col("demand_gw") - pl.col("base_observed")).abs(),
                    )
                )
                daily = daily_midday(frame=joined, columns=["abs_variant", "abs_base"]).filter(
                    pl.col("normal_winter_weekday")
                )
                interval = iso_week_bootstrap(
                    values=(daily["abs_variant"] - daily["abs_base"]).to_numpy(),
                    weeks=iso_week_key(dates=daily["paris_date"]),
                )
                record |= {
                    "difference_from_base_gw": interval["mean"],
                    "difference_low_gw": interval["low"],
                    "difference_high_gw": interval["high"],
                    "interval_excludes_zero": interval["significant"],
                    "n_paired_days": interval["n_days"],
                }
            records.append(record)
    columns = [
        "variant",
        "scope",
        "n_days",
        "observed_mae_gw",
        "rte_mae_gw",
        "ratio",
        "difference_from_base_gw",
        "difference_low_gw",
        "difference_high_gw",
        "interval_excludes_zero",
        "n_paired_days",
    ]
    return pl.DataFrame(records, infer_schema_length=None).select(columns)


def event_table(
    *,
    predictions: pl.DataFrame,
    truth: pl.DataFrame,
    wides: dict[str, pl.DataFrame],
    base: str,
    setting: str,
) -> pl.DataFrame:
    """Return Monday's and Tuesday's miss for each variant, with seeds and the change from the base.

    Args:
        predictions: The saved D6 predictions.
        truth: The truth frame.
        wides: The wide predictions of each variant (the reference variant's too).
        base: The base's name.
        setting: The setting that the predictions were fitted under.

    Returns:
        One row per variant, scope, and event day. The seed columns are null for the reference.
    """
    seeds = sorted(predictions["seed"].unique().to_list())
    key_columns = ("variant", "scope", "date")
    seed_values: dict[tuple[object, ...], dict[str, object]] = {}
    for name in wides:
        if predictions.filter(pl.col("variant") == name).height == 0:
            continue
        for seed in seeds:
            single = seed_wide(
                predictions=predictions, truth=truth, variant=name, seed=seed, setting=setting
            )
            for record in event_rows(wide=single, label=name):
                seed_values.setdefault(tuple(record[key] for key in key_columns), {}).update(
                    {
                        f"seed_{seed}_raw_gw": record["event_error_gw"],
                        f"seed_{seed}_miss_gw": record["miss_from_usual_gw"],
                    }
                )
    records: list[dict[str, object]] = []
    for name, wide in wides.items():
        for record in event_rows(wide=wide, label=name):
            seed_record = seed_values.get(tuple(record[key] for key in key_columns), {})
            for seed in seeds:
                for stem in ("raw", "miss"):
                    column = f"seed_{seed}_{stem}_gw"
                    record[column] = seed_record.get(column)
            records.append(record)
    table = pl.DataFrame(records, infer_schema_length=None)
    changes = change_table(wides=wides, base=base)
    base_miss = table.filter(pl.col("variant") == base).select(
        "scope", "date", pl.col("miss_from_usual_gw").alias("base_miss_gw")
    )
    order = {name: i for i, name in enumerate(D6_VARIANTS)}
    return (
        table.join(changes, on=list(key_columns), how="left")
        .join(base_miss, on=["scope", "date"], how="left")
        .with_columns(
            variant_label=pl.col("variant").replace_strict(
                {**VARIANT_LABELS, REFERENCE_VARIANT: REFERENCE_LABEL}, default=pl.col("variant")
            ),
            order=pl.col("variant").replace_strict(order, default=len(order)),
        )
        .sort("scope", "date", "order")
        .drop("order")
    )


def verdicts(*, event: pl.DataFrame, mae: pl.DataFrame, base: str) -> pl.DataFrame:
    """Apply the plan's two readings and the rule for a sensitivity refit to each variant.

    A variant closes Monday's miss if the miss, measured from the variant's own usual error on the
    normal days, is below the 95th percentile of its normal-day errors. It narrows the miss if the
    miss falls by `NARROWS_GW` or more from the base's. A variant is near the 5% line if a bound of
    its paired difference's interval, on either scope of 145 or 144 days, is within
    `NEAR_LINE_FRACTION` of the interval's width from zero.

    Args:
        event: The event table.
        mae: The mean-absolute-error table.
        base: The base's label.

    Returns:
        One row per variant other than the base.
    """
    monday = event.filter(
        (pl.col("scope") == ALL_NORMAL_SCOPE) & (pl.col("date") == EVENT_DATES[0])
    )
    base_miss = float(monday.filter(pl.col("variant") == base)["miss_from_usual_gw"][0])
    records = []
    for row in monday.iter_rows(named=True):
        label = row["variant"]
        if label in (base, REFERENCE_VARIANT):
            continue
        scopes = mae.filter(
            (pl.col("variant") == label)
            & pl.col("scope").is_in([ALL_NORMAL_SCOPE, FIGURE_MAE_SCOPE])
        )
        near = False
        for interval in scopes.iter_rows(named=True):
            low, high = interval["difference_low_gw"], interval["difference_high_gw"]
            width = high - low
            if width > 0 and min(abs(low), abs(high)) <= NEAR_LINE_FRACTION * width:
                near = True
        closes = row["percentile_among_normal"] < CLOSES_PERCENTILE
        narrows = base_miss - row["miss_from_usual_gw"] >= NARROWS_GW
        records.append(
            {
                "variant": label,
                "monday_miss_gw": row["miss_from_usual_gw"],
                "base_monday_miss_gw": base_miss,
                "monday_percentile": row["percentile_among_normal"],
                "closes": closes,
                "narrows": narrows,
                "near_5_percent_line": near,
                "refit_under_sensitivity": closes or narrows or near,
            }
        )
    return pl.DataFrame(records)


def weights_table(*, plans: list[FoldPlan]) -> pl.DataFrame:
    """Return each fold's region weights, slopes, and day counts, with two labelled references."""
    population = region_weights()
    records = []
    for plan in plans:
        for code, (name, _, _) in REGIONS.items():
            records.append(
                {
                    "fold": plan.fold.name,
                    "region_code": code,
                    "region": name,
                    "weight": plan.weights[code],
                    "slope_mw_per_degree": plan.slopes[code],
                    "training_days": plan.days[code],
                }
            )
    for fold, key in (
        ("reference: population weights", "pop"),
        ("reference: consumption weights, every winter", "cons"),
    ):
        for code, (name, _, _) in REGIONS.items():
            records.append(
                {
                    "fold": fold,
                    "region_code": code,
                    "region": name,
                    "weight": population[key][code],
                    "slope_mw_per_degree": None,
                    "training_days": None,
                }
            )
    return pl.DataFrame(records, infer_schema_length=None)


def analyse(
    *,
    frame: pl.DataFrame,
    predictions: pl.DataFrame,
    plans: list[FoldPlan] | None,
    setting_name: SettingNameType,
    reference_path: Path,
    preamble: list[str],
    mask_lines: list[str] | None,
    check_reproduction: bool,
) -> tuple[dict[str, pl.DataFrame], list[str]]:
    """Build D6's tables from the predictions and return them with the report lines.

    Args:
        frame: The prepared frame.
        predictions: The out-of-fold predictions.
        plans: The fold plans, for the weights table (None under `--analyse-only`).
        setting_name: The setting that the predictions were fitted under.
        reference_path: Part A's predictions, for the `consumption_weights` reference.
        preamble: Report lines on the inputs, from `add_static_columns` and the checks.
        mask_lines: The table of rows that the swaps drop, or None.
        check_reproduction: Whether the predictions hold all 36 folds, so that the refit must
            reproduce the stored base and the page's day counts. False only in a smoke analysis
            of a partial run.

    Returns:
        The tables by output key and the report lines.

    Raises:
        RuntimeError: If the refitted base differs from the stored base by over 0.01 GW, the stored
            two-seed primary base does not round to the page's 1.77 GW and 5.09 GW, or a scope does
            not have the page's 145 and 144 days.
    """
    truth = truth_frame(frame=frame)
    averaged = seed_average(predictions=predictions)
    present = [name for name in D6_VARIANTS if predictions.filter(pl.col("variant") == name).height]
    wides = {
        name: wide_predictions(averaged=averaged, truth=truth, variant=name, setting=setting_name)
        for name in present
    }
    reference_note = "none"
    if reference_path.exists() and setting_name == "primary":
        stored_averaged = seed_average(predictions=pl.read_parquet(reference_path))
        wides[REFERENCE_VARIANT] = wide_predictions(
            averaged=stored_averaged, truth=truth, variant=REFERENCE_VARIANT, setting="primary"
        )
        reference_note = str(reference_path)
    event = event_table(
        predictions=predictions, truth=truth, wides=wides, base="base", setting=setting_name
    )
    mae = mae_table(wides=wides, base="base")
    verdict = verdicts(event=event, mae=mae, base="base")
    lines = [
        "# D6: one-input swaps of Part A's base model, given measured weather",
        "",
        (
            "Exploratory, planned after the event, and run after D1b passed its tracking rule. D6 "
            "ranks no variant. Errors are actual minus forecast; midday is the hours starting "
            "10:00 to 14:00 UTC; the miss of a day is its midday error minus the model's mean "
            "midday error on the normal winter weekdays."
        ),
        "",
        "## Inputs and checks",
        "",
        *preamble,
    ]
    if check_reproduction:
        seeds = sorted(predictions["seed"].unique().to_list())
        refit = base_values(wide=wides["base"])
        stored = stored_reference(
            truth=truth, reference_path=reference_path, setting_name=setting_name, seeds=seeds
        )
        page = stored_reference(
            truth=truth,
            reference_path=reference_path,
            setting_name="primary",
            seeds=list(SEEDS),
        )
        check_page_values(reference=page)
        if (
            abs(refit.mae_gw - stored.mae_gw) > REPRODUCTION_TOLERANCE_GW
            or abs(refit.monday_gw - stored.monday_gw) > REPRODUCTION_TOLERANCE_GW
        ):
            raise RuntimeError(
                f"The refitted base gives {refit.mae_gw:.4f} GW (144 ENTSO-E days) and "
                f"{refit.monday_gw:.4f} GW (Monday); the stored base gives {stored.mae_gw:.4f} GW "
                f"and {stored.monday_gw:.4f} GW under the {setting_name} setting and seeds "
                f"{seeds}. demand_inputs.parquet is newer than {REFERENCE_PREDICTIONS_NAME}, so "
                "an input may have changed."
            )
        if (refit.n_days_all, refit.n_days_entsoe) != (PAGE_N_DAYS_ALL, PAGE_N_DAYS_ENTSOE):
            raise RuntimeError(
                f"The refit scores {refit.n_days_all} and {refit.n_days_entsoe} days; the page "
                f"has {PAGE_N_DAYS_ALL} and {PAGE_N_DAYS_ENTSOE}"
            )
        lines += [
            (
                "The refitted base reproduces the stored Part A base "
                f"({REFERENCE_PREDICTIONS_NAME}, {setting_name} setting, seeds {seeds}) within "
                f"{REPRODUCTION_TOLERANCE_GW} GW: "
                f"{refit.mae_gw:.4f} GW mean absolute midday error on the {refit.n_days_entsoe} "
                f"ENTSO-E normal days (stored {stored.mae_gw:.4f}) and {refit.monday_gw:.4f} GW on "
                f"Monday (stored {stored.monday_gw:.4f}). The stored primary base with both seeds "
                f"rounds to the page's {BASE_MAE_REFERENCE_GW} GW and {BASE_MONDAY_REFERENCE_GW} "
                f"GW ({page.mae_gw:.4f} GW and {page.monday_gw:.4f} GW), and the scopes hold "
                f"{refit.n_days_all} and {refit.n_days_entsoe} days."
            ),
            "",
        ]
    lines += ["## Feature columns of every variant", ""]
    for name in D6_VARIANTS:
        lines.append(f"- `{name}` ({N_COLUMNS} columns): {', '.join(variant_columns(name=name))}")
    lines += [
        "",
        (
            f"`colsample_bytree` is 1.0 and the device is the same for every variant. Seeds: "
            f"{sorted(predictions['seed'].unique().to_list())}. Setting: {setting_name}. Folds: "
            f"{predictions['fold'].n_unique()}. Reference predictions: {reference_note}."
        ),
        "",
    ]
    if mask_lines is not None:
        lines += [
            "## Rows that the swaps drop",
            "",
            (
                "The base and every variant fit and score the rows where the base's columns and "
                "every "
                "swapped column are present."
            ),
            "",
            *mask_lines,
            "",
        ]
    lines += [
        "## Monday's and Tuesday's midday miss",
        "",
        (
            "`miss_from_usual_gw` is measured from the variant's own mean midday error on the "
            "normal "
            "days of the scope. `percentile_among_normal` is the percentage of that scope's normal "
            "days whose midday error is at or below the event day's. `change_vs_base_gw` is the "
            "variant's miss minus the base's, and its percentile is among the same change on the "
            "normal days. The seed columns are each seed's own values."
        ),
        "",
        markdown_table(
            frame=event.drop("variant_label").filter(pl.col("scope") == ALL_NORMAL_SCOPE), digits=2
        ),
        "",
        markdown_table(
            frame=event.drop("variant_label").filter(pl.col("scope") == NORMAL_2026_SCOPE), digits=2
        ),
        "",
        "## Midday mean absolute error on the normal days, and the difference from the base",
        "",
        (
            "Scopes as in the Part A gate: all normal winter weekdays, the ENTSO-E days among "
            "them, "
            "and the 2026 ENTSO-E days. The interval resamples ISO weeks (2,000 resamples, seed "
            "20261210)."
        ),
        "",
        markdown_table(frame=mae, digits=3),
        "",
        "## Readings fixed before the run",
        "",
        (
            f"A variant closes Monday's miss if its percentile among its normal days is below "
            f"{CLOSES_PERCENTILE:.0f}. It narrows the miss if the miss falls by {NARROWS_GW} GW or "
            f"more from the base's ({base_miss(verdict=verdict):.2f} GW here, "
            f"{BASE_MISS_REFERENCE_GW} "
            "GW on the page). Neither is a significance test. A variant is refitted under the "
            "`sensitivity` setting if it closes or narrows, or if a bound of its interval is "
            "within "
            f"{NEAR_LINE_FRACTION:.0%} of the interval's width from zero."
        ),
        "",
        markdown_table(frame=verdict, digits=2),
        "",
    ]
    tables = {"event": event, "normal_mae": mae}
    if plans is not None:
        weights = weights_table(plans=plans)
        tables["weights"] = weights
        wide_weights = (
            weights.filter(~pl.col("fold").str.starts_with("reference"))
            .pivot(on="region_code", index="fold", values="weight")
            .sort("fold")
        )
        first_weight_day = min(plan.first_weight_day for plan in plans)
        per_fold_days = (
            weights.filter(~pl.col("fold").str.starts_with("reference"))
            .group_by("fold")
            .agg(
                pl.col("training_days").min().alias("fewest_days"),
                pl.col("training_days").max().alias("most_days"),
            )
            .sort("fold")
        )
        lines += [
            "## Region weights of `heating_weighted`, fitted on each fold's training days",
            "",
            (
                "The 12-region basis ratio needs all 12 regions, and the hourly regional demand "
                f"holds all 12 only from {WEIGHT_FIT_FIRST_DAY:%-d %B %Y}. The weight fit "
                f"therefore reads only the normal winter weekdays from "
                f"{WEIGHT_FIT_FIRST_DAY:%-d %B %Y} to "
                f"{FIRST_EVENT_MONTH - timedelta(days=1):%-d %B %Y} that fall in each fold's "
                f"training days. The first Paris day that any fold's weight fit reads is "
                f"{first_weight_day:%-d %B %Y}. Folds 2024-01 to 2024-11 get the final fit's "
                "weights. Fold 2024-12's 7-day purge removes 2 to 7 January 2025 from its "
                "training days, so its weights differ. The table after the weights gives each "
                "fold's smallest and largest day count over the 12 regions."
            ),
            "",
            markdown_table(frame=wide_weights, digits=3),
            "",
            "Training days per fold, smallest and largest over the 12 regions:",
            "",
            markdown_table(frame=per_fold_days),
            "",
            "Training days per region, smallest and largest over the folds:",
            "",
            markdown_table(
                frame=weights.filter(~pl.col("fold").str.starts_with("reference"))
                .group_by("region")
                .agg(
                    pl.col("training_days").min().alias("fewest"),
                    pl.col("training_days").max().alias("most"),
                    pl.col("weight").min().alias("smallest_weight"),
                    pl.col("weight").max().alias("largest_weight"),
                )
                .sort("region")
            ),
            "",
        ]
    return tables, lines


def base_miss(*, verdict: pl.DataFrame) -> float:
    """Return the base's Monday miss that `verdicts` measured, or NaN if no variant was judged."""
    return float(verdict["base_monday_miss_gw"][0]) if verdict.height else float("nan")


# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------


def _wrap(*, text: str, width: int) -> list[str]:
    """Wrap `text` to `width` characters."""
    return textwrap.wrap(text, width, break_on_hyphens=False)


def legend_y(*, rows: int) -> int:
    """Return `legendY` for a legend whose top sits `rows` legend rows above the plot."""
    return -(LEGEND_PAD_PX + rows * LEGEND_ROW_PX)


def _legend(*, symbol: str, y: int, size: int, stroke: float = 2.0) -> alt.Legend:
    return alt.Legend(
        title=None,
        orient="none",
        direction="vertical",
        legendX=0,
        legendY=y,
        symbolType=symbol,
        symbolSize=size,
        symbolStrokeWidth=stroke,
        labelFontSize=11,
        labelLimit=LEFT_PLOT_PX,
    )


def figure(
    *, event: pl.DataFrame, mae: pl.DataFrame, output_dir: Path, name: str, setting: SettingNameType
) -> None:
    """Draw the figure: Monday's and Tuesday's miss on the left, the error difference on the right.

    Rows are the base and the four variants. The right panel has no dot for the base, which is the
    zero of its own differences. The left panel shows the two event days' midday miss
    from each model's usual error, with the 95th percentile of its normal days as a tick. The right
    panel shows the mean absolute midday error on the 144 ENTSO-E normal days minus the base's,
    with its 95% interval.

    Args:
        event: The event table.
        mae: The mean-absolute-error table.
        output_dir: The folder to write the SVG and the PNG preview into.
        name: The file name without extension.
        setting: The hyperparameter setting, which the subtitle names.
    """
    shown = [name_ for name_ in D6_VARIANTS if name_ in set(event["variant"].to_list())]
    rows = pl.DataFrame(
        {
            "variant": shown,
            "i": list(range(len(shown))),
            "label": [FIGURE_ROW_LABELS[name_] for name_ in shown],
        }
    )
    scope = event.filter(pl.col("scope") == ALL_NORMAL_SCOPE).join(rows, on="variant", how="inner")
    inside = scope.filter(
        (pl.col("date") == EVENT_DATES[0])
        & (pl.col("miss_from_usual_gw") <= pl.col("normal_p95_from_usual_gw"))
    )
    if setting == "primary" and inside.height:
        raise RuntimeError(
            f"The title says that no variant brought Monday's miss inside its normal range, but "
            f"{inside['variant'].to_list()} did"
        )
    dots = pl.concat(
        [
            scope.filter(pl.col("date") == day).select(
                "i",
                (pl.col("i") + offset).alias("y"),
                pl.col("miss_from_usual_gw").alias("x"),
                pl.lit(label).alias("key"),
            )
            for day, offset, label in (
                (EVENT_DATES[0], MONDAY_OFFSET, MONDAY_LABEL),
                (EVENT_DATES[1], TUESDAY_OFFSET, TUESDAY_LABEL),
            )
        ]
    )
    ticks = scope.filter(pl.col("date") == EVENT_DATES[0]).select(
        pl.col("i").cast(pl.Float64).alias("y"),
        pl.col("normal_p95_from_usual_gw").alias("x"),
        pl.lit(P95_LABEL).alias("key"),
    )
    differences = (
        mae.filter(pl.col("scope") == FIGURE_MAE_SCOPE)
        .filter(pl.col("variant") != "base")
        .join(rows, on="variant", how="inner")
        .with_columns(
            low=pl.col("difference_low_gw"),
            high=pl.col("difference_high_gw"),
            x=pl.col("difference_from_base_gw"),
            y=pl.col("i").cast(pl.Float64),
        )
    )
    row_count = len(shown)
    label_expr = " : ".join(
        f"datum.value == {i} ? {json.dumps(FIGURE_ROW_LABELS[name_])}"
        for i, name_ in enumerate(shown)
    )
    y_scale = alt.Scale(domain=[row_count - 0.5, -0.5])
    height = ROW_PX * row_count

    def y_axis(*, labels: bool) -> alt.Axis:
        return alt.Axis(
            values=list(range(row_count)),
            title=None,
            ticks=False,
            domain=False,
            grid=False,
            labels=labels,
            labelExpr=f"{label_expr} : ''",
            labelLimit=LABEL_LIMIT_PX,
            labelFontSize=11,
        )

    def zero_rule(*, label: str, y_stack: int) -> alt.Chart:
        """Draw a vertical zero rule with a vertical legend glyph."""
        return (
            alt.Chart(pl.DataFrame({"x": [0.0], "key": [label]}))  # ty: ignore[missing-attribute]
            .mark_rule(strokeWidth=1.2, aria=False)
            .encode(
                x="x:Q",
                color=alt.Color(
                    "key:N",
                    scale=alt.Scale(domain=[label], range=["#000000"]),
                    legend=_legend(symbol=VERTICAL_RULE_SYMBOL, y=y_stack, size=300, stroke=1.2),
                ),
            )
        )

    left_dots = (
        alt.Chart(dots)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=DOT_SIZE, opacity=0.9, aria=False)
        .encode(
            x=alt.X(
                "x:Q", axis=alt.Axis(title=LEFT_AXIS_TITLE, titleFontSize=11, labelFontSize=11)
            ),
            y=alt.Y("y:Q", scale=y_scale, axis=y_axis(labels=True)),
            color=alt.Color(
                "key:N",
                scale=alt.Scale(
                    domain=[MONDAY_LABEL, TUESDAY_LABEL],
                    range=[ocf.BRAND_ORANGE, ocf.DATA_PURPLE],
                ),
                legend=_legend(symbol="circle", y=legend_y(rows=4), size=DOT_SIZE),
            ),
        )
    )
    left_ticks = (
        alt.Chart(ticks)  # ty: ignore[missing-attribute]
        .mark_tick(orient="vertical", thickness=2.5, size=TICK_SIZE, aria=False)
        .encode(
            x="x:Q",
            y=alt.Y("y:Q", scale=y_scale),
            color=alt.Color(
                "key:N",
                scale=alt.Scale(domain=[P95_LABEL], range=[GREY]),
                legend=_legend(
                    symbol=TICK_SYMBOL,
                    y=legend_y(rows=2),
                    size=200,
                    stroke=2.5,
                ),
            ),
        )
    )
    left = (
        alt.layer(  # ty: ignore[missing-attribute]
            left_dots,
            left_ticks,
            zero_rule(
                label=ZERO_LEFT_LABEL,
                y_stack=legend_y(rows=1),
            ),
        )
        .resolve_scale(color="independent")
        .properties(width=LEFT_PLOT_PX, height=height)
    )
    right_points = (
        alt.Chart(differences)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=DOT_SIZE, aria=False)
        .encode(
            x=alt.X(
                "x:Q",
                axis=alt.Axis(
                    title=RIGHT_AXIS_TITLE,
                    titleFontSize=11,
                    labelFontSize=11,
                    tickCount=4,
                    format=".2f",
                ),
            ),
            y=alt.Y("y:Q", scale=y_scale, axis=y_axis(labels=False)),
            color=alt.Color(
                "key:N",
                scale=alt.Scale(domain=[DIFFERENCE_LABEL], range=[ocf.DATA_BLUE]),
                legend=_legend(symbol="circle", y=legend_y(rows=3), size=DOT_SIZE),
            ),
        )
        .transform_calculate(key=f"'{DIFFERENCE_LABEL}'")
    )
    right_bars = (
        alt.Chart(differences)  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=2, aria=False)
        .encode(
            x="low:Q",
            x2="high:Q",
            y=alt.Y("y:Q", scale=y_scale),
            color=alt.Color(
                "key:N",
                scale=alt.Scale(domain=[INTERVAL_LABEL], range=[ocf.DATA_BLUE]),
                legend=_legend(
                    symbol=INTERVAL_SYMBOL,
                    y=legend_y(rows=2),
                    size=200,
                    stroke=2,
                ),
            ),
        )
        .transform_calculate(key=f"'{INTERVAL_LABEL}'")
    )
    right_caps = (
        alt.Chart(differences)  # ty: ignore[missing-attribute]
        .mark_tick(orient="vertical", thickness=2, size=CAP_SIZE, color=ocf.DATA_BLUE, aria=False)
        .encode(x="low:Q", y=alt.Y("y:Q", scale=y_scale))
    )
    right_caps_high = (
        alt.Chart(differences)  # ty: ignore[missing-attribute]
        .mark_tick(orient="vertical", thickness=2, size=CAP_SIZE, color=ocf.DATA_BLUE, aria=False)
        .encode(x="high:Q", y=alt.Y("y:Q", scale=y_scale))
    )
    right = (
        alt.layer(  # ty: ignore[missing-attribute]
            right_points,
            right_bars,
            right_caps,
            right_caps_high,
            zero_rule(
                label=ZERO_RIGHT_LABEL,
                y_stack=legend_y(rows=1),
            ),
        )
        .resolve_scale(color="independent")
        .properties(width=RIGHT_PLOT_PX, height=height)
    )
    title = alt.TitleParams(
        _wrap(text=FIGURE_TITLES[setting], width=TITLE_LINE_CHARS),
        subtitle=_wrap(
            text=FIGURE_SUBTITLE.format(
                hyperparameters=SUBTITLE_HYPERPARAMETERS[setting],
                other_rows=OTHER_ROWS_CLAUSES[setting],
            ),
            width=SUBTITLE_LINE_CHARS,
        ),
        anchor="start",
        fontSize=14,
        subtitleFontSize=11,
        subtitleColor="#444444",
        offset=TITLE_OFFSET_PX,
    )
    chart = (
        alt.hconcat(left, right, spacing=18)  # ty: ignore[missing-attribute]
        .properties(title=title)
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=11)
    )
    if LEFT_PLOT_PX + RIGHT_PLOT_PX + LABEL_LIMIT_PX + 90 > CONTENT_WIDTH_PX:
        raise RuntimeError("The figure is wider than the docs page's text column")
    save_figure(chart=chart, output_dir=output_dir, name=name)


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------


def parse_folds(*, text: str | None) -> list[Fold]:
    """Return the folds named in `text` (comma-separated, `final` for the December 2026 fit)."""
    every = all_folds()
    if text is None:
        return every
    wanted = [
        FINAL_FOLD if part.strip() == FINAL_ALIAS else part.strip() for part in text.split(",")
    ]
    by_name = {fold.name: fold for fold in every}
    unknown = [name for name in wanted if name not in by_name]
    if unknown:
        raise SystemExit(f"Unknown folds {unknown}; the names are final and 2024-01 to 2026-11")
    return [by_name[name] for name in by_name if name in wanted]


def refuse_existing(*, paths: list[Path]) -> None:
    """Raise if any output path exists, so no earlier output is overwritten."""
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Outputs exist, so nothing was fitted: {[str(p) for p in existing]}")


def timing_report(
    *, timings: dict[str, float], elapsed: float, n_folds: int, n_seeds: int
) -> list[str]:
    """Return the timing run's lines: fit time, peak memory, and the 36-fold extrapolation."""
    per_fold = timings["fit_seconds"] / max(n_folds, 1)
    total_fold_count = len(all_folds())
    both = per_fold * total_fold_count / 3600.0
    one = both / n_seeds
    verdict = (
        "run the full set with both seeds"
        if both < TIMING_BUDGET_HOURS
        else "drop seed 1 for the full set and say so on the page"
    )
    return [
        (
            f"Timing run: {int(timings['fits'])} fits in {timings['fit_seconds'] / 60.0:.1f} "
            f"minutes "
            f"({elapsed / 60.0:.1f} minutes wall time with the weight fits); peak memory "
            f"{peak_memory_gb():.2f} GB."
        ),
        (
            f"Extrapolated to {total_fold_count} folds: {both:.2f} GPU-process-hours with "
            f"{n_seeds} "
            f"seeds, {one:.2f} with one seed. Budget {TIMING_BUDGET_HOURS} hours: {verdict}."
        ),
    ]


def main() -> None:  # noqa: PLR0912, PLR0915
    """Fit D6's variants, and write the tables, the report, and the figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", help="comma-separated fold names; `final` is the 2026-12 fit")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--setting", choices=("primary", "sensitivity"), default="primary")
    parser.add_argument("--variants", help="comma-separated variants; the base is always fitted")
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--timing-run", action="store_true")
    parser.add_argument(
        "--smoke-analysis",
        action="store_true",
        help="analyse a partial run's predictions in a scratch --output-dir, to test the analysis",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--inputs", type=Path, default=None)
    arguments = parser.parse_args()
    setting_name: SettingNameType = arguments.setting
    output_dir: Path = arguments.output_dir
    in_study_folder = output_dir.resolve() == STUDY_DIR.resolve()
    if arguments.timing_run and (arguments.folds or arguments.analyse_only):
        raise SystemExit("--timing-run fixes its folds and does not analyse")
    if arguments.smoke_analysis and (
        arguments.folds or arguments.analyse_only or arguments.timing_run
    ):
        raise SystemExit("--smoke-analysis only analyses the predictions already in --output-dir")
    if arguments.timing_run and in_study_folder:
        raise SystemExit("--timing-run needs a scratch --output-dir, not the study's folder")
    if arguments.smoke_analysis and in_study_folder:
        raise SystemExit("--smoke-analysis needs a scratch --output-dir, not the study's folder")
    folds = (
        parse_folds(text=",".join(TIMING_FOLDS))
        if arguments.timing_run
        else parse_folds(text=arguments.folds)
    )
    partial = len(folds) != len(all_folds())
    if partial and in_study_folder:
        raise SystemExit("A run of a subset of the folds needs a scratch --output-dir")
    seeds = tuple(int(part) for part in arguments.seeds.split(","))
    asked = (
        None
        if arguments.variants is None
        else [part.strip() for part in arguments.variants.split(",")]
    )
    if asked is not None and (unknown := [name for name in asked if name not in D6_VARIANTS]):
        raise SystemExit(f"Unknown variants {unknown}; the names are {list(D6_VARIANTS)}")
    variants = (
        D6_VARIANTS
        if asked is None
        else tuple(name for name in D6_VARIANTS if name == "base" or name in asked)
    )
    if setting_name == "primary" and variants != D6_VARIANTS and in_study_folder:
        raise SystemExit("A subset of the variants under `primary` needs a scratch --output-dir")
    names = output_names(setting=setting_name)
    paths = {key: output_dir / value for key, value in names.items()}
    analyse_only = arguments.analyse_only or arguments.smoke_analysis
    if analyse_only:
        if not paths["predictions"].exists():
            raise FileNotFoundError(f"{paths['predictions']} is missing, so nothing to analyse")
        refuse_existing(paths=[path for key, path in paths.items() if key != "predictions"])
    else:
        refuse_existing(paths=list(paths.values()))
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selftest()
    inputs_path: Path = arguments.inputs or STUDY_DIR / "demand_inputs.parquet"
    frame = prepare_frame(frame=read_demand_inputs(path=inputs_path))
    check_grid(frame=frame)
    frame, preamble = add_static_columns(frame=frame)
    keep = [
        "time",
        "paris_date",
        "day_of_week",
        "normal_winter_weekday",
        "is_event_day",
        "demand_gw",
        "rte_da_gw",
        "target_source",
        "rte_source",
        "radiation",
        "temperature_24h",
        *variant_columns(name="base"),
        *STATIC_COLUMNS,
    ]
    frame = frame.select(list(dict.fromkeys(keep)))
    plans: list[FoldPlan] | None = None
    mask_lines: list[str] | None = None
    timings = {"fit_seconds": 0.0, "fits": 0.0}
    reference_path = STUDY_DIR / REFERENCE_PREDICTIONS_NAME
    if analyse_only:
        predictions = pl.read_parquet(paths["predictions"])
    else:
        truth = truth_frame(frame=frame)
        check_page_values(
            reference=stored_reference(
                truth=truth,
                reference_path=reference_path,
                setting_name="primary",
                seeds=list(SEEDS),
            )
        )
        reference = stored_reference(
            truth=truth,
            reference_path=reference_path,
            setting_name=setting_name,
            seeds=list(seeds),
        )
        preamble.append(check_weight_machinery(frame=frame))
        preamble.append("")
        daily = regional_daily(frame=frame)
        plans, mask_lines = plan_folds(frame=frame, folds=folds, daily=daily)
        print("\n".join(mask_lines), flush=True)
        predictions, timings = fit_plans(
            plans=plans,
            variants=variants,
            seeds=seeds,
            setting_name=setting_name,
            device=arguments.device,
            reference=reference,
            checkpoints=checkpoint_dir(output_dir=output_dir, setting=setting_name),
            inputs_path=inputs_path,
        )
        predictions_tmp = paths["predictions"].with_name(paths["predictions"].name + ".tmp")
        predictions.write_parquet(predictions_tmp, compression="zstd")
        predictions_tmp.replace(paths["predictions"])
    if arguments.timing_run:
        print(
            "\n".join(
                timing_report(
                    timings=timings,
                    elapsed=time.perf_counter() - started,
                    n_folds=len(folds),
                    n_seeds=len(seeds),
                )
            )
        )
        return
    if partial:
        print("Partial folds: predictions written, no tables, report, or figure.")
        return
    complete = set(predictions["fold"].unique().to_list()) == {fold.name for fold in all_folds()}
    if not complete and not arguments.smoke_analysis:
        raise SystemExit(
            f"{paths['predictions']} does not hold all {len(all_folds())} folds; "
            "--smoke-analysis analyses a partial run in a scratch folder"
        )
    tables, lines = analyse(
        frame=frame,
        predictions=predictions,
        plans=plans,
        setting_name=setting_name,
        reference_path=reference_path,
        preamble=preamble,
        mask_lines=mask_lines,
        check_reproduction=complete,
    )
    figure(
        event=tables["event"],
        mae=tables["normal_mae"],
        output_dir=output_dir,
        name=paths["figure_svg"].stem,
        setting=setting_name,
    )
    for key, table in tables.items():
        table.write_csv(paths[key])
    paths["report"].write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
