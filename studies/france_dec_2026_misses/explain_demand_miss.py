"""Explore why France's demand was far above RTE's day-ahead forecast on 7 December 2026 (Part D).

Every test here is exploratory and post hoc: the tests were chosen after Monday's numbers were seen.
The script computes a fixed list of contrasts (`EXPECTED_CONTRASTS`, printed at the end), gives no
p-values, and treats an interval that excludes zero as a hint, not a finding. It describes what is
consistent with the data. It does not show what caused the miss, because RTE's forecasting method
and weather inputs are not public.

Conventions, as in `france_demand_shared.py`: errors are actual minus forecast (demand and, in this
script, solar too: solar error here is actual minus day-ahead forecast, so a dull day is negative),
hours are UTC hour starts, "midday" is the hours starting 10 to 14 UTC, and "excess" is an error
minus its mean at the same hour on the baseline days. Monday is 7 December 2026 and Tuesday is 8
December 2026. A "day" in a table is a UTC date, so the hour that starts 23:00 UTC on a date is
French midnight, where the next day's day-ahead forecast begins.

The tests, in the order of the report:

- D1: the hour-by-hour shape of the excess on 5 to 8 December, for RTE's day-ahead forecast and its
  same-day forecast.
- D1b: each weather model's day-ahead temperature forecast against that model's own usual bias, and
  the gigawatts that anomaly would imply.
- D2: three routes to the share of the miss that self-consumed (embedded) solar could explain.
- D3: analogue days for RTE's error. D4: the Tempo tariff's red-day boundaries.
- D7: a regional cut of the temperature anomaly.

Run: `uv run python studies/france_dec_2026_misses/explain_demand_miss.py --data-dir <study data
folder> --output-dir <output folder>`, with the study's folder on `PYTHONPATH`, the
`NGED_S3_BUCKET_*` dummies set, and `OMP_NUM_THREADS=1`. CPU only, under a minute of compute plus
the figure export. Writes `report_explain_demand.md`, the `table_explain_*.csv` files, and the four
`explain_*.svg` figures with PNG previews into the output folder.
"""

import argparse
import json
import math
import re
import subprocess
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, NamedTuple, cast
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from entsoe_check import utc_times
from fetch_data import REGIONS
from france_demand_shared import (
    BOOTSTRAP_SEED,
    MIDDAY_HOURS,
    MODEL_LABELS,
    N_RESAMPLES,
    forecast_column,
    markdown_table,
    missing_rte_load_days,
    missing_rte_solar_days,
    percentile_among,
    read_demand_inputs,
)
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import INPUTS_FOLDER, WEATHER_FOLDER

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------

FIRST_BASELINE_DAY: Final[date] = date(2024, 1, 1)
LAST_BASELINE_DAY: Final[date] = date(2026, 12, 4)
SATURDAY: Final[date] = date(2026, 12, 5)
SUNDAY: Final[date] = date(2026, 12, 6)
MONDAY: Final[date] = date(2026, 12, 7)
TUESDAY: Final[date] = date(2026, 12, 8)
EVENT_WINDOW_DAYS: Final[tuple[date, ...]] = (SATURDAY, SUNDAY, MONDAY, TUESDAY)
DAY_NAMES: Final[dict[date, str]] = {
    SATURDAY: "Saturday 5 December",
    SUNDAY: "Sunday 6 December",
    MONDAY: "Monday 7 December",
    TUESDAY: "Tuesday 8 December",
}
ANECDOTE_DAYS: Final[tuple[date, ...]] = (date(2026, 11, 26), date(2026, 11, 30))
"""Two earlier red Tempo days of the same cold spell, reported as anecdote only."""
EXPECTED_CONTRASTS: Final[int] = 41
"""The number of contrasts that the plan lists. The script stops if it finds a different number."""

HEADLINE_CONTRASTS: Final[tuple[str, ...]] = (
    "D1-Mon-evening",
    "D1b-tracking",
    "D2-routeC-capacity",
    "D2-routeC-energy",
)
"""The headline contrasts: D1's evening shape, D1b's shape-and-size verdict, and D2's Route C."""
EVENT_YEAR: Final[int] = 2026
HOURS_PER_DAY: Final[int] = 24
WINDOWS: Final[dict[str, tuple[int, int]]] = {
    "night": (0, 4),
    "daylight": (9, 15),
    "evening": (17, 21),
    "midday": MIDDAY_HOURS,
}
"""Windows of UTC hour starts, both ends included. `midday` is the shared `MIDDAY_HOURS`."""
SOLAR_DAY_HOURS: Final[tuple[int, int]] = (6, 17)
"""The hour starts 06 to 17 UTC, the 06:00 to 18:00 window of the Route A daily means."""
TRACKING_HOURS: Final[tuple[int, int]] = (8, 18)
TRACKING_MIN_CORRELATION: Final[float] = 0.8
TRACKING_MIN_HOURS_IN_BAND: Final[int] = 7
SMOOTHING_HOURS: Final[float] = 6.0
"""Time constant of the exponentially smoothed temperature anomaly, fixed before any fit."""
WINTER_MONTHS: Final[tuple[int, ...]] = (11, 12, 1, 2, 3)
"""Months in which a temperature anomaly is smoothed; elsewhere it is set to zero."""
MAX_GAP_WITHIN_RUN_DAYS: Final[int] = 4
STEP_HOURS: Final[tuple[int, ...]] = (5, 21, 23)
"""A step at hour H is the excess at H minus the excess at H - 1."""

PART_A_SLOPES_FILE: Final[str] = "table_demand_a_slopes.csv"
PART_A_SLOPE_GROUPS: Final[tuple[str, ...]] = (
    "normal_winter_weekday",
    "cold_normal_winter_weekday",
    "event_2026-12-07",
)
"""Part A's thermosensitivity bracket is the lowest and highest `mean_gw_per_c` of the primary
setting over these groups and both deltas. The same construction on the version 3 variant
(`as_planned`) gives the 1.4 to 1.8 GW per °C quoted in the plan."""


def read_thermosensitivity(*, data_dir: Path, variant: str = "base") -> tuple[float, float]:
    """Return Part A's thermosensitivity bracket, in GW per °C, from `table_demand_a_slopes.csv`.

    Args:
        data_dir: The study data folder.
        variant: `base` (Part A version 4, primary) or `as_planned` (version 3, for comparison).

    Returns:
        The lowest and highest mean slope over `PART_A_SLOPE_GROUPS` and both deltas.
    """
    path = data_dir / PART_A_SLOPES_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run fit_demand.py (Part A v4) first.")
    rows = pl.read_csv(path).filter(
        (pl.col("setting") == "primary")
        & (pl.col("variant") == variant)
        & pl.col("group").is_in(PART_A_SLOPE_GROUPS)
    )
    expected = 2 * len(PART_A_SLOPE_GROUPS)
    if rows.height != expected:
        raise ValueError(f"{path}: {rows.height} rows for variant {variant}, expected {expected}.")
    slopes = rows["mean_gw_per_c"].cast(pl.Float64)
    return float(slopes.min()), float(slopes.max())  # ty: ignore[invalid-argument-type]


CAPACITY_RATIO: Final[float] = 5.4 / 25.0
"""Self-consumption capacity (5.4 GW) over grid-metered capacity (30.4 - 5.4 = 25.0 GW), from the
RTE documents summarised in the study's scope report (RTE's Bilan electrique 2025)."""
ENERGY_RATIO: Final[float] = 0.12 / 0.88
"""Self-consumed solar share implied by ENTSO-E solar running at about 0.88 times eCO2mix solar
(this study's inference from the data, not an RTE figure)."""
RTE_ENERGY_RATIO: Final[float] = 2.9 / 30.0
"""RTE's own energy figure (Bilan electrique 2025): 2.9 TWh self-consumed of 32.9 TWh."""
ROUTE_B_HOURS: Final[tuple[int, int]] = (8, 15)
ROUTE_B_MONTHS: Final[tuple[int, ...]] = (11, 12, 1, 2)
ANALOGUE_COUNT: Final[int] = 10
THRESHOLD_MIDDAY_TEMPERATURE_C: Final[float] = 5.0
COLD_BAND_C: Final[tuple[float, float]] = (4.0, 8.0)
"""Midday temperatures at which both red and white Tempo days occur."""
MIN_DAYS_FOR_CONTRAST: Final[int] = 3

TEMPO_RED: Final[int] = 3
TEMPO_WHITE: Final[int] = 2
PARIS_TIMEZONE: Final[str] = "Europe/Paris"

ARPEGE: Final[str] = "meteofrance_arpege_europe"
IFS: Final[str] = "ecmwf_ifs025"
ICON_EU: Final[str] = "icon_eu"
AROME: Final[str] = "meteofrance_arome_france"
TEMPERATURE_MODELS: Final[tuple[tuple[str, str], ...]] = (
    (ARPEGE, "d1"),
    (ARPEGE, "d2"),
    (IFS, "d1"),
    (IFS, "d2"),
    (ICON_EU, "d1"),
    (ICON_EU, "d2"),
    (AROME, "d1"),
)
"""The seven model and lead pairs of the D1b midday-anomaly contrasts."""
AIFS: Final[str] = "ecmwf_aifs025_single"
GFS: Final[str] = "gfs_seamless"
UKMO: Final[str] = "ukmo_global_deterministic_10km"
TABLE_ONLY_TEMPERATURE_MODELS: Final[tuple[tuple[str, str], ...]] = (
    (AIFS, "d1"),
    (AIFS, "d2"),
    (GFS, "d1"),
    (GFS, "d2"),
    (UKMO, "d1"),
    (UKMO, "d2"),
)
"""The model and lead pairs that the D1b midday table lists beside `TEMPERATURE_MODELS`, so the
table covers every weather model that has a `d2` temperature forecast. These pairs add no contrast
and no hourly row: the plan's list of contrasts (`EXPECTED_CONTRASTS`) is unchanged."""

# The one place that holds the ENTSO-E timestamp windows (from the re-review of the ENTSO-E
# timestamps). `entsoe_check.corrected_generation` is not used, because its fixes are pending and
# it misses the 2023 windows.


class LagWindow(NamedTuple):
    """One run of days in which an ENTSO-E series is stamped late."""

    series: str
    first_day: date
    last_day: date
    late_hours: float
    correction: str


LAG_WINDOWS: Final[tuple[LagWindow, ...]] = (
    LagWindow(
        series="measured load",
        first_day=date(2023, 8, 1),
        last_day=date(2023, 10, 31),
        late_hours=1.0,
        correction="outside every row set",
    ),
    LagWindow(
        series="measured load",
        first_day=date(2024, 2, 1),
        last_day=date(2024, 3, 31),
        late_hours=1.0,
        correction=(
            "moved one hour earlier by build_demand_inputs.read_entsoe_load; sensitivity: dropped"
        ),
    ),
    LagWindow(
        series="measured solar",
        first_day=date(2023, 8, 25),
        last_day=date(2024, 4, 1),
        late_hours=1.0,
        correction="daylight-window tests keep the days; hourly tests drop them",
    ),
    LagWindow(
        series="solar day-ahead forecast",
        first_day=date(2023, 1, 1),
        last_day=date(2025, 7, 3),
        late_hours=0.5,
        correction="not correctable; daylight-window tests keep the days; hourly tests drop them",
    ),
    LagWindow(
        series="solar day-ahead forecast",
        first_day=date(2025, 7, 4),
        last_day=date(2026, 1, 8),
        late_hours=1.0,
        correction="hourly tests move the series one hour earlier; sensitivity: dropped",
    ),
)
"""Windows in UTC days, both ends included. The wind forecasts are uncorrected and unused here."""
LOAD_SHIFT_WINDOW: Final[tuple[date, date]] = (date(2024, 2, 1), date(2024, 3, 31))
SOLAR_ACTUAL_WINDOW: Final[tuple[date, date]] = (date(2023, 8, 25), date(2024, 4, 1))
SOLAR_FORECAST_HALF_HOUR_WINDOW: Final[tuple[date, date]] = (date(2023, 1, 1), date(2025, 7, 3))
SOLAR_FORECAST_HOUR_WINDOW: Final[tuple[date, date]] = (date(2025, 7, 4), date(2026, 1, 8))

# Figure constants.
WIDTH: Final[int] = CONTENT_WIDTH_PX - 110
TITLE_LINE: Final[int] = 100
SUBTITLE_LINE: Final[int] = 130
LIGHT_GREY: Final[str] = "#D9D9D9"
SOLID: Final[list[int]] = [1, 0]
DASHED: Final[list[int]] = [6, 4]
DOTTED: Final[list[int]] = [2, 3]
DOT_GREY: Final[str] = "#8C8C8C"
"""A neutral grey for the days that are not the subject of a chart."""


# ---------------------------------------------------------------------------------------------
# Small data structures
# ---------------------------------------------------------------------------------------------


def describe_days(*, days: list[date]) -> str:
    """Summarise a list of days as runs, such as `2024-01-02 to 2024-02-29 (42 days)`.

    Days that are at most four days apart (a weekend and a bank holiday) share a run.

    Args:
        days: The days to describe.

    Returns:
        The runs, joined by semicolons, or `none`.
    """
    if not days:
        return "none"
    ordered = sorted(days)
    runs: list[list[date]] = [[ordered[0]]]
    for day in ordered[1:]:
        if (day - runs[-1][-1]).days <= MAX_GAP_WITHIN_RUN_DAYS:
            runs[-1].append(day)
        else:
            runs.append([day])
    return "; ".join(
        f"{run[0]}" if len(run) == 1 else f"{run[0]} to {run[-1]} ({len(run)} days)" for run in runs
    )


@dataclass
class RowSet:
    """A named set of days, with the days that were dropped to make it."""

    name: str
    description: str
    dates: list[date]
    dropped: list[date]

    def table_row(self) -> dict[str, object]:
        """Return the row set as one line of the row-set table."""
        return {
            "row_set": self.name,
            "description": self.description,
            "n_days": len(self.dates),
            "first_day": min(self.dates) if self.dates else None,
            "last_day": max(self.dates) if self.dates else None,
            "dropped_days": describe_days(days=self.dropped),
        }


@dataclass
class Contrast:
    """One of the planned contrasts, with its row set, day count, and interval."""

    ident: str
    group: str
    label: str
    value: float
    unit: str
    interval: str
    row_set: str
    n_days: int
    low: float | None = None
    high: float | None = None
    points: str = ""


@dataclass
class Context:
    """Everything that the tests share."""

    frame: pl.DataFrame
    data_dir: Path
    calendar: dict[date, int]
    row_sets: dict[str, RowSet]
    draws: dict[str, np.ndarray]
    contrasts: list[Contrast]
    tables: dict[str, pl.DataFrame]
    extras: dict[str, object]


def add_contrast(*, context: Context, contrast: Contrast) -> None:
    """Record one contrast and print it, so the log shows the running count."""
    context.contrasts.append(contrast)
    interval = ""
    if contrast.low is not None and contrast.high is not None:
        interval = f" [{contrast.low:.2f}, {contrast.high:.2f}]"
    print(
        f"Contrast {len(context.contrasts):2d} ({contrast.ident}): {contrast.label} = "
        f"{contrast.value:.2f} {contrast.unit}{interval}; {contrast.row_set}, "
        f"{contrast.n_days} days",
        flush=True,
    )


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def read_solar(*, data_dir: Path) -> pl.DataFrame:
    """Read ENTSO-E's raw hourly solar day-ahead forecast and actual output, in gigawatts.

    Args:
        data_dir: The study data folder.

    Returns:
        Columns `time`, `solar_da_gw`, and `solar_actual_gw`, one row per UTC hour, uncorrected.
    """
    pieces = []
    for path in sorted(
        (data_dir / INPUTS_FOLDER / "entsoe").glob("GUI_WIND_SOLAR_GENERATION_FORECAST_SOLAR_*.csv")
    ):
        raw = pl.read_csv(path, infer_schema_length=0)
        times, _ = utc_times(frame=raw, path=path)
        pieces.append(
            raw.select(
                times.alias("time"),
                (pl.col("Day-ahead (MW)").cast(pl.Float64, strict=False) / 1000.0).alias(
                    "solar_da_gw"
                ),
                (pl.col("Actual (MW)").cast(pl.Float64, strict=False) / 1000.0).alias(
                    "solar_actual_gw"
                ),
            )
        )
    if not pieces:
        folder = data_dir / INPUTS_FOLDER / "entsoe"
        raise FileNotFoundError(f"No ENTSO-E solar file under {folder}")
    return (
        pl.concat(pieces).unique(subset=["time"], keep="first", maintain_order=False).sort("time")
    )


def read_tempo_calendar(*, data_dir: Path) -> dict[date, int]:
    """Read the Tempo calendar as a map from each day to `codeJour` (1 blue, 2 white, 3 red).

    Args:
        data_dir: The study data folder.

    Returns:
        The colour code of the Tempo day that starts at 06:00 French time on each date.
    """
    rows = json.loads((data_dir / INPUTS_FOLDER / "tempo_calendar.json").read_text())
    return {date.fromisoformat(row["dateJour"]): int(row["codeJour"]) for row in rows}


def load_frame(*, data_dir: Path) -> pl.DataFrame:
    """Build the hourly frame that every test reads.

    Args:
        data_dir: The study data folder.

    Returns:
        `demand_inputs.parquet` joined to the same-day forecast, eCO2mix solar, and ENTSO-E solar,
        with the day-ahead error `err`, the same-day error `err_j`, the raw solar error
        `solar_err` (actual minus forecast), and `solar_da_fixed_gw` (the forecast with the
        one-hour-late window moved one hour earlier).
    """
    demand = read_demand_inputs(path=data_dir / "demand_inputs.parquet")
    national = pl.read_parquet(data_dir / "national_demand_hourly.parquet").select(
        "time", "j_gw", "solar_national_gw"
    )
    solar = read_solar(data_dir=data_dir)
    in_hour_window = pl.col("time").dt.date().is_between(*SOLAR_FORECAST_HOUR_WINDOW)
    shifted = solar.select(
        (pl.col("time") - timedelta(hours=1)).alias("time"),
        pl.col("solar_da_gw").alias("solar_da_next_gw"),
    )
    return (
        demand.join(national, on="time", how="left", maintain_order="left")
        .join(solar, on="time", how="left", maintain_order="left")
        .join(shifted, on="time", how="left", maintain_order="left")
        .with_columns(
            udate=pl.col("time").dt.date(),
            hour=pl.col("time").dt.hour().cast(pl.Int32),
            err=pl.col("demand_gw") - pl.col("rte_da_gw"),
            err_j=pl.col("demand_gw") - pl.col("j_gw"),
            solar_err=pl.col("solar_actual_gw") - pl.col("solar_da_gw"),
            solar_da_fixed_gw=pl.when(in_hour_window)
            .then(pl.col("solar_da_next_gw"))
            .otherwise(pl.col("solar_da_gw")),
        )
        .with_columns(solar_err_fixed=pl.col("solar_actual_gw") - pl.col("solar_da_fixed_gw"))
        .sort("time")
    )


# ---------------------------------------------------------------------------------------------
# Row sets
# ---------------------------------------------------------------------------------------------


def in_window(*, day: date, window: tuple[date, date]) -> bool:
    """Return True if `day` lies in `window`, both ends included."""
    return window[0] <= day <= window[1]


def build_row_sets(*, frame: pl.DataFrame) -> dict[str, RowSet]:
    """Build the baseline row sets R1 to R6 (R5 and R6 are built by the tests that use them).

    Args:
        frame: The output of `load_frame`.

    Returns:
        R1, R1_2026, R1w, R2, R3, and R4, each with the days it dropped.
    """
    at_noon = frame.filter(pl.col("hour") == HOURS_PER_DAY // 2)
    complete = (
        frame.group_by("paris_date")
        .agg(
            (pl.col("demand_gw").is_not_null() & pl.col("rte_da_gw").is_not_null())
            .sum()
            .alias("n_complete")
        )
        .filter(pl.col("n_complete") == HOURS_PER_DAY)
        .select(pl.col("paris_date").alias("udate"))
    )
    missing_load = missing_rte_load_days(frame=frame.select("paris_date", "time", "rte_da_gw"))
    in_range = pl.col("udate").is_between(FIRST_BASELINE_DAY, LAST_BASELINE_DAY)
    weekday_days = sorted(
        at_noon.filter(pl.col("normal_winter_weekday") & in_range)["udate"].to_list()
    )
    r1 = [day for day in weekday_days if day not in missing_load]
    weekend = (
        at_noon.join(complete, on="udate", how="semi")
        .filter(
            (pl.col("day_of_week") >= 6)
            & pl.col("paris_date").dt.month().is_in([12, 1, 2])
            & (pl.col("holiday") == 0)
            & ~pl.col("christmas_period")
            & ~pl.col("is_event_day")
            & in_range
        )["udate"]
        .to_list()
    )
    r1w = sorted(day for day in weekend if day not in missing_load)
    solar_frame = frame.select(
        pl.col("udate").alias("day"),
        pl.col("hour").alias("start_hour"),
        pl.col("solar_da_gw").alias("rte_da_gw"),
        pl.col("solar_actual_gw").alias("entsoe_actual_gw"),
    )
    missing_solar = missing_rte_solar_days(frame=solar_frame)
    r2 = [day for day in r1 if day not in missing_solar]
    hour_clean = [
        day
        for day in r2
        if not in_window(day=day, window=SOLAR_ACTUAL_WINDOW)
        and not in_window(day=day, window=SOLAR_FORECAST_HALF_HOUR_WINDOW)
    ]
    with_radiation = set(
        frame.filter(pl.col("hour").is_between(*MIDDAY_HOURS) & pl.col("radiation").is_not_null())[
            "udate"
        ].to_list()
    )
    r4 = [day for day in r1 if day in with_radiation]
    sets = [
        RowSet(
            name="R1",
            description=(
                "Normal winter weekdays (December to February, no holiday), baseline for D1 to D4"
            ),
            dates=r1,
            dropped=sorted(set(weekday_days) - set(r1)),
        ),
        RowSet(
            name="R1_2026",
            description="R1 restricted to 2026 (sensitivity)",
            dates=[day for day in r1 if day.year == EVENT_YEAR],
            dropped=[],
        ),
        RowSet(
            name="R1w",
            description=(
                "Normal winter Saturdays and Sundays, same rules, baseline for 5 and 6 December"
            ),
            dates=r1w,
            dropped=[],
        ),
        RowSet(
            name="R2",
            description="R1 minus days with no RTE solar forecast at midday",
            dates=r2,
            dropped=sorted(set(r1) - set(r2)),
        ),
        RowSet(
            name="R3",
            description=(
                "R2 minus days in the measured-solar and half-hour forecast windows; the 4 July "
                "2025 to 8 January 2026 forecast moved one hour earlier"
            ),
            dates=hour_clean,
            dropped=sorted(set(r2) - set(hour_clean)),
        ),
        RowSet(
            name="R3_drop",
            description="R3 minus the days of the one-hour forecast window (sensitivity)",
            dates=[
                d for d in hour_clean if not in_window(day=d, window=SOLAR_FORECAST_HOUR_WINDOW)
            ],
            dropped=[d for d in hour_clean if in_window(day=d, window=SOLAR_FORECAST_HOUR_WINDOW)],
        ),
        RowSet(
            name="R1_no_load_shift",
            description=(
                "R1 minus 1 February to 31 March 2024, when ENTSO-E load ran late (sensitivity)"
            ),
            dates=[day for day in r1 if not in_window(day=day, window=LOAD_SHIFT_WINDOW)],
            dropped=[day for day in r1 if in_window(day=day, window=LOAD_SHIFT_WINDOW)],
        ),
        RowSet(
            name="R4",
            description=(
                "R1 days with SARAH-3 radiation at midday (from 25 January 2024), the analogue pool"
            ),
            dates=r4,
            dropped=sorted(set(r1) - set(r4)),
        ),
    ]
    return {row_set.name: row_set for row_set in sets}


# ---------------------------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------------------------


def iso_week_keys(*, days: list[date]) -> np.ndarray:
    """Return `iso_year * 100 + iso_week` for each day."""
    return np.array([day.isocalendar().year * 100 + day.isocalendar().week for day in days])


def week_weights(*, days: list[date]) -> np.ndarray:
    """Draw ISO-week block bootstrap weights for a set of days.

    Row 0 is all ones (the point estimate). Rows 1 to `N_RESAMPLES` give each day the number of
    times its ISO week was drawn, with `BOOTSTRAP_SEED`.

    Args:
        days: The days of the row set.

    Returns:
        An array of shape `(N_RESAMPLES + 1, len(days))`.
    """
    weeks = iso_week_keys(days=days)
    unique, inverse = np.unique(weeks, return_inverse=True)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    draws = generator.integers(0, len(unique), size=(N_RESAMPLES, len(unique)))
    counts = np.zeros((N_RESAMPLES, len(unique)))
    for row, drawn in enumerate(draws):
        counts[row] = np.bincount(drawn, minlength=len(unique))
    return np.vstack([np.ones((1, len(days))), counts[:, inverse]])


def weighted_fit(*, design: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Fit weighted least squares once per row of `weights`.

    Rows of `design` or `target` with a non-finite value get weight zero.

    Args:
        design: Shape `(n, k)`.
        target: Shape `(n,)`.
        weights: Shape `(r, n)`.

    Returns:
        Coefficients of shape `(r, k)`.
    """
    valid = np.isfinite(target) & np.isfinite(design).all(axis=1)
    x, y, w = design[valid], target[valid], weights[:, valid]
    xtwx = np.einsum("rn,nk,nl->rkl", w, x, x) + 1e-9 * np.eye(x.shape[1])
    xtwy = np.einsum("rn,nk,n->rk", w, x, y)
    return np.linalg.solve(xtwx, xtwy[..., None])[..., 0]


class Estimate(NamedTuple):
    """A point estimate with the 2.5th and 97.5th percentiles of its bootstrap draws."""

    value: float
    low: float
    high: float


def summarise(*, draws: np.ndarray) -> Estimate:
    """Return the point estimate (row 0) and the percentile interval of the other rows."""
    finite = draws[1:][np.isfinite(draws[1:])]
    if len(finite) < N_RESAMPLES // 2 or not np.isfinite(draws[0]):
        return Estimate(float(draws[0]), math.nan, math.nan)
    low, high = np.percentile(finite, [2.5, 97.5])
    return Estimate(float(draws[0]), float(low), float(high))


def day_hour_matrix(*, frame: pl.DataFrame, column: str, days: list[date]) -> np.ndarray:
    """Return a `(len(days), 24)` array of one column, NaN where an hour is missing.

    Args:
        frame: The hourly frame, with `udate` and `hour`.
        column: The column to lay out.
        days: The days to keep, in order.

    Returns:
        The matrix, one row per day and one column per UTC hour.
    """
    index = pl.DataFrame({"udate": days, "row": list(range(len(days)))})
    rows = (
        frame.select("udate", "hour", column)
        .join(index, on="udate", how="inner")
        .drop_nulls(column)
    )
    matrix = np.full((len(days), HOURS_PER_DAY), np.nan)
    matrix[rows["row"].to_numpy(), rows["hour"].to_numpy()] = rows[column].to_numpy()
    return matrix


def window_mean(*, matrix: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """Mean over a window of hour starts, NaN for a day with any hour missing."""
    part = matrix[:, window[0] : window[1] + 1]
    return np.where(np.isfinite(part).all(axis=1), part.mean(axis=1), np.nan)


def finite_mean(*, values: np.ndarray) -> float:
    """Return the mean of the finite values, or NaN if there are none."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else math.nan


def hour_means(*, matrix: np.ndarray) -> np.ndarray:
    """Return the mean of each column, ignoring NaN, without warnings on an all-NaN column."""
    counts = np.isfinite(matrix).sum(axis=0)
    sums = np.where(np.isfinite(matrix), matrix, 0.0).sum(axis=0)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def percentile_of(*, values: np.ndarray, value: float) -> float:
    """Percentage of finite `values` at or below `value`."""
    return percentile_among(normal=values, value=value)


def spearman(*, x: np.ndarray, y: np.ndarray) -> float:
    """Return the Spearman rank correlation of two arrays (average ranks for ties)."""
    ranks_x = pl.Series(x).rank(method="average").to_numpy()
    ranks_y = pl.Series(y).rank(method="average").to_numpy()
    return float(np.corrcoef(ranks_x, ranks_y)[0, 1])


def number(*, value: float, digits: int = 2, signed: bool = True) -> str:
    """Format a number for a sentence."""
    if not math.isfinite(value):
        return "not available"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def ordinal(*, value: float) -> str:
    """Format a percentile such as 97 as '97th'."""
    if not math.isfinite(value):
        return "not available"
    whole = round(value)
    suffix = "th" if 10 <= whole % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(whole % 10, "th")
    return f"{whole}{suffix}"


# ---------------------------------------------------------------------------------------------
# D1: the shape of the excess
# ---------------------------------------------------------------------------------------------


def d1_hourly(*, context: Context) -> None:  # noqa: PLR0915
    """Compute D1's hourly, window, and step tables and its ten contrasts.

    Args:
        context: The shared context; this function fills its tables and contrasts.
    """
    frame = context.frame
    r1 = context.row_sets["R1"]
    r1w = context.row_sets["R1w"]
    r1_2026 = context.row_sets["R1_2026"]
    r1_clean = context.row_sets["R1_no_load_shift"]
    matrices = {
        key: {
            column: day_hour_matrix(frame=frame, column=column, days=row_set.dates)
            for column in ("err", "err_j")
        }
        for key, row_set in (("R1", r1), ("R1w", r1w), ("R1_2026", r1_2026), ("clean", r1_clean))
    }
    solar_matrix = day_hour_matrix(
        frame=frame, column="solar_err_fixed", days=context.row_sets["R3"].dates
    )
    solar_base = hour_means(matrix=solar_matrix)
    base = {key: hour_means(matrix=value["err"]) for key, value in matrices.items()}
    base_j = hour_means(matrix=matrices["R1"]["err_j"])
    centred = matrices["R1"]["err"] - base["R1"]
    centred_j = matrices["R1"]["err_j"] - base_j
    spread = np.nanpercentile(centred, [10, 90], axis=0)

    hourly_rows: list[dict[str, object]] = []
    window_rows: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    vectors: dict[date, dict[str, np.ndarray]] = {}
    for day in EVENT_WINDOW_DAYS:
        one = frame.filter(pl.col("udate") == day)
        vector = {
            column: day_hour_matrix(frame=one, column=column, days=[day])[0]
            for column in ("err", "err_j", "solar_err")
        }
        vectors[day] = vector
        weekend = day in (SATURDAY, SUNDAY)
        own_base = base["R1w"] if weekend else base["R1"]
        own_centred = (matrices["R1w"]["err"] if weekend else matrices["R1"]["err"]) - own_base
        for hour in range(HOURS_PER_DAY):
            hourly_rows.append(  # noqa: PERF401
                {
                    "day": DAY_NAMES[day],
                    "date": day,
                    "hour_utc": hour,
                    "error_gw": vector["err"][hour],
                    "baseline_weekday_gw": base["R1"][hour],
                    "excess_vs_weekdays_gw": vector["err"][hour] - base["R1"][hour],
                    "excess_vs_weekdays_p10_gw": spread[0][hour],
                    "excess_vs_weekdays_p90_gw": spread[1][hour],
                    "percentile_among_weekdays": percentile_of(
                        values=centred[:, hour], value=vector["err"][hour] - base["R1"][hour]
                    ),
                    "excess_vs_2026_weekdays_gw": vector["err"][hour] - base["R1_2026"][hour],
                    "excess_vs_own_day_type_gw": (
                        vector["err"][hour] - own_base[hour] if weekend else math.nan
                    ),
                    "percentile_among_own_day_type": percentile_of(
                        values=own_centred[:, hour], value=vector["err"][hour] - own_base[hour]
                    ),
                    "same_day_error_gw": vector["err_j"][hour],
                    "same_day_excess_gw": vector["err_j"][hour] - base_j[hour],
                    "solar_error_gw": vector["solar_err"][hour],
                    "solar_error_normal_mean_gw": solar_base[hour],
                }
            )
        for name, window in WINDOWS.items():
            excess = window_mean(matrix=vector["err"][None, :] - own_base, window=window)[0]
            baseline_excess = window_mean(matrix=own_centred, window=window)
            weekday_excess = window_mean(matrix=vector["err"][None, :] - base["R1"], window=window)[
                0
            ]
            same_day = window_mean(matrix=vector["err_j"][None, :] - base_j, window=window)[0]
            window_rows.append(
                {
                    "day": DAY_NAMES[day],
                    "window": name,
                    "hours_utc": f"{window[0]} to {window[1]}",
                    "baseline": "R1w (weekend)" if weekend else "R1 (weekdays)",
                    "baseline_days": int(np.isfinite(baseline_excess).sum()),
                    "excess_gw": excess,
                    "percentile_among_baseline_days": percentile_of(
                        values=baseline_excess, value=excess
                    ),
                    "excess_vs_weekdays_gw": weekday_excess,
                    "excess_vs_2026_only_gw": window_mean(
                        matrix=vector["err"][None, :] - base["R1_2026"], window=window
                    )[0],
                    "excess_without_2024_load_shift_days_gw": window_mean(
                        matrix=vector["err"][None, :] - base["clean"], window=window
                    )[0],
                    "same_day_forecast_excess_gw": same_day,
                    "same_day_percentile_among_baseline_days": percentile_of(
                        values=window_mean(matrix=centred_j, window=window), value=same_day
                    ),
                    "same_day_forecast_error_gw": window_mean(
                        matrix=vector["err_j"][None, :], window=window
                    )[0],
                }
            )
        for hour in STEP_HOURS:
            step = (
                vector["err"][hour]
                - vector["err"][hour - 1]
                - (base["R1"][hour] - base["R1"][hour - 1])
            )
            normal_steps = centred[:, hour] - centred[:, hour - 1]
            step_rows.append(
                {
                    "day": DAY_NAMES[day],
                    "step_at_hour_utc": hour,
                    "excess_step_gw": step,
                    "percentile_among_weekdays": percentile_of(values=normal_steps, value=step),
                    "baseline_days": int(np.isfinite(normal_steps).sum()),
                }
            )
    windows = pl.DataFrame(window_rows)
    context.tables["d1_hourly"] = pl.DataFrame(hourly_rows)
    context.tables["d1_windows"] = windows

    # Evening share of the midday excess on Monday and Tuesday.
    for day in (MONDAY, TUESDAY):
        rows = windows.filter(pl.col("day") == DAY_NAMES[day])
        evening = rows.filter(pl.col("window") == "evening")["excess_gw"].item()
        midday = rows.filter(pl.col("window") == "midday")["excess_gw"].item()
        daylight = rows.filter(pl.col("window") == "daylight")["excess_gw"].item()
        context.extras[f"evening_share_{day:%d}"] = (evening / midday, evening / daylight)

    # The 22 to 23 UTC step across all baseline days.
    r1_weights = week_weights(days=r1.dates)
    context.draws["R1"] = r1_weights
    midday_error = window_mean(matrix=matrices["R1"]["err"], window=WINDOWS["midday"])
    step_23 = matrices["R1"]["err"][:, 23] - matrices["R1"]["err"][:, 22]
    design = np.column_stack([np.ones(len(r1.dates)), midday_error])
    slope = summarise(draws=weighted_fit(design=design, target=step_23, weights=r1_weights)[:, 1])
    mean_step = finite_mean(values=step_23)
    step_rows.append(
        {
            "day": "R1 weekdays (slope of the 22 to 23 UTC step on the midday error)",
            "step_at_hour_utc": 23,
            "excess_step_gw": slope.value,
            "percentile_among_weekdays": math.nan,
            "baseline_days": int(np.isfinite(step_23 + midday_error).sum()),
        }
    )
    step_rows.append(
        {
            "day": "R1 weekdays (mean raw step, 23 minus 22 UTC)",
            "step_at_hour_utc": 23,
            "excess_step_gw": mean_step,
            "percentile_among_weekdays": math.nan,
            "baseline_days": int(np.isfinite(step_23).sum()),
        }
    )
    context.tables["d1_steps"] = pl.DataFrame(step_rows)

    # The ten contrasts.
    for day in (MONDAY, TUESDAY):
        for name in ("night", "daylight", "evening"):
            row = windows.filter((pl.col("day") == DAY_NAMES[day]) & (pl.col("window") == name))
            value = row["excess_gw"].item()
            pct = row["percentile_among_baseline_days"].item()
            hours = row["hours_utc"].item()
            add_contrast(
                context=context,
                contrast=Contrast(
                    ident=f"D1-{day:%a}-{name}",
                    group="D1",
                    label=f"{DAY_NAMES[day]}, {name} window ({hours} UTC) excess",
                    value=value,
                    unit="GW",
                    interval=f"percentile among {row['baseline_days'].item()} baseline days",
                    row_set="R1",
                    n_days=int(row["baseline_days"].item()),
                    points=(
                        f"{DAY_NAMES[day]}'s day-ahead error in the {name} window was "
                        f"{number(value=value)} GW relative to the normal-weekday mean, at the "
                        f"{ordinal(value=pct)} percentile of the baseline days."
                    ),
                ),
            )
    for day in (SATURDAY, SUNDAY):
        row = windows.filter((pl.col("day") == DAY_NAMES[day]) & (pl.col("window") == "midday"))
        value = row["excess_gw"].item()
        add_contrast(
            context=context,
            contrast=Contrast(
                ident=f"D1-{day:%a}-midday",
                group="D1",
                label=f"{DAY_NAMES[day]}, midday excess against weekend baseline",
                value=value,
                unit="GW",
                interval=f"percentile among {row['baseline_days'].item()} baseline days",
                row_set="R1w",
                n_days=int(row["baseline_days"].item()),
                points=(
                    f"{DAY_NAMES[day]}'s midday error was {number(value=value)} GW above the "
                    f"normal-weekend mean (against weekdays: "
                    f"{number(value=row['excess_vs_weekdays_gw'].item())} GW), at the "
                    f"{ordinal(value=row['percentile_among_baseline_days'].item())} percentile."
                ),
            ),
        )
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D1-step-slope",
            group="D1",
            label="Slope of the 22 to 23 UTC step on the day's midday error",
            value=slope.value,
            unit="GW per GW",
            interval="ISO-week block bootstrap 95% interval",
            row_set="R1",
            n_days=len(r1.dates),
            low=slope.low,
            high=slope.high,
            points=(
                "Across normal weekdays the step in the error from 22 to 23 UTC changes by "
                f"{number(value=slope.value)} GW for each GW of midday error; "
                + (
                    "a slope clearly below zero would mean the daily error resets when the next "
                    "day's forecast begins."
                    if slope.high < 0
                    else "the interval includes zero."
                )
            ),
        ),
    )
    row = windows.filter((pl.col("day") == DAY_NAMES[MONDAY]) & (pl.col("window") == "midday"))
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D1-same-day-midday",
            group="D1",
            label="Monday, midday excess of RTE's same-day forecast (issue time not recorded)",
            value=row["same_day_forecast_excess_gw"].item(),
            unit="GW",
            interval="none (one day)",
            row_set="R1",
            n_days=len(r1.dates),
            points=(
                "RTE's same-day forecast, whose issue time the data does not record, missed "
                f"Monday's midday by {number(value=row['same_day_forecast_excess_gw'].item())} "
                "GW against its own normal-weekday mean."
            ),
        ),
    )
    context.extras["vectors"] = vectors
    context.extras["base_r1"] = base["R1"]
    context.extras["centred_r1"] = centred
    context.extras["centred_j_r1"] = centred_j
    context.extras["matrix_err_r1"] = matrices["R1"]["err"]


# ---------------------------------------------------------------------------------------------
# D1b: the temperature forecast against its own bias
# ---------------------------------------------------------------------------------------------


def add_temperature_errors(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add forecast-minus-measured temperature columns for every model, lead, and weighting.

    Args:
        frame: The hourly frame.

    Returns:
        The frame with one `terr__...` column per combination of `TEMPERATURE_MODELS` or
        `TABLE_ONLY_TEMPERATURE_MODELS` and weighting.
    """
    expressions = []
    for model, lead in (*TEMPERATURE_MODELS, *TABLE_ONLY_TEMPERATURE_MODELS):
        for weighting, measured in (("pop", "temperature"), ("cons", "temperature_cw")):
            column = forecast_column(
                lead=lead,
                source=model,
                variable="temperature",
                weighting=weighting,  # ty: ignore[invalid-argument-type]
            )
            expressions.append(
                (pl.col(column) - pl.col(measured)).alias(f"terr__{model}__{lead}__{weighting}")
            )
    return frame.with_columns(expressions)


def smoothed_anomaly(*, frame: pl.DataFrame, column: str, baseline: np.ndarray) -> pl.DataFrame:
    """Add the exponentially smoothed temperature anomaly of one error column.

    The anomaly is the error minus the baseline mean at the same UTC hour. It is set to zero outside
    `WINTER_MONTHS` and where the error is missing, then smoothed with time constant
    `SMOOTHING_HOURS`.

    Args:
        frame: The hourly frame, sorted by time.
        column: The forecast-minus-measured temperature column.
        baseline: The baseline mean of the error at each UTC hour.

    Returns:
        The frame with `anomaly` and `smoothed_anomaly` columns.
    """
    hours = frame["hour"].to_numpy()
    months = frame["time"].dt.month().to_numpy()
    error = frame[column].to_numpy().astype(np.float64)
    anomaly = error - baseline[hours]
    anomaly = np.where(np.isfinite(anomaly) & np.isin(months, WINTER_MONTHS), anomaly, 0.0)
    alpha = 1.0 - math.exp(-1.0 / SMOOTHING_HOURS)
    smoothed = np.zeros_like(anomaly)
    level = 0.0
    for position, value in enumerate(anomaly):
        level += alpha * (value - level)
        smoothed[position] = level
    return frame.with_columns(
        pl.Series("anomaly", anomaly), pl.Series("smoothed_anomaly", smoothed)
    )


class HourlyFit(NamedTuple):
    """Per-hour slopes of RTE's error on a regressor, with bootstrap draws."""

    slopes: np.ndarray  # shape (r + 1, 24)


def per_hour_slopes(*, error: np.ndarray, regressor: np.ndarray, weights: np.ndarray) -> HourlyFit:
    """Fit RTE's error on a regressor separately at each UTC hour, with bootstrap weights.

    Args:
        error: RTE's error, shape `(days, 24)`.
        regressor: The regressor, shape `(days, 24)`.
        weights: Bootstrap weights, shape `(r + 1, days)`.

    Returns:
        The slope draws, shape `(r + 1, 24)`; row 0 is the point estimate.
    """
    slopes = np.full((weights.shape[0], HOURS_PER_DAY), np.nan)
    for hour in range(HOURS_PER_DAY):
        design = np.column_stack([np.ones(len(error)), regressor[:, hour]])
        if np.isfinite(design[:, 1]).sum() < MIN_DAYS_FOR_CONTRAST + 2 or (
            np.nanstd(design[:, 1]) == 0
        ):
            continue
        slopes[:, hour] = weighted_fit(design=design, target=error[:, hour], weights=weights)[:, 1]
    return HourlyFit(slopes=slopes)


def d1b_temperature(*, context: Context) -> None:  # noqa: PLR0915
    """Compute D1b's anomaly tables, the implied GW, the shape-and-size verdict, and 11 contrasts.

    Args:
        context: The shared context; this function fills its tables and contrasts.
    """
    frame = add_temperature_errors(frame=context.frame)
    context.frame = frame
    r1 = context.row_sets["R1"]
    weights = context.draws["R1"]
    cold_dull = context.extras["cold_dull_dates"]
    assert isinstance(cold_dull, list)
    base_err = context.extras["base_r1"]
    matrix_err = context.extras["matrix_err_r1"]
    assert isinstance(base_err, np.ndarray)
    assert isinstance(matrix_err, np.ndarray)
    vectors = context.extras["vectors"]
    assert isinstance(vectors, dict)
    thermo = context.extras["thermo"]
    assert isinstance(thermo, tuple)
    thermo_low, thermo_high = thermo

    anomaly_rows: list[dict[str, object]] = []
    midday_rows: list[dict[str, object]] = []
    for model, lead in (*TEMPERATURE_MODELS, *TABLE_ONLY_TEMPERATURE_MODELS):
        for weighting in ("pop", "cons"):
            column = f"terr__{model}__{lead}__{weighting}"
            matrix = day_hour_matrix(frame=frame, column=column, days=r1.dates)
            base = hour_means(matrix=matrix)
            midday_all = window_mean(matrix=matrix, window=WINDOWS["midday"])
            analogue_matrix = day_hour_matrix(frame=frame, column=column, days=cold_dull)
            midday_analogue = window_mean(matrix=analogue_matrix, window=WINDOWS["midday"])
            row: dict[str, object] = {
                "model": MODEL_LABELS[model],
                "lead": lead,
                "weighting": "population" if weighting == "pop" else "heating (winter-consumption)",
                "baseline_days": int(np.isfinite(midday_all).sum()),
                "baseline_mean_midday_error_c": finite_mean(values=midday_all),
                "baseline_sd_midday_error_c": float(np.nanstd(midday_all, ddof=1)),
                "cold_dull_days": int(np.isfinite(midday_analogue).sum()),
            }
            for day in EVENT_WINDOW_DAYS:
                one = frame.filter(pl.col("udate") == day)
                vector = day_hour_matrix(frame=one, column=column, days=[day])
                midday = window_mean(matrix=vector, window=WINDOWS["midday"])[0]
                tag = f"{day:%a}".lower()
                row[f"{tag}_midday_error_c"] = midday
                row[f"{tag}_midday_anomaly_c"] = midday - row["baseline_mean_midday_error_c"]  # ty: ignore[unsupported-operator]
                row[f"{tag}_percentile_among_baseline_days"] = percentile_of(
                    values=midday_all, value=midday
                )
                row[f"{tag}_percentile_among_cold_dull_days"] = percentile_of(
                    values=midday_analogue, value=midday
                )
                if weighting == "pop" and (model, lead) in TEMPERATURE_MODELS:
                    for hour in range(HOURS_PER_DAY):
                        anomaly_rows.append(  # noqa: PERF401
                            {
                                "model": MODEL_LABELS[model],
                                "lead": lead,
                                "date": day,
                                "hour_utc": hour,
                                "error_c": vector[0][hour],
                                "anomaly_c": vector[0][hour] - base[hour],
                            }
                        )
            midday_rows.append(row)
    context.tables["d1b_anomaly_hourly"] = pl.DataFrame(anomaly_rows)
    midday_table = pl.DataFrame(midday_rows)
    context.tables["d1b_midday"] = midday_table

    for model, lead in TEMPERATURE_MODELS:
        row_frame = midday_table.filter(
            (pl.col("model") == MODEL_LABELS[model])
            & (pl.col("lead") == lead)
            & (pl.col("weighting") == "population")
        )
        anomaly = row_frame["mon_midday_anomaly_c"].item()
        pct = row_frame["mon_percentile_among_baseline_days"].item()
        add_contrast(
            context=context,
            contrast=Contrast(
                ident=f"D1b-pct-{model}-{lead}",
                group="D1b",
                label=f"Monday midday anomaly of {MODEL_LABELS[model]} {lead} temperature error",
                value=anomaly,
                unit="°C",
                interval=f"percentile {ordinal(value=pct)} among "
                f"{row_frame['baseline_days'].item()} "
                "baseline days",
                row_set="R1",
                n_days=int(row_frame["baseline_days"].item()),
                points=(
                    f"{MODEL_LABELS[model]}'s {lead} temperature error on Monday was "
                    f"{number(value=anomaly)} °C relative to its own usual midday error, at the "
                    f"{ordinal(value=pct)} percentile of normal weekdays."
                ),
            ),
        )

    # Implied gigawatts for the headline model, ARPEGE d1, population-weighted, and for IFS d1.
    implied_rows: list[dict[str, object]] = []
    curves: dict[str, dict[str, np.ndarray]] = {}
    for model in (ARPEGE, IFS):
        column = f"terr__{model}__d1__pop"
        matrix = day_hour_matrix(frame=frame, column=column, days=r1.dates)
        base = hour_means(matrix=matrix)
        fit = per_hour_slopes(error=matrix_err, regressor=matrix, weights=weights)
        for day in (MONDAY, TUESDAY):
            one = frame.filter(pl.col("udate") == day)
            vector = day_hour_matrix(frame=one, column=column, days=[day])[0]
            anomaly = vector - base
            implied_draws = fit.slopes * anomaly[None, :]
            excess = vectors[day]["err"] - base_err
            low_ii = thermo_low * anomaly
            high_ii = thermo_high * anomaly
            for hour in range(HOURS_PER_DAY):
                estimate = summarise(draws=implied_draws[:, hour])
                implied_rows.append(
                    {
                        "model": MODEL_LABELS[model],
                        "lead": "d1",
                        "date": day,
                        "hour_utc": hour,
                        "excess_gw": excess[hour],
                        "anomaly_c": anomaly[hour],
                        "slope_gw_per_c": fit.slopes[0, hour],
                        "implied_i_gw": estimate.value,
                        "implied_i_low_gw": estimate.low,
                        "implied_i_high_gw": estimate.high,
                        "implied_ii_low_gw": low_ii[hour],
                        "implied_ii_high_gw": high_ii[hour],
                    }
                )
            curves[f"{model}_{day:%a}".lower()] = {
                "excess": excess,
                "anomaly": anomaly,
                "implied_draws": implied_draws,
                "low_ii": low_ii,
                "high_ii": high_ii,
            }
    # Smoothed anomaly for ARPEGE d1 (headline model).
    column = f"terr__{ARPEGE}__d1__pop"
    matrix_arpege = day_hour_matrix(frame=frame, column=column, days=r1.dates)
    base_arpege = hour_means(matrix=matrix_arpege)
    smoothed_frame = smoothed_anomaly(frame=frame, column=column, baseline=base_arpege)
    smoothed_matrix = day_hour_matrix(
        frame=smoothed_frame, column="smoothed_anomaly", days=r1.dates
    )
    smooth_fit = per_hour_slopes(error=matrix_err, regressor=smoothed_matrix, weights=weights)
    smoothed_mon = day_hour_matrix(
        frame=smoothed_frame.filter(pl.col("udate") == MONDAY),
        column="smoothed_anomaly",
        days=[MONDAY],
    )[0]
    smoothed_tue = day_hour_matrix(
        frame=smoothed_frame.filter(pl.col("udate") == TUESDAY),
        column="smoothed_anomaly",
        days=[TUESDAY],
    )[0]
    smoothed_rows = []
    for day, vector in ((MONDAY, smoothed_mon), (TUESDAY, smoothed_tue)):
        draws = smooth_fit.slopes * vector[None, :]
        for hour in range(HOURS_PER_DAY):
            estimate = summarise(draws=draws[:, hour])
            smoothed_rows.append(
                {
                    "date": day,
                    "hour_utc": hour,
                    "smoothed_anomaly_c": vector[hour],
                    "slope_gw_per_c": smooth_fit.slopes[0, hour],
                    "implied_gw": estimate.value,
                    "implied_low_gw": estimate.low,
                    "implied_high_gw": estimate.high,
                    "implied_ii_low_gw": thermo_low * vector[hour],
                    "implied_ii_high_gw": thermo_high * vector[hour],
                }
            )
    gw_table = pl.DataFrame(implied_rows)
    context.tables["d1b_gw"] = gw_table
    context.tables["d1b_smoothed"] = pl.DataFrame(smoothed_rows)

    mon = curves[f"{ARPEGE}_mon".lower()]
    midday_slice = slice(WINDOWS["midday"][0], WINDOWS["midday"][1] + 1)
    midday_i = summarise(draws=mon["implied_draws"][:, midday_slice].mean(axis=1))
    midday_excess = float(mon["excess"][midday_slice].mean())
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D1b-implied-i",
            group="D1b",
            label="Monday midday GW implied by ARPEGE d1 anomaly, method (i): per-hour slope",
            value=midday_i.value,
            unit="GW",
            interval="ISO-week block bootstrap 95% interval of the slope",
            row_set="R1",
            n_days=len(r1.dates),
            low=midday_i.low,
            high=midday_i.high,
            points=(
                f"At the cross-day slope of RTE's error on ARPEGE's temperature error, the "
                f"anomaly implies {number(value=midday_i.value)} GW at midday, against an excess "
                f"of {number(value=midday_excess)} GW."
            ),
        ),
    )
    ii_low = float(mon["low_ii"][midday_slice].mean())
    ii_high = float(mon["high_ii"][midday_slice].mean())
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D1b-implied-ii",
            group="D1b",
            label="Monday midday GW implied by ARPEGE d1 anomaly, method (ii): Part A bracket "
            f"({thermo_low:.1f} to {thermo_high:.1f} GW per °C)",
            value=ii_low,
            unit="GW",
            interval="bracket of the thermosensitivity, not an interval",
            row_set="R1",
            n_days=len(r1.dates),
            low=ii_low,
            high=ii_high,
            points=(
                f"At Part A v4's thermosensitivity of {thermo_low:.1f} to {thermo_high:.1f} GW per "
                f"°C the anomaly implies {number(value=ii_low)} to "
                f"{number(value=ii_high)} GW at midday."
            ),
        ),
    )
    evening = slice(WINDOWS["evening"][0], WINDOWS["evening"][1] + 1)
    smooth_draws = smooth_fit.slopes * smoothed_mon[None, :]
    evening_estimate = summarise(draws=smooth_draws[:, evening].mean(axis=1))
    evening_excess = float(mon["excess"][evening].mean())
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D1b-smoothed-evening",
            group="D1b",
            label="Monday evening GW (17 to 21 UTC) implied by the smoothed ARPEGE d1 anomaly "
            "(6 h time constant)",
            value=evening_estimate.value,
            unit="GW",
            interval="ISO-week block bootstrap 95% interval of the slope",
            row_set="R1",
            n_days=len(r1.dates),
            low=evening_estimate.low,
            high=evening_estimate.high,
            points=(
                f"With a 6-hour smoothing of the anomaly the evening implied excess is "
                f"{number(value=evening_estimate.value)} GW, against an observed evening excess "
                f"of {number(value=evening_excess)} GW."
            ),
        ),
    )

    # Tracking rule on the unsmoothed method-(i) curve of the headline model.
    hours = slice(TRACKING_HOURS[0], TRACKING_HOURS[1] + 1)
    implied_point = mon["implied_draws"][0, hours]
    excess_curve = mon["excess"][hours]
    correlation = float(np.corrcoef(implied_point, excess_curve)[0, 1])
    band_low = np.minimum.reduce([implied_point, mon["low_ii"][hours], mon["high_ii"][hours]])
    band_high = np.maximum.reduce([implied_point, mon["low_ii"][hours], mon["high_ii"][hours]])
    in_band = int(((excess_curve >= band_low) & (excess_curve <= band_high)).sum())
    n_hours = TRACKING_HOURS[1] - TRACKING_HOURS[0] + 1
    tracks = correlation >= TRACKING_MIN_CORRELATION and in_band >= TRACKING_MIN_HOURS_IN_BAND
    context.extras["tracking"] = (correlation, in_band, n_hours, tracks)
    solar_curve = vectors[MONDAY]["solar_err"][hours]
    context.extras["tracking_benchmark"] = float(np.corrcoef(-solar_curve, excess_curve)[0, 1])
    context.extras["midday_excess"] = midday_excess
    context.extras["midday_implied_ii"] = (ii_low, ii_high)
    midday_anomaly = float(mon["anomaly"][midday_slice].mean())
    context.extras["midday_anomaly"] = midday_anomaly
    context.extras["needed_slope"] = midday_excess / midday_anomaly
    context.extras["evening_implied"] = (
        evening_estimate.value,
        evening_estimate.low,
        evening_estimate.high,
        evening_excess,
    )
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D1b-tracking",
            group="D1b",
            label="Shape-and-size rule: ARPEGE d1 implied curve vs Monday's excess, 08 to 18 UTC",
            value=1.0 if tracks else 0.0,
            unit="1 = accounts for the excess, 0 = does not",
            interval=f"correlation {correlation:.2f}; excess inside the band in {in_band} of "
            f"{n_hours} hours",
            row_set="R1",
            n_days=len(r1.dates),
            points=(
                "The implied curve "
                + ("accounts for" if tracks else "does not account for")
                + f" the excess by the rule fixed in advance (correlation at least "
                f"{TRACKING_MIN_CORRELATION} and at least {TRACKING_MIN_HOURS_IN_BAND} of "
                f"{n_hours} hours inside the band): correlation {correlation:.2f}, "
                f"{in_band} hours inside."
            ),
        ),
    )
    context.extras["curves"] = curves
    context.extras["smoothed_mon"] = smoothed_mon


# ---------------------------------------------------------------------------------------------
# D3: analogue days (computed before D1b, because D1b reports percentiles among the analogues)
# ---------------------------------------------------------------------------------------------


def analogue_features(*, context: Context) -> pl.DataFrame:
    """Build the five standardisable day features for the analogue pool and the event days.

    Args:
        context: The shared context, with the hourly frame and the row sets.

    Returns:
        One row per day of R1 plus Monday and Tuesday, with the five features and the midday error.
        The baseline means are over R1.
    """
    frame = context.frame
    r1 = context.row_sets["R1"]
    arpege_column = forecast_column(lead="d1", source=ARPEGE, variable="temperature")
    midday = pl.col("hour").is_between(*MIDDAY_HOURS)
    days = pl.DataFrame({"udate": [*r1.dates, MONDAY, TUESDAY]})
    daily = (
        frame.join(days, on="udate", how="semi")
        .group_by("udate")
        .agg(
            pl.col("temperature").filter(midday).mean().alias("midday_temperature_c"),
            (pl.col("temperature").max() - pl.col("temperature").min()).alias(
                "temperature_range_c"
            ),
            pl.col("radiation").filter(midday).mean().alias("midday_radiation_w_m2"),
            pl.col("temperature_72h")
            .filter(pl.col("hour") == HOURS_PER_DAY // 2)
            .first()
            .alias("temperature_72h_c"),
            (pl.col(arpege_column) - pl.col("temperature"))
            .filter(midday)
            .mean()
            .alias("arpege_error_c"),
            pl.col("err").filter(midday).mean().alias("midday_error_gw"),
        )
        .sort("udate")
    )
    baseline = daily.filter(pl.col("udate").is_in(r1.dates))
    return daily.with_columns(
        arpege_anomaly_c=pl.col("arpege_error_c") - baseline["arpege_error_c"].mean(),
        midday_excess_gw=pl.col("midday_error_gw") - baseline["midday_error_gw"].mean(),
    )


ANALOGUE_FEATURES: Final[tuple[str, ...]] = (
    "midday_temperature_c",
    "temperature_range_c",
    "midday_radiation_w_m2",
    "temperature_72h_c",
    "arpege_anomaly_c",
)


def d3_analogues(*, context: Context) -> None:
    """Compute D3's two analogue-day ranks and the analogue table.

    Args:
        context: The shared context; this function fills its table and two contrasts.
    """
    daily = context.extras["analogue_daily"]
    assert isinstance(daily, pl.DataFrame)
    pool = daily.filter(pl.col("udate").is_in(context.row_sets["R4"].dates)).drop_nulls(
        list(ANALOGUE_FEATURES)
    )
    means = {name: pool[name].mean() for name in ANALOGUE_FEATURES}
    sds = {name: pool[name].std() for name in ANALOGUE_FEATURES}
    scaled = pool.with_columns(
        [
            ((pl.col(name) - means[name]) / sds[name]).alias(f"z_{name}")
            for name in ANALOGUE_FEATURES
        ]
    )
    rows: list[dict[str, object]] = []
    contrasts: dict[date, tuple[int, int, float]] = {}
    for day in (MONDAY, TUESDAY):
        event = daily.filter(pl.col("udate") == day).row(0, named=True)
        z_event = np.array([(event[name] - means[name]) / sds[name] for name in ANALOGUE_FEATURES])
        z_pool = scaled.select([f"z_{name}" for name in ANALOGUE_FEATURES]).to_numpy()
        distance = np.sqrt(((z_pool - z_event) ** 2).sum(axis=1))
        nearest = (
            scaled.with_columns(distance=pl.Series(distance)).sort("distance").head(ANALOGUE_COUNT)
        )
        excess = event["midday_excess_gw"]
        rank = 1 + int((nearest["midday_excess_gw"] > excess).sum())
        contrasts[day] = (
            rank,
            nearest.height,
            float(nearest["midday_excess_gw"].mean()),  # ty: ignore[invalid-argument-type]
        )
        rows.extend(
            {
                "event_day": DAY_NAMES[day],
                "set": "10 nearest analogues",
                "date": row["udate"],
                "distance": row["distance"],
                **{name: row[name] for name in ANALOGUE_FEATURES},
                "midday_excess_gw": row["midday_excess_gw"],
            }
            for row in nearest.iter_rows(named=True)
        )
        rows.append(
            {
                "event_day": DAY_NAMES[day],
                "set": "event day",
                "date": day,
                "distance": 0.0,
                **{name: event[name] for name in ANALOGUE_FEATURES},
                "midday_excess_gw": excess,
            }
        )
    median_radiation = pool["midday_radiation_w_m2"].median()
    thresholded = pool.filter(
        (pl.col("midday_temperature_c") <= THRESHOLD_MIDDAY_TEMPERATURE_C)
        & (pl.col("midday_radiation_w_m2") < median_radiation)
    )
    threshold_ranks: dict[date, tuple[int, int]] = {}
    for day in (MONDAY, TUESDAY):
        event = daily.filter(pl.col("udate") == day).row(0, named=True)
        threshold_ranks[day] = (
            1 + int((thresholded["midday_excess_gw"] > event["midday_excess_gw"]).sum()),
            thresholded.height,
        )
        rows.extend(
            {
                "event_day": DAY_NAMES[day],
                "set": "thresholded set (midday temperature <= 5 C, radiation below median)",
                "date": row["udate"],
                "distance": math.nan,
                **{name: row[name] for name in ANALOGUE_FEATURES},
                "midday_excess_gw": row["midday_excess_gw"],
            }
            for row in thresholded.iter_rows(named=True)
        )
    context.tables["d3_analogues"] = pl.DataFrame(rows)
    context.extras["analogue_contrasts"] = contrasts
    context.extras["analogue_thresholded_ranks"] = threshold_ranks
    mon_rank, mon_n, mon_mean = contrasts[MONDAY]
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D3-nearest-10",
            group="D3",
            label="Monday's rank of midday excess among its 10 nearest normal days "
            "(rank 1 = largest of 11)",
            value=float(mon_rank),
            unit="rank of 11",
            interval=f"Tuesday's rank {contrasts[TUESDAY][0]} of {contrasts[TUESDAY][1] + 1}",
            row_set="R4",
            n_days=len(pool),
            points=(
                f"Monday's midday excess ranks {mon_rank} of {mon_n + 1} among itself and its "
                f"{mon_n} nearest normal days (their mean excess {number(value=mon_mean)} GW); "
                f"Tuesday ranks {contrasts[TUESDAY][0]} of {contrasts[TUESDAY][1] + 1}."
            ),
        ),
    )
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D3-thresholded",
            group="D3",
            label="Monday's rank of midday excess in the cold, dull set (sensitivity)",
            value=float(threshold_ranks[MONDAY][0]),
            unit=f"rank of {threshold_ranks[MONDAY][1] + 1}",
            interval=f"Tuesday's rank {threshold_ranks[TUESDAY][0]}",
            row_set="R4 thresholded",
            n_days=thresholded.height,
            points=(
                f"Among the {thresholded.height} normal days with a midday temperature of 5 °C "
                f"or below and radiation below the median, Monday ranks "
                f"{threshold_ranks[MONDAY][0]} and Tuesday {threshold_ranks[TUESDAY][0]}; "
                "with so few days, being above all of them says little."
            ),
        ),
    )
    context.extras["cold_dull_dates"] = thresholded["udate"].to_list()


# ---------------------------------------------------------------------------------------------
# D2: embedded solar
# ---------------------------------------------------------------------------------------------


def route_b_slopes(*, gap: pl.DataFrame) -> tuple[list[date], np.ndarray]:
    """Fit Route B's within-group slope of the load gap on metered solar, with bootstrap draws.

    Args:
        gap: Hourly rows with `udate`, `gap_gw`, `solar_national_gw`, and the fixed-effect `group`.

    Returns:
        The sorted days of the rows, and the slope draws (row 0 is the point estimate).
    """
    days = sorted(gap["udate"].unique().to_list())
    weights = week_weights(days=days)
    day_index = {day: position for position, day in enumerate(days)}
    rows_day = np.array([day_index[day] for day in gap["udate"].to_list()])
    x = gap["solar_national_gw"].to_numpy()
    y = gap["gap_gw"].to_numpy()
    _, group_index = np.unique(gap["group"].to_numpy(), return_inverse=True)
    n_groups = group_index.max() + 1
    slopes = np.zeros(weights.shape[0])
    for draw, day_weight in enumerate(weights):
        w = day_weight[rows_day]
        total = np.bincount(group_index, weights=w, minlength=n_groups)
        mean_x = np.bincount(group_index, weights=w * x, minlength=n_groups) / np.maximum(
            total, 1e-12
        )
        mean_y = np.bincount(group_index, weights=w * y, minlength=n_groups) / np.maximum(
            total, 1e-12
        )
        dx = x - mean_x[group_index]
        dy = y - mean_y[group_index]
        slopes[draw] = float((w * dx * dy).sum() / max((w * dx * dx).sum(), 1e-12))
    return days, slopes


def d2_embedded_solar(*, context: Context) -> None:  # noqa: PLR0915
    """Compute D2's three routes, the hourly slopes, and eight contrasts.

    Args:
        context: The shared context; this function fills its tables and contrasts.
    """
    frame = context.frame
    r2 = context.row_sets["R2"]
    r3 = context.row_sets["R3"]
    window = SOLAR_DAY_HOURS
    weights_r2 = week_weights(days=r2.dates)
    weights_r3 = week_weights(days=r3.dates)
    context.draws["R2"] = weights_r2
    context.draws["R3"] = weights_r3
    days_all = [*r2.dates, MONDAY, TUESDAY]

    def daily(*, column: str, days: list[date]) -> np.ndarray:
        return window_mean(
            matrix=day_hour_matrix(frame=frame, column=column, days=days), window=window
        )

    load_6_18 = daily(column="err", days=days_all)
    solar_6_18 = daily(column="solar_err", days=days_all)
    n = len(r2.dates)
    controls = {
        "ARPEGE d1": f"terr__{ARPEGE}__d1__pop",
        "IFS d1": f"terr__{IFS}__d1__pop",
        "ARPEGE d2": f"terr__{ARPEGE}__d2__pop",
        "IFS d2": f"terr__{IFS}__d2__pop",
    }
    years = np.array([day.year for day in days_all])
    weekdays = np.array([day.isoweekday() for day in days_all])
    fixed_effects = np.column_stack(
        [(years == year).astype(float) for year in sorted(set(years[:n]))[1:]]
        + [(weekdays == weekday).astype(float) for weekday in range(2, 6)]
    )
    monday_solar_6_18 = solar_6_18[n]
    midday_solar = {
        day: window_mean(
            matrix=day_hour_matrix(frame=frame, column="solar_err", days=[day]),
            window=WINDOWS["midday"],
        )[0]
        for day in (MONDAY, TUESDAY)
    }
    route_rows: list[dict[str, object]] = []
    specs: list[tuple[str, str | None]] = [
        ("A: no temperature control", None),
        ("A: with ARPEGE d1 temperature error", "ARPEGE d1"),
        ("A: with IFS d1 temperature error", "IFS d1"),
        ("A: with ARPEGE d2 temperature error (sensitivity)", "ARPEGE d2"),
        ("A: with IFS d2 temperature error (sensitivity)", "IFS d2"),
    ]
    scatter_rows: list[dict[str, object]] = []
    for position, (label, control) in enumerate(specs, start=1):
        columns = [np.ones(len(days_all)), solar_6_18]
        if control is not None:
            columns.append(daily(column=controls[control], days=days_all))
        design = np.column_stack([*columns, fixed_effects])
        used = (np.isfinite(design).all(axis=1) & np.isfinite(load_6_18))[:n]
        fit = weighted_fit(design=design[:n], target=load_6_18[:n], weights=weights_r2)
        slope = summarise(draws=fit[:, 1])
        implied = summarise(draws=fit[:, 1] * monday_solar_6_18)
        used_days = int(used.sum())
        weeks = len(set(iso_week_keys(days=[d for d, u in zip(r2.dates, used, strict=True) if u])))
        route_rows.append(
            {
                "route": label,
                "row_set": "R2",
                "n_days": used_days,
                "n_iso_weeks": weeks,
                "slope_gw_per_gw": slope.value,
                "slope_low": slope.low,
                "slope_high": slope.high,
                "monday_solar_error_06_18_gw": monday_solar_6_18,
                "implied_monday_gw_06_18_mean": implied.value,
                "implied_low": implied.low,
                "implied_high": implied.high,
                "implied_at_monday_midday_gw": slope.value * midday_solar[MONDAY],
                "unit_note": "implied = slope x Monday's solar error, both 06 to 18 UTC means; "
                "the midday column applies the same slope to Monday's midday solar error",
            }
        )
        if control is None:
            for day, x, y in zip(days_all, solar_6_18, load_6_18, strict=True):
                scatter_rows.append(
                    {
                        "date": day,
                        "kind": "event" if day in (MONDAY, TUESDAY) else "baseline",
                        "solar_error_gw": x,
                        "load_error_gw": y,
                    }
                )
        add_contrast(
            context=context,
            contrast=Contrast(
                ident=f"D2-routeA-{position}",
                group="D2",
                label=f"Route A slope of load error on solar error, {label[3:]}",
                value=slope.value,
                unit="GW load per GW solar",
                interval="ISO-week block bootstrap 95% interval",
                row_set="R2",
                n_days=used_days,
                low=slope.low,
                high=slope.high,
                points=(
                    f"On dull winter weekdays RTE's load error tends to be higher by "
                    f"{number(value=-slope.value)} GW per GW of solar shortfall ({label[3:]}); "
                    f"applied to Monday's 06 to 18 UTC mean solar error of "
                    f"{number(value=monday_solar_6_18)} GW that is {number(value=implied.value)} "
                    "GW. Route A cannot separate embedded solar from lighting and from a "
                    "common cause."
                ),
            ),
        )
    context.tables["d2_scatter"] = pl.DataFrame(scatter_rows)
    drop_days = context.row_sets["R3_drop"].dates
    keep = np.array([day in set(drop_days) for day in r2.dates])
    design_drop = np.column_stack([np.ones(len(days_all)), solar_6_18, fixed_effects])[:n][keep]
    weights_drop = week_weights(days=drop_days)
    fit_drop = weighted_fit(design=design_drop, target=load_6_18[:n][keep], weights=weights_drop)
    slope_drop = summarise(draws=fit_drop[:, 1])
    implied_drop = summarise(draws=fit_drop[:, 1] * monday_solar_6_18)
    route_rows.append(
        {
            "route": "A (no contrast): no temperature control, R3_drop days only",
            "row_set": "R3_drop",
            "n_days": int(np.isfinite(design_drop).all(axis=1).sum()),
            "n_iso_weeks": len(set(iso_week_keys(days=drop_days))),
            "slope_gw_per_gw": slope_drop.value,
            "slope_low": slope_drop.low,
            "slope_high": slope_drop.high,
            "monday_solar_error_06_18_gw": monday_solar_6_18,
            "implied_monday_gw_06_18_mean": implied_drop.value,
            "implied_low": implied_drop.low,
            "implied_high": implied_drop.high,
            "implied_at_monday_midday_gw": slope_drop.value * midday_solar[MONDAY],
            "unit_note": "sensitivity: drops every day in a timestamp window",
        }
    )

    # Secondary: midday and hourly slopes on the hourly-clean set R3 (and the drop sensitivity).
    hourly_rows: list[dict[str, object]] = []
    monday_vector = day_hour_matrix(
        frame=frame.filter(pl.col("udate") == MONDAY), column="solar_err", days=[MONDAY]
    )[0]
    for set_name, column in (("R3", "solar_err_fixed"), ("R3_drop", "solar_err")):
        row_set = context.row_sets[set_name]
        weights = weights_r3 if set_name == "R3" else week_weights(days=row_set.dates)
        load_matrix = day_hour_matrix(frame=frame, column="err", days=row_set.dates)
        solar_matrix = day_hour_matrix(frame=frame, column=column, days=row_set.dates)
        solar_midday = window_mean(matrix=solar_matrix, window=WINDOWS["midday"])
        load_midday = window_mean(matrix=load_matrix, window=WINDOWS["midday"])
        design = np.column_stack([np.ones(len(row_set.dates)), solar_midday])
        fit = summarise(
            draws=weighted_fit(design=design, target=load_midday, weights=weights)[:, 1]
        )
        route_rows.append(
            {
                "route": f"A secondary: midday (10 to 14 UTC) mean, {set_name}",
                "row_set": set_name,
                "n_days": int(np.isfinite(solar_midday + load_midday).sum()),
                "n_iso_weeks": len(set(iso_week_keys(days=row_set.dates))),
                "slope_gw_per_gw": fit.value,
                "slope_low": fit.low,
                "slope_high": fit.high,
                "monday_solar_error_06_18_gw": midday_solar[MONDAY],
                "implied_monday_gw_06_18_mean": fit.value * midday_solar[MONDAY],
                "implied_low": fit.low * midday_solar[MONDAY],
                "implied_high": fit.high * midday_solar[MONDAY],
                "implied_at_monday_midday_gw": fit.value * midday_solar[MONDAY],
                "unit_note": "midday fit; the Monday quantity column holds Monday's midday solar "
                "error",
            }
        )
        if set_name != "R3":
            continue
        for hour in range(WINDOWS["daylight"][0], WINDOWS["daylight"][1] + 1):
            design = np.column_stack([np.ones(len(row_set.dates)), solar_matrix[:, hour]])
            estimate = summarise(
                draws=weighted_fit(design=design, target=load_matrix[:, hour], weights=weights)[
                    :, 1
                ]
            )
            hourly_rows.append(
                {
                    "hour_utc": hour,
                    "row_set": set_name,
                    "n_days": int(np.isfinite(solar_matrix[:, hour] + load_matrix[:, hour]).sum()),
                    "slope_gw_per_gw": estimate.value,
                    "slope_low": estimate.low,
                    "slope_high": estimate.high,
                    "monday_solar_error_gw": monday_vector[hour],
                    "implied_gw": estimate.value * monday_vector[hour],
                    "route_c_capacity_gw": CAPACITY_RATIO * abs(monday_vector[hour]),
                    "route_c_energy_gw": ENERGY_RATIO * abs(monday_vector[hour]),
                }
            )
    context.tables["d2_hourly"] = pl.DataFrame(hourly_rows)

    # Route B: scope gap against metered solar, month-by-hour effects, ISO-week blocks.
    gap = (
        frame.filter(
            pl.col("hour").is_between(*ROUTE_B_HOURS)
            & pl.col("time").dt.month().is_in(ROUTE_B_MONTHS)
            & pl.col("demand_cons_def_gw").is_not_null()
            & pl.col("demand_entsoe_gw").is_not_null()
            & pl.col("solar_national_gw").is_not_null()
        )
        .with_columns(
            gap_gw=pl.col("demand_cons_def_gw") - pl.col("demand_entsoe_gw"),
            group=(
                pl.col("time").dt.year() * 10000 + pl.col("time").dt.month() * 100 + pl.col("hour")
            ).cast(pl.Int64),
        )
        .select("udate", "hour", "gap_gw", "solar_national_gw", "group")
    )
    b_days, slopes_b = route_b_slopes(gap=gap)
    slope_b = summarise(draws=slopes_b)
    shortfall = abs(float(midday_solar[MONDAY]))
    implied_b = summarise(draws=slopes_b * shortfall)
    route_rows.append(
        {
            "route": "B: gap between cons-def and ENTSO-E load on metered solar (month x hour "
            "effects)",
            "row_set": "Route B days (November to February, 08 to 15 UTC, to August 2026)",
            "n_days": len(b_days),
            "n_iso_weeks": len(set(iso_week_keys(days=b_days))),
            "slope_gw_per_gw": slope_b.value,
            "slope_low": slope_b.low,
            "slope_high": slope_b.high,
            "monday_solar_error_06_18_gw": -shortfall,
            "implied_monday_gw_06_18_mean": implied_b.value,
            "implied_low": implied_b.low,
            "implied_high": implied_b.high,
            "implied_at_monday_midday_gw": implied_b.value,
            "unit_note": "slope x Monday's midday ENTSO-E solar shortfall; the gap is RTE's "
            "modelled estimate of self-consumption inside cons-def",
        }
    )
    for year in sorted({day.year for day in b_days}):
        year_days, year_slopes = route_b_slopes(gap=gap.filter(pl.col("udate").dt.year() == year))
        year_slope = summarise(draws=year_slopes)
        year_implied = summarise(draws=year_slopes * shortfall)
        route_rows.append(
            {
                "route": f"B (no contrast): the same fit on {year} days only",
                "row_set": f"Route B days of {year}",
                "n_days": len(year_days),
                "n_iso_weeks": len(set(iso_week_keys(days=year_days))),
                "slope_gw_per_gw": year_slope.value,
                "slope_low": year_slope.low,
                "slope_high": year_slope.high,
                "monday_solar_error_06_18_gw": -shortfall,
                "implied_monday_gw_06_18_mean": year_implied.value,
                "implied_low": year_implied.low,
                "implied_high": year_implied.high,
                "implied_at_monday_midday_gw": year_implied.value,
                "unit_note": "slope x Monday's midday ENTSO-E solar shortfall",
            }
        )
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D2-routeB",
            group="D2",
            label="Route B slope of the cons-def minus ENTSO-E load gap on metered solar",
            value=slope_b.value,
            unit="GW per GW",
            interval="ISO-week block bootstrap 95% interval",
            row_set="Route B days",
            n_days=len(b_days),
            low=slope_b.low,
            high=slope_b.high,
            points=(
                f"Within a month and an hour, the gap grows by {number(value=slope_b.value)} GW "
                f"per GW of metered solar, which scales to {number(value=implied_b.value)} GW "
                f"on Monday's midday solar shortfall of {shortfall:.2f} GW. The gap is RTE's "
                "modelled estimate of self-consumption."
            ),
        ),
    )
    route_c = {
        "capacity": (
            CAPACITY_RATIO,
            "C: capacity ratio from RTE ({ratio:.3f}) times Monday's midday solar shortfall",
            "Route C, capacity ratio from RTE times Monday's midday solar shortfall",
        ),
        "energy": (
            ENERGY_RATIO,
            (
                "C: energy ratio from ENTSO-E against eCO2mix solar ({ratio:.3f}) times Monday's "
                "midday solar shortfall"
            ),
            (
                "Route C, energy ratio from ENTSO-E against eCO2mix solar times Monday's midday "
                "solar shortfall"
            ),
        ),
    }
    for name, (ratio, route_label, contrast_label) in route_c.items():
        value = ratio * shortfall
        route_rows.append(
            {
                "route": route_label.format(ratio=ratio),
                "row_set": "none (constants)",
                "n_days": 1,
                "n_iso_weeks": math.nan,
                "slope_gw_per_gw": ratio,
                "slope_low": math.nan,
                "slope_high": math.nan,
                "monday_solar_error_06_18_gw": -shortfall,
                "implied_monday_gw_06_18_mean": value,
                "implied_low": math.nan,
                "implied_high": math.nan,
                "implied_at_monday_midday_gw": value,
                "unit_note": "assumes self-consumed solar fell short in proportion to capacity",
            }
        )
        add_contrast(
            context=context,
            contrast=Contrast(
                ident=f"D2-routeC-{name}",
                group="D2",
                label=contrast_label,
                value=value,
                unit="GW",
                interval="none (a ratio times one day's shortfall)",
                row_set="none (constants)",
                n_days=1,
                points=(
                    f"Self-consumed solar output that did not arrive would account for up to "
                    f"about {value:.1f} GW of Monday's midday miss, if RTE's forecast assumed "
                    "the sunny day its solar forecast assumed."
                ),
            ),
        )
    route_rows.append(
        {
            "route": (
                f"C (no contrast): RTE's own energy share, 2.9 of 30.0 TWh "
                f"({RTE_ENERGY_RATIO:.3f}), times Monday's midday solar shortfall"
            ),
            "row_set": "none (constants)",
            "n_days": 1,
            "n_iso_weeks": math.nan,
            "slope_gw_per_gw": RTE_ENERGY_RATIO,
            "slope_low": math.nan,
            "slope_high": math.nan,
            "monday_solar_error_06_18_gw": -shortfall,
            "implied_monday_gw_06_18_mean": RTE_ENERGY_RATIO * shortfall,
            "implied_low": math.nan,
            "implied_high": math.nan,
            "implied_at_monday_midday_gw": RTE_ENERGY_RATIO * shortfall,
            "unit_note": "RTE's Bilan electrique 2025 energy figures; no contrast",
        }
    )
    context.tables["d2_routes"] = pl.DataFrame(route_rows)
    context.extras["monday_midday_solar"] = float(midday_solar[MONDAY])


# ---------------------------------------------------------------------------------------------
# D2b: does RTE's demand forecast allow for forecast sunshine?
# ---------------------------------------------------------------------------------------------


def d2b_sunshine(*, context: Context) -> None:
    """Compute D2b, an exploratory test of whether RTE's demand forecast allows for sunshine.

    The load error at midday is regressed on (a) the solar forecast error, and (b) the measured
    midday solar output minus its mean for the same calendar month, each with the ARPEGE d1
    temperature error and year and weekday effects, and then on both together.

    Args:
        context: The shared context; this function fills its table and four contrasts.
    """
    frame = context.frame
    r3 = context.row_sets["R3"]
    days = r3.dates
    weights = context.draws["R3"]
    midday = WINDOWS["midday"]

    def midday_mean(column: str) -> np.ndarray:
        return window_mean(
            matrix=day_hour_matrix(frame=frame, column=column, days=days), window=midday
        )

    load_error = midday_mean("err")
    solar_error = midday_mean("solar_err_fixed")
    solar_level = midday_mean("solar_actual_gw")
    months = np.array([day.month for day in days])
    solar_anomaly = solar_level.copy()
    for month in set(months):
        in_month = months == month
        solar_anomaly[in_month] = solar_level[in_month] - finite_mean(values=solar_level[in_month])
    temperature_error = midday_mean(f"terr__{ARPEGE}__d1__pop")
    years = np.array([day.year for day in days])
    weekdays = np.array([day.isoweekday() for day in days])
    fixed_effects = np.column_stack(
        [(years == year).astype(float) for year in sorted(set(years))[1:]]
        + [(weekdays == weekday).astype(float) for weekday in range(2, 6)]
    )
    specs: dict[str, dict[str, np.ndarray]] = {
        "(a) alone": {"a": solar_error},
        "(b) alone": {"b": solar_anomaly},
        "(a) and (b) together": {"a": solar_error, "b": solar_anomaly},
    }
    labels = {
        "a": "(a) solar forecast error (measured minus RTE day-ahead solar)",
        "b": "(b) measured solar output minus its mean for the month",
    }
    rows: list[dict[str, object]] = []
    estimates: dict[tuple[str, str], Estimate] = {}
    for spec, regressors in specs.items():
        design = np.column_stack(
            [np.ones(len(days)), *regressors.values(), temperature_error, fixed_effects]
        )
        used = np.isfinite(design).all(axis=1) & np.isfinite(load_error)
        fit = weighted_fit(design=design[used], target=load_error[used], weights=weights[:, used])
        for position, key in enumerate(regressors, start=1):
            estimate = summarise(draws=fit[:, position])
            estimates[(spec, key)] = estimate
            rows.append(
                {
                    "model": spec,
                    "regressor": labels[key],
                    "n_days": int(used.sum()),
                    "coefficient_gw_per_gw": estimate.value,
                    "low": estimate.low,
                    "high": estimate.high,
                    "interval_excludes_zero": estimate.low > 0 or estimate.high < 0,
                }
            )
    context.tables["d2b_sunshine"] = pl.DataFrame(rows)
    joint_a = estimates[("(a) and (b) together", "a")]
    joint_b = estimates[("(a) and (b) together", "b")]
    a_excludes = joint_a.low > 0 or joint_a.high < 0
    b_excludes = joint_b.low > 0 or joint_b.high < 0
    if a_excludes and not b_excludes:
        reading = (
            "consistent with RTE's day-ahead demand forecast allowing for forecast sunshine: the "
            "load error responds to the solar forecast error and not to the measured solar level"
        )
    elif b_excludes and not a_excludes:
        reading = (
            "consistent with RTE's day-ahead demand forecast ignoring sunshine: the load error "
            "responds to the measured solar level and not to the solar forecast error"
        )
    elif a_excludes and b_excludes:
        reading = "the load error responds to both regressors, so the data cannot separate the two"
    else:
        reading = "neither interval excludes zero, so the data cannot tell the two readings apart"
    context.extras["d2b_reading"] = reading
    n_used = int(rows[0]["n_days"])  # ty: ignore[invalid-argument-type]
    for ident, spec, key, text in (
        ("D2b-a-alone", "(a) alone", "a", "solar forecast error alone"),
        ("D2b-b-alone", "(b) alone", "b", "measured solar anomaly alone"),
        ("D2b-joint-a", "(a) and (b) together", "a", "solar forecast error, with (b) in"),
        ("D2b-joint-b", "(a) and (b) together", "b", "measured solar anomaly, with (a) in"),
    ):
        estimate = estimates[(spec, key)]
        add_contrast(
            context=context,
            contrast=Contrast(
                ident=ident,
                group="D2b",
                label=f"D2b (post hoc), midday load error on the {text}",
                value=estimate.value,
                unit="GW load per GW solar",
                interval="ISO-week block bootstrap 95% interval",
                row_set="R3",
                n_days=n_used,
                low=estimate.low,
                high=estimate.high,
                points=(
                    f"Midday load error changes by {number(value=estimate.value)} GW per GW of "
                    f"the {text} (95% interval {number(value=estimate.low)} to "
                    f"{number(value=estimate.high)}), with the ARPEGE temperature-error control "
                    "and year and weekday effects."
                ),
            ),
        )


# ---------------------------------------------------------------------------------------------
# D4: the Tempo boundaries
# ---------------------------------------------------------------------------------------------


def d4_tempo(*, context: Context) -> None:
    """Compute D4's step table and four contrasts.

    Args:
        context: The shared context; this function fills its table and contrasts.
    """
    frame = context.frame
    calendar = context.calendar
    r1 = context.row_sets["R1"]
    base = context.extras["base_r1"]
    vectors = context.extras["vectors"]
    assert isinstance(base, np.ndarray)
    assert isinstance(vectors, dict)
    udates = frame["udate"].unique().sort().to_list()
    red_days = [
        day
        for day in udates
        if calendar.get(day) == TEMPO_RED
        and day.isoweekday() <= 5
        and FIRST_BASELINE_DAY <= day <= LAST_BASELINE_DAY
    ]
    summer_time = [
        day
        for day in red_days
        if datetime(day.year, day.month, day.day, 12, tzinfo=ZoneInfo(PARIS_TIMEZONE)).utcoffset()
        != timedelta(hours=1)
    ]
    red_days = [day for day in red_days if day not in summer_time]
    matrix = day_hour_matrix(frame=frame, column="err", days=red_days)
    r5 = RowSet(
        name="R5",
        description="Calendar-red weekdays in winter time (UTC plus 1), 2024 to 4 December 2026",
        dates=[d for d, row in zip(red_days, matrix, strict=True) if np.isfinite(row).all()],
        dropped=sorted(
            [
                *summer_time,
                *(d for d, row in zip(red_days, matrix, strict=True) if not np.isfinite(row).all()),
            ]
        ),
    )
    context.row_sets["R5"] = r5
    matrix = day_hour_matrix(frame=frame, column="err", days=r5.dates)
    weights = week_weights(days=r5.dates)
    rows: list[dict[str, object]] = []
    for hour in STEP_HOURS:
        r5_steps = matrix[:, hour] - matrix[:, hour - 1] - (base[hour] - base[hour - 1])
        estimate = summarise(
            draws=weighted_fit(
                design=np.ones((len(r5.dates), 1)), target=r5_steps, weights=weights
            )[:, 0]
        )
        for day in (MONDAY, TUESDAY):
            vector = vectors[day]["err"]
            step = vector[hour] - vector[hour - 1] - (base[hour] - base[hour - 1])
            rows.append(
                {
                    "kind": "step against R5",
                    "day": DAY_NAMES[day],
                    "step_at_hour_utc": hour,
                    "excess_step_gw": step,
                    "r5_mean_excess_step_gw": estimate.value,
                    "r5_low": estimate.low,
                    "r5_high": estimate.high,
                    "percentile_among_r5_days": percentile_of(values=r5_steps, value=step),
                    "n_days": len(r5.dates),
                }
            )
            if day == MONDAY:
                add_contrast(
                    context=context,
                    contrast=Contrast(
                        ident=f"D4-step-{hour}",
                        group="D4",
                        label=f"Monday's excess step at {hour:02d} UTC minus the mean step on "
                        "past red weekdays",
                        value=step - estimate.value,
                        unit="GW",
                        interval="percentile among past red weekdays",
                        row_set="R5",
                        n_days=len(r5.dates),
                        points=(
                            f"Monday's step at {hour:02d} UTC was {number(value=step)} GW, "
                            f"against a mean of {number(value=estimate.value)} GW on "
                            f"{len(r5.dates)} "
                            f"past red weekdays (percentile "
                            f"{ordinal(value=percentile_of(values=r5_steps, value=step))}). "
                            "A step that matches the Tempo boundary would point to an undelivered "
                            "red-day response."
                        ),
                    ),
                )
    # (b) red versus white at overlapping midday temperatures, on R1 days.
    daily = (
        frame.filter(pl.col("udate").is_in(r1.dates) & pl.col("hour").is_between(*MIDDAY_HOURS))
        .group_by("udate")
        .agg(
            pl.col("err").mean().alias("error"),
            pl.col("temperature").mean().alias("temperature"),
        )
        .sort("udate")
        .filter(pl.col("temperature").is_between(*COLD_BAND_C))
    )
    colours = np.array([calendar.get(day, 0) for day in daily["udate"].to_list()])
    errors = daily["error"].to_numpy()
    red = errors[colours == TEMPO_RED]
    white = errors[colours == TEMPO_WHITE]
    band_days = daily["udate"].to_list()
    weights_b = week_weights(days=band_days)
    indicator = (colours == TEMPO_RED).astype(float)
    keep = np.isin(colours, [TEMPO_RED, TEMPO_WHITE])
    if len(red) >= MIN_DAYS_FOR_CONTRAST and len(white) >= MIN_DAYS_FOR_CONTRAST:
        design = np.column_stack([np.ones(len(errors)), indicator])
        fit = summarise(
            draws=weighted_fit(
                design=design[keep],
                target=errors[keep],
                weights=weights_b[:, keep],
            )[:, 1]
        )
    else:
        fit = Estimate(math.nan, math.nan, math.nan)
    rows.append(
        {
            "kind": "red minus white, midday temperature 4 to 8 C",
            "day": f"{len(red)} red and {len(white)} white days",
            "step_at_hour_utc": None,
            "excess_step_gw": fit.value,
            "r5_mean_excess_step_gw": None,
            "r5_low": fit.low,
            "r5_high": fit.high,
            "percentile_among_r5_days": None,
            "n_days": int(keep.sum()),
        }
    )
    add_contrast(
        context=context,
        contrast=Contrast(
            ident="D4-red-vs-white",
            group="D4",
            label="Midday error on red minus white Tempo days, midday temperature 4 to 8 C",
            value=fit.value,
            unit="GW",
            interval="ISO-week block bootstrap 95% interval",
            row_set="R1, midday temperature 4 to 8 C",
            n_days=int(keep.sum()),
            low=fit.low,
            high=fit.high,
            points=(
                f"Where both colours occur, red weekdays' midday error exceeded white weekdays' by "
                f"{number(value=fit.value)} GW ({len(red)} red and {len(white)} white days). "
                "Red days are also the colder days, so the difference is not a Tempo effect "
                "on its own."
            ),
        ),
    )
    # (c) anecdote: two earlier red days.
    base_midday = window_mean(
        matrix=context.extras["matrix_err_r1"],  # ty: ignore[invalid-argument-type]
        window=WINDOWS["midday"],
    )
    for day in ANECDOTE_DAYS:
        one = frame.filter(pl.col("udate") == day)
        vector = day_hour_matrix(frame=one, column="err", days=[day])
        midday = window_mean(matrix=vector, window=WINDOWS["midday"])[0]
        radiation = one.filter(pl.col("hour").is_between(*MIDDAY_HOURS))["radiation"].mean()
        rows.append(
            {
                "kind": "anecdote (not a contrast)",
                "day": f"{day} (calendar colour code {calendar.get(day)})",
                "step_at_hour_utc": None,
                "excess_step_gw": midday - finite_mean(values=base_midday),
                "r5_mean_excess_step_gw": radiation,
                "r5_low": None,
                "r5_high": None,
                "percentile_among_r5_days": None,
                "n_days": 1,
            }
        )
    context.tables["d4_tempo"] = pl.DataFrame(rows).cast(
        {"step_at_hour_utc": pl.Int64, "r5_low": pl.Float64, "r5_high": pl.Float64}
    )


# ---------------------------------------------------------------------------------------------
# D7: regions
# ---------------------------------------------------------------------------------------------


def read_region_temperature(*, data_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read each region's measured station temperature and ARPEGE d1 temperature, hourly.

    Args:
        data_dir: The study data folder.

    Returns:
        A pair of frames with columns `region`, `time`, and `temperature`: the weighted mean of the
        region's stations, then ARPEGE's day-ahead (`_previous_day1`) forecast at the region point.
    """
    stations = (
        pl.scan_parquet(data_dir / INPUTS_FOLDER / "station_temperature_history.parquet")
        .filter(pl.col("T").is_not_null())
        .group_by("region", "time")
        .agg(((pl.col("T") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("temperature"))
        .sort("region", "time")
        .collect()
    )
    paths = sorted(
        (data_dir / INPUTS_FOLDER / WEATHER_FOLDER).glob(f"{ARPEGE}_[0-9][0-9]_*.parquet")
    )
    forecast = (
        pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")
        .unique(subset=["region", "time"], keep="first", maintain_order=False)
        .select("region", "time", pl.col("temperature_2m").alias("temperature"))
        .sort("region", "time")
    )
    return stations, forecast


def region_features(*, temperature: pl.DataFrame) -> pl.DataFrame:
    """Return each region's midday temperature and trailing 72-hour mean at 12 UTC, per day.

    Args:
        temperature: Columns `region`, `time`, and `temperature`.

    Returns:
        Columns `region`, `udate`, `t_mid`, and `t72`.
    """
    with_mean = temperature.with_columns(
        t72=pl.col("temperature").rolling_mean_by("time", window_size="72h").over("region"),
        udate=pl.col("time").dt.date(),
        hour=pl.col("time").dt.hour(),
    )
    return with_mean.group_by("region", "udate").agg(
        pl.col("temperature")
        .filter(pl.col("hour").is_between(*MIDDAY_HOURS))
        .mean()
        .alias("t_mid"),
        pl.col("t72").filter(pl.col("hour") == HOURS_PER_DAY // 2).first().alias("t72"),
    )


def d7_regions(*, context: Context) -> None:
    """Compute D7's regional residuals, the basis-step check, and two contrasts.

    Args:
        context: The shared context; this function fills its tables and contrasts.
    """
    data_dir = context.data_dir
    r1 = context.row_sets["R1"]
    regional = pl.read_parquet(data_dir / "hourly_demand_regional.parquet").with_columns(
        udate=pl.col("time").dt.date(), hour=pl.col("time").dt.hour()
    )
    population = (
        pl.read_parquet(data_dir / INPUTS_FOLDER / "communes.parquet")
        .group_by("region")
        .agg(pl.col("population").sum())
    )
    # Put every day on ENTSO-E's basis: divide each hour's regional consumption by that hour's
    # ratio of the regional sum to ENTSO-E's load, so the 1 September 2026 basis step cancels.
    raw_regional = regional
    basis = (
        regional.group_by("time")
        .agg(pl.col("consommation").sum().alias("regions_mw"), pl.len().alias("n_regions"))
        .filter(pl.col("n_regions") == len(REGIONS))
        .join(context.frame.select("time", "demand_gw"), on="time", how="inner")
        .select("time", basis_ratio=pl.col("regions_mw") / 1000.0 / pl.col("demand_gw"))
    )
    regional = regional.join(basis, on="time", how="left").with_columns(
        consommation=pl.col("consommation") / pl.col("basis_ratio")
    )
    measured, forecast = read_region_temperature(data_dir=data_dir)
    measured_features = region_features(temperature=measured).rename(
        {"t_mid": "t_mid_m", "t72": "t72_m"}
    )
    forecast_features = region_features(temperature=forecast).rename(
        {"t_mid": "t_mid_f", "t72": "t72_f"}
    )
    midday = (
        regional.group_by("region", "udate")
        .agg(
            pl.col("consommation")
            .filter(pl.col("hour").is_between(*MIDDAY_HOURS))
            .mean()
            .alias("consumption_mw"),
            (pl.col("hour").n_unique() == HOURS_PER_DAY).alias("all_hours"),
        )
        .join(measured_features, on=["region", "udate"], how="left")
        .join(forecast_features, on=["region", "udate"], how="left")
        .with_columns(weekday=pl.col("udate").dt.weekday())
    )
    baseline = midday.filter(pl.col("udate").is_in(r1.dates) & pl.col("all_hours"))
    rows: list[dict[str, object]] = []
    anomalies: list[float] = []
    resid_measured: list[float] = []
    resid_forecast: list[float] = []
    for code, (name, _, _) in sorted(REGIONS.items()):
        train = baseline.filter(pl.col("region") == code)
        monday = midday.filter((pl.col("region") == code) & (pl.col("udate") == MONDAY))
        if monday.height != 1 or train.height < MIN_DAYS_FOR_CONTRAST * 5:
            continue
        pop = population.filter(pl.col("region") == code)["population"].item()

        def prediction(
            *, suffix: str, train: pl.DataFrame = train, monday: pl.DataFrame = monday
        ) -> float:
            def design(rows_frame: pl.DataFrame) -> np.ndarray:
                weekdays = rows_frame["weekday"].to_numpy()
                return np.column_stack(
                    [
                        np.ones(rows_frame.height),
                        rows_frame[f"t_mid_{suffix}"].to_numpy(),
                        rows_frame[f"t72_{suffix}"].to_numpy(),
                        *[(weekdays == day).astype(float) for day in range(2, 6)],
                    ]
                )

            usable = train.drop_nulls([f"t_mid_{suffix}", f"t72_{suffix}", "consumption_mw"])
            coefficients = weighted_fit(
                design=design(usable),
                target=usable["consumption_mw"].to_numpy(),
                weights=np.ones((1, usable.height)),
            )[0]
            return float(design(monday)[0] @ coefficients)

        actual = monday["consumption_mw"].item()
        residual_m = actual - prediction(suffix="m")
        residual_f = actual - prediction(suffix="f")
        error_mon = monday["t_mid_f"].item() - monday["t_mid_m"].item()
        error_base = (train["t_mid_f"] - train["t_mid_m"]).mean()
        anomaly = error_mon - error_base
        anomalies.append(anomaly)
        resid_measured.append(residual_m / pop * 1e6)
        resid_forecast.append(residual_f / pop * 1e6)
        rows.append(
            {
                "region_code": code,
                "region": name,
                "population_million": pop / 1e6,
                "baseline_days": train.height,
                "r6_baseline_days_with_forecast_temperature": train.drop_nulls(
                    ["t_mid_f", "t72_f", "consumption_mw"]
                ).height,
                "r6_baseline_days_with_measured_temperature": train.drop_nulls(
                    ["t_mid_m", "t72_m", "consumption_mw"]
                ).height,
                "monday_midday_consumption_mw": actual,
                "residual_measured_driven_mw": residual_m,
                "residual_forecast_driven_mw": residual_f,
                "residual_measured_driven_w_per_head": residual_m / pop * 1e6,
                "residual_forecast_driven_w_per_head": residual_f / pop * 1e6,
                "arpege_midday_anomaly_c": anomaly,
            }
        )
    context.tables["d7_regions"] = pl.DataFrame(rows)
    rho_f = spearman(x=np.array(anomalies), y=np.array(resid_forecast))
    rho_m = spearman(x=np.array(anomalies), y=np.array(resid_measured))
    for ident, label, value in (
        ("D7-forecast-driven", "forecast-driven residual (ARPEGE d1 temperature)", rho_f),
        ("D7-measured-driven", "measured-driven residual (station temperature)", rho_m),
    ):
        add_contrast(
            context=context,
            contrast=Contrast(
                ident=ident,
                group="D7",
                label=f"Spearman correlation across regions of the {label} per head with "
                "ARPEGE's midday anomaly",
                value=value,
                unit="rank correlation",
                interval=f"none ({len(rows)} regions; description only)",
                row_set="R6 (R1 days with every hour present, per region)",
                n_days=len(r1.dates),
                points=(
                    f"Across {len(rows)} regions the {label} per head has a rank correlation of "
                    f"{number(value=value)} with the regional ARPEGE anomaly; a description of "
                    "12 points, not a test."
                ),
            ),
        )
    # Basis step between the consolidated and the real-time regional series, 1 September 2026.
    national = context.frame.select("time", "demand_gw")
    summed = (
        raw_regional.group_by("time")
        .agg(pl.col("consommation").sum().alias("regions_mw"), pl.len().alias("n_regions"))
        .filter(pl.col("n_regions") == len(REGIONS))
        .join(national, on="time", how="inner")
        .with_columns(ratio=pl.col("regions_mw") / 1000.0 / pl.col("demand_gw"))
        .with_columns(month=pl.col("time").dt.strftime("%Y-%m"))
        .filter(pl.col("time").dt.date() >= date(2026, 1, 1))
        .group_by("month")
        .agg(
            pl.col("ratio").mean().alias("mean_ratio_of_regions_to_entsoe_load"),
            pl.len().alias("hours"),
        )
        .sort("month")
    )
    context.tables["d7_basis"] = summed


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def csv_name(*, key: str) -> str:
    """Return the CSV file name of a table key."""
    return f"table_explain_{key}.csv"


def write_tables(*, context: Context, output_dir: Path) -> None:
    """Write every table to a CSV file in the output folder."""
    for key, table in context.tables.items():
        table.write_csv(output_dir / csv_name(key=key))
    context.tables["rowsets"].write_csv(output_dir / csv_name(key="rowsets"))


def contrast_frame(*, context: Context) -> pl.DataFrame:
    """Return the contrasts as a frame with one row per contrast."""
    return pl.DataFrame(
        [
            {
                "n": position,
                "id": contrast.ident,
                "group": contrast.group,
                "contrast": contrast.label,
                "value": contrast.value,
                "unit": contrast.unit,
                "low": contrast.low,
                "high": contrast.high,
                "interval_or_percentile": contrast.interval,
                "row_set": contrast.row_set,
                "n_days": contrast.n_days,
                "headline": contrast.ident in HEADLINE_CONTRASTS,
            }
            for position, contrast in enumerate(context.contrasts, start=1)
        ],
        schema_overrides={"low": pl.Float64, "high": pl.Float64},
    )


def lag_window_table() -> pl.DataFrame:
    """Return the ENTSO-E timestamp windows as a frame."""
    return pl.DataFrame(
        [
            {
                "series": window.series,
                "first_day_utc": window.first_day,
                "last_day_utc": window.last_day,
                "late_hours": window.late_hours,
                "treatment": window.correction,
            }
            for window in LAG_WINDOWS
        ]
    )


def write_report(*, context: Context, output_dir: Path) -> None:
    """Write `report_explain_demand.md`.

    Args:
        context: The finished context.
        output_dir: The output folder.
    """
    tables = context.tables
    extras = context.extras
    correlation, in_band, n_hours, tracks = extras["tracking"]  # ty: ignore[not-iterable]
    thermo_low, thermo_high = cast("tuple[float, float]", extras["thermo"])
    thermo_v3 = cast("tuple[float, float]", extras["thermo_v3"])
    midday_anomaly = cast("float", extras["midday_anomaly"])
    midday_excess = cast("float", extras["midday_excess"])
    needed_slope = cast("float", extras["needed_slope"])
    midday_implied_ii = cast("tuple[float, float]", extras["midday_implied_ii"])
    evening_implied = cast("tuple[float, float, float, float]", extras["evening_implied"])
    benchmark = cast("float", extras["tracking_benchmark"])
    monday_share = extras["evening_share_07"]
    tuesday_share = extras["evening_share_08"]
    assert isinstance(monday_share, tuple)
    assert isinstance(tuesday_share, tuple)
    lines = [
        "# Part D: why was demand so far above RTE's forecast on 7 December 2026?",
        "",
        (
            "**Everything in this report is exploratory and post hoc.** Every test was chosen "
            "after "
            "Monday's numbers were seen. The report says that a mechanism is consistent with the "
            "data "
            "or would account for up to so many gigawatts. It does not say that a mechanism caused "
            f"the miss. The script computes {len(context.contrasts)} contrasts (listed below), "
            f"gives "
            "no p-values, and treats an interval that excludes zero as a hint, not a finding. "
            "RTE's "
            "load-forecast method and weather inputs are not public, so every statement about them "
            "is a question for RTE's forecasting team. ARPEGE is one weather model among several "
            "and "
            "is not claimed to be an input of RTE's forecast."
        ),
        "",
        (
            "Errors are actual minus forecast. Hours are UTC hour starts. Midday is the hours "
            "starting 10 to 14 UTC. Excess is an error minus its mean at the same hour on the "
            "baseline days (R1, normal winter weekdays, unless the table says otherwise). "
            "Intervals "
            f"are 95% ISO-week block bootstrap intervals from {N_RESAMPLES:,} resamples with seed "
            f"{BOOTSTRAP_SEED}, refitting each slope per resample."
        ),
        "",
        "## The contrasts",
        "",
        f"The script computed {len(context.contrasts)} contrasts (expected {EXPECTED_CONTRASTS}).",
        "",
        markdown_table(frame=contrast_frame(context=context), digits=2),
        "",
        "### What each contrast points to",
        "",
    ]
    lines += [f"- **{contrast.ident}**: {contrast.points}" for contrast in context.contrasts]
    lines += [
        "",
        "## Row sets",
        "",
        "Event days 5 to 8 December 2026 are scored only and never enter a baseline or a fit.",
        "",
        markdown_table(frame=tables["rowsets"]),
        "",
        "### ENTSO-E timestamp windows",
        "",
        (
            "These windows are the constant `LAG_WINDOWS` in the script. The daylight-window solar "
            "tests (06 to 18 UTC means) are immune to a delay of up to one hour, because winter "
            "solar output is zero outside 06 to 18 UTC."
        ),
        "",
        markdown_table(frame=lag_window_table()),
        "",
        "## D1: the shape of the excess, 5 to 8 December",
        "",
        (
            "RTE's same-day forecast has no recorded issue time, so its columns say where that "
            "forecast still missed, not when RTE updated it. Tuesday's day-ahead forecast was "
            "probably "
            "issued on Monday morning, before most of Monday's miss, so Tuesday cannot show "
            "whether "
            "RTE's forecast learned."
        ),
        "",
        "### Windows",
        "",
        markdown_table(frame=tables["d1_windows"]),
        "",
        (
            "Evening (17 to 21 UTC) as a share of the midday excess, then as a share of the "
            "daylight "
            "(09 to 15 UTC) excess: "
            f"Monday {monday_share[0]:.2f} and {monday_share[1]:.2f} "
            f"and Tuesday {tuesday_share[0]:.2f} and {tuesday_share[1]:.2f}. "
            "Read the shape, not one ratio: embedded solar predicts zero after dark; a daytime "
            "temperature-forecast error with thermal inertia predicts a tail decaying through the "
            "evening; an all-day cause predicts a flat excess."
        ),
        "",
        "### Steps at 05, 21, and 23 UTC",
        "",
        markdown_table(frame=tables["d1_steps"]),
        "",
        "### Hours",
        "",
        f"The hourly table is `{csv_name(key='d1_hourly')}` (96 rows).",
        "",
        "## D1b: the temperature forecast against its own usual bias",
        "",
        (
            "The anomaly is forecast minus measured temperature, minus the same model's mean at "
            "the same hour on baseline days. Method (ii) uses Part A v4's thermosensitivity: the "
            f"lowest and highest mean slope of the primary `base` variant over three groups and "
            f"both deltas in `{PART_A_SLOPES_FILE}` (last modified {extras['thermo_mtime']}), "
            f"which is {thermo_low:.2f} to {thermo_high:.2f} GW per °C. As a sensitivity, the "
            f"same construction on Part A version 3's `as_planned` variant gives "
            f"{thermo_v3[0]:.2f} to {thermo_v3[1]:.2f} GW per °C, which implies "
            f"{thermo_v3[0] * midday_anomaly:+.2f} to {thermo_v3[1] * midday_anomaly:+.2f} GW at "
            f"Monday midday. The midday excess ({midday_excess:+.2f} GW) divided by the ARPEGE "
            f"midday anomaly ({midday_anomaly:+.2f} °C) is {needed_slope:.2f} GW per °C, the "
            "thermosensitivity that the temperature anomaly alone would need."
        ),
        "",
        markdown_table(frame=tables["d1b_midday"], digits=2),
        "",
        (
            "**By the rule fixed before the analysis, the temperature-implied curve "
            + ("accounts for" if tracks else "does not account for")
            + " the excess.** The rule (08 to 18 UTC, ARPEGE d1, band from methods (i) and (ii)) "
            "has two parts, and both were fixed in the plan before the script existed."
        ),
        "",
        (
            f"Of the rule's two parts, the shape condition was "
            f"{'met' if correlation >= TRACKING_MIN_CORRELATION else 'not met'}: the hourly "
            f"curves correlate at {correlation:.2f} against a threshold of "
            f"{TRACKING_MIN_CORRELATION}. The size condition was "
            f"{'met' if in_band >= TRACKING_MIN_HOURS_IN_BAND else 'not met'}: the excess lay "
            f"inside the implied range in {in_band} of {n_hours} hours against a threshold of "
            f"{TRACKING_MIN_HOURS_IN_BAND}. At midday the excess ({midday_excess:+.1f} GW) is "
            f"about {midday_excess / midday_implied_ii[1]:.1f} to "
            f"{midday_excess / midday_implied_ii[0]:.1f} times the largest implied value "
            f"({midday_implied_ii[0]:+.1f} to {midday_implied_ii[1]:+.1f} GW at Part A v4's "
            f"{thermo_low:.1f} to {thermo_high:.1f} GW per °C), and would need about "
            f"{needed_slope:.1f} GW per °C."
        ),
        "",
        (
            f"A correlation over 11 hours of one day has no interval. For comparison, over the "
            f"same hours Monday's solar-shortfall curve (RTE's day-ahead solar forecast minus "
            f"measured solar) correlates with the excess at {benchmark:.2f}. The sentence the "
            "data support is that "
            "the temperature anomaly has the right daytime shape and about "
            f"{midday_implied_ii[0] / midday_excess:.1f} to "
            f"{midday_implied_ii[1] / midday_excess:.1f} of the midday size, on Part A v4's "
            "thermosensitivity."
        ),
        "",
        (
            "The evening is separate. After dark, the smoothed anomaly implies "
            f"{evening_implied[0]:+.1f} GW ({evening_implied[1]:+.1f} to "
            f"{evening_implied[2]:+.1f}) against an observed {evening_implied[3]:+.1f} GW, so the "
            "temperature reading leaves most of the evening excess unexplained."
        ),
        "",
        (
            "The verdict is the trigger that the plan set for D6 and for D7's satellite "
            "comparison. Both are deferred to a follow-on pull request because of the deadline, "
            "and D5 (Part A v4 against the hourly curve) is not computed here."
        ),
        "",
        (
            "Tension to report: Part A's toy model, given measured temperature, still missed by "
            "4 to "
            "5 GW; D5 (after the Part A v4 run) sets the two side by side hour by hour."
        ),
        "",
        "## D2: embedded (self-consumed) solar, three routes",
        "",
        markdown_table(frame=tables["d2_routes"]),
        "",
        (
            "Routes B and C bound embedded solar. Route A above that bound is lighting or residual "
            "confounding, and Route A cannot say which. A too-sunny weather forecast could drive "
            "both "
            "RTE's solar forecast and its temperature forecast, a common cause that the "
            "temperature "
            "control only partly removes. Route A minus Route C is description, never a bound."
        ),
        "",
        (
            "ENTSO-E's solar and load figures appear to leave out solar output used on site (our "
            "inference from the data; RTE's consolidated eCO2mix figures include it). ENTSO-E's "
            "own data definitions ask for gross generation at a site that both generates and "
            "consumes, which would put self-consumed output inside ENTSO-E's load, so the "
            "inference rests on the data alone. Route C's capacity "
            "ratio is RTE's: 5.4 GW of self-consumption capacity against 25.0 GW of "
            "grid-metered capacity at the end of 2025. Route C's energy ratio is this study's "
            "inference from ENTSO-E solar running at about 0.88 times eCO2mix solar, and the "
            "third row gives RTE's own energy share (2.9 of 30.0 TWh, no contrast). The ratios "
            "cut both ways. Self-consumption capacity grew through 2026, so the December 2026 "
            "ratio is probably higher than 5.4 GW suggests. On the other hand, the 5.4 GW "
            "includes partial self-consumption, whose surplus is exported, so the self-consumed "
            "share of that output is below 100%. The rows for single years show Route B's slope "
            "rising from year to year, as self-consumption grew, so the pooled slope understates "
            "the 2026 figure. The `R3_drop` row repeats Route A on the days that need no "
            "timestamp correction, with a wide interval because few days remain."
        ),
        "",
        "### D2b: does RTE's day-ahead demand forecast allow for forecast sunshine?",
        "",
        (
            "**D2b is exploratory and post hoc, added at the maintainer's request after the other "
            "tests.** The midday (10 to 14 UTC) load error on R3 days is regressed on (a) the "
            "solar forecast error (measured minus RTE's day-ahead solar forecast, moved one hour "
            "where the timestamp window needs it) and (b) the measured midday solar output minus "
            "its mean for the same calendar month. Each model includes the ARPEGE d1 midday "
            "temperature error, year effects, and weekday effects. If the demand forecast allows "
            "for forecast sunshine, the load error should respond to (a) and, once (a) is in, not "
            "to (b). If the demand forecast ignores sunshine, the load error should respond to "
            "(b), because sunnier days than usual bring lower load than forecast whatever the "
            "solar forecast said. The two regressors are correlated, so the joint fit can "
            "separate them only partly."
        ),
        "",
        markdown_table(frame=tables["d2b_sunshine"]),
        "",
        f"Reading: {extras['d2b_reading']}. This is consistent-with language only.",
        "",
        "## D3: analogue days",
        "",
        (
            f"Primary: the 10 nearest normal days on five standardised features "
            f"({', '.join(ANALOGUE_FEATURES)}). Sensitivity: the thresholded set. The 17 R1 days "
            "before 25 January 2024 have no radiation and drop out. The baseline means are over "
            "all of R1. The percentile columns of the D1b table that say `cold_dull_days` refer "
            "to the 5 normal days with midday temperature at or below 5 °C and radiation below "
            "the pool median."
        ),
        "",
        markdown_table(frame=tables["d3_analogues"].filter(pl.col("set") == "event day")),
        "",
        "## D4: the Tempo boundaries",
        "",
        markdown_table(frame=tables["d4_tempo"]),
        "",
        (
            "Excess that ignores the Tempo boundaries argues against an undelivered red-day "
            "response "
            "as the main driver. Red days are almost the same set as cold days. R5 holds only "
            "red weekdays in winter time, because the step hours (05, 21, and 23 UTC) are the "
            "Tempo boundaries in French winter time; red days in summer time (30 and 31 March "
            "2026) are dropped."
        ),
        "",
        "## D7: regions",
        "",
        markdown_table(frame=tables["d7_regions"]),
        "",
        (
            "Basis check at 1 September 2026, when the regional series changes from consolidated "
            "to "
            "real-time: the mean ratio of the sum of the regions to ENTSO-E's national load, by "
            "month."
        ),
        "",
        markdown_table(frame=tables["d7_basis"], digits=4),
        "",
        (
            "Before the regression, each hour's regional consumption is divided by that hour's "
            "ratio of the regional sum to ENTSO-E's load, which puts every day on ENTSO-E's "
            "basis. The residual levels remain approximate across the 1 September 2026 step, "
            "so only the ranks are described. The two rank correlations do not separate the "
            "forecast-driven reading from the measured-driven reading. The R6 columns of the "
            "regional table give each region's baseline days with the temperature series "
            "present."
        ),
        "",
        "## Tables written",
        "",
        *[f"- `{csv_name(key=key)}`" for key in sorted(tables)],
        "",
        "Exploratory, planned after the event.",
        "",
    ]
    (output_dir / "report_explain_demand.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def run_analysis(*, data_dir: Path) -> Context:
    """Run every test and return the context.

    Args:
        data_dir: The study data folder.

    Returns:
        The context, with every table, contrast, and figure input.
    """
    frame = load_frame(data_dir=data_dir)
    calendar = read_tempo_calendar(data_dir=data_dir)
    row_sets = build_row_sets(frame=frame)
    context = Context(
        frame=frame,
        data_dir=data_dir,
        calendar=calendar,
        row_sets=row_sets,
        draws={},
        contrasts=[],
        tables={},
        extras={},
    )
    for row_set in row_sets.values():
        print(
            f"Row set {row_set.name}: {len(row_set.dates)} days, "
            f"{len({*iso_week_keys(days=row_set.dates)})} ISO weeks, dropped "
            f"{describe_days(days=row_set.dropped)}",
            flush=True,
        )
    context.extras["thermo"] = read_thermosensitivity(data_dir=data_dir)
    context.extras["thermo_v3"] = read_thermosensitivity(data_dir=data_dir, variant="as_planned")
    context.extras["thermo_mtime"] = datetime.fromtimestamp(
        (data_dir / PART_A_SLOPES_FILE).stat().st_mtime, tz=UTC
    ).strftime("%Y-%m-%d %H:%M UTC")
    print(
        f"Part A thermosensitivity: v4 base {context.extras['thermo']}, "
        f"v3 as_planned {context.extras['thermo_v3']}, table modified "
        f"{context.extras['thermo_mtime']}",
        flush=True,
    )
    context.frame = add_temperature_errors(frame=context.frame)
    d1_hourly(context=context)
    context.extras["analogue_daily"] = analogue_features(context=context)
    d3_analogues(context=context)
    d1b_temperature(context=context)
    d2_embedded_solar(context=context)
    d2b_sunshine(context=context)
    d4_tempo(context=context)
    d7_regions(context=context)
    group_order = ("D1", "D1b", "D2", "D2b", "D3", "D4", "D7")
    context.contrasts.sort(key=lambda contrast: group_order.index(contrast.group))
    context.tables["rowsets"] = pl.DataFrame([row_set.table_row() for row_set in row_sets.values()])
    print(f"Number of contrasts computed: {len(context.contrasts)}", flush=True)
    if len(context.contrasts) != EXPECTED_CONTRASTS:
        raise RuntimeError(
            f"Computed {len(context.contrasts)} contrasts, the plan lists {EXPECTED_CONTRASTS}."
        )
    return context


def main() -> None:
    """Run the analysis, write the tables and report, and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Study data folder.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder.")
    parser.add_argument("--no-figures", action="store_true", help="Skip the figures.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = run_analysis(data_dir=args.data_dir)
    write_tables(context=context, output_dir=args.output_dir)
    write_report(context=context, output_dir=args.output_dir)
    if not args.no_figures:
        draw_figures(context=context, output_dir=args.output_dir)


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

FIGURE_TEXT: Final[list[str]] = []
"""Every piece of figure text, collected as the figures are built."""
NORMAL_WEEKDAYS: Final[str] = (
    "Normal winter weekdays are Monday-to-Friday days from December to February, from January "
    "2024 to 4 December 2026, outside public holidays, bridge days, and 24 December to 1 January."
)
RED_DAY: Final[str] = (
    "Monday and Tuesday were red days of the Tempo retail tariff of EDF (Électricité de France), "
    "whose day colours RTE sets: "
    "on a red day, Tempo customers pay the tariff's highest price from 06:00 to 22:00 French "
    "time."
)
EXCESS_AXIS: Final[str] = "GW above the normal mean at that hour"
SOLAR_AXIS: Final[str] = "GW (negative: below forecast)"
ANOMALY_AXIS: Final[str] = "Temperature anomaly (°C)"


def _wrap(*, text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width)


def _record(*, figure: str, kind: str, text: str) -> None:
    FIGURE_TEXT.append(f"- {figure}, {kind}: {text}")


def _scale(*, colours: dict[str, str]) -> alt.Scale:
    return alt.Scale(domain=list(colours), range=list(colours.values()))


LEGEND_ROW_PX: Final[int] = 20
LEGEND_PAD_PX: Final[int] = 14


def legend_block_px(*, rows: int) -> int:
    """Height in pixels that a stack of legends with `rows` entries needs above its panel."""
    return rows * LEGEND_ROW_PX + LEGEND_PAD_PX


def _legend(
    *, symbol_type: str = "stroke", y: int | None = None, symbol_opacity: float = 1.0
) -> alt.Legend:
    """Return a legend, stacked in one column when `y` is given.

    With `y`, the legend sits `y` pixels above the plot, left-aligned, so that several legends
    stack in one column instead of spreading sideways past the text column.
    """
    place: dict[str, object] = {"orient": "top"}
    if y is not None:
        place = {"orient": "none", "legendX": 0, "legendY": y}
    return alt.Legend(
        title=None,
        direction="vertical",
        symbolType=symbol_type,
        symbolStrokeWidth=2.5,
        symbolSize=300,
        symbolOpacity=symbol_opacity,
        labelFontSize=11,
        labelLimit=WIDTH,
        **place,  # ty: ignore[invalid-argument-type]
    )


def stacked_y(*, counts: list[int]) -> list[int]:
    """Return the `legendY` of each legend in a column of legends with the given row counts."""
    total = legend_block_px(rows=sum(counts))
    positions = []
    used = 0
    for count in counts:
        positions.append(-(total - used))
        used += count * LEGEND_ROW_PX
    return positions


def _title(*, figure: str, title: str, subtitle: str, offset: int = 0) -> alt.TitleParams:
    _record(figure=figure, kind="title", text=title)
    _record(figure=figure, kind="subtitle", text=subtitle)
    return alt.TitleParams(
        _wrap(text=title, width=TITLE_LINE),
        subtitle=_wrap(text=subtitle, width=SUBTITLE_LINE),
        anchor="start",
        fontSize=14,
        subtitleFontSize=11,
        subtitleColor="#444444",
        offset=offset,
    )


def _axis(*, figure: str, title: str, **kwargs: object) -> alt.Axis:
    _record(figure=figure, kind="axis title", text=title)
    return alt.Axis(title=title, **kwargs)  # ty: ignore[invalid-argument-type]


def _step_rows(*, frame: pl.DataFrame, hour_column: str) -> pl.DataFrame:
    """Repeat the last hour one hour later so that a step line fills its last hour."""
    last = frame.filter(pl.col(hour_column) == frame[hour_column].max()).with_columns(
        pl.col(hour_column) + 1
    )
    return pl.concat([frame, last])


def save_figure(*, chart: alt.TopLevelMixin, output_dir: Path, name: str) -> None:
    """Write a chart as SVG (optimised with svgo) and as a PNG preview.

    Args:
        chart: The finished chart.
        output_dir: The folder to write into.
        name: The file name without extension.
    """
    svg = output_dir / f"{name}.svg"
    chart.save(svg)  # ty: ignore[missing-attribute]
    svg.write_text(re.sub(r"(?<! )</tspan>(?=<tspan)", " </tspan>", svg.read_text()))
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(svg)],
        check=True,
    )
    chart.save(output_dir / f"{name}.png", scale_factor=2)  # ty: ignore[missing-attribute]


def _line_scales(*, series: Mapping[str, tuple[str, list[int]]]) -> tuple[alt.Scale, alt.Scale]:
    colour = alt.Scale(domain=list(series), range=[value[0] for value in series.values()])
    dash = alt.Scale(domain=list(series), range=[value[1] for value in series.values()])
    return colour, dash


def figure_hourly_excess(*, context: Context, output_dir: Path) -> None:  # noqa: PLR0915
    """Draw figure 1: the hourly excess on 5 to 8 December and the solar shortfall beneath."""
    name = "explain_hourly_excess"
    hourly = context.tables["d1_hourly"].with_columns(
        x=(pl.col("date").rank("dense") - 1) * HOURS_PER_DAY + pl.col("hour_utc")
    )
    n_baseline = len(context.row_sets["R1"].dates)
    n_solar = len(context.row_sets["R3"].dates)
    ymax = 9.0
    y_top = stacked_y(counts=[1, 2, 2])
    label_expression = "datum.value % 24 == 0 ? (datum.value == 96 ? '24' : '0') : datum.value % 24"
    x = alt.X(
        "x:Q",
        scale=alt.Scale(domain=[0, 96], nice=False),
        axis=_axis(
            figure=name,
            title="Hour of the day, UTC (French time is UTC plus 1 hour in December)",
            values=list(range(0, 97, 6)),
            labelExpr=label_expression,
            labelOverlap=False,
        ),
    )
    day_ahead = "Demand minus RTE's day-ahead forecast"
    same_day = "Demand minus RTE's same-day forecast (issue time not recorded)"
    series = {day_ahead: (ocf.BRAND_ORANGE, SOLID), same_day: (ocf.DATA_BLUE, DASHED)}
    colour_scale, dash_scale = _line_scales(series=series)
    lines_long = (
        hourly.select(
            "x",
            pl.col("excess_vs_weekdays_gw").alias("value"),
            pl.lit(day_ahead).alias("series"),
        )
        .vstack(
            hourly.select(
                "x", pl.col("same_day_excess_gw").alias("value"), pl.lit(same_day).alias("series")
            )
        )
        .sort("series", "x")
    )
    last = lines_long.group_by("series").agg(pl.all().last()).with_columns(pl.col("x") + 1)
    lines_long = pl.concat([lines_long, last.select(lines_long.columns)])
    band_label = f"Middle 80% (10th to 90th percentile) of the {n_baseline} normal winter weekdays"
    band = hourly.select(
        "x",
        pl.col("excess_vs_weekdays_p10_gw").alias("low"),
        pl.col("excess_vs_weekdays_p90_gw").alias("high"),
        pl.lit(band_label).alias("band"),
    )
    band = pl.concat([band, band.tail(1).with_columns(pl.col("x") + 1)])
    band_chart = (
        alt.Chart(band)  # ty: ignore[missing-attribute]
        .mark_area(interpolate="step-after", opacity=0.9)
        .encode(
            x=x,
            y=alt.Y("low:Q", title=EXCESS_AXIS),
            y2="high:Q",
            fill=alt.Fill(
                "band:N",
                scale=alt.Scale(domain=[band_label], range=[LIGHT_GREY]),
                legend=_legend(symbol_type="square", y=y_top[0]),
            ),
        )
    )
    _record(figure=name, kind="top panel y-axis title", text=EXCESS_AXIS)
    _record(figure=name, kind="legend", text=band_label)
    _record(figure=name, kind="legend", text=day_ahead)
    _record(figure=name, kind="legend", text=same_day)
    line_legend = _legend(y=y_top[1])
    line_chart = (
        alt.Chart(lines_long)  # ty: ignore[missing-attribute]
        .mark_line(interpolate="step-after", strokeWidth=2.5, aria=False)
        .encode(
            x=x,
            y="value:Q",
            color=alt.Color("series:N", scale=colour_scale, legend=line_legend),
            strokeDash=alt.StrokeDash("series:N", scale=dash_scale, legend=line_legend),
        )
    )
    rules_rows = []
    peak_edges = "Start and end of the red-day peak-price hours (06:00 and 22:00 French time)"
    midnight = "French midnight, where the next day-ahead forecast begins"
    rules_rows.extend(
        {"x": day_index * HOURS_PER_DAY + hour, "mark": peak_edges}
        for day_index in (2, 3)
        for hour in (5, 21)
    )
    rules_rows.extend(
        {"x": day_index * HOURS_PER_DAY + 23, "mark": midnight} for day_index in range(4)
    )
    rule_series = {peak_edges: (ocf.BLACK_1, DOTTED), midnight: (ocf.DATA_SKY, DASHED)}
    rule_colour, rule_dash = _line_scales(series=rule_series)
    rule_legend = _legend(y=y_top[2])
    _record(figure=name, kind="legend", text=peak_edges)
    _record(figure=name, kind="legend", text=midnight)
    rules = (
        alt.Chart(pl.DataFrame(rules_rows))  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=1.5)
        .encode(
            x=x,
            color=alt.Color("mark:N", scale=rule_colour, legend=rule_legend),
            strokeDash=alt.StrokeDash("mark:N", scale=rule_dash, legend=rule_legend),
        )
    )
    day_labels = pl.DataFrame(
        {
            "x": [12 + HOURS_PER_DAY * index for index in range(4)],
            "y": [ymax - 0.4] * 4,
            "text": ["Saturday 5 Dec", "Sunday 6 Dec", "Monday 7 Dec", "Tuesday 8 Dec"],
        }
    )
    for text in day_labels["text"]:
        _record(figure=name, kind="annotation", text=text)
    labels = (
        alt.Chart(day_labels)  # ty: ignore[missing-attribute]
        .mark_text(fontSize=11, fontWeight="bold", color=ocf.BLACK_1)
        .encode(x=x, y=alt.Y("y:Q", scale=alt.Scale(domain=[-2.5, ymax])), text="text:N")
    )
    top = alt.layer(band_chart, line_chart, rules, labels).properties(width=WIDTH, height=230)
    top = top.resolve_scale(color="independent", fill="independent", strokeDash="independent")

    solar_event = "Solar output minus RTE's day-ahead solar forecast"
    solar_normal = f"Same, mean of the {n_solar} normal winter weekdays with well-timed solar data"
    solar_series = {solar_event: (ocf.DATA_PURPLE, SOLID), solar_normal: (ocf.BLACK_1, DASHED)}
    solar_colour, solar_dash = _line_scales(series=solar_series)
    solar_legend = _legend(y=stacked_y(counts=[2])[0])
    solar_rows = hourly.select(
        "x", pl.col("solar_error_gw").alias("value"), pl.lit(solar_event).alias("series")
    ).vstack(
        hourly.select(
            "x",
            pl.col("solar_error_normal_mean_gw").alias("value"),
            pl.lit(solar_normal).alias("series"),
        )
    )
    last = solar_rows.group_by("series").agg(pl.all().last()).with_columns(pl.col("x") + 1)
    solar_rows = pl.concat([solar_rows, last.select(solar_rows.columns)]).sort("series", "x")
    _record(figure=name, kind="bottom panel y-axis title", text=SOLAR_AXIS)
    _record(figure=name, kind="legend", text=solar_event)
    _record(figure=name, kind="legend", text=solar_normal)
    bottom = (
        alt.Chart(solar_rows)  # ty: ignore[missing-attribute]
        .mark_line(interpolate="step-after", strokeWidth=2.5, aria=False)
        .encode(
            x=x,
            y=alt.Y("value:Q", title=SOLAR_AXIS),
            color=alt.Color("series:N", scale=solar_colour, legend=solar_legend),
            strokeDash=alt.StrokeDash("series:N", scale=solar_dash, legend=solar_legend),
        )
        .properties(width=WIDTH, height=140)
    )
    monday_rows = hourly.filter(pl.col("date") == MONDAY)
    peak = monday_rows["excess_vs_weekdays_gw"].max()
    evening = (
        context.tables["d1_windows"]
        .filter((pl.col("day") == DAY_NAMES[MONDAY]) & (pl.col("window") == "evening"))["excess_gw"]
        .item()
    )
    title = (
        "On Monday 7 December 2026, demand's gap above RTE's day-ahead forecast ran up to "
        f"{peak:.1f} GW above its normal size, and was still about {evening:.0f} GW above normal "
        "after dark"
    )
    subtitle = (
        "France, 5 to 8 December 2026, hourly, in UTC (coordinated universal time). Top panel: "
        "demand minus the day-ahead forecast of RTE (France's transmission system operator), "
        "minus that gap's mean at the same hour on normal winter weekdays, so zero is a normal "
        f"hour. {NORMAL_WEEKDAYS} Saturday and Sunday are compared with the weekday mean, not "
        "with other weekends. Bottom panel: solar output minus RTE's solar forecast, from "
        "ENTSO-E (the European Network of Transmission System Operators for Electricity). The "
        "bottom panel's dashed line leaves out the days on which ENTSO-E's solar timestamps are "
        "wrong and "
        f"cannot be corrected. {RED_DAY} The dotted lines mark the start and end of Monday's "
        "and Tuesday's peak-price hours. Exploratory, planned after the event."
    )
    chart = (
        alt.vconcat(top, bottom, spacing=legend_block_px(rows=2) + 16)  # ty: ignore[missing-attribute, invalid-argument-type]
        .resolve_scale(color="independent", fill="independent", strokeDash="independent")
        .resolve_legend(color="independent", fill="independent", strokeDash="independent")
        .properties(
            title=_title(
                figure=name,
                title=title,
                subtitle=subtitle,
                offset=0,
            )
        )
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=12)
    )
    save_figure(chart=chart, output_dir=output_dir, name=name)


def figure_temperature_anomaly(*, context: Context, output_dir: Path) -> None:
    """Draw figure 2: Monday's excess beside the gigawatts that the temperature anomaly implies."""
    name = "explain_temperature_anomaly"
    gw = context.tables["d1b_gw"].filter(pl.col("date") == MONDAY)
    smoothed = context.tables["d1b_smoothed"].filter(pl.col("date") == MONDAY)
    arpege = gw.filter(pl.col("model") == "ARPEGE")
    ifs = gw.filter(pl.col("model") == "ECMWF IFS")
    lo, hi = context.extras["thermo"]  # ty: ignore[not-iterable]
    x = alt.X(
        "hour_utc:Q",
        scale=alt.Scale(domain=[0, 24], nice=False),
        axis=_axis(
            figure=name,
            title="Hour of the day on Monday 7 December, UTC (French time is UTC plus 1 hour)",
            values=[0, 6, 12, 18, 24],
        ),
    )
    observed = "Observed excess of demand over RTE's day-ahead forecast"
    arpege_line = "Implied by ARPEGE's anomaly at the fitted slope"
    ifs_line = "Implied by ECMWF IFS's anomaly at the fitted slope"
    smooth_line = "Implied by ARPEGE's anomaly smoothed over about 6 hours"
    series = {
        observed: (ocf.BLACK_1, SOLID),
        arpege_line: (ocf.DATA_BLUE, SOLID),
        ifs_line: (ocf.DATA_PURPLE, SOLID),
        smooth_line: (ocf.DATA_GREEN, DASHED),
    }
    colour_scale, dash_scale = _line_scales(series=series)
    y_top = stacked_y(counts=[2, 4])
    legend = _legend(y=y_top[1])

    def long(*, frame: pl.DataFrame, column: str, label: str) -> pl.DataFrame:
        return _step_rows(
            frame=frame.select("hour_utc", pl.col(column).alias("value")).with_columns(
                series=pl.lit(label)
            ),
            hour_column="hour_utc",
        )

    lines = pl.concat(
        [
            long(frame=arpege, column="excess_gw", label=observed),
            long(frame=arpege, column="implied_i_gw", label=arpege_line),
            long(frame=ifs, column="implied_i_gw", label=ifs_line),
            long(frame=smoothed, column="implied_gw", label=smooth_line),
        ]
    )
    for label in series:
        _record(figure=name, kind="legend", text=label)
    interval_label = "95% interval of the ARPEGE fitted-slope curve"
    thermo_label = (
        f"Implied by ARPEGE's anomaly at the toy demand model's {lo:.1f} to {hi:.1f} GW per °C"
    )
    bands = pl.concat(
        [
            _step_rows(
                frame=arpege.select(
                    "hour_utc",
                    pl.col("implied_i_low_gw").alias("low"),
                    pl.col("implied_i_high_gw").alias("high"),
                    pl.lit(interval_label).alias("band"),
                ),
                hour_column="hour_utc",
            ),
            _step_rows(
                frame=arpege.select(
                    "hour_utc",
                    pl.col("implied_ii_low_gw").alias("low"),
                    pl.col("implied_ii_high_gw").alias("high"),
                    pl.lit(thermo_label).alias("band"),
                ),
                hour_column="hour_utc",
            ),
        ]
    )
    _record(figure=name, kind="top panel y-axis title", text=EXCESS_AXIS)
    _record(figure=name, kind="legend", text=interval_label)
    _record(figure=name, kind="legend", text=thermo_label)
    band_chart = (
        alt.Chart(bands)  # ty: ignore[missing-attribute]
        .mark_area(interpolate="step-after", opacity=0.5)
        .encode(
            x=x,
            y=alt.Y("low:Q", title=EXCESS_AXIS),
            y2="high:Q",
            fill=alt.Fill(
                "band:N",
                scale=alt.Scale(
                    domain=[interval_label, thermo_label],
                    range=[ocf.DATA_BLUE_LIGHT, ocf.BRAND_ORANGE_LIGHT],
                ),
                legend=_legend(symbol_type="square", y=y_top[0], symbol_opacity=0.5),
            ),
        )
    )
    line_chart = (
        alt.Chart(lines)  # ty: ignore[missing-attribute]
        .mark_line(interpolate="step-after", strokeWidth=2.5, aria=False)
        .encode(
            x=x,
            y="value:Q",
            color=alt.Color("series:N", scale=colour_scale, legend=legend),
            strokeDash=alt.StrokeDash("series:N", scale=dash_scale, legend=legend),
        )
    )
    top = alt.layer(band_chart, line_chart).properties(width=WIDTH, height=240)

    anomaly_rows = pl.concat(
        [
            _step_rows(
                frame=arpege.select(
                    "hour_utc", pl.col("anomaly_c").alias("value"), pl.lit("ARPEGE").alias("series")
                ),
                hour_column="hour_utc",
            ),
            _step_rows(
                frame=ifs.select(
                    "hour_utc",
                    pl.col("anomaly_c").alias("value"),
                    pl.lit("ECMWF IFS").alias("series"),
                ),
                hour_column="hour_utc",
            ),
        ]
    )
    anomaly_colour = alt.Scale(
        domain=["ARPEGE", "ECMWF IFS"], range=[ocf.DATA_BLUE, ocf.DATA_PURPLE]
    )
    _record(figure=name, kind="bottom panel y-axis title", text=ANOMALY_AXIS)
    _record(figure=name, kind="legend", text="ARPEGE")
    _record(figure=name, kind="legend", text="ECMWF IFS")
    bottom = (
        alt.Chart(anomaly_rows)  # ty: ignore[missing-attribute]
        .mark_line(interpolate="step-after", strokeWidth=2.5, aria=False)
        .encode(
            x=x,
            y=alt.Y("value:Q", title=ANOMALY_AXIS),
            color=alt.Color(
                "series:N", scale=anomaly_colour, legend=_legend(y=stacked_y(counts=[2])[0])
            ),
        )
        .properties(width=WIDTH, height=130)
    )
    title = (
        "On Monday 7 December 2026 two day-ahead temperature forecasts erred warmer than usual, "
        "in a daytime shape like the extra demand, but the extra demand they imply "
        "is smaller than the extra demand observed"
    )
    tracking = context.extras["tracking"]
    correlation, in_band, n_hours, _ = tracking  # ty: ignore[not-iterable]
    n_baseline = len(context.row_sets["R1"].dates)
    subtitle = (
        "France, Monday 7 December 2026, hourly, in UTC (French time is UTC plus 1 hour). A "
        "temperature anomaly is a weather model's forecast minus the measured temperature "
        "(Météo-France's stations, weighted by population), minus that error's mean at the same "
        "hour on normal winter weekdays. A positive anomaly means the forecast ran warmer than "
        "usual. "
        f"{NORMAL_WEEKDAYS} Bottom: the anomaly of the forecasts issued one day earlier by "
        "ARPEGE (Météo-France's global weather model) and IFS (the global weather model of the "
        "European Centre for Medium-Range Weather Forecasts). Neither weather forecast is claimed "
        "to be an input of RTE's forecast. Top: the extra demand observed (demand minus the "
        "day-ahead forecast "
        "of RTE, France's transmission system operator, above its normal size) beside the extra "
        "demand each anomaly implies. The fitted slope is the slope of RTE's error on the "
        "temperature error at each hour, across the normal winter weekdays that have that "
        f"weather model's forecast (at most {n_baseline} days). The "
        f"orange band applies the toy demand model's own temperature slope, {lo:.1f} to "
        f"{hi:.1f} GW per °C, to ARPEGE's anomaly. From "
        f"08:00 to 18:00 UTC the ARPEGE fitted-slope curve correlates with the observed curve at "
        f"{correlation:.2f}, but the observed curve lies outside the range from that curve to "
        f"the top of the toy-model-slope band in {n_hours - in_band} of {n_hours} hours. "
        "Exploratory, "
        "planned after the event."
    )
    chart = (
        alt.vconcat(top, bottom, spacing=legend_block_px(rows=2) + 16)  # ty: ignore[missing-attribute]
        .resolve_scale(color="independent", fill="independent", strokeDash="independent")
        .resolve_legend(color="independent", fill="independent", strokeDash="independent")
        .properties(
            title=_title(
                figure=name,
                title=title,
                subtitle=subtitle,
                offset=0,
            )
        )
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=12)
    )
    save_figure(chart=chart, output_dir=output_dir, name=name)


def figure_solar_scatter(*, context: Context, output_dir: Path) -> None:
    """Draw figure 3: the Route A scatter of the load error on the solar error."""
    name = "explain_solar_scatter"
    scatter = context.tables["d2_scatter"].filter(
        pl.col("solar_error_gw").is_finite() & pl.col("load_error_gw").is_finite()
    )
    routes = context.tables["d2_routes"]
    normal = scatter.filter(pl.col("kind") == "baseline")
    no_control = routes.filter(pl.col("route") == "A: no temperature control")
    slope = float(no_control["slope_gw_per_gw"].item())
    centre_x = float(normal["solar_error_gw"].mean())  # ty: ignore[invalid-argument-type]
    centre_y = float(normal["load_error_gw"].mean())  # ty: ignore[invalid-argument-type]
    intercept = centre_y - slope * centre_x
    plain = f"Normal winter weekdays ({normal.height} days)"
    fit = f"Fitted slope, {-slope:.2f} GW per GW, through the normal weekdays' mean"
    mon = "Monday 7 December"
    tue = "Tuesday 8 December"
    dates = scatter["date"].to_list()
    labels = [mon if day == MONDAY else tue if day == TUESDAY else plain for day in dates]
    points = scatter.with_columns(group=pl.Series(labels))
    colours = {plain: DOT_GREY, mon: ocf.BRAND_ORANGE, tue: ocf.DATA_PURPLE}
    for label in colours:
        _record(figure=name, kind="legend", text=label)
    x_min = float(scatter["solar_error_gw"].min())  # ty: ignore[invalid-argument-type]
    x_max = float(scatter["solar_error_gw"].max())  # ty: ignore[invalid-argument-type]
    line_rows = pl.DataFrame(
        {
            "x": [x_min, x_max],
            "y": [slope * x_min + intercept, slope * x_max + intercept],
            "series": [fit, fit],
        }
    )
    _record(figure=name, kind="legend", text=fit)
    x_title = "Solar output minus RTE's day-ahead solar forecast, 06:00 to 18:00 UTC mean (GW)"
    y_title = "Demand minus RTE's day-ahead forecast, 06:00 to 18:00 UTC mean (GW)"
    y_top = stacked_y(counts=[3, 1])
    dot_legend = alt.Legend(
        title=None,
        orient="none",
        legendX=0,
        legendY=y_top[0],
        direction="vertical",
        symbolSize=120,
        labelFontSize=11,
        labelLimit=WIDTH,
    )
    x = alt.X("solar_error_gw:Q", axis=_axis(figure=name, title=x_title))
    y = alt.Y("load_error_gw:Q", axis=_axis(figure=name, title=y_title))
    dots = (
        alt.Chart(points)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, opacity=0.85, size=110, aria=False)
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                legend=dot_legend,
            ),
        )
    )
    line = (
        alt.Chart(line_rows)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=2.5, aria=False)
        .encode(
            x="x:Q",
            y="y:Q",
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=[fit], range=[ocf.DATA_BLUE]),
                legend=_legend(y=y_top[1]),
            ),
        )
    )
    chart = (
        alt.layer(dots, line).resolve_scale(color="independent").properties(width=WIDTH, height=300)  # ty: ignore[missing-attribute]
    )
    arpege = routes.filter(pl.col("route") == "A: with ARPEGE d1 temperature error")
    route_c = routes.filter(pl.col("route").str.contains("capacity ratio"))
    route_c_energy = routes.filter(pl.col("route").str.starts_with("C: energy ratio"))
    route_b = routes.filter(pl.col("route").str.starts_with("B: gap"))
    title = (
        "On normal winter weekdays when solar output fell short of its forecast, demand tended "
        "to run above RTE's forecast; Monday 7 December 2026 had both the largest solar shortfall "
        "and the largest demand excess of the days drawn"
    )
    subtitle = (
        "France. Each dot is one day: a normal winter weekday or one of the two event days. "
        f"{NORMAL_WEEKDAYS} Both axes are means over 06:00 to 18:00 UTC of measured value minus "
        "the day-ahead forecast of RTE, France's transmission system operator. "
        f"Allowing for year and weekday effects, the slope is "
        f"{-no_control['slope_gw_per_gw'].item():.2f} GW of extra demand per GW of missing solar "
        f"output (95% interval {-no_control['slope_high'].item():.2f} to "
        f"{-no_control['slope_low'].item():.2f}). Allowing also for the error of ARPEGE's "
        f"temperature forecast, the slope is {-arpege['slope_gw_per_gw'].item():.2f} GW per GW "
        f"(95% interval {-arpege['slope_high'].item():.2f} to "
        f"{-arpege['slope_low'].item():.2f}). ENTSO-E's solar and load figures appear to leave "
        "out solar output used on site, which RTE's consolidated éCO2mix figures include. That "
        "reading is our inference from the data and contradicts ENTSO-E's own definitions, which "
        "ask for gross generation at such sites. If ENTSO-E's figures do leave that output out, "
        "self-consumed solar output missing on Monday added to measured demand over the hours "
        "starting 10:00 to "
        "14:00 UTC, by three estimates: about "
        f"{route_c['implied_at_monday_midday_gw'].item():.1f} GW from scaling Monday's solar "
        "shortfall by RTE's ratio of self-consumption capacity to grid-metered capacity (5.4 to "
        "25.0 GW at the end of 2025); "
        f"{route_b['implied_at_monday_midday_gw'].item():.1f} GW from the slope of the gap "
        "between éCO2mix's and ENTSO-E's consumption on solar output; and "
        f"{route_c_energy['implied_at_monday_midday_gw'].item():.1f} GW from the ratio of "
        "ENTSO-E's to éCO2mix's solar output. The rest of the slope may be lighting or other "
        "causes that this chart cannot separate. Exploratory, planned after the event."
    )
    chart = (
        chart.properties(title=_title(figure=name, title=title, subtitle=subtitle, offset=0))
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=12)
    )
    save_figure(chart=chart, output_dir=output_dir, name=name)


def _larger_than(*, rank: int, n: int) -> str:
    """Say how an event day's excess compares with its `n` nearest normal days, given its rank.

    Args:
        rank: The event day's rank among itself and its `n` nearest days, 1 for the largest.
        n: How many nearest days the event day is compared with.

    Returns:
        A phrase such as "larger than on any of its 10" or "larger than on all but 1 of its 10".
    """
    if rank == 1:
        return f"larger than on any of its {n}"
    return f"larger than on all but {rank - 1} of its {n}"


def figure_analogues(*, context: Context, output_dir: Path) -> None:
    """Draw figure 4: the midday excess on the nearest analogue days, with the event day marked."""
    name = "explain_analogues"
    table = context.tables["d3_analogues"]
    panels = []
    near = "Nearest normal winter weekdays"
    zero = "Mean of all normal winter weekdays (zero)"
    for day, colour in ((MONDAY, ocf.BRAND_ORANGE), (TUESDAY, ocf.DATA_PURPLE)):
        sub = (
            table.filter(
                (pl.col("event_day") == DAY_NAMES[day])
                & pl.col("set").is_in(["10 nearest analogues", "event day"])
            )
            .with_columns(
                row=pl.when(pl.col("set") == "event day")
                .then(pl.lit(DAY_NAMES[day]))
                .otherwise(pl.col("date").cast(pl.String)),
                group=pl.when(pl.col("set") == "event day")
                .then(pl.lit(DAY_NAMES[day]))
                .otherwise(pl.lit(near)),
            )
            .sort("midday_excess_gw", descending=True)
        )
        order = sub["row"].to_list()
        rank = order.index(DAY_NAMES[day]) + 1
        colours = {near: DOT_GREY, DAY_NAMES[day]: colour}
        shapes = {near: "circle", DAY_NAMES[day]: "diamond"}
        for label in colours:
            _record(figure=name, kind="legend", text=label)
        x = alt.X(
            "midday_excess_gw:Q",
            axis=_axis(
                figure=name,
                title="Demand minus RTE's day-ahead forecast at midday (10:00 to 14:00 UTC), "
                "above the normal mean (GW)",
            ),
        )
        y_top = stacked_y(counts=[2, 1])
        legend = alt.Legend(
            title=None,
            orient="none",
            legendX=0,
            legendY=y_top[0],
            direction="vertical",
            symbolSize=140,
            labelFontSize=11,
            labelLimit=WIDTH,
        )
        dots = (
            alt.Chart(sub)  # ty: ignore[missing-attribute]
            .mark_point(filled=True, size=130, aria=False)
            .encode(
                x=x,
                y=alt.Y("row:N", sort=order, title=None),
                color=alt.Color(
                    "group:N",
                    scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                    legend=legend,
                ),
                shape=alt.Shape(
                    "group:N",
                    scale=alt.Scale(domain=list(shapes), range=list(shapes.values())),
                    legend=legend,
                ),
            )
        )
        rule = (
            alt.Chart(pl.DataFrame({"x": [0.0], "series": [zero]}))  # ty: ignore[missing-attribute]
            .mark_rule(strokeWidth=1.5)
            .encode(
                x="x:Q",
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=[zero], range=[ocf.BLACK_1]),
                    legend=_legend(y=y_top[1]),
                ),
                strokeDash=alt.StrokeDash(
                    "series:N",
                    scale=alt.Scale(domain=[zero], range=[DOTTED]),
                    legend=_legend(y=y_top[1]),
                ),
            )
        )
        _record(figure=name, kind="legend", text=zero)
        panel = (
            alt.layer(dots, rule)  # ty: ignore[missing-attribute]
            .resolve_scale(color="independent", shape="independent", strokeDash="independent")
            .properties(width=WIDTH - 40, height=220)
        )
        panels.append((panel, rank, len(order)))
    ranks = context.extras["analogue_contrasts"]
    assert isinstance(ranks, dict)
    monday_rank, monday_n, _ = ranks[MONDAY]
    tuesday_rank, tuesday_n, _ = ranks[TUESDAY]
    title = (
        "At midday, demand's excess over RTE's forecast on Monday 7 December 2026 was "
        f"{_larger_than(rank=monday_rank, n=monday_n)} most similar normal winter weekdays, "
        f"and on Tuesday 8 December {_larger_than(rank=tuesday_rank, n=tuesday_n)}"
    )
    n_pool = len(context.row_sets["R4"].dates)
    subtitle = (
        "France. Each dot is one day. The excess is demand minus the day-ahead forecast of RTE, "
        "France's transmission system operator, averaged over the hours starting 10:00 to 14:00 "
        "UTC, minus its mean on all normal winter weekdays. "
        f"{NORMAL_WEEKDAYS} The pool is the {n_pool} normal winter weekdays from 25 January "
        "2024, when the satellite sunshine data begin. Neither event day is in the pool. Similar "
        "means close on "
        "five features, each scaled to a standard deviation of one and weighted equally: midday "
        "temperature, the day's temperature range, midday sunshine (satellite radiation), the "
        "temperature averaged over the previous 72 hours, and ARPEGE's midday temperature "
        "anomaly (its forecast from one day earlier minus the measured temperature, minus that "
        "error's usual value). Rank 1 is the largest. Exploratory, planned after the event."
    )
    chart = (
        alt.vconcat(*[panel for panel, _, _ in panels], spacing=legend_block_px(rows=3) + 16)  # ty: ignore[missing-attribute]
        .resolve_scale(color="independent", shape="independent", strokeDash="independent")
        .resolve_legend(color="independent", shape="independent", strokeDash="independent")
        .properties(title=_title(figure=name, title=title, subtitle=subtitle, offset=0))
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=12)
    )
    save_figure(chart=chart, output_dir=output_dir, name=name)


def draw_figures(*, context: Context, output_dir: Path) -> None:
    """Draw the four figures and write the list of their text.

    Args:
        context: The finished context.
        output_dir: The folder to write into.
    """
    FIGURE_TEXT.clear()
    figure_hourly_excess(context=context, output_dir=output_dir)
    figure_temperature_anomaly(context=context, output_dir=output_dir)
    figure_solar_scatter(context=context, output_dir=output_dir)
    figure_analogues(context=context, output_dir=output_dir)
    (output_dir / "figure_text_explain.md").write_text(
        "# Figure text of the Part D figures\n\n" + "\n".join(FIGURE_TEXT) + "\n"
    )


if __name__ == "__main__":
    main()
