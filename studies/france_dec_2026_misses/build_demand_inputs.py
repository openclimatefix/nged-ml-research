"""Build the hourly national frame that the demand forecasts of the France study are fitted on.

Run after `fetch_more.py --part all`, with the study's folder on `PYTHONPATH`:
`PYTHONPATH=studies/france_dec_2026_misses uv run python
studies/france_dec_2026_misses/build_demand_inputs.py`. Add `--selftest` to run only the synthetic
checks that no feature reads data from after the forecast issue time.

One row per UTC hour from 1 January 2024 to 10 December 2026 (day D is the Paris calendar day, and
its issue time is 08:00 UTC on the day before). The frame holds:

- The target: ENTSO-E's actual load for France (hourly mean of the quarter-hours) wherever ENTSO-E
  files are on disk, and elsewhere eCO2mix's consolidated consumption corrected onto the ENTSO-E
  basis. `target_source` says which. RTE's day-ahead forecast (`rte_da_gw`) comes from ENTSO-E where
  it exists and from eCO2mix's `prevision_j1` elsewhere, with `rte_source`.
- Measured weather: population-weighted station temperature, and SARAH-3 satellite radiation at the
  12 region points (the plan names LSA SAF, whose 2024 files are empty), with each trailing-mean
  column. The `_cw` columns use winter-consumption weights.
- Forecast weather of each weather model at each lead (`d1__<model>__<variable>`), spliced with the
  IFS analysis before the issue time for the two trailing means.
- The calendar columns, the Tempo colour, the trend, the solar elevation, and three raw demand lags
  that are known at the issue time.

Writes `demand_inputs.parquet`, `demand_input_availability.csv`, `basis_fit_errors.csv`, and
`report_demand_inputs.md` under the study's data folder, and caches the education ministry's
school-holiday calendar under `inputs/school_holidays/`.
"""

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

import httpx
import numpy as np
import polars as pl
from entsoe_check import ENTSOE_DIR, utc_times
from fetch_data import REGIONS
from france_demand_shared import (
    DEMAND_INPUTS_PATH,
    DEMAND_INPUTS_REPORT_PATH,
    DEMAND_MODELS,
    EVENT_DATES,
    GW,
    INPUTS_DIR,
    ISSUE_HOUR_UTC,
    LEADS,
    MIDDAY_HOURS,
    PREVIOUS_RUN_SUFFIX,
    STUDY_DIR,
    WEATHER_VARIABLES,
    forecast_column,
    markdown_table,
    shift_cons_def_stamps,
)
from studies.pv_physics import solar_position
from studies.sources import WEATHER_FOLDER

NO_D2_COLUMNS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("meteofrance_arome_france", "radiation"),
        ("knmi_harmonie_arome_europe", "radiation"),
        ("ukmo_global_deterministic_10km", "radiation"),
        ("meteofrance_arome_france", "temperature"),
        ("knmi_harmonie_arome_europe", "temperature"),
    }
)
"""(model, variable) pairs that Open-Meteo serves at no `_previous_day2` lead: AROME and HARMONIE
serve no `_previous_day2` at all, and UKMO serves no `_previous_day2` radiation."""
OUTPUT_DIR: Path = STUDY_DIR
"""Where every output goes. A test run points this elsewhere with `--output-dir`."""


def output_path(*, name: str) -> Path:
    """Return the path of one output file in `OUTPUT_DIR`."""
    return OUTPUT_DIR / name


GRID_START: Final[datetime] = datetime(2024, 1, 1)  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
GRID_END: Final[datetime] = datetime(2026, 12, 10, 23)  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
"""The first and last demand hour of the frame."""
TRAILING_WIDTHS: Final[dict[str, tuple[int, int]]] = {
    "temperature_24h": (24, 18),
    "temperature_72h": (72, 54),
}
"""Window width in hours and the fewest valid hourly values that a trailing mean needs."""
MAX_RADIATION: Final[float] = 1100.0
MIN_STATION_COVERAGE: Final[float] = 0.7
"""A station-hour's national mean needs stations that carry at least this share of the weight."""
MIN_FIT_ROWS: Final[int] = 1000
SCHOOL_CALENDAR_URL: Final[str] = (
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/"
    "fr-en-calendrier-scolaire/exports/csv"
)
SCHOOL_CALENDAR_PATH: Final[Path] = INPUTS_DIR / "school_holidays" / "fr_en_calendrier_scolaire.csv"
SCHOOL_ZONES: Final[tuple[str, ...]] = ("Zone A", "Zone B", "Zone C")
TEMPO_CODES: Final[dict[str, int]] = {"Bleu": 0, "Blanc": 1, "Rouge": 2}
BASIS_FIT_FIRST: Final[date] = date(2026, 1, 1)
BASIS_FIT_LAST: Final[date] = date(2026, 8, 31)
"""The consolidated eCO2mix archive ends on 31 August 2026."""
SELFTEST_DAYS: Final[int] = 40


# ---------------------------------------------------------------------------------------------
# Time grid
# ---------------------------------------------------------------------------------------------


def hour_grid() -> pl.Series:
    """Return the demand hours, one per UTC hour from `GRID_START` to `GRID_END`."""
    return pl.datetime_range(GRID_START, GRID_END, interval="1h", eager=True).alias("time")


def grid_index(*, times: pl.Expr) -> pl.Expr:
    """Return the integer hour offset of `times` from `GRID_START`."""
    return (times - pl.lit(GRID_START)).dt.total_hours()


# ---------------------------------------------------------------------------------------------
# Trailing means, the issue-time splice, and the lag columns
# ---------------------------------------------------------------------------------------------


def _trailing_mean(
    *, hourly: np.ndarray, positions: np.ndarray, width: int, min_count: int
) -> np.ndarray:
    """Mean of `hourly[position - width : position]` for each position, NaN if too few values."""
    valid = ~np.isnan(hourly)
    cumulative_sum = np.concatenate([[0.0], np.cumsum(np.where(valid, hourly, 0.0))])
    cumulative_count = np.concatenate([[0], np.cumsum(valid)])
    low = positions - width
    total = cumulative_sum[positions] - cumulative_sum[low]
    count = cumulative_count[positions] - cumulative_count[low]
    return np.where(count >= min_count, total / np.maximum(count, 1), np.nan)


def spliced_temperature_features(
    *,
    analysis: np.ndarray,
    forecast: np.ndarray,
    day_rows: list[np.ndarray],
    issue_indices: list[int],
) -> dict[str, np.ndarray]:
    """Compute `temperature` and its two trailing means with the issue-time splice.

    Each array holds temperature readings at hourly labels, index 0 being `GRID_START`, with one
    more reading than there are demand hours. For day D, a reading at or before the issue index
    comes from `analysis`, and a later one from `forecast`. The hour's temperature is the mean of
    the readings at its start and at its end, and a trailing mean averages the 24 or 72 hourly
    values before the hour. Passing the same array twice gives the measured, unspliced features.

    Args:
        analysis: Readings that are known up to and including the issue time.
        forecast: The weather model's forecast readings, used after the issue time.
        day_rows: For each day, the frame row indices of its hours, ascending.
        issue_indices: For each day, the reading index of its issue time.

    Returns:
        The three feature arrays, one value per demand hour, NaN where the history is too short.
    """
    n_hours = len(forecast) - 1
    result = {name: np.full(n_hours, np.nan) for name in ("temperature", *TRAILING_WIDTHS)}
    for rows, issue in zip(day_rows, issue_indices, strict=True):
        first = int(rows[0]) - 72
        last = int(rows[-1]) + 1
        if first < 0 or last > n_hours:
            continue
        positions = np.arange(first, last + 1)
        readings = np.where(positions <= issue, analysis[positions], forecast[positions])
        hourly = (readings[:-1] + readings[1:]) / 2.0
        offsets = rows.astype(np.int64) - first
        result["temperature"][rows] = hourly[offsets]
        for name, (width, min_count) in TRAILING_WIDTHS.items():
            result[name][rows] = _trailing_mean(
                hourly=hourly, positions=offsets, width=width, min_count=min_count
            )
    return result


def day_structure(*, frame: pl.DataFrame) -> tuple[list[np.ndarray], list[int], list[date]]:
    """Group the frame's rows by Paris day, and find each day's issue index and date.

    Args:
        frame: The hourly frame with `paris_date`, one row per UTC hour from `GRID_START`.

    Returns:
        The rows of each day, the reading index of each day's issue time, and the day's date.
    """
    grouped = (
        frame.with_row_index("row")
        .group_by("paris_date", maintain_order=True)
        .agg(pl.col("row"))
        .sort("paris_date")
    )
    day_rows = [np.array(rows, dtype=np.int64) for rows in grouped["row"].to_list()]
    dates = grouped["paris_date"].to_list()
    issue_indices = [
        int((issue_time_of(day=day) - GRID_START).total_seconds() // 3600) for day in dates
    ]
    return day_rows, issue_indices, dates


def issue_time_of(*, day: date) -> datetime:
    """Return the issue time of Paris day `day`: 08:00 UTC on the day before."""
    return datetime(day.year, day.month, day.day, ISSUE_HOUR_UTC) - timedelta(days=1)  # noqa: DTZ001 - naive UTC, as the naive Datetime columns


def add_lags(*, frame: pl.DataFrame, day_rows: list[np.ndarray], dates: list[date]) -> pl.DataFrame:
    """Add the three demand lags to `frame`, from its `demand_gw` column.

    Args:
        frame: The hourly frame with `demand_gw`.
        day_rows: The frame rows of each Paris day.
        dates: The date of each day.

    Returns:
        The frame with `demand_d1_06`, `demand_d2_same_hour`, and `demand_d7_same_hour`.
    """
    demand = frame["demand_gw"].fill_null(float("nan")).to_numpy()
    n = len(demand)
    lags = {
        "demand_d1_06": np.full(n, np.nan),
        "demand_d2_same_hour": np.full(n, np.nan),
        "demand_d7_same_hour": np.full(n, np.nan),
    }
    lags["demand_d2_same_hour"][48:] = demand[:-48]
    lags["demand_d7_same_hour"][168:] = demand[:-168]
    for rows, day in zip(day_rows, dates, strict=True):
        index = int((issue_time_of(day=day) - GRID_START).total_seconds() // 3600) - 2
        if 0 <= index < n:
            lags["demand_d1_06"][rows] = demand[index]
    return frame.with_columns(
        **{name: pl.Series(name, values).fill_nan(None) for name, values in lags.items()}
    )


def check_no_leakage(*, frame: pl.DataFrame) -> None:
    """Assert that every lag column holds data that ends at or before the issue time.

    The three lags are checked two ways. Each lag's timestamp plus one hour (the end of the hour it
    covers) must not be after the row's issue time, and each lag's value must equal the demand at
    exactly that timestamp.

    Args:
        frame: The frame with `time`, `issue_time`, `demand_gw`, and the three lag columns.

    Raises:
        AssertionError: If a lag reads data from after the issue time or from the wrong hour.
    """
    one_hour = pl.duration(hours=1)
    lag_times = {
        "demand_d1_06": pl.col("issue_time") - pl.duration(hours=2),
        "demand_d2_same_hour": pl.col("time") - pl.duration(hours=48),
        "demand_d7_same_hour": pl.col("time") - pl.duration(hours=168),
    }
    target = frame.select(pl.col("time").alias("lag_time"), pl.col("demand_gw").alias("expected"))
    for name, lag_time in lag_times.items():
        checked = frame.select("time", "issue_time", name, lag_time.alias("lag_time")).filter(
            pl.col(name).is_not_null()
        )
        late = checked.filter(pl.col("lag_time") + one_hour > pl.col("issue_time"))
        if late.height:
            raise AssertionError(f"{name} reads data after the issue time in {late.height} rows")
        joined = checked.join(target, on="lag_time", how="left")
        wrong = joined.filter((pl.col(name) - pl.col("expected")).abs() > 1e-9)
        missing = joined.filter(pl.col("expected").is_null())
        if wrong.height or missing.height:
            raise AssertionError(f"{name} differs from the demand at its lag time")


def check_splice_on_real_series(
    *,
    analysis: np.ndarray,
    forecast: np.ndarray,
    day_rows: list[np.ndarray],
    issue_indices: list[int],
    features: dict[str, np.ndarray],
    n_days: int = 60,
) -> None:
    """Check on the real series that each day's features read the right side of the issue time.

    For a random sample of days, the analysis after the issue index and the forecast up to it are
    each moved by 100 C. A feature that read from the wrong side would change.

    Args:
        analysis: The national analysis temperature, one value per hour.
        forecast: The national forecast temperature, one value per hour.
        day_rows: The row indices of each Paris day.
        issue_indices: The row index of each day's issue time.
        features: The spliced features that were computed from `analysis` and `forecast`.
        n_days: How many days to sample.

    Raises:
        AssertionError: If a feature changes when only the unread side is perturbed.
    """
    generator = np.random.default_rng(0)
    for day in generator.choice(len(day_rows), size=min(n_days, len(day_rows)), replace=False):
        rows, issue = day_rows[day], issue_indices[day]
        later, earlier = analysis.copy(), forecast.copy()
        later[issue + 1 :] += 100.0
        earlier[: issue + 1] += 100.0
        moved = spliced_temperature_features(
            analysis=later, forecast=earlier, day_rows=[rows], issue_indices=[issue]
        )
        for name, values in features.items():
            if not np.allclose(values[rows], moved[name][rows], equal_nan=True):
                raise AssertionError(f"{name} reads the wrong side of the issue time on day {day}")


def selftest() -> None:
    """Prove on synthetic series that the splice and the lags ignore data after the issue time.

    The test perturbs the IFS analysis after one day's issue index, and the forecast at or before
    it, and requires that the day's three temperature features do not move when only the part of the
    series that the day must ignore changes. The converse checks that a change in the part the day
    reads does move the features, so the test can fail.

    Raises:
        AssertionError: If a feature reads the wrong side of the issue time.
    """
    generator = np.random.default_rng(0)
    times = pl.datetime_range(GRID_START, datetime(2024, 3, 31, 23), interval="1h", eager=True)  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
    frame = pl.DataFrame({"time": times}).with_columns(
        paris_date=pl.col("time")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("Europe/Paris")
        .dt.date(),
        issue_time=pl.lit(None, pl.Datetime),
    )
    day_rows, issue_indices, dates = day_structure(frame=frame)
    n = frame.height
    analysis = generator.normal(size=n + 1)
    forecast = generator.normal(size=n + 1) + 5.0
    base = spliced_temperature_features(
        analysis=analysis, forecast=forecast, day_rows=day_rows, issue_indices=issue_indices
    )
    day = 40
    rows, issue = day_rows[day], issue_indices[day]
    later_analysis = analysis.copy()
    later_analysis[issue + 1 :] += 100.0
    earlier_forecast = forecast.copy()
    earlier_forecast[: issue + 1] += 100.0
    for changed_analysis, changed_forecast in (
        (later_analysis, forecast),
        (analysis, earlier_forecast),
    ):
        moved = spliced_temperature_features(
            analysis=changed_analysis,
            forecast=changed_forecast,
            day_rows=day_rows,
            issue_indices=issue_indices,
        )
        for name, values in base.items():
            if not np.allclose(values[rows], moved[name][rows], equal_nan=True):
                raise AssertionError(f"{name} reads the wrong side of the issue time")
    earlier_analysis = analysis.copy()
    earlier_analysis[issue - 10 : issue + 1] += 100.0
    moved = spliced_temperature_features(
        analysis=earlier_analysis, forecast=forecast, day_rows=day_rows, issue_indices=issue_indices
    )
    if np.allclose(base["temperature_24h"][rows], moved["temperature_24h"][rows], equal_nan=True):
        raise AssertionError("the 24-hour mean ignores the analysis it should read")
    demand = pl.Series(generator.normal(size=n) + 50.0)
    lagged = frame.with_columns(
        demand_gw=demand,
        issue_time=pl.col("paris_date").map_elements(
            lambda day_value: issue_time_of(day=day_value), return_dtype=pl.Datetime
        ),
    )
    lagged = add_lags(frame=lagged, day_rows=day_rows, dates=dates)
    check_no_leakage(frame=lagged)
    broken = lagged.with_columns(
        demand_d2_same_hour=pl.col("demand_d2_same_hour").shift(1),
    )
    try:
        check_no_leakage(frame=broken)
    except AssertionError:
        return
    raise AssertionError("check_no_leakage did not notice a shifted lag column")


# ---------------------------------------------------------------------------------------------
# Target and RTE's forecast
# ---------------------------------------------------------------------------------------------


def _read_entsoe_file(*, path: Path) -> pl.DataFrame:
    """Read one ENTSO-E load file as hourly gigawatts, with times in UTC.

    A file whose first column is `MTU (UTC)` is parsed from its labels. A file labelled `MTU
    (CET/CEST)` repeats the fall-back hour with identical labels, so the labels are not parsed.
    The first interval's UTC start is the `yyyymmddHHMM` stamp in the file name, and the rows are
    consecutive intervals of the cadence that the first label gives.

    Args:
        path: A `GUI_TOTAL_LOAD_DAYAHEAD_<start>-<end>.csv` file.

    Returns:
        Columns `time`, `entsoe_actual_gw`, and `entsoe_da_gw`; an hour that lacks a value in any
        of its intervals is null.
    """
    frame = pl.read_csv(path, infer_schema_length=0)
    times, step = utc_times(frame=frame, path=path)
    per_hour = 3600 // int(step.total_seconds())
    return (
        frame.select(
            times.alias("time"),
            pl.col("Actual Total Load (MW)").cast(pl.Float64, strict=False).alias("actual"),
            pl.col("Day-ahead Total Load Forecast (MW)").cast(pl.Float64, strict=False).alias("da"),
        )
        .group_by(pl.col("time").dt.truncate("1h"))
        .agg(
            (pl.col("actual").mean() / GW).alias("entsoe_actual_gw"),
            (pl.col("da").mean() / GW).alias("entsoe_da_gw"),
            pl.col("actual").count().alias("n_actual"),
            pl.col("da").count().alias("n_da"),
        )
        .with_columns(
            entsoe_actual_gw=pl.when(pl.col("n_actual") == per_hour).then(
                pl.col("entsoe_actual_gw")
            ),
            entsoe_da_gw=pl.when(pl.col("n_da") == per_hour).then(pl.col("entsoe_da_gw")),
        )
        .drop("n_actual", "n_da")
    )


def read_entsoe_load_raw() -> pl.DataFrame:
    """Read every ENTSO-E load file in `inputs/entsoe/` as hourly gigawatts in UTC, as stamped.

    Returns:
        Columns `time`, `entsoe_actual_gw`, and `entsoe_da_gw`, one row per hour.
    """
    paths = sorted(ENTSOE_DIR.glob("GUI_TOTAL_LOAD_DAYAHEAD_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No GUI_TOTAL_LOAD_DAYAHEAD_*.csv file in {ENTSOE_DIR}")
    return (
        pl.concat([_read_entsoe_file(path=path) for path in paths])
        .unique(subset=["time"], keep="first", maintain_order=False)
        .sort("time")
    )


ENTSOE_LOAD_ONE_HOUR_LATE: Final[tuple[datetime, datetime]] = (
    datetime(2024, 2, 1),  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
    datetime(2024, 3, 31),  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
)
"""UTC hours whose ENTSO-E actual load is stamped one hour late: the value at `t` is the load of
`t - 1`, found against cons-def and RTE's day-ahead forecast (`entsoe_check.survey_lags` prints the
window). The day on which the shift ends, 31 March 2024 (Easter Sunday), is set to null, so it falls
back to the corrected series."""


def read_entsoe_load() -> pl.DataFrame:
    """Read every ENTSO-E load file in `inputs/entsoe/` as hourly gigawatts in UTC.

    The actual load inside `ENTSOE_LOAD_ONE_HOUR_LATE` is moved one hour earlier.

    Returns:
        Columns `time`, `entsoe_actual_gw`, and `entsoe_da_gw`, one row per hour.
    """
    frame = read_entsoe_load_raw()
    late = pl.col("time").is_between(*ENTSOE_LOAD_ONE_HOUR_LATE, closed="left")
    edge = pl.col("time").dt.date() == ENTSOE_LOAD_ONE_HOUR_LATE[1].date()
    return frame.with_columns(
        entsoe_actual_gw=pl.when(late)
        .then(pl.col("entsoe_actual_gw").shift(-1))
        .when(edge)
        .then(None)
        .otherwise(pl.col("entsoe_actual_gw"))
    )


def lag_check(*, merged: pl.DataFrame) -> pl.DataFrame:
    """Per month, how well ENTSO-E's hourly load changes match cons-def's at lag 0 and lag 1.

    Args:
        merged: Hours with `time`, `entsoe_actual_gw`, and `cons_def_gw`.

    Returns:
        One row per month with the mean absolute difference of hourly changes at each lag, and
        `flagged` where lag 1 fits better than lag 0.
    """
    return (
        merged.sort("time")
        .with_columns(
            lag0=(pl.col("entsoe_actual_gw").diff() - pl.col("cons_def_gw").diff()).abs(),
            lag1=(pl.col("entsoe_actual_gw").diff() - pl.col("cons_def_gw").shift(1).diff()).abs(),
        )
        .group_by(pl.col("time").dt.strftime("%Y-%m").alias("month"))
        .agg(pl.col("lag0").mean(), pl.col("lag1").mean())
        .with_columns(flagged=pl.col("lag1") < pl.col("lag0"))
        .sort("month")
    )


def read_eco2mix_national() -> pl.DataFrame:
    """Read eCO2mix's national files as hourly gigawatts.

    The consolidated archive (`cons-def`, half-hourly consumption) and the real-time series (`tr`,
    quarter-hourly) are kept apart, because only the consolidated archive sits above ENTSO-E's load.

    Returns:
        Columns `time`, `cons_def_gw`, `tr_gw`, `eco2mix_solar_gw`, `eco2mix_wind_gw`, and
        `prevision_j1_gw`.
    """
    frames = []
    for path in sorted((INPUTS_DIR / "eco2mix").glob("eco2mix-national-*_national_*.parquet")):
        frame = pl.read_parquet(path)
        if not frame.width or not frame.height:
            continue
        kind = "cons_def" if "cons-def" in path.name else "tr"
        raw = (
            pl.col("date_heure")
            .cast(pl.String)
            .str.to_datetime(time_zone="UTC")
            .dt.replace_time_zone(None)
        )
        frames.append(
            frame.select(
                # The measured columns run late in a consolidated file; RTE's forecast does not.
                shift_cons_def_stamps(stamps=raw, file_name=path.name).alias("stamp"),
                raw.alias("forecast_stamp"),
                pl.col("consommation").cast(pl.Float64, strict=False),
                pl.col("solaire").cast(pl.Float64, strict=False),
                pl.col("eolien").cast(pl.Float64, strict=False),
                pl.col("prevision_j1").cast(pl.Float64, strict=False),
                pl.lit(kind).alias("kind"),
            )
        )
    stacked = pl.concat(frames)
    measured = stacked.group_by(pl.col("stamp").dt.truncate("1h").alias("time"), "kind").agg(
        pl.col("consommation").mean().alias("consumption"),
        pl.col("consommation").count().alias("n_consumption"),
        pl.col("solaire").mean().alias("solar"),
        pl.col("eolien").mean().alias("wind"),
    )
    forecast_hourly = stacked.group_by(
        pl.col("forecast_stamp").dt.truncate("1h").alias("time"), "kind"
    ).agg(
        pl.col("prevision_j1").mean().alias("j1"),
        pl.col("prevision_j1").count().alias("n_j1"),
    )
    hourly = measured.join(forecast_hourly, on=["time", "kind"], how="full", coalesce=True)
    consolidated = hourly.filter((pl.col("kind") == "cons_def") & (pl.col("n_consumption") >= 2))
    real_time = hourly.filter((pl.col("kind") == "tr") & (pl.col("n_consumption") >= 2))
    forecast = (
        hourly.filter(pl.col("n_j1") >= 4)
        .sort("kind")
        .unique(subset=["time"], keep="first", maintain_order=True)
        .select("time", (pl.col("j1") / GW).alias("prevision_j1_gw"))
    )
    solar = (
        measured.filter(pl.col("solar").is_not_null())
        .sort("kind")
        .unique(subset=["time"], keep="first", maintain_order=True)
        .select("time", (pl.col("solar") / GW).alias("eco2mix_solar_gw"))
    )
    wind = (
        measured.filter(pl.col("wind").is_not_null())
        .sort("kind")
        .unique(subset=["time"], keep="first", maintain_order=True)
        .select("time", (pl.col("wind") / GW).alias("eco2mix_wind_gw"))
    )
    return (
        consolidated.select("time", (pl.col("consumption") / GW).alias("cons_def_gw"))
        .join(
            real_time.select("time", (pl.col("consumption") / GW).alias("tr_gw")),
            on="time",
            how="full",
            coalesce=True,
        )
        .join(solar, on="time", how="full", coalesce=True)
        .join(wind, on="time", how="full", coalesce=True)
        .join(forecast, on="time", how="full", coalesce=True)
        .sort("time")
    )


def basis_design(*, frame: pl.DataFrame) -> np.ndarray:
    """Build the design matrix of the cons-def to ENTSO-E adjustment.

    The adjustment holds an hour-of-day profile (local hour), the same profile times one annual
    harmonic, and the metered solar output. The plan asks for an hour by month profile, but the
    fitting months (January to August 2026) leave September to December without a profile, so
    one annual harmonic stands in for the month.

    Args:
        frame: Columns `time` and `eco2mix_solar_gw`.

    Returns:
        A matrix with 24 + 24 + 24 + 1 columns.
    """
    local = frame["time"].dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Paris")
    hour = local.dt.hour().to_numpy()
    phase = 2.0 * np.pi * (local.dt.ordinal_day().to_numpy() - 1) / 365.25
    one_hot = np.eye(24)[hour]
    return np.hstack(
        [
            one_hot,
            one_hot * np.cos(phase)[:, None],
            one_hot * np.sin(phase)[:, None],
            frame["eco2mix_solar_gw"].fill_null(0.0).to_numpy()[:, None],
        ]
    )


def fit_basis_adjustment(*, rows: pl.DataFrame) -> np.ndarray:
    """Fit the cons-def minus ENTSO-E gap by ridge-regularised least squares.

    Args:
        rows: Hours with `cons_def_gw`, `entsoe_actual_gw`, `eco2mix_solar_gw`, and `time`.

    Returns:
        The coefficient vector for `basis_design`.
    """
    design = basis_design(frame=rows)
    gap = (rows["cons_def_gw"] - rows["entsoe_actual_gw"]).to_numpy()
    ridge = 1e-3 * np.eye(design.shape[1])
    return np.linalg.solve(design.T @ design + ridge, design.T @ gap)


def basis_fit_errors(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Score the adjustment on held-out months, and on an extrapolation to the summer months.

    Args:
        rows: The fitting hours, January to August 2026.

    Returns:
        One row per held-out scheme with the uncorrected and corrected bias and mean absolute error
        against ENTSO-E, in gigawatts, and the same for the midday hours.
    """
    months = rows["time"].dt.month()
    schemes: list[tuple[str, pl.Series, pl.Series]] = [
        (f"hold out month {month:02d}", months != month, months == month)
        for month in sorted(months.unique().to_list())
    ]
    schemes.append(("fit January to May, score June to August", months <= 5, months >= 6))
    results = []
    for label, train_mask, test_mask in schemes:
        coefficients = fit_basis_adjustment(rows=rows.filter(train_mask))
        test = rows.filter(test_mask)
        corrected = test["cons_def_gw"].to_numpy() - basis_design(frame=test) @ coefficients
        actual = test["entsoe_actual_gw"].to_numpy()
        raw = test["cons_def_gw"].to_numpy()
        midday = (test["time"].dt.hour().is_between(10, 14)).to_numpy()
        results.append(
            {
                "scheme": label,
                "n_hours": test.height,
                "raw_bias_gw": float(np.mean(raw - actual)),
                "raw_mae_gw": float(np.mean(np.abs(raw - actual))),
                "corrected_bias_gw": float(np.mean(corrected - actual)),
                "corrected_mae_gw": float(np.mean(np.abs(corrected - actual))),
                "raw_midday_bias_gw": float(np.mean((raw - actual)[midday])),
                "corrected_midday_bias_gw": float(np.mean((corrected - actual)[midday])),
                "corrected_midday_mae_gw": float(np.mean(np.abs(corrected - actual)[midday])),
            }
        )
    return pl.DataFrame(results)


def older_entsoe_basis_test(*, merged: pl.DataFrame) -> tuple[bool, list[str]]:
    """Test whether ENTSO-E's 2024 and 2025 load, if on disk, is on the same basis as 2026.

    The test is the plan's: the gap `cons-def - ENTSO-E` must be positive at midday and grow with
    metered solar output, as it does from January to August 2026.

    Args:
        merged: Hours with `cons_def_gw`, `entsoe_actual_gw`, and `eco2mix_solar_gw`.

    Returns:
        Whether the test passes, and the lines to print into the report.
    """
    older = merged.filter(
        (pl.col("time") < datetime(2026, 1, 1))  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
        & pl.col("entsoe_actual_gw").is_not_null()
        & pl.col("cons_def_gw").is_not_null()
    )
    if older.height < MIN_FIT_ROWS:
        return False, [
            (
                f"ENTSO-E load for 2024 and 2025: {older.height} hours on disk, so the fallback "
                "target (cons-def corrected onto the ENTSO-E basis) is used for 2024 and 2025."
            )
        ]
    midday = older.filter(pl.col("time").dt.hour().is_between(10, 14)).with_columns(
        gap=pl.col("cons_def_gw") - pl.col("entsoe_actual_gw")
    )
    share_positive = float((midday["gap"] > 0).mean())  # ty: ignore[invalid-argument-type]
    correlation = float(
        np.corrcoef(midday["gap"].to_numpy(), midday["eco2mix_solar_gw"].to_numpy())[0, 1]
    )
    passed = share_positive >= 0.9 and correlation >= 0.3
    return passed, [
        f"ENTSO-E 2024 and 2025 load: {older.height} hours on disk. Share of midday hours with "
        f"cons-def above ENTSO-E: {share_positive:.2f} (needs 0.90). Correlation of the midday gap "
        f"with metered solar output: {correlation:.2f} (needs 0.30). "
        + (
            "The basis test passes, so ENTSO-E's older years are used."
            if passed
            else "The basis test fails, so the fallback target is used."
        )
    ]


def build_target(*, grid: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Build `demand_gw`, `target_source`, `rte_da_gw`, and `rte_source` on the hourly grid.

    Args:
        grid: A frame with one `time` column.

    Returns:
        The grid with the four columns plus the raw series, and the report lines.
    """
    entsoe = read_entsoe_load()
    eco = read_eco2mix_national()
    merged = grid.join(entsoe, on="time", how="left").join(eco, on="time", how="left")
    lines: list[str] = []
    fit_rows = merged.filter(
        pl.col("time").dt.date().is_between(BASIS_FIT_FIRST, BASIS_FIT_LAST)
        & pl.col("entsoe_actual_gw").is_not_null()
        & pl.col("cons_def_gw").is_not_null()
    )
    if fit_rows.height < MIN_FIT_ROWS:
        raise RuntimeError(
            f"Only {fit_rows.height} hours of January to August 2026 have both ENTSO-E and "
            "cons-def load, so the target adjustment cannot be fitted."
        )
    errors = basis_fit_errors(rows=fit_rows)
    errors.write_csv(output_path(name="basis_fit_errors.csv"))
    coefficients = fit_basis_adjustment(rows=fit_rows)
    older_passes, older_lines = older_entsoe_basis_test(merged=merged)
    lines += older_lines
    lagged = lag_check(merged=merged.filter(pl.col("time") >= datetime(2024, 1, 1)))  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
    lines += [
        "",
        (
            "Timestamp check of ENTSO-E's actual load against cons-def, per month: mean absolute "
            "difference of the hourly changes (GW) at lag 0 and at lag 1 (cons-def moved one hour "
            "later). A flagged month has a better fit at lag 1, which means ENTSO-E's stamps are "
            "one "
            f"hour late there. Flagged months: "
            f"{lagged.filter(pl.col('flagged'))['month'].to_list()}. "
            f"ENTSO-E's actual load in {ENTSOE_LOAD_ONE_HOUR_LATE[0]:%Y-%m-%d} to "
            f"{ENTSOE_LOAD_ONE_HOUR_LATE[1]:%Y-%m-%d} was moved one hour earlier before this check."
        ),
        "",
        markdown_table(frame=lagged, digits=3),
        "",
    ]
    corrected = merged["cons_def_gw"].to_numpy() - basis_design(frame=merged) @ coefficients
    merged = merged.with_columns(cons_def_corrected_gw=pl.Series(corrected).fill_nan(None))
    older_entsoe = (pl.col("time") < datetime(2026, 1, 1)) & pl.col(  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
        "entsoe_actual_gw"
    ).is_not_null()
    use_entsoe = (
        pl.col("entsoe_actual_gw").is_not_null()
        if older_passes
        else pl.col("entsoe_actual_gw").is_not_null() & ~older_entsoe
    )
    merged = merged.with_columns(
        demand_gw=pl.when(use_entsoe)
        .then(pl.col("entsoe_actual_gw"))
        .otherwise(pl.col("cons_def_corrected_gw")),
        target_source=pl.when(use_entsoe)
        .then(pl.lit("entsoe"))
        .when(pl.col("cons_def_corrected_gw").is_not_null())
        .then(pl.lit("cons_def_corrected"))
        .otherwise(pl.lit(None, pl.String)),
        rte_da_gw=pl.when(pl.col("entsoe_da_gw").is_not_null())
        .then(pl.col("entsoe_da_gw"))
        .otherwise(pl.col("prevision_j1_gw")),
        rte_source=pl.when(pl.col("entsoe_da_gw").is_not_null())
        .then(pl.lit("entsoe_day_ahead"))
        .when(pl.col("prevision_j1_gw").is_not_null())
        .then(pl.lit("eco2mix_prevision_j1"))
        .otherwise(pl.lit(None, pl.String)),
    )
    overlap = merged.filter(
        pl.col("entsoe_da_gw").is_not_null() & pl.col("prevision_j1_gw").is_not_null()
    )
    if overlap.height:
        difference = overlap["prevision_j1_gw"] - overlap["entsoe_da_gw"]
        lines.append(
            f"eCO2mix `prevision_j1` against ENTSO-E's day-ahead forecast over {overlap.height} "
            f"overlapping hours: mean difference {difference.mean():.3f} GW, mean absolute "
            f"difference {difference.abs().mean():.3f} GW. Where ENTSO-E's forecast is missing, "
            "`prevision_j1` stands in for RTE's day-ahead forecast."
        )
    lines += [
        "",
        (
            "Held-out error of the cons-def to ENTSO-E adjustment (January to August 2026, "
            "gigawatts, against ENTSO-E):"
        ),
        "",
        markdown_table(frame=errors, digits=3),
        "",
    ]
    return merged.select(
        "time",
        "demand_gw",
        "target_source",
        "rte_da_gw",
        "rte_source",
        pl.col("cons_def_gw").alias("demand_cons_def_gw"),
        pl.col("entsoe_actual_gw").alias("demand_entsoe_gw"),
        pl.col("cons_def_corrected_gw").alias("demand_corrected_gw"),
    ), lines


# ---------------------------------------------------------------------------------------------
# Regional weights and national weather series
# ---------------------------------------------------------------------------------------------


def region_weights() -> dict[str, dict[str, float]]:
    """Return the region weights: population, and mean winter (November to March) consumption.

    Returns:
        A dict with keys `pop` and `cons`, each mapping a region code to a weight summing to 1.
    """
    communes = pl.read_parquet(INPUTS_DIR / "communes.parquet").filter(
        pl.col("region").is_in(list(REGIONS))
    )
    population = communes.group_by("region").agg(pl.col("population").sum())
    consumption = (
        pl.read_parquet(STUDY_DIR / "hourly_demand_regional.parquet")
        .filter(pl.col("time").dt.month().is_in([11, 12, 1, 2, 3]))
        .group_by("region")
        .agg(pl.col("consommation").mean())
    )
    result = {}
    for key, frame, column in (
        ("pop", population, "population"),
        ("cons", consumption, "consommation"),
    ):
        total = frame[column].sum()
        weights = dict(zip(frame["region"], (frame[column] / total).to_list(), strict=True))
        if set(weights) != set(REGIONS):
            raise RuntimeError(f"{key} weights cover {sorted(weights)}, not the 12 regions")
        result[key] = weights
    return result


def national_series(
    *, long: pl.DataFrame, value: str, weights: dict[str, float], label_shift_hours: int = 0
) -> np.ndarray:
    """Average a region-point series to a national series on the hourly reading grid.

    A national value needs all 12 region points, because a model's columns are then comparable
    across hours.

    Args:
        long: Columns `region`, `time` (hourly label), and `value`.
        value: The value column.
        weights: Region weights that sum to 1.
        label_shift_hours: Hours subtracted from each label before indexing. Radiation is the mean
            of the hour before its label, so a demand hour starting at `t` reads the label `t + 1`.

    Returns:
        An array of length (hours in the grid + 1), NaN where a region is missing.
    """
    n = hour_grid().len() + 1
    out = np.full(n, np.nan)
    table = pl.DataFrame({"region": list(weights), "w": list(weights.values())})
    aggregated = (
        long.filter(pl.col(value).is_not_null())
        .join(table, on="region")
        .group_by("time")
        .agg(
            (pl.col("w") * pl.col(value)).sum().alias("weighted"),
            pl.col("w").sum().alias("weight_sum"),
            pl.len().alias("n_regions"),
        )
        .filter(pl.col("n_regions") == len(weights))
        .with_columns(
            index=grid_index(times=pl.col("time") - pl.duration(hours=label_shift_hours)),
            national=pl.col("weighted") / pl.col("weight_sum"),
        )
        .filter(pl.col("index").is_between(0, n - 1))
    )
    out[aggregated["index"].to_numpy()] = aggregated["national"].to_numpy()
    return out


def read_region_chunks(*, directory: Path, source: str) -> pl.DataFrame | None:
    """Read every parquet chunk of one source in one weather folder, or None if there is none."""
    paths = sorted(directory.glob(f"{source}_[0-9][0-9]_*.parquet"))
    if not paths:
        return None
    return (
        pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")
        .unique(subset=["region", "time"], keep="first", maintain_order=False)
        .sort("region", "time")
    )


def clean_radiation(*, column: str) -> pl.Expr:
    """Clip radiation to 0 and null values above `MAX_RADIATION` W/m2, which are impossible."""
    return (
        pl.when(pl.col(column) > MAX_RADIATION)
        .then(None)
        .otherwise(pl.col(column).clip(lower_bound=0.0))
        .alias("radiation")
    )


FORECAST_FOLDERS: Final[tuple[str, ...]] = ("weather_day2_temp", "weather_extra", "weather_day2")
"""Folders that hold earlier-run columns, in order of preference for an hour that more than one
holds.

`weather_day2_temp` is the download that covers 2024 onward, `weather_extra` holds the extra models'
`_previous_day1` columns from 1 November 2025, and `weather_day2` holds the `_previous_day2` columns
from 1 November 2025."""
FOLDER_OVERLAPS: Final[list[dict[str, object]]] = []
"""One record per model and column whose hours appear in two folders, for the inputs report."""


def column_across_folders(*, model: str, column: str) -> pl.DataFrame | None:
    """Return one column of one weather model, one value per region and hour, from every folder.

    Each folder is read column by column and hour by hour. Where two folders hold the same hour, the
    folder earlier in `FORECAST_FOLDERS` wins, and the largest difference between the folders is
    recorded in `FOLDER_OVERLAPS`.

    Args:
        model: An Open-Meteo model name.
        column: The Open-Meteo column name, such as `temperature_2m_previous_day2`.

    Returns:
        Columns `region`, `time`, and `value`, or None if no folder holds the column.
    """
    pieces = []
    for rank, folder in enumerate(FORECAST_FOLDERS):
        frame = read_region_chunks(directory=INPUTS_DIR / folder, source=model)
        if frame is None or column not in frame.columns:
            continue
        pieces.append(
            frame.select(
                "region", "time", pl.col(column).alias("value"), pl.lit(rank).alias("rank")
            ).drop_nulls("value")
        )
    if not pieces:
        return None
    stacked = pl.concat(pieces)
    spread = (
        stacked.group_by("region", "time")
        .agg((pl.col("value").max() - pl.col("value").min()).alias("spread"), pl.len().alias("n"))
        .filter(pl.col("n") > 1)
    )
    if spread.height:
        FOLDER_OVERLAPS.append(
            {
                "model": model,
                "column": column,
                "overlapping_hours": spread.height,
                "max_difference": float(spread["spread"].max()),  # ty: ignore[invalid-argument-type]
            }
        )
    return (
        stacked.sort("rank")
        .unique(subset=["region", "time"], keep="first")
        .drop("rank")
        .sort("region", "time")
    )


def forecast_long(*, model: str, lead: str) -> pl.DataFrame | None:
    """Return one weather model's region-point forecast at one lead, with temperature and radiation.

    Args:
        model: An Open-Meteo model name.
        lead: `d1` or `d2`.

    Returns:
        Columns `region`, `time`, `temperature`, and `radiation` (a null column where the model has
        no data), or None if no file holds the model.
    """
    suffix = PREVIOUS_RUN_SUFFIX[lead]
    temperature_name, radiation_name = f"temperature_2m{suffix}", f"shortwave_radiation{suffix}"
    pieces: list[pl.DataFrame] = []
    if lead == "d1" and model in ("ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe"):
        frame = read_region_chunks(directory=INPUTS_DIR / WEATHER_FOLDER, source=model)
        if frame is not None:
            pieces.append(
                frame.select(
                    "region",
                    "time",
                    pl.col("temperature_2m").alias("temperature"),
                    pl.col("shortwave_radiation").alias("radiation_raw"),
                )
            )
    else:
        temperature = column_across_folders(model=model, column=temperature_name)
        radiation = column_across_folders(model=model, column=radiation_name)
        if temperature is None and radiation is None:
            return None
        if temperature is None and radiation is not None:
            pieces.append(
                radiation.rename({"value": "radiation_raw"}).with_columns(
                    temperature=pl.lit(None, pl.Float64)
                )
            )
        elif radiation is None and temperature is not None:
            pieces.append(
                temperature.rename({"value": "temperature"}).with_columns(
                    radiation_raw=pl.lit(None, pl.Float64)
                )
            )
        elif temperature is not None and radiation is not None:
            pieces.append(
                temperature.rename({"value": "temperature"}).join(
                    radiation.rename({"value": "radiation_raw"}),
                    on=["region", "time"],
                    how="full",
                    coalesce=True,
                )
            )
    if not pieces:
        return None
    return pieces[0].select(
        "region", "time", "temperature", clean_radiation(column="radiation_raw")
    )


def station_national(*, weights: dict[str, float]) -> np.ndarray:
    """Average the stations' measured temperature to a national series.

    Each station carries its region's weight times its own share of the region. A missing
    station-hour drops its weight and the others are renormalised, as long as the stations that
    remain carry at least `MIN_STATION_COVERAGE` of the total weight.

    Args:
        weights: Region weights that sum to 1.

    Returns:
        The national temperature at each reading hour, NaN where the coverage is too low.
    """
    path = INPUTS_DIR / "station_temperature_history.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `fetch_more.py --part temperature` first.")
    stations = pl.read_parquet(path).select("station_id", "time", "region", "weight", "T")
    table = pl.DataFrame({"region": list(weights), "region_weight": list(weights.values())})
    total = (
        stations.select("station_id", "region", "weight")
        .unique(subset=["station_id"])
        .join(table, on="region")
        .select((pl.col("weight") * pl.col("region_weight")).sum())
        .item()
    )
    n = hour_grid().len() + 1
    aggregated = (
        stations.join(table, on="region")
        .with_columns(w=pl.col("weight") * pl.col("region_weight"))
        .filter(pl.col("T").is_not_null())
        .group_by("time")
        .agg((pl.col("w") * pl.col("T")).sum().alias("weighted"), pl.col("w").sum().alias("w"))
        .filter(pl.col("w") >= MIN_STATION_COVERAGE * total)
        .with_columns(
            index=grid_index(times=pl.col("time")), national=pl.col("weighted") / pl.col("w")
        )
        .filter(pl.col("index").is_between(0, n - 1))
    )
    out = np.full(n, np.nan)
    out[aggregated["index"].to_numpy()] = aggregated["national"].to_numpy()
    return out


def region_analysis_and_satellite() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the IFS analysis temperature and the SARAH-3 satellite radiation at the region points.

    The plan names LSA SAF, but the LSA SAF files are empty for all of 2024. SARAH-3 is complete
    from 25 January 2024, the start of every measured-weather download, and runs to 8 December 2026
    (correlation 0.977 with LSA SAF where both are positive, and 10 W/m2 lower on a mean of 330
    W/m2), and one product for every year avoids a change of basis.
    """
    analysis = read_region_chunks(directory=INPUTS_DIR / WEATHER_FOLDER, source="analysis")
    satellite = read_region_chunks(directory=INPUTS_DIR / WEATHER_FOLDER, source="satellite_sarah3")
    if analysis is None or satellite is None:
        raise FileNotFoundError("inputs/weather lacks the analysis or the SARAH-3 satellite files")
    return (
        analysis.select("region", "time", pl.col("temperature_2m").alias("temperature")),
        satellite.select("region", "time", clean_radiation(column="shortwave_radiation")),
    )


# ---------------------------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------------------------


def easter_sunday(*, year: int) -> date:
    """Return Easter Sunday of `year` (the anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def public_holidays(*, year: int) -> set[date]:
    """Return France's eleven public holidays of `year`."""
    easter = easter_sunday(year=year)
    return {
        date(year, 1, 1),
        easter + timedelta(days=1),
        date(year, 5, 1),
        date(year, 5, 8),
        easter + timedelta(days=39),
        easter + timedelta(days=50),
        date(year, 7, 14),
        date(year, 8, 15),
        date(year, 11, 1),
        date(year, 11, 11),
        date(year, 12, 25),
    }


def calendar_columns(*, dates: list[date]) -> pl.DataFrame:
    """Compute the date-level calendar columns.

    Args:
        dates: The Paris dates.

    Returns:
        One row per date with `holiday` (public holiday 1, bridge day 2, else 0), `days_to_holiday`
        (days to the nearest public holiday, unsigned and capped at 7, the plan's version 4),
        `days_to_holiday_signed` (the same, signed and positive when the holiday lies ahead, capped
        at plus or minus 7, the original plan's column, kept for the `as_planned` variant),
        `christmas_window` (days from 25 December within plus or minus 14, else null),
        and `christmas_period` (24 December to 1 January).
    """
    holidays: set[date] = set()
    for year in range(min(d.year for d in dates) - 1, max(d.year for d in dates) + 2):
        holidays |= public_holidays(year=year)
    ordered = np.array(sorted(h.toordinal() for h in holidays))
    rows = []
    for day in dates:
        bridge = (
            (day.weekday() == 4 and (day - timedelta(days=1)) in holidays)
            or (day.weekday() == 0 and (day + timedelta(days=1)) in holidays)
        ) and day not in holidays
        offsets = ordered - day.toordinal()
        nearest = int(offsets[np.argmin(np.abs(offsets) - 0.1 * (offsets > 0))])
        christmas_offsets = [
            (day - date(year, 12, 25)).days
            for year in (day.year - 1, day.year)
            if abs((day - date(year, 12, 25)).days) <= 14
        ]
        rows.append(
            {
                "paris_date": day,
                "holiday": 1 if day in holidays else (2 if bridge else 0),
                "days_to_holiday": float(min(abs(nearest), 7)),
                "days_to_holiday_signed": float(np.clip(nearest, -7, 7)),
                "christmas_window": float(christmas_offsets[0]) if christmas_offsets else None,
                "christmas_period": (day.month == 12 and day.day >= 24)
                or (day.month == 1 and day.day == 1),
            }
        )
    return pl.DataFrame(rows, schema_overrides={"christmas_window": pl.Float64})


def fetch_school_calendar() -> Path:
    """Download the education ministry's school calendar once, and return the cached CSV."""
    if SCHOOL_CALENDAR_PATH.exists():
        return SCHOOL_CALENDAR_PATH
    SCHOOL_CALENDAR_PATH.parent.mkdir(parents=True, exist_ok=True)
    response = httpx.get(
        SCHOOL_CALENDAR_URL,
        params={
            "lang": "fr",
            "use_labels": "false",
            "delimiter": ";",
            "select": "description,population,start_date,end_date,location,zones,annee_scolaire",
        },
        timeout=120.0,
        follow_redirects=True,
    )
    response.raise_for_status()
    temporary = SCHOOL_CALENDAR_PATH.with_suffix(".tmp")
    temporary.write_bytes(response.content)
    temporary.replace(SCHOOL_CALENDAR_PATH)
    return SCHOOL_CALENDAR_PATH


def school_holiday_share(*, dates: list[date]) -> pl.DataFrame:
    """Return, per date, the share of the three school-holiday zones that are on holiday.

    The ministry's file gives UTC timestamps of Paris midnight, so each timestamp is converted to
    Paris time before its date is taken. A zone is on holiday from the day `start` (the Saturday
    that a holiday starts) up to, but not including, the day `end` on which lessons resume.

    Args:
        dates: The Paris dates.

    Returns:
        Columns `paris_date` and `school_holiday_share`.
    """
    calendar = (
        pl.read_csv(fetch_school_calendar(), separator=";", encoding="utf8-lossy")
        .filter(
            pl.col("zones").is_in(SCHOOL_ZONES)
            & pl.col("description").str.contains("Vacances|Pont")
        )
        .select(
            "zones",
            pl.col("start_date")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%z")
            .dt.convert_time_zone("Europe/Paris")
            .dt.date()
            .alias("start"),
            pl.col("end_date")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%z")
            .dt.convert_time_zone("Europe/Paris")
            .dt.date()
            .alias("end"),
        )
        .unique()
    )
    spans = {
        zone: list(
            zip(
                calendar.filter(pl.col("zones") == zone)["start"].to_list(),
                calendar.filter(pl.col("zones") == zone)["end"].to_list(),
                strict=True,
            )
        )
        for zone in SCHOOL_ZONES
    }
    if any(not value for value in spans.values()):
        raise RuntimeError(
            f"The school calendar lacks a zone: { {k: len(v) for k, v in spans.items()} }"
        )
    shares = [
        sum(any(start <= day < end for start, end in spans[zone]) for zone in SCHOOL_ZONES)
        / len(SCHOOL_ZONES)
        for day in dates
    ]
    return pl.DataFrame({"paris_date": dates, "school_holiday_share": shares})


def tempo_by_hour(*, frame: pl.DataFrame) -> pl.Series:
    """Return the Tempo colour code (0 blue, 1 white, 2 red) of each hour, null if unknown.

    A Tempo day runs from 06:00 to 06:00 local time, so an hour before 06:00 belongs to the
    previous date's colour.
    """
    calendar = json.loads((INPUTS_DIR / "tempo_calendar.json").read_text())
    colours = pl.DataFrame(
        {
            "tempo_date": [date.fromisoformat(row["dateJour"]) for row in calendar],
            "tempo": [TEMPO_CODES.get(row["libCouleur"]) for row in calendar],
        },
        schema_overrides={"tempo": pl.Float64},
    )
    return (
        frame.select(
            tempo_date=pl.when(pl.col("local_hour") < 6)
            .then(pl.col("paris_date") - pl.duration(days=1))
            .otherwise(pl.col("paris_date"))
        )
        .join(colours, on="tempo_date", how="left")["tempo"]
        .alias("tempo")
    )


def national_centroid() -> tuple[float, float]:
    """Return the population-weighted latitude and longitude of each mainland region."""
    communes = pl.read_parquet(INPUTS_DIR / "communes.parquet").filter(
        pl.col("region").is_in(list(REGIONS))
    )
    weights = communes["population"].to_numpy().astype(np.float64)
    return (
        float(np.average(communes["lat"].to_numpy(), weights=weights)),
        float(np.average(communes["lon"].to_numpy(), weights=weights)),
    )


# ---------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------


def base_frame() -> pl.DataFrame:
    """Return the hourly frame with the Paris date, local hour, issue time, and calendar columns."""
    local = pl.col("time").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Paris")
    frame = pl.DataFrame({"time": hour_grid()}).with_columns(
        paris_date=local.dt.date(), local_hour=local.dt.hour().cast(pl.Int8)
    )
    dates = sorted(frame["paris_date"].unique().to_list())
    frame = (
        frame.join(calendar_columns(dates=dates), on="paris_date", how="left")
        .join(school_holiday_share(dates=dates), on="paris_date", how="left")
        .with_columns(
            day_of_week=pl.col("paris_date").dt.weekday().cast(pl.Int8),
            trend=(pl.col("paris_date") - pl.lit(date(2024, 1, 1)))
            .dt.total_days()
            .cast(pl.Float64),
            issue_time=pl.col("paris_date").map_elements(
                lambda day: issue_time_of(day=day), return_dtype=pl.Datetime
            ),
        )
    )
    latitude, longitude = national_centroid()
    midpoints = frame["time"] + timedelta(minutes=30)
    zenith, _ = solar_position(stamps=midpoints, latitude=latitude, longitude=longitude)
    return frame.with_columns(
        solar_elevation=pl.Series(90.0 - zenith), tempo=tempo_by_hour(frame=frame)
    )


def normal_day_flags(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `normal_winter_weekday`: the plan's definition of a normal winter weekday.

    A normal winter weekday is a Monday-to-Friday Paris day in December, January, or February that
    is not a public holiday or bridge day, not 24 December to 1 January, not an event day, and has
    all 24 hours with both the target and RTE's forecast.

    Args:
        frame: The hourly frame with `demand_gw`, `rte_da_gw`, and the calendar columns.

    Returns:
        The frame with `normal_winter_weekday` and `is_event_day`.
    """
    complete = (
        frame.group_by("paris_date")
        .agg(
            (pl.col("demand_gw").is_not_null() & pl.col("rte_da_gw").is_not_null())
            .sum()
            .alias("n_complete")
        )
        .with_columns(complete=pl.col("n_complete") == 24)
        .select("paris_date", "complete")
    )
    return (
        frame.join(complete, on="paris_date", how="left")
        .with_columns(
            is_event_day=pl.col("paris_date").is_in(list(EVENT_DATES)),
        )
        .with_columns(
            normal_winter_weekday=pl.col("complete")
            & (pl.col("day_of_week") <= 5)
            & pl.col("paris_date").dt.month().is_in([12, 1, 2])
            & (pl.col("holiday") == 0)
            & ~pl.col("christmas_period")
            & ~pl.col("is_event_day")
        )
        .drop("complete")
    )


def require_event_days_present(*, frame: pl.DataFrame) -> None:
    """Raise if any weather model's d1 or d2 column is missing on 7 or 8 December 2026.

    A model that is missing on an event day cannot be scored there, and a silent gap would drop the
    model from the contrast without a warning. A model with no `d2` radiation by design (AROME,
    HARMONIE, and UKMO serve none) is listed in `NO_D2_COLUMNS` and skipped at `d2`.

    Args:
        frame: The built demand frame.

    Raises:
        RuntimeError: If a required column has a null on an event day.
    """
    on_event = frame.filter(pl.col("paris_date").is_in(list(EVENT_DATES)))
    missing = []
    for lead in LEADS:
        for model in DEMAND_MODELS:
            for variable in ("temperature", "radiation"):
                if lead == "d2" and (model, variable) in NO_D2_COLUMNS:
                    continue
                column = forecast_column(lead=lead, source=model, variable=variable)
                if on_event[column].null_count():
                    missing.append(column)
    if missing:
        raise RuntimeError(f"These columns are missing on an event day: {missing}")


def rte_anchored_table(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the mean of target minus RTE's day-ahead forecast at midday on weekdays, by month.

    Args:
        frame: The built demand frame.

    Returns:
        Columns `year`, `month`, `target_source`, `hours`, and `target_minus_rte_gw`.
    """
    return (
        frame.filter(
            pl.col("demand_gw").is_not_null()
            & pl.col("rte_da_gw").is_not_null()
            & (pl.col("time").dt.weekday() <= 5)
            & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
        )
        .group_by(
            pl.col("time").dt.year().alias("year"),
            pl.col("time").dt.month().alias("month"),
            "target_source",
        )
        .agg(
            pl.len().alias("hours"),
            (pl.col("demand_gw") - pl.col("rte_da_gw")).mean().alias("target_minus_rte_gw"),
        )
        .sort("year", "month", "target_source")
    )


def overlap_table() -> pl.DataFrame:
    """Return the folder overlaps found while reading the forecasts, per model and column."""
    if not FOLDER_OVERLAPS:
        return pl.DataFrame({"note": ["No hour appears in more than one folder."]})
    return (
        pl.DataFrame(FOLDER_OVERLAPS)
        .unique(subset=["model", "column"], keep="last")
        .sort("model", "column")
    )


def availability_table(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Summarise each weather model and lead's first date and non-null share of each variable."""
    rows = []
    for lead in LEADS:
        for model in DEMAND_MODELS:
            row: dict[str, object] = {"lead": lead, "model": model}
            for variable in ("temperature", "radiation"):
                column = forecast_column(lead=lead, source=model, variable=variable)
                present = frame.filter(pl.col(column).is_not_null())
                row[f"{variable}_first_date"] = present["paris_date"].min()
                row[f"{variable}_rows"] = present.height
            rows.append(row)
    return pl.DataFrame(rows)


def main() -> None:  # noqa: PLR0915
    """Build `demand_inputs.parquet` and its report."""
    selftest()
    print("Selftest passed: no feature reads data after the issue time.", flush=True)
    weights = region_weights()
    frame = base_frame()
    target, target_lines = build_target(grid=frame.select("time"))
    frame = frame.join(target, on="time", how="left").sort("time")
    day_rows, issue_indices, dates = day_structure(frame=frame)
    n = frame.height

    analysis_long, satellite_long = region_analysis_and_satellite()
    columns: dict[str, np.ndarray] = {}
    station_vs_grid: dict[str, np.ndarray] = {}
    for key, suffix in (("pop", ""), ("cons", "_cw")):
        analysis = national_series(long=analysis_long, value="temperature", weights=weights[key])
        station = station_national(weights=weights[key])
        measured = spliced_temperature_features(
            analysis=station,
            forecast=station,
            day_rows=day_rows,
            issue_indices=[n + 1] * len(dates),
        )
        for name, values in measured.items():
            columns[f"{name}{suffix}"] = values
        columns[f"radiation{suffix}"] = national_series(
            long=satellite_long, value="radiation", weights=weights[key], label_shift_hours=1
        )[:n]
        columns[f"analysis_temperature{suffix}"] = spliced_temperature_features(
            analysis=analysis,
            forecast=analysis,
            day_rows=day_rows,
            issue_indices=[n + 1] * len(dates),
        )["temperature"]
        station_vs_grid[key] = station
        for lead in LEADS:
            for model in DEMAND_MODELS:
                long = forecast_long(model=model, lead=lead)
                names = {
                    variable: forecast_column(
                        lead=lead,
                        source=model,
                        variable=variable,
                        weighting=key,  # ty: ignore[invalid-argument-type]
                    )
                    for variable in WEATHER_VARIABLES
                }
                if long is None:
                    for name in names.values():
                        columns[name] = np.full(n, np.nan)
                    continue
                forecast = national_series(long=long, value="temperature", weights=weights[key])
                features = spliced_temperature_features(
                    analysis=analysis,
                    forecast=forecast,
                    day_rows=day_rows,
                    issue_indices=issue_indices,
                )
                check_splice_on_real_series(
                    analysis=analysis,
                    forecast=forecast,
                    day_rows=day_rows,
                    issue_indices=issue_indices,
                    features=features,
                )
                columns[names["temperature"]] = features["temperature"]
                columns[names["temperature_24h"]] = features["temperature_24h"]
                columns[names["temperature_72h"]] = features["temperature_72h"]
                columns[names["radiation"]] = national_series(
                    long=long, value="radiation", weights=weights[key], label_shift_hours=1
                )[:n]
        print("weights", key, "done", flush=True)

    frame = frame.with_columns(
        *(pl.Series(name, values).fill_nan(None) for name, values in columns.items())
    )
    frame = add_lags(frame=frame, day_rows=day_rows, dates=dates)
    check_no_leakage(frame=frame)
    frame = normal_day_flags(frame=frame)
    availability = availability_table(frame=frame)
    availability.write_csv(output_path(name="demand_input_availability.csv"))
    # The guard runs before the frame is written, so a frame with event-day gaps is never left
    # where the fit script reads it.
    require_event_days_present(frame=frame)
    frame.write_parquet(output_path(name=DEMAND_INPUTS_PATH.name))
    measured_radiation = frame.filter(pl.col("radiation").is_not_null())["time"]
    radiation_first, radiation_last = measured_radiation.min(), measured_radiation.max()
    print(f"Measured radiation from {radiation_first} to {radiation_last}.", flush=True)
    radiation_by_year = (
        frame.group_by(pl.col("time").dt.year().alias("year"))
        .agg(pl.col("radiation").is_not_null().mean().alias("share_non_null"))
        .sort("year")
    )
    rte_anchor = rte_anchored_table(frame=frame)
    rte_anchor.write_csv(output_path(name="target_minus_rte_by_month.csv"))

    station_minus_grid = (
        frame.filter(
            pl.col("paris_date").is_in(list(EVENT_DATES))
            & pl.col("time").dt.hour().is_between(10, 14)
        )
        .select(
            "paris_date",
            (pl.col("temperature") - pl.col("analysis_temperature"))
            .mean()
            .over("paris_date")
            .alias("station_minus_grid_c"),
        )
        .unique()
    )
    normal_difference = frame.filter(pl.col("normal_winter_weekday")).select(
        (pl.col("temperature") - pl.col("analysis_temperature")).mean().alias("mean"),
        (pl.col("temperature") - pl.col("analysis_temperature")).std().alias("std"),
    )
    lines = [
        "# Demand inputs: build report",
        "",
        (
            f"Rows: {frame.height} hours, {frame.width} columns. Day D is the Paris calendar day; "
            f"the "
            "issue time is 08:00 UTC on D minus 1."
        ),
        "",
        "## Target and RTE's forecast",
        "",
        *target_lines,
        markdown_table(
            frame=frame.group_by("target_source").agg(pl.len().alias("hours")).sort("target_source")
        ),
        "",
        markdown_table(
            frame=frame.group_by("rte_source").agg(pl.len().alias("hours")).sort("rte_source")
        ),
        "",
        "## Station minus grid check (IFS analysis at the region points), 10 to 14 UTC",
        "",
        markdown_table(frame=station_minus_grid.sort("paris_date"), digits=2),
        "",
        (
            f"Normal winter weekdays (all hours): mean {normal_difference['mean'][0]:.2f} C, "
            f"standard deviation {normal_difference['std'][0]:.2f} C."
        ),
        "",
        "## Measured radiation coverage",
        "",
        (
            f"Non-null measured `radiation` runs from {radiation_first} to {radiation_last} UTC "
            f"(SARAH-3 "
            "satellite radiation, national). A gap at the start or end of this range shortens Part "
            "A's "
            "training and test rows."
        ),
        "",
        markdown_table(frame=radiation_by_year, digits=3),
        "",
        "## Target minus RTE's forecast, midday on weekdays, by month",
        "",
        (
            "Where ENTSO-E's 2024 and 2025 load is on disk and passes the basis test, it is the "
            "target; otherwise the target is cons-def corrected onto the ENTSO-E basis, and the "
            "correction has a "
            "held-out error of about 0.5 to 1 GW at midday. This table anchors the target on RTE's "
            "forecast: a month whose bias differs from the same month of 2026 (ENTSO-E) is a month "
            "where "
            "the correction is suspect. Gigawatts."
        ),
        "",
        markdown_table(frame=rte_anchor, digits=2),
        "",
        "## Hours that appear in two forecast folders",
        "",
        (
            "Largest absolute difference between the folders where an hour appears in both. "
            "Differences "
            "should be zero."
        ),
        "",
        markdown_table(frame=overlap_table()),
        "",
        "## Availability of each weather model's columns",
        "",
        markdown_table(frame=availability),
        "",
        (
            "Normal winter weekdays: "
            f"{frame.filter(pl.col('normal_winter_weekday')).select(pl.col('paris_date').n_unique()).item()}."
        ),
        "",
    ]
    output_path(name=DEMAND_INPUTS_REPORT_PATH.name).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--selftest", action="store_true", help="run only the synthetic checks")
    parser.add_argument(
        "--output-dir", type=Path, default=STUDY_DIR, help="where every output goes"
    )
    arguments = parser.parse_args()
    OUTPUT_DIR = arguments.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if arguments.selftest:
        selftest()
        print("Selftest passed.")
    else:
        main()
