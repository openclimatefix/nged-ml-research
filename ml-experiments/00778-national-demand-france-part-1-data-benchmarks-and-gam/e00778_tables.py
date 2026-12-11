"""Experiment 778: build the ENS cell weights and the national, regional, and weather tables.

The station table is built here too.

Run, on the workstation (`OMP_NUM_THREADS=1` and the other single-thread variables set):

```bash
export DATA_PATH_INTERNAL=<shared data folder> PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src:studies/weather_downloads:ml-experiments/<this folder>
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 -p AllowedCPUs=8-15 \
    .venv/bin/python ml-experiments/<this folder>/e00778_tables.py \
    --source-study-dir <France study data folder> --workers 4
```

Add `--smoke` to write under `.claude/scratch/e00778_smoke/tables/` instead; a real run needs the
`code_review` marker (see `e00778_gate.py`). `--part` builds one table at a time.

Every table lands in `<output>/tables/`. Times are naive UTC, and an hourly row is labelled by the
start of its hour; a local date is the date in the settings' time zone.

- `cell_weights.parquet`: `series_id`, `lat_index`, `lon_index`, `latitude`, `longitude`,
  `weight`. Each populated place gives its population to its nearest ENS cell; a region's weights
  sum to 1, and the national series' weights are the population shares of every place.
- `national_hourly.parquet`: one row per hour from the first ENTSO-E hour. `actual_mw`,
  `actual_filled`, `forecast_mw` (RTE's day-ahead forecast), `forecast_filled`, `source`,
  `operator_consolidated_mw` and `operator_real_time_mw` (éCO2mix's national consumption),
  `station_temperature_c` (the national population-weighted station temperature), the local
  calendar columns, `forecast_published`, `lockdown`, and `scored`: true where the actual and the
  forecast exist, neither was filled, and the forecast was published that day. The scored row set
  of each origin is this flag restricted to the development months; the two origins share it.
- `regional_hourly.parquet`: `series_id`, `time`, the local columns, `consumption_mw` (raw, labels
  moved 30 minutes earlier for the consolidated vintage), `vintage`, `derived` (the derived region
  rebuilt as national minus the other 11), and `consumption_rescaled_<origin>_mw` (the row's value
  times its own local date's ratio for that origin). A lag read for target day D must be multiplied
  by D's ratio from `regional_scale.parquet`, not by the lag's own day's ratio.
- `regional_scale.parquet`: `local_date`, `origin`, `scale`, `window_start`, `window_end`,
  `n_hours`. The ratio of ENTSO-E's national load to the sum of the regions over the
  `lookback_days` that end `measured_lag_hours` before the origin on the day before. `window_end`
  is the end of the newest hour the ratio read, null where the ratio is null.
- `stations_hourly.parquet`: `series_id`, `time`, `temperature_c`, `dew_point_c`,
  `radiation_w_m2`. A row starting at `t` holds the mean of the temperature and dew-point spot
  readings labelled `t` and `t + 1 h` (the hour's mid-point) and the radiation labelled `t + 1 h`
  (the mean over the hour ending at that label). Stations are averaged with their weights,
  renormalised over the stations reporting in the hour, and a regional value needs stations
  carrying `MIN_STATION_COVERAGE` of the weight of the region's stations that report the variable
  at some hour of that year. The national value is the
  population-weighted mean of the 12 regions and needs all 12.
- `ens_hourly/<year>.parquet`: one row per ENS run, series, and hourly valid time (leads 0 to 71
  h): `<variable>_mean` and `<variable>_spread` (the mean and the standard deviation, `ddof=0`,
  across the 51 members) of the 8 variables, of `t925_minus_t2m`, and of `wind_speed_10m`. Each
  member's population-weighted value is interpolated to half-hours by its variable's rule, the two
  half-hours of each hour are averaged, and only then are the mean and spread taken
  (`e00778_ens_interpolation.py` states the rules). Precipitation is in mm/h.
- `calendar_daily.parquet`: per `series_id` and `local_date`: `public_holiday`, `bridge_day`,
  `school_holiday_share` (the series' population share in zones on holiday), `tariff_colour_
  previous_day` (Tempo colour of the day before: 0 blue, 1 white, 2 red), `tariff_red_days_left`
  (red days left in the target day's season after the day before), `tariff_known_at` (when the day
  before's colour was fixed, UTC), `clock_change_day`, `hours_in_day`, and `lockdown`.
- `ens_correction_<origin>.parquet`: per `series_id`, `local_date` (target), `utc_hour`, and
  corrected variable: the mean of the ENS mean minus the stations, over the `lookback_days` local
  days ending `lookback_gap_days` before the target day, with the ENS of each of those days taken
  from that day's own permitted run. Fewer than `min_lookback_values` days gives a correction of
  zero, and the count is kept.
- `weather_<origin>/<year>.parquet`: one row per series and target hour of every target day whose
  ENS run is on disk: the ENS columns, the corrected columns, the temperature-history columns (see
  `history_columns`), the station summaries known at the
  origin, the target, the day and week lags (the week lag is the same local hour 7 local days
  before), the rescaling ratio, the calendar, and the provenance columns that `e00778_lookahead.py`
  checks. Each provenance column is taken from the rows a value actually read.

Peak memory, estimated from the row counts: about 2.5 GB, while the 12 years of station readings
are aggregated one year at a time (about 2.1 million station-hours a year) and the weather rows of
one year are joined (about 115,000 rows a year per origin). The ENS reduction holds one run
(110 MB) per worker. The measured peak is in the smoke log.
"""

import argparse
import time as clock
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import xarray as xr
from e00778_ens_interpolation import reduce_run, series_centres, store_init
from e00778_gate import (
    add_common_arguments,
    by_local_hour_days_later,
    gate_or_smoke,
    local_columns,
    source_paths,
)
from e00778_settings import SETTINGS_BY_NAME, CountrySettings, Origin, SourcePaths
from scipy.signal import lfilter

ENS_GRID_STEP_DEGREES: Final[float] = 0.25
MIN_STATION_COVERAGE: Final[dict[str, float]] = {
    "temperature_c": 0.7,
    "dew_point_c": 0.7,
    "radiation_w_m2": 0.2,
}
"""A regional station value needs stations carrying this share of the region's weight. Fewer
stations measure radiation, so its floor is lower."""
MAGNUS_A: Final[float] = 17.625
MAGNUS_B_C: Final[float] = 243.04
STATION_COLUMNS: Final[tuple[str, ...]] = ("temperature_c", "dew_point_c", "radiation_w_m2")
DAYS_PER_WEEK: Final[int] = 7
TABLES: Final[tuple[str, ...]] = (
    "weights",
    "national",
    "stations",
    "regional",
    "calendar",
    "ens",
    "weather",
    "lookahead",
)


# ---------------------------------------------------------------------------------------------
# Small shared rules
# ---------------------------------------------------------------------------------------------


def origin_time(*, target_day: date, origin: Origin) -> datetime:
    """Return the origin of target day `target_day`: `origin.hour_utc` on the day before, UTC."""
    day_before = target_day - timedelta(days=1)
    return datetime(day_before.year, day_before.month, day_before.day, origin.hour_utc)  # noqa: DTZ001 - naive UTC


def measured_cutoff(*, settings: CountrySettings, target_day: date, origin: Origin) -> datetime:
    """Return the newest end time a measured value may have: the origin minus the measured lag."""
    return origin_time(target_day=target_day, origin=origin) - timedelta(
        hours=settings.measured_lag_hours
    )


def permitted_init(*, target_day: date, origin: Origin) -> datetime:
    """Return the newest ENS run the origin may read: 00:00 UTC, `ens_run_days_before` days back."""
    day = target_day - timedelta(days=origin.ens_run_days_before)
    return datetime(day.year, day.month, day.day)  # noqa: DTZ001 - naive UTC


def choose_init(*, available: list[datetime], permitted: datetime) -> datetime | None:
    """Return the newest available run at or before `permitted`, or None.

    Args:
        available: The runs on disk, sorted.
        permitted: The newest run the origin may read.

    Returns:
        The run, or None if every run on disk is newer.
    """
    stamps = np.array(available, dtype="datetime64[us]")
    position = int(np.searchsorted(stamps, np.datetime64(permitted, "us"), side="right"))
    return available[position - 1] if position else None


def local_day_bounds(*, settings: CountrySettings, day: date) -> tuple[datetime, datetime]:
    """Return the naive UTC start and end of a local calendar day.

    Args:
        settings: The country settings.
        day: The local date.

    Returns:
        The UTC instants of the local midnights that start and end the day.
    """
    frame = pl.select(
        start=pl.datetime(day.year, day.month, day.day, time_zone=settings.time_zone),
        end=pl.datetime(day.year, day.month, day.day, time_zone=settings.time_zone)
        .dt.offset_by("1d")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None),
    ).with_columns(start=pl.col("start").dt.convert_time_zone("UTC").dt.replace_time_zone(None))
    return frame["start"].item(), frame["end"].item()


def in_lockdown(*, settings: CountrySettings, dates: pl.Expr) -> pl.Expr:
    """Return whether each local date falls in a lockdown of the settings."""
    flag = pl.lit(value=False)
    for first, last in settings.lockdowns:
        flag = flag | dates.is_between(first, last)
    return flag


def hourly_grid(*, first: datetime, last: datetime) -> pl.DataFrame:
    """Return one `time` per UTC hour from `first` to `last` inclusive."""
    return pl.DataFrame({"time": pl.datetime_range(first, last, interval="1h", eager=True)}).cast(
        {"time": pl.Datetime("us")}
    )


def bounds(*, series: pl.Series) -> tuple[Any, Any]:
    """Return the smallest and largest non-null values of a series (typed loosely for `ty`)."""
    values = series.drop_nulls().sort().to_list()
    return values[0], values[-1]


def tables_dir(*, root: Path) -> Path:
    """Return the tables folder under an output root, created if missing."""
    folder = root / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def ens_stores(*, paths: SourcePaths) -> list[Path]:
    """Return every complete ENS run store, sorted by run; a `.partial` store is never listed."""
    return sorted((paths.experiment_dir / "inputs" / "ens").glob("*.zarr"))


# ---------------------------------------------------------------------------------------------
# Cell weights
# ---------------------------------------------------------------------------------------------


def build_cell_weights(*, settings: CountrySettings, paths: SourcePaths) -> pl.DataFrame:
    """Give each populated place's population to its nearest ENS cell, per series.

    Args:
        settings: The country settings.
        paths: The input folders.

    Returns:
        The `cell_weights.parquet` layout.

    Raises:
        RuntimeError: If a place lies outside the ENS box or a series' weights do not sum to 1.
    """
    with xr.open_zarr(ens_stores(paths=paths)[-1], consolidated=False, chunks=None) as store:
        latitudes = store["latitude"].to_numpy()
        longitudes = store["longitude"].to_numpy()
    north, west = float(latitudes.max()), float(longitudes.min())
    places = settings.adapters.communes(paths).with_columns(
        lat_index=((north - pl.col("latitude")) / ENS_GRID_STEP_DEGREES).round().cast(pl.Int32),
        lon_index=((pl.col("longitude") - west) / ENS_GRID_STEP_DEGREES).round().cast(pl.Int32),
    )
    outside = places.filter(
        ~pl.col("lat_index").is_between(0, len(latitudes) - 1)
        | ~pl.col("lon_index").is_between(0, len(longitudes) - 1)
    )
    if outside.height:
        msg = f"{outside.height} places lie outside the ENS box"
        raise RuntimeError(msg)
    national = places.with_columns(series_id=pl.lit(settings.national_series_id))
    weights = (
        pl.concat([places, national])
        .group_by("series_id", "lat_index", "lon_index")
        .agg(pl.col("population").sum())
        .with_columns(weight=pl.col("population") / pl.col("population").sum().over("series_id"))
        .with_columns(
            latitude=north - pl.col("lat_index") * ENS_GRID_STEP_DEGREES,
            longitude=west + pl.col("lon_index") * ENS_GRID_STEP_DEGREES,
        )
        .select("series_id", "lat_index", "lon_index", "latitude", "longitude", "weight")
        .sort("series_id", "lat_index", "lon_index")
    )
    sums = weights.group_by("series_id").agg(pl.col("weight").sum(), cells=pl.len())
    if set(sums["series_id"]) != set(settings.series_ids) or (
        bounds(series=(sums["weight"] - 1.0).abs())[1] > 1e-9
    ):
        msg = f"weights do not cover every series or do not sum to 1: {sums}"
        raise RuntimeError(msg)
    print("Cells per series:", dict(sums.select("series_id", "cells").iter_rows()), flush=True)
    return weights


def weight_matrix(
    *, settings: CountrySettings, weights: pl.DataFrame, shape: tuple[int, int]
) -> np.ndarray:
    """Return the weights as a dense matrix of shape (cells, series), cells in row-major order.

    Args:
        settings: The country settings, whose `series_ids` order the columns.
        weights: The `cell_weights.parquet` layout.
        shape: The ENS grid's (latitudes, longitudes).

    Returns:
        The matrix.
    """
    matrix = np.zeros((shape[0] * shape[1], len(settings.series_ids)))
    for column, series in enumerate(settings.series_ids):
        rows = weights.filter(pl.col("series_id") == series)
        cells = rows["lat_index"].to_numpy() * shape[1] + rows["lon_index"].to_numpy()
        matrix[cells, column] = rows["weight"].to_numpy()
    return matrix


# ---------------------------------------------------------------------------------------------
# National table
# ---------------------------------------------------------------------------------------------


def lag_survey(*, national: pl.DataFrame) -> pl.DataFrame:
    """Per month, compare the hourly changes of ENTSO-E's load with éCO2mix's at lags 0 and 1.

    The France study's `build_demand_inputs.lag_check`, applied to every month on disk: a month in
    which the actual load moved one hour earlier fits éCO2mix's consolidated consumption better
    is stamped one hour late.

    Args:
        national: The national table with `actual_mw` and `operator_consolidated_mw`.

    Returns:
        One row per month with `lag0_mw`, `lag1_mw`, and `flagged`.
    """
    return (
        national.sort("time")
        .with_columns(
            lag0_mw=(pl.col("actual_mw").diff() - pl.col("operator_consolidated_mw").diff()).abs(),
            lag1_mw=(
                pl.col("actual_mw").diff() - pl.col("operator_consolidated_mw").shift(1).diff()
            ).abs(),
        )
        .group_by(month=pl.col("time").dt.strftime("%Y-%m"))
        .agg(pl.col("lag0_mw").mean(), pl.col("lag1_mw").mean(), n=pl.col("lag0_mw").count())
        .filter(pl.col("n") > 0)
        .with_columns(flagged=pl.col("lag1_mw") < pl.col("lag0_mw"))
        .sort("month")
    )


def build_national(
    *, settings: CountrySettings, paths: SourcePaths, stations: pl.DataFrame
) -> pl.DataFrame:
    """Build the national hourly table and print its validation.

    Args:
        settings: The country settings.
        paths: The input folders.
        stations: The `stations_hourly.parquet` layout.

    Returns:
        The `national_hourly.parquet` layout.
    """
    national = settings.adapters.load_national(paths)
    operator = (
        settings.adapters.load_operator_national(paths)
        .pivot(on="vintage", index="time", values="consumption_mw")
        .rename(
            {"consolidated": "operator_consolidated_mw", "real_time": "operator_real_time_mw"},
            strict=False,
        )
    )
    for column in ("operator_consolidated_mw", "operator_real_time_mw"):
        if column not in operator.columns:
            operator = operator.with_columns(pl.lit(None, dtype=pl.Float64).alias(column))
    station_temperature = stations.filter(
        pl.col("series_id") == settings.national_series_id
    ).select("time", station_temperature_c="temperature_c")
    frame = (
        national.join(operator, on="time", how="left")
        .join(station_temperature, on="time", how="left")
        .with_columns(**local_columns(settings=settings, time=pl.col("time")))
        .with_columns(lockdown=in_lockdown(settings=settings, dates=pl.col("local_date")))
    )
    dropped = settings.adapters.missing_forecast_days(
        frame.select("local_date", "time", "forecast_mw")
    )
    frame = frame.with_columns(
        forecast_published=~pl.col("local_date").is_in(dropped),
    ).with_columns(
        scored=pl.col("actual_mw").is_not_null()
        & pl.col("forecast_mw").is_not_null()
        & ~pl.col("actual_filled")
        & ~pl.col("forecast_filled")
        & pl.col("forecast_published")
    )
    _print_national_validation(frame=frame)
    return frame.sort("time")


def _print_national_validation(*, frame: pl.DataFrame) -> None:
    """Print the national table's `data-validation` checks: gaps, fills, ranges, and lag survey."""
    duplicates = frame["time"].is_duplicated().sum()
    steps = frame["time"].diff().drop_nulls().unique().to_list()
    print(f"National: {frame.height} hours, {duplicates} duplicate times, steps {steps}.")
    per_year = (
        frame.group_by(year=pl.col("time").dt.year())
        .agg(
            hours=pl.len(),
            actual_null=pl.col("actual_mw").is_null().sum(),
            actual_filled=pl.col("actual_filled").sum(),
            forecast_null=pl.col("forecast_mw").is_null().sum(),
            forecast_filled=pl.col("forecast_filled").sum(),
            scored=pl.col("scored").sum(),
            actual_min=pl.col("actual_mw").min(),
            actual_max=pl.col("actual_mw").max(),
            peak_utc_hour=pl.col("actual_mw").arg_max(),
            station_null=pl.col("station_temperature_c").is_null().sum(),
            consolidated_over_actual=(
                pl.col("operator_consolidated_mw").sum() / pl.col("actual_mw").sum()
            ),
        )
        .sort("year")
    )
    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=200):
        print(per_year.drop("peak_utc_hour"))
        profile = (
            frame.group_by(year=pl.col("time").dt.year(), utc_hour=pl.col("time").dt.hour())
            .agg(pl.col("actual_mw").mean())
            .sort("year", "actual_mw", descending=[False, True])
            .group_by("year", maintain_order=True)
            .first()
        )
        print(
            "Hour of the mean national peak per year (UTC):",
            dict(profile.select("year", "utc_hour").iter_rows()),
        )
        survey = lag_survey(national=frame)
        flagged = survey.filter(pl.col("flagged"))
        print(f"Lag survey against éCO2mix consolidated: {survey.height} months, flagged:")
        print(flagged)


# ---------------------------------------------------------------------------------------------
# Stations
# ---------------------------------------------------------------------------------------------


def _station_labels(*, readings: pl.DataFrame) -> pl.DataFrame:
    """Average one year of station readings to regional values per label time.

    Args:
        readings: The `iter_station_years` layout.

    Returns:
        Columns `series_id`, `time` (the label), and one column per `STATION_COLUMNS`.
    """
    gamma = (pl.col("humidity_pct") / 100.0).log() + MAGNUS_A * pl.col("temperature_c") / (
        MAGNUS_B_C + pl.col("temperature_c")
    )
    readings = readings.with_columns(
        dew_point_c=pl.when(pl.col("humidity_pct") > 0).then(
            MAGNUS_B_C * gamma / (MAGNUS_A - gamma)
        ),
        radiation_w_m2=pl.col("radiation_w_m2").clip(lower_bound=0.0),
    )
    pieces = []
    for column in STATION_COLUMNS:
        present = readings.filter(pl.col(column).is_not_null() & pl.col(column).is_not_nan())
        # The coverage floor counts only the stations that report the column in this year: many
        # stations' rows carry other measurements only.
        totals = (
            present.select("station_id", "series_id", "weight")
            .unique(subset=["station_id"])
            .group_by("series_id")
            .agg(total=pl.col("weight").sum())
        )
        pieces.append(
            present.group_by("series_id", "time")
            .agg(
                weighted=(pl.col("weight") * pl.col(column)).sum(),
                covered=pl.col("weight").sum(),
            )
            .join(totals, on="series_id")
            .filter(pl.col("covered") >= MIN_STATION_COVERAGE[column] * pl.col("total"))
            .select("series_id", "time", (pl.col("weighted") / pl.col("covered")).alias(column))
        )
    labels = pieces[0]
    for piece in pieces[1:]:
        labels = labels.join(piece, on=["series_id", "time"], how="full", coalesce=True)
    return labels


def build_stations(
    *, settings: CountrySettings, paths: SourcePaths, population: dict[str, float]
) -> pl.DataFrame:
    """Build the hourly station table, one year of readings at a time, and print its coverage.

    Args:
        settings: The country settings.
        paths: The input folders.
        population: Each region's share of the national population.

    Returns:
        The `stations_hourly.parquet` layout.
    """
    labels = []
    for year in settings.adapters.station_years:
        readings = settings.adapters.iter_station_years(paths, year)
        if not readings.height:
            continue
        coverage = (
            readings.group_by("series_id")
            .agg(
                stations=pl.col("station_id").n_unique(),
                humidity_stations=pl.col("station_id")
                .filter(pl.col("humidity_pct").is_not_null())
                .n_unique(),
                radiation_stations=pl.col("station_id")
                .filter(pl.col("radiation_w_m2").is_not_null())
                .n_unique(),
                humidity_share=pl.col("humidity_pct").is_not_null().mean(),
                radiation_share=pl.col("radiation_w_m2").is_not_null().mean(),
            )
            .sort("series_id")
        )
        print(f"Stations {year}: per region, stations and the share of readings present:")
        with pl.Config(tbl_rows=20, tbl_width_chars=160):
            print(coverage)
        labels.append(_station_labels(readings=readings))
        del readings
    by_label = pl.concat(labels).unique(subset=["series_id", "time"], keep="first")
    shares = pl.DataFrame({"series_id": list(population), "share": list(population.values())})
    national = (
        by_label.join(shares, on="series_id")
        .group_by("time")
        .agg(
            *[
                pl.when(pl.col(column).count() == len(population)).then(
                    (pl.col(column) * pl.col("share")).sum()
                )
                for column in STATION_COLUMNS
            ]
        )
        .with_columns(series_id=pl.lit(settings.national_series_id))
    )
    by_label = pl.concat([by_label, national.select(by_label.columns)])
    next_label = by_label.with_columns(time=pl.col("time") - pl.duration(hours=1)).rename(
        {column: f"{column}_next" for column in STATION_COLUMNS}
    )
    rows = (
        by_label.join(next_label, on=["series_id", "time"], how="full", coalesce=True)
        .select(
            "series_id",
            "time",
            temperature_c=pl.mean_horizontal("temperature_c", "temperature_c_next"),
            dew_point_c=pl.mean_horizontal("dew_point_c", "dew_point_c_next"),
            radiation_w_m2="radiation_w_m2_next",
        )
        .sort("series_id", "time")
    )
    print(
        "Station rows per series:",
        dict(rows.group_by("series_id").agg(pl.col("temperature_c").count()).iter_rows()),
        flush=True,
    )
    return rows


# ---------------------------------------------------------------------------------------------
# Regional table
# ---------------------------------------------------------------------------------------------


def build_regional(
    *, settings: CountrySettings, paths: SourcePaths, national: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build the regional hourly table and the rescaling ratios of every origin.

    Args:
        settings: The country settings.
        paths: The input folders.
        national: The `national_hourly.parquet` layout.

    Returns:
        The `regional_hourly.parquet` and `regional_scale.parquet` layouts.
    """
    raw = settings.adapters.load_regional(paths)
    first, last = bounds(series=raw["time"])
    grid = hourly_grid(first=first, last=last).join(
        pl.DataFrame({"series_id": list(settings.regional_series)}), how="cross"
    )
    frame = grid.join(raw, on=["series_id", "time"], how="left").with_columns(
        derived=pl.lit(value=False)
    )
    if settings.derived_region is not None:
        frame = _derive_region(settings=settings, frame=frame, national=national)
    frame = frame.with_columns(**local_columns(settings=settings, time=pl.col("time")))
    per_year = (
        frame.group_by(year=pl.col("time").dt.year(), series=pl.col("series_id"))
        .agg(missing=pl.col("consumption_mw").is_null().sum(), derived=pl.col("derived").sum())
        .filter((pl.col("missing") > 0) | (pl.col("derived") > 0))
        .sort("year", "series")
    )
    print("Regional hours missing or derived, per year and region:")
    with pl.Config(tbl_rows=200):
        print(per_year)
    scales = pl.concat(
        [
            _regional_scale(settings=settings, regional=frame, national=national, origin=origin)
            for origin in settings.origins
        ]
    )
    for origin in settings.origins:
        frame = (
            frame.join(
                scales.filter(pl.col("origin") == origin.name).select(
                    "local_date", pl.col("scale").alias(f"scale_{origin.name}")
                ),
                on="local_date",
                how="left",
            )
            .with_columns(
                (pl.col("consumption_mw") * pl.col(f"scale_{origin.name}")).alias(
                    f"consumption_rescaled_{origin.name}_mw"
                )
            )
            .drop(f"scale_{origin.name}")
        )
    return frame.sort("series_id", "time"), scales


def _derive_region(
    *, settings: CountrySettings, frame: pl.DataFrame, national: pl.DataFrame
) -> pl.DataFrame:
    """Fill the derived region where missing: the operator's national consumption minus the others.

    The national consumption is taken from the vintage of the other regions in that hour.

    Args:
        settings: The country settings.
        frame: Regional rows on a full grid, with `consumption_mw`, `vintage`, and `derived`.
        national: The national table with the operator's two vintages.

    Returns:
        The frame with the derived region filled where possible.
    """
    others = (
        frame.filter(pl.col("series_id") != settings.derived_region)
        .group_by("time")
        .agg(
            others_mw=pl.col("consumption_mw").sum(),
            n=pl.col("consumption_mw").count(),
            vintage=pl.col("vintage").drop_nulls().mode().first(),
        )
        .filter(pl.col("n") == len(settings.regional_series) - 1)
        .join(
            national.select("time", "operator_consolidated_mw", "operator_real_time_mw"),
            on="time",
            how="left",
        )
        .with_columns(
            national_mw=pl.when(pl.col("vintage") == "consolidated")
            .then(pl.col("operator_consolidated_mw"))
            .otherwise(pl.col("operator_real_time_mw"))
        )
        .select("time", "vintage", derived_mw=pl.col("national_mw") - pl.col("others_mw"))
        .with_columns(series_id=pl.lit(settings.derived_region))
    )
    return (
        frame.join(others, on=["series_id", "time"], how="left", suffix="_derived")
        .with_columns(
            derived=pl.col("consumption_mw").is_null() & pl.col("derived_mw").is_not_null(),
        )
        .with_columns(
            consumption_mw=pl.coalesce("consumption_mw", "derived_mw"),
            vintage=pl.coalesce("vintage", "vintage_derived"),
        )
        .drop("derived_mw", "vintage_derived")
    )


def _regional_scale(
    *,
    settings: CountrySettings,
    regional: pl.DataFrame,
    national: pl.DataFrame,
    origin: Origin,
) -> pl.DataFrame:
    """Return, per target day, the ratio of national load to the regions' sum known at the origin.

    Args:
        settings: The country settings.
        regional: The regional rows, complete grid.
        national: The national table.
        origin: The origin.

    Returns:
        The `regional_scale.parquet` layout for this origin.
    """
    regions_sum = (
        regional.group_by("time")
        .agg(total=pl.col("consumption_mw").sum(), n=pl.col("consumption_mw").count())
        .filter(pl.col("n") == len(settings.regional_series))
        .select("time", "total")
    )
    first = min(bounds(series=regional["time"])[0], bounds(series=national["time"])[0])
    last = max(bounds(series=regional["time"])[1], bounds(series=national["time"])[1])
    aligned = (
        hourly_grid(first=first, last=last)
        .join(regions_sum, on="time", how="left")
        .join(
            national.filter(~pl.col("actual_filled")).select("time", "actual_mw"),
            on="time",
            how="left",
        )
    )
    actual = aligned["actual_mw"].fill_null(np.nan).to_numpy()
    total = aligned["total"].fill_null(np.nan).to_numpy()
    both = ~np.isnan(actual) & ~np.isnan(total)
    sum_actual = np.concatenate([[0.0], np.cumsum(np.where(both, actual, 0.0))])
    sum_total = np.concatenate([[0.0], np.cumsum(np.where(both, total, 0.0))])
    count = np.concatenate([[0], np.cumsum(both)])
    window = settings.lookback_days * 24
    days = sorted(set(regional["local_date"].to_list()))
    cutoffs = [measured_cutoff(settings=settings, target_day=day, origin=origin) for day in days]
    ends = np.array([(cutoff - first) // timedelta(hours=1) for cutoff in cutoffs])
    ends = np.clip(ends, 0, len(actual))
    starts = np.clip(ends - window, 0, len(actual))
    n_hours = count[ends] - count[starts]
    ratio = (sum_actual[ends] - sum_actual[starts]) / np.maximum(
        sum_total[ends] - sum_total[starts], 1.0
    )
    enough = n_hours >= settings.min_lookback_values * 24
    # The newest hour before each end at which both series exist: the window's last hour used.
    newest_used = np.maximum.accumulate(np.where(both, np.arange(len(actual)), -1))
    last_used = np.where(ends > 0, newest_used[np.maximum(ends - 1, 0)], -1)
    used = enough & (last_used >= starts)
    return pl.DataFrame(
        {
            "local_date": days,
            "origin": origin.name,
            "scale": np.where(enough, ratio, np.nan),
            "window_start": [cutoff - timedelta(hours=window) for cutoff in cutoffs],
            "window_end": [
                first + timedelta(hours=int(last) + 1) if ok else None
                for last, ok in zip(last_used, used, strict=True)
            ],
            "n_hours": n_hours,
        },
        schema_overrides={"window_start": pl.Datetime("us"), "window_end": pl.Datetime("us")},
    ).with_columns(pl.col("scale").fill_nan(None))


# ---------------------------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------------------------


def build_calendar(
    *, settings: CountrySettings, paths: SourcePaths, first: date, last: date
) -> pl.DataFrame:
    """Build the daily calendar of every series.

    Args:
        settings: The country settings.
        paths: The input folders.
        first: The first local date.
        last: The last local date.

    Returns:
        The `calendar_daily.parquet` layout.
    """
    dates = pl.date_range(first, last, interval="1d", eager=True).to_list()
    days = settings.adapters.day_calendar(dates)
    places = settings.adapters.communes(paths).with_columns(
        zone=pl.col("area_code").map_elements(settings.adapters.area_zone, return_dtype=pl.String)
    )
    places = pl.concat([places, places.with_columns(series_id=pl.lit(settings.national_series_id))])
    zone_share = (
        places.filter(pl.col("zone").is_not_null())
        .group_by("series_id", "zone")
        .agg(pl.col("population").sum())
        .with_columns(share=pl.col("population") / pl.col("population").sum().over("series_id"))
        .select("series_id", "zone", "share")
    )
    school = (
        settings.adapters.school_holidays(paths)
        .join(zone_share, on="zone", how="inner")
        .group_by("series_id", "local_date")
        .agg(school_holiday_share=(pl.col("share") * pl.col("on_holiday").cast(pl.Float64)).sum())
    )
    hours = (
        hourly_grid(
            first=local_day_bounds(settings=settings, day=first)[0],
            last=local_day_bounds(settings=settings, day=last)[1] - timedelta(hours=1),
        )
        .with_columns(**local_columns(settings=settings, time=pl.col("time")))
        .group_by("local_date")
        .agg(hours_in_day=pl.len().cast(pl.Int8))
    )
    calendar = (
        days.join(pl.DataFrame({"series_id": list(settings.series_ids)}), how="cross")
        .join(school, on=["series_id", "local_date"], how="left")
        .join(hours, on="local_date", how="left")
        .with_columns(
            clock_change_day=pl.col("hours_in_day") != 24,
            lockdown=in_lockdown(settings=settings, dates=pl.col("local_date")),
        )
    )
    return _add_tariff(settings=settings, paths=paths, calendar=calendar).sort(
        "series_id", "local_date"
    )


def _add_tariff(
    *, settings: CountrySettings, paths: SourcePaths, calendar: pl.DataFrame
) -> pl.DataFrame:
    """Add the tariff colour of the day before, the red days left, and when both were fixed.

    The colour of day D - 1 is fixed at `tariff_announcement_local` on day D - 2, local time. The
    red days left are counted over the target day's season, up to and including day D - 1.
    `tariff_known_at` is the announcement time of the colour row actually read, so it is null
    where no colour was read.

    Args:
        settings: The country settings.
        paths: The input folders.
        calendar: The calendar frame with `local_date`.

    Returns:
        The frame with `tariff_colour_previous_day`, `tariff_red_days_left`, and
        `tariff_known_at`; null where the country has no tariff or the colour is unknown.
    """
    if (
        settings.adapters.tariff_days is None
        or settings.tariff_red_days_per_season is None
        or settings.tariff_announcement_local is None
    ):
        return calendar.with_columns(
            tariff_colour_previous_day=pl.lit(None, dtype=pl.Int8),
            tariff_red_days_left=pl.lit(None, dtype=pl.Int16),
            tariff_known_at=pl.lit(None, dtype=pl.Datetime("us")),
        )
    red_code = 2
    colours = settings.adapters.tariff_days(paths).sort("local_date")
    season_start = pl.date(
        pl.when(pl.col("local_date").dt.month() >= 9)
        .then(pl.col("local_date").dt.year())
        .otherwise(pl.col("local_date").dt.year() - 1),
        9,
        1,
    )
    reds = colours.with_columns(
        season_start=season_start,
        red=(pl.col("colour") == red_code).cast(pl.Int16),
    ).with_columns(reds_through=pl.col("red").cum_sum().over("season_start"))
    previous = (
        calendar.select("local_date")
        .unique()
        .with_columns(
            previous_day=pl.col("local_date") - pl.duration(days=1),
            season_start=season_start,
        )
    )
    previous = (
        previous.join(
            reds.select(
                pl.col("local_date").alias("previous_day"),
                colour_day=pl.col("local_date"),
                tariff_colour_previous_day="colour",
                previous_season="season_start",
                reds_through="reds_through",
            ),
            on="previous_day",
            how="left",
        )
        .with_columns(
            tariff_red_days_left=(
                settings.tariff_red_days_per_season
                - pl.when(pl.col("previous_season") == pl.col("season_start"))
                .then(pl.col("reds_through"))
                .otherwise(0)
            ).cast(pl.Int16),
            announced_local=(pl.col("colour_day") - pl.duration(days=1)).cast(pl.Datetime("us"))
            + pl.lit(settings.tariff_announcement_local),
        )
        .with_columns(
            tariff_red_days_left=pl.when(pl.col("tariff_colour_previous_day").is_not_null()).then(
                pl.col("tariff_red_days_left")
            ),
            tariff_known_at=pl.col("announced_local")
            .dt.replace_time_zone(settings.time_zone, ambiguous="earliest")
            .dt.convert_time_zone("UTC")
            .dt.replace_time_zone(None),
        )
        .select(
            "local_date", "tariff_colour_previous_day", "tariff_red_days_left", "tariff_known_at"
        )
    )
    return calendar.join(previous, on="local_date", how="left")


# ---------------------------------------------------------------------------------------------
# ENS reduction
# ---------------------------------------------------------------------------------------------


def _reduce_run_job(job: tuple[Path, CountrySettings, np.ndarray, pl.DataFrame]) -> pl.DataFrame:
    """Unpack one job for the process pool."""
    store, settings, matrix, centres = job
    return reduce_run(store=store, settings=settings, matrix=matrix, centres=centres)


def build_ens_hourly(
    *,
    settings: CountrySettings,
    paths: SourcePaths,
    weights: pl.DataFrame,
    out_dir: Path,
    workers: int,
) -> None:
    """Reduce every ENS run, one year of runs at a time, writing `ens_hourly/<year>.parquet`.

    A year whose file already holds exactly the runs on disk is skipped.

    Args:
        settings: The country settings.
        paths: The input folders.
        weights: The `cell_weights.parquet` layout.
        out_dir: The `ens_hourly` folder.
        workers: Processes in the pool.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stores = ens_stores(paths=paths)
    with xr.open_zarr(stores[-1], consolidated=False, chunks=None) as dataset:
        shape = (dataset.sizes["latitude"], dataset.sizes["longitude"])
    matrix = weight_matrix(settings=settings, weights=weights, shape=shape)
    centres = series_centres(settings=settings, weights=weights)
    years = sorted({store_init(store=store).year for store in stores})
    for year in years:
        year_stores = [store for store in stores if store_init(store=store).year == year]
        path = out_dir / f"{year}.parquet"
        wanted = {store_init(store=store) for store in year_stores}
        if path.exists():
            held = set(pl.read_parquet(path, columns=["init_time"])["init_time"].unique())
            if held == wanted:
                print(f"ENS {year}: {len(wanted)} runs already reduced; skipped.", flush=True)
                continue
        started = clock.monotonic()
        jobs = [(store, settings, matrix, centres) for store in year_stores]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            frames = list(pool.map(_reduce_run_job, jobs))
        frame = pl.concat(frames).sort("init_time", "series_id", "valid_time")
        temporary = path.with_suffix(".partial")
        frame.write_parquet(temporary)
        temporary.replace(path)
        print(
            f"ENS {year}: {len(year_stores)} runs, {frame.height} rows, "
            f"{clock.monotonic() - started:.0f} s.",
            flush=True,
        )


def read_ens_hourly(*, folder: Path, columns: list[str] | None = None) -> pl.LazyFrame:
    """Scan every `ens_hourly/<year>.parquet` file lazily.

    Args:
        folder: The `ens_hourly` folder.
        columns: Columns to keep, or None for all.

    Returns:
        The lazy scan.
    """
    scan = pl.scan_parquet(sorted(folder.glob("*.parquet")))
    return scan.select(columns) if columns else scan


# ---------------------------------------------------------------------------------------------
# Weather tables
# ---------------------------------------------------------------------------------------------


def target_rows(
    *, settings: CountrySettings, origin: Origin, days: list[date], inits: list[datetime]
) -> pl.DataFrame:
    """Return one row per series and hour of each target day, with the origin and the ENS run.

    Args:
        settings: The country settings.
        origin: The origin.
        days: The target local dates.
        inits: The ENS runs on disk, sorted.

    Returns:
        Columns `series_id`, `time`, the local columns, `utc_hour`, `origin_time`,
        `measured_cutoff`, and `ens_init_time` (null where no permitted run is on disk).
    """
    per_day = pl.DataFrame(
        {
            "local_date": days,
            "origin_time": [origin_time(target_day=day, origin=origin) for day in days],
            "measured_cutoff": [
                measured_cutoff(settings=settings, target_day=day, origin=origin) for day in days
            ],
            "ens_init_time": [
                choose_init(
                    available=inits, permitted=permitted_init(target_day=day, origin=origin)
                )
                for day in days
            ],
        },
        schema_overrides={
            "origin_time": pl.Datetime("us"),
            "measured_cutoff": pl.Datetime("us"),
            "ens_init_time": pl.Datetime("us"),
        },
    )
    first = local_day_bounds(settings=settings, day=min(days))[0]
    last = local_day_bounds(settings=settings, day=max(days))[1] - timedelta(hours=1)
    hours = (
        hourly_grid(first=first, last=last)
        .with_columns(**local_columns(settings=settings, time=pl.col("time")))
        .with_columns(utc_hour=pl.col("time").dt.hour().cast(pl.Int8))
        .join(per_day, on="local_date", how="inner")
    )
    return hours.join(pl.DataFrame({"series_id": list(settings.series_ids)}), how="cross")


def ens_station_differences(
    *,
    settings: CountrySettings,
    origin: Origin,
    ens: pl.LazyFrame,
    stations: pl.DataFrame,
    inits: list[datetime],
    days: list[date],
) -> pl.DataFrame:
    """Return the daily ENS-minus-station difference per series, UTC hour, and corrected variable.

    The ENS of each day comes from that day's own permitted run, as a forecast for that day would
    have read it.

    Args:
        settings: The country settings.
        origin: The origin.
        ens: The hourly ENS scan.
        stations: The `stations_hourly.parquet` layout.
        inits: The ENS runs on disk, sorted.
        days: The local dates whose differences are wanted.

    Returns:
        Columns `series_id`, `local_date`, `utc_hour`, `diff_<variable>` per corrected variable,
        and `diff_end` (the end of the newest hour with a difference, null where none).
    """
    rows = target_rows(settings=settings, origin=origin, days=days, inits=inits)
    wanted = [f"{variable}_mean" for variable in settings.ens_corrected]
    joined = (
        rows.lazy()
        .join(
            ens.select("init_time", "valid_time", "series_id", *wanted),
            left_on=["ens_init_time", "time", "series_id"],
            right_on=["init_time", "valid_time", "series_id"],
            how="left",
        )
        .join(stations.lazy(), on=["series_id", "time"], how="left")
        .select(
            "series_id",
            "local_date",
            "utc_hour",
            "time",
            *[
                (pl.col(f"{variable}_mean") - pl.col(station)).alias(f"diff_{variable}")
                for variable, station in settings.ens_corrected.items()
            ],
        )
        .collect()
    )
    read = pl.any_horizontal(
        pl.col(f"diff_{variable}").is_not_null() for variable in settings.ens_corrected
    )
    return joined.group_by("series_id", "local_date", "utc_hour").agg(
        *[pl.col(f"diff_{variable}").mean() for variable in settings.ens_corrected],
        diff_end=(pl.col("time") + pl.duration(hours=1)).filter(read).max(),
    )


def ens_corrections(*, settings: CountrySettings, differences: pl.DataFrame) -> pl.DataFrame:
    """Return the trailing mean of the differences for every target day, series, and UTC hour.

    The window holds the `lookback_days` local days ending `lookback_gap_days` before the target.

    Args:
        settings: The country settings.
        differences: The output of `ens_station_differences`.

    Returns:
        Columns `series_id`, `local_date`, `utc_hour`, `correction_<variable>`,
        `correction_n_<variable>`, and `correction_window_end` (the end of the newest station
        and ENS hour the window read, null where it read none).
    """
    first, last = bounds(series=differences["local_date"])
    grid = (
        pl.DataFrame({"local_date": pl.date_range(first, last, interval="1d", eager=True)})
        .join(pl.DataFrame({"series_id": list(settings.series_ids)}), how="cross")
        .join(pl.DataFrame({"utc_hour": pl.Series(range(24), dtype=pl.Int8)}), how="cross")
        .join(differences, on=["series_id", "local_date", "utc_hour"], how="left")
        .sort("series_id", "utc_hour", "local_date")
    )
    offset = settings.lookback_days + settings.lookback_gap_days
    rolled = grid.rolling(
        index_column="local_date",
        period=f"{settings.lookback_days}d",
        offset=f"-{offset}d",
        closed="right",
        group_by=["series_id", "utc_hour"],
    ).agg(
        *[pl.col(f"diff_{v}").mean().alias(f"mean_{v}") for v in settings.ens_corrected],
        *[pl.col(f"diff_{v}").count().alias(f"correction_n_{v}") for v in settings.ens_corrected],
        correction_window_end=pl.col("diff_end").max(),
    )
    return rolled.with_columns(
        *[
            pl.when(pl.col(f"correction_n_{v}") >= settings.min_lookback_values)
            .then(pl.col(f"mean_{v}"))
            .otherwise(0.0)
            .alias(f"correction_{v}")
            for v in settings.ens_corrected
        ],
    ).drop([f"mean_{v}" for v in settings.ens_corrected])


def _station_summaries(
    *, settings: CountrySettings, stations: pl.DataFrame, per_day: pl.DataFrame
) -> pl.DataFrame:
    """Return, per series and target day, the station values known at the origin.

    Args:
        settings: The country settings.
        stations: The `stations_hourly.parquet` layout.
        per_day: Columns `local_date` and `measured_cutoff`.

    Returns:
        Columns `series_id`, `local_date`, `station_<column>_last` (the row ending at the cutoff),
        `station_<column>_mean_24h` (the 24 rows ending at the cutoff), and `station_window_end`
        (the end of the newest row read with a value, null where none).
    """
    day_rows = per_day.join(pl.DataFrame({"hours_back": range(1, 25)}), how="cross").with_columns(
        time=pl.col("measured_cutoff") - pl.duration(hours=pl.col("hours_back"))
    )
    joined = day_rows.join(
        pl.DataFrame({"series_id": list(settings.series_ids)}), how="cross"
    ).join(stations, on=["series_id", "time"], how="left")
    return joined.group_by("series_id", "local_date").agg(
        *[
            pl.col(column).filter(pl.col("hours_back") == 1).first().alias(f"station_{column}_last")
            for column in STATION_COLUMNS
        ],
        *[pl.col(column).mean().alias(f"station_{column}_mean_24h") for column in STATION_COLUMNS],
        station_window_end=(pl.col("time") + pl.duration(hours=1))
        .filter(pl.any_horizontal(pl.col(column).is_not_null() for column in STATION_COLUMNS))
        .max(),
    )


def series_values(
    *, settings: CountrySettings, national: pl.DataFrame, regional: pl.DataFrame
) -> pl.DataFrame:
    """Return every series' raw hourly value and whether it may serve as a measured lag.

    Args:
        settings: The country settings.
        national: The national table.
        regional: The regional table.

    Returns:
        Columns `series_id`, `time`, `value_mw` (ENTSO-E's load for the national series, the raw
        regional consumption otherwise; null where filled).
    """
    return pl.concat(
        [
            national.select(
                series_id=pl.lit(settings.national_series_id),
                time="time",
                value_mw=pl.when(~pl.col("actual_filled")).then(pl.col("actual_mw")),
            ),
            regional.select("series_id", "time", value_mw="consumption_mw"),
        ]
    )


def day_lags(
    *, settings: CountrySettings, values: pl.DataFrame, per_day: pl.DataFrame
) -> pl.DataFrame:
    """Return each series' newest raw value ending at or before the cutoff, within the fallback.

    Args:
        settings: The country settings.
        values: The output of `series_values`.
        per_day: Columns `local_date` and `measured_cutoff`.

    Returns:
        Columns `series_id`, `local_date`, `day_lag_raw_mw`, and `day_lag_end` (the end of the hour
        read).
    """
    candidates = per_day.join(
        pl.DataFrame({"hours_back": range(1, settings.lag_fallback_hours + 1)}), how="cross"
    ).with_columns(time=pl.col("measured_cutoff") - pl.duration(hours=pl.col("hours_back")))
    return (
        candidates.join(values, on="time", how="inner")
        .filter(pl.col("value_mw").is_not_null())
        .sort("series_id", "local_date", "hours_back")
        .group_by("series_id", "local_date", maintain_order=True)
        .first()
        .select(
            "series_id",
            "local_date",
            day_lag_raw_mw="value_mw",
            day_lag_end=pl.col("time") + pl.duration(hours=1),
        )
    )


def history_column_names(*, settings: CountrySettings) -> list[str]:
    """Return the names of the temperature-history columns, in the order they are built."""
    return [
        *[f"temperature_smoothed_{hours}h" for hours in settings.history_half_lives_hours],
        *[f"heating_degree_hours_{hours}h" for hours in settings.degree_hour_windows_hours],
        *[f"cooling_degree_hours_{hours}h" for hours in settings.degree_hour_windows_hours],
        "day_min_temperature",
        "day_max_temperature",
        "day_mean_temperature_change",
        f"short_wave_mean_{settings.short_wave_history_hours}h",
    ]


def _history_values(
    *,
    settings: CountrySettings,
    temp: np.ndarray,
    sun: np.ndarray,
    in_day: np.ndarray,
    before: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return every history column over one spliced window, shape (hours, series) each.

    Args:
        settings: The country settings.
        temp: The hourly temperature path.
        sun: The hourly short-wave path.
        in_day: Which hours lie on the target local day.
        before: Which hours lie on the local day before.

    Returns:
        History column name mapped to its values.
    """
    columns: dict[str, np.ndarray] = {}
    for hours in settings.history_half_lives_hours:
        alpha = 1.0 - 0.5 ** (1.0 / hours)
        smoothed = lfilter([alpha], [1.0, alpha - 1.0], temp, axis=0, zi=(1 - alpha) * temp[:1])[0]
        columns[f"temperature_smoothed_{hours}h"] = smoothed
    for prefix, excess in (
        ("heating", np.clip(settings.heating_threshold_c - temp, 0.0, None)),
        ("cooling", np.clip(temp - settings.cooling_threshold_c, 0.0, None)),
    ):
        total = np.vstack([np.zeros((1, temp.shape[1])), np.cumsum(excess, axis=0)])
        for hours in settings.degree_hour_windows_hours:
            trailing = np.full_like(temp, np.nan)
            trailing[hours:] = total[hours:-1] - total[: -hours - 1]
            columns[f"{prefix}_degree_hours_{hours}h"] = trailing
    sun_total = np.vstack([np.zeros((1, temp.shape[1])), np.cumsum(sun, axis=0)])
    width = settings.short_wave_history_hours
    sun_mean = np.full_like(sun, np.nan)
    sun_mean[width:] = (sun_total[width:-1] - sun_total[: -width - 1]) / width
    day_temp = temp[in_day]
    columns["day_min_temperature"] = np.broadcast_to(day_temp.min(axis=0), temp.shape)
    columns["day_max_temperature"] = np.broadcast_to(day_temp.max(axis=0), temp.shape)
    columns["day_mean_temperature_change"] = np.broadcast_to(
        day_temp.mean(axis=0) - temp[before].mean(axis=0), temp.shape
    )
    columns[f"short_wave_mean_{width}h"] = sun_mean
    return columns


def _history_provenance(
    *, source: np.ndarray, times: np.ndarray, run: datetime
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return, per series, the first hour read, the newest run read, and the last older-run hour.

    Args:
        source: The run each value of the window was read from, shape (hours, series); NaT where
            nothing was read.
        times: The window's hours.
        run: The target day's run `R`.

    Returns:
        Three arrays of shape (series,): the first hour read, the newest run read, and the last
        hour read from a run older than `R` (NaT where none).
    """
    window_times = times.astype("datetime64[us]")
    read = ~np.isnat(source)
    from_older = read & (source < np.datetime64(run, "us"))
    n_series = source.shape[1]
    first_read = np.array(
        [window_times[read[:, k]].min() for k in range(n_series)], dtype="datetime64[us]"
    )
    newest_init = np.array(
        [source[read[:, k], k].max() for k in range(n_series)], dtype="datetime64[us]"
    )
    last_earlier = np.array(
        [
            window_times[from_older[:, k]].max()
            if from_older[:, k].any()
            else np.datetime64("NaT", "us")
            for k in range(n_series)
        ],
        dtype="datetime64[us]",
    )
    return first_read, newest_init, last_earlier


def history_columns(
    *, settings: CountrySettings, ens: pl.LazyFrame, per_day: pl.DataFrame
) -> pl.DataFrame:
    """Return the temperature-history columns of every series and target hour.

    The history of a target day whose permitted run is `R` is spliced from two parts. Before `R`,
    each hour takes the ENS mean of the newest run started at or before that hour, which is that
    day's own 00:00 UTC run (leads 0 to 23 h) and falls back to an older run's later leads when a
    run is missing. From `R` onwards, each hour takes run `R`. Every run read is therefore at or
    before `R`. The exponential smoothing starts `history_warm_up_days` before `R` on the first
    hour's value. A day whose spliced history misses an hour gets nulls in every history column.

    For a target hour `t` (the hour starting at `t`): `temperature_smoothed_<h>h` is the smoothed
    temperature through hour `t`, with half-life `h` hours; `heating_degree_hours_<w>h` and
    `cooling_degree_hours_<w>h` sum the degrees below `heating_threshold_c` and above
    `cooling_threshold_c` over the `w` hours before `t`; `day_min_temperature` and
    `day_max_temperature` are the extremes of the hourly temperature over the target local day;
    `day_mean_temperature_change` is the target day's mean minus the day before's; and
    `short_wave_mean_<w>h` is the short-wave mean over the `w` hours before `t`.

    Args:
        settings: The country settings.
        ens: The hourly ENS scan.
        per_day: Columns `local_date` and `ens_init_time` (null where no run is on disk).

    Returns:
        Columns `series_id`, `time`, the history columns, and three provenance columns taken
        from the values read for each series: `history_first_time` (the first hour read),
        `history_newest_init` (the newest run read), and `history_last_earlier_time` (the last
        hour read from a run older than `R`).
    """
    temperature = f"{settings.history_variable}_mean"
    short_wave = f"{settings.history_short_wave_variable}_mean"
    series = list(settings.series_ids)
    hourly = (
        ens.select("init_time", "valid_time", "series_id", temperature, short_wave)
        .collect()
        .with_columns(series_index=pl.col("series_id").replace_strict(series, range(len(series))))
    )
    days = per_day.drop_nulls("ens_init_time").sort("local_date")
    if days.is_empty() or hourly.is_empty():
        return pl.DataFrame()
    warm_up = timedelta(days=settings.history_warm_up_days)
    runs: list[datetime] = days["ens_init_time"].to_list()
    stored: list[datetime] = sorted(hourly["init_time"].unique().to_list())
    first = min(stored[0], min(runs) - warm_up)
    last = stored[-1] + timedelta(hours=settings.ens_max_lead_hours - 1)
    axis = hourly_grid(first=first, last=last).with_columns(
        **local_columns(settings=settings, time=pl.col("time"))
    )
    n_hours, n_series = axis.height, len(series)
    position = ((pl.col("valid_time") - pl.lit(first)).dt.total_hours()).alias("position")
    # The newest run at or before each hour (`ens` only holds valid times at or after the run).
    newest = (
        hourly.sort("init_time")
        .group_by("series_index", "valid_time")
        .agg(pl.all().last())
        .with_columns(position)
    )
    earlier = {name: np.full((n_hours, n_series), np.nan) for name in (temperature, short_wave)}
    earlier_init = np.full((n_hours, n_series), np.datetime64("NaT", "us"))
    for name, array in earlier.items():
        array[newest["position"].to_numpy(), newest["series_index"].to_numpy()] = newest[
            name
        ].to_numpy()
    earlier_init[newest["position"].to_numpy(), newest["series_index"].to_numpy()] = newest[
        "init_time"
    ].to_numpy()
    by_run = {
        key[0]: frame.with_columns(position)
        for key, frame in hourly.partition_by("init_time", as_dict=True).items()
    }
    local_dates = axis["local_date"].to_numpy()
    times = axis["time"].to_numpy()
    frames: list[pl.DataFrame] = []
    skipped = 0
    for target_day, run in days.select("local_date", "ens_init_time").iter_rows():
        run_rows = by_run[run]
        start = int((run - warm_up - first).total_seconds() // 3600)
        run_start = int((run - first).total_seconds() // 3600)
        end = int(bounds(series=run_rows["position"])[1]) + 1
        values = {name: array[start:end].copy() for name, array in earlier.items()}
        run_index = (run_rows["position"].to_numpy() - start, run_rows["series_index"].to_numpy())
        for name, array in values.items():
            array[run_start - start :] = np.nan
            array[run_index] = run_rows[name].to_numpy()
        # The run each value of the window was read from.
        source = earlier_init[start:end].copy()
        source[run_start - start :] = np.datetime64("NaT", "us")
        source[run_index] = np.datetime64(run, "us")
        temp, sun = values[temperature], values[short_wave]
        window_dates = local_dates[start:end]
        in_day = window_dates == np.datetime64(target_day)
        before = window_dates == np.datetime64(target_day - timedelta(days=1))
        if np.isnan(temp).any() or np.isnan(sun).any() or not in_day.any():
            skipped += 1
            continue
        columns = _history_values(
            settings=settings, temp=temp, sun=sun, in_day=in_day, before=before
        )
        first_read, newest_init, last_earlier = _history_provenance(
            source=source, times=times[start:end], run=run
        )
        n_day = int(in_day.sum())
        frames.append(
            pl.DataFrame(
                {
                    "series_id": np.tile(np.array(series), int(in_day.sum())),
                    "time": np.repeat(times[start:end][in_day], n_series),
                    **{
                        name: columns[name][in_day].ravel()
                        for name in history_column_names(settings=settings)
                    },
                    "history_first_time": np.tile(first_read, n_day),
                    "history_newest_init": np.tile(newest_init, n_day),
                    "history_last_earlier_time": np.tile(last_earlier, n_day),
                }
            )
        )
    print(f"History: {len(frames)} days built, {skipped} skipped for a missing hour.", flush=True)
    return pl.concat(frames) if frames else pl.DataFrame()


def build_weather(
    *,
    settings: CountrySettings,
    origin: Origin,
    tables: Path,
    first_day: date | None,
) -> None:
    """Build `ens_correction_<origin>.parquet` and `weather_<origin>/<year>.parquet`.

    Args:
        settings: The country settings.
        origin: The origin.
        tables: The tables folder, which holds the inputs built before.
        first_day: The first target day, or None for the first day with a permitted run.
    """
    ens = read_ens_hourly(folder=tables / "ens_hourly")
    inits = sorted(ens.select("init_time").unique().collect()["init_time"].to_list())
    stations = pl.read_parquet(tables / "stations_hourly.parquet")
    national = pl.read_parquet(tables / "national_hourly.parquet")
    regional = pl.read_parquet(tables / "regional_hourly.parquet")
    scales = pl.read_parquet(tables / "regional_scale.parquet").filter(
        pl.col("origin") == origin.name
    )
    calendar = pl.read_parquet(tables / "calendar_daily.parquet")
    earliest = inits[0].date() + timedelta(days=origin.ens_run_days_before)
    last_day = min(
        inits[-1].date() + timedelta(days=origin.ens_run_days_before),
        bounds(series=national["local_date"])[1],
    )
    start = max(earliest, first_day) if first_day else earliest
    all_days = pl.date_range(
        start - timedelta(days=settings.lookback_days + settings.lookback_gap_days),
        last_day,
        interval="1d",
        eager=True,
    ).to_list()
    differences = ens_station_differences(
        settings=settings, origin=origin, ens=ens, stations=stations, inits=inits, days=all_days
    )
    corrections = ens_corrections(settings=settings, differences=differences)
    corrections.write_parquet(tables / f"ens_correction_{origin.name}.parquet")
    values = series_values(settings=settings, national=national, regional=regional)
    out_dir = tables / f"weather_{origin.name}"
    out_dir.mkdir(exist_ok=True)
    for year in range(start.year, last_day.year + 1):
        days = [
            day
            for day in pl.date_range(start, last_day, interval="1d", eager=True).to_list()
            if day.year == year
        ]
        if not days:
            continue
        frame = _weather_year(
            settings=settings,
            origin=origin,
            days=days,
            inits=inits,
            ens=ens,
            stations=stations,
            corrections=corrections,
            values=values,
            scales=scales,
            national=national,
            calendar=calendar,
        )
        frame.write_parquet(out_dir / f"{year}.parquet")
        missing = frame.filter(pl.col("temperature_2m_mean").is_null())
        print(
            f"Weather {origin.name} {year}: {frame.height} rows, {len(days)} days, "
            f"{missing.height} rows without ENS (on {missing['local_date'].n_unique()} days).",
            flush=True,
        )


def _weather_year(
    *,
    settings: CountrySettings,
    origin: Origin,
    days: list[date],
    inits: list[datetime],
    ens: pl.LazyFrame,
    stations: pl.DataFrame,
    corrections: pl.DataFrame,
    values: pl.DataFrame,
    scales: pl.DataFrame,
    national: pl.DataFrame,
    calendar: pl.DataFrame,
) -> pl.DataFrame:
    """Assemble one year of the weather table of one origin; the arguments are the built tables.

    Args:
        settings: The country settings.
        origin: The origin.
        days: The target days of the year.
        inits: The ENS runs on disk.
        ens: The hourly ENS scan.
        stations: The station table.
        corrections: The ENS corrections of this origin.
        values: The output of `series_values`.
        scales: The regional ratios of this origin.
        national: The national table.
        calendar: The calendar table.

    Returns:
        The rows of the year, sorted by series and time.
    """
    rows = target_rows(settings=settings, origin=origin, days=days, inits=inits)
    first_init = rows["ens_init_time"].drop_nulls().min()
    last_init = rows["ens_init_time"].drop_nulls().max()
    ens_year = (
        ens.filter(pl.col("init_time").is_between(first_init, last_init))
        .rename({"init_time": "ens_init_time", "valid_time": "time"})
        .collect()
    )
    per_day = rows.select("local_date", "measured_cutoff").unique()
    history = history_columns(
        settings=settings, ens=ens, per_day=rows.select("local_date", "ens_init_time").unique()
    )
    rows = (
        rows.join(ens_year, on=["ens_init_time", "time", "series_id"], how="left")
        .rename({"lead_hours": "ens_lead_hours"})
        .join(corrections, on=["series_id", "local_date", "utc_hour"], how="left")
        .with_columns(
            *[
                (pl.col(f"{v}_mean") - pl.col(f"correction_{v}")).alias(f"{v}_mean_corrected")
                for v in settings.ens_corrected
            ]
        )
        .join(
            _station_summaries(settings=settings, stations=stations, per_day=per_day),
            on=["series_id", "local_date"],
            how="left",
        )
        .join(
            day_lags(settings=settings, values=values, per_day=per_day),
            on=["series_id", "local_date"],
            how="left",
        )
        .join(
            scales.select("local_date", rescale_factor="scale", rescale_window_end="window_end"),
            on="local_date",
            how="left",
        )
        .with_columns(
            rescale_factor=pl.when(pl.col("series_id") == settings.national_series_id)
            .then(1.0)
            .otherwise(pl.col("rescale_factor")),
            rescale_window_end=pl.when(pl.col("series_id") != settings.national_series_id).then(
                pl.col("rescale_window_end")
            ),
        )
        .join(
            by_local_hour_days_later(
                settings=settings, source=values, days=DAYS_PER_WEEK, by=["series_id"]
            ).select(
                "series_id",
                "local_date",
                "local_hour",
                week_lag_raw_mw="value_mw",
                week_lag_end=pl.col("lag_time") + pl.duration(hours=1),
            ),
            on=["series_id", "local_date", "local_hour"],
            how="left",
        )
        .join(values.rename({"value_mw": "target_raw_mw"}), on=["series_id", "time"], how="left")
        .join(national.select("time", "actual_filled", "scored"), on="time", how="left")
        .with_columns(
            target_mw=pl.col("target_raw_mw") * pl.col("rescale_factor"),
            day_lag_mw=pl.col("day_lag_raw_mw") * pl.col("rescale_factor"),
            week_lag_mw=pl.col("week_lag_raw_mw") * pl.col("rescale_factor"),
            national_scored=pl.col("scored"),
        )
        .drop("scored")
        .join(calendar, on=["series_id", "local_date"], how="left")
    )
    if history.is_empty():
        history = pl.DataFrame(
            schema={"series_id": pl.String, "time": pl.Datetime("us")}
            | dict.fromkeys(history_column_names(settings=settings), pl.Float64)
            | dict.fromkeys(
                ("history_first_time", "history_newest_init", "history_last_earlier_time"),
                pl.Datetime("us"),
            )
        )
    rows = rows.join(history, on=["series_id", "time"], how="left")
    return rows.sort("series_id", "time")


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def main() -> None:
    """Build the tables named by `--part`, in dependency order."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--part", choices=[*TABLES, "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--first-target-day",
        type=date.fromisoformat,
        default=None,
        help="the first target day of the weather tables (default: the first the ENS allows)",
    )
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, marker="code_review", smoke=args.smoke, smoke_dir=args.smoke_dir
    )
    tables = tables_dir(root=root)
    paths = source_paths(settings=settings, source_study_dir=args.source_study_dir)
    parts = TABLES if args.part == "all" else (args.part,)
    started = clock.monotonic()
    if "weights" in parts:
        build_cell_weights(settings=settings, paths=paths).write_parquet(
            tables / "cell_weights.parquet"
        )
    if "stations" in parts:
        population = (
            settings.adapters.communes(paths)
            .group_by("series_id")
            .agg(pl.col("population").sum())
            .with_columns(share=pl.col("population") / pl.col("population").sum())
        )
        build_stations(
            settings=settings,
            paths=paths,
            population=dict(population.select("series_id", "share").iter_rows()),
        ).write_parquet(tables / "stations_hourly.parquet")
    if "national" in parts:
        stations = pl.read_parquet(tables / "stations_hourly.parquet")
        build_national(settings=settings, paths=paths, stations=stations).write_parquet(
            tables / "national_hourly.parquet"
        )
    if "regional" in parts:
        national = pl.read_parquet(tables / "national_hourly.parquet")
        regional, scales = build_regional(settings=settings, paths=paths, national=national)
        regional.write_parquet(tables / "regional_hourly.parquet")
        scales.write_parquet(tables / "regional_scale.parquet")
    if "calendar" in parts:
        regional_days = pl.read_parquet(tables / "regional_hourly.parquet", columns=["local_date"])
        build_calendar(
            settings=settings,
            paths=paths,
            first=bounds(series=regional_days["local_date"])[0],
            last=bounds(series=regional_days["local_date"])[1] + timedelta(days=1),
        ).write_parquet(tables / "calendar_daily.parquet")
    if "ens" in parts:
        build_ens_hourly(
            settings=settings,
            paths=paths,
            weights=pl.read_parquet(tables / "cell_weights.parquet"),
            out_dir=tables / "ens_hourly",
            workers=args.workers,
        )
    if "weather" in parts:
        for origin in settings.origins:
            build_weather(
                settings=settings, origin=origin, tables=tables, first_day=args.first_target_day
            )
    if "lookahead" in parts:
        from e00778_lookahead import check_origin

        for origin in settings.origins:
            check_origin(settings=settings, tables=tables, origin_name=origin.name)
    print(f"Tables done in {clock.monotonic() - started:.0f} s, under {tables}.", flush=True)


if __name__ == "__main__":
    main()
