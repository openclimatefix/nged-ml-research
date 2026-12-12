"""Experiment 781: build each fold's training, held-out, and test rows from stored forecasts.

A row is one hour of one French calendar day. Its inputs are experiment 779's stored K1 forecast of
that hour for France and for each of the 12 regions (11 quantiles each, in MW, on ENTSO-E's basis),
read from the chain of K1 whose test month is the row's own month, so no stored forecast saw its own
month. Beside them sit the hour of the French day (24 one-hot columns), the day type (5 one-hot
columns, `e00781_settings.DAY_TYPES`), and the national population-weighted ENS mean 2 m
temperature of the 00:00 UTC run of two days before (experiment 778's `weather_08utc` table, the
column K1 itself reads). The target is ENTSO-E's actual load for France.

For a fold whose test month starts on day `D`:

- the training rows are every stored month from `source_first_month` to the month before the test
  month, keeping the hours whose actual load is known and not filled, outside every lockdown, with
  a temperature, and whose target day is at least `embargo_days` (3) before `D`;
- one week in `held_week_period` (12), by experiment 779's `held_week`, is held out for early
  stopping, so every hour of a held week is held together;
- the test rows are the stored forecasts of the test month itself, with the actual load removed, so
  no code path that fits a network can read the test month's actuals.

A smoke run never reads the test month's stored forecasts, so its fold has no test rows.

Each fold standardises its inputs and its target on its own training rows (`fit_scales`): every
forecast column and the temperature by its training mean and standard deviation, and the target by
the training mean and standard deviation of France's actual load, as K1 does.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00778_gate import month_bounds
from e00778_settings import CountrySettings
from e00779_gate import chain_dir
from e00779_score import QUANTILE_COLUMNS
from e00779_world import before_sealed, held_week, month_start
from e00781_gate import input_tables
from e00781_settings import DAY_TYPES, HOURS_PER_DAY, SumArm, SumSettings

MEDIAN_COLUMN: Final[str] = "q50"
TEMPERATURE: Final[str] = "ens_temperature_c"
"""The national population-weighted ENS mean 2 m temperature, renamed from `temperature_2m_mean`."""
HOUR_COLUMNS: Final[tuple[str, ...]] = tuple(f"hour_{hour:02d}" for hour in range(HOURS_PER_DAY))
DAY_TYPE_COLUMNS: Final[tuple[str, ...]] = tuple(f"day_{name}" for name in DAY_TYPES)
SATURDAY: Final[int] = 6
SUNDAY: Final[int] = 7


def forecast_column(*, series: str, quantile: str) -> str:
    """Return the name of one stored quantile column of one series, such as `FR__q50`.

    Args:
        series: The series id, such as `FR` or `11`.
        quantile: The quantile column, such as `q50`.

    Returns:
        The column name.
    """
    return f"{series}__{quantile}"


@dataclass(frozen=True)
class Layout:
    """The input columns of one arm, in the order the network reads them.

    Attributes:
        forecasts: The stored quantile columns: France's 11, then each region's 11 if the arm
            reads the regions.
        scaled: The columns standardised by their training mean and standard deviation: the
            forecasts and the temperature.
        one_hot: The hour and day-type columns, read as 0 or 1.
    """

    forecasts: tuple[str, ...]
    scaled: tuple[str, ...]
    one_hot: tuple[str, ...]

    @property
    def columns(self) -> tuple[str, ...]:
        """Return every input column, scaled first."""
        return (*self.scaled, *self.one_hot)


def layout_for(*, country: CountrySettings, arm: SumArm) -> Layout:
    """Return the input layout of an arm.

    Args:
        country: The country settings, which name the national series and the regions.
        arm: The arm.

    Returns:
        The layout.
    """
    series = [country.national_series_id]
    if arm.regions:
        series += list(country.regional_series)
    forecasts = tuple(
        forecast_column(series=name, quantile=quantile)
        for name in series
        for quantile in QUANTILE_COLUMNS
    )
    return Layout(
        forecasts=forecasts,
        scaled=(*forecasts, TEMPERATURE),
        one_hot=(*HOUR_COLUMNS, *DAY_TYPE_COLUMNS),
    )


def regional_medians(*, country: CountrySettings) -> list[str]:
    """Return the median columns of the 12 regions, which the scaled sum adds up."""
    return [
        forecast_column(series=name, quantile=MEDIAN_COLUMN) for name in country.regional_series
    ]


# ---------------------------------------------------------------------------------------------
# Reading experiment 779's stored forecasts
# ---------------------------------------------------------------------------------------------


def stored_month(
    *, country: CountrySettings, folder: Path, arm: str, month: str, seed: int
) -> pl.DataFrame:
    """Return one experiment 779 chain's test forecasts of every series, one row per hour.

    Args:
        country: The country settings.
        folder: The chain's folder.
        arm: The experiment 779 arm the chain must belong to.
        month: The chain's test month.
        seed: The chain's seed.

    Returns:
        Columns `time` (naive UTC), `source_month`, `source_seed`, `source_train_last_day` (the
        newest held-out day of the chain's last training step, a day the chain trained around),
        and `forecast_column(series, quantile)` for every series and quantile, in MW.

    Raises:
        FileNotFoundError: If the chain has not finished.
        ValueError: If the chain is a smoke run or another arm, month, or seed, or its test rows
            leave the month, miss a series, or differ in hours between series.
    """
    if not (folder / "done.json").is_file():
        msg = f"experiment 779 chain {folder} has not finished"
        raise FileNotFoundError(msg)
    summary = json.loads((folder / "summary.json").read_text())
    expected = {"arm": arm, "month": month, "seed": seed, "smoke": False}
    found = {key: summary.get(key) for key in expected}
    if found != expected or summary.get("max_epochs") is not None:
        msg = f"experiment 779 chain {folder} is {found}, not {expected} with no epoch cap"
        raise ValueError(msg)
    frame = pl.read_parquet(
        folder / "predictions.parquet",
        columns=["series_id", "time", "local_date", "row_kind", *QUANTILE_COLUMNS],
    )
    train_last_day = frame.filter(pl.col("row_kind") == "val")["local_date"].max()
    test = frame.filter(pl.col("row_kind") == "test")
    first, last = month_bounds(month=month)
    outside = test.filter(~pl.col("local_date").is_between(first, last)).height
    if outside:
        msg = f"experiment 779 chain {folder} has {outside} test rows outside {month}"
        raise ValueError(msg)
    pieces = []
    for series in country.series_ids:
        part = test.filter(pl.col("series_id") == series).select(
            "time",
            **{
                forecast_column(series=series, quantile=quantile): pl.col(quantile)
                for quantile in QUANTILE_COLUMNS
            },
        )
        if part.is_empty() or part["time"].n_unique() != part.height:
            msg = f"experiment 779 chain {folder} has no or duplicate test rows for {series}"
            raise ValueError(msg)
        pieces.append(part)
    wide = pieces[0]
    for part in pieces[1:]:
        if part.height != wide.height:
            msg = f"experiment 779 chain {folder}: the series cover different hours"
            raise ValueError(msg)
        wide = wide.join(part, on="time", how="inner")
    if wide.height != pieces[0].height:
        msg = f"experiment 779 chain {folder}: the series cover different hours"
        raise ValueError(msg)
    return wide.with_columns(
        source_month=pl.lit(month),
        source_seed=pl.lit(seed),
        source_train_last_day=pl.lit(train_last_day, dtype=pl.Date),
    ).sort("time")


def stored_forecasts(
    *, settings: SumSettings, source_root: Path, months: list[str], seed: int
) -> pl.DataFrame:
    """Return the stored test forecasts of several months of one seed of experiment 779.

    Args:
        settings: The run settings, which name the experiment 779 arm.
        source_root: Experiment 779's data folder.
        months: The test months to read.
        seed: The seed.

    Returns:
        `stored_month`'s columns, the months stacked.
    """
    return pl.concat(
        [
            stored_month(
                country=settings.base.country,
                folder=chain_dir(root=source_root, arm=settings.source_arm, month=month, seed=seed),
                arm=settings.source_arm,
                month=month,
                seed=seed,
            )
            for month in months
        ]
    )


# ---------------------------------------------------------------------------------------------
# The actual load, the calendar, and the temperature
# ---------------------------------------------------------------------------------------------


def context_rows(*, settings: SumSettings, sealed: bool = False) -> pl.DataFrame:
    """Return every national hour's actual load, calendar, and ENS temperature.

    Args:
        settings: The run settings.
        sealed: Whether to read the sealed months too.

    Returns:
        Columns `time` (naive UTC), `local_date`, `local_hour`, `actual_mw`, `actual_filled`,
        `lockdown`, `public_holiday`, `bridge_day`, `ens_temperature_c`, `ens_init_time`, and
        `origin_time`, one row per hour of experiment 778's national table.
    """
    country = settings.base.country
    origin = country.origins[0].name
    tables = input_tables(settings=settings)
    keep = before_sealed(country=country, sealed=sealed)
    national = (
        pl.scan_parquet(tables / "national_hourly.parquet")
        .filter(keep)
        .select("time", "local_date", "local_hour", "actual_mw", "actual_filled", "lockdown")
        .collect()
    )
    calendar = (
        pl.scan_parquet(tables / "calendar_daily.parquet")
        .filter(pl.col("series_id") == country.national_series_id)
        .select("local_date", "public_holiday", "bridge_day")
        .collect()
    )
    weather = (
        pl.scan_parquet(sorted((tables / f"weather_{origin}").glob("*.parquet")))
        .filter(keep & (pl.col("series_id") == country.national_series_id))
        .select(
            "time",
            "ens_init_time",
            "origin_time",
            **{TEMPERATURE: pl.col("temperature_2m_mean").cast(pl.Float64)},
        )
        .collect()
    )
    return join_context(national=national, calendar=calendar, weather=weather)


def join_context(
    *, national: pl.DataFrame, calendar: pl.DataFrame, weather: pl.DataFrame
) -> pl.DataFrame:
    """Join the calendar by day and the weather by hour onto the national hours.

    Args:
        national: One row per hour, with `time` and `local_date`.
        calendar: One row per `local_date`.
        weather: One row per `time`.

    Returns:
        The national hours with the calendar and weather columns, sorted by `time`.

    Raises:
        ValueError: If `time` repeats in the national hours or after the joins.
    """
    if national.get_column("time").is_duplicated().any():
        msg = "the national hours repeat a time"
        raise ValueError(msg)
    joined = (
        national.join(calendar, on="local_date", how="left", validate="m:1")
        .join(weather, on="time", how="left", validate="1:1")
        .sort("time")
    )
    if joined.get_column("time").is_duplicated().any() or joined.height != national.height:
        msg = "the context join repeated an hour"
        raise ValueError(msg)
    return joined


def with_calendar_features(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the 24 hour columns and the 5 day-type columns, each 0.0 or 1.0.

    Args:
        frame: Rows with `local_hour`, `local_date`, `public_holiday`, and `bridge_day`.

    Returns:
        The frame with `HOUR_COLUMNS` and `DAY_TYPE_COLUMNS`.
    """
    weekday = pl.col("local_date").dt.weekday()
    holiday = pl.col("public_holiday").fill_null(value=False)
    bridge = pl.col("bridge_day").fill_null(value=False) & ~holiday
    ordinary = ~holiday & ~bridge
    day_types = {
        "day_weekday": ordinary & (weekday < SATURDAY),
        "day_saturday": ordinary & (weekday == SATURDAY),
        "day_sunday": ordinary & (weekday == SUNDAY),
        "day_public_holiday": holiday,
        "day_bridge_day": bridge,
    }
    return frame.with_columns(
        **{
            column: (pl.col("local_hour") == hour).cast(pl.Float64)
            for hour, column in enumerate(HOUR_COLUMNS)
        },
        **{column: expression.cast(pl.Float64) for column, expression in day_types.items()},
    )


# ---------------------------------------------------------------------------------------------
# One fold's rows
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldRows:
    """One fold's rows.

    Attributes:
        month: The fold's test month.
        train: The training rows, with `actual_mw`.
        held: The held-out weeks, with `actual_mw`, for early stopping.
        test: The test month's rows, without `actual_mw` or `actual_filled`; empty in a smoke run.
    """

    month: str
    train: pl.DataFrame
    held: pl.DataFrame
    test: pl.DataFrame


def fold_rows(
    *, settings: SumSettings, forecasts: pl.DataFrame, context: pl.DataFrame, month: str
) -> FoldRows:
    """Split the stored forecasts into one fold's training, held-out, and test rows.

    Args:
        settings: The run settings.
        forecasts: The output of `stored_forecasts`, which may hold the test month or not.
        context: The output of `context_rows`.
        month: The fold's test month.

    Returns:
        The rows, each with the calendar features.

    Raises:
        ValueError: If the training rows cover fewer than `min_training_months` stored months, or
            a stored test hour has no national row.
    """
    country = settings.base.country
    start = month_start(month=month)
    sources = settings.source_months(month=month)
    joined = with_calendar_features(
        frame=forecasts.join(context, on="time", how="left", maintain_order="left")
    )
    lockdown = pl.col("lockdown").fill_null(value=False)
    age = (pl.lit(start) - pl.col("local_date")).dt.total_days()
    usable = (
        pl.col("source_month").is_in(sources)
        & pl.col("actual_mw").is_not_null()
        & ~pl.col("actual_filled").fill_null(value=False)
        & ~lockdown
        & (age >= country.embargo_days)
        & pl.col(TEMPERATURE).is_not_null()
    )
    pool = joined.filter(usable).with_columns(held=held_week(dates=pl.col("local_date")))
    covered = pool["source_month"].n_unique()
    if covered < settings.min_training_months:
        msg = (
            f"fold {month} trains on {covered} stored months, fewer than "
            f"{settings.min_training_months}"
        )
        raise ValueError(msg)
    test = joined.filter(pl.col("source_month") == month).drop("actual_mw", "actual_filled")
    unmatched = test["local_date"].null_count()
    if unmatched:
        msg = f"fold {month}: {unmatched} stored test hours have no national row"
        raise ValueError(msg)
    return FoldRows(
        month=month,
        train=pool.filter(~pl.col("held")).drop("held"),
        held=pool.filter(pl.col("held")).drop("held"),
        test=test,
    )


# ---------------------------------------------------------------------------------------------
# Scales and arrays
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scales:
    """One fold's standardisation, fitted on its training rows.

    Attributes:
        target_mean_mw: The mean of France's actual load over the training rows.
        target_std_mw: Its standard deviation.
        feature_mean: Each scaled input column's training mean.
        feature_std: Each scaled input column's training standard deviation.
    """

    target_mean_mw: float
    target_std_mw: float
    feature_mean: dict[str, float]
    feature_std: dict[str, float]


def fit_scales(*, train: pl.DataFrame, layout: Layout) -> Scales:
    """Fit the target's and each scaled input's mean and standard deviation on the training rows.

    Args:
        train: The training rows.
        layout: The arm's layout.

    Returns:
        The scales; a standard deviation of zero is replaced by 1.

    Raises:
        ValueError: If there are fewer than two training rows.
    """
    if train.height < 2:  # a standard deviation needs two rows
        msg = f"{train.height} training rows cannot be standardised"
        raise ValueError(msg)
    stats = train.select(
        target_mean=pl.col("actual_mw").mean(),
        target_std=pl.col("actual_mw").std(),
        **{f"mean__{column}": pl.col(column).mean() for column in layout.scaled},
        **{f"std__{column}": pl.col(column).std() for column in layout.scaled},
    ).row(0, named=True)

    def positive(value: float) -> float:
        return float(value) if value and value > 0 else 1.0

    return Scales(
        target_mean_mw=float(stats["target_mean"]),
        target_std_mw=positive(stats["target_std"]),
        feature_mean={column: float(stats[f"mean__{column}"]) for column in layout.scaled},
        feature_std={column: positive(stats[f"std__{column}"]) for column in layout.scaled},
    )


def input_matrix(*, frame: pl.DataFrame, layout: Layout, scales: Scales) -> np.ndarray:
    """Return the standardised input matrix of some rows, float32, columns in `layout.columns`.

    Args:
        frame: Rows with every layout column.
        layout: The arm's layout.
        scales: The fold's scales.

    Returns:
        An array (rows, columns).

    Raises:
        ValueError: If an input is null or not finite.
    """
    matrix = frame.select(
        *[
            (pl.col(column) - scales.feature_mean[column]) / scales.feature_std[column]
            for column in layout.scaled
        ],
        *[pl.col(column) for column in layout.one_hot],
    ).to_numpy()
    if not np.isfinite(matrix).all():
        msg = "an input of the summation network is null or not finite"
        raise ValueError(msg)
    return matrix.astype(np.float32)


def target_vector(*, frame: pl.DataFrame, scales: Scales) -> np.ndarray:
    """Return the standardised target of some rows, float32."""
    values = (frame["actual_mw"].to_numpy() - scales.target_mean_mw) / scales.target_std_mw
    return values.astype(np.float32)
