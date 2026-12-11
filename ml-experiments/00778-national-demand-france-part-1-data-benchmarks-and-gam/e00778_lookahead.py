"""Experiment 778: check, row by row, that no weather-table row reads data from after its origin.

Experiments 779 to 781 import `check_frame` and run it on their own input rows. Every check takes
the origin from the settings, so a new origin needs no change here. For each row, with origin `O`,
measured cutoff `C = O - measured_lag_hours`, and permitted ENS run `R`:

- the ENS run is at or before `R`, it was published (`ens_publication_delay_hours` after its
  initialisation time) by `O`, and the row's lead is its valid time minus the run;
- the ENS values equal the hourly ENS table's values for that run and hour;
- the ENS correction window, the station summaries, the day lag, the week lag, and the regional
  rescaling window all end at or before `C`;
- the Tempo colour of the day before was fixed at or before `O`;
- the temperature-history columns read no run newer than `R`, start `history_warm_up_days` before
  the row's run, and read the older runs only before the row's run starts;
- the target hour lies on its local day, and `O` falls before that day starts.

Every provenance column is taken from the rows a value actually read, not from the rule that chose
them, and every check fails where a value was read but its provenance column is null.
`check_gam_frame` applies the same kind of rules to the GAM's scored rows, and also checks that the
training rows end by the cutoff and by the embargo and that each scored hour's temperature equals
the hourly ENS table minus the correction. `check_benchmark_frame` checks the debiased RTE
forecast, the last-week forecast, and the climatology's training rows.

Run on the workstation, after `e00778_tables.py`:

```bash
.venv/bin/python ml-experiments/<this folder>/e00778_lookahead.py [--smoke]
```

The script prints one example row of each origin, every provenance column beside its limit, and
exits non-zero on the first failure.
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl
from e00778_gate import add_common_arguments, gate_or_smoke
from e00778_settings import SETTINGS_BY_NAME, CountrySettings, Origin
from e00778_tables import STATION_COLUMNS, history_column_names, measured_cutoff, origin_time

ENS_CHECKED: Final[tuple[str, ...]] = (
    "temperature_2m_mean",
    "downward_short_wave_radiation_flux_surface_mean",
    "t925_minus_t2m_spread",
)
"""ENS columns compared with the hourly ENS table; one instantaneous, one window, one derived."""

TEMPERATURE_TOLERANCE_C: Final[float] = 1e-9
"""The largest difference, in degrees Celsius, between the GAM's forecast temperature and the
hourly ENS table minus the correction."""

LookaheadRule = tuple[str, str, str]
"""A provenance column, the comparison, and the limit column it must respect."""


class LookaheadError(AssertionError):
    """A row reads data from after its origin."""


def rules() -> list[LookaheadRule]:
    """Return every (column, comparison, limit) rule; `provenance_pairs` catches a null."""
    return [
        ("ens_init_time", "<=", "permitted_init"),
        ("ens_available_at", "<=", "origin_time"),
        ("permitted_init", "<", "origin_time"),
        ("correction_window_end", "<=", "measured_cutoff"),
        ("station_window_end", "<=", "measured_cutoff"),
        ("day_lag_end", "<=", "measured_cutoff"),
        ("week_lag_end", "<=", "measured_cutoff"),
        ("rescale_window_end", "<=", "measured_cutoff"),
        ("measured_cutoff", "<", "origin_time"),
        ("tariff_known_at", "<=", "origin_time"),
        ("history_newest_init", "<=", "ens_init_time"),
        ("history_last_earlier_time", "<", "ens_init_time"),
        ("history_warm_up_start", "<=", "history_first_time"),
        ("origin_time", "<", "day_start"),
        ("day_start", "<=", "time"),
        ("time", "<", "day_end"),
    ]


def gam_rules() -> list[LookaheadRule]:
    """Return the rules of the GAM's scored rows; every provenance column must be non-null."""
    return [
        ("ens_init_time", "<=", "permitted_init"),
        ("ens_available_at", "<=", "origin_time"),
        ("load1d_end", "<=", "measured_cutoff"),
        ("load1w_end", "<=", "measured_cutoff"),
        ("station_newest_end", "<=", "measured_cutoff"),
        ("correction_window_end", "<=", "measured_cutoff"),
        ("smoother_start_end", "<=", "measured_cutoff"),
        ("train_features_end", "<=", "measured_cutoff"),
        ("train_features_end", "<=", "training_end_limit"),
        ("filter_row_end", "<=", "measured_cutoff"),
        ("filter_features_end", "<=", "measured_cutoff"),
        ("measured_cutoff", "<", "origin_time"),
        ("origin_time", "<", "day_start"),
        ("day_start", "<=", "time"),
        ("time", "<", "day_end"),
    ]


GAM_PROVENANCE: Final[tuple[str, ...]] = (
    "ens_init_time",
    "load1d_end",
    "load1w_end",
    "station_newest_end",
    "correction_window_end",
    "smoother_start_end",
    "train_features_end",
    "filter_row_end",
    "filter_features_end",
)
"""The GAM's provenance columns, each of which must be non-null on every scored row."""


def benchmark_rules() -> list[LookaheadRule]:
    """Return the rules of the benchmarks' rows; `check_benchmark_frame` catches a null."""
    return [
        ("rte_bias_window_end", "<=", "measured_cutoff"),
        ("last_week_end", "<=", "measured_cutoff"),
        ("train_features_end", "<=", "measured_cutoff"),
        ("train_features_end", "<=", "training_end_limit"),
        ("measured_cutoff", "<", "origin_time"),
        ("origin_time", "<", "day_start"),
        ("day_start", "<=", "time"),
        ("time", "<", "day_end"),
    ]


def _with_limits(*, settings: CountrySettings, origin: Origin, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the limit columns that the rows do not carry themselves.

    Args:
        settings: The country settings.
        origin: The origin.
        frame: Rows with `local_date` and `ens_init_time`.

    Returns:
        The rows with `permitted_init`, `ens_available_at`, `day_start`, `day_end`, and
        `history_warm_up_start`.
    """
    local_midnight = (
        pl.col("local_date")
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone(settings.time_zone, ambiguous="earliest")
    )
    return frame.with_columns(
        permitted_init=(pl.col("local_date") - pl.duration(days=origin.ens_run_days_before)).cast(
            pl.Datetime("us")
        ),
        day_start=local_midnight.dt.convert_time_zone("UTC").dt.replace_time_zone(None),
        day_end=local_midnight.dt.offset_by("1d")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None),
        history_warm_up_start=pl.col("ens_init_time")
        - pl.duration(days=settings.history_warm_up_days),
        ens_available_at=pl.col("ens_init_time")
        + pl.duration(hours=settings.ens_publication_delay_hours),
    )


def provenance_pairs(*, settings: CountrySettings) -> list[tuple[str, pl.Expr, str]]:
    """Return each weather-table provenance column with the condition under which it must be set.

    Args:
        settings: The country settings.

    Returns:
        (label, condition, provenance column): where the condition holds, the row read a value,
        so the provenance column must be non-null.
    """
    ens_values = pl.any_horizontal(pl.col(column).is_not_null() for column in ENS_CHECKED)
    corrected = pl.any_horizontal(
        pl.col(f"correction_n_{variable}") >= settings.min_lookback_values
        for variable in settings.ens_corrected
    )
    station = pl.any_horizontal(
        pl.col(f"station_{column}_{kind}").is_not_null()
        for column in STATION_COLUMNS
        for kind in ("last", "mean_24h")
    )
    history = pl.any_horizontal(
        pl.col(column).is_not_null() for column in history_column_names(settings=settings)
    )
    return [
        ("ENS values", ens_values, "ens_init_time"),
        ("ENS values", ens_values, "ens_lead_hours"),
        ("ENS correction", corrected, "correction_window_end"),
        ("station summaries", station, "station_window_end"),
        ("day lag", pl.col("day_lag_raw_mw").is_not_null(), "day_lag_end"),
        ("week lag", pl.col("week_lag_raw_mw").is_not_null(), "week_lag_end"),
        (
            "regional rescaling",
            (pl.col("series_id") != settings.national_series_id)
            & pl.col("rescale_factor").is_not_null(),
            "rescale_window_end",
        ),
        ("tariff colour", pl.col("tariff_colour_previous_day").is_not_null(), "tariff_known_at"),
        ("temperature history", history, "history_newest_init"),
        ("temperature history", history, "history_first_time"),
    ]


def _with_training_limit(*, settings: CountrySettings, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `training_end_limit`: the newest time a fold's training rows may have been known.

    A fold's training rows hold the local days up to `embargo_days` before the test month's first
    day, so the limit is the end of that local day. Each row's fold is the month of its
    `local_date`.

    Args:
        settings: The country settings.
        frame: Rows with `local_date`.

    Returns:
        The rows with `training_end_limit`.
    """
    return frame.with_columns(
        training_end_limit=(
            pl.col("local_date").dt.month_start() - pl.duration(days=settings.embargo_days - 1)
        )
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone(settings.time_zone, ambiguous="earliest")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )


def _with_origin(*, settings: CountrySettings, origin: Origin, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `origin_time` and `measured_cutoff` from each row's `local_date`.

    Args:
        settings: The country settings.
        origin: The origin.
        frame: Rows with `local_date`.

    Returns:
        The rows with the two columns.
    """
    days = frame["local_date"].unique().to_list()
    per_day = pl.DataFrame(
        {
            "local_date": days,
            "origin_time": [origin_time(target_day=day, origin=origin) for day in days],
            "measured_cutoff": [
                measured_cutoff(settings=settings, target_day=day, origin=origin) for day in days
            ],
        },
        schema_overrides={
            "local_date": pl.Date,
            "origin_time": pl.Datetime("us"),
            "measured_cutoff": pl.Datetime("us"),
        },
    )
    return frame.drop("origin_time", "measured_cutoff", strict=False).join(
        per_day, on="local_date", how="left"
    )


def _check_row(*, row: dict[str, object], checks: list[LookaheadRule]) -> None:
    """Assert every rule on one row.

    Args:
        row: One row as a dictionary.
        checks: The rules.

    Raises:
        LookaheadError: If a rule fails.
    """
    for column, comparison, limit in checks:
        value, bound = row[column], row[limit]
        if value is None or bound is None:
            continue
        if not isinstance(value, datetime) or not isinstance(bound, datetime):
            msg = f"{column} or {limit} is not a time: {value!r}, {bound!r}"
            raise LookaheadError(msg)
        passed = value <= bound if comparison == "<=" else value < bound
        if not passed:
            msg = (
                f"look-ahead: {column} = {value} is not {comparison} {limit} = {bound} "
                f"(series {row.get('series_id')}, time {row['time']})"
            )
            raise LookaheadError(msg)
    lead = row.get("ens_lead_hours")
    init, time = row["ens_init_time"], row["time"]
    if (
        isinstance(init, datetime)
        and isinstance(time, datetime)
        and lead is not None
        and time - init != timedelta(hours=int(str(lead)))
    ):
        msg = f"lead {lead} h differs from {time} minus {init}"
        raise LookaheadError(msg)


def check_frame(
    *,
    settings: CountrySettings,
    origin: Origin,
    frame: pl.DataFrame,
    ens: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Check every row of `frame` and return the rows with their limit columns.

    Args:
        settings: The country settings.
        origin: The origin the rows were built for.
        frame: Weather rows in the `weather_<origin>` layout (extra columns are ignored).
        ens: The hourly ENS rows to compare the ENS columns with, or None to skip the comparison.

    Returns:
        The rows with the limit columns added.

    Raises:
        LookaheadError: If a row read a value whose provenance column is null, a row fails a rule,
            or an ENS value differs from the hourly table.
    """
    for label, condition, column in provenance_pairs(settings=settings):
        unexplained = frame.filter(condition & pl.col(column).is_null()).height
        if unexplained:
            msg = f"{unexplained} rows at {origin.name} read the {label} with a null {column}"
            raise LookaheadError(msg)
    checked = _with_limits(settings=settings, origin=origin, frame=frame)
    checks = rules()
    for row in checked.iter_rows(named=True):
        _check_row(row=row, checks=checks)
    if ens is not None:
        joined = checked.select("series_id", "time", "ens_init_time", *ENS_CHECKED).join(
            ens.select("series_id", "valid_time", "init_time", *ENS_CHECKED),
            left_on=["series_id", "time", "ens_init_time"],
            right_on=["series_id", "valid_time", "init_time"],
            how="left",
            suffix="_table",
        )
        for column in ENS_CHECKED:
            differs = joined.filter(
                pl.col("ens_init_time").is_not_null()
                & ~(pl.col(column) == pl.col(f"{column}_table")).fill_null(value=False)
            )
            if differs.height:
                msg = f"{differs.height} rows' {column} differ from the hourly ENS table"
                raise LookaheadError(msg)
    return checked


def check_gam_frame(
    *,
    settings: CountrySettings,
    origin: Origin,
    frame: pl.DataFrame,
    ens: pl.DataFrame | None = None,
    corrections: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Check every scored row of the GAM at one origin, and return it with its limit columns.

    Args:
        settings: The country settings.
        origin: The origin.
        frame: Rows with `time`, `local_date`, `temp`, and every column of `GAM_PROVENANCE`.
        ens: The national hourly ENS rows (`init_time`, `valid_time`, and
            `<history_variable>_mean`) to compare `temp` with, or None to skip the comparison.
        corrections: The origin's `ens_correction_<origin>` table, needed with `ens`.

    Returns:
        The rows with the limit columns added.

    Raises:
        LookaheadError: If a provenance value is null, a row fails a rule, or a scored hour's
            temperature differs from the hourly ENS table minus the correction.
    """
    nulls = {
        column: frame[column].null_count()
        for column in GAM_PROVENANCE
        if frame[column].null_count()
    }
    if nulls:
        msg = f"GAM rows at {origin.name} have null provenance values: {nulls}"
        raise LookaheadError(msg)
    checked = _with_limits(
        settings=settings,
        origin=origin,
        frame=_with_training_limit(
            settings=settings, frame=_with_origin(settings=settings, origin=origin, frame=frame)
        ),
    )
    checks = gam_rules()
    for row in checked.iter_rows(named=True):
        _check_row(row=row, checks=checks)
    if ens is not None:
        if corrections is None:
            msg = "the ENS comparison needs the corrections table"
            raise ValueError(msg)
        _check_gam_temperature(settings=settings, frame=checked, ens=ens, corrections=corrections)
    return checked


def _check_gam_temperature(
    *,
    settings: CountrySettings,
    frame: pl.DataFrame,
    ens: pl.DataFrame,
    corrections: pl.DataFrame,
) -> None:
    """Check that each forecast hour's `temp` is the row's ENS run minus the day's correction.

    Args:
        settings: The country settings.
        frame: GAM rows with `time`, `local_date`, `measured_cutoff`, `ens_init_time`, and `temp`.
        ens: The national hourly ENS rows.
        corrections: The origin's correction table.

    Raises:
        LookaheadError: If a forecast hour's temperature differs or has no ENS row.
    """
    variable = settings.history_variable
    expected = (
        frame.filter(pl.col("time") >= pl.col("measured_cutoff"))
        .select("time", "local_date", "ens_init_time", "temp")
        .join(
            ens.filter(pl.col("series_id") == settings.national_series_id).select(
                "init_time", "valid_time", f"{variable}_mean"
            ),
            left_on=["ens_init_time", "time"],
            right_on=["init_time", "valid_time"],
            how="left",
        )
        .join(
            corrections.filter(pl.col("series_id") == settings.national_series_id).select(
                "local_date", "utc_hour", correction=f"correction_{variable}"
            ),
            left_on=["local_date", pl.col("time").dt.hour().cast(pl.Int8)],
            right_on=["local_date", "utc_hour"],
            how="left",
        )
        .with_columns(expected=pl.col(f"{variable}_mean") - pl.col("correction").fill_null(0.0))
    )
    differs = expected.filter(
        ~((pl.col("temp") - pl.col("expected")).abs() <= TEMPERATURE_TOLERANCE_C).fill_null(
            value=False
        )
    )
    if differs.height:
        msg = (
            f"{differs.height} of {expected.height} GAM forecast hours' temperatures differ from "
            "the hourly ENS table minus the correction"
        )
        raise LookaheadError(msg)


def check_benchmark_frame(
    *, settings: CountrySettings, origin: Origin, frame: pl.DataFrame
) -> pl.DataFrame:
    """Check the debiased RTE, last-week, and climatology forecasts of every row at one origin.

    Args:
        settings: The country settings.
        origin: The origin.
        frame: Rows with `time`, `local_date`, `rte_bias_n`, `rte_bias_window_end`, `last_week`,
            `last_week_end`, `climatology`, and `train_features_end`.

    Returns:
        The rows with the limit columns added.

    Raises:
        LookaheadError: If a forecast that read data has a null provenance value, or a row fails a
            rule.
    """
    unexplained = frame.filter(
        (
            (pl.col("rte_bias_n") >= settings.min_lookback_values)
            & pl.col("rte_bias_window_end").is_null()
        )
        | (pl.col("last_week").is_not_null() & pl.col("last_week_end").is_null())
        | (pl.col("climatology").is_not_null() & pl.col("train_features_end").is_null())
    )
    if unexplained.height:
        msg = f"{unexplained.height} benchmark rows at {origin.name} read data with no provenance"
        raise LookaheadError(msg)
    checked = _with_limits(
        settings=settings,
        origin=origin,
        frame=_with_training_limit(
            settings=settings, frame=_with_origin(settings=settings, origin=origin, frame=frame)
        ).with_columns(ens_init_time=pl.lit(None, dtype=pl.Datetime("us"))),
    )
    checks = benchmark_rules()
    for row in checked.iter_rows(named=True):
        _check_row(row=row, checks=checks)
    return checked


def print_example(*, settings: CountrySettings, checked: pl.DataFrame) -> None:
    """Print one national row with full history, every provenance column beside its limit.

    Args:
        settings: The country settings.
        checked: The output of `check_frame`.
    """
    candidates = checked.filter(
        (pl.col("series_id") == settings.national_series_id)
        & pl.col("history_newest_init").is_not_null()
        & (pl.col("local_hour") == settings.evening_peak_local_hour)
    )
    if candidates.is_empty():
        print("No national row with a full history to show.", flush=True)
        return
    row = candidates.row(0, named=True)
    print(f"Example row: series {row['series_id']}, target hour {row['time']} UTC", flush=True)
    for column, comparison, limit in rules():
        print(f"  {column:28} {row[column]!s:22} {comparison:2} {limit:24} {row[limit]}")
    for column in (
        "ens_lead_hours",
        "temperature_2m_mean",
        "temperature_2m_mean_corrected",
        "temperature_smoothed_36h",
        "heating_degree_hours_24h",
        "day_lag_mw",
        "week_lag_mw",
        "target_mw",
    ):
        print(f"  {column:28} {row[column]}")


def check_origin(*, settings: CountrySettings, tables: Path, origin_name: str) -> None:
    """Check every year of one origin's weather table and print an example row.

    Args:
        settings: The country settings.
        tables: The tables folder.
        origin_name: The origin's name.
    """
    origin = next(origin for origin in settings.origins if origin.name == origin_name)
    ens = pl.read_parquet(sorted((tables / "ens_hourly").glob("*.parquet")))
    rows = 0
    last: pl.DataFrame | None = None
    for path in sorted((tables / f"weather_{origin.name}").glob("*.parquet")):
        frame = pl.read_parquet(path)
        last = check_frame(settings=settings, origin=origin, frame=frame, ens=ens)
        rows += frame.height
    print(f"Look-ahead {origin.name}: {rows} rows pass every rule.", flush=True)
    if last is not None:
        print_example(settings=settings, checked=last)


def main() -> None:
    """Check both origins' weather tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, marker="code_review", smoke=args.smoke, smoke_dir=args.smoke_dir
    )
    for origin in settings.origins:
        check_origin(settings=settings, tables=root / "tables", origin_name=origin.name)


if __name__ == "__main__":
    main()
