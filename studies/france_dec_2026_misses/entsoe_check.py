"""Compare RTE's own day-ahead forecasts with settled output, from ENTSO-E's Transparency Platform.

Run after `analyse.py`: `uv run python studies/france_dec_2026_misses/entsoe_check.py`.

The four CSV files are exports of the Transparency Platform for the French bidding zone, 1 January
to 10 December 2026, saved by hand under the study's `inputs/entsoe/` folder: the day-ahead total
load forecast with actual total load (15-minute steps), and the day-ahead, intraday, and actual
generation of solar, onshore wind, and offshore wind (hourly steps). Every timestamp is UTC and is
the start of the interval. Sign convention, as in `analyse.py`: solar and wind error is forecast
minus actual (positive: the forecast promised more than arrived), and demand error is actual minus
forecast (positive: demand exceeded the forecast).

Writes `report_entsoe.md`, `entsoe_hourly.parquet`, `entsoe_daily.parquet`, and
`entsoe_event_table.csv` under the study's data folder.
"""

import functools
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from fetch_data import INPUTS_DIR, STUDY_DIR

ENTSOE_DIR: Final[Path] = INPUTS_DIR / "entsoe"
EVENT_DAYS: Final[tuple[date, ...]] = (date(2026, 12, 7), date(2026, 12, 8))
LAST_NORMAL_DAY: Final[date] = date(2026, 12, 6)
WINTER_MONTHS: Final[tuple[int, ...]] = (1, 2, 11, 12)
"""Months of 2026 that are winter and complete or nearly complete: January, February, November, and
the first days of December."""
MIDDAY: Final[tuple[int, int]] = (10, 14)
GW: Final[float] = 1000.0
QUARTERS_PER_HOUR: Final[int] = 4
SECONDS_COLONS: Final[int] = 2
"""A label with seconds has two colons."""


def _start(*, column: str) -> pl.Expr:
    """Parse the start of a `dd/mm/yyyy HH:MM[:SS] - ...` interval label."""
    return (
        pl.col(column)
        .str.split(" - ")
        .list.get(0)
        .str.to_datetime("%d/%m/%Y %H:%M:%S", strict=False)
        .fill_null(
            pl.col(column)
            .str.split(" - ")
            .list.get(0)
            .str.to_datetime("%d/%m/%Y %H:%M", strict=False)
        )
    )


def utc_times(*, frame: pl.DataFrame, path: Path) -> tuple[pl.Series, timedelta]:
    """Return the UTC start of every row of an ENTSO-E file, and the file's cadence.

    A file whose first column is `MTU (UTC)` is parsed from its labels. A file labelled `MTU
    (CET/CEST)` is local time and repeats the fall-back hour with identical labels, so its labels
    are not parsed. The first interval's UTC start is the `yyyymmddHHMM` stamp in the file name, and
    the rows are consecutive intervals of the cadence that the first label gives.

    Args:
        frame: The file's rows, read with every column as a string.
        path: The file, named `..._<start>-<end>.csv`.

    Returns:
        One UTC `Datetime` per row, and the interval length.
    """
    column = frame.columns[0]
    if "UTC" in column:
        times = frame.select(_start(column=column).alias("time"))["time"]
        return times, times[1] - times[0]
    start_text, end_text = frame[column][0].split(" - ")
    fmt = "%d/%m/%Y %H:%M:%S" if start_text.count(":") == SECONDS_COLONS else "%d/%m/%Y %H:%M"
    step = datetime.strptime(end_text, fmt) - datetime.strptime(start_text, fmt)  # noqa: DTZ007
    stamp = re.search(r"_(\d{12})-", path.name)
    if stamp is None:
        raise ValueError(f"No start stamp in the name of {path.name}")
    origin = datetime.strptime(stamp.group(1), "%Y%m%d%H%M")  # noqa: DTZ007
    end = re.search(r"-(\d{12})\.csv$", path.name)
    if end is None or origin + step * frame.height != datetime.strptime(end.group(1), "%Y%m%d%H%M"):  # noqa: DTZ007
        raise ValueError(f"{path.name}: {frame.height} rows do not fill the file's stamp range")
    times = pl.Series(
        "time", [origin + step * i for i in range(frame.height)], dtype=pl.Datetime("us")
    )
    return times, step


def read_generation(*, kind: str) -> pl.DataFrame:
    """Read every file of one generation kind as hourly gigawatts (day-ahead, intraday, actual)."""
    pieces = []
    for path in sorted(ENTSOE_DIR.glob(f"GUI_WIND_SOLAR_GENERATION_FORECAST_{kind}_*.csv")):
        frame = pl.read_csv(path, infer_schema_length=0)
        times, _ = utc_times(frame=frame, path=path)
        pieces.append(
            frame.select(
                times.alias("time"),
                *[
                    (pl.col(source).cast(pl.Float64, strict=False) / GW).alias(f"{name}_gw")
                    for source, name in (
                        ("Day-ahead (MW)", "da"),
                        ("Intraday (MW)", "id"),
                        ("Actual (MW)", "actual"),
                    )
                ],
            )
        )
    if not pieces:
        raise FileNotFoundError(f"No {kind} generation file in {ENTSOE_DIR}")
    return (
        pl.concat(pieces).unique(subset=["time"], keep="first", maintain_order=False).sort("time")
    )


def read_load() -> pl.DataFrame:
    """Read the load file as hourly gigawatts, averaging the four quarter-hours of each hour."""
    path = next(ENTSOE_DIR.glob("GUI_TOTAL_LOAD_DAYAHEAD_2026*.csv"))  # the 2026 file, labelled UTC
    frame = pl.read_csv(path, infer_schema_length=0)
    quarter = frame.select(
        _start(column="MTU (UTC)").alias("time"),
        pl.col("Actual Total Load (MW)").cast(pl.Float64, strict=False).alias("actual"),
        pl.col("Day-ahead Total Load Forecast (MW)").cast(pl.Float64, strict=False).alias("da"),
    ).drop_nulls()
    return (
        quarter.group_by(pl.col("time").dt.truncate("1h"))
        .agg(
            (pl.col("actual").mean() / GW).alias("actual_gw"),
            (pl.col("da").mean() / GW).alias("da_gw"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") == QUARTERS_PER_HOUR)
        .drop("n")
        .sort("time")
    )


def hourly_table() -> pl.DataFrame:
    """Join solar, wind (onshore plus offshore), and demand into one hourly table of errors."""
    solar = read_generation(kind="SOLAR")
    onshore = read_generation(kind="ONSHORE")
    offshore = read_generation(kind="OFFSHORE")
    wind = (
        onshore.join(offshore, on="time", suffix="_off")
        .with_columns(
            da_gw=pl.col("da_gw") + pl.col("da_gw_off"),
            id_gw=pl.col("id_gw") + pl.col("id_gw_off"),
            actual_gw=pl.col("actual_gw") + pl.col("actual_gw_off"),
        )
        .select("time", "da_gw", "id_gw", "actual_gw")
    )
    load = read_load()
    return (
        solar.join(wind, on="time", suffix="_wind")
        .rename({"da_gw": "solar_da_gw", "id_gw": "solar_id_gw", "actual_gw": "solar_actual_gw"})
        .rename(
            {
                "da_gw_wind": "wind_da_gw",
                "id_gw_wind": "wind_id_gw",
                "actual_gw_wind": "wind_actual_gw",
            }
        )
        .join(
            load.rename({"actual_gw": "demand_actual_gw", "da_gw": "demand_da_gw"}),
            on="time",
            how="left",
        )
        .with_columns(
            solar_error_da_gw=pl.col("solar_da_gw") - pl.col("solar_actual_gw"),
            solar_error_id_gw=pl.col("solar_id_gw") - pl.col("solar_actual_gw"),
            wind_error_da_gw=pl.col("wind_da_gw") - pl.col("wind_actual_gw"),
            wind_error_id_gw=pl.col("wind_id_gw") - pl.col("wind_actual_gw"),
            demand_error_da_gw=pl.col("demand_actual_gw") - pl.col("demand_da_gw"),
            date=pl.col("time").dt.date(),
            hour=pl.col("time").dt.hour(),
        )
        .with_columns(
            total_da_gw=pl.col("solar_error_da_gw")
            + pl.col("wind_error_da_gw")
            + pl.col("demand_error_da_gw"),
        )
        .sort("time")
    )


def daily_summary(*, hourly: pl.DataFrame) -> pl.DataFrame:
    """Return one row per date with midday means, whole-day means, and worst hours of each error."""
    errors = [
        "solar_error_da_gw",
        "solar_error_id_gw",
        "wind_error_da_gw",
        "wind_error_id_gw",
        "demand_error_da_gw",
    ]
    aggregates: list[pl.Expr] = [pl.col("hour").n_unique().alias("n_hours")]
    for name in errors:
        aggregates += [
            pl.col(name).filter(pl.col("hour").is_between(*MIDDAY)).mean().alias(f"{name}_midday"),
            pl.col(name).mean().alias(f"{name}_day_mean"),
            pl.col(name).max().alias(f"{name}_max"),
        ]
    aggregates.append(pl.col("total_da_gw").max().alias("total_da_gw_max"))
    return (
        hourly.drop_nulls(["solar_actual_gw", "wind_actual_gw", "demand_actual_gw"])
        .group_by("date")
        .agg(aggregates)
        .sort("date")
    )


def rank(*, normal: np.ndarray, value: float) -> float:
    """Return the percentage of normal values at or below `value`."""
    return float(100.0 * np.mean(normal <= value))


# ---------------------------------------------------------------------------------------------
# Timestamp-shift check against eCO2mix
# ---------------------------------------------------------------------------------------------

LAG_RATIO: Final[float] = 0.8
"""A day is shifted only if its best lagged error is below this share of the unshifted error."""
MIN_WINDOW_DAYS: Final[int] = 3
"""A run of shifted days shorter than this is reported as isolated days, not as a window."""
MAX_GAP_DAYS: Final[int] = 3
"""Up to this many days between two shifted days of the same lag join the window."""
MIN_DAY_HOURS: Final[int] = 18
"""A day needs this many hours of both series to be classified."""


def day_lags(
    *,
    series: pl.DataFrame,
    reference: pl.DataFrame,
    use_changes: bool,
    lags: tuple[int, ...] = (-1, 0, 1),
) -> pl.DataFrame:
    """Find, for each UTC day, the lag at which an ENTSO-E series best matches a reference series.

    A lag of -1 means the series is stamped one hour late: its value at `t` is the value of
    `t - 1`, so moving its stamps by -1 hour matches the reference. Each day is scored by the mean
    absolute difference between the series moved by the lag and the reference. With `use_changes`,
    the scored quantity is the hour-to-hour change, which ignores a constant offset between two
    measurements of the same quantity. A day takes a non-zero lag only if that lag's error is below
    `LAG_RATIO` times the unshifted error.

    Args:
        series: Columns `time` (UTC hour start) and `value`.
        reference: Columns `time` and `value`, on the same labels, from eCO2mix.
        use_changes: Compare hourly changes instead of levels.
        lags: The lags to try, in hours.

    Returns:
        One row per classified day: `day`, `lag` (non-zero only if the best lag beats the unshifted
        error by `LAG_RATIO`), `best_lag` (the best lag without that margin), and the error at each
        tried lag (`mae_<lag>`).
    """
    errors = []
    for lag in lags:
        moved = series.select((pl.col("time") + pl.duration(hours=lag)).alias("time"), "value")
        joined = moved.join(reference, on="time", suffix="_ref").sort("time")
        if use_changes:
            joined = joined.with_columns(
                pl.col("value").diff().alias("value"), pl.col("value_ref").diff().alias("value_ref")
            )
        errors.append(
            joined.drop_nulls()
            .with_columns(
                day=pl.col("time").dt.date(), error=(pl.col("value") - pl.col("value_ref")).abs()
            )
            .group_by("day")
            .agg(pl.col("error").mean().alias(f"mae_{lag}"), pl.len().alias(f"n_{lag}"))
        )
    table = errors[0]
    for other in errors[1:]:
        table = table.join(other, on="day", how="inner")
    names = [f"mae_{lag}" for lag in lags]
    table = table.filter(pl.col(f"n_{lags[0]}") >= MIN_DAY_HOURS).sort("day")
    best = pl.concat_list([pl.col(name) for name in names]).list.arg_min()
    best_lag = best.replace_strict(dict(enumerate(lags)))
    best_mae = pl.concat_list([pl.col(name) for name in names]).list.min()
    return table.with_columns(
        lag=pl.when(best_mae < LAG_RATIO * pl.col("mae_0")).then(best_lag).otherwise(0),
        best_lag=pl.when(best_mae < pl.col("mae_0")).then(best_lag).otherwise(0),
    ).select("day", "lag", "best_lag", *names)


def lag_windows(*, lags_by_day: pl.DataFrame, name: str) -> pl.DataFrame:
    """Group consecutive shifted days into windows, and print the first and last day of each.

    Args:
        lags_by_day: The output of `day_lags`.
        name: The series' name, for the printout.

    Returns:
        One row per window of at least `MIN_WINDOW_DAYS` consecutive days with the same non-zero
        lag: `series`, `lag`, `first_day`, `last_day`, and `n_days`. The printout also counts the
        shifted days that sit outside a window.
    """
    # A day that fails the margin but lies within `MAX_GAP_DAYS` of shifted days on both sides, with
    # the same lag, belongs to the window (cloudy and calm days carry little evidence).
    ordered = lags_by_day.sort("day").with_columns(
        before=pl.col("lag").replace(0, None).forward_fill(limit=MAX_GAP_DAYS),
        after=pl.col("lag").replace(0, None).backward_fill(limit=MAX_GAP_DAYS),
    )
    ordered = ordered.with_columns(
        lag=pl.when(
            (pl.col("lag") == 0)
            & (pl.col("before") == pl.col("after"))
            & (pl.col("best_lag") == pl.col("before"))
        )
        .then(pl.col("before"))
        .otherwise(pl.col("lag"))
    )
    shifted = ordered.filter(pl.col("lag") != 0).sort("day")
    if shifted.height == 0:
        print(f"{name}: no shifted day among {lags_by_day.height} days.")
        return pl.DataFrame(
            schema={
                "series": pl.String,
                "lag": pl.Int64,
                "first_day": pl.Date,
                "last_day": pl.Date,
                "n_days": pl.UInt32,
            }
        )
    runs = shifted.with_columns(
        run=(
            (pl.col("day").diff().dt.total_days() > MAX_GAP_DAYS + 1)
            | (pl.col("lag") != pl.col("lag").shift(1))
        )
        .fill_null(True)
        .cum_sum()
    )
    grouped = runs.group_by("run").agg(
        pl.col("lag").first(),
        pl.col("day").min().alias("first_day"),
        pl.col("day").max().alias("last_day"),
        pl.len().alias("n_days"),
    )
    windows = grouped.filter(pl.col("n_days") >= MIN_WINDOW_DAYS).sort("first_day")
    isolated = int(grouped.filter(pl.col("n_days") < MIN_WINDOW_DAYS)["n_days"].sum())
    print(f"{name}: {lags_by_day.height} days classified; {isolated} isolated shifted days.")
    for row in windows.iter_rows(named=True):
        print(
            f"  shifted window: lag {row['lag']:+d} h (stamped {row['lag']} h late) from "
            f"{row['first_day']} to {row['last_day']} ({row['n_days']} days)"
        )
    if windows.height == 0:
        print("  no window.")
    return windows.select(pl.lit(name).alias("series"), "lag", "first_day", "last_day", "n_days")


def correct_shifted(*, series: pl.DataFrame, windows: pl.DataFrame, column: str) -> pl.DataFrame:
    """Move a series back by its lag inside each window.

    A window's lag is negative when the series is stamped late (see `day_lags`). Inside the window
    the value stamped `t` becomes the value stamped `t - lag`, so with lag -1 the value of `t + 1`
    moves to `t`. The shift is by time, not by row, so a gap in the series cannot misplace a value.
    The last `abs(lag)` hours of the window's last day have no valid source hour and become null.

    Args:
        series: Columns `time` and `column`.
        windows: The rows of `lag_windows` for this series.
        column: The column to correct.

    Returns:
        The series with the corrected column, in the same rows.
    """
    result = series.sort("time")
    for row in windows.iter_rows(named=True):
        lag = row["lag"]
        start = datetime.combine(row["first_day"], datetime.min.time())
        end = datetime.combine(row["last_day"], datetime.min.time()) + timedelta(days=1)
        source = result.select(
            (pl.col("time") + pl.duration(hours=lag)).alias("time"), pl.col(column).alias("_moved")
        )
        inside = pl.col("time").is_between(start, end, closed="left")
        last_hours = pl.col("time") >= end - timedelta(hours=abs(lag))
        result = (
            result.join(source, on="time", how="left")
            .with_columns(
                pl.when(inside & last_hours)
                .then(None)
                .when(inside)
                .then(pl.col("_moved"))
                .otherwise(pl.col(column))
                .alias(column)
            )
            .drop("_moved")
        )
    return result


def _reference_frames() -> dict[str, pl.DataFrame]:
    """Read eCO2mix's hourly measured solar, wind, and consumption, and RTE's day-ahead load."""
    from build_demand_inputs import read_eco2mix_national

    eco = read_eco2mix_national()
    return {
        name: eco.select("time", pl.col(column).alias("value")).drop_nulls()
        for name, column in (
            ("solar", "eco2mix_solar_gw"),
            ("wind", "eco2mix_wind_gw"),
            ("consumption", "cons_def_gw"),
            ("rte_day_ahead_load", "prevision_j1_gw"),
        )
    }


def _series_to_check() -> list[tuple[str, pl.DataFrame, str, bool]]:
    """List every ENTSO-E series the study uses: name, frame, reference name, use changes."""
    from build_demand_inputs import read_entsoe_load_raw

    load = read_entsoe_load_raw()
    solar = read_generation(kind="SOLAR")
    onshore = read_generation(kind="ONSHORE")
    offshore = read_generation(kind="OFFSHORE")
    wind = onshore.join(offshore, on="time", suffix="_off").with_columns(
        da_gw=pl.col("da_gw") + pl.col("da_gw_off"),
        id_gw=pl.col("id_gw") + pl.col("id_gw_off"),
        actual_gw=pl.col("actual_gw") + pl.col("actual_gw_off"),
    )
    plan: list[tuple[str, pl.DataFrame, str, bool]] = []
    for name, frame, column, reference, changes in (
        ("load actual", load, "entsoe_actual_gw", "consumption", True),
        ("load day-ahead", load, "entsoe_da_gw", "rte_day_ahead_load", True),
        ("solar actual", solar, "actual_gw", "solar", False),
        ("solar day-ahead", solar, "da_gw", "solar", False),
        ("solar intraday", solar, "id_gw", "solar", False),
        ("onshore wind actual", onshore, "actual_gw", "wind", True),
        ("onshore wind day-ahead", onshore, "da_gw", "wind", True),
        ("offshore wind actual", offshore, "actual_gw", "wind", True),
        ("offshore wind day-ahead", offshore, "da_gw", "wind", True),
        ("wind (onshore plus offshore) actual", wind, "actual_gw", "wind", True),
        ("wind (onshore plus offshore) day-ahead", wind, "da_gw", "wind", True),
    ):
        plan.append(
            (
                name,
                frame.select("time", pl.col(column).alias("value")).drop_nulls(),
                reference,
                changes,
            )
        )
    return plan


def survey_lags() -> pl.DataFrame:
    """Check every ENTSO-E series for one-hour timestamp shifts against eCO2mix, and print them.

    Actual series are compared with eCO2mix's measured solar, wind, or consumption, and day-ahead
    series with the same measurements or, for load, RTE's own `prevision_j1`. The printout names the
    first and last day of every shifted window. Run it after any new ENTSO-E download. It tries
    whole-hour lags only, so a series about 30 minutes late (ENTSO-E's copy of RTE's solar and wind
    forecasts from 2023 to June 2025) shows up as scattered lag -1 days; those windows are not
    one-hour shifts and `corrected_generation` does not use them.

    Returns:
        One row per window, over every series.
    """
    references = _reference_frames()
    pieces = []
    for name, series, reference, changes in _series_to_check():
        by_day = day_lags(series=series, reference=references[reference], use_changes=changes)
        pieces.append(lag_windows(lags_by_day=by_day, name=name))
    return pl.concat(pieces)


@functools.cache
def detected_windows() -> pl.DataFrame:
    """Return the shifted windows found by `survey_lags`, computed once per process."""
    return survey_lags()


ENTSOE_SOLAR_ACTUAL_LATE: Final[tuple[date, date]] = (date(2023, 8, 25), date(2024, 4, 1))
"""UTC days whose ENTSO-E actual solar is stamped one hour late, found by solar-noon symmetry (no
reference needed): intermittent from 25 August to 14 September 2023, every day from 15 September
2023 to 1 April 2024. The survey sees only the part from 1 January 2024, where eCO2mix starts."""
ENTSOE_WIND_ACTUAL_LATE: Final[tuple[date, date]] = (date(2023, 9, 15), date(2024, 4, 1))
"""UTC days whose ENTSO-E onshore wind actual is stamped one hour late. Inferred by analogy with the
solar window (the survey sees 1 January to 1 April 2024; ENTSO-E's own day-ahead wind suggests a
start in September 2023, a weak signal). Offshore wind actual shows no shift."""
RTE_SOLAR_FORECAST_LATE: Final[tuple[date, date]] = (date(2025, 7, 4), date(2026, 1, 8))
"""The one window in which ENTSO-E's copy of RTE's solar forecasts is a clean hour late. From
January 2023 to June 2025 the forecasts are about 30 minutes late, and wind forecasts are 30 to 60
minutes late before 2026, which a one-hour shift cannot correct, so those months stay as stamped.
From 9 January 2026 the forecasts are on time."""


def _fixed_window(*, kind: str, column: str) -> tuple[date, date] | None:
    """Return the one-hour correction window of a series, or None where it is left as stamped."""
    if kind == "SOLAR" and column == "actual_gw":
        return ENTSOE_SOLAR_ACTUAL_LATE
    if kind == "SOLAR":
        return RTE_SOLAR_FORECAST_LATE
    if kind == "ONSHORE" and column == "actual_gw":
        return ENTSOE_WIND_ACTUAL_LATE
    return None


def applied_windows() -> pl.DataFrame:
    """List the windows that `corrected_generation` moves, with a note on how each was found.

    Returns:
        Columns `series`, `lag`, `first_day`, `last_day` (inclusive UTC dates), and `note`.
    """
    rows = []
    for kind, label in (("SOLAR", "solar"), ("ONSHORE", "onshore wind")):
        for column, suffix in (
            ("da_gw", "day-ahead"),
            ("id_gw", "intraday"),
            ("actual_gw", "actual"),
        ):
            window = _fixed_window(kind=kind, column=column)
            if window is None:
                continue
            inferred = kind == "ONSHORE"
            rows.append(
                {
                    "series": f"{label} {suffix}",
                    "lag": -1,
                    "first_day": window[0],
                    "last_day": window[1],
                    "note": "inferred by analogy with solar"
                    if inferred
                    else "measured against eCO2mix and solar noon",
                }
            )
    return pl.DataFrame(rows)


def corrected_generation(*, kind: str) -> pl.DataFrame:
    """Read one generation kind with the established one-hour shifts corrected.

    Call `entsoe_check.corrected_generation(kind="SOLAR")` (or `"ONSHORE"`, `"OFFSHORE"`). The
    result has the columns of `read_generation` (`time`, `da_gw`, `id_gw`, `actual_gw`; UTC hour
    starts). Only the fixed windows of `applied_windows` are moved back one hour: the solar actual
    (25 August 2023 to 1 April 2024), the onshore wind actual (15 September 2023 to 1 April 2024,
    inferred), and the solar day-ahead and intraday forecasts (4 July 2025 to 8 January 2026). Wind
    forecasts are not corrected. A half-hour offset remains in ENTSO-E's copy of RTE's solar
    forecasts from 2023 to June 2025 and a 30 to 60 minute offset in its wind forecasts before 2026;
    a caller that compares forecasts across winters must say so. The last hour of a window becomes
    null.

    Args:
        kind: `SOLAR`, `ONSHORE`, or `OFFSHORE`.

    Returns:
        The corrected hourly frame.
    """
    frame = read_generation(kind=kind)
    for column in ("da_gw", "id_gw", "actual_gw"):
        window = _fixed_window(kind=kind, column=column)
        if window is None:
            continue
        mine = pl.DataFrame({"lag": [-1], "first_day": [window[0]], "last_day": [window[1]]})
        frame = correct_shifted(series=frame, windows=mine, column=column)
    return frame


def main() -> None:
    """Write the ENTSO-E tables and report."""
    hourly = hourly_table()
    hourly.write_parquet(STUDY_DIR / "entsoe_hourly.parquet")
    daily = daily_summary(hourly=hourly)
    complete = pl.col("n_hours") == 24
    normal_filter = (
        complete
        & pl.col("date").dt.month().is_in(WINTER_MONTHS)
        & (pl.col("date") <= LAST_NORMAL_DAY)
    )
    daily = daily.with_columns(
        normal_day=normal_filter,
        normal_weekday=normal_filter & (pl.col("date").dt.weekday() <= 5),
    )
    daily.write_parquet(STUDY_DIR / "entsoe_daily.parquet")
    lines = ["# ENTSO-E check: RTE's own forecasts, France, 7 and 8 December 2026", ""]
    rows = []
    for label, column, weekday_only in (
        ("Solar, day-ahead forecast", "solar_error_da_gw_midday", False),
        ("Solar, intraday forecast", "solar_error_id_gw_midday", False),
        ("Wind, day-ahead forecast", "wind_error_da_gw_day_mean", False),
        ("Wind, intraday forecast", "wind_error_id_gw_day_mean", False),
        ("Demand, day-ahead forecast", "demand_error_da_gw_midday", True),
    ):
        condition = (
            normal_filter & (pl.col("date").dt.weekday() <= 5) if weekday_only else normal_filter
        )
        normal = daily.filter(condition)[column].drop_nulls().to_numpy()
        for event_day in EVENT_DAYS:
            event = daily.filter(pl.col("date") == event_day)[column][0]
            rows.append(
                {
                    "quantity": label,
                    "date": event_day,
                    "event_gw": event,
                    "normal_mean_gw": float(normal.mean()),
                    "normal_p05_gw": float(np.percentile(normal, 5)),
                    "normal_p95_gw": float(np.percentile(normal, 95)),
                    "normal_n_days": len(normal),
                    "rank_percent": rank(normal=normal, value=event),
                }
            )
    table = pl.DataFrame(rows)
    table.write_csv(STUDY_DIR / "entsoe_event_table.csv")
    lines += [
        "## Event-day errors against normal winter days (RTE's forecasts, ENTSO-E)",
        "",
        (
            "Solar and demand: mean over hours starting 10:00 to 14:00 UTC. Wind: whole-day mean. "
            "Solar and wind: forecast"
        ),
        (
            "minus actual. Demand: actual minus forecast. Normal days: January, February, "
            "November, "
            "and 1 to 6 December 2026"
        ),
        "(weekdays only for demand).",
        "",
        table.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]
    worst = daily.filter(pl.col("date").is_in(list(EVENT_DAYS))).select(
        "date",
        "solar_error_da_gw_max",
        "solar_error_id_gw_max",
        "wind_error_da_gw_max",
        "demand_error_da_gw_max",
        "total_da_gw_max",
    )
    normal_worst = daily.filter(normal_filter & (pl.col("date").dt.weekday() <= 5))
    lines += [
        "## Worst hour of each event day (GW)",
        "",
        worst.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
        (
            f"Normal winter weekdays, largest hourly sum of the three day-ahead errors: p95 "
            f"{np.percentile(normal_worst['total_da_gw_max'].drop_nulls().to_numpy(), 95):.2f} GW, "
            f"maximum {normal_worst['total_da_gw_max'].max():.2f} GW over {normal_worst.height} "
            f"days."
        ),
        "",
    ]
    total_normal = normal_worst["total_da_gw_max"].drop_nulls().to_numpy()
    lines += [
        "Rank of each event day's worst-hour total among those normal weekdays: "
        + ", ".join(
            f"{row['date']}: {rank(normal=total_normal, value=row['total_da_gw_max']):.0f}th "
            f"percentile"
            for row in worst.iter_rows(named=True)
        )
        + ".",
        "",
    ]
    monthly = (
        daily.filter(
            complete & (pl.col("date").dt.weekday() <= 5) & (pl.col("date") <= LAST_NORMAL_DAY)
        )
        .with_columns(month=pl.col("date").dt.strftime("%Y-%m"))
        .group_by("month")
        .agg(
            pl.col("demand_error_da_gw_midday").mean().alias("demand_midday_error_gw"),
            pl.col("solar_error_da_gw_midday").mean().alias("solar_midday_error_gw"),
            pl.col("wind_error_da_gw_day_mean").mean().alias("wind_day_error_gw"),
            pl.len().alias("n_weekdays"),
        )
        .sort("month")
    )
    lines += [
        "## Monthly mean day-ahead errors on weekdays, 2026 (GW)",
        "",
        monthly.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]
    peak_hours = (
        hourly.filter(pl.col("date").is_in(list(EVENT_DAYS)))
        .sort("total_da_gw", descending=True)
        .head(6)
    )
    lines += [
        "## Hours with the largest sum of the three day-ahead errors on the event days",
        "",
        peak_hours.select(
            "time",
            "solar_error_da_gw",
            "wind_error_da_gw",
            "demand_error_da_gw",
            "total_da_gw",
            "solar_error_id_gw",
            "wind_error_id_gw",
        )
        .to_pandas()
        .to_markdown(index=False, floatfmt=".2f"),
        "",
        "## Hourly values on the event days (GW)",
        "",
        hourly.filter(pl.col("date").is_in(list(EVENT_DAYS)) & pl.col("hour").is_between(6, 18))
        .select(
            "time",
            "solar_da_gw",
            "solar_id_gw",
            "solar_actual_gw",
            "wind_da_gw",
            "wind_actual_gw",
            "demand_da_gw",
            "demand_actual_gw",
        )
        .to_pandas()
        .to_markdown(index=False, floatfmt=".2f"),
        "",
    ]
    (STUDY_DIR / "report_entsoe.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
