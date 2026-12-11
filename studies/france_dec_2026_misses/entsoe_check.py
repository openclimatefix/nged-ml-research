"""Compare RTE's own day-ahead forecasts with settled output, from ENTSO-E's Transparency Platform.

Run after `analyse.py`: `uv run python studies/france_dec_2026_misses/entsoe_check.py`.

The four CSV files are exports of the Transparency Platform for the French bidding zone, 1 January to
10 December 2026, saved by hand under the study's `inputs/entsoe/` folder: the day-ahead total load
forecast with actual total load (15-minute steps), and the day-ahead, intraday, and actual
generation of solar, onshore wind, and offshore wind (hourly steps). Every timestamp is UTC and is
the start of the interval. Sign convention, as in `analyse.py`: solar and wind error is forecast
minus actual (positive: the forecast promised more than arrived), and demand error is actual minus
forecast (positive: demand exceeded the forecast).

Writes `report_entsoe.md`, `entsoe_hourly.parquet`, `entsoe_daily.parquet`, and
`entsoe_event_table.csv` under the study's data folder.
"""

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
    times = pl.Series(
        "time", [origin + step * i for i in range(frame.height)], dtype=pl.Datetime("us")
    )
    return times, step


def read_generation(*, kind: str) -> pl.DataFrame:
    """Read every file of one generation kind as hourly gigawatts: day-ahead, intraday, and actual."""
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


def main() -> None:
    """Write the ENTSO-E tables and report."""
    hourly = hourly_table()
    hourly.write_parquet(STUDY_DIR / "entsoe_hourly.parquet")
    daily = daily_summary(hourly=hourly)
    complete = pl.col("n_hours") == 24  # noqa: PLR2004
    normal_filter = (
        complete
        & pl.col("date").dt.month().is_in(WINTER_MONTHS)
        & (pl.col("date") <= LAST_NORMAL_DAY)
    )
    daily = daily.with_columns(
        normal_day=normal_filter,
        normal_weekday=normal_filter & (pl.col("date").dt.weekday() <= 5),  # noqa: PLR2004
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
        )  # noqa: PLR2004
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
        "Solar and demand: mean over hours starting 10:00 to 14:00 UTC. Wind: whole-day mean. Solar and wind: forecast",
        "minus actual. Demand: actual minus forecast. Normal days: January, February, November, and 1 to 6 December 2026",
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
    normal_worst = daily.filter(normal_filter & (pl.col("date").dt.weekday() <= 5))  # noqa: PLR2004
    lines += [
        "## Worst hour of each event day (GW)",
        "",
        worst.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
        f"Normal winter weekdays, largest hourly sum of the three day-ahead errors: p95 "
        f"{np.percentile(normal_worst['total_da_gw_max'].drop_nulls().to_numpy(), 95):.2f} GW, "
        f"maximum {normal_worst['total_da_gw_max'].max():.2f} GW over {normal_worst.height} days.",
        "",
    ]
    total_normal = normal_worst["total_da_gw_max"].drop_nulls().to_numpy()
    lines += [
        "Rank of each event day's worst-hour total among those normal weekdays: "
        + ", ".join(
            f"{row['date']}: {rank(normal=total_normal, value=row['total_da_gw_max']):.0f}th percentile"
            for row in worst.iter_rows(named=True)
        )
        + ".",
        "",
    ]
    monthly = (
        daily.filter(
            complete & (pl.col("date").dt.weekday() <= 5) & (pl.col("date") <= LAST_NORMAL_DAY)
        )  # noqa: PLR2004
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
