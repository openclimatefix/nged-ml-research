"""Print the numbers of the page's "Data problems we found and corrected" section.

Run: `uv run python studies/france_dec_2026_misses/data_problem_checks.py`.

The study page quotes numbers about the timestamp and level problems of its input files. Other
scripts apply the corrections, and this script recomputes the quoted numbers from the raw files and
writes them to `report_data_problems.md` in the study's data folder. Each section names the page's
data-problem item number. Every ENTSO-E series is read as stamped (no correction applied), because
the checks are what found the corrections. Every time is a UTC hour start unless stated.

Method choices that the page may need to state:

- The "curve centre" of a day is the mean of the hour midpoints (hour start plus 30 minutes),
  weighted by the hour's output, over a UTC day with all 24 hours present. The offset is the centre
  minus solar noon, in minutes. Solar noon is the minute of the smallest solar zenith angle, from
  `studies.pv_physics.solar_position`, at the population-weighted centroid of the mainland regions
  (`build_demand_inputs.national_centroid`). A monthly figure is the median over the month's days.
- The hour-to-hour-change test of items 1 differences each series (value at `t` minus value at
  `t - 1 hour`), takes the absolute difference between the two series' changes, and averages over
  the month. A series "moved one hour earlier" takes at `t` the value that was stamped `t + 1 hour`.
- A day-ahead price hour is the mean of the price intervals inside the hour.
"""

from datetime import date, datetime
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from build_demand_inputs import national_centroid, read_eco2mix_national, read_entsoe_load_raw
from chart_prices import read_day_ahead, read_imbalance
from entsoe_check import (
    ENTSOE_DIR,
    ENTSOE_SOLAR_ACTUAL_LATE,
    GW,
    MIDDAY,
    corrected_generation,
    day_lags,
    read_generation,
    survey_lags,
    utc_times,
)
from explain_demand_miss import (
    ARPEGE,
    MONDAY,
    TRACKING_HOURS,
    Context,
    day_hour_matrix,
    hour_means,
    per_hour_slopes,
    run_analysis,
    window_mean,
)
from fetch_data import INPUTS_DIR, STUDY_DIR
from fit_solar import RTE_SOLAR_ALIGNED_FROM, WINTER_MONTHS
from france_demand_shared import (
    DEMAND_MODELS,
    EVENT_DATES,
    MIDDAY_HOURS,
    NORMAL_DAYS_END,
    iso_week_key,
    markdown_table,
    missing_rte_load_days,
    missing_rte_solar_days,
    read_demand_inputs,
    shift_cons_def_stamps,
)
from studies.pv_physics import solar_position

REPORT_PATH: Final[Path] = STUDY_DIR / "report_data_problems.md"
PRICES_DIR: Final[Path] = INPUTS_DIR / "entsoe_prices"
FIRST_DAY: Final[date] = date(2023, 1, 1)
LAST_DAY: Final[date] = date(2026, 11, 30)
NOON_SEARCH_MINUTES: Final[tuple[int, int]] = (600, 840)
"""Solar noon over France falls between 10:00 and 14:00 UTC on every day of the year."""
MIN_DAY_TOTAL_GWH: Final[float] = 1.0
"""A day with less solar output than this has no meaningful curve centre."""
HOURS_PER_DAY: Final[int] = 24
MIN_PRICED_HOURS: Final[int] = 5
"""Months with fewer hours at or below zero are shown but not compared."""
DAYLIGHT_GW: Final[float] = 0.05
"""An hour counts as daylight if eCO2mix's measured solar output exceeds this."""
EVENT_DAY_FEB: Final[date] = date(2026, 2, 1)
JAN_2026: Final[datetime] = datetime(2026, 1, 1)  # noqa: DTZ001 - naive UTC, as the data
SEPT_2026: Final[datetime] = datetime(2026, 9, 1)  # noqa: DTZ001 - naive UTC, as the data
MAR_2026: Final[datetime] = datetime(2026, 3, 1)  # noqa: DTZ001 - naive UTC, as the data
DEC_2025: Final[tuple[datetime, datetime]] = (
    datetime(2025, 12, 1),  # noqa: DTZ001 - naive UTC, as the data
    datetime(2026, 1, 1),  # noqa: DTZ001 - naive UTC, as the data
)


def _month() -> pl.Expr:
    """Return the `yyyy-mm` label of the `time` column."""
    return pl.col("time").dt.strftime("%Y-%m")


def _section(*, title: str, notes: str, body: list[str]) -> list[str]:
    """Return a report section: a heading, a note on the method, and the body."""
    return [f"## {title}", "", notes, "", *body, ""]


def _table(*, frame: pl.DataFrame, digits: int = 3) -> str:
    """Render a frame as a Markdown table with `digits` decimal places."""
    return markdown_table(frame=frame, digits=digits)


def _moved(*, frame: pl.DataFrame, column: str, hours: int) -> pl.DataFrame:
    """Return a frame whose value at `t` is the input's value stamped `t + hours`."""
    return frame.select((pl.col("time") - pl.duration(hours=hours)).alias("time"), column)


def _changes(*, frame: pl.DataFrame, column: str, name: str) -> pl.DataFrame:
    """Return the change of `column` since the previous hour, by time, so a gap gives no change."""
    before = frame.select(
        (pl.col("time") + pl.duration(hours=1)).alias("time"), pl.col(column).alias("before")
    )
    return (
        frame.select("time", pl.col(column).alias("value"))
        .join(before, on="time")
        .select("time", (pl.col("value") - pl.col("before")).alias(name))
        .drop_nulls()
    )


# ---------------------------------------------------------------------------------------------
# Solar curve centre
# ---------------------------------------------------------------------------------------------


def solar_noon_minutes() -> pl.DataFrame:
    """Return solar noon at France's population centroid, in minutes after UTC midnight, by day.

    Returns:
        Columns `day` and `noon_minute`, one row per day from `FIRST_DAY` to `LAST_DAY`.
    """
    latitude, longitude = national_centroid()
    days = pl.date_range(FIRST_DAY, LAST_DAY, eager=True).alias("day")
    minutes = np.arange(NOON_SEARCH_MINUTES[0], NOON_SEARCH_MINUTES[1] + 1)
    midnights = days.cast(pl.Datetime("us")).to_numpy()
    stamps = (midnights[:, None] + minutes.astype("timedelta64[m]")[None, :]).ravel()
    zenith, _ = solar_position(
        stamps=pl.Series("time", stamps), latitude=latitude, longitude=longitude
    )
    best = zenith.reshape(days.len(), minutes.size).argmin(axis=1)
    return pl.DataFrame({"day": days, "noon_minute": minutes[best].astype(np.float64)})


def curve_offsets(*, series: pl.DataFrame, column: str, noon: pl.DataFrame) -> pl.DataFrame:
    """Return, for each complete day, the minutes by which the curve's centre follows solar noon.

    Args:
        series: Columns `time` (UTC hour start) and `column`, in gigawatts.
        column: The solar output column.
        noon: The output of `solar_noon_minutes`.

    Returns:
        Columns `day` and `offset_min`, one row per UTC day with 24 non-null hours.
    """
    return (
        series.select(
            "time",
            pl.col(column).clip(lower_bound=0.0).alias("value"),
            (pl.col("time").dt.hour().cast(pl.Float64) * 60.0 + 30.0).alias("minute"),
        )
        .group_by(pl.col("time").dt.date().alias("day"))
        .agg(
            pl.col("value").count().alias("n_hours"),
            pl.col("value").sum().alias("total"),
            (pl.col("value") * pl.col("minute")).sum().alias("weighted"),
        )
        .filter((pl.col("n_hours") == HOURS_PER_DAY) & (pl.col("total") > MIN_DAY_TOTAL_GWH))
        .join(noon, on="day")
        .select(
            "day",
            (pl.col("weighted") / pl.col("total") - pl.col("noon_minute")).alias("offset_min"),
        )
    )


def _monthly_median(*, offsets: pl.DataFrame, name: str) -> pl.DataFrame:
    """Return the monthly median and day count of a `curve_offsets` frame."""
    return (
        offsets.group_by(pl.col("day").dt.strftime("%Y-%m").alias("month"))
        .agg(pl.col("offset_min").median().alias(name), pl.len().alias(f"{name}_days"))
        .sort("month")
    )


def solar_timing_sections() -> list[str]:
    """Return the sections for items 2 and 4: when ENTSO-E's and eCO2mix's solar curves centre."""
    noon = solar_noon_minutes()
    solar = read_generation(kind="SOLAR")
    actual = curve_offsets(series=solar, column="actual_gw", noon=noon)
    eco = read_eco2mix_national().select("time", "eco2mix_solar_gw").drop_nulls()
    monthly = _monthly_median(offsets=actual, name="entsoe_actual_min")
    for name, part in (
        ("eco2mix_consolidated", eco.filter(pl.col("time") < SEPT_2026)),
        ("eco2mix_real_time", eco.filter(pl.col("time") >= SEPT_2026)),
    ):
        offsets = curve_offsets(series=part, column="eco2mix_solar_gw", noon=noon)
        monthly = monthly.join(
            _monthly_median(offsets=offsets, name=f"{name}_min"), on="month", how="left"
        )
    monthly = monthly.sort("month")
    corrected_actual = curve_offsets(
        series=corrected_generation(kind="SOLAR"), column="actual_gw", noon=noon
    )
    centres = {}
    for kind in ("da_gw", "id_gw"):
        forecast = curve_offsets(series=solar, column=kind, noon=noon).rename(
            {"offset_min": "forecast_min"}
        )
        both = forecast.join(corrected_actual, on="day")
        gap = both.select(
            "day", (pl.col("forecast_min") - pl.col("offset_min")).alias("offset_min")
        )
        name = kind.removesuffix("_gw")
        centres[kind] = _monthly_median(offsets=gap, name=f"{name}_minus_actual_min").join(
            _monthly_median(
                offsets=both.select("day", pl.col("forecast_min").alias("offset_min")),
                name=f"{name}_minus_noon_min",
            ).drop(f"{name}_minus_noon_min_days"),
            on="month",
        )
    forecast_gap = (
        centres["da_gw"]
        .join(
            centres["id_gw"].drop("id_minus_actual_min_days"), on="month", how="full", coalesce=True
        )
        .sort("month")
    )
    return [
        *_section(
            title="Items 2 and 5: when the measured solar curve centres, by month",
            notes=(
                "Monthly median, over complete UTC days, of the minutes by which the "
                "output-weighted centre of the day's hourly solar curve follows solar noon at the "
                "population centroid of the mainland regions, using every hour of days with 24 "
                "hours present. ENTSO-E actual is as stamped. The two eCO2mix columns are the "
                "consolidated archive (hours before 1 September 2026, with its 30-minute shift "
                "applied) and the real-time series (hours from 1 September 2026); "
                "`read_eco2mix_national` prefers the consolidated archive where both exist. "
                "Columns ending `_days` count the days in the median. "
                f"The late window in `entsoe_check.ENTSOE_SOLAR_ACTUAL_LATE` is "
                f"{ENTSOE_SOLAR_ACTUAL_LATE[0]} to {ENTSOE_SOLAR_ACTUAL_LATE[1]}."
            ),
            body=[_table(frame=monthly, digits=1)],
        ),
        *_section(
            title="Item 4: when RTE's solar forecasts on ENTSO-E centre",
            notes=(
                "Monthly median, in minutes, of the forecast curve's centre minus ENTSO-E's actual "
                "curve's centre (`_minus_actual_min`) and minus solar noon (`_minus_noon_min`), "
                "over days on which both curves have 24 hours, using every hour. The "
                "forecasts are as stamped. The actual is `entsoe_check.corrected_generation`, "
                "that is, the actual with the late window of item 2 moved one hour earlier "
                "(its forecast windows are not used here)."
            ),
            body=[_table(frame=forecast_gap, digits=1)],
        ),
    ]


# ---------------------------------------------------------------------------------------------
# Item 1: load
# ---------------------------------------------------------------------------------------------


def load_sections() -> list[str]:
    """Return the section for item 1: ENTSO-E's actual load against its own day-ahead forecast."""
    load = read_entsoe_load_raw()
    forecast = _changes(frame=load, column="entsoe_da_gw", name="forecast_change")
    rows = []
    for hours, name in ((0, "as_stamped_gw"), (1, "moved_one_hour_earlier_gw")):
        moved = _moved(frame=load, column="entsoe_actual_gw", hours=hours)
        change = _changes(frame=moved, column="entsoe_actual_gw", name="actual_change")
        rows.append(
            change.join(forecast, on="time")
            .filter(pl.col("time").dt.year().is_in([2023, 2024]))
            .group_by(_month().alias("month"))
            .agg(
                (pl.col("actual_change") - pl.col("forecast_change")).abs().mean().alias(name),
                pl.len().alias(f"n_{name.removesuffix('_gw')}"),
            )
            .sort("month")
        )
    table = (
        rows[0]
        .join(rows[1], on="month")
        .with_columns(
            shifted_fits_better=pl.col("moved_one_hour_earlier_gw") < pl.col("as_stamped_gw")
        )
    )
    return _section(
        title="Item 1: ENTSO-E actual load one hour late",
        notes=(
            "Mean absolute difference between the hourly changes of `Actual Total Load` and of "
            "`Day-ahead Total Load Forecast`, by month, with the actual as stamped and with the "
            "actual moved one hour earlier, over all hours of the month. Hours with a missing "
            "quarter-hour are dropped."
        ),
        body=[_table(frame=table.drop("n_as_stamped", "n_moved_one_hour_earlier"))],
    )


# ---------------------------------------------------------------------------------------------
# Items 4 and 5: forecast and consolidated stamps
# ---------------------------------------------------------------------------------------------


def _mean_absolute_error(*, frame: pl.DataFrame, left: str, right: str) -> float:
    """Return the mean absolute difference of two columns of a frame."""
    return float(frame.select((pl.col(left) - pl.col(right)).abs().mean()).item())


def forecast_error_section() -> list[str]:
    """Return the section for item 4: December 2025 forecast error against eCO2mix, as stamped."""
    solar = read_generation(kind="SOLAR")
    eco = read_eco2mix_national().select("time", "eco2mix_solar_gw").drop_nulls()
    rows = []
    for hours, label in ((0, "as stamped"), (1, "moved one hour earlier")):
        moved = _moved(frame=solar, column="da_gw", hours=hours)
        joined = (
            moved.join(eco, on="time")
            .filter(pl.col("time").is_between(*DEC_2025, closed="left"))
            .drop_nulls()
        )
        subsets = {
            "all hours": joined,
            "daylight hours (eCO2mix above 0.05 GW)": joined.filter(
                pl.col("eco2mix_solar_gw") > DAYLIGHT_GW
            ),
            "midday hours (10:00 to 14:00 UTC starts)": joined.filter(
                pl.col("time").dt.hour().is_between(*MIDDAY)
            ),
        }
        rows += [
            {
                "forecast": label,
                "hours": name,
                "n_hours": subset.height,
                "mae_gw": _mean_absolute_error(
                    frame=subset, left="da_gw", right="eco2mix_solar_gw"
                ),
            }
            for name, subset in subsets.items()
        ]
    return _section(
        title="Item 4: December 2025 day-ahead solar forecast against eCO2mix",
        notes=(
            "Mean absolute difference between ENTSO-E's day-ahead solar forecast and eCO2mix's "
            "consolidated solar (30-minute shift applied), December 2025, hourly."
        ),
        body=[_table(frame=pl.DataFrame(rows))],
    )


def read_cons_def(*, shifted: bool) -> pl.DataFrame:
    """Read the consolidated national eCO2mix files as hourly solar and RTE's day-ahead load.

    Args:
        shifted: If true, move every stamp 30 minutes earlier, as `shift_cons_def_stamps` does.

    Returns:
        Columns `time`, `solar_gw` and `n_solar` (hourly mean and count of the half-hourly
        `solaire`), and `j1_gw` and `n_j1` (hourly mean and count of the quarter-hourly
        `prevision_j1`).
    """
    pieces = []
    for path in sorted(
        (INPUTS_DIR / "eco2mix").glob("eco2mix-national-cons-def_national_*.parquet")
    ):
        frame = pl.read_parquet(path)
        if not frame.width or not frame.height:
            continue
        raw = (
            pl.col("date_heure")
            .cast(pl.String)
            .str.to_datetime(time_zone="UTC")
            .dt.replace_time_zone(None)
        )
        stamps = shift_cons_def_stamps(stamps=raw, file_name=path.name) if shifted else raw
        pieces.append(
            frame.select(
                stamps.alias("stamp"),
                pl.col("solaire").cast(pl.Float64, strict=False).alias("solar"),
                pl.col("prevision_j1").cast(pl.Float64, strict=False).alias("j1"),
            )
        )
    return (
        pl.concat(pieces)
        .group_by(pl.col("stamp").dt.truncate("1h").alias("time"))
        .agg(
            (pl.col("solar").mean() / GW).alias("solar_gw"),
            pl.col("solar").count().alias("n_solar"),
            (pl.col("j1").mean() / GW).alias("j1_gw"),
            pl.col("j1").count().alias("n_j1"),
        )
        .sort("time")
    )


def consolidated_stamp_section() -> list[str]:
    """Return the section for item 5: the consolidated archive's stamps against ENTSO-E."""
    actual = read_generation(kind="SOLAR").select("time", "actual_gw")
    load = read_entsoe_load_raw().select("time", "entsoe_da_gw")
    rows = []
    for shifted, label in ((False, "as stamped"), (True, "moved 30 minutes earlier")):
        cons = read_cons_def(shifted=shifted)
        solar = (
            cons.filter(pl.col("n_solar") >= 2)
            .join(actual, on="time")
            .filter(pl.col("time") >= MAR_2026, pl.col("time") < SEPT_2026)
            .drop_nulls(["solar_gw", "actual_gw"])
        )
        midday = solar.filter(pl.col("time").dt.hour().is_between(*MIDDAY))
        forecast = (
            cons.filter(pl.col("n_j1") == 4)
            .join(load, on="time")
            .filter(pl.col("time") >= JAN_2026, pl.col("time") < SEPT_2026)
            .drop_nulls(["j1_gw", "entsoe_da_gw"])
        )
        rows.append(
            {
                "consolidated stamps": label,
                "corr_solar_all_hours": float(
                    solar.select(pl.corr("solar_gw", "actual_gw")).item()
                ),
                "corr_solar_midday": float(midday.select(pl.corr("solar_gw", "actual_gw")).item()),
                "n_solar_hours": solar.height,
                "j1_mae_vs_entsoe_da_gw": _mean_absolute_error(
                    frame=forecast, left="j1_gw", right="entsoe_da_gw"
                ),
                "n_j1_hours": forecast.height,
            }
        )
    return _section(
        title="Item 5: eCO2mix consolidated stamps 30 minutes late",
        notes=(
            "Correlation of the hourly national consolidated solar with ENTSO-E's measured solar, "
            "March to August 2026, over all hours and over midday hours. The last two columns are "
            "the mean absolute difference between `prevision_j1` (RTE's day-ahead consumption "
            "forecast) and ENTSO-E's day-ahead load forecast, January to August 2026, when the "
            "`prevision_j1` stamps are moved by the same 30 minutes."
        ),
        body=[_table(frame=pl.DataFrame(rows))],
    )


# ---------------------------------------------------------------------------------------------
# Item 6: missing RTE forecast
# ---------------------------------------------------------------------------------------------


def _solar_daily() -> tuple[pl.DataFrame, list[date]]:
    """Return the daily midday errors of the normal winter days, and the days with no forecast."""
    solar = read_generation(kind="SOLAR").filter(pl.col("time") >= JAN_2026)
    hours = solar.select(
        day=pl.col("time").dt.date(),
        start_hour=pl.col("time").dt.hour(),
        rte_da_gw=pl.col("da_gw"),
        entsoe_actual_gw=pl.col("actual_gw"),
    )
    dropped = missing_rte_solar_days(frame=hours)
    daily = (
        solar.with_columns(
            day=pl.col("time").dt.date(),
            error=pl.col("da_gw").fill_null(0.0) - pl.col("actual_gw"),
        )
        .group_by("day")
        .agg(
            pl.col("actual_gw").count().alias("n_hours"),
            pl.col("actual_gw").max().alias("peak_actual_gw"),
            pl.col("error")
            .abs()
            .filter(pl.col("time").dt.hour().is_between(*MIDDAY))
            .mean()
            .alias("midday_mae_gw"),
            pl.col("error")
            .filter(pl.col("time").dt.hour().is_between(*MIDDAY))
            .mean()
            .alias("midday_error_gw"),
        )
        .filter(
            (pl.col("n_hours") == HOURS_PER_DAY)
            & pl.col("day").dt.month().is_in(WINTER_MONTHS)
            & (pl.col("day") >= RTE_SOLAR_ALIGNED_FROM)
            & (pl.col("day") < NORMAL_DAYS_END)
        )
        .with_columns(dropped=pl.col("day").is_in(dropped))
        .sort("day")
    )
    return daily, dropped


def missing_forecast_sections() -> list[str]:
    """Return the section for item 6: days with no RTE day-ahead solar forecast in 2026."""
    daily, dropped = _solar_daily()
    kept = daily.filter(~pl.col("dropped"))
    with_feb = daily.filter(~pl.col("dropped") | (pl.col("day") == EVENT_DAY_FEB))
    rows = [
        {
            "set": label,
            "n_days": frame.height,
            "mean_midday_mae_gw": frame.select(pl.col("midday_mae_gw").mean()).item(),
        }
        for label, frame in (
            ("without the days with no forecast", kept),
            ("plus 1 February 2026", with_feb),
        )
    ]
    largest = (
        daily.sort("midday_mae_gw", descending=True)
        .head(5)
        .select("day", "dropped", "midday_mae_gw", "midday_error_gw", "peak_actual_gw")
    )
    feb = daily.filter(pl.col("day") == EVENT_DAY_FEB).select(
        "day", "peak_actual_gw", "midday_mae_gw", "midday_error_gw"
    )
    return _section(
        title="Item 6: days with no RTE day-ahead solar forecast",
        notes=(
            "Days on which `missing_rte_solar_days` finds the forecast zero or missing at every "
            "midday hour (2026, hourly ENTSO-E generation as stamped), listed below. The tables "
            "use the normal winter days from 9 January 2026 (the first day on which the forecast "
            "is on time) to 5 December 2026, in December, January, and February, with 24 hours "
            "present. All days are used, weekdays and weekends (1 February 2026 is a Sunday). "
            "The error is the day-ahead forecast (zero where missing) minus the actual, over "
            "hours starting 10:00 to 14:00 UTC (midday)."
        ),
        body=[
            "Days with no forecast: " + ", ".join(str(day) for day in dropped),
            "",
            "1 February 2026:",
            "",
            _table(frame=feb),
            "",
            (
                "The five largest midday mean absolute errors among the normal days, with the "
                "days that have no forecast included:"
            ),
            "",
            _table(frame=largest),
            "",
            "Mean midday absolute error of the normal days, without and with 1 February:",
            "",
            _table(frame=pl.DataFrame(rows)),
        ],
    )


# ---------------------------------------------------------------------------------------------
# Items 7 and 8: labels and row counts
# ---------------------------------------------------------------------------------------------


def row_count_sections() -> list[str]:
    """Return the sections for items 7 and 8: every ENTSO-E file's rows against its time range."""
    rows = []
    for path in sorted(ENTSOE_DIR.glob("*.csv")) + sorted(PRICES_DIR.glob("*.csv")):
        frame = pl.read_csv(path, infer_schema_length=0)
        stamps = path.stem.rsplit("_", maxsplit=1)[1].split("-")
        start, end = (datetime.strptime(stamp, "%Y%m%d%H%M") for stamp in stamps)  # noqa: DTZ007
        try:
            _, step = utc_times(frame=frame, path=path)
        except ValueError as error:
            rows.append(
                {
                    "file": path.name,
                    "rows": frame.height,
                    "step_minutes": None,
                    "expected_rows": None,
                    "matches": f"no: {error}",
                }
            )
            continue
        expected = (end - start) // step
        rows.append(
            {
                "file": path.name,
                "rows": frame.height,
                "step_minutes": int(step.total_seconds() // 60),
                "expected_rows": expected,
                "matches": str(frame.height == expected),
            }
        )
    try:
        imbalance = read_imbalance(data_dir=STUDY_DIR)
        labels = (
            f"{imbalance.height} labels of the 2026 imbalance-price file checked against the "
            f"French local time derived from the UTC time; {imbalance.height} match "
            f"(`chart_prices.read_imbalance` raises on any difference)."
        )
    except ValueError as error:
        labels = f"The label check of the 2026 imbalance-price file failed: {error}"
    return [
        *_section(
            title="Items 7 and 8: every file holds as many rows as its time range",
            notes=(
                "Rows of each file against the number of intervals between the start and end "
                "stamps in the file name, at the cadence of the file's first label."
            ),
            body=[_table(frame=pl.DataFrame(rows))],
        ),
        *_section(title="Item 8: imbalance-price labels", notes=labels, body=[]),
    ]


# ---------------------------------------------------------------------------------------------
# Lag survey
# ---------------------------------------------------------------------------------------------


def lag_survey_sections() -> list[str]:
    """Return the sections that write `survey_lags` and `day_lags` to the report."""
    windows = survey_lags()
    eco = read_eco2mix_national()
    solar = read_generation(kind="SOLAR")
    load = read_entsoe_load_raw()
    pairs = (
        (
            "solar actual against eCO2mix solar",
            solar.select("time", pl.col("actual_gw").alias("value")).drop_nulls(),
            eco.select("time", pl.col("eco2mix_solar_gw").alias("value")).drop_nulls(),
            False,
        ),
        (
            "load actual against eCO2mix consumption",
            load.select("time", pl.col("entsoe_actual_gw").alias("value")).drop_nulls(),
            eco.select("time", pl.col("cons_def_gw").alias("value")).drop_nulls(),
            True,
        ),
    )
    counts = []
    for name, series, reference, changes in pairs:
        by_day = day_lags(series=series, reference=reference, use_changes=changes)
        counts.append(
            by_day.group_by(pl.col("day").dt.strftime("%Y-%m").alias("month"))
            .agg(
                pl.len().alias("days"),
                (pl.col("lag") == -1).sum().alias("days_lag_minus_1"),
                (pl.col("lag") == 1).sum().alias("days_lag_plus_1"),
            )
            .sort("month")
            .select(pl.lit(name).alias("comparison"), pl.all())
        )
    return [
        *_section(
            title="Lag survey: windows of whole-hour shifts against eCO2mix",
            notes=(
                "The output of `entsoe_check.survey_lags`: one row per window of at least three "
                "consecutive days on which a series fits eCO2mix better one hour away. A lag of -1 "
                "means the series is stamped one hour late."
            ),
            body=[_table(frame=windows)],
        ),
        *_section(
            title="Lag survey: days by month",
            notes=(
                "The output of `entsoe_check.day_lags` for two comparisons, counted by month. "
                "eCO2mix starts on 1 January 2024, so earlier months are absent."
            ),
            body=[_table(frame=pl.concat(counts))],
        ),
    ]


# ---------------------------------------------------------------------------------------------
# Basis
# ---------------------------------------------------------------------------------------------


def basis_sections() -> list[str]:
    """Return the sections on the level difference between eCO2mix and ENTSO-E in 2026."""
    entsoe_solar = read_generation(kind="SOLAR").select("time", entsoe_gw="actual_gw")
    entsoe_load = read_entsoe_load_raw().select("time", "entsoe_actual_gw")
    eco = read_eco2mix_national().select("time", "eco2mix_solar_gw", "cons_def_gw")
    prices = (
        read_day_ahead(data_dir=STUDY_DIR)
        .group_by(pl.col("time_utc").dt.truncate("1h").alias("time"))
        .agg(pl.col("day_ahead").mean().alias("price"))
    )
    window = pl.col("time").is_between(JAN_2026, SEPT_2026, closed="left")
    midday = pl.col("time").dt.hour().is_between(*MIDDAY)
    solar = (
        eco.join(entsoe_solar, on="time")
        .join(prices, on="time", how="left")
        .filter(window, midday)
        .drop_nulls(["eco2mix_solar_gw", "entsoe_gw"])
        .with_columns(non_positive_price=pl.col("price") <= 0.0)
    )
    monthly = (
        solar.group_by(_month().alias("month"))
        .agg(
            pl.len().alias("n_midday_hours"),
            (pl.col("eco2mix_solar_gw").sum() / pl.col("entsoe_gw").sum()).alias("ratio_all"),
            pl.col("eco2mix_solar_gw").mean().alias("eco2mix_mean_gw"),
            pl.col("entsoe_gw").mean().alias("entsoe_mean_gw"),
            (pl.col("eco2mix_solar_gw") - pl.col("entsoe_gw"))
            .mean()
            .alias("eco2mix_minus_entsoe_gw"),
        )
        .sort("month")
    )
    daily, _ = _solar_daily()
    normal_days = daily.filter(~pl.col("dropped"))["day"]
    winter_gap = (
        solar.filter(pl.col("time").dt.month().is_in([1, 2]))
        .with_columns(
            normal_solar_day=pl.col("time").dt.date().is_in(normal_days),
            gap_gw=pl.col("eco2mix_solar_gw") - pl.col("entsoe_gw"),
        )
        .group_by(_month().alias("month"), "normal_solar_day")
        .agg(pl.len().alias("n_midday_hours"), pl.col("gap_gw").mean().alias("mean_gap_gw"))
        .sort("month", "normal_solar_day")
    )
    split = (
        solar.group_by(_month().alias("month"), "non_positive_price")
        .agg(
            pl.len().alias("n"),
            (pl.col("eco2mix_solar_gw").sum() / pl.col("entsoe_gw").sum()).alias("ratio"),
        )
        .filter(pl.col("non_positive_price").is_not_null())
    )
    priced = split.filter(pl.col("non_positive_price")).select(
        "month",
        pl.col("n").alias("n_priced_at_or_below_zero"),
        pl.col("ratio").alias("ratio_priced"),
    )
    other = split.filter(~pl.col("non_positive_price")).select(
        "month", pl.col("n").alias("n_other"), pl.col("ratio").alias("ratio_other")
    )
    compared = (
        other.join(priced, on="month", how="left")
        .with_columns(
            ratio_priced=pl.when(pl.col("n_priced_at_or_below_zero") >= MIN_PRICED_HOURS).then(
                pl.col("ratio_priced")
            ),
        )
        .with_columns(difference=pl.col("ratio_priced") - pl.col("ratio_other"))
        .sort("month")
    )
    consumption = (
        eco.join(entsoe_load, on="time")
        .filter(window)
        .drop_nulls(["cons_def_gw", "entsoe_actual_gw"])
        .with_columns(difference_gw=pl.col("cons_def_gw") - pl.col("entsoe_actual_gw"))
        .group_by(_month().alias("month"))
        .agg(
            pl.col("difference_gw").mean().alias("all_hours_gw"),
            pl.col("difference_gw").filter(midday).mean().alias("midday_gw"),
            pl.len().alias("n_hours"),
            (pl.col("difference_gw").filter(midday) > 0.0).mean().alias("midday_share_above"),
        )
        .sort("month")
    )
    return [
        *_section(
            title="Basis: consolidated solar over ENTSO-E solar at midday, by month",
            notes=(
                "Ratio of the summed eCO2mix consolidated solar to the summed ENTSO-E solar over "
                "midday hours only (starts 10:00 to 14:00 UTC), January to August 2026. Means are "
                "in gigawatts; `eco2mix_minus_entsoe_gw` is the monthly mean of the hourly "
                "difference."
            ),
            body=[_table(frame=monthly)],
        ),
        *_section(
            title="Basis: January and February 2026 midday solar gap, all days and normal days",
            notes=(
                "Mean of eCO2mix consolidated solar minus ENTSO-E solar over midday hours "
                "(starts 10:00 to 14:00 UTC). `normal_solar_day` is true on the days of the "
                f"solar normal-day set of `report_solar.md` ({normal_days.len()} days from "
                "9 January 2026 to 5 December 2026 in December, January, and February, without the "
                "days with no RTE forecast) and false on every other day of the month."
            ),
            body=[_table(frame=winter_gap)],
        ),
        *_section(
            title="Basis: the ratio on hours priced at or below zero",
            notes=(
                "Same midday ratio on hours whose day-ahead price (mean of the hour's intervals) "
                f"is at or below zero, and on the other hours of the month. Months with fewer than "
                f"{MIN_PRICED_HOURS} such hours show no ratio for them."
            ),
            body=[_table(frame=compared)],
        ),
        *_section(
            title="Basis: consolidated consumption minus ENTSO-E actual load, by month",
            notes=(
                "Monthly mean of eCO2mix consolidated consumption minus ENTSO-E actual load, over "
                "all hours and over midday hours (starts 10:00 to 14:00 UTC), January to August "
                "2026, in gigawatts. `midday_share_above` is the share of midday hours with "
                "consolidated consumption above ENTSO-E's actual load."
            ),
            body=[_table(frame=consumption)],
        ),
    ]


# ---------------------------------------------------------------------------------------------
# Checks from the persona reviews
# ---------------------------------------------------------------------------------------------

PERSONA_FIRST_DAY: Final[date] = date(2026, 11, 15)
PERSONA_LAST_DAY: Final[date] = date(2026, 12, 9)
"""The days of the Météo-France checks: the first day of the station files to the day after the
event."""
BOOTSTRAP_DRAWS: Final[int] = 2000
PERSONA_SEED: Final[int] = 0
COLDEST_SHARE: Final[float] = 0.1
"""The coldest tenth of the normal days, by midday temperature."""
FOG_VISIBILITY_M: Final[float] = 1000.0
FOG_WEATHER_CODES: Final[tuple[int, int]] = (40, 49)
"""Present-weather codes 40 to 49 are fog, in WMO code table 4677."""
STATION_FORECAST_DAYS: Final[tuple[date, date]] = (date(2026, 11, 16), date(2026, 12, 5))
"""The weekdays on which `fit_demand.station_forecast_errors` compares the station forecasts."""
MF_DIR: Final[Path] = INPUTS_DIR / "meteo_france_hourly"
SATELLITE_AT_STATIONS: Final[Path] = (
    INPUTS_DIR / "satellite_at_stations" / "satellite_sarah3.parquet"
)


def _fixed(*, value: float, digits: int = 2) -> str:
    """Format a number with `digits` decimals, so the report prints no more or fewer."""
    return f"{value:.{digits}f}"


def _normal_midday_days(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return, per normal winter weekday, the midday mean error and temperature.

    A day counts if its normal-day flag holds, it falls before `NORMAL_DAYS_END`, RTE's load
    forecast exists on it (`missing_rte_load_days`), every hour of the midday window has a target
    and a forecast from ENTSO-E (`target_source` is `entsoe` and `rte_source` is
    `entsoe_day_ahead`), and a measured temperature. The window is the hours starting 10:00 to
    14:00 UTC.
    """
    dropped = missing_rte_load_days(frame=frame)
    return (
        frame.filter(
            pl.col("normal_winter_weekday")
            & (pl.col("paris_date") < NORMAL_DAYS_END)
            & ~pl.col("paris_date").is_in(dropped)
            & (pl.col("target_source") == "entsoe")
            & (pl.col("rte_source") == "entsoe_day_ahead")
            & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
        )
        .drop_nulls(["demand_gw", "rte_da_gw", "temperature"])
        .group_by("paris_date")
        .agg(
            (pl.col("demand_gw") - pl.col("rte_da_gw")).mean().alias("error_gw"),
            pl.col("temperature").mean().alias("temperature_c"),
            pl.len().alias("n_hours"),
        )
        .filter(pl.col("n_hours") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
        .sort("paris_date")
    )


def _event_midday(*, frame: pl.DataFrame, day: date) -> tuple[float, float]:
    """Return an event day's midday mean error (GW) and temperature (degrees Celsius)."""
    row = (
        frame.filter(
            (pl.col("paris_date") == day) & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
        )
        .drop_nulls(["demand_gw", "rte_da_gw", "temperature"])
        .select(
            (pl.col("demand_gw") - pl.col("rte_da_gw")).mean().alias("error"),
            pl.col("temperature").mean().alias("temperature"),
        )
    )
    return float(row["error"][0]), float(row["temperature"][0])


def _week_bootstrap_slope(*, days: pl.DataFrame) -> tuple[float, float, float]:
    """Return the OLS slope of error on temperature and its 95% interval over resampled ISO weeks.

    Whole ISO weeks are drawn with replacement `BOOTSTRAP_DRAWS` times (generator seed
    `PERSONA_SEED`), and the slope is refitted on the days of the drawn weeks.
    """
    temperature = days["temperature_c"].to_numpy()
    error = days["error_gw"].to_numpy()
    weeks = iso_week_key(dates=days["paris_date"])
    unique, inverse = np.unique(weeks, return_inverse=True)
    members = [np.flatnonzero(inverse == index) for index in range(len(unique))]
    generator = np.random.default_rng(PERSONA_SEED)

    def slope(*, rows: np.ndarray) -> float:
        return float(np.polyfit(temperature[rows], error[rows], 1)[0])

    draws = np.empty(BOOTSTRAP_DRAWS)
    for draw in range(BOOTSTRAP_DRAWS):
        chosen = generator.integers(0, len(unique), size=len(unique))
        draws[draw] = slope(rows=np.concatenate([members[index] for index in chosen]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return slope(rows=np.arange(len(error))), float(low), float(high)


def midday_bias_section(*, frame: pl.DataFrame, baseline_days: list[date]) -> list[str]:
    """Return the section on RTE's usual midday error against the temperature, and the events."""
    days = _normal_midday_days(frame=frame)
    n_days = days.height
    left_out = sorted(set(baseline_days) - set(days["paris_date"].to_list()))
    n_cold = round(COLDEST_SHARE * n_days)
    coldest = days.sort("temperature_c").head(n_cold)
    cut = float(coldest["temperature_c"].max())  # ty: ignore[invalid-argument-type]
    bias_all = float(days["error_gw"].mean())  # ty: ignore[invalid-argument-type]
    bias_cold = float(coldest["error_gw"].mean())  # ty: ignore[invalid-argument-type]
    slope, low, high = _week_bootstrap_slope(days=days)
    intercept = float(
        np.polyfit(days["temperature_c"].to_numpy(), days["error_gw"].to_numpy(), 1)[1]
    )
    summary = [
        {"statistic": "normal winter weekdays (n days)", "value": str(n_days)},
        {"statistic": "mean error over all days (GW)", "value": _fixed(value=bias_all)},
        {
            "statistic": "coldest tenth: n days, midday temperature at or below (degrees C)",
            "value": f"{n_cold}, {_fixed(value=cut)}",
        },
        {"statistic": "mean error over the coldest tenth (GW)", "value": _fixed(value=bias_cold)},
        {
            "statistic": "OLS slope of error on temperature (GW per degree C), 95% interval",
            "value": (
                f"{_fixed(value=slope, digits=3)} "
                f"({_fixed(value=low, digits=3)} to {_fixed(value=high, digits=3)})"
            ),
        },
    ]
    events = []
    for day in EVENT_DATES:
        error, temperature = _event_midday(frame=frame, day=day)
        fitted = intercept + slope * temperature
        events.append(
            {
                "day": str(day),
                "midday_temperature_c": _fixed(value=temperature),
                "midday_error_gw": _fixed(value=error),
                "fitted_bias_gw": _fixed(value=fitted),
                "error_minus_all_days_bias_gw": _fixed(value=error - bias_all),
                "error_minus_coldest_tenth_bias_gw": _fixed(value=error - bias_cold),
                "error_minus_fitted_bias_gw": _fixed(value=error - fitted),
            }
        )
    return _section(
        title="Persona check A: RTE's usual midday error on cold days",
        notes=(
            "Per Paris day, the mean of measured demand minus RTE's day-ahead forecast and the "
            "mean measured temperature over the hours starting 10:00 to 14:00 UTC, on the normal "
            "winter weekdays before 6 December 2026 whose midday target and forecast are both "
            "ENTSO-E's (`target_source` `entsoe`, `rte_source` `entsoe_day_ahead`), without the "
            "days that `missing_rte_load_days` finds. The coldest tenth is the days with the "
            "lowest midday temperature (the count is rounded). The interval resamples whole ISO "
            f"weeks {BOOTSTRAP_DRAWS:,} times (generator seed {PERSONA_SEED}) and "
            "refits the slope. "
            f"Of the {len(baseline_days)} days of `explain_demand_miss.py`'s R1, this set leaves "
            f"out {', '.join(str(day) for day in left_out)}: each lacks a measured midday "
            "temperature or has a midday hour whose target is not ENTSO-E's."
        ),
        body=[_table(frame=pl.DataFrame(summary)), "", _table(frame=pl.DataFrame(events))],
    )


def size_rule_section(*, context: Context) -> list[str]:
    """Return the section that recounts the size rule's hours above the band, by bias used.

    The rule is `explain_demand_miss.d1b_temperature`'s: ARPEGE's day-ahead implied curve and the
    Part A bracket make a band at each hour from 08:00 to 18:00 UTC. The band is rebuilt from the
    per-hour slopes, and the function raises if the rebuilt curve differs from the page's.
    """
    mon = context.extras["curves"][f"{ARPEGE}_mon"]  # ty: ignore[invalid-argument-type, not-subscriptable]
    thermo_low, thermo_high = context.extras["thermo"]  # ty: ignore[not-iterable]
    base_all = context.extras["base_r1"]
    matrix = context.extras["matrix_err_r1"]
    r1_days = context.row_sets["R1"].dates
    column = f"terr__{ARPEGE}__d1__pop"
    terr = day_hour_matrix(frame=context.frame, column=column, days=r1_days)
    monday_terr = day_hour_matrix(
        frame=context.frame.filter(pl.col("udate") == MONDAY), column=column, days=[MONDAY]
    )[0]
    slopes = per_hour_slopes(
        error=matrix,  # ty: ignore[invalid-argument-type]
        regressor=terr,
        weights=context.draws["R1"],
    ).slopes[0]
    if not np.allclose(
        slopes * (monday_terr - hour_means(matrix=terr)),
        mon["implied_draws"][0],
        equal_nan=True,
    ):
        raise RuntimeError("The rebuilt band differs from explain_demand_miss.d1b_temperature's.")
    temperature = window_mean(
        matrix=day_hour_matrix(frame=context.frame, column="temperature", days=r1_days),
        window=MIDDAY_HOURS,
    )
    n_measured = int(np.isfinite(temperature).sum())
    n_cold = round(COLDEST_SHARE * n_measured)
    cold_rows = np.argsort(temperature)[:n_cold]  # NaN sorts last
    hours = slice(TRACKING_HOURS[0], TRACKING_HOURS[1] + 1)
    midday = slice(MIDDAY_HOURS[0], MIDDAY_HOURS[1] + 1)
    cold_load = hour_means(matrix=matrix[cold_rows])  # ty: ignore[not-subscriptable]
    cases = (
        ("all-day bias (as in the page)", base_all, hour_means(matrix=terr), len(r1_days)),
        (
            "coldest-tenth load bias, all-day temperature anomaly",
            cold_load,
            hour_means(matrix=terr),
            n_cold,
        ),
        (
            "coldest tenth for both",
            cold_load,
            hour_means(matrix=terr[cold_rows]),
            n_cold,
        ),
    )
    rows = []
    for label, base, terr_base, n_days in cases:
        excess = mon["excess"] + base_all - base  # ty: ignore[unsupported-operator]
        anomaly = monday_terr - terr_base
        parts = [
            slopes[hours] * anomaly[hours],
            thermo_low * anomaly[hours],
            thermo_high * anomaly[hours],
        ]
        low, high = np.minimum.reduce(parts), np.maximum.reduce(parts)
        curve = excess[hours]
        rows.append(
            {
                "bias used": label,
                "n_days_in_bias": n_days,
                "hours": curve.size,
                "hours_above_band_top": int((curve > high).sum()),
                "hours_inside_band": int(((curve >= low) & (curve <= high)).sum()),
                "midday_excess_gw": _fixed(value=float(excess[midday].mean())),
                "midday_arpege_anomaly_c": _fixed(value=float(anomaly[midday].mean())),
            }
        )
    return _section(
        title="Persona check A: Monday's excess against the band, by bias",
        notes=(
            "Monday 7 December's hourly error (measured minus RTE) minus the mean error at the "
            "same UTC hour over the baseline days `R1` of `explain_demand_miss.py` (all-day bias), "
            "or "
            f"over the coldest tenth of those days by midday temperature (the {n_cold} coldest of "
            f"the {n_measured} R1 days with a measured temperature). The band is the range of "
            "ARPEGE d1's implied curve and of the Part A thermosensitivity bracket, hours "
            "starting 08:00 to 18:00 UTC (11 hours). The third row also measures ARPEGE's "
            "temperature-error anomaly from the coldest tenth, so both baselines use the same "
            "days."
        ),
        body=[_table(frame=pl.DataFrame(rows))],
    )


def _midday_start(*, label: pl.Expr) -> pl.Expr:
    """Return the hour start of an hour-end label (Météo-France and Open-Meteo radiation)."""
    return label - pl.duration(hours=1)


def _paris_day(*, start: pl.Expr) -> pl.Expr:
    """Return the Paris date of a naive UTC hour start."""
    return start.dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Paris").dt.date()


def _midday_filter(*, start: pl.Expr) -> pl.Expr:
    """Return a mask of hour starts from 10:00 to 14:00 UTC, from the first to the last day."""
    return (
        start.dt.hour().is_between(*MIDDAY_HOURS)
        & (_paris_day(start=start) >= PERSONA_FIRST_DAY)
        & (_paris_day(start=start) <= PERSONA_LAST_DAY)
    )


def _visibility_shares(*, shift_hours: int, name: str) -> pl.DataFrame:
    """Return, per Paris day, the percentage of midday station-hours with visibility below 1,000 m.

    Args:
        shift_hours: Hours subtracted from each file label before the midday window is applied.
        name: The share column's name.

    Returns:
        Columns `day` and `name`.
    """
    return (
        pl.scan_parquet(MF_DIR / "H_*.parquet")
        .select("time", "VV")
        .drop_nulls("VV")
        .with_columns(start=pl.col("time") - pl.duration(hours=shift_hours))
        .filter(_midday_filter(start=pl.col("start")))
        .group_by(_paris_day(start=pl.col("start")).alias("day"))
        .agg(((pl.col("VV") < FOG_VISIBILITY_M).mean() * 100.0).alias(name))
        .collect()
    )


def fog_section() -> list[str]:
    """Return the section on fog against low cloud at Météo-France's stations."""
    stations = (
        pl.scan_parquet(MF_DIR / "H_*.parquet")
        .select("NUM_POSTE", "time", "VV", "WW")
        .with_columns(start=pl.col("time"))
        .filter(_midday_filter(start=pl.col("start")))
        .with_columns(day=_paris_day(start=pl.col("start")))
        .collect()
    )
    visibility = stations.drop_nulls("VV").with_columns(foggy=pl.col("VV") < FOG_VISIBILITY_M)
    by_day = (
        visibility.group_by("day")
        .agg(
            pl.col("NUM_POSTE").n_unique().alias("n_stations_reporting_visibility"),
            pl.len().alias("n_station_hours_visibility"),
            (pl.col("foggy").mean() * 100.0).alias("share_below_1000_m_pct"),
            pl.col("NUM_POSTE").filter(pl.col("foggy")).n_unique().alias("n_stations_below"),
        )
        .join(
            stations.drop_nulls("WW")
            .group_by("day")
            .agg(
                pl.len().alias("n_station_hours_ww"),
                (pl.col("WW").is_between(*FOG_WEATHER_CODES).mean() * 100.0).alias(
                    "share_ww_40_to_49_pct"
                ),
            ),
            on="day",
            how="left",
        )
        .join(
            _visibility_shares(shift_hours=1, name="share_below_1000_m_labels_11_to_15_pct"),
            on="day",
            how="left",
        )
        .sort("day")
        .select(
            "day",
            "n_stations_reporting_visibility",
            "n_station_hours_visibility",
            "share_below_1000_m_pct",
            "n_stations_below",
            "n_station_hours_ww",
            "share_ww_40_to_49_pct",
            "share_below_1000_m_labels_11_to_15_pct",
        )
    )
    return _section(
        title="Persona check B: fog at Météo-France's stations at midday",
        notes=(
            "Hourly station files (`inputs/meteo_france_hourly`), UTC. `VV` (visibility, metres) "
            "and `WW` (present weather) are spot readings, so the file's hour label is taken as "
            "the time of the reading and is not shifted: the hours are the labels 10:00 to 14:00 "
            "UTC. (The radiation `GLO` is an hourly total that ends at its label, so check C "
            "subtracts one hour from its labels.) The column "
            "`share_below_1000_m_labels_11_to_15_pct` reads the labels 11:00 to 15:00 instead, "
            "the readings at the end of each hour of the window. Paris days 15 November to "
            "9 December 2026. Shares are of the station-hours that report the column, in "
            "percent. Fog is visibility below 1,000 m; `WW` 40 to 49 are the fog codes."
        ),
        body=[_table(frame=by_day, digits=1)],
    )


def satellite_section() -> list[str]:
    """Return the section that compares SARAH-3 with Météo-France's pyranometers."""
    station = (
        pl.scan_parquet(MF_DIR / "H_*.parquet")
        .select("NUM_POSTE", "time", "glo_w_m2")
        .drop_nulls("glo_w_m2")
        .collect()
    )
    satellite = pl.read_parquet(SATELLITE_AT_STATIONS).select(
        "NUM_POSTE", "time", pl.col("shortwave_radiation").alias("sarah3_w_m2")
    )
    joined = (
        station.join(satellite, on=["NUM_POSTE", "time"])
        .drop_nulls("sarah3_w_m2")
        .with_columns(start=_midday_start(label=pl.col("time")))
        .filter(_midday_filter(start=pl.col("start")))
        .with_columns(day=_paris_day(start=pl.col("start")))
    )
    by_day = (
        joined.group_by("day")
        .agg(
            pl.col("NUM_POSTE").n_unique().alias("n_stations"),
            pl.len().alias("n_station_hours"),
            pl.col("glo_w_m2").mean().round(0).alias("station_w_m2"),
            pl.col("sarah3_w_m2").mean().round(0).alias("sarah3_w_m2"),
            (pl.col("sarah3_w_m2") - pl.col("glo_w_m2"))
            .mean()
            .round(0)
            .alias("sarah3_minus_station_w_m2"),
        )
        .sort("day")
        .with_columns(
            pl.col("station_w_m2", "sarah3_w_m2", "sarah3_minus_station_w_m2").cast(pl.Int64)
        )
    )
    return _section(
        title="Persona check C: SARAH-3 against Météo-France's pyranometers",
        notes=(
            "Station global radiation `GLO` (J/cm² in the hour ending at the label, times 10,000 "
            "over 3,600 for W/m²) joined with SARAH-3 shortwave radiation read at the same "
            "stations (`inputs/satellite_at_stations`) on the same hour-end label, so both are "
            "moved to the hour start by subtracting one hour. Hours starting 10:00 to 14:00 UTC, "
            "Paris days 15 November to 8 December 2026 (SARAH-3 at the stations ends at 00:00 "
            "UTC on 9 December), stations with a station reading and a "
            "SARAH-3 value in the hour."
        ),
        body=[_table(frame=by_day, digits=0)],
    )


def arpege_reading_section(*, frame: pl.DataFrame) -> list[str]:
    """Return the section that compares each weather model read at regional points and stations."""
    stations = pl.read_csv(STUDY_DIR / "table_demand_a_station_forecast_errors.csv").filter(
        pl.col("date").str.to_date() == EVENT_DATES[0]
    )
    midday = frame.filter(
        pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
        & pl.col("paris_date").is_between(*STATION_FORECAST_DAYS)
        & (pl.col("paris_date").dt.weekday() <= 5)
    )
    rows = []
    for model in ("analysis", *DEMAND_MODELS):
        column = "analysis_temperature" if model == "analysis" else f"d1__{model}__temperature"
        daily = (
            midday.drop_nulls([column, "temperature"])
            .group_by("paris_date")
            .agg(
                (pl.col(column) - pl.col("temperature")).mean().alias("error"), pl.len().alias("n")
            )
            .filter(pl.col("n") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
        )
        station_row = stations.filter(pl.col("model") == model)
        mean_error = float(daily["error"].mean())  # ty: ignore[invalid-argument-type]
        rows.append(
            {
                "model": model,
                "regional_points_mean_error_c": _fixed(value=mean_error) if daily.height else "",
                "regional_points_n_days": daily.height,
                "stations_mean_error_c": _fixed(value=float(station_row["reference_mean_c"][0]))
                if station_row.height
                else "",
                "stations_n_days": int(station_row["reference_n_days"][0])
                if station_row.height
                else "",
            }
        )
    return _section(
        title="Persona check D: weather models read at the regional points and at the stations",
        notes=(
            "Mean over the weekdays 16 November to 5 December 2026 (the days of "
            "`fit_demand.station_forecast_errors`; the station-read set covers only these days) "
            "of the midday (hours starting 10:00 to 14:00 UTC) day-ahead temperature forecast "
            "minus the measured temperature, in degrees Celsius. The regional-point value is "
            "population weighted over the 12 regional points "
            "(`demand_inputs.parquet`) and the station value is population weighted over the "
            "stations (`table_demand_a_station_forecast_errors.csv`). `analysis` is ECMWF "
            "IFS's freshest run as Open-Meteo's historical-forecast archive serves it, a "
            "short-range forecast rather than an analysis."
        ),
        body=[_table(frame=pl.DataFrame(rows))],
    )


def persona_sections() -> list[str]:
    """Return the four sections that the persona reviews asked for."""
    frame = read_demand_inputs()
    context = run_analysis(data_dir=STUDY_DIR)
    baseline_days = context.row_sets["R1"].dates
    return [
        "# Checks from the persona reviews",
        "",
        *midday_bias_section(frame=frame, baseline_days=baseline_days),
        *size_rule_section(context=context),
        *fog_section(),
        *satellite_section(),
        *arpege_reading_section(frame=frame),
    ]


def main() -> None:
    """Write `report_data_problems.md` and print it."""
    lines = [
        "# Data-problem checks for the page's list of corrected input problems",
        "",
        (
            "Every number is recomputed from the raw files as stamped. See the module docstring of "
            "`data_problem_checks.py` for the methods."
        ),
        "",
    ]
    for build in (
        load_sections,
        solar_timing_sections,
        forecast_error_section,
        consolidated_stamp_section,
        missing_forecast_sections,
        row_count_sections,
        lag_survey_sections,
        basis_sections,
        persona_sections,
    ):
        lines += build()
    REPORT_PATH.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
