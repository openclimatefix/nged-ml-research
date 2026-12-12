"""Draw the study page's headline, demand, and solar figures from the study's saved tables.

Four figures, each written as an optimised SVG and a PNG preview:

1. `fig-headline`: demand, solar, and wind, 1 to 9 December 2026, measured against RTE's day-ahead
   forecast, with the normal range of RTE's day-ahead error drawn around the forecast.
2. `fig-demand-part-a`: Monday 7 and Tuesday 8 December, our toy demand model given the weather that
   was measured, and its midday error against RTE's on normal winter weekdays.
3. `fig-demand-part-b`: the same two days with our toy day-ahead demand forecast and its error band,
   and a leaderboard of the weather inputs.
4. `fig-solar-part-c`: the same two days for solar, and a leaderboard of the weather inputs. It
needs
   the output of `fit_solar.py`, so `--skip-solar` leaves it out.

Every number a figure prints is read from the study's tables or computed from its saved forecasts:
none is typed here. Times are UTC, and the hour of an hourly value is the hour it starts.

Run, with the study's folder on `PYTHONPATH` and the study's environment variables set:

```bash
uv run python studies/france_dec_2026_misses/chart_results.py \
    --data-dir "$S" --output-dir <folder> --figtext-path <markdown file> [--skip-solar]
```
"""

import argparse
import subprocess
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, NamedTuple

import altair as alt
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from france_demand_shared import (
    EVENT_DATES,
    MIDDAY_HOURS,
    NORMAL_DAYS_END,
    missing_rte_load_days,
    missing_rte_solar_days,
)
from studies.charts import CONTENT_WIDTH_PX

FIRST_DAY: Final[date] = date(2026, 12, 1)
LAST_DAY: Final[date] = date(2026, 12, 9)
RTE_SOLAR_ALIGNED_FROM: Final[date] = date(2026, 1, 9)
"""ENTSO-E's copy of RTE's solar forecast is stamped one hour late before this day, so earlier days
leave the solar normal-day set (the same date as `fit_solar.RTE_SOLAR_ALIGNED_FROM`)."""
ARPEGE_D1_COLUMN: Final[str] = "d1__meteofrance_arpege_europe__temperature"
"""ARPEGE's temperature forecast from the day before, at the 12 region points, weighted by
population."""
ENTSOE_TARGET: Final[str] = "entsoe"
ENTSOE_FORECAST: Final[str] = "entsoe_day_ahead"
MIN_NORMAL_DAYS_PER_HOUR: Final[int] = 10
HOURS_PER_DAY: Final[int] = 24
PARIS_TIME_ZONE: Final[str] = "Europe/Paris"
FIRST_WEEKEND_ISO_DAY: Final[int] = 6
"""Polars numbers Monday 1 to Sunday 7, so a weekday has a number below 6."""
BAND_LOW: Final[float] = 0.05
BAND_HIGH: Final[float] = 0.95
BAND_TOLERANCE_GW: Final[float] = 1e-3
"""The residual band rebuilt here must match the study's saved event table to this."""
CHECK_TOLERANCE_GW: Final[float] = 0.01

GATE_ROW: Final[str] = "ENTSO-E days"
"""The row of the Part A gate table that the gate reads: the days on which the target and RTE's
forecast both come from ENTSO-E."""
PRIMARY_B: Final[dict[str, str | int]] = {
    "tier": 2,
    "lead": "d2",
    "arm": "mean_all",
    "weighting": "unweighted",
    "variant": "no_tempo",
    "setting": "primary",
}
"""The primary Part B forecast: tier 2, two days ahead, the mean of three weather models."""
LEADERBOARD_SCOPE: Final[str] = "entsoe_days"
"""The scope that the Part B report calls the headline scope."""
LEADERBOARD_ARMS: Final[tuple[str, ...]] = (
    "ifs_with_icon_eu",
    "icon_eu",
    "ecmwf_ifs025",
    "mean_all",
    "meteofrance_arpege_europe",
)
"""The weather inputs of the tier 2, two-days-ahead leaderboard. The arm `best_two` is the same row
as `ifs_with_icon_eu` there, so it is left out."""
SOLAR_PRIMARY: Final[dict[str, str]] = {
    "group": "all",
    "lead": "d2",
    "arm": "mean_all",
    "train_lead": "d2",
    "setting": "primary",
}
"""The primary solar forecast, as named in `fit_solar.PRIMARY`."""
SOLAR_SCOPE: Final[str] = "all scored days"

ARM_LABELS: Final[dict[str, str]] = {
    "ifs_with_icon_eu": "Mean of IFS and ICON-EU",
    "icon_eu": "ICON-EU",
    "ecmwf_ifs025": "IFS",
    "mean_all": "Mean of IFS, ICON-EU, and ARPEGE",
    "meteofrance_arpege_europe": "ARPEGE",
}
SOLAR_ARM_LABELS: Final[dict[str, str]] = {
    "mean_all": "Mean of five weather models",
    "mean_d2_members": "Mean of the weather models with two-day data",
    "best_two_d2": "Mean of ICON-EU and GFS",
    "ifs_with_icon_eu": "Mean of IFS and ICON-EU",
    "icon_eu": "ICON-EU",
    "ecmwf_ifs025": "IFS",
    "meteofrance_arpege_europe": "ARPEGE",
    "ecmwf_aifs025_single": "AIFS",
    "gfs_seamless": "GFS",
}
WEATHER_GLOSSARY: Final[str] = (
    "IFS is the global weather model of the European Centre for Medium-Range Weather Forecasts "
    "(ECMWF), ICON-EU is the German weather service's model for Europe, and ARPEGE is "
    "Météo-France's global weather model."
)
SOLAR_GLOSSARY: Final[str] = (
    WEATHER_GLOSSARY[:-1]
    + ". AIFS is ECMWF's machine-learning weather model, and GFS is the United States "
    "National Weather Service's global weather model."
)
LEAD_REASON: Final[str] = (
    "(not one day ahead, because a one-day-ahead forecast may come from a run later than RTE "
    "could have used)"
)
NORMAL_WEEKDAYS: Final[str] = (
    "Normal winter weekdays are Monday-to-Friday days from December to February, from January "
    "2024 to 4 December 2026, outside public holidays, bridge days, and 24 December to 1 January"
)
INTERVAL_NOTE: Final[str] = (
    "Each 95% interval comes from resampling whole calendar weeks of those days 2,000 times."
)

MEASURED: Final[str] = "Measured (ENTSO-E)"
RTE_FORECAST: Final[str] = "RTE's day-ahead forecast"
TOY_DEMAND_V4: Final[str] = "Our toy demand model given measured weather (version 4, revised)"
TOY_DEMAND_ORIGINAL: Final[str] = "Our toy demand model given measured weather (version 3, planned)"
TOY_DEMAND_DAY_AHEAD: Final[str] = "Our toy demand forecast"
TOY_SOLAR: Final[str] = "Our toy solar forecast"
MEASURED_TEMPERATURE: Final[str] = "Measured temperature"
ARPEGE_TEMPERATURE: Final[str] = "ARPEGE's day-ahead temperature forecast"
NORMAL_RANGE: Final[str] = "Normal range around RTE's forecast"
TOY_BAND: Final[str] = "Our toy forecast's 5th-to-95th-percentile band"
EVENT_SHADE: Final[str] = "Monday 7 and Tuesday 8 December, the days studied"

SOLID: Final[list[int]] = [1, 0]
DASHED: Final[list[int]] = [6, 4]
DOTTED: Final[list[int]] = [2, 3]
BAND_OPACITY: Final[float] = 0.8
EVENT_SHADE_COLOUR: Final[str] = ocf.GREY_3
INK: Final[str] = ocf.BLACK_1
DOT_LABEL: Final[str] = "Dot: difference from RTE"
BAR_LABEL: Final[str] = "Bar: 95% interval"
ZERO_LABEL: Final[str] = "Line: same error as RTE"
DOT_SIZE: Final[int] = 90
BAR_SYMBOL: Final[str] = "M-1,0L1,0M-1,-0.5L-1,0.5M1,-0.5L1,0.5"
"""A bar with a cap at each end, as a Vega symbol path."""

WIDTH: Final[int] = CONTENT_WIDTH_PX - 110
DOT_WIDTH: Final[int] = CONTENT_WIDTH_PX - 290
TITLE_LINE: Final[int] = 100
DOT_X_TITLE_LINE: Final[int] = 62
"""Characters that fit one line of a dot panel's axis title at the panel's width."""
SUBTITLE_LINE: Final[int] = 118
HEIGHT_HEADLINE: Final[int] = 130
HEIGHT_DAY: Final[int] = 135
DOT_ROW_HEIGHT: Final[int] = 32
SVGO: Final[tuple[str, ...]] = (
    "npx",
    "svgo@4",
    "--multipass",
    "--precision=1",
    "--final-newline",
)

PanelKind = Literal["demand", "solar", "wind"]


class Line(NamedTuple):
    """One drawn line: its legend label and how it looks."""

    label: str
    colour: str
    dash: list[int]
    width: float


class Figure(NamedTuple):
    """A finished chart, with every piece of text it prints, for the figure-text file."""

    name: str
    chart: alt.ConcatChart
    title: str
    subtitle: str
    texts: list[str]


# ---------------------------------------------------------------------------------------------
# Reading the study's files.
# ---------------------------------------------------------------------------------------------


def read_table(*, data_dir: Path, name: str) -> pl.DataFrame:
    """Read one of the study's CSV tables, and raise if the file is missing."""
    path = data_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the script that writes it first")
    return pl.read_csv(path)


def read_demand_inputs(*, data_dir: Path) -> pl.DataFrame:
    """Read the measured demand, RTE's forecast, and the normal-day flags of every hour.

    `normal_winter_weekend` mirrors `normal_winter_weekday` for Saturdays and Sundays: a Paris day
    in December, January, or February that is not a public holiday, not 24 December to 1 January,
    not an event day, and has all 24 hours with both the target and RTE's forecast.
    """
    frame = pl.read_parquet(
        data_dir / "demand_inputs.parquet",
        columns=[
            "time",
            "paris_date",
            "demand_gw",
            "rte_da_gw",
            "normal_winter_weekday",
            "day_of_week",
            "holiday",
            "christmas_period",
            "is_event_day",
            "target_source",
            "rte_source",
            "temperature",
            ARPEGE_D1_COLUMN,
        ],
    )
    complete = (pl.col("demand_gw").is_not_null() & pl.col("rte_da_gw").is_not_null()).sum().over(
        "paris_date"
    ) == HOURS_PER_DAY
    return frame.with_columns(
        normal_winter_weekend=complete
        & (pl.col("day_of_week") >= FIRST_WEEKEND_ISO_DAY)
        & pl.col("paris_date").dt.month().is_in([12, 1, 2])
        & (pl.col("holiday") == 0)
        & ~pl.col("christmas_period")
        & ~pl.col("is_event_day")
    )


def read_entsoe(*, data_dir: Path) -> pl.DataFrame:
    """Read ENTSO-E's hourly solar and wind generation, with RTE's day-ahead forecasts."""
    return pl.read_parquet(
        data_dir / "entsoe_hourly.parquet",
        columns=["time", "solar_da_gw", "solar_actual_gw", "wind_da_gw", "wind_actual_gw"],
    )


def float_cell(*, table: pl.DataFrame, where: Mapping[str, object], column: str) -> float:
    """Return one number of a table, and raise unless exactly one row matches."""
    rows = table.filter(*[pl.col(key) == value for key, value in where.items()])
    if rows.height != 1:
        raise ValueError(f"{rows.height} rows of the table match {where}, not 1")
    return float(rows[column].item())


# ---------------------------------------------------------------------------------------------
# Building each figure's data.
# ---------------------------------------------------------------------------------------------


def normal_error_quantiles(*, errors: pl.DataFrame) -> pl.DataFrame:
    """Return the 5th and 95th percentile of the error of each UTC hour of the day.

    Args:
        errors: Columns `time` and `error_gw`, one row per hour of a normal day.

    Returns:
        Columns `hour`, `low_gw`, `high_gw`, and `n_days`.

    Raises:
        ValueError: If an hour of the day has fewer than `MIN_NORMAL_DAYS_PER_HOUR` days.
    """
    quantiles = (
        errors.drop_nulls("error_gw")
        .group_by(hour=pl.col("time").dt.hour())
        .agg(
            pl.col("error_gw").quantile(BAND_LOW).alias("low_gw"),
            pl.col("error_gw").quantile(BAND_HIGH).alias("high_gw"),
            pl.len().alias("n_days"),
        )
        .sort("hour")
    )
    fewest_days = int(quantiles["n_days"].min())  # ty: ignore[invalid-argument-type]
    if quantiles.height != HOURS_PER_DAY or fewest_days < MIN_NORMAL_DAYS_PER_HOUR:
        raise ValueError(f"too few normal days for a band:\n{quantiles}")
    return quantiles


def paris_date(*, time: pl.Expr) -> pl.Expr:
    """Return the Paris calendar day of a naive UTC time, the day the normal-day flags use."""
    return time.dt.replace_time_zone("UTC").dt.convert_time_zone(PARIS_TIME_ZONE).dt.date()


class PanelSource(NamedTuple):
    """One headline panel's data: the hourly series, and the normal-day and all-day errors.

    `normal_errors` holds the normal winter weekdays, and `weekend_errors` the normal winter
    Saturdays and Sundays, which set the band on weekends.
    """

    hourly: pl.DataFrame
    normal_errors: pl.DataFrame
    weekend_errors: pl.DataFrame
    all_errors: pl.DataFrame


class MiddaySummary(NamedTuple):
    """Monday's midday error and the normal range of the midday error, measured minus forecast."""

    monday_gw: float
    low_gw: float
    high_gw: float
    n_days: int


def headline_sources(
    *, demand_inputs: pl.DataFrame, entsoe: pl.DataFrame
) -> dict[PanelKind, PanelSource]:
    """Build each headline panel's hourly series and its normal-day and all-day errors.

    The error is measured minus forecast, in gigawatts, for all three panels. The normal days are
    the normal winter weekdays, and separately the normal winter weekend days, of the study's demand
    inputs up to `NORMAL_DAYS_END`, so the event days and the days after them stay out. The demand
    set keeps the days whose measured demand and RTE's forecast both come from ENTSO-E, and drops
    the days on which RTE's load forecast is missing. The solar and wind sets keep the same days
    from `RTE_SOLAR_ALIGNED_FROM` on, because ENTSO-E's generation files cover 2026 only, and drop
    the days on which RTE's solar forecast is missing.

    Args:
        demand_inputs: The output of `read_demand_inputs`.
        entsoe: The output of `read_entsoe`.

    Returns:
        One `PanelSource` for each of demand, solar, and wind.
    """
    on_entsoe = (
        (pl.col("paris_date") < NORMAL_DAYS_END)
        & (pl.col("target_source") == ENTSOE_TARGET)
        & (pl.col("rte_source") == ENTSOE_FORECAST)
    )
    demand_errors = {}
    for flag in ("normal_winter_weekday", "normal_winter_weekend"):
        normal = demand_inputs.filter(pl.col(flag) & on_entsoe)
        dropped_demand = missing_rte_load_days(frame=normal)
        demand_errors[flag] = normal.filter(~pl.col("paris_date").is_in(dropped_demand)).select(
            "time", error_gw=pl.col("demand_gw") - pl.col("rte_da_gw")
        )
    generation = entsoe.join(
        demand_inputs.select(
            "time", "paris_date", "normal_winter_weekday", "normal_winter_weekend"
        ),
        on="time",
        how="left",
    )
    solar_check = generation.select(
        day=pl.col("time").dt.date(),
        start_hour=pl.col("time").dt.hour(),
        rte_da_gw=pl.col("solar_da_gw"),
        entsoe_actual_gw=pl.col("solar_actual_gw"),
    )
    dropped_solar = missing_rte_solar_days(frame=solar_check)
    generation_kept = (
        (pl.col("paris_date") >= RTE_SOLAR_ALIGNED_FROM)
        & (pl.col("paris_date") < NORMAL_DAYS_END)
        & ~pl.col("paris_date").is_in(dropped_solar)
    )
    generation_normal = {
        flag: generation.filter(pl.col(flag).fill_null(value=False) & generation_kept)
        for flag in ("normal_winter_weekday", "normal_winter_weekend")
    }
    sources: dict[PanelKind, PanelSource] = {}
    for name, measured, forecast in (
        ("demand", "demand_gw", "rte_da_gw"),
        ("solar", "solar_actual_gw", "solar_da_gw"),
        ("wind", "wind_actual_gw", "wind_da_gw"),
    ):
        base = demand_inputs if name == "demand" else entsoe
        error = pl.col(measured) - pl.col(forecast)
        if name == "demand":
            weekday, weekend = (
                demand_errors["normal_winter_weekday"],
                demand_errors["normal_winter_weekend"],
            )
        else:
            weekday, weekend = (
                generation_normal[flag].select("time", error_gw=error)
                for flag in ("normal_winter_weekday", "normal_winter_weekend")
            )
        sources[name] = PanelSource(
            hourly=base.select("time", measured=measured, forecast=forecast),
            normal_errors=weekday,
            weekend_errors=weekend,
            all_errors=base.select("time", error_gw=error),
        )
    return sources


def headline_frame(*, sources: dict[PanelKind, PanelSource]) -> pl.DataFrame:
    """Build the long frame of the headline figure: three panels, hourly, 1 to 9 December.

    The band of each panel is RTE's day-ahead forecast plus the 5th and 95th percentile of its own
    error (measured minus forecast) at the same UTC hour: on weekdays, over the normal winter
    weekdays of `headline_sources`, and on Saturdays and Sundays, over its normal winter weekends.

    Args:
        sources: The output of `headline_sources`.

    Returns:
        Columns `panel`, `time`, `day`, `measured`, `forecast`, `band_low`, `band_high`, and
        `n_normal_days`, in gigawatts. `n_normal_days` counts the weekday days.
    """
    parts = []
    window = (
        datetime.combine(FIRST_DAY, datetime.min.time()),
        datetime.combine(LAST_DAY + timedelta(days=1), datetime.min.time()),
    )
    for name, source in sources.items():
        weekday = paris_date(time=pl.col("time")).dt.weekday() < FIRST_WEEKEND_ISO_DAY
        quantiles = pl.concat(
            [
                normal_error_quantiles(errors=errors).with_columns(weekday=pl.lit(is_weekday))
                for errors, is_weekday in (
                    (source.normal_errors, True),
                    (source.weekend_errors, False),
                )
            ]
        )
        shown = (
            source.hourly.filter(pl.col("time") >= window[0], pl.col("time") < window[1])
            .with_columns(
                hour=pl.col("time").dt.hour(), day=pl.col("time").dt.date(), weekday=weekday
            )
            .join(quantiles, on=["weekday", "hour"], how="left")
            .with_columns(
                band_low=pl.col("forecast") + pl.col("low_gw"),
                band_high=pl.col("forecast") + pl.col("high_gw"),
                panel=pl.lit(name),
                n_normal_days=pl.col("n_days").filter(pl.col("weekday")).max(),
            )
            .select(
                "panel",
                "time",
                "day",
                "measured",
                "forecast",
                "band_low",
                "band_high",
                "n_normal_days",
            )
        )
        parts.append(shown)
    return pl.concat(parts)


def midday_summary(*, source: PanelSource) -> MiddaySummary:
    """Summarise a panel's midday error: Monday's, and the range of the normal days.

    The midday error of a day is the mean error over the hours starting 10:00 to 14:00 UTC. The
    range is the 5th to 95th percentile of those daily values on the same normal days as the band.

    Args:
        source: One panel of `headline_sources`.

    Returns:
        The summary.
    """

    def daily(errors: pl.DataFrame) -> pl.DataFrame:
        midday = errors.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
        return (
            midday.group_by(day=pl.col("time").dt.date())
            .agg(pl.col("error_gw").mean(), pl.col("error_gw").count().alias("n"))
            .filter(pl.col("n") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
        )

    normal = daily(source.normal_errors)["error_gw"].to_numpy()
    monday = daily(source.all_errors).filter(pl.col("day") == EVENT_DATES[0])["error_gw"]
    low, high = np.percentile(normal, [100 * BAND_LOW, 100 * BAND_HIGH])
    return MiddaySummary(
        monday_gw=float(monday.item()),
        low_gw=float(low),
        high_gw=float(high),
        n_days=len(normal),
    )


def side(*, value_gw: float) -> str:
    """Write a signed error as 'X GW above' or 'X GW below' (the forecast), to one decimal place."""
    return f"{abs(value_gw):.1f} GW {'above' if value_gw > 0 else 'below'}"


def midday_error(*, frame: pl.DataFrame, value: str) -> dict[date, float]:
    """Return the mean of actual minus `value` over the midday hours of each day in `frame`."""
    rows = frame.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
    daily = rows.group_by(day=pl.col("time").dt.date()).agg(
        (pl.col("actual_gw") - pl.col(value)).mean().alias("error_gw")
    )
    return dict(zip(daily["day"].to_list(), daily["error_gw"].to_list(), strict=True))


def part_a_frame(*, data_dir: Path) -> pl.DataFrame:
    """Build the hourly frame of the Part A figure for 7 and 8 December.

    The toy model is the `observed` arm: the demand model given the weather that was measured. It
    is seed-averaged. Both specifications are kept: version 4 (`base`) and the original
    (`as_planned`).

    Args:
        data_dir: The study data folder.

    Returns:
        Columns `time`, `hour`, `day_label`, `actual_gw`, `rte_da_gw`, `base_gw`, and
        `as_planned_gw`.
    """
    predictions = pl.read_parquet(data_dir / "predictions_demand_a.parquet").filter(
        (pl.col("stage") == "final")
        & (pl.col("setting") == "primary")
        & (pl.col("arm") == "observed")
        & pl.col("variant").is_in(["base", "as_planned"])
        & pl.col("time").dt.date().is_in(list(EVENT_DATES))
    )
    wide = (
        predictions.group_by("time", "variant")
        .agg(
            pl.col("pred_gw").mean().cast(pl.Float64), pl.col("actual_gw").first().cast(pl.Float64)
        )
        .pivot(on="variant", index=["time", "actual_gw"], values="pred_gw")
        .rename({"base": "base_gw", "as_planned": "as_planned_gw"})
        .sort("time")
    )
    rte = pl.read_parquet(data_dir / "demand_inputs.parquet", columns=["time", "rte_da_gw"]).filter(
        pl.col("time").dt.date().is_in(list(EVENT_DATES))
    )
    return day_labelled(frame=wide.join(rte, on="time", how="left"))


def day_labelled(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the UTC `hour` and a `day_label` such as 'Monday 7 December' to a frame with `time`."""
    return frame.with_columns(
        hour=pl.col("time").dt.hour().cast(pl.Int32),
        day_label=pl.col("time").dt.strftime("%A %-d %B"),
    )


def residual_band(*, data_dir: Path) -> pl.DataFrame:
    """Build the primary Part B forecast and its band for 7 and 8 December.

    The band is the point forecast plus the 5th and 95th percentile of the same forecast's own
    earlier out-of-sample residuals (measured minus forecast), by hour-of-day group, with an
    expanding
    window, exactly as `fit_demand.residual_band` builds it. The midday hours are checked against
    the study's saved `table_demand_b_residual_band_event_positions.csv`.

    Args:
        data_dir: The study data folder.

    Returns:
        Columns `time`, `hour`, `day_label`, `actual_gw`, `rte_da_gw`, `pred_gw`, `low_gw`, and
        `high_gw`, for the event days only.

    Raises:
        ValueError: If a midday band edge differs from the saved table by more than
            `BAND_TOLERANCE_GW`.
    """
    groups: dict[str, tuple[int, ...]] = {
        "night": (22, 23, 0, 1, 2, 3, 4, 5),
        "morning": (6, 7, 8, 9),
        "midday": (10, 11, 12, 13, 14),
        "afternoon": (15, 16, 17, 18),
        "evening": (19, 20, 21),
    }
    hour_to_group = {hour: name for name, hours in groups.items() for hour in hours}
    minimum_residuals = 30
    predictions = pl.read_parquet(data_dir / "predictions_demand_b.parquet")
    point = (
        predictions.filter(*[pl.col(key) == value for key, value in PRIMARY_B.items()])
        .group_by("time", "paris_date")
        .agg(
            pl.col("pred_gw").mean().cast(pl.Float64),
            pl.col("actual_gw").first().cast(pl.Float64),
            pl.col("rte_da_gw").first().cast(pl.Float64),
        )
        .with_columns(
            scored_month=pl.col("paris_date").dt.truncate("1mo").dt.strftime("%Y-%m"),
            residual=pl.col("actual_gw") - pl.col("pred_gw"),
            hour_group=pl.col("time").dt.hour().replace_strict(hour_to_group),
        )
        .sort("time")
    )
    outputs = []
    labelled = point.drop_nulls("actual_gw")
    for month in sorted(point["scored_month"].unique()):
        current = point.filter(pl.col("scored_month") == month)
        month_start = date.fromisoformat(f"{month}-01")
        earlier = labelled.filter(pl.col("paris_date") < month_start - timedelta(days=1))
        low = np.full(current.height, np.nan)
        high = np.full(current.height, np.nan)
        for name in groups:
            residuals = earlier.filter(pl.col("hour_group") == name)["residual"].to_numpy()
            if len(residuals) < minimum_residuals:
                continue
            rows = (current["hour_group"] == name).to_numpy()
            pred = current["pred_gw"].to_numpy()[rows]
            low[rows] = pred + np.quantile(residuals, BAND_LOW)
            high[rows] = pred + np.quantile(residuals, BAND_HIGH)
        outputs.append(
            current.select("time", "actual_gw", "rte_da_gw", "pred_gw").with_columns(
                low_gw=pl.Series(low), high_gw=pl.Series(high)
            )
        )
    band = day_labelled(
        frame=pl.concat(outputs).filter(pl.col("time").dt.date().is_in(list(EVENT_DATES)))
    ).with_columns(pl.col("low_gw", "high_gw").fill_nan(None))
    saved = pl.read_csv(data_dir / "table_demand_b_residual_band_event_positions.csv").with_columns(
        time=pl.col("date").str.to_date().cast(pl.Datetime("us"))
        + pl.duration(hours=pl.col("hour_utc"))
    )
    check = band.join(saved, on="time", how="inner")
    if check.height != saved.height:
        raise ValueError("the saved band table has hours that the rebuilt band lacks")
    worst = float(
        check.select(
            (pl.col("low_gw") - pl.col("q05_gw")).abs().max(),
            (pl.col("high_gw") - pl.col("q95_gw")).abs().max(),
        )
        .max_horizontal()
        .item()
    )
    if not worst < BAND_TOLERANCE_GW:
        raise ValueError(f"the rebuilt band differs from the saved table by {worst:.4f} GW")
    return band


def solar_frame(*, data_dir: Path, entsoe: pl.DataFrame) -> pl.DataFrame:
    """Build the hourly frame of the solar figure: measured, RTE, and the primary toy forecast.

    The regional forecasts of `fit_solar.py` are seed-averaged and summed to a national forecast on
    the hours that hold all the regions. The forecasts are labelled by the end of the hour, so the
    label is moved back one hour to the hour's start.

    Args:
        data_dir: The study data folder.
        entsoe: The output of `read_entsoe`.

    Returns:
        Columns `time`, `hour`, `day_label`, `actual_gw`, `rte_da_gw`, and `pred_gw`.
    """
    predictions = pl.read_parquet(data_dir / "predictions_solar_all.parquet").filter(
        *[pl.col(key) == value for key, value in SOLAR_PRIMARY.items()],
        pl.col("purpose") == "test",
    )
    n_regions = predictions["region"].n_unique()
    national = (
        predictions.group_by("time", "region")
        .agg(pl.col("pred_mw").mean())
        .group_by("time")
        .agg(
            (pl.col("pred_mw").sum() / 1000.0).alias("pred_gw"),
            pl.col("region").n_unique().alias("n"),
        )
        .filter(pl.col("n") == n_regions)
        .select(time=pl.col("time") - pl.duration(hours=1), pred_gw="pred_gw")
    )
    frame = (
        entsoe.select("time", actual_gw="solar_actual_gw", rte_da_gw="solar_da_gw")
        .join(national, on="time", how="inner")
        .filter(pl.col("time").dt.date().is_in(list(EVENT_DATES)))
        .sort("time")
    )
    return day_labelled(frame=frame)


# ---------------------------------------------------------------------------------------------
# Drawing.
# ---------------------------------------------------------------------------------------------


def wrap_lines(*, text: str, width: int) -> list[str]:
    """Split text into lines of at most `width` characters, at spaces."""
    import textwrap

    return textwrap.wrap(text, width)


def line_legend(*, orient: Literal["top", "bottom"] = "top") -> alt.Legend:
    """Return the legend of the lines: a sample stroke of each line's colour and dash."""
    return alt.Legend(
        title=None,
        orient=orient,
        direction="vertical",
        symbolType="stroke",
        symbolStrokeWidth=2.5,
        symbolSize=300,
        labelFontSize=9,
        labelLimit=600,
    )


def swatch_legend(*, opacity: float = 1.0) -> alt.Legend:
    """Return the legend of a shaded band or a shaded period: a filled square."""
    return alt.Legend(
        title=None,
        orient="top",
        direction="vertical",
        symbolType="square",
        symbolSize=160,
        symbolOpacity=opacity,
        labelFontSize=9,
        labelLimit=600,
    )


def line_scales(*, lines: Sequence[Line]) -> tuple[alt.Scale, alt.Scale]:
    """Return the colour scale and the dash scale of a set of lines, in legend order."""
    labels = [line.label for line in lines]
    colour = alt.Scale(domain=labels, range=[line.colour for line in lines])
    dash = alt.Scale(domain=labels, range=[line.dash for line in lines])
    return colour, dash


def line_layers(
    *,
    x: alt.X,
    lines: Sequence[Line],
    long: pl.DataFrame | None,
    show_legend: bool,
    group: str | None = None,
) -> list[alt.Chart]:
    """Draw one chart of lines per line style, so each carries its own width, in one legend.

    Args:
        x: The x encoding.
        lines: The lines to draw, in legend order.
        long: Columns `series` (the line's label), `value`, and the columns `x` reads, or `None`
            where a facet supplies the data.
        show_legend: Whether the lines get a legend.
        group: A column that breaks a line into separate pieces, such as the day.

    Returns:
        One chart per line.
    """
    colour, dash = line_scales(lines=lines)
    legend = line_legend() if show_legend else None
    charts = []
    for line in lines:
        base = alt.Chart(long) if long is not None else alt.Chart()  # ty: ignore[missing-attribute]
        subset = (
            base.transform_filter(alt.datum.series == line.label)
            .mark_line(strokeWidth=line.width, aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=x,
                y=alt.Y("value:Q"),
                color=alt.Color("series:N", scale=colour, legend=legend),
                strokeDash=alt.StrokeDash("series:N", scale=dash, legend=None),
                detail=f"{group}:N" if group else alt.Undefined,
            )
        )
        charts.append(subset)
    return charts


def hour_x(*, title: str = "Hour of the day, UTC (the hour starting at the tick)") -> alt.X:
    """Return the hour-of-day x encoding, labelled at 0, 6, 12, 18, and 24."""
    return alt.X(
        "hour:Q",
        scale=alt.Scale(domain=[0, HOURS_PER_DAY], nice=False),
        axis=alt.Axis(values=[0, 6, 12, 18, 24], title=title),
    )


def value_y(*, title: str) -> alt.Y:
    """Return a gigawatt y encoding that does not have to start at zero."""
    return alt.Y("value:Q", title=title, scale=alt.Scale(zero=False))


def day_panel(
    *,
    long: pl.DataFrame,
    lines: Sequence[Line],
    band: pl.DataFrame | None,
    band_label: str | None,
    band_colour: str,
    y_title: str,
) -> alt.FacetChart:
    """Draw the two event days, one above the other, with optional shaded band.

    Args:
        long: Columns `day_label`, `hour`, `series`, and `value`.
        lines: The lines to draw.
        band: Columns `day_label`, `hour`, `low_gw`, and `high_gw`, or `None` for no band.
        band_label: The band's legend label.
        band_colour: The band's colour.
        y_title: The y-axis title.

    Returns:
        The faceted chart.
    """
    x = hour_x()
    layers: list[alt.Chart] = []
    if band is not None and band_label is not None:
        band_chart = (
            alt.Chart()  # ty: ignore[missing-attribute]
            .mark_area(opacity=BAND_OPACITY, interpolate="linear", aria=False)
            .encode(
                x=x,
                y=alt.Y("low_gw:Q", title=y_title, scale=alt.Scale(zero=False)),
                y2="high_gw:Q",
                fill=alt.Fill(
                    "band_label:N",
                    scale=alt.Scale(domain=[band_label], range=[band_colour]),
                    legend=swatch_legend(opacity=BAND_OPACITY),
                ),
            )
        )
        layers.append(band_chart)
    layers += [
        chart.encode(y=value_y(title=y_title))  # ty: ignore[missing-attribute]
        for chart in line_layers(x=x, lines=lines, long=None, show_legend=True)
    ]
    layered = alt.layer(*layers).properties(width=DOT_WIDTH, height=HEIGHT_DAY)
    rows = long.join(band, on=["day_label", "hour"], how="left") if band is not None else long
    if band_label is not None:
        rows = rows.with_columns(band_label=pl.lit(band_label))
    header = alt.Header(labelOrient="top", labelAnchor="start", labelFontSize=12)
    return layered.facet(  # ty: ignore[invalid-explicit-return]
        row=alt.Row("day_label:N", title=None, header=header, sort=sorted_days(long=long)),
        data=rows,
    )


def sorted_days(*, long: pl.DataFrame) -> list[str]:
    """Return the day labels in date order."""
    return (
        long.select("day_label", "time")
        .unique(subset="day_label")
        .sort("time")["day_label"]
        .to_list()
    )


def dot_panel(
    *,
    rows: pl.DataFrame,
    title: str,
    x_title: str,
    reference_label: str,
) -> alt.LayerChart:
    """Draw a dot-and-bar panel of differences from RTE's midday error, one row per forecast.

    Args:
        rows: Columns `label` (the row's name), `difference`, `low`, and `high`. The row of RTE has
            a difference of zero and no bar.
        title: The panel's title.
        x_title: The x-axis title, which says which direction is better.
        reference_label: The label printed at the zero line.

    Returns:
        The layered chart.
    """
    order = rows["label"].to_list()
    height = DOT_ROW_HEIGHT * len(order)
    y = alt.Y(
        "label:N",
        sort=order,
        title=None,
        axis=alt.Axis(labelLimit=235, labelFontSize=9, domain=False, ticks=False),
    )
    low = float(min(rows["low"].drop_nulls().min(), 0.0))  # ty: ignore[invalid-argument-type]
    high = float(max(rows["high"].drop_nulls().max(), 0.0))  # ty: ignore[invalid-argument-type]
    pad = 0.1 * (high - low)
    x_scale = alt.Scale(domain=[low - pad, high + pad], nice=False)
    x = alt.X("difference:Q", scale=x_scale, title=wrap_lines(text=x_title, width=DOT_X_TITLE_LINE))
    zero_frame = pl.DataFrame({"zero": [0.0], "zero_label": [ZERO_LABEL]})
    zero = (
        alt.Chart(zero_frame)  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=1.5, aria=False)
        .encode(
            x=alt.X("zero:Q", scale=x_scale),
            color=alt.Color(
                "zero_label:N",
                scale=alt.Scale(domain=[ZERO_LABEL], range=[INK]),
                legend=alt.Legend(
                    title=None,
                    orient="top",
                    direction="vertical",
                    symbolType="stroke",
                    symbolStrokeWidth=1.5,
                    symbolSize=300,
                    symbolDash=DASHED,
                    labelFontSize=9,
                    labelLimit=300,
                ),
            ),
            strokeDash=alt.StrokeDash(
                "zero_label:N", scale=alt.Scale(domain=[ZERO_LABEL], range=[DASHED]), legend=None
            ),
        )
    )
    zero_text = (
        alt.Chart(pl.DataFrame({"zero": [0.0], "text": [reference_label]}))  # ty: ignore[missing-attribute]
        .mark_text(align="left", dx=4, dy=-height / 2 + 7, fontSize=10, color=INK, aria=False)
        .encode(x=alt.X("zero:Q", scale=x_scale), text="text:N")
    )
    bars = rows.drop_nulls("low").with_columns(bar_label=pl.lit(BAR_LABEL))
    bar = (
        alt.Chart(bars)  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=2, aria=False)
        .encode(
            y=y,
            x=alt.X("low:Q", scale=x_scale, title=wrap_lines(text=x_title, width=DOT_X_TITLE_LINE)),
            x2="high:Q",
            color=alt.Color(
                "bar_label:N",
                scale=alt.Scale(domain=[BAR_LABEL], range=[INK]),
                legend=alt.Legend(
                    title=None,
                    orient="top",
                    direction="vertical",
                    symbolType=BAR_SYMBOL,
                    symbolSize=900,
                    symbolStrokeWidth=2,
                    labelFontSize=9,
                    labelLimit=300,
                ),
            ),
        )
    )
    caps = (
        alt.Chart(bars.unpivot(on=["low", "high"], index=["label"], value_name="edge"))  # ty: ignore[missing-attribute]
        .mark_tick(thickness=2, size=10, color=INK, aria=False)
        .encode(y=y, x=alt.X("edge:Q", scale=x_scale))
    )
    dots = (
        alt.Chart(rows.with_columns(dot_label=pl.lit(DOT_LABEL)))  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=DOT_SIZE, aria=False)
        .encode(
            y=y,
            x=x,
            color=alt.Color(
                "dot_label:N",
                scale=alt.Scale(domain=[DOT_LABEL], range=[INK]),
                legend=alt.Legend(
                    title=None,
                    orient="top",
                    direction="vertical",
                    symbolType="circle",
                    symbolSize=DOT_SIZE,
                    labelFontSize=9,
                    labelLimit=300,
                ),
            ),
        )
    )
    layered = alt.layer(zero, bar, caps, dots, zero_text).properties(
        width=DOT_WIDTH,
        height=height,
        title=alt.TitleParams(
            wrap_lines(text=title, width=DOT_X_TITLE_LINE + 25),
            anchor="start",
            fontSize=12,
            offset=6,
        ),
    )
    independent = layered.resolve_scale(color="independent")
    return independent.resolve_legend(color="independent")  # ty: ignore[missing-attribute]


def assemble(
    *,
    panels: Sequence[alt.Chart | alt.LayerChart | alt.FacetChart | alt.VConcatChart],
    title: str,
    subtitle: str,
    spacing: int = 28,
) -> alt.ConcatChart:
    """Stack the panels under the title and subtitle, with every legend independent."""
    stacked = alt.concat(*panels, columns=1, spacing=spacing, align="none")
    return (
        stacked.resolve_scale(  # ty: ignore[missing-attribute]
            color="independent", fill="independent", strokeDash="independent", shape="independent"
        )
        .resolve_legend(color="independent", fill="independent")
        .properties(
            title=alt.TitleParams(
                wrap_lines(text=title, width=TITLE_LINE),
                subtitle=wrap_lines(text=subtitle, width=SUBTITLE_LINE),
                anchor="start",
                fontSize=14,
                subtitleFontSize=11,
                subtitleColor="#444444",
            )
        )
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=12)
    )


def long_series(
    *, frame: pl.DataFrame, columns: dict[str, str], keep: Sequence[str]
) -> pl.DataFrame:
    """Reshape wide gigawatt columns to `series` and `value`, labelled with legend text."""
    return frame.unpivot(
        on=list(columns), index=list(keep), variable_name="series", value_name="value"
    ).with_columns(series=pl.col("series").replace_strict(columns))


# ---------------------------------------------------------------------------------------------
# The four figures.
# ---------------------------------------------------------------------------------------------


FILL_SCALE: Final[alt.Scale] = alt.Scale(
    domain=[EVENT_SHADE, NORMAL_RANGE], range=[EVENT_SHADE_COLOUR, ocf.BRAND_ORANGE_LIGHT]
)
"""The headline's fill scale: one scale for the shaded days and the normal range, so that both
entries sit in one legend."""
TEMPERATURE_TITLE: Final[str] = "Temperature (°C)"


def temperature_panel(
    *, demand_inputs: pl.DataFrame, x: alt.X, window: list[str], shade: pl.DataFrame
) -> alt.LayerChart:
    """Draw the temperature panel: measured national temperature and ARPEGE's day-ahead forecast.

    Args:
        demand_inputs: The output of `read_demand_inputs`.
        x: The shared time encoding.
        window: The first and last instants of the x axis.
        shade: One row with `start`, `end`, and `label` of the shaded event days.

    Returns:
        The layered chart.
    """
    lines = [
        Line(MEASURED_TEMPERATURE, ocf.DATA_BLUE, SOLID, 2.0),
        Line(ARPEGE_TEMPERATURE, ocf.DATA_PURPLE, DASHED, 2.0),
    ]
    hourly = demand_inputs.filter(
        pl.col("time") >= datetime.fromisoformat(window[0]),
        pl.col("time") < datetime.fromisoformat(window[1]),
    )
    long = long_series(
        frame=hourly.select("time", measured="temperature", forecast=ARPEGE_D1_COLUMN),
        columns={"measured": MEASURED_TEMPERATURE, "forecast": ARPEGE_TEMPERATURE},
        keep=["time"],
    )
    rect = (
        alt.Chart(shade)  # ty: ignore[missing-attribute]
        .mark_rect(opacity=0.8, aria=False)
        .encode(
            x=alt.X("start:T", scale=alt.Scale(domain=window, nice=False)),
            x2="end:T",
            fill=alt.Fill(
                "label:N",
                scale=alt.Scale(domain=[EVENT_SHADE], range=[EVENT_SHADE_COLOUR]),
                legend=None,
            ),
        )
    )
    drawn = [
        chart.encode(y=alt.Y("value:Q", title=TEMPERATURE_TITLE, scale=alt.Scale(zero=False)))  # ty: ignore[missing-attribute]
        for chart in line_layers(x=x, lines=lines, long=long, show_legend=True)
    ]
    return (
        alt.layer(rect, *drawn)
        .properties(width=WIDTH, height=HEIGHT_HEADLINE)
        .resolve_scale(fill="independent")
        .resolve_legend(fill="independent")  # ty: ignore[missing-attribute]
    )


def headline_figure(*, data_dir: Path) -> Figure:
    """Draw the headline figure: demand, solar, and wind through 1 to 9 December."""
    demand_inputs = read_demand_inputs(data_dir=data_dir)
    entsoe = read_entsoe(data_dir=data_dir)
    sources = headline_sources(demand_inputs=demand_inputs, entsoe=entsoe)
    frame = headline_frame(sources=sources)
    monday = datetime(2026, 12, 7)  # noqa: DTZ001 (naive UTC, as the data's time columns)
    event_frame = pl.DataFrame(
        {
            "start": [monday],
            "end": [monday + timedelta(days=2)],
            "label": [EVENT_SHADE],
        }
    )
    window = [
        datetime.combine(FIRST_DAY, datetime.min.time()).isoformat(),
        datetime.combine(LAST_DAY + timedelta(days=1), datetime.min.time()).isoformat(),
    ]
    x = alt.X(
        "time:T",
        scale=alt.Scale(domain=window, nice=False),
        axis=alt.Axis(
            title="Day, UTC (tick at midnight; hourly values)",
            format="%a %-d",
            values=[
                alt.DateTime(year=2026, month=12, date=day.day)
                for day in (FIRST_DAY + timedelta(days=offset) for offset in range(9))
            ],
        ),
    )
    lines = [
        Line(MEASURED, ocf.DATA_BLUE, SOLID, 2.0),
        Line(RTE_FORECAST, ocf.BRAND_ORANGE, DASHED, 2.0),
    ]
    panel_titles: dict[PanelKind, str] = {
        "demand": "Demand for electricity (gigawatts)",
        "solar": "Solar generation (gigawatts)",
        "wind": "Wind generation (gigawatts)",
    }
    panels: list[alt.Chart | alt.LayerChart | alt.FacetChart] = []
    texts: list[str] = []
    for index, (name, panel_title) in enumerate(panel_titles.items()):
        rows = frame.filter(pl.col("panel") == name)
        long = long_series(
            frame=rows, columns={"measured": MEASURED, "forecast": RTE_FORECAST}, keep=["time"]
        )
        first = index == 0
        y_scale = alt.Scale(zero=False) if name == "demand" else alt.Scale(domainMin=0)
        shade = (
            alt.Chart(event_frame)  # ty: ignore[missing-attribute]
            .mark_rect(opacity=0.8, aria=False)
            .encode(
                x=alt.X("start:T", scale=alt.Scale(domain=window, nice=False)),
                x2="end:T",
                fill=alt.Fill(
                    "label:N",
                    scale=FILL_SCALE,
                    legend=swatch_legend(opacity=BAND_OPACITY) if first else None,
                ),
            )
        )
        band = (
            alt.Chart(rows.with_columns(band_label=pl.lit(NORMAL_RANGE)))  # ty: ignore[missing-attribute]
            .mark_area(opacity=BAND_OPACITY, aria=False, clip=True)
            .encode(
                x=alt.X("time:T", scale=alt.Scale(domain=window, nice=False)),
                y=alt.Y("band_low:Q", title=panel_title, scale=y_scale),
                y2="band_high:Q",
                detail="day:N",
                fill=alt.Fill(
                    "band_label:N",
                    scale=FILL_SCALE,
                    legend=swatch_legend(opacity=BAND_OPACITY) if first else None,
                ),
            )
        )
        drawn = [
            chart.encode(y=alt.Y("value:Q", title=panel_title, scale=y_scale))  # ty: ignore[missing-attribute]
            for chart in line_layers(x=x, lines=lines, long=long, show_legend=first)
        ]
        layered = alt.layer(shade, band, *drawn).properties(width=WIDTH, height=HEIGHT_HEADLINE)
        panels.append(layered)
        texts.append(f"Panel y-axis title: {panel_title}")
    panels.insert(
        1, temperature_panel(demand_inputs=demand_inputs, x=x, window=window, shade=event_frame)
    )
    texts.append(f"Temperature panel y-axis title: {TEMPERATURE_TITLE}")
    texts += [
        f"Temperature panel legend: {MEASURED_TEMPERATURE}",
        f"Temperature panel legend: {ARPEGE_TEMPERATURE}",
    ]
    summary = {name: midday_summary(source=source) for name, source in sources.items()}
    weekend_days = {
        name: source.weekend_errors.group_by(day=paris_date(time=pl.col("time")))
        .len()
        .filter(pl.col("len") == HOURS_PER_DAY)
        .height
        for name, source in sources.items()
    }
    if weekend_days["solar"] != weekend_days["wind"]:
        raise ValueError(f"solar and wind weekend day counts differ: {weekend_days}")
    demand, solar, wind = summary["demand"], summary["solar"], summary["wind"]
    title = (
        "On Monday 7 December, France used more electricity, and its solar farms produced less, "
        "than RTE's day-ahead forecast"
    )
    subtitle = (
        "Hourly values for France, 1 to 9 December 2026, in UTC (coordinated universal time; "
        "French time is UTC plus 1 hour). RTE (Réseau de Transport d'Électricité), France's "
        "transmission system operator, publishes its day-ahead forecast the day before. Measured "
        "values are from ENTSO-E (the European Network of Transmission System Operators for "
        "Electricity). Averaged over Monday's midday hours (the hours starting 10:00 to 14:00 "
        f"UTC), demand was {side(value_gw=demand.monday_gw)} RTE's forecast, solar output "
        f"{side(value_gw=solar.monday_gw)} RTE's solar forecast, and wind output "
        f"{side(value_gw=wind.monday_gw)} RTE's wind forecast. On nine normal winter weekdays "
        "in ten, the measured midday value lay between "
        f"{side(value_gw=demand.low_gw)} and "
        f"{side(value_gw=demand.high_gw)} the forecast for demand ({demand.n_days} days), "
        f"{side(value_gw=solar.low_gw)} and {side(value_gw=solar.high_gw)} for solar "
        f"({solar.n_days} days), and {side(value_gw=wind.low_gw)} and "
        f"{side(value_gw=wind.high_gw)} for wind ({wind.n_days} days). The solar and wind days "
        "start on 9 January 2026, because ENTSO-E's copy of RTE's solar forecast is mis-timed "
        f"before then. {NORMAL_WEEKDAYS}. On each of the three power panels, the orange shading "
        "is RTE's forecast plus the 5th to 95th percentile of its error at the same hour on those "
        "days. On Saturday and Sunday, French time (from 23:00 UTC on Friday), the shading uses "
        "normal winter weekend days instead, chosen "
        f"by the same rules ({weekend_days['demand']} days for demand, "
        f"{weekend_days['solar']} for solar and wind). Temperature is the mean of "
        "Météo-France's station readings, weighted by population. ARPEGE is Météo-France's "
        "global weather model, shown as its forecast from about one day earlier."
    )
    texts += [f"Legend: {line.label}" for line in lines] + [
        f"Legend: {NORMAL_RANGE}",
        f"Legend: {EVENT_SHADE}",
        "x-axis title: Day, UTC (tick at midnight; hourly values)",
    ]
    return Figure(
        name="fig-headline",
        chart=assemble(panels=panels, title=title, subtitle=subtitle, spacing=18),
        title=title,
        subtitle=subtitle,
        texts=texts,
    )


def part_a_figure(*, data_dir: Path) -> Figure:
    """Draw Part A: the toy demand model given measured weather, and its normal-day error."""
    frame = part_a_frame(data_dir=data_dir)
    base_gate = read_table(data_dir=data_dir, name="table_demand_a_gate.csv")
    original_gate = read_table(data_dir=data_dir, name="table_demand_a_gate_as_planned.csv")
    own_error = read_table(data_dir=data_dir, name="table_demand_a_own_error.csv")
    where = {"scope": GATE_ROW}
    n_days = int(float_cell(table=base_gate, where=where, column="n_days"))
    rte_mae = float_cell(table=base_gate, where=where, column="rte_mae_gw")
    base_mae = float_cell(table=base_gate, where=where, column="observed_mae_gw")
    original_mae = float_cell(table=original_gate, where=where, column="observed_mae_gw")
    monday_rte = float_cell(
        table=own_error,
        where={"scope": "all normal winter weekdays", "date": "2026-12-07", "series": "rte"},
        column="event_error_gw",
    )
    monday_base = float_cell(
        table=own_error,
        where={"scope": "all normal winter weekdays", "date": "2026-12-07", "series": "observed"},
        column="event_error_gw",
    )
    base_midday = midday_error(frame=frame, value="base_gw")
    original_midday = midday_error(frame=frame, value="as_planned_gw")
    if abs(base_midday[date(2026, 12, 7)] - monday_base) > CHECK_TOLERANCE_GW:
        raise ValueError(
            "the version 4 midday error rebuilt from the forecasts differs from the table"
        )
    monday_original = original_midday[date(2026, 12, 7)]
    lines = [
        Line(MEASURED, ocf.DATA_BLUE, SOLID, 2.0),
        Line(RTE_FORECAST, ocf.BRAND_ORANGE, DASHED, 2.0),
        Line(TOY_DEMAND_V4, ocf.DATA_PURPLE, SOLID, 2.0),
        Line(TOY_DEMAND_ORIGINAL, ocf.DATA_PURPLE, DOTTED, 2.0),
    ]
    long = long_series(
        frame=frame,
        columns={
            "actual_gw": MEASURED,
            "rte_da_gw": RTE_FORECAST,
            "base_gw": TOY_DEMAND_V4,
            "as_planned_gw": TOY_DEMAND_ORIGINAL,
        },
        keep=["time", "hour", "day_label"],
    )
    top = day_panel(
        long=long, lines=lines, band=None, band_label=None, band_colour="", y_title="Demand (GW)"
    )
    rows = dot_rows_a(
        base_gate=base_gate,
        original_gate=original_gate,
        rte_mae=rte_mae,
        base_mae=base_mae,
        original_mae=original_mae,
    )
    dots = dot_panel(
        rows=rows,
        title=(
            f"Mean absolute midday error on {n_days} normal winter weekdays, compared with "
            "RTE's (mean absolute error in brackets); the toy model had the measured weather, "
            "RTE only weather forecasts"
        ),
        x_title=X_TITLE_A,
        reference_label="same error as RTE",
    )
    title = (
        "Our toy demand model, given the weather that was measured, still came in well below "
        "Monday's measured demand"
    )
    subtitle = (
        "France, Monday 7 and Tuesday 8 December 2026, hourly, in gigawatts (GW), in UTC. The "
        "toy demand model is a simple gradient-boosted tree model of national demand, built for "
        "this study. The toy demand model is given the weather that was measured (temperature at "
        "Météo-France's stations, weighted by population, and sunshine from the SARAH-3 "
        "satellite retrieval). RTE's forecast had only weather forecasts, so the comparison "
        "favours the toy model. Version 3 is the specification planned before any result. "
        "Version 4 is a "
        "revision made after Monday's numbers were seen. Averaged over Monday's midday hours "
        f"(the hours starting 10:00 to 14:00 UTC), measured demand was {monday_rte:.1f} GW above "
        f"RTE's forecast, {monday_base:.1f} GW above version 4, and {monday_original:.1f} GW "
        f"above version 3. {NORMAL_WEEKDAYS}. The lower panel keeps the {n_days} of those days on "
        "which "
        "measured demand and RTE's forecast both come from ENTSO-E (the European Network of "
        f"Transmission System Operators for Electricity). {INTERVAL_NOTE} A smaller error is "
        "better."
    )
    texts = [f"Legend: {line.label}" for line in lines] + [
        "y-axis title: Demand (GW)",
        "x-axis title of the top panels: Hour of the day, UTC (the hour starting at the tick)",
        (
            f"Second panel title: Mean absolute midday error on {n_days} normal winter "
            "weekdays, compared with RTE's (mean absolute error in brackets); the toy model had "
            "the measured weather, RTE only weather forecasts"
        ),
        f"Second panel x-axis title: {X_TITLE_A}",
        f"Legend: {DOT_LABEL}",
        f"Legend: {BAR_LABEL}",
        f"Legend: {ZERO_LABEL}",
        "Zero-line label: same error as RTE",
        *[f"Row label: {label}" for label in rows["label"].to_list()],
    ]
    return Figure(
        name="fig-demand-part-a",
        chart=assemble(panels=[top, dots], title=title, subtitle=subtitle),
        title=title,
        subtitle=subtitle,
        texts=texts,
    )


X_TITLE_C: Final[str] = (
    "Mean absolute midday error minus RTE's, GW (negative: closer to measured solar than RTE)"
)
X_TITLE_A: Final[str] = (
    "Our mean absolute midday error minus RTE's, GW (negative: closer to measured demand than RTE)"
)


def dot_rows_a(
    *,
    base_gate: pl.DataFrame,
    original_gate: pl.DataFrame,
    rte_mae: float,
    base_mae: float,
    original_mae: float,
) -> pl.DataFrame:
    """Build the rows of Part A's dot panel: RTE, then the two toy specifications."""
    pick = {"scope": GATE_ROW}
    records = [
        {
            "label": f"RTE's day-ahead forecast ({rte_mae:.2f} GW)",
            "difference": 0.0,
            "low": None,
            "high": None,
        }
    ]
    for label, table, mae in (
        (f"Toy model, version 4, revised ({base_mae:.2f} GW)", base_gate, base_mae),
        (f"Toy model, version 3, planned ({original_mae:.2f} GW)", original_gate, original_mae),
    ):
        records.append(
            {
                "label": label,
                "difference": float_cell(table=table, where=pick, column="difference_gw"),
                "low": float_cell(table=table, where=pick, column="difference_low_gw"),
                "high": float_cell(table=table, where=pick, column="difference_high_gw"),
            }
        )
        if (
            abs(float_cell(table=table, where=pick, column="observed_mae_gw") - mae)
            > CHECK_TOLERANCE_GW
        ):
            raise ValueError("a mean absolute error differs from its table")
    return pl.DataFrame(
        records,
        schema={
            "label": pl.String,
            "difference": pl.Float64,
            "low": pl.Float64,
            "high": pl.Float64,
        },
    )


def leaderboard_rows(
    *,
    scores: pl.DataFrame,
    arms: Sequence[str],
    labels: dict[str, str],
    rte_label: str,
) -> tuple[pl.DataFrame, int, float]:
    """Build the rows of a leaderboard: RTE, then each weather input, best (smallest error) first.

    Args:
        scores: The rows of a score table that belong to one lead, setting, and scope, one per arm,
            with `arm`, `mae_gw`, `rte_mae_gw`, `difference_gw`, `low_gw`, `high_gw`, and `n_days`.
        arms: The arms to show.
        labels: The display name of each arm.
        rte_label: The name of RTE's row.

    Returns:
        The rows (`label`, `difference`, `low`, `high`), the number of normal days, and RTE's
        midday error.
    """
    chosen = scores.filter(pl.col("arm").is_in(list(arms)))
    if chosen.height != len(arms):
        raise ValueError(f"expected {len(arms)} arms, found {chosen['arm'].to_list()}")
    day_counts = sorted(chosen["n_days"].unique().to_list())
    if len(day_counts) != 1:
        raise ValueError(f"the arms were scored on different numbers of days: {day_counts}")
    n_days = int(day_counts[0])
    rte_mae = float(chosen["rte_mae_gw"].mean())  # ty: ignore[invalid-argument-type]
    records = [
        {
            "mae": rte_mae,
            "label": f"{rte_label} ({rte_mae:.2f} GW)",
            "difference": 0.0,
            "low": None,
            "high": None,
        }
    ]
    records += [
        {
            "mae": row["mae_gw"],
            "label": f"{labels[row['arm']]} ({row['mae_gw']:.2f} GW)",
            "difference": row["difference_gw"],
            "low": row["low_gw"],
            "high": row["high_gw"],
        }
        for row in chosen.iter_rows(named=True)
    ]
    frame = pl.DataFrame(
        records,
        schema={
            "mae": pl.Float64,
            "label": pl.String,
            "difference": pl.Float64,
            "low": pl.Float64,
            "high": pl.Float64,
        },
    )
    return frame.sort("mae").drop("mae"), n_days, rte_mae


def part_b_figure(*, data_dir: Path) -> Figure:
    """Draw Part B: our toy day-ahead demand forecast, its error band, and the leaderboard."""
    band = residual_band(data_dir=data_dir)
    scores = read_table(data_dir=data_dir, name="table_demand_b_scores.csv").filter(
        (pl.col("tier") == PRIMARY_B["tier"])
        & (pl.col("lead") == PRIMARY_B["lead"])
        & (pl.col("setting") == PRIMARY_B["setting"])
        & (pl.col("weighting") == PRIMARY_B["weighting"])
        & (pl.col("variant") == PRIMARY_B["variant"])
        & (pl.col("scope") == LEADERBOARD_SCOPE)
    )
    rows, n_days, _ = leaderboard_rows(
        scores=scores,
        arms=LEADERBOARD_ARMS,
        labels=ARM_LABELS,
        rte_label="RTE's day-ahead forecast",
    )
    events = read_table(data_dir=data_dir, name="table_demand_b_events.csv").filter(
        (pl.col("tier") == PRIMARY_B["tier"])
        & (pl.col("lead") == PRIMARY_B["lead"])
        & (pl.col("setting") == PRIMARY_B["setting"])
        & (pl.col("weighting") == PRIMARY_B["weighting"])
        & (pl.col("variant") == PRIMARY_B["variant"])
        & (pl.col("arm") == PRIMARY_B["arm"])
    )
    monday_toy = float_cell(table=events, where={"date": "2026-12-07"}, column="error_gw")
    monday_rte = float_cell(table=events, where={"date": "2026-12-07"}, column="rte_error_gw")
    tuesday_toy = float_cell(table=events, where={"date": "2026-12-08"}, column="error_gw")
    tuesday_rte = float_cell(table=events, where={"date": "2026-12-08"}, column="rte_error_gw")
    coverage = read_table(data_dir=data_dir, name="table_demand_b_residual_band_coverage.csv")
    midday_coverage = float_cell(
        table=coverage, where={"hours": "midday hours"}, column="coverage_90pct_band"
    )
    midday_hours = int(
        float_cell(table=coverage, where={"hours": "midday hours"}, column="n_hours")
    )
    lines = [
        Line(MEASURED, ocf.DATA_BLUE, SOLID, 2.0),
        Line(RTE_FORECAST, ocf.BRAND_ORANGE, DASHED, 2.0),
        Line(TOY_DEMAND_DAY_AHEAD, ocf.DATA_PURPLE, SOLID, 2.0),
    ]
    long = long_series(
        frame=band,
        columns={"actual_gw": MEASURED, "rte_da_gw": RTE_FORECAST, "pred_gw": TOY_DEMAND_DAY_AHEAD},
        keep=["time", "hour", "day_label"],
    )
    top = day_panel(
        long=long,
        lines=lines,
        band=band.select("day_label", "hour", "low_gw", "high_gw"),
        band_label=TOY_BAND,
        band_colour=ocf.DATA_PURPLE_LIGHT,
        y_title="Demand (GW)",
    )
    x_title = X_TITLE_A
    dots = dot_panel(
        rows=rows,
        title=(
            f"Mean absolute midday error on {n_days} normal winter weekdays, "
            "by weather input, best first (mean absolute error in brackets)"
        ),
        x_title=x_title,
        reference_label="same error as RTE",
    )
    title = (
        "Our toy day-ahead demand forecast also came in below Monday's measured demand, as "
        "RTE's did, and none of our five weather inputs beat RTE on normal days"
    )
    subtitle = (
        "France, Monday 7 and Tuesday 8 December 2026, hourly, in gigawatts (GW), in UTC. Our toy "
        "day-ahead forecast is a gradient-boosted tree model of national demand, built for this "
        "study and given the previous days' demand and only weather forecasts issued two days "
        f"ahead {LEAD_REASON}, as the mean of IFS, ICON-EU, and ARPEGE. The top panels draw "
        f"the leaderboard row of that mean. {WEATHER_GLOSSARY} The purple band is our toy "
        "forecast plus the 5th and 95th percentiles of its own errors in earlier months, a "
        f"nominal 90% band. The band held the measured value in {100 * midday_coverage:.0f}% of "
        f"{midday_hours} midday hours of normal winter weekdays. Averaged over Monday's midday "
        f"hours (the hours starting 10:00 to 14:00 UTC), measured demand was {monday_rte:.1f} GW "
        f"above RTE's forecast and {monday_toy:.1f} GW above our toy forecast; on Tuesday, "
        f"{tuesday_rte:.1f} GW and {tuesday_toy:.1f} GW. {NORMAL_WEEKDAYS}. The lower panel "
        f"keeps the {n_days} of those days that a toy forecast refitted on the preceding months "
        "could score, "
        f"with RTE's forecast and measured demand from ENTSO-E. {INTERVAL_NOTE} A smaller error "
        "is better."
    )
    texts = [f"Legend: {line.label}" for line in lines] + [
        f"Legend: {TOY_BAND}",
        "y-axis title: Demand (GW)",
        "x-axis title of the top panels: Hour of the day, UTC (the hour starting at the tick)",
        (
            f"Second panel title: Mean absolute midday error on {n_days} normal winter "
            f"weekdays, by weather "
            "input, best first (mean absolute error in brackets)"
        ),
        f"Second panel x-axis title: {x_title}",
        f"Legend: {DOT_LABEL}",
        f"Legend: {BAR_LABEL}",
        f"Legend: {ZERO_LABEL}",
        "Zero-line label: same error as RTE",
        *[f"Row label: {label}" for label in rows["label"].to_list()],
    ]
    return Figure(
        name="fig-demand-part-b",
        chart=assemble(panels=[top, dots], title=title, subtitle=subtitle),
        title=title,
        subtitle=subtitle,
        texts=texts,
    )


def part_c_figure(*, data_dir: Path) -> Figure:
    """Draw Part C: our toy solar forecast, and the weather leaderboard scored against ENTSO-E."""
    entsoe = read_entsoe(data_dir=data_dir)
    frame = solar_frame(data_dir=data_dir, entsoe=entsoe)
    scores = read_table(data_dir=data_dir, name="table_solar_scores.csv").filter(
        (pl.col("scope") == SOLAR_SCOPE)
        & (pl.col("group") == SOLAR_PRIMARY["group"])
        & (pl.col("lead") == SOLAR_PRIMARY["lead"])
        & (pl.col("train_lead") == SOLAR_PRIMARY["train_lead"])
        & (pl.col("setting") == SOLAR_PRIMARY["setting"])
        & pl.col("low_gw").is_not_null()
    )
    arms = scores["arm"].to_list()
    unlabelled = [arm for arm in arms if arm not in SOLAR_ARM_LABELS]
    if unlabelled:
        raise ValueError(f"no label for the solar arms {unlabelled}; add them to SOLAR_ARM_LABELS")
    rows, n_days, _ = leaderboard_rows(
        scores=scores,
        arms=arms,
        labels=SOLAR_ARM_LABELS,
        rte_label="RTE's day-ahead forecast",
    )
    events = read_table(data_dir=data_dir, name="table_solar_events.csv").filter(
        (pl.col("group") == SOLAR_PRIMARY["group"])
        & (pl.col("lead") == SOLAR_PRIMARY["lead"])
        & (pl.col("train_lead") == SOLAR_PRIMARY["train_lead"])
        & (pl.col("setting") == SOLAR_PRIMARY["setting"])
        & (pl.col("arm") == SOLAR_PRIMARY["arm"])
    )
    monday_toy = float_cell(table=events, where={"date": "2026-12-07"}, column="error_gw")
    monday_rte = float_cell(table=events, where={"date": "2026-12-07"}, column="rte_error_gw")
    tuesday_toy = float_cell(table=events, where={"date": "2026-12-08"}, column="error_gw")
    tuesday_rte = float_cell(table=events, where={"date": "2026-12-08"}, column="rte_error_gw")
    lines = [
        Line(MEASURED, ocf.DATA_BLUE, SOLID, 2.0),
        Line(RTE_FORECAST, ocf.BRAND_ORANGE, DASHED, 2.0),
        Line(TOY_SOLAR, ocf.DATA_PURPLE, SOLID, 2.0),
    ]
    long = long_series(
        frame=frame,
        columns={"actual_gw": MEASURED, "rte_da_gw": RTE_FORECAST, "pred_gw": TOY_SOLAR},
        keep=["time", "hour", "day_label"],
    )
    x = alt.X(
        "hour:Q",
        scale=alt.Scale(domain=[6, 18], nice=False),
        axis=alt.Axis(
            values=[6, 9, 12, 15, 18],
            title="Hour of the day, UTC (the hour starting at the tick; daylight hours only)",
        ),
    )
    layers = [
        chart.encode(y=value_y(title="Solar generation (GW)")).properties()  # ty: ignore[missing-attribute]
        for chart in line_layers(x=x, lines=lines, long=None, show_legend=True)
    ]
    daylight = long.filter(pl.col("hour").is_between(6, 18))
    header = alt.Header(labelOrient="top", labelAnchor="start", labelFontSize=12)
    top = (
        alt.layer(*[layer.encode(x=x) for layer in layers])  # ty: ignore[missing-attribute]
        .properties(width=DOT_WIDTH, height=HEIGHT_DAY)
        .facet(
            row=alt.Row("day_label:N", title=None, header=header, sort=sorted_days(long=daylight)),
            data=daylight,
        )
    )
    dots = dot_panel(
        rows=rows,
        title=(
            f"Mean absolute midday error on {n_days} normal winter days, "
            "by weather input, best first (mean absolute error in brackets)"
        ),
        x_title=X_TITLE_C,
        reference_label="same error as RTE",
    )
    if monday_toy > 0 and monday_rte > 0:
        title = "Our toy solar forecast, like RTE's, was above Monday's measured solar output"
    else:
        title = (
            "On Monday, measured solar output is shown against RTE's forecast and our "
            "toy solar forecast"
        )
    subtitle = (
        "France, Monday 7 and Tuesday 8 December 2026, hourly, in gigawatts (GW), in UTC, for "
        "daylight hours only. Our toy solar forecast is a gradient-boosted tree model fitted to "
        "each region's solar output, built for this study. The 12 regional forecasts are summed "
        "to a national figure. The toy solar forecast is given only weather forecasts issued "
        "two days ahead "
        f"{LEAD_REASON}, as the mean of IFS, ICON-EU, ARPEGE, AIFS, and GFS. {SOLAR_GLOSSARY} "
        "Measured solar output is ENTSO-E's. Averaged over Monday's midday hours (the hours "
        "starting 10:00 to 14:00 UTC), "
        f"RTE's forecast was {side(value_gw=monday_rte)} measured solar output and our toy "
        f"forecast {side(value_gw=monday_toy)}; on Tuesday, {side(value_gw=tuesday_rte)} and "
        f"{side(value_gw=tuesday_toy)}. The lower panel scores {n_days} normal winter days: "
        "days from December to February, weekends included, from 9 January to 5 December "
        "2026, without the days on which RTE's solar forecast is missing. ENTSO-E's copy of "
        "RTE's solar forecast is mis-timed before 9 January 2026. "
        f"{INTERVAL_NOTE} A smaller error is better."
    )
    texts = [f"Legend: {line.label}" for line in lines] + [
        "y-axis title: Solar generation (GW)",
        "x-axis title: Hour of the day, UTC (the hour starting at the tick; daylight hours only)",
        (
            f"Second panel title: Mean absolute midday error on {n_days} normal winter days, "
            f"by weather input, "
            "best first (mean absolute error in brackets)"
        ),
        (
            "Second panel x-axis title: Mean absolute midday error minus RTE's, GW (negative: "
            "closer to "
            "measured solar than RTE)"
        ),
        f"Legend: {DOT_LABEL}",
        f"Legend: {BAR_LABEL}",
        f"Legend: {ZERO_LABEL}",
        "Zero-line label: same error as RTE",
        *[f"Row label: {label}" for label in rows["label"].to_list()],
    ]
    return Figure(
        name="fig-solar-part-c",
        chart=assemble(panels=[top, dots], title=title, subtitle=subtitle),
        title=title,
        subtitle=subtitle,
        texts=texts,
    )


# ---------------------------------------------------------------------------------------------
# Writing.
# ---------------------------------------------------------------------------------------------


def save(*, figure: Figure, output_dir: Path) -> None:
    """Write the figure's SVG, optimise it with svgo, and write a PNG preview."""
    svg = output_dir / f"{figure.name}.svg"
    figure.chart.save(svg)
    subprocess.run([*SVGO, str(svg)], check=True)
    figure.chart.save(output_dir / f"{figure.name}.png", scale_factor=2)
    print(f"{svg}: {svg.stat().st_size / 1000:.0f} KB")


def write_figtext(*, figures: Sequence[Figure], path: Path) -> None:
    """Write every figure's title, subtitle, and other text to a markdown file."""
    lines = ["# Figure text, set E: the headline, demand, and solar figures", ""]
    for figure in figures:
        lines += [
            f"## {figure.name}",
            "",
            f"**Title.** {figure.title}",
            "",
            f"**Subtitle.** {figure.subtitle}",
            "",
        ]
        lines += [f"- {text}" for text in figure.texts]
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    """Draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="The study data folder.")
    parser.add_argument("--output-dir", type=Path, required=True, help="The folder to write into.")
    parser.add_argument(
        "--figtext-path", type=Path, default=None, help="Write all figure text here."
    )
    parser.add_argument("--skip-solar", action="store_true", help="Leave out the solar figure.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = [
        headline_figure(data_dir=args.data_dir),
        part_a_figure(data_dir=args.data_dir),
        part_b_figure(data_dir=args.data_dir),
    ]
    if not args.skip_solar:
        figures.append(part_c_figure(data_dir=args.data_dir))
    for figure in figures:
        save(figure=figure, output_dir=args.output_dir)
    if args.figtext_path is not None:
        write_figtext(figures=figures, path=args.figtext_path)


if __name__ == "__main__":
    main()
