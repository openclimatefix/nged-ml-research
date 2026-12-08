# ruff: noqa: PLR0912, PLR0915
"""Draw experiment 744's figures: many example days and runs, then the smoothness statistics.

Every example plot draws each method as its own line, the truth as a black line, and each native
ENS value as a grey horizontal segment across its window (a period mean) or a grey point at its
stamp (an instantaneous value). No power is read or drawn, and no metered solar or wind farm
appears: the example points are demand points (D1 to D22), ERA5 grid points, and MIDAS Open
stations. Weather is not covered by the anonymisation rule, so axes may carry dates.

**The example days and runs are chosen by the rule fixed in the plan before any result was
seen** (`docs/ml-experiments/00744-*/result.md`, "Planned figures"). One generator,
`numpy.random.default_rng(SEED)`, makes every draw, in this order, before any method's output is
read: the demand point, the ERA5 grid point, the MIDAS Open radiation station, and the MIDAS Open
weather station; then the shortwave days at the demand point (clear summer, cloudy summer, broken
cloud, winter, spring, autumn), two days at the ERA5 point, two at the radiation station; then
three days per other group (ERA5, then MIDAS Open where it measures the group); then the Test 2
runs (two for the switch at 144 h, two for the whole horizon) and three members per run. A
category with no candidate day in the span is skipped and printed.

- Shortwave categories, from the truth's daily clear-sky index (the day's irradiation over the
  clear-sky irradiation) at the drawn point: clear summer, May to August, index at least 0.8;
  cloudy summer, May to August, below 0.3; broken cloud, April to September, 0.4 to 0.7 and a
  standard deviation of the half-hourly index (sun at least 10 degrees high) in the top quarter
  of such days; winter, December to February; spring, March and April; autumn, September to
  November.
- A frontal passage: ERA5 surface pressure falls by at least 8 hPa within 12 hours, and the 10 m
  wind direction turns by at least 60 degrees within the same 12 hours.
- A showery day: an ERA5 daily total of at least 2 mm in at least 3 separate wet spells (hours of
  at least 0.1 mm/h), none longer than 3 hours. A day of long rain: a wet spell of at least 8
  consecutive hours of at least 0.5 mm/h.
- The zoomed panels: 12 hours centred on the window edge (which is also a stamp: ENS's windows end
  at its stamps) and on the window midpoint nearest 12:00 UTC of each group's first example day.

Example days are rebuilt in the 3-hourly regime (windows ending at 00, 03, ..., 21 UTC), exactly
as Test 1 rebuilds them. The statistics figures read the Test 1 and Test 2 tables and
`report.json`. Charts go to `<output>/charts/` as SVG (optimised with svgo) and PNG.

    ml-experiments/00744-*/e00744_run.sh 8G e00744_charts.py [--smoke] [--first 2025-04-01 \
        --last 2025-06-30] [--sites D1 D2] [--runs 2024-04-02 ...]
"""

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00744_common as common
import e00744_interp as interp
import e00744_report as report
import e00744_test1 as test1
import e00744_test2 as test2
import e00744_truth as truths
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

SEED: Final[int] = 744
SVG_LIMIT_BYTES: Final[int] = 500_000
PANEL_WIDTH_PX: Final[int] = charts.CONTENT_WIDTH_PX - 90
PANEL_HEIGHT_PX: Final[int] = 170
DAY_REGIME: Final[str] = "3-hourly"
MARGIN_HOURS: Final[float] = 48.0
SHORTWAVE_HOURS: Final[tuple[int, int]] = (3, 21)
"""The hour-of-day range drawn for shortwave, daylight only."""
ZOOM_HOURS: Final[float] = 6.0
MEMBERS_SHOWN: Final[int] = 3
SWITCH_RANGE: Final[tuple[float, float]] = (132.0, 156.0)
SWITCH_TICKS: Final[list[float]] = [132.0, 138.0, 144.0, 150.0, 156.0]

SUMMER: Final[frozenset[int]] = frozenset({5, 6, 7, 8})
BROKEN_MONTHS: Final[frozenset[int]] = frozenset({4, 5, 6, 7, 8, 9})
SEASONS: Final[dict[str, frozenset[int]]] = {
    "winter": frozenset({12, 1, 2}),
    "spring": frozenset({3, 4}),
    "autumn": frozenset({9, 10, 11}),
}
CLEAR_INDEX: Final[float] = 0.8
CLOUDY_INDEX: Final[float] = 0.3
BROKEN_INDEX: Final[tuple[float, float]] = (0.4, 0.7)
BROKEN_QUANTILE: Final[float] = 0.75
FRONT_DROP_HPA: Final[float] = 8.0
FRONT_TURN_DEG: Final[float] = 60.0
FRONT_HOURS: Final[int] = 12
SHOWER_TOTAL_MM: Final[float] = 2.0
SHOWER_WET_MM_PER_HOUR: Final[float] = 0.1
SHOWER_SPELLS: Final[int] = 3
SHOWER_LONGEST_HOURS: Final[int] = 3
LONG_RAIN_MM_PER_HOUR: Final[float] = 0.5
LONG_RAIN_HOURS: Final[int] = 8

UNITS: Final[dict[str, str]] = {
    "shortwave": "W/m²",
    "longwave": "W/m²",
    "precipitation": "mm/h",
    "temperature": "°C",
    "dew_point": "°C",
    "relative_humidity": "%",
    "wind_10m": "m/s",
    "wind_100m": "m/s",
    "surface_pressure": "hPa",
}
NAMES: Final[dict[str, str]] = {
    "shortwave": "Shortwave",
    "longwave": "Longwave",
    "precipitation": "Precipitation",
    "temperature": "2 m temperature",
    "dew_point": "2 m dew point",
    "relative_humidity": "2 m relative humidity",
    "wind_10m": "10 m wind speed",
    "wind_100m": "100 m wind speed",
    "surface_pressure": "Surface pressure",
}
TRUTH_NAMES: Final[dict[str, str]] = {
    "cams": "CAMS hourly",
    "cams15": "CAMS 15-minute",
    "sarah": "SARAH-3",
    "midas_radiation": "MIDAS Open radiation",
    "era5": "ERA5",
    "midas": "MIDAS Open",
}
DARK_GREEN: Final[str] = "#0B9B63"
"""A darker shade of Data Green, at 3.6:1 against white (Data Green itself is below 3:1)."""
DARK_SKY: Final[str] = "#0A88B5"
"""A darker shade of Data Sky, at 4.0:1 against white (Data Sky itself is below 3:1)."""
CANDIDATE_STYLES: Final[dict[str, tuple[str, list[int]]]] = {
    "SW-H": (ocf.DATA_BLUE, [1, 0]),
    "SW-S": (DARK_GREEN, [7, 3]),
    "SW-R": (ocf.DATA_PURPLE, [2, 2]),
    "LW-S": (DARK_GREEN, [7, 3]),
    "PR-M": (DARK_GREEN, [7, 3]),
    "IN-H": (ocf.DATA_BLUE, [1, 0]),
    "IN-A": (DARK_GREEN, [7, 3]),
    "IN-C": (ocf.DATA_PURPLE, [2, 2]),
}
"""Each candidate's colour and dash. Two candidates of one group never share a colour. The dash and
the marker (`MARKERS`) tell methods apart where two colours come close under colour-vision
deficiency (Data Blue and Data Purple under deuteranopia, Data Orange and Dark Green under
protanopia). The darker shades keep every line at 3:1 or more against the white background."""
MARKERS: Final[dict[str, str]] = {
    "Truth": "circle",
    "Step hold": "square",
    "SW-P": "circle",
    "LW-P": "circle",
    "PR-P": "circle",
    "IN-L": "circle",
    "SW-L": "diamond",
    "LW-L": "diamond",
    "PR-L": "diamond",
    "SW-H": "triangle-up",
    "SW-S": "triangle-down",
    "SW-R": "cross",
    "LW-S": "triangle-up",
    "PR-M": "triangle-up",
    "IN-H": "triangle-up",
    "IN-A": "triangle-down",
    "IN-C": "cross",
}
"""Each method's marker, a backup to its colour and dash. Production is a circle, the linear
reference a diamond, the step hold a square."""
HOLD_GREY: Final[str] = "#8C8C8C"
"""A neutral mid grey for the step-hold reference, a reference line rather than a data series."""
NATIVE_GREY: Final[str] = ocf.GREY_3
"""The native ENS values, drawn behind every line."""


def method_colours(group: str) -> dict[str, str]:
    """Return each method's colour: production orange, linear sky, hold grey, candidates fixed."""
    production = report.PRODUCTION[group]
    linear = report.LINEAR[group]
    colours: dict[str, str] = {"truth": ocf.BLACK_1}
    for method in test1.methods_of(group):
        if method == "hold":
            colours[method] = HOLD_GREY
        elif method == production:
            colours[method] = ocf.BRAND_ORANGE
        elif method == linear:
            colours[method] = DARK_SKY
        else:
            colours[method] = CANDIDATE_STYLES[method][0]
    return colours


def place_label(site: str) -> str:
    """Return a point's label for a chart: an ERA5 grid cell's coordinates are never printed."""
    return "a random ERA5 grid cell" if site.startswith("E") and "_" in site else site


def method_dash(method: str) -> list[int]:
    """Return a method's dash: the hold dashed, candidates by `CANDIDATE_STYLES`, else solid."""
    if method == "hold":
        return [4, 3]
    if method in CANDIDATE_STYLES:
        return CANDIDATE_STYLES[method][1]
    return [1, 0]


def line_label(method: str) -> str:
    """Return a method's legend label."""
    return {"truth": "Truth", "hold": "Step hold"}.get(method, method)


# --- data for the example days -----------------------------------------------------------------


@dataclass(frozen=True)
class Drawn:
    """One plotted example: its lines, native values, and the hour axis origin.

    Attributes:
        lines: `x` (hours from `origin`), `line` (legend label), `value`.
        native: `x`, `x2` (a period window's start and end; equal for a stamp), `value`.
        origin: The hour (since 1970) that `x` counts from.
        knots: Each knot's `x` and `kind` ("edge" or "midpoint"), for the zoomed panels.
    """

    lines: pl.DataFrame
    native: pl.DataFrame
    origin: float
    knots: pl.DataFrame


def _day_hours(day: date) -> float:
    """Return a UTC day's start in hours since 1970."""
    return common.hours_at(datetime(day.year, day.month, day.day, tzinfo=UTC))


def _stamp_values(*, series: truths.TruthSeries, stamps: np.ndarray) -> dict[str, np.ndarray]:
    """Return each truth component's value at the stamps (NaN where absent)."""
    index = np.searchsorted(series.times, stamps - 1e-6)
    inside = (index < len(series.times)) & (
        np.abs(series.times[np.minimum(index, len(series.times) - 1)] - stamps) < 1e-6
    )
    out = {}
    for name, values in series.values.items():
        column = np.full(len(stamps), np.nan)
        column[inside] = values[index[inside]]
        out[name] = column
    return out


def rebuild_day(
    *, series: truths.TruthSeries, day: date, variable: str, regime: str = DAY_REGIME
) -> Drawn:
    """Rebuild one truth day with every method in the 3-hourly regime, as Test 1 does.

    Args:
        series: The truth series, covering the day and 2 days either side.
        day: The UTC day drawn.
        variable: The quantity drawn: the series' group, or for instantaneous groups also
            "relative_humidity" (dew point series), "u" or "v" (wind series).
        regime: The step regime to rebuild in ("3-hourly" or "6-hourly").

    Returns:
        The lines and native values over the day.
    """
    group = series.group
    first = _day_hours(day)
    last = first + 24.0
    step = test1.REGIMES[regime]
    stamps = np.arange(first - MARGIN_HOURS, last + MARGIN_HOURS + 1e-6, step)
    grid = interp.grid_of(stamps=stamps)
    rows: list[pl.DataFrame] = []
    in_day = (series.times > first - 1e-6) & (series.times <= last + 1e-6)
    if series.kind == "period":
        values = series.values["value"]
        native = test1._native_period(series=series, grid=grid, values=values)
        clear = (
            common.clear_sky(
                ends_hours=grid.ends, latitude=series.latitude, longitude=series.longitude
            )
            if group == "shortwave"
            else None
        )
        half = test1._period_methods(group=group, grid=grid, native=native, clear_sky=clear)
        drawn = (grid.ends > first + 1e-6) & (grid.ends <= last + 1e-6)
        for method, curve in half.items():
            rows.append(
                pl.DataFrame(
                    {"x": grid.ends[drawn] - 0.25 - first, "value": curve[drawn, 0]}
                ).with_columns(line=pl.lit(line_label(method)))
            )
        rows.append(
            pl.DataFrame(
                {
                    "x": series.times[in_day] - series.resolution_hours / 2 - first,
                    "value": values[in_day],
                }
            ).with_columns(line=pl.lit("Truth"))
        )
        windows = (grid.window_end > first + 1e-6) & (grid.window_start < last - 1e-6)
        native_frame = pl.DataFrame(
            {
                "x": grid.window_start[windows] - first,
                "x2": grid.window_end[windows] - first,
                "value": native[windows],
            }
        )
    else:
        stamp_values = _stamp_values(series=series, stamps=stamps)
        query = first + 0.25 + 0.5 * np.arange(48)
        if variable in ("u", "v"):
            component = {"value": stamp_values[variable]}
            rebuilt, _ = test1._instant_methods(
                stamps=stamps, stamp_values=component, query=query, group="component"
            )
            truth_values = series.values[variable]
            native_values = stamp_values[variable]
        else:
            rebuilt, aux = test1._instant_methods(
                stamps=stamps, stamp_values=stamp_values, query=query, group=group
            )
            if group == "dew_point":
                temperature, dew = series.values["temperature"], series.values["dew_point"]
                stamp_t, stamp_d = stamp_values["temperature"], stamp_values["dew_point"]
                if variable == "relative_humidity":
                    rebuilt = {
                        m: interp.relative_humidity(temperature=v + aux[m], dew_point=v)
                        for m, v in rebuilt.items()
                    }
                    truth_values = interp.relative_humidity(temperature=temperature, dew_point=dew)
                    native_values = interp.relative_humidity(temperature=stamp_t, dew_point=stamp_d)
                else:
                    truth_values, native_values = dew, stamp_d
            elif group in ("wind_10m", "wind_100m"):
                truth_values = np.hypot(series.values["u"], series.values["v"])
                native_values = np.hypot(stamp_values["u"], stamp_values["v"])
            else:
                truth_values = series.values["value"]
                native_values = stamp_values["value"]
        for method, curve in rebuilt.items():
            rows.append(
                pl.DataFrame({"x": query - first, "value": curve}).with_columns(
                    line=pl.lit(line_label(method))
                )
            )
        rows.append(
            pl.DataFrame(
                {"x": series.times[in_day] - first, "value": truth_values[in_day]}
            ).with_columns(line=pl.lit("Truth"))
        )
        shown = (stamps >= first - 1e-6) & (stamps <= last + 1e-6)
        native_frame = pl.DataFrame(
            {
                "x": stamps[shown] - first,
                "x2": stamps[shown] - first,
                "value": native_values[shown],
            }
        )
    edges = stamps[(stamps > first) & (stamps < last)] - first
    knots = pl.concat(
        [
            pl.DataFrame({"x": edges, "kind": ["edge"] * len(edges)}),
            pl.DataFrame({"x": edges + step / 2, "kind": ["midpoint"] * len(edges)}),
        ]
    )
    return Drawn(
        lines=pl.concat(rows).with_columns(pl.col("value").fill_nan(None)),
        native=native_frame.with_columns(pl.col("value").fill_nan(None)),
        origin=first,
        knots=knots,
    )


# --- day selection -----------------------------------------------------------------------------


def _days_of(series: truths.TruthSeries) -> tuple[np.ndarray, np.ndarray]:
    """Return each sample's UTC day index and the sorted unique days with a complete record."""
    day = np.floor((series.times - 1e-6) / 24.0).astype(np.int64)
    present = np.ones(len(series.times), dtype=bool)
    for values in series.values.values():
        present &= ~np.isnan(values)
    per_day = round(24.0 / series.resolution_hours)
    days, counts = np.unique(day[present], return_counts=True)
    return day, days[counts == per_day]


def _as_date(day_index: int) -> date:
    """Return the date of a day index (days since 1970-01-01)."""
    return date(1970, 1, 1) + timedelta(days=int(day_index))


def shortwave_categories(series: truths.TruthSeries) -> dict[str, list[date]]:
    """Return the candidate days of each shortwave category at one point."""
    day, complete = _days_of(series)
    half = (
        np.concatenate([series.times - 0.5, series.times])
        if series.resolution_hours == 1.0
        else None
    )
    clear_end = common.clear_sky(
        ends_hours=series.times, latitude=series.latitude, longitude=series.longitude
    )
    if half is not None:
        clear_before = common.clear_sky(
            ends_hours=series.times - 0.5, latitude=series.latitude, longitude=series.longitude
        )
        clear = (clear_end + clear_before) / 2
    else:
        clear = clear_end
    values = series.values["value"]
    middle = series.times - series.resolution_hours / 2
    elevation = common.solar_elevation(
        hours=middle, latitude=series.latitude, longitude=series.longitude
    )
    frame = (
        pl.DataFrame(
            {
                "day": day,
                "value": values,
                "clear": clear,
                "index": np.where(
                    elevation >= interp.SUN_ELEVATION_FLOOR_DEG,
                    values / np.maximum(clear, 1e-9),
                    np.nan,
                ),
            }
        )
        .filter(pl.col("day").is_in(complete.tolist()))
        .with_columns(pl.col("index").fill_nan(None))
    )
    daily = (
        frame.group_by("day")
        .agg(
            daily_index=pl.col("value").sum() / pl.col("clear").sum(),
            spread=pl.col("index").std(),
        )
        .with_columns(month=pl.col("day").map_elements(lambda d: _as_date(d).month, pl.Int64))
        .sort("day")
    )
    out: dict[str, list[date]] = {}

    def pick(expr: pl.Expr) -> list[date]:
        return [_as_date(d) for d in daily.filter(expr)["day"].to_list()]

    out["clear summer"] = pick(
        pl.col("month").is_in(list(SUMMER)) & (pl.col("daily_index") >= CLEAR_INDEX)
    )
    out["cloudy summer"] = pick(
        pl.col("month").is_in(list(SUMMER)) & (pl.col("daily_index") < CLOUDY_INDEX)
    )
    broken = daily.filter(
        pl.col("month").is_in(list(BROKEN_MONTHS))
        & pl.col("daily_index").is_between(*BROKEN_INDEX)
        & pl.col("spread").is_not_null()
    )
    if broken.height:
        threshold = broken["spread"].quantile(BROKEN_QUANTILE)
        out["broken cloud"] = [
            _as_date(d) for d in broken.filter(pl.col("spread") >= threshold)["day"].to_list()
        ]
    else:
        out["broken cloud"] = []
    for name, months in SEASONS.items():
        out[name] = pick(pl.col("month").is_in(list(months)))
    return out


def front_days(*, pressure: truths.TruthSeries, wind: truths.TruthSeries) -> list[date]:
    """Return the days holding a frontal passage, by the plan's rule, from hourly ERA5."""
    _, complete = _days_of(pressure)
    sp = pressure.values["value"]
    direction = np.degrees(np.arctan2(wind.values["u"], wind.values["v"]))
    if not np.array_equal(pressure.times, wind.times):
        msg = "pressure and wind must share their hours"
        raise ValueError(msg)
    found = set()
    for start in range(len(sp) - FRONT_HOURS):
        window = slice(start, start + FRONT_HOURS + 1)
        drop = sp[start] - np.nanmin(sp[window])
        turn = np.abs((direction[window] - direction[start] + 180.0) % 360.0 - 180.0)
        if drop >= FRONT_DROP_HPA and np.nanmax(turn) >= FRONT_TURN_DEG:
            found.add(int(np.floor((pressure.times[start] - 1e-6) / 24.0)))
    return [_as_date(d) for d in sorted(found & set(complete.tolist()))]


def _spells(wet: np.ndarray) -> list[int]:
    """Return the lengths of the runs of True in `wet`."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], wet.astype(int), [0]])))
    return (edges[1::2] - edges[::2]).tolist()


def rain_days(precipitation: truths.TruthSeries) -> dict[str, list[date]]:
    """Return the showery days and the days of long rain, by the plan's rule."""
    day, complete = _days_of(precipitation)
    values = precipitation.values["value"]
    showery, long_rain = [], []
    for d in complete.tolist():
        hours = values[day == d]
        spells = _spells(hours >= SHOWER_WET_MM_PER_HOUR)
        if (
            hours.sum() >= SHOWER_TOTAL_MM
            and len(spells) >= SHOWER_SPELLS
            and max(spells) <= SHOWER_LONGEST_HOURS
        ):
            showery.append(_as_date(d))
        long_spells = _spells(hours >= LONG_RAIN_MM_PER_HOUR)
        if long_spells and max(long_spells) >= LONG_RAIN_HOURS:
            long_rain.append(_as_date(d))
    return {"showery": showery, "long rain": long_rain}


def any_days(series: truths.TruthSeries) -> list[date]:
    """Return every day with a complete record."""
    _, complete = _days_of(series)
    return [_as_date(d) for d in complete.tolist()]


def draw_one(*, rng: np.random.Generator, candidates: list[date], label: str) -> date | None:
    """Draw one day from the candidates, or print that there is none."""
    if not candidates:
        print(f"no candidate day for {label}: skipped", flush=True)
        return None
    return candidates[int(rng.integers(len(candidates)))]


# --- panels ------------------------------------------------------------------------------------


def line_panel(
    *,
    drawn: Drawn,
    group: str,
    variable: str,
    title: str,
    x_domain: tuple[float, float],
    x_title: str,
    x_values: list[float],
    y_label: str | None = None,
) -> charts.Panel:
    """Return one panel: every method's line, the truth, and the native values."""
    colours = method_colours(group)
    labels = [line_label(m) for m in colours]
    scale = alt.Scale(domain=labels, range=list(colours.values()))
    x = alt.X(
        "x:Q",
        title=x_title,
        scale=alt.Scale(domain=list(x_domain), nice=False),
        axis=alt.Axis(values=x_values),
    )
    y_title = f"{NAMES.get(variable, variable)} ({UNITS.get(variable, UNITS.get(group, ''))})"
    if variable in ("u", "v"):
        y_title = f"{NAMES[group].replace('speed', variable + ' component')} (m/s)"
    if y_label is not None:
        y_title = y_label
    lo, hi = x_domain
    lines = drawn.lines.filter(pl.col("x").is_between(lo, hi))
    native = drawn.native.filter((pl.col("x2") >= lo) & (pl.col("x") <= hi)).with_columns(
        pl.col("x").clip(lo, hi), pl.col("x2").clip(lo, hi)
    )
    layers: list[alt.Chart] = []
    if (native["x2"] > native["x"]).any():
        layers.append(
            alt.Chart(native)
            .mark_rule(color=NATIVE_GREY, strokeWidth=6, clip=True, aria=False)
            .encode(x=x, x2="x2:Q", y=alt.Y("value:Q", title=y_title))  # ty: ignore[unresolved-attribute]
        )
    else:
        layers.append(
            alt.Chart(native)
            .mark_point(color=NATIVE_GREY, size=60, filled=True, clip=True, aria=False)
            .encode(x=x, y=alt.Y("value:Q", title=y_title))  # ty: ignore[unresolved-attribute]
        )
    third = (pl.col("x") - 0.25) / 3.0
    marked = lines.filter(((third - third.round()).abs() < 1e-6) & (pl.col("line") != "Truth"))
    shape_scale = alt.Scale(domain=labels, range=[MARKERS.get(label, "circle") for label in labels])
    layers.append(
        alt.Chart(lines)
        .mark_line(strokeWidth=1.6, clip=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=alt.Y("value:Q", title=y_title),
            color=alt.Color(
                "line:N", scale=scale, legend=alt.Legend(title=None, orient="top", labelLimit=0)
            ),
            strokeDash=alt.StrokeDash(
                "line:N",
                scale=alt.Scale(domain=labels, range=[method_dash(m) for m in colours]),
                legend=alt.Legend(title=None, orient="top", labelLimit=0),
            ),
            detail="line:N",
        )
    )
    layers.append(
        alt.Chart(marked)
        .mark_point(size=28, filled=True, clip=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=alt.Y("value:Q", title=y_title),
            color=alt.Color("line:N", scale=scale, legend=None),
            shape=alt.Shape(
                "line:N",
                scale=shape_scale,
                legend=alt.Legend(title=None, orient="top", labelLimit=0),
            ),
        )
    )
    return alt.layer(*layers).properties(width=PANEL_WIDTH_PX, height=PANEL_HEIGHT_PX, title=title)


def day_panel(*, drawn: Drawn, group: str, variable: str, title: str) -> charts.Panel:
    """Return a whole-day panel, daylight hours only for shortwave."""
    domain = (
        (float(SHORTWAVE_HOURS[0]), float(SHORTWAVE_HOURS[1]))
        if group == "shortwave"
        else (0.0, 24.0)
    )
    values = [6.0, 12.0, 18.0] if group == "shortwave" else [0.0, 6.0, 12.0, 18.0, 24.0]
    return line_panel(
        drawn=drawn,
        group=group,
        variable=variable,
        title=title,
        x_domain=domain,
        x_title="Hour of the day (UTC)",
        x_values=values,
    )


def zoom_panels(*, drawn: Drawn, group: str, variable: str) -> list[charts.Panel]:
    """Return the two zoomed panels: 12 hours centred on the edge and the midpoint nearest noon."""
    out = []
    for kind, name in (("edge", "window edge (a stamp)"), ("midpoint", "window midpoint")):
        knots = drawn.knots.filter(pl.col("kind") == kind)
        centre = float(knots["x"][int(np.argmin(np.abs(knots["x"].to_numpy() - 12.0)))])
        zoomed = Drawn(
            lines=drawn.lines.with_columns(pl.col("x") - centre),
            native=drawn.native.with_columns(pl.col("x") - centre, pl.col("x2") - centre),
            origin=drawn.origin + centre,
            knots=drawn.knots,
        )
        out.append(
            line_panel(
                drawn=zoomed,
                group=group,
                variable=variable,
                title=f"Same day, 6 hours either side of the {name} at {centre:g} h UTC",
                x_domain=(-ZOOM_HOURS, ZOOM_HOURS),
                x_title="Hours from the knot",
                x_values=[-6.0, -3.0, 0.0, 3.0, 6.0],
            )
        )
    return out


# --- saving ------------------------------------------------------------------------------------


def save(*, chart: alt.VConcatChart, name: str, folder: Path) -> None:
    """Write a figure as an svgo-optimised SVG and a PNG, and check the SVG's size.

    Each panel keeps its own colour key, because one figure can hold several groups whose methods
    share colours.
    """
    folder.mkdir(parents=True, exist_ok=True)
    chart = chart.resolve_scale(color="independent", strokeDash="independent", shape="independent")
    svg = folder / f"{name}.svg"
    chart.save(svg)
    chart.save(folder / f"{name}.png", scale_factor=1.0)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", "--quiet", str(svg)],
        check=False,
    )
    size = svg.stat().st_size
    if size >= SVG_LIMIT_BYTES:
        msg = f"{svg} is {size:,} bytes, over the {SVG_LIMIT_BYTES:,}-byte limit"
        raise ValueError(msg)
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)


def native_note(group: str) -> str:
    """Return the subtitle sentence that says how the native values are drawn."""
    if truths.KIND_OF.get(group, "instant") == "period":
        return (
            "Grey bars: the windowed truth, the window means that the methods start from, as ENS "
            "reports a period mean."
        )
    return "Grey dots: the truth at the stamps, which the methods start from."


def lines_note(group: str) -> str:
    """Return the subtitle sentence that names the lines, with the daylight note for shortwave."""
    note = (
        "Black: the truth. Coloured lines: each method's half-hourly series (orange is "
        "production's method; dashed grey the step hold; each method has its own marker every 3 "
        "hours). Each half-hour is drawn at its middle."
    )
    return f"{note} Shortwave is drawn over daylight hours only." if group == "shortwave" else note


# --- figures -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    """One drawn example day."""

    truth: str
    group: str
    site: str
    day: date
    category: str


def load_series(
    *, truth: str, group: str, site: str, first: date, last: date
) -> truths.TruthSeries | None:
    """Return one truth series at one point over first..last, or None if there is none."""
    found = truths.truth_series(
        truth=truth,  # ty: ignore[invalid-argument-type]
        group=group,  # ty: ignore[invalid-argument-type]
        first_day=first,
        last_day=last,
        sites=[site],
        sarah_cache=Path("/nonexistent"),
    )
    return found[0] if found else None


def span(*, truth: str, first: date | None, last: date | None) -> tuple[date, date]:
    """Return the candidate span: the truth's span on disk, cut to --first and --last."""
    lo, hi = truths.TRUTH_SPANS[truth]  # ty: ignore[invalid-argument-type]
    return max(lo, first or lo), min(hi, last or hi)


def example_figure(
    *,
    examples: list[Example],
    series_of: dict[tuple[str, str, str], truths.TruthSeries],
    variables: list[str],
    number: str,
    title: str,
    folder: Path,
    name: str,
    zoom: bool,
    regime: str = DAY_REGIME,
) -> None:
    """Draw one figure of example days, one panel per day and variable, and save it."""
    panels = []
    for example in examples:
        series = series_of[(example.truth, example.group, example.site)]
        for variable in variables:
            drawn = rebuild_day(series=series, day=example.day, variable=variable, regime=regime)
            label = (
                f"{TRUTH_NAMES[example.truth]} at {place_label(example.site)}, "
                f"{example.day:%d %B %Y}"
                f" ({example.category})"
            )
            panels.append(
                day_panel(drawn=drawn, group=example.group, variable=variable, title=label)
            )
            if zoom and example is examples[0] and variable == variables[0]:
                panels.extend(zoom_panels(drawn=drawn, group=example.group, variable=variable))
    if not panels:
        print(f"figure {number}: no example day drawn", flush=True)
        return
    group = examples[0].group
    save(
        chart=charts.figure(
            panels=panels,
            number=number,
            title=title,
            subtitle=[
                (
                    f"Test 1: the truth averaged or sampled into {regime[0]}-hour windows as ENS "
                    f"reports {NAMES[group].lower()}, then rebuilt by each method. "
                    f"{native_note(group)} {lines_note(group)} Days drawn at random within "
                    "categories fixed before any result (seed 744)."
                )
            ],
            figure_planning=None,
        ),
        name=name,
        folder=folder,
    )


def run_lines(
    *,
    half: dict[str, np.ndarray],
    grid: interp.Grid,
    run_hours: float,
    members: list[int],
    method: str | None,
) -> pl.DataFrame:
    """Return the ensemble-mean lines of every method, or one method's mean and members."""
    x = grid.middles - run_hours
    rows = []
    for name, values in half.items():
        if "|" in name or (method is not None and name != method):
            continue
        rows.append(
            pl.DataFrame({"x": x, "value": values.mean(axis=1)}).with_columns(
                line=pl.lit(line_label(name) if method is None else "Ensemble mean")
            )
        )
        if method is not None:
            rows.extend(
                pl.DataFrame({"x": x, "value": values[:, member]}).with_columns(
                    line=pl.lit(f"Member {member}")
                )
                for member in members
            )
    return pl.concat(rows).with_columns(pl.col("value").fill_nan(None))


def native_run(*, cell: test2.CellRun, group: str, run_hours: float) -> pl.DataFrame:
    """Return the run's native ensemble-mean values as segments (period) or points (stamps)."""
    column = {
        "shortwave": "downward_short_wave_radiation_flux_surface",
        "temperature": "temperature_2m",
    }[group]
    values = cell.values[column].mean(axis=1)
    if group == "shortwave":
        return pl.DataFrame(
            {
                "x": cell.stamps[:-1] - run_hours,
                "x2": cell.stamps[1:] - run_hours,
                "value": values[1:],
            }
        )
    x = cell.stamps - run_hours
    return pl.DataFrame({"x": x, "x2": x, "value": values})


def member_panel(
    *,
    lines: pl.DataFrame,
    native: pl.DataFrame,
    group: str,
    title: str,
    domain: tuple[float, float],
) -> charts.Panel:
    """Return a panel of one method's ensemble mean (bold) and members (thin)."""
    x = alt.X(
        "x:Q",
        title="Lead time (hours)",
        scale=alt.Scale(domain=list(domain), nice=False),
        axis=alt.Axis(values=[float(v) for v in range(0, 361, 48)]),
    )
    y = alt.Y("value:Q", title=f"{NAMES[group]} ({UNITS[group]})")
    native_layer = (
        alt.Chart(native)
        .mark_rule(color=NATIVE_GREY, strokeWidth=5, clip=True, aria=False)
        .encode(x=x, x2="x2:Q", y=y)  # ty: ignore[unresolved-attribute]
        if group == "shortwave"
        else alt.Chart(native)
        .mark_point(color=NATIVE_GREY, size=20, filled=True, clip=True, aria=False)
        .encode(x=x, y=y)  # ty: ignore[unresolved-attribute]
    )
    members = sorted(n for n in lines["line"].unique().to_list() if n != "Ensemble mean")
    names = ["Ensemble mean", *members]
    colours = [ocf.BLACK_1, *[ocf.DATA_BLUE, DARK_SKY, DARK_GREEN][: len(members)]]
    line_layer = (
        alt.Chart(lines)
        .mark_line(clip=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=y,
            color=alt.Color(
                "line:N",
                scale=alt.Scale(domain=names, range=colours),
                legend=alt.Legend(title=None, orient="top", labelLimit=0),
            ),
            strokeWidth=alt.condition(
                alt.datum.line == "Ensemble mean", alt.value(2.0), alt.value(0.8)
            ),
            detail="line:N",
        )
    )
    return alt.layer(native_layer, line_layer).properties(
        width=PANEL_WIDTH_PX, height=PANEL_HEIGHT_PX, title=title
    )


def test2_figures(
    *,
    rng: np.random.Generator,
    runs: list[date],
    point: dict,
    folder: Path,
) -> None:
    """Draw the switch at 144 h and the whole horizon from Test 2 runs at one demand point."""
    if len(runs) < 2:
        print("Test 2 figures: fewer than 2 runs, skipped", flush=True)
        return
    switch_runs = [runs[i] for i in sorted(rng.choice(len(runs), size=2, replace=False))]
    horizon_runs = [runs[i] for i in sorted(rng.choice(len(runs), size=2, replace=False))]
    cells: dict[date, tuple[test2.CellRun, interp.Grid, dict, list[int]]] = {}
    for run_day in dict.fromkeys([*switch_runs, *horizon_runs]):
        run = datetime(run_day.year, run_day.month, run_day.day, tzinfo=UTC)
        frame = common.read_ens_run(run=run, cells=[point["h3_index"]])
        cell = test2.cell_run(frame=frame, run=run)
        if cell is None:
            print(f"run {run_day}: control member incomplete, skipped", flush=True)
            continue
        grid, half, _, _ = test2.interpolate_cell(
            cell=cell, latitude=point["latitude"], longitude=point["longitude"]
        )
        members = sorted(int(m) for m in rng.choice(len(cell.members), size=3, replace=False))
        cells[run_day] = (cell, grid, half, members)
    site = point["site"]
    for number, run_day in enumerate(switch_runs, start=1):
        if run_day not in cells:
            continue
        cell, grid, half, _ = cells[run_day]
        run_hours = common.hours_at(cell.run)
        panels = []
        for group in ("shortwave", "temperature"):
            lines = run_lines(
                half=half[group], grid=grid, run_hours=run_hours, members=[], method=None
            )
            native = native_run(cell=cell, group=group, run_hours=run_hours)
            drawn = Drawn(lines=lines, native=native, origin=run_hours, knots=pl.DataFrame())
            panels.append(
                line_panel(
                    drawn=drawn,
                    group=group,
                    variable=group,
                    title=f"{NAMES[group]}, ensemble mean, run of {run_day:%d %B %Y} at {site}",
                    x_domain=SWITCH_RANGE,
                    x_title="Lead time (hours)",
                    x_values=SWITCH_TICKS,
                )
            )
        save(
            chart=charts.figure(
                panels=panels,
                number=f"S{number}",
                title="The switch from 3-hourly to 6-hourly steps at 144 h",
                subtitle=[
                    (
                        "Test 2: one real ENS 00 UTC run, interpolated member by member with each "
                        "method, then averaged over the members. Grey bars: the native "
                        "ensemble-mean window means (shortwave); grey dots: the native "
                        "ensemble-mean values at the stamps (temperature). ENS steps every 3 hours"
                        " to 144 h and every 6 hours after. No truth is drawn. Run drawn at random"
                        " (seed 744)."
                    )
                ],
                figure_planning=None,
            ),
            name=f"switch_{number}",
            folder=folder,
        )
    spread_day = next((d for d in horizon_runs if d in cells), None)
    if spread_day is not None:
        cell, grid, half, _ = cells[spread_day]
        run_hours = common.hours_at(cell.run)
        panels = []
        for group in ("shortwave", "temperature"):
            column = {
                "shortwave": "downward_short_wave_radiation_flux_surface",
                "temperature": "temperature_2m",
            }[group]
            spread = cell.values[column].std(axis=1, ddof=1)
            if group == "shortwave":
                native = pl.DataFrame(
                    {
                        "x": cell.stamps[:-1] - run_hours,
                        "x2": cell.stamps[1:] - run_hours,
                        "value": spread[1:],
                    }
                )
            else:
                native = pl.DataFrame(
                    {
                        "x": cell.stamps - run_hours,
                        "x2": cell.stamps - run_hours,
                        "value": spread,
                    }
                )
            rows = [
                pl.DataFrame(
                    {"x": grid.middles - run_hours, "value": values.std(axis=1, ddof=1)}
                ).with_columns(line=pl.lit(line_label(name)))
                for name, values in half[group].items()
                if "|" not in name
            ]
            drawn = Drawn(
                lines=pl.concat(rows).with_columns(pl.col("value").fill_nan(None)),
                native=native,
                origin=run_hours,
                knots=pl.DataFrame(),
            )
            for domain, ticks, where in (
                ((36.0, 60.0), [36.0, 42.0, 48.0, 54.0, 60.0], "3-hourly steps"),
                (SWITCH_RANGE, SWITCH_TICKS, "the switch at 144 h"),
            ):
                panels.append(
                    line_panel(
                        drawn=drawn,
                        group=group,
                        variable=group,
                        title=(
                            f"{NAMES[group]}: spread across members, {where}, run of "
                            f"{spread_day:%d %B %Y} at {site}"
                        ),
                        x_domain=domain,
                        x_title="Lead time (hours)",
                        x_values=ticks,
                        y_label=f"Standard deviation over members ({UNITS[group]})",
                    )
                )
        save(
            chart=charts.figure(
                panels=panels,
                number="SD1",
                title="The ensemble spread that each method interpolates",
                subtitle=[
                    (
                        "Test 2: the standard deviation over the ensemble members of each method's "
                        "half-hourly series, from one real ENS 00 UTC run (drawn at random, seed "
                        "744), around a 3-hourly knot and around the switch at 144 h. Grey: the "
                        "standard deviation of the native values. The G1 test on the spread "
                        "gates each method's corners in this series. No truth is drawn."
                    )
                ],
                figure_planning=None,
            ),
            name="spread_example",
            folder=folder,
        )
    for number, run_day in enumerate(horizon_runs, start=1):
        if run_day not in cells:
            continue
        cell, grid, half, members = cells[run_day]
        run_hours = common.hours_at(cell.run)
        for group in ("shortwave", "temperature"):
            native = native_run(cell=cell, group=group, run_hours=run_hours)
            panels = [
                member_panel(
                    lines=run_lines(
                        half=half[group],
                        grid=grid,
                        run_hours=run_hours,
                        members=members,
                        method=method,
                    ),
                    native=native,
                    group=group,
                    title=f"{line_label(method)}, run of {run_day:%d %B %Y} at {site}",
                    domain=(0.0, 360.0),
                )
                for method in test1.methods_of(group)
            ]
            save(
                chart=charts.figure(
                    panels=panels,
                    number=f"H{number}-{group}",
                    title=f"{NAMES[group]} over a whole ENS run, by method",
                    subtitle=[
                        (
                            "Test 2: one real ENS 00 UTC run from 0 to 360 h. Black: the ensemble "
                            "mean of each method's half-hourly series. Thin coloured lines: 3 "
                            "members drawn at random (seed 744). Grey: the native ensemble-mean "
                            "values. ENS steps every 3 hours to 144 h and every 6 hours after."
                        )
                    ],
                    figure_planning=None,
                ),
                name=f"horizon_{number}_{group}",
                folder=folder,
            )


def knot_profile_figure(
    *, knots: pl.DataFrame, label: str, folder: Path, name: str, by_lead: bool = False
) -> None:
    """Draw S1 and S2 for every group: each method's excess over the truth's, and the allowance.

    The x axis is the knot hour (UTC), or, with `by_lead`, the knot's exact lead in hours across
    the switch from 3-hourly to 6-hourly steps at 144 h (Test 2's `switch_lead`). The step-hold
    reference is left off the panels, because its S1 excess is ten times the S1 allowance by
    construction and would flatten every other line; a dashed rule draws the allowance, per
    regime where the panel holds both.
    """
    has_truth = bool((knots["method"] == "truth").any())
    if by_lead:
        knots = knots.filter(pl.col("switch_lead") >= 0).with_columns(x=pl.col("switch_lead"))
        x_title, x_domain, x_values = (
            "Lead time of the knot (hours)",
            list(SWITCH_RANGE),
            SWITCH_TICKS,
        )
        by_what = "lead"
    else:
        knots = knots.with_columns(x=pl.col("clock") / 60.0)
        x_title, x_domain = "Knot time (hour of the day, UTC)", [0.0, 24.0]
        x_values = [0.0, 6.0, 12.0, 18.0, 24.0]
        by_what = "knot hour"
    panels = []
    for group in truths.GROUPS:
        frame = knots.filter(
            (pl.col("group") == group) & (pl.col("space") == report.gated_space(group))
        )
        if frame.is_empty():
            continue
        keys = ["group", "regime", "space"]
        allowance = (
            report.g1_rows(
                knots=frame,
                keys=keys,
                has_truth=has_truth,
                block=pl.col("month" if has_truth else "run"),
            )
            .group_by("regime", "statistic")
            .agg(pl.col("allowance").first())
            .with_columns(
                x=pl.when(pl.col("regime") == "6-hourly").then(144.0).otherwise(x_domain[0]),
                x2=pl.when(pl.col("regime") == "3-hourly").then(144.0).otherwise(x_domain[1]),
            )
        )
        if not by_lead:
            allowance = allowance.with_columns(x=pl.lit(x_domain[0]), x2=pl.lit(x_domain[1]))
        sums = frame.group_by("method", "x").agg(
            e1=(pl.col("change") - pl.col("neighbour_change")).sum(),
            e2=(pl.col("corner") - pl.col("neighbour_corner")).sum(),
            n=pl.col("n").sum(),
        )
        if has_truth:
            truth = sums.filter(pl.col("method") == "truth").select(
                "x", t1=pl.col("e1"), t2=pl.col("e2")
            )
            sums = sums.filter(pl.col("method") != "truth").join(truth, on="x", how="left")
        else:
            sums = sums.with_columns(t1=pl.lit(0.0), t2=pl.lit(0.0))
        colours = {m: c for m, c in method_colours(group).items() if m not in ("truth", "hold")}
        profile = (
            sums.filter(pl.col("method").is_in(list(colours)))
            .with_columns(
                S1=(pl.col("e1") - pl.col("t1")) / pl.col("n"),
                S2=(pl.col("e2") - pl.col("t2")) / pl.col("n"),
                line=pl.col("method").replace({m: line_label(m) for m in colours}),
            )
            .unpivot(index=["line", "x"], on=["S1", "S2"], variable_name="statistic")
            .sort("line", "statistic", "x")
        )
        labels = [line_label(m) for m in colours if line_label(m) in set(profile["line"])]
        methods = [m for m in colours if line_label(m) in labels]
        colour = alt.Color(
            "line:N",
            scale=alt.Scale(domain=labels, range=[colours[m] for m in methods]),
            legend=alt.Legend(title=None, orient="top", labelLimit=0, symbolStrokeWidth=2),
        )
        dash = alt.StrokeDash(
            "line:N",
            scale=alt.Scale(domain=labels, range=[method_dash(m) for m in methods]),
            legend=alt.Legend(title=None, orient="top", labelLimit=0, symbolStrokeWidth=2),
        )
        unit = "clear-sky index" if group == "shortwave" else UNITS[group]
        x = alt.X(
            "x:Q",
            title=x_title,
            scale=alt.Scale(domain=x_domain, nice=False),
            axis=alt.Axis(values=x_values),
        )
        for statistic, what in (("S1", "step"), ("S2", "corner")):
            y_title = [f"{statistic} excess per knot", f"({unit}; lower is smoother)"]
            lines = (
                alt.Chart(profile.filter(pl.col("statistic") == statistic))
                .mark_line(point=True, aria=False)
                .encode(  # ty: ignore[unresolved-attribute]
                    x=x, y=alt.Y("value:Q", title=y_title), color=colour, strokeDash=dash
                )
            )
            rule = (
                alt.Chart(allowance.filter(pl.col("statistic") == statistic))
                .mark_rule(color=ocf.BLACK_1, strokeDash=[4, 3], strokeWidth=1.2, aria=False)
                .encode(x=x, x2="x2:Q", y="allowance:Q")  # ty: ignore[unresolved-attribute]
            )
            panels.append(
                alt.layer(lines, rule).properties(
                    width=PANEL_WIDTH_PX,
                    height=PANEL_HEIGHT_PX,
                    title=f"{NAMES[group]}: {what} excess ({statistic})",
                )
            )
    if not panels:
        return
    excess = "excess over the truth's at the same knots" if has_truth else "excess"
    save(
        chart=charts.figure(
            panels=panels,
            number=name,
            title=f"Steps and corners at the knots, by {by_what} ({label})",
            subtitle=[
                (
                    "S1: the change across a knot minus the mean change one sample either side. "
                    "S2: the same for the second difference. Each line is a method's mean "
                    f"{excess} per knot, in the variable's unit (shortwave as a clear-sky index, "
                    "sun at least 10 degrees high). Black dashed rule: the G1 allowance; a method "
                    "passes at a gated knot hour on or below the rule. The step hold is not "
                    "drawn: its S1 is ten times the S1 allowance by construction. "
                    + (
                        "Every knot at leads 132 to 156 h: ENS steps every 3 hours to 144 h and "
                        "every 6 hours after."
                        if by_lead
                        else "3-hourly regime."
                    )
                )
            ],
            figure_planning=None,
        ),
        name=name,
        folder=folder,
    )


DESCRIPTIVE_NAMES: Final[dict[str, str]] = {
    "SW-L": "SW-L (descriptive)",
    "LW-L": "LW-L (descriptive)",
    "PR-L": "PR-L (descriptive)",
}


def contrast_figure(*, contrasts: list[dict], folder: Path) -> None:
    """Draw every planned contrast's estimate and interval, one panel and one axis per group.

    Each group has its own x axis, because the groups' errors differ by factors of 50 and one
    shared axis would squeeze the shortwave contrasts into a few pixels. The linear references
    (SW-L, LW-L, PR-L) are descriptive rows outside the 46-contrast family, drawn as grey open
    diamonds; candidates are blue filled dots.
    """
    if not contrasts:
        return
    frame = pl.DataFrame(contrasts).with_columns(
        row=pl.format(
            "{} against {}, {} windows",
            pl.col("method").replace(DESCRIPTIVE_NAMES),
            pl.col("truth").replace(TRUTH_NAMES),
            pl.col("regime").str.replace("-hourly", "-hour"),
        ),
        kind=pl.when(pl.col("family"))
        .then(pl.lit("Candidate (in the 46-contrast family)"))
        .otherwise(pl.lit("Descriptive row (outside the family)")),
        share=pl.col("share") * 100,
        low=pl.col("low") * 100,
        high=pl.col("high") * 100,
    )
    kinds = ["Candidate (in the 46-contrast family)", "Descriptive row (outside the family)"]
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=kinds, range=[ocf.DATA_BLUE, HOLD_GREY]),
        legend=alt.Legend(title=None, orient="top", labelLimit=0),
    )
    panels = []
    for group in truths.GROUPS:
        part = frame.filter(pl.col("group") == group).sort("kind", "row")
        if part.is_empty():
            continue
        y = alt.Y("row:N", title=None, sort=list(part["row"]), axis=alt.Axis(labelLimit=330))
        x = alt.X(
            "share:Q",
            title="MAE minus production's (% of production's MAE; negative is better)",
            scale=alt.Scale(zero=False),
        )
        base = alt.Chart(part)
        zero = alt.Chart(pl.DataFrame({"share": [0.0]})).mark_rule(
            color=ocf.BLACK_1, strokeDash=[4, 3], aria=False
        )
        margin = alt.Chart(pl.DataFrame({"share": [1.0]})).mark_rule(
            color=ocf.BLACK_1, strokeDash=[1, 3], aria=False
        )
        panels.append(
            alt.layer(
                base.mark_rule(aria=False).encode(  # ty: ignore[unresolved-attribute]
                    x=alt.X("low:Q", scale=alt.Scale(zero=False)), x2="high:Q", y=y, color=colour
                ),
                base.mark_point(filled=True, size=45, aria=False).encode(  # ty: ignore[unresolved-attribute]
                    x=x,
                    y=y,
                    color=colour,
                    shape=alt.Shape(
                        "kind:N",
                        scale=alt.Scale(domain=kinds, range=["circle", "diamond"]),
                        legend=None,
                    ),
                ),
                zero.encode(x="share:Q"),  # ty: ignore[unresolved-attribute]
                margin.encode(x="share:Q"),  # ty: ignore[unresolved-attribute]
            ).properties(
                width=charts.CONTENT_WIDTH_PX - 420,
                height=22 * part.height + 30,
                title=f"{NAMES[group]}, production's method is {report.PRODUCTION[group]}",
            )
        )
    save(
        chart=charts.figure(
            panels=panels,
            number="C1",
            title="Each candidate's Test 1 error against production's",
            subtitle=[
                (
                    "Dot: mean absolute error minus production's, as a share of production's. "
                    f"Line: the {report.LEVEL:.3f}% Bonferroni interval (46 contrasts) from "
                    "resampling whole 7-day blocks. Dashed rule: no difference. Dotted rule: the "
                    "G2 margin of +1%. Each group has its own axis. Grey rows are descriptive "
                    "linear references, outside the family."
                )
            ],
            figure_planning=None,
        ),
        name="contrasts",
        folder=folder,
    )


def precipitation_figure(*, folder: Path) -> None:
    """Draw precipitation's error by timing shift and its dry-window leakage (Test 1, ERA5)."""
    timing = report.read_tables(folder=folder.parent, name="timing")
    bounds = report.read_tables(folder=folder.parent, name="bounds")
    if timing is None or bounds is None:
        return
    colours = method_colours("precipitation")
    keep = (
        (pl.col("group") == "precipitation")
        & (pl.col("truth") == "era5")
        & (pl.col("variant") == "all")
    )
    curve = (
        timing.filter(keep)
        .group_by("method", "regime", "shift_minutes")
        .agg(mae=pl.col("sum_abs").sum() / pl.col("n").sum())
        .with_columns(line=pl.col("method").replace({m: line_label(m) for m in colours}))
        .sort("method", "regime", "shift_minutes")
    )
    leakage = (
        bounds.filter(keep & (pl.col("method") != "truth"))
        .group_by("method", "regime")
        .agg(share=100 * pl.col("dry_rain").sum() / pl.col("n_dry").sum())
        .with_columns(line=pl.col("method").replace({m: line_label(m) for m in colours}))
    )
    labels = [line_label(m) for m in colours if m != "truth"]
    scale = alt.Scale(domain=labels, range=[colours[m] for m in colours if m != "truth"])
    legend = alt.Legend(title=None, orient="top", labelLimit=0)
    panels: list[charts.Panel] = [
        alt.Chart(curve.filter(pl.col("regime") == regime))
        .mark_line(point=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "shift_minutes:Q",
                title="Shift applied to the rebuilt series (minutes; positive is later)",
            ),
            y=alt.Y("mae:Q", title="Mean absolute error (mm/h; lower is better)"),
            color=alt.Color("line:N", scale=scale, legend=legend),
        )
        .properties(
            width=PANEL_WIDTH_PX,
            height=PANEL_HEIGHT_PX,
            title=f"Error by timing shift, {regime}",
        )
        for regime in test1.REGIMES
    ]
    panels.append(
        alt.Chart(leakage)
        .mark_point(filled=True, size=70, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "share:Q",
                title="Share of half-hours in dry windows given rain (%; lower is better)",
            ),
            y=alt.Y("regime:N", title=None),
            color=alt.Color("line:N", scale=scale, legend=legend),
        )
        .properties(width=PANEL_WIDTH_PX, height=60, title="Dry-window leakage")
    )
    save(
        chart=charts.figure(
            panels=panels,
            number="P1",
            title="Precipitation: timing and rain in dry windows",
            subtitle=[
                (
                    "Test 1 against ERA5 hourly precipitation. A method that runs late has its "
                    "lowest error at a negative shift. A dry window has a native mean below 1e-4 "
                    "mm/h."
                )
            ],
            figure_planning=None,
        ),
        name="precipitation",
        folder=folder,
    )


def main() -> None:
    """Draw every planned figure from the drawn examples and the stored tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--first", type=date.fromisoformat)
    parser.add_argument("--last", type=date.fromisoformat)
    parser.add_argument("--sites", nargs="*", help="Restrict the demand points drawn from.")
    parser.add_argument("--era5-sites", nargs="*", help="Restrict the ERA5 points drawn from.")
    parser.add_argument("--midas-sites", nargs="*", help="Restrict the MIDAS Open stations.")
    parser.add_argument("--runs", nargs="*", type=date.fromisoformat)
    args = parser.parse_args()
    out = common.scratch_or_data(smoke=args.smoke)
    folder = out / "charts"
    rng = np.random.default_rng(SEED)

    # The points, drawn first.
    demand = sorted(common.demand_points()["site"].to_list(), key=lambda s: int(s[1:]))
    if args.sites:
        demand = [s for s in demand if s in args.sites]
    era5_all = sorted(
        common.era5_label(lat, lon)
        for lat, lon in common.era5(variable="t2m")
        .select("latitude", "longitude")
        .unique()
        .iter_rows()
    )
    era5_sites = [s for s in era5_all if not args.era5_sites or s in args.era5_sites]
    # Only stations with values can be drawn from.
    radiation = sorted(set(common.midas_radiation()["site"].unique().to_list()))
    weather = sorted(set(common.midas_hourly()["site"].unique().to_list()))
    if args.midas_sites:
        radiation = [s for s in radiation if s in args.midas_sites]
        weather = [s for s in weather if s in args.midas_sites]
    point = demand[int(rng.integers(len(demand)))]
    era5_point = era5_sites[int(rng.integers(len(era5_sites)))]
    radiation_station = radiation[int(rng.integers(len(radiation)))] if radiation else None
    weather_station = weather[int(rng.integers(len(weather)))] if weather else None
    print(
        f"drawn points: demand {point}, ERA5 {era5_point}, radiation station "
        f"{radiation_station}, weather station {weather_station}",
        flush=True,
    )
    series_of: dict[tuple[str, str, str], truths.TruthSeries] = {}

    def series(truth: str, group: str, site: str | None) -> truths.TruthSeries | None:
        if site is None:
            return None
        key = (truth, group, site)
        if key not in series_of:
            lo, hi = span(truth=truth, first=args.first, last=args.last)
            loaded = load_series(truth=truth, group=group, site=site, first=lo, last=hi)
            if loaded is None:
                return None
            series_of[key] = loaded
        return series_of[key]

    # Shortwave days.
    shortwave_truth = "cams15" if truths.CAMS15_PATH.exists() else "sarah"
    examples: dict[str, list[Example]] = {}
    sw = series(shortwave_truth, "shortwave", point)
    examples["shortwave_demand"] = []
    if sw is not None:
        for category, candidates in shortwave_categories(sw).items():
            day = draw_one(rng=rng, candidates=candidates, label=f"shortwave {category}")
            if day is not None:
                examples["shortwave_demand"].append(
                    Example(shortwave_truth, "shortwave", point, day, category)
                )
    for key, truth, site in (
        ("shortwave_era5", "era5", era5_point),
        ("shortwave_station", "midas_radiation", radiation_station),
    ):
        found = series(truth, "shortwave", site)
        examples[key] = []
        if found is not None and site is not None:
            candidates = any_days(found)
            for _ in range(2):
                day = draw_one(rng=rng, candidates=candidates, label=f"shortwave {truth}")
                if day is not None:
                    examples[key].append(Example(truth, "shortwave", site, day, "any day"))

    # The other groups: three days each, against ERA5 and against MIDAS Open where it measures.
    pressure = series("era5", "surface_pressure", era5_point)
    wind = series("era5", "wind_10m", era5_point)
    fronts = front_days(pressure=pressure, wind=wind) if pressure and wind else []
    rain = series("era5", "precipitation", era5_point)
    rain_kinds = rain_days(rain) if rain is not None else {"showery": [], "long rain": []}
    for group in (
        "longwave",
        "precipitation",
        "temperature",
        "dew_point",
        "wind_10m",
        "wind_100m",
        "surface_pressure",
    ):
        for truth, site in (("era5", era5_point), ("midas", weather_station)):
            if truth not in truths.TRUTHS_OF[group]:  # ty: ignore[invalid-argument-type]
                continue
            found = series(truth, group, site)
            key = f"{group}_{truth}"
            examples[key] = []
            if found is None or site is None:
                continue
            plan: list[tuple[str, list[date]]]
            if group == "precipitation":
                plan = [("showery", rain_kinds["showery"]), ("long rain", rain_kinds["long rain"])]
                plan.append(("any day", any_days(found)))
            elif group in ("wind_10m", "wind_100m", "surface_pressure"):
                complete = set(any_days(found))
                plan = [("frontal passage", [d for d in fronts if d in complete])]
                plan += [("any day", sorted(complete))] * 2
            else:
                plan = [("any day", any_days(found))] * 3
            for category, candidates in plan:
                day = draw_one(rng=rng, candidates=candidates, label=f"{group} {truth} {category}")
                if day is not None:
                    examples[key].append(Example(truth, group, site, day, category))
    for key, chosen in examples.items():
        print(f"{key}: {[f'{e.day} ({e.category})' for e in chosen]}", flush=True)

    # Test 2 runs.
    runs = args.runs or sorted(
        date.fromisoformat(p.name.removeprefix("run=")) for p in (out / "test2").glob("run=*")
    )
    points = test2.points_table(sites=[point])
    test2_figures(rng=rng, runs=runs, point=points.row(0, named=True), folder=folder)

    # The example-day figures.
    figures = [
        ("shortwave_demand", ["shortwave"], "Shortwave at a demand point", True),
        ("shortwave_era5", ["shortwave"], "Shortwave at an ERA5 grid point", False),
        ("shortwave_station", ["shortwave"], "Shortwave at a MIDAS Open radiation station", False),
    ]
    for group in (
        "longwave",
        "precipitation",
        "temperature",
        "dew_point",
        "wind_10m",
        "wind_100m",
        "surface_pressure",
    ):
        variables = {
            "dew_point": ["dew_point", "relative_humidity"],
            "wind_10m": ["wind_10m", "u", "v"],
            "wind_100m": ["wind_100m", "u", "v"],
        }.get(group, [group])
        for truth in ("era5", "midas"):
            key = f"{group}_{truth}"
            if key in examples:
                figures.append(
                    (key, variables, f"{NAMES[group]} against {TRUTH_NAMES[truth]}", True)
                )
    # Each figure is drawn in the 3-hourly regime and again in the 6-hourly regime, on the same
    # days: the seeded rule is not redrawn, so it picks the same days.
    for number, (key, variables, title, zoom) in enumerate(figures, start=1):
        if not examples.get(key):
            continue
        for regime, suffix in (("3-hourly", ""), ("6-hourly", "_6h")):
            example_figure(
                examples=examples[key],
                series_of=series_of,
                variables=variables,
                number=f"E{number}{'b' if suffix else ''}",
                title=f"{title} ({regime} windows)",
                folder=folder,
                name=f"examples_{key}{suffix}",
                zoom=zoom,
                regime=regime,
            )

    # The statistics.
    knots1 = report.read_tables(folder=out, name="knots")
    if knots1 is not None:
        first_primary = pl.struct("group", "truth").map_elements(
            lambda r: r["truth"] == truths.primary_truths(r["group"])[0], return_dtype=pl.Boolean
        )
        knot_profile_figure(
            knots=knots1.filter(
                (pl.col("variant") == "all") & (pl.col("regime") == "3-hourly") & first_primary
            ),
            label="Test 1, each group's first primary truth",
            folder=folder,
            name="K1",
        )
    knot_paths = sorted((out / "test2").glob("run=*/knots.parquet"))
    if knot_paths:
        knots2 = pl.concat([pl.read_parquet(p) for p in knot_paths], how="diagonal_relaxed")
        knot_profile_figure(
            knots=knots2.filter((pl.col("series") == "mean") & (pl.col("regime") == "3-hourly")),
            label="Test 2, ensemble mean",
            folder=folder,
            name="K2",
        )
        knot_profile_figure(
            knots=knots2.filter(pl.col("series") == "mean"),
            label="Test 2, ensemble mean",
            folder=folder,
            name="K3",
            by_lead=True,
        )
        knot_profile_figure(
            knots=knots2.filter((pl.col("series") == "sd") & (pl.col("regime") == "3-hourly")),
            label="Test 2, ensemble standard deviation",
            folder=folder,
            name="K4",
        )
        knot_profile_figure(
            knots=knots2.filter(pl.col("series") == "sd"),
            label="Test 2, ensemble standard deviation",
            folder=folder,
            name="K5",
            by_lead=True,
        )
    report_path = out / "report.json"
    if report_path.exists():
        contrast_figure(contrasts=json.loads(report_path.read_text())["contrasts"], folder=folder)
    precipitation_figure(folder=folder)


if __name__ == "__main__":
    main()
