"""Draw experiment 749's stop-rule figures: area-mean against home-cell ENS shortwave.

Experiment 749 compares the ECMWF ENS forecast averaged over each grid supply point's (GSP's) NESO
region (`kind == "area"`) with the forecast at the GSP's own grid cell (`kind == "home"`). Both
figures read lead day 0 only, from origins on or after 2025-11-01 and valid times before
2026-07-01, on the half-hours ending 09:00 to 15:30 UTC. Lead day 0 is
`(valid - origin in hours - 3) // 24 == 0`, because the scored window starts 3 hours after the
origin.

- `area_vs_home_shortwave.svg`: one panel per GSP, home-cell shortwave anomaly on x against
  area-mean shortwave anomaly on y, with a 1:1 line. An anomaly is the value minus its mean over
  the same GSP, calendar month, and half-hour of day.
- `area_vs_home_example_days.svg`: the two lines on the 7 consecutive days of May 2026 whose daily
  mean home-cell midday shortwave (averaged over both GSPs) varies most from day to day.

Run:

    .venv/bin/python \
        ml-experiments/00749-gsp-weather-over-the-served-area/e00749_stop_figures.py
"""

import datetime as dt
import subprocess
import textwrap
from pathlib import Path
from typing import Final

import altair as alt
import polars as pl
from plotting import ocf_theme as t  # registers and enables the OCF theme
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DATA: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00749-gsp-weather-over-the-served-area"
DOCS: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "ml-experiments"
    / "00749-gsp-weather-over-the-served-area"
)
"""The experiment page's folder, where the figures go."""
FIRST_INIT: Final[str] = "2025-11-01"
CUTOFF: Final[dt.datetime] = dt.datetime(2026, 7, 1, tzinfo=dt.UTC)
"""Valid times on or after this instant are excluded."""
MIDDAY_HOURS: Final[tuple[int, int]] = (9, 15)
"""UTC hours of the half-hour ends kept: labels 09:00 to 15:30."""
NAME_OF_SERIES: Final[dict[int, str]] = {28: "Bicker Fen", 27: "Walpole"}
MAX_POINTS: Final[int] = 4_000
"""The most points drawn per panel of the scatter figure."""
SAMPLE_SEED: Final[int] = 749
EXAMPLE_MONTH: Final[tuple[int, int]] = (2026, 5)
EXAMPLE_DAYS: Final[int] = 7
WIDTH: Final[int] = 680
"""The docs text column's width in pixels (`studies.charts.CONTENT_WIDTH_PX`)."""
SUBTITLE_CHARS: Final[int] = 118
AREA: Final[str] = "Mean over the GSP's NESO region"
HOME: Final[str] = "GSP's own grid cell"
MAX_SVG_BYTES: Final[int] = 500_000


def load() -> pl.DataFrame:
    """Read lead-day-0 midday shortwave, one row per GSP and valid time, area and home side by side.

    Returns:
        Columns `time_series_id`, `valid`, `area`, `home` (W/m²), `month`, and `half_hour`.
    """
    files = [
        path
        for path in sorted((DATA / "inputs" / "ens_runs").glob("init=*.parquet"))
        if FIRST_INIT <= path.stem.removeprefix("init=") < CUTOFF.date().isoformat()
    ]
    long = (
        pl.scan_parquet(files)
        .select("time_series_id", "kind", "origin_us", "valid_us", "shortwave")
        .with_columns(
            valid=pl.from_epoch("valid_us", time_unit="us").dt.replace_time_zone("UTC"),
            origin=pl.from_epoch("origin_us", time_unit="us").dt.replace_time_zone("UTC"),
        )
        .with_columns(lead_day=((pl.col("valid") - pl.col("origin")).dt.total_hours() - 3) // 24)
        .filter(
            pl.col("lead_day") == 0,
            pl.col("valid") < CUTOFF,
            pl.col("valid").dt.hour().is_between(*MIDDAY_HOURS),
        )
        .collect()
    )
    wide = long.pivot(on="kind", index=["time_series_id", "valid"], values="shortwave")
    if wide.select("time_series_id", "valid").is_duplicated().any():
        msg = "more than one lead-day-0 row per GSP and valid time"
        raise ValueError(msg)
    return wide.with_columns(
        month=pl.col("valid").dt.month(),
        half_hour=pl.col("valid").dt.hour() * 2 + pl.col("valid").dt.minute() // 30,
    ).sort("time_series_id", "valid")


def anomalies(*, wide: pl.DataFrame) -> pl.DataFrame:
    """Subtract each GSP's month-by-half-hour mean from the area and home shortwave.

    Args:
        wide: The rows from `load`.

    Returns:
        `wide` with `area_anomaly` and `home_anomaly` (W/m²).
    """
    cell = ("time_series_id", "month", "half_hour")
    return wide.with_columns(
        (pl.col(name) - pl.col(name).mean().over(cell)).alias(f"{name}_anomaly")
        for name in ("area", "home")
    )


def wrap(*, text: str) -> list[str]:
    """Split a subtitle into lines that fit the plot area."""
    return textwrap.wrap(text, width=SUBTITLE_CHARS)


def scatter(*, rows: pl.DataFrame, correlation: dict[int, float]) -> alt.TopLevelMixin:
    """Draw area-mean anomaly against home-cell anomaly, one square panel per GSP.

    Args:
        rows: The rows from `anomalies`.
        correlation: The anomaly correlation per GSP series.

    Returns:
        The concatenated chart.
    """
    limit = float(
        rows.select(pl.max_horizontal(pl.col("area_anomaly", "home_anomaly").abs().max())).item()
    )
    domain = [-limit, limit]
    side = (WIDTH - 120) // 2
    panels = []
    for series, name in NAME_OF_SERIES.items():
        points = rows.filter(pl.col("time_series_id") == series)
        if points.height > MAX_POINTS:
            points = points.sample(n=MAX_POINTS, seed=SAMPLE_SEED)
        x = alt.X(
            "home_anomaly:Q",
            title="At the GSP's own cell (W/m²)",
            scale=alt.Scale(domain=domain, nice=False),
        )
        y = alt.Y(
            "area_anomaly:Q",
            title="Mean over the NESO region (W/m²)",
            scale=alt.Scale(domain=domain, nice=False),
        )
        dots = (
            alt.Chart(points.select("home_anomaly", "area_anomaly"))
            .mark_circle(size=6, opacity=0.35, color=t.ENSEMBLE_LINE, aria=False)
            .encode(x=x, y=y)  # ty: ignore[unresolved-attribute]
        )
        identity = (
            alt.Chart(pl.DataFrame({"home_anomaly": domain, "area_anomaly": domain}))
            .mark_line(color=t.BLACK_1, strokeDash=[4, 3], strokeWidth=1.5)
            .encode(x=x, y=y)  # ty: ignore[unresolved-attribute]
        )
        panels.append(
            alt.layer(dots, identity).properties(
                width=side,
                height=side,
                title=alt.TitleParams(
                    text=f"{name} GSP (series {series}), r = {correlation[series]:.3f}",
                    fontSize=13,
                    anchor="start",
                ),
            )
        )
    subtitle = wrap(
        text=(
            "Post hoc. ENS shortwave anomaly: the forecast minus its mean for the same GSP, "
            "month and "
            "half-hour. Lead day 0, half-hours ending 09:00 to 15:30 UTC, valid times 2025-11 to "
            "2026-06. Grey dot: one half-hour. Dashed line: area equals home cell. Anomaly "
            "correlation r: "
            + "; ".join(
                f"{NAME_OF_SERIES[s]} {correlation[s]:.3f} "
                f"({rows.filter(pl.col('time_series_id') == s).height:,} half-hours)"
                for s in NAME_OF_SERIES
            )
            + "."
        )
    )
    return alt.hconcat(*panels).properties(
        title=alt.TitleParams(
            text=[
                "Over the GSP's NESO region, the ENS forecasts almost the same",
                "midday sunshine as at the GSP's own grid cell",
            ],
            subtitle=subtitle,
            anchor="start",
        )
    )


def pick_week(*, wide: pl.DataFrame) -> dt.date:
    """Pick the first day of the 7-day May 2026 window with the most variable daily home shortwave.

    The daily mean is the midday home-cell shortwave averaged over both GSPs; the window's score is
    the variance of its 7 daily means. Only windows of 7 complete days inside the month compete.

    Args:
        wide: The rows from `load`.

    Returns:
        The window's first date.
    """
    year, month = EXAMPLE_MONTH
    daily = (
        wide.filter(pl.col("valid").dt.year() == year, pl.col("valid").dt.month() == month)
        .group_by(day=pl.col("valid").dt.date())
        .agg(home=pl.col("home").mean(), rows=pl.len())
        .sort("day")
    )
    full = 2 * (MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1) * len(NAME_OF_SERIES)
    daily = daily.with_columns(complete=pl.col("rows") == full)
    windows = (
        daily.with_columns(
            variance=pl.col("home").rolling_var(window_size=EXAMPLE_DAYS),
            complete_days=pl.col("complete").cast(pl.Int32).rolling_sum(window_size=EXAMPLE_DAYS),
            span=(pl.col("day") - pl.col("day").shift(EXAMPLE_DAYS - 1)).dt.total_days(),
        )
        .filter(pl.col("complete_days") == EXAMPLE_DAYS, pl.col("span") == EXAMPLE_DAYS - 1)
        .sort("variance", descending=True)
    )
    end = windows["day"][0]
    print(daily.with_columns(pl.col("home").round(1)))
    return end - dt.timedelta(days=EXAMPLE_DAYS - 1)


def example_days(*, wide: pl.DataFrame, first: dt.date) -> alt.TopLevelMixin:
    """Draw the area and home lines on the chosen days, one GSP per row and one day per column.

    Args:
        wide: The rows from `load`.
        first: The first chosen day.

    Returns:
        The faceted chart.
    """
    last = first + dt.timedelta(days=EXAMPLE_DAYS - 1)
    rows = (
        wide.filter(pl.col("valid").dt.date().is_between(first, last))
        .unpivot(
            index=["time_series_id", "valid"],
            on=["area", "home"],
            variable_name="kind",
            value_name="shortwave",
        )
        .with_columns(
            gsp=pl.col("time_series_id").replace_strict(
                {s: f"{n} (series {s})" for s, n in NAME_OF_SERIES.items()}
            ),
            day=pl.col("valid").dt.strftime("%a %-d %b"),
            day_index=pl.col("valid").dt.date().cast(pl.Int32),
            hour=pl.col("valid").dt.hour() + pl.col("valid").dt.minute() / 60,
            kind=pl.col("kind").replace_strict({"area": AREA, "home": HOME}),
        )
        .select("gsp", "day", "day_index", "hour", "kind", "shortwave")
    )
    day_order = rows.sort("day_index")["day"].unique(maintain_order=True).to_list()
    columns = len(day_order)
    chart = (
        alt.Chart(rows)
        .mark_line(strokeWidth=2, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "hour:Q",
                title=None,
                scale=alt.Scale(domain=[9, 15.5], nice=False),
                axis=alt.Axis(values=[9, 12, 15]),
            ),
            y=alt.Y("shortwave:Q", title="Shortwave (W/m²)"),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=[AREA, HOME], range=[t.BRAND_ORANGE, t.DATA_BLUE]),
                legend=alt.Legend(title=None, orient="top", direction="horizontal", labelLimit=0),
            ),
        )
        .properties(width=(WIDTH - 110) // columns, height=150)
        .facet(
            row=alt.Row("gsp:N", title=None, header=alt.Header(labelAngle=-90)),
            column=alt.Column("day:N", title=None, sort=day_order),
            spacing=6,
        )
    )
    return chart.properties(
        title=alt.TitleParams(
            text="The two ENS shortwave forecasts move together through cloudy and clear days",
            subtitle=wrap(
                text=(
                    f"Post hoc. Lead day 0, half-hours ending 09:00 to 15:30 UTC, {first:%-d} to "
                    f"{last:%-d %B %Y}: the {EXAMPLE_DAYS} consecutive days of May 2026 whose "
                    "daily mean home-cell shortwave varies most from day to day. x axis: UTC hour "
                    "at the end of the half-hour. Each day's lines join two forecast runs: the "
                    "half-hours to 11:30 come from the previous day's run, so a line can step "
                    "between 11:30 and 12:00."
                )
            ),
            anchor="start",
        )
    )


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write the chart as SVG beside the page, optimise it with svgo, and check its size."""
    path = DOCS / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
    )
    size = path.stat().st_size
    if size > MAX_SVG_BYTES:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"{path.name}: {size:,} bytes")


def main() -> None:
    """Print the anomaly correlations and the chosen days, and write both figures."""
    wide = load()
    rows = anomalies(wide=wide)
    table = (
        rows.group_by("time_series_id")
        .agg(
            anomaly_correlation=pl.corr("area_anomaly", "home_anomaly"),
            raw_correlation=pl.corr("area", "home"),
            rows=pl.len(),
        )
        .sort("time_series_id")
    )
    print(table)
    correlation = dict(table.select("time_series_id", "anomaly_correlation").iter_rows())
    save(chart=scatter(rows=rows, correlation=correlation), name="area_vs_home_shortwave")
    first = pick_week(wide=wide)
    print(f"chosen days: {first} to {first + dt.timedelta(days=EXAMPLE_DAYS - 1)}")
    save(chart=example_days(wide=wide, first=first), name="area_vs_home_example_days")


if __name__ == "__main__":
    main()
