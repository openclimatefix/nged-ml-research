"""Experiment 793: print the numbers the write-up quotes beyond `e00793_score.py`, and draw figures.

Reads the stored outputs in the experiment's data folder (`fits/`, `benchmarks/`, `tables/`, and
`logs/`) and refits nothing. Prints, each block labelled:

1. per origin and for the `GK-era5` check: the test hours, the MAE of `g` and `gk`, the fold-by-
   local-hour cells where either MAE exceeds `LARGE_CELL_MW`, and the largest mean |G − GK| of any
   fold-hour;
2. at the headline origin, for `MIDDAY_FOLDS`: the midday mean errors of `g` and `gk`, the MAE of
   `g`, the days whose midday mean error is positive, and ENS day-ahead against ERA5 short-wave
   radiation over `MIDDAY_UTC_HOURS`;
3. at the headline origin: the MAE of `gk`, `g`, and NESO per local hour and per fold month;
4. the solar floor and clamp counts of the headline origin's test rows per local hour;
5. the compute: no GPU, and the CPU-hours summed from the GAM logs' per-fold seconds.

The report is also written to `logs/report.txt`. Draws three figures into this experiment's
`docs/ml-experiments/` folder: `monthly_mae.svg`, `mae_by_hour.svg`, and `example_weeks.svg`. Run
each SVG through `npx svgo@4 --multipass --precision=1 --final-newline` before committing it.

```bash
PYTHONPATH=<this folder>:<folder of 778> .venv/bin/python <this folder>/post/e00793_report.py
```
"""

import re
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import plotting.ocf_theme as ocf
import polars as pl
from e00778_report import LINE_WITH_DOT_SYMBOL
from e00793_score import scored_rows
from e00793_settings import EXPERIMENT_DIR, EXPERIMENT_SLUG, GB_793

from studies import charts

FIGURE_DIR: Final[Path] = (
    Path(__file__).resolve().parents[3] / "docs" / "ml-experiments" / EXPERIMENT_SLUG
)
"""The experiment's docs folder, beside its `result.md`."""
LARGE_CELL_MW: Final[float] = 2000.0
"""A fold-by-local-hour cell is listed when the MAE of `g` or `gk` exceeds this, MW."""
MIDDAY_FOLDS: Final[tuple[str, ...]] = ("2024-09", "2025-10", "2026-03")
MIDDAY_LOCAL_HOURS: Final[tuple[int, ...]] = (10, 11, 12, 13, 14)
MIDDAY_UTC_HOURS: Final[tuple[int, ...]] = (9, 10, 11, 12, 13)
ERA5_CHECK_YEAR: Final[str] = "2025"
"""The year of the `GK-era5` check, whose gap to NESO section 3 prints."""
FLOOR_SHARE_LOCAL_HOURS: Final[tuple[int, int]] = (8, 15)
"""The local hours, both inclusive, over which the floored share of test rows is printed."""
GAM_LOG_PATTERN: Final[str] = "real_gam_*.log"
FOLD_SECONDS: Final[re.Pattern[str]] = re.compile(r"^Fold (\S+): .*?(\d+) s;")
SECONDS_PER_HOUR: Final[int] = 3600
FIGURE_ARMS: Final[tuple[str, ...]] = ("gk", "g", "neso")
COLOURS: Final[dict[str, str]] = {
    "target": ocf.BLACK_1,
    "gk": ocf.BRAND_ORANGE,
    "g": ocf.DATA_PURPLE,
    "neso": ocf.DATA_SKY,
}
"""One explicit colour per series. Orange, purple, and sky with the black of the actuals keep a
CIE76 distance of at least 42 between every pair under simulated deuteranopia, protanopia, and
tritanopia; Data Blue is left out because it sits too close to Data Purple under deuteranopia."""
NAMES: Final[dict[str, str]] = {
    "target": "Actual demand (INDO)",
    "gk": "GAM with Kalman filter",
    "g": "GAM",
    "neso": "NESO day-ahead",
}
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 80
"""The plot area's width: the docs text column less the y axis's labels and title."""
SUBTITLE_CHARACTERS: Final[int] = 132
"""Roughly how many characters of 11-pixel subtitle text fit across `WIDTH`."""
SCOPE: Final[str] = (
    "Great Britain's national demand, every hour of target day D+1, forecast at 09:00 UTC on day "
    "D; actuals are INDO (Initial National Demand Outturn); January 2023 to May 2026."
)
WINTER_WEEK: Final[date] = date(2025, 1, 13)
SUMMER_WEEK: Final[date] = date(2025, 7, 14)
"""The Mondays that start the example weeks, in local dates."""
DAYS_PER_WEEK: Final[int] = 7


class Report:
    """Print lines and keep them for `logs/report.txt`."""

    def __init__(self) -> None:
        """Start an empty report."""
        self.lines: list[str] = []

    def __call__(self, text: object = "") -> None:
        """Print a line and keep it."""
        print(text, flush=True)
        self.lines.append(str(text))

    def write(self, *, path: Path) -> None:
        """Write every kept line to a file.

        Args:
            path: The file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n")


def wrap(*, text: str, width: int = SUBTITLE_CHARACTERS) -> list[str]:
    """Return the text split into lines of at most `width` characters, at spaces.

    Args:
        text: The text.
        width: The most characters per line.

    Returns:
        The lines.
    """
    lines: list[str] = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def mae(*, arm: str) -> pl.Expr:
    """Return the expression for an arm's MAE against `target`, MW."""
    return (pl.col(arm) - pl.col("target")).abs().mean()


def gam_rows(*, name: str) -> pl.DataFrame:
    """Return one stored GAM fit file's test rows that have an actual.

    Args:
        name: The file's stem after `gam_`, such as `09utc` or `09utc_era5_check`.

    Returns:
        The rows, with `fold_month` (`YYYY-MM`) taken from `fold`.
    """
    return (
        pl.read_parquet(EXPERIMENT_DIR / "fits" / f"gam_{name}.parquet")
        .filter(pl.col("target").is_not_null())
        .with_columns(fold_month=pl.col("fold").str.extract(r"(\d{4}-\d{2})$"))
    )


def print_gam_cells(*, report: Report) -> None:
    """Print each origin's and the ERA5 check's MAE, large fold-hour cells, and largest |G − GK|.

    Args:
        report: The report.
    """
    report("## 1. GAM test hours, MAE, and fold-by-local-hour cells")
    names = [origin.name for origin in GB_793.origins] + [f"{GB_793.headline.name}_era5_check"]
    for name in names:
        rows = gam_rows(name=name)
        overall = rows.select(g=mae(arm="g"), gk=mae(arm="gk")).row(0, named=True)
        report(
            f"{name}: {rows.height} test hours with an actual; MAE G {overall['g']:.1f} MW, "
            f"GK {overall['gk']:.1f} MW"
        )
        cells = (
            rows.group_by("fold", "local_hour")
            .agg(
                rows=pl.len(),
                g_mae=mae(arm="g"),
                gk_mae=mae(arm="gk"),
                gap=(pl.col("g") - pl.col("gk")).abs().mean(),
            )
            .sort("fold", "local_hour")
        )
        large = cells.filter((pl.col("g_mae") > LARGE_CELL_MW) | (pl.col("gk_mae") > LARGE_CELL_MW))
        report(f"  fold-hours with G or GK MAE above {LARGE_CELL_MW:,.0f} MW: {large.height}")
        for cell in large.iter_rows(named=True):
            report(
                f"    {cell['fold']} local hour {cell['local_hour']:2d}: {cell['rows']} rows, "
                f"G {cell['g_mae']:.0f} MW, GK {cell['gk_mae']:.0f} MW"
            )
        widest = cells.sort("gap", descending=True).row(0, named=True)
        report(
            f"  largest mean |G - GK| over fold-hours: {widest['gap']:.0f} MW at {widest['fold']} "
            f"local hour {widest['local_hour']} ({widest['rows']} rows)"
        )


def print_midday(*, report: Report) -> None:
    """Print the headline origin's midday errors and the midday short-wave of `MIDDAY_FOLDS`.

    Args:
        report: The report.
    """
    headline = GB_793.headline.name
    first, last = MIDDAY_LOCAL_HOURS[0], MIDDAY_LOCAL_HOURS[-1]
    report(
        f"\n## 2. Midday errors at {headline}, local hours {first} to {last} "
        "(error = target - forecast, MW)"
    )
    midday = gam_rows(name=headline).filter(
        pl.col("fold_month").is_in(MIDDAY_FOLDS) & pl.col("local_hour").is_in(MIDDAY_LOCAL_HOURS)
    )
    for (month,), part in midday.sort("fold_month").group_by("fold_month", maintain_order=True):
        days = part.group_by("local_date").agg(
            g=(pl.col("target") - pl.col("g")).mean(),
            gk=(pl.col("target") - pl.col("gk")).mean(),
        )
        summary = part.select(
            g=(pl.col("target") - pl.col("g")).mean(),
            gk=(pl.col("target") - pl.col("gk")).mean(),
            g_mae=mae(arm="g"),
        ).row(0, named=True)
        report(
            f"{month}: mean error G {summary['g']:+.0f} MW, GK {summary['gk']:+.0f} MW; MAE G "
            f"{summary['g_mae']:.0f} MW; days with a positive midday mean error: G "
            f"{(days['g'] > 0).sum()} of {days.height}, GK {(days['gk'] > 0).sum()} of "
            f"{days.height}"
        )
    era5 = pl.read_parquet(EXPERIMENT_DIR / "tables" / "era5_national.parquet")
    ens = pl.read_parquet(
        EXPERIMENT_DIR / "tables" / "ens_day_ahead.parquet", columns=["time", "ssrd_day_ahead"]
    )
    radiation = (
        era5.join(ens, on="time", how="inner")
        .with_columns(month=pl.col("time").dt.strftime("%Y-%m"))
        .filter(
            pl.col("month").is_in(MIDDAY_FOLDS)
            & pl.col("time").dt.hour().is_in(MIDDAY_UTC_HOURS)
            & pl.col("ssrd_day_ahead").is_not_null()
        )
        .group_by("month")
        .agg(hours=pl.len(), ens=pl.col("ssrd_day_ahead").mean(), era5=pl.col("ssrd_w_m2").mean())
        .sort("month")
    )
    first, last = MIDDAY_UTC_HOURS[0], MIDDAY_UTC_HOURS[-1]
    report(f"Mean short-wave radiation at UTC hours {first} to {last}, W/m²:")
    for row in radiation.iter_rows(named=True):
        report(
            f"  {row['month']}: ENS day-ahead {row['ens']:.1f}, ERA5 {row['era5']:.1f}, ENS minus "
            f"ERA5 {row['ens'] - row['era5']:+.1f} ({row['hours']} hours)"
        )


def print_neso_comparison(*, report: Report, rows: pl.DataFrame) -> None:
    """Print the MAE of `gk`, `g`, and NESO per local hour and per fold month.

    Args:
        report: The report.
        rows: The headline origin's scored rows.
    """
    report(f"\n## 3. MAE per local hour and per fold month at {GB_793.headline.name}, MW")
    by_hour = (
        rows.group_by("local_hour")
        .agg(hours=pl.len(), **{arm: mae(arm=arm) for arm in FIGURE_ARMS})
        .sort("local_hour")
    )
    for row in by_hour.iter_rows(named=True):
        report(
            f"  local hour {row['local_hour']:2d} ({row['hours']} hours): GK {row['gk']:.0f}, "
            f"G {row['g']:.0f}, NESO {row['neso']:.0f}"
        )
    by_month = monthly(rows=rows)
    for row in by_month.iter_rows(named=True):
        report(
            f"  {row['fold_month']} ({row['hours']} hours): GK {row['gk']:.0f}, G {row['g']:.0f}, "
            f"NESO {row['neso']:.0f}"
        )
    wins = (by_month["gk"] < by_month["neso"]).sum()
    report(f"Months where GK's MAE is below NESO's: {wins} of {by_month.height}")
    year = rows.filter(pl.col("fold_month").str.starts_with(ERA5_CHECK_YEAR)).select(
        hours=pl.len(), **{arm: mae(arm=arm) for arm in FIGURE_ARMS}
    )
    gk_year, neso_year = year["gk"].item(), year["neso"].item()
    report(
        f"{ERA5_CHECK_YEAR}, the GK-era5 check's year ({year['hours'].item()} hours): "
        f"GK {gk_year:.1f}, NESO {neso_year:.1f}, gap {gk_year - neso_year:.1f}"
    )


def monthly(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the MAE of every figure arm per fold month, with the month's first day.

    Args:
        rows: The headline origin's scored rows.

    Returns:
        Columns `fold_month`, `month_start`, `hours`, and one MAE column per arm, MW.
    """
    return (
        rows.group_by("fold_month")
        .agg(hours=pl.len(), **{arm: mae(arm=arm) for arm in FIGURE_ARMS})
        .with_columns(month_start=pl.col("fold_month").str.to_date(format="%Y-%m"))
        .sort("fold_month")
    )


def print_solar_flags(*, report: Report) -> None:
    """Print the headline origin's floored and clamped solar test rows per local hour.

    Args:
        report: The report.
    """
    headline = GB_793.headline.name
    rows = gam_rows(name=headline)
    report(f"\n## 4. Solar input flags on {headline} test rows ({rows.height} rows)")
    counts = (
        rows.group_by("local_hour")
        .agg(
            floored=pl.col("solar_floored").sum(),
            clamped=pl.col("solar_clamped").sum(),
            clamped_constant=(pl.col("solar_clamped") & pl.col("solar_constant_hour")).sum(),
        )
        .filter(pl.col("floored") + pl.col("clamped") > 0)
        .sort("local_hour")
    )
    for row in counts.iter_rows(named=True):
        report(
            f"  local hour {row['local_hour']:2d}: floored {row['floored']}, clamped "
            f"{row['clamped']}, clamped at an hour of constant training solar "
            f"{row['clamped_constant']}"
        )
    totals = rows.select(
        floored=pl.col("solar_floored").sum(),
        clamped=pl.col("solar_clamped").sum(),
        clamped_constant=(pl.col("solar_clamped") & pl.col("solar_constant_hour")).sum(),
    ).row(0, named=True)
    report(
        f"  all hours: floored {totals['floored']}, clamped {totals['clamped']}, clamped at an "
        f"hour of constant training solar {totals['clamped_constant']}"
    )
    first, last = FLOOR_SHARE_LOCAL_HOURS
    daytime = rows.filter(pl.col("local_hour").is_between(first, last))
    floored = daytime["solar_floored"].sum()
    report(
        f"  local hours {first} to {last}: {floored} of {daytime.height} test rows floored "
        f"({floored / daytime.height:.2%})"
    )


def print_compute(*, report: Report) -> None:
    """Print the GPU use and the CPU-hours summed from each GAM log's per-fold seconds.

    Args:
        report: The report.
    """
    report("\n## 5. Compute")
    report("GPU-hours: none (the GAM and the Kalman filter run on CPU)")
    total = 0
    for log in sorted((EXPERIMENT_DIR / "logs").glob(GAM_LOG_PATTERN)):
        matches = [FOLD_SECONDS.match(line) for line in log.read_text().splitlines()]
        seconds = [int(match.group(2)) for match in matches if match]
        total += sum(seconds)
        report(
            f"  {log.name}: {len(seconds)} folds, {sum(seconds):,} s "
            f"({sum(seconds) / SECONDS_PER_HOUR:.2f} CPU-hours)"
        )
    report(f"Total: {total:,} s ({total / SECONDS_PER_HOUR:.2f} CPU-hours)")


def colour_scale(*, keys: list[str], with_dots: bool) -> alt.Color:
    """Return a colour encoding with one explicit colour per series and a matching legend glyph.

    Args:
        keys: The series, in legend order.
        with_dots: Whether the marks are lines with a dot at each point.

    Returns:
        The colour encoding.
    """
    legend = alt.Legend(
        title=None,
        orient="top",
        symbolType=LINE_WITH_DOT_SYMBOL if with_dots else "stroke",
        symbolSize=150 if with_dots else 200,
        symbolStrokeWidth=2,
        labelLimit=0,
    )
    return alt.Color(
        "series:N",
        scale=alt.Scale(domain=[NAMES[k] for k in keys], range=[COLOURS[k] for k in keys]),
        legend=legend,
        sort=[NAMES[k] for k in keys],
    )


def titled(*, text: str, subtitle: str) -> alt.TitleParams:
    """Return a left-anchored title with the subtitle wrapped to the plot area."""
    return alt.TitleParams(text=text, subtitle=wrap(text=subtitle), anchor="start")


def long_by(*, frame: pl.DataFrame, index: str) -> pl.DataFrame:
    """Return one row per index value and arm, with the arm's display name in `series`."""
    return frame.unpivot(
        index=index, on=list(FIGURE_ARMS), variable_name="key", value_name="mae"
    ).with_columns(series=pl.col("key").replace_strict(NAMES))


def monthly_chart(*, rows: pl.DataFrame) -> alt.Chart:
    """Return the MAE per fold month of `gk`, `g`, and NESO at the headline origin."""
    frame = long_by(
        frame=monthly(rows=rows).select("month_start", *FIGURE_ARMS), index="month_start"
    )
    january_and_july = [
        date(year, month, 1).isoformat() for year in range(2023, 2027) for month in (1, 7)
    ]
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="line", point=True, strokeWidth=1.5))
        .encode(
            x=alt.X(
                "month_start:T",
                title="Month of the target day",
                axis=alt.Axis(values=january_and_july, format="%b %Y", labelAngle=0),
            ),
            y=alt.Y("mae:Q", title="MAE (MW; smaller is better)"),
            color=colour_scale(keys=list(FIGURE_ARMS), with_dots=True),
            tooltip=["series:N", alt.Tooltip("month_start:T", format="%B %Y"), "mae:Q"],
        )
        .properties(
            width=WIDTH,
            height=240,
            title=titled(
                text="Mean absolute error per month: the GAMs against NESO's day-ahead forecast",
                subtitle=f"Each dot is one month's mean over its hours. {SCOPE}",
            ),
        )
    )


def hour_chart(*, rows: pl.DataFrame) -> alt.Chart:
    """Return the MAE per local hour of `gk`, `g`, and NESO at the headline origin."""
    by_hour = rows.group_by("local_hour").agg(**{arm: mae(arm=arm) for arm in FIGURE_ARMS})
    frame = long_by(frame=by_hour.sort("local_hour"), index="local_hour")
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="line", point=True, strokeWidth=1.5))
        .encode(
            x=alt.X(
                "local_hour:Q",
                title="Hour of the day (UK local time, hour start)",
                axis=alt.Axis(values=[0, 6, 12, 18]),
                scale=alt.Scale(domain=[0, 23], nice=False),
            ),
            y=alt.Y("mae:Q", title="MAE (MW; smaller is better)"),
            color=colour_scale(keys=list(FIGURE_ARMS), with_dots=True),
            tooltip=["series:N", "local_hour:Q", "mae:Q"],
        )
        .properties(
            width=WIDTH,
            height=240,
            title=titled(
                text="Mean absolute error by hour of the day",
                subtitle=f"Each dot is one hour's mean over every scored day. {SCOPE}",
            ),
        )
    )


def week_rows(*, rows: pl.DataFrame, first: date) -> pl.DataFrame:
    """Return the scored rows of the seven local days from `first`.

    Args:
        rows: The headline origin's scored rows.
        first: The week's first local date.

    Returns:
        The week's rows.

    Raises:
        ValueError: If any of the seven local days lacks a scored row.
    """
    week = rows.filter(
        pl.col("local_date").is_between(first, first + timedelta(days=DAYS_PER_WEEK - 1))
    ).sort("time")
    if week["local_date"].n_unique() != DAYS_PER_WEEK or week.height < DAYS_PER_WEEK * 23:
        msg = f"the week from {first} is not fully inside the scored rows ({week.height} rows)"
        raise ValueError(msg)
    return week


def weeks_chart(*, rows: pl.DataFrame) -> alt.VConcatChart:
    """Return the winter and summer example weeks of actual demand, `gk`, and NESO."""
    keys = ["target", "gk", "neso"]
    panels = []
    for label, first in (("Winter", WINTER_WEEK), ("Summer", SUMMER_WEEK)):
        week = week_rows(rows=rows, first=first)
        long = week.unpivot(
            index="time", on=keys, variable_name="key", value_name="mw"
        ).with_columns(series=pl.col("key").replace_strict(NAMES))
        last = first + timedelta(days=DAYS_PER_WEEK - 1)
        panels.append(
            alt.Chart(long, mark=alt.MarkDef(type="line", strokeWidth=1.5))
            .encode(
                x=alt.X(
                    "time:T",
                    title=(
                        f"{label} week, Monday {first:%-d %B} to Sunday {last:%-d %B %Y}"
                        " (UK local dates; axis in UTC)"
                    ),
                    axis=alt.Axis(format="%a %-d", tickCount=DAYS_PER_WEEK, labelAngle=0),
                ),
                y=alt.Y("mw:Q", title="Demand (MW)", scale=alt.Scale(zero=False)),
                color=colour_scale(keys=keys, with_dots=False),
                tooltip=["series:N", alt.Tooltip("time:T", format="%a %d %b %H:%M"), "mw:Q"],
            )
            .properties(width=WIDTH, height=190)
        )
    return alt.vconcat(*panels).properties(
        title=titled(
            text="Two example weeks: actual demand, the GAM with Kalman filter, and NESO",
            subtitle=f"Hourly, in MW; the closer a forecast to the black line, the better. {SCOPE}",
        )
    )


def main() -> None:
    """Print the report, write it to `logs/report.txt`, and draw the figures."""
    pl.Config.set_tbl_rows(100)
    report = Report()
    rows = scored_rows(root=EXPERIMENT_DIR, origin=GB_793.headline)
    print_gam_cells(report=report)
    print_midday(report=report)
    print_neso_comparison(report=report, rows=rows)
    print_solar_flags(report=report)
    print_compute(report=report)
    report.write(path=EXPERIMENT_DIR / "logs" / "report.txt")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "monthly_mae.svg": monthly_chart(rows=rows),
        "mae_by_hour.svg": hour_chart(rows=rows),
        "example_weeks.svg": weeks_chart(rows=rows),
    }
    for name, chart in figures.items():
        chart.save(str(FIGURE_DIR / name))
    print("Figures:", ", ".join(str(FIGURE_DIR / name) for name in figures), flush=True)


if __name__ == "__main__":
    main()
