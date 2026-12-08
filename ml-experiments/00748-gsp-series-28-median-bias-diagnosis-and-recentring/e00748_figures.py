"""Draw experiment 748's figures from `diagnosis.json`, `report.json`, and the stored forecasts.

Run after `e00748_diagnose.py` and `e00748_report.py`: `python e00748_figures.py`. Each SVG is
optimised with `npx svgo@4 --multipass --precision=1 --final-newline` and written beside the page.
"""

import json
import subprocess
import textwrap
from datetime import timedelta
from pathlib import Path
from typing import Final, cast

import altair as alt
import e00748_common as c
import polars as pl
from plotting import ocf_theme as t

DOCS: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "ml-experiments"
    / "00748-gsp-series-28-median-bias-diagnosis-and-recentring"
)
"""The page's folder, where the figures go."""

WIDTH: Final[int] = 680
"""The docs text column's width in pixels (`studies.charts.CONTENT_WIDTH_PX`)."""

SUBTITLE_CHARS: Final[int] = 92
"""Characters per subtitle line that fit the plot area."""

BANDS: Final[dict[str, str]] = {
    "0-1": t.BRAND_ORANGE,
    "1-3": t.DATA_GREEN,
    "3-7": t.DATA_BLUE,
    "7-14": t.DATA_SKY,
}
"""Lead bands in days and their colours."""

ARM_COLOURS: Final[dict[str, str]] = {
    "Arm R (as stored)": t.BRAND_ORANGE,
    "Recentred (selected arm)": t.DATA_BLUE,
    "Monthly hindsight oracle": t.DATA_GREEN,
}
"""Colours of the systems on the recentring figure."""


def wrap(*, text: str) -> list[str]:
    """Split a subtitle into lines that fit the plot area."""
    return textwrap.wrap(text, width=SUBTITLE_CHARS)


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write the chart as SVG, optimise it with svgo, and check its size."""
    path = DOCS / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    size = path.stat().st_size
    if size > 500_000:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {path} ({size:,} bytes)", flush=True)


def share_by_month(*, diagnosis: dict) -> alt.TopLevelMixin:
    """Return the share of readings below the median by month and lead band."""
    frame = pl.DataFrame(diagnosis["by_month_and_band"]).with_columns(
        share=100 * pl.col("share_below_median")
    )
    colour = alt.Scale(domain=list(BANDS), range=list(BANDS.values()))
    lines = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(point=True, aria=False)
        .encode(
            x=alt.X("month:O", title="Origin month", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y(
                "share:Q",
                title="Readings below the median forecast (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            color=alt.Color(
                "band:N",
                scale=colour,
                title="Lead (days)",
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
        )
    )
    rule = (
        alt.Chart(pl.DataFrame({"y": [50.0]}))  # ty: ignore[missing-attribute]
        .mark_rule(color="#555555", strokeDash=[4, 3])
        .encode(y="y:Q")
    )
    return (
        alt.layer(rule, lines)
        .properties(
            width=WIDTH - 80,
            height=260,
            title=alt.Title(
                "Series 28: the median forecast runs high or low for whole months, at every lead",
                anchor="start",
                subtitle=wrap(
                    text=(
                        "Share of readings below arm R's median forecast, by origin month and "
                        "lead band; dashed line: 50%, a well-placed median. Above 50% means the"
                        " forecast is too high. Experiment 740's stored forecasts, both seeds, "
                        "2025-11 to 2026-10."
                    )
                ),
            ),
        )
        .configure_view(stroke=None)  # ty: ignore[invalid-explicit-return]
    )


def level_history(*, diagnosis: dict) -> alt.TopLevelMixin:
    """Return series 28's quarterly mean reading at midday and at night since 2019."""
    frame = (
        pl.DataFrame(diagnosis["level_history"])
        .filter(pl.col("part") != "shoulder", pl.col("readings") > 400)
        .with_columns(
            date=pl.col("quarter").str.slice(0, 4)
            + "-"
            + ((pl.col("quarter").str.slice(5, 1).cast(pl.Int32) - 1) * 3 + 2)
            .cast(pl.String)
            .str.zfill(2)
            + "-15",
            part=pl.col("part").replace(
                {"midday": "Midday (09:00 to 15:30 UTC)", "night": "Night (21:00 to 04:30 UTC)"}
            ),
        )
    )
    colour = alt.Scale(
        domain=["Midday (09:00 to 15:30 UTC)", "Night (21:00 to 04:30 UTC)"],
        range=[t.BRAND_ORANGE, t.DATA_BLUE],
    )
    lines = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(point=True, aria=False)
        .encode(
            x=alt.X(
                "date:T",
                title=None,
                axis=alt.Axis(format="%Y", labelAngle=0, tickCount={"interval": "year", "step": 1}),
            ),
            y=alt.Y("mean_mw:Q", title="Mean reading (MW; negative is export)"),
            color=alt.Color(
                "part:N",
                scale=colour,
                title=None,
                legend=alt.Legend(orient="top", direction="horizontal", labelLimit=0),
            ),
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))  # ty: ignore[missing-attribute]
        .mark_rule(color=t.GREY_2)
        .encode(y="y:Q")
    )
    return (
        alt.layer(zero, lines)
        .properties(
            width=WIDTH - 80,
            height=240,
            title=alt.Title(
                "Series 28's spring midday export has grown every year since 2022",
                anchor="start",
                subtitle=wrap(
                    text=(
                        "Quarterly mean of the readings (MW, right sign) at Bicker Fen 132kV, "
                        "quarters with over 400 readings in the time block. Spring midday: -30 "
                        "MW in 2024, -113 MW in 2026."
                    )
                ),
            ),
        )
        .configure_view(stroke=None)  # ty: ignore[invalid-explicit-return]
    )


def seed_mean(*, month: str) -> pl.DataFrame:
    """Return arm R's two-seed average forecast of series 28 for one fold, in MW."""
    both = pl.concat(c.load_forecasts(month=month, seed=s) for s in c.SEEDS)
    cap = c.CAPACITY_MW[c.SERIES_28]
    return (
        both.filter(pl.col("time_series_id") == c.SERIES_28)
        .group_by("power_fcst_init_time", "valid_time")
        .agg(pl.col("q05", "q50", "q95").mean() * cap)
        .sort("power_fcst_init_time", "valid_time")
    )


def example_panel(
    *, table: pl.DataFrame, truth: pl.DataFrame, days: int, width: int, title: str
) -> alt.LayerChart:
    """Return the first `days` days of the forecast from the fold's first 12:00 UTC origin."""
    origin = table["power_fcst_init_time"].min()
    end = origin + timedelta(days=days)  # ty: ignore[unsupported-operator]
    f = table.filter(pl.col("power_fcst_init_time") == origin, pl.col("valid_time") < end)
    o = truth.filter(pl.col("valid_time") >= origin, pl.col("valid_time") < end)
    if days == 1:
        axis = alt.Axis(format="%H:%M", tickCount={"interval": "hour", "step": 6}, labelAngle=0)
    else:
        step = 2 if days <= 7 else 1
        axis = alt.Axis(format="%d %b", tickCount={"interval": "day", "step": step}, labelAngle=0)
    band = (
        alt.Chart(f)  # ty: ignore[missing-attribute]
        .mark_area(color=t.BRAND_ORANGE, opacity=0.25, aria=False)
        .encode(
            x=alt.X("valid_time:T", title=None, axis=axis),
            y=alt.Y("q05:Q", title="MW"),
            y2="q95:Q",
        )
    )
    median = (
        alt.Chart(f)  # ty: ignore[missing-attribute]
        .mark_line(color=t.BRAND_ORANGE, aria=False)
        .encode(x="valid_time:T", y="q50:Q")
    )
    obs = (
        alt.Chart(o)  # ty: ignore[missing-attribute]
        .mark_line(color="#222222", strokeWidth=1, aria=False)
        .encode(x="valid_time:T", y="observed:Q")
    )
    layered = alt.layer(band, median, obs).properties(width=width, height=120, title=title)
    return cast("alt.LayerChart", layered)


def forecast_examples() -> alt.TopLevelMixin:
    """Return day-ahead and 14-day examples from two high months and one low month."""
    cap = c.CAPACITY_MW[c.SERIES_28]
    truth = (
        c.load_truth()
        .filter(pl.col("time_series_id") == c.SERIES_28)
        .with_columns(observed=pl.col("observed") * cap)
    )
    half = (WIDTH - 80 - 20 - 60) // 2
    rows = []
    for month, note in (("2025-11", "median too high"), ("2026-10", "median too low")):
        table = seed_mean(month=month)
        rows.append(
            alt.hconcat(
                example_panel(
                    table=table,
                    truth=truth,
                    days=1,
                    width=half,
                    title=f"Day ahead, {month} ({note})",
                ),
                example_panel(
                    table=table, truth=truth, days=7, width=half, title=f"First week, {month}"
                ),
                spacing=20,
            )
        )
        rows.append(
            example_panel(
                table=table, truth=truth, days=14, width=WIDTH - 80, title=f"14 days, {month}"
            )
        )
    return alt.vconcat(*rows, spacing=20).properties(
        title=alt.Title(
            "Series 28: forecasts from the first 12:00 UTC origin of a high and a low month",
            anchor="start",
            subtitle=wrap(
                text=(
                    "Orange line: arm R's median (two-seed average). Shaded: 5% to 95%. "
                    "Black: cleaned readings (MW, negative is export). Bicker Fen 132kV is "
                    "a substation, so dates are shown."
                )
            ),
        )
    )


def recentring(*, report: dict) -> alt.TopLevelMixin:
    """Return the monthly mean error of the median before and after recentring, and contrasts."""
    chosen = report["selected_arm"]
    names = {
        "R": "Arm R (as stored)",
        chosen: "Recentred (selected arm)",
        "oracle": "Monthly hindsight oracle",
    }
    tables = report["series_28_tables"]
    frame = pl.concat(
        pl.DataFrame(tables[f"{a}_month"]).with_columns(system=pl.lit(label))
        for a, label in names.items()
    )
    colour = alt.Scale(domain=list(ARM_COLOURS), range=list(ARM_COLOURS.values()))
    monthly = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(point=True, aria=False)
        .encode(
            x=alt.X("month:O", title="Origin month", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("mean_error_mw:Q", title="Mean error of the median (MW)"),
            color=alt.Color(
                "system:N",
                scale=colour,
                title=None,
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))  # ty: ignore[missing-attribute]
        .mark_rule(color=t.GREY_2)
        .encode(y="y:Q")
    )
    rows = []
    for arm, by_series in report["all_arm_contrasts"].items():
        for series, v in by_series.items():
            rows.append(
                {
                    "arm": arm,
                    "series": f"Series {series}",
                    "difference": v["difference"],
                    "lower": v["lower"],
                    "upper": v["upper"],
                }
            )
    contrasts = pl.DataFrame(rows)
    margin = pl.DataFrame(
        [{"series": f"Series {s}", "margin": m} for s, m in report["margins_points"].items()]
    )
    y = alt.Y("arm:N", title=None, sort=[*c.ARMS, *c.EXPLORATORY])
    ci = (
        alt.Chart(contrasts)  # ty: ignore[missing-attribute]
        .mark_rule(color=t.DATA_BLUE, aria=False)
        .encode(
            x=alt.X("lower:Q", title="CRPS minus arm R's (points of capacity; negative is better)"),
            x2="upper:Q",
            y=y,
        )
    )
    dot = (
        alt.Chart(contrasts)  # ty: ignore[missing-attribute]
        .mark_point(color=t.DATA_BLUE, filled=True, size=50, aria=False)
        .encode(x="difference:Q", y=y)
    )
    zero_x = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))  # ty: ignore[missing-attribute]
        .mark_rule(color=t.GREY_2)
        .encode(x="x:Q")
    )
    margin_rule = (
        alt.Chart(margin)  # ty: ignore[missing-attribute]
        .mark_rule(color=t.BRAND_ORANGE, strokeDash=[4, 3])
        .encode(x="margin:Q")
    )
    half = (WIDTH - 80 - 30 - 80) // 2
    panels = [
        alt.layer(
            zero_x,
            margin_rule.transform_filter(alt.datum.series == s),
            ci.transform_filter(alt.datum.series == s),
            dot.transform_filter(alt.datum.series == s),
        ).properties(width=half, height=150, title=s)
        for s in ("Series 28", "Series 27")
    ]
    return alt.vconcat(
        alt.layer(zero, monthly).properties(width=WIDTH - 80, height=220),
        alt.hconcat(*panels, spacing=30),
        spacing=25,
    ).properties(
        title=alt.Title(
            "Shifting by recent errors against arm R as stored",
            anchor="start",
            subtitle=wrap(
                text=(
                    "Top: mean error of the median at series 28 by origin month (MW; zero "
                    "is unbiased). Bottom: CRPS of each shifted arm minus arm R's, all 12 "
                    "months. Dot: estimate. Line: 97.5% interval from resampling whole "
                    "months and a seed. Dashed: the 1% margin."
                )
            ),
        )
    )


def main() -> None:
    """Draw every figure."""
    alt.data_transformers.disable_max_rows()
    diagnosis = json.loads((c.OUT / "diagnosis.json").read_text())
    save(chart=share_by_month(diagnosis=diagnosis), name="share_below_median_by_month")
    save(chart=level_history(diagnosis=diagnosis), name="level_history")
    save(chart=forecast_examples(), name="forecast_examples")
    report_path = c.OUT / "report.json"
    if report_path.exists():
        save(chart=recentring(report=json.loads(report_path.read_text())), name="recentring")


if __name__ == "__main__":
    main()
