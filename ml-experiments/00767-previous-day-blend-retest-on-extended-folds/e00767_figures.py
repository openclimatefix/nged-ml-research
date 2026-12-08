"""Experiment 767: the figures of the write-up (CPU).

Reads `rows.parquet`, `weights.parquet`, `month_band_sums.parquet`, and `stats.json` that
`e00767_run.py` and `e00767_stats.py` wrote, and draws SVGs into `docs/ml-experiments/00767-.../`.
The grid supply points are substations, so the charts name the series and carry calendar dates.
Colours come from `plotting.ocf_theme`.

Usage: python e00767_figures.py
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00761_core as base  # ty: ignore[import-not-found]
import numpy as np
import polars as pl
from plotting import ocf_theme
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00767-previous-day-blend-retest-on-extended-folds"
DATA: Final[Path] = Path(os.environ.get("E767_OUT", ML_EXPERIMENTS_DATA_DIR / NAME))
DOCS: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / NAME
WIDTH: Final[int] = 600
MAX_SVG_BYTES: Final[int] = 500_000
LABEL: Final[dict[int, str]] = {28: "Series 28 (Bicker Fen 132kV)", 27: "Series 27 (Walpole 132kV)"}
SERIES_COLOUR: Final[dict[int, str]] = {28: ocf_theme.DATA_BLUE, 27: ocf_theme.BRAND_ORANGE}
GREY: Final[str] = "#7A7A7A"
INK: Final[str] = "#222222"
LIGHT_ORANGE: Final[str] = "#FFC7B0"
EXAMPLE_MONTHS: Final[tuple[str, ...]] = (
    "2024-12", "2025-03", "2025-06", "2025-10", "2026-01", "2026-05",
)  # fmt: skip
"""The months whose 15th gives an example origin, one per season and then two more."""


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG, optimise it with svgo, and check its size."""
    DOCS.mkdir(parents=True, exist_ok=True)
    path = DOCS / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    size = path.stat().st_size
    if size > MAX_SVG_BYTES:
        msg = f"{path} is {size:,} bytes, over 500 KB"
        raise ValueError(msg)
    print(f"wrote {path.name} ({size / 1000:.0f} KB)", flush=True)


def titled(*, chart: alt.TopLevelMixin, title: str, subtitle: str) -> alt.TopLevelMixin:
    """Add a wrapped title and subtitle (lines of about 95 characters)."""
    import textwrap

    return chart.properties(
        title=alt.TitleParams(
            text=textwrap.wrap(title, 80),
            subtitle=textwrap.wrap(subtitle, 95),
            anchor="start",
            fontSize=14,
            subtitleFontSize=11,
        )
    )


def figure_by_month(*, stats: dict[str, Any]) -> None:
    """Draw the lead days 7 to 13 CRPS change of each origin month, both series."""
    frame = pl.DataFrame(stats["by_month"]).with_columns(
        series_name=pl.col("series").replace_strict(LABEL, return_dtype=pl.String)
    )
    bars = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_bar()
        .encode(
            x=alt.X("month:N", title="Origin month", axis=alt.Axis(labelAngle=-60)),
            y=alt.Y("diff:Q", title="Blend minus arm R (points of capacity)"),
            color=alt.Color(
                "series_name:N",
                scale=alt.Scale(
                    domain=list(LABEL.values()),
                    range=[SERIES_COLOUR[28], SERIES_COLOUR[27]],
                ),
                legend=alt.Legend(title=None, orient="top", labelLimit=400),
            ),
            xOffset="series_name:N",
        )
        .properties(width=WIDTH, height=220)
    )
    zero = (
        alt.Chart(pl.DataFrame({"z": [0.0]}))  # ty: ignore[missing-attribute]
        .mark_rule(color=INK, strokeDash=[4, 3])
        .encode(y="z:Q")
    )
    chart = titled(
        chart=bars + zero,
        title="The blend lowered the 7-to-13-day score in most of the 19 months",
        subtitle=(
            "Change in 13-level CRPS at lead days 7 to 13, in points of effective capacity "
            "(negative is better), one bar per origin month and series. Dashed line: no change."
        ),
    )
    save(chart=chart, name="crps_change_by_month")


def lead_day_table() -> pl.DataFrame:
    """Return the mean CRPS change by lead day, series, and month, for the by-lead-day figure."""
    rows = pl.read_parquet(
        DATA / "rows.parquet",
        columns=["month", "time_series_id", "lead_h", "y", "has_partner",
                 *(f"R_{c}" for c in base.COLUMNS), *(f"B_{c}" for c in base.COLUMNS)],
    )  # fmt: skip
    y = rows["y"].to_numpy().astype(np.float64)
    r = base.crps13(
        q=rows.select([f"R_{c}" for c in base.COLUMNS]).to_numpy().astype(np.float64), y=y
    )
    b = base.crps13(
        q=rows.select([f"B_{c}" for c in base.COLUMNS]).to_numpy().astype(np.float64), y=y
    )
    return (
        rows.select("month", "time_series_id", "lead_h", "has_partner")
        .with_columns(
            diff=pl.Series(b - r),
            lead_day=(pl.col("lead_h") // 24).cast(pl.Int32),
        )
        .filter(pl.col("has_partner"))
        .group_by("time_series_id", "lead_day", "month")
        .agg(pl.col("diff").sum().alias("sum"), pl.len().alias("n"))
    )


def figure_by_lead_day() -> dict[str, Any]:
    """Draw the CRPS change by lead day with month-block bootstrap intervals."""
    table = lead_day_table()
    rng = np.random.default_rng(20261205)
    records = []
    for series in (28, 27):
        for day in range(3, 14):
            sub = table.filter((pl.col("time_series_id") == series) & (pl.col("lead_day") == day))
            diff, n = sub["sum"].to_numpy(), sub["n"].to_numpy().astype(np.float64)
            draws = rng.integers(0, len(diff), size=(5_000, len(diff)))
            values = diff[draws].sum(axis=1) / n[draws].sum(axis=1)
            low, high = np.quantile(values, [0.025, 0.975])
            records.append(
                {"series": LABEL[series], "lead_day": day, "diff": float(diff.sum() / n.sum()),
                 "low": float(low), "high": float(high)}
            )  # fmt: skip
    frame = pl.DataFrame(records)
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=list(LABEL.values()), range=[SERIES_COLOUR[28], SERIES_COLOUR[27]]),
        legend=alt.Legend(title=None, orient="top", labelLimit=400),
    )
    base_chart = alt.Chart(frame).encode(
        x=alt.X("lead_day:O", title="Lead day (0 is the first day after the 12:00 UTC origin)")
    )
    layer = (
        base_chart.mark_rule().encode(y="low:Q", y2="high:Q", color=colour, xOffset="series:N")  # ty: ignore[missing-attribute]
        + base_chart.mark_point(filled=True, size=50).encode(  # ty: ignore[missing-attribute]
            y=alt.Y("diff:Q", title="Blend minus arm R (points of capacity)"),
            color=colour,
            xOffset="series:N",
        )
    ).properties(width=WIDTH, height=220)
    zero = (
        alt.Chart(pl.DataFrame({"z": [0.0]}))  # ty: ignore[missing-attribute]
        .mark_rule(color=INK, strokeDash=[4, 3])
        .encode(y="z:Q")
    )
    chart = titled(
        chart=layer + zero,
        title="Day by day the intervals are wide, and the gain shows from about day 8",
        subtitle=(
            "Change in 13-level CRPS in points of effective capacity (negative is better), "
            "by lead day, rows with a previous-day partner, origin months 2024-12 to 2026-06. "
            "Dot and line: estimate and 95% percentile interval from resampling whole months. "
            "The blend is the same as arm R before lead day 3."
        ),
    )
    save(chart=chart, name="crps_change_by_lead_day")
    return {"records": records}


def figure_weights() -> None:
    """Draw the fitted weight on the previous day's forecast by lead day and origin month."""
    weights = pl.read_parquet(DATA / "weights.parquet").filter(pl.col("lead_day") >= 3)
    panels = []
    for series in (28, 27):
        panel = (
            alt.Chart(weights.filter(pl.col("series") == series))  # ty: ignore[missing-attribute]
            .mark_rect()
            .encode(
                x=alt.X("month:O", title="Origin month", axis=alt.Axis(labelAngle=-60)),
                y=alt.Y("lead_day:O", title="Lead day"),
                color=alt.Color(
                    "u:Q",
                    scale=alt.Scale(domain=[0, 0.5], range=["#FFFFFF", ocf_theme.DATA_PURPLE]),
                    legend=alt.Legend(title="Weight on previous day", orient="top"),
                ),
            )
            .properties(width=WIDTH, height=170, title=LABEL[series])
        )
        panels.append(panel)
    chart = titled(
        chart=alt.vconcat(*panels, spacing=14),
        title="The fitted weight is small before day 7 and often reaches the 0.5 limit later",
        subtitle=(
            "Weight u in the blend (1 - u) times today's forecast plus u times the forecast issued "
            "24 hours earlier, fitted on earlier months only, by lead day and origin month. The "
            "grid holds 0 to 0.5 in steps of 0.1. The first month has no earlier month, so u is 0."
        ),
    )
    save(chart=chart, name="blend_weights")


def figure_smoothness(*, stats: dict[str, Any]) -> None:
    """Draw the median change of the median between consecutive issues, arm R and the blend."""
    records = []
    for row in stats["smoothness"]:
        for arm, key in (("Arm R", "median_R"), ("Blend", "median_B")):
            records.append(
                {"series": LABEL[row["series"]],
                 "band": "Lead days 3 to 6" if row["band"] == "d3_7" else "Lead days 7 to 13",
                 "arm": arm, "change": row[key]}
            )  # fmt: skip
    frame = pl.DataFrame(records)
    chart = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_bar()
        .encode(
            x=alt.X("arm:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("change:Q", title=None),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["Arm R", "Blend"], range=[GREY, ocf_theme.DATA_PURPLE]),
                legend=None,
            ),
            column=alt.Column("band:N", title=None),
            row=alt.Row("series:N", title=None),
        )
        .properties(width=150, height=110)
    )
    chart = titled(
        chart=chart,
        title="The blend changes less from one day's forecast to the next",
        subtitle=(
            "Median absolute change of the q50 between consecutive issues for the same valid "
            "time, in points of effective capacity (smaller is smoother), rows with a "
            "previous-day partner."
        ),
    )
    save(chart=chart, name="issue_to_issue_change")


def example_frame(*, series: int, month: str, rows: pl.DataFrame) -> pl.DataFrame | None:
    """Return the rows of the origin on the 15th of a month at 12:00 UTC, or None."""
    origin = datetime.fromisoformat(f"{month}-15T12:00:00").replace(tzinfo=UTC)
    sub = rows.filter(
        (pl.col("time_series_id") == series)
        & (pl.col("power_fcst_init_time") == origin)
        & (pl.col("month") == month)
    ).sort("valid_time")
    return sub if sub.height >= 600 else None


def example_panel(*, sub: pl.DataFrame, title: str, days: float | None) -> alt.LayerChart:
    """Draw one origin: actual readings, arm R's median and 90% band, and the blend's."""
    frame = sub if days is None else sub.filter(pl.col("lead_h") < 24 * days)
    x = alt.X("valid_time:T", title=None)
    band_b = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_area(color=LIGHT_ORANGE, opacity=0.8)
        .encode(x=x, y=alt.Y("B_q05:Q", title="Share of capacity"), y2="B_q95:Q")
    )
    r_low = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(color=GREY, strokeDash=[3, 2], strokeWidth=1)
        .encode(x=x, y="R_q05:Q")
    )
    r_high = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(color=GREY, strokeDash=[3, 2], strokeWidth=1)
        .encode(x=x, y="R_q95:Q")
    )
    r_med = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(color=ocf_theme.DATA_BLUE, strokeWidth=1.6)
        .encode(x=x, y="R_q50:Q")
    )
    b_med = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(color=ocf_theme.BRAND_ORANGE, strokeWidth=1.6)
        .encode(x=x, y="B_q50:Q")
    )
    actual = alt.Chart(frame).mark_line(color=INK, strokeWidth=1.2).encode(x=x, y="y:Q")  # ty: ignore[missing-attribute]
    return (band_b + r_low + r_high + r_med + b_med + actual).properties(
        width=WIDTH, height=120, title=title
    )


def figure_examples() -> list[str]:
    """Draw 14-day examples of both series, and a day-ahead example, and return the origins."""
    rows = pl.read_parquet(DATA / "rows.parquet")
    used = []
    for series in (28, 27):
        panels = []
        for month in EXAMPLE_MONTHS:
            sub = example_frame(series=series, month=month, rows=rows)
            if sub is None:
                continue
            used.append(f"{series}:{month}-15")
            panels.append(example_panel(sub=sub, title=f"Origin {month}-15 12:00 UTC", days=None))
        chart = titled(
            chart=alt.vconcat(*panels, spacing=8).resolve_scale(y="independent"),  # ty: ignore[invalid-argument-type]
            title=f"{LABEL[series]}: the two forecasts differ only from day 3 and mostly late",
            subtitle=(
                "One 14-day forecast per panel, in share of effective capacity. Black: reading. "
                "Blue: arm R's median, grey dashes: its 5% and 95% quantiles. Orange: the blend's "
                "median, shaded: its 5% to 95% band."
            ),
        )
        save(chart=chart, name=f"example_forecasts_series_{series}")
    day_panels = []
    for series in (28, 27):
        sub = example_frame(series=series, month="2026-01", rows=rows)
        if sub is not None:
            day_panels.append(
                example_panel(
                    sub=sub, title=f"{LABEL[series]}, origin 2026-01-15 12:00 UTC", days=2
                )
            )
    save(
        chart=titled(
            chart=alt.vconcat(*day_panels, spacing=8).resolve_scale(y="independent"),  # ty: ignore[invalid-argument-type]
            title="The first two days are identical, because the blend starts at lead day 3",
            subtitle=(
                "Day-ahead and day-after forecast of arm R and of the blend, in share of "
                "effective capacity. Colours as in the 14-day figures; the two lines coincide."
            ),
        ),
        name="example_forecasts_day_ahead",
    )
    return used


def main() -> None:
    """Draw every figure and write the list of example origins."""
    stats = json.loads((DATA / "stats.json").read_text())
    figure_by_month(stats=stats)
    lead_day = figure_by_lead_day()
    figure_weights()
    figure_smoothness(stats=stats)
    used = figure_examples()
    (DATA / "figure_inputs.json").write_text(json.dumps({"examples": used, "lead_day": lead_day}))


if __name__ == "__main__":
    main()
