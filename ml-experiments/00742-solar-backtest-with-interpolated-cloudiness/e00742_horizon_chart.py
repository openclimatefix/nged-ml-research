"""Draw one solar forecast of experiment 742 over its whole 14-day horizon, against observed power.

The forecast is the one that Figure 1's example day 2 (broken cloud) comes from: the origin at
12:00 UTC on the day before example day 2, at the farm labelled "A", chosen by
`e00742_charts.choose_days` before this chart was drawn. One panel shows experiment 666's stored
forecast and one the deliverable arm's (`--arm`, default IX), each as q50 and the q05-q95 band over
observed power, against days after the origin. Power is a share of the farm's stored capacity, the
axis counts days from the origin, and the chart carries no date, generator name, or identifier.
Marks carry no accessibility text.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* <python> e00742_horizon_chart.py \
        [--arm IX]
"""

import argparse
import os
from datetime import UTC, datetime, timedelta
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00666_common as common
import e00742_charts as base
import e00742_common as paths
import polars as pl
from studies.pv_dataset import pv_sites

from studies import charts

LABEL: Final[str] = "A"
HORIZON_DAYS: Final[int] = 14
EXAMPLE_DAY_INDEX: Final[int] = 1
"""Example day 2 (broken cloud) of Figure 1, zero-based."""


def horizon_panel(
    *, forecast: pl.DataFrame, observed: pl.DataFrame, name: str, arm: str, title: str
) -> charts.Panel:
    """Return one file's panel: its q05-q95 band and q50, and observed power, against days."""
    x = alt.X(
        "days:Q",
        title="Days after the forecast origin (12:00 UTC)",
        scale=alt.Scale(domain=[0, HORIZON_DAYS], nice=False),
        axis=alt.Axis(values=list(range(0, HORIZON_DAYS + 1, 2)), format="d"),
    )
    y = alt.Y("value:Q", title="Share of capacity", scale=alt.Scale(domain=[0, 1], clamp=True))
    band = (
        alt.Chart(forecast)
        .mark_area(opacity=0.45, color=base.BAND_COLOURS[name], clip=True, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", scale=alt.Scale(domain=[0, 1], clamp=True)), y2="q95:Q")  # ty: ignore[unresolved-attribute]
    )
    shown = ("reference", arm, "observed")
    lines = pl.concat(
        [
            forecast.select(arm=pl.lit(base.ARM_LABELS[name]), days="days", value="q50"),
            observed.select(arm=pl.lit(base.ARM_LABELS["observed"]), days="days", value="observed"),
        ]
    )
    line = (
        alt.Chart(lines)
        .mark_line(clip=True, aria=False, strokeWidth=1.2)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=y,
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(
                    domain=[base.ARM_LABELS[a] for a in shown],
                    range=[base.ARM_COLOURS[a] for a in shown],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            detail="arm:N",
        )
    )
    return alt.layer(band, line).properties(
        width=charts.CONTENT_WIDTH_PX - 90, height=base.PANEL_HEIGHT_PX, title=title
    )


def main() -> None:
    """Draw and save the horizon chart."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=paths.BUILT_ARMS, default="IX")
    args = parser.parse_args()
    sites = pv_sites()
    labels = paths.farm_labels(time_series_ids=sites["time_series_id"].to_list())
    series = next(s for s, letter in labels.items() if letter == LABEL)
    row = sites.filter(pl.col("time_series_id") == series).row(0, named=True)
    observed = base.observed_fraction(row=row)
    day = base.choose_days(observed=observed)[EXAMPLE_DAY_INDEX]
    origin = datetime(day.year, day.month, day.day, 12, tzinfo=UTC) - timedelta(days=1)
    end = origin + timedelta(days=HORIZON_DAYS)
    days = (pl.col("valid_time") - pl.lit(origin)).dt.total_minutes() / 1440.0 - 1.0 / 96.0
    panels = []
    titles = {
        "reference": "Experiment 666 (the file sent before)",
        args.arm: f"Arm {args.arm} (the replacement file)",
    }
    window = observed.filter(
        (pl.col("valid_time") > origin) & (pl.col("valid_time") <= end)
    ).select(days=days, observed="observed")
    for name, path in (
        ("reference", common.OUTPUT_DIR / "solar.parquet"),
        (args.arm, paths.export_path(arm=args.arm)),
    ):
        forecast = (
            pl.read_parquet(path)
            .filter(
                (pl.col("time_series_id") == series) & (pl.col("power_fcst_init_time") == origin)
            )
            .select(
                days=days,
                **{
                    q: pl.col(q).cast(pl.Float64) / row["effective_capacity_mw"]
                    for q in ("q05", "q50", "q95")
                },
            )
            .sort("days")
        )
        assert forecast.height == HORIZON_DAYS * 48, f"{name}: {forecast.height} half-hours"
        panels.append(
            horizon_panel(
                forecast=forecast, observed=window, name=name, arm=args.arm, title=titles[name]
            )
        )
    base.save(
        folder=paths.CHART_DIR / "horizon",
        chart=charts.figure(
            panels=panels,
            number=5,
            title="One forecast over its whole 14-day horizon, before and after the change",
            subtitle=[
                (
                    f"Solar farm {LABEL}, the forecast made at 12:00 UTC on the day before "
                    "example day 2 of Figure 1. Line: median (q50); shade: q05 to q95 band; black "
                    "line: observed power; each half-hour drawn at its middle. Power is a share "
                    "of the farm's capacity. Both panels share one colour key."
                ),
            ],
            figure_planning=None,
        ),
        name="horizon",
    )
    print(f"drew the 14-day forecast in {paths.CHART_DIR / 'horizon'}", flush=True)


if __name__ == "__main__":
    main()
