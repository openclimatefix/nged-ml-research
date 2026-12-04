"""Draw example forecast trajectories with the ENS knots marked, as private PNG files (descriptive).

Each chart shows q05, q50, and q95 of one stored forecast for one series and one origin over the
first 72 hours after the 12:00 UTC origin, beside observed power, with vertical rules at the
3-hourly stamps. The x axis is hours from the origin, with no calendar date, and series are named
by their place in the file only, so the charts identify no generator. The charts go to the data
folder and are not published.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    uv run --no-sync python ml-experiments/00745-*/e00745_example_plots.py
"""

from datetime import UTC, datetime
from typing import Final

import altair as alt
import e00745_kinks as kinks
import polars as pl

ORIGINS: Final[tuple[datetime, ...]] = (
    datetime(2026, 1, 14, 12, tzinfo=UTC),
    datetime(2026, 5, 20, 12, tzinfo=UTC),
)
HOURS: Final[int] = 72
CHARTS: Final[tuple[str, ...]] = (
    "Primary NN v1 (677 step 5w, monthly, 3-seed mean)",
    "BSP lag network (669)",
    "GSP lag network (669)",
    "Wind S (666)",
    "Solar PLP (666)",
    "Solar PLP arm IX (742)",
)
OUT_DIR: Final = kinks.OUT_DIR / "example_plots"


def trajectory(*, name: str, origin: datetime) -> pl.DataFrame:
    """Return the first series' q05, q50, q95, and observed power, in points of capacity."""
    source = kinks.SOURCES[name]
    scan = pl.scan_parquet(kinks.forecast_path(spec=source.spec)).filter(
        pl.col("power_fcst_init_time") == origin
    )
    if source.output is not None:
        scan = scan.filter(pl.col("NRA_or_prevailing") == source.output)
    frame = scan.collect()
    if "seed" in frame.columns:
        frame = frame.group_by("time_series_id", "valid_time").agg(
            pl.col(*kinks.BANDS).cast(pl.Float64).mean()
        )
    first = frame["time_series_id"].min()
    capacity = (
        pl.read_parquet(kinks.BACKTEST_DIR / "series_capacity.parquet")
        .filter(pl.col("time_series_id") == first)["capacity"]
        .item()
    )
    truth = pl.read_parquet(kinks.BACKTEST_DIR / source.truth).filter(
        pl.col("time_series_id") == first
    )
    return (
        frame.filter(pl.col("time_series_id") == first)
        .join(truth.select("valid_time", "power"), on="valid_time", how="left")
        .select(
            hours=(pl.col("valid_time") - origin).dt.total_minutes() / 60.0,
            **{b: 100 * pl.col(b).cast(pl.Float64) / capacity for b in kinks.BANDS},
            observed=100 * pl.col("power").cast(pl.Float64) / capacity,
        )
        .filter(pl.col("hours") <= HOURS)
        .sort("hours")
    )


def chart(*, frame: pl.DataFrame, title: str) -> alt.LayerChart | alt.FacetChart:
    """Return the band, median, observed line, and stamp rules of one trajectory."""
    base = alt.Chart(frame).encode(x=alt.X("hours:Q", title="Hours after the 12:00 UTC origin"))
    band = base.mark_area(opacity=0.25).encode(  # ty: ignore[unresolved-attribute]
        y=alt.Y("q05:Q", title="Points of capacity"), y2="q95:Q"
    )
    median = base.mark_line(point=alt.OverlayMarkDef(size=12)).encode(y="q50:Q")  # ty: ignore[unresolved-attribute]
    observed = base.mark_line(color="black", strokeDash=[3, 2]).encode(  # ty: ignore[unresolved-attribute]
        y="observed:Q"
    )
    stamps = (
        alt.Chart(pl.DataFrame({"hours": [float(h) for h in range(0, HOURS + 1, 3)]}))
        .mark_rule(color="grey", opacity=0.3)
        .encode(x="hours:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(stamps, band, median, observed).properties(width=640, height=200, title=title)


def main() -> None:
    """Write one PNG per origin with one panel per forecast."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for origin in ORIGINS:
        panels = [
            chart(frame=trajectory(name=name, origin=origin), title=f"{name}, first series")
            for name in CHARTS
        ]
        path = OUT_DIR / f"origin_{origin:%Y%m%d}.png"
        alt.vconcat(*panels).save(path, scale_factor=1.5)
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
