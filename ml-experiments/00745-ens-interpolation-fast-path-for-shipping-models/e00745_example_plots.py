"""Draw example forecast trajectories with the ENS knots marked, as anonymised SVG files.

Each chart shows q05, q50, and q95 of one stored forecast for one series and one origin over the
first 72 hours after the 12:00 UTC origin, beside observed power, with vertical rules at the
3-hourly stamps. The x axis is hours from the origin, with no calendar date, and series are named
by their place in the file only, so the charts identify no generator. The origins are called A and
B in the file names. Each chart is saved as an optimised SVG by experiment 742's `save`, in
`example_plots/` of experiment 745's data folder, from which the write-up copies the charts.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00742-<slug> \
        uv run --no-sync python ml-experiments/00745-*/e00745_example_plots.py
"""

from datetime import UTC, datetime
from typing import Final

import altair as alt
import e00742_charts as e742_charts  # ty: ignore[unresolved-import]
import e00745_kinks as kinks
import plotting.ocf_theme as ocf
import polars as pl

ORIGINS: Final[dict[str, datetime]] = {
    "A": datetime(2026, 1, 14, 12, tzinfo=UTC),
    "B": datetime(2026, 5, 20, 12, tzinfo=UTC),
}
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
    base = alt.Chart(frame).encode(
        x=alt.X(
            "hours:Q", title="Hours after the 12:00 UTC origin", scale=alt.Scale(domain=[0, HOURS])
        )
    )
    band = base.mark_area(opacity=0.25, aria=False, color=ocf.DATA_BLUE).encode(  # ty: ignore[unresolved-attribute]
        y=alt.Y("q05:Q", title="Points of capacity"), y2="q95:Q"
    )
    median = base.mark_line(
        point=alt.OverlayMarkDef(size=12), aria=False, color=ocf.DATA_BLUE
    ).encode(y="q50:Q")  # ty: ignore[unresolved-attribute]
    observed = base.mark_line(color=ocf.BLACK_1, strokeDash=[3, 2], aria=False).encode(  # ty: ignore[unresolved-attribute]
        y="observed:Q"
    )
    stamps = (
        alt.Chart(pl.DataFrame({"hours": [float(h) for h in range(0, HOURS + 1, 3)]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.2, aria=False)
        .encode(x=alt.X("hours:Q", scale=alt.Scale(domain=[0, HOURS])))  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(stamps, band, median, observed).properties(width=640, height=200, title=title)


def main() -> None:
    """Write one PNG per origin with one panel per forecast."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    alt.theme.enable("ocf")
    for label, origin in ORIGINS.items():
        for i, name in enumerate(CHARTS, start=1):
            slot = f"E{i + (0 if label == 'A' else len(CHARTS))}"
            e742_charts.save(
                chart=chart(
                    frame=trajectory(name=name, origin=origin),
                    title=f"{slot}: {name}, first series, origin {label}",
                ),
                name=f"{slot.lower()}_origin_{label}",
                folder=OUT_DIR,
            )
            print(f"wrote {slot}", flush=True)


if __name__ == "__main__":
    main()
