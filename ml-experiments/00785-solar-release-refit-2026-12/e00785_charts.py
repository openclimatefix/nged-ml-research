"""Draw experiment 785's example-day and 14-day-horizon figures from the stored fits.

Each figure follows the repository's `dataviz` skill and reuses experiment 775's key, axes, and
wrapping. Farms carry the labels "Solar farm A" to "Solar farm F" that `e00775_common.farm_labels`
stored once, drawn from the operating system's entropy. Power is a percentage of the refit's
capacity scale `new_mw`, no axis or caption carries a calendar date, a generator name, or a size,
and `aria=False` is set on every mark that draws a farm's series.

The days are chosen by a rule fixed before any day was drawn. A farm-day is a farm and the day after
its 00 UTC run (valid times 24 to 48 hours after the run) on which every daylight half-hour has
observed power. Its brightness is the day's mean observed power over the scale. The two farm-days
of highest brightness are the sunny examples, and the two of lowest brightness are the cloudy
examples.

1. **Release forecasts** (refit 2026-12-01): four day-ahead farm-days.
2. **Reproduction forecasts** (refit 2026-05-01): four day-ahead farm-days.
3. **One 14-day horizon** of the reproduction set: the run and farm of the first sunny example.

    PYTHONPATH=<666, 742, 745, 775, 785 folders> uv run --no-sync python e00785_charts.py
"""

import os
from pathlib import Path
from typing import Final

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00742_charts as e742_charts  # ty: ignore[import-not-found]
import e00775_charts as base  # ty: ignore[import-not-found]
import e00775_common as labels_lib  # ty: ignore[import-not-found]
import e00785_steps as steps
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import pv_sites

CHART_DIR: Final[Path] = steps.RUN_DIR / "charts"
DAYS_EACH: Final[int] = 2
MEDIAN_COLOUR: Final[str] = ocf.DATA_BLUE
BAND_COLOUR: Final[str] = ocf.DATA_BLUE
BAND_OPACITY: Final[float] = 0.25
HORIZON_AXIS: Final[alt.Axis] = alt.Axis(
    values=[0, 2, 4, 6, 8, 10, 12, 14], format="d", title="Days since the forecast was made"
)


def frame_of(*, set_name: str) -> pl.DataFrame:
    """Return the served levels and observed power per farm, run, and half-hour (% of scale)."""
    served = steps.served_frame(set_name=set_name)
    inputs_root = steps.SETS[set_name][1]
    sites = pv_sites().select("site", "effective_capacity_mw")
    observed = pl.concat(
        [
            pl.scan_parquet(
                inputs_root / "solar_inputs" / "PM" / f"{site}.parquet"
                if (inputs_root / "solar_inputs" / "PM" / f"{site}.parquet").exists()
                else steps.OLD_DIR / "solar_inputs" / "PM" / f"{site}.parquet"
            )
            .select("series", "init_time", valid_time="time", actual="actual")
            .collect()
            for site in sites["site"].to_list()
        ]
    )
    return (
        served.join(observed, on=["series", "init_time", "valid_time"], how="left", validate="1:1")
        .join(sites, left_on="series", right_on="site", how="left")
        .with_columns(
            observed=100.0 * pl.col("actual") * pl.col("effective_capacity_mw") / pl.col("new_mw"),
            hour=pl.col("valid_time").dt.hour() + pl.col("valid_time").dt.minute() / 60.0,
            day_offset=(pl.col("valid_time") - pl.col("init_time")).dt.total_minutes() / 1440.0,
        )
    )


def pick_days(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the sunny and cloudy day-ahead farm-days by the rule in the module docstring."""
    day = frame.filter(
        (pl.col("day_offset") > 1.0) & (pl.col("day_offset") <= 2.0) & pl.col("daylight")
    )
    days = (
        day.group_by("series", "init_time")
        .agg(
            n=pl.len(),
            observed_n=pl.col("observed").is_finite().sum(),
            brightness=pl.col("observed").mean(),
        )
        .filter((pl.col("n") == pl.col("observed_n")) & (pl.col("n") > 0))
        .sort("brightness", "series", "init_time", descending=[True, False, False])
    )
    sunny = days.head(DAYS_EACH).with_columns(kind=pl.lit("sunny"))
    cloudy = days.tail(DAYS_EACH).sort("brightness").with_columns(kind=pl.lit("cloudy"))
    return pl.concat([sunny, cloudy])


def day_panel(
    *, frame: pl.DataFrame, pick: dict[str, object], title: str
) -> alt.LayerChart | alt.FacetChart:
    """Return one day-ahead panel: observed dots, the median, and the q05 to q95 band."""
    one = frame.filter(
        (pl.col("series") == pick["series"])
        & (pl.col("init_time") == pick["init_time"])
        & (pl.col("day_offset") > 1.0)
        & (pl.col("day_offset") <= 2.0)
    )
    x = alt.X("hour:Q", scale=base.HOUR_SCALE, axis=base.HOUR_AXIS)
    band = (
        alt.Chart(one)  # ty: ignore[missing-attribute]
        .mark_area(opacity=BAND_OPACITY, color=BAND_COLOUR, aria=False, clip=True)
        .encode(x=x, y=alt.Y("q05:Q", title="Power (% of scale)"), y2="q95:Q")
    )
    median = (
        alt.Chart(one)  # ty: ignore[missing-attribute]
        .mark_line(color=MEDIAN_COLOUR, aria=False, clip=True)
        .encode(x="hour:Q", y="q50:Q")
    )
    dots = (
        alt.Chart(one.filter(pl.col("observed").is_finite()))  # ty: ignore[missing-attribute]
        .mark_circle(color=ocf.BLACK_1, size=22, aria=False, clip=True)
        .encode(x="hour:Q", y="observed:Q")
    )
    return alt.layer(band, median, dots).properties(width=base.PLOT_WIDTH, height=130, title=title)


def key() -> alt.LayerChart:
    """Return the key of the marks."""
    return base.key_row(
        rows=[
            [
                base.Glyph(kind="dot", label="Dots: observed power", size=22),
                base.Glyph(kind="line", label="Line: median forecast", colour=MEDIAN_COLOUR),
                base.Glyph(
                    kind="swatch",
                    label="Shade: q05 to q95 of the forecast",
                    colour=BAND_COLOUR,
                    opacity=BAND_OPACITY,
                ),
            ]
        ]
    )


def day_chart(*, set_name: str, refit_text: str, labels: dict[int, str]) -> alt.VConcatChart:
    """Return the four day-ahead example panels of one set of fits."""
    frame = frame_of(set_name=set_name)
    picks = pick_days(frame=frame)
    ids = dict(zip(pv_sites()["site"], pv_sites()["time_series_id"], strict=True))
    panels = []
    counts = {"sunny": 0, "cloudy": 0}
    for pick in picks.iter_rows(named=True):
        counts[pick["kind"]] += 1
        label = labels[ids[pick["series"]]]
        panels.append(
            day_panel(
                frame=frame, pick=pick, title=f"{label}, {pick['kind']} day {counts[pick['kind']]}"
            )
        )
    return (
        alt.vconcat(key(), *panels)  # ty: ignore[missing-attribute]
        .resolve_scale(color="shared")
        .properties(
            title=alt.TitleParams(
                f"Day-ahead forecasts of the {refit_text[:7]} refit, two sunny and two cloudy days",
                subtitle=base.wrap(
                    lines=[
                        (
                            "Power is a percentage of the refit's capacity scale, the 99.9th "
                            "percentile of cleaned power over the 730 days before the refit. "
                            "Daylight hours only. The forecast is the mean over 20 networks of "
                            "each quantile, made 24 to 48 hours ahead. The days are the two "
                            "brightest and the two dullest farm-days with every daylight "
                            "half-hour observed."
                        )
                    ]
                ),
            )
        )
    )


def horizon_chart(
    *, set_name: str, frame: pl.DataFrame, pick: dict[str, object], label: str
) -> alt.VConcatChart:
    """Return one forecast's 14 days against the observed power."""
    one = frame.filter(
        (pl.col("series") == pick["series"]) & (pl.col("init_time") == pick["init_time"])
    )
    x = alt.X("day_offset:Q", axis=HORIZON_AXIS, scale=alt.Scale(domain=[0, 14.5], nice=False))
    band = (
        alt.Chart(one)  # ty: ignore[missing-attribute]
        .mark_area(opacity=BAND_OPACITY, color=BAND_COLOUR, aria=False, clip=True)
        .encode(x=x, y=alt.Y("q05:Q", title="Power (% of scale)"), y2="q95:Q")
    )
    median = (
        alt.Chart(one)  # ty: ignore[missing-attribute]
        .mark_line(color=MEDIAN_COLOUR, aria=False, clip=True, strokeWidth=1)
        .encode(x="day_offset:Q", y="q50:Q")
    )
    dots = (
        alt.Chart(one.filter(pl.col("observed").is_finite()))  # ty: ignore[missing-attribute]
        .mark_circle(color=ocf.BLACK_1, size=8, aria=False, clip=True)
        .encode(x="day_offset:Q", y="observed:Q")
    )
    panel = alt.layer(band, median, dots).properties(width=base.PLOT_WIDTH, height=160, title=label)
    return alt.vconcat(key(), panel).properties(  # ty: ignore[missing-attribute]
        title=alt.TitleParams(
            "One 14-day forecast of the refit at 2026-05 against the observed power",
            subtitle=base.wrap(
                lines=[
                    (
                        "Power is a percentage of the refit's capacity scale. The forecast is "
                        "the mean over 20 networks of each quantile; night half-hours are zero. "
                        "The run is the one of the first sunny example of the previous figure."
                    )
                ]
            ),
        )
    )


def main() -> None:
    """Draw and save the three figures."""
    labels = labels_lib.farm_labels(time_series_ids=pv_sites()["time_series_id"].to_list())
    for set_name, refit_text, name in (
        ("release", "2026-12-01", "fig1_release_days"),
        ("reproduction", "2026-05-01", "fig2_reproduction_days"),
    ):
        e742_charts.save(
            chart=day_chart(set_name=set_name, refit_text=refit_text, labels=labels),
            name=name,
            folder=CHART_DIR,
        )
    frame = frame_of(set_name="reproduction")
    pick = pick_days(frame=frame).row(0, named=True)
    ids = dict(zip(pv_sites()["site"], pv_sites()["time_series_id"], strict=True))
    e742_charts.save(
        chart=horizon_chart(
            set_name="reproduction", frame=frame, pick=pick, label=labels[ids[pick["series"]]]
        ),
        name="fig3_reproduction_horizon",
        folder=CHART_DIR,
    )


if __name__ == "__main__":
    main()
