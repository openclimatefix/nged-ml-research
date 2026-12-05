"""Draw experiment 745's full-horizon charts and weather-input charts.

- **Full horizon.** For the first solar clear day (S1) and the wind frontal-passage day (W3), the
  forecast from the 12:00 UTC origin of the day before, over its 14 days: each arm in its own
  panel, q50 as a line, the q05 to q95 band as a shade, observed power as a black dashed line, and
  a rule at 144 hours after the 00Z run (5.5 days after the origin), where ENS changes from a
  3-hourly to a 6-hourly step.
- **Weather inputs.** Solar: the ensemble-mean shortwave input of arm C (clear-sky index held
  flat in each window) beside arm PM's (production's upsampler) on the clear day S1 and the
  broken-cloud day S3. Wind: the ensemble-mean 100 m wind speed input of arm WC (linear
  components) beside arm WS (PCHIP components) over the 72 hours from the origin of W3.

The charts identify no generator: farms carry the private letters that `e00745_example_days.py`
prints, and the axes show hours or days after the origin, never a date. Every mark sets
`aria=False`. Each chart is an optimised SVG in `charts/<technology>/` of experiment 745's data
folder.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        uv run --no-sync python ml-experiments/00745-*/e00745_charts_more.py --technology solar
"""

import argparse
import os
from datetime import UTC, datetime, timedelta
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00742_charts as e742_charts  # ty: ignore[unresolved-import]
import e00743_common as e743  # ty: ignore[unresolved-import]
import e00745_charts as base
import e00745_common as paths
import e00745_example_days as days
import e00745_kinks as kinks
import e00745_score as score
import plotting.ocf_theme as ocf
import polars as pl

paths.require_attributes(required={e742_charts: ("save",), e743: ("farm_labels",)})

# 144 hours after the 00Z run is 132 hours after the 12:00 UTC origin, which reads that run.
SWITCH_HOURS: Final[float] = 132.0
# Slots of the plan's example-day tables: index in the chosen days of each technology.
SOLAR_CLEAR_SLOT: Final[int] = 0
SOLAR_BROKEN_SLOT: Final[int] = 2
WIND_FRONTAL_SLOT: Final[int] = 2
WIND_INPUT_HOURS: Final[float] = 72.0
# The wind feature tables key each case by 09:00 UTC, three hours before the 12:00 UTC origin.
FEATURE_LAG: Final[timedelta] = timedelta(hours=3)


def chosen_day(*, technology: str, slot: int) -> tuple[int, datetime, str]:
    """Return the series id, the day (00:00 UTC), and the farm letter of one example day."""
    chosen = pl.read_parquet(days.OUT_PATH).filter(pl.col("technology") == technology)
    row = chosen.row(slot, named=True)
    labels = e743.farm_labels() if technology == "solar" else days.wind_labels()
    series = int(row["time_series_id"])
    day = datetime.combine(row["day"], datetime.min.time(), tzinfo=UTC)
    return series, day, labels.get(series, "?")


def capacity_of(*, series: int) -> float:
    """Return a series' capacity, the divisor that puts power in units of capacity."""
    table = pl.read_parquet(kinks.BACKTEST_DIR / "series_capacity.parquet")
    return float(table.filter(pl.col("time_series_id") == series)["capacity"].item())


def horizon_chart(
    *, technology: str, slot: int, frames: dict[str, pl.DataFrame], title: str
) -> alt.VConcatChart:
    """Return one panel per arm of the 14-day forecast from the origin before the example day."""
    series, day, label = chosen_day(technology=technology, slot=slot)
    capacity = capacity_of(series=series)
    origin = day - timedelta(hours=12)
    truth = pl.read_parquet(kinks.BACKTEST_DIR / f"ground_truth_{technology}.parquet").filter(
        pl.col("time_series_id") == series
    )
    observed = truth.select(
        days=(pl.col("valid_time") - origin).dt.total_minutes() / 1440.0,
        observed=pl.col("power").cast(pl.Float64) / capacity,
    ).filter(pl.col("days").is_between(0.0, 14.0))
    panels = []
    for arm, frame in frames.items():
        shown = frame.filter(
            (pl.col("time_series_id") == series) & (pl.col("power_fcst_init_time") == origin)
        ).select(
            days=(pl.col("valid_time") - origin).dt.total_minutes() / 1440.0,
            q05=pl.col("q05").cast(pl.Float64) / capacity,
            q50=pl.col("q50").cast(pl.Float64) / capacity,
            q95=pl.col("q95").cast(pl.Float64) / capacity,
        )
        colour = base.COLOURS[arm]
        x = alt.X(
            "days:Q",
            title="Days after the 12:00 UTC origin",
            scale=alt.Scale(domain=[0, 14]),
            axis=alt.Axis(values=[0, 2, 4, 6, 8, 10, 12, 14]),
        )
        band = (
            alt.Chart(shown)
            .mark_area(opacity=0.25, color=colour, aria=False, clip=True)
            .encode(  # ty: ignore[unresolved-attribute]
                x=x, y=alt.Y("q05:Q", title="Experiment 666" if arm == "666" else arm), y2="q95:Q"
            )
        )
        line = (
            alt.Chart(shown).mark_line(color=colour, aria=False, clip=True).encode(x=x, y="q50:Q")  # ty: ignore[unresolved-attribute]
        )
        truth_line = (
            alt.Chart(observed)
            .mark_line(color=ocf.BLACK_1, strokeDash=[3, 2], aria=False, clip=True)
            .encode(x=x, y="observed:Q")  # ty: ignore[unresolved-attribute]
        )
        switch = (
            alt.Chart(pl.DataFrame({"days": [SWITCH_HOURS / 24.0]}))
            .mark_rule(color=ocf.BLACK_1, opacity=0.5, aria=False)
            .encode(x=alt.X("days:Q", scale=alt.Scale(domain=[0, 14])))  # ty: ignore[unresolved-attribute]
        )
        panels.append(
            alt.layer(switch, band, line, truth_line).properties(width=560, height=90)  # ty: ignore[invalid-argument-type]
        )
    return alt.vconcat(*panels).properties(  # ty: ignore[invalid-return-type]
        title=alt.TitleParams(
            [
                f"{title}, farm {label}. Line: q50. Shade: q05 to q95. Dashed: observed power",
                "(per unit of capacity). Grey rule: 144 hours after the 00Z run (5.5 days after",
                "the origin), where the ENS step widens from 3 to 6 hours.",
            ],
            anchor="start",
            fontSize=12,
        )
    )


def solar_input_chart(*, slot: int, title: str) -> alt.LayerChart:
    """Return the ensemble-mean shortwave input of arms C and PM on one example day."""
    series, day, label = chosen_day(technology="solar", slot=slot)
    run = day - timedelta(
        days=1
    )  # the 00Z ENS run that the 12:00 UTC origin of the day before reads
    pieces = []
    for arm, folder in (("C30", "C"), ("PM30", "PM")):
        frame = (
            pl.scan_parquet(sorted(paths.solar_inputs_dir(inputs=folder).glob("*.parquet")))  # ty: ignore[invalid-argument-type]
            .filter(
                (pl.col("time_series_id") == series)
                & (pl.col("init_time") == run)
                & (pl.col("time") > day)
                & (pl.col("time") <= day + timedelta(days=1))
            )
            .select(
                hour=(pl.col("time") - day).dt.total_minutes() / 60.0,
                arm=pl.lit(arm),
                ghi=pl.col("ghi_mean"),
            )
            .collect()
        )
        pieces.append(frame)
    shown = pl.concat(pieces)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=["C30", "PM30"], range=[base.COLOURS["C30"], base.COLOURS["PM30"]]),
        legend=alt.Legend(title=None, orient="top"),
    )
    stamps = (
        alt.Chart(pl.DataFrame({"hour": [6.0, 9.0, 12.0, 15.0, 18.0]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.2, aria=False)
        .encode(x=alt.X("hour:Q", scale=alt.Scale(domain=[6, 18])))  # ty: ignore[unresolved-attribute]
    )
    line = (
        alt.Chart(shown)
        .mark_line(point=True, aria=False, clip=True)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "hour:Q",
                title="Hour of the day (UTC; daylight hours only)",
                scale=alt.Scale(domain=[6, 18]),
                axis=alt.Axis(values=[6, 9, 12, 15, 18]),
            ),
            y=alt.Y("ghi:Q", title="Ensemble-mean shortwave input"),
            color=colour,
        )
    )
    return alt.layer(stamps, line).properties(  # ty: ignore[invalid-return-type]
        width=560, height=200, title=f"{title}, farm {label}: input the networks read"
    )


def wind_input_chart() -> alt.LayerChart:
    """Return the ensemble-mean 100 m wind speed input of arms WC and WS from the W3 origin."""
    series, day, label = chosen_day(technology="wind", slot=WIND_FRONTAL_SLOT)
    origin = day - timedelta(hours=12)
    pieces = []
    for arm, folder in (("WC20", "WC"), ("WS20", "WS")):
        frame = (
            pl.scan_parquet(sorted(paths.wind_features_dir(inputs=folder).glob("*.parquet")))  # ty: ignore[invalid-argument-type]
            .filter(
                (pl.col("time_series_id") == series)
                & (pl.col("power_fcst_init_time") == origin - FEATURE_LAG)
                & (pl.col("valid_time") > origin)
                & (pl.col("valid_time") <= origin + timedelta(hours=WIND_INPUT_HOURS))
            )
            .select(
                hours=(pl.col("valid_time") - origin).dt.total_minutes() / 60.0,
                arm=pl.lit(arm),
                speed=pl.col("speed100_mean").cast(pl.Float64),
            )
            .collect()
        )
        pieces.append(frame)
    shown = pl.concat(pieces)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=["WC20", "WS20"], range=[base.COLOURS["WC20"], base.COLOURS["WS20"]]
        ),
        legend=alt.Legend(title=None, orient="top"),
    )
    stamps = (
        alt.Chart(pl.DataFrame({"hours": [float(h) for h in range(0, 73, 3)]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.2, aria=False)
        .encode(x=alt.X("hours:Q", scale=alt.Scale(domain=[0, 72])))  # ty: ignore[unresolved-attribute]
    )
    line = (
        alt.Chart(shown)
        .mark_line(aria=False, clip=True)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "hours:Q",
                title="Hours after the 12:00 UTC origin",
                scale=alt.Scale(domain=[0, 72]),
                axis=alt.Axis(values=[0, 12, 24, 36, 48, 60, 72]),
            ),
            y=alt.Y("speed:Q", title="Ensemble-mean 100 m wind speed input (m/s)"),
            color=colour,
        )
    )
    return alt.layer(stamps, line).properties(  # ty: ignore[invalid-return-type]
        width=560,
        height=200,
        title=f"Wind farm {label}, frontal passage: input read by the networks; rules: ENS stamps",
    )


def main() -> None:
    """Draw the charts of one technology."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--technology", choices=("solar", "wind"), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    alt.theme.enable("ocf")
    folder = base.CHART_DIR / args.technology
    frames = {
        arm: score.served(arm=arm, seeds=score.seeds_of(arm), smoke=args.smoke)
        for arm in base.ARMS[args.technology]
    }
    if args.technology == "solar":
        frames["666"] = pl.read_parquet(kinks.BACKTEST_DIR / "solar.parquet")
        e742_charts.save(
            chart=horizon_chart(
                technology="solar",
                slot=SOLAR_CLEAR_SLOT,
                frames=frames,
                title="Solar, clear winter day",
            ),
            name="horizon",
            folder=folder,
        )
        for name, slot, title in (
            ("input_clear", SOLAR_CLEAR_SLOT, "Solar, clear winter day"),
            ("input_broken", SOLAR_BROKEN_SLOT, "Solar, broken-cloud winter day"),
        ):
            e742_charts.save(
                chart=solar_input_chart(slot=slot, title=title), name=name, folder=folder
            )
    else:
        e742_charts.save(
            chart=horizon_chart(
                technology="wind",
                slot=WIND_FRONTAL_SLOT,
                frames=frames,
                title="Wind, frontal passage",
            ),
            name="horizon",
            folder=folder,
        )
        e742_charts.save(chart=wind_input_chart(), name="input_frontal", folder=folder)


if __name__ == "__main__":
    paths.guarded_main(main)
