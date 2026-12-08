"""Draw experiment 745's charts: example days, zoomed edges, and the loss curves.

- **Example days.** For each farm-day that `e00745_example_days.py` chose, the day-ahead forecast
  (the 12:00 UTC origin of the day before) of every arm of the technology, and for solar of
  experiment 666's stored `solar.parquet`: q50 as a line, the q10 to q90 band as a shade, and
  observed power as a black line, over the 24 hours of the day.
- **Zoomed panels.** The same forecasts over the 12 hours from 06:00 to 18:00 UTC, every
  half-hour drawn as a point and the ENS stamps marked. For wind, a second zoomed panel shows the
  forecast from the 12:00 UTC origin eight days before, whose valid times lie in the 6-hourly
  regime (168 to 192 hours after the 00Z run).
- **Loss curves.** The training and stopping-window loss per epoch of each arm's second refit,
  seed 100, from the fit histories (in a smoke test, the first refit that has a history).

The charts identify no generator: farms carry the private letters that `e00745_example_days.py`
prints, power is per unit of capacity, and the axes show hours of the day, never a date. Every mark
sets `aria=False`. Each chart is saved as an SVG optimised by experiment 742's `save` (svgo) and
a PNG, in `charts/` of experiment 745's data folder, from which the write-up copies the charts it
shows.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        uv run --no-sync python ml-experiments/00745-*/e00745_charts.py --technology solar [--smoke]
"""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00742_charts as e742_charts  # ty: ignore[unresolved-import]
import e00743_common as e743  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_example_days as days
import e00745_kinks as kinks
import e00745_score as score
import plotting.ocf_theme as ocf
import polars as pl

paths.require_attributes(required={e742_charts: ("save",), e743: ("farm_labels",)})

COLOURS: Final[dict[str, str]] = {
    "666": ocf.ENSEMBLE_LINE,
    "C30": ocf.DATA_SKY,
    "PM30": ocf.BRAND_ORANGE,
    "PMw10": ocf.DATA_BLUE,
    "IX30": ocf.DATA_GREEN,
    "WC20": ocf.DATA_SKY,
    "WS20": ocf.BRAND_ORANGE,
}
ARMS: Final[dict[str, tuple[str, ...]]] = {
    "solar": ("C30", "PM30", "PMw10", "IX30"),
    "wind": ("WC20", "WS20"),
}
CLOCK_LABEL_EXPR: Final[str] = (
    "(floor(datum.value) < 10 ? '0' : '') + floor(datum.value) + ':'"
    " + (datum.value % 1 == 0.5 ? '30' : '00')"
)
LEGEND_LABEL_EXPR: Final[str] = "datum.label == '666' ? 'Experiment 666' : datum.label"
CHART_DIR: Final[Path] = paths.DATA_DIR / "charts"


def day_frame(
    *,
    frames: dict[str, pl.DataFrame],
    series: int,
    day: datetime,
    capacity: float,
    days_before: int,
) -> pl.DataFrame:
    """Return each arm's q10, q50, and q90 on one farm-day, per unit of capacity.

    The origin is 12:00 UTC on the day `days_before` days before the farm-day.
    """
    origin = day - timedelta(days=days_before - 1, hours=12)
    pieces = []
    for arm, frame in frames.items():
        pieces.append(
            frame.filter(
                (pl.col("time_series_id") == series)
                & (pl.col("power_fcst_init_time") == origin)
                & (pl.col("valid_time") > day)
                & (pl.col("valid_time") <= day + timedelta(days=1))
            ).select(
                hour=(pl.col("valid_time") - day).dt.total_minutes() / 60.0,
                arm=pl.lit(arm),
                q10=pl.col("q10").cast(pl.Float64) / capacity,
                q50=pl.col("q50").cast(pl.Float64) / capacity,
                q90=pl.col("q90").cast(pl.Float64) / capacity,
            )
        )
    return pl.concat(pieces)


def chart(
    *,
    forecast: pl.DataFrame,
    observed: pl.DataFrame,
    title: str,
    zoom: bool,
    stamp_hours: int,
    edge: bool = False,
) -> alt.LayerChart:
    """Return the band, median, and observed layers of one farm-day, stamps every `stamp_hours`.

    With `edge`, the chart covers the 3 hours around the 12:00 UTC stamp, draws only the q50 lines
    and the observed line, and fits the y axis to the q50 lines, so that a step of a few hundredths
    of the capacity is visible.
    """
    hours = (10.5, 13.5) if edge else (6.0, 18.0) if zoom else (0.0, 24.0)
    tick_step = 0.5 if edge else 1.0 if zoom else 3.0
    ticks = [hours[0] + tick_step * i for i in range(int((hours[1] - hours[0]) / tick_step) + 1)]
    x = alt.X(
        "hour:Q",
        title="Time of day (UTC)",
        scale=alt.Scale(domain=list(hours)),
        axis=alt.Axis(values=ticks, labelExpr=CLOCK_LABEL_EXPR),
    )
    in_window = forecast.filter(pl.col("hour").is_between(*hours))
    y_scale = alt.Scale(zero=True)
    if edge:
        low = float(in_window["q50"].min())  # ty: ignore[invalid-argument-type]
        high = float(in_window["q50"].max())  # ty: ignore[invalid-argument-type]
        pad = 0.1 * (high - low)
        y_scale = alt.Scale(domain=[low - pad, high + pad], zero=False)
    y = alt.Y("q50:Q", title="Power per unit of capacity", scale=y_scale)
    shown_arms = [a for a in COLOURS if a in forecast["arm"].unique().to_list()]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=shown_arms, range=[COLOURS[a] for a in shown_arms]),
        legend=alt.Legend(title=None, labelExpr=LEGEND_LABEL_EXPR),
    )
    shown = forecast.filter(pl.col("hour").is_between(*hours))
    band = (
        alt.Chart(shown)
        .mark_area(opacity=0.2, clip=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x, y="q10:Q", y2="q90:Q", color=colour
        )
    )
    line = (
        alt.Chart(shown)
        .mark_line(point=zoom or edge, clip=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x, y=y, color=colour
        )
    )
    truth = (
        alt.Chart(observed.filter(pl.col("hour").is_between(*hours)))
        .mark_line(color=ocf.BLACK_1, strokeDash=[3, 2], clip=True, aria=False)
        .encode(x=x, y=alt.Y("observed:Q", scale=y_scale))  # ty: ignore[unresolved-attribute]
    )
    stamps = (
        alt.Chart(
            pl.DataFrame(
                {"hour": [float(h) for h in range(0, 25, stamp_hours) if hours[0] <= h <= hours[1]]}
            )
        )
        .mark_rule(color=ocf.BLACK_1, opacity=0.2, aria=False)
        .encode(x=x)  # ty: ignore[unresolved-attribute]
    )
    layers = (stamps, line, truth) if edge else (stamps, band, line, truth)
    return alt.layer(*layers).properties(  # ty: ignore[invalid-return-type]
        width=560, height=220, title=title
    )


def loss_chart(*, technology: str, smoke: bool) -> alt.LayerChart:
    """Return the per-epoch losses of each arm's second refit, seed 100, with the stored epoch."""
    refit = "2026-02-01" if technology == "solar" else "2025-12-01"
    rows = []
    stored = []
    for arm in ARMS[technology]:
        path = paths.fit_dir(arm=arm) / f"refit={refit}_seed=100.json"
        if smoke:
            path = min(paths.fit_dir(arm=arm).glob("refit=*_seed=100.json"))
        history = json.loads(path.read_text())
        best = int(history["best_epoch"])
        stored.append({"arm": arm, "epoch": best, "value": history["stop"][best - 1]})
        for kind in ("train", "stop"):
            rows.extend(
                {"arm": arm, "loss": kind, "epoch": i + 1, "value": v}
                for i, v in enumerate(history[kind])
            )
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=list(ARMS[technology]), range=[COLOURS[a] for a in ARMS[technology]]
        ),
    )
    lines = (
        alt.Chart(pl.DataFrame(rows))
        .mark_line(point=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("value:Q", title="Loss", scale=alt.Scale(zero=False)),
            color=colour,
            strokeDash=alt.StrokeDash(
                "loss:N",
                legend=alt.Legend(
                    title=["Dashed: training", "Solid: stopping window", "Diamond: stored epoch"]
                ),
            ),
        )
    )
    diamonds = (
        alt.Chart(pl.DataFrame(stored))
        .mark_point(shape="diamond", size=160, filled=True, stroke=ocf.BLACK_1, aria=False)
        .encode(x="epoch:Q", y="value:Q", color=colour)  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(lines, diamonds).properties(width=560, height=220)  # ty: ignore[invalid-return-type]


def main() -> None:
    """Draw every chart of one technology."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--technology", choices=("solar", "wind"), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    alt.theme.enable("ocf")
    frames = {
        arm: score.served(arm=arm, seeds=score.seeds_of(arm), smoke=args.smoke)
        for arm in ARMS[args.technology]
    }
    if args.technology == "solar":
        frames["666"] = pl.read_parquet(kinks.BACKTEST_DIR / "solar.parquet")
    labels = e743.farm_labels() if args.technology == "solar" else days.wind_labels()
    capacity = pl.read_parquet(kinks.BACKTEST_DIR / "series_capacity.parquet")
    truth = pl.read_parquet(kinks.BACKTEST_DIR / f"ground_truth_{args.technology}.parquet")
    chosen = pl.read_parquet(days.OUT_PATH).filter(pl.col("technology") == args.technology)
    if args.smoke:
        first = frames[ARMS[args.technology][0]].row(0, named=True)
        chosen = pl.DataFrame(
            {
                "criterion": ["smoke"],
                "season": [None],
                "time_series_id": [int(first["time_series_id"])],
                "day": [(first["power_fcst_init_time"] + timedelta(hours=12)).date()],
            }
        )
    folder = CHART_DIR / args.technology
    for i, row in enumerate(chosen.iter_rows(named=True)):
        day = datetime.combine(row["day"], datetime.min.time(), tzinfo=UTC)
        series = int(row["time_series_id"])
        scale = float(capacity.filter(pl.col("time_series_id") == series)["capacity"].item())
        observed = truth.filter(
            (pl.col("time_series_id") == series)
            & (pl.col("valid_time") > day)
            & (pl.col("valid_time") <= day + timedelta(days=1))
        ).select(
            hour=(pl.col("valid_time") - day).dt.total_minutes() / 60.0,
            observed=pl.col("power").cast(pl.Float64) / scale,
        )
        label = labels.get(series, "?")
        season = "" if row["season"] is None else f", {row['season']}"
        title = f"{args.technology.capitalize()} farm {label}: {row['criterion']}{season}"
        panels = [
            ("", 1, False, 3, False),
            ("_zoom", 1, True, 3, False),
            ("_edge", 1, True, 3, True),
        ]
        if args.technology == "wind":
            panels += [("_zoom_6h", 8, True, 6, False), ("_edge_6h", 8, True, 6, True)]
        for suffix, days_before, zoom, stamp_hours, edge in panels:
            forecast = day_frame(
                frames=frames, series=series, day=day, capacity=scale, days_before=days_before
            )
            if forecast.is_empty():
                print(f"example {i}{suffix}: no forecast from that origin; skipped")
                continue
            lead = "" if days_before == 1 else f", forecast from {days_before} days before"
            e742_charts.save(
                chart=chart(
                    forecast=forecast,
                    observed=observed,
                    title=title + lead,
                    zoom=zoom,
                    stamp_hours=stamp_hours,
                    edge=edge,
                ),
                name=f"example_{i:02d}{suffix}",
                folder=folder,
            )
    e742_charts.save(
        chart=loss_chart(technology=args.technology, smoke=args.smoke), name="losses", folder=folder
    )


if __name__ == "__main__":
    paths.guarded_main(main)
