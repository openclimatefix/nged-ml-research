"""Draw experiment 765's example forecast days, zoomed edges, and loss curves (solar only).

The farm-days are experiment 745's (`e00745_example_days.py`, read from its `example_days.parquet`;
the rule was written before any fit and uses observed power and stored ENS summaries only). Each
chart shows, for one farm-day, the day-ahead forecast (the 12:00 UTC origin of the day before) of
arms SR20 (SW-R shortwave), PM20 (production's shortwave; experiment 745's PM30 on seeds 100 to
119), C20 (held-flat shortwave), and IX20 (experiment 742's smooth arm), and experiment 666's
stored file: q50 as a line, the q10 to q90 band as a shade, and observed power as a black dashed
line. Three panels per day: the 24 hours, the zoom from 06:00 to 18:00 UTC with every half-hour a
point, and the edge panel around the 12:00 UTC stamp with q50 only and the y axis fitted to it.
The loss chart shows the training and stopping-window loss per epoch of arms SR20 and PM30 at the
second refit, seed 100, with the stored epoch marked.

The charts identify no generator: farms carry the private letters of experiment 743's
`farm_labels`, power is per unit of capacity, and the axes show hours of the day, never a date.
Every mark sets `aria=False`. Each chart is an SVG optimised by experiment 742's `save` in
`charts/solar/` of experiment 765's data folder.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the 00666, 00742, 00743, 00744, 00745, and 00765 folders, colon-separated> \
        .venv/bin/python ml-experiments/00765-*/e00765_charts.py [--smoke]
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
import e00745_example_days as days  # ty: ignore[unresolved-import]
import e00745_kinks as kinks  # ty: ignore[unresolved-import]
import e00765_common as paths
import e00765_score as score
import plotting.ocf_theme as ocf
import polars as pl

paths.require_attributes(required={e742_charts: ("save",), e743: ("farm_labels",)})

COLOURS: Final[dict[str, str]] = {
    "666": ocf.ENSEMBLE_LINE,
    "C20": ocf.DATA_SKY,
    "PM20": ocf.BRAND_ORANGE,
    "SR20": ocf.DATA_BLUE,
    "IX20": ocf.DATA_GREEN,
}
ARMS: Final[dict[str, tuple[str, ...]]] = {"solar": ("C20", "PM20", "SR20", "IX20")}
LOSS_ARMS: Final[dict[str, str]] = {"PM30": "PM20", "SR20": "SR20"}
"""Fitted arm whose history the loss chart reads, and the label it carries."""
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
    refit = "2026-02-01"
    rows = []
    stored = []
    for fitted, arm in LOSS_ARMS.items():
        path = paths.fit_dir(arm=fitted) / f"refit={refit}_seed=100.json"
        if smoke:
            path = min(paths.fit_dir(arm=fitted).glob("refit=*_seed=100.json"))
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
            domain=list(LOSS_ARMS.values()), range=[COLOURS[a] for a in LOSS_ARMS.values()]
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
    parser.add_argument("--technology", choices=("solar",), default="solar")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    alt.theme.enable("ocf")
    frames = {arm: score.served(name=arm, smoke=args.smoke) for arm in ARMS[args.technology]}
    frames["666"] = pl.read_parquet(kinks.BACKTEST_DIR / "solar.parquet")
    labels = e743.farm_labels()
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
