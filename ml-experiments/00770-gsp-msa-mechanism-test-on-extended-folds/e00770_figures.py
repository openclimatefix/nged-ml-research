# ruff: noqa: E501
"""Experiment 770: the write-up's figures, as optimised SVG files (CPU, stored files only).

Usage: python e00770_figures.py [--winter-origin 2026-01-15] [--summer-origin 2026-06-15]
    [--loss-fold 2026-01] [--out DIR]

Reads `scores/verdict.json`, the stored forecasts of arm R and every arm and seed, the cleaned
readings in experiment 760's `truth.parquet`, and the loss histories. Writes into the experiment's
docs folder (or `--out`), each file optimised with `npx svgo@4 --multipass --precision=1
--final-newline`:

- `headline.svg`: the counted contrasts N1 to N3 with their intervals;
- `forecasts_series_<s>_<season>.svg`: for each series, a winter and a summer origin, the 14-day
  forecast of arm R and every arm, one panel per system. The coloured line and the 90% band are the
  seed-averaged forecast after stitching, the dashed grey line is the median before stitching, the
  black line is the cleaned readings, and a vertical rule marks each 12:00 UTC lead-day seam;
- `loss_curves.svg`: training and validation loss per pass, per arm and stage, for one fold and seed.

The grid supply points are substations, so the charts name the series and carry calendar dates. No
metered generator enters.
"""

import argparse
import json
import subprocess
import textwrap
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00761_core as core  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_score as score
import numpy as np
import polars as pl
from plotting import ocf_theme

WIDTH: Final[int] = 680
PLOT_WIDTH: Final[int] = WIDTH - 90
PANEL_HEIGHT: Final[int] = 92
TEXT_CHARACTERS: Final[int] = 112
MAX_SVG_BYTES: Final[int] = 500_000
BAND_COLUMNS: Final[tuple[str, ...]] = ("q05", "q50", "q95")
READINGS_COLOUR: Final[str] = "#222222"
GREY: Final[str] = "#9A9A9A"
SERIES_LABEL: Final[dict[int, str]] = {
    28: "Series 28 (Bicker Fen 132kV)",
    27: "Series 27 (Walpole 132kV)",
}
SYSTEM_LABEL: Final[dict[str, str]] = {
    "R": "Arm R (production)",
    "M0": "M0 (axial attention)",
    "M1": "M1 (steps in history and target)",
    "M1P": "M1P (placebo target steps)",
    "MH": "MH (steps in history only)",
    "M0f": "M0f (power 3.5 hours old)",
    "M0g": "M0g (one network per GSP)",
}
SYSTEM_COLOUR: Final[dict[str, str]] = {
    "R": ocf_theme.DATA_SKY, "M0": ocf_theme.DATA_BLUE, "M1": ocf_theme.BRAND_ORANGE,
    "M1P": ocf_theme.DATA_PURPLE, "MH": ocf_theme.DATA_GREEN, "M0f": ocf_theme.DATA_AMBER,
    "M0g": ocf_theme.DATA_MAGENTA,
}  # fmt: skip
WINTER_ORIGIN: Final[str] = "2026-01-15"
SUMMER_ORIGIN: Final[str] = "2026-06-15"
END_TIME: Final[datetime] = mine.SELECTION_END_UTC


def title(*, main: str, sub: str = "") -> alt.Title:
    """Return a chart title whose lines are wrapped to the plot area's width."""
    return alt.Title(
        textwrap.wrap(main, width=TEXT_CHARACTERS),
        subtitle=textwrap.wrap(sub, width=TEXT_CHARACTERS) if sub else alt.Undefined,
    )


def save(*, chart: alt.TopLevelMixin, out: Path, name: str) -> Path:
    """Write the chart as SVG, optimise it with svgo, and check its size (500 KB limit)."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True, capture_output=True,
    )  # fmt: skip
    size = path.stat().st_size
    if size > MAX_SVG_BYTES:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {path} ({size:,} bytes)", flush=True)
    return path


def read_truth() -> pl.DataFrame:
    """Return the cleaned readings in % of capacity: `time_series_id`, `valid_time`, `reading`."""
    frame = pl.read_parquet(mine.E760_TRUTH)
    return frame.select("time_series_id", "valid_time", reading=pl.col("observed") * 100)


def fold_of(*, origin: datetime) -> str:
    """Return the fold that holds an origin."""
    return origin.strftime("%Y-%m")


SEEDS_AVERAGED: dict[str, int] = {}
"""The smallest number of seeds averaged per system in the current 14-day figure (for its subtitle)."""


def seed_average(
    *, model: str, fold: str, series: int, origin: datetime, stitch: bool
) -> pl.DataFrame:
    """Return a model's seed-averaged quantiles (% of capacity) for one series and 12:00 UTC origin.

    Args:
        model: `R` or an arm.
        fold: The fold.
        series: The series.
        origin: The 12:00 UTC origin.
        stitch: Stitch each seed with experiment 761's rule before averaging (arms only).

    Returns:
        Columns `valid_time` and `BAND_COLUMNS`, sorted in valid time.
    """
    seeds = mine.CONTROL_SEEDS if model == "R" else mine.SEEDS
    stack = []
    keys = None
    for seed in seeds:
        path = score.model_path(model=model, month=fold, seed=seed)
        if not path.exists():
            continue
        frame = (
            score.read_window(path=path)
            .filter(pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin)
            .sort("valid_time")
        )
        if frame.height != score.WINDOW:
            print(
                f"WARNING: {model} seed {seed} fold {fold} series {series} origin {origin:%Y-%m-%d}: "
                f"{frame.height} of {score.WINDOW} rows, so the seed is left out of the average",
                flush=True,
            )
            continue
        q = frame.select(mine.DELIVERY_COLUMNS).to_numpy().astype(np.float64)
        if stitch and model != "R":
            q = core.stitch(q=q[None])[0]
        stack.append(q)
        keys = frame["valid_time"]
    SEEDS_AVERAGED[model] = min(SEEDS_AVERAGED.get(model, len(stack)), len(stack))
    if not stack or keys is None:
        return pl.DataFrame(
            schema={
                "valid_time": pl.Datetime("us", "UTC"),
                **dict.fromkeys(BAND_COLUMNS, pl.Float64),
            }
        )
    mean = np.sort(np.mean(stack, axis=0), axis=1) * 100
    col = {c: i for i, c in enumerate(mine.DELIVERY_COLUMNS)}
    return pl.DataFrame({"valid_time": keys, **{c: mean[:, col[c]] for c in BAND_COLUMNS}})


def system_panel(
    *, system: str, after: pl.DataFrame, before: pl.DataFrame, readings: pl.DataFrame,
    seams: pl.DataFrame,
) -> alt.TopLevelMixin:  # fmt: skip
    """Return one system's panel: the 90% band and median after stitching, the unstitched median, readings, seams."""
    colour = SYSTEM_COLOUR[system]
    x = alt.X(
        "valid_time:T",
        title=None,
        axis=alt.Axis(format="%d %b", tickCount={"interval": "day", "step": 2}, labelAngle=0),
    )
    layers = [
        alt.Chart(seams)
        .mark_rule(color=GREY, strokeWidth=0.6, strokeDash=[2, 3], aria=False)
        .encode(x=x),  # ty: ignore[unresolved-attribute]
        alt.Chart(after)
        .mark_area(color=colour, opacity=0.18, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x, y=alt.Y("q05:Q", title="% of capacity", scale=alt.Scale(zero=False)), y2="q95:Q"
        ),
    ]
    if system != "R" and before.height:
        layers.append(
            alt.Chart(before)
            .mark_line(color=GREY, strokeWidth=1.0, strokeDash=[4, 2], aria=False)
            .encode(x=x, y="q50:Q")  # ty: ignore[unresolved-attribute]
        )
    layers.extend(
        [
            alt.Chart(after)
            .mark_line(color=colour, strokeWidth=1.6, aria=False)
            .encode(x=x, y="q50:Q"),  # ty: ignore[unresolved-attribute]
            alt.Chart(readings)
            .mark_line(color=READINGS_COLOUR, strokeWidth=1, aria=False)
            .encode(x=x, y="reading:Q"),  # ty: ignore[unresolved-attribute]
        ]
    )
    return alt.layer(*layers).properties(
        width=PLOT_WIDTH, height=PANEL_HEIGHT, title=SYSTEM_LABEL[system]
    )


def forecast_figure(
    *, series: int, origin: datetime, season: str, truth: pl.DataFrame
) -> alt.TopLevelMixin | None:  # fmt: skip
    """Return the 14-day figure of every system from one origin, or None when no system has a forecast."""
    hi = min(origin + timedelta(days=14), END_TIME)
    readings = truth.filter(
        pl.col("time_series_id") == series,
        pl.col("valid_time") >= origin,
        pl.col("valid_time") < hi,
    ).select("valid_time", "reading")
    seams = pl.DataFrame(
        {"valid_time": [origin + timedelta(days=k) for k in range(1, 14)]},
        schema={"valid_time": pl.Datetime("us", "UTC")},
    )
    panels = []
    SEEDS_AVERAGED.clear()
    for system in ("R", *mine.active_arms()):
        after = seed_average(
            model=system, fold=fold_of(origin=origin), series=series, origin=origin, stitch=True
        )
        if not after.height:
            continue
        before = seed_average(
            model=system, fold=fold_of(origin=origin), series=series, origin=origin, stitch=False
        )
        panels.append(
            system_panel(
                system=system,
                after=after.filter(pl.col("valid_time") < hi),
                before=before.filter(pl.col("valid_time") < hi),
                readings=readings,
                seams=seams,
            )
        )
    if not panels:
        return None
    return alt.vconcat(*panels, spacing=14).properties(  # ty: ignore[invalid-argument-type]
        title=title(
            main=f"{SERIES_LABEL[series]}: {season} forecast, all 14 days, from 12:00 UTC on {origin:%d %B %Y}",
            sub=(
                "Black: cleaned readings. Coloured line: median of the seed-averaged forecast after stitching. "
                "Dashed grey line: median before stitching (MSA arms). Shade: 90% band (q05 to q95). "
                "Dotted vertical lines: the 12:00 UTC seams between lead days. Readings in % of effective capacity. "
                "Seeds averaged: " + ", ".join(f"{k} {v}" for k, v in SEEDS_AVERAGED.items()) + "."
            ),
        )
    )


def headline_chart(*, verdict: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the counted contrasts with their intervals (negative is better)."""
    rows = [
        {
            "contrast": f"{k}: {c['first']} minus {c['second']}", "point": c["point"],
            "lower": c["lower"], "upper": c["upper"],
        }
        for k, c in verdict["counted"].items()
    ]  # fmt: skip
    frame = pl.DataFrame(rows)
    y = alt.Y("contrast:N", title=None, sort=None)
    zero = (
        alt.Chart(pl.DataFrame({"zero": [0.0]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color="#666666", aria=False)
        .encode(x="zero:Q")
    )  # ty: ignore[unresolved-attribute]
    bars = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_rule(color=ocf_theme.DATA_BLUE, strokeWidth=2, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            y=y,
            x=alt.X(
                "lower:Q",
                title="CRPS difference at series 28 (points of capacity; negative is better)",
            ),
            x2="upper:Q",
        )
    )
    points = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_point(color=ocf_theme.DATA_BLUE, filled=True, size=70, aria=False)
        .encode(y=y, x="point:Q")
    )  # ty: ignore[unresolved-attribute]
    return alt.layer(zero, bars, points).properties(
        width=PLOT_WIDTH,
        height=110,
        title=title(
            main="The counted contrasts at series 28, with their 98.33% intervals",
            sub=f"Verdict row {verdict['verdict_row']}: {verdict['verdict']}. Each interval is the point plus or minus 2.394 standard errors.",
        ),
    )


def loss_frame(*, fold: str, seed: int = 0) -> pl.DataFrame:
    """Return the stored training and validation loss of every arm and stage of one fold and seed."""
    rows: list[dict[str, Any]] = []
    for arm in mine.active_arms():
        for unit, _ in mine.units_of(arm=arm)[:1]:
            for stage in (1, 2, 3):
                path = mine.loss_history_path(arm=unit, fold=fold, seed=seed, stage=stage)
                if not path.exists():
                    continue
                body = json.loads(path.read_text())
                for i, (a, b) in enumerate(
                    zip(body["train_history"], body["val_history"], strict=True), start=1
                ):
                    rows.append(
                        {
                            "arm": arm,
                            "stage": f"Stage {stage}",
                            "pass": i,
                            "kind": "Training",
                            "loss": a,
                        }
                    )
                    rows.append(
                        {
                            "arm": arm,
                            "stage": f"Stage {stage}",
                            "pass": i,
                            "kind": "Validation",
                            "loss": b,
                        }
                    )
    return pl.DataFrame(rows)


def loss_chart(*, frame: pl.DataFrame, fold: str) -> alt.TopLevelMixin:
    """Return training and validation loss per pass, per arm (rows) and stage (columns)."""
    return (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_line(aria=False)
        .encode(
            x=alt.X("pass:Q", title="Pass"),
            y=alt.Y("loss:Q", title="Loss (standardised units)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "kind:N",
                title=None,
                scale=alt.Scale(
                    domain=["Training", "Validation"],
                    range=[ocf_theme.DATA_SKY, ocf_theme.BRAND_ORANGE],
                ),
            ),
            row=alt.Row("arm:N", title=None),
            column=alt.Column("stage:N", title=None),
        )
        .properties(
            width=150,
            height=70,
            title=title(main=f"Training and validation loss per pass, fold {fold}, seed 0"),
        )
    )


def run(*, args: argparse.Namespace) -> None:
    """Write every figure that the stored files allow."""
    out = Path(args.out) if args.out else mine.DOCS_DIR
    verdict_path = mine.DATA_DIR / "scores" / "verdict.json"
    if verdict_path.exists():
        save(
            chart=headline_chart(verdict=json.loads(verdict_path.read_text())),
            out=out,
            name="headline",
        )
    truth = read_truth()
    origins = {
        "winter": datetime.fromisoformat(args.winter_origin).replace(hour=12, tzinfo=UTC),
        "summer": datetime.fromisoformat(args.summer_origin).replace(hour=12, tzinfo=UTC),
    }
    for series in mine.SERIES:
        for season, origin in origins.items():
            chart = forecast_figure(series=series, origin=origin, season=season, truth=truth)
            if chart is None:
                print(f"no forecasts for series {series}, {season}", flush=True)
                continue
            save(chart=chart, out=out, name=f"forecasts_series_{series}_{season}")
    frame = loss_frame(fold=args.loss_fold)
    if frame.height:
        save(chart=loss_chart(frame=frame, fold=args.loss_fold), out=out, name="loss_curves")


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winter-origin", default=WINTER_ORIGIN)
    parser.add_argument("--summer-origin", default=SUMMER_ORIGIN)
    parser.add_argument("--loss-fold", default=mine.TIMING_FOLD)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    raise SystemExit(mine.run_guarded(phase="figures", arm="-", main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
