"""Experiment 814's charts, drawn from the scored forecasts that `e00814_score.py` wrote.

The script sits in a subfolder so that the review markers, which hash the top-level `*.py` files,
stay valid. It reads the held-out forecasts, readings, and report, recomputes the per-day intervals,
and writes SVG charts into `docs/ml-experiments/00814-<slug>/`. Every chart pools the three metered
wind farms and shows no date, so no farm label is needed.

    PYTHONPATH=<as in e00814_phases.sh> .venv/bin/python <this file>
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00811_scoring as s811  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00814_common as paths
import e00814_score as score
import e00814_scoring as scoring
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl

OUT_DIR: Final[Path] = Path(__file__).resolve().parents[3] / "docs" / "ml-experiments" / paths.SLUG
WIDTH_PX: Final[int] = 560
NAMES: Final[tuple[str, str, str]] = (
    "Arm A: fill value",
    "Arm B: weather climatology",
    "Fallback: power climatology",
)
SHARE_NAMES_ALL: Final[tuple[str, str, str]] = (
    NAMES[0],
    NAMES[1],
    "Fallback: 811 network on full weather, power climatology if missing",
)
COLOURS: Final[tuple[str, str, str]] = (ocf.DATA_BLUE, ocf.BRAND_ORANGE, ocf.BLACK_1)
DASHES: Final[tuple[list[int], ...]] = ([1, 0], [1, 0], [5, 4])
GAP_TITLE: Final[str] = "Network minus fallback score (points; below 0 is better)"
GAP_SCALE: Final = alt.Scale(domain=[-0.3, 0.6], nice=False)
SHARE_POINTS: Final[tuple[tuple[str, int], ...]] = (
    ("S0", 0),
    ("S3_25", 25),
    ("S3_50", 50),
    ("S3_75", 75),
    ("S1", 100),
)


def load() -> dict[str, np.ndarray]:
    """Return rows' readings, leads, blocks, masks, and every forecast."""
    rows, _, _, _, sites_frame = score.held_out_rows()
    fallback = score.fallback_forecast(rows=rows, sites_frame=sites_frame)
    out: dict[str, np.ndarray] = {
        "actual": rows["actual"].to_numpy(),
        "lead": rows["lead_run_hours"].to_numpy(),
        "blocks": s811.week_blocks(
            valid_days=rows["valid_time"].dt.epoch("d").to_numpy().astype(np.int64)
        ),
        "fallback": fallback,
        "control": np.load(paths.EXP811_DIR / "scored" / "widened.npy"),
    }
    for arm in ("A", "B"):
        for name in ("F0", "F1"):
            out[f"{name}_{arm}"] = np.load(paths.DATA_DIR / "scored" / f"{name}_{arm}.npy")
    run_key = rows["power_fcst_init_time"].dt.epoch("s").to_numpy()
    unique, inverse = np.unique(run_key, return_inverse=True)
    out["uniform"] = np.random.default_rng(paths.SCENARIO_SEED).random(len(unique))[inverse]
    return out


def systems(*, d: dict[str, np.ndarray], mask: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return the forecasts of arm A, arm B, and today's fallback under one mask."""
    return (
        np.where(mask[:, None], d["F1_A"], d["F0_A"]),
        np.where(mask[:, None], d["F1_B"], d["F0_B"]),
        np.where(mask[:, None], d["fallback"], d["control"]),
    )


def share_frame(*, d: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return band width and coverage against the share of runs with missing weather."""
    masks = scoring.scenario_masks(lead_hours=d["lead"], run_uniform=d["uniform"])
    records = []
    for scenario, share in SHARE_POINTS:
        for name, fc in zip(SHARE_NAMES_ALL, systems(d=d, mask=masks[scenario]), strict=True):
            stats = scoring.stats(actual=d["actual"], forecast=fc)
            records.append(
                {
                    "system": name,
                    "share": share,
                    "width": stats.width,
                    "coverage": 100 * stats.inside,
                }
            )
    return pl.DataFrame(records)


def day_frame(*, d: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return per lead day, whole-run masking: score gap to the fallback and coverage."""
    mask = np.ones(len(d["lead"]), dtype=bool)
    day = scoring.lead_day(lead_hours=d["lead"])
    fcs = systems(d=d, mask=mask)
    losses = [scoring.row_loss(actual=d["actual"], forecast=f) for f in fcs]
    records = []
    for k in range(1, scoring.N_DAYS + 1):
        sel = day == k
        for i, name in enumerate(NAMES):
            inside = scoring.stats(actual=d["actual"][sel], forecast=fcs[i][sel]).inside
            row = {
                "system": name,
                "day": k,
                "coverage": 100 * inside,
                "gap": None,
                "low": None,
                "high": None,
            }
            if i < 2:
                mean, low, high = scoring.paired_upper(
                    diff=losses[i][sel] - losses[2][sel], blocks=d["blocks"][sel]
                )
                row.update({"gap": mean, "low": low, "high": high})
            records.append(row)
    return pl.DataFrame(records)


def encodings(
    *, names: tuple[str, ...] = NAMES, show_legend: bool = True
) -> tuple[alt.Color, alt.StrokeDash]:
    """Return the shared colour and dash encodings, so the legend glyphs match the lines."""
    legend = (
        alt.Legend(
            title=None,
            orient="top",
            direction="vertical",
            symbolType="stroke",
            symbolStrokeWidth=3,
            labelLimit=520,
        )
        if show_legend
        else None
    )
    colour = alt.Color(
        "system:N", scale=alt.Scale(domain=list(names), range=list(COLOURS)), legend=legend
    )
    dash = alt.StrokeDash(
        "system:N", scale=alt.Scale(domain=list(names), range=list(DASHES)), legend=legend
    )
    return colour, dash


def lines(
    *,
    frame: pl.DataFrame,
    x: alt.X,
    y: alt.Y,
    title: str,
    height: int = 170,
    names: tuple[str, ...] = NAMES,
    show_legend: bool = True,
) -> alt.LayerChart:
    """Return lines with points for each system."""
    colour, dash = encodings(names=names, show_legend=show_legend)
    base = alt.Chart(frame).encode(x=x, y=y, color=colour, strokeDash=dash)
    return alt.layer(  # ty: ignore[invalid-explicit-return]
        base.mark_line(strokeWidth=2, aria=False),  # ty: ignore[invalid-argument-type]
        base.mark_point(filled=True, size=40, aria=False),  # ty: ignore[invalid-argument-type]
    ).properties(
        width=WIDTH_PX - 90,
        height=height,
        title=alt.TitleParams(title, anchor="start", fontWeight="bold", fontSize=13, offset=4),
    )


def rule_layer(*, value: float, label: str, y_title: str, domain: list[float]) -> alt.Chart:
    """Return a labelled horizontal reference rule."""
    frame = pl.DataFrame({"y": [value], "label": [label]})
    rule = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_rule(strokeDash=[2, 3], color=ocf.BLACK_2, aria=False)
        .encode(y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=domain, nice=False)))
    )
    text = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_text(align="left", dx=4, dy=-6, color=ocf.BLACK_2, fontSize=10, aria=False)
        .encode(y="y:Q", text="label:N", x=alt.value(2))
    )
    return rule + text


def share_chart(*, frame: pl.DataFrame) -> alt.VConcatChart:
    """Draw band width and coverage against the share of runs whose weather is missing."""
    x = alt.X(
        "share:Q",
        title="Share of forecast runs with missing weather (%)",
        axis=alt.Axis(values=[0, 25, 50, 75, 100]),
        scale=alt.Scale(domain=[-3, 103], nice=False),
    )
    width_title = "Mean band width (points of capacity)"
    cov_title = "Readings inside the band (%)"
    top = lines(
        frame=frame,
        x=x,
        y=alt.Y("width:Q", title=width_title, scale=alt.Scale(zero=False)),
        title="Band width, 5% to 95% band (wider means less certain)",
        names=SHARE_NAMES_ALL,
    )
    bottom = alt.layer(
        lines(
            frame=frame,
            x=x,
            y=alt.Y("coverage:Q", title=cov_title, scale=alt.Scale(domain=[88, 100])),
            title="Share of readings inside the band (target 90%)",
            names=SHARE_NAMES_ALL,
            show_legend=False,
        ),
        rule_layer(value=90, label="Target 90%", y_title=cov_title, domain=[88, 100]),
    ).resolve_scale(y="shared")
    return alt.vconcat(top, bottom, spacing=36).properties(  # ty: ignore[invalid-argument-type]
        title=alt.TitleParams(
            [
                "Missing weather widens the bands, which then hold over 90% of readings",
                "Three metered wind farms pooled, five held-out months; no date on any axis.",
            ],
            anchor="start",
            fontSize=14,
        )
    )


GAP_LEGEND_NAMES: Final[tuple[str, str]] = (
    "Zero: fallback's score",
    "Pass limit: +0.50",
)
GAP_LEGEND_COLOURS: Final[tuple[str, str]] = (ocf.BLACK_1, ocf.BLACK_2)
GAP_LEGEND_DASHES: Final[tuple[list[int], list[int]]] = ([1, 0], [2, 3])


def day_chart(*, frame: pl.DataFrame) -> alt.VConcatChart:
    """Draw, per lead day with the whole run missing, the score gap to the fallback and coverage."""
    x = alt.X(
        "day:Q",
        title="Lead day (day 1 is leads of 12 to 24 hours)",
        axis=alt.Axis(values=[1, 3, 5, 7, 9, 11, 13, 14]),
        scale=alt.Scale(domain=[0.5, 14.5], nice=False),
    )
    arm_names = list(NAMES[:2])
    arm_legend = alt.Legend(
        title=None,
        orient="top",
        direction="vertical",
        symbolType="circle",
        symbolSize=80,
        labelLimit=520,
    )
    colour = alt.Color(
        "system:N",
        scale=alt.Scale(domain=arm_names, range=list(COLOURS[:2])),
        legend=arm_legend,
    )
    bar_colour = alt.Color(
        "system:N",
        scale=alt.Scale(domain=arm_names, range=list(COLOURS[:2])),
        legend=None,
    )
    offset = alt.XOffset("system:N", scale=alt.Scale(domain=arm_names, range=[-6, 6]))
    gaps = frame.filter(pl.col("gap").is_not_null())
    gap_y = alt.Y(
        "gap:Q",
        title=GAP_TITLE,
        scale=GAP_SCALE,
    )
    bars = (
        alt.Chart(gaps)  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=2, aria=False)
        .encode(
            x=x,
            xOffset=offset,
            y=alt.Y("low:Q", scale=GAP_SCALE, title=GAP_TITLE),
            y2="high:Q",
            color=bar_colour,
        )
    )
    dots = (
        alt.Chart(gaps)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=45, aria=False)
        .encode(x=x, xOffset=offset, y=gap_y, color=colour)
    )
    rule_legend = alt.Legend(
        title=None, orient="top", symbolType="stroke", symbolStrokeWidth=2, labelLimit=520
    )
    rule_frame = pl.DataFrame({"rule": list(GAP_LEGEND_NAMES), "y": [0.0, paths.P1_MARGIN]})
    rules = (
        alt.Chart(rule_frame)  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=1.5, aria=False)
        .encode(
            y=alt.Y("y:Q", scale=GAP_SCALE),
            stroke=alt.Stroke(
                "rule:N",
                scale=alt.Scale(domain=list(GAP_LEGEND_NAMES), range=list(GAP_LEGEND_COLOURS)),
                legend=rule_legend,
            ),
            strokeDash=alt.StrokeDash(
                "rule:N",
                scale=alt.Scale(domain=list(GAP_LEGEND_NAMES), range=list(GAP_LEGEND_DASHES)),
                legend=rule_legend,
            ),
        )
    )
    top = (
        alt.layer(rules, bars, dots)
        .resolve_scale(color="independent", stroke="independent", strokeDash="independent")
        .properties(  # ty: ignore[missing-attribute, invalid-argument-type]
            width=WIDTH_PX - 90,
            height=170,
            title=alt.TitleParams(
                "Score gap to the fallback, each dot with its 95% interval",
                anchor="start",
                fontWeight="bold",
                fontSize=13,
                offset=4,
            ),
        )
    )
    cov_title = "Readings inside the band (%)"
    bottom = alt.layer(
        lines(
            frame=frame,
            x=x,
            y=alt.Y("coverage:Q", title=cov_title, scale=alt.Scale(domain=[85, 100])),
            title=(
                "Share of readings inside the 5% to 95% band "
                "(target 90%; dashed black is the fallback)"
            ),
            show_legend=False,
        ),
        rule_layer(value=90, label="Target 90%", y_title=cov_title, domain=[85, 100]),
    ).resolve_scale(y="shared")
    return alt.vconcat(top, bottom, spacing=36).properties(  # ty: ignore[invalid-argument-type]
        title=alt.TitleParams(
            [
                "Whole run missing: the networks tie the fallback on score but are over-wide",
                "Three metered wind farms pooled, five held-out months; no date on any axis.",
            ],
            anchor="start",
            fontSize=14,
        )
    )


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG and optimise it with svgo."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def main() -> int:
    """Draw the charts and write the tables the page quotes."""
    d = load()
    shares = share_frame(d=d)
    days = day_frame(d=d)
    save(chart=share_chart(frame=shares), name="width_and_coverage_by_missing_share")
    save(chart=day_chart(frame=days), name="whole_run_missing_by_lead_day")
    (paths.DATA_DIR / "chart_tables.json").write_text(
        json.dumps({"shares": shares.to_dicts(), "days": days.to_dicts()}, indent=1, default=float)
    )
    print(shares.pivot(on="system", index="share", values="coverage"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
