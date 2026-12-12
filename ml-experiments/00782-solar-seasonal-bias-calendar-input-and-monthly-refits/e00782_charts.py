"""Draw experiment 782's figures from the scorer's facts and the stored cells.

The charts follow the repository's `dataviz` skill: colours from `plotting.ocf_theme` (the main
data colours only), colour first, the text-column width, a key above the plot that draws every mark
as the plot does (`e00775_charts.key_row`), and SVG through `svgo`. Power is a fraction of the
stored effective capacity and every error is in points of capacity. Farms are "Solar farm A" to
"Solar farm F", from a private shuffle drawn once from the operating system's entropy and stored
only under the experiment's private data folder; no axis or caption carries a calendar date or a
generator name, identifier, or size, and `aria=False` is set on every mark that draws a farm's
series. Aggregates over the six farms carry the origin month on the axis.

1. **Error by month.** The mean error of the median by origin month for each arm, with 95%
   intervals, development and confirmatory origins on one axis.
2. **Error by refit age.** The same for family N0 and family NC, one panel per refit age.
3. **Seven-day windows.** For one farm, the observed power, the median, and the q05 to q95 band of
   the control and of the best arm, seven fixed days in the first half of each month, drawn
   as day-ahead forecasts joined end to end (days 1 to 7 on the axis).
4. **Two forecasts.** One day-ahead forecast and one 14-day forecast against the observation, for
   the control and the best arm, on the origin that the rule fixes in advance: a fixed day of the
   origin month with the largest absolute error of the control.
5. **Losses.** The training and stopping-window loss against the epoch for one refit and one seed
   per family, with the stored epoch marked.
6. **Upper tail.** T and the share of observations above q99 per arm.

    PYTHONPATH=<666>:<742>:<745>:<775>:<782 folders> .venv/bin/python e00782_charts.py --part dev
"""

import argparse
import json
import os
import secrets
from datetime import date
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00742_charts as e742_charts
import e00745_common as p745
import e00775_charts as c775
import e00782_analysis as analysis
import e00782_cells as cells
import e00782_common as paths
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import pv_sites

from studies import charts

p745.require_attributes(
    required={e742_charts: ("save",), c775: ("key_row", "Glyph"), charts: ("CONTENT_WIDTH_PX",)}
)

WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 130
ARM_NAMES: Final[dict[str, str]] = {
    "Q0": "Q0 control (quarterly, no calendar)",
    "M0": "M0 (monthly, no calendar)",
    "QC": "QC (quarterly, calendar)",
    "MC": "MC (monthly, calendar)",
    "NP": "NP placebo (monthly, permuted calendar)",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "Q0": ocf.BLACK_1,
    "M0": ocf.DATA_BLUE,
    "QC": ocf.BRAND_ORANGE,
    "MC": ocf.DATA_GREEN,
    "NP": ocf.DATA_PURPLE,
}
FAMILY_COLOURS: Final[dict[str, str]] = {"N0": ocf.DATA_BLUE, "NC": ocf.BRAND_ORANGE}
MONTH_NAMES: Final[tuple[str, ...]] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
OBSERVED_COLOUR: Final[str] = ocf.BLACK_1
BAND_COLOUR: Final[str] = ocf.GREY_3
BAND_OPACITY: Final[float] = 0.6


def farm_labels() -> dict[int, str]:
    """Return each farm's private chart label, drawing the shuffle on first use."""
    ids = sorted(pv_sites()["time_series_id"].to_list())
    if paths.LABELS_PATH.exists():
        stored = {int(k): v for k, v in json.loads(paths.LABELS_PATH.read_text()).items()}
        if set(ids) <= set(stored):
            return stored
    letters = [f"Solar farm {c}" for c in "ABCDEF"[: len(ids)]]
    secrets.SystemRandom().shuffle(letters)
    labels = dict(zip(ids, letters, strict=True))
    paths.LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    paths.LABELS_PATH.write_text(json.dumps(labels))
    return labels


def month_label(*, month: str) -> str:
    """Return a month name from `YYYY-MM`."""
    return MONTH_NAMES[int(month[5:7]) - 1]


def error_by_month(*, facts: dict, arms: tuple[str, ...], title: str) -> alt.TopLevelMixin:
    """Figure 1: mean error of the median by origin month for each arm, with 95% intervals."""
    rows = []
    for arm in arms:
        for i, month in enumerate(facts["months"]):
            lo, hi = facts["E_ci"][arm][i]
            rows.append(
                {
                    "month": month_label(month=month),
                    "order": i,
                    "arm": ARM_NAMES[arm],
                    "error": facts["E_by_month"][arm][i],
                    "lo": lo,
                    "hi": hi,
                }
            )
    frame = pl.DataFrame(rows)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[ARM_NAMES[a] for a in arms], range=[ARM_COLOURS[a] for a in arms]),
        legend=None,
    )
    x = alt.X("month:N", sort=alt.EncodingSortField("order"), title="Origin month")
    base = alt.Chart(frame)
    lines = base.mark_line(strokeWidth=2, aria=False).encode(  # ty: ignore[missing-attribute]
        x=x, y=alt.Y("error:Q", title="Mean error of the median (points of capacity)"), color=colour
    )
    points = base.mark_point(filled=True, size=40, aria=False).encode(  # ty: ignore[missing-attribute]
        x=x, y="error:Q", color=colour
    )
    bars = base.mark_rule(strokeWidth=1, aria=False).encode(x=x, y="lo:Q", y2="hi:Q", color=colour)  # ty: ignore[missing-attribute]
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color=ocf.GREY_2, strokeDash=[4, 3], aria=False)
        .encode(y="y:Q")  # ty: ignore[missing-attribute]
    )
    key = c775.key_row(
        rows=[
            [
                c775.Glyph(kind="dotline", label=ARM_NAMES[a], colour=ARM_COLOURS[a])
                for a in arms[:3]
            ],
            [
                *[
                    c775.Glyph(kind="dotline", label=ARM_NAMES[a], colour=ARM_COLOURS[a])
                    for a in arms[3:]
                ],
                c775.Glyph(
                    kind="line", label="zero error", colour=ocf.GREY_2, dash=(4, 3), stroke=1
                ),
                c775.Glyph(kind="vline", label="95% interval of the month", colour=ocf.BLACK_1),
            ],
        ]
    )
    panel = alt.layer(zero, bars, lines, points).properties(width=PLOT_WIDTH, height=260)
    return alt.vconcat(key, panel).properties(
        title=alt.TitleParams(text=charts.wrapped(text=title), anchor="start", fontSize=13)
    )


def error_by_age(*, facts: dict, title: str) -> alt.TopLevelMixin:
    """Figure 2: the mean error by origin month, one panel per refit age, for N0 and NC."""
    rows = []
    for family in ("N0", "NC"):
        table = facts["age"][f"{family}_E_by_month_and_age"]
        for age, values in table.items():
            for i, month in enumerate(facts["months"]):
                rows.append(
                    {
                        "month": month_label(month=month),
                        "order": i,
                        "family": family,
                        "age": f"refit age {age} month(s)",
                        "error": values[i],
                    }
                )
    frame = pl.DataFrame(rows)
    colour = alt.Color(
        "family:N",
        scale=alt.Scale(domain=list(FAMILY_COLOURS), range=list(FAMILY_COLOURS.values())),
        legend=None,
    )
    x = alt.X("month:N", sort=alt.EncodingSortField("order"), title="Origin month")
    panels = []
    for age in sorted(frame["age"].unique().to_list()):
        sub = alt.Chart(frame.filter(pl.col("age") == age))
        panels.append(
            alt.layer(
                sub.mark_line(strokeWidth=2, aria=False).encode(  # ty: ignore[missing-attribute]
                    x=x,
                    y=alt.Y("error:Q", title="Mean error (points)"),
                    color=colour,
                ),
                sub.mark_point(filled=True, size=40, aria=False).encode(  # ty: ignore[missing-attribute]
                    x=x, y="error:Q", color=colour
                ),
            ).properties(width=PLOT_WIDTH, height=130, title=age)
        )
    key = c775.key_row(
        rows=[
            [
                c775.Glyph(
                    kind="dotline", label="N0 (no calendar input)", colour=FAMILY_COLOURS["N0"]
                ),
                c775.Glyph(
                    kind="dotline", label="NC (calendar input)", colour=FAMILY_COLOURS["NC"]
                ),
            ]
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=alt.TitleParams(text=charts.wrapped(text=title), anchor="start", fontSize=13)
    )


def break_gaps(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the rows with a null row after every gap above 90 minutes, so lines break there.

    The stored rows hold daylight half-hours only, so without the null rows a line would join
    each dusk to the next dawn, and a missing day to the days around it.
    """
    value_columns = [c for c in frame.columns if c.endswith("_frac") or c == "actual"]
    frame = frame.sort("time")
    breaks = frame.filter(
        (pl.col("time").shift(-1) - pl.col("time")) > pl.duration(minutes=90)
    ).with_columns(
        time=pl.col("time") + pl.duration(minutes=1),
        **{c: pl.lit(None, dtype=pl.Float64) for c in value_columns},
    )
    return pl.concat([frame, breaks], how="vertical_relaxed").sort("time")


def window_rows(*, arm: str, month: date, farm: int) -> pl.DataFrame:
    """Return the day-ahead rows of the seven origins of a fixed week early in the month."""
    tag, m, age = analysis.arm_cells(arm=arm, months=(month,))[0]
    frame = pl.read_parquet(cells.cell_path(tag=tag, month=m, age=age)).filter(
        (pl.col("time_series_id") == farm)
        & pl.col("day_ahead")
        & (pl.col("origin_date") >= date(month.year, month.month, 8))
        & (pl.col("origin_date") < date(month.year, month.month, 15))
    )
    if frame.height == 0:
        return frame
    frame = break_gaps(frame=frame)
    start = frame["time"].min()
    return frame.with_columns(
        day=1.0 + (pl.col("time") - start).dt.total_minutes() / 1440.0, arm=pl.lit(ARM_NAMES[arm])
    )


def seven_day_windows(
    *, months: tuple[date, ...], best: str, farm: int, title: str
) -> alt.TopLevelMixin:
    """Figure 3: observed power and the forecasts of the control and the best arm, by month."""
    panels = []
    for month in months:
        pieces = [window_rows(arm=arm, month=month, farm=farm) for arm in ("Q0", best)]
        if any(p.height == 0 for p in pieces):
            continue
        frame = pl.concat(pieces)
        colour = alt.Color(
            "arm:N",
            scale=alt.Scale(
                domain=[ARM_NAMES["Q0"], ARM_NAMES[best]],
                range=[ARM_COLOURS["Q0"], ARM_COLOURS[best]],
            ),
            legend=None,
        )
        base = alt.Chart(frame)
        band = base.mark_area(opacity=BAND_OPACITY, aria=False).encode(  # ty: ignore[missing-attribute]
            x=alt.X("day:Q", title="Day (1 to 7)", axis=alt.Axis(values=[1, 2, 3, 4, 5, 6, 7])),
            y=alt.Y("q05_frac:Q", title="Fraction of capacity"),
            y2="q95_frac:Q",
            color=colour,
        )
        median = base.mark_line(strokeWidth=1.5, aria=False).encode(  # ty: ignore[missing-attribute]
            x="day:Q", y="q50_frac:Q", color=colour
        )
        observed = (
            alt.Chart(pieces[0])
            .mark_line(strokeWidth=1, color=OBSERVED_COLOUR, aria=False)
            .encode(x="day:Q", y="actual:Q")  # ty: ignore[missing-attribute]
        )
        panels.append(
            alt.layer(band, median, observed).properties(
                width=PLOT_WIDTH,
                height=110,
                title=f"{month_label(month=f'{month:%Y-%m}')} {month.year}",
            )
        )
    key = c775.key_row(
        rows=[
            [
                c775.Glyph(kind="line", label="Observed power", colour=OBSERVED_COLOUR, stroke=1),
                c775.Glyph(kind="line", label=ARM_NAMES["Q0"], colour=ARM_COLOURS["Q0"]),
                c775.Glyph(kind="line", label=ARM_NAMES[best], colour=ARM_COLOURS[best]),
                c775.Glyph(
                    kind="swatch",
                    label=f"{ARM_NAMES['Q0']}: q05 to q95 band",
                    colour=ARM_COLOURS["Q0"],
                    opacity=BAND_OPACITY,
                ),
                c775.Glyph(
                    kind="swatch",
                    label=f"{ARM_NAMES[best]}: q05 to q95 band",
                    colour=ARM_COLOURS[best],
                    opacity=BAND_OPACITY,
                ),
            ]
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=alt.TitleParams(text=charts.wrapped(text=title), anchor="start", fontSize=13)
    )


def forecast_examples(*, facts: dict, months: tuple[date, ...], best: str, farm: int, title: str):  # noqa: ANN201
    """Figure 4: a day-ahead forecast and the 14-day forecast of one origin against the observation.

    The origin is a fixed day of the origin month in which the control's absolute error of the
    median is largest, a rule fixed before any score.
    """
    errors = [abs(v) for v in facts["E_by_month"]["Q0"]]
    month = months[int(np.argmax(errors))]
    origin = date(month.year, month.month, 8)
    pieces = []
    for arm in ("Q0", best):
        tag, m, age = analysis.arm_cells(arm=arm, months=(month,))[0]
        pieces.append(
            pl.read_parquet(cells.cell_path(tag=tag, month=m, age=age)).filter(
                (pl.col("time_series_id") == farm) & (pl.col("origin_date") == origin)
            )
        )
        pieces[-1] = break_gaps(frame=pieces[-1]).with_columns(arm=pl.lit(ARM_NAMES[arm]))
    frame = pl.concat(pieces)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=[ARM_NAMES["Q0"], ARM_NAMES[best]], range=[ARM_COLOURS["Q0"], ARM_COLOURS[best]]
        ),
        legend=None,
    )
    panels = []
    for name, sub in (
        ("Day-ahead forecast (lead 0.5 to 1.5 days)", frame.filter(pl.col("day_ahead"))),
        ("The whole 14-day forecast", frame),
    ):
        base = alt.Chart(sub)
        x = alt.X("lead_days:Q", title="Lead from the origin (days)")
        band = base.mark_area(opacity=BAND_OPACITY, aria=False).encode(  # ty: ignore[missing-attribute]
            x=x, y=alt.Y("q05_frac:Q", title="Fraction of capacity"), y2="q95_frac:Q", color=colour
        )
        median = base.mark_line(strokeWidth=1.5, aria=False).encode(  # ty: ignore[missing-attribute]
            x=x, y="q50_frac:Q", color=colour
        )
        observed = (
            alt.Chart(sub.filter(pl.col("arm") == ARM_NAMES["Q0"]))
            .mark_line(strokeWidth=1, color=OBSERVED_COLOUR, aria=False)
            .encode(x=x, y="actual:Q")  # ty: ignore[missing-attribute]
        )
        panels.append(
            alt.layer(band, median, observed).properties(width=PLOT_WIDTH, height=150, title=name)
        )
    key = c775.key_row(
        rows=[
            [
                c775.Glyph(kind="line", label="Observed power", colour=OBSERVED_COLOUR, stroke=1),
                c775.Glyph(kind="line", label=ARM_NAMES["Q0"], colour=ARM_COLOURS["Q0"]),
                c775.Glyph(kind="line", label=ARM_NAMES[best], colour=ARM_COLOURS[best]),
                c775.Glyph(
                    kind="swatch",
                    label=f"{ARM_NAMES['Q0']}: q05 to q95 band",
                    colour=ARM_COLOURS["Q0"],
                    opacity=BAND_OPACITY,
                ),
                c775.Glyph(
                    kind="swatch",
                    label=f"{ARM_NAMES[best]}: q05 to q95 band",
                    colour=ARM_COLOURS[best],
                    opacity=BAND_OPACITY,
                ),
            ]
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=alt.TitleParams(
            text=charts.wrapped(text=f"{title} Origin month: {month:%B %Y}."),
            anchor="start",
            fontSize=13,
        )
    )


def loss_chart(*, title: str) -> alt.TopLevelMixin | None:
    """Figure 5: training and stopping-window loss for one refit and seed per family."""
    rows = []
    marks = []
    for family in ("N0", "NC"):
        refit = paths.REFITS[-1 if paths.SMOKE else 5]
        seed = paths.SEEDS_OF[family][0]
        path = paths.fit_path(family=family, refit=refit, seed=seed).with_suffix(".json")
        if not path.exists():
            continue
        history = json.loads(path.read_text())
        for kind, key in (("training loss", "train"), ("stopping-window loss", "stop")):
            rows += [
                {"epoch": e + 1, "loss": v, "family": family, "kind": kind}
                for e, v in enumerate(history[key])
            ]
        marks.append({"epoch": history["best_epoch"], "family": family})
    if not rows:
        return None
    frame = pl.DataFrame(rows)
    colour = alt.Color(
        "family:N",
        scale=alt.Scale(domain=list(FAMILY_COLOURS), range=list(FAMILY_COLOURS.values())),
        legend=None,
    )
    dash = alt.StrokeDash(
        "kind:N",
        scale=alt.Scale(domain=["training loss", "stopping-window loss"], range=[[1, 0], [4, 3]]),
        legend=None,
    )
    lines = (
        alt.Chart(frame)
        .mark_line(strokeWidth=2, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(values=[1, 5, 10, 15, 20])),
            y=alt.Y("loss:Q", title="Mean negative log-likelihood"),
            color=colour,
            strokeDash=dash,
        )
    )
    stored = (
        alt.Chart(pl.DataFrame(marks))
        .mark_rule(strokeWidth=1, strokeDash=[2, 2], aria=False)
        .encode(x="epoch:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    key = c775.key_row(
        rows=[
            [
                c775.Glyph(kind="line", label="N0 training loss", colour=FAMILY_COLOURS["N0"]),
                c775.Glyph(
                    kind="line",
                    label="N0 stopping window",
                    colour=FAMILY_COLOURS["N0"],
                    dash=(4, 3),
                ),
                c775.Glyph(kind="line", label="NC training loss", colour=FAMILY_COLOURS["NC"]),
                c775.Glyph(
                    kind="line",
                    label="NC stopping window",
                    colour=FAMILY_COLOURS["NC"],
                    dash=(4, 3),
                ),
            ],
            [
                c775.Glyph(
                    kind="vline",
                    label="epoch of the stored network",
                    colour=ocf.BLACK_1,
                    dash=(2, 2),
                )
            ],
        ]
    )
    return alt.vconcat(
        key, alt.layer(lines, stored).properties(width=PLOT_WIDTH, height=220)
    ).properties(
        title=alt.TitleParams(text=charts.wrapped(text=title), anchor="start", fontSize=13)
    )


def tail_chart(*, facts: dict, arms: tuple[str, ...], title: str) -> alt.TopLevelMixin:
    """Figure 6: T on forecast-clear day-ahead rows and the share of observations above q99."""
    rows = []
    for arm in arms:
        absolute = facts["absolute"][arm]
        rows.append(
            {
                "arm": ARM_NAMES[arm],
                "T": absolute["tail_clear"],
                "share": 100.0 * facts["share_gt99"][arm],
            }
        )
    frame = pl.DataFrame(rows)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[ARM_NAMES[a] for a in arms], range=[ARM_COLOURS[a] for a in arms]),
        legend=None,
    )
    panels = []
    for column, label in (
        ("T", "T: upper-tail pinball loss (points of capacity; smaller is better)"),
        ("share", "Share of observations above q99 (%; ideal 1)"),
    ):
        panels.append(
            alt.Chart(frame)
            .mark_point(filled=True, size=90, aria=False)
            .encode(  # ty: ignore[missing-attribute]
                y=alt.Y("arm:N", title=None, sort=[ARM_NAMES[a] for a in arms]),
                x=alt.X(f"{column}:Q", title=label),
                color=colour,
            )
            .properties(width=PLOT_WIDTH, height=150)
        )
    key = c775.key_row(
        rows=[
            [
                c775.Glyph(kind="dot", label=ARM_NAMES[a], colour=ARM_COLOURS[a], size=90)
                for a in arms[:3]
            ],
            [
                c775.Glyph(kind="dot", label=ARM_NAMES[a], colour=ARM_COLOURS[a], size=90)
                for a in arms[3:]
            ],
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=alt.TitleParams(text=charts.wrapped(text=title), anchor="start", fontSize=13)
    )


def main() -> None:
    """Draw and save the figures of one part."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "conf"), default="dev")
    args = parser.parse_args()
    facts_path = paths.SCORE_DIR / args.part / "facts.json"
    if not facts_path.exists():
        facts_path = paths.SCORE_DIR / f"{args.part}_post_hoc" / "facts.json"
    facts = json.loads(facts_path.read_text())
    out = paths.CHART_DIR / args.part
    months = paths.DEV_MONTHS if args.part == "dev" else paths.CONF_MONTHS
    arms = tuple(facts["E_by_month"])
    labels = farm_labels()
    farm = next(i for i, name in labels.items() if name.endswith("A"))
    best = facts.get("verdict_state", {}).get("best_arm") or facts.get("best_arm") or "MC"
    scope = (
        "development origins"
        if args.part == "dev"
        else "confirmatory origins (post hoc: the decision rule scored none)"
    )
    e742_charts.save(
        chart=error_by_month(
            facts=facts,
            arms=arms,
            title=(
                f"Mean error of the median forecast by origin month, {scope}, six solar farms "
                "pooled; positive means the median is too high (points of capacity)."
            ),
        ),
        name=f"fig1_error_by_month_{args.part}",
        folder=out,
    )
    if "age" in facts:
        e742_charts.save(
            chart=error_by_age(
                facts=facts,
                title=(
                    "Mean error of the median by origin month and refit age, family N0 (no "
                    "calendar input) and family NC (calendar input), development origins."
                ),
            ),
            name="fig2_error_by_age",
            folder=out,
        )
    e742_charts.save(
        chart=seven_day_windows(
            months=months,
            best=best,
            farm=farm,
            title=(
                "Day-ahead forecasts for seven days at one solar farm in each month, the control "
                "and arm MC (monthly refits, calendar input; no arm was best) against the "
                "observed power."
            ),
        ),
        name=f"fig3_seven_day_windows_{args.part}",
        folder=out,
    )
    e742_charts.save(
        chart=forecast_examples(
            facts=facts,
            months=months,
            best=best,
            farm=farm,
            title="One day-ahead forecast and one 14-day forecast against what happened.",
        ),
        name=f"fig4_forecast_examples_{args.part}",
        folder=out,
    )
    loss = loss_chart(
        title="Training and stopping-window loss for one refit and one seed of each family."
    )
    if loss is not None:
        e742_charts.save(chart=loss, name="fig5_losses", folder=out)
    e742_charts.save(
        chart=tail_chart(
            facts=facts,
            arms=arms,
            title=f"Upper tail by arm, {scope}: T on forecast-clear day-ahead rows, and above q99.",
        ),
        name=f"fig6_upper_tail_{args.part}",
        folder=out,
    )


if __name__ == "__main__":
    paths.guarded_main(main)
