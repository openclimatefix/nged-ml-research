"""Draw experiment 806's figures from `scores/facts_dev.json`, `facts_confirm.json`, and the arms.

Every number is a mean over the six metered solar farms, in points of the stored effective
capacity. No farm is named and no calendar date is drawn. The example forecasts count days from
the run (the page gives the month in words) and carry a letter that a private random draw assigns.

1. **Loss plot**: training loss (solid) and validation loss on the last 61 days of the training
   pool (dashed) of one fit of each candidate, with the epoch of the stored network marked.
2. **Reliability diagram** over Y: two panels, each with E0, A2, one candidate, and the nominal
   line.
3. **Contrasts**: each candidate's CRPS minus E0's, with its interval (97.5% over Y,
   95% elsewhere), over each block.
4. **Step check**: each arm's step statistics as a ratio to A2's, beside the 1.5 limit.
5. **Example forecasts**: A2's median, the candidate's median and 5% to 95% band, and observed
   power, as two 7-day panels of one run (days 1 to 7 and days 8 to 14).

    .venv/bin/python ml-experiments/00806-*/post/e00806_charts.py [--with-k]
"""

import json
import secrets
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00796_arms as arms796
import e00806_common as paths
import e00806_score as score
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

# `ty` loses the chart type after a `mark_*()` call (upstream bug astral-sh/ty#2520), so every
# `.encode(` and `.properties(` line below that `ty` reports carries the one rule it printed.
OUT: Final[Path] = paths.DOC_DIR
PLOT_WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 120
WITH_K: Final[bool] = "--with-k" in sys.argv
"""Draw the November 2026 block only after `facts_confirm.json` exists."""
SOLID: Final[list[int]] = [1, 0]
DASHED: Final[list[int]] = [5, 4]
REFERENCE_COLOUR: Final[str] = "#333333"
ARM_NAMES: Final[dict[str, str]] = {
    "E0": "E0: trained and fed on ENS",
    "A2": "A2: trained on CAMS and ERA5, fed ENS",
    "Cmed": "Cmed: calibration network, median kept",
    "Call": "Call: calibration network, median and bands",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "E0": ocf.DATA_BLUE,
    "A2": ocf.BRAND_ORANGE,
    "Cmed": ocf.DATA_GREEN,
    "Call": ocf.DATA_PURPLE,
}
LOSS_MONTH: Final[date] = date(2026, 3, 1)
LOSS_SEED: Final[int] = 0
EXAMPLE_MONTH: Final[date] = date(2025, 10, 1)
MIN_DAYLIGHT_ROWS: Final[int] = 150
MAX_DRAWS: Final[int] = 200
BAND_OPACITY: Final[float] = 0.25
NOMINAL: Final[str] = "Nominal level"
FARM_LETTERS: Final[str] = "PQRSTU"
"""Letters for the example farm, none of them one of the repository's site labels A to F."""
BLOCK_LABELS: Final[dict[str, str]] = {
    "Y": "Y (97.5% interval)",
    "Y10": "Y10 (95% interval)",
    "D": "D (95% interval)",
    "K": "K (95% interval)",
}


def bold(title: str) -> alt.TitleParams:
    """Return a bold panel title."""
    return alt.TitleParams(title, fontWeight="bold", anchor="start")


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write the chart as SVG next to the write-up and optimise it with svgo."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def legend(*, title: str) -> alt.Legend:
    """Return the one legend every line chart shares."""
    return alt.Legend(
        title=title, orient="top", titleLimit=500, labelLimit=420, columns=2, symbolStrokeWidth=2
    )


def colour_and_dash(
    *, title: str, names: list[str], colours: list[str], dashes: list[list[int]]
) -> dict[str, Any]:
    """Return colour and dash encodings of the field `series`, merged into one legend."""
    scale_colour = alt.Scale(domain=names, range=colours)
    scale_dash = alt.Scale(domain=names, range=dashes)
    return {
        "color": alt.Color("series:N", scale=scale_colour, legend=legend(title=title)),
        "strokeDash": alt.StrokeDash("series:N", scale=scale_dash, legend=legend(title=title)),
    }


def figure_losses() -> alt.TopLevelMixin:
    """Draw the training and validation loss of one fit per candidate, with the stored epoch."""
    panels = []
    for arm in paths.CANDIDATES:
        path = paths.LOSS_DIR / arm / f"refit={LOSS_MONTH:%Y-%m-01}_seed={LOSS_SEED}.json"
        history = json.loads(path.read_text())
        training, validation = "Training loss", "Validation loss"
        stored = "Epoch of the stored network"
        rows = [
            {"series": training, "epoch": i + 1, "loss": v} for i, v in enumerate(history["train"])
        ] + [
            {"series": validation, "epoch": i + 1, "loss": v} for i, v in enumerate(history["stop"])
        ]
        best = history["best_epoch"] + 1
        point = pl.DataFrame(
            {"series": [stored], "epoch": [best], "loss": [history["stop"][history["best_epoch"]]]}
        )
        names = [training, validation]
        colour = ARM_COLOURS[arm]
        line = (
            alt.Chart(pl.DataFrame(rows))
            .mark_line(aria=False, strokeWidth=1.6)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("loss:Q", title="Pinball loss (fraction of capacity)"),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=names, range=[colour, colour]),
                    legend=legend(title="Line"),
                ),
                strokeDash=alt.StrokeDash(
                    "series:N",
                    scale=alt.Scale(domain=names, range=[SOLID, DASHED]),
                    legend=legend(title="Line"),
                ),
            )
        )
        dot = (
            alt.Chart(point)
            .mark_point(aria=False, filled=True, size=90)
            .encode(  # ty: ignore[missing-attribute]
                x="epoch:Q",
                y="loss:Q",
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=[stored], range=[REFERENCE_COLOUR]),
                    legend=alt.Legend(
                        title="Dot",
                        orient="top",
                        symbolType="circle",
                        symbolSize=90,
                        labelLimit=400,
                    ),
                ),
            )
        )
        panels.append(
            alt.layer(line, dot)
            .resolve_scale(color="independent")
            .properties(  # ty: ignore[missing-attribute]
                width=PLOT_WIDTH, height=190, title=bold(ARM_NAMES[arm])
            )
        )
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Training and validation loss of one calibration-network fit per candidate",
                subtitle=[
                    "Solid: training loss. Dashed: validation loss on the last 61 days of the",
                    "training pool. One fold (March 2026) and one seed (the first).",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def level(q: str) -> float:
    """Return a quantile name's level in percent."""
    return float(q[1:])


def figure_reliability(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the share of observations below each quantile, over Y, in one panel per candidate."""
    panels = []
    for candidate in paths.CANDIDATES:
        shown = ("E0", "A2", candidate)
        names = [ARM_NAMES[a] for a in shown] + [NOMINAL]
        rows = [
            {"series": ARM_NAMES[arm], "level": level(q), "share": share}
            for arm in shown
            for q, share in facts["reliability_Y"][arm].items()
        ] + [{"series": NOMINAL, "level": level(q), "share": level(q)} for q in paths.QUANTILES]
        encode = colour_and_dash(
            title="Line: share of observations below the quantile",
            names=names,
            colours=[ARM_COLOURS[a] for a in shown] + [REFERENCE_COLOUR],
            dashes=[SOLID, SOLID, SOLID, DASHED],
        )
        panels.append(
            alt.Chart(pl.DataFrame(rows))
            .mark_line(aria=False, point=True)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "level:Q",
                    title="Quantile level (%)",
                    axis=alt.Axis(values=[1, 25, 50, 75, 99]),
                ),
                y=alt.Y("share:Q", title="Observations below the quantile (%)"),
                **encode,
            )
            .properties(  # ty: ignore[missing-attribute]
                width=PLOT_WIDTH, height=220, title=bold(ARM_NAMES[candidate])
            )
        )
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return]
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(  # ty: ignore[missing-attribute]
            title=alt.TitleParams(
                "Reliability over the 14 origin months",
                subtitle=[
                    "Daylight half-hours, six farms. A reliable forecast follows the dashed line;",
                    "a line above it means the quantile is set too low.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def figure_contrasts(*, dev: dict[str, Any], confirm: dict[str, Any] | None) -> alt.TopLevelMixin:
    """Draw each candidate's CRPS minus E0's by block, with intervals and the margin."""
    rows = []
    for arm in paths.CANDIDATES:
        for name in ("Y", "Y10", "D", "K"):
            source = confirm if name == "K" and confirm is not None else dev
            entry = source["H"][arm].get(name) if name != "K" or confirm is not None else None
            if not entry:
                continue
            rows.append(
                {
                    "arm": ARM_NAMES[arm],
                    "block": BLOCK_LABELS[name],
                    "point": entry["point"],
                    "low": entry["interval"][0],
                    "high": entry["interval"][1],
                }
            )
    data = pl.DataFrame(rows)
    domain = [ARM_NAMES[a] for a in paths.CANDIDATES]
    colours = [ARM_COLOURS[a] for a in paths.CANDIDATES]
    scale = alt.Scale(domain=domain, range=colours)
    zero = pl.DataFrame({"series": ["Same CRPS as E0"], "x": [0.0]})
    margin = pl.DataFrame({"series": ["Margin: 0.10 worse than E0"], "x": [paths.MARGIN_POINTS]})
    rule_names = ["Same CRPS as E0", "Margin: 0.10 worse than E0"]
    rule_scale = alt.Scale(domain=rule_names, range=[REFERENCE_COLOUR, REFERENCE_COLOUR])
    dash_scale = alt.Scale(domain=rule_names, range=[SOLID, DASHED])
    rules = alt.layer(
        *[
            alt.Chart(frame)
            .mark_rule(aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x="x:Q",
                color=alt.Color("series:N", scale=rule_scale, legend=legend(title="Rule")),
                strokeDash=alt.StrokeDash(
                    "series:N", scale=dash_scale, legend=legend(title="Rule")
                ),
            )
            for frame in (zero, margin)
        ]
    )
    bars = (
        alt.Chart(data)
        .mark_rule(aria=False, strokeWidth=2)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y(
                "block:N",
                sort=list(BLOCK_LABELS.values()),
                title="Block of origin months (interval level)",
            ),
            x=alt.X(
                "low:Q",
                title="CRPS minus E0's (points of capacity; smaller is better)",
                axis=alt.Axis(values=[-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]),
            ),
            x2="high:Q",
            color=alt.Color(
                "arm:N",
                scale=scale,
                legend=legend(title="Dot: estimate. Bar: interval (level in the row label)"),
            ),
            yOffset="arm:N",
        )
    )
    dots = (
        alt.Chart(data)
        .mark_point(aria=False, filled=True, size=70)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("block:N", sort=list(BLOCK_LABELS.values())),
            x="point:Q",
            color=alt.Color("arm:N", scale=scale, legend=None),
            yOffset="arm:N",
        )
    )
    return (
        alt.layer(rules, bars, dots)  # ty: ignore[invalid-explicit-return]
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(  # ty: ignore[missing-attribute]
            width=PLOT_WIDTH,
            height=200,
            title=alt.TitleParams(
                "Each candidate's CRPS compared with E0's",
                subtitle=[
                    "Y: 14 months. Y10: the ten months other than the four autumn months.",
                    "D: the four autumn months. K: November 2026, scored once.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def figure_steps(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw each arm's step statistics as a ratio to A2's, in two panels, beside the 1.5 limit."""
    arms = [a for a in ("A2", "A2S", "E0", *paths.ARMS) if a in facts["step"]]
    dot_name, limit_name = "An arm's ratio to A2's value", "Limit: 1.5 times A2's value"
    panels = []
    for title, key in (
        ("99th percentile of the width change between adjacent half-hours", "p99_ratio_to_A2"),
        ("Width change at the 24-hour steps of the lead", "edge_ratio_to_A2"),
    ):
        data = pl.DataFrame(
            {
                "arm": arms,
                "series": [dot_name] * len(arms),
                "ratio": [facts["step"][arm][key] for arm in arms],
            }
        )
        limit = pl.DataFrame({"series": [limit_name], "x": [paths.STEP_EDGE_RATIO_MAX]})
        dots = (
            alt.Chart(data)
            .mark_point(aria=False, filled=True, size=70)
            .encode(  # ty: ignore[missing-attribute]
                y=alt.Y("arm:N", sort=arms, title=None),
                x=alt.X("ratio:Q", title="Ratio to A2's value (1 is A2; smaller is smoother)"),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=[dot_name], range=[ocf.DATA_BLUE]),
                    legend=alt.Legend(
                        title="Dot",
                        orient="top",
                        symbolType="circle",
                        symbolSize=70,
                        labelLimit=400,
                    ),
                ),
            )
        )
        rule = (
            alt.Chart(limit)
            .mark_rule(aria=False, strokeDash=DASHED, color=REFERENCE_COLOUR)
            .encode(  # ty: ignore[missing-attribute]
                x="x:Q",
                strokeDash=alt.StrokeDash(
                    "series:N",
                    scale=alt.Scale(domain=[limit_name], range=[DASHED]),
                    legend=alt.Legend(
                        title="Rule", orient="top", symbolStrokeWidth=2, labelLimit=400
                    ),
                ),
            )
        )
        panels.append(
            alt.layer(rule, dots)
            .resolve_scale(color="independent", strokeDash="independent")
            .properties(  # ty: ignore[missing-attribute]
                width=PLOT_WIDTH, height=200, title=bold(title)
            )
        )
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-argument-type, invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Smoothness of the band width between adjacent half-hours",
                subtitle=["Daylight half-hours, six farms, months of Y."],
            )
        )
        .configure_view(stroke=None)
    )


def example_run() -> tuple[pl.DataFrame, str]:
    """Return one random run at one random farm for A2 and the candidates, and the farm's letter.

    The run, the farm, and the letter are drawn without a seed, and are neither printed nor
    stored, so the page cannot be traced to a metered farm.
    """
    source = score.build_source(months=[EXAMPLE_MONTH])
    refit = score.month_refit(month=EXAMPLE_MONTH)
    base = source.tables["A2"][refit]
    farms = sorted(base["time_series_id"].unique().to_list())
    runs = sorted(base["init_time"].unique().to_list())
    letters = list(FARM_LETTERS)
    for _ in range(MAX_DRAWS):
        farm, init = secrets.choice(farms), secrets.choice(runs)
        parts = []
        for arm in ("A2", *paths.CANDIDATES):
            run = source.tables[arm][refit].filter(
                (pl.col("time_series_id") == farm) & (pl.col("init_time") == init)
            )
            day = arms796.daylight_rows(tables=[run])
            parts.append(day.with_columns(arm=pl.lit(arm)))
        if min(p.height for p in parts) >= MIN_DAYLIGHT_ROWS:
            frame = (
                pl.concat(parts)
                .with_columns(
                    day=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 1440.0
                )
                .drop("time", "init_time", "time_series_id")
            )
            return frame, secrets.choice(letters)
    msg = "no example run with observed power found"
    raise RuntimeError(msg)


def example_panel(
    *, data: pl.DataFrame, candidate: str, days: tuple[int, int]
) -> alt.TopLevelMixin:
    """Draw A2's median, the candidate's median and band, and observed power for 7 days."""
    first, last = days
    observed, a2_name = "Observed power", "A2 median"
    cand_name = f"{candidate} median"
    band_name = f"{candidate} 5% to 95% band"
    window = data.filter((pl.col("day") >= first - 0.5) & (pl.col("day") < last + 0.5))
    scale = 100.0 / pl.col("cap_mw")
    lines = pl.concat(
        [
            window.filter(pl.col("arm") == "A2").select(
                "day",
                series=pl.lit(observed),
                value=pl.col("y").cast(pl.Float64),
                group=pl.col("day").floor(),
            ),
            window.filter(pl.col("arm") == "A2").select(
                "day",
                series=pl.lit(a2_name),
                value=scale * pl.col("q50"),
                group=pl.col("day").floor(),
            ),
            window.filter(pl.col("arm") == candidate).select(
                "day",
                series=pl.lit(cand_name),
                value=scale * pl.col("q50"),
                group=pl.col("day").floor(),
            ),
        ]
    )
    band = window.filter(pl.col("arm") == candidate).select(
        "day",
        low=scale * pl.col("q05"),
        high=scale * pl.col("q95"),
        group=pl.col("day").floor(),
        series=pl.lit(band_name),
    )
    names = [observed, a2_name, cand_name]
    colours = [REFERENCE_COLOUR, ARM_COLOURS["A2"], ARM_COLOURS[candidate]]
    x = alt.X(
        "day:Q",
        title="Day after the run",
        scale=alt.Scale(domain=[first - 0.5, last + 0.5]),
        axis=alt.Axis(values=list(range(first, last + 1))),
    )
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=names, range=colours),
        legend=alt.Legend(
            title="Mark",
            orient="top",
            titleLimit=500,
            labelLimit=420,
            columns=2,
            symbolStrokeWidth=2,
        ),
    )
    band_colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=[band_name], range=[ARM_COLOURS[candidate]]),
        legend=alt.Legend(
            title="Shade",
            orient="top",
            symbolType="square",
            symbolOpacity=BAND_OPACITY,
            symbolSize=140,
        ),
    )
    shade = (
        alt.Chart(band)
        .mark_area(aria=False, opacity=BAND_OPACITY, clip=True)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y("low:Q", title="Power (% of capacity)"),
            y2="high:Q",
            detail="group:N",
            color=band_colour,
        )
    )
    drawn = (
        alt.Chart(lines)
        .mark_line(aria=False, strokeWidth=1.4, clip=True)
        .encode(  # ty: ignore[missing-attribute]
            x=x, y=alt.Y("value:Q"), detail="group:N", color=colour
        )
    )
    return (
        alt.layer(shade, drawn)  # ty: ignore[invalid-explicit-return]
        .resolve_scale(color="independent")
        .properties(  # ty: ignore[missing-attribute]
            width=PLOT_WIDTH,
            height=180,
            title=bold(f"{candidate}: days {first} to {last} after the run"),
        )
    )


def figure_examples() -> alt.TopLevelMixin:
    """Draw one run's days 1 to 7 and days 8 to 14 for Cmed and for Call."""
    data, letter = example_run()
    panels = [
        example_panel(data=data, candidate=candidate, days=days)
        for candidate in paths.CANDIDATES
        for days in ((1, 7), (8, 14))
    ]
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-argument-type, invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                f"Example forecasts at farm {letter}, from one October 2025 run",
                subtitle=[
                    "Daylight half-hours only. The panels show days 1 to 7 and days 8 to 14 after",
                    "the run, for Cmed (top two) and Call (bottom two).",
                    "Cmed's median is A2's, so one line hides the other.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Draw and save the figures; `--with-k` adds November 2026 (after the confirmatory score)."""
    confirm_path = paths.SCORE_DIR / "facts_confirm.json"
    if WITH_K and not confirm_path.exists():
        msg = "--with-k needs facts_confirm.json"
        raise SystemExit(msg)
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    confirm = json.loads(confirm_path.read_text()) if WITH_K else None
    save(chart=figure_losses(), name="loss-curves")
    save(chart=figure_reliability(facts=dev), name="reliability")
    save(chart=figure_contrasts(dev=dev, confirm=confirm), name="contrasts")
    save(chart=figure_steps(facts=dev), name="step-check")
    save(chart=figure_examples(), name="example-forecasts")


if __name__ == "__main__":
    main()
