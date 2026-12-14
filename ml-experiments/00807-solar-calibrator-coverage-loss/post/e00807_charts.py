"""Draw experiment 807's figures from the stored facts files, loss histories, and fitted tables.

Every number is a mean over the six metered solar farms, in points of the stored effective
capacity unless a label says otherwise. No farm is named and no calendar date is drawn on a
generator's time series: the example forecast counts hours after the forecast origin and carries
the label "Farm 1", which does not rank any real farm (a private random draw picks the farm and
the run, and neither is printed or stored).

1. **Coverage and CRPS by arm** (`inside90-and-crps.svg`): inside90 over Y with the 90% ideal and
   the 87% to 93% window, and CRPS minus C-med's with 99.4% intervals and the margin.
2. **Coverage by origin month** (`inside90-by-month.svg`): four arms.
3. **Loss curves** (`loss-curves.svg`): training (solid) and validation (dashed) loss of one fold
   and one seed of C-med, V-cov, and V-clean, with the stored epoch marked.
4. **Example forecasts** (`example-forecasts.svg`): C-med's and V-clean's 5% to 95% bands against
   observed power, for hours 0 to 168 and 168 to 336 after the forecast origin.
5. **By sun elevation** (`by-elevation-band.svg`): inside90 and CRPS by sun-elevation band.
6. **Cloud** (`cloud-placebo.svg`): real minus placebo CRPS and inside90 over Tc.

    DATA_PATH_INTERNAL=the-data-folder .venv/bin/python ml-experiments/00807-*/post/e00807_charts.py
"""

import json
import secrets
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00807_common as paths
import e00807_rows as rows_module
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

# `ty` loses the chart type after a `mark_*()` call (upstream bug astral-sh/ty#2520), so every
# `.encode(` and `.properties(` line below that `ty` reports carries the one rule it printed.
OUT: Final[Path] = paths.DOC_DIR
PLOT_WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 150
SOLID: Final[list[int]] = [1, 0]
DASHED: Final[list[int]] = [5, 4]
DOTTED: Final[list[int]] = [1, 3]
REFERENCE_COLOUR: Final[str] = "#333333"
BAND_OPACITY: Final[float] = 0.25
ARM_NAMES: Final[dict[str, str]] = {
    "Cmed": "C-med",
    "Vcov": "V-cov",
    "Vrecent": "V-recent",
    "Vclean": "V-clean",
    "Vtrail": "V-trail",
    "Vtcc": "V-tcc",
    "VcovTcc": "V-cov-tcc",
    "E0": "E0",
    "A2S": "A2S",
    "A2": "A2",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "Cmed": ocf.DATA_BLUE,
    "Vcov": ocf.DATA_PURPLE,
    "Vclean": ocf.BRAND_ORANGE,
    "Vtrail": ocf.DATA_GREEN,
    "A2S": ocf.DATA_SKY,
    "Vtcc": ocf.DATA_PURPLE,
    "VcovTcc": ocf.DATA_GREEN,
}
FIG1_ARMS: Final[tuple[str, ...]] = (
    "Cmed",
    "Vcov",
    "Vrecent",
    "Vclean",
    "Vtrail",
    "Vtcc",
    "VcovTcc",
    "E0",
    "A2S",
    "A2",
)
REFERENCE_ARMS: Final[tuple[str, ...]] = ("E0", "A2S", "A2")
CANDIDATE_GROUP: Final[str] = "This experiment's calibrator arms"
REFERENCE_GROUP: Final[str] = "Earlier models (stored tables)"
LOSS_MONTH: Final[str] = "2026-03"
LOSS_SEED: Final[int] = 0
LOSS_ARMS: Final[tuple[str, ...]] = ("Cmed", "Vcov", "Vclean")
LINE_ARMS_MONTH: Final[tuple[str, ...]] = ("Cmed", "Vcov", "Vclean", "Vtrail")
LINE_ARMS_BAND: Final[tuple[str, ...]] = ("Cmed", "Vclean", "Vtrail", "A2S")
BAND_ORDER: Final[tuple[str, ...]] = tuple(paths.BAND_LABELS)
EXAMPLE_MONTH: Final[datetime] = datetime(2025, 10, 1, tzinfo=UTC)
EXAMPLE_ARMS: Final[tuple[str, ...]] = ("Cmed", "Vclean")
MIN_EXAMPLE_ROWS: Final[int] = 260
MAX_DRAWS: Final[int] = 400
HOURS_PER_PANEL: Final[int] = 168
OBSERVED_NAME: Final[str] = "Observed power"
MEDIAN_NAME: Final[str] = "Median forecast (the same for both arms)"


def bold(title: str) -> alt.TitleParams:
    """Return a bold panel title."""
    return alt.TitleParams(title, fontWeight="bold", anchor="start", fontSize=14, offset=4)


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


def key(*, title: str, symbol: str = "circle", size: int = 90, dash: bool = False) -> alt.Legend:
    """Return a legend placed above the plot, with a glyph that looks like the mark."""
    return alt.Legend(
        title=title,
        orient="top",
        titleLimit=520,
        labelLimit=460,
        symbolType=symbol,
        symbolSize=size,
        symbolStrokeWidth=2,
        symbolOpacity=BAND_OPACITY if symbol == "square" else 1.0,
        columns=1 if not dash else 2,
    )


def single(*, name: str, colour: str, title: str, symbol: str = "circle") -> alt.Color:
    """Return a colour encoding of the constant field `series` with one legend entry."""
    return alt.Color(
        "series:N",
        scale=alt.Scale(domain=[name], range=[colour]),
        legend=key(title=title, symbol=symbol),
    )


def rule_encoding(*, name: str, dash: list[int], title: str) -> dict[str, Any]:
    """Return colour and dash encodings that give a reference rule its own legend entry."""
    return {
        "color": alt.Color(
            "series:N",
            scale=alt.Scale(domain=[name], range=[REFERENCE_COLOUR]),
            legend=alt.Legend(
                title=title, orient="top", symbolStrokeWidth=2, labelLimit=460, titleLimit=520
            ),
        ),
        "strokeDash": alt.StrokeDash(
            "series:N",
            scale=alt.Scale(domain=[name], range=[dash]),
            legend=alt.Legend(
                title=title, orient="top", symbolStrokeWidth=2, labelLimit=460, titleLimit=520
            ),
        ),
    }


def point_of(entry: dict[str, Any]) -> float:
    """Return the point estimate of a facts entry."""
    return float(entry["point"])


# ---------------------------------------------------------------------------------------------
# Figure 1.
# ---------------------------------------------------------------------------------------------


def group_of(arm: str) -> str:
    """Return the legend group of an arm."""
    return REFERENCE_GROUP if arm in REFERENCE_ARMS else CANDIDATE_GROUP


def group_colour() -> alt.Color:
    """Return the colour encoding that separates this experiment's arms from earlier models."""
    return alt.Color(
        "group:N",
        scale=alt.Scale(
            domain=[CANDIDATE_GROUP, REFERENCE_GROUP], range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]
        ),
        legend=key(title="Dot: one arm's estimate over Y"),
    )


def figure_arms(*, confirm: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw inside90 by arm, and CRPS minus C-med's with 99.4% intervals and the margin."""
    table = confirm["arm_table"]
    cmed_crps = point_of(table["Cmed"]["Y"]["CRPS"])
    labels = [ARM_NAMES[a] for a in FIG1_ARMS]
    contrasts = confirm["contrasts"]
    inside_rows = []
    crps_rows = []
    for arm in FIG1_ARMS:
        y = table[arm]["Y"]
        inside_rows.append(
            {"arm": ARM_NAMES[arm], "group": group_of(arm), "inside90": point_of(y["inside90"])}
        )
        row: dict[str, Any] = {
            "arm": ARM_NAMES[arm],
            "group": group_of(arm),
            "diff": point_of(y["CRPS"]) - cmed_crps,
            "low": None,
            "high": None,
        }
        entry = contrasts.get(arm, {}).get("crps_vs_Cmed")
        if entry is not None and arm != "Vcov":
            row["diff"], row["low"], row["high"] = (
                entry["point"],
                entry["interval"][0],
                entry["interval"][1],
            )
        crps_rows.append(row)
    window = pl.DataFrame(
        {
            "series": ["87% to 93% window"],
            "low": [paths.INSIDE90_TIGHT[0]],
            "high": [paths.INSIDE90_TIGHT[1]],
        }
    )
    ideal = pl.DataFrame({"series": ["90% (the nominal level)"], "x": [90.0]})
    y_axis = alt.Y("arm:N", sort=labels, title=None)
    shade = (
        alt.Chart(window)
        .mark_rect(aria=False, opacity=BAND_OPACITY)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("low:Q"),
            x2="high:Q",
            color=single(
                name="87% to 93% window",
                colour=ocf.DATA_GREEN,
                title="Shade: the pre-registered window",
                symbol="square",
            ),
        )
    )
    rule = (
        alt.Chart(ideal)
        .mark_rule(aria=False, strokeWidth=1.5)
        .encode(  # ty: ignore[missing-attribute]
            x="x:Q", **rule_encoding(name="90% (the nominal level)", dash=DASHED, title="Rule")
        )
    )
    dots = (
        alt.Chart(pl.DataFrame(inside_rows))
        .mark_point(aria=False, filled=True, size=90)
        .encode(  # ty: ignore[missing-attribute]
            y=y_axis,
            x=alt.X(
                "inside90:Q",
                title="Share of observations inside the 5% to 95% band (%; 90 is ideal)",
                scale=alt.Scale(domain=[70, 100]),
            ),
            color=group_colour(),
        )
    )
    panel_a = (
        alt.layer(shade, rule, dots)
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(  # ty: ignore[missing-attribute]
            width=PLOT_WIDTH, height=230, title=bold("Coverage of the 5% to 95% band over Y")
        )
    )
    margin = paths.MARGIN_SHARE * cmed_crps
    zero = pl.DataFrame({"series": ["Same CRPS as C-med"], "x": [0.0]})
    margin_frame = pl.DataFrame({"series": ["Margin: 0.7% of C-med's CRPS"], "x": [margin]})
    zero_rule = (
        alt.Chart(zero)
        .mark_rule(aria=False, strokeWidth=1.5)
        .encode(  # ty: ignore[missing-attribute]
            x="x:Q", **rule_encoding(name="Same CRPS as C-med", dash=SOLID, title="Rule 1")
        )
    )
    margin_rule = (
        alt.Chart(margin_frame)
        .mark_rule(aria=False, strokeWidth=1.5)
        .encode(  # ty: ignore[missing-attribute]
            x="x:Q",
            **rule_encoding(name="Margin: 0.7% of C-med's CRPS", dash=DOTTED, title="Rule 2"),
        )
    )
    crps_data = pl.DataFrame(crps_rows, infer_schema_length=None)
    bars = (
        alt.Chart(crps_data.drop_nulls("low"))
        .mark_rule(aria=False, strokeWidth=2.5)
        .encode(  # ty: ignore[missing-attribute]
            y=y_axis,
            x=alt.X("low:Q"),
            x2="high:Q",
            color=single(
                name="99.4% interval of the contrast (bar; this experiment's arms with a bar only)",
                colour=ocf.DATA_DEEP_TEAL,
                title="Bar",
                symbol="stroke",
            ),
        )
    )
    crps_dots = (
        alt.Chart(crps_data)
        .mark_point(aria=False, filled=True, size=90)
        .encode(  # ty: ignore[missing-attribute]
            y=y_axis,
            x=alt.X(
                "diff:Q",
                title="CRPS minus C-med's (points of capacity; smaller is better)",
            ),
            color=group_colour(),
        )
    )
    panel_b = (
        alt.layer(zero_rule, margin_rule, bars, crps_dots)
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(  # ty: ignore[missing-attribute]
            width=PLOT_WIDTH, height=230, title=bold("CRPS compared with C-med's, over Y")
        )
    )
    return (
        alt.vconcat(panel_a, panel_b, spacing=36)  # ty: ignore[invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Coverage and CRPS of the calibrator arms and the earlier models",
                subtitle=[
                    "Y: 14 origin months, daylight half-hours, six farms. V-cov's bar is over",
                    "the 8 months of YZ; arms without a bar have no interval in the facts files.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


# ---------------------------------------------------------------------------------------------
# Figure 2 and 5: lines of a few arms.
# ---------------------------------------------------------------------------------------------


def arm_lines(*, arms: tuple[str, ...], title: str) -> alt.Color:
    """Return the colour encoding of one line per arm."""
    return alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[ARM_NAMES[a] for a in arms], range=[ARM_COLOURS[a] for a in arms]),
        legend=alt.Legend(
            title=title,
            orient="top",
            columns=4,
            symbolStrokeWidth=3,
            symbolType="stroke",
            labelLimit=300,
        ),
    )


MONTH_Y_SCALE: Final = alt.Scale(domain=[78, 100])


def figure_months(*, confirm: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw inside90 by origin month for four arms."""
    rows = [
        {"arm": ARM_NAMES[a], "month": m, "inside90": v["inside90"]}
        for a in LINE_ARMS_MONTH
        for m, v in confirm["by_month"][a].items()
    ]
    months = list(confirm["by_month"]["Cmed"])
    window = pl.DataFrame(
        {
            "series": ["87% to 93% window"],
            "low": [paths.INSIDE90_TIGHT[0]],
            "high": [paths.INSIDE90_TIGHT[1]],
        }
    )
    ideal = pl.DataFrame({"series": ["90% (the nominal level)"], "y": [90.0]})
    shade = (
        alt.Chart(window)
        .mark_rect(aria=False, opacity=BAND_OPACITY)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("low:Q", scale=MONTH_Y_SCALE, title="Inside the 5% to 95% band (%)"),
            y2="high:Q",
            color=single(
                name="87% to 93% window",
                colour=ocf.DATA_GREEN,
                title="Shade: the pre-registered window",
                symbol="square",
            ),
        )
    )
    rule = (
        alt.Chart(ideal)
        .mark_rule(aria=False, strokeWidth=1.5)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("y:Q", scale=MONTH_Y_SCALE),
            **rule_encoding(name="90% (the nominal level)", dash=DASHED, title="Rule"),
        )
    )
    lines = (
        alt.Chart(pl.DataFrame(rows))
        .mark_line(aria=False, strokeWidth=2, point=True)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("month:N", sort=months, title="Origin month", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y(
                "inside90:Q",
                title="Inside the 5% to 95% band (%)",
                scale=MONTH_Y_SCALE,
            ),
            color=arm_lines(arms=LINE_ARMS_MONTH, title="Line: arm"),
        )
    )
    return (
        alt.layer(shade, rule, lines)
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(  # ty: ignore[missing-attribute]
            width=PLOT_WIDTH,
            height=260,
            title=alt.TitleParams(
                "Coverage of the 5% to 95% band by origin month",
                subtitle=[
                    "Daylight half-hours, six farms; the last month (2026-11) is the confirmatory",
                    "block. 90 is the ideal share.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def figure_bands(*, dev: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw inside90 and CRPS by sun-elevation band for four arms."""
    panels = []
    for stat, title, y_title in (
        ("inside90", "Coverage by sun elevation", "Inside the 5% to 95% band (%; 90 is ideal)"),
        ("CRPS", "CRPS by sun elevation", "CRPS (points of capacity; smaller is better)"),
    ):
        rows = [
            {"arm": ARM_NAMES[a], "band": b, "value": dev["by_elevation_band"][a][b][stat]}
            for a in LINE_ARMS_BAND
            for b in BAND_ORDER
        ]
        layers = []
        if stat == "inside90":
            ideal = pl.DataFrame({"series": ["90% (the nominal level)"], "y": [90.0]})
            layers.append(
                alt.Chart(ideal)
                .mark_rule(aria=False, strokeWidth=1.5)
                .encode(  # ty: ignore[missing-attribute]
                    y="y:Q",
                    **rule_encoding(name="90% (the nominal level)", dash=DASHED, title="Rule"),
                )
            )
        layers.append(
            alt.Chart(pl.DataFrame(rows))
            .mark_line(aria=False, strokeWidth=2, point=True)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "band:N",
                    sort=list(BAND_ORDER),
                    title="Sun elevation (degrees above the horizon)",
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y("value:Q", title=y_title),
                color=arm_lines(arms=LINE_ARMS_BAND, title="Line: arm"),
            )
        )
        panels.append(
            alt.layer(*layers)
            .resolve_scale(color="independent", strokeDash="independent")
            .properties(  # ty: ignore[missing-attribute]
                width=PLOT_WIDTH, height=200, title=bold(title)
            )
        )
    return (
        alt.vconcat(*panels, spacing=36)  # ty: ignore[invalid-argument-type, invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Coverage and CRPS by sun elevation",
                subtitle=["All half-hours with the sun above the horizon, over Y, six farms."],
            )
        )
        .configure_view(stroke=None)
    )


# ---------------------------------------------------------------------------------------------
# Figure 3.
# ---------------------------------------------------------------------------------------------


def figure_losses() -> alt.TopLevelMixin:
    """Draw the training and validation loss of one fold and seed of three arms."""
    panels = []
    training, validation, stored = "Training loss", "Validation loss", "Epoch of the stored network"
    for arm in LOSS_ARMS:
        path = paths.LOSS_DIR / arm / f"refit={LOSS_MONTH}-01_seed={LOSS_SEED}.json"
        history = json.loads(path.read_text())
        rows = [
            {"series": training, "epoch": i + 1, "loss": v} for i, v in enumerate(history["train"])
        ] + [
            {"series": validation, "epoch": i + 1, "loss": v} for i, v in enumerate(history["stop"])
        ]
        best = history["best_epoch"]
        point = pl.DataFrame(
            {"series": [stored], "epoch": [best + 1], "loss": [history["stop"][best]]}
        )
        colour = ARM_COLOURS[arm]
        names = [training, validation]
        line = (
            alt.Chart(pl.DataFrame(rows))
            .mark_line(aria=False, strokeWidth=1.8)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y(
                    "loss:Q", title="Loss (the arm's own objective)", scale=alt.Scale(zero=False)
                ),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=names, range=[colour, colour]),
                    legend=alt.Legend(
                        title="Line", orient="top", symbolStrokeWidth=2, labelLimit=460
                    ),
                ),
                strokeDash=alt.StrokeDash(
                    "series:N",
                    scale=alt.Scale(domain=names, range=[SOLID, DASHED]),
                    legend=alt.Legend(
                        title="Line", orient="top", symbolStrokeWidth=2, labelLimit=460
                    ),
                ),
            )
        )
        dot = (
            alt.Chart(point)
            .mark_point(aria=False, filled=True, size=110)
            .encode(  # ty: ignore[missing-attribute]
                x="epoch:Q",
                y="loss:Q",
                color=single(name=stored, colour=REFERENCE_COLOUR, title="Dot"),
            )
        )
        panels.append(
            alt.layer(line, dot)
            .resolve_scale(color="independent", strokeDash="independent")
            .properties(  # ty: ignore[missing-attribute]
                width=PLOT_WIDTH, height=170, title=bold(ARM_NAMES[arm])
            )
        )
    return (
        alt.vconcat(*panels, spacing=36)  # ty: ignore[invalid-argument-type, invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Training and validation loss of one fit per arm",
                subtitle=[
                    "Solid: training loss. Dashed: validation loss on held-out weeks (the last",
                    "61 days of the training pool). Fold 2026-03, first seed; each arm's own loss.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


# ---------------------------------------------------------------------------------------------
# Figure 4.
# ---------------------------------------------------------------------------------------------


def example_data() -> pl.DataFrame:
    """Return one random run at one random farm, with both arms' bands and observed power.

    The farm and the run are drawn without a seed and are neither printed nor stored. The frame
    holds hours after the forecast origin, power as a share of the farm's capacity, and no date.
    """
    sites = rows_module.all_sites()
    month = EXAMPLE_MONTH.date()
    rows = rows_module.scored_rows(refits=[EXAMPLE_MONTH], sites=sites)
    for arm in EXAMPLE_ARMS:
        table = pl.read_parquet(paths.arm_path(arm=arm, month=month)).select(
            *paths.KEYS,
            pl.col("q05").alias(f"{arm}_q05"),
            pl.col("q50").alias(f"{arm}_q50"),
            pl.col("q95").alias(f"{arm}_q95"),
        )
        rows = rows.join(
            table.with_columns(pl.col("time_series_id").cast(pl.Int8)),
            on=paths.KEYS,
            how="inner",
            validate="1:1",
        )
    farms = sorted(rows["time_series_id"].unique().to_list())
    runs = sorted(rows["init_time"].unique().to_list())
    for _ in range(MAX_DRAWS):
        farm, init = secrets.choice(farms), secrets.choice(runs)
        run = rows.filter((pl.col("time_series_id") == farm) & (pl.col("init_time") == init))
        late = run.filter(pl.col("lead_hours") >= HOURS_PER_PANEL).height
        if run.height >= MIN_EXAMPLE_ROWS and late >= MIN_EXAMPLE_ROWS // 3:
            scale = 100.0 / pl.col("cap_mw")
            return run.select(
                hours=pl.col("lead_hours"),
                observed=100.0 * pl.col("actual"),
                median=scale * pl.col("Cmed_q50"),
                **{f"{a}_low": scale * pl.col(f"{a}_q05") for a in EXAMPLE_ARMS},
                **{f"{a}_high": scale * pl.col(f"{a}_q95") for a in EXAMPLE_ARMS},
            ).with_columns(group=(pl.col("hours") // 24).cast(pl.Int64))
    msg = "no example run with enough daylight rows"
    raise RuntimeError(msg)


def example_panel(*, data: pl.DataFrame, first: int, last: int, title: str) -> alt.TopLevelMixin:
    """Draw both arms' 5% to 95% bands, the median, and observed power for 7 days."""
    window = data.filter((pl.col("hours") >= first) & (pl.col("hours") < last))
    x = alt.X(
        "hours:Q",
        title="Hours after the forecast origin",
        scale=alt.Scale(domain=[first, last]),
        axis=alt.Axis(values=list(range(first, last + 1, 24))),
    )
    layers = []
    for arm in EXAMPLE_ARMS:
        name = f"{ARM_NAMES[arm]} 5% to 95% band"
        layers.append(
            alt.Chart(window.select("hours", "group", "observed", f"{arm}_low", f"{arm}_high"))
            .transform_calculate(series=f"'{name}'")
            .mark_area(aria=False, opacity=BAND_OPACITY, clip=True)
            .encode(  # ty: ignore[missing-attribute]
                x=x,
                y=alt.Y(f"{arm}_low:Q", title="Power (% of capacity)"),
                y2=f"{arm}_high:Q",
                detail="group:N",
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=[name], range=[ARM_COLOURS[arm]]),
                    legend=alt.Legend(
                        title=f"Shade: {ARM_NAMES[arm]}",
                        orient="top",
                        symbolType="square",
                        symbolOpacity=BAND_OPACITY,
                        symbolSize=140,
                        labelLimit=400,
                    ),
                ),
            )
        )
    lines = pl.concat(
        [
            window.select(
                "hours",
                "group",
                series=pl.lit(OBSERVED_NAME),
                value=pl.col("observed").cast(pl.Float64),
            ),
            window.select(
                "hours",
                "group",
                series=pl.lit(MEDIAN_NAME),
                value=pl.col("median").cast(pl.Float64),
            ),
        ]
    )
    layers.append(
        alt.Chart(lines)
        .mark_line(aria=False, strokeWidth=1.6, clip=True)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y="value:Q",
            detail="group:N",
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=[OBSERVED_NAME, MEDIAN_NAME], range=[REFERENCE_COLOUR, "#7A7A7A"]
                ),
                legend=alt.Legend(title="Line", orient="top", symbolStrokeWidth=2, labelLimit=460),
            ),
        )
    )
    return (
        alt.layer(*layers)
        .resolve_scale(color="independent")
        .properties(  # ty: ignore[missing-attribute]
            width=PLOT_WIDTH, height=190, title=bold(title)
        )
    )


def figure_examples() -> alt.TopLevelMixin:
    """Draw one run's first and second 168 hours for C-med and V-clean."""
    data = example_data()
    panels = [
        example_panel(
            data=data, first=0, last=HOURS_PER_PANEL, title="Farm 1: hours 0 to 168 (days 1 to 7)"
        ),
        example_panel(
            data=data,
            first=HOURS_PER_PANEL,
            last=2 * HOURS_PER_PANEL,
            title="Farm 1: hours 168 to 336 (days 8 to 14)",
        ),
    ]
    return (
        alt.vconcat(*panels, spacing=40)  # ty: ignore[invalid-argument-type, invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Example forecast: C-med's and V-clean's bands against what happened",
                subtitle=[
                    "One run of one farm (a random draw, labelled Farm 1), counted in hours after",
                    "the forecast origin. Daylight half-hours only; the two medians are identical.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


# ---------------------------------------------------------------------------------------------
# Figure 6.
# ---------------------------------------------------------------------------------------------


def figure_cloud(*, confirm: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw real minus placebo CRPS (99.4%) and inside90 (95%) of the two cloud arms over Tc."""
    cloud = confirm["contrasts"]["cloud"]
    panels = []
    for stat, title, x_title, name, low_good in (
        (
            "crps_real_minus_placebo",
            "CRPS: real cloud minus permuted cloud (99.4% interval)",
            "CRPS difference (points of capacity; negative means the real cloud helps)",
            "Gain of 0.7% of CRPS needed",
            True,
        ),
        (
            "inside90_real_minus_placebo",
            "Coverage: real cloud minus permuted cloud (95% interval)",
            "Inside90 difference (percentage points)",
            "",
            False,
        ),
    ):
        rows = [
            {
                "arm": ARM_NAMES[a],
                "point": cloud[a][stat]["point"],
                "low": cloud[a][stat]["interval"][0],
                "high": cloud[a][stat]["interval"][1],
            }
            for a in ("Vtcc", "VcovTcc")
        ]
        data = pl.DataFrame(rows)
        domain = [ARM_NAMES[a] for a in ("Vtcc", "VcovTcc")]
        colours = [ARM_COLOURS[a] for a in ("Vtcc", "VcovTcc")]
        scale = alt.Scale(domain=domain, range=colours)
        zero_name = "No difference"
        layers = [
            alt.Chart(pl.DataFrame({"series": [zero_name], "x": [0.0]}))
            .mark_rule(aria=False, strokeWidth=1.5)
            .encode(  # ty: ignore[missing-attribute]
                x="x:Q", **rule_encoding(name=zero_name, dash=SOLID, title="Rule")
            )
        ]
        if low_good:
            threshold = -float(cloud["Vtcc"]["verdict"]["threshold_points"])
            layers.append(
                alt.Chart(pl.DataFrame({"series": [name], "x": [threshold]}))
                .mark_rule(aria=False, strokeWidth=1.5)
                .encode(  # ty: ignore[missing-attribute]
                    x="x:Q", **rule_encoding(name=name, dash=DOTTED, title="Rule 2")
                )
            )
        layers.append(
            alt.Chart(data)
            .mark_rule(aria=False, strokeWidth=3)
            .encode(  # ty: ignore[missing-attribute]
                y=alt.Y("arm:N", sort=domain, title=None),
                x=alt.X("low:Q", title=x_title),
                x2="high:Q",
                color=alt.Color(
                    "arm:N",
                    scale=scale,
                    legend=alt.Legend(
                        title="Dot: estimate. Bar: interval",
                        orient="top",
                        symbolType="circle",
                        symbolSize=90,
                    ),
                ),
            )
        )
        layers.append(
            alt.Chart(data)
            .mark_point(aria=False, filled=True, size=100)
            .encode(  # ty: ignore[missing-attribute]
                y=alt.Y("arm:N", sort=domain, title=None),
                x="point:Q",
                color=alt.Color("arm:N", scale=scale, legend=None),
            )
        )
        panels.append(
            alt.layer(*layers)
            .resolve_scale(color="independent", strokeDash="independent")
            .properties(  # ty: ignore[missing-attribute]
                width=PLOT_WIDTH, height=110, title=bold(title)
            )
        )
    months = cloud["Vtcc"]["months"]
    return (
        alt.vconcat(*panels, spacing=40)  # ty: ignore[invalid-argument-type, invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Does total cloud cover help? Real cloud against a permuted placebo",
                subtitle=[
                    f"Tc: the {len(months)} origin months {months[0]} to {months[-1]} with enough",
                    "cloud history to train on; daylight half-hours, six farms.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Draw and save the six figures."""
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    confirm = json.loads((paths.SCORE_DIR / "facts_confirm.json").read_text())
    save(chart=figure_arms(confirm=confirm), name="inside90-and-crps")
    save(chart=figure_months(confirm=confirm), name="inside90-by-month")
    save(chart=figure_losses(), name="loss-curves")
    save(chart=figure_examples(), name="example-forecasts")
    save(chart=figure_bands(dev=dev), name="by-elevation-band")
    save(chart=figure_cloud(confirm=confirm), name="cloud-placebo")


if __name__ == "__main__":
    main()
