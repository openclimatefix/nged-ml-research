"""Experiment 771: the chart builders of the write-up, from small frames (no data folder, no torch).

`e00771_figures.py` reads the stored scores and forecasts and calls these builders; the tests call
them on synthetic frames. Every chart is drawn to the docs page's text column.
"""

from typing import Final

import altair as alt
import polars as pl
from plotting import ocf_theme as ocf

WIDTH: Final[int] = 680
OBSERVED: Final[str] = "#333333"
ARM_COLOURS: Final[dict[str, str]] = {
    "O2": ocf.DATA_BLUE,
    "PN": ocf.DATA_SKY,
    "PA": ocf.DATA_PURPLE,
}
LAGS_NOTE: Final[str] = "Lags use 3.5 h latency, not available in operation."


def contrasts_chart(*, frame: pl.DataFrame, order: list[str]) -> alt.LayerChart:
    """Return the four counted contrasts as dots with their 98.75% intervals.

    Args:
        frame: One row per contrast, with `contrast`, `point`, `lower`, and `upper`.
        order: The contrast labels, top to bottom.

    Returns:
        The layered chart.
    """
    base = alt.Chart(frame).encode(y=alt.Y("contrast:N", sort=order, title=None))
    bars = base.mark_rule(strokeWidth=3, color=ocf.DATA_BLUE).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X("lower:Q", title="CRPS of the pooled arm minus CRPS of O2 (points of capacity)"),
        x2="upper:Q",
    )
    dots = base.mark_point(filled=True, size=90, color=ocf.DATA_BLUE).encode(x="point:Q")  # ty: ignore[unresolved-attribute]
    zero = alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color=OBSERVED).encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    return (zero + bars + dots).properties(
        width=WIDTH - 230,
        height=160,
        title=alt.TitleParams(
            "Pooling did not detectably change the CRPS at either NGED GSP",
            subtitle=[
                "Dot: estimate. Line: 98.75% interval from resampling whole months, plus the seed",
                "spread. Rule at 0: same as O2. Smaller (more negative) is better. 20 development",
                "months, 3 seeds.",
            ],
        ),
    )


def panelled(*, panels: list[alt.LayerChart], title: str, subtitle: list[str]) -> alt.VConcatChart:
    """Stack panels with one shared y scale (the x scale of each panel stays its own).

    Args:
        panels: The layered charts, top to bottom.
        title: The figure's title.
        subtitle: The figure's subtitle lines.

    Returns:
        The stacked chart.
    """
    return (
        alt.vconcat(*panels)
        .resolve_scale(y="shared")
        .properties(title=alt.TitleParams(title, subtitle=subtitle))
    )


def forecast_panels_chart(
    *, forecasts: pl.DataFrame, observed: pl.DataFrame, title: str
) -> alt.VConcatChart:
    """Return one panel per `panel` label with arms O2 and PA against the telemetry.

    Args:
        forecasts: `valid_time`, `arm` (O2 or PA), `panel`, `q05`, `q50`, and `q95`.
        observed: `valid_time`, `panel`, and `observed` (points of capacity).
        title: The figure's title.

    Returns:
        The stacked chart.
    """
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=["O2", "PA"], range=[ARM_COLOURS["O2"], ARM_COLOURS["PA"]]),
        title="Median forecast of arm",
    )
    x = alt.X("valid_time:T", title=None)

    def panel_chart(label: str) -> alt.LayerChart:
        mine_ = forecasts.filter(pl.col("panel") == label)
        band = (
            alt.Chart(mine_.filter(pl.col("arm") == "PA"))
            .mark_area(opacity=0.25, color=ARM_COLOURS["PA"])
            .encode(x=x, y=alt.Y("q05:Q", title="Power (% of capacity)"), y2="q95:Q")  # ty: ignore[unresolved-attribute]
        )
        medians = alt.Chart(mine_).mark_line(strokeWidth=1.5).encode(x=x, y="q50:Q", color=colour)  # ty: ignore[unresolved-attribute]
        truth_line = (
            alt.Chart(observed.filter(pl.col("panel") == label))
            .mark_line(color=OBSERVED, strokeWidth=1.5)
            .encode(x=x, y="observed:Q")  # ty: ignore[unresolved-attribute]
        )
        return (band + medians + truth_line).properties(width=WIDTH - 80, height=130, title=label)

    panels = [panel_chart(label) for label in forecasts["panel"].unique(maintain_order=True)]
    return panelled(
        panels=panels,
        title=title,
        subtitle=[
            "Black: NGED telemetry. Lines: median of O2 (control, 2 GSPs) and PA (pooled over",
            "2 NGED + 50 public GSPs), each a 3-seed average. Band: PA's 5% to 95% quantiles.",
            "One forecast origin at 09:00 UTC.",
        ],
    )


def public_panels_chart(
    *, forecasts: pl.DataFrame, observed: pl.DataFrame, title: str
) -> alt.VConcatChart:
    """Return one panel per `panel` label with arm PA's forecast against the Elexon series.

    Args:
        forecasts: `valid_time`, `panel`, `q05`, `q50`, and `q95` (points of scoring capacity).
        observed: `valid_time`, `panel`, and `observed` (points of scoring capacity).
        title: The figure's title.

    Returns:
        The stacked chart.
    """
    x = alt.X("valid_time:T", title=None)

    def panel_chart(label: str) -> alt.LayerChart:
        mine_ = forecasts.filter(pl.col("panel") == label)
        band = (
            alt.Chart(mine_)
            .mark_area(opacity=0.25, color=ARM_COLOURS["PA"])
            .encode(x=x, y=alt.Y("q05:Q", title="% of scoring capacity"), y2="q95:Q")  # ty: ignore[unresolved-attribute]
        )
        median = alt.Chart(mine_).mark_line(color=ARM_COLOURS["PA"]).encode(x=x, y="q50:Q")  # ty: ignore[unresolved-attribute]
        truth_line = (
            alt.Chart(observed.filter(pl.col("panel") == label))
            .mark_line(color=OBSERVED)
            .encode(x=x, y="observed:Q")  # ty: ignore[unresolved-attribute]
        )
        return (band + median + truth_line).properties(width=WIDTH - 80, height=90, title=label)

    panels = [panel_chart(label) for label in forecasts["panel"].unique(maintain_order=True)]
    return panelled(
        panels=panels,
        title=title,
        subtitle=[
            "Black: Elexon settlement data. Purple line: PA's median (3-seed",
            "average). Band: 5% to 95% quantiles. One 14-day origin at 09:00 UTC. " + LAGS_NOTE,
        ],
    )


def map_chart(*, frame: pl.DataFrame) -> alt.Chart:
    """Return the admitted public GSPs by position, coloured by arm PA's CRPS.

    Args:
        frame: One row per GSP, with `gsp`, `east`, `lat`, `scoring_capacity_mw`, and `crps`.

    Returns:
        The chart.
    """
    return (
        alt.Chart(frame)
        .mark_circle(opacity=0.85)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "east:Q",
                title="Distance east (degrees of longitude x cosine of 54 degrees north)",
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y("lat:Q", title="Latitude (degrees north)", scale=alt.Scale(zero=False)),
            size=alt.Size("scoring_capacity_mw:Q", title="Scoring capacity (MW)"),
            color=alt.Color(
                "crps:Q", title="CRPS (points of scoring capacity)", scale=alt.Scale(range="ramp")
            ),
            tooltip=["gsp", "crps"],
        )
        .properties(
            width=WIDTH - 120,
            height=380,
            title=alt.TitleParams(
                "Arm PA's CRPS varies by GSP",
                subtitle=[
                    "Each circle is one admitted public GSP, at the centroid of its NESO region.",
                    "Colour: PA's CRPS (points of scoring capacity), Elexon settlement data,",
                    "20 development months. Size: scoring capacity. " + LAGS_NOTE,
                ],
            ),
        )
    )


def embeddings_chart(*, frame: pl.DataFrame, share: tuple[float, float]) -> alt.LayerChart:
    """Return the GSP embeddings projected to 2 dimensions.

    Args:
        frame: One row per series, with `gsp`, `x`, `y`, and `kind` (NGED GSP or public GSP).
        share: The variance share of the first two principal components.

    Returns:
        The layered chart.
    """
    base = alt.Chart(frame).encode(
        x=alt.X("x:Q", title=f"First component ({share[0]:.0%} of the variance)"),
        y=alt.Y("y:Q", title=f"Second component ({share[1]:.0%})"),
    )
    points = base.mark_circle(size=70).encode(  # ty: ignore[unresolved-attribute]
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(
                domain=["NGED GSP", "public GSP"], range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]
            ),
            title=None,
        ),
        tooltip="gsp",
    )
    text = base.mark_text(dx=6, dy=-6, fontSize=9).encode(text="gsp:N")  # ty: ignore[unresolved-attribute]
    return (points + text).properties(
        width=WIDTH - 80,
        height=380,
        title=alt.TitleParams(
            "Arm PA's learned GSP embeddings, projected to 2 dimensions",
            subtitle=[
                "One point per series (50 public GSPs and 2 NGED GSPs; fold 2026-06, seed 0). The",
                "projection is the first two principal components of the 8-dimensional embedding.",
            ],
        ),
    )


def loss_chart(*, rows: list[dict[str, str | int | float]]) -> alt.FacetChart:
    """Return stage A's training and validation loss per arm.

    Args:
        rows: One row per epoch and set, with `arm`, `epoch`, `loss`, and `set`.

    Returns:
        The faceted chart.
    """
    return (
        alt.Chart(pl.DataFrame(rows))
        .mark_line(point=True)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Negative log-likelihood (lower is better)"),
            color=alt.Color(
                "set:N",
                scale=alt.Scale(
                    domain=["training", "validation"], range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]
                ),
                title=None,
            ),
        )
        .properties(width=WIDTH - 80, height=120)
        .facet(
            row=alt.Row("arm:N", title=None),
            title=alt.TitleParams(
                "Stage A's training and validation loss, epoch by epoch",
                subtitle=[
                    "Fold 2025-03, seed 0. Each epoch uses 20% of the training rows. Arm PA",
                    "stops on the held-out rows of the two NGED series only.",
                ],
            ),
        )
    )
