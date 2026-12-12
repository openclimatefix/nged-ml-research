"""Draw experiment 792's figures from `scores/facts_dev.json` and `facts_confirm.json`.

Every number is a pooled mean over the six metered solar farms in points of the stored effective
capacity, so no farm and no calendar date appears; development months are numbered 1 to 8.

1. **Gain of each arm over C0.** The change in the mean absolute error of the median, with its
   interval, in the autumn months, over all eight development months, and in the confirmatory block.
2. **Error by development month.** The mean error of the median for C0, C1, C1p, and C4.

    .venv/bin/python ml-experiments/00792-*/post/e00792_charts.py
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00792_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

OUT: Final[Path] = (
    paths.CODE_DIR.parents[1]
    / "docs"
    / "ml-experiments"
    / "00792-solar-network-extra-ens-weather-inputs"
)
PLOT_WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 120
ARMS: Final[dict[str, str]] = {
    "C1": "C1: cloud cover",
    "C2": "C2: humidity",
    "C3": "C3: wind, precipitation, pressure",
    "C4": "C4: all 14 extras",
    "C1p": "C1p: cloud cover permuted (placebo)",
}
ARM_COLOURS: Final[list[str]] = [
    ocf.BRAND_ORANGE,
    ocf.DATA_BLUE,
    ocf.DATA_SKY,
    ocf.DATA_PURPLE,
    "#7F7F7F",
]
BLOCKS: Final[dict[str, str]] = {
    "autumn": "Development autumn (2 months)",
    "all": "All 8 development months",
    "confirm": "Confirmatory block (1 month, scored once)",
}
ZERO_RULE: Final[dict[str, object]] = {"color": "#333333", "strokeWidth": 1}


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


def contrast_rows(*, dev: dict[str, Any], confirm: dict[str, Any]) -> pl.DataFrame:
    """Return the MAE contrasts of each arm against C0 for the three blocks."""
    rows = []
    for arm, label in ARMS.items():
        for block in BLOCKS:
            source = confirm if block == "confirm" else dev
            entry = source["contrasts"].get(arm, {}).get(block)
            if entry is None:
                continue
            mae = entry["abs"]
            rows.append(
                {
                    "arm": label,
                    "block": BLOCKS[block],
                    "gain": mae["point"],
                    "low": mae["interval"][0],
                    "high": mae["interval"][1],
                }
            )
    return pl.DataFrame(rows)


def figure_gain(*, dev: dict[str, Any], confirm: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw each arm's change in mean absolute error against C0, with intervals."""
    data = contrast_rows(dev=dev, confirm=confirm)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARMS.values()), range=ARM_COLOURS),
        legend=alt.Legend(
            title="Dot: change against C0; bar: interval",
            orient="top",
            titleLimit=500,
            labelLimit=500,
            columns=2,
        ),
    )
    y = alt.Y("arm:N", sort=list(ARMS.values()), title=None, axis=None)
    bars = (
        alt.Chart(data).mark_rule(strokeWidth=2).encode(y=y, x="low:Q", x2="high:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=70)
        .encode(  # ty: ignore[missing-attribute]
            y=y,
            x=alt.X(
                "gain:Q",
                title="Mean absolute error minus C0's (points of capacity; negative is better)",
            ),
            color=colour,
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(**ZERO_RULE, strokeDash=[4, 3])  # ty: ignore[invalid-argument-type]
        .encode(x="x:Q")  # ty: ignore[missing-attribute]
    )
    return (
        (bars + dots + zero)
        .properties(width=PLOT_WIDTH, height=130)
        .facet(
            row=alt.Row("block:N", sort=list(BLOCKS.values()), title=None),
            title=alt.TitleParams(
                "Change in the solar median's error from adding ENS inputs",
                subtitle=[
                    "Six metered solar farms, daylight half-hours, all leads. Dashed line: same",
                    "as C0 (the 18 current inputs). Intervals: 99.375% in development, 95% in the",
                    "confirmatory block.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def figure_error_by_month(*, dev: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the mean error of the median by development month for four arms."""
    arms = {
        "C0": "C0: 18 current inputs",
        "C1": "C1: cloud cover",
        "C1p": "C1p: cloud cover permuted (placebo)",
        "C4": "C4: all 14 extras",
    }
    rows = [
        {"arm": label, "month": index + 1, "error": dev["by_month"][arm][month]["err"]}
        for arm, label in arms.items()
        for index, month in enumerate(dev["months"])
    ]
    data = pl.DataFrame(rows)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=list(arms.values()),
            range=["#7F7F7F", ocf.BRAND_ORANGE, ocf.DATA_SKY, ocf.DATA_PURPLE],
        ),
        legend=alt.Legend(
            title="Dot: mean error of the median", orient="top", labelLimit=500, columns=2
        ),
    )
    x = alt.X(
        "month:O",
        title="Development month (month 7 and 8 are the autumn)",
        axis=alt.Axis(labelAngle=0),
    )
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=50)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y("error:Q", title="Error of the median (points of capacity; positive is high)"),
            color=colour,
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(**ZERO_RULE, strokeDash=[4, 3])  # ty: ignore[invalid-argument-type]
        .encode(y="y:Q")  # ty: ignore[missing-attribute]
    )
    return (
        (dots + zero)
        .properties(
            width=PLOT_WIDTH,
            height=260,
            title=alt.TitleParams(
                "Error of the solar median by month, for four input sets",
                subtitle=["Six metered solar farms pooled. Dashed line: zero error."],
            ),
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Draw and save the figures."""
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    confirm = json.loads((paths.SCORE_DIR / "facts_confirm.json").read_text())
    save(chart=figure_gain(dev=dev, confirm=confirm), name="gain-over-c0")
    save(chart=figure_error_by_month(dev=dev), name="error-by-month")


if __name__ == "__main__":
    main()
