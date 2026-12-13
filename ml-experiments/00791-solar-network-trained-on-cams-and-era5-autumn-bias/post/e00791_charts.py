"""Draw experiment 791's figures from `scores/facts.json` and `checks.json`.

The charts follow the repository's `dataviz` skill: main OCF data colours only, colour first, the
text-column width, every mark in the legend, and SVG through `svgo`. Every number is a pooled mean
over the six metered solar farms in points of the stored effective capacity (positive when the
median is too high), so no farm and no calendar date appears; months carry "year 1" or "year 2".

1. **Error by origin month.** E(y, m) with 95% intervals for the 14 months, arms R, E0, A1, A2.
2. **Autumn error.** M(arm, y), the mean of September and October, in the first and second year.
3. **Physics-lite power on analysis weather.** The mean error of the physics-lite power computed
   on CAMS and ERA5 weather, by month, which needs no fitted network.

    .venv/bin/python ml-experiments/00791-*/e00791_charts.py
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00791_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

OUT: Final[Path] = (
    paths.CODE_DIR.parents[1]
    / "docs"
    / "ml-experiments"
    / "00791-solar-network-trained-on-cams-and-era5-autumn-bias"
)
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 120
ARM_NAMES: Final[dict[str, str]] = {
    "R": "R: ENS-trained, 18 inputs",
    "E0": "E0: ENS-trained, 11 inputs",
    "A1": "A1: analysis-trained, analysis-fed",
    "A2": "A2: analysis-trained, ENS-fed",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "R": "#7F7F7F",
    "E0": ocf.DATA_BLUE,
    "A1": ocf.BRAND_ORANGE,
    "A2": ocf.DATA_PURPLE,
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


def short_label(*, label: str) -> str:
    """Return `Sep Y1` for `September, first year`."""
    month, year = label.split(", ")
    return f"{month[:3]} {'Y1' if 'first' in year else 'Y2'}"


def legend(*, title: str) -> alt.Legend:
    """Return the legend of the arm colour, placed above the plot."""
    return alt.Legend(title=title, orient="top", titleLimit=500, labelLimit=400, columns=2)


def months_frame(*, facts: dict[str, Any]) -> pl.DataFrame:
    """Return the 14 monthly errors of every arm with their intervals, in order."""
    rows = []
    for arm in ARM_NAMES:
        for order, (label, value) in enumerate(facts["error_by_month"][arm].items()):
            rows.append(
                {
                    "order": order,
                    "month": short_label(label=label),
                    "arm": ARM_NAMES[arm],
                    "error": value["E"],
                    "low": value["interval"][0],
                    "high": value["interval"][1],
                }
            )
    return pl.DataFrame(rows)


def figure_error_by_month(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the error of the median by origin month for the four arms."""
    data = months_frame(facts=facts)
    order = data.filter(pl.col("arm") == ARM_NAMES["R"])["month"].to_list()
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARM_NAMES.values()), range=[ARM_COLOURS[a] for a in ARM_NAMES]),
        legend=legend(title="Dot: mean error; bar: 95% interval"),
    )
    x = alt.X("month:N", sort=order, title="Origin month", axis=alt.Axis(labelAngle=-45))
    bars = (
        alt.Chart(data)
        .mark_rule(strokeWidth=2)
        .encode(x=x, y="low:Q", y2="high:Q", color=colour, xOffset="arm:N")  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=40)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y(
                "error:Q", title="Error of the median (points of capacity; positive is too high)"
            ),
            color=colour,
            xOffset="arm:N",
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(**ZERO_RULE, strokeDash=[4, 3])  # ty: ignore[invalid-argument-type]
        .encode(y="y:Q")  # ty: ignore[missing-attribute]
    )
    return (
        (bars + dots + zero)
        .properties(
            width=PLOT_WIDTH,
            height=280,
            title=alt.TitleParams(
                "Error of the solar median by origin month, for four networks",
                subtitle=[
                    "Daylight half-hours at the six metered solar farms, all leads. Dashed line:",
                    "zero error. Y1 and Y2 are the first and second year of origins.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def figure_autumn(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw M(arm, y): the mean of the September and October errors, by autumn year."""
    rows = []
    for key, value in facts["M"].items():
        arm, year = key.rsplit("_", 1)
        rows.append(
            {
                "year": "First autumn (Y1)" if year == "2025" else "Second autumn (Y2)",
                "arm": ARM_NAMES[arm],
                "error": value["point"],
                "low": value["interval"][0],
                "high": value["interval"][1],
            }
        )
    data = pl.DataFrame(rows)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARM_NAMES.values()), range=[ARM_COLOURS[a] for a in ARM_NAMES]),
        legend=legend(title="Dot: mean error; bar: 95% interval"),
    )
    x = alt.X("year:N", title="Autumn", axis=alt.Axis(labelAngle=0))
    bars = (
        alt.Chart(data)
        .mark_rule(strokeWidth=2)
        .encode(x=x, y="low:Q", y2="high:Q", color=colour, xOffset="arm:N")  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=90)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y(
                "error:Q",
                title="Mean of the September and October errors (points; positive is too high)",
            ),
            color=colour,
            xOffset="arm:N",
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(**ZERO_RULE, strokeDash=[4, 3])  # ty: ignore[invalid-argument-type]
        .encode(y="y:Q")  # ty: ignore[missing-attribute]
    )
    return (
        (bars + dots + zero)
        .properties(
            width=PLOT_WIDTH,
            height=260,
            title=alt.TitleParams(
                "Autumn error of the median, first and second autumn",
                subtitle=[
                    "Dashed line: zero error. A1 reads analysis weather valid after the origin."
                ],
            ),
        )
        .configure_view(stroke=None)
    )


MIN_MONTH_ROWS: Final = 500


def figure_physics(*, checks: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the physics-lite power's mean error on analysis weather, by month."""
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows = [
        {
            "month": f"Y{int(month[:4]) - 2024} {names[int(month[5:7]) - 1]}",
            "year": f"Year {int(month[:4]) - 2024}",
            "error": value["mean_error"],
        }
        for month, value in checks["physics_lite_error_by_month"].items()
        if value["rows"] >= MIN_MONTH_ROWS
    ]
    data = pl.DataFrame(rows)
    colour = alt.Color(
        "year:N",
        scale=alt.Scale(
            domain=sorted(data["year"].unique().to_list()),
            range=[ocf.DATA_BLUE, ocf.DATA_SKY, ocf.BRAND_ORANGE, ocf.DATA_PURPLE][
                : data["year"].n_unique()
            ],
        ),
        legend=alt.Legend(title="Dot: mean error, by year", orient="top"),
    )
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=60)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "month:N",
                sort=data["month"].to_list(),
                title="Valid month (year 0 is the first year shown)",
                axis=alt.Axis(labelAngle=-60),
            ),
            y=alt.Y(
                "error:Q",
                title="Physics-lite error on analysis weather (points; positive is too high)",
            ),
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
            height=240,
            title=alt.TitleParams(
                "Physics-lite power on CAMS and ERA5 weather, error by month",
                subtitle=[
                    "Daylight half-hours with the sun at least 5 degrees up, six farms pooled.",
                    "Months with fewer than 500 rows are left out.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Draw and save the figures."""
    facts = json.loads((paths.SCORE_DIR / "facts.json").read_text())
    checks = json.loads((paths.DATA_DIR / "checks.json").read_text())
    save(chart=figure_error_by_month(facts=facts), name="error-by-month")
    save(chart=figure_autumn(facts=facts), name="autumn-error")
    save(chart=figure_physics(checks=checks), name="physics-lite-on-analysis-weather")


if __name__ == "__main__":
    main()
