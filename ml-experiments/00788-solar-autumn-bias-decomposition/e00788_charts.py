"""Draw experiment 788's three figures from the printed facts (`printed_facts.json`).

The charts follow the repository's `dataviz` skill: main OCF data colours only, colour first, the
text-column width, every mark in the legend, and SVG through `svgo`. Every number is a pooled mean
over the six metered solar farms in points of the stored effective capacity (positive when the
median is too high), so no farm and no calendar date appears; months carry "year 1" or "year 2".

1. **Error by origin month.** E(y, m) with 95% intervals for the 14 months; year 1 and year 2.
2. **Network and physics error in autumn.** Day-ahead error of the median and of the physics-based
   power estimate in September and October of both years.
3. **Error by sun elevation.** Mean error by elevation bin, autumn months against the others.

```bash
.claude/scratch/run.sh ml-experiments/00788-*/e00788_charts.py
```
"""

import json
import subprocess
from pathlib import Path
from typing import Final

import altair as alt
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

HERE: Final[Path] = Path(__file__).resolve().parent
FACTS: Final[Path] = HERE / "printed_facts.json"
OUT: Final[Path] = (
    HERE.parents[1] / "docs" / "ml-experiments" / "00788-solar-autumn-bias-decomposition"
)
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 120
YEAR_COLOURS: Final[dict[str, str]] = {"Y1": ocf.DATA_BLUE, "Y2": ocf.BRAND_ORANGE}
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


def months_frame(*, facts: dict) -> pl.DataFrame:
    """Return the 14 monthly errors with intervals, in order."""
    rows = []
    for order, (label, value) in enumerate(facts["error_by_month"].items()):
        month, year = label.split(", ")
        rows.append(
            {
                "order": order,
                "month": f"{month[:3]} {'Y1' if 'first' in year else 'Y2'}",
                "year": "Y1" if "first" in year else "Y2",
                "error": value["E"],
                "low": value["interval"][0],
                "high": value["interval"][1],
            }
        )
    return pl.DataFrame(rows)


def figure_error_by_month(*, facts: dict) -> alt.TopLevelMixin:
    """Draw the error of the median by origin month, both years."""
    data = months_frame(facts=facts)
    order = data["month"].to_list()
    colour = alt.Color(
        "year:N",
        scale=alt.Scale(domain=list(YEAR_COLOURS), range=list(YEAR_COLOURS.values())),
        legend=alt.Legend(
            title="Dot: mean error; bar: 95% interval", orient="top", titleLimit=400, labelLimit=400
        ),
    )
    x = alt.X("month:N", sort=order, title="Origin month", axis=alt.Axis(labelAngle=-45))
    bars = (
        alt.Chart(data).mark_rule(strokeWidth=2).encode(x=x, y="low:Q", y2="high:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=70)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y(
                "error:Q", title="Error of the median (points of capacity; positive is too high)"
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
        (bars + dots + zero)
        .properties(
            width=PLOT_WIDTH,
            height=260,
            title=alt.TitleParams(
                "Error of the solar median by origin month: autumn is negative in both years",
                subtitle=[
                    "Daylight half-hours at the six metered solar farms, all leads.",
                    "Dashed line: zero error. Y1 and Y2 are the first and second year of origins.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def figure_autumn_chain(*, facts: dict) -> alt.TopLevelMixin:
    """Draw the day-ahead error of the median and of the physics estimate in autumn."""
    rows = []
    for label, value in facts["physics_estimate"].items():
        month, year = label.split(", ")
        if month not in ("September", "October"):
            continue
        tag = f"{month[:3]} {'Y1' if 'first' in year else 'Y2'}"
        rows.append(
            {
                "month": tag,
                "kind": "Median of the network",
                "error": value["network_error_day_ahead"],
            }
        )
        rows.append(
            {
                "month": tag,
                "kind": "Physics-based power estimate",
                "error": value["physics_error_day_ahead"],
            }
        )
    data = pl.DataFrame(rows)
    order = ["Sep Y1", "Oct Y1", "Sep Y2", "Oct Y2"]
    kinds = ["Median of the network", "Physics-based power estimate"]
    return (
        alt.Chart(data)
        .mark_point(filled=True, size=110)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("month:N", sort=order, title="Origin month", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("error:Q", title="Day-ahead error (points of capacity; positive is too high)"),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=kinds, range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]),
                legend=alt.Legend(
                    title="Dot: pooled mean error", orient="top", titleLimit=400, labelLimit=400
                ),
            ),
            xOffset="kind:N",
        )
        .properties(
            width=PLOT_WIDTH,
            height=240,
            title=alt.TitleParams(
                "The physics-based power estimate under-forecasts autumn more than the network",
                subtitle=["Day-ahead rows, 12 to 36 hours after the origin, at six solar farms."],
            ),
        )
        .configure_view(stroke=None)
    )


def figure_elevation(*, facts: dict) -> alt.TopLevelMixin:
    """Draw the mean error by sun-elevation bin, autumn against the other months."""
    rows = []
    names = {"autumn_both_years": "Autumn (September and October)", "other_months": "Other months"}
    for group, bins in facts["elevation_bins"].items():
        for label, value in bins.items():
            rows.append(
                {
                    "bin": f"{label.replace('-91', '+')}°",
                    "group": names[group],
                    "error": value["mean_error"],
                }
            )
    data = pl.DataFrame(rows)
    order = ["5-10°", "10-20°", "20-30°", "30-40°", "40+°"]
    groups = list(names.values())
    return (
        alt.Chart(data)
        .mark_point(filled=True, size=110)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "bin:N",
                sort=order,
                title="Sun elevation at the half-hour",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "error:Q", title="Error of the median (points of capacity; positive is too high)"
            ),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=groups, range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]),
                legend=alt.Legend(
                    title="Dot: pooled mean error", orient="top", titleLimit=400, labelLimit=400
                ),
            ),
            xOffset="group:N",
        )
        .properties(
            width=PLOT_WIDTH,
            height=240,
            title=alt.TitleParams(
                "The autumn error is largest at mid elevations, not at low sun",
                subtitle=[
                    "Origin months September and October, both years, against the other ten months."
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Draw the three figures."""
    facts = json.loads(FACTS.read_text())
    save(chart=figure_error_by_month(facts=facts), name="fig1_error_by_month")
    save(chart=figure_autumn_chain(facts=facts), name="fig2_network_and_physics")
    save(chart=figure_elevation(facts=facts), name="fig3_error_by_elevation")


if __name__ == "__main__":
    main()
