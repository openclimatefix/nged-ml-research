"""Draw experiment 790's two figures from the printed facts (`printed_facts.json`).

Colours come from `plotting.ocf_theme` (main data colours only). Every value is a mean over the six
metered solar farms, so no farm and no calendar date of a generator series appears; months carry
"Y1" or "Y2" (the first and second year of the comparison).

1. **Ensemble irradiance bias by month.** The change in K_ens minus K_CAMS against the same month a
   year earlier, by month from May of year 1, for CAMS and for ERA5, with the date of ECMWF's cycle
   50r1 marked.
2. **Autumn clear-sky index.** The monthly mean clear-sky index of the ensemble and of CAMS in
   September and October of both years.

```bash
.claude/scratch/run.sh ml-experiments/00790-*/e00790_charts.py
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
    HERE.parents[1]
    / "docs"
    / "ml-experiments"
    / "00790-solar-autumn-data-glitch-and-ens-model-change"
)
PLOT_WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 120
MONTH_NAMES: Final[tuple[str, ...]] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)  # fmt: skip
CYCLE_INDEX: Final[float] = 12.4
"""Cycle 50r1 (12 May of year 2) sits 12.4 months after the series' first month, which is May."""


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


def label(*, i: int) -> str:
    """Return the month label of the i-th month of the series, which starts in May of year 1."""
    month = (4 + i) % 12
    year = 1 if 4 + i < 12 else 2
    return f"{MONTH_NAMES[month]} Y{year}"


def figure_series(*, facts: dict) -> alt.TopLevelMixin:
    """Draw the seasonally differenced ensemble bias, by month, for CAMS and ERA5."""
    rows = []
    for name, key in (
        ("Against CAMS", "against_CAMS"),
        ("Against ERA5", "against_ERA5_to_9_September"),
    ):
        diffs = facts["part2"][key]["monthly_change_point"]["seasonal_differences"]
        rows += [
            {"i": i, "month": label(i=i), "series": name, "change": value}
            for i, value in enumerate(diffs)
        ]
    data = pl.DataFrame(rows)
    order = [label(i=i) for i in range(18)]
    names = ["Against CAMS", "Against ERA5"]
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=names, range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]),
        legend=alt.Legend(
            title="Line and dots: change from the same month a year earlier",
            orient="top",
            titleLimit=500,
            labelLimit=300,
        ),
    )
    x = alt.X(
        "month:N",
        sort=order,
        scale=alt.Scale(domain=order),
        title="Month",
        axis=alt.Axis(labelAngle=-45),
    )
    lines = alt.Chart(data).mark_line().encode(x=x, y="change:Q", color=colour)  # ty: ignore[missing-attribute]
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=50)
        .encode(x=x, y=alt.Y("change:Q", title="Change in (K_ens minus K_reference)"), color=colour)  # ty: ignore[missing-attribute]
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color="#333333", strokeDash=[4, 3])
        .encode(y="y:Q")  # ty: ignore[missing-attribute]
    )
    cycle = (
        alt.Chart(pl.DataFrame({"x": ["May Y2"], "t": ["Cycle 50r1 (12 May Y2)"]}))
        .mark_rule(color="#7F7F7F", strokeWidth=2)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("x:N", sort=order, scale=alt.Scale(domain=order)),
            strokeDash=alt.StrokeDash(
                "t:N", title=None, legend=alt.Legend(orient="top", labelLimit=300)
            ),
        )  # ty: ignore[missing-attribute]
    )
    return (
        (lines + dots + zero + cycle)
        .properties(
            width=PLOT_WIDTH,
            height=240,
            title=alt.TitleParams(
                "The ensemble's irradiance bias did not step at ECMWF's cycle 50r1",
                subtitle=[
                    "Mean over six farms and days. Dashed line: zero change.",
                    "K_ens: ensemble clear-sky index; the reference is CAMS or ERA5.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def figure_autumn(*, facts: dict) -> alt.TopLevelMixin:
    """Draw the autumn clear-sky index of the ensemble and of CAMS."""
    rows = []
    for name, key in (("Ensemble", "K_ens"), ("CAMS", "K_CAMS")):
        for month, value in facts["part2"][f"monthly_mean_{key}_autumn"].items():
            number, year = month.replace("month ", "").split(" of year ")
            rows.append(
                {
                    "month": f"{MONTH_NAMES[int(number) - 1]} Y{year}",
                    "source": name,
                    "index": value,
                }
            )
    data = pl.DataFrame(rows)
    order = ["Sep Y1", "Oct Y1", "Sep Y2", "Oct Y2"]
    return (
        alt.Chart(data)
        .mark_point(filled=True, size=120)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("month:N", sort=order, title="Month", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "index:Q", title="Clear-sky index (1 is a clear sky)", scale=alt.Scale(zero=False)
            ),
            color=alt.Color(
                "source:N",
                scale=alt.Scale(
                    domain=["Ensemble", "CAMS"], range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]
                ),
                legend=alt.Legend(title="Dot: mean clear-sky index", orient="top"),
            ),
            xOffset="source:N",
        )
        .properties(
            width=PLOT_WIDTH,
            height=220,
            title=alt.TitleParams(
                "In October of year 2 the observed sky was clearer than the ensemble forecast",
                subtitle=["Day-ahead ensemble and CAMS satellite estimate, mean over six farms."],
            ),
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Draw the two figures."""
    facts = json.loads(FACTS.read_text())
    save(chart=figure_series(facts=facts), name="fig1_ensemble_bias_by_month")
    save(chart=figure_autumn(facts=facts), name="fig2_autumn_clear_sky_index")


if __name__ == "__main__":
    main()
