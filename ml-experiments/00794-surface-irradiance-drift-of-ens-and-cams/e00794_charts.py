"""Draw experiment 794's three figures from the stored analysis files.

Colours come from `plotting.ocf_theme` (main data colours only). Every series is a public MIDAS
Open station aggregate or a monthly mean over the 10 stations, so no NGED generator series is
involved; the figures show months, not days.

1. **Monthly bias against the stations**, by product, for 2024 and 2025.
2. **Year-on-year change of each product's bias**, raw and regime-adjusted.
3. **ENS-to-CAMS ratio at the 10 stations** for 2024, 2025, and 2026, beside experiment 792's ratio.

Run: `.venv/bin/python ml-experiments/00794-*/e00794_charts.py`
"""

import json
import subprocess
from pathlib import Path
from typing import Final

import altair as alt
import plotting.ocf_theme as ocf
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

from studies import charts

SLUG: Final[str] = "00794-surface-irradiance-drift-of-ens-and-cams"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
OUT: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / SLUG
PLOT_WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 120
MONTHS: Final[tuple[str, ...]] = ("Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct")
PRODUCT_NAMES: Final[dict[str, str]] = {
    "ens": "ECMWF ensemble (day ahead)",
    "cams": "CAMS",
    "sarah": "SARAH-3",
    "era5": "ERA5",
}
YEAR_COLOURS: Final[dict[str, str]] = {"2024": ocf.DATA_SKY, "2025": ocf.BRAND_ORANGE}
ZERO_COLOUR: Final[str] = "#333333"
ZERO_DASH: Final[list[int]] = [4, 3]
BAND_COLOUR: Final[str] = "#DDDDDD"
EXPERIMENT_792_RATIO: Final[dict[str, float]] = {"2024": 1.088, "2025": 1.040, "2026": 1.009}
"""Experiment 792's ENS-to-CAMS ratio for April to October, at its own points."""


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


def zero_rule(*, label: str) -> alt.Chart:
    """Return a dashed zero rule whose legend glyph is a dashed line."""
    return (
        alt.Chart(pl.DataFrame({"y": [0.0], "rule": [label]}))
        .mark_rule(color=ZERO_COLOUR, strokeDash=ZERO_DASH)
        .encode(  # ty: ignore[missing-attribute]
            y="y:Q",
            strokeDash=alt.StrokeDash(
                "rule:N",
                scale=alt.Scale(domain=[label], range=[ZERO_DASH]),
                legend=alt.Legend(
                    title=None, orient="top", symbolStrokeColor=ZERO_COLOUR, symbolDash=ZERO_DASH
                ),
            ),
        )
    )


def figure_monthly(*, monthly: pl.DataFrame) -> alt.TopLevelMixin:
    """Draw the monthly bias of each product against the stations, 2024 against 2025."""
    panels = []
    for index, (product, name) in enumerate(PRODUCT_NAMES.items()):
        data = monthly.filter(pl.col("product") == product).with_columns(
            year_label=pl.col("year").cast(pl.String),
            month_name=pl.col("month").map_elements(
                lambda m: MONTHS[m - 4], return_dtype=pl.String
            ),
        )
        colour = alt.Color(
            "year_label:N",
            title=None,
            scale=alt.Scale(domain=list(YEAR_COLOURS), range=list(YEAR_COLOURS.values())),
            legend=alt.Legend(orient="top", titleLimit=600) if index == 0 else None,
        )
        x = alt.X(
            "month_name:N",
            sort=list(MONTHS),
            scale=alt.Scale(domain=list(MONTHS)),
            title="Month" if index == 3 else None,
            axis=alt.Axis(labelAngle=0, labels=index == 3),
        )
        y = alt.Y("bias_w_m2:Q", title=f"{name}, W/m²")
        offset = alt.XOffset("year_label:N")
        base = alt.Chart(data)
        layers = (
            base.mark_rule(strokeWidth=2).encode(  # ty: ignore[missing-attribute]
                x=x, y="low:Q", y2="high:Q", color=colour, xOffset=offset
            )
            + base.mark_point(filled=True, size=45).encode(x=x, y=y, color=colour, xOffset=offset)  # ty: ignore[missing-attribute]
        )
        if index == 0:
            layers = layers + zero_rule(label="Dashed line: zero bias")
        else:
            layers = layers + alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(
                color=ZERO_COLOUR, strokeDash=ZERO_DASH
            ).encode(y="y:Q")  # ty: ignore[missing-attribute]
        panels.append(layers.properties(width=PLOT_WIDTH, height=120))
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "No product's monthly bias moved clearly against ground stations",
                subtitle=[
                    "Dot: monthly mean of product minus station (W/m²) over the 10 stations, in",
                    "3-hour daytime windows; bar: 95% interval. Positive: brighter than station.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def figure_changes(*, report: dict) -> alt.TopLevelMixin:
    """Draw each product's year-on-year change of bias, raw and regime-adjusted."""
    primary = report["primary"]
    floor = primary["F_w_m2"]
    rows = []
    for product, name in PRODUCT_NAMES.items():
        for label, key in (("Regime-adjusted (primary)", "adjusted"), ("Raw", "raw")):
            point, (low, high) = primary["D"][f"bias_{product}"][key]
            rows.append({"product": name, "estimator": label, "d": point, "low": low, "high": high})
    data = pl.DataFrame(rows)
    domain = ["Regime-adjusted (primary)", "Raw"]
    colour = alt.Color(
        "estimator:N",
        title=None,
        scale=alt.Scale(domain=domain, range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]),
        legend=alt.Legend(orient="top"),
    )
    order = list(PRODUCT_NAMES.values())
    y = alt.Y("product:N", sort=order, title=None)
    band = (
        alt.Chart(
            pl.DataFrame({"low": [-floor], "high": [floor], "band": [f"Within ±{floor} W/m²"]})
        )
        .mark_rect(opacity=0.6)
        .encode(  # ty: ignore[missing-attribute]
            x="low:Q",
            x2="high:Q",
            color=alt.Color(
                "band:N",
                title=None,
                scale=alt.Scale(domain=[f"Within ±{floor} W/m²"], range=[BAND_COLOUR]),
                legend=alt.Legend(orient="top", symbolType="square", symbolOpacity=0.6),
            ),
        )
    )
    base = alt.Chart(data)
    layers = (
        band
        + zero_rule_x(label="Dashed line: no change")
        + base.mark_rule(strokeWidth=2).encode(  # ty: ignore[missing-attribute]
            y=y,
            x=alt.X("low:Q", title="Change in bias, 2025 minus 2024 (W/m²)"),
            x2="high:Q",
            color=alt.Color(
                "estimator:N",
                scale=alt.Scale(domain=domain, range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]),
                legend=None,
            ),
            yOffset="estimator:N",
        )
        + base.mark_point(filled=True, size=70).encode(  # ty: ignore[missing-attribute]
            x="d:Q", y=y, color=colour, yOffset="estimator:N"
        )
    )
    return (
        layers.resolve_scale(color="independent", strokeDash="independent")
        .properties(
            width=PLOT_WIDTH,
            height=210,
            title=alt.TitleParams(
                "The ensemble's bias change depends on the cloudiness mix",
                subtitle=[
                    "Dot: change of bias, 2025 minus 2024; bar: 95% interval. A negative change",
                    "for the ensemble and a positive one for CAMS would explain a falling ratio.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def zero_rule_x(*, label: str) -> alt.Chart:
    """Return a vertical dashed zero rule whose legend glyph is a dashed line."""
    return (
        alt.Chart(pl.DataFrame({"x": [0.0], "rule": [label]}))
        .mark_rule(color=ZERO_COLOUR, strokeDash=ZERO_DASH)
        .encode(  # ty: ignore[missing-attribute]
            x="x:Q",
            strokeDash=alt.StrokeDash(
                "rule:N",
                scale=alt.Scale(domain=[label], range=[ZERO_DASH]),
                legend=alt.Legend(
                    title=None, orient="top", symbolStrokeColor=ZERO_COLOUR, symbolDash=ZERO_DASH
                ),
            ),
        )
    )


def figure_ratio(*, explain: dict) -> alt.TopLevelMixin:
    """Draw the ENS-to-CAMS ratio at the stations beside experiment 792's."""
    rows = []
    for year, block in explain["ratio_by_year_all_stations"].items():
        low, high = block["interval"]
        rows.append(
            {
                "year": year,
                "source": "10 stations",
                "ratio": block["ratio"],
                "low": low,
                "high": high,
            }
        )
        rows.append(
            {
                "year": year,
                "source": "Experiment 792's points",
                "ratio": EXPERIMENT_792_RATIO[year],
                "low": None,
                "high": None,
            }
        )
    data = pl.DataFrame(rows)
    domain = ["10 stations", "Experiment 792's points"]
    colour = alt.Color(
        "source:N",
        title=None,
        scale=alt.Scale(domain=domain, range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]),
        legend=alt.Legend(orient="top", titleLimit=600),
    )
    shape = alt.Shape(
        "source:N", scale=alt.Scale(domain=domain, range=["circle", "diamond"]), legend=None
    )
    x = alt.X("year:N", title="Year (April to October)", axis=alt.Axis(labelAngle=0))
    y = alt.Y("ratio:Q", title="Ensemble divided by CAMS", scale=alt.Scale(domain=[0.98, 1.12]))
    base = alt.Chart(data)
    low = alt.Y("low:Q", scale=alt.Scale(domain=[0.98, 1.12]))
    layers = base.mark_rule(strokeWidth=2).encode(  # ty: ignore[missing-attribute]
        x=x, y=low, y2="high:Q", color=colour, xOffset="source:N"
    ) + base.mark_point(filled=True, size=90).encode(  # ty: ignore[missing-attribute]
        x=x, y=y, color=colour, shape=shape, xOffset="source:N"
    )
    return layers.properties(
        width=PLOT_WIDTH,
        height=220,
        title=alt.TitleParams(
            "The ratio falls at the stations too, by less than in experiment 792",
            subtitle=[
                "Dot or diamond: mean ensemble over mean CAMS irradiance, daytime 3-hour windows,",
                "April to October; bar: 95% interval. Experiment 792 gives no interval.",
            ],
        ),
    ).configure_view(stroke=None)


def main() -> None:
    """Draw the three figures."""
    monthly = pl.read_parquet(DATA_DIR / "monthly_bias.parquet")
    report = json.loads((DATA_DIR / "analysis_report.json").read_text())
    explain = json.loads((DATA_DIR / "explain_report.json").read_text())
    save(chart=figure_monthly(monthly=monthly), name="fig1_monthly_bias")
    save(chart=figure_changes(report=report), name="fig2_change_of_bias")
    save(chart=figure_ratio(explain=explain), name="fig3_ensemble_to_cams_ratio")


if __name__ == "__main__":
    main()
