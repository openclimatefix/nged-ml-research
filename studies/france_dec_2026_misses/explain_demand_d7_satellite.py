r"""Set D7's regional unexplained demand against regional midday cloud (D7's satellite part).

Exploratory and post hoc: planned after the event and run after D1b passed its tracking rule
(`PLAN_part_d6_d7.md`). The script describes 12 points and draws no inference.
`explain_demand_miss.py` and its 41-contrast guard stay untouched; this script reads that script's
`table_explain_d7_regions.csv` and does not recompute its residuals.

For each of the 12 region points of `fetch_data.REGIONS`, midday clearness on one UTC date is the
sum of SARAH-3 satellite radiation over the sum of clear-sky radiation
(`france_clear_sky.region_clear_sky`) at the hour-ending labels 11 to 15, which are the demand
hours starting 10:00 to 14:00 UTC. A ratio of sums is steadier at low sun than a mean of ratios.
The clearness anomaly of Monday 7 December 2026 is its clearness minus the mean clearness of the
baseline days that D7 uses (row set R1 of `explain_demand_miss.build_row_sets`, keeping the days
with all five satellite hours), with Monday's percentile among those days.

The script then prints Spearman's rank correlation across the 12 regions of the clearness anomaly
with D7's two residuals per head and with ARPEGE's temperature anomaly, each with the approximate
interval tanh(atanh(rho) +- 1.96 * sqrt(1.06 / (n - 3))) (1.06 multiplies the variance of the Fisher
z, and is the Fieller-Hartley-Pearson factor for Spearman's rho), and the 12 leave-one-region-out
values. The measured-driven residual is the
pairing that is read, because measured temperature is already in its baseline. The
forecast-driven pairing is printed and not read.

Run, with the study's folder on `PYTHONPATH`, the `NGED_S3_BUCKET_*` dummies set, and single-thread
BLAS (under a minute of CPU):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=studies/france_dec_2026_misses
uv run --no-sync python studies/france_dec_2026_misses/explain_demand_d7_satellite.py \
  --data-dir "$S" --output-dir "$S"
```

Writes `table_explain_d7_satellite.csv`, `report_explain_d7_satellite.md`, and
`explain_d7_satellite.svg` with its PNG preview, and raises, before computing anything, if one of
them exists.
"""

import argparse
import math
import textwrap
from datetime import date
from pathlib import Path
from typing import Final, Literal

import altair as alt
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from build_demand_inputs import clean_radiation, read_region_chunks
from explain_demand_miss import MONDAY, build_row_sets, load_frame, save_figure, spearman
from fetch_data import REGIONS
from france_clear_sky import region_clear_sky
from france_demand_shared import markdown_table, percentile_among
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import INPUTS_FOLDER, WEATHER_FOLDER

AlignType = Literal["left", "center", "right"]
PlacementType = tuple[AlignType, int, int]

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------

LABEL_HOURS: Final[tuple[int, int]] = (11, 15)
"""The hour-ending labels of the midday hours: the demand hours starting 10:00 to 14:00 UTC."""
N_LABELS: Final[int] = LABEL_HOURS[1] - LABEL_HOURS[0] + 1
D7_TABLE: Final[str] = "table_explain_d7_regions.csv"
LINE_DAYS_COLUMN: Final[str] = "r6_baseline_days_with_measured_temperature"
"""The column of `D7_TABLE` that counts the days that each region's straight line is fitted on."""
D7_COLUMNS: Final[tuple[str, ...]] = (
    "residual_measured_driven_w_per_head",
    "residual_forecast_driven_w_per_head",
    "arpege_midday_anomaly_c",
)
N_REGIONS: Final[int] = len(REGIONS)
FISHER_Z_FACTOR: Final[float] = 1.06
"""The Fieller-Hartley-Pearson factor that multiplies the variance, 1 / (n - 3), of the Fisher z of
Spearman's rho."""
Z_95: Final[float] = 1.96
SUPPORT_RHO: Final[float] = -0.5
NO_SUPPORT_RHO: Final[float] = -0.3
ARPEGE_OVERLAP_RHO: Final[float] = 0.5
OUTPUT_NAMES: Final[dict[str, str]] = {
    "table": "table_explain_d7_satellite.csv",
    "report": "report_explain_d7_satellite.md",
    "svg": "explain_d7_satellite.svg",
    "png": "explain_d7_satellite.png",
}
FIGURE_STEM: Final[str] = "explain_d7_satellite"

# Figure text and style.
FIGURE_TITLE: Final[str] = (
    "Regional midday cloud on Monday 7 December 2026 did not track each region's unexplained demand"
)
FIGURE_SUBTITLE: Final[str] = (
    "France, 12 regions, one dot each. Horizontal: the region's midday clearness on Monday "
    "(satellite sunlight divided by cloudless-sky sunlight, hours starting 10:00 to 14:00 UTC, on "
    "a scale where 1 is a cloudless sky) minus its mean on the {clearness_days} normal winter "
    "weekdays with satellite data; to the left is cloudier than usual. Vertical: Monday's midday "
    "consumption per head of population minus the prediction of a straight line fitted per region "
    "on midday temperature, 72-hour mean temperature, and day of week, over the {line_days} "
    "normal winter weekdays with regional temperature data; positive when demand was higher than "
    "predicted. 12 points: a description with little statistical power. Exploratory, planned "
    "after the event."
)
PANEL_TITLES: Final[tuple[str, str]] = (
    "Measured temperature in the straight line (the panel the text reads)",
    "ARPEGE's day-ahead forecast temperature in the straight line (shown for comparison, not read)",
)
X_TITLE: Final[str] = "Clearness anomaly on Monday (0 = the usual midday clearness of that region)"
Y_TITLES: Final[tuple[str, str]] = (
    "Unexplained demand (W per head)",
    "Unexplained demand (W per head)",
)
DOT_LABEL: Final[str] = "One region's point"
X_RULE_LABEL: Final[str] = "Usual clearness (anomaly zero)"
Y_RULE_LABEL: Final[str] = "Demand as predicted (zero)"
TITLE_LINE_CHARS: Final[int] = 100
SUBTITLE_LINE_CHARS: Final[int] = 125
PANEL_HEIGHT_PX: Final[int] = 230
PLOT_WIDTH_PX: Final[int] = CONTENT_WIDTH_PX - 160
DOT_SIZE: Final[int] = 90
LABEL_FONT_PX: Final[int] = 9
X_PAD_LEFT: Final[float] = 0.1
"""Room left of the leftmost dot, in clearness units, for the label of Auvergne-Rhône-Alpes."""
X_PAD_RIGHT: Final[float] = 0.3
"""Room right of the rightmost dot, for its text label."""
VERTICAL_RULE_SYMBOL: Final[str] = "M0,-1L0,1"
"""A legend glyph for a vertical rule."""
LABEL_DX_PX: Final[int] = 7
LABEL_DY_PX: Final[int] = -1
LABEL_BELOW_DY_PX: Final[int] = 11
LABEL_PLACEMENTS: Final[tuple[dict[str, PlacementType], dict[str, PlacementType]]] = (
    {
        "Auvergne-Rhône-Alpes": ("right", -LABEL_DX_PX, LABEL_DY_PX),
        "Île-de-France": ("left", LABEL_DX_PX, LABEL_BELOW_DY_PX),
        "Normandie": ("left", LABEL_DX_PX, -LABEL_BELOW_DY_PX),
    },
    {
        "Bourgogne-Franche-Comté": ("left", LABEL_DX_PX, -LABEL_BELOW_DY_PX),
        "Hauts-de-France": ("left", LABEL_DX_PX, LABEL_BELOW_DY_PX),
        "Île-de-France": ("left", LABEL_DX_PX, -LABEL_BELOW_DY_PX),
    },
)
"""For each of the two panels, the label placement of the regions whose default label (to the right
of the dot) overlaps a neighbouring dot or label: the alignment and the x and y offsets in pixels.
The crowded regions are Île-de-France, Hauts-de-France, and Auvergne-Rhône-Alpes in the upper
panel (where Normandie's label would cross the zero rule), and Bourgogne-Franche-Comté next to
Auvergne-Rhône-Alpes, and Île-de-France above Hauts-de-France, in the lower panel."""
LEGEND_ROW_PX: Final[int] = 16
LEGEND_PAD_PX: Final[int] = 14
TITLE_OFFSET_PX: Final[int] = 8


# ---------------------------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------------------------


def read_satellite(*, data_dir: Path) -> pl.DataFrame:
    """Read the SARAH-3 radiation at the 12 region points, cleaned as the demand frame cleans it.

    Args:
        data_dir: The study data folder.

    Returns:
        Columns `region`, `time` (the hour-ending label), and `radiation` in W/m2.

    Raises:
        RuntimeError: If a region has no satellite file.
    """
    chunks = read_region_chunks(
        directory=data_dir / INPUTS_FOLDER / WEATHER_FOLDER, source="satellite_sarah3"
    )
    if chunks is None:
        raise RuntimeError("No satellite_sarah3 files under inputs/weather")
    satellite = chunks.select("region", "time", clean_radiation(column="shortwave_radiation"))
    missing = set(REGIONS) - set(satellite["region"].unique().to_list())
    if missing:
        raise RuntimeError(f"No satellite radiation for regions {sorted(missing)}")
    return satellite


def midday_clearness(*, satellite: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    """Return each region's midday clearness on each UTC date of `days`.

    Clearness is the sum of satellite radiation over the sum of clear-sky radiation at the labels
    11 to 15. A region-date needs all five labels.

    Args:
        satellite: The satellite radiation, with `region`, `time`, and `radiation`.
        days: The UTC dates to compute.

    Returns:
        Columns `region`, `udate`, `clearness`, and `radiation_w_m2` (the mean over the five
        labels), for the region-dates that have all five labels.
    """
    midday = satellite.with_columns(udate=pl.col("time").dt.date()).filter(
        pl.col("udate").is_in(days)
        & pl.col("time").dt.hour().is_between(*LABEL_HOURS)
        & pl.col("radiation").is_not_null()
    )
    clear = region_clear_sky(labels=midday["time"].unique().sort())
    return (
        midday.join(clear, on=["region", "time"], how="inner")
        .group_by("region", "udate")
        .agg(
            pl.len().alias("n_labels"),
            pl.col("radiation").sum().alias("radiation_sum"),
            pl.col("clear_sky_w_m2").sum().alias("clear_sum"),
            pl.col("radiation").mean().alias("radiation_w_m2"),
        )
        .filter(pl.col("n_labels") == N_LABELS)
        .select(
            "region",
            "udate",
            (pl.col("radiation_sum") / pl.col("clear_sum")).alias("clearness"),
            "radiation_w_m2",
        )
    )


def anomaly_table(*, clearness: pl.DataFrame, baseline_days: list[date]) -> pl.DataFrame:
    """Return Monday's clearness, the baseline mean, the anomaly, and its percentile, per region.

    Args:
        clearness: The output of `midday_clearness`.
        baseline_days: The baseline days (D7's R1).

    Returns:
        One row per region with the columns of the output table that this script computes.

    Raises:
        RuntimeError: If a region lacks Monday or has no baseline day.
    """
    records = []
    for code, (name, _, _) in sorted(REGIONS.items()):
        region = clearness.filter(pl.col("region") == code)
        monday = region.filter(pl.col("udate") == MONDAY)
        baseline = region.filter(pl.col("udate").is_in(baseline_days))
        if monday.height != 1 or baseline.height == 0:
            raise RuntimeError(
                f"Region {code} has {monday.height} Monday rows, {baseline.height} baseline days"
            )
        value = float(monday["clearness"][0])
        values = baseline["clearness"].to_numpy()
        records.append(
            {
                "region_code": code,
                "region": name,
                "monday_clearness": value,
                "baseline_mean_clearness": float(values.mean()),
                "clearness_anomaly": value - float(values.mean()),
                "clearness_anomaly_percentile": percentile_among(normal=values, value=value),
                "baseline_days": baseline.height,
                "monday_midday_radiation_w_m2": float(monday["radiation_w_m2"][0]),
            }
        )
    return pl.DataFrame(records)


def read_d7_columns(*, data_dir: Path) -> pl.DataFrame:
    """Read D7's three regional columns, asserting that all 12 regions are present once.

    Args:
        data_dir: The study data folder.

    Returns:
        `region_code`, `D7_COLUMNS`, and `LINE_DAYS_COLUMN`, as `explain_demand_miss.py` wrote them.

    Raises:
        RuntimeError: If the table does not hold exactly the 12 regions.
    """
    table = pl.read_csv(data_dir / D7_TABLE, schema_overrides={"region_code": pl.String})
    codes = table["region_code"].to_list()
    if len(codes) != N_REGIONS or set(codes) != set(REGIONS):
        raise RuntimeError(f"{D7_TABLE} has regions {sorted(codes)}, not the {N_REGIONS} regions")
    return table.select("region_code", *D7_COLUMNS, LINE_DAYS_COLUMN)


def rho_with_interval(*, x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return Spearman's rho and its approximate 95% interval.

    The interval is tanh(atanh(rho) +- 1.96 * sqrt(1.06 / (n - 3))). It is approximate: the factor
    1.06 multiplies the variance of the Fisher z, it is the Fieller-Hartley-Pearson one for
    Spearman's rho, and n is 12.

    Args:
        x: One value per region.
        y: One value per region.

    Returns:
        rho, the lower bound, and the upper bound.
    """
    rho = spearman(x=x, y=y)
    half = Z_95 * math.sqrt(FISHER_Z_FACTOR / (len(x) - 3))
    centre = math.atanh(rho)
    return rho, math.tanh(centre - half), math.tanh(centre + half)


def leave_one_out(*, x: np.ndarray, y: np.ndarray) -> list[float]:
    """Return Spearman's rho with each region left out in turn."""
    return [spearman(x=np.delete(x, index), y=np.delete(y, index)) for index in range(len(x))]


def verdict(*, rho: float, high: float, low: float, leave_out: list[float]) -> str:
    """Apply the reading that the plan fixed before the run to the measured-driven pairing.

    The data support "the cloudiest regions had the most unexplained demand" only if rho is at most
    -0.5, the approximate interval lies below zero, and all 12 leave-one-out values are negative.
    The data do not support it if rho is above -0.3, if the interval spans zero, or if the sign
    rests on one region (a leave-one-out value that is not negative).

    Args:
        rho: Spearman's rho of the clearness anomaly with the residual.
        high: The upper bound of the approximate interval.
        low: The lower bound.
        leave_out: The 12 leave-one-region-out values.

    Returns:
        The reading, in words.
    """
    all_negative = all(value < 0 for value in leave_out)
    if rho <= SUPPORT_RHO and high < 0 and all_negative:
        return (
            "supported: the data are consistent with the cloudiest regions having had the most "
            "unexplained demand"
        )
    reasons = []
    if rho > NO_SUPPORT_RHO:
        reasons.append(f"rho is above {NO_SUPPORT_RHO}")
    if low <= 0 <= high:
        reasons.append("the approximate interval spans zero")
    if not all_negative:
        reasons.append("the sign rests on one region (a leave-one-out value is not negative)")
    if reasons:
        return "not supported: " + "; ".join(reasons)
    return "neither supported nor ruled out by the fixed reading"


def correlation_table(*, table: pl.DataFrame) -> pl.DataFrame:
    """Return Spearman's rho, its approximate interval, and the leave-one-out range per pairing.

    Args:
        table: The output table, with the anomaly and the three D7 columns.

    Returns:
        One row per D7 column.
    """
    x = table["clearness_anomaly"].to_numpy()
    records = []
    for column in D7_COLUMNS:
        y = table[column].to_numpy()
        rho, low, high = rho_with_interval(x=x, y=y)
        leave_out = leave_one_out(x=x, y=y)
        records.append(
            {
                "pairing": column,
                "rho": rho,
                "approx_low": low,
                "approx_high": high,
                "leave_one_out_min": min(leave_out),
                "leave_one_out_max": max(leave_out),
                "leave_one_out_negative": sum(value < 0 for value in leave_out),
            }
        )
    return pl.DataFrame(records)


def leave_one_out_table(*, table: pl.DataFrame) -> pl.DataFrame:
    """Return rho with each region left out, for each pairing."""
    x = table["clearness_anomaly"].to_numpy()
    columns = {column: leave_one_out(x=x, y=table[column].to_numpy()) for column in D7_COLUMNS}
    return pl.DataFrame({"left_out_region": table["region"], **columns})


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def common_day_count(*, table: pl.DataFrame, column: str) -> int:
    """Return the day count in `column`, which every region must share.

    Args:
        table: The per-region table, one row per region.
        column: The name of the column holding each region's day count.

    Returns:
        The day count that every region shares.

    Raises:
        RuntimeError: If the regions' counts differ.
    """
    counts = table[column].unique().to_list()
    if len(counts) != 1:
        raise RuntimeError(f"The regions' `{column}` differ: {sorted(counts)}")
    return int(counts[0])


def report_lines(
    *, table: pl.DataFrame, correlations: pl.DataFrame, baseline_days: int, line_days: int
) -> list[str]:
    """Return the report: the table, the correlations, the leave-one-out values, and the readings.

    Args:
        table: The output table.
        correlations: The output of `correlation_table`.
        baseline_days: The number of R1 days with satellite data in every region.
        line_days: The number of R1 days that each region's straight line is fitted on.

    Returns:
        The report lines.
    """
    measured = correlations.filter(pl.col("pairing") == D7_COLUMNS[0]).row(0, named=True)
    arpege = correlations.filter(pl.col("pairing") == D7_COLUMNS[2]).row(0, named=True)
    x = table["clearness_anomaly"].to_numpy()
    leave_out = leave_one_out(x=x, y=table[D7_COLUMNS[0]].to_numpy())
    reading = verdict(
        rho=measured["rho"],
        high=measured["approx_high"],
        low=measured["approx_low"],
        leave_out=leave_out,
    )
    overlap = abs(arpege["rho"]) >= ARPEGE_OVERLAP_RHO
    paca = table.filter(pl.col("region_code") == "93").row(0, named=True)
    others = table.filter(pl.col("region_code") != "93")["monday_midday_radiation_w_m2"].to_numpy()
    return [
        "# D7, satellite part: regional midday cloud against regional unexplained demand",
        "",
        (
            "Exploratory, planned after the event, and run after D1b passed its tracking rule. A "
            "description of 12 points, not a test."
        ),
        "",
        (
            "Midday clearness is the sum of SARAH-3 radiation over the sum of Ineichen-Perez "
            "clear-sky "
            "radiation (monthly Linke turbidity climatology, altitude from `lookup_altitude`) at "
            "the "
            "hour-ending labels 11 to 15, which are the demand hours starting 10:00 to 14:00 UTC. "
            "The "
            f"anomaly is Monday 7 December 2026's clearness minus the mean over the "
            f"{baseline_days} "
            "baseline days of D7 (row set R1) that have all five satellite hours in the region. "
            "A negative anomaly is a cloudier Monday than usual. The unexplained demand in the "
            f"table comes from a straight line fitted over the {line_days} baseline days that "
            "have regional temperature data."
        ),
        "",
        "## Per region",
        "",
        markdown_table(frame=table, digits=3),
        "",
        "## Rank correlation across the 12 regions of the clearness anomaly",
        "",
        (
            "The interval is the approximate one, tanh(atanh(rho) +- 1.96 * sqrt(1.06 / 9)), "
            "where 1.06 multiplies the variance of the Fisher z and is the Fieller-Hartley-Pearson "
            "factor for Spearman's rho."
        ),
        "",
        markdown_table(frame=correlations, digits=3),
        "",
        "Leave-one-region-out values of rho (the left-out region's name in the first column):",
        "",
        markdown_table(frame=leave_one_out_table(table=table), digits=3),
        "",
        "## Readings fixed before the run",
        "",
        (
            "The measured-driven residual is the pairing that is read, because measured "
            "temperature is "
            "already in its baseline. A negative rho means that cloudier regions had more "
            "unexplained "
            "demand."
        ),
        "",
        (
            f"- Measured-driven pairing: rho {measured['rho']:.3f}, approximate interval "
            f"{measured['approx_low']:.3f} to {measured['approx_high']:.3f}, leave-one-out values "
            f"{min(leave_out):.3f} to {max(leave_out):.3f} ({sum(v < 0 for v in leave_out)} of "
            f"{len(leave_out)} negative). Reading: {reading}."
        ),
        f"- Clearness anomaly against ARPEGE's temperature anomaly: rho {arpege['rho']:.3f}. "
        + (
            "The magnitude is at least 0.5, so the regional cut cannot separate cloud from the "
            "warm temperature forecast."
            if overlap
            else "The magnitude is below 0.5."
        ),
        "- The forecast-driven pairing is printed in the table above and not read.",
        (
            f"- Provence-Alpes-Côte d'Azur's mean midday radiation on Monday was "
            f"{paca['monday_midday_radiation_w_m2']:.0f} W/m2, against "
            f"{others.min():.0f} to {others.max():.0f} W/m2 in the other 11 regions. "
            "Its leave-one-out value is in the table above."
        ),
        "",
    ]


# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------


def _wrap(*, text: str, width: int) -> list[str]:
    """Wrap `text` to `width` characters."""
    return textwrap.wrap(text, width, break_on_hyphens=False)


def _legend(*, symbol: str, row: int, size: int, stroke: float) -> alt.Legend:
    return alt.Legend(
        title=None,
        orient="none",
        direction="vertical",
        legendX=0,
        legendY=-(LEGEND_PAD_PX + row * LEGEND_ROW_PX),
        symbolType=symbol,
        symbolSize=size,
        symbolStrokeWidth=stroke,
        labelFontSize=11,
        labelLimit=PLOT_WIDTH_PX,
    )


def label_groups(
    *, points: pl.DataFrame, overrides: dict[str, PlacementType]
) -> list[tuple[PlacementType, pl.DataFrame]]:
    """Split the points by label placement: `overrides`, or the default right of the dot."""
    default = ("left", LABEL_DX_PX, LABEL_DY_PX)
    placements = [overrides.get(region, default) for region in points["region"].to_list()]
    return [
        (placement, points.filter(pl.Series([other == placement for other in placements])))
        for placement in dict.fromkeys(placements)
    ]


def _panel(
    *,
    table: pl.DataFrame,
    column: str,
    title: str,
    y_title: str,
    first: bool,
    overrides: dict[str, PlacementType],
) -> alt.LayerChart:
    """Draw one panel: 12 labelled dots and two zero rules; only the first has a legend."""
    points = table.select(
        "region",
        pl.col("clearness_anomaly").alias("x"),
        pl.col(column).alias("y"),
        pl.lit(DOT_LABEL).alias("key"),
    )
    x_low = float(points["x"].min()) - X_PAD_LEFT  # ty: ignore[invalid-argument-type]
    x_high = float(points["x"].max()) + X_PAD_RIGHT  # ty: ignore[invalid-argument-type]
    x = alt.X(
        "x:Q",
        scale=alt.Scale(domain=[x_low, x_high], nice=False),
        axis=alt.Axis(title=X_TITLE, titleFontSize=11, labelFontSize=11, format=".1f", tickCount=8),
    )
    y = alt.Y("y:Q", axis=alt.Axis(title=y_title, titleFontSize=11, labelFontSize=11))
    dots = (
        alt.Chart(points)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=DOT_SIZE, color=ocf.DATA_BLUE, opacity=0.9, aria=False)
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "key:N",
                scale=alt.Scale(domain=[DOT_LABEL], range=[ocf.DATA_BLUE]),
                legend=_legend(symbol="circle", row=3, size=DOT_SIZE, stroke=2.0)
                if first
                else None,
            ),
        )
    )
    labels = [
        alt.Chart(group)  # ty: ignore[missing-attribute]
        .mark_text(align=align, dx=dx, dy=dy, fontSize=LABEL_FONT_PX, aria=False)
        .encode(x="x:Q", y="y:Q", text="region:N")
        for (align, dx, dy), group in label_groups(points=points, overrides=overrides)
    ]
    x_rule = (
        alt.Chart(pl.DataFrame({"x": [0.0], "key": [X_RULE_LABEL]}))  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=1.2, aria=False)
        .encode(
            x="x:Q",
            color=alt.Color(
                "key:N",
                scale=alt.Scale(domain=[X_RULE_LABEL], range=["#000000"]),
                legend=_legend(symbol=VERTICAL_RULE_SYMBOL, row=2, size=300, stroke=1.2)
                if first
                else None,
            ),
        )
    )
    y_rule = (
        alt.Chart(pl.DataFrame({"y": [0.0], "key": [Y_RULE_LABEL]}))  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=1.2, strokeDash=[5, 4], aria=False)
        .encode(
            y="y:Q",
            strokeDash=alt.StrokeDash(
                "key:N",
                scale=alt.Scale(domain=[Y_RULE_LABEL], range=[[5, 4]]),
                legend=alt.Legend(
                    title=None,
                    orient="none",
                    direction="vertical",
                    legendX=0,
                    legendY=-(LEGEND_PAD_PX + LEGEND_ROW_PX),
                    symbolType="stroke",
                    symbolSize=300,
                    symbolStrokeWidth=1.2,
                    symbolDash=[5, 4],
                    labelFontSize=11,
                    labelLimit=PLOT_WIDTH_PX,
                )
                if first
                else None,
            ),
        )
    )
    return (
        alt.layer(dots, *labels, x_rule, y_rule)  # ty: ignore[missing-attribute]
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(
            width=PLOT_WIDTH_PX,
            height=PANEL_HEIGHT_PX,
            title=alt.TitleParams(
                title,
                anchor="start",
                fontSize=12,
                offset=(LEGEND_PAD_PX + 3 * LEGEND_ROW_PX - 40) if first else 6,
            ),
        )
    )


def figure(*, table: pl.DataFrame, output_dir: Path) -> None:
    """Draw the figure: each residual per head against the clearness anomaly, one panel each."""
    top = _panel(
        table=table,
        column=D7_COLUMNS[0],
        title=PANEL_TITLES[0],
        y_title=Y_TITLES[0],
        first=True,
        overrides=LABEL_PLACEMENTS[0],
    )
    bottom = _panel(
        table=table,
        column=D7_COLUMNS[1],
        title=PANEL_TITLES[1],
        y_title=Y_TITLES[1],
        first=False,
        overrides=LABEL_PLACEMENTS[1],
    )
    title = alt.TitleParams(
        _wrap(text=FIGURE_TITLE, width=TITLE_LINE_CHARS),
        subtitle=_wrap(
            text=FIGURE_SUBTITLE.format(
                clearness_days=common_day_count(table=table, column="baseline_days"),
                line_days=common_day_count(table=table, column=LINE_DAYS_COLUMN),
            ),
            width=SUBTITLE_LINE_CHARS,
        ),
        anchor="start",
        fontSize=14,
        subtitleFontSize=11,
        subtitleColor="#444444",
        offset=TITLE_OFFSET_PX,
    )
    chart = (
        alt.vconcat(top, bottom, spacing=20)  # ty: ignore[missing-attribute]
        .properties(title=title)
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=11)
    )
    save_figure(chart=chart, output_dir=output_dir, name=FIGURE_STEM)


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------


def main() -> None:
    """Compute the anomalies and correlations, write the table and report, and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="Study data folder.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder.")
    arguments = parser.parse_args()
    paths = {key: arguments.output_dir / name for key, name in OUTPUT_NAMES.items()}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Outputs exist, so nothing was computed: {existing}")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_frame(data_dir=arguments.data_dir)
    baseline_days = build_row_sets(frame=frame)["R1"].dates
    satellite = read_satellite(data_dir=arguments.data_dir)
    clearness = midday_clearness(satellite=satellite, days=[*baseline_days, MONDAY])
    anomalies = anomaly_table(clearness=clearness, baseline_days=baseline_days)
    table = anomalies.join(
        read_d7_columns(data_dir=arguments.data_dir), on="region_code", how="inner"
    )
    if table.height != N_REGIONS:
        raise RuntimeError(f"The joined table has {table.height} regions, not {N_REGIONS}")
    correlations = correlation_table(table=table)
    lines = report_lines(
        table=table,
        correlations=correlations,
        baseline_days=common_day_count(table=table, column="baseline_days"),
        line_days=common_day_count(table=table, column=LINE_DAYS_COLUMN),
    )
    table.write_csv(paths["table"])
    paths["report"].write_text("\n".join(lines))
    print("\n".join(lines))
    figure(table=table, output_dir=arguments.output_dir)


if __name__ == "__main__":
    main()
