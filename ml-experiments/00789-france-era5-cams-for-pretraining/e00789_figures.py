r"""Draw the figures of experiment 789's write-up from the validation tables.

Reads `validation/era5_minus_stations_by_month.parquet`, the population-weighted ERA5 and CAMS
tables, and writes SVG files beside the write-up in
`docs/ml-experiments/00789-france-era5-cams-for-pretraining/`. All the data are public ERA5, CAMS,
and station weather, so no figure needs anonymising.

    PYTHONPATH=ml-experiments/00789-france-era5-cams-for-pretraining uv run --no-sync python \
      ml-experiments/00789-france-era5-cams-for-pretraining/e00789_figures.py
"""

from pathlib import Path
from typing import Final

import altair as alt
import e00789_common as common
import plotting.ocf_theme as ocf
import polars as pl
from studies.charts import CONTENT_WIDTH_PX

DOCS_DIR: Final[Path] = Path("docs/ml-experiments/00789-france-era5-cams-for-pretraining")
VALIDATION_DIR: Final[Path] = common.DATA_DIR / "validation"
FRANCE_COLOUR: Final[str] = ocf.DATA_BLUE
REGION_COLOUR: Final[str] = ocf.BRAND_ORANGE
ERA5_COLOUR: Final[str] = ocf.DATA_BLUE
CAMS_COLOUR: Final[str] = ocf.BRAND_ORANGE
PLOT_WIDTH_PX: Final[int] = CONTENT_WIDTH_PX - 70
PLOT_HEIGHT_PX: Final[int] = 220
AUVERGNE_RHONE_ALPES: Final[str] = "84"


def temperature_bias_chart() -> alt.Chart:
    """Draw the monthly mean of ERA5 minus station temperature for France and region 84."""
    frame = (
        pl.read_parquet(VALIDATION_DIR / "era5_minus_stations_by_month.parquet")
        .filter(pl.col("series_id").is_in(["FR", AUVERGNE_RHONE_ALPES]))
        .with_columns(
            series=pl.when(pl.col("series_id") == "FR")
            .then(pl.lit("France, population-weighted"))
            .otherwise(pl.lit("Auvergne-Rhône-Alpes (INSEE region 84)")),
            month=pl.col("month").dt.replace_time_zone(None),
        )
    )
    labels = ["France, population-weighted", "Auvergne-Rhône-Alpes (INSEE region 84)"]
    colour = alt.Color(
        "series:N",
        title=None,
        scale=alt.Scale(domain=labels, range=[FRANCE_COLOUR, REGION_COLOUR]),
        legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=3, labelLimit=600),
    )
    lines = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]  # upstream ty bug astral-sh/ty#2520
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("month:T", title="Month (UTC)", axis=alt.Axis(format="%Y", tickCount=12)),
            y=alt.Y(
                "temperature_bias_c:Q",
                title="ERA5 minus stations (°C; 0 is no bias)",
                scale=alt.Scale(domain=[-4, 1]),
            ),
            color=colour,
        )
    )
    zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color=ocf.GREY_2).encode(y="y:Q")  # ty: ignore[missing-attribute]  # upstream ty bug astral-sh/ty#2520
    return (zero + lines).properties(
        width=PLOT_WIDTH_PX,
        height=PLOT_HEIGHT_PX,
        title=alt.TitleParams(
            "ERA5 2 m temperature is slightly colder than the stations' mean, and much colder"
            " in the mountain region",
            subtitle=(
                "Monthly mean of ERA5 minus experiment 778's station temperature, in °C,"
                " January 2015 to December 2026."
            ),
            anchor="start",
            fontSize=13,
            subtitleFontSize=11,
        ),
    )


def hour_of_day_chart() -> alt.Chart:
    """Draw the mean solar radiation by UTC hour of the day, ERA5 against hourly CAMS."""
    era5 = (
        pl.read_parquet(common.TABLES_DIR / "era5_population_weighted.parquet")
        .filter(pl.col("series_id") == "FR")
        .group_by(hour=pl.col("time").dt.hour())
        .agg(value=pl.col("ssrd_w_m2").mean())
        .with_columns(
            source=pl.lit(
                "ERA5 downward short-wave radiation, mean over the hour ending at the stamp"
            )
        )
    )
    cams = (
        pl.read_parquet(common.TABLES_DIR / "cams15_population_weighted.parquet")
        .filter(pl.col("series_id") == "FR")
        .with_columns(
            hour_end=pl.col("time").dt.offset_by("-1us").dt.truncate("1h").dt.offset_by("1h")
        )
        .group_by("hour_end")
        .agg(pl.col("ghi_w_m2").mean(), pl.len().alias("steps"))
        .filter(pl.col("steps") == 4)
        .group_by(hour=pl.col("hour_end").dt.hour())
        .agg(value=pl.col("ghi_w_m2").mean())
        .with_columns(source=pl.lit("CAMS global horizontal irradiance (mean of the four steps)"))
    )
    frame = pl.concat([era5, cams.select(era5.columns)]).filter(pl.col("hour").is_between(4, 20))
    labels = frame["source"].unique(maintain_order=True).to_list()
    return (
        alt.Chart(frame)  # ty: ignore[missing-attribute]  # upstream ty bug astral-sh/ty#2520
        .mark_line(strokeWidth=2, point=True)
        .encode(
            x=alt.X(
                "hour:Q",
                title="Hour of the day (UTC, the end of the hour)",
                scale=alt.Scale(domain=[4, 20]),
                axis=alt.Axis(values=[4, 8, 12, 16, 20]),
            ),
            y=alt.Y("value:Q", title="Mean flux (W/m²)"),
            color=alt.Color(
                "source:N",
                title=None,
                scale=alt.Scale(domain=labels, range=[ERA5_COLOUR, CAMS_COLOUR]),
                legend=alt.Legend(
                    orient="top",
                    direction="vertical",
                    symbolStrokeWidth=3,
                    labelLimit=600,
                ),
            ),
        )
        .properties(
            width=PLOT_WIDTH_PX,
            height=PLOT_HEIGHT_PX,
            title=alt.TitleParams(
                "ERA5 and CAMS agree on the shape and the hour of the day's solar peak",
                subtitle=(
                    "France, population-weighted, mean over 2015 to 2026. Hours 4 to 20 UTC only;"
                    " the other hours are dark."
                ),
                anchor="start",
                fontSize=13,
                subtitleFontSize=11,
            ),
        )
    )


def main() -> None:
    """Write both figures as SVG."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    temperature_bias_chart().save(DOCS_DIR / "temperature_bias_by_month.svg")
    hour_of_day_chart().save(DOCS_DIR / "solar_by_hour_of_day.svg")


if __name__ == "__main__":
    main()
