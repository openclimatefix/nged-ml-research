"""Draw the satellite-image figure: France on a clear winter day and on 6, 7, and 8 December 2026.

Run (the final run writes to the study's `figures` folder):

```bash
uv run python studies/france_dec_2026_misses/chart_satellite.py \
    --data-dir "$S/inputs/satellite" --entsoe-hourly "$S/entsoe_hourly.parquet" \
    --output-dir "$S/figures"
```

The images come from `fetch_satellite.py`, which writes the JPEG files, the country outlines, and
`lineage_satellite.json` into `--data-dir`. The solar output above each image is the mean, over the
page's midday hours (`MIDDAY_HOURS`, the hours starting 10:00 to 14:00 UTC), of the ENTSO-E
Transparency Platform's copy of RTE's day-ahead forecast and measured output, read from
`--entsoe-hourly`, so the figure's numbers match the headline figure's. The figure is a
photographic image grid, so it is drawn with Matplotlib rather than Altair, which cannot place
raster images well. It is drawn
`CONTENT_WIDTH_PX` wide at 100 pixels per inch, then written as a preview PNG at twice that
resolution and as a JPEG for committing: the PNG of four photographs is far over the 500 KB limit
that `check-added-large-files` enforces, so only the JPEG (under 400 KB) is committed.
"""

import argparse
import json
import math
import textwrap
from datetime import date
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from france_demand_shared import MIDDAY_HOURS
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D
from studies.charts import CONTENT_WIDTH_PX

FIGURE_BASENAME: Final[str] = "fig_satellite"
PREVIEW_BASENAME: Final[str] = "fig_satellite_preview"
JPEG_MAX_KB: Final[int] = 380
"""The committed JPEG must stay under 400 KB."""
JPEG_MIN_QUALITY: Final[int] = 40
DPI_NOMINAL: Final[int] = 100
SAVE_SCALE: Final[int] = 2
JPEG_QUALITY: Final[int] = 80
FIGURE_WIDTH_IN: Final[float] = CONTENT_WIDTH_PX / DPI_NOMINAL
MARGIN_IN: Final[float] = 0.05
PANEL_GAP_IN: Final[float] = 0.08
LABEL_HEIGHT_IN: Final[float] = 0.68
ROW_GAP_IN: Final[float] = 0.08
TITLE_BLOCK_IN: Final[float] = 1.4
LEGEND_BLOCK_IN: Final[float] = 0.28
CREDIT_BLOCK_IN: Final[float] = 0.55
FRANCE_LINE_WIDTH: Final[float] = 1.2
NEIGHBOUR_LINE_WIDTH: Final[float] = 0.7
NEIGHBOUR_ALPHA: Final[float] = 0.7
FRANCE_COLOUR: Final[str] = "#FF4901"
"""OCF Brand Orange, for France's border."""
NEIGHBOUR_COLOUR: Final[str] = "#2B2B2B"
TITLE: Final[str] = (
    "Cloud over France on 6, 7, and 8 December 2026, beside a clearer day in late November"
)
SUBTITLE: Final[str] = (
    "True-colour photographs of mainland France and Corsica from a polar-orbiting satellite. "
    "White is cloud; snow on the Alps and Pyrenees is white too. Each image is the mosaic of "
    "that day's passes, mostly in the early afternoon (about 12:30 to 14:00 UTC, Coordinated "
    "Universal Time). The clearer day is the day, of the 14 before 6 December, with the largest "
    "mean national solar output over the whole day in RTE's real-time éCO2mix data. Above each "
    "image: "
    "RTE's day-ahead forecast of national solar output, published the day before, and the measured "
    "output, both as means of the hours starting 10:00 to 14:00 UTC."
)
PANEL_NOTE: Final[str] = "RTE day-ahead forecast {forecast:.1f} GW, measured {measured:.1f} GW"
PANEL_NOTE_WINDOW: Final[str] = "(mean of the hours starting 10:00 to 14:00 UTC)"
CONTRAST_NOTE: Final[str] = "Clearer late-November day, for contrast"
CREDIT_TEMPLATE: Final[str] = (
    "Imagery: NASA Global Imagery Browse Services (GIBS), {instrument}. Country outlines: Natural "
    "Earth. Solar output: RTE's day-ahead forecast and measured output, via the ENTSO-E "
    "(European Network of Transmission System Operators for Electricity) Transparency Platform."
)
INSTRUMENTS: Final[dict[str, str]] = {
    "VIIRS_NOAA20": "the Visible Infrared Imaging Radiometer Suite (VIIRS) on NOAA-20",
    "VIIRS_NOAA21": "the Visible Infrared Imaging Radiometer Suite (VIIRS) on NOAA-21",
    "VIIRS_SNPP": "the Visible Infrared Imaging Radiometer Suite (VIIRS) on Suomi NPP",
    "MODIS_Terra": "MODIS on Terra",
    "MODIS_Aqua": "MODIS on Aqua",
}


def instrument_name(*, layer: str) -> str:
    """The instrument and satellite behind a GIBS layer name."""
    for prefix, name in INSTRUMENTS.items():
        if layer.startswith(prefix):
            return name
    raise ValueError(f"unknown layer {layer}")


def midday_solar(*, entsoe_hourly: Path) -> dict[date, tuple[float, float]]:
    """Each day's midday mean of RTE's day-ahead solar forecast and of measured solar output (GW).

    Args:
        entsoe_hourly: The hourly ENTSO-E table, with columns `time` (naive UTC, hour start),
            `solar_da_gw`, and `solar_actual_gw`.

    Returns:
        For each UTC date, the mean forecast and the mean measured output over `MIDDAY_HOURS`.
    """
    daily = (
        pl.read_parquet(entsoe_hourly)
        .filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
        .group_by(pl.col("time").dt.date().alias("day"))
        .agg(pl.col("solar_da_gw").mean(), pl.col("solar_actual_gw").mean(), pl.len().alias("n"))
    )
    return {
        row["day"]: (row["solar_da_gw"], row["solar_actual_gw"])
        for row in daily.iter_rows(named=True)
        if row["n"] == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1
    }


def panel_title(*, record: dict, solar: dict[date, tuple[float, float]]) -> tuple[str, str, str]:
    """The bold date line, the forecast-and-measured line, and the contrast line above one image."""
    day = date.fromisoformat(record["day"])
    date_line = f"{day:%A} {day.day} {day:%B %Y}"
    forecast, measured = solar[day]
    note = PANEL_NOTE.format(forecast=forecast, measured=measured)
    contrast = CONTRAST_NOTE if record["role"] != "event" else ""
    return date_line, note, contrast


def draw_outlines(*, ax: plt.Axes, outline: dict) -> None:
    """Draw each country's outline, France's in orange and the others' in dark grey."""
    for feature in outline["features"]:
        is_france = feature["properties"]["name"] == "France"
        for polygon in feature["geometry"]["coordinates"]:
            ring = polygon[0]
            ax.plot(
                [point[0] for point in ring],
                [point[1] for point in ring],
                color=FRANCE_COLOUR if is_france else NEIGHBOUR_COLOUR,
                linewidth=FRANCE_LINE_WIDTH if is_france else NEIGHBOUR_LINE_WIDTH,
                alpha=1.0 if is_france else NEIGHBOUR_ALPHA,
                zorder=3 if is_france else 2,
            )


def draw_figure(*, lineage: dict, data_dir: Path, solar: dict[date, tuple[float, float]]) -> Figure:
    """Lay out the title, key, four image panels, and credit line."""
    if not lineage["complete"]:
        raise ValueError("the lineage file says the fetch is incomplete")
    records = sorted(lineage["images"], key=lambda record: record["day"])
    west, south, east, north = lineage["bbox_west_south_east_north"]
    outline = json.loads((data_dir / "outline_countries.geojson").read_text())

    panel_width = (FIGURE_WIDTH_IN - 2 * MARGIN_IN - PANEL_GAP_IN) / 2
    panel_height = (
        panel_width
        * (north - south)
        / ((east - west) * math.cos(math.radians((south + north) / 2)))
    )
    n_rows = -(-len(records) // 2)
    figure_height = (
        TITLE_BLOCK_IN
        + LEGEND_BLOCK_IN
        + n_rows * (LABEL_HEIGHT_IN + panel_height)
        + (n_rows - 1) * ROW_GAP_IN
        + CREDIT_BLOCK_IN
    )
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, figure_height), dpi=DPI_NOMINAL)
    fig.patch.set_facecolor("white")

    def fraction_y(inches_from_top: float) -> float:
        return 1 - inches_from_top / figure_height

    title_lines = textwrap.wrap(TITLE, width=70)
    subtitle_lines = textwrap.wrap(SUBTITLE, width=105)
    fig.text(
        MARGIN_IN / FIGURE_WIDTH_IN,
        fraction_y(0.08),
        "\n".join(title_lines),
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    fig.text(
        MARGIN_IN / FIGURE_WIDTH_IN,
        fraction_y(0.08 + 0.2 * len(title_lines)),
        "\n".join(subtitle_lines),
        fontsize=8.5,
        va="top",
        color="#333333",
    )
    handles = [
        Line2D(
            [],
            [],
            color=FRANCE_COLOUR,
            linewidth=FRANCE_LINE_WIDTH,
            label="France's border and coast",
        ),
        Line2D(
            [],
            [],
            color=NEIGHBOUR_COLOUR,
            linewidth=NEIGHBOUR_LINE_WIDTH,
            alpha=NEIGHBOUR_ALPHA,
            label="Neighbouring countries' borders and coasts",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(MARGIN_IN / FIGURE_WIDTH_IN, fraction_y(TITLE_BLOCK_IN)),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=2.5,
        borderaxespad=0,
    )

    for index, record in enumerate(records):
        row, column = divmod(index, 2)
        left = MARGIN_IN + column * (panel_width + PANEL_GAP_IN)
        top = TITLE_BLOCK_IN + LEGEND_BLOCK_IN + row * (LABEL_HEIGHT_IN + panel_height + ROW_GAP_IN)
        date_line, note, contrast = panel_title(record=record, solar=solar)
        fig.text(
            left / FIGURE_WIDTH_IN,
            fraction_y(top + 0.03),
            date_line,
            fontsize=9,
            fontweight="bold",
            va="top",
        )
        fig.text(
            left / FIGURE_WIDTH_IN,
            fraction_y(top + 0.2),
            note,
            fontsize=8,
            va="top",
            color="#333333",
        )
        fig.text(
            left / FIGURE_WIDTH_IN,
            fraction_y(top + 0.36),
            PANEL_NOTE_WINDOW,
            fontsize=8,
            va="top",
            color="#333333",
        )
        fig.text(
            left / FIGURE_WIDTH_IN,
            fraction_y(top + 0.52),
            contrast,
            fontsize=8,
            va="top",
            color="#333333",
        )
        ax = fig.add_axes(
            (
                left / FIGURE_WIDTH_IN,
                fraction_y(top + LABEL_HEIGHT_IN + panel_height),
                panel_width / FIGURE_WIDTH_IN,
                panel_height / figure_height,
            )
        )
        ax.imshow(
            imread(data_dir / record["file"]),
            extent=(west, east, south, north),
            aspect="auto",
            interpolation="antialiased",
            zorder=1,
        )
        draw_outlines(ax=ax, outline=outline)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#888888")
            spine.set_linewidth(0.5)

    fig.text(
        MARGIN_IN / FIGURE_WIDTH_IN,
        fraction_y(figure_height - CREDIT_BLOCK_IN + 0.08),
        "\n".join(
            textwrap.wrap(
                CREDIT_TEMPLATE.format(instrument=instrument_name(layer=lineage["selected_layer"])),
                width=110,
            )
        ),
        fontsize=8,
        va="top",
        color="#555555",
    )
    return fig


def write_figure(*, fig: Figure, output_dir: Path) -> list[Path]:
    """Write the PNG preview and the JPEG for committing, returning both paths.

    The JPEG quality drops in steps of 5 from `JPEG_QUALITY` until the file is under `JPEG_MAX_KB`.

    Args:
        fig: The finished figure.
        output_dir: The folder to write into, created if missing.

    Returns:
        The preview PNG path and the JPEG path.
    """
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{PREVIEW_BASENAME}.png"
    jpeg_path = output_dir / f"{FIGURE_BASENAME}.jpg"
    fig.savefig(png_path, dpi=DPI_NOMINAL * SAVE_SCALE, facecolor="white")
    with Image.open(png_path) as image:
        rgb = image.convert("RGB")
    quality = JPEG_QUALITY
    while True:
        rgb.save(jpeg_path, quality=quality, optimize=True)
        if jpeg_path.stat().st_size <= JPEG_MAX_KB * 1000 or quality <= JPEG_MIN_QUALITY:
            break
        quality -= 5
    print(f"JPEG quality {quality}")
    return [png_path, jpeg_path]


def main() -> None:
    """Read the fetched images and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--entsoe-hourly", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    lineage = json.loads((args.data_dir / "lineage_satellite.json").read_text())
    solar = midday_solar(entsoe_hourly=args.entsoe_hourly)
    for day, (forecast, measured) in sorted(solar.items()):
        if day.isoformat() in {record["day"] for record in lineage["images"]}:
            print(f"{day}: forecast {forecast:.2f} GW, measured {measured:.2f} GW")
    fig = draw_figure(lineage=lineage, data_dir=args.data_dir, solar=solar)
    for path in write_figure(fig=fig, output_dir=args.output_dir):
        print(f"{path}: {path.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
