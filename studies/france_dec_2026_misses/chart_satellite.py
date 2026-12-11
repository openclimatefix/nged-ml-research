"""Draw the satellite-image figure: France on a clear winter day and on 6, 7, and 8 December 2026.

Run (the final run writes to the study's `figures` folder):

```bash
uv run python studies/france_dec_2026_misses/chart_satellite.py \
    --data-dir "$S/inputs/satellite" --output-dir "$S/figures"
```

The images come from `fetch_satellite.py`, which writes the JPEG files, the country outlines, and
`lineage_satellite.json` into `--data-dir`. The figure is a photographic image grid, so it is drawn
with Matplotlib rather than Altair, which cannot place raster images well. It is drawn
`CONTENT_WIDTH_PX` wide at 100 pixels per inch, then written as a PNG at twice that resolution and
as a JPEG for committing: the PNG of four photographs is far over the 500 KB limit that
`check-added-large-files` enforces.
"""

import argparse
import json
import textwrap
from datetime import date
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D
from studies.charts import CONTENT_WIDTH_PX

FIGURE_BASENAME: Final[str] = "fig_satellite"
DPI_NOMINAL: Final[int] = 100
SAVE_SCALE: Final[int] = 2
JPEG_QUALITY: Final[int] = 80
FIGURE_WIDTH_IN: Final[float] = CONTENT_WIDTH_PX / DPI_NOMINAL
MARGIN_IN: Final[float] = 0.05
PANEL_GAP_IN: Final[float] = 0.08
LABEL_HEIGHT_IN: Final[float] = 0.36
ROW_GAP_IN: Final[float] = 0.08
TITLE_BLOCK_IN: Final[float] = 1.12
LEGEND_BLOCK_IN: Final[float] = 0.28
CREDIT_BLOCK_IN: Final[float] = 0.3
FRANCE_COLOUR: Final[str] = "#FF4901"
"""OCF Brand Orange, for France's border."""
NEIGHBOUR_COLOUR: Final[str] = "#2B2B2B"
TITLE: Final[str] = "Cloud over France on 6, 7, and 8 December 2026, beside a clearer winter day"
SUBTITLE: Final[str] = (
    "True-colour photographs of mainland France and Corsica from a polar-orbiting satellite. "
    "White or pale grey is cloud (snow, in the Alps and Pyrenees); green, brown, and dark blue "
    "are land and sea. Each image is the mosaic of that day's passes, mostly in the early "
    "afternoon (about 12:30 to 14:00 UTC). The clear day is the one with the highest mean "
    "solar output in the 14 days before 6 December."
)
PANEL_NOTE: Final[str] = "Mean solar output, whole day: {gigawatts:.1f} GW"
CREDIT_TEMPLATE: Final[str] = (
    "Imagery: NASA Worldview / GIBS, {instrument}. Country outlines: Natural Earth. "
    "Solar output: RTE eCO2mix, real-time national data, mean over the UTC day."
)
INSTRUMENTS: Final[dict[str, str]] = {
    "VIIRS_NOAA20": "VIIRS on NOAA-20",
    "VIIRS_NOAA21": "VIIRS on NOAA-21",
    "VIIRS_SNPP": "VIIRS on Suomi NPP",
    "MODIS_Terra": "MODIS on Terra",
    "MODIS_Aqua": "MODIS on Aqua",
}


def instrument_name(*, layer: str) -> str:
    """The instrument and satellite behind a GIBS layer name."""
    for prefix, name in INSTRUMENTS.items():
        if layer.startswith(prefix):
            return name
    raise ValueError(f"unknown layer {layer}")


def panel_title(*, record: dict) -> tuple[str, str]:
    """The bold date line and the grey note line above one image."""
    day = date.fromisoformat(record["day"])
    date_line = f"{day:%A} {day.day} {day:%B %Y}"
    solar = record.get("solar_daily_mean_mw")
    note = PANEL_NOTE.format(gigawatts=solar / 1000) if solar is not None else ""
    if record["role"] != "event":
        note = f"Clear winter day, for contrast. {note}"
    return date_line, note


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
                linewidth=0.9 if is_france else 0.5,
                alpha=1.0 if is_france else 0.7,
                zorder=3 if is_france else 2,
            )


def draw_figure(*, lineage: dict, data_dir: Path) -> Figure:
    """Lay out the title, key, four image panels, and credit line."""
    if not lineage["complete"]:
        raise ValueError("the lineage file says the fetch is incomplete")
    records = sorted(lineage["images"], key=lambda record: record["day"])
    west, south, east, north = lineage["bbox_west_south_east_north"]
    outline = json.loads((data_dir / "outline_countries.geojson").read_text())

    panel_width = (FIGURE_WIDTH_IN - 2 * MARGIN_IN - PANEL_GAP_IN) / 2
    panel_height = panel_width * (north - south) / (east - west)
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
    subtitle_lines = textwrap.wrap(SUBTITLE, width=122)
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
        fontsize=7.5,
        va="top",
        color="#333333",
    )
    handles = [
        Line2D([], [], color=FRANCE_COLOUR, linewidth=1.5, label="France's border and coast"),
        Line2D(
            [],
            [],
            color=NEIGHBOUR_COLOUR,
            linewidth=1.0,
            alpha=0.7,
            label="Neighbouring countries' borders and coasts",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(MARGIN_IN / FIGURE_WIDTH_IN, fraction_y(TITLE_BLOCK_IN)),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handlelength=2.5,
        borderaxespad=0,
    )

    for index, record in enumerate(records):
        row, column = divmod(index, 2)
        left = MARGIN_IN + column * (panel_width + PANEL_GAP_IN)
        top = TITLE_BLOCK_IN + LEGEND_BLOCK_IN + row * (LABEL_HEIGHT_IN + panel_height + ROW_GAP_IN)
        date_line, note = panel_title(record=record)
        fig.text(
            left / FIGURE_WIDTH_IN,
            fraction_y(top + 0.03),
            date_line,
            fontsize=8,
            fontweight="bold",
            va="top",
        )
        fig.text(
            left / FIGURE_WIDTH_IN,
            fraction_y(top + 0.19),
            note,
            fontsize=7,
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
                width=130,
            )
        ),
        fontsize=6.5,
        va="top",
        color="#555555",
    )
    return fig


def write_figure(*, fig: Figure, output_dir: Path) -> list[Path]:
    """Write the PNG preview and the JPEG for committing, returning both paths."""
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{FIGURE_BASENAME}.png"
    jpeg_path = output_dir / f"{FIGURE_BASENAME}.jpg"
    fig.savefig(png_path, dpi=DPI_NOMINAL * SAVE_SCALE, facecolor="white")
    with Image.open(png_path) as image:
        image.convert("RGB").save(jpeg_path, quality=JPEG_QUALITY, optimize=True)
    return [png_path, jpeg_path]


def main() -> None:
    """Read the fetched images and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    lineage = json.loads((args.data_dir / "lineage_satellite.json").read_text())
    fig = draw_figure(lineage=lineage, data_dir=args.data_dir)
    for path in write_figure(fig=fig, output_dir=args.output_dir):
        print(f"{path}: {path.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
