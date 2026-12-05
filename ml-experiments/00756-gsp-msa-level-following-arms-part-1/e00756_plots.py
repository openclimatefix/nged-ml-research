"""Experiment 756: shared chart constants and the SVG writer of the gallery and the figures.

The grid supply points (series 28, Bicker Fen 132kV, and series 27, Walpole 132kV) are substations,
not metered generators, and PV_Live is public, so the charts name the series and may carry calendar
dates. Colours come from `plotting.ocf_theme`: the main data colours only, one per system, arm R in
Data Sky, and the readings in near-black.
"""

import subprocess
import textwrap
from pathlib import Path
from typing import Final

import altair as alt
import e00756_common as mine
from plotting import ocf_theme  # registers and enables the OCF theme

WIDTH: Final[int] = 680
"""`studies.charts.CONTENT_WIDTH_PX`, the width of the docs text column."""
PLOT_WIDTH: Final[int] = WIDTH - 90
TEXT_CHARACTERS: Final[int] = 112
"""Characters of a title or subtitle line that fit the plot area's width."""
MAX_SVG_BYTES: Final[int] = 500_000
SERIES_LABEL: Final[dict[int, str]] = {
    28: "Series 28 (Bicker Fen 132kV)",
    27: "Series 27 (Walpole 132kV)",
}
SYSTEM_COLOUR: Final[dict[str, str]] = {
    "Arm R (production)": ocf_theme.DATA_SKY,
    "M0 (axial attention)": ocf_theme.DATA_BLUE,
    "M1 (injected steps)": ocf_theme.BRAND_ORANGE,
    "M2 (night-level input)": ocf_theme.DATA_PURPLE,
    "M3 (PV_Live channel)": ocf_theme.DATA_GREEN,
}
"""Colour per system, in legend order."""
SYSTEM_LABEL: Final[dict[str, str]] = {
    "R": "Arm R (production)",
    "M0": "M0 (axial attention)",
    "M1": "M1 (injected steps)",
    "M2": "M2 (night-level input)",
    "M3": "M3 (PV_Live channel)",
}
READINGS_COLOUR: Final[str] = "#222222"
GREY: Final[str] = "#9A9A9A"
ZERO_RULE: Final[str] = "#666666"


def label_of(*, model: str) -> str:
    """Return the legend label of a model name such as `M1_avg`, `R_seed_3`, or `M0`."""
    return SYSTEM_LABEL[model.split("_", maxsplit=1)[0]]


def lines(*, text: str) -> list[str]:
    """Wrap a title or subtitle to the plot area's width, as a list of lines."""
    return textwrap.wrap(text, width=TEXT_CHARACTERS)


def title(*, main: str, sub: str = "") -> alt.Title:
    """Return a chart title whose lines are wrapped to the plot area's width."""
    return alt.Title(lines(text=main), subtitle=lines(text=sub) if sub else alt.Undefined)


def system_colour(*, domain: list[str]) -> alt.Color:
    """Return the colour encoding of systems, with the legend above the plot."""
    return alt.Color(
        "system:N",
        scale=alt.Scale(domain=domain, range=[SYSTEM_COLOUR[d] for d in domain]),
        title=None,
        legend=alt.Legend(orient="top", columns=3, labelLimit=0),
    )


SYSTEM_SHAPE: Final[dict[str, str]] = {
    "Arm R (production)": "square",
    "M0 (axial attention)": "circle",
    "M1 (injected steps)": "diamond",
    "M2 (night-level input)": "triangle-up",
    "M3 (PV_Live channel)": "cross",
}
"""Point shape per system, a backup to the colour."""
SYSTEM_DASH: Final[dict[str, list[int]]] = {
    "Arm R (production)": [1, 0],
    "M0 (axial attention)": [1, 0],
    "M1 (injected steps)": [1, 0],
    "M2 (night-level input)": [1, 0],
    "M3 (PV_Live channel)": [6, 3],
}
"""Line dash per system: M3 is dashed so that it stays visible where it overlies M0."""


def system_marks(*, domain: list[str]) -> dict[str, alt.Color | alt.Shape | alt.StrokeDash]:
    """Return the colour, shape, and dash encodings of systems, in one legend above the plot."""
    legend = alt.Legend(orient="top", columns=3, labelLimit=0, title=None)
    return {
        "color": alt.Color(
            "system:N",
            scale=alt.Scale(domain=domain, range=[SYSTEM_COLOUR[d] for d in domain]),
            legend=legend,
        ),
        "shape": alt.Shape(
            "system:N",
            scale=alt.Scale(domain=domain, range=[SYSTEM_SHAPE[d] for d in domain]),
            legend=legend,
        ),
        "strokeDash": alt.StrokeDash(
            "system:N",
            scale=alt.Scale(domain=domain, range=[SYSTEM_DASH[d] for d in domain]),
            legend=legend,
        ),
    }


def docs_dir() -> Path:
    """Return the docs folder of the experiment."""
    return mine.DOCS_DIR


def save(*, chart: alt.TopLevelMixin, out: Path, name: str, optimise: bool = True) -> Path:
    """Write the chart as SVG, optimise it with svgo, and check its size.

    Args:
        chart: The chart.
        out: The folder.
        name: The file name without its extension.
        optimise: Run `npx svgo@4 --multipass --precision=1 --final-newline` on the file.

    Returns:
        The file's path.

    Raises:
        ValueError: If the optimised file is over the 500 KB limit of the repository's hook.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    chart.save(path)
    if optimise:
        subprocess.run(
            [
                "npx",
                "--yes",
                "svgo@4",
                "--multipass",
                "--precision=1",
                "--final-newline",
                str(path),
            ],
            check=True,
            capture_output=True,
        )
    size = path.stat().st_size
    if size > MAX_SVG_BYTES:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {path} ({size:,} bytes)", flush=True)
    return path
