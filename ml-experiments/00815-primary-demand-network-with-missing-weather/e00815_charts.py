# ruff: noqa: D103, E501, PERF401
"""Experiment 815: draw the result page's three figures from the report tables and stored forecasts.

Usage: `PYTHONPATH=<742 folder>:<668 folder>:<87 folder>:<this folder> python e00815_charts.py REPORT_DIR ARMS_DIR_UNUSED OUT_DIR`.
Colours come from `plotting.ocf_theme` (main data colours); arm C is today's fallback, A masks the weather, B masks it and fills a climatology.
"""

import csv
import sys
from pathlib import Path
from typing import Final

import altair as alt
import e00742_charts as e742  # ty: ignore[import-not-found]
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

W: Final = charts.CONTENT_WIDTH_PX - 90
ARMS: Final = {
    "C": "C: today's fallback (training-mean weather)",
    "A": "A: trained with masked weather",
    "B": "B: masked weather, climatology fill",
}
ORDER: Final = list(ARMS.values())
COLOURS: Final = [ocf.BLACK_1, ocf.DATA_BLUE, ocf.BRAND_ORANGE]
BANDS: Final = ["0-24", "24-72", "72-168", "168-339"]
SHORT: Final = ["0 to 24 h", "24 to 72 h", "72 to 168 h", "168 to 339 h"]
FAM: Final = {
    "whole": "Whole run missing",
    "cutoff": "Missing after a cut-off",
    "short": "Short run (cut at 120 h)",
    "full": "Full weather",
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def colour(*, title: str = "Arm") -> alt.Color:
    return alt.Color(
        "arm:N",
        title=title,
        scale=alt.Scale(domain=ORDER, range=COLOURS),
        legend=alt.Legend(
            orient="top", columns=1, symbolType="circle", labelLimit=500, titleLimit=500
        ),
    )


def fig_scores(*, report: Path) -> alt.Chart:
    rows = []
    for r in _read(report / "cells.csv"):
        c = float(r["c_score"])
        for arm, score in (("C", c), (r["arm"], c * (1 + float(r["diff_share"])))):
            rows.append(
                {
                    "arm": ARMS[arm],
                    "family": FAM[r["family"]],
                    "band": SHORT[BANDS.index(r["band"])],
                    "score": score,
                }
            )
    d = pl.DataFrame(rows).unique(["arm", "family", "band"])
    base = (
        alt.Chart(d)
        .mark_point(filled=True, size=70, aria=False)
        .encode(
            x=alt.X(
                "band:N", title="Lead band (hours ahead)", sort=SHORT, axis=alt.Axis(labelAngle=0)
            ),
            xOffset=alt.XOffset("arm:N", sort=ORDER),
            y=alt.Y(
                "score:Q", title="CRPS (points; smaller is better)", scale=alt.Scale(domain=[0, 11])
            ),
            color=colour(),
        )
    )
    return (
        base.properties(width=W / 1.6, height=170)
        .facet(
            row=alt.Row(
                "family:N",
                sort=list(FAM.values()),
                title=None,
                header=alt.Header(labelFontWeight="bold", labelAnchor="start", labelOrient="top"),
            ),
            spacing=14,
        )
        .properties(
            title=alt.TitleParams(
                charts.wrapped(
                    text="Masked rows: CRPS of each arm by pattern and lead band, six folds pooled; full-weather rows below for the cost of native handling",
                    width=95,
                ),
                anchor="start",
            )
        )
    )


def fig_calibration(*, report: Path) -> alt.Chart:
    rows = []
    for r in _read(report / "calibration.csv"):
        if r["family"] in ("whole", "full"):
            rows.append(
                {
                    "arm": ARMS[r["arm"]],
                    "pattern": "Whole run missing" if r["family"] == "whole" else "Full weather",
                    "band": SHORT[BANDS.index(r["band"])],
                    "in90": float(r["in90"]) * 100,
                    "width": float(r["width"]),
                }
            )
    d = pl.DataFrame(rows)
    dash = alt.Scale(domain=["Full weather", "Whole run missing"], range=[[1, 0], [5, 3]])

    def panel(field: str, title: str, dom: list[float]) -> alt.Chart:
        ch = (
            alt.Chart(d)
            .mark_line(point=alt.OverlayMarkDef(filled=True, size=50), aria=False)
            .encode(
                x=alt.X(
                    "band:N",
                    title="Lead band (hours ahead)",
                    sort=SHORT,
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=dom)),
                color=colour(),
                strokeDash=alt.StrokeDash(
                    "pattern:N",
                    title="Weather",
                    scale=dash,
                    legend=alt.Legend(
                        orient="top",
                        symbolStrokeWidth=2,
                        symbolStrokeColor="black",
                        symbolType="stroke",
                        symbolFillColor="black",
                        symbolSize=400,
                        labelLimit=500,
                    ),
                ),
                detail="arm:N",
            )
        )
        return ch.properties(width=W, height=190)

    a = panel("in90", "Readings inside the band (%); 90 is ideal", [50, 100])
    b = panel("width", "Band width (points of capacity)", [24, 33])
    return (
        alt.vconcat(a, b, spacing=18)
        .resolve_scale(color="shared", strokeDash="shared")
        .properties(
            title=alt.TitleParams(
                charts.wrapped(
                    text="Calibration and band width: solid lines are full weather, dashed lines are a whole run missing; six folds pooled",
                    width=95,
                ),
                anchor="start",
            )
        )
    )


def main() -> None:
    report, out = Path(sys.argv[1]), Path(sys.argv[3])
    e742.save(chart=fig_scores(report=report), name="scores_by_pattern", folder=out)
    e742.save(chart=fig_calibration(report=report), name="calibration_and_width", folder=out)


if __name__ == "__main__":
    main()
