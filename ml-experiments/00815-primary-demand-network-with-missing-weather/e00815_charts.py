# ruff: noqa: D103, E501
"""Experiment 815: draw the result page's three figures from the report tables and stored forecasts.

Usage: `PYTHONPATH=<742 folder>:<668 folder>:<87 folder>:<this folder> python e00815_charts.py REPORT_DIR ARMS_DIR OUT_DIR`.
Colours come from `plotting.ocf_theme` (main data colours); arm C is today's fallback, A masks the weather, B masks it and fills a climatology.
"""

import csv
import sys
from pathlib import Path
from typing import Final

import altair as alt
import e00668_score_lib as lib  # ty: ignore[import-not-found]
import e00742_charts as e742  # ty: ignore[import-not-found]
import numpy as np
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
FAM: Final = {"whole": "Whole run missing", "cutoff": "Missing after a cut-off", "short": "Short run (cut at 120 h)", "full": "Full weather"}


def colour(*, title: str = "Arm") -> alt.Color:
    return alt.Color("arm:N", title=title, scale=alt.Scale(domain=ORDER, range=COLOURS), legend=alt.Legend(orient="top", columns=1, symbolType="circle", labelLimit=500, titleLimit=500))


def fig_scores(*, report: Path) -> alt.Chart:
    rows = []
    for r in csv.DictReader(open(report / "cells.csv")):
        c = float(r["c_score"])
        for arm, score in (("C", c), (r["arm"], c * (1 + float(r["diff_share"])))):
            rows.append({"arm": ARMS[arm], "family": FAM[r["family"]], "band": SHORT[BANDS.index(r["band"])], "score": score})
    d = pl.DataFrame(rows).unique(["arm", "family", "band"])
    base = alt.Chart(d).mark_point(filled=True, size=70, aria=False).encode(
        x=alt.X("band:N", title="Lead band (hours ahead)", sort=SHORT, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("arm:N", sort=ORDER),
        y=alt.Y("score:Q", title="CRPS (points; smaller is better)", scale=alt.Scale(domain=[0, 11])),
        color=colour(),
    )
    return base.properties(width=W / 1.6, height=170).facet(
        row=alt.Row("family:N", sort=list(FAM.values()), title=None, header=alt.Header(labelFontWeight="bold", labelAnchor="start", labelOrient="top")), spacing=14
    ).properties(title=alt.TitleParams(charts.wrapped(text="Masked rows: CRPS of each arm by pattern and lead band, six folds pooled; full-weather rows below for the cost of native handling", width=95), anchor="start"))


def fig_calibration(*, report: Path) -> alt.Chart:
    rows = []
    for r in csv.DictReader(open(report / "calibration.csv")):
        if r["family"] in ("whole", "full"):
            rows.append({"arm": ARMS[r["arm"]], "pattern": "Whole run missing" if r["family"] == "whole" else "Full weather", "band": SHORT[BANDS.index(r["band"])], "in90": float(r["in90"]) * 100, "width": float(r["width"])})
    d = pl.DataFrame(rows)
    dash = alt.Scale(domain=["Full weather", "Whole run missing"], range=[[1, 0], [5, 3]])
    def panel(field: str, title: str, dom: list[float]) -> alt.Chart:
        ch = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(filled=True, size=50), aria=False).encode(
            x=alt.X("band:N", title="Lead band (hours ahead)", sort=SHORT, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=dom)),
            color=colour(),
            strokeDash=alt.StrokeDash("pattern:N", title="Weather", scale=dash, legend=alt.Legend(orient="top", symbolStrokeWidth=2, symbolStrokeColor="black", symbolType="stroke", symbolFillColor="black", symbolSize=400, labelLimit=500)),
            detail="arm:N",
        )
        return ch.properties(width=W, height=190)
    a = panel("in90", "Readings inside the band (%); 90 is ideal", [50, 100])
    b = panel("width", "Band width (points of capacity)", [24, 33])
    return alt.vconcat(a, b, spacing=18).resolve_scale(color="shared", strokeDash="shared").properties(
        title=alt.TitleParams(charts.wrapped(text="Calibration and band width: solid lines are full weather, dashed lines are a whole run missing; six folds pooled", width=95), anchor="start")
    )


def fig_example(*, arms_dir: Path, out: Path) -> alt.Chart:
    ids = sorted(pl.read_parquet(lib.FOLDER / "series_capacity.parquet")["time_series_id"].to_list())
    cap = dict(pl.read_parquet(lib.FOLDER / "series_capacity.parquet").iter_rows())
    sid = ids[0]
    grid = lib.cleaned_grid(ids=[sid])
    month = "2026-01"
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    def load(arm: str, tag: str) -> pl.DataFrame:
        f = arms_dir / arm / "arms" / "k1_5w_sp1" / "work" / "fits" / tag / f"{month}_d0_s0.parquet"
        return pl.read_parquet(f).filter(pl.col("time_series_id") == sid)
    frames = []
    for arm, tag, label in (("C", "P5", "Full weather"), ("C", "P5-pat_whole", "Whole run missing"), ("A", "P5-pat_whole", "Whole run missing")):
        frames.append(load(arm, tag).with_columns(pl.lit(ARMS[arm]).alias("arm"), pl.lit(label).alias("weather")))
    d = pl.concat(frames)
    origin = sorted(d["power_fcst_init_time"].unique().to_list())[len(d["power_fcst_init_time"].unique()) // 2]
    d = d.filter(pl.col("power_fcst_init_time") == origin)
    vi = lib.grid_index(times=d["valid_time"])
    # the single-series grid has the series' row 0; actual power as a fraction of capacity
    d = d.with_columns(
        day=((pl.col("valid_time") - origin).dt.total_seconds() / 86400),
        actual=pl.Series((np.asarray(grid[0])[vi] if grid.ndim == 2 else np.asarray(grid)[vi]) / cap[sid]).cast(pl.Float64),
    )
    return d, sid, origin


def main() -> None:
    report, arms_dir, out = (Path(a) for a in sys.argv[1:4])
    e742.save(chart=fig_scores(report=report), name="scores_by_pattern", folder=out)
    e742.save(chart=fig_calibration(report=report), name="calibration_and_width", folder=out)


if __name__ == "__main__":
    main()
