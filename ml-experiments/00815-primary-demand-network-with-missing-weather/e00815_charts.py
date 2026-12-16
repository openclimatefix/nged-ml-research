# ruff: noqa: D103, E501, PERF401
"""Experiment 815: draw the result page's three figures from the report tables and stored forecasts.

Usage:

```bash
PYTHONPATH=<742 folder>:<668 folder>:<87 folder>:<this folder> \
    python e00815_charts.py REPORT_DIR ARMS_DIR OUT_DIR
```

Colours come from `plotting.ocf_theme` (main data colours). Arm C is today's fallback, A masks the
weather, and B masks it and fills a climatology.
"""

import csv
import sys
from pathlib import Path
from typing import Final

import altair as alt
import e00668_score_lib as lib  # ty: ignore[import-not-found]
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
                    text="Masked rows: continuous ranked probability score (CRPS) of each arm by pattern and lead band, six folds pooled; the bottom panel shows full-weather rows, to check that masked training loses no skill",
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


PRIMARIES: Final = {"Primary P1": 7, "Primary P2": 13, "Primary P3": 24}
MONTH: Final = "2026-01"
ORIGIN: Final = "2026-01-16 09:00:00"
FULL_KEYS: Final = [
    "Observed",
    "Full weather: median",
    "Full weather: 5% to 95% band",
    "Whole run missing: median",
    "Whole run missing: 5% to 95% band",
]
KEY_COLOURS: Final = [ocf.BLACK_1, ocf.DATA_BLUE, "#9FB8FF", ocf.BRAND_ORANGE, "#FFB89A"]


def fig_examples(*, arms_dir: Path, ids: list[int]) -> list[tuple[str, alt.Chart]]:
    """One chart per Primary: the first week of one forecast, three arms, full weather against whole run missing."""
    cap_table = pl.read_parquet(lib.FOLDER / "series_capacity.parquet")
    cap = dict(
        zip(cap_table["time_series_id"].to_list(), cap_table["capacity"].to_list(), strict=True)
    )
    grid = lib.cleaned_grid(ids=sorted(cap))
    index = {t: i for i, t in enumerate(sorted(cap))}
    out = []
    for label, sid in PRIMARIES.items():
        frames = []
        for arm in "CAB":
            for tag, weather in (("P5", "Full weather"), ("P5-pat_whole", "Whole run missing")):
                f = (
                    arms_dir
                    / arm
                    / "arms"
                    / "k1_5w_sp1"
                    / "work"
                    / "fits"
                    / tag
                    / f"{MONTH}_d0_s0.parquet"
                )
                d = pl.read_parquet(f).filter(
                    (pl.col("time_series_id") == sid)
                    & (pl.col("power_fcst_init_time").dt.strftime("%Y-%m-%d %H:%M:%S") == ORIGIN)
                )
                frames.append(
                    d.with_columns(pl.lit(ARMS[arm]).alias("arm"), pl.lit(weather).alias("weather"))
                )
        d = pl.concat(frames)
        origin = d["power_fcst_init_time"][0]
        vi = lib.grid_index(times=d["valid_time"])
        actual = grid[index[sid], vi] / cap[sid]
        d = d.with_columns(
            day=(pl.col("valid_time") - origin).dt.total_seconds() / 86400,
            actual=pl.Series(actual),
            lo=(pl.col("q50") + 1.15 * (pl.col("q05") - pl.col("q50"))).cast(pl.Float64),
            hi=(pl.col("q50") + 1.15 * (pl.col("q95") - pl.col("q50"))).cast(pl.Float64),
        ).filter(pl.col("day") <= 7)
        long = []
        for weather in ("Full weather", "Whole run missing"):
            w = d.filter(pl.col("weather") == weather)
            long.append(
                w.select(
                    "arm",
                    "day",
                    pl.col("q50").cast(pl.Float64).alias("v"),
                    pl.lit(f"{weather}: median").alias("mark"),
                )
            )
            long.append(
                w.select(
                    "arm",
                    "day",
                    pl.col("lo"),
                    pl.col("hi"),
                    pl.lit(f"{weather}: 5% to 95% band").alias("mark"),
                )
            )
        obs = d.filter(pl.col("weather") == "Full weather").select(
            "arm",
            "day",
            pl.col("actual").cast(pl.Float64).alias("v"),
            pl.lit("Observed").alias("mark"),
        )
        lines = pl.concat([x for x in long if "v" in x.columns] + [obs], how="diagonal")
        bands = pl.concat([x for x in long if "lo" in x.columns], how="diagonal")
        line_keys = [FULL_KEYS[0], FULL_KEYS[1], FULL_KEYS[3]]
        band_keys = [FULL_KEYS[2], FULL_KEYS[4]]
        line_scale = alt.Scale(
            domain=line_keys, range=[KEY_COLOURS[0], KEY_COLOURS[1], KEY_COLOURS[3]]
        )
        band_scale = alt.Scale(domain=band_keys, range=[KEY_COLOURS[2], KEY_COLOURS[4]])
        x = alt.X(
            "day:Q",
            title="Days since the forecast was made",
            scale=alt.Scale(domain=[0, 7]),
            axis=alt.Axis(values=[0, 1, 2, 3, 4, 5, 6, 7]),
        )
        panels = []
        for k, arm_name in enumerate(ORDER):
            b_arm, l_arm = (
                bands.filter(pl.col("arm") == arm_name),
                lines.filter(pl.col("arm") == arm_name),
            )
            band_legend = (
                alt.Legend(
                    orient="top",
                    columns=1,
                    symbolType="square",
                    symbolOpacity=0.45,
                    labelLimit=500,
                    title=None,
                )
                if k == 0
                else None
            )
            line_legend = (
                alt.Legend(
                    orient="top",
                    columns=1,
                    symbolType="stroke",
                    symbolStrokeWidth=2,
                    labelLimit=500,
                    title=None,
                )
                if k == 0
                else None
            )
            band = (
                alt.Chart(b_arm)
                .mark_area(opacity=0.45, aria=False)
                .encode(
                    x=x,
                    y=alt.Y("lo:Q", title="Demand (fraction of capacity)"),
                    y2="hi:Q",
                    color=alt.Color("mark:N", scale=band_scale, legend=band_legend),
                )
            )
            line = (
                alt.Chart(l_arm)
                .mark_line(aria=False)
                .encode(
                    x=x,
                    y="v:Q",
                    color=alt.Color("mark:N", scale=line_scale, legend=line_legend),
                    strokeWidth=alt.condition(
                        alt.datum.mark == "Observed", alt.value(1.6), alt.value(1.1)
                    ),
                )
            )
            panels.append(
                alt.layer(band, line)
                .resolve_scale(color="independent")
                .properties(
                    width=W,
                    height=150,
                    title=alt.TitleParams(
                        arm_name, fontWeight="bold", anchor="start", fontSize=12, offset=4
                    ),
                )
            )
        panel = alt.vconcat(*panels, spacing=26).properties(
            title=alt.TitleParams(
                charts.wrapped(
                    text=f"{label}: one forecast, first 7 days, full weather against whole run missing",
                    width=95,
                ),
                anchor="start",
            )
        )
        out.append((f"example_{label[-2:].lower()}", panel))
    return out


def main() -> None:
    report, arms_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    e742.save(chart=fig_scores(report=report), name="scores_by_pattern", folder=out)
    e742.save(chart=fig_calibration(report=report), name="calibration_and_width", folder=out)
    for name, chart in fig_examples(arms_dir=arms_dir, ids=[]):
        e742.save(chart=chart, name=name, folder=out)


if __name__ == "__main__":
    main()
