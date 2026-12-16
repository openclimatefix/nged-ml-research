"""Draw experiment 816's example-forecast chart from the held-out scored files.

The month and the farm of the example come from `example_choice.json` in the private data folder
(keys `month` as `YYYY-MM` and `farm_index` as a position in the sorted site list), so that no
calendar date sits beside a farm label in this public script.

The chart shows one run's 7-day forecast of one farm in one held-out month, for arm R and arm Z at
their own k, with the median, the 5-95% band, and the reading. Output is normalised power (a share
of the farm's capacity scale), the axis is the day of the forecast with no calendar dates, and the
farm carries experiment 784's anonymised label.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Final

import altair as alt
import e00811_report as report_811  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_scoring as scoring  # ty: ignore[import-not-found]
import e00816_common as paths
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import wind_sites

OUT_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs/ml-experiments" / paths.SLUG
WIDTH_PX: Final[int] = 700


def example_chart() -> alt.TopLevelMixin:
    """Return one farm's 7-day forecast from one run, arm R above arm Z."""
    scored = paths.DATA_DIR / "scored"
    rows = pl.read_parquet(scored / "rows.parquet")
    sites = wind_sites().sort("site")
    labels = report_811.farm_labels(sites_frame=sites)
    choice = json.loads((paths.DATA_DIR / "example_choice.json").read_text())
    site = sites["site"][int(choice["farm_index"])]
    frame = rows.with_row_index("i").filter(
        (pl.col("site") == site)
        & (pl.col("month") == choice["month"])
        & (pl.col("lead_run_hours") <= 12 + 7 * 24)
    )
    run = (pl.col("valid_time") - pl.duration(hours=pl.col("lead_run_hours"))).alias("run")
    frame = frame.filter(run == frame.select(run)["run"].min())
    day = (frame["lead_run_hours"].to_numpy() - 12.0) / 24.0 + 1.0
    panels = []
    for name, title in (
        ("R_kown", "Trained on raw power (arm R)"),
        ("Z_kown", "Idle targets set to zero (arm Z)"),
    ):
        fcst = np.load(scored / f"{name}.npy")[frame["i"].to_numpy()]
        data = pl.DataFrame(
            {
                "day": day,
                "q05": 100 * fcst[:, scoring.Q05],
                "q50": 100 * fcst[:, scoring.Q50],
                "q95": 100 * fcst[:, scoring.Q95],
                "reading": 100 * frame["raw"].to_numpy(),
            }
        )
        x = alt.X("day:Q", title="Day of the forecast", scale=alt.Scale(domain=[1, 8], nice=False))
        lines = alt.Color(
            "kind:N",
            scale=alt.Scale(
                domain=["Median forecast", "Reading"], range=[ocf.DATA_BLUE, ocf.BLACK_1]
            ),
            legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=3),
        )
        fill = alt.Fill(
            "kind:N",
            scale=alt.Scale(domain=["5-95% band"], range=[ocf.DATA_BLUE_LIGHT]),
            legend=alt.Legend(title=None, orient="top", symbolType="square", symbolOpacity=0.6),
        )
        band = (
            alt.Chart(data.with_columns(kind=pl.lit("5-95% band")))
            .mark_area(opacity=0.6, aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=x,
                y=alt.Y(
                    "q05:Q",
                    title="Output (% of capacity)",
                    scale=alt.Scale(domain=[0, 105], nice=False),
                ),
                y2="q95:Q",
                fill=fill,
            )
        )
        median = (
            alt.Chart(data.with_columns(kind=pl.lit("Median forecast")))
            .mark_line(strokeWidth=2, aria=False)
            .encode(x=x, y="q50:Q", color=lines)  # ty: ignore[missing-attribute]
        )
        reading = (
            alt.Chart(data.with_columns(kind=pl.lit("Reading")))
            .mark_line(strokeWidth=1.5, aria=False)
            .encode(x=x, y="reading:Q", color=lines)  # ty: ignore[missing-attribute]
        )
        panels.append(
            alt.layer(band, median, reading).properties(
                width=WIDTH_PX - 90, height=200, title=title
            )
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            [
                f"A 7-day forecast of farm {labels[site]} from one run in a held-out month",
                "Output is a share of the farm's capacity scale; each arm has its own k.",
            ],
            anchor="start",
            fontSize=14,
        )
    )


def main() -> int:
    """Write the example chart to the docs folder as an optimised SVG."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "example_forecast.svg"
    example_chart().save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
