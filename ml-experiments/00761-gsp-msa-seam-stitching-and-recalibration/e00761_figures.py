"""Experiment 761: the figures of the write-up (CPU).

The grid supply points are substations, so the charts name the series and carry calendar dates.
Reads the stored forecasts of experiment 756 and the scorer's tables; refits nothing. Colours come
from `plotting.ocf_theme`. Usage: `python e00761_figures.py`.
"""

import json
import subprocess
from pathlib import Path
from typing import Final

import altair as alt
import e00761_core as core
import e00761_report as report
import e00761_run as run
import numpy as np
import polars as pl
from plotting import ocf_theme  # registers and enables the OCF theme

DOCS_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / run.NAME
WIDTH: Final[int] = 590
MAX_SVG_BYTES: Final[int] = 500_000
LABEL: Final[dict[int, str]] = {28: "Series 28 (Bicker Fen 132kV)", 27: "Series 27 (Walpole 132kV)"}
COLOUR: Final[dict[str, str]] = {
    "M0": ocf_theme.DATA_BLUE,
    "M0-st": ocf_theme.DATA_SKY,
    "M0-rc": ocf_theme.DATA_GREEN,
    "M1": ocf_theme.BRAND_ORANGE,
    "M1-st": ocf_theme.DATA_PURPLE,
    "M1-rc": "#B8860B",
}
READINGS: Final[str] = "#222222"
EXAMPLES: Final[dict[str, str]] = {"winter": "2026-01-14", "summer": "2026-06-10"}
"""The origin day (09:00 UTC) of each example, one per season, fixed before any chart was drawn."""
FOLD_OF: Final[dict[str, str]] = {"winter": "2026-01", "summer": "2026-06"}


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG, optimise it, and check its size."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = DOCS_DIR / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    if path.stat().st_size > MAX_SVG_BYTES:
        msg = f"{path} is over 500 KB"
        raise ValueError(msg)
    print(f"wrote {path}", flush=True)


def example_forecasts(*, season: str, series: int) -> pl.DataFrame:
    """Return one window's quantiles for every arm, long, with the readings.

    The calibrator parameters come from `calibrators.parquet`, so no calibrator is refitted.
    """
    fold = FOLD_OF[season]
    cal = pl.read_parquet(run.DATA_DIR / "scores" / "calibrators.parquet")
    truth = pl.read_parquet(run.SOURCE_DIR / "scores" / "truth.parquet")
    parts = []
    for arm in run.BASE_ARMS:
        keys, stack = run.read_seed_stack(arm=arm, fold=fold)
        plain = run.seed_average(stack=stack, deleted=run.NO_DELETION)
        origin = keys.filter(
            pl.col("time_series_id") == series,
            pl.col("power_fcst_init_time").dt.date().cast(pl.String) == EXAMPLES[season],
        )
        rows = keys.with_row_index("row").join(origin, on=run.KEYS, how="semi")["row"].to_numpy()
        q = plain[rows]
        row = cal.filter(
            pl.col("arm") == arm, pl.col("time_series_id") == series, pl.col("month") == fold
        ).row(0, named=True)
        by_suffix = {
            "": q,
            "-st": core.stitch(q=q[None])[0],
            "-rc": core.Calibrator(
                shift=row["shift"], spread=row["spread"], rows=row["rows"]
            ).apply(q=q),
        }
        valid = keys["valid_time"].gather(rows)
        for suffix, values in by_suffix.items():
            frame = pl.DataFrame(
                {
                    "valid_time": valid,
                    "arm": f"{arm}{suffix}",
                    "q05": values[:, core.Q05] * 100,
                    "q25": values[:, core.COLUMNS.index("q20")] * 100,
                    "q50": values[:, core.Q50] * 100,
                    "q75": values[:, core.COLUMNS.index("q80")] * 100,
                    "q95": values[:, core.Q95] * 100,
                }
            )
            parts.append(frame)
    out = pl.concat(parts)
    readings = truth.filter(pl.col("time_series_id") == series).select(
        "valid_time", observed=pl.col("observed") * 100
    )
    return out.join(readings, on="valid_time", how="left")


def forecast_chart(*, season: str, series: int, days: int) -> alt.TopLevelMixin:
    """Return a three-panel chart of one example window: M0 and M0-st, M0-rc, and M1 and M1-st."""
    data = example_forecasts(season=season, series=series).filter(
        pl.col("valid_time") < pl.col("valid_time").min() + pl.duration(days=days)
    )
    pdata = data.to_pandas()
    seams = (
        data.filter(pl.col("arm") == "M0")
        .filter((pl.col("valid_time").dt.hour() == 12) & (pl.col("valid_time").dt.minute() == 0))
        .select("valid_time")
        .to_pandas()
    )
    panels = []
    for arms, title in (
        (("M0", "M0-st"), "M0 (plain) and M0-st (seam stitched)"),
        (("M0-rc",), "M0-rc (recalibrated), 50% and 90% bands"),
        (("M1", "M1-st"), "M1 (injected steps) and M1-st (seam stitched)"),
    ):
        sub = pdata[pdata["arm"].isin(arms)]
        base = alt.Chart(sub).encode(x=alt.X("valid_time:T", title="Valid time (UTC)"))
        layers = [
            alt.Chart(seams).mark_rule(color="#BBBBBB", strokeDash=[2, 3]).encode(x="valid_time:T"),  # ty: ignore[missing-attribute]
        ]
        if len(arms) == 1:
            layers.append(
                base.mark_area(opacity=0.2, color=COLOUR[arms[0]]).encode(  # ty: ignore[missing-attribute]
                    y=alt.Y("q05:Q", title="Power (% of capacity)"), y2="q95:Q"
                )
            )
            layers.append(
                base.mark_area(opacity=0.35, color=COLOUR[arms[0]]).encode(y="q25:Q", y2="q75:Q")  # ty: ignore[missing-attribute]
            )
        layers.append(
            base.mark_line().encode(  # ty: ignore[missing-attribute]
                y=alt.Y("q50:Q", title="Median (% of capacity)", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "arm:N",
                    scale=alt.Scale(domain=list(arms), range=[COLOUR[a] for a in arms]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
            )
        )
        layers.append(
            base.mark_line(color=READINGS, strokeWidth=1)  # ty: ignore[missing-attribute]
            .encode(y=alt.Y("observed:Q", scale=alt.Scale(zero=False)))
            .transform_filter(alt.datum.arm == arms[0])
        )
        panels.append(alt.layer(*layers).properties(width=WIDTH, height=140, title=title))
    return (
        alt.vconcat(*panels)
        .resolve_scale(color="independent")
        .properties(  # ty: ignore[missing-attribute]
            title=alt.Title(
                f"{LABEL[series]}, {season} example, origin {EXAMPLES[season]} 09:00 UTC",
                subtitle="Black: readings. Dotted grey: 12:00 UTC seams between lead days.",
            )
        )
    )


def headline_chart() -> alt.TopLevelMixin:
    """Return the contrasts K1 and K2 and the reported contrasts with their intervals."""
    verdict = json.loads((run.DATA_DIR / "scores" / "verdict.json").read_text())
    names = {
        "K1": "K1: M1 minus M0-rc",
        "K2": "K2: M0-st minus M0",
        "M1rc_minus_M0rc": "M1-rc minus M0-rc",
        "M1st_minus_M1": "M1-st minus M1",
        "M1_minus_M0": "M1 minus M0",
    }
    records = []
    for key, value in verdict["contrasts"].items():
        if key.endswith("_no_first_fold"):
            continue
        name, series = key.rsplit("_", 1)
        records.append(
            {
                "contrast": names[name], "series": LABEL[int(series)], "point": value["point"],
                "lower": value["lower"], "upper": value["upper"],
            }
        )  # fmt: skip
    data = pl.DataFrame(records).with_columns(
        group=pl.when(pl.col("contrast").str.contains("-st"))
        .then(pl.lit("Seam stitching (margin +0.05)"))
        .otherwise(pl.lit("Recalibration and injected steps"))
    )
    base = alt.Chart().encode(y=alt.Y("contrast:N", title=None), color=alt.value(COLOUR["M1"]))  # ty: ignore[missing-attribute]
    zero = alt.Chart().mark_rule(color="#666666").encode(x=alt.datum(0))  # ty: ignore[missing-attribute]
    rule = base.mark_rule().encode(  # ty: ignore[missing-attribute]
        x=alt.X("lower:Q", title="CRPS difference (points of capacity)"), x2="upper:Q"
    )
    points = base.mark_point(filled=True, size=60).encode(x="point:Q")  # ty: ignore[missing-attribute]
    return (
        alt.layer(zero, rule, points)
        .facet(
            row=alt.Row("series:N", title=None),
            column=alt.Column("group:N", title=None),
            data=data.to_pandas(),
        )
        .resolve_scale(x="independent", y="independent")
        .properties(  # ty: ignore[missing-union-attribute]
            title=alt.Title(
                "Contrasts with 97.5% intervals (below 0 favours the first arm)",
                subtitle="K1 reads as calibration if its interval holds 0 and its point > -0.05.",
            )
        )
    )


def monthly_chart() -> alt.TopLevelMixin:
    """Return the mean error of the median by fold and arm, and the calibrator parameters."""
    rows = report.read_rows()
    parts = [
        rows.group_by(["time_series_id", "month"])
        .agg(value=pl.col(f"err__{arm}").mean())
        .with_columns(arm=pl.lit(arm))
        for arm in ("M0", "M1", "M0-rc", "M1-rc")
    ]
    data = (
        pl.concat(parts)
        .with_columns(series=pl.col("time_series_id").replace_strict(LABEL, return_dtype=pl.String))
        .to_pandas()
    )
    return (
        alt.Chart(data)  # ty: ignore[missing-attribute]
        .mark_line(point=True)
        .encode(
            x=alt.X("month:N", title="Fold (origin month)"),
            y=alt.Y("value:Q", title="Mean error of the median (points of capacity)"),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(
                    domain=["M0", "M1", "M0-rc", "M1-rc"],
                    range=[COLOUR[a] for a in ["M0", "M1", "M0-rc", "M1-rc"]],
                ),
            ),
        )
        .properties(width=WIDTH, height=160)
        .facet(row=alt.Row("series:N", title=None))
        .properties(title="Mean error of the median forecast by fold (positive: too high)")
    )


def calibrator_chart() -> alt.TopLevelMixin:
    """Return the fitted shift and spread factor of each calibrator by fold."""
    cal = pl.read_parquet(run.DATA_DIR / "scores" / "calibrators.parquet").filter(
        pl.col("rows") > 0
    )
    long = cal.select(
        "arm",
        "time_series_id",
        "month",
        shift=pl.col("shift") * 100,
        spread=pl.col("spread"),
    ).unpivot(
        index=["arm", "time_series_id", "month"], variable_name="parameter", value_name="value"
    )
    data = long.with_columns(
        series=pl.col("time_series_id").replace_strict(LABEL, return_dtype=pl.String)
    ).to_pandas()
    return (
        alt.Chart(data)  # ty: ignore[missing-attribute]
        .mark_line(point=True)
        .encode(
            x=alt.X("month:N", title="Fold"),
            y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["M0", "M1"], range=[COLOUR["M0"], COLOUR["M1"]]),
            ),
        )
        .properties(width=WIDTH // 2 - 40, height=140)
        .facet(row=alt.Row("series:N", title=None), column=alt.Column("parameter:N", title=None))
        .resolve_scale(y="independent")
        .properties(title="Calibrator by fold: shift (points of capacity) and spread factor")
    )


def seam_chart() -> alt.TopLevelMixin:
    """Return the seam excess of every arm at both series."""
    seam = report.seam_table().with_columns(
        series=pl.col("time_series_id").replace_strict(LABEL, return_dtype=pl.String)
    )
    return (
        alt.Chart(seam.to_pandas())  # ty: ignore[missing-attribute]
        .mark_bar()
        .encode(
            y=alt.Y("arm:N", sort=list(run.ARMS), title=None),
            x=alt.X("seam_excess:Q", title="Seam excess of the median (points of capacity)"),
            color=alt.value(COLOUR["M0"]),
        )
        .properties(width=WIDTH - 120, height=130)
        .facet(row=alt.Row("series:N", title=None))
        .properties(
            title=alt.Title("Jump of the median at 12:00 UTC seams", subtitle="Target below 0.2.")
        )
    )


def main() -> None:
    """Draw every figure."""
    save(chart=headline_chart(), name="headline")
    save(chart=seam_chart(), name="seam")
    save(chart=monthly_chart(), name="monthly_error")
    save(chart=calibrator_chart(), name="calibrators")
    np.seterr(all="raise")
    for series in run.SERIES:
        for season in EXAMPLES:
            save(
                chart=forecast_chart(season=season, series=series, days=14),
                name=f"forecast_series_{series}_{season}_14_days",
            )
            save(
                chart=forecast_chart(season=season, series=series, days=3),
                name=f"forecast_series_{series}_{season}_first_days",
            )


if __name__ == "__main__":
    main()
