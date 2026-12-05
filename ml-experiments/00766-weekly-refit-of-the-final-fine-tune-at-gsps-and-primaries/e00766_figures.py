# ruff: noqa: E501
"""Experiment 766: the figures of the write-up (CPU).

Run after `e00766_report.py` (phase P9 of `run_phases.sh`). Each figure goes to `--out-dir` (default:
the experiment's docs folder) as an SVG optimised with svgo, and to the data folder's `charts/` as a
PNG for checking the render.

1. `contrasts_by_band`: arm W minus arm M at series 28 and at the six signed-MW Primaries, for each
   lead band, with the counted interval of the lead days 0 to 5 contrast marked as the headline.
2. `per_fold_series_28`: arm W minus arm M at series 28, one point per development fold.
3. `monthly_mean_error_series_28`: the mean error of the median of arms W and M, per fold.
4. `seam_excess`: the weekly seam excess of each arm at both networks.
5. `examples_*`: a day-ahead and a 14-day forecast of arms W and M against the readings, at series 28,
   series 27, and two Primaries, in a winter and a summer month.
6. `seam_example`: the medians of two consecutive daily forecasts of series 28 across a weekly seam.

The figures show grid supply points, Primary substations, and pooled scores only. A grid supply
point is a substation, so naming it is allowed; no figure shows the time series of one of NGED's
metered generators.

    python e00766_figures.py [--out-dir DIR]
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00766_common as mine
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

DOCS_DIR: Final[Path] = mine.REPO_DIR / "docs" / "ml-experiments" / mine.NAME
WIDTH_PX: Final[int] = charts.CONTENT_WIDTH_PX - 90
SVG_LIMIT_BYTES: Final[int] = 500_000
ARM_COLOURS: Final[dict[str, str]] = {
    "W": ocf.BRAND_ORANGE,
    "M": ocf.DATA_BLUE,
    "P": ocf.DATA_GREEN,
}
GSP_WINTER: Final[tuple[str, datetime]] = ("2025-01", datetime(2025, 1, 17, 9, tzinfo=UTC))
GSP_SUMMER: Final[tuple[str, datetime]] = ("2025-07", datetime(2025, 7, 17, 9, tzinfo=UTC))
PRIMARY_WINTER: Final[tuple[str, datetime]] = ("2025-01", datetime(2025, 1, 17, 9, tzinfo=UTC))
PRIMARY_SUMMER: Final[tuple[str, datetime]] = ("2026-06", datetime(2026, 6, 17, 9, tzinfo=UTC))
EXAMPLE_PRIMARIES: Final[tuple[str, ...]] = ("D5", "D9")
SEAM_FOLD: Final[tuple[str, datetime]] = ("2025-01", datetime(2025, 1, 13, 9, tzinfo=UTC))


def charts_dir() -> Path:
    """Return the data folder's folder of PNG checks."""
    return mine.experiment_root() / "charts"


def save(*, chart: alt.TopLevelMixin, name: str, out_dir: Path) -> None:
    """Write a chart as an optimised SVG to `out_dir` and a PNG to the data folder's `charts/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir().mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{name}.svg"
    chart.save(svg)
    chart.save(charts_dir() / f"{name}.png", scale_factor=1.0)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(svg)], check=False
    )
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().split("\n")))
    size = svg.stat().st_size
    if size >= SVG_LIMIT_BYTES:
        msg = f"{name}.svg is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)


def scores_dir() -> Path:
    """Return the development scores folder."""
    return mine.experiment_root() / "scores" / "dev"


def contrasts_by_band(*, readouts: dict, counted: dict) -> alt.TopLevelMixin:
    """Return W minus M per lead band at series 28 and at the six Primaries."""
    rows = []
    for key, c in readouts["contrasts"].items():
        name, pair, band, subset = key.split("|")
        if pair != "W-M" or subset != "all" or name not in {"gsp_S28", "primary_six"}:
            continue
        rows.append(
            {
                "network": "series 28" if name == "gsp_S28" else "six signed-MW Primaries",
                "band": band, "point": c["point"], "low": c["lower"], "high": c["upper"],
            }
        )  # fmt: skip
    frame = pl.DataFrame(rows)
    order = ["0-1", "1-3", "3-7", "7-14", "0-5"]
    colour = alt.Color(
        "network:N", scale=alt.Scale(range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]), legend=None
    )
    y = alt.Y("band:N", sort=order, title="lead band (days)")
    interval = (
        alt.Chart()  # ty: ignore[unresolved-attribute]
        .mark_rule()
        .encode(
            x=alt.X("low:Q", title="W minus M, CRPS (points of capacity)"),
            x2="high:Q",
            y=y,
            color=colour,
        )
    )
    point = alt.Chart().mark_point(filled=True, size=70).encode(x="point:Q", y=y, color=colour)  # ty: ignore[unresolved-attribute]
    zero = alt.Chart().mark_rule(color="#888", strokeDash=[4, 3]).encode(x=alt.datum(0))  # ty: ignore[unresolved-attribute]
    return (
        alt.layer(interval, point, zero, data=frame)
        .properties(width=WIDTH_PX // 2 - 40, height=180)
        .facet(column=alt.Column("network:N", title=None))
    )


def per_fold_chart(*, counted: dict) -> alt.TopLevelMixin:
    """Return W minus M at series 28 for each development fold."""
    w1 = counted["W1"]
    frame = pl.DataFrame({"fold": w1["months"], "difference": w1["per_block"]})
    bars = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_bar(color=ocf.BRAND_ORANGE)
        .encode(
            x=alt.X("fold:N", title="fold (origin month)"),
            y=alt.Y("difference:Q", title="W minus M, CRPS (points of capacity)"),
        )
    )
    return bars.properties(width=WIDTH_PX, height=220)


def mean_error_chart(*, readouts: dict) -> alt.TopLevelMixin:
    """Return each fold's mean error of the median at series 28 for arms W and M."""
    rows = [
        {"fold": month, "arm": arm, "error": value}
        for arm, record in readouts["monthly_mean_error_S28"].items()
        if arm in {"W", "M"}
        for month, value in record.items()
        if month != "range"
    ]
    frame = pl.DataFrame(rows)
    return (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_line(point=True)
        .encode(
            x=alt.X("fold:N", title="fold (origin month)"),
            y=alt.Y("error:Q", title="mean error of the median (points of capacity)"),
            color=alt.Color(
                "arm:N", scale=alt.Scale(domain=list(ARM_COLOURS), range=list(ARM_COLOURS.values()))
            ),
        )
        .properties(width=WIDTH_PX, height=220)
    )


def seam_chart(*, readouts: dict) -> alt.TopLevelMixin:
    """Return the weekly seam excess of each arm at both networks."""
    rows = [
        {"network": network, "arm": arm, "excess": values["excess"]}
        for network, arms in readouts["seam"].items()
        for arm, values in arms.items()
    ]
    return (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_bar()
        .encode(
            x=alt.X("arm:N", title=None),
            y=alt.Y("excess:Q", title="seam excess (points of capacity)"),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=list(ARM_COLOURS), range=list(ARM_COLOURS.values())),
                legend=None,
            ),
            column=alt.Column("network:N", title=None),
        )
        .properties(width=WIDTH_PX // 2 - 60, height=200)
    )


# --- example forecasts --------------------------------------------------------------------------


def read_seed_average(*, folder: Path, month: str, seeds: tuple[int, ...]) -> pl.DataFrame:
    """Return the seed-averaged quantiles of a month (mean per level, then sorted), in shares."""
    import e00740_common as k740  # ty: ignore[unresolved-import]

    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    frames = [pl.read_parquet(folder / f"{month}_s{s}.parquet") for s in seeds]
    stacked = (
        pl.concat(frames).group_by(keys).agg([pl.col(c).mean() for c in k740.DELIVERY_COLUMNS])
    )
    return stacked.sort(keys)


def example_frame(
    *, forecasts: dict[str, pl.DataFrame], series: int, origin: datetime, reading: pl.DataFrame
) -> pl.DataFrame:
    """Return, for one origin, the median and the 50% and 90% bands of each arm, plus the reading."""
    pieces = []
    for arm, frame in forecasts.items():
        sub = frame.filter(
            pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin
        )
        pieces.append(
            sub.select(
                "valid_time", arm=pl.lit(arm), median=pl.col("q50") * 100,
                low50=pl.col("q35") * 100, high50=pl.col("q65") * 100,
                low90=pl.col("q05") * 100, high90=pl.col("q95") * 100,
            )
        )  # fmt: skip
    out = pl.concat(pieces)
    return out.join(reading.rename({"observed": "reading"}), on="valid_time", how="left")


def example_chart(
    *, frame: pl.DataFrame, horizon_hours: int, origin: datetime, title: str
) -> alt.TopLevelMixin:
    """Return a forecast chart: 90% and 50% bands, medians of arms W and M, and the reading."""
    sub = frame.filter(pl.col("valid_time") <= origin + timedelta(hours=horizon_hours))
    colour = alt.Color(
        "arm:N", scale=alt.Scale(domain=["W", "M"], range=[ARM_COLOURS["W"], ARM_COLOURS["M"]])
    )
    base = alt.Chart(sub).encode(x=alt.X("valid_time:T", title="valid time (UTC)"))
    band90 = base.mark_area(opacity=0.12).encode(y="low90:Q", y2="high90:Q", color=colour)  # ty: ignore[unresolved-attribute]
    band50 = base.mark_area(opacity=0.25).encode(y="low50:Q", y2="high50:Q", color=colour)  # ty: ignore[unresolved-attribute]
    median = base.mark_line().encode(  # ty: ignore[unresolved-attribute]
        y=alt.Y("median:Q", title="power (points of capacity)"), color=colour
    )
    reading = base.mark_line(color="black", strokeDash=[3, 2]).encode(y="reading:Q")  # ty: ignore[unresolved-attribute]
    return (band90 + band50 + median + reading).properties(width=WIDTH_PX, height=200, title=title)


def gsp_examples(*, out_dir: Path) -> None:
    """Draw the grid supply point examples at series 28 and 27."""
    truth = pl.read_parquet(mine.E760_DATA / "scores" / "truth.parquet")
    for label, series in (("series_28", 28), ("series_27", 27)):
        reading = truth.filter(pl.col("time_series_id") == series).select(
            "valid_time", observed=pl.col("observed") * 100
        )
        for season, (month, origin) in (("winter", GSP_WINTER), ("summer", GSP_SUMMER)):
            forecasts = {
                "M": read_seed_average(folder=mine.E760_CONTROL_WORK / "seed_preds13" / mine.GSP_TAG, month=month, seeds=mine.GSP_SEEDS),
                "W": read_seed_average(
                    folder=mine.gsp_root(arm="W") / "arm_R" / "work" / mine.GSP_GROUP / "seed_preds13_weekly" / mine.GSP_TAG,
                    month=month, seeds=mine.GSP_SEEDS,
                ),
            }  # fmt: skip
            frame = example_frame(
                forecasts=forecasts, series=series, origin=origin, reading=reading
            )
            for horizon, name in ((24, "day_ahead"), (336, "14_day")):
                chart = example_chart(
                    frame=frame,
                    horizon_hours=horizon,
                    origin=origin,
                    title=f"{label.replace('_', ' ')}, {season} {month}, origin {origin:%Y-%m-%d}",
                )
                save(chart=chart, name=f"examples_{label}_{season}_{name}", out_dir=out_dir)


def primary_examples(*, out_dir: Path) -> None:
    """Draw the Primary examples at two named Primaries."""
    import e00704_score as sc  # ty: ignore[unresolved-import]

    for season, (month, origin) in (("winter", PRIMARY_WINTER), ("summer", PRIMARY_SUMMER)):
        forecasts = {
            "M": read_seed_average(folder=mine.experiment_root() / "primary" / "control13", month=month, seeds=mine.PRIMARY_SEEDS),
            "W": read_seed_average(folder=mine.experiment_root() / "primary" / "arm_W" / month / "readout13", month=month, seeds=mine.PRIMARY_SEEDS),
        }  # fmt: skip
        rows, _grid = sc.build_rows(
            frame=forecasts["M"].select(["time_series_id", "power_fcst_init_time", "valid_time"]),
            cut_short_history=True,
        )
        labelled = rows.keys.with_columns(
            label=pl.Series(rows.label.astype(str)), reading=pl.Series(rows.y)
        )
        for label in EXAMPLE_PRIMARIES:
            sub = labelled.filter(pl.col("label") == label)
            if sub.is_empty():
                continue
            series = int(sub["time_series_id"][0])
            reading = sub.filter(pl.col("power_fcst_init_time") == origin).select(
                "valid_time", observed="reading"
            )
            frame = example_frame(
                forecasts=forecasts, series=series, origin=origin, reading=reading
            )
            for horizon, name in ((24, "day_ahead"), (336, "14_day")):
                chart = example_chart(
                    frame=frame,
                    horizon_hours=horizon,
                    origin=origin,
                    title=f"Primary {label}, {season} {month}, origin {origin:%Y-%m-%d}",
                )
                save(chart=chart, name=f"examples_primary_{label}_{season}_{name}", out_dir=out_dir)


def seam_example(*, out_dir: Path) -> None:
    """Draw the medians of two consecutive daily forecasts of series 28 across a weekly seam."""
    month, origin = SEAM_FOLD
    folder = (
        mine.gsp_root(arm="W")
        / "arm_R"
        / "work"
        / mine.GSP_GROUP
        / "seed_preds13_weekly"
        / mine.GSP_TAG
    )
    frame = read_seed_average(folder=folder, month=month, seeds=mine.GSP_SEEDS).filter(
        pl.col("time_series_id") == 28
    )
    rows = []
    for k in range(2):
        o = origin + timedelta(days=k)
        sub = frame.filter(
            pl.col("power_fcst_init_time") == o,
            pl.col("valid_time") >= o + timedelta(hours=24),
            pl.col("valid_time") <= o + timedelta(hours=96),
        )
        rows.append(
            sub.select(
                "valid_time", origin=pl.lit(f"{o:%Y-%m-%d} 09:00"), median=pl.col("q50") * 100
            )
        )
    chart = (
        alt.Chart(pl.concat(rows))  # ty: ignore[unresolved-attribute]
        .mark_line()
        .encode(
            x=alt.X("valid_time:T", title="valid time (UTC)"),
            y=alt.Y("median:Q", title="median (points of capacity)"),
            color=alt.Color("origin:N", title="origin (UTC)"),
        )
        .properties(
            width=WIDTH_PX,
            height=220,
            title="Series 28, arm W: consecutive daily forecasts across the day-14 refit",
        )
    )
    save(chart=chart, name="seam_example", out_dir=out_dir)


def main() -> None:
    """Draw every figure under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DOCS_DIR)
    args = parser.parse_args()
    mine.require_marker(marker="results_review", script="e766/e00766_figures.py")

    def draw() -> None:
        readouts = json.loads((scores_dir() / "readouts.json").read_text())
        counted = json.loads((scores_dir() / "contrasts.json").read_text())
        save(
            chart=contrasts_by_band(readouts=readouts, counted=counted),
            name="contrasts_by_band",
            out_dir=args.out_dir,
        )
        save(chart=per_fold_chart(counted=counted), name="per_fold_series_28", out_dir=args.out_dir)
        save(
            chart=mean_error_chart(readouts=readouts),
            name="monthly_mean_error_series_28",
            out_dir=args.out_dir,
        )
        save(chart=seam_chart(readouts=readouts), name="seam_excess", out_dir=args.out_dir)
        gsp_examples(out_dir=args.out_dir)
        primary_examples(out_dir=args.out_dir)
        seam_example(out_dir=args.out_dir)

    raise SystemExit(mine.run_guarded(phase="figures", arm="-", main=draw))


if __name__ == "__main__":
    main()
