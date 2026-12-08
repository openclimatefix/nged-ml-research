# ruff: noqa: E501
"""Experiment 766: the figures of the write-up (CPU).

Run after `e00766_report.py` (phase P9 of `run_phases.sh`). Each figure goes to `--out-dir` (default:
the experiment's docs folder) as an SVG optimised with svgo, and to the data folder's `charts/` as a
PNG for checking the render.

1. `contrasts_by_band`: arm W minus arm M at series 28 and at the six signed-MW Primaries, for each
   lead band, with the counted interval of the lead days 0 to 5 contrast marked as the headline.
2. `per_fold_series_28`: arm W minus arm M at series 28, one point per development fold.
3. `monthly_mean_error_series_28`: the mean error of the median of arms W, M, and P, per fold.
4. `seam_excess`: the weekly seam excess of each arm at both networks.
5. `examples_*`: a day-ahead and a 14-day forecast of arms W and M against the readings, at series 28,
   series 27, and two Primaries, in a winter and a summer month, with one panel per arm. The stored
   origin is 09:00 UTC; the contract origin that the page names is 12:00 UTC.
6. `seam_example`: the medians of two consecutive daily forecasts of series 28 across a weekly seam.
7. `by_fit_day_series_28`: arm W minus arm M and arm P minus arm M at series 28, per fit day.
8. `share_of_newer_rows`: arm W minus arm M at series 28 against the share of training rows that a
   weekly cut-off adds, one point per cut-off.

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
ARM_LABELS: Final[dict[str, str]] = {
    "M": "M: monthly refit (control)",
    "W": "W: weekly refit",
    "P": "P: placebo, weekly refit on month-start rows",
}
NETWORK_LABELS: Final[dict[str, str]] = {
    "gsp_S28": "Series 28",
    "gsp_S27": "Series 27",
    "primary_six": "Six signed-MW Primaries",
}
ORIGIN_NOTE: Final[str] = "stored origin 09:00 UTC, contract origin 12:00 UTC"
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
SEAM_FOLD: Final[tuple[str, datetime]] = ("2025-01", datetime(2025, 1, 14, 9, tzinfo=UTC))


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
        parts = key.split("|")
        if len(parts) != 4:
            continue  # the placebo contrasts have three parts: name, pair, band
        name, pair, band, subset = parts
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
    """Return each fold's mean error of the median at series 28 for arms W, M, and P."""
    rows = [
        {"fold": month, "arm": arm, "error": value}
        for arm, record in readouts["monthly_mean_error_S28"].items()
        if arm in {"W", "M", "P"}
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
        {
            "network": NETWORK_LABELS.get(network, network),
            "arm": ARM_LABELS[arm],
            "excess": values["excess"],
        }
        for network, arms in readouts["seam"].items()
        for arm, values in arms.items()
    ]
    scale = alt.Scale(domain=[ARM_LABELS[a] for a in ARM_COLOURS], range=list(ARM_COLOURS.values()))
    return (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_bar()
        .encode(
            x=alt.X("arm:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("excess:Q", title="seam excess (points of capacity)"),
            color=alt.Color("arm:N", scale=scale, title="arm"),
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
            pl.col("time_series_id") == series,
            pl.col("power_fcst_init_time").dt.date() == origin.date(),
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


def tint(*, colour: str, share: float) -> str:
    """Return a colour mixed with white; `share` is the weight of the colour."""
    r, g, b = (int(colour[k : k + 2], 16) for k in (1, 3, 5))
    mixed = (round(255 - share * (255 - c)) for c in (r, g, b))
    return "#" + "".join(f"{c:02x}" for c in mixed)


def example_panel(
    *, frame: pl.DataFrame, arm: str, horizon_hours: int, origin: datetime, title: str
) -> alt.LayerChart:
    """Return one arm's panel: its 90% band, 50% band, median, and the dotted readings line."""
    sub = frame.filter(
        pl.col("valid_time") <= origin + timedelta(hours=horizon_hours), pl.col("arm") == arm
    )
    names = ["90% band", "50% band", "median forecast", "reading"]
    colour = ARM_COLOURS[arm]
    scale = alt.Scale(
        domain=names,
        range=[tint(colour=colour, share=0.2), tint(colour=colour, share=0.45), colour, "black"],
    )

    def encoded() -> alt.Color:
        return alt.Color("kind:N", scale=scale, title=f"arm {arm}", sort=names)

    base = alt.Chart(sub).encode(x=alt.X("valid_time:T", title="valid time (UTC)"))
    band90 = (
        base.mark_area()  # ty: ignore[unresolved-attribute]
        .transform_calculate(kind="'90% band'")
        .encode(y="low90:Q", y2="high90:Q", color=encoded())
    )
    band50 = (
        base.mark_area()  # ty: ignore[unresolved-attribute]
        .transform_calculate(kind="'50% band'")
        .encode(y="low50:Q", y2="high50:Q", color=encoded())
    )
    median = (
        base.mark_line()  # ty: ignore[unresolved-attribute]
        .transform_calculate(kind="'median forecast'")
        .encode(y=alt.Y("median:Q", title="power (points of capacity)"), color=encoded())
    )
    reading = (
        base.mark_line(strokeDash=[3, 2])  # ty: ignore[unresolved-attribute]
        .transform_calculate(kind="'reading'")
        .encode(y="reading:Q", color=encoded())
    )
    return (band90 + band50 + median + reading).properties(
        width=WIDTH_PX - 120, height=150, title=title
    )


def example_chart(
    *, frame: pl.DataFrame, horizon_hours: int, origin: datetime, title: str
) -> alt.TopLevelMixin:
    """Return a forecast chart with one panel for arm W and one for arm M, sharing the y axis."""
    panels = [
        example_panel(
            frame=frame,
            arm=arm,
            horizon_hours=horizon_hours,
            origin=origin,
            title=f"{title}, arm {arm}" if arm == "W" else f"arm {arm}",
        )
        for arm in ("W", "M")
    ]
    return alt.vconcat(*panels).resolve_scale(y="shared")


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
                    folder=mine.gsp_work_dir(arm="W") / "seed_preds13_weekly" / mine.GSP_TAG,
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
                    title=f"{label.replace('_', ' ').capitalize()}, {season} {month}, origin {origin:%Y-%m-%d} ({ORIGIN_NOTE})",
                )
                save(chart=chart, name=f"examples_{label}_{season}_{name}", out_dir=out_dir)


def primary_examples(*, out_dir: Path) -> None:
    """Draw the Primary examples at two named Primaries."""
    import e00704_score as sc  # ty: ignore[unresolved-import]

    for season, (month, origin) in (("winter", PRIMARY_WINTER), ("summer", PRIMARY_SUMMER)):
        forecasts = {
            "M": read_seed_average(folder=mine.experiment_root() / "primary" / "control13", month=month, seeds=mine.PRIMARY_SEEDS),
            "W": read_seed_average(folder=mine.primary_readout_dir(arm="W"), month=month, seeds=mine.PRIMARY_SEEDS),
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
            reading = sub.filter(pl.col("power_fcst_init_time").dt.date() == origin.date()).select(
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
                    title=f"Primary {label}, {season} {month}, origin {origin:%Y-%m-%d} ({ORIGIN_NOTE})",
                )
                save(chart=chart, name=f"examples_primary_{label}_{season}_{name}", out_dir=out_dir)


def seam_example(*, out_dir: Path) -> None:
    """Draw the medians of two consecutive daily forecasts of series 28 across a weekly seam."""
    month, origin = SEAM_FOLD
    folder = mine.gsp_work_dir(arm="W") / "seed_preds13_weekly" / mine.GSP_TAG
    frame = read_seed_average(folder=folder, month=month, seeds=mine.GSP_SEEDS).filter(
        pl.col("time_series_id") == 28
    )
    rows = []
    for k in range(2):
        o = origin + timedelta(days=k)
        sub = frame.filter(
            pl.col("power_fcst_init_time").dt.date() == o.date(),
            pl.col("valid_time") >= o + timedelta(hours=24),
            pl.col("valid_time") <= o + timedelta(hours=96),
        )
        rows.append(
            sub.select(
                "valid_time",
                origin=pl.lit(f"{o:%Y-%m-%d} 09:00 (contract 12:00)"),
                median=pl.col("q50") * 100,
            )
        )
    chart = (
        alt.Chart(pl.concat(rows))  # ty: ignore[unresolved-attribute]
        .mark_line()
        .encode(
            x=alt.X("valid_time:T", title="valid time (UTC)"),
            y=alt.Y("median:Q", title="median (points of capacity)"),
            color=alt.Color("origin:N", title="stored origin (UTC)"),
        )
        .properties(
            width=WIDTH_PX,
            height=220,
            title="Series 28, arm W: consecutive daily forecasts across the day-14 refit",
        )
    )
    save(chart=chart, name="seam_example", out_dir=out_dir)


# --- fit day and share of newer rows -------------------------------------------------------------


def cutoff_table() -> pl.DataFrame:
    """Return, per development fold and weekly cut-off at series 28, W minus M and P minus M.

    The CRPS is the 13-level pinball CRPS of the seed-averaged forecast, averaged over the scored
    rows of lead days 0 to 5 whose forecasting fit is the cut-off. The share is the mean over the
    arm W seeds of the share of training rows that are newer than the day-0 fit could read.
    """
    import e00751_score as s751  # ty: ignore[unresolved-import]
    import e00766_score as sc
    import numpy as np

    cache = charts_dir() / "cutoff_table.parquet"
    if cache.exists():
        return pl.read_parquet(cache)
    truth = sc.load_gsp_truth()
    arm_set = sc.arm_seeds(
        arms=("M", "W", "P"), seeds=mine.GSP_SEEDS, placebo=mine.GSP_PLACEBO_SEEDS
    )
    if arm_set.get("P") != mine.GSP_SEEDS or "M@P" in arm_set:
        msg = "the placebo seeds differ from the seeds of arms M and W; the contrast would mix seed counts"
        raise ValueError(msg)
    log_dir = mine.gsp_work_dir(arm="W") / "logs" / mine.GSP_TAG
    rows = []
    for month in mine.GSP_DEV_FOLDS:
        keys, quantiles, _means, observed = sc.load_gsp_fold(
            month=month, seeds=arm_set, truth=truth, rows="test", valid_end=sc.DEVELOPMENT.valid_end
        )
        mask = ((keys["time_series_id"] == 28).to_numpy()) & np.isfinite(observed)
        sub = keys.filter(pl.Series(mask))
        y = observed[mask]
        lead = (
            sub["valid_time"] - sub["power_fcst_init_time"]
        ).dt.total_seconds().to_numpy() // 86400
        crps = {
            arm: s751.row_metrics(q=s751.sorted_mean(q=q[:, mask, :].astype(np.float64)), y=y)[
                "crps13"
            ]
            for arm, q in quantiles.items()
            if arm in {"M", "W", "P"}
        }
        fit_day = np.array(
            [
                mine.fit_day_of_origin(month=month, origin=o)
                for o in sub["power_fcst_init_time"].to_list()
            ]
        )
        for day in sorted({int(d) for d in fit_day if d > 0}):
            pick = (fit_day == day) & (lead >= 0) & (lead < 6)
            shares = [
                json.loads(f.read_text()).get("share_train_rows_newer")
                for f in log_dir.glob(f"{month}_d{day}_s*.json")
            ]
            shares = [x for x in shares if x is not None]
            rows.append(
                {
                    "month": month, "fit_day": day, "n": int(pick.sum()),
                    "w_minus_m": float((crps["W"][pick] - crps["M"][pick]).mean()),
                    "p_minus_m": float((crps["P"][pick] - crps["M"][pick]).mean()),
                    "share": float(np.mean(shares)) if shares else float("nan"),
                }
            )  # fmt: skip
    frame = pl.DataFrame(rows)
    charts_dir().mkdir(parents=True, exist_ok=True)
    frame.write_parquet(cache)
    return frame


def by_fit_day_chart(*, table: pl.DataFrame) -> alt.TopLevelMixin:
    """Return W minus M and P minus M at series 28 per fit day, weighted by scored rows."""
    summary = (
        table.group_by("fit_day")
        .agg(
            W=(pl.col("w_minus_m") * pl.col("n")).sum() / pl.col("n").sum(),
            P=(pl.col("p_minus_m") * pl.col("n")).sum() / pl.col("n").sum(),
        )
        .unpivot(index="fit_day", variable_name="arm", value_name="difference")
        .sort("fit_day")
    )
    print(summary, flush=True)
    return (
        alt.Chart(summary)  # ty: ignore[unresolved-attribute]
        .mark_bar()
        .encode(
            x=alt.X(
                "fit_day:O", title="day of the month of the fit (refit at the start of the day)"
            ),
            xOffset="arm:N",
            y=alt.Y("difference:Q", title="arm minus M, CRPS (points of capacity)"),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["W", "P"], range=[ARM_COLOURS["W"], ARM_COLOURS["P"]]),
                title="arm (W weekly refit, P placebo)",
            ),
        )
        .properties(width=WIDTH_PX, height=220)
    )


def share_chart(*, table: pl.DataFrame) -> alt.TopLevelMixin:
    """Return W minus M at series 28 against the share of newer training rows, per cut-off."""
    frame = table.drop_nulls("share").with_columns(share_percent=pl.col("share") * 100)
    points = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, color=ARM_COLOURS["W"], size=50, opacity=0.8)
        .encode(
            x=alt.X("share_percent:Q", title="share of training rows newer than the day-0 fit (%)"),
            y=alt.Y("w_minus_m:Q", title="W minus M, CRPS (points of capacity)"),
        )
    )
    zero = alt.Chart().mark_rule(color="#888", strokeDash=[4, 3]).encode(y=alt.datum(0))  # ty: ignore[unresolved-attribute]
    return alt.layer(points, zero).properties(width=WIDTH_PX, height=240)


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
        table = cutoff_table()
        save(chart=by_fit_day_chart(table=table), name="by_fit_day_series_28", out_dir=args.out_dir)
        save(chart=share_chart(table=table), name="share_of_newer_rows", out_dir=args.out_dir)

    raise SystemExit(mine.run_guarded(phase="figures", arm="-", main=draw))


if __name__ == "__main__":
    main()
