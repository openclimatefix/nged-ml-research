# ruff: noqa: E402
"""Post-hoc tables and figures of experiment 783, read from the scorer's output and the tables.

Everything here is post hoc and labelled so on the page. The script reads the 60 per-seed tables of
`e00783_predict.py`, rebuilds the rows and farm-days with `e00783_score`'s functions, and writes
`scores/report_tables.txt`, `scores/day_arms.parquet` (private), and the figures. Farm labels are a
private random shuffle (`scores/labels.json`, never committed); figures carry no farm label, no
date, and no identifier.

    PYTHONPATH=<618, 666, 742, 743, 745, 775, and 783 folders> \
        systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
        .venv/bin/python ml-experiments/00783-*/e00783_report.py <figure folder>
"""

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import altair as alt
import e00783_common as paths
import e00783_score as score
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

WIDTH = charts.CONTENT_WIDTH_PX
SERIES = ["R0 (cap 1.0)", "PB (cap 1.025)"]
COLOURS = [ocf.BLACK_1, ocf.DATA_GREEN]


def optimise(path: Path) -> None:
    """Run svgo on a figure."""
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=False,
    )


def save(*, chart: alt.TopLevelMixin, name: str, folder: Path) -> None:
    """Write a chart as an optimised SVG."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.svg"
    chart.save(path)
    optimise(path)


def labels(*, farms: list[str]) -> dict[str, str]:
    """Return the private shuffled labels, drawing them once with the operating system's entropy."""
    path = paths.DATA_DIR / "scores" / "labels.json"
    if path.exists():
        return json.loads(path.read_text())
    order = np.random.default_rng(int.from_bytes(os.urandom(8))).permutation(len(farms))
    out = {farm: f"Solar farm {chr(65 + int(k))}" for farm, k in zip(farms, order, strict=True)}
    path.write_text(json.dumps(out))
    return out


def key(*, label: str, kind: str, colour: str, dash: list[int]) -> alt.LayerChart | alt.FacetChart:
    """Return one key entry whose glyph is drawn with the same mark as the plot's."""
    data = alt.Data(values=[{"x0": 0.0, "x1": 1.0, "xm": 0.5, "xt": 1.3, "y": 0, "label": label}])
    x = alt.X("x0:Q", axis=None, scale=alt.Scale(domain=[0, 8]))
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-1, 1]))
    if kind == "dot":
        glyph = (
            alt.Chart(data)
            .mark_circle(size=40, color=colour)
            .encode(x=alt.X("xm:Q", axis=None, scale=alt.Scale(domain=[0, 8])), y=y)  # ty: ignore[missing-attribute]
        )
    else:
        glyph = (
            alt.Chart(data)
            .mark_rule(
                color=colour,
                strokeDash=dash,
                strokeWidth=9 if kind == "band" else 2,
                opacity=0.6 if kind == "band" else 1.0,
            )
            .encode(x=x, x2="x1:Q", y=y)  # ty: ignore[missing-attribute]
        )
    text = (
        alt.Chart(data)
        .mark_text(align="left", fontSize=11, color=ocf.TEXT)
        .encode(x=alt.X("xt:Q", axis=None, scale=alt.Scale(domain=[0, 8])), y=y, text="label:N")  # ty: ignore[missing-attribute]
    )
    return alt.layer(glyph, text).properties(width=190, height=18)


def main() -> None:  # noqa: PLR0915 - one linear report
    """Write the tables and figures."""
    figure_folder = Path(sys.argv[1])
    seeds = list(paths.SEEDS)
    keys, r0 = score.load_arm(arm="R0", seeds=seeds)
    _, pb = score.load_arm(arm="PB", seeds=seeds)
    rows, days = score.build_rows(keys=keys)
    frame = score.Frame(rows=rows, days=days)
    q = {"R0": r0.mean(axis=1).astype(np.float64), "PB": pb.mean(axis=1).astype(np.float64)}
    names = labels(farms=sorted(rows["farm"].unique().to_list()))
    out = []
    # Per farm-day peaks.
    present = days.filter(pl.col("fd_id").is_in(frame.day_present.tolist())).sort("fd_id")
    day = present.with_columns(
        peak_R0=pl.Series(frame.peaks(qmean_mw=q["R0"])),
        peak_PB=pl.Series(frame.peaks(qmean_mw=q["PB"])),
        month=pl.col("valid_date").dt.month(),
        label=pl.col("farm").replace_strict(names),
    ).with_columns(
        fail_R0=pl.col("obs_peak_mw") > pl.col("peak_R0"),
        fail_PB=pl.col("obs_peak_mw") > pl.col("peak_PB"),
        bind_R0=pl.col("peak_R0") >= 0.995 * pl.col("new_mw"),
        gap_R0=(pl.col("obs_peak_mw") - pl.col("peak_R0")) / pl.col("capacity_mw") * 100.0,
    )
    day.write_parquet(paths.DATA_DIR / "scores" / "day_arms.parquet")
    chosen = day.filter(pl.col("eligible") & pl.col("clear"))
    out.append(
        f"eligible forecast-clear farm-days: {chosen.height}; R0 failing {chosen['fail_R0'].sum()}"
        f", PB failing {chosen['fail_PB'].sum()}; R0 farm-days with q99 peak within 0.5% of"
        " the cap:"
        f" {chosen['bind_R0'].sum()} ({chosen['bind_R0'].mean():.1%}); of R0's failing farm-days,"
        f" {chosen.filter(pl.col('fail_R0'))['bind_R0'].sum()} bind"
    )
    for tag, expr in (
        ("refit", pl.col("refit").dt.strftime("%m")),
        ("calendar month", pl.col("month")),
        ("block (14-day origin blocks, counted from 1)", pl.col("block") + 1),
        ("farm (shuffled label)", pl.col("label")),
    ):
        table = (
            chosen.group_by(expr.alias("group"))
            .agg(
                n=pl.len(),
                fail_R0=pl.col("fail_R0").sum(),
                fail_PB=pl.col("fail_PB").sum(),
                bind_R0=pl.col("bind_R0").sum(),
            )
            .sort("group")
        )
        out.append(f"-- by {tag} --\n{table}")
    # Coverage and tail losses of the seed-mean forecasts on the scored rows.
    sc = frame.scored
    a = frame.actual[sc]
    for arm in ("R0", "PB"):
        f = q[arm][sc] / frame.cap[sc, None]
        cover = {
            lv: float((a <= f[:, i]).mean())
            for lv, i in (("q01", 0), ("q05", 1), ("q95", 9), ("q99", 10))
        }
        out.append(f"coverage {arm}: {cover}")
        d = a[:, None] - f
        med_minus_mean = (f[:, 5] - f.mean(axis=1)) * 100.0
        per_farm = (
            pl.DataFrame({"farm": rows["farm"].to_numpy()[sc], "d": med_minus_mean})
            .group_by("farm")
            .agg(pl.col("d").mean())
            .with_columns(label=pl.col("farm").replace_strict(names))
            .sort("label")
            .select("label", pl.col("d").round(4))
        )
        out.append(f"median minus 11-level mean, points of capacity, {arm}:\n{per_farm}")
        del d
    report = "\n".join(out)
    (paths.DATA_DIR / "scores" / "report_tables.txt").write_text(report)
    print(report)
    # Figure 1: the contrasts.
    verdict = json.loads((paths.DATA_DIR / "scores" / "verdict.json").read_text())
    rows_c = []
    for metric, label in (
        ("B", "Share of clear days above q99 (points)"),
        ("crps", "Daylight CRPS (points of capacity)"),
    ):
        c = verdict["contrast"][metric]
        rows_c.append({"metric": label, **c})
    panels = []
    for r in rows_c:
        data = alt.Data(values=[r])
        panel = (
            alt.Chart(alt.Data(values=[{"x": 0}]))
            .mark_rule(color=ocf.BLACK_1, strokeDash=[4, 3])
            .encode(x="x:Q")  # ty: ignore[missing-attribute]
            + alt.Chart(data)
            .mark_rule(color=ocf.DATA_GREEN, strokeWidth=3)
            .encode(x=alt.X("low_fam:Q", title=r["metric"]), x2="high_fam:Q")  # ty: ignore[missing-attribute]
            + alt.Chart(data)
            .mark_point(color=ocf.DATA_GREEN, filled=True, size=90)
            .encode(x="point:Q")  # ty: ignore[missing-attribute]
        ).properties(width=WIDTH - 40, height=60)
        panels.append(panel)
    save(
        chart=alt.vconcat(*panels).resolve_scale(x="independent"),  # ty: ignore[invalid-argument-type]
        name="fig1_contrasts",
        folder=figure_folder,
    )
    # Figure 2: the farm-days whose observed peak beats R0's largest q99 (chosen on R0 alone).
    failing = chosen.filter(pl.col("fail_R0")).sort("obs_peak_mw", descending=True)
    pieces = []
    for k, row in enumerate(failing.iter_rows(named=True), start=1):
        mask = (frame.day_id == row["fd_id"]) & rows["day_ahead"].to_numpy()
        idx = np.flatnonzero(mask & sc)
        hours = (
            rows["time"].to_numpy()[idx] - rows["time"].to_numpy()[idx].astype("datetime64[D]")
        ) / np.timedelta64(1, "h")
        cap = frame.cap[idx]
        for j, i in enumerate(idx):
            pieces.append(
                {
                    "day": f"Farm-day {k}",
                    "hour": float(hours[j]),
                    "observed": float(frame.actual[i]),
                    "R0": float(q["R0"][i, 10] / cap[j]),
                    "PB": float(q["PB"][i, 10] / cap[j]),
                }
            )
    long = pl.DataFrame(pieces)
    cells = []
    for name in sorted(long["day"].unique().to_list()):
        data = alt.Data(values=long.filter(pl.col("day") == name).to_dicts())
        layers = [
            alt.Chart(data)
            .mark_circle(size=14, color=ocf.BRAND_ORANGE)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("hour:Q", title="Hour of the day (UTC)"),
                y=alt.Y("observed:Q", title="Share of capacity"),
            )
        ]
        layers.extend(
            alt.Chart(data)
            .mark_line(color=colour, strokeDash=dash, strokeWidth=1.8)
            .encode(x="hour:Q", y=f"{series}:Q")  # ty: ignore[missing-attribute]
            for series, colour, dash in (
                ("R0", ocf.BLACK_1, [1, 0]),
                ("PB", ocf.DATA_GREEN, [5, 3]),
            )
        )
        cells.append(alt.layer(*layers).properties(width=WIDTH // 3 - 70, height=100, title=name))
    keys = alt.hconcat(
        key(label="Observed power", kind="dot", colour=ocf.BRAND_ORANGE, dash=[1, 0]),
        key(label="Largest q99, cap 1.0", kind="line", colour=ocf.BLACK_1, dash=[1, 0]),
        key(label="Largest q99, cap 1.025", kind="line", colour=ocf.DATA_GREEN, dash=[5, 3]),
    )
    grid = alt.vconcat(keys, *(alt.hconcat(*cells[i : i + 3]) for i in range(0, len(cells), 3)))
    save(chart=grid, name="fig2_gallery", folder=figure_folder)
    # Figure 3: the whole 14-day forecast of the origin that holds farm-day 1.
    first = failing.row(0, named=True)
    sel = (rows["time_series_id"].to_numpy() == first["time_series_id"]) & (
        rows["init_time"].to_numpy() == np.datetime64(first["init_time"].replace(tzinfo=None))
    )
    idx = np.flatnonzero(sel)
    horizon = pl.DataFrame(
        {
            "days": rows["days"].to_numpy()[idx] + 0.5,
            "observed": frame.actual[idx],
            "q05": q["R0"][idx, 1] / frame.cap[idx],
            "q95": q["R0"][idx, 9] / frame.cap[idx],
            "q50": q["R0"][idx, 5] / frame.cap[idx],
            "R0": q["R0"][idx, 10] / frame.cap[idx],
            "PB": q["PB"][idx, 10] / frame.cap[idx],
        }
    )
    data = alt.Data(values=horizon.to_dicts())
    x = alt.X("days:Q", title="Days since the 12:00 UTC origin", scale=alt.Scale(domain=[0, 14]))
    layers3 = [
        alt.Chart(data)
        .mark_area(color=ocf.DATA_SKY_LIGHT, opacity=0.6)
        .encode(x=x, y=alt.Y("q05:Q", title="Share of capacity"), y2="q95:Q"),  # ty: ignore[missing-attribute]
        alt.Chart(data).mark_circle(size=12, color=ocf.BRAND_ORANGE).encode(x=x, y="observed:Q"),  # ty: ignore[missing-attribute]
        alt.Chart(data).mark_line(color=ocf.DATA_BLUE, strokeWidth=1).encode(x=x, y="q50:Q"),  # ty: ignore[missing-attribute]
        alt.Chart(data).mark_line(color=ocf.BLACK_1, strokeWidth=1.5).encode(x=x, y="R0:Q"),  # ty: ignore[missing-attribute]
        alt.Chart(data)
        .mark_line(color=ocf.DATA_GREEN, strokeDash=[5, 3], strokeWidth=1.5)
        .encode(x=x, y="PB:Q"),  # ty: ignore[missing-attribute]
    ]
    keys3 = alt.hconcat(
        key(label="Observed power", kind="dot", colour=ocf.BRAND_ORANGE, dash=[1, 0]),
        key(label="Median", kind="line", colour=ocf.DATA_BLUE, dash=[1, 0]),
        key(label="q05 to q95 band", kind="band", colour=ocf.DATA_SKY_LIGHT, dash=[1, 0]),
    )
    keys3b = alt.hconcat(
        key(label="q99, cap 1.0", kind="line", colour=ocf.BLACK_1, dash=[1, 0]),
        key(label="q99, cap 1.025", kind="line", colour=ocf.DATA_GREEN, dash=[5, 3]),
    )
    fig3 = alt.vconcat(keys3, keys3b, alt.layer(*layers3).properties(width=WIDTH - 90, height=170))
    save(chart=fig3, name="fig3_horizon", folder=figure_folder)
    print("figures written to", figure_folder)


if __name__ == "__main__":
    paths.guarded_main(main)
