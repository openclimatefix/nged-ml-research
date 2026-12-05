"""Experiment 755: the capacity charts (charts 1 to 9 of the plan), as optimised SVG files.

Series 27 and 28 are grid supply points, not generators, so the charts name them and may put
calendar dates on the axes. PV_Live is public data. **No chart may show a farm label, a farm
size, or any series from an injected run.** The charts read these inputs only:

- the as-of paths, the agreement table, and the knee table (uninjected runs);
- the scalar pooled recoveries by injected size, with the farm label dropped (chart 4), and the
  placebo recoveries, which are scalars of fits on placebo series (chart 5);
- the uninjected runs' profiles and responses (charts 6 to 8).

`published_frame` checks every frame through `common.assert_publishable` before it is drawn.

Charts (the S-cap charts, number 10, belong to `e00755_figures.py`):

1. `capacity_paths_<series>.svg`: the as-of monthly paths, with the season-year bars and intervals;
2. `season_year_agreement.svg`: a dot and interval per method, one panel per series;
3. `ratio_panels.svg`: probe over convex and probe over PV_Live AC by season-year;
4. `recovery_by_injected_size.svg`: recovered against injected MW, with the 1:1 line;
5. `placebo_recovery.svg`: placebo recoveries against the 0.20 and 0.40 lines;
6. `knee_profiles.svg`: the residual sum of squares against the knee, per method;
7. `binned_response.svg`: the binned response against `u_dc` with the fitted soft minimum;
8. `probe_response.svg`: the surrogate probe's response against `s_ac` for one summer per series;
9. `ratio_over_fold_window.svg`: `r(origin)` over three folds' step-2 and fine-tuning windows.

Usage: `python e00755_capacity_figures.py [--out DIR]`. The default `DIR` is
`.claude/scratch/e755_figures/`; pass the docs folder only after the results review.
"""

import argparse
import subprocess
import textwrap
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00755_common as common
import e00755_convex as convex
import e00755_inputs as inputs
import e00755_paths as paths_module
import numpy as np
import polars as pl
from plotting import ocf_theme

WIDTH: Final[int] = 680
"""The width of the docs text column (`studies.charts.CONTENT_WIDTH_PX`)."""
PLOT_WIDTH: Final[int] = WIDTH - 90
WRAP: Final[int] = 110
SERIES_LABEL: Final[dict[int, str]] = {
    28: "Series 28 (Bicker Fen 132kV, D1)",
    27: "Series 27 (Walpole 132kV, D6)",
}
PROBE750_LABEL: Final[str] = "Probe of exp. 750 (lag-masked)"
PATH_LABEL: Final[dict[str, str]] = {
    "probe": "Surrogate probe",
    "convex": "Convex fit",
    "pvlive": "PV_Live (AC at DC:AC 1.25)",
    "pvlive_stale": "PV_Live 12 months late",
}
PATH_COLOUR: Final[dict[str, str]] = {
    "Surrogate probe": ocf_theme.BRAND_ORANGE,
    "Convex fit": ocf_theme.DATA_BLUE,
    "PV_Live (AC at DC:AC 1.25)": ocf_theme.DATA_PURPLE,
    "PV_Live 12 months late": "#9A9A9A",
    PROBE750_LABEL: ocf_theme.DATA_GREEN,
}
METHOD_LABEL: Final[dict[str, str]] = {
    "probe": "Surrogate probe",
    "convex": "Convex fit",
    "pvlive": "PV_Live",
}
PANEL_ORDER: Final[list[str]] = [SERIES_LABEL[28], SERIES_LABEL[27]]
"""Facet rows and panels put series 28 first, then series 27."""
ROW_HEADER: Final[alt.Header] = alt.Header(
    labelAngle=0, labelOrient="top", labelAnchor="start", labelLimit=0, title=None
)
"""Row headers sit above their panel, horizontal, so they cannot collide with the y-axis title."""
FOLDS: Final[tuple[str, ...]] = ("2025-12", "2026-03", "2026-06")
STEP2_DAYS: Final[int] = 730
SCRATCH_DIR: Final[Path] = common.CODE_DIR.parents[1] / ".claude" / "scratch" / "e755_figures"
SVGO_LIMIT_BYTES: Final[int] = 500_000
NO_CLIP_X: Final[float] = 1.08
"""The x position of the "no clip" point on the knee axis."""


def lines(*text: str) -> list[str]:
    """Wrap the text to the plot area's width and return the lines for a title or subtitle."""
    return [line for part in text for line in textwrap.wrap(part, WRAP)]


def published_frame(*, frame: pl.DataFrame, what: str) -> pl.DataFrame:
    """Return the frame after checking that it holds no farm column."""
    common.assert_publishable(frame=frame, what=what)
    return frame


def save(*, chart: alt.TopLevelMixin, out: Path, name: str) -> None:
    """Write a chart as SVG, optimise it with svgo, and check its size against the 500 KB hook."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    size = path.stat().st_size
    if size > SVGO_LIMIT_BYTES:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {path} ({size:,} bytes)", flush=True)


def path_scale(*, paths: pl.DataFrame) -> pl.DataFrame:
    """Return the paths in MW of AC: PV_Live and its stale copy divided by the DC:AC ratio."""
    return paths.with_columns(
        ac_mw=pl.when(pl.col("path").is_in(["pvlive", "pvlive_stale"]))
        .then(pl.col("value_mw") / common.DC_AC_CENTRE)
        .otherwise(pl.col("value_mw")),
        label=pl.col("path").replace(PATH_LABEL),
    )


def probe750_path(*, probe750: pl.DataFrame, series: int) -> pl.DataFrame:
    """Return the median over seeds of the experiment 750 probe at each refit month, as a path."""
    return (
        probe750.filter(pl.col("series") == series)
        .group_by("window_end")
        .agg(ac_mw=pl.col("capacity_mw").median())
        .select(knot="window_end", ac_mw="ac_mw", label=pl.lit(PROBE750_LABEL))
        .sort("knot")
    )


def read_probe750() -> pl.DataFrame | None:
    """Return `capacity/probe750.parquet`, or None if the file is absent."""
    path = common.CAPACITY_DIR / "probe750.parquet"
    return pl.read_parquet(path) if path.exists() else None


def chart_capacity_paths(
    *,
    paths: pl.DataFrame,
    agreement: pl.DataFrame,
    series: int,
    probe750: pl.DataFrame | None = None,
) -> alt.Chart:
    """Chart 1: the three as-of paths and the stale path of a series, with season-year intervals.

    The lag-masked probe of experiment 750, when given, is a dashed path outside the verdict.
    """
    p = published_frame(
        frame=path_scale(paths=paths.filter(pl.col("series") == series)), what="paths"
    )
    if probe750 is not None:
        extra = probe750_path(probe750=probe750, series=series)
        p = pl.concat([p, extra], how="diagonal_relaxed")
    a = agreement.filter(pl.col("series") == series)
    bars = []
    for label, lo, mid, hi in (
        ("Surrogate probe", "probe_p10_mw", "probe_p50_mw", "probe_p90_mw"),
        ("Convex fit", "convex_p10_mw", "convex_p50_mw", "convex_p90_mw"),
    ):
        bars.append(
            a.select(
                label=pl.lit(label),
                start=pl.datetime(pl.col("season_year"), 9, 1, time_zone="UTC"),
                end=pl.datetime(pl.col("season_year") + 1, 9, 1, time_zone="UTC").clip(
                    upper_bound=common.SELECTION_END
                ),
                low=pl.col(lo),
                mid=pl.col(mid),
                high=pl.col(hi),
            )
        )
    season = published_frame(frame=pl.concat(bars), what="season-year bars")
    present = [label for label in PATH_COLOUR if label in set(p["label"].to_list())]
    colour = alt.Color(
        "label:N",
        scale=alt.Scale(domain=present, range=[PATH_COLOUR[label] for label in present]),
        legend=alt.Legend(title=None, orient="top", columns=3, labelLimit=0),
    )
    knot_years = {moment.year for moment in p["knot"].to_list()}
    first_year, last_year = min(knot_years), max(knot_years)
    september = [
        alt.DateTime(year=y, month="sep", date=1) for y in range(first_year, last_year + 1)
    ]
    line = (
        alt.Chart(p)  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(
                "knot:T",
                title="Knot (month start)",
                axis=alt.Axis(format="%b %Y", values=september, labelAngle=0),
            ),
            y=alt.Y("ac_mw:Q", title="AC capacity (MW)"),
            color=colour,
        )
    )
    bar = (
        alt.Chart(season)  # ty: ignore[unresolved-attribute]
        .mark_rect(opacity=0.18)
        .encode(
            x="start:T",
            x2="end:T",
            y=alt.Y("low:Q"),
            y2="high:Q",
            color=colour,
        )
    )
    mid = (
        alt.Chart(season)  # ty: ignore[unresolved-attribute]
        .mark_rule(strokeWidth=2, opacity=0.6)
        .encode(x="start:T", x2="end:T", y="mid:Q", color=colour)
    )
    return (bar + mid + line).properties(
        width=PLOT_WIDTH,
        height=220,
        title=alt.TitleParams(
            text=SERIES_LABEL[series],
            subtitle=lines(
                "Lines: as-of monthly paths (each knot read data at least 7 days old, PV_Live "
                "48 hours). Shaded bands: season-year 80% intervals, September to August, the "
                "last cut at 30 June 2026. PV_Live is its latest revision, so it looks ahead.",
                "Capacity in MW of AC; no estimate is the truth.",
            ),
        ),
    )


def chart_agreement(*, agreement: pl.DataFrame) -> alt.VConcatChart:
    """Chart 2: one dot and 80% interval per method and season-year, one panel per series."""
    rows = []
    for method, lo, mid, hi in (
        ("probe", "probe_p10_mw", "probe_p50_mw", "probe_p90_mw"),
        ("convex", "convex_p10_mw", "convex_p50_mw", "convex_p90_mw"),
        ("pvlive", "pv_ac_low_mw", "pv_ac_mw", "pv_ac_high_mw"),
    ):
        rows.append(
            agreement.select(
                "series",
                season=pl.format("{}/{}", pl.col("season_year"), (pl.col("season_year") + 1) % 100),
                method=pl.lit(METHOD_LABEL[method]),
                low=pl.col(lo),
                mid=pl.col(mid),
                high=pl.col(hi),
            )
        )
    data = published_frame(frame=pl.concat(rows), what="agreement dots")
    colour = alt.Color(
        "method:N",
        scale=alt.Scale(
            domain=list(METHOD_LABEL.values()),
            range=[ocf_theme.BRAND_ORANGE, ocf_theme.DATA_BLUE, ocf_theme.DATA_PURPLE],
        ),
        legend=alt.Legend(title=None, orient="top"),
    )
    panels = []
    for series in (28, 27):
        d = data.filter(pl.col("series") == series)
        base = alt.Chart(d).encode(
            x=alt.X("season:N", title="Season-year (September to August)"),
            color=colour,
            xOffset="method:N",
        )
        panels.append(
            (
                base.mark_rule(strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
                    y=alt.Y("low:Q", title="AC capacity (MW)"), y2="high:Q"
                )
                + base.mark_point(filled=True, size=70).encode(y="mid:Q")  # ty: ignore[unresolved-attribute]
            ).properties(
                width=PLOT_WIDTH,
                height=190,
                title=alt.TitleParams(
                    text=SERIES_LABEL[series],
                    subtitle=lines(
                        "Dot: median. Line: 80% interval, widened by the spread of recovery across "
                        "farms. PV_Live: its AC capacity at DC:AC 1.25, line for 1.1 to 1.5."
                    ),
                ),
            )
        )
    return alt.vconcat(*panels)


def chart_ratios(*, agreement: pl.DataFrame) -> alt.Chart:
    """Chart 3: probe over convex and probe over PV_Live AC, by season-year, per series."""
    long = pl.concat(
        [
            agreement.select(
                "series",
                season=pl.col("season_year"),
                ratio=pl.col("ratio_probe_over_convex"),
                pair=pl.lit("Probe over convex"),
            ),
            agreement.select(
                "series",
                season=pl.col("season_year"),
                ratio=pl.col("ratio_probe_over_pvlive_ac"),
                pair=pl.lit("Probe over PV_Live AC"),
            ),
        ]
    ).with_columns(panel=pl.col("series").replace_strict(SERIES_LABEL, return_dtype=pl.String))
    data = published_frame(frame=long, what="ratios")
    rule = alt.Chart(pl.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")  # ty: ignore[unresolved-attribute]
    line = (
        alt.Chart()  # ty: ignore[unresolved-attribute]
        .mark_line(point=True)
        .encode(
            x=alt.X("season:O", title="Season-year (starts in September)"),
            y=alt.Y("ratio:Q", title="Ratio of the two median estimates"),
            color=alt.Color(
                "pair:N",
                scale=alt.Scale(
                    domain=["Probe over convex", "Probe over PV_Live AC"],
                    range=[ocf_theme.BRAND_ORANGE, ocf_theme.DATA_BLUE],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
    )
    return (
        (rule + line)
        .properties(width=PLOT_WIDTH, height=170)
        .facet(row=alt.Row("panel:N", title=None, header=ROW_HEADER, sort=PANEL_ORDER), data=data)
        .properties(
            title=alt.TitleParams(
                text="Ratios of the capacity estimates",
                subtitle=lines(
                    "Dashed line: the two estimates equal. Surrogate probe, calibrated."
                ),
            )
        )
    )


def recovery_by_size(*, table: pl.DataFrame) -> pl.DataFrame:
    """Return the median, minimum, and maximum recovered MW over farms, per method, series, size.

    The farm label is dropped: each row is a scalar pooled over the four farms.
    """
    per_farm = (
        table.filter(pl.col("kind") == "real")
        .with_columns(recovered_mw=pl.col("delta_mw"))
        .group_by("method", "series", "mw", "farm")
        .agg(m=pl.col("recovered_mw").median())
    )
    return per_farm.group_by("method", "series", "mw").agg(
        median=pl.col("m").median(), low=pl.col("m").min(), high=pl.col("m").max()
    )


def chart_recovery(*, table: pl.DataFrame) -> alt.Chart:
    """Chart 4: recovered capacity against injected MW, by method and series, with the 1:1 line."""
    pooled = recovery_by_size(table=table).with_columns(
        method_label=pl.col("method").replace(METHOD_LABEL),
        panel=pl.col("series").replace_strict(SERIES_LABEL, return_dtype=pl.String),
    )
    data = published_frame(frame=pooled, what="recovery by size")
    limit = float(max(common.INJECTION_MW)) * 1.2
    one = pl.DataFrame({"x": [0.0, limit], "y": [0.0, limit]})
    diag = alt.Chart(one).mark_line(strokeDash=[4, 4], color="#666666").encode(x="x:Q", y="y:Q")  # ty: ignore[unresolved-attribute]
    base = alt.Chart().encode(
        x=alt.X("mw:Q", title="Injected capacity (MW of farm output)"),
        color=alt.Color(
            "method_label:N",
            scale=alt.Scale(
                domain=["Surrogate probe", "Convex fit"],
                range=[ocf_theme.BRAND_ORANGE, ocf_theme.DATA_BLUE],
            ),
            legend=alt.Legend(title=None, orient="top"),
        ),
    )
    layer = base.mark_rule(strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
        y=alt.Y("low:Q", title="Recovered capacity (MW)"), y2="high:Q"
    ) + base.mark_point(filled=True, size=80).encode(y="median:Q")  # ty: ignore[unresolved-attribute]
    return (
        (diag + layer)
        .properties(width=PLOT_WIDTH, height=190)
        .facet(row=alt.Row("panel:N", title=None, header=ROW_HEADER, sort=PANEL_ORDER), data=data)
        .properties(
            title=alt.TitleParams(
                text="Recovery of an injected metered farm",
                subtitle=lines(
                    "Dot: median over four metered farms and two season-years. Line: lowest to "
                    "highest of the four farms' medians (farms unlabelled). Dashed: all recovered."
                ),
            )
        )
    )


def chart_placebo(*, table: pl.DataFrame) -> alt.Chart:
    """Chart 5: placebo recoveries by method and series, with the 0.20 and 0.40 lines."""
    data = published_frame(
        frame=table.filter(pl.col("kind") == "placebo")
        .select(
            "series",
            "recovery",
            method_label=pl.col("method").replace(METHOD_LABEL),
            panel=pl.col("series").replace_strict(SERIES_LABEL, return_dtype=pl.String),
        )
        .drop("series"),
        what="placebo recovery",
    )
    rules = pl.DataFrame(
        {
            "x": [common.GATE_PLACEBO_P95_PRIMARY, common.GATE_PLACEBO_P95_MAX],
            "limit": ["Primaries' limit (0.20)", "This experiment's gate (0.40)"],
        }
    )
    hist = (
        alt.Chart()  # ty: ignore[unresolved-attribute]
        .mark_bar(opacity=0.8)
        .encode(
            x=alt.X(
                "recovery:Q",
                bin=alt.Bin(maxbins=30),
                title="Placebo recovery (capacity change over injected MW)",
            ),
            y=alt.Y("count():Q", title="Fits"),
            color=alt.Color(
                "method_label:N",
                scale=alt.Scale(
                    domain=["Surrogate probe", "Convex fit"],
                    range=[ocf_theme.BRAND_ORANGE, ocf_theme.DATA_BLUE],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
    )
    marks = (
        alt.Chart(rules)  # ty: ignore[unresolved-attribute]
        .mark_rule(strokeDash=[4, 4], color="#444444")
        .encode(x="x:Q", tooltip="limit:N")
    )
    return (
        (hist + marks)
        .properties(width=PLOT_WIDTH, height=150)
        .facet(row=alt.Row("panel:N", title=None, header=ROW_HEADER, sort=PANEL_ORDER), data=data)
        .properties(
            title=alt.TitleParams(
                text="Placebo recovery: a farm profile with the weather link broken",
                subtitle=lines(
                    "A placebo keeps the season and time of day. Its recovery should be near 0. "
                    "Dashed lines: the two limits for the 95th percentile."
                ),
            )
        )
    )


def chart_knee_profiles(*, knee_rss: pl.DataFrame) -> alt.Chart:
    """Chart 6: relative residual sum of squares against the knee, per method (uninjected runs).

    Args:
        knee_rss: Columns `method`, `series`, `season_year`, and the list `rss` over `KNEE_GRID`.

    Returns:
        The chart of relative residual sum of squares against the knee.
    """
    rows = []
    for r in knee_rss.iter_rows(named=True):
        rss = np.array(r["rss"], dtype=np.float64)
        relative = rss / rss.min() - 1.0
        for knee, value in zip(common.KNEE_GRID, relative, strict=True):
            rows.append(
                {
                    "method": METHOD_LABEL[r["method"]],
                    "panel": SERIES_LABEL[r["series"]],
                    "season_year": str(r["season_year"]),
                    "knee": NO_CLIP_X if not np.isfinite(knee) else knee,
                    "relative_rss": float(value),
                }
            )
    data = published_frame(frame=pl.DataFrame(rows), what="knee profiles")
    line = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, opacity=0.8)
        .encode(
            x=alt.X(
                "knee:Q",
                title="Knee (plane-of-array load factor; 1.08 = no clip)",
                scale=alt.Scale(domain=[0.48, 1.1]),
            ),
            y=alt.Y("relative_rss:Q", title="Excess residual sum of squares"),
            detail="season_year:N",
            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=list(METHOD_LABEL.values()),
                    range=[ocf_theme.BRAND_ORANGE, ocf_theme.DATA_BLUE, ocf_theme.DATA_PURPLE],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
    )
    return (
        line.properties(width=PLOT_WIDTH, height=170)
        .facet(row=alt.Row("panel:N", title=None, header=ROW_HEADER, sort=PANEL_ORDER))
        .properties(
            title=alt.TitleParams(
                text="Where does the fit pick the AC:DC knee?",
                subtitle=lines(
                    "One line per season-year. Vertical axis: the residual sum of squares above "
                    "its value at the best knee, as a share of that value. A flat line means the "
                    "knee is not identified. "
                    "The implied DC:AC ratio is 1 over the knee, before system losses."
                ),
            )
        )
    )


def bin_means(*, x: np.ndarray, y: np.ndarray, n_bins: int = 20) -> pl.DataFrame:
    """Return the mean of `y` in `n_bins` equal-count bins of `x`."""
    order = np.argsort(x)
    chunks = np.array_split(order, n_bins)
    return pl.DataFrame(
        {
            "x": [float(x[c].mean()) for c in chunks if len(c)],
            "y": [float(y[c].mean()) for c in chunks if len(c)],
        }
    )


def binned_response_frame(
    *, site: inputs.SiteData, season_year: int, knee: float, label: str
) -> pl.DataFrame:
    """Return the binned convex response against `u_dc` and the fitted soft minimum, uninjected."""
    start, end = common.season_year_window(season_year=season_year)
    rows = inputs.window_rows(site=site, start=start, end=end)
    used, adjusted, capacity = convex.adjusted_response(site=site, rows=rows, knee=knee)
    day = site.u_dc[used] > 0.0
    binned = bin_means(x=site.u_dc[used][day], y=-adjusted[day])
    fitted = capacity * inputs.softmin(u=binned["x"].to_numpy(), knee=knee)
    return binned.with_columns(fitted=pl.Series(fitted), method=pl.lit(label))


def chart_binned_response(*, data: pl.DataFrame) -> alt.Chart:
    """Chart 7: binned response against `u_dc`, with the fitted soft minimum overlaid."""
    d = published_frame(frame=data, what="binned response")
    points = (
        alt.Chart(d)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=50)
        .encode(
            x=alt.X("x:Q", title="Plane-of-array irradiance over 1000 W/m2 (u_dc)"),
            y=alt.Y("y:Q", title="Solar-attributable load reduction (MW)"),
            color=alt.value(ocf_theme.DATA_BLUE),
        )
    )
    line = (
        alt.Chart(d)  # ty: ignore[unresolved-attribute]
        .mark_line(color=ocf_theme.BRAND_ORANGE, strokeWidth=2)
        .encode(x="x:Q", y="fitted:Q")
    )
    return (
        (points + line)
        .properties(width=PLOT_WIDTH, height=190)
        .facet(row=alt.Row("method:N", title=None, header=ROW_HEADER, sort=BINNED_ORDER))
        .properties(
            title=alt.TitleParams(
                text="Binned response against the plant's irradiance",
                subtitle=lines(
                    "Dots: the mean over 20 equal-count bins of one uninjected season-year. "
                    "Line: the fitted capacity times the soft minimum at the best knee."
                ),
            )
        )
    )


def chart_probe_response(*, data: pl.DataFrame) -> alt.Chart:
    """Chart 8: the surrogate probe's response against `s_ac` for one summer per series."""
    d = published_frame(frame=data, what="probe response")
    return (
        alt.Chart(d)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=14, opacity=0.35, color=ocf_theme.BRAND_ORANGE)
        .encode(
            x=alt.X("solar:Q", title="Fleet AC output per MW, minus the cell's mean"),
            y=alt.Y("response:Q", title="Probed response (MW), minus the cell's mean"),
        )
        .properties(width=PLOT_WIDTH, height=190)
        .facet(row=alt.Row("panel:N", title=None, header=ROW_HEADER, sort=PANEL_ORDER))
        .properties(
            title=alt.TitleParams(
                text="Surrogate probe: response against the plant's output",
                subtitle=lines(
                    "Each dot is one donor day in one probe cell, both axes minus the cell's mean "
                    "(uninjected run). The capacity is minus the slope."
                ),
            )
        )
    )


def ratio_window_frame(*, paths: pl.DataFrame, series: int) -> pl.DataFrame:
    """Return `r(origin)` for the rows of three folds' step-2 and fine-tuning windows.

    For each fold the refit is the fold's month start, and the window is the 730 days before it.
    `r = C(month_start(origin)) / C(refit)` is 1 at the refit.
    """
    out = []
    for fold in FOLDS:
        refit = datetime.fromisoformat(f"{fold}-01").replace(tzinfo=UTC)
        month = common.month_start(moment=refit - timedelta(days=STEP2_DAYS))
        while month <= refit:
            for path in paths["path"].unique().sort().to_list():
                rows = paths.filter((pl.col("path") == path) & (pl.col("series") == series))
                out.append(
                    {
                        "fold": fold,
                        "origin_month": month,
                        "path": PATH_LABEL[path],
                        "r": paths_module.ratio_at(rows=rows, origin=month, refit=refit),
                    }
                )
            month = common.add_months(moment=month, months=1)
    return pl.DataFrame(out)


def chart_ratio_window(*, data: pl.DataFrame, series: int) -> alt.Chart:
    """Chart 9: `r(origin)` over the step-2 and fine-tuning window of three folds."""
    d = published_frame(frame=data, what="ratio over fold window")
    present = [label for label in PATH_COLOUR if label in set(d["path"].to_list())]
    return (
        alt.Chart(d)  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("origin_month:T", title="Origin month"),
            y=alt.Y("r:Q", title=None),
            color=alt.Color(
                "path:N",
                scale=alt.Scale(domain=present, range=[PATH_COLOUR[label] for label in present]),
                legend=alt.Legend(title=None, orient="top", columns=2, labelLimit=0),
            ),
        )
        .properties(width=PLOT_WIDTH, height=130)
        .facet(
            row=alt.Row(
                "fold:N",
                title=None,
                header=alt.Header(
                    labelAngle=0,
                    labelOrient="top",
                    labelAnchor="start",
                    labelExpr="'Fold with the refit in ' + datum.value",
                ),
            )
        )
        .properties(
            title=alt.TitleParams(
                text=f"The S-cap ratio r over each fold's window ({SERIES_LABEL[series]})",
                subtitle=lines(
                    "Vertical axis: r, the ratio of capacity to the fold's refit capacity. "
                    "r multiplies the two solar columns of arm S. It is 1 on every test row, "
                    "because the refit month is the test month."
                ),
            )
        )
    )


BINNED_ORDER: Final[list[str]] = [f"Convex fit, {SERIES_LABEL[s]}" for s in (28, 27)]
PROBE_DISPLAY_SEASON_YEAR: Final[int] = 2024
"""The season-year of charts 7 and 8 (2024/25), which ends before `SELECTION_END`."""


def knee_profile_frame(*, base: Path, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the three methods' knee profiles, one row per method, series, and season-year."""
    from e00755_table import pvlive_knee_profile  # ty: ignore[unresolved-import]

    probe = pl.read_parquet(base / "probe_seasonyear.parquet")
    rows = [
        {"method": "probe", "series": r["series"], "season_year": r["key"], "rss": r["knee_rss"]}
        for r in probe.iter_rows(named=True)
    ]
    rows += [
        {
            "method": "convex",
            "series": r["series"],
            "season_year": r["season_year"],
            "rss": r["knee_rss"],
        }
        for r in pl.read_parquet(base / "convex_seasonyear.parquet").iter_rows(named=True)
    ]
    for series in common.SERIES:
        site = inputs.site_data(frame=frame, series=series)
        for season_year in common.SEASON_YEARS:
            start, end = common.season_year_window(season_year=season_year)
            rows_ = inputs.window_rows(site=site, start=start, end=end)
            profile = pvlive_knee_profile(site=site, rows=rows_, n_resamples=0)
            rows.append(
                {
                    "method": "pvlive",
                    "series": series,
                    "season_year": season_year,
                    "rss": profile.rss.tolist(),
                }
            )
    return pl.DataFrame(rows)


def binned_frames(*, frame: pl.DataFrame, knee_table: pl.DataFrame) -> pl.DataFrame:
    """Return chart 7's binned convex responses at each series' best convex knee (uninjected)."""
    parts = []
    for series in common.SERIES:
        site = inputs.site_data(frame=frame, series=series)
        row = knee_table.filter(
            (pl.col("method") == "convex")
            & (pl.col("series") == series)
            & (pl.col("season_year") == PROBE_DISPLAY_SEASON_YEAR)
        )
        k_star = row["k_star"][0]
        knee = common.NO_CLIP if k_star is None or not np.isfinite(k_star) else float(k_star)
        parts.append(
            binned_response_frame(
                site=site,
                season_year=PROBE_DISPLAY_SEASON_YEAR,
                knee=knee,
                label=f"Convex fit, {SERIES_LABEL[series]}",
            )
        )
    return pl.concat(parts)


def probe_response_frame(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return chart 8's within-cell response against `s_ac` of one uninjected summer per series."""
    import e00755_probe as probe  # ty: ignore[unresolved-import]

    parts = []
    for series in common.SERIES:
        site = inputs.site_data(frame=frame, series=series)
        start, end = common.season_year_window(season_year=PROBE_DISPLAY_SEASON_YEAR)
        rows = inputs.window_rows(site=site, start=start, end=end)
        result = probe.cell_responses(site=site, rows=rows)
        if result is None:
            continue
        solar, response = result
        parts.append(
            pl.DataFrame(
                {"solar": solar, "response": response, "panel": SERIES_LABEL[series]}
            ).sample(n=min(800, len(solar)), seed=common.BOOTSTRAP_SEED)
        )
    return pl.concat(parts)


def main() -> None:
    """Draw every capacity chart from the stored tables; charts 6 to 8 read uninjected runs only."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=SCRATCH_DIR)
    arguments = parser.parse_args()
    base = common.CAPACITY_DIR
    out = arguments.out
    paths = pl.read_parquet(common.PATHS_PATH)
    agreement = pl.read_parquet(base / "agreement_table.parquet")
    knee_table = pl.read_parquet(base / "knee_table.parquet")
    frame = pl.read_parquet(common.FRAME_PATH)
    probe750 = read_probe750()
    recoveries = pl.concat(
        [pl.read_parquet(base / f"recoveries_{m}.parquet") for m in ("convex", "probe")],
        how="diagonal_relaxed",
    )
    for series in common.SERIES:
        save(
            chart=chart_capacity_paths(
                paths=paths, agreement=agreement, series=series, probe750=probe750
            ),
            out=out,
            name=f"capacity_paths_{series}",
        )
        save(
            chart=chart_ratio_window(
                data=ratio_window_frame(paths=paths, series=series), series=series
            ),
            out=out,
            name=f"ratio_over_fold_window_{series}",
        )
    save(chart=chart_agreement(agreement=agreement), out=out, name="season_year_agreement")
    save(chart=chart_ratios(agreement=agreement), out=out, name="ratio_panels")
    if out.resolve() == common.DOCS_DIR.resolve():
        print("skipped recovery_by_injected_size.svg: that chart must stay private", flush=True)
    else:
        save(chart=chart_recovery(table=recoveries), out=out, name="recovery_by_injected_size")
    save(
        chart=chart_placebo(table=recoveries.drop("farm", "distance_band")),
        out=out,
        name="placebo_recovery",
    )
    save(
        chart=chart_knee_profiles(knee_rss=knee_profile_frame(base=base, frame=frame)),
        out=out,
        name="knee_profiles",
    )
    save(
        chart=chart_binned_response(data=binned_frames(frame=frame, knee_table=knee_table)),
        out=out,
        name="binned_response",
    )
    save(
        chart=chart_probe_response(data=probe_response_frame(frame=frame)),
        out=out,
        name="probe_response",
    )


if __name__ == "__main__":
    main()
