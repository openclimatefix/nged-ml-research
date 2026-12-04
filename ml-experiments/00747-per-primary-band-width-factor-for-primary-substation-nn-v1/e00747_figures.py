# ruff: noqa: E501
"""Experiment 747: the figures of the page (SVG, optimised with svgo).

Usage: python e00747_figures.py [score folder] [output folder] [experiments data folder]

Reads the tables of `e00747_calibrate.py` and the stored prediction sets `parent-u` and `parent-c`,
and writes into `docs/ml-experiments/00747-*/`:

- `band_coverage.svg`: coverage of the 50%, 80%, 90%, and 98% bands per arm, against nominal.
- `coverage_by_month.svg` and `coverage_by_lead_day.svg`: q05-to-q95 coverage of U, K, C, and CF.
- `crps_contrasts.svg`: C1, C2, C3, and C4 with their 98.33% block intervals.
- `factors.svg`: the walk-forward factors of arm C per Primary and origin month.
- `example_<n>.svg`: day-ahead and 14-day forecasts, uncalibrated against calibrated bands.

The Primaries are substations, so their labels and dates are shown; no NGED generator appears.
"""

import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00704_score as s704  # ty: ignore[unresolved-import]
import plotting.ocf_theme as ocf
import polars as pl
from studies.charts import CONTENT_WIDTH_PX
from studies.experiment_store import read_predictions
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final = "00747-per-primary-band-width-factor-for-primary-substation-nn-v1"
ROW_SET_ID: Final = "backtest_year_2025_11_to_2026_10_daily_12utc"
REPO: Final = Path(__file__).resolve().parents[2]
WIDTH: Final = CONTENT_WIDTH_PX - 120
COLOURS: Final = {
    "U": ocf.DATA_BLUE,
    "K": ocf.DATA_GREEN,
    "C": ocf.BRAND_ORANGE,
    "P": ocf.DATA_SKY,
    "CF": ocf.DATA_PURPLE,
}
ARM_LABEL: Final = {
    "U": "U: uncalibrated (as served)",
    "K": "K: factor minimising CRPS",
    "C": "C: factor matching 90% coverage",
    "P": "P: one factor for all Primaries",
    "CF": "CF: C fitted once, never refitted",
}
SCOPE: Final = (
    "16 Primaries, origin months 2025-12 to 2026-06, daily 12:00 UTC origins, leads 0 to 14 days"
)


def wrap(*, text: str, width: int = 95) -> list[str]:
    """Split a title or subtitle into lines of at most `width` characters."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return [*lines, line]


def title(*, head: str, sub: str) -> alt.TitleParams:
    """Return a wrapped title with a subtitle."""
    return alt.TitleParams(
        wrap(text=head), subtitle=wrap(text=sub, width=105), anchor="start", fontSize=13
    )


def save(*, chart: alt.TopLevelMixin, path: Path) -> None:
    """Write a chart as SVG and optimise it with svgo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    print("wrote", path, f"({path.stat().st_size / 1000:.0f} KB)")


def arm_colour(arms: list[str]) -> alt.Color:
    """Return a colour encoding over the arms' labels."""
    return alt.Color(
        "arm_label:N",
        title=None,
        scale=alt.Scale(domain=[ARM_LABEL[a] for a in arms], range=[COLOURS[a] for a in arms]),
        legend=alt.Legend(orient="top", columns=2, labelLimit=320),
    )


def band_coverage(*, scores: pl.DataFrame, out: Path) -> None:
    """Draw the coverage of each central band per arm, with the nominal value as a tick."""
    arms = ["U", "K", "C", "P"]
    data = (
        scores.filter(
            (pl.col("scope_kind") == "all")
            & pl.col("system").is_in(arms)
            & pl.col("metric").is_in(["cov_50%", "cov_80%", "cov_90%", "cov_98%"])
        )
        .with_columns(
            band=pl.col("metric").str.replace("cov_", "") + " band",
            arm_label=pl.col("system").replace_strict(ARM_LABEL),
            nominal=pl.col("metric").str.extract(r"(\d+)").cast(pl.Float64),
        )
        .with_columns(miss=pl.col("value") - pl.col("nominal"))
    )
    order = ["50% band", "80% band", "90% band", "98% band"]
    dots = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=90)
        .encode(
            x=alt.X("miss:Q", title="Coverage minus nominal (percentage points; 0 is ideal)"),
            y=alt.Y("band:N", sort=order, title=None),
            yOffset=alt.YOffset("arm_label:N", sort=[ARM_LABEL[a] for a in arms]),
            color=arm_colour(arms),
            tooltip=["arm_label", "band", alt.Tooltip("value:Q", format=".1f")],
        )
    )
    zero = alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color="#000000").encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    chart = (zero + dots).properties(
        width=WIDTH,
        height=260,
        title=title(
            head="Coverage of each central band, minus its nominal coverage",
            sub=f"A dot left of zero means the band is too narrow. {SCOPE}; the parent network of v1.",
        ),
    )
    save(chart=chart, path=out / "band_coverage.svg")


def coverage_lines(*, scores: pl.DataFrame, kind: str, out: Path, name: str, head: str) -> None:
    """Draw q05-to-q95 coverage by month or lead day for the arms U, K, C, and CF."""
    arms = ["U", "K", "C", "CF"] if kind == "month" else ["U", "K", "C"]
    data = scores.filter(
        (pl.col("scope_kind") == kind)
        & pl.col("system").is_in(arms)
        & (pl.col("metric") == "cov_90%")
    ).with_columns(arm_label=pl.col("system").replace_strict(ARM_LABEL))
    if kind == "month":
        data = data.filter((pl.col("system") != "CF") | (pl.col("scope") >= "2026-03"))
    x_title = "Origin month" if kind == "month" else "Lead day (days after the 12:00 UTC origin)"
    lines = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_line(point=True)
        .encode(
            x=alt.X("scope:O", title=x_title, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "value:Q",
                title="q05-to-q95 coverage (%; 90 is ideal)",
                scale=alt.Scale(zero=False),
            ),
            color=arm_colour(arms),
            strokeDash=alt.StrokeDash("arm_label:N", legend=None),
        )
    )
    rule = alt.Chart(pl.DataFrame({"y": [90.0]})).mark_rule(color="#000000").encode(y="y:Q")  # ty: ignore[unresolved-attribute]
    chart = (rule + lines).properties(
        width=WIDTH,
        height=240,
        title=title(head=head, sub=f"Black rule: nominal 90%. {SCOPE}."),
    )
    save(chart=chart, path=out / name)


def contrasts_chart(*, contrasts: pl.DataFrame, out: Path) -> None:
    """Draw the planned CRPS contrasts with their block intervals and the margin."""
    label = {
        "C1": "C1: C minus U",
        "C2": "C2: K minus U",
        "C3": "C3: K minus P (descriptive)",
        "C4": "C4: CF minus U (2026-03 to 2026-06)",
    }
    data = contrasts.filter(pl.col("metric") == "crps").with_columns(
        name=pl.col("contrast").replace_strict(label)
    )
    y = alt.Y("name:N", title=None, sort=list(label.values()))
    dots = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=90, color=ocf.BRAND_ORANGE)
        .encode(x="mean:Q", y=y)
    )
    bars = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_rule(color=ocf.BRAND_ORANGE, strokeWidth=2)
        .encode(
            x=alt.X("lo:Q", title="Change in CRPS (points of capacity; negative is better)"),
            x2="hi:Q",
            y=y,
        )
    )
    rules = (
        alt.Chart(pl.DataFrame({"x": [0.0, 0.03], "kind": ["zero", "margin"]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(strokeDash=[4, 3])
        .encode(
            x="x:Q",
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["zero", "margin"], range=["#000000", "#999999"]),
                legend=None,
            ),
        )
    )
    chart = (rules + bars + dots).properties(
        width=WIDTH,
        height=170,
        title=title(
            head="Change in CRPS from widening the bands",
            sub=f"Dot: mean. Line: 98.33% interval from resampling 14-day blocks of origin days. Grey dashed rule: the non-inferiority margin of +0.03. {SCOPE}.",
        ),
    )
    save(chart=chart, path=out / "crps_contrasts.svg")


def factors_chart(*, factors: pl.DataFrame, out: Path) -> None:
    """Draw arm C's walk-forward factor per Primary and origin month."""
    data = factors.filter(
        (pl.col("source") == "parent") & pl.col("origin_month").str.starts_with("20")
    )
    chart = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, color=ocf.BRAND_ORANGE)
        .encode(
            x=alt.X("origin_month:O", title="Origin month", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("f_C:Q", title="Factor f", scale=alt.Scale(zero=False)),
        )
        .properties(width=130, height=90)
        .facet(facet=alt.Facet("label:N", title=None), columns=4)
        .properties(
            title=title(
                head="Arm C's factor on the band half-width, per Primary, refitted each month",
                sub="Each factor is fitted on the months before its origin month; f = 1 leaves the bands as served.",
            )
        )
    )
    save(chart=chart, path=out / "factors.svg")


def example(
    *,
    u: pl.DataFrame,
    c: pl.DataFrame,
    series: int,
    origin: datetime,
    hours: int,
    head: str,
    path: Path,
) -> None:
    """Draw one forecast: arm C's 90% band shaded, arm U's 90% band as lines, and the truth."""
    stop = origin + timedelta(hours=hours)

    def part(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.filter(
            (pl.col("time_series_id").cast(pl.Int64) == series)
            & (pl.col("power_fcst_init_time") == origin)
            & (pl.col("valid_time") < stop)
        ).sort("valid_time")

    pu, pc = part(u), part(c)
    fmt = "%H:%M" if hours <= 48 else "%d %b"
    x = alt.X("valid_time:T", title=None, axis=alt.Axis(format=fmt))
    band = (
        alt.Chart(pc)  # ty: ignore[unresolved-attribute]
        .mark_area(opacity=0.25, color=COLOURS["C"])
        .encode(
            x=x,
            y=alt.Y("q05:Q", title="Power (MW or MVA)", scale=alt.Scale(zero=False)),
            y2="q95:Q",
        )
    )
    u_lo = (
        alt.Chart(pu)  # ty: ignore[unresolved-attribute]
        .mark_line(color=COLOURS["U"], strokeDash=[4, 2], strokeWidth=1.3)
        .encode(x=x, y="q05:Q")
    )
    u_hi = (
        alt.Chart(pu)  # ty: ignore[unresolved-attribute]
        .mark_line(color=COLOURS["U"], strokeDash=[4, 2], strokeWidth=1.3)
        .encode(x=x, y="q95:Q")
    )
    median = alt.Chart(pc).mark_line(color="#555555", strokeWidth=1.2).encode(x=x, y="q50:Q")  # ty: ignore[unresolved-attribute]
    truth = alt.Chart(pc).mark_line(color="#000000", strokeWidth=1.4).encode(x=x, y="actual:Q")  # ty: ignore[unresolved-attribute]
    chart = (band + u_lo + u_hi + median + truth).properties(
        width=WIDTH,
        height=200,
        title=title(
            head=head,
            sub="Orange shade: arm C's q05-to-q95 band. Blue dashed: the uncalibrated band as served. Grey: median (the same in both). Black: observed.",
        ),
    )
    save(chart=chart, path=path)


def main() -> None:
    """Draw every figure."""
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ML_EXPERIMENTS_DATA_DIR / NAME / "score"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "docs" / "ml-experiments" / NAME
    data_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else ML_EXPERIMENTS_DATA_DIR
    scores = pl.read_csv(folder / "scores_long.csv")
    contrasts = pl.read_csv(folder / "contrasts.csv")
    factors = pl.read_csv(folder / "factors.csv")
    band_coverage(scores=scores, out=out)
    coverage_lines(
        scores=scores,
        kind="month",
        out=out,
        name="coverage_by_month.svg",
        head="q05-to-q95 coverage by origin month",
    )
    coverage_lines(
        scores=scores,
        kind="lead day",
        out=out,
        name="coverage_by_lead_day.svg",
        head="q05-to-q95 coverage by lead day",
    )
    contrasts_chart(contrasts=contrasts, out=out)
    factors_chart(factors=factors, out=out)

    u = read_predictions(
        experiment_id=747, name="parent-u", row_set_id=ROW_SET_ID, data_dir=data_dir
    )
    c = read_predictions(
        experiment_id=747, name="parent-c", row_set_id=ROW_SET_ID, data_dir=data_dir
    )
    site = s704.site_map()
    label_of = dict(zip(site["time_series_id"].to_list(), site["label"].to_list(), strict=True))
    # Examples: in a winter and a summer month, the forecast whose served band missed a share of the
    # 14-day horizon nearest that month's median share; then, on two Primaries, the forecast whose
    # served band missed most often.
    u_scored = u.with_columns(
        miss=((pl.col("actual") < pl.col("q05")) | (pl.col("actual") > pl.col("q95"))).cast(
            pl.Float64
        ),
        month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
    )
    per = (
        u_scored.group_by("time_series_id", "power_fcst_init_time", "month")
        .agg(pl.col("miss").mean(), pl.len())
        .filter(pl.col("len") >= 600)
    )
    picks = []
    present = per["month"].unique().sort().to_list()
    months = [m for m in ("2026-01", "2026-06") if m in present] or present[:1]
    for month in months:
        m = per.filter(pl.col("month") == month)
        target = float(m["miss"].median())  # ty: ignore[invalid-argument-type]
        best = (
            m.with_columns(d=(pl.col("miss") - target).abs())
            .sort("d", "time_series_id")
            .row(0, named=True)
        )
        picks.append((best, f"a typical {month} forecast"))
    worst = (
        per.sort("miss", descending=True)
        .unique("time_series_id", keep="first")
        .sort("miss", descending=True)
        .head(2)
    )
    picks.extend(
        (row, "one of the forecasts whose served band missed most often")
        for row in worst.iter_rows(named=True)
    )
    for n, (row, why) in enumerate(picks, start=1):
        series, origin = int(row["time_series_id"]), row["power_fcst_init_time"]
        for hours, tag in ((36, "day ahead"), (336, "14 days")):
            example(
                u=u,
                c=c,
                series=series,
                origin=origin,
                hours=hours,
                head=f"Primary {label_of[series]}, origin {origin:%Y-%m-%d %H:%M} UTC, {tag}: {why}",
                path=out / f"example_{n}_{'day_ahead' if hours == 36 else 'fourteen_day'}.svg",
            )


if __name__ == "__main__":
    main()
