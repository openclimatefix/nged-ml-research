"""Draw experiment 795's figures from `scores/facts_dev.json`, `facts_confirm.json`, and the fits.

The charts follow the repository's `dataviz` skill: main OCF data colours, colour first, the
text-column width, every mark in a legend, and SVG through `svgo`. Every number is a mean over the
six metered solar farms in points of the stored effective capacity (positive when the median is
too high). No farm is named, and no calendar date is drawn: months carry "year 1" or "year 2", and
the example forecast counts days from the run.

1. **Error by origin month** for E0, A2, E0B, and A2B, with 95% intervals.
2. **Contrasts** over the four development months, A2 against E0, E0B, and E0S.
3. **Error by lead day** in each autumn, E0 and A2.
4. **Training and validation loss** of one fit per arm.
5. **A day-ahead forecast and the full 14-day horizon** of one run at one farm.

    .venv/bin/python ml-experiments/00795-*/post/e00795_charts.py
"""

import json
import secrets
import subprocess
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00788_decompose as e788
import e00795_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

OUT: Final[Path] = paths.CODE_DIR.parents[1] / "docs" / "ml-experiments" / paths.SLUG
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 120
ARM_NAMES: Final[dict[str, str]] = {
    "E0": "E0: trained and fed on ENS",
    "A2": "A2: trained on CAMS and ERA5, fed ENS",
    "E0B": "E0B: E0 with a trailing 28-day correction",
    "A2B": "A2B: A2 with a trailing 28-day correction",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "E0": ocf.DATA_BLUE,
    "A2": ocf.BRAND_ORANGE,
    "E0B": ocf.DATA_SKY,
    "A2B": ocf.DATA_PURPLE,
}
ZERO_RULE: Final[dict[str, object]] = {"color": "#333333", "strokeWidth": 1}
ZERO_DASH: Final[list[int]] = [4, 3]
TRUTH_COLOUR: Final[str] = "#333333"
MAX_DRAWS: Final[int] = 200
MIN_OBSERVED_SHARE: Final[float] = 0.95
EXAMPLE_REFIT: Final[str] = "2026-10-01"
"""The refit whose runs the example is drawn from; the run and the farm are drawn unseeded."""
HORIZON_DAYS: Final[int] = 14


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write the chart as SVG next to the write-up and optimise it with svgo."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def short_month(*, month: str) -> str:
    """Return `Sep Y1` for `2025-09`, counting the first origin year as year 1."""
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    year = int(month[:4])
    month_number = int(month[5:7])
    cycle = 1 if (year, month_number) < (2026, 9) else 2
    return f"{names[month_number - 1]} Y{cycle}"


def arm_colour(*, title: str) -> alt.Color:
    """Return the colour encoding of the four named arms, with its legend above the plot."""
    return alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARM_NAMES.values()), range=[ARM_COLOURS[a] for a in ARM_NAMES]),
        legend=alt.Legend(title=title, orient="top", titleLimit=500, labelLimit=400, columns=2),
    )


def zero_rule(*, orient: str = "y") -> alt.Chart:
    """Return the dashed zero reference rule."""
    return (
        alt.Chart(pl.DataFrame({"v": [0.0]}))
        .mark_rule(aria=False, **ZERO_RULE, strokeDash=ZERO_DASH)  # ty: ignore[invalid-argument-type]
        .encode(**{orient: "v:Q"})  # ty: ignore[missing-attribute]
    )


def figure_error_by_month(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the error of the median by origin month for four arms."""
    rows = [
        {
            "order": order,
            "month": short_month(month=month),
            "arm": ARM_NAMES[arm],
            "error": value["E"],
            "low": value["interval_E"][0],
            "high": value["interval_E"][1],
        }
        for arm in ARM_NAMES
        for order, (month, value) in enumerate(facts["per_month"][arm].items())
    ]
    data = pl.DataFrame(rows)
    order = data.filter(pl.col("arm") == ARM_NAMES["E0"])["month"].to_list()
    colour = arm_colour(title="Dot: mean error; bar: 95% interval")
    x = alt.X("month:N", sort=order, title="Origin month", axis=alt.Axis(labelAngle=-45))
    bars = (
        alt.Chart(data)
        .mark_rule(aria=False, strokeWidth=2)
        .encode(x=x, y="low:Q", y2="high:Q", color=colour, xOffset="arm:N")  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(data)
        .mark_point(aria=False, filled=True, size=36)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y("error:Q", title="Error of the median (points of capacity; positive is high)"),
            color=colour,
            xOffset="arm:N",
        )
    )
    return (
        (bars + dots + zero_rule())
        .properties(
            width=PLOT_WIDTH,
            height=280,
            title=alt.TitleParams(
                "Error of the solar median by origin month, four arms",
                subtitle=[
                    "Daylight half-hours at the six metered solar farms, all leads. Dashed line:",
                    "zero error. Y1 and Y2 are the first and second year of origins.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


CONTRASTS: Final[tuple[tuple[str, str], ...]] = (
    ("A2_vs_E0", "A2 against E0"),
    ("A2_vs_E0B", "A2 against E0B"),
    ("A2B_vs_E0B", "A2B against E0B"),
    ("E0S_vs_E0", "E0S against E0"),
)
METRICS: Final[tuple[tuple[str, str], ...]] = (
    ("bias", "Bias: positive favours the first-named arm (points)"),
    ("mae", "Mean absolute error: positive favours the first-named arm (points)"),
    ("crps", "CRPS: positive favours the first-named arm (points)"),
)


def figure_contrasts(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the development-block contrasts with their inflated 97.5% intervals."""
    rows = [
        {
            "comparison": label,
            "metric": title,
            "point": facts["D"][key][metric]["point"],
            "low": facts["D"][key][metric]["interval"][0],
            "high": facts["D"][key][metric]["interval"][1],
        }
        for key, label in CONTRASTS
        for metric, title in METRICS
    ]
    data = pl.DataFrame(rows)
    order = [label for _, label in CONTRASTS]
    panels = []
    for _, title in METRICS:
        sub = data.filter(pl.col("metric") == title)
        bars = (
            alt.Chart(sub)
            .mark_rule(aria=False, strokeWidth=2, color=ocf.DATA_BLUE)
            .encode(  # ty: ignore[missing-attribute]
                y=alt.Y("comparison:N", sort=order, title=None), x="low:Q", x2="high:Q"
            )
        )
        dots = (
            alt.Chart(sub)
            .mark_point(aria=False, filled=True, size=70, color=ocf.DATA_BLUE)
            .encode(  # ty: ignore[missing-attribute]
                y=alt.Y("comparison:N", sort=order, title=None),
                x=alt.X("point:Q", title=title),
            )
        )
        panels.append(
            (bars + dots + zero_rule(orient="x")).properties(width=PLOT_WIDTH, height=110)
        )
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "Contrasts over the four development months",
                subtitle=[
                    "Blue dot: point estimate; blue bar: 97.5% interval, widened by sqrt(4/3).",
                    "Dashed line: no difference. E0B is E0 with a trailing 28-day correction.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def figure_lead_bands(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the mean error by lead day in each autumn for E0 and A2."""
    rows = [
        {
            "autumn": "First autumn (Sep and Oct, year 1)"
            if year == "year1"
            else "Second autumn (Sep and Oct, year 2)",
            "arm": ARM_NAMES[arm],
            "day": int(day),
            "error": value,
        }
        for year, arms in facts["lead_bands"].items()
        for arm, days in arms.items()
        for day, value in days.items()
    ]
    data = pl.DataFrame(rows)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=[ARM_NAMES["E0"], ARM_NAMES["A2"]],
            range=[ARM_COLOURS["E0"], ARM_COLOURS["A2"]],
        ),
        legend=alt.Legend(title="Line: mean error", orient="top", labelLimit=400),
    )
    panels = []
    for autumn in data["autumn"].unique(maintain_order=True).to_list():
        lines = (
            alt.Chart(data.filter(pl.col("autumn") == autumn))
            .mark_line(aria=False, point=True)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "day:Q", title="Lead (days after the run)", axis=alt.Axis(values=[0, 7, 14])
                ),
                y=alt.Y("error:Q", title="Error of the median (points; positive is high)"),
                color=colour,
            )
        )
        panels.append((lines + zero_rule()).properties(width=PLOT_WIDTH, height=170, title=autumn))
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "Error by lead day in each autumn",
                subtitle=["Daylight half-hours, six farms. Dashed line: zero error."],
            )
        )
        .configure_view(stroke=None)
    )


def figure_loss(*, root: Path) -> alt.TopLevelMixin:
    """Draw the training and validation loss against the epoch of one fit per arm."""
    rows = []
    for family, label in (("E0", ARM_NAMES["E0"]), ("A2", ARM_NAMES["A2"])):
        history = json.loads(
            (root / "fits" / family / "refit=2025-09-01_seed=310.json").read_text()
        )
        for kind, key in (("training", "train"), ("validation", "stop")):
            rows.extend(
                {
                    "epoch": i + 1,
                    "loss": value,
                    "arm": label,
                    "set": kind,
                    "best": history["best_epoch"],
                }
                for i, value in enumerate(history[key])
            )
    data = pl.DataFrame(rows)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=[ARM_NAMES["E0"], ARM_NAMES["A2"]],
            range=[ARM_COLOURS["E0"], ARM_COLOURS["A2"]],
        ),
        legend=alt.Legend(title="Line: loss", orient="top", labelLimit=400),
    )
    dash = alt.StrokeDash(
        "set:N",
        scale=alt.Scale(domain=["training", "validation"], range=[[1, 0], [5, 4]]),
        legend=alt.Legend(title="Solid: training; dashed: validation", orient="top"),
    )
    lines = (
        alt.Chart(data)
        .mark_line(aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y(
                "loss:Q",
                title="Negative log-likelihood (lower is better)",
                scale=alt.Scale(zero=False),
            ),
            color=colour,
            strokeDash=dash,
        )
    )
    best = (
        alt.Chart(data.filter(pl.col("set") == "validation").unique(subset=["arm"]))
        .mark_rule(aria=False, strokeWidth=1, opacity=0.6)
        .encode(x="best:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    return (
        (lines + best)
        .properties(
            width=PLOT_WIDTH,
            height=240,
            title=alt.TitleParams(
                "Training and validation loss, one fit per arm",
                subtitle=[
                    "Refit of the first September origin month, seed 310. The thin vertical line",
                    "marks the epoch of the stored network.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def example_rows(*, root: Path) -> pl.DataFrame:
    """Return one run's quantiles for E0 and A2 at one farm, with the observed power.

    The farm and the run are drawn without a seed and never printed or stored, so the example
    cannot be traced to a farm or a day. The returned frame holds no timestamp.
    """
    frames = []
    for family in ("E0", "A2"):
        table = pl.read_parquet(root / "fits" / family / f"refit={EXAMPLE_REFIT}_seed=310.parquet")
        frames.append(
            table.with_columns(arm=pl.lit(family)).select(
                "arm",
                "series",
                "time_series_id",
                "init_time",
                "time",
                "new_mw",
                "q05",
                "q50",
                "q95",
            )
        )
    both = pl.concat(frames)
    observed = (
        e788.observed_power()
        .rename({"valid_time": "time"})
        .with_columns(pl.col("time_series_id").cast(pl.Int32))
    )
    farms = sorted(both["series"].unique().to_list())
    runs = sorted(both["init_time"].unique().to_list())
    for _ in range(MAX_DRAWS):
        farm, init = secrets.choice(farms), secrets.choice(runs)
        run = both.filter((pl.col("series") == farm) & (pl.col("init_time") == init))
        joined = run.join(observed, on=["time", "time_series_id"], how="left")
        if float(joined["actual"].is_not_null().to_numpy().mean()) >= MIN_OBSERVED_SHARE:
            return joined.with_columns(
                hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0
            ).drop("time", "init_time", "series", "time_series_id")
    msg = "no example run with observed power found"
    raise RuntimeError(msg)


def forecast_panel(*, data: pl.DataFrame, domain: list[float], title: alt.TitleParams) -> alt.Chart:
    """Draw the medians, the 90% bands, and the observed power over the given hours."""
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=["E0", "A2", "Observed"],
            range=[ARM_COLOURS["E0"], ARM_COLOURS["A2"], TRUTH_COLOUR],
        ),
        legend=alt.Legend(title="Line: median; band: 5% to 95%", orient="top"),
    )
    x = alt.X(
        "day:Q",
        scale=alt.Scale(domain=domain),
        title="Days after the run (day 0 starts at 00 UTC)",
    )
    band = (
        alt.Chart(data)
        .mark_area(aria=False, opacity=0.2, clip=True)
        .encode(x=x, y="lo:Q", y2="hi:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    median = (
        alt.Chart(data)
        .mark_line(aria=False, strokeWidth=1.5, clip=True)
        .encode(  # ty: ignore[missing-attribute]
            x=x, y=alt.Y("q50p:Q", title="Power (% of capacity)"), color=colour
        )
    )
    observed = (
        data.filter(pl.col("arm") == "E0")
        .drop_nulls("actualp")
        .with_columns(arm=pl.lit("Observed"), q50p=pl.col("actualp"))
    )
    truth = (
        alt.Chart(observed)
        .mark_line(aria=False, strokeWidth=1.2, clip=True)
        .encode(x=x, y="q50p:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    return (band + median + truth).properties(width=PLOT_WIDTH, height=190, title=title)


def figure_example(*, root: Path) -> alt.TopLevelMixin:
    """Draw the day-ahead forecast and the 14-day horizon of one run at one farm."""
    rows = example_rows(root=root)
    data = rows.with_columns(
        day=pl.col("hours") / 24.0,
        lo=100.0 * pl.col("q05") / pl.col("new_mw"),
        hi=100.0 * pl.col("q95") / pl.col("new_mw"),
        q50p=100.0 * pl.col("q50") / pl.col("new_mw"),
        actualp=100.0 * pl.col("actual"),
    )
    day_ahead = forecast_panel(
        data=data,
        domain=[1.0 + 4.0 / 24.0, 1.0 + 20.0 / 24.0],
        title=alt.TitleParams(
            "Day-ahead forecast, the second day of one run",
            subtitle=[
                "One of the six farms, one run, drawn at random. Black line:",
                "observed power. Daylight hours (04 to 20 UTC) only.",
            ],
        ),
    )
    horizon = forecast_panel(
        data=data,
        domain=[0.0, float(HORIZON_DAYS)],
        title=alt.TitleParams("The full 14-day horizon of the same run"),
    )
    return alt.vconcat(day_ahead, horizon).configure_view(  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        stroke=None
    )


def main() -> None:
    """Draw and save the figures."""
    facts = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    save(chart=figure_error_by_month(facts=facts), name="error-by-month")
    save(chart=figure_contrasts(facts=facts), name="contrasts")
    save(chart=figure_lead_bands(facts=facts), name="error-by-lead-day")
    save(chart=figure_loss(root=paths.DATA_DIR), name="training-loss")
    save(chart=figure_example(root=paths.DATA_DIR), name="example-forecast")


if __name__ == "__main__":
    main()
