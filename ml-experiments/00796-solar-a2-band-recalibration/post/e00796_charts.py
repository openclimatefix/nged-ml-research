"""Draw experiment 796's figures from `scores/facts_dev.json`, `facts_confirm.json`, and the arms.

Every number is a mean over the six metered solar farms in percent or points of the stored
effective capacity. No farm is named and no calendar date is drawn: months carry "Y1" or "Y2", and
the example forecasts count days from the run, and carry no farm label and no month (the page
says which period each panel is drawn from).

1. **Reliability diagram** over Y: the share of observations below each quantile, four arms.
2. **Inside90 by lead-day band** in D and in Y10, four arms.
3. **A2S factors** by lead-day band and origin month.
4. **Example forecasts**: median and 5% to 95% band of E0, A2, and A2S, one arm per panel, over the
   first 7 days of one run at one farm, in the first autumn and the second autumn, and with
   `--with-k` (after the confirmatory score) in November 2026.

    .venv/bin/python ml-experiments/00796-*/post/e00796_charts.py
"""

import json
import secrets
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00666_common as common
import e00795_score as e795
import e00796_arms as arms_module
import e00796_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

# `ty` loses the chart type after a `mark_*()` call (upstream bug astral-sh/ty#2520), so every
# `.encode(` and `.properties(` line below that `ty` reports carries the one rule it printed.
OUT: Final[Path] = paths.DOC_DIR
PLOT_WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 120
SHOWN: Final[tuple[str, ...]] = ("E0", "A2", "A2W", "A2S")
ARM_NAMES: Final[dict[str, str]] = {
    "E0": "E0: trained and fed on ENS",
    "A2": "A2: trained on CAMS and ERA5, fed ENS",
    "A2W": "A2W: A2's median, E0's band shape",
    "A2S": "A2S: A2 with trailing spread scaling",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "E0": ocf.DATA_BLUE,
    "A2": ocf.BRAND_ORANGE,
    "A2W": ocf.DATA_GREEN,
    "A2S": ocf.DATA_PURPLE,
}
REFERENCE_NAME: Final[str] = "Nominal level"
REFERENCE_COLOUR: Final[str] = "#333333"
SOLID: Final[list[int]] = [1, 0]
DASHED: Final[list[int]] = [5, 4]
EXAMPLES: Final[tuple[tuple[str, str], ...]] = (
    ("2025-10-01", "Period 1"),
    ("2026-10-01", "Period 2"),
    ("2026-11-01", "Period 3"),
)
WITH_K: Final[bool] = "--with-k" in sys.argv
"""Draw the November 2026 panel and factor rows only after `facts_confirm.json` exists."""
MIN_DAYLIGHT_ROWS: Final[int] = 200
"""An example run needs this many daylight half-hours with observed power in every arm."""
MAX_DRAWS: Final[int] = 200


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
    year, number = int(month[:4]), int(month[5:7])
    return f"{names[number - 1]} Y{1 if (year, number) < (2026, 9) else 2}"


def arm_scale(
    *, extra: tuple[str, str, list[int]] | None = None
) -> tuple[list[str], list[str], list[list[int]]]:
    """Return the legend domain, colours, and dashes of the shown arms (and a reference series)."""
    domain = [ARM_NAMES[a] for a in SHOWN]
    colours = [ARM_COLOURS[a] for a in SHOWN]
    dashes = [SOLID for _ in SHOWN]
    if extra is not None:
        domain.append(extra[0])
        colours.append(extra[1])
        dashes.append(extra[2])
    return domain, colours, dashes


def colour_and_dash(*, title: str, extra: tuple[str, str, list[int]] | None = None) -> dict:
    """Return colour and dash encodings of the series field `series`, merged into one legend."""
    domain, colours, dashes = arm_scale(extra=extra)
    legend = alt.Legend(
        title=title, orient="top", titleLimit=500, labelLimit=420, columns=2, symbolStrokeWidth=2
    )
    return {
        "color": alt.Color(
            "series:N", scale=alt.Scale(domain=domain, range=colours), legend=legend
        ),
        "strokeDash": alt.StrokeDash(
            "series:N", scale=alt.Scale(domain=domain, range=dashes), legend=legend
        ),
    }


def figure_reliability(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the share of observations below each quantile, over Y."""
    reference = (REFERENCE_NAME, REFERENCE_COLOUR, DASHED)
    rows = [
        {"series": ARM_NAMES[arm], "level": common_level(q), "share": share}
        for arm in SHOWN
        for q, share in facts["reliability_Y"][arm].items()
    ] + [
        {"series": REFERENCE_NAME, "level": common_level(q), "share": common_level(q)}
        for q in common.QUANTILES
    ]
    encode = colour_and_dash(
        title="Line: share of observations below the quantile", extra=reference
    )
    return (
        alt.Chart(pl.DataFrame(rows))
        .mark_line(aria=False, point=True)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "level:Q", title="Quantile level (%)", axis=alt.Axis(values=[1, 25, 50, 75, 99])
            ),
            y=alt.Y("share:Q", title="Observations below the quantile (%)"),
            **encode,
        )
        .properties(  # ty: ignore[missing-attribute]
            width=PLOT_WIDTH,
            height=260,
            title=alt.TitleParams(
                "Reliability of the four arms over the 14 origin months",
                subtitle=[
                    "Daylight half-hours, six farms. A reliable forecast follows the dashed line.",
                    "A line above the dashed line means the quantile is set too low.",
                ],
            ),
        )
        .configure_view(stroke=None)
    )


def common_level(q: str) -> float:
    """Return a quantile name's level in percent."""
    return float(q[1:])


def figure_inside90(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the share inside the 5% to 95% band by lead-day band, in D and in Y10."""
    reference = (REFERENCE_NAME, REFERENCE_COLOUR, DASHED)
    panels = []
    for block, title in (
        ("D", "The four autumn months (D)"),
        ("Y10", "The other ten months (Y10)"),
    ):
        rows = [
            {"series": ARM_NAMES[arm], "band": int(band), "share": value["inside90"]}
            for arm in SHOWN
            for band, value in facts["lead_band_shares"][block][arm].items()
        ] + [{"series": REFERENCE_NAME, "band": b, "share": 90.0} for b in range(paths.N_BANDS)]
        encode = colour_and_dash(title="Line: share inside the 5% to 95% band", extra=reference)
        panels.append(
            alt.Chart(pl.DataFrame(rows))
            .mark_line(aria=False, point=True)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "band:Q",
                    title="Lead (days after 12 hours; 0 is 12 to 35.5 hours)",
                    axis=alt.Axis(values=[0, 3, 6, 9, 12]),
                ),
                y=alt.Y("share:Q", title="Inside the band (%)", scale=alt.Scale(domain=[40, 100])),
                **encode,
            )
            .properties(width=PLOT_WIDTH, height=190, title=title)  # ty: ignore[missing-attribute]
        )
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Share of observations inside the 5% to 95% band, by lead",
                subtitle=["Daylight half-hours, six farms. The dashed line is the nominal 90%."],
            )
        )
        .configure_view(stroke=None)
    )


def factor_table() -> pl.DataFrame:
    """Return the mean A2S factors by origin month and lead-day band for the scored origins."""
    table = pl.read_parquet(paths.ARM_DIR / "factors_A2S.parquet").with_columns(
        date=pl.lit(date(1970, 1, 1)) + pl.duration(days=pl.col("init_day"))
    )
    first = paths.ORIGIN_MONTHS[0]
    last = date(2026, 11, 27) if WITH_K else date(2026, 10, 31)
    table = table.filter(pl.col("date").is_between(first, last))
    return (
        table.with_columns(month=pl.col("date").dt.strftime("%Y-%m"))
        .group_by("month", "band")
        .agg(s_lo=pl.col("s_lo").mean(), s_hi=pl.col("s_hi").mean())
        .sort("month", "band")
        .with_columns(
            label=pl.col("month").map_elements(
                lambda m: short_month(month=m), return_dtype=pl.String
            )
        )
    )


def figure_factors() -> alt.TopLevelMixin:
    """Draw the mean A2S factors as two heat maps."""
    data = factor_table()
    order = data.sort("month")["label"].unique(maintain_order=True).to_list()
    panels = []
    for column, title in (("s_lo", "Lower half (q01 to q40)"), ("s_hi", "Upper half (q60 to q99)")):
        panels.append(
            alt.Chart(data)
            .mark_rect(aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("label:N", sort=order, title="Origin month", axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("band:O", title="Lead (day band)", sort="descending"),
                color=alt.Color(
                    f"{column}:Q",
                    title="Mean factor",
                    scale=alt.Scale(scheme="oranges", domain=[1.0, 4.0]),
                    legend=alt.Legend(orient="top", gradientLength=240),
                ),
            )
            .properties(width=PLOT_WIDTH, height=190, title=title)  # ty: ignore[missing-attribute]
        )
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "How much A2S widens A2's offsets from its median",
                subtitle=["Mean over the runs of each month. 1 leaves A2's band as it is."],
            )
        )
        .configure_view(stroke=None)
    )


def example_run(*, month: str, arms_tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Return one random run at one random farm for the four arms, with observed power.

    The run and the farm are drawn without a seed, and are neither printed nor stored.
    """
    base = arms_tables["A2"]
    farms = sorted(base["time_series_id"].unique().to_list())
    runs = sorted(base["init_time"].unique().to_list())
    for _ in range(MAX_DRAWS):
        farm, init = secrets.choice(farms), secrets.choice(runs)
        parts = []
        for arm in SHOWN:
            run = arms_tables[arm].filter(
                (pl.col("time_series_id") == farm) & (pl.col("init_time") == init)
            )
            day = arms_module.daylight_rows(tables=[run])
            parts.append(day.with_columns(arm=pl.lit(arm)))
        if min(p.height for p in parts) >= MIN_DAYLIGHT_ROWS:
            return (
                pl.concat(parts)
                .with_columns(lead=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0)
                .drop("time", "init_time", "time_series_id")
            )
    msg = f"no example run with observed power found for {month}"
    raise RuntimeError(msg)


EXAMPLE_ARMS: Final[tuple[str, ...]] = ("E0", "A2", "A2S")
"""The arms drawn in the example forecasts; A2W shares A2's median and is left out."""
EXAMPLE_DAYS: Final[int] = 7
OBSERVED_COLOUR: Final[str] = "#333333"
BAND_OPACITY: Final[float] = 0.25
FORECAST_COLOUR: Final[str] = ocf.DATA_BLUE
"""Every panel draws its median and its band in this colour; the panel title names the arm."""
PANEL_HEIGHT_PX: Final[int] = 88
PANEL_GAP_PX: Final[int] = 30
"""White space between one panel's x-axis and the title of the panel below it."""


def example_panel(*, data: pl.DataFrame, arm: str, title: str, last: bool) -> Any:
    """Draw one arm's median and 5% to 95% band against observed power over the first 7 days."""
    rows = data.filter((pl.col("arm") == arm) & (pl.col("lead") < EXAMPLE_DAYS * 24.0))
    frame = pl.DataFrame(
        {
            "day": (rows["lead"] / 24.0).to_list(),
            "group": [int(v // 24) for v in rows["lead"].to_list()],
            "lo": (rows["q05"] * 100.0 / rows["cap_mw"]).to_list(),
            "hi": (rows["q95"] * 100.0 / rows["cap_mw"]).to_list(),
            "median": (rows["q50"] * 100.0 / rows["cap_mw"]).to_list(),
            "observed": rows["y"].to_list(),
        }
    )
    x = alt.X(
        "day:Q",
        title="Day after the run (1 = the day of the run)" if last else None,
        scale=alt.Scale(domain=[0, EXAMPLE_DAYS]),
        axis=alt.Axis(
            values=[i + 0.5 for i in range(EXAMPLE_DAYS)],
            labelExpr="floor(datum.value) + 1",
            labels=last,
            ticks=last,
            grid=False,
        ),
    )
    y_axis = alt.Axis(values=[0, 50, 100])
    y_scale = alt.Scale(domain=[0, 100])
    base = alt.Chart(frame)
    band = base.mark_area(aria=False, opacity=BAND_OPACITY, color=FORECAST_COLOUR).encode(  # ty: ignore[missing-attribute]
        x=x,
        y=alt.Y("lo:Q", scale=y_scale, axis=y_axis, title="Power (%)"),
        y2="hi:Q",
        detail="group:N",
    )
    median = base.mark_line(aria=False, strokeWidth=1.5, color=FORECAST_COLOUR, clip=True).encode(  # ty: ignore[missing-attribute]
        x=x, y=alt.Y("median:Q", scale=y_scale), detail="group:N"
    )
    observed = base.mark_line(aria=False, strokeWidth=1.2, color=OBSERVED_COLOUR, clip=True).encode(  # ty: ignore[missing-attribute]
        x=x, y=alt.Y("observed:Q", scale=y_scale), detail="group:N"
    )
    return alt.layer(band, median, observed).properties(  # ty: ignore[missing-attribute]
        width=PLOT_WIDTH,
        height=PANEL_HEIGHT_PX,
        title=alt.TitleParams(title, fontSize=11, fontWeight="bold", offset=4),
    )


def key_chart() -> alt.LayerChart:
    """Draw the key: one glyph and one label for each kind of mark, in the marks' own styles."""
    entries = [
        ("line", OBSERVED_COLOUR, 1.2, "Observed power"),
        ("line", FORECAST_COLOUR, 1.5, "Median forecast"),
        ("band", FORECAST_COLOUR, 0.0, "5% to 95% band of the forecast"),
    ]
    glyph_px, gap_px, char_px = 26, 24, 5.8
    x = 0.0
    layers = []
    for kind, colour, width, label in entries:
        frame = pl.DataFrame(
            {"x0": [x], "x1": [x + glyph_px], "label": [label], "xt": [x + glyph_px + 5]}
        )
        base = alt.Chart(frame)
        if kind == "line":
            layers.append(
                base.mark_rule(aria=False, color=colour, strokeWidth=width).encode(  # ty: ignore[missing-attribute]
                    x=alt.X("x0:Q", scale=alt.Scale(domain=[0, PLOT_WIDTH]), axis=None),
                    x2="x1:Q",
                    y=alt.value(8),
                )
            )
        else:
            layers.append(
                base.mark_rect(aria=False, color=colour, opacity=BAND_OPACITY * 2).encode(  # ty: ignore[missing-attribute]
                    x=alt.X("x0:Q", scale=alt.Scale(domain=[0, PLOT_WIDTH]), axis=None),
                    x2="x1:Q",
                    y=alt.value(2),
                    y2=alt.value(14),
                )
            )
        layers.append(
            base.mark_text(
                aria=False, align="left", baseline="middle", fontSize=10, color="#222222"
            ).encode(  # ty: ignore[missing-attribute]
                x=alt.X("xt:Q", scale=alt.Scale(domain=[0, PLOT_WIDTH]), axis=None),
                y=alt.value(8),
                text="label:N",
            )
        )
        x += glyph_px + 5 + char_px * len(label) + gap_px
    return alt.layer(*layers).properties(width=PLOT_WIDTH, height=16)  # ty: ignore[invalid-explicit-return]


def figure_examples() -> alt.TopLevelMixin:
    """Draw the example forecasts of E0, A2, and A2S in each period, one arm per panel."""
    seeds = e795.finished_seeds(families=("E0", "A2"))
    panels: list[Any] = [key_chart()]
    shown = EXAMPLES if WITH_K else EXAMPLES[:2]
    for month, name in shown:
        refit = datetime.combine(date.fromisoformat(month), datetime.min.time(), tzinfo=UTC)
        tables = {
            "E0": e795.served(family="E0", refit=refit, seeds=seeds),
            "A2": e795.served(family="A2", refit=refit, seeds=seeds),
            "A2W": arms_module.load_arm(arm="A2W", refit=refit),
            "A2S": arms_module.load_arm(arm="A2S", refit=refit),
        }
        data = example_run(month=month, arms_tables=tables)
        panels.extend(
            example_panel(
                data=data,
                arm=arm,
                title=f"{name}: {ARM_NAMES[arm]}",
                last=arm == EXAMPLE_ARMS[-1],
            )
            for arm in EXAMPLE_ARMS
        )
    return (
        alt.vconcat(*panels, spacing=PANEL_GAP_PX)  # ty: ignore[invalid-explicit-return]
        .properties(
            title=alt.TitleParams(
                "Example forecasts against observed power, one arm per panel",
                subtitle=[
                    "Power as a percentage of capacity, daylight half-hours only. One random run",
                    "and farm per period, first 7 days. A forecast is better when its median",
                    "follows the observed line and the shaded band holds the line about 90% of",
                    "the time without being wider.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Draw and save the figures; `--with-k` adds November 2026 (after the confirmatory score)."""
    if WITH_K and not (paths.SCORE_DIR / "facts_confirm.json").exists():
        msg = "--with-k needs facts_confirm.json"
        raise SystemExit(msg)
    facts = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    save(chart=figure_reliability(facts=facts), name="reliability")
    save(chart=figure_inside90(facts=facts), name="inside90-by-lead-day")
    save(chart=figure_factors(), name="a2s-factors")
    save(chart=figure_examples(), name="example-forecasts")


if __name__ == "__main__":
    main()
