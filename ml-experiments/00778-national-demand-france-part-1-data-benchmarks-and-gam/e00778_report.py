"""Experiment 778: print every number the write-up quotes, and draw its figures.

Reads `scores/` (from `e00778_score.py`) and `fits/`. Prints the pre-registered positive control
(P0), then the post hoc control with the calendar day types, labelled post hoc; the counts of the
GAM's day-lag and week-lag fallbacks and of the last-week benchmark's fallbacks; the predictions P1
to P5, both contrasts at both origins with their t-test guard, the resolution
half-widths, every slice's metrics, and each forecast's mean error by decile of national
temperature. Draws three figures into `figures/`:

- `weeks.svg`: a winter week and a summer week (`figure_weeks`) of `gk`, RTE, and the debiased RTE
  forecast against measured demand, at the 08:00 UTC origin;
- `mae_by_hour_and_month.svg`: each forecast's MAE by local hour and by month;
- `positive_control.svg`: the control's MAPE of `g` and `gk` beside the paper's.

In `--smoke` every metric of the development rows prints as `hidden`; the positive controls' rows
are not sealed and print in full, and so do the fallback counts, which are not metrics. Run the
SVGs through `npx svgo@4 --multipass --precision=1 --final-newline` before committing a copy. A
real run needs the `fixed_code_review` marker.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Final

import altair as alt
import plotting.ocf_theme as ocf
import polars as pl
from e00778_gate import add_common_arguments, gate_or_smoke
from e00778_settings import SETTINGS_BY_NAME, CountrySettings

from studies import charts

COLOURS: Final[dict[str, str]] = {
    "measured": ocf.BLACK_1,
    "gk": ocf.BRAND_ORANGE,
    "g": ocf.DATA_PURPLE,
    "rte": ocf.DATA_BLUE,
    "rte_debiased": ocf.DATA_SKY,
    "last_week": ocf.DATA_GREEN,
    "climatology": ocf.GREY_3,
}
NAMES: Final[dict[str, str]] = {
    "measured": "Measured demand (ENTSO-E)",
    "gk": "GAM with Kalman filter",
    "g": "GAM",
    "rte": "RTE day-ahead",
    "rte_debiased": "RTE debiased",
    "last_week": "Same hour last week",
    "climatology": "Climatology",
}
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX - 80
DAYS_PER_WEEK: Final[int] = 7


class Printer:
    """Format a metric, or hide it when the rows are sealed."""

    def __init__(self, *, hidden: bool) -> None:
        """Remember whether to hide values."""
        self.hidden = hidden

    def __call__(self, value: object, spec: str = ".1f") -> str:
        """Return the value formatted, or `hidden`."""
        if self.hidden:
            return "hidden"
        if isinstance(value, float | int):
            return format(value, spec)
        return str(value)


def print_controls(*, summary: dict) -> None:
    """Print the pre-registered positive control, then the post hoc control.

    Args:
        summary: `summary.json`.
    """
    for key, title in (
        ("P0", "P0, pre-registered positive control, 7 weekday types (not sealed):"),
        (
            "P0_calendar_posthoc",
            "Post hoc control, calendar day types (not sealed; post hoc, sets no verdict):",
        ),
    ):
        control = summary.get(key)
        if not control:
            continue
        print(title)
        for arm in ("g", "gk"):
            print(
                f"  {arm}: MAPE {control[f'{arm}_mape_pct']:.3f}% against the paper's "
                f"{control[f'{arm}_paper_mape_pct']:.2f}% (miss {control[f'{arm}_miss_pct']:+.3f} "
                "points)"
            )
        if key == "P0":
            print(f"  P0 held: {control['held']}; verdict void: {control['verdict_void']}")
        else:
            print(f"  Within P0's tolerance (post hoc): {control['within_tolerance_posthoc']}")


def print_numbers(
    *, summary: dict, slices: pl.DataFrame, deciles: pl.DataFrame, show: Printer
) -> None:
    """Print every number of the scores.

    Args:
        summary: `summary.json`.
        slices: `slices.parquet`.
        deciles: `temperature_deciles.parquet`.
        show: The formatter.
    """
    print_controls(summary=summary)
    print(f"Verdict (C1 at the first origin): {show(summary['verdict'])}")
    for name, item in summary["predictions"].items():
        print(
            f"{name}: {show(item['value'], '.3f')} (range {item['low']} to {item['high']}; held "
            f"{show(item['held'])})"
        )
    for key, value in summary.items():
        if key.startswith("contrasts_"):
            for label, result in value.items():
                print(
                    f"{key} {label} ({result['treatment']} minus {result['reference']}, "
                    f"{result['level_pct']}%, {result['blocks']} blocks): estimate "
                    f"{show(result['estimate_mw'])} MW, bootstrap "
                    f"[{show(result['bootstrap_lower_mw'])}, "
                    f"{show(result['bootstrap_upper_mw'])}], t [{show(result['t_lower_mw'])}, "
                    f"{show(result['t_upper_mw'])}], {show(result['verdict'])}"
                )
        if key.startswith("resolution_"):
            for pair, result in value.items():
                print(
                    f"{key} {pair}: half-width {show(result['half_width_mw'])} MW, "
                    f"{show(result['share_of_gk_mae'], '.3f')} of gk's MAE"
                )
    for (origin, name), part in slices.sort("origin", "slice", maintain_order=True).group_by(
        ["origin", "slice"], maintain_order=True
    ):
        print(f"Slice {origin} {name} ({part['hours'][0]} hours):")
        for row in part.iter_rows(named=True):
            print(
                f"  {row['arm']:13} MAE {show(row['mae_mw'], '.0f')} MW, MAPE "
                f"{show(row['mape_pct'], '.2f')}%, nMAE {show(row['nmae_pct'], '.2f')}%, "
                "mean error "
                f"{show(row['mean_error_mw'], '+.0f')} MW"
            )
    print("Mean error (measured minus forecast, MW) by decile of daily national temperature:")
    for row in deciles.sort("origin", "decile").iter_rows(named=True):
        errors = ", ".join(
            f"{column.removesuffix('_mean_error_mw')} {show(value, '+.0f')}"
            for column, value in row.items()
            if column.endswith("_mean_error_mw")
        )
        print(
            f"  {row['origin']} decile {row['decile']} ({row['days']} days, "
            f"{show(row['temperature_low_c'])} to {show(row['temperature_high_c'])} °C): {errors}"
        )


def print_fallbacks(*, fits: Path) -> None:
    """Print how many scored GAM rows read a fallback lag, and how many last-week forecasts did.

    Args:
        fits: The fits folder.
    """
    development = pl.read_parquet(fits / "development.parquet")
    for (origin,), part in development.sort("origin").group_by("origin", maintain_order=True):
        print(
            f"GAM lag fallbacks at {origin}: day lag {part['load1d_fallback'].sum()} of "
            f"{part.height} test rows, week lag (14 local days back) "
            f"{part['load1w_fallback'].sum()}"
        )
    benchmarks = pl.read_parquet(fits / "benchmarks.parquet").filter(pl.col("scored"))
    print(
        f"Last-week benchmark read 14 local days back on {benchmarks['last_week_fallback'].sum()} "
        f"of {benchmarks.height} scored hours"
    )


LINE_WITH_DOT_SYMBOL: Final[str] = "M-1,0H1M-0.3,0A0.3,0.3,0,1,1,0.3,0A0.3,0.3,0,1,1,-0.3,0Z"
"""A legend glyph for a line drawn with a dot at each point: a short line with a dot on it."""


def colour_scale(*, keys: list[str], with_dots: bool = False) -> alt.Color:
    """Return a colour encoding with one explicit colour per forecast.

    Args:
        keys: The forecasts, in legend order.
        with_dots: Whether the marks are lines with a dot at each point, so the legend glyph needs
            the dot too.

    Returns:
        The colour encoding.
    """
    legend = (
        alt.Legend(
            title=None,
            orient="top",
            symbolType=LINE_WITH_DOT_SYMBOL,
            symbolSize=150,
            symbolStrokeWidth=2,
            labelLimit=0,
        )
        if with_dots
        else alt.Legend(title=None, orient="top", symbolType="stroke", labelLimit=0)
    )
    return alt.Color(
        "forecast:N",
        scale=alt.Scale(domain=[NAMES[k] for k in keys], range=[COLOURS[k] for k in keys]),
        legend=legend,
    )


def weeks_chart(*, settings: CountrySettings, rows: pl.DataFrame) -> alt.VConcatChart | None:
    """Return the winter and summer weeks of measured demand and three forecasts, or None.

    Args:
        settings: The country settings.
        rows: The scored rows of the first origin.

    Returns:
        The chart, or None where no week is in the rows.
    """
    keys = ["measured", "gk", "rte", "rte_debiased"]
    panels = []
    for label, first in settings.figure_weeks:
        week = rows.filter(
            pl.col("local_date").is_between(first, first + timedelta(days=DAYS_PER_WEEK - 1))
        )
        if week.is_empty():
            continue
        long = (
            week.select(
                "time", measured="actual_mw", gk="gk", rte="rte", rte_debiased="rte_debiased"
            )
            .unpivot(index="time", variable_name="key", value_name="gw")
            .with_columns(forecast=pl.col("key").replace_strict(NAMES), gw=pl.col("gw") / 1000)
        )
        panels.append(
            alt.Chart(long, mark=alt.MarkDef(type="line", strokeWidth=1.5))
            .encode(
                x=alt.X("time:T", title=f"{label.capitalize()} week from {first:%d %B %Y} (UTC)"),
                y=alt.Y("gw:Q", title="Demand (GW)", scale=alt.Scale(zero=False)),
                color=colour_scale(keys=keys),
            )
            .properties(width=WIDTH, height=180)
        )
    if not panels:
        return None
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="French national demand and three day-ahead forecasts issued at 08:00 UTC",
            subtitle=["Hourly; measured demand is ENTSO-E's actual load for France."],
            anchor="start",
        )
    )


def mae_chart(*, rows: pl.DataFrame) -> alt.VConcatChart:
    """Return each forecast's MAE by local hour and by month, at the first origin."""
    keys = ["gk", "g", "rte", "rte_debiased", "last_week", "climatology"]
    long = rows.unpivot(
        index=["local_hour", "month", "actual_mw"], on=keys, variable_name="key", value_name="mw"
    ).with_columns(error=(pl.col("mw") - pl.col("actual_mw")).abs() / 1000)
    by_hour = long.group_by("key", "local_hour").agg(mae=pl.col("error").mean())
    by_month = long.group_by("key", "month").agg(mae=pl.col("error").mean())
    colour = colour_scale(keys=keys, with_dots=True)
    hour = (
        alt.Chart(
            by_hour.with_columns(forecast=pl.col("key").replace_strict(NAMES)),
            mark=alt.MarkDef(type="line", point=True),
        )
        .encode(
            x=alt.X(
                "local_hour:Q", title="Local hour (Paris)", axis=alt.Axis(values=[0, 6, 12, 18])
            ),
            y=alt.Y("mae:Q", title="MAE (GW; smaller is better)"),
            color=colour,
        )
        .properties(width=WIDTH, height=200)
    )
    month = (
        alt.Chart(
            by_month.with_columns(forecast=pl.col("key").replace_strict(NAMES)),
            mark=alt.MarkDef(type="line", point=True),
        )
        .encode(
            x=alt.X("month:O", title="Month"),
            y=alt.Y("mae:Q", title="MAE (GW; smaller is better)"),
            color=colour,
        )
        .properties(width=WIDTH, height=200)
    )
    return alt.vconcat(hour, month).properties(
        title=alt.TitleParams(
            text="Mean absolute error by hour of the day and by month, issued at 08:00 UTC",
            subtitle=["French national demand, every scored hour of the development months."],
            anchor="start",
        )
    )


def control_chart(*, control: dict) -> alt.Chart:
    """Return the positive control's MAPE beside the paper's."""
    frame = pl.DataFrame(
        {
            "model": ["GAM", "GAM", "GAM with Kalman filter", "GAM with Kalman filter"],
            "source": ["This re-implementation", "Obst et al. (2020)"] * 2,
            "mape": [
                control["g_mape_pct"],
                control["g_paper_mape_pct"],
                control["gk_mape_pct"],
                control["gk_paper_mape_pct"],
            ],
        }
    )
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="bar"))
        .encode(
            y=alt.Y("model:N", title=None),
            yOffset="source:N",
            x=alt.X("mape:Q", title="MAPE (%; smaller is better)"),
            color=alt.Color(
                "source:N",
                scale=alt.Scale(
                    domain=["This re-implementation", "Obst et al. (2020)"],
                    range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE],
                ),
                legend=alt.Legend(title=None, orient="top", symbolType="square"),
            ),
        )
        .properties(
            width=WIDTH,
            height=140,
            title=alt.TitleParams(
                text="Positive control: 1 September 2019 to 15 March 2020",
                subtitle=[
                    "Hourly éCO2mix consolidated consumption here; half-hourly in the paper."
                ],
                anchor="start",
            ),
        )
    )


def main() -> None:
    """Print the numbers and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, marker="fixed_code_review", smoke=args.smoke, smoke_dir=args.smoke_dir
    )
    scores = root / "scores"
    summary = json.loads((scores / "summary.json").read_text())
    slices = pl.read_parquet(scores / "slices.parquet")
    deciles = pl.read_parquet(scores / "temperature_deciles.parquet")
    rows = pl.read_parquet(scores / "scored_rows.parquet")
    print_numbers(summary=summary, slices=slices, deciles=deciles, show=Printer(hidden=args.smoke))
    print_fallbacks(fits=root / "fits")
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    first = rows.filter(pl.col("origin") == settings.origins[0].name)
    written: list[Path] = []
    weeks = weeks_chart(settings=settings, rows=first)
    if weeks is not None:
        weeks.save(str(figures / "weeks.svg"))
        written.append(figures / "weeks.svg")
    mae_chart(rows=first).save(str(figures / "mae_by_hour_and_month.svg"))
    written.append(figures / "mae_by_hour_and_month.svg")
    if summary.get("P0"):
        control_chart(control=summary["P0"]).save(str(figures / "positive_control.svg"))
        written.append(figures / "positive_control.svg")
    print("Figures:", ", ".join(str(path) for path in written), flush=True)


if __name__ == "__main__":
    main()
