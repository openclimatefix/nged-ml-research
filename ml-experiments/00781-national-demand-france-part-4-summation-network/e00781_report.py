"""Experiment 781: print every number the write-up quotes, and draw its figures.

The report reads only what `e00781_score.py` and the chains wrote (`scores/*.json`, the slice and
decile tables, `scores/rows.parquet`, and each chain's `losses.json` and `attributions.json`), and,
for the correlation of the regional errors, experiment 779's stored regional forecasts. It prints
the screen, the planned contrasts and the verdict, each slice's metrics with the tails (coverage
and pinball loss at 0.01, 0.05, 0.95, and 0.99), the error by temperature decile, N's attributions
by input group, and the correlation of K1's regional errors, labelling the CRPS as approximated
from the 11 quantiles. It draws, under `figures/`:

- `losses.svg`: the training and held-out loss of `n` and `f` against the epoch, for the first
  screen month and seed 0, with the kept epoch marked (the scaled sum fits no iterations);
- `forecast_weeks.svg`: a winter week and a summer week of national demand against N's median and
  10% to 90% band, S, K1, and RTE's forecast, each day forecast at 08:00 UTC the day before, seed 0;
- `forecast_day.svg`: the full horizon of one forecast, the 24 hours of the first day of the
  winter week, with N's 1% to 99% and 10% to 90% bands and median against measured demand;
- `error_by_hour_and_month.svg`: the MAE of N, F, S, K1, RTE, and debiased RTE by local hour and
  by month;
- `attributions.svg`: each input group's share of N's mean absolute gradient times input, averaged
  over every N chain;
- `regional_error_correlation.svg`: the correlation across hours of K1's regional errors (actual
  minus median) between each pair of regions, over the development months, seed 0.

With `--smoke` the report reads the smoke folder, so the figures show the held-out weeks of the
smoke chains and no benchmark, and the correlation figure reads only months before the first
screen month. Run every SVG through `npx svgo@4 --multipass --precision=1 --final-newline` before
committing a copy.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import polars as pl
from e00779_gate import chain_dir
from e00779_report import print_json, print_tables, top_legend
from e00781_gate import add_common_arguments, gate_or_smoke, source_dir
from e00781_settings import SETTINGS_BY_NAME, SumSettings
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    BRAND_ORANGE_LIGHT,
    DATA_BLUE,
    DATA_GREEN,
    DATA_PURPLE,
    DATA_SKY,
    DATA_SKY_LIGHT,
)
from studies.charts import CONTENT_WIDTH_PX

SYSTEM_COLOURS: Final[dict[str, str]] = {
    "n": BRAND_ORANGE,
    "f": DATA_PURPLE,
    "s": DATA_GREEN,
    "k1": DATA_BLUE,
    "rte": DATA_SKY,
    "rte_debiased": DATA_SKY_LIGHT,
}
SYSTEM_NAMES: Final[dict[str, str]] = {
    "n": "N, summation network",
    "f": "F, France-only twin",
    "s": "S, scaled sum of regions",
    "k1": "K1, France series",
    "rte": "RTE day-ahead",
    "rte_debiased": "RTE, debiased",
}
WEEK_SYSTEMS: Final[tuple[str, ...]] = ("n", "s", "k1", "rte")
ACTUAL_NAME: Final[str] = "Measured demand"
BAND_NAME: Final[str] = "N 10% to 90%"
WIDE_BAND_NAME: Final[str] = "N 1% to 99%"
BAND_OPACITY: Final[float] = 0.35
WIDE_BAND_OPACITY: Final[float] = 0.18
HOUR_TICKS: Final[list[int]] = [0, 6, 12, 18]
WEEK_DAYS: Final[int] = 7
PANEL_HEIGHT_PX: Final[int] = 180
PLOT_WIDTH_PX: Final[int] = CONTENT_WIDTH_PX - 90
MW_PER_GW: Final[float] = 1000.0

LayeredType = alt.LayerChart | alt.FacetChart
"""What `alt.layer(...).properties(...)` returns, as Altair types it."""


def _title(*, text: str, subtitle: list[str]) -> alt.TitleParams:
    """Return a left-anchored title with its subtitle lines."""
    return alt.TitleParams(text=text, subtitle=subtitle, anchor="start")


def losses_chart(*, settings: SumSettings, root: Path) -> LayeredType | None:
    """Return the loss curves of `n` and `f` for the first screen month and seed 0, or None."""
    month = settings.base.country.screen_months[0]
    records: list[dict[str, Any]] = []
    for arm in ("n", "f"):
        path = chain_dir(root=root, arm=arm, month=month, seed=0) / "losses.json"
        if not path.exists():
            continue
        entry = json.loads(path.read_text())
        for epoch in entry["log"]:
            for kind, key in (("training", "train_loss"), ("held-out", "val_nll")):
                records.append(
                    {
                        "name": SYSTEM_NAMES[arm],
                        "epoch": int(epoch["epoch"]),
                        "kind": kind,
                        "loss": float(epoch[key]),
                        "kept": int(epoch["epoch"]) == entry["best_epoch"],
                    }
                )
    if not records:
        return None
    frame = pl.DataFrame(records)
    names = [SYSTEM_NAMES[arm] for arm in ("n", "f") if SYSTEM_NAMES[arm] in frame["name"]]
    colour_scale = alt.Scale(
        domain=names,
        range=[SYSTEM_COLOURS[arm] for arm in ("n", "f") if SYSTEM_NAMES[arm] in names],
    )
    lines = alt.Chart(frame, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
        x=alt.X("epoch:Q", title="Epoch"),
        y=alt.Y("loss:Q", title="Negative log-likelihood (smaller is better)").scale(zero=False),
        color=alt.Color("name:N", scale=colour_scale, legend=top_legend(symbolType="stroke")),
        strokeDash=alt.StrokeDash(
            "kind:N",
            scale=alt.Scale(domain=["training", "held-out"], range=[[1, 0], [5, 3]]),
            legend=top_legend(symbolType="stroke", symbolStrokeColor=BLACK_1),
        ),
        detail="kind:N",
    )
    kept = alt.Chart(
        frame.filter(pl.col("kept") & (pl.col("kind") == "held-out")).with_columns(
            marker=pl.lit("kept epoch")
        ),
        mark=alt.MarkDef(type="point", filled=True, size=50),
    ).encode(
        x="epoch:Q",
        y="loss:Q",
        color=alt.Color("name:N", scale=colour_scale, legend=None),
        shape=alt.Shape(
            "marker:N",
            scale=alt.Scale(domain=["kept epoch"], range=["circle"]),
            legend=top_legend(symbolFillColor=BLACK_1),
        ),
    )
    return alt.layer(lines, kept).properties(
        width=PLOT_WIDTH_PX,
        height=PANEL_HEIGHT_PX,
        title=_title(
            text="Training and held-out loss of N and F",
            subtitle=[
                (
                    f"Test month {month}, seed 0. Held-out loss: the held-out weeks. The dot "
                    "marks the stored epoch. S is a closed form and has no loss curve."
                )
            ],
        ),
    )


def _actual_and_systems(*, rows: pl.DataFrame, systems: tuple[str, ...]) -> pl.DataFrame:
    """Return the measured demand and each system's median, in GW, in long form with `name`."""
    lines = rows.filter(pl.col("system").is_in(list(systems))).select(
        "time", "system", gw=pl.col("q50") / MW_PER_GW
    )
    actual = (
        rows.filter(pl.col("system") == "n")
        .select("time", gw=pl.col("actual_mw") / MW_PER_GW)
        .with_columns(system=pl.lit("actual"))
    )
    names = {"actual": ACTUAL_NAME} | SYSTEM_NAMES
    return pl.concat([actual, lines], how="diagonal_relaxed").with_columns(
        name=pl.col("system").replace_strict(names)
    )


def _week_panel(*, rows: pl.DataFrame, start: Any, label: str) -> LayeredType:
    """Return one week's panel: N's 10% to 90% band, measured demand, and the systems' medians."""
    week = rows.filter(
        pl.col("local_date").is_between(start, start + timedelta(days=WEEK_DAYS - 1))
    )
    present = [system for system in WEEK_SYSTEMS if system in week["system"]]
    names = [ACTUAL_NAME, *[SYSTEM_NAMES[system] for system in present]]
    colours = [BLACK_1, *[SYSTEM_COLOURS[system] for system in present]]
    band = alt.Chart(
        week.filter(pl.col("system") == "n").with_columns(
            low=pl.col("q10") / MW_PER_GW, high=pl.col("q90") / MW_PER_GW, band=pl.lit(BAND_NAME)
        ),
        mark=alt.MarkDef(type="area", opacity=BAND_OPACITY),
    ).encode(
        x="time:T",
        y="low:Q",
        y2="high:Q",
        fill=alt.Fill(
            "band:N",
            scale=alt.Scale(domain=[BAND_NAME], range=[BRAND_ORANGE_LIGHT]),
            legend=top_legend(symbolType="square", symbolOpacity=BAND_OPACITY),
        ),
    )
    line = alt.Chart(
        _actual_and_systems(rows=week, systems=tuple(present)), mark=alt.MarkDef(type="line")
    ).encode(
        x=alt.X("time:T", title="Time (UTC)"),
        y=alt.Y("gw:Q", title="National demand (GW)").scale(zero=False),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=names, range=colours),
            legend=top_legend(symbolType="stroke"),
        ),
    )
    return alt.layer(band, line).properties(
        width=PLOT_WIDTH_PX, height=PANEL_HEIGHT_PX, title=f"{label} week from {start}"
    )


def _seed_zero(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Keep seed 0 of every arm and K1, and every benchmark row."""
    return rows.filter(pl.col("seed").is_in([0, -1]))


def forecast_weeks_chart(*, settings: SumSettings, rows: pl.DataFrame) -> alt.VConcatChart | None:
    """Return the winter and summer weeks of `figure_weeks`, or the first week present, or None."""
    rows = _seed_zero(rows=rows)
    if rows.filter(pl.col("system") == "n").is_empty():
        return None
    days = set(rows["local_date"].unique().to_list())
    weeks = [(label, day) for label, day in settings.base.country.figure_weeks if day in days]
    if not weeks:
        weeks = [("First", min(days))]
    panels = [_week_panel(rows=rows, start=day, label=label.capitalize()) for label, day in weeks]
    return alt.vconcat(*panels).properties(
        title=_title(
            text="French national demand and its day-ahead forecasts",
            subtitle=["Each day forecast at 08:00 UTC on the day before; every network at seed 0."],
        )
    )


def forecast_day_chart(*, settings: SumSettings, rows: pl.DataFrame) -> LayeredType | None:
    """Return N's full 24-hour horizon on the first day of the winter week, or the first day."""
    rows = _seed_zero(rows=rows).filter(pl.col("system") == "n")
    if rows.is_empty():
        return None
    days = set(rows["local_date"].unique().to_list())
    wanted = [day for _, day in settings.base.country.figure_weeks if day in days]
    day = wanted[0] if wanted else min(days)
    one = rows.filter(pl.col("local_date") == day).with_columns(
        (pl.col(column).cast(pl.Float64) / MW_PER_GW).alias(f"{column}_gw")
        for column in ("q01", "q10", "q50", "q90", "q99", "actual_mw")
    )
    bands = pl.concat(
        [
            one.select("time", low="q01_gw", high="q99_gw", band=pl.lit(WIDE_BAND_NAME)),
            one.select("time", low="q10_gw", high="q90_gw", band=pl.lit(BAND_NAME)),
        ]
    )
    band = alt.Chart(bands, mark=alt.MarkDef(type="area")).encode(
        x="time:T",
        y="low:Q",
        y2="high:Q",
        fill=alt.Fill(
            "band:N",
            scale=alt.Scale(
                domain=[WIDE_BAND_NAME, BAND_NAME], range=[BRAND_ORANGE_LIGHT, BRAND_ORANGE_LIGHT]
            ),
            legend=top_legend(symbolType="square"),
        ),
        opacity=alt.Opacity(
            "band:N",
            scale=alt.Scale(
                domain=[WIDE_BAND_NAME, BAND_NAME], range=[WIDE_BAND_OPACITY, BAND_OPACITY]
            ),
            legend=None,
        ),
    )
    lines = pl.concat(
        [
            one.select("time", gw="actual_mw_gw", name=pl.lit(ACTUAL_NAME)),
            one.select("time", gw="q50_gw", name=pl.lit("N median")),
        ]
    )
    line = alt.Chart(lines, mark=alt.MarkDef(type="line", point=True)).encode(
        x=alt.X("time:T", title="Time (UTC)"),
        y=alt.Y("gw:Q", title="National demand (GW)").scale(zero=False),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=[ACTUAL_NAME, "N median"], range=[BLACK_1, BRAND_ORANGE]),
            legend=top_legend(symbolType="stroke"),
        ),
    )
    return alt.layer(band, line).properties(
        width=PLOT_WIDTH_PX,
        height=PANEL_HEIGHT_PX + 40,
        title=_title(
            text=f"The full horizon of one forecast: the 24 hours of {day}",
            subtitle=[
                "N, seed 0, forecast at 08:00 UTC on the day before, against measured demand."
            ],
        ),
    )


def error_chart(*, rows: pl.DataFrame) -> alt.VConcatChart:
    """Return each system's MAE by local hour and by month, every seed averaged."""
    systems = [system for system in SYSTEM_COLOURS if system in rows["system"].unique().to_list()]
    colour = alt.Color(
        "name:N",
        scale=alt.Scale(
            domain=[SYSTEM_NAMES[system] for system in systems],
            range=[SYSTEM_COLOURS[system] for system in systems],
        ),
        legend=top_legend(symbolType="stroke"),
    )
    chosen = rows.filter(pl.col("system").is_in(systems))
    panels = []
    for column, title, kind in (
        ("local_hour", "Local hour", "Q"),
        ("month", "Target month", "O"),
    ):
        table = (
            chosen.group_by("system", column)
            .agg(mae_gw=pl.col("ae").mean() / MW_PER_GW)
            .with_columns(name=pl.col("system").replace_strict(SYSTEM_NAMES))
        )
        axis = alt.Axis(values=HOUR_TICKS) if column == "local_hour" else alt.Axis()
        panels.append(
            alt.Chart(table, mark=alt.MarkDef(type="line", point=True))
            .encode(
                x=alt.X(f"{column}:{kind}", title=title, axis=axis),
                y=alt.Y("mae_gw:Q", title="MAE (GW; smaller is better)"),
                color=colour,
            )
            .properties(width=PLOT_WIDTH_PX, height=PANEL_HEIGHT_PX)
        )
    return alt.vconcat(*panels).properties(
        title=_title(
            text="Mean absolute error of the median forecast by hour and by month",
            subtitle=[
                "French national demand, forecast at 08:00 UTC the day before; seeds pooled."
            ],
        )
    )


def attribution_table(*, settings: SumSettings, root: Path) -> pl.DataFrame:
    """Return each input group's mean share of N's attributions over every N chain, largest first.

    Args:
        settings: The run settings, whose country names the regions.
        root: The output folder.

    Returns:
        Columns `group` (a region's name, `France`, `hour`, `day type`, or `temperature`),
        `share` (mean over chains), and `chains`.
    """
    country = settings.base.country
    names = {country.national_series_id: "France"} | dict(country.regional_series)
    records = [
        {"group": names.get(group, group), "share": float(share)}
        for path in sorted((root / "chains" / "n").glob("*/s*/attributions.json"))
        for group, share in json.loads(path.read_text())["shares"].items()
    ]
    if not records:
        return pl.DataFrame(schema={"group": pl.String, "share": pl.Float64, "chains": pl.UInt32})
    return (
        pl.DataFrame(records)
        .group_by("group")
        .agg(share=pl.col("share").mean(), chains=pl.len())
        .sort("share", descending=True)
    )


def attribution_chart(*, table: pl.DataFrame) -> alt.Chart:
    """Return a bar per input group of N's mean attribution share."""
    return (
        alt.Chart(table, mark=alt.MarkDef(type="bar", color=BRAND_ORANGE))
        .encode(
            x=alt.X("share:Q", title="Share of N's mean absolute gradient times input"),
            y=alt.Y("group:N", title=None, sort="-x"),
        )
        .properties(
            width=CONTENT_WIDTH_PX - 230,
            height=18 * max(table.height, 1),
            title=_title(
                text="Which inputs N's median leans on",
                subtitle=[
                    "Each forecast's 11 quantiles summed per series; averaged over every N chain."
                ],
            ),
        )
    )


def regional_error_correlation(
    *, settings: SumSettings, months: list[str], seed: int = 0
) -> pl.DataFrame:
    """Return the correlation across hours of K1's regional errors between each pair of regions.

    Args:
        settings: The run settings.
        months: The test months of experiment 779's chains to read.
        seed: The seed.

    Returns:
        Columns `region_a`, `region_b` (names), and `correlation`, every ordered pair.
    """
    country = settings.base.country
    regions = list(country.regional_series)
    frames = [
        pl.scan_parquet(
            chain_dir(
                root=source_dir(settings=settings), arm=settings.source_arm, month=month, seed=seed
            )
            / "predictions.parquet"
        )
        .filter((pl.col("row_kind") == "test") & pl.col("series_id").is_in(regions))
        .select("time", "series_id", error=pl.col("target_mw") - pl.col("q50"))
        .collect()
        for month in months
    ]
    wide = pl.concat(frames).pivot(on="series_id", index="time", values="error").drop_nulls()
    names = dict(country.regional_series)
    return pl.DataFrame(
        [
            {
                "region_a": names[a],
                "region_b": names[b],
                "correlation": float(wide.select(pl.corr(a, b)).item()),
            }
            for a in regions
            for b in regions
        ]
    )


def correlation_chart(*, table: pl.DataFrame) -> LayeredType:
    """Return a heat map of the correlation of the regional errors, with each value written in."""
    order = table["region_a"].unique(maintain_order=True).to_list()
    x = alt.X("region_a:N", title=None, sort=order, axis=alt.Axis(labelAngle=-45))
    y = alt.Y("region_b:N", title=None, sort=order)
    cells = alt.Chart(table, mark=alt.MarkDef(type="rect")).encode(
        x=x,
        y=y,
        color=alt.Color(
            "correlation:Q",
            title="Correlation",
            scale=alt.Scale(domain=[0, 1], range=["#FFFFFF", DATA_BLUE]),
            legend=alt.Legend(orient="top", gradientLength=200),
        ),
    )
    labels = alt.Chart(table, mark=alt.MarkDef(type="text", fontSize=9)).encode(
        x=x, y=y, text=alt.Text("correlation:Q", format=".2f")
    )
    side = CONTENT_WIDTH_PX - 200
    return alt.layer(cells, labels).properties(
        width=side,
        height=side,
        title=_title(
            text="Correlation of K1's regional errors between regions",
            subtitle=["Hourly error (actual minus median) of each region's forecast; seed 0."],
        ),
    )


def main() -> None:
    """Print the numbers and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    scores = root / "scores"
    for name, title in (
        ("screen", "Screen, interim"),
        ("final", "Planned contrasts"),
        ("verdict", "Verdict"),
        ("validation", "Held-out weeks (smoke)"),
    ):
        print_json(path=scores / f"{name}.json", title=title)
    print_tables(scores=scores)
    attributions = attribution_table(settings=settings, root=root)
    country = settings.base.country
    months = (
        settings.source_months(month=country.screen_months[0])
        if args.smoke
        else list(country.dev_months)
    )
    correlation = regional_error_correlation(settings=settings, months=months)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        print("\n== N's attribution share by input group ==")
        print(attributions)
        print(f"\n== Correlation of K1's regional errors, months {months[0]} to {months[-1]} ==")
        print(correlation.pivot(on="region_b", index="region_a", values="correlation"))
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    charts: dict[str, Any] = {
        "losses.svg": losses_chart(settings=settings, root=root),
        "attributions.svg": attribution_chart(table=attributions) if attributions.height else None,
        "regional_error_correlation.svg": correlation_chart(table=correlation),
    }
    rows_path = scores / "rows.parquet"
    if rows_path.exists():
        rows = pl.read_parquet(rows_path)
        charts |= {
            "forecast_weeks.svg": forecast_weeks_chart(settings=settings, rows=rows),
            "forecast_day.svg": forecast_day_chart(settings=settings, rows=rows),
            "error_by_hour_and_month.svg": error_chart(rows=rows),
        }
    written = []
    for name, chart in charts.items():
        if chart is not None:
            chart.save(str(figures / name))
            written.append(name)
    print(f"\nWrote {written} to {figures}.")


if __name__ == "__main__":
    main()
