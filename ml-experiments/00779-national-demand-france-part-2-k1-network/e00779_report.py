"""Experiment 779: print every number the write-up quotes, and draw its four figures.

The report reads only what `e00779_score.py` and the chains wrote: `scores/*.json`, the slice and
decile tables, `scores/rows.parquet`, and the chains' `losses.json`. It prints the screen, the
controls, the planned contrasts and the verdict, the ablation, each slice's metrics with the tails
(coverage and pinball loss at 0.01, 0.05, 0.95, and 0.99), and the error by temperature decile,
whichever of those exist, labelling the CRPS as approximated from the 11 quantiles. It also prints
each region's monthly ratio to ENTSO-E's national load. It draws, under `figures/`:

- `losses.svg`: each arm's training and held-out loss against the epoch, one panel per step, for
  the first screen month and seed 0, with the kept epoch marked;
- `forecast_week.svg`: a week of national demand against K1's median and 10% to 90% band, `gk`, and
  RTE's forecast, at the 08:00 UTC origin, seed 0;
- `error_by_hour_and_month.svg`: each system's MAE by local hour and by month;
- `cold_dull_days.svg`: each system's MAE on all hours, the cold days, the coldest tenth of days,
  the cold dull days, and the ordinary winter weekdays.

With `--smoke` the report reads the smoke folder, so the figures show the held-out validation rows
of the smoke chains and no benchmark. Run every SVG through `npx svgo@4 --multipass --precision=1
--final-newline` before committing a copy.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import polars as pl
from e00779_gate import add_common_arguments, chain_dir, gate_or_smoke, input_tables
from e00779_settings import SETTINGS_BY_NAME, RunSettings
from e00779_world import hourly_values
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    BRAND_ORANGE_LIGHT,
    DATA_AMBER,
    DATA_BLUE,
    DATA_DEEP_TEAL,
    DATA_GREEN,
    DATA_MAGENTA,
    DATA_PURPLE,
    DATA_SKY,
)
from studies.charts import CONTENT_WIDTH_PX

SYSTEM_COLOURS: Final[dict[str, str]] = {
    "k1": BRAND_ORANGE,
    "k1-09utc": DATA_PURPLE,
    "gk": DATA_BLUE,
    "rte": DATA_SKY,
    "rte_debiased": DATA_GREEN,
}
SYSTEM_NAMES: Final[dict[str, str]] = {
    "k1": "K1 (08:00 UTC)",
    "k1-09utc": "K1 twin (09:00 UTC)",
    "gk": "GAM with Kalman filter",
    "rte": "RTE day-ahead",
    "rte_debiased": "RTE, debiased",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "k1": BRAND_ORANGE,
    "k1-09utc": DATA_PURPLE,
    "calendar": DATA_BLUE,
    "no-925hpa": DATA_SKY,
    "no-history": DATA_GREEN,
    "station": BLACK_1,
    "t-max": DATA_MAGENTA,
    "t-min": DATA_DEEP_TEAL,
    "t-mean": DATA_AMBER,
}
ACTUAL_NAME: Final[str] = "Measured demand"
BAND_NAME: Final[str] = "K1 10% to 90%"
BAND_OPACITY: Final[float] = 0.35
SLICE_NAMES: Final[dict[str, str]] = {
    "all": "All hours",
    "cold_below_3c": "Cold days (below 3 °C)",
    "coldest_tenth_of_days": "Coldest tenth of days",
    "cold_dull_days": "Cold dull days",
    "ordinary_winter_weekdays": "Ordinary winter weekdays",
}
CRPS_LABEL: Final[str] = (
    "crps_11q_mw: the CRPS approximated from 11 quantiles (twice the mean pinball loss), in MW."
)
HOUR_TICKS: Final[list[int]] = [0, 6, 12, 18]
WEEK_DAYS: Final[int] = 7
PANEL_HEIGHT_PX: Final[int] = 180


def top_legend(**symbol: Any) -> alt.Legend:
    """Return an untitled legend above the plot, with the glyph settings given."""
    return alt.Legend(orient="top", labelLimit=0, title=None, **symbol)


def print_json(*, path: Path, title: str) -> dict | None:
    """Print a scores file under a title, and return it, or None if it is missing."""
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    print(f"\n== {title} ({path.name}) ==")
    print(json.dumps(payload, indent=1, default=str))
    return payload


def regional_ratios(*, settings: RunSettings, sealed: bool) -> pl.DataFrame:
    """Return each region's monthly mean ratio of its load to ENTSO-E's national load.

    Args:
        settings: The run settings.
        sealed: Whether to read the sealed months too.

    Returns:
        One row per month, one column per region: the mean over the month's hours of the region's
        raw hourly load over the national load of the same hour.
    """
    country = settings.country
    values = hourly_values(
        tables=input_tables(settings=settings), country=country, sealed=sealed
    ).drop_nulls("value_mw")
    national = values.filter(pl.col("series_id") == country.national_series_id).select(
        "time", national_mw="value_mw"
    )
    return (
        values.filter(pl.col("series_id") != country.national_series_id)
        .join(national, on="time", how="inner")
        .group_by(month=pl.col("time").dt.strftime("%Y-%m"), series_id="series_id")
        .agg(ratio=(pl.col("value_mw") / pl.col("national_mw")).mean())
        .sort("series_id")
        .pivot(on="series_id", index="month", values="ratio")
        .sort("month")
    )


def print_tables(*, scores: Path) -> None:
    """Print the slice metrics and the temperature deciles."""
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        for name in ("slices", "temperature_deciles"):
            path = scores / f"{name}.parquet"
            if path.exists():
                print(f"\n== {name} ==")
                if name == "slices":
                    print(CRPS_LABEL)
                print(pl.read_parquet(path))


def losses_chart(*, settings: RunSettings, root: Path) -> alt.VConcatChart | None:
    """Return each arm's loss curves for seed 0, or None.

    Each arm shows the first screen month where that month has a chain, and otherwise the first
    winter month of the daily temperature ablation, which is the only month family the ablation
    arms run on.
    """
    month = settings.country.screen_months[0]
    ablation_month = settings.ablation_months[0]
    records = []
    for arm in ARM_COLOURS:
        path = chain_dir(root=root, arm=arm, month=month, seed=0) / "losses.json"
        if not path.exists():
            path = chain_dir(root=root, arm=arm, month=ablation_month, seed=0) / "losses.json"
        if not path.exists():
            continue
        for step, entry in json.loads(path.read_text()).items():
            for epoch in entry["log"]:
                for kind, key in (("training", "train_loss"), ("held-out", "val_nll")):
                    records.append(
                        {
                            "arm": arm,
                            "step": step,
                            "epoch": int(epoch["epoch"]),
                            "kind": kind,
                            "loss": float(epoch[key]),
                            "kept": int(epoch["epoch"]) == entry["best_epoch"],
                        }
                    )
    if not records:
        return None
    frame = pl.DataFrame(records)
    arms = [arm for arm in ARM_COLOURS if arm in frame["arm"].unique().to_list()]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=arms, range=[ARM_COLOURS[arm] for arm in arms]),
        legend=top_legend(symbolType="stroke"),
    )
    dash = alt.StrokeDash(
        "kind:N",
        scale=alt.Scale(domain=["training", "held-out"], range=[[1, 0], [5, 3]]),
        legend=top_legend(symbolType="stroke", symbolStrokeColor=BLACK_1),
    )
    panels = []
    for step in ("pretrain", "ens", "finetune"):
        rows = frame.filter(pl.col("step") == step)
        if rows.is_empty():
            continue
        lines = alt.Chart(rows, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Loss (negative log-likelihood)", scale=alt.Scale(zero=False)),
            color=colour,
            strokeDash=dash,
            detail="kind:N",
        )
        kept = alt.Chart(
            rows.filter(pl.col("kept") & (pl.col("kind") == "held-out")).with_columns(
                marker=pl.lit("kept epoch")
            ),
            mark=alt.MarkDef(type="point", filled=True, size=50),
        ).encode(
            x="epoch:Q",
            y="loss:Q",
            color=alt.Color("arm:N", scale=alt.Scale(domain=arms), legend=None),
            shape=alt.Shape(
                "marker:N",
                scale=alt.Scale(domain=["kept epoch"], range=["circle"]),
                legend=top_legend(symbolFillColor=BLACK_1),
            ),
        )
        panels.append(
            alt.layer(lines, kept).properties(
                title=f"Step: {step}", width=CONTENT_WIDTH_PX - 90, height=PANEL_HEIGHT_PX
            )
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="Training and held-out loss of each arm (smaller is better)",
            subtitle=[
                (
                    f"Test month {month} (ablation arms without a {month} fit: {ablation_month}), "
                    "seed 0. Training loss is weighted and includes "
                ),
                (
                    "the knot penalty; held-out loss is the unweighted negative log-likelihood of "
                    "the held-out weeks. The dot marks the stored epoch."
                ),
            ],
            anchor="start",
        )
    )


def forecast_week_chart(
    *, settings: RunSettings, rows: pl.DataFrame
) -> alt.LayerChart | alt.FacetChart | None:
    """Return a week of measured demand against K1, `gk`, and RTE at the first origin, or None."""
    first_origin = settings.country.origins[0].name
    rows = rows.filter(
        (pl.col("origin").is_in([first_origin, "validation"]))
        & (pl.col("seed").is_in([0, -1]))
        & pl.col("system").is_in(["k1", "gk", "rte"])
    )
    if rows.is_empty():
        return None
    days = sorted(rows["local_date"].unique().to_list())
    wanted = [day for _, day in settings.country.figure_weeks if day in days]
    start = wanted[0] if wanted else days[0]
    week = rows.filter(
        pl.col("local_date").is_between(start, start + timedelta(days=WEEK_DAYS - 1))
    ).with_columns(gw=pl.col("q50") / 1000)
    lines = week.select("time", "system", "gw").with_columns(
        name=pl.col("system").replace_strict(SYSTEM_NAMES)
    )
    actual = (
        week.filter(pl.col("system") == "k1")
        .select("time", gw=pl.col("actual_mw") / 1000)
        .with_columns(system=pl.lit("actual"), name=pl.lit(ACTUAL_NAME))
    )
    names = [ACTUAL_NAME, *[SYSTEM_NAMES[s] for s in ("k1", "gk", "rte") if s in week["system"]]]
    colours = [BLACK_1, *[SYSTEM_COLOURS[s] for s in ("k1", "gk", "rte") if s in week["system"]]]
    band = alt.Chart(
        week.filter(pl.col("system") == "k1").with_columns(
            low=pl.col("q10") / 1000, high=pl.col("q90") / 1000, band=pl.lit(BAND_NAME)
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
        pl.concat([actual, lines], how="diagonal_relaxed"), mark=alt.MarkDef(type="line")
    ).encode(
        x=alt.X("time:T", title="Time (UTC)"),
        y=alt.Y("gw:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=names, range=colours),
            legend=top_legend(symbolType="stroke"),
        ),
    )
    return alt.layer(band, line).properties(
        width=CONTENT_WIDTH_PX - 90,
        height=PANEL_HEIGHT_PX + 60,
        title=alt.TitleParams(
            text=f"A week of French national demand from {start} and its day-ahead forecasts",
            subtitle=["Forecasts made at the 08:00 UTC origin the day before; K1 seed 0."],
            anchor="start",
        ),
    )


def own_origin(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Keep each system at its own origin: the twin at 09:00 UTC, every other system at 08:00 UTC.

    The scores hold each benchmark at both origins, so a chart that grouped by system alone would
    average a benchmark's two origins into one line or draw two bars under one legend label.
    """
    origin = (
        pl.when(pl.col("system") == "k1-09utc").then(pl.lit("09utc")).otherwise(pl.lit("08utc"))
    )
    return frame.filter(pl.col("origin") == origin)


def error_chart(*, rows: pl.DataFrame) -> alt.VConcatChart:
    """Return each system's MAE by local hour and by month."""
    systems = [s for s in SYSTEM_COLOURS if s in rows["system"].unique().to_list()]
    colour = alt.Color(
        "name:N",
        scale=alt.Scale(
            domain=[SYSTEM_NAMES[s] for s in systems], range=[SYSTEM_COLOURS[s] for s in systems]
        ),
        legend=top_legend(symbolType="stroke"),
    )
    rows = own_origin(frame=rows)
    by_hour = (
        rows.filter(pl.col("system").is_in(systems))
        .group_by("system", "local_hour")
        .agg(mae_gw=pl.col("ae").mean() / 1000)
        .with_columns(name=pl.col("system").replace_strict(SYSTEM_NAMES))
    )
    by_month = (
        rows.filter(pl.col("system").is_in(systems))
        .group_by("system", "month")
        .agg(mae_gw=pl.col("ae").mean() / 1000)
        .with_columns(name=pl.col("system").replace_strict(SYSTEM_NAMES))
    )
    mark = alt.MarkDef(type="line", point=True)
    hour = alt.Chart(by_hour, mark=mark).encode(
        x=alt.X("local_hour:Q", title="Local hour", axis=alt.Axis(values=HOUR_TICKS)),
        y=alt.Y("mae_gw:Q", title="MAE (GW; smaller is better)"),
        color=colour,
    )
    month = alt.Chart(by_month, mark=mark).encode(
        x=alt.X("month:O", title="Target month"),
        y=alt.Y("mae_gw:Q", title="MAE (GW; smaller is better)"),
        color=colour,
    )
    size = {"width": CONTENT_WIDTH_PX - 90, "height": PANEL_HEIGHT_PX}
    return alt.vconcat(hour.properties(**size), month.properties(**size)).properties(
        title=alt.TitleParams(
            text="Mean absolute error of the median forecast by hour and by month",
            subtitle=["French national demand; K1 averaged over its seeds."],
            anchor="start",
        )
    )


def cold_chart(*, slices: pl.DataFrame) -> alt.Chart:
    """Return each system's MAE on the all-hours slice and the cold-weather slices."""
    systems = [s for s in SYSTEM_COLOURS if s in slices["system"].unique().to_list()]
    frame = (
        own_origin(frame=slices)
        .filter(pl.col("slice").is_in(list(SLICE_NAMES)) & pl.col("system").is_in(systems))
        .with_columns(
            slice_name=pl.col("slice").replace_strict(SLICE_NAMES),
            name=pl.col("system").replace_strict(SYSTEM_NAMES),
            mae_gw=pl.col("mae_mw") / 1000,
        )
    )
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="point", filled=True, size=70))
        .encode(
            x=alt.X("mae_gw:Q", title="MAE (GW; smaller is better)", scale=alt.Scale(zero=True)),
            y=alt.Y("slice_name:N", title=None, sort=list(SLICE_NAMES.values())),
            yOffset=alt.YOffset("name:N", sort=[SYSTEM_NAMES[s] for s in systems]),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(
                    domain=[SYSTEM_NAMES[s] for s in systems],
                    range=[SYSTEM_COLOURS[s] for s in systems],
                ),
                legend=top_legend(symbolType="circle"),
            ),
        )
        .properties(
            width=CONTENT_WIDTH_PX - 230,
            height=40 * len(SLICE_NAMES),
            title=alt.TitleParams(
                text="Error on cold days and on cold, dull days",
                subtitle=[
                    (
                        "Cold: national mean measured temperature below 3 °C. Dull: the day's "
                        "forecast sunshine in the lowest third of winter days."
                    )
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
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    scores = root / "scores"
    for name, title in (
        ("screen", "Screen, interim"),
        ("controls", "Controls, interim"),
        ("final", "Planned contrasts"),
        ("verdict", "Verdict"),
        ("ablation", "Daily temperature ablation"),
        ("validation", "Validation rows (smoke)"),
    ):
        print_json(path=scores / f"{name}.json", title=title)
    print_tables(scores=scores)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        print("\n== Each region's load over ENTSO-E's national load, monthly mean of hours ==")
        print(regional_ratios(settings=settings, sealed=args.sealed))
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    written = []
    losses = losses_chart(settings=settings, root=root)
    if losses is not None:
        losses.save(str(figures / "losses.svg"))
        written.append("losses.svg")
    rows_path = scores / "rows.parquet"
    if rows_path.exists():
        rows = pl.read_parquet(rows_path)
        week = forecast_week_chart(settings=settings, rows=rows)
        if week is not None:
            week.save(str(figures / "forecast_week.svg"))
            written.append("forecast_week.svg")
        error_chart(rows=rows).save(str(figures / "error_by_hour_and_month.svg"))
        written.append("error_by_hour_and_month.svg")
    slices_path = scores / "slices.parquet"
    if slices_path.exists():
        cold_chart(slices=pl.read_parquet(slices_path)).save(str(figures / "cold_dull_days.svg"))
        written.append("cold_dull_days.svg")
    print(f"\nWrote {written} to {figures}.")


if __name__ == "__main__":
    main()
