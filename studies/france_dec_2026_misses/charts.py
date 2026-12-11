"""Draw the page's figures from the tables that `analyse.py` wrote.

Run after `analyse.py`: `uv run python studies/france_dec_2026_misses/charts.py`. Every figure is
saved as an SVG under `docs/studies/assets/france-dec-2026/`. All data are public (RTE's eCO2mix,
Open-Meteo, Copernicus), so the figures name regions and show gigawatts on calendar dates.
"""

from datetime import date, datetime
from pathlib import Path
from typing import Final

import altair as alt
import plotting.ocf_theme as ocf
import polars as pl
from fetch_data import INPUTS_DIR, STUDY_DIR
from studies.charts import CONTENT_WIDTH_PX

ASSETS_DIR: Final[Path] = Path("docs/studies/assets/france-dec-2026")
WIDTH: Final[int] = CONTENT_WIDTH_PX - 120
WINDOW: Final[tuple[datetime, datetime]] = (datetime(2026, 12, 6), datetime(2026, 12, 10))  # noqa: DTZ001 UTC
EVENT_NAMES: Final[dict[date, str]] = {
    date(2026, 12, 7): "Monday 7 December",
    date(2026, 12, 8): "Tuesday 8 December",
}
NORMAL_NAME: Final[str] = "A normal winter day"
ARM_LABELS: Final[dict[str, str]] = {
    "observed": "Observed-like weather",
    "ecmwf_ifs025": "ECMWF IFS forecast",
    "icon_eu": "ICON-EU forecast",
    "meteofrance_arpege_europe": "ARPEGE forecast",
    "ecmwf_ifs025_own": "ECMWF IFS (self-trained)",
    "icon_eu_own": "ICON-EU (self-trained)",
    "meteofrance_arpege_europe_own": "ARPEGE (self-trained)",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "Observed-like weather": ocf.BLACK_1,
    "ECMWF IFS forecast": ocf.BRAND_ORANGE,
    "ICON-EU forecast": ocf.DATA_BLUE,
    "ARPEGE forecast": ocf.DATA_PURPLE,
}
SETTLED: Final[str] = "Settled output (RTE eCO2mix)"
TOTAL_NAME: Final[str] = "Sum of the three"
EVENT_COLOURS: Final[dict[str, str]] = {
    NORMAL_NAME: "#B0B0B0",
    "Monday 7 December": ocf.BRAND_ORANGE,
    "Tuesday 8 December": ocf.DATA_BLUE,
}
EVENT_SHAPES: Final[dict[str, str]] = {
    NORMAL_NAME: "circle",
    "Monday 7 December": "diamond",
    "Tuesday 8 December": "square",
}
TEXT_LINE: Final[int] = 105
"""Characters that fit one line of a figure's title or subtitle at the plot's width."""


def _scale(*, colours: dict[str, str]) -> alt.Scale:
    return alt.Scale(domain=list(colours), range=list(colours.values()))


def _wrap(*, text: str) -> list[str]:
    import textwrap

    return textwrap.wrap(text, TEXT_LINE)


def _save(*, chart: alt.TopLevelMixin, name: str) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    configured = chart.configure_view(strokeWidth=0).configure_axis(  # ty: ignore[missing-attribute]
        labelFontSize=11, titleFontSize=12
    )
    configured.save(ASSETS_DIR / f"{name}.svg")
    print("saved", name, flush=True)


def _title(*, title: str, subtitle: str) -> alt.TitleParams:
    return alt.TitleParams(
        _wrap(text=title),
        subtitle=_wrap(text=subtitle),
        anchor="start",
        fontSize=14,
        subtitleFontSize=11,
        subtitleColor="#444444",
    )


def _event_bands() -> alt.Chart:
    frame = pl.DataFrame(
        {
            "start": [datetime(2026, 12, 7), datetime(2026, 12, 8)],  # noqa: DTZ001 UTC
            "end": [datetime(2026, 12, 8), datetime(2026, 12, 9)],  # noqa: DTZ001 UTC
            "label": ["Event days (7 and 8 December)"] * 2,
        }
    )
    return (
        alt.Chart(frame)
        .mark_rect(opacity=0.45)
        .encode(  # ty: ignore[missing-attribute]
            x="start:T",
            x2="end:T",
            color=alt.Color(
                "label:N",
                scale=alt.Scale(domain=["Event days (7 and 8 December)"], range=["#E6E6E6"]),
                legend=alt.Legend(
                    title=None, symbolType="square", orient="top", symbolOpacity=0.8, labelLimit=400
                ),
            ),
        )
    )


def _time_axis(*, title: str) -> alt.Axis:
    return alt.Axis(format="%a %-d %b", tickCount=8, title=title)


def _datum_rule(*, orient: str = "x") -> alt.Chart:
    """A black rule at zero that takes its data from the enclosing facet."""
    rule = alt.Chart().mark_rule(color="black", strokeWidth=1)
    return rule.encode(x=alt.datum(0)) if orient == "x" else rule.encode(y=alt.datum(0))  # ty: ignore[missing-attribute]


def _zero_rule(*, orient: str = "y") -> alt.Chart:
    rule = alt.Chart(pl.DataFrame({"v": [0.0]})).mark_rule(color="black", strokeWidth=1)
    return rule.encode(y="v:Q") if orient == "y" else rule.encode(x="v:Q")  # ty: ignore[missing-attribute]


def _line_chart(
    *,
    frame: pl.DataFrame,
    colours: dict[str, str],
    y_title: str,
    dashed: tuple[str, ...],
    height: int,
) -> alt.LayerChart:
    base = alt.Chart(frame).encode(
        x=alt.X("time:T", axis=_time_axis(title="Time (UTC)")),
        y=alt.Y("value:Q", title=y_title),
        color=alt.Color(
            "series:N",
            scale=_scale(colours=colours),
            legend=alt.Legend(
                title=None, orient="top", symbolStrokeWidth=3, columns=2, labelLimit=400
            ),
        ),
        strokeDash=alt.StrokeDash(
            "series:N",
            scale=alt.Scale(
                domain=list(colours),
                range=[[6, 4] if name in dashed else [1, 0] for name in colours],
            ),
            legend=None,
        ),
    )
    return (
        alt.layer(_event_bands(), base.mark_line(strokeWidth=2))  # ty: ignore[invalid-argument-type]
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(width=WIDTH, height=height)  # ty: ignore[missing-attribute]
    )


def figure_demand_series(*, demand: pl.DataFrame) -> None:
    """Settled demand against RTE's forecasts, and the day-ahead error below."""
    window = demand.filter((pl.col("time") >= WINDOW[0]) & (pl.col("time") < WINDOW[1]))
    long = pl.concat(
        [
            window.select(
                "time", pl.lit("Settled demand").alias("series"), pl.col("demand_gw").alias("value")
            ),
            window.select(
                "time",
                pl.lit("RTE day-ahead forecast").alias("series"),
                pl.col("j1_gw").alias("value"),
            ),
            window.select(
                "time",
                pl.lit("RTE same-day forecast").alias("series"),
                pl.col("j_gw").alias("value"),
            ),
        ]
    ).drop_nulls()
    colours = {
        "Settled demand": ocf.BLACK_1,
        "RTE day-ahead forecast": ocf.BRAND_ORANGE,
        "RTE same-day forecast": ocf.DATA_BLUE,
    }
    top = _line_chart(
        frame=long,
        colours=colours,  # ty: ignore[invalid-argument-type]
        y_title="National demand (GW)",
        dashed=("RTE same-day forecast",),
        height=220,
    ).properties(
        title=_title(
            title="Demand ran far above RTE's day-ahead forecast on Monday afternoon",
            subtitle="French national electricity demand, hourly mean, gigawatts (GW), 6 to 9"
            " December 2026. "
            "Dashed blue line: RTE's forecast made on the day, which stayed close to demand.",
        )
    )
    error = window.select(
        "time",
        pl.lit("Demand minus day-ahead forecast").alias("series"),
        pl.col("error_j1_gw").alias("value"),
    )
    bottom = (
        alt.layer(
            _event_bands(),
            alt.Chart(error)
            .mark_area(opacity=0.7)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("time:T", axis=_time_axis(title="Time (UTC)")),
                y=alt.Y("value:Q", title="Demand above forecast (GW)"),
                color=alt.Color(
                    "series:N",
                    scale=_scale(colours={"Demand minus day-ahead forecast": ocf.BRAND_ORANGE}),
                    legend=alt.Legend(title=None, orient="top", symbolType="square"),
                ),
            ),
            _zero_rule(),
        )
        .resolve_scale(color="independent")
        .properties(width=WIDTH, height=130)  # ty: ignore[missing-attribute]
    )
    _save(chart=alt.vconcat(top, bottom), name="fig-demand-series")


def figure_series_by_kind(
    *, national: pl.DataFrame, kind: str, name: str, title: str, subtitle: str, y_title: str
) -> None:
    """Settled output against the output each weather input implies, 6 to 9 December."""
    final = national.filter(
        (pl.col("stage") == "final")
        & (pl.col("kind") == kind)
        & (pl.col("time") >= WINDOW[0])
        & (pl.col("time") < WINDOW[1])
        & pl.col("arm").is_in(
            list(
                ARM_COLOURS.keys()
                and ["observed", "ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe"]
            )
        )
    )
    arms = [
        arm
        for arm in ("observed", "ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe")
        if arm in final["arm"].unique().to_list()
    ]
    settled = final.filter(pl.col("arm") == "observed").select(
        "time", pl.lit(SETTLED).alias("series"), pl.col("settled_gw").alias("value")
    )
    implied = final.select(
        "time",
        pl.col("arm").replace_strict(ARM_LABELS).alias("series"),
        pl.col("pred_gw").alias("value"),
    )
    colours = {SETTLED: ocf.DATA_GREEN} | {ARM_LABELS[a]: ARM_COLOURS[ARM_LABELS[a]] for a in arms}
    chart = _line_chart(
        frame=pl.concat([settled, implied]),
        colours=colours,
        y_title=y_title,
        dashed=tuple(ARM_LABELS[a] for a in arms if a != "observed"),
        height=250,
    ).properties(title=_title(title=title, subtitle=subtitle))
    _save(chart=chart, name=name)


def figure_radiation(*, weather: pl.DataFrame, actuals: pl.DataFrame) -> None:
    """Solar-capacity-weighted mean radiation across regions, by source."""
    capacity = (
        actuals.filter(pl.col("kind") == "solar")
        .group_by("region", "time")
        .agg(pl.col("capacity").first())
    )
    sources = {
        "satellite_lsa_saf": "Satellite: LSA SAF",
        "satellite_sarah3": "Satellite: SARAH-3",
        "cams": "Satellite: CAMS",
        "analysis": "ECMWF IFS, freshest run",
        "ecmwf_ifs025": "ECMWF IFS day-ahead",
        "icon_eu": "ICON-EU day-ahead",
        "meteofrance_arpege_europe": "ARPEGE day-ahead",
    }
    cams_path = INPUTS_DIR / "cams_hourly.parquet"
    if cams_path.exists():
        cams = (
            pl.read_parquet(cams_path)
            .rename({"ghi_w_m2": "shortwave_radiation"})
            .with_columns(source=pl.lit("cams"))
        )
        weather = pl.concat(
            [
                weather.select("source", "region", "time", "shortwave_radiation"),
                cams.select("source", "region", "time", "shortwave_radiation"),
            ]
        )
    frame = (
        weather.filter(
            pl.col("source").is_in(list(sources))
            & (pl.col("time") >= WINDOW[0])
            & (pl.col("time") < WINDOW[1])
        )
        .join(capacity, on=["region", "time"], how="inner")
        .drop_nulls("shortwave_radiation")
        .group_by("source", "time")
        .agg(
            (
                (pl.col("shortwave_radiation") * pl.col("capacity")).sum()
                / pl.col("capacity").sum()
            ).alias("value")
        )
        .with_columns(
            series=pl.col("source").replace_strict(sources),
            time=pl.col("time") - pl.duration(hours=1),
        )
        .filter((pl.col("time") >= WINDOW[0]) & (pl.col("time") < WINDOW[1]))
    )
    colours = {
        "Satellite: LSA SAF": ocf.BLACK_1,
        "Satellite: SARAH-3": ocf.DATA_GREEN,
        "Satellite: CAMS": "#7A7A7A",
        "ECMWF IFS, freshest run": ocf.DATA_SKY,
        "ECMWF IFS day-ahead": ocf.BRAND_ORANGE,
        "ICON-EU day-ahead": ocf.DATA_BLUE,
        "ARPEGE day-ahead": ocf.DATA_PURPLE,
    }
    colours = {k: v for k, v in colours.items() if k in frame["series"].unique().to_list()}
    chart = _line_chart(
        frame=frame,
        colours=colours,
        y_title="Shortwave radiation (W/m²)",
        dashed=("ECMWF IFS day-ahead", "ICON-EU day-ahead", "ARPEGE day-ahead"),
        height=260,
    ).properties(
        title=_title(
            title="Three satellite products saw less sunshine on Monday than the ECMWF and ARPEGE"
            " day-ahead forecasts",
            subtitle="Sunshine reaching the ground (W/m², hourly mean), averaged over 12 French"
            " regions weighted by "
            "each region's solar capacity, 6 to 9 December 2026. Solid: satellite or freshest"
            " run. Dashed: made one day ahead. Each hour is labelled by its start.",
        )
    )
    _save(chart=chart, name="fig-radiation")


def _strip_panel(
    *, normal: pl.DataFrame, events: pl.DataFrame, order: list[str], x_title: str, heading: str
) -> alt.LayerChart:
    """One row per series: grey dots for normal days, a marker for each event day."""
    combined = pl.concat(
        [
            normal.select("row", "value", pl.lit(NORMAL_NAME).alias("what")),
            events.select("row", "value", "what"),
        ]
    )
    points = (
        alt.Chart(combined)
        .mark_point(filled=True, opacity=0.85)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X("value:Q", title=x_title),
            color=alt.Color(
                "what:N",
                scale=_scale(colours=EVENT_COLOURS),
                legend=alt.Legend(title=None, orient="top", columns=3),
            ),
            shape=alt.Shape(
                "what:N",
                scale=alt.Scale(domain=list(EVENT_SHAPES), range=list(EVENT_SHAPES.values())),
                legend=None,
            ),
            size=alt.condition(alt.datum.what == NORMAL_NAME, alt.value(22), alt.value(170)),
            order=alt.condition(alt.datum.what == NORMAL_NAME, alt.value(0), alt.value(1)),
        )
        .properties(
            width=WIDTH,
            height=34 * len(order),
            title=alt.TitleParams(heading, anchor="start", fontSize=12),
        )
    )
    return alt.layer(points, _zero_rule(orient="x"))  # ty: ignore[invalid-explicit-return]


def _events_with_names(*, frame: pl.DataFrame, value: str, row: pl.Expr) -> pl.DataFrame:
    return frame.with_columns(
        row=row,
        value=pl.col(value),
        what=pl.col("date").replace_strict(EVENT_NAMES),
    )


def _headline_frames(
    *,
    demand_normal: pl.DataFrame,
    demand_events: pl.DataFrame,
    solar_wind_normal: pl.DataFrame,
    events: pl.DataFrame,
) -> dict[str, tuple[pl.DataFrame, pl.DataFrame, list[str]]]:
    panels: dict[str, tuple[pl.DataFrame, pl.DataFrame, list[str]]] = {}
    panels["demand"] = (
        demand_normal.select(
            pl.lit("RTE day-ahead forecast").alias("row"), pl.col("midday_mean").alias("value")
        ),
        demand_events.select(
            pl.lit("RTE day-ahead forecast").alias("row"),
            pl.col("midday_mean").alias("value"),
            pl.col("date").replace_strict(EVENT_NAMES).alias("what"),
        ),
        ["RTE day-ahead forecast"],
    )
    for kind, metric in (("solar", "midday_mean"), ("wind", "day_mean")):
        arms = ["ecmwf_ifs025", "icon_eu"] + (
            ["meteofrance_arpege_europe"] if kind == "solar" else []
        )
        normal = solar_wind_normal.filter(
            (pl.col("kind") == kind) & pl.col("arm").is_in(arms)
        ).select(
            pl.col("arm").replace_strict(ARM_LABELS).alias("row"), pl.col(metric).alias("value")
        )
        ev = events.filter((pl.col("kind") == kind) & pl.col("arm").is_in(arms)).select(
            pl.col("arm").replace_strict(ARM_LABELS).alias("row"),
            pl.col("event_error_gw").alias("value"),
            pl.col("date").replace_strict(EVENT_NAMES).alias("what"),
        )
        panels[kind] = (normal, ev, [ARM_LABELS[a] for a in arms])
    return panels


def figure_headline(*, panels: dict[str, tuple[pl.DataFrame, pl.DataFrame, list[str]]]) -> None:
    """Figure 1: the three errors on the event days against normal winter days."""
    parts = [
        _strip_panel(
            normal=panels["demand"][0],
            events=panels["demand"][1],
            order=panels["demand"][2],
            x_title="Settled demand minus RTE's day-ahead forecast (GW; positive: demand above"
            " forecast)",
            heading="Demand: RTE's own day-ahead forecast, mean error over hours starting 10:00"
            " to 14:00 UTC",
        ),
        _strip_panel(
            normal=panels["solar"][0],
            events=panels["solar"][1],
            order=panels["solar"][2],
            x_title="Solar output implied by the forecast minus settled (GW; positive: forecast"
            " too high)",
            heading="Solar: our reconstruction from each weather model's day-ahead forecast, same"
            " hours",
        ),
        _strip_panel(
            normal=panels["wind"][0],
            events=panels["wind"][1],
            order=panels["wind"][2],
            x_title="Wind output implied by the forecast minus settled (GW; positive: forecast"
            " too high)",
            heading="Wind: our reconstruction from each weather model's day-ahead forecast, mean"
            " error over the whole day",
        ),
    ]
    chart = alt.vconcat(*parts, spacing=18).properties(
        title=_title(
            title="RTE's day-ahead demand forecast missed by more on both event days than on any"
            " weekday since September",
            subtitle="Each grey dot is one ordinary day: a weekday from 1 September to 4 December"
            " 2026 (demand), or a day from "
            "November to February held out of fitting (solar and wind). Coloured markers are the"
            " two event days. National totals.",
        )
    )
    _save(chart=chart, name="fig-headline")


def figure_demand_history(*, daily: pl.DataFrame) -> None:
    """Daily midday demand error across three winters, with Mondays and the event days marked."""
    frame = daily.with_columns(
        what=pl.when(pl.col("date") == date(2026, 12, 7))
        .then(pl.lit("Monday 7 December"))
        .when(pl.col("date") == date(2026, 12, 8))
        .then(pl.lit("Tuesday 8 December"))
        .otherwise(pl.lit(NORMAL_NAME)),
        date_time=pl.col("date").cast(pl.Datetime),
    )
    chart = (
        alt.Chart(frame)
        .mark_point(filled=True, opacity=0.8)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "date_time:T",
                axis=alt.Axis(format="%b %Y", title="Day (weekdays only)", tickCount=10),
            ),
            y=alt.Y("midday_mean:Q", title="Demand above RTE's day-ahead forecast (GW)"),
            color=alt.Color(
                "what:N",
                scale=_scale(colours=EVENT_COLOURS),
                legend=alt.Legend(title=None, orient="top", columns=3),
            ),
            shape=alt.Shape(
                "what:N",
                scale=alt.Scale(domain=list(EVENT_SHAPES), range=list(EVENT_SHAPES.values())),
                legend=None,
            ),
            size=alt.condition(alt.datum.what == NORMAL_NAME, alt.value(18), alt.value(150)),
        )
        .properties(
            width=WIDTH,
            height=230,
            title=_title(
                title="Monday 7 December was the largest day-ahead demand miss of any winter"
                " weekday since January 2024",
                subtitle="Each dot is one weekday, January 2024 to December 2026 (public holidays"
                " included): mean over hours starting "
                "10:00 to 14:00 UTC of settled demand minus RTE's day-ahead forecast, national."
                " The error steps down by about 2 GW when RTE's data source changes.",
            ),
        )
    )
    source_change = (
        alt.Chart(
            pl.DataFrame(
                {
                    "x": [datetime(2026, 9, 1)],  # noqa: DTZ001 UTC
                    "label": ["RTE's data source changes (1 September 2026)"],
                }
            )
        )
        .mark_rule(strokeDash=[5, 4], color="black")
        .encode(  # ty: ignore[missing-attribute]
            x="x:T",
            strokeDash=alt.StrokeDash(
                "label:N",
                scale=alt.Scale(
                    domain=["RTE's data source changes (1 September 2026)"], range=[[5, 4]]
                ),
                legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=2, labelLimit=400),
            ),
        )
    )
    _save(
        chart=alt.layer(chart, source_change, _zero_rule()).resolve_scale(strokeDash="independent"),  # ty: ignore[invalid-argument-type]
        name="fig-demand-history",
    )


def figure_tempo(*, tempo: pl.DataFrame) -> None:
    """Midday demand error by Tempo colour, with the event days marked."""
    labels = {"Bleu": "Blue Tempo days", "Blanc": "White Tempo days", "Rouge": "Red Tempo days"}
    frame = tempo.filter(pl.col("date") < date(2026, 12, 7)).with_columns(
        row=pl.col("colour").replace_strict(labels), value=pl.col("midday_error_gw")
    )
    events = tempo.filter(pl.col("date").is_in(list(EVENT_NAMES))).with_columns(
        row=pl.lit("Red Tempo days"),
        value=pl.col("midday_error_gw"),
        what=pl.col("date").replace_strict(EVENT_NAMES),
    )
    panel = _strip_panel(
        normal=frame.select("row", "value"),
        events=events.select("row", "value", "what"),
        order=list(labels.values()),
        x_title="Settled demand minus RTE's day-ahead forecast (GW; positive: demand above"
        " forecast)",
        heading="Mean error 10:00 to 14:00 UTC on winter working days (November to March)",
    ).properties(
        title=_title(
            title="Red Tempo days do not usually push demand above RTE's day-ahead forecast",
            subtitle="Tempo is EDF's tariff with a blue, white, or red colour for each day; red"
            " days carry the highest price. "
            "Each grey dot is one working day from November 2023 to December 2026.",
        )
    )
    _save(chart=panel, name="fig-tempo")


def figure_skill(*, skill: pl.DataFrame) -> None:
    """Out-of-fold mean absolute error of each weather input, by kind."""
    frame = skill.with_columns(
        arm_label=pl.col("arm").replace_strict(ARM_LABELS),
        what=pl.col("kind").replace_strict({"solar": "Solar", "wind": "Wind"}),
    )
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("arm_label:N", title=None, sort=list(ARM_LABELS.values())),
            x=alt.X(
                "mae_gw:Q",
                title="Mean absolute error of the national hourly output (GW; smaller is better)",
            ),
            color=alt.Color(
                "what:N",
                scale=_scale(colours={"Solar": ocf.BRAND_ORANGE, "Wind": ocf.DATA_BLUE}),
                legend=alt.Legend(title=None, orient="top", symbolType="square"),
            ),
            row=alt.Row(
                "what:N",
                title=None,
                header=alt.Header(labelFontSize=12, labelOrient="top", labelAnchor="start"),
            ),
        )
        .properties(
            width=WIDTH,
            height=120,
            title=_title(
                title="Our weather-to-power models miss national output by 0.5 to 1.2 GW in an"
                " ordinary hour",
                subtitle="Held-out months only (13 months, November 2025 to November 2026). Mean"
                " national solar output was 4.2 GW "
                "and mean wind output 5.9 GW over those hours. Self-trained: fitted on that"
                " forecast's own past day-ahead values.",
            ),
        )
        .resolve_scale(y="independent")
    )
    _save(chart=chart, name="fig-skill")


def figure_oof_weeks(
    *, national: pl.DataFrame, kind: str, name: str, title: str, y_title: str
) -> None:
    """Plot settled output against the model on observed-like weather.

    The chart covers the first week of four held-out months.
    """
    folds = ["2025-11", "2025-12", "2026-01", "2026-02"]
    rows = national.filter(
        (pl.col("stage") == "leave_one_month_out")
        & (pl.col("kind") == kind)
        & (pl.col("arm") == "observed")
        & pl.col("fold").is_in(folds)
    ).filter(pl.col("date").dt.day() <= 7)
    long = pl.concat(
        [
            rows.select(
                "fold", "time", pl.lit(SETTLED).alias("series"), pl.col("settled_gw").alias("value")
            ),
            rows.select(
                "fold",
                "time",
                pl.lit("Our model on observed-like weather").alias("series"),
                pl.col("pred_gw").alias("value"),
            ),
        ]
    ).with_columns(
        day=(
            pl.col("time").dt.day().cast(pl.Float64)
            - 1.0
            + pl.col("time").dt.hour().cast(pl.Float64) / 24.0
        )
    )
    colours = {SETTLED: ocf.DATA_GREEN, "Our model on observed-like weather": ocf.BRAND_ORANGE}
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=1.8)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "day:Q",
                title="Days since the start of the month (days 0 to 7)",
                scale=alt.Scale(domain=[0, 7]),
                axis=alt.Axis(values=list(range(8))),
            ),
            y=alt.Y("value:Q", title=y_title),
            color=alt.Color(
                "series:N",
                scale=_scale(colours=colours),  # ty: ignore[invalid-argument-type]
                legend=alt.Legend(title=None, orient="top"),
            ),
            row=alt.Row(
                "fold:N",
                title=None,
                header=alt.Header(
                    labelFontSize=12,
                    labelOrient="top",
                    labelAnchor="start",
                    labelExpr="'First week of ' + datum.value",
                ),
            ),
        )
        .properties(
            width=WIDTH,
            height=110,
            title=_title(
                title=title,
                subtitle="Out of fold: each month was held out of the fitting. The weeks are the"
                " first seven days of each of four "
                "winter months, fixed by the calendar and not chosen by how they look. National,"
                " summed over 12 regions.",
            ),
        )
    )
    _save(chart=chart, name=name)


def figure_share(*, split: pl.DataFrame) -> None:
    """The weather forecast's share of the midday error, with the normal range."""
    frame = split.with_columns(
        row=pl.col("arm").replace_strict(ARM_LABELS),
        what=pl.col("date").replace_strict(EVENT_NAMES),
        kind_label=pl.col("kind").replace_strict({"solar": "Solar", "wind": "Wind"}),
        low=pl.col("normal_mean_share_gw") - 2 * pl.col("normal_sd_share_gw"),
        high=pl.col("normal_mean_share_gw") + 2 * pl.col("normal_sd_share_gw"),
    )
    order = [ARM_LABELS[a] for a in ARM_LABELS if a != "observed"]
    band = (
        alt.Chart()
        .mark_bar(height=16, opacity=0.45)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X(
                "low:Q",
                title="Weather forecast's share of the midday error (GW; positive: forecast too"
                " high)",
            ),
            x2="high:Q",
            color=alt.Color(
                "band_label:N",
                scale=alt.Scale(
                    domain=["Normal range: mean plus or minus 2 standard deviations"],
                    range=["#BDBDBD"],
                ),
                legend=alt.Legend(title=None, orient="top", symbolType="square", labelLimit=400),
            ),
        )
        .transform_calculate(band_label="'Normal range: mean plus or minus 2 standard deviations'")
    )
    points = (
        alt.Chart()
        .mark_point(filled=True, size=130)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("row:N", sort=order),
            x="weather_forecast_share_gw:Q",
            color=alt.Color(
                "what:N",
                scale=_scale(colours={k: v for k, v in EVENT_COLOURS.items() if k != NORMAL_NAME}),
                legend=alt.Legend(title=None, orient="top", columns=2),
            ),
            shape=alt.Shape(
                "what:N",
                scale=alt.Scale(
                    domain=["Monday 7 December", "Tuesday 8 December"], range=["diamond", "square"]
                ),
                legend=None,
            ),
        )
    )
    chart = (
        alt.layer(band, points, _datum_rule())
        .resolve_scale(color="independent")
        .properties(width=WIDTH, height=36 * len(order))  # ty: ignore[missing-attribute]
        .facet(
            row=alt.Row(
                "kind_label:N",
                title=None,
                header=alt.Header(labelFontSize=12, labelOrient="top", labelAnchor="start"),
            ),
            data=frame,
        )
        .resolve_scale(y="independent")
        .properties(
            title=_title(
                title="The ECMWF and ARPEGE day-ahead forecasts were too sunny on Monday by 2.8"
                " and 3.2 GW, outside their normal range",
                subtitle="Share of the midday error (10:00 to 14:00 UTC mean, national) that"
                " comes from the weather forecast: our model's "
                "output on the forecast weather minus its output on observed-like weather. Grey"
                " bar: mean plus or minus 2 standard deviations of the daily shares on normal Nov"
                " to Feb days.",
            )
        )
    )
    _save(chart=chart, name="fig-share")


def figure_regional(*, regional: pl.DataFrame) -> None:
    """Midday solar error on Monday by region, for the three day-ahead forecasts."""
    frame = regional.filter(
        (pl.col("date") == date(2026, 12, 7))
        & pl.col("arm").is_in(["ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe"])
    ).with_columns(
        series=pl.col("arm").replace_strict(ARM_LABELS), error_gw=pl.col("weather_share_gw")
    )
    order = (
        frame.group_by("region_name")
        .agg(pl.col("settled_gw").first())
        .sort("settled_gw", descending=True)["region_name"]
        .to_list()
    )
    colours = {k: v for k, v in ARM_COLOURS.items() if k != "Observed-like weather"}
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("region_name:N", sort=order, title=None),
            x=alt.X(
                "error_gw:Q",
                title="Weather forecast's share of the solar error (GW; positive: forecast too"
                " sunny)",
            ),
            yOffset="series:N",
            color=alt.Color(
                "series:N",
                scale=_scale(colours=colours),
                legend=alt.Legend(title=None, orient="top", columns=3),
            ),
        )
        .properties(
            width=WIDTH,
            height=330,
            title=_title(
                title="The ECMWF and ARPEGE solar overshoot on Monday was spread across the west,"
                " centre, and south-west",
                subtitle="Weather forecast's share of the error (our model on the forecast minus"
                " our model on observed-like weather), mean over hours starting 10:00 to 14:00"
                " UTC on Monday 7 December 2026, by region. Regions are sorted by settled solar"
                " output, largest first.",
            ),
        )
    )
    _save(chart=alt.layer(chart, _zero_rule(orient="x")), name="fig-regional")


def figure_regression(*, days: pl.DataFrame, events: pl.DataFrame) -> None:
    """Demand error against the day-ahead temperature error, one dot per working day."""
    frame = days.select(
        "date", "temp_error_c", "demand_error_gw", pl.lit(NORMAL_NAME).alias("what")
    )
    ev = events.select(
        "date",
        "temp_error_c",
        "demand_error_gw",
        pl.col("date").replace_strict(EVENT_NAMES).alias("what"),
    )
    combined = pl.concat([frame, ev])
    base = alt.Chart(combined).encode(
        x=alt.X(
            "temp_error_c:Q",
            title="Day-ahead temperature forecast minus observed-like temperature (°C; positive:"
            " forecast too warm)",
        ),
        y=alt.Y("demand_error_gw:Q", title="Demand above RTE's day-ahead forecast (GW)"),
    )
    points = base.mark_point(filled=True, opacity=0.8).encode(  # ty: ignore[missing-attribute]
        color=alt.Color(
            "what:N",
            scale=_scale(colours=EVENT_COLOURS),
            legend=alt.Legend(title=None, orient="top", columns=3),
        ),
        shape=alt.Shape(
            "what:N",
            scale=alt.Scale(domain=list(EVENT_SHAPES), range=list(EVENT_SHAPES.values())),
            legend=None,
        ),
        size=alt.condition(alt.datum.what == NORMAL_NAME, alt.value(22), alt.value(170)),
    )
    line = (
        base.transform_filter(alt.datum.what == NORMAL_NAME)
        .transform_regression("temp_error_c", "demand_error_gw")
        .mark_line(color="black")
        .encode(  # ty: ignore[missing-attribute]
            strokeDash=alt.StrokeDash(
                "fit:N",
                scale=alt.Scale(
                    domain=["One-variable least-squares fit to the grey dots"], range=[[5, 4]]
                ),
                legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=2, labelLimit=400),
            )
        )
        .transform_calculate(fit="'One-variable least-squares fit to the grey dots'")
    )
    fit_note = (
        alt.Chart(
            pl.DataFrame(
                {"label": ["Dashed line: least-squares fit to the normal days"], "x": [0.0]}
            )
        )
        .mark_line(color="black", strokeDash=[5, 4])
        .encode(  # ty: ignore[missing-attribute]
            x="x:Q",
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    domain=["Dashed line: least-squares fit to the normal days"], range=["black"]
                ),
                legend=alt.Legend(title=None, orient="top", symbolDash=[5, 4]),
            ),
        )
    )
    chart = alt.layer(points, line).properties(
        width=WIDTH,
        height=260,
        title=_title(
            title="A temperature miss explains well under half of Monday's 5.4 GW demand miss",
            subtitle="One dot per weekday, November to February and 1 to 6 December 2026."
            " Temperature error: mean of three weather "
            "models' day-ahead forecasts minus the freshest ECMWF IFS run, weighted by regional"
            " demand. Positive: the forecast was too warm, so the day was colder than forecast."
            " Monday's error lies beyond every grey dot.",
        ),
    )
    _ = fit_note
    _save(chart=chart, name="fig-regression")


def figure_stacked(*, stacked: pl.DataFrame) -> None:
    """Hour-by-hour stack of the three errors for the two event days, for two weather models."""
    arms = {"ecmwf_ifs025": "ECMWF IFS day-ahead forecast", "icon_eu": "ICON-EU day-ahead forecast"}
    frame = stacked.filter(pl.col("arm").is_in(list(arms))).with_columns(
        panel=pl.col("arm").replace_strict(arms)
    )
    parts = {
        "Demand above RTE's forecast": "demand_gw",
        "Solar forecast too high": "solar_gw",
        "Wind forecast too high": "wind_gw",
        TOTAL_NAME: "total_gw",
    }
    long = pl.concat(
        [
            frame.select("panel", "time", pl.lit(name).alias("part"), pl.col(column).alias("gw"))
            for name, column in parts.items()
        ]
    )
    colours = {
        "Demand above RTE's forecast": ocf.DATA_BLUE,
        "Solar forecast too high": ocf.BRAND_ORANGE,
        "Wind forecast too high": ocf.DATA_GREEN,
    }
    bars = (
        alt.Chart()
        .transform_filter(alt.datum.part != TOTAL_NAME)
        .mark_bar()
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("time:T", axis=alt.Axis(format="%a %H:%M", tickCount=8, title="Time (UTC)")),
            y=alt.Y("gw:Q", title="Shortfall against the day-ahead plan (GW)"),
            color=alt.Color(
                "part:N",
                scale=_scale(colours=colours),  # ty: ignore[invalid-argument-type]
                legend=alt.Legend(
                    title=None, orient="top", columns=2, symbolType="square", labelLimit=300
                ),
            ),
        )
    )
    totals = (
        alt.Chart()
        .transform_filter(alt.datum.part == TOTAL_NAME)
        .mark_line(color="black", strokeWidth=1.5)
        .encode(  # ty: ignore[missing-attribute]
            x="time:T",
            y="gw:Q",
            strokeDash=alt.StrokeDash(
                "part:N",
                scale=alt.Scale(domain=[TOTAL_NAME], range=[[1, 0]]),
                legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=2, labelLimit=300),
            ),
        )
    )
    chart = (
        alt.layer(bars, totals, _datum_rule(orient="y"))
        .properties(width=WIDTH, height=190)
        .facet(
            row=alt.Row(
                "panel:N",
                title=None,
                header=alt.Header(labelFontSize=12, labelOrient="top", labelAnchor="start"),
            ),
            data=long,
        )
        .properties(
            title=_title(
                title="With the ECMWF forecast, the three shortfalls peak at about 9.8 GW in the"
                " hour starting 13:00 UTC on Monday",
                subtitle="Hourly national shortfalls against the day-ahead plan, 7 and 8 December"
                " 2026. Demand: settled minus RTE's day-ahead "
                "forecast. Solar and wind: output implied by the weather model's day-ahead"
                " forecast minus settled. Positive bars all mean less supply than planned.",
            )
        )
    )
    _save(chart=chart, name="fig-stacked")


RTE_ROWS: Final[dict[str, tuple[str, bool]]] = {
    "Demand, day-ahead": ("demand_error_da_gw_midday", True),
    "Solar, day-ahead": ("solar_error_da_gw_midday", False),
    "Solar, intraday": ("solar_error_id_gw_midday", False),
    "Wind, day-ahead": ("wind_error_da_gw_day_mean", False),
    "Wind, intraday": ("wind_error_id_gw_day_mean", False),
}
"""Each row of the RTE figure: the daily column, and whether normal days are weekdays only."""


def figure_rte_headline(*, daily: pl.DataFrame) -> None:
    """Figure 1: RTE's own forecast errors on the event days against normal winter days."""
    normal_parts = []
    event_parts = []
    for row, (column, weekday_only) in RTE_ROWS.items():
        flag = "normal_weekday" if weekday_only else "normal_day"
        normal_parts.append(
            daily.filter(pl.col(flag)).select(
                pl.lit(row).alias("row"), pl.col(column).alias("value")
            )
        )
        event_parts.append(
            daily.filter(pl.col("date").is_in(list(EVENT_NAMES))).select(
                pl.lit(row).alias("row"),
                pl.col(column).alias("value"),
                pl.col("date").replace_strict(EVENT_NAMES).alias("what"),
            )
        )
    top = _strip_panel(
        normal=pl.concat(normal_parts).drop_nulls(),
        events=pl.concat(event_parts),
        order=list(RTE_ROWS),
        x_title="Shortfall against RTE's forecast (GW; positive: less supply or more demand than"
        " forecast)",
        heading="Mean shortfall: demand and solar over hours starting 10:00 to 14:00 UTC, wind"
        " over the whole day",
    )
    total_normal = daily.filter(pl.col("normal_weekday")).select(
        pl.lit("Sum of the three, day-ahead").alias("row"), pl.col("total_da_gw_max").alias("value")
    )
    total_events = daily.filter(pl.col("date").is_in(list(EVENT_NAMES))).select(
        pl.lit("Sum of the three, day-ahead").alias("row"),
        pl.col("total_da_gw_max").alias("value"),
        pl.col("date").replace_strict(EVENT_NAMES).alias("what"),
    )
    bottom = _strip_panel(
        normal=total_normal.drop_nulls(),
        events=total_events,
        order=["Sum of the three, day-ahead"],
        x_title="Largest hourly shortfall of the day (GW)",
        heading="Worst hour of the day: demand, solar, and wind shortfalls added together",
    )
    chart = alt.vconcat(top, bottom, spacing=18).properties(
        title=_title(
            title="On Monday 7 December, RTE's day-ahead demand and solar forecasts both missed"
            " by more than on any normal winter day in 2026",
            subtitle="France, RTE's own forecasts as published on the ENTSO-E Transparency"
            " Platform. Each grey dot is one normal day: "
            "January, February, November, and 1 to 6 December 2026 (weekdays only for demand and"
            " for the sum). Coloured markers are the two event days.",
        )
    )
    _save(chart=chart, name="fig-rte-headline")


def figure_rte_series(*, hourly: pl.DataFrame) -> None:
    """RTE's day-ahead and intraday forecasts against actual output and demand, 6 to 9 December."""
    window = hourly.filter((pl.col("time") >= WINDOW[0]) & (pl.col("time") < WINDOW[1]))
    panels = []
    for kind, label, columns in (
        (
            "demand",
            "National demand (GW)",
            {"Actual": "demand_actual_gw", "RTE day-ahead forecast": "demand_da_gw"},
        ),
        (
            "solar",
            "Solar output (GW)",
            {
                "Actual": "solar_actual_gw",
                "RTE day-ahead forecast": "solar_da_gw",
                "RTE intraday forecast": "solar_id_gw",
            },
        ),
        (
            "wind",
            "Wind output (GW)",
            {
                "Actual": "wind_actual_gw",
                "RTE day-ahead forecast": "wind_da_gw",
                "RTE intraday forecast": "wind_id_gw",
            },
        ),
    ):
        long = pl.concat(
            [
                window.select("time", pl.lit(name).alias("series"), pl.col(column).alias("value"))
                for name, column in columns.items()
            ]
        ).drop_nulls()
        colours = {
            "Actual": ocf.BLACK_1,
            "RTE day-ahead forecast": ocf.BRAND_ORANGE,
            "RTE intraday forecast": ocf.DATA_BLUE,
        }
        colours = {k: v for k, v in colours.items() if k in columns}
        panels.append(
            _line_chart(
                frame=long,
                colours=colours,  # ty: ignore[invalid-argument-type]
                y_title=label,
                dashed=("RTE day-ahead forecast", "RTE intraday forecast"),
                height=170,
            ).properties(title=alt.TitleParams(f"{kind.capitalize()}", anchor="start", fontSize=12))
        )
    chart = alt.vconcat(*panels, spacing=14).properties(
        title=_title(
            title="RTE's forecasts promised about 10 GW of solar at Monday noon; about 6 GW came,"
            " while demand ran up to 7 GW above forecast",
            subtitle="France, hourly mean, GW, 6 to 9 December 2026, each hour labelled by its"
            " start (UTC). Actual values and RTE's forecasts as "
            "published on the ENTSO-E Transparency Platform. Wind is onshore plus offshore."
            " ENTSO-E publishes no intraday demand forecast for France.",
        )
    )
    _save(chart=chart, name="fig-rte-series")


def main() -> None:
    """Read the tables and draw every figure."""
    national = pl.read_parquet(STUDY_DIR / "national_hourly.parquet")
    demand = pl.read_parquet(STUDY_DIR / "national_demand_hourly.parquet")
    weather = pl.read_parquet(STUDY_DIR / "weather_hourly.parquet")
    actuals = pl.read_parquet(STUDY_DIR / "hourly_actuals.parquet")
    events = pl.read_csv(STUDY_DIR / "table_event_vs_normal.csv", try_parse_dates=True)
    normal_sw = pl.read_parquet(STUDY_DIR / "normal_daily_errors.parquet")
    normal_demand = pl.read_parquet(STUDY_DIR / "realtime_daily_demand_errors.parquet")
    daily_demand = pl.read_parquet(STUDY_DIR / "daily_demand_errors.parquet")
    split = pl.read_csv(STUDY_DIR / "table_split.csv", try_parse_dates=True).filter(
        pl.col("arm").is_in(["ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe"])
    )
    skill = pl.read_csv(STUDY_DIR / "table_skill_by_arm.csv")
    regional = pl.read_parquet(STUDY_DIR / "regional_solar_event.parquet")
    stacked = pl.read_parquet(STUDY_DIR / "stacked_errors.parquet")
    regression_days = pl.read_parquet(STUDY_DIR / "regression_days.parquet")
    tempo = pl.read_parquet(STUDY_DIR / "tempo_daily_errors.parquet")
    events = events.with_columns(pl.col("date").cast(pl.Date))
    split = split.with_columns(pl.col("date").cast(pl.Date))

    demand_events = daily_demand.filter(pl.col("date").is_in(list(EVENT_NAMES)))
    panels = _headline_frames(
        demand_normal=normal_demand,
        demand_events=demand_events,
        solar_wind_normal=normal_sw,
        events=events,
    )
    entsoe_daily = pl.read_parquet(STUDY_DIR / "entsoe_daily.parquet")
    figure_rte_headline(daily=entsoe_daily)
    figure_rte_series(hourly=pl.read_parquet(STUDY_DIR / "entsoe_hourly.parquet"))
    figure_headline(panels=panels)
    figure_demand_series(demand=demand)
    figure_demand_history(
        daily=daily_demand.filter(pl.col("date").dt.weekday() <= 5).filter(pl.col("n_hours") >= 22)
    )
    figure_tempo(tempo=tempo)
    figure_radiation(weather=weather, actuals=actuals)
    figure_series_by_kind(
        national=national,
        kind="solar",
        name="fig-solar-series",
        title="Settled solar output on Monday was far below what the ECMWF and ARPEGE forecasts"
        " implied",
        subtitle="National solar output, 6 to 9 December 2026: settled, and what our model"
        " implies from satellite-based weather and from each weather model's day-ahead forecast.",
        y_title="National solar output (GW)",
    )
    figure_series_by_kind(
        national=national,
        kind="wind",
        name="fig-wind-series",
        title="Wind output was low all week, and every forecast was within about 1 GW of it",
        subtitle="National wind output, 6 to 9 December 2026: settled, and what our model implies"
        " from the freshest weather and from each weather model's day-ahead forecast.",
        y_title="National wind output (GW)",
    )
    figure_skill(skill=skill)
    figure_oof_weeks(
        national=national,
        kind="solar",
        name="fig-oof-solar",
        title="The solar model follows settled output on held-out winter weeks",
        y_title="National solar output (GW)",
    )
    figure_oof_weeks(
        national=national,
        kind="wind",
        name="fig-oof-wind",
        title="The wind model follows settled output on held-out winter weeks",
        y_title="National wind output (GW)",
    )
    figure_share(split=split)
    figure_regional(regional=regional)
    figure_regression(
        days=regression_days,
        events=pl.read_csv(
            STUDY_DIR / "table_regression_events.csv", try_parse_dates=True
        ).with_columns(pl.col("date").cast(pl.Date)),
    )
    figure_stacked(stacked=stacked)


if __name__ == "__main__":
    main()
