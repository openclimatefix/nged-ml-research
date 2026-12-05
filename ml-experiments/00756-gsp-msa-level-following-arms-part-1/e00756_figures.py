# ruff: noqa: E501
"""Experiment 756: the write-up's figures, as optimised SVG files (CPU, stored files only).

Usage: python e00756_figures.py [--winter-origin 2026-01-15] [--summer-origin 2026-06-15]
    [--loss-fold 2026-03] [--out DIR]

Reads `scores/` (verdict, loss tables, stored readings, seam and edge tables, the cleaned readings in
`truth.parquet`), the stored forecasts of every model and seed, the loss histories, the read-outs
(`readouts/attention`, `readouts/follow.parquet`), and `checks/onsets.parquet`. Writes into the
experiment's docs folder (or `--out`; the smoke run writes under its scratch root), each file
optimised with `npx svgo@4 --multipass --precision=1 --final-newline`:

- `headline.svg`: C0 to C3 against arm R and D1 to D3 against M0, both series, with the 0.17 threshold;
- `level_swing.svg`: the monthly mean error of the median at series 28 and each model's oracle gain;
- `forecasts_series_<s>_<season>_<horizon>.svg`: for each series, a winter and a summer origin, the
  day-ahead and the full 14-day forecast, one panel per system with the 60% and 90% bands (the
  stored levels hold q20 to q80 and q05 to q95, not a 50% band) against the readings;
- `level_shifts_series_N_part_K.svg` (four onsets per file, per series): from 14 days before to 21 days after each detected onset, the
  stitched lead-day-1 and lead-day-7 medians of arm R, M0, and the arm with the lowest counted
  contrast;
- `attention_across_series_<s>.svg` and `attention_readout_series_<s>.svg`: the across-day attention
  per head and the read-out weights over the 14 history ages, for M0, M1, and M2;
- `loss_curves.svg`: training and validation loss per pass, per arm and stage, stored pass marked;
- `smoothness.svg` and `smoothness_zoom.svg`: the lead-day seam excess and the window-edge excess per
  system, and the medians around a 12:00 UTC seam;
- `slices.svg`: CRPS of each system in the four level-shift scenarios;
- `tails.svg`: CRPS and mean error of the median in the tails and in cold winter nights;
- `follow_share.svg`: the follow share on the injected bank.

The grid supply points are substations and PV_Live is public, so the charts name the series and
carry calendar dates.
"""

import argparse
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_plots as plots
import e00756_score as score
import e00756_stored as stored
import numpy as np
import polars as pl

LEVEL_COLUMNS: Final[tuple[str, ...]] = ("q05", "q20", "q50", "q80", "q95")
SYSTEMS: Final[tuple[str, ...]] = ("R", *mine.ARMS)
WINTER_ORIGIN: Final[str] = "2026-01-15"
SUMMER_ORIGIN: Final[str] = "2026-06-15"
PANEL_HEIGHT: Final[int] = 92
HORIZONS: Final[dict[str, int]] = {"day_ahead": 1, "14_days": 14}
SHIFT_DAYS_BEFORE: Final[int] = 14
SHIFT_DAYS_AFTER: Final[int] = 21
STITCH_LEADS: Final[tuple[int, ...]] = (1, 7)
MAX_SHIFT_PANELS: Final[int] = 12
SHIFT_PANELS_PER_FIGURE: Final[int] = 4
"""Panels per level-shift figure; 12 panels in one SVG are over 600 KB."""
MIN_SHIFT_PANELS: Final[int] = 6
SEAM_HOURS: Final[int] = 6
START_DATE: Final[date] = date.fromisoformat(f"{mine.FOLDS[0]}-01")
"""The first day of the first fold, the earliest onset a level-shift figure shows."""
END_TIME: Final[datetime] = datetime.fromisoformat(mine.SELECTION_END).replace(tzinfo=UTC)
"""Every plotted window is cut here: valid times at or after the end of the selection months are not drawn."""
CUT_NOTE: Final[str] = f"Windows are cut at {END_TIME.day} {END_TIME:%B %Y}."
SLICE_ORDER: Final[tuple[str, ...]] = ("all", "outside", "inside", "after")
SLICE_LABEL: Final[dict[str, str]] = {
    "all": "All rows",
    "outside": "Outside (outside and at least 7 days after)",
    "inside": "Inside (0 to 14 days after an onset)",
    "after": "7 days after the event (14 to 21 days after)",
}
G_LINE_NOTE: Final[str] = "Dashed rule: -0.17, the smallest gain worth porting (series 28)."


# --- readers -----------------------------------------------------------------------------------


def root() -> Path:
    """Return the data root."""
    return mine.DATA_DIR


def read_verdict() -> dict[str, Any]:
    """Return `scores/verdict.json`."""
    return json.loads((root() / "scores" / "verdict.json").read_text())


def read_truth(*, capacity: dict[int, float]) -> pl.DataFrame:
    """Return the cleaned readings in % of capacity: `time_series_id`, `valid_time`, `reading`."""
    frame = pl.read_parquet(root() / "scores" / "truth.parquet")
    return frame.select("time_series_id", "valid_time", reading=pl.col("observed") * 100).filter(
        pl.col("time_series_id").is_in(list(capacity))
    )


def read_capacity() -> dict[int, float]:
    """Return the effective capacities (MW) the scorer recorded."""
    meta = json.loads((root() / "scores" / "meta.json").read_text())
    return {int(k): float(v) for k, v in meta["capacity_mw"].items()}


def best_arm(*, verdict: dict[str, Any]) -> str:
    """Return the arm (M1 to M3) with the lowest counted contrast point."""
    points = {f"M{k}": float(verdict["counted"][str(k)]["point"]) for k in (1, 2, 3)}
    return min(points, key=lambda arm: points[arm])


def average_forecast(
    *, model: str, month: str, series: int, valid_lo: datetime, valid_hi: datetime
) -> pl.DataFrame:
    """Return a model's seed-averaged quantiles in % of capacity for one fold, series, and valid window.

    Args:
        model: `R` or an arm.
        month: The fold.
        series: The series.
        valid_lo: The first valid time (inclusive).
        valid_hi: The last valid time (exclusive).

    Returns:
        Columns `power_fcst_init_time` (12:00 UTC), `valid_time`, and `LEVEL_COLUMNS`.
    """
    frames = []
    for seed in score.MODEL_SEEDS[model]:
        frame = s753.read_window(path=score.model_path(model=model, month=month, seed=seed))
        frames.append(
            frame.filter(
                pl.col("time_series_id") == series,
                pl.col("valid_time") >= valid_lo,
                pl.col("valid_time") < valid_hi,
            ).select("power_fcst_init_time", "valid_time", *LEVEL_COLUMNS)
        )
    return (
        pl.concat(frames)
        .group_by("power_fcst_init_time", "valid_time")
        .agg(pl.col(*LEVEL_COLUMNS).mean() * 100)
        .sort("power_fcst_init_time", "valid_time")
    )


def lead_day_of(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `lead_day`: 1 for valid times in the first 24 hours after the 12:00 UTC origin, 2 for the next 24, and so on."""
    minutes = (pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes()
    return frame.with_columns(lead_day=((minutes - 1) // 1440 + 1).cast(pl.Int32))


def stitched_medians(*, frame: pl.DataFrame, lead_day: int) -> pl.DataFrame:
    """Return the median of the lead day `lead_day` of every origin, joined end to end in valid time.

    Args:
        frame: Forecasts with `power_fcst_init_time`, `valid_time`, and `q50`.
        lead_day: 1 or 7, for example.

    Returns:
        `valid_time` and `q50`, one row per valid time that some origin forecasts at that lead day.
    """
    return (
        lead_day_of(frame=frame)
        .filter(pl.col("lead_day") == lead_day)
        .select("valid_time", "q50")
        .sort("valid_time")
    )


def months_between(*, lo: datetime, hi: datetime) -> list[str]:
    """Return the fold names (`YYYY-MM`) of the origin months that can forecast valid times in `[lo, hi]`."""
    out = []
    cursor = (lo - timedelta(days=14)).replace(day=1, hour=0, minute=0)
    while cursor <= hi:
        name = cursor.strftime("%Y-%m")
        if name in mine.FOLDS:
            out.append(name)
        cursor = (cursor.replace(day=28) + timedelta(days=5)).replace(day=1)
    return out


def forecast_window(
    *, model: str, series: int, valid_lo: datetime, valid_hi: datetime
) -> pl.DataFrame:
    """Return a model's averaged forecasts for a valid window, over every fold whose origins reach it."""
    valid_hi = min(valid_hi, END_TIME)
    parts = [
        average_forecast(model=model, month=m, series=series, valid_lo=valid_lo, valid_hi=valid_hi)
        for m in months_between(lo=valid_lo, hi=valid_hi)
    ]
    parts = [p for p in parts if p.height]
    if not parts:
        return pl.DataFrame(
            schema={
                "power_fcst_init_time": pl.Datetime("us", "UTC"),
                "valid_time": pl.Datetime("us", "UTC"),
                **dict.fromkeys(LEVEL_COLUMNS, pl.Float64),
            }
        )
    return pl.concat(parts)


def readings_between(
    *, truth: pl.DataFrame, series: int, lo: datetime, hi: datetime
) -> pl.DataFrame:
    """Return the cleaned readings (% of capacity) of one series in a window."""
    return truth.filter(
        pl.col("time_series_id") == series,
        pl.col("valid_time") >= lo,
        pl.col("valid_time") < min(hi, END_TIME),
    ).select("valid_time", "reading")


# --- headline and level swing -------------------------------------------------------------------


def contrast_rows(*, verdict: dict[str, Any]) -> pl.DataFrame:
    """Return every counted and nested contrast of the verdict as rows for the headline chart."""
    rows: list[dict[str, Any]] = []
    for k in range(4):
        rows.append(
            {
                "series": 28,
                "label": f"C{k}: M{k} minus arm R",
                **{n: verdict["counted"][str(k)][n] for n in ("point", "lower", "upper")},
            }
        )
        rows.append(
            {
                "series": 27,
                "label": f"C{k}: M{k} minus arm R",
                **{n: verdict["series_27"][str(k)][n] for n in ("point", "lower", "upper")},
            }
        )
    for series in (28, 27):
        for k in (1, 2, 3):
            body = verdict["nested"].get(f"{series}_{k}_all")
            if body:
                rows.append(
                    {
                        "series": series,
                        "label": f"D{k}: M{k} minus M0",
                        **{n: body[n] for n in ("point", "lower", "upper")},
                    }
                )
    return pl.DataFrame(rows)


def headline_chart(*, verdict: dict[str, Any]) -> alt.TopLevelMixin:
    """Return C0 to C3 and D1 to D3 at both series, with intervals, against zero and the porting threshold."""
    frame = contrast_rows(verdict=verdict)
    order = [f"C{k}: M{k} minus arm R" for k in range(4)] + [
        f"D{k}: M{k} minus M0" for k in (1, 2, 3)
    ]
    panels = []
    for series in (28, 27):
        base = alt.Chart(frame.filter(pl.col("series") == series))  # ty: ignore[unresolved-attribute]
        y = alt.Y("label:N", title=None, sort=order, axis=alt.Axis(labelLimit=0))
        x = alt.X("lower:Q", title="CRPS difference (points of capacity; below 0 is better)")
        layers = [
            base.mark_rule(strokeWidth=3, color=plots.ocf_theme.BRAND_ORANGE, aria=False).encode(  # ty: ignore[unresolved-attribute]
                y=y, x=x, x2="upper:Q"
            ),
            base.mark_point(filled=True, size=70, color=plots.READINGS_COLOUR, aria=False).encode(  # ty: ignore[unresolved-attribute]
                y=y, x="point:Q"
            ),
            alt.Chart(pl.DataFrame({"x": [0.0]}))
            .mark_rule(color=plots.ZERO_RULE, aria=False)
            .encode(x="x:Q"),  # ty: ignore[unresolved-attribute]
        ]
        if series == 28:
            layers.append(
                alt.Chart(pl.DataFrame({"x": [-mine.G]}))
                .mark_rule(color=plots.ZERO_RULE, strokeDash=[4, 3], aria=False)
                .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
            )
        panels.append(
            alt.layer(*layers).properties(
                width=plots.PLOT_WIDTH - 120, height=190, title=plots.SERIES_LABEL[series]
            )
        )
    return alt.vconcat(*panels, spacing=26).properties(
        title=plots.title(
            main="Each arm's CRPS minus arm R's (C0 to C3) and minus M0's (D1 to D3)",
            sub=(
                "Dot: estimate. Orange line: interval from resampling whole months plus seed variance "
                "(98.75% for C, 97.5% for D). Solid rule: no difference. "
                f"{G_LINE_NOTE} Valid times before {END_TIME.date():%d %B %Y}, all leads, 5 seeds against arm R's 10."
            ),
        )
    )


def level_swing_chart(*, oracle: pl.DataFrame, series: int = 28) -> alt.TopLevelMixin:
    """Return each model's monthly mean error of the median, with its oracle gain below."""
    sub = oracle.filter(pl.col("time_series_id") == series).with_columns(
        system=pl.col("model").map_elements(
            lambda m: plots.label_of(model=m), return_dtype=pl.String
        )
    )
    domain = [plots.SYSTEM_LABEL[s] for s in SYSTEMS if plots.SYSTEM_LABEL[s] in set(sub["system"])]
    lines = (
        alt.Chart(sub)  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, strokeWidth=1.4, aria=False)
        .encode(
            x=alt.X("month:N", title="Origin month", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("mean_err_points:Q", title="Mean error of the median (points of capacity)"),
            color=plots.system_colour(domain=domain),
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=plots.ZERO_RULE, aria=False)
        .encode(y="y:Q")
    )  # ty: ignore[unresolved-attribute]
    top = alt.layer(lines, zero).properties(width=plots.PLOT_WIDTH, height=200)
    gains = pl.DataFrame(
        [
            {"system": plots.label_of(model=m), "gain": v["oracle_gain"]}
            for m, v in stored.oracle_by_model(oracle=oracle, series=series).items()
        ]
    )
    bars = (
        alt.Chart(gains)  # ty: ignore[unresolved-attribute]
        .mark_bar(aria=False)
        .encode(
            x=alt.X(
                "gain:Q",
                title="Oracle gain: CRPS removed by subtracting each month's own mean error (points)",
            ),
            y=alt.Y("system:N", title=None, sort=domain, axis=alt.Axis(labelLimit=0)),
            color=plots.system_colour(domain=domain),
        )
        .properties(width=plots.PLOT_WIDTH - 140, height=110)
    )
    rule = (
        alt.Chart(pl.DataFrame({"x": [mine.ORACLE_SHRINK_BELOW]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=plots.ZERO_RULE, strokeDash=[4, 3], aria=False)
        .encode(x="x:Q")
    )  # ty: ignore[unresolved-attribute]
    return alt.vconcat(top, alt.layer(bars, rule), spacing=26).properties(
        title=plots.title(
            main="Series 28's level swing: monthly error of the median, and how much of it each system leaves",
            sub=(
                "Top: the mean of the median forecast minus the reading, per origin month; above 0 means the median is too high. "
                "Bottom: the hindsight oracle (a bound, never a forecast); a model shrinks the swing if its bar "
                "is left of the dashed rule at 0.25 and its CRPS is not above arm R's."
            ),
        )
    )


# --- forecast time series -----------------------------------------------------------------------


def system_panel(
    *, system: str, frame: pl.DataFrame, readings: pl.DataFrame, days: int, origin: datetime
) -> alt.TopLevelMixin:
    """Return one system's panel: median, 60% and 90% bands, and the readings."""
    colour = plots.SYSTEM_COLOUR[plots.SYSTEM_LABEL[system]]
    if days > 1:
        frame = frame.filter(pl.col("valid_time").dt.minute() == 0)
        readings = readings.filter(pl.col("valid_time").dt.minute() == 0)
    axis = (
        alt.Axis(format="%d %b %H:%M", tickCount=5, labelAngle=0)
        if days <= 1
        else alt.Axis(format="%d %b", tickCount={"interval": "day", "step": 2}, labelAngle=0)
    )
    x = alt.X("valid_time:T", title=None, axis=axis)
    y_title = "% of capacity"
    layers = [
        alt.Chart(frame)
        .mark_area(color=colour, opacity=0.12, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", title=y_title, scale=alt.Scale(zero=False)), y2="q95:Q"),  # ty: ignore[unresolved-attribute]
        alt.Chart(frame)
        .mark_area(color=colour, opacity=0.22, aria=False)
        .encode(x=x, y="q20:Q", y2="q80:Q"),  # ty: ignore[unresolved-attribute]
        alt.Chart(frame)
        .mark_line(color=colour, strokeWidth=1.6, aria=False)
        .encode(x=x, y="q50:Q"),  # ty: ignore[unresolved-attribute]
        alt.Chart(readings)
        .mark_line(color=plots.READINGS_COLOUR, strokeWidth=1, aria=False)
        .encode(x=x, y="reading:Q"),  # ty: ignore[unresolved-attribute]
    ]
    return alt.layer(*layers).properties(
        width=plots.PLOT_WIDTH, height=PANEL_HEIGHT, title=plots.SYSTEM_LABEL[system]
    )


def forecast_figure(
    *, series: int, origin: datetime, days: int, season: str, truth: pl.DataFrame
) -> alt.TopLevelMixin:
    """Return a day-ahead or 14-day figure of every system from one origin."""
    hi = origin + timedelta(days=days)
    panels = []
    readings = readings_between(truth=truth, series=series, lo=origin, hi=hi)
    for system in SYSTEMS:
        window = forecast_window(model=system, series=series, valid_lo=origin, valid_hi=hi).filter(
            pl.col("power_fcst_init_time") == origin
        )
        panels.append(
            system_panel(system=system, frame=window, readings=readings, days=days, origin=origin)
        )
    horizon = "first day" if days == 1 else "all 14 days"
    return alt.vconcat(*panels, spacing=14).properties(  # ty: ignore[invalid-argument-type]
        title=plots.title(
            main=f"{plots.SERIES_LABEL[series]}: {season} forecast, {horizon}, from 12:00 UTC on {origin:%d %B %Y}",
            sub=(
                "Black: cleaned readings. Coloured line: median of the seed-averaged quantiles. Darker shade: "
                "60% band (q20 to q80). Lighter shade: 90% band (q05 to q95). Readings in % of effective capacity. "
                f"{CUT_NOTE}"
            ),
        )
    )


def forecast_figures(*, truth: pl.DataFrame, origins: dict[str, datetime], out: Path) -> None:
    """Save the day-ahead and 14-day figures of both series in both seasons."""
    for series in mine.SERIES:
        for season, origin in origins.items():
            for name, days in HORIZONS.items():
                plots.save(
                    chart=forecast_figure(series=series, origin=origin, days=days, season=season, truth=truth),
                    out=out, name=f"forecasts_series_{series}_{season}_{name}",
                )  # fmt: skip


# --- level shifts ---------------------------------------------------------------------------------


def shift_panel(
    *, onset: date, series: int, systems: tuple[str, ...], truth: pl.DataFrame, label: str
) -> alt.TopLevelMixin:
    """Return one level-shift panel: readings and the stitched lead-day-1 and lead-day-7 medians."""
    centre = datetime(onset.year, onset.month, onset.day, tzinfo=UTC)
    lo = centre - timedelta(days=SHIFT_DAYS_BEFORE)
    hi = min(centre + timedelta(days=SHIFT_DAYS_AFTER), END_TIME)
    rows = []
    for system in systems:
        window = forecast_window(model=system, series=series, valid_lo=lo, valid_hi=hi)
        for lead in STITCH_LEADS:
            part = stitched_medians(frame=window, lead_day=lead)
            rows.append(
                part.with_columns(
                    system=pl.lit(plots.SYSTEM_LABEL[system]),
                    lead=pl.lit(f"lead day {lead}"),
                )
            )
    medians = pl.concat(rows) if rows else pl.DataFrame()
    x = alt.X(
        "valid_time:T",
        title=None,
        axis=alt.Axis(format="%d %b", tickCount=8, labelAngle=0),
        scale=alt.Scale(
            domain=[
                lo.isoformat(),
                (hi - timedelta(minutes=30) if hi == END_TIME else hi).isoformat(),
            ]
        ),
    )
    domain = [plots.SYSTEM_LABEL[s] for s in systems]
    lines = (
        alt.Chart(medians)  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1.4, aria=False)
        .encode(
            x=x,
            y=alt.Y("q50:Q", title="% of capacity", scale=alt.Scale(zero=False)),
            color=plots.system_colour(domain=domain),
            strokeDash=alt.StrokeDash(
                "lead:N",
                scale=alt.Scale(domain=["lead day 1", "lead day 7"], range=[[1, 0], [5, 3]]),
                legend=alt.Legend(orient="top", title=None),
            ),
        )
    )
    reading = readings_between(truth=truth, series=series, lo=lo, hi=hi)
    obs = (
        alt.Chart(reading)  # ty: ignore[unresolved-attribute]
        .mark_line(color=plots.READINGS_COLOUR, strokeWidth=0.9, aria=False)
        .encode(x=x, y="reading:Q")
    )  # ty: ignore[unresolved-attribute]
    rule = (
        alt.Chart(pl.DataFrame({"t": [centre.isoformat()]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=plots.GREY, strokeDash=[4, 3], aria=False)
        .encode(x=alt.X("t:T"))
    )  # ty: ignore[unresolved-attribute]
    return alt.layer(obs, lines, rule).properties(width=plots.PLOT_WIDTH, height=120, title=label)


def onset_dates(*, series: int) -> list[date]:
    """Return the detected onsets of a series within the selection months, in time order."""
    path = root() / "checks" / "onsets.parquet"
    if not path.exists():
        return []
    frame = pl.read_parquet(path).filter(pl.col("time_series_id") == series)
    if not frame.height:
        return []
    keep = frame.filter(pl.col("onset_date") >= START_DATE, pl.col("onset_date") < END_TIME.date())
    return sorted(set(keep["onset_date"].to_list()))


def level_shift_figures(*, truth: pl.DataFrame, best: str, out: Path) -> None:
    """Save one level-shift figure per series."""
    systems = ("R", "M0", best)
    total = 0
    for series in mine.SERIES:
        dates = onset_dates(series=series)[:MAX_SHIFT_PANELS]
        total += len(dates)
        if not dates:
            continue
        panels = [
            shift_panel(
                onset=d,
                series=series,
                systems=systems,
                truth=truth,
                label=f"Detected onset on {d:%d %B %Y}",
            )
            for d in dates
        ]
        pages = [
            panels[i : i + SHIFT_PANELS_PER_FIGURE]
            for i in range(0, len(panels), SHIFT_PANELS_PER_FIGURE)
        ]
        for page_number, page in enumerate(pages, start=1):
            plots.save(
                chart=alt.vconcat(*page, spacing=18).properties(  # ty: ignore[invalid-argument-type]
                    title=plots.title(
                        main=(
                            f"{plots.SERIES_LABEL[series]}: forecasts around each detected level shift "
                            f"(part {page_number} of {len(pages)})"
                        ),
                        sub=(
                            "Black: cleaned readings. Coloured: the medians of lead day 1 (solid) and lead day 7 "
                            "(dashed) of consecutive origins, joined end to end; M-arm medians average 5 seeds, "
                            "arm R's 10. Dashed grey rule: the onset day, from a hindsight rule applied to the readings. "
                            f"Every onset from {START_DATE:%d %B %Y} to {END_TIME.date() - timedelta(days=1):%d %B %Y} is shown. {CUT_NOTE}"
                        ),
                    )
                ),
                out=out, name=f"level_shifts_series_{series}_part_{page_number}",
            )  # fmt: skip
    if total < MIN_SHIFT_PANELS:
        print(
            f"warning: only {total} detected onsets in the selection months; the plan asks for at least {MIN_SHIFT_PANELS}",
            flush=True,
        )


# --- attention --------------------------------------------------------------------------------------


def case_label(*, case: str) -> str:
    """Return a readable label for a stored case key such as `onset20458_plus3`, with the onset's date."""
    match = re.fullmatch(r"onset(\d+)_plus(\d+)", case)
    if match is None:
        msg = f"unexpected attention case {case!r}"
        raise ValueError(msg)
    onset = date(1970, 1, 1) + timedelta(days=int(match[1]))
    return f"Onset {onset:%d %b %Y}, origin +{match[2]} d"


def case_order(*, frame: pl.DataFrame) -> list[str]:
    """Return the case labels of a frame in time order: by onset date, then by days after the onset."""
    labels = frame["case"].unique().to_list()
    return sorted(
        labels,
        key=lambda label: (
            datetime.strptime(label.split(",")[0].removeprefix("Onset "), "%d %b %Y"),  # noqa: DTZ007
            int(label.rsplit("+", maxsplit=1)[1].split()[0]),
        ),
    )


def attention_frames(*, series: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the across-day attention and the read-out weights of the stored cases of one series.

    Args:
        series: The time series id.

    Returns:
        The across-day frame (`arm`, `case`, `head`, `age`, `weight`; age 0 is the target row's own
        slot and 2 to 15 are the history rows, newest first) and the read-out frame (`arm`, `case`,
        `age`, `weight`, the sum over the 48 half-hours).
    """
    folder = root() / "readouts" / "attention"
    across: list[dict[str, Any]] = []
    readout: list[dict[str, Any]] = []
    for cases_file in sorted(folder.glob("cases_*.json")):
        fold = cases_file.stem.removeprefix("cases_")
        cases = json.loads(cases_file.read_text())[str(series)]
        for arm in mine.ATTENTION_ARMS:
            npz = folder / f"{arm}_{fold}_s{mine.ATTENTION_SEED}.npz"
            if not npz.exists():
                continue
            arrays = np.load(npz)
            for case in cases:
                key = f"{series}__{case}"
                a = arrays[f"{key}__across"].mean(axis=0)  # (heads, 15)
                alpha = arrays[f"{key}__alpha"].sum(axis=1)  # (14,)
                name = case_label(case=case)
                across.extend(
                    {"arm": arm, "case": name, "head": f"head {h + 1}", "age": 0 if s == 0 else s + 1, "weight": float(a[h, s])}
                    for h in range(a.shape[0]) for s in range(a.shape[1])
                )  # fmt: skip
                readout.extend(
                    {"arm": arm, "case": name, "age": i + 2, "weight": float(alpha[i])}
                    for i in range(len(alpha))
                )
    return pl.DataFrame(across), pl.DataFrame(readout)


def heat_scale() -> alt.Scale:
    """Return the single-hue ramp of the attention maps (white to Data Blue)."""
    return alt.Scale(range=["#FFFFFF", plots.ocf_theme.DATA_BLUE])


def attention_across_chart(*, across: pl.DataFrame, series: int) -> alt.TopLevelMixin:
    """Return the across-day attention heat maps, a row per case and a column per arm."""
    heads = across["head"].n_unique()
    mean = across.group_by("arm", "case", "age").agg(pl.col("weight").mean())
    order = case_order(frame=mean)
    chart = (
        alt.Chart(mean)  # ty: ignore[unresolved-attribute]
        .mark_rect(aria=False)
        .encode(
            x=alt.X(
                "age:O",
                title="Slot",
                axis=alt.Axis(labelAngle=0, values=[0, 2, 4, 6, 8, 10, 12, 14]),
            ),
            y=alt.Y("case:N", title=None, sort=order, axis=alt.Axis(labelLimit=0)),
            color=alt.Color(
                "weight:Q",
                scale=heat_scale(),
                title="Attention weight",
                legend=alt.Legend(orient="top", titleLimit=0, gradientLength=200),
            ),
        )
        .properties(width=(plots.PLOT_WIDTH - 190) // 3, height=14 * len(order))
        .facet(column=alt.Column("arm:N", title=None, sort=list(mine.ATTENTION_ARMS)))
    )
    return chart.properties(
        title=plots.title(
            main=f"{plots.SERIES_LABEL[series]}: where the last attention block looks across days",
            sub=(
                "Rows: origins 1, 3, and 7 days after each detected level-shift onset (no quiet origin is stored). "
                "Slot 0 is the target day's own row; slots 2 to 15 are history days, newest first, so the slot "
                f"is the age in days. Mean over the {heads} heads and the 48 target half-hours of lead day 1, seed 0."
            ),
        )
    )


def attention_readout_chart(*, readout: pl.DataFrame, series: int) -> alt.TopLevelMixin:
    """Return the read-out weights over the 14 history ages, a row per case and a column per arm."""
    order = case_order(frame=readout)
    chart = (
        alt.Chart(readout)  # ty: ignore[unresolved-attribute]
        .mark_rect(aria=False)
        .encode(
            x=alt.X(
                "age:O",
                title="History age (days)",
                axis=alt.Axis(labelAngle=0, values=[2, 4, 6, 8, 10, 12, 14]),
            ),
            y=alt.Y("case:N", title=None, sort=order, axis=alt.Axis(labelLimit=0)),
            color=alt.Color(
                "weight:Q",
                scale=heat_scale(),
                title="Read-out weight",
                legend=alt.Legend(orient="top", titleLimit=0, gradientLength=200),
            ),
        )
        .properties(width=(plots.PLOT_WIDTH - 190) // 3, height=14 * len(order))
        .facet(column=alt.Column("arm:N", title=None, sort=list(mine.ATTENTION_ARMS)))
    )
    return chart.properties(
        title=plots.title(
            main=f"{plots.SERIES_LABEL[series]}: how the read-out weights the 14 history days",
            sub=(
                "Rows: origins 1, 3, and 7 days after each detected level-shift onset. Weight of the "
                "same-half-hour read-out for lead day 1, seed 0, summed over the 48 half-hours."
            ),
        )
    )


# --- loss curves, smoothness, slices, tails, follow ----------------------------------------------


def loss_frame(*, fold: str, seed: int = 0) -> pl.DataFrame:
    """Return the stored training and validation loss of every arm and stage of one fold and seed."""
    rows = []
    for arm in mine.ARMS:
        for stage in (1, 2, 3):
            path = mine.loss_history_path(arm=arm, fold=fold, seed=seed, stage=stage)
            if not path.exists():
                continue
            body = json.loads(path.read_text())
            for i, (tr_loss, va_loss) in enumerate(
                zip(body["train_history"], body["val_history"], strict=True), start=1
            ):
                rows.append(
                    {
                        "arm": arm,
                        "stage": f"Stage {stage}",
                        "pass": i,
                        "kind": "Training",
                        "loss": tr_loss,
                        "best": body["best_pass"],
                    }
                )
                rows.append(
                    {
                        "arm": arm,
                        "stage": f"Stage {stage}",
                        "pass": i,
                        "kind": "Validation",
                        "loss": va_loss,
                        "best": body["best_pass"],
                    }
                )
    seen = {(row["arm"], row["stage"]) for row in rows}
    for arm in mine.ARMS:
        for stage in (1, 2, 3):
            if (arm, f"Stage {stage}") not in seen:
                # An empty cell keeps the facet grid complete; a missing cell shifts later rows up.
                rows.append(  # noqa: PERF401
                    {
                        "arm": arm,
                        "stage": f"Stage {stage}",
                        "pass": 1,
                        "kind": "Training",
                        "loss": None,
                        "best": None,
                    }
                )
    return pl.DataFrame(rows, schema_overrides={"loss": pl.Float64, "best": pl.Int64})


def loss_chart(*, frame: pl.DataFrame, fold: str) -> alt.TopLevelMixin:
    """Return training and validation loss per pass, per arm (rows) and stage (columns), the stored pass marked."""
    lines = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1.2, aria=False)
        .encode(
            x=alt.X("pass:Q", title="Pass", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("loss:Q", title="Loss", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=["Training", "Validation"],
                    range=[plots.ocf_theme.DATA_BLUE, plots.ocf_theme.BRAND_ORANGE],
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
        )
    )
    best = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_rule(color=plots.GREY, strokeDash=[4, 3], aria=False)
        .encode(x="best:Q")
    )
    return (
        alt.layer(lines, best)
        .properties(width=(plots.PLOT_WIDTH - 60) // 3, height=80)
        .facet(
            row=alt.Row("arm:N", title=None, sort=list(mine.ARMS)),
            column=alt.Column("stage:N", title=None),
        )
        .properties(
            title=plots.title(
                main=f"Loss per pass, fold {fold}, seed 0: every arm and stage",
                sub="Training: weighted mean over the pass's batches. Validation: held-out origin days. Dashed grey rule: the pass whose state is stored. M1 to M3 start at stage 2.",
            )
        )
    )


def smoothness_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the mean seam excess and the mean window-edge excess per system and series."""
    seam_paths = sorted((root() / "scores" / "seam").glob("*.parquet"))
    seam = pl.concat([pl.read_parquet(p) for p in seam_paths])
    edge = pl.read_parquet(root() / "scores" / "edge" / "*.parquet").filter(pl.col("selection"))
    seam_mean = seam.group_by("model", "time_series_id").agg(value=pl.col("seam_excess").mean())
    edge_mean = edge.group_by("model", "time_series_id").agg(value=pl.col("excess").mean())
    return seam_mean, edge_mean


def smoothness_chart(*, seam: pl.DataFrame, edge: pl.DataFrame) -> alt.TopLevelMixin:
    """Return the seam excess and the window-edge excess of each system, per series."""
    charts = []
    for frame, label in (
        (seam, "Lead-day seam excess at 12:00 UTC (points of capacity)"),
        (edge, "Window-edge excess at 09:30, 12:30, and 15:30 UTC (points of capacity)"),
    ):
        data = frame.with_columns(
            system=pl.col("model").map_elements(
                lambda m: plots.label_of(model=m), return_dtype=pl.String
            ),
            series=pl.col("time_series_id").map_elements(
                lambda s: plots.SERIES_LABEL[s], return_dtype=pl.String
            ),
        )
        domain = [
            plots.SYSTEM_LABEL[s] for s in SYSTEMS if plots.SYSTEM_LABEL[s] in set(data["system"])
        ]
        for series_label in plots.SERIES_LABEL.values():
            charts.append(  # noqa: PERF401
                alt.Chart(data.filter(pl.col("series") == series_label))  # ty: ignore[unresolved-attribute]
                .mark_bar(aria=False)
                .encode(
                    x=alt.X("value:Q", title=label),
                    y=alt.Y("system:N", title=None, sort=domain, axis=alt.Axis(labelLimit=0)),
                    color=alt.Color(
                        "system:N",
                        scale=alt.Scale(
                            domain=domain, range=[plots.SYSTEM_COLOUR[d] for d in domain]
                        ),
                        legend=None,
                    ),
                )
                .properties(width=plots.PLOT_WIDTH - 140, height=95, title=series_label)
            )
    return alt.vconcat(*charts, spacing=28).properties(
        title=plots.title(
            main="Smoothness of the median forecast at the seam and at the window edges",
            sub="Excess: the jump over the neighbouring steps. Smaller is smoother. Seams join two lead-day rows that the axial-attention network forecasts from separate samples; arm R has no seam. Selection months.",
        )
    )


def seam_zoom_chart(*, series: int, origin: datetime) -> alt.TopLevelMixin:
    """Return every system's median in the hours around the first 12:00 UTC seam of one origin."""
    seam = origin + timedelta(days=1)
    lo, hi = seam - timedelta(hours=SEAM_HOURS), seam + timedelta(hours=SEAM_HOURS)
    rows = []
    for system in SYSTEMS:
        window = forecast_window(model=system, series=series, valid_lo=lo, valid_hi=hi).filter(
            pl.col("power_fcst_init_time") == origin
        )
        rows.append(window.select("valid_time", "q50", system=pl.lit(plots.SYSTEM_LABEL[system])))
    domain = [plots.SYSTEM_LABEL[s] for s in SYSTEMS]
    chart = (
        alt.Chart(pl.concat(rows))  # ty: ignore[unresolved-attribute]
        .mark_line(point=alt.OverlayMarkDef(size=45, filled=True), strokeWidth=1.2, aria=False)
        .encode(
            x=alt.X(
                "valid_time:T",
                title=None,
                axis=alt.Axis(format="%d %b %H:%M", tickCount=7, labelAngle=0),
            ),
            y=alt.Y("q50:Q", title="Median (% of capacity)", scale=alt.Scale(zero=False)),
            **plots.system_marks(domain=domain),
        )
    )
    rule = (
        alt.Chart(pl.DataFrame({"t": [seam.isoformat()]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=plots.GREY, strokeDash=[4, 3], aria=False)
        .encode(x="t:T")
    )  # ty: ignore[unresolved-attribute]
    return alt.layer(chart, rule).properties(
        width=plots.PLOT_WIDTH,
        height=190,
        title=plots.title(
            main=f"{plots.SERIES_LABEL[series]}: medians near the first seam, origin {origin:%d %b %Y}",
            sub=f"Medians within {SEAM_HOURS} hours of the first 12:00 UTC seam. Dashed grey rule: the seam between lead day 1 and lead day 2. M3 is drawn dashed on top, so that it shows where it coincides with M0.",
        ),
    )


def slice_chart(*, losses: pl.DataFrame) -> alt.TopLevelMixin:
    """Return each system's CRPS in the four level-shift scenarios, per series."""
    avg = losses.filter(
        pl.col("model").str.ends_with("_avg") | pl.col("model").is_in(["climatology"])
    )
    rows = []
    for key in SLICE_ORDER:
        sub = avg if key == "all" else avg.filter(pl.col("slice") == key)
        part = sub.group_by("time_series_id", "model").agg(
            crps=pl.col("crps13").mean(), rows=pl.len()
        )
        rows.append(part.with_columns(scenario=pl.lit(SLICE_LABEL[key])))
    frame = (
        pl.concat(rows)
        .filter(pl.col("model") != "climatology")
        .with_columns(
            system=pl.col("model").map_elements(
                lambda m: plots.label_of(model=m), return_dtype=pl.String
            ),
            series=pl.col("time_series_id").map_elements(
                lambda s: plots.SERIES_LABEL[s], return_dtype=pl.String
            ),
        )
    )
    domain = [plots.SYSTEM_LABEL[s] for s in SYSTEMS]
    chart = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=70, aria=False)
        .encode(
            x=alt.X(
                "crps:Q",
                title="CRPS (points of capacity; smaller is better)",
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y(
                "scenario:N",
                title=None,
                sort=[SLICE_LABEL[k] for k in SLICE_ORDER],
                axis=alt.Axis(labelLimit=0),
            ),
            yOffset=alt.YOffset("system:N", sort=domain),
            color=plots.system_colour(domain=domain),
        )
        .properties(width=plots.PLOT_WIDTH - 250, height=170)
        .facet(row=alt.Row("series:N", title=None, sort=list(plots.SERIES_LABEL.values())))
    )
    return chart.properties(
        title=plots.title(
            main="CRPS in the four level-shift scenarios",
            sub=f"Onsets come from a hindsight rule on the readings, since NGED's event log holds no grid supply point event. Valid times before {END_TIME.day} {END_TIME:%B %Y}.",
        )
    )


def tails_chart(*, tails: pl.DataFrame) -> alt.TopLevelMixin:
    """Return the CRPS and the mean error of the median in the tail groups, per series."""
    table = stored.tail_table(tails=tails).with_columns(
        system=pl.col("model").map_elements(
            lambda m: plots.label_of(model=m), return_dtype=pl.String
        ),
        series=pl.col("time_series_id").map_elements(
            lambda s: plots.SERIES_LABEL[s], return_dtype=pl.String
        ),
    )
    domain = [plots.SYSTEM_LABEL[s] for s in SYSTEMS]
    charts = []
    for column, label in (
        ("crps", "CRPS (points of capacity; smaller is better)"),
        ("mean_err_points", "Mean error of the median (points; above 0 is too high)"),
    ):
        chart = (
            alt.Chart(table)  # ty: ignore[unresolved-attribute]
            .mark_point(filled=True, size=70, aria=False)
            .encode(
                x=alt.X(f"{column}:Q", title=label),
                y=alt.Y(
                    "group:N",
                    title=None,
                    sort=list(stored.TAIL_GROUPS),
                    axis=alt.Axis(labelLimit=0),
                ),
                yOffset=alt.YOffset("system:N", sort=domain),
                color=plots.system_colour(domain=domain),
            )
            .properties(width=plots.PLOT_WIDTH - 190, height=110)
            .facet(row=alt.Row("series:N", title=None, sort=list(plots.SERIES_LABEL.values())))
        )
        charts.append(chart)
    return alt.vconcat(*charts, spacing=26).properties(
        title=plots.title(
            main="Forecasts in the tails of the readings and on cold winter nights",
            sub=f"Groups: the lowest 5% and highest 5% of each series' readings, and December to February night half-hours whose ERA5 temperature is in the coldest tenth. Valid times before {END_TIME.day} {END_TIME:%B %Y}.",
        )
    )


def follow_chart(*, follow: pl.DataFrame) -> alt.TopLevelMixin:
    """Return the follow share per lead day for each arm, persistent steps and the temporary move."""
    data = (
        follow.group_by("arm", "time_series_id", "kind", "onset_age_days", "lead_day")
        .agg(pl.col("follow_share").mean())
        .with_columns(
            system=pl.col("arm").map_elements(
                lambda m: plots.label_of(model=m), return_dtype=pl.String
            ),
            series=pl.col("time_series_id").map_elements(
                lambda s: plots.SERIES_LABEL[s], return_dtype=pl.String
            ),
            condition=pl.when(pl.col("kind") == "temporary")
            .then(pl.lit("Temporary move (ideal 0)"))
            .otherwise(
                pl.format("Persistent step from {} days ago (ideal 1)", pl.col("onset_age_days"))
            ),
        )
    )
    domain = [plots.SYSTEM_LABEL[s] for s in mine.ARMS]
    persistent = sorted(
        data.filter(pl.col("kind") != "temporary")["condition"].unique().to_list(),
        key=lambda text: int(text.split("from ")[1].split(" days")[0]),
    )
    conditions = [*persistent, "Temporary move (ideal 0)"]
    panels = []
    for series in sorted(data["series"].unique().to_list()):
        panels.append(  # noqa: PERF401
            alt.Chart(data.filter(pl.col("series") == series))  # ty: ignore[unresolved-attribute]
            .mark_line(point=alt.OverlayMarkDef(size=45, filled=True), strokeWidth=1.2, aria=False)
            .encode(
                x=alt.X("lead_day:Q", title="Lead day", axis=alt.Axis(tickMinStep=1, format="d")),
                y=alt.Y("follow_share:Q", title="Share followed"),
                **plots.system_marks(domain=domain),
            )
            .properties(width=(plots.PLOT_WIDTH - 40) // 2, height=100)
            .facet(facet=alt.Facet("condition:N", title=None, sort=conditions), columns=2)
            .properties(title=series)
        )
    chart = alt.vconcat(*panels, spacing=24)  # ty: ignore[invalid-argument-type]
    return chart.properties(
        title=plots.title(
            main="Follow share on injected level steps of 10% of capacity",
            sub="Folds 2026-01 and 2026-06, seeds 0 and 1, plus and minus signs averaged. Arm R is not run on the bank. M3 is drawn dashed on top, so that it shows where it coincides with M0.",
        )
    )


# --- driver -------------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winter-origin", default=WINTER_ORIGIN)
    parser.add_argument("--summer-origin", default=SUMMER_ORIGIN)
    parser.add_argument("--loss-fold", default=mine.TIMING_FOLD)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        args.out = root() / "figures" if mine.is_smoke() else plots.docs_dir()
    if mine.is_smoke() and args.out.resolve() == plots.docs_dir().resolve():
        msg = "smoke mode must not write into the docs folder"
        raise ValueError(msg)
    return args


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure."""
    out: Path = args.out
    verdict = read_verdict()
    capacity = read_capacity()
    truth = read_truth(capacity=capacity)
    best = best_arm(verdict=verdict)
    oracle = stored.read_stored(kind="oracle")
    tails = stored.read_stored(kind="tails")
    if oracle is None or tails is None:
        msg = "scores/stored is missing: run e00756_stored.py first"
        raise mine.CheckFailedError(msg)
    plots.save(chart=headline_chart(verdict=verdict), out=out, name="headline")
    plots.save(chart=level_swing_chart(oracle=oracle), out=out, name="level_swing")
    origins = {
        "winter": datetime.fromisoformat(args.winter_origin).replace(hour=12, tzinfo=UTC),
        "summer": datetime.fromisoformat(args.summer_origin).replace(hour=12, tzinfo=UTC),
    }
    forecast_figures(truth=truth, origins=origins, out=out)
    level_shift_figures(truth=truth, best=best, out=out)
    for series in mine.SERIES:
        across, readout = attention_frames(series=series)
        if across.height:
            plots.save(
                chart=attention_across_chart(across=across, series=series),
                out=out,
                name=f"attention_across_series_{series}",
            )
            plots.save(
                chart=attention_readout_chart(readout=readout, series=series),
                out=out,
                name=f"attention_readout_series_{series}",
            )
    plots.save(
        chart=loss_chart(frame=loss_frame(fold=args.loss_fold), fold=args.loss_fold),
        out=out,
        name="loss_curves",
    )
    seam, edge = smoothness_frames()
    plots.save(chart=smoothness_chart(seam=seam, edge=edge), out=out, name="smoothness")
    zoom = alt.vconcat(
        *[seam_zoom_chart(series=s, origin=origins["winter"]) for s in mine.SERIES],  # ty: ignore[invalid-argument-type]
        spacing=22,  # ty: ignore[invalid-argument-type]
    )
    plots.save(chart=zoom, out=out, name="smoothness_zoom")
    losses = score_losses()
    plots.save(chart=slice_chart(losses=losses), out=out, name="slices")
    plots.save(chart=tails_chart(tails=tails), out=out, name="tails")
    follow_path = root() / "readouts" / "follow.parquet"
    if follow_path.exists():
        plots.save(
            chart=follow_chart(follow=pl.read_parquet(follow_path)), out=out, name="follow_share"
        )


def score_losses() -> pl.DataFrame:
    """Return the selection rows of the loss tables of the eight folds, the columns the slice chart reads."""
    paths = sorted((root() / "scores" / "losses").glob("*.parquet"))
    frames = [
        pl.scan_parquet(p)
        .filter(pl.col("selection"), pl.col("model").str.ends_with("_avg"))
        .select("time_series_id", "model", "slice", "crps13")
        .collect()
        for p in paths
    ]
    return pl.concat(frames)


def main() -> None:
    """Parse the arguments and draw the figures under the failure guard."""
    args = parse_args()
    raise SystemExit(mine.run_guarded(phase="figures", arm="-", main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
