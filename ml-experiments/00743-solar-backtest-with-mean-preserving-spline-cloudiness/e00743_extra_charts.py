"""Draw experiment 743's loss chart and 14-day horizon chart, after the full run.

Chart 6 draws the per-epoch training loss and stopping-window loss (the last 61 days before the
refit) of one fit per arm, at the second of the four refits and seed 0, with a rule at the epoch
whose state the fit kept. Arm I's seed-0 fit is experiment 742's stored fit; arm S's is this
experiment's. The losses are the negative log-likelihood of the neural network's Gaussian mixture
on the capacity-scaled target, so lower is better.

Chart 7 draws one forecast over its whole 14-day horizon: the forecast that example day 2 (broken
cloud) of chart 1 comes from, at the farm labelled "A", from the ten-seed exports of arm I and arm
S, as q50 and the q05-q95 band over observed power, against days after the origin.

Both charts follow the anonymisation rule: the farm is named by experiment 742's private label,
power is a share of capacity, the axes count epochs or days from the origin, and no chart carries
a generator name, an identifier, or a calendar date.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_extra_charts.py
"""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00742_charts as e742  # ty: ignore[unresolved-import]
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_loss_chart as e742_loss  # ty: ignore[unresolved-import]
import e00743_charts as base
import e00743_common as paths
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import pv_sites

from studies import charts

REFIT: Final[str] = "2026-02-01"
SEED: Final[int] = 0
LABEL: Final[str] = "A"
HORIZON_DAYS: Final[int] = 14
EXAMPLE_DAY_INDEX: Final[int] = 1
"""Example day 2 (broken cloud) of chart 1, zero-based."""
LOSS_TITLES: Final[dict[str, str]] = {
    "I": "Arm I: shortwave from production's upsampler (experiment 742's fit)",
    "S": "Arm S: shortwave from the mean-preserving spline",
}


def loss_panel(*, fit_file: Path, title: str) -> charts.Panel:
    """Return one fit's panel: both losses against the epoch, with a rule at the kept epoch."""
    history = json.loads(fit_file.read_text())
    long = pl.concat(
        [
            pl.DataFrame(
                {
                    "epoch": list(range(1, len(history[kind]) + 1)),
                    "loss": history[kind],
                    "kind": [label] * len(history[kind]),
                }
            )
            for kind, label in e742_loss.LOSS_LABELS.items()
        ]
    )
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(
            domain=list(e742_loss.LOSS_LABELS.values()),
            range=[e742_loss.LOSS_COLOURS[k] for k in e742_loss.LOSS_LABELS],
        ),
        legend=alt.Legend(title=None, orient="top", labelLimit=400),
    )
    lines = (
        alt.Chart(long, title=title)
        .mark_line(point=True, aria=False, strokeWidth=1.8)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(values=[1, 5, 10, 15, 20])),
            y=alt.Y(
                "loss:Q", title="Loss (lower is better)", scale=alt.Scale(zero=False, padding=8)
            ),
            color=colour,
            strokeDash=alt.StrokeDash("kind:N", legend=None),
        )
    )
    rule = (
        alt.Chart(pl.DataFrame({"epoch": [history["best_epoch"]]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.6, strokeDash=list(charts.DASH), aria=False)
        .encode(x="epoch:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(lines, rule).properties(width=charts.CONTENT_WIDTH_PX - 90, height=140)


def horizon_panel(
    *, forecast: pl.DataFrame, observed: pl.DataFrame, arm: str, title: str
) -> charts.Panel:
    """Return one arm's panel: its q05-q95 band and q50, and observed power, against days."""
    x = alt.X(
        "days:Q",
        title="Days after the forecast origin (12:00 UTC)",
        scale=alt.Scale(domain=[0, HORIZON_DAYS], nice=False),
        axis=alt.Axis(values=list(range(0, HORIZON_DAYS + 1, 2)), format="d"),
    )
    y = alt.Y("value:Q", title="Share of capacity", scale=alt.Scale(domain=[0, 1], clamp=True))
    band = (
        alt.Chart(forecast)
        .mark_area(opacity=0.45, color=base.BAND_COLOURS[arm], clip=True, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", scale=alt.Scale(domain=[0, 1], clamp=True)), y2="q95:Q")  # ty: ignore[unresolved-attribute]
    )
    shown = ("I", "S", "observed")
    lines = pl.concat(
        [
            forecast.select(arm=pl.lit(base.LABELS[arm]), days="days", value="q50"),
            observed.select(arm=pl.lit(base.LABELS["observed"]), days="days", value="observed"),
        ]
    )
    line = (
        alt.Chart(lines)
        .mark_line(clip=True, aria=False, strokeWidth=1.2)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=y,
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(
                    domain=[base.LABELS[a] for a in shown], range=[base.COLOURS[a] for a in shown]
                ),
                legend=alt.Legend(title=None, orient="top", labelLimit=0),
            ),
            detail="arm:N",
        )
    )
    return alt.layer(band, line).properties(
        width=charts.CONTENT_WIDTH_PX - 90, height=e742.PANEL_HEIGHT_PX, title=title
    )


def draw_losses() -> None:
    """Draw and save chart 6, the losses of one fit per arm."""
    files = {
        "I": e742_paths.fit_dir(arm="I") / f"refit={REFIT}_seed={SEED}.json",
        "S": paths.FIT_DIR / f"refit={REFIT}_seed={SEED}.json",
    }
    e742.save(
        folder=paths.CHART_DIR,
        chart=charts.figure(
            panels=[loss_panel(fit_file=files[arm], title=LOSS_TITLES[arm]) for arm in files],
            number=6,
            title="Training and stopping-window losses of one fit per arm",
            subtitle=[
                (
                    "Negative log-likelihood of the neural network's forecast distribution, per "
                    f"epoch, for the second of the four refits and seed {SEED}. The stopping "
                    "window is the last 61 days before the refit, held out of training. Dashed "
                    "rule: the epoch whose neural network the fit kept (lowest stopping-window "
                    "loss)."
                ),
            ],
            figure_planning=None,
        ),
        name="losses",
    )


def draw_horizon() -> None:
    """Draw and save chart 7, one forecast over its 14-day horizon for both ten-seed arms."""
    sites = pv_sites()
    labels = paths.farm_labels()
    series = next(s for s, letter in labels.items() if letter == LABEL)
    row = sites.filter(pl.col("time_series_id") == series).row(0, named=True)
    observed = e742.observed_fraction(row=row)
    day = e742.choose_days(observed=observed)[EXAMPLE_DAY_INDEX]
    origin = datetime(day.year, day.month, day.day, 12, tzinfo=UTC) - timedelta(days=1)
    end = origin + timedelta(days=HORIZON_DAYS)
    days = (pl.col("valid_time") - pl.lit(origin)).dt.total_minutes() / 1440.0 - 1.0 / 96.0
    window = observed.filter(
        (pl.col("valid_time") > origin) & (pl.col("valid_time") <= end)
    ).select(days=days, observed="observed")
    panels = []
    for arm, path in (("I", paths.I10_EXPORT_PATH), ("S", paths.EXPORT_PATH)):
        forecast = (
            pl.read_parquet(path)
            .filter(
                (pl.col("time_series_id") == series) & (pl.col("power_fcst_init_time") == origin)
            )
            .select(
                days=days,
                **{
                    q: pl.col(q).cast(pl.Float64) / row["effective_capacity_mw"]
                    for q in ("q05", "q50", "q95")
                },
            )
            .sort("days")
        )
        assert forecast.height == HORIZON_DAYS * 48, f"{arm}: {forecast.height} half-hours"
        panels.append(
            horizon_panel(forecast=forecast, observed=window, arm=arm, title=base.LABELS[arm])
        )
    e742.save(
        folder=paths.CHART_DIR,
        chart=charts.figure(
            panels=panels,
            number=7,
            title="One forecast over its whole 14-day horizon, from each arm",
            subtitle=[
                (
                    f"Solar farm {LABEL}, the forecast made at 12:00 UTC on the day before "
                    "example day 2 of figure 1, ten-seed mean of each arm. Line: median (q50); "
                    "shade: q05 to q95 band; black line: observed power; each half-hour drawn at "
                    "its middle. Power is a share of the farm's capacity."
                ),
            ],
            figure_planning=None,
        ),
        name="horizon",
    )


def main() -> None:
    """Draw and save charts 6 and 7."""
    draw_losses()
    draw_horizon()
    print(f"drew the loss and horizon charts in {paths.CHART_DIR}", flush=True)


if __name__ == "__main__":
    main()
