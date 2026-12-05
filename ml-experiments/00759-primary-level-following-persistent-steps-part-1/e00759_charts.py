# ruff: noqa: E501
"""Draw experiment 759's figures from the development scores, the banks, and the fit histories.

Phase `charts` of `run_e00759.sh` runs this script on the CPU after `e00759_score.py`,
`e00759_banks.py`, and `e00759_reach.py`. Every figure goes to `--out-dir` (default: the data
folder's `charts/`) as an SVG; the SVGs are optimised with svgo in a later step. A PNG copy of each
goes to `charts/png/` for checking the render. The script also writes `figure_numbers.txt` to
`--out-dir`, which lists each figure and the numbers it plots. The figures show Primaries (substations)
only and use hours since the forecast origin on the time axes, so no metered generator's series
appears with a calendar date.

1. `banks`: the copied share of an injected shift by arm, for temporary lag-only moves (ideal 0) and
   persistent steps (ideal 1), from `scores/banks.json`.
2. `per_refit`: L1, L2, and L3 at each development refit, with the four early refits and the four
   reused refits marked.
3. `contrasts`: the counted contrasts with their 98.33% intervals, the inflated interval, and the
   gain `G_PORT` of the plan's decision rule. `per_primary`: P1 minus P0 at each scored Primary.
4. `forecast_day_ahead_*` and `forecast_14day_*`: a winter and a summer origin at two Primaries (the
   Primary of median P0 CRPS in the six and in the eight) for P0, P1, and P1P against the cleaned readings.
5. `level_change`: P0 and P1 around the largest level change of each of the six signed-MW Primaries
   in the development refits (the data decide the change; the printed output names D14's).
6. `loss`: training and validation loss per epoch of P0, P1, and P1P at one refit and seed, with the
   kept epoch marked.
7. `lag_patterns`: the share of shifted rows with each lag pattern, persistent steps beside
   temporary shifts, from the record in P1's stage-3 history.

    python e00759_charts.py [--out-dir DIR] [--check-sizes]
"""

import argparse
import calendar
import hashlib
import json
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00759_common as paths
import e00759_score as score
import e00759_stats as st
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

WIDTH_PX: Final[int] = charts.CONTENT_WIDTH_PX - 90
EARLY: Final[tuple[str, ...]] = score.EARLY_REFITS
ARM_COLOURS: Final[dict[str, str]] = {
    "P0": ocf.DATA_BLUE,
    "P1": ocf.BRAND_ORANGE,
    "P1P": ocf.DATA_GREEN,
}
ARM_LIGHT: Final[dict[str, str]] = {
    "P0": ocf.DATA_BLUE_LIGHT,
    "P1": ocf.BRAND_ORANGE_LIGHT,
    "P1P": ocf.DATA_GREEN_LIGHT,
}
ARMS: Final[tuple[str, ...]] = ("P0", "P1", "P1P")
EXAMPLE_ORIGINS: Final[tuple[tuple[str, str], ...]] = (("winter", "2026-02"), ("summer", "2026-06"))
"""Season and the development refit whose month holds the example origin (day 10)."""
EXAMPLE_ORIGIN_DAY: Final[int] = 10
LOSS_REFIT: Final[str] = paths.GATE_REFIT
LOSS_SEED: Final[int] = 0
LEVEL_WINDOW_DAYS: Final[int] = 3
DAY_SLOTS: Final[int] = 48
HALF_HOUR_US: Final[int] = 1_800_000_000
LEVEL_PANEL_DAYS: Final[int] = 4
"""Days shown on each side of a level change."""
NUMBERS: list[str] = []
"""Lines of `figure_numbers.txt`, appended by each figure."""


def note(*lines: str) -> None:
    """Append lines to the figure-numbers file and print them."""
    for line in lines:
        NUMBERS.append(line)
        print(line, flush=True)


def save(*, chart: alt.TopLevelMixin, name: str, out_dir: Path) -> None:
    """Write a chart as an SVG to `out_dir` and a PNG to `out_dir/png` (svgo runs in a later step)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "png").mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{name}.svg"
    chart.save(svg)
    chart.save(out_dir / "png" / f"{name}.png", scale_factor=1.0)
    print(f"wrote {svg} ({svg.stat().st_size / 1000:.0f} KB)", flush=True)


def zero_rule(*, x: float = 0.0, dash: Sequence[int] = (4, 3)) -> alt.Chart:
    """Return a vertical reference rule at `x`."""
    return (
        alt.Chart(pl.DataFrame({"x": [x]}))
        .mark_rule(aria=False, strokeDash=list(dash), color=ocf.BLACK_1)
        .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    )


# ------------------------------------------------------------------ 1. banks


def banks_frame(*, banks: dict[str, Any]) -> pl.DataFrame:
    """Return one row per arm, reading, and seed from `banks.json`, with the reading's ideal share."""
    readings = {
        "temporary": ("Temporary lag-only move (ideal 0)", 0.0),
        "persistent day only": ("Persistent step, day lag only (ideal 1)", 1.0),
        "persistent both": ("Persistent step, both lags (ideal 1)", 1.0),
    }
    rows = []
    for key, shares in banks.items():
        arm, _, reading = key.partition(" ")
        if not isinstance(shares, list) or arm not in ARMS or reading not in readings:
            continue
        label, ideal = readings[reading]
        rows.extend(
            {"arm": arm, "reading": label, "ideal": ideal, "seed": i, "share": s}
            for i, s in enumerate(shares)
        )
    return pl.DataFrame(rows)


def banks_chart(*, frame: pl.DataFrame) -> alt.TopLevelMixin:
    """Return the copied shares by arm for each reading, with the ideal marked."""
    order = frame["reading"].unique(maintain_order=True).to_list()
    y = alt.Y("reading:N", title=None, sort=order)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARMS), range=[ARM_COLOURS[a] for a in ARMS]),
        legend=alt.Legend(title="Arm; one dot per seed", orient="top"),
    )
    dots = (
        alt.Chart(frame)
        .mark_point(aria=False, filled=True, size=45, opacity=0.8)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "share:Q",
                title="Copied share of the injected shift (1 = the forecast moves as far as the lag)",
            ),
            y=y,
            yOffset=alt.YOffset("arm:N"),
            color=colour,
        )
    )
    ideal = (
        alt.Chart(frame.select("reading", "ideal").unique())
        .mark_tick(aria=False, color=ocf.BLACK_1, thickness=2, size=60)
        .encode(x="ideal:Q", y=y)  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(dots, ideal).properties(
        width=WIDTH_PX - 60,
        height=150,
        title=["Black tick: ideal share. Held-out banks, seeds 0 to 2, four reused refits"],
    )


# ------------------------------------------------------------------ 2. per refit


def refit_points(*, inputs: dict[str, st.ContrastInput], refits: Sequence[str]) -> pl.DataFrame:
    """Return each contrast's pooled point at each refit, labelled early or reused."""
    rows = []
    for name, inp in inputs.items():
        for i, refit in enumerate(refits):
            rows.append(
                {
                    "contrast": name,
                    "refit": refit,
                    "point": float(inp.totals[i] / inp.counts[i]),
                    "period": "early refit" if refit in EARLY else "reused refit",
                }
            )
    return pl.DataFrame(rows)


def per_refit_chart(*, frame: pl.DataFrame, refits: Sequence[str]) -> alt.TopLevelMixin:
    """Return the per-refit points of L1, L2, and L3, with a band behind the four early refits."""
    bands = pl.DataFrame(
        {
            "refit": list(refits),
            "period": ["early refit" if r in EARLY else "reused refit" for r in refits],
        }
    )
    stripes = (
        alt.Chart(bands)
        .mark_rect(aria=False, opacity=0.35)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("refit:N", sort=list(refits), title="Refit month (valid times in that month)"),
            color=alt.Color(
                "period:N",
                scale=alt.Scale(
                    domain=["early refit", "reused refit"], range=[ocf.GREY_3, ocf.BACKGROUND]
                ),
                legend=alt.Legend(title="Shaded band", orient="top"),
            ),
        )
    )
    colours = {
        "L1 (P1 - P0, six)": ocf.BRAND_ORANGE,
        "L2 (P1 - P0, eight)": ocf.DATA_BLUE,
        "L3 (P1 - P1P, all 14)": ocf.DATA_GREEN,
    }
    lines = (
        alt.Chart(frame)
        .mark_line(aria=False, point=True)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("refit:N", sort=list(refits)),
            y=alt.Y(
                "point:Q",
                title="Change in CRPS (points of capacity; below 0 favours the first arm)",
            ),
            color=alt.Color(
                "contrast:N",
                scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                legend=alt.Legend(title="Contrast", orient="top"),
            ),
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(aria=False, strokeDash=[4, 3], color=ocf.BLACK_1)
        .encode(y="y:Q")  # ty: ignore[unresolved-attribute]
    )
    return (
        alt.layer(stripes, lines, zero)
        .resolve_scale(color="independent")
        .properties(width=WIDTH_PX - 40, height=200)
    )


# ------------------------------------------------------------------ 3. counted contrasts


def contrasts_chart(*, verdict: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the counted contrasts with their deciding and inflated intervals and the line at `-G_PORT`."""
    rows = []
    for name, result in verdict["counted"].items():
        for kind, low, high in (
            ("98.33% interval", result["lower"], result["upper"]),
            (
                "inflated interval (non-deciding)",
                result["lower_inflated"],
                result["upper_inflated"],
            ),
        ):
            rows.append(
                {"contrast": name, "kind": kind, "point": result["point"], "low": low, "high": high}
            )
    frame = pl.DataFrame(rows)
    kinds = {"98.33% interval": ocf.DATA_BLUE, "inflated interval (non-deciding)": ocf.BRAND_ORANGE}
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=list(kinds), range=list(kinds.values())),
        legend=alt.Legend(title=None, orient="top"),
    )
    y = alt.Y("contrast:N", title=None)
    base = alt.Chart(frame)
    rules = base.mark_rule(aria=False, strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X(
            "low:Q", title="Change in CRPS (points of capacity; below 0 favours the first arm)"
        ),
        x2="high:Q",
        y=y,
        yOffset=alt.YOffset("kind:N"),
        color=colour,
    )
    dots = base.mark_point(aria=False, filled=True, size=50).encode(  # ty: ignore[unresolved-attribute]
        x="point:Q", y=y, yOffset=alt.YOffset("kind:N"), color=colour
    )
    gain = zero_rule(x=-paths.G_PORT, dash=(2, 2)).encode(color=alt.value(ocf.VISUALISATION_TEAL))
    return alt.layer(rules, dots, zero_rule(), gain).properties(
        width=WIDTH_PX - 40,
        height=130,
        title=[
            f"Dashed black: no change. Dotted teal: the gain g = {paths.G_PORT} that the decision rule calls a result"
        ],
    )


def per_primary_chart(*, verdict: dict[str, Any]) -> alt.TopLevelMixin:
    """Return each scored Primary's change in CRPS of P1 against P0 with its Holm interval."""
    frame = pl.DataFrame(
        [{"primary": label, **values} for label, values in verdict["per_primary"].items()]
    ).sort("point")
    base = alt.Chart(frame)
    y = alt.Y("primary:N", title=None, sort=frame["primary"].to_list())
    rules = base.mark_rule(aria=False, strokeWidth=2, color=ocf.DATA_BLUE).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X("lower:Q", title="P1 minus P0, CRPS (points of capacity; below 0 favours P1)"),
        x2="upper:Q",
        y=y,
    )
    dots = base.mark_point(aria=False, filled=True, size=40, color=ocf.DATA_BLUE).encode(  # ty: ignore[unresolved-attribute]
        x="point:Q", y=y
    )
    return alt.layer(rules, dots, zero_rule()).properties(
        width=WIDTH_PX - 40, height=240, title=["Line: Holm-adjusted 95% interval"]
    )


# ------------------------------------------------------------------ 4. example forecasts


def example_frame(
    *, info: Any, served: dict[str, np.ndarray], primary: int, origin_idx: int
) -> pl.DataFrame:
    """Return one forecast run: hours after the origin, the reading, and each arm's q05, q50, and q95.

    Args:
        info: A `RefitRows` (or any object with the same arrays).
        served: Each arm's served quantiles at the headline rows, (rows, 11), points of capacity.
        primary: The Primary's index into `primary_labels()`.
        origin_idx: The origin's grid index.

    Returns:
        One row per arm and half-hour, in points of capacity.
    """
    use = (info.primary == primary) & (info.oidx == origin_idx)
    hours = info.lead_days[use] * 24.0
    order = np.argsort(hours)
    frames = []
    for arm, q in served.items():
        frames.append(
            pl.DataFrame(
                {
                    "arm": arm,
                    "hours": hours[order],
                    "actual": info.y[use][order].astype(np.float64),
                    "q05": q[use][order][:, 1].astype(np.float64),
                    "q50": q[use][order][:, 5].astype(np.float64),
                    "q95": q[use][order][:, 9].astype(np.float64),
                }
            )
        )
    return pl.concat(frames)


def forecast_panel(
    *, frame: pl.DataFrame, arm: str, max_hours: float, title: str
) -> alt.TopLevelMixin:
    """Return one arm's band (q05 to q95), median, and the cleaned reading against hours after the origin."""
    data = frame.filter((pl.col("arm") == arm) & (pl.col("hours") <= max_hours))
    x = alt.X(
        "hours:Q", title="Hours after the forecast origin", scale=alt.Scale(domain=[0, max_hours])
    )
    band = (
        alt.Chart(data)
        .mark_area(aria=False, opacity=0.5, color=ARM_LIGHT[arm])
        .encode(  # ty: ignore[unresolved-attribute]
            x=x, y=alt.Y("q05:Q", title="Share of capacity (%)"), y2="q95:Q"
        )
    )
    median = alt.Chart(data).mark_line(aria=False, color=ARM_COLOURS[arm]).encode(x=x, y="q50:Q")  # ty: ignore[unresolved-attribute]
    actual_marks: Any = alt.Chart(data).mark_line(aria=False, color=ocf.BLACK_1, strokeDash=[3, 2])
    actual = actual_marks.encode(x=x, y="actual:Q")
    return alt.layer(band, median, actual).properties(width=WIDTH_PX - 40, height=95, title=title)


def forecast_chart(
    *, frame: pl.DataFrame, label: str, max_hours: float, horizon: str
) -> alt.TopLevelMixin:
    """Return the stacked panels of the three arms for one Primary and horizon."""
    panels: list[Any] = [
        forecast_panel(
            frame=frame, arm=arm, max_hours=max_hours, title=f"{arm}: band q05 to q95, line q50"
        )
        for arm in ARMS
    ]
    return alt.vconcat(*panels).properties(
        title=[f"{label}, {horizon}. Dashed black: cleaned reading; shares of capacity"]
    )


def pick_primaries(*, info: Any, p0: np.ndarray) -> dict[str, int]:
    """Return, for the six and the eight, the Primary whose day-ahead CRPS of P0 is the group's median.

    The choice reads P0 alone, so it cannot favour an arm.
    """
    groups = score.group_masks()
    day = info.lead_days < 1.0
    crps = score.crps_rows(y=info.y, q=p0)
    chosen = {}
    for name in ("six", "eight"):
        stats = [
            (float(crps[day & (info.primary == p)].mean()), int(p))
            for p in np.flatnonzero(groups[name])
            if (day & (info.primary == p)).any()
        ]
        stats.sort()
        chosen[name] = stats[len(stats) // 2][1]
    return chosen


def pick_origin(*, info: Any, primary: int, day_of_month: int) -> int:
    """Return the origin (grid index) of the Primary's rows that is nearest to a day of the refit's month."""
    start = (
        score.refit_start(refit=info.refit).timestamp() * 1e6 - paths_grid_start_us()
    ) / HALF_HOUR_US
    target = start + (day_of_month - 1) * DAY_SLOTS
    origins = np.unique(info.oidx[info.primary == primary])
    return int(origins[np.argmin(np.abs(origins - target))])


def holdout_idx() -> int:
    """Return the grid index of the sealed holdout's first half-hour (2026-07-01 UTC)."""
    return int((paths.HOLDOUT.timestamp() * 1e6 - paths_grid_start_us()) / HALF_HOUR_US)


def paths_grid_start_us() -> float:
    """Return the grid's first instant in microseconds."""
    return float(score.TRANSFER_GRID_START.timestamp() * 1e6)


# ------------------------------------------------------------------ 5. level changes


def largest_level_change(
    *,
    series: np.ndarray,
    lo: int,
    hi: int,
    end: int | None = None,
    window_days: int = LEVEL_WINDOW_DAYS,
) -> tuple[int, float]:
    """Return the day start (grid index) in `lo..hi` with the largest absolute level change, and its size.

    The level change at a day start is the mean of the next `window_days` days minus the mean of the
    previous `window_days` days, over the readings that exist (NaN skipped). Returns `(-1, nan)` where
    no day start has readings on both sides.

    Readings at or after grid index `end` are never read (they are set to NaN on a copy), and the
    window after a day start stops at `end`; the caller passes the sealed holdout's first index.
    """
    width = window_days * DAY_SLOTS
    if end is not None:
        series = series.copy()
        series[end:] = np.nan
    stop = len(series) if end is None else min(end, len(series))
    best, size = -1, 0.0
    for k in range(max(lo, width), min(hi, stop - width + 1), DAY_SLOTS):
        before, after = series[k - width : k], series[k : k + width]
        if np.isfinite(before).sum() < width // 2 or np.isfinite(after).sum() < width // 2:
            continue
        change = float(np.nanmean(after) - np.nanmean(before))
        if best < 0 or abs(change) > abs(size):
            best, size = k, change
    return (best, size) if best >= 0 else (-1, float("nan"))


def level_change_frame(
    *,
    info: Any,
    served: dict[str, np.ndarray],
    primary: int,
    change_idx: int,
    end_idx: int | None = None,
) -> pl.DataFrame:
    """Return P0 and P1 medians and readings around a level change, for the origin just before it.

    Hours are relative to the change (0 = the change), so no calendar date is on the axis.
    """
    origins = np.unique(info.oidx[info.primary == primary])
    before = origins[origins <= change_idx - DAY_SLOTS]
    if not len(before):
        return pl.DataFrame(schema={"series": pl.String, "hours": pl.Float64, "value": pl.Float64})
    origin = int(before[-1])
    use = (info.primary == primary) & (info.oidx == origin)
    if end_idx is not None:
        use &= info.vidx < end_idx
    hours = (info.vidx[use] - change_idx) / 2.0
    order = np.argsort(hours)
    frames = [
        pl.DataFrame(
            {
                "series": arm,
                "hours": hours[order],
                "value": q[use][order][:, 5].astype(np.float64),
            }
        )
        for arm, q in served.items()
    ]
    frames.append(
        pl.DataFrame(
            {
                "series": "reading",
                "hours": hours[order],
                "value": info.y[use][order].astype(np.float64),
            }
        )
    )
    frame = pl.concat(frames).filter(pl.col("hours").abs() <= LEVEL_PANEL_DAYS * 24)
    after = frame.filter((pl.col("series") == "reading") & (pl.col("hours") >= 0))
    return frame if after["value"].is_finite().sum() > 0 else frame.clear()


def level_change_chart(*, frames: dict[str, pl.DataFrame]) -> alt.TopLevelMixin:
    """Return one panel per Primary: P0's and P1's medians and the reading around the Primary's level change."""
    colours = {"P0": ocf.DATA_BLUE, "P1": ocf.BRAND_ORANGE, "reading": ocf.BLACK_1}
    panels = []
    for label, frame in frames.items():
        panels.append(
            alt.Chart(frame)
            .mark_line(aria=False)
            .encode(  # ty: ignore[unresolved-attribute]
                x=alt.X(
                    "hours:Q",
                    title="Hours after the level change",
                    scale=alt.Scale(domain=[-LEVEL_PANEL_DAYS * 24, LEVEL_PANEL_DAYS * 24]),
                ),
                y=alt.Y("value:Q", title="% of capacity", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                    legend=alt.Legend(title="Median forecast or cleaned reading", orient="top"),
                ),
            )
            .properties(width=WIDTH_PX - 40, height=95, title=label)
        )
    return alt.vconcat(*panels)


# ------------------------------------------------------------------ 6. losses


def loss_frame(*, arms: Sequence[str], refit: str, seed: int) -> pl.DataFrame:
    """Return every epoch's training and validation loss of stages 2 and 3, with the kept epoch flagged."""
    rows: list[dict[str, Any]] = []
    for arm in arms:
        for stage, title in (("step2", "Stage 2 (mixer)"), ("ft", "Stage 3 (fine-tuning)")):
            path = paths.history_path(arm=arm, stage=stage, refit=refit, seed=seed)
            if not path.exists():
                continue
            for record in json.loads(path.read_text())["records"]:
                rows.extend(
                    [
                        {
                            "arm": arm,
                            "stage": title,
                            "epoch": int(record["epoch"]),
                            "training": float(record["train_loss"]),
                            "validation": float(record["val_nll"]),
                            "kept": bool(record["kept"]),
                        }
                    ]
                )
    return pl.DataFrame(rows)


def loss_chart(*, frame: pl.DataFrame) -> alt.TopLevelMixin:
    """Return stacked panels, one per stage, of training (dashed) and validation (solid) loss.

    A dot marks the kept epoch.
    """
    panels: list[Any] = []
    for stage in frame["stage"].unique(maintain_order=True).to_list():
        part = frame.filter(pl.col("stage") == stage).unpivot(
            index=["arm", "stage", "epoch", "kept"],
            on=["training", "validation"],
            variable_name="split",
            value_name="loss",
        )
        colour = alt.Color(
            "arm:N",
            scale=alt.Scale(domain=list(ARMS), range=[ARM_COLOURS[a] for a in ARMS]),
            legend=alt.Legend(
                title="Arm; dashed: training, solid: validation, dot: kept epoch", orient="top"
            ),
        )
        base = alt.Chart(part).encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Negative log-likelihood", scale=alt.Scale(zero=False)),
            color=colour,
        )
        dash = alt.StrokeDash(
            "split:N",
            legend=None,
            scale=alt.Scale(domain=["training", "validation"], range=[[4, 3], [1, 0]]),
        )
        lines: Any = base.mark_line(aria=False).encode(strokeDash=dash)  # ty: ignore[unresolved-attribute]
        kept: Any = base.transform_filter("datum.kept && datum.split == 'validation'").mark_point(
            aria=False, filled=True, size=70
        )
        panels.append(
            alt.layer(lines, kept).properties(width=WIDTH_PX - 40, height=130, title=stage)
        )
    return alt.vconcat(*panels)


# ------------------------------------------------------------------ 7. lag patterns


def pattern_frame(*, record: dict[str, Any]) -> pl.DataFrame:
    """Return the share of shifted rows with each lag pattern for persistent steps and temporary shifts."""
    rows = []
    for source, key in (
        ("Persistent steps", "lag_patterns_persistent"),
        ("Temporary shifts", "lag_patterns_temporary"),
    ):
        for pattern, share in record[key].items():
            rows.append({"source": source, "pattern": pattern, "share": float(share)})
    return pl.DataFrame(rows)


def pattern_chart(*, frame: pl.DataFrame, overlap: float) -> alt.TopLevelMixin:
    """Return grouped bars of the lag-pattern shares of the two kinds of shift."""
    colours = {"Persistent steps": ocf.BRAND_ORANGE, "Temporary shifts": ocf.DATA_BLUE}
    return (
        alt.Chart(frame)
        .mark_bar(aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            y=alt.Y("pattern:N", title="Lags shifted", sort=["day only", "week only", "both"]),
            x=alt.X(
                "share:Q", title="Share of shifted training rows", scale=alt.Scale(domain=[0, 1])
            ),
            yOffset=alt.YOffset("source:N"),
            color=alt.Color(
                "source:N",
                scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
        .properties(
            width=WIDTH_PX - 40,
            height=130,
            title=[
                f"Recorded pattern overlap between persistent steps and temporary shifts: {overlap:.2f}"
            ],
        )
    )


# ------------------------------------------------------------------ driver


def load_served(*, info: Any, arms: Sequence[str]) -> dict[str, np.ndarray]:
    """Return each arm's served quantiles (rows, 11) at a refit's headline rows."""
    out = {}
    for arm in arms:
        q, _ = score.load_seeds(arm=arm, info=info, seeds=list(paths.seeds_of(refit=info.refit)))
        out[arm] = score.served_of(q=q)
    return out


def draw_banks(*, out_dir: Path) -> None:
    """Figure 1 and 7 from `banks.json` and P1's history."""
    banks_path = paths.SCORE_DIR / "banks.json"
    if not banks_path.exists():
        note("banks: scores/banks.json does not exist; figure skipped")
        return
    banks = json.loads(banks_path.read_text())
    frame = banks_frame(banks=banks)
    save(chart=banks_chart(frame=frame), name="banks", out_dir=out_dir)
    means = (
        frame.group_by("arm", "reading")
        .agg(mean=pl.col("share").mean(), sd=pl.col("share").std())
        .sort("reading", "arm")
    )
    note(
        "Figure banks: copied share by arm and reading (mean, sd over 3 seeds)",
        *[
            f"  {r['arm']}, {r['reading']}: {r['mean']:.3f} ({r['sd']:.3f})"
            for r in means.iter_rows(named=True)
        ],
    )
    record = paths.read_pattern_record()
    if record is None or record["lag_patterns_temporary"] is None:
        note("lag_patterns: no pattern record in P1's stage-3 history at 2025-11; figure skipped")
        return
    overlap = float(record["pattern_overlap"])
    pframe = pattern_frame(record=record)
    save(chart=pattern_chart(frame=pframe, overlap=overlap), name="lag_patterns", out_dir=out_dir)
    note(
        f"Figure lag_patterns: overlap {overlap:.3f}",
        *[
            f"  {r['source']}, {r['pattern']}: {r['share']:.3f}"
            for r in pframe.iter_rows(named=True)
        ],
    )


def draw_scores(*, out_dir: Path, verdict: dict[str, Any]) -> None:
    """Figures 2 and 3 from the summaries and the development verdict."""
    refits = paths.DEV_REFITS
    groups = score.group_masks()
    parts = {arm: score.load_parts(arm=arm, refits=refits) for arm in ARMS}
    inputs = {
        "L1 (P1 - P0, six)": score.contrast_input(a=parts["P1"], b=parts["P0"], mask=groups["six"]),
        "L2 (P1 - P0, eight)": score.contrast_input(
            a=parts["P1"], b=parts["P0"], mask=groups["eight"]
        ),
        "L3 (P1 - P1P, all 14)": score.contrast_input(
            a=parts["P1"], b=parts["P1P"], mask=groups["all"]
        ),
    }
    frame = refit_points(inputs=inputs, refits=refits)
    save(chart=per_refit_chart(frame=frame, refits=refits), name="per_refit", out_dir=out_dir)
    note(
        "Figure per_refit: pooled change in CRPS (points of capacity) per refit",
        *[
            f"  {r['contrast']}, {r['refit']} ({r['period']}): {r['point']:+.3f}"
            for r in frame.iter_rows(named=True)
        ],
    )
    save(chart=contrasts_chart(verdict=verdict), name="contrasts", out_dir=out_dir)
    note(
        "Figure contrasts: point and 98.33% interval",
        *[
            f"  {k}: {v['point']:+.4f} [{v['lower']:+.4f}, {v['upper']:+.4f}], inflated [{v['lower_inflated']:+.4f}, {v['upper_inflated']:+.4f}]"
            for k, v in verdict["counted"].items()
        ],
        f"  g = {paths.G_PORT}",
    )
    save(chart=per_primary_chart(verdict=verdict), name="per_primary", out_dir=out_dir)
    note(
        "Figure per_primary: P1 minus P0 per scored Primary",
        *[
            f"  {k}: {v['point']:+.3f} [{v['lower']:+.3f}, {v['upper']:+.3f}]"
            for k, v in verdict["per_primary"].items()
        ],
    )


def draw_examples(*, out_dir: Path) -> None:
    """Figure 4: day-ahead and 14-day forecasts of P0, P1, and P1P at two Primaries.

    One winter origin and one summer origin are drawn.
    """
    labels = score.primary_labels()
    for season, refit in EXAMPLE_ORIGINS:
        info = score.build_layout(refit=refit)
        served = load_served(info=info, arms=ARMS)
        chosen = pick_primaries(info=info, p0=served["P0"])
        for name, primary in chosen.items():
            origin = pick_origin(info=info, primary=primary, day_of_month=EXAMPLE_ORIGIN_DAY)
            frame = example_frame(info=info, served=served, primary=primary, origin_idx=origin)
            label = labels[primary]
            for hours, horizon, tag in ((24, "day ahead", "day_ahead"), (336, "14 days", "14day")):
                save(
                    chart=forecast_chart(
                        frame=frame,
                        label=f"{label} ({season}; median-CRPS Primary of the {name})",
                        max_hours=hours,
                        horizon=horizon,
                    ),
                    name=f"forecast_{tag}_{season}_{label}",
                    out_dir=out_dir,
                )
            day = (
                frame.filter(pl.col("hours") <= 24)
                .group_by("arm")
                .agg(mean_abs_error=(pl.col("q50") - pl.col("actual")).abs().mean())
            )
            note(
                f"Figure forecast_*_{season}_{label}: refit {refit}, origin day {EXAMPLE_ORIGIN_DAY}, mean absolute error of q50 in the first 24 h (points of capacity)",
                *[
                    f"  {r['arm']}: {r['mean_abs_error']:.3f}"
                    for r in day.sort("arm").iter_rows(named=True)
                ],
            )


def draw_level_changes(*, out_dir: Path) -> None:
    """Figure 5: P0 and P1 around the largest level change of each signed-MW Primary in the development refits."""
    labels = score.primary_labels()
    six = np.flatnonzero(score.group_masks()["six"])
    best: dict[int, tuple[str, int, float]] = {}
    infos: dict[str, Any] = {}
    for refit in paths.DEV_REFITS:
        info = score.build_layout(refit=refit)
        infos[refit] = info
        start = int(
            (score.refit_start(refit=refit).timestamp() * 1e6 - paths_grid_start_us())
            / HALF_HOUR_US
        )
        for p in six:
            rows = np.flatnonzero(info.primary == p)
            if not len(rows):
                continue
            series = info.grid[info.grid_row[rows[0]]] * info.scale[rows[0]]
            month_days = calendar.monthrange(int(refit[:4]), int(refit[5:7]))[1]
            idx, size = largest_level_change(
                series=series, lo=start, hi=start + month_days * DAY_SLOTS, end=holdout_idx()
            )
            if idx >= 0 and (int(p) not in best or abs(size) > abs(best[int(p)][2])):
                best[int(p)] = (refit, idx, size)
    frames = {}
    for p, (refit, idx, size) in sorted(best.items()):
        info = infos[refit]
        served = load_served(info=info, arms=("P0", "P1"))
        frame = level_change_frame(
            info=info, served=served, primary=p, change_idx=idx, end_idx=holdout_idx()
        )
        if frame.is_empty():
            note(
                f"Figure level_change: {labels[p]} skipped: no forecast origin before the level change has readings after it"
            )
            continue
        frames[labels[p]] = frame
        note(
            f"Figure level_change: {labels[p]} largest level change in the development refits: {size:+.2f} points of capacity (mean of 3 days after minus 3 days before), refit {refit}"
        )
    for p in six:
        if int(p) not in best:
            note(
                f"Figure level_change: {labels[p]} has no level change with readings on both sides in the development refits"
            )
    if "D14" not in frames:
        note("Figure level_change: no level change was found for D14 in the development refits")
    if frames:
        save(chart=level_change_chart(frames=frames), name="level_change", out_dir=out_dir)


def draw_losses(*, out_dir: Path) -> None:
    """Figure 6: training and validation loss of P0, P1, and P1P at one refit and seed."""
    frame = loss_frame(arms=ARMS, refit=LOSS_REFIT, seed=LOSS_SEED)
    if frame.is_empty():
        note(f"loss: no history files at {LOSS_REFIT}, seed {LOSS_SEED}; figure skipped")
        return
    save(chart=loss_chart(frame=frame), name="loss", out_dir=out_dir)
    kept = frame.filter(pl.col("kept")).select("arm", "stage", "epoch", "validation")
    note(
        f"Figure loss: refit {LOSS_REFIT}, seed {LOSS_SEED}; kept epoch and its validation loss",
        *[
            f"  {r['arm']}, {r['stage']}: epoch {r['epoch']}, {r['validation']:.4f}"
            for r in kept.sort("arm", "stage").iter_rows(named=True)
        ],
    )


SVG_LIMIT_BYTES: Final[int] = 500_000
"""The `check-added-large-files` hook rejects files over 500 KB."""


def oversize_svgs(*, out_dir: Path, limit: int = SVG_LIMIT_BYTES) -> list[str]:
    """Return a description of every SVG in `out_dir` over `limit` bytes."""
    return [
        f"{p.name}: {p.stat().st_size} bytes"
        for p in sorted(out_dir.glob("*.svg"))
        if p.stat().st_size > limit
    ]


def check_verdict_is_committed() -> None:
    """Raise unless the data folder's development verdict is byte-identical to the committed copy."""
    committed = paths.COMMITTED_VERDICT_DIR / "verdict_dev.json"
    ours = hashlib.sha256(paths.DEV_VERDICT.read_bytes()).hexdigest()
    theirs = hashlib.sha256(committed.read_bytes()).hexdigest()
    if ours != theirs:
        message = f"{paths.DEV_VERDICT} (sha256 {ours[:12]}) differs from the committed {committed} ({theirs[:12]})"
        raise RuntimeError(message)


def main() -> None:
    """Draw every figure and write `figure_numbers.txt`."""
    parser = argparse.ArgumentParser(
        description="draw experiment 759's figures (reads the data folder)"
    )
    parser.add_argument("--out-dir", type=Path, default=paths.CHART_DIR)
    parser.add_argument("--check-sizes", action="store_true", help="only fail on SVGs over 500 KB")
    args = parser.parse_args()
    if args.check_sizes:
        big = oversize_svgs(out_dir=args.out_dir)
        if big:
            raise RuntimeError("SVGs over 500 KB after svgo: " + "; ".join(big))
        return
    paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)
    check_verdict_is_committed()
    verdict = json.loads(paths.DEV_VERDICT.read_text())
    draw_banks(out_dir=args.out_dir)
    draw_scores(out_dir=args.out_dir, verdict=verdict)
    draw_examples(out_dir=args.out_dir)
    draw_level_changes(out_dir=args.out_dir)
    draw_losses(out_dir=args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "figure_numbers.txt").write_text("\n".join(NUMBERS) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="charts", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
