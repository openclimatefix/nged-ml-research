"""Experiment 758: the hierarchy, the daily levels, the step detector, and the matching rules.

**Everything here is pure (arrays and frames in, arrays and frames out) except `load_levels`,
which is the one reader of stored data.** The findings use hindsight, because the step statistic
reads 7 days after the step day.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl
from studies.sources import REPO_DATA_DIR

NGED_DIR: Final[str] = str(REPO_DATA_DIR / "NGED")
"""The folder of NGED's metadata and hierarchy files."""

HALF_HOURS_PER_DAY: Final[int] = 48
MIN_DAY_HALF_HOURS: Final[int] = 40
"""A day's mean level needs at least this many of its 48 half-hours."""
NIGHT_HALF_HOURS: Final[int] = 10
MIN_NIGHT_HALF_HOURS: Final[int] = 8
WINDOW_DAYS: Final[int] = 7
MIN_WINDOW_DAYS: Final[int] = 5
PEAK_RADIUS_DAYS: Final[int] = 7
MATCH_RADIUS_DAYS: Final[int] = 3
MAD_TO_SIGMA: Final[float] = 1.4826
SPREAD_MULTIPLE: Final[float] = 3.0
MIN_STEP_FRACTION: Final[float] = 0.02
LARGE_STEP_FRACTION: Final[float] = 0.04

GSP_IDS: Final[tuple[int, ...]] = (27, 28)
"""Walpole 132kV and Bicker Fen 132kV."""
BSP_OF_GSP: Final[dict[int, int]] = {27: 1, 28: 2}
"""Boston below Walpole, Skegness below Bicker Fen."""
GSP_NAMES: Final[dict[int, str]] = {27: "Walpole 132kV", 28: "Bicker Fen 132kV"}


@dataclass(frozen=True)
class Node:
    """One substation (one or more series) in the hierarchy."""

    label: str
    series: tuple[int, ...]
    kind: str
    gsp: int
    bsp: int | None
    mva: bool


def build_nodes(*, metadata: pl.DataFrame, hierarchy: pl.DataFrame) -> list[Node]:
    """Build the GSPs, BSPs, and Primaries, one `Node` each, from the metadata and the hierarchy.

    Args:
        metadata: The `TimeSeriesMetadata` table.
        hierarchy: NGED's `Substations.csv`.

    Returns:
        The nodes. Series of one Primary (Wrangle T1 and T2) share one node.
    """
    joined = metadata.join(
        hierarchy.select(
            pl.col("substation_number"),
            pl.col("bsp_substation_number"),
            pl.col("gsp_substation_number"),
        ),
        on="substation_number",
        how="left",
    )
    bsp_series = {
        r["substation_number"]: r["time_series_id"]
        for r in joined.filter(pl.col("substation_type") == "BSP").iter_rows(named=True)
    }
    gsp_series = {
        r["substation_number"]: r["time_series_id"]
        for r in joined.filter(pl.col("substation_type") == "GSP").iter_rows(named=True)
    }
    nodes: list[Node] = []
    for sid, gid in ((27, 27), (28, 28)):
        nodes.append(Node(GSP_NAMES[gid], (sid,), "GSP", gid, None, False))
    for r in joined.filter(pl.col("substation_type") == "BSP").iter_rows(named=True):
        gsp = gsp_series[r["gsp_substation_number"]]
        nodes.append(
            Node(
                r["time_series_name"].replace(" 33kV S STN", "").title(),
                (r["time_series_id"],),
                "BSP",
                gsp,
                r["time_series_id"],
                False,
            )
        )
    primaries = joined.filter(pl.col("substation_type") == "Primary")
    for num in primaries["substation_number"].unique().sort():
        rows = primaries.filter(pl.col("substation_number") == num)
        first = rows.row(0, named=True)
        bsp = bsp_series[first["bsp_substation_number"]]
        gsp = gsp_series[first["gsp_substation_number"]]
        name = first["time_series_name"].replace(" 33 11kV S STN", "").replace(" T1", "").title()
        nodes.append(
            Node(
                name,
                tuple(rows["time_series_id"].sort().to_list()),
                "Primary",
                gsp,
                bsp,
                bool((rows["units"] == "MVA").all()),
            )
        )
    return nodes


def generator_series(*, metadata: pl.DataFrame, hierarchy: pl.DataFrame) -> dict[int, list[int]]:
    """List the metered-generator series below each GSP (never named or plotted).

    Args:
        metadata: The `TimeSeriesMetadata` table.
        hierarchy: NGED's `Substations.csv`.

    Returns:
        GSP series id mapped to the ids of its EHV and HV customer series.
    """
    gsp_series = {
        r["substation_number"]: r["time_series_id"]
        for r in metadata.filter(pl.col("substation_type") == "GSP").iter_rows(named=True)
    }
    joined = metadata.join(
        hierarchy.select("substation_number", "gsp_substation_number"),
        on="substation_number",
        how="left",
    ).filter(pl.col("substation_type").is_in(["EHV Customer", "HV Customer"]))
    out: dict[int, list[int]] = {27: [], 28: []}
    for r in joined.iter_rows(named=True):
        g = r["gsp_substation_number"]
        if g is None or r["time_series_id"] == 32:
            continue
        out[gsp_series[g]].append(r["time_series_id"])
    return out


LEVEL_HOURS: Final[dict[str, tuple[int, int]]] = {
    "day": (0, 24),
    "night": (0, 5),
    "midday": (10, 15),
}
"""Start-hour range (inclusive start, exclusive end, UTC) of each level's half-hours."""


def daily_levels(*, power: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Compute each series' day, night, and midday levels from half-hourly readings.

    Readings are period-ending, so a reading stamped `T` covers `T - 30 min` to `T` and belongs to
    the day and hour of `T - 30 min`. A level needs 40 of 48 half-hours (day) or 8 of 10 (night
    and midday).

    Args:
        power: Columns `time_series_id`, `time`, `power`.

    Returns:
        Level name mapped to a frame with `time_series_id`, `day`, `level`, and `n`, where the
        level is null if the day has too few half-hours.
    """
    shifted = power.with_columns(
        (pl.col("time") - pl.duration(minutes=30)).alias("start")
    ).with_columns(pl.col("start").dt.date().alias("day"), pl.col("start").dt.hour().alias("hour"))
    out: dict[str, pl.DataFrame] = {}
    for name, (h0, h1) in LEVEL_HOURS.items():
        need = MIN_DAY_HALF_HOURS if name == "day" else MIN_NIGHT_HALF_HOURS
        frame = (
            shifted.filter((pl.col("hour") >= h0) & (pl.col("hour") < h1))
            .group_by("time_series_id", "day")
            .agg(pl.col("power").mean().alias("level"), pl.len().alias("n"))
        )
        out[name] = frame.with_columns(
            pl.when(pl.col("n") >= need).then(pl.col("level")).alias("level")
        )
    return out


def to_matrix(*, levels: pl.DataFrame, series: list[int], days: list) -> np.ndarray:
    """Pivot a level frame to an array of shape (len(days), len(series)), NaN where missing.

    Args:
        levels: Output of `daily_levels`.
        series: Series ids, in column order.
        days: Every calendar day, in row order.

    Returns:
        The float array of levels.
    """
    index = {d: i for i, d in enumerate(days)}
    col = {s: j for j, s in enumerate(series)}
    out = np.full((len(days), len(series)), np.nan)
    sub = levels.filter(pl.col("time_series_id").is_in(series) & pl.col("level").is_not_null())
    rows = np.array([index[d] for d in sub["day"].to_list()], dtype=int)
    cols = np.array([col[s] for s in sub["time_series_id"].to_list()], dtype=int)
    out[rows, cols] = sub["level"].to_numpy()
    return out


def step_statistic(
    *, level: np.ndarray, window: int = WINDOW_DAYS, min_days: int = MIN_WINDOW_DAYS
) -> np.ndarray:
    """Compute `S(d)`: median of days d..d+window-1 minus median of days d-window..d-1.

    Args:
        level: One series' daily levels (NaN where missing).
        window: Days in each window.
        min_days: Valid days each window needs.

    Returns:
        `S`, with NaN where either window has too few valid days.
    """
    n = len(level)
    out = np.full(n, np.nan)
    for d in range(window, n - window + 1):
        after = level[d : d + window]
        before = level[d - window : d]
        if np.isfinite(after).sum() >= min_days and np.isfinite(before).sum() >= min_days:
            out[d] = np.nanmedian(after) - np.nanmedian(before)
    return out


def robust_spread(*, s: np.ndarray) -> float:
    """Return 1.4826 times the median absolute deviation of `S` about its median.

    Args:
        s: The step statistic.

    Returns:
        The spread in the series' units.
    """
    v = s[np.isfinite(s)]
    return float(MAD_TO_SIGMA * np.median(np.abs(v - np.median(v))))


def threshold(
    *,
    spread: float,
    capacity: float,
    multiple: float = SPREAD_MULTIPLE,
    fraction: float = MIN_STEP_FRACTION,
) -> float:
    """Return the detection threshold in MW: the larger of the spread rule and the capacity rule.

    Args:
        spread: The robust spread of `S`.
        capacity: The series' effective capacity in MW.
        multiple: Spread multiple.
        fraction: Capacity fraction.

    Returns:
        The threshold in MW.
    """
    return max(multiple * spread, fraction * capacity)


def detect_steps(*, s: np.ndarray, thr: float, radius: int = PEAK_RADIUS_DAYS) -> list[int]:
    """Find the day indices where `|S|` is a local maximum above the threshold.

    Ties go to the earliest day.

    Args:
        s: The step statistic.
        thr: The threshold in MW.
        radius: Days either side within which a day must be the maximum.

    Returns:
        Sorted day indices.
    """
    a = np.abs(np.nan_to_num(s, nan=0.0))
    out: list[int] = []
    for d in np.flatnonzero(a >= thr):
        lo, hi = max(0, d - radius), min(len(a), d + radius + 1)
        seg = a[lo:hi]
        if a[d] >= seg.max() and d == lo + int(np.argmax(seg)):
            out.append(int(d))
    return out


def windowed_peak(
    *, s: np.ndarray, day: int, sign: float, radius: int = MATCH_RADIUS_DAYS
) -> tuple[float, int]:
    """Return the largest same-sign `S` within `radius` days of `day`, and its day index.

    Args:
        s: The step statistic.
        day: Centre day index.
        sign: +1 or -1.
        radius: Days either side.

    Returns:
        (value, day index). The value is sign-adjusted, so a move in the step's direction is
        positive, and NaN if no valid `S` falls in the window.
    """
    lo, hi = max(0, day - radius), min(len(s), day + radius + 1)
    seg = sign * s[lo:hi]
    if not np.isfinite(seg).any():
        return float("nan"), day
    k = int(np.nanargmax(seg))
    return float(seg[k]), lo + k


def persistence(*, level: np.ndarray, day: int, window: int, s_value: float) -> float:
    """Return the second-window change after a step, relative to the step.

    The value is the median of days `day+window` to `day+2*window-1` minus the median of days
    `day-window` to `day-1`, times the sign of the step, divided by `|s_value|`.

    Args:
        level: One series' daily levels.
        day: The step day index.
        window: Window length in days.
        s_value: The step statistic at `day`.

    Returns:
        The ratio (1 means the new level held, 0 means it came back), or NaN if too few valid days.
    """
    lo, hi = day + window, day + 2 * window
    if hi > len(level):
        return float("nan")
    after = level[lo:hi]
    before = level[day - window : day]
    if np.isfinite(after).sum() < window * 5 // 7 or np.isfinite(before).sum() < window * 5 // 7:
        return float("nan")
    return float(np.sign(s_value) * (np.nanmedian(after) - np.nanmedian(before)) / abs(s_value))


def merge_close(*, days: list[int], s: np.ndarray, gap: int = 14) -> list[int]:
    """Merge steps closer than `gap` days, keeping the one with the larger `|S|`.

    Args:
        days: Sorted step day indices.
        s: The step statistic.
        gap: Minimum days between kept steps.

    Returns:
        The kept day indices.
    """
    kept: list[int] = []
    for d in days:
        if kept and d - kept[-1] < gap:
            if abs(s[d]) > abs(s[kept[-1]]):
                kept[-1] = d
        else:
            kept.append(d)
    return kept
