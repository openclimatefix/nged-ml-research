"""Masks, the weather climatology, and the network inputs of experiment 814's two arms.

A masked row has all ten member-summary columns (`old.WEATHER`) replaced. Arm A replaces them with
the training mean of each column; arm B replaces them with the climatological mean of the farm, the
day-of-year window, the half-hour, and the lead band, and adds ten columns of the climatology's
standard deviation. Both arms add one indicator column (1 on a masked row). The lead terms and
the farm one-hot are never masked.

The climatology of a training copy leaves out the copy's own calendar year, so the filled-in value
is not the case's own weather averaged back in. A cell with too few cases takes a wider window of
plus or minus 21 days, and a cell still short pools the half-hours of the same farm and lead band
over that window. A cell still empty raises an error, because the only remaining source would
include the copy's own year. The counts of cells at each stage are returned so the write-up can
report them.

Arm A's fill is the training mean of each column, which is approximately 0 after standardising
(the standardiser also averages the masked copies).
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Final

import e00666_wind_fit as old  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00814_common as paths
import numpy as np
import polars as pl

COLUMNS: Final[int] = len(old.WEATHER)
HALF_HOURS: Final[int] = 48
DAYS: Final[int] = 366
BAND_EDGES: Final[tuple[float, ...]] = (36.0, 84.0, 168.0)
"""Upper edges of lead bands 0 to 2, from the run's 00 UTC start; band 3 holds the rest."""
RUN_START_BEFORE_STAMP_H: Final[float] = 9.0


@dataclass(frozen=True)
class Climatology:
    """Per-cell mean and standard deviation of the ten summaries, shape (farms, 4, 48, 366, 10)."""

    mean: np.ndarray
    std: np.ndarray
    widened_window_cells: int
    pooled_half_hour_cells: int
    cells: int


def lead_run_hours(*, frame: pl.DataFrame) -> np.ndarray:
    """Return each row's lead from the run's 00 UTC start (the stamp lead plus 9 hours)."""
    return frame["lead_hours"].to_numpy().astype(np.float64) + RUN_START_BEFORE_STAMP_H


def lead_band(*, lead_hours: np.ndarray) -> np.ndarray:
    """Return each row's lead band index, 0 to 3."""
    return np.searchsorted(np.array(BAND_EDGES), lead_hours, side="right")


def cell_index(*, frame: pl.DataFrame, sites: list[str]) -> tuple[np.ndarray, ...]:
    """Return per-row farm, lead band, half-hour, and day-of-year indices (0-based)."""
    site = frame["site"].replace_strict({s: i for i, s in enumerate(sites)}).to_numpy()
    valid = frame["valid_time"]
    half_hour = (valid.dt.hour() * 2 + valid.dt.minute() // 30).to_numpy().astype(np.int64)
    day = (valid.dt.ordinal_day() - 1).to_numpy().astype(np.int64)
    band = lead_band(lead_hours=lead_run_hours(frame=frame))
    return site.astype(np.int64), band.astype(np.int64), half_hour, day


def _moments(*, frame: pl.DataFrame, sites: list[str]) -> tuple[np.ndarray, ...]:
    """Return the count, sum, and sum of squares of the ten summaries per cell."""
    site, band, half_hour, day = cell_index(frame=frame, sites=sites)
    flat = ((site * paths.LEAD_BANDS + band) * HALF_HOURS + half_hour) * DAYS + day
    size = len(sites) * paths.LEAD_BANDS * HALF_HOURS * DAYS
    x = frame.select(list(old.WEATHER)).to_numpy().astype(np.float64)
    count = np.bincount(flat, minlength=size).astype(np.float64)
    s1 = np.stack([np.bincount(flat, weights=x[:, c], minlength=size) for c in range(COLUMNS)], -1)
    s2 = np.stack(
        [np.bincount(flat, weights=x[:, c] ** 2, minlength=size) for c in range(COLUMNS)], -1
    )
    shape = (len(sites), paths.LEAD_BANDS, HALF_HOURS, DAYS)
    return count.reshape(shape), s1.reshape((*shape, COLUMNS)), s2.reshape((*shape, COLUMNS))


def _window(*, array: np.ndarray, half: int) -> np.ndarray:
    """Return the circular sum over plus or minus `half` days along the day axis (axis 3)."""
    total = np.zeros_like(array)
    for shift in range(-half, half + 1):
        total += np.roll(array, shift, axis=3)
    return total


def _stats(
    *, count: np.ndarray, s1: np.ndarray, s2: np.ndarray, half: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return window counts, means, and standard deviations."""
    n = _window(array=count, half=half)
    a = _window(array=s1, half=half)
    b = _window(array=s2, half=half)
    safe = np.maximum(n, 1.0)[..., None]
    mean = a / safe
    var = np.maximum(b / safe - mean**2, 0.0)
    return n, mean, np.sqrt(var)


def build_climatology(
    *,
    train: pl.DataFrame,
    sites: list[str],
    leave_out_year: int | None,
    refit: datetime,
) -> Climatology:
    """Return the climatology of `train`'s ten summaries, leaving out one calendar year if asked.

    Args:
        train: The training cases, whose run stamp and valid time are before the refit.
        sites: The farms, in the order of the first index.
        leave_out_year: The calendar year (of the valid time) to leave out, or None.
        refit: The refit time; the function asserts that no case is at or after it.

    Returns:
        The table, and how many cells needed the wider window and the pooled half-hours.
    """
    last_valid = train.select(pl.col("valid_time").max()).item()
    last_stamp = train.select(pl.col("power_fcst_init_time").max()).item()
    if not (last_valid < refit and last_stamp < refit):
        msg = f"a climatology case is valid at {last_valid} or stamped {last_stamp}; refit {refit}"
        raise AssertionError(msg)
    full = _moments(frame=train, sites=sites)
    if leave_out_year is None:
        use = full
    else:
        year = train.filter(pl.col("valid_time").dt.year() == leave_out_year)
        use = (
            full
            if year.height == 0
            else tuple(f - m for f, m in zip(full, _moments(frame=year, sites=sites), strict=True))
        )
    n7, mean7, std7 = _stats(count=use[0], s1=use[1], s2=use[2], half=paths.CLIM_WINDOW_DAYS)
    n21, mean21, std21 = _stats(
        count=use[0], s1=use[1], s2=use[2], half=paths.CLIM_WIDE_WINDOW_DAYS
    )
    pooled = tuple(a.sum(axis=2, keepdims=True) for a in use)
    n_p, mean_p, std_p = _stats(
        count=pooled[0], s1=pooled[1], s2=pooled[2], half=paths.CLIM_WIDE_WINDOW_DAYS
    )
    enough7 = (n7 >= paths.CLIM_MIN_CASES)[..., None]
    enough21 = (n21 >= paths.CLIM_MIN_CASES)[..., None]
    enough_p = np.broadcast_to((n_p >= paths.CLIM_MIN_CASES)[..., None], mean7.shape)
    mean_pooled = np.broadcast_to(mean_p, mean7.shape)
    std_pooled = np.broadcast_to(std_p, mean7.shape)
    mean = np.where(
        enough7, mean7, np.where(enough21, mean21, np.where(enough_p, mean_pooled, np.nan))
    )
    std = np.where(enough7, std7, np.where(enough21, std21, np.where(enough_p, std_pooled, np.nan)))
    if np.isnan(mean).any():
        msg = "a climatology cell has too few training cases outside the left-out year"
        raise ValueError(msg)
    return Climatology(
        mean=mean,
        std=std,
        widened_window_cells=int((~enough7[..., 0] & enough21[..., 0]).sum()),
        pooled_half_hour_cells=int((~enough7[..., 0] & ~enough21[..., 0]).sum()),
        cells=int(enough7[..., 0].size),
    )


def draw_masks(*, frame: pl.DataFrame, seed: int) -> np.ndarray:
    """Return a boolean mask per row: one random pattern per run (all farms of a run share it).

    A run is masked whole with probability `WHOLE_RUN_SHARE`; otherwise rows whose lead from the
    run's 00 UTC start exceeds a cut-off, drawn uniformly from `CUTOFF_RANGE_H` in half-hour steps,
    are masked. The draw uses only the run stamp, the lead, and the seed, never the target.
    """
    runs = frame["power_fcst_init_time"].dt.epoch("s").to_numpy().astype(np.int64)
    unique, inverse = np.unique(runs, return_inverse=True)
    rng = np.random.default_rng(seed)
    whole = rng.random(len(unique)) < paths.WHOLE_RUN_SHARE
    low, high = paths.CUTOFF_RANGE_H
    steps = int((high - low) / 0.5) + 1
    cutoff = low + 0.5 * rng.integers(0, steps, size=len(unique))
    return whole[inverse] | (lead_run_hours(frame=frame) > cutoff[inverse])


def design(
    *,
    frame: pl.DataFrame,
    sites: list[str],
    arm: paths.ArmType,
    masked: np.ndarray,
    fill: np.ndarray,
    clim: Climatology | None,
    year_clims: dict[int, Climatology] | None = None,
) -> np.ndarray:
    """Return an arm's network inputs for `frame`, with masked rows' weather replaced.

    Args:
        frame: The cases.
        sites: The farms.
        arm: `A` (fill value and indicator) or `B` (climatology mean and spread, and indicator).
        masked: True on rows whose weather is missing.
        fill: Arm A's fill value per weather column (the training mean).
        clim: Arm B's climatology for scoring rows, or None.
        year_clims: Arm B's leave-one-year-out climatologies keyed by the row's calendar year;
            used instead of `clim` when given (training copies).

    Returns:
        The 10 summary columns, the lead terms, and the farm one-hot (experiment 666's design),
        then the indicator, then for arm B the 10 spread columns.
    """
    x = old.design(frame=frame, sites=sites)
    weather = x[:, :COLUMNS].copy()
    spread = np.zeros((frame.height, COLUMNS))
    if masked.any():
        if arm == "A":
            weather[masked] = fill
        else:
            site, band, half_hour, day = cell_index(frame=frame, sites=sites)
            years = frame["valid_time"].dt.year().to_numpy()
            tables: list[tuple[np.ndarray, Climatology]] = []
            if year_clims:
                tables = [(masked & (years == y), t) for y, t in year_clims.items()]
            elif clim is not None:
                tables = [(masked, clim)]
            for sel, table in tables:
                idx = (site[sel], band[sel], half_hour[sel], day[sel])
                weather[sel] = table.mean[idx]
                spread[sel] = table.std[idx]
    x[:, :COLUMNS] = weather
    extra = [masked.astype(np.float64)[:, None]]
    if arm == "B":
        extra.append(spread)
    return np.concatenate([x, *extra], axis=1)
