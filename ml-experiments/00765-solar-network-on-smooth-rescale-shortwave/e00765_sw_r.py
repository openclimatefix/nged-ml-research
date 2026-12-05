"""Half-hourly shortwave of every ENS member from experiment 744's SW-R or SW-P, run by run.

Experiment 744's `shortwave_smooth_rescale` (SW-R) and `shortwave_production` (SW-P) work on one
trajectory of windows and a trailing member axis. This module applies either to every 00 UTC run of
one farm, with the clear-sky curve and the native windows that production uses
(`_half_hour_clear_sky`, Haurwitz, two samples per half-hour; 3-hour windows to lead 144 hours and
6-hour windows after), and returns the arrays in the layout of experiment 743's
`spline_resample_ghi`, so that experiment 745's input builder reads them unchanged.

**Origin-time weather.** A run's half-hours come from that run's own windows alone. SW-R's PCHIP
curves and rescale iterations read windows of the same run on both sides of a half-hour, which are
all part of the forecast issued at the run's origin, and never a window of another run.

    PYTHONPATH=ml-experiments/00743-<slug>:ml-experiments/00744-<slug> uv run --no-sync python -c \
        "import e00765_sw_r"
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, Literal

import e00743_solar_inputs as e743  # ty: ignore[unresolved-import]
import e00744_interp as interp  # ty: ignore[unresolved-import]
import e00666_common as common
import numpy as np
import polars as pl

type MethodType = Literal["SW-P", "SW-R"]

LAST_END_HOURS: Final[float] = common.LAST_LEAD_HOURS
"""Half-hours ending after this lead (hours) are dropped, as experiment 743 drops them."""


@dataclass
class ResampleStats:
    """Counts a resample accumulates across runs.

    Attributes:
        runs: Runs resampled.
        iterations: SW-R's rescale iterations summed over runs (0 for SW-P).
        max_iterations: The most iterations one run needed.
    """

    runs: int = 0
    iterations: int = 0
    max_iterations: int = 0


def run_stamps(*, leads: np.ndarray) -> np.ndarray:
    """Return the window boundaries (hours since the run) of a run's native windows.

    Args:
        leads: The leads (hours) of the run's native stamps, increasing, each the end of a window
            of width `e743.WINDOW_WIDTH_HOURS[lead]`.

    Returns:
        The boundaries: the first window's start, then every lead.

    Raises:
        ValueError: If a window does not start where the previous one ends (a stamp is missing).
    """
    widths = np.array([e743.WINDOW_WIDTH_HOURS[int(v)] for v in leads], dtype=np.float64)
    starts = leads - widths
    if (starts[1:] != leads[:-1]).any():
        msg = "a native stamp is missing: the windows of a run are not contiguous"
        raise ValueError(msg)
    return np.concatenate([[starts[0]], leads.astype(np.float64)])


def resample_ghi(
    *,
    method: MethodType,
    ghi_p: np.ndarray,
    keys: pl.DataFrame,
    time_series_id: int,
    latitude: float,
    longitude: float,
    stats: ResampleStats | None = None,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return each member's half-hour shortwave from SW-R or SW-P, for every run in `keys`.

    Args:
        method: `"SW-R"` (the smooth re-scale) or `"SW-P"` (production's per-window rescale,
            re-implemented in experiment 744).
        ghi_p: The native shortwave (W/m2), shape (stamps, 51), whose rows `keys["idx"]` indexes.
        keys: One row per native stamp with `idx`, `init_time`, and the period-ending `valid_time`.
        time_series_id: The farm's series id, which keys the clear-sky curve.
        latitude: The farm's latitude in degrees north.
        longitude: The farm's longitude in degrees east.
        stats: If given, updated with the iteration counts.

    Returns:
        The keys (`init_time`, `time`, `gidx`) of the half-hours up to lead 348 h, sorted, and the
        array of shape (half-hours, 51) whose row `gidx` holds the 51 members' half-hour means.

    Raises:
        ValueError: If a run's windows are not contiguous or the half-hours are out of order.
    """
    keys = keys.with_columns(
        lead=(pl.col("valid_time") - pl.col("init_time")).dt.total_hours()
    ).filter(pl.col("lead").is_in(list(e743.WINDOW_WIDTH_HOURS)))
    first = keys["init_time"].min()
    assert isinstance(first, datetime)
    last_end = keys["valid_time"].max()
    assert isinstance(last_end, datetime)
    sky = e743.clear_sky_grid(
        start=first,
        end=last_end,
        time_series_id=time_series_id,
        latitude=latitude,
        longitude=longitude,
    )
    key_pieces, value_pieces = [], []
    for (run,), stamps in keys.sort("init_time", "valid_time").group_by(
        "init_time", maintain_order=True
    ):
        assert isinstance(run, datetime)
        leads = stamps["lead"].to_numpy().astype(np.int64)
        grid = interp.grid_of(stamps=run_stamps(leads=leads))
        base = round((run - first).total_seconds() / 1800)
        # Half-hour k ends `grid.ends[k]` hours after the run; sky[i] is the half-hour ending at
        # first + (i + 1) x 30 minutes.
        clear = sky[base + np.round(2 * grid.ends).astype(np.int64) - 1]
        native = ghi_p[stamps["idx"].to_numpy()]
        frame = interp.shortwave_frame(grid=grid, clear_sky=clear)
        if method == "SW-R":
            values, iterations = interp.shortwave_smooth_rescale(
                grid=grid, frame=frame, native=native
            )
        else:
            values = interp.shortwave_production(grid=grid, frame=frame, native=native)
            iterations = 0
        if stats is not None:
            stats.runs += 1
            stats.iterations += iterations
            stats.max_iterations = max(stats.max_iterations, iterations)
        keep = grid.ends <= LAST_END_HOURS
        key_pieces.append(
            pl.DataFrame(
                {
                    "init_time": pl.Series([run] * int(keep.sum()), dtype=keys.schema["init_time"]),
                    "time": pl.Series(
                        [run + timedelta(hours=float(h)) for h in grid.ends[keep]],
                        dtype=keys.schema["valid_time"],
                    ),
                }
            )
        )
        value_pieces.append(values[keep])
    ghi_keys = pl.concat(key_pieces).with_row_index("gidx")
    values = np.concatenate(value_pieces)
    order = ghi_keys.with_row_index("row").sort("init_time", "time")
    if not order["row"].equals(order["gidx"].alias("row")):
        msg = "the half-hours are not in time order within a run"
        raise ValueError(msg)
    if ghi_keys.select("init_time", "time").is_duplicated().any():
        msg = "a half-hour belongs to two native windows"
        raise ValueError(msg)
    return ghi_keys, values
