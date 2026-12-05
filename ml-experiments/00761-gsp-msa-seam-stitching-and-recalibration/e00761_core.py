"""Experiment 761: seam stitching, recalibration, and scoring of stored forecasts (pure numpy).

Every function here works on arrays of quantile forecasts (share of effective capacity) and holds
no file access, so the unit tests run on synthetic arrays. The forecasts are the 13 delivery
quantiles of experiment 756's axial-attention network: windows of 672 half-hours (14 lead days of
48 half-hours) that start at 12:00 UTC, so each lead-day boundary is a 12:00 UTC seam.
"""

from typing import Final

import numpy as np

WINDOW: Final[int] = 672
"""Half-hours in one forecast window (14 lead days)."""
DAY: Final[int] = 48
"""Half-hours in one lead day."""
STITCH_WIDTH: Final[int] = 12
"""Half-hours of the cosine blend after each seam (6 hours), fixed in the plan, not tuned."""
LEVELS: Final[np.ndarray] = np.array(
    [0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 0.99]
)
"""NGED's 13 delivery levels."""
COLUMNS: Final[tuple[str, ...]] = (
    "q01", "q02", "q05", "q10", "q20", "q35", "q50", "q65", "q80", "q90", "q95", "q98", "q99",
)  # fmt: skip
"""The quantile columns, in the order of `LEVELS`."""
Q05: Final[int] = COLUMNS.index("q05")
Q50: Final[int] = COLUMNS.index("q50")
Q95: Final[int] = COLUMNS.index("q95")
TARGET_COVERAGE: Final[float] = 0.90
"""The share of readings that the 90% band (q05 to q95) of an earlier fold must hold."""
SPREAD_BOUNDS: Final[tuple[float, float]] = (0.2, 5.0)
"""The bisection bracket of the spread factor."""


def stitch_weights(*, width: int = STITCH_WIDTH) -> np.ndarray:
    """Return the cosine weights 0.5 (1 + cos(pi j / width)) for j = 0 to width - 1."""
    j = np.arange(width)
    return 0.5 * (1.0 + np.cos(np.pi * j / width))


def stitch(*, q: np.ndarray, width: int = STITCH_WIDTH) -> np.ndarray:
    """Remove the jump at each lead-day seam from the next lead day, then re-sort the quantiles.

    The jump of a quantile at a seam is its value at the first half-hour of lead day k + 1 minus the
    value extrapolated linearly from the last two half-hours of lead day k. The jump is subtracted
    from the first `width` half-hours of day k + 1, times a cosine weight that falls from 1 to 0.
    Day k is never changed by the seam after it, so the shorter lead day is the better estimate.

    Args:
        q: The quantiles, shape (windows, 672, 13), sorted along the last axis.
        width: Half-hours of the blend after each seam.

    Returns:
        The stitched quantiles, same shape, sorted along the last axis.
    """
    out = q.astype(np.float64, copy=True)
    weights = stitch_weights(width=width)[None, :, None]
    for k in range(1, WINDOW // DAY):
        first = k * DAY
        last = first - 1
        extrapolated = out[:, last, :] + (out[:, last, :] - out[:, last - 1, :])
        jump = out[:, first, :] - extrapolated
        out[:, first : first + width, :] -= jump[:, None, :] * weights
    return np.sort(out, axis=2)


def crps13(*, q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return each row's 13-level CRPS in points of capacity (2 times the mean pinball loss)."""
    diff = y[:, None] - q
    loss = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
    return 2 * loss.mean(axis=1) * 100


def row_scores(*, q: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Return the per-row scores of experiment 756's report, in points of capacity.

    Args:
        q: The 13 quantiles per row, shape (rows, 13).
        y: The reading per row, share of capacity.

    Returns:
        `crps13`, `abs_err`, `err` (median minus reading), `in90`, the four tail exceedance flags,
        and the pinball losses of q01, q05, q95, and q99.
    """
    diff = y[:, None] - q
    loss = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
    median_error = (q[:, Q50] - y) * 100
    out = {
        "crps13": 2 * loss.mean(axis=1) * 100,
        "abs_err": np.abs(median_error),
        "err": median_error,
        "in90": ((y >= q[:, Q05]) & (y <= q[:, Q95])).astype(np.float64),
    }
    for name in ("q01", "q05", "q95", "q99"):
        out[f"pinball_{name}"] = loss[:, COLUMNS.index(name)] * 100
    out["below_q01"] = (y < q[:, COLUMNS.index("q01")]).astype(np.float64)
    out["below_q05"] = (y < q[:, Q05]).astype(np.float64)
    out["above_q95"] = (y > q[:, Q95]).astype(np.float64)
    out["above_q99"] = (y > q[:, COLUMNS.index("q99")]).astype(np.float64)
    return out


def seam_excess(*, median: np.ndarray, valid_minute: np.ndarray) -> float:
    """Return the mean excess change of the median across the 12:00 UTC seams (experiment 756).

    The seam change is the absolute change of the median between the half-hour before and the
    half-hour stamped 12:00 UTC. The excess is that change minus the mean of the changes just before
    and just after it, averaged over windows and seams.

    Args:
        median: The median forecast in points of capacity, shape (windows, 672).
        valid_minute: The minute of the UTC day of each column, shape (672,).

    Returns:
        The mean excess, NaN when no seam lies in the window.
    """
    change = np.abs(np.diff(median, axis=1))
    seams = np.flatnonzero(valid_minute[1:] == 12 * 60)
    seams = seams[(seams >= 1) & (seams < change.shape[1] - 1)]
    if len(seams) == 0:
        return float("nan")
    excess = change[:, seams] - 0.5 * (change[:, seams - 1] + change[:, seams + 1])
    return float(np.nanmean(excess))


class Calibrator:
    """A per-series shift of all quantiles and a spread factor about the shifted median."""

    def __init__(self, *, shift: float, spread: float, rows: int) -> None:
        """Store the parameters.

        Args:
            shift: Added to every quantile (share of capacity); the median of reading minus median.
            spread: Scales each shifted quantile's distance from the shifted median.
            rows: The number of earlier rows that fitted the map (0 means the identity).
        """
        self.shift = shift
        self.spread = spread
        self.rows = rows

    def apply(self, *, q: np.ndarray) -> np.ndarray:
        """Return the recalibrated quantiles (sorted, because the spread factor is positive)."""
        shifted = q + self.shift
        median = shifted[:, Q50 : Q50 + 1]
        return median + self.spread * (shifted - median)


def band_coverage(*, q: np.ndarray, y: np.ndarray, spread: float) -> float:
    """Return the share of readings inside the q05 to q95 band after the spread is applied."""
    median = q[:, Q50]
    low = median + spread * (q[:, Q05] - median)
    high = median + spread * (q[:, Q95] - median)
    return float(np.mean((y >= low) & (y <= high)))


def fit_calibrator(*, q: np.ndarray, y: np.ndarray) -> Calibrator:
    """Fit the shift and the spread factor on earlier forecasts and readings.

    The shift is the median of (reading minus median forecast). The spread factor is found by
    bisection so that the 90% band of the shifted forecasts holds `TARGET_COVERAGE` of the readings.

    Args:
        q: The earlier forecasts, shape (rows, 13).
        y: The earlier readings, share of capacity, all finite.

    Returns:
        The calibrator; the identity when `q` has no rows.
    """
    if len(y) == 0:
        return Calibrator(shift=0.0, spread=1.0, rows=0)
    shift = float(np.median(y - q[:, Q50]))
    shifted = q + shift
    low, high = SPREAD_BOUNDS
    for _ in range(50):
        mid = 0.5 * (low + high)
        if band_coverage(q=shifted, y=y, spread=mid) < TARGET_COVERAGE:
            low = mid
        else:
            high = mid
    return Calibrator(shift=shift, spread=0.5 * (low + high), rows=len(y))
