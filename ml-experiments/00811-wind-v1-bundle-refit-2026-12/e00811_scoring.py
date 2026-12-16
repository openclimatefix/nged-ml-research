"""Metrics, the week-block bootstrap, the choice of k, and the verdict map of experiment 811.

Every function takes plain arrays, so the self-check can run it on synthetic data. Forecasts and
readings are fractions of the refit's capacity scale `new_mw`; the quantile score is reported in
points of capacity (100 times the mean pinball loss over the levels).
"""

from dataclasses import dataclass
from typing import Final

import e00811_common as paths
import numpy as np

LEVEL_INDEX: Final[dict[float, int]] = {level: i for i, level in enumerate(paths.LEVELS)}
Q01: Final[int] = LEVEL_INDEX[0.01]
Q05: Final[int] = LEVEL_INDEX[0.05]
Q50: Final[int] = LEVEL_INDEX[0.5]
Q95: Final[int] = LEVEL_INDEX[0.95]
Q99: Final[int] = LEVEL_INDEX[0.99]
PASS_COVERAGE: Final[tuple[float, float]] = (0.90, 0.93)
PASS_ABOVE_Q99: Final[float] = 0.010
PASS_BAND_COVERAGE: Final[float] = 0.88
SCORE_LOSS_LIMIT: Final[float] = 0.10
"""Criterion (c): the widened score may exceed the unwidened score by at most this many points."""
N_RESAMPLES: Final[int] = 2000


@dataclass(frozen=True)
class Misses:
    """Shares of readings relative to the band and q99, each in [0, 1]."""

    inside: float
    below_q05: float
    above_q95: float
    above_q99: float
    count: int


def band_of(*, lead_hours: np.ndarray) -> np.ndarray:
    """Return each row's band index (0 to 3), or -1 outside leads 12 to 347.5 h.

    Args:
        lead_hours: Hours from the run's 00 UTC start to the valid time.

    Returns:
        The index of the half-open band [12, 36), [36, 84), [84, 168), or [168, 348).
    """
    index = np.full(len(lead_hours), -1, dtype=np.int64)
    for i, (low, high) in enumerate(paths.BANDS):
        index[(lead_hours >= low) & (lead_hours < high)] = i
    return index


def misses(*, actual: np.ndarray, forecast: np.ndarray, clip_actual: bool = True) -> Misses:
    """Return the shares inside the 5-95% band (inclusive), below q05, above q95, and above q99.

    Args:
        actual: The readings, as fractions of `new_mw`.
        forecast: The quantiles, shape (rows, 13).
        clip_actual: Clip readings at 0 first, as the verdict does. Every quantile is clamped at
            0, so a negative reading sits below q05 for any k unless it is clipped.

    Returns:
        The shares, over the rows.
    """
    y = np.maximum(actual, 0.0) if clip_actual else actual
    n = len(y)
    if n == 0:
        return Misses(*(float("nan"),) * 4, 0)
    below = y < forecast[:, Q05]
    above = y > forecast[:, Q95]
    return Misses(
        inside=float(1.0 - (below | above).mean()),
        below_q05=float(below.mean()),
        above_q95=float(above.mean()),
        above_q99=float((y > forecast[:, Q99]).mean()),
        count=n,
    )


def pinball(*, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Return each row's mean pinball loss over the 13 levels, in points of capacity."""
    levels = np.array(paths.LEVELS)
    diff = actual[:, None] - forecast
    loss = np.maximum(levels * diff, (levels - 1.0) * diff)
    return 100.0 * loss.mean(axis=1)


def median_error(*, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Return each row's absolute error of the median forecast, in points of capacity."""
    return 100.0 * np.abs(actual - forecast[:, Q50])


def week_blocks(*, valid_days: np.ndarray) -> np.ndarray:
    """Return a week-of-valid-time block id per row from days since the epoch (Monday start)."""
    return (valid_days + 3) // 7


def block_interval(
    *, values: np.ndarray, blocks: np.ndarray, weights: np.ndarray | None = None, seed: int = 811
) -> tuple[float, float, float]:
    """Return the mean of `values`, with a 95% interval from resampling whole blocks.

    Args:
        values: One value per row (for a share, a 0/1 indicator; for a contrast, a paired
            difference of row losses).
        blocks: The block id of each row.
        weights: Optional per-row weights; the default is 1.
        seed: Seed of the resampling.

    Returns:
        The mean, the 2.5th percentile, and the 97.5th percentile of the resampled means.
    """
    w = np.ones(len(values)) if weights is None else weights
    ids, inverse = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inverse, weights=values * w, minlength=len(ids))
    totals = np.bincount(inverse, weights=w, minlength=len(ids))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(N_RESAMPLES, len(ids)))
    means = sums[draws].sum(axis=1) / totals[draws].sum(axis=1)
    point = float((values * w).sum() / w.sum())
    return point, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def choose_k(*, by_k: dict[float, Misses]) -> float | None:
    """Return the smallest k whose development coverage and q99 share meet the targets, or None.

    Args:
        by_k: The pooled development `Misses` of every k on the grid.

    Returns:
        The smallest k that meets both targets, or None if no k does.
    """
    for k in sorted(by_k):
        m = by_k[k]
        if m.inside >= paths.K_TARGET_COVERAGE and m.above_q99 <= paths.K_TARGET_ABOVE_Q99:
            return k
    return None


def verdict(
    *,
    pooled: Misses,
    band_inside: list[float],
    beats_climatology_every_band: bool,
    score_gap_within_limit: bool,
    gates_passed: bool,
) -> str:
    """Return the pre-registered verdict, mapped in the plan's order.

    Args:
        pooled: The held-out pooled misses of the widened network, readings clipped at 0.
        band_inside: The coverage in each of the four lead bands.
        beats_climatology_every_band: Criterion (b).
        score_gap_within_limit: Criterion (c).
        gates_passed: Whether the refit gate, the read-out gate, and the leakage checks passed.

    Returns:
        One of `invalid`, `supported`, `partly supported`, `not supported`, or `inconclusive`.
    """
    if not gates_passed:
        return "invalid"
    low, high = PASS_COVERAGE
    bands_ok = all(c >= PASS_BAND_COVERAGE for c in band_inside)
    a_holds = low <= pooled.inside <= high and pooled.above_q99 <= PASS_ABOVE_Q99 and bands_ok
    b_and_c = beats_climatology_every_band and score_gap_within_limit
    if a_holds and b_and_c:
        return "supported"
    if b_and_c and pooled.inside > high and pooled.above_q99 <= PASS_ABOVE_Q99 and bands_ok:
        return "partly supported"
    if pooled.inside < low or pooled.above_q99 > PASS_ABOVE_Q99:
        return "not supported"
    return "inconclusive"
