"""Scenario masks, per-day metrics, the pass lines P1 to P4, and the verdict map of experiment 814.

Every function takes plain arrays, so the self-check can run it on synthetic data. Forecasts and
readings are fractions of the refit's capacity `new_mw`; scores are in points of capacity.
"""

import itertools
from dataclasses import dataclass
from typing import Final

import e00811_scoring as s811  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00814_common as paths
import numpy as np

Q01: Final[int] = s811.Q01
Q05: Final[int] = s811.Q05
Q95: Final[int] = s811.Q95
Q99: Final[int] = s811.Q99
N_DAYS: Final[int] = paths.LEAD_DAYS


@dataclass(frozen=True)
class DayStats:
    """Metrics of one set of rows."""

    count: int
    score: float
    inside: float
    below_q01: float
    above_q99: float
    width: float


def lead_day(*, lead_hours: np.ndarray) -> np.ndarray:
    """Return each row's lead day, 1 to 14: day 1 is [12, 24) h, day 14 also holds to 347.5 h."""
    return np.minimum(np.floor(lead_hours / 24.0).astype(np.int64) + 1, N_DAYS)


def scenario_masks(*, lead_hours: np.ndarray, run_uniform: np.ndarray) -> dict[str, np.ndarray]:
    """Return the scoring scenarios' masks (True where weather is missing), keyed by name.

    Args:
        lead_hours: Each row's lead from the run's 00 UTC start.
        run_uniform: One uniform number in [0, 1) per row, shared by every row of a run, fixed by
            `SCENARIO_SEED`; a run is masked when its number is below the share, so the draws nest.

    Returns:
        S0 (none), S1 (all), S2 cut-offs, and S3 shares of runs.
    """
    masks = {
        "S0": np.zeros(len(lead_hours), dtype=bool),
        "S1": np.ones(len(lead_hours), dtype=bool),
    }
    for cutoff in paths.CUTOFFS_H:
        masks[f"S2_{cutoff:.0f}h"] = lead_hours > cutoff
    for share in paths.RUN_SHARES:
        masks[f"S3_{round(share * 100)}"] = run_uniform < share
    return masks


def row_loss(*, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Return each row's quantile score in points of capacity."""
    return s811.pinball(actual=actual, forecast=forecast)


def stats(*, actual: np.ndarray, forecast: np.ndarray) -> DayStats:
    """Return the count, score, shares inside the band, below q01, above q99, and mean width."""
    if len(actual) == 0:
        return DayStats(0, np.nan, np.nan, np.nan, np.nan, np.nan)
    clipped = np.clip(actual, 0.0, None)
    return DayStats(
        count=len(actual),
        score=float(row_loss(actual=actual, forecast=forecast).mean()),
        inside=float(((clipped >= forecast[:, Q05]) & (clipped <= forecast[:, Q95])).mean()),
        below_q01=float((clipped < forecast[:, Q01]).mean()),
        above_q99=float((clipped > forecast[:, Q99]).mean()),
        width=float(100.0 * (forecast[:, Q95] - forecast[:, Q05]).mean()),
    )


def paired_upper(*, diff: np.ndarray, blocks: np.ndarray) -> tuple[float, float, float]:
    """Return the mean of a paired row difference with its 95% week-block interval."""
    if len(diff) == 0:
        return (np.nan, np.nan, np.nan)
    return s811.block_interval(values=diff, blocks=blocks)


def p1_day(*, upper: float) -> bool:
    """Return whether one lead day passes P1: the interval's upper end is within the margin."""
    return bool(upper <= paths.P1_MARGIN)


def p2_day(*, arm: DayStats, fallback: DayStats) -> bool:
    """Return whether one lead day passes P2 against the fallback, with its tail limits."""
    distance = abs(arm.inside - 0.90) * 100.0
    limit = abs(fallback.inside - 0.90) * 100.0 + paths.P2_MARGIN
    return bool(
        distance <= limit
        and arm.below_q01 <= paths.P2_TAIL_LIMIT
        and arm.above_q99 <= paths.P2_TAIL_LIMIT
    )


def p3_axis(*, widths: list[float]) -> bool:
    """Return whether mean width along the missing-share axis never falls and rises by 10%."""
    non_decreasing = all(b >= a for a, b in itertools.pairwise(widths))
    return bool(non_decreasing and widths[-1] >= 1.10 * widths[0])


def p4(*, upper: float, coverage_diff: float, q99_diff: float) -> bool:
    """Return whether full-weather rows lose no skill against Control 811."""
    return bool(
        upper <= paths.P4_MARGIN
        and abs(coverage_diff) <= paths.P4_COVERAGE_DIFF
        and abs(q99_diff) <= paths.P4_Q99_DIFF
    )


def verdict(
    *,
    gates_ok: bool,
    passes: dict[str, bool],
    p2_ok: dict[str, bool],
    p4_ok: dict[str, bool],
    difference_a_minus_b: float,
) -> tuple[str, str | None]:
    """Return the verdict and the winning arm, by the plan's exhaustive map.

    Args:
        gates_ok: Whether every gate passed.
        passes: Per arm, whether it passes P1 to P4.
        p2_ok: Per arm, whether it passes P2.
        p4_ok: Per arm, whether it passes P4.
        difference_a_minus_b: Arm A's masked-row score minus arm B's, pooled over S1 to S3.

    Returns:
        The verdict word and the winner (`A`, `B`, or None).
    """
    if not gates_ok:
        return "invalid", None
    if passes["A"] and passes["B"]:
        return "supported", "A" if difference_a_minus_b <= 0.05 else "B"
    if passes["A"]:
        return "supported", "A"
    if passes["B"]:
        return "supported", "B"
    if any(p2_ok[a] and p4_ok[a] for a in ("A", "B")):
        return "partly supported", None
    return "not supported", None
