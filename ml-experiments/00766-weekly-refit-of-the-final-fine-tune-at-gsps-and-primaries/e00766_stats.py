# ruff: noqa: E501
"""Experiment 766: the contrast arithmetic, the readings, the verdict, and the seam statistic.

Everything works on per-origin-month block sums, so the scorer totals each fold once. A counted
contrast is the 13-level CRPS of an arm's seed-averaged quantiles minus the monthly control's, on
the same rows and seeds. Its interval is the point estimate plus or minus `Z_COUNTED` times the
square root of the sum of two variances: the month-block bootstrap variance of the per-row
contrast, and the delete-one-seed jackknife variance of the paired difference (the weekly arm and
the control share stages 1 and 2 and the seed at every fit). The arithmetic equals experiment 760's
`e00760_stats.contrast` with `seed_variance="paired"`; a test compares the two when experiment 760's
folder is on the path.

The module imports only NumPy and `e00766_common`, so the tests import it on its own.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from e00766_common import (
    BOOTSTRAP_SEED,
    REPLICATION_POINT,
    RESAMPLES,
    SEAM_FLAG_FACTOR,
    T_GSP,
    T_PRIMARY,
    Z_COUNTED,
)

__all__ = [
    "BOOTSTRAP_SEED", "REPLICATION_POINT", "RESAMPLES", "SEAM_FLAG_FACTOR", "T_GSP", "T_PRIMARY",
    "Z_COUNTED",
]  # fmt: skip

Reading = Literal["gain", "small gain", "harm", "ruled out", "unresolved"]
Verdict = Literal[
    "invalid", "failed", "supported", "partly supported", "small gain", "refuted", "inconclusive"
]  # fmt: skip


@dataclass
class ArmBlocks:
    """One arm's sums of a per-row loss, per origin-month block, for one contrast.

    Attributes:
        months: The blocks' origin months, sorted.
        counts: The rows of each block, shape (blocks,).
        full: The sum of the loss of the average of every seed, per block.
        leave_out: The sum of the loss of the average of every seed but one, shape (seeds, blocks);
            row `i` leaves seed `seeds[i]` out.
        seeds: The seeds, in the order of the rows of `leave_out`.
    """

    months: list[str]
    counts: np.ndarray
    full: np.ndarray
    leave_out: np.ndarray
    seeds: list[int]

    @property
    def rows(self) -> float:
        """Return the number of rows over all blocks."""
        return float(self.counts.sum())

    def mean(self) -> float:
        """Return the loss of the all-seed average over all rows."""
        return float(self.full.sum() / self.counts.sum())


def bootstrap_variance(
    *, values: np.ndarray, counts: np.ndarray, resamples: int = RESAMPLES
) -> dict[str, float]:
    """Resample whole blocks and return the variance and 95% bounds of the mean per row.

    Args:
        values: The sum over each block's rows of the per-row value, shape (blocks,).
        counts: The rows of each block.
        resamples: How many resamples to draw.

    Returns:
        The variance of the resampled mean (`ddof=1`), and its 2.5th and 97.5th percentiles.
    """
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    drawn = generator.integers(0, len(counts), size=(resamples, len(counts)))
    resampled = values[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return {
        "variance": float(resampled.var(ddof=1)),
        "lower_95": float(np.percentile(resampled, 2.5)),
        "upper_95": float(np.percentile(resampled, 97.5)),
    }


def jackknife_variance(*, thetas: np.ndarray) -> float:
    """Return ((n - 1) / n) times the sum of squared deviations of the leave-one-out estimates."""
    n = len(thetas)
    return float((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum())


def contrast(
    *, a: ArmBlocks, b: ArmBlocks, resamples: int = RESAMPLES, z: float = Z_COUNTED
) -> dict[str, Any]:
    """Return the loss of arm `a` minus the loss of arm `b`, with the counted interval.

    The seed variance is the paired jackknife: seed `i` is left out of both arms at once.

    Args:
        a: The weekly (or placebo) arm's block sums.
        b: The monthly control's block sums.
        resamples: Bootstrap resamples.
        z: The multiplier of the counted interval.

    Returns:
        The point estimate, the variances, the counted bounds (`lower`, `upper`), and the
        per-block contrasts.

    Raises:
        ValueError: If the arms hold different blocks, rows, or seeds.
    """
    if a.months != b.months or not np.array_equal(a.counts, b.counts) or a.seeds != b.seeds:
        msg = "the two arms hold different blocks, rows, or seeds"
        raise ValueError(msg)
    total = a.rows
    point = float((a.full - b.full).sum() / total)
    boot = bootstrap_variance(values=a.full - b.full, counts=a.counts, resamples=resamples)
    paired = jackknife_variance(thetas=(a.leave_out - b.leave_out).sum(axis=1) / total)
    spread = math.sqrt(boot["variance"] + paired)
    return {
        "point": point,
        "variance_bootstrap": boot["variance"],
        "variance_seed_paired": paired,
        "z": z,
        "half_width": z * spread,
        "lower": point - z * spread,
        "upper": point + z * spread,
        "bootstrap_lower_95": boot["lower_95"],
        "bootstrap_upper_95": boot["upper_95"],
        "n_blocks": len(a.counts),
        "rows": int(total),
        "per_block": ((a.full - b.full) / a.counts).tolist(),
        "months": a.months,
    }


# --- readings and verdict -----------------------------------------------------------------------


def read_contrast(*, c: dict[str, Any], threshold: float) -> Reading:
    """Return the plan's reading of one contrast; the first rule that applies wins.

    "gain" if the upper bound is below 0 and the point is at or below minus the threshold;
    "small gain" if the upper bound is below 0 and the point is above minus the threshold; "harm" if
    the lower bound is above 0; "ruled out" if the lower bound is above minus the threshold and the
    upper bound is at or above 0; "unresolved" otherwise.
    """
    if c["upper"] < 0:
        return "gain" if c["point"] <= -threshold else "small gain"
    if c["lower"] > 0:
        return "harm"
    if c["lower"] > -threshold and c["upper"] >= 0:
        return "ruled out"
    return "unresolved"


def verdict(  # noqa: PLR0911
    *, w1: Reading, w2: Reading, invalid: bool = False, failed: bool = False
) -> Verdict:
    """Return the experiment's verdict, first rule that applies.

    Args:
        w1: The reading of the grid supply point contrast.
        w2: The reading of the Primary contrast.
        invalid: A look-ahead test or the hidden-power gate failed.
        failed: The reproduction gate failed at either network and its cause could not be fixed
            before any score was read.

    Returns:
        `invalid`, `failed`, `supported` (both read gain), `partly supported` (exactly one),
        `small gain` (neither is a gain and at least one is a small gain), `refuted` (both read
        ruled out or harm), or `inconclusive`.
    """
    if invalid:
        return "invalid"
    if failed:
        return "failed"
    readings = (w1, w2)
    gains = sum(r == "gain" for r in readings)
    if gains == 2:
        return "supported"
    if gains == 1:
        return "partly supported"
    if any(r == "small gain" for r in readings):
        return "small gain"
    if all(r in {"ruled out", "harm"} for r in readings):
        return "refuted"
    return "inconclusive"


def replication(*, c: dict[str, Any], reading: Reading) -> str:
    """Return the replication reading of experiments 87, 510, and 511 for one contrast.

    "replicates" if the contrast reads "gain" and its interval contains -0.13; "smaller" if its upper
    bound is above -0.13 and below 0; "does not replicate" if its interval contains 0.
    """
    if reading == "gain" and c["lower"] <= REPLICATION_POINT <= c["upper"]:
        return "replicates"
    if c["upper"] < 0 and c["upper"] > REPLICATION_POINT:
        return "smaller"
    if c["lower"] <= 0 <= c["upper"]:
        return "does not replicate"
    return "none of the three"


def port_decision(
    *, reading: Reading, sealed_point: float | None, seam_flagged: bool | None
) -> dict[str, Any]:
    """Return the port rule of one network: a weekly stage-3 job is recommended only if all hold.

    The contrast reads "gain", the sign of the same contrast on the sealed block is negative, and the
    seam check does not flag. The sealed block can veto a port but cannot create one.
    """
    sealed_ok = None if sealed_point is None else bool(sealed_point < 0)
    seam_ok = None if seam_flagged is None else not seam_flagged
    development = reading == "gain"
    pending = sealed_ok is None or seam_ok is None
    recommended: bool | None
    if not development:
        recommended = False
    elif pending:
        recommended = None
    else:
        recommended = bool(sealed_ok and seam_ok)
    return {
        "development_gain": development,
        "sealed_negative": sealed_ok,
        "seam_clear": seam_ok,
        "recommended": recommended,
    }


# --- the weekly seam ----------------------------------------------------------------------------


def seam_excess(*, jumps: np.ndarray, change: np.ndarray) -> dict[str, float]:
    """Return the weekly seam excess from per-pair mean absolute differences of the median.

    Args:
        jumps: For each pair of origins (o, o plus 1 day), the mean over the valid times that both
            forecasts cover at leads of 24 hours or more of the absolute difference between the two
            medians, in points of capacity.
        change: For each pair, whether the forecasting network changes between the two origins.

    Returns:
        The mean jump over pairs where the network changes, the mean over pairs where it does not,
        their difference (the seam excess), and the two pair counts.
    """
    changed = jumps[change]
    same = jumps[~change]
    mean_changed = float(changed.mean()) if len(changed) else float("nan")
    mean_same = float(same.mean()) if len(same) else float("nan")
    return {
        "changed": mean_changed, "unchanged": mean_same, "excess": mean_changed - mean_same,
        "n_changed": float(len(changed)), "n_unchanged": float(len(same)),
    }  # fmt: skip


def seam_flag(
    *, weekly_excess: float, monthly_excess: float, factor: float = SEAM_FLAG_FACTOR
) -> bool:
    """Return True if arm W's weekly seam excess exceeds arm M's month-boundary excess by more than half."""
    return bool(weekly_excess > factor * monthly_excess)
