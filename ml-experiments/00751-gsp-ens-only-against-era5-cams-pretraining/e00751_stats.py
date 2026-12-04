"""Experiment 751: the contrast arithmetic, the verdict map, and the ship rule (pure NumPy).

Everything here works on per-origin-month block sums, so the scorer need only total each fold once.
A block holds one origin month's rows. The functions import nothing from experiment 740's closure,
so the tests can import them on their own.

The pre-registered interval of a contrast (front matter of the experiment's `result.md`) is the
point estimate plus or minus `t` times the square root of the sum of two variances:

- the month-block bootstrap variance of the per-row contrast of the seed-averaged forecasts, from
  resampling whole origin-month blocks, and
- the delete-one-seed jackknife variance, ((n - 1) / n) times the sum of squared deviations of the
  n leave-one-seed-out contrasts, with no rescaling.

`t` is the two-sided 99% quantile of Student's t on `blocks - 1` degrees of freedom (7 for the 8
selection blocks), the Bonferroni level for 5 contrasts.
"""

import math
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from scipy import stats

N_CONTRASTS: Final[int] = 5
FAMILY_ALPHA: Final[float] = 0.05
"""The family-wise error rate; each of the 5 contrasts gets `FAMILY_ALPHA / N_CONTRASTS`."""
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261204
PREDICTED_C1: Final[float] = 0.05
"""The predicted size of C1 (O minus R3 at lead days 0 to 5), in points of capacity."""
C4_BAND: Final[float] = 0.03
"""The prediction says C4 (R3L minus R3 over all leads) lies within this many points of 0."""
SCREEN_HALF_WIDTH: Final[float] = 0.05
"""If C1's realised half-width exceeds this many points, the experiment is a screen."""
SEED_VARIANCE_KINDS: Final[tuple[str, ...]] = ("independent", "paired")

Verdict = Literal["supported", "partly supported", "refuted", "inconclusive"]


@dataclass
class ArmBlocks:
    """One arm's sums of a per-row loss, per origin-month block, for one series and row set.

    Attributes:
        months: The blocks' origin months, sorted.
        counts: The rows of each block, shape (blocks,).
        full: The sum of the loss of the average of every seed, per block.
        leave_out: The sum of the loss of the average of every seed but one, shape
            (seeds, blocks); row `i` leaves seed `seeds[i]` out.
        single: The sum of the loss of each single seed, shape (seeds, blocks).
        seeds: The seeds, in the order of the rows of `leave_out` and `single`.
    """

    months: list[str]
    counts: np.ndarray
    full: np.ndarray
    leave_out: np.ndarray
    single: np.ndarray
    seeds: list[int]

    @property
    def rows(self) -> float:
        """Return the number of rows over all blocks."""
        return float(self.counts.sum())

    def mean(self) -> float:
        """Return the loss of the all-seed average over all rows."""
        return float(self.full.sum() / self.counts.sum())


def family_t(*, blocks: int, contrasts: int = N_CONTRASTS) -> float:
    """Return the two-sided Bonferroni quantile of Student's t on `blocks - 1` degrees of freedom.

    Args:
        blocks: The number of origin-month blocks.
        contrasts: The number of contrasts in the family.

    Returns:
        The quantile at `1 - FAMILY_ALPHA / contrasts / 2`; for 8 blocks and 5 contrasts, the
        two-sided 99% quantile on 7 degrees of freedom.
    """
    return float(stats.t.ppf(1 - FAMILY_ALPHA / contrasts / 2, df=blocks - 1))


def bootstrap_variance(
    *, values: np.ndarray, counts: np.ndarray, resamples: int = RESAMPLES
) -> dict[str, float]:
    """Resample whole blocks and return the variance and 95% bounds of the mean per row.

    Args:
        values: The sum over each block's rows of the per-row value, shape (blocks,).
        counts: The rows of each block.
        resamples: How many resamples to draw.

    Returns:
        The variance of the resampled mean (with `ddof=1`, no rescaling), and its 2.5th and 97.5th
        percentiles.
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
    *, a: ArmBlocks, b: ArmBlocks, seed_variance: str, t: float, resamples: int = RESAMPLES
) -> dict[str, Any]:
    """Return the loss of arm `a` minus the loss of arm `b`, with the pre-registered interval.

    The two arms must hold the same rows in every block. The bootstrap variance is that of the
    all-seed averages' per-row contrast. The seed variance is a delete-one-seed jackknife, computed
    two ways. With `independent`, each arm's seed is left out on its own and the two jackknife
    variances add, which is the reading for arms whose seeds are paired arbitrarily. With `paired`,
    the seed with the same index is left out of both arms, which is the reading for arms that
    share a first training step at each seed. The one named by `seed_variance` goes into the
    interval, and both are returned.

    Args:
        a: The first arm's block sums.
        b: The second arm's block sums.
        seed_variance: `independent` or `paired`: which jackknife variance sets the interval.
        t: The quantile that multiplies the root of the summed variances.
        resamples: Bootstrap resamples.

    Returns:
        The point estimate, both variances, the half-width, the bounds, and the row count.

    Raises:
        ValueError: If the arms hold different blocks, rows, or seeds, or `seed_variance` is
            not one of `SEED_VARIANCE_KINDS`.
    """
    if seed_variance not in SEED_VARIANCE_KINDS:
        msg = f"seed_variance is one of {SEED_VARIANCE_KINDS}, not {seed_variance}"
        raise ValueError(msg)
    if a.months != b.months or not np.array_equal(a.counts, b.counts) or a.seeds != b.seeds:
        msg = "the two arms hold different blocks, rows, or seeds"
        raise ValueError(msg)
    total = a.rows
    point = float((a.full - b.full).sum() / total)
    boot = bootstrap_variance(values=a.full - b.full, counts=a.counts, resamples=resamples)
    paired = jackknife_variance(thetas=(a.leave_out - b.leave_out).sum(axis=1) / total)
    independent = jackknife_variance(thetas=a.leave_out.sum(axis=1) / total) + jackknife_variance(
        thetas=b.leave_out.sum(axis=1) / total
    )
    seed = independent if seed_variance == "independent" else paired
    half = t * math.sqrt(boot["variance"] + seed)
    paired_half = t * math.sqrt(boot["variance"] + paired)
    independent_half = t * math.sqrt(boot["variance"] + independent)
    return {
        "point": point,
        "variance_bootstrap": boot["variance"],
        "variance_seed": seed,
        "variance_seed_independent": independent,
        "variance_seed_paired": paired,
        "seed_variance": seed_variance,
        "t": t,
        "half_width": half,
        "half_width_if_independent": independent_half,
        "half_width_if_paired": paired_half,
        "lower": point - half,
        "upper": point + half,
        "bootstrap_lower_95": boot["lower_95"],
        "bootstrap_upper_95": boot["upper_95"],
        "n_blocks": len(a.counts),
        "rows": int(total),
        "per_block": ((a.full - b.full) / a.counts).tolist(),
        "months": a.months,
    }


def paired_interval(*, values: np.ndarray, counts: np.ndarray) -> dict[str, float]:
    """Return the mean per row of a per-block paired difference and its month-block 95% bounds.

    Used for the climatological-weather readout, which has no seed variance.

    Args:
        values: The sum over each block's rows of (climatology's loss minus the real forecast's).
        counts: The rows of each block.

    Returns:
        The point, and the 2.5th and 97.5th percentiles of the resampled mean per row.
    """
    boot = bootstrap_variance(values=values, counts=counts)
    return {
        "point": float(values.sum() / counts.sum()),
        "lower_95": boot["lower_95"],
        "upper_95": boot["upper_95"],
    }


def moves(*, lower: float, upper: float) -> bool:
    """Return True when an arm "moves": the 95% interval of climatology minus real excludes 0."""
    return lower > 0 or upper < 0


def hypothesis_verdict(*, c1: dict[str, Any], c3: dict[str, Any]) -> Verdict:
    """Apply the verdict map to C1 and C3 at series 28 on the selection months.

    Supported if C1's lower bound is above 0 and C3's point estimate is above 0; partly supported if
    C1's lower bound is above 0 and C3's point estimate is at or below 0; refuted if C1's upper
    bound is below 0; inconclusive otherwise.
    """
    if c1["lower"] > 0:
        return "supported" if c3["point"] > 0 else "partly supported"
    if c1["upper"] < 0:
        return "refuted"
    return "inconclusive"


def screen_applies(*, c1: dict[str, Any]) -> bool:
    """Return True when C1's realised half-width exceeds `SCREEN_HALF_WIDTH` points."""
    return bool(c1["half_width"] > SCREEN_HALF_WIDTH)


def final_verdict(*, c1: dict[str, Any], c3: dict[str, Any]) -> dict[str, Any]:
    """Return the mechanical verdict, the screen rule, and the verdict after the screen rule.

    When the screen rule applies, the verdict cannot be better than inconclusive, so a mechanical
    `supported` or `partly supported` becomes `inconclusive`. A `refuted` stays, because a
    refutation is not a better verdict than inconclusive and cannot arise from a wide interval
    unless the point lies far below zero.

    Args:
        c1: The deciding contrast's summary (point, interval, and half-width).
        c3: The contrast of the ENS-only arm against the long-history arm.

    Returns:
        The mechanical verdict, whether the screen applies, the reported verdict, and the
        prediction checks (C1's upper bound against the predicted +0.05, C3's sign).
    """
    mechanical = hypothesis_verdict(c1=c1, c3=c3)
    screen = screen_applies(c1=c1)
    reported = (
        "inconclusive" if screen and mechanical in {"supported", "partly supported"} else mechanical
    )
    return {
        "mechanical": mechanical,
        "screen": screen,
        "screen_half_width": SCREEN_HALF_WIDTH,
        "c1_half_width": c1["half_width"],
        "reported": reported,
        "prediction_fails": bool(c1["upper"] < PREDICTED_C1),
        "c1_point_against_predicted": c1["point"] - PREDICTED_C1,
        "c3_point_above_zero": bool(c3["point"] > 0),
    }


def ship_rule(
    *,
    c5_28: dict[str, Any],
    c5_27: dict[str, Any],
    c4_28: dict[str, Any],
    c4_27: dict[str, Any],
    crps_sum: dict[str, float],
) -> dict[str, Any]:
    """Apply the ship rule on the selection months.

    Arm O replaces R3 only if C5's upper bound at series 28 is below 0 and C5's point estimate at
    series 27 is at or below 0. Arm R3L replaces R3 only if C4's upper bound at series 28 is below
    0 and C4's point estimate at series 27 is at or below 0. If both qualify, the arm with the
    lower CRPS summed over the two series ships.

    Args:
        c5_28: C5 at series 28.
        c5_27: C5 at series 27.
        c4_28: C4 at series 28.
        c4_27: C4 at series 27.
        crps_sum: Each arm's all-lead CRPS on the selection months, summed over the two series.

    Returns:
        Whether each arm qualifies, and the arm that ships (`R3` if neither qualifies).
    """
    o_qualifies = bool(c5_28["upper"] < 0 and c5_27["point"] <= 0)
    r3l_qualifies = bool(c4_28["upper"] < 0 and c4_27["point"] <= 0)
    if o_qualifies and r3l_qualifies:
        ships = "O" if crps_sum["O"] < crps_sum["R3L"] else "R3L"
    elif o_qualifies:
        ships = "O"
    elif r3l_qualifies:
        ships = "R3L"
    else:
        ships = "R3"
    return {
        "O_qualifies": o_qualifies,
        "R3L_qualifies": r3l_qualifies,
        "ships": ships,
        "crps_sum": crps_sum,
    }
