"""Experiment 760: the contrast arithmetic and the decision rules (pure NumPy).

Everything works on per-origin-month block sums, so the scorer totals each fold once. The counted
interval of a contrast is the point estimate plus or minus `Z_COUNTED` times the square root of the
sum of two variances: the month-block bootstrap variance of the per-row contrast of the
seed-averaged forecasts, and the delete-one-seed jackknife variance. A Student t interval on
`blocks - 1` degrees of freedom is returned beside it as a sensitivity reading and decides nothing.

The functions import nothing from experiment 740's closure, so the tests import them on their own.
"""

import math
from typing import Any, Final, Literal

import e00751_stats as s751  # ty: ignore[unresolved-import]
import numpy as np
from scipy import stats

ArmBlocks = s751.ArmBlocks
jackknife_variance = s751.jackknife_variance

N_CONTRASTS: Final[int] = 4
FAMILY_ALPHA: Final[float] = 0.05
Z_COUNTED: Final[float] = 2.4977054744
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261205
RL_SERIES_27_LIMIT: Final[float] = 0.05
"""RL's series 27 point estimate (RL minus R) must be below this many points to ship RL."""
RZ_MARGIN: Final[float] = 0.12
"""RZ is non-inferior if C4's upper bound is at most this many points."""
AUDIT_POINTS: Final[float] = 2.0
"""An arm worse than arm R by more than this on one development fold triggers an audit."""
SEED_VARIANCE_KINDS: Final[tuple[str, ...]] = ("independent", "paired")

Verdict = Literal["supported", "refuted", "inconclusive"]
Reading = Literal["recommended", "pooling kept", "inconclusive"]


def z_counted() -> float:
    """Return the two-sided 98.75% normal quantile that the counted intervals use."""
    return float(stats.norm.ppf(1 - FAMILY_ALPHA / N_CONTRASTS / 2))


def t_quantile(*, blocks: int) -> float:
    """Return the same level's Student t quantile on `blocks - 1` degrees of freedom (reported)."""
    return float(stats.t.ppf(1 - FAMILY_ALPHA / N_CONTRASTS / 2, df=blocks - 1))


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


def contrast(
    *, a: Any, b: Any, seed_variance: str, resamples: int = RESAMPLES, z: float = Z_COUNTED
) -> dict[str, Any]:
    """Return the loss of arm `a` minus the loss of arm `b`, with the counted and the t interval.

    Args:
        a: The first arm's `ArmBlocks`.
        b: The second arm's `ArmBlocks`.
        seed_variance: `paired` (the seed with the same index is left out of both arms, for arms
            that share stage 1) or `independent` (each arm's jackknife variance is summed).
        resamples: Bootstrap resamples.
        z: The multiplier of the counted interval.

    Returns:
        The point estimate, the variances, the counted bounds (`lower`, `upper`), the t bounds, and
        the per-block contrasts.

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
    spread = math.sqrt(boot["variance"] + seed)
    t = t_quantile(blocks=len(a.counts))
    return {
        "point": point,
        "variance_bootstrap": boot["variance"],
        "variance_seed": seed,
        "variance_seed_independent": independent,
        "variance_seed_paired": paired,
        "seed_variance": seed_variance,
        "z": z,
        "half_width": z * spread,
        "lower": point - z * spread,
        "upper": point + z * spread,
        "t": t,
        "t_lower": point - t * spread,
        "t_upper": point + t * spread,
        "bootstrap_lower_95": boot["lower_95"],
        "bootstrap_upper_95": boot["upper_95"],
        "n_blocks": len(a.counts),
        "rows": int(total),
        "per_block": ((a.full - b.full) / a.counts).tolist(),
        "months": a.months,
    }


# --- decision rules -----------------------------------------------------------------------------


def verdict(*, c1: dict[str, Any]) -> Verdict:
    """Return the experiment's verdict, read on C1: supported, refuted, or inconclusive.

    Supported if C1's upper bound is below 0, refuted if its lower bound is above 0. A bound equal
    to 0 is neither below nor above it.
    """
    if c1["upper"] < 0:
        return "supported"
    if c1["lower"] > 0:
        return "refuted"
    return "inconclusive"


def rl_ship(
    *, c1: dict[str, Any], rl27_point: float, sealed28_point: float | None
) -> dict[str, Any]:
    """Return RL's ship rule: C1's upper bound below 0, series 27 below +0.05, and sealed below 0.

    `sealed28_point` is None before the sealed block is scored; the rule then holds pending.
    """
    development = bool(c1["upper"] < 0 and rl27_point < RL_SERIES_27_LIMIT)
    sealed_ok = None if sealed28_point is None else bool(sealed28_point < 0)
    return {
        "development_conditions": development,
        "sealed_veto": None if sealed_ok is None else not sealed_ok,
        "ships": None if sealed_ok is None else bool(development and sealed_ok),
    }


def rg_rule(*, c2: dict[str, Any], c3: dict[str, Any]) -> Reading:
    """Return RG's reading: recommended, pooling kept, or inconclusive (pooling kept as well).

    Recommended only if both point estimates are below 0 and at least one upper bound is below 0;
    pooling is kept if either interval lies wholly above 0; otherwise inconclusive.
    """
    if c2["point"] < 0 and c3["point"] < 0 and (c2["upper"] < 0 or c3["upper"] < 0):
        return "recommended"
    if c2["lower"] > 0 or c3["lower"] > 0:
        return "pooling kept"
    return "inconclusive"


def rz_rule(*, c4: dict[str, Any]) -> bool:
    """Return True if RZ is non-inferior: C4's upper bound is at most +0.12 points."""
    return bool(c4["upper"] <= RZ_MARGIN)


def climatology_stop(
    *, arm_dev_crps: dict[str, float], clim_dev_crps: dict[str, float]
) -> list[str]:
    """Return the `arm series` cells where an arm's CRPS exceeds the climatology's (stop if any).

    Both mappings are keyed by series over all development rows of the 10-seed average.
    """
    return [f"{series}" for series, value in arm_dev_crps.items() if value > clim_dev_crps[series]]


def audit_folds(*, arm_fold: dict[str, float], r_fold: dict[str, float]) -> list[str]:
    """Return the folds where an arm's CRPS exceeds arm R's by more than `AUDIT_POINTS` points."""
    return [m for m, v in arm_fold.items() if v - r_fold[m] > AUDIT_POINTS]
