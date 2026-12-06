# ruff: noqa: E501
"""Experiment 759: the paired contrasts, the noise check, and the verdict rule, on per-cell sums.

The scorer (`e00759_score.py`) reduces each arm at each refit to small sums, one per (Primary,
7-day block) cell, so every statistic here works on those sums and never on rows.

**A counted contrast** is the difference of two arms' 10-seed served CRPS, pooled over the rows of a
group of Primaries and over the development refits. `ContrastInput` holds, per refit, the sum of the
per-row contrast (`totals`), the row count (`counts`), the same sum for each delete-one-seed served
forecast (`jack`, shape refits by seeds), and the sums per 7-day block (`block_totals`,
`block_counts`).

- The point is `sum(totals) / sum(counts)`.
- The data standard error is the standard deviation of that ratio over resamples of the refit
  months, drawn with replacement (`RESAMPLES` of them, seed `BOOTSTRAP_SEED`).
- The seed variance is `(n - 1) / n * sum((theta_k - mean(theta)) ** 2)` over the `n` paired
  delete-one-seed contrasts `theta_k`.
- The half-width is `Z_COUNTED * sqrt(se ** 2 + variance)`. A second, non-deciding half-width
  multiplies the month-block variance by `MONTH_INFLATION` (8/7) before the seed variance is added.
- The 7-day-block reading resamples the 7-day blocks within each refit instead of the months.

`verdict_conditions` and `verdict_row` apply the eleven rows of the plan's decision rule in order.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import e00759_common as paths
import numpy as np
from scipy import stats

LABEL_ROBUSTNESS: Final[str] = "robustness, not level following"
LABEL_CONFOUNDED: Final[str] = "gain of undetermined source, L3 confounded by target noise"
LABEL_EIGHT_ONLY: Final[str] = "gain at the eight only"
LABEL_HARM: Final[str] = "harm at a Primary"
VERDICT_NAMES: Final[tuple[str, ...]] = (
    "failed",
    "not supported (futility)",
    "refuted",
    "refuted at the eight",
    "supported",
    "small gain",
    "partly supported",
    "partly supported",
    "partly supported",
    "not supported",
    "inconclusive",
)
"""The verdict of each of the eleven rows, in order (index 0 is row 1)."""


@dataclass(frozen=True)
class ContrastInput:
    """Per-refit sums of one paired contrast over a group of Primaries."""

    totals: np.ndarray
    """(refits,): the sum of the per-row contrast of the 10-seed served forecast."""
    counts: np.ndarray
    """(refits,): the number of rows."""
    jack: np.ndarray
    """(refits, seeds): the same sum when seed k is deleted from both arms."""
    block_totals: list[np.ndarray] = field(default_factory=list)
    """Per refit, the sum of the per-row contrast in each 7-day block."""
    block_counts: list[np.ndarray] = field(default_factory=list)


def month_block_draws(
    *, n_refits: int, resamples: int = paths.RESAMPLES, seed: int = paths.BOOTSTRAP_SEED
) -> np.ndarray:
    """Return `resamples` draws, with replacement, of the refit months, shape (resamples, n_refits)."""
    return np.random.default_rng(seed).integers(0, n_refits, size=(resamples, n_refits))


def month_block_se(*, inp: ContrastInput, draws: np.ndarray) -> float:
    """Return the standard deviation over resamples of the pooled contrast (refit months drawn)."""
    pooled = inp.totals[draws].sum(axis=1) / inp.counts[draws].sum(axis=1)
    return float(pooled.std(ddof=1))


def seven_day_block_se(
    *, inp: ContrastInput, resamples: int = paths.RESAMPLES, seed: int = paths.BOOTSTRAP_SEED
) -> float:
    """Return the standard deviation of the pooled contrast over resamples of the 7-day blocks.

    The blocks are drawn with replacement within each refit, so every refit keeps its block count.
    """
    generator = np.random.default_rng(seed)
    total = np.zeros(resamples)
    count = np.zeros(resamples)
    for block_totals, block_counts in zip(inp.block_totals, inp.block_counts, strict=True):
        n = len(block_totals)
        counts = np.zeros((resamples, n))
        drawn = generator.integers(0, n, size=(resamples, n))
        np.add.at(counts, (np.arange(resamples)[:, None], drawn), 1.0)
        total += counts @ block_totals
        count += counts @ block_counts
    return float((total / count).std(ddof=1))


def seed_variance(*, inp: ContrastInput) -> float:
    """Return the delete-one-seed jackknife variance of the pooled contrast."""
    theta = inp.jack.sum(axis=0) / inp.counts.sum()
    n = len(theta)
    return float((n - 1) / n * ((theta - theta.mean()) ** 2).sum())


def paired_contrast(
    *,
    inp: ContrastInput,
    draws: np.ndarray,
    z: float = paths.Z_COUNTED,
    inflation: float = paths.MONTH_INFLATION,
    with_blocks: bool = True,
) -> dict[str, float]:
    """Return the point, standard errors, seed variance, and intervals of one counted contrast.

    Args:
        inp: The contrast's sums.
        draws: The month-block draws of `month_block_draws`.
        z: The normal quantile of the interval (98.33% two-sided by default).
        inflation: The factor on the month-block variance of the non-deciding interval.
        with_blocks: Whether to compute the 7-day-block reading.

    Returns:
        The point, `se_month`, `var_seed`, `half`, `lower`, `upper`, the inflated `half_inflated`,
        `lower_inflated`, `upper_inflated`, and, with blocks, `se_block`, `half_block`,
        `lower_block`, and `upper_block`.
    """
    point = float(inp.totals.sum() / inp.counts.sum())
    se = month_block_se(inp=inp, draws=draws)
    variance = seed_variance(inp=inp)
    half = z * float(np.sqrt(se**2 + variance))
    half_inflated = z * float(np.sqrt(inflation * se**2 + variance))
    out = {
        "point": point,
        "se_month": se,
        "var_seed": variance,
        "half": half,
        "lower": point - half,
        "upper": point + half,
        "half_inflated": half_inflated,
        "lower_inflated": point - half_inflated,
        "upper_inflated": point + half_inflated,
    }
    if with_blocks and inp.block_totals:
        se_block = seven_day_block_se(inp=inp)
        half_block = z * float(np.sqrt(se_block**2 + variance))
        out |= {
            "se_block": se_block,
            "half_block": half_block,
            "lower_block": point - half_block,
            "upper_block": point + half_block,
        }
    return out


def holm_intervals(
    *, points: Sequence[float], standard_errors: Sequence[float], alpha: float = paths.Z_HOLM_BASE
) -> list[dict[str, float]]:
    """Return Holm-adjusted two-sided intervals and p-values of several contrasts.

    The contrasts are ranked by their unadjusted two-sided p-value, smallest first. The contrast of
    rank `i` (from 0) of `m` gets the critical level `alpha / (m - i)` and the adjusted p-value
    `max over ranks up to i of (m - rank) * p`, capped at 1. Its interval is the point plus or minus
    the normal quantile of that level times the standard error.

    Args:
        points: Each contrast's point estimate.
        standard_errors: Each contrast's standard error (data and seed variance combined).
        alpha: The familywise level.

    Returns:
        One dict per contrast, in the input order, with `p`, `p_holm`, `lower`, and `upper`.
    """
    point = np.asarray(points, dtype=np.float64)
    se = np.asarray(standard_errors, dtype=np.float64)
    m = len(point)
    p = 2.0 * stats.norm.sf(np.abs(point) / se)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    out: list[dict[str, float]] = [{} for _ in range(m)]
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * float(p[i]))
        adjusted[i] = min(running, 1.0)
        level = alpha / (m - rank)
        half = float(stats.norm.isf(level / 2.0)) * float(se[i])
        out[i] = {
            "p": float(p[i]),
            "p_holm": float(adjusted[i]),
            "lower": float(point[i] - half),
            "upper": float(point[i] + half),
        }
    return out


# --- the noise check ----------------------------------------------------------------------------


def mean_width(*, q: np.ndarray) -> float:
    """Return the mean q05-to-q95 width of forecasts, in the units of `q` (shape rows by 11)."""
    return float((q[:, 9] - q[:, 1]).mean())


def noise_check(*, width_p1p: float, width_p1: float) -> dict[str, float | bool]:
    """Return the placebo's noise check: whether P1P's bands are wider than P1's beyond the limit.

    Args:
        width_p1p: P1P's mean q05-to-q95 width, in points of capacity.
        width_p1: P1's mean width.

    Returns:
        `difference` (P1P minus P1) and `confounded`, true when the difference exceeds
        `NOISE_WIDTH_LIMIT`.
    """
    difference = float(width_p1p - width_p1)
    return {"difference": difference, "confounded": difference > paths.NOISE_WIDTH_LIMIT}


# --- the verdict --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    """A contrast's point and interval ends, in points of capacity."""

    point: float
    lower: float
    upper: float

    @property
    def resolves(self) -> bool:
        """Return whether the upper bound is below 0."""
        return self.upper < 0.0


def read_blockers() -> tuple[bool, bool]:
    """Return `(gate_failed, futility)` from the data folder's `gate.json` and `scores/interim.json`.

    The gate failed when `gate.json` exists and did not pass. Futility fired when `interim.json`
    exists with `fired` true. A missing file counts as neither.
    """
    gate = paths.read_gate()
    interim = paths.SCORE_DIR / "interim.json"
    futility = interim.exists() and bool(json.loads(interim.read_text()).get("fired"))
    return gate is not None and not gate.get("passed", False), futility


def verdict_conditions(
    *,
    l1: Interval,
    l2: Interval,
    l3: Interval,
    confounded: bool,
    sealed_l1: float,
    sealed_l2: float,
    max_primary_point: float,
    gate_failed: bool = False,
    futility: bool = False,
) -> list[bool]:
    """Return, for each of the plan's eleven rows in order, whether its condition holds.

    Row 11 always holds. `l3_clear` is "L3's point is below 0 and L3 is not confounded".
    """
    l3_clear = l3.point < 0.0 and not confounded
    harm = max_primary_point > paths.PRIMARY_HARM
    base = l1.resolves and not (l2.lower > 0.0) and l3_clear and sealed_l1 < 0.0 and not harm
    band = paths.NOT_SUPPORTED_BAND
    return [
        gate_failed,
        futility,
        l1.lower > 0.0,
        l2.lower > 0.0,
        base and l1.point <= -paths.G_PORT,
        base and -paths.G_PORT < l1.point < 0.0,
        l1.resolves
        and not (l2.lower > 0.0)
        and sealed_l1 < 0.0
        and (confounded or l3.point >= 0.0),
        (not l1.resolves) and l2.resolves and l3_clear and sealed_l2 < 0.0,
        l1.resolves and l3_clear and sealed_l1 < 0.0 and harm,
        (not l1.resolves)
        and (not l2.resolves)
        and -band <= l1.lower
        and l1.upper <= band
        and -band <= l2.lower
        and l2.upper <= band,
        True,
    ]


def verdict_row(
    *,
    l1: Interval,
    l2: Interval,
    l3: Interval,
    confounded: bool,
    sealed_l1: float,
    sealed_l2: float,
    max_primary_point: float,
    gate_failed: bool = False,
    futility: bool = False,
) -> tuple[int, str]:
    """Return the first applicable row (1 to 11) and its verdict label.

    Row 7 carries one of two labels: `LABEL_ROBUSTNESS`, or `LABEL_CONFOUNDED` when L3 is confounded.
    Rows 8 and 9 carry `LABEL_EIGHT_ONLY` and `LABEL_HARM`.
    """
    conditions = verdict_conditions(
        l1=l1, l2=l2, l3=l3, confounded=confounded, sealed_l1=sealed_l1, sealed_l2=sealed_l2,
        max_primary_point=max_primary_point, gate_failed=gate_failed, futility=futility,
    )  # fmt: skip
    row = conditions.index(True) + 1
    label = VERDICT_NAMES[row - 1]
    if row == 7:
        label = f"{label}: {LABEL_CONFOUNDED if confounded else LABEL_ROBUSTNESS}"
    elif row == 8:
        label = f"{label}: {LABEL_EIGHT_ONLY}"
    elif row == 9:
        label = f"{label}: {LABEL_HARM}"
    return row, label
