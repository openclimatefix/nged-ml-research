# ruff: noqa: E501
"""Survival curves for shift durations, the survival ratio, the age rule A1, and the soft inputs.

The survival ratio is one formula, in days: `p(a, h) = S(a + h) / S(a)`, where `a` is the age of the
shift at the contract origin, `h` is the lead after the contract origin, and `S` is the survival
function of shift durations. `ratio` computes it for a fitted curve and `hazard_ratio` for the 10
daily hazards of the learned arm LR. Nothing here imports torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Protocol

import e00738_common as common
import numpy as np
from scipy import optimize, stats

FAMILIES: Final[dict[str, stats.rv_continuous]] = {
    "expon": stats.expon,
    "weibull": stats.weibull_min,
    "lognorm": stats.lognorm,
    "loglogistic": stats.fisk,
}
"""The four candidate families, as in experiment 652."""
SHORT_DAYS: Final[tuple[int, int]] = (3, 14)
LONG_DAYS: Final[tuple[int, int]] = (28, 112)
SHORT_SHARE: Final[float] = 0.5


class SurvivalFunction(Protocol):
    """Anything with a survival function of the duration in days."""

    def sf(self, t: np.ndarray) -> np.ndarray:
        """Return P(duration > t) for `t` in days."""
        ...


@dataclass(frozen=True)
class Curve:
    """A fitted duration distribution.

    Attributes:
        family: A key of `FAMILIES`.
        params: The shape parameters (none, or one), then the location 0, then the scale.
        nll: The negative log-likelihood of the durations it was fitted to.
    """

    family: str
    params: tuple[float, ...]
    nll: float

    def sf(self, t: np.ndarray) -> np.ndarray:
        """Return P(duration > t), with t in days."""
        return FAMILIES[self.family].sf(np.asarray(t, dtype=float), *self.params)


@dataclass(frozen=True)
class EmpiricalCurve:
    """The empirical survival function of drawn durations: a step function, no parametric family.

    Attributes:
        durations: The drawn durations in days, sorted ascending. They come from the training
            worlds' generator, never from the real record.
    """

    durations: tuple[float, ...]

    @staticmethod
    def of(*, durations_days: np.ndarray) -> EmpiricalCurve:
        """Return the curve of a set of durations."""
        d = np.sort(np.asarray(durations_days, dtype=float))
        assert d.size > 0
        return EmpiricalCurve(durations=tuple(float(v) for v in d))

    def sf(self, t: np.ndarray) -> np.ndarray:
        """Return the share of durations above `t` (days)."""
        d = np.asarray(self.durations)
        return 1.0 - np.searchsorted(d, np.asarray(t, dtype=float), side="right") / d.size


def curve_record(*, curve: Curve | EmpiricalCurve) -> dict:
    """Return a curve as plain data for a state file or a log."""
    if isinstance(curve, EmpiricalCurve):
        return {"family": "empirical", "durations": list(curve.durations)}
    return {"family": curve.family, "params": list(curve.params), "nll": curve.nll}


def curve_from_record(*, record: dict) -> Curve | EmpiricalCurve:
    """Return the curve that `curve_record` described."""
    if record["family"] == "empirical":
        return EmpiricalCurve(durations=tuple(float(v) for v in record["durations"]))
    return Curve(family=record["family"], params=tuple(record["params"]), nll=float(record["nll"]))


@dataclass(frozen=True)
class GeneratorCurve:
    """The true survival function of the training generator's drawn durations."""

    def sf(self, t: np.ndarray) -> np.ndarray:
        """Return P(duration > t): a mixture of two uniform ranges of whole days."""
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t)
        for share, (lo, hi) in ((SHORT_SHARE, SHORT_DAYS), (1.0 - SHORT_SHARE, LONG_DAYS)):
            n = hi - lo + 1
            # the number of integer days d in [lo, hi] with d > t
            above = np.clip(hi - np.maximum(np.floor(t), lo - 1), 0, n)
            out += share * above / n
        return out


def fit_curve(*, durations_days: np.ndarray) -> Curve:
    """Return the best of the four families by likelihood, fitted to drawn durations.

    The durations are the generator's drawn (unclipped) durations of every shift, so the fit is not
    biased towards short shifts by clipping at the window edge.

    Args:
        durations_days: Drawn durations in days, all positive.

    Returns:
        The curve with the lowest negative log-likelihood.
    """
    d = np.asarray(durations_days, dtype=float)
    assert d.size > 0
    assert bool((d > 0).all()), "a duration is not positive"
    best: Curve | None = None
    for name, dist in FAMILIES.items():
        n_par = 0 if name == "expon" else 1

        def nll(theta: np.ndarray, dist: stats.rv_continuous = dist, n_par: int = n_par) -> float:
            shape = np.exp(theta[:n_par]) if n_par else ()
            return -float(dist.logpdf(d, *shape, 0.0, np.exp(theta[n_par])).sum())

        r = optimize.minimize(
            nll, x0=np.r_[np.zeros(n_par), np.log(d.mean())], method="Nelder-Mead"
        )
        par = (*(float(v) for v in np.exp(r.x[:n_par])), 0.0, float(np.exp(r.x[n_par])))
        if best is None or r.fun < best.nll:
            best = Curve(family=name, params=par, nll=float(r.fun))
    assert best is not None
    return best


def ratio(*, curve: SurvivalFunction, age_days: np.ndarray, lead_days: np.ndarray) -> np.ndarray:
    """Return p(a, h) = S(a + h) / S(a), floored in the denominator and clipped to 0 to 1.

    Args:
        curve: The survival function.
        age_days: The age of the shift at the contract origin, in days.
        lead_days: The lead after the contract origin, in days (broadcast against the age).

    Returns:
        The chance that the shift is still on at the lead.
    """
    a = np.asarray(age_days, dtype=float)
    h = np.asarray(lead_days, dtype=float)
    p = curve.sf(a + h) / np.maximum(curve.sf(a), common.SURVIVAL_FLOOR)
    return np.clip(p, 0.0, 1.0)


def curve_error(*, curve: SurvivalFunction) -> dict[float, float]:
    """Return the absolute error of the fitted S against the generator's true S at the checkpoints.

    Args:
        curve: The fitted curve.

    Returns:
        The error at each of `CURVE_ERROR_DAYS`.
    """
    t = np.array(common.CURVE_ERROR_DAYS)
    err = np.abs(curve.sf(t) - GeneratorCurve().sf(t))
    return {float(a): float(b) for a, b in zip(t, err, strict=True)}


def curve_error_ok(*, curve: SurvivalFunction) -> bool:
    """Return whether the largest curve error is under `CURVE_ERROR_MAX`."""
    return max(curve_error(curve=curve).values()) < common.CURVE_ERROR_MAX


def daily_hazards(*, curve: SurvivalFunction, n_days: int = common.N_HAZARDS) -> np.ndarray:
    """Return the `n_days` daily hazards that reproduce `curve` at whole days.

    Hazard `d` is `-log(S(d + 1) / S(d))`, so the product of daily survival terms equals `S` at
    every whole day up to `n_days`.

    Args:
        curve: The survival function.
        n_days: How many daily hazards.

    Returns:
        A non-negative array of length `n_days`.
    """
    t = np.arange(n_days + 1, dtype=float)
    s = np.maximum(curve.sf(t), 1e-12)
    return np.maximum(-np.log(s[1:] / s[:-1]), 0.0)


def cumulative_hazard(*, hazards: np.ndarray, t_days: np.ndarray) -> np.ndarray:
    """Return H(t), the sum of each day's hazard times the share of that day before `t`.

    Days after the last hazard continue at the last hazard (the floor of the learned curve).

    Args:
        hazards: The daily hazards, length `N_HAZARDS`.
        t_days: Times in days after the shift began.

    Returns:
        H(t), with the shape of `t_days`.
    """
    t = np.asarray(t_days, dtype=float)
    days = np.arange(len(hazards), dtype=float)
    share = np.clip(t[..., None] - days, 0.0, 1.0)
    tail = np.maximum(t - len(hazards), 0.0) * hazards[-1]
    return (share * hazards).sum(axis=-1) + tail


def hazard_ratio(*, hazards: np.ndarray, age_days: np.ndarray, lead_days: np.ndarray) -> np.ndarray:
    """Return p(a, h) for a curve given by daily hazards, with the same floor as `ratio`.

    Args:
        hazards: The daily hazards, length `N_HAZARDS`.
        age_days: The age of the shift at the contract origin.
        lead_days: The lead after the contract origin, in days.

    Returns:
        The chance that the shift is still on at the lead.
    """
    a = np.asarray(age_days, dtype=float)
    s_a = np.exp(-cumulative_hazard(hazards=hazards, t_days=a))
    s_ah = np.exp(
        -cumulative_hazard(hazards=hazards, t_days=a + np.asarray(lead_days, dtype=float))
    )
    return np.clip(s_ah / np.maximum(s_a, common.SURVIVAL_FLOOR), 0.0, 1.0)


def noise_unit(*, row_means: np.ndarray) -> float:
    """Return 1.4826 times the median absolute deviation of the daily differences of row means.

    Args:
        row_means: Daily mean standardised power over the fold's training window.

    Returns:
        The noise unit of A1.
    """
    d = np.diff(row_means[np.isfinite(row_means)])
    assert d.size > 0
    return float(common.MAD_TO_SD * np.median(np.abs(d - np.median(d))))


def row_summaries(*, hist_power: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean of the visible half-hours of each history row, and whether the row has any.

    Args:
        hist_power: Standardised history power, shape (..., 14, 48); 0 where not visible.
        visible: Whether each half-hour is visible, same shape.

    Returns:
        The row means (0 where no half-hour is visible) and the presence flags, each (..., 14).
    """
    n = visible.sum(axis=-1)
    total = np.where(visible, hist_power, 0.0).sum(axis=-1)
    present = n > 0
    return np.where(present, total / np.maximum(n, 1), 0.0), present


def age_rule_a1(
    *, hist_power: np.ndarray, visible: np.ndarray, noise: float, z: float | None = None
) -> np.ndarray:
    """Return the age in days of the shift that A1 sees, 0 where it sees none.

    The reference level is the mean of the oldest 7 history rows. A1 counts the newest consecutive
    rows (ages 2, 3, ...) whose mean differs from the reference by more than 2 noise units. The age
    is the count plus 2. A row with no visible half-hour ends the count, and fewer than 3 reference
    rows with data means that no shift is seen. The threshold is `z` noise units, `A1_Z` by default.

    Args:
        hist_power: Standardised history power, shape (B, 14, 48), newest row first.
        visible: Visibility of each half-hour, same shape.
        noise: The noise unit from `noise_unit`.
        z: The detection threshold in noise units.

    Returns:
        A float array (B,) of ages, 0.0 where no shift is seen.
    """
    means, present = row_summaries(hist_power=hist_power, visible=visible)
    ref_rows = slice(common.N_HISTORY // 2, common.N_HISTORY)
    n_ref = present[:, ref_rows].sum(axis=1)
    reference = np.where(present[:, ref_rows], means[:, ref_rows], 0.0).sum(axis=1) / np.maximum(
        n_ref, 1
    )
    differs = present & (
        np.abs(means - reference[:, None]) > (common.A1_Z if z is None else z) * noise
    )
    # the count of the newest consecutive rows that differ: the cumulative product stops at a gap
    run = np.cumprod(differs, axis=1).sum(axis=1)
    run = np.where(n_ref >= common.A1_MIN_REFERENCE_ROWS, run, 0)
    return np.where(run > 0, run + common.MIN_AGE_DAYS, 0).astype(np.float64)


def auc(*, positive: np.ndarray, negative: np.ndarray) -> float:
    """Return the probability that a random positive score exceeds a random negative one (ties count half)."""
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    both = np.concatenate([positive, negative])
    _, inverse, counts = np.unique(both, return_inverse=True, return_counts=True)
    order = np.argsort(both, kind="stable")
    ranks = np.empty(both.size)
    ranks[order] = np.arange(1, both.size + 1)
    ranks = (np.bincount(inverse, weights=ranks) / counts)[inverse]
    n_p = positive.size
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2) / (n_p * negative.size))


def reference_level(*, means: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return A1's reference level (mean of the oldest 7 history rows with data) and the row count.

    Args:
        means: The row means (..., 14), newest row first.
        present: Whether each row has data.

    Returns:
        The reference level (...,) and the number of reference rows with data (...,).
    """
    ref_rows = slice(common.N_HISTORY // 2, common.N_HISTORY)
    n_ref = present[..., ref_rows].sum(axis=-1)
    level = np.where(present[..., ref_rows], means[..., ref_rows], 0.0).sum(axis=-1) / np.maximum(
        n_ref, 1
    )
    return level, n_ref


def soft_features(*, hist_power: np.ndarray, visible: np.ndarray, noise: float) -> np.ndarray:
    """Return the four soft inputs of the level head and the age head, shape (B, 4).

    The inputs replace A1's hard gate. They are the signed deviation of the mean of the newest 1, 3,
    and 7 history rows from the reference level, each in noise units and clipped to plus or minus 20,
    and the share of the 14 rows that A1 flags at its default threshold `A1_Z`. A row without data
    adds nothing, and fewer than `A1_MIN_REFERENCE_ROWS` reference rows give zeros.

    Args:
        hist_power: Standardised history power (B, 14, 48), newest row first.
        visible: Visibility of each half-hour, same shape.
        noise: The noise unit.

    Returns:
        A float32 array (B, `N_SOFT`).
    """
    means, present = row_summaries(hist_power=hist_power, visible=visible)
    level, n_ref = reference_level(means=means, present=present)
    dev = (means - level[:, None]) / noise
    cols = []
    for k in (1, 3, 7):
        n_k = present[:, :k].sum(axis=1)
        mean_k = np.where(present[:, :k], dev[:, :k], 0.0).sum(axis=1) / np.maximum(n_k, 1)
        cols.append(np.clip(mean_k, -20.0, 20.0))
    flagged = present & (np.abs(dev) > common.A1_Z)
    cols.append(flagged.mean(axis=1))
    out = np.stack(cols, axis=1)
    out = np.where((n_ref >= common.A1_MIN_REFERENCE_ROWS)[:, None], out, 0.0)
    return out.astype(np.float32)


def age_class_of(*, age_days: np.ndarray, in_force: np.ndarray) -> np.ndarray:
    """Return the age class (0 none, 1 to 5 by `AGE_CLASS_EDGES`) of each row.

    Args:
        age_days: Days from the onset of the in-force shift to the origin (any value where none).
        in_force: Whether a shift is in force at the origin.

    Returns:
        An int64 array of class indices in 0 to `N_AGE_CLASSES` - 1.
    """
    cls = 1 + np.searchsorted(
        np.asarray(common.AGE_CLASS_EDGES), np.asarray(age_days), side="right"
    )
    return np.where(in_force, cls, 0).astype(np.int64)


def class_weights(*, counts: np.ndarray) -> np.ndarray:
    """Return the cross-entropy class weights: inverse frequency to a power, scaled to mean one.

    Args:
        counts: The number of training rows of each class (`N_AGE_CLASSES`,).

    Returns:
        Float32 weights; a class without rows gets the largest weight of the others.
    """
    n = np.asarray(counts, dtype=float)
    w = np.where(n > 0, (n.sum() / np.maximum(n, 1.0)) ** common.AGE_CLASS_WEIGHT_POWER, np.nan)
    w = np.where(np.isnan(w), np.nanmax(w), w)
    return (w / w.mean()).astype(np.float32)


def class_ratio_table(
    *, curve: SurvivalFunction, n_leads: int = common.N_TRAIN_LEADS
) -> np.ndarray:
    """Return p(a_k, h) for the five in-force classes at every lead of the scored 48 columns.

    Args:
        curve: The survival function.
        n_leads: The number of zero-based lead days (14).

    Returns:
        An array (5, n_leads, 48): the class, the lead day, and the half-hour column.
    """
    col = np.arange(48, dtype=float)[None, None, :]
    day = np.arange(n_leads, dtype=float)[None, :, None]
    h = (day * 48.0 + col) / 48.0
    a = np.asarray(common.AGE_CLASS_DAYS, dtype=float)[:, None, None]
    return ratio(curve=curve, age_days=a, lead_days=h)


def noise_unit_from_panel(*, z: np.ndarray, cutoff_idx: int) -> float:
    """Return A1's noise unit from the standardised panel of a fold's training window.

    Row means are taken over the 24-hour blocks that start at 12:00 UTC (the blocks of the history
    rows), per Primary. The day-to-day differences of the row means of every Primary are pooled.

    Args:
        z: Standardised power (16, grid), NaN where dropped.
        cutoff_idx: The fold's cutoff; nothing after it is read.

    Returns:
        The noise unit.
    """
    n_days = (cutoff_idx - 24) // common_per_day() - 1
    diffs = []
    for p in range(z.shape[0]):
        blocks = z[p, 24 : 24 + 48 * n_days].reshape(n_days, 48)
        with np.errstate(all="ignore"):
            means = np.nanmean(blocks, axis=1)
        diffs.append(np.diff(means[np.isfinite(means)]))
    return noise_unit(row_means=np.concatenate([np.array([0.0]), np.cumsum(np.concatenate(diffs))]))


def common_per_day() -> int:
    """Return the half-hours in a day."""
    return 48
