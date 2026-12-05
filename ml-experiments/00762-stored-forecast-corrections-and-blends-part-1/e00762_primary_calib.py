"""Experiment 762, test 3: the calibration arithmetic for Primary demand neural net v1 (numpy only).

This module holds every formula of test 3 and imports nothing from another experiment, so its unit
tests run without torch or data. The data loading is in `e00762_primary_inputs.py` and the stages
are in `e00762_primary_run.py`.

**Rows.** A row is one half-hour forecast of one Primary at one origin. The truth `y` and the 11
quantiles are in points of effective capacity. The six signed-MW Primaries are group 0 and the eight
MVA-only Primaries are group 1.

**T1** (cold-night calibration). A row has a weight `w` in [0, 1]: the sun is more than 5 degrees
below the horizon (a calendar fact) and the ensemble-mean forecast 2 m temperature that the network
read at its origin ramps the weight from 0 at 5 degrees Celsius to 1 at 3 degrees Celsius. Every
quantile moves by `w * m`. Each quantile below the median is then pulled away from the shifted
median by `1 + w * (f - 1)`, and the 11 quantiles are sorted. The pair `(f, m)` minimises the mean
CRPS of the adjusted forecast over the rows with `w > 0` of earlier refits, separately per group.

**T2** (experiment 500's rule). Every quantile moves by the median residual (reading minus median)
of the previous 28 days, using only residuals whose valid time is at least 24 hours before the
origin and inside the refit's own forecasts, from the fourth day of the refit month. Each residual
is taken from the forecast with the shortest lead for that valid time.

**Walk-forward.** `fit_t1_for_refit` fits refit k on the rows of refits before k whose valid time
precedes refit k's first origin. `assert_fit_ignores_future` is perturbation check (b) of the plan:
it corrupts everything with a valid time on or after that first origin and requires the fitted pair
to be unchanged. `assert_shift_ignores_recent_readings` is check (a) for T2.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

LEVELS: Final[tuple[float, ...]] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.40,
    0.50,
    0.60,
    0.75,
    0.90,
    0.95,
    0.99,
)
"""The 11 quantile levels of the Primary forecasts."""
TAUS32: Final[np.ndarray] = np.array(LEVELS, dtype=np.float32)
MEDIAN_INDEX: Final[int] = 5
LOWER_COUNT: Final[int] = 5
"""The quantiles below the median are the first 5 columns."""
NIGHT_ELEVATION_DEG: Final[float] = -5.0
"""A row is at night if the sun is more than this many degrees below the horizon."""
RAMP_START_C: Final[float] = 5.0
"""The forecast temperature at which the cold-night weight is 0."""
RAMP_END_C: Final[float] = 3.0
"""The forecast temperature (and below) at which the cold-night weight is 1."""
FACTOR_RANGE: Final[tuple[float, float]] = (1.0, 2.5)
"""The widening factor f is searched between these bounds (f = 1 leaves the lower bands alone)."""
SHIFT_RANGE_POINTS: Final[tuple[float, float]] = (-4.0, 4.0)
"""The shift m is searched between these bounds, in points of effective capacity."""
COARSE_SHIFT_STEP: Final[float] = 0.2
COARSE_FACTOR_STEP: Final[float] = 0.1
FINE_SHIFT_STEP: Final[float] = 0.02
FINE_FACTOR_STEP: Final[float] = 0.02
MIN_FIT_ROWS: Final[int] = 500
"""Fewer cold-night rows than this in the earlier refits leave (f, m) at the identity (1, 0)."""
T2_WINDOW_DAYS: Final[int] = 28
T2_MIN_AGE_HOURS: Final[int] = 24
T2_START_DAY: Final[int] = 4
"""The correction starts on the fourth day of the refit month (the first three days shift by 0)."""
T2_MIN_RESIDUALS: Final[int] = 48
SECONDS_PER_HOUR: Final[int] = 3600
SECONDS_PER_DAY: Final[int] = 86_400


@dataclass(frozen=True)
class T1Params:
    """The fitted pair of test T1 for one group of Primaries."""

    factor: float
    shift: float
    rows: int
    """The number of cold-night rows (weight above 0) that the pair was fitted on."""
    fitted: bool
    """False if there were too few rows and the pair is the identity (1, 0)."""

    def at_bound(self) -> dict[str, bool]:
        """Return whether the fitted factor and shift sit on an edge of their search range.

        An unfitted pair (the identity) is not at a bound. A pair on an edge may be the edge of the
        range, not the optimum, and the page says so.
        """
        if not self.fitted:
            return {"factor_at_bound": False, "shift_at_bound": False}
        tolerance = 1e-9
        return {
            "factor_at_bound": any(abs(self.factor - edge) < tolerance for edge in FACTOR_RANGE),
            "shift_at_bound": any(
                abs(self.shift - edge) < tolerance for edge in SHIFT_RANGE_POINTS
            ),
        }


@dataclass
class ColdRows:
    """The rows of one refit with a cold-night weight above 0, for fitting T1."""

    refit_index: int
    y: np.ndarray
    served: np.ndarray
    """(rows, 11) quantiles of the served forecast, in points of effective capacity."""
    weight: np.ndarray
    group: np.ndarray
    valid_s: np.ndarray
    """Valid time in seconds since the Unix epoch."""


def crps_rows(*, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return each row's CRPS (twice the mean pinball loss over the 11 levels), float32."""
    d = y.astype(np.float32)[:, None] - q.astype(np.float32)
    return 2.0 * np.maximum(TAUS32 * d, (TAUS32 - 1.0) * d).mean(axis=1)


def cold_weight(*, temperature_c: np.ndarray, elevation_deg: np.ndarray) -> np.ndarray:
    """Return the cold-night weight of each row: 0 by day, then a ramp in the forecast temperature.

    The weight is 0 unless the sun is more than 5 degrees below the horizon, and then 0 at or above
    5 degrees Celsius, 1 at or below 3 degrees Celsius, and linear between. A NaN temperature or
    elevation gives 0.
    """
    ramp = np.clip((RAMP_START_C - temperature_c) / (RAMP_START_C - RAMP_END_C), 0.0, 1.0)
    night = elevation_deg < NIGHT_ELEVATION_DEG
    weight = np.where(night & np.isfinite(temperature_c), ramp, 0.0)
    return np.nan_to_num(weight, nan=0.0).astype(np.float32)


def apply_t1(*, q: np.ndarray, weight: np.ndarray, shift: float, factor: float) -> np.ndarray:
    """Return the T1 forecast: shift every quantile, widen the lower ones, and sort each row."""
    w = weight.astype(np.float32)[:, None]
    shifted = q + w * np.float32(shift)
    median = shifted[:, MEDIAN_INDEX : MEDIAN_INDEX + 1]
    grow = 1.0 + w * np.float32(factor - 1.0)
    out = shifted.copy()
    out[:, :LOWER_COUNT] = median + grow * (shifted[:, :LOWER_COUNT] - median)
    return np.sort(out, axis=1)


def _grid(*, low: float, high: float, step: float) -> np.ndarray:
    """Return the inclusive grid from `low` to `high`."""
    return np.round(np.arange(low, high + step / 2.0, step), 6)


def _mean_crps(
    *, y: np.ndarray, q: np.ndarray, weight: np.ndarray, shift: float, factor: float
) -> float:
    """Return the mean CRPS of the T1 forecast at one pair."""
    adjusted = apply_t1(q=q, weight=weight, shift=shift, factor=factor)
    return float(crps_rows(y=y, q=adjusted).mean())


def _best_on_grid(
    *,
    y: np.ndarray,
    q: np.ndarray,
    weight: np.ndarray,
    shifts: np.ndarray,
    factors: np.ndarray,
) -> tuple[float, float]:
    """Return the pair (shift, factor) with the lowest mean CRPS on the grid (first on ties)."""
    best = (np.inf, 0.0, 1.0)
    for m in shifts:
        for f in factors:
            value = _mean_crps(y=y, q=q, weight=weight, shift=float(m), factor=float(f))
            if value < best[0]:
                best = (value, float(m), float(f))
    return best[1], best[2]


def fit_t1(*, y: np.ndarray, q: np.ndarray, weight: np.ndarray) -> T1Params:
    """Fit (f, m) by minimising mean CRPS over the rows with `weight > 0`, coarse then fine."""
    rows = np.flatnonzero(weight > 0.0)
    if len(rows) < MIN_FIT_ROWS:
        return T1Params(factor=1.0, shift=0.0, rows=len(rows), fitted=False)
    y, q, weight = y[rows], q[rows], weight[rows]
    shift_low, shift_high = SHIFT_RANGE_POINTS
    factor_low, factor_high = FACTOR_RANGE
    m0, f0 = _best_on_grid(
        y=y,
        q=q,
        weight=weight,
        shifts=_grid(low=shift_low, high=shift_high, step=COARSE_SHIFT_STEP),
        factors=_grid(low=factor_low, high=factor_high, step=COARSE_FACTOR_STEP),
    )
    m1, f1 = _best_on_grid(
        y=y,
        q=q,
        weight=weight,
        shifts=_grid(
            low=max(shift_low, m0 - COARSE_SHIFT_STEP),
            high=min(shift_high, m0 + COARSE_SHIFT_STEP),
            step=FINE_SHIFT_STEP,
        ),
        factors=_grid(
            low=max(factor_low, f0 - COARSE_FACTOR_STEP),
            high=min(factor_high, f0 + COARSE_FACTOR_STEP),
            step=FINE_FACTOR_STEP,
        ),
    )
    return T1Params(factor=f1, shift=m1, rows=len(rows), fitted=True)


def stack_cold_rows(
    *, packs: Sequence[ColdRows], group: int, cutoff_s: int | None, allowed: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return y, quantiles, and weights of a group's rows in the allowed refits."""
    ys, qs, ws = [], [], []
    for pack in packs:
        if pack.refit_index not in allowed:
            continue
        keep = pack.group == group
        if cutoff_s is not None:
            keep &= pack.valid_s < cutoff_s
        ys.append(pack.y[keep])
        qs.append(pack.served[keep])
        ws.append(pack.weight[keep])
    if not ys:
        return (
            np.zeros(0, np.float32),
            np.zeros((0, len(LEVELS)), np.float32),
            np.zeros(0, np.float32),
        )
    return np.concatenate(ys), np.concatenate(qs), np.concatenate(ws)


def fit_t1_for_refit(
    *, packs: Sequence[ColdRows], refit_index: int, first_origin_s: int, group: int
) -> T1Params:
    """Return the walk-forward fit: earlier refits, valid times before the first origin."""
    y, q, w = stack_cold_rows(
        packs=packs,
        group=group,
        cutoff_s=first_origin_s,
        allowed=[p.refit_index for p in packs if p.refit_index < refit_index],
    )
    return fit_t1(y=y, q=q, weight=w)


def fit_t1_cross(*, packs: Sequence[ColdRows], held_in: int, group: int) -> T1Params:
    """Return the leave-one-refit-out fit: every other refit in `packs`, whatever its date.

    This is not walk-forward. It shows how large the effect could be if every other refit were
    known.
    """
    y, q, w = stack_cold_rows(
        packs=packs,
        group=group,
        cutoff_s=None,
        allowed=[p.refit_index for p in packs if p.refit_index != held_in],
    )
    return fit_t1(y=y, q=q, weight=w)


def corrupt_from(*, packs: Sequence[ColdRows], first_origin_s: int, seed: int) -> list[ColdRows]:
    """Return copies of `packs` with every row from the cutoff on scrambled."""
    generator = np.random.default_rng(seed)
    out = []
    for pack in packs:
        late = pack.valid_s >= first_origin_s
        y = pack.y.copy()
        served = pack.served.copy()
        weight = pack.weight.copy()
        y[late] = generator.normal(scale=50.0, size=int(late.sum()))
        served[late] = np.sort(
            generator.normal(scale=50.0, size=(int(late.sum()), served.shape[1])), axis=1
        )
        weight[late] = generator.uniform(0.1, 1.0, size=int(late.sum()))
        out.append(
            ColdRows(
                refit_index=pack.refit_index,
                y=y,
                served=served,
                weight=weight,
                group=pack.group,
                valid_s=pack.valid_s,
            )
        )
    return out


def assert_fit_ignores_future(
    *, packs: Sequence[ColdRows], refit_index: int, first_origin_s: int, group: int
) -> None:
    """Perturbation check (b): scrambling all rows from the first origin on changes no fit."""
    reference = fit_t1_for_refit(
        packs=packs, refit_index=refit_index, first_origin_s=first_origin_s, group=group
    )
    scrambled = fit_t1_for_refit(
        packs=corrupt_from(packs=packs, first_origin_s=first_origin_s, seed=refit_index),
        refit_index=refit_index,
        first_origin_s=first_origin_s,
        group=group,
    )
    if scrambled != reference:
        msg = f"refit {refit_index} group {group}: the fit used rows from its own or later months"
        raise AssertionError(msg)


def residual_table(
    *, series: np.ndarray, origin_s: np.ndarray, valid_s: np.ndarray, residual: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one residual per (series, valid time), from the forecast with the latest origin.

    Rows with a non-finite residual are dropped first. The result is sorted by series, then by
    valid time.
    """
    good = np.isfinite(residual)
    s, v, o, r = series[good], valid_s[good], origin_s[good], residual[good]
    order = np.lexsort((o, v, s))
    s, v, r = s[order], v[order], r[order]
    last = np.ones(len(s), dtype=bool)
    last[:-1] = (s[1:] != s[:-1]) | (v[1:] != v[:-1])
    return s[last], v[last], r[last]


def t2_shifts(
    *,
    series: np.ndarray,
    origin_s: np.ndarray,
    valid_s: np.ndarray,
    y: np.ndarray,
    median: np.ndarray,
    first_origin_s: int,
) -> np.ndarray:
    """Return the T2 shift of each row, in points of effective capacity.

    The shift of a (series, origin) is the median residual over valid times in the 28 days up to 24
    hours before the origin. It is 0 before the fourth day of the refit month and where fewer than
    48 residuals exist. Residuals come only from the rows given, which are the refit's own
    forecasts.
    """
    res_series, res_valid, res_value = residual_table(
        series=series, origin_s=origin_s, valid_s=valid_s, residual=y - median
    )
    pairs = np.stack([series.astype(np.int64), origin_s], axis=1)
    unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    shifts = np.zeros(len(unique_pairs), dtype=np.float32)
    for i, (s, origin) in enumerate(unique_pairs):
        if origin < first_origin_s + (T2_START_DAY - 1) * SECONDS_PER_DAY:
            continue
        low = origin - T2_WINDOW_DAYS * SECONDS_PER_DAY
        high = origin - T2_MIN_AGE_HOURS * SECONDS_PER_HOUR
        pick = (res_series == s) & (res_valid > low) & (res_valid <= high)
        if pick.sum() >= T2_MIN_RESIDUALS:
            shifts[i] = np.median(res_value[pick])
    return shifts[inverse.reshape(-1)]


def assert_shift_ignores_recent_readings(
    *,
    series: np.ndarray,
    origin_s: np.ndarray,
    valid_s: np.ndarray,
    y: np.ndarray,
    median: np.ndarray,
    first_origin_s: int,
    target_origin_s: int,
) -> None:
    """Perturbation check (a) for T2: readings under 24 hours old cannot move an origin's shift."""
    base = t2_shifts(
        series=series,
        origin_s=origin_s,
        valid_s=valid_s,
        y=y,
        median=median,
        first_origin_s=first_origin_s,
    )
    cutoff = target_origin_s - T2_MIN_AGE_HOURS * SECONDS_PER_HOUR
    late = valid_s > cutoff
    y_bad = y.copy()
    y_bad[late] = y_bad[late] + 1000.0
    moved = t2_shifts(
        series=series,
        origin_s=origin_s,
        valid_s=valid_s,
        y=y_bad,
        median=median,
        first_origin_s=first_origin_s,
    )
    at_target = origin_s == target_origin_s
    if not np.array_equal(base[at_target], moved[at_target]):
        msg = (
            "the T2 shift of an origin changed when readings less than 24 hours old were corrupted"
        )
        raise AssertionError(msg)


def block_sums(
    *, values: np.ndarray, mask: np.ndarray, block: np.ndarray, n_blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-block sums of `values` over `mask` and per-block row counts."""
    sums = np.bincount(block[mask], weights=values[mask].astype(np.float64), minlength=n_blocks)
    counts = np.bincount(block[mask], minlength=n_blocks).astype(np.float64)
    return sums, counts


def block_interval(
    *,
    sums: Sequence[np.ndarray],
    counts: Sequence[np.ndarray],
    level: float,
    resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Return the pooled mean and its percentile interval from resampling blocks within each refit.

    The blocks are the 7-day origin blocks of experiment 754 (`e00754_common.BLOCK_DAYS`). Each
    resample draws, at every refit, as many blocks with replacement as the refit has, and the
    statistic is the pooled sum over the pooled row count. `level` is two-sided, in percent. The
    interval is NaN where a resample holds no rows.
    """
    generator = np.random.default_rng(seed)
    total_sum = np.zeros(resamples)
    total_count = np.zeros(resamples)
    for s, c in zip(sums, counts, strict=True):
        draws = generator.integers(0, len(s), size=(resamples, len(s)))
        total_sum += s[draws].sum(axis=1)
        total_count += c[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = total_sum / total_count
    means = means[np.isfinite(means)]
    point_count = float(sum(c.sum() for c in counts))
    point = float(sum(s.sum() for s in sums) / point_count) if point_count > 0 else float("nan")
    if len(means) == 0:
        return point, float("nan"), float("nan")
    tail = (100.0 - level) / 2.0
    return point, float(np.percentile(means, tail)), float(np.percentile(means, 100.0 - tail))
