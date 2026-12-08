"""Experiment 762: corrections and blends of stored forecasts (pure numpy).

Every function here works on flat arrays of quantile forecasts (share of effective capacity) and
holds no file access, so the unit tests run on synthetic arrays. A row is one valid half-hour of
one forecast window; `origin_us` is the 12:00 UTC stamp of the window (microseconds since the
epoch), `valid_us` the valid time, and `lead_h` the hours from the stamp to the valid time. Rows are
sorted by origin and then valid time, and a window holds 672 half-hours.

The four recipes are frozen by the plan: test 1 shifts every quantile by a weighted recent error
(`origin_shifts`, `fit_hat_weights`, `apply_shift`); test 2 averages two forecasts with a weight per
lead band (`fit_blend_weights`, `blend_weight_at`, `better_member`); test 4 averages a forecast with
the previous origin's forecast for the same valid time (`partner_rows`, `fit_u`, `u_at`,
`blend_previous`). Every fitted number takes a `cutoff_us` and reads only rows whose valid time is
before it.
"""

from typing import Final

import e00761_core as base  # ty: ignore[unresolved-import]
import numpy as np
from scipy.optimize import lsq_linear

LEVELS: Final[np.ndarray] = base.LEVELS
Q50: Final[int] = base.Q50
HOUR_US: Final[int] = 3_600_000_000
STEP_US: Final[int] = 1_800_000_000
"""One half-hour in microseconds."""
DAY_US: Final[int] = 86_400_000_000
ORIGIN_TO_CUT_US: Final[int] = 23_400_000_000
"""6.5 hours: from the 12:00 UTC stamp back to 05:30 UTC, the newest reading a correction uses."""
SHIFT_WINDOW_STEPS: Final[int] = 144
"""Half-hours in the 72 hours that the recent-error shift averages."""
MIN_ERRORS: Final[int] = 48
"""The fewest errors in the 72-hour window for the shift to be non-zero."""
STALE_DAYS: Final[int] = 45
"""How long before the cutoff the window of the staleness readout A3 ends."""
MIN_FIT_ROWS: Final[int] = 100
"""The fewest earlier rows for a fit; below it the parameters stay at the identity."""
KNOTS_H: Final[np.ndarray] = np.array([12.0, 36.0, 60.0, 84.0, 108.0])
"""The lead-day centres (hours) of the five knots of the shift weight."""
ZERO_H: Final[float] = 132.0
"""The lead (hours, the middle of lead day 5) at which the shift weight reaches zero."""
BANDS_H: Final[tuple[tuple[float, float], ...]] = (
    (0.0, 24.0),
    (24.0, 72.0),
    (72.0, 168.0),
    (168.0, 336.0),
)
"""The reporting lead bands (hours): lead days 0 to 1, 1 to 3, 3 to 7, and 7 to 14."""
BAND_NAMES: Final[tuple[str, ...]] = ("d0_1", "d1_3", "d3_7", "d7_14")
E1_WINDOW_H: Final[tuple[float, float]] = (0.0, 96.0)
"""Lead days 0 to 3 inclusive (counted contrast E1)."""
E2_WINDOW_H: Final[tuple[float, float]] = (96.0, 144.0)
"""Lead days 4 and 5 (non-inferiority contrast E2)."""
BLEND_BANDS_H: Final[tuple[tuple[float, float], ...]] = ((0.0, 72.0), (72.0, 168.0), (168.0, 336.0))
"""The blend's lead bands (hours): lead days 0 to 2, 3 to 6, and 7 to 13."""
BLEND_CENTRES_H: Final[np.ndarray] = np.array([36.0, 120.0, 252.0])
W_GRID: Final[np.ndarray] = np.round(np.arange(0.0, 1.0001, 0.1), 1)
U_GRID: Final[np.ndarray] = np.round(np.arange(0.0, 0.5001, 0.1), 1)
N_LEAD_DAYS: Final[int] = 14
U_ZERO_DAYS: Final[int] = 3
"""Lead days 0 to 2 keep u = 0."""
Carry = tuple[int, np.ndarray, np.ndarray]
"""The last window of an earlier month: its origin, its valid times, and its quantiles."""


def lead_hours(*, origin_us: np.ndarray, valid_us: np.ndarray) -> np.ndarray:
    """Return the hours from each window's 12:00 UTC stamp to each valid time."""
    return (valid_us - origin_us) / HOUR_US


def hat_basis(*, lead_h: np.ndarray) -> np.ndarray:
    """Return the five hat functions of the shift weight, shape (rows, 5).

    The weight is piecewise linear through the knots at 12, 36, 60, 84, and 108 hours, constant
    before the first knot, and falls to 0 at `ZERO_H`, staying 0 after it.
    """
    knots = np.append(KNOTS_H, ZERO_H)
    basis = np.zeros((len(lead_h), len(KNOTS_H)))
    for k in range(len(KNOTS_H)):
        values = np.zeros(len(knots))
        values[k] = 1.0
        basis[:, k] = np.interp(lead_h, knots, values)
    return basis


def build_error_grid(
    *,
    grid: np.ndarray,
    grid_start_us: int,
    valid_us: np.ndarray,
    lead_h: np.ndarray,
    y: np.ndarray,
    q50: np.ndarray,
) -> None:
    """Write each valid time's lead-day-0 error (reading minus median) onto the half-hour grid.

    Args:
        grid: The error grid, one cell per half-hour from `grid_start_us`, NaN where unknown;
            changed in place.
        grid_start_us: The valid time of cell 0.
        valid_us: The valid time of each row.
        lead_h: The lead of each row in hours.
        y: The reading of each row, NaN where none.
        q50: The median forecast of each row.
    """
    use = (lead_h < 24.0) & np.isfinite(y)
    cell = (valid_us[use] - grid_start_us) // STEP_US
    grid[cell] = y[use] - q50[use]


def origin_shifts(
    *, grid: np.ndarray, grid_start_us: int, origin_us: np.ndarray, stale_days: float = 0.0
) -> np.ndarray:
    """Return the mean error of the 72 hours up to 05:30 UTC on each origin's day.

    The window holds the half-hours with a valid time in (cut - 72 hours, cut], where `cut` is
    05:30 UTC on the origin's day, less `stale_days`. The shift is 0 when fewer than `MIN_ERRORS`
    errors exist. No cell after `cut` is read.

    Args:
        grid: The error grid of `build_error_grid`.
        grid_start_us: The valid time of cell 0.
        origin_us: The 12:00 UTC stamps to compute a shift for.
        stale_days: How many days before the cutoff the window ends (0 for A1, 45 for A3).

    Returns:
        The shift of each origin, share of capacity.
    """
    cut = origin_us - ORIGIN_TO_CUT_US - int(stale_days * DAY_US)
    last = (cut - grid_start_us) // STEP_US
    out = np.zeros(len(origin_us))
    for i, end in enumerate(last):
        first = end - SHIFT_WINDOW_STEPS + 1
        if first < 0 or end >= len(grid):
            continue
        values = grid[first : end + 1]
        finite = np.isfinite(values)
        if finite.sum() >= MIN_ERRORS:
            out[i] = values[finite].mean()
    return out


def fit_hat_weights(
    *,
    lead_h: np.ndarray,
    s: np.ndarray,
    e: np.ndarray,
    valid_us: np.ndarray,
    cutoff_us: int,
) -> np.ndarray:
    """Fit the five knot values of the shift weight by bounded least squares.

    The median error `e` (reading minus median) of each earlier row is regressed on the hat
    functions times the row's shift `s`, with every knot value bounded to [0, 1]. Rows with a valid
    time at or after `cutoff_us` are never read.

    Args:
        lead_h: The lead of each earlier row, in hours.
        s: The shift of each row.
        e: The median error of each row (reading minus median).
        valid_us: The valid time of each row, in microseconds since the epoch.
        cutoff_us: The first valid time, in microseconds since the epoch, that is never read.

    Returns:
        The five knot values; zeros when fewer than `MIN_FIT_ROWS` rows can be used.
    """
    use = (valid_us < cutoff_us) & np.isfinite(e) & np.isfinite(s) & (s != 0.0) & (lead_h < ZERO_H)
    if use.sum() < MIN_FIT_ROWS:
        return np.zeros(len(KNOTS_H))
    design = hat_basis(lead_h=lead_h[use]) * s[use, None]
    return lsq_linear(design, e[use], bounds=(0.0, 1.0)).x


def apply_shift(*, q: np.ndarray, lead_h: np.ndarray, s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Shift every quantile of each row by its lead weight times its shift, then sort."""
    shift = (hat_basis(lead_h=lead_h) @ w) * s
    return np.sort(q + shift[:, None], axis=1)


def blend_weight_at(*, lead_h: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Interpolate the three band weights linearly in lead hours between the band centres."""
    return np.interp(lead_h, BLEND_CENTRES_H, w)


def fit_blend_weights(
    *,
    qa: np.ndarray,
    qb: np.ndarray,
    y: np.ndarray,
    lead_h: np.ndarray,
    valid_us: np.ndarray,
    cutoff_us: int,
) -> np.ndarray:
    """Return the weight on member b per blend band that minimises CRPS on earlier rows.

    Args:
        qa: Member a's quantiles, shape (rows, 13).
        qb: Member b's quantiles, shape (rows, 13).
        y: The readings, NaN where none.
        lead_h: The leads in hours.
        valid_us: The valid times; rows at or after `cutoff_us` are never read.
        cutoff_us: The cutoff.

    Returns:
        The weight on member b in each of the three bands, from `W_GRID`; 0 where a band has fewer
        than `MIN_FIT_ROWS` earlier rows.
    """
    usable = (valid_us < cutoff_us) & np.isfinite(y)
    weights = np.zeros(len(BLEND_BANDS_H))
    for b, (lo, hi) in enumerate(BLEND_BANDS_H):
        rows = usable & (lead_h >= lo) & (lead_h < hi)
        if rows.sum() < MIN_FIT_ROWS:
            continue
        scores = [
            base.crps13(q=(1.0 - w) * qa[rows] + w * qb[rows], y=y[rows]).mean() for w in W_GRID
        ]
        weights[b] = W_GRID[int(np.argmin(scores))]
    return weights


def better_member(
    *,
    qa: np.ndarray,
    qb: np.ndarray,
    y: np.ndarray,
    valid_us: np.ndarray,
    cutoff_us: int,
) -> int:
    """Return 1 if member b has the lower all-lead CRPS on earlier rows, else 0 (also on a tie)."""
    usable = (valid_us < cutoff_us) & np.isfinite(y)
    if usable.sum() < MIN_FIT_ROWS:
        return 0
    a = base.crps13(q=qa[usable], y=y[usable]).mean()
    b = base.crps13(q=qb[usable], y=y[usable]).mean()
    return int(b < a)


def blend(*, qa: np.ndarray, qb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Return the quantile average (1 - weight) a + weight b, which stays sorted."""
    return (1.0 - weight)[:, None] * qa + weight[:, None] * qb


def last_window(*, origin_us: np.ndarray, valid_us: np.ndarray, q: np.ndarray) -> Carry:
    """Return the rows of the newest origin, to carry into the next month."""
    newest = int(origin_us.max())
    rows = origin_us == newest
    return newest, valid_us[rows].copy(), q[rows].copy()


def partner_rows(
    *, origin_us: np.ndarray, valid_us: np.ndarray, q: np.ndarray, carry: Carry | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return each row's forecast from the previous origin (24 hours earlier) for the same time.

    Args:
        origin_us: The origin of each row, rows sorted by origin and valid time.
        valid_us: The valid time of each row.
        q: The quantiles of each row, shape (rows, 13).
        carry: The last window of the month before, which partners the first origin.

    Returns:
        The partner quantiles (NaN where none), and whether each row has a partner. A row has none
        when the previous origin is missing or its window does not reach the valid time.
    """
    partner = np.full(q.shape, np.nan)
    has = np.zeros(len(q), dtype=bool)
    starts = np.flatnonzero(np.r_[True, origin_us[1:] != origin_us[:-1]])
    ends = np.r_[starts[1:], len(origin_us)]
    windows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if carry is not None:
        windows[carry[0]] = (carry[1], carry[2])
    for start, end in zip(starts, ends, strict=True):
        windows[int(origin_us[start])] = (valid_us[start:end], q[start:end])
    for start, end in zip(starts, ends, strict=True):
        previous = windows.get(int(origin_us[start]) - DAY_US)
        if previous is None:
            continue
        previous_valid, previous_q = previous
        wanted = valid_us[start:end]
        at = np.minimum(np.searchsorted(previous_valid, wanted), len(previous_valid) - 1)
        found = previous_valid[at] == wanted
        block = partner[start:end]
        block[found] = previous_q[at[found]]
        has[start:end] = found
    return partner, has


def fit_u(
    *,
    q: np.ndarray,
    partner: np.ndarray,
    has: np.ndarray,
    y: np.ndarray,
    lead_h: np.ndarray,
    valid_us: np.ndarray,
    cutoff_us: int,
) -> np.ndarray:
    """Return the weight on the previous origin's forecast for each of the 14 lead days.

    Lead days 0 to 2 are fixed at 0. Lead days 3 to 13 take the `U_GRID` value that minimises CRPS
    on earlier rows of that lead day that have a partner. If lead day 13 has fewer than
    `MIN_FIT_ROWS` such rows (the case for windows cut at 672 half-hours, whose partners end at lead
    312 hours), its value repeats lead day 12's.
    """
    u = np.zeros(N_LEAD_DAYS)
    day = np.floor(lead_h / 24.0).astype(int)
    usable = has & np.isfinite(y) & (valid_us < cutoff_us)
    for k in range(U_ZERO_DAYS, N_LEAD_DAYS):
        rows = usable & (day == k)
        if rows.sum() < MIN_FIT_ROWS:
            if k == N_LEAD_DAYS - 1:
                u[k] = u[k - 1]
            continue
        scores = [
            base.crps13(q=(1.0 - v) * q[rows] + v * partner[rows], y=y[rows]).mean() for v in U_GRID
        ]
        u[k] = U_GRID[int(np.argmin(scores))]
    return u


def u_at(*, lead_h: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Interpolate the 14 lead-day weights linearly in lead hours between the lead-day centres."""
    return np.interp(lead_h, 24.0 * np.arange(N_LEAD_DAYS) + 12.0, u)


def blend_previous(
    *, q: np.ndarray, partner: np.ndarray, has: np.ndarray, u_row: np.ndarray
) -> np.ndarray:
    """Average each row with its partner by u; rows without a partner keep their own forecast."""
    out = q.copy()
    out[has] = (1.0 - u_row[has, None]) * q[has] + u_row[has, None] * partner[has]
    return out


def issue_changes(*, q: np.ndarray, partner: np.ndarray, has: np.ndarray) -> np.ndarray:
    """Return the absolute change of the median between consecutive issues, per row with a partner.

    The change is in points of capacity.
    """
    return np.abs(q[has, Q50] - partner[has, Q50]) * 100.0


def window_mask(*, lead_h: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Return the rows whose lead is in the half-open interval [low, high) hours."""
    return (lead_h >= window[0]) & (lead_h < window[1])
