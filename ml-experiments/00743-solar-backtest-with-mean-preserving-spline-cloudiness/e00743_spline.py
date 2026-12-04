"""Spread native shortwave window means over half-hours with a mean-preserving spline.

The method follows the mean-preserving splines (mp-splines) of
[Ruiz-Arias (2022)](https://doi.org/10.1016/j.solener.2022.10.038), applied to the clear-sky index
(CSI, the ratio of shortwave to clear-sky shortwave) rather than to the shortwave itself. Inside
each native window j the CSI is a quadratic in the hours x since the window's start,
k_j(x) = a_j x^2 + b_j x + c_j. Over a run of contiguous usable windows (a segment), one linear
system of 3n equations in the 3n coefficients holds:

- one mean equation per window: the half-hour shortwave k_j(x_h) * C_h, with x_h the half-hour's
  midpoint and C_h production's Haurwitz half-hour clear-sky mean, averages to the window's native
  mean G_j over the window's half-hours. Dividing by the window's summed clear-sky shortwave gives
  sum_h w_h k_j(x_h) = G_j / Cbar_j, with w_h = C_h / sum_h C_h, so the mean is the
  clear-sky-weighted mean of the CSI;
- n - 1 equations making the CSI continuous at each inner window edge, and n - 1 making its first
  derivative continuous there;
- two free-boundary equations, as in Ruiz-Arias: the second derivative is continuous at the first
  and at the last inner edge (a_1 = a_2 and a_{n-1} = a_n). A segment of two windows takes a CSI
  that is one straight line (a_1 = a_2 = 0), and a segment of one window a constant CSI.

The solution keeps every window's mean exactly (to rounding) with no per-window rescaling, and the
CSI and its slope are continuous across every inner edge, the 3-hour to 6-hour change at lead
144 h included, because the 6-hour windows simply have a wider x range.

A window is usable when its native mean is present and its clear-sky mean Cbar_j is at least
production's `DAYLIGHT_FLOOR_W_M2` (20 W/m2). A segment never crosses a missing window, a window
below the floor, or a night: an edge where the half-hours on both sides have no clear-sky
shortwave ends the segment, so a summer night between two 6-hour windows that pass the floor is
not bridged. Nothing is therefore interpolated across a gap or a night. A window below the floor
(dawn and dusk) keeps a constant CSI, G_j * C_h / Cbar_j, which keeps its mean, and a window whose
clear-sky mean is zero keeps the constant G_j, as production's upsampler does.

The CSI is bounded below by zero on every half-hour with sunlight. Where a member's quadratic
spline dips below zero on such a half-hour anywhere in a segment, that member's whole segment is
solved instead as a small quadratic programme (`minimum_curvature`): the unknowns are the
segment's half-hour CSI values, the objective is the sum of squared second differences of those
values, and the constraints are the exact clear-sky-weighted window means and a CSI of at least
zero on every sunlit half-hour. The programme is solved by a primal active-set method that both
adds and drops bounds, from the feasible start of a constant CSI in each window. The CSI therefore
stays smooth through a window whose bound binds, with no step at that window's edges, and every
mean stays exact. This replaces Ruiz-Arias's own bound handling (relaxing the neighbouring
quadratics to cubics) and the clip-and-redistribute rule of
[Rymes and Myers (2001)](https://doi.org/10.1016/S0038-092X(01)00052-4), which restores each
period's mean after clipping but leaves a step at the edges of a clipped window. The discrete
minimum-curvature fit is a different curve from the quadratic spline, so a member's segment is one
or the other, never a mixture. There is no upper bound on the CSI. A negative native mean above
-1 W/m2 is read as zero.

Every member is solved separately with the same matrix (the clear-sky curve does not depend on the
member), and every run separately, so no value outside its own run enters.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from ml_core.features._radiation import DAYLIGHT_FLOOR_W_M2

NEGATIVE_TOLERANCE_W_M2: Final[float] = 1.0
"""A native mean below minus this raises; a smaller negative mean is read as zero."""
MAX_ACTIVE_SET_STEPS: Final[int] = 500
"""The active-set method raises if it has not converged after this many steps."""
STEP_TOLERANCE: Final[float] = 1e-12
"""A step of the active-set method smaller than this (in CSI) counts as no step."""
MULTIPLIER_TOLERANCE: Final[float] = 1e-10
"""A bound's Lagrange multiplier above minus this counts as non-negative."""


@dataclass(frozen=True)
class SplineResult:
    """The half-hour shortwave of one run and how often the non-negativity bound bound.

    Attributes:
        values: Half-hour means in W/m2, shape (half-hours, members); NaN in a missing window.
        clipped: The number of (window, member) pairs in which the quadratic spline dipped below
            zero on a sunlit half-hour, so that the bound bound.
        bounded_segments: The number of (segment, member) pairs solved by the quadratic programme.
        lstsq_fallbacks: The number of the programme's steps whose linear system was singular, so
            that its least-squares solution was used.
        spline_windows: The number of windows solved by the spline (per member).
        floor_windows: The number of present windows below the clear-sky floor (per member).
    """

    values: np.ndarray
    clipped: int
    bounded_segments: int
    lstsq_fallbacks: int
    spline_windows: int
    floor_windows: int


def segment_system(
    *, widths: np.ndarray, positions: list[np.ndarray], weights: list[np.ndarray]
) -> np.ndarray:
    """Return the (3n, 3n) matrix of one segment's linear system.

    Args:
        widths: Each window's width in hours, shape (n,).
        positions: For each window, its half-hours' midpoints in hours since the window's start.
        weights: For each window, its half-hours' clear-sky weights, summing to one.

    Returns:
        The matrix whose rows are the n mean equations, then the continuity equations of value and
        slope at each inner edge, then the two boundary equations; the unknowns are
        (a_1, b_1, c_1, a_2, ...).
    """
    n = len(widths)
    matrix = np.zeros((3 * n, 3 * n))
    for j in range(n):
        x, w = positions[j], weights[j]
        matrix[j, 3 * j : 3 * j + 3] = [(w * x**2).sum(), (w * x).sum(), w.sum()]
    row = n
    for j in range(n - 1):
        width = widths[j]
        matrix[row, 3 * j : 3 * j + 3] = [width**2, width, 1.0]
        matrix[row, 3 * j + 5] = -1.0
        matrix[row + 1, 3 * j : 3 * j + 2] = [2.0 * width, 1.0]
        matrix[row + 1, 3 * j + 4] = -1.0
        row += 2
    if n == 1:
        matrix[row, 0] = 1.0
        matrix[row + 1, 1] = 1.0
    elif n == 2:
        matrix[row, 0] = 1.0
        matrix[row + 1, 3] = 1.0
    else:
        matrix[row, [0, 3]] = [1.0, -1.0]
        matrix[row + 1, [3 * n - 6, 3 * n - 3]] = [1.0, -1.0]
    return matrix


def _equality_solve(
    *, hessian: np.ndarray, constraints: np.ndarray, rhs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return the minimiser of s'Hs/2 subject to constraints @ s = rhs, and the multipliers.

    The multipliers nu satisfy H s + constraints' nu = 0. Should the system be singular, the
    least-squares solution is used instead, and the third value is True.
    """
    n, m = hessian.shape[0], constraints.shape[0]
    kkt = np.zeros((n + m, n + m))
    kkt[:n, :n] = hessian
    kkt[:n, n:] = constraints.T
    kkt[n:, :n] = constraints
    right = np.concatenate([np.zeros(n), rhs])
    try:
        solution = np.linalg.solve(kkt, right)
    except np.linalg.LinAlgError:
        solution = None
    fallback = solution is None or not np.allclose(kkt @ solution, right, rtol=0.0, atol=1e-9)
    if fallback:
        solution = np.linalg.lstsq(kkt, right, rcond=None)[0]
    assert solution is not None
    return solution[:n], solution[n:], fallback


def minimum_curvature(
    *, targets: np.ndarray, window_index: np.ndarray, weights: np.ndarray, sunlit: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return a segment's half-hour CSI of least curvature with exact means and no negative value.

    Minimises the sum of squared second differences of the half-hour CSI subject to each window's
    clear-sky-weighted mean of the CSI equalling its target and the CSI being at least zero on
    every sunlit half-hour, by the primal active-set method of Nocedal and Wright (Numerical
    Optimization, algorithm 16.3) from the feasible start of a constant CSI in each window.

    Args:
        targets: Each window's mean CSI, G_j / Cbar_j, non-negative, shape (windows,).
        window_index: The window (0 to windows - 1) of each half-hour of the segment, in order.
        weights: Each half-hour's clear-sky weight within its window (summing to one per window).
        sunlit: Whether each half-hour has clear-sky shortwave; only these are bounded.

    Returns:
        The half-hour CSI, zero where the bound binds, and how many steps fell back to the
        least-squares solution of a singular system.
    """
    n = len(window_index)
    difference = np.diff(np.eye(n), n=2, axis=0)
    hessian = 2.0 * difference.T @ difference
    # A window whose mean is zero holds every sunlit half-hour at zero; fixing those half-hours
    # and dropping the window's mean equation keeps the constraints independent, so the bounds'
    # multipliers are unique and the active-set method cannot cycle on them.
    positive = targets > 0
    fixed = sunlit & ~positive[window_index]
    means = np.zeros((int(positive.sum()), n))
    rows = np.flatnonzero(positive[window_index])
    means[np.searchsorted(np.flatnonzero(positive), window_index[rows]), rows] = weights[rows]
    pinned = np.eye(n)[fixed]
    csi = targets[window_index].astype(np.float64)
    working = np.zeros(n, dtype=bool)
    fallbacks = 0
    for _ in range(MAX_ACTIVE_SET_STEPS):
        held = np.flatnonzero(working)
        constraints = np.vstack([means, pinned, np.eye(n)[held]])
        rhs = np.concatenate([targets[positive], np.zeros(len(pinned) + len(held))])
        candidate, multipliers, fallback = _equality_solve(
            hessian=hessian, constraints=constraints, rhs=rhs
        )
        fallbacks += int(fallback)
        step = candidate - csi
        if np.abs(step).max() < STEP_TOLERANCE:
            bound_multipliers = -multipliers[len(means) + len(pinned) :]
            if len(held) == 0 or bound_multipliers.min() >= -MULTIPLIER_TOLERANCE:
                return np.where(sunlit, np.maximum(candidate, 0.0), candidate), fallbacks
            working[held[int(np.argmin(bound_multipliers))]] = False
            continue
        blocking = sunlit & ~fixed & ~working & (step < 0)
        length = 1.0
        blocker = -1
        if blocking.any():
            ratios = np.maximum(csi[blocking], 0.0) / -step[blocking]
            best = int(np.argmin(ratios))
            if ratios[best] < 1.0:
                length = float(ratios[best])
                blocker = int(np.flatnonzero(blocking)[best])
        csi = csi + length * step
        if blocker >= 0:
            csi[blocker] = 0.0
            working[blocker] = True
    msg = f"the active-set method did not converge in {MAX_ACTIVE_SET_STEPS} steps"
    raise ValueError(msg)


def _solve_segment(
    *,
    widths: np.ndarray,
    positions: list[np.ndarray],
    weights: list[np.ndarray],
    targets: np.ndarray,
    sunlit: np.ndarray,
) -> tuple[np.ndarray, int, int, int]:
    """Return one segment's half-hour CSI of every member, and how often the bound bound.

    Args:
        widths: Each window's width in hours, shape (n,).
        positions: For each window, its half-hours' midpoints in hours since the window's start.
        weights: For each window, its half-hours' clear-sky weights, summing to one.
        targets: Each window's mean CSI of each member, shape (n, members).
        sunlit: Whether each of the segment's half-hours has clear-sky shortwave.

    Returns:
        The CSI, shape (half-hours, members); the number of (window, member) pairs whose quadratic
        spline dipped below zero on a sunlit half-hour; the number of members whose segment the
        quadratic programme solved; and the programme's least-squares fallbacks.
    """
    n = len(widths)
    matrix = segment_system(widths=widths, positions=positions, weights=weights)
    rhs = np.zeros((3 * n, targets.shape[1]))
    rhs[:n] = targets
    coefficients = np.linalg.solve(matrix, rhs)
    csi = np.concatenate(
        [
            coefficients[3 * i][None, :] * positions[i][:, None] ** 2
            + coefficients[3 * i + 1][None, :] * positions[i][:, None]
            + coefficients[3 * i + 2][None, :]
            for i in range(n)
        ]
    )
    window_index = np.repeat(np.arange(n), [len(x) for x in positions])
    negative = (csi < 0) & sunlit[:, None]
    clipped = bounded = fallbacks = 0
    for m in np.flatnonzero(negative.any(axis=0)):
        clipped += len(np.unique(window_index[negative[:, m]]))
        bounded += 1
        csi[:, m], member_fallbacks = minimum_curvature(
            targets=targets[:, m],
            window_index=window_index,
            weights=np.concatenate(weights),
            sunlit=sunlit,
        )
        fallbacks += member_fallbacks
    return csi, clipped, bounded, fallbacks


def mean_preserving_spline(
    *,
    window_start_hours: np.ndarray,
    window_end_hours: np.ndarray,
    native: np.ndarray,
    window_of: np.ndarray,
    middle_hours: np.ndarray,
    clear_sky: np.ndarray,
    floor: float = DAYLIGHT_FLOOR_W_M2,
) -> SplineResult:
    """Return the half-hour shortwave of one run's members from their native window means.

    Args:
        window_start_hours: Each native window's start, in hours since any fixed instant, sorted
            ascending, shape (windows,).
        window_end_hours: Each window's end in the same hours; windows do not overlap.
        native: The native period means (W/m2), shape (windows, members). A window is missing
            when every member is NaN; a window with only some members NaN raises.
        window_of: The window index of each half-hour, shape (half-hours,); every half-hour of
            every window is present once, sorted by time.
        middle_hours: Each half-hour's midpoint in the same hours.
        clear_sky: Each half-hour's clear-sky mean (W/m2), zero in darkness.
        floor: The smallest window clear-sky mean (W/m2) for a window to join a spline.

    Returns:
        The half-hour means and the counts of clipped, bounded, spline, and floor windows.
    """
    n_windows, n_members = native.shape
    missing = np.isnan(native)
    partial = missing.any(axis=1) & ~missing.all(axis=1)
    if partial.any():
        msg = f"{int(partial.sum())} windows have some members missing"
        raise ValueError(msg)
    present = ~missing.all(axis=1)
    if (native[present] < -NEGATIVE_TOLERANCE_W_M2).any():
        msg = f"a native mean below -{NEGATIVE_TOLERANCE_W_M2} W/m2"
        raise ValueError(msg)
    native = np.where(present[:, None], np.maximum(native, 0.0), np.nan)
    members_of = [np.flatnonzero(window_of == j) for j in range(n_windows)]
    counts = np.array([len(h) for h in members_of])
    if (counts == 0).any():
        msg = "a window has no half-hours"
        raise ValueError(msg)
    clear_sum = np.array([clear_sky[h].sum() for h in members_of])
    clear_mean = clear_sum / counts
    usable = present & (clear_mean >= floor)
    out = np.full((len(window_of), n_members), np.nan)
    floor_windows = 0
    for j in np.flatnonzero(present & ~usable):
        floor_windows += 1
        hours = members_of[j]
        if clear_mean[j] > 0:
            out[hours] = native[j][None, :] * (clear_sky[hours] / clear_mean[j])[:, None]
        else:
            out[hours] = native[j][None, :]
    segments: list[list[int]] = []
    for j in np.flatnonzero(usable):
        joins = (
            segments
            and segments[-1][-1] == j - 1
            and abs(window_start_hours[j] - window_end_hours[j - 1]) < 1e-9
            and not (clear_sky[members_of[j - 1][-1]] <= 0 and clear_sky[members_of[j][0]] <= 0)
        )
        if joins:
            segments[-1].append(int(j))
        else:
            segments.append([int(j)])
    clipped = bounded_segments = lstsq_fallbacks = 0
    for segment in segments:
        hours = np.concatenate([members_of[j] for j in segment])
        csi, segment_clipped, segment_bounded, segment_fallbacks = _solve_segment(
            widths=window_end_hours[segment] - window_start_hours[segment],
            positions=[middle_hours[members_of[j]] - window_start_hours[j] for j in segment],
            weights=[clear_sky[members_of[j]] / clear_sum[j] for j in segment],
            targets=native[segment] / clear_mean[segment][:, None],
            sunlit=clear_sky[hours] > 0,
        )
        clipped += segment_clipped
        bounded_segments += segment_bounded
        lstsq_fallbacks += segment_fallbacks
        out[hours] = csi * clear_sky[hours][:, None]
    return SplineResult(
        values=out,
        clipped=clipped,
        bounded_segments=bounded_segments,
        lstsq_fallbacks=lstsq_fallbacks,
        spline_windows=int(usable.sum()),
        floor_windows=floor_windows,
    )
