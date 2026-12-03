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
production's `DAYLIGHT_FLOOR_W_M2` (20 W/m2). A segment never crosses a missing window or a window
below the floor, so nothing is interpolated across a gap. A window below the floor (dawn and dusk)
keeps a constant CSI, G_j * C_h / Cbar_j, which keeps its mean, and a window whose clear-sky mean
is zero keeps the constant G_j, as production's upsampler does.

The CSI is bounded below by zero. Where the spline dips below zero on a half-hour with sunlight,
the half-hour is clipped to zero and the window's other half-hours are shifted down by one common
amount of CSI that restores the window's mean, repeated until no half-hour is negative. The
clip-and-redistribute rule is that of [Rymes and Myers (2001)](https://doi.org/10.1016/S0038-092X(01)00052-4),
whose iterative smoothing restores each period's mean after clipping negative values. The mean stays
exact; the CSI then has a step at the edges of that window only. Ruiz-Arias instead relaxes the
neighbouring splines to cubics and solves a constrained optimisation, which this module does not.
There is no upper bound on the CSI. A negative native mean above -1 W/m2 is read as zero.

Every member is solved separately with the same matrix (the clear-sky curve does not depend on the
member), and every run separately, so no value outside its own run enters.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from ml_core.features._radiation import DAYLIGHT_FLOOR_W_M2

NEGATIVE_TOLERANCE_W_M2: Final[float] = 1.0
"""A native mean below minus this raises; a smaller negative mean is read as zero."""
MAX_CLIP_ROUNDS: Final[int] = 50


@dataclass(frozen=True)
class SplineResult:
    """The half-hour shortwave of one run and how often the non-negativity bound bound.

    Attributes:
        values: Half-hour means in W/m2, shape (half-hours, members); NaN in a missing window.
        clipped: The number of (window, member) pairs in which the bound bound.
        spline_windows: The number of windows solved by the spline (per member).
        floor_windows: The number of present windows below the clear-sky floor (per member).
    """

    values: np.ndarray
    clipped: int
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


def clip_window(*, csi: np.ndarray, weights: np.ndarray, target: float) -> tuple[np.ndarray, bool]:
    """Return one window's CSI made non-negative with its weighted mean kept, and whether it bound.

    Args:
        csi: The window's half-hour CSI of one member.
        weights: The half-hours' clear-sky weights, summing to one.
        target: The weighted mean of the CSI to keep (the window's G_j / Cbar_j).

    Returns:
        The clipped CSI and whether any half-hour was clipped.
    """
    sunlit = weights > 0
    if not (csi[sunlit] < 0).any():
        return csi, False
    out = csi.copy()
    fixed = np.zeros(len(csi), dtype=bool)
    for _ in range(MAX_CLIP_ROUNDS):
        negative = sunlit & ~fixed & (out < 0)
        if not negative.any():
            return out, True
        fixed |= negative
        out[fixed] = 0.0
        free = sunlit & ~fixed
        free_weight = weights[free].sum()
        if free_weight <= 0:
            if target > 1e-12:
                msg = f"a window with mean CSI {target} has no sunlit half-hour left to hold it"
                raise ValueError(msg)
            return np.where(sunlit, 0.0, out), True
        out[free] += (target - (weights[free] * out[free]).sum()) / free_weight
    msg = f"clipping did not converge in {MAX_CLIP_ROUNDS} rounds"
    raise ValueError(msg)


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
        The half-hour means and the counts of clipped, spline, and floor windows.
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
        )
        if joins:
            segments[-1].append(int(j))
        else:
            segments.append([int(j)])
    clipped = 0
    for segment in segments:
        widths = window_end_hours[segment] - window_start_hours[segment]
        positions = [middle_hours[members_of[j]] - window_start_hours[j] for j in segment]
        weights = [clear_sky[members_of[j]] / clear_sum[j] for j in segment]
        matrix = segment_system(widths=widths, positions=positions, weights=weights)
        targets = native[segment] / clear_mean[segment][:, None]
        rhs = np.zeros((3 * len(segment), n_members))
        rhs[: len(segment)] = targets
        coefficients = np.linalg.solve(matrix, rhs)
        for i, j in enumerate(segment):
            x = positions[i]
            a, b, c = coefficients[3 * i], coefficients[3 * i + 1], coefficients[3 * i + 2]
            csi = a[None, :] * x[:, None] ** 2 + b[None, :] * x[:, None] + c[None, :]
            for m in np.flatnonzero((csi < 0).any(axis=0)):
                csi[:, m], bound = clip_window(
                    csi=csi[:, m], weights=weights[i], target=float(targets[i, m])
                )
                clipped += int(bound)
            out[members_of[j]] = csi * clear_sky[members_of[j]][:, None]
    return SplineResult(
        values=out,
        clipped=clipped,
        spline_windows=int(usable.sum()),
        floor_windows=floor_windows,
    )
