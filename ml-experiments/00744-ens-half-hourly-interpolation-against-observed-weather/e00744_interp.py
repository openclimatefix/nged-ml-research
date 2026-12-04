"""Interpolation methods and smoothness diagnostics of experiment 744.

Experiment 744 asks which way of turning each ECMWF ENS weather variable from its native 3-hourly
or 6-hourly steps into half-hours is most like real weather. This module holds every method the
plan names, production's included, as functions of one trajectory's arrays, and the diagnostics
the plan's gates read. Nothing here reads data or knows about runs, truths, or dates: a caller
passes the stamps of one run (or of one continuous series of windows in Test 1) and the values
there, and receives half-hourly values or a function of time.

Conventions shared by every function:

- **Times are float hours** since any fixed instant, and every stamp is a multiple of half an hour.
- **A period mean** (shortwave, longwave, precipitation) belongs to the window that ends at its
  stamp: window j runs from `stamps[j]` to `stamps[j + 1]`, so a run of K stamps has K - 1
  windows. Period methods return half-hour means on the half-hours ending from `stamps[0] + 0.5`
  to `stamps[-1]`.
- **An instantaneous variable** (temperature, dew-point depression, wind components, surface
  pressure) is the value at its stamp. Instantaneous methods return values at any query times.
- **Values carry a trailing member axis** of length M: shape (windows, M) or (stamps, M). A
  missing window is NaN in every member; a window missing in only some members raises.

Production's methods (SW-P, LW-P, PR-P, IN-L) are re-implemented in NumPy so that one code path
serves every method; `e00744_check.py` shows that they reproduce `ml_core`'s own
`_upsample_nwp_to_half_hourly` on synthetic and real runs.
"""

from dataclasses import dataclass
from typing import Final, Literal

import e00743_spline as spline  # ty: ignore[unresolved-import]
import numpy as np
from ml_core.features._radiation import DAYLIGHT_FLOOR_W_M2
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

type ShortwaveMethod = Literal["hold", "SW-P", "SW-L", "SW-H", "SW-S", "SW-R"]
type LongwaveMethod = Literal["hold", "LW-P", "LW-L", "LW-S"]
type PrecipitationMethod = Literal["hold", "PR-P", "PR-L", "PR-M"]
type InstantMethod = Literal["hold", "IN-L", "IN-H", "IN-A", "IN-C"]
type CurveKind = Literal["linear", "pchip"]

SHORTWAVE_METHODS: Final[tuple[ShortwaveMethod, ...]] = (
    "hold",
    "SW-P",
    "SW-L",
    "SW-H",
    "SW-S",
    "SW-R",
)
LONGWAVE_METHODS: Final[tuple[LongwaveMethod, ...]] = ("hold", "LW-P", "LW-L", "LW-S")
PRECIPITATION_METHODS: Final[tuple[PrecipitationMethod, ...]] = ("hold", "PR-P", "PR-L", "PR-M")
INSTANT_METHODS: Final[tuple[InstantMethod, ...]] = ("hold", "IN-L", "IN-H", "IN-A", "IN-C")
HALF_HOUR_HOURS: Final[float] = 0.5
DRY_MM_PER_HOUR: Final[float] = 1e-4
"""A precipitation window whose native mean is below this rate (mm/h) is dry; PR-M holds it at 0."""
RESCALE_TOLERANCE: Final[float] = 1e-3
"""SW-R stops once every daylight window's mean is within this fraction of its native mean."""
SUN_ELEVATION_FLOOR_DEG: Final[float] = 10.0
"""Shortwave's smoothness gate on the clear-sky index uses only knots whose every stencil sample
has the sun at least this high (degrees) at its start and its end."""
RESCALE_ITERATIONS: Final[int] = 20
"""SW-R stops after this many corrections whether or not the tolerance is met."""
DRY_PAD_HALF_HOURS: Final[int] = 2
"""Zero half-hours each side of a wet stretch that PR-M's curvature sees (two fix the slope)."""
TIME_TOLERANCE_HOURS: Final[float] = 1e-6


@dataclass(frozen=True)
class Grid:
    """The half-hour grid of one trajectory of stamps.

    Attributes:
        stamps: The stamps in hours, shape (K,), increasing, each a multiple of half an hour.
        window_start: Each window's start in hours, shape (W,) with W = K - 1.
        window_end: Each window's end in hours, shape (W,).
        ends: Each half-hour's end label in hours, shape (H,).
        middles: Each half-hour's midpoint in hours, shape (H,).
        window_of: The window index of each half-hour, shape (H,).
        first_half_hour: The index of each window's first half-hour, shape (W,).
        counts: The number of half-hours in each window, shape (W,).
    """

    stamps: np.ndarray
    window_start: np.ndarray
    window_end: np.ndarray
    ends: np.ndarray
    middles: np.ndarray
    window_of: np.ndarray
    first_half_hour: np.ndarray
    counts: np.ndarray


def grid_of(*, stamps: np.ndarray) -> Grid:
    """Return the half-hour grid of a trajectory's stamps.

    Args:
        stamps: The stamps in hours, increasing, each a multiple of half an hour.

    Returns:
        The grid of windows and half-hours.

    Raises:
        ValueError: If a stamp is not a multiple of half an hour or the stamps do not increase.
    """
    stamps = np.asarray(stamps, dtype=np.float64)
    halves = stamps / HALF_HOUR_HOURS
    if (
        np.abs(halves - np.round(halves)).max() > TIME_TOLERANCE_HOURS
        or (np.diff(stamps) <= 0).any()
    ):
        msg = "stamps must increase in multiples of half an hour"
        raise ValueError(msg)
    counts = np.round(np.diff(stamps) / HALF_HOUR_HOURS).astype(np.int64)
    window_of = np.repeat(np.arange(len(counts)), counts)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ends = stamps[window_of] + HALF_HOUR_HOURS * (np.arange(len(window_of)) - first[window_of] + 1)
    return Grid(
        stamps=stamps,
        window_start=stamps[:-1],
        window_end=stamps[1:],
        ends=ends,
        middles=ends - HALF_HOUR_HOURS / 2,
        window_of=window_of,
        first_half_hour=first,
        counts=counts,
    )


def window_means(*, grid: Grid, half_hours: np.ndarray) -> np.ndarray:
    """Return each window's mean of half-hourly values, shape (W, M)."""
    return np.add.reduceat(half_hours, grid.first_half_hour, axis=0) / grid.counts[:, None]


def _missing_windows(*, native: np.ndarray) -> np.ndarray:
    """Return which windows are missing, raising if a window is missing in only some members."""
    missing = np.isnan(native)
    if (missing.any(axis=1) & ~missing.all(axis=1)).any():
        msg = "a window is missing in some members but not all"
        raise ValueError(msg)
    return missing.all(axis=1)


def _segments(*, grid: Grid, missing: np.ndarray) -> np.ndarray:
    """Number the runs of contiguous present windows; a missing window gets -1.

    A segment breaks at a missing window, as production's `_break` does (a window that is
    missing, or whose predecessor is missing, starts a new segment).
    """
    breaks = np.ones(len(missing), dtype=bool)
    breaks[1:] = missing[1:] | missing[:-1]
    segment = np.cumsum(breaks)
    return np.where(missing, -1, segment)


# --- anchors and curves through them --------------------------------------------------------


def _neighbour_anchors(*, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each window's last usable window at or before it and first at or after it.

    Chains are contiguous in time, so a caller restricts a neighbour to its own chain by checking
    the neighbour's chain: when the nearest usable window lies in another chain, no usable window
    of the caller's chain lies beyond it. -1 marks none.

    Args:
        usable: Whether each window carries an anchor, shape (W,).

    Returns:
        `previous` and `following`, each shape (W,).
    """
    index = np.arange(len(usable))
    previous = np.maximum.accumulate(np.where(usable, index, -1))
    following_rev = np.maximum.accumulate(np.where(usable[::-1], index, -1))
    following = np.where(following_rev[::-1] >= 0, len(usable) - 1 - following_rev[::-1], -1)
    return previous, following


def _pchip_end_slope(
    *, width: np.ndarray, next_width: np.ndarray, slope: np.ndarray, next_slope: np.ndarray
) -> np.ndarray:
    """Return PCHIP's one-sided end derivative, as production's `_pchip_edge_slope` limits it.

    `next_width` is NaN where the end anchor has only one neighbour.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = ((2 * width + next_width) * slope - width * next_slope) / (width + next_width)
    out = np.where(np.isnan(next_width), slope, estimate)
    out = np.where(~np.isnan(next_width) & (estimate * slope <= 0), 0.0, out)
    sign_change = ~np.isnan(next_width) & (slope * next_slope <= 0)
    return np.where(
        sign_change & (np.abs(estimate) > 3 * np.abs(slope)) & (estimate * slope > 0),
        3 * slope,
        out,
    )


def anchored_curve(
    *,
    anchor_hours: np.ndarray,
    anchor_values: np.ndarray,
    usable: np.ndarray,
    chain: np.ndarray,
    query_hours: np.ndarray,
    query_window: np.ndarray,
    query_chain: np.ndarray,
    kind: CurveKind,
) -> np.ndarray:
    """Evaluate a linear or PCHIP curve through each chain's anchors, held flat beyond its ends.

    This is production's construction for the clear-sky index (linear) and for longwave (PCHIP):
    a query in window j interpolates between the nearest usable anchors of its own chain before
    and after it; with one of the two absent, the curve holds the other anchor's value; with both
    absent the result is NaN.

    Args:
        anchor_hours: Each window's anchor time (its midpoint), shape (W,).
        anchor_values: Each window's anchor value, shape (W, M); ignored where not usable.
        usable: Whether each window carries an anchor, shape (W,).
        chain: Each window's chain id, shape (W,).
        query_hours: The query times, shape (Q,), each inside its window.
        query_window: The window of each query, shape (Q,).
        query_chain: The chain of each query, shape (Q,); a query only uses anchors of its chain.
        kind: "linear" or "pchip".

    Returns:
        The curve's value at each query, shape (Q, M).
    """
    previous, following = _neighbour_anchors(usable=usable)
    j = query_window
    before = query_hours < anchor_hours[j] - TIME_TOLERANCE_HOURS
    own = np.where(usable[j] & (chain[j] == query_chain), j, -1)
    prev_of = np.concatenate([[-1], previous[:-1]])
    next_of = np.concatenate([following[1:], [-1]])
    earlier = np.where(before, prev_of[j], np.where(own >= 0, own, prev_of[j]))
    later = np.where(before, np.where(own >= 0, own, following[j]), next_of[j])
    earlier = np.where((earlier >= 0) & (chain[np.maximum(earlier, 0)] == query_chain), earlier, -1)
    later = np.where((later >= 0) & (chain[np.maximum(later, 0)] == query_chain), later, -1)
    values = anchor_values
    e, l_ = np.maximum(earlier, 0), np.maximum(later, 0)
    y0, y1 = values[e], values[l_]
    t0, t1 = anchor_hours[e], anchor_hours[l_]
    both = (earlier >= 0) & (later >= 0) & (t1 > t0)
    span = np.where(both, t1 - t0, 1.0)
    fraction = np.where(both, (query_hours - t0) / span, 0.0)[:, None]
    if kind == "linear":
        inside = y0 + (y1 - y0) * fraction
    else:
        slopes = _anchor_slopes(
            anchor_hours=anchor_hours,
            values=values,
            usable=usable,
            chain=chain,
            previous=previous,
            following=following,
        )
        d0, d1 = slopes[e], slopes[l_]
        h = span[:, None]
        f = fraction
        inside = (
            (2 * f**3 - 3 * f**2 + 1) * y0
            + (f**3 - 2 * f**2 + f) * h * d0
            + (-2 * f**3 + 3 * f**2) * y1
            + (f**3 - f**2) * h * d1
        )
    only_earlier = (earlier >= 0) & ~both
    only_later = (later >= 0) & ~both & (earlier < 0)
    out = np.full((len(query_hours), values.shape[1]), np.nan)
    out[both] = inside[both]
    out[only_earlier] = y0[only_earlier]
    out[only_later] = y1[only_later]
    return out


def _anchor_slopes(
    *,
    anchor_hours: np.ndarray,
    values: np.ndarray,
    usable: np.ndarray,
    chain: np.ndarray,
    previous: np.ndarray,
    following: np.ndarray,
) -> np.ndarray:
    """Return PCHIP's derivative at each usable anchor, shape (W, M), as production computes it.

    Interior anchors take the weighted harmonic mean of the two secants (zero where the secants
    differ in sign); an end anchor takes the limited one-sided slope; a lone anchor takes zero.
    """
    prev_of = np.concatenate([[-1], previous[:-1]])
    next_of = np.concatenate([following[1:], [-1]])
    left = np.where(usable & (chain[np.maximum(prev_of, 0)] == chain), prev_of, -1)
    right = np.where(usable & (chain[np.maximum(next_of, 0)] == chain), next_of, -1)
    lw = np.where(left >= 0, anchor_hours - anchor_hours[np.maximum(left, 0)], np.nan)
    rw = np.where(right >= 0, anchor_hours[np.maximum(right, 0)] - anchor_hours, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ls = (values - values[np.maximum(left, 0)]) / lw[:, None]
        rs = (values[np.maximum(right, 0)] - values) / rw[:, None]
        wl = (2 * rw + lw)[:, None]
        wr = (rw + 2 * lw)[:, None]
        interior = np.where(ls * rs > 0, (wl + wr) / (wl / ls + wr / rs), 0.0)
    # The end anchors' second gaps: the gap beyond the neighbour, on the same side.
    right2 = np.where(right >= 0, right[np.maximum(right, 0)], -1)
    left2 = np.where(left >= 0, left[np.maximum(left, 0)], -1)
    # `right` and `left` are themselves chain-checked, so their own neighbours share the chain.
    rw2 = np.where(
        right2 >= 0,
        anchor_hours[np.maximum(right2, 0)] - anchor_hours[np.maximum(right, 0)],
        np.nan,
    )
    lw2 = np.where(
        left2 >= 0, anchor_hours[np.maximum(left, 0)] - anchor_hours[np.maximum(left2, 0)], np.nan
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        rs2 = (values[np.maximum(right2, 0)] - values[np.maximum(right, 0)]) / rw2[:, None]
        ls2 = (values[np.maximum(left, 0)] - values[np.maximum(left2, 0)]) / lw2[:, None]
    start = _pchip_end_slope(
        width=np.broadcast_to(rw[:, None], rs.shape),
        next_width=np.broadcast_to(rw2[:, None], rs.shape),
        slope=rs,
        next_slope=rs2,
    )
    end = _pchip_end_slope(
        width=np.broadcast_to(lw[:, None], ls.shape),
        next_width=np.broadcast_to(lw2[:, None], ls.shape),
        slope=ls,
        next_slope=ls2,
    )
    has_left = (left >= 0)[:, None]
    has_right = (right >= 0)[:, None]
    slopes = np.where(
        has_left & has_right, interior, np.where(has_right, start, np.where(has_left, end, 0.0))
    )
    return np.where(np.isnan(slopes), 0.0, slopes)


# --- shortwave --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShortwaveFrame:
    """The clear-sky quantities every shortwave method shares for one trajectory.

    Attributes:
        clear_sky: Production's Haurwitz half-hour clear-sky mean (W/m2), shape (H,).
        window_clear_sky: Each window's mean of `clear_sky`, shape (W,).
        block: Each half-hour's daylight block (a new block starts where the clear sky turns
            positive), shape (H,).
        anchor_block: The block of each window's first sunlit half-hour (-1 if none), shape (W,).
    """

    clear_sky: np.ndarray
    window_clear_sky: np.ndarray
    block: np.ndarray
    anchor_block: np.ndarray


def shortwave_frame(*, grid: Grid, clear_sky: np.ndarray) -> ShortwaveFrame:
    """Return the shared clear-sky quantities of a trajectory, as production derives them."""
    sunlit = clear_sky > 0
    starts = sunlit & np.concatenate([[True], ~sunlit[:-1]])
    block = np.cumsum(starts)
    window_clear = np.add.reduceat(clear_sky, grid.first_half_hour) / grid.counts
    first_sunlit = np.full(len(grid.counts), -1)
    sunlit_index = np.flatnonzero(sunlit)
    windows_with_sun, first_position = np.unique(grid.window_of[sunlit_index], return_index=True)
    first_sunlit[windows_with_sun] = sunlit_index[first_position]
    anchor_block = np.where(first_sunlit >= 0, block[np.maximum(first_sunlit, 0)], -1)
    return ShortwaveFrame(
        clear_sky=clear_sky, window_clear_sky=window_clear, block=block, anchor_block=anchor_block
    )


def _index_curve(
    *, grid: Grid, frame: ShortwaveFrame, native: np.ndarray, kind: CurveKind
) -> tuple[np.ndarray, np.ndarray]:
    """Return the half-hour clear-sky index through daylight anchors, and the anchors' usability.

    An anchor is a present window whose clear-sky mean reaches production's daylight floor; its
    index is the native mean over that clear-sky mean, placed at the window's midpoint. Anchors
    join within one daylight block and one segment of present windows, as production's do. The
    index is NaN where no anchor of the half-hour's block and segment exists.
    """
    missing = _missing_windows(native=native)
    segment = _segments(grid=grid, missing=missing)
    usable = ~missing & (frame.window_clear_sky >= DAYLIGHT_FLOOR_W_M2) & (frame.anchor_block >= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        index = native / frame.window_clear_sky[:, None]
    # One chain per (segment, daylight block); the pairing below is unique for any sizes.
    chain = segment * (int(frame.block.max()) + 2) + frame.anchor_block
    chain = np.where(usable, chain, -2)
    query_chain = segment[grid.window_of] * (int(frame.block.max()) + 2) + frame.block
    curve = anchored_curve(
        anchor_hours=(grid.window_start + grid.window_end) / 2,
        anchor_values=np.where(usable[:, None], index, 0.0),
        usable=usable,
        chain=chain,
        query_hours=grid.middles,
        query_window=grid.window_of,
        query_chain=query_chain,
        kind=kind,
    )
    return curve, usable


def shortwave_production(*, grid: Grid, frame: ShortwaveFrame, native: np.ndarray) -> np.ndarray:
    """SW-P: production's linear clear-sky index between window midpoints, then a window rescale.

    Reproduces `ml_core.features._radiation._shape_short_wave`: the shape is the interpolated
    index (1 where no anchor exists) times the half-hour clear sky; each window's half-hours are
    scaled so that their mean equals the native mean; a window whose shape has a zero mean falls
    back to the clear-sky profile, and a window with no clear sky keeps its mean flat.
    """
    curve, _ = _index_curve(grid=grid, frame=frame, native=native, kind="linear")
    shape = np.where(np.isnan(curve), 1.0, curve) * frame.clear_sky[:, None]
    shape_mean = window_means(grid=grid, half_hours=shape)[grid.window_of]
    window_clear = frame.window_clear_sky[grid.window_of][:, None]
    g = native[grid.window_of]
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.where(
            shape_mean > 0,
            shape / shape_mean,
            np.where(window_clear > 0, frame.clear_sky[:, None] / window_clear, 1.0),
        )
    return g * factor


def _floor_windows(
    *, grid: Grid, frame: ShortwaveFrame, native: np.ndarray, out: np.ndarray, usable: np.ndarray
) -> np.ndarray:
    """Give every present window that is not an anchor a constant clear-sky index (mean kept).

    Dark half-hours of an anchor window are set to zero, and a sunlit half-hour of an anchor
    window that no curve reached (possible only if a window's sunlight fell in two daylight
    blocks) also takes the constant index.
    """
    missing = _missing_windows(native=native)
    out = np.where((frame.clear_sky <= 0)[:, None] & ~missing[grid.window_of][:, None], 0.0, out)
    floor = (~missing & ~usable)[grid.window_of][:, None] | (
        ~missing[grid.window_of][:, None] & np.isnan(out)
    )
    window_clear = frame.window_clear_sky[grid.window_of][:, None]
    g = native[grid.window_of]
    with np.errstate(invalid="ignore", divide="ignore"):
        held = np.where(window_clear > 0, g * frame.clear_sky[:, None] / window_clear, g)
    return np.where(floor, held, out)


def shortwave_index(
    *, grid: Grid, frame: ShortwaveFrame, native: np.ndarray, kind: CurveKind
) -> np.ndarray:
    """SW-L (linear) or SW-H (PCHIP): the clear-sky index through anchors, with no rescale.

    A window below the daylight floor keeps a constant index, so it keeps its own mean, as in
    experiment 743's spline.
    """
    curve, usable = _index_curve(grid=grid, frame=frame, native=native, kind=kind)
    values = curve * frame.clear_sky[:, None]
    return _floor_windows(grid=grid, frame=frame, native=native, out=values, usable=usable)


def shortwave_spline(*, grid: Grid, frame: ShortwaveFrame, native: np.ndarray) -> np.ndarray:
    """SW-S: experiment 743's mean-preserving spline of the clear-sky index."""
    result = spline.mean_preserving_spline(
        window_start_hours=grid.window_start,
        window_end_hours=grid.window_end,
        native=native,
        window_of=grid.window_of,
        middle_hours=grid.middles,
        clear_sky=frame.clear_sky,
    )
    return result.values


def shortwave_smooth_rescale(
    *, grid: Grid, frame: ShortwaveFrame, native: np.ndarray
) -> tuple[np.ndarray, int]:
    """SW-R: SW-H's shape times a PCHIP correction factor, refined until the means hold.

    Each iteration divides every anchor window's native mean by its current mean, passes a
    PCHIP curve through those factors at the window midpoints (within each daylight block and
    segment, flat beyond the ends), and multiplies the half-hours by the curve. Both factors are
    smooth, so the product has no corner at the midpoints. Stops when every anchor window with a
    positive native mean is within `RESCALE_TOLERANCE`, or after `RESCALE_ITERATIONS`.

    Args:
        grid: The window grid.
        frame: The half-hourly clear sky and daylight blocks.
        native: The window means (W, M), in W/m2.

    Returns:
        The half-hour means, and the number of iterations run.
    """
    curve, usable = _index_curve(grid=grid, frame=frame, native=native, kind="pchip")
    values = np.where(frame.clear_sky[:, None] > 0, curve * frame.clear_sky[:, None], 0.0)
    missing = _missing_windows(native=native)
    segment = _segments(grid=grid, missing=missing)
    big = int(frame.block.max()) + 2
    chain = np.where(usable, segment * big + frame.anchor_block, -2)
    query_chain = segment[grid.window_of] * big + frame.block
    target = np.where(usable[:, None], native, np.nan)
    iterations = 0
    while iterations < RESCALE_ITERATIONS:
        iterations += 1
        current = window_means(grid=grid, half_hours=np.where(np.isnan(values), 0.0, values))
        with np.errstate(invalid="ignore", divide="ignore"):
            factor = np.where(current > 0, target / current, 1.0)
        factor = np.where(usable[:, None], factor, 1.0)
        correction = anchored_curve(
            anchor_hours=(grid.window_start + grid.window_end) / 2,
            anchor_values=factor,
            usable=usable,
            chain=chain,
            query_hours=grid.middles,
            query_window=grid.window_of,
            query_chain=query_chain,
            kind="pchip",
        )
        values = np.where(
            frame.clear_sky[:, None] > 0,
            values * np.where(np.isnan(correction), 1.0, correction),
            0.0,
        )
        current = window_means(grid=grid, half_hours=np.where(np.isnan(values), 0.0, values))
        positive = usable[:, None] & (target > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            error = np.where(positive, np.abs(current / target - 1.0), 0.0)
        if error.max(initial=0.0) < RESCALE_TOLERANCE:
            break
    out = _floor_windows(grid=grid, frame=frame, native=native, out=values, usable=usable)
    return out, iterations


def shortwave_hold(*, grid: Grid, frame: ShortwaveFrame, native: np.ndarray) -> np.ndarray:
    """The shortwave step-hold reference: each window's clear-sky index held flat."""
    window_clear = frame.window_clear_sky[grid.window_of][:, None]
    g = native[grid.window_of]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(window_clear > 0, g * frame.clear_sky[:, None] / window_clear, g)


def shortwave(
    *, method: ShortwaveMethod, grid: Grid, frame: ShortwaveFrame, native: np.ndarray
) -> np.ndarray:
    """Return one shortwave method's half-hour means (W/m2), shape (H, M)."""
    match method:
        case "hold":
            return shortwave_hold(grid=grid, frame=frame, native=native)
        case "SW-P":
            return shortwave_production(grid=grid, frame=frame, native=native)
        case "SW-L":
            return shortwave_index(grid=grid, frame=frame, native=native, kind="linear")
        case "SW-H":
            return shortwave_index(grid=grid, frame=frame, native=native, kind="pchip")
        case "SW-S":
            return shortwave_spline(grid=grid, frame=frame, native=native)
        case "SW-R":
            return shortwave_smooth_rescale(grid=grid, frame=frame, native=native)[0]


# --- longwave and precipitation -------------------------------------------------------------


def midpoint_curve(*, grid: Grid, native: np.ndarray, kind: CurveKind) -> np.ndarray:
    """Return a linear or PCHIP curve through window means at window midpoints, flat at the ends.

    Evaluated at half-hour midpoints; anchors join only within a segment of present windows, as
    production's longwave does. LW-P is the PCHIP curve; LW-L and PR-L are the linear curve.
    """
    missing = _missing_windows(native=native)
    segment = _segments(grid=grid, missing=missing)
    return anchored_curve(
        anchor_hours=(grid.window_start + grid.window_end) / 2,
        anchor_values=np.where(missing[:, None], 0.0, native),
        usable=~missing,
        chain=segment,
        query_hours=grid.middles,
        query_window=grid.window_of,
        query_chain=segment[grid.window_of],
        kind=kind,
    )


def period_hold(*, grid: Grid, native: np.ndarray) -> np.ndarray:
    """The step-hold reference of a period mean: each window's mean held flat."""
    return native[grid.window_of]


def longwave_spline(*, grid: Grid, native: np.ndarray) -> np.ndarray:
    """LW-S: experiment 743's mean-preserving spline on raw longwave, with a constant weight.

    A constant clear sky of 1 makes every present window an anchor and the "index" the longwave
    itself, so the spline keeps every window's mean exactly; the non-negativity bound never
    binds for longwave.
    """
    result = spline.mean_preserving_spline(
        window_start_hours=grid.window_start,
        window_end_hours=grid.window_end,
        native=native,
        window_of=grid.window_of,
        middle_hours=grid.middles,
        clear_sky=np.ones(len(grid.window_of)),
        floor=0.0,
    )
    return result.values


def precipitation_production(*, grid: Grid, stamp_values: np.ndarray) -> np.ndarray:
    """PR-P: production's linear rate between stamps, evaluated at each half-hour's end label.

    Production treats a window's mean as a value at the window's end stamp and interpolates
    linearly between stamps (polars `interpolate`), so a half-hour next to a missing stamp is
    missing.

    Args:
        grid: The trajectory's grid.
        stamp_values: The value at each stamp, shape (K, M): the mean of the window ending there,
            NaN at the first stamp when no window ends there.

    Returns:
        The half-hour values, shape (H, M).
    """
    j = grid.window_of
    left, right = stamp_values[j], stamp_values[j + 1]
    fraction = ((grid.ends - grid.stamps[j]) / (grid.stamps[j + 1] - grid.stamps[j]))[:, None]
    out = left + (right - left) * fraction
    at_right = np.abs(grid.ends - grid.stamps[j + 1]) < TIME_TOLERANCE_HOURS
    return np.where(at_right[:, None], right, out)


def precipitation_mean_keeping(*, grid: Grid, native: np.ndarray) -> tuple[np.ndarray, int]:
    """PR-M: the least-curved non-negative half-hourly curve that keeps every window's mean.

    Dry windows (native mean below `DRY_MM_PER_HOUR`) are held at zero. Each wet stretch (a run of
    contiguous present wet windows) is solved by experiment 743's `minimum_curvature` programme
    with equal weights, together with up to `DRY_PAD_HALF_HOURS` zero half-hours of each dry
    neighbour, so the curve's curvature where it meets a dry window counts. Because the dry
    half-hours are fixed at zero, solving stretch by stretch gives the same curve as one solve
    over the whole trajectory. A missing window stays missing and ends a stretch without a pad.

    Args:
        grid: The window grid.
        native: The window means (W, M), in mm/h.

    Returns:
        The half-hour means (H, M), and the number of least-squares fallbacks of the programme.
    """
    missing = _missing_windows(native=native)
    out = np.full((len(grid.window_of), native.shape[1]), np.nan)
    fallbacks = 0
    for m in range(native.shape[1]):
        values = native[:, m]
        wet = ~missing & (values >= DRY_MM_PER_HOUR)
        dry = ~missing & ~wet
        dry_half_hour = dry[grid.window_of]
        column = np.where(dry_half_hour, 0.0, np.nan)
        j = 0
        n = len(values)
        while j < n:
            if not wet[j]:
                j += 1
                continue
            k = j
            while k + 1 < n and wet[k + 1]:
                k += 1
            first = grid.first_half_hour[j]
            last = grid.first_half_hour[k] + grid.counts[k]
            pad_before = DRY_PAD_HALF_HOURS if j > 0 and dry[j - 1] else 0
            pad_after = DRY_PAD_HALF_HOURS if k + 1 < n and dry[k + 1] else 0
            windows = grid.window_of[first:last] - j
            index = np.concatenate(
                [
                    np.zeros(pad_before, dtype=np.int64),
                    windows + (1 if pad_before else 0),
                    np.full(pad_after, windows.max() + (2 if pad_before else 1), dtype=np.int64),
                ]
            )
            targets = np.concatenate(
                [[0.0] if pad_before else [], values[j : k + 1], [0.0] if pad_after else []]
            )
            counts = np.bincount(index, minlength=len(targets)).astype(np.float64)
            weights = 1.0 / counts[index]
            solved, extra = spline.minimum_curvature(
                targets=targets,
                window_index=index,
                weights=weights,
                sunlit=np.ones(len(index), dtype=bool),
            )
            fallbacks += extra
            column[first:last] = solved[pad_before : len(solved) - pad_after]
            j = k + 1
        out[:, m] = column
    return out, fallbacks


def longwave(*, method: LongwaveMethod, grid: Grid, native: np.ndarray) -> np.ndarray:
    """Return one longwave method's half-hour values (W/m2), shape (H, M)."""
    match method:
        case "hold":
            return period_hold(grid=grid, native=native)
        case "LW-P":
            return midpoint_curve(grid=grid, native=native, kind="pchip")
        case "LW-L":
            return midpoint_curve(grid=grid, native=native, kind="linear")
        case "LW-S":
            return longwave_spline(grid=grid, native=native)


def precipitation(
    *, method: PrecipitationMethod, grid: Grid, native: np.ndarray, first_stamp_value: np.ndarray
) -> np.ndarray:
    """Return one precipitation method's half-hour rates, shape (H, M).

    Args:
        method: The method.
        grid: The trajectory's grid.
        native: The window means, shape (W, M).
        first_stamp_value: The value production reads at the first stamp, shape (M,): the mean of
            the window ending there in a continuous series, NaN at a run's lead 0.

    Returns:
        The half-hour rates.
    """
    match method:
        case "hold":
            return period_hold(grid=grid, native=native)
        case "PR-P":
            stamp_values = np.vstack([first_stamp_value[None, :], native])
            return precipitation_production(grid=grid, stamp_values=stamp_values)
        case "PR-L":
            return midpoint_curve(grid=grid, native=native, kind="linear")
        case "PR-M":
            return precipitation_mean_keeping(grid=grid, native=native)[0]


# --- instantaneous variables ----------------------------------------------------------------


def instant(
    *, method: InstantMethod, stamps: np.ndarray, values: np.ndarray, query_hours: np.ndarray
) -> np.ndarray:
    """Return one instantaneous method's values at the query times, shape (Q, M).

    IN-L is production's linear interpolation between stamps; IN-H is PCHIP, IN-A modified Akima
    (`makima`), and IN-C a not-a-knot cubic spline through the stamps. IN-C is the only method
    here with a continuous second derivative, so the only one with no corner at the stamps. A
    cubic spline is global, but a stamp's influence decays by a factor of 2 + sqrt(3), about 3.7,
    per stamp: 8 stamps away (2 days at 6-hourly steps) the influence is below 3e-5 of the
    stamp's value. The step-hold reference gives each query the value at the end stamp of its
    window. Every method holds the end values beyond the stamps.

    Args:
        method: The method.
        stamps: The stamps in hours, shape (K,).
        values: The value at each stamp, shape (K, M), with no NaN.
        query_hours: The query times, shape (Q,).

    Returns:
        The values at the query times.

    Raises:
        ValueError: If `values` holds a NaN.
    """
    if np.isnan(values).any():
        msg = "instantaneous values must be complete"
        raise ValueError(msg)
    q = np.clip(query_hours, stamps[0], stamps[-1])
    match method:
        case "hold":
            index = np.clip(np.searchsorted(stamps, q, side="left"), 0, len(stamps) - 1)
            return values[index]
        case "IN-L":
            right = np.clip(np.searchsorted(stamps, q, side="right"), 1, len(stamps) - 1)
            left = right - 1
            fraction = ((q - stamps[left]) / (stamps[right] - stamps[left]))[:, None]
            return values[left] + (values[right] - values[left]) * fraction
        case "IN-H":
            return PchipInterpolator(stamps, values, axis=0)(q)
        case "IN-A":
            return Akima1DInterpolator(stamps, values, axis=0, method="makima")(q)
        case "IN-C":
            return CubicSpline(stamps, values, axis=0, bc_type="not-a-knot")(q)


# --- diagnostics ------------------------------------------------------------------------------


@dataclass(frozen=True)
class KnotTerms:
    """The step and corner terms of a sampled series at each knot, each shape (knots, M).

    Attributes:
        change: The absolute change across the knot.
        neighbour_change: The mean absolute change one sample before and one sample after.
        corner: The absolute second difference at the knot.
        neighbour_corner: The mean absolute second difference one sample further out each side.
    """

    change: np.ndarray
    neighbour_change: np.ndarray
    corner: np.ndarray
    neighbour_corner: np.ndarray


def knot_terms(*, values: np.ndarray, positions: np.ndarray, knots: np.ndarray) -> KnotTerms:
    """Return the step and corner terms of a regularly sampled series at each knot.

    A knot that falls between samples i and i + 1 takes the change |x[i+1] - x[i]| and the
    neighbours |x[i] - x[i-1]| and |x[i+2] - x[i+1]|; its corner is the mean of |d2| at i and
    i + 1 (d2 the second difference), and its neighbouring corner the mean at i - 1 and i + 2.
    A knot on sample i takes the larger of the two changes touching i, the neighbours
    |x[i-1] - x[i-2]| and |x[i+2] - x[i+1]|, the corner |d2[i]|, and the neighbouring corner the
    mean at i - 1 and i + 1. A term whose stencil leaves the series or meets a NaN is NaN.

    Args:
        values: The series, shape (N, M).
        positions: Each sample's position in hours, shape (N,), evenly spaced: a period mean's
            midpoint, an instantaneous value's own time.
        knots: The knot times in hours, shape (K,).

    Returns:
        The four terms at each knot.
    """
    n = len(positions)
    step = positions[1] - positions[0]
    offset = (knots - positions[0]) / step
    on = np.abs(offset - np.round(offset)) < 1e-6
    i = np.where(on, np.round(offset), np.floor(offset)).astype(np.int64)
    padded = np.full((n + 6, values.shape[1]), np.nan)
    padded[3 : n + 3] = values

    def at(k: np.ndarray) -> np.ndarray:
        return padded[np.clip(k + 3, 0, n + 5)]

    def d2(k: np.ndarray) -> np.ndarray:
        return np.abs(at(k + 1) - 2 * at(k) + at(k - 1))

    oc = on[:, None]
    change = np.where(
        oc,
        np.maximum(np.abs(at(i) - at(i - 1)), np.abs(at(i + 1) - at(i))),
        np.abs(at(i + 1) - at(i)),
    )
    neighbour_change = np.where(
        oc,
        (np.abs(at(i - 1) - at(i - 2)) + np.abs(at(i + 2) - at(i + 1))) / 2,
        (np.abs(at(i) - at(i - 1)) + np.abs(at(i + 2) - at(i + 1))) / 2,
    )
    corner = np.where(oc, d2(i), (d2(i) + d2(i + 1)) / 2)
    neighbour_corner = np.where(oc, (d2(i - 1) + d2(i + 1)) / 2, (d2(i - 1) + d2(i + 2)) / 2)
    outside = (i < 2) | (i > n - 3)
    for term in (change, neighbour_change, corner, neighbour_corner):
        term[outside] = np.nan
    return KnotTerms(
        change=change,
        neighbour_change=neighbour_change,
        corner=corner,
        neighbour_corner=neighbour_corner,
    )


def knot_stencil_all(*, ok: np.ndarray, positions: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Return, per knot, whether `ok` holds at every sample that `knot_terms` reads for the knot.

    The stencil is samples i - 2 to i + 3 for a knot between samples i and i + 1, and i - 2 to
    i + 2 for a knot on sample i; a stencil that leaves the series gives False.

    Args:
        ok: One flag per sample, shape (N,).
        positions: Each sample's position in hours, evenly spaced, shape (N,).
        knots: The knot times in hours, shape (K,).

    Returns:
        One flag per knot, shape (K,).
    """
    n = len(positions)
    step = positions[1] - positions[0]
    offset = (knots - positions[0]) / step
    on = np.abs(offset - np.round(offset)) < 1e-6
    i = np.where(on, np.round(offset), np.floor(offset)).astype(np.int64)
    padded = np.zeros(n + 6, dtype=bool)
    padded[3 : n + 3] = ok
    out = np.ones(len(knots), dtype=bool)
    for shift in range(-2, 4):
        index = np.clip(i + shift + 3, 0, n + 5)
        needed = (shift <= 2) | ~on
        out &= padded[index] | ~needed
    return out


def hourly_from_half_hours(
    *, half_hours: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average half-hour means into hour means stamped at the hour's end.

    Args:
        half_hours: Half-hour means, shape (H, M).
        ends: Their end labels in hours, shape (H,).

    Returns:
        The hour ends (hours) and the hour means (NaN unless both half-hours are present).
    """
    on_hour = np.abs(ends - np.round(ends)) < TIME_TOLERANCE_HOURS
    index = np.flatnonzero(on_hour)
    index = index[index >= 1]
    previous = index - 1
    valid = np.abs(ends[previous] - (ends[index] - HALF_HOUR_HOURS)) < TIME_TOLERANCE_HOURS
    index, previous = index[valid], previous[valid]
    return ends[index], (half_hours[index] + half_hours[previous]) / 2


def dew_point_from_depression(*, temperature: np.ndarray, depression: np.ndarray) -> np.ndarray:
    """Return the dew point as the temperature minus the dew-point depression."""
    return temperature - depression


def relative_humidity(*, temperature: np.ndarray, dew_point: np.ndarray) -> np.ndarray:
    """Return the relative humidity (%) by the Magnus formula (17.625, 243.04 degrees C)."""
    a, b = 17.625, 243.04
    return 100.0 * np.exp(a * dew_point / (b + dew_point) - a * temperature / (b + temperature))
