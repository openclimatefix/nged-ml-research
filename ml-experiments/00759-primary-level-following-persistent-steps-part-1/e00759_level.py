"""Experiment 759: the pure-numpy pieces that follow a level shift (no torch, no data access).

This file holds five groups of functions. Step 3 of the training chain (`e00759_train.py`) and the
scorers import them.

- **Steps.** `build_run_table`, `draw_epoch`, and `row_shifts` draw experiment 756's M1 rule
  translated to Primary NN v1: per forecast run (one Primary and one origin), with probability
  `STEP_PROB` a step of 3% to 30% of effective capacity starts at a random visible lag time and
  shifts every visible lag value from then on and every target of the run. `epoch_statistics`
  summarises a draw for the history files.
- **Readings.** `copied_share` is the least-squares slope of the median's change on the shift, over
  the rows whose day lag lies inside the shift. `lag_patterns` and `pattern_overlap` give the
  lag-pattern overlap that the plan pre-registers.
- **Recalibration.** `fit_map` and `apply_map` are the additive shift and spread factor of the
  reported arm P0-rc, a copy of the form of experiment 761's planned map.
- **M2 input.** `night_mask` and `delta_input_np` copy experiment 756's M2 input for the
  conditional arm P2. Nothing wires the input into a network here.
- **Context.** `RowContext` holds what the training hook needs to know about each training row.

The functions copy the form of `draw_steps`, `follow_share`, `night_mask`, and `delta_input` of
`e00756_level.py` and do not import them, because experiment 756's module works on a 14-by-48
history matrix, which Primary NN v1 does not have.
"""

from dataclasses import dataclass
from typing import Final

import e00759_common as paths
import numpy as np

MINUTE_US: Final[int] = 60_000_000
NIGHT_START_MINUTE: Final[int] = 22 * 60 + 30
NIGHT_END_MINUTE: Final[int] = 3 * 60
DELTA_RECENT_ROWS: Final[int] = 2
DELTA_MIN_NIGHT: Final[int] = 5
DELTA_CLIP: Final[float] = 3.0
SPREAD_BRACKET: Final[tuple[float, float]] = (0.25, 4.0)
SPREAD_BISECTION_STEPS: Final[int] = 60
BAND_COVERAGE: Final[float] = 0.90
RUN_MASK: Final[int] = (1 << paths.RUN_KEY_SHIFT) - 1


@dataclass(frozen=True)
class RowContext:
    """What the training hook knows about each row of a refit's training tensors.

    Every array is a NumPy array on the CPU with one entry per row of the tensors that
    `refit_tensors` returned, in the same order.
    """

    primary: np.ndarray
    origin_idx: np.ndarray
    day_idx: np.ndarray
    week_idx: np.ndarray
    day_visible: np.ndarray
    week_visible: np.ndarray
    is_val: np.ndarray
    lag_std: np.ndarray
    """(2,): the standard deviation of the day lag and the week lag, in capacity shares."""
    target_std: np.ndarray
    """One entry per row: the target's standard deviation over capacity, of the row's Primary."""


@dataclass(frozen=True)
class RunTable:
    """The forecast runs of one refit's training rows and their visible lag times (CSR layout)."""

    run_of_row: np.ndarray
    """(rows,) int64: the run of each row, or -1 for a validation row."""
    run_primary: np.ndarray
    run_origin_idx: np.ndarray
    offsets: np.ndarray
    """(runs + 1,) int64: where each run's lag times start in `times`."""
    times: np.ndarray
    """The visible lag grid indices, sorted within each run and unique."""
    time_keys: np.ndarray
    """Sorted `run << TIME_KEY_SHIFT | grid index` of every entry of `times`."""

    @property
    def n_runs(self) -> int:
        """Return the number of runs."""
        return len(self.run_primary)

    @property
    def counts(self) -> np.ndarray:
        """Return the number of visible lag times of each run."""
        return np.diff(self.offsets)


@dataclass(frozen=True)
class EpochDraw:
    """The steps drawn for one epoch, one entry per run."""

    inject: np.ndarray
    onset: np.ndarray
    """The grid index of the first shifted lag time; -1 where no step is injected."""
    share: np.ndarray
    """The signed lag step as a share of capacity; 0 where none."""
    target_share: np.ndarray
    """The signed target step as a share of capacity; 0 where none or for the lag-only arm."""


@dataclass(frozen=True)
class RowShifts:
    """The shifts to add to each training row's tensors this epoch (float32, one per row)."""

    add_day: np.ndarray
    add_week: np.ndarray
    add_z: np.ndarray


def build_run_table(
    *,
    primary: np.ndarray,
    origin_idx: np.ndarray,
    day_idx: np.ndarray,
    week_idx: np.ndarray,
    day_visible: np.ndarray,
    week_visible: np.ndarray,
    is_val: np.ndarray,
) -> RunTable:
    """Return the runs of the training rows and the lag times each run can see.

    A run is one (Primary, origin) among the training rows. Its lag times are the union of the day
    lags of its rows with a visible day lag and the week lags of its rows with a visible week lag.

    Args:
        primary: The Primary index of each row.
        origin_idx: The origin's grid index of each row.
        day_idx: The grid index of each row's day lag.
        week_idx: The grid index of each row's week lag.
        day_visible: Whether the row's day lag is present and not hidden by block dropout.
        week_visible: Likewise for the week lag.
        is_val: Validation-row flags; these rows belong to no run.

    Returns:
        The run table.
    """
    train = ~np.asarray(is_val, dtype=bool)
    key = (primary.astype(np.int64) << paths.RUN_KEY_SHIFT) | origin_idx.astype(np.int64)
    unique_keys, inverse = np.unique(key[train], return_inverse=True)
    run_of_row = np.full(len(primary), -1, dtype=np.int64)
    run_of_row[train] = inverse
    pair_runs = []
    pair_times = []
    for idx, visible in ((day_idx, day_visible), (week_idx, week_visible)):
        use = train & np.asarray(visible, dtype=bool) & (idx >= 0)
        pair_runs.append(run_of_row[use])
        pair_times.append(idx[use].astype(np.int64))
    runs = np.concatenate(pair_runs)
    times = np.concatenate(pair_times)
    assert (times < (1 << paths.TIME_KEY_SHIFT)).all(), "a grid index does not fit the time key"
    time_keys = np.unique((runs << paths.TIME_KEY_SHIFT) | times)
    run_of_time = time_keys >> paths.TIME_KEY_SHIFT
    offsets = np.concatenate(
        [[0], np.cumsum(np.bincount(run_of_time, minlength=len(unique_keys)))]
    ).astype(np.int64)
    return RunTable(
        run_of_row=run_of_row,
        run_primary=(unique_keys >> paths.RUN_KEY_SHIFT).astype(np.int64),
        run_origin_idx=(unique_keys & RUN_MASK).astype(np.int64),
        offsets=offsets,
        times=(time_keys & ((1 << paths.TIME_KEY_SHIFT) - 1)).astype(np.int64),
        time_keys=time_keys,
    )


def draw_epoch(
    *,
    table: RunTable,
    rng: np.random.Generator,
    placebo_rng: np.random.Generator | None,
    kind: paths.StepKind = "linked",
) -> EpochDraw:
    """Draw one epoch's steps.

    Arms P1, P1P, and P1L draw `inject`, `onset`, and the lag step from `rng` in the same order, so
    that the three arms share them exactly. P1P draws its independent target step from
    `placebo_rng` alone, and P1L has no target step.

    Args:
        table: The refit's run table.
        rng: The generator of the shared draws, seeded by `[seed, stage, epoch, STEP_SEED_TAG]`.
        placebo_rng: The generator of the placebo's target draws; required for `placebo`.
        kind: `linked`, `placebo`, or `lag_only`.

    Returns:
        The draw. A run with no visible lag time is never injected.
    """
    n = table.n_runs
    count = table.counts
    inject = (rng.random(n) < paths.STEP_PROB) & (count > 0)
    pick = np.floor(rng.random(n) * np.maximum(count, 1)).astype(np.int64)
    first = np.minimum(table.offsets[:-1] + pick, max(len(table.times) - 1, 0))
    onset = np.where(inject, table.times[first] if len(table.times) else 0, -1)
    low, high = paths.STEP_DEPTH
    depth = rng.uniform(low, high, size=n)
    sign = rng.choice([-1.0, 1.0], size=n)
    share = np.where(inject, depth * sign, 0.0)
    if kind == "linked":
        target = share.copy()
    elif kind == "placebo":
        if placebo_rng is None:
            msg = "the placebo arm needs a placebo generator"
            raise ValueError(msg)
        placebo_depth = placebo_rng.uniform(low, high, size=n)
        placebo_sign = placebo_rng.choice([-1.0, 1.0], size=n)
        target = np.where(inject, placebo_depth * placebo_sign, 0.0)
    elif kind == "lag_only":
        target = np.zeros(n)
    else:
        msg = f"no steps are drawn for kind {kind!r}"
        raise ValueError(msg)
    return EpochDraw(inject=inject, onset=onset.astype(np.int64), share=share, target_share=target)


def row_shifts(
    *,
    table: RunTable,
    draw: EpochDraw,
    day_idx: np.ndarray,
    week_idx: np.ndarray,
    day_visible: np.ndarray,
    week_visible: np.ndarray,
    is_val: np.ndarray,
    lag_std: np.ndarray,
    target_std: np.ndarray,
) -> RowShifts:
    """Return each training row's standardised shifts of the day lag, the week lag, and the target.

    Every row of an injected run moves its target by `target_share / target_std`. A row's day lag
    moves by `share / lag_std[0]` when the lag is visible and at or after the run's onset, and the
    week lag likewise. Validation rows are never shifted.

    Args:
        table: The run table of the training rows.
        draw: The epoch's draw of which runs are injected, with their onsets and shares.
        day_idx: Each row's day-lag time index.
        week_idx: Each row's week-lag time index.
        day_visible: Whether each row's day lag is visible.
        week_visible: Whether each row's week lag is visible.
        is_val: Whether each row is a validation row.
        lag_std: The standard deviations of the day lag and the week lag.
        target_std: The standard deviation of the target.

    Returns:
        The day-lag, week-lag, and target shifts of every row.

    Raises:
        AssertionError: If an onset is not one of its run's visible lag times, or lies after the
            origin minus `CAP_STEPS` half-hours (the look-ahead guard).
    """
    runs = np.flatnonzero(draw.inject)
    if len(runs):
        keys = (runs << paths.TIME_KEY_SHIFT) | draw.onset[runs]
        position = np.searchsorted(table.time_keys, keys)
        position = np.minimum(position, len(table.time_keys) - 1)
        assert (table.time_keys[position] == keys).all(), "an onset is not a visible lag time"
        assert (draw.onset[runs] <= table.run_origin_idx[runs] - paths.CAP_STEPS).all(), (
            "an onset lies within 24 hours of the origin"
        )
    run = table.run_of_row
    in_run = (run >= 0) & ~np.asarray(is_val, dtype=bool)
    safe = np.where(in_run, run, 0)
    active = in_run & draw.inject[safe]
    onset = draw.onset[safe]
    share = draw.share[safe]
    add_day = np.where(
        active & np.asarray(day_visible, dtype=bool) & (day_idx >= onset),
        share / lag_std[0],
        0.0,
    )
    add_week = np.where(
        active & np.asarray(week_visible, dtype=bool) & (week_idx >= onset),
        share / lag_std[1],
        0.0,
    )
    add_z = np.where(active, draw.target_share[safe] / target_std, 0.0)
    return RowShifts(
        add_day=add_day.astype(np.float32),
        add_week=add_week.astype(np.float32),
        add_z=add_z.astype(np.float32),
    )


def epoch_statistics(*, table: RunTable, draw: EpochDraw, shifts: RowShifts) -> dict[str, float]:
    """Return the per-epoch step statistics that the history files hold.

    `injected_run_share` is the injected runs over the runs with at least one visible lag time.
    `mean_abs_share` is the mean absolute lag step over the injected runs. The three row shares are
    taken over the training rows (those in a run).
    """
    eligible = int((table.counts > 0).sum())
    injected = int(draw.inject.sum())
    train = table.run_of_row >= 0
    n_train = max(int(train.sum()), 1)
    return {
        "injected_run_share": injected / max(eligible, 1),
        "mean_abs_share": float(np.abs(draw.share[draw.inject]).mean()) if injected else 0.0,
        "share_rows_day_shifted": float((shifts.add_day[train] != 0).sum() / n_train),
        "share_rows_week_shifted": float((shifts.add_week[train] != 0).sum() / n_train),
        "share_rows_target_shifted": float((shifts.add_z[train] != 0).sum() / n_train),
    }


# --- readings: copied share and lag patterns --------------------------------------------------


def day_shifted_mask(*, day_idx: np.ndarray, day_visible: np.ndarray, onset_idx: int) -> np.ndarray:
    """Return the rows whose day lag lies at or after a persistent step's onset half-hour."""
    return np.asarray(day_visible, dtype=bool) & (day_idx >= onset_idx)


def copied_share(*, change: np.ndarray, shift: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Return the share of an injected shift that the median forecast copies.

    The share is the least-squares slope of the median's change on the shift, `sum(change * shift) /
    sum(shift ** 2)`, over the rows in `mask` (all rows by default). A bank file holds the shift and
    both medians only for rows whose day lag lies inside the shift, so the mask restricts the
    divisor to the rows from the onset half-hour on.

    Args:
        change: The median with the shift minus the median without it, in capacity shares.
        shift: The signed shift each row's lag carries, in capacity shares.
        mask: The rows to read; None reads every row.

    Returns:
        The slope; NaN when the shifts are all zero.
    """
    c = np.asarray(change, dtype=np.float64)
    s = np.asarray(shift, dtype=np.float64)
    if mask is not None:
        c, s = c[mask], s[mask]
    denominator = float((s**2).sum())
    return float((c * s).sum() / denominator) if denominator > 0 else float("nan")


LAG_PATTERNS: Final[tuple[str, ...]] = ("day only", "week only", "both")


def lag_patterns(*, day_shifted: np.ndarray, week_shifted: np.ndarray) -> dict[str, float]:
    """Return the share of the shifted rows with each lag pattern.

    Rows with neither lag shifted are not counted. The three shares sum to 1 when any row has a
    shifted lag, and are all 0 otherwise.
    """
    d = np.asarray(day_shifted, dtype=bool)
    w = np.asarray(week_shifted, dtype=bool)
    total = int((d | w).sum())
    if total == 0:
        return dict.fromkeys(LAG_PATTERNS, 0.0)
    return {
        "day only": float((d & ~w).sum() / total),
        "week only": float((~d & w).sum() / total),
        "both": float((d & w).sum() / total),
    }


def pattern_overlap(
    *,
    persistent: dict[str, float],
    temporary: dict[str, float],
    min_share: float = paths.LAG_OVERLAP_MIN_SHARE,
) -> float:
    """Return the share of persistent-step rows whose lag pattern a temporary shift also produces.

    A pattern counts as produced by temporary shifts when it makes up at least `min_share` of the
    temporary shifts' shifted rows.
    """
    return float(sum(persistent[p] for p in LAG_PATTERNS if temporary[p] >= min_share))


# --- recalibration (arm P0-rc) -----------------------------------------------------------------


def fit_map(
    *, y: np.ndarray, q05: np.ndarray, q50: np.ndarray, q95: np.ndarray
) -> tuple[float, float]:
    """Return the additive shift and the spread factor fitted on earlier rows.

    The shift is the median of `y - q50`. The spread factor `s` is found by bisection (over 0.25 to
    4, 60 steps) so that `BAND_COVERAGE` of the rows satisfy `q50 + shift + s * (q05 - q50) <= y <=
    q50 + shift + s * (q95 - q50)`.

    Args:
        y: The readings of the earlier rows.
        q05: The forecast's 5% quantile at those rows.
        q50: The forecast's median at those rows.
        q95: The forecast's 95% quantile at those rows.

    Returns:
        `(shift, spread)`; `(0.0, 1.0)` when no row is given.
    """
    if len(y) == 0:
        return 0.0, 1.0
    y64 = np.asarray(y, dtype=np.float64)
    centre = np.asarray(q50, dtype=np.float64)
    shift = float(np.median(y64 - centre))
    low = np.asarray(q05, dtype=np.float64) - centre
    high = np.asarray(q95, dtype=np.float64) - centre
    residual = y64 - centre - shift

    def coverage(spread: float) -> float:
        return float(np.mean((residual >= spread * low) & (residual <= spread * high)))

    lo, hi = SPREAD_BRACKET
    if coverage(lo) >= BAND_COVERAGE:
        return shift, lo
    if coverage(hi) <= BAND_COVERAGE:
        return shift, hi
    for _ in range(SPREAD_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if coverage(mid) < BAND_COVERAGE:
            lo = mid
        else:
            hi = mid
    return shift, 0.5 * (lo + hi)


def apply_map(*, q: np.ndarray, shift: float, spread: float) -> np.ndarray:
    """Return the 11 quantiles recalibrated: `q50 + shift + spread * (q - q50)`, sorted per row."""
    centre = q[:, 5:6]
    out = centre + shift + spread * (q - centre)
    return np.sort(out, axis=1)


def fit_from_history(
    *,
    valid_us: np.ndarray,
    y: np.ndarray,
    q05: np.ndarray,
    q50: np.ndarray,
    q95: np.ndarray,
    cutoff_us: int,
) -> tuple[float, float]:
    """Return `fit_map` of the rows whose valid time is before `cutoff_us`.

    No row at or after the cutoff enters the fit, whatever its reading holds.
    """
    use = valid_us < cutoff_us
    return fit_map(y=y[use], q05=q05[use], q50=q50[use], q95=q95[use])


# --- M2 input (arm P2, conditional) ------------------------------------------------------------


def night_mask(*, token_end_us: np.ndarray) -> np.ndarray:
    """Return which half-hours end from 22:30 to 03:00 UTC, the dark half-hours at the Primaries."""
    minute = (token_end_us // MINUTE_US) % (24 * 60)
    return (minute >= NIGHT_START_MINUTE) | (minute <= NIGHT_END_MINUTE)


def delta_input_np(
    *, hist_power: np.ndarray, hist_visible: np.ndarray, night: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return M2's input and its flag, per sample, as experiment 756 defines them.

    The input is the mean standardised reading over the visible night half-hours of the 2 newest
    history rows minus the mean over all rows, clipped at `DELTA_CLIP`. The flag is 1, and the input
    0, where fewer than `DELTA_MIN_NIGHT` night half-hours are visible in the 2 newest rows or none
    in all rows.

    Args:
        hist_power: (B, rows, 48) standardised power, newest row first.
        hist_visible: (B, rows, 48) bool.
        night: (B, rows, 48) bool.

    Returns:
        The input and the flag, each of shape (B,).
    """
    seen = (hist_visible & night).astype(hist_power.dtype)
    weighted = hist_power * seen
    n_recent = seen[:, :DELTA_RECENT_ROWS].sum(axis=(1, 2))
    n_all = seen.sum(axis=(1, 2))
    mean_recent = weighted[:, :DELTA_RECENT_ROWS].sum(axis=(1, 2)) / np.maximum(n_recent, 1.0)
    mean_all = weighted.sum(axis=(1, 2)) / np.maximum(n_all, 1.0)
    flag = (n_recent < DELTA_MIN_NIGHT) | (n_all == 0)
    delta = np.clip(mean_recent - mean_all, -DELTA_CLIP, DELTA_CLIP)
    return np.where(flag, 0.0, delta), flag.astype(hist_power.dtype)
