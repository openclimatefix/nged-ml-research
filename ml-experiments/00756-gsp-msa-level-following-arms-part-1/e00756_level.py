"""Experiment 756: the pieces that follow a level shift, with no data access.

- `night_mask` and `delta_input` build M2's input from the history tokens the network sees.
- `draw_steps` and `apply_steps` inject M1's persistent level steps into a batch.
- `detect_shifts` is the hindsight detector of the plan. It feeds the slices and the plots only. No
  fit or predict script imports it, and a test asserts that.
- `slice_of`, `follow_share`, and `seam_excess` are readings of the report.

The history of a sample is a (14, 48) matrix: row 0 is the newest day (age 2), and column `j` of
every row is the half-hour stamped 12:00 UTC plus `j` half-hours. The time order of a history token
is therefore `(13 - row) * 48 + column`.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import e00756_common as mine
import numpy as np

if TYPE_CHECKING:
    import torch  # ty: ignore[unresolved-import]

N_ROWS: Final[int] = 14
N_COLS: Final[int] = 48
N_TOKENS: Final[int] = N_ROWS * N_COLS
DAY_US: Final[int] = 86_400 * 1_000_000
MINUTE_US: Final[int] = 60_000_000
NIGHT_START_MINUTE: Final[int] = 22 * 60 + 30
NIGHT_END_MINUTE: Final[int] = 3 * 60
POWER_CLIP: Final[float] = 5.0
"""Experiment 713's clip of the standardised history power (`e00713_model.POWER_CLIP`)."""
HALF_HOURS_PER_NIGHT: Final[int] = 10


def night_mask(*, token_end_us: Any) -> Any:
    """Return which half-hours end from 22:30 to 03:00 UTC, the dark half-hours at both GSPs.

    Args:
        token_end_us: The UTC period-end stamp of each token in microseconds (a NumPy array or a
            torch tensor of any shape).

    Returns:
        A boolean array of the same shape and type family.
    """
    minute = (token_end_us // MINUTE_US) % (24 * 60)
    return (minute >= NIGHT_START_MINUTE) | (minute <= NIGHT_END_MINUTE)


def delta_input(
    *, hist_power: torch.Tensor, hist_visible: torch.Tensor, night: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return M2's input `Δ` and its flag, per sample.

    `Δ` is the mean standardised reading over the visible night tokens of the 2 newest history rows
    minus the same mean over all 14 rows, clipped at `DELTA_CLIP`. The flag is 1, and `Δ` is 0, when
    fewer than `DELTA_MIN_NIGHT` night tokens are visible in the 2 newest rows, or none is visible
    in all 14. The visibility is the one the network sees, after block dropout.

    Args:
        hist_power: (B, 14, 48) standardised power, 0 where not visible.
        hist_visible: (B, 14, 48) bool.
        night: (B, 14, 48) bool, `night_mask` of each token's end stamp.

    Returns:
        `Δ` of shape (B,) and the flag of shape (B,), both float32.
    """
    seen = (hist_visible & night).to(hist_power.dtype)
    weighted = hist_power * seen
    recent = slice(0, mine.DELTA_RECENT_ROWS)
    n_recent = seen[:, recent].sum(dim=(1, 2))
    n_all = seen.sum(dim=(1, 2))
    mean_recent = weighted[:, recent].sum(dim=(1, 2)) / n_recent.clamp_min(1.0)
    mean_all = weighted.sum(dim=(1, 2)) / n_all.clamp_min(1.0)
    flag = (n_recent < mine.DELTA_MIN_NIGHT) | (n_all == 0)
    delta = (mean_recent - mean_all).clamp(-mine.DELTA_CLIP, mine.DELTA_CLIP)
    delta = delta.masked_fill(flag, 0.0)
    return delta, flag.to(hist_power.dtype)


# --- M1: injected persistent level steps ----------------------------------------------------------


@dataclass
class StepDraw:
    """The steps drawn for one batch.

    Attributes:
        inject: (B,) bool, whether the sample carries a step.
        onset: (B,) int, the time-ordered position (0 to 671) of the first shifted history token;
            -1 where no step is injected.
        depth: (B,) float32, the signed step in standardised units; 0 where no step is injected.
        share: (B,) float32, the signed step as a share of capacity; 0 where none is injected.
    """

    inject: np.ndarray
    onset: np.ndarray
    depth: np.ndarray
    share: np.ndarray


def time_position() -> np.ndarray:
    """Return the (14, 48) time order of the history tokens: 0 is the oldest, 671 the newest."""
    rows = np.arange(N_ROWS)[:, None]
    return (N_ROWS - 1 - rows) * N_COLS + np.arange(N_COLS)[None, :]


def draw_steps(
    *, rng: np.random.Generator, hist_visible: np.ndarray, target_std: np.ndarray
) -> StepDraw:
    """Draw M1's steps for a batch.

    Each sample is injected with probability `STEP_PROB`. The onset is uniform over the sample's
    visible history tokens only, so no step starts at a token that the 24-hour power delay hides.
    The depth is uniform over `STEP_DEPTH_RANGE` as a share of capacity, with a random sign, and is
    converted to standardised units by the series' standard deviation of power over capacity.

    Args:
        rng: The generator, seeded by (seed, stage, pass) so that a rerun is identical.
        hist_visible: (B, 14, 48) bool.
        target_std: (B,) the standard deviation of the power over capacity of each sample's series.

    Returns:
        The draw. A sample with no visible token is never injected.
    """
    n = len(hist_visible)
    in_time_order = hist_visible[:, ::-1, :].reshape(n, N_TOKENS)
    count = in_time_order.sum(axis=1)
    inject = (rng.random(n) < mine.STEP_PROB) & (count > 0)
    pick = np.floor(rng.random(n) * np.maximum(count, 1)).astype(np.int64)
    visible_so_far = in_time_order.cumsum(axis=1)
    onset = (visible_so_far > pick[:, None]).argmax(axis=1)
    lo, hi = mine.STEP_DEPTH_RANGE
    share = rng.uniform(lo, hi, size=n) * rng.choice([-1.0, 1.0], size=n)
    share = np.where(inject, share, 0.0)
    return StepDraw(
        inject=inject,
        onset=np.where(inject, onset, -1),
        depth=(share / target_std).astype(np.float32),
        share=share.astype(np.float32),
    )


def apply_steps(
    *,
    hist_power: torch.Tensor,
    hist_visible: torch.Tensor,
    target: torch.Tensor,
    draw: StepDraw,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add each injected step to the visible history tokens from its onset and to the target row.

    A missing target token (NaN) stays NaN, and a token that is not visible stays 0.

    Args:
        hist_power: (B, 14, 48) standardised power, 0 where not visible.
        hist_visible: (B, 14, 48) bool.
        target: (B, 48) standardised target, NaN where a token is not a target.
        draw: The steps of `draw_steps`.

    Returns:
        The history power (clipped as the network clips it) and the target, with the steps added.
    """
    import torch  # ty: ignore[unresolved-import]

    device = hist_power.device
    depth = torch.from_numpy(draw.depth).to(device)
    onset = torch.from_numpy(draw.onset).to(device)
    position = torch.from_numpy(time_position()).to(device)
    shifted = hist_visible & (position[None] >= onset[:, None, None]) & (onset >= 0)[:, None, None]
    new_power = (hist_power + depth[:, None, None] * shifted).clamp(-POWER_CLIP, POWER_CLIP)
    new_power = torch.where(hist_visible, new_power, torch.zeros_like(new_power))
    new_target = target + depth[:, None]
    return new_power, new_target


# --- the hindsight detector -------------------------------------------------------------------


@dataclass(frozen=True)
class Onset:
    """A detected level shift.

    Attributes:
        day: The day number (days since 1970-01-01) of the night whose level starts the new level.
        sign: +1 for an increase of the night level, -1 for a decrease.
        size: The statistic in shares of capacity, signed.
    """

    day: int
    sign: int
    size: float


def night_levels(
    *, readings: np.ndarray, first_end_us: int, capacity: float
) -> tuple[int, np.ndarray]:
    """Return the night level of each day, in shares of capacity.

    The night level of day `d` is the mean reading over the night that ends on day `d` (the stamps
    22:30 of day d-1 to 03:00 of day d).

    Args:
        readings: Cleaned readings in MW on consecutive half-hours, NaN where missing.
        first_end_us: The period-end stamp of the first reading in microseconds.
        capacity: The effective capacity in MW.

    Returns:
        The day number of the first night and the night levels, one per day.
    """
    stamps = first_end_us + np.arange(len(readings), dtype=np.int64) * (30 * MINUTE_US)
    night = night_mask(token_end_us=stamps)
    night_day = (stamps + 90 * MINUTE_US) // DAY_US
    first_day = int(night_day[night].min())
    n_days = int(night_day[night].max()) - first_day + 1
    share = readings / capacity
    index = night_day[night] - first_day
    present = np.isfinite(share[night])
    total = np.bincount(index, weights=np.where(present, share[night], 0.0), minlength=n_days)
    count = np.bincount(index, weights=present.astype(np.float64), minlength=n_days)
    level = np.where(count >= mine.MIN_NIGHT_HALF_HOURS, total / np.maximum(count, 1), np.nan)
    return first_day, level


def _mean_of_valid(*, level: np.ndarray, lo: int, hi: int) -> float:
    """Return the mean of the finite levels in `[lo, hi)` when at least `MIN_NIGHTS` are finite."""
    window = level[max(lo, 0) : max(hi, 0)]
    finite = window[np.isfinite(window)]
    if lo < 0 or hi > len(level) or len(finite) < mine.MIN_NIGHTS:
        return float("nan")
    return float(finite.mean())


def detect_shifts(*, readings: np.ndarray, first_end_us: int, capacity: float) -> list[Onset]:
    """Return the onsets of the hindsight detector.

    The statistic of day `d` is the mean night level of days d to d+6 minus that of days d-7 to d-1
    (each with at least 5 nights). An onset is a day whose statistic is at least `SHIFT_THRESHOLD`
    in magnitude, is the largest in magnitude within 7 days either side, and lies at least 14 days
    after the previous onset. This function is for slices and plots only.

    Args:
        readings: Cleaned readings in MW on consecutive half-hours, NaN where missing.
        first_end_us: The period-end stamp of the first reading in microseconds.
        capacity: The effective capacity in MW.

    Returns:
        The onsets in time order.
    """
    first_day, level = night_levels(readings=readings, first_end_us=first_end_us, capacity=capacity)
    w = mine.SHIFT_WINDOW_DAYS
    n = len(level)
    stat = np.full(n, np.nan)
    for d in range(w, n - w + 1):
        after = _mean_of_valid(level=level, lo=d, hi=d + w)
        before = _mean_of_valid(level=level, lo=d - w, hi=d)
        stat[d] = after - before
    magnitude = np.where(np.isfinite(stat), np.abs(stat), -np.inf)
    onsets: list[Onset] = []
    for d in range(n):
        if magnitude[d] < mine.SHIFT_THRESHOLD:
            continue
        earlier = magnitude[max(d - w, 0) : d]
        later = magnitude[d + 1 : d + w + 1]
        if (len(earlier) and earlier.max() >= magnitude[d]) or (
            len(later) and later.max() > magnitude[d]
        ):
            continue
        if onsets and first_day + d - onsets[-1].day < mine.SHIFT_MIN_GAP_DAYS:
            continue
        onsets.append(Onset(day=first_day + d, sign=int(np.sign(stat[d])), size=float(stat[d])))
    return onsets


def slice_of(*, valid_us: np.ndarray, onsets: list[Onset]) -> np.ndarray:
    """Label each valid time `inside`, `after`, or `outside` by its days since the latest onset.

    `inside` is 0 to 14 days after an onset, `after` is 14 to 21 days after an onset, and `outside`
    is every other time. A time that is inside one onset's window and after another's is `inside`.

    Args:
        valid_us: Valid times in microseconds since the epoch.
        onsets: The detected onsets.

    Returns:
        An array of strings, one per valid time.
    """
    label = np.full(len(valid_us), "outside", dtype=object)
    for onset in onsets:
        age = (valid_us - onset.day * DAY_US) / DAY_US
        a_lo, a_hi = mine.AFTER_DAYS
        label[(age >= a_lo) & (age < a_hi) & (label == "outside")] = "after"
    for onset in onsets:
        age = (valid_us - onset.day * DAY_US) / DAY_US
        i_lo, i_hi = mine.INSIDE_DAYS
        label[(age >= i_lo) & (age < i_hi)] = "inside"
    return label


# --- readings of the report ---------------------------------------------------------------------


def follow_share(*, median_step: np.ndarray, median_clean: np.ndarray, depth: float) -> np.ndarray:
    """Return the share of an injected step that the median forecast follows, per column.

    Args:
        median_step: The median forecast with the step injected, shape (origins, columns).
        median_clean: The median forecast of the same origins without it, same shape.
        depth: The signed step, in the units of the medians.

    Returns:
        The mean over the origins of `(median_step - median_clean) / depth`, shape (columns,).
    """
    return ((median_step - median_clean) / depth).mean(axis=0)


def ideal_follow(*, kind: str) -> float:
    """Return the ideal follow share: 1 for a persistent step, 0 for a temporary move that ended."""
    if kind not in {"persistent", "temporary"}:
        msg = f"unknown kind {kind}"
        raise ValueError(msg)
    return 1.0 if kind == "persistent" else 0.0


def seam_excess(*, median: np.ndarray, valid_time: np.ndarray) -> float:
    """Return the mean excess change of the median across the 12:00 UTC lead-day seams.

    The seam change is the absolute change of the median between the half-hour before and the
    half-hour stamped 12:00 UTC. The excess is that change minus the mean of the changes just before
    and just after it, averaged over origins and seams.

    Args:
        median: The median forecast in points of capacity, shape (origins, valid times).
        valid_time: The valid times of the columns as `datetime64`, shape (valid times,).

    Returns:
        The mean excess.
    """
    change = np.abs(np.diff(median, axis=1))
    minute = ((valid_time - valid_time.astype("datetime64[D]")) / np.timedelta64(1, "m"))[1:]
    seams = np.flatnonzero(minute == 12 * 60)
    seams = seams[(seams >= 1) & (seams < change.shape[1] - 1)]
    if len(seams) == 0:
        return float("nan")
    excess = change[:, seams] - 0.5 * (change[:, seams - 1] + change[:, seams + 1])
    return float(np.nanmean(excess))
