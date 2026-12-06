# ruff: noqa: E501
"""Experiment 770: the injected level steps and the readings of the report, with no data access.

- `draw_steps` and `apply_steps` inject the persistent level steps of the step arms into a batch:
  M1 shifts the history and the target by the same step, M1P (the placebo) draws the target's depth
  and sign independently of the history's, and MH shifts the history only.
- `follow_share` and `seam_excess` are readings of the report.

The history of a sample is a (14, 48) matrix: row 0 is the newest day, and column `j` of every row
is the half-hour stamped 12:00 UTC plus `j` half-hours. The time order of a history token is
therefore `(13 - row) * 48 + column`.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import e00770_common as mine
import numpy as np

if TYPE_CHECKING:
    import torch  # ty: ignore[unresolved-import]

N_ROWS: Final[int] = 14
N_COLS: Final[int] = 48
N_TOKENS: Final[int] = N_ROWS * N_COLS
DAY_US: Final[int] = 86_400 * 1_000_000
MINUTE_US: Final[int] = 60_000_000
POWER_CLIP: Final[float] = 5.0
"""Experiment 713's clip of the standardised history power (`e00713_model.POWER_CLIP`)."""

StepMode = Literal["joint", "independent", "history_only"]
STEP_MODE_OF_ARM: Final[dict[str, StepMode]] = {
    "M1": "joint",
    "M1P": "independent",
    "MH": "history_only",
}
"""How each step arm shifts the target: with the history's step, by an independent draw, or not."""


@dataclass
class StepDraw:
    """The steps drawn for one batch.

    Attributes:
        inject: (B,) bool, whether the sample carries a step in its history.
        onset: (B,) int, the time-ordered position (0 to 671) of the first shifted history token;
            -1 where no step is injected.
        depth: (B,) float32, the history's signed step in standardised units; 0 where none.
        share: (B,) float32, the history's signed step as a share of capacity; 0 where none.
        target_depth: (B,) float32, the signed shift of the target row in standardised units.
        target_share: (B,) float32, the target's signed shift as a share of capacity.
    """

    inject: np.ndarray
    onset: np.ndarray
    depth: np.ndarray
    share: np.ndarray
    target_depth: np.ndarray
    target_share: np.ndarray


def time_position() -> np.ndarray:
    """Return the (14, 48) time order of the history tokens: 0 is the oldest, 671 the newest."""
    rows = np.arange(N_ROWS)[:, None]
    return (N_ROWS - 1 - rows) * N_COLS + np.arange(N_COLS)[None, :]


def _signed_depth(*, rng: np.random.Generator, n: int) -> np.ndarray:
    """Return `n` step depths, uniform over `STEP_DEPTH_RANGE` as a share of capacity, random sign."""
    lo, hi = mine.STEP_DEPTH_RANGE
    return rng.uniform(lo, hi, size=n) * rng.choice([-1.0, 1.0], size=n)


def draw_steps(
    *,
    rng: np.random.Generator,
    hist_visible: np.ndarray,
    target_std: np.ndarray,
    mode: StepMode = "joint",
    target_rng: np.random.Generator | None = None,
) -> StepDraw:
    """Draw the steps of a batch.

    Each sample is injected with probability `STEP_PROB`. The onset is uniform over the sample's
    visible history tokens only, so no step starts at a token that the power delay hides. The
    history's depth is uniform over `STEP_DEPTH_RANGE` as a share of capacity, with a random sign,
    and is converted to standardised units by the series' standard deviation of power over
    capacity. The history's draws come from `rng` alone and are the same in every mode, so the
    three step arms see the same history steps at the same seed, stage, and pass.

    The target's shift depends on `mode`. `joint` (M1) gives the target the history's step.
    `independent` (M1P) draws the target's depth and sign from `target_rng`, a generator of its
    own, so that the history's draws do not move. `history_only` (MH) leaves the target unshifted.

    Args:
        rng: The generator of the history's draws, seeded by (seed, stage, pass).
        hist_visible: (B, 14, 48) bool.
        target_std: (B,) the standard deviation of the power over capacity of each sample's series.
        mode: How the target is shifted.
        target_rng: The generator of the placebo's target draws; required for `independent`.

    Returns:
        The draw. A sample with no visible token is never injected.

    Raises:
        ValueError: If `mode` is `independent` and `target_rng` is None.
    """
    n = len(hist_visible)
    in_time_order = hist_visible[:, ::-1, :].reshape(n, N_TOKENS)
    count = in_time_order.sum(axis=1)
    inject = (rng.random(n) < mine.STEP_PROB) & (count > 0)
    pick = np.floor(rng.random(n) * np.maximum(count, 1)).astype(np.int64)
    visible_so_far = in_time_order.cumsum(axis=1)
    onset = (visible_so_far > pick[:, None]).argmax(axis=1)
    share = np.where(inject, _signed_depth(rng=rng, n=n), 0.0)
    if mode == "joint":
        target_share = share.copy()
    elif mode == "history_only":
        target_share = np.zeros(n)
    elif mode == "independent":
        if target_rng is None:
            msg = "the placebo draws its target steps from a generator of its own"
            raise ValueError(msg)
        target_share = np.where(inject, _signed_depth(rng=target_rng, n=n), 0.0)
    else:
        msg = f"unknown step mode {mode}"
        raise ValueError(msg)
    return StepDraw(
        inject=inject,
        onset=np.where(inject, onset, -1),
        depth=(share / target_std).astype(np.float32),
        share=share.astype(np.float32),
        target_depth=(target_share / target_std).astype(np.float32),
        target_share=target_share.astype(np.float32),
    )


def apply_steps(
    *,
    hist_power: torch.Tensor,
    hist_visible: torch.Tensor,
    target: torch.Tensor,
    draw: StepDraw,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add each injected step to the visible history tokens from its onset and the shift to the target.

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
    target_depth = torch.from_numpy(draw.target_depth).to(device)
    onset = torch.from_numpy(draw.onset).to(device)
    position = torch.from_numpy(time_position()).to(device)
    shifted = hist_visible & (position[None] >= onset[:, None, None]) & (onset >= 0)[:, None, None]
    new_power = (hist_power + depth[:, None, None] * shifted).clamp(-POWER_CLIP, POWER_CLIP)
    new_power = torch.where(hist_visible, new_power, torch.zeros_like(new_power))
    new_target = target + target_depth[:, None]
    return new_power, new_target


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


def seam_excess(*, median: np.ndarray, valid_minute: np.ndarray) -> float:
    """Return the mean excess change of the median across the 12:00 UTC lead-day seams.

    The seam change is the absolute change of the median between the half-hour before and the
    half-hour stamped 12:00 UTC. The excess is that change minus the mean of the changes just before
    and just after it, averaged over windows and seams.

    Args:
        median: The median forecast in points of capacity, shape (windows, 672).
        valid_minute: The minute of the UTC day of each column, shape (672,).

    Returns:
        The mean excess, NaN when no seam lies in the window.
    """
    change = np.abs(np.diff(median, axis=1))
    seams = np.flatnonzero(valid_minute[1:] == 12 * 60)
    seams = seams[(seams >= 1) & (seams < change.shape[1] - 1)]
    if len(seams) == 0:
        return float("nan")
    excess = change[:, seams] - 0.5 * (change[:, seams - 1] + change[:, seams + 1])
    return float(np.nanmean(excess))


def smoothness(*, median: np.ndarray) -> float:
    """Return the mean absolute half-hourly change of the median forecast.

    Args:
        median: The median forecast in points of capacity, shape (windows, 672).

    Returns:
        The mean over windows and half-hours of `|median[t + 1] - median[t]|`.
    """
    return float(np.nanmean(np.abs(np.diff(median, axis=1))))
