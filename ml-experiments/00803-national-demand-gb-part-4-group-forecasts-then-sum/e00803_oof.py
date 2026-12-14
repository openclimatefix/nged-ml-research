"""Experiment 803: the out-of-fold split of the training weeks, and the knot clamp.

Stage 2 trains on group forecasts that stage 1 made without the forecast hour's own block. The
local dates are cut into blocks of `OOF_BLOCK_DAYS` days (4 weeks) counted from
`HELD_WEEK_ANCHOR`, and block number modulo `OOF_GROUPS` gives the group of a date. The
out-of-fold network of group `g` trains without the dates of its group and without the
`OOF_EMBARGO_DAYS` days on each side of each of its blocks, and forecasts the dates of its group.

A held block reads K1's monthly offset knot through `knot_position`. A network that trained on
both sides of a block would read an interpolated level there, and a test month never has one. The
held rows therefore read the last knot at or before the block's start (`clamp_knot_position`).
"""

import numpy as np
import polars as pl
from e00799_settings import RunSettings
from e00799_world import knot_position
from e00803_settings import HELD_WEEK_ANCHOR, OOF_BLOCK_DAYS, OOF_EMBARGO_DAYS, OOF_GROUPS

DAYS_PER_WEEK = 7


def _days(*, dates: pl.Expr) -> pl.Expr:
    """Return the days from `HELD_WEEK_ANCHOR` to each local date."""
    return (dates - pl.lit(HELD_WEEK_ANCHOR)).dt.total_days()


def block_number(*, dates: pl.Expr) -> pl.Expr:
    """Return the number of the 4-week block of each local date (negative before the anchor)."""
    return _days(dates=dates) // OOF_BLOCK_DAYS


def oof_group(*, dates: pl.Expr, groups: int = OOF_GROUPS) -> pl.Expr:
    """Return the out-of-fold group (0 to `groups` - 1) of each local date."""
    return block_number(dates=dates) % groups


def block_start(*, dates: pl.Expr) -> pl.Expr:
    """Return the first local date of the block of each local date."""
    return pl.lit(HELD_WEEK_ANCHOR) + pl.duration(days=block_number(dates=dates) * OOF_BLOCK_DAYS)


def week_start(*, dates: pl.Expr) -> pl.Expr:
    """Return the first local date of the 7-day week (from `HELD_WEEK_ANCHOR`) of each date."""
    weeks = _days(dates=dates) // DAYS_PER_WEEK
    return pl.lit(HELD_WEEK_ANCHOR) + pl.duration(days=weeks * DAYS_PER_WEEK)


def in_embargo(*, dates: pl.Expr, group: int, groups: int = OOF_GROUPS) -> pl.Expr:
    """Return whether each date lies within the embargo of a block of `group` but not inside it.

    Args:
        dates: A `Date` expression.
        group: The held group.
        groups: The number of out-of-fold groups.

    Returns:
        A Boolean expression: the last `OOF_EMBARGO_DAYS` days before a block of the group, or the
        first `OOF_EMBARGO_DAYS` days after one.
    """
    position = _days(dates=dates) % OOF_BLOCK_DAYS
    block = block_number(dates=dates)
    own = block % groups == group
    next_is_held = (block + 1) % groups == group
    previous_is_held = (block - 1) % groups == group
    before = next_is_held & (position >= OOF_BLOCK_DAYS - OOF_EMBARGO_DAYS)
    after = previous_is_held & (position < OOF_EMBARGO_DAYS)
    return ~own & (before | after)


def drop_group(*, frame: pl.DataFrame, group: int, groups: int = OOF_GROUPS) -> pl.DataFrame:
    """Return the rows an out-of-fold network of `group` may train or early-stop on.

    Args:
        frame: Rows with `local_date`.
        group: The held group.
        groups: The number of out-of-fold groups.

    Returns:
        The rows outside the group's blocks and outside their embargo days.
    """
    dates = pl.col("local_date")
    return frame.filter(
        (oof_group(dates=dates, groups=groups) != group)
        & ~in_embargo(dates=dates, group=group, groups=groups)
    )


def clamp_knot_position(
    *, settings: RunSettings, starts: pl.Series, position: np.ndarray
) -> np.ndarray:
    """Return each row's knot position clamped to the last knot at or before a start date.

    Args:
        settings: The run settings, whose `knot_start` places the knots.
        starts: Each row's block (or week) start, a `Date` series.
        position: Each row's own knot position, as `e00799_world.knot_position` gives it.

    Returns:
        The positions, each at most the floor of the start's knot position.
    """
    unique = (
        pl.DataFrame({"start": starts})
        .unique()
        .with_columns(time=pl.col("start").cast(pl.Datetime("us")))
    )
    unique = unique.with_columns(
        limit=knot_position(settings=settings, times=pl.col("time")).floor()
    )
    limit = (
        pl.DataFrame({"start": starts})
        .join(unique.select("start", "limit"), on="start", how="left")["limit"]
        .to_numpy()
    )
    return np.minimum(position, limit).astype(position.dtype)
