"""Masking patterns, fills, and climatology of experiment 813.

A masked row loses information and never gains any: a row's inputs are a function of that row's own
weather, its run, its farm, and its lead, never of another run. All draws are deterministic
functions of (seed, run day, farm, lead), so every arm sees the same masked rows.
"""

from datetime import datetime, timedelta
from typing import Final, NamedTuple

import e00813_common as paths
import numpy as np

MASK64: Final[int] = (1 << 64) - 1
N_WEATHER: Final[int] = len(paths.WEATHER)
PL_INDEX: Final[int] = paths.WEATHER.index("pl_mean")
NONNEGATIVE: Final[tuple[str, ...]] = (
    "ghi_mean",
    "wind_mean",
    "relative_humidity",
    "precipitation",
    "pl_mean",
)
SHARED_DRAW: Final[tuple[str, ...]] = ("ghi_mean", "pl_mean", "cell_mean")
"""Columns that are strongly correlated across members, so a member subset shifts them together."""
PATTERN_NAMES: Final[tuple[str, ...]] = tuple(paths.TRAIN_PATTERN_WEIGHTS)


def uniform(*, keys: np.ndarray, salt: int) -> np.ndarray:
    """Return a deterministic uniform [0, 1) draw per integer key (splitmix64 of key and salt)."""
    z = (keys.astype(np.uint64) + np.uint64((salt * 0x9E3779B97F4A7C15 + 0x1234567) & MASK64)) * (
        np.uint64(0x9E3779B97F4A7C15)
    )
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


class Mask(NamedTuple):
    """Which weather is missing: whole-weather loss per row and surviving members per row."""

    w_missing: np.ndarray
    members: np.ndarray


def no_mask(*, n: int) -> Mask:
    """Return the mask of full weather."""
    return Mask(np.zeros(n, dtype=bool), np.full(n, paths.N_MEMBERS, dtype=np.int64))


def whole_mask(*, n: int) -> Mask:
    """Return the mask of weather missing on every row."""
    return Mask(np.ones(n, dtype=bool), np.full(n, paths.N_MEMBERS, dtype=np.int64))


def members_mask(*, n: int, k: int) -> Mask:
    """Return the mask in which `k` of the 51 members survive on every row."""
    return Mask(np.zeros(n, dtype=bool), np.full(n, k, dtype=np.int64))


def training_mask(
    *, run_day: np.ndarray, farm: np.ndarray, lead_hours: np.ndarray, seed: int
) -> Mask:
    """Draw the training mask: each run takes one pattern and one parameter.

    The pattern odds are `TRAIN_PATTERN_WEIGHTS`.

    Args:
        run_day: The run's day number (days since 1970-01-01), an integer per row.
        farm: The farm's index, an integer per row.
        lead_hours: The lead of each row in hours.
        seed: The fit's seed.

    Returns:
        The mask of every row.
    """
    n = len(run_day)
    u_pattern = uniform(keys=run_day, salt=1000 + seed)
    u_param = uniform(keys=run_day, salt=2000 + seed)
    u_farm = uniform(keys=run_day * 64 + farm, salt=3000 + seed)
    edges = np.cumsum(list(paths.TRAIN_PATTERN_WEIGHTS.values()))
    pattern = np.minimum(np.searchsorted(edges, u_pattern, side="right"), len(PATTERN_NAMES) - 1)
    w_missing = np.zeros(n, dtype=bool)
    members = np.full(n, paths.N_MEMBERS, dtype=np.int64)

    def pick(values: tuple[float, ...] | tuple[int, ...]) -> np.ndarray:
        index = np.minimum((u_param * len(values)).astype(int), len(values) - 1)
        return np.asarray(values)[index]

    names = np.asarray(PATTERN_NAMES)[pattern]
    w_missing |= names == "whole"
    w_missing |= (names == "cutoff") & (lead_hours >= pick(paths.CUTOFF_HOURS))
    w_missing |= (names == "short") & (lead_hours >= pick(paths.SHORT_RUN_HOURS))
    w_missing |= (names == "cells") & (u_farm < pick(paths.CELL_SHARES))
    is_members = names == "members"
    members[is_members] = pick(paths.MEMBER_COUNTS)[is_members].astype(np.int64)
    return Mask(w_missing, members)


def member_noise_scale(*, k: np.ndarray) -> np.ndarray:
    """Return the factor on the member standard deviation of a mean of `k` of 51 members.

    The variance of a mean of `k` members drawn without replacement from 51 (population standard
    deviation `s`) is `s^2 / k * (51 - k) / 50`, which is zero at `k = 51`.
    """
    n = paths.N_MEMBERS
    return np.sqrt(np.maximum(1.0 / k - 1.0 / n, 0.0) * n / (n - 1.0))


def sd_matrix(*, columns: dict[str, np.ndarray]) -> tuple[np.ndarray, int]:
    """Return the (rows, 8) member standard deviations and the number of null values replaced.

    `pressure_surface` has no stored standard deviation (zeros). A null standard deviation is
    replaced by zero (no noise), and the count of replaced values is returned so that the caller
    can record it.
    """
    n = len(next(iter(columns.values())))
    out = np.zeros((n, N_WEATHER))
    n_null = 0
    for j, name in enumerate(paths.WEATHER):
        sd_name = paths.SD_COLUMN.get(name)
        if sd_name is not None:
            raw = columns[sd_name].astype(np.float64)
            n_null += int((~np.isfinite(raw)).sum())
            out[:, j] = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    return out, n_null


def clip_weather(weather: np.ndarray) -> np.ndarray:
    """Clip the columns that cannot be negative (and humidity above 100)."""
    out = weather.copy()
    for name in NONNEGATIVE:
        j = paths.WEATHER.index(name)
        out[:, j] = np.maximum(out[:, j], 0.0)
    j = paths.WEATHER.index("relative_humidity")
    out[:, j] = np.minimum(out[:, j], 100.0)
    return out


def with_member_noise(
    *, weather: np.ndarray, sd: np.ndarray, members: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Return `weather` plus the sampling noise of a mean over `members` surviving members."""
    scale = member_noise_scale(k=members)[:, None]
    return clip_weather(weather + sd * scale * z)


def hash_normal(*, keys: np.ndarray, salt: int) -> np.ndarray:
    """Return a (len(keys), 8) deterministic standard normal draw (Box-Muller on two uniforms).

    The columns of `SHARED_DRAW` take one common draw.
    """
    cols = []
    for j in range(N_WEATHER):
        u1 = np.clip(uniform(keys=keys, salt=salt * 31 + 2 * j), 1e-12, 1.0)
        u2 = uniform(keys=keys, salt=salt * 31 + 2 * j + 1)
        cols.append(np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2))
    draws = np.stack(cols, axis=1)
    for name in SHARED_DRAW:
        draws[:, paths.WEATHER.index(name)] = draws[:, paths.WEATHER.index(SHARED_DRAW[0])]
    return draws


class Climatology(NamedTuple):
    """One farm's weather climatology by day of year (366) and half-hour (48), with its sums.

    `count`, `total`, and `squares` are the sums over the circular window, so a training row's own
    value can be removed again (leave-one-out).
    """

    mean: np.ndarray
    sd: np.ndarray
    count: np.ndarray
    total: np.ndarray
    squares: np.ndarray
    window_days: np.ndarray
    true_count: np.ndarray
    fallback: np.ndarray

    def lookup(
        self, *, doy: np.ndarray, hh: np.ndarray, own: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean and standard deviation at the cells; remove `own` rows' value if given.

        Args:
            doy: The day-of-year index of each row.
            hh: The half-hour index of each row.
            own: The rows' own weather values to leave out, or None.

        Returns:
            The mean and the standard deviation of each row's cell.

        Raises:
            ValueError: If a leave-one-out cell has no other value.
        """
        if own is None:
            return self.mean[doy, hh], self.sd[doy, hh]
        n = self.count[doy, hh][:, None]
        if (n < 2).any():
            msg = "a leave-one-out climatology cell has no other value"
            raise ValueError(msg)
        mean = (self.total[doy, hh] - own) / (n - 1.0)
        variance = np.maximum((self.squares[doy, hh] - own**2) / (n - 1.0) - mean**2, 0.0)
        # A fallback cell holds the farm's overall mean and spread (made-up sums): no own value is
        # subtracted there.
        fallback = self.fallback[doy, hh][:, None]
        return (
            np.where(fallback, self.mean[doy, hh], mean),
            np.where(fallback, self.sd[doy, hh], np.sqrt(variance)),
        )


def cell_index(*, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the day-of-year index (0 to 365) and half-hour index (0 to 47) of UTC datetime64."""
    t = time.astype("datetime64[m]")
    day = t.astype("datetime64[D]")
    year_start = day.astype("datetime64[Y]").astype("datetime64[D]")
    year = day.astype("datetime64[Y]").astype(int) + 1970
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    doy = (day - year_start).astype(int)
    # Index 366-day years by month-day so that 29 February has its own cell: shift the days after
    # 28 February in non-leap years by one.
    after_feb = doy >= 59
    doy = np.where(~leap & after_feb, doy + 1, doy)
    minutes = (t - day.astype("datetime64[m]")).astype(int)
    return doy, (minutes // 30) % 48


def build_climatology(*, time: np.ndarray, weather: np.ndarray) -> Climatology:
    """Return the circular-window climatology of one farm's analysis weather.

    Args:
        time: The unique UTC valid times, datetime64, of the farm's training rows.
        weather: The (rows, 8) analysis weather at those times.

    Returns:
        Mean and standard deviation (population) per day of year and half-hour, each over the
        narrowest of the circular windows `CLIM_WINDOWS_DAYS` (centred on the day) that holds at
        least `CLIM_MIN_COUNT` values.
    """
    doy, hh = cell_index(time=time)
    count = np.zeros((366, 48))
    total = np.zeros((366, 48, N_WEATHER))
    squares = np.zeros((366, 48, N_WEATHER))
    np.add.at(count, (doy, hh), 1.0)
    np.add.at(total, (doy, hh), weather)
    np.add.at(squares, (doy, hh), weather**2)

    def window(a: np.ndarray, half: int) -> np.ndarray:
        out = np.zeros_like(a)
        for shift in range(-half, half + 1):
            out += np.roll(a, shift, axis=0)
        return out

    n = np.zeros_like(count)
    s1 = np.zeros_like(total)
    s2 = np.zeros_like(squares)
    chosen = np.zeros((366, 48), dtype=np.int64)
    unset = np.ones((366, 48), dtype=bool)
    for days in paths.CLIM_WINDOWS_DAYS:
        n_w, s1_w, s2_w = (
            window(count, days // 2),
            window(total, days // 2),
            window(squares, days // 2),
        )
        widest = n_w
        take = unset & (n_w >= paths.CLIM_MIN_COUNT)
        n[take], s1[take], s2[take] = n_w[take], s1_w[take], s2_w[take]
        chosen[take] = days
        unset &= ~take
    # A cell with too few values in the widest window (a night half-hour) has no daylight rows to
    # look up; give it the farm's overall mean so that an index into it is defined.
    fallback = unset.copy()
    true_count = np.where(fallback, widest, n)
    if unset.any():
        overall = total.sum(axis=(0, 1)) / count.sum()
        overall_sq = squares.sum(axis=(0, 1)) / count.sum()
        n[unset] = float(paths.CLIM_MIN_COUNT)
        s1[unset] = overall * paths.CLIM_MIN_COUNT
        s2[unset] = overall_sq * paths.CLIM_MIN_COUNT
    mean = s1 / n[..., None]
    variance = np.maximum(s2 / n[..., None] - mean**2, 0.0)
    return Climatology(
        mean=mean,
        sd=np.sqrt(variance),
        count=n,
        total=s1,
        squares=s2,
        window_days=chosen,
        true_count=true_count,
        fallback=fallback,
    )


def design(
    *,
    weather: np.ndarray,
    sun: np.ndarray,
    mask: Mask,
    arm: str,
    fill_mean: np.ndarray,
    clim_mean: np.ndarray | None,
    clim_sd: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the input matrix and the mixture centre of one arm for rows with a mask applied.

    Args:
        weather: The (rows, 8) weather after any member noise, before whole-weather loss.
        sun: The (rows, 3) sun-position columns.
        mask: The rows' mask.
        arm: `A` (fill with the training mean) or `B` (fill with the weather climatology).
        fill_mean: The (8,) training mean of each weather column on full-weather rows.
        clim_mean: For arm B, the (rows, 8) climatological mean at each row's time.
        clim_sd: For arm B, the (rows, 8) climatological standard deviation.

    Returns:
        The inputs (11 columns, then `w_missing`, `member_share`, and for arm B the 8 climatological
        standard deviations) and the mixture centre (the filled `pl_mean`).

    Raises:
        ValueError: If arm B lacks its climatology.
    """
    w = weather.copy()
    miss = mask.w_missing
    if arm == "A":
        w[miss] = fill_mean
    else:
        if clim_mean is None or clim_sd is None:
            msg = "arm B needs the climatological mean and spread"
            raise ValueError(msg)
        w[miss] = clim_mean[miss]
        spread_source = clim_sd
    share = 1.0 - mask.members / paths.N_MEMBERS
    share = np.where(miss, 0.0, share)
    columns = [w, sun, miss[:, None].astype(np.float64), share[:, None]]
    if arm == "B":
        spread = np.zeros_like(w)
        spread[miss] = spread_source[miss]
        columns.append(spread)
    x = np.concatenate(columns, axis=1)
    return x, x[:, PL_INDEX].copy()


def standardisation(
    *, x_original: np.ndarray, x_all: np.ndarray, arm: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and standard deviation of the inputs.

    The 11 original columns use the full-weather rows' mean and standard deviation (floor 1e-6), so
    full-weather rows standardise as in the control. The two indicator columns use mean 0 and
    standard deviation 1. Arm B's spread columns use mean 0 and the standard deviation over all
    rows.

    Args:
        x_original: The unmasked training rows' inputs.
        x_all: The unmasked and masked training rows' inputs.
        arm: `A` or `B`.

    Returns:
        The mean and the standard deviation of every column.
    """
    mean = np.zeros(x_original.shape[1])
    std = np.ones(x_original.shape[1])
    mean[:11] = x_original[:, :11].mean(axis=0)
    std[:11] = np.maximum(x_original[:, :11].std(axis=0), 1e-6)
    if arm == "B":
        std[13:] = np.maximum(x_all[:, 13:].std(axis=0), 1e-6)
    return mean, std


def day_number(*, init_time: np.ndarray) -> np.ndarray:
    """Return the run's day number (days since 1970-01-01) from a datetime64 array."""
    return init_time.astype("datetime64[D]").astype(np.int64)


def climatology_cutoff_ok(*, times: np.ndarray, refit: datetime, gap_days: int) -> bool:
    """Return True when every time is before the refit's cut-off (the refit minus the gap)."""
    cutoff = np.datetime64((refit - timedelta(days=gap_days)).replace(tzinfo=None), "us")
    return bool((times.astype("datetime64[us]") < cutoff).all())
