"""Experiment 778: fit the GAM (`G`) and its Kalman filter (`GK`), including the positive control.

The GAM follows equation 1 of [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527),
one model per local hour of the day:

```text
y = sum_ij alpha_ij 1{DayType=i} 1{DLS=j} + sum_i beta_i Load1D 1{DayType=i} + gamma Load1W
    + f1(t) + f2(ToY) + f3(t, Temp) + f4(Temp95) + f5(Temp99) + f6(TempMin99, TempMax99)
```

The smooth effects are penalised regression splines fitted with NumPy and SciPy: cubic B-splines
with a second-difference penalty (P-splines), a cyclic basis for the time of year, and tensor
products for `f3` and `f6`. Every penalty is scaled to the size of its block of the normal
equations, and one smoothing parameter shared by all the penalties is chosen by generalised
cross-validation (GCV) from a fixed grid. A spline's input is clamped to its training range, so the
time trend `f1` is held flat after the training rows end.

The filter is the "Kalman Dynamic" filter of the paper's Algorithm 1 on the 10 frozen, normalised
effects (a bias, the 3 parametric blocks, and `f1` to `f6`). The state-noise covariance is
diagonal, each entry 0 or a power of two from 2^-30 to 1 (in units of the observation variance),
and is chosen by the paper's greedy search: from zero, change one entry at a time to the value that
raises the profile likelihood most, until no change raises it. The initial state is the closed-form
maximum-likelihood value for each candidate, with the initial covariance the identity.

Time conventions: the temperature smoothing factors are the paper's half-hourly factors squared
(0.95^2 and 0.99^2 per hour); `TempMin99` and `TempMax99` smooth the local day's minimum and
maximum with 0.99^2 per hour; `ToY` runs from 0 at local midnight on 1 January to just under 1;
`t` counts days from `training_start`.

Arms, per origin (`08utc` and `09utc`) and month of the 24 development months:

- `g`: the GAM on the forecast features: the corrected national ENS mean temperature from cutoff
  onwards, spliced onto the measured temperature up to the cutoff, the smoothers continued across
  the splice.
- `gk`: the filter's state after every observation that ended by the cutoff (each local hour's model
  sees its own hour's observations), applied to the same forecast features. The filter updates on
  measured features.

The positive control (`--positive-control`) fits both on the paper's setting: training 2015 to 31
August 2019, testing 1 September 2019 to 15 March 2020 on éCO2mix's consolidated consumption, with
the measured temperature, the same hour of the previous day as `Load1D`, the 7 weekdays as the day
types, and the filter updated on the whole previous day.

Run (`--smoke` writes only to `.claude/scratch/e00778_smoke/`; a real run needs the `smoke_review`
marker):

```bash
.venv/bin/python ml-experiments/<this folder>/e00778_gam.py --positive-control [--smoke]
.venv/bin/python ml-experiments/<this folder>/e00778_gam.py --workers 8 [--smoke --month 2026-11]
```
"""

import argparse
import pickle
import time as clock
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import numpy as np
import polars as pl
from e00778_gate import add_common_arguments, gate_or_smoke, month_bounds
from e00778_settings import SETTINGS_BY_NAME, CountrySettings, DayTypeSetType, Origin
from e00778_tables import measured_cutoff, read_ens_hourly
from scipy.interpolate import BSpline
from scipy.signal import lfilter
from studies.experiment_store import write_predictions

LagModeType = Literal["at_cutoff", "same_hour"]

SPLINE_DEGREE: Final[int] = 3
BASIS_SIZES: Final[dict[str, int]] = {
    "f1": 10,
    "f2": 20,
    "f3": 5,
    "f4": 10,
    "f5": 10,
    "f6": 5,
}
"""Basis functions per smooth; `f3` and `f6` are tensor products of two margins of this size."""
GCV_GRID: Final[np.ndarray] = 10.0 ** np.arange(-4.0, 4.5, 0.5)
RIDGE: Final[float] = 1e-8
"""A tiny ridge, relative to the mean diagonal of the normal equations, for the directions that the
centring and the day-type dummies leave unidentified."""
HALF_HOURLY_FACTORS: Final[tuple[float, float]] = (0.95, 0.99)
STATE_NOISE_GRID: Final[np.ndarray] = np.concatenate([[0.0], 2.0 ** np.arange(-30, 1)])
MAX_GREEDY_STEPS: Final[int] = 30
EFFECTS: Final[tuple[str, ...]] = (
    "daytype_dls",
    "daytype_load1d",
    "load1w",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
)
"""The frozen effects the filter re-weights, after a bias."""
WEEKDAYS: Final[int] = 7
HOURS_PER_WEEK: Final[int] = 168
HOURS_PER_DAY: Final[int] = 24


# ---------------------------------------------------------------------------------------------
# Splines
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Margin:
    """One spline margin: its knots, its range, and whether it is cyclic."""

    knots: np.ndarray
    low: float
    high: float
    size: int
    cyclic: bool


def make_margin(*, values: np.ndarray, size: int, cyclic: bool = False) -> Margin:
    """Return a margin of `size` cubic B-splines with equally spaced knots over the values' range.

    Args:
        values: The training values.
        size: The number of basis functions.
        cyclic: Whether the basis wraps around on [0, 1).

    Returns:
        The margin.
    """
    if cyclic:
        knots = np.arange(-SPLINE_DEGREE, size + SPLINE_DEGREE + 1) / size
        return Margin(knots=knots, low=0.0, high=1.0, size=size, cyclic=True)
    low, high = float(np.min(values)), float(np.max(values))
    high = high if high > low else low + 1.0
    inner = size - SPLINE_DEGREE + 1
    step = (high - low) / (inner - 1)
    knots = low + step * np.arange(-SPLINE_DEGREE, inner + SPLINE_DEGREE)
    return Margin(knots=knots, low=low, high=high, size=size, cyclic=False)


def margin_basis(*, margin: Margin, values: np.ndarray) -> np.ndarray:
    """Evaluate a margin's basis, clamping a non-cyclic input to the training range.

    Args:
        margin: The margin.
        values: The inputs.

    Returns:
        Shape (rows, size).
    """
    if margin.cyclic:
        x = np.mod(values, 1.0)
        full = BSpline.design_matrix(x, margin.knots, SPLINE_DEGREE).toarray()
        folded = full[:, : margin.size].copy()
        folded[:, :SPLINE_DEGREE] += full[:, margin.size : margin.size + SPLINE_DEGREE]
        return folded
    x = np.clip(values, margin.knots[SPLINE_DEGREE], margin.knots[-SPLINE_DEGREE - 1])
    return BSpline.design_matrix(x, margin.knots, SPLINE_DEGREE).toarray()


def difference_penalty(*, margin: Margin) -> np.ndarray:
    """Return the second-difference penalty of a margin (circulant for a cyclic margin)."""
    size = margin.size
    if margin.cyclic:
        identity = np.eye(size)
        second = identity - 2 * np.roll(identity, 1, axis=1) + np.roll(identity, 2, axis=1)
    else:
        second = np.diff(np.eye(size), n=2, axis=0)
    return second.T @ second


def tensor_basis(*, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the row-wise Kronecker product of two bases."""
    return (first[:, :, None] * second[:, None, :]).reshape(first.shape[0], -1)


# ---------------------------------------------------------------------------------------------
# The GAM of one hour
# ---------------------------------------------------------------------------------------------


@dataclass
class HourModel:
    """One local hour's fitted GAM: margins, centring, coefficients, and effect scales."""

    hour: int
    day_types: int
    margins: dict[str, tuple[Margin, ...]]
    blocks: dict[str, slice] = field(default_factory=dict)
    centres: dict[str, np.ndarray] = field(default_factory=dict)
    coefficients: np.ndarray = field(default_factory=lambda: np.zeros(0))
    smoothing: float = 0.0
    effect_mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    effect_std: np.ndarray = field(default_factory=lambda: np.ones(0))


SMOOTH_INPUTS: Final[dict[str, tuple[str, ...]]] = {
    "f1": ("t",),
    "f2": ("toy",),
    "f3": ("t", "temp"),
    "f4": ("temp95",),
    "f5": ("temp99",),
    "f6": ("tmin99", "tmax99"),
}


def _blocks(*, model: HourModel, rows: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return every block of the design matrix for the rows, smooths centred.

    Args:
        model: The model, whose margins are set.
        rows: Feature rows with `day_type`, `summer_time`, `load1d`, `load1w`, and the smooth
            inputs.

    Returns:
        Block name mapped to its columns.
    """
    day_type = rows["day_type"].to_numpy()
    dls = rows["summer_time"].to_numpy().astype(int)
    n_types = model.day_types
    level = np.zeros((rows.height, 2 * n_types))
    level[np.arange(rows.height), day_type * 2 + dls] = 1.0
    lag = np.zeros((rows.height, n_types))
    lag[np.arange(rows.height), day_type] = rows["load1d"].to_numpy()
    blocks = {
        "daytype_dls": level,
        "daytype_load1d": lag,
        "load1w": rows["load1w"].to_numpy()[:, None].astype(float),
    }
    for name, inputs in SMOOTH_INPUTS.items():
        margins = model.margins[name]
        bases = [
            margin_basis(margin=margin, values=rows[column].to_numpy())
            for margin, column in zip(margins, inputs, strict=True)
        ]
        basis = bases[0] if len(bases) == 1 else tensor_basis(first=bases[0], second=bases[1])
        if name not in model.centres:
            model.centres[name] = basis.mean(axis=0)
        blocks[name] = basis - model.centres[name]
    return blocks


def _penalty(*, model: HourModel, name: str) -> np.ndarray:
    """Return a smooth's penalty (a sum over the margins for a tensor product)."""
    margins = model.margins[name]
    if len(margins) == 1:
        return difference_penalty(margin=margins[0])
    first, second = margins
    return np.kron(difference_penalty(margin=first), np.eye(second.size)) + np.kron(
        np.eye(first.size), difference_penalty(margin=second)
    )


def fit_hour(*, hour: int, rows: pl.DataFrame, day_types: int) -> HourModel:
    """Fit one hour's GAM by penalised least squares, the smoothing parameter chosen by GCV.

    Args:
        hour: The local hour.
        rows: The training rows of that hour, with `target`.
        day_types: The number of day types.

    Returns:
        The fitted model, with each effect's training mean and standard deviation.
    """
    margins = {
        name: tuple(
            make_margin(
                values=rows[column].to_numpy(), size=BASIS_SIZES[name], cyclic=column == "toy"
            )
            for column in inputs
        )
        for name, inputs in SMOOTH_INPUTS.items()
    }
    model = HourModel(hour=hour, day_types=day_types, margins=margins)
    blocks = _blocks(model=model, rows=rows)
    start = 0
    for name, block in blocks.items():
        model.blocks[name] = slice(start, start + block.shape[1])
        start += block.shape[1]
    design = np.hstack(list(blocks.values()))
    target = rows["target"].to_numpy().astype(float)
    gram = design.T @ design
    rhs = design.T @ target
    penalty = np.zeros_like(gram)
    for name in SMOOTH_INPUTS:
        part = model.blocks[name]
        raw = _penalty(model=model, name=name)
        scale = np.linalg.norm(gram[part, part]) / np.linalg.norm(raw)
        penalty[part, part] = raw * scale
    ridge = RIDGE * np.trace(gram) / gram.shape[0] * np.eye(gram.shape[0])
    best: tuple[float, float, np.ndarray] | None = None
    n = rows.height
    for smoothing in GCV_GRID:
        system = gram + smoothing * penalty + ridge
        coefficients = np.linalg.solve(system, rhs)
        residual = target - design @ coefficients
        trace = float(np.trace(np.linalg.solve(system, gram)))
        gcv = n * float(residual @ residual) / (n - trace) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, float(smoothing), coefficients)
    if best is None:
        msg = "the GCV grid is empty"
        raise RuntimeError(msg)
    model.smoothing, model.coefficients = best[1], best[2]
    effects = effect_matrix(model=model, rows=rows, blocks=blocks)
    model.effect_mean = effects.mean(axis=0)
    std = effects.std(axis=0)
    model.effect_std = np.where(std > 0, std, 1.0)
    return model


def effect_matrix(
    *, model: HourModel, rows: pl.DataFrame, blocks: dict[str, np.ndarray] | None = None
) -> np.ndarray:
    """Return each row's contribution of every effect in `EFFECTS`, shape (rows, 9).

    Args:
        model: The fitted model.
        rows: Feature rows.
        blocks: The rows' design blocks, if already built.

    Returns:
        The effects; their row sum is the GAM's prediction.
    """
    blocks = blocks if blocks is not None else _blocks(model=model, rows=rows)
    return np.column_stack(
        [blocks[name] @ model.coefficients[model.blocks[name]] for name in EFFECTS]
    )


def kalman_features(*, model: HourModel, effects: np.ndarray) -> np.ndarray:
    """Return the filter's features: a bias and the normalised effects, shape (rows, 10)."""
    normalised = (effects - model.effect_mean) / model.effect_std
    return np.column_stack([np.ones(effects.shape[0]), normalised])


# ---------------------------------------------------------------------------------------------
# Kalman filter
# ---------------------------------------------------------------------------------------------


def profile_likelihood(
    *, features: np.ndarray, target: np.ndarray, noise: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the profile log-likelihood of each candidate state noise, batched over candidates.

    With the initial covariance the identity (in units of the observation variance), the
    innovations are affine in the initial state, so the initial state and the observation variance
    that maximise the likelihood have closed forms.

    Args:
        features: Shape (rows, d).
        target: Shape (rows,).
        noise: Candidate diagonal state noises, shape (m, d).

    Returns:
        The log-likelihoods (m,), the initial states (m, d), and the observation variances (m,).
    """
    m, d = noise.shape
    n = features.shape[0]
    identity = np.eye(d)
    covariance = np.broadcast_to(identity, (m, d, d)).copy()
    carry = np.broadcast_to(identity, (m, d, d)).copy()
    state = np.zeros((m, d))
    sum_hh = np.zeros((m, d, d))
    sum_he = np.zeros((m, d))
    sum_ee = np.zeros(m)
    sum_log = np.zeros(m)
    noise_matrix = noise[:, :, None] * identity
    for row in range(n):
        f = features[row]
        pf = covariance @ f
        variance = pf @ f + 1.0
        innovation = target[row] - state @ f
        h = np.einsum("mij,i->mj", carry, f)
        weight = 1.0 / variance
        sum_hh += (h[:, :, None] * h[:, None, :]) * weight[:, None, None]
        sum_he += h * (innovation * weight)[:, None]
        sum_ee += innovation**2 * weight
        sum_log += np.log(variance)
        gain = pf * weight[:, None]
        state += gain * innovation[:, None]
        carry -= gain[:, :, None] * np.einsum("i,mij->mj", f, carry)[:, None, :]
        covariance -= gain[:, :, None] * pf[:, None, :]
        covariance += noise_matrix
    initial = np.linalg.solve(sum_hh + 1e-12 * identity, sum_he[:, :, None])[:, :, 0]
    rss = np.maximum(sum_ee - np.einsum("md,md->m", initial, sum_he), 1e-12)
    variance_hat = rss / n
    loglik = -0.5 * (n * np.log(variance_hat) + sum_log + n)
    return loglik, initial, variance_hat


def greedy_noise(*, features: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int]:
    """Choose the diagonal state noise by the paper's greedy likelihood search.

    Args:
        features: Shape (rows, d).
        target: Shape (rows,).

    Returns:
        The chosen noise (d,) and the number of likelihood evaluations.
    """
    d = features.shape[1]
    current = np.zeros(d)
    best, _, _ = profile_likelihood(features=features, target=target, noise=current[None, :])
    best_value = float(best[0])
    evaluations = 1
    for _ in range(MAX_GREEDY_STEPS):
        candidates = []
        for index in range(d):
            for value in STATE_NOISE_GRID:
                if value != current[index]:
                    candidate = current.copy()
                    candidate[index] = value
                    candidates.append(candidate)
        batch = np.array(candidates)
        values, _, _ = profile_likelihood(features=features, target=target, noise=batch)
        evaluations += len(candidates)
        winner = int(np.argmax(values))
        if values[winner] <= best_value + 1e-9:
            break
        best_value = float(values[winner])
        current = batch[winner]
    return current, evaluations


@dataclass
class FilterRun:
    """A filter run: the chosen noise, the initial state, and the state before each row."""

    noise: np.ndarray
    initial: np.ndarray
    variance: float
    states: np.ndarray
    """Shape (rows + 1, d): row k is predicted with `states[k]`; the last is the final state."""
    evaluations: int


def run_filter(
    *,
    search_features: np.ndarray,
    search_target: np.ndarray,
    features: np.ndarray,
    target: np.ndarray,
) -> FilterRun:
    """Choose the noise on the search rows, then filter every row from the initial state.

    Args:
        search_features: The training rows' features.
        search_target: The training rows' targets.
        features: Every row to filter, the training rows first.
        target: Their targets.

    Returns:
        The run.
    """
    noise, evaluations = greedy_noise(features=search_features, target=search_target)
    _, initial, variance = profile_likelihood(
        features=search_features, target=search_target, noise=noise[None, :]
    )
    d = features.shape[1]
    state = initial[0].copy()
    covariance = np.eye(d)
    states = np.zeros((features.shape[0] + 1, d))
    for row in range(features.shape[0]):
        states[row] = state
        f = features[row]
        pf = covariance @ f
        variance_row = f @ pf + 1.0
        gain = pf / variance_row
        state = state + gain * (target[row] - f @ state)
        covariance = covariance - np.outer(gain, pf) + np.diag(noise)
    states[-1] = state
    return FilterRun(
        noise=noise,
        initial=initial[0],
        variance=float(variance[0]),
        states=states,
        evaluations=evaluations,
    )


# ---------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------


def smooth(*, values: np.ndarray, factor: float, start: float | None = None) -> np.ndarray:
    """Smooth exponentially, `s_t = factor * s_(t-1) + (1 - factor) * x_t`, from `start` or x0."""
    first = values[0] if start is None else start
    return lfilter([1.0 - factor], [1.0, -factor], values, zi=[factor * first])[0]


def day_type_expr(*, day_types: DayTypeSetType) -> pl.Expr:
    """Return the day type: weekday 0 to 6, then 7 for a public holiday and 8 for a bridge day."""
    weekday = pl.col("local_date").dt.weekday().cast(pl.Int64) - 1
    if day_types == "weekday_only":
        return weekday
    return (
        pl.when(pl.col("public_holiday"))
        .then(WEEKDAYS)
        .when(pl.col("bridge_day"))
        .then(WEEKDAYS + 1)
        .otherwise(weekday)
    )


def day_type_count(*, day_types: DayTypeSetType) -> int:
    """Return the number of day types."""
    return WEEKDAYS if day_types == "weekday_only" else WEEKDAYS + 2


def hourly_factors() -> tuple[float, float]:
    """Return the paper's half-hourly smoothing factors as hourly factors."""
    return HALF_HOURLY_FACTORS[0] ** 2, HALF_HOURLY_FACTORS[1] ** 2


def measured_features(
    *,
    settings: CountrySettings,
    tables: Path,
    target_column: str,
    lag_mode: LagModeType,
    origin: Origin | None,
    day_types: DayTypeSetType,
) -> pl.DataFrame:
    """Return the GAM's features on measured data for every national hour.

    Args:
        settings: The country settings.
        tables: The tables folder.
        target_column: The national table's target column.
        lag_mode: `at_cutoff`: `Load1D` is the newest unfilled value ending at or before the
            origin's measured cutoff on the day before; `same_hour`: the value 24 hours before.
        origin: The origin of `at_cutoff`, or None.
        day_types: The day-type set.

    Returns:
        One row per hour: `time`, `local_date`, `local_hour`, `summer_time`, `day_type`, `target`,
        `load1d`, `load1d_end`, `load1w`, `t`, `toy`, `temp`, `temp95`, `temp99`, `tmin99`,
        `tmax99`, `lockdown`, `scored`, `temp_filled`.
    """
    national = pl.read_parquet(tables / "national_hourly.parquet").sort("time")
    calendar = pl.read_parquet(tables / "calendar_daily.parquet").filter(
        pl.col("series_id") == settings.national_series_id
    )
    frame = national.join(
        calendar.select("local_date", "public_holiday", "bridge_day"), on="local_date", how="left"
    ).with_columns(
        # ENTSO-E's filled hours are never a target or a lag; éCO2mix has no filled flag.
        target=pl.when(~pl.col("actual_filled")).then(pl.col(target_column))
        if target_column == "actual_mw"
        else pl.col(target_column),
        temp_filled=pl.col("station_temperature_c").is_null(),
        temp=pl.col("station_temperature_c").interpolate(),
    )
    frame = frame.with_columns(pl.col("target").fill_nan(None)).with_columns(
        day_type=day_type_expr(day_types=day_types),
        load1w=pl.col("target").shift(HOURS_PER_WEEK),
    )
    if lag_mode == "same_hour":
        frame = frame.with_columns(
            load1d=pl.col("target").shift(HOURS_PER_DAY),
            load1d_end=pl.col("time") - pl.duration(hours=HOURS_PER_DAY - 1),
        )
    else:
        if origin is None:
            msg = "the at_cutoff lag needs an origin"
            raise ValueError(msg)
        frame = frame.join(
            _cutoff_lags(settings=settings, origin=origin, national=frame),
            on="local_date",
            how="left",
        )
    temperature = frame["temp"].to_numpy().astype(float)
    if np.isnan(temperature).any():
        first_valid = int(np.argmax(~np.isnan(temperature)))
        temperature[:first_valid] = temperature[first_valid]
    fast, slow = hourly_factors()
    frame = frame.with_columns(
        temp=pl.Series(temperature),
        temp95=pl.Series(smooth(values=temperature, factor=fast)),
        temp99=pl.Series(smooth(values=temperature, factor=slow)),
    ).with_columns(
        day_min=pl.col("temp").min().over("local_date"),
        day_max=pl.col("temp").max().over("local_date"),
    )
    frame = frame.with_columns(
        tmin99=pl.Series(smooth(values=frame["day_min"].to_numpy(), factor=slow)),
        tmax99=pl.Series(smooth(values=frame["day_max"].to_numpy(), factor=slow)),
    )
    return frame.with_columns(
        t=(pl.col("time") - pl.lit(datetime.combine(settings.training_start, datetime.min.time())))
        .dt.total_seconds()
        .cast(pl.Float64)
        / 86400.0,
        toy=_time_of_year(),
    ).select(
        "time",
        "local_date",
        "local_hour",
        "summer_time",
        "day_type",
        "target",
        "load1d",
        "load1d_end",
        "load1w",
        "t",
        "toy",
        "temp",
        "temp95",
        "temp99",
        "tmin99",
        "tmax99",
        "lockdown",
        "scored",
        "temp_filled",
    )


def _time_of_year() -> pl.Expr:
    """Return the local time of year: 0 at midnight on 1 January, rising linearly to 1."""
    days = pl.when(pl.col("local_date").dt.is_leap_year()).then(366.0).otherwise(365.0)
    return (
        pl.col("local_date").dt.ordinal_day().cast(pl.Float64) - 1.0 + pl.col("local_hour") / 24.0
    ) / days


def _cutoff_lags(
    *, settings: CountrySettings, origin: Origin, national: pl.DataFrame
) -> pl.DataFrame:
    """Return, per local date, the newest unfilled target ending at or before the cutoff.

    Args:
        settings: The country settings.
        origin: The origin.
        national: Rows with `time`, `local_date`, and `target`.

    Returns:
        Columns `local_date`, `load1d`, `load1d_end`.
    """
    days = national["local_date"].unique().sort().to_list()
    per_day = pl.DataFrame(
        {
            "local_date": days,
            "measured_cutoff": [
                measured_cutoff(settings=settings, target_day=day, origin=origin) for day in days
            ],
        },
        schema_overrides={"measured_cutoff": pl.Datetime("us")},
    )
    candidates = per_day.join(
        pl.DataFrame({"hours_back": range(1, settings.lag_fallback_hours + 1)}), how="cross"
    ).with_columns(time=pl.col("measured_cutoff") - pl.duration(hours=pl.col("hours_back")))
    return (
        candidates.join(national.select("time", "target"), on="time", how="inner")
        .filter(pl.col("target").is_not_null())
        .sort("local_date", "hours_back")
        .group_by("local_date", maintain_order=True)
        .first()
        .select(
            "local_date",
            load1d="target",
            load1d_end=pl.col("time") + pl.duration(hours=1),
        )
    )


def forecast_features(
    *,
    settings: CountrySettings,
    origin: Origin,
    tables: Path,
    measured: pl.DataFrame,
    days: list[date],
) -> pl.DataFrame:
    """Return the forecast features of every hour of the target days.

    The temperature path of a target day D is the measured temperature of every hour ending by the
    cutoff, then the corrected ENS mean of D's run from the cutoff to the end of D. The smoothers
    restart from their measured state at the hour before local day D-1 starts, and run over that
    path; the daily minimum and maximum of D-1 and D are taken over the path.

    Args:
        settings: The country settings.
        origin: The origin.
        tables: The tables folder.
        measured: The output of `measured_features` for this origin.
        days: The target local dates.

    Returns:
        The measured rows of the target days with `temp`, `temp95`, `temp99`, `tmin99`, and
        `tmax99` replaced, plus `ens_init_time` and `forecast_temp_missing` (hours without ENS).
    """
    weather = pl.concat(
        [
            pl.read_parquet(path, columns=["series_id", "local_date", "ens_init_time"])
            for path in sorted((tables / f"weather_{origin.name}").glob("*.parquet"))
        ]
    ).filter(pl.col("series_id") == settings.national_series_id)
    runs = dict(weather.unique("local_date").select("local_date", "ens_init_time").iter_rows())
    corrections = pl.read_parquet(tables / f"ens_correction_{origin.name}.parquet").filter(
        pl.col("series_id") == settings.national_series_id
    )
    ens = (
        read_ens_hourly(folder=tables / "ens_hourly")
        .filter(pl.col("series_id") == settings.national_series_id)
        .select("init_time", "valid_time", f"{settings.history_variable}_mean")
        .collect()
    )
    times = measured["time"].to_numpy()
    temp = measured["temp"].to_numpy()
    temp95, temp99 = measured["temp95"].to_numpy(), measured["temp99"].to_numpy()
    tmin99, tmax99 = measured["tmin99"].to_numpy(), measured["tmax99"].to_numpy()
    local_dates = measured["local_date"].to_numpy()
    fast, slow = hourly_factors()
    pieces = []
    for day in days:
        run = runs.get(day)
        cutoff = measured_cutoff(settings=settings, target_day=day, origin=origin)
        day_rows = np.flatnonzero(local_dates == np.datetime64(day))
        before_rows = np.flatnonzero(local_dates == np.datetime64(day - timedelta(days=1)))
        if day_rows.size == 0 or before_rows.size == 0:
            continue
        start, end = int(before_rows[0]), int(day_rows[-1]) + 1
        path = temp[start:end].copy()
        hours = times[start:end]
        future = hours >= np.datetime64(cutoff)
        forecast = np.full(future.sum(), np.nan)
        if run is not None:
            ens_rows = ens.filter(pl.col("init_time") == run).join(
                corrections.filter(pl.col("local_date") == day).select(
                    "utc_hour", correction=f"correction_{settings.history_variable}"
                ),
                left_on=pl.col("valid_time").dt.hour().cast(pl.Int8),
                right_on="utc_hour",
                how="left",
            )
            lookup = dict(
                ens_rows.select(
                    "valid_time",
                    pl.col(f"{settings.history_variable}_mean")
                    - pl.col("correction").fill_null(0.0),
                ).iter_rows()
            )
            forecast = np.array(
                [
                    lookup.get(value, np.nan)
                    for value in hours[future].astype("datetime64[us]").tolist()
                ],
                dtype=float,
            )
        path[future] = forecast
        missing = int(np.isnan(forecast).sum())
        window_dates = local_dates[start:end]
        day_min = np.empty_like(path)
        day_max = np.empty_like(path)
        for local in np.unique(window_dates):
            mask = window_dates == local
            day_min[mask] = np.nanmin(path[mask]) if not np.isnan(path[mask]).all() else np.nan
            day_max[mask] = np.nanmax(path[mask]) if not np.isnan(path[mask]).all() else np.nan
        previous = start - 1
        new = {
            "temp": path,
            "temp95": smooth(values=path, factor=fast, start=float(temp95[previous])),
            "temp99": smooth(values=path, factor=slow, start=float(temp99[previous])),
            "tmin99": smooth(values=day_min, factor=slow, start=float(tmin99[previous])),
            "tmax99": smooth(values=day_max, factor=slow, start=float(tmax99[previous])),
        }
        offset = int(day_rows[0]) - start
        piece = measured[int(day_rows[0]) : end].with_columns(
            **{name: pl.Series(values[offset:]) for name, values in new.items()},
            ens_init_time=pl.lit(run, dtype=pl.Datetime("us")),
            forecast_temp_missing=pl.lit(missing),
        )
        pieces.append(piece)
    return pl.concat(pieces) if pieces else pl.DataFrame()


# ---------------------------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldSpec:
    """Everything one fit needs: its rows, its target, and how the forecast reads its inputs."""

    name: str
    origin: Origin | None
    train_start: date
    train_end: date
    test_days: tuple[date, ...]
    target_column: str
    lag_mode: LagModeType
    day_types: DayTypeSetType
    forecast_weather: bool


def development_fold(*, settings: CountrySettings, origin: Origin, month: str) -> FoldSpec:
    """Return the fold of one development month at one origin.

    Args:
        settings: The country settings.
        origin: The origin.
        month: The test month, `YYYY-MM`.

    Returns:
        The fold.
    """
    first, last = month_bounds(month=month)
    days = tuple(first + timedelta(days=offset) for offset in range((last - first).days + 1))
    return FoldSpec(
        name=f"{origin.name}_{month}",
        origin=origin,
        train_start=settings.training_start,
        train_end=first - timedelta(days=settings.embargo_days + 1),
        test_days=days,
        target_column="actual_mw",
        lag_mode="at_cutoff",
        day_types="calendar",
        forecast_weather=True,
    )


def positive_control_fold(*, settings: CountrySettings) -> FoldSpec:
    """Return the positive control's fold."""
    control = settings.positive_control
    count = (control.test_end - control.test_start).days + 1
    return FoldSpec(
        name="positive_control",
        origin=None,
        train_start=control.train_start,
        train_end=control.train_end,
        test_days=tuple(control.test_start + timedelta(days=offset) for offset in range(count)),
        target_column="operator_consolidated_mw",
        lag_mode="same_hour",
        day_types="weekday_only",
        forecast_weather=False,
    )


FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "target",
    "load1d",
    "load1w",
    "temp",
    "temp95",
    "temp99",
    "tmin99",
    "tmax99",
)


def run_fold(
    *, settings: CountrySettings, tables: Path, fold: FoldSpec, out_dir: Path
) -> pl.DataFrame:
    """Fit the 24 hourly GAMs and filters of one fold and forecast its test days.

    Args:
        settings: The country settings.
        tables: The tables folder.
        fold: The fold.
        out_dir: Where the fold's models and filter states are saved.

    Returns:
        One row per test hour with a target: `time`, `local_date`, `local_hour`, `target`, `g`,
        `gk`, `fold`, and `origin`.

    Raises:
        RuntimeError: If a test hour has no forecast features.
    """
    started = clock.monotonic()
    measured = measured_features(
        settings=settings,
        tables=tables,
        target_column=fold.target_column,
        lag_mode=fold.lag_mode,
        origin=fold.origin,
        day_types=fold.day_types,
    )
    usable = pl.all_horizontal(pl.col(column).is_not_null() for column in FEATURE_COLUMNS)
    training = measured.filter(
        pl.col("local_date").is_between(fold.train_start, fold.train_end)
        & ~pl.col("lockdown")
        & usable
    )
    updates = measured.filter(
        (pl.col("local_date") > fold.train_end)
        & (pl.col("local_date") <= max(fold.test_days))
        & usable
    )
    if fold.forecast_weather and fold.origin is not None:
        forecast = forecast_features(
            settings=settings,
            origin=fold.origin,
            tables=tables,
            measured=measured,
            days=list(fold.test_days),
        )
        cutoffs = {
            day: measured_cutoff(settings=settings, target_day=day, origin=fold.origin)
            for day in fold.test_days
        }
        known_by = pl.col("local_date").replace_strict(cutoffs, return_dtype=pl.Datetime("us"))
    else:
        forecast = measured.filter(pl.col("local_date").is_in(fold.test_days)).with_columns(
            ens_init_time=pl.lit(None, dtype=pl.Datetime("us")),
            forecast_temp_missing=pl.lit(0),
        )
        # The control's filter has seen the whole previous local day.
        known_by = (
            pl.col("local_date")
            .cast(pl.Datetime("us"))
            .dt.replace_time_zone(settings.time_zone, ambiguous="earliest")
            .dt.convert_time_zone("UTC")
            .dt.replace_time_zone(None)
        )
    forecast = forecast.filter(pl.col("target").is_not_null()).with_columns(known_by=known_by)
    if not fold.forecast_weather:
        # The control scores the hours whose measured lags exist, as the paper's rows did.
        forecast = forecast.filter(usable)
    else:
        missing = forecast.filter(
            ~pl.all_horizontal(
                pl.col(c).is_not_null() & pl.col(c).is_not_nan() for c in FEATURE_COLUMNS[1:]
            )
        )
        if missing.height:
            msg = (
                f"{fold.name}: {missing.height} test hours have no forecast features, on "
                f"{sorted(set(missing['local_date'].to_list()))[:10]}"
            )
            raise RuntimeError(msg)
    n_types = day_type_count(day_types=fold.day_types)
    saved_hours: dict[int, dict[str, object]] = {}
    outputs = []
    evaluations = 0
    for hour in range(HOURS_PER_DAY):
        train_rows = training.filter(pl.col("local_hour") == hour)
        model = fit_hour(hour=hour, rows=train_rows, day_types=n_types)
        update_rows = updates.filter(pl.col("local_hour") == hour)
        sequence = pl.concat([train_rows, update_rows])
        features = kalman_features(model=model, effects=effect_matrix(model=model, rows=sequence))
        run = run_filter(
            search_features=features[: train_rows.height],
            search_target=train_rows["target"].to_numpy().astype(float),
            features=features,
            target=sequence["target"].to_numpy().astype(float),
        )
        evaluations += run.evaluations
        test_rows = forecast.filter(pl.col("local_hour") == hour)
        if test_rows.is_empty():
            continue
        effects = effect_matrix(model=model, rows=test_rows)
        g = effects.sum(axis=1)
        test_features = kalman_features(model=model, effects=effects)
        ends = (sequence["time"] + timedelta(hours=1)).to_numpy()
        known = np.searchsorted(ends, test_rows["known_by"].to_numpy(), side="right")
        states = run.states[known]
        gk = np.einsum("nd,nd->n", states, test_features)
        saved_hours[hour] = {
            "model": model,
            "noise": run.noise,
            "initial": run.initial,
            "variance": run.variance,
            "test_states": states,
            "evaluations": run.evaluations,
        }
        outputs.append(
            test_rows.select(
                "time", "local_date", "local_hour", "target", "ens_init_time"
            ).with_columns(g=pl.Series(g), gk=pl.Series(gk), states_used=pl.Series(known))
        )
    path = out_dir / f"{fold.name}.pkl"
    with path.open("wb") as handle:
        pickle.dump({"fold": fold, "hours": saved_hours}, handle)
    result = (
        pl.concat(outputs)
        .sort("time")
        .with_columns(
            fold=pl.lit(fold.name), origin=pl.lit(fold.origin.name if fold.origin else "control")
        )
    )
    print(
        f"Fold {fold.name}: {training.height} training rows, {updates.height} update rows, "
        f"{result.height} test rows, {evaluations} likelihood evaluations, "
        f"{clock.monotonic() - started:.0f} s.",
        flush=True,
    )
    return result


def _run_fold_job(job: tuple[CountrySettings, Path, FoldSpec, Path]) -> pl.DataFrame:
    """Unpack one job for the process pool."""
    settings, tables, fold, out_dir = job
    return run_fold(settings=settings, tables=tables, fold=fold, out_dir=out_dir)


def mape(*, frame: pl.DataFrame, column: str) -> float:
    """Return the mean absolute percentage error of a forecast column against `target`."""
    value = frame.select(
        ((pl.col(column) - pl.col("target")).abs() / pl.col("target")).mean() * 100
    )
    return float(value.item())


def to_prediction_set(*, frame: pl.DataFrame, arm: str) -> pl.DataFrame:
    """Return one arm's rows in the experiment store's layout: UTC `valid_time`, median forecast."""
    return frame.select(
        valid_time=pl.col("time").dt.replace_time_zone("UTC"),
        local_date="local_date",
        quantile=pl.lit(0.5),
        forecast_mw=pl.col(arm),
    )


def main() -> None:
    """Fit the positive control, or the development folds of both origins."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--positive-control", action="store_true")
    parser.add_argument("--month", action="append", default=None, help="a test month (repeatable)")
    parser.add_argument("--origin", action="append", default=None, help="an origin (repeatable)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, marker="smoke_review", smoke=args.smoke)
    tables = root / "tables"
    out_dir = root / "fits"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.positive_control:
        fold = positive_control_fold(settings=settings)
        result = run_fold(settings=settings, tables=tables, fold=fold, out_dir=out_dir)
        result.write_parquet(out_dir / "positive_control.parquet")
        control = settings.positive_control
        for arm, paper in (
            ("g", control.paper_mape_gam_pct),
            ("gk", control.paper_mape_kalman_pct),
        ):
            value = mape(frame=result, column=arm)
            print(
                f"Positive control {arm}: MAPE {value:.3f}% over {result.height} hours, paper "
                f"{paper:.2f}%, miss {value - paper:+.3f} points (P0 tolerance "
                f"{control.tolerance_pct}, void above {control.invalid_miss_pct}).",
                flush=True,
            )
        if not args.smoke:
            for arm in ("g", "gk"):
                write_predictions(
                    experiment_id=settings.experiment_id,
                    name=f"positive-control-{arm}",
                    frame=to_prediction_set(frame=result, arm=arm),
                    kind="quantiles",
                    row_set_id=control.row_set_id,
                )
        return
    months = args.month or list(settings.dev_months)
    origins = [o for o in settings.origins if args.origin is None or o.name in args.origin]
    folds = [
        development_fold(settings=settings, origin=origin, month=month)
        for origin in origins
        for month in months
    ]
    jobs = [(settings, tables, fold, out_dir) for fold in folds]
    if args.workers <= 1:
        results = [_run_fold_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            results = list(pool.map(_run_fold_job, jobs))
    combined = pl.concat(results)
    combined.write_parquet(out_dir / "development.parquet")
    finite = combined.select(pl.col("g").is_finite().all() & pl.col("gk").is_finite().all()).item()
    print(
        f"Development folds: {combined.height} rows; forecasts finite: {finite}.",
        flush=True,
    )
    if not args.smoke:
        for origin in origins:
            rows = combined.filter(pl.col("origin") == origin.name)
            for arm in ("g", "gk"):
                write_predictions(
                    experiment_id=settings.experiment_id,
                    name=f"{arm}-{origin.name}",
                    frame=to_prediction_set(frame=rows, arm=arm),
                    kind="quantiles",
                    row_set_id=origin.row_set_id,
                )


if __name__ == "__main__":
    main()
