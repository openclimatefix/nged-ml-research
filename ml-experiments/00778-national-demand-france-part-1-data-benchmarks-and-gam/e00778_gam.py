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
`t` counts days from `training_start`. A missing station temperature is carried forward from the
last hour measured, never interpolated from a later hour. `Load1W` is the same local hour 7 local
days before; where that hour is missing, 14 local days before. Both lags' fallbacks are counted.

Arms, per origin (`08utc` and `09utc`) and month of the 24 development months:

- `g`: the GAM on the forecast features: the corrected national ENS mean temperature from cutoff
  onwards, spliced onto the measured temperature up to the cutoff, the smoothers continued across
  the splice.
- `gk`: the filter's state after every observation whose features were all known by the cutoff,
  applied to the same forecast features. Each local hour's model sees its own hour's observations.
  The filter updates on measured features, and a row's features are known only once its local day
  has ended, because `TempMin99` and `TempMax99` read the whole day; the state for day D therefore
  holds the rows up to the end of day D-2.

Each scored row carries its provenance: `load1d_end`, `load1w_end`, `ens_init_time` (the newest
init of the ENS rows the temperature path read), `station_newest_end` (the end of the newest
station hour read), `correction_window_end` (the end of the newest hour the ENS correction read),
`smoother_start_end` (when the smoother values that start the path were known),
`train_features_end` (the newest `features_end` among the hour's training rows), and
`filter_row_end` and `filter_features_end` (the end of the newest row in the filter state used,
and the time its features were known; null where the state holds no row).
`e00778_lookahead.check_gam_frame` checks every scored row of both origins, fails on a null, and
compares each scored hour's `temp` with the hourly ENS table minus the correction.

The positive control (`--positive-control`) fits both on the paper's setting: training 2015 to 31
August 2019, testing 1 September 2019 to 15 March 2020 on éCO2mix's consolidated consumption, with
the measured temperature, the same hour of the previous day as `Load1D`, the 7 weekdays as the day
types, and the filter updated on the whole previous day. The same run also fits a post hoc control,
`positive_control_calendar_posthoc`, that differs only in its day types: the calendar day types
(the 7 weekdays, a public holiday, and a bridge day). The post hoc control was added after the
pre-registered control missed the paper, and it sets no verdict.

Run (`--smoke` writes only to `.claude/scratch/e00778_smoke/`; a real run needs the `smoke_review`
marker):

```bash
.venv/bin/python ml-experiments/<this folder>/e00778_gam.py --positive-control [--smoke]
.venv/bin/python ml-experiments/<this folder>/e00778_gam.py --workers 8 [--smoke --month 2026-01]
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
from e00778_gate import (
    add_common_arguments,
    by_local_hour_days_later,
    check_months,
    gate_or_smoke,
    month_bounds,
)
from e00778_lookahead import check_gam_frame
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
"""A tiny ridge, relative to each diagonal entry of the normal equations, for the directions that
the centring and the overlap of `f1` with `f3` leave unidentified. The ridge is per entry because
the lag columns are in megawatts and the spline columns lie between -1 and 1, so the lag columns'
diagonal entries are about 10^9 times larger than the spline columns' entries."""
RIDGE_FLOOR: Final[float] = 1e-12
"""The ridge of a column with no training rows (a day type absent from the training set), relative
to the mean diagonal entry. The floor applies only where the diagonal entry is exactly zero: the
edge columns of the tensor-product splines have diagonal entries down to 10^-14, and flooring them
too moves the filter's greedy search to a different noise in some hours."""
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
DAYS_PER_WEEK: Final[int] = 7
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
    diagonal = np.diag(gram)
    ridge = np.diag(RIDGE * np.where(diagonal > 0, diagonal, diagonal.mean() * RIDGE_FLOOR))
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
        `load1d`, `load1d_end`, `load1d_fallback`, `load1w`, `load1w_end`, `load1w_fallback`, `t`,
        `toy`, `temp`, `temp95`, `temp99`, `tmin99`, `tmax99`, `station_present` (a station
        temperature was measured in the hour), `features_end` (the end of the row's local day,
        when the daily minimum and maximum are known), `lockdown`, and `scored`.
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
        station_present=pl.col("station_temperature_c").is_not_null(),
        temp=pl.col("station_temperature_c").forward_fill(),
    )
    frame = frame.with_columns(pl.col("target").fill_nan(None)).with_columns(
        day_type=day_type_expr(day_types=day_types)
    )
    frame = _with_week_lag(settings=settings, frame=frame)
    if lag_mode == "same_hour":
        frame = frame.with_columns(
            load1d=pl.col("target").shift(HOURS_PER_DAY),
            load1d_end=pl.col("time") - pl.duration(hours=HOURS_PER_DAY - 1),
            load1d_fallback=pl.lit(value=False),
        )
    else:
        if origin is None:
            msg = "the at_cutoff lag needs an origin"
            raise ValueError(msg)
        frame = frame.join(
            _cutoff_lags(settings=settings, origin=origin, national=frame),
            on="local_date",
            how="left",
        ).sort("time")
    temperature = frame["temp"].to_numpy().astype(float)
    if np.isnan(temperature).any():
        # Only the hours before the first measurement are still missing; they are training rows.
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
    day_end = (
        (pl.col("local_date") + pl.duration(days=1))
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone(settings.time_zone, ambiguous="earliest")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )
    return frame.with_columns(
        t=(pl.col("time") - pl.lit(datetime.combine(settings.training_start, datetime.min.time())))
        .dt.total_seconds()
        .cast(pl.Float64)
        / 86400.0,
        toy=_time_of_year(),
        features_end=day_end,
    ).select(
        "time",
        "local_date",
        "local_hour",
        "summer_time",
        "day_type",
        "target",
        "load1d",
        "load1d_end",
        "load1d_fallback",
        "load1w",
        "load1w_end",
        "load1w_fallback",
        "t",
        "toy",
        "temp",
        "temp95",
        "temp99",
        "tmin99",
        "tmax99",
        "station_present",
        "features_end",
        "lockdown",
        "scored",
    )


def _with_week_lag(*, settings: CountrySettings, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `load1w`, `load1w_end`, and `load1w_fallback`: the target 7 local days back, else 14.

    Args:
        settings: The country settings.
        frame: Rows with `time`, `local_date`, `local_hour`, and `target`.

    Returns:
        The rows with the week lag, the end of the hour it read, and whether it fell back.
    """
    source = frame.select("time", "target")
    lags = [
        by_local_hour_days_later(settings=settings, source=source, days=days, by=[]).select(
            "local_date",
            "local_hour",
            pl.col("target").alias(f"lag_{days}"),
            (pl.col("lag_time") + pl.duration(hours=1)).alias(f"lag_{days}_end"),
        )
        for days in (DAYS_PER_WEEK, 2 * DAYS_PER_WEEK)
    ]
    week, fortnight = f"lag_{DAYS_PER_WEEK}", f"lag_{2 * DAYS_PER_WEEK}"
    joined = frame.join(lags[0], on=["local_date", "local_hour"], how="left").join(
        lags[1], on=["local_date", "local_hour"], how="left"
    )
    return (
        joined.sort("time")
        .with_columns(
            load1w=pl.coalesce(week, fortnight),
            load1w_end=pl.when(pl.col(week).is_not_null())
            .then(pl.col(f"{week}_end"))
            .when(pl.col(fortnight).is_not_null())
            .then(pl.col(f"{fortnight}_end")),
            load1w_fallback=pl.col(week).is_null() & pl.col(fortnight).is_not_null(),
        )
        .drop(week, fortnight, f"{week}_end", f"{fortnight}_end")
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
        Columns `local_date`, `load1d`, `load1d_end`, and `load1d_fallback` (the hour read is not
        the hour ending at the cutoff).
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
            load1d_fallback=pl.col("hours_back") > 1,
        )
    )


def national_ens(*, settings: CountrySettings, tables: Path) -> pl.DataFrame:
    """Return the national series' hourly ENS mean temperature of every run.

    Args:
        settings: The country settings.
        tables: The tables folder.

    Returns:
        Columns `series_id`, `init_time`, `valid_time`, and `<history_variable>_mean`.
    """
    return (
        read_ens_hourly(folder=tables / "ens_hourly")
        .filter(pl.col("series_id") == settings.national_series_id)
        .select("series_id", "init_time", "valid_time", f"{settings.history_variable}_mean")
        .collect()
    )


def _ens_path(
    *,
    settings: CountrySettings,
    ens: pl.DataFrame,
    corrections: pl.DataFrame,
    run: datetime | None,
    day: date,
    hours: np.ndarray,
) -> tuple[np.ndarray, datetime | None]:
    """Return the corrected ENS mean temperature of each hour, and the init of the rows read.

    Args:
        settings: The country settings.
        ens: The output of `national_ens`.
        corrections: The origin's correction table, national rows.
        run: The target day's run, or None where no run is on disk.
        day: The target local date, whose correction applies.
        hours: The hours' start times.

    Returns:
        The temperatures (NaN where the run has no row) and the newest init of the ENS rows the
        temperatures read (None where they read none).
    """
    if run is None:
        return np.full(hours.size, np.nan), None
    ens_rows = ens.filter(pl.col("init_time") == run).join(
        corrections.filter(pl.col("local_date") == day).select(
            "utc_hour", correction=f"correction_{settings.history_variable}"
        ),
        left_on=pl.col("valid_time").dt.hour().cast(pl.Int8),
        right_on="utc_hour",
        how="left",
    )
    lookup: dict[datetime, tuple[float, datetime]] = {
        valid: (value, init)
        for valid, value, init in ens_rows.select(
            "valid_time",
            pl.col(f"{settings.history_variable}_mean") - pl.col("correction").fill_null(0.0),
            "init_time",
        ).iter_rows()
    }
    hits = [lookup.get(value) for value in hours.astype("datetime64[us]").tolist()]
    forecast = np.array([np.nan if hit is None else hit[0] for hit in hits], dtype=float)
    # The init of the ENS rows the path actually read, not the run the weather table chose.
    return forecast, max((hit[1] for hit in hits if hit is not None), default=None)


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
        `tmax99` replaced, plus `ens_init_time` (the newest init of the ENS rows the path read,
        null where it read none), `forecast_temp_missing` (hours without ENS),
        `station_newest_end` (the end of the newest hour before the cutoff with a station
        temperature), `correction_window_end` (the end of the newest hour that the day's ENS
        correction read, over every UTC hour), and `smoother_start_end` (the `features_end` of the
        measured row whose smoother values start the path).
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
    ens = national_ens(settings=settings, tables=tables)
    times = measured["time"].to_numpy()
    temp = measured["temp"].to_numpy()
    temp95, temp99 = measured["temp95"].to_numpy(), measured["temp99"].to_numpy()
    tmin99, tmax99 = measured["tmin99"].to_numpy(), measured["tmax99"].to_numpy()
    present = measured["station_present"].to_numpy()
    features_ends = measured["features_end"].to_numpy()
    local_dates = measured["local_date"].to_numpy()
    correction_ends = dict(
        corrections.group_by("local_date").agg(pl.col("correction_window_end").max()).iter_rows()
    )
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
        forecast, matched_init = _ens_path(
            settings=settings,
            ens=ens,
            corrections=corrections,
            run=run,
            day=day,
            hours=hours[future],
        )
        path[future] = forecast
        missing = int(np.isnan(forecast).sum())
        measured_hours = hours[~future & present[start:end]]
        station_end = (
            measured_hours.max().astype("datetime64[us]").item() + timedelta(hours=1)
            if measured_hours.size
            else None
        )
        window_dates = local_dates[start:end]
        day_min = np.empty_like(path)
        day_max = np.empty_like(path)
        for local in np.unique(window_dates):
            mask = window_dates == local
            day_min[mask] = np.nanmin(path[mask]) if not np.isnan(path[mask]).all() else np.nan
            day_max[mask] = np.nanmax(path[mask]) if not np.isnan(path[mask]).all() else np.nan
        previous = start - 1
        if previous < 0:
            msg = f"{day}: no measured hour before local day {day - timedelta(days=1)} starts"
            raise RuntimeError(msg)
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
            ens_init_time=pl.lit(matched_init, dtype=pl.Datetime("us")),
            forecast_temp_missing=pl.lit(missing),
            station_newest_end=pl.lit(station_end, dtype=pl.Datetime("us")),
            correction_window_end=pl.lit(correction_ends.get(day), dtype=pl.Datetime("us")),
            smoother_start_end=pl.lit(
                features_ends[previous].astype("datetime64[us]").item(), dtype=pl.Datetime("us")
            ),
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
        The fold, whose training rows end `embargo_days` before the month's first day.
    """
    first, last = month_bounds(month=month)
    days = tuple(first + timedelta(days=offset) for offset in range((last - first).days + 1))
    return FoldSpec(
        name=f"{origin.name}_{month}",
        origin=origin,
        train_start=settings.training_start,
        train_end=first - timedelta(days=settings.embargo_days),
        test_days=days,
        target_column="actual_mw",
        lag_mode="at_cutoff",
        day_types="calendar",
        forecast_weather=True,
    )


POSITIVE_CONTROL: Final[str] = "positive_control"
"""The pre-registered positive control: the paper's 7 weekday types."""
POSITIVE_CONTROL_POSTHOC: Final[str] = "positive_control_calendar_posthoc"
"""The post hoc positive control: the calendar day types; it sets no verdict."""


def positive_control_fold(*, settings: CountrySettings, day_types: DayTypeSetType) -> FoldSpec:
    """Return a positive control's fold.

    Args:
        settings: The country settings.
        day_types: `weekday_only` for the pre-registered control, `calendar` for the post hoc one.

    Returns:
        The fold.
    """
    control = settings.positive_control
    count = (control.test_end - control.test_start).days + 1
    return FoldSpec(
        name=POSITIVE_CONTROL if day_types == "weekday_only" else POSITIVE_CONTROL_POSTHOC,
        origin=None,
        train_start=control.train_start,
        train_end=control.train_end,
        test_days=tuple(control.test_start + timedelta(days=offset) for offset in range(count)),
        target_column="operator_consolidated_mw",
        lag_mode="same_hour",
        day_types=day_types,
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
OUTPUT_PROVENANCE: Final[tuple[str, ...]] = (
    "load1d_end",
    "load1d_fallback",
    "load1w_end",
    "load1w_fallback",
    "ens_init_time",
    "station_newest_end",
    "correction_window_end",
    "smoother_start_end",
)
"""The provenance columns copied from a test row's features to the fold's output."""


def _test_rows(
    *, settings: CountrySettings, tables: Path, fold: FoldSpec, measured: pl.DataFrame
) -> pl.DataFrame:
    """Return the fold's test rows with a target, their features, and `known_by`.

    `known_by` is the newest time a row of the filter's state may have had all its features known.

    Args:
        settings: The country settings.
        tables: The tables folder.
        fold: The fold.
        measured: The output of `measured_features`.

    Returns:
        The test rows.

    Raises:
        RuntimeError: If a test hour of a forecast fold has no forecast features.
    """
    usable = pl.all_horizontal(pl.col(column).is_not_null() for column in FEATURE_COLUMNS)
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
            station_newest_end=pl.lit(None, dtype=pl.Datetime("us")),
            correction_window_end=pl.lit(None, dtype=pl.Datetime("us")),
            smoother_start_end=pl.lit(None, dtype=pl.Datetime("us")),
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
    return forecast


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
        One row per test hour with a target: `time`, `local_date`, `local_hour`, `target`, `temp`,
        `g`, `gk`, `states_used`, `filter_row_end` and `filter_features_end` (null where the
        state used holds no row), `train_features_end` (the newest `features_end` of the hour's
        training rows), the columns of `OUTPUT_PROVENANCE`, `fold`, and `origin`.

    Raises:
        RuntimeError: If the filter's rows are out of time order.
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
    forecast = _test_rows(settings=settings, tables=tables, fold=fold, measured=measured)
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
        # A row enters the state used for a test day only once its features are all known.
        row_ends = (sequence["time"] + timedelta(hours=1)).to_numpy()
        features_ends = sequence["features_end"].to_numpy()
        if np.any(np.diff(features_ends) < np.timedelta64(0, "us")):
            msg = f"{fold.name} hour {hour}: the filter's rows are not in time order"
            raise RuntimeError(msg)
        known = np.searchsorted(features_ends, test_rows["known_by"].to_numpy(), side="right")
        states = run.states[known]
        gk = np.einsum("nd,nd->n", states, test_features)
        newest = np.maximum(known - 1, 0)
        # Where the state holds no row, the filter row's times are unknown, not row 0's times.
        empty = known == 0
        filter_row_end = pl.Series(row_ends[newest]).cast(pl.Datetime("us"))
        filter_features_end = pl.Series(features_ends[newest]).cast(pl.Datetime("us"))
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
                "time", "local_date", "local_hour", "target", "temp", *OUTPUT_PROVENANCE
            ).with_columns(
                g=pl.Series(g),
                gk=pl.Series(gk),
                states_used=pl.Series(known),
                filter_row_end=pl.when(pl.Series(empty)).then(None).otherwise(filter_row_end),
                filter_features_end=pl.when(pl.Series(empty))
                .then(None)
                .otherwise(filter_features_end),
                train_features_end=pl.lit(
                    train_rows["features_end"].max(), dtype=pl.Datetime("us")
                ),
            )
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
    if fold.forecast_weather and fold.origin is not None:
        check_gam_frame(
            settings=settings,
            origin=fold.origin,
            frame=result,
            ens=national_ens(settings=settings, tables=tables),
            corrections=pl.read_parquet(tables / f"ens_correction_{fold.origin.name}.parquet"),
        )
        checked = "every scored row passes the look-ahead rules"
    else:
        checked = "measured inputs, no look-ahead check"
    print(
        f"Fold {fold.name}: {training.height} training rows, {updates.height} update rows, "
        f"{result.height} test rows, {evaluations} likelihood evaluations, "
        f"{clock.monotonic() - started:.0f} s; day-lag fallbacks: "
        f"{training['load1d_fallback'].sum()} training rows, "
        f"{result['load1d_fallback'].sum()} test rows; week-lag fallbacks: "
        f"{training['load1w_fallback'].sum()} training rows, "
        f"{result['load1w_fallback'].sum()} test rows; {checked}.",
        flush=True,
    )
    return result


def _run_fold_job(job: tuple[CountrySettings, Path, FoldSpec, Path]) -> pl.DataFrame:
    """Unpack one job for the process pool."""
    settings, tables, fold, out_dir = job
    return run_fold(settings=settings, tables=tables, fold=fold, out_dir=out_dir)


def run_jobs(
    *, jobs: list[tuple[CountrySettings, Path, FoldSpec, Path]], workers: int
) -> list[pl.DataFrame]:
    """Run the folds, in a process pool when `workers` is above 1.

    Args:
        jobs: The folds' jobs.
        workers: The largest number of processes.

    Returns:
        Each fold's output, in the jobs' order.
    """
    if workers <= 1 or len(jobs) == 1:
        return [_run_fold_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(_run_fold_job, jobs))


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


def run_positive_controls(
    *, settings: CountrySettings, tables: Path, out_dir: Path, workers: int, smoke: bool
) -> None:
    """Fit the pre-registered positive control and the post hoc control, and print both.

    Args:
        settings: The country settings.
        tables: The tables folder.
        out_dir: The fits folder.
        workers: The largest number of processes.
        smoke: Whether this is a smoke run, which writes nothing to the experiment store.
    """
    folds = [
        positive_control_fold(settings=settings, day_types="weekday_only"),
        positive_control_fold(settings=settings, day_types="calendar"),
    ]
    results = run_jobs(
        jobs=[(settings, tables, fold, out_dir) for fold in folds], workers=min(workers, 2)
    )
    control = settings.positive_control
    for fold, result in zip(folds, results, strict=True):
        result.write_parquet(out_dir / f"{fold.name}.parquet")
        label = (
            "Positive control (pre-registered, 7 weekday types)"
            if fold.name == POSITIVE_CONTROL
            else "Post hoc control (calendar day types; sets no verdict)"
        )
        for arm, paper in (
            ("g", control.paper_mape_gam_pct),
            ("gk", control.paper_mape_kalman_pct),
        ):
            value = mape(frame=result, column=arm)
            print(
                f"{label} {arm}: MAPE {value:.3f}% over {result.height} hours, paper "
                f"{paper:.2f}%, miss {value - paper:+.3f} points (P0 tolerance "
                f"{control.tolerance_pct}, void above {control.invalid_miss_pct}).",
                flush=True,
            )
        if not smoke:
            for arm in ("g", "gk"):
                write_predictions(
                    experiment_id=settings.experiment_id,
                    name=f"{fold.name.replace('_', '-')}-{arm}",
                    frame=to_prediction_set(frame=result, arm=arm),
                    kind="quantiles",
                    row_set_id=control.row_set_id,
                )


def main() -> None:
    """Fit the positive controls, or the development folds of both origins."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--positive-control", action="store_true")
    parser.add_argument("--month", action="append", default=None, help="a test month (repeatable)")
    parser.add_argument("--origin", action="append", default=None, help="an origin (repeatable)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, marker="smoke_review", smoke=args.smoke, smoke_dir=args.smoke_dir
    )
    tables = root / "tables"
    out_dir = root / "fits"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.positive_control:
        run_positive_controls(
            settings=settings,
            tables=tables,
            out_dir=out_dir,
            workers=args.workers,
            smoke=args.smoke,
        )
        return
    months = args.month or list(settings.dev_months)
    check_months(settings=settings, months=months, sealed=args.sealed)
    origins = [o for o in settings.origins if args.origin is None or o.name in args.origin]
    folds = [
        development_fold(settings=settings, origin=origin, month=month)
        for origin in origins
        for month in months
    ]
    results = run_jobs(
        jobs=[(settings, tables, fold, out_dir) for fold in folds], workers=args.workers
    )
    combined = pl.concat(results)
    combined.write_parquet(out_dir / "development.parquet")
    finite = combined.select(pl.col("g").is_finite().all() & pl.col("gk").is_finite().all()).item()
    print(
        f"Development folds: {combined.height} rows; forecasts finite: {finite}; day-lag "
        f"fallbacks {combined['load1d_fallback'].sum()}, week-lag fallbacks "
        f"{combined['load1w_fallback'].sum()} (test rows).",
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
