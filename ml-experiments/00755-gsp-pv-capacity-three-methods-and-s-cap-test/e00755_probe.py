"""Experiment 755: the surrogate probe of solar capacity at a grid supply point.

**The probe runs on a CPU surrogate, because no stored network gives a capacity path over time.**
The GSP networks of experiments 750 and 753 read power lags and carry no time input, so a probe of
one of them returns a single level for the whole pre-training window. The surrogate is a small
lag-free multilayer perceptron fitted on one window, read by experiment 616's donor-day
regression. Every table and chart that holds its numbers is labelled "surrogate probe". It tests
the donor-day readout, not the forecasting network as a digital twin.

The surrogate has two hidden layers of 64 units and a Gaussian negative log-likelihood output. It
reads ERA5 temperature and its 24-hour and 72-hour trailing means, half-hourly CAMS global
irradiance and the clearness index, the sine and cosine of the half-hour and of the day of year, the
day type, and a holiday flag. It has no year, no trend, and no lags. Early stopping uses a holdout
of 10% of the window's days.

**The donor-day probe follows experiment 616.** The probe dates are the Tuesdays from April to
September inside the window. At a probe date and a daylight half-hour, the calendar inputs are held
at that date and slot, and the weather comes from donor days: the same half-hour on every other day
of the window within 21 days of the probe's day of year. The donor's clearness index is rescaled to
the probe's clear-sky irradiance, so the sun is the probe's. The response is regressed, within each
(probe date, slot) cell, on the fleet's AC output per MW (`s_ac`, formed at the probe's sun from the
rescaled irradiance with the Erbs split, at the half-hour) and on the donor's temperature. The
capacity is minus the slope on `s_ac`. A cell's intercept absorbs everything that depends on the
fixed calendar inputs.

The interval is the seed spread plus a day-block bootstrap (over probe dates) of 200 resamples. The
agreement table widens it by the spread of recovery across farms (experiment 649's rule).

Modes (`python e00755_probe.py MODE`):

- `smoke`: time one surrogate fit and write `capacity/probe_cadence.json`, which applies the
  cadence rule (quarterly knots if monthly knots would exceed 3 hours on 8 workers).
- `seasonyear`: one probe per season-year, with the bootstrap and the knee profile.
- `asof`: one probe per knot, at the cadence the smoke run fixed.
- `inject`: the injection grid of `e00755_inject.py` (private per-farm recoveries).

Experiment 750's fine-tuned networks probed with the lags marked missing are a separate required
cross-check, outside this module.
"""

import json
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Final

import e00755_common as common
import e00755_inputs as inputs
import numpy as np
import polars as pl
import pvlib

HOLDOUT_SEED_OFFSET: Final[int] = 91
N_FEATURES: Final[int] = 13
CLEARNESS_MAX: Final[float] = 1.5
MIN_CLEAR_SKY_FOR_PROBE_W_M2: Final[float] = 137.0
"""Haurwitz clear-sky GHI at 10 degrees of elevation, which stands in for the sun's elevation."""


@dataclass(frozen=True)
class SurrogateConfig:
    """The surrogate's size and training schedule; the defaults are the experiment's constants."""

    hidden: tuple[int, int] = common.SURROGATE_HIDDEN
    epochs: int = common.SURROGATE_EPOCHS
    patience: int = common.SURROGATE_PATIENCE
    batch: int = common.SURROGATE_BATCH
    learning_rate: float = common.SURROGATE_LEARNING_RATE
    holdout: float = common.SURROGATE_HOLDOUT


@dataclass(frozen=True)
class Surrogate:
    """A trained surrogate: the network and the inputs' standardisation."""

    network: object
    mean: np.ndarray
    scale: np.ndarray
    target_mean: float
    target_scale: float


def clearness_index(*, ghi: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """Return GHI over clear-sky GHI, clipped to 0 to `CLEARNESS_MAX`, and 0 at night."""
    day = clear > common.DAYLIGHT_CLEAR_SKY_W_M2
    return np.where(day, np.clip(ghi / np.maximum(clear, 1e-9), 0.0, CLEARNESS_MAX), 0.0)


def feature_matrix(
    *,
    temp: np.ndarray,
    temp_24h: np.ndarray,
    temp_72h: np.ndarray,
    ghi: np.ndarray,
    kt: np.ndarray,
    slot: np.ndarray,
    day_of_year: np.ndarray,
    daytype: np.ndarray,
    holiday: np.ndarray,
) -> np.ndarray:
    """Return the surrogate's 13 input columns: weather (5), calendar (4), day type (3), holiday."""
    angle_slot = 2.0 * np.pi * slot / 48.0
    angle_doy = 2.0 * np.pi * day_of_year / 366.0
    columns = [
        temp,
        temp_24h,
        temp_72h,
        ghi,
        kt,
        np.sin(angle_slot),
        np.cos(angle_slot),
        np.sin(angle_doy),
        np.cos(angle_doy),
        (daytype == 0).astype(np.float64),
        (daytype == 1).astype(np.float64),
        (daytype == 2).astype(np.float64),
        holiday,
    ]
    return np.stack(columns, axis=1)


def site_features(*, site: inputs.SiteData, rows: np.ndarray) -> np.ndarray:
    """Return the surrogate's inputs at the site's own rows."""
    return feature_matrix(
        temp=site.temp[rows],
        temp_24h=site.temp_24h[rows],
        temp_72h=site.temp_72h[rows],
        ghi=site.ghi[rows],
        kt=clearness_index(ghi=site.ghi[rows], clear=site.clear[rows]),
        slot=site.slot[rows],
        day_of_year=site.day_of_year[rows],
        daytype=site.daytype[rows],
        holiday=site.holiday[rows],
    )


def training_rows(*, site: inputs.SiteData, rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the window rows whose inputs and target are all finite."""
    x = site_features(site=site, rows=rows)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y[rows])
    return rows[ok]


def day_block_split(
    *, site: inputs.SiteData, rows: np.ndarray, share: float, seed: int
) -> np.ndarray:
    """Return a boolean mask of rows in the holdout: a random `share` of the window's days."""
    days = (site.time[rows] - np.timedelta64(30, "m")).astype("datetime64[D]").astype(np.int64)
    unique = np.unique(days)
    rng = np.random.default_rng(seed + HOLDOUT_SEED_OFFSET)
    chosen = rng.choice(unique, size=max(1, round(share * len(unique))), replace=False)
    return np.isin(days, chosen)


def train_surrogate(
    *,
    site: inputs.SiteData,
    rows: np.ndarray,
    y: np.ndarray,
    seed: int,
    config: SurrogateConfig | None = None,
) -> Surrogate:
    """Fit the surrogate on the window's rows with a Gaussian negative log-likelihood.

    Args:
        site: The series' arrays.
        rows: Row positions of the window.
        y: The target in MW on the whole grid (NaN rows are skipped).
        seed: The network's and the holdout's seed.
        config: The size and schedule, or None for the experiment's constants.

    Returns:
        The network with the best holdout loss and the standardisation.
    """
    import torch  # ty: ignore[unresolved-import]

    config = config or SurrogateConfig()
    torch.set_num_threads(common.SURROGATE_THREADS)
    torch.manual_seed(seed)
    used = training_rows(site=site, rows=rows, y=y)
    x = site_features(site=site, rows=used)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    target = y[used]
    t_mean, t_scale = float(target.mean()), float(target.std() or 1.0)
    held = day_block_split(site=site, rows=used, share=config.holdout, seed=seed)
    xt = torch.as_tensor((x - mean) / scale, dtype=torch.float32)
    yt = torch.as_tensor((target - t_mean) / t_scale, dtype=torch.float32)
    h1, h2 = config.hidden
    network = torch.nn.Sequential(
        torch.nn.Linear(N_FEATURES, h1),
        torch.nn.ReLU(),
        torch.nn.Linear(h1, h2),
        torch.nn.ReLU(),
        torch.nn.Linear(h2, 2),
    )
    optimiser = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    train_index = torch.as_tensor(np.flatnonzero(~held))
    hold_index = torch.as_tensor(np.flatnonzero(held))
    generator = torch.Generator().manual_seed(seed)

    def nll(index: torch.Tensor) -> torch.Tensor:
        out = network(xt[index])
        mu, log_sigma = out[:, 0], out[:, 1].clamp(-6.0, 3.0)
        return (log_sigma + 0.5 * ((yt[index] - mu) / log_sigma.exp()) ** 2).mean()

    best, best_state, waited = float("inf"), None, 0
    for _ in range(config.epochs):
        network.train()
        order = train_index[torch.randperm(len(train_index), generator=generator)]
        for a in range(0, len(order), config.batch):
            optimiser.zero_grad()
            loss = nll(order[a : a + config.batch])
            loss.backward()
            optimiser.step()
        network.eval()
        with torch.no_grad():
            value = float(nll(hold_index)) if len(hold_index) else float(nll(train_index))
        if value < best:
            best, waited = value, 0
            best_state = {k: v.clone() for k, v in network.state_dict().items()}
        else:
            waited += 1
            if waited >= config.patience:
                break
    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()
    return Surrogate(
        network=network, mean=mean, scale=scale, target_mean=t_mean, target_scale=t_scale
    )


def predict_mw(*, surrogate: Surrogate, x: np.ndarray) -> np.ndarray:
    """Return the surrogate's predicted mean in MW for input rows `x`."""
    import torch  # ty: ignore[unresolved-import]

    with torch.no_grad():
        z = torch.as_tensor((x - surrogate.mean) / surrogate.scale, dtype=torch.float32)
        out = surrogate.network(z)[:, 0].numpy().astype(np.float64)  # ty: ignore[call-non-callable]
    return out * surrogate.target_scale + surrogate.target_mean


# --- donor-day probe ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeCells:
    """The donor rows of every (probe date, slot) cell of one window.

    Attributes:
        x: The surrogate's inputs at each donor row, shape (rows, 13).
        cell: The cell index of each row.
        date: The probe date index of each row (the bootstrap block).
        temp: The donor's temperature.
        solar: The regressor `s_ac` at the probe's sun with the donor's rescaled irradiance.
        knee: The regressor `softmin(u_dc, k)` for every knee of the grid.
        source_max_time: The latest stamp of any row the probe read.
    """

    x: np.ndarray
    cell: np.ndarray
    date: np.ndarray
    temp: np.ndarray
    solar: np.ndarray
    knee: dict[float, np.ndarray]
    source_max_time: np.datetime64


def probe_dates(*, site: inputs.SiteData, rows: np.ndarray) -> list[np.datetime64]:
    """Return the Tuesdays in `PROBE_MONTHS` whose 48 half-hours all lie in the window's rows."""
    start = site.time[rows] - np.timedelta64(30, "m")
    days = start.astype("datetime64[D]")
    unique, counts = np.unique(days, return_counts=True)
    out = []
    for day, count in zip(unique, counts, strict=True):
        weekday = (day.astype(np.int64) + 3) % 7
        month = int(str(day)[5:7])
        if count == 48 and weekday == common.PROBE_WEEKDAY and month in common.PROBE_MONTHS:
            out.append(day)
    return out


def regressors_at_probe_sun(
    *, ghi: np.ndarray, zenith: np.ndarray, azimuth: np.ndarray, day_of_year: np.ndarray
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Return `s_ac` and `softmin(u_dc, k)` for global irradiance `ghi` at the probe's sun.

    The Erbs correlation splits `ghi` into beam and diffuse at the probe's zenith; the plane's
    irradiance follows from `inputs.plane_of_array_unit`.
    """
    split = pvlib.irradiance.erbs(ghi=ghi, zenith=zenith, datetime_or_doy=day_of_year + 1)
    dhi = np.nan_to_num(np.asarray(split["dhi"], dtype=np.float64))
    bhi = np.clip(ghi - dhi, 0.0, None)
    u_dc = inputs.plane_of_array_unit(
        ghi=ghi, bhi=bhi, dhi=dhi, zenith_deg=zenith, azimuth_deg=azimuth
    )
    return inputs.unit_ac_from_dc(u_dc=u_dc), {
        k: inputs.softmin(u=u_dc, knee=k) for k in common.KNEE_GRID
    }


def build_cells(*, site: inputs.SiteData, rows: np.ndarray) -> ProbeCells | None:
    """Build the donor rows of every probe cell of a window, or None if the window has no probe.

    Args:
        site: The series' arrays.
        rows: Row positions of the window.

    Returns:
        The donor rows and regressors, or None when no probe date or no donor exists.
    """
    dates = probe_dates(site=site, rows=rows)
    if not dates:
        return None
    window = np.zeros(len(site.time), dtype=bool)
    window[rows] = True
    start = site.time - np.timedelta64(30, "m")
    day_all = start.astype("datetime64[D]")
    kt_all = clearness_index(ghi=site.ghi, clear=site.clear)
    donor_ok = (
        window
        & np.isfinite(site.temp)
        & np.isfinite(site.temp_24h)
        & np.isfinite(site.temp_72h)
        & np.isfinite(kt_all)
    )
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("x", "cell", "date", "temp", "solar", "used_time")
    }
    knee_parts: dict[float, list[np.ndarray]] = {k: [] for k in common.KNEE_GRID}
    cell_id = 0
    for date_index, day in enumerate(dates):
        probe_rows = np.flatnonzero(window & (day_all == day))
        doy_probe = int(site.day_of_year[probe_rows[0]])
        for probe in probe_rows:
            if site.clear[probe] < MIN_CLEAR_SKY_FOR_PROBE_W_M2:
                continue
            distance = np.abs(site.day_of_year - doy_probe)
            distance = np.minimum(distance, 366 - distance)
            donors = np.flatnonzero(
                donor_ok
                & (site.slot == site.slot[probe])
                & (distance <= common.DONOR_WINDOW_DAYS)
                & (day_all != day)
            )
            if len(donors) == 0:
                continue
            kt = kt_all[donors]
            g_in = kt * site.clear[probe]
            n = len(donors)
            x = feature_matrix(
                temp=site.temp[donors],
                temp_24h=site.temp_24h[donors],
                temp_72h=site.temp_72h[donors],
                ghi=g_in,
                kt=kt,
                slot=np.full(n, site.slot[probe]),
                day_of_year=np.full(n, site.day_of_year[probe]),
                daytype=np.full(n, site.daytype[probe]),
                holiday=np.full(n, site.holiday[probe]),
            )
            s_ac, knees = regressors_at_probe_sun(
                ghi=g_in,
                zenith=np.full(n, site.zenith[probe]),
                azimuth=np.full(n, site.azimuth[probe]),
                day_of_year=np.full(n, site.day_of_year[probe]),
            )
            parts["x"].append(x)
            parts["cell"].append(np.full(n, cell_id))
            parts["date"].append(np.full(n, date_index))
            parts["temp"].append(site.temp[donors])
            parts["solar"].append(s_ac)
            parts["used_time"].append(np.append(site.time[donors], site.time[probe]))
            for k in common.KNEE_GRID:
                knee_parts[k].append(knees[k])
            cell_id += 1
    if cell_id == 0:
        return None
    return ProbeCells(
        x=np.concatenate(parts["x"]),
        cell=np.concatenate(parts["cell"]),
        date=np.concatenate(parts["date"]),
        temp=np.concatenate(parts["temp"]),
        solar=np.concatenate(parts["solar"]),
        knee={k: np.concatenate(v) for k, v in knee_parts.items()},
        source_max_time=np.concatenate(parts["used_time"]).max(),
    )


def demeaned_by_cell(*, values: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Return `values` minus the mean of the values in the same cell."""
    total = np.bincount(cell, weights=values)
    count = np.bincount(cell)
    return values - (total / np.maximum(count, 1))[cell]


def date_statistics(*, cells: ProbeCells, response: np.ndarray, solar: np.ndarray) -> np.ndarray:
    """Return the within-cell sufficient statistics of each probe date for `y ~ solar + temp`.

    Args:
        cells: The probe cells, with each row's cell, date, and temperature.
        response: The probed response of each row.
        solar: The solar input of each row.

    Returns:
        Shape (dates, 6): `ss`, `st`, `tt`, `sy`, `ty`, `yy`, each summed over the date's
        within-cell-demeaned rows.
    """
    s = demeaned_by_cell(values=solar, cell=cells.cell)
    t = demeaned_by_cell(values=cells.temp, cell=cells.cell)
    y = demeaned_by_cell(values=response, cell=cells.cell)
    stack = np.stack([s * s, s * t, t * t, s * y, t * y, y * y], axis=1)
    out = np.zeros((int(cells.date.max()) + 1, 6))
    np.add.at(out, cells.date, stack)
    return out


def solve_dates(*, stats: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the capacity (minus the solar slope) and the residual sum of squares per weighting."""
    total = weights @ stats
    ss, st, tt, sy, ty, yy = (total[:, i] for i in range(6))
    det = ss * tt - st * st
    det = np.where(np.abs(det) > 1e-12, det, np.nan)
    slope_s = (tt * sy - st * ty) / det
    slope_t = (ss * ty - st * sy) / det
    rss = yy - slope_s * sy - slope_t * ty
    return -slope_s, rss


@dataclass(frozen=True)
class ProbeResult:
    """One window's probe: per seed capacity, bootstrap draws, and the knee profile.

    Attributes:
        capacity_mw: Capacity of each seed, shape (seeds,).
        draws: Bootstrap capacities per seed, shape (seeds, resamples).
        knee_rss: Residual sum of squares per seed and knee, shape (seeds, knees).
        knee_capacity: Capacity per seed and knee, shape (seeds, knees).
        knee_best_draws: The best knee of every bootstrap resample, shape (seeds, resamples).
        n_cells: Probe cells in the window.
        source_max_time: The latest stamp the training rows and probe rows read.
    """

    capacity_mw: np.ndarray
    draws: np.ndarray
    knee_rss: np.ndarray
    knee_capacity: np.ndarray
    knee_best_draws: np.ndarray
    n_cells: int
    source_max_time: np.datetime64


def probe_window(
    *,
    site: inputs.SiteData,
    rows: np.ndarray,
    seeds: tuple[int, ...] = common.SURROGATE_SEEDS,
    y: np.ndarray | None = None,
    n_resamples: int = 0,
    with_knee: bool = False,
    config: SurrogateConfig | None = None,
) -> ProbeResult | None:
    """Train one surrogate per seed on the window and read each with the donor-day regression.

    Args:
        site: The series' arrays.
        rows: Row positions of the window.
        seeds: The surrogate seeds.
        y: The target in MW on the whole grid, or None for the series' own readings. An injection
            passes a target with NaN where its farm has a gap.
        n_resamples: Day-block bootstrap resamples over probe dates (0 for none).
        with_knee: Whether to profile the knee as well.
        config: The surrogate's size and schedule, or None for the experiment's constants.

    Returns:
        The probe's result, or None if the window holds no probe cell.
    """
    target = site.y if y is None else y
    cells = build_cells(site=site, rows=rows)
    if cells is None:
        return None
    n_dates = int(cells.date.max()) + 1
    weights = month_like_weights(n_dates=n_dates, n_resamples=n_resamples)
    capacity, draws, knee_rss, knee_cap, knee_best = [], [], [], [], []
    latest = cells.source_max_time
    for seed in seeds:
        surrogate = train_surrogate(site=site, rows=rows, y=target, seed=seed, config=config)
        used = training_rows(site=site, rows=rows, y=target)
        latest = max(latest, site.time[used].max())
        response = predict_mw(surrogate=surrogate, x=cells.x)
        c, _ = solve_dates(
            stats=date_statistics(cells=cells, response=response, solar=cells.solar),
            weights=weights,
        )
        capacity.append(float(c[0]))
        draws.append(c[1:])
        if with_knee:
            rss_k = np.zeros((len(common.KNEE_GRID), len(weights)))
            cap_k = np.zeros_like(rss_k)
            for i, k in enumerate(common.KNEE_GRID):
                cap_k[i], rss_k[i] = solve_dates(
                    stats=date_statistics(cells=cells, response=response, solar=cells.knee[k]),
                    weights=weights,
                )
            knee_rss.append(rss_k[:, 0])
            knee_cap.append(cap_k[:, 0])
            if n_resamples:
                best = np.nanargmin(
                    np.where(np.isfinite(rss_k[:, 1:]), rss_k[:, 1:], np.inf), axis=0
                )
                knee_best.append(np.array(common.KNEE_GRID)[best])
    return ProbeResult(
        capacity_mw=np.array(capacity),
        draws=np.array(draws),
        knee_rss=np.array(knee_rss),
        knee_capacity=np.array(knee_cap),
        knee_best_draws=np.array(knee_best),
        n_cells=int(cells.cell.max()) + 1,
        source_max_time=latest,
    )


def cell_responses(
    *, site: inputs.SiteData, rows: np.ndarray, seed: int = 0, config: SurrogateConfig | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the within-cell demeaned `s_ac` and probed response of one uninjected window.

    These are the two axes of the probe-response chart. The caller must pass an uninjected window:
    an injected response would reveal the farm.

    Args:
        site: The site's inputs.
        rows: The row indices of the window.
        seed: The seed of the surrogate.
        config: The surrogate's configuration, or None for the default.

    Returns:
        `(solar, response)`, or None if the window holds no probe cell.
    """
    cells = build_cells(site=site, rows=rows)
    if cells is None:
        return None
    surrogate = train_surrogate(site=site, rows=rows, y=site.y, seed=seed, config=config)
    response = predict_mw(surrogate=surrogate, x=cells.x)
    return (
        demeaned_by_cell(values=cells.solar, cell=cells.cell),
        demeaned_by_cell(values=response, cell=cells.cell),
    )


def month_like_weights(*, n_dates: int, n_resamples: int) -> np.ndarray:
    """Return date weights: row 0 is all ones, the others are bootstrap counts over probe dates."""
    rng = np.random.default_rng(common.BOOTSTRAP_SEED)
    point = np.ones((1, n_dates))
    if n_resamples == 0:
        return point
    draws = rng.integers(0, n_dates, size=(n_resamples, n_dates))
    counts = np.stack([np.bincount(d, minlength=n_dates) for d in draws]).astype(np.float64)
    return np.concatenate([point, counts])


def summarise(*, result: ProbeResult) -> dict[str, float]:
    """Return the median seed capacity and an 80% interval from the seed spread and the bootstrap.

    The interval's half-width combines, in quadrature, the seeds' standard deviation and the
    bootstrap's standard deviation (averaged over seeds), with the interval's normal quantile.
    """
    centre = float(np.median(result.capacity_mw))
    seed_sd = float(np.std(result.capacity_mw, ddof=1)) if len(result.capacity_mw) > 1 else 0.0
    boot_sd = float(np.mean(np.std(result.draws, axis=1))) if result.draws.size else 0.0
    half = 1.2816 * float(np.hypot(seed_sd, boot_sd))
    return {
        "c_median_mw": centre,
        "c_p10_mw": centre - half,
        "c_p90_mw": centre + half,
        "seed_sd_mw": seed_sd,
        "bootstrap_sd_mw": boot_sd,
    }


# --- modes -------------------------------------------------------------------------------------

_WORKER: dict[str, inputs.SiteData] = {}


def _load_worker_frame() -> None:
    """Load both series' arrays once per worker process."""
    common.single_thread_environment()
    if not _WORKER:
        frame = pl.read_parquet(common.FRAME_PATH)
        for series in common.SERIES:
            _WORKER[str(series)] = inputs.site_data(frame=frame, series=series)


def _task(task: Mapping[str, object]) -> dict[str, object]:
    """Run one probe task (a series and a window) in a worker and return its table row."""
    _load_worker_frame()
    site = _WORKER[str(task["series"])]
    start, end = task["start"], task["end"]
    rows = inputs.window_rows(site=site, start=start, end=end)  # ty: ignore[invalid-argument-type]
    started = time.monotonic()
    result = probe_window(
        site=site,
        rows=rows,
        n_resamples=int(task["resamples"]),  # ty: ignore[invalid-argument-type]
        with_knee=bool(task["with_knee"]),
    )
    row: dict[str, object] = {
        "series": task["series"],
        "key": task["key"],
        "window_start": start,
        "window_end": end,
        "seconds": time.monotonic() - started,
    }
    if result is None:
        return {**row, "n_cells": 0}
    row.update(summarise(result=result))
    row["n_cells"] = result.n_cells
    row["source_max_time"] = common.from_np_us(value=result.source_max_time)
    if bool(task["with_knee"]):
        row["knee_rss"] = result.knee_rss.mean(axis=0).tolist()
        row["knee_capacity"] = result.knee_capacity.mean(axis=0).tolist()
        row["knee_best_draws"] = result.knee_best_draws.ravel().tolist()
    return row


def run_tasks(*, tasks: Sequence[Mapping[str, object]]) -> pl.DataFrame:
    """Run the tasks on `WORKERS` single-thread worker processes and return one row per task."""
    with ProcessPoolExecutor(max_workers=common.WORKERS) as pool:
        rows = list(pool.map(_task, tasks))
    return pl.DataFrame(rows, infer_schema_length=None)


def run_smoke() -> None:
    """Time one surrogate probe and write the cadence decision to `capacity/probe_cadence.json`."""
    frame = pl.read_parquet(common.FRAME_PATH)
    site = inputs.site_data(frame=frame, series=common.SERIES[0])
    start, end = common.window_of_knot(knot=common.knot_times()[0])
    rows = inputs.window_rows(site=site, start=start, end=end)
    began = time.monotonic()
    probe_window(site=site, rows=rows, seeds=(0,))
    seconds = time.monotonic() - began
    n_fits = len(common.SERIES) * len(common.knot_times()) * len(common.SURROGATE_SEEDS)
    quarterly = common.cadence_is_quarterly(seconds_per_fit=seconds, n_fits=n_fits)
    common.CAPACITY_DIR.mkdir(parents=True, exist_ok=True)
    common.write_text_atomic(
        target=common.CAPACITY_DIR / "probe_cadence.json",
        text=json.dumps(
            {"seconds_per_fit": seconds, "n_fits": n_fits, "quarterly": quarterly}, indent=1
        ),
    )
    print(f"{seconds:.0f} s per fit; quarterly knots: {quarterly}")


def run_seasonyear() -> None:
    """Write `capacity/probe_seasonyear.parquet`: every season-year with the bootstrap and knee."""
    tasks = []
    for series in common.SERIES:
        for season_year in common.SEASON_YEARS:
            start, end = common.season_year_window(season_year=season_year)
            tasks.append(
                {
                    "series": series,
                    "key": season_year,
                    "start": start,
                    "end": end,
                    "resamples": common.N_BOOTSTRAP,
                    "with_knee": True,
                }
            )
    common.CAPACITY_DIR.mkdir(parents=True, exist_ok=True)
    common.write_parquet_atomic(
        frame=run_tasks(tasks=tasks), target=common.CAPACITY_DIR / "probe_seasonyear.parquet"
    )


def run_asof() -> None:
    """Write `capacity/probe_asof.parquet`: one probe per series and knot, at the smoke cadence.

    A knot from `FLAT_AFTER_KNOT` on is not fitted; `e00755_paths.py` holds the last value flat.
    """
    cadence_file = common.CAPACITY_DIR / "probe_cadence.json"
    assert cadence_file.exists(), f"{cadence_file} is missing; run `e00755_probe.py smoke` first"
    quarterly = bool(json.loads(cadence_file.read_text())["quarterly"])
    tasks = []
    for series in common.SERIES:
        for knot in common.knot_times(quarterly=quarterly):
            if knot >= common.FLAT_AFTER_KNOT:
                continue
            start, end = common.window_of_knot(knot=knot)
            assert end <= common.ERA5_END, f"the window of knot {knot} ends after the ERA5 record"
            tasks.append(
                {
                    "series": series,
                    "key": knot.isoformat(),
                    "start": start,
                    "end": end,
                    "resamples": 0,
                    "with_knee": False,
                }
            )
    common.CAPACITY_DIR.mkdir(parents=True, exist_ok=True)
    out = run_tasks(tasks=tasks).with_columns(quarterly=pl.lit(quarterly))
    common.write_parquet_atomic(frame=out, target=common.CAPACITY_DIR / "probe_asof.parquet")


def run_smoke_knot() -> None:
    """Fit ONE knot of the first series; write `capacity/probe_smoke_knot.parquet`."""
    knot = next(k for k in common.knot_times() if k < common.FLAT_AFTER_KNOT)
    start, end = common.window_of_knot(knot=knot)
    task = {
        "series": common.SERIES[0],
        "key": knot.isoformat(),
        "start": start,
        "end": end,
        "resamples": 0,
        "with_knee": False,
    }
    common.write_parquet_atomic(
        frame=run_tasks(tasks=[task]), target=common.CAPACITY_DIR / "probe_smoke_knot.parquet"
    )


def main() -> None:
    """Dispatch `smoke`, `seasonyear`, `asof`, `inject`, `smoke-knot`, or `smoke-inject`."""
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        run_smoke()
    elif mode == "seasonyear":
        run_seasonyear()
    elif mode == "asof":
        run_asof()
    elif mode == "inject":
        import e00755_inject as inject  # ty: ignore[unresolved-import]

        inject.run_grid(method="probe")
    elif mode == "smoke-knot":
        run_smoke_knot()
    elif mode == "smoke-inject":
        import e00755_inject as inject  # ty: ignore[unresolved-import]

        inject.run_smoke_jobs(method="probe")
    else:
        print(
            "usage: e00755_probe.py smoke | seasonyear | asof | inject | smoke-knot | smoke-inject",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
