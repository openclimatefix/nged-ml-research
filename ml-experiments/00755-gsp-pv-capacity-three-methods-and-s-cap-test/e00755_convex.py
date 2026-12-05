"""Experiment 755: the convex fit of solar capacity at a grid supply point.

The model is experiment 474's rung R4 with the cloud terms, refitted at the grid supply point on
plain arrays. A least-squares fit of the readings (MW) on these terms:

- an intercept for every half-hour of the day and day type (weekday, Saturday, Sunday or bank
  holiday): 144 columns;
- three smooth temperature series (current, trailing 24-hour mean, trailing 72-hour mean), each with
  a hinge basis at the knots of `TEMPERATURE_KNOTS_C` (experiment 129's smoothed temperatures);
- experiment 474's two cloud terms, the half-hour cloud and the day-mean cloud;
- `-C * s`, where `s` is the fleet's AC output per MW of AC capacity driven by the mean of the ERA5
  and CAMS irradiance, and `C >= 0` is the capacity in MW of AC.

Experiment 474 builds its design matrix from a `FeatureCache` that holds the Primaries' arrays, so
this module rebuilds the same terms from `SiteData` instead of editing experiment 474. The
temperature and cloud columns are z-scored on the window and ridge-penalised (`CONVEX_RIDGE`); the
intercepts and `C` are not penalised, apart from a tiny jitter that keeps empty day-type cells
solvable. The single sign constraint is solved exactly: if the unconstrained `C` is negative, the
constrained optimum has `C = 0`.

Month Gram matrices are accumulated once per fit, so a month-block bootstrap of 200 resamples costs
one batched solve. Modes:

- `seasonyear`: one fit per season-year window, with the bootstrap and the knee profile (the
  agreement table);
- `asof`: one point fit per monthly knot on the trailing 365 days ending 7 days before the knot;
- `inject`: the injection grid of `e00755_inject.py` (private per-farm recoveries).

Usage: `python e00755_convex.py seasonyear|asof|inject`.
"""

import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Final

import e00755_common as common
import e00755_inputs as inputs
import numpy as np
import polars as pl

JITTER: Final[float] = 1e-6
"""Relative ridge on every column, so that an empty day-type cell stays solvable."""


@dataclass(frozen=True)
class Design:
    """The nuisance columns of one window and the month of each row."""

    nuisance: np.ndarray
    month_slot: np.ndarray
    n_months: int
    penalty: np.ndarray


@dataclass(frozen=True)
class FitResult:
    """A capacity fit: the point value and one value per bootstrap resample.

    Attributes:
        capacity_mw: The point estimate (resample 0, which has every month weighted once).
        draws: The capacity of each resample, shape (resamples,), empty when none was asked for.
        rss: The residual sum of squares of the point fit.
        n_rows: Rows in the fit.
        source_max_time: The latest stamp of any row the fit read.
    """

    capacity_mw: float
    draws: np.ndarray
    rss: float
    n_rows: int
    source_max_time: np.datetime64


def usable_rows(*, site: inputs.SiteData, rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the `rows` where the reading, temperature means, and both irradiances are finite."""
    ok = (
        np.isfinite(y[rows])
        & np.isfinite(site.temp[rows])
        & np.isfinite(site.temp_24h[rows])
        & np.isfinite(site.temp_72h[rows])
        & np.isfinite(site.s_ac_mix[rows])
        & np.isfinite(site.ghi[rows])
    )
    return rows[ok]


def hinge_columns(*, values: np.ndarray) -> np.ndarray:
    """Return the series itself and its hinges `max(value - knot, 0)` at `TEMPERATURE_KNOTS_C`."""
    columns = [values] + [np.clip(values - k, 0.0, None) for k in common.TEMPERATURE_KNOTS_C]
    return np.stack(columns, axis=1)


def design_matrix(*, site: inputs.SiteData, rows: np.ndarray) -> Design:
    """Build the nuisance columns of the window's rows.

    Args:
        site: The series' arrays.
        rows: Row positions of the window, already filtered to usable rows.

    Returns:
        The intercept, temperature, and cloud columns, the month slot of each row, and the
        diagonal penalty (zero on the intercepts).
    """
    cell = site.daytype[rows] * 48 + site.slot[rows]
    intercepts = np.zeros((len(rows), 144))
    intercepts[np.arange(len(rows)), cell] = 1.0
    smooth = np.concatenate(
        [
            hinge_columns(values=site.temp[rows]),
            hinge_columns(values=site.temp_24h[rows]),
            hinge_columns(values=site.temp_72h[rows]),
            site.cloud_day[rows, None],
            site.cloud[rows, None],
        ],
        axis=1,
    )
    scale = smooth.std(axis=0)
    smooth = (smooth - smooth.mean(axis=0)) / np.where(scale > 0, scale, 1.0)
    nuisance = np.concatenate([intercepts, smooth], axis=1)
    penalty = np.concatenate(
        [np.full(144, JITTER), np.full(smooth.shape[1], common.CONVEX_RIDGE * len(rows) / 1000.0)]
    )
    months = site.time[rows].astype("datetime64[M]").astype(np.int64)
    month_slot = months - months.min()
    return Design(
        nuisance=nuisance,
        month_slot=month_slot,
        n_months=int(month_slot.max()) + 1,
        penalty=penalty,
    )


def month_blocks(*, n_months: int, n_resamples: int, seed: int) -> np.ndarray:
    """Return month weights: row 0 is all ones, the others are bootstrap counts over months.

    Args:
        n_months: Months in the window.
        n_resamples: Bootstrap resamples (0 for the point fit only).
        seed: The generator seed.

    Returns:
        Weights of shape (1 + n_resamples, n_months); every resample draws `n_months` months.
    """
    rng = np.random.default_rng(seed)
    point = np.ones((1, n_months))
    if n_resamples == 0:
        return point
    draws = rng.integers(0, n_months, size=(n_resamples, n_months))
    counts = np.stack([np.bincount(d, minlength=n_months) for d in draws]).astype(np.float64)
    return np.concatenate([point, counts])


def accumulate(
    *, design: Design, solar: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the per-month Gram matrix, right-hand side, and `y.y` of the fit's columns.

    The solar column is `-solar`, so that its coefficient is the capacity, and it is last.
    """
    x = np.concatenate([design.nuisance, -solar[:, None]], axis=1)
    p = x.shape[1]
    gram = np.zeros((design.n_months, p, p))
    rhs = np.zeros((design.n_months, p))
    yy = np.zeros(design.n_months)
    for month in range(design.n_months):
        members = design.month_slot == month
        if not members.any():
            continue
        xm = x[members]
        gram[month] = xm.T @ xm
        rhs[month] = xm.T @ y[members]
        yy[month] = float(y[members] @ y[members])
    return gram, rhs, yy


def solve_weighted(
    *, gram: np.ndarray, rhs: np.ndarray, yy: np.ndarray, weights: np.ndarray, penalty: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the capacity and residual sum of squares of each weighting of the months.

    Args:
        gram: Per-month Gram matrices, shape (months, p + 1, p + 1), solar column last.
        rhs: Per-month right-hand sides.
        yy: Per-month sums of squares of `y`.
        weights: Month weights, shape (fits, months).
        penalty: Diagonal ridge of the nuisance columns, length p.

    Returns:
        `(capacity, rss)`, each of shape (fits,); `C` is clipped at 0 by re-solving without it.
    """
    total_gram = np.einsum("bm,mpq->bpq", weights, gram)
    total_rhs = weights @ rhs
    total_yy = weights @ yy
    p = penalty.shape[0]
    ridge = np.diag(penalty)
    capacity = np.zeros(len(weights))
    rss = np.zeros(len(weights))
    for b in range(len(weights)):
        g = total_gram[b].copy()
        g[:p, :p] += ridge
        r = total_rhs[b]
        coef = np.linalg.solve(g + JITTER * np.eye(p + 1), r)
        if coef[-1] < 0.0:
            coef = np.append(np.linalg.solve(g[:p, :p] + JITTER * np.eye(p), r[:p]), 0.0)
        capacity[b] = coef[-1]
        rss[b] = total_yy[b] - 2.0 * coef @ r + coef @ total_gram[b] @ coef
    return capacity, rss


def fit_capacity(
    *,
    site: inputs.SiteData,
    rows: np.ndarray,
    y: np.ndarray | None = None,
    solar: np.ndarray | None = None,
    n_resamples: int = 0,
    seed: int = common.BOOTSTRAP_SEED,
) -> FitResult:
    """Fit the convex model to the window's rows and return the capacity.

    Args:
        site: The series' arrays.
        rows: Row positions of the window.
        y: The target in MW on the whole grid, or None for the series' own readings. An injection
            passes a target with NaN where its farm has a gap.
        solar: The solar column on the whole grid, or None for `s_ac_mix`.
        n_resamples: Month-block bootstrap resamples (0 for the point fit only).
        seed: The bootstrap seed.

    Returns:
        The point capacity, the bootstrap draws, and the fit's size and latest source time.
    """
    target = site.y if y is None else y
    column = site.s_ac_mix if solar is None else solar
    used = usable_rows(site=site, rows=rows, y=target)
    used = used[np.isfinite(column[used])]
    design = design_matrix(site=site, rows=used)
    gram, rhs, yy = accumulate(design=design, solar=column[used], y=target[used])
    weights = month_blocks(n_months=design.n_months, n_resamples=n_resamples, seed=seed)
    capacity, rss = solve_weighted(
        gram=gram, rhs=rhs, yy=yy, weights=weights, penalty=design.penalty
    )
    return FitResult(
        capacity_mw=float(capacity[0]),
        draws=capacity[1:],
        rss=float(rss[0]),
        n_rows=len(used),
        source_max_time=site.time[used].max(),
    )


@dataclass(frozen=True)
class KneeProfile:
    """The residual sum of squares and capacity at every knee, and the bootstrap of the best knee.

    Attributes:
        knees: The grid, with `NO_CLIP` last.
        rss: Residual sum of squares at each knee, point fit.
        capacity: Fitted `C` at each knee (the DC-side scale of `C * softmin(u_dc, k)`).
        best_draws: The best knee of each bootstrap resample.
    """

    knees: tuple[float, ...]
    rss: np.ndarray
    capacity: np.ndarray
    best_draws: np.ndarray


def knee_profile(
    *,
    site: inputs.SiteData,
    rows: np.ndarray,
    y: np.ndarray | None = None,
    n_resamples: int = common.N_BOOTSTRAP,
    seed: int = common.BOOTSTRAP_SEED,
) -> KneeProfile:
    """Profile the AC:DC knee: refit `C` with `C * softmin(u_dc, k)` at every `k` of the grid.

    The same month weights serve every knee, so the bootstrap of the best knee is paired.
    """
    target = site.y if y is None else y
    used = usable_rows(site=site, rows=rows, y=target)
    design = design_matrix(site=site, rows=used)
    weights = month_blocks(n_months=design.n_months, n_resamples=n_resamples, seed=seed)
    rss = np.zeros((len(common.KNEE_GRID), len(weights)))
    capacity = np.zeros_like(rss)
    for i, knee in enumerate(common.KNEE_GRID):
        gram, rhs, yy = accumulate(design=design, solar=site.knee[knee][used], y=target[used])
        capacity[i], rss[i] = solve_weighted(
            gram=gram, rhs=rhs, yy=yy, weights=weights, penalty=design.penalty
        )
    best = np.argmin(rss[:, 1:], axis=0)
    return KneeProfile(
        knees=common.KNEE_GRID,
        rss=rss[:, 0],
        capacity=capacity[:, 0],
        best_draws=np.array(common.KNEE_GRID)[best],
    )


def summarise_knee(*, profile: KneeProfile) -> dict[str, float | bool | None]:
    """Return `k*`, `1/k*`, its 80% interval, and whether the knee is identified.

    The knee is not identified if the 80% interval reaches `NO_CLIP`, or if the profile's drop from
    the unclipped fit to the best fit is under `KNEE_UNIDENTIFIED_DROP` of the unclipped residual.
    """
    best = int(np.argmin(profile.rss))
    knee = profile.knees[best]
    low, high = np.quantile(profile.best_draws, common.KNEE_INTERVAL, method="nearest")
    drop = float((profile.rss[-1] - profile.rss[best]) / profile.rss[-1])
    identified = bool(np.isfinite(high) and drop >= common.KNEE_UNIDENTIFIED_DROP)
    return {
        "k_star": None if not np.isfinite(knee) else float(knee),
        "dc_ac_ratio": None if not np.isfinite(knee) else float(1.0 / knee),
        "k_low": float(low),
        "k_high": None if not np.isfinite(high) else float(high),
        "rss_drop_share": drop,
        "identified": identified,
    }


def adjusted_response(
    *, site: inputs.SiteData, rows: np.ndarray, knee: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the readings minus the fitted intercept, temperature, and cloud terms, for one knee.

    The result is the part of the reading that the solar column explains: `-C * softmin(u_dc, k)`
    plus the residual. It is the y-axis of the binned-response chart (uninjected runs only).

    Args:
        site: The series' arrays.
        rows: Row positions of the window.
        knee: The knee of the solar column.

    Returns:
        The usable rows, the adjusted response in MW, and the fitted `C`.
    """
    used = usable_rows(site=site, rows=rows, y=site.y)
    design = design_matrix(site=site, rows=used)
    solar = site.knee[knee][used]
    x = np.concatenate([design.nuisance, -solar[:, None]], axis=1)
    gram = x.T @ x
    gram[: len(design.penalty), : len(design.penalty)] += np.diag(design.penalty)
    coef = np.linalg.solve(gram + JITTER * np.eye(x.shape[1]), x.T @ site.y[used])
    return used, site.y[used] - design.nuisance @ coef[:-1], float(coef[-1])


def seasonyear_row(*, site: inputs.SiteData, season_year: int) -> dict[str, float | int]:
    """Fit one season-year with the bootstrap and the knee profile, and return the table row."""
    start, end = common.season_year_window(season_year=season_year)
    rows = inputs.window_rows(site=site, start=start, end=end)
    fit = fit_capacity(site=site, rows=rows, n_resamples=common.N_BOOTSTRAP)
    profile = knee_profile(site=site, rows=rows)
    knee = summarise_knee(profile=profile)
    p10, p50, p90 = np.quantile(fit.draws, [common.INTERVAL[0], 0.5, common.INTERVAL[1]])
    return {
        "series": site.series,
        "season_year": season_year,
        "c_point_mw": fit.capacity_mw,
        "c_p10_mw": float(p10),
        "c_p50_mw": float(p50),
        "c_p90_mw": float(p90),
        "n_rows": fit.n_rows,
        **{f"knee_{k}": (float("nan") if v is None else float(v)) for k, v in knee.items()},
        "knee_rss": profile.rss.tolist(),
        "knee_capacity": profile.capacity.tolist(),
        "knee_best_draws": profile.best_draws.tolist(),
    }


def asof_row(*, site: inputs.SiteData, knot: datetime) -> dict[str, object]:
    """Fit the trailing window of a knot (point fit) and return the path row.

    The row holds `window_end` (the knot minus 7 days) and `source_max_time`, the latest stamp the
    fit read, which the guard tests assert is at or before `window_end`.
    """
    start, end = common.window_of_knot(knot=knot)
    assert end <= common.ERA5_END, f"the window of knot {knot} ends after the ERA5 record"
    rows = inputs.window_rows(site=site, start=start, end=end)
    fit = fit_capacity(site=site, rows=rows)
    return {
        "series": site.series,
        "knot": knot,
        "method": "convex",
        "value_mw": fit.capacity_mw,
        "window_start": start,
        "window_end": end,
        "source_max_time": common.from_np_us(value=fit.source_max_time),
        "n_rows": fit.n_rows,
    }


def run_seasonyear() -> None:
    """Write `capacity/convex_seasonyear.parquet` for both series and every season-year."""
    frame = pl.read_parquet(common.FRAME_PATH)
    rows = []
    for series in common.SERIES:
        site = inputs.site_data(frame=frame, series=series)
        rows += [seasonyear_row(site=site, season_year=sy) for sy in common.SEASON_YEARS]
        print(f"series {series}: season-years done", flush=True)
    common.CAPACITY_DIR.mkdir(parents=True, exist_ok=True)
    common.write_parquet_atomic(
        frame=pl.DataFrame(rows), target=common.CAPACITY_DIR / "convex_seasonyear.parquet"
    )


def run_asof() -> None:
    """Write `capacity/convex_asof.parquet`: one point fit per series and monthly knot.

    A knot from `FLAT_AFTER_KNOT` on is not fitted, because the ERA5 record is too short for its
    window; `e00755_paths.py` holds the last fitted value flat and labels it.
    """
    frame = pl.read_parquet(common.FRAME_PATH)
    rows = []
    for series in common.SERIES:
        site = inputs.site_data(frame=frame, series=series)
        rows += [
            asof_row(site=site, knot=k) for k in common.knot_times() if k < common.FLAT_AFTER_KNOT
        ]
        print(f"series {series}: knots done", flush=True)
    common.CAPACITY_DIR.mkdir(parents=True, exist_ok=True)
    common.write_parquet_atomic(
        frame=pl.DataFrame(rows), target=common.CAPACITY_DIR / "convex_asof.parquet"
    )


def run_smoke_knot() -> None:
    """Fit ONE knot of the first series and write `capacity/convex_smoke_knot.parquet`."""
    frame = pl.read_parquet(common.FRAME_PATH)
    site = inputs.site_data(frame=frame, series=common.SERIES[0])
    knot = next(k for k in common.knot_times() if k < common.FLAT_AFTER_KNOT)
    common.write_parquet_atomic(
        frame=pl.DataFrame([asof_row(site=site, knot=knot)]),
        target=common.CAPACITY_DIR / "convex_smoke_knot.parquet",
    )


def main() -> None:
    """Dispatch `seasonyear`, `asof`, `inject`, `smoke-knot`, or `smoke-inject`."""
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "seasonyear":
        run_seasonyear()
    elif mode == "asof":
        run_asof()
    elif mode == "inject":
        import e00755_inject as inject  # ty: ignore[unresolved-import]

        inject.run_grid(method="convex")
    elif mode == "smoke-knot":
        run_smoke_knot()
    elif mode == "smoke-inject":
        import e00755_inject as inject  # ty: ignore[unresolved-import]

        inject.run_smoke_jobs(method="convex")
    else:
        print(
            "usage: e00755_convex.py seasonyear | asof | inject | smoke-knot | smoke-inject",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
