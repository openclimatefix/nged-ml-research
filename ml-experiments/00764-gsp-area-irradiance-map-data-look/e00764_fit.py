# ruff: noqa: E501
"""Experiment 764 step 5: fit the sunshine models with each month held out (CPU).

Every model is `power = calendar and weather terms - sum of weight x sunshine`, with non-negative
weights, fitted by penalised least squares from per-month cross-product matrices, so that holding
a month out means subtracting its matrices. See the experiment's `result.md` for the design.

Models (`MODELS`): `none` (no sunshine), `era5`, `pixel`, `centroid`, `area`, `oracle` (one slope per
season-year on one regressor), `map` and `map_ring` (a weight per pixel scaled by the season-year
factor of the `area` fit and pulled toward the uniform weight), and `map_year` (a weight per pixel
per season-year, pulled toward the all-years weights).

Outputs under `<DATA_DIR>/fits/<tag>/series_<s>.npz`: for the scored rows `time_end`, `y`, and one
`pred_<model>` array each; per fold the chosen penalties and the `map`, `map_ring`, and `map_year`
weights (`w_<model>_<month>`).

Usage: python e00764_fit.py run --tag main [--start 2024-01-01] [--workers 4]
       python e00764_fit.py selftest
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import e00764_common as k
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import lsq_linear

MODELS: Final[tuple[str, ...]] = (
    "none",
    "era5",
    "pixel",
    "centroid",
    "area",
    "oracle",
    "map",
    "map_ring",
    "map_year",
)
AGG: Final[dict[str, str]] = {
    "era5": "era5",
    "pixel": "pixel",
    "centroid": "centroid",
    "area": "area",
    "oracle": "pvlive",
}
SCORED_FIRST: Final[str] = "2025-10"
SCORED_LAST: Final[str] = "2026-09"
BUFFER_DAYS: Final[int] = 3
LAMBDAS: Final[tuple[float, ...]] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
INNER_FOLDS: Final[int] = 6
BASE_RIDGE: Final[float] = 1e-6
TEMP_KNOTS: Final[tuple[float, ...]] = (5.0, 12.0, 18.0)


@dataclass
class Rows:
    """The rows one series is fitted and scored on, and their design pieces."""

    series: int
    time_end: np.ndarray
    y: np.ndarray
    base: np.ndarray
    w: np.ndarray
    group: np.ndarray
    epoch: np.ndarray
    day: np.ndarray
    n_inside: int
    n_ring: int
    names: dict[str, int]
    epochs: list[int]


def _keys(*, time_end: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return month key, epoch, day number, and half-hour slot of each half-hour end label."""
    start = time_end - np.timedelta64(1, "m")
    month = start.astype("datetime64[M]")
    key = month.astype(int)
    year = month.astype("datetime64[Y]").astype(int) + 1970
    moy = key % 12 + 1
    epoch = np.where(moy >= 11, year + 1, year)
    day = start.astype("datetime64[D]").astype(int)
    slot = ((time_end - start.astype("datetime64[D]")) / np.timedelta64(30, "m")).astype(int)
    return key, epoch, day, slot


def load_rows(
    *, series: int, start: str, y_override: np.ndarray | None = None, need_pvlive: bool = True
) -> Rows:
    """Return the rows of one series with every input present, from `start`.

    Args:
        series: The GSP series.
        start: First half-hour end label date, such as `2024-01-01`.
        y_override: A target to use instead of the real power (the known-answer test), indexed by
            the full time grid.
        need_pvlive: Whether rows must have PV_Live's estimate (the `oracle` model reads it).

    Returns:
        The rows and their design matrices.
    """
    z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
    time_end = z["time_end"]
    power = z["power"] if y_override is None else y_override
    inside = z["sis_pixels"].astype(np.float64)
    ring = z["sis_ring"].astype(np.float64)
    pix = inside[:, int(z["nearest"])]
    cen = inside[:, int(z["centroid"])]
    cols = [inside, ring, z["era5_sw"][:, None], pix[:, None], cen[:, None]]
    area = z["sis_area"][:, None]
    pvl = z["pvlive_mw"][:, None]
    w_all = np.hstack([*cols, area, pvl])
    scale = np.concatenate([np.full(inside.shape[1] + ring.shape[1] + 3, 1e-3), [1e-3], [1e-2]])
    w_all = w_all * scale
    if not need_pvlive:
        w_all[:, -1] = 0.0
    ok = (
        (time_end >= np.datetime64(start))
        & (z["elevation"] > 0)
        & np.isfinite(power)
        & np.isfinite(z["era5_temp"])
        & np.isfinite(z["era5_wind"])
        & np.isfinite(w_all).all(axis=1)
    )
    idx = np.where(ok)[0]
    t = time_end[idx]
    key, epoch, day, slot = _keys(time_end=t)
    moy = key % 12
    cell = moy * 49 + slot
    _, cell_id = np.unique(cell, return_inverse=True)
    n_cell = int(cell_id.max()) + 1
    cell_dummies = np.zeros((len(idx), n_cell))
    cell_dummies[np.arange(len(idx)), cell_id] = 1.0
    weekend = ((day + 4) % 7 >= 5).astype(float)[:, None]  # 1970-01-01 is a Thursday
    epochs = sorted(set(epoch.tolist()))
    level = np.stack([(epoch == e).astype(float) for e in epochs[1:]], axis=1)
    temp = z["era5_temp"][idx][:, None]
    hinges = np.hstack([temp] + [np.maximum(temp - kn, 0.0) for kn in TEMP_KNOTS])
    wind = z["era5_wind"][idx][:, None]
    base = np.hstack([cell_dummies, weekend, level, hinges, wind])
    n_in = inside.shape[1]
    n_ring = ring.shape[1]
    names = {
        "era5": n_in + n_ring,
        "pixel": n_in + n_ring + 1,
        "centroid": n_in + n_ring + 2,
        "area": n_in + n_ring + 3,
        "pvlive": n_in + n_ring + 4,
    }
    return Rows(
        series=series,
        time_end=t,
        y=power[idx],
        base=base,
        w=w_all[idx],
        group=key,
        epoch=epoch,
        day=day,
        n_inside=n_in,
        n_ring=n_ring,
        names=names,
        epochs=epochs,
    )


@dataclass
class Gram:
    """Cross-product matrices of one set of rows."""

    bb: np.ndarray
    bw: np.ndarray
    ww: np.ndarray
    by: np.ndarray
    wy: np.ndarray
    yy: float
    n: int


def gram(*, rows: Rows, idx: np.ndarray) -> Gram:
    """Return the cross-product matrices of the rows at `idx`."""
    xb = rows.base[idx]
    w = rows.w[idx]
    y = rows.y[idx]
    return Gram(xb.T @ xb, xb.T @ w, w.T @ w, xb.T @ y, w.T @ y, float(y @ y), len(idx))


def subtract(*, a: Gram, b: Gram) -> Gram:
    """Return `a` minus `b`."""
    return Gram(
        a.bb - b.bb, a.bw - b.bw, a.ww - b.ww, a.by - b.by, a.wy - b.wy, a.yy - b.yy, a.n - b.n
    )


def tmatrix(*, model: str, rows: Rows, epoch: int, factor: dict[int, float]) -> np.ndarray:
    """Return the map from the raw sunshine columns to the model's sunshine columns for an epoch.

    Args:
        model: The model name.
        rows: The rows (for the column layout).
        epoch: The season-year of the rows the matrix applies to.
        factor: The season-year factors of the `map` models.

    Returns:
        A matrix with one row per raw sunshine column and one column per model parameter.
    """
    pw = rows.w.shape[1]
    n_e = len(rows.epochs)
    e = rows.epochs.index(epoch)
    n_in = rows.n_inside
    if model == "none":
        return np.zeros((pw, 0))
    if model in AGG:
        t = np.zeros((pw, n_e))
        t[rows.names[AGG[model]], e] = 1.0
        return t
    if model == "map":
        t = np.zeros((pw, n_in))
        t[np.arange(n_in), np.arange(n_in)] = factor[epoch]
        return t
    if model == "map_ring":
        n = n_in + rows.n_ring
        t = np.zeros((pw, n))
        t[np.arange(n), np.arange(n)] = factor[epoch]
        return t
    if model == "map_year":
        t = np.zeros((pw, n_in * n_e + n_in))
        t[np.arange(n_in), e * n_in + np.arange(n_in)] = 1.0
        return t
    msg = f"unknown model {model}"
    raise ValueError(msg)


def assemble(
    *,
    grams: dict[int, Gram],
    group_epoch: dict[int, int],
    rows: Rows,
    model: str,
    factor: dict[int, float],
) -> tuple[np.ndarray, ...]:
    """Sum the grams of the groups into the blocks of one model.

    Args:
        grams: The cross-product matrices per month.
        group_epoch: The season-year of each month.
        rows: The rows (for the column layout).
        model: The model name.
        factor: The season-year factors of the `map` models.

    Returns:
        `gbb`, `gbs`, `gss`, `bb`, `bs`, `yy`, `n`: the base block, the base-by-sunshine block, the
        sunshine block, the base and sunshine right-hand sides (sunshine columns are `-w @ T`), the
        sum of squares, and the row count.
    """
    pb = rows.base.shape[1]
    gbb = np.zeros((pb, pb))
    by = np.zeros(pb)
    yy = 0.0
    n = 0
    q = None
    gbs = gss = bs = None
    for g, gm in grams.items():
        t = tmatrix(model=model, rows=rows, epoch=group_epoch[g], factor=factor)
        if q is None:
            q = t.shape[1]
            gbs = np.zeros((pb, q))
            gss = np.zeros((q, q))
            bs = np.zeros(q)
        gbb += gm.bb
        by += gm.by
        yy += gm.yy
        n += gm.n
        if q:
            gbs -= gm.bw @ t
            gss += t.T @ gm.ww @ t
            bs -= t.T @ gm.wy
    return gbb, gbs, gss, by, bs, yy, n  # ty: ignore[invalid-explicit-return]


def solve(
    *,
    blocks: tuple[np.ndarray, ...],
    penalty: np.ndarray | None,
    prior: np.ndarray | None,
    extra_rhs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the base coefficients and the non-negative sunshine weights.

    Args:
        blocks: The output of `assemble`.
        penalty: The quadratic penalty matrix of the sunshine weights, or None.
        prior: The vector the penalty pulls the weights toward (`penalty @ prior` is added to the
            right-hand side).
        extra_rhs: A vector added to the sunshine right-hand side as it is.

    Returns:
        The base coefficients and the sunshine weights.
    """
    gbb, gbs, gss, by, bs, _, _ = blocks
    ridge = BASE_RIDGE * float(np.mean(np.diag(gbb)))
    gbb_r = gbb + ridge * np.eye(len(gbb))
    cb = cho_factor(gbb_r)
    if gss.shape[0] == 0:
        return cho_solve(cb, by), np.zeros(0)
    inv_gbs = cho_solve(cb, gbs)
    a = gss - gbs.T @ inv_gbs
    b = bs - gbs.T @ cho_solve(cb, by)
    if penalty is not None:
        a = a + penalty
        if prior is not None:
            b = b + penalty @ prior
        if extra_rhs is not None:
            b = b + extra_rhs
    a = (a + a.T) / 2.0
    a = a + 1e-10 * float(np.mean(np.diag(a))) * np.eye(len(a))
    r = np.linalg.cholesky(a).T
    c = solve_triangular(r.T, b, lower=True)
    theta = lsq_linear(r, c, bounds=(0.0, np.inf), method="bvls").x
    beta = cho_solve(cb, by - gbs @ theta)
    return beta, theta


def sse(*, blocks: tuple[np.ndarray, ...], beta: np.ndarray, theta: np.ndarray) -> float:
    """Return the sum of squared errors of a fit on the rows summarised by `blocks`."""
    gbb, gbs, gss, by, bs, yy, _ = blocks
    quad = beta @ gbb @ beta
    cross = 0.0
    lin = beta @ by
    if len(theta):
        quad += 2 * beta @ gbs @ theta + theta @ gss @ theta
        lin += theta @ bs
    return float(yy - 2 * lin + quad + cross)


def area_factor(
    *, grams: dict[int, Gram], group_epoch: dict[int, int], rows: Rows
) -> tuple[dict[int, float], float]:
    """Return the season-year factors and the mean slope of the `area` fit on `grams`."""
    blocks = assemble(grams=grams, group_epoch=group_epoch, rows=rows, model="area", factor={})
    _, theta = solve(blocks=blocks, penalty=None, prior=None)
    count = {e: sum(g.n for gi, g in grams.items() if group_epoch[gi] == e) for e in rows.epochs}
    total = sum(count.values())
    mean = sum(theta[i] * count[e] for i, e in enumerate(rows.epochs)) / total
    mean = max(mean, 1e-9)
    return {e: float(theta[i] / mean) for i, e in enumerate(rows.epochs)}, float(mean)


def fit_model(
    *,
    grams: dict[int, Gram],
    group_epoch: dict[int, int],
    rows: Rows,
    model: str,
    factor: dict[int, float],
    mean_slope: float,
    lam: float | None = None,
    lam2: float | None = None,
    all_years_w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit one model on `grams`; for the map models the penalty is `lam` (and `lam2`)."""
    blocks = assemble(grams=grams, group_epoch=group_epoch, rows=rows, model=model, factor=factor)
    n_in = rows.n_inside
    penalty = prior = extra_rhs = None
    if model in ("map", "map_ring"):
        q = blocks[2].shape[0]
        penalty = lam * np.eye(q)  # ty: ignore[unsupported-operator]
        prior = np.zeros(q)
        prior[:n_in] = mean_slope / n_in
    elif model == "map_year":
        n_e = len(rows.epochs)
        q = n_in * n_e + n_in
        penalty = np.zeros((q, q))
        eye = np.eye(n_in)
        for e in range(n_e):
            sl = slice(e * n_in, (e + 1) * n_in)
            penalty[sl, sl] += lam2 * eye  # ty: ignore[unsupported-operator]
            penalty[sl, n_e * n_in :] -= lam2 * eye  # ty: ignore[unsupported-operator]
            penalty[n_e * n_in :, sl] -= lam2 * eye  # ty: ignore[unsupported-operator]
            penalty[n_e * n_in :, n_e * n_in :] += lam2 * eye  # ty: ignore[unsupported-operator]
        penalty[n_e * n_in :, n_e * n_in :] += lam * eye  # ty: ignore[unsupported-operator]
        prior = None
        extra_rhs = np.zeros(q)
        extra_rhs[n_e * n_in :] = lam * mean_slope / n_in  # ty: ignore[unsupported-operator]
    beta, theta = solve(blocks=blocks, penalty=penalty, prior=prior, extra_rhs=extra_rhs)
    return beta, theta, {"blocks": blocks}


def scale_of(*, blocks: tuple[np.ndarray, ...]) -> float:
    """Return the mean diagonal of the base-adjusted sunshine block, the unit of the penalties."""
    gbb, gbs, gss, *_ = blocks
    cb = cho_factor(gbb + BASE_RIDGE * float(np.mean(np.diag(gbb))) * np.eye(len(gbb)))
    a = gss - gbs.T @ cho_solve(cb, gbs)
    return float(np.mean(np.diag(a)))


def choose_lambda(
    *,
    grams: dict[int, Gram],
    group_epoch: dict[int, int],
    rows: Rows,
    model: str,
    lam: float | None,
) -> tuple[float, float]:
    """Return the penalty with the lowest interleaved-month cross-validated error, and the unit.

    Args:
        grams: The training groups' grams (buffer rows removed).
        group_epoch: The season-year of each group.
        rows: The rows.
        model: `map`, `map_ring`, or `map_year`.
        lam: For `map_year`, the already chosen penalty toward the uniform weight; else None.

    Returns:
        The chosen penalty and the penalty unit.
    """
    order = sorted(grams)
    folds = [order[r::INNER_FOLDS] for r in range(INNER_FOLDS)]
    full_factor, _ = area_factor(grams=grams, group_epoch=group_epoch, rows=rows)
    unit = scale_of(
        blocks=assemble(
            grams=grams, group_epoch=group_epoch, rows=rows, model=model, factor=full_factor
        )
    )
    total = dict.fromkeys(LAMBDAS, 0.0)
    for fold in folds:
        train = {g: grams[g] for g in order if g not in fold}
        held = {g: grams[g] for g in fold}
        factor, mean_slope = area_factor(grams=train, group_epoch=group_epoch, rows=rows)
        for lam_rel in LAMBDAS:
            if model == "map_year":
                beta, theta, _ = fit_model(
                    grams=train,
                    group_epoch=group_epoch,
                    rows=rows,
                    model=model,
                    factor=factor,
                    mean_slope=mean_slope,
                    lam=lam,
                    lam2=lam_rel * unit,
                )
            else:
                beta, theta, _ = fit_model(
                    grams=train,
                    group_epoch=group_epoch,
                    rows=rows,
                    model=model,
                    factor=factor,
                    mean_slope=mean_slope,
                    lam=lam_rel * unit,
                )
            test = assemble(
                grams=held, group_epoch=group_epoch, rows=rows, model=model, factor=factor
            )
            total[lam_rel] += sse(blocks=test, beta=beta, theta=theta)
    best = min(total, key=total.get)  # ty: ignore[no-matching-overload]
    return float(best), float(unit)


def predict(
    *,
    rows: Rows,
    idx: np.ndarray,
    model: str,
    beta: np.ndarray,
    theta: np.ndarray,
    factor: dict[int, float],
) -> np.ndarray:
    """Return the fitted mean for the rows at `idx`."""
    out = rows.base[idx] @ beta
    if len(theta) == 0:
        return out
    for e in rows.epochs:
        sel = idx[rows.epoch[idx] == e]
        if not len(sel):
            continue
        t = tmatrix(model=model, rows=rows, epoch=e, factor=factor)
        pos = np.searchsorted(idx, sel)
        out[pos] -= rows.w[sel] @ (t @ theta)
    return out


def fold(args: tuple[int, int]) -> dict:
    """Fit every model with one month held out and return its predictions and weights."""
    held, _ = args
    rows = ROWS
    order = sorted(GRAMS)
    group_epoch = GROUP_EPOCH
    held_idx = np.where(rows.group == held)[0]
    lo = rows.day[held_idx].min() - BUFFER_DAYS
    hi = rows.day[held_idx].max() + BUFFER_DAYS
    near = np.where((rows.day >= lo) & (rows.day <= hi) & (rows.group != held))[0]
    adjusted: dict[int, Gram] = {}
    for g in order:
        if g == held:
            continue
        part = near[rows.group[near] == g]
        adjusted[g] = subtract(a=GRAMS[g], b=gram(rows=rows, idx=part)) if len(part) else GRAMS[g]
    factor, mean_slope = area_factor(grams=adjusted, group_epoch=group_epoch, rows=rows)
    out: dict = {"held": held, "pred": {}, "weights": {}, "lambda": {}, "factor": factor}
    lam_map = None
    for model in MODELS:
        if model == "oracle" and NO_ORACLE:
            continue
        if model in ("map", "map_ring"):
            lam_rel, unit = choose_lambda(
                grams=adjusted, group_epoch=group_epoch, rows=rows, model=model, lam=None
            )
            lam = lam_rel * unit
            out["lambda"][model] = lam_rel
            if model == "map":
                lam_map = lam
            beta, theta, _ = fit_model(
                grams=adjusted,
                group_epoch=group_epoch,
                rows=rows,
                model=model,
                factor=factor,
                mean_slope=mean_slope,
                lam=lam,
            )
        elif model == "map_year":
            lam2_rel, unit = choose_lambda(
                grams=adjusted, group_epoch=group_epoch, rows=rows, model=model, lam=lam_map
            )
            out["lambda"][model] = lam2_rel
            beta, theta, _ = fit_model(
                grams=adjusted,
                group_epoch=group_epoch,
                rows=rows,
                model=model,
                factor=factor,
                mean_slope=mean_slope,
                lam=lam_map,
                lam2=lam2_rel * unit,
            )
        else:
            beta, theta, _ = fit_model(
                grams=adjusted,
                group_epoch=group_epoch,
                rows=rows,
                model=model,
                factor=factor,
                mean_slope=mean_slope,
            )
        out["pred"][model] = predict(
            rows=rows, idx=held_idx, model=model, beta=beta, theta=theta, factor=factor
        )
        if model.startswith("map") or model in AGG:
            out["weights"][model] = theta
    out["idx"] = held_idx
    return out


NO_ORACLE: bool = False
ROWS: Rows
GRAMS: dict[int, Gram]
GROUP_EPOCH: dict[int, int]


def run(
    *,
    series: int,
    start: str,
    tag: str,
    workers: int,
    y_override: np.ndarray | None = None,
    no_oracle: bool = False,
) -> Path:
    """Fit one series and write its outputs.

    Args:
        series: The GSP series.
        start: First date of the fitting window.
        tag: The output folder name.
        workers: The number of worker processes.
        y_override: A synthetic target for the known-answer test.
        no_oracle: Skip PV_Live, so rows before its start are used and `oracle` is left out.

    Returns:
        The path of the written file.
    """
    global ROWS, GRAMS, GROUP_EPOCH, NO_ORACLE  # noqa: PLW0603
    NO_ORACLE = no_oracle
    ROWS = load_rows(series=series, start=start, y_override=y_override, need_pvlive=not no_oracle)
    groups = sorted(set(ROWS.group.tolist()))
    GRAMS = {g: gram(rows=ROWS, idx=np.where(ROWS.group == g)[0]) for g in groups}
    GROUP_EPOCH = {g: int(ROWS.epoch[np.where(ROWS.group == g)[0][0]]) for g in groups}
    first = (np.datetime64(SCORED_FIRST) - np.datetime64("1970-01")).astype(int)
    last = (np.datetime64(SCORED_LAST) - np.datetime64("1970-01")).astype(int)
    scored = [g for g in groups if first <= g <= last]
    print(
        "rows per scored month: "
        + ", ".join(f"{g}:{int((ROWS.group == g).sum())}" for g in scored),
        flush=True,
    )
    print(
        f"series {series}: {len(ROWS.y)} rows, {ROWS.base.shape[1]} base columns, "
        f"{len(groups)} months, scored {len(scored)}",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(fold, [(g, 0) for g in scored]))
    idx = np.concatenate([r["idx"] for r in results])
    arrays = {
        "time_end": ROWS.time_end[idx],
        "y": ROWS.y[idx],
        "group": ROWS.group[idx],
    }
    for model in [m for m in MODELS if not (no_oracle and m == "oracle")]:
        arrays[f"pred_{model}"] = np.concatenate([r["pred"][model] for r in results])
    for r in results:
        for model, wts in r["weights"].items():
            arrays[f"w_{model}_{r['held']}"] = wts
    meta = {
        "lambda": {str(r["held"]): r["lambda"] for r in results},
        "factor": {str(r["held"]): r["factor"] for r in results},
        "epochs": ROWS.epochs,
        "n_inside": ROWS.n_inside,
        "n_ring": ROWS.n_ring,
        "rows": len(ROWS.y),
    }
    out = k.DATA_DIR / "fits" / tag
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"series_{series}.npz"
    np.savez_compressed(out / f"series_{series}.tmp.npz", **arrays)  # ty: ignore[invalid-argument-type]
    (out / f"series_{series}.tmp.npz").rename(target)
    (out / f"series_{series}.json").write_text(json.dumps(meta, indent=2))
    return target


def selftest() -> None:
    """Plant a known positive weight map and check that `map` and `area` recover it."""
    rng = np.random.default_rng(0)
    series = 28
    rows = load_rows(series=series, start="2024-01-01")
    z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
    n_in = rows.n_inside
    true = np.zeros(n_in)
    true[:10] = 1.0
    true = 80.0 * true / true.sum()
    sis = z["sis_pixels"].astype(np.float64) * 1e-3
    synthetic = -(sis @ true) + rng.normal(0, 2.0, len(sis)) + 100.0
    print(f"planted map: sum {true.sum():.1f} MW per kW/m2 on 10 of {n_in} pixels", flush=True)
    out = run(series=series, start="2024-01-01", tag="selftest", workers=4, y_override=synthetic)
    d = np.load(out)
    for model in ("pixel", "area", "map", "map_year"):
        err = np.sqrt(np.mean((d[f"pred_{model}"] - d["y"]) ** 2))
        print(f"selftest RMSE {model}: {err:.3f} MW (noise sd 2.0)", flush=True)
    wy = d[f"w_map_year_{int(d['group'][0])}"]
    n_e = len(load_rows(series=series, start="2024-01-01").epochs)
    shared = wy[n_e * n_in :]
    print(
        f"selftest: map_year shared weights sum {shared.sum():.1f}, "
        f"per-year sums {[round(float(wy[e * n_in : (e + 1) * n_in].sum()), 1) for e in range(n_e)]}",
        flush=True,
    )
    key = f"w_map_{int(d['group'][0])}"
    w = d[key]
    corr = float(np.corrcoef(w, true)[0, 1])
    print(
        f"selftest: map weights correlation with the planted map {corr:.3f}; sum {w.sum():.1f}",
        flush=True,
    )


def main() -> None:
    """Parse the command line and run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "selftest"])
    parser.add_argument("--tag", default="main")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-oracle", action="store_true")
    parser.add_argument("--series", type=int, nargs="*", default=list(k.SERIES))
    args = parser.parse_args()
    if args.command == "selftest":
        selftest()
        return
    for series in args.series:
        run(
            series=series,
            start=args.start,
            tag=args.tag,
            workers=args.workers,
            no_oracle=args.no_oracle,
        )


if __name__ == "__main__":
    main()
