"""Experiment 762: the plan's perturbation checks (a) and (b) on synthetic arrays.

Check (a): corrupting every reading with a valid time after 05:30 UTC on an origin's day, and every
forecast issued after that origin, leaves the corrected forecasts of that origin unchanged.
Check (b): corrupting every reading and forecast with a valid time on or after a month's first
origin leaves every parameter fitted for that month unchanged.

Each check also has a power control: corrupting something the recipe does read must change the
result, so a check that passes because it looks at nothing is caught. `run_checks` returns the
four results; the scorer records them in `gates.json` and the unit tests assert them.
"""

from datetime import UTC, datetime
from typing import Any, Final

import e00761_core as base  # ty: ignore[unresolved-import]
import e00762_core as core
import numpy as np

DAYS: Final[int] = 40
FIRST_ORIGIN_US: Final[int] = int(datetime(2026, 1, 1, 12, tzinfo=UTC).timestamp()) * 1_000_000
GRID_START_US: Final[int] = FIRST_ORIGIN_US - 10 * core.DAY_US
N_GRID: Final[int] = (DAYS + 30) * 48
GARBAGE: Final[float] = 1e6
Data = dict[str, Any]


def synthetic(*, seed: int = 0) -> Data:
    """Return daily windows of two noisy quantile forecasts of one synthetic reading series."""
    generator = np.random.default_rng(seed)
    n_valid = (DAYS + 14) * 48
    valid_grid = FIRST_ORIGIN_US + np.arange(n_valid) * core.STEP_US
    hour = ((valid_grid // core.HOUR_US) % 24).astype(float)
    truth = 0.3 + 0.1 * np.sin(2 * np.pi * hour / 24) + 0.05 * generator.normal(size=n_valid)
    offset = np.arange(base.WINDOW) * core.STEP_US
    origin = np.repeat(FIRST_ORIGIN_US + np.arange(DAYS) * core.DAY_US, base.WINDOW)
    valid = origin + np.tile(offset, DAYS)
    index = (valid - FIRST_ORIGIN_US) // core.STEP_US
    y = truth[index]
    spread = np.linspace(-1.0, 1.0, 13)[None, :] * 0.05
    day_bias = np.repeat(generator.normal(0.0, 0.03, size=DAYS), base.WINDOW)
    qa = (y + day_bias + 0.02 * generator.normal(size=len(y)))[:, None] + spread
    qb = (y + 0.5 * day_bias + 0.03 * generator.normal(size=len(y)))[:, None] + spread
    return {
        "origin_us": origin, "valid_us": valid,
        "lead_h": core.lead_hours(origin_us=origin, valid_us=valid),
        "y": y, "qa": np.sort(qa, axis=1), "qb": np.sort(qb, axis=1),
    }  # fmt: skip


def _fit_all(*, data: Data, first_origin_us: int) -> np.ndarray:
    """Fit every walk-forward parameter for the month that starts at `first_origin_us`."""
    cutoff_us = first_origin_us - core.ORIGIN_TO_CUT_US
    history = data["origin_us"] < first_origin_us
    origin, valid, lead, y, qa, qb = (
        data[k][history] for k in ("origin_us", "valid_us", "lead_h", "y", "qa", "qb")
    )
    grid = np.full(N_GRID, np.nan)
    core.build_error_grid(
        grid=grid,
        grid_start_us=GRID_START_US,
        valid_us=valid,
        lead_h=lead,
        y=y,
        q50=qa[:, core.Q50],
    )
    unique, inverse = np.unique(origin, return_inverse=True)
    s = core.origin_shifts(grid=grid, grid_start_us=GRID_START_US, origin_us=unique)[inverse]
    w = core.fit_hat_weights(
        lead_h=lead, s=s, e=y - qa[:, core.Q50], valid_us=valid, cutoff_us=cutoff_us
    )
    blend_weights = core.fit_blend_weights(
        qa=qa, qb=qb, y=y, lead_h=lead, valid_us=valid, cutoff_us=cutoff_us
    )
    member = core.better_member(qa=qa, qb=qb, y=y, valid_us=valid, cutoff_us=cutoff_us)
    partner, has = core.partner_rows(origin_us=origin, valid_us=valid, q=qa)
    u = core.fit_u(
        q=qa, partner=partner, has=has, y=y, lead_h=lead, valid_us=valid, cutoff_us=cutoff_us
    )
    return np.concatenate([w, blend_weights, [member], u])


def _corrected_forecasts(
    *, data: Data, origin_index: int, w: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """Return the A1 and D1 forecasts of one origin from the data as given."""
    grid = np.full(N_GRID, np.nan)
    core.build_error_grid(
        grid=grid, grid_start_us=GRID_START_US, valid_us=data["valid_us"], lead_h=data["lead_h"],
        y=data["y"], q50=data["qa"][:, core.Q50],
    )  # fmt: skip
    origin = int(FIRST_ORIGIN_US + origin_index * core.DAY_US)
    s = core.origin_shifts(
        grid=grid, grid_start_us=GRID_START_US, origin_us=np.array([origin], dtype=np.int64)
    )[0]
    rows = data["origin_us"] == origin
    lead = data["lead_h"][rows]
    a1 = core.apply_shift(q=data["qa"][rows], lead_h=lead, s=np.full(rows.sum(), s), w=w)
    partner, has = core.partner_rows(
        origin_us=data["origin_us"], valid_us=data["valid_us"], q=data["qa"]
    )
    d1 = core.blend_previous(
        q=data["qa"], partner=partner, has=has, u_row=core.u_at(lead_h=data["lead_h"], u=u)
    )[rows]
    return np.concatenate([a1.ravel(), d1.ravel()])


def _garbage(*, data: Data, rows: np.ndarray, readings: np.ndarray) -> Data:
    """Return a copy with the forecasts of `rows` and the readings of `readings` corrupted."""
    out = {k: v.copy() for k, v in data.items()}
    generator = np.random.default_rng(1)
    for key in ("qa", "qb"):
        out[key][rows] = np.sort(generator.normal(GARBAGE, 1.0, size=(rows.sum(), 13)), axis=1)
    out["y"][readings] = GARBAGE
    return out


def check_a(*, data: Data) -> tuple[bool, bool]:
    """Run check (a); return whether it passes and whether its power control shows an effect."""
    index = 30
    origin = FIRST_ORIGIN_US + index * core.DAY_US
    cut = origin - core.ORIGIN_TO_CUT_US
    w = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    u = np.linspace(0.0, 0.5, core.N_LEAD_DAYS)
    clean = _corrected_forecasts(data=data, origin_index=index, w=w, u=u)
    later = data["origin_us"] > origin
    corrupted = _garbage(data=data, rows=later, readings=data["valid_us"] > cut)
    passes = bool(
        np.array_equal(clean, _corrected_forecasts(data=corrupted, origin_index=index, w=w, u=u))
    )
    earlier = _garbage(
        data=data, rows=data["origin_us"] == origin - core.DAY_US,
        readings=(data["valid_us"] <= cut) & (data["valid_us"] > cut - 3 * core.DAY_US),
    )  # fmt: skip
    power = not np.array_equal(
        clean, _corrected_forecasts(data=earlier, origin_index=index, w=w, u=u)
    )
    return passes, power


def check_b(*, data: Data) -> tuple[bool, bool]:
    """Run check (b); return whether it passes and whether its power control shows an effect."""
    first_origin = FIRST_ORIGIN_US + 30 * core.DAY_US
    cutoff = first_origin - core.ORIGIN_TO_CUT_US
    clean = _fit_all(data=data, first_origin_us=first_origin)
    after = data["valid_us"] >= cutoff
    corrupted = _garbage(data=data, rows=after, readings=after)
    passes = bool(np.array_equal(clean, _fit_all(data=corrupted, first_origin_us=first_origin)))
    before = (data["valid_us"] < cutoff) & (data["valid_us"] > cutoff - 10 * core.DAY_US)
    changed = _garbage(data=data, rows=before, readings=before)
    power = not np.array_equal(clean, _fit_all(data=changed, first_origin_us=first_origin))
    return passes, power


def run_checks() -> dict[str, bool]:
    """Run both checks and their power controls on synthetic windows."""
    data = synthetic()
    passes_a, power_a = check_a(data=data)
    passes_b, power_b = check_b(data=data)
    return {"a": passes_a, "a_power": power_a, "b": passes_b, "b_power": power_b}
