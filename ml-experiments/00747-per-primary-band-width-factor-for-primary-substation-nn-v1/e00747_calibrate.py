# ruff: noqa: E501, PLR0915, PLR0912
"""Experiment 747: one band-width factor per Primary for Primary substation neural net v1.

Usage (from the repository root, with `PYTHONPATH` holding the folders that experiment 704's
scorer imports; `run.sh` in this folder sets it):

    python e00747_calibrate.py            # the full run, written to the experiment's data folder
    python e00747_calibrate.py --smoke    # fits and scores origin month 2025-11 only, in-sample

Every arm scales the half-width of the seed-mean forecast about its median, q' = q50 + f (q - q50),
with one factor f per Primary (one for all Primaries in arm P), the same at every lead. The rows,
the truth, the baselines, and the per-row measures are those of experiment 704's scorer
(`e00704_score`), which this script imports. The decision rule is in the front matter of
`docs/ml-experiments/00747-*/result.md`.

- Arm U: the seed-mean forecast as production serves it.
- Arms K, C, P: for origin month m, f is fitted on the rows whose valid time is before 00:00 UTC on
  the first day of m (an expanding window from 2025-11), each row weighted so that every lead day
  carries equal weight per Primary. K minimises CRPS, C is the smallest f whose q05-to-q95
  coverage is at least 90%, P minimises CRPS pooled over the Primaries.
- Arm CF: arm C's rule fitted once on the valid times before 2026-03-01 and applied to origin
  months 2026-03 to 2026-06.

The smoke mode treats origin month 2025-11 as both the fitting window and the scored month, so it
never reads the truth of a scored month, and writes to `.claude/scratch/e00747/`.
"""

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00668_score_lib as lib  # ty: ignore[unresolved-import]
import e00704_score as s704  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.experiment_store import write_predictions
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_ID: Final = 747
NAME: Final = "00747-per-primary-band-width-factor-for-primary-substation-nn-v1"
ROW_SET_ID: Final = "backtest_year_2025_11_to_2026_10_daily_12utc"
PARENT_MONTHS: Final = (
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
)
"""Origin months of experiment 677's arm `k1_5w_sp1` that have valid times before the holdout."""
SCORED_MONTHS: Final = PARENT_MONTHS[1:]
SERVED_MONTHS: Final = ("2025-11", "2026-02", "2026-04", "2026-06")
"""Origin months of experiment 704's arm `drop` before the holdout (its 2026-10 file is not read)."""
SERVED_SCORED: Final = ("2026-02", "2026-04", "2026-06")
FIXED_CUTOFF_MONTH: Final = "2026-03"
"""Arm CF is fitted on valid times before the first day of this month and never refitted."""
CF_MONTHS: Final = ("2026-03", "2026-04", "2026-05", "2026-06")
GRID: Final[np.ndarray] = np.round(np.arange(0.80, 2.0 + 1e-9, 0.005), 3)
COARSE_STEP: Final = 10
"""Grid points between the coarse evaluations of the convex CRPS curve (0.05 in f)."""
TARGET_COVERAGE: Final = 0.90
MIN_FIT_ROWS: Final = 2000
LEAD_DAYS: Final = 14
BLOCK_DAYS: Final = 14
N_RESAMPLES: Final = 20_000
LEVEL: Final = 100.0 - 5.0 / 3.0
"""Two-sided level of each gating interval, in percent (Bonferroni over C1, C2, and C4)."""
MARGIN: Final = 0.03
"""Non-inferiority margin on CRPS, in points of capacity."""
RANDOM_SEED: Final = 747
ARMS: Final = ("U", "K", "C", "P", "CF")
BANDS: Final = {"50%": (3, 7, 0.50), "80%": (2, 8, 0.80), "90%": (1, 9, 0.90), "98%": (0, 10, 0.98)}
"""Central band name to (lower column index, upper column index, nominal coverage)."""
LEAD_BOUNDARY_MINUTES: Final = (1410, 4290, 10050)
"""Knot leads (23.5, 71.5, and 167.5 hours) where experiment 683's lead bands changed."""
THREE_HOURLY_UNTIL_MINUTES: Final = 144 * 60
STENCIL_HALF_WIDTH_MINUTES: Final = 90
STEP_FLOOR: Final = 0.1
"""The visibility floor of experiment 745's step gate, in points of capacity."""


# ----------------------------------------------------------------------------- fitting


def lead_day(*, lead_h: np.ndarray) -> np.ndarray:
    """Return the lead day (0 to 13) of each row."""
    return np.clip((lead_h // 24).astype(np.int64), 0, LEAD_DAYS - 1)


def lead_weights(*, primary: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Return weights giving every lead day equal weight within each Primary.

    Each Primary's weights sum to its row count, so a pooled fit still weights the Primaries by
    their rows, as the pooled score does.
    """
    w = np.zeros(len(primary), np.float64)
    for p in np.unique(primary):
        own = primary == p
        days = day[own]
        counts = np.bincount(days, minlength=LEAD_DAYS).astype(np.float64)
        raw = 1.0 / counts[days]
        w[own] = raw * own.sum() / raw.sum()
    return w


def weighted_crps(
    *, y: np.ndarray, q50: np.ndarray, half: np.ndarray, w: np.ndarray, f: float
) -> float:
    """Return the weighted mean CRPS (twice the mean pinball loss) of the scaled forecast."""
    q = q50[:, None] + f * half
    return float(np.average(2.0 * lib.pinball(y=y, q=q).mean(axis=1), weights=w))


def weighted_coverage(
    *, y: np.ndarray, q50: np.ndarray, half: np.ndarray, w: np.ndarray, f: float
) -> float:
    """Return the weighted q05-to-q95 coverage of the scaled forecast."""
    lo = q50 + f * half[:, 1]
    hi = q50 + f * half[:, 9]
    return float(np.average((y >= lo) & (y <= hi), weights=w))


def argmin_crps(*, y: np.ndarray, q50: np.ndarray, half: np.ndarray, w: np.ndarray) -> float:
    """Return the grid factor with the lowest weighted CRPS.

    The CRPS of q50 + f (q - q50) is convex in f (a sum of pinball losses, each convex in f), so a
    coarse pass every 0.05 brackets the minimum and a fine pass every 0.005 inside the bracket
    finds the grid minimum.
    """
    coarse = np.arange(0, len(GRID), COARSE_STEP)
    values = [weighted_crps(y=y, q50=q50, half=half, w=w, f=GRID[i]) for i in coarse]
    best = int(coarse[int(np.argmin(values))])
    fine = np.arange(max(0, best - COARSE_STEP), min(len(GRID), best + COARSE_STEP + 1))
    values = [weighted_crps(y=y, q50=q50, half=half, w=w, f=GRID[i]) for i in fine]
    return float(GRID[int(fine[int(np.argmin(values))])])


def coverage_factor(
    *, y: np.ndarray, q50: np.ndarray, half: np.ndarray, w: np.ndarray
) -> tuple[float, bool]:
    """Return the smallest grid factor whose weighted q05-to-q95 coverage is at least 90%.

    The coverage does not fall as f grows, because q05 <= q50 <= q95 within every sorted row, so a
    bisection over the grid finds the smallest factor. Returns the factor and whether the grid's cap
    of 2.00 bound.
    """
    if weighted_coverage(y=y, q50=q50, half=half, w=w, f=GRID[-1]) < TARGET_COVERAGE:
        return float(GRID[-1]), True
    lo, hi = 0, len(GRID) - 1
    if weighted_coverage(y=y, q50=q50, half=half, w=w, f=GRID[0]) >= TARGET_COVERAGE:
        return float(GRID[0]), False
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if weighted_coverage(y=y, q50=q50, half=half, w=w, f=GRID[mid]) >= TARGET_COVERAGE:
            hi = mid
        else:
            lo = mid
    return float(GRID[hi]), False


@dataclass(frozen=True)
class Source:
    """One source's scored rows: the truth and the seed-mean quantiles in points of capacity."""

    name: str
    rows: s704.Rows
    q: np.ndarray
    ok: np.ndarray
    frame: pl.DataFrame
    """The source's seed-mean contract rows in MW, in the rows' order."""


def fit_factors(
    *, src: Source, cutoff: datetime, labels: list[str]
) -> tuple[dict[str, dict[str, float]], list[dict]]:
    """Fit the K, C, and P factors on the rows whose valid time is before `cutoff`.

    Args:
        src: The forecasts and truth the factors are fitted on.
        cutoff: Rows whose valid time is at or after this instant are left out of the fit.
        labels: The Primary labels, in the order that sets each Primary's weight index.

    Returns:
        The factors per arm and Primary label, and one diagnostic record per Primary.
    """
    rows = src.rows
    cut = lib.grid_index(times=pl.Series([cutoff]))[0]
    window = src.ok & (rows.vidx < cut)
    lab = rows.label.astype(str)
    q50_all = src.q[:, 5]
    half_all = src.q - q50_all[:, None]
    w_all = np.zeros(len(window))
    primary_index = np.array([labels.index(x) for x in lab])
    w_all[window] = lead_weights(
        primary=primary_index[window], day=lead_day(lead_h=rows.lead_h[window])
    )
    pooled = argmin_crps(
        y=rows.y[window], q50=q50_all[window], half=half_all[window], w=w_all[window]
    )
    out: dict[str, dict[str, float]] = {"K": {}, "C": {}, "P": {}}
    records = []
    for label in labels:
        own = window & (lab == label)
        n = int(own.sum())
        if n < MIN_FIT_ROWS:
            k = c = pooled
            capped = False
            fallback = True
        else:
            y, q50, half, w = rows.y[own], q50_all[own], half_all[own], w_all[own]
            k = argmin_crps(y=y, q50=q50, half=half, w=w)
            c, capped = coverage_factor(y=y, q50=q50, half=half, w=w)
            fallback = False
        out["K"][label], out["C"][label], out["P"][label] = k, c, pooled
        records.append(
            {
                "label": label,
                "fit_rows": n,
                "f_K": k,
                "f_C": c,
                "f_P": pooled,
                "C_capped": capped,
                "fallback_to_P": fallback,
            }
        )
    return out, records


def month_start(month: str) -> datetime:
    """Return 00:00 UTC on the first day of `month` (YYYY-MM)."""
    return datetime(int(month[:4]), int(month[5:]), 1, tzinfo=UTC)


def apply_factors(
    *, src: Source, factors: dict[str, dict[str, dict[str, float]]], arm: str
) -> np.ndarray:
    """Return the arm's quantiles: each row scaled by its Primary's factor for its origin month.

    `factors` maps origin month to arm to label to factor. Rows of a month without factors are NaN.
    """
    f = np.full(len(src.q), np.nan)
    lab = src.rows.label.astype(str)
    for month, per_arm in factors.items():
        in_month = src.rows.month == month
        for label, value in per_arm[arm].items():
            f[in_month & (lab == label)] = value
    q50 = src.q[:, 5]
    return q50[:, None] + f[:, None] * (src.q - q50[:, None])


# ----------------------------------------------------------------------------- scoring


def measures(*, y: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
    """Return experiment 704's per-row measures plus the coverage of each central band."""
    out = s704.row_metrics(y=y, q=q)
    for name, (lo, hi, _) in BANDS.items():
        out[f"cov_{name}"] = ((y >= q[:, lo]) & (y <= q[:, hi])).astype(np.float32) * 100.0
    return out


def block_ids(*, oidx: np.ndarray) -> np.ndarray:
    """Return each row's block: non-overlapping 14-day blocks of origin days from the first."""
    day = oidx // s704.DAY
    return (day - day.min()) // BLOCK_DAYS


def block_interval(
    *, values: np.ndarray, blocks: np.ndarray, level: float = LEVEL, seed: int = RANDOM_SEED
) -> tuple[float, float, float]:
    """Return the mean of `values` and its block-bootstrap interval at `level` (two-sided).

    Whole blocks are drawn with replacement, as many as there are blocks; the last partial block is
    kept as a block.
    """
    ids, inverse = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inverse, weights=values.astype(np.float64), minlength=len(ids))
    counts = np.bincount(inverse, minlength=len(ids)).astype(np.float64)
    gen = np.random.default_rng(seed)
    draws = gen.integers(0, len(ids), size=(N_RESAMPLES, len(ids)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (100.0 - level) / 2.0
    return (
        float(values.mean()),
        float(np.percentile(means, tail)),
        float(np.percentile(means, 100.0 - tail)),
    )


def month_interval(*, values: np.ndarray, months: np.ndarray) -> tuple[float, float]:
    """Return the month-resampled interval of experiment 704 (one seed), as a sensitivity."""
    names = sorted(set(months.tolist()))
    sums = np.array([[values[months == m].sum() for m in names]], dtype=np.float64)
    counts = np.array([float((months == m).sum()) for m in names])
    return s704.month_bootstrap(sums=sums, counts=counts, level=LEVEL)


# ----------------------------------------------------------------------------- steps


def step_statistic(
    *, x: np.ndarray, vidx: np.ndarray, start: np.ndarray, length: np.ndarray
) -> np.ndarray:
    """Return experiment 745's step statistic S at each knot of the trajectories.

    `x` holds trajectories one after another, each starting at `start` with `length` half-hours and
    sorted by `vidx`. The knot at position k lies between half-hours k and k + 1 (the half-hour
    ending at the knot and the one ending 30 minutes later); S is NaN where k - 1 or k + 2 falls
    outside the trajectory or the four half-hours from k - 1 to k + 2 are not consecutive. With D_L
    = x(k+1) - (2 x(k) - x(k-1)) and D_R = x(k) - (2 x(k+1) - x(k+2)), S = min(|D_L|, |D_R|) where
    the two have opposite signs and 0 otherwise.
    """
    s = np.full(len(x), np.nan)
    for a, n in zip(start, length, strict=True):
        if n < 4:
            continue
        v = x[a : a + n]
        t = vidx[a : a + n]
        left = v[2:-1] - (2 * v[1:-2] - v[:-3])
        right = v[1:-2] - (2 * v[2:-1] - v[3:])
        stat = np.where(left * right < 0, np.minimum(np.abs(left), np.abs(right)), 0.0)
        stat[~np.isfinite(left * right)] = np.nan
        stat[(t[3:] - t[:-3]) != 3] = np.nan
        s[a + 1 : a + n - 2] = stat
    return s


def step_selftest() -> None:
    """Check the knot indexing of `step_statistic` on experiment 745's known answers."""
    t = np.arange(30, dtype=np.int64)
    one = (np.array([0]), np.array([30]))
    step = np.where(t > 12, 1.0, 0.0)
    s = step_statistic(x=step, vidx=t, start=one[0], length=one[1])
    assert s[12] == 1.0, s
    assert np.nansum(np.delete(s, 12)) == 0.0, s
    corner = np.where(t > 12, (t - 12).astype(float), 0.0)
    s = step_statistic(x=corner, vidx=t, start=one[0], length=one[1])
    assert np.nansum(s) == 0.0, s
    line = 0.5 * t.astype(float)
    assert np.nansum(step_statistic(x=line, vidx=t, start=one[0], length=one[1])) == 0.0
    parabola = (t.astype(float) - 10.0) ** 2
    assert np.nansum(step_statistic(x=parabola, vidx=t, start=one[0], length=one[1])) == 0.0
    gap = t.copy()
    gap[15:] += 1
    s = step_statistic(x=step, vidx=gap, start=one[0], length=one[1])
    assert np.isnan(s[13:16]).all(), s  # knots whose stencil spans the gap after 14
    assert s[12] == 1.0, s
    print("step statistic self-test passed")


def step_table(*, src: Source, arms: dict[str, np.ndarray], keep: np.ndarray) -> pl.DataFrame:
    """Return, per arm and band, the step excess at window edges and at the lead boundaries.

    A trajectory is one Primary and origin. A knot is used where its four half-hours are present and
    consecutive, and only knots inside `keep` are averaged. The rows need no truth. The edge excess
    is the mean S at the weather-window edges minus the mean S at the control clock times, per
    regime (3-hourly up to 144 hours after the 00Z run, 6-hourly after, knots whose stencil
    straddles 144 hours left out). The lead-boundary excess is the mean S at a knot lead of 23.5,
    71.5, or 167.5 hours minus the mean S at the same clock time one day before and one day after.
    """
    rows = src.rows
    order = np.lexsort((rows.vidx, rows.oidx, rows.row))
    traj = rows.row[order] * 10**7 + rows.oidx[order]
    change = np.flatnonzero(np.diff(traj) != 0) + 1
    start = np.concatenate([[0], change])
    length = np.diff(np.concatenate([start, [len(order)]]))
    v = rows.vidx[order]
    nwp = (rows.oidx[order] // s704.DAY) * s704.DAY
    lead_nwp_min = (v - nwp) * 30
    lead_fcst_min = (v - rows.oidx[order]) * 30
    minute = (v % s704.DAY) * 30
    regime = np.where(
        lead_nwp_min + STENCIL_HALF_WIDTH_MINUTES <= THREE_HOURLY_UNTIL_MINUTES,
        180,
        np.where(lead_nwp_min - STENCIL_HALF_WIDTH_MINUTES >= THREE_HOURLY_UNTIL_MINUTES, 360, 0),
    )
    in_use = keep[order]
    records = []
    for arm, q in arms.items():
        for band, col in (("q05", 1), ("q50", 5), ("q95", 9)):
            x = q[order, col]
            s = step_statistic(x=x, vidx=v, start=start, length=length)
            ok = in_use & np.isfinite(s)
            for step in (180, 360):
                sel = ok & (regime == step)
                phase = minute % step
                edge = sel & (phase == 0)
                control = sel & (phase != 0) & (phase != step // 2)
                records.append(
                    {
                        "arm": arm,
                        "band": band,
                        "kind": f"window edge, {step // 60}-hourly",
                        "knots": int(edge.sum()),
                        "excess": float(s[edge].mean() - s[control].mean()),
                    }
                )
            for boundary in LEAD_BOUNDARY_MINUTES:
                at = ok & (lead_fcst_min == boundary)
                near = ok & np.isin(lead_fcst_min, [boundary - 1440, boundary + 1440])
                records.append(
                    {
                        "arm": arm,
                        "band": band,
                        "kind": f"lead {boundary / 60:.1f} h",
                        "knots": int(at.sum()),
                        "excess": float(s[at].mean() - s[near].mean()),
                    }
                )
    return pl.DataFrame(records)


# ----------------------------------------------------------------------------- loading


def load_source(*, arm: str, months: list[str]) -> Source:
    """Return one source's seed-mean contract rows, truth, and quantiles in points of capacity."""
    spec = s704.spec_of(key="704")
    frames = s704.load_arm(spec=spec, arm=arm, months=months)
    mean = frames["mean"]
    rows, _ = s704.build_rows(frame=mean, cut_short_history=True)
    q = mean.select(s704.x667.QCOLS).to_numpy().astype(np.float64) * rows.scale[:, None]
    ok = np.isfinite(rows.y) & np.isfinite(q).all(axis=1)
    assert np.all(np.diff(q, axis=1) >= 0), "quantiles are not sorted within a row"
    return Source(name=arm, rows=rows, q=q, ok=ok, frame=mean)


def subset(*, src: Source, keep: np.ndarray) -> Source:
    """Return the rows of `src` in `keep`."""
    r = src.rows
    rows = s704.Rows(
        keys=r.keys.filter(pl.Series(keep)),
        ids=r.ids,
        row=r.row[keep],
        vidx=r.vidx[keep],
        oidx=r.oidx[keep],
        lead_h=r.lead_h[keep],
        y=r.y[keep],
        scale=r.scale[keep],
        month=r.month[keep],
        label=r.label[keep],
    )
    return Source(
        name=src.name,
        rows=rows,
        q=src.q[keep],
        ok=src.ok[keep],
        frame=src.frame.filter(pl.Series(keep)),
    )


# ----------------------------------------------------------------------------- main


def summarise(
    *, scored: dict[str, dict[str, np.ndarray]], mask: np.ndarray, scope: dict[str, str]
) -> list[dict]:
    """Return the mean of every measure of every system on `mask`, labelled by `scope`."""
    out = []
    for system, per in scored.items():
        for metric, values in per.items():
            v = values[mask]
            out.append(
                {
                    **scope,
                    "system": system,
                    "metric": metric,
                    "rows": int(v.size),
                    "value": float(v.mean()) if v.size and np.isfinite(v).all() else float("nan"),
                }
            )
    return out


def contrast_records(
    *,
    scored: dict[str, dict[str, np.ndarray]],
    pairs: list[tuple[str, str, str]],
    mask_of: dict[str, np.ndarray],
    src: Source,
    metrics: tuple[str, ...],
) -> list[dict]:
    """Return the block and month intervals of each planned contrast, at the gating level."""
    out = []
    for name, a, b in pairs:
        mask = mask_of[name]
        blocks = block_ids(oidx=src.rows.oidx[mask])
        for metric in metrics:
            d = (scored[a][metric] - scored[b][metric])[mask].astype(np.float64)
            mean, lo, hi = block_interval(values=d, blocks=blocks)
            mlo, mhi = month_interval(values=d, months=src.rows.month[mask])
            out.append(
                {
                    "contrast": name,
                    "arm": a,
                    "reference": b,
                    "metric": metric,
                    "rows": int(mask.sum()),
                    "blocks": len(np.unique(blocks)),
                    "mean": mean,
                    "lo": lo,
                    "hi": hi,
                    "half_width": (hi - lo) / 2.0,
                    "month_lo": mlo,
                    "month_hi": mhi,
                }
            )
    return out


def main() -> None:
    """Fit the factors, score every arm, and write the private tables and prediction sets."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-protocol", action="store_true", help="skip cold nights and cost")
    args = parser.parse_args()
    if args.smoke:
        out_dir = Path(".claude/scratch/e00747")
        parent_months = ["2025-11"]
        served_months = ["2025-11"]
        scored_months = ["2025-11"]
        served_scored = ["2025-11"]
    else:
        out_dir = ML_EXPERIMENTS_DATA_DIR / NAME / "score"
        parent_months = list(PARENT_MONTHS)
        served_months = list(SERVED_MONTHS)
        scored_months = list(SCORED_MONTHS)
        served_scored = list(SERVED_SCORED)
    if not args.smoke and out_dir.exists() and any(out_dir.iterdir()):
        msg = f"{out_dir} is not empty; a re-run must not overwrite published tables"
        raise FileExistsError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)

    step_selftest()
    parent = load_source(arm="control", months=parent_months)
    served = load_source(arm="drop", months=served_months)
    labels = sorted(set(parent.rows.label.astype(str)))
    assert len(labels) == 16, labels
    print(f"parent rows {len(parent.ok):,}, finite truth and forecast {int(parent.ok.sum()):,}")
    print(f"served rows {len(served.ok):,}, finite truth and forecast {int(served.ok.sum()):,}")
    dropped = (
        pl.DataFrame({"month": parent.rows.month, "no_truth": ~np.isfinite(parent.rows.y)})
        .group_by("month")
        .agg(rows=pl.len(), no_truth=pl.col("no_truth").sum())
        .sort("month")
    )
    dropped.write_csv(out_dir / "rows_without_truth.csv")
    print("rows without a cleaned truth (flagged, missing, or cut), per origin month:")
    print(dropped)

    # ---- fit the walk-forward factors on the parent, per scored month
    factors: dict[str, dict[str, dict[str, float]]] = {}
    diag: list[dict] = []
    for month in scored_months:
        cutoff = month_start("2025-12") if args.smoke else month_start(month)
        per, records = fit_factors(src=parent, cutoff=cutoff, labels=labels)
        factors[month] = per
        diag.extend({"origin_month": month, "source": "parent", **r} for r in records)
    cf_cutoff = month_start("2025-12") if args.smoke else month_start(FIXED_CUTOFF_MONTH)
    cf, records = fit_factors(src=parent, cutoff=cf_cutoff, labels=labels)
    diag.extend({"origin_month": "CF", "source": "parent", **r} for r in records)
    cf_months = scored_months if args.smoke else list(CF_MONTHS)
    for month in scored_months:
        factors[month]["CF"] = cf["C"] if month in cf_months else dict.fromkeys(labels, np.nan)
    # ---- factors that the served arm's own earlier months give (descriptive)
    for month in served_scored:
        cutoff = month_start("2025-12") if args.smoke else month_start(month)
        _, records = fit_factors(src=served, cutoff=cutoff, labels=labels)
        diag.extend({"origin_month": month, "source": "served", **r} for r in records)
    # ---- the factors recommended for the bundle: every parent row before the holdout
    _, records = fit_factors(src=parent, cutoff=s704.HOLDOUT, labels=labels)
    diag.extend({"origin_month": "production", "source": "parent", **r} for r in records)
    factor_table = pl.DataFrame(diag)
    factor_table.write_csv(out_dir / "factors.csv")

    # ---- score the parent on the scored months
    in_scored = np.isin(parent.rows.month, scored_months) & parent.ok
    sub = subset(src=parent, keep=in_scored)
    q_arms = {"U": sub.q}
    for arm in ("K", "C", "P", "CF"):
        q_arms[arm] = apply_factors(src=sub, factors=factors, arm=arm)
    rows_grid, grid = s704.build_rows(frame=sub.frame, cut_short_history=True)
    assert rows_grid.ids == sub.rows.ids
    assert np.array_equal(rows_grid.row, sub.rows.row)
    assert np.array_equal(np.nan_to_num(rows_grid.y), np.nan_to_num(sub.rows.y))
    base = s704.baseline_q(rows=rows_grid, grid=grid)
    scored = {arm: measures(y=sub.rows.y, q=q) for arm, q in q_arms.items() if arm != "CF"}
    cf_mask = np.isin(sub.rows.month, cf_months)
    scored["CF"] = {
        k: np.where(cf_mask, v, np.nan)
        for k, v in measures(
            y=sub.rows.y, q=np.where(cf_mask[:, None], q_arms["CF"], q_arms["U"])
        ).items()
    }
    """Arm CF exists only in origin months 2026-03 to 2026-06; its other rows are NaN."""
    base_ok = np.isfinite(base["heuristic"]).all(axis=1) & np.isfinite(base["climatology"]).all(
        axis=1
    )
    for name, q in base.items():
        scored[name] = measures(y=sub.rows.y, q=np.where(base_ok[:, None], q, 0.0))
    print(f"scored parent rows {len(sub.ok):,}; with both baselines {int(base_ok.sum()):,}")
    every = base_ok

    site = s704.site_map()
    lab = sub.rows.label.astype(str)
    group_of = dict(zip(site["label"].to_list(), site["group"].to_list(), strict=True))
    groups = np.array([group_of[x] for x in lab], dtype=object)
    band = np.select(
        [(lo <= sub.rows.lead_h) & (sub.rows.lead_h < hi) for lo, hi in lib.LEAD_BANDS.values()],
        list(lib.LEAD_BANDS),
        default="days 10 to 14",
    )
    day = lead_day(lead_h=sub.rows.lead_h)
    events = s704.events_all(site=site)
    scen = s704.scenario_masks(rows=sub.rows, events=events)
    scopes: list[tuple[dict[str, str], np.ndarray]] = [
        ({"scope_kind": "all", "scope": "all"}, every)
    ]
    scopes += [
        ({"scope_kind": "month", "scope": m}, every & (sub.rows.month == m)) for m in scored_months
    ]
    scopes += [({"scope_kind": "primary", "scope": x}, every & (lab == x)) for x in labels]
    scopes += [
        ({"scope_kind": "group", "scope": g}, every & (groups == g)) for g in sorted(set(groups))
    ]
    scopes += [
        ({"scope_kind": "lead band", "scope": b}, every & (band == b)) for b in lib.LEAD_BANDS
    ]
    scopes += [
        ({"scope_kind": "lead day", "scope": f"{d:02d}"}, every & (day == d))
        for d in range(LEAD_DAYS)
    ]
    scopes += [({"scope_kind": "scenario", "scope": k}, every & v) for k, v in scen.items()]
    scopes += [({"scope_kind": "cf months", "scope": "2026-03 to 2026-06"}, every & cf_mask)]
    if not args.no_protocol:
        cold = s704.cold_night_mask(rows=sub.rows)
        scopes += [({"scope_kind": "night", "scope": "cold winter nights"}, every & cold)]
    records = []
    for scope, mask in scopes:
        records.extend(summarise(scored=scored, mask=mask, scope=scope))
    table = pl.DataFrame(records)
    table.write_csv(out_dir / "scores_long.csv")

    # ---- planned contrasts
    mask_of = {"C1": every, "C2": every, "C3": every, "C4": every & cf_mask}
    pairs = [("C1", "C", "U"), ("C2", "K", "U"), ("C3", "K", "P"), ("C4", "CF", "U")]
    contrasts = contrast_records(
        scored=scored,
        pairs=pairs,
        mask_of=mask_of,
        src=sub,
        metrics=("crps", "mae", "cov_90%", "cov_50%", "cov_80%", "cov_98%"),
    )
    # per-Primary q05-to-q95 coverage of arms U and C with block intervals
    per_primary = []
    blocks = block_ids(oidx=sub.rows.oidx)
    for x in labels:
        m = every & (lab == x)
        for arm in ("U", "C", "K"):
            mean, lo, hi = block_interval(values=scored[arm]["cov_90%"][m], blocks=blocks[m])
            per_primary.append({"label": x, "arm": arm, "cov_90": mean, "lo": lo, "hi": hi})
    pl.DataFrame(per_primary).write_csv(out_dir / "per_primary_coverage.csv")
    pl.DataFrame(contrasts).write_csv(out_dir / "contrasts.csv")

    # ---- steps
    # Steps are measured on every scored-month row with a finite forecast, truth or not.
    finite = np.isfinite(parent.q).all(axis=1)
    steps_src = subset(src=parent, keep=np.isin(parent.rows.month, scored_months) & finite)
    steps_cf = np.isin(steps_src.rows.month, cf_months)
    steps_q = {"U": steps_src.q} | {
        arm: apply_factors(src=steps_src, factors=factors, arm=arm) for arm in ("K", "C", "P")
    }
    steps_q["CF"] = np.where(
        steps_cf[:, None], apply_factors(src=steps_src, factors=factors, arm="CF"), np.nan
    )
    steps = step_table(src=steps_src, arms=steps_q, keep=np.ones(len(steps_src.ok), bool))
    steps.write_csv(out_dir / "steps.csv")

    # ---- the served arm (transfer gate)
    in_served = np.isin(served.rows.month, served_scored) & served.ok
    ssub = subset(src=served, keep=in_served)
    served_q = {"U": ssub.q} | {
        arm: apply_factors(src=ssub, factors={m: factors[m] for m in served_scored}, arm=arm)
        for arm in ("K", "C", "P")
    }
    served_scored_measures = {arm: measures(y=ssub.rows.y, q=q) for arm, q in served_q.items()}
    srecords = summarise(
        scored=served_scored_measures,
        mask=np.ones(len(ssub.ok), bool),
        scope={"scope_kind": "all", "scope": "all"},
    )
    for m in served_scored:
        srecords += summarise(
            scored=served_scored_measures,
            mask=ssub.rows.month == m,
            scope={"scope_kind": "month", "scope": m},
        )
    pl.DataFrame(srecords).write_csv(out_dir / "served_scores_long.csv")
    served_contrasts = contrast_records(
        scored=served_scored_measures,
        pairs=[("T-C", "C", "U"), ("T-K", "K", "U")],
        mask_of={"T-C": np.ones(len(ssub.ok), bool), "T-K": np.ones(len(ssub.ok), bool)},
        src=ssub,
        metrics=("crps", "cov_90%"),
    )
    pl.DataFrame(served_contrasts).write_csv(out_dir / "served_contrasts.csv")

    # ---- curtailment cost (six signed-MW Primaries), as experiment 704 measures it
    if not args.no_protocol:
        mw = {
            arm: sub.frame.with_columns(
                [
                    pl.Series(c, (q[:, i] / sub.rows.scale).astype(np.float32))
                    for i, c in enumerate(s704.x667.QCOLS)
                ]
            )
            for arm, q in q_arms.items()
            if arm != "CF"
        }
        """Arm CF is left out of the cost, which `curtailment_costs` sums over all scored months."""
        cost = s704.curtailment_costs(
            spec=s704.spec_of(key="704"), frames=mw, rows=sub.rows, ok=every
        )
        cost.write_csv(out_dir / "curtailment_cost.csv")
        print(cost)

    # ---- prediction sets (MW), one per arm, with the truth and the lead
    data_dir = ML_EXPERIMENTS_DATA_DIR
    if args.smoke:
        data_dir = out_dir / "data"
        (data_dir / "00747-smoke").mkdir(parents=True, exist_ok=True)
    for arm, q in q_arms.items():
        keep = cf_mask if arm == "CF" else np.ones(len(sub.ok), bool)
        frame = sub.frame.filter(pl.Series(keep)).with_columns(
            [
                pl.Series(c, (q[keep, i] / sub.rows.scale[keep]).astype(np.float32))
                for i, c in enumerate(s704.x667.QCOLS)
            ]
            + [
                pl.Series("actual", (sub.rows.y[keep] / sub.rows.scale[keep]).astype(np.float32)),
                pl.Series("lead_hours", sub.rows.lead_h[keep].astype(np.float32)),
            ]
        )
        write_predictions(
            experiment_id=EXPERIMENT_ID,
            name=f"parent-{arm.lower()}",
            frame=frame,
            kind="quantiles",
            row_set_id=ROW_SET_ID,
            data_dir=data_dir,
        )
    for arm, q in served_q.items():
        frame = ssub.frame.with_columns(
            [
                pl.Series(c, (q[:, i] / ssub.rows.scale).astype(np.float32))
                for i, c in enumerate(s704.x667.QCOLS)
            ]
            + [
                pl.Series("actual", (ssub.rows.y / ssub.rows.scale).astype(np.float32)),
                pl.Series("lead_hours", ssub.rows.lead_h.astype(np.float32)),
            ]
        )
        write_predictions(
            experiment_id=EXPERIMENT_ID,
            name=f"served-{arm.lower()}",
            frame=frame,
            kind="quantiles",
            row_set_id=ROW_SET_ID,
            data_dir=data_dir,
        )
    (out_dir / "run.json").write_text(
        json.dumps(
            {"smoke": args.smoke, "scored_months": scored_months, "served_scored": served_scored},
            indent=2,
        )
    )
    print("written to", out_dir)


if __name__ == "__main__":
    main()
