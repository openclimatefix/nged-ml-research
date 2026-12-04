# ruff: noqa: E501, PLR0915
"""Experiment 753: print the "Checks" readouts of the ml-experiment skill and the plan's checks (CPU).

Reads the forecasts of all 10 seeds of the control and arms X and S, the cleaned truth, the solar
grid, PV_Live's load factor, the summary files of the ensemble-mean short-wave input, and the
fitted clip levels, the way `e00753_score.py` does. Writes `<top root>/scores/checks.json` and
`<top root>/logs/checks.txt`. Errors are in points of effective capacity (percent of capacity) and
in MW; "reading minus median" is the sign of the error in check 1 and 6.

1. **The top decile of PV_Live's load factor.** Rows of the selection months whose valid time is
   daylight (`GHI_cs` of at least 20 W/m2) and whose PV_Live load factor at that valid time is in
   its top decile of the unique daylight valid times of the series. For each model, the mean of
   reading minus median (MW and points), the MAE of the median, and the CRPS, and each arm minus
   the control with a month-block 95% interval. A larger error in size than the control's means the
   unclipped target pulled the solar response too far.
2. **The fitted clip level `k_g` of arm S**, per grid supply point and stage, from `kg-log`.
3. **Smoothness.** The mean absolute second difference of the median over consecutive half-hours
   (leads up to 144 hours, daylight half-hours) in points of capacity, per series and model beside
   the same statistic of the readings, and the share of origins whose median has a step above 2
   points between neighbouring daylight half-hours.
4. **The median minus the mean forecast**, averaged over rows, per series and model: the stored
   `mean` column of the 10 seeds averaged, and the trapezoid approximation of the sorted average's
   quantile function.
5. **The window-edge step statistic** (experiment 742's), per series and model beside the readings'.
6. **The origin-known error slope.** The OLS slope of reading minus median (MW) on the ensemble-mean
   `mean_shortwave` anomaly of the run issued at the origin (minus its mean by calendar month and
   half-hour), at valid times from 09:00 to 15:30 UTC, primary rows, selection months, with a
   month-block 95% interval. Research plan v2 quotes -0.085 MW per W/m2 at Bicker Fen from a
   diagnostic whose source this experiment could not find; the control's own value is printed first.
7. **The error of the median beside each CRPS contrast** (audit trigger 3): the MAE of the median of
   each arm minus the control on primary selection rows, with a month-block 95% interval (data
   variance only), and whether its sign agrees with the CRPS contrast's.

In smoke mode (`E753_SMOKE=1`) the readouts run once on the validation forecasts of fold 2026-03,
seeds 0 and 9, and the baselines are left out; every number is smoke-only.

Usage: python e00753_checks.py [--resamples 20000]
"""

import argparse
import json
import resource
import time
from datetime import UTC, datetime
from typing import Any, Final

import e00753_columns as columns
import e00753_common as mine
import e00753_report as report
import e00753_score as score
import numpy as np
import polars as pl

LEVELS: Final[np.ndarray] = np.array(mine.DELIVERY_LEVELS)
MEDIAN_INDEX: Final[int] = mine.DELIVERY_COLUMNS.index("q50")
SMOOTH_MAX_LEAD_HOURS: Final[float] = 144.0
STEP_POINTS: Final[float] = 2.0
SCOPE_NAMES: Final[tuple[str, ...]] = ("selection", "all")
MODEL_NAMES: Final[tuple[str, ...]] = ("C", "X", "S")
PRIMARY_OF_SERIES: Final[dict[int, int]] = {28: 0, 27: 1}
LINES: list[str] = []


def emit(text: str = "") -> None:
    """Print a line and keep it for `logs/checks.txt`."""
    print(text, flush=True)
    LINES.append(text)


def trapezoid_mean(*, quantiles: np.ndarray) -> np.ndarray:
    """Return the approximate mean of each row's distribution from its 13 quantiles.

    The quantile function is integrated over the probability from 0 to 1 by the trapezoid rule
    between the stored levels, and is held at `q01` below the 0.01 level and at `q99` above the
    0.99 level.

    Args:
        quantiles: Ascending quantiles, shape (rows, 13).

    Returns:
        The approximate mean per row, in the units of `quantiles`.
    """
    middle = (np.diff(LEVELS) * (quantiles[:, 1:] + quantiles[:, :-1]) / 2).sum(axis=1)
    return middle + LEVELS[0] * quantiles[:, 0] + (1 - LEVELS[-1]) * quantiles[:, -1]


def stored_means(
    *, model: str, month: str, seeds: tuple[int, ...], keys: pl.DataFrame
) -> np.ndarray:
    """Return each seed's stored `mean` column on the fold's rows, shape (seeds, rows).

    Args:
        model: The model's name.
        month: The fold's month.
        seeds: The seeds to read.
        keys: The fold's rows, whose key columns every file's scored window must match.

    Returns:
        The stored means, one row per seed.

    Raises:
        IsolationError: If a file's scored window holds other rows than the fold's.
    """
    rows = []
    for seed in seeds:
        path = score.model_dir(model=model) / f"{month}_s{seed}.parquet"
        frame = score.k740score.scored_window(frame=pl.read_parquet(path))
        frame = frame.select(*score.KEYS, "mean").sort(score.KEYS)
        if not frame.select(score.KEYS).equals(keys.select(score.KEYS)):
            msg = f"{month} {model} seed {seed}: the mean column's rows differ from the fold's"
            raise score.k740.IsolationError(msg)
        rows.append(frame["mean"].to_numpy().astype(np.float64))
    return np.stack(rows)


def second_differences(
    *, values: np.ndarray, connected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the second difference at each row and whether it is defined.

    A row has a second difference when it and both neighbours are in one trajectory (`connected`
    marks rows that follow the previous row by 30 minutes) and all three values are finite.
    """
    d2 = np.full(len(values), np.nan)
    ok = np.zeros(len(values), dtype=bool)
    ok[1:-1] = connected[1:-1] & connected[2:]
    d2[1:-1] = values[2:] - 2 * values[1:-1] + values[:-2]
    ok &= np.isfinite(d2)
    return d2, ok


class Accumulator:
    """Per-month sums of every readout of checks 3, 4, and 6, by scope, series, and model."""

    def __init__(self) -> None:
        """Start with empty sums."""
        self.smooth: dict[tuple[str, int, str], list[float]] = {}
        self.mean_gap: dict[tuple[str, int, str], list[float]] = {}
        self.slope_rows: list[dict[str, Any]] = []

    def add_smooth(
        self, *, key: tuple[str, int, str], d2_sum: float, d2_n: int, steps: int, origins: int
    ) -> None:
        """Add one fold's smoothness sums."""
        total = self.smooth.setdefault(key, [0.0, 0.0, 0.0, 0.0])
        for i, v in enumerate((d2_sum, d2_n, steps, origins)):
            total[i] += v

    def add_gap(
        self, *, key: tuple[str, int, str], stored: float, trapezoid: float, rows: int
    ) -> None:
        """Add one fold's median-minus-mean sums."""
        total = self.mean_gap.setdefault(key, [0.0, 0.0, 0.0])
        for i, v in enumerate((stored, trapezoid, rows)):
            total[i] += v


def fold_checks(
    *,
    month: str,
    fold: score.Fold,
    seeds: tuple[int, ...],
    acc: Accumulator,
    capacity: dict[int, float],
) -> None:
    """Add one fold's smoothness, median-minus-mean, and slope inputs to the accumulator."""
    grid = columns.load_solar_grid()
    start = int(columns.GRID_START.timestamp() * 1e6)
    keys = fold.keys
    valid = keys["valid_time"].to_numpy()
    origin = keys["power_fcst_init_time"].to_numpy()
    series_all = keys["time_series_id"].to_numpy()
    selection_all = valid < np.datetime64(score.SELECTION_END_UTC.replace(tzinfo=None))
    lead_hours = (valid - origin) / np.timedelta64(1, "h")
    target_idx = (valid.astype("datetime64[us]").astype(np.int64) - start) // 1_800_000_000
    medians = {
        m: np.sort(fold.quantiles[m].astype(np.float64).mean(axis=0), axis=1) for m in MODEL_NAMES
    }
    means = {
        m: stored_means(model=m, month=month, seeds=seeds, keys=keys).mean(axis=0)
        for m in MODEL_NAMES
    }
    for series in mine.SERIES:
        in_series = series_all == series
        rows = np.flatnonzero(in_series)
        primary = PRIMARY_OF_SERIES[series]
        ghi = grid["ghi_cs"][primary, target_idx[rows]]
        v, o, s = valid[rows], origin[rows], selection_all[rows]
        connected = np.zeros(len(rows), dtype=bool)
        connected[1:] = (o[1:] == o[:-1]) & (v[1:] - v[:-1] == np.timedelta64(30, "m"))
        daylight = (ghi >= mine.DAYLIGHT_FLOOR_W_M2) & (lead_hours[rows] <= SMOOTH_MAX_LEAD_HOURS)
        series_values = {
            **{m: medians[m][rows, MEDIAN_INDEX] * 100 for m in MODEL_NAMES},
            **{n: b[rows, MEDIAN_INDEX] * 100 for n, b in fold.baselines.items()},
            "observed": fold.observed[rows] * 100,
        }
        for name, values in series_values.items():
            d2, ok = second_differences(values=values, connected=connected)
            ok &= daylight
            step = np.zeros(len(rows), dtype=bool)
            step[1:] = (
                connected[1:] & daylight[1:] & (np.abs(values[1:] - values[:-1]) > STEP_POINTS)
            )
            for scope in SCOPE_NAMES:
                keep = ok & (s if scope == "selection" else True)
                origin_ids = o[daylight & (s if scope == "selection" else True)]
                stepped = np.unique(o[step & (s if scope == "selection" else True)])
                acc.add_smooth(
                    key=(scope, series, name),
                    d2_sum=float(np.abs(d2[keep]).sum()),
                    d2_n=int(keep.sum()),
                    steps=len(stepped),
                    origins=len(np.unique(origin_ids)),
                )
        scored = rows[np.isfinite(fold.observed[rows])]
        in_scored = np.isin(rows, scored)
        for m in MODEL_NAMES:
            median = medians[m][rows, MEDIAN_INDEX]
            trap = trapezoid_mean(quantiles=medians[m][rows])
            for scope in SCOPE_NAMES:
                keep = in_scored & (s if scope == "selection" else True)
                acc.add_gap(
                    key=(scope, series, m),
                    stored=float(((median - means[m][rows])[keep]).sum() * 100),
                    trapezoid=float(((median - trap)[keep]).sum() * 100),
                    rows=int(keep.sum()),
                )
        # Inputs of the slope: primary rows in the 09:00 to 15:30 UTC band of the selection months.
        minute = (v - v.astype("datetime64[D]")) / np.timedelta64(1, "m")
        band = (
            s
            & in_scored
            & (lead_hours[rows] > 0)
            & (lead_hours[rows] <= 120)
            & (minute >= report.DAYLIGHT_BAND_MINUTES[0])
            & (minute <= report.DAYLIGHT_BAND_MINUTES[1])
        )
        if band.any():
            hand = rows[band]
            days = np.unique(origin[hand].astype("datetime64[D]"))
            shortwave = np.full(len(hand), np.nan)
            for day in days:
                table = columns.read_node_summary(
                    run_day=datetime.fromisoformat(str(day)).replace(tzinfo=UTC), series=series
                )
                pick = np.flatnonzero(origin[hand].astype("datetime64[D]") == day)
                wanted = pl.DataFrame(
                    {"valid_time": pl.Series(valid[hand][pick]).cast(pl.Datetime("us", "UTC"))}
                )
                joined = wanted.join(
                    table.select("valid_time", "mean_shortwave"), on="valid_time", how="left"
                )
                shortwave[pick] = joined["mean_shortwave"].fill_null(np.nan).to_numpy()
            frame = {
                "month": month,
                "series": series,
                "valid_month": valid[hand].astype("datetime64[M]").astype(int) % 12 + 1,
                "minute": minute[band].astype(int),
                "shortwave": shortwave,
                "hand": hand,
            }
            for m in MODEL_NAMES:
                error_mw = (fold.observed[hand] - medians[m][hand, MEDIAN_INDEX]) * capacity[series]
                frame[f"error_{m}"] = error_mw
            frame.pop("hand")
            acc.slope_rows.append(frame)


def slope_blocks(*, acc: Accumulator, series: int, model: str) -> dict[str, Any]:
    """Return the OLS slope of reading minus median on the short-wave anomaly, with block sums."""
    parts = []
    for row in acc.slope_rows:
        if row["series"] != series:
            continue
        parts.append(
            pl.DataFrame(
                {
                    "month": [row["month"]] * len(row["minute"]),
                    "valid_month": row["valid_month"],
                    "minute": row["minute"],
                    "x": row["shortwave"],
                    "y": row[f"error_{model}"],
                }
            )
        )
    frame = pl.concat(parts).drop_nulls().filter(pl.col("x").is_finite())
    frame = frame.with_columns(
        anomaly=pl.col("x") - pl.col("x").mean().over("valid_month", "minute")
    )
    sums = (
        frame.group_by("month")
        .agg(
            n=pl.len(),
            sx=pl.col("anomaly").sum(),
            sy=pl.col("y").sum(),
            sxy=(pl.col("anomaly") * pl.col("y")).sum(),
            sxx=(pl.col("anomaly") ** 2).sum(),
        )
        .sort("month")
    )
    return {col: sums[col].to_numpy().astype(np.float64) for col in ("n", "sx", "sy", "sxy", "sxx")}


def slope_of(*, s: dict[str, np.ndarray], pick: np.ndarray) -> float:
    """Return the OLS slope from the sufficient statistics of the picked blocks."""
    n, sx, sy = s["n"][pick].sum(), s["sx"][pick].sum(), s["sy"][pick].sum()
    sxy, sxx = s["sxy"][pick].sum(), s["sxx"][pick].sum()
    return float((sxy - sx * sy / n) / (sxx - sx * sx / n))


def slope_interval(*, s: dict[str, np.ndarray], n_resamples: int) -> dict[str, float]:
    """Return the slope and a month-block 95% interval of it."""
    blocks = len(s["n"])
    point = slope_of(s=s, pick=np.arange(blocks))
    generator = np.random.default_rng(report.BOOTSTRAP_SEED)
    draws = generator.integers(0, blocks, size=(n_resamples, blocks))
    values = np.array([slope_of(s=s, pick=d) for d in draws])
    return {
        "slope": point,
        "lower_95": float(np.percentile(values, 2.5)),
        "upper_95": float(np.percentile(values, 97.5)),
        "rows": int(s["n"].sum()),
    }


def top_decile(*, capacity: dict[int, float], n_resamples: int) -> dict[str, Any]:
    """Return check 1: the errors of each model on the top decile of PV_Live's load factor."""
    labels = columns.pvlive_labels()
    grid = columns.load_solar_grid()
    start = int(columns.GRID_START.timestamp() * 1e6)
    out: dict[str, Any] = {}
    emit("\n=== Check 1: top decile of PV_Live's load factor (selection months, all leads) ===")
    for series in mine.SERIES:
        primary = PRIMARY_OF_SERIES[series]
        frame = (
            report.losses()
            .filter(
                pl.col("time_series_id") == series,
                pl.col("selection"),
                pl.col("model").is_in([f"{m}_avg" for m in MODEL_NAMES]),
            )
            .select(*report.ROW_KEYS, "model", "crps13", "abs_err", "err")
            .collect()
            .pivot(on="model", index=report.ROW_KEYS, values=["crps13", "abs_err", "err"])
        )
        index = (frame["valid_time"].dt.epoch("us").to_numpy() - start) // 1_800_000_000
        load_factor = labels[primary, index] * mine.LOAD_FACTOR_SCALE[1] + mine.LOAD_FACTOR_SCALE[0]
        daylight = grid["ghi_cs"][primary, index] >= mine.DAYLIGHT_FLOOR_W_M2
        known = daylight & np.isfinite(load_factor)
        unique = np.unique(index[known])
        threshold = float(
            np.percentile(
                labels[primary, unique] * mine.LOAD_FACTOR_SCALE[1] + mine.LOAD_FACTOR_SCALE[0], 90
            )
        )
        top = known & (load_factor >= threshold)
        sub = frame.filter(pl.Series(top))
        cap = capacity[series]
        body: dict[str, Any] = {
            "threshold_load_factor": threshold,
            "rows": sub.height,
            "models": {},
        }
        emit(
            f"{report.SERIES_LABEL[series]}: load factor threshold {threshold:.3f}; {sub.height:,} rows"
        )
        for m in MODEL_NAMES:
            reading_minus_median = -sub[f"err_{m}_avg"].to_numpy()
            body["models"][m] = {
                "mean_reading_minus_median_points": float(reading_minus_median.mean()),
                "mean_reading_minus_median_mw": float(reading_minus_median.mean() * cap / 100),
                "mae_points": float(sub[f"abs_err_{m}_avg"].mean()),  # ty: ignore[invalid-argument-type]
                "mae_mw": float(sub[f"abs_err_{m}_avg"].mean() * cap / 100),  # ty: ignore[unsupported-operator]
                "crps": float(sub[f"crps13_{m}_avg"].mean()),  # ty: ignore[invalid-argument-type]
            }
            b = body["models"][m]
            emit(
                f"  {m}: reading minus median {b['mean_reading_minus_median_points']:+.3f} points "
                f"({b['mean_reading_minus_median_mw']:+.3f} MW); MAE {b['mae_points']:.3f}; "
                f"CRPS {b['crps']:.3f}"
            )
        for arm in report.ARMS:
            for metric in ("crps13", "abs_err"):
                diff = sub[f"{metric}_{arm}_avg"] - sub[f"{metric}_C_avg"]
                blocks = (
                    sub.with_columns(d=diff)
                    .group_by("month")
                    .agg(t=pl.col("d").sum(), n=pl.len())
                    .sort("month")
                )
                data = report.block_bootstrap(
                    month_values=blocks["t"].to_numpy(),
                    counts=blocks["n"].to_numpy().astype(np.float64),
                    n_resamples=n_resamples,
                )
                point = float(diff.mean())  # ty: ignore[invalid-argument-type]
                body[f"{arm}_minus_C_{metric}"] = {"point": point, **data}
                emit(
                    f"  {arm} minus C, {metric}: {point:+.4f} [{data['lower_95']:+.4f}, {data['upper_95']:+.4f}] (month-block 95%)"
                )
        out[str(series)] = body
    return out


def kg_section() -> dict[str, Any]:
    """Return check 2: the fitted `k_g` from the `kg-log` record, per stage and grid supply point."""
    path = mine.arm_dir(arm="S") / "checks" / "kg_log.json"
    emit("\n=== Check 2: fitted clip level k_g of arm S ===")
    if not path.exists():
        emit(f"missing: {path}")
        return {}
    body = json.loads(path.read_text())
    out: dict[str, Any] = {"by_stage": {}, "clip_active_share": {}}
    sites = columns.GRID_SITES
    for stage in ("pretrain", "step2", "finetune"):
        rows = [r for r in body["k_g"] if r["stage"] == stage]
        if not rows:
            continue
        values = np.array([r["k_g"] for r in rows])
        stage_out = {}
        for j, site in enumerate(sites):
            v = values[:, j]
            stage_out[site] = {
                "networks": len(v),
                "median": float(np.median(v)),
                "q25": float(np.percentile(v, 25)),
                "q75": float(np.percentile(v, 75)),
                "min": float(v.min()),
                "max": float(v.max()),
                "implied_dc_ac_median": float(1 / np.median(v)),
            }
            s = stage_out[site]
            emit(
                f"  {stage}, {site}: median {s['median']:.3f} (IQR {s['q25']:.3f} to {s['q75']:.3f}; "
                f"min {s['min']:.3f}, max {s['max']:.3f}) over {s['networks']} networks; implied DC:AC "
                f"{s['implied_dc_ac_median']:.2f}"
            )
        if stage == "finetune":
            per_month: dict[str, list[list[float]]] = {}
            for r in rows:
                per_month.setdefault(r["month"], []).append(r["k_g"])
            stage_out["across_seed_sd_by_month"] = {
                m: np.std(np.array(v), axis=0, ddof=1).tolist()
                for m, v in per_month.items()
                if len(v) > 1
            }
        out["by_stage"][stage] = stage_out
    shares = body["clip_active_share"]
    for site in sites:
        values = [v[site] for v in shares.values() if v.get(site) is not None]
        if values:
            out["clip_active_share"][site] = {
                "median": float(np.median(values)),
                "min": float(min(values)),
                "max": float(max(values)),
            }
            emit(
                f"  share of daylight test rows with u above k_g, {site}: median {np.median(values):.3f} (min {min(values):.3f}, max {max(values):.3f})"
            )
    return out


def print_accumulated(*, acc: Accumulator) -> dict[str, Any]:
    """Print and return checks 3 and 4."""
    out: dict[str, Any] = {"smoothness": {}, "median_minus_mean": {}}
    for scope in SCOPE_NAMES:
        emit(f"\n=== Check 3: smoothness, {scope} ===")
        for series in mine.SERIES:
            for name in (*MODEL_NAMES, *score.active_baselines(), "observed"):
                d2_sum, d2_n, steps, origins = acc.smooth[(scope, series, name)]
                body = {
                    "mean_abs_second_difference": d2_sum / d2_n if d2_n else None,
                    "share_origins_with_step_above_2_points": steps / origins if origins else None,
                    "origins": origins,
                }
                out["smoothness"][f"{scope}_{series}_{name}"] = body
                emit(
                    f"{report.SERIES_LABEL[series]}, {name}: mean |second difference| "
                    f"{body['mean_abs_second_difference']:.4f} points; origins with a step above "
                    f"2 points {body['share_origins_with_step_above_2_points']:.1%} of {origins}"
                )
        emit(f"\n=== Check 4: median minus mean, {scope} (points of capacity) ===")
        for series in mine.SERIES:
            for m in MODEL_NAMES:
                stored, trapezoid, rows = acc.mean_gap[(scope, series, m)]
                body = {
                    "stored_mean": stored / rows,
                    "trapezoid_mean": trapezoid / rows,
                    "rows": int(rows),
                }
                out["median_minus_mean"][f"{scope}_{series}_{m}"] = body
                emit(
                    f"{report.SERIES_LABEL[series]}, {m}: median minus stored mean "
                    f"{body['stored_mean']:+.4f}; median minus trapezoid mean {body['trapezoid_mean']:+.4f} "
                    f"({int(rows):,} rows)"
                )
    return out


def edge_section() -> dict[str, Any]:
    """Return check 5: the window-edge excess per model and series, with the readings' value."""
    emit("\n=== Check 5: window-edge step statistic (selection months; points of capacity) ===")
    table = (
        pl.scan_parquet(mine.top_root() / "scores" / "edge" / "*.parquet")
        .filter(pl.col("selection"))
        .group_by("model", "time_series_id")
        .agg(pl.col("excess").mean(), pl.col("edge").mean(), pl.col("neighbours").mean())
        .sort("time_series_id", "model")
        .collect()
    )
    for row in table.iter_rows(named=True):
        emit(
            f"{report.SERIES_LABEL[row['time_series_id']]}, {row['model']}: excess {row['excess']:+.4f}; edge {row['edge']:.4f}; neighbours {row['neighbours']:.4f}"
        )
    return {"by_model": table.to_dicts()}


def slope_section(*, acc: Accumulator, n_resamples: int) -> dict[str, Any]:
    """Return check 6: the origin-known error slope per series and model."""
    emit(
        "\n=== Check 6: origin-known error slope (MW per W/m2 of ensemble-mean short-wave anomaly) ==="
    )
    out: dict[str, Any] = {}
    for series in mine.SERIES:
        for m in MODEL_NAMES:
            body = slope_interval(
                s=slope_blocks(acc=acc, series=series, model=m), n_resamples=n_resamples
            )
            out[f"{series}_{m}"] = body
            emit(
                f"{report.SERIES_LABEL[series]}, {m}: slope {body['slope']:+.5f} "
                f"[{body['lower_95']:+.5f}, {body['upper_95']:+.5f}] over {body['rows']:,} rows"
            )
    return out


def contrast_section(*, n_resamples: int) -> dict[str, Any]:
    """Return check 7: the error of the median beside each CRPS contrast."""
    emit("\n=== Check 7: error of the median beside each CRPS contrast (audit trigger 3) ===")
    out: dict[str, Any] = {}
    keep = report.SLICES["primary rows, selection months"]
    for arm in report.ARMS:
        for series in mine.SERIES:
            frame = (
                report.losses()
                .filter(
                    pl.col("time_series_id") == series,
                    keep,
                    pl.col("model").is_in([f"{arm}_avg", "C_avg"]),
                )
                .select(*report.ROW_KEYS, "model", "abs_err")
                .collect()
                .pivot(on="model", index=report.ROW_KEYS, values="abs_err")
            )
            diff = frame[f"{arm}_avg"] - frame["C_avg"]
            blocks = (
                frame.with_columns(d=diff)
                .group_by("month")
                .agg(t=pl.col("d").sum(), n=pl.len())
                .sort("month")
            )
            data = report.block_bootstrap(
                month_values=blocks["t"].to_numpy(),
                counts=blocks["n"].to_numpy().astype(np.float64),
                n_resamples=n_resamples,
            )
            crps = report.paired_blocks(a=f"{arm}_avg", b="C_avg", series=series, keep=keep)
            crps_point = float(crps["totals"].sum() / crps["counts"].sum())
            point = float(diff.mean())  # ty: ignore[invalid-argument-type]
            agrees = bool(np.sign(point) == np.sign(crps_point))
            out[f"{arm}_{series}"] = {
                "mae_point": point,
                **data,
                "crps_point": crps_point,
                "sign_agrees_with_crps": agrees,
            }
            emit(
                f"C{arm}, {report.SERIES_LABEL[series]}: MAE of the median {point:+.4f} "
                f"[{data['lower_95']:+.4f}, {data['upper_95']:+.4f}] (month-block 95%, no seed variance); "
                f"CRPS contrast {crps_point:+.4f}; signs agree: {agrees}"
            )
    return out


def run(*, n_resamples: int) -> None:
    """Compute and print every readout, and write the JSON and the text log."""
    started = time.monotonic()
    score.check_roots()
    seeds = tuple(mine.active_seeds())
    truth, capacity = score.truth_and_capacity()
    acc = Accumulator()
    for month in mine.active_months():
        fold = score.load_fold(month=month, seeds=seeds, truth=truth)
        fold_checks(month=month, fold=fold, seeds=seeds, acc=acc, capacity=capacity)
        print(f"read {month}", flush=True)
    results: dict[str, Any] = {"resamples": n_resamples}
    results["top_decile"] = top_decile(capacity=capacity, n_resamples=n_resamples)
    results["kg"] = kg_section()
    results.update(print_accumulated(acc=acc))
    results["edge"] = edge_section()
    results["slope"] = slope_section(acc=acc, n_resamples=n_resamples)
    results["median_error_contrast"] = contrast_section(n_resamples=n_resamples)
    seconds = time.monotonic() - started
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    emit(f"\nruntime {seconds:.0f} s; peak resident memory {peak_mb:.0f} MB")
    root = mine.top_root()
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    results.update(runtime_s=seconds, peak_rss_mb=peak_mb, written=datetime.now(tz=UTC).isoformat())
    (root / "scores" / "checks.json").write_text(json.dumps(results, indent=1, default=float))
    (root / "logs" / "checks.txt").write_text("\n".join(LINES) + "\n")


def main() -> None:
    """Parse the arguments and run the readouts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=report.RESAMPLES)
    run(n_resamples=parser.parse_args().resamples)


if __name__ == "__main__":
    main()
