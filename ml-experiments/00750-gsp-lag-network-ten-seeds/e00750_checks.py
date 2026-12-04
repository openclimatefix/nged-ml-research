"""Experiment 750: print the "Checks" readouts of the ml-experiment skill (CPU).

Reads the forecasts of all 10 seeds and the cleaned truth the way `e00750_score.py` does, and the
CRPS month sums under `$ROOT/scores/combos`, where `$ROOT` is `E750_ROOT` (`E00740_ROOT` must name
the same folder). Writes `$ROOT/scores/checks.json` and `$ROOT/logs/checks.txt`. Every number
appears twice: for the selection months (valid times before 2026-07-01, which decide) and for all
12 months (descriptive). Errors are in points of effective capacity (percent of capacity) and in
MW.

Three readouts, per series:

1. The median forecast minus the mean forecast, averaged over rows, for the average of all 10 seeds
   and for the average of seeds 0 and 1. Two definitions are printed. The network's own mean
   output is the stored `mean` column (the definition of experiment 740's scorer, which averages
   it over seeds here). The trapezoid approximation integrates the quantile function over the
   probability levels from the 13 stored quantiles, with the mass below the 0.01 level taking
   `q01` and the mass above the 0.99 level taking `q99`.
2. The error of the median beside contrasts C1 and C2: the MAE of the 10-seed average's median
   minus the mean, over the 45 pairs, of the MAE of each pair average's median. The intervals use
   the same month-block bootstrap and delete-one-seed jackknife as `e00750_report.py`, at z for
   97.5% two-sided. Its sign is compared with the sign of the CRPS contrast (audit trigger 3).
3. The MAE of the median and the mean error (bias) of the median, for both averages.

Usage: python e00750_checks.py [--resamples 20000]
"""

import argparse
import itertools
import json
import resource
import time
from typing import Any, Final

import e00750_common as mine
import e00750_report as report
import e00750_score as score
import numpy as np
import polars as pl

CHUNK: Final[int] = 16
"""Combinations averaged at once; bounds the memory of the sorted combination averages."""
PAIR_SEEDS: Final[tuple[int, ...]] = mine.GATE_SEEDS
SCOPE_NAMES: Final[tuple[str, ...]] = ("selection", "all")
STAT_NAMES: Final[tuple[str, ...]] = (
    "median_minus_mean_stored", "median_minus_mean_trapezoid", "abs_err", "err",
)  # fmt: skip
Combo = tuple[int, ...]
LEVELS: Final[np.ndarray] = np.array(mine.DELIVERY_LEVELS)
MEDIAN_INDEX: Final[int] = mine.DELIVERY_COLUMNS.index("q50")
LINES: list[str] = []


def emit(text: str = "") -> None:
    """Print a line and keep it for `logs/checks.txt`."""
    print(text, flush=True)
    LINES.append(text)


def needed_combos(*, seeds: Combo) -> list[Combo]:
    """Return the combinations the contrasts need: the pairs, the 9-sets, and the 10-set."""
    return [
        *itertools.combinations(seeds, 2),
        *itertools.combinations(seeds, len(seeds) - 1),
        seeds,
    ]


def trapezoid_mean(*, quantiles: np.ndarray) -> np.ndarray:
    """Return the approximate mean of each row's predictive distribution, from its 13 quantiles.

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


def stored_means(*, month: str, seeds: Combo, keys: pl.DataFrame) -> np.ndarray:
    """Return each seed's stored `mean` column on the fold's rows, shape (seeds, rows).

    Args:
        month: The fold.
        seeds: The seeds to read.
        keys: The fold's rows, sorted by the keys.

    Returns:
        The means, in share of capacity.

    Raises:
        IsolationError: If a file's scored window holds other rows than the fold's.
    """
    rows = []
    for seed in seeds:
        path = score.seed_dir() / f"{month}_s{seed}.parquet"
        frame = score.k740score.scored_window(frame=pl.read_parquet(path))
        frame = frame.select(*score.KEYS, "mean").sort(score.KEYS)
        if not frame.select(score.KEYS).equals(keys.select(score.KEYS)):
            msg = f"{month} seed {seed}: the mean column's rows differ from the fold's"
            raise score.k740.IsolationError(msg)
        rows.append(frame["mean"].to_numpy().astype(np.float64))
    return np.stack(rows)


def pair_abs_sums(
    *, q: np.ndarray, y: np.ndarray, seeds: Combo, combos: list[Combo], masks: dict[str, np.ndarray]
) -> dict[Combo, dict[str, float]]:
    """Return, per combination and scope, the summed absolute error of the sorted average's median.

    Args:
        q: Each seed's quantiles, shape (seeds, rows, 13), share of capacity.
        y: The observed share of capacity per row.
        seeds: The seeds, in the order of `q`'s first axis.
        combos: The combinations to average.
        masks: The rows of each scope.

    Returns:
        The sums, in points of capacity.
    """
    flat = q.reshape(len(seeds), -1)
    out: dict[Combo, dict[str, float]] = {}
    for start in range(0, len(combos), CHUNK):
        chunk = combos[start : start + CHUNK]
        weights = np.zeros((len(chunk), len(seeds)))
        for row, combo in enumerate(chunk):
            weights[row, [seeds.index(s) for s in combo]] = 1 / len(combo)
        average = (weights @ flat).reshape(len(chunk), q.shape[1], 13)
        average.sort(axis=2)
        error = np.abs(average[:, :, MEDIAN_INDEX] - y[None, :]) * 100
        for i, combo in enumerate(chunk):
            out[combo] = {name: float(error[i][mask].sum()) for name, mask in masks.items()}
    return out


def average_stats(
    *, q: np.ndarray, mean: np.ndarray, y: np.ndarray, masks: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Return the summed readouts of one averaged forecast, per scope, in points of capacity.

    Args:
        q: The seeds' quantiles to average, shape (seeds, rows, 13).
        mean: The seeds' stored means, shape (seeds, rows).
        y: The observed share of capacity per row.
        masks: The rows of each scope.

    Returns:
        For each scope, the sum over rows of each name in `STAT_NAMES`.
    """
    average = np.sort(q.mean(axis=0), axis=1)
    median = average[:, MEDIAN_INDEX]
    columns = {
        "median_minus_mean_stored": (median - mean.mean(axis=0)) * 100,
        "median_minus_mean_trapezoid": (median - trapezoid_mean(quantiles=average)) * 100,
        "abs_err": np.abs(median - y) * 100,
        "err": (median - y) * 100,
    }
    return {
        name: {stat: float(columns[stat][mask].sum()) for stat in STAT_NAMES}
        for name, mask in masks.items()
    }


def collect(*, seeds: Combo) -> tuple[dict[int, dict[str, Any]], dict[int, float]]:
    """Read every fold and return the per-month sums of each series.

    Args:
        seeds: The seeds.

    Returns:
        For each series, a dict from month to the rows per scope, the summed absolute error of
        each needed combination, and the summed readouts of `avg_all` and `avg01`; and the
        capacities in MW.
    """
    truth, capacity = score.truth_and_capacity()
    combos = needed_combos(seeds=seeds)
    out: dict[int, dict[str, Any]] = {series: {} for series in mine.SERIES}
    for month in mine.MONTHS:
        fold = score.load_fold(month=month, seeds=seeds, truth=truth)
        means = stored_means(month=month, seeds=seeds, keys=fold.keys)
        origin_month = fold.keys["power_fcst_init_time"].dt.strftime("%Y-%m")
        for series in mine.SERIES:
            scored = ((fold.keys["time_series_id"] == series).to_numpy()) & np.isfinite(
                fold.observed
            )
            keys = fold.keys.filter(pl.Series(scored))
            y = fold.observed[scored]
            q = fold.quantiles[:, scored, :].astype(np.float64)
            selection = (keys["valid_time"] < score.SELECTION_END_UTC).to_numpy()
            masks = {"selection": selection, "all": np.ones(len(y), dtype=bool)}
            gate = [seeds.index(s) for s in PAIR_SEEDS]
            months_in = set(origin_month.filter(pl.Series(scored)).unique().to_list())
            if months_in != {month}:
                msg = f"{month} series {series}: origins in {sorted(months_in)}"
                raise score.k740.IsolationError(msg)
            out[series][month] = {
                "rows": {name: int(mask.sum()) for name, mask in masks.items()},
                "combo_abs": pair_abs_sums(q=q, y=y, seeds=seeds, combos=combos, masks=masks),
                "stats": {
                    "avg_all": average_stats(q=q, mean=means[:, scored], y=y, masks=masks),
                    "avg01": average_stats(
                        q=q[gate], mean=means[gate][:, scored], y=y, masks=masks
                    ),
                },
            }
        print(f"read {month}", flush=True)
    return out, capacity


def sums_of(*, per_month: dict[str, Any], scope: str, seeds: Combo) -> report.Sums:
    """Return the month sums of the median's absolute error, in the form the report's functions use.

    Args:
        per_month: One series' output of `collect`.
        scope: `selection` or `all`.
        seeds: The seeds.

    Returns:
        The sums, over the origin months that hold rows in the scope.
    """
    months = sorted(m for m, body in per_month.items() if body["rows"][scope] > 0)
    counts = np.array([per_month[m]["rows"][scope] for m in months], dtype=np.float64)
    totals = {
        combo: np.array([per_month[m]["combo_abs"][combo][scope] for m in months])
        for combo in needed_combos(seeds=seeds)
    }
    return report.Sums(months=months, counts=counts, totals=totals)


def crps_contrast(*, combos: pl.DataFrame, series: int, scope: str, n_resamples: int) -> float:
    """Return the CRPS contrast's point (10-seed average minus pair mean), as the report does."""
    sums = report.load_sums(combos=combos, series=series, scope=scope)
    interval = report.contrast_interval(
        sums=sums, seeds=tuple(mine.SEEDS), n_resamples=n_resamples, decides=False
    )
    return float(interval["point"])


def readout(
    *,
    series: int,
    scope: str,
    per_month: dict[str, Any],
    capacity: float,
    crps_point: float,
    n_resamples: int,
) -> dict[str, Any]:
    """Return one series' readouts in one scope, in points of capacity and in MW.

    Args:
        series: The series.
        scope: `selection` or `all`.
        per_month: The series' output of `collect`.
        capacity: The series' effective capacity in MW.
        crps_point: The CRPS contrast's point in the same scope.
        n_resamples: Resamples of the month-block bootstrap.

    Returns:
        The averages' readouts, the error-of-the-median contrast with its interval, and whether
        the contrast's sign agrees with the CRPS contrast's.
    """
    seeds = tuple(mine.SEEDS)
    rows = sum(body["rows"][scope] for body in per_month.values())
    averages = {}
    for model in ("avg_all", "avg01"):
        averages[model] = {
            stat: sum(body["stats"][model][scope][stat] for body in per_month.values()) / rows
            for stat in STAT_NAMES
        }
        averages[model] = {
            **{f"{k}_points": v for k, v in averages[model].items()},
            **{f"{k}_mw": v * capacity / 100 for k, v in averages[model].items()},
        }
    sums = sums_of(per_month=per_month, scope=scope, seeds=seeds)
    interval = report.contrast_interval(
        sums=sums, seeds=seeds, n_resamples=n_resamples, decides=False
    )
    interval.pop("verdict")
    interval.pop("jackknife_thetas")
    scale = capacity / 100
    contrast = {
        **interval,
        "point_mw": interval["point"] * scale,
        "se_data_mw": interval["se_data"] * scale,
        "se_seed_mw": interval["se_seed"] * scale,
        "lower_mw": interval["lower"] * scale,
        "upper_mw": interval["upper"] * scale,
    }
    return {
        "series": series,
        "scope": scope,
        "rows": rows,
        "capacity_mw": capacity,
        "averages": averages,
        "median_error_contrast": contrast,
        "crps_contrast_point": crps_point,
        "sign_agrees_with_crps_contrast": bool(np.sign(contrast["point"]) == np.sign(crps_point)),
    }


def print_readout(*, body: dict[str, Any]) -> None:
    """Print one series' readouts in one scope."""
    series, scope = body["series"], body["scope"]
    emit(f"\n=== {report.SERIES_LABEL[series]}, {report.SCOPES[scope]} ===")
    emit(f"scored rows {body['rows']:,}; effective capacity {body['capacity_mw']:.3f} MW")
    emit("1 and 3. Averages (mean over rows; points = percent of capacity):")
    for model, label in (("avg_all", "10-seed average"), ("avg01", "seeds 0-1 average")):
        a = body["averages"][model]
        emit(f"  {label}:")
        for stat, text in (
            ("median_minus_mean_stored", "median minus mean (stored mean column)"),
            ("median_minus_mean_trapezoid", "median minus mean (trapezoid approximation)"),
            ("abs_err", "MAE of the median"),
            ("err", "mean error (bias) of the median"),
        ):
            emit(f"    {text:48s} {a[f'{stat}_points']:+9.4f} points {a[f'{stat}_mw']:+9.4f} MW")
    c = body["median_error_contrast"]
    emit("2. Error of the median beside the CRPS contrast (audit trigger 3):")
    emit(f"  {c['label']} (MAE of the median), {c['n_blocks']} month blocks, {c['rows']:,} rows:")
    emit(
        f"    point {c['point']:+.5f} points ({c['point_mw']:+.5f} MW); data SE "
        f"{c['se_data']:.5f}; seed SE {c['se_seed']:.5f}"
    )
    emit(
        f"    interval at z={c['z']:.4f}: [{c['lower']:+.5f}, {c['upper']:+.5f}] points "
        f"([{c['lower_mw']:+.5f}, {c['upper_mw']:+.5f}] MW)"
    )
    emit(
        f"    CRPS contrast point {body['crps_contrast_point']:+.5f} points; sign agrees: "
        f"{body['sign_agrees_with_crps_contrast']}"
    )


def run(*, n_resamples: int) -> None:
    """Compute and print every readout, and write the JSON and the text log.

    Args:
        n_resamples: Resamples of the month-block bootstrap.
    """
    started = time.monotonic()
    score.check_roots()
    root = score.root()
    emit(
        "Approximation: the trapezoid mean integrates the quantile function of the sorted "
        "average of the seeds' 13 quantiles over probability (0.01 to 0.99 by the trapezoid rule, "
        "with q01 held below 0.01 and q99 held above 0.99). The stored mean is the network's own "
        "mean output (experiment 740's definition), averaged over the seeds."
    )
    seeds = tuple(mine.SEEDS)
    collected, capacity = collect(seeds=seeds)
    combos = pl.concat([pl.read_parquet(p) for p in sorted((root / "scores" / "combos").glob("*"))])
    results: dict[str, Any] = {}
    for scope in SCOPE_NAMES:
        for series in mine.SERIES:
            crps_point = crps_contrast(
                combos=combos, series=series, scope=scope, n_resamples=n_resamples
            )
            body = readout(
                series=series,
                scope=scope,
                per_month=collected[series],
                capacity=capacity[series],
                crps_point=crps_point,
                n_resamples=n_resamples,
            )
            print_readout(body=body)
            results[f"{scope}_{series}"] = body
    seconds = time.monotonic() - started
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    emit(f"\nruntime {seconds:.0f} s; peak resident memory {peak_mb:.0f} MB")
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    payload = {"resamples": n_resamples, "runtime_s": seconds, "peak_rss_mb": peak_mb, **results}
    (root / "scores" / "checks.json").write_text(json.dumps(payload, indent=1))
    (root / "logs" / "checks.txt").write_text("\n".join(LINES) + "\n")


def main() -> None:
    """Parse the arguments and run the readouts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=report.RESAMPLES)
    run(n_resamples=parser.parse_args().resamples)


if __name__ == "__main__":
    main()
