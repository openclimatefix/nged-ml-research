"""Experiment 750: per-row losses and seed-combination sums of the ten-seed run of arm R (CPU).

The scorer streams one fold at a time. For each fold it reads the forecasts of every seed at NGED's
13 delivery levels (share of effective capacity, native 09:00 UTC origin), cuts each to the scored
window (the 672 half-hours from 12:00 UTC on the origin day, 3 hours after the native origin, for 14
days), and relabels the origin to 12:00 UTC, exactly as experiment 740's scorer does. The truth is
experiment 740's `cleaned_truth` under arm R, read through `E00740_ROOT` (which `gpu.sh` sets to
this experiment's root, whose `arm_R/inputs/observed.parquet` the fit chain builds).

Checks, each of which stops the run: every seed holds the same rows (an anti-join both ways), no
quantile is missing or non-finite, and every selection row (valid time before `SELECTION_END`)
comes from a fold of 2026-06 or earlier. A seed whose quantiles are not sorted is counted, and
then every combination average is sorted before it is scored, as production sorts its average.

Every loss is in points of effective capacity (percent of capacity). The CRPS is 2 times the mean
pinball loss over the 13 delivery levels, times 100. Output, under `$ROOT/scores/`:

- `losses/{month}.parquet`: one row per model, series, origin, and valid time. The models are
  `seed_0` to `seed_9`, `avg_all` (the quantile average of every seed), `avg01` (seeds 0 and 1,
  the production recipe), `mean_k2`, `mean_k3`, and `mean_k5` (the mean, over every combination
  of that many seeds, of the combination average's `crps13` and `abs_err`), `climatology`, and
  `manual_heuristic`. Columns: `crps13`, `abs_err`, `err` (median minus observed), the 90%
  interval coverage `in90`, the tail shares `below_q01`, `below_q05`, `above_q95`, `above_q99`,
  and `pinball_q01`, `pinball_q05`, `pinball_q95`, `pinball_q99`.
- `combos/{month}.parquet`: for each series and combination of 1, 2, 3, 5, 8, 9, or all seeds, the
  sum over the fold's rows of the combination average's `crps13`, for the selection rows and for
  every row. These sums feed every contrast, jackknife, split, and seed-count interval.
- `edge/{month}.parquet`: the window-edge changes of the median (experiment 742's statistic).
- `meta.json`: capacities, row counts per fold, and the results of the checks.

Usage: python e00750_score.py [--months ...] [--seeds ...]
"""

import argparse
import itertools
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00750_common as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
LEVELS: Final[np.ndarray] = np.array(mine.DELIVERY_LEVELS)
LEAD_BANDS_DAYS: Final[tuple[tuple[int, int], ...]] = k740score.LEAD_BANDS_DAYS
COMBO_SIZES: Final[tuple[int, ...]] = (1, 2, 3, 5, 8, 9, 10)
"""Sizes of the seed combinations whose losses are summed: 1, 2, 3, and 5 for the seed-count curve
and the splits, 9 for the jackknife, 8 for the jackknife of the readout without the worst seed."""
MEAN_SIZES: Final[tuple[int, ...]] = (2, 3, 5)
CHUNK: Final[int] = 32
"""Combinations scored at once; bounds the memory of the combination averages."""
EDGE_ENDS: Final[tuple[int, ...]] = (9 * 60 + 30, 12 * 60 + 30, 15 * 60 + 30)
"""Experiment 742's edges: the half-hours ending 09:30, 12:30, and 15:30 UTC, in minutes."""
EDGE_MAX_LEAD_HOURS: Final[float] = 144.0
LAST_SELECTION_FOLD: Final[str] = "2026-06"
SELECTION_END_UTC: Final[datetime] = datetime.fromisoformat(mine.SELECTION_END).replace(tzinfo=UTC)
BASELINES: Final[tuple[str, ...]] = ("climatology", "manual_heuristic")
TAIL_COLUMNS: Final[tuple[str, ...]] = ("q01", "q05", "q95", "q99")
SCORE_COLUMNS: Final[tuple[str, ...]] = (
    "crps13", "abs_err", "err", "in90", "below_q01", "below_q05", "above_q95", "above_q99",
    "pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99",
)  # fmt: skip


def root() -> Path:
    """Return experiment 750's root: `E750_ROOT`, or the data folder."""
    override = os.environ.get("E750_ROOT")
    return Path(override).resolve() if override else mine.DATA_DIR


def seed_dir() -> Path:
    """Return the folder of this experiment's 13-level forecasts."""
    return root() / "arm_R" / "work" / k740.GROUP / "seed_preds13" / mine.TAG


def check_roots() -> None:
    """Refuse to run unless experiment 740's `E00740_ROOT` is this experiment's root.

    Raises:
        IsolationError: If `E00740_ROOT` is unset or names another folder.
    """
    if k740.experiment_root().resolve() != root():
        msg = f"E00740_ROOT is {k740.experiment_root()} but the root is {root()}"
        raise k740.IsolationError(msg)


def combo_label(*, combo: tuple[int, ...]) -> str:
    """Return a combination of seeds as a string such as `0-3-7`."""
    return "-".join(str(s) for s in combo)


def combos_of(*, seeds: tuple[int, ...]) -> dict[int, list[tuple[int, ...]]]:
    """Return every combination of each size in `COMBO_SIZES` that the seeds allow."""
    return {
        size: list(itertools.combinations(seeds, size))
        for size in COMBO_SIZES
        if size <= len(seeds)
    }


def truth_and_capacity() -> tuple[pl.DataFrame, dict[int, float]]:
    """Install arm R and return its cleaned observed share of capacity and the capacities in MW.

    Returns:
        The cleaned truth with columns `time_series_id`, `valid_time`, and `observed` (NaN
        readings dropped), and each series' effective capacity in MW.
    """
    import e00422_prep as prep422  # ty: ignore[unresolved-import]

    os.environ["E00669_HIDE"] = "0"
    k740.install_arm(arm="R")
    clean, capacity, sites = k740.cleaned_truth()
    parts = []
    for series, site in sites.items():
        values = clean[site]
        times = prep422.GRID_START_US + np.arange(len(values), dtype=np.int64) * prep422.STEP_US
        keep = np.isfinite(values)
        parts.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([series] * int(keep.sum()), dtype=pl.Int32),
                    "valid_time": pl.Series(times[keep]).cast(pl.Datetime("us", "UTC")),
                    "observed": pl.Series(values[keep], dtype=pl.Float64),
                }
            )
        )
    return pl.concat(parts), capacity


@dataclass
class Fold:
    """One fold's forecasts of every seed and the baselines, aligned on the same rows.

    Attributes:
        keys: The rows, sorted by series, origin, and valid time.
        observed: The cleaned observed share of capacity per row, NaN where there is no reading.
        quantiles: Each seed's 13 quantiles, shape (seeds, rows, 13), share of capacity.
        baselines: Each baseline's 13 quantiles, shape (rows, 13), NaN where it has no row.
        unsorted: The number of rows, per seed, whose quantiles are not in ascending order.
    """

    keys: pl.DataFrame
    observed: np.ndarray
    quantiles: np.ndarray
    baselines: dict[str, np.ndarray]
    unsorted: list[int]


def read_window(*, path: Path) -> pl.DataFrame:
    """Return a forecast file cut to the scored window, sorted by the keys, with 13 quantiles."""
    frame = k740score.scored_window(frame=pl.read_parquet(path))
    return frame.select(*KEYS, *mine.DELIVERY_COLUMNS).sort(KEYS)


def assert_same_rows(*, reference: pl.DataFrame, other: pl.DataFrame, what: str) -> None:
    """Raise unless two frames hold the same keys (an anti-join both ways), once each.

    Args:
        reference: The frame the others are compared with.
        other: The frame to compare.
        what: A label for the error message.

    Raises:
        IsolationError: If either anti-join is non-empty or either frame repeats a key.
    """
    left = reference.select(KEYS)
    right = other.select(KEYS)
    missing = left.join(right, on=KEYS, how="anti").height
    extra = right.join(left, on=KEYS, how="anti").height
    repeated = int(left.is_duplicated().sum()) + int(right.is_duplicated().sum())
    if missing or extra or repeated:
        msg = f"{what}: {missing} rows missing, {extra} extra, {repeated} repeated keys"
        raise k740.IsolationError(msg)


def load_fold(*, month: str, seeds: tuple[int, ...], truth: pl.DataFrame) -> Fold:
    """Read one fold's seeds and baselines, check them, and align them on one row set.

    Args:
        month: The fold, such as `2026-03`.
        seeds: The seeds to read.
        truth: The cleaned observed share of capacity.

    Returns:
        The fold's aligned forecasts and truth.

    Raises:
        IsolationError: If the seeds hold different rows, a quantile is not finite, a selection
            row comes from a fold after `LAST_SELECTION_FOLD`, or a row's origin is not in the
            fold's month.
    """
    frames = []
    for seed in seeds:
        path = seed_dir() / f"{month}_s{seed}.parquet"
        if not path.exists():
            msg = f"{path} is missing"
            raise k740.IsolationError(msg)
        frames.append(read_window(path=path))
    for seed, frame in zip(seeds[1:], frames[1:], strict=True):
        assert_same_rows(reference=frames[0], other=frame, what=f"{month} seed {seed}")
    keys = frames[0].select(KEYS).with_row_index("row")
    wrong_month = keys.filter(pl.col("power_fcst_init_time").dt.strftime("%Y-%m") != month).height
    if wrong_month:
        msg = f"{month}: {wrong_month} rows have an origin outside the fold's month"
        raise k740.IsolationError(msg)
    selected = keys.filter(pl.col("valid_time") < SELECTION_END_UTC).height
    if selected and month > LAST_SELECTION_FOLD:
        msg = f"{month}: {selected} selection rows come from a fold after {LAST_SELECTION_FOLD}"
        raise k740.IsolationError(msg)
    joined = keys.join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    quantiles = np.stack([f.select(mine.DELIVERY_COLUMNS).to_numpy() for f in frames])
    if not np.isfinite(quantiles).all():
        msg = f"{month}: a quantile is missing or not finite"
        raise k740.IsolationError(msg)
    unsorted = [
        int((np.diff(quantiles[i], axis=1) < 0).any(axis=1).sum()) for i in range(len(seeds))
    ]
    baselines = {}
    for name in BASELINES:
        base = read_window(path=mine.E740_BASELINES / name / f"{month}.parquet")
        aligned = keys.join(base, on=KEYS, how="left", validate="1:1").sort("row")
        baselines[name] = aligned.select(mine.DELIVERY_COLUMNS).to_numpy().astype(np.float64)
    return Fold(
        keys=keys.drop("row"),
        observed=observed,
        quantiles=quantiles,
        baselines=baselines,
        unsorted=unsorted,
    )


def row_metrics(*, q: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Return the per-row scores of 13-level forecasts, in points of capacity.

    Args:
        q: The 13 quantiles per row, shape (rows, 13), share of capacity.
        y: The observed share of capacity per row.

    Returns:
        Each column of `SCORE_COLUMNS` as an array over the rows.
    """
    diff = y[:, None] - q
    loss = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
    column = {name: i for i, name in enumerate(mine.DELIVERY_COLUMNS)}
    median_error = (q[:, column["q50"]] - y) * 100
    out: dict[str, np.ndarray] = {
        "crps13": 2 * loss.mean(axis=1) * 100,
        "abs_err": np.abs(median_error),
        "err": median_error,
        "in90": ((y >= q[:, column["q05"]]) & (y <= q[:, column["q95"]])).astype(np.float64),
        "below_q01": (y < q[:, column["q01"]]).astype(np.float64),
        "below_q05": (y < q[:, column["q05"]]).astype(np.float64),
        "above_q95": (y > q[:, column["q95"]]).astype(np.float64),
        "above_q99": (y > q[:, column["q99"]]).astype(np.float64),
    }
    for name in TAIL_COLUMNS:
        out[f"pinball_{name}"] = loss[:, column[name]] * 100
    return out


def combo_pass(
    *, q: np.ndarray, y: np.ndarray, seeds: tuple[int, ...]
) -> tuple[list[dict[str, Any]], dict[int, dict[str, np.ndarray]]]:
    """Score the average of every combination of seeds, in chunks, sorting each average's quantiles.

    Args:
        q: Each seed's quantiles, shape (seeds, rows, 13), as float64.
        y: The observed share of capacity per row.
        seeds: The seeds, in the order of `q`'s first axis.

    Returns:
        Each combination's label, size, and row-ordered CRPS (a list of dicts with the key
        `crps`), and for each size in `MEAN_SIZES` the mean over combinations of the CRPS and of
        the median's absolute error per row.
    """
    n_rows = q.shape[1]
    flat = q.reshape(len(seeds), -1)
    out: list[dict[str, Any]] = []
    means: dict[int, dict[str, np.ndarray]] = {}
    for size, combos in combos_of(seeds=seeds).items():
        crps_sum = np.zeros(n_rows)
        abs_sum = np.zeros(n_rows)
        for start in range(0, len(combos), CHUNK):
            chunk = combos[start : start + CHUNK]
            weights = np.zeros((len(chunk), len(seeds)))
            for row, combo in enumerate(chunk):
                weights[row, [seeds.index(s) for s in combo]] = 1 / size
            average = (weights @ flat).reshape(len(chunk), n_rows, 13)
            average.sort(axis=2)
            diff = y[None, :, None] - average
            loss = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
            crps = 2 * loss.mean(axis=2) * 100
            median = average[:, :, mine.DELIVERY_COLUMNS.index("q50")]
            crps_sum += crps.sum(axis=0)
            abs_sum += np.abs(median - y).sum(axis=0) * 100
            out.extend(
                {"combo": combo_label(combo=c), "size": size, "crps": crps[i]}
                for i, c in enumerate(chunk)
            )
        if size in MEAN_SIZES:
            means[size] = {"crps13": crps_sum / len(combos), "abs_err": abs_sum / len(combos)}
    return out, means


def model_table(
    *, keys: pl.DataFrame, model: str, metrics: dict[str, np.ndarray], selection: np.ndarray
) -> pl.DataFrame:
    """Return one model's per-row table: the keys, the selection flag, and the scores."""
    lead = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes() / 1440
    columns = {name: pl.Series(name, metrics[name], dtype=pl.Float32) for name in metrics}
    columns["crps13"] = pl.Series("crps13", metrics["crps13"], dtype=pl.Float64)
    return keys.with_columns(
        model=pl.lit(model),
        month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
        selection=pl.Series(selection),
        lead_days=lead.cast(pl.Float32),
        **columns,
    )


def edge_rows(*, keys: pl.DataFrame, values: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return the window-edge changes of each model's median (experiment 742's statistic).

    For each trajectory (series and origin), `change` at a half-hour is the absolute change of the
    median from the previous half-hour, in points of capacity. At the half-hour ending 09:30,
    12:30, and 15:30 UTC, at leads up to 144 hours, the edge excess is `change` there minus the
    mean of the `change` of the half-hours 30 minutes before and after.

    Args:
        keys: The rows of one series, sorted by origin and valid time.
        values: Each model's median in points of capacity (NaN where missing), per row.

    Returns:
        One row per model, origin, and edge, with `edge`, `neighbours`, `excess`, and `selection`.
    """
    series = keys["time_series_id"].to_numpy()
    origin = keys["power_fcst_init_time"].to_numpy()
    valid = keys["valid_time"].to_numpy()
    n_rows = len(keys)
    half_hour = np.timedelta64(30, "m")
    connected = np.zeros(n_rows, dtype=bool)
    connected[1:] = (
        (series[1:] == series[:-1])
        & (origin[1:] == origin[:-1])
        & (valid[1:] - valid[:-1] == half_hour)
    )
    minute = ((valid - valid.astype("datetime64[D]")) / np.timedelta64(1, "m")).astype(int)
    lead_hours = (valid - origin) / np.timedelta64(1, "h")
    at_edge = np.isin(minute, EDGE_ENDS) & (lead_hours <= EDGE_MAX_LEAD_HOURS) & connected
    at_edge[-1:] = False
    index = np.flatnonzero(at_edge)
    pieces = []
    for model, value in values.items():
        change = np.full(n_rows, np.nan)
        change[1:] = np.where(connected[1:], np.abs(value[1:] - value[:-1]), np.nan)
        edge, before, after = change[index], change[index - 1], change[index + 1]
        keep = np.isfinite(edge) & np.isfinite(before) & np.isfinite(after)
        neighbours = (before[keep] + after[keep]) / 2
        pieces.append(
            pl.DataFrame(
                {
                    "model": [model] * int(keep.sum()),
                    "time_series_id": pl.Series(series[index][keep], dtype=pl.Int32),
                    "power_fcst_init_time": pl.Series(origin[index][keep]).cast(
                        pl.Datetime("us", "UTC")
                    ),
                    "valid_time": pl.Series(valid[index][keep]).cast(pl.Datetime("us", "UTC")),
                    "edge_end": pl.Series(minute[index][keep], dtype=pl.Int32),
                    "edge": edge[keep],
                    "neighbours": neighbours,
                    "excess": edge[keep] - neighbours,
                }
            )
        )
    return pl.concat(pieces).with_columns(
        selection=pl.col("valid_time") < SELECTION_END_UTC,
        month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
    )


def score_series(
    *, fold: Fold, month: str, series: int, seeds: tuple[int, ...]
) -> tuple[list[pl.DataFrame], pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Score one series of a fold.

    Args:
        fold: The fold's aligned forecasts.
        month: The fold's month.
        series: The series to score.
        seeds: The seeds of the fold.

    Returns:
        The per-model row tables, the combination sums, the window-edge rows, and counts.
    """
    in_series = (fold.keys["time_series_id"] == series).to_numpy()
    scored = in_series & np.isfinite(fold.observed)
    keys = fold.keys.filter(pl.Series(scored))
    y = fold.observed[scored]
    selection = (keys["valid_time"] < SELECTION_END_UTC).to_numpy()
    q = fold.quantiles[:, scored, :].astype(np.float64)
    models: dict[str, np.ndarray] = {
        f"seed_{s}": np.sort(q[i], axis=1) for i, s in enumerate(seeds)
    }
    models["avg_all"] = np.sort(q.mean(axis=0), axis=1)
    if {0, 1} <= set(seeds):
        models["avg01"] = np.sort(q[[seeds.index(0), seeds.index(1)]].mean(axis=0), axis=1)
    tables = [
        model_table(keys=keys, model=name, metrics=row_metrics(q=value, y=y), selection=selection)
        for name, value in models.items()
    ]
    crps_rows, means = combo_pass(q=q, y=y, seeds=seeds)
    for size, scores in means.items():
        tables.append(
            model_table(keys=keys, model=f"mean_k{size}", metrics=scores, selection=selection)
        )
    for name, base in fold.baselines.items():
        have = np.isfinite(base[scored]).all(axis=1)
        sub = keys.filter(pl.Series(have))
        tables.append(
            model_table(
                keys=sub, model=name,
                metrics=row_metrics(q=base[scored][have].astype(np.float64), y=y[have]),
                selection=selection[have],
            )
        )  # fmt: skip
    combos = pl.DataFrame(
        {
            "time_series_id": pl.Series([series] * len(crps_rows), dtype=pl.Int32),
            "month": [month] * len(crps_rows),
            "combo": [r["combo"] for r in crps_rows],
            "size": pl.Series([r["size"] for r in crps_rows], dtype=pl.Int32),
            "sel_sum": [float(r["crps"][selection].sum()) for r in crps_rows],
            "sel_rows": [int(selection.sum())] * len(crps_rows),
            "all_sum": [float(r["crps"].sum()) for r in crps_rows],
            "all_rows": [len(y)] * len(crps_rows),
        }
    )
    # The edge statistic uses every forecast row of the series, with NaN where there is no reading.
    series_keys = fold.keys.filter(pl.Series(in_series))
    medians = {
        name: value[in_series, mine.DELIVERY_COLUMNS.index("q50")] * 100
        for name, value in {
            **{f"seed_{s}": fold.quantiles[i].astype(np.float64) for i, s in enumerate(seeds)},
            "avg_all": fold.quantiles.astype(np.float64).mean(axis=0),
            **fold.baselines,
        }.items()
    }
    if {0, 1} <= set(seeds):
        two = fold.quantiles[[seeds.index(0), seeds.index(1)]].astype(np.float64).mean(axis=0)
        medians["avg01"] = two[in_series, mine.DELIVERY_COLUMNS.index("q50")] * 100
    medians["observed"] = fold.observed[in_series] * 100
    edges = edge_rows(keys=series_keys, values=medians)
    counts = {
        "rows": int(in_series.sum()),
        "scored_rows": len(y),
        "selection_rows": int(selection.sum()),
        "baseline_rows": {
            n: int(np.isfinite(b[scored]).all(axis=1).sum()) for n, b in fold.baselines.items()
        },
    }
    return tables, combos, edges, counts


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file through a temporary name, so a crash leaves no half file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def score(*, months: list[str], seeds: tuple[int, ...]) -> None:
    """Score every fold and write the tables and `meta.json`.

    Args:
        months: The folds to score.
        seeds: The seeds to read.
    """
    check_roots()
    out = root() / "scores"
    before = k740.shared_listing()
    truth, capacity = truth_and_capacity()
    meta: dict[str, Any] = {
        "seeds": list(seeds), "months": months, "capacity_mw": capacity,
        "selection_end": mine.SELECTION_END, "folds": {},
    }  # fmt: skip
    for month in months:
        fold = load_fold(month=month, seeds=seeds, truth=truth)
        tables: list[pl.DataFrame] = []
        combos: list[pl.DataFrame] = []
        edges: list[pl.DataFrame] = []
        counts: dict[str, Any] = {}
        for series in mine.SERIES:
            series_tables, series_combos, series_edges, series_counts = score_series(
                fold=fold, month=month, series=series, seeds=seeds
            )
            tables.extend(series_tables)
            combos.append(series_combos)
            edges.append(series_edges)
            counts[str(series)] = series_counts
        write_atomic(
            frame=pl.concat(tables, how="diagonal"), target=out / "losses" / f"{month}.parquet"
        )
        write_atomic(frame=pl.concat(combos), target=out / "combos" / f"{month}.parquet")
        write_atomic(frame=pl.concat(edges), target=out / "edge" / f"{month}.parquet")
        meta["folds"][month] = {"counts": counts, "unsorted_rows_per_seed": fold.unsorted}
        print(
            f"{month}: scored {fold.keys.height:,} forecast rows of {len(seeds)} seeds", flush=True
        )
    meta["identical_rows_across_seeds"] = True
    meta["selection_rows_only_from_folds_to"] = LAST_SELECTION_FOLD
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the scorer under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=list(mine.MONTHS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.SEEDS))
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    raise SystemExit(
        k740.run_guarded(
            phase="score 750", arm="R", main=lambda: score(months=args.months, seeds=seeds)
        )
    )


if __name__ == "__main__":
    main()
