"""Experiment 753: per-row losses and seed-jackknife sums of the control and arms X and S (CPU).

The scorer streams one fold at a time. For each fold it reads the forecasts of every seed of three
models at NGED's 13 delivery levels (share of effective capacity, native 09:00 UTC origin), cuts
each to the scored window (the 672 half-hours from 12:00 UTC on the origin day, 3 hours after the
native origin, for 14 days), and relabels the origin to 12:00 UTC, exactly as experiment 740's
scorer does. The models are the control `C` (experiment 750's stored arm R, read in place), arm `X`
(the PV_Live auxiliary target), and arm `S` (the clipped solar column). The truth is experiment
740's `cleaned_truth` under arm R, read through `E00740_ROOT` (which `gpu.sh` sets to arm X's root,
whose `arm_R/inputs/observed.parquet` the fit chain builds).

Checks, each of which stops the run: every seed of every model holds the same rows (an anti-join
both ways), no quantile is missing or non-finite, and every selection row (valid time before
`SELECTION_END`) comes from a fold of 2026-06 or earlier. A seed whose quantiles are not sorted is
counted, and then every average is sorted before it is scored, as production sorts its average.

Every loss is in points of effective capacity (percent of capacity). The CRPS is 2 times the mean
pinball loss over the 13 delivery levels, times 100. A row is a *primary row* when its lead from the
12:00 UTC origin is above 0 and at most 5 days, and a *selection row* when its valid time is before
`SELECTION_END`. Output, under `<top root>/scores/`:

- `losses/{month}.parquet`: one row per model, series, origin, and valid time. The models are
  `{C,X,S}_seed_0` to `{C,X,S}_seed_9`, `{C,X,S}_avg` (the sorted quantile average of the 10 seeds),
  `climatology`, and `manual_heuristic`. Columns: `crps13`, `abs_err`, `err` (median minus
  observed), the 90% interval coverage `in90`, the tail shares `below_q01`, `below_q05`,
  `above_q95`, `above_q99`, and `pinball_q01`, `pinball_q05`, `pinball_q95`, `pinball_q99`, and the
  flags `selection` and `primary`.
- `jack/{month}.parquet`: for each series, model, and left-out seed, the sum over the fold's
  primary selection rows (and over its selection rows) of the CRPS of the 9-seed average without
  that seed, which feeds the delete-one-seed jackknife.
- `edge/{month}.parquet`: the window-edge changes of the median (experiment 742's statistic).
- `meta.json`: capacities, row counts per fold, and the results of the checks.

Smoke mode (`E753_SMOKE=1`, see `e00753_common.py`) reads the validation forecasts
(`seed_preds13_val`) of fold 2026-03, seeds 0 and 9, of arms X and S and of the smoke run's own arm
R, which stands in for the control. It scores every validation row, skips the baselines (the
stored ones cover only test rows), and skips the checks that tie a fold to its test month. Its
numbers exist to run the code and mean nothing else.

Usage: python e00753_score.py [--months ...] [--seeds ...]
"""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00753_common as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
LEVELS: Final[np.ndarray] = np.array(mine.DELIVERY_LEVELS)
LEAD_BANDS_DAYS: Final[tuple[tuple[int, int], ...]] = k740score.LEAD_BANDS_DAYS
MODELS: Final[tuple[str, ...]] = ("C", "X", "S")
"""The control (experiment 750's arm R), arm X, and arm S."""
PRIMARY_MAX_DAYS: Final[float] = 5.0
EDGE_ENDS: Final[tuple[int, ...]] = (9 * 60 + 30, 12 * 60 + 30, 15 * 60 + 30)
"""Experiment 742's edges: the half-hours ending 09:30, 12:30, and 15:30 UTC, in minutes."""
EDGE_MAX_LEAD_HOURS: Final[float] = 144.0
LAST_SELECTION_FOLD: Final[str] = "2026-06"
SELECTION_END_UTC: Final[datetime] = datetime.fromisoformat(mine.SELECTION_END).replace(tzinfo=UTC)
BASELINES: Final[tuple[str, ...]] = ("climatology", "manual_heuristic")
TAIL_COLUMNS: Final[tuple[str, ...]] = ("q01", "q05", "q95", "q99")
SCORE_COLUMNS: Final[tuple[str, ...]] = (
    "crps13",
    "abs_err",
    "err",
    "in90",
    "below_q01",
    "below_q05",
    "above_q95",
    "above_q99",
    "pinball_q01",
    "pinball_q05",
    "pinball_q95",
    "pinball_q99",
)


def root() -> Path:
    """Return the folder that holds the arms: `E753_ROOT`, or the data folder."""
    return mine.top_root()


def model_dir(*, model: str) -> Path:
    """Return the folder of a model's 13-level forecasts.

    In smoke mode the control is the smoke run's arm R, and every folder holds validation rows.
    """
    if mine.is_smoke():
        arm = mine.SMOKE_CONTROL_ARM if model == "C" else model
        return mine.seed_dir(arm=arm, validation=True)
    if model == "C":
        return mine.E750_SEED_PREDS13
    return mine.seed_dir(arm=model)


def active_baselines() -> tuple[str, ...]:
    """Return the scored baselines: none in smoke mode, which holds no validation baselines."""
    return () if mine.is_smoke() else BASELINES


def check_roots() -> None:
    """Refuse to run unless experiment 740's `E00740_ROOT` is arm X's root.

    Raises:
        IsolationError: If `E00740_ROOT` is unset or names another folder.
    """
    if k740.experiment_root().resolve() != mine.arm_dir(arm="X").resolve():
        msg = f"E00740_ROOT is {k740.experiment_root()}, not arm X's root {mine.arm_dir(arm='X')}"
        raise k740.IsolationError(msg)


def truth_and_capacity() -> tuple[pl.DataFrame, dict[int, float]]:
    """Install arm R's power under arm X's root and return the cleaned truth and capacities.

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
    """One fold's forecasts of every model and seed and the baselines, on the same rows.

    Attributes:
        keys: The rows, sorted by series, origin, and valid time.
        observed: The cleaned observed share of capacity per row, NaN where there is no reading.
        quantiles: Each model's seeds' 13 quantiles, shape (seeds, rows, 13), share of capacity.
        baselines: Each baseline's 13 quantiles, shape (rows, 13), NaN where it has no row.
        unsorted: For each model, the rows per seed whose quantiles are not in ascending order.
    """

    keys: pl.DataFrame
    observed: np.ndarray
    quantiles: dict[str, np.ndarray]
    baselines: dict[str, np.ndarray]
    unsorted: dict[str, list[int]]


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
    """Read one fold's models and baselines, check them, and align them on one row set.

    Args:
        month: The fold, such as `2026-03`.
        seeds: The seeds to read.
        truth: The cleaned observed share of capacity.

    Returns:
        The fold's aligned forecasts and truth.

    Raises:
        IsolationError: If a model or seed holds different rows, a quantile is not finite, a
            selection row comes from a fold after `LAST_SELECTION_FOLD`, or a row's origin is not
            in the fold's month.
    """
    frames: dict[str, list[pl.DataFrame]] = {}
    for model in MODELS:
        frames[model] = []
        for seed in seeds:
            path = model_dir(model=model) / f"{month}_s{seed}.parquet"
            if not path.exists():
                msg = f"{path} is missing"
                raise k740.IsolationError(msg)
            frames[model].append(read_window(path=path))
    reference = frames["C"][0]
    for model, parts in frames.items():
        for seed, frame in zip(seeds, parts, strict=True):
            assert_same_rows(reference=reference, other=frame, what=f"{month} {model} seed {seed}")
    keys = reference.select(KEYS).with_row_index("row")
    wrong_month = keys.filter(pl.col("power_fcst_init_time").dt.strftime("%Y-%m") != month).height
    if wrong_month and not mine.is_smoke():
        msg = f"{month}: {wrong_month} rows have an origin outside the fold's month"
        raise k740.IsolationError(msg)
    selected = keys.filter(pl.col("valid_time") < SELECTION_END_UTC).height
    if selected and month > LAST_SELECTION_FOLD:
        msg = f"{month}: {selected} selection rows come from a fold after {LAST_SELECTION_FOLD}"
        raise k740.IsolationError(msg)
    joined = keys.join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    quantiles = {
        model: np.stack([f.select(mine.DELIVERY_COLUMNS).to_numpy() for f in parts])
        for model, parts in frames.items()
    }
    unsorted = {}
    for model, q in quantiles.items():
        if not np.isfinite(q).all():
            msg = f"{month} {model}: a quantile is missing or not finite"
            raise k740.IsolationError(msg)
        unsorted[model] = [
            int((np.diff(q[i], axis=1) < 0).any(axis=1).sum()) for i in range(len(seeds))
        ]
    baselines = {}
    for name in active_baselines():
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


def crps_of(*, q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return each row's 13-level CRPS in points of capacity."""
    diff = y[:, None] - q
    loss = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
    return 2 * loss.mean(axis=1) * 100


def model_table(
    *, keys: pl.DataFrame, model: str, metrics: dict[str, np.ndarray], selection: np.ndarray
) -> pl.DataFrame:
    """Return one model's per-row table: the keys, the flags, the lead, and the scores."""
    lead_minutes = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes()
    columns = {name: pl.Series(name, metrics[name], dtype=pl.Float32) for name in metrics}
    columns["crps13"] = pl.Series("crps13", metrics["crps13"], dtype=pl.Float64)
    return keys.with_columns(
        model=pl.lit(model),
        month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
        selection=pl.Series(selection),
        primary=pl.Series((lead_minutes > 0) & (lead_minutes <= PRIMARY_MAX_DAYS * 1440)),
        lead_days=(lead_minutes / 1440).cast(pl.Float32),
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
        The per-model row tables, the jackknife sums, the window-edge rows, and counts.
    """
    in_series = (fold.keys["time_series_id"] == series).to_numpy()
    scored = in_series & np.isfinite(fold.observed)
    keys = fold.keys.filter(pl.Series(scored))
    y = fold.observed[scored]
    selection = (keys["valid_time"] < SELECTION_END_UTC).to_numpy()
    lead_minutes = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes().to_numpy()
    primary = (lead_minutes > 0) & (lead_minutes <= PRIMARY_MAX_DAYS * 1440)
    models: dict[str, np.ndarray] = {}
    jack_rows: list[dict[str, Any]] = []
    for name, stack in fold.quantiles.items():
        q = stack[:, scored, :].astype(np.float64)
        for i, seed in enumerate(seeds):
            models[f"{name}_seed_{seed}"] = np.sort(q[i], axis=1)
        models[f"{name}_avg"] = np.sort(q.mean(axis=0), axis=1)
        for i, seed in enumerate(seeds):
            rest = np.sort(np.delete(q, i, axis=0).mean(axis=0), axis=1)
            crps = crps_of(q=rest, y=y)
            jack_rows.append(
                {
                    "time_series_id": series,
                    "month": month,
                    "model": name,
                    "del_seed": seed,
                    "primary_selection_sum": float(crps[selection & primary].sum()),
                    "primary_selection_rows": int((selection & primary).sum()),
                    "selection_sum": float(crps[selection].sum()),
                    "selection_rows": int(selection.sum()),
                }
            )
    tables = [
        model_table(keys=keys, model=name, metrics=row_metrics(q=value, y=y), selection=selection)
        for name, value in models.items()
    ]
    for name, base in fold.baselines.items():
        have = np.isfinite(base[scored]).all(axis=1)
        sub = keys.filter(pl.Series(have))
        tables.append(
            model_table(
                keys=sub,
                model=name,
                metrics=row_metrics(q=base[scored][have].astype(np.float64), y=y[have]),
                selection=selection[have],
            )
        )
    jack = pl.DataFrame(jack_rows, schema_overrides={"time_series_id": pl.Int32})
    # The edge statistic uses every forecast row of the series, with NaN where there is no reading.
    series_keys = fold.keys.filter(pl.Series(in_series))
    median = mine.DELIVERY_COLUMNS.index("q50")
    medians = {
        f"{name}_avg": np.sort(stack.astype(np.float64).mean(axis=0), axis=1)[in_series, median]
        * 100
        for name, stack in fold.quantiles.items()
    }
    medians.update({name: value[in_series, median] * 100 for name, value in fold.baselines.items()})
    medians["observed"] = fold.observed[in_series] * 100
    edges = edge_rows(keys=series_keys, values=medians)
    counts = {
        "rows": int(in_series.sum()),
        "scored_rows": len(y),
        "selection_rows": int(selection.sum()),
        "primary_selection_rows": int((selection & primary).sum()),
        "baseline_rows": {
            n: int(np.isfinite(b[scored]).all(axis=1).sum()) for n, b in fold.baselines.items()
        },
    }
    return tables, jack, edges, counts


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
        "smoke": mine.is_smoke(),
        "seeds": list(seeds),
        "months": months,
        "capacity_mw": capacity,
        "models": list(MODELS),
        "selection_end": mine.SELECTION_END,
        "primary_max_lead_days": PRIMARY_MAX_DAYS,
        "control": str(model_dir(model="C")),
        "folds": {},
    }
    for month in months:
        fold = load_fold(month=month, seeds=seeds, truth=truth)
        tables: list[pl.DataFrame] = []
        jacks: list[pl.DataFrame] = []
        edges: list[pl.DataFrame] = []
        counts: dict[str, Any] = {}
        for series in mine.SERIES:
            series_tables, series_jack, series_edges, series_counts = score_series(
                fold=fold, month=month, series=series, seeds=seeds
            )
            tables.extend(series_tables)
            jacks.append(series_jack)
            edges.append(series_edges)
            counts[str(series)] = series_counts
        write_atomic(
            frame=pl.concat(tables, how="diagonal"), target=out / "losses" / f"{month}.parquet"
        )
        write_atomic(frame=pl.concat(jacks), target=out / "jack" / f"{month}.parquet")
        write_atomic(frame=pl.concat(edges), target=out / "edge" / f"{month}.parquet")
        meta["folds"][month] = {"counts": counts, "unsorted_rows_per_seed": fold.unsorted}
        print(
            f"{month}: scored {fold.keys.height:,} forecast rows of {len(seeds)} seeds of "
            f"{len(MODELS)} models",
            flush=True,
        )
    meta["identical_rows_across_models_and_seeds"] = True
    meta["selection_rows_only_from_folds_to"] = LAST_SELECTION_FOLD
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the scorer under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=list(mine.active_months()))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.active_seeds()))
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    raise SystemExit(
        k740.run_guarded(
            phase="score 753", arm="X", main=lambda: score(months=args.months, seeds=seeds)
        )
    )


if __name__ == "__main__":
    main()
