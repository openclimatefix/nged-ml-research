"""Experiment 755: per-row losses and seed-jackknife sums of the control and the S-cap arms (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E00740_ROOT` set to `<755 data>/S1` (`gpu.sh` does, with `E755_ARM=S1`), whose
`arm_R/inputs/observed.parquet` holds the cleaned readings with series 28's sign repaired.

The scorer reuses experiment 753's row metrics, window cut, edge statistic, and truth loader, and
writes the same table layout under `<755 root>/scores/`, so experiment 753's report functions read
it. The control `C` is experiment 753's stored arm S (seeds 0 to 9, 13 levels, read in place). The
arms are the S-cap arms whose paths entered (from `paths_frozen.ok`) and the stale-path arm SQ.
Models are named `C`, `SP`, `SV`, `SL`, and `SQ`; each has `{model}_seed_0` to `{model}_seed_9`
and `{model}_avg` (the sorted quantile average of the seeds), plus `climatology` and
`manual_heuristic` from experiment 740's stored baselines.

The scorer streams one model and seed at a time: a fold's forecast files are read one seed at a
time into one model's stack (10 seeds of one model, about 40 MB per fold), every metric of that
model is written, and the stack is freed before the next model is read. Checks, each of which
stops the run: every seed of every model holds the same rows (an anti-join both ways), no quantile
is missing or non-finite, and every selection row (valid time before `SELECTION_END`) comes from a
fold of 2026-06 or earlier. A seed whose quantiles are not sorted is counted, and every average
is sorted before it is scored.

Every loss is in points of effective capacity (percent of capacity). The CRPS is 2 times the mean
pinball loss over the 13 delivery levels, times 100. Output tables: `losses/{month}.parquet`,
`jack/{month}.parquet` (delete-one-seed sums), `edge/{month}.parquet`, and `meta.json`.

Smoke mode (`E755_SMOKE=1`) reads the validation forecasts (`seed_preds13_val`) of the smoke
root's arms, with arm S1 as the control, for fold 2026-03 and seed 0. Its numbers exist to run the
code and mean nothing else.

Usage: python e00755_score.py [--months ...] [--seeds ...]
"""

import argparse
import json
from pathlib import Path
from typing import Any

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00755_scap_common as mine
import numpy as np
import polars as pl

SMOKE_MONTH: str = k740.SMOKE_MONTH
SMOKE_SEEDS: tuple[int, ...] = (0,)
SMOKE_CONTROL_ARM: str = "S1"
LEVELS: np.ndarray = np.array(mine.DELIVERY_LEVELS)


def scored_arms() -> tuple[str, ...]:
    """Return the S-cap arms to score.

    In a real run: the arms of the entering paths in `paths_frozen.ok`, then the stale-path arm SQ.
    In a smoke run: the smoke root's arms that hold validation forecasts.
    """
    if mine.is_smoke():
        return tuple(
            a for a in ("SP", "SV", "SL") if mine.seed_dir(arm=a, validation=True).is_dir()
        )
    paths, _ = mine.entering_paths_and_z()
    return (*(mine.ARM_OF_PATH[p] for p in paths), "SQ")


def model_dir(*, model: str) -> Path:
    """Return the folder of a model's 13-level forecasts (validation rows in a smoke run)."""
    if mine.is_smoke():
        arm = SMOKE_CONTROL_ARM if model == mine.CONTROL else model
        return mine.seed_dir(arm=arm, validation=True)
    return mine.model_dir(model=model)


def active_months() -> tuple[str, ...]:
    """Return the folds to read: the smoke fold in a smoke run, else all 12."""
    return (SMOKE_MONTH,) if mine.is_smoke() else mine.MONTHS


def active_seeds() -> tuple[int, ...]:
    """Return the seeds to read: the smoke seeds in a smoke run, else 0 to 9."""
    return SMOKE_SEEDS if mine.is_smoke() else mine.SEEDS


def check_roots() -> None:
    """Refuse to run unless `E00740_ROOT` is arm S1's root, which holds the cleaned readings.

    Raises:
        IsolationError: If `E00740_ROOT` is unset or names another folder.
    """
    if k740.experiment_root().resolve() != mine.arm_dir(arm="S1").resolve():
        msg = f"E00740_ROOT is {k740.experiment_root()}, not arm S1's root {mine.arm_dir(arm='S1')}"
        raise k740.IsolationError(msg)


def read_stack(
    *, model: str, month: str, seeds: tuple[int, ...], reference: pl.DataFrame
) -> tuple[np.ndarray, list[int]]:
    """Read one model's seeds one at a time into a stack on the reference rows.

    Args:
        model: The model's name (`C` or an S-cap arm).
        month: The fold.
        seeds: The seeds to read.
        reference: The fold's reference rows (the control's seed 0), sorted by the keys.

    Returns:
        The quantiles, shape (seeds, rows, 13), as a share of capacity, and per seed the number of
        rows whose quantiles are not in ascending order.

    Raises:
        IsolationError: If a file is missing, holds other rows than the reference, or holds a
            quantile that is missing or not finite.
    """
    stack = np.empty((len(seeds), reference.height, len(mine.DELIVERY_COLUMNS)), dtype=np.float64)
    unsorted: list[int] = []
    for i, seed in enumerate(seeds):
        path = model_dir(model=model) / f"{month}_s{seed}.parquet"
        if not path.exists():
            msg = f"{path} is missing"
            raise k740.IsolationError(msg)
        frame = s753.read_window(path=path)
        s753.assert_same_rows(reference=reference, other=frame, what=f"{month} {model} seed {seed}")
        values = frame.select(mine.DELIVERY_COLUMNS).to_numpy()
        if not np.isfinite(values).all():
            msg = f"{month} {model} seed {seed}: a quantile is missing or not finite"
            raise k740.IsolationError(msg)
        stack[i] = values
        unsorted.append(int((np.diff(values, axis=1) < 0).any(axis=1).sum()))
    return stack, unsorted


def score_model(
    *,
    model: str,
    stack: np.ndarray,
    seeds: tuple[int, ...],
    keys: pl.DataFrame,
    observed: np.ndarray,
    series: int,
    month: str,
) -> tuple[list[pl.DataFrame], list[dict[str, Any]], np.ndarray]:
    """Score one model's seeds and average on one series of a fold.

    Args:
        model: The model's name.
        stack: The model's quantiles, shape (seeds, rows, 13), over the whole fold.
        seeds: The seeds of the stack.
        keys: The fold's rows.
        observed: The cleaned observed share of capacity per row, NaN where there is no reading.
        series: The series.
        month: The fold.

    Returns:
        The model's per-row tables on the series' scored rows, the delete-one-seed jackknife rows,
        and the median of the average on every row of the series (for the edge statistic).
    """
    in_series = (keys["time_series_id"] == series).to_numpy()
    scored = in_series & np.isfinite(observed)
    sub = keys.filter(pl.Series(scored))
    y = observed[scored]
    selection = (sub["valid_time"] < s753.SELECTION_END_UTC).to_numpy()
    lead = (sub["valid_time"] - sub["power_fcst_init_time"]).dt.total_minutes().to_numpy()
    primary = (lead > 0) & (lead <= s753.PRIMARY_MAX_DAYS * 1440)
    q = stack[:, scored, :]
    tables: list[pl.DataFrame] = []
    jack: list[dict[str, Any]] = []
    for i, seed in enumerate(seeds):
        tables.append(
            s753.model_table(
                keys=sub,
                model=f"{model}_seed_{seed}",
                metrics=s753.row_metrics(q=np.sort(q[i], axis=1), y=y),
                selection=selection,
            )
        )
        rest = np.sort(np.delete(q, i, axis=0).mean(axis=0), axis=1)
        crps = s753.crps_of(q=rest, y=y)
        jack.append(
            {
                "time_series_id": series,
                "month": month,
                "model": model,
                "del_seed": seed,
                "primary_selection_sum": float(crps[selection & primary].sum()),
                "primary_selection_rows": int((selection & primary).sum()),
                "selection_sum": float(crps[selection].sum()),
                "selection_rows": int(selection.sum()),
            }
        )
    average = np.sort(q.mean(axis=0), axis=1)
    tables.append(
        s753.model_table(
            keys=sub,
            model=f"{model}_avg",
            metrics=s753.row_metrics(q=average, y=y),
            selection=selection,
        )
    )
    median = mine.DELIVERY_COLUMNS.index("q50")
    full_median = np.sort(stack.mean(axis=0), axis=1)[in_series, median] * 100
    return tables, jack, full_median


def fold_inputs(
    *, month: str, seed: int, truth: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Return a fold's reference rows, keys, observed share of capacity, and baselines.

    Args:
        month: The fold.
        seed: The control seed whose rows are the reference.
        truth: The cleaned observed share of capacity.

    Returns:
        The reference frame, the rows' keys, the observed value per row (NaN where there is no
        reading), and each baseline's 13 quantiles per row (NaN where it has no row; none in a
        smoke run).

    Raises:
        IsolationError: If a selection row comes from a fold after 2026-06, or a row's origin is
            outside the fold's month.
    """
    reference = s753.read_window(path=model_dir(model=mine.CONTROL) / f"{month}_s{seed}.parquet")
    keys = reference.select(s753.KEYS).with_row_index("row")
    wrong = keys.filter(pl.col("power_fcst_init_time").dt.strftime("%Y-%m") != month).height
    if wrong and not mine.is_smoke():
        msg = f"{month}: {wrong} rows have an origin outside the fold's month"
        raise k740.IsolationError(msg)
    selected = keys.filter(pl.col("valid_time") < s753.SELECTION_END_UTC).height
    if selected and month > s753.LAST_SELECTION_FOLD:
        msg = (
            f"{month}: {selected} selection rows come from a fold after {s753.LAST_SELECTION_FOLD}"
        )
        raise k740.IsolationError(msg)
    joined = keys.join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    baselines: dict[str, np.ndarray] = {}
    if not mine.is_smoke():
        for name in s753.BASELINES:
            base = s753.read_window(path=mine.E740_BASELINES / name / f"{month}.parquet")
            aligned = keys.join(base, on=s753.KEYS, how="left", validate="1:1").sort("row")
            baselines[name] = aligned.select(mine.DELIVERY_COLUMNS).to_numpy().astype(np.float64)
    return reference, keys.drop("row"), observed, baselines


def mean_fold(
    *, month: str, seeds: tuple[int, ...], truth: pl.DataFrame, arms: tuple[str, ...]
) -> s753.Fold:
    """Return a fold whose model stacks hold one row of seed-mean quantiles (for the checks).

    Each model's seeds are read one at a time and averaged, so only one model's stack is in
    memory. Experiment 753's check readouts take the mean over the stack's first axis, so a stack
    of one mean gives the same sorted average.

    Args:
        month: The fold.
        seeds: The seeds to read.
        truth: The cleaned observed share of capacity.
        arms: The S-cap arms to read beside the control.

    Returns:
        The fold, with `quantiles[model]` of shape (1, rows, 13).
    """
    reference, keys, observed, baselines = fold_inputs(month=month, seed=seeds[0], truth=truth)
    quantiles: dict[str, np.ndarray] = {}
    unsorted: dict[str, list[int]] = {}
    for model in (mine.CONTROL, *arms):
        stack, unsorted[model] = read_stack(
            model=model, month=month, seeds=seeds, reference=reference
        )
        quantiles[model] = stack.mean(axis=0)[None]
        del stack
    return s753.Fold(
        keys=keys, observed=observed, quantiles=quantiles, baselines=baselines, unsorted=unsorted
    )


def score_fold(
    *, month: str, seeds: tuple[int, ...], truth: pl.DataFrame, arms: tuple[str, ...]
) -> dict[str, Any]:
    """Score one fold, one model at a time, and write the fold's three tables.

    Args:
        month: The fold.
        seeds: The seeds to read.
        truth: The cleaned observed share of capacity.
        arms: The S-cap arms to score beside the control.

    Returns:
        The fold's counts and the number of unsorted rows per model and seed.

    Raises:
        IsolationError: If a model holds other rows, or a selection row comes from a fold after
            2026-06, or a row's origin is outside the fold's month.
    """
    reference, keys, observed, baselines = fold_inputs(month=month, seed=seeds[0], truth=truth)
    tables: list[pl.DataFrame] = []
    jacks: list[pl.DataFrame] = []
    medians: dict[int, dict[str, np.ndarray]] = {s: {} for s in mine.SERIES}
    unsorted: dict[str, list[int]] = {}
    for model in (mine.CONTROL, *arms):
        stack, unsorted[model] = read_stack(
            model=model, month=month, seeds=seeds, reference=reference
        )
        for series in mine.SERIES:
            model_tables, jack, median = score_model(
                model=model,
                stack=stack,
                seeds=seeds,
                keys=keys,
                observed=observed,
                series=series,
                month=month,
            )
            tables.extend(model_tables)
            jacks.append(pl.DataFrame(jack, schema_overrides={"time_series_id": pl.Int32}))
            medians[series][f"{model}_avg"] = median
        del stack
    counts: dict[str, Any] = {}
    edges: list[pl.DataFrame] = []
    median_column = mine.DELIVERY_COLUMNS.index("q50")
    for series in mine.SERIES:
        in_series = (keys["time_series_id"] == series).to_numpy()
        scored = in_series & np.isfinite(observed)
        selection = (keys["valid_time"] < s753.SELECTION_END_UTC).to_numpy()
        for name, base in baselines.items():
            have = np.isfinite(base[scored]).all(axis=1)
            sub = keys.filter(pl.Series(scored)).filter(pl.Series(have))
            y = observed[scored][have]
            tables.append(
                s753.model_table(
                    keys=sub,
                    model=name,
                    metrics=s753.row_metrics(q=base[scored][have].astype(np.float64), y=y),
                    selection=selection[scored][have],
                )
            )
            medians[series][name] = base[in_series, median_column] * 100
        medians[series]["observed"] = observed[in_series] * 100
        edges.append(s753.edge_rows(keys=keys.filter(pl.Series(in_series)), values=medians[series]))
        counts[str(series)] = {
            "rows": int(in_series.sum()),
            "scored_rows": int(scored.sum()),
            "selection_rows": int((scored & selection).sum()),
        }
    out = mine.top_root() / "scores"
    s753.write_atomic(
        frame=pl.concat(tables, how="diagonal"), target=out / "losses" / f"{month}.parquet"
    )
    s753.write_atomic(frame=pl.concat(jacks), target=out / "jack" / f"{month}.parquet")
    s753.write_atomic(frame=pl.concat(edges), target=out / "edge" / f"{month}.parquet")
    return {"counts": counts, "unsorted_rows_per_seed": unsorted}


def score(*, months: tuple[str, ...], seeds: tuple[int, ...]) -> None:
    """Score every fold and write `meta.json`."""
    mine.bind_753_root()
    check_roots()
    arms = scored_arms()
    before = k740.shared_listing()
    truth, capacity = s753.truth_and_capacity()
    meta: dict[str, Any] = {
        "smoke": mine.is_smoke(),
        "seeds": list(seeds),
        "months": list(months),
        "capacity_mw": capacity,
        "models": [mine.CONTROL, *arms],
        "control": str(model_dir(model=mine.CONTROL)),
        "selection_end": mine.SELECTION_END,
        "primary_max_lead_days": s753.PRIMARY_MAX_DAYS,
        "folds": {},
    }
    for month in months:
        meta["folds"][month] = score_fold(month=month, seeds=seeds, truth=truth, arms=arms)
        print(
            f"{month}: scored {len(arms) + 1} models of {len(seeds)} seeds, one model at a time",
            flush=True,
        )
    meta["identical_rows_across_models_and_seeds"] = True
    meta["selection_rows_only_from_folds_to"] = s753.LAST_SELECTION_FOLD
    out = mine.top_root() / "scores"
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the scorer under experiment 740's failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=list(active_months()))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(active_seeds()))
    args = parser.parse_args()
    raise SystemExit(
        k740.run_guarded(
            phase="score 755",
            arm="S1",
            main=lambda: score(months=tuple(args.months), seeds=tuple(args.seeds)),
        )
    )


if __name__ == "__main__":
    main()
