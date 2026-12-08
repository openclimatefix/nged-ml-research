# ruff: noqa: E501
"""Experiment 756: per-row losses and seed-jackknife sums of arm R and the four arms (CPU).

The scorer streams one fold at a time. For each fold it reads the forecasts of every seed of five
models at NGED's 13 delivery levels (share of effective capacity, native 09:00 UTC origin): arm R
(experiment 750's stored forecasts, seeds 0 to 9, read in place) and M0 to M3 (seeds 0 to 4). It
cuts each to the scored window and relabels the origin to 12:00 UTC, as experiment 740's scorer
does. Every model, arm R, and the two baselines are scored on the **intersection of their keys**
(series, origin, valid time); the rows that any model lacks go to `scores/dropped.parquet`, and the
predict script applies the same key rule.

Checks that stop the run: finite quantiles, and every selection row (valid time before
`SELECTION_END`) from a fold of 2026-06 or earlier. After the intersection every model and seed
holds identical keys by construction, and the scorer asserts it.

Output under `<data root>/scores/`:

- `losses/{month}.parquet`: one row per model, series, origin, and valid time, with the columns of
  experiment 753's scorer plus `lead_band` (0 to 4, the band of `LEAD_BANDS_DAYS`) and `slice`
  (`inside`, `after`, or `outside`, from the detector's onsets of the series). The models are
  `R_seed_0` to `R_seed_9`, `R_avg`, `M{k}_seed_0` to `M{k}_seed_4`, `M{k}_avg`, `climatology`, and
  `manual_heuristic`.
- `jack/{month}.parquet`: the delete-one-seed sums of each model's CRPS over the selection rows.
- `edge/{month}.parquet`: experiment 742's window-edge changes of the median.
- `seam/{month}.parquet`: the lead-day seam excess per model, series, and origin.
- `dropped.parquet` and `meta.json` (capacities, row counts, checks, peak resident memory).

Smoke mode (`E756_SMOKE=1`) reads the validation forecasts (`seed_preds13_val`) of fold 2026-03 for
the four arms only (no arm R, no baselines) and scores every row. Its numbers mean nothing.

Usage: python e00756_score.py [--months ...] [--seeds ...]

`--seeds` names the seeds of the four arms (arm R always reads its 10). The default is every seed of
`SEEDS`, and seed 0 in the smoke run. The timing gate passes `--seeds 0`.
"""

import argparse
import json
import os
import resource
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_level as level
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
BASELINES: Final[tuple[str, ...]] = ("climatology", "manual_heuristic")
SELECTION_END_UTC: Final[datetime] = datetime.fromisoformat(mine.SELECTION_END).replace(tzinfo=UTC)
LAST_SELECTION_FOLD: Final[str] = "2026-06"
MODEL_SEEDS: Final[dict[str, tuple[int, ...]]] = {
    "R": mine.CONTROL_SEEDS,
    **dict.fromkeys(mine.ARMS, mine.SEEDS),
}


def set_arm_seeds(*, seeds: tuple[int, ...]) -> None:
    """Score the four arms at `seeds` instead of `SEEDS` (arm R keeps its 10 seeds).

    The timing gate scores seed 0 only, and the smoke run fits seed 0 only. The full scorer needs
    every seed of `SEEDS`, so the default stays `SEEDS` outside the smoke run.

    Args:
        seeds: The seeds every arm has forecast files for.

    Raises:
        ValueError: If `seeds` is empty or holds a seed outside `SEEDS`.
    """
    if not seeds or not set(seeds) <= set(mine.SEEDS):
        msg = f"arm seeds {seeds} must be a non-empty subset of {mine.SEEDS}"
        raise ValueError(msg)
    for arm in mine.ARMS:
        MODEL_SEEDS[arm] = tuple(seeds)


class ScoringError(k740.IsolationError):
    """A scorer check failed (a missing key, a selection row from a later fold, a bad quantile)."""


def active_models() -> tuple[str, ...]:
    """Return the scored models: the four arms in smoke mode, else arm R and the four arms."""
    return mine.ARMS if mine.is_smoke() else ("R", *mine.ARMS)


def model_path(*, model: str, month: str, seed: int) -> Path:
    """Return the forecast file of one model, fold, and seed."""
    if model == "R":
        return mine.E750_SEED_PREDS13 / f"{month}_s{seed}.parquet"
    return mine.forecast_path(
        arm=model, fold=month, seed=seed, rows="validation" if mine.is_smoke() else "test"
    )


def onsets_by_series() -> dict[int, list[level.Onset]]:
    """Return the detected onsets of each series from `checks/onsets.parquet`.

    Returns:
        The onsets of each series id, in the file's order; every list is empty where the file is
        missing in a smoke run.

    Raises:
        ScoringError: The file is missing and the run is not a smoke run. A smoke run goes on with
            no onsets and prints a warning, because the inside and after slices are then empty.
    """
    path = mine.DATA_DIR / "checks" / "onsets.parquet"
    out: dict[int, list[level.Onset]] = {s: [] for s in mine.SERIES}
    if not path.exists():
        if not mine.is_smoke():
            msg = f"{path} is missing: the inside and after slices cannot be cut without onsets"
            raise ScoringError(msg)
        print(
            f"WARNING: {path} is missing; the inside and after slicing is skipped (smoke run)",
            flush=True,
        )
        return out
    seen: set[tuple[int, int]] = set()
    for row in pl.read_parquet(path).iter_rows(named=True):
        key = (int(row["time_series_id"]), int(row["onset_day"]))
        if key in seen:
            continue
        seen.add(key)
        out[int(row["time_series_id"])].append(
            level.Onset(
                day=int(row["onset_day"]), sign=int(row["sign"]),
                size=float(row["size_share_of_capacity"]),
            )
        )  # fmt: skip
    return out


def truth_and_capacity() -> tuple[pl.DataFrame, dict[int, float]]:
    """Return the cleaned truth and the capacities, with arm R's power installed under the chain."""
    os.environ["E00740_ROOT"] = str(mine.DATA_DIR / "chain")
    return s753.truth_and_capacity()


def common_keys(*, frames: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the keys that every frame holds, and the keys that some frame lacks.

    Args:
        frames: One frame of keys per model-and-seed label.

    Returns:
        The intersection of the keys, and a frame of every dropped key with the number of labels
        that held it.
    """
    stacked = pl.concat(
        [f.select(KEYS).unique().with_columns(held=pl.lit(1)) for f in frames.values()]
    )
    counts = stacked.group_by(KEYS).agg(pl.col("held").sum())
    n_labels = len(frames)
    keep = counts.filter(pl.col("held") == n_labels).select(KEYS).sort(KEYS)
    dropped = counts.filter(pl.col("held") < n_labels).with_columns(labels=pl.lit(n_labels))
    return keep, dropped


def check_selection_rows(*, keys: pl.DataFrame, month: str) -> None:
    """Raise if a selection row (valid time before the end) comes from a fold after 2026-06."""
    n = keys.filter(pl.col("valid_time") < SELECTION_END_UTC).height
    if n and month > LAST_SELECTION_FOLD:
        msg = f"{month}: {n} selection rows come from a fold after {LAST_SELECTION_FOLD}"
        raise ScoringError(msg)


def load_fold(
    *, month: str, truth: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, pl.DataFrame]:
    """Read one fold's models and baselines and align them on the intersection of their keys.

    Args:
        month: The fold.
        truth: The cleaned observed share of capacity.

    Returns:
        The aligned keys, each model's quantiles (seeds, rows, 13), each baseline's quantiles
        (rows, 13), the observed share per row (NaN where missing), and the dropped keys.

    Raises:
        ScoringError: If a file is missing, a quantile is not finite, or a selection row comes from
            a fold after 2026-06.
    """
    windows: dict[str, pl.DataFrame] = {}
    for model in active_models():
        for seed in MODEL_SEEDS[model]:
            path = model_path(model=model, month=month, seed=seed)
            if not path.exists():
                msg = f"{path} is missing"
                raise ScoringError(msg)
            windows[f"{model}_s{seed}"] = s753.read_window(path=path)
    if not mine.is_smoke():
        for name in BASELINES:
            windows[name] = s753.read_window(path=mine.E740_BASELINES / name / f"{month}.parquet")
    keys, dropped = common_keys(frames=windows)
    dropped = dropped.with_columns(month=pl.lit(month))
    check_selection_rows(keys=keys, month=month)
    indexed = keys.with_row_index("row")
    quantiles: dict[str, np.ndarray] = {}
    baselines: dict[str, np.ndarray] = {}
    for label, frame in windows.items():
        aligned = indexed.join(frame, on=KEYS, how="left", validate="1:1").sort("row")
        if aligned[mine.DELIVERY_COLUMNS[0]].null_count():
            msg = f"{month} {label}: a key of the intersection has no row"
            raise ScoringError(msg)
        values = aligned.select(mine.DELIVERY_COLUMNS).to_numpy().astype(np.float64)
        if not np.isfinite(values).all():
            msg = f"{month} {label}: a quantile is missing or not finite"
            raise ScoringError(msg)
        if label in BASELINES:
            baselines[label] = values
        else:
            model, seed = label.rsplit("_s", 1)
            stack = quantiles.setdefault(model, np.zeros((len(MODEL_SEEDS[model]), len(keys), 13)))
            stack[MODEL_SEEDS[model].index(int(seed))] = values
    joined = indexed.join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    return keys, quantiles, baselines, observed, dropped


def lead_band_of(*, lead_days: np.ndarray) -> np.ndarray:
    """Return the index of the lead band of each lead (days), -1 outside the bands."""
    band = np.full(len(lead_days), -1, dtype=np.int8)
    for i, (lo, hi) in enumerate(k740score.LEAD_BANDS_DAYS):
        band[(lead_days >= lo) & (lead_days < hi)] = i
    return band


def seam_rows(*, keys: pl.DataFrame, medians: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return the lead-day seam excess per model, series, and origin (points of capacity)."""
    series = keys["time_series_id"].to_numpy()
    origin = keys["power_fcst_init_time"].dt.epoch("us").to_numpy()
    valid = keys["valid_time"].to_numpy()
    out: list[dict[str, Any]] = []
    for s in mine.SERIES:
        for o in np.unique(origin[series == s]):
            rows = np.nonzero((series == s) & (origin == o))[0]
            if len(rows) != 672:
                continue
            for model, med in medians.items():
                value = level.seam_excess(median=med[rows][None, :] * 100, valid_time=valid[rows])
                out.append(
                    {
                        "model": model,
                        "time_series_id": int(s),
                        "origin_us": int(o),
                        "seam_excess": value,
                    }
                )
    return pl.DataFrame(out, schema_overrides={"time_series_id": pl.Int32})


def jack_frame(*, jacks: list[pl.DataFrame]) -> pl.DataFrame:
    """Return the jackknife rows, or an empty frame of the same columns when no row was made."""
    if jacks:
        return pl.concat(jacks)
    return pl.DataFrame(
        schema={
            "time_series_id": pl.Int32, "month": pl.String, "model": pl.String,
            "del_seed": pl.Int64, "selection_sum": pl.Float64, "selection_rows": pl.Int64,
        }
    )  # fmt: skip


def score_fold(
    *, month: str, truth: pl.DataFrame, onsets: dict[int, list[level.Onset]]
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Score one fold and return the loss rows, jackknife sums, edge rows, seam rows, dropped keys, counts."""
    keys, quantiles, baselines, observed, dropped = load_fold(month=month, truth=truth)
    tables: list[pl.DataFrame] = []
    jacks: list[pl.DataFrame] = []
    edges: list[pl.DataFrame] = []
    seams: list[pl.DataFrame] = []
    counts: dict[str, Any] = {"rows": keys.height, "dropped_keys": dropped.height}
    for series in mine.SERIES:
        in_series = (keys["time_series_id"] == series).to_numpy()
        scored = in_series & np.isfinite(observed)
        sub = keys.filter(pl.Series(scored))
        y = observed[scored]
        selection = (sub["valid_time"] < SELECTION_END_UTC).to_numpy()
        lead_days = (
            sub["valid_time"] - sub["power_fcst_init_time"]
        ).dt.total_minutes().to_numpy() / 1440
        band = lead_band_of(lead_days=lead_days)
        slices = level.slice_of(
            valid_us=sub["valid_time"].dt.epoch("us").to_numpy(), onsets=onsets[series]
        )
        models: dict[str, np.ndarray] = {}
        for name, stack in quantiles.items():
            q = stack[:, scored, :]
            seeds = MODEL_SEEDS[name]
            for i, seed in enumerate(seeds):
                models[f"{name}_seed_{seed}"] = np.sort(q[i], axis=1)
            models[f"{name}_avg"] = np.sort(q.mean(axis=0), axis=1)
            # The delete-one-seed jackknife needs at least 2 seeds; with 1 seed no row is written.
            for i, seed in enumerate(seeds if len(seeds) >= 2 else ()):
                rest = np.sort(np.delete(q, i, axis=0).mean(axis=0), axis=1)
                crps = s753.crps_of(q=rest, y=y)
                jacks.append(
                    pl.DataFrame(
                        {
                            "time_series_id": [series], "month": [month], "model": [name],
                            "del_seed": [seed],
                            "selection_sum": [float(crps[selection].sum())],
                            "selection_rows": [int(selection.sum())],
                        },
                        schema_overrides={"time_series_id": pl.Int32},
                    )
                )  # fmt: skip
        for name, base in baselines.items():
            models[name] = base[scored]
        for name, q in models.items():
            table = s753.model_table(
                keys=sub, model=name, metrics=s753.row_metrics(q=q, y=y), selection=selection
            )
            tables.append(table.with_columns(lead_band=pl.Series(band), slice=pl.Series(slices)))
        medians_all = {
            f"{name}_avg": np.sort(stack.mean(axis=0), axis=1)[
                in_series, mine.DELIVERY_COLUMNS.index("q50")
            ]
            for name, stack in quantiles.items()
        }
        series_keys = keys.filter(pl.Series(in_series))
        edges.append(
            s753.edge_rows(keys=series_keys, values={k: v * 100 for k, v in medians_all.items()})
        )
        seams.append(seam_rows(keys=series_keys, medians=medians_all))
        counts[str(series)] = {
            "scored_rows": int(scored.sum()),
            "selection_rows": int(selection.sum()),
        }
    return (
        pl.concat(tables, how="diagonal"), jack_frame(jacks=jacks), pl.concat(edges), pl.concat(seams),
        dropped, counts,
    )  # fmt: skip


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file through a temporary name."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def score(*, months: list[str]) -> None:
    """Score every fold and write the tables and `meta.json`."""
    out = mine.DATA_DIR / "scores"
    truth, capacity = truth_and_capacity()
    for series, value in mine.CAPACITY_MW.items():
        if abs(capacity[series] - value) > 0.05:
            msg = f"series {series}: capacity {capacity[series]} MW, the plan says {value}"
            raise ScoringError(msg)
    onsets = onsets_by_series()
    meta: dict[str, Any] = {
        "smoke": mine.is_smoke(), "months": months, "capacity_mw": capacity,
        "models": list(active_models()), "selection_end": mine.SELECTION_END,
        "onsets_per_series": {str(k): len(v) for k, v in onsets.items()}, "folds": {},
    }  # fmt: skip
    dropped_all = []
    for month in months:
        losses, jack, edge, seam, dropped, counts = score_fold(
            month=month, truth=truth, onsets=onsets
        )
        write_atomic(frame=losses, target=out / "losses" / f"{month}.parquet")
        write_atomic(frame=jack, target=out / "jack" / f"{month}.parquet")
        write_atomic(frame=edge, target=out / "edge" / f"{month}.parquet")
        write_atomic(frame=seam, target=out / "seam" / f"{month}.parquet")
        dropped_all.append(dropped)
        meta["folds"][month] = counts
        print(
            f"{month}: scored {counts['rows']:,} forecast rows, dropped {dropped.height:,} keys",
            flush=True,
        )
    write_atomic(frame=pl.concat(dropped_all, how="diagonal"), target=out / "dropped.parquet")
    meta["identical_keys_across_models_and_seeds_after_intersection"] = True
    meta["peak_resident_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    meta["arm_seeds"] = list(MODEL_SEEDS["M0"])
    mine.write_text_atomic(path=out / "meta.json", text=json.dumps(meta, indent=1))


def main() -> None:
    """Parse the arguments and run the scorer under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="the arms' seeds; default: seed 0 in the smoke run, else all of SEEDS",
    )  # fmt: skip
    args = parser.parse_args()
    seeds = tuple(args.seeds) if args.seeds else ((0,) if mine.is_smoke() else mine.SEEDS)
    set_arm_seeds(seeds=seeds)
    months = args.months or ([mine.SMOKE_FOLD] if mine.is_smoke() else list(mine.FOLDS))
    raise SystemExit(mine.run_guarded(phase="score", arm="-", main=lambda: score(months=months)))


if __name__ == "__main__":
    main()
