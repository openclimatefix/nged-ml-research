# ruff: noqa: E501
"""Experiment 770: per-row losses and seed-jackknife sums of arm R, the MSA arms, and the baselines (CPU).

The scorer streams one fold at a time. For each fold it reads the forecasts of every seed of arm R
(experiment 760's stored forecasts, seeds 0 to 9, read in place) and of the MSA arms (seeds 0 to 3),
cuts each to the scored window, and relabels the origin to 12:00 UTC (experiment 740's scorer).
**Every MSA arm is stitched with experiment 761's rule, per seed, before anything is scored**; arm R
and the two baselines are scored as stored. All models are scored on the **intersection of their
keys** (series, origin, valid time). A row whose truth is missing (a flagged half-hour) is dropped
from every model alike and counted per fold in `scores/dropped_truth.parquet`.

The development scorer refuses a sealed fold. `e00770_sealed.py` is the only caller that passes
`sealed=True`, and only after it has checked the sealed marker.

Output under `<data root>/scores/` (`scores/sealed/` for the sealed folds):

- `losses/{month}.parquet`: one row per model, series, origin, and valid time, with the columns of
  experiment 753's scorer. The models are `R_seed_0` to `R_seed_9`, `R_avg`, `{arm}_seed_{k}`,
  `{arm}_avg`, `climatology`, and `manual_heuristic`.
- `jack/{month}.parquet`: the delete-one-seed sums of each model's CRPS over the selection rows.
- `seam/{month}.parquet`: per model, series, and origin, the seam excess and the smoothness, before
  stitching (`raw_*`, MSA arms only) and as scored.
- `dropped.parquet` (keys some model lacks), `dropped_truth.parquet`, and `meta.json`.

Usage: python e00770_score.py [--months ...] [--arms ...] [--seeds ...]
"""

import argparse
import json
import resource
from pathlib import Path
from typing import Any, Final

import e00761_core as core  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_level as level
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
BASELINES: Final[tuple[str, ...]] = ("climatology", "manual_heuristic")
WINDOW: Final[int] = core.WINDOW
LEVELS: Final[np.ndarray] = np.array(core.LEVELS, dtype=np.float64)


class ScoringError(RuntimeError):
    """A scorer check failed (a missing file, a missing key, a bad quantile, a sealed fold)."""


def read_window(*, path: Path) -> pl.DataFrame:
    """Return a forecast file cut to the scored window, sorted by the keys, with 13 quantiles."""
    import e00740_score as k740score  # ty: ignore[unresolved-import]

    frame = k740score.scored_window(frame=pl.read_parquet(path))
    return frame.select(*KEYS, *mine.DELIVERY_COLUMNS).sort(KEYS)


def model_seeds(*, model: str, arm_seeds: tuple[int, ...]) -> tuple[int, ...]:
    """Return the seeds scored for a model: arm R's 10, or the arms' `arm_seeds`."""
    return mine.CONTROL_SEEDS if model == "R" else arm_seeds


def model_path(*, model: str, month: str, seed: int) -> Path:
    """Return the forecast file of one model, fold, and seed."""
    if model == "R":
        return mine.control_path(fold=month, seed=seed)
    return mine.forecast_path(arm=model, fold=month, seed=seed)


def capacity_and_truth() -> tuple[pl.DataFrame, dict[int, float]]:
    """Return experiment 760's cleaned truth and the capacities (MW) of the two series."""
    truth = pl.read_parquet(mine.E760_TRUTH).select("time_series_id", "valid_time", "observed")
    capacity = {int(k): float(v) for k, v in json.loads(mine.E760_CAPACITY.read_text()).items()}
    for series, value in mine.CAPACITY_MW.items():
        if abs(capacity[series] - value) > 0.05:
            msg = f"series {series}: capacity {capacity[series]} MW, the plan says {value}"
            raise ScoringError(msg)
    return truth, capacity


def common_keys(*, frames: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the keys that every frame holds, and the keys that some frame lacks."""
    stacked = pl.concat(
        [f.select(KEYS).unique().with_columns(held=pl.lit(1)) for f in frames.values()]
    )
    counts = stacked.group_by(KEYS).agg(pl.col("held").sum())
    n_labels = len(frames)
    keep = counts.filter(pl.col("held") == n_labels).select(KEYS).sort(KEYS)
    dropped = counts.filter(pl.col("held") < n_labels).with_columns(labels=pl.lit(n_labels))
    return keep, dropped


def window_index(*, keys: pl.DataFrame) -> dict[tuple[int, int], np.ndarray]:
    """Return the row indices of every complete 672-half-hour window, by (series, origin)."""
    series = keys["time_series_id"].to_numpy()
    origin = keys["power_fcst_init_time"].dt.epoch("us").to_numpy()
    valid = keys["valid_time"].dt.epoch("us").to_numpy()
    out: dict[tuple[int, int], np.ndarray] = {}
    for s in np.unique(series):
        for o in np.unique(origin[series == s]):
            rows = np.nonzero((series == s) & (origin == o))[0]
            if len(rows) == WINDOW and bool((np.diff(valid[rows]) == 1_800_000_000).all()):
                out[(int(s), int(o))] = rows
    return out


def stitch_rows(*, q: np.ndarray, windows: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """Stitch every complete window of `q` (rows, 13) with experiment 761's rule; others stay as they are."""
    out = q.copy()
    if not windows:
        return out
    index = np.stack(list(windows.values()))  # (n, 672)
    out[index] = core.stitch(q=q[index])
    return out


def seam_rows(
    *,
    keys: pl.DataFrame,
    medians: dict[str, np.ndarray],
    windows: dict[tuple[int, int], np.ndarray],
) -> pl.DataFrame:
    """Return the seam excess and the smoothness per model, series, and origin (points of capacity)."""
    valid = keys["valid_time"]
    minute = (valid.dt.hour().cast(pl.Int64) * 60 + valid.dt.minute().cast(pl.Int64)).to_numpy()
    out: list[dict[str, Any]] = []
    for (series, origin), rows in windows.items():
        for model, med in medians.items():
            window = med[rows][None, :] * 100
            out.append(
                {
                    "model": model, "time_series_id": series, "origin_us": origin,
                    "seam_excess": level.seam_excess(median=window, valid_minute=minute[rows]),
                    "smoothness": level.smoothness(median=window),
                }
            )  # fmt: skip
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


def load_fold(
    *, month: str, arms: tuple[str, ...], arm_seeds: tuple[int, ...], truth: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, pl.DataFrame, dict[str, tuple[int, ...]], dict[str, list[int]]]:  # fmt: skip
    """Read one fold's models and baselines and align them on the intersection of their keys.

    The windows are not cut at the fold's valid-time limit here: stitching needs the whole
    672-half-hour window, so `score_fold` stitches first and cuts afterwards.

    Args:
        month: The fold.
        arms: The arms to read.
        arm_seeds: The seeds of the MSA arms.
        truth: The observed values.

    Returns:
        The aligned keys, each model's quantiles (seeds present, rows, 13), each baseline's
        quantiles (rows, 13), the observed share per row (NaN where missing), the keys some model
        lacks, the seeds present per model, and the MSA seeds whose forecast file is missing.

    Raises:
        ScoringError: If a file of arm R or a baseline is missing, or a quantile is not finite.
            A missing file of an MSA arm is recorded instead, and `min_seeds_per_fold` decides the
            verdict from the seeds that are present.
    """
    windows: dict[str, pl.DataFrame] = {}
    present: dict[str, tuple[int, ...]] = {}
    absent: dict[str, list[int]] = {}
    for model in ("R", *arms):
        have = []
        for seed in model_seeds(model=model, arm_seeds=arm_seeds):
            path = model_path(model=model, month=month, seed=seed)
            if not path.exists():
                if model == "R":
                    msg = f"{path} is missing"
                    raise ScoringError(msg)
                absent.setdefault(model, []).append(seed)
                continue
            windows[f"{model}_s{seed}"] = read_window(path=path)
            have.append(seed)
        if have:
            present[model] = tuple(have)
    for name in BASELINES:
        path = mine.E760_BASELINES / name / f"{month}.parquet"
        if not path.exists():
            msg = f"{path} is missing"
            raise ScoringError(msg)
        windows[name] = read_window(path=path)
    keys, dropped = common_keys(frames=windows)
    dropped = dropped.with_columns(month=pl.lit(month))
    indexed = keys.with_row_index("row")
    raw: dict[str, np.ndarray] = {}
    baselines: dict[str, np.ndarray] = {}
    for label, frame in windows.items():
        aligned = indexed.join(frame, on=KEYS, how="left", validate="1:1").sort("row")
        values = aligned.select(mine.DELIVERY_COLUMNS).to_numpy().astype(np.float64)
        if not np.isfinite(values).all():
            msg = f"{month} {label}: a quantile is missing or not finite"
            raise ScoringError(msg)
        if label in BASELINES:
            baselines[label] = values
        else:
            model, seed = label.rsplit("_s", 1)
            stack = raw.setdefault(model, np.zeros((len(present[model]), len(keys), 13)))
            stack[present[model].index(int(seed))] = values
    joined = indexed.join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    return keys, raw, baselines, observed, dropped, present, absent


def score_fold(
    *, month: str, arms: tuple[str, ...], arm_seeds: tuple[int, ...], truth: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:  # fmt: skip
    """Score one fold; return losses, jackknife sums, seam rows, dropped keys, dropped truth, counts."""
    import e00753_score as s753  # ty: ignore[unresolved-import]

    keys_all, raw, baselines, observed_all, dropped, present, absent = load_fold(
        month=month, arms=arms, arm_seeds=arm_seeds, truth=truth
    )
    # Stitching needs the whole 672-half-hour window, so it runs on the unfiltered frames; the cut
    # at the fold's valid-time limit and the truth-missing rows come after it.
    windows = window_index(keys=keys_all)
    stitched = {
        model: (
            np.stack([stitch_rows(q=s, windows=windows) for s in stack]) if model != "R" else stack
        )
        for model, stack in raw.items()
    }
    selection_end = mine.valid_end_of(fold=month)
    col50 = mine.DELIVERY_COLUMNS.index("q50")
    medians: dict[str, np.ndarray] = {}
    for name, stack in raw.items():
        medians[f"{name}_avg"] = np.sort(stack.mean(axis=0), axis=1)[:, col50]
        if name != "R":
            medians[f"{name}_avg_unstitched"] = medians[f"{name}_avg"]
            medians[f"{name}_avg"] = np.sort(stitched[name].mean(axis=0), axis=1)[:, col50]
    seam_frame = seam_rows(keys=keys_all, medians=medians, windows=windows)
    cut = (keys_all["valid_time"] < selection_end).to_numpy()
    keys_all = keys_all.filter(pl.Series(cut))
    stitched = {k: v[:, cut, :] for k, v in stitched.items()}
    baselines = {k: v[cut] for k, v in baselines.items()}
    observed_all = observed_all[cut]
    dropped_truth = (
        keys_all.filter(pl.Series(~np.isfinite(observed_all)))
        .group_by("time_series_id")
        .len()
        .rename({"len": "rows_without_truth"})
        .with_columns(month=pl.lit(month))
    )
    counts: dict[str, Any] = {
        "rows": keys_all.height, "dropped_keys": dropped.height, "complete_windows": len(windows),
        "seeds_present": {m: list(v) for m, v in present.items()},
        "seed_files_missing": absent,
    }  # fmt: skip
    tables: list[pl.DataFrame] = []
    jacks: list[pl.DataFrame] = []
    seams: list[pl.DataFrame] = []
    for series in mine.SERIES:
        in_series = (keys_all["time_series_id"] == series).to_numpy()
        scored = in_series & np.isfinite(observed_all)
        sub = keys_all.filter(pl.Series(scored))
        y = observed_all[scored]
        selection = (sub["valid_time"] < selection_end).to_numpy()
        models: dict[str, np.ndarray] = {}
        for name, stack in stitched.items():
            q = stack[:, scored, :]
            seeds = present[name]
            for i, seed in enumerate(seeds):
                models[f"{name}_seed_{seed}"] = np.sort(q[i], axis=1)
            models[f"{name}_avg"] = np.sort(q.mean(axis=0), axis=1)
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
            tables.append(table)
        counts[str(series)] = {
            "scored_rows": int(scored.sum()),
            "selection_rows": int(selection.sum()),
        }
    seams.append(seam_frame)
    return (
        pl.concat(tables, how="diagonal"), jack_frame(jacks=jacks), pl.concat(seams), dropped,
        dropped_truth, counts,
    )  # fmt: skip


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file through a temporary name."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def score(
    *,
    months: list[str],
    arms: tuple[str, ...] | None = None,
    arm_seeds: tuple[int, ...] = mine.SEEDS,
    sealed: bool = False,
) -> dict[str, Any]:
    """Score the folds and write the tables and `meta.json`.

    Args:
        months: The folds to score.
        arms: The MSA arms to score (arm R and the baselines are always scored); None for
            `active_arms()`, which leaves out a dropped M0g.
        arm_seeds: The seeds of the MSA arms.
        sealed: True only from `e00770_sealed.py`, which checks the sealed marker first. The sealed
            scorer does not write `meta.json`: its caller writes it last, so a crash leaves the sealed
            block unscored.

    Returns:
        The contents of `meta.json`.

    Raises:
        SealedRefusedError: If a sealed fold is named and `sealed` is False, or a development fold
            is named and `sealed` is True.
    """
    arms = mine.active_arms() if arms is None else arms
    is_sealed = [m in mine.SEALED_FOLDS for m in months]
    if any(is_sealed) and not sealed:
        msg = f"the development scorer refuses the sealed folds {[m for m in months if m in mine.SEALED_FOLDS]}"
        raise mine.SealedRefusedError(msg)
    if sealed and not all(is_sealed):
        msg = "the sealed scorer scores sealed folds only"
        raise mine.SealedRefusedError(msg)
    out = mine.DATA_DIR / "scores" / ("sealed" if sealed else "")
    truth, capacity = capacity_and_truth()
    meta: dict[str, Any] = {
        "months": months, "capacity_mw": capacity, "arms": list(arms), "arm_seeds": list(arm_seeds),
        "stitching": "experiment 761's cosine blend over 12 half-hours, per seed, every MSA arm",
        "folds": {},
    }  # fmt: skip
    dropped_all, dropped_truth_all = [], []
    for month in months:
        losses, jack, seam, dropped, dropped_truth, counts = score_fold(
            month=month, arms=arms, arm_seeds=arm_seeds, truth=truth
        )
        write_atomic(frame=losses, target=out / "losses" / f"{month}.parquet")
        write_atomic(frame=jack, target=out / "jack" / f"{month}.parquet")
        write_atomic(frame=seam, target=out / "seam" / f"{month}.parquet")
        dropped_all.append(dropped)
        dropped_truth_all.append(dropped_truth)
        meta["folds"][month] = counts
        print(
            f"{month}: scored {counts['rows']:,} forecast rows, dropped {dropped.height:,} keys",
            flush=True,
        )
    write_atomic(frame=pl.concat(dropped_all, how="diagonal"), target=out / "dropped.parquet")
    write_atomic(
        frame=pl.concat(dropped_truth_all, how="diagonal"), target=out / "dropped_truth.parquet"
    )
    meta["peak_resident_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if not sealed:
        mine.write_text_atomic(path=out / "meta.json", text=json.dumps(meta, indent=1))
    return meta


def _run(*, months: list[str], arms: tuple[str, ...], seeds: tuple[int, ...]) -> None:
    """Run the development scorer, discarding its meta record (written to disk)."""
    score(months=months, arms=arms, arm_seeds=seeds)


def main() -> None:
    """Parse the arguments and run the development scorer under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--arms", nargs="+", default=None, choices=mine.ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    months = args.months or list(mine.DEV_FOLDS)
    arms = tuple(args.arms) if args.arms else mine.active_arms()
    seeds = tuple(args.seeds) if args.seeds else mine.SEEDS
    raise SystemExit(
        mine.run_guarded(
            phase="score", arm="-", main=lambda: _run(months=months, arms=arms, seeds=seeds)
        )
    )


if __name__ == "__main__":
    main()
