"""Experiment 760: per-row losses and block sums of the four arms and the baselines (CPU).

The scorer streams one fold at a time. For each fold it reads arm R, RL, RG, and RZ (10 seeds each)
and the two baselines, keeps the half-hours that every one of them and the truth hold, takes the
10-seed quantile average of each arm (sorted), and writes, per series:

- `rows/{month}.parquet`: per-row metrics of the 10-seed average of every arm and baseline, with
  the flags (lead, sun band, cold night) and the second difference of the median;
- `blocks/{month}.parquet`: the sums of the CRPS and of the median's absolute error per arm and
  variant (the 10-seed average, each leave-one-seed-out average, and each single seed), per lead
  day and sun band: the inputs of the counted contrasts;
- `edge/{month}.parquet`: the window-edge changes of each model's median;
- `dropped.json` and `meta.json`: the readings that the cleaning dropped, the row counts, the
  truth means, and the peak memory.

**The development scorer cannot read the sealed block.** `score_fold` takes a `RowWindow`, and the
development window holds folds 2024-11 to 2026-06 and valid times before 2026-07-01. A fold
outside the window, or a row at or after its end, raises. The sealed window is constructed in
`e00760_sealed.py` only, and this script's command line has no way to name it.

Usage: python e00760_score.py [--months ...] [--seeds ...] [--rows {test|validation}] [--smoke]

Exit codes: see `e00760_common` (4 for a failed truth check).
"""

import argparse
import json
import os
import resource
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00751_score as s751  # ty: ignore[unresolved-import]
import e00760_common as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
SERIES: Final[tuple[int, ...]] = (k740.SERIES_28, k740.SERIES_27)
BASELINES: Final[tuple[str, ...]] = ("climatology", "manual_heuristic")
s751.ARMS = tuple(mine.ARMS)  # `score_series` loops over the module's `ARMS` global


class ScoringError(RuntimeError):
    """A scorer's input breaks a rule: a missing file, other rows, or a row outside the window."""


@dataclass(frozen=True)
class RowWindow:
    """The folds and the valid-time limit a scorer may read, and the folder it writes.

    Attributes:
        name: `development` or `sealed`.
        folds: The folds the scorer may read.
        valid_end: Rows with a valid time at or after this instant are dropped.
        folder: The sub-folder of `scores/` that the outputs go in.
    """

    name: str
    folds: tuple[str, ...]
    valid_end: datetime
    folder: str


DEVELOPMENT: Final[RowWindow] = RowWindow("development", mine.DEV_FOLDS, mine.DEV_VALID_END, "dev")


def scores_dir() -> Path:
    """Return the folder this module writes and the report reads."""
    return mine.experiment_root() / "scores"


def seed_dir(*, arm: str, suffix: str = "") -> Path:
    """Return the folder of an arm's 13-level forecasts (`_val` for validation rows)."""
    work = mine.experiment_root() / f"arm_{arm}" / "work" / k740.GROUP
    return work / f"seed_preds13{suffix}" / k740.TAG


def baseline_dir(*, rows: str) -> Path:
    """Return the folder of the baselines of a row set."""
    return mine.experiment_root() / "baselines" / rows


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file through a temporary name, so a crash leaves no half file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


# --- truth --------------------------------------------------------------------------------------


def install_truth() -> None:
    """Install arm R's power as the fits do: this experiment's grid, flags, and grid end."""
    import e00410_stale_predict as stale  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]

    os.environ["E00669_HIDE"] = "0"
    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]
    k740.observed_path = lambda *, arm: mine.INPUTS / "observed.parquet"
    if not k740.INSTALLED:
        k740.install_arm(arm="R", e00669_root=scores_dir() / "e669_scratch")
    stale.FLAGGED_KEYS = mine.INPUTS / "flagged_keys.parquet"


def build_truth(*, target: Path) -> tuple[pl.DataFrame, dict[int, float]]:
    """Return the cleaned truth and capacities, caching the truth as Parquet at `target`.

    Args:
        target: The Parquet file that caches the truth.

    Returns:
        The cleaned truth with columns `time_series_id`, `valid_time`, and `observed` (NaN
        readings dropped, share of capacity), and each series' effective capacity in MW.
    """
    import e00422_prep as prep422  # ty: ignore[unresolved-import]

    install_truth()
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
    truth = pl.concat(parts)
    write_atomic(frame=truth, target=target)
    (target.parent / "capacity.json").write_text(
        json.dumps({str(k): v for k, v in capacity.items()})
    )
    return truth, capacity


def load_truth() -> tuple[pl.DataFrame, dict[int, float]]:
    """Return the cleaned truth and capacities, building and caching them on the first call."""
    target = scores_dir() / "truth.parquet"
    capacity_file = scores_dir() / "capacity.json"
    if target.exists() and capacity_file.exists():
        capacity = {int(k): float(v) for k, v in json.loads(capacity_file.read_text()).items()}
        return pl.read_parquet(target), capacity
    return build_truth(target=target)


def truth_frame() -> pl.DataFrame:
    """Return the cleaned truth with a `power` column, the shape experiment 740's baselines read."""
    truth, _ = load_truth()
    return truth.rename({"observed": "power"}).with_columns(pl.col("power").cast(pl.Float32))


FLIP_FLOOR: Final[float] = -0.20
"""A fold's scored mean of series 28 below this share of capacity (-20 points) is a sign flip."""


def truth_means(*, truth: pl.DataFrame, month: str, scored: pl.DataFrame) -> dict[str, float]:
    """Return series 28's truth means in the 730-day training window and in the scored rows.

    The truth is a share of capacity. A solar-heavy month has a legitimately negative mean
    (2026-08 -6.0 and 2026-09 -12.7 points of capacity; winter months +10 to +33 points), so the
    scored mean of one fold is reported and only bounded below by `FLIP_FLOOR` (-20 points).
    The sign gate is the training-window mean (a long window) here and the pooled scored mean
    over the counted folds in `pooled_truth_check`.
    The scored sum and row count are returned for the pooled check. Series 27 has no sign gate.

    Args:
        truth: The cleaned truth as a share of capacity.
        month: The fold, such as `2025-05`.
        scored: The scored rows of the fold, with their `observed` truth.

    Returns:
        The training-window mean, the scored mean, the scored sum, and the scored row count of
        series 28.

    Raises:
        GateFailedError: If the training-window mean is not positive, or the scored mean is
            missing or below `FLIP_FLOOR`.
    """
    cut = datetime.fromisoformat(f"{month}-01").replace(tzinfo=mine.DEV_VALID_END.tzinfo)
    window: Any = truth.filter(
        pl.col("time_series_id") == k740.SERIES_28,
        pl.col("valid_time") > cut - pl.duration(days=mine.FINE_TUNE_WINDOW_DAYS),
        pl.col("valid_time") <= cut,
    )["observed"].mean()
    observed = scored.filter(pl.col("time_series_id") == k740.SERIES_28)["observed"]
    in_scored: Any = observed.mean()
    out = {
        "series_28_train_window_mean": window,
        "series_28_scored_mean": in_scored,
        "series_28_scored_sum": float(observed.sum()),
        "series_28_scored_rows": observed.len(),
    }
    if window is None or window <= 0:
        msg = f"{month}: series 28's training-window truth mean is not positive: {out}"
        raise mine.GateFailedError(msg)
    if in_scored is None or in_scored < FLIP_FLOOR:
        msg = f"{month}: series 28's scored truth mean is below {FLIP_FLOOR} of capacity: {out}"
        raise mine.GateFailedError(msg)
    return out  # ty: ignore[invalid-return-type]


def pooled_truth_check(*, records: dict[str, dict[str, float]]) -> float:
    """Return series 28's pooled scored truth mean over folds, raising unless it is positive.

    Args:
        records: Each fold's `truth_means` result.

    Returns:
        The pooled mean of the scored truth of series 28, as a share of capacity.

    Raises:
        GateFailedError: If no row was scored or the pooled mean is not positive.
    """
    rows = sum(r["series_28_scored_rows"] for r in records.values())
    total = sum(r["series_28_scored_sum"] for r in records.values())
    if not rows or total / rows <= 0:
        msg = f"series 28's pooled scored truth mean is not positive: {total}/{rows} rows"
        raise mine.GateFailedError(msg)
    return total / rows


# --- reading a fold -----------------------------------------------------------------------------


def read_baseline(*, name: str, rows: str, month: str) -> pl.DataFrame:
    """Return a baseline's scored window (13 quantiles) from this experiment's baselines folder."""
    import e00740_score as score740  # ty: ignore[unresolved-import]

    frame = pl.read_parquet(baseline_dir(rows=rows) / name / f"{month}.parquet")
    cut = score740.scored_window(frame=frame)
    return cut.select(*KEYS, *k740.DELIVERY_COLUMNS).sort(KEYS)


def common_keys(*, frames: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the keys that every frame holds, and the keys that some frame lacks (with a count)."""
    stacked = pl.concat(
        [f.select(KEYS).unique().with_columns(held=pl.lit(1)) for f in frames.values()]
    )
    counts = stacked.group_by(KEYS).agg(pl.col("held").sum())
    keep = counts.filter(pl.col("held") == len(frames)).select(KEYS).sort(KEYS)
    dropped = counts.filter(pl.col("held") < len(frames)).with_columns(labels=pl.lit(len(frames)))
    return keep, dropped


def check_window(*, month: str, window: RowWindow, rows: str) -> None:
    """Raise `ScoringError` unless the fold belongs to the window (validation rows: smoke fold)."""
    allowed = (mine.SMOKE_MONTH,) if rows == "validation" else window.folds
    if month not in allowed:
        msg = f"{window.name} scorer: fold {month} is outside {allowed[0]}..{allowed[-1]}"
        raise ScoringError(msg)


def check_selection_rows(*, keys: pl.DataFrame, window: RowWindow) -> None:
    """Raise `ScoringError` if a row at or after the window's valid-time end is still selected."""
    late = keys.filter(pl.col("valid_time") >= window.valid_end).height
    if late:
        msg = f"{window.name} scorer: {late} rows have a valid time on or after {window.valid_end}"
        raise ScoringError(msg)


def row_index(*, keys: pl.DataFrame, of: pl.DataFrame) -> np.ndarray:
    """Return, for each row of `keys`, the position of the same key in `of` (all must be there)."""
    joined = keys.join(
        of.with_row_index("row"), on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if joined["row"].null_count():
        msg = "a common key is missing from a frame"
        raise ScoringError(msg)
    return joined["row"].to_numpy()


def origin_window_violations(*, keys: pl.DataFrame, month: str, rows: str) -> int:
    """Return how many rows of `keys` have an origin outside the window their row set allows.

    Test rows have origins in the fold's month. Validation rows are the held-out weeks of the
    730-day training window, which experiment 428 cuts on valid time. A row therefore has
    `valid_time` after the cut-off minus 730 days and an origin before the cut-off (the start of
    the fold's month), and its origin may precede the lower bound by up to one lead.
    """
    origin = pl.col("power_fcst_init_time")
    if rows == "test":
        return keys.filter(origin.dt.strftime("%Y-%m") != month).height
    cut = datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC)
    low = cut - timedelta(days=mine.FINE_TUNE_WINDOW_DAYS)
    return keys.filter(~((pl.col("valid_time") > low) & (origin < cut))).height


def load_fold(
    *, month: str, seeds: tuple[int, ...], truth: pl.DataFrame, window: RowWindow, rows: str
) -> tuple[Any, dict[str, Any]]:
    """Read one fold of every arm and baseline and align them on one row set.

    Args:
        month: The fold.
        seeds: The seeds to read.
        truth: The cleaned observed share of capacity.
        window: The folds and the valid-time limit this scorer may read.
        rows: `test`, or `validation` (the smoke run).

    Returns:
        An experiment 751 `Fold` and a record of the dropped rows. The rows are those that every
        arm, both baselines, and the truth hold, with a valid time before the window's end.

    Raises:
        ScoringError: If the fold is outside the window or a file is missing.
    """
    check_window(month=month, window=window, rows=rows)
    suffix = "_val" if rows == "validation" else ""
    windows: dict[str, pl.DataFrame] = {}
    quantiles: dict[str, np.ndarray] = {}
    means: dict[str, np.ndarray] = {}
    for arm in mine.ARMS:
        arm_keys, quantiles[arm], means[arm] = s751.read_arm(
            arm=arm, month=month, seeds=seeds, folder=seed_dir(arm=arm, suffix=suffix),
            reference=None,
        )  # fmt: skip
        windows[arm] = arm_keys
    baselines: dict[str, pl.DataFrame] = {}
    for name in BASELINES:
        baselines[name] = read_baseline(name=name, rows=rows, month=month)
        finite = baselines[name].filter(
            pl.all_horizontal(pl.col(c).is_finite() for c in k740.DELIVERY_COLUMNS)
        )
        windows[name] = finite
    windows["truth"] = windows["R"].join(
        truth.select("time_series_id", "valid_time"),
        on=["time_series_id", "valid_time"],
        how="semi",
    )
    keys, dropped = common_keys(frames=windows)
    keys = keys.filter(pl.col("valid_time") < window.valid_end)
    check_selection_rows(keys=keys, window=window)
    wrong = origin_window_violations(keys=keys, month=month, rows=rows)
    if wrong:
        msg = f"{month}: {wrong} rows have an origin outside the {rows} rows' origin window"
        raise ScoringError(msg)
    aligned_q = {a: q[:, row_index(keys=keys, of=windows[a]), :] for a, q in quantiles.items()}
    aligned_m = {a: m[:, row_index(keys=keys, of=windows[a])] for a, m in means.items()}
    base_q = {}
    for name, frame in baselines.items():
        index = row_index(keys=keys, of=frame)
        base_q[name] = frame.select(k740.DELIVERY_COLUMNS).to_numpy().astype(np.float64)[index]
    joined = keys.with_row_index("row").join(
        truth, on=["time_series_id", "valid_time"], how="left", validate="m:1"
    )
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    fold = s751.Fold(
        keys=keys, observed=observed, quantiles=aligned_q, means=aligned_m, baselines=base_q,
        flags=s751.row_flags(keys=keys), selection=np.ones(len(keys), dtype=bool),
    )  # fmt: skip
    record = {
        "common_rows": keys.height,
        "dropped_keys_by_missing_label": int(dropped.height),
        "dropped_by_window_end": int(
            windows["R"].filter(pl.col("valid_time") >= window.valid_end).height
        ),
        "dropped_readings": dropped_readings(
            window_keys=windows["R"].filter(pl.col("valid_time") < window.valid_end), truth=truth
        ),
    }
    return fold, record


# --- cleaning and the readings it dropped --------------------------------------------------------


def dropped_readings(*, window_keys: pl.DataFrame, truth: pl.DataFrame) -> dict[str, int]:
    """Return, per series, the rows of arm R's window with a raw reading but no cleaned truth.

    A half-hour whose raw reading exists in `inputs/observed.parquet` but whose cleaned truth is
    missing was dropped by the cleaning (`substation_zero`), so the scorer does not score it. The
    count is made on arm R's keys before the join with the truth, because the truth holds finite
    cleaned values only and the scored keys therefore never include such a row.
    """
    raw = pl.read_parquet(
        mine.INPUTS / "observed.parquet", columns=["time_series_id", "valid_time", "power"]
    ).filter(pl.col("time_series_id").is_in(SERIES), pl.col("power").is_not_null())
    missing = window_keys.select("time_series_id", "valid_time").unique().join(
        truth.select("time_series_id", "valid_time"),
        on=["time_series_id", "valid_time"], how="anti",
    )  # fmt: skip
    dropped = missing.join(
        raw.select("time_series_id", "valid_time"), on=["time_series_id", "valid_time"], how="semi"
    )
    return {
        str(series): int(dropped.filter(pl.col("time_series_id") == series).height)
        for series in SERIES
    }


# --- scoring ------------------------------------------------------------------------------------


def score_fold(
    *,
    month: str,
    seeds: tuple[int, ...],
    truth: pl.DataFrame,
    window: RowWindow,
    rows: str = "test",
) -> dict[str, Any]:
    """Score one fold of every arm and write its tables under `scores/<window.folder>/`.

    Args:
        month: The fold.
        seeds: The seeds to score.
        truth: The cleaned truth as a share of capacity.
        window: The folds and the valid-time limit the scorer may read.
        rows: `test`, or `validation` (the smoke run).

    Returns:
        The fold's record: row counts, dropped readings, truth means, and the unsorted-row counts.
    """
    fold, record = load_fold(month=month, seeds=seeds, truth=truth, window=window, rows=rows)
    scored = fold.keys.with_columns(observed=pl.Series(fold.observed)).filter(
        pl.col("observed").is_finite()
    )
    record["truth_means"] = (
        truth_means(truth=truth, month=month, scored=scored) if rows == "test" else {}
    )
    record["unsorted_rows_per_seed"] = {
        arm: [int((np.diff(q[i], axis=1) < 0).any(axis=1).sum()) for i in range(len(seeds))]
        for arm, q in fold.quantiles.items()
    }
    results = {s: s751.score_series(fold=fold, series=s, seeds=seeds, month=month) for s in SERIES}
    out = scores_dir() / window.folder
    suffix = "_val" if rows == "validation" else ""
    losses = [t for r in results.values() for t in r.losses]
    write_atomic(
        frame=pl.concat(losses, how="diagonal"), target=out / "rows" / f"{month}{suffix}.parquet"
    )
    write_atomic(
        frame=pl.concat([t for r in results.values() for t in r.sums]),
        target=out / "blocks" / f"{month}{suffix}.parquet",
    )
    write_atomic(
        frame=pl.concat([r.edge for r in results.values()]),
        target=out / "edge" / f"{month}{suffix}.parquet",
    )
    record.update({str(s): r.counts for s, r in results.items()})
    return record


def score(
    *, months: list[str], seeds: tuple[int, ...], window: RowWindow, rows: str = "test"
) -> None:
    """Score every fold of `window` and write `dropped.json` and `meta.json` beside the tables."""
    out = scores_dir() / window.folder
    out.mkdir(parents=True, exist_ok=True)
    before = k740.shared_listing()
    truth, capacity = load_truth()
    meta: dict[str, Any] = {
        "window": window.name, "seeds": list(seeds), "months": months, "arms": list(mine.ARMS),
        "capacity_mw": capacity, "valid_end": str(window.valid_end), "folds": {},
        "root": str(mine.experiment_root()),
    }  # fmt: skip
    for month in months:
        meta["folds"][month] = score_fold(
            month=month, seeds=seeds, truth=truth, window=window, rows=rows
        )
        print(f"{month}: scored {len(seeds)} seeds of arms {', '.join(mine.ARMS)}", flush=True)
    if rows == "test" and window.name == DEVELOPMENT.name:
        meta["series_28_pooled_scored_truth_mean"] = pooled_truth_check(
            records={m: f["truth_means"] for m, f in meta["folds"].items()}
        )
    meta["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    dropped = {m: f["dropped_readings"] for m, f in meta["folds"].items()}
    (out / "dropped.json").write_text(json.dumps(dropped, indent=1))
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the development scorer under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    months = args.months or ([mine.SMOKE_MONTH] if args.smoke else list(mine.DEV_FOLDS))
    seeds = tuple(args.seeds or (mine.SMOKE_SEEDS if args.smoke else mine.SEEDS))
    if args.smoke and (mine.under_data_dir(path=mine.experiment_root())):
        msg = "a smoke run writes under the repository's .claude/scratch; set E760_ROOT there"
        raise SystemExit(msg)
    mine.require_marker(
        marker="code_review" if args.smoke else "fixed_code_review", script="e760/e00760_score.py"
    )
    raise SystemExit(
        mine.run_guarded(
            phase=f"score {args.rows}", arm="-",
            main=lambda: score(months=months, seeds=seeds, window=DEVELOPMENT, rows=args.rows),
        )
    )  # fmt: skip


if __name__ == "__main__":
    main()
