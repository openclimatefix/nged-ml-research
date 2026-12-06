"""Experiment 771: block sums of the CRPS and of the median's error per arm and series (CPU).

The scorer streams one fold at a time. For each fold it reads every arm's 13-level forecasts (3
seeds), takes the sorted seed average of the quantiles, and writes under `scores/dev/`:

- `blocks/{arm}/{month}.parquet`: per series, variant (the 3-seed average, each leave-one-seed-out
  average, and each single seed), lead day, and sun band, the row count and the sums of the CRPS
  and of the median's absolute error (the inputs of the counted contrasts, as in experiment 751);
  one file per arm, so a run of some arms never replaces the files of the others;
- `tails/{arm}/{month}.parquet`: per series, the 3-seed average's row count, CRPS sum, and
  the counts of readings inside the central 90% band and beyond the q01, q05, q95, and q99 levels;
- `meta.json`: the series' capacities, the arms, the seeds, the folds, and the rows dropped
  because the truth has no cleaned reading.

The truth of series 28 and 27 is NGED's telemetry with the flagged half-hours dropped. The truth
of a public GSP is its Elexon settlement-run power over its scoring capacity (a settlement series,
which differs from the final settlement for recent months); the tables label it so.

**The development scorer cannot read the sealed block.** A fold outside `DEV_FOLDS` raises, and rows
at or after 2026-07-01 are dropped. The sealed window is scored by the sealed script only.

Usage: python e00771_score.py [--months ...] [--seeds ...] [--arms ...] [--rows {test|validation}]
    [--smoke]
"""

import argparse
import json
import os
import resource
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00751_score as s751  # ty: ignore[unresolved-import]
import e00771_common as k
import e00771_control as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
DEV_VALID_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
SEALED_VALID_END: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
WINDOWS: Final[dict[str, tuple[tuple[str, ...], datetime]]] = {
    "dev": (mine.DEV_FOLDS, DEV_VALID_END),
    "sealed": (mine.SEALED_FOLDS, SEALED_VALID_END),
}
"""Each scoring window's folds and the valid time its rows must precede."""
TAIL_SUMS: Final[tuple[str, ...]] = (
    "crps13",
    "abs_err",
    "in90",
    "below_q50",
    "below_q01",
    "below_q05",
    "above_q95",
    "above_q99",
)


class ScoringError(RuntimeError):
    """A scorer input breaks a rule: a missing file, other rows, or a fold outside the window."""


def scores_dir() -> Path:
    """Return the folder this module writes and the report reads."""
    return mine.experiment_root() / "scores"


def seed_dir(*, arm: str, suffix: str = "") -> Path:
    """Return the folder of an arm's 13-level forecasts (`_val` for validation rows)."""
    work = mine.arm_root(arm=arm) / "work" / mine.group_name(arm=arm)
    return work / f"seed_preds13{suffix}" / k740.TAG


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file through a temporary name, so a crash leaves no half file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def build_truth(*, target: Path) -> tuple[pl.DataFrame, dict[int, float]]:
    """Return the cleaned truth of every series and the capacities, cached as Parquet at `target`.

    The cleaning is the fits': experiment 398's flagged half-hours of the two NGED series are NaN.
    Returns the truth (`time_series_id`, `valid_time`, `observed` as a share of capacity) and each
    series' capacity in MW.
    """
    import e00087_fit_demand as fd  # ty: ignore[unresolved-import]
    import e00410_stale_predict as stale  # ty: ignore[unresolved-import]
    import e00422_prep as prep422  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]
    import e00771_sites as sites

    os.environ["E00669_HIDE"] = "0"
    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]
    k740.observed_path = lambda *, arm: sites.E760_OBSERVED
    k740.install_arm(arm="R", e00669_root=scores_dir() / "e669_scratch")
    table = sites.install(subset="all")
    stale.FLAGGED_KEYS = k.FLAGGED_KEYS
    series, arrays = fd._series_and_arrays()
    clean = stale.cleaned_power(arrays=arrays, series=series)
    ids = dict(zip(table["site"].to_list(), table["time_series_id"].to_list(), strict=True))
    parts = []
    for site, values in clean.items():
        times = prep422.GRID_START_US + np.arange(len(values), dtype=np.int64) * prep422.STEP_US
        keep = np.isfinite(values)
        parts.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([ids[site]] * int(keep.sum()), dtype=pl.Int32),
                    "valid_time": pl.Series(times[keep]).cast(pl.Datetime("us", "UTC")),
                    "observed": pl.Series(values[keep], dtype=pl.Float64),
                }
            )
        )
    truth = pl.concat(parts)
    capacity = dict(
        zip(
            table["time_series_id"].to_list(),
            table["effective_capacity_mw"].to_list(),
            strict=True,
        )
    )
    write_atomic(frame=truth, target=target)
    k.write_stamp(path=target, group="score")
    (target.parent / "capacity.json").write_text(
        json.dumps({str(a): b for a, b in capacity.items()})
    )
    return truth, capacity


def load_truth() -> tuple[pl.DataFrame, dict[int, float]]:
    """Return the cleaned truth and capacities, building and caching them on the first call."""
    target = scores_dir() / "truth.parquet"
    capacity_file = scores_dir() / "capacity.json"
    if k.stamp_matches(path=target, group="score") and capacity_file.exists():
        capacity = {int(a): float(b) for a, b in json.loads(capacity_file.read_text()).items()}
        return pl.read_parquet(target), capacity
    return build_truth(target=target)


def link_reference() -> None:
    """Make experiment 760's arm R forecasts readable as the pseudo-arm `R` (a symlink).

    Experiment 760 stored 10 seeds per fold; arm R is scored on its seeds 0 to 2, a 3-seed
    reference row beside the counted arms.
    """
    source = next(k.E760_INPUTS.parent.glob("arm_R/work/*/seed_preds13"), None)
    if source is None:
        msg = f"experiment 760's arm R forecasts are not under {k.E760_INPUTS.parent}"
        raise FileNotFoundError(msg)
    target = seed_dir(arm="R").parent
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source)


def check_fold(*, month: str, rows: str, window: str = "dev") -> None:
    """Raise `ScoringError` unless the fold is in the window (validation: the smoke fold)."""
    allowed = (mine.SMOKE_MONTH,) if rows == "validation" else WINDOWS[window][0]
    if month not in allowed:
        msg = f"{window} scorer: fold {month} is outside {allowed[0]}..{allowed[-1]}"
        raise ScoringError(msg)


def score_arm(
    *, arm: str, month: str, seeds: tuple[int, ...], truth: pl.DataFrame, rows: str,
    valid_end: datetime = DEV_VALID_END,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:  # fmt: skip
    """Return one arm's block sums, tail sums, and a record of the rows dropped, for one fold."""
    suffix = "_val" if rows == "validation" else ""
    keys, quantiles, _ = s751.read_arm(
        arm=arm, month=month, seeds=seeds, folder=seed_dir(arm=arm, suffix=suffix), reference=None
    )
    keys = keys.with_row_index("row")
    joined = keys.join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    keep = np.isfinite(observed) & (keys["valid_time"] < valid_end).to_numpy()
    record = {
        "rows": keys.height,
        "rows_without_truth": int((~np.isfinite(observed)).sum()),
        "rows_scored": int(keep.sum()),
    }
    blocks, tails = [], []
    series_of = keys["time_series_id"].to_numpy()
    for series in np.unique(series_of):
        sel = keep & (series_of == series)
        if not sel.any():
            continue
        sub = keys.filter(pl.Series(sel)).drop("row")
        flags = s751.row_flags(keys=sub)
        q, y = quantiles[:, sel, :], observed[sel]
        blocks.append(
            s751.arm_sums(
                q=q,
                y=y,
                flags=flags,
                selection=np.ones(len(y), dtype=bool),
                seeds=seeds,
                arm=arm,
                series=int(series),
                month=month,
            )
        )
        metrics = s751.row_metrics(q=s751.sorted_mean(q=q), y=y)
        tails.append(
            pl.DataFrame(
                {
                    "arm": arm,
                    "time_series_id": pl.Series([int(series)], dtype=pl.Int32),
                    "month": month,
                    "n": len(y),
                    **{f"{c}_sum": float(np.nansum(metrics[c])) for c in TAIL_SUMS},
                }
            )
        )
    return pl.concat(blocks), pl.concat(tails), record


def score(
    *, months: list[str], seeds: tuple[int, ...], arms: list[str], rows: str = "test",
    window: str = "dev",
) -> None:  # fmt: skip
    """Score every fold and write the tables and `meta.json` under `scores/<window>/`."""
    out = scores_dir() / window
    valid_end = WINDOWS[window][1]
    out.mkdir(parents=True, exist_ok=True)
    before = k740.shared_listing()
    if "R" in arms:
        link_reference()
    truth, capacity = load_truth()
    meta_file = out / "meta.json"
    meta: dict[str, Any] = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    meta.update(seeds=list(seeds), capacity_mw=capacity, valid_end=str(valid_end), rows=rows)
    meta["arms"] = sorted(set(meta.get("arms", [])) | set(arms))
    meta["months"] = sorted(set(meta.get("months", [])) | set(months))
    folds = meta.setdefault("folds", {})
    suffix = "_val" if rows == "validation" else ""
    for month in months:
        check_fold(month=month, rows=rows, window=window)
        for arm in arms:
            b, t, record = score_arm(
                arm=arm, month=month, seeds=seeds, truth=truth, rows=rows, valid_end=valid_end
            )
            write_atomic(frame=b, target=out / "blocks" / arm / f"{month}{suffix}.parquet")
            write_atomic(frame=t, target=out / "tails" / arm / f"{month}{suffix}.parquet")
            folds.setdefault(month, {})[arm] = record
        print(f"{month}: scored {len(seeds)} seeds of arms {', '.join(arms)}", flush=True)
    meta["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the development scorer under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--arms", nargs="+", default=["O2", "PN", "PA"])
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    months = args.months or ([mine.SMOKE_MONTH] if args.smoke else list(mine.DEV_FOLDS))
    seeds = tuple(args.seeds or (mine.SMOKE_SEEDS if args.smoke else mine.SEEDS))
    if args.smoke and mine.under_data_dir(path=mine.experiment_root()):
        msg = "a smoke run writes under the repository's .claude/scratch; set E771_ROOT there"
        raise SystemExit(msg)
    mine.require_marker(
        marker="code_review" if args.smoke else "fixed_code_review", script="e771/e00771_score.py"
    )
    raise SystemExit(
        mine.run_guarded(
            phase=f"score {args.rows}",
            arm="-",
            main=lambda: score(months=months, seeds=seeds, arms=args.arms, rows=args.rows),
        )
    )


if __name__ == "__main__":
    main()
