# ruff: noqa: E501
"""Experiment 759's reach check for arm P2 (CPU): does experiment 756's M2 input track P0's error?

P2 runs only if the Pearson correlation, over every development forecast run, of M2's input with
P0's mean median error over the run's 14 days exceeds `REACH_MIN` in magnitude at the pooled six or
the pooled eight. A forecast run is one Primary and one origin. M2's input is the mean standardised
reading over the visible night half-hours of the 2 newest history days minus the mean over the 14
newest days (`e00759_level.delta_input_np`). The history holds the 14 days of cleaned readings that
end `CAP_STEPS` half-hours before the origin, and each series is standardised by its own mean and
standard deviation over the readings before the refit's cut-off. P0's median error is the served
median minus the cleaned reading, in points of capacity, averaged over the run's scored rows.

The script writes `scores/reach.json` with the correlations, the run counts, and whether either
exceeds `REACH_MIN`. Phase `reach` of `run_e00759.sh` runs it after the development scorer.
"""

import argparse
import json
import sys
import traceback
from typing import Final

import e00668_score_lib as lib  # ty: ignore[unresolved-import]
import e00759_common as paths
import e00759_level as level
import e00759_score as score
import numpy as np

REACH_MIN: Final[float] = 0.10
HISTORY_DAYS: Final[int] = 14
SLOTS_PER_DAY: Final[int] = 48
HALF_HOUR_US: Final[int] = 1_800_000_000
GRID_START_US: Final[int] = int(lib.GRID_START.timestamp() * 1e6)


def history_blocks(
    *, grid: np.ndarray, series: np.ndarray, origin: np.ndarray, cutoff_idx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the standardised history of each run, shaped (runs, days, 48), newest day first.

    Args:
        grid: (series, half-hours) cleaned power with NaN where unread.
        series: Each run's row in `grid`.
        origin: Each run's origin half-hour on the grid.
        cutoff_idx: The refit's cut-off half-hour; each series is standardised on the readings before it.

    Returns:
        The standardised power (0 where unread), the visible mask, and the night mask, each
        (runs, days, 48). The newest slot is `CAP_STEPS` half-hours before the origin.
    """
    before = grid[:, :cutoff_idx]
    mean = np.nanmean(before, axis=1)
    sd = np.nanstd(before, axis=1)
    days = np.arange(HISTORY_DAYS)[:, None]
    slots = np.arange(SLOTS_PER_DAY)[None, :]
    index = (
        origin[:, None, None]
        - paths.CAP_STEPS
        - days[None] * SLOTS_PER_DAY
        - (SLOTS_PER_DAY - 1 - slots)[None]
    )
    index = np.clip(index, 0, grid.shape[1] - 1)
    raw = grid[series[:, None, None], index]
    visible = np.isfinite(raw) & (
        origin[:, None, None]
        - paths.CAP_STEPS
        - days[None] * SLOTS_PER_DAY
        - (SLOTS_PER_DAY - 1 - slots)[None]
        >= 0
    )
    z = (raw - mean[series][:, None, None]) / np.maximum(sd[series], 1e-9)[:, None, None]
    end_us = GRID_START_US + (index.astype(np.int64) + 1) * HALF_HOUR_US
    return np.where(visible, z, 0.0), visible, level.night_mask(token_end_us=end_us)


def pearson(*, a: np.ndarray, b: np.ndarray) -> float:
    """Return the Pearson correlation of two vectors, NaN when either is constant."""
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def runs_of_refit(*, refit: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return M2's input, its flag, P0's mean median error, and the Primary index of each run at a refit."""
    info = score.build_layout(refit=refit)
    q, _ = score.load_seeds(arm="P0", info=info, seeds=list(paths.seeds_of(refit=refit)))
    error = score.served_of(q=q)[:, 5].astype(np.float64) - info.y.astype(np.float64)
    key = info.grid_row.astype(np.int64) * (info.grid.shape[1] + 1) + info.oidx.astype(np.int64)
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    run_error = np.bincount(inverse, weights=error) / np.bincount(inverse)
    power, visible, night = history_blocks(
        grid=info.grid,
        series=info.grid_row[first].astype(np.int64),
        origin=info.oidx[first].astype(np.int64),
        cutoff_idx=(info.cutoff_us - GRID_START_US) // HALF_HOUR_US,
    )
    delta, flag = level.delta_input_np(hist_power=power, hist_visible=visible, night=night)
    return delta, flag, run_error, info.primary[first]


def main() -> None:
    """Pool the runs of every development refit, print the correlations, and write `reach.json`."""
    argparse.ArgumentParser(
        description="Pearson correlation of experiment 756's M2 input with P0's median error (reads the data folder)"
    ).parse_args()
    paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)
    groups = score.group_masks()
    delta, flags, error, primary = [], [], [], []
    for refit in paths.DEV_REFITS:
        d, f, e, p = runs_of_refit(refit=refit)
        delta.append(d)
        flags.append(f)
        error.append(e)
        primary.append(p)
        print(f"reach: {refit}: {len(d):,} forecast runs", flush=True)
    delta_all, flag_all, error_all, primary_all = (
        np.concatenate(v) for v in (delta, flags, error, primary)
    )
    result: dict[str, object] = {"threshold": REACH_MIN}
    for name in ("six", "eight"):
        use = groups[name][primary_all]
        value = pearson(a=delta_all[use], b=error_all[use])
        flagged = float(flag_all[use].mean())
        print(
            f"reach: pooled {name}: {flagged:.1%} of runs are flagged with too few visible nights "
            "(input set to 0)",
            flush=True,
        )
        print(
            f"reach: pooled {name}: correlation {value:+.4f} over {int(use.sum()):,} runs",
            flush=True,
        )
        result[name] = {"correlation": value, "runs": int(use.sum()), "flagged_share": flagged}
    passes = any(abs(result[n]["correlation"]) > REACH_MIN for n in ("six", "eight"))  # ty: ignore[invalid-argument-type, not-subscriptable]
    result["passes"] = bool(passes)
    print(
        f"reach check {'passes: P2 may be planned' if passes else 'fails: P2 is not planned'}",
        flush=True,
    )
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (paths.SCORE_DIR / "reach.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="reach", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
