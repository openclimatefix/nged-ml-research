"""Experiment 801: the write-up's checks on the stored chains, printed so the page can quote them.

The script reads the stored chains of experiment 801 (arms `m`, `q`, `k`) and of experiment 799's
arm `k1`, national series only (`GB`), test rows only, and prints for each arm:

- the median forecast minus the mean forecast, where the mean forecast is integrated from the 11
  stored quantiles by the trapezoid rule over the quantile levels, with linear tails that extend the
  outermost segments to the levels 0 and 1;
- the number of chains, the share whose kept fine-tune state is worse than the state before the
  fine-tune, the number that hit an epoch cap, and the mean peak GPU memory and time of a chain.

Run: `python e00801_checks.py` with `DATA_PATH_INTERNAL` set. It reads no sealed month.
"""

import json
import os
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

EXPERIMENT_FOLDER: Final[str] = "00801-national-demand-gb-part-3-msa-network"
REFERENCE_FOLDER: Final[str] = "00799-national-demand-gb-part-2-k1-network"
LEVELS: Final[tuple[float, ...]] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.40,
    0.50,
    0.60,
    0.75,
    0.90,
    0.95,
    0.99,
)
QUANTILE_COLUMNS: Final[tuple[str, ...]] = (
    "q01",
    "q05",
    "q10",
    "q25",
    "q40",
    "q50",
    "q60",
    "q75",
    "q90",
    "q95",
    "q99",
)
FIRST_MONTH: Final[str] = "2023-01"
LAST_MONTH: Final[str] = "2026-05"


def mean_from_quantiles(*, quantiles: np.ndarray) -> np.ndarray:
    """Return the mean of each row's distribution, integrated from its 11 quantiles.

    Args:
        quantiles: Array of shape (rows, 11), ascending along each row.

    Returns:
        The mean of each row, from the trapezoid rule over the quantile levels with linear tails.
    """
    levels = np.array(LEVELS)
    low_slope = (quantiles[:, 1] - quantiles[:, 0]) / (levels[1] - levels[0])
    high_slope = (quantiles[:, -1] - quantiles[:, -2]) / (levels[-1] - levels[-2])
    low = quantiles[:, 0] - low_slope * levels[0]
    high = quantiles[:, -1] + high_slope * (1.0 - levels[-1])
    full_levels = np.concatenate([[0.0], levels, [1.0]])
    full = np.column_stack([low, quantiles, high])
    widths = np.diff(full_levels)
    return ((full[:, :-1] + full[:, 1:]) / 2.0 * widths).sum(axis=1)


def chain_months(*, arm_folder: Path) -> list[str]:
    """Return the months with a finished chain, within the development window."""
    return sorted(
        month.name
        for month in arm_folder.iterdir()
        if FIRST_MONTH <= month.name <= LAST_MONTH and month.is_dir()
    )


def median_minus_mean(*, arm_folder: Path) -> tuple[float, int]:
    """Return the mean of (median minus mean forecast) over national test rows, and the rows.

    Args:
        arm_folder: The arm's `chains/<arm>` folder.

    Returns:
        The average difference in MW and the number of rows, over every month and seed.
    """
    total = 0.0
    rows = 0
    for month in chain_months(arm_folder=arm_folder):
        for seed_folder in sorted((arm_folder / month).glob("s*")):
            path = seed_folder / "predictions.parquet"
            if not path.exists():
                continue
            frame = pl.read_parquet(path).filter(
                (pl.col("series_id") == "GB") & (pl.col("row_kind") == "test")
            )
            if frame.is_empty():
                continue
            quantiles = frame.select(QUANTILE_COLUMNS).to_numpy().astype(np.float64)
            difference = quantiles[:, 5] - mean_from_quantiles(quantiles=quantiles)
            total += float(difference.sum())
            rows += len(difference)
    return total / rows, rows


def chain_summaries(*, arm_folder: Path) -> dict[str, float]:
    """Return the counts and averages of an arm's `summary.json` files.

    Args:
        arm_folder: The arm's `chains/<arm>` folder.

    Returns:
        The chain count, the share with a worse kept fine-tune state, the epoch-cap hits, and the
        mean peak GPU memory in GB and mean chain time in seconds.
    """
    summaries = [
        json.loads(path.read_text()) for path in sorted(arm_folder.glob("*/s*/summary.json"))
    ]
    summaries = [s for s in summaries if FIRST_MONTH <= s["month"] <= LAST_MONTH]
    worse = [bool(s["kept_worse_state"].get("finetune", False)) for s in summaries]
    caps = [bool(any(s["hit_epoch_cap"].values())) for s in summaries]
    return {
        "chains": float(len(summaries)),
        "kept_worse_share": float(np.mean(worse)),
        "epoch_cap_hits": float(sum(caps)),
        "peak_gpu_gb": float(np.mean([s["peak_gpu_memory_gb"] for s in summaries])),
        "seconds": float(np.mean([s["seconds"] for s in summaries])),
    }


def main() -> None:
    """Print the checks of every arm."""
    root = Path(os.environ["DATA_PATH_INTERNAL"]) / "ml-experiments"
    for arm in ("m", "q", "k"):
        folder = root / EXPERIMENT_FOLDER / "chains" / arm
        mean_gap, rows = median_minus_mean(arm_folder=folder)
        print(f"{arm}: median minus mean {mean_gap:+.1f} MW over {rows} national test rows")
        print(f"{arm}: {json.dumps(chain_summaries(arm_folder=folder))}")
    folder = root / REFERENCE_FOLDER / "chains" / "k1"
    mean_gap, rows = median_minus_mean(arm_folder=folder)
    print(f"k1: median minus mean {mean_gap:+.1f} MW over {rows} national test rows")


if __name__ == "__main__":
    main()
