"""Measure how far the 20-seed fits made with torch 2.15.0 are from those made with torch 2.14.1.

For each set of fits (the reproduction refit at 2026-05-01 and the release refit at 2026-12-01) and
each seed, the script joins the two versions' fit tables on farm, run, and half-hour and prints the
mean and the largest absolute difference of the median (q50) and of q99, in points of the refit's
capacity scale. It also prints the same two differences for the served forecast, the mean over the
20 seeds of each seed's sorted quantiles. Seeds that differ little between versions show that the
two environments agree; large per-seed differences with small served differences show that the
version moves single networks and not the ensemble.

    PYTHONPATH=<666 folder> uv run --no-sync python e00785_torch_gap.py
"""

import json
from pathlib import Path
from typing import Final

import e00666_common as common
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

RUNS: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00785-solar-release-refit-2026-12" / "runs"
SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
SETS: Final[dict[str, str]] = {"repro": "2026-05-01", "release": "2026-12-01"}
KEYS: Final[list[str]] = ["series", "init_time", "time"]
Q50: Final[int] = common.QUANTILES.index("q50")
Q99: Final[int] = common.QUANTILES.index("q99")


def load(*, version: str, part: str, refit: str, seed: int) -> pl.DataFrame:
    """Return one seed's fit table, sorted by the keys."""
    path = RUNS / f"torch-{version}" / part / "fits" / "PM30" / f"refit={refit}_seed={seed}.parquet"
    return pl.read_parquet(path).sort(KEYS)


def stored_745_gap() -> dict[str, float]:
    """Return the largest and mean difference of the 2.14.1 reproduction from experiment 745's PM30.

    Both are quantile tables of the same seeds (100 to 119) at the 2026-05-01 refit, so a difference
    of zero means the new pipeline reproduces the stored fits bit for bit.
    """
    largest, total, count = 0.0, 0.0, 0
    for seed in SEEDS:
        stored = pl.read_parquet(
            ML_EXPERIMENTS_DATA_DIR
            / "00745-ens-interpolation-fast-path-for-shipping-models"
            / "fits"
            / "PM30"
            / f"refit=2026-05-01_seed={seed}.parquet"
        ).sort(KEYS)
        new = load(version="2.14.1", part="repro", refit="2026-05-01", seed=seed)
        if not stored.select(KEYS).equals(new.select(KEYS)):
            msg = f"seed {seed}: the rows differ from experiment 745's"
            raise AssertionError(msg)
        diff = np.abs(
            stored.select(common.QUANTILES).to_numpy() - new.select(common.QUANTILES).to_numpy()
        )
        largest = max(largest, float(diff.max()))
        total += float(diff.sum())
        count += diff.size
    return {"largest_abs_diff_mw": largest, "mean_abs_diff_mw": total / count}


def main() -> None:
    """Print and store the differences between the two torch versions."""
    result: dict[str, dict[str, float]] = {}
    for part, refit in SETS.items():
        old_cube, new_cube, scale = [], [], None
        per_seed_median = []
        for seed in SEEDS:
            old = load(version="2.15.0", part=part, refit=refit, seed=seed)
            new = load(version="2.14.1", part=part, refit=refit, seed=seed)
            if not old.select(KEYS).equals(new.select(KEYS)):
                msg = f"{part} seed {seed}: the rows differ between versions"
                raise AssertionError(msg)
            scale = old["new_mw"].to_numpy()
            old_cube.append(
                np.sort(old.select(common.QUANTILES).to_numpy(), axis=1) / scale[:, None]
            )
            new_cube.append(
                np.sort(new.select(common.QUANTILES).to_numpy(), axis=1) / scale[:, None]
            )
            per_seed_median.append(
                100.0 * np.abs(old_cube[-1][:, Q50] - new_cube[-1][:, Q50]).mean()
            )
        old_served = np.mean(old_cube, axis=0)
        new_served = np.mean(new_cube, axis=0)
        diff_seed_median = [
            100.0 * np.abs(a[:, Q50] - b[:, Q50]) for a, b in zip(old_cube, new_cube, strict=True)
        ]
        result[part] = {
            "rows": float(len(old_served)),
            "per_seed_median_mean_abs_diff_mean_over_seeds": float(np.mean(per_seed_median)),
            "per_seed_median_mean_abs_diff_max_over_seeds": float(np.max(per_seed_median)),
            "per_seed_median_largest_abs_diff": float(np.max(diff_seed_median)),
            "served_median_mean_abs_diff": float(
                100.0 * np.abs(old_served[:, Q50] - new_served[:, Q50]).mean()
            ),
            "served_median_largest_abs_diff": float(
                100.0 * np.abs(old_served[:, Q50] - new_served[:, Q50]).max()
            ),
            "served_q99_mean_abs_diff": float(
                100.0 * np.abs(old_served[:, Q99] - new_served[:, Q99]).mean()
            ),
        }
        print(part, json.dumps(result[part], indent=2), flush=True)
    result["torch_2_14_1_against_745_pm30"] = stored_745_gap()
    print(json.dumps(result["torch_2_14_1_against_745_pm30"]), flush=True)
    target = RUNS / "torch_gap.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.rename(target)


if __name__ == "__main__":
    main()
