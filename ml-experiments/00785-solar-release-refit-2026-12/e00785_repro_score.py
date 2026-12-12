"""Score experiment 785's reproduction refit (2026-05-01) against experiment 745's PM30.

Both sets of fits are scored by this one function on the same rows: the daylight half-hours of the
runs from 2026-05-01 whose valid time is before 2026-07-01 and whose observed power is finite. The
observed power is the `actual` column of experiment 745's stored PM inputs times each farm's
effective capacity. Quantiles and power are divided by the refit's capacity scale (`new_mw`, the
99.9th percentile of cleaned power over the 730 days before 2026-05-01), so the unit is points of
that scale. The served forecast is the mean of the seeds' quantiles, level by level, then sorted.

Seed noise: 500 random 20-of-30 subsets of PM30's seeds give the spread of a served 20-seed CRPS;
that spread is scaled by 1/sqrt(10/29) to undo the overlap between subsets, and by sqrt(2) for
the difference of two independent 20-seed means. The reproduction passes when the absolute
difference in served daylight CRPS between the new fits and PM30's seeds 100 to 119 is at most two
such standard deviations.

    PYTHONPATH=ml-experiments/00666-<slug> uv run --no-sync python e00785_repro_score.py
"""

import json
import os
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

REFIT: Final[str] = "2026-05-01"
SEEDS_NEW: Final[tuple[int, ...]] = tuple(range(100, 120))
SEEDS_OLD_ALL: Final[tuple[int, ...]] = tuple(range(100, 130))
SCORED_BEFORE: Final[str] = "2026-07-01"
SUBSETS: Final[int] = 500
OLD: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00745-ens-interpolation-fast-path-for-shipping-models"
NEW: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00785-solar-release-refit-2026-12"
    / "runs"
    / f"torch-{os.environ['E00785_TORCH']}"
    / "repro"
)
LEVELS: Final[np.ndarray] = np.asarray(common.LEVELS, dtype=np.float64)


def load_cube(*, folder: Path, seeds: tuple[int, ...], rows: pl.DataFrame) -> np.ndarray:
    """Return quantiles over the capacity scale as (seeds, rows, levels) on `rows`' keys."""
    keys = ["series", "init_time", "time"]
    cube = np.empty((len(seeds), rows.height, len(common.QUANTILES)))
    for i, seed in enumerate(seeds):
        fit = pl.read_parquet(folder / f"refit={REFIT}_seed={seed}.parquet")
        joined = rows.select(*keys, "new_mw").join(
            fit.select(*keys, *common.QUANTILES),
            on=keys,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if joined.select(pl.col("q50").null_count()).item() or not joined.select(*keys).equals(
            rows.select(*keys)
        ):
            msg = f"seed {seed}: the fit does not cover the scored rows in order"
            raise ValueError(msg)
        cube[i] = joined.select(common.QUANTILES).to_numpy() / joined["new_mw"].to_numpy()[:, None]
    return cube


def crps_and_mae(*, quantiles: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Return the mean CRPS and the mean absolute error of the median, in points of the scale."""
    d = actual[:, None] - np.sort(quantiles, axis=1)
    crps = 100.0 * np.maximum(LEVELS * d, (LEVELS - 1.0) * d).mean(axis=1)
    return float(crps.mean()), float(100.0 * np.abs(d[:, 5]).mean())


def main() -> None:
    """Print and store the reproduction check."""
    sites = pv_sites()
    capacity = dict(zip(sites["site"], sites["effective_capacity_mw"], strict=True))
    new_fit = pl.read_parquet(NEW / "fits" / "PM30" / f"refit={REFIT}_seed=100.parquet")
    inputs = pl.concat(
        [
            pl.scan_parquet(NEW / "solar_inputs" / "PM" / f"{s}.parquet")
            .filter(pl.col("daylight") & (pl.col("init_time") >= new_fit["init_time"].min()))
            .select("series", "init_time", "time", "actual")
            .collect()
            for s in sites["site"]
        ]
    )
    rows = (
        new_fit.select("series", "init_time", "time", "new_mw")
        .filter(pl.col("time") < pl.lit(SCORED_BEFORE).str.to_datetime(time_zone="UTC"))
        .join(inputs, on=["series", "init_time", "time"])
        .filter(pl.col("actual").is_finite())
    )
    actual = (
        rows["actual"].to_numpy()
        * rows["series"].replace_strict(capacity, return_dtype=pl.Float64).to_numpy()
        / rows["new_mw"].to_numpy()
    )
    print(f"scored rows: {rows.height:,}; farms: {rows['series'].n_unique()}", flush=True)
    old = load_cube(folder=OLD / "fits" / "PM30", seeds=SEEDS_OLD_ALL, rows=rows)
    new = load_cube(folder=NEW / "fits" / "PM30", seeds=SEEDS_NEW, rows=rows)

    def served(cube: np.ndarray) -> tuple[float, float]:
        return crps_and_mae(quantiles=np.sort(cube, axis=2).mean(axis=0), actual=actual)

    old20 = served(old[:20])
    old30 = served(old)
    new20 = served(new)
    per_seed_old = [crps_and_mae(quantiles=old[i], actual=actual)[0] for i in range(30)]
    per_seed_new = [crps_and_mae(quantiles=new[i], actual=actual)[0] for i in range(20)]
    rng = np.random.default_rng(785)
    subsets = [served(old[rng.choice(30, size=20, replace=False)])[0] for _ in range(SUBSETS)]
    sd = float(np.std(subsets, ddof=1) / np.sqrt(10 / 29) * np.sqrt(2))
    diff = new20[0] - old20[0]
    result = {
        "rows": rows.height,
        "pm30_seeds_100_119_served_crps": old20[0],
        "pm30_seeds_100_129_served_crps": old30[0],
        "new_seeds_100_119_served_crps": new20[0],
        "pm30_seeds_100_119_served_mae_median": old20[1],
        "new_seeds_100_119_served_mae_median": new20[1],
        "per_seed_crps_mean_pm30": float(np.mean(per_seed_old)),
        "per_seed_crps_mean_new": float(np.mean(per_seed_new)),
        "per_seed_crps_sd_pm30": float(np.std(per_seed_old, ddof=1)),
        "per_seed_crps_sd_new": float(np.std(per_seed_new, ddof=1)),
        "difference_new_minus_pm30": diff,
        "sd_of_difference_of_two_20_seed_means": sd,
        "passes_within_two_sd": bool(abs(diff) <= 2 * sd),
    }
    print(json.dumps(result, indent=2), flush=True)
    tmp = NEW / "repro_check.json.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.rename(NEW / "repro_check.json")


if __name__ == "__main__":
    main()
