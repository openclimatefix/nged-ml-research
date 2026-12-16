"""Paths and constants shared by experiment 818's scripts.

Experiment 818 releases arm A of experiment 814 (the wind network trained with some weather masked
and replaced by the training mean of each weather column, with a missing-indicator input). Every
output goes to this experiment's own data folder (`DATA_DIR`, which `E00818_DATA_DIR` redirects for
a smoke test). Experiment 814's folder is read only, except that the release fits are written by
experiment 814's own fit driver with its data folder redirected to `RELEASE_FITS_DIR`.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00666_wind_fit as old  # ty: ignore[import-not-found]
import e00811_common as base  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00814_common as e814  # ty: ignore[import-not-found]
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00818-wind-arm-a-release-bundle-2026-12"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00818_DATA_DIR"])
    if "E00818_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
EXP814_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / e814.SLUG
"""Experiment 814's data folder: its stored arm A held-out fits, which this experiment reads."""
RELEASE_FITS_DIR: Final[Path] = DATA_DIR / "release"
"""The data folder handed to experiment 814's fit driver for the release fits."""
DEV_DIR: Final[Path] = DATA_DIR / "dev"

DEV_REFITS: Final[tuple[datetime, ...]] = base.DEV_REFITS
"""Day 0 of each month from 2025-11-01 to 2026-06-01: experiment 784's arm R refits."""
DEV_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 105))
"""Five seeds per development refit: 40 fits, the plan's 1.2 GPU-process-hour estimate."""
SHIFT_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
"""Experiment 811's 20 stored seeds, for the seed-count shift of coverage."""
DEV_END: Final[datetime] = base.DEV_END
HELD_OUT_REFITS: Final[tuple[datetime, ...]] = base.HELD_OUT_REFITS
RELEASE_REFIT: Final[datetime] = base.RELEASE_REFIT
SEEDS: Final[tuple[int, ...]] = base.SEEDS
K_GRID: Final[tuple[float, ...]] = tuple(round(0.8 + 0.025 * i, 3) for i in range(21))
"""The widening constants considered: 0.800, 0.825, ..., 1.300."""
K_FULL_WEATHER: Final[float] = 1.20
"""Experiment 811's widening constant, kept for rows whose weather is present."""
CAP: Final[float] = base.CAP
LEVELS: Final[tuple[float, ...]] = base.LEVELS

TARGET: Final[float] = 0.90
"""The share of readings the 5-95% band should hold."""
DEV_HALF_WINDOW: Final[float] = 0.02
"""The development window is the target shifted by the seed-count shift, plus or minus this."""
FLOOR: Final[float] = 0.88
"""Every lead band and every cut-off scenario must hold at least this share (shifted likewise)."""
HELD_OUT_WINDOW: Final[tuple[float, float]] = (0.87, 0.93)
HELD_OUT_FLOOR: Final[float] = 0.88
LOWER_TAIL_LIMIT: Final[float] = 0.015
UPPER_TAIL_LIMIT: Final[float] = 0.010
"""At most 1.0% of readings above q99, as experiment 811's release."""
CUTOFFS_H: Final[tuple[float, ...]] = e814.CUTOFFS_H
P1_MARGIN: Final[float] = e814.P1_MARGIN
P4_MARGIN: Final[float] = e814.P4_MARGIN
REFERENCE_TOLERANCE: Final[float] = 1e-5

GPU_STOP_SECONDS: Final[int] = 3 * 3600
GPU_WARN_SECONDS: Final[int] = int(2.5 * 3600)
GATE_REFIT: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)

claim = e814.claim
code_stamp = e814.code_stamp
write_stamp = e814.write_stamp
require_attributes = e814.require_attributes


def dev_fit_dir() -> Path:
    """Return the folder of the development fits' history files."""
    return DEV_DIR / "fits"


def dev_state_path(*, refit: datetime, seed: int) -> Path:
    """Return the network state file of a development fit."""
    return DEV_DIR / "models" / f"wind_A_{refit:%Y-%m-%d}_seed{seed}.pt"


def release_state_path(*, seed: int) -> Path:
    """Return the state file of a release fit, as experiment 814's driver writes it."""
    return RELEASE_FITS_DIR / "models" / "A" / f"wind_A_{RELEASE_REFIT:%Y-%m-%d}_seed{seed}.pt"


def held_out_state_path(*, refit: datetime, seed: int) -> Path:
    """Return the state file of one of experiment 814's stored arm A held-out fits."""
    return e814.state_path(arm="A", refit=refit, seed=seed)


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with the failure code."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        folder = DATA_DIR / "failures"
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(tz=UTC)
        record = {
            "script": Path(sys.argv[0]).name,
            "argv": sys.argv,
            "time": f"{now}",
            "exception": repr(error),
            "traceback": traceback.format_exc(),
        }
        path = folder / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(base.FAILURE_EXIT_CODE)


def fit_fill(*, train: pl.DataFrame, refit: datetime) -> np.ndarray:
    """Return arm A's fill: the mean of each weather column over the refit's fit rows.

    The fit rows have a run stamp and a valid time both before `refit` minus the 62-day stopping
    window, as in experiment 814's `fit_masked`.
    """
    cutoff = refit - timedelta(days=old.STOP_WINDOW_DAYS)
    is_fit = ((train["power_fcst_init_time"] < cutoff) & (train["valid_time"] < cutoff)).to_numpy()
    return train.filter(pl.Series(is_fit)).select(list(old.WEATHER)).mean().to_numpy()[0]
