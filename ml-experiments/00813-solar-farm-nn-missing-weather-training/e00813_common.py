"""Paths, constants, and the failure guard of experiment 813 (solar network, missing weather).

Every output goes under `DATA_DIR`. No script here writes into the data folder of an earlier
experiment. `E00813_DATA_DIR` redirects `DATA_DIR` for a smoke test.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00813-solar-farm-nn-missing-weather-training"
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
DATA_DIR: Final[Path] = (
    Path(os.environ["E00813_DATA_DIR"]) if "E00813_DATA_DIR" in os.environ else REAL_DIR
)
SMOKE: Final[bool] = DATA_DIR != REAL_DIR
MARKER_DIR: Final[Path] = REAL_DIR / "review"
FIT_DIR: Final[Path] = DATA_DIR / "fits"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
FALLBACK_DIR: Final[Path] = DATA_DIR / "fallback"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
FAILURE_DIR: Final[Path] = DATA_DIR / "failures"
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"

SLUG_795: Final[str] = "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens"
DIR_795: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG_795
SLUG_807: Final[str] = "00807-solar-calibrator-coverage-loss"

FAILURE_EXIT_CODE: Final[int] = 3
MARKER_EXIT_CODE: Final[int] = 5
BUDGET_EXIT_CODE: Final[int] = 8
GPU_HOURS_WARN: Final[float] = 8.0
GPU_HOURS_STOP: Final[float] = 10.0

ARMS: Final[tuple[str, ...]] = ("A", "B", "C")
SEEDS: Final[tuple[int, ...]] = (310, 311) if SMOKE else (310, 311, 312, 313, 314)
CONTROL_SEEDS: Final[tuple[int, ...]] = (310, 311, 312, 313, 314)
"""Experiment 795's seeds, which the gate compares against."""
QUANTILE_CAP: Final[float] = 1.025

WEATHER: Final[tuple[str, ...]] = (
    "ghi_mean",
    "temp_mean",
    "wind_mean",
    "relative_humidity",
    "precipitation",
    "pressure_surface",
    "pl_mean",
    "cell_mean",
)
"""The 8 weather columns of the 11 inputs; the other 3 are sun position and are never missing."""
SD_COLUMN: Final[dict[str, str]] = {
    "ghi_mean": "ghi_sd",
    "temp_mean": "temp_sd",
    "wind_mean": "wind_sd",
    "relative_humidity": "rh_sd",
    "precipitation": "precip_sd",
    "pl_mean": "pl_sd",
    "cell_mean": "cell_sd",
}
"""The stored member standard deviation of each weather column (`pressure_surface` has none)."""
SD_EXTRA: Final[tuple[str, ...]] = tuple(sorted(set(SD_COLUMN.values())))
N_MEMBERS: Final[int] = 51

CUTOFF_HOURS: Final[tuple[int, ...]] = (96, 168, 240)
SHORT_RUN_HOURS: Final[tuple[int, ...]] = (24, 48)
CELL_SHARES: Final[tuple[float, ...]] = (0.25, 0.5, 0.75)
MEMBER_COUNTS: Final[tuple[int, ...]] = (25, 10, 2)
TRAIN_PATTERN_WEIGHTS: Final[dict[str, float]] = {
    "full": 0.25,
    "whole": 0.20,
    "cutoff": 0.15,
    "short": 0.10,
    "cells": 0.15,
    "members": 0.15,
}
CONFIGS: Final[tuple[str, ...]] = ("full", "whole", "members25", "members10", "members2")
"""The five forecasts each fit stores; every cut-off, short-run, and cells configuration is a row
subset of `whole`, because a masked row's input does not depend on the other rows."""
CLIM_WINDOWS_DAYS: Final[tuple[int, ...]] = (31, 61, 121)
CLIM_MIN_COUNT: Final[int] = 5
"""A day-of-year and half-hour cell uses the narrowest window with at least this many values."""


def log_time(*, job: str, device: str, start: float, end: float) -> None:
    """Append one line of the time log: job, device, start and end in UTC, seconds."""
    import csv

    TIME_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not TIME_LOG_PATH.exists()
    with TIME_LOG_PATH.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["job", "device", "start_utc", "end_utc", "seconds", "status"])
        writer.writerow(
            [
                job,
                device,
                datetime.fromtimestamp(start, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                datetime.fromtimestamp(end, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                f"{end - start:.1f}",
                "ok",
            ]
        )


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        FAILURE_DIR.mkdir(parents=True, exist_ok=True)
        now = datetime.now(tz=UTC)
        record = {
            "script": Path(sys.argv[0]).name,
            "argv": sys.argv,
            "time": f"{now}",
            "exception": repr(error),
            "traceback": traceback.format_exc(),
        }
        path = FAILURE_DIR / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(FAILURE_EXIT_CODE)
