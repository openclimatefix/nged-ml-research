"""Paths, families, seeds, refit dates, and run guards of experiment 791.

Experiment 791 asks whether a solar network trained on estimates of past weather (CAMS irradiance
and ERA5) shows the same autumn under-forecast as the ENS-trained network. Every output goes to the
experiment's own data folder (`DATA_DIR`), which `E00791_DATA_DIR` redirects for a smoke test.
Nothing here writes to an earlier experiment's folder.

- **Fitted families.** `A1` is the 11-input network trained on analysis weather; it is scored on
  analysis weather (arm A1) and on ENS weather (arm A2). `E0` is the same 11 inputs taken from the
  ENS ensemble means, trained and scored on ENS weather.
- **Refits.** One per month from 2025-09-01 to 2026-10-01; each fit forecasts the origins of its own
  month (refit age 0) and the next two months.
- **Guards.** The code-hash stamp, the check that imported attributes exist, and the failure-record
  idea of experiments 745 and 782, with the record going to this experiment's folder.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = os.environ.get("E00791_SMOKE") == "1"
SLUG: Final[str] = "00791-solar-network-trained-on-cams-and-era5-autumn-bias"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00791_DATA_DIR"])
    if "E00791_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
ERA5_EXTRA_DIR: Final[Path] = REAL_DIR / "inputs" / "era5_extra"
"""Open-Meteo ERA5 dew point, pressure, precipitation, and wind from `e00791_fetch_era5.py`."""
ANALYSIS_DIR: Final[Path] = DATA_DIR / "inputs" / "analysis_half_hours"
FIT_DIR: Final[Path] = DATA_DIR / "fits"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
CELL_DIR: Final[Path] = DATA_DIR / "cells"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = REAL_DIR / "review_markers"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
SLUG_782: Final[str] = "00782-solar-seasonal-bias-calendar-input-and-monthly-refits"
E782_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG_782
"""Experiment 782's data folder: the reference R is read from its stored cells, read only."""

FAILURE_EXIT_CODE: Final[int] = 3
GPU_BUSY_EXIT_CODE: Final[int] = 4
MARKER_EXIT_CODE: Final[int] = 5
BUDGET_EXIT_CODE: Final[int] = 8
GPU_MEMORY_CAP_GB: Final[float] = 12.0
GPU_HOURS_STOP: Final[float] = 3.5
"""The plan's stop line in GPU-process-hours."""

type FamilyType = Literal["A1", "E0"]
type ArmType = Literal["A1", "A2", "E0"]
FAMILIES: Final[tuple[FamilyType, ...]] = ("A1", "E0")
ARMS: Final[tuple[ArmType, ...]] = ("A1", "A2", "E0")
FAMILY_OF_ARM: Final[dict[str, str]] = {"A1": "A1", "A2": "A1", "E0": "E0"}
SEEDS: Final[tuple[int, ...]] = (300,) if SMOKE else tuple(range(300, 310))

COLUMNS: Final[tuple[str, ...]] = (
    "ghi_mean",
    "temp_mean",
    "wind_mean",
    "relative_humidity",
    "precipitation",
    "pressure_surface",
    "pl_mean",
    "cell_mean",
    "elevation_deg",
    "azimuth_sin",
    "azimuth_cos",
)
"""The 11 inputs: six weather columns, the physics-lite power and cell temperature, the sun."""
LAST_VALID: Final[datetime] = datetime(2026, 10, 31, 23, 0, tzinfo=UTC)
"""The last valid-time stamp with analysis weather (the last CAMS hour label; after sunset)."""

REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2025 + (8 + k) // 12, (8 + k) % 12 + 1, 1, tzinfo=UTC) for k in range(2 if SMOKE else 14)
)
"""The 14 first-of-month refits, 2025-09-01 to 2026-10-01."""
REFIT_GAP_DAYS: Final[int] = 1
VALIDATION_DAYS: Final[int] = 61
EPOCHS: Final[int] = 20
MIN_ELEVATION_DEG: Final[float] = 5.0
HORIZON_HOURS: Final[int] = 348
RESAMPLES: Final[int] = 2_000 if SMOKE else 20_000
DECIDING_LEVEL: Final[float] = 97.5
MIN_BLOCKS_PER_MONTH: Final[int] = 3
ORIGIN_MONTHS: Final[tuple[date, ...]] = tuple(
    date(2025 + (k + 8) // 12, (k + 8) % 12 + 1, 1) for k in range(14)
)
AUTUMN_MONTHS: Final[dict[int, tuple[date, date]]] = {
    2025: (date(2025, 9, 1), date(2025, 10, 1)),
    2026: (date(2026, 9, 1), date(2026, 10, 1)),
}


def fit_path(*, family: str, refit: datetime, seed: int) -> Path:
    """Return the quantile table of one fit; its history sits beside it as `.json`."""
    return FIT_DIR / family / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def model_dir(*, family: str) -> Path:
    """Return the folder of one family's network state files."""
    return MODEL_DIR / family


def month_add(*, start: date, months: int) -> date:
    """Return the first day of the month `months` after `start`'s month."""
    index = start.year * 12 + start.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def require_marker(*, name: str) -> None:
    """Exit with `MARKER_EXIT_CODE` unless `<data>/review_markers/<name>.ok` exists."""
    if not (MARKER_DIR / f"{name}.ok").exists():
        print(f"review marker {name}.ok is missing in {MARKER_DIR}; refusing to start", flush=True)
        sys.exit(MARKER_EXIT_CODE)


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`."""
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
        sys.exit(FAILURE_EXIT_CODE)
