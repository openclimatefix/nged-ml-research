"""Paths, arms, columns, seeds, refit dates, and run guards of experiment 792.

Experiment 792 asks whether a solar neural network that reads more of the production ENS table
(cloud cover, dew point, humidity spread, precipitation spread and type, 100 m wind, mean
sea-level pressure, and the 500 hPa height) forecasts with a lower error than the network that
reads experiment 745's 18 inputs. Every output goes to the experiment's own data folder
(`DATA_DIR`), which `E00792_DATA_DIR` redirects for a smoke test.

- **Arms.** C0 is the 18 inputs of experiment 745's arm PM. C1 adds total cloud cover (mean,
  spread, presence flag); C2 adds dew point (mean, spread) and the spread of relative humidity; C3
  adds seven columns of 100 m wind, precipitation, precipitation type, pressure, and height, with a
  presence flag; C4 adds every column. C1p is C1 with the cloud cover columns permuted across runs.
- **Refits.** One per month from 2026-03-01 to 2026-11-01; each fit forecasts the origins of its
  own month (refit age 0).
- **Guards.** The code-hash stamp, the check that imported attributes exist, and the failure
  record of experiment 745, with the record going to this experiment's folder.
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

SMOKE: Final[bool] = os.environ.get("E00792_SMOKE") == "1"
SLUG: Final[str] = "00792-solar-network-extra-ens-weather-inputs"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00792_DATA_DIR"])
    if "E00792_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
INPUT_DIR: Final[Path] = DATA_DIR / "inputs"
FIT_DIR: Final[Path] = DATA_DIR / "fits"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = REAL_DIR / "review"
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
GPU_HOURS_STOP: Final[float] = 6.0
"""The plan's stop line in GPU-process-hours."""

FIRST_INIT: Final[datetime] = datetime(2024, 4, 1, tzinfo=UTC)
LAST_INIT: Final[datetime] = datetime(2026, 11, 27, tzinfo=UTC)
"""The last 00 UTC run whose 14-day horizon is observed to 2026-12-11."""
CLOUD_FIRST_INIT: Final[datetime] = datetime(2025, 11, 21, tzinfo=UTC)
"""The first 00 UTC run of the second span that holds total cloud cover."""
GRID_END: Final[datetime] = datetime(2026, 12, 14, tzinfo=UTC)

BASE: Final[tuple[str, ...]] = (
    "ghi_mean",
    "ghi_sd",
    "temp_mean",
    "temp_sd",
    "wind_mean",
    "wind_sd",
    "relative_humidity",
    "longwave",
    "precipitation",
    "pressure_surface",
    "pl_mean",
    "pl_sd",
    "cell_mean",
    "cell_sd",
    "elevation_deg",
    "azimuth_sin",
    "azimuth_cos",
    "lead_hours",
)
"""The 18 inputs of experiment 666 and of experiment 745's arm PM."""
CLOUD: Final[tuple[str, ...]] = ("tcc_mean", "tcc_sd", "has_tcc")
HUMIDITY: Final[tuple[str, ...]] = ("dew_mean", "dew_sd", "rh_sd")
OTHER: Final[tuple[str, ...]] = (
    "wind100_mean",
    "precip_sd",
    "share_rain",
    "share_snow",
    "share_other",
    "has_ptype",
    "mslp_mean",
    "z500_mean",
)
EXTRAS: Final[tuple[str, ...]] = CLOUD + HUMIDITY + OTHER
FLAGS: Final[tuple[str, ...]] = ("has_tcc", "has_ptype")
"""Presence flags: 1 where the run holds the variable. Their NaN-free columns need no filling."""

type ArmType = Literal["C0", "C1", "C2", "C3", "C4", "C1p"]
ARMS: Final[tuple[ArmType, ...]] = ("C0", "C1", "C2", "C3", "C4", "C1p")
ARM_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "C0": BASE,
    "C1": BASE + CLOUD,
    "C2": BASE + HUMIDITY,
    "C3": BASE + OTHER,
    "C4": BASE + EXTRAS,
    "C1p": BASE + CLOUD,
}
SEEDS: Final[tuple[int, ...]] = (300,) if SMOKE else tuple(range(300, 306))
REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2026 + (2 + k) // 12, (2 + k) % 12 + 1, 1, tzinfo=UTC)
    for k in range(2 if SMOKE else 9)
)
"""The 9 first-of-month refits, 2026-03-01 to 2026-11-01."""
MIN_PRESENT_FIT_ROWS: Final[int] = 5_000
"""A fit raises when fewer fit rows than this hold a column that can be missing."""
REFIT_GAP_DAYS: Final[int] = 1
VALIDATION_DAYS: Final[int] = 61
EPOCHS: Final[int] = 20
MIN_ELEVATION_DEG: Final[float] = 5.0
RESAMPLES: Final[int] = 2_000 if SMOKE else 20_000
MIN_BLOCKS_PER_MONTH: Final[int] = 3
DEV_MONTHS: Final[tuple[date, ...]] = tuple(date(2026, 3 + k, 1) for k in range(8))
"""The 8 origin months of the development block, 2026-03 to 2026-10."""
CONFIRM_FIRST: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
CONFIRM_LAST: Final[datetime] = LAST_INIT
AUTUMN_MONTHS: Final[tuple[date, date]] = (date(2026, 9, 1), date(2026, 10, 1))


def fit_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the quantile table of one fit; its history sits beside it as `.json`."""
    return FIT_DIR / arm / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def model_dir(*, arm: str) -> Path:
    """Return the folder of one arm's network state files."""
    return MODEL_DIR / arm


def input_path(*, site: str) -> Path:
    """Return one farm's input table."""
    return INPUT_DIR / f"{site}.parquet"


def month_add(*, start: date, months: int) -> date:
    """Return the first day of the month `months` after `start`'s month."""
    index = start.year * 12 + start.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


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
