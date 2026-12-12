"""Paths, families, seeds, refit dates, blocks, and run guards of experiment 795.

Experiment 795 asks whether a solar network trained on 15-minute CAMS irradiance and ERA5 weather
and fed the ENS forecast (arm A2) has a smaller bias and a smaller error than the same network
trained and fed on ENS (arm E0), by more than a trailing bias correction of E0 (arm E0B) achieves.
Every output goes to the experiment's own data folder (`DATA_DIR`), which `E00795_DATA_DIR`
redirects for a smoke test. Nothing here writes to an earlier experiment's folder.

- **Fitted families.** `E0` trains on ENS ensemble means, `A2` on analysis weather (15-minute CAMS
  and ERA5), and `E0S` (the second control) on ENS ensemble means at leads 12 to 35.5 hours only.
  Each family forecasts the rows of experiment 792's tables from the same 11 ENS columns.
- **Refits.** One per month from 2025-08-01 to 2026-11-01; each forecasts the runs of its own month
  (refit age 0).
- **Guards.** The code-hash stamp, the check that imported attributes exist, and the failure record
  of experiments 745 and 791, with the record going to this experiment's folder.
"""

import json
import math
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

import e00791_common as p791
from studies.sources import CAMS_PRODUCT_DIR, ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = os.environ.get("E00795_SMOKE") == "1"
SLUG: Final[str] = "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00795_DATA_DIR"])
    if "E00795_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
CAMS_EXTENSION_PATH: Final[Path] = (
    REAL_DIR / "inputs" / "cams15_extension" / "cams_fifteen_minute_extension.parquet"
)
CAMS_SHARED_PATH: Final[Path] = CAMS_PRODUCT_DIR / "fifteen_minute" / "cams_fifteen_minute.parquet"
CAMS_HOURLY_DIR: Final[Path] = CAMS_PRODUCT_DIR / "site_points"
ANALYSIS_DIR: Final[Path] = DATA_DIR / "inputs" / "analysis_half_hours"
"""Experiment 791's analysis half-hours, with three columns rebuilt from 15-minute CAMS."""
SLUG_791: Final[str] = "00791-solar-network-trained-on-cams-and-era5-autumn-bias"
DIR_791: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG_791
ANALYSIS_791_DIR: Final[Path] = DIR_791 / "inputs" / "analysis_half_hours"
SLUG_792: Final[str] = "00792-solar-network-extra-ens-weather-inputs"
DIR_792: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG_792
ENS_INPUT_DIR: Final[Path] = DIR_792 / "inputs"
"""Experiment 792's input tables: the 11 ENS columns, lead, daylight flag, and observed power."""
FIT_DIR: Final[Path] = DATA_DIR / "fits"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
KNOWN_ANSWER_DIR: Final[Path] = DATA_DIR / "known_answer"
MARKER_DIR: Final[Path] = REAL_DIR / "review"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
CHECKS_PATH: Final[Path] = DATA_DIR / "checks.json"

FAILURE_EXIT_CODE: Final[int] = 3
GPU_BUSY_EXIT_CODE: Final[int] = 75
MARKER_EXIT_CODE: Final[int] = 5
BUDGET_EXIT_CODE: Final[int] = 8
GPU_MEMORY_CAP_GB: Final[float] = 12.0
GPU_HOURS_WARN: Final[float] = 4.0
GPU_HOURS_STOP: Final[float] = 6.0
"""The plan's warn and stop lines in GPU-process-hours."""

type FamilyType = Literal["E0", "A2", "E0S"]
FAMILIES: Final[tuple[FamilyType, ...]] = ("E0", "A2", "E0S")
MAIN_FAMILIES: Final[tuple[FamilyType, ...]] = ("E0", "A2")
TRAINING_SOURCE: Final[dict[str, str]] = {"E0": "ens", "A2": "analysis", "E0S": "ens"}
SEEDS: Final[tuple[int, ...]] = (310,) if SMOKE else tuple(range(310, 320))
KNOWN_ANSWER_SEED: Final[int] = 300
KNOWN_ANSWER_REFIT: Final[datetime] = datetime(2025, 9, 1, tzinfo=UTC)
KNOWN_ANSWER_LIMIT_POINTS: Final[float] = 0.10
SHORT_LEAD_MAX_HOURS: Final[float] = 36.0
"""Family E0S trains on rows with a lead below this many hours."""

COLUMNS: Final[tuple[str, ...]] = p791.COLUMNS
REFIT_GAP_DAYS: Final[int] = p791.REFIT_GAP_DAYS
VALIDATION_DAYS: Final[int] = p791.VALIDATION_DAYS
EPOCHS: Final[int] = p791.EPOCHS
MIN_ELEVATION_DEG: Final[float] = p791.MIN_ELEVATION_DEG
HORIZON_HOURS: Final[int] = p791.HORIZON_HOURS
REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2025 + (7 + k) // 12, (7 + k) % 12 + 1, 1, tzinfo=UTC)
    for k in range(2 if SMOKE else 16)
)
"""The 16 first-of-month refits, 2025-08-01 to 2026-11-01 (the first only feeds E0B's window)."""
LAST_INIT: Final[datetime] = datetime(2026, 11, 27, tzinfo=UTC)
"""The last 00 UTC run of experiment 792's tables."""

ORIGIN_MONTHS: Final[tuple[date, ...]] = tuple(
    date(2025 + (k + 8) // 12, (k + 8) % 12 + 1, 1) for k in range(15)
)
"""The 15 scored origin months, 2025-09 to 2026-11."""
D_MONTHS: Final[tuple[date, ...]] = (
    date(2025, 9, 1),
    date(2025, 10, 1),
    date(2026, 9, 1),
    date(2026, 10, 1),
)
K_MONTHS: Final[tuple[date, ...]] = (date(2026, 11, 1),)
Y_MONTHS: Final[tuple[date, ...]] = ORIGIN_MONTHS[:14]
YEAR1_MONTHS: Final[tuple[date, ...]] = D_MONTHS[:2]
YEAR2_MONTHS: Final[tuple[date, ...]] = D_MONTHS[2:]
LAST_VALID_791: Final[datetime] = p791.LAST_VALID
"""Experiment 791's last valid time, for the printed check against 791's numbers."""
K_LATE_VALID_AFTER: Final[datetime] = datetime(2026, 11, 15, tzinfo=UTC)

N_BLOCKS: Final[int] = 4
MIN_BLOCKS_PER_MONTH: Final[int] = 3
RESAMPLES: Final[int] = 2_000 if SMOKE else 20_000
RNG_SEED: Final[int] = 795
INFLATION: Final[float] = math.sqrt(4.0 / 3.0)
"""Inflation of each draw's deviation from the point estimate (experiment 791's audit)."""
DECIDING_LEVEL: Final[float] = 97.5
CONTROL_LEVEL: Final[float] = 95.0
BIAS_BAR_POINTS: Final[float] = 1.0
MAE_NO_HARM_POINTS: Final[float] = 0.20
"""Pre-fit decision 2026-12-13 (manager): `supported` needs the mean-absolute-error contrast
(E0 minus A2) to be at least minus this many points. A value above plus this many is a bonus."""
MIN_SEED_SHARE: Final[float] = 0.8

E0B_WINDOW_DAYS: Final[int] = 28
E0B_LAG_DAYS: Final[int] = 1
E0B_MIN_ROWS: Final[int] = 50
E0B_CLIP: Final[tuple[float, float]] = (0.5, 2.0)
E0B_MIN_ELEVATION_DEG: Final[float] = 5.0


def fit_path(*, family: str, refit: datetime, seed: int, root: Path | None = None) -> Path:
    """Return the quantile table of one fit; its history sits beside it as `.json`."""
    return (root or FIT_DIR) / family / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def model_dir(*, family: str) -> Path:
    """Return the folder of one family's network state files."""
    return MODEL_DIR / family


def ens_input_path(*, site: str) -> Path:
    """Return experiment 792's input table of one farm."""
    return ENS_INPUT_DIR / f"{site}.parquet"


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
