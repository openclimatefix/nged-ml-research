"""Paths, families, seeds, refit dates, blocks, and run guards of experiment 782.

Experiment 782 asks whether the solar network's seasonal bias goes away with monthly refits, a
calendar input, or both. Every output goes to the experiment's own data folder (`DATA_DIR`), which
`E00782_DATA_DIR` redirects for a smoke test. Nothing here writes to an earlier experiment's folder.

- **Families.** N0 is experiment 745's arm PM network with its 18 inputs. NC adds the sine and the
  cosine of the day of the year of the valid time (20 inputs). NP is NC with the day of the year
  replaced by a fixed random permutation of its 366 values, the placebo of the plan.
- **Refits.** One per month from 2025-09-01 to 2026-10-01; each fit forecasts the origins of its own
  month and of the next two months, so each origin month is scored at refit ages 0, 1, and 2.
- **Guards.** The code-hash stamp, the check that imported attributes exist, and the failure record
  of experiment 745 are reused; the failure record goes to this experiment's folder.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = os.environ.get("E00782_SMOKE") == "1"
"""A smoke test: two origin months and 1 or 2 seeds, with no observed power from 2025-11-01 on."""
SLUG: Final[str] = "00782-solar-seasonal-bias-calendar-input-and-monthly-refits"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00782_DATA_DIR"])
    if "E00782_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
FIT_DIR: Final[Path] = DATA_DIR / "fits"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
CELL_DIR: Final[Path] = DATA_DIR / "cells"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG / "review_markers"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
LABELS_PATH: Final[Path] = DATA_DIR / "private" / "labels.json"

FAILURE_EXIT_CODE: Final[int] = 3
GPU_BUSY_EXIT_CODE: Final[int] = 4
MARKER_EXIT_CODE: Final[int] = 5
BUDGET_EXIT_CODE: Final[int] = 8
GPU_MEMORY_CAP_GB: Final[float] = 12.0
GPU_HOURS_STOP: Final[float] = 9.0
"""The plan's stop line in GPU-process-hours; a fit script stops before the next fit above it."""

type FamilyType = Literal["N0", "NC", "NP"]
FAMILIES: Final[tuple[FamilyType, ...]] = ("N0", "NC", "NP")
SEEDS_MAIN: Final[tuple[int, ...]] = (300, 301) if SMOKE else tuple(range(300, 320))
"""The 20 seeds of families N0 and NC, production's count; 300-309 and 310-319 are the halves."""
SEEDS_NP: Final[tuple[int, ...]] = (300,) if SMOKE else tuple(range(300, 305))
SEEDS_OF: Final[dict[str, tuple[int, ...]]] = {
    "N0": SEEDS_MAIN,
    "NC": SEEDS_MAIN,
    "NP": SEEDS_NP,
}
CALENDAR_COLUMNS: Final[tuple[str, ...]] = ("cal_sin", "cal_cos")
PERMUTATION_SEED: Final[int] = 782
DAYS_IN_YEAR: Final[float] = 365.25

REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2025 + (8 + k) // 12, (8 + k) % 12 + 1, 1, tzinfo=UTC)
    for k in range(2 if SMOKE else 14)
)
"""The 14 first-of-month refits, 2025-09-01 to 2026-10-01."""
QUARTERLY_REFITS: Final[tuple[datetime, ...]] = (
    (datetime(2025, 9, 1, tzinfo=UTC),)
    if SMOKE
    else (
        datetime(2025, 11, 1, tzinfo=UTC),
        datetime(2026, 2, 1, tzinfo=UTC),
        datetime(2026, 5, 1, tzinfo=UTC),
        datetime(2026, 8, 1, tzinfo=UTC),
    )
)
"""The refits that the quarterly arms serve three months each, as experiment 745 does."""
ORIGIN_MONTHS: Final[tuple[date, ...]] = tuple(
    date(2025 + (k + (8 if SMOKE else 10)) // 12, (k + (8 if SMOKE else 10)) % 12 + 1, 1)
    for k in range(2 if SMOKE else 12)
)
"""The 12 origin months scored, 2025-11 to 2026-10."""
AGES: Final[tuple[int, ...]] = (0,) if SMOKE else (0, 1, 2)

DEV_FIRST_ORIGIN: Final[date] = date(2025, 9, 1) if SMOKE else date(2025, 11, 1)
DEV_LAST_ORIGIN: Final[date] = date(2025, 10, 31) if SMOKE else date(2026, 6, 16)
CONF_FIRST_ORIGIN: Final[date] = date(2099, 1, 1) if SMOKE else date(2026, 7, 1)
DEV_MONTHS: Final[tuple[date, ...]] = ORIGIN_MONTHS if SMOKE else ORIGIN_MONTHS[:8]
CONF_MONTHS: Final[tuple[date, ...]] = () if SMOKE else ORIGIN_MONTHS[8:]
OBSERVED_END: Final[datetime | None] = datetime(2025, 11, 1, tzinfo=UTC) if SMOKE else None
"""In a smoke test no observed power from this instant on is read."""
HIGH_BIAS_DEV: Final[tuple[int, ...]] = (9, 10) if SMOKE else (2, 3, 4)
HIGH_BIAS_CONF: Final[tuple[int, ...]] = (8, 9, 10)
"""Calendar months of SB_high in each block (pre-registered)."""
BLOCKS_PER_MONTH: Final[int] = 4
"""A month's origins fall in 4 blocks of 7 days; days 22 to the end of the month form the last."""
MIN_BLOCKS_PER_MONTH: Final[int] = 3
"""A development month needs 3 non-empty blocks; June has 3, as its origins stop on 16 June."""
LOSS_COLUMNS: Final[tuple[str, ...]] = (
    "crps",
    "mae",
    "pin01",
    "pin05",
    "pin95",
    "pin99",
    "tail",
    "le05",
    "le95",
    "lt01",
    "gt99",
)

MIN_ELEVATION_DEG: Final[float] = 5.0
RESAMPLES: Final[int] = 2_000 if SMOKE else 100_000
FAMILY_SIZE: Final[int] = 13
DEV_LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / FAMILY_SIZE)
CONF_LEVEL: Final[float] = 95.0
CRPS_LIMIT: Final[float] = 0.02
Q01_LIMIT: Final[float] = 0.05
TAIL_LIMIT: Final[float] = 0.05
Q99_SHARE_MIN: Final[float] = 0.005
CRPS_REPRO_LIMIT: Final[float] = 0.03
REMOVE_SHARE: Final[float] = 0.5
CONF_SHARE: Final[float] = 0.25
RUN_TO_ORIGIN_HOURS: Final[int] = 12
HORIZON_HOURS: Final[int] = 348
"""Leads below this many hours from the 00 UTC run are forecast (12 to 347.5 h)."""
SEED_CELL_HALVES: Final[tuple[tuple[int, ...], tuple[int, ...]]] = (
    ((300,), (301,)) if SMOKE else (tuple(range(300, 310)), tuple(range(310, 320)))
)

REFIT_GAP_DAYS: Final[int] = 1
VALIDATION_DAYS: Final[int] = 61
EPOCHS: Final[int] = 20


def fit_dir(*, family: str) -> Path:
    """Return the folder of one family's per-refit, per-seed quantile tables and loss histories."""
    return FIT_DIR / family


def model_dir(*, family: str) -> Path:
    """Return the folder of one family's network state files."""
    return MODEL_DIR / family


def fit_path(*, family: str, refit: datetime, seed: int) -> Path:
    """Return the quantile table of one fit; its history sits beside it as `.json`."""
    return fit_dir(family=family) / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def month_add(*, start: date, months: int) -> date:
    """Return the first day of the month `months` after `start`'s month."""
    index = start.year * 12 + start.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def calendar_columns(*, valid_time: pl.Series, permuted: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return the sine and the cosine of the day of the year of each valid time.

    The pair is a function of the valid time alone, so it is known at the origin. A half-hour's
    stamp is the end of the period, so the day is that of the stamp minus 15 minutes.

    Args:
        valid_time: The valid times, as a UTC datetime series.
        permuted: True for family NP, whose day of the year goes through a fixed random permutation
            of its 366 values before the sine and cosine.

    Returns:
        The sine and the cosine, each as an array.
    """
    day = valid_time.dt.offset_by("-15m").dt.ordinal_day().to_numpy().astype(np.int64)
    if permuted:
        permutation = np.random.default_rng(PERMUTATION_SEED).permutation(366) + 1
        day = permutation[day - 1]
    angle = 2.0 * np.pi * (day - 1) / DAYS_IN_YEAR
    return np.sin(angle), np.cos(angle)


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
