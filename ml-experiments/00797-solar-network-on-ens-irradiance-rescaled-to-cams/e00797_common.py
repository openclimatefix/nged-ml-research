"""Paths, arms, rho's definition, refits, blocks, and run guards of experiment 797.

Experiment 797 asks whether experiment 795's 11-input solar network, trained and fed on ENS inputs
whose irradiance is multiplied by the recent ratio rho of CAMS to ENS irradiance (arm E0C), has a
smaller autumn bias than the same network on unscaled ENS inputs (arm E0), without the CRPS harm of
arm A2, and by more than a trailing 28-day bias correction of E0 (arm E0B) achieves. Every output
goes to this experiment's own data folder (`DATA_DIR`), which `E00797_DATA_DIR` redirects for a
smoke test. Nothing here writes to an earlier experiment's folder. Seeds, refits, block months, and
bootstrap constants come from `e00795_common`, so a smoke test also sets `E00795_SMOKE=1` (the
launcher does) and never sets `E00795_DATA_DIR`.

- **rho(R, d).** For run R and lead-day band d, the sum of CAMS half-hour irradiance over the sum of
  ENS `ghi_mean`, over the six farms' half-hours with the sun at least 5 degrees up whose band is d
  and whose valid time lies from 30 days to 2 days before R. Clipped to [0.70, 1.30]; 1.0 when the
  window holds under 200 rows.
- **Guards.** The code-hash stamp, the attribute check, and the failure record of experiment 795,
  with the record going to this experiment's folder.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import e00795_common as p795
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = os.environ.get("E00797_SMOKE") == "1"
SLUG: Final[str] = "00797-solar-network-on-ens-irradiance-rescaled-to-cams"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00797_DATA_DIR"])
    if "E00797_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
INPUT_DIR: Final[Path] = DATA_DIR / "inputs"
RHO_PATH: Final[Path] = INPUT_DIR / "rho.parquet"
FIT_DIR: Final[Path] = DATA_DIR / "fits"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
KNOWN_ANSWER_DIR: Final[Path] = DATA_DIR / "known_answer"
MARKER_DIR: Final[Path] = REAL_DIR / "review"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
CHECKS_PATH: Final[Path] = DATA_DIR / "checks.json"
STORED_795_DIR: Final[Path] = p795.REAL_DIR
"""Experiment 795's data folder, read only (its E0 and A2 fits)."""

FAILURE_EXIT_CODE: Final[int] = p795.FAILURE_EXIT_CODE
GPU_BUSY_EXIT_CODE: Final[int] = p795.GPU_BUSY_EXIT_CODE
MARKER_EXIT_CODE: Final[int] = p795.MARKER_EXIT_CODE
BUDGET_EXIT_CODE: Final[int] = p795.BUDGET_EXIT_CODE
GPU_MEMORY_CAP_GB: Final[float] = p795.GPU_MEMORY_CAP_GB
GPU_HOURS_WARN: Final[float] = 2.0
GPU_HOURS_STOP: Final[float] = 3.0
"""The plan's warn and stop lines in GPU-process-hours."""

FAMILY: Final[str] = "E0C"
SEEDS: Final[tuple[int, ...]] = p795.SEEDS
REFITS: Final[tuple[datetime, ...]] = p795.REFITS
KNOWN_ANSWER_SEED: Final[int] = 310
KNOWN_ANSWER_REFIT: Final[datetime] = datetime(2025, 9, 1, tzinfo=UTC)
KNOWN_ANSWER_LIMIT_POINTS: Final[float] = 0.10
COLUMNS: Final[tuple[str, ...]] = p795.COLUMNS
REPLACED_COLUMNS: Final[tuple[str, ...]] = ("ghi_mean", "pl_mean", "cell_mean")
LAST_INIT: Final[datetime] = p795.LAST_INIT
MIN_ELEVATION_DEG: Final[float] = p795.MIN_ELEVATION_DEG
HORIZON_HOURS: Final[int] = p795.HORIZON_HOURS

RHO_WINDOW_DAYS: Final[int] = 30
RHO_LAG_DAYS: Final[int] = 2
RHO_CLIP: Final[tuple[float, float]] = (0.70, 1.30)
RHO_MIN_ROWS: Final[int] = 200
BAND_HOURS: Final[float] = 24.0
FIRST_LEAD_HOURS: Final[float] = 12.0
N_BANDS: Final[int] = 14
LEAD_RANGE: Final[tuple[float, float]] = (12.0, 347.5)
LAST_CAMS_VALID: Final[datetime] = datetime(2026, 11, 30, tzinfo=UTC)

ORIGIN_MONTHS: Final[tuple[date, ...]] = p795.ORIGIN_MONTHS
D_MONTHS: Final[tuple[date, ...]] = p795.D_MONTHS
K_MONTHS: Final[tuple[date, ...]] = p795.K_MONTHS
Y_MONTHS: Final[tuple[date, ...]] = p795.Y_MONTHS
YEAR1_MONTHS: Final[tuple[date, ...]] = p795.YEAR1_MONTHS
YEAR2_MONTHS: Final[tuple[date, ...]] = p795.YEAR2_MONTHS
RESAMPLES: Final[int] = p795.RESAMPLES
RNG_SEED: Final[int] = 797
INFLATION: Final[float] = p795.INFLATION
DECIDING_LEVEL: Final[float] = p795.DECIDING_LEVEL
CONTROL_LEVEL: Final[float] = p795.CONTROL_LEVEL
BIAS_BAR_POINTS: Final[float] = p795.BIAS_BAR_POINTS
MAE_NO_HARM_POINTS: Final[float] = p795.MAE_NO_HARM_POINTS
MIN_SEEDS_PER_REFIT: Final[int] = 3
SEED_SHARE_NEEDED: Final[int] = 8
"""`supported` needs a positive D bias contrast in at least this many of the 10 seeds."""


def fit_path(*, refit: datetime, seed: int, root: Path | None = None) -> Path:
    """Return the quantile table of one E0C fit; its history sits beside it as `.json`."""
    return (root or FIT_DIR) / FAMILY / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def input_path(*, site: str) -> Path:
    """Return this experiment's input table of one farm."""
    return INPUT_DIR / f"{site}.parquet"


def band_expr() -> pl.Expr:
    """Return the Polars expression of the lead-day band (1 to 14) of a `lead_hours` column."""
    return (((pl.col("lead_hours") - FIRST_LEAD_HOURS) // BAND_HOURS).cast(pl.Int64) + 1).alias(
        "band"
    )


def window_bounds(*, run: datetime) -> tuple[datetime, datetime]:
    """Return the first and last valid time (inclusive) that rho of run `run` may read."""
    return run - timedelta(days=RHO_WINDOW_DAYS), run - timedelta(days=RHO_LAG_DAYS)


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
