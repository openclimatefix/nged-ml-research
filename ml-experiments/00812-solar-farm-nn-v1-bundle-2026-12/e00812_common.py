"""Paths, constants, and write guards of experiment 812 (the "Solar farm neural net v1" bundle).

Every output of experiment 812 goes under `DATA_DIR`. No script of this experiment writes into the
data folder of experiment 785, 795, 806, 807, or 808: they are read-only inputs. `safe_output`
refuses any output path outside `DATA_DIR`, and `E00812_DATA_DIR` redirects `DATA_DIR` for a
smoke test.
"""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00812-solar-farm-nn-v1-bundle-2026-12"
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
DATA_DIR: Final[Path] = (
    Path(os.environ["E00812_DATA_DIR"]) if "E00812_DATA_DIR" in os.environ else REAL_DIR
)
SMOKE: Final[bool] = "E00812_DATA_DIR" in os.environ and DATA_DIR != REAL_DIR
MARKER_DIR: Final[Path] = REAL_DIR / "review"
"""Review markers always live in the real folder, also in a smoke test."""

EXPERIMENT_DIRS: Final[dict[int, Path]] = {
    785: ML_EXPERIMENTS_DATA_DIR / "00785-solar-release-refit-2026-12",
    795: ML_EXPERIMENTS_DATA_DIR / "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens",
    806: ML_EXPERIMENTS_DATA_DIR / "00806-solar-a2-calibration-network",
    807: ML_EXPERIMENTS_DATA_DIR / "00807-solar-calibrator-coverage-loss",
    808: ML_EXPERIMENTS_DATA_DIR / "00808-solar-input-refresh-2026-12",
}
"""The read-only data folders of the earlier experiments this experiment reads."""

A2_DIR: Final[Path] = DATA_DIR / "a2"
CALIBRATOR_DIR: Final[Path] = DATA_DIR / "calibrator"
DECEMBER_DIR: Final[Path] = DATA_DIR / "december_inputs"
CLIMATOLOGY_DIR: Final[Path] = DATA_DIR / "climatology"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
BUNDLE_DIR: Final[Path] = DATA_DIR / "bundle"
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
FAILURE_DIR: Final[Path] = DATA_DIR / "failures"

REFIT: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
CUTOFF: Final[datetime] = REFIT - timedelta(days=1)
"""Training half-hours have a valid time before this; both stages share it."""
REFIT_MONTH: Final[str] = "2026-12"
A2_SEEDS: Final[tuple[int, ...]] = tuple(range(310, 320))
CALIBRATOR_SEED_BASE: Final[int] = 8070
CALIBRATOR_SEEDS: Final[int] = 5
QUANTILE_CAP: Final[float] = 1.025
CALIBRATOR_MIN_ELEVATION_DEG: Final[float] = 0.0
"""The calibrator is applied where the apparent elevation is above this (R0)."""
V_CLEAN_MIN_ELEVATION_DEG: Final[float] = 5.0
MODEL_LAST_LEAD_HOURS: Final[float] = 347.5
CONTRACT_LAST_LEAD_HOURS: Final[float] = 371.5
MAX_LEAD_HOURS: Final[float] = 348.0
COMPONENT_KIND: Final[str] = "solar_farm_nn_v1"
BUNDLE_NAME: Final[str] = "Solar farm neural net v1"

FAILURE_EXIT_CODE: Final[int] = 3
MARKER_EXIT_CODE: Final[int] = 5
CPU_STOP_EXIT_CODE: Final[int] = 8
GPU_BUSY_EXIT_CODE: Final[int] = 75
GPU_HOURS_STOP: Final[float] = 1.0
CPU_HOURS_STOP: Final[float] = 3.0


def safe_output(*, path: Path) -> Path:
    """Return `path` if it lies inside `DATA_DIR`, and raise otherwise.

    Args:
        path: An output path.

    Returns:
        The resolved path.

    Raises:
        ValueError: If the path is outside this experiment's data folder.
    """
    resolved = path.resolve()
    if not resolved.is_relative_to(DATA_DIR.resolve()):
        msg = f"refusing to write outside {DATA_DIR}: {resolved}"
        raise ValueError(msg)
    return resolved
