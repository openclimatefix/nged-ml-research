"""Paths, arms, folds, constants, and run guards of experiment 806.

Experiment 806 asks whether a small neural network (the calibrator), fed the 11 quantiles of arm A2
of experiment 795, the ENS ensemble spread of four weather variables, the lead, the sun elevation,
and the month, can output forecast ranges whose CRPS is no worse than arm E0's while keeping A2's
smaller autumn bias. A2 itself is frozen. Every output goes to this experiment's own data folder
(`DATA_DIR`), which `E00806_DATA_DIR` redirects for a smoke test. Nothing here writes to the data
folder of experiment 795 or 796.

- **Arms.** `E0`, `A2`, `E0B`, and `A2S` come from experiments 795 and 796's stored tables. The
  calibrator arms are `Cmed` and `Call` (deciding) and the ablations `CmedNM` and `CallNM` (no month
  inputs), `CmedNS` (no ENS spread inputs), and `CmedLate` (trained on mature refits only).
- **Environment.** Only the A2 refit worker may set `E00795_DATA_DIR`, and no process sets
  `E00796_DATA_DIR`; `assert_environment` refuses to run otherwise.
"""

import hashlib
import json
import os
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import e00666_common as common
import e00795_common as p795
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = "E00806_DATA_DIR" in os.environ
SLUG: Final[str] = "00806-solar-a2-calibration-network"
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
DATA_DIR: Final[Path] = Path(os.environ["E00806_DATA_DIR"]) if SMOKE else REAL_DIR
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
DOC_DIR: Final[Path] = REPO_DIR / "docs" / "ml-experiments" / SLUG
EXTRA_DIR: Final[Path] = REAL_DIR / "a2_refits"
"""The folder that the extra A2 refits use as experiment 795's data folder (`E00795_DATA_DIR`)."""
EXTRA_FIT_DIR: Final[Path] = EXTRA_DIR / "fits"
FIT_DIR: Final[Path] = DATA_DIR / "fits"
SEED_DIR: Final[Path] = DATA_DIR / "seed_tables"
LOSS_DIR: Final[Path] = DATA_DIR / "losses"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
REVIEW_DIR: Final[Path] = REAL_DIR / "review"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
CHECKS_PATH: Final[Path] = DATA_DIR / "checks.json"
FINGERPRINT_PATH: Final[Path] = REAL_DIR / "earlier_experiment_fingerprints.json"
EARLIER_FOLDERS: Final[tuple[Path, Path]] = (
    p795.REAL_DIR,
    ML_EXPERIMENTS_DATA_DIR / "00796-solar-a2-band-recalibration",
)
"""Experiment 795's and 796's data folders, hashed before the first phase and after the last."""

FAILURE_EXIT_CODE: Final[int] = 3
REVIEW_EXIT_CODE: Final[int] = 5
BUDGET_EXIT_CODE: Final[int] = 8
GPU_HOURS_WARN: Final[float] = 1.0
GPU_HOURS_STOP: Final[float] = 1.5
CPU_HOURS_WARN: Final[float] = 6.0
CPU_HOURS_STOP: Final[float] = 7.0
"""The plan's warn and stop lines in process-hours."""

RNG_SEED: Final[int] = 806
MARGIN_POINTS: Final[float] = 0.10
INSIDE90_RANGE: Final[tuple[float, float]] = (85.0, 95.0)
ABOVE99_MAX: Final[float] = 2.5
BIAS_BAR_POINTS: Final[float] = 1.0
MONTH_CAP_POINTS: Final[float] = 0.10
EQUALITY_TOLERANCE: Final[float] = 1e-9
KNOWN_ANSWER_TOLERANCE: Final[float] = 0.001
STEP_P99_RATIO_MAX: Final[float] = 1.5
STEP_EDGE_RATIO_MAX: Final[float] = 1.5
STEP_MIN_WIDTH_POINTS: Final[float] = 0.5

SEEDS_795: Final[tuple[int, ...]] = p795.SEEDS
REFITS_795: Final[tuple[datetime, ...]] = p795.REFITS
EXTRA_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2024 + (9 + k) // 12, (9 + k) % 12 + 1, 1, tzinfo=UTC) for k in range(10)
)
"""The ten extra A2 refits, 2024-10-01 to 2025-07-01."""
LATE_FIRST_REFIT: Final[datetime] = datetime(2025, 2, 1, tzinfo=UTC)
"""The first refit whose A2 trained on at least 10 months of runs (2024-04 to 2025-01)."""
FOLD_MONTHS: Final[tuple[date, ...]] = p795.ORIGIN_MONTHS
"""The 15 scored origin months, 2025-09 to 2026-11, one calibrator fold each."""
Y_MONTHS: Final[tuple[date, ...]] = p795.Y_MONTHS
D_MONTHS: Final[tuple[date, ...]] = p795.D_MONTHS
K_MONTHS: Final[tuple[date, ...]] = p795.K_MONTHS
Y10_MONTHS: Final[tuple[date, ...]] = tuple(m for m in Y_MONTHS if m not in D_MONTHS)
INFLATION: Final[float] = p795.INFLATION
DECIDING_LEVEL: Final[float] = p795.DECIDING_LEVEL
CONTROL_LEVEL: Final[float] = p795.CONTROL_LEVEL
RESAMPLES: Final[int] = 2_000 if SMOKE else p795.RESAMPLES
STOP_WINDOW_DAYS: Final[int] = 61
REFIT_GAP_DAYS: Final[int] = 1
MAX_LEAD_HOURS: Final[float] = 348.0
MIN_ELEVATION_DEG: Final[float] = 5.0
MIN_LATE_MONTHS: Final[int] = 6
LEVELS: Final[tuple[float, ...]] = common.LEVELS
QUANTILES: Final[tuple[str, ...]] = common.QUANTILES
MEDIAN_INDEX: Final[int] = QUANTILES.index("q50")
SPREAD_COLUMNS: Final[tuple[str, ...]] = ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")
KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]


@dataclass(frozen=True)
class ArmSpec:
    """One calibrator arm: whether it shifts the median, and which inputs it reads."""

    name: str
    shift: bool
    use_month: bool
    use_spread: bool
    late_only: bool
    seeds: int


ARMS: Final[dict[str, ArmSpec]] = {
    "Cmed": ArmSpec("Cmed", shift=False, use_month=True, use_spread=True, late_only=False, seeds=5),
    "Call": ArmSpec("Call", shift=True, use_month=True, use_spread=True, late_only=False, seeds=5),
    "CmedNM": ArmSpec(
        "CmedNM", shift=False, use_month=False, use_spread=True, late_only=False, seeds=3
    ),
    "CallNM": ArmSpec(
        "CallNM", shift=True, use_month=False, use_spread=True, late_only=False, seeds=3
    ),
    "CmedNS": ArmSpec(
        "CmedNS", shift=False, use_month=True, use_spread=False, late_only=False, seeds=3
    ),
    "CmedLate": ArmSpec(
        "CmedLate", shift=False, use_month=True, use_spread=True, late_only=True, seeds=3
    ),
}
CANDIDATES: Final[tuple[str, ...]] = ("Cmed", "Call")
ABLATION_OF: Final[dict[str, str]] = {"Cmed": "CmedNM", "Call": "CallNM"}
"""The month-input ablation of each deciding candidate."""
CALIBRATOR_SEED_BASE: Final[int] = 8060
SEED_COMPARE: Final[int] = 3
"""Ablation contrasts use the first this many seeds of the candidate."""
DISPLAY: Final[dict[str, str]] = {
    "Cmed": "C-med",
    "Call": "C-all",
    "CmedNM": "C-med-nm",
    "CallNM": "C-all-nm",
    "CmedNS": "C-med-nospread",
    "CmedLate": "C-med-late",
}


def seed_path(*, arm: str, month: date, index: int) -> Path:
    """Return one seed's quantile table of one fold."""
    return SEED_DIR / arm / f"refit={month:%Y-%m-01}_seed={index}.parquet"


def arm_path(*, arm: str, month: date) -> Path:
    """Return the seed-averaged quantile table of one fold."""
    return FIT_DIR / arm / f"refit={month:%Y-%m-01}.parquet"


FIT_FILES: Final[tuple[str, ...]] = (
    "e00806_common.py",
    "e00806_rows.py",
    "e00806_calibrator.py",
    "e00806_fit.py",
)
"""The scripts whose bytes decide what a fit table holds."""


def fit_fingerprint() -> str:
    """Return the SHA-256 of the fit scripts, so a table made by older code is never reused."""
    digest = hashlib.sha256()
    for name in FIT_FILES:
        digest.update(name.encode())
        digest.update((CODE_DIR / name).read_bytes())
    return digest.hexdigest()


def stamp_path(*, table: Path) -> Path:
    """Return the stamp file beside a fit table."""
    return table.with_suffix(".stamp.json")


def table_is_current(*, table: Path) -> bool:
    """Return True when `table` exists with a stamp that matches the current fit scripts."""
    stamp = stamp_path(table=table)
    if not table.exists() or not stamp.exists():
        return False
    return json.loads(stamp.read_text()).get("fit_fingerprint") == fit_fingerprint()


def assert_environment(*, refit_worker: bool = False) -> None:
    """Refuse to run when an environment variable could redirect an earlier experiment's folder.

    Args:
        refit_worker: True only for the A2 refit worker, which sets `E00795_DATA_DIR`.

    Raises:
        RuntimeError: If `E00796_DATA_DIR` is set, or `E00795_DATA_DIR` is set outside the worker,
            or `E00795_SMOKE` is set.
    """
    if "E00796_DATA_DIR" in os.environ or "E00795_SMOKE" in os.environ:
        msg = "E00796_DATA_DIR and E00795_SMOKE must be unset in every process of experiment 806"
        raise RuntimeError(msg)
    if ("E00795_DATA_DIR" in os.environ) != refit_worker:
        msg = "E00795_DATA_DIR must be set in the refit worker and unset in every other process"
        raise RuntimeError(msg)


def folder_fingerprint(*, folder: Path) -> str:
    """Return the SHA-256 over the relative names and the contents of every file under `folder`."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(folder)).encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 24):
                digest.update(chunk)
    return digest.hexdigest()


def month_start(*, month: date) -> datetime:
    """Return midnight UTC on the first day of `month`."""
    return datetime(month.year, month.month, 1, tzinfo=UTC)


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
