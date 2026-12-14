"""Paths, refits, seeds, levels, and run guards shared by experiment 811's scripts.

Every output of experiment 811 goes to its own data folder (`DATA_DIR`), which `E00811_DATA_DIR`
redirects for a smoke test. Nothing here writes to an earlier experiment's folder. The failure
record, the exit codes, and the code-hash stamp follow experiment 745's `e00745_common.py`, whose
`claim`, `code_stamp`, `write_stamp`, and `require_attributes` this module re-uses.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import e00666_common as common_666  # ty: ignore[import-not-found]
import e00745_common as base  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
from contracts.common import DELIVERY_QUANTILES
from studies.sources import ML_EXPERIMENTS_DATA_DIR

type ArmType = Literal["WS", "WL"]
type InputType = Literal["WS", "WC"]

SLUG: Final[str] = "00811-wind-v1-bundle-refit-2026-12"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00811_DATA_DIR"])
    if "E00811_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
EXTENSION_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
"""The inputs' folder, which a smoke test's `E00811_DATA_DIR` leaves in place."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
FAILURE_EXIT_CODE: Final[int] = 3
"""Exit code of a failed script; the budget stop is 8; the GPU launcher refuses with another."""
BUDGET_EXIT_CODE: Final[int] = 8

ARM_INPUTS: Final[dict[ArmType, InputType]] = {"WS": "WS", "WL": "WC"}
"""Arm WS reads the PCHIP wind inputs; arm WL reads production's linear interpolation."""
EXP784_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00784-wind-idle-mask-monthly-refit-and-masked-training"
)
EXP745_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00745-ens-interpolation-fast-path-for-shipping-models"
)

SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
"""The 20 seeds of every block: development, held-out, and the release."""
DEV_STORED_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 105))
"""The seeds of experiment 784's stored arm R fits; this experiment fits seeds 105 to 119."""
WL_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
"""Arm WL has the same 20 seeds as arm WS, so the interpolation contrast pairs equal ensembles."""
DEV_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2025 + (10 + i) // 12, (10 + i) % 12 + 1, 1, tzinfo=UTC) for i in range(8)
)
"""Day 0 of each month from 2025-11-01 to 2026-06-01: experiment 784's arm R refits."""
HELD_OUT_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2026, m, 1, tzinfo=UTC) for m in range(7, 12)
)
"""Day 0 of each month from 2026-07-01 to 2026-11-01, which arm R never fitted."""
RELEASE_REFIT: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
DEV_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""Development scoring uses valid times before this instant."""
HELD_OUT_END: Final[datetime] = datetime(2026, 12, 14, 8, 0, tzinfo=UTC)
"""The last stored power reading's period end (inclusive) that the held-out block scores."""
LAST_RUN: Final[datetime] = datetime(2026, 12, 14, tzinfo=UTC)
FIRST_EXTENSION_RUN: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
OVERLAP_FIRST_RUN: Final[datetime] = datetime(2026, 10, 17, tzinfo=UTC)
OVERLAP_LAST_RUN: Final[datetime] = datetime(2026, 10, 31, tzinfo=UTC)
VALID_LIMIT: Final[datetime] = datetime(2027, 1, 1, tzinfo=UTC)
"""Replaces experiment 666's `VALID_LIMIT` so a run keeps its full 15 days to the last run."""

LEVELS: Final[tuple[float, ...]] = tuple(DELIVERY_QUANTILES)
LEVEL_COLUMNS: Final[tuple[str, ...]] = tuple(f"p{round(q * 100)}" for q in LEVELS)
CAP: Final[float] = 1.025
"""The quantile cap, as a multiple of `new_mw` (the solar convention of issue 1733)."""
K_GRID: Final[tuple[float, ...]] = tuple(round(1.0 + 0.05 * i, 2) for i in range(11))
"""The widening constants considered: 1.00, 1.05, ..., 1.50."""
K_TARGET_COVERAGE: Final[float] = 0.915
K_TARGET_ABOVE_Q99: Final[float] = 0.008
BANDS: Final[tuple[tuple[float, float], ...]] = (
    (12.0, 36.0),
    (36.0, 84.0),
    (84.0, 168.0),
    (168.0, 348.0),
)
"""Lead bands in hours from the run's 00 UTC start; half-open, the last holds 347.5 h."""
RUN_START_BEFORE_STAMP: Final[timedelta] = timedelta(hours=common_666.RUN_TO_PUBLICATION_HOURS)
"""A run's stamp is 09:00 UTC, 9 hours after the weather run's own 00 UTC start."""
BISECTION_STEPS: Final[int] = 40
BISECTION_HALF_WIDTH: Final[float] = 2.0
LOG_STD_CLAMP: Final[tuple[float, float]] = (-6.0, 1.0)


claim = base.claim
code_stamp = base.code_stamp
write_stamp = base.write_stamp
require_attributes = base.require_attributes
stored_features_dir = base.wind_features_dir
"""Experiment 745's folder of case summaries, which this experiment reads and never writes."""


def fit_dir(*, arm: str) -> Path:
    """Return the folder of an arm's per-refit, per-seed quantile tables and loss histories."""
    return DATA_DIR / "fits" / arm


def model_dir(*, arm: str) -> Path:
    """Return the folder of an arm's network state files."""
    return DATA_DIR / "models" / arm


def features_dir(*, inputs: InputType) -> Path:
    """Return the folder of one parquet per wind farm: experiment 745's rows plus the extension.

    `E00811_FEATURES_DIR` (a folder holding `WS/` and `WC/`) redirects it for a smoke test, which
    reads experiment 745's stored tables before the extension exists.
    """
    if "E00811_FEATURES_DIR" in os.environ:
        return Path(os.environ["E00811_FEATURES_DIR"]) / inputs
    return EXTENSION_ROOT / "wind_features" / inputs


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
