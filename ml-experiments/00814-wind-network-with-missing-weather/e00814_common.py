"""Paths, arms, seeds, scenarios, and constants shared by experiment 814's scripts.

Experiment 814 refits experiment 811's wind network (arm WS) with some weather masked. Every output
goes to this experiment's own data folder (`DATA_DIR`, which `E00814_DATA_DIR` redirects for a
smoke test). Nothing here writes to an earlier experiment's folder. The failure record and the
code-hash stamp come from experiment 811's `e00811_common.py`.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import e00811_common as base  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
from studies.sources import ML_EXPERIMENTS_DATA_DIR

type ArmType = Literal["A", "B"]

SLUG: Final[str] = "00814-wind-network-with-missing-weather"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00814_DATA_DIR"])
    if "E00814_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
EXP811_DIR: Final[Path] = base.DATA_DIR
"""Experiment 811's data folder, which this experiment reads and never writes."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent

SEEDS: Final[tuple[int, ...]] = base.SEEDS
"""Seeds 100 to 119, the same 20 seeds as experiment 811's arm WS."""
HELD_OUT_REFITS: Final[tuple[datetime, ...]] = base.HELD_OUT_REFITS
RELEASE_REFIT: Final[datetime] = base.RELEASE_REFIT
GATE_REFIT: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
GATE_SEED: Final[int] = 100
K: Final[float] = 1.20
"""The widening constant of experiment 811's release, applied to every row."""

COPIES: Final[int] = 1
"""Masked copies of every training row; the original stays unmasked."""
WHOLE_RUN_SHARE: Final[float] = 0.25
"""Share of masked copies that mask the whole run; the rest mask leads past a cut-off."""
CUTOFF_RANGE_H: Final[tuple[float, float]] = (12.0, 336.0)
"""Cut-off leads are drawn uniformly from this range, in half-hour steps."""
MASK_SEED_BASE: Final[int] = 8_140_000
SCENARIO_SEED: Final[int] = 8140

CLIM_WINDOW_DAYS: Final[int] = 7
CLIM_WIDE_WINDOW_DAYS: Final[int] = 21
CLIM_MIN_CASES: Final[int] = 30
LEAD_BANDS: Final[int] = 4

CUTOFFS_H: Final[tuple[float, ...]] = (24.0, 72.0, 144.0)
RUN_SHARES: Final[tuple[float, ...]] = (0.25, 0.5, 0.75)
LEAD_DAYS: Final[int] = 14
P1_MARGIN: Final[float] = 0.50
"""Non-inferiority margin of P1, in points of capacity."""
P2_MARGIN: Final[float] = 2.5
"""Noise margin of P2, in points of coverage."""
P2_TAIL_LIMIT: Final[float] = 0.015
P4_MARGIN: Final[float] = 0.01
P4_COVERAGE_DIFF: Final[float] = 0.02
P4_Q99_DIFF: Final[float] = 0.005
EXPECTED_ROWS: Final[int] = 289_569

claim = base.claim
code_stamp = base.code_stamp
write_stamp = base.write_stamp
require_attributes = base.require_attributes


def fit_dir(*, arm: str) -> Path:
    """Return the folder of an arm's per-refit, per-seed history files."""
    return DATA_DIR / "fits" / arm


def model_dir(*, arm: str) -> Path:
    """Return the folder of an arm's network state files."""
    return DATA_DIR / "models" / arm


def state_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the network state file of an arm, refit, and seed."""
    return model_dir(arm=arm) / f"wind_{arm}_{refit:%Y-%m-%d}_seed{seed}.pt"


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
