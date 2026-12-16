"""Paths, refits, and run guards shared by experiment 816's scripts.

Experiment 816 refits experiment 811's wind network with the idle half-hours' targets set to zero
(arm Z) and scores it against experiment 811's arm WS (arm R). Every output goes to this
experiment's data folder (`DATA_DIR`), which `E00816_DATA_DIR` redirects for a smoke test. Nothing
here writes to an earlier experiment's folder. The refits, seeds, levels, and widening grid are
experiment 811's, imported so that both arms use one definition.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00745_common as base  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_common as common_811  # ty: ignore[import-not-found]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00816-wind-idle-zero-training-against-raw-2026-12"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00816_DATA_DIR"])
    if "E00816_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
EXP784_DIR: Final[Path] = common_811.EXP784_DIR
EXP811_DIR: Final[Path] = common_811.EXTENSION_ROOT
FAILURE_EXIT_CODE: Final[int] = 3
"""Exit code of a failed script; the budget stop is 8; the GPU launcher refuses with another."""
BUDGET_EXIT_CODE: Final[int] = 8

SEEDS: Final[tuple[int, ...]] = common_811.SEEDS
DEV_STORED_SEEDS: Final[tuple[int, ...]] = common_811.DEV_STORED_SEEDS
"""Experiment 784's stored arm Z networks cover seeds 100 to 104 at the development refits."""
DEV_REFITS: Final[tuple[datetime, ...]] = common_811.DEV_REFITS
HELD_OUT_REFITS: Final[tuple[datetime, ...]] = common_811.HELD_OUT_REFITS
DEV_END: Final[datetime] = common_811.DEV_END
HELD_OUT_END: Final[datetime] = common_811.HELD_OUT_END
GATE_REFIT: Final[datetime] = datetime(2026, 6, 1, tzinfo=UTC)
TORCH_VERSION: Final[str] = "2.15.0"
"""Every fit of this experiment runs under this torch version."""
ERA5_LAG_DAYS: Final[int] = 5
"""The as-of mask of a refit stops this many days before it (experiment 784's `ERA5_LAG`)."""
PRIMARY_THRESHOLD_POINTS: Final[float] = 0.5
M_FINAL_END: Final[datetime] = datetime(2026, 12, 5, 23, 0, tzinfo=UTC)
"""The last half-hour with ERA5 wind, so the last that M_final can flag."""
GUARD_ABOVE_Q99: Final[float] = 0.010
GUARD_BAND_INSIDE: Final[float] = 0.88
GUARD_SCORE_POINTS: Final[float] = 0.05
GUARD_Q99_PINBALL_POINTS: Final[float] = 0.05
NOMINAL_INSIDE: Final[float] = 0.90
STOP_LINE_HOURS: Final[float] = 6.5
WARN_HOURS: Final[float] = 5.5
R_K: Final[float] = 1.20
"""Arm R's shipped widening constant (experiment 811), the matched comparison point k = 1.20."""

claim = base.claim
code_stamp = base.code_stamp
require_attributes = base.require_attributes


def fit_dir(*, empty: bool = False) -> Path:
    """Return the folder of arm Z's quantile tables and loss histories (`Z_empty`: the control)."""
    return DATA_DIR / "fits" / ("Z_empty" if empty else "Z")


def model_dir(*, empty: bool = False) -> Path:
    """Return the folder of arm Z's network state files (`Z_empty`: the control)."""
    return DATA_DIR / "models" / ("Z_empty" if empty else "Z")


def recorded_gpu_hours() -> float:
    """Return the GPU-process-hours that earlier phases recorded, from the fit histories.

    Every fit of this experiment (arm Z and the empty-mask control, in every phase) writes a
    `.json` history with its `seconds`; the sum is checked against the stop line before each fit.
    """
    total = 0.0
    for folder in (fit_dir(), fit_dir(empty=True)):
        for path in folder.glob("*.json"):
            if path.name.endswith(".stamp.json"):
                continue
            total += float(json.loads(path.read_text()).get("seconds", 0.0))
    return total / 3600.0


def mask_path(*, refit: datetime) -> Path:
    """Return the as-of mask of a refit: experiment 784's file if it exists, else this one's."""
    name = f"as_of={refit:%Y-%m-%d}"
    stored = EXP784_DIR / "masks" / name / "mask.parquet"
    return stored if stored.exists() else DATA_DIR / "masks" / name / "mask.parquet"


def state_path(*, refit: datetime, seed: int) -> Path:
    """Return arm Z's stored network at a refit and seed.

    Experiment 784's networks are arm Z's seeds 100 to 104 at the development refits, and a refit
    of this experiment never replaces them.
    """
    if refit in DEV_REFITS and seed in DEV_STORED_SEEDS:
        path = EXP784_DIR / "models" / "Z" / f"wind_S_Z_{refit:%Y-%m-%d}_seed{seed}.pt"
    else:
        path = model_dir() / f"wind_S_Z_{refit:%Y-%m-%d}_seed{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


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
