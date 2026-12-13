"""Paths, seeds, blocks, the margin, the grid, and the window constants of experiment 796.

Experiment 796 asks whether the forecast ranges of arm A2 of experiment 795 (the solar network
trained on CAMS and ERA5 and fed the ENS forecast) can be recalibrated, after the fact, so that A2's
continuous ranked probability score (CRPS) is no worse than arm E0's, with A2's median unchanged.
No network is fitted. Every output goes to this experiment's own data folder (`DATA_DIR`), which
`E00796_DATA_DIR` redirects for a smoke test. Nothing here writes to an earlier experiment's
folder, and nothing sets `E00795_SMOKE`.

- **Rows, blocks, and refits** are experiment 795's, imported unchanged.
- **Guards.** The failure record goes to this experiment's folder, because experiment 795's
  `guarded_main` writes to experiment 795's own folder.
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
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = "E00796_DATA_DIR" in os.environ
if SMOKE:
    # The smoke test reads the first two refits only; `ArmSource` reads `e00795_common.REFITS`.
    setattr(p795, "REFITS", p795.REFITS[:2])  # noqa: B010 - the attribute is Final for `ty`
REFITS: Final[tuple[datetime, ...]] = p795.REFITS
ORIGIN_MONTHS: Final[tuple[date, ...]] = p795.ORIGIN_MONTHS
D_MONTHS: Final[tuple[date, ...]] = p795.D_MONTHS
K_MONTHS: Final[tuple[date, ...]] = p795.K_MONTHS
Y_MONTHS: Final[tuple[date, ...]] = p795.Y_MONTHS
INFLATION: Final[float] = p795.INFLATION
DECIDING_LEVEL: Final[float] = p795.DECIDING_LEVEL
CONTROL_LEVEL: Final[float] = p795.CONTROL_LEVEL
RESAMPLES: Final[int] = p795.RESAMPLES
SEEDS_795: Final[tuple[int, ...]] = p795.SEEDS
Y10_MONTHS: Final[tuple[date, ...]] = tuple(m for m in Y_MONTHS if m not in D_MONTHS)
"""The 10 months of Y outside the four autumn months of D."""

SLUG: Final[str] = "00796-solar-a2-band-recalibration"
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
DATA_DIR: Final[Path] = Path(os.environ["E00796_DATA_DIR"]) if SMOKE else REAL_DIR
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
DOC_DIR: Final[Path] = REPO_DIR / "docs" / "ml-experiments" / SLUG
ARM_DIR: Final[Path] = DATA_DIR / "arms"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
REVIEW_DIR: Final[Path] = REAL_DIR / "review"
"""Review verdict files always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
CHECKS_PATH: Final[Path] = DATA_DIR / "checks.json"
FACTS_795_DEV: Final[Path] = p795.REAL_DIR / "scores" / "facts_dev.json"
"""Experiment 795's committed development facts, for the known-answer check."""

FAILURE_EXIT_CODE: Final[int] = 3
REVIEW_EXIT_CODE: Final[int] = 5
CPU_HOURS_WARN: Final[float] = 2.0
CPU_HOURS_STOP: Final[float] = 3.0
"""The plan's warn and stop lines in CPU-process-hours."""

RNG_SEED: Final[int] = 796
MARGIN_POINTS: Final[float] = 0.10
"""Non-inferiority margin on H_x, in points of capacity (manager decision, 2026-12-13)."""
INSIDE90_RANGE: Final[tuple[float, float]] = (85.0, 95.0)
ABOVE99_MAX: Final[float] = 2.5
K_DEMOTION_LEVEL: Final[float] = CONTROL_LEVEL
KNOWN_ANSWER_TOLERANCE: Final[float] = 0.001
EQUALITY_TOLERANCE: Final[float] = 1e-9

GRID: Final[tuple[float, ...]] = tuple(round(0.5 + 0.05 * i, 2) for i in range(71))
"""The scaling factors 0.50, 0.55, ..., 4.00."""
LOW_QUANTILES: Final[tuple[str, ...]] = ("q01", "q05", "q10", "q25", "q40")
HIGH_QUANTILES: Final[tuple[str, ...]] = ("q60", "q75", "q90", "q95", "q99")
N_BANDS: Final[int] = 14
FIRST_LEAD_HOURS: Final[float] = 12.0
BAND_HOURS: Final[float] = 24.0
WINDOW_FIRST_DAYS_BEFORE: Final[int] = 28
WINDOW_LAST_DAYS_BEFORE: Final[int] = 2
"""The window is the whole 12:00-to-12:00 UTC days from origin - 28 d to origin - 1 d, which are
the day bins n - 28 to n - 2 of a run whose origin starts day bin n."""
MIN_WINDOW_ROWS: Final[int] = 200
MIN_ELEVATION_DEG: Final[float] = 5.0
RUN_TO_ORIGIN: Final[timedelta] = timedelta(hours=12)
N_SEEDS_FOR_NULL: Final[int] = 5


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
