"""Paths, constants, and guards of experiment 805.

Experiment 805 asks whether a small learned model (the combiner, arm L) that reads statistics of the
last 28 days of forecast errors of the ENS-trained solar network (arm E0 of experiment 795) can
correct E0's 11 quantiles better than E0 itself and better than E0's fixed trailing 28-day
multiplier (arm E0B). Every output goes to this experiment's own data folder (`DATA_DIR`), which
`E00805_DATA_DIR` redirects for a smoke test. Nothing here writes to an earlier experiment's folder.

- **Rows, blocks, bootstrap, and E0 tables** are experiment 795's, imported unchanged.
- **Extra E0 refits.** Eight monthly refits (2024-12-01 to 2025-07-01) written by experiment 795's
  fit script into `EXTRA_DIR`, through that script's own `E00795_DATA_DIR` redirect.
- **Guards.** The failure record goes to this experiment's folder.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import e00795_common as p795
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = "E00805_DATA_DIR" in os.environ
SLUG: Final[str] = "00805-solar-learned-28-day-correction"
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
DATA_DIR: Final[Path] = Path(os.environ["E00805_DATA_DIR"]) if SMOKE else REAL_DIR
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
DOC_DIR: Final[Path] = REPO_DIR / "docs" / "ml-experiments" / SLUG
EXTRA_DIR: Final[Path] = DATA_DIR / "e0_extra"
"""The data folder that experiment 795's fit script writes the extra E0 refits into."""
EXTRA_FIT_DIR: Final[Path] = EXTRA_DIR / "fits"
FEATURE_DIR: Final[Path] = DATA_DIR / "features"
COMBINER_DIR: Final[Path] = DATA_DIR / "combiner"
ARM_DIR: Final[Path] = DATA_DIR / "arms"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
REVIEW_DIR: Final[Path] = REAL_DIR / "review"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
CHECKS_PATH: Final[Path] = DATA_DIR / "checks.json"
FACTS_795_DEV: Final[Path] = p795.REAL_DIR / "scores" / "facts_dev.json"
"""Experiment 795's committed development facts, for the known-answer check."""

FAILURE_EXIT_CODE: Final[int] = 3
REVIEW_EXIT_CODE: Final[int] = 5
GPU_HOURS_WARN: Final[float] = 1.0
GPU_HOURS_STOP: Final[float] = 1.5
CPU_HOURS_WARN: Final[float] = 12.0
CPU_HOURS_STOP: Final[float] = 16.0
"""The plan's warn and stop lines in GPU- and CPU-process-hours."""

# Months, blocks, and the bootstrap come from experiment 795.
ORIGIN_MONTHS: Final[tuple[date, ...]] = p795.ORIGIN_MONTHS
D_MONTHS: Final[tuple[date, ...]] = p795.D_MONTHS
K_MONTHS: Final[tuple[date, ...]] = p795.K_MONTHS
Y_MONTHS: Final[tuple[date, ...]] = p795.Y_MONTHS
Y10_MONTHS: Final[tuple[date, ...]] = tuple(m for m in Y_MONTHS if m not in D_MONTHS)
DECIDING_LEVEL: Final[float] = p795.DECIDING_LEVEL
CONTROL_LEVEL: Final[float] = p795.CONTROL_LEVEL
RESAMPLES: Final[int] = 2_000 if SMOKE else 20_000
SEEDS_795: Final[tuple[int, ...]] = (310,) if SMOKE else tuple(range(310, 320))
RNG_SEED: Final[int] = 805
INFLATION: Final[float] = p795.INFLATION

EXTRA_REFITS: Final[tuple[datetime, ...]] = (
    ()
    if SMOKE
    else tuple(datetime(2024 + (11 + k) // 12, (11 + k) % 12 + 1, 1, tzinfo=UTC) for k in range(8))
)
"""The 8 extra monthly E0 refits, 2024-12-01 to 2025-07-01."""
FIRST_TRAIN_MONTH: Final[date] = date(2025, 10, 1) if SMOKE else date(2025, 1, 1)
"""The first origin month whose rows train the combiner (the 2024-12 refit only feeds windows)."""
ALL_REFITS: Final[tuple[datetime, ...]] = EXTRA_REFITS + p795.REFITS
"""Every refit whose E0 forecasts are stored: 2024-12-01 to 2026-11-01 (24 refits)."""
SMOKE_FOLD: Final[date] = date(2026, 1, 1)
"""The one fold of the smoke test: a development month, never the confirmatory month."""
FOLD_MONTHS: Final[tuple[date, ...]] = (SMOKE_FOLD,) if SMOKE else ORIGIN_MONTHS
LAST_ROW_MONTH: Final[date] = SMOKE_FOLD if SMOKE else ORIGIN_MONTHS[-1]
"""The 15 folds, 2025-09 to 2026-11; fold f's combiner sees only data before f."""

# Windows and cutoffs follow experiment 795's E0B.
RUN_TO_ORIGIN_HOURS: Final[int] = 12
WINDOW_DAYS: Final[tuple[int, ...]] = (7, 14, 28)
LAG_DAYS: Final[int] = 1
MIN_WINDOW_TIMES: Final[int] = 50
"""Minimum distinct farm-and-valid-time daylight half-hours in the 28-day window."""
MIN_CELL_TIMES: Final[int] = 100
STALE_DAYS: Final[int] = 7
"""A row is served as E0 when its newest observed valid time is over this many days old."""
RATIO_CLIP: Final[tuple[float, float]] = p795.E0B_CLIP
MIN_ELEVATION_DEG: Final[float] = p795.E0B_MIN_ELEVATION_DEG
LEAD_BAND_EDGES_HOURS: Final[tuple[float, ...]] = (48.0, 120.0, 240.0)
"""Lead bands: under 2 days, 2 to 5 days, 5 to 10 days, 10 days and over."""
HOUR_BUCKET_EDGES: Final[tuple[int, ...]] = (9, 15)
"""Hour-of-day buckets of the valid time in UTC: before 09, 09 to 15, from 15."""
NORMAL_WIDTH: Final[float] = 3.29
"""The q05-to-q95 width of a normal distribution, in standard deviations."""
NORMAL_MAE_OVER_WIDTH: Final[float] = 0.243
"""The mean absolute error over the q05-to-q95 width of a normal distribution."""

FEATURES_PAST_LEVEL: Final[tuple[str, ...]] = (
    "lr7",
    "lr14",
    "lr28",
    "d7",
    "d14",
    "d28",
    "lr28_cell",
    "lr_prev",
    "lr28_x_prev",
)
FEATURES_PAST_SPREAD: Final[tuple[str, ...]] = (
    "hi7",
    "lo7",
    "hi28",
    "lo28",
    "sd_ratio28",
    "mae_ratio28",
)
FEATURES_LEAD_INTERACTION: Final[tuple[str, ...]] = ("lr28_x_lead", "lr7_x_lead", "d28_x_lead")
FEATURES_FUTURE: Final[tuple[str, ...]] = (
    "q50_cap",
    "width_cap",
    "lead",
    "lead_sq",
    "sin_elevation",
    "month_sin",
    "month_cos",
)
CALENDAR_FEATURES: Final[tuple[str, ...]] = ("month_sin", "month_cos")
FEATURES: Final[tuple[str, ...]] = (
    *FEATURES_PAST_LEVEL,
    *FEATURES_PAST_SPREAD,
    *FEATURES_LEAD_INTERACTION,
    *FEATURES_FUTURE,
)
FEATURES_NOCAL: Final[tuple[str, ...]] = tuple(f for f in FEATURES if f not in CALENDAR_FEATURES)
PAST_FEATURES: Final[tuple[str, ...]] = (
    *FEATURES_PAST_LEVEL,
    *FEATURES_PAST_SPREAD,
    *FEATURES_LEAD_INTERACTION,
)

ARMS_FITTED: Final[tuple[str, ...]] = ("L", "Lbias", "Lnocal", "Llate")
LATE_TRAIN_START: Final[datetime] = datetime(2025, 9, 1, tzinfo=UTC)
LATE_FOLDS_FROM: Final[date] = date(2026, 1, 1) if SMOKE else date(2026, 3, 1)
LAMBDAS: Final[tuple[float, ...]] = (1e-2, 1e-1, 1.0, 10.0)
STEPS: Final[int] = 60 if SMOKE else 300
LEARNING_RATE: Final[float] = 0.05
VALIDATION_BLOCKS: Final[int] = 2
CONVERGENCE_TOLERANCE: Final[float] = 1e-3
"""A fit whose mean loss changes by more than this share over its last 50 steps is flagged."""
CONVERGENCE_STEPS: Final[int] = 50
HISTORY_EVERY: Final[int] = 10
"""Steps between two logged points of a fit's training and validation loss."""
assert STEPS > CONVERGENCE_STEPS

# Verdict constants.
MARGIN_POINTS: Final[float] = 0.10
CRPS_BAR_POINTS: Final[float] = 0.15
BIAS_BAR_POINTS: Final[float] = 1.0
CALENDAR_CAP_POINTS: Final[float] = 0.05
CALENDAR_CAP_BIAS_POINTS: Final[float] = 0.5
FIRST_795_FULL_WINDOW_RUN: Final[datetime] = datetime(2025, 9, 13, tzinfo=UTC)
"""From this run on, the 28-day window holds only forecasts that experiment 795 also stored."""
INSIDE90_RANGE: Final[tuple[float, float]] = (85.0, 95.0)
ABOVE99_MAX: Final[float] = 2.5
EXTRA_REFIT_FLAG_FACTOR: Final[float] = 1.5
EXTRA_REFIT_DROP_FACTOR: Final[float] = 2.0
KNOWN_ANSWER_TOLERANCE: Final[float] = 0.001
EQUALITY_TOLERANCE: Final[float] = 1e-9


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


def month_start(*, month: date) -> datetime:
    """Return midnight UTC on the first day of `month`."""
    return datetime.combine(month, datetime.min.time(), tzinfo=UTC)
