# ruff: noqa: E501, PLC0414
"""Experiment 770: constants, paths, review gates, the time log, and failure records.

The arms are the axial-attention demand network of experiment 713 at the two grid supply points,
in six variants (the plan is `docs/ml-experiments/00770-gsp-msa-mechanism-test-on-extended-folds/result.md`):

- M0, the reference: experiment 756's M0, refitted on the extended folds;
- M1, stages 2 and 3 on persistent level steps that shift the history and the target together;
- M1P, the placebo: the target's step has a depth and sign drawn independently of the history's;
- MH, steps in the history only;
- M0f, M0 with the newest power reading 3.5 hours old at the 09:00 UTC origin (`FRESH_CAP_STEPS`),
  stage 1 refitted, so unpaired with M0;
- M0g, M0 fitted for one grid supply point at a time.

Every constant of the plan is a named `Final` here, so that no script holds a second copy.

Five marker files gate the phases, each written only when its review passes:

- `reviews/code_review.json` before the smoke run;
- `reviews/smoke_review.json` before the timing gate and the fits;
- `reviews/fixed_code_review.json` before the scorer and the report;
- `reviews/results_review.json` before the figures;
- `reviews/sealed_marker.json` (`{"commit": ..., "verdict_sha256": ...}`) before the sealed scorer.

Each `reviews/<marker>.json` holds the body `python e00770_common.py hashes` prints.

Usage: `python e00770_common.py hashes` prints the review-marker body;
`python e00770_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale;
`python e00770_common.py gpu-hours` prints the summed GPU-process-hours of the time log and exits 4
at `GPU_HOURS_STOP`; `python e00770_common.py projection` projects the total from the timing fold's
lines of the time log and exits 4 above `GPU_HOURS_STOP`; `python e00770_common.py months NAME`
prints a named month set.

Exit codes of every script and of the launcher:

- 0 done;
- 3 the phase failed (a failure record with the message and the traceback is under `logs/`);
- 4 a check, a gate, or a stop rule failed (including the GPU-process-hours stop line);
- 5 a review marker is missing or stale, or the sealed marker does not hold;
- 75 another GPU phase of this experiment is running;
- 76 the GPU has too little free memory.
"""

import ast
import hashlib
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import e00740_common as k740  # ty: ignore[unresolved-import]
from e00770_recipe import (
    DEFAULT_FIRST_AGE as DEFAULT_FIRST_AGE,
)
from e00770_recipe import (
    FRESH_CAP_STEPS as FRESH_CAP_STEPS,
)
from e00770_recipe import (
    FRESH_FIRST_AGE as FRESH_FIRST_AGE,
)
from e00770_recipe import (
    MAX_PASSES as MAX_PASSES,
)
from e00770_recipe import (
    PATIENCE as PATIENCE,
)
from e00770_recipe import (
    POWER_CAP_STEPS as POWER_CAP_STEPS,
)
from e00770_recipe import (
    STAGE2_WINDOW_DAYS as STAGE2_WINDOW_DAYS,
)
from e00770_recipe import (
    STEP_DEPTH_RANGE as STEP_DEPTH_RANGE,
)
from e00770_recipe import (  # re-exported: every script reads these as `mine.<name>`
    STEP_PROB as STEP_PROB,
)
from e00770_recipe import (
    WARMUP_PASSES as WARMUP_PASSES,
)
from studies.sources import ML_EXPERIMENTS_DATA_DIR

MarkerType = Literal[
    "code_review", "fixed_code_review", "smoke_review", "results_review", "sealed_marker"
]
"""`code_review` gates the smoke run; `smoke_review` gates the timing gate and the fits;
`fixed_code_review` gates the scorer and the report; `results_review` gates the figures."""
ArmType = Literal["M0", "M1", "M1P", "MH", "M0f", "M0g"]


def _months(*, first: str, count: int) -> tuple[str, ...]:
    """Return `count` consecutive months from `first`, written `YYYY-MM`."""
    year, month = (int(part) for part in first.split("-"))
    out = []
    for i in range(count):
        index = (month - 1) + i
        out.append(f"{year + index // 12}-{index % 12 + 1:02d}")
    return tuple(out)


NAME: Final[str] = "00770-gsp-msa-mechanism-test-on-extended-folds"
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
DOCS_DIR: Final[Path] = REPO_DIR / "docs" / "ml-experiments" / NAME
"""The folder of the experiment's page and figures."""
RESULT_MD: Final[str] = f"docs/ml-experiments/{NAME}/result.md"
"""The page's path in the repository; the sealed marker's commit must hold the verdict in it."""
DEFAULT_DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder."""
DATA_DIR: Final[Path] = Path(os.environ.get("E770_ROOT", str(DEFAULT_DATA_DIR))).resolve()
"""The data root: `E770_ROOT` when set (the smoke run sets it under `.claude/scratch/`)."""
SMOKE_DATA_DIR: Final[Path] = REPO_DIR / ".claude" / "scratch" / "e770_smoke"
"""The smoke run's data root (`run_phases.sh P1` sets `E770_ROOT` to it)."""
REVIEWS_DIR: Final[Path] = DEFAULT_DATA_DIR / "reviews"
"""The review markers always live in the experiment's own data folder."""
SEALED_MARKER: Final[Path] = REVIEWS_DIR / "sealed_marker.json"

# --- arms, seeds, folds -------------------------------------------------------------------------

ARMS: Final[tuple[ArmType, ...]] = ("M0", "M1", "M1P", "MH", "M0f", "M0g")
COLD_ARMS: Final[tuple[ArmType, ...]] = ("M0", "M0f", "M0g")
"""The arms that fit stages 1, 2, and 3 (M0g reads M0's stage 1 recipe and refits it)."""
WARM_ARMS: Final[tuple[ArmType, ...]] = ("M1", "M1P", "MH")
"""The arms fitted in stages 2 and 3 from M0's stage 1 state of the same fold and seed."""
STEP_ARMS: Final[tuple[ArmType, ...]] = ("M1", "M1P", "MH")
FRESH_ARMS: Final[tuple[ArmType, ...]] = ("M0f",)
GROUP_ARMS: Final[tuple[ArmType, ...]] = ("M0g",)
CORE_ARMS: Final[tuple[ArmType, ...]] = ("M0", "M1", "M1P", "MH", "M0f")
"""The arms of the counted contrasts; M0g is dropped first when the timing gate projects over."""
SEEDS: Final[tuple[int, ...]] = (0, 1, 2, 3)
CONTROL_SEEDS: Final[tuple[int, ...]] = tuple(range(10))
FOLDS_ALL: Final[tuple[str, ...]] = _months(first="2024-11", count=22)
DEV_FOLDS: Final[tuple[str, ...]] = FOLDS_ALL[:20]
"""The 20 development folds, 2024-11 to 2026-06; only these decide anything."""
SEALED_FOLDS: Final[tuple[str, ...]] = FOLDS_ALL[20:]
"""The 2 sealed folds, 2026-07 and 2026-08, scored once by `e00770_sealed.py`."""
FOLDS: Final[tuple[str, ...]] = DEV_FOLDS
"""The folds the development scorer may read."""
SCREEN_FOLDS: Final[tuple[str, ...]] = ("2025-02", "2025-08", "2026-01", "2026-06")
TIMING_FOLD: Final[str] = "2026-01"
SMOKE_FOLD: Final[str] = "2025-03"
"""A development fold whose training window holds the `substation_zero` flags of 2025-01."""
HIDDEN_ARMS: Final[tuple[ArmType, ...]] = ("M0", "M1", "M0f")
"""The arms of the hidden-power gate (one cold arm, one warm arm, and the fresh-power arm)."""
MONTH_SETS: Final[dict[str, tuple[str, ...]]] = {
    "dev": DEV_FOLDS,
    "sealed": SEALED_FOLDS,
    "all": FOLDS_ALL,
    "screen": SCREEN_FOLDS,
    "other": tuple(m for m in DEV_FOLDS if m not in SCREEN_FOLDS),
    "spot": ("2024-11", "2025-08", "2026-01", "2026-08"),
}
"""Named month sets that `run_phases.sh` reads through `e00770_common.py months NAME`."""
SELECTION_END: Final[str] = "2026-07-01"
"""Development rows have a valid time before this date."""
SEALED_VALID_END_TEXT: Final[str] = "2026-09-15"
"""Sealed rows have a valid time before this date (exclusive)."""
SELECTION_END_UTC: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
SEALED_VALID_END: Final[datetime] = datetime(2026, 9, 15, tzinfo=UTC)
LAST_SELECTION_FOLD: Final[str] = "2026-06"

ENS_GAP_DAYS: Final[tuple[tuple[str, str], ...]] = (
    ("2023-05-05", "2023-05-05"), ("2025-01-18", "2025-01-21"), ("2025-04-12", "2025-04-14"),
    ("2025-07-01", "2025-07-01"), ("2025-08-18", "2025-09-18"), ("2026-03-26", "2026-03-26"),
    ("2026-08-16", "2026-08-16"),
)  # fmt: skip
"""The inclusive UTC day ranges for which series 28's stored ENS table has a missing half-hour (see `MAX_FALLBACK_SHARE`).

The sensitivity reading drops the scored origins whose history window touches one of these days.
The days 2026-03-26 and 2026-08-16 matter for the scored origins of folds 2026-04 and 2026-08 (the
second lies after every stage 2 window, so only the sensitivity reading uses it). The stored table
has more missing days after 2026-08-31 (2026-11-04 and 2026-12-05 to 2026-12-19), which no window
or scored origin of the 22 folds reaches."""
ENS_GAP_DAYS_BY_SERIES: Final[dict[int, tuple[tuple[str, str], ...]]] = {
    28: ENS_GAP_DAYS,
    27: (
        ("2023-05-05", "2023-05-05"), ("2025-07-01", "2025-07-02"), ("2026-03-26", "2026-03-26"),
        ("2026-08-16", "2026-08-16"),
    ),
}  # fmt: skip
"""The inclusive UTC day ranges with a missing ENS half-hour, per series, for the days wholly inside the stage 2 window."""
SENSITIVITY_HISTORY_DAYS: Final[int] = 15
"""The sensitivity reading's history window: the union of ages 1 to 15, so every arm drops the same origins."""

MAX_FALLBACK_SHARE: Final[float] = 0.05
"""A fold fails if more than this share of its training-window history cells fall back to analysis weather.

The limit applies to both series pooled and to each series alone, in the training window only. The
share at the scored origins is recorded and reported without a gate, because the ENS gaps of series
28 fall on scored origins too (series 28's scored-origin share reaches 71% in fold 2025-09). The
limit is disclosed, not derived from the plan. Series 28's stored ENS table has no
rows for 7 runs of days (`ENS_GAP_DAYS`: 2023-05-05, 2025-01-18 to 2025-01-21, 2025-04-12 to
2025-04-14, 2025-07-01, 2025-08-18 to 2025-09-18, 2026-03-26, and 2026-08-16), and series 27's for
4 (`ENS_GAP_DAYS_BY_SERIES`). A fold whose 730-day training window holds them reads analysis
weather (past data) for those history cells: 4.9% of series 28's cells and 2.5% of both series in
fold 2026-01. The check records the share per fold, per series, and per phase, and the report
prints all of them."""

SERIES_28: Final[int] = 28
SERIES_27: Final[int] = 27
SERIES: Final[tuple[int, ...]] = (SERIES_28, SERIES_27)
"""The series in the order of the network's embedding rows: D1 (series 28), then D6 (series 27)."""
SITE_OF_ROW: Final[tuple[str, str]] = ("D1", "D6")
CAPACITY_MW: Final[dict[int, float]] = {28: 170.9, 27: 384.3}
"""Effective capacity per series; `check_inputs` asserts it equals experiment 760's `capacity.json`."""
GROUP: Final[str] = k740.GROUP
TAG: Final[str] = k740.TAG
DELIVERY_COLUMNS: Final[tuple[str, ...]] = k740.DELIVERY_COLUMNS
DELIVERY_LEVELS: Final[tuple[float, ...]] = (
    0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 0.99,
)  # fmt: skip
"""NGED's 13 delivery levels, in the order of `DELIVERY_COLUMNS`."""

# --- decision rule ------------------------------------------------------------------------------

G: Final[float] = 0.17
"""Experiment 756's smallest gain worth porting, in points of capacity at series 28."""
Z_COUNTED: Final[float] = 2.3940
"""Two-sided 98.33% normal quantile (a Bonferroni correction over 3 contrasts)."""
N_BOOT: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261205
FUTILITY_MARGIN: Final[float] = 0.40
MIN_SEEDS_PER_FOLD: Final[int] = 4
GPU_HOURS_STOP: Final[float] = 14.0
STORAGE_WARN_GB: Final[float] = 4.0
STORAGE_STOP_GB: Final[float] = 8.0
SMOOTHNESS_WARN_RATIO: Final[float] = 1.5
"""A stitched median whose mean absolute half-hourly change exceeds arm R's by this ratio is flagged."""

# --- the arms' recipes --------------------------------------------------------------------------

MAX_MISSING_ORIGIN_SHARE: Final[float] = 0.01
"""The predict script fails when more than this share of the control's selection rows is missing."""

# The injected follow bank (read-out only).
FOLLOW_DEPTH: Final[float] = 0.10
FOLLOW_ONSET_AGES: Final[tuple[int, ...]] = (2, 4, 8, 13)
FOLLOW_ONSET_TIME: Final[str] = "13:30"
FOLLOW_TEMPORARY_END_DAYS: Final[int] = 2
FOLLOW_TEMPORARY_ONSET_AGE: Final[int] = 8
FOLLOW_FOLDS: Final[tuple[str, ...]] = ("2025-08", "2026-01")
FOLLOW_SEEDS: Final[tuple[int, ...]] = (0, 1)

# The tail readings of the report.
TAIL_QUANTILE: Final[float] = 0.05
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)

# --- exit codes ---------------------------------------------------------------------------------

EXIT_DONE: Final[int] = 0
EXIT_FAILED: Final[int] = 3
EXIT_CHECK_FAILED: Final[int] = 4
EXIT_MARKER: Final[int] = 5
EXIT_BUSY: Final[int] = 75
EXIT_NO_MEMORY: Final[int] = 76
EXIT_CODES: Final[dict[str, int]] = {
    "done": EXIT_DONE,
    "phase failed": EXIT_FAILED,
    "a gate, check, or stop rule failed": EXIT_CHECK_FAILED,
    "marker missing or stale, or the sealed marker does not hold": EXIT_MARKER,
    "GPU phase of this experiment already running": EXIT_BUSY,
    "too little free GPU memory": EXIT_NO_MEMORY,
}

# --- experiment 760's stored files (read only) --------------------------------------------------

E760_NAME: Final[str] = "00760-gsp-extended-folds-arm-r-family"
E760_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E760_NAME
E760_INPUTS: Final[Path] = E760_ROOT / "inputs"
"""Experiment 760's extended inputs: the power grid, the flags, the test matrices, and the summaries."""
E760_ARM_R: Final[Path] = E760_ROOT / "arm_R"
E760_WORK: Final[Path] = E760_ARM_R / "work" / GROUP
E760_SEED_PREDS13: Final[Path] = E760_WORK / "seed_preds13" / TAG
"""Arm R's 13-level forecasts of experiment 760: one file per fold and seed, 10 seeds."""
E760_PRETRAINED: Final[Path] = E760_WORK / f"pretrained_{TAG}"
"""Arm R's pre-trained encoders, one file per fold and seed (M0's frozen encoders)."""
E760_STATS: Final[Path] = E760_WORK / "stats" / "B1"
E760_W560: Final[Path] = E760_ARM_R / "inputs" / "w560"
"""Experiment 760's expected-weather cache, which holds the long ENS history from 2020-10-15."""
E760_BASELINES: Final[Path] = E760_ROOT / "baselines" / "test"
E760_TRUTH: Final[Path] = E760_ROOT / "scores" / "truth.parquet"
E760_CAPACITY: Final[Path] = E760_ROOT / "scores" / "capacity.json"
OBSERVED: Final[Path] = E760_INPUTS / "observed.parquet"
FLAGGED_KEYS: Final[Path] = E760_INPUTS / "flagged_keys.parquet"
GRID_END: Final[datetime] = datetime(2026, 12, 19, 23, 30, tzinfo=UTC)
"""The grid of experiment 760's cache ends here (the 2026-12 ship fold's last valid time)."""
FIRST_ORIGIN_DAY: Final[datetime] = datetime(2024, 11, 1, tzinfo=UTC)
N_ORIGINS: Final[int] = 760
"""Origin days 2024-11-01 to 2026-11-30, the extent of experiment 760's `raw_test` matrices."""
E669_MONTHS: Final[tuple[str, ...]] = (*_months(first="2024-11", count=25), "2026-12")
"""Experiment 669's fold list as experiment 760 set it (25 folds and the ship fold)."""
FLAG_COUNTS_ALL: Final[dict[int, int]] = {28: 882, 27: 10}
"""All `substation_zero` flags of the cleaned power table that experiment 760 stored."""


class GateError(k740.GateError):
    """A review marker is missing or records scripts that have changed since the review."""


class CheckFailedError(RuntimeError):
    """A check, a gate, or a stop rule failed; the process exits with `EXIT_CHECK_FAILED`."""


class SealedRefusedError(GateError):
    """The sealed marker is missing, or does not match the committed development verdict."""


def is_smoke() -> bool:
    """Return whether this process runs the smoke run (`E770_SMOKE=1`)."""
    return os.environ.get("E770_SMOKE") == "1"


def timing_gate_stop_path() -> Path:
    """Return the record that the timing gate writes when the projection is over the stop line without M0g."""
    return DATA_DIR / "logs" / "timing_gate_stop"


def timing_gate_stopped() -> bool:
    """Return whether the timing gate stopped the run (the report then gives verdict row 0)."""
    return timing_gate_stop_path().exists()


def m0g_dropped() -> bool:
    """Return whether the timing gate dropped arm M0g (`logs/m0g_dropped` exists under the data root)."""
    return (DATA_DIR / "logs" / "m0g_dropped").exists()


def active_arms() -> tuple[str, ...]:
    """Return the arms that the scorer, the report, and the figures read: every arm but a dropped M0g."""
    return tuple(a for a in ARMS if not (a == "M0g" and m0g_dropped()))


def months_of(*, name: str) -> tuple[str, ...]:
    """Return a named month set.

    Args:
        name: A key of `MONTH_SETS`.

    Returns:
        The months.
    """
    return MONTH_SETS[name]


def arm_seeds_of(*, arm: str) -> tuple[int, ...]:
    """Return the seeds of an arm (5 for the arms, 10 for arm R)."""
    return CONTROL_SEEDS if arm == "R" else SEEDS


def valid_end_of(*, fold: str) -> datetime:
    """Return the valid-time limit of a fold's scored rows: end of June 2026, or 2026-09-15 if sealed."""
    return SEALED_VALID_END if fold in SEALED_FOLDS else SELECTION_END_UTC


def units_of(*, arm: str) -> tuple[tuple[str, tuple[int, ...] | None], ...]:
    """Return the fitted networks of an arm as (unit name, rows of the series it trains on).

    Every arm but M0g has one network that trains on both series (`None` rows). M0g has one network
    per grid supply point, named `M0g_28` and `M0g_27`, each training on its own series' rows.
    """
    if arm == "M0g":
        return tuple((f"M0g_{series}", (row,)) for row, series in enumerate(SERIES))
    return ((arm, None),)


def arm_root(*, arm: str) -> Path:
    """Return the folder of an arm's work: `<data root>/<arm>`."""
    return DATA_DIR / arm


def state_path(*, arm: str, fold: str, seed: int, stage: int, hidden: bool = False) -> Path:
    """Return the state file of one arm, fold, seed, and stage."""
    base = DATA_DIR / "hidden" if hidden else DATA_DIR
    return base / "models" / arm / f"{fold}_s{seed}_stage{stage}.pt"


def smoke_state_path(*, arm: str, fold: str, seed: int, stage: int) -> Path:
    """Return the state file that the smoke run (`run_phases.sh P1`) wrote for one arm."""
    return SMOKE_DATA_DIR / "models" / arm / f"{fold}_s{seed}_stage{stage}.pt"


def loss_history_path(*, arm: str, fold: str, seed: int, stage: int, hidden: bool = False) -> Path:
    """Return the loss-history file of one arm, fold, seed, and stage."""
    base = DATA_DIR / "hidden" if hidden else DATA_DIR
    return base / "loss_history" / arm / f"{fold}_s{seed}_stage{stage}.json"


def fit_log_path(*, arm: str, fold: str, seed: int, hidden: bool = False) -> Path:
    """Return the fit-log file of one arm, fold, and seed."""
    base = DATA_DIR / "hidden" if hidden else DATA_DIR
    return base / "logs" / arm / f"{fold}_s{seed}_fit.json"


def forecast_path(
    *,
    arm: str,
    fold: str,
    seed: int,
    rows: str = "test",
    variant: str = "base",
    hidden: bool = False,
) -> Path:
    """Return the 13-level forecast file of one arm, fold, and seed (experiment 750's layout)."""
    base = DATA_DIR / "hidden" if hidden else DATA_DIR
    folder = "seed_preds13" if rows == "test" else "seed_preds13_val"
    suffix = "" if variant == "base" else f"_{variant}"
    return base / folder / f"{arm}{suffix}" / f"{fold}_s{seed}.parquet"


def control_path(*, fold: str, seed: int) -> Path:
    """Return arm R's stored forecast of experiment 760 for one fold and seed."""
    return E760_SEED_PREDS13 / f"{fold}_s{seed}.parquet"


def chain_root(*, hidden: bool = False) -> Path:
    """Return the root of experiment 740's chain under this experiment (`E00740_ROOT`).

    The hidden-power gate has a chain root of its own, whose power file holds no reading from the
    cutoff on.
    """
    return (DATA_DIR / "hidden" if hidden else DATA_DIR) / "chain"


CODE_HASH_MODULES: Final[tuple[str, ...]] = (
    "e00770_common.py",
    "e00770_recipe.py",
    "e00770_inputs.py",
    "e00770_level.py",
    "e00770_model.py",
    "e00770_patch.py",
    "e00770_train.py",
    "e00770_fit.py",
)
"""The modules whose bytes decide whether a finished fit is still current.

A change to the scorer, the checks, the report, or a shell script leaves a fit's states valid, so
those files stay out of the hash."""


def code_hash() -> str:
    """Return one hash of the modules that decide a fit's states, recorded in every fit log."""
    digest = hashlib.sha256()
    for name in CODE_HASH_MODULES:
        digest.update(name.encode())
        digest.update((CODE_DIR / name).read_bytes())
    for key, path in external_files().items():
        digest.update(key.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_text_atomic(*, path: Path, text: str) -> None:
    """Write a text file through a temporary name, so that a crash leaves no half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


EXTERNAL_GLOBS: Final[tuple[str, ...]] = (
    "00713-*/e00713_*.py",
    "00725-*/e00725_*.py",
    "00632-*/e00632_data.py",
    "00581-*/e00581_bank.py",
    "00753-*/e00753_score.py",
    "00753-*/e00753_common.py",
    "00667-*/e00667_*.py",
    "00578-*/e00578_common.py",
    "00709-*/e00709_*.py",
)
"""Earlier experiments' modules that the fit, the checks, or the scorer run and that the markers and
the fit hash cover (experiment 740's own set covers the rest of the closure)."""


def external_files() -> dict[str, Path]:
    """Return the earlier experiments' files of `EXTERNAL_GLOBS`, keyed `ext/<file name>`."""
    root = REPO_DIR / "ml-experiments"
    return {f"ext/{p.name}": p for pattern in EXTERNAL_GLOBS for p in sorted(root.glob(pattern))}


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts, experiment 761's stitching, and 740's files.

    This folder's files are keyed as `e770/<name>`, experiment 761's stitching module as
    `e761/e00761_core.py`, the modules of `EXTERNAL_GLOBS` as `ext/<name>`; experiment 740's keys
    (its scripts, the closure's modules, and `src/studies`) stay as they are.
    """
    files = {f"e770/{p.name}": p for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]}
    for stitch in (REPO_DIR / "ml-experiments").glob("00761-*/e00761_core.py"):
        files["e761/e00761_core.py"] = stitch
    files.update(external_files())
    out = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    out.update(k740.script_hashes())
    return dict(sorted(out.items()))


def script_closure(*, script: str) -> set[str]:
    """Return the keys of the files whose bytes a marker check must match for `script`.

    The set holds the script itself, every `e00770_*.py` module that it imports (directly or
    through another module of this folder, nested imports included), every shell file, and
    experiment 761's stitching module. A change to a module that the script never imports leaves
    the marker valid for that script.

    Args:
        script: The asking script, keyed as in `script_hashes` (`e770/<name>`).

    Returns:
        The keys in `e770/<name>` form, plus `e761/e00761_core.py`.
    """
    prefix = "e770/"
    pending = [script.removeprefix(prefix)]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        path = CODE_DIR / name
        if name in seen or not path.exists():
            continue
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            pending.extend(f"{m}.py" for m in modules if (CODE_DIR / f"{m}.py").exists())
    keys = {f"{prefix}{n}" for n in seen} | {f"{prefix}{p.name}" for p in CODE_DIR.glob("*.sh")}
    return keys | {"e761/e00761_core.py", *external_files()}


def closure_hash(*, script: str) -> str:
    """Return one hash of the bytes of every file in `script_closure(script=script)`.

    Args:
        script: The asking script, keyed as in `script_hashes` (`e770/<name>`).

    Returns:
        The hex digest, which changes when any file the script runs changes.
    """
    now = script_hashes()
    digest = hashlib.sha256()
    for key in sorted(script_closure(script=script)):
        digest.update(key.encode())
        digest.update(now.get(key, "").encode())
    return digest.hexdigest()


def require_marker(*, marker: MarkerType, script: str, reviews: Path | None = None) -> None:
    """Refuse to continue unless the marker exists and records the asking script's code as now.

    The check compares the hash of every file the asking script runs (`script_closure`) and of
    every file of experiment 740, so a change to a script that this script never imports does not
    invalidate the marker.

    Args:
        marker: The review whose marker is required.
        script: The script asking for the gate, keyed as in `script_hashes`.
        reviews: The folder of the markers; defaults to `REVIEWS_DIR`.

    Raises:
        GateError: If the marker is missing, a recorded hash differs from the hash now, or the
            asking script is not in the marker.
    """
    path = (reviews or REVIEWS_DIR) / f"{marker}.json"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise GateError(msg)
    recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
    now = script_hashes()
    relevant = script_closure(script=script) | {
        n for n in recorded if not n.startswith(("e770/", "e761/"))
    }
    changed = sorted(n for n in recorded if n in relevant and recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the review in {path}: {changed}; re-check the diff first"
        raise GateError(msg)
    if script not in recorded:
        msg = f"{script} is not among the scripts the review in {path} recorded"
        raise GateError(msg)
    print(f"review marker {marker} found; {len(relevant)} script hashes match", flush=True)


def sealed_marker_problems(
    *,
    marker_path: Path,
    verdict_path: Path,
    git: Callable[[list[str]], tuple[int, str]],
) -> list[str]:
    """Return why the sealed block may not be scored (an empty list when it may).

    The marker holds `{"commit": <sha>, "verdict_sha256": <sha256 of scores/verdict.json>}`.

    Args:
        marker_path: The marker file.
        verdict_path: `scores/verdict.json` as it is now.
        git: A function taking git arguments and returning `(exit code, stdout)`.

    Returns:
        One sentence per failed condition.
    """
    if not marker_path.exists():
        return [f"the sealed marker {marker_path} is missing"]
    try:
        body = json.loads(marker_path.read_text())
        commit, recorded = str(body["commit"]), str(body["verdict_sha256"])
    except ValueError, KeyError, TypeError:
        return ["the sealed marker is not a JSON object with `commit` and `verdict_sha256`"]
    problems = []
    if git(["cat-file", "-e", f"{commit}^{{commit}}"])[0] != 0:
        problems.append(f"commit {commit} does not exist")
    elif git(["merge-base", "--is-ancestor", commit, "HEAD"])[0] != 0:
        problems.append(f"commit {commit} is not an ancestor of HEAD")
    else:
        code, text = git(["show", f"{commit}:{RESULT_MD}"])
        if code != 0 or not any(
            line.strip()
            .lstrip("#* ")
            .lower()
            .startswith(("development_verdict:", "development verdict"))
            for line in text.splitlines()
        ):
            problems.append(f"{RESULT_MD} at {commit} holds no development verdict")
    if not verdict_path.exists():
        problems.append(f"{verdict_path} is missing")
    elif hashlib.sha256(verdict_path.read_bytes()).hexdigest() != recorded:
        problems.append("verdict.json changed since the sealed marker was written")
    return problems


def git(arguments: list[str]) -> tuple[int, str]:
    """Run `git` in the repository and return its exit code and standard output."""
    done = subprocess.run(
        ["git", "-C", str(REPO_DIR), *arguments], capture_output=True, text=True, check=False
    )
    return done.returncode, done.stdout


def link_chain(*, root: Path) -> None:
    """Link the read-only inputs that experiment 669's closure reads into a chain root.

    `<root>/arm_R/inputs/raw_test` points at experiment 760's test rows and
    `<root>/arm_R/inputs/w560` at experiment 760's expected-weather cache (the long ENS history);
    both are read only. The cleaned power grid is not linked: `observed_path` returns experiment
    760's file (or the hidden chain's own copy).

    Args:
        root: A chain root (`<data root>/chain` or `<data root>/hidden/chain`).

    Raises:
        CheckFailedError: If a link's target does not exist, or a link's path is a real folder or
            points elsewhere.
    """
    folder = root / "arm_R" / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    targets = {
        "raw_test": (E760_INPUTS / "raw_test").resolve(),
        "w560": E760_W560.resolve(),
    }
    for name, target in targets.items():
        if not target.exists():
            msg = f"{target} does not exist, so {folder / name} cannot link to it"
            raise CheckFailedError(msg)
        link = folder / name
        if link.is_symlink():
            if link.resolve() != target:
                msg = f"{link} points at {link.resolve()}, not {target}"
                raise CheckFailedError(msg)
        elif link.exists():
            msg = f"{link} is not a link"
            raise CheckFailedError(msg)
        else:
            link.symlink_to(target)


def observed_path(*, hidden: bool = False) -> Path:
    """Return the power grid a process reads: experiment 760's, or the hidden chain's own copy."""
    if hidden:
        return chain_root(hidden=True) / "arm_R" / "inputs" / "observed.parquet"
    return OBSERVED


# --- the time log -------------------------------------------------------------------------------


def time_log_path() -> Path:
    """Return the per-phase time log, `logs/phase_times.tsv`, which `gpu.sh` appends to."""
    return DATA_DIR / "logs" / "phase_times.tsv"


def gpu_process_hours(*, path: Path | None = None) -> float:
    """Return the GPU-process-hours summed over the `gpu` lines of the time log.

    A line holds the arm, the phase, the device, the start and end (UTC), the exit code, and the
    start and end in seconds since the epoch.

    Args:
        path: The log, or None for this experiment's log.

    Returns:
        The summed hours; 0 when the log does not exist.
    """
    log = time_log_path() if path is None else path
    if not log.exists():
        return 0.0
    total = 0.0
    for line in log.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 8 and parts[2] == "gpu":
            total += float(parts[7]) - float(parts[6])
    return total / 3600.0


def phase_seconds(*, path: Path | None = None) -> dict[str, float]:
    """Return the seconds of every successful `gpu` phase (exit code 0), keyed by phase name.

    A phase that succeeded more than once keeps its latest line.
    """
    log = time_log_path() if path is None else path
    out: dict[str, float] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 8 and parts[2] == "gpu" and parts[5] == "0":
                out[parts[1]] = float(parts[7]) - float(parts[6])
    return out


def import_smoke_hours(*, smoke_log: Path, main_log: Path) -> int:
    """Copy the smoke run's `gpu` lines into the main time log, so the total counts them.

    Each copied line's phase gets the prefix `smoke:`, so that the timing projection, which looks
    up the phases `<arm>-fit-<fold>` by name, does not read these lines as timing-fold times. The
    projection reads them only as the fixed cost of an arm. A line already in the main log is not
    copied again.

    Args:
        smoke_log: The smoke root's `logs/phase_times.tsv`.
        main_log: The main root's `logs/phase_times.tsv`.

    Returns:
        The number of lines added.
    """
    if not smoke_log.exists():
        return 0
    have = set(main_log.read_text().splitlines()) if main_log.exists() else set()
    added = []
    for line in smoke_log.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 8 or parts[2] != "gpu":
            continue
        parts[1] = f"smoke:{parts[1]}"
        copied = "\t".join(parts)
        if copied not in have:
            added.append(copied)
    if added:
        main_log.parent.mkdir(parents=True, exist_ok=True)
        with main_log.open("a") as handle:
            handle.write("\n".join(added) + "\n")
    return len(added)


TIMING_EXTRA_HOURS_READOUTS: Final[float] = 0.3
"""The allowance for the follow-share bank."""
TIMING_EXTRA_HOURS_GALLERY: Final[float] = 0.1
"""The allowance for the injected-step gallery (one fold's data build on the GPU)."""
TIMING_SAFETY_FACTOR: Final[float] = 1.1
"""The projection multiplies the remaining fits and forecasts by this margin."""
HIDDEN_GATE_ARMS: Final[tuple[str, ...]] = ("M0", "M1", "M0f")
MARGINAL_FLOOR_SHARE: Final[float] = 0.2
"""The least share of an arm's seed-0 time that the projection treats as per-seed work."""


def n_fits_of(*, arm: str, folds: int) -> int:
    """Return the fits of an arm over `folds` folds: every seed at every fold."""
    return folds * len(SEEDS)


def timing_projection(*, path: Path | None = None, folds: int = len(FOLDS_ALL)) -> dict[str, float]:
    """Project the total GPU-process-hours from the timing fold's seed 0 lines of the time log.

    A fit process builds the fold's data once (the fixed cost `F`) and then fits or predicts every
    seed of one arm and fold. The timing fold's seed-0 time therefore contains the fixed cost once,
    and the full run pays it once per arm and fold, not once per seed. The fixed cost of an arm is
    the duration of the smoke run's `smoke:<arm>-fit-<smoke fold>` and `smoke:<arm>-predict-<smoke fold>`
    lines, which `import_smoke_hours` copies into the log. The smoke run's fixed cost understates
    the real one, so the projection errs on the high side. The marginal time `M` of an arm per seed
    is the timing fold's seed-0 fit and predict time minus `F`, never below `MARGINAL_FLOOR_SHARE`
    of the seed-0 time.

    The full run is `folds` times the sum of `F` over the arms, plus `folds * len(SEEDS)` times
    the sum of `M` (the seed-0 time of arm M0g already covers both of its groups). The projection is
    the hours spent so far, plus the full run less the seed-0 lines of the timing fold, plus the
    hidden-power gate, plus the read-outs' allowance. The result holds the projection with and
    without arm M0g, because M0g is dropped first.

    Args:
        path: The log, or None for this experiment's log.
        folds: The folds of the full run (the development and sealed folds).

    Returns:
        The pieces in hours (per arm the seed-0 time, `F`, and `M`), `projected_total`, and
        `projected_total_without_m0g`.

    Raises:
        CheckFailedError: If the log lacks a successful smoke or timing-fold fit or predict line of
            an arm.
    """
    log = time_log_path() if path is None else path
    seconds = phase_seconds(path=log)
    seed_zero: dict[str, float] = {}
    fixed: dict[str, float] = {}
    marginal: dict[str, float] = {}
    for arm in ARMS:
        names = (f"{arm}-fit-{TIMING_FOLD}", f"{arm}-predict-{TIMING_FOLD}")
        smoke_names = (f"smoke:{arm}-fit-{SMOKE_FOLD}", f"smoke:{arm}-predict-{SMOKE_FOLD}")
        missing = [n for n in (*names, *smoke_names) if n not in seconds]
        if missing:
            msg = f"the time log {log} lacks successful lines for {missing}"
            raise CheckFailedError(msg)
        seed_zero[arm] = sum(seconds[n] for n in names) / 3600.0
        fixed[arm] = sum(seconds[n] for n in smoke_names) / 3600.0
        marginal[arm] = max(seed_zero[arm] - fixed[arm], MARGINAL_FLOOR_SHARE * seed_zero[arm])
    spent = gpu_process_hours(path=log)
    hidden = sum(seed_zero[a] for a in HIDDEN_GATE_ARMS)

    def total(arms: tuple[str, ...]) -> float:
        full = folds * sum(fixed[a] for a in arms) + folds * len(SEEDS) * sum(
            marginal[a] for a in arms
        )
        remaining = TIMING_SAFETY_FACTOR * (full - sum(seed_zero[a] for a in arms))
        return spent + remaining + hidden + TIMING_EXTRA_HOURS_READOUTS + TIMING_EXTRA_HOURS_GALLERY

    return {
        **{f"hours_{a}_seed_0": h for a, h in seed_zero.items()},
        **{f"hours_{a}_fixed": h for a, h in fixed.items()},
        **{f"hours_{a}_marginal": h for a, h in marginal.items()},
        "spent": spent,
        "hidden_gate": hidden,
        "readouts": TIMING_EXTRA_HOURS_READOUTS,
        "gallery": TIMING_EXTRA_HOURS_GALLERY,
        "safety_factor": TIMING_SAFETY_FACTOR,
        "projected_total": total(ARMS),
        "projected_total_without_m0g": total(CORE_ARMS),
    }


def append_time_log(
    *, phase: str, device: str, start_s: float, end_s: float, code: int, arm: str = "-"
) -> None:
    """Append one line to the time log, in the format `gpu.sh` writes."""
    path = time_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    start = datetime.fromtimestamp(start_s, tz=UTC).strftime(fmt)
    end = datetime.fromtimestamp(end_s, tz=UTC).strftime(fmt)
    line = "\t".join([arm, phase, device, start, end, str(code), f"{start_s:.0f}", f"{end_s:.0f}"])
    with path.open("a") as handle:
        handle.write(line + "\n")


def assert_under_gpu_stop(*, log: Path | None = None) -> float:
    """Return the GPU-process-hours spent, and raise `CheckFailedError` at `GPU_HOURS_STOP`."""
    hours = gpu_process_hours(path=log)
    if hours >= GPU_HOURS_STOP:
        msg = f"{hours:.3f} GPU-process-hours spent; the stop line is {GPU_HOURS_STOP}"
        raise CheckFailedError(msg)
    return hours


def required_check_files() -> dict[str, list[Path]]:
    """Return the check records that must exist before the long fits, grouped by gate.

    `leakage` holds the poison, origin-time, and hidden-power records (default and fresh sources);
    `other` holds the input, adapter, ens-fallback, and synthetic records.
    """
    folder = DATA_DIR / "checks"
    spot = MONTH_SETS["spot"]
    leakage = [
        f"{kind}_{SMOKE_FOLD}{fresh}.json"
        for kind in ("poison_predict", "poison_train")
        for fresh in ("", "_fresh")
    ]
    leakage += [f"origin_{fold}{fresh}.json" for fold in spot for fresh in ("", "_fresh")]
    leakage += ["hidden_power.json", "hidden_compare.json"]
    other = ["inputs.json", f"synthetic_{TIMING_FOLD}.json", "all_folds_fallback.json"]
    other += [
        f"{kind}_{fold}{fresh}.json"
        for kind in ("adapter", "ens_fallback")
        for fold in spot
        for fresh in ("", "_fresh")
    ]
    return {"leakage": [folder / n for n in leakage], "other": [folder / n for n in other]}


CHECK_PREFIX: Final[dict[str, str]] = {
    "adapter": "adapter_",
    "origin": "origin_",
    "ens-fallback": "ens_fallback_",
    "ens-fallback-all": "all_folds_fallback",
    "poison": "poison_predict_",
    "poison-train": "poison_train_",
    "hidden-power": "hidden_power",
    "hidden-compare": "hidden_compare",
    "synthetic": "synthetic_",
    "inputs": "inputs",
}
"""The record-file prefix of each `e00770_checks.py` subcommand."""


def failure_superseded(*, phase: str, failed_at: float, files: list[Path]) -> bool:
    """Return whether every required record of a failed check's subcommand was rewritten after the failure.

    Args:
        phase: The failed phase, `checks <subcommand>` with the word `fresh` appended for M0f's sources.
        failed_at: The failure record's modification time.
        files: Every required check record.

    Returns:
        True when the subcommand's records (the fresh ones only for a fresh failure, the default
        ones otherwise) all exist and are newer than the failure.
    """
    words = phase.split()
    fresh = words[-1] == "fresh"
    prefix = CHECK_PREFIX.get(words[1] if len(words) > 1 else "")
    if prefix is None:
        return False
    mine_files = [
        p for p in files if p.name.startswith(prefix) and p.name.endswith("_fresh.json") == fresh
    ]
    return bool(mine_files) and all(
        p.exists() and p.stat().st_mtime > failed_at for p in mine_files
    )


def check_problems(*, newer_than_marker: bool) -> list[str]:
    """Return why the check records do not clear the leakage gates (an empty list when they do).

    A problem is a required record that is missing, a record older than the `fixed_code_review`
    marker (when `newer_than_marker`), or a failure record of a check phase whose subcommand has
    not rewritten all of its records since (`failure_superseded`), so that a partial re-run of one
    check clears that check's failure and no other.
    """
    required = required_check_files()
    problems = [
        f"{p.name} is missing" for files in required.values() for p in files if not p.exists()
    ]
    every = [p for files in required.values() for p in files]
    if newer_than_marker:
        marker = REVIEWS_DIR / "fixed_code_review.json"
        if not marker.exists():
            problems.append("the fixed_code_review marker is missing")
        else:
            problems += [
                f"{p.name} is older than the fixed_code_review marker"
                for p in required["leakage"]
                if p.exists() and p.stat().st_mtime < marker.stat().st_mtime
            ]
    for record in sorted((DATA_DIR / "logs").glob("failure_*.json")):
        body = json.loads(record.read_text())
        phase = str(body.get("phase", ""))
        if (
            phase.startswith("checks ")
            and not phase.startswith("checks storage")
            and not failure_superseded(phase=phase, failed_at=record.stat().st_mtime, files=every)
        ):
            problems.append(f"{record.name}: a check phase failed ({phase})")
    return problems


def write_failure_record(*, phase: str, arm: str, error: BaseException) -> Path:
    """Write a JSON record of a failed phase, with the exception message and its traceback.

    Args:
        phase: The phase that failed.
        arm: The arm, or `-`.
        error: The exception.

    Returns:
        The record's path.
    """
    stamp = datetime.now(tz=UTC)
    record = {
        "phase": phase,
        "arm": arm,
        "time_utc": stamp.isoformat(),
        "exception_type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    folder = DATA_DIR / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in phase)
    path = folder / f"failure_{safe}_{arm}_{stamp:%Y%m%dT%H%M%S%f}.json"
    write_text_atomic(path=path, text=json.dumps(record, indent=1))
    return path


def run_guarded(*, phase: str, arm: str, main: Callable[[], None]) -> int:
    """Run `main` and return the exit code; a failure writes a record with the traceback.

    Args:
        phase: The phase name for the record.
        arm: The arm, or `-`.
        main: The phase's work.

    Returns:
        `EXIT_DONE`, `EXIT_MARKER` when a review gate or the sealed marker refused,
        `EXIT_CHECK_FAILED` when a check, a gate, or a stop rule failed, and `EXIT_FAILED` for any
        other exception.
    """
    try:
        main()
    except (GateError, k740.GateError) as error:
        print(f"REFUSED: {error}", file=sys.stderr, flush=True)
        return EXIT_MARKER
    except (CheckFailedError, k740.IsolationError) as error:
        path = write_failure_record(phase=phase, arm=arm, error=error)
        traceback.print_exception(error)
        print(f"CHECK FAILED: {phase}; record {path}", file=sys.stderr, flush=True)
        return EXIT_CHECK_FAILED
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code says so
        path = write_failure_record(phase=phase, arm=arm, error=error)
        traceback.print_exception(error)
        print(f"FAILED: {phase} (arm {arm}); record {path}", file=sys.stderr, flush=True)
        return EXIT_FAILED
    return EXIT_DONE


def main() -> None:  # noqa: PLR0912
    """Print the marker body, check a marker, print the GPU-process-hours, or list months."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(EXIT_MARKER)
    elif command == "checks-gate":
        problems = check_problems(newer_than_marker=True)
        for problem in problems:
            print(f"REFUSED: {problem}", file=sys.stderr)
        if problems:
            sys.exit(EXIT_CHECK_FAILED)
    elif command == "gpu-hours":
        hours = gpu_process_hours()
        print(f"{hours:.3f}")
        if hours >= GPU_HOURS_STOP:
            sys.exit(EXIT_CHECK_FAILED)
    elif command == "projection":
        try:
            projection = timing_projection()
        except CheckFailedError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(EXIT_CHECK_FAILED)
        print(json.dumps(projection, indent=1))
        if projection["projected_total_without_m0g"] > GPU_HOURS_STOP:
            timing_gate_stop_path().parent.mkdir(parents=True, exist_ok=True)
            timing_gate_stop_path().write_text(json.dumps(projection, indent=1))
            print(
                f"projection over {GPU_HOURS_STOP} GPU-process-hours even without M0g",
                file=sys.stderr,
            )
            sys.exit(EXIT_CHECK_FAILED)
        timing_gate_stop_path().unlink(missing_ok=True)  # a gate that passes clears an older stop
        if projection["projected_total"] > GPU_HOURS_STOP:
            marker = DATA_DIR / "logs" / "m0g_dropped"
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(projection, indent=1))
            print(
                f"projection over {GPU_HOURS_STOP} GPU-process-hours with M0g: M0g is dropped "
                f"(wrote {marker}); tell the manager",
                file=sys.stderr,
            )
    elif command == "import-smoke-hours":
        added = import_smoke_hours(
            smoke_log=SMOKE_DATA_DIR / "logs" / "phase_times.tsv",
            main_log=DEFAULT_DATA_DIR / "logs" / "phase_times.tsv",
        )
        print(f"{added} smoke GPU lines added to the main time log")
    elif command == "exit-record" and len(sys.argv) == 5:
        error = RuntimeError(f"the process exited with code {sys.argv[4]} outside Python")
        write_failure_record(phase=sys.argv[2], arm=sys.argv[3], error=error)
    elif command == "months" and len(sys.argv) == 3 and sys.argv[2] in MONTH_SETS:
        print(" ".join(MONTH_SETS[sys.argv[2]]))
    else:
        print(
            "usage: e00770_common.py hashes | require MARKER SCRIPT | checks-gate | gpu-hours | projection "
            "| import-smoke-hours | exit-record PHASE ARM CODE "
            "| months {dev|sealed|all|screen|other|spot}",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
