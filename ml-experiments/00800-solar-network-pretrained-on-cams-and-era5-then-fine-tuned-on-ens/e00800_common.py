"""Paths, arms, fine-tune settings, blocks, and run guards of experiment 800.

Experiment 800 asks whether a solar network pre-trained on 15-minute CAMS irradiance and ERA5
weather and then fine-tuned on ENS forecasts has a smaller autumn bias than the network trained on
ENS (arm E0) and a bias no larger than E0 with a trailing 28-day correction (arm E0B), without a
larger error, and has a lower CRPS than the pre-trained network fed ENS (arm A2). Every output goes
to the experiment's own data folder (`DATA_DIR`), which `E00800_DATA_DIR` redirects for a smoke
test. Nothing here writes to an earlier experiment's folder. Seeds, refits, block months, and
bootstrap constants come from `e00795_common`, so a smoke test also sets `E00795_SMOKE=1` (the
launcher does) and never sets `E00795_DATA_DIR`.

- **Fitted families.** `F` fine-tunes the stored best-epoch state of experiment 795's A2, `E0F`
  fine-tunes the stored state of E0 (the extra-training-stage control), `M` trains from scratch on
  analysis rows and ENS rows with a source flag, and `MF` fine-tunes `M` on the last 365 days of
  ENS rows before the stopping window.
- **Arms.** Each family has a corrected arm that adds the trailing 28-day correction of experiment
  795 (`FB`, `E0FB`, `MB`, `MFB`). The references are experiment 795's stored `E0`, `E0B`, `A2`, and
  `A2B`.
- **Guards.** The code-hash stamp, the check that imported attributes exist, and the failure record
  of experiments 745 and 795, with the record going to this experiment's folder.
"""

import hashlib
import json
import math
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

import e00795_common as p795
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = os.environ.get("E00800_SMOKE") == "1"
STANDIN: Final[bool] = os.environ.get("E00800_STANDIN") == "1"
"""True in the scratch dry run of the deciding path, which scores experiment 795's stored tables.

The dry run stands experiment 795's families `E0S` and `A2` in for this experiment's fitted
families, so that `first_group_dev`, `decide`, and `confirm_facts` run on real tables before any fit
exists. Its facts files are marked `standin` and are never read as results.
"""
SLUG: Final[str] = "00800-solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00800_DATA_DIR"])
    if "E00800_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
if STANDIN and ("E00800_DATA_DIR" not in os.environ or SMOKE):
    _msg = "E00800_STANDIN=1 needs E00800_DATA_DIR (a scratch folder) and no E00800_SMOKE"
    raise SystemExit(_msg)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
FIT_DIR: Final[Path] = DATA_DIR / "fits"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
KNOWN_ANSWER_DIR: Final[Path] = DATA_DIR / "known_answer"
MARKER_DIR: Final[Path] = REAL_DIR / "review"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
CHECKS_PATH: Final[Path] = DATA_DIR / "checks.json"
POWER_CHECK_PATH: Final[Path] = SCORE_DIR / "facts_power_check.json"
H_COMMITTED_PATH: Final[Path] = MARKER_DIR / "h_committed.json"
"""Written by the manager once h and the predicted verdict are committed to the plan page."""
LEAKAGE_FOUND_PATH: Final[Path] = MARKER_DIR / "leakage_found.json"
"""Written by the manager or a reviewer when leakage is found after scoring (verdict `invalid`).

It holds `{"arms": [...]}`, the arms that leaked. Only arms of the second group (`M`, `MB`, `MF`,
`MFB`) leave the verdict standing on F; a file without an `arms` list, or one naming any other arm,
makes the verdict `invalid`.
"""
SECOND_GROUP_ARMS: Final[tuple[str, ...]] = ("M", "MB", "MF", "MFB")
REGISTRATION_PATTERN: Final[str] = (
    r"^Registered before phase 3: h = (\d+\.\d{2}) points; predicted verdict: `([a-z ]+)`\.$"
)
"""The one line of the plan page that registers h and the predicted verdict (a multi-line regex).

The manager commits exactly one such line to the plan page, as `REGISTRATION_SAMPLE_LINE` shows: h
to two decimals, and the predicted verdict in backticks. The phases script holds a copy of this
pattern, and the guard checks keep the two equal.
"""
REGISTRATION_SAMPLE_LINE: Final[str] = (
    "Registered before phase 3: h = 1.65 points; predicted verdict: `partly supported`."
)
PHASES_SH_SHA256: Final[str] = "d10217bac38f8967a22f781487d9b649f211be139226e3b104bc79a2171a4e80"
"""The sha256 of `e00800_phases.sh`; the script refuses to run when its own bytes differ.

The review markers hash only the `*.py` files, so this constant is what makes an edit of the shell
script stale every marker: the edit needs a new constant here, and a new constant changes this file.
"""
DOCS_DIR: Final[Path] = CODE_DIR.parents[1] / "docs" / "ml-experiments" / SLUG
STORED_795_DIR: Final[Path] = p795.REAL_DIR
"""Experiment 795's data folder, read only (its E0 and A2 states and forecasts)."""
STORED_795_MODEL_DIR: Final[Path] = STORED_795_DIR / "models"
STORED_795_FIT_DIR: Final[Path] = STORED_795_DIR / "fits"

FAILURE_EXIT_CODE: Final[int] = p795.FAILURE_EXIT_CODE
GPU_BUSY_EXIT_CODE: Final[int] = p795.GPU_BUSY_EXIT_CODE
MARKER_EXIT_CODE: Final[int] = p795.MARKER_EXIT_CODE
BUDGET_EXIT_CODE: Final[int] = p795.BUDGET_EXIT_CODE
REGISTRATION_EXIT_CODE: Final[int] = 6
"""The phases script's exit code when the committed h and predicted verdict are missing."""
USAGE_EXIT_CODE: Final[int] = 2
"""The phases script's exit code when the core range has not been set."""
GPU_MEMORY_CAP_GB: Final[float] = p795.GPU_MEMORY_CAP_GB
GPU_HOURS_PLAN: Final[float] = 3.2
GPU_HOURS_WARN: Final[float] = 4.0
GPU_HOURS_STOP: Final[float] = 5.0
"""The plan's expected, warn, and stop lines in GPU-process-hours."""
CPU_HOURS_WARN: Final[float] = 3.0
CPU_HOURS_STOP: Final[float] = 4.0
"""The plan's warn and stop lines in CPU-process-hours (checks and scoring)."""

type FamilyType = Literal["F", "E0F", "M", "MF"]
FAMILIES: Final[tuple[FamilyType, ...]] = ("F", "E0F", "M", "MF")
FINE_TUNE_FAMILIES: Final[tuple[FamilyType, ...]] = ("F", "E0F")
"""Families that start from a stored state of experiment 795 (phase 3)."""
SCRATCH_FAMILIES: Final[tuple[FamilyType, ...]] = ("M", "MF")
"""Families of the two-source network (phase 6): `M` first, then `MF`."""
START_FAMILY_795: Final[dict[str, str]] = {"F": "A2", "E0F": "E0"}
"""The family of experiment 795 whose stored state each fine-tuned family starts from."""
ARMS_FIRST: Final[tuple[str, ...]] = ("F", "FB", "E0F", "E0FB")
ARMS_SECOND: Final[tuple[str, ...]] = ("M", "MB", "MF", "MFB")
REFERENCE_ARMS: Final[tuple[str, ...]] = ("E0", "E0B", "A2", "A2B")
CORRECTED_OF: Final[dict[str, str]] = {
    "FB": "F",
    "E0FB": "E0F",
    "MB": "M",
    "MFB": "MF",
    "E0B": "E0",
    "A2B": "A2",
}
"""Each corrected arm and the arm whose seed-averaged median its 28-day ratio is built from."""

SEEDS: Final[tuple[int, ...]] = p795.SEEDS
REFITS: Final[tuple[datetime, ...]] = p795.REFITS
KNOWN_ANSWER_SEED: Final[int] = 310
KNOWN_ANSWER_REFIT: Final[datetime] = datetime(2025, 9, 1, tzinfo=UTC)
KNOWN_ANSWER_LIMIT_POINTS: Final[float] = 1e-5
"""One fine-tune epoch at learning rate 0 reproduces the stored forecast to within this."""
COLUMNS: Final[tuple[str, ...]] = p795.COLUMNS
REFIT_GAP_DAYS: Final[int] = p795.REFIT_GAP_DAYS
VALIDATION_DAYS: Final[int] = p795.VALIDATION_DAYS
EPOCHS: Final[int] = p795.EPOCHS
"""Epochs of arm M, trained from scratch (experiment 795's 20)."""
LAST_INIT: Final[datetime] = p795.LAST_INIT
MIN_ELEVATION_DEG: Final[float] = p795.MIN_ELEVATION_DEG
HORIZON_HOURS: Final[int] = p795.HORIZON_HOURS

FINE_TUNE_LEARNING_RATE: Final[float] = 2e-4
FINE_TUNE_WEIGHT_DECAY: Final[float] = 1e-4
FINE_TUNE_EPOCH_CAP: Final[int] = 8
FINE_TUNE_PATIENCE: Final[int] = 2
FINE_TUNE_MIN_EPOCHS: Final[int] = 1
MF_WINDOW_DAYS: Final[int] = 365
"""Arm MF fine-tunes on ENS rows whose valid time lies this many days before the stopping window."""
SOURCE_FLAG_ANALYSIS: Final[float] = 0.0
SOURCE_FLAG_ENS: Final[float] = 1.0

ORIGIN_MONTHS: Final[tuple[date, ...]] = p795.ORIGIN_MONTHS
D_MONTHS: Final[tuple[date, ...]] = p795.D_MONTHS
K_MONTHS: Final[tuple[date, ...]] = p795.K_MONTHS
Y_MONTHS: Final[tuple[date, ...]] = p795.Y_MONTHS
YEAR1_MONTHS: Final[tuple[date, ...]] = p795.YEAR1_MONTHS
YEAR2_MONTHS: Final[tuple[date, ...]] = p795.YEAR2_MONTHS
Y_OUTSIDE_D_MONTHS: Final[tuple[date, ...]] = tuple(m for m in Y_MONTHS if m not in D_MONTHS)
K_LATE_VALID_AFTER: Final[datetime] = p795.K_LATE_VALID_AFTER

RESAMPLES: Final[int] = p795.RESAMPLES
RNG_SEED: Final[int] = 800
INFLATION: Final[float] = p795.INFLATION
DECIDING_LEVEL: Final[float] = p795.DECIDING_LEVEL
CONTROL_LEVEL: Final[float] = p795.CONTROL_LEVEL
BIAS_BAR_POINTS: Final[float] = 1.0
"""Smallest gain worth porting; criterion (a) needs C1 above max of this and the bar h."""
NO_HARM_POINTS: Final[float] = 0.20
"""No-harm limit on the point estimates of the MAE and CRPS contrasts against E0."""
A2_BIAS_LIMIT_POINTS: Final[float] = -1.0
"""Bias A2 minus F on D must be at least this (criterion (b))."""
C2_CRPS_GAIN_POINTS: Final[float] = 0.20
E0F_MIN_POINTS: Final[float] = 0.5
"""E0F minus F on bias in D must be at least this for `supported` (the extra-stage cap)."""
MIN_SEED_SHARE: Final[float] = 0.8
MIN_SEEDS_PER_REFIT: Final[int] = 8
"""Fewer finished seeds of F or E0F at any refit than this gives `inconclusive`."""
SPLIT_SEEDS: Final[tuple[tuple[int, ...], tuple[int, ...]]] = (
    tuple(range(310, 315)),
    tuple(range(315, 320)),
)
"""The seed-split null of F: seeds 310 to 314 against 315 to 319."""
E0B_WINDOW_DAYS: Final[int] = p795.E0B_WINDOW_DAYS
E0B_LAG_DAYS: Final[int] = p795.E0B_LAG_DAYS
E0B_MIN_ROWS: Final[int] = p795.E0B_MIN_ROWS
E0B_CLIP: Final[tuple[float, float]] = p795.E0B_CLIP
"""The four `E0B_*` constants are experiment 795's trailing-correction settings.

The scorer does not read them (`trailing_ratios` reads experiment 795's own constants); the
constants check compares them with the registered values, so that a change to experiment 795's
constants stops this experiment's checks.
"""


def sha256_of_files(*, files: list[Path]) -> str:
    """Return one sha256 over the names and bytes of `files`, in the order given."""
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def code_fingerprint() -> str:
    """Return one sha256 over every top-level `*.py` of this folder (the files the markers hash)."""
    return sha256_of_files(files=sorted(CODE_DIR.glob("*.py")))


def fit_code_fingerprint() -> str:
    """Return the sha256 over the two files whose bytes decide what a fit produces here.

    A fit's history records it, and the scorer refuses a table whose fingerprint differs.
    """
    return sha256_of_files(files=[CODE_DIR / "e00800_common.py", CODE_DIR / "e00800_solar_fit.py"])


def fit_path(*, family: str, refit: datetime, seed: int, root: Path | None = None) -> Path:
    """Return the quantile table of one fit; its history sits beside it as `.json`."""
    return (root or FIT_DIR) / family / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def state_path(*, family: str, refit: datetime, seed: int, root: Path | None = None) -> Path:
    """Return the network state file of one of this experiment's fitted families."""
    return (root or MODEL_DIR) / f"solar_PLP_{family}_{refit:%Y-%m-%d}_seed{seed}.pt"


def stored_state_path_795(*, family: str, refit: datetime, seed: int) -> Path:
    """Return experiment 795's stored best-epoch state of its family `E0` or `A2`."""
    return STORED_795_MODEL_DIR / f"solar_PLP_{family}_{refit:%Y-%m-%d}_seed{seed}.pt"


def fit_root_for(*, family: str) -> Path:
    """Return the fits folder that holds a family's tables: this experiment's, or 795's."""
    return FIT_DIR if family in FAMILIES else STORED_795_FIT_DIR


def ceil_share(*, count: int) -> int:
    """Return the number of seeds that make `MIN_SEED_SHARE` of `count` (8 of 10)."""
    return math.ceil(MIN_SEED_SHARE * count - 1e-9)


def failure_record(*, error: BaseException, now: datetime, trace: str) -> dict[str, object]:
    """Return the failure record of one exception: script, arguments, message, and traceback."""
    return {
        "script": Path(sys.argv[0]).name,
        "argv": sys.argv,
        "time": f"{now}",
        "exception": repr(error),
        "message": str(error),
        "traceback": trace,
    }


def write_failure(*, error: BaseException, folder: Path) -> Path:
    """Write the failure record of `error` into `folder` and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(tz=UTC)
    record = failure_record(error=error, now=now, trace=traceback.format_exc())
    path = folder / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S%f}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        path = write_failure(error=error, folder=DATA_DIR / "failures")
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(FAILURE_EXIT_CODE)
