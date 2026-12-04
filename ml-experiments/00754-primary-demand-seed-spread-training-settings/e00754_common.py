"""Arms, refits, seeds, paths, and constants shared by the scripts of experiment 754.

Experiment 754 retrains Primary substation neural net v1 (experiment 677's step-5 network with the
two CAMS columns at zero, as experiment 704's arm B serves it) many times per setting, and compares
the seed-to-seed spread of the forecasts. An arm differs from the control only in stage 1 (the
pre-training on ERA5 and CAMS rows): its learning-rate schedule and which epoch's weights it keeps.

- `C`, the control: constant rate 5e-4, the epoch with the lowest validation loss of at most 60,
  early stopping with patience 8.
- `CD`: a per-step cosine decay from 5e-4 to 5e-6 over exactly 60 epochs, no early stopping, the
  last epoch kept.
- `LQ`: a constant rate of 1.25e-4, best epoch of at most 60, patience 8.
- `PF`, descriptive: no stage 1 of its own; every seed starts from arm C's seed-0 stage-1 weights.

`E00754_DATA_DIR` redirects every output to another folder, which the smoke test uses. Nothing here
may be written under experiment 667's, 677's, or 704's folder.
"""

import fcntl
import hashlib
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from studies.sources import ML_EXPERIMENTS_DATA_DIR

type ArmName = Literal["C", "CD", "LQ", "PF"]
type ScheduleKind = Literal["constant", "cosine"]
type KeepKind = Literal["best", "last"]
type StageName = Literal["pre", "step2", "ft"]
type GroupName = Literal["six", "eight"]


@dataclass(frozen=True)
class ArmSettings:
    """The stage-1 settings of one arm (stages 2 and 3 are the chain's own for every arm)."""

    name: ArmName
    role: str
    schedule: ScheduleKind
    rate: float
    floor: float
    """The cosine schedule's rate at its last optimiser step (unused by `constant`)."""
    keep: KeepKind
    max_epochs: int
    pretrains: bool
    """False only for arm PF, which copies arm C's seed-0 stage-1 weights."""


PEAK_RATE: Final[float] = 5e-4
"""Experiment 510's `PRETRAIN_LR`, the control's stage-1 rate."""
FLOOR_RATE: Final[float] = 5e-6
"""Arm CD's rate at its last optimiser step: 1% of the peak."""
LOW_RATE: Final[float] = 1.25e-4
"""Arm LQ's constant stage-1 rate: a quarter of the control's."""
MAX_EPOCHS: Final[int] = 60
"""Experiment 510's `MAX_EPOCHS`; every arm keeps the cap."""

ARMS: Final[dict[ArmName, ArmSettings]] = {
    "C": ArmSettings("C", "control", "constant", PEAK_RATE, PEAK_RATE, "best", MAX_EPOCHS, True),
    "CD": ArmSettings("CD", "candidate", "cosine", PEAK_RATE, FLOOR_RATE, "last", MAX_EPOCHS, True),
    "LQ": ArmSettings("LQ", "candidate", "constant", LOW_RATE, LOW_RATE, "best", MAX_EPOCHS, True),
    "PF": ArmSettings(
        "PF", "descriptive", "constant", PEAK_RATE, PEAK_RATE, "best", MAX_EPOCHS, False
    ),
}
CANDIDATES: Final[tuple[ArmName, ...]] = ("CD", "LQ")
SCORED_ARMS: Final[tuple[ArmName, ...]] = ("C", "CD", "LQ")
CONTROL: Final[ArmName] = "C"

HELD_IN: Final[tuple[str, ...]] = ("2025-11", "2026-02", "2026-04", "2026-06")
HELD_OUT: Final[str] = "2026-08"
GATE_REFIT: Final[str] = "2026-04"
HELD_IN_SEEDS: Final[tuple[int, ...]] = tuple(range(20))
HELD_OUT_SEEDS: Final[tuple[int, ...]] = tuple(range(10))
STORED_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
"""The seeds of experiment 704's stored arm-B forecasts and of the bundle production serves."""
PF_REFITS: Final[tuple[str, ...]] = ("2025-11", "2026-04")
PF_SEEDS: Final[tuple[int, ...]] = tuple(range(10))

SLUG: Final[str] = "00754-primary-demand-seed-spread-training-settings"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00754_DATA_DIR"])
    if "E00754_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
E704_NAME: Final[str] = "00704-cams-free-inference-for-the-primaries-step-5-network"
E704_ARM_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E704_NAME / "arms" / "drop"
"""Experiment 704's arm B (`drop`): stored control fits, chains, and input tables (read only)."""
FORBIDDEN_FOLDERS: Final[tuple[str, ...]] = ("00667", "00677", "00704")
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = DATA_DIR / "review_markers"
"""One `<phase>.ok` file per phase that has passed its review; `run_e00754.sh` checks them."""
TIME_LOG: Final[Path] = DATA_DIR / "time_log.csv"
TIME_LOG_HEADER: Final[str] = "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status"
FAILURE_DIR: Final[Path] = DATA_DIR / "failures"
GATE_PATH: Final[Path] = DATA_DIR / "gate.json"

GATE_QUANTILE_TOLERANCE: Final[float] = 5e-4
"""The largest quantile difference of a refitted seed from experiment 704's file, in capacity points
as a share of capacity (experiment 704 recommends this after finding GPU pre-training not
bit-deterministic)."""
GATE_CRPS_TOLERANCE: Final[float] = 1e-4
"""The largest difference of a seed's pooled CRPS, in points of capacity."""
INTERVAL_LEVEL: Final[float] = 1.0 - 0.05 / 4
"""Two-sided coverage of the held-in intervals: Bonferroni over 2 arms times 2 groups (98.75%)."""
HELD_OUT_LEVEL: Final[float] = 0.95
MARGIN_POINTS: Final[float] = 0.05
"""M: an arm is not worse when the upper ends of d's and D20's intervals are below this."""
SPREAD_BAND: Final[tuple[float, float]] = (0.8, 1.25)
RESAMPLES: Final[int] = 20_000
SERVED_DRAWS: Final[int] = 1_000
"""Pre-drawn sets of 20 seed indices per refit for the served forecast's resampling."""
BLOCK_DAYS: Final[int] = 7
BOOTSTRAP_SEED: Final[int] = 754
HOLDOUT_START: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
GPU_BUDGET_HOURS: Final[float] = 10.5
"""A chain step refuses to start once the time log's `GPU` lines sum to this."""

EXIT_FAILED: Final[int] = 9
EXIT_BUDGET: Final[int] = 8
EXIT_GATE: Final[int] = 10
EXIT_NO_GATE: Final[int] = 11
EXIT_NO_MARKER: Final[int] = 5
"""The launcher's own codes are 3 (a phase failed) and 5 (a review marker is missing)."""

SIGNED_MW: Final[tuple[str, ...]] = ("D5", "D9", "D10", "D11", "D14", "D16")
"""The six Primaries metered in signed MW; the other eight are MVA-only."""
GROUPS: Final[tuple[GroupName, ...]] = ("six", "eight")
GROUP_TITLES: Final[dict[str, str]] = {
    "six": "six signed-MW Primaries",
    "eight": "eight MVA-only Primaries",
}
SERVED_SEED_COUNTS: Final[tuple[int, ...]] = (1, 3, 5, 10, 20)

FINGERPRINT_FILES: Final[tuple[str, ...]] = ("e00754_train.py", "e00754_run.py", "e00754_chain.sh")
"""The files whose source enters the gate's fingerprint; a change to any voids the gate."""


def code_sha256() -> str:
    """Return the SHA-256 of the source of the files in `FINGERPRINT_FILES`, in that order."""
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        digest.update(name.encode())
        digest.update((Path(__file__).resolve().parent / name).read_bytes())
    return digest.hexdigest()


def assert_safe_data_dir() -> None:
    """Raise unless the data folder is this experiment's (or a smoke folder)."""
    text = str(DATA_DIR.resolve())
    if "754" not in DATA_DIR.name:
        msg = f"the data folder {text} is not this experiment's: its name must contain 754"
        raise AssertionError(msg)
    for forbidden in FORBIDDEN_FOLDERS:
        if f"/{forbidden}-" in text:
            msg = f"the data folder {text} is under experiment {forbidden}"
            raise AssertionError(msg)


assert_safe_data_dir()


def arm_dir(*, arm: str) -> Path:
    """Return the arm's output root, the `E00677_ROOT` of its chains."""
    return DATA_DIR / "arms" / arm


def chain_work(*, arm: str, refit: str) -> Path:
    """Return the arm's chain folder at a refit (stage-1 and stage-2 weights, standardiser)."""
    return arm_dir(arm=arm) / "chains" / "5" / refit / "work"


def fit_path(*, arm: str, refit: str, seed: int) -> Path:
    """Return the native forecast file one chain writes for an arm, refit, and seed."""
    return (
        arm_dir(arm=arm)
        / "arms"
        / "k1_5w_sp1"
        / "work"
        / "fits"
        / "P5"
        / f"{refit}_d0_s{seed}.parquet"
    )


def stored_fit_path(*, refit: str, seed: int) -> Path:
    """Return experiment 704's stored arm-B forecast file (read only)."""
    return (
        E704_ARM_DIR / "arms" / "k1_5w_sp1" / "work" / "fits" / "P5" / f"{refit}_d0_s{seed}.parquet"
    )


def stored_stage1_path(*, refit: str, seed: int) -> Path:
    """Return experiment 704's stored stage-1 weights of arm B (read only)."""
    return E704_ARM_DIR / "chains" / "5" / refit / "work" / "pretrained_P2" / f"{refit}_s{seed}.pt"


def history_path(*, arm: str, stage: str, refit: str, seed: int) -> Path:
    """Return the per-epoch history file of one training run."""
    return arm_dir(arm=arm) / "history" / stage / f"{refit}_s{seed}.json"


def refits_of(*, arm: str, include_held_out: bool = True) -> tuple[str, ...]:
    """Return the refits at which an arm is fitted."""
    if arm == "PF":
        return PF_REFITS
    return (*HELD_IN, HELD_OUT) if include_held_out else HELD_IN


def seeds_of(*, arm: str, refit: str) -> tuple[int, ...]:
    """Return the seeds an arm is fitted with at a refit."""
    if arm == "PF":
        return PF_SEEDS
    return HELD_OUT_SEEDS if refit == HELD_OUT else HELD_IN_SEEDS


def read_gate() -> dict | None:
    """Return `gate.json`, or None if it does not exist."""
    return json.loads(GATE_PATH.read_text()) if GATE_PATH.exists() else None


def control_fit_path(*, refit: str, seed: int) -> Path:
    """Return the file that arm C's forecast of a held-in refit and seed is read from.

    Seeds 0 to 2 at the held-in refits are experiment 704's stored files when the replay gate
    passed, and this experiment's own refits otherwise.
    """
    gate = read_gate()
    if (
        gate is not None
        and gate.get("passed")
        and gate.get("use_stored")
        and refit in HELD_IN
        and seed in STORED_SEEDS
    ):
        return stored_fit_path(refit=refit, seed=seed)
    return fit_path(arm="C", refit=refit, seed=seed)


def forecast_path(*, arm: str, refit: str, seed: int) -> Path:
    """Return where the scorer reads an arm's native forecast from."""
    if arm == "C":
        return control_fit_path(refit=refit, seed=seed)
    return fit_path(arm=arm, refit=refit, seed=seed)


def stamp(moment: float) -> str:
    """Return a Unix time as an ISO 8601 UTC stamp to the second."""
    return datetime.fromtimestamp(moment, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_time_log(*, line: str) -> None:
    """Append one line to the time log under an exclusive lock, writing the header if new."""
    TIME_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TIME_LOG.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        if not handle.read(1):
            handle.write(TIME_LOG_HEADER + "\n")
        handle.write(line + "\n")
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_UN)


def gpu_seconds_logged() -> float:
    """Return the sum of the `seconds` of the time log's `GPU` lines (one per chain step)."""
    if not TIME_LOG.exists():
        return 0.0
    total = 0.0
    for line in TIME_LOG.read_text().splitlines()[1:]:
        fields = line.split(",")
        if len(fields) >= 5 and fields[1] == "GPU" and fields[4]:
            total += float(fields[4])
    return total


def record_failure(*, label: str, error: BaseException) -> None:
    """Write the exception message and traceback of a failed script run to `failures/`."""
    FAILURE_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "script": Path(sys.argv[0]).name,
        "label": label,
        "time_utc": stamp(time.time()),
        "argv": sys.argv,
        "exception": f"{type(error).__name__}: {error}",
        "traceback": traceback.format_exception(error),
    }
    path = FAILURE_DIR / f"{label}_{os.getpid()}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"failure recorded in {path}", file=sys.stderr, flush=True)


def require_marker(*, phase: str) -> None:
    """Exit with `EXIT_NO_MARKER` unless the phase's review marker exists."""
    if not (MARKER_DIR / f"{phase}.ok").exists():
        print(f"no review marker {MARKER_DIR / f'{phase}.ok'}", file=sys.stderr, flush=True)
        sys.exit(EXIT_NO_MARKER)


def require_gate() -> dict:
    """Return a passing `gate.json` made with the current code, or exit with `EXIT_NO_GATE`."""
    gate = read_gate()
    if gate is None or not gate.get("passed") or gate.get("code_sha256") != code_sha256():
        print(
            f"{GATE_PATH} is missing, failed, or made with other code", file=sys.stderr, flush=True
        )
        sys.exit(EXIT_NO_GATE)
    return gate


def check_imports(*, attributes: tuple[tuple[str, str], ...]) -> None:
    """Raise unless every `(module, attribute)` pair exists."""
    import importlib

    missing = []
    for module_name, attribute in attributes:
        module = importlib.import_module(module_name)
        if not hasattr(module, attribute):
            missing.append(f"{module_name}.{attribute}")
    if missing:
        msg = f"imported attributes missing: {missing}"
        raise AssertionError(msg)
    print(f"all {len(attributes)} imported attributes exist", flush=True)
