"""Experiment 763: constants, paths, review markers, and the phase time log (CPU only).

Experiment 763 tells experiment 751's arm R3L network (the lag-enabled mixture-density network of
experiment 740 with stage 2 on the long ENS window, called RL here) the solar capacity behind each
of the two grid supply points. Arm Ca reads PV_Live's latest-revision `capacity_mwp`, so every
number for Ca is an optimistic bound. Arm Ta replaces the capacity with a straight line in time
that has Ca's start and end capacity. Arm Ca0 is Ca's code with the capacity weights pinned to
zero, which must reproduce RL.

Phase A runs Ca0, Ca, and Ta on experiment 750's stored stage 1 networks, 12 folds, and scores the
8 development months 2025-11 to 2026-06.

Phase B (selected by `E763_PHASE=B`, which `gpu.sh` sets) runs the arms Ca, Ta, Cb, and Tb on 25
folds (2024-11 to 2026-11) and seeds 0 to 9, on experiment 760's stage 1 networks and extended
inputs, with the known-answer gates Ca0 and Cb0, and scores the 20 development months 2024-11 to
2026-06. Its control RL is experiment 760's arm RL. The 5 folds 2026-07 to 2026-11 are fitted and
never scored until `scores/verdict.json` is committed and `reviews/sealed_marker.json` names that
commit (`e00763_sealed.py`). Phase B keeps its arms, tables, and scores under `<root>/phase_b/`, so
phase A's outputs stay as they are.

**How phase B obtains experiment 760's code.** Experiment 760's code is not merged, and a script of
this folder may import only merged code. Phase B therefore reads experiment 760's data in place
(its inputs, its arm R stage 1 networks and B1 scales, its arm RL forecasts, all read only) and
holds a COPY of the minimal code it needs in `e00763_ext760.py` and `e00763_sealed.py`. Each copy
names, in its header, the commit of the branch `origin/e11-gsp-extended-folds` that it was copied
from (`E760_COMMIT`) and lists what was changed. The copied code is hashed by the review markers
like every other script of this folder. Nothing here imports a module of experiment 760's folder.

Every script of this folder runs with `PYTHONPATH` holding the experiment folders
(`source ml-experiments/00524*/env.sh`). `E763_ROOT` (default: this experiment's data folder) is
the folder that holds the arm folders, `inputs/`, `scores/`, and `logs/`; a smoke run sets it to a
scratch folder under the repository's `.claude/scratch`. Review markers are the files
`<763 data>/reviews/<name>.ok`; a marker holds JSON with a `scripts` mapping to SHA-256 hashes
(this folder's scripts by file name, and the scripts of the experiment folders it runs in place and
of `src/studies` by relative path), which is compared with the files as they are now. A marker with
no `scripts` mapping is refused.

Usage: `python e00763_common.py hashes` prints a marker body; `python e00763_common.py require
MARKER [SCRIPT]` exits 5 if the marker is missing or stale; `python e00763_common.py hours`
prints the summed GPU-process-hours of the time log; `python e00763_common.py stop` exits 77 if
that sum passes the stop line.
"""

import hashlib
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

from studies.sources import ML_EXPERIMENTS_DATA_DIR, STUDIES_DATA_DIR

ArmType = Literal["Ca0", "Cb0", "Ca", "Ta", "Cb", "Tb"]
MarkerType = Literal[
    "plan_review", "code_review", "smoke_review", "second_review", "results_review"
]
PhaseType = Literal["A", "B"]

NAME: Final[str] = "00763-gsp-capacity-awareness-cheat-arms"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
ROOT_ENV: Final[str] = "E763_ROOT"
SMOKE_ENV: Final[str] = "E763_SMOKE"
PHASE_ENV: Final[str] = "E763_PHASE"
"""`B` selects phase B; anything else (or unset) is phase A."""
PHASE_B_DIRNAME: Final[str] = "phase_b"
"""The folder of `top_root()` that holds phase B's arms, tables, and scores."""

PHASE_A_ARMS: Final[tuple[ArmType, ...]] = ("Ca0", "Ca", "Ta")
"""The arms phase A fits. Ca0 is the known-answer gate; Ca and Ta are the counted pair of Q1."""
PHASE_B_ARMS: Final[tuple[ArmType, ...]] = ("Ca0", "Cb0", "Ca", "Ta", "Cb", "Tb")
"""Phase B's arms: the known-answer gates Ca0 and Cb0, the pair Ca and Ta of Q1, and the pair Cb
and Tb of Q2."""
ARMS: Final[tuple[ArmType, ...]] = PHASE_B_ARMS
GATE_ARM_OF: Final[dict[str, str]] = {"Ca": "Ca0", "Ta": "Ca0", "Cb": "Cb0", "Tb": "Cb0"}
"""The arm whose known-answer gate must have passed before an arm fits."""
CAP_MODE_OF_ARM: Final[dict[str, str]] = {
    "Ca0": "zero", "Ca": "input", "Ta": "input", "Cb0": "solar_zero", "Cb": "solar", "Tb": "solar",
}  # fmt: skip
"""The mode of `CapacityLagMdn` for each arm."""
Z_KIND_OF_ARM: Final[dict[str, str]] = {
    "Ca0": "capacity", "Ca": "capacity", "Ta": "line",
    "Cb0": "capacity", "Cb": "capacity", "Tb": "line",
}  # fmt: skip
"""Which source an arm's dedicated column takes: PV_Live's capacity, or its time-line placebo. Arms
Ca0, Ca, and Ta standardise it per series; arms Cb0, Cb, and Tb carry the raw ratio `r`."""
RAW_RATIO_ARMS: Final[frozenset[str]] = frozenset({"Cb0", "Cb", "Tb"})
"""Arms whose dedicated column is the raw capacity ratio `r`, with no per-series standardiser."""
CONTROL: Final[str] = "RL"
"""The control's model name in the score tables: experiment 751's stored arm R3L in phase A,
experiment 760's arm RL in phase B."""
CAP_NAMES: Final[tuple[str, ...]] = ("cap_weather", "cap_datetime", "cap_mixer")
"""The names of the three top-level capacity vectors of `CapacityLagMdn`."""
SOLAR_H_PREFIX: Final[str] = "solar_h."
"""The parameter-name prefix of arm Cb's solar branch `h` (its output layer is `solar_h.<last>`)."""
READOUT_VARIANTS: Final[tuple[str, ...]] = ("cut", "plus20")
"""Free readouts on Ca's networks: the capacity held at the cut-off, and the capacity times 1.2."""
CUT_MODEL: Final[str] = "Ca-cut"
PLUS20_FACTOR: Final[float] = 1.2

TAG: Final[str] = "K_LG35_B1"
"""Experiment 740's network tag, asserted equal to `e00740_common.TAG` when the closure loads."""
GROUP: Final[str] = "gsp"
SERIES: Final[tuple[int, ...]] = (28, 27)
"""The two series, in the order of the network primaries 0 and 1 (D1 then D6)."""
PRIMARY_SERIES: Final[tuple[int, int]] = (28, 27)
PVLIVE_GSP_OF_SERIES: Final[dict[int, int]] = {28: 24, 27: 298}
"""PV_Live's grid supply point of each series (24 is BICF_1, 298 is WALP_B)."""
EFFECTIVE_CAPACITY_MW: Final[dict[int, float]] = {28: 170.949, 27: 384.262}
PVLIVE_CAPACITY_COLUMN: Final[str] = "capacity_mwp"
PVLIVE_PATH: Final[Path] = (
    STUDIES_DATA_DIR / "downloads" / "market" / "pv_live_gsp" / "pv_live_gsp.parquet"
)
"""PV_Live's half-hourly estimate per grid supply point; `time` labels the start of the half-hour,
and only the latest revision of each half-hour is stored."""

MONTHS: Final[tuple[str, ...]] = (
    "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
    "2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10",
)  # fmt: skip
"""The 12 folds of phase A (experiment 740's months). Folds 2026-07 to 2026-10 are fitted but
never scored."""
DEVELOPMENT_MONTHS: Final[tuple[str, ...]] = MONTHS[:8]
"""The 8 origin-month blocks of the interim scoring, 2025-11 to 2026-06."""


def _months(*, first: str, count: int) -> tuple[str, ...]:
    """Return `count` consecutive `YYYY-MM` months from `first`."""
    year, month = (int(part) for part in first.split("-"))
    return tuple(
        f"{year + (month - 1 + i) // 12}-{(month - 1 + i) % 12 + 1:02d}" for i in range(count)
    )


MONTHS_B: Final[tuple[str, ...]] = _months(first="2024-11", count=25)
"""The 25 folds of phase B, 2024-11 to 2026-11, named by the month of their cut-off (the same
folds as experiment 760's)."""
DEVELOPMENT_MONTHS_B: Final[tuple[str, ...]] = MONTHS_B[:20]
"""The 20 origin-month blocks of phase B's development scoring, 2024-11 to 2026-06."""
SEALED_MONTHS_B: Final[tuple[str, ...]] = MONTHS_B[20:]
"""The 5 sealed folds, 2026-07 to 2026-11: fitted, scored once after the verdict is committed."""
SEALED_VALID_END: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
"""Sealed rows have a valid time before this instant."""
TIMING_EARLY_B: Final[tuple[str, ...]] = ("2024-11", "2024-12", "2025-01")
TIMING_LATE_B: Final[tuple[str, ...]] = ("2025-02", "2025-03", "2025-04", "2025-05", "2025-06")
"""The timing slices around the capacity step of 2025-01-30: folds before it, and folds after."""
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
FIRST_SEEDS: Final[tuple[int, ...]] = (0, 1)
REST_SEEDS: Final[tuple[int, ...]] = tuple(range(2, 10))
KNOWN_ANSWER_MONTHS: Final[tuple[str, ...]] = ("2026-05", "2026-06")
KNOWN_ANSWER_SEEDS: Final[tuple[int, ...]] = (0, 1)
HIDDEN_MONTH: Final[str] = "2025-11"
HIDDEN_MONTH_B: Final[str] = "2024-11"
"""Phase B's hidden-power gate fold (Ca and Cb at seed 0)."""
HIDDEN_SEED: Final[int] = 0
SMOKE_MONTH: Final[str] = "2026-03"
SCORER_SMOKE_SEEDS: Final[tuple[int, ...]] = (0,)
"""The seeds a smoke run reads out on test rows and scores."""
GATE_TOLERANCE: Final[float] = 1e-3
GATE_EXPECTED: Final[float] = 1e-5
CAP_NORM_STOP: Final[float] = 1e-6
"""The bug stop, pre-registered: the norm of ANY of the three capacity vectors (`CAP_NAMES`) of Ca
or Ta is below this after stage 2 (or after fine-tuning) at ANY fold and seed. A norm that small
means no gradient reached the vector. The stop applies to each vector separately; it does not wait
for all three to be small."""

ROW_SET_ID_A: Final[str] = "gsp_development_2025_11_to_2026_06_daily_12utc_interim"
ROW_SET_ID_B: Final[str] = "gsp_development_2024_11_to_2026_06_daily_12utc"
SELECTION_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""No scored valid time is on or after this instant; the sealed block is scored once, in phase B."""
LAST_SCORED_FOLD: Final[str] = "2026-06"
PRIMARY_MAX_DAYS: Final[float] = 5.0
"""Counted leads: above 0 and up to 120 hours from the 12:00 UTC origin."""
Z_FAMILY: Final[float] = 2.2414
"""The two-sided 97.5% normal quantile (Bonferroni over 2 counted contrasts)."""
PAIRS_NEEDED: Final[int] = 7
IMPROVEMENT_POINTS: Final[float] = -0.05
"""A cheat arm shows an improvement if its gap to RL has a point estimate at or below this."""
RESAMPLES: Final[int] = 20_000
TOP_DECILE: Final[float] = 0.9
TWCRPS_TRAIN_START: Final[datetime] = datetime(2024, 11, 1, tzinfo=UTC)
TWCRPS_TRAIN_END: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)
"""The twCRPS thresholds of a series are quantiles of its readings in the 12 months from
`TWCRPS_TRAIN_START` up to this instant. The thresholds only define the twCRPS weighting at
scoring time; no fit reads them. In phase A every fold's cut-off is at or after this instant. In
phase B the folds 2024-11 to 2025-10 have cut-offs inside the window, so their thresholds use
readings after the cut-off; the same fixed thresholds apply to every model, so contrasts stay
paired, and the page says so."""
LOWER_DECILE: Final[float] = 0.1
"""The quantile of the lower-tail twCRPS threshold (reported, not counted)."""
RETIREMENT_RATIO: Final[float] = 0.5
"""The stratum retirement rule: the OUTCOME stratum is retired if, for a forecast stratum, the
absolute median error in the forecast stratum is under this share of the absolute median error in
the outcome stratum. The error is the median over rows of the signed error of the median forecast
(points of capacity); the rule is applied to RL once per series and forecast stratum."""
HEADLINE_TOLERANCE: Final[float] = 1e-6
"""RL's CRPS must equal experiment 751's headline value to this many points of capacity."""
CSI_MIN_GHI: Final[float] = 200.0
"""The clear-sky index is formed only where the clear-sky short-wave is at least this (W/m2)."""

WINDOW_START: Final[datetime] = datetime(2021, 10, 1, tzinfo=UTC)
"""The first valid time of RL's stage 2 window, the start `W0` of Ta's line."""
CUTOFF_AGE: Final[timedelta] = timedelta(hours=3.5)
ORIGIN_HOUR_UTC: Final[int] = 9
"""The network's native origin on each day, 09:00 UTC."""
GRID_START_US: Final[int] = int(datetime(2019, 9, 1, tzinfo=UTC).timestamp() * 1_000_000)
"""The first valid time of experiment 607's half-hour grid, which `origin_idx` counts from."""
STEP_US: Final[int] = 1_800_000_000
HALF_HOUR: Final[timedelta] = timedelta(minutes=30)
PVLIVE_LAST_TIME: Final[datetime] = datetime(2026, 10, 14, 23, 30, tzinfo=UTC)
"""The start of PV_Live's last stored half-hour; later origins hold its value and are flagged."""
READINGS_END: Final[datetime] = datetime(2026, 11, 6, 14, 0, tzinfo=UTC)

# Exit codes shared with the launcher and experiments 740, 751, and 755.
FAILED_EXIT: Final[int] = 3
GATE_FAILED_EXIT: Final[int] = 4
MISSING_MARKER_EXIT: Final[int] = 5
CONTROL_MISSING_EXIT: Final[int] = 6
"""Experiment 751's inputs or experiment 750's stored networks are missing."""
GPU_BUSY_EXIT: Final[int] = 75
GPU_MEMORY_EXIT: Final[int] = 76
GPU_HOURS_STOP_EXIT: Final[int] = 77
NAN_LOSS_EXIT: Final[int] = 78
GPU_HOURS_NOTE: Final[float] = 3.9
"""The chain prints a warning at this many GPU-process-hours (the unconditional estimate)."""
GPU_HOURS_STOP: Final[float] = 9.0
"""The chain stops at this many GPU-process-hours and asks the manager."""

MARKERS: Final[tuple[MarkerType, ...]] = (
    "plan_review", "code_review", "smoke_review", "second_review", "results_review",
)  # fmt: skip
STAGE_MARKERS: Final[dict[str, tuple[MarkerType, ...]]] = {
    "capacity-tables": ("code_review",),
    "prepare": ("code_review",),
    "testrows": ("code_review",),
    "cap-origin-test": ("smoke_review",),
    "known-answer": ("smoke_review",),
    "step2": ("smoke_review",),
    "fit": ("smoke_review",),
    "assemble": ("smoke_review",),
    "readout": ("smoke_review",),
    "readout-variants": ("smoke_review",),
    "origin-test": ("smoke_review",),
    "hidden-compare": ("smoke_review",),
    "weights-log": ("smoke_review",),
    "score": ("smoke_review",),
    "import-check": ("code_review",),
    "testrows-link": ("code_review",),
    "verdict": ("smoke_review",),
    "sealed": ("second_review",),
}
"""The review marker each command of a real run needs. A smoke run needs only `code_review`."""

E750_NAME: Final[str] = "00750-gsp-lag-network-ten-seeds"
E751_NAME: Final[str] = "00751-gsp-ens-only-against-era5-cams-pretraining"
E751_DATA: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E751_NAME
CONTROL_SEED_PREDS13: Final[Path] = E751_DATA / "arm_R3L" / "work" / GROUP / "seed_preds13" / TAG
"""Experiment 751's stored arm R3L forecasts at 13 levels, seeds 0 to 9: the control RL."""

E760_NAME: Final[str] = "00760-gsp-extended-folds-arm-r-family"
E760_DATA: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E760_NAME
E760_COMMIT: Final[str] = "44a618acc8ef7166c29d829a5277dd6615f0d67f"
"""The commit of the branch `origin/e11-gsp-extended-folds` that `e00763_ext760.py` and
`e00763_sealed.py` were copied from (`git rev-parse HEAD` of the branch's worktree on 2026-12-05).
A test compares it with the header of both copies."""
E760_INPUTS: Final[Path] = E760_DATA / "inputs"
"""Experiment 760's extended inputs (observed power, flags, ENS summaries to 2026-12, raw and test
matrices, trailing tables), read in place."""
E760_ARM_R: Final[Path] = E760_DATA / "arm_R"
E760_ARM_R_WORK: Final[Path] = E760_ARM_R / "work" / GROUP
"""Experiment 760's arm R: its stage 1 networks `pretrained_<tag>/<fold>_s<seed>.pt`, its B1 scales
`stats/B1/<fold>.npz`, and the checks files that record each fold's scalers."""
E760_RL_SEED_PREDS13: Final[Path] = E760_DATA / "arm_RL" / "work" / GROUP / "seed_preds13" / TAG
"""Experiment 760's arm RL forecasts at 13 levels, seeds 0 to 9: phase B's control RL."""


class GateError(RuntimeError):
    """A review marker is missing, or records scripts that have changed since the review."""


class NanLossError(RuntimeError):
    """A fit's loss was not finite; the chain stops with `NAN_LOSS_EXIT`."""


class PhaseBError(RuntimeError):
    """An arm of phase B was asked for in a phase A process, or an arm is unknown."""


def hidden_month(*, smoke: bool) -> str:
    """Return the hidden-power gate's fold: `SMOKE_MONTH` in a smoke run, else the phase's fold."""
    if smoke:
        return SMOKE_MONTH
    return HIDDEN_MONTH_B if is_phase_b() else HIDDEN_MONTH


def is_smoke() -> bool:
    """Return whether the phase runs in smoke mode (`E763_SMOKE=1`)."""
    return os.environ.get(SMOKE_ENV) == "1"


def is_phase_b() -> bool:
    """Return whether the process runs phase B (`E763_PHASE=B`)."""
    return os.environ.get(PHASE_ENV) == "B"


def phase() -> PhaseType:
    """Return `B` in a phase B process and `A` otherwise."""
    return "B" if is_phase_b() else "A"


def phase_months() -> tuple[str, ...]:
    """Return the folds of the running phase: 12 in phase A, 25 in phase B."""
    return MONTHS_B if is_phase_b() else MONTHS


def development_months() -> tuple[str, ...]:
    """Return the development folds of the running phase: 8 in phase A, 20 in phase B."""
    return DEVELOPMENT_MONTHS_B if is_phase_b() else DEVELOPMENT_MONTHS


def phase_arms() -> tuple[ArmType, ...]:
    """Return the arms of the running phase."""
    return PHASE_B_ARMS if is_phase_b() else PHASE_A_ARMS


def row_set_id() -> str:
    """Return the row-set identifier of the running phase's development scoring."""
    return ROW_SET_ID_B if is_phase_b() else ROW_SET_ID_A


def top_root() -> Path:
    """Return the folder that holds the arms: `E763_ROOT`, or the experiment's data folder.

    Returns:
        The folder that holds the arms.

    Raises:
        GateError: In smoke mode, if `E763_ROOT` is unset or is the experiment's data folder.
    """
    override = os.environ.get(ROOT_ENV)
    root = Path(override).resolve() if override else DATA_DIR
    if is_smoke() and (override is None or root == DATA_DIR.resolve()):
        msg = "smoke mode needs E763_ROOT set to a scratch folder, not the experiment's data folder"
        raise GateError(msg)
    return root


def phase_root() -> Path:
    """Return the folder of the running phase: `top_root()`, or its `phase_b` folder in phase B."""
    return top_root() / PHASE_B_DIRNAME if is_phase_b() else top_root()


def arm_dir(*, arm: str) -> Path:
    """Return an arm's root, which is also the arm's `E00740_ROOT`."""
    return phase_root() / arm


def arm_leaf() -> str:
    """Return the sub-folder of an arm's root that is the arm's `E00669_ROOT`.

    Phase A keeps experiment 751's name `arm_R3L`; phase B keeps experiment 760's name `arm_RL`,
    because each phase runs the code and layout of its control.
    """
    return "arm_RL" if is_phase_b() else "arm_R3L"


def run_root(*, arm: str) -> Path:
    """Return the arm's `E00669_ROOT`: the folder that holds `work/gsp`, `inputs`, and `checks`."""
    return arm_dir(arm=arm) / arm_leaf()


def work_dir(*, arm: str) -> Path:
    """Return an arm's `work/gsp` folder."""
    return run_root(arm=arm) / "work" / GROUP


def control_seed_preds13() -> Path:
    """Return the folder of the control RL's forecasts: experiment 760's arm RL in phase B."""
    return E760_RL_SEED_PREDS13 if is_phase_b() else CONTROL_SEED_PREDS13


def seed_dir(*, arm: str, suffix: str = "") -> Path:
    """Return the folder of an arm's forecasts at 13 levels (one Parquet file per month and seed).

    Args:
        arm: The arm.
        suffix: The readout variant's suffix, such as `_cut`, or `_val` for validation rows.

    Returns:
        The folder.
    """
    return work_dir(arm=arm) / f"seed_preds13{suffix}" / TAG


def model_dir(*, model: str) -> Path:
    """Return the folder of a score-table model: the control RL, Ca-cut, or an arm's forecasts."""
    if model == CONTROL:
        return control_seed_preds13()
    if model == CUT_MODEL:
        return seed_dir(arm="Ca", suffix="_cut")
    return seed_dir(arm=model)


def inputs_dir() -> Path:
    """Return the folder of the shared inputs (the capacity tables) of the running phase."""
    return phase_root() / "inputs"


def capacity_dir() -> Path:
    """Return the folder of the capacity tables written by `e00763_capacity.py`."""
    return inputs_dir() / "capacity"


def scores_dir() -> Path:
    """Return the folder the scorers of the running phase write."""
    return phase_root() / "scores"


def reviews_dir() -> Path:
    """Return the review-marker folder (always the experiment's own, even in a smoke run)."""
    return DATA_DIR / "reviews"


def logs_dir() -> Path:
    """Return the folder of the time log and the failure records."""
    return top_root() / "logs"


def sha256_of(*, path: Path) -> str:
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text_atomic(*, target: Path, text: str) -> None:
    """Write a text file through a temporary file, so a crash leaves no half-written target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(target)


def check_arm(*, arm: str) -> None:
    """Raise unless the arm belongs to the running phase.

    Args:
        arm: The arm named on the command line.

    Raises:
        PhaseBError: If the arm is unknown, or is not one of the running phase's arms (Cb, Tb, and
            Cb0 belong to phase B; phase B's arms run only with `E763_PHASE=B`).
    """
    if arm not in ARMS:
        msg = f"unknown arm {arm!r}"
        raise PhaseBError(msg)
    if arm not in phase_arms():
        msg = f"arm {arm} belongs to phase B; set {PHASE_ENV}=B, which waits for experiment 760"
        raise PhaseBError(msg)


# --- review markers ------------------------------------------------------------------------------


CLOSURE_FOLDERS: Final[tuple[str, ...]] = (
    "00011", "00087", "00377", "00381", "00391", "00397", "00400", "00402", "00410", "00418",
    "00422", "00428", "00437", "00448", "00510", "00511", "00513", "00515", "00545", "00558",
    "00559", "00560", "00562", "00565", "00568", "00569", "00572", "00574", "00591", "00611",
    "00633", "00669", "00740", "00751", "00753",
)  # fmt: skip
"""The experiment folders whose scripts this experiment runs in place, as the guard test finds them
by importing the entry modules; a marker hashes them, and `00524*/env.sh`, too."""


def closure_files() -> list[Path]:
    """Return the scripts outside this folder that a run executes, in a fixed order.

    The files are the non-test `*.py` and `*.sh` of the experiment folders in `CLOSURE_FOLDERS`, and
    the `env.sh` of experiment 524, and every `*.py` of `src/studies`.

    Returns:
        The files, sorted by path.

    Raises:
        GateError: If a folder of `CLOSURE_FOLDERS` is missing.
    """
    files: list[Path] = []
    for prefix in CLOSURE_FOLDERS:
        folders = sorted(CODE_DIR.parent.glob(f"{prefix}-*"))
        if not folders:
            msg = f"the closure folder {prefix}-* is missing next to {CODE_DIR.name}"
            raise GateError(msg)
        for folder in folders:
            files.extend(
                p
                for p in [*folder.glob("*.py"), *folder.glob("*.sh")]
                if not p.name.startswith("test_")
            )
    env_files = sorted(CODE_DIR.parent.glob("00524-*/env.sh"))
    if not env_files:
        msg = f"the file 00524-*/env.sh is missing next to {CODE_DIR.name}"
        raise GateError(msg)
    files.extend(env_files)
    files.extend((CODE_DIR.parents[1] / "src" / "studies").rglob("*.py"))
    return sorted(files)


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts and of the closure scripts.

    Returns:
        The hashes. A script of this folder is keyed by its file name; a closure script by its path
        relative to the parent of this folder (`src/studies/...` for a module of `src/studies`).
    """
    files = sorted([*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")])
    hashes = {p.name: sha256_of(path=p) for p in files}
    for path in closure_files():
        if "__pycache__" in path.parts:
            continue
        base = CODE_DIR.parent if path.is_relative_to(CODE_DIR.parent) else CODE_DIR.parents[1]
        hashes[str(path.relative_to(base))] = sha256_of(path=path)
    return hashes


def marker_body(*, marker: str) -> dict:
    """Return a marker's JSON body, or an empty mapping if the file holds none.

    Args:
        marker: The review marker whose file is read.

    Returns:
        The marker's JSON body, or an empty mapping.

    Raises:
        GateError: If the marker file is missing.
    """
    path = reviews_dir() / f"{marker}.ok"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise GateError(msg)
    text = path.read_text().strip()
    if not text:
        return {}
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return body if isinstance(body, dict) else {}


def require_marker(*, marker: str, script: str | None = None) -> dict:
    """Refuse to continue unless the marker exists and records this folder's scripts as they are.

    Args:
        marker: The review whose marker is required.
        script: The asking script's file name; when the marker records hashes, the script must be
            among them.

    Returns:
        The marker's JSON body.

    Raises:
        GateError: If the marker is missing, holds no `scripts` mapping, or a recorded hash differs
            from the hash now, or the asking script is not recorded.
    """
    body = marker_body(marker=marker)
    recorded = body.get("scripts")
    if not isinstance(recorded, dict) or not recorded:
        msg = (
            f"review marker {marker} records no scripts; write it with "
            "`e00763_common.py hashes` after the review"
        )
        raise GateError(msg)
    now = script_hashes()
    changed = sorted(n for n in recorded if recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the {marker} review: {changed}; re-check the diff first"
        raise GateError(msg)
    if script is not None and script not in recorded:
        msg = f"{script} is not among the scripts the {marker} review recorded"
        raise GateError(msg)
    return body


def markers_needed(*, command: str, smoke: bool) -> tuple[MarkerType, ...]:
    """Return the markers a command needs: `code_review` for a smoke run, else its stage's.

    Args:
        command: The command, a key of `STAGE_MARKERS`.
        smoke: Whether the run is a smoke run.

    Returns:
        The markers that must exist before the command runs.

    Raises:
        KeyError: If the command has no stage in `STAGE_MARKERS`.
    """
    if command not in STAGE_MARKERS:
        msg = f"command {command!r} has no review stage"
        raise KeyError(msg)
    return ("code_review",) if smoke else STAGE_MARKERS[command]


def gate_command(*, command: str, smoke: bool, script: str) -> None:
    """Refuse to run a command unless the review marker of its stage exists.

    Args:
        command: The command about to run.
        smoke: Whether the run is a smoke run.
        script: The running script's file name, for the marker's hash list.
    """
    for marker in markers_needed(command=command, smoke=smoke):
        require_marker(marker=marker, script=script)
        print(f"review marker {marker} found", flush=True)


# --- the time log --------------------------------------------------------------------------------


def phase_label() -> str:
    """Return `A` or `B`, the experiment phase recorded in the time log's ninth column."""
    return phase()


def append_phase_time(
    *,
    arm: str,
    phase: str,
    device: str,
    start: datetime,
    end: datetime,
    code: int,
    folder: Path | None = None,
) -> None:
    """Append one line to `logs/phase_times.tsv`, in the format `gpu.sh` writes (used by tests).

    The columns are the arm, the phase, the device (`cpu` or `gpu`), the start and end (UTC), the
    exit code, the start and end in seconds since the epoch, and the experiment phase (`A` or
    `B`, read from `E763_PHASE`).

    Args:
        arm: The arm of the phase.
        phase: A short name for the phase.
        device: `cpu` or `gpu`.
        start: When the phase started.
        end: When the phase ended.
        code: The phase's exit code.
        folder: The log folder (default `logs_dir()`).
    """
    target = (folder or logs_dir()) / "phase_times.tsv"
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    line = "\t".join(
        [
            arm, phase, device, start.astimezone(UTC).strftime(fmt),
            end.astimezone(UTC).strftime(fmt), str(code),
            str(int(start.timestamp())), str(int(end.timestamp())), phase_label(),
        ]
    )  # fmt: skip
    with target.open("a") as handle:
        handle.write(line + "\n")


def phase_seconds(*, log: Path | None = None) -> dict[str, int]:
    """Return the summed seconds of the time log per device (`cpu` and `gpu`).

    Args:
        log: The time log (default `logs_dir() / "phase_times.tsv"`).

    Returns:
        The seconds per device; both are zero if the log does not exist.
    """
    path = log or (logs_dir() / "phase_times.tsv")
    totals = {"cpu": 0, "gpu": 0}
    if not path.exists():
        return totals
    for line in path.read_text().splitlines():
        fields = line.split("\t")
        if len(fields) >= 8 and fields[2] in totals:
            totals[fields[2]] += int(fields[7]) - int(fields[6])
    return totals


def gpu_hours(*, log: Path | None = None) -> float:
    """Return the summed GPU-process-hours of the time log (zero if the log does not exist)."""
    return phase_seconds(log=log)["gpu"] / 3600


def stop_line_passed(*, hours: float, stop: float = GPU_HOURS_STOP) -> bool:
    """Return whether the summed GPU-process-hours are past the stop line."""
    return hours > stop


def main() -> None:
    """Print a marker body, check a marker, print the GPU-process-hours, or test the stop line."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) in {3, 4}:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3] if len(sys.argv) == 4 else None)
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
    elif command == "hours":
        print(f"{gpu_hours():.3f}")
    elif command == "stop":
        sys.exit(GPU_HOURS_STOP_EXIT if stop_line_passed(hours=gpu_hours()) else 0)
    else:
        print(
            "usage: e00763_common.py hashes | require MARKER [SCRIPT] | hours | stop",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
