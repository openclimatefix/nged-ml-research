# ruff: noqa: E501
"""Experiment 766: constants, paths, dependency pins, review gates, exit codes, and look-ahead rules.

Experiment 766 refits only the last training stage (stage 3) of two production demand networks every
7 days instead of once a month, and compares the weekly arm with the stored monthly control. The
two networks are arm R of experiment 760 (the grid supply point network at series 28 and 27) and
Primary substation neural net v1 (experiment 754's arm C and experiment 759's arm P0).

This module imports no `torch`, no experiment 669 closure module, and nothing from experiments 754,
759, or 760, so the tests can import it on its own.

Usage: `python e00766_common.py hashes` prints the review-marker body; `require MARKER SCRIPT`
exits 5 if the marker is missing or stale and 7 if a dependency differs from its pin; `exit-record
PHASE ARM CODE` writes a failure record for a signal exit; `gpu-hours LOG` prints the GPU total;
`months SET` and `refits SET` print a named fold set; `pythonpath` prints the module search path.

Exit codes of every script and of the launcher:

- 0 done;
- 3 the phase failed (a failure record with the message and the traceback is under `logs/`);
- 4 a gate failed (a reproduction, hidden-power, look-ahead, or data gate, or the GPU-hours stop);
- 5 a review marker is missing or stale;
- 6 the inputs, or a stored control file, are missing;
- 7 experiment 759's or 760's code differs from the commit this experiment pins;
- 75 the launcher found no GPU reading (the GPU-busy family of codes, never set by a script);
- 76 the launcher found less than `GPU_FREE_MIB` of free GPU memory.
"""

import hashlib
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

from studies.sources import ML_EXPERIMENTS_DATA_DIR

MarkerType = Literal[
    "code_review", "smoke_review", "gate_review", "primary_review", "fixed_code_review",
    "results_review",
]  # fmt: skip
MARKER_CHAIN: Final[tuple[str, ...]] = (
    "code_review", "smoke_review", "gate_review", "primary_review", "fixed_code_review",
    "results_review",
)  # fmt: skip
"""The review markers in the order they are written; a phase accepts its marker or any later one."""
ArmType = Literal["W", "P"]

NAME: Final[str] = "00766-weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder; every real run writes under it and nowhere else."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
RESULT_MD: Final[str] = f"docs/ml-experiments/{NAME}/result.md"
PYTHONPATH_FILE: Final[Path] = CODE_DIR / "e00766_pythonpath.txt"

# --- dependencies: unmerged code that this experiment imports read-only -------------------------

E760_NUMBER: Final[str] = "00760"
E759_NUMBER: Final[str] = "00759"
E760_NAME: Final[str] = "00760-gsp-extended-folds-arm-r-family"
E759_NAME: Final[str] = "00759-primary-level-following-persistent-steps-part-1"
E754_NAME: Final[str] = "00754-primary-demand-seed-spread-training-settings"
E760_SHA: Final[str] = "2e44b764fbe0df7b6a4e79404de462c10b64de59"
"""Experiment 760's code commit (branch `e11-gsp-extended-folds`)."""
E759_SHA: Final[str] = "26fceafe0670260f26aefdf312116ecb3b2f9e88"
"""Experiment 759's code commit (branch `experiment-759-primary-level-following`)."""
E759_FILES: Final[tuple[str, ...]] = (
    "e00759_k1.py", "e00759_train.py", "e00759_common.py", "e00759_level.py", "e00759_bankp.py",
)  # fmt: skip
"""The files of experiment 759 that this experiment runs or imports; the pin covers only these."""
E760_FILES: Final[tuple[str, ...]] = ("e00760_fit.py", "e00760_common.py")
"""The files of experiment 760 that this experiment imports; the pin covers only these."""
E760_WORKTREE: Final[Path] = REPO_DIR.parent / "e766-pin-760"
E759_WORKTREE: Final[Path] = REPO_DIR.parent / "e766-pin-759"
E760_FOLDER: Final[Path] = E760_WORKTREE / "ml-experiments" / E760_NAME
E759_FOLDER: Final[Path] = E759_WORKTREE / "ml-experiments" / E759_NAME
"""The two folders are put on `PYTHONPATH` by `pythonpath_entries`; nothing here writes to them."""
E760_DATA: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E760_NAME
E759_DATA: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E759_NAME
E754_DATA: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E754_NAME
READ_ONLY_DATA: Final[tuple[Path, ...]] = (E760_DATA, E759_DATA, E754_DATA)
"""Data folders of earlier experiments: the code reads them and must never write below them."""
E760_CONTROL_WORK: Final[Path] = E760_DATA / "arm_R" / "work" / "gsp"
"""Experiment 760's arm R work folder: stored stage-1, stage-2, and stage-3 states and forecasts."""
ENS_SUMMARY_FOLDERS: Final[dict[str, Path]] = {
    "gsp": E760_DATA / "inputs" / "ens_summary_nodes",
    "primary": ML_EXPERIMENTS_DATA_DIR
    / "00607-bakeoff-extend-cached-inputs-to-2026-10-31"
    / "work"
    / "ens_summary",
}
"""The ENS summary files stage 3 reads at the grid supply points and at the Primaries."""
E760_SEALED_MARKER: Final[Path] = E760_DATA / "reviews" / "sealed_marker.json"
"""Present once experiment 760 has scored its own sealed block."""

# --- folds, seeds, refits -----------------------------------------------------------------------


def _months(*, first: str, count: int) -> tuple[str, ...]:
    """Return `count` consecutive month names starting at `first` (`YYYY-MM`)."""
    year, month = (int(part) for part in first.split("-"))
    out = []
    for i in range(count):
        index = (month - 1) + i
        out.append(f"{year + index // 12}-{index % 12 + 1:02d}")
    return tuple(out)


GSP_FOLDS: Final[tuple[str, ...]] = _months(first="2024-11", count=25)
"""Experiment 760's 25 folds, 2024-11 to 2026-11, named by the month of their cut-off."""
GSP_DEV_FOLDS: Final[tuple[str, ...]] = GSP_FOLDS[:20]
GSP_SEALED_FOLDS: Final[tuple[str, ...]] = GSP_FOLDS[20:]
GSP_SEEDS: Final[tuple[int, ...]] = tuple(range(10))
GSP_PLACEBO_SEEDS: Final[tuple[int, ...]] = tuple(range(10))
"""The seeds of the GSP placebo, as scored: seeds 0 to 9, the same as arms M and W."""
GSP_SMOKE_FOLD: Final[str] = "2025-03"
GSP_SMOKE_P_DAY: Final[int] = 7
"""The smoke run fits arm P at this one cut-off day only."""
GSP_SMOKE_SEEDS: Final[tuple[int, ...]] = (0, 9)
GSP_L5_FOLDS: Final[tuple[str, ...]] = ("2024-11", "2026-04")
GSP_L5_SEEDS: Final[tuple[int, ...]] = (0, 9)
L4_GSP_FOLD: Final[str] = "2024-11"
L4_GSP_SEED: Final[int] = 0
L4_DAY: Final[int] = 14
"""The hidden-power gate fits at cut-off day 14 and compares the origins of days 14 to 20."""
GSP_SERIES: Final[tuple[int, int]] = (28, 27)
GSP_TAG: Final[str] = "K_LG35_B1"
GSP_GROUP: Final[str] = "gsp"
PLACEBO_SEED_STRIDE: Final[int] = 1000
"""Arm P trains week `i` with seed plus 1,000 times `i`, on the day-0 rows."""

PRIMARY_NEW_REFITS: Final[tuple[str, ...]] = ("2024-11", "2024-12", "2025-01", "2025-03")
PRIMARY_REUSED_REFITS: Final[tuple[str, ...]] = ("2025-11", "2026-02", "2026-04", "2026-06")
PRIMARY_DEV_REFITS: Final[tuple[str, ...]] = (*PRIMARY_NEW_REFITS, *PRIMARY_REUSED_REFITS)
PRIMARY_SEALED_REFITS: Final[tuple[str, ...]] = ("2026-08",)
PRIMARY_ALL_REFITS: Final[tuple[str, ...]] = (*PRIMARY_DEV_REFITS, *PRIMARY_SEALED_REFITS)
PRIMARY_SEEDS: Final[tuple[int, ...]] = tuple(range(5))
PRIMARY_SMOKE_REFIT: Final[str] = "2026-04"
PRIMARY_L5_REFIT: Final[str] = "2026-04"
PRIMARY_L5_SEEDS: Final[tuple[int, ...]] = (0, 1)
L4_PRIMARY_REFIT: Final[str] = "2025-11"
PRIMARY_SOURCE: Final[dict[str, str]] = {
    **dict.fromkeys(PRIMARY_NEW_REFITS, "759"),
    **dict.fromkeys((*PRIMARY_REUSED_REFITS, *PRIMARY_SEALED_REFITS), "754"),
}
"""Which experiment holds a refit's stored states: 759's arm P0 or 754's arm C."""
PRIMARY_TAG: Final[str] = "P5"
PRIMARY_ARM_NAME: Final[str] = "k1_5w_sp1"
PRIMARY_EMBARGO_DAYS: Final[int] = 7
GSP_EMBARGO_DAYS: Final[int] = 3
SIGNED_MW: Final[tuple[str, ...]] = ("D5", "D9", "D10", "D11", "D14", "D16")
"""The six Primaries metered in signed MW (experiment 754's `SIGNED_MW`)."""

# --- weekly cut-offs ----------------------------------------------------------------------------

WEEKLY_OFFSETS: Final[tuple[int, ...]] = (0, 7, 14, 21, 28)
"""Experiment 511's weekly cadence: days 0, 7, 14, 21, and 28 of the month at 00:00 UTC."""


def month_start(*, month: str) -> datetime:
    """Return 00:00 UTC on the first day of `month` (`YYYY-MM`)."""
    year, mon = (int(part) for part in month.split("-"))
    return datetime(year, mon, 1, tzinfo=UTC)


def month_stop(*, month: str) -> datetime:
    """Return 00:00 UTC on the first day of the month after `month`."""
    year, mon = (int(part) for part in month.split("-"))
    return datetime(year + mon // 12, mon % 12 + 1, 1, tzinfo=UTC)


def weekly_cutoffs(*, month: str) -> list[datetime]:
    """Return the month's weekly cut-offs: days 0, 7, 14, 21, 28 that fall inside the month.

    A 28-day February has 4 cut-offs and every longer month has 5.
    """
    start = month_start(month=month)
    days = (month_stop(month=month) - start).days
    return [start + timedelta(days=d) for d in WEEKLY_OFFSETS if d < days]


def day_of(*, month: str, cut: datetime) -> int:
    """Return the day index of a cut-off in its month (0, 7, 14, 21, or 28)."""
    return (cut - month_start(month=month)).days


def window_bounds(*, month: str) -> list[tuple[datetime, datetime]]:
    """Return each cut-off's scored origin window `[cut_i, cut_{i+1})`; the last ends at the month's end.

    The windows tile the month exactly, so every origin has one forecasting fit.
    """
    cuts = weekly_cutoffs(month=month)
    stops = [*cuts[1:], month_stop(month=month)]
    return list(zip(cuts, stops, strict=True))


def fit_day_of_origin(*, month: str, origin: datetime) -> int:
    """Return the day index of the fit that must forecast `origin`: the latest cut-off at or before it."""
    days = [day_of(month=month, cut=c) for c in weekly_cutoffs(month=month) if c <= origin]
    return max(days)


def placebo_seed(*, seed: int, week: int) -> int:
    """Return arm P's training seed for week index `week` (week 0 is the stored day-0 fit)."""
    return seed + PLACEBO_SEED_STRIDE * week


def control_seed(*, seed: int) -> int:
    """Return the stage-2 file's seed for a training seed (strips the placebo offset)."""
    return seed % PLACEBO_SEED_STRIDE


# --- paths --------------------------------------------------------------------------------------


def experiment_root() -> Path:
    """Return the folder every output goes under: `E766_ROOT`, or the experiment's data folder."""
    override = os.environ.get("E766_ROOT")
    return Path(override).resolve() if override else DATA_DIR


def smoke_root() -> Path:
    """Return the scratch root of every smoke run."""
    return REPO_DIR / ".claude" / "scratch" / "e766_smoke"


def under_data_dir(*, path: Path) -> bool:
    """Return True when `path` lies in the experiment's real data folder."""
    return path.resolve().is_relative_to(DATA_DIR.resolve())


def under_read_only(*, path: Path) -> bool:
    """Return True when `path` lies below another experiment's data folder."""
    resolved = path.resolve()
    return any(resolved.is_relative_to(folder.resolve()) for folder in READ_ONLY_DATA)


def assert_writable(*, path: Path) -> None:
    """Raise unless `path` lies under this run's root and not under an earlier experiment's folder."""
    # Check the path as written: a link made earlier points into an earlier experiment's folder.
    path = Path(os.path.abspath(path))  # noqa: PTH100 - resolve() would follow a link
    if any(path.is_relative_to(Path(os.path.abspath(folder))) for folder in READ_ONLY_DATA):  # noqa: PTH100
        msg = f"{path} lies under an earlier experiment's data folder; that folder is read only"
        raise IsolationError(msg)
    if not path.is_relative_to(experiment_root().resolve()):
        msg = f"{path} lies outside this run's root {experiment_root()}"
        raise IsolationError(msg)


def reviews_dir() -> Path:
    """Return the folder of the review markers (always the real data folder's, even in a smoke run)."""
    return DATA_DIR / "reviews"


def gsp_root(*, arm: ArmType, gate: bool = False) -> Path:
    """Return the GSP closure's `E760_ROOT` for an arm (or the gate runs' own root)."""
    return experiment_root() / "gsp" / ("gate" if gate else f"arm_{arm}")


def gsp_work_dir(*, arm: ArmType = "W", gate: str | None = None) -> Path:
    """Return experiment 669's work folder of a GSP arm run or of one gate run.

    Experiment 760 always runs the closure as its arm `R`, so the closure's root is
    `<E760_ROOT>/arm_R` whatever this experiment's arm is; this function is the one place that
    layout is written down, and the writer, the gates, the scorer, and the figures all call it.
    """
    root = gsp_root(arm="W", gate=True) / gate if gate else gsp_root(arm=arm)
    return root / "arm_R" / "work" / GSP_GROUP


def primary_readout_dir(*, arm: ArmType, refit: str | None = None, gate: str | None = None) -> Path:
    """Return the folder of a Primary run's 13-level read-out files (`<refit>_s<seed>.parquet`).

    The arms' read-outs of every refit share one folder, which the scorer reads; each gate run has
    its own folder per refit, so a gate run needs `refit`.
    """
    base = experiment_root() / "primary"
    if gate:
        if refit is None:
            msg = "a gate run's read-out folder is per refit"
            raise ValueError(msg)
        return base / "gate" / gate / refit / "readout13"
    return base / f"arm_{arm}" / "readout13"


def primary_root(*, arm: ArmType, refit: str, gate: bool = False) -> Path:
    """Return the `E00677_ROOT` of one Primary refit of an arm."""
    base = experiment_root() / "primary" / ("gate" if gate else f"arm_{arm}")
    return base / refit


def pythonpath_entries() -> list[Path]:
    """Return the module search path: this folder, 759's, 760's, then the closure's folders.

    The closure folders are those in `e00766_pythonpath.txt`, resolved in this worktree except the
    two that are unmerged. Every folder of the repository together make a path too long for a child
    process, so only the folders this experiment imports are listed.
    """
    entries = [CODE_DIR, E759_FOLDER, E760_FOLDER]
    names = [n for n in PYTHONPATH_FILE.read_text().split() if n not in {E759_NAME, E760_NAME}]
    entries += [REPO_DIR / "ml-experiments" / n for n in names]
    return entries


# --- errors -------------------------------------------------------------------------------------


class IsolationError(RuntimeError):
    """A path or an import crosses a boundary the plan forbids."""


class GateFailedError(RuntimeError):
    """A gate of the plan failed: reproduction, hidden power, look-ahead, data, or the GPU budget."""


class ControlMissingError(RuntimeError):
    """The inputs, or a stored control file that the weekly arm starts from, are missing."""


class MarkerError(RuntimeError):
    """A review marker is missing or stale."""


class DependencyError(RuntimeError):
    """Experiment 759's or 760's code differs from the commit that this experiment pins."""


FAILED_EXIT: Final[int] = 3
GATE_FAILED_EXIT: Final[int] = 4
MISSING_MARKER_EXIT: Final[int] = 5
CONTROL_MISSING_EXIT: Final[int] = 6
DEPENDENCY_EXIT: Final[int] = 7
GPU_BUSY_EXIT: Final[int] = 75
GPU_LOW_MEMORY_EXIT: Final[int] = 76
GPU_FREE_MIB: Final[int] = 4_000
SIGNAL_EXIT: Final[int] = 128
CHAIN_EXITS: Final[tuple[int, ...]] = (
    FAILED_EXIT, GATE_FAILED_EXIT, MISSING_MARKER_EXIT, CONTROL_MISSING_EXIT, DEPENDENCY_EXIT,
)  # fmt: skip
"""The exit codes a script or the chain can set; none equals a launcher code (75, 76)."""

GPU_STOP_H: Final[float] = 6.0
"""Stop and ask the manager at this many GPU-process-hours (the plan's stop line)."""
GPU_RECHECK_H: Final[float] = 4.5
"""If the re-derived estimate exceeds this, apply the plan's pre-registered cut order."""

# --- statistics constants -----------------------------------------------------------------------

Z_COUNTED: Final[float] = 2.2414
"""The two-sided 97.5% normal quantile: a Bonferroni level over the 2 counted contrasts."""
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261205
T_GSP: Final[float] = 0.05
"""Porting threshold at series 28, in points of effective capacity."""
T_PRIMARY: Final[float] = 0.03
"""Porting threshold pooled over the six signed-MW Primaries, in points of effective capacity."""
REPLICATION_POINT: Final[float] = -0.13
LEAD_HOURS_MAX: Final[float] = 144.0
"""Counted contrasts read lead hours 0 to 144 from the 12:00 UTC contract origin."""
DEV_VALID_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
SEAM_FLAG_FACTOR: Final[float] = 1.5
"""Arm W's weekly seam excess flags if it exceeds arm M's month-boundary excess by more than half."""

# --- failure record and guard -------------------------------------------------------------------


def write_failure_record(*, folder: Path, phase: str, arm: str, error: BaseException) -> Path:
    """Write a JSON record of a failed phase, with the exception message and its traceback.

    Args:
        folder: The folder the record goes in (created if absent).
        phase: The phase that failed, such as `gsp fit 2026-03`.
        arm: The arm, or `-` for a phase that covers both arms.
        error: The exception that ended the phase.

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
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in phase)
    path = folder / f"failure_{safe}_{arm}_{stamp:%Y%m%dT%H%M%S%f}.json"
    path.write_text(json.dumps(record, indent=1))
    return path


EXIT_OF: Final[dict[type[BaseException], int]] = {
    MarkerError: MISSING_MARKER_EXIT,
    GateFailedError: GATE_FAILED_EXIT,
    ControlMissingError: CONTROL_MISSING_EXIT,
    DependencyError: DEPENDENCY_EXIT,
}
"""The exit code of each error this experiment raises on purpose; any other exception exits 3."""


def run_guarded(*, phase: str, arm: str, main: Callable[[], None]) -> int:
    """Run `main` and return the exit code; every failure writes a record with its traceback.

    A look-ahead or reproduction failure exits 4, a missing control 6, a stale marker 5, a dependency
    mismatch 7, and any other exception 3. No code equals the launcher's GPU-busy codes.
    """
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code says so
        code = next((c for kind, c in EXIT_OF.items() if isinstance(error, kind)), FAILED_EXIT)
        path = write_failure_record(
            folder=experiment_root() / "logs", phase=phase, arm=arm, error=error
        )
        traceback.print_exception(error)
        print(
            f"FAILED (exit {code}): {phase} (arm {arm}); record {path}", file=sys.stderr, flush=True
        )
        return code
    return 0


# --- dependency pins ----------------------------------------------------------------------------


def _git_bytes(*, folder: Path, args: list[str]) -> tuple[int, bytes]:
    """Run git in `folder` and return the exit code and the raw standard output."""
    done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, check=False)
    return done.returncode, done.stdout


def _dependency_files() -> list[tuple[str, Path, str, Path, str]]:
    """Return (key, worktree, SHA, folder, file name) of every pinned file of 759 and 760."""
    return [
        (f"e{label}/{name}", worktree, sha, folder, name)
        for label, worktree, folder, sha, names in (
            ("760", E760_WORKTREE, E760_FOLDER, E760_SHA, E760_FILES),
            ("759", E759_WORKTREE, E759_FOLDER, E759_SHA, E759_FILES),
        )
        for name in names
    ]


def dependency_hashes() -> dict[str, str]:
    """Return the SHA-256 of each pinned file of 759 and 760 as the working file is now.

    A file that does not exist is left out, so a marker body then differs from every real one.
    """
    out = {}
    for key, _worktree, _sha, folder, name in _dependency_files():
        if (folder / name).is_file():
            out[key] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    return dict(sorted(out.items()))


def dependency_problems() -> list[str]:
    """Return why a pinned file of experiment 759 or 760 differs from the pinned commit's content.

    The pin holds a file when the SHA-256 of the working file equals the SHA-256 of
    `git show <pinned commit>:<path>`. The worktree's HEAD and every other file are ignored.
    """
    problems = []
    for key, worktree, sha, folder, name in _dependency_files():
        if not (folder / name).is_file():
            problems.append(f"{key}: the file {folder / name} does not exist")
            continue
        relative = (folder / name).relative_to(worktree).as_posix()
        code, blob = _git_bytes(folder=worktree, args=["show", f"{sha}:{relative}"])
        if code != 0:
            problems.append(f"{key}: git cannot show {sha}:{relative}")
        elif (
            hashlib.sha256(blob).hexdigest()
            != hashlib.sha256((folder / name).read_bytes()).hexdigest()
        ):
            problems.append(f"{key}: the working file differs from the pinned commit {sha[:9]}")
    return problems


def unlisted_module_problems() -> list[str]:
    """Return the loaded modules under 759's or 760's folder that the pin does not list."""
    listed = {Path(n).stem for n in (*E759_FILES, *E760_FILES)}
    problems = []
    for name, module in sorted(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        path = Path(file).resolve()
        if any(path.is_relative_to(folder.resolve()) for folder in (E759_FOLDER, E760_FOLDER)) and (
            path.stem not in listed
        ):
            problems.append(f"module {name} ({path}) is loaded from a pinned folder but not pinned")
    return problems


def require_dependencies() -> None:
    """Raise `DependencyError` unless every pinned file is as pinned and no unpinned module loaded."""
    problems = [*dependency_problems(), *unlisted_module_problems()]
    if problems:
        msg = "; ".join(problems)
        raise DependencyError(msg)


# --- review gates -------------------------------------------------------------------------------


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of every script and data file of this folder, keyed `e766/<name>`."""
    paths = [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh"), PYTHONPATH_FILE]
    return dict(
        sorted((f"e766/{p.name}", hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths)
    )


def marker_body() -> dict[str, Any]:
    """Return the review-marker body: this folder's hashes and the hashes of the pinned files."""
    return {
        "scripts": script_hashes(),
        "dependencies": dependency_hashes(),
    }


def _check_marker(*, path: Path, script: str) -> int:
    """Raise unless the marker file at `path` records every script as it is now; return the count."""
    body = json.loads(path.read_text())
    recorded: dict[str, str] = body["scripts"]
    now = script_hashes()
    changed = sorted(n for n in recorded if recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the review in {path}: {changed}; re-check the diff first"
        raise MarkerError(msg)
    if script not in recorded:
        msg = f"{script} is not among the scripts the review in {path} recorded"
        raise MarkerError(msg)
    if body.get("dependencies") != dependency_hashes():
        msg = f"the pinned-file hashes in {path} differ from the pinned files now"
        raise DependencyError(msg)
    return len(recorded)


def require_marker(*, marker: MarkerType, script: str, reviews: Path | None = None) -> None:
    """Refuse to continue unless the marker, or a later marker of the chain, records every script.

    Args:
        marker: The marker's name; a marker later in `MARKER_CHAIN` also satisfies the phase.
        script: The script's key, such as `e766/e00766_gsp.py`.
        reviews: The folder of the markers; defaults to the real data folder's `reviews/`.

    Raises:
        MarkerError: If no marker from `marker` on exists, or each one that exists is stale.
        DependencyError: If the pinned files differ from the pin or from a marker's record.
    """
    folder = reviews or reviews_dir()
    candidates = [folder / f"{name}.json" for name in MARKER_CHAIN[MARKER_CHAIN.index(marker) :]]
    errors: list[Exception] = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            count = _check_marker(path=path, script=script)
        except (MarkerError, DependencyError) as error:
            errors.append(error)
            continue
        require_dependencies()
        print(f"review marker {path.stem} found; {count} script hashes match", flush=True)
        return
    if errors:
        raise errors[0]
    msg = f"review marker {candidates[0]} (or a later one) is missing; this phase waits for its review"
    raise MarkerError(msg)


# --- time log -----------------------------------------------------------------------------------


def time_log_path() -> Path:
    """Return the per-phase time log of this run's root."""
    return experiment_root() / "logs" / "phase_times.tsv"


def gpu_hours(*, log: Path) -> float:
    """Return the GPU-process hours in a time log (lines of phase, device, start, end, exit code)."""
    total = 0.0
    if not log.exists():
        return total
    for line in log.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 5 and parts[1] == "gpu":
            start = datetime.fromisoformat(parts[2])
            end = datetime.fromisoformat(parts[3])
            total += (end - start).total_seconds() / 3600  # ty: ignore[unsupported-operator]
    return total


def require_gpu_budget(*, log: Path) -> None:
    """Raise `GateFailedError` once the GPU total is over the stop line."""
    used = gpu_hours(log=log)
    if used > GPU_STOP_H:
        msg = f"GPU total {used:.2f} h is over {GPU_STOP_H} h; stop and ask the manager"
        raise GateFailedError(msg)


# --- look-ahead rules (pure functions; the gate and the tests both call them) -------------------

NATIVE_ORIGIN_HOUR: Final[int] = 9
"""Each 00:00 UTC ENS run is used from the network's native origin at 09:00 UTC the same day."""
CUTOFF_AGE: Final[timedelta] = timedelta(hours=3, minutes=30)
"""Every training row's valid time is at least this long before the cut-off (the 3.5-hour lag cap)."""


def fit_log_problems(*, log: dict[str, Any], cut: datetime, embargo_days: int) -> list[str]:
    """Return why a fit's log breaks look-ahead rule L1 (empty when it holds).

    Args:
        log: The fit's JSON log. It holds the row report of experiment 510's `select_rows`
            (`latest_valid`, `latest_origin`, `rows_past_valid_cut`, `rows_past_origin_cut`) and this
            experiment's `after_embargo` record.
        cut: The fit's cut-off.
        embargo_days: 3 at the grid supply points, 7 at the Primaries.

    Returns:
        One sentence per broken rule.
    """
    problems = []
    if log.get("rows_past_valid_cut") != 0:
        problems.append(f"rows_past_valid_cut is {log.get('rows_past_valid_cut')}")
    if log.get("rows_past_origin_cut") != 0:
        problems.append(f"rows_past_origin_cut is {log.get('rows_past_origin_cut')}")
    latest_valid = datetime.fromisoformat(log["latest_valid"])
    latest_origin = datetime.fromisoformat(log["latest_origin"])
    if latest_valid > cut - CUTOFF_AGE:
        problems.append(f"latest_valid {latest_valid} is after the cut-off minus 3.5 hours")
    if latest_origin > cut:
        problems.append(f"latest_origin {latest_origin} is after the cut-off {cut}")
    after = log.get("after_embargo")
    if after is None:
        problems.append("the log has no after_embargo record")
    else:
        newest = datetime.fromisoformat(after["latest_valid"])
        if newest > cut - timedelta(days=embargo_days):
            problems.append(
                f"after the embargo the newest target {newest} is inside {embargo_days} days"
            )
        if datetime.fromisoformat(after["latest_origin"]) > cut:
            problems.append("after the embargo a row has an origin after the cut-off")
    return problems


def forecasting_fit_problems(
    *, month: str, origins: list[datetime], fit_days: list[int]
) -> list[str]:
    """Return why a scored row's forecasting fit breaks look-ahead rule L2 (empty when it holds).

    Every origin must be forecast by the fit whose cut-off is the latest at or before it, never by
    a later fit.
    """
    problems = []
    for origin, day in zip(origins, fit_days, strict=True):
        expected = fit_day_of_origin(month=month, origin=origin)
        if day != expected:
            problems.append(
                f"origin {origin} was forecast by day {day}, not the day-{expected} fit"
            )
    return problems


def weather_leaks(*, run_init: datetime, origin: datetime) -> bool:
    """Return True if a weather run issued at `run_init` would be unknown at the native `origin`."""
    return run_init > origin


def summary_origin_problems(*, run_date: datetime, origins: list[datetime]) -> list[str]:
    """Return why an ENS summary file may not feed forecasts (look-ahead rule L3).

    Every weather input of a forecast comes from the run of its origin's own day, issued at 00:00
    UTC, so a row whose origin is not that day at 09:00 UTC (or whose run was issued after its
    origin) reads a weather forecast that did not exist yet.
    """
    expected = run_date.replace(hour=NATIVE_ORIGIN_HOUR, minute=0, second=0, microsecond=0)
    problems = []
    for origin in sorted(set(origins)):
        if origin != expected:
            problems.append(f"origin {origin} is not {expected}")
        if weather_leaks(run_init=run_date, origin=origin):
            problems.append(f"run {run_date} is issued after origin {origin}")
    return problems


# --- helpers shared by the drivers --------------------------------------------------------------


def atomic_json(*, obj: object, path: Path) -> None:
    """Write JSON through a temporary name, so a crash leaves no half file."""
    assert_writable(path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def missing_attributes(*, modules: dict[str, Any], wanted: dict[str, tuple[str, ...]]) -> list[str]:
    """Return every `module.attribute` of `wanted` that an imported module lacks."""
    missing = []
    for name, attributes in wanted.items():
        module = modules.get(name)
        missing += [f"{name}.{a}" for a in attributes if module is None or not hasattr(module, a)]
    return missing


# Attributes taken from imported modules. `test_e00766_guards.py` checks `FROM_DEPENDENCIES` by
# import, and every driver's `import-check` command checks `FROM_CLOSURE` once the closure loads.
FROM_DEPENDENCIES: Final[dict[str, tuple[str, ...]]] = {
    "e00740_fit": (
        "recording_train", "read_out", "keys_frame", "write_frame", "STATE", "CHECKS",
        "write_checks", "load_closure", "standardiser_sha256",
    ),
    "e00740_common": (
        "install_arm", "observed_path", "DELIVERY_COLUMNS", "RESEARCH_COLUMNS", "GROUP", "TAG",
        "SERIES_27", "SERIES_28", "assert_d1_sign", "cleaned_truth", "IsolationError", "INSTALLED",
        "shared_listing", "assert_shared_unchanged",
    ),
    "e00740_score": ("scored_window",),
    "e00760_common": (
        "ALL_FIT_MONTHS", "INPUTS", "GRID_END", "arm_root", "experiment_root", "SMOKE_MONTH",
        "FOLDS", "DEV_FOLDS", "SEALED_FOLDS", "SITES", "FINE_TUNE_WINDOW_DAYS",
    ),
    "e00760_fit": (
        "patch_e669_common", "load_closure", "patch_inputs", "install_recorder",
        "record_cams_finite", "install_fine_tune_log", "check_isolation", "link", "link_test_rows",
        "test_matrices", "cap_gpu_memory", "require_inputs", "run_root", "work_dir", "STAGE_OF",
        "largest_difference_13",
    ),
    "e00751_score": (
        "read_arm", "row_flags", "crps_and_error", "row_metrics", "sorted_mean", "LEVELS",
        "MEDIAN_INDEX", "DELIVERY_COLUMNS", "KEYS", "connected_rows", "second_difference",
        "edge_rows", "trapezoid_mean",
    ),
}  # fmt: skip
FROM_CLOSURE: Final[dict[str, tuple[str, ...]]] = {
    "e00574_fit": (
        "fine_tune", "embargoed", "step2_file", "model_file", "new_model", "CTX", "SPEC", "W",
        "WORK", "k", "c", "data", "cutoffs", "CADENCE", "stats_file", "cols569", "base",
    ),
    "e00510_common": (
        "select_rows", "month_start", "month_stop", "us", "DAY_US", "CUTOFF_AGE_US",
        "clean_stack", "Refit", "_extension", "WINDOW_DAYS",
    ),
    "e00511_common": ("build_month", "GpuMonth", "cutoffs", "window_of", "WEEKLY_OFFSETS"),
}  # fmt: skip
FROM_PRIMARY: Final[dict[str, tuple[str, ...]]] = {
    "e00677_fold": ("install", "FINAL_MONTH", "FINAL_START", "TRAIN_ONLY", "PHASE"),
    "e00704_arm": ("ARM", "TABLES"),
    "e00704_score": ("build_rows", "baseline_q", "SHORT_HISTORY", "site_map"),
    "e00667_export": ("capacity_mw", "KEYS"),
    "e00754_train": ("install", "install_into"),
    "e00759_train": ("install", "install_into"),
    "e00591_arm": ("build_month_syn", "AuxGpuMonth"),
    "e00581_bank": ("synthetic_clean",),
}  # fmt: skip


# --- command line -------------------------------------------------------------------------------

MONTH_SETS: Final[dict[str, tuple[str, ...]]] = {
    "dev": GSP_DEV_FOLDS, "sealed": GSP_SEALED_FOLDS, "all": GSP_FOLDS, "smoke": (GSP_SMOKE_FOLD,),
    "l5": GSP_L5_FOLDS,
}  # fmt: skip
REFIT_SETS: Final[dict[str, tuple[str, ...]]] = {
    "dev": PRIMARY_DEV_REFITS, "sealed": PRIMARY_SEALED_REFITS, "all": PRIMARY_ALL_REFITS,
    "smoke": (PRIMARY_SMOKE_REFIT,), "new": PRIMARY_NEW_REFITS, "reused": PRIMARY_REUSED_REFITS,
}  # fmt: skip


def main() -> None:
    """Print a marker body, check a marker, record a signal exit, or print a set (see the docstring)."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps(marker_body(), indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except MarkerError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
        except DependencyError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(DEPENDENCY_EXIT)
    elif command == "exit-record" and len(sys.argv) == 5:
        code = int(sys.argv[4])
        cause = f"killed by signal {code - 128}" if code >= SIGNAL_EXIT else "ended outside Python"
        error = RuntimeError(f"the process exited with code {code} ({cause})")
        path = write_failure_record(
            folder=experiment_root() / "logs", phase=sys.argv[2], arm=sys.argv[3], error=error
        )
        print(f"FAILED: {sys.argv[2]} exited with code {code}; record {path}", file=sys.stderr)
    elif command == "gpu-hours" and len(sys.argv) == 3:
        print(f"{gpu_hours(log=Path(sys.argv[2])):.3f}")
    elif command == "months" and len(sys.argv) == 3 and sys.argv[2] in MONTH_SETS:
        print(" ".join(MONTH_SETS[sys.argv[2]]))
    elif command == "refits" and len(sys.argv) == 3 and sys.argv[2] in REFIT_SETS:
        print(" ".join(REFIT_SETS[sys.argv[2]]))
    elif command == "pythonpath":
        print(":".join(str(p) for p in pythonpath_entries()))
    else:
        print(
            "usage: e00766_common.py hashes | require MARKER SCRIPT | exit-record PHASE ARM CODE"
            " | gpu-hours LOG | months SET | refits SET | pythonpath",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
