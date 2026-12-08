# ruff: noqa: E501
"""Experiment 757: constants, the root binding, review markers, and the constant table (CPU).

Experiment 757 refits experiment 753's arm S with the two solar columns multiplied by one constant
per fold, series, and training stage on the training rows, and by 1 on every test row (arm K). Arm
K1 is the same code with every constant fixed at 1, a known-answer gate. The scored arms are read
from experiment 753's and experiment 755's data folders, which this experiment never writes.

Every script of this folder runs with `PYTHONPATH` holding the folders of experiments 753, 740,
669, 574, 510, and the closure of those (`source ml-experiments/00524*/env.sh` puts every
experiment folder on the path). Experiment 755's helpers resolve their folders through
`E755_ROOT`, which they fall back to experiment 755's own data folder for when it is unset.
`bind_root()` therefore runs first in every entry point: it points `E755_ROOT` (and experiment
753's `E753_ROOT`) at this experiment's root and refuses any other folder. A smoke run sets
`E757_SMOKE=1` and uses `.claude/scratch/e757_smoke` of the repository as the root.

The constant table `<757 root>/inputs/constants.parquet` holds 48 rows (12 folds, 2 series, 2
stages). Review markers are the files `<757 data>/reviews/<name>.ok` of `MARKERS`; a marker may
hold JSON with a `scripts` mapping from this folder's file names to SHA-256 hashes, which is
compared with the files as they are now, and `constants_frozen.ok` holds the JSON
`{"constants_sha256": <SHA-256 of the table>, "scripts": script_hashes()}`.

Usage: `python e00757_common.py hashes` prints a marker body; `python e00757_common.py require
MARKER [SCRIPT]` exits 5 if the marker is missing or stale; `python e00757_common.py hours` prints
the summed GPU-process-hours of the time log.
"""

import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any, Final, Literal

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00753_columns as columns753  # ty: ignore[unresolved-import]
import e00755_common as common755  # ty: ignore[unresolved-import]
import e00755_scap_common as s755  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ArmType = Literal["K", "K1"]
StageType = Literal["step2", "finetune"]
MarkerType = Literal[
    "plan_review",
    "code_review",
    "smoke_review",
    "second_review",
    "constants_frozen",
    "results_review",
]

NAME: Final[str] = "00757-gsp-constant-scaling-control-of-the-solar-column"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
SMOKE_ENV: Final[str] = "E757_SMOKE"
SMOKE_SCRATCH: Final[Path] = REPO_DIR / ".claude" / "scratch" / "e757_smoke"
"""The root of a smoke run; a smoke run writes nowhere else."""
DOCS_DIR: Final[Path] = REPO_DIR / "docs" / "ml-experiments" / NAME

ARMS: Final[tuple[ArmType, ...]] = ("K", "K1")
STAGES: Final[tuple[StageType, ...]] = ("step2", "finetune")
SERIES: Final[tuple[int, ...]] = (27, 28)
MONTHS: Final[tuple[str, ...]] = s755.MONTHS
SEEDS: Final[tuple[int, ...]] = s755.SEEDS
FIRST_SEEDS: Final[tuple[int, ...]] = s755.FIRST_SEEDS
REST_SEEDS: Final[tuple[int, ...]] = s755.REST_SEEDS
SMOKE_MONTH: Final[str] = k740.SMOKE_MONTH
GATE_MONTHS: Final[tuple[str, ...]] = ("2025-12", "2026-06")
GATE_SEED: Final[int] = 0
GATE_TOLERANCE: Final[float] = 1e-3
GATE_LOOSE: Final[float] = 1e-4
C_LOW: Final[float] = 0.4
C_HIGH: Final[float] = 1.3
RECOMPUTE_TOLERANCE: Final[float] = 1e-6
N_CONSTANTS: Final[int] = len(MONTHS) * 2 * len(STAGES)
"""12 folds, 2 series, and 2 stages."""
N_SMOKE_CONSTANTS: Final[int] = 2 * len(STAGES)
"""One fold (the smoke fold), 2 series, and 2 stages."""
CLIP_LEVEL: Final[dict[int, float]] = {28: 0.836, 27: 0.870}
"""The median fitted `k_g` after fine-tuning that experiment 755 found, per series."""
SELECTION_END: Final[str] = s755.SELECTION_END
SELECTION_MONTHS: Final[tuple[str, ...]] = s755.SELECTION_MONTHS
DELIVERY_COLUMNS: Final[tuple[str, ...]] = s755.DELIVERY_COLUMNS
TAG: Final[str] = s755.TAG
GROUP: Final[str] = s755.GROUP
PRIMARY_MAX_HOURS: Final[int] = 120
"""Primary rows have a lead above 0 and at most this many hours."""

Z: Final[float] = NormalDist().inv_cdf(1 - 0.025 / 2)
"""z at 97.5% two-sided (a Bonferroni correction over the 2 contrasts CK and CKP): 2.2414."""
POWER_Z: Final[float] = s755.POWER_Z
PAIRS_NEEDED: Final[int] = s755.PAIRS_NEEDED
SIZE_POINTS: Final[float] = -0.05
SHARE_NEEDED: Final[float] = 0.5
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = s755.BOOTSTRAP_SEED
GPU_HOURS_NOTE: Final[float] = 1.5
GPU_HOURS_STOP: Final[float] = 2.0
GPU_CAP_BYTES: Final[int] = 12 * 2**30
"""Every GPU entry point caps the process at this much memory and stops if the peak passes it."""
GATE_TOLERANCE_POINT: Final[float] = 1e-8
GATE_TOLERANCE_INTERVAL: Final[float] = 1e-6
"""The scorer must reproduce experiment 755's CP point to 1e-8 and its interval to 1e-6."""

# Exit codes: experiment 755's, plus two of this experiment's.
MISSING_MARKER_EXIT: Final[int] = s755.MISSING_MARKER_EXIT
FAILED_EXIT: Final[int] = s755.FAILED_EXIT
GATE_FAILED_EXIT: Final[int] = s755.GATE_FAILED_EXIT
GPU_BUSY_EXIT: Final[int] = s755.GPU_BUSY_EXIT
GPU_MEMORY_EXIT: Final[int] = s755.GPU_MEMORY_EXIT
GPU_HOURS_STOP_EXIT: Final[int] = s755.GPU_HOURS_STOP_EXIT
NAN_LOSS_EXIT: Final[int] = s755.NAN_LOSS_EXIT
CONSTANTS_EXIT: Final[int] = 79
"""A constant is out of range or not finite, a recomputation differs, or the path copy's hash differs."""
SCORER_GATE_EXIT: Final[int] = 80
"""The scorer does not reproduce experiment 755's CP."""

MARKERS: Final[tuple[MarkerType, ...]] = (
    "plan_review",
    "code_review",
    "smoke_review",
    "second_review",
    "constants_frozen",
    "results_review",
)

# Read-only sources: experiment 753's and 755's stored forecasts and inputs. Nothing here is written.
S1_DIR: Final[Path] = s755.CONTROL_SEED_PREDS13
"""Experiment 753's stored arm S forecasts at 13 levels, seeds 0 to 9: arm S1 of this experiment."""
SP_DIR: Final[Path] = s755.DATA_DIR / "SP" / "arm_R" / "work" / GROUP / "seed_preds13" / TAG
"""Experiment 755's stored surrogate-probe arm forecasts at 13 levels (absolute, never through `top_root`)."""
E755_PATHS: Final[Path] = s755.DATA_DIR / "inputs" / "paths.parquet"
E755_FROZEN: Final[Path] = s755.DATA_DIR / "reviews" / "paths_frozen.ok"
E755_HEADLINE: Final[Path] = s755.DATA_DIR / "scores" / "headline.json"
E755_S1_GATE: Final[Path] = s755.DATA_DIR / "S1" / "checks" / "known_answer_gate.json"
E755_SP_KG: Final[Path] = s755.DATA_DIR / "SP" / "checks" / "kg_log.json"
E753_S_KG: Final[Path] = s755.E753_DATA / "S" / "checks" / "kg_log.json"
FOREIGN_PATTERNS: Final[tuple[str, ...]] = ("00753-*", "00755-*")
"""The data folders of experiments 753 and 755; the listing guard covers all of both."""

CONSTANT_SCHEMA: Final[dict[str, Any]] = {
    "month": pl.String,
    "stage": pl.String,
    "series": pl.Int32,
    "primary": pl.Int8,
    "c": pl.Float64,
    "c_u2": pl.Float64,
    "c_mean_r": pl.Float64,
    "soft_mismatch": pl.Float64,
    "train_rows": pl.Int64,
    "val_rows_excluded": pl.Int64,
    "daylight_rows": pl.Int64,
    "weight_sum": pl.Float64,
    "r_min": pl.Float64,
    "r_max": pl.Float64,
    "latest_valid_used": pl.Datetime("us", "UTC"),
    "latest_origin_used": pl.Datetime("us", "UTC"),
    "cut": pl.Datetime("us", "UTC"),
    "paths_sha256": pl.String,
}
"""The 18 columns of `inputs/constants.parquet`."""


class GateError(s755.GateError):
    """A review marker is missing, or records scripts that have changed since the review.

    The class derives from experiment 755's `GateError` (and so from experiment 740's), so
    `k740.run_guarded` returns the marker exit code (5) for a refusal raised inside a script.
    """


class RootError(k740.IsolationError):
    """The root binding failed: a helper would read or write outside this experiment's root.

    The class derives from experiment 740's `IsolationError`, so `k740.run_guarded` records it as a
    failure (exit 3), not as a review-marker refusal (exit 5).
    """


class ConstantsError(k740.IsolationError):
    """A constant is out of range or not finite, a recomputation differs, or a file hash differs."""


class ScorerGateError(RuntimeError):
    """The scorer does not reproduce experiment 755's CP."""


class GpuMemoryError(RuntimeError):
    """The GPU process passed its 12 GiB cap."""


# --- the root binding ----------------------------------------------------------------------------


def is_smoke() -> bool:
    """Return whether the phase runs in smoke mode (`E757_SMOKE=1`)."""
    return os.environ.get(SMOKE_ENV) == "1"


def expected_root() -> Path:
    """Return the folder that holds the arms: the data folder, or the scratch folder in a smoke run."""
    return SMOKE_SCRATCH.resolve() if is_smoke() else DATA_DIR.resolve()


def bind_root(*, arm: str | None = None) -> Path:
    """Point experiment 755's and 753's root readers at this experiment's root, and check it.

    Every helper of experiment 755 that this experiment reuses (`arm_dir`, `work_dir`, `seed_dir`,
    `inputs_dir`, `paths_file`, `logs_dir`) resolves through `E755_ROOT`, and falls back to
    experiment 755's data folder if it is unset. This function sets `E755_ROOT` (and experiment
    753's `E753_ROOT`) to this experiment's root, then asserts that the resolved roots are this
    experiment's and not experiment 755's.

    Args:
        arm: The arm whose folder `E00740_ROOT` must name, or None for a phase without one.

    Returns:
        The bound root.

    Raises:
        RootError: If `E755_ROOT` names another folder than this experiment's root (experiment
            755's data folder included), a smoke run's root is outside the repository's
            `.claude/scratch`, `E755_SMOKE` disagrees with `E757_SMOKE`, experiment 755's
            `OUTPUT_DIR` is not this experiment's root, or `E00740_ROOT` is not the arm's folder.
    """
    smoke = is_smoke()
    root = expected_root()
    scratch = (REPO_DIR / ".claude" / "scratch").resolve()
    if smoke and not root.is_relative_to(scratch):
        msg = f"a smoke run writes under {scratch}, not {root}"
        raise RootError(msg)
    supplied = os.environ.get(s755.ROOT_ENV)
    if supplied and Path(supplied).resolve() != root:
        msg = f"{s755.ROOT_ENV} is {supplied}, not this experiment's root {root}" + (
            " (experiment 755's data folder)"
            if Path(supplied).resolve() == s755.DATA_DIR.resolve()
            else ""
        )
        raise RootError(msg)
    if os.environ.get(s755.SMOKE_ENV) == "1" and not smoke:
        msg = f"{s755.SMOKE_ENV} is 1 but {SMOKE_ENV} is not"
        raise RootError(msg)
    os.environ[s755.ROOT_ENV] = str(root)
    if smoke:
        os.environ[s755.SMOKE_ENV] = "1"
    else:
        os.environ.pop(s755.SMOKE_ENV, None)
    s755.bind_753_root()
    bound = s755.top_root().resolve()
    if bound != root or bound == s755.DATA_DIR.resolve():
        msg = f"experiment 755's top_root() is {bound}, not this experiment's root {root}"
        raise RootError(msg)
    output = common755.OUTPUT_DIR.resolve()
    if output != root:
        msg = (
            f"experiment 755's OUTPUT_DIR is {output}, not {root}; start the process with "
            f"{s755.ROOT_ENV} exported (gpu.sh does)"
        )
        raise RootError(msg)
    if arm is not None:
        arm_root = os.environ.get("E00740_ROOT")
        if not arm_root or Path(arm_root).resolve() != (root / arm).resolve():
            msg = f"E00740_ROOT is {arm_root}, not the arm's folder {root / arm}"
            raise RootError(msg)
    return root


def foreign_listing() -> dict[str, tuple[int, int]]:
    """Return the size and modification time of every non-directory under experiments 753 and 755.

    The walk does not follow links, so a link counts as one entry. It covers the whole of
    `<data>/ml-experiments/00753-*` and `00755-*`, not only the folders this experiment reads.
    """
    listing: dict[str, tuple[int, int]] = {}
    for pattern in FOREIGN_PATTERNS:
        for top in sorted(ML_EXPERIMENTS_DATA_DIR.glob(pattern)):
            for folder, _directories, files in os.walk(top, followlinks=False):
                for name in files:
                    path = os.path.join(folder, name)  # noqa: PTH118 - os.walk gives strings
                    stat = os.lstat(path)
                    listing[path] = (stat.st_size, stat.st_mtime_ns)
    return listing


@contextmanager
def listing_guard() -> Generator[None]:
    """Raise if any file under experiment 753's or 755's data folder appeared, vanished, or changed.

    Yields:
        Nothing; the listing is taken before the body runs and compared after it, also when the
        body raised (the files' change is then raised from the body's exception).

    Raises:
        IsolationError: If the listings before and after differ.
    """
    before = foreign_listing()
    try:
        yield
    finally:
        after = foreign_listing()
        changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
        if changed:
            msg = f"{len(changed)} files under experiments 753 and 755 changed: {changed[:10]}"
            raise k740.IsolationError(msg)


# --- paths of this experiment --------------------------------------------------------------------


def arm_dir(*, arm: str) -> Path:
    """Return an arm's root (which is also the arm's `E00740_ROOT`) under the bound root."""
    return s755.arm_dir(arm=arm)


def seed_dir(*, arm: str, validation: bool = False) -> Path:
    """Return the folder of an arm's forecasts at 13 levels."""
    return s755.seed_dir(arm=arm, validation=validation)


def reviews_dir() -> Path:
    """Return the review-marker folder (always the experiment's own data folder, even in a smoke run)."""
    return DATA_DIR / "reviews"


def constants_file() -> Path:
    """Return the constant table under this experiment's root."""
    return expected_root() / "inputs" / "constants.parquet"


def scores_dir() -> Path:
    """Return the folder of the score tables under the bound root."""
    return expected_root() / "scores"


def shift_dir() -> Path:
    """Return the folder of the daytime-shift tables under the bound root."""
    return expected_root() / "shift"


def logs_dir() -> Path:
    """Return the folder of the logs under the bound root."""
    return expected_root() / "logs"


def model_dir(*, model: str) -> Path:
    """Return the folder of a score-table model's forecasts: `S1`, `SP`, or `K`.

    In a smoke run every folder holds validation rows, and arm K1 plays arms S1 and SP.
    """
    if model not in {"S1", "SP", "K"}:
        msg = f"unknown score-table model {model!r}"
        raise ValueError(msg)
    if is_smoke():
        return seed_dir(arm="K" if model == "K" else "K1", validation=True)
    if model == "S1":
        return S1_DIR
    if model == "SP":
        return SP_DIR
    return seed_dir(arm="K")


# --- files ---------------------------------------------------------------------------------------


def sha256_of(*, path: Path) -> str:
    """Return the SHA-256 of a file."""
    return s755.sha256_of(path=path)


def write_text_atomic(*, target: Path, text: str) -> None:
    """Write `text` to a temporary file beside `target`, then replace `target` with it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(target)


def write_parquet_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write `frame` to a temporary file beside `target`, then replace `target` with it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def from_us(*, us: int) -> datetime:
    """Return microseconds since the epoch as an aware UTC datetime."""
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=int(us))


def frozen_paths_body() -> dict[str, Any]:
    """Return the body of experiment 755's `paths_frozen.ok` (the entering paths, `z`, and the path hash)."""
    return json.loads(E755_FROZEN.read_text())


# --- review markers ------------------------------------------------------------------------------


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts, keyed by file name."""
    files = sorted([*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")])
    return {p.name: sha256_of(path=p) for p in files}


def marker_body(*, marker: MarkerType) -> dict:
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


PINNED_MARKERS: Final = frozenset(
    {"code_review", "smoke_review", "second_review", "constants_frozen", "results_review"}
)
"""The markers whose body must record the scripts' hashes; `plan_review` alone may be empty."""


def require_marker(*, marker: MarkerType, script: str | None = None) -> dict:
    """Refuse to continue unless the marker exists and records this folder's scripts as they are.

    Args:
        marker: The review whose marker is required.
        script: The asking script's file name; when the marker records hashes, the script must be
            among them.

    Returns:
        The marker's JSON body.

    Raises:
        GateError: If the marker is missing, a pinned marker holds no scripts hashes, a recorded
            hash differs from the hash now, or the asking script is not recorded.
    """
    body = marker_body(marker=marker)
    recorded = body.get("scripts")
    if marker in PINNED_MARKERS and not isinstance(recorded, dict):
        msg = f"{marker}.ok must hold the scripts hashes (`e00757_common.py hashes`)"
        raise GateError(msg)
    if isinstance(recorded, dict):
        now = script_hashes()
        changed = sorted(n for n in recorded if recorded[n] != now.get(n))
        if changed:
            msg = f"scripts changed since the {marker} review: {changed}; re-check the diff first"
            raise GateError(msg)
        if script is not None and script not in recorded:
            msg = f"{script} is not among the scripts the {marker} review recorded"
            raise GateError(msg)
    return body


# --- the time log and the GPU cap ----------------------------------------------------------------


def append_phase_time(
    *, arm: str, phase: str, device: str, start: datetime, end: datetime, code: int, folder: Path
) -> None:
    """Append one line to `<folder>/phase_times.tsv` (experiment 755's format)."""
    s755.append_phase_time(
        arm=arm, phase=phase, device=device, start=start, end=end, code=code, folder=folder
    )


def gpu_hours(*, log: Path | None = None) -> float:
    """Return the summed GPU-process-hours of the time log (zero if the log does not exist)."""
    return s755.gpu_hours(log=log or (logs_dir() / "phase_times.tsv"))


def cap_gpu_memory() -> None:
    """Cap this process at `GPU_CAP_BYTES` of GPU memory (a no-op without a GPU)."""
    import torch  # ty: ignore[unresolved-import]

    if not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_BYTES / total))


def gpu_peak_bytes() -> int:
    """Return the process's peak reserved GPU memory in bytes (0 without a GPU)."""
    import torch  # ty: ignore[unresolved-import]

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return 0
    return int(torch.cuda.max_memory_reserved())


def assert_gpu_peak(*, peak_bytes: int, phase: str) -> float:
    """Return the peak in GiB and raise if it passed the cap.

    Args:
        peak_bytes: The peak reserved GPU memory.
        phase: The phase's name, for the message.

    Returns:
        The peak in GiB.

    Raises:
        GpuMemoryError: If the peak is above `GPU_CAP_BYTES`.
    """
    if peak_bytes > GPU_CAP_BYTES:
        msg = f"{phase}: the GPU peak {peak_bytes / 2**30:.2f} GiB is over the 12 GiB cap"
        raise GpuMemoryError(msg)
    return peak_bytes / 2**30


# --- the constant -------------------------------------------------------------------------------


def constant_of(*, r: np.ndarray, u: np.ndarray, w: np.ndarray) -> float:
    """Return `sum(w * r * u) / sum(w * u)`.

    This is the loss-weighted mean of the scaled solar column over that of `u`.

    Args:
        r: Arm SP's ratio on each training row.
        u: The solar load factor on each training row.
        w: The stage's loss weight on each training row.

    Returns:
        The constant `c` that makes `sum(w * c * u)` equal `sum(w * r * u)`, in float64.

    Raises:
        ValueError: If an input is not finite, the lengths differ, a weight is negative, a load
            factor is below -1e-9, or `sum(w * u)` is not positive.
    """
    r64, u64, w64 = (np.asarray(a, dtype=np.float64) for a in (r, u, w))
    if not (r64.shape == u64.shape == w64.shape):
        msg = "r, u, and w must have the same length"
        raise ValueError(msg)
    if not (np.isfinite(r64).all() and np.isfinite(u64).all() and np.isfinite(w64).all()):
        msg = "r, u, and w must be finite"
        raise ValueError(msg)
    if (w64 < 0).any():
        msg = "a loss weight is negative"
        raise ValueError(msg)
    if (u64 < -1e-9).any():
        msg = "a load factor is negative"
        raise ValueError(msg)
    denominator = float(np.sum(w64 * u64))
    if denominator <= 0:
        msg = "sum(w * u) is not positive: the rows hold no daylight"
        raise ValueError(msg)
    return float(np.sum(w64 * r64 * u64) / denominator)


def constant_u2(*, r: np.ndarray, u: np.ndarray, w: np.ndarray) -> float:
    """Return `sum(w * r * u^2) / sum(w * u^2)`, the constant under least-squares weighting (descriptive)."""
    r64, u64, w64 = (np.asarray(a, dtype=np.float64) for a in (r, u, w))
    return float(np.sum(w64 * r64 * u64**2) / np.sum(w64 * u64**2))


def mean_ratio(*, r: np.ndarray, w: np.ndarray) -> float:
    """Return `sum(w * r) / sum(w)`, the plain loss-weighted mean of the ratio (descriptive)."""
    r64, w64 = np.asarray(r, dtype=np.float64), np.asarray(w, dtype=np.float64)
    return float(np.sum(w64 * r64) / np.sum(w64))


def soft_mismatch(*, c: float, r: np.ndarray, u: np.ndarray, w: np.ndarray, k: float) -> float:
    """Return the relative difference of two weighted means of the soft-clipped column.

    The means are those of `c * softmin(u, k)` and `r * softmin(u, k)`.

    Args:
        c: The constant.
        r: Arm SP's ratio on each training row.
        u: The solar load factor on each training row.
        w: The stage's loss weight on each training row.
        k: The clip level `k_g` of the series.

    Returns:
        `(mean_w(c * s) - mean_w(r * s)) / mean_w(r * s)` with `s = softmin(u, k)`.
    """
    soft = columns753.softmin_numpy(
        u=np.asarray(u, dtype=np.float64), k=np.asarray(k, dtype=np.float64)
    )
    w64 = np.asarray(w, dtype=np.float64)
    reference = float(np.sum(w64 * np.asarray(r, dtype=np.float64) * soft) / np.sum(w64))
    return float((c * np.sum(w64 * soft) / np.sum(w64) - reference) / reference)


def constant_row(
    *,
    month: str,
    stage: str,
    series: int,
    primary: int,
    r: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    val_rows_excluded: int,
    latest_valid_us: int,
    latest_origin_us: int,
    cut_us: int,
    paths_sha256: str,
) -> dict[str, Any]:
    """Return one row of the constant table from the training rows of one series, fold, and stage.

    Args:
        month: The fold.
        stage: `step2` or `finetune`.
        series: The series.
        primary: The network primary (0 or 1) of the series.
        r: Arm SP's ratio on the training rows.
        u: The solar load factor on the training rows.
        w: The stage's loss weight on the training rows.
        val_rows_excluded: The early-stopping rows left out of the sums, over both series.
        latest_valid_us: The newest valid time among the rows, in microseconds.
        latest_origin_us: The newest origin among the rows, in microseconds.
        cut_us: The fold's refit time, in microseconds.
        paths_sha256: The SHA-256 of the path table the ratio was read from.

    Returns:
        The row, with the 18 columns of `CONSTANT_SCHEMA`.
    """
    c = constant_of(r=r, u=u, w=w)
    return {
        "month": month,
        "stage": stage,
        "series": series,
        "primary": primary,
        "c": c,
        "c_u2": constant_u2(r=r, u=u, w=w),
        "c_mean_r": mean_ratio(r=r, w=w),
        "soft_mismatch": soft_mismatch(c=c, r=r, u=u, w=w, k=CLIP_LEVEL[series]),
        "train_rows": len(r),
        "val_rows_excluded": val_rows_excluded,
        "daylight_rows": int((np.asarray(u) > 0).sum()),
        "weight_sum": float(np.sum(np.asarray(w, dtype=np.float64))),
        "r_min": float(np.min(r)),
        "r_max": float(np.max(r)),
        "latest_valid_used": from_us(us=latest_valid_us),
        "latest_origin_used": from_us(us=latest_origin_us),
        "cut": from_us(us=cut_us),
        "paths_sha256": paths_sha256,
    }


def stage_of(*, state_stage: str) -> StageType:
    """Return the constant's stage of a command's stage: `step2` for step 2, `finetune` for every other command."""
    return "step2" if state_stage == "step2" else "finetune"


def constants_frame(*, rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Return the table of constants from its rows, with the declared dtypes."""
    return pl.DataFrame(rows, schema=CONSTANT_SCHEMA)


def check_constants(*, frame: pl.DataFrame, months: tuple[str, ...]) -> None:
    """Raise unless the table holds exactly one finite constant in range per month, series, and stage.

    Args:
        frame: The constant table.
        months: The folds the table must hold.

    Raises:
        ConstantsError: If a column is missing, a key is missing or repeated, or a constant is not
            finite or is outside `[C_LOW, C_HIGH]`.
    """
    missing = set(CONSTANT_SCHEMA) - set(frame.columns)
    if missing:
        msg = f"the constant table lacks the columns {sorted(missing)}"
        raise ConstantsError(msg)
    keys = frame.select("month", "series", "stage")
    expected = len(months) * len(SERIES) * len(STAGES)
    if frame.height != expected or keys.is_duplicated().any():
        msg = f"the constant table holds {frame.height} rows (expected {expected}) or repeats a key"
        raise ConstantsError(msg)
    wanted = {(m, s, st) for m in months for s in SERIES for st in STAGES}
    if set(keys.iter_rows()) != wanted:
        msg = "the constant table's (month, series, stage) keys are not the expected ones"
        raise ConstantsError(msg)
    values = frame["c"].to_numpy()
    if not np.isfinite(values).all() or (values < C_LOW).any() or (values > C_HIGH).any():
        msg = f"a constant is not finite or lies outside [{C_LOW}, {C_HIGH}]: {np.sort(values)[[0, -1]]}"
        raise ConstantsError(msg)


def load_constants(*, verify: bool) -> dict[tuple[str, str], np.ndarray]:
    """Return each fold's and stage's constant per primary, from the table; the smoke run's table holds 4 rows.

    Args:
        verify: Whether to check the table's SHA-256 against `constants_frozen.ok`, and its
            `paths_sha256` column against experiment 755's frozen path hash.

    Returns:
        A map from `(month, stage)` to the constants of primary 0 and primary 1, in the order of
        `s755.SERIES_OF_PRIMARY`.

    Raises:
        ConstantsError: If the table fails `check_constants`, its SHA-256 differs from the
            marker's, or its `paths_sha256` column differs from the
            frozen path hash.
    """
    path = constants_file()
    if not path.exists():
        msg = f"{path} does not exist; run c-build first"
        raise ConstantsError(msg)
    frame = pl.read_parquet(path)
    months = (SMOKE_MONTH,) if is_smoke() else MONTHS
    check_constants(frame=frame, months=months)
    if verify:
        body = marker_body(marker="constants_frozen")
        if body.get("constants_sha256") != sha256_of(path=path):
            msg = f"{path} differs from the table that constants_frozen.ok recorded"
            raise ConstantsError(msg)
        frozen_hash = frozen_paths_body()["paths_sha256"]
        if set(frame["paths_sha256"].to_list()) != {frozen_hash}:
            msg = (
                f"the table's paths_sha256 column is not experiment 755's frozen hash {frozen_hash}"
            )
            raise ConstantsError(msg)
    out: dict[tuple[str, str], np.ndarray] = {}
    for month in months:
        for stage in STAGES:
            part = frame.filter((pl.col("month") == month) & (pl.col("stage") == stage))
            by_series = dict(zip(part["series"].to_list(), part["c"].to_list(), strict=True))
            out[(month, stage)] = np.array(
                [by_series[series] for series in s755.SERIES_OF_PRIMARY], dtype=np.float64
            )
    return out


def assert_constants_writable() -> Path:
    """Return the table's path, or raise if the table or `constants_frozen.ok` already exists.

    Returns:
        The path the table is written to.

    Raises:
        ConstantsError: If the table or the frozen marker already exists (the marker only counts
            outside a smoke run, whose root is a scratch folder).
    """
    path = constants_file()
    frozen = reviews_dir() / "constants_frozen.ok"
    if path.exists() or (frozen.exists() and not is_smoke()):
        msg = f"refusing to overwrite {path}: it or {frozen} exists"
        raise ConstantsError(msg)
    return path


def write_constants(*, frame: pl.DataFrame) -> Path:
    """Write the constant table once; refuse to overwrite it, or to write after `constants_frozen.ok` exists.

    Args:
        frame: The checked table.

    Returns:
        The path written.
    """
    path = assert_constants_writable()
    write_parquet_atomic(frame=frame, target=path)
    return path


def main() -> None:
    """Print a marker body, check a marker, or print the GPU-process-hours."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) in {3, 4}:
        try:
            require_marker(
                marker=sys.argv[2],  # ty: ignore[invalid-argument-type]
                script=sys.argv[3] if len(sys.argv) == 4 else None,
            )
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
    elif command == "hours":
        print(f"{gpu_hours():.3f}")
    else:
        print(
            "usage: e00757_common.py hashes | require MARKER [SCRIPT] | hours",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
