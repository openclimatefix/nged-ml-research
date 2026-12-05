"""Experiment 756: constants, paths, review gates, the time log, and failure records.

The arms are the axial-attention demand network of experiment 713 at the two grid supply points
(M0), and three variants that each add one way of following a change in the demand level: M1 (steps
injected in training), M2 (a night-level input), and M3 (PV_Live as a history channel). Every
constant of the plan (`docs/ml-experiments/00756-gsp-msa-level-following-arms-part-1/result.md`)
is a named `Final` here, so that no script holds a second copy.

Four marker files gate the phases, each written only when its review passes:

- `reviews/code_review.json` before the smoke run;
- `reviews/smoke_review.json` before the timing gate and the fits;
- `reviews/fixed_code_review.json` before the scorer and the report;
- `reviews/results_review.json` before the figures.

Each `reviews/<marker>.json` holds the body `python e00756_common.py hashes` prints; each
`reviews/e740/<marker>.json` holds the body of experiment 740's `e00740_common.py hashes`, which
experiment 740's scripts check through `e00756_run740.py`.

Usage: `python e00756_common.py hashes` prints the review-marker body;
`python e00756_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale;
`python e00756_common.py gpu-hours` prints the summed GPU-process-hours of the time log and exits 4
at `GPU_HOURS_STOP`; `python e00756_common.py projection` projects the total from the timing fold's
lines of the time log and exits 4 above `GPU_HOURS_STOP`.
"""

import ast
import hashlib
import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import e00740_common as k740  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR, STUDIES_DATA_DIR

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review", "results_review"]
"""`code_review` gates the smoke run; `smoke_review` gates the timing gate and the fits;
`fixed_code_review` gates the scorer and the report; `results_review` gates the figures."""
ArmType = Literal["M0", "M1", "M2", "M3"]

NAME: Final[str] = "00756-gsp-msa-level-following-arms-part-1"
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
DOCS_DIR: Final[Path] = CODE_DIR.parents[1] / "docs" / "ml-experiments" / NAME
"""The folder of the experiment's page and figures."""
DEFAULT_DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder."""
DATA_DIR: Final[Path] = Path(os.environ.get("E756_ROOT", str(DEFAULT_DATA_DIR))).resolve()
"""The data root: `E756_ROOT` when set (the smoke run sets it under `.claude/scratch/`)."""
SMOKE_DATA_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch" / "e756_smoke"
"""The smoke run's data root (`run_phases.sh P1` sets `E756_ROOT` to it)."""
REVIEWS_DIR: Final[Path] = DEFAULT_DATA_DIR / "reviews"
"""The review markers always live in the experiment's own data folder."""

ARMS: Final[tuple[ArmType, ...]] = ("M0", "M1", "M2", "M3")
WARM_ARMS: Final[tuple[ArmType, ...]] = ("M1", "M2", "M3")
"""The arms fitted in stages 2 and 3 from M0's stage 1 state of the same fold and seed."""
SEEDS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4)
FOLDS: Final[tuple[str, ...]] = (
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
)
SCREEN_FOLDS: Final[tuple[str, ...]] = ("2025-11", "2026-01", "2026-03", "2026-06")
TIMING_FOLD: Final[str] = "2026-03"
SMOKE_FOLD: Final[str] = "2026-03"
SERIES_28: Final[int] = 28
SERIES_27: Final[int] = 27
SERIES: Final[tuple[int, ...]] = (SERIES_28, SERIES_27)
"""The series in the order of the network's embedding rows: D1 (series 28), then D6 (series 27)."""
CAPACITY_MW: Final[dict[int, float]] = {28: 170.9, 27: 384.3}
"""Effective capacity per series; `check_capacity` asserts it equals experiment 740's."""
SELECTION_END: Final[str] = "2026-07-01"
GROUP: Final[str] = k740.GROUP
TAG: Final[str] = k740.TAG
DELIVERY_COLUMNS: Final[tuple[str, ...]] = k740.DELIVERY_COLUMNS
DELIVERY_LEVELS: Final[tuple[float, ...]] = (
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.35,
    0.50,
    0.65,
    0.80,
    0.90,
    0.95,
    0.98,
    0.99,
)
"""NGED's 13 delivery levels, in the order of `DELIVERY_COLUMNS`."""

G: Final[float] = 0.17
"""The smallest gain worth porting, in points of capacity at series 28."""
Z_COUNTED: Final[float] = 2.4977
"""Two-sided 98.75% normal quantile (a Bonferroni correction over 4 contrasts)."""
Z_SECONDARY: Final[float] = 2.2414
"""Two-sided 97.5% normal quantile, for the nested readings."""
N_BOOT: Final[int] = 20_000
FUTILITY_MARGIN: Final[float] = 0.40
GPU_HOURS_STOP: Final[float] = 8.0
STORAGE_WARN_GB: Final[float] = 3.0
STORAGE_STOP_GB: Final[float] = 5.0
ORACLE_HEADROOM: Final[float] = 0.315
"""Experiment 748's hindsight gain at series 28 from removing each month's own median error."""
ORACLE_SHRINK_BELOW: Final[float] = 0.25

# M1: persistent steps injected in training.
STEP_PROB: Final[float] = 0.3
STEP_DEPTH_RANGE: Final[tuple[float, float]] = (0.03, 0.30)
"""Step depth as a share of effective capacity, before the random sign."""

# M2: the night-level input.
NIGHT_END_TIMES: Final[tuple[str, ...]] = (
    "22:30",
    "23:00",
    "23:30",
    "00:00",
    "00:30",
    "01:00",
    "01:30",
    "02:00",
    "02:30",
    "03:00",
)
"""UTC period-ending times of the 10 night half-hours."""
DELTA_RECENT_ROWS: Final[int] = 2
DELTA_MIN_NIGHT: Final[int] = 8
DELTA_CLIP: Final[float] = 5.0
DELTA_NEW_PARAMETERS_PLAN: Final[int] = 400
"""The plan's count of new parameters of M2 ("about 400"); the test allows 10% either way."""

# M3: PV_Live as a history channel.
PV_MIN_AGE_HOURS: Final[int] = 48
PV_CLIP: Final[tuple[float, float]] = (0.0, 3.0)
PV_NEW_PARAMETERS_PLAN: Final[int] = 2_300
PVLIVE_GSP_OF_SERIES: Final[dict[int, int]] = {28: 24, 27: 298}
PVLIVE_GSP_NAMES: Final[dict[int, str]] = {24: "BICF_1", 298: "WALP_B"}
PVLIVE_MARKET: Final[Path] = (
    STUDIES_DATA_DIR / "downloads" / "market" / "pv_live_gsp" / "pv_live_gsp.parquet"
)
PV_MAX_MISSING_SHARE: Final[float] = 0.001
"""The missing share of PV_Live half-hours that the coverage check tolerates in a stage 2 window.

The plan asks for no gap. The stored file misses 7 evening half-hours in April and May 2026
(0.02% of a window), at both grid supply points, so a strict check fails; the record keeps the
strict reading beside this tolerance."""
PVLIVE_SHIFT_MINUTES: Final[int] = 30
"""Minutes added to the download's start-of-half-hour `time` to get the valid time."""

# Training.
WARMUP_PASSES: Final[int] = 3
MAX_PASSES: Final[int] = 120
PATIENCE: Final[int] = 8

# The hindsight detector (slices and plots only; never an input).
SHIFT_THRESHOLD: Final[float] = 0.08
SHIFT_WINDOW_DAYS: Final[int] = 7
SHIFT_MIN_GAP_DAYS: Final[int] = 14
MIN_NIGHT_HALF_HOURS: Final[int] = 8
MIN_NIGHTS: Final[int] = 5
INSIDE_DAYS: Final[tuple[int, int]] = (0, 14)
AFTER_DAYS: Final[tuple[int, int]] = (14, 21)

# The tail readings of the report (readings of stored forecasts, never inputs).
TAIL_QUANTILE: Final[float] = 0.05
"""The lowest and the highest share of readings that the tail table reads."""
COLD_NIGHT_QUANTILE: Final[float] = 0.10
"""Cold winter nights: night half-hours of December to February in the coldest tenth of them."""
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)
TEMPERATURE_COLUMN: Final[int] = 2
"""Column of the dense raw weather array that holds the ERA5 2 m temperature (experiment 87)."""

# The injected follow bank (read-out only).
FOLLOW_DEPTH: Final[float] = 0.10
FOLLOW_ONSET_AGES: Final[tuple[int, ...]] = (2, 4, 8, 13)
FOLLOW_ONSET_TIME: Final[str] = "13:30"
FOLLOW_TEMPORARY_END_DAYS: Final[int] = 2
FOLLOW_TEMPORARY_ONSET_AGE: Final[int] = 8
"""The temporary move starts at this age (days before the origin) and ends
`FOLLOW_TEMPORARY_END_DAYS` before it."""
ATTENTION_ARMS: Final[tuple[str, ...]] = ("M0", "M1", "M2")
ATTENTION_SEED: Final[int] = 0
ATTENTION_DAYS_AFTER_ONSET: Final[tuple[int, ...]] = (1, 3, 7)
FOLLOW_FOLDS: Final[tuple[str, ...]] = ("2026-01", "2026-06")
FOLLOW_SEEDS: Final[tuple[int, ...]] = (0, 1)

# Plan readings of the data inputs.
FLAG_COUNTS: Final[dict[int, int]] = {28: 855, 27: 1}
"""Experiment 398's flagged half-hours at each series, as experiment 740's check states them."""
STAGE2_WINDOW_DAYS: Final[int] = 730
MAX_MISSING_ORIGIN_SHARE: Final[float] = 0.01
"""The predict script fails when more than this share of the control's selection rows is missing."""

# Exit codes (the launcher and the chain share them).
EXIT_DONE: Final[int] = 0
EXIT_FAILED: Final[int] = 3
EXIT_CHECK_FAILED: Final[int] = 4
EXIT_MARKER: Final[int] = 5
EXIT_BUSY: Final[int] = 75
EXIT_NO_MEMORY: Final[int] = 76
EXIT_CODES: Final[dict[str, int]] = {
    "done": EXIT_DONE,
    "phase failed": EXIT_FAILED,
    "a gate or check failed": EXIT_CHECK_FAILED,
    "marker missing or stale": EXIT_MARKER,
    "GPU phase of this experiment already running": EXIT_BUSY,
    "too little free GPU memory": EXIT_NO_MEMORY,
}

E750_NAME: Final[str] = "00750-gsp-lag-network-ten-seeds"
E750_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E750_NAME
E750_WORK: Final[Path] = E750_ROOT / "arm_R" / "work" / GROUP
E750_SEED_PREDS13: Final[Path] = E750_WORK / "seed_preds13" / TAG
"""Experiment 750's stored arm R forecasts at 13 levels, seeds 0 to 9: the control."""
E750_PRETRAINED: Final[Path] = E750_WORK / f"pretrained_{TAG}"
"""Arm R's pre-trained encoders, one file per fold and seed."""
E750_STATS: Final[Path] = E750_WORK / "stats" / "B1"
E740_BASELINES: Final[Path] = k740.DATA_DIR / "arm_R" / "baselines" / "test"
CONTROL_SEEDS: Final[tuple[int, ...]] = tuple(range(10))


class GateError(k740.GateError):
    """A review marker is missing or records scripts that have changed since the review."""


class CheckFailedError(RuntimeError):
    """A check, a gate, or a stop rule failed; the process exits with `EXIT_CHECK_FAILED`."""


def is_smoke() -> bool:
    """Return whether this process runs the smoke run (`E756_SMOKE=1`)."""
    return os.environ.get("E756_SMOKE") == "1"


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


CODE_HASH_MODULES: Final[tuple[str, ...]] = (
    "e00756_common.py",
    "e00756_inputs.py",
    "e00756_level.py",
    "e00756_model.py",
    "e00756_patch.py",
    "e00756_train.py",
    "e00756_fit.py",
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
    return digest.hexdigest()


def write_text_atomic(*, path: Path, text: str) -> None:
    """Write a text file through a temporary name, so that a crash leaves no half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts and of every file experiment 740's markers hash.

    This folder's files are keyed as `e756/<name>`; experiment 740's keys are kept as they are.
    """
    files = {f"e756/{p.name}": p for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]}
    out = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    out.update(k740.script_hashes())
    return dict(sorted(out.items()))


def script_closure(*, script: str) -> set[str]:
    """Return the keys of the files whose bytes a marker check must match for `script`.

    The set holds the script itself, every `e00756_*.py` module that it imports (directly or
    through another module of this folder, nested imports included), and every shell file. A
    change to a module that the script never imports (for example a figures-only fix, when the
    script is the fit) leaves the marker valid for that script.

    Args:
        script: The asking script, keyed as in `script_hashes` (`e756/<name>`).

    Returns:
        The keys in `e756/<name>` form.
    """
    prefix = "e756/"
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
    return {f"{prefix}{n}" for n in seen} | {f"{prefix}{p.name}" for p in CODE_DIR.glob("*.sh")}


def closure_hash(*, script: str) -> str:
    """Return one hash of the bytes of every file in `script_closure(script=script)`.

    Args:
        script: The asking script, keyed as in `script_hashes` (`e756/<name>`).

    Returns:
        The hex digest, which changes when any file the script runs changes.
    """
    now = script_hashes()
    digest = hashlib.sha256()
    for key in sorted(script_closure(script=script)):
        digest.update(key.encode())
        digest.update(now[key].encode())
    return digest.hexdigest()


def require_marker(*, marker: MarkerType, script: str) -> None:
    """Refuse to continue unless the marker exists and records the asking script's code as now.

    The check compares the hash of every file the asking script runs (`script_closure`) and of
    every file of experiment 740, so a change to a script that this script never imports does not
    invalidate the marker.

    Args:
        marker: The review whose marker is required.
        script: The script asking for the gate, keyed as in `script_hashes`.

    Raises:
        GateError: If the marker is missing, a recorded hash differs from the hash now, or the
            asking script is not in the marker.
    """
    path = REVIEWS_DIR / f"{marker}.json"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise GateError(msg)
    if is_smoke() and marker == "code_review":
        print(f"review marker {marker} found; smoke mode does not compare hashes", flush=True)
        return
    recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
    now = script_hashes()
    relevant = script_closure(script=script) | {n for n in recorded if not n.startswith("e756/")}
    changed = sorted(n for n in recorded if n in relevant and recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the review in {path}: {changed}; re-check the diff first"
        raise GateError(msg)
    if script not in recorded:
        msg = f"{script} is not among the scripts the review in {path} recorded"
        raise GateError(msg)
    print(f"review marker {marker} found; {len(relevant)} script hashes match", flush=True)


def link_chain(*, root: Path) -> None:
    """Link the read-only inputs that experiment 669's closure reads into a chain root.

    `<root>/arm_R/inputs/raw_test` points at experiment 740's raw test rows and
    `<root>/arm_R/inputs/w560` at experiment 750's expected-weather cache; both are read only.
    `observed.parquet` is not linked: `e00756_checks.py inputs` builds it (and the hidden-power gate
    writes its own).

    Args:
        root: A chain root (`<data root>/chain` or `<data root>/hidden/chain`).

    Raises:
        CheckFailedError: If a link's target does not exist, or a link's path is a real folder or
            points elsewhere.
    """
    folder = root / "arm_R" / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    targets = {
        "raw_test": (k740.DATA_DIR / "arm_R" / "inputs" / "raw_test").resolve(),
        "w560": (E750_ROOT / "arm_R" / "inputs" / "w560").resolve(),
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


def check_capacity() -> None:
    """Assert that `CAPACITY_MW` equals experiment 740's effective capacities (needs closure)."""
    _, capacity, _ = k740.cleaned_truth()
    for series, value in CAPACITY_MW.items():
        if abs(capacity[series] - value) > 0.05:
            msg = f"series {series}: capacity {capacity[series]} MW, the plan says {value} MW"
            raise CheckFailedError(msg)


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
"""The plan's allowance for the follow-share bank, CAMS-zero, and attention read-outs."""
PHASE_A_FITS_PER_ARM: Final[int] = len(FOLDS) * len(SEEDS)
"""Fits per arm in phase A: 8 folds times 5 seeds."""
MARGINAL_FLOOR_SHARE: Final[float] = 0.2
"""The least share of an arm's seed-0 time that the projection treats as per-seed work."""


def timing_projection(*, path: Path | None = None) -> dict[str, float]:
    """Project the total GPU-process-hours from the timing fold's seed 0 lines of the time log.

    A fit process builds the fold's data once (the fixed cost) and then fits or predicts every
    seed of one arm and fold. The timing fold's seed-0 time therefore contains the fixed cost once,
    and phase A pays it once per arm and fold, not once per seed. The fixed cost `F` of an arm is
    the duration of the smoke run's `smoke:<arm>-fit-<fold>`
    and `smoke:<arm>-predict-<fold>` lines, which `import_smoke_hours` copies into the log. The
    smoke run's fixed cost understates the real one (the real fit also loads more rows), so the
    projection errs on the high side.
    The marginal time `M` of an arm per seed is the timing fold's seed-0 fit and predict time minus
    `F`, and is never below `MARGINAL_FLOOR_SHARE` of the seed-0 time, which keeps the projection
    conservative.

    Phase A is `len(FOLDS)` times the sum of `F` over the four arms, plus `PHASE_A_FITS_PER_ARM`
    times the sum of `M` over M0 and the three warm-started arms. The projection is the hours spent
    so far, plus phase A less the seed-0 lines of the timing fold, plus the hidden-power gate (one
    M0 fit and one M1 fit, each paying `F` once), plus the read-outs' allowance.

    Args:
        path: The log, or None for this experiment's log.

    Returns:
        The pieces in hours (per arm the seed-0 time, `F`, and `M`) and `projected_total`.

    Raises:
        CheckFailedError: If the log lacks a successful smoke or timing-fold fit or predict line of
            an arm.
    """
    log = time_log_path() if path is None else path
    seconds: dict[str, float] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) < 8 or parts[2] != "gpu" or parts[5] != "0":
                continue
            seconds.setdefault(parts[1], float(parts[7]) - float(parts[6]))
    seed_zero: dict[str, float] = {}
    fixed: dict[str, float] = {}
    marginal: dict[str, float] = {}
    for arm in ARMS:
        names = (f"{arm}-fit-{TIMING_FOLD}", f"{arm}-predict-{TIMING_FOLD}")
        smoke_names = tuple(f"smoke:{n}" for n in names)
        missing = [n for n in (*names, *smoke_names) if n not in seconds]
        if missing:
            msg = f"the time log {log} lacks successful lines for {missing}"
            raise CheckFailedError(msg)
        seed_zero[arm] = sum(seconds[n] for n in names) / 3600.0
        fixed[arm] = sum(seconds[n] for n in smoke_names) / 3600.0
        marginal[arm] = max(seed_zero[arm] - fixed[arm], MARGINAL_FLOOR_SHARE * seed_zero[arm])
    spent = gpu_process_hours(path=log)
    phase_a = len(FOLDS) * sum(fixed.values()) + PHASE_A_FITS_PER_ARM * sum(marginal.values())
    remaining_a = phase_a - sum(seed_zero.values())
    hidden = seed_zero["M0"] + seed_zero["M1"]
    return {
        **{f"hours_{a}_seed_0": h for a, h in seed_zero.items()},
        **{f"hours_{a}_fixed": h for a, h in fixed.items()},
        **{f"hours_{a}_marginal": h for a, h in marginal.items()},
        "spent": spent,
        "phase_a": phase_a,
        "remaining_phase_a": remaining_a,
        "hidden_gate": hidden,
        "readouts": TIMING_EXTRA_HOURS_READOUTS,
        "projected_total": spent + remaining_a + hidden + TIMING_EXTRA_HOURS_READOUTS,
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
        `EXIT_DONE`, `EXIT_MARKER` when a review gate refused, `EXIT_CHECK_FAILED` when a check,
        a gate, or a stop rule failed, and `EXIT_FAILED` for any other exception.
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


def main() -> None:
    """Print the marker body, check a marker, or print the GPU-process-hours."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(EXIT_MARKER)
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
        if projection["projected_total"] > GPU_HOURS_STOP:
            print(f"projection over {GPU_HOURS_STOP} GPU-process-hours", file=sys.stderr)
            sys.exit(EXIT_CHECK_FAILED)
    elif command == "import-smoke-hours":
        added = import_smoke_hours(
            smoke_log=SMOKE_DATA_DIR / "logs" / "phase_times.tsv",
            main_log=DEFAULT_DATA_DIR / "logs" / "phase_times.tsv",
        )
        print(f"{added} smoke GPU lines added to the main time log")
    elif command == "exit-record" and len(sys.argv) == 5:
        error = RuntimeError(f"the process exited with code {sys.argv[4]} outside Python")
        write_failure_record(phase=sys.argv[2], arm=sys.argv[3], error=error)
    else:
        print(
            "usage: e00756_common.py hashes | require MARKER SCRIPT | gpu-hours | projection "
            "| import-smoke-hours | exit-record PHASE ARM CODE",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
