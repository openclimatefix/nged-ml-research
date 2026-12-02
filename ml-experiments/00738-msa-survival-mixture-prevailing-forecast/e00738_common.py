# ruff: noqa: E501
"""Constants, paths, and small file helpers shared by the scripts of experiment 738.

Nothing here reads private data. Every file the experiment writes goes under `OUT`, which is
`data/ml-experiments/00738-msa-survival-mixture-prevailing-forecast/` unless the environment
variable `E00738_OUT` names another folder (the smoke test and the unit tests use a scratch folder).
Experiment 713's folder is only ever read.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Final

from studies.sources import ML_EXPERIMENTS_DATA_DIR

FOLDER: Final[str] = "00738-msa-survival-mixture-prevailing-forecast"
EXPERIMENT_ID: Final[int] = 738


def _output_folder() -> Path:
    """Return the experiment's output folder, refusing an override that is not a scratch folder.

    Returns:
        `E00738_OUT` when set (and `E00738_SCRATCH=1` or a `scratch` path component allows it),
        otherwise the experiment's folder under the shared data folder.

    Raises:
        RuntimeError: When `E00738_OUT` is set to a path that is not marked as a scratch folder.
    """
    override = os.environ.get("E00738_OUT")
    if override is None:
        return ML_EXPERIMENTS_DATA_DIR / FOLDER
    path = Path(override)
    if os.environ.get("E00738_SCRATCH") != "1" and "scratch" not in path.parts:
        msg = f"E00738_OUT={override} is not a scratch folder (set E00738_SCRATCH=1 to allow it)"
        raise RuntimeError(msg)
    return path


OUT: Final[Path] = _output_folder()
"""The only folder this experiment writes to."""
REAL_OUT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / FOLDER
"""The experiment's folder under the shared data folder. The smoke stages read the review marker
from here and write `smoke.ok` here; they write nothing else here."""


def is_scratch(*, out: Path | None = None) -> bool:
    """Return whether the output folder is a scratch folder.

    Args:
        out: The folder to test (`OUT` by default).

    Returns:
        True when `E00738_SCRATCH=1` or the path has a `scratch` component.
    """
    path = out if out is not None else OUT
    return os.environ.get("E00738_SCRATCH") == "1" or "scratch" in path.parts


# --- Read-only inputs: experiment 713 ----------------------------------------------------------
NAME_713: Final[str] = "00713-msa-axial-attention-demand-network-part-1"
ROOT_713: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME_713
"""Experiment 713's data folder. This experiment reads its stored states and forecasts, never
writes."""
CODE_HASH_713: Final[str] = "e85b84e2ea04b3cb"
"""`e00713_arms.code_hash()` that the stored `M1` fits carry (frozen checkout `7c29114a8`)."""
ROW_SET_ID: Final[str] = "backtest_2025_11_to_2026_06_daily_12utc_before_holdout"

# --- Arms, folds, seeds ------------------------------------------------------------------------
ARM_M1: Final[str] = "M1"
ARM_W0: Final[str] = "W0"
HEAD_ARMS: Final[tuple[str, ...]] = ("LP", "LD", "LM", "LR")
"""Frozen `M1` plus a level head: full persistence, decay, mixture, and mixture with learned
hazards."""
SURVIVAL_ARMS: Final[tuple[str, ...]] = ("LD", "LM", "LR")
"""The candidates for S*, in the order that breaks a tie (the simpler arm first)."""
FIT_ARMS: Final[tuple[str, ...]] = (ARM_W0, *HEAD_ARMS)
ALL_ARMS: Final[tuple[str, ...]] = (ARM_M1, *FIT_ARMS)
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
OTHER_FOLDS: Final[tuple[str, ...]] = tuple(m for m in FOLDS if m not in SCREEN_FOLDS)
SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
SCREEN_SEED: Final[int] = 0
SIX_MW: Final[tuple[str, ...]] = ("D5", "D9", "D10", "D11", "D14", "D16")
EIGHT_MVA: Final[tuple[str, ...]] = ("D2", "D3", "D4", "D8", "D12", "D19", "D21", "D22")
REPORT_ONLY_PRIMARIES: Final[tuple[str, ...]] = ("D15", "D18")
NEVER_DRAWN: Final[str] = "D8"
"""The Primary whose real series is never drawn in a published plot."""

# --- Thresholds and decision rule --------------------------------------------------------------
N1_THRESHOLD: Final[float] = -0.05
N3_THRESHOLD: Final[float] = -0.03
V1_FAIL: Final[float] = 0.02
V2_FLAG: Final[float] = 0.10
Q_VALUES: Final[tuple[float, ...]] = (0.0145, 0.02, 0.04)
Q_MAIN: Final[float] = 0.02
"""The share of real rows that lie in a shift that started within the 14 history days (the visible
in-force share q_v). It is the logged-event share of experiment 713's protocol file, 0.025, times 0.83,
the share of the in-force hours of the 66 hand-filtered transfers that lies within 14 days of the
onset, rounded to 0.02. `Q_VALUES` are the report-only historical sensitivities. They come from an in-force share of
0.05 that the plan review assumed and Amendment 4 replaced by 0.025: 0.0145 is 0.05 times at most
0.29 (the share of the in-force rows of the injected training worlds within 15 days of the onset),
and 0.04 is 0.05 times 0.83."""
VISIBLE_DAYS: Final[float] = 14.0
"""A shift is visible when its onset lies less than this many days before the origin."""
OBSERVABLE_DAYS: Final[float] = 3.0
"""A shift is observable in the history from this age: the newest history row is 2 days old, so a
shift younger than 3 days has changed no history row."""
VISIBLE_SLICE: Final[str] = "in_force_visible"
OLDER_SLICE: Final[str] = "in_force_older"
"""The two slices of the in-force rows: visible shifts carry every contrast and threshold, and older
shifts are report-only."""
TIE_MARGIN: Final[float] = 0.10
N_BONFERRONI: Final[int] = 3
LEVEL_BONFERRONI: Final[float] = 100.0 * (1.0 - 0.05 / N_BONFERRONI)
"""98.33 percent: the level of the interval of N1, N3, and C2."""
LEVEL_PLAIN: Final[float] = 95.0
N_RESAMPLES: Final[int] = 100_000
NO_SHIFT_BAND: Final[float] = 0.05
"""N1 is `not supported` when its t interval lies inside plus or minus this."""
DEPARTURE_POINTS: Final[float] = 0.5
"""Points of capacity by which S*'s median departs from `M1`'s on real event-free rows."""
LEAD_BAND_HOURS: Final[tuple[float, float]] = (24.0, 240.0)
"""Scored leads: low inclusive, high exclusive, in hours after the 12:00 UTC contract origin."""
AGE_BANDS: Final[tuple[tuple[str, float, float], ...]] = (
    ("under_10", 0.0, 10.0),
    ("over_10", 10.0, 1e9),
    ("over_15", 15.0, 1e9),
)
"""Age bands of C1 to C3: name, lower bound (inclusive) and upper bound (exclusive) in days."""
A1_BANDS: Final[tuple[tuple[str, float, float], ...]] = (
    ("0-2", 0.0, 3.0),
    ("3-5", 3.0, 6.0),
    ("6-10", 6.0, 11.0),
    ("11-15", 11.0, 16.0),
    ("over 15", 16.0, 1e9),
)
N_TRAIN_LEADS: Final[int] = 14
"""The lead days (zero-based 0 to 13) that the head fits train on."""
AGE_CLASSES: Final[tuple[str, ...]] = ("none", "0-2", "3-5", "6-10", "11-13", "14plus")
"""The classes of the age head: no shift in force, then the true age of the in-force shift in days.
The classes `0-2` to `11-13` are visible (age under 14 days) and `14plus` is older."""
AGE_CLASS_EDGES: Final[tuple[float, ...]] = (3.0, 6.0, 11.0, 14.0)
"""Upper edges (exclusive) of the classes `0-2`, `3-5`, `6-10`, and `11-13`, in days."""
AGE_CLASS_DAYS: Final[tuple[float, ...]] = (1.0, 4.0, 8.0, 12.0, 21.0)
"""The age at which the survival ratio is read for each in-force class (`0-2` to `14plus`). The
`14plus` age of 21 days is the first multiple of 7 days above the 14-day edge and below the 28 days at
which the long shifts of the generator start."""
N_AGE_CLASSES: Final[int] = 6
N_SOFT: Final[int] = 4
"""The soft inputs: the signed deviation of the newest 1, 3, and 7 history row means from the
reference level (in noise units), and the share of the 14 rows that A1 flags at its default threshold."""
AGE_LOSS_WEIGHT: Final[float] = 1.0
"""Weight of the age head's cross-entropy against the mixture likelihood, which is one per token."""
AGE_CLASS_WEIGHT_POWER: Final[float] = 0.5
"""Class weights are the inverse class frequency to this power, scaled to mean one."""
AGE_FALSE_ALARM_MAX: Final[float] = 0.05
"""AH3: the largest share of real training rows with a probability of a visible shift above 0.5."""
AGE_FOLD_FALSE_ALARM_MAX: Final[float] = 0.10
"""AH3 per fold: the largest share in any one fold."""
AGE_MAE_MAX_DAYS: Final[float] = 2.5
"""AH1: the largest mean absolute age error (days) on visible shifts of 3 to 13 days and depth 2 noise
units or more. A1 erred by 1.0 to 2.1 days where it saw a shift, and a constant age errs by about 3.5."""
AGE_AUC_MIN: Final[float] = 0.88
"""AH2: the smallest area under the ROC curve of the probability of a visible shift on those shifts
against the real training rows. The hand-made soft score reached 0.89 pooled."""
AGE_MIN_DEPTH_NOISE: Final[float] = 2.0
"""Shifts below this depth in noise units are reported and not required: the hand-made soft score
reached 0.55 and 0.66 below 2 noise units."""
SEPARABLE_MASS: Final[float] = 0.90
"""The share of the depth-weighted mass of the injected shifts that lies at 2 noise units or more:
(0.50 - 0.0738) / (0.50 - 0.03) = 0.91, with 0.0738 = 2 x the noise unit 0.2511 x the median standard
deviation 0.147 of the Primaries, for a log-uniform depth between 0.03 and 0.50 of capacity."""
CURVE_ERROR_MAX: Final[float] = 0.05
CURVE_ERROR_DAYS: Final[tuple[float, ...]] = (1.0, 3.0, 7.0, 14.0, 28.0, 56.0)
STRATUM_TOLERANCE: Final[float] = 0.03
STRATUM_TOLERANCE_END: Final[float] = 0.01
EXPECTED_SHARES: Final[dict[str, float]] = {
    "far": 0.38,
    "middle": 0.10,
    "near": 0.015,
    "ended_24h": 0.015,
    "ended_1_7": 0.088,
    "event_free": 0.29,
    "onset_ahead": 0.10,
}
"""The stratum shares of the scored rows: origins on days 0 to 29, leads of 1 to 10 days."""
EXPECTED_SHARES_LEAD_10: Final[dict[str, float]] = {"event_free": 0.225, "onset_ahead": 0.17}
"""The two shares that differ when every row sits at a lead of 10 days."""

# --- Fits --------------------------------------------------------------------------------------
HEAD_LR: Final[float] = 1e-3
PASS_CAP: Final[int] = 60
PATIENCE: Final[int] = 8
REMEDY_PASS_CAP: Final[int] = 120
REMEDY_PATIENCE: Final[int] = 15
LEVEL_DEPTH_LIMIT: Final[float] = 0.7
"""Largest depth of the level term, in shares of capacity (covers experiment 650's 0.65)."""
N_HAZARDS: Final[int] = 10
HAZARD_OFFSET: Final[float] = 3.0
SURVIVAL_FLOOR: Final[float] = 1e-3
"""Floor on S(age) in the denominator of the survival ratio."""
HIDDEN: Final[int] = 64
N_HISTORY: Final[int] = 14
MIN_AGE_DAYS: Final[int] = 2
"""The newest history row is 2 days old at the contract origin."""
A1_Z: Final[float] = 2.0
"""A1's default detection threshold in noise units, used by the soft inputs and the diagnostic."""
A1_Z_GRID: Final[tuple[float, ...]] = tuple(2.0 + 0.25 * i for i in range(41))
"""The thresholds of the A1 diagnostic, 2.0 to 12.0 noise units (report only)."""
HOLDOUT_START_US: Final[int] = 1_782_864_000_000_000
"""2026-07-01 00:00 UTC in microseconds. No valid time on or after it is forecast or scored."""
A1_MIN_REFERENCE_ROWS: Final[int] = 3
MAD_TO_SD: Final[float] = 1.4826

# --- Worlds ------------------------------------------------------------------------------------
GAP_MEAN_DAYS: Final[float] = 118.0
BURN_IN_DAYS: Final[int] = 112
TRAIN_SHARE_EXPECTED: Final[float] = 0.25
SCORING_TRAIN_PASSES: Final[int] = 12
SCORING_HELD_PASSES: Final[int] = 4
HELD_FIRST: Final[int] = 200
SEED_SPACE_TRAIN: Final[int] = 7381
SEED_SPACE_VALID: Final[int] = 7382
SEED_SPACE_RESAMPLED: Final[int] = 7383
SEED_SPACE_650: Final[int] = 650
"""The first element of the seed key of experiment 650's generator, which the scoring worlds use."""
REAL_TRANSFERS: Final[int] = 66
REAL_SUBDAY_SHARE: Final[float] = 31 / 66

# --- Budget and the run ------------------------------------------------------------------------
STOP_GPU_HOURS: Final[float] = 7.0
STOP_CPU_HOURS: Final[float] = 12.0
BUDGET_MARKER: Final[str] = "budget_extended.ok"
EXIT_FAILED: Final[int] = 3
"""Exit code of a failed task or stage (the launcher's refusal uses another code)."""
EXIT_CHAIN_FAILED: Final[int] = 5
"""Exit code of a failed chain, and of the gate's second failure."""
EXIT_GPU_BUSY: Final[int] = 75
"""Exit code of a launcher that finds the GPU busy (no job started)."""
EXIT_REMEDY: Final[int] = 6
"""Exit code of the gate's first failure: the remedy flag is set and `gate-remedy` runs next."""
EXIT_BAD_CALL: Final[int] = 64
"""Exit code of a refused call, such as several workers on a GPU stage."""
EXIT_REMEDY_CRASH: Final[int] = 7
"""Exit code of a crash inside `gate-remedy` (a stale recipe, a missing forecast). A second gate
failure is code 5."""
GPU_BACKOFF_SECONDS: Final[int] = 300
MAX_GPU_WAIT_SECONDS: Final[int] = 7200
"""One chain waits at most 2 hours in all for another session's GPU process, then exits with 75."""
MEMORY_MAX_GB: Final[int] = 16


def atomic_json(*, obj: object, path: Path) -> None:
    """Write a JSON file under a temporary name and rename it.

    Args:
        obj: The JSON-serialisable object.
        path: The final path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.rename(path)


def sha256_of(*, path: Path) -> str:
    """Return the hex SHA-256 of a file.

    Args:
        path: The file.

    Returns:
        The digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def time_log(*, stage: str, task: str, start: float, device: str, out: Path | None = None) -> None:
    """Append one line (stage, task, device, start, end) to the per-phase time log.

    Args:
        stage: The phase, such as `fit`.
        task: The task's name.
        start: The task's start, from `time.time()`.
        device: `cpu` or `gpu`.
        out: The folder that holds the log (`OUT` by default).
    """
    stamp = "%FT%T"
    begin, end = (time.strftime(stamp, time.gmtime(v)) for v in (start, time.time()))
    folder = out if out is not None else OUT
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "time_log.csv").open("a") as f:
        f.write(f"{stage},{task},{device},{begin},{end}\n")


def fit_paths(*, arm: str, month: str, seed: int, out: Path | None = None) -> dict[str, Path]:
    """Return the state, log, and done-marker paths of one fit.

    Args:
        arm: The arm.
        month: The fold month.
        seed: The seed.
        out: The output folder (`OUT` by default).

    Returns:
        The paths under `networks/`, `fits/`, and `done/`.
    """
    root = out if out is not None else OUT
    stem = f"{month}_s{seed}"
    return {
        "state": root / "networks" / arm / f"{stem}.pt",
        "log": root / "fits" / arm / f"{stem}.json",
        "done": root / "done" / f"fit_{arm}_{stem}.ok",
    }


def month_index(*, month: str) -> int:
    """Return the zero-based index of a fold month in `FOLDS`.

    Args:
        month: A fold month such as `2025-11`.

    Returns:
        The index.
    """
    return FOLDS.index(month)


# --- The grid of experiment 713 (guarded by a test against `e00713_layout`) ---------------------
GRID_START_US: Final[int] = 1_567_296_000_000_000
STEP_US: Final[int] = 1_800_000_000
NATIVE_OFFSET_STEPS: Final[int] = 6
WORLDS: Final[tuple[str, ...]] = ("train_family", "held_out", "resampled", "real")
GROUP_OF_PRIMARY: Final[dict[str, tuple[str, ...]]] = {
    "all14": (*SIX_MW, *EIGHT_MVA),
    "six": SIX_MW,
    "eight": EIGHT_MVA,
    "eight_no_d8": tuple(p for p in EIGHT_MVA if p != NEVER_DRAWN),
    "short_history_two": REPORT_ONLY_PRIMARIES,
}


PASS_CAP_ENV: Final[str] = "E00738_PASS_CAP"
"""An environment variable that replaces the pass cap of every fit (the smoke test sets it to 1)."""


def pass_cap(*, remedy: bool, out: Path | None = None) -> int:
    """Return the cap on training passes of a fit.

    Args:
        remedy: Whether the gate's remedy applies (cap 120 instead of 60).
        out: The output folder whose scratch status decides whether the override is allowed
            (`OUT` by default).

    Returns:
        The value of `E00738_PASS_CAP` when set, else `REMEDY_PASS_CAP` or `PASS_CAP`.

    Raises:
        RuntimeError: When the variable is set and the output folder is not a scratch folder, so a
            stray exported variable cannot cut the passes of a real fit.
    """
    override = os.environ.get(PASS_CAP_ENV)
    if override is not None:
        if not is_scratch(out=out):
            msg = f"{PASS_CAP_ENV} is set, but the output folder is not a scratch folder"
            raise RuntimeError(msg)
        return int(override)
    return REMEDY_PASS_CAP if remedy else PASS_CAP


CUTS_FILE: Final[str] = "cuts.json"
"""The manager's cut list: `drop_ld` (no `LD` fits outside the 4 screen cells) and `seeds01` (no
seed 2)."""


def read_cuts(*, out: Path | None = None) -> dict[str, bool]:
    """Return the cut list the manager wrote, with both cuts false when there is none.

    Args:
        out: The output folder (`OUT` by default).

    Returns:
        A dict with the keys `drop_ld` and `seeds01`.
    """
    path = (out if out is not None else OUT) / CUTS_FILE
    spec = json.loads(path.read_text()) if path.exists() else {}
    return {"drop_ld": bool(spec.get("drop_ld")), "seeds01": bool(spec.get("seeds01"))}


def active_seeds(*, out: Path | None = None) -> tuple[int, ...]:
    """Return the seeds that are fitted, predicted, and scored after the cut list."""
    return (0, 1) if read_cuts(out=out)["seeds01"] else SEEDS


def arms_of(*, month: str, seed: int, out: Path | None = None) -> tuple[str, ...]:
    """Return the arms that exist for one fold and seed after the cut list.

    Args:
        month: The fold month.
        seed: The seed.
        out: The output folder (`OUT` by default).

    Returns:
        Every arm, except that `LD` exists only in the 4 screen cells when `drop_ld` is set.
    """
    in_screen = seed == SCREEN_SEED and month in SCREEN_FOLDS
    if read_cuts(out=out)["drop_ld"] and not in_screen:
        return tuple(a for a in ALL_ARMS if a != "LD")
    return ALL_ARMS
