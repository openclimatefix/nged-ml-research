# ruff: noqa: E501
"""Experiment 755: constants, paths, review markers, and the capacity-ratio column of the S-cap arms.

The S-cap arms refit experiment 753's arm S with one more input per row: the ratio
`r(o) = C(month_start(o)) / C(refit)` of a capacity path's value at the start of the row's origin
month to its value at the start of the fold's refit month. The network multiplies `r` into its
two solar columns. The three capacity paths (surrogate probe `probe`, convex fit `convex`, and
PV_Live `pvlive`) and the stale PV_Live path (`pvlive_stale`, PV_Live lagged 12 months) are rows of
`<755 data>/inputs/paths.parquet`, written by `e00755_paths.py`, with the columns `knot` (the
month start, UTC), `path`, `value` (the capacity in MW), `window_end`, and `source_max_time`.

Every script of this folder runs with `PYTHONPATH` holding the folders of experiments 753, 740,
669, 574, 510, and the closure of those (`source ml-experiments/00524*/env.sh` puts every
experiment folder on the path). `E755_ROOT` (default: this experiment's data folder) is the folder
that holds the arm folders, `inputs/`, `reviews/`, and `logs/`; a smoke run sets it to a scratch
folder under the repository's `.claude/scratch`.

Review markers are the files `<755 data>/reviews/<name>.ok` of `MARKERS`. A marker may hold JSON
with a `scripts` mapping from this folder's file names to SHA-256 hashes, which is compared with
the files as they are now; `paths_frozen.ok` holds the entering paths and the family-wise `z`.

Usage: `python e00755_scap_common.py hashes` prints a marker body; `python e00755_scap_common.py
require MARKER` exits 5 if the marker is missing or stale; `python e00755_scap_common.py hours`
prints the summed GPU-process-hours of the time log.
"""

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

import e00753_columns as columns753  # ty: ignore[unresolved-import]
import e00753_common as k753  # ty: ignore[unresolved-import]
import e00755_common as common755
import numpy as np
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ArmType = Literal["S1", "SP", "SV", "SL", "SQ"]
PathNameType = Literal["probe", "convex", "pvlive", "pvlive_stale"]
MarkerType = Literal[
    "plan_review", "code_review", "smoke_review", "paths_frozen", "second_review", "results_review"
]

NAME: Final[str] = "00755-gsp-pv-capacity-three-methods-and-s-cap-test"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
ROOT_ENV: Final[str] = "E755_ROOT"
SMOKE_ENV: Final[str] = "E755_SMOKE"

ARMS: Final[tuple[ArmType, ...]] = ("S1", "SP", "SV", "SL", "SQ")
FULL_ARMS: Final[tuple[ArmType, ...]] = ("SP", "SV", "SL", "SQ")
"""The arms scored against the control. S1 (the ratio held at 1) is the known-answer gate."""
PATH_OF_ARM: Final[dict[str, str | None]] = {
    "S1": None,
    "SP": "probe",
    "SV": "convex",
    "SL": "pvlive",
    "SQ": "pvlive_stale",
}
"""The path each arm reads; S1 reads none (`r` is 1 on every row)."""
CONTRAST_OF_ARM: Final[dict[str, str]] = {"SP": "CP", "SV": "CV", "SL": "CL"}
"""The three primary contrasts; SQ is descriptive and outside the family-wise count."""
ARM_OF_PATH: Final[dict[str, str]] = {v: k for k, v in PATH_OF_ARM.items() if v is not None}
CONTROL: Final[str] = "C"
"""The control's model name in the score tables: experiment 753's stored arm S, seeds 0 to 9."""
SOLAR_ARM_753: Final[str] = "S"

MONTHS: Final[tuple[str, ...]] = k753.MONTHS
SEEDS: Final[tuple[int, ...]] = k753.SEEDS
FIRST_SEEDS: Final[tuple[int, ...]] = k753.FIRST_SEEDS
REST_SEEDS: Final[tuple[int, ...]] = k753.REST_SEEDS
GATE_MONTHS: Final[tuple[str, ...]] = ("2025-12", "2026-06")
GATE_SEED: Final[int] = 0
GATE_TOLERANCE: Final[float] = 1e-3
GATE_LOOSE: Final[float] = 1e-4
TAG: Final[str] = k753.TAG
GROUP: Final[str] = k753.GROUP
SERIES: Final[tuple[int, ...]] = k753.SERIES
DELIVERY_COLUMNS: Final[tuple[str, ...]] = k753.DELIVERY_COLUMNS
DELIVERY_LEVELS: Final[tuple[float, ...]] = k753.DELIVERY_LEVELS
SELECTION_END: Final[str] = k753.SELECTION_END
SELECTION_MONTHS: Final[tuple[str, ...]] = MONTHS[:8]
"""The 8 origin-month blocks of the primary scope, 2025-11 to 2026-06."""

SIZE_POINTS: Final[float] = -0.05
PAIRS_NEEDED: Final[int] = 7
DEFAULT_Z: Final[float] = 2.394
"""z at 98.33% two-sided (a Bonferroni correction over 3 contrasts); `paths_frozen.ok` overrides."""
POWER_Z: Final[float] = 0.8416
"""The normal quantile of 80% power."""
T_DF: Final[int] = 7
"""Degrees of freedom of the t interval over the 8 origin-month blocks."""
BOOTSTRAP_SEED: Final[int] = 20261205
RESAMPLES: Final[int] = 20_000

E753_DATA: Final[Path] = k753.DATA_DIR
E753_S_ROOT: Final[Path] = E753_DATA / SOLAR_ARM_753 / "arm_R"
"""Experiment 753's arm S, which the S-cap arms copy their inputs and pre-trained states from."""
E753_S_WORK: Final[Path] = E753_S_ROOT / "work" / GROUP
E753_S_PRETRAINED: Final[Path] = E753_S_WORK / f"pretrained_{TAG}"
E753_S_STATS: Final[Path] = E753_S_WORK / "stats" / "B1"
E753_SOLAR_GRID: Final[Path] = E753_DATA / "inputs" / "solar_grid.npz"
CONTROL_SEED_PREDS13: Final[Path] = E753_S_WORK / "seed_preds13" / TAG
"""Experiment 753's stored arm S forecasts at 13 levels, seeds 0 to 9: the control."""
E740_BASELINES: Final[Path] = k753.E740_BASELINES

PATH_COLUMNS: Final[tuple[str, ...]] = (
    "path",
    "series",
    "knot",
    "value_mw",
    "raw_mw",
    "window_start",
    "window_end",
    "source_max_time",
    "held_flat",
)
"""The columns `e00755_paths.build` writes to the path table."""
LEAKAGE_MARGIN_HOURS: Final[dict[str, int]] = {
    "probe": 7 * 24,
    "convex": 7 * 24,
    "pvlive": 48,
    "pvlive_stale": 48,
}
"""How long before a knot a path's data window must end, per path."""

GRID_START_US: Final[int] = int(datetime(2019, 9, 1, tzinfo=UTC).timestamp() * 1_000_000)
"""The first valid time of experiment 607's half-hour grid, which `origin_idx` counts from."""
STEP_US: Final[int] = 1_800_000_000

MISSING_MARKER_EXIT: Final[int] = 5
FAILED_EXIT: Final[int] = 3
GATE_FAILED_EXIT: Final[int] = 4
GPU_BUSY_EXIT: Final[int] = 75
"""The launcher's exit code when another GPU phase of this experiment runs."""
GPU_MEMORY_EXIT: Final[int] = 76
GPU_HOURS_STOP_EXIT: Final[int] = 77
"""Exit code of the chain when the time log passes `GPU_HOURS_STOP` (ask the manager)."""
NAN_LOSS_EXIT: Final[int] = 78
"""Exit code of a phase whose fit hit a non-finite loss; differs from the busy-GPU code 75."""
GPU_HOURS_NOTE: Final[float] = 3.5
"""The chain prints a warning at this many GPU-process-hours; the stale-path arm is not skipped."""
GPU_HOURS_STOP: Final[float] = 4.0
"""The chain stops at this many GPU-process-hours and asks the manager."""

MARKERS: Final[tuple[MarkerType, ...]] = (
    "plan_review",
    "code_review",
    "smoke_review",
    "paths_frozen",
    "second_review",
    "results_review",
)


class GateError(k753.k740.GateError):
    """A review marker is missing, or records scripts that have changed since the review.

    The class derives from experiment 740's `GateError`, so `k740.run_guarded` returns the
    marker exit code (5) for a refusal raised inside a fit script.
    """


class NanLossError(RuntimeError):
    """A fit's loss was not finite; the chain stops with `NAN_LOSS_EXIT`."""


def is_smoke() -> bool:
    """Return whether the phase runs in smoke mode (`E755_SMOKE=1`)."""
    return os.environ.get(SMOKE_ENV) == "1"


def top_root() -> Path:
    """Return the folder that holds the arms: `E755_ROOT`, or the experiment's data folder.

    Returns:
        The folder that holds the arms.

    Raises:
        GateError: In smoke mode, if `E755_ROOT` is unset or is the experiment's data folder.
    """
    override = os.environ.get(ROOT_ENV)
    root = Path(override).resolve() if override else DATA_DIR
    if is_smoke() and (override is None or root == DATA_DIR.resolve()):
        msg = "smoke mode needs E755_ROOT set to a scratch folder, not the experiment's data folder"
        raise GateError(msg)
    return root


def bind_753_root() -> None:
    """Point experiment 753's `top_root()` at this experiment's root, so its readers read here.

    Experiment 753's scorer, report, and column modules locate `scores/`, `inputs/solar_grid.npz`,
    and the arms through `E753_ROOT`. Every script that reuses them calls this first.
    """
    os.environ["E753_ROOT"] = str(top_root())
    os.environ.pop("E753_SMOKE", None)


def arm_dir(*, arm: str) -> Path:
    """Return an arm's root, which is also the arm's `E00740_ROOT`."""
    return top_root() / arm


def work_dir(*, arm: str) -> Path:
    """Return an arm's `work/gsp` folder."""
    return arm_dir(arm=arm) / "arm_R" / "work" / GROUP


def seed_dir(*, arm: str, validation: bool = False) -> Path:
    """Return the folder of an arm's forecasts at 13 levels (one Parquet file per month and seed)."""
    return work_dir(arm=arm) / ("seed_preds13_val" if validation else "seed_preds13") / TAG


def model_dir(*, model: str) -> Path:
    """Return the folder of a score-table model's forecasts: the control, or an S-cap arm."""
    if model == CONTROL:
        return CONTROL_SEED_PREDS13
    return seed_dir(arm=model)


def inputs_dir() -> Path:
    """Return the folder of the shared inputs (the solar grid and the path table)."""
    return top_root() / "inputs"


def paths_file() -> Path:
    """Return the path table written by `e00755_paths.py`."""
    return inputs_dir() / "paths.parquet"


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


def require_marker(*, marker: MarkerType, script: str | None = None) -> dict:
    """Refuse to continue unless the marker exists and records this folder's scripts as they are.

    Args:
        marker: The review whose marker is required.
        script: The asking script's file name; when the marker records hashes, the script must be
            among them.

    Returns:
        The marker's JSON body.

    Raises:
        GateError: If the marker is missing, or a recorded hash differs from the hash now, or the
            asking script is not recorded.
    """
    body = marker_body(marker=marker)
    recorded = body.get("scripts")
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


def entering_paths_and_z() -> tuple[tuple[str, ...], float]:
    """Return the paths that entered S-cap and the family-wise `z`, read from `paths_frozen.ok`.

    Returns:
        The names of the paths that entered S-cap, and the family-wise `z`.

    Raises:
        GateError: If the marker is missing or lacks an `entering` list or a positive `z`.
    """
    body = marker_body(marker="paths_frozen")
    paths = body.get("entering")
    z = body.get("z")
    if not isinstance(paths, list) or not paths or not isinstance(z, int | float) or z <= 0:
        msg = "paths_frozen.ok must hold {'entering': [...], 'z': positive number}"
        raise GateError(msg)
    unknown = sorted(set(paths) - set(ARM_OF_PATH))
    if unknown:
        msg = f"paths_frozen.ok names unknown paths {unknown}"
        raise GateError(msg)
    return tuple(paths), float(z)


def assert_paths_frozen_match(*, arm: str) -> None:
    """Refuse an arm whose path table changed after `paths_frozen.ok`, or whose path did not enter.

    S1 reads no path and SQ (the stale-path control) enters every run, so neither needs to be in
    `entering`; a smoke run writes no marker and is exempt.

    Args:
        arm: The arm whose path table is checked.

    Raises:
        GateError: If the SHA-256 of the path table differs from the one in the marker, or arm SP or
            SV reads a path that is not in the marker's `entering` list.
    """
    if is_smoke() or PATH_OF_ARM[arm] is None:
        return
    body = marker_body(marker="paths_frozen")
    recorded = body.get("paths_sha256")
    if recorded != sha256_of(path=paths_file()):
        msg = f"{paths_file()} differs from the table that paths_frozen.ok recorded"
        raise GateError(msg)
    entering, _ = entering_paths_and_z()
    if arm in {"SP", "SV"} and PATH_OF_ARM[arm] not in entering:
        msg = f"arm {arm} reads the path {PATH_OF_ARM[arm]!r}, which did not enter S-cap"
        raise GateError(msg)


def arms_to_run() -> list[str]:
    """Return the S-cap arms of the full chain: the arms of the entering paths, then SQ."""
    entering, _ = entering_paths_and_z()
    return [*(ARM_OF_PATH[p] for p in entering), "SQ"]


# --- the time log --------------------------------------------------------------------------------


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
    """Append one line to `logs/phase_times.tsv`, in experiment 753's column order.

    The columns are the arm, the phase, the device, the start and end (UTC), the exit code, and the
    start and end in seconds since the epoch.
    """
    target = (folder or logs_dir()) / "phase_times.tsv"
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    line = "\t".join(
        [
            arm,
            phase,
            device,
            start.astimezone(UTC).strftime(fmt),
            end.astimezone(UTC).strftime(fmt),
            str(code),
            str(int(start.timestamp())),
            str(int(end.timestamp())),
        ]
    )
    with target.open("a") as handle:
        handle.write(line + "\n")


def gpu_hours(*, log: Path | None = None) -> float:
    """Return the summed GPU-process-hours of the time log (zero if the log does not exist)."""
    path = log or (logs_dir() / "phase_times.tsv")
    if not path.exists():
        return 0.0
    seconds = 0
    for line in path.read_text().splitlines():
        fields = line.split("\t")
        if len(fields) >= 8 and fields[2] == "gpu":
            seconds += int(fields[7]) - int(fields[6])
    return seconds / 3600


# --- the capacity ratio --------------------------------------------------------------------------


_SERIES_OF_SITE: Final[dict[str, int]] = {
    site: series for series, site in common755.SITE_OF_SERIES.items()
}
SERIES_OF_PRIMARY: Final[tuple[int, ...]] = tuple(
    _SERIES_OF_SITE[site] for site in columns753.GRID_SITES
)
"""The series of network primaries 0 and 1, in the order of experiment 753's `GRID_SITES`."""


def load_path(
    *, name: str, series: int, table: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return a path's knots (microseconds since the epoch) and values (MW), sorted by knot.

    Args:
        name: The path, one of `PathNameType`.
        series: The series whose capacity the path gives.
        table: The path table (default `paths_file()`).

    Returns:
        The knots and the capacity at each knot.

    Raises:
        ValueError: If the path has no rows, repeats a knot, or holds a non-finite or non-positive
            capacity.
    """
    import polars as pl

    frame = (
        pl.read_parquet(table or paths_file())
        .filter((pl.col("path") == name) & (pl.col("series") == series))
        .sort("knot")
        .select("knot", "value_mw")
    )
    if frame.is_empty():
        msg = f"the path table has no rows for the path {name!r} at series {series}"
        raise ValueError(msg)
    knots = frame["knot"].dt.epoch("us").to_numpy().astype(np.int64)
    values = frame["value_mw"].to_numpy().astype(np.float64)
    if len(np.unique(knots)) != len(knots):
        msg = f"the path {name!r} repeats a knot"
        raise ValueError(msg)
    if not (np.isfinite(values).all() and (values > 0).all()):
        msg = f"the path {name!r} holds a non-finite or non-positive capacity"
        raise ValueError(msg)
    return knots, values


def month_start_us(*, us: np.ndarray) -> np.ndarray:
    """Return the start of the UTC month of each time, in microseconds since the epoch."""
    return (
        us.astype("datetime64[us]")
        .astype("datetime64[M]")
        .astype("datetime64[us]")
        .astype(np.int64)
    )


def capacity_at(*, knots: np.ndarray, values: np.ndarray, us: np.ndarray) -> np.ndarray:
    """Return the path's value at the latest knot at or before each time.

    A time before the first knot gets the first knot's value (the path's first estimate is held).
    """
    index = np.searchsorted(knots, us, side="right") - 1
    return values[np.clip(index, 0, len(values) - 1)]


def origin_us_of(*, origin_idx: np.ndarray) -> np.ndarray:
    """Return origin times in microseconds from grid indices of experiment 607's half-hour grid."""
    return GRID_START_US + np.asarray(origin_idx, dtype=np.int64) * STEP_US


def load_window_ends_by_primary(*, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a path's `(knots, window_end)` in microseconds for each network primary."""
    import polars as pl

    out = []
    for series in SERIES_OF_PRIMARY:
        frame = (
            pl.read_parquet(paths_file())
            .filter((pl.col("path") == name) & (pl.col("series") == series))
            .sort("knot")
        )
        out.append(
            (
                frame["knot"].dt.epoch("us").to_numpy().astype(np.int64),
                frame["window_end"].dt.epoch("us").to_numpy().astype(np.int64),
            )
        )
    return out


def load_paths_by_primary(*, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a path's `(knots, values)` for each network primary, in primary order."""
    return [load_path(name=name, series=series) for series in SERIES_OF_PRIMARY]


def ratio_column(
    *,
    paths: Sequence[tuple[np.ndarray, np.ndarray]],
    primary: np.ndarray,
    origin_idx: np.ndarray,
    refit_us: int,
) -> np.ndarray:
    """Return `r(o) = C(month_start(o)) / C(refit)` per row, as float32, on the row's own primary.

    Args:
        paths: The path's `(knots, values)` of each network primary, in primary order.
        primary: Each row's network primary (0 or 1).
        origin_idx: Each row's origin as a grid index.
        refit_us: The fold's refit time (the start of its month) in microseconds.

    Returns:
        The ratio per row; exactly 1 on a row whose origin is in the refit month.
    """
    origin_month = month_start_us(us=origin_us_of(origin_idx=origin_idx))
    primary = np.asarray(primary)
    assert set(np.unique(primary).tolist()) <= {0, 1}, "a row's primary is not 0 or 1"
    ratio = np.empty(len(origin_month), dtype=np.float32)
    for index, (knots, values) in enumerate(paths):
        rows = primary == index
        numerator = capacity_at(knots=knots, values=values, us=origin_month[rows])
        denominator = capacity_at(knots=knots, values=values, us=np.array([refit_us]))[0]
        ratio[rows] = (numerator / denominator).astype(np.float32)
    return ratio


def assert_path_origin_legal(*, name: str) -> dict[str, Any]:
    """Assert that every knot of a path was computed from data that ended early enough.

    For each knot, `window_end` must be at or before the knot minus the path's margin
    (`LEAKAGE_MARGIN_HOURS`), and `source_max_time` at or before `window_end`.

    Args:
        name: The path.

    Returns:
        The number of knots and the smallest slack between `window_end` and the knot's limit, in
        hours.

    Raises:
        IsolationError: If a knot breaks either rule.
    """
    import polars as pl

    margin = timedelta(hours=LEAKAGE_MARGIN_HOURS[name])
    frame = pl.read_parquet(paths_file()).filter(pl.col("path") == name)
    late = frame.filter(pl.col("window_end") > pl.col("knot") - margin).height
    ahead = frame.filter(pl.col("source_max_time") > pl.col("window_end")).height
    if late or ahead or frame.is_empty():
        msg = f"path {name}: {late} knots with a window ending too late, {ahead} reading past it"
        raise k753.k740.IsolationError(msg)
    slack = (frame["knot"] - margin - frame["window_end"]).dt.total_hours().min()
    return {"knots": frame.height, "smallest_slack_hours": float(slack)}  # ty: ignore[invalid-argument-type]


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
    elif command == "arms":
        try:
            print(" ".join(arms_to_run()))
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
    else:
        print(
            "usage: e00755_scap_common.py hashes | require MARKER [SCRIPT] | hours | arms",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
