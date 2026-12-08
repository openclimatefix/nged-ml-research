"""Experiment 771: arms, folds, roots, review markers, and the failure guard of the fits.

The module imports neither `torch` nor experiment 669's closure, so a CPU test can import it.

Usage: `python e00771_control.py hashes` prints the review-marker body (the scripts' SHA-256).

Exit codes of `e00771_fit.py`: 0 done; 3 the phase failed (a failure record with the message and
the traceback is under `logs/`); 4 a gate failed; 5 a review marker is missing or stale; 6 an input
is missing.
"""

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import e00740_common as k740  # ty: ignore[import-not-found]
import e00771_common as k

ArmType = Literal["O2", "PN", "PA", "PAF"]
MarkerType = Literal["code_review", "smoke_review", "fixed_code_review", "results_review"]

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
REVIEWS_DIR: Final[Path] = k.ROOT / "reviews"

E751_DIR: Final[Path] = next((REPO_DIR / "ml-experiments").glob("00751-*"), REPO_DIR)
E751_HASHED: Final[tuple[str, ...]] = ("e00751_common.py", "e00751_score.py", "e00751_stats.py")
"""Experiment 751's files that this folder imports; they are hashed beside this folder's own."""

UPSTREAM_BUILDERS: Final[tuple[str, ...]] = (
    "e00622_b1.py", "e00707_*.py", "e00048_*.py", "e00415_prep.py",
)  # fmt: skip
"""Experiments' modules that the input builders import and the fits do not; hashed in the marker."""

ARM_SITES: Final[dict[str, str]] = {"O2": "none", "PN": "near", "PA": "all", "PAF": "all"}
"""The public GSPs each arm trains on: none, the 10 nearest admitted GSPs, or all 50 admitted."""
NGED_VAL_ONLY: Final[frozenset[str]] = frozenset({"PA", "PAF"})
"""Arms whose early stopping reads the validation rows of series 27 and 28 only."""
SITES_NGED: Final[tuple[str, str]] = ("D1", "D6")
"""Site labels of series 28 (Bicker Fen) and series 27 (Walpole), in series-index order."""

DEV_FOLDS: Final[tuple[str, ...]] = tuple(
    f"{2024 + (10 + i) // 12}-{(10 + i) % 12 + 1:02d}" for i in range(20)
)
SEALED_FOLDS: Final[tuple[str, ...]] = tuple(
    f"{2024 + (10 + i) // 12}-{(10 + i) % 12 + 1:02d}" for i in range(20, 25)
)
FOLDS: Final[tuple[str, ...]] = (*DEV_FOLDS, *SEALED_FOLDS)
SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
"""Seeds of every arm: the fallback ladder cut five seeds to three, for all arms."""
SMOKE_MONTH: Final[str] = "2025-03"
HIDDEN_FOLD: Final[str] = "2024-11"
SMOKE_SEEDS: Final[tuple[int, ...]] = (0,)
HIDDEN_SEED: Final[int] = 0
GRID_END: Final[datetime] = datetime(2026, 12, 19, 23, 30, tzinfo=UTC)
FIRST_ORIGIN_DAY: Final[datetime] = datetime(2024, 11, 1, tzinfo=UTC)
N_ORIGINS: Final[int] = 760
FINE_TUNE_WINDOW_DAYS: Final[int] = 730
CAMS_COLUMNS: Final[tuple[str, str]] = ("cams_prev_day_mean", "cams_prev_day_csi")
GPU_MEMORY_CAP_GIB: Final[float] = 12.0
STOP_GPU_PROCESS_HOURS: Final[float] = 9.0
HIDDEN_TOLERANCE: Final[float] = 1e-3
"""The hidden-power gate's largest allowed quantile difference, in shares of capacity."""

GATE_FAILED_EXIT: Final[int] = 4
CONTROL_MISSING_EXIT: Final[int] = 6

if (
    DEV_FOLDS[0] != "2024-11"
    or DEV_FOLDS[-1] != "2026-06"
    or SEALED_FOLDS[0] != "2026-07"
    or FOLDS[-1] != "2026-11"
):
    msg = f"the folds are wrong: {FOLDS}"
    raise RuntimeError(msg)


class ControlMissingError(RuntimeError):
    """An input of the fits is missing."""


class GateFailedError(RuntimeError):
    """A gate of the plan failed."""


def experiment_root() -> Path:
    """Return the folder every output goes under: `E771_ROOT`, or the experiment's data folder."""
    override = os.environ.get("E771_ROOT")
    return Path(override).resolve() if override else k.ROOT


def arm_root(*, arm: str) -> Path:
    """Return an arm's root, which becomes experiment 669's `E00669_ROOT` for that arm."""
    return experiment_root() / f"arm_{arm}"


def group_name(*, arm: str) -> str:
    """Return the experiment 669 group name of an arm (the lower-cased arm name)."""
    return arm.lower()


def under_data_dir(*, path: Path) -> bool:
    """Return True when `path` lies in the experiment's real data folder."""
    return path.resolve().is_relative_to(k.ROOT.resolve())


def smoke_root() -> Path:
    """Return the scratch root of every smoke run."""
    return REPO_DIR / ".claude" / "scratch" / "e771_smoke"


def missing_attributes(*, modules: dict[str, Any], wanted: dict[str, tuple[str, ...]]) -> list[str]:
    """Return every `module.attribute` of `wanted` that an imported module lacks."""
    missing = []
    for name, attributes in wanted.items():
        module = modules.get(name)
        missing += [f"{name}.{a}" for a in attributes if module is None or not hasattr(module, a)]
    return missing


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts (`e771/<name>`) and experiment 740's keys."""
    files = {f"e771/{p.name}": p for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]}
    missing = [n for n in E751_HASHED if not (E751_DIR / n).exists()]
    if missing:
        msg = f"experiment 751's files {missing} are not in {E751_DIR}"
        raise FileNotFoundError(msg)
    files.update({f"e751/{n}": E751_DIR / n for n in E751_HASHED})
    for pattern in UPSTREAM_BUILDERS:
        for path in sorted((REPO_DIR / "ml-experiments").glob(f"*/{pattern}")):
            files[f"upstream/{path.name}"] = path
    out = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    out.update(k740.script_hashes())
    return dict(sorted(out.items()))


def require_marker(*, marker: MarkerType, script: str, reviews: Path | None = None) -> None:
    """Refuse to continue unless the marker exists and records every script as it is now.

    Args:
        marker: The review marker to check.
        script: The script that asks, as `e771/<name>`.
        reviews: The folder of the markers (the experiment's `reviews` folder when None).

    Raises:
        k740.GateError: If the marker is missing, a recorded hash differs from the hash now, or
            `script` is not among the recorded scripts.
    """
    path = (reviews or REVIEWS_DIR) / f"{marker}.json"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise k740.GateError(msg)
    recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
    now = script_hashes()
    changed = sorted(n for n in recorded if recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the review in {path}: {changed}; re-check the diff first"
        raise k740.GateError(msg)
    if script not in recorded:
        msg = f"{script} is not among the scripts the review in {path} recorded"
        raise k740.GateError(msg)
    print(f"review marker {marker} found; {len(recorded)} script hashes match", flush=True)


def run_guarded(*, phase: str, arm: str, main: Any) -> int:
    """Run `main` under experiment 740's guard; exit 4 is a failed gate, 6 a missing input."""
    outcome: dict[str, int | None] = {"code": None}

    def wrapped() -> None:
        try:
            main()
        except (ControlMissingError, GateFailedError) as error:
            missing = isinstance(error, ControlMissingError)
            path = k740.write_failure_record(
                folder=experiment_root() / "logs", phase=phase, arm=arm, error=error
            )
            label = "INPUT MISSING" if missing else "GATE FAILED"
            print(f"{label}: {error}; record {path}", file=sys.stderr, flush=True)
            outcome["code"] = CONTROL_MISSING_EXIT if missing else GATE_FAILED_EXIT

    code = k740.run_guarded(phase=phase, arm=arm, main=wrapped)
    return code if outcome["code"] is None else int(outcome["code"])


def upstream_hash(*, names: tuple[str, ...]) -> str:
    """Return the SHA-256 of named scripts of this folder, for the stamps of the upstream inputs."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode())
        digest.update((CODE_DIR / name).read_bytes())
    return digest.hexdigest()


UPSTREAM_STAMPS: Final[dict[str, tuple[Path, tuple[str, ...]]]] = {
    "admission": (k.ADMISSION_TABLE, ("e00771_common.py", "e00771_admit.py")),
    "summaries": (
        k.SUMMARIES / "STAMP", ("e00771_common.py", "e00771_admit.py", "e00771_summaries.py"),
    ),
}  # fmt: skip
"""The inputs that no per-file stamp covers: the admission table and the ENS summaries."""


def write_upstream_stamp(*, name: str) -> None:
    """Record the current code hash beside an upstream input."""
    path, names = UPSTREAM_STAMPS[name]
    k.stamp_path(path=path).write_text(upstream_hash(names=names))


def upstream_problems() -> list[str]:
    """Return the upstream inputs whose stamp is missing or differs from the code now."""
    problems = []
    for name, (path, names) in UPSTREAM_STAMPS.items():
        stamp = k.stamp_path(path=path)
        if not stamp.exists() or stamp.read_text() != upstream_hash(names=names):
            problems.append(name)
    return problems


def gpu_hours(*, log: Path) -> float:
    """Return the GPU-process hours in a phase log (lines of phase, device, start, end, code)."""
    total = 0.0
    if not log.exists():
        return total
    for line in log.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 5 and parts[1] == "gpu":
            total += (
                datetime.fromisoformat(parts[3]) - datetime.fromisoformat(parts[2])  # ty: ignore[unsupported-operator]
            ).total_seconds() / 3600
    return total


def main() -> None:
    """Print the review-marker body, check a marker, sum the GPU hours, or record an exit."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except k740.GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(k740.MISSING_MARKER_EXIT)
    elif command == "gpu-hours" and len(sys.argv) == 3:
        print(f"{gpu_hours(log=Path(sys.argv[2])):.4f}")
    elif command == "exit-record" and len(sys.argv) == 5:
        code = int(sys.argv[4])
        cause = (
            f"killed by signal {code - 128}" if code >= k740.SIGNAL_EXIT else "ended outside Python"
        )
        error = k740.ProcessExitError(f"the process exited with code {code} ({cause})")
        path = k740.write_failure_record(
            folder=experiment_root() / "logs", phase=sys.argv[2], arm=sys.argv[3], error=error
        )
        print(f"FAILED: {sys.argv[2]} exited with code {code}; record {path}", file=sys.stderr)
    else:
        print(
            "usage: e00771_control.py hashes | require MARKER SCRIPT | gpu-hours LOG"
            " | exit-record PHASE ARM CODE",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
